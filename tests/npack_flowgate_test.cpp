/* npack_flowgate_test.cpp -- Exhaustive unit, adversarial, sanitizer, and Python-reference parity
 * tests for npack v1 UTF-8 dual-hash probe extraction and Tier-A FlowGate structural boundary FSM.
 *
 * OMNI-ONLY — DO NOT UPSTREAM
 */
#include "rad_test.h"

#include "npack_flowgate.h"
#include "rad_format.h"
#include "text/tokenizer.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

using namespace rad;

/* 1. Standard XXH64 official test vectors + 0->1 sentinel + dual-hash Head 0 vs Head 1. */
TEST(xxh64_standard_vectors_and_dual_hash) {
    /* Official xxHash64 reference vectors (Cyan4973/xxHash): */
    CHECK_EQ(npack_xxhash64(nullptr, 0, 0), 0xEF46DB3751D8E999ULL);
    const std::string s1 = "a";
    CHECK_EQ(npack_xxhash64(reinterpret_cast<const uint8_t*>(s1.data()), s1.size(), 0),
             0xD24EC4F1A98C6E5BULL);
    const std::string s32 = "0123456789abcdef0123456789abcdef";
    CHECK_EQ(npack_xxhash64(reinterpret_cast<const uint8_t*>(s32.data()), s32.size(), 0),
             0x642A94958E71E6C5ULL);
    const std::string s47 = "The quick brown fox jumps over the lazy dog!!!!";
    CHECK_EQ(npack_xxhash64(reinterpret_cast<const uint8_t*>(s47.data()), s47.size(), 42),
             npack_xxhash64_nonzero(reinterpret_cast<const uint8_t*>(s47.data()), s47.size(), 42));

    /* Dual-hash: Head 0 preserves case (`-D` != `-d`), Head 1 folds ASCII only (`-D` == `-d`),
     * and non-ASCII UTF-8 bytes remain verbatim under Head 1. */
    const std::string_view g_upper[2] = { "PLAN", "." };
    const std::string_view g_lower[2] = { "plan", "." };
    CHECK(npack_hash_lexeme_ngram(g_upper, 2, 0) != npack_hash_lexeme_ngram(g_lower, 2, 0));
    CHECK_EQ(npack_hash_lexeme_ngram(g_upper, 2, 1), npack_hash_lexeme_ngram(g_lower, 2, 1));
    CHECK(npack_hash_lexeme_ngram(g_upper, 2, 0) != npack_hash_lexeme_ngram(g_upper, 2, 1));

    /* Unit separator prevents concatenation collisions: ("ab", "c") != ("a", "bc"). */
    const std::string_view ab_c[2] = { "ab", "c" };
    const std::string_view a_bc[2] = { "a", "bc" };
    CHECK(npack_hash_lexeme_ngram(ab_c, 2, 0) != npack_hash_lexeme_ngram(a_bc, 2, 0));
    CHECK(npack_hash_lexeme_ngram(ab_c, 2, 1) != npack_hash_lexeme_ngram(a_bc, 2, 1));

    /* Non-ASCII UTF-8 bytes stay verbatim under Head 1 (e.g. É U+00C9 = C3 89 vs é = C3 A9). */
    const std::string_view utf_hi[2] = { "\xC3\x89", "x" };
    const std::string_view utf_lo[2] = { "\xC3\xA9", "x" };
    CHECK(npack_hash_lexeme_ngram(utf_hi, 2, 1) != npack_hash_lexeme_ngram(utf_lo, 2, 1));

    /* Invalid head / order fail closed to 0. */
    CHECK_EQ(npack_hash_lexeme_ngram(g_upper, 0, 0), 0ULL);
    CHECK_EQ(npack_hash_lexeme_ngram(g_upper, 2, 2), 0ULL);
    CHECK_EQ(npack_hash_lexeme_ngram(nullptr, 2, 0), 0ULL);
}

/* 2. Delimiter-preserving lexeme segmentation & compound punctuation operators. */
TEST(lexeme_segmentation_and_compound_punct) {
    const std::string text = "nimblenewt__work-checkout --strict a->b </tool_call> caf\xC3\xA9";
    NpackLexemeSpan spans[64];
    const size_t n = npack_segment_lexemes(
        reinterpret_cast<const uint8_t*>(text.data()), text.size(), false, spans, 64);

    std::vector<std::string> got;
    std::vector<bool> is_word;
    for (size_t i = 0; i < n; ++i) {
        got.push_back(text.substr(spans[i].start, spans[i].end - spans[i].start));
        is_word.push_back(spans[i].is_word);
    }
    const std::vector<std::string> expect = {
        "nimblenewt", "__", "work", "-", "checkout", "--", "strict",
        "a", "->", "b", "</", "tool", "_", "call", ">", "caf\xC3\xA9"
    };
    CHECK_EQ(got.size(), expect.size());
    for (size_t i = 0; i < expect.size(); ++i) {
        CHECK_EQ(got[i], expect[i]);
    }
    CHECK(is_word[0]);    /* nimblenewt */
    CHECK(!is_word[1]);   /* __ */
    CHECK(!is_word[5]);   /* -- */
    CHECK(!is_word[8]);   /* -> */
    CHECK(!is_word[10]);  /* </ */
    CHECK(is_word[15]);   /* café (non-ASCII UTF-8 grouped into word run) */

    /* discard_byte0 = true drops lexeme starting at byte 0 (truncated left prefix). */
    NpackLexemeSpan disc[64];
    const size_t nd = npack_segment_lexemes(
        reinterpret_cast<const uint8_t*>(text.data()), text.size(), true, disc, 64);
    CHECK_EQ(nd, n - 1);
    CHECK_EQ(text.substr(disc[0].start, disc[0].end - disc[0].start), "__");
}

/* 3. VocabRawBytes: GPT-2 byte-level BPE, SentencePiece dynamic pos==0 `▁` strip, hex bytes,
 * split UTF-8 preservation, and structural special tag retention. */
TEST(vocab_raw_bytes_bpe_and_sentencepiece) {
    /* A) SentencePiece dynamic BOS strip: strip leading space ONLY at pos==0! */
    NpackVocabRawBytes sp;
    sp.build_from_raw_table(
        { " hello", " world", "", "<think>", "</think>" },
        /*is_sentencepiece=*/true,
        /*boundary_token_ids=*/{ 2 },
        /*special_token_ids=*/{ 2, 3, 4 });
    bool bnd = false;
    CHECK_EQ(std::string(sp.token_bytes(0, 0, &bnd)), std::string("hello"));
    CHECK(!bnd);
    CHECK_EQ(std::string(sp.token_bytes(0, 1, &bnd)), std::string(" hello"));
    CHECK(!bnd);
    CHECK_EQ(std::string(sp.token_bytes(1, 5, &bnd)), std::string(" world"));
    CHECK_EQ(std::string(sp.token_bytes(2, 6, &bnd)), std::string(""));
    CHECK(bnd);
    CHECK_EQ(std::string(sp.token_bytes(3, 0, &bnd)), std::string("<think>"));
    CHECK(!bnd);
    /* Out-of-bounds token IDs fail closed. */
    CHECK_EQ(std::string(sp.token_bytes(-1, 0, &bnd)), std::string(""));
    CHECK(!bnd);
    CHECK_EQ(std::string(sp.token_bytes(99, 0, &bnd)), std::string(""));
    CHECK(!bnd);

    /* B) Radiance Vocab integration (GPT-2 BPE with Ġ/Ċ, <0xNN> byte token, split UTF-8, special tags). */
    VocabBuild vb;
    vb.kind = RAD_TOK_BPE;
    vb.tokens = {
        "<|endoftext|>",         /* 0: eos boundary */
        "\xC4\xA0" "PLAN",       /* 1: ĠPLAN -> " PLAN" */
        ".md",                   /* 2: ".md" */
        "\xC4\x8A",              /* 3: Ċ -> "\n" */
        "<think>",               /* 4: structural special tag -> literal "<think>" */
        "<|im_end|>",            /* 5: boundary */
        "<0xF0>",                /* 6: raw split UTF-8 byte 0xF0 */
        "<0x9F>",                /* 7: raw split UTF-8 byte 0x9F */
        "<0x98>",                /* 8: raw split UTF-8 byte 0x98 */
        "<0x80>",                /* 9: raw split UTF-8 byte 0x80 */
    };
    vb.types = {
        RAD_TT_CONTROL, RAD_TT_NORMAL, RAD_TT_NORMAL, RAD_TT_NORMAL,
        RAD_TT_USER_DEFINED, RAD_TT_CONTROL,
        RAD_TT_BYTE, RAD_TT_BYTE, RAD_TT_BYTE, RAD_TT_BYTE
    };
    vb.eos = 0;
    Vocab vocab;
    CHECK_EQ(vocab.load(std::move(vb)), RAD_OK);

    NpackVocabRawBytes vrb;
    vrb.build_from_vocab(vocab);
    CHECK(!vrb.is_sentencepiece());
    CHECK_EQ(vrb.vocab_size(), 10u);
    CHECK_EQ(std::string(vrb.token_bytes(0, 0, &bnd)), std::string("")); CHECK(bnd);
    CHECK_EQ(std::string(vrb.token_bytes(1, 0, &bnd)), std::string(" PLAN")); CHECK(!bnd);
    CHECK_EQ(std::string(vrb.token_bytes(2, 1, &bnd)), std::string(".md")); CHECK(!bnd);
    CHECK_EQ(std::string(vrb.token_bytes(3, 2, &bnd)), std::string("\n")); CHECK(!bnd);
    CHECK_EQ(std::string(vrb.token_bytes(4, 3, &bnd)), std::string("<think>")); CHECK(!bnd);
    CHECK_EQ(std::string(vrb.token_bytes(5, 4, &bnd)), std::string("")); CHECK(bnd);
    /* Split 4-byte emoji UTF-8 bytes preserved verbatim without replacement chars! */
    std::string reassembled;
    for (int32_t id = 6; id <= 9; ++id) {
        reassembled.append(vrb.token_bytes(id, (uint64_t)id, &bnd));
        CHECK(!bnd);
    }
    CHECK_EQ(reassembled, std::string("\xF0\x9F\x98\x80", 4));
}

/* 4. Streaming probe extraction: <=4 completed cap, open-trailing >=3 B, 96 B rolling saturation. */
TEST(streaming_probes_open_trailing_and_saturation) {
    /* Step 1: "work-" -> completed "work", "-" is compound prefix so NOT yet completed. */
    const std::string b1 = "work-";
    NpackProbeItem p1[16];
    CHECK_EQ(npack_extract_step_probes(reinterpret_cast<const uint8_t*>(b1.data()), b1.size(),
                                       0, false, p1, 16), 0u);

    /* Step 2: append "check" -> "work-check": "-" completed (order 2: work,-), "check" is
     * open-trailing >= 3 bytes (order 2: -,check; order 3: work,-,check). */
    const std::string b2 = "work-check";
    NpackProbeItem p2[16];
    const uint32_t n2 = npack_extract_step_probes(
        reinterpret_cast<const uint8_t*>(b2.data()), b2.size(), 5, false, p2, 16);
    CHECK_EQ(n2, 3u);
    CHECK(!p2[0].is_open_trailing); CHECK_EQ(p2[0].order, 2u);
    CHECK(p2[1].is_open_trailing);  CHECK_EQ(p2[1].order, 2u);
    CHECK(p2[2].is_open_trailing);  CHECK_EQ(p2[2].order, 3u);

    const std::string_view w_dash[2] = { "work", "-" };
    CHECK_EQ(p2[0].key_exact, npack_hash_lexeme_ngram(w_dash, 2, 0));
    const std::string_view w_dash_chk[3] = { "work", "-", "check" };
    CHECK_EQ(p2[2].key_exact, npack_hash_lexeme_ngram(w_dash_chk, 3, 0));

    /* Step 3: single big token with 8 lexemes -> completed capped at last <= 4 completed lexemes! */
    const std::string b3 = "a b c d e f g h ";
    NpackProbeItem p3[32];
    const uint32_t n3 = npack_extract_step_probes(
        reinterpret_cast<const uint8_t*>(b3.data()), b3.size(), 0, false, p3, 32);
    /* 4 completed lexemes ("e", "f", "g", "h") * 2 orders (2, 3) = 8 probe items */
    CHECK_EQ(n3, 8u);
    const std::string_view d_e[2] = { "d", "e" };
    CHECK_EQ(p3[0].key_exact, npack_hash_lexeme_ngram(d_e, 2, 0));
    const std::string_view f_g_h[3] = { "f", "g", "h" };
    CHECK_EQ(p3[7].key_exact, npack_hash_lexeme_ngram(f_g_h, 3, 0));

    /* Step 4: > 96 bytes rolling saturation discards byte 0 cleanly. */
    NpackFlowGateConfig cfg{};
    NpackFlowGate fg(cfg);
    RadNpackPrefixStateTierA st{};
    npack_prefix_state_init(&st, 0u);
    const std::string chunk = "alpha beta gamma delta epsilon ";
    for (int i = 0; i < 5; ++i) {
        uint64_t keys[kRadNpackMaxProbes];
        uint32_t nk = 0;
        fg.step_token(st, reinterpret_cast<const uint8_t*>(chunk.data()), chunk.size(),
                      false, &st, keys, kRadNpackMaxProbes, &nk);
        CHECK(nk <= kRadNpackMaxProbes);
    }
    CHECK_EQ(st.rolling_len, 96u);
    CHECK((st.fsm_flags & NPK_FSM_ROLLING_SATURATED) != 0u);
}

/* 5. Post-token closing-delimiter snap-off, split markers across tokens, & malformed UTF-8. */
TEST(flowgate_post_token_snap_and_split_markers) {
    NpackFlowGateConfig cfg{};
    cfg.default_mask   = 0u;
    cfg.fence_mask     = 1u << 0;
    cfg.think_mask     = 1u << 1;
    cfg.tool_call_mask = 1u << 2;
    cfg.harness_mask   = 1u << 3;
    NpackFlowGate fg(cfg);

    RadNpackPrefixStateTierA st{};
    npack_prefix_state_init(&st, 0u);

    auto step = [&](std::string_view tok, bool bnd = false) -> uint32_t {
        return fg.step_token(st, reinterpret_cast<const uint8_t*>(tok.data()), tok.size(),
                             bnd, &st);
    };

    /* Split `<thi` + `nk>` activates think_mask on the completing token itself. */
    CHECK_EQ(step("<thi"), 0u);
    CHECK_EQ(step("nk>"), 1u << 1);
    CHECK((st.fsm_flags & NPK_FSM_IN_THINK) != 0u);

    /* Split `</thi` + `nk>` snaps think_mask OFF on the closing token itself (zero bleed!). */
    CHECK_EQ(step("reasoning </thi"), 1u << 1);
    CHECK_EQ(step("nk>"), 0u);
    CHECK_EQ(st.fsm_depth, 0u);

    /* Split backtick fence `` `` `` + `` ` `` opens, then closing `` ``` `` snaps OFF immediately. */
    CHECK_EQ(step("``"), 0u);
    CHECK_EQ(step("`cpp\n"), 1u << 0);
    CHECK_EQ(step("int x = 1;\n"), 1u << 0);
    CHECK_EQ(step("```"), 0u);
    CHECK_EQ(st.fsm_depth, 0u);

    /* Split `<tool_` + `call>` + `nimblenewt__` harness hint + `</tool_call>` clears BOTH bits! */
    CHECK_EQ(step("<tool_"), 0u);
    CHECK_EQ(step("call>"), 1u << 2);
    CHECK_EQ(step("nimblenewt__work"), (1u << 2) | (1u << 3));
    CHECK_EQ(step("</tool_"), (1u << 2) | (1u << 3));
    CHECK_EQ(step("call>"), 0u);
    CHECK_EQ(st.fsm_depth, 0u);
    CHECK((st.fsm_flags & NPK_FSM_IN_HARNESS) == 0u);

    /* Raw malformed UTF-8 bytes never crash and preserve FSM state cleanly. */
    const uint8_t bad_utf8[] = { 0xFF, 0xFE, 0x80, 0xC0, 0x00, 0xED, 0xA0, 0x80 };
    uint64_t keys[kRadNpackMaxProbes];
    uint32_t nk = 0;
    const uint32_t m_bad = fg.step_token(st, bad_utf8, sizeof(bad_utf8), false, &st,
                                         keys, kRadNpackMaxProbes, &nk);
    CHECK_EQ(m_bad, 0u);
}

/* 6. Depth-8 nesting vs depth-9 fail-closed NPK_FSM_OVERFLOW & top-level boundary reset recovery. */
TEST(flowgate_depth_overflow_fail_closed_and_recovery) {
    NpackFlowGateConfig cfg{};
    cfg.default_mask   = 0u;
    cfg.think_mask     = 1u << 1;
    cfg.tool_call_mask = 1u << 2;
    NpackFlowGate fg(cfg);

    RadNpackPrefixStateTierA st{};
    npack_prefix_state_init(&st, 0u);

    /* Push 8 nested <think> tags -> valid at depth 8. */
    for (int i = 0; i < 8; ++i) {
        const std::string t = "<think>";
        const uint32_t m = fg.step_token(st, reinterpret_cast<const uint8_t*>(t.data()), t.size(),
                                         false, &st);
        CHECK_EQ(m, 1u << 1);
        CHECK_EQ(st.fsm_depth, static_cast<uint8_t>(i + 1));
        CHECK((st.fsm_flags & NPK_FSM_OVERFLOW) == 0u);
    }

    /* 9th push triggers fail-closed NPK_FSM_OVERFLOW -> active_mask IMMEDIATELY forced to 0! */
    const std::string t9 = "<tool_call>";
    CHECK_EQ(fg.step_token(st, reinterpret_cast<const uint8_t*>(t9.data()), t9.size(), false, &st),
             0u);
    CHECK((st.fsm_flags & NPK_FSM_OVERFLOW) != 0u);
    CHECK_EQ(st.active_mask, 0u);

    /* Closing tags or harness hints MUST NOT clear overflow! */
    const std::string close_try = "</think>nimblenewt__";
    CHECK_EQ(fg.step_token(st, reinterpret_cast<const uint8_t*>(close_try.data()), close_try.size(),
                           false, &st), 0u);
    CHECK((st.fsm_flags & NPK_FSM_OVERFLOW) != 0u);

    /* Verified top-level boundary reset (`<|im_end|>`) clears overflow & stack cleanly. */
    const std::string reset_tok = "<|im_end|><tool_call>";
    CHECK_EQ(fg.step_token(st, reinterpret_cast<const uint8_t*>(reset_tok.data()), reset_tok.size(),
                           false, &st), 1u << 2);
    CHECK((st.fsm_flags & NPK_FSM_OVERFLOW) == 0u);
    CHECK_EQ(st.fsm_depth, 1u);
}

/* 7. DFlash2 speculative tree evaluation: sibling branch isolation, rollback, & invalid parent. */
TEST(flowgate_speculative_tree_isolation_and_bounds) {
    NpackFlowGateConfig cfg{};
    cfg.fence_mask     = 1u << 0;
    cfg.think_mask     = 1u << 1;
    cfg.tool_call_mask = 1u << 2;
    NpackFlowGate fg(cfg);

    RadNpackPrefixStateTierA root{};
    npack_prefix_state_init(&root, 0u);
    const std::string init = "<think>";
    fg.step_token(root, reinterpret_cast<const uint8_t*>(init.data()), init.size(), false, &root);
    CHECK_EQ(root.active_mask, 1u << 1);

    /* Tree:
     *   node 0 (parent -1): "</think>"        -> mask 0
     *   node 1 (parent  0): "<tool_call>"     -> mask 1<<2
     *   node 2 (parent -1): "```"             -> sibling of 0, still inside <think>! mask (1<<1)|(1<<0)
     *   node 3 (parent  2): "```"             -> closes fence, still inside <think>! mask 1<<1
     *   node 4 (parent  1): "</tool_call>"    -> closes tool_call, mask 0
     */
    const std::string_view toks[5] = { "</think>", "<tool_call>", "```py\n", "```", "</tool_call>" };
    const int32_t parents[5]       = { -1, 0, -1, 2, 1 };
    RadNpackPrefixStateTierA states[5];
    uint32_t masks[5] = {};
    uint64_t keys[5 * kRadNpackMaxProbes];
    uint32_t n_probes[5] = {};
    std::string err;

    CHECK(fg.step_speculative_tree(root, toks, nullptr, parents, 5, states, masks,
                                   keys, kRadNpackMaxProbes, n_probes, &err));
    CHECK_EQ(masks[0], 0u);
    CHECK_EQ(masks[1], 1u << 2);
    CHECK_EQ(masks[2], (1u << 1) | (1u << 0));
    CHECK_EQ(masks[3], 1u << 1);
    CHECK_EQ(masks[4], 0u);
    /* Root must remain completely untouched. */
    CHECK_EQ(root.active_mask, 1u << 1);
    CHECK_EQ(root.fsm_depth, 1u);

    /* Hostile cyclic / forward parent must fail closed. */
    const int32_t bad_parents[2] = { -1, 1 }; /* self-parent */
    CHECK(!fg.step_speculative_tree(root, toks, nullptr, bad_parents, 2, states, masks,
                                    nullptr, 0, nullptr, &err));
    CHECK(!err.empty());
    const int32_t bad_neg[1] = { -2 };
    CHECK(!fg.step_speculative_tree(root, toks, nullptr, bad_neg, 1, states, masks,
                                    nullptr, 0, nullptr, &err));
}

/* 8. Exact 128 B & 192 B prefix state serialization, round-trip, and corrupt-blob rejection. */
TEST(prefix_state_serialize_roundtrip_and_hostile_inputs) {
    RadNpackPrefixStateFull full{};
    npack_prefix_state_full_init(&full, 0u);
    const std::string sample = "hello world";
    std::memcpy(full.a.rolling_bytes, sample.data(), sample.size());
    full.a.rolling_len = static_cast<uint8_t>(sample.size());
    full.a.fsm_depth = 2u;
    full.a.fsm_tag_stack[0] = NPK_TAG_THINK;
    full.a.fsm_tag_stack[1] = NPK_TAG_FENCE;
    full.a.fsm_flags = NPK_FSM_IN_THINK | NPK_FSM_IN_FENCE;
    full.a.active_mask = 0x5u;
    for (size_t i = 0; i < 16; ++i) full.flow_ema[i] = 0.05f * static_cast<float>(i);

    uint8_t buf192[192];
    npack_prefix_state_full_serialize(full, buf192);

    RadNpackPrefixStateFull rt{};
    std::string err;
    CHECK(npack_prefix_state_full_deserialize(buf192, &rt, &err));
    CHECK_EQ(rt.a.rolling_len, full.a.rolling_len);
    CHECK_EQ(std::memcmp(rt.a.rolling_bytes, full.a.rolling_bytes, 96), 0);
    CHECK_EQ(rt.a.fsm_depth, 2u);
    CHECK_EQ(rt.a.fsm_tag_stack[0], NPK_TAG_THINK);
    CHECK_EQ(rt.a.fsm_tag_stack[1], NPK_TAG_FENCE);
    CHECK_EQ(rt.a.active_mask, 0x5u);
    for (size_t i = 0; i < 16; ++i) CHECK_EQ(rt.flow_ema[i], full.flow_ema[i]);

    /* OVERFLOW flag forces active_mask = 0 on deserialize even if tampered in blob. */
    uint8_t ovf[128];
    std::memcpy(ovf, buf192, 128);
    ovf[98] |= NPK_FSM_OVERFLOW;
    RadNpackPrefixStateTierA ovf_st{};
    CHECK(npack_prefix_state_deserialize(ovf, &ovf_st, &err));
    CHECK_EQ(ovf_st.active_mask, 0u);

    /* Corrupt rolling_len > 96 rejected. */
    uint8_t bad_len[128];
    std::memcpy(bad_len, buf192, 128);
    bad_len[96] = 97u;
    CHECK(!npack_prefix_state_deserialize(bad_len, &ovf_st, &err));

    /* Corrupt fsm_depth > 8 rejected. */
    uint8_t bad_dep[128];
    std::memcpy(bad_dep, buf192, 128);
    bad_dep[97] = 9u;
    CHECK(!npack_prefix_state_deserialize(bad_dep, &ovf_st, &err));

    /* Corrupt unknown tag code in active stack rejected. */
    uint8_t bad_tag[128];
    std::memcpy(bad_tag, buf192, 128);
    bad_tag[100] = 99u;
    CHECK(!npack_prefix_state_deserialize(bad_tag, &ovf_st, &err));

    /* Corrupt NaN in flow_ema rejected. */
    uint8_t bad_ema[192];
    std::memcpy(bad_ema, buf192, 192);
    const float nan_v = std::numeric_limits<float>::quiet_NaN();
    std::memcpy(bad_ema + 128, &nan_v, sizeof(float));
    CHECK(!npack_prefix_state_full_deserialize(bad_ema, &rt, &err));
}

/* 9. JSON manifest config parser. */
TEST(flowgate_config_from_json) {
    Json j = Json::object();
    j["default_mask"]   = 0;
    j["fence_mask"]     = 3;
    j["think_mask"]     = 1;
    j["tool_call_mask"] = 5;
    j["harness_mask"]   = 7;
    j["combine_or"]     = 0;
    NpackFlowGateConfig cfg{};
    CHECK(npack_flowgate_config_from_json(j, &cfg));
    CHECK_EQ(cfg.default_mask, 0u);
    CHECK_EQ(cfg.fence_mask, 3u);
    CHECK_EQ(cfg.think_mask, 1u);
    CHECK_EQ(cfg.tool_call_mask, 5u);
    CHECK_EQ(cfg.harness_mask, 7u);
    CHECK(!cfg.combine_or);

    /* Non-object fails cleanly. */
    CHECK(!npack_flowgate_config_from_json(Json::array(), &cfg));
}

/* 10. Direct bit-for-bit golden parity against Python utf8_ngram.py + flow_gate.py across a
 * 14-token stream covering split tags, harness hints, UTF-8 multibyte, compound punct, closing
 * delimiter snap-off, backtick fences, 96 B rolling saturation, byte-0 discard, & top reset! */
TEST(python_reference_bit_exact_parity) {
    struct GoldenStep {
        const char* tok;
        size_t      len;
        uint32_t    mask;
        uint8_t     depth;
        uint8_t     flags;
        uint8_t     rlen;
        uint64_t    b128_xxh;
        uint32_t    n_keys;
        uint64_t    keys_xxh;
    };
    static constexpr GoldenStep kGolden[14] = {
        { "<thi", 4, 0u, 0u, 0u, 4u, 0xE82F7A65269D331CULL, 2u, 0xB6CB90C15EECA328ULL },
        { "nk>", 3, 2u, 1u, 4u, 7u, 0x7C6A33C5AC793E88ULL, 2u, 0xC58D9C20177D088AULL },
        { "Check PLAN.md and nimblenewt__work-", 35, 10u, 1u, 20u, 42u, 0xF1A2023B1F440CC8ULL, 16u, 0xE9A63F06FB8F435AULL },
        { "checkout --strict", 17, 10u, 1u, 20u, 59u, 0x44E4F9AB4F10FC4AULL, 16u, 0x4B87F2F73C95D3D5ULL },
        { " </thi", 6, 10u, 1u, 20u, 65u, 0xDBC7C4641C3B4B09ULL, 12u, 0xE197742AFF680448ULL },
        { "nk><tool_", 9, 8u, 0u, 16u, 74u, 0xF72D2D0E74ABEA64ULL, 16u, 0x5BDD76153330FFEBULL },
        { "call>a->b caf\xC3\xA9 ", 16, 12u, 1u, 24u, 90u, 0x2473CC5A2A7E0DEAULL, 16u, 0x13B09F12D07FD313ULL },
        { "</tool_call>", 12, 0u, 0u, 32u, 96u, 0x69718A2C6AB264E0ULL, 16u, 0x838F6ECDD551C5EBULL },
        { "``", 2, 0u, 0u, 32u, 96u, 0x21F27DB811272C3AULL, 12u, 0x184F84F98DD9BF8CULL },
        { "`py\n", 4, 1u, 1u, 34u, 96u, 0xCF67EC08F388EF63ULL, 8u, 0x1A829A3C028747D2ULL },
        { "x = 1\n", 6, 1u, 1u, 34u, 96u, 0x85586D068E3B2994ULL, 12u, 0xE6249C0A003B6484ULL },
        { "```", 3, 0u, 0u, 32u, 96u, 0xBC76EA75799643B0ULL, 12u, 0x1226417B40AA0F33ULL },
        { "<|im_end|>", 10, 0u, 0u, 32u, 96u, 0x9A1A18AFF61A5550ULL, 16u, 0xF99ADC84458BBDF3ULL },
        { "after reset alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau",
          109, 0u, 0u, 32u, 96u, 0xFAA382861F70705DULL, 20u, 0xADF5922943E7419AULL },
    };

    NpackFlowGateConfig cfg{};
    cfg.default_mask   = 0u;
    cfg.fence_mask     = 1u;
    cfg.think_mask     = 2u;
    cfg.tool_call_mask = 4u;
    cfg.harness_mask   = 8u;
    NpackFlowGate fg(cfg);

    RadNpackPrefixStateTierA st{};
    npack_prefix_state_init(&st, 0u);

    for (size_t i = 0; i < 14; ++i) {
        uint64_t keys[kRadNpackMaxProbes] = {};
        uint32_t nk = 0u;
        const uint32_t mask = fg.step_token(
            st, reinterpret_cast<const uint8_t*>(kGolden[i].tok), kGolden[i].len,
            false, &st, keys, kRadNpackMaxProbes, &nk);
        uint8_t b128[128];
        npack_prefix_state_serialize(st, b128);
        const uint64_t b128_xxh = npack_xxhash64(b128, 128, 0);

        uint8_t kbytes[kRadNpackMaxProbes * 8];
        for (uint32_t j = 0; j < nk; ++j) {
            uint64_t v = keys[j];
            for (int b = 0; b < 8; ++b) kbytes[j * 8 + b] = static_cast<uint8_t>((v >> (b * 8)) & 0xFFu);
        }
        const uint64_t keys_xxh = npack_xxhash64(kbytes, static_cast<size_t>(nk) * 8u, 0);

        CHECK_EQ(mask, kGolden[i].mask);
        CHECK_EQ(st.fsm_depth, kGolden[i].depth);
        CHECK_EQ(st.fsm_flags, kGolden[i].flags);
        CHECK_EQ(st.rolling_len, kGolden[i].rlen);
        CHECK_EQ(b128_xxh, kGolden[i].b128_xxh);
        CHECK_EQ(nk, kGolden[i].n_keys);
        CHECK_EQ(keys_xxh, kGolden[i].keys_xxh);
    }
}

/* 11. Adversarial hardening regressions covering every Amazon Ergo 1.0 review finding. */
TEST(ergo_review_hardening_regressions) {
    /* A) Oversized token > kNpackMaxTokenBytes fails closed to NPK_FSM_OVERFLOW without OOM/UB. */
    {
        NpackFlowGate fg(NpackFlowGateConfig{});
        RadNpackPrefixStateTierA st{};
        npack_prefix_state_init(&st, 0u);
        const std::vector<uint8_t> huge(kNpackMaxTokenBytes + 1u, 'a');
        CHECK_EQ(fg.step_token(st, huge.data(), huge.size(), false, &st), 0u);
        CHECK((st.fsm_flags & NPK_FSM_OVERFLOW) != 0u);
        CHECK_EQ(st.active_mask, 0u);
        /* Direct wrapping size_t length also fails closed cleanly. */
        RadNpackPrefixStateTierA st2{};
        npack_prefix_state_init(&st2, 0u);
        const uint8_t b = 'x';
        CHECK_EQ(fg.step_token(st2, &b, std::numeric_limits<size_t>::max(), false, &st2), 0u);
        CHECK((st2.fsm_flags & NPK_FSM_OVERFLOW) != 0u);
    }

    /* B) combine_or = false uses innermost-active tag precedence instead of ORing outer tags. */
    {
        NpackFlowGateConfig cfg{};
        cfg.default_mask   = 0u;
        cfg.fence_mask     = 1u << 0;
        cfg.think_mask     = 1u << 1;
        cfg.tool_call_mask = 1u << 2;
        cfg.combine_or     = false;
        NpackFlowGate fg(cfg);
        RadNpackPrefixStateTierA st{};
        npack_prefix_state_init(&st, 0u);
        const std::string t1 = "<think>";
        CHECK_EQ(fg.step_token(st, reinterpret_cast<const uint8_t*>(t1.data()), t1.size(), false, &st),
                 1u << 1);
        const std::string t2 = "<tool_call>";
        CHECK_EQ(fg.step_token(st, reinterpret_cast<const uint8_t*>(t2.data()), t2.size(), false, &st),
                 1u << 2); /* innermost only, NOT (1<<1)|(1<<2) */
        const std::string t3 = "</tool_call>";
        CHECK_EQ(fg.step_token(st, reinterpret_cast<const uint8_t*>(t3.data()), t3.size(), false, &st),
                 1u << 1); /* back to outer <think> */
    }

    /* C) Run-aware 4-backtick fence toggles ONCE, and closing fence unwinds nested <think>. */
    {
        NpackFlowGateConfig cfg{};
        cfg.fence_mask = 1u << 0;
        cfg.think_mask = 1u << 1;
        NpackFlowGate fg(cfg);
        RadNpackPrefixStateTierA st{};
        npack_prefix_state_init(&st, 0u);
        const std::string f4 = "````md\n";
        CHECK_EQ(fg.step_token(st, reinterpret_cast<const uint8_t*>(f4.data()), f4.size(), false, &st),
                 1u << 0);
        CHECK_EQ(st.fsm_depth, 1u);
        /* Literal <think> example inside code fence, then closing ```` unwinds both cleanly! */
        const std::string inner = "<think>example\n";
        CHECK_EQ(fg.step_token(st, reinterpret_cast<const uint8_t*>(inner.data()), inner.size(), false, &st),
                 (1u << 0) | (1u << 1));
        const std::string close4 = "````\n";
        CHECK_EQ(fg.step_token(st, reinterpret_cast<const uint8_t*>(close4.data()), close4.size(), false, &st),
                 0u);
        CHECK_EQ(st.fsm_depth, 0u);
        /* Split 4-backtick: "``" + "``" also toggles ONCE, not twice. */
        const std::string p1 = "``", p2 = "``";
        CHECK_EQ(fg.step_token(st, reinterpret_cast<const uint8_t*>(p1.data()), p1.size(), false, &st), 0u);
        CHECK_EQ(fg.step_token(st, reinterpret_cast<const uint8_t*>(p2.data()), p2.size(), false, &st), 1u << 0);
        CHECK_EQ(st.fsm_depth, 1u);
    }

    /* D) Plain UTF-8 vocab (non-byte-level) preserves literal UTF-8 `é` (\xC3\xA9), `<|im_start|>`
     * is a boundary token, and `<0xNN>` marked RAD_TT_CONTROL decodes to its literal byte. */
    {
        VocabBuild vb;
        vb.kind = RAD_TOK_BPE;
        vb.tokens = {
            "<|endoftext|>",  /* 0: eos boundary */
            "<|im_start|>",   /* 1: chat turn boundary */
            "caf\xC3\xA9",    /* 2: plain UTF-8 (NOT GPT-2 byte-level) */
            "<0xFE>",         /* 3: hex byte marked CONTROL */
        };
        vb.types = { RAD_TT_CONTROL, RAD_TT_CONTROL, RAD_TT_NORMAL, RAD_TT_CONTROL };
        vb.eos = 0;
        Vocab vocab;
        CHECK_EQ(vocab.load(std::move(vb)), RAD_OK);

        NpackVocabRawBytes vrb;
        vrb.build_from_vocab(vocab);
        bool bnd = false;
        CHECK_EQ(std::string(vrb.token_bytes(1, 0, &bnd)), std::string(""));
        CHECK(bnd);
        CHECK_EQ(std::string(vrb.token_bytes(2, 1, &bnd)), std::string("caf\xC3\xA9"));
        CHECK(!bnd);
        CHECK_EQ(std::string(vrb.token_bytes(3, 2, &bnd)), std::string("\xFE", 1));
        CHECK(!bnd);
    }

    /* E) Deserialization rejects active NPK_TAG_NONE, unknown flags bits, and stack/flag mismatch. */
    {
        RadNpackPrefixStateTierA st{};
        npack_prefix_state_init(&st, 0u);
        uint8_t blob[128];
        npack_prefix_state_serialize(st, blob);
        std::string err;

        /* Active NPK_TAG_NONE (depth=1, tag[0]=0) rejected. */
        uint8_t b_none[128];
        std::memcpy(b_none, blob, 128);
        b_none[97] = 1u;
        b_none[100] = NPK_TAG_NONE;
        CHECK(!npack_prefix_state_deserialize(b_none, &st, &err));

        /* Unknown flag bit (0x80) rejected. */
        uint8_t b_unk[128];
        std::memcpy(b_unk, blob, 128);
        b_unk[98] = 0x80u;
        CHECK(!npack_prefix_state_deserialize(b_unk, &st, &err));

        /* Stack/flag mismatch (depth=1, tag[0]=THINK, flags=0 without IN_THINK) rejected. */
        uint8_t b_mis[128];
        std::memcpy(b_mis, blob, 128);
        b_mis[97] = 1u;
        b_mis[98] = 0u;
        b_mis[100] = NPK_TAG_THINK;
        CHECK(!npack_prefix_state_deserialize(b_mis, &st, &err));
    }

    /* F) max_keys = UINT32_MAX does NOT wrap to 0 in npack_extract_step_probe_keys. */
    {
        const std::string s = "alpha beta ";
        uint64_t keys[kRadNpackMaxProbes] = {};
        const uint32_t nk = npack_extract_step_probe_keys(
            reinterpret_cast<const uint8_t*>(s.data()), s.size(), 0, false,
            keys, std::numeric_limits<uint32_t>::max());
        CHECK_EQ(nk, 2u);
        CHECK(keys[0] != 0ULL && keys[1] != 0ULL);
    }

    /* G) Event-cap overflow discards partial TopReset (fail-closed), and unwinding nested
     * [FENCE, NN_COMPLETION] on closing fence clears NPK_FSM_IN_HARNESS cleanly. */
    {
        NpackFlowGateConfig cfg{};
        cfg.fence_mask   = 1u << 0;
        cfg.harness_mask = 1u << 3;
        NpackFlowGate fg(cfg);

        /* Event-cap overflow with an early <|im_end|> + <tool_call> MUST stay fail-closed! */
        std::string flood = "<|im_end|><tool_call>";
        for (size_t i = 0; i < kNpackMaxEventsPerToken + 10u; ++i) flood += "<think>";
        RadNpackPrefixStateTierA st{};
        npack_prefix_state_init(&st, 0u);
        CHECK_EQ(fg.step_token(st, reinterpret_cast<const uint8_t*>(flood.data()), flood.size(),
                               false, &st), 0u);
        CHECK((st.fsm_flags & NPK_FSM_OVERFLOW) != 0u);
        CHECK_EQ(st.active_mask, 0u);

        /* Unwinding [FENCE, NN_COMPLETION] when fence closes clears NPK_FSM_IN_HARNESS! */
        RadNpackPrefixStateTierA st2{};
        npack_prefix_state_init(&st2, 0u);
        const std::string open_both = "```txt\n<nn_completion>";
        CHECK_EQ(fg.step_token(st2, reinterpret_cast<const uint8_t*>(open_both.data()),
                               open_both.size(), false, &st2), (1u << 0) | (1u << 3));
        const std::string close_fence = "\n```";
        CHECK_EQ(fg.step_token(st2, reinterpret_cast<const uint8_t*>(close_fence.data()),
                               close_fence.size(), false, &st2), 0u);
        CHECK_EQ(st2.fsm_depth, 0u);
        CHECK((st2.fsm_flags & NPK_FSM_IN_HARNESS) == 0u);
    }
}

RAD_TEST_MAIN()
