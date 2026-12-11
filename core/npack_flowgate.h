/* npack_flowgate.h -- Tokenizer-agnostic UTF-8 dual-hash n-gram probe extractor and Tier-A
 * FlowGate structural boundary FSM for npack v1 Universal Ring Bus.
 *
 * OMNI-ONLY — DO NOT UPSTREAM
 *
 * Implements the C++20 runtime counterpart of:
 *   - qwen4_hats_v3/npack_v1/utf8_ngram.py (XXH64 0->1 remap, VocabRawBytes dynamic BOS `▁` strip,
 *     96 B rolling buffer with byte-0 truncation discard, delimiter-preserving lexeme segmentation,
 *     <=4 completed + open-trailing >=3 B dual-hash exact & ASCII-casefold probes)
 *   - qwen4_hats_v3/npack_v1/flow_gate.py (post-token mask[t]=FSM(state_after_token_t), fixed-depth
 *     8 structural tag stack with fail-closed NPK_FSM_OVERFLOW, 128 B / 192 B prefix-state POD
 *     serialization, and DFlash2 spec_parent[i] speculative-tree evaluation)
 *
 * Does NOT modify abi/rad_abi.h (RAD_ABI_VERSION stays 50).
 */
#pragma once

#include "../abi/omni_npack_format.h"
#include "../kernelcommon/npack/npack_wire.h"
#include "util/json.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace rad {

class Vocab;

/* Dual-hash seeds matching utf8_ngram.py (ASCII "RINGEXAC" and "RINGCASE"). */
static constexpr uint64_t kNpackHashSeedExact    = 0x52494E4745584143ULL;
static constexpr uint64_t kNpackHashSeedCasefold = 0x52494E4743415345ULL;

static constexpr uint32_t kNpackMaxCompletedPerToken   = 4u;
static constexpr uint32_t kNpackOpenTrailingMinBytes   = 3u;
static constexpr uint32_t kNpackDefaultNgramOrders[2]  = { 2u, 3u };
static constexpr size_t   kNpackMaxTokenBytes          = 64u * 1024u;
static constexpr size_t   kNpackMaxSegmentBytes        = 16u * 1024u * 1024u;
static constexpr size_t   kNpackMaxEventsPerToken      = 256u;

/* ================================================================== XXH64 & dual-hash */

/* Exact bit-for-bit standard 64-bit XXH64 (little-endian, unaligned-safe). */
uint64_t npack_xxhash64(const uint8_t* data, size_t len, uint64_t seed = 0);

/* XXH64 with 0 -> 1 sentinel remap (0 is strictly reserved for empty open-addressed HT buckets). */
uint64_t npack_xxhash64_nonzero(const uint8_t* data, size_t len, uint64_t seed = 0);

/* Hash a lexeme n-gram tuple under Head 0 (raw exact UTF-8 bytes) or Head 1 (ASCII-only casefold:
 * A-Z -> a-z, non-ASCII bytes 0x80..0xFF verbatim). Uses unit separator 0x1F + {order, head} tag
 * and remaps 0 -> 1. Returns 0 only on invalid order (0) or invalid head (> 1). */
uint64_t npack_hash_lexeme_ngram(const std::string_view* lexemes, size_t order, uint8_t head);

/* ================================================================== VocabRawBytes LUT */

/* Split-UTF-8-safe per-token raw byte lookup table.
 *
 * - Converts GPT-2 byte-level BPE unicode chars back to original raw bytes, SentencePiece `▁` to
 *   0x20, and `<0xNN>` hex tokens to their literal byte, preserving split multi-byte UTF-8 without
 *   calling per-token UTF-8 decoding or NFC normalization.
 * - NEVER strips leading `▁` statically in the table; `token_bytes(tid, pos, ...)` strips a single
 *   leading 0x20 dynamically ONLY when `is_sentencepiece() && pos == 0`.
 * - Boundary tokens (BOS/EOS/EOT/PAD/<|im_end|>/<|endoftext|>/<eos>/</s>) return empty bytes and
 *   `*is_boundary = true`. Structural special tags like `<think>`, `</think>`, `<tool_call>`,
 *   `</tool_call>`, `<nn_completion>` keep their literal UTF-8 bytes so FlowGate & probes see them.
 */
class NpackVocabRawBytes {
public:
    NpackVocabRawBytes() = default;

    /* Build directly from a loaded Radiance Vocab. */
    void build_from_vocab(const Vocab& vocab);

    /* Build from an explicit raw byte table (for unit tests and Python fixture parity). */
    void build_from_raw_table(const std::vector<std::string>& raw_table,
                              bool is_sentencepiece,
                              const std::vector<int32_t>& boundary_token_ids = {},
                              const std::vector<int32_t>& special_token_ids = {});

    void clear();

    bool   empty()            const { return offsets_.size() <= 1; }
    size_t vocab_size()       const { return offsets_.empty() ? 0u : offsets_.size() - 1u; }
    bool   is_sentencepiece() const { return is_sentencepiece_; }

    /* O(1), zero-allocation lookup. Applies dynamic SP `▁` strip strictly when `pos == 0`. */
    std::string_view token_bytes(int32_t tid, uint64_t pos, bool* is_boundary = nullptr) const;

    bool is_boundary_token(int32_t tid) const;
    bool is_special_token(int32_t tid)  const;

private:
    static constexpr uint8_t kFlagBoundary = 1u << 0;
    static constexpr uint8_t kFlagSpecial  = 1u << 1;

    bool                  is_sentencepiece_ = false;
    std::vector<uint8_t>  pool_;
    std::vector<uint32_t> offsets_; /* length = vocab_size + 1 */
    std::vector<uint8_t>  flags_;   /* length = vocab_size */
};

/* ================================================================== Lexeme segmentation & probes */

struct NpackLexemeSpan {
    uint32_t start   = 0;
    uint32_t end     = 0;
    bool     is_word = false;
};

/* Delimiter-preserving lexeme segmentation over raw UTF-8 bytes (zero UTF-8 decode crashes).
 * Returns total number of lexemes emitted (written up to `out_cap` into `out`). */
size_t npack_segment_lexemes(const uint8_t* buf, size_t len, bool discard_byte0,
                             NpackLexemeSpan* out, size_t out_cap);

struct NpackProbeItem {
    uint32_t end_byte        = 0;
    uint8_t  order           = 0;
    bool     is_open_trailing = false;
    uint64_t key_exact       = 0; /* Head 0 (exact raw UTF-8 bytes) */
    uint64_t key_casefold    = 0; /* Head 1 (ASCII-only casefold) */
};

/* Extract detailed probe items for a single token step on the rolling buffer.
 * Mirrors utf8_ngram.py::extract_step_probe_ngrams() + dual-hash Head 0 / Head 1.
 * Returns number of probe items written (up to `out_cap`). */
uint32_t npack_extract_step_probes(const uint8_t* buf, size_t len, size_t prev_end, bool saturated,
                                   NpackProbeItem* out, uint32_t out_cap,
                                   const uint8_t* orders = nullptr, size_t n_orders = 0,
                                   uint32_t max_completed = kNpackMaxCompletedPerToken,
                                   uint32_t open_trailing_min_bytes = kNpackOpenTrailingMinBytes);

/* Flatten detailed step probes into `out_keys` (Head 0 exact, then Head 1 casefold per probe)
 * ready for staging into `d_npack_probe_keys[t, 0..kRadNpackMaxProbes)`.
 * Unused entries up to `max_keys` are NOT touched; returns count of keys written (`<= max_keys`). */
uint32_t npack_extract_step_probe_keys(const uint8_t* buf, size_t len, size_t prev_end,
                                       bool saturated, uint64_t* out_keys, uint32_t max_keys,
                                       const uint8_t* orders = nullptr, size_t n_orders = 0);

/* ================================================================== Prefix state POD helpers */

void npack_prefix_state_init(RadNpackPrefixStateTierA* st, uint32_t default_mask = 0);
void npack_prefix_state_full_init(RadNpackPrefixStateFull* st, uint32_t default_mask = 0);

/* Canonical 128-byte little-endian serialization matching flow_gate.py (`<96sBBBB8BI16s`). */
void npack_prefix_state_serialize(const RadNpackPrefixStateTierA& st, uint8_t out[128]);

/* Fail-closed 128-byte deserialization. Rejects corrupt rolling_len (>96), fsm_depth (>8), or
 * unknown active tag codes; forces active_mask=0 when NPK_FSM_OVERFLOW is set. */
bool npack_prefix_state_deserialize(const uint8_t in[128], RadNpackPrefixStateTierA* out,
                                    std::string* err = nullptr);

/* Canonical 192-byte little-endian serialization (128 B Tier-A + 64 B finite flow_ema[16]). */
void npack_prefix_state_full_serialize(const RadNpackPrefixStateFull& st, uint8_t out[192]);
bool npack_prefix_state_full_deserialize(const uint8_t in[192], RadNpackPrefixStateFull* out,
                                         std::string* err = nullptr);

/* ================================================================== Tier-A FlowGate FSM */

struct NpackFlowGateConfig {
    uint32_t default_mask   = 0u;
    uint32_t fence_mask     = 1u << 0;
    uint32_t think_mask     = 0u;
    uint32_t tool_call_mask = 1u << 0;
    uint32_t harness_mask   = 1u << 0;
    bool     combine_or     = true;
};

/* Parse optional `flow_gate` config object from an NPK1 manifest JSON object. */
bool npack_flowgate_config_from_json(const Json& obj, NpackFlowGateConfig* out);

/* Token-deterministic Tier-A structural boundary FSM + integrated rolling-buffer probe extractor.
 *
 * Guarantees:
 *   1. Post-token semantics: `mask[t] = FSM(state_after_token_t)`, so closing delimiters
 *      (``` / </think> / </tool_call> / </nn_completion>) snap their Ring bit OFF on token `t`
 *      itself with zero 1-token closing-delimiter bleed onto token `t+1`.
 *   2. Fail-closed depth overflow: nesting beyond `NPK_FSM_MAX_DEPTH` (8) sets `NPK_FSM_OVERFLOW`
 *      and forces `active_mask = 0` until a verified top-level boundary reset clears the stack.
 *   3. Raw-byte safety: never calls UTF-8 decoding; malformed byte sequences never crash or throw.
 *   4. Non-mutating / aliasing-safe step & DFlash2 speculative-tree evaluation (`spec_parent[i]`).
 */
class NpackFlowGate {
public:
    explicit NpackFlowGate(NpackFlowGateConfig cfg = {}) : cfg_(cfg) {}

    const NpackFlowGateConfig& config() const { return cfg_; }
    void set_config(const NpackFlowGateConfig& cfg) { cfg_ = cfg; }

    /* Verified top-level boundary reset (EOS / <|im_end|> / <|im_start|>) clearing stack & overflow. */
    void reset_top_level(RadNpackPrefixStateTierA* st) const;

    /* Advance Tier-A FSM by one token's raw bytes and optionally emit its dual-hash probe keys.
     * Does NOT mutate `state` (aliasing `&state == next_state` is safe).
     * Returns `mask_t = next_state->active_mask`. */
    uint32_t step_token(const RadNpackPrefixStateTierA& state,
                        const uint8_t* raw_bytes, size_t raw_len,
                        bool is_boundary_reset,
                        RadNpackPrefixStateTierA* next_state,
                        uint64_t* out_probe_keys = nullptr,
                        uint32_t max_probe_keys = 0,
                        uint32_t* out_n_probes = nullptr,
                        const uint8_t* orders = nullptr,
                        size_t n_orders = 0) const;

    /* Convenience wrapper resolving `tid` through `vocab` with dynamic BOS `▁` strip at `pos == 0`. */
    uint32_t step_token_id(const RadNpackPrefixStateTierA& state,
                           int32_t tid, uint64_t pos,
                           const NpackVocabRawBytes& vocab,
                           RadNpackPrefixStateTierA* next_state,
                           uint64_t* out_probe_keys = nullptr,
                           uint32_t max_probe_keys = 0,
                           uint32_t* out_n_probes = nullptr,
                           const uint8_t* orders = nullptr,
                           size_t n_orders = 0) const;

    /* Evaluate a DFlash2 / speculative tree indexed by `spec_parent[i]`.
     * `spec_parent[i] == -1` branches from `root_state`; `0 <= spec_parent[i] < i` branches from
     * `out_states[spec_parent[i]]`. Returns false on invalid/cyclic `spec_parent` without UB.
     * If `out_probe_keys != nullptr`, writes `probe_stride` u64 keys per node (zero-padded). */
    bool step_speculative_tree(const RadNpackPrefixStateTierA& root_state,
                               const std::string_view* node_raw_bytes,
                               const uint8_t* node_is_boundary,
                               const int32_t* spec_parent,
                               size_t n_nodes,
                               RadNpackPrefixStateTierA* out_states,
                               uint32_t* out_masks,
                               uint64_t* out_probe_keys = nullptr,
                               uint32_t probe_stride = 0,
                               uint32_t* out_n_probes = nullptr,
                               std::string* err = nullptr) const;

private:
    void recompute_flags_and_mask(RadNpackPrefixStateTierA* st) const;
    void push_tag(RadNpackPrefixStateTierA* st, uint8_t tag) const;
    void pop_tag(RadNpackPrefixStateTierA* st, uint8_t tag) const;

    NpackFlowGateConfig cfg_{};
};

}  /* namespace rad */
