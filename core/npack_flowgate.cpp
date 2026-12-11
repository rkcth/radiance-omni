/* npack_flowgate.cpp -- Tokenizer-agnostic UTF-8 dual-hash n-gram probe extractor and Tier-A
 * FlowGate structural boundary FSM for npack v1 Universal Ring Bus.
 *
 * OMNI-ONLY — DO NOT UPSTREAM
 */
#include "npack_flowgate.h"

#include "rad_format.h"
#include "text/tokenizer.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <unordered_set>

namespace rad {

namespace {

/* ================================================================== XXH64 constants & helpers */

constexpr uint64_t kPrime64_1 = 0x9E3779B185EBCA87ULL;
constexpr uint64_t kPrime64_2 = 0xC2B2AE3D27D4EB4FULL;
constexpr uint64_t kPrime64_3 = 0x165667B19E3779F9ULL;
constexpr uint64_t kPrime64_4 = 0x85EBCA77C2B2AE63ULL;
constexpr uint64_t kPrime64_5 = 0x27D4EB2F165667C5ULL;

inline uint64_t rotl64(uint64_t x, unsigned r) {
    return (x << r) | (x >> (64u - r));
}

inline uint64_t read_le64(const uint8_t* p) {
    uint64_t v = 0;
    std::memcpy(&v, p, sizeof(v));
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    v = __builtin_bswap64(v);
#endif
    return v;
}

inline uint32_t read_le32(const uint8_t* p) {
    uint32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    v = __builtin_bswap32(v);
#endif
    return v;
}

inline void write_le32(uint8_t* p, uint32_t v) {
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    v = __builtin_bswap32(v);
#endif
    std::memcpy(p, &v, sizeof(v));
}

inline uint64_t xxh64_round(uint64_t acc, uint64_t inp) {
    acc += inp * kPrime64_2;
    acc = rotl64(acc, 31u);
    return acc * kPrime64_1;
}

inline uint64_t xxh64_merge_round(uint64_t acc, uint64_t val) {
    val = xxh64_round(0u, val);
    acc ^= val;
    return acc * kPrime64_1 + kPrime64_4;
}

/* ================================================================== Byte classification tables */

constexpr std::array<uint8_t, 256> make_byte_class_table() {
    std::array<uint8_t, 256> t{};
    for (int b = 0; b < 256; ++b) {
        if (b == 0x20 || b == 0x09 || b == 0x0A || b == 0x0D || b == 0x0B || b == 0x0C) {
            t[(size_t)b] = 0u; /* whitespace */
        } else if (b >= 0x80 || (b >= 0x30 && b <= 0x39) ||
                   (b >= 0x41 && b <= 0x5A) || (b >= 0x61 && b <= 0x7A)) {
            t[(size_t)b] = 1u; /* word (ASCII alnum or non-ASCII UTF-8 byte) */
        } else {
            t[(size_t)b] = 2u; /* structural delimiter / punctuation */
        }
    }
    return t;
}

constexpr std::array<uint8_t, 256> kByteClass = make_byte_class_table();

inline bool is_compound_punct(uint8_t a, uint8_t b) {
    switch (a) {
        case '-': return b == '-' || b == '>';
        case '_': return b == '_';
        case ':': return b == ':';
        case '=': return b == '>' || b == '=';
        case '<': return b == '=' || b == '/';
        case '>': return b == '=';
        case '!': return b == '=';
        case '/': return b == '>';
        case '&': return b == '&';
        case '|': return b == '|';
        default:  return false;
    }
}

inline bool is_compound_prefix_byte(uint8_t a) {
    switch (a) {
        case '-': case '_': case ':': case '=': case '<':
        case '>': case '!': case '/': case '&': case '|':
            return true;
        default:
            return false;
    }
}

inline uint8_t ascii_lower_byte(uint8_t b) {
    return (b >= 'A' && b <= 'Z') ? static_cast<uint8_t>(b + 32u) : b;
}

/* ================================================================== GPT-2 byte-level BPE inverse */

/* Inverse of GPT-2's bytes_to_unicode() table (codepoints 0..323 -> raw byte 0..255, or -1). */
struct Gpt2UnicodeToByte {
    std::array<int16_t, 384> cp_to_byte{};

    Gpt2UnicodeToByte() {
        cp_to_byte.fill(-1);
        std::array<bool, 256> present{};
        auto add_range = [&](int lo, int hi) {
            for (int b = lo; b <= hi; ++b) {
                present[(size_t)b] = true;
                cp_to_byte[(size_t)b] = static_cast<int16_t>(b);
            }
        };
        add_range(0x21, 0x7E); /* '!' .. '~' */
        add_range(0xA1, 0xAC); /* '¡' .. '¬' */
        add_range(0xAE, 0xFF); /* '®' .. 'ÿ' */
        int n = 0;
        for (int b = 0; b < 256; ++b) {
            if (!present[(size_t)b]) {
                cp_to_byte[(size_t)(256 + n)] = static_cast<int16_t>(b);
                ++n;
            }
        }
    }
};

const Gpt2UnicodeToByte& gpt2_table() {
    static const Gpt2UnicodeToByte kTable;
    return kTable;
}

/* Decode one UTF-8 codepoint; returns false on invalid UTF-8. */
bool decode_utf8_cp(const uint8_t* p, size_t len, size_t* pos, uint32_t* out_cp) {
    const size_t i = *pos;
    if (i >= len) return false;
    const uint8_t c0 = p[i];
    if (c0 < 0x80u) {
        *out_cp = c0;
        *pos = i + 1;
        return true;
    }
    if ((c0 & 0xE0u) == 0xC0u) {
        if (i + 1 >= len) return false;
        const uint8_t c1 = p[i + 1];
        if ((c1 & 0xC0u) != 0x80u) return false;
        const uint32_t cp = ((uint32_t)(c0 & 0x1Fu) << 6) | (uint32_t)(c1 & 0x3Fu);
        if (cp < 0x80u) return false;
        *out_cp = cp;
        *pos = i + 2;
        return true;
    }
    if ((c0 & 0xF0u) == 0xE0u) {
        if (i + 2 >= len) return false;
        const uint8_t c1 = p[i + 1], c2 = p[i + 2];
        if ((c1 & 0xC0u) != 0x80u || (c2 & 0xC0u) != 0x80u) return false;
        const uint32_t cp = ((uint32_t)(c0 & 0x0Fu) << 12) |
                            ((uint32_t)(c1 & 0x3Fu) << 6) |
                            (uint32_t)(c2 & 0x3Fu);
        if (cp < 0x800u || (cp >= 0xD800u && cp <= 0xDFFFu)) return false;
        *out_cp = cp;
        *pos = i + 3;
        return true;
    }
    if ((c0 & 0xF8u) == 0xF0u) {
        if (i + 3 >= len) return false;
        const uint8_t c1 = p[i + 1], c2 = p[i + 2], c3 = p[i + 3];
        if ((c1 & 0xC0u) != 0x80u || (c2 & 0xC0u) != 0x80u || (c3 & 0xC0u) != 0x80u) return false;
        const uint32_t cp = ((uint32_t)(c0 & 0x07u) << 18) |
                            ((uint32_t)(c1 & 0x3Fu) << 12) |
                            ((uint32_t)(c2 & 0x3Fu) << 6) |
                            (uint32_t)(c3 & 0x3Fu);
        if (cp < 0x10000u || cp > 0x10FFFFu) return false;
        *out_cp = cp;
        *pos = i + 4;
        return true;
    }
    return false;
}

bool try_decode_gpt2_bpe(const std::string& tok, std::string* out) {
    if (tok.empty()) return false;
    const auto& tbl = gpt2_table();
    std::string res;
    res.reserve(tok.size());
    const auto* p = reinterpret_cast<const uint8_t*>(tok.data());
    size_t pos = 0;
    while (pos < tok.size()) {
        uint32_t cp = 0;
        if (!decode_utf8_cp(p, tok.size(), &pos, &cp)) return false;
        if (cp >= tbl.cp_to_byte.size()) return false;
        const int16_t b = tbl.cp_to_byte[(size_t)cp];
        if (b < 0) return false;
        res.push_back(static_cast<char>(static_cast<uint8_t>(b)));
    }
    *out = std::move(res);
    return true;
}

int parse_hex_byte_token(const std::string& tok) {
    if (tok.size() != 6 || tok[0] != '<' || tok[1] != '0' || tok[2] != 'x' || tok[5] != '>') {
        return -1;
    }
    auto hex = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    const int hi = hex(tok[3]);
    const int lo = hex(tok[4]);
    if (hi < 0 || lo < 0) return -1;
    return (hi << 4) | lo;
}

std::string replace_sp_metaspace(const std::string& tok) {
    /* UTF-8 encoding of U+2581 '▁' is E2 96 81. */
    static constexpr const char kSp[] = "\xE2\x96\x81";
    std::string out;
    out.reserve(tok.size());
    size_t i = 0;
    while (i < tok.size()) {
        if (i + 3 <= tok.size() && std::memcmp(tok.data() + i, kSp, 3) == 0) {
            out.push_back(' ');
            i += 3;
        } else {
            out.push_back(tok[i]);
            ++i;
        }
    }
    return out;
}

/* ================================================================== FlowGate markers */

enum class MarkerKind : uint8_t {
    Fence       = 0,
    Open        = 1,
    Close       = 2,
    HarnessHint = 3,
    TopReset    = 4,
};

struct FlowMarker {
    const char* bytes;
    size_t      len;
    MarkerKind  kind;
    uint8_t     tag;
};

/* Exact ordered marker list matching flow_gate.py::_OPEN_CLOSE_MARKERS. */
constexpr FlowMarker kOpenCloseMarkers[] = {
    { "```",              3,  MarkerKind::Fence,       NPK_TAG_FENCE         },
    { "<think>",          7,  MarkerKind::Open,        NPK_TAG_THINK         },
    { "</think>",         8,  MarkerKind::Close,       NPK_TAG_THINK         },
    { "<tool_call>",      11, MarkerKind::Open,        NPK_TAG_TOOL_CALL     },
    { "</tool_call>",     12, MarkerKind::Close,       NPK_TAG_TOOL_CALL     },
    { "<nn_completion>",  15, MarkerKind::Open,        NPK_TAG_NN_COMPLETION },
    { "</nn_completion>", 16, MarkerKind::Close,       NPK_TAG_NN_COMPLETION },
    { "nimblenewt__",     12, MarkerKind::HarnessHint, NPK_TAG_NONE          },
    { "<|im_end|>",       10, MarkerKind::TopReset,    NPK_TAG_NONE          },
    { "<|im_start|>",     12, MarkerKind::TopReset,    NPK_TAG_NONE          },
};

struct MarkerEvent {
    size_t     end_pos;
    MarkerKind kind;
    uint8_t    tag;
};

/* Naive memmem-equivalent over bounded byte slice (zero C library portability issues). */
size_t find_bytes(const uint8_t* haystack, size_t hlen, size_t from,
                  const uint8_t* needle, size_t nlen) {
    if (nlen == 0 || nlen > hlen || from > hlen - nlen) return std::string::npos;
    const size_t limit = hlen - nlen;
    for (size_t i = from; i <= limit; ++i) {
        if (haystack[i] == needle[0] &&
            (nlen == 1 || std::memcmp(haystack + i + 1, needle + 1, nlen - 1) == 0)) {
            return i;
        }
    }
    return std::string::npos;
}

constexpr uint8_t kNpackFsmKnownFlagsMask =
    NPK_FSM_OVERFLOW | NPK_FSM_IN_FENCE | NPK_FSM_IN_THINK |
    NPK_FSM_IN_TOOL | NPK_FSM_IN_HARNESS | NPK_FSM_ROLLING_SATURATED;

bool valid_active_tag_code(uint8_t tag) {
    return tag >= NPK_TAG_FENCE && tag <= NPK_TAG_NN_COMPLETION;
}

}  /* anonymous namespace */

/* ================================================================== XXH64 & dual-hash */

uint64_t npack_xxhash64(const uint8_t* data, size_t len, uint64_t seed) {
    if (!data && len > 0) return 0;
    size_t p = 0;
    uint64_t h64 = 0;

    if (len >= 32) {
        uint64_t v1 = seed + kPrime64_1 + kPrime64_2;
        uint64_t v2 = seed + kPrime64_2;
        uint64_t v3 = seed;
        uint64_t v4 = seed - kPrime64_1;
        const size_t limit = len - 32;
        while (p <= limit) {
            v1 = xxh64_round(v1, read_le64(data + p + 0));
            v2 = xxh64_round(v2, read_le64(data + p + 8));
            v3 = xxh64_round(v3, read_le64(data + p + 16));
            v4 = xxh64_round(v4, read_le64(data + p + 24));
            p += 32;
        }
        h64 = rotl64(v1, 1u) + rotl64(v2, 7u) + rotl64(v3, 12u) + rotl64(v4, 18u);
        h64 = xxh64_merge_round(h64, v1);
        h64 = xxh64_merge_round(h64, v2);
        h64 = xxh64_merge_round(h64, v3);
        h64 = xxh64_merge_round(h64, v4);
    } else {
        h64 = seed + kPrime64_5;
    }

    h64 += static_cast<uint64_t>(len);

    while (p + 8 <= len) {
        const uint64_t k1 = read_le64(data + p);
        h64 ^= xxh64_round(0u, k1);
        h64 = rotl64(h64, 27u) * kPrime64_1 + kPrime64_4;
        p += 8;
    }

    if (p + 4 <= len) {
        const uint64_t k1 = static_cast<uint64_t>(read_le32(data + p));
        h64 ^= k1 * kPrime64_1;
        h64 = rotl64(h64, 23u) * kPrime64_2 + kPrime64_3;
        p += 4;
    }

    while (p < len) {
        h64 ^= static_cast<uint64_t>(data[p]) * kPrime64_5;
        h64 = rotl64(h64, 11u) * kPrime64_1;
        ++p;
    }

    h64 ^= h64 >> 33;
    h64 *= kPrime64_2;
    h64 ^= h64 >> 29;
    h64 *= kPrime64_3;
    h64 ^= h64 >> 32;
    return h64;
}

uint64_t npack_xxhash64_nonzero(const uint8_t* data, size_t len, uint64_t seed) {
    const uint64_t h = npack_xxhash64(data, len, seed);
    return h == 0u ? 1u : h;
}

uint64_t npack_hash_lexeme_ngram(const std::string_view* lexemes, size_t order, uint8_t head) {
    if (!lexemes || order == 0 || head > 1u) return 0u;
    size_t total = 2u + (order > 1 ? order - 1 : 0);
    for (size_t i = 0; i < order; ++i) {
        if (lexemes[i].size() > std::numeric_limits<size_t>::max() - total) return 0u;
        total += lexemes[i].size();
    }

    const uint64_t seed = (head == 0u) ? kNpackHashSeedExact : kNpackHashSeedCasefold;
    uint8_t stack_buf[256];
    std::vector<uint8_t> heap_buf;
    uint8_t* dst = stack_buf;
    if (total > sizeof(stack_buf)) {
        heap_buf.resize(total);
        dst = heap_buf.data();
    }

    size_t off = 0;
    dst[off++] = static_cast<uint8_t>(order & 0xFFu);
    dst[off++] = static_cast<uint8_t>(head & 0xFFu);
    for (size_t i = 0; i < order; ++i) {
        if (i > 0) dst[off++] = 0x1Fu;
        const auto* src = reinterpret_cast<const uint8_t*>(lexemes[i].data());
        const size_t slen = lexemes[i].size();
        if (head == 0u) {
            if (slen > 0) std::memcpy(dst + off, src, slen);
        } else {
            for (size_t j = 0; j < slen; ++j) {
                dst[off + j] = ascii_lower_byte(src[j]);
            }
        }
        off += slen;
    }
    return npack_xxhash64_nonzero(dst, total, seed);
}

/* ================================================================== NpackVocabRawBytes */

void NpackVocabRawBytes::clear() {
    is_sentencepiece_ = false;
    pool_.clear();
    offsets_.clear();
    flags_.clear();
}

void NpackVocabRawBytes::build_from_raw_table(const std::vector<std::string>& raw_table,
                                              bool is_sentencepiece,
                                              const std::vector<int32_t>& boundary_token_ids,
                                              const std::vector<int32_t>& special_token_ids) {
    clear();
    is_sentencepiece_ = is_sentencepiece;
    const size_t n = raw_table.size();
    offsets_.resize(n + 1, 0u);
    flags_.assign(n, 0u);

    for (int32_t id : special_token_ids) {
        if (id >= 0 && static_cast<size_t>(id) < n) flags_[(size_t)id] |= kFlagSpecial;
    }
    for (int32_t id : boundary_token_ids) {
        if (id >= 0 && static_cast<size_t>(id) < n) {
            flags_[(size_t)id] |= (kFlagBoundary | kFlagSpecial);
        }
    }

    size_t total_bytes = 0;
    for (size_t i = 0; i < n; ++i) {
        if ((flags_[i] & kFlagBoundary) == 0u) total_bytes += raw_table[i].size();
    }
    pool_.reserve(total_bytes);

    for (size_t i = 0; i < n; ++i) {
        offsets_[i] = static_cast<uint32_t>(pool_.size());
        if ((flags_[i] & kFlagBoundary) == 0u && !raw_table[i].empty()) {
            const auto* p = reinterpret_cast<const uint8_t*>(raw_table[i].data());
            pool_.insert(pool_.end(), p, p + raw_table[i].size());
        }
    }
    offsets_[n] = static_cast<uint32_t>(pool_.size());
}

void NpackVocabRawBytes::build_from_vocab(const Vocab& vocab) {
    clear();
    if (!vocab.ready() || vocab.n_tokens() <= 0) return;

    const size_t n = static_cast<size_t>(vocab.n_tokens());
    std::vector<uint8_t> is_bnd(n, 0u);
    std::vector<uint8_t> is_spc(n, 0u);

    auto mark_bnd = [&](int32_t id) {
        if (id >= 0 && static_cast<size_t>(id) < n) {
            is_bnd[(size_t)id] = 1u;
            is_spc[(size_t)id] = 1u;
        }
    };
    auto mark_spc = [&](int32_t id) {
        if (id >= 0 && static_cast<size_t>(id) < n) is_spc[(size_t)id] = 1u;
    };

    mark_bnd(vocab.bos());
    mark_bnd(vocab.eos());
    mark_bnd(vocab.eot());
    mark_bnd(vocab.pad());
    for (int32_t id : vocab.eog()) mark_bnd(id);
    for (int32_t id : vocab.special_ids()) mark_spc(id);

    static constexpr const char* kNamedBoundary[] = {
        "<|im_end|>", "<|im_start|>", "<|endoftext|>", "<eos>", "</s>"
    };
    for (const char* name : kNamedBoundary) {
        const int32_t id = vocab.find(name);
        if (id >= 0) mark_bnd(id);
    }

    size_t sp_hits = 0;
    size_t bpe_hits = 0;
    for (size_t i = 0; i < n; ++i) {
        const uint8_t ty = vocab.type((int32_t)i);
        if (ty == RAD_TT_CONTROL || ty == RAD_TT_UNKNOWN || ty == RAD_TT_USER_DEFINED) {
            is_spc[i] = 1u;
        }
        const std::string& t = vocab.text((int32_t)i);
        if (t.find("\xE2\x96\x81") != std::string::npos) ++sp_hits;
        if (t.find("\xC4\xA0") != std::string::npos) ++bpe_hits;
    }

    bool has_byte_level_step = false;
    for (const VocabStep& s : vocab.steps()) {
        if (s.kind == RAD_PRE_BYTELEVEL || s.kind == RAD_DEC_BYTELEVEL) {
            has_byte_level_step = true;
            break;
        }
    }

    const bool is_sp = (sp_hits > bpe_hits && sp_hits > 100u) ||
                       (vocab.kind() == RAD_TOK_UNIGRAM && sp_hits > bpe_hits && sp_hits > 0u);
    const bool is_gpt2_byte_bpe = !is_sp && (has_byte_level_step || bpe_hits > 0u);

    std::vector<std::string> raw_table(n);
    std::vector<int32_t> boundary_ids;
    std::vector<int32_t> special_ids;

    for (size_t i = 0; i < n; ++i) {
        if (is_spc[i]) special_ids.push_back((int32_t)i);
        if (is_bnd[i]) {
            boundary_ids.push_back((int32_t)i);
            continue;
        }
        const std::string& tok = vocab.text((int32_t)i);
        if (tok.empty()) continue;

        /* Decode explicit byte tokens (<0xNN> / RAD_TT_BYTE) BEFORE special-tag filtering so a
         * byte token marked CONTROL/USER_DEFINED never leaks as literal "<0xNN>" text. */
        const int32_t tb = vocab.token_byte((int32_t)i);
        if (tb >= 0 && tb <= 255) {
            raw_table[i].assign(1, static_cast<char>(static_cast<uint8_t>(tb)));
            continue;
        }
        const int hex_b = parse_hex_byte_token(tok);
        if (hex_b >= 0) {
            raw_table[i].assign(1, static_cast<char>(static_cast<uint8_t>(hex_b)));
            continue;
        }

        if (is_spc[i]) {
            /* Keep structural special tags like <think>, </think>, <tool_call>, </tool_call>,
             * <nn_completion> as literal UTF-8 bytes so FlowGate & lexical probes observe them. */
            if (tok.size() >= 2 && tok.front() == '<' && tok.back() == '>' && tok[1] != '|') {
                raw_table[i] = tok;
            }
            continue;
        }

        if (is_sp) {
            raw_table[i] = replace_sp_metaspace(tok);
        } else if (is_gpt2_byte_bpe) {
            std::string decoded;
            if (try_decode_gpt2_bpe(tok, &decoded)) {
                raw_table[i] = std::move(decoded);
            } else {
                raw_table[i] = tok;
            }
        } else {
            /* Plain UTF-8 BPE / WordPiece / non-byte-level vocab: preserve raw UTF-8 verbatim. */
            raw_table[i] = tok;
        }
    }

    build_from_raw_table(raw_table, is_sp, boundary_ids, special_ids);
}

std::string_view NpackVocabRawBytes::token_bytes(int32_t tid, uint64_t pos,
                                                 bool* is_boundary) const {
    if (is_boundary) *is_boundary = false;
    const size_t n = vocab_size();
    if (tid < 0 || static_cast<size_t>(tid) >= n) return {};
    const size_t idx = static_cast<size_t>(tid);
    if ((flags_[idx] & kFlagBoundary) != 0u) {
        if (is_boundary) *is_boundary = true;
        return {};
    }
    const uint32_t beg = offsets_[idx];
    const uint32_t end = offsets_[idx + 1];
    if (end <= beg) return {};
    const char* ptr = reinterpret_cast<const char*>(pool_.data() + beg);
    size_t len = static_cast<size_t>(end - beg);
    /* Dynamic SentencePiece `▁` leading-space strip strictly at pos == 0! */
    if (is_sentencepiece_ && pos == 0u && len > 0 && ptr[0] == ' ') {
        ++ptr;
        --len;
    }
    return std::string_view(ptr, len);
}

bool NpackVocabRawBytes::is_boundary_token(int32_t tid) const {
    if (tid < 0 || static_cast<size_t>(tid) >= flags_.size()) return false;
    return (flags_[(size_t)tid] & kFlagBoundary) != 0u;
}

bool NpackVocabRawBytes::is_special_token(int32_t tid) const {
    if (tid < 0 || static_cast<size_t>(tid) >= flags_.size()) return false;
    return (flags_[(size_t)tid] & kFlagSpecial) != 0u;
}

/* ================================================================== Lexeme segmentation & probes */

size_t npack_segment_lexemes(const uint8_t* buf, size_t len, bool discard_byte0,
                             NpackLexemeSpan* out, size_t out_cap) {
    if (!buf || len == 0 || len > kNpackMaxSegmentBytes) return 0;
    size_t count = 0;
    size_t i = 0;
    while (i < len) {
        const uint8_t c = kByteClass[buf[i]];
        if (c == 0u) {
            ++i;
            continue;
        }
        if (c == 1u) {
            size_t j = i + 1;
            while (j < len && kByteClass[buf[j]] == 1u) ++j;
            if (!(discard_byte0 && i == 0)) {
                if (out && count < out_cap) {
                    out[count] = NpackLexemeSpan{ (uint32_t)i, (uint32_t)j, true };
                }
                ++count;
            }
            i = j;
        } else {
            const size_t j = (i + 2 <= len && is_compound_punct(buf[i], buf[i + 1])) ? (i + 2) : (i + 1);
            if (!(discard_byte0 && i == 0)) {
                if (out && count < out_cap) {
                    out[count] = NpackLexemeSpan{ (uint32_t)i, (uint32_t)j, false };
                }
                ++count;
            }
            i = j;
        }
    }
    return count;
}

uint32_t npack_extract_step_probes(const uint8_t* buf, size_t len, size_t prev_end, bool saturated,
                                   NpackProbeItem* out, uint32_t out_cap,
                                   const uint8_t* orders, size_t n_orders,
                                   uint32_t max_completed, uint32_t open_trailing_min_bytes) {
    if (!buf || len == 0 || len > kNpackMaxSegmentBytes || prev_end >= len || !out || out_cap == 0) {
        return 0u;
    }

    static constexpr uint8_t kDefaultOrders[2] = { 2u, 3u };
    if (!orders || n_orders == 0) {
        orders = kDefaultOrders;
        n_orders = 2u;
    }

    NpackLexemeSpan stack_lex[NPK_PREFIX_ROLLING_BYTES];
    std::vector<NpackLexemeSpan> heap_lex;
    NpackLexemeSpan* lex = stack_lex;
    size_t lex_cap = NPK_PREFIX_ROLLING_BYTES;
    if (len > lex_cap) {
        heap_lex.resize(len);
        lex = heap_lex.data();
        lex_cap = len;
    }

    const size_t n_lex = npack_segment_lexemes(buf, len, saturated, lex, lex_cap);
    if (n_lex == 0) return 0u;

    /* Collect completed lexeme indices & optional open-trailing word index. */
    uint32_t stack_comp[NPK_PREFIX_ROLLING_BYTES];
    std::vector<uint32_t> heap_comp;
    uint32_t* comp = stack_comp;
    if (n_lex > NPK_PREFIX_ROLLING_BYTES) {
        heap_comp.resize(n_lex);
        comp = heap_comp.data();
    }
    size_t n_comp = 0;
    int64_t open_trailing_idx = -1;

    for (size_t idx = 0; idx < n_lex; ++idx) {
        const uint32_t s = lex[idx].start;
        const uint32_t e = lex[idx].end;
        const bool is_word = lex[idx].is_word;
        const bool could_extend_at_prev =
            is_word || ((e - s) == 1u && is_compound_prefix_byte(buf[s]));
        if (e < len) {
            if (e > prev_end || (e == prev_end && could_extend_at_prev)) {
                comp[n_comp++] = static_cast<uint32_t>(idx);
            }
        } else {
            /* Touches buffer end (e == len) */
            if (!could_extend_at_prev) {
                comp[n_comp++] = static_cast<uint32_t>(idx);
            } else if (is_word && (e - s) >= open_trailing_min_bytes) {
                open_trailing_idx = static_cast<int64_t>(idx);
            }
        }
    }

    size_t comp_start = 0;
    if (max_completed == 0u) {
        comp_start = n_comp;
    } else if (n_comp > max_completed) {
        comp_start = n_comp - max_completed;
    }

    uint32_t n_out = 0;
    auto emit_at = [&](size_t idx, bool is_open) {
        const uint32_t end_pos = lex[idx].end;
        std::string_view parts[8];
        std::vector<std::string_view> big_parts;
        for (size_t oi = 0; oi < n_orders; ++oi) {
            const uint8_t k = orders[oi];
            if (k == 0u || idx + 1 < k) continue;
            if (n_out >= out_cap) return;
            std::string_view* p = parts;
            if (k > 8u) {
                big_parts.resize(k);
                p = big_parts.data();
            }
            for (size_t j = 0; j < k; ++j) {
                const NpackLexemeSpan& sp = lex[idx + 1u - k + j];
                p[j] = std::string_view(reinterpret_cast<const char*>(buf + sp.start),
                                        sp.end - sp.start);
            }
            NpackProbeItem item{};
            item.end_byte = end_pos;
            item.order = k;
            item.is_open_trailing = is_open;
            item.key_exact = npack_hash_lexeme_ngram(p, k, 0u);
            item.key_casefold = npack_hash_lexeme_ngram(p, k, 1u);
            out[n_out++] = item;
        }
    };

    for (size_t ci = comp_start; ci < n_comp; ++ci) {
        emit_at(comp[ci], false);
    }
    if (open_trailing_idx >= 0) {
        emit_at(static_cast<size_t>(open_trailing_idx), true);
    }
    return n_out;
}

uint32_t npack_extract_step_probe_keys(const uint8_t* buf, size_t len, size_t prev_end,
                                       bool saturated, uint64_t* out_keys, uint32_t max_keys,
                                       const uint8_t* orders, size_t n_orders) {
    if (!out_keys || max_keys == 0u) return 0u;
    NpackProbeItem items[kRadNpackMaxProbes];
    const uint32_t half_ceil = (max_keys / 2u) + (max_keys & 1u);
    const uint32_t max_items = std::min<uint32_t>(kRadNpackMaxProbes, half_ceil);
    const uint32_t n_items = npack_extract_step_probes(
        buf, len, prev_end, saturated, items, max_items, orders, n_orders);
    uint32_t n_keys = 0;
    for (uint32_t i = 0; i < n_items; ++i) {
        if (n_keys < max_keys) out_keys[n_keys++] = items[i].key_exact;
        if (n_keys < max_keys) out_keys[n_keys++] = items[i].key_casefold;
    }
    return n_keys;
}

/* ================================================================== Prefix state POD helpers */

void npack_prefix_state_init(RadNpackPrefixStateTierA* st, uint32_t default_mask) {
    if (!st) return;
    std::memset(st, 0, sizeof(*st));
    st->active_mask = default_mask;
}

void npack_prefix_state_full_init(RadNpackPrefixStateFull* st, uint32_t default_mask) {
    if (!st) return;
    std::memset(st, 0, sizeof(*st));
    st->a.active_mask = default_mask;
}

void npack_prefix_state_serialize(const RadNpackPrefixStateTierA& st, uint8_t out[128]) {
    if (!out) return;
    std::memset(out, 0, 128);
    const uint8_t rlen = (st.rolling_len <= NPK_PREFIX_ROLLING_BYTES)
                             ? st.rolling_len
                             : static_cast<uint8_t>(NPK_PREFIX_ROLLING_BYTES);
    if (rlen > 0) std::memcpy(out, st.rolling_bytes, rlen);
    const uint8_t depth = (st.fsm_depth <= NPK_FSM_MAX_DEPTH)
                              ? st.fsm_depth
                              : static_cast<uint8_t>(NPK_FSM_MAX_DEPTH);
    out[96] = rlen;
    out[97] = depth;
    out[98] = st.fsm_flags;
    out[99] = st.reserved0;
    std::memcpy(out + 100, st.fsm_tag_stack, NPK_FSM_MAX_DEPTH);
    const uint32_t mask = (st.fsm_flags & NPK_FSM_OVERFLOW) ? 0u : st.active_mask;
    write_le32(out + 108, mask);
    std::memcpy(out + 112, st.pad, 16);
}

bool npack_prefix_state_deserialize(const uint8_t in[128], RadNpackPrefixStateTierA* out,
                                    std::string* err) {
    if (!in || !out) {
        if (err) *err = "null pointer in npack_prefix_state_deserialize";
        return false;
    }
    const uint8_t rlen  = in[96];
    const uint8_t depth = in[97];
    const uint8_t flags = in[98];
    const uint8_t res0  = in[99];

    if (rlen > NPK_PREFIX_ROLLING_BYTES) {
        if (err) *err = "corrupt rolling_len > 96";
        return false;
    }
    if (depth > NPK_FSM_MAX_DEPTH) {
        if (err) *err = "corrupt fsm_depth > 8";
        return false;
    }
    if ((flags & ~kNpackFsmKnownFlagsMask) != 0u) {
        if (err) *err = "corrupt unknown fsm_flags bits";
        return false;
    }
    bool stack_fence = false, stack_think = false, stack_tool = false, stack_nn = false;
    for (uint8_t i = 0; i < depth; ++i) {
        const uint8_t tag = in[100 + i];
        if (!valid_active_tag_code(tag)) {
            if (err) *err = "corrupt invalid or NONE tag code in active fsm_tag_stack";
            return false;
        }
        if (tag == NPK_TAG_FENCE)         stack_fence = true;
        if (tag == NPK_TAG_THINK)         stack_think = true;
        if (tag == NPK_TAG_TOOL_CALL)     stack_tool  = true;
        if (tag == NPK_TAG_NN_COMPLETION) stack_nn    = true;
    }
    if ((flags & NPK_FSM_OVERFLOW) == 0u) {
        if (((flags & NPK_FSM_IN_FENCE) != 0u) != stack_fence ||
            ((flags & NPK_FSM_IN_THINK) != 0u) != stack_think ||
            ((flags & NPK_FSM_IN_TOOL)  != 0u) != stack_tool  ||
            (stack_nn && (flags & NPK_FSM_IN_HARNESS) == 0u)) {
            if (err) *err = "inconsistent fsm_flags vs active fsm_tag_stack";
            return false;
        }
    }

    RadNpackPrefixStateTierA st{};
    if (rlen > 0) std::memcpy(st.rolling_bytes, in, rlen);
    st.rolling_len = rlen;
    st.fsm_depth   = depth;
    st.fsm_flags   = flags;
    st.reserved0   = res0;
    if (depth > 0) std::memcpy(st.fsm_tag_stack, in + 100, depth);
    const uint32_t mask = read_le32(in + 108);
    st.active_mask = (flags & NPK_FSM_OVERFLOW) ? 0u : mask;
    std::memcpy(st.pad, in + 112, 16);
    *out = st;
    return true;
}

void npack_prefix_state_full_serialize(const RadNpackPrefixStateFull& st, uint8_t out[192]) {
    if (!out) return;
    npack_prefix_state_serialize(st.a, out);
    for (size_t i = 0; i < NPK_FLOW_MAX_RINGS; ++i) {
        uint32_t bits = 0;
        const float v = std::isfinite(st.flow_ema[i]) ? st.flow_ema[i] : 0.0f;
        std::memcpy(&bits, &v, sizeof(bits));
        write_le32(out + 128 + i * 4, bits);
    }
}

bool npack_prefix_state_full_deserialize(const uint8_t in[192], RadNpackPrefixStateFull* out,
                                         std::string* err) {
    if (!in || !out) {
        if (err) *err = "null pointer in npack_prefix_state_full_deserialize";
        return false;
    }
    RadNpackPrefixStateFull st{};
    if (!npack_prefix_state_deserialize(in, &st.a, err)) return false;
    for (size_t i = 0; i < NPK_FLOW_MAX_RINGS; ++i) {
        const uint32_t bits = read_le32(in + 128 + i * 4);
        float v = 0.0f;
        std::memcpy(&v, &bits, sizeof(v));
        if (!std::isfinite(v)) {
            if (err) *err = "corrupt non-finite flow_ema value";
            return false;
        }
        st.flow_ema[i] = v;
    }
    *out = st;
    return true;
}

/* ================================================================== Tier-A FlowGate FSM */

bool npack_flowgate_config_from_json(const Json& obj, NpackFlowGateConfig* out) {
    if (!out || !obj.is_object()) return false;
    NpackFlowGateConfig cfg{};
    auto read_u32 = [&](const char* key, uint32_t def) -> uint32_t {
        if (const auto it = obj.find(key); it != obj.end() && it->is_number_integer()) {
            const int64_t x = it->get<int64_t>();
            if (x >= 0 && x <= 0xFFFFFFFFLL) return static_cast<uint32_t>(x);
        }
        return def;
    };
    cfg.default_mask   = read_u32("default_mask",   0u);
    cfg.fence_mask     = read_u32("fence_mask",     1u);
    cfg.think_mask     = read_u32("think_mask",     0u);
    cfg.tool_call_mask = read_u32("tool_call_mask", 1u);
    cfg.harness_mask   = read_u32("harness_mask",   1u);
    if (const auto it = obj.find("combine_or"); it != obj.end()) {
        if (it->is_boolean())             cfg.combine_or = it->get<bool>();
        else if (it->is_number_integer()) cfg.combine_or = (it->get<int64_t>() != 0);
    }
    *out = cfg;
    return true;
}

void NpackFlowGate::reset_top_level(RadNpackPrefixStateTierA* st) const {
    if (!st) return;
    std::memset(st->rolling_bytes, 0, NPK_PREFIX_ROLLING_BYTES);
    st->rolling_len = 0u;
    st->fsm_depth   = 0u;
    st->fsm_flags   = 0u;
    std::memset(st->fsm_tag_stack, 0, NPK_FSM_MAX_DEPTH);
    st->active_mask = cfg_.default_mask;
}

void NpackFlowGate::recompute_flags_and_mask(RadNpackPrefixStateTierA* st) const {
    if ((st->fsm_flags & NPK_FSM_OVERFLOW) != 0u) {
        st->active_mask = 0u;
        return;
    }
    bool in_fence = false;
    bool in_think = false;
    bool in_tool  = false;
    bool in_nn    = false;
    for (uint8_t i = 0; i < st->fsm_depth; ++i) {
        switch (st->fsm_tag_stack[i]) {
            case NPK_TAG_FENCE:         in_fence = true; break;
            case NPK_TAG_THINK:         in_think = true; break;
            case NPK_TAG_TOOL_CALL:     in_tool  = true; break;
            case NPK_TAG_NN_COMPLETION: in_nn    = true; break;
            default: break;
        }
    }

    uint8_t flags = static_cast<uint8_t>(st->fsm_flags & (NPK_FSM_ROLLING_SATURATED | NPK_FSM_IN_HARNESS));
    if (in_fence) flags |= NPK_FSM_IN_FENCE;
    if (in_think) flags |= NPK_FSM_IN_THINK;
    if (in_tool)  flags |= NPK_FSM_IN_TOOL;
    if (in_nn)    flags |= NPK_FSM_IN_HARNESS;
    st->fsm_flags = flags;

    uint32_t mask = cfg_.default_mask;
    if (cfg_.combine_or) {
        if (in_fence)                           mask |= cfg_.fence_mask;
        if (in_think)                           mask |= cfg_.think_mask;
        if (in_tool)                            mask |= cfg_.tool_call_mask;
        if ((flags & NPK_FSM_IN_HARNESS) != 0u) mask |= cfg_.harness_mask;
    } else {
        /* Innermost-active precedence when combine_or == false. */
        if (st->fsm_depth > 0u) {
            switch (st->fsm_tag_stack[st->fsm_depth - 1u]) {
                case NPK_TAG_FENCE:         mask = cfg_.fence_mask;     break;
                case NPK_TAG_THINK:         mask = cfg_.think_mask;     break;
                case NPK_TAG_TOOL_CALL:     mask = cfg_.tool_call_mask; break;
                case NPK_TAG_NN_COMPLETION: mask = cfg_.harness_mask;   break;
                default:                    mask = cfg_.default_mask;   break;
            }
        } else if ((flags & NPK_FSM_IN_HARNESS) != 0u) {
            mask = cfg_.harness_mask;
        }
    }
    st->active_mask = mask;
}

void NpackFlowGate::push_tag(RadNpackPrefixStateTierA* st, uint8_t tag) const {
    if ((st->fsm_flags & NPK_FSM_OVERFLOW) != 0u) {
        st->active_mask = 0u;
        return;
    }
    if (st->fsm_depth >= NPK_FSM_MAX_DEPTH) {
        st->fsm_flags |= NPK_FSM_OVERFLOW;
        st->active_mask = 0u;
        return;
    }
    st->fsm_tag_stack[st->fsm_depth] = tag;
    st->fsm_depth = static_cast<uint8_t>(st->fsm_depth + 1u);
}

void NpackFlowGate::pop_tag(RadNpackPrefixStateTierA* st, uint8_t tag) const {
    if ((st->fsm_flags & NPK_FSM_OVERFLOW) != 0u) {
        st->active_mask = 0u;
        return;
    }
    for (int idx = static_cast<int>(st->fsm_depth) - 1; idx >= 0; --idx) {
        if (st->fsm_tag_stack[idx] == tag) {
            bool unwound_harness_scope = false;
            for (int clear_i = idx; clear_i < static_cast<int>(st->fsm_depth); ++clear_i) {
                const uint8_t u = st->fsm_tag_stack[clear_i];
                if (u == NPK_TAG_TOOL_CALL || u == NPK_TAG_NN_COMPLETION) {
                    unwound_harness_scope = true;
                }
                st->fsm_tag_stack[clear_i] = NPK_TAG_NONE;
            }
            st->fsm_depth = static_cast<uint8_t>(idx);
            if (unwound_harness_scope) {
                st->fsm_flags = static_cast<uint8_t>(st->fsm_flags & ~NPK_FSM_IN_HARNESS);
            }
            return;
        }
    }
}

uint32_t NpackFlowGate::step_token(const RadNpackPrefixStateTierA& state,
                                   const uint8_t* raw_bytes, size_t raw_len,
                                   bool is_boundary_reset,
                                   RadNpackPrefixStateTierA* next_state,
                                   uint64_t* out_probe_keys, uint32_t max_probe_keys,
                                   uint32_t* out_n_probes,
                                   const uint8_t* orders, size_t n_orders) const {
    if (out_n_probes) *out_n_probes = 0u;

    RadNpackPrefixStateTierA st = state;
    /* Fail-closed guard against corrupted caller-supplied state. */
    if (st.rolling_len > NPK_PREFIX_ROLLING_BYTES || st.fsm_depth > NPK_FSM_MAX_DEPTH) {
        st.rolling_len = std::min<uint8_t>(st.rolling_len, (uint8_t)NPK_PREFIX_ROLLING_BYTES);
        st.fsm_depth   = std::min<uint8_t>(st.fsm_depth,   (uint8_t)NPK_FSM_MAX_DEPTH);
        st.fsm_flags  |= NPK_FSM_OVERFLOW;
        st.active_mask = 0u;
    }

    if (is_boundary_reset) {
        reset_top_level(&st);
        if (next_state) *next_state = st;
        return st.active_mask;
    }

    if (!raw_bytes || raw_len == 0u) {
        recompute_flags_and_mask(&st);
        if (next_state) *next_state = st;
        return st.active_mask;
    }

    const size_t old_len = st.rolling_len;
    if (raw_len > kNpackMaxTokenBytes || raw_len > std::numeric_limits<size_t>::max() - old_len) {
        /* Fail-closed on oversized / wrapping hostile token length. */
        st.fsm_flags |= NPK_FSM_OVERFLOW;
        st.active_mask = 0u;
        if (next_state) *next_state = st;
        return 0u;
    }

    const size_t combined_len = old_len + raw_len;
    uint8_t stack_comb[512];
    std::vector<uint8_t> heap_comb;
    uint8_t* combined = stack_comb;
    if (combined_len > sizeof(stack_comb)) {
        heap_comb.resize(combined_len);
        combined = heap_comb.data();
    }
    if (old_len > 0) std::memcpy(combined, st.rolling_bytes, old_len);
    std::memcpy(combined + old_len, raw_bytes, raw_len);

    const size_t scan_start = old_len;
    const size_t scan_end   = combined_len;

    /* Find all marker completions whose last byte lies inside (scan_start, scan_end].
     * Backtick fences are run-aware (a 4+ backtick run emits ONE fence toggle, not overlapping
     * toggles at pos and pos+1). Bounded to kNpackMaxEventsPerToken (fail-closed overflow). */
    std::vector<MarkerEvent> events;
    events.reserve(8);
    bool event_overflow = false;
    for (const FlowMarker& m : kOpenCloseMarkers) {
        if (m.kind == MarkerKind::Fence) {
            /* Scan contiguous runs of '`' of length >= 3 whose run ends in (scan_start, scan_end]
             * or first reaches length 3 inside (scan_start, scan_end] without extending an already
             * counted run of >= 3 backticks that finished before scan_start. */
            size_t i = (scan_start >= 3u) ? (scan_start - 3u) : 0u;
            while (i > 0u && combined[i - 1u] == '`') --i;
            while (i < combined_len) {
                if (combined[i] != '`') {
                    ++i;
                    continue;
                }
                const size_t run_start = i;
                while (i < combined_len && combined[i] == '`') ++i;
                const size_t run_end = i;
                const size_t run_len = run_end - run_start;
                if (run_len >= 3u) {
                    const size_t first3_end = run_start + 3u;
                    /* Emit once when the run first reaches 3 backticks inside the new token! */
                    if (first3_end > scan_start && first3_end <= scan_end) {
                        if (events.size() >= kNpackMaxEventsPerToken) {
                            event_overflow = true;
                            break;
                        }
                        events.push_back(MarkerEvent{ first3_end, m.kind, m.tag });
                    }
                }
            }
            if (event_overflow) break;
            continue;
        }
        const size_t search_from = (scan_start + 1u > m.len) ? (scan_start + 1u - m.len) : 0u;
        size_t pos = find_bytes(combined, combined_len, search_from,
                                reinterpret_cast<const uint8_t*>(m.bytes), m.len);
        while (pos != std::string::npos) {
            const size_t end_pos = pos + m.len;
            if (end_pos > scan_start && end_pos <= scan_end) {
                if (events.size() >= kNpackMaxEventsPerToken) {
                    event_overflow = true;
                    break;
                }
                events.push_back(MarkerEvent{ end_pos, m.kind, m.tag });
            }
            pos = find_bytes(combined, combined_len, pos + m.len,
                             reinterpret_cast<const uint8_t*>(m.bytes), m.len);
        }
        if (event_overflow) break;
    }
    if (event_overflow) {
        /* Fail-closed: discard partial/truncated event vector so a collected TopReset cannot
         * clear NPK_FSM_OVERFLOW while markers past the cap were dropped. */
        events.clear();
        st.fsm_flags |= NPK_FSM_OVERFLOW;
        st.active_mask = 0u;
    }

    std::stable_sort(events.begin(), events.end(), [](const MarkerEvent& a, const MarkerEvent& b) {
        return a.end_pos < b.end_pos;
    });

    for (const MarkerEvent& ev : events) {
        switch (ev.kind) {
            case MarkerKind::TopReset:
                reset_top_level(&st);
                break;
            case MarkerKind::Open:
                push_tag(&st, ev.tag);
                break;
            case MarkerKind::Close:
                pop_tag(&st, ev.tag);
                break;
            case MarkerKind::Fence:
                if ((st.fsm_flags & NPK_FSM_OVERFLOW) == 0u) {
                    bool has_fence = false;
                    for (uint8_t idx = 0; idx < st.fsm_depth; ++idx) {
                        if (st.fsm_tag_stack[idx] == NPK_TAG_FENCE) {
                            has_fence = true;
                            break;
                        }
                    }
                    if (has_fence) {
                        pop_tag(&st, NPK_TAG_FENCE);
                    } else {
                        push_tag(&st, NPK_TAG_FENCE);
                    }
                }
                break;
            case MarkerKind::HarnessHint:
                if ((st.fsm_flags & NPK_FSM_OVERFLOW) == 0u) {
                    st.fsm_flags |= NPK_FSM_IN_HARNESS;
                }
                break;
        }
    }

    /* Update exact 96-byte rolling buffer and compute prev_end for UTF-8 step probe extraction. */
    size_t prev_end = old_len;
    if (combined_len > NPK_PREFIX_ROLLING_BYTES) {
        const size_t drop = combined_len - NPK_PREFIX_ROLLING_BYTES;
        std::memcpy(st.rolling_bytes, combined + drop, NPK_PREFIX_ROLLING_BYTES);
        st.rolling_len = static_cast<uint8_t>(NPK_PREFIX_ROLLING_BYTES);
        st.fsm_flags |= NPK_FSM_ROLLING_SATURATED;
        prev_end = (old_len > drop) ? (old_len - drop) : 0u;
    } else {
        std::memcpy(st.rolling_bytes, combined, combined_len);
        if (combined_len < NPK_PREFIX_ROLLING_BYTES) {
            std::memset(st.rolling_bytes + combined_len, 0,
                        NPK_PREFIX_ROLLING_BYTES - combined_len);
        }
        st.rolling_len = static_cast<uint8_t>(combined_len);
        prev_end = old_len;
    }

    recompute_flags_and_mask(&st);

    if (out_probe_keys && max_probe_keys > 0u) {
        const bool sat = (st.fsm_flags & NPK_FSM_ROLLING_SATURATED) != 0u;
        const uint32_t nk = npack_extract_step_probe_keys(
            st.rolling_bytes, st.rolling_len, prev_end, sat,
            out_probe_keys, max_probe_keys, orders, n_orders);
        if (out_n_probes) *out_n_probes = nk;
    }

    if (next_state) *next_state = st;
    return st.active_mask;
}

uint32_t NpackFlowGate::step_token_id(const RadNpackPrefixStateTierA& state,
                                      int32_t tid, uint64_t pos,
                                      const NpackVocabRawBytes& vocab,
                                      RadNpackPrefixStateTierA* next_state,
                                      uint64_t* out_probe_keys, uint32_t max_probe_keys,
                                      uint32_t* out_n_probes,
                                      const uint8_t* orders, size_t n_orders) const {
    bool is_bnd = false;
    const std::string_view raw = vocab.token_bytes(tid, pos, &is_bnd);
    return step_token(state,
                      reinterpret_cast<const uint8_t*>(raw.data()), raw.size(),
                      is_bnd, next_state,
                      out_probe_keys, max_probe_keys, out_n_probes,
                      orders, n_orders);
}

bool NpackFlowGate::step_speculative_tree(const RadNpackPrefixStateTierA& root_state,
                                          const std::string_view* node_raw_bytes,
                                          const uint8_t* node_is_boundary,
                                          const int32_t* spec_parent,
                                          size_t n_nodes,
                                          RadNpackPrefixStateTierA* out_states,
                                          uint32_t* out_masks,
                                          uint64_t* out_probe_keys,
                                          uint32_t probe_stride,
                                          uint32_t* out_n_probes,
                                          std::string* err) const {
    if (n_nodes == 0u) return true;
    if (!node_raw_bytes || !spec_parent || !out_states || !out_masks) {
        if (err) *err = "null pointer in step_speculative_tree";
        return false;
    }
    if (out_probe_keys && probe_stride > 0u) {
        const size_t stride_sz = static_cast<size_t>(probe_stride);
        if (stride_sz > std::numeric_limits<size_t>::max() / sizeof(uint64_t) ||
            n_nodes > std::numeric_limits<size_t>::max() / (stride_sz * sizeof(uint64_t))) {
            if (err) *err = "probe_stride byte-size overflow in step_speculative_tree";
            return false;
        }
    }

    for (size_t i = 0; i < n_nodes; ++i) {
        const int32_t p = spec_parent[i];
        const RadNpackPrefixStateTierA* parent_st = nullptr;
        if (p == -1) {
            parent_st = &root_state;
        } else if (p >= 0 && static_cast<size_t>(p) < i) {
            parent_st = &out_states[p];
        } else {
            if (err) {
                *err = "invalid spec_parent[" + std::to_string(i) + "]=" + std::to_string(p);
            }
            return false;
        }

        const bool is_bnd = node_is_boundary ? (node_is_boundary[i] != 0u) : false;
        uint64_t* row_keys = nullptr;
        uint32_t nk = 0u;
        if (out_probe_keys && probe_stride > 0u) {
            row_keys = out_probe_keys + i * probe_stride;
            std::memset(row_keys, 0, static_cast<size_t>(probe_stride) * sizeof(uint64_t));
        }

        out_masks[i] = step_token(*parent_st,
                                  reinterpret_cast<const uint8_t*>(node_raw_bytes[i].data()),
                                  node_raw_bytes[i].size(),
                                  is_bnd,
                                  &out_states[i],
                                  row_keys, probe_stride, &nk);
        if (out_n_probes) out_n_probes[i] = nk;
    }
    return true;
}

}  /* namespace rad */
