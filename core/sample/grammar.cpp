/* grammar.cpp -- the GBNF grammar backend and the JSON Schema entry point onto it.
 */
#include "grammar.h"
#include "gbnf.h"
#include "word_scan.h"

#include <json-schema-to-grammar.h>
#include "util/json.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <exception>
#include <list>
#include <mutex>
#include <new>
#include <unordered_map>

namespace rad {

int64_t grammar_mask_words(int64_t n_vocab) { return bitmask_words(n_vocab); }

/* Maximum schema nesting, in objects and arrays. The converter recurses once per level and names
 * each rule after its full path, so output grows with the square of the depth (a 72 KB schema
 * 3,000 levels deep gives 67 MB of grammar) and deeper ones exhaust the admitting thread's memory
 * or stack. At this depth a schema converts in tens of milliseconds to a couple of megabytes. */
static constexpr size_t kMaxSchemaDepth = 512;

namespace {

/* Converted grammars by schema text. A client resends its schema on every request, and
 * conversion is the expensive half of what the compiled-program cache downstream cannot
 * save (it keys on grammar text). Bounded O(1) LRU because keys come from clients; only
 * successful conversions are kept, and conversion runs outside the lock. */
struct SchemaCache {
    using LruList = std::list<const std::string*>;

    struct Entry {
        std::string       gbnf;
        size_t            bytes = 0;
        LruList::iterator lru_it;
    };

    using Map = std::unordered_map<std::string, Entry>;

    std::mutex mu;
    Map        by_schema;
    LruList    lru;
    size_t     total_bytes = 0;
    static constexpr size_t kMaxEntries = 256;
    static constexpr size_t kMaxBytes   = 64ull << 20;  /* schema text plus grammar text */

    bool find(const std::string& schema, std::string* out) {
        std::lock_guard<std::mutex> lk(mu);
        const auto it = by_schema.find(schema);
        if (it == by_schema.end()) return false;
        lru.splice(lru.begin(), lru, it->second.lru_it);
        *out = it->second.gbnf;
        return true;
    }
    void put(const std::string& schema, const std::string& gbnf) {
        std::lock_guard<std::mutex> lk(mu);
        const size_t entry_bytes = schema.size() + gbnf.size();
        auto it = by_schema.find(schema);
        if (it != by_schema.end()) {
            std::string copy = gbnf;  /* allocate before mutating */
            total_bytes -= it->second.bytes;
            it->second.gbnf  = std::move(copy);
            it->second.bytes = entry_bytes;
            total_bytes += entry_bytes;
            lru.splice(lru.begin(), lru, it->second.lru_it);
        } else {
            LruList node(1, nullptr);  /* pre-allocate LRU node for strong exception safety */
            auto ins = by_schema.emplace(schema, Entry{ gbnf, entry_bytes, {} });
            *node.begin() = &ins.first->first;
            lru.splice(lru.begin(), node);
            ins.first->second.lru_it = lru.begin();
            total_bytes += entry_bytes;
        }
        while (lru.size() > 1 && (lru.size() > kMaxEntries || total_bytes > kMaxBytes)) {
            const std::string* victim_key = lru.back();
            lru.pop_back();
            auto vit = by_schema.find(*victim_key);
            if (vit == by_schema.end()) continue;
            total_bytes -= vit->second.bytes;
            by_schema.erase(vit);
        }
    }
};

SchemaCache& schema_cache() {
    static SchemaCache c;
    return c;
}

}  /* namespace */

/* Uses the vendored converter, the only JSON Schema compiler in the tree; its hardening for
 * client data is in vendor/patches 0003 and 0004. Client schemas reach it from /v1/completions
 * (`json_schema`, `response_format`) through the server's grammar bridge; on
 * /v1/chat/completions the chat template compiles them instead. The converter throws; errors
 * are returned as statuses. */
int grammar_from_json_schema(const std::string& schema_json, const std::string& root,
                             std::string* out_gbnf, std::string* err) {
    if (!out_gbnf) return RAD_E_INVAL;
    /* The converter always names its top rule "root"; any other name is refused rather than
     * silently ignored. */
    if (!root.empty() && root != "root") {
        if (err) *err = "this converter always names the top rule 'root'";
        return RAD_E_UNSUPPORTED;
    }
    if (schema_cache().find(schema_json, out_gbnf)) return RAD_OK;
    try {
        /* A bounded read: this entry point takes any text, whether or not its caller parsed
         * it under bounds before. The depth bound fires during the read, before a nested tree
         * exists to be dumped or destroyed, either of which recurses once per level. */
        bool over = false, deep = false;
        const auto schema = Json::parse_bounded(schema_json, 1 << 20, (int)kMaxSchemaDepth,
                                                &over, &deep);
        if (deep) {
            if (err) *err = "the schema nests more than " + std::to_string(kMaxSchemaDepth) +
                            " levels deep";
            return RAD_E_INVAL;
        }
        if (over) {
            if (err) *err = "the schema carries more than 2^20 values";
            return RAD_E_INVAL;
        }
        if (schema.is_discarded()) {
            if (err) *err = "the schema is not valid JSON";
            return RAD_E_INVAL;
        }
        if (json_depth(schema) > kMaxSchemaDepth) {
            if (err) *err = "the schema nests more than " + std::to_string(kMaxSchemaDepth) +
                            " levels deep";
            return RAD_E_INVAL;
        }
        *out_gbnf = json_schema_to_grammar(schema);
    } catch (const std::exception& e) {
        if (err) *err = e.what();
        return RAD_E_INVAL;
    }
    if (out_gbnf->empty()) {
        if (err) *err = "the schema compiled to an empty grammar";
        return RAD_E_INVAL;
    }
    schema_cache().put(schema_json, *out_gbnf);
    return RAD_OK;
}

/* ================================================================== choice & regex -> GBNF */

namespace {

static constexpr size_t kMaxChoices      = 4096;
static constexpr size_t kMaxChoiceBytes  = 1u << 20;
static constexpr size_t kMaxRegexBytes   = 65536;
static constexpr size_t kMaxRegexDepth   = 64;
static constexpr size_t kMaxRegexOut     = 1u << 20;
static constexpr uint64_t kMaxRegexRepeat = 4096;

void append_hex2(std::string& out, uint8_t b) {
    static const char kHex[] = "0123456789abcdef";
    out += "\\x";
    out.push_back(kHex[(b >> 4) & 0xf]);
    out.push_back(kHex[b & 0xf]);
}

bool append_gbnf_quoted(std::string& out, const std::string& s, std::string* err) {
    out.push_back('"');
    for (size_t i = 0; i < s.size(); ) {
        const uint8_t c = (uint8_t)s[i];
        if (c == '"')       { out += "\\\""; ++i; }
        else if (c == '\\') { out += "\\\\"; ++i; }
        else if (c == '\n') { out += "\\n";  ++i; }
        else if (c == '\r') { out += "\\r";  ++i; }
        else if (c == '\t') { out += "\\t";  ++i; }
        else if (c < 0x20 || c == 0x7f) { append_hex2(out, c); ++i; }
        else if (c < 0x80)  { out.push_back((char)c); ++i; }
        else {
            /* Validate UTF-8 multi-byte sequence and Unicode scalar range before copying verbatim. */
            size_t len = 0;
            uint32_t cp = 0;
            if      ((c & 0xE0) == 0xC0) { len = 2; cp = c & 0x1Fu; }
            else if ((c & 0xF0) == 0xE0) { len = 3; cp = c & 0x0Fu; }
            else if ((c & 0xF8) == 0xF0) { len = 4; cp = c & 0x07u; }
            else {
                if (err) *err = "invalid UTF-8 byte in grammar literal";
                return false;
            }
            if (i + len > s.size()) {
                if (err) *err = "truncated UTF-8 sequence in grammar literal";
                return false;
            }
            for (size_t k = 1; k < len; ++k) {
                const uint8_t bk = (uint8_t)s[i + k];
                if ((bk & 0xC0) != 0x80) {
                    if (err) *err = "invalid UTF-8 continuation byte in grammar literal";
                    return false;
                }
                cp = (cp << 6) | (bk & 0x3Fu);
            }
            const bool overlong = (len == 2 && cp < 0x80u) ||
                                  (len == 3 && cp < 0x800u) ||
                                  (len == 4 && cp < 0x10000u);
            if (overlong || cp > 0x10FFFFu || (cp >= 0xD800u && cp <= 0xDFFFu)) {
                if (err) *err = "invalid Unicode scalar value in grammar literal";
                return false;
            }
            out.append(s, i, len);
            i += len;
        }
    }
    out.push_back('"');
    return true;
}

class RegexToGbnf {
public:
    RegexToGbnf(const std::string& src, std::string* out, std::string* err)
        : s_(src), out_(out), err_(err) {}

    int run() {
        if (s_.empty()) return fail(RAD_E_INVAL, "regex pattern must not be empty");
        if (s_.size() > kMaxRegexBytes)
            return fail(RAD_E_INVAL, "regex pattern exceeds maximum length of 65536 bytes");

        /* Strip optional leading ^ and trailing unescaped $, since GBNF constrains the full output. */
        size_t begin = 0, end = s_.size();
        if (begin < end && s_[begin] == '^') ++begin;
        if (end > begin && s_[end - 1] == '$') {
            size_t bs = 0;
            for (size_t k = end - 1; k > begin && s_[k - 1] == '\\'; --k) ++bs;
            if ((bs & 1u) == 0) --end;
        }
        p_ = begin;
        end_ = end;

        std::string body;
        const int rc = parse_alt(body);
        if (rc < 0) return rc;
        if (p_ != end_)
            return fail(RAD_E_INVAL, "unexpected character '" + std::string(1, s_[p_]) +
                                     "' at offset " + std::to_string(p_));
        if (body.empty()) body = "\"\"";
        *out_ = "root ::= " + body + "\n";
        return RAD_OK;
    }

private:
    const std::string& s_;
    size_t p_ = 0;
    size_t end_ = 0;
    size_t depth_ = 0;
    size_t out_bytes_ = 0;
    std::string* out_;
    std::string* err_;

    int fail(int code, const std::string& msg) {
        if (err_) *err_ = msg;
        return code;
    }

    int charge(size_t n) {
        out_bytes_ += n;
        if (out_bytes_ > kMaxRegexOut)
            return fail(RAD_E_INVAL, "regex expands past maximum GBNF size");
        return RAD_OK;
    }

    static bool is_hex(char c) {
        return ('0' <= c && c <= '9') || ('a' <= c && c <= 'f') || ('A' <= c && c <= 'F');
    }

    static int hex_val(char c) {
        if ('0' <= c && c <= '9') return c - '0';
        if ('a' <= c && c <= 'f') return c - 'a' + 10;
        return c - 'A' + 10;
    }

    int emit_class_char(uint32_t cp, std::string& dst) {
        if (cp == '\\')      dst += "\\\\";
        else if (cp == ']')  dst += "\\]";
        else if (cp == '[')  dst += "\\[";
        else if (cp == '"')  dst += "\\\"";
        else if (cp == '-')  dst += "\\x2d";
        else if (cp == '^')  dst += "\\x5e";
        else if (cp == '\n') dst += "\\n";
        else if (cp == '\r') dst += "\\r";
        else if (cp == '\t') dst += "\\t";
        else if (cp < 0x20 || cp == 0x7f) append_hex2(dst, (uint8_t)cp);
        else if (cp < 0x80)  dst.push_back((char)cp);
        else if (cp <= 0xffff) {
            char buf[8];
            std::snprintf(buf, sizeof buf, "\\u%04x", cp);
            dst += buf;
        } else {
            char buf[12];
            std::snprintf(buf, sizeof buf, "\\U%08x", cp);
            dst += buf;
        }
        return RAD_OK;
    }

    int emit_literal_cp(uint32_t cp, std::string& dst) {
        dst.push_back('"');
        if (cp == '\\')      dst += "\\\\";
        else if (cp == '"')  dst += "\\\"";
        else if (cp == '\n') dst += "\\n";
        else if (cp == '\r') dst += "\\r";
        else if (cp == '\t') dst += "\\t";
        else if (cp < 0x20 || cp == 0x7f) append_hex2(dst, (uint8_t)cp);
        else if (cp < 0x80)  dst.push_back((char)cp);
        else if (cp <= 0xffff) {
            char buf[8];
            std::snprintf(buf, sizeof buf, "\\u%04x", cp);
            dst += buf;
        } else {
            char buf[12];
            std::snprintf(buf, sizeof buf, "\\U%08x", cp);
            dst += buf;
        }
        dst.push_back('"');
        return RAD_OK;
    }

    int read_utf8_cp(uint32_t* out_cp) {
        if (p_ >= end_) return fail(RAD_E_INVAL, "unexpected end of regex");
        const uint8_t b0 = (uint8_t)s_[p_];
        if (b0 < 0x80) { *out_cp = b0; ++p_; return RAD_OK; }
        size_t len = 0;
        uint32_t cp = 0;
        if      ((b0 & 0xE0) == 0xC0) { len = 2; cp = b0 & 0x1Fu; }
        else if ((b0 & 0xF0) == 0xE0) { len = 3; cp = b0 & 0x0Fu; }
        else if ((b0 & 0xF8) == 0xF0) { len = 4; cp = b0 & 0x07u; }
        else return fail(RAD_E_INVAL, "invalid UTF-8 byte in regex");
        if (p_ + len > end_) return fail(RAD_E_INVAL, "truncated UTF-8 sequence in regex");
        for (size_t k = 1; k < len; ++k) {
            const uint8_t bk = (uint8_t)s_[p_ + k];
            if ((bk & 0xC0) != 0x80) return fail(RAD_E_INVAL, "invalid UTF-8 continuation in regex");
            cp = (cp << 6) | (bk & 0x3Fu);
        }
        const bool overlong = (len == 2 && cp < 0x80u) ||
                              (len == 3 && cp < 0x800u) ||
                              (len == 4 && cp < 0x10000u);
        if (overlong || cp > 0x10FFFFu || (cp >= 0xD800u && cp <= 0xDFFFu))
            return fail(RAD_E_INVAL, "invalid Unicode scalar value in regex");
        p_ += len;
        *out_cp = cp;
        return RAD_OK;
    }

    int parse_hex_escape(int digits, uint32_t* out_cp) {
        if (p_ + (size_t)digits > end_)
            return fail(RAD_E_INVAL, "truncated hex escape in regex");
        uint32_t v = 0;
        for (int i = 0; i < digits; ++i) {
            const char c = s_[p_++];
            if (!is_hex(c)) return fail(RAD_E_INVAL, "invalid hex escape in regex");
            v = (v << 4) | (uint32_t)hex_val(c);
        }
        if (digits == 4 && v >= 0xD800u && v <= 0xDFFFu)
            return fail(RAD_E_INVAL, "UTF-16 surrogate escape is not a valid Unicode scalar");
        *out_cp = v;
        return RAD_OK;
    }

    int parse_alt(std::string& dst) {
        std::string term;
        RAD_TRY(parse_concat(term));
        dst += term.empty() ? "\"\"" : term;
        while (p_ < end_ && s_[p_] == '|') {
            ++p_;
            std::string rhs;
            RAD_TRY(parse_concat(rhs));
            dst += " | ";
            dst += rhs.empty() ? "\"\"" : rhs;
            RAD_TRY(charge(rhs.size() + 3));
        }
        return RAD_OK;
    }

    int parse_concat(std::string& dst) {
        bool first = true;
        while (p_ < end_ && s_[p_] != ')' && s_[p_] != '|') {
            std::string piece;
            RAD_TRY(parse_quantified(piece));
            if (!first) dst.push_back(' ');
            first = false;
            dst += piece;
            RAD_TRY(charge(piece.size() + 1));
        }
        return RAD_OK;
    }

    int parse_quantified(std::string& dst) {
        RAD_TRY(parse_atom(dst));
        if (p_ >= end_) return RAD_OK;

        const char c = s_[p_];
        if (c == '*' || c == '+' || c == '?') {
            ++p_;
            dst.push_back(c);
            /* Optional non-greedy suffix (e.g. *?, +?, ??): same accepted language. */
            if (p_ < end_ && s_[p_] == '?') ++p_;
            if (p_ < end_ && (s_[p_] == '*' || s_[p_] == '+' || s_[p_] == '?'))
                return fail(RAD_E_INVAL, "stacked quantifiers in regex are not supported");
        } else if (c == '{') {
            const size_t save = p_;
            ++p_;
            if (p_ >= end_ || !('0' <= s_[p_] && s_[p_] <= '9'))
                return fail(RAD_E_INVAL, "invalid repetition quantifier at offset " + std::to_string(save));
            uint64_t lo = 0;
            while (p_ < end_ && '0' <= s_[p_] && s_[p_] <= '9') {
                lo = lo * 10 + (uint64_t)(s_[p_++] - '0');
                if (lo > kMaxRegexRepeat)
                    return fail(RAD_E_INVAL, "regex repetition count exceeds maximum of 4096");
            }
            if (p_ < end_ && s_[p_] == '}') {
                ++p_;
                dst += "{" + std::to_string(lo) + "}";
            } else if (p_ < end_ && s_[p_] == ',') {
                ++p_;
                if (p_ < end_ && s_[p_] == '}') {
                    ++p_;
                    dst += "{" + std::to_string(lo) + ",}";
                } else if (p_ < end_ && '0' <= s_[p_] && s_[p_] <= '9') {
                    uint64_t hi = 0;
                    while (p_ < end_ && '0' <= s_[p_] && s_[p_] <= '9') {
                        hi = hi * 10 + (uint64_t)(s_[p_++] - '0');
                        if (hi > kMaxRegexRepeat)
                            return fail(RAD_E_INVAL, "regex repetition count exceeds maximum of 4096");
                    }
                    if (p_ >= end_ || s_[p_] != '}')
                        return fail(RAD_E_INVAL, "unterminated repetition quantifier in regex");
                    ++p_;
                    if (hi < lo)
                        return fail(RAD_E_INVAL, "regex repetition minimum exceeds maximum");
                    dst += "{" + std::to_string(lo) + "," + std::to_string(hi) + "}";
                } else {
                    return fail(RAD_E_INVAL, "invalid repetition quantifier in regex");
                }
            } else {
                return fail(RAD_E_INVAL, "unterminated repetition quantifier in regex");
            }
            if (p_ < end_ && s_[p_] == '?') ++p_;
            if (p_ < end_ && (s_[p_] == '*' || s_[p_] == '+' || s_[p_] == '?'))
                return fail(RAD_E_INVAL, "stacked quantifiers in regex are not supported");
        }
        return RAD_OK;
    }

    static bool is_ascii_alpha(uint32_t cp) {
        return ('a' <= cp && cp <= 'z') || ('A' <= cp && cp <= 'Z');
    }

    int parse_class_escape(bool allow_shorthand, std::string& dst,
                           bool* is_shorthand, uint32_t* out_cp) {
        if (p_ >= end_) return fail(RAD_E_INVAL, "trailing backslash in regex character class");
        uint32_t e = 0;
        RAD_TRY(read_utf8_cp(&e));
        switch (e) {
            case 'd':
                if (!allow_shorthand) return fail(RAD_E_INVAL, "shorthand class cannot be a range endpoint");
                dst += "0-9"; *is_shorthand = true; return RAD_OK;
            case 'w':
                if (!allow_shorthand) return fail(RAD_E_INVAL, "shorthand class cannot be a range endpoint");
                dst += "a-zA-Z0-9_"; *is_shorthand = true; return RAD_OK;
            case 's':
                if (!allow_shorthand) return fail(RAD_E_INVAL, "shorthand class cannot be a range endpoint");
                dst += " \\t\\r\\n\\x0c\\x0b"; *is_shorthand = true; return RAD_OK;
            case 'D': case 'W': case 'S':
                if (!allow_shorthand) return fail(RAD_E_INVAL, "shorthand class cannot be a range endpoint");
                return fail(RAD_E_UNSUPPORTED,
                            "negated shorthand escapes (\\D, \\W, \\S) inside [...] are not supported");
            case 'n': *out_cp = '\n'; return RAD_OK;
            case 'r': *out_cp = '\r'; return RAD_OK;
            case 't': *out_cp = '\t'; return RAD_OK;
            case 'f': *out_cp = '\f'; return RAD_OK;
            case 'v': *out_cp = '\v'; return RAD_OK;
            case 'b': *out_cp = 0x08; return RAD_OK;
            case '0': *out_cp = 0x00; return RAD_OK;
            case 'x': return parse_hex_escape(2, out_cp);
            case 'u': return parse_hex_escape(4, out_cp);
            default:
                if (is_ascii_alpha(e) || ('1' <= e && e <= '9')) {
                    return fail(RAD_E_UNSUPPORTED,
                                std::string("unsupported regex escape \\") + (char)e);
                }
                *out_cp = e;
                return RAD_OK;
        }
    }

    int parse_class(std::string& dst) {
        ++p_;  /* consume '[' */
        bool neg = false;
        if (p_ < end_ && s_[p_] == '^') { neg = true; ++p_; }
        dst += neg ? "[^" : "[";
        bool any = false;
        bool first = true;
        while (p_ < end_) {
            if (s_[p_] == ']' && !first) {
                ++p_;
                if (!any) return fail(RAD_E_INVAL, "empty character class in regex");
                dst.push_back(']');
                return RAD_OK;
            }
            first = false;
            any = true;

            /* Parse one class item (either a shorthand set or a single codepoint, possibly a range). */
            bool is_shorthand = false;
            uint32_t lo = 0;
            if (s_[p_] == '\\') {
                ++p_;
                RAD_TRY(parse_class_escape(true, dst, &is_shorthand, &lo));
            } else {
                RAD_TRY(read_utf8_cp(&lo));
            }
            if (is_shorthand) continue;

            RAD_TRY(emit_class_char(lo, dst));
            if (p_ + 1 < end_ && s_[p_] == '-' && s_[p_ + 1] != ']') {
                ++p_;  /* consume '-' */
                uint32_t hi = 0;
                if (s_[p_] == '\\') {
                    ++p_;
                    bool dummy = false;
                    RAD_TRY(parse_class_escape(false, dst, &dummy, &hi));
                } else {
                    RAD_TRY(read_utf8_cp(&hi));
                }
                if (hi < lo) return fail(RAD_E_INVAL, "character range out of order in regex");
                dst.push_back('-');
                RAD_TRY(emit_class_char(hi, dst));
            }
        }
        return fail(RAD_E_INVAL, "unterminated character class '[' in regex");
    }

    int parse_atom(std::string& dst) {
        if (p_ >= end_) return fail(RAD_E_INVAL, "unexpected end of regex");
        const char c = s_[p_];
        if (c == '*' || c == '+' || c == '?' || c == '{')
            return fail(RAD_E_INVAL, "quantifier with nothing to repeat at offset " + std::to_string(p_));
        if (c == '^' || c == '$')
            return fail(RAD_E_UNSUPPORTED, "mid-pattern anchors (^ or $) are not supported in regex");
        if (c == '(') {
            if (++depth_ > kMaxRegexDepth)
                return fail(RAD_E_INVAL, "regex parentheses nest deeper than 64 levels");
            ++p_;
            if (p_ < end_ && s_[p_] == '?') {
                if (p_ + 1 < end_ && s_[p_ + 1] == ':') {
                    p_ += 2;
                } else {
                    return fail(RAD_E_UNSUPPORTED,
                                "unsupported regex group construct '(?...' (only '(?:...)' is supported)");
                }
            }
            std::string inner;
            RAD_TRY(parse_alt(inner));
            if (p_ >= end_ || s_[p_] != ')')
                return fail(RAD_E_INVAL, "unterminated '(' in regex");
            ++p_;
            --depth_;
            dst += "(" + inner + ")";
            return RAD_OK;
        }
        if (c == '[') return parse_class(dst);
        if (c == '.') {
            ++p_;
            dst += "[^\\r\\n]";
            return RAD_OK;
        }
        if (c == '\\') {
            ++p_;
            if (p_ >= end_) return fail(RAD_E_INVAL, "trailing backslash at end of regex");
            uint32_t e = 0;
            RAD_TRY(read_utf8_cp(&e));
            switch (e) {
                case 'd': dst += "[0-9]"; return RAD_OK;
                case 'D': dst += "[^0-9]"; return RAD_OK;
                case 'w': dst += "[a-zA-Z0-9_]"; return RAD_OK;
                case 'W': dst += "[^a-zA-Z0-9_]"; return RAD_OK;
                case 's': dst += "[ \\t\\r\\n\\x0c\\x0b]"; return RAD_OK;
                case 'S': dst += "[^ \\t\\r\\n\\x0c\\x0b]"; return RAD_OK;
                case 'n': dst += "\"\\n\""; return RAD_OK;
                case 'r': dst += "\"\\r\""; return RAD_OK;
                case 't': dst += "\"\\t\""; return RAD_OK;
                case 'f': dst += "\"\\x0c\""; return RAD_OK;
                case 'v': dst += "\"\\x0b\""; return RAD_OK;
                case 'x': { uint32_t cp = 0; RAD_TRY(parse_hex_escape(2, &cp)); return emit_literal_cp(cp, dst); }
                case 'u': { uint32_t cp = 0; RAD_TRY(parse_hex_escape(4, &cp)); return emit_literal_cp(cp, dst); }
                case 'b': case 'B': case 'A': case 'Z': case 'z':
                    return fail(RAD_E_UNSUPPORTED,
                                std::string("zero-width regex assertion \\") + (char)e + " is not supported");
                case '0': case '1': case '2': case '3': case '4':
                case '5': case '6': case '7': case '8': case '9':
                    return fail(RAD_E_UNSUPPORTED, "regex backreferences are not supported");
                default:
                    if (is_ascii_alpha(e)) {
                        return fail(RAD_E_UNSUPPORTED,
                                    std::string("unsupported regex escape \\") + (char)e);
                    }
                    return emit_literal_cp(e, dst);
            }
        }
        uint32_t cp = 0;
        RAD_TRY(read_utf8_cp(&cp));
        return emit_literal_cp(cp, dst);
    }
};

}  /* namespace */

int grammar_from_choice(const std::vector<std::string>& choices, std::string* out_gbnf,
                        std::string* err) {
    if (!out_gbnf) return RAD_E_INVAL;
    if (choices.empty()) {
        if (err) *err = "choice list must not be empty";
        return RAD_E_INVAL;
    }
    if (choices.size() > kMaxChoices) {
        if (err) *err = "choice list exceeds maximum of " + std::to_string(kMaxChoices) + " entries";
        return RAD_E_INVAL;
    }
    size_t total = 0;
    for (const auto& c : choices) {
        total += c.size();
        if (total > kMaxChoiceBytes) {
            if (err) *err = "choice list exceeds maximum total size of 1 MiB";
            return RAD_E_INVAL;
        }
    }
    std::string out = "root ::= ";
    for (size_t i = 0; i < choices.size(); ++i) {
        if (i > 0) out += " | ";
        if (!append_gbnf_quoted(out, choices[i], err)) return RAD_E_INVAL;
    }
    out.push_back('\n');
    *out_gbnf = std::move(out);
    return RAD_OK;
}

int grammar_from_regex(const std::string& pattern, std::string* out_gbnf, std::string* err) {
    if (!out_gbnf) return RAD_E_INVAL;
    RegexToGbnf conv(pattern, out_gbnf, err);
    return conv.run();
}

/* ================================================================== the GBNF backend */

namespace {

class GbnfBackend : public GrammarBackend {
public:
    explicit GbnfBackend(std::unique_ptr<GbnfGrammar> g) : g_(std::move(g)) {}

    int  accept_token(int32_t token) override { return g_->accept_token(token); }
    int  accept_str(const std::string& s, bool quiet = false) override {
        return g_->accept_str(s, quiet);
    }
    int  fill_mask(uint32_t* m, int64_t n) const override { return g_->fill_mask(m, n); }
    bool complete() const override { return g_->complete(); }
    bool constrains() const override { return !g_->awaiting_trigger(); }
    uint64_t masks_walked() const override { return g_->masks_walked(); }

    /* The state is a stack set and a carried UTF-8 partial, both copyable, so a rewind is a copy
     * whose cost does not depend on how far the window went. */
    bool can_speculate() const override { return true; }
    int  push_state() override {
        try {
            g_->push_state();
            return RAD_OK;
        } catch (const std::bad_alloc&) {
            return RAD_E_NOMEM;
        }
    }
    int  rollback() override   { return g_->rollback(); }
    int  peek_forced_tokens(int max_steps, int32_t* out_ids,
                            uint32_t* scratch = nullptr, int64_t scratch_words = 0,
                            const int32_t* stop_ids = nullptr, int n_stop = 0,
                            const int32_t* suppress_ids = nullptr,
                            int n_suppress = 0) override {
        return g_->peek_forced_tokens(max_steps, out_ids, scratch, scratch_words,
                                      stop_ids, n_stop, suppress_ids, n_suppress);
    }

    bool can_clone() const override { return g_ != nullptr; }
    std::unique_ptr<GrammarBackend> clone() const override {
        if (!g_) return nullptr;
        return std::make_unique<GbnfBackend>(g_->clone());
    }

private:
    std::unique_ptr<GbnfGrammar> g_;
};

/* Cached per-(vocab fingerprint, close_str) DFA + glued-tail index for multi-token BPE `</think>`
 * deferral. Built once per model/close marker (<1 ms on 150k vocab via `memchr` pre-filter) so
 * every request probes only the small deduplicated set of distinct non-empty post-`</think>` tails
 * and masks inadmissible glued tokens in O(1) for every DFA state with zero GBNF mask walks. */
struct CloseTailIndex {
    uint64_t                                               vocab_fp = 0;
    int64_t                                                n_tokens = 0;
    std::string                                            close_str;
    std::shared_ptr<const WordScanner>                     scanner;
    std::vector<std::string>                               unique_tails;
    std::vector<std::vector<std::pair<int32_t, uint32_t>>> by_state;
};

std::shared_ptr<const CloseTailIndex> get_close_tail_index(const VocabView* vocab,
                                                           const std::string& close_str) {
    if (!vocab || close_str.empty() || vocab->n_tokens() <= 0) return nullptr;
    const uint64_t fp = gbnf_vocab_fingerprint(vocab);
    const int64_t n_tok = vocab->n_tokens();

    static std::mutex mu;
    static std::list<std::shared_ptr<const CloseTailIndex>> cache;
    static constexpr size_t kMaxEntries = 16;

    {
        std::lock_guard<std::mutex> lk(mu);
        for (auto it = cache.begin(); it != cache.end(); ++it) {
            if ((*it)->vocab_fp == fp && (*it)->n_tokens == n_tok && (*it)->close_str == close_str) {
                if (it != cache.begin()) cache.splice(cache.begin(), cache, it);
                return *it;
            }
        }
    }

    auto sc = std::make_shared<WordScanner>();
    std::string dummy_err;
    if (sc->build({ close_str }, &dummy_err) != RAD_OK || sc->empty()) return nullptr;

    auto idx = std::make_shared<CloseTailIndex>();
    idx->vocab_fp  = fp;
    idx->n_tokens  = n_tok;
    idx->close_str = close_str;
    idx->scanner   = sc;
    const uint32_t n_states = sc->num_states();
    idx->by_state.resize(n_states);

    const unsigned char last_ch = (unsigned char)close_str.back();
    const uint64_t clen_bytes   = (uint64_t)close_str.size();
    std::unordered_map<std::string, uint32_t> tail_to_id;

    for (int32_t tok = 0; tok < (int32_t)n_tok; ++tok) {
        if (vocab->is_eog(tok)) continue;
        const std::string& piece = vocab->token_piece(tok);
        if (piece.empty() || !std::memchr(piece.data(), last_ch, piece.size())) continue;
        for (uint32_t s = 0; s < n_states; ++s) {
            /* Start virtual stream offset at clen_bytes so `off - out_len` never underflows even
             * when a match completes on byte 0 of `piece` from a non-zero partial state `s`. */
            WordScanner::State st{ s, clen_bytes };
            const uint64_t match_start = sc->feed(st, piece.data(), piece.size());
            if (match_start == WordScanner::npos) continue;
            const uint64_t match_end = match_start + clen_bytes;
            const size_t tail_off    =
                match_end > clen_bytes ? (size_t)(match_end - clen_bytes) : 0;
            if (tail_off >= piece.size()) continue;
            std::string tail = piece.substr(tail_off);
            auto ins = tail_to_id.emplace(tail, (uint32_t)idx->unique_tails.size());
            if (ins.second) idx->unique_tails.push_back(std::move(tail));
            idx->by_state[s].emplace_back(tok, ins.first->second);
        }
    }

    {
        std::lock_guard<std::mutex> lk(mu);
        for (auto it = cache.begin(); it != cache.end(); ++it) {
            if ((*it)->vocab_fp == fp && (*it)->n_tokens == n_tok && (*it)->close_str == close_str) {
                if (it != cache.begin()) cache.splice(cache.begin(), cache, it);
                return *it;
            }
        }
        cache.push_front(idx);
        if (cache.size() > kMaxEntries) cache.pop_back();
    }
    return idx;
}

/* Exact reset-on-mismatch UTF-8 codepoint trie matching `chatfmt.cpp::until_pattern({close_core,
 * breaks...})`. Unlike Aho-Corasick (`WordScanner`), `until_pattern` has NO failure transitions:
 * any mismatching codepoint `cp` from a non-root trie state `node > 0` consumes `prefix + cp`
 * atomically and resets directly to root `0` (so `<<tool_call>\n`, `</t<tool_call>\n`, and
 * `<tool_call><tool_call>\n` swallow the second `<` identically to eager `reasoning_expr`). */
class UntilTrieScanner {
public:
    enum class HitKind : uint8_t { None = 0, Break = 1, Close = 2 };

    struct State {
        uint32_t    node = 0;
        uint64_t    off  = 0;
        PartialUtf8 partial{};
    };

    struct Hit {
        HitKind  kind  = HitKind::None;
        uint64_t start = WordScanner::npos;
    };

    bool build(const std::string& close_core, const std::vector<std::string>& breaks) {
        nodes_.clear();
        nodes_.emplace_back();
        max_len_ = 0;
        auto add_word = [&](const std::string& w, HitKind k) -> bool {
            if (w.empty()) return false;
            uint32_t cur = 0;
            uint32_t bytes = 0;
            size_t i = 0;
            while (i < w.size()) {
                const uint8_t b = (uint8_t)w[i];
                uint32_t cp = b;
                size_t n = 1;
                if (b < 0x80u)                       { cp = b; n = 1; }
                else if (b >= 0xC2u && b <= 0xDFu)   { cp = b & 0x1Fu; n = 2; }
                else if (b >= 0xE0u && b <= 0xEFu)   { cp = b & 0x0Fu; n = 3; }
                else if (b >= 0xF0u && b <= 0xF4u)   { cp = b & 0x07u; n = 4; }
                else return false;
                if (i + n > w.size()) return false;
                for (size_t j = 1; j < n; ++j) {
                    const uint8_t cb = (uint8_t)w[i + j];
                    if ((cb & 0xC0u) != 0x80u) return false;
                    cp = (cp << 6) | (cb & 0x3Fu);
                    if (!utf8_step_ok(cp, (int)(n - 1 - j))) return false;
                }
                i += n;
                bytes += (uint32_t)n;
                uint32_t next = 0;
                for (const auto& kv : nodes_[cur].kids) {
                    if (kv.first == cp) { next = kv.second; break; }
                }
                if (next == 0) {
                    next = (uint32_t)nodes_.size();
                    nodes_.emplace_back();
                    nodes_[next].depth_bytes = bytes;
                    nodes_[cur].kids.emplace_back(cp, next);
                }
                cur = next;
            }
            if (nodes_[cur].kind != HitKind::None) return false;
            nodes_[cur].kind = k;
            if (bytes > max_len_) max_len_ = bytes;
            return true;
        };
        if (!close_core.empty() && !add_word(close_core, HitKind::Close)) return false;
        for (const std::string& b : breaks) {
            if (!add_word(b, HitKind::Break)) return false;
        }
        /* Reject overlapping prefix delimiters so every match is unambiguous. */
        for (const Node& nd : nodes_) {
            if (nd.kind != HitKind::None && !nd.kids.empty()) return false;
        }
        return max_len_ > 0;
    }

    uint32_t max_len() const { return max_len_; }

    Hit feed(State& st, const char* p, size_t n) const {
        for (size_t i = 0; i < n; ++i) {
            const uint8_t b = (uint8_t)p[i];
            ++st.off;
            uint32_t cp = 0;
            if (st.partial.n_remain > 0) {
                if ((b & 0xC0u) == 0x80u) {
                    const uint32_t next_val = (st.partial.value << 6) | (b & 0x3Fu);
                    const int next_rem = st.partial.n_remain - 1;
                    if (!utf8_step_ok(next_val, next_rem)) {
                        st.partial = PartialUtf8{};
                        st.node = 0;
                        continue;
                    }
                    if (next_rem > 0) {
                        st.partial.value    = next_val;
                        st.partial.n_remain = next_rem;
                        continue;
                    }
                    cp = next_val;
                    st.partial = PartialUtf8{};
                } else {
                    st.partial = PartialUtf8{};
                    st.node = 0;
                    if (b < 0x80u) {
                        cp = b;
                    } else if (b >= 0xC2u && b <= 0xDFu) {
                        st.partial = PartialUtf8{ b & 0x1Fu, 1 };
                        continue;
                    } else if (b >= 0xE0u && b <= 0xEFu) {
                        st.partial = PartialUtf8{ b & 0x0Fu, 2 };
                        continue;
                    } else if (b >= 0xF0u && b <= 0xF4u) {
                        st.partial = PartialUtf8{ b & 0x07u, 3 };
                        continue;
                    } else {
                        continue;
                    }
                }
            } else {
                if (b < 0x80u) {
                    cp = b;
                } else if (b >= 0xC2u && b <= 0xDFu) {
                    st.partial = PartialUtf8{ b & 0x1Fu, 1 };
                    continue;
                } else if (b >= 0xE0u && b <= 0xEFu) {
                    st.partial = PartialUtf8{ b & 0x0Fu, 2 };
                    continue;
                } else if (b >= 0xF0u && b <= 0xF4u) {
                    st.partial = PartialUtf8{ b & 0x07u, 3 };
                    continue;
                } else {
                    st.node = 0;
                    continue;
                }
            }
            uint32_t next = 0;
            for (const auto& kv : nodes_[st.node].kids) {
                if (kv.first == cp) { next = kv.second; break; }
            }
            if (next != 0) {
                st.node = next;
                const HitKind hk = nodes_[st.node].kind;
                if (hk != HitKind::None) {
                    return Hit{ hk, st.off - (uint64_t)nodes_[st.node].depth_bytes };
                }
            } else {
                /* Exact `until_pattern` reset-on-mismatch: consume `prefix + cp` and reset to 0. */
                st.node = 0;
            }
        }
        return Hit{};
    }

private:
    /* Mirror `gbnf.cpp::utf8_step_ok`: rejects overlong 3/4-byte forms, surrogates, >U+10FFFF. */
    static bool utf8_step_ok(uint32_t value, int n_remain_after) {
        if (n_remain_after == 2) return value >= 0x10u && value <= 0x10Fu;
        if (n_remain_after == 1) return value >= 0x20u && (value < 0x360u || value > 0x37Fu);
        return true;
    }

    struct Node {
        std::vector<std::pair<uint32_t, uint32_t>> kids;
        uint32_t depth_bytes = 0;
        HitKind  kind        = HitKind::None;
    };
    std::vector<Node> nodes_;
    uint32_t          max_len_ = 0;
};

/* Lossless <think>-deferred reasoner grammar wrapper (design credited to SGLang
 * `sgl-project/sglang`, `reasoner_grammar_backend.py`; clean-room C++ implementation for
 * Radiance Omni).
 *
 * While inside `<think>...</think>`, `deferring_think()` is true (causing `Sampler::build_step()`
 * to suppress EOG in O(1) whenever `!complete()`) and `fill_mask()` performs zero GBNF walks.
 * - Single-token (`close_len == 1`, dedicated special `</think>`): matches strictly on
 *   `ReasoningCount` (`token == span_.close`); `constrains()` is always false during `<think>`
 *   so literal `</think>` prose never triggers prematurely.
 * - Multi-token BPE (`close_len > 1`): tracks the byte stream via `WordScanner` and uses the
 *   cached per-`(vocab, close_str)` `CloseTailIndex` to ban every vocabulary token whose glued
 *   post-`</think>` tail is rejected by `inner_` for the current DFA state `scan_.s` (in O(1),
 *   zero GBNF walks), while replaying any accepted glued tail into `inner_->accept_str()` on
 *   activation with full lazy-push speculative `rollback()` safety.
 * - Optional `breaks` (e.g. `<tool_call>\n` under `tool_choice: "required"`): mirrors eager
 *   `reasoning_expr`'s exact two-branch semantics (`Branch U` unclosed break via `UntilTrieScanner`
 *   matching `until_pattern({close_core, breaks...})` + `Branch C` closed `</think>` into
 *   `tool-call`). While inside `<think>`, `inner_` stays pristine at root with zero GBNF mask
 *   walks; ONLY if a break marker actually matches before `</think>` does it lazily clone
 *   `inner_` into `break_inner_` to track `Branch U` in parallel with `Branch C` (lifting EOG
 *   suppression as soon as `break_inner_->complete()`, discarding `break_inner_` cleanly if the
 *   break was mere prose inside `<think>`, and even preserving exact dual-branch union if
 *   `</think>` appears inside an unclosed tool argument string).
 * - Thread-safety precondition: each `DeferredThinkGrammar` instance is owned and driven
 *   single-threaded by the scheduler/sampler for one request (`fill_mask()` may transiently probe
 *   `mutable break_inner_` via `push_state()`/`accept_token()`/`rollback()`). */
class DeferredThinkGrammar final : public GrammarBackend {
public:
    DeferredThinkGrammar(std::unique_ptr<GrammarBackend> inner, const ReasoningSpan& span,
                         int64_t n_vocab, bool start_active, const VocabView* vocab,
                         std::vector<std::string> breaks = {})
        : inner_(std::move(inner)), span_(span), vocab_(vocab), n_vocab_(n_vocab) {
        if (vocab_) {
            n_vocab_ = (n_vocab_ > 0) ? std::min<int64_t>(n_vocab_, vocab_->n_tokens())
                                      : vocab_->n_tokens();
        }
        const int clen = span_.effective_close_len();
        /* Start active immediately if deferral is disabled, cannot close, inner is lazy
         * (`!constrains()`), a multi-token close lacks the vocabulary needed for exact
         * byte-stream / glued-tail handling, or reasoning breaks lack vocab/speculate/clone. */
        if (start_active || !span_.has_close_seq() || !span_.starts_open || !inner_->constrains() ||
            (clen > 1 && !vocab_) ||
            (!breaks.empty() && (!vocab_ || !inner_->can_speculate() || !inner_->can_clone()))) {
            active_ = true;
            rc_.st = ReasoningCount::Done;
            return;
        }
        active_ = false;
        rc_.start(span_);

        std::string close_str;
        if (vocab_ && (clen > 1 || !breaks.empty())) {
            for (int i = 0; i < clen; ++i) {
                const int32_t tid = span_.effective_close_tok(i);
                if (tid < 0 || tid >= vocab_->n_tokens()) {
                    active_ = true;
                    rc_.st = ReasoningCount::Done;
                    return;
                }
                close_str += vocab_->token_piece(tid);
            }
        }

        if (!breaks.empty()) {
            if (close_str.empty()) {
                active_ = true;
                rc_.st = ReasoningCount::Done;
                return;
            }
            auto bsc = std::make_shared<UntilTrieScanner>();
            if (!bsc->build(close_str, breaks)) {
                active_ = true;
                rc_.st = ReasoningCount::Done;
                return;
            }
            break_scanner_ = std::move(bsc);
        }

        /* Single-token special `</think>` closes strictly on `ReasoningCount` (`span_.close`). */
        if (clen <= 1) return;

        /* Multi-token BPE `</think>`: build exact per-DFA-state glued-tail ban lists. */
        index_ = get_close_tail_index(vocab_, close_str);
        if (!index_) {
            active_ = true;
            rc_.st = ReasoningCount::Done;
            break_scanner_.reset();
            return;
        }
        if (!index_->unique_tails.empty()) {
            if (!inner_->can_speculate()) {
                /* Cannot safely probe glued tails without push_state/rollback; activate eagerly. */
                active_ = true;
                rc_.st = ReasoningCount::Done;
                index_.reset();
                break_scanner_.reset();
                return;
            }
            std::vector<uint8_t> tail_banned(index_->unique_tails.size(), 0);
            for (size_t ti = 0; ti < index_->unique_tails.size(); ++ti) {
                if (inner_->push_state() == RAD_OK) {
                    const int pst = inner_->accept_str(index_->unique_tails[ti], /*quiet=*/true);
                    (void)inner_->rollback();
                    if (pst < 0) tail_banned[ti] = 1;
                } else {
                    tail_banned[ti] = 1;
                }
            }
            banned_by_state_.resize(index_->by_state.size());
            for (size_t s = 0; s < index_->by_state.size(); ++s) {
                for (const auto& [tok, ti] : index_->by_state[s]) {
                    if (tail_banned[ti]) banned_by_state_[s].push_back(tok);
                }
            }
        }
    }

    int accept_token(int32_t token) override {
        if (fatal_status_ < 0) return fatal_status_;
        if (token < 0 || (n_vocab_ > 0 && token >= n_vocab_) ||
            (vocab_ && token >= vocab_->n_tokens())) {
            return RAD_E_INVAL;
        }
        /* EOG acceptance is strictly read-only whenever we manage dormant/dual/dead state
         * (never mutating or killing an incomplete sibling branch). Active single-branch calls
         * delegate straight to `inner_->accept_token()` so direct `make_deferred_think_grammar()`
         * fallbacks wrapping an untriggered lazy backend keep `inner_`'s exact EOG semantics. */
        if (vocab_ && vocab_->is_eog(token) &&
            (!active_ || break_active_alive_ || !inner_alive_)) {
            return complete() ? RAD_OK : RAD_E_STATE;
        }

        try {
            if (!active_) {
                rc_.push(span_, token);

                bool        close_matched = false;
                uint64_t    close_start   = WordScanner::npos;
                std::string close_tail;
                if (index_ && vocab_) {
                    const std::string& piece = vocab_->token_piece(token);
                    const uint64_t piece_start = scan_.off;
                    const uint64_t start = index_->scanner->feed(scan_, piece.data(), piece.size());
                    if (start != WordScanner::npos) {
                        close_matched = true;
                        close_start   = start;
                        const uint64_t match_end = start + (uint64_t)index_->scanner->max_len();
                        const size_t   tail_off  =
                            match_end > piece_start ? (size_t)(match_end - piece_start) : 0;
                        if (tail_off < piece.size()) close_tail = piece.substr(tail_off);
                    }
                } else {
                    close_matched = (rc_.st == ReasoningCount::Done);
                }

                /* Track direct reasoning-break branch (`Branch U`) via exact reset-on-mismatch
                 * `UntilTrieScanner`, keeping `inner_` pristine at root until `</think>`. */
                if (break_scanner_ && vocab_) {
                    const std::string& piece = vocab_->token_piece(token);
                    if (break_state_ == BreakState::Watching) {
                        const uint64_t piece_start = break_scan_.off;
                        const UntilTrieScanner::Hit hit =
                            break_scanner_->feed(break_scan_, piece.data(), piece.size());
                        if (hit.kind == UntilTrieScanner::HitKind::Close) {
                            /* `close_core` matched in `until_pattern({close_core, breaks...})`
                             * before any break -> `Branch U` cannot enter `tool-call`. */
                            break_state_ = BreakState::Dead;
                            break_tail_.clear();
                            break_tail_off_ = break_scan_.off;
                        } else if (hit.kind == UntilTrieScanner::HitKind::Break &&
                                   (!close_matched || (index_ && hit.start < close_start))) {
                            const uint64_t bstart = hit.start;
                            std::string replay;
                            if (bstart < piece_start) {
                                if (bstart >= break_tail_off_) {
                                    const size_t off = (size_t)(bstart - break_tail_off_);
                                    if (off < break_tail_.size()) replay.append(break_tail_, off);
                                }
                                replay.append(piece);
                            } else {
                                const size_t off = (size_t)(bstart - piece_start);
                                if (off < piece.size()) replay.append(piece, off);
                            }
                            break_tail_.clear();
                            break_tail_off_ = break_scan_.off;
                            break_inner_ = inner_->clone();
                            if (!break_inner_) return fail_fatal(RAD_E_NOMEM);
                            const int bst = break_inner_->accept_str(replay, /*quiet=*/true);
                            if (bst == RAD_OK) {
                                break_state_ = BreakState::Alive;
                            } else if (is_fatal_status(bst)) {
                                break_inner_.reset(); /* Watching => null at all prior snapshots */
                                return fail_fatal(bst);
                            } else {
                                break_state_ = BreakState::Dead;
                                break_inner_.reset(); /* Watching => null at all prior snapshots */
                            }
                        } else if (!close_matched) {
                            const size_t keep = break_scanner_->max_len() > 1
                                                    ? (size_t)(break_scanner_->max_len() - 1)
                                                    : 0;
                            if (keep > 0) {
                                break_tail_.append(piece);
                                if (break_tail_.size() > keep) {
                                    break_tail_.erase(0, break_tail_.size() - keep);
                                }
                                break_tail_off_ = break_scan_.off - (uint64_t)break_tail_.size();
                            }
                        }
                    } else if (break_state_ == BreakState::Alive) {
                        const int bp = ensure_break_pushed();
                        if (bp < 0) return fail_fatal(bp);
                        const int bst = break_inner_->accept_token(token);
                        if (is_fatal_status(bst)) return fail_fatal(bst);
                        if (bst < 0) {
                            break_state_ = BreakState::Dead;
                            if (saved_.empty()) break_inner_.reset();
                        }
                    }
                }

                if (!close_matched) return RAD_OK;

                active_             = true;
                rc_.st              = ReasoningCount::Done;
                break_active_alive_ = (break_state_ == BreakState::Alive && break_inner_ != nullptr);
                inner_alive_        = true;
                if (!close_tail.empty()) {
                    const int ip = ensure_inner_pushed();
                    if (ip < 0) return fail_fatal(ip);
                    const int ist = inner_->accept_str(
                        close_tail, /*quiet=*/!saved_.empty() || break_active_alive_);
                    if (is_fatal_status(ist)) return fail_fatal(ist);
                    if (ist < 0) {
                        inner_alive_ = false;
                        if (break_active_alive_) return RAD_OK;
                        return ist;
                    }
                }
                return RAD_OK;
            }

            if (!break_active_alive_) {
                if (!inner_alive_) return RAD_E_STATE;
                const int ip = ensure_inner_pushed();
                if (ip < 0) return fail_fatal(ip);
                const int ist = inner_->accept_token(token);
                if (is_fatal_status(ist)) return fail_fatal(ist);
                return ist;
            }

            bool ran_inner = false, ran_break = false;
            int ist = RAD_E_STATE, bst = RAD_E_STATE;
            if (inner_alive_) {
                ran_inner = true;
                const int ip = ensure_inner_pushed();
                if (ip < 0) return fail_fatal(ip);
                ist = inner_->accept_token(token);
                if (is_fatal_status(ist)) return fail_fatal(ist);
                if (ist < 0) inner_alive_ = false;
            }
            if (break_active_alive_) {
                ran_break = true;
                const int bp = ensure_break_pushed();
                if (bp < 0) return fail_fatal(bp);
                bst = break_inner_->accept_token(token);
                if (is_fatal_status(bst)) return fail_fatal(bst);
                if (bst < 0) {
                    break_active_alive_ = false;
                    if (saved_.empty()) break_inner_.reset();
                }
            }
            if (inner_alive_ || break_active_alive_) return RAD_OK;
            if (ran_inner) return ist;
            if (ran_break) return bst;
            return RAD_E_STATE;
        } catch (const std::bad_alloc&) {
            return fail_fatal(RAD_E_NOMEM);
        }
    }

    int accept_str(const std::string& s, bool quiet = false) override {
        if (fatal_status_ < 0) return fatal_status_;
        if (!active_) return RAD_E_UNSUPPORTED;
        try {
            if (!break_active_alive_) {
                if (!inner_alive_) return RAD_E_STATE;
                const int ip = ensure_inner_pushed();
                if (ip < 0) return fail_fatal(ip);
                const int ist = inner_->accept_str(s, quiet);
                if (is_fatal_status(ist)) return fail_fatal(ist);
                return ist;
            }
            /* When both branches are live, either branch may legitimately reject valid dual-alive
             * text, so pass `quiet = true` unless only a single branch remains alive. */
            const bool dual = inner_alive_ && break_active_alive_;
            bool ran_inner = false, ran_break = false;
            int ist = RAD_E_STATE, bst = RAD_E_STATE;
            if (inner_alive_) {
                ran_inner = true;
                const int ip = ensure_inner_pushed();
                if (ip < 0) return fail_fatal(ip);
                ist = inner_->accept_str(s, dual ? true : quiet);
                if (is_fatal_status(ist)) return fail_fatal(ist);
                if (ist < 0) inner_alive_ = false;
            }
            if (break_active_alive_) {
                ran_break = true;
                const int bp = ensure_break_pushed();
                if (bp < 0) return fail_fatal(bp);
                bst = break_inner_->accept_str(s, dual ? true : quiet);
                if (is_fatal_status(bst)) return fail_fatal(bst);
                if (bst < 0) {
                    break_active_alive_ = false;
                    if (saved_.empty()) break_inner_.reset();
                }
            }
            if (inner_alive_ || break_active_alive_) return RAD_OK;
            if (ran_inner) return ist;
            if (ran_break) return bst;
            return RAD_E_STATE;
        } catch (const std::bad_alloc&) {
            return fail_fatal(RAD_E_NOMEM);
        }
    }

    int fill_mask(uint32_t* bitmask, int64_t n_words) const override {
        if (fatal_status_ < 0) return fatal_status_;
        try {
            if (!active_) {
                if (!bitmask) return RAD_E_INVAL;
                if (n_words < 0 || (n_vocab_ > 0 && n_words < bitmask_words(n_vocab_)))
                    return RAD_E_SHAPE;
                if (n_vocab_ > 0) {
                    const int64_t used = bitmask_words(n_vocab_);
                    std::fill(bitmask, bitmask + used, 0xFFFFFFFFu);
                    if (const int rem = (int)(n_vocab_ & 31))
                        bitmask[used - 1] = (1u << rem) - 1u;
                    if (n_words > used) std::fill(bitmask + used, bitmask + n_words, 0u);
                } else if (n_words > 0) {
                    std::fill(bitmask, bitmask + n_words, 0xFFFFFFFFu);
                }
                if (banning_glued_tail()) {
                    const bool probe_break = (break_state_ == BreakState::Alive && break_inner_ &&
                                              break_inner_->can_speculate());
                    for (int32_t id : banned_by_state_[scan_.s]) {
                        if (id < 0 || (n_vocab_ > 0 && id >= n_vocab_) || (id >> 5) >= n_words)
                            continue;
                        if (probe_break) {
                            const int ps = break_inner_->push_state();
                            if (is_fatal_status(ps)) return ps;
                            if (ps == RAD_OK) {
                                struct RollbackGuard {
                                    GrammarBackend* g;
                                    ~RollbackGuard() { (void)g->rollback(); }
                                } rg{ break_inner_.get() };
                                const int ast = break_inner_->accept_token(id);
                                if (is_fatal_status(ast)) return ast;
                                if (ast == RAD_OK) continue;
                            }
                        }
                        bitmask[id >> 5] &= ~(1u << (uint32_t)(id & 31));
                    }
                }
                return RAD_OK;
            }
            if (!break_active_alive_) {
                if (!inner_alive_) return RAD_E_STATE;
                return inner_->fill_mask(bitmask, n_words);
            }
            if (!inner_alive_) return break_inner_->fill_mask(bitmask, n_words);
            if (!bitmask) return RAD_E_INVAL;
            if (n_words < 0) return RAD_E_SHAPE;
            const int is = inner_->fill_mask(bitmask, n_words);
            if (is_fatal_status(is)) return is;
            std::vector<uint32_t> tmp((size_t)n_words, 0u);
            const int bs = break_inner_->fill_mask(tmp.data(), n_words);
            if (is_fatal_status(bs)) return bs;
            if (is >= 0 && bs >= 0) {
                for (int64_t w = 0; w < n_words; ++w) bitmask[w] |= tmp[(size_t)w];
                return RAD_OK;
            }
            if (is >= 0) return RAD_OK;
            if (bs >= 0) {
                std::memcpy(bitmask, tmp.data(), (size_t)n_words * sizeof(uint32_t));
                return RAD_OK;
            }
            return RAD_E_STATE;
        } catch (const std::bad_alloc&) {
            return RAD_E_NOMEM;
        }
    }

    bool complete() const override {
        if (fatal_status_ < 0) return false;
        if (active_) {
            return (inner_alive_ && inner_->complete()) ||
                   (break_active_alive_ && break_inner_ && break_inner_->complete());
        }
        return break_state_ == BreakState::Alive && break_inner_ && break_inner_->complete();
    }
    bool constrains() const override {
        if (fatal_status_ < 0) return true;
        if (active_) {
            /* Dead active grammar MUST keep `constrains() == true` so `Sampler::build_step()`
             * calls `fill_mask()`, receives `RAD_E_STATE`, and fails the request cleanly rather
             * than letting generation continue unconstrained. */
            if (!inner_alive_ && !break_active_alive_) return true;
            return (inner_alive_ && inner_->constrains()) ||
                   (break_active_alive_ && break_inner_ && break_inner_->constrains());
        }
        return banning_glued_tail();
    }
    bool     deferring_think() const override { return fatal_status_ >= 0 && !active_; }
    /* `break_inner_` is a clone of `inner_` sharing the same `GbnfProgram` counter, so
     * `inner_->masks_walked()` already reflects any walks performed by either branch. */
    uint64_t masks_walked() const override { return inner_->masks_walked(); }
    bool     can_speculate() const override { return inner_->can_speculate(); }

    int push_state() override {
        if (!inner_->can_speculate()) return RAD_E_UNSUPPORTED;
        try {
            saved_.push_back(Snapshot{ fatal_status_, active_, inner_alive_, break_active_alive_,
                                       rc_, scan_, break_scan_, break_tail_, break_tail_off_,
                                       break_state_, /*had_break_inner=*/break_inner_ != nullptr,
                                       /*inner_pushed=*/false, /*break_pushed=*/false });
            return RAD_OK;
        } catch (const std::bad_alloc&) {
            return RAD_E_NOMEM;
        }
    }

    int rollback() override {
        if (saved_.empty()) return RAD_E_STATE;
        Snapshot s = std::move(saved_.back());
        saved_.pop_back();
        int st = RAD_OK;
        if (s.inner_pushed) st = inner_->rollback();
        if (s.break_pushed) {
            const int bst = break_inner_->rollback();
            if (st == RAD_OK) st = bst;
        } else if (!s.had_break_inner) {
            break_inner_.reset();
        }
        fatal_status_       = s.fatal_status;
        active_             = s.active;
        inner_alive_        = s.inner_alive;
        break_active_alive_ = s.break_active_alive;
        rc_                 = s.rc;
        scan_               = s.scan;
        break_scan_         = s.break_scan;
        break_tail_         = std::move(s.break_tail);
        break_tail_off_     = s.break_tail_off;
        break_state_        = s.break_state;
        /* If we unwound to committed state and the break branch is dead/idle, free its handle. */
        if (saved_.empty() &&
            ((!active_ && break_state_ != BreakState::Alive) ||
             (active_ && !break_active_alive_))) {
            break_inner_.reset();
        }
        return st;
    }

    int peek_forced_tokens(int max_steps, int32_t* out_ids,
                           uint32_t* scratch = nullptr, int64_t scratch_words = 0,
                           const int32_t* stop_ids = nullptr, int n_stop = 0,
                           const int32_t* suppress_ids = nullptr,
                           int n_suppress = 0) override {
        /* Strictly zero jumps while poisoned or deferred inside `<think>...</think>`. Once
         * `</think>` closes (`active_ == true`), delegate only when strictly ONE branch is alive
         * (either `inner_` or `break_inner_`); when both branches are simultaneously alive the
         * active mask is their union, so conservatively return 0 to guarantee 0 false forced tokens. */
        if (fatal_status_ < 0 || !active_) return 0;
        if (inner_alive_ && break_active_alive_) return 0;
        if (inner_alive_) {
            return inner_->peek_forced_tokens(max_steps, out_ids, scratch, scratch_words,
                                              stop_ids, n_stop, suppress_ids, n_suppress);
        }
        if (break_active_alive_ && break_inner_) {
            return break_inner_->peek_forced_tokens(max_steps, out_ids, scratch, scratch_words,
                                                    stop_ids, n_stop, suppress_ids, n_suppress);
        }
        return 0;
    }

private:
    enum class BreakState : uint8_t { Watching = 0, Alive = 1, Dead = 2 };

    static bool is_fatal_status(int st) { return st < 0 && st != RAD_E_STATE; }

    /* Poison the wrapper on fatal accept errors (`RAD_E_FULL`, `RAD_E_NOMEM`, etc.) so the next
     * `Sampler::build_step()` sees `constrains() == true` and fails the request cleanly rather
     * than continuing with a desynchronized or half-union mask (re-wound cleanly by `rollback()`
     * when hit on a speculative draft branch). */
    int fail_fatal(int st) {
        fatal_status_       = st;
        active_             = true;
        inner_alive_        = false;
        break_active_alive_ = false;
        break_state_        = BreakState::Dead;
        if (saved_.empty()) break_inner_.reset();
        return st;
    }

    int ensure_inner_pushed() {
        if (!saved_.empty() && !saved_.back().inner_pushed) {
            const int ps = inner_->push_state();
            if (ps < 0) return ps;
            saved_.back().inner_pushed = true;
        }
        return RAD_OK;
    }

    int ensure_break_pushed() {
        if (!saved_.empty() && saved_.back().had_break_inner && !saved_.back().break_pushed) {
            const int ps = break_inner_->push_state();
            if (ps < 0) return ps;
            saved_.back().break_pushed = true;
        }
        return RAD_OK;
    }

    bool banning_glued_tail() const {
        return !active_ && scan_.s < banned_by_state_.size() && !banned_by_state_[scan_.s].empty();
    }

    struct Snapshot {
        int                     fatal_status       = RAD_OK;
        bool                    active             = false;
        bool                    inner_alive        = true;
        bool                    break_active_alive = false;
        ReasoningCount          rc{};
        WordScanner::State      scan{};
        UntilTrieScanner::State break_scan{};
        std::string             break_tail;
        uint64_t                break_tail_off     = 0;
        BreakState              break_state        = BreakState::Watching;
        bool                    had_break_inner    = false;
        bool                    inner_pushed       = false;
        bool                    break_pushed       = false;
    };

    std::unique_ptr<GrammarBackend>          inner_;
    mutable std::unique_ptr<GrammarBackend>  break_inner_; /* single-threaded per-request owner */
    ReasoningSpan                            span_;
    const VocabView*                         vocab_              = nullptr;
    int64_t                                  n_vocab_            = 0;
    ReasoningCount                           rc_{};
    std::shared_ptr<const CloseTailIndex>    index_;
    WordScanner::State                       scan_{};
    std::vector<std::vector<int32_t>>        banned_by_state_;
    std::shared_ptr<const UntilTrieScanner>  break_scanner_;
    UntilTrieScanner::State                  break_scan_{};
    std::string                              break_tail_;
    uint64_t                                 break_tail_off_     = 0;
    BreakState                               break_state_        = BreakState::Watching;
    int                                      fatal_status_       = RAD_OK;
    bool                                     active_             = false;
    bool                                     inner_alive_        = true;
    bool                                     break_active_alive_ = false;
    std::vector<Snapshot>                    saved_;
};

int gbnf_ctor(const GrammarSpec& spec, const VocabView& vocab,
              std::unique_ptr<GrammarBackend>* out, std::string* err) {
    std::string text = spec.text;

    /* A JSON Schema is compiled to GBNF and run on the same machine, not a second backend. */
    if (spec.kind == GrammarKind::JsonSchema) {
        std::string gbnf;
        const int st = grammar_from_json_schema(spec.text, spec.root, &gbnf, err);
        if (st < 0) return st;
        text = std::move(gbnf);
    }

    const std::string root = spec.root.empty() ? "root" : spec.root;
    std::unique_ptr<GbnfGrammar> g;
    int st = RAD_OK;
    if (spec.program && spec.text.empty()) {
        st = GbnfGrammar::create_from_program(spec.program, &vocab, spec.lazy,
                                              spec.trigger_words, spec.trigger_tokens, &g, err);
    } else if (spec.program && spec.kind == GrammarKind::Gbnf &&
               gbnf_program_matches(*spec.program, &vocab, root, text)) {
        st = GbnfGrammar::create_from_program(spec.program, &vocab, spec.lazy,
                                              spec.trigger_words, spec.trigger_tokens, &g, err);
    } else {
        st = GbnfGrammar::create(text, root, &vocab,
                                 spec.lazy, spec.trigger_words, spec.trigger_tokens, &g, err);
    }
    if (st < 0) return st;

    if (!spec.prefix.empty()) {
        const int ps = g->accept_str(spec.prefix);
        if (ps < 0) {
            /* The grammar rejects the generation prompt; masking from here would use a state
             * that does not describe this request, so refuse. */
            if (err) *err = "the grammar does not admit this template's generation prompt, so it "
                            "cannot be positioned at the start of the reply";
            return ps;
        }
    }

    std::unique_ptr<GrammarBackend> backend = std::make_unique<GbnfBackend>(std::move(g));
    if (spec.defer_think && !spec.lazy && !spec.think_start_active &&
        spec.think_span.has_close_seq() && spec.think_span.starts_open) {
        backend = std::make_unique<DeferredThinkGrammar>(std::move(backend), spec.think_span,
                                                         vocab.n_tokens(), /*start_active=*/false,
                                                         &vocab, spec.think_breaks);
    }
    *out = std::move(backend);
    return RAD_OK;
}

}  /* namespace */

std::unique_ptr<GrammarBackend> make_deferred_think_grammar(
    std::unique_ptr<GrammarBackend> inner, const ReasoningSpan& span,
    int64_t n_vocab, bool start_active, const VocabView* vocab,
    std::vector<std::string> breaks) {
    if (!inner) return nullptr;
    return std::make_unique<DeferredThinkGrammar>(std::move(inner), span, n_vocab, start_active,
                                                  vocab, std::move(breaks));
}

int grammar_create(const GrammarSpec& spec, const VocabView& vocab,
                   std::unique_ptr<GrammarBackend>* out, std::string* err) {
    if (!out) return RAD_E_INVAL;
    if (spec.text.empty() && !spec.program) {
        if (err) *err = "empty grammar";
        return RAD_E_INVAL;
    }

    /* The compiler returns its own failures as statuses; only bad_alloc can escape. This runs on
     * the admission and scheduler threads, where an escaping exception would end every request. */
    try {
        return gbnf_ctor(spec, vocab, out, err);
    } catch (const std::bad_alloc&) {
        if (err) *err = "out of memory building the grammar";
        return RAD_E_NOMEM;
    }
}

}  /* namespace rad */
