// OMNI-ONLY — DO NOT UPSTREAM
// coproc_proto — <kb> offline real-time read-only local knowledge index (BM25 + exact title).
// SPDX-License-Identifier: Apache-2.0
#include <coproc/kb_coproc.hpp>
#include <coproc/cos_bus_abi_v1.h>

#include "text_internal.hpp"
#include "text_json.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace coproc {
namespace {

using text_detail::Exec;
using text_detail::JsonError;
using text_detail::JsonValue;
using text_detail::ascii_lower;
using text_detail::checkpoint;
using text_detail::is_ascii_alpha;
using text_detail::is_ascii_digit;
using text_detail::is_ascii_space;
using text_detail::json_parse;

std::string_view trim_sv(std::string_view s) noexcept {
  size_t b = 0, e = s.size();
  while (b < e && is_ascii_space(static_cast<unsigned char>(s[b]))) ++b;
  while (e > b && is_ascii_space(static_cast<unsigned char>(s[e - 1]))) --e;
  return s.substr(b, e - b);
}

std::string lower_ascii(std::string_view s) {
  std::string out;
  out.reserve(s.size());
  for (char c : s) out.push_back(static_cast<char>(ascii_lower(static_cast<unsigned char>(c))));
  return out;
}

// Minimal deterministic UTF-8 decoder (advances `i`, returns U+FFFD on invalid bytes).
uint32_t decode_utf8_cp(std::string_view s, size_t& i) noexcept {
  unsigned char b0 = static_cast<unsigned char>(s[i]);
  if (b0 < 0x80) { ++i; return b0; }
  if ((b0 & 0xE0) == 0xC0 && i + 1 < s.size()) {
    unsigned char b1 = static_cast<unsigned char>(s[i + 1]);
    if ((b1 & 0xC0) == 0x80) {
      uint32_t cp = ((uint32_t)(b0 & 0x1F) << 6) | (b1 & 0x3F);
      if (cp >= 0x80) { i += 2; return cp; }
    }
  } else if ((b0 & 0xF0) == 0xE0 && i + 2 < s.size()) {
    unsigned char b1 = static_cast<unsigned char>(s[i + 1]);
    unsigned char b2 = static_cast<unsigned char>(s[i + 2]);
    if ((b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80) {
      uint32_t cp = ((uint32_t)(b0 & 0x0F) << 12) | ((uint32_t)(b1 & 0x3F) << 6) | (b2 & 0x3F);
      if (cp >= 0x800 && !(cp >= 0xD800 && cp <= 0xDFFF)) { i += 3; return cp; }
    }
  } else if ((b0 & 0xF8) == 0xF0 && i + 3 < s.size()) {
    unsigned char b1 = static_cast<unsigned char>(s[i + 1]);
    unsigned char b2 = static_cast<unsigned char>(s[i + 2]);
    unsigned char b3 = static_cast<unsigned char>(s[i + 3]);
    if ((b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80 && (b3 & 0xC0) == 0x80) {
      uint32_t cp = ((uint32_t)(b0 & 0x07) << 18) | ((uint32_t)(b1 & 0x3F) << 12) |
                    ((uint32_t)(b2 & 0x3F) << 6) | (b3 & 0x3F);
      if (cp >= 0x10000 && cp <= 0x10FFFF) { i += 4; return cp; }
    }
  }
  ++i;
  return 0xFFFD;
}

void encode_utf8_cp(uint32_t cp, std::string& out) {
  if (cp < 0x80) {
    out.push_back(static_cast<char>(cp));
  } else if (cp < 0x800) {
    out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else if (cp < 0x10000) {
    out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else if (cp <= 0x10FFFF) {
    out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  }
}

uint32_t fold_unicode_lower(uint32_t cp) noexcept {
  if (cp >= 'A' && cp <= 'Z') return cp + 32;
  // Latin-1 Supplement uppercase: U+00C0..U+00D6 and U+00D8..U+00DE
  if ((cp >= 0x00C0 && cp <= 0x00D6) || (cp >= 0x00D8 && cp <= 0x00DE)) return cp + 32;
  // Latin Extended-A common pairs (even=upper, odd=lower for U+0100..U+012E, etc.)
  if (cp == 0x0152) return 0x0153; // Œ -> œ
  if (cp == 0x0178) return 0x00FF; // Ÿ -> ÿ
  if (cp == 0x1E9E) return 0x00DF; // ẞ -> ß
  if (cp >= 0x0100 && cp <= 0x0136 && (cp & 1) == 0) return cp + 1;
  if (cp >= 0x0139 && cp <= 0x0147 && (cp & 1) == 1) return cp + 1;
  if (cp >= 0x014A && cp <= 0x0176 && (cp & 1) == 0) return cp + 1;
  if (cp >= 0x0179 && cp <= 0x017D && (cp & 1) == 1) return cp + 1;
  return cp;
}

bool is_word_cp(uint32_t cp) noexcept {
  if (cp < 0x80) {
    unsigned char c = static_cast<unsigned char>(cp);
    return is_ascii_alpha(c) || is_ascii_digit(c) || c == '_';
  }
  // Keep Latin-1 letters (excl. × U+00D7 and ÷ U+00F7), Latin Extended, Greek, Cyrillic, etc.
  if (cp >= 0x00C0 && cp <= 0x00FF) return cp != 0x00D7 && cp != 0x00F7;
  if (cp >= 0x0100 && cp <= 0x02AF) return true;
  if (cp >= 0x0370 && cp <= 0x1FFF) return true;
  if (cp >= 0x3040 && cp <= 0xD7AF) return true;
  return false;
}

std::string lower_utf8(std::string_view s) {
  std::string out;
  out.reserve(s.size());
  size_t i = 0;
  while (i < s.size()) {
    uint32_t cp = decode_utf8_cp(s, i);
    encode_utf8_cp(fold_unicode_lower(cp), out);
  }
  return out;
}

// ASCII diacritic fold for Latin-1 / common European letters (Münster -> munster, Größe -> grosse)
std::string fold_diacritics_ascii(std::string_view lower_u8) {
  std::string out;
  out.reserve(lower_u8.size());
  size_t i = 0;
  while (i < lower_u8.size()) {
    uint32_t cp = decode_utf8_cp(lower_u8, i);
    if (cp < 0x80) {
      out.push_back(static_cast<char>(cp));
      continue;
    }
    switch (cp) {
      case 0x00E0: case 0x00E1: case 0x00E2: case 0x00E3: case 0x00E4: case 0x00E5: out.push_back('a'); break;
      case 0x00E6: out += "ae"; break;
      case 0x00E7: out.push_back('c'); break;
      case 0x00E8: case 0x00E9: case 0x00EA: case 0x00EB: out.push_back('e'); break;
      case 0x00EC: case 0x00ED: case 0x00EE: case 0x00EF: out.push_back('i'); break;
      case 0x00F0: out.push_back('d'); break;
      case 0x00F1: out.push_back('n'); break;
      case 0x00F2: case 0x00F3: case 0x00F4: case 0x00F5: case 0x00F6: case 0x00F8: out.push_back('o'); break;
      case 0x0153: out += "oe"; break;
      case 0x00F9: case 0x00FA: case 0x00FB: case 0x00FC: out.push_back('u'); break;
      case 0x00FD: case 0x00FF: out.push_back('y'); break;
      case 0x00DF: out += "ss"; break;
      default: encode_utf8_cp(cp, out); break;
    }
  }
  return out;
}

const std::unordered_set<std::string_view>& stop_words() {
  static const std::unordered_set<std::string_view> sw = {
      "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
      "has", "have", "in", "is", "it", "of", "on", "or", "that", "the",
      "this", "to", "was", "were", "with",
      // Minimal high-frequency stop words for DE/FR/ES/PT/IT/NL
      "der", "die", "das", "und", "den", "dem", "des", "ein", "eine", "von", "zu", "mit", "ist", "im", "auf",
      "le", "la", "les", "de", "du", "et", "en", "un", "une", "est", "pour", "par",
      "el", "los", "las", "del", "una", "por", "con", "es", "para",
  };
  return sw;
}

std::string light_stem_ascii(std::string_view w) {
  // Conservative inflectional stemmer for plain ASCII words (skips code identifiers with _ . digits).
  if (w.size() < 4) return {};
  for (char c : w) {
    if (c < 'a' || c > 'z') return {};
  }
  auto ends = [&](std::string_view sfx) {
    return w.size() > sfx.size() + 2 && w.compare(w.size() - sfx.size(), sfx.size(), sfx) == 0;
  };
  std::string out(w);
  if (ends("ies")) {
    out.resize(out.size() - 3);
    out.push_back('y');
  } else if (ends("ing")) {
    out.resize(out.size() - 3);
    if (out.size() >= 3 && out.back() == out[out.size() - 2] &&
        out.back() != 'l' && out.back() != 's' && out.back() != 'z') {
      out.pop_back();
    }
  } else if (ends("ied")) {
    out.resize(out.size() - 3);
    out.push_back('y');
  } else if (ends("ed")) {
    out.resize(out.size() - 2);
  } else if (ends("es") && (w.size() >= 5) &&
             (w[w.size() - 3] == 's' || w[w.size() - 3] == 'x' || w[w.size() - 3] == 'z' ||
              w[w.size() - 3] == 'h')) {
    out.resize(out.size() - 2);
  } else if (w.size() >= 4 && w.back() == 's' && w[w.size() - 2] != 's' && w[w.size() - 2] != 'u') {
    out.pop_back();
  }
  // Drop trailing silent 'e' on >=4 char stems so "brine"/"brining" and "transpose"/"transposing" unify.
  if (out.size() >= 4 && out.back() == 'e' && out[out.size() - 2] != 'e') {
    out.pop_back();
  }
  return out;
}

bool is_ascii_upper(char c) noexcept {
  return c >= 'A' && c <= 'Z';
}

bool is_ascii_lower_ch(char c) noexcept {
  return c >= 'a' && c <= 'z';
}

bool is_camel_case_ident(std::string_view raw) noexcept {
  for (size_t i = 1; i < raw.size(); ++i) {
    // lower/digit -> UPPER transition (e.g. hipMemcpyAsync, MyClass, v2Api)
    if (is_ascii_upper(raw[i]) &&
        (is_ascii_lower_ch(raw[i - 1]) ||
         is_ascii_digit(static_cast<unsigned char>(raw[i - 1])))) {
      return true;
    }
    // Acronym + Word transition (e.g. MTLHeap, QMainWindow, HTTPServer)
    if (i >= 2 && is_ascii_lower_ch(raw[i]) &&
        is_ascii_upper(raw[i - 1]) && is_ascii_upper(raw[i - 2])) {
      return true;
    }
  }
  return false;
}

// Splits a CamelCase or snake_case identifier into lowercase sub-words (len >= 2).
std::vector<std::string> split_ident_subwords(std::string_view raw) {
  std::vector<std::string> parts;
  std::string cur;
  auto flush = [&]() {
    if (cur.size() >= 2 && cur.size() <= 96) {
      parts.push_back(std::move(cur));
    }
    cur.clear();
  };
  for (size_t i = 0; i < raw.size(); ++i) {
    char c = raw[i];
    if (c == '_') {
      flush();
      continue;
    }
    if (!cur.empty() && is_ascii_upper(c)) {
      const char prev = raw[i - 1];
      const bool next_lower = (i + 1 < raw.size()) && is_ascii_lower_ch(raw[i + 1]);
      if (is_ascii_lower_ch(prev) || is_ascii_digit(static_cast<unsigned char>(prev)) ||
          (is_ascii_upper(prev) && next_lower)) {
        flush();
      }
    }
    cur.push_back(static_cast<char>(ascii_lower(static_cast<unsigned char>(c))));
  }
  flush();
  return parts;
}

struct ParsedCompoundToken {
  std::string raw;                      // original case slice (e.g. "hipMemcpyAsync", "tokio::select")
  std::string lower;                    // UTF-8 lowercased full token
  bool has_compound_sep = false;        // contains ::, ., ->, /
  bool has_underscore = false;          // contains _
  bool has_trailing_ns = false;         // ends with :: or -> (e.g. "rust::", "hip::")
  bool is_camel = false;                // e.g. "hipMemcpyAsync"
  std::vector<std::string> raw_segs;    // segments split on ::, ., ->, /
  std::vector<std::string> lower_segs;  // lowercased segments
  std::vector<std::string> ns_prefixes; // e.g. "tokio::", "rust::"
};

// Scans text into word and compound code identifier tokens preserving `::`, `.`, `->`, `_`, `/`.
std::vector<ParsedCompoundToken> scan_compound_tokens(std::string_view text) {
  std::vector<ParsedCompoundToken> out;
  size_t i = 0;
  while (i < text.size()) {
    size_t tok_start = i;
    size_t probe = i;
    uint32_t cp = decode_utf8_cp(text, probe);
    if (!is_word_cp(cp)) {
      i = probe;
      continue;
    }

    ParsedCompoundToken pt;
    std::string cur_raw;
    std::string cur_low;
    auto push_seg = [&]() {
      if (!cur_raw.empty()) {
        pt.raw_segs.push_back(std::move(cur_raw));
        pt.lower_segs.push_back(std::move(cur_low));
        cur_raw.clear();
        cur_low.clear();
      }
    };

    while (i < text.size()) {
      size_t next_i = i;
      uint32_t c = decode_utf8_cp(text, next_i);
      if (is_word_cp(c)) {
        cur_raw.append(text.data() + i, next_i - i);
        encode_utf8_cp(fold_unicode_lower(c), cur_low);
        if (c == '_') pt.has_underscore = true;
        i = next_i;
        continue;
      }
      // Check compound code separators: `::`, `->`, `.`, `/`
      if (i + 1 < text.size() && text[i] == ':' && text[i + 1] == ':') {
        if (!cur_low.empty()) {
          pt.ns_prefixes.push_back(cur_low + "::");
        }
        push_seg();
        pt.has_compound_sep = true;
        i += 2;
        // Peek if another word follows; if not, mark trailing namespace prefix (e.g. `rust::`, `hip::`).
        size_t peek = i;
        if (peek < text.size() && is_word_cp(decode_utf8_cp(text, peek))) {
          continue;
        }
        pt.has_trailing_ns = true;
        break;
      }
      if (i + 1 < text.size() && text[i] == '-' && text[i + 1] == '>') {
        if (!cur_low.empty()) {
          pt.ns_prefixes.push_back(cur_low + "->");
        }
        push_seg();
        pt.has_compound_sep = true;
        i += 2;
        size_t peek = i;
        if (peek < text.size() && is_word_cp(decode_utf8_cp(text, peek))) {
          continue;
        }
        pt.has_trailing_ns = true;
        break;
      }
      if ((text[i] == '.' || text[i] == '/') && i + 1 < text.size()) {
        size_t peek = i + 1;
        uint32_t ncp = decode_utf8_cp(text, peek);
        // Only treat `.` or `/` as compound code separator when followed by a word char
        // (avoids gluing sentence-ending periods; also skip pure decimal numbers like 78.37).
        if (is_word_cp(ncp)) {
          bool prev_all_digits = !cur_raw.empty();
          for (char ch : cur_raw) {
            if (!is_ascii_digit(static_cast<unsigned char>(ch))) { prev_all_digits = false; break; }
          }
          if (!(text[i] == '.' && prev_all_digits && ncp < 0x80 &&
                is_ascii_digit(static_cast<unsigned char>(ncp)))) {
            push_seg();
            pt.has_compound_sep = true;
            i += 1;
            continue;
          }
        }
      }
      break;
    }
    push_seg();
    pt.raw.assign(text.data() + tok_start, i - tok_start);
    pt.lower = lower_utf8(pt.raw);
    if (!pt.has_compound_sep && pt.raw_segs.size() == 1) {
      pt.is_camel = is_camel_case_ident(pt.raw_segs[0]);
    }
    if (!pt.lower.empty() && pt.lower.size() <= 128) {
      out.push_back(std::move(pt));
    }
  }
  return out;
}

std::vector<std::string> tokenize_terms(std::string_view text, bool drop_stops = true) {
  std::vector<std::string> toks;
  auto parsed = scan_compound_tokens(text);
  for (const auto& pt : parsed) {
    if (pt.has_compound_sep) {
      // Index exact compound identifier (e.g. `=torch.load`, `=tokio::select`, `=std::expected`,
      // `=sqlite3.connection.load_extension`, `=fs/promises`, `=ptr->field`).
      if (pt.lower.size() >= 3 && pt.lower.size() <= 96) {
        toks.push_back("=" + pt.lower);
      }
      // Index namespace prefixes (`=tokio::`, `=rust::`, `=hip::`, `=std::`).
      for (const auto& ns : pt.ns_prefixes) {
        if (ns.size() >= 3 && ns.size() <= 96) {
          toks.push_back("=" + ns);
        }
      }
      // Index trailing 2-segment compound suffix (e.g. `connection.load_extension`) if >= 3 segs.
      if (pt.lower_segs.size() >= 3) {
        const size_t n = pt.lower_segs.size();
        const std::string tail2 = pt.lower_segs[n - 2] + "." + pt.lower_segs[n - 1];
        if (tail2.size() <= 96) toks.push_back("=" + tail2);
      }
      // Index each individual segment (preserving exact `_` / CamelCase segments too!).
      for (size_t si = 0; si < pt.lower_segs.size(); ++si) {
        const std::string& seg = pt.lower_segs[si];
        const std::string& rseg = pt.raw_segs[si];
        if (seg.size() < 2 || seg.size() > 96) continue;
        const bool seg_has_us = seg.find('_') != std::string::npos;
        const bool seg_camel = is_camel_case_ident(rseg);
        if (seg_has_us || seg_camel) {
          toks.push_back("=" + seg);
          toks.push_back(seg);
          // Index sub-words for plain-English recall (e.g. "load extension", "hip memcpy async").
          for (const auto& sw : split_ident_subwords(rseg)) {
            if (!drop_stops || !stop_words().count(sw)) {
              toks.push_back(sw);
            }
          }
        } else if (!drop_stops || !stop_words().count(seg)) {
          std::string folded = fold_diacritics_ascii(seg);
          std::string stem = light_stem_ascii(folded);
          toks.push_back(seg);
          if (!folded.empty() && folded != seg) toks.push_back(std::move(folded));
          if (!stem.empty()) toks.push_back("~" + stem);
        }
      }
      continue;
    }

    // Single-segment word or identifier (possibly snake_case or CamelCase).
    if (pt.lower.size() < 2 || pt.lower.size() > 96) continue;
    if (pt.has_underscore || pt.is_camel) {
      toks.push_back("=" + pt.lower);
      toks.push_back(pt.lower);
      for (const auto& sw : split_ident_subwords(pt.raw)) {
        if (!drop_stops || !stop_words().count(sw)) {
          toks.push_back(sw);
        }
      }
      continue;
    }

    if (!drop_stops || !stop_words().count(pt.lower)) {
      std::string folded = fold_diacritics_ascii(pt.lower);
      std::string stem = light_stem_ascii(folded);
      toks.push_back(pt.lower);
      if (!folded.empty() && folded != pt.lower) {
        toks.push_back(std::move(folded));
      }
      if (!stem.empty()) {
        toks.push_back("~" + stem);
      }
    }
  }
  return toks;
}

const JsonValue* find_obj_member(const JsonValue& obj, std::string_view k) noexcept {
  if (obj.kind != JsonValue::Kind::Object) return nullptr;
  for (const auto& kv : obj.members) {
    if (kv.first == k) return &kv.second;
  }
  return nullptr;
}

std::string sanitize_excerpt(std::string_view body, size_t max_bytes) {
  std::string out;
  out.reserve(std::min(body.size(), max_bytes) + 4);
  bool truncated = false;
  for (char c : body) {
    if (out.size() >= max_bytes) {
      truncated = true;
      break;
    }
    unsigned char uc = static_cast<unsigned char>(c);
    if (uc == '\r') continue;
    if (uc < 0x20 && uc != '\n' && uc != '\t') continue;
    out.push_back(c);
  }
  if (truncated) {
    /* Back off any incomplete trailing UTF-8 continuation bytes. */
    while (!out.empty() && (static_cast<unsigned char>(out.back()) & 0xC0) == 0x80) {
      out.pop_back();
    }
    if (!out.empty() && (static_cast<unsigned char>(out.back()) & 0x80) != 0) {
      /* Also drop a lone leading byte of a cut multi-byte sequence. */
      out.pop_back();
    }
    /* Prefer breaking cleanly at a newline (preserving code signatures / lines) or whitespace
     * within the last ~25% of the window (capped at 96 bytes) so we never slice mid-identifier. */
    const size_t min_keep = out.size() > 96 ? (out.size() - std::min<size_t>(out.size() / 4, 96))
                                            : (out.size() * 3) / 4;
    size_t nl = out.rfind('\n');
    if (nl != std::string::npos && nl >= min_keep) {
      out.resize(nl);
    } else {
      size_t sp = out.find_last_of(" \t");
      if (sp != std::string::npos && sp >= min_keep) {
        out.resize(sp);
      }
    }
    while (!out.empty() && (out.back() == ' ' || out.back() == '\t' || out.back() == '\n')) {
      out.pop_back();
    }
    out += "...";
  }
  return out;
}

bool load_jsonl_file(const std::filesystem::path& p, const KbConfig& cfg,
                     std::vector<KbDoc>& docs, size_t& total_bytes) {
  std::ifstream ifs(p, std::ios::binary);
  if (!ifs) return false;
  std::string line;
  Exec dummy_exec;
  size_t line_no = 0;
  while (std::getline(ifs, line)) {
    ++line_no;
    std::string_view sv = trim_sv(line);
    if (sv.empty()) continue;
    if (docs.size() >= cfg.max_docs || total_bytes >= cfg.max_total_bytes) break;
    JsonValue val;
    JsonError je = json_parse(sv, 16, dummy_exec, val);
    if (!je.ok || val.kind != JsonValue::Kind::Object) continue;
    KbDoc d;
    if (auto* v = find_obj_member(val, "id"); v && v->kind == JsonValue::Kind::String) d.id = v->text;
    if (auto* v = find_obj_member(val, "title"); v && v->kind == JsonValue::Kind::String) d.title = v->text;
    if (auto* v = find_obj_member(val, "domain"); v && v->kind == JsonValue::Kind::String) d.domain = lower_ascii(v->text);
    if (auto* v = find_obj_member(val, "pack"); v && v->kind == JsonValue::Kind::String) d.pack = lower_ascii(v->text);
    if (auto* v = find_obj_member(val, "bundle"); v && v->kind == JsonValue::Kind::String) d.bundle = lower_ascii(trim_sv(v->text));
    if (auto* v = find_obj_member(val, "region"); v && v->kind == JsonValue::Kind::String) d.region = lower_ascii(trim_sv(v->text));
    if (auto* v = find_obj_member(val, "version"); v && v->kind == JsonValue::Kind::String) d.version = lower_ascii(trim_sv(v->text));
    else if (auto* v2 = find_obj_member(val, "pack_version"); v2 && v2->kind == JsonValue::Kind::String) d.version = lower_ascii(trim_sv(v2->text));
    if (size_t at = d.pack.find('@'); at != std::string::npos) {
      if (d.version.empty() && at + 1 < d.pack.size()) {
        d.version = d.pack.substr(at + 1);
      }
      d.pack.resize(at);
    }
    if (auto* v = find_obj_member(val, "lang"); v && v->kind == JsonValue::Kind::String) d.lang = lower_ascii(v->text);
    if (auto* vt = find_obj_member(val, "tags"); vt && vt->kind == JsonValue::Kind::Array) {
      for (const auto& elem : vt->elements) {
        if (elem.kind == JsonValue::Kind::String && !elem.text.empty()) {
          d.tags.push_back(lower_ascii(elem.text));
        }
      }
    }
    if (d.lang.empty()) {
      std::string parent_dir = lower_ascii(p.parent_path().filename().string());
      if (parent_dir == "en" || parent_dir == "de" || parent_dir == "fr" || parent_dir == "es" ||
          parent_dir == "pt" || parent_dir == "it" || parent_dir == "nl") {
        d.lang = parent_dir;
      }
    }
    if (auto* v = find_obj_member(val, "body"); v && v->kind == JsonValue::Kind::String) d.body = v->text;
    else if (auto* vt = find_obj_member(val, "text"); vt && vt->kind == JsonValue::Kind::String) d.body = vt->text;
    if (auto* va = find_obj_member(val, "aliases"); va && va->kind == JsonValue::Kind::Array) {
      for (const auto& elem : va->elements) {
        if (elem.kind == JsonValue::Kind::String && !elem.text.empty()) {
          d.aliases.push_back(elem.text);
        }
      }
    }
    if (auto* vl = find_obj_member(val, "links"); vl && vl->kind == JsonValue::Kind::Array) {
      for (const auto& elem : vl->elements) {
        if (d.links.size() >= cfg.max_links_stored) break;
        if (elem.kind == JsonValue::Kind::String && !elem.text.empty()) {
          d.links.push_back(KbLink{elem.text, "see_also"});
        } else if (elem.kind == JsonValue::Kind::Object) {
          std::string tgt;
          std::string rel = "see_also";
          if (auto* t = find_obj_member(elem, "target"); t && t->kind == JsonValue::Kind::String) tgt = t->text;
          else if (auto* t2 = find_obj_member(elem, "id"); t2 && t2->kind == JsonValue::Kind::String) tgt = t2->text;
          else if (auto* t3 = find_obj_member(elem, "dst"); t3 && t3->kind == JsonValue::Kind::String) tgt = t3->text;
          if (auto* r = find_obj_member(elem, "rel"); r && r->kind == JsonValue::Kind::String && !r->text.empty()) {
            rel = lower_ascii(r->text);
          }
          if (!tgt.empty()) d.links.push_back(KbLink{std::move(tgt), std::move(rel)});
        }
      }
    }
    if (d.title.empty() && d.body.empty()) continue;
    if (d.id.empty()) d.id = p.stem().string() + "#" + std::to_string(line_no);
    if (d.title.empty()) d.title = d.id;
    if (d.domain.empty()) d.domain = lower_ascii(p.stem().string());
    if (d.pack.empty()) d.pack = lower_ascii(p.stem().string());
    if (d.region.empty()) d.region = "global";
    total_bytes += d.title.size() + d.body.size() + d.id.size();
    docs.push_back(std::move(d));
  }
  return true;
}

bool ends_with_ci(std::string_view s, std::string_view suffix) {
  if (s.size() < suffix.size()) return false;
  return lower_ascii(s.substr(s.size() - suffix.size())) == lower_ascii(suffix);
}

struct PendingOverlayLink {
  std::string src;
  std::string dst;
  std::string rel;
};

bool load_links_overlay_file(const std::filesystem::path& p, std::vector<PendingOverlayLink>& out) {
  std::ifstream ifs(p, std::ios::binary);
  if (!ifs) return false;
  std::string line;
  Exec dummy_exec;
  while (std::getline(ifs, line)) {
    std::string_view sv = trim_sv(line);
    if (sv.empty()) continue;
    JsonValue val;
    JsonError je = json_parse(sv, 8, dummy_exec, val);
    if (!je.ok || val.kind != JsonValue::Kind::Object) continue;
    std::string src, dst, rel = "see_also";
    if (auto* v = find_obj_member(val, "src"); v && v->kind == JsonValue::Kind::String) src = v->text;
    else if (auto* v2 = find_obj_member(val, "source"); v2 && v2->kind == JsonValue::Kind::String) src = v2->text;
    if (auto* v = find_obj_member(val, "dst"); v && v->kind == JsonValue::Kind::String) dst = v->text;
    else if (auto* v2 = find_obj_member(val, "target"); v2 && v2->kind == JsonValue::Kind::String) dst = v2->text;
    if (auto* v = find_obj_member(val, "rel"); v && v->kind == JsonValue::Kind::String && !v->text.empty()) {
      rel = lower_ascii(v->text);
    }
    if (!src.empty() && !dst.empty()) {
      out.push_back(PendingOverlayLink{std::move(src), std::move(dst), std::move(rel)});
    }
  }
  return true;
}

std::string sanitize_link_title(std::string_view title, size_t max_chars = 80) {
  std::string out;
  out.reserve(std::min(title.size(), max_chars));
  for (char c : title) {
    if (out.size() >= max_chars) {
      out += "...";
      break;
    }
    unsigned char uc = static_cast<unsigned char>(c);
    if (uc < 0x20 || uc == 0x7f) {
      out.push_back(' ');
    } else if (c == '"') {
      out.push_back('\'');
    } else {
      out.push_back(c);
    }
  }
  return out;
}

std::string normalize_link_rel(std::string_view rel) {
  if (rel.empty() || rel == "see_also") return "related";
  return std::string(rel);
}

// Frozen Gate G1 inline typed link preview:
//   LINKS: [requires: <id> "<Title>"] | [pitfall: <id> "<Title>"] | [compat: <id> "<Title>"]
// Falls back to `[related: <id> "<Title>"]` when edge type is untyped / see_also.
std::string format_doc_links(const KbSnapshot& snap, uint32_t doc_idx, size_t max_show,
                             size_t max_bytes = 640) {
  if (max_show == 0 || max_bytes < 32 || doc_idx >= snap.edges.size() || snap.edges[doc_idx].empty()) {
    return {};
  }
  std::string s = "\nLINKS:";
  size_t shown = 0;
  for (const auto& edge : snap.edges[doc_idx]) {
    if (shown >= max_show) break;
    const KbDoc& tgt = snap.docs[edge.target_idx];
    std::string item = (shown > 0 ? " | [" : " [");
    item += normalize_link_rel(edge.rel);
    item += ": ";
    item += tgt.id;
    item += " \"";
    item += sanitize_link_title(tgt.title);
    item += "\"]";
    if (s.size() + item.size() > max_bytes) break;
    s += item;
    ++shown;
  }
  return shown > 0 ? s : std::string{};
}

std::string doc_pack_spec(const KbDoc& d) {
  if (d.pack.empty()) return {};
  if (d.version.empty()) return d.pack;
  return d.pack + "@" + d.version;
}

std::string slugify_heading(std::string_view heading) {
  std::string folded = fold_diacritics_ascii(lower_utf8(trim_sv(heading)));
  std::string out;
  out.reserve(folded.size());
  bool prev_dash = false;
  for (char c : folded) {
    unsigned char uc = static_cast<unsigned char>(c);
    if (is_ascii_alpha(uc) || is_ascii_digit(uc)) {
      out.push_back(c);
      prev_dash = false;
    } else if (!out.empty() && !prev_dash) {
      out.push_back('-');
      prev_dash = true;
    }
  }
  while (!out.empty() && out.back() == '-') out.pop_back();
  return out;
}

struct SectionExtractResult {
  bool found = false;
  std::string matched_heading;
  std::string matched_slug;
  std::string content;
  std::vector<std::string> available_slugs;
};

SectionExtractResult extract_markdown_section(std::string_view body, std::string_view target_sec) {
  SectionExtractResult res;
  const std::string target_slug = slugify_heading(target_sec);
  const std::string target_lower = lower_utf8(trim_sv(target_sec));

  struct HeadingLine {
    size_t line_idx = 0;
    size_t level = 0;
    std::string title;
    std::string slug;
  };
  std::vector<std::string_view> lines;
  {
    size_t pos = 0;
    while (pos <= body.size()) {
      size_t nl = body.find('\n', pos);
      if (nl == std::string_view::npos) {
        lines.push_back(body.substr(pos));
        break;
      }
      std::string_view ln = body.substr(pos, nl - pos);
      if (!ln.empty() && ln.back() == '\r') ln.remove_suffix(1);
      lines.push_back(ln);
      pos = nl + 1;
    }
  }

  std::vector<HeadingLine> headings;
  for (size_t li = 0; li < lines.size(); ++li) {
    std::string_view ln = lines[li];
    if (ln.empty() || ln[0] != '#') continue;
    size_t h = 0;
    while (h < ln.size() && h < 6 && ln[h] == '#') ++h;
    if (h == 0 || h >= ln.size() || (ln[h] != ' ' && ln[h] != '\t')) continue;
    std::string_view title_sv = trim_sv(ln.substr(h));
    // Strip optional trailing closing hashes (`## Title ##`)
    while (!title_sv.empty() && title_sv.back() == '#') title_sv.remove_suffix(1);
    title_sv = trim_sv(title_sv);
    if (title_sv.empty()) continue;
    HeadingLine hl;
    hl.line_idx = li;
    hl.level = h;
    hl.title = std::string(title_sv);
    hl.slug = slugify_heading(title_sv);
    res.available_slugs.push_back(hl.slug);
    headings.push_back(std::move(hl));
  }

  if (headings.empty() || target_slug.empty()) return res;

  // Match priority: exact slug -> exact lower title -> unique slug prefix
  size_t match_hi = headings.size();
  for (size_t hi = 0; hi < headings.size(); ++hi) {
    if (headings[hi].slug == target_slug) {
      match_hi = hi;
      break;
    }
  }
  if (match_hi == headings.size()) {
    for (size_t hi = 0; hi < headings.size(); ++hi) {
      if (lower_utf8(headings[hi].title) == target_lower) {
        match_hi = hi;
        break;
      }
    }
  }
  if (match_hi == headings.size()) {
    size_t prefix_count = 0;
    size_t prefix_idx = headings.size();
    for (size_t hi = 0; hi < headings.size(); ++hi) {
      if (headings[hi].slug.rfind(target_slug, 0) == 0) {
        ++prefix_count;
        prefix_idx = hi;
      }
    }
    if (prefix_count == 1) match_hi = prefix_idx;
  }

  if (match_hi == headings.size()) return res;

  const size_t start_line = headings[match_hi].line_idx;
  const size_t start_level = headings[match_hi].level;
  size_t end_line = lines.size();
  for (size_t hi = match_hi + 1; hi < headings.size(); ++hi) {
    if (headings[hi].level <= start_level) {
      end_line = headings[hi].line_idx;
      break;
    }
  }
  while (end_line > start_line + 1 && trim_sv(lines[end_line - 1]).empty()) {
    --end_line;
  }

  std::string content;
  for (size_t li = start_line; li < end_line; ++li) {
    if (li > start_line) content.push_back('\n');
    content.append(lines[li]);
  }
  res.found = true;
  res.matched_heading = headings[match_hi].title;
  res.matched_slug = headings[match_hi].slug;
  res.content = std::move(content);
  return res;
}

bool is_valid_skill_domain(std::string_view raw, std::string& normalized_out) {
  std::string_view sv = trim_sv(raw);
  if (sv.empty() || sv.size() > 64) return false;
  std::string out;
  out.reserve(sv.size());
  for (char c : sv) {
    unsigned char uc = static_cast<unsigned char>(c);
    if (is_ascii_alpha(uc)) {
      out.push_back(static_cast<char>(ascii_lower(uc)));
    } else if (is_ascii_digit(uc) || c == '-' || c == '_') {
      out.push_back(c);
    } else {
      // Strictly reject '.', '/', '\\', ':', whitespace, control bytes (zero path traversal).
      return false;
    }
  }
  normalized_out = std::move(out);
  return true;
}

std::filesystem::path resolve_skillpacks_dir(const KbConfig& cfg) {
  namespace fs = std::filesystem;
  std::error_code ec;
  if (!cfg.skillpacks_dir.empty()) {
    fs::path p(cfg.skillpacks_dir);
    if (!fs::is_symlink(p, ec) && !ec && fs::is_directory(p, ec) && !ec) {
      return p;
    }
    return {};
  }
  if (!cfg.root_path.empty()) {
    fs::path root(cfg.root_path);
    fs::path sibling = root.parent_path() / "skillpacks";
    if (!fs::is_symlink(sibling, ec) && !ec && fs::is_directory(sibling, ec) && !ec) {
      return sibling;
    }
    ec.clear();
    fs::path child = root / "skillpacks";
    if (!fs::is_symlink(child, ec) && !ec && fs::is_directory(child, ec) && !ec) {
      return child;
    }
  }
  return {};
}

CoResult make_kb_result(std::string payload,
                        CosStatus status,
                        CosCode code,
                        CosSeverity severity = COS_SEVERITY_INFO,
                        int32_t hits = -1,
                        std::string pack = {}) {
  CoResult r = CoResult::ok(std::move(payload));
  r.has_cos_meta = true;
  r.cos_status = static_cast<uint32_t>(status);
  r.cos_code = static_cast<uint32_t>(code);
  r.cos_severity = static_cast<uint32_t>(severity);
  r.cos_hits = hits;
  r.cos_pack = std::move(pack);
  return r;
}

std::string format_disambiguate(const KbSnapshot& snap, const std::vector<uint32_t>& matches,
                                std::string_view query, size_t max_bytes) {
  std::string out = "DISAMBIGUATE '" + std::string(query) + "' (follow with <kb>get ID</kb>):";
  size_t limit = std::min<size_t>(matches.size(), 8);
  for (size_t i = 0; i < limit; ++i) {
    const KbDoc& d = snap.docs[matches[i]];
    std::string line = "\n- [" + d.title + "] (" + d.domain + " | " + d.id + ")";
    if (out.size() + line.size() > max_bytes) break;
    out += line;
  }
  return out;
}

bool load_markdown_or_text_file(const std::filesystem::path& p, const KbConfig& cfg,
                                std::vector<KbDoc>& docs, size_t& total_bytes) {
  std::ifstream ifs(p, std::ios::binary);
  if (!ifs) return false;
  std::string domain = lower_ascii(p.stem().string());
  std::string cur_title = p.stem().string();
  std::string cur_body;
  size_t sec_idx = 0;

  auto flush = [&]() {
    std::string_view b = trim_sv(cur_body);
    if (b.empty() || docs.size() >= cfg.max_docs || total_bytes >= cfg.max_total_bytes) {
      cur_body.clear();
      return;
    }
    ++sec_idx;
    KbDoc d;
    d.id = domain + "#" + std::to_string(sec_idx);
    d.title = cur_title;
    d.domain = domain;
    d.pack = domain;
    d.body = std::string(b);
    total_bytes += d.title.size() + d.body.size() + d.id.size();
    docs.push_back(std::move(d));
    cur_body.clear();
  };

  std::string line;
  while (std::getline(ifs, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (!line.empty() && line[0] == '#') {
      size_t h = 0;
      while (h < line.size() && line[h] == '#') ++h;
      if (h < line.size() && line[h] == ' ') {
        flush();
        cur_title = std::string(trim_sv(std::string_view(line).substr(h + 1)));
        continue;
      }
    }
    if (!cur_body.empty()) cur_body.push_back('\n');
    cur_body.append(line);
    // Split oversized plain-text sections cleanly
    if (cur_body.size() >= 2048) flush();
  }
  flush();
  return true;
}

bool is_stack_sep(char c) noexcept {
  return c == ':' || c == '#' || c == '/' || c == '-' || c == '_' || c == '.';
}

bool matches_version_prefix(std::string_view doc_ver, std::string_view req_ver) {
  if (req_ver.empty()) return true;
  if (doc_ver.empty()) return false;
  std::string lv = lower_ascii(doc_ver);
  if (lv.rfind(req_ver, 0) != 0) return false;
  if (lv.size() == req_ver.size()) return true;
  char next = lv[req_ver.size()];
  return next == '.' || next == '-' || next == '+' || next == '_';
}

bool matches_pack_prefix(const KbDoc& d, std::string_view pfx) {
  if (pfx.empty()) return true;
  std::string_view pack_id = pfx;
  std::string_view pack_ver;
  if (size_t at = pfx.find('@'); at != std::string_view::npos) {
    pack_id = pfx.substr(0, at);
    pack_ver = pfx.substr(at + 1);
  }
  bool id_ok = pack_id.empty();
  if (!id_ok) {
    if (!d.pack.empty() && lower_ascii(d.pack).rfind(pack_id, 0) == 0) id_ok = true;
    else if (!d.bundle.empty() && lower_ascii(d.bundle) == pack_id) id_ok = true;
    else if (!d.id.empty() && lower_ascii(d.id).rfind(pack_id, 0) == 0) id_ok = true;
    else if (!d.domain.empty() && lower_ascii(d.domain).rfind(pack_id, 0) == 0) id_ok = true;
    else {
      for (const auto& tag : d.tags) {
        if (!tag.empty() && lower_ascii(tag).rfind(pack_id, 0) == 0) { id_ok = true; break; }
      }
    }
  }
  if (!id_ok) return false;
  if (!pack_ver.empty()) {
    return matches_version_prefix(d.version, pack_ver);
  }
  return true;
}

bool field_matches_stack_token(std::string_view field_lower, std::string_view tok) {
  if (field_lower.empty() || tok.empty()) return false;
  if (field_lower == tok) return true;
  size_t pos = 0;
  while (pos < field_lower.size()) {
    while (pos < field_lower.size() && is_stack_sep(field_lower[pos])) ++pos;
    size_t start = pos;
    while (pos < field_lower.size() && !is_stack_sep(field_lower[pos])) ++pos;
    if (pos > start && field_lower.substr(start, pos - start) == tok) return true;
  }
  return false;
}

std::vector<std::string> parse_tenant_stack_tokens(std::string_view tenant) {
  std::vector<std::string> out;
  tenant = trim_sv(tenant);
  if (tenant.empty()) return out;
  // Strip optional API-key tenant prefix (`k_<16hex>:<project_stack>`).
  if (tenant.size() >= 2 && tenant[0] == 'k' && tenant[1] == '_') {
    size_t colon = tenant.find(':');
    if (colon == std::string_view::npos) return out;
    tenant = trim_sv(tenant.substr(colon + 1));
  }
  if (tenant.empty()) return out;
  if (lower_ascii(tenant) == "default") return out;

  size_t pos = 0;
  while (pos <= tenant.size()) {
    size_t comma = tenant.find(',', pos);
    std::string_view part = (comma == std::string_view::npos)
                                ? tenant.substr(pos)
                                : tenant.substr(pos, comma - pos);
    std::string tok = lower_ascii(trim_sv(part));
    if (!tok.empty() && tok != "default" &&
        std::find(out.begin(), out.end(), tok) == out.end()) {
      out.push_back(std::move(tok));
    }
    if (comma == std::string_view::npos) break;
    pos = comma + 1;
  }
  return out;
}

bool doc_matches_any_stack(const KbDoc& d, const std::vector<std::string>& stack_tokens) {
  if (stack_tokens.empty()) return false;
  const std::string lpack = lower_ascii(d.pack);
  const std::string lid = lower_ascii(d.id);
  const std::string ldom = lower_ascii(d.domain);
  for (const auto& tok : stack_tokens) {
    if (field_matches_stack_token(lpack, tok) ||
        field_matches_stack_token(lid, tok) ||
        field_matches_stack_token(ldom, tok)) {
      return true;
    }
    for (const auto& tag : d.tags) {
      if (field_matches_stack_token(lower_ascii(tag), tok)) return true;
    }
  }
  return false;
}

bool doc_matches_any_mounted_pack(
    const KbDoc& d,
    const std::vector<std::string>& packs,
    const std::unordered_map<std::string, KbSkillpackInfo>* skillpacks = nullptr) {
  if (packs.empty()) return true;
  for (const auto& sp : packs) {
    if (sp.empty()) continue;
    const std::string lsp = lower_ascii(sp);
    if (matches_pack_prefix(d, lsp)) return true;
    /* OMNI-ONLY (G4.3 / G42-BUG-4): Expand skillpacks/<id>/manifest.json:kb_doc_prefixes
     * so bare mounted pack IDs (`rust`, `ts-react`, `code-review`, etc.) match all of their
     * configured KB document prefixes automatically. */
    if (skillpacks && !skillpacks->empty()) {
      std::string base_id = lsp;
      if (size_t at = base_id.find('@'); at != std::string::npos) {
        base_id.resize(at);
      }
      auto it = skillpacks->find(base_id);
      if (it != skillpacks->end()) {
        for (const auto& pfx : it->second.kb_doc_prefixes) {
          if (!pfx.empty() && matches_pack_prefix(d, pfx)) return true;
        }
      }
    }
  }
  return doc_matches_any_stack(d, packs);
}

bool matches_pack_filter_expanded(
    const KbDoc& d,
    std::string_view filter_pack,
    const std::unordered_map<std::string, KbSkillpackInfo>* skillpacks) {
  if (filter_pack.empty()) return true;
  if (matches_pack_prefix(d, filter_pack)) return true;
  if (skillpacks && !skillpacks->empty()) {
    std::string base_id = lower_ascii(filter_pack);
    std::string_view req_ver;
    if (size_t at = base_id.find('@'); at != std::string::npos) {
      req_ver = std::string_view(base_id).substr(at + 1);
      base_id.resize(at);
    }
    auto it = skillpacks->find(base_id);
    if (it != skillpacks->end()) {
      if (!req_ver.empty() && !it->second.semver.empty() &&
          !matches_version_prefix(it->second.semver, req_ver)) {
        return false;
      }
      for (const auto& pfx : it->second.kb_doc_prefixes) {
        if (!pfx.empty() && matches_pack_prefix(d, pfx)) return true;
      }
    }
  }
  return false;
}

std::unordered_map<std::string, KbSkillpackInfo> load_skillpack_manifests_from_path(
    const std::filesystem::path& sp_root) {
  namespace fs = std::filesystem;
  std::unordered_map<std::string, KbSkillpackInfo> out;
  if (sp_root.empty()) return out;
  std::error_code ec;
  if (fs::is_symlink(sp_root, ec) || ec || !fs::is_directory(sp_root, ec) || ec) return out;
  const fs::path canon_root = fs::canonical(sp_root, ec);
  if (ec) return out;
  const std::string root_str = canon_root.string();

  std::vector<fs::path> dirs;
  for (auto it = fs::directory_iterator(canon_root, fs::directory_options::skip_permission_denied, ec);
       !ec && it != fs::directory_iterator(); it.increment(ec)) {
    if (it->is_symlink(ec) || ec) continue;
    if (!it->is_directory(ec) || ec) continue;
    dirs.push_back(it->path());
  }
  std::sort(dirs.begin(), dirs.end());

  Exec dummy_exec;
  for (const auto& dir : dirs) {
    std::string dir_id;
    if (!is_valid_skill_domain(dir.filename().string(), dir_id)) continue;
    const fs::path mf_path = dir / "manifest.json";
    if (fs::is_symlink(mf_path, ec) || ec || !fs::is_regular_file(mf_path, ec) || ec) continue;
    const fs::path canon_mf = fs::canonical(mf_path, ec);
    if (ec) continue;
    const std::string mf_str = canon_mf.string();
    if (mf_str.size() <= root_str.size() ||
        mf_str.compare(0, root_str.size(), root_str) != 0 ||
        mf_str[root_str.size()] != fs::path::preferred_separator) {
      continue;
    }
    const auto fsz = fs::file_size(canon_mf, ec);
    if (ec || fsz == 0 || fsz > 65536u) continue;
    std::ifstream ifs(canon_mf, std::ios::binary);
    if (!ifs) continue;
    std::string raw((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    JsonValue val;
    JsonError je = json_parse(raw, 16, dummy_exec, val);
    if (!je.ok || val.kind != JsonValue::Kind::Object) continue;

    KbSkillpackInfo info;
    info.id = dir_id;
    if (auto* vid = find_obj_member(val, "id"); vid && vid->kind == JsonValue::Kind::String) {
      std::string parsed_id;
      if (is_valid_skill_domain(vid->text, parsed_id)) info.id = std::move(parsed_id);
    }
    if (auto* vver = find_obj_member(val, "semver"); vver && vver->kind == JsonValue::Kind::String) {
      info.semver = std::string(trim_sv(vver->text));
    }
    if (info.semver.empty()) info.semver = "1.0.0";
    if (auto* vh = find_obj_member(val, "content_hash"); vh && vh->kind == JsonValue::Kind::String) {
      info.content_hash = lower_ascii(trim_sv(vh->text));
    }
    if (auto* vb = find_obj_member(val, "bundle"); vb && vb->kind == JsonValue::Kind::String) {
      info.bundle = lower_ascii(trim_sv(vb->text));
    }
    if (auto* vp = find_obj_member(val, "kb_doc_prefixes"); vp && vp->kind == JsonValue::Kind::Array) {
      for (const auto& elem : vp->elements) {
        if (info.kb_doc_prefixes.size() >= 64u) break;
        if (elem.kind == JsonValue::Kind::String) {
          std::string pfx = lower_ascii(trim_sv(elem.text));
          if (!pfx.empty() &&
              std::find(info.kb_doc_prefixes.begin(), info.kb_doc_prefixes.end(), pfx) ==
                  info.kb_doc_prefixes.end()) {
            info.kb_doc_prefixes.push_back(std::move(pfx));
          }
        }
      }
    }
    if (info.id != dir_id) {
      out[dir_id] = info;
    }
    out[info.id] = std::move(info);
  }

  // Optional bundle_manifest.json enriches skillpacks with their parent bundle ID if not stamped in manifest.json.
  {
    const fs::path bm_path = canon_root / "bundle_manifest.json";
    if (!fs::is_symlink(bm_path, ec) && !ec && fs::is_regular_file(bm_path, ec) && !ec) {
      const auto fsz = fs::file_size(bm_path, ec);
      if (!ec && fsz > 0 && fsz <= 1024u * 1024u) {
        std::ifstream ifs(bm_path, std::ios::binary);
        if (ifs) {
          std::string raw((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
          JsonValue val;
          if (json_parse(raw, 16, dummy_exec, val).ok && val.kind == JsonValue::Kind::Object) {
            if (auto* bundles = find_obj_member(val, "bundles"); bundles && bundles->kind == JsonValue::Kind::Array) {
              for (const auto& bobj : bundles->elements) {
                if (bobj.kind != JsonValue::Kind::Object) continue;
                auto* bid = find_obj_member(bobj, "id");
                auto* sps = find_obj_member(bobj, "skillpacks");
                if (!bid || bid->kind != JsonValue::Kind::String || !sps || sps->kind != JsonValue::Kind::Array) continue;
                const std::string bname = lower_ascii(trim_sv(bid->text));
                if (bname.empty()) continue;
                for (const auto& sp_el : sps->elements) {
                  if (sp_el.kind != JsonValue::Kind::String) continue;
                  const std::string sp_id = lower_ascii(trim_sv(sp_el.text));
                  auto it = out.find(sp_id);
                  if (it != out.end() && it->second.bundle.empty()) {
                    it->second.bundle = bname;
                  }
                }
              }
            }
          }
        }
      }
    }
  }
  return out;
}

std::unordered_set<std::string> collect_known_bundles(
    const std::vector<KbDoc>& docs,
    const std::unordered_map<std::string, KbSkillpackInfo>& skillpacks) {
  std::unordered_set<std::string> bundles = {
      "code", "cloud_infra", "db_security", "science_med", "world_ref",
  };
  for (const auto& d : docs) {
    if (!d.bundle.empty()) bundles.insert(lower_ascii(d.bundle));
  }
  for (const auto& kv : skillpacks) {
    if (!kv.second.bundle.empty()) bundles.insert(lower_ascii(kv.second.bundle));
  }
  return bundles;
}

bool doc_matches_load_selector(
    const KbDoc& d,
    std::string_view raw_sel,
    const std::unordered_map<std::string, KbSkillpackInfo>& skillpacks,
    const std::unordered_set<std::string>& known_bundles) {
  const std::string sel = lower_ascii(trim_sv(raw_sel));
  if (sel.empty()) return false;
  if (sel.rfind("region:", 0) == 0 && sel.size() > 7) {
    const std::string target_reg = sel.substr(7);
    const std::string doc_reg = d.region.empty() ? std::string("global") : lower_ascii(d.region);
    return doc_reg == target_reg;
  }
  if (sel.rfind("lang:", 0) == 0 && sel.size() > 5) {
    return !d.lang.empty() && lower_ascii(d.lang) == sel.substr(5);
  }
  if (sel.rfind("bundle:", 0) == 0 && sel.size() > 7) {
    return !d.bundle.empty() && lower_ascii(d.bundle) == sel.substr(7);
  }

  const std::string lbundle = lower_ascii(d.bundle);
  const std::string lpack = lower_ascii(d.pack);
  const std::string ldom = lower_ascii(d.domain);

  // Known bundle names match ONLY by bundle (or exact pack name), preventing accidental
  // word collisions (e.g. `code` matching `hist:code_of_hammurabi` in `world_ref`).
  if (known_bundles.count(sel)) {
    return lbundle == sel || lpack == sel;
  }

  // Exact skillpack ID match expands via manifest kb_doc_prefixes.
  if (auto it = skillpacks.find(sel); it != skillpacks.end()) {
    if (lpack == sel || ldom == sel) return true;
    for (const auto& pfx : it->second.kb_doc_prefixes) {
      if (!pfx.empty() && matches_pack_prefix(d, pfx)) return true;
    }
    return false;
  }

  // Exact pack/domain match (covers raw source packs & custom drop-in .jsonl files).
  if (lpack == sel || ldom == sel) return true;

  // Token-boundary match on pack, domain, and tags (e.g. `medicine` -> `s2b_medicine_pathology_pharmacology_imaging`).
  if (field_matches_stack_token(lpack, sel) || field_matches_stack_token(ldom, sel)) return true;
  for (const auto& tag : d.tags) {
    if (field_matches_stack_token(lower_ascii(tag), sel)) return true;
  }

  // OpenStax subject segment (`openstax:<lang>:<subject>:*`) for clean subject filtering (e.g. `law`, `physics`).
  if (d.id.size() > 9 && lower_ascii(std::string_view(d.id).substr(0, 9)) == "openstax:") {
    const size_t c1 = d.id.find(':', 9);
    if (c1 != std::string::npos) {
      const size_t c2 = d.id.find(':', c1 + 1);
      if (c2 != std::string::npos && c2 > c1 + 1) {
        const std::string subj = lower_ascii(std::string_view(d.id).substr(c1 + 1, c2 - (c1 + 1)));
        if (subj == sel) return true;
      }
    }
  }

  // Subject shorthand matching any skillpack ID token (e.g. `medicine` -> `medicine-pathology-pharmacology-imaging-primary`).
  for (const auto& kv : skillpacks) {
    if (field_matches_stack_token(kv.first, sel)) {
      for (const auto& pfx : kv.second.kb_doc_prefixes) {
        if (!pfx.empty() && matches_pack_prefix(d, pfx)) return true;
      }
    }
  }
  return false;
}

bool doc_allowed_by_config(
    const KbDoc& d,
    const KbConfig& cfg,
    const std::unordered_map<std::string, KbSkillpackInfo>& skillpacks,
    const std::unordered_set<std::string>& known_bundles) {
  if (!cfg.enable_packs.empty()) {
    bool allowed = false;
    for (const auto& sel : cfg.enable_packs) {
      if (doc_matches_load_selector(d, sel, skillpacks, known_bundles)) {
        allowed = true;
        break;
      }
    }
    if (!allowed) return false;
  }
  for (const auto& sel : cfg.disable_packs) {
    if (doc_matches_load_selector(d, sel, skillpacks, known_bundles)) {
      return false;
    }
  }
  return true;
}

bool skillpack_matches_load_selector(
    const std::string& sp_id_lower,
    const KbSkillpackInfo* info,
    std::string_view raw_sel,
    const std::unordered_set<std::string>& known_bundles) {
  const std::string sel = lower_ascii(trim_sv(raw_sel));
  if (sel.empty()) return false;
  if (sel.rfind("region:", 0) == 0 || sel.rfind("lang:", 0) == 0) return false;
  if (sel.rfind("bundle:", 0) == 0 && sel.size() > 7) {
    return info && !info->bundle.empty() && lower_ascii(info->bundle) == sel.substr(7);
  }
  if (known_bundles.count(sel)) {
    return (info && !info->bundle.empty() && lower_ascii(info->bundle) == sel) || sp_id_lower == sel;
  }
  if (sp_id_lower == sel) return true;
  return field_matches_stack_token(sp_id_lower, sel);
}

bool skillpack_allowed_by_config(
    const std::string& sp_id,
    const KbSkillpackInfo* info,
    const KbConfig& cfg,
    const std::unordered_set<std::string>& known_bundles) {
  const std::string sp_low = lower_ascii(trim_sv(sp_id));
  if (sp_low.empty()) return false;
  if (!cfg.enable_packs.empty()) {
    bool has_pack_allow = false;
    bool matched = false;
    for (const auto& raw_sel : cfg.enable_packs) {
      const std::string sel = lower_ascii(trim_sv(raw_sel));
      if (sel.empty() || sel.rfind("region:", 0) == 0 || sel.rfind("lang:", 0) == 0) continue;
      has_pack_allow = true;
      if (skillpack_matches_load_selector(sp_low, info, sel, known_bundles)) {
        matched = true;
        break;
      }
    }
    if (has_pack_allow && !matched) return false;
  }
  for (const auto& sel : cfg.disable_packs) {
    if (skillpack_matches_load_selector(sp_low, info, sel, known_bundles)) {
      return false;
    }
  }
  return true;
}

std::string build_kb_toc_line(const KbSnapshot* snap,
                              const std::string& pack_id,
                              const KbSkillpackInfo* info,
                              size_t max_slugs = 10,
                              size_t max_bytes = 260) {
  if (!snap || snap->docs.empty() || max_slugs == 0 || max_bytes < 24) return {};

  std::vector<std::string> prefixes;
  if (info && !info->kb_doc_prefixes.empty()) {
    prefixes = info->kb_doc_prefixes;
  } else {
    prefixes.push_back(pack_id);
  }

  // Group matching doc IDs per prefix (in manifest order), sorted lexicographically per bucket,
  // then round-robin pick so multi-prefix packs (e.g. cpp23, ts-react, code-review) expose a
  // balanced cross-section of top card slugs rather than only the alphabetically first prefix.
  std::vector<std::vector<std::string>> buckets(prefixes.size());
  for (const auto& d : snap->docs) {
    if (d.id.empty()) continue;
    for (size_t pi = 0; pi < prefixes.size(); ++pi) {
      if (matches_pack_prefix(d, prefixes[pi])) {
        buckets[pi].push_back(d.id);
        break;
      }
    }
  }
  for (auto& b : buckets) {
    std::sort(b.begin(), b.end());
    b.erase(std::unique(b.begin(), b.end()), b.end());
  }

  std::vector<std::string> chosen;
  chosen.reserve(max_slugs);
  std::unordered_set<std::string> seen;
  size_t round = 0;
  while (chosen.size() < max_slugs) {
    bool any = false;
    for (size_t pi = 0; pi < buckets.size() && chosen.size() < max_slugs; ++pi) {
      if (round < buckets[pi].size()) {
        any = true;
        if (seen.insert(buckets[pi][round]).second) {
          chosen.push_back(buckets[pi][round]);
        }
      }
    }
    if (!any) break;
    ++round;
  }
  if (chosen.empty()) return {};

  std::string line = "[KB TOC: ";
  size_t shown = 0;
  for (const auto& slug : chosen) {
    const size_t extra = (shown > 0 ? 2u : 0u) + slug.size() + 1u; // ", " + slug + "]"
    if (line.size() + extra > max_bytes) break;
    if (shown > 0) line += ", ";
    line += slug;
    ++shown;
  }
  if (shown == 0) return {};
  line.push_back(']');
  return line;
}

} // namespace

std::string format_mounted_primer_from_dir(const std::string& skillpacks_dir,
                                           const KbSnapshot* snap,
                                           const std::vector<std::string>& packs,
                                           size_t max_bytes_per_pack,
                                           size_t max_total_bytes) {
  if (packs.empty() || max_bytes_per_pack < 96 || max_total_bytes < 96) return {};
  namespace fs = std::filesystem;
  std::error_code ec;
  fs::path sp_root(skillpacks_dir);
  if (skillpacks_dir.empty() || fs::is_symlink(sp_root, ec) || ec ||
      !fs::is_directory(sp_root, ec) || ec) {
    return {};
  }
  const fs::path canon_root = fs::canonical(sp_root, ec);
  if (ec) return {};
  const std::string root_str = canon_root.string();

  // Canonicalize, validate (zero path traversal), deduplicate, and sort pack IDs
  // so KV prefix caching is 100% deterministic and invariant to header order.
  std::vector<std::string> clean_ids;
  clean_ids.reserve(packs.size());
  for (const auto& raw_sp : packs) {
    std::string_view sv = trim_sv(raw_sp);
    if (size_t at = sv.find('@'); at != std::string_view::npos) {
      sv = sv.substr(0, at);
    }
    std::string norm;
    if (!is_valid_skill_domain(sv, norm)) continue;
    clean_ids.push_back(std::move(norm));
  }
  std::sort(clean_ids.begin(), clean_ids.end());
  clean_ids.erase(std::unique(clean_ids.begin(), clean_ids.end()), clean_ids.end());
  if (clean_ids.empty()) return {};

  // Use snapshot manifests if available; otherwise load directly from skillpacks_dir.
  std::unordered_map<std::string, KbSkillpackInfo> fallback_manifests;
  const auto* manifests = (snap && !snap->skillpacks.empty()) ? &snap->skillpacks : nullptr;
  if (!manifests) {
    fallback_manifests = load_skillpack_manifests_from_path(canon_root);
    manifests = &fallback_manifests;
  }

  std::string out;
  for (const auto& id : clean_ids) {
    const fs::path dom_dir = canon_root / id;
    const fs::path primer_path = dom_dir / "primer.md";
    if (fs::is_symlink(dom_dir, ec) || ec ||
        fs::is_symlink(primer_path, ec) || ec ||
        !fs::is_regular_file(primer_path, ec) || ec) {
      ec.clear();
      continue;
    }
    const fs::path canon_primer = fs::canonical(primer_path, ec);
    if (ec) {
      ec.clear();
      continue;
    }
    const std::string primer_str = canon_primer.string();
    if (primer_str.size() <= root_str.size() ||
        primer_str.compare(0, root_str.size(), root_str) != 0 ||
        primer_str[root_str.size()] != fs::path::preferred_separator) {
      continue;
    }
    const auto fsz = fs::file_size(canon_primer, ec);
    if (ec || fsz == 0 || fsz > 1024u * 1024u) {
      ec.clear();
      continue;
    }
    std::ifstream ifs(canon_primer, std::ios::binary);
    if (!ifs) continue;
    std::string raw((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    if (trim_sv(raw).empty()) continue;

    const KbSkillpackInfo* info = nullptr;
    if (manifests) {
      auto mit = manifests->find(id);
      if (mit != manifests->end()) info = &mit->second;
    }
    const std::string semver = (info && !info->semver.empty()) ? info->semver : "1.0.0";
    std::string hdr = "[MOUNTED SKILLPACK: " + id + "@" + semver + "]\n";
    std::string toc = build_kb_toc_line(snap, id, info, 10, 260);
    std::string footer = toc.empty() ? std::string{} : ("\n" + toc);

    const size_t sep_len = out.empty() ? 0u : 2u; // "\n\n" between packs
    if (out.size() + sep_len >= max_total_bytes) break;
    const size_t rem_total = max_total_bytes - out.size() - sep_len;
    const size_t pack_budget = std::min(max_bytes_per_pack, rem_total);
    if (pack_budget <= hdr.size() + footer.size() + 32u) break;

    const size_t body_cap = pack_budget - hdr.size() - footer.size();
    std::string body = sanitize_excerpt(trim_sv(raw), body_cap);
    std::string block = hdr + body + footer;
    if (block.size() > pack_budget) block.resize(pack_budget);

    if (!out.empty()) out += "\n\n";
    out += block;
  }
  return out;
}

KbCoprocessor::KbCoprocessor(KbConfig cfg) : cfg_(std::move(cfg)) {}

std::shared_ptr<const KbSnapshot> KbCoprocessor::load_snapshot() const {
  std::lock_guard<std::mutex> lk(snap_mu_);
  return snap_;
}

void KbCoprocessor::publish_snapshot(std::shared_ptr<const KbSnapshot> snap) {
  {
    std::lock_guard<std::mutex> lk(snap_mu_);
    snap_ = std::move(snap);
  }
  {
    std::lock_guard<std::mutex> lk(primer_cache_mu_);
    primer_cache_.clear();
  }
}

size_t KbCoprocessor::doc_count() const {
  auto s = load_snapshot();
  return s ? s->docs.size() : 0;
}

std::string KbCoprocessor::format_mounted_primer(const std::vector<std::string>& packs,
                                                 size_t max_bytes_per_pack,
                                                 size_t max_total_bytes) const {
  if (packs.empty()) return {};
  const std::filesystem::path sp_root = resolve_skillpacks_dir(cfg_);
  if (sp_root.empty()) return {};
  auto snap = load_snapshot();

  // Build deterministic cache key from (snapshot_gen, budget, sorted clean pack IDs + content_hash).
  const bool has_pack_filters = !cfg_.enable_packs.empty() || !cfg_.disable_packs.empty();
  std::unordered_map<std::string, KbSkillpackInfo> filter_manifests;
  std::unordered_set<std::string> known_bundles;
  if (has_pack_filters) {
    filter_manifests = load_skillpack_manifests_from_path(sp_root);
    static const std::vector<KbDoc> kEmptyDocs;
    known_bundles = collect_known_bundles(snap ? snap->docs : kEmptyDocs, filter_manifests);
  }
  std::vector<std::string> clean_ids;
  clean_ids.reserve(packs.size());
  for (const auto& raw_sp : packs) {
    std::string_view sv = trim_sv(raw_sp);
    if (size_t at = sv.find('@'); at != std::string_view::npos) sv = sv.substr(0, at);
    std::string norm;
    if (!is_valid_skill_domain(sv, norm)) continue;
    if (has_pack_filters) {
      const KbSkillpackInfo* info = nullptr;
      auto mit = filter_manifests.find(norm);
      if (mit != filter_manifests.end()) info = &mit->second;
      if (!skillpack_allowed_by_config(norm, info, cfg_, known_bundles)) continue;
    }
    clean_ids.push_back(std::move(norm));
  }
  if (clean_ids.empty()) return {};
  std::sort(clean_ids.begin(), clean_ids.end());
  clean_ids.erase(std::unique(clean_ids.begin(), clean_ids.end()), clean_ids.end());

  std::string key = std::to_string(snap ? snap->gen : 0u) + "|" +
                    std::to_string(max_bytes_per_pack) + "|" +
                    std::to_string(max_total_bytes) + "|";
  for (const auto& id : clean_ids) {
    key += id;
    if (snap) {
      auto it = snap->skillpacks.find(id);
      if (it != snap->skillpacks.end() && !it->second.content_hash.empty()) {
        key += "#";
        key += it->second.content_hash.substr(0, std::min<size_t>(16u, it->second.content_hash.size()));
      }
    }
    key.push_back(',');
  }
  {
    std::lock_guard<std::mutex> lk(primer_cache_mu_);
    auto it = primer_cache_.find(key);
    if (it != primer_cache_.end()) return it->second;
  }

  std::string rendered = format_mounted_primer_from_dir(
      sp_root.string(), snap.get(), clean_ids, max_bytes_per_pack, max_total_bytes);
  {
    std::lock_guard<std::mutex> lk(primer_cache_mu_);
    if (primer_cache_.size() >= 128u) primer_cache_.clear();
    primer_cache_.emplace(std::move(key), rendered);
  }
  return rendered;
}

std::shared_ptr<KbSnapshot> KbCoprocessor::build_snapshot(
    std::vector<KbDoc> docs, uint64_t gen,
    size_t max_links_stored,
    std::unordered_map<std::string, KbSkillpackInfo> skillpacks) {
  auto snap = std::make_shared<KbSnapshot>();
  snap->gen = gen;
  snap->docs = std::move(docs);
  snap->skillpacks = std::move(skillpacks);

  auto add_title_key = [&](const std::string& key, uint32_t di) {
    if (key.empty()) return;
    auto insert_one = [&](const std::string& k) {
      if (k.empty()) return;
      auto& vec = snap->title_exact[k];
      if (std::find(vec.begin(), vec.end(), di) == vec.end()) vec.push_back(di);
    };
    insert_one(key);
    std::string folded = fold_diacritics_ascii(key);
    if (folded != key) insert_one(folded);
  };

  uint64_t total_len = 0;
  for (uint32_t di = 0; di < static_cast<uint32_t>(snap->docs.size()); ++di) {
    KbDoc& d = snap->docs[di];
    snap->id_exact[d.id] = di;
    add_title_key(lower_utf8(trim_sv(d.title)), di);
    for (const auto& al : d.aliases) {
      add_title_key(lower_utf8(trim_sv(al)), di);
    }

    std::unordered_map<std::string, uint32_t> tf;
    // Title & alias terms receive 3x/2x term-frequency boost for sharp header matching
    for (const auto& t : tokenize_terms(d.title, false)) tf[t] += 3;
    for (const auto& al : d.aliases) {
      for (const auto& t : tokenize_terms(al, false)) tf[t] += 2;
    }
    auto body_toks = tokenize_terms(d.body, true);
    for (const auto& t : body_toks) tf[t] += 1;
    d.token_count = static_cast<uint32_t>(body_toks.size() + 1);
    total_len += d.token_count;

    for (const auto& kv : tf) {
      snap->postings[kv.first].push_back(KbPosting{di, kv.second});
    }
  }
  snap->avg_doc_len = snap->docs.empty()
                          ? 1.0
                          : static_cast<double>(total_len) / static_cast<double>(snap->docs.size());

  // Resolve hyperlinks against mounted snapshot (prune unmounted/dangling targets, dedup, cap)
  auto resolve_target = [&](const std::string& ref, uint32_t* out_idx) -> bool {
    if (auto it = snap->id_exact.find(ref); it != snap->id_exact.end()) {
      *out_idx = it->second;
      return true;
    }
    auto tit = snap->title_exact.find(lower_utf8(trim_sv(ref)));
    if (tit != snap->title_exact.end() && tit->second.size() == 1) {
      *out_idx = tit->second[0];
      return true;
    }
    return false;
  };

  snap->edges.resize(snap->docs.size());
  snap->backlinks.resize(snap->docs.size());
  for (uint32_t di = 0; di < static_cast<uint32_t>(snap->docs.size()); ++di) {
    std::unordered_set<uint32_t> seen;
    seen.insert(di); // no self-loops
    for (const auto& lnk : snap->docs[di].links) {
      if (snap->edges[di].size() >= max_links_stored) break;
      uint32_t tgt_idx = 0;
      if (!resolve_target(lnk.target, &tgt_idx)) continue;
      if (!seen.insert(tgt_idx).second) continue;
      snap->edges[di].push_back(KbResolvedLink{tgt_idx, lnk.rel.empty() ? "see_also" : lnk.rel});
      if (snap->backlinks[tgt_idx].size() < max_links_stored) {
        snap->backlinks[tgt_idx].push_back(di);
      }
    }
  }
  return snap;
}

void KbCoprocessor::load_docs(std::vector<KbDoc> docs) {
  const uint64_t next_gen = gen_.fetch_add(1, std::memory_order_acq_rel) + 1;
  auto manifests = load_skillpack_manifests_from_path(resolve_skillpacks_dir(cfg_));
  if (!cfg_.enable_packs.empty() || !cfg_.disable_packs.empty()) {
    const auto known_bundles = collect_known_bundles(docs, manifests);
    std::vector<KbDoc> filtered_docs;
    filtered_docs.reserve(docs.size());
    for (auto& d : docs) {
      if (doc_allowed_by_config(d, cfg_, manifests, known_bundles)) {
        filtered_docs.push_back(std::move(d));
      }
    }
    docs = std::move(filtered_docs);
    for (auto it = manifests.begin(); it != manifests.end(); ) {
      if (!skillpack_allowed_by_config(it->first, &it->second, cfg_, known_bundles)) {
        it = manifests.erase(it);
      } else {
        ++it;
      }
    }
  }
  publish_snapshot(build_snapshot(std::move(docs), next_gen, cfg_.max_links_stored, std::move(manifests)));
}

bool KbCoprocessor::reindex(std::string* err) {
  namespace fs = std::filesystem;
  if (cfg_.root_path.empty()) {
    if (err) *err = "kb root_path is empty";
    return false;
  }
  std::error_code fs_ec;
  fs::path root(cfg_.root_path);
  if (!fs::exists(root, fs_ec) || fs_ec) {
    if (err) *err = "kb path does not exist: " + cfg_.root_path;
    return false;
  }
  if (fs::is_symlink(root, fs_ec)) {
    if (err) *err = "kb path must not be a symlink";
    return false;
  }

  std::vector<fs::path> files;
  if (fs::is_regular_file(root, fs_ec)) {
    files.push_back(root);
  } else if (fs::is_directory(root, fs_ec)) {
    fs::path canon_root = fs::canonical(root, fs_ec);
    if (fs_ec) {
      if (err) *err = "cannot canonicalize kb directory";
      return false;
    }
    for (auto it = fs::recursive_directory_iterator(
             canon_root, fs::directory_options::skip_permission_denied, fs_ec);
         !fs_ec && it != fs::recursive_directory_iterator(); it.increment(fs_ec)) {
      if (it->is_symlink(fs_ec)) {
        it.disable_recursion_pending();
        continue;
      }
      if (!it->is_regular_file(fs_ec)) continue;
      std::string ext = lower_ascii(it->path().extension().string());
      if (ext == ".jsonl" || ext == ".rkb" || ext == ".md" || ext == ".txt") {
        files.push_back(it->path());
      }
    }
    std::sort(files.begin(), files.end());
  } else {
    if (err) *err = "kb path must be a regular file or directory";
    return false;
  }

  std::vector<KbDoc> docs;
  std::vector<fs::path> link_overlay_files;
  size_t total_bytes = 0;
  for (const auto& f : files) {
    if (ends_with_ci(f.filename().string(), ".links.jsonl")) {
      link_overlay_files.push_back(f);
      continue;
    }
    if (docs.size() >= cfg_.max_docs || total_bytes >= cfg_.max_total_bytes) break;
    auto fsz = fs::file_size(f, fs_ec);
    if (fs_ec || fsz > cfg_.max_file_bytes) continue;
    std::string ext = lower_ascii(f.extension().string());
    if (ext == ".jsonl" || ext == ".rkb") {
      load_jsonl_file(f, cfg_, docs, total_bytes);
    } else {
      load_markdown_or_text_file(f, cfg_, docs, total_bytes);
    }
  }

  auto manifests = load_skillpack_manifests_from_path(resolve_skillpacks_dir(cfg_));

  // Enforce load-time --enable-packs / --disable-packs BEFORE applying link overlays or
  // building the snapshot so disabled docs and links pointing to them NEVER leak.
  if (!cfg_.enable_packs.empty() || !cfg_.disable_packs.empty()) {
    const auto known_bundles = collect_known_bundles(docs, manifests);
    std::vector<KbDoc> filtered_docs;
    filtered_docs.reserve(docs.size());
    for (auto& d : docs) {
      if (doc_allowed_by_config(d, cfg_, manifests, known_bundles)) {
        filtered_docs.push_back(std::move(d));
      }
    }
    docs = std::move(filtered_docs);
    for (auto it = manifests.begin(); it != manifests.end(); ) {
      if (!skillpack_allowed_by_config(it->first, &it->second, cfg_, known_bundles)) {
        it = manifests.erase(it);
      } else {
        ++it;
      }
    }
  }

  // Apply separate offline linker-pass overlays (*.links.jsonl) across all mounted packs
  if (!link_overlay_files.empty() && !docs.empty()) {
    std::unordered_map<std::string, uint32_t> id_map;
    std::unordered_map<std::string, uint32_t> title_map;
    for (uint32_t i = 0; i < static_cast<uint32_t>(docs.size()); ++i) {
      id_map[docs[i].id] = i;
      std::string lt = lower_utf8(trim_sv(docs[i].title));
      if (!lt.empty() && title_map.find(lt) == title_map.end()) title_map[lt] = i;
    }
    std::vector<PendingOverlayLink> pending;
    for (const auto& lf : link_overlay_files) {
      auto fsz = fs::file_size(lf, fs_ec);
      if (fs_ec || fsz > cfg_.max_file_bytes) continue;
      load_links_overlay_file(lf, pending);
    }
    for (const auto& ol : pending) {
      uint32_t si = UINT32_MAX;
      if (auto it = id_map.find(ol.src); it != id_map.end()) si = it->second;
      else if (auto it2 = title_map.find(lower_utf8(trim_sv(ol.src))); it2 != title_map.end()) si = it2->second;
      if (si != UINT32_MAX && docs[si].links.size() < cfg_.max_links_stored) {
        docs[si].links.push_back(KbLink{ol.dst, ol.rel});
      }
    }
  }

  const uint64_t next_gen = gen_.fetch_add(1, std::memory_order_acq_rel) + 1;
  publish_snapshot(build_snapshot(std::move(docs), next_gen, cfg_.max_links_stored, std::move(manifests)));
  return true;
}

CoResult KbCoprocessor::execute(const CoRequest& req, CancelFlag& cancel_flag) {
  if (req.query.size() > cfg_.max_input_bytes) return CoResult::fail(ErrorCode::LimitExceeded);
  std::string_view q = trim_sv(req.query);
  if (q.empty()) return CoResult::fail(ErrorCode::InvalidQuery);

  // Parse optional command: `skill <domain>`, `get <id>[#<section>]`, `links <id>`,
  // `title <title>`, `search ...`, or bare query.
  size_t sp = 0;
  while (sp < q.size() && !is_ascii_space(static_cast<unsigned char>(q[sp]))) ++sp;
  std::string first = lower_ascii(q.substr(0, sp));
  std::string_view rest = trim_sv(q.substr(sp));

  // Single-source-of-truth `<kb>skill <domain>` reads directly from `<skillpacks>/<domain>/primer.md`.
  // Works independently of JSONL snapshot contents and strictly rejects path traversal.
  if (first == "skill") {
    std::string domain;
    if (!is_valid_skill_domain(rest, domain)) {
      CoResult fail = CoResult::fail(ErrorCode::InvalidQuery);
      fail.has_cos_meta = true;
      fail.cos_status = static_cast<uint32_t>(COS_STATUS_ERR);
      fail.cos_code = static_cast<uint32_t>(COS_CODE_INVALID_QUERY);
      fail.cos_severity = static_cast<uint32_t>(COS_SEVERITY_ERROR);
      return fail;
    }
    namespace fs = std::filesystem;
    const fs::path sp_root = resolve_skillpacks_dir(cfg_);
    if (sp_root.empty()) {
      return make_kb_result("NOT_FOUND skill:" + domain,
                            COS_STATUS_EMPTY, COS_CODE_UNKNOWN, COS_SEVERITY_INFO, 0, domain);
    }
    if (!cfg_.enable_packs.empty() || !cfg_.disable_packs.empty()) {
      auto all_manifests = load_skillpack_manifests_from_path(sp_root);
      static const std::vector<KbDoc> kEmptyDocs;
      const auto known_bundles = collect_known_bundles(kEmptyDocs, all_manifests);
      const KbSkillpackInfo* info = nullptr;
      auto mit = all_manifests.find(domain);
      if (mit != all_manifests.end()) info = &mit->second;
      if (!skillpack_allowed_by_config(domain, info, cfg_, known_bundles)) {
        return make_kb_result("NOT_FOUND skill:" + domain,
                              COS_STATUS_EMPTY, COS_CODE_UNKNOWN, COS_SEVERITY_INFO, 0, domain);
      }
    }
    std::error_code fs_ec;
    const fs::path canon_root = fs::canonical(sp_root, fs_ec);
    if (fs_ec) {
      return make_kb_result("NOT_FOUND skill:" + domain,
                            COS_STATUS_EMPTY, COS_CODE_UNKNOWN, COS_SEVERITY_INFO, 0, domain);
    }
    const fs::path dom_dir = canon_root / domain;
    const fs::path primer_path = dom_dir / "primer.md";
    if (fs::is_symlink(dom_dir, fs_ec) || fs_ec ||
        fs::is_symlink(primer_path, fs_ec) || fs_ec ||
        !fs::is_regular_file(primer_path, fs_ec) || fs_ec) {
      return make_kb_result("NOT_FOUND skill:" + domain,
                            COS_STATUS_EMPTY, COS_CODE_UNKNOWN, COS_SEVERITY_INFO, 0, domain);
    }
    const fs::path canon_primer = fs::canonical(primer_path, fs_ec);
    if (fs_ec) {
      return make_kb_result("NOT_FOUND skill:" + domain,
                            COS_STATUS_EMPTY, COS_CODE_UNKNOWN, COS_SEVERITY_INFO, 0, domain);
    }
    // Defense-in-depth containment check: canonical primer MUST reside inside canonical skillpacks root.
    auto root_str = canon_root.string();
    auto primer_str = canon_primer.string();
    if (primer_str.size() <= root_str.size() ||
        primer_str.compare(0, root_str.size(), root_str) != 0 ||
        primer_str[root_str.size()] != fs::path::preferred_separator) {
      return CoResult::fail(ErrorCode::InvalidQuery);
    }
    const auto fsz = fs::file_size(canon_primer, fs_ec);
    if (fs_ec || fsz > cfg_.max_file_bytes) {
      return CoResult::fail(ErrorCode::LimitExceeded);
    }
    std::ifstream ifs(canon_primer, std::ios::binary);
    if (!ifs) {
      return make_kb_result("NOT_FOUND skill:" + domain,
                            COS_STATUS_EMPTY, COS_CODE_UNKNOWN, COS_SEVERITY_INFO, 0, domain);
    }
    std::string raw((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    std::string hdr = "[SKILL: " + domain + "] (skillpack | skill:" + domain + ")\n";
    size_t body_cap = cfg_.max_output_bytes > hdr.size() ? (cfg_.max_output_bytes - hdr.size()) : 128;
    const bool trunc = raw.size() > body_cap;
    std::string out = hdr + sanitize_excerpt(raw, body_cap);
    if (out.size() > cfg_.max_output_bytes) out.resize(cfg_.max_output_bytes);
    return make_kb_result(std::move(out),
                          trunc ? COS_STATUS_PARTIAL : COS_STATUS_OK,
                          COS_CODE_EXACT, COS_SEVERITY_INFO, 1, domain);
  }

  auto snap = load_snapshot();
  if (!snap || snap->docs.empty()) {
    return make_kb_result("KB_EMPTY", COS_STATUS_EMPTY, COS_CODE_UNKNOWN, COS_SEVERITY_INFO, 0);
  }

  Exec exec;
  exec.cancel = &cancel_flag;
  const uint64_t b = (req.deterministic_budget > 0 && req.deterministic_budget < cfg_.deterministic_budget)
                         ? req.deterministic_budget
                         : cfg_.deterministic_budget;
  if (b > 0) { exec.budget = b; exec.budget_limited = true; }
  if (cfg_.timeout.count() > 0) { exec.deadline = Clock::now() + cfg_.timeout; exec.has_deadline = true; }

  ErrorCode ec = checkpoint(exec, 1);
  if (ec != ErrorCode::Ok) return CoResult::fail(ec);

  if (first == "get") {
    if (rest.empty()) return CoResult::fail(ErrorCode::InvalidQuery);
    auto it = snap->id_exact.find(std::string(rest));
    if (it != snap->id_exact.end()) {
      const uint32_t di = it->second;
      const KbDoc& d = snap->docs[di];
      const size_t link_budget = std::min<size_t>(640, cfg_.max_output_bytes / 4);
      std::string link_line = format_doc_links(*snap, di, cfg_.max_links_display, link_budget);
      const size_t avail = cfg_.max_output_bytes > link_line.size() + 128
                               ? (cfg_.max_output_bytes - link_line.size() - 128)
                               : 256;
      const size_t body_cap = cfg_.get_body_bytes > 0 ? std::min(avail, cfg_.get_body_bytes) : avail;
      std::string out = "[" + d.title + "] (" + d.domain + " | " + d.id + ")\n" +
                        sanitize_excerpt(d.body, body_cap) + link_line;
      if (out.size() > cfg_.max_output_bytes) out.resize(cfg_.max_output_bytes);
      return make_kb_result(std::move(out), COS_STATUS_OK, COS_CODE_EXACT,
                            COS_SEVERITY_INFO, 1, doc_pack_spec(d));
    }

    // Section slicing: `get <id>#<section>` (check trailing '#' first so doc IDs with '#' also work).
    size_t hash_pos = rest.rfind('#');
    if (hash_pos != std::string_view::npos && hash_pos > 0 && hash_pos + 1 < rest.size()) {
      std::string_view id_part = rest.substr(0, hash_pos);
      std::string_view sec_part = rest.substr(hash_pos + 1);
      auto base_it = snap->id_exact.find(std::string(id_part));
      if (base_it == snap->id_exact.end()) {
        // Also try first '#' in case section slug itself contained '#'
        size_t first_hash = rest.find('#');
        if (first_hash != hash_pos && first_hash > 0 && first_hash + 1 < rest.size()) {
          id_part = rest.substr(0, first_hash);
          sec_part = rest.substr(first_hash + 1);
          base_it = snap->id_exact.find(std::string(id_part));
        }
      }
      if (base_it != snap->id_exact.end()) {
        const uint32_t di = base_it->second;
        const KbDoc& d = snap->docs[di];
        const size_t link_budget = std::min<size_t>(640, cfg_.max_output_bytes / 4);
        std::string link_line = format_doc_links(*snap, di, cfg_.max_links_display, link_budget);
        auto sec = extract_markdown_section(d.body, sec_part);
        if (sec.found) {
          std::string hdr = "[" + d.title + " # " + sec.matched_heading + "] (" +
                            d.domain + " | " + d.id + "#" + sec.matched_slug + ")\n";
          const size_t avail = cfg_.max_output_bytes > hdr.size() + link_line.size() + 32
                                   ? (cfg_.max_output_bytes - hdr.size() - link_line.size() - 32)
                                   : 256;
          const size_t body_cap = cfg_.get_body_bytes > 0 ? std::min(avail, cfg_.get_body_bytes) : avail;
          std::string out = hdr + sanitize_excerpt(sec.content, body_cap) + link_line;
          if (out.size() > cfg_.max_output_bytes) out.resize(cfg_.max_output_bytes);
          return make_kb_result(std::move(out), COS_STATUS_OK, COS_CODE_EXACT,
                                COS_SEVERITY_INFO, 1, doc_pack_spec(d));
        }
        // Section heading not found -> clean PARTIAL/UNKNOWN fallback with available sections.
        std::string out = "SECTION_NOT_FOUND " + d.id + "#" + std::string(sec_part);
        if (!sec.available_slugs.empty()) {
          out += "\nAvailable sections:";
          size_t shown = 0;
          for (const auto& sl : sec.available_slugs) {
            if (shown >= 12) break;
            out += (shown == 0 ? " #" : ", #") + sl;
            ++shown;
          }
        } else {
          out += "\n(no markdown headings in document)";
        }
        out += link_line;
        if (out.size() > cfg_.max_output_bytes) out.resize(cfg_.max_output_bytes);
        return make_kb_result(std::move(out), COS_STATUS_PARTIAL, COS_CODE_UNKNOWN,
                              COS_SEVERITY_WARN, 0, doc_pack_spec(d));
      }
    }
    return make_kb_result("NOT_FOUND " + std::string(rest),
                          COS_STATUS_EMPTY, COS_CODE_UNKNOWN, COS_SEVERITY_INFO, 0);
  }

  if (first == "links") {
    if (rest.empty()) return CoResult::fail(ErrorCode::InvalidQuery);
    auto it = snap->id_exact.find(std::string(rest));
    if (it == snap->id_exact.end()) {
      return make_kb_result("NOT_FOUND " + std::string(rest),
                            COS_STATUS_EMPTY, COS_CODE_UNKNOWN, COS_SEVERITY_INFO, 0);
    }
    const uint32_t di = it->second;
    const KbDoc& d = snap->docs[di];
    std::string out = "LINKS [" + d.title + "] (" + d.id + "):";
    if (!snap->edges[di].empty()) {
      out += "\nOut:";
      for (const auto& e : snap->edges[di]) {
        const KbDoc& t = snap->docs[e.target_idx];
        out += " [" + normalize_link_rel(e.rel) + ": " + t.id + " \"" +
               sanitize_link_title(t.title) + "\"]";
      }
    }
    if (!snap->backlinks[di].empty()) {
      out += "\nIn:";
      for (uint32_t bi : snap->backlinks[di]) {
        const KbDoc& s = snap->docs[bi];
        out += " [" + s.id + " \"" + sanitize_link_title(s.title) + "\"]";
      }
    }
    if (out.size() > cfg_.max_output_bytes) out.resize(cfg_.max_output_bytes);
    return make_kb_result(std::move(out), COS_STATUS_OK, COS_CODE_EXACT,
                          COS_SEVERITY_INFO, static_cast<int32_t>(snap->edges[di].size()),
                          doc_pack_spec(d));
  }

  if (first == "title") {
    if (rest.empty()) return CoResult::fail(ErrorCode::InvalidQuery);
    auto it = snap->title_exact.find(lower_utf8(rest));
    if (it == snap->title_exact.end()) it = snap->title_exact.find(fold_diacritics_ascii(lower_utf8(rest)));
    if (it != snap->title_exact.end() && !it->second.empty()) {
      if (it->second.size() > 1) {
        return make_kb_result(format_disambiguate(*snap, it->second, rest, cfg_.max_output_bytes),
                              COS_STATUS_PARTIAL, COS_CODE_APPROX, COS_SEVERITY_INFO,
                              static_cast<int32_t>(it->second.size()));
      }
      const uint32_t di = it->second[0];
      const KbDoc& d = snap->docs[di];
      const size_t link_budget = std::min<size_t>(640, cfg_.max_output_bytes / 4);
      std::string link_line = format_doc_links(*snap, di, cfg_.max_links_display, link_budget);
      size_t body_cap = cfg_.max_output_bytes > link_line.size() + 128
                            ? (cfg_.max_output_bytes - link_line.size() - 128)
                            : 256;
      std::string out = "[" + d.title + "] (" + d.domain + " | " + d.id + ")\n" +
                        sanitize_excerpt(d.body, body_cap) + link_line;
      if (out.size() > cfg_.max_output_bytes) out.resize(cfg_.max_output_bytes);
      return make_kb_result(std::move(out), COS_STATUS_OK, COS_CODE_EXACT,
                            COS_SEVERITY_INFO, 1, doc_pack_spec(d));
    }
    // Fall through to BM25 search on title text
    q = rest;
  } else if (first == "search") {
    if (rest.empty()) return CoResult::fail(ErrorCode::InvalidQuery);
    q = rest;
  }

  // Optional `domain:<name>`, `lang:<code>`, `region:<code>`, `pack:<id>[@ver]`, and `top:<N>` filters
  std::string filter_domain;
  std::string filter_lang;
  std::string filter_region;
  std::string filter_pack;
  size_t top_k = cfg_.default_top_k;
  std::string query_clean;
  {
    size_t i = 0;
    while (i < q.size()) {
      while (i < q.size() && is_ascii_space(static_cast<unsigned char>(q[i]))) ++i;
      size_t s = i;
      while (i < q.size() && !is_ascii_space(static_cast<unsigned char>(q[i]))) ++i;
      if (i == s) break;
      std::string_view tok = q.substr(s, i - s);
      std::string ltok = lower_ascii(tok);
      if (ltok.rfind("domain:", 0) == 0 && ltok.size() > 7) {
        filter_domain = ltok.substr(7);
      } else if (ltok.rfind("lang:", 0) == 0 && ltok.size() > 5) {
        filter_lang = ltok.substr(5);
      } else if (ltok.rfind("region:", 0) == 0 && ltok.size() > 7) {
        filter_region = ltok.substr(7);
      } else if (ltok.rfind("pack:", 0) == 0 && ltok.size() > 5) {
        filter_pack = ltok.substr(5);
      } else if (ltok.rfind("top:", 0) == 0 && ltok.size() > 4) {
        size_t n = 0;
        bool ok = true;
        for (char c : ltok.substr(4)) {
          if (!is_ascii_digit(static_cast<unsigned char>(c))) { ok = false; break; }
          n = n * 10 + static_cast<size_t>(c - '0');
        }
        if (ok && n > 0) top_k = std::min(n, cfg_.max_top_k);
      } else {
        if (!query_clean.empty()) query_clean.push_back(' ');
        query_clean.append(tok);
      }
    }
  }
  if (query_clean.empty()) return CoResult::fail(ErrorCode::InvalidQuery);

  // Stack hints from X-Radiance-Project / req.tenant (boost only; NEVER hides exact hits).
  const std::vector<std::string> stack_tokens = parse_tenant_stack_tokens(req.tenant);
  // Mounted skillpacks from X-Radiance-Skillpacks / request `skillpacks` / CLI `--coproc-skillpacks`:
  // when mounted and query does NOT specify an explicit `pack:...` filter, scope search to mounted packs.
  std::vector<std::string> mounted_packs;
  if (filter_pack.empty() && !req.skillpacks.empty()) {
    mounted_packs.reserve(req.skillpacks.size());
    for (const auto& sp : req.skillpacks) {
      std::string lp = lower_ascii(trim_sv(sp));
      if (!lp.empty()) mounted_packs.push_back(std::move(lp));
    }
  }

  // Check exact title/alias fast-path first (UTF-8 + diacritic fold, respecting explicit domain/lang/pack/mounted filters)
  {
    std::string lq = lower_utf8(query_clean);
    auto tit = snap->title_exact.find(lq);
    if (tit == snap->title_exact.end()) tit = snap->title_exact.find(fold_diacritics_ascii(lq));
    if (tit != snap->title_exact.end()) {
      std::vector<uint32_t> matched;
      for (uint32_t idx : tit->second) {
        const KbDoc& cand = snap->docs[idx];
        if (!filter_domain.empty() && cand.domain != filter_domain) continue;
        if (!filter_lang.empty() && cand.lang != filter_lang) continue;
        if (!filter_region.empty() && (cand.region.empty() ? std::string("global") : lower_ascii(cand.region)) != filter_region) continue;
        if (!filter_pack.empty() && !matches_pack_filter_expanded(cand, filter_pack, &snap->skillpacks)) continue;
        if (!mounted_packs.empty() && !doc_matches_any_mounted_pack(cand, mounted_packs, &snap->skillpacks)) continue;
        matched.push_back(idx);
      }
      if (matched.size() == 1) {
        const uint32_t di = matched[0];
        const KbDoc& d = snap->docs[di];
        const size_t link_budget = std::min<size_t>(640, cfg_.max_output_bytes / 4);
        std::string link_line = format_doc_links(*snap, di, cfg_.max_links_display, link_budget);
        const size_t avail = cfg_.max_output_bytes > link_line.size() + 128
                                 ? (cfg_.max_output_bytes - link_line.size() - 128)
                                 : 256;
        const size_t title_cap = cfg_.get_body_bytes > 0
                                     ? std::min(cfg_.max_excerpt_bytes * 2, cfg_.get_body_bytes)
                                     : cfg_.max_excerpt_bytes * 2;
        size_t body_cap = std::min(title_cap, avail);
        std::string hdr = "[" + d.title + "] (" + d.domain + (d.lang.empty() ? "" : " | " + d.lang) + " | " + d.id + ")\n";
        std::string out = hdr + sanitize_excerpt(d.body, body_cap) + link_line;
        if (out.size() > cfg_.max_output_bytes) out.resize(cfg_.max_output_bytes);
        return make_kb_result(std::move(out), COS_STATUS_OK, COS_CODE_EXACT,
                              COS_SEVERITY_INFO, 1,
                              filter_pack.empty() ? doc_pack_spec(d) : filter_pack);
      }
      if (matched.size() > 1) {
        if (!stack_tokens.empty()) {
          std::stable_partition(matched.begin(), matched.end(), [&](uint32_t idx) {
            return doc_matches_any_stack(snap->docs[idx], stack_tokens);
          });
        }
        return make_kb_result(format_disambiguate(*snap, matched, query_clean, cfg_.max_output_bytes),
                              COS_STATUS_PARTIAL, COS_CODE_APPROX, COS_SEVERITY_INFO,
                              static_cast<int32_t>(matched.size()), filter_pack);
      }
    }
  }

  // Identifier-exact query grouping:
  // Compound tokens containing `::`, `.`, `->`, `_`, `/`, or CamelCase get exact-identifier
  // groups with strong boost (4.0x on `=<ident>`, 2.0x on exact segment) and NEVER dilute
  // snake_case/CamelCase queries against bare unrelated subwords (e.g. `sqlite load_extension`
  // NEVER ranks `pytorch torch.load` higher).
  struct QueryGroup {
    std::vector<std::string> variants;
    double weight = 1.0;
    bool optional_exact_bonus = false; // If true and OOV, does not penalize coverage denominator
    bool is_compound_part = false;
  };

  auto tokenize_query_groups = [](std::string_view text, bool drop_stops) {
    std::vector<QueryGroup> groups;
    std::unordered_set<std::string> seen_base;
    auto parsed = scan_compound_tokens(text);
    for (const auto& pt : parsed) {
      if (pt.has_compound_sep) {
        if (pt.has_trailing_ns) {
          // Namespace prefix query like `rust::` or `hip::` -> strong boost on `=rust::`
          // plus fallback to namespace root `rust`.
          std::string key = "=" + pt.lower;
          if (seen_base.insert(key).second) {
            QueryGroup exact_g;
            exact_g.variants.push_back(key);
            exact_g.weight = 4.0;
            exact_g.optional_exact_bonus = true;
            groups.push_back(std::move(exact_g));
          }
          if (!pt.lower_segs.empty() && pt.lower_segs[0].size() >= 2 &&
              seen_base.insert(pt.lower_segs[0]).second) {
            QueryGroup root_g;
            root_g.variants.push_back(pt.lower_segs[0]);
            root_g.weight = 1.5;
            groups.push_back(std::move(root_g));
          }
          continue;
        }

        // Full compound identifier (`torch.load`, `tokio::select`, `std::expected`, `ptr->field`, `fs/promises`).
        if (pt.lower.size() >= 3 && pt.lower.size() <= 96) {
          std::string exact_tok = "=" + pt.lower;
          if (seen_base.insert(exact_tok).second) {
            QueryGroup exact_g;
            exact_g.variants.push_back(std::move(exact_tok));
            exact_g.weight = 4.0;
            exact_g.optional_exact_bonus = true;
            groups.push_back(std::move(exact_g));
          }
        }
        // Namespace prefixes (`=tokio::`, `=std::`)
        for (const auto& ns : pt.ns_prefixes) {
          std::string ns_tok = "=" + ns;
          if (seen_base.insert(ns_tok).second) {
            QueryGroup ns_g;
            ns_g.variants.push_back(std::move(ns_tok));
            ns_g.weight = 2.5;
            ns_g.optional_exact_bonus = true;
            groups.push_back(std::move(ns_g));
          }
        }
        // Individual segments (keep snake_case / CamelCase segments exact!).
        for (size_t si = 0; si < pt.lower_segs.size(); ++si) {
          const std::string& seg = pt.lower_segs[si];
          const std::string& rseg = pt.raw_segs[si];
          if (seg.size() < 2 || seg.size() > 96) continue;
          const bool seg_ident = (seg.find('_') != std::string::npos) || is_camel_case_ident(rseg);
          if (seg_ident) {
            if (!seen_base.insert("id:" + seg).second) continue;
            QueryGroup g;
            g.variants.push_back("=" + seg);
            g.variants.push_back(seg);
            g.weight = 3.5;
            g.is_compound_part = true;
            groups.push_back(std::move(g));
          } else if (!drop_stops || !stop_words().count(seg)) {
            std::string folded = fold_diacritics_ascii(seg);
            std::string stem = light_stem_ascii(folded);
            const std::string& key = folded.empty() ? seg : folded;
            if (!seen_base.insert(key).second) continue;
            QueryGroup g;
            g.variants.push_back(seg);
            if (!folded.empty() && folded != seg) g.variants.push_back(std::move(folded));
            if (!stem.empty()) g.variants.push_back("~" + stem);
            g.weight = 1.0;
            g.is_compound_part = true;
            groups.push_back(std::move(g));
          }
        }
        continue;
      }

      // Single-segment identifier or word.
      if (pt.lower.size() < 2 || pt.lower.size() > 96) continue;
      if (pt.has_underscore || pt.is_camel) {
        // Exact snake_case / CamelCase code identifier: do NOT split into bare generic words!
        if (!seen_base.insert("id:" + pt.lower).second) continue;
        QueryGroup g;
        g.variants.push_back("=" + pt.lower);
        g.variants.push_back(pt.lower);
        g.weight = 3.5;
        groups.push_back(std::move(g));
        continue;
      }

      if (!drop_stops || !stop_words().count(pt.lower)) {
        std::string folded = fold_diacritics_ascii(pt.lower);
        std::string stem = light_stem_ascii(folded);
        const std::string& key = folded.empty() ? pt.lower : folded;
        if (!seen_base.insert(key).second) continue;
        QueryGroup g;
        g.variants.push_back(pt.lower);
        if (!folded.empty() && folded != pt.lower) g.variants.push_back(std::move(folded));
        if (!stem.empty()) g.variants.push_back("~" + stem);
        g.weight = 1.0;
        groups.push_back(std::move(g));
      }
    }
    return groups;
  };

  auto qgroups = tokenize_query_groups(query_clean, true);
  if (qgroups.empty()) qgroups = tokenize_query_groups(query_clean, false);
  if (qgroups.empty()) {
    return make_kb_result("NO_MATCH", COS_STATUS_EMPTY, COS_CODE_UNKNOWN,
                          COS_SEVERITY_INFO, 0, filter_pack);
  }

  // BM25 scoring (k1=1.2, b=0.75) with exact-identifier boost and IDF-weighted logical-word
  // coverage gate so out-of-domain queries return NO_MATCH instead of unrelated single-word hits.
  const double N = static_cast<double>(snap->docs.size());
  constexpr double k1 = 1.2;
  constexpr double b_bm25 = 0.75;
  const double oov_idf = std::log((N + 0.5) / 0.5 + 1.0);
  double total_query_idf = 0.0;
  size_t required_groups = 0;
  std::unordered_map<uint32_t, double> scores;
  std::unordered_map<uint32_t, double> matched_idf;
  std::unordered_map<uint32_t, uint32_t> matched_terms;

  for (const auto& group : qgroups) {
    double word_idf = oov_idf;
    bool any_in_index = false;
    for (const auto& variant : group.variants) {
      auto pit = snap->postings.find(variant);
      if (pit != snap->postings.end()) {
        const double df = static_cast<double>(pit->second.size());
        const double idf = std::log((N - df + 0.5) / (df + 0.5) + 1.0);
        if (!any_in_index || idf < word_idf) word_idf = idf;
        any_in_index = true;
      }
    }
    if (group.optional_exact_bonus && !any_in_index) {
      // Exact compound/namespace bonus is OOV: do not poison coverage denominator; segments handle recall.
      continue;
    }
    if (!group.optional_exact_bonus) {
      ++required_groups;
      total_query_idf += word_idf;
    }
    if (!any_in_index) continue;

    std::unordered_set<uint32_t> word_matched_docs;
    for (const auto& variant : group.variants) {
      ec = checkpoint(exec, 1);
      if (ec != ErrorCode::Ok) return CoResult::fail(ec);
      auto pit = snap->postings.find(variant);
      if (pit == snap->postings.end()) continue;
      const auto& plist = pit->second;
      const double df = static_cast<double>(plist.size());
      const double idf = std::log((N - df + 0.5) / (df + 0.5) + 1.0);
      const double var_boost = (!variant.empty() && variant[0] == '=') ? group.weight : 1.0;
      for (const auto& post : plist) {
        ec = checkpoint(exec, 1);
        if (ec != ErrorCode::Ok) return CoResult::fail(ec);
        const KbDoc& d = snap->docs[post.doc_idx];
        if (!filter_domain.empty() && d.domain != filter_domain) continue;
        if (!filter_lang.empty() && d.lang != filter_lang) continue;
        if (!filter_region.empty() && (d.region.empty() ? std::string("global") : lower_ascii(d.region)) != filter_region) continue;
        if (!filter_pack.empty() && !matches_pack_filter_expanded(d, filter_pack, &snap->skillpacks)) continue;
        if (!mounted_packs.empty() && !doc_matches_any_mounted_pack(d, mounted_packs, &snap->skillpacks)) continue;
        const double tf = static_cast<double>(post.tf);
        const double dl = static_cast<double>(d.token_count);
        const double denom = tf + k1 * (1.0 - b_bm25 + b_bm25 * (dl / snap->avg_doc_len));
        scores[post.doc_idx] += var_boost * idf * (tf * (k1 + 1.0)) / denom;
        word_matched_docs.insert(post.doc_idx);
      }
    }
    if (!group.optional_exact_bonus) {
      for (uint32_t di : word_matched_docs) {
        matched_idf[di] += word_idf;
        matched_terms[di] += 1u;
      }
    }
  }

  if (scores.empty()) {
    return make_kb_result("NO_MATCH", COS_STATUS_EMPTY, COS_CODE_UNKNOWN,
                          COS_SEVERITY_INFO, 0, filter_pack);
  }

  const size_t n_qwords = required_groups > 0 ? required_groups : qgroups.size();
  bool has_compound_query = false;
  for (const auto& g : qgroups) {
    if (g.is_compound_part) { has_compound_query = true; break; }
  }
  const bool require_multi = (n_qwords >= 3) ||
                             (n_qwords == 2 && (snap->docs.size() >= 16 || has_compound_query));
  constexpr double kMinIdfCoverage = 0.45;

  std::vector<std::pair<double, uint32_t>> ranked;
  ranked.reserve(scores.size());
  for (const auto& kv : scores) {
    const uint32_t di = kv.first;
    const uint32_t mc = matched_terms[di];
    const double cov = (total_query_idf > 0.0) ? (matched_idf[di] / total_query_idf) : 1.0;
    if (require_multi && (mc < 2u || cov < kMinIdfCoverage)) continue;
    double score = kv.second;
    if (!stack_tokens.empty() && doc_matches_any_stack(snap->docs[di], stack_tokens)) {
      score *= 1.35; // +35% BM25 stack-aware boost for X-Radiance-Project tokens
    }
    ranked.emplace_back(score, di);
  }
  if (ranked.empty()) {
    return make_kb_result("NO_MATCH", COS_STATUS_EMPTY, COS_CODE_UNKNOWN,
                          COS_SEVERITY_INFO, 0, filter_pack);
  }
  const size_t k = std::min(top_k, ranked.size());
  std::partial_sort(ranked.begin(), ranked.begin() + static_cast<std::ptrdiff_t>(k), ranked.end(),
                    [](const auto& a, const auto& b) {
                      if (a.first != b.first) return a.first > b.first;
                      return a.second < b.second;
                    });

  std::string out;
  const size_t link_budget = std::min<size_t>(384, cfg_.max_output_bytes / 4);
  const size_t lead_cap = std::min(cfg_.max_excerpt_bytes,
                                   cfg_.search_lead_excerpt_bytes > 0 ? cfg_.search_lead_excerpt_bytes
                                                                      : cfg_.max_excerpt_bytes);
  const size_t rest_cap = std::min(cfg_.max_excerpt_bytes,
                                   cfg_.search_rest_excerpt_bytes > 0 ? cfg_.search_rest_excerpt_bytes
                                                                      : cfg_.max_excerpt_bytes);
  for (size_t i = 0; i < k; ++i) {
    const uint32_t di = ranked[i].second;
    const KbDoc& d = snap->docs[di];
    std::string link_line = (i == 0) ? format_doc_links(*snap, di, cfg_.max_links_display, link_budget)
                                     : std::string{};
    const size_t ex_cap = (i == 0) ? lead_cap : rest_cap;
    std::string block = "[" + d.title + "] (" + d.domain + " | " + d.id + ")\n" +
                        sanitize_excerpt(d.body, ex_cap) + link_line;
    if (!out.empty()) block = "\n---\n" + block;
    if (out.size() + block.size() > cfg_.max_output_bytes) {
      if (out.empty()) {
        out = block.substr(0, cfg_.max_output_bytes);
      }
      break;
    }
    out += block;
  }
  std::string pack_attr = !filter_pack.empty() ? filter_pack : doc_pack_spec(snap->docs[ranked[0].second]);
  return make_kb_result(std::move(out), COS_STATUS_OK, COS_CODE_EXACT,
                        COS_SEVERITY_INFO, static_cast<int32_t>(ranked.size()),
                        std::move(pack_attr));
}

} // namespace coproc
