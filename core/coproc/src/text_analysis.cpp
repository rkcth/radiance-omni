// coproc_proto — deterministic text metrics + constraint checking.
// SPDX-License-Identifier: Apache-2.0
#include "text_analysis.hpp"

#include <algorithm>
#include <string>
#include <utility>
#include <vector>

namespace coproc {
namespace text_detail {
namespace {

// ASCII-only case mapping. UTF-8 continuation bytes are never altered.
bool is_word_start(std::string_view payload, size_t i) {
  return is_ascii_word_byte(static_cast<unsigned char>(payload[i])) &&
         (i == 0 ||
          !is_ascii_word_byte(static_cast<unsigned char>(payload[i - 1])));
}

bool word_is_upper(std::string_view payload, size_t begin, size_t end) {
  bool cased = false;
  for (size_t i = begin; i < end; ++i) {
    const unsigned char c = static_cast<unsigned char>(payload[i]);
    if (c >= 'a' && c <= 'z') return false;
    if (c >= 'A' && c <= 'Z') cased = true;
  }
  return cased;
}

bool word_is_lower(std::string_view payload, size_t begin, size_t end) {
  bool cased = false;
  for (size_t i = begin; i < end; ++i) {
    const unsigned char c = static_cast<unsigned char>(payload[i]);
    if (c >= 'A' && c <= 'Z') return false;
    if (c >= 'a' && c <= 'z') cased = true;
  }
  return cased;
}

std::string_view trim_ascii(std::string_view s) {
  while (!s.empty() && is_ascii_space(static_cast<unsigned char>(s.front()))) {
    s.remove_prefix(1);
  }
  while (!s.empty() && is_ascii_space(static_cast<unsigned char>(s.back()))) {
    s.remove_suffix(1);
  }
  return s;
}

bool parse_u64_strict(std::string_view s, uint64_t& out) {
  if (s.empty()) return false;
  uint64_t v = 0;
  for (unsigned char c : s) {
    if (!is_ascii_digit(c)) return false;
    const unsigned digit = static_cast<unsigned>(c - '0');
    if (v > (UINT64_MAX - digit) / 10) return false;
    v = v * 10 + digit;
  }
  out = v;
  return true;
}

bool parse_bool01(std::string_view s, bool& out) {
  if (s == "1") {
    out = true;
    return true;
  }
  if (s == "0") {
    out = false;
    return true;
  }
  return false;
}

std::vector<std::string> split_pipe(std::string_view s) {
  std::vector<std::string> out;
  size_t start = 0;
  while (start <= s.size()) {
    const size_t pipe = s.find('|', start);
    const std::string_view part =
        (pipe == std::string_view::npos) ? s.substr(start)
                                         : s.substr(start, pipe - start);
    if (!part.empty()) out.emplace_back(part);
    if (pipe == std::string_view::npos) break;
    start = pipe + 1;
  }
  return out;
}

// ASCII case-sensitive substring search.
ErrorCode contains_cs(std::string_view haystack, std::string_view needle,
                      Exec& exec, bool& found) {
  found = false;
  if (needle.empty()) {
    found = true;
    return ErrorCode::Ok;
  }
  if (needle.size() > haystack.size()) return ErrorCode::Ok;
  for (size_t i = 0; i + needle.size() <= haystack.size(); ++i) {
    if (const ErrorCode e = checkpoint(exec); e != ErrorCode::Ok) return e;
    if (haystack.substr(i, needle.size()) == needle) {
      found = true;
      return ErrorCode::Ok;
    }
  }
  return ErrorCode::Ok;
}

// ASCII case-insensitive substring search.
ErrorCode contains_ci(std::string_view haystack, std::string_view needle,
                      Exec& exec, bool& found) {
  found = false;
  if (needle.empty()) {
    found = true;
    return ErrorCode::Ok;
  }
  if (needle.size() > haystack.size()) return ErrorCode::Ok;
  for (size_t i = 0; i + needle.size() <= haystack.size(); ++i) {
    if (const ErrorCode e = checkpoint(exec); e != ErrorCode::Ok) return e;
    size_t j = 0;
    while (j < needle.size()) {
      if (ascii_lower(static_cast<unsigned char>(haystack[i + j])) !=
          ascii_lower(static_cast<unsigned char>(needle[j]))) {
        break;
      }
      ++j;
    }
    if (j == needle.size()) {
      found = true;
      return ErrorCode::Ok;
    }
  }
  return ErrorCode::Ok;
}

std::string failure(std::string_view key, uint64_t got, uint64_t want) {
  return std::string(key) + " (got " + std::to_string(got) + ", want " +
         std::to_string(want) + ")";
}

std::string failure_text(std::string_view key, std::string_view got,
                         std::string_view want) {
  return std::string(key) + " (got " + std::string(got) + ", want " +
         std::string(want) + ")";
}

bool starts_with(std::string_view s, std::string_view prefix) {
  return s.size() >= prefix.size() && s.substr(0, prefix.size()) == prefix;
}
bool ends_with(std::string_view s, std::string_view suffix) {
  return s.size() >= suffix.size() &&
         s.substr(s.size() - suffix.size()) == suffix;
}

std::vector<std::string_view> split_lines(std::string_view payload) {
  std::vector<std::string_view> lines;
  size_t start = 0;
  while (start < payload.size()) {
    const size_t nl = payload.find('\n', start);
    if (nl == std::string_view::npos) {
      lines.push_back(payload.substr(start));
      break;
    }
    lines.push_back(payload.substr(start, nl - start));
    start = nl + 1;
  }
  return lines;
}

bool is_bullet_line(std::string_view line) {
  line = trim_ascii(line);
  if (starts_with(line, "- ") || starts_with(line, "* ") ||
      starts_with(line, "+ ")) {
    return true;
  }
  // Ordered list marker: one or more digits followed by '.' or ')'.
  size_t i = 0;
  while (i < line.size() && is_ascii_digit(static_cast<unsigned char>(line[i]))) {
    ++i;
  }
  return i > 0 && i + 1 < line.size() &&
         (line[i] == '.' || line[i] == ')') && line[i + 1] == ' ';
}

} // namespace

ErrorCode analyze_text(std::string_view payload, Exec& exec, TextStats& out) {
  out = TextStats{};
  out.bytes = payload.size();

  uint64_t codepoints = 0;
  size_t bad = 0;
  ErrorCode error = ErrorCode::Ok;
  if (!utf8_validate(payload, codepoints, bad, &exec, &error)) {
    return error != ErrorCode::Ok ? error : ErrorCode::InvalidQuery;
  }
  out.chars = codepoints;

  // Single linear pass: sentence terminators, commas, and the blank-line
  // structure used for paragraph counting.
  uint64_t blank_blocks = 0;
  bool previous_blank = true;
  bool any_nonblank = false;
  bool in_sentence = false;
  uint64_t sentences = 0;
  size_t line_start = 0;

  const auto finish_line = [&](size_t line_end) {
    const bool blank =
        trim_ascii(payload.substr(line_start, line_end - line_start)).empty();
    if (blank) {
      if (!previous_blank) ++blank_blocks;
      previous_blank = true;
    } else {
      previous_blank = false;
      any_nonblank = true;
    }
  };
  for (size_t i = 0; i <= payload.size(); ++i) {
    if ((i & 0x3FFu) == 0) {
      if (const ErrorCode e = checkpoint(exec); e != ErrorCode::Ok) return e;
    }
    if (i == payload.size()) break;
    const unsigned char c = static_cast<unsigned char>(payload[i]);
    if (c == ',') ++out.commas;
    if (c == '.' || c == '!' || c == '?') {
      if (in_sentence) {
        ++sentences;
        in_sentence = false;
      }
      continue;
    }
    if (c == '\n') {
      finish_line(i);
      in_sentence = false;
      line_start = i + 1;
    } else if (!is_ascii_space(c)) {
      in_sentence = true;
    }
  }
  // Final (possibly unterminated) line.
  finish_line(payload.size());
  if (in_sentence) ++sentences;
  out.sentences = sentences;

  if (payload.empty()) {
    out.lines = 0;
  } else {
    out.lines = 1;
    for (unsigned char c : payload) {
      if (c == '\n') ++out.lines;
    }
  }
  if (!any_nonblank) {
    out.paragraphs = 0;
  } else {
    out.paragraphs = blank_blocks + (previous_blank ? 0 : 1);
  }

  std::vector<std::pair<size_t, size_t>> words;
  size_t i = 0;
  while (i < payload.size()) {
    if ((i & 0x3FFu) == 0) {
      if (const ErrorCode e = checkpoint(exec); e != ErrorCode::Ok) return e;
    }
    if (is_word_start(payload, i)) {
      const size_t begin = i;
      while (i < payload.size() &&
             is_ascii_word_byte(static_cast<unsigned char>(payload[i]))) {
        ++i;
      }
      words.emplace_back(begin, i);
      continue;
    }
    ++i;
  }
  out.words = words.size();
  for (const auto& [begin, end] : words) {
    if (word_is_upper(payload, begin, end)) ++out.upper_words;
    if (word_is_lower(payload, begin, end)) ++out.lower_words;
  }
  return ErrorCode::Ok;
}

std::string stats_line(const TextStats& stats) {
  std::string out;
  out.append("chars=").append(std::to_string(stats.chars));
  out.append(" bytes=").append(std::to_string(stats.bytes));
  out.append(" words=").append(std::to_string(stats.words));
  out.append(" sentences=").append(std::to_string(stats.sentences));
  out.append(" paragraphs=").append(std::to_string(stats.paragraphs));
  out.append(" lines=").append(std::to_string(stats.lines));
  out.append(" upper_words=").append(std::to_string(stats.upper_words));
  out.append(" lower_words=").append(std::to_string(stats.lower_words));
  out.append(" commas=").append(std::to_string(stats.commas));
  return out;
}

ErrorCode count_bullets(std::string_view payload, Exec& exec,
                        uint64_t& count) {
  count = 0;
  for (std::string_view line : split_lines(payload)) {
    if (const ErrorCode e = checkpoint(exec); e != ErrorCode::Ok) return e;
    if (is_bullet_line(line)) ++count;
  }
  return ErrorCode::Ok;
}

ErrorCode parse_check_spec(std::string_view args, Exec& exec, CheckSpec& out) {
  out = CheckSpec{};
  size_t start = 0;
  while (start <= args.size()) {
    if (const ErrorCode e = checkpoint(exec); e != ErrorCode::Ok) return e;
    const size_t comma = args.find(',', start);
    const std::string_view raw =
        (comma == std::string_view::npos)
            ? args.substr(start)
            : args.substr(start, comma - start);
    const std::string_view item = trim_ascii(raw);
    if (!item.empty()) {
      const size_t eq = item.find('=');
      if (eq == std::string_view::npos) return ErrorCode::InvalidQuery;
      const std::string_view key = trim_ascii(item.substr(0, eq));
      const std::string_view value = trim_ascii(item.substr(eq + 1));
      if (key.empty()) return ErrorCode::InvalidQuery;

      CheckItem parsed;
      parsed.key.assign(key);
      parsed.raw_value.assign(value);
      if (key == "min_words") parsed.kind = CheckItem::Kind::MinWords;
      else if (key == "max_words") parsed.kind = CheckItem::Kind::MaxWords;
      else if (key == "exact_words") parsed.kind = CheckItem::Kind::ExactWords;
      else if (key == "min_chars") parsed.kind = CheckItem::Kind::MinChars;
      else if (key == "max_chars") parsed.kind = CheckItem::Kind::MaxChars;
      else if (key == "min_sentences") parsed.kind = CheckItem::Kind::MinSentences;
      else if (key == "max_sentences") parsed.kind = CheckItem::Kind::MaxSentences;
      else if (key == "exact_sentences") parsed.kind = CheckItem::Kind::ExactSentences;
      else if (key == "min_paragraphs") parsed.kind = CheckItem::Kind::MinParagraphs;
      else if (key == "max_paragraphs") parsed.kind = CheckItem::Kind::MaxParagraphs;
      else if (key == "exact_paragraphs") parsed.kind = CheckItem::Kind::ExactParagraphs;
      else if (key == "no_commas") parsed.kind = CheckItem::Kind::NoCommas;
      else if (key == "all_caps") parsed.kind = CheckItem::Kind::AllCaps;
      else if (key == "all_lower") parsed.kind = CheckItem::Kind::AllLower;
      else if (key == "json") parsed.kind = CheckItem::Kind::Json;
      else if (key == "starts_with") parsed.kind = CheckItem::Kind::StartsWith;
      else if (key == "ends_with") parsed.kind = CheckItem::Kind::EndsWith;
      else if (key == "must_include") parsed.kind = CheckItem::Kind::MustInclude;
      else if (key == "forbid") parsed.kind = CheckItem::Kind::Forbid;
      else if (key == "min_bullets") parsed.kind = CheckItem::Kind::MinBullets;
      else if (key == "exact_bullets") parsed.kind = CheckItem::Kind::ExactBullets;
      else return ErrorCode::InvalidQuery;

      switch (parsed.kind) {
        case CheckItem::Kind::StartsWith:
        case CheckItem::Kind::EndsWith:
          parsed.raw_value = std::string(value);
          break;
        case CheckItem::Kind::MustInclude:
        case CheckItem::Kind::Forbid:
          parsed.list = split_pipe(value);
          if (parsed.list.empty()) return ErrorCode::InvalidQuery;
          break;
        case CheckItem::Kind::NoCommas:
        case CheckItem::Kind::AllCaps:
        case CheckItem::Kind::AllLower:
        case CheckItem::Kind::Json:
          if (!parse_bool01(value, parsed.enabled)) {
            return ErrorCode::InvalidQuery;
          }
          break;
        default:
          if (!parse_u64_strict(value, parsed.number)) {
            return ErrorCode::InvalidQuery;
          }
          break;
      }
      out.items.push_back(std::move(parsed));
    }
    if (comma == std::string_view::npos) break;
    start = comma + 1;
  }
  return ErrorCode::Ok;
}

ErrorCode run_check(const CheckSpec& spec, std::string_view payload,
                    size_t max_json_depth, Exec& exec, std::string& out) {
  TextStats stats;
  const ErrorCode analyzed = analyze_text(payload, exec, stats);
  if (analyzed != ErrorCode::Ok) return analyzed;

  std::vector<std::string> failures;
  bool json_valid = false;
  bool json_checked = false;

  auto need_json = [&]() -> ErrorCode {
    if (json_checked) return ErrorCode::Ok;
    json_checked = true;
    JsonValue parsed_json;
    JsonError err = json_parse(payload, max_json_depth, exec, parsed_json);
    if (err.code != ErrorCode::Ok) return err.code;
    json_valid = err.ok;
    return ErrorCode::Ok;
  };

  for (const CheckItem& item : spec.items) {
    if (const ErrorCode e = checkpoint(exec); e != ErrorCode::Ok) return e;
    switch (item.kind) {
      case CheckItem::Kind::MinWords:
        if (stats.words < item.number) {
          failures.push_back(failure(item.key, stats.words, item.number));
        }
        break;
      case CheckItem::Kind::MaxWords:
        if (stats.words > item.number) {
          failures.push_back(failure(item.key, stats.words, item.number));
        }
        break;
      case CheckItem::Kind::ExactWords:
        if (stats.words != item.number) {
          failures.push_back(failure(item.key, stats.words, item.number));
        }
        break;
      case CheckItem::Kind::MinChars:
        if (stats.chars < item.number) {
          failures.push_back(failure(item.key, stats.chars, item.number));
        }
        break;
      case CheckItem::Kind::MaxChars:
        if (stats.chars > item.number) {
          failures.push_back(failure(item.key, stats.chars, item.number));
        }
        break;
      case CheckItem::Kind::MinSentences:
        if (stats.sentences < item.number) {
          failures.push_back(failure(item.key, stats.sentences, item.number));
        }
        break;
      case CheckItem::Kind::MaxSentences:
        if (stats.sentences > item.number) {
          failures.push_back(failure(item.key, stats.sentences, item.number));
        }
        break;
      case CheckItem::Kind::ExactSentences:
        if (stats.sentences != item.number) {
          failures.push_back(failure(item.key, stats.sentences, item.number));
        }
        break;
      case CheckItem::Kind::MinParagraphs:
        if (stats.paragraphs < item.number) {
          failures.push_back(failure(item.key, stats.paragraphs, item.number));
        }
        break;
      case CheckItem::Kind::MaxParagraphs:
        if (stats.paragraphs > item.number) {
          failures.push_back(failure(item.key, stats.paragraphs, item.number));
        }
        break;
      case CheckItem::Kind::ExactParagraphs:
        if (stats.paragraphs != item.number) {
          failures.push_back(failure(item.key, stats.paragraphs, item.number));
        }
        break;
      case CheckItem::Kind::NoCommas:
        if (item.enabled && stats.commas != 0) {
          failures.push_back(failure(item.key, stats.commas, 0));
        }
        break;
      case CheckItem::Kind::AllCaps:
        if (item.enabled) {
          bool ok = stats.words != 0;
          for (size_t i = 0; i < payload.size() && ok; ++i) {
            if ((i & 0x3FFu) == 0) {
              if (const ErrorCode e = checkpoint(exec); e != ErrorCode::Ok) {
                return e;
              }
            }
            const unsigned char c = static_cast<unsigned char>(payload[i]);
            if (c >= 'a' && c <= 'z') ok = false;
          }
          if (!ok) {
            failures.push_back(failure_text(item.key, "not all caps", "all caps"));
          }
        }
        break;
      case CheckItem::Kind::AllLower:
        if (item.enabled) {
          bool ok = stats.words != 0;
          for (size_t i = 0; i < payload.size() && ok; ++i) {
            if ((i & 0x3FFu) == 0) {
              if (const ErrorCode e = checkpoint(exec); e != ErrorCode::Ok) {
                return e;
              }
            }
            const unsigned char c = static_cast<unsigned char>(payload[i]);
            if (c >= 'A' && c <= 'Z') ok = false;
          }
          if (!ok) {
            failures.push_back(failure_text(item.key, "not all lower", "all lower"));
          }
        }
        break;
      case CheckItem::Kind::Json: {
        if (const ErrorCode e = need_json(); e != ErrorCode::Ok) return e;
        if (item.enabled != json_valid) {
          failures.push_back(failure_text(item.key,
                                          json_valid ? "valid" : "invalid",
                                          item.enabled ? "valid" : "invalid"));
        }
        break;
      }
      case CheckItem::Kind::StartsWith:
        if (!starts_with(payload, item.raw_value)) {
          failures.push_back(failure_text(item.key, "missing prefix",
                                          item.raw_value));
        }
        break;
      case CheckItem::Kind::EndsWith:
        if (!ends_with(payload, item.raw_value)) {
          failures.push_back(failure_text(item.key, "missing suffix",
                                          item.raw_value));
        }
        break;
      case CheckItem::Kind::MustInclude:
        for (const std::string& needle : item.list) {
          if (const ErrorCode e = checkpoint(exec); e != ErrorCode::Ok) return e;
          bool present = false;
          if (const ErrorCode e = contains_ci(payload, needle, exec, present);
              e != ErrorCode::Ok) {
            return e;
          }
          if (!present) {
            failures.push_back(failure_text(item.key, "missing " + needle,
                                            "include " + needle));
          }
        }
        break;
      case CheckItem::Kind::Forbid:
        for (const std::string& needle : item.list) {
          if (const ErrorCode e = checkpoint(exec); e != ErrorCode::Ok) return e;
          bool present = false;
          if (const ErrorCode e = contains_cs(payload, needle, exec, present);
              e != ErrorCode::Ok) {
            return e;
          }
          if (present) {
            failures.push_back(failure_text(item.key, "found " + needle,
                                            "absent " + needle));
          }
        }
        break;
      case CheckItem::Kind::MinBullets: {
        uint64_t bullets = 0;
        if (const ErrorCode e = count_bullets(payload, exec, bullets);
            e != ErrorCode::Ok) {
          return e;
        }
        if (bullets < item.number) {
          failures.push_back(failure(item.key, bullets, item.number));
        }
        break;
      }
      case CheckItem::Kind::ExactBullets: {
        uint64_t bullets = 0;
        if (const ErrorCode e = count_bullets(payload, exec, bullets);
            e != ErrorCode::Ok) {
          return e;
        }
        if (bullets != item.number) {
          failures.push_back(failure(item.key, bullets, item.number));
        }
        break;
      }
    }
  }

  if (failures.empty()) {
    out = "PASS";
    return ErrorCode::Ok;
  }
  out = "FAIL: ";
  for (size_t i = 0; i < failures.size(); ++i) {
    if (i != 0) out.append("; ");
    out.append(failures[i]);
  }
  return ErrorCode::Ok;
}

} // namespace text_detail
} // namespace coproc