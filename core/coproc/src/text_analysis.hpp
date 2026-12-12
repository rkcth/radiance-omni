// coproc_proto — deterministic text metrics + constraint checking.
// SPDX-License-Identifier: Apache-2.0
#ifndef COPROC_TEXT_ANALYSIS_HPP
#define COPROC_TEXT_ANALYSIS_HPP

#include <coproc/types.hpp>
#include "text_internal.hpp"
#include "text_json.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace coproc {
namespace text_detail {

struct TextStats {
  uint64_t chars = 0;
  uint64_t bytes = 0;
  uint64_t words = 0;
  uint64_t sentences = 0;
  uint64_t paragraphs = 0;
  uint64_t lines = 0;
  uint64_t upper_words = 0;
  uint64_t lower_words = 0;
  uint64_t commas = 0;
};

// Full-pass metrics. Requires strict UTF-8; returns InvalidQuery on malformed
// input and cancellation/budget errors from `exec`.
ErrorCode analyze_text(std::string_view payload, Exec& exec, TextStats& out);

struct CheckItem {
  enum class Kind : uint8_t {
    MinWords,
    MaxWords,
    ExactWords,
    MinChars,
    MaxChars,
    MinSentences,
    MaxSentences,
    ExactSentences,
    MinParagraphs,
    MaxParagraphs,
    ExactParagraphs,
    NoCommas,
    AllCaps,
    AllLower,
    Json,
    StartsWith,
    EndsWith,
    MustInclude,
    Forbid,
    MinBullets,
    ExactBullets,
  };

  Kind kind = Kind::MinWords;
  std::string key;
  std::string raw_value;
  uint64_t number = 0;
  bool enabled = true;
  std::vector<std::string> list;
};

struct CheckSpec {
  std::vector<CheckItem> items;
};

ErrorCode parse_check_spec(std::string_view args, Exec& exec, CheckSpec& out);

// Returns "PASS" or "FAIL: ..." (never throws).
ErrorCode run_check(const CheckSpec& spec, std::string_view payload,
                    size_t max_json_depth, Exec& exec, std::string& out);

std::string stats_line(const TextStats& stats);

ErrorCode count_bullets(std::string_view payload, Exec& exec,
                        uint64_t& count);

} // namespace text_detail
} // namespace coproc

#endif // COPROC_TEXT_ANALYSIS_HPP