// coproc_proto — strict bounded JSON parser for the <text> co-processor.
// SPDX-License-Identifier: Apache-2.0
#ifndef COPROC_TEXT_JSON_HPP
#define COPROC_TEXT_JSON_HPP

#include <coproc/types.hpp>
#include "text_internal.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace coproc {
namespace text_detail {

struct JsonValue {
  enum class Kind : uint8_t { Null, Bool, Number, String, Array, Object };

  Kind kind = Kind::Null;
  bool boolean = false;
  std::string text; // number lexeme or decoded string value
  std::vector<JsonValue> elements;                  // array
  std::vector<std::pair<std::string, JsonValue>> members; // object
};

struct JsonError {
  bool ok = true;
  ErrorCode code = ErrorCode::Ok; // non-Ok for cancel/budget/deadline aborts
  size_t byte = 0;
  std::string reason;
};

// Strict RFC-8259 parse. `max_depth` counts container nesting (root container
// is depth 1). Never throws; all loops are bounded by `exec`.
JsonError json_parse(std::string_view input, size_t max_depth, Exec& exec,
                     JsonValue& out);

// Compact deterministic serialization (decoded strings re-escaped canonically).
std::string json_serialize(const JsonValue& value);

// Canonical JSON string escaping including surrounding quotes.
void json_escape_into(std::string& out, std::string_view utf8);

// Budget-checked variant: returns Cancelled/Timeout on interruption.
ErrorCode json_escape_into_checked(std::string& out, std::string_view utf8,
                                   Exec& exec);

// True iff `s` is a syntactically valid JSON number (RFC 8259 grammar).
bool is_json_number(std::string_view s) noexcept;

} // namespace text_detail
} // namespace coproc

#endif // COPROC_TEXT_JSON_HPP