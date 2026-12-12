// coproc_proto — Co-Processor #2: `<expr> to <unit>` conversion entry points.
// SPDX-License-Identifier: Apache-2.0
#include "math_units.hpp"

#include <cctype>
#include <string>
#include <string_view>

namespace coproc::math {
namespace {

size_t find_to_keyword(std::string_view s) {
  int depth = 0;
  for (size_t i = 0; i < s.size(); ++i) {
    const char c = s[i];
    if (c == '(') ++depth;
    else if (c == ')') --depth;
    else if (depth == 0 && c == 't' && i + 2 <= s.size() &&
             s.substr(i, 2) == "to" &&
             (i == 0 || std::isspace(static_cast<unsigned char>(s[i - 1]))) &&
             (i + 2 == s.size() ||
              std::isspace(static_cast<unsigned char>(s[i + 2])))) {
      return i;
    }
  }
  return std::string_view::npos;
}

std::string trim_copy(std::string_view s) {
  size_t b = 0, e = s.size();
  while (b < e && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
  while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
  return std::string(s.substr(b, e - b));
}

} // namespace

std::string convert_units(std::string_view from_text, std::string_view to_text) {
  const std::string from = trim_copy(from_text);
  const std::string to = trim_copy(to_text);
  if (from.empty() || to.empty()) math_fail(ErrorCode::InvalidQuery);
  const Quantity src = parse_quantity(from);
  const Quantity dst = parse_quantity(to);
  if (!(src.dim == dst.dim)) math_fail(ErrorCode::InvalidQuery);
  const auto [sv, sp] = std::pair{src.value * src.scale.factor, src.scale.pi_exp};
  const auto [dv, dp] = std::pair{dst.value * dst.scale.factor, dst.scale.pi_exp};
  if (sp != dp) math_fail(ErrorCode::InvalidQuery);
  if (dv.is_zero()) math_fail(ErrorCode::InvalidQuery);
  return format_number(sv / dv) + " " + to;
}

std::string convert_units_query(std::string_view text) {
  const size_t at = find_to_keyword(text);
  if (at == std::string_view::npos) math_fail(ErrorCode::InvalidQuery);
  return convert_units(text.substr(0, at), text.substr(at + 2));
}

} // namespace coproc::math
