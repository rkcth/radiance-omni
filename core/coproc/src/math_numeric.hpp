// coproc_proto — Co-Processor #2: exact scalar numeric expressions.
// SPDX-License-Identifier: Apache-2.0
#ifndef COPROC_MATH_NUMERIC_HPP
#define COPROC_MATH_NUMERIC_HPP

#include "math_bigint.hpp"

#include <string>
#include <string_view>

namespace coproc::math {

class NotNumeric : public std::exception {
public:
  const char* what() const noexcept override { return "not numeric"; }
};

// Evaluates an exact integer/rational expression. Returns false only when the
// expression contains a free symbol (caller should treat it as CAS syntax);
// malformed/unsupported numeric syntax throws MathAbort(InvalidQuery).
bool eval_numeric_expr(std::string_view text, BigRat& out);

std::string format_numeric(const BigRat& value);

} // namespace coproc::math

#endif // COPROC_MATH_NUMERIC_HPP