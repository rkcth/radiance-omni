// coproc_proto — Co-Processor #2: dimensional quantities + unit conversion.
// SPDX-License-Identifier: Apache-2.0
#ifndef COPROC_MATH_UNITS_HPP
#define COPROC_MATH_UNITS_HPP

#include "math_bigint.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <string_view>

namespace coproc::math {

// Seven SI base dimensions plus an auxiliary information dimension (index 7)
// so byte-valued units can never silently convert to physical quantities.
struct Dimension {
  std::array<int8_t, 8> e{};
  bool operator==(const Dimension& o) const noexcept { return e == o.e; }
};

// scale = factor * pi^pi_exp in SI base units.
struct UnitScale {
  BigRat factor = BigRat(1);
  int pi_exp = 0;
};

struct UnitDef {
  std::string symbol;
  Dimension dim;
  UnitScale scale;
};

struct Quantity {
  BigRat value; // numeric multiplier of `scale`
  Dimension dim;
  UnitScale scale;
};

const UnitDef* find_unit(std::string_view symbol);
bool is_unit_symbol(std::string_view symbol);

// Parses a number/unit expression (unit names, + - * / ^ parentheses and
// implicit multiplication such as "5 kg", "5kg", "kg*m/s^2").
Quantity parse_quantity(std::string_view text);

// Formats the exact rational using integer/finite-decimal/fraction notation.
std::string format_number(const BigRat& value);

// Converts `from` into the unit expression `to_text`. Throws MathAbort on a
// dimension mismatch (InvalidQuery) or malformed unit syntax.
std::string convert_units(std::string_view from_text, std::string_view to_text);
std::string convert_units_query(std::string_view text);

} // namespace coproc::math

#endif // COPROC_MATH_UNITS_HPP