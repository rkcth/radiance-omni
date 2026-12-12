// coproc_proto — Co-Processor #2: dimensional quantities + unit conversion.
// SPDX-License-Identifier: Apache-2.0
#include "math_units.hpp"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <string>
#include <vector>

namespace coproc::math {
namespace {

constexpr int8_t kM = 0, kKg = 1, kS = 2, kA = 3, kK = 4, kMol = 5, kCd = 6,
                 kInfo = 7;

Dimension dim(std::initializer_list<std::pair<int8_t, int8_t>> terms) {
  Dimension d;
  for (const auto& [i, v] : terms) d.e[static_cast<size_t>(i)] = v;
  return d;
}

UnitScale scale(int64_t num, int64_t den = 1, int pi_exp = 0) {
  return UnitScale{BigRat(BigInt(num), BigInt(den)), pi_exp};
}

UnitScale scale_rat(const BigRat& f, int pi_exp = 0) {
  UnitScale s;
  s.factor = f;
  s.pi_exp = pi_exp;
  return s;
}

const std::vector<UnitDef>& table() {
  static const std::vector<UnitDef> units = [] {
    std::vector<UnitDef> u;
    auto add = [&u](const char* sym, Dimension d, UnitScale s) {
      u.push_back(UnitDef{sym, d, s});
    };
    const Dimension length = dim({{kM, 1}});
    const Dimension mass = dim({{kKg, 1}});
    const Dimension time = dim({{kS, 1}});
    const Dimension current = dim({{kA, 1}});
    const Dimension temp = dim({{kK, 1}});
    const Dimension amount = dim({{kMol, 1}});
    const Dimension lum = dim({{kCd, 1}});
    const Dimension info = dim({{kInfo, 1}});
    const Dimension none{};

    add("m", length, scale(1));
    add("mm", length, scale(1, 1000));
    add("cm", length, scale(1, 100));
    add("km", length, scale(1000));
    add("in", length, scale(127, 5000));
    add("ft", length, scale(381, 1250));
    add("mi", length, scale(201168, 125));
    add("g", mass, scale(1, 1000));
    add("kg", mass, scale(1));
    add("lb", mass, scale(45359237, 100000000));
    add("s", time, scale(1));
    add("min", time, scale(60));
    add("h", time, scale(3600));
    add("day", time, scale(86400));
    add("A", current, scale(1));
    add("K", temp, scale(1));
    add("mol", amount, scale(1));
    add("cd", lum, scale(1));
    add("Hz", dim({{kS, -1}}), scale(1));
    add("kHz", dim({{kS, -1}}), scale(1000));
    add("MHz", dim({{kS, -1}}), scale(1000000));
    add("GHz", dim({{kS, -1}}), scale(1000000000));
    add("rad", none, scale(1));
    add("deg", none, scale(1, 180, 1));
    add("N", dim({{kM, 1}, {kKg, 1}, {kS, -2}}), scale(1));
    add("kN", dim({{kM, 1}, {kKg, 1}, {kS, -2}}), scale(1000));
    add("J", dim({{kM, 2}, {kKg, 1}, {kS, -2}}), scale(1));
    add("kJ", dim({{kM, 2}, {kKg, 1}, {kS, -2}}), scale(1000));
    add("W", dim({{kM, 2}, {kKg, 1}, {kS, -3}}), scale(1));
    add("kW", dim({{kM, 2}, {kKg, 1}, {kS, -3}}), scale(1000));
    add("V", dim({{kM, 2}, {kKg, 1}, {kS, -3}, {kA, -1}}), scale(1));
    add("ohm", dim({{kM, 2}, {kKg, 1}, {kS, -3}, {kA, -2}}), scale(1));
    add("Pa", dim({{kM, -1}, {kKg, 1}, {kS, -2}}), scale(1));
    add("kPa", dim({{kM, -1}, {kKg, 1}, {kS, -2}}), scale(1000));
    add("MPa", dim({{kM, -1}, {kKg, 1}, {kS, -2}}), scale(1000000));
    add("bar", dim({{kM, -1}, {kKg, 1}, {kS, -2}}), scale(100000));
    add("B", info, scale(1));
    add("KiB", info, scale(1024));
    const BigRat kib(1024);
    add("MiB", info, scale_rat(kib.pow(2)));
    add("GiB", info, scale_rat(kib.pow(3)));
    add("TiB", info, scale_rat(kib.pow(4)));
    add("KB", info, scale(1000));
    add("MB", info, scale(1000000));
    add("GB", info, scale(1000000000));
    add("TB", info, scale(1000000000000LL));

    const BigRat lbf = BigRat(BigInt(45359237), BigInt(100000000)) *
                       BigRat(BigInt(980665), BigInt(100000));
    add("lbf", dim({{kM, 1}, {kKg, 1}, {kS, -2}}), scale_rat(lbf));
    const BigRat psi = lbf /
        (BigRat(BigInt(127), BigInt(5000)) * BigRat(BigInt(127), BigInt(5000)));
    add("psi", dim({{kM, -1}, {kKg, 1}, {kS, -2}}), scale_rat(psi));
    return u;
  }();
  return units;
}

struct Lexer {
  std::string_view s;
  size_t pos = 0;
  enum class Kind { End, Num, Ident, Op, LParen, RParen };
  Kind kind = Kind::End;
  std::string_view text;
  char op = 0;

  void next() {
    while (pos < s.size() &&
           std::isspace(static_cast<unsigned char>(s[pos]))) ++pos;
    if (pos >= s.size()) {
      kind = Kind::End;
      text = {};
      return;
    }
    const char c = s[pos];
    if (c == '(' || c == ')') {
      kind = c == '(' ? Kind::LParen : Kind::RParen;
      text = s.substr(pos, 1);
      ++pos;
      return;
    }
    if (c == '+' || c == '-' || c == '*' || c == '/' || c == '^') {
      kind = Kind::Op;
      op = c;
      text = s.substr(pos, 1);
      ++pos;
      return;
    }
    if (std::isdigit(static_cast<unsigned char>(c)) || c == '.') {
      const size_t start = pos;
      bool dot = false;
      while (pos < s.size()) {
        const char d = s[pos];
        if (std::isdigit(static_cast<unsigned char>(d))) {
          ++pos;
        } else if (d == '.' && !dot) {
          dot = true;
          ++pos;
        } else {
          break;
        }
      }
      if (pos < s.size() && (s[pos] == 'e' || s[pos] == 'E')) {
        const size_t save = pos++;
        if (pos < s.size() && (s[pos] == '+' || s[pos] == '-')) ++pos;
        const size_t digits = pos;
        while (pos < s.size() &&
               std::isdigit(static_cast<unsigned char>(s[pos]))) ++pos;
        if (digits == pos) pos = save;
      }
      kind = Kind::Num;
      text = s.substr(start, pos - start);
      return;
    }
    if (std::isalpha(static_cast<unsigned char>(c)) || c == '_') {
      const size_t start = pos;
      while (pos < s.size()) {
        const char d = s[pos];
        if (std::isalnum(static_cast<unsigned char>(d)) || d == '_') {
          ++pos;
        } else {
          break;
        }
      }
      kind = Kind::Ident;
      text = s.substr(start, pos - start);
      return;
    }
    kind = Kind::Op;
    op = c;
    text = s.substr(pos, 1);
    ++pos;
  }
};

BigRat parse_number(std::string_view s) {
  if (s.empty()) math_fail(ErrorCode::InvalidQuery);
  size_t i = 0;
  BigInt integer;
  bool has = false;
  while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) {
    has = true;
    ++i;
  }
  integer = has ? BigInt::from_dec(s.substr(0, i)) : BigInt();
  BigInt frac;
  size_t frac_digits = 0;
  if (i < s.size() && s[i] == '.') {
    ++i;
    const size_t start = i;
    while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) ++i;
    frac_digits = i - start;
    frac = frac_digits ? BigInt::from_dec(s.substr(start, frac_digits)) : BigInt();
    has = has || frac_digits > 0;
  }
  if (!has) math_fail(ErrorCode::InvalidQuery);
  int64_t exp = 0;
  if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
    ++i;
    bool neg = false;
    if (i < s.size() && (s[i] == '+' || s[i] == '-')) neg = s[i++] == '-';
    if (i >= s.size() ||
        !std::isdigit(static_cast<unsigned char>(s[i]))) {
      math_fail(ErrorCode::InvalidQuery);
    }
    while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) {
      if (exp > 100000) math_fail(ErrorCode::LimitExceeded);
      exp = exp * 10 + (s[i++] - '0');
    }
    if (neg) exp = -exp;
  }
  if (i != s.size()) math_fail(ErrorCode::InvalidQuery);
  BigRat value(integer);
  if (frac_digits) {
    BigRat f(frac, BigInt(10).pow(static_cast<uint64_t>(frac_digits)));
    value = value + f;
  }
  if (exp > 0) value = value * BigRat(BigInt(10).pow(static_cast<uint64_t>(exp)));
  if (exp < 0) {
    if (exp < -100000) math_fail(ErrorCode::LimitExceeded);
    value = value / BigRat(BigInt(10).pow(static_cast<uint64_t>(-exp)));
  }
  return value;
}

Quantity make_quantity(const BigRat& value, const UnitDef& u) {
  Quantity q;
  q.value = value;
  q.dim = u.dim;
  q.scale = u.scale;
  return q;
}

// Normalize a quantity to SI base units; representation for pi factors stays
// (value, pi_exp) where value is rational.
std::pair<BigRat, int> to_si(const Quantity& q) {
  return {q.value * q.scale.factor, q.scale.pi_exp};
}

class Parser {
public:
  explicit Parser(std::string_view s) { lex_.s = s; lex_.next(); }

  Quantity parse() {
    Quantity q = add();
    if (lex_.kind != Lexer::Kind::End) math_fail(ErrorCode::InvalidQuery);
    return q;
  }

private:
  Lexer lex_;
  int depth_ = 0;

  Quantity add() {
    Quantity a = mul();
    for (;;) {
      if (lex_.kind == Lexer::Kind::Op && (lex_.op == '+' || lex_.op == '-')) {
        const char op = lex_.op;
        lex_.next();
        Quantity b = mul();
        if (!(a.dim == b.dim)) math_fail(ErrorCode::InvalidQuery);
        auto [av, ap] = to_si(a);
        auto [bv, bp] = to_si(b);
        if (ap != bp) math_fail(ErrorCode::InvalidQuery);
        Quantity r;
        r.dim = a.dim;
        r.scale.pi_exp = ap;
        r.value = op == '+' ? av + bv : av - bv;
        a = r;
      } else {
        return a;
      }
    }
  }

  bool starts_primary() const {
    return lex_.kind == Lexer::Kind::Num || lex_.kind == Lexer::Kind::Ident ||
           lex_.kind == Lexer::Kind::LParen;
  }

  // Implicit multiplication binds tighter than explicit * and /, so a
  // quantity such as "18.5 N*m / 12 mm" is (18.5*N*m)/(12*mm) rather than
  // ((18.5*N*m)/12)*mm.  This is the usual scientific-notation convention.
  Quantity implicit_mul() {
    Quantity a = unary();
    while (starts_primary()) {
      Quantity b = unary();
      Quantity r;
      r.dim = a.dim;
      for (size_t i = 0; i < r.dim.e.size(); ++i) r.dim.e[i] += b.dim.e[i];
      r.scale.factor = a.scale.factor * b.scale.factor;
      r.scale.pi_exp = a.scale.pi_exp + b.scale.pi_exp;
      r.value = a.value * b.value;
      a = r;
    }
    return a;
  }

  Quantity mul() {
    Quantity a = implicit_mul();
    for (;;) {
      if (lex_.kind != Lexer::Kind::Op ||
          (lex_.op != '*' && lex_.op != '/')) {
        return a;
      }
      const char op = lex_.op;
      lex_.next();
      Quantity b = implicit_mul();
      if (op == '*') {
        Quantity r;
        r.dim = a.dim;
        for (size_t i = 0; i < r.dim.e.size(); ++i) r.dim.e[i] += b.dim.e[i];
        r.scale.factor = a.scale.factor * b.scale.factor;
        r.scale.pi_exp = a.scale.pi_exp + b.scale.pi_exp;
        r.value = a.value * b.value;
        a = r;
      } else {
        if (b.value.is_zero()) math_fail(ErrorCode::InvalidQuery);
        Quantity r;
        r.dim = a.dim;
        for (size_t i = 0; i < r.dim.e.size(); ++i) r.dim.e[i] -= b.dim.e[i];
        r.scale.factor = a.scale.factor / b.scale.factor;
        r.scale.pi_exp = a.scale.pi_exp - b.scale.pi_exp;
        r.value = a.value / b.value;
        a = r;
      }
    }
  }

  Quantity unary() {
    if (lex_.kind == Lexer::Kind::Op && (lex_.op == '+' || lex_.op == '-')) {
      const char op = lex_.op;
      lex_.next();
      Quantity a = unary();
      if (op == '-') a.value = -a.value;
      return a;
    }
    return power();
  }

  Quantity power() {
    Quantity base = primary();
    if (lex_.kind != Lexer::Kind::Op || lex_.op != '^') return base;
    lex_.next();
    Quantity e = unary();
    if (!e.dim.e.empty() && std::any_of(e.dim.e.begin(), e.dim.e.end(),
                                        [](int8_t v) { return v != 0; })) {
      math_fail(ErrorCode::InvalidQuery);
    }
    auto [ev, ep] = to_si(e);
    if (ep != 0 || !ev.is_integer()) math_fail(ErrorCode::InvalidQuery);
    if (ev.num().bit_length() > 31) math_fail(ErrorCode::LimitExceeded);
    const int64_t n = static_cast<int64_t>(ev.num().to_u64());
    if (n < -1024 || n > 1024) math_fail(ErrorCode::LimitExceeded);
    Quantity r;
    r.value = base.value.pow(n);
    r.scale.factor = base.scale.factor.pow(n);
    r.scale.pi_exp = base.scale.pi_exp * static_cast<int>(n);
    for (size_t i = 0; i < r.dim.e.size(); ++i) {
      r.dim.e[i] = static_cast<int8_t>(base.dim.e[i] * n);
    }
    return r;
  }

  Quantity primary() {
    if (++depth_ > 64) math_fail(ErrorCode::LimitExceeded);
    Quantity q;
    if (lex_.kind == Lexer::Kind::Num) {
      q.value = parse_number(lex_.text);
      lex_.next();
    } else if (lex_.kind == Lexer::Kind::Ident) {
      const UnitDef* u = find_unit(lex_.text);
      if (!u) math_fail(ErrorCode::InvalidQuery);
      q = make_quantity(BigRat(1), *u);
      lex_.next();
    } else if (lex_.kind == Lexer::Kind::LParen) {
      lex_.next();
      q = add();
      if (lex_.kind != Lexer::Kind::RParen) math_fail(ErrorCode::InvalidQuery);
      lex_.next();
    } else {
      math_fail(ErrorCode::InvalidQuery);
    }
    --depth_;
    return q;
  }
};

} // namespace

namespace {

std::string trim_copy(std::string_view s) {
  size_t b = 0, e = s.size();
  while (b < e && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
  while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
  return std::string(s.substr(b, e - b));
}

} // namespace

const UnitDef* find_unit(std::string_view symbol) {
  for (const UnitDef& u : table()) {
    if (u.symbol == symbol) return &u;
  }
  return nullptr;
}

bool is_unit_symbol(std::string_view symbol) { return find_unit(symbol) != nullptr; }

Quantity parse_quantity(std::string_view text) {
  const std::string trimmed = trim_copy(text);
  if (trimmed.empty()) math_fail(ErrorCode::InvalidQuery);
  return Parser(trimmed).parse();
}

std::string format_number(const BigRat& value) {
  if (value.is_integer()) return value.num().str();
  const BigInt& den = value.den();
  if (den.bit_length() <= 63) {
    uint64_t d = den.to_u64();
    size_t twos = 0, fives = 0;
    while (d % 2 == 0) { d /= 2; ++twos; }
    while (d % 5 == 0) { d /= 5; ++fives; }
    if (d == 1) {
      const size_t places = std::max(twos, fives);
      if (places <= 1024) {
        BigInt num = value.num();
        const bool neg = num.negative();
        if (neg) num = -num;
        BigInt scale = BigInt(2).pow(places) * BigInt(5).pow(places);
        BigInt scaled = (num * scale) / den;
        std::string digits = scaled.str();
        if (digits.size() <= places) digits.insert(0, places + 1 - digits.size(), '0');
        std::string out = neg ? "-" : "";
        out += digits.substr(0, digits.size() - places);
        out.push_back('.');
        out += digits.substr(digits.size() - places);
        while (out.size() > 2 && out.back() == '0') out.pop_back();
        if (out.back() == '.') out.pop_back();
        return out;
      }
    }
  }
  return value.str();
}

} // namespace coproc::math
