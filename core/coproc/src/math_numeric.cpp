// coproc_proto — Co-Processor #2: exact scalar numeric expressions.
// SPDX-License-Identifier: Apache-2.0
#include "math_numeric.hpp"

#include "math_cas.hpp"
#include "math_units.hpp"

#include <cctype>
#include <cmath>
#include <string>
#include <string_view>

namespace coproc::math {
namespace {

class NumericParser {
public:
  explicit NumericParser(std::string_view s) : s_(s) { next(); }

  BigRat parse(bool& numeric) {
    numeric = true;
    BigRat v = add(numeric);
    skip();
    if (pos_ != s_.size()) {
      if (!numeric) return BigRat(0);
      math_fail(ErrorCode::InvalidQuery);
    }
    return v;
  }

private:
  std::string_view s_;
  size_t pos_ = 0;
  enum class K { End, Num, Ident, Op, LP, RP, Comma } kind_ = K::End;
  std::string_view text_;
  char op_ = 0;
  int depth_ = 0;

  void next() {
    skip();
    if (pos_ >= s_.size()) { kind_ = K::End; text_ = {}; return; }
    const char c = s_[pos_];
    if (c == '(') { kind_ = K::LP; text_ = s_.substr(pos_++, 1); return; }
    if (c == ')') { kind_ = K::RP; text_ = s_.substr(pos_++, 1); return; }
    if (c == ',') { kind_ = K::Comma; text_ = s_.substr(pos_++, 1); return; }
    if (c == '*' && pos_ + 1 < s_.size() && s_[pos_ + 1] == '*') {
      kind_ = K::Op; op_ = '^'; text_ = s_.substr(pos_, 2); pos_ += 2; return;
    }
    if (c == '+' || c == '-' || c == '*' || c == '/' || c == '%' || c == '^' || c == '!') {
      kind_ = K::Op; op_ = c; text_ = s_.substr(pos_++, 1); return;
    }
    if (c == '0' && pos_ + 2 < s_.size() &&
        (s_[pos_ + 1] == 'x' || s_[pos_ + 1] == 'X' ||
         s_[pos_ + 1] == 'b' || s_[pos_ + 1] == 'B' ||
         s_[pos_ + 1] == 'o' || s_[pos_ + 1] == 'O')) {
      const size_t start = pos_;
      const char pfx = static_cast<char>(std::tolower(static_cast<unsigned char>(s_[pos_ + 1])));
      pos_ += 2;
      const size_t dstart = pos_;
      while (pos_ < s_.size()) {
        const unsigned char d = static_cast<unsigned char>(s_[pos_]);
        if (pfx == 'x' && std::isxdigit(d)) ++pos_;
        else if (pfx == 'b' && (d == '0' || d == '1')) ++pos_;
        else if (pfx == 'o' && d >= '0' && d <= '7') ++pos_;
        else break;
      }
      if (pos_ > dstart) {
        kind_ = K::Num;
        text_ = s_.substr(start, pos_ - start);
        return;
      }
      pos_ = start;
    }
    if (std::isdigit(static_cast<unsigned char>(c)) || c == '.') {
      const size_t start = pos_;
      bool dot = false;
      while (pos_ < s_.size()) {
        const char d = s_[pos_];
        if (std::isdigit(static_cast<unsigned char>(d))) ++pos_;
        else if (d == '.' && !dot) { dot = true; ++pos_; }
        else break;
      }
      if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
        const size_t save = pos_++;
        if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
        const size_t digits = pos_;
        while (pos_ < s_.size() &&
               std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        if (digits == pos_) pos_ = save;
      }
      kind_ = K::Num;
      text_ = s_.substr(start, pos_ - start);
      return;
    }
    if (std::isalpha(static_cast<unsigned char>(c)) || c == '_') {
      const size_t start = pos_;
      while (pos_ < s_.size()) {
        const char d = s_[pos_];
        if (std::isalnum(static_cast<unsigned char>(d)) || d == '_') ++pos_;
        else break;
      }
      kind_ = K::Ident;
      text_ = s_.substr(start, pos_ - start);
      return;
    }
    kind_ = K::Op;
    op_ = c;
    text_ = s_.substr(pos_++, 1);
  }

  void skip() {
    while (pos_ < s_.size() &&
           std::isspace(static_cast<unsigned char>(s_[pos_]))) ++pos_;
  }

  BigRat number() {
    const std::string_view t = text_;
    if (t.size() > 2 && t[0] == '0' &&
        (t[1] == 'x' || t[1] == 'X' || t[1] == 'b' || t[1] == 'B' || t[1] == 'o' || t[1] == 'O')) {
      const char pfx = static_cast<char>(std::tolower(static_cast<unsigned char>(t[1])));
      const int base = (pfx == 'x') ? 16 : (pfx == 'b' ? 2 : 8);
      BigInt acc(0);
      const BigInt b(base);
      for (size_t k = 2; k < t.size(); ++k) {
        const char ch = t[k];
        int dig = -1;
        if (ch >= '0' && ch <= '9') dig = ch - '0';
        else if (ch >= 'a' && ch <= 'f') dig = 10 + (ch - 'a');
        else if (ch >= 'A' && ch <= 'F') dig = 10 + (ch - 'A');
        if (dig < 0 || dig >= base) math_fail(ErrorCode::InvalidQuery);
        acc = acc * b + BigInt(dig);
      }
      return BigRat(acc);
    }
    size_t i = 0;
    const size_t is = i;
    while (i < t.size() && std::isdigit(static_cast<unsigned char>(t[i]))) ++i;
    BigInt ip = i > is ? BigInt::from_dec(t.substr(is, i - is)) : BigInt();
    BigInt fp;
    size_t fd = 0;
    if (i < t.size() && t[i] == '.') {
      ++i;
      const size_t fs = i;
      while (i < t.size() && std::isdigit(static_cast<unsigned char>(t[i]))) ++i;
      fd = i - fs;
      fp = fd ? BigInt::from_dec(t.substr(fs, fd)) : BigInt();
    }
    if (i == 0 || (i == is && fd == 0)) math_fail(ErrorCode::InvalidQuery);
    int64_t exp = 0;
    if (i < t.size() && (t[i] == 'e' || t[i] == 'E')) {
      ++i;
      bool neg = false;
      if (i < t.size() && (t[i] == '+' || t[i] == '-')) neg = t[i++] == '-';
      if (i >= t.size() || !std::isdigit(static_cast<unsigned char>(t[i]))) {
        math_fail(ErrorCode::InvalidQuery);
      }
      while (i < t.size() && std::isdigit(static_cast<unsigned char>(t[i]))) {
        if (exp > 100000) math_fail(ErrorCode::LimitExceeded);
        exp = exp * 10 + (t[i++] - '0');
      }
      if (neg) exp = -exp;
    }
    if (i != t.size()) math_fail(ErrorCode::InvalidQuery);
    BigRat v(ip);
    if (fd) v = v + BigRat(fp, BigInt(10).pow(static_cast<uint64_t>(fd)));
    if (exp > 0) v = v * BigRat(BigInt(10).pow(static_cast<uint64_t>(exp)));
    if (exp < 0) {
      if (exp < -100000) math_fail(ErrorCode::LimitExceeded);
      v = v / BigRat(BigInt(10).pow(static_cast<uint64_t>(-exp)));
    }
    return v;
  }

  bool starts_primary() const {
    // Implicit multiplication continues only for a real operand start.
    // '+'/'-' belong to the enclosing add() level; unary() handles signs at
    // the start of an operand. Treating them here would parse "2+3*4" as
    // "2*3*4" and "(x+1)^2" as "(x*(+1))^2".
    return kind_ == K::Num || kind_ == K::Ident || kind_ == K::LP;
  }

  BigRat add(bool& numeric) {
    BigRat a = mul(numeric);
    for (;;) {
      if (kind_ == K::Op && (op_ == '+' || op_ == '-')) {
        const char op = op_;
        next();
        BigRat b = mul(numeric);
        if (!numeric) return BigRat(0);
        a = op == '+' ? a + b : a - b;
      } else return a;
    }
  }

  BigRat mul(bool& numeric) {
    BigRat a = unary(numeric);
    for (;;) {
      char op = 0;
      if (kind_ == K::Op && (op_ == '*' || op_ == '/' || op_ == '%')) {
        op = op_;
        next();
      } else if (starts_primary()) {
        op = '*';
      } else return a;
      BigRat b = unary(numeric);
      if (!numeric) return BigRat(0);
      if (op == '*') a = a * b;
      else {
        if (!b.is_integer() || b.num().is_zero()) {
          if (b.is_zero()) math_fail(ErrorCode::InvalidQuery);
        }
        if (op == '/') a = a / b;
        else {
          if (!a.is_integer() || !b.is_integer() || b.num().is_zero()) {
            math_fail(ErrorCode::InvalidQuery);
          }
          a = BigRat(a.num() % b.num());
        }
      }
    }
  }

  BigRat unary(bool& numeric) {
    if (++depth_ > static_cast<int>(tls_ast_depth_limit())) {
      math_fail(ErrorCode::LimitExceeded);
    }
    BigRat v;
    if (kind_ == K::Op && (op_ == '+' || op_ == '-')) {
      const char op = op_;
      next();
      v = unary(numeric);
      if (op == '-') v = -v;
    } else {
      v = power(numeric);
    }
    --depth_;
    return v;
  }

  BigRat power(bool& numeric) {
    BigRat base = primary(numeric);
    while (kind_ == K::Op && op_ == '!') {
      next();
      if (!numeric) return BigRat(0);
      if (!base.is_integer() || base.negative() || base.num().bit_length() > 63) {
        math_fail(ErrorCode::InvalidQuery);
      }
      const uint64_t n = base.num().to_u64();
      if (n > 100000) math_fail(ErrorCode::LimitExceeded);
      if (n > 4096) {
        const double bits =
            static_cast<double>(n) * std::log2(static_cast<double>(n) / 2.718281828) +
            0.5 * std::log2(static_cast<double>(n) + 1.0);
        if (bits > static_cast<double>(kMaxBigIntBits)) math_fail(ErrorCode::LimitExceeded);
      }
      base = BigRat(BigInt::fact(n));
    }
    if (kind_ == K::Op && op_ == '^') {
      next();
      BigRat exp = unary(numeric);
      if (!numeric) return BigRat(0);
      if (!exp.is_integer()) math_fail(ErrorCode::InvalidQuery);
      if (exp.num().bit_length() > 63) {
        math_fail(ErrorCode::LimitExceeded);
      }
      const bool neg = exp.num().negative();
      const uint64_t mag = exp.num().abs().to_u64();
      if (mag > 1000000) math_fail(ErrorCode::LimitExceeded);
      base = base.pow(neg ? -static_cast<int64_t>(mag)
                          : static_cast<int64_t>(mag));
    }
    return base;
  }

  BigRat primary(bool& numeric) {
    if (kind_ == K::Num) {
      BigRat v = number();
      next();
      return v;
    }
    if (kind_ == K::LP) {
      next();
      BigRat v = add(numeric);
      if (kind_ != K::RP) math_fail(ErrorCode::InvalidQuery);
      next();
      return v;
    }
    if (kind_ == K::Ident) {
      const std::string name(text_);
      next();
      bool is_fn = false;
      if (kind_ == K::LP) {
        is_fn = true;
        next();
      }
      if (name == "pi" && !is_fn) {
        numeric = false; // transcendental constant is CAS-only for exactness
        return BigRat(0);
      }
      if (name == "e" && !is_fn) {
        numeric = false;
        return BigRat(0);
      }
      std::vector<BigRat> args;
      if (is_fn) {
        if (kind_ != K::RP) {
          for (;;) {
            args.push_back(add(numeric));
            if (kind_ != K::Comma) break;
            next();
          }
        }
        if (kind_ != K::RP) math_fail(ErrorCode::InvalidQuery);
        next();
      }
      auto need = [&](size_t n) {
        if (args.size() != n) math_fail(ErrorCode::InvalidQuery);
      };
      if (name == "gcd") {
        need(2);
        if (!args[0].is_integer() || !args[1].is_integer()) {
          math_fail(ErrorCode::InvalidQuery);
        }
        return BigRat(gcd(args[0].num(), args[1].num()));
      }
      if (name == "lcm") {
        need(2);
        if (!args[0].is_integer() || !args[1].is_integer()) {
          math_fail(ErrorCode::InvalidQuery);
        }
        return BigRat(lcm(args[0].num(), args[1].num()));
      }
      if (name == "fact" || name == "factorial") {
        need(1);
        if (!args[0].is_integer() || args[0].negative() ||
            args[0].num().bit_length() > 63) {
          math_fail(ErrorCode::InvalidQuery);
        }
        const uint64_t n = args[0].num().to_u64();
        if (n > 100000) math_fail(ErrorCode::LimitExceeded);
        if (n > 4096) {
          const double bits =
              static_cast<double>(n) *
                  std::log2(static_cast<double>(n) / 2.718281828) +
              0.5 * std::log2(static_cast<double>(n) + 1.0);
          if (bits > static_cast<double>(kMaxBigIntBits)) {
            math_fail(ErrorCode::LimitExceeded);
          }
        }
        return BigRat(BigInt::fact(n));
      }
      if (name == "ncr") {
        need(2);
        if (!args[0].is_integer() || !args[1].is_integer() ||
            args[0].negative() || args[1].negative()) {
          math_fail(ErrorCode::InvalidQuery);
        }
        if (args[0].num().bit_length() > 63 || args[1].num().bit_length() > 63) {
          math_fail(ErrorCode::LimitExceeded);
        }
        return BigRat(BigInt::ncr(args[0].num().to_u64(),
                                  args[1].num().to_u64()));
      }
      if (name == "pow") {
        need(2);
        if (!args[1].is_integer()) math_fail(ErrorCode::InvalidQuery);
        if (args[1].num().bit_length() > 63) math_fail(ErrorCode::LimitExceeded);
        const bool neg = args[1].num().negative();
        const uint64_t mag = args[1].num().abs().to_u64();
        if (mag > 1000000) math_fail(ErrorCode::LimitExceeded);
        return args[0].pow(neg ? -static_cast<int64_t>(mag) : static_cast<int64_t>(mag));
      }
      if (name == "powmod") {
        need(3);
        if (!args[0].is_integer() || !args[1].is_integer() ||
            !args[2].is_integer()) {
          math_fail(ErrorCode::InvalidQuery);
        }
        return BigRat(BigInt::powmod(args[0].num(), args[1].num(),
                                     args[2].num()));
      }
      if (name == "abs") {
        need(1);
        return args[0].negative() ? -args[0] : args[0];
      }
      if (name == "sqrt") {
        need(1);
        if (!args[0].is_integer() || args[0].negative()) {
          numeric = false; // exact symbolic radical -> caller uses CAS
          return BigRat(0);
        }
        if (args[0].num().bit_length() > 63) {
          math_fail(ErrorCode::LimitExceeded);
        }
        const uint64_t n = args[0].num().to_u64();
        uint64_t r = 0;
        while (r * r < n) ++r;
        if (r * r != n) {
          numeric = false; // e.g. sqrt(2) is symbolic, not malformed
          return BigRat(0);
        }
        return BigRat(BigInt(r));
      }
      if (name == "floor" || name == "ceil") {
        need(1);
        if (args[0].is_integer()) return args[0];
        BigInt q = args[0].num() / args[0].den();
        if (args[0].negative() && name == "floor") q = q - BigInt(1);
        if (!args[0].negative() && name == "ceil") q = q + BigInt(1);
        return BigRat(q);
      }
      if (name == "min") {
        if (args.empty()) math_fail(ErrorCode::InvalidQuery);
        BigRat m = args[0];
        for (const BigRat& v : args) if (v < m) m = v;
        return m;
      }
      if (name == "max") {
        if (args.empty()) math_fail(ErrorCode::InvalidQuery);
        BigRat m = args[0];
        for (const BigRat& v : args) if (m < v) m = v;
        return m;
      }
      numeric = false; // unknown symbol/function -> caller uses CAS
      return BigRat(0);
    }
    math_fail(ErrorCode::InvalidQuery);
  }
};

} // namespace

bool eval_numeric_expr(std::string_view text, BigRat& out) {
  bool numeric = true;
  BigRat v = NumericParser(text).parse(numeric);
  if (!numeric) return false;
  out = std::move(v);
  return true;
}

std::string format_numeric(const BigRat& value) {
  return format_number(value);
}

} // namespace coproc::math

// Enable exact math helper declarations used above.
#include <cmath>