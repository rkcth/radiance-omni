#include "math_bigint_internal.hpp"

namespace coproc::math {
using namespace detail;
BigRat::BigRat(BigInt n, BigInt d) : num_(std::move(n)), den_(std::move(d)) {
  normalize();
}

bool BigRat::is_integer() const noexcept {
  return den_ == BigInt(1);
}

int BigRat::compare(const BigRat& o) const {
  const bool an = num_.negative();
  const bool bn = o.num_.negative();
  if (an != bn) return an ? -1 : 1;
  BigInt lhs = num_.abs() * o.den_;
  BigInt rhs = o.num_.abs() * den_;
  const int c = lhs.compare(rhs);
  return an ? -c : c;
}

void BigRat::normalize() {
  if (den_.is_zero()) math_fail(ErrorCode::InvalidQuery);
  if (num_.is_zero()) {
    den_ = BigInt(1);
    return;
  }
  if (den_.negative()) {
    den_ = -den_;
    num_ = -num_;
  }
  BigInt g = gcd(num_, den_);
  if (!g.is_zero() && !(g == BigInt(1))) {
    num_ = num_ / g;
    den_ = den_ / g;
  }
}

BigRat operator+(const BigRat& a, const BigRat& b) {
  return BigRat(a.num_ * b.den_ + b.num_ * a.den_, a.den_ * b.den_);
}

BigRat operator-(const BigRat& a, const BigRat& b) {
  return BigRat(a.num_ * b.den_ - b.num_ * a.den_, a.den_ * b.den_);
}

BigRat operator*(const BigRat& a, const BigRat& b) {
  return BigRat(a.num_ * b.num_, a.den_ * b.den_);
}

BigRat operator/(const BigRat& a, const BigRat& b) {
  if (b.is_zero()) math_fail(ErrorCode::InvalidQuery);
  return BigRat(a.num_ * b.den_, a.den_ * b.num_);
}

BigRat BigRat::pow(int64_t exp) const {
  if (exp == 0) return BigRat(1);
  if (exp < 0) {
    if (is_zero()) math_fail(ErrorCode::InvalidQuery);
    return BigRat(den_, num_).pow(-exp);
  }
  if (exp > 1000000) math_fail(ErrorCode::LimitExceeded);
  BigRat result(1);
  BigRat base = *this;
  uint64_t e = static_cast<uint64_t>(exp);
  while (e) {
    if (e & 1) result = result * base;
    e >>= 1;
    if (e) base = base * base;
  }
  return result;
}

std::string BigRat::str() const {
  if (is_integer()) return num_.str();
  return num_.str() + "/" + den_.str();
}

} // namespace coproc::math