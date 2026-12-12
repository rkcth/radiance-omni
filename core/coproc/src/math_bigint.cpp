// coproc_proto — Co-Processor #2: exact BigInt/BigRat implementation.
// SPDX-License-Identifier: Apache-2.0
#include "math_bigint_internal.hpp"

#include <algorithm>
#include <cctype>
#include <climits>
#include <cstring>

namespace coproc::math {
using namespace detail;

OpContext*& tls_context() {
  static thread_local OpContext* c = nullptr;
  return c;
}

size_t& tls_bigint_bit_limit() {
  static thread_local size_t limit = kMaxBigIntBits;
  return limit;
}

void BigInt::normalize() noexcept {
  while (!d_.empty() && d_.back() == 0) d_.pop_back();
  if (d_.empty()) neg_ = false;
}

void BigInt::check_bits() const {
  if (bit_length() > bigint_bit_limit()) math_fail(ErrorCode::LimitExceeded);
}

BigInt BigInt::from_mag(std::vector<uint32_t> mag, bool neg) {
  BigInt r;
  r.d_ = std::move(mag);
  r.neg_ = neg;
  r.normalize();
  r.check_bits();
  charge_ops(static_cast<uint64_t>(r.d_.size()) + 1);
  return r;
}

BigInt::BigInt(int64_t v) {
  uint64_t mag;
  if (v < 0) {
    neg_ = true;
    mag = static_cast<uint64_t>(-(v + 1)) + 1;
  } else {
    mag = static_cast<uint64_t>(v);
  }
  *this = BigInt(mag);
  neg_ = (v < 0);
}

BigInt::BigInt(uint64_t v) {
  while (v) {
    d_.push_back(static_cast<uint32_t>(v & kMask));
    v >>= 16;
  }
}

size_t BigInt::bit_length() const noexcept { return mag_bits(d_); }

bool BigInt::fits_u64() const noexcept {
  return d_.size() <= 4; // 4 * 16 = 64 bits
}

uint64_t BigInt::to_u64() const {
  if (negative() || d_.size() > 4) math_fail(ErrorCode::InvalidQuery);
  uint64_t v = 0;
  for (size_t i = d_.size(); i-- > 0;) v = (v << 16) | d_[i];
  return v;
}

int BigInt::compare(const BigInt& o) const noexcept {
  const bool an = negative();
  const bool bn = o.negative();
  if (an != bn) return an ? -1 : 1;
  const int m = cmp_mag(d_, o.d_);
  return an ? -m : m;
}

BigInt BigInt::operator-() const {
  BigInt r = *this;
  if (!r.is_zero()) r.neg_ = !r.neg_;
  return r;
}

BigInt BigInt::abs() const {
  BigInt r = *this;
  r.neg_ = false;
  return r;
}

BigInt operator+(const BigInt& a, const BigInt& b) {
  if (a.neg_ == b.neg_) {
    return BigInt::from_mag(add_mag(a.d_, b.d_), a.neg_);
  }
  const int c = cmp_mag(a.d_, b.d_);
  if (c == 0) return BigInt();
  if (c > 0) return BigInt::from_mag(sub_mag(a.d_, b.d_), a.neg_);
  return BigInt::from_mag(sub_mag(b.d_, a.d_), b.neg_);
}

BigInt operator-(const BigInt& a, const BigInt& b) { return a + (-b); }

BigInt operator*(const BigInt& a, const BigInt& b) {
  if (a.is_zero() || b.is_zero()) return BigInt();
  BigInt r = BigInt::from_mag(mul_mag(a.d_, b.d_), a.neg_ != b.neg_);
  r.check_bits();
  return r;
}

BigInt operator/(const BigInt& a, const BigInt& b) {
  if (b.is_zero()) math_fail(ErrorCode::InvalidQuery);
  if (a.is_zero()) return BigInt();
  std::vector<uint32_t> q;
  std::vector<uint32_t> r;
  BigInt::divmod_mag(a.d_, b.d_, q, r);
  return BigInt::from_mag(std::move(q), a.neg_ != b.neg_);
}

BigInt operator%(const BigInt& a, const BigInt& b) {
  if (b.is_zero()) math_fail(ErrorCode::InvalidQuery);
  if (a.is_zero()) return BigInt();
  std::vector<uint32_t> q;
  std::vector<uint32_t> r;
  BigInt::divmod_mag(a.d_, b.d_, q, r);
  return BigInt::from_mag(std::move(r), a.neg_);
}

BigInt BigInt::pow(uint64_t exp) const {
  if (is_zero()) {
    if (exp == 0) return BigInt(1);
    return BigInt();
  }
  if (!neg_ || exp % 2 == 0) {
    const size_t base_bits = bit_length();
    if (base_bits > 1 && exp > bigint_bit_limit() / (base_bits - 1)) {
      math_fail(ErrorCode::LimitExceeded);
    }
  }
  BigInt result(1);
  BigInt base = *this;
  uint64_t e = exp;
  while (e) {
    if (e & 1) result = result * base;
    e >>= 1;
    if (e) base = base * base;
  }
  result.check_bits();
  return result;
}

BigInt bipow(const BigInt& base, const BigInt& exp) {
  if (exp.negative()) math_fail(ErrorCode::InvalidQuery);
  const uint64_t e = exp.to_u64();
  return base.pow(e);
}

BigInt gcd(BigInt a, BigInt b) {
  a = a.abs();
  b = b.abs();
  if (b.is_zero() && a.is_zero()) return BigInt();
  while (!b.is_zero()) {
    BigInt r = a % b;
    a = std::move(b);
    b = std::move(r);
    charge_ops();
  }
  return a;
}

BigInt lcm(const BigInt& a, const BigInt& b) {
  if (a.is_zero() || b.is_zero()) return BigInt();
  BigInt g = gcd(a, b);
  BigInt q = a / g;
  BigInt r = q * b;
  r.neg_ = false;
  return r;
}

BigInt BigInt::fact(uint64_t n) {
  BigInt r(1);
  for (uint64_t i = 2; i <= n; ++i) {
    r = r * BigInt(i);
    charge_ops();
  }
  return r;
}

BigInt BigInt::ncr(uint64_t n, uint64_t r) {
  if (r > n) return BigInt();
  r = std::min(r, n - r);
  BigInt num(1);
  BigInt den(1);
  for (uint64_t i = 1; i <= r; ++i) {
    num = num * BigInt(n - r + i);
    den = den * BigInt(i);
    BigInt g = gcd(num, den);
    num = num / g;
    den = den / g;
    charge_ops();
  }
  if (!den.is_zero()) {
    BigInt q = num / den;
    if (q * den == num) return q;
  }
  return num;
}

BigInt BigInt::powmod(const BigInt& base, const BigInt& exp,
                      const BigInt& mod) {
  if (mod.is_zero()) math_fail(ErrorCode::InvalidQuery);
  if (mod.negative()) math_fail(ErrorCode::InvalidQuery);
  if (exp.negative()) math_fail(ErrorCode::InvalidQuery);
  BigInt m = mod;
  BigInt b = base % m;
  if (b.negative()) b = b + m;
  BigInt result(1);
  result = result % m;
  BigInt e = exp;
  const BigInt two(2);
  while (!e.is_zero()) {
    if (!((e % two).is_zero())) {
      // Internal products may reach 2*kMaxBigIntBits, then reduce.
      BigInt prod = BigInt::from_mag(mul_mag(result.d_, b.d_),
                                     result.neg_ != b.neg_);
      result = prod % m;
      if (result.negative()) result = result + m;
    }
    e = e / two;
    if (!e.is_zero()) {
      BigInt sq = BigInt::from_mag(mul_mag(b.d_, b.d_), false);
      b = sq % m;
    }
    charge_ops();
  }
  return result;
}

BigInt operator&(const BigInt& a, const BigInt& b) {
  if (a.negative() || b.negative()) math_fail(ErrorCode::InvalidQuery);
  const size_t n = std::max(a.d_.size(), b.d_.size());
  std::vector<uint32_t> out(n, 0);
  for (size_t i = 0; i < n; ++i) {
    const uint32_t x = i < a.d_.size() ? a.d_[i] : 0u;
    const uint32_t y = i < b.d_.size() ? b.d_[i] : 0u;
    out[i] = x & y;
  }
  return BigInt::from_mag(std::move(out), false);
}

BigInt operator|(const BigInt& a, const BigInt& b) {
  if (a.negative() || b.negative()) math_fail(ErrorCode::InvalidQuery);
  const size_t n = std::max(a.d_.size(), b.d_.size());
  std::vector<uint32_t> out(n, 0);
  for (size_t i = 0; i < n; ++i) {
    const uint32_t x = i < a.d_.size() ? a.d_[i] : 0u;
    const uint32_t y = i < b.d_.size() ? b.d_[i] : 0u;
    out[i] = x | y;
  }
  return BigInt::from_mag(std::move(out), false);
}

BigInt operator^(const BigInt& a, const BigInt& b) {
  if (a.negative() || b.negative()) math_fail(ErrorCode::InvalidQuery);
  const size_t n = std::max(a.d_.size(), b.d_.size());
  std::vector<uint32_t> out(n, 0);
  for (size_t i = 0; i < n; ++i) {
    const uint32_t x = i < a.d_.size() ? a.d_[i] : 0u;
    const uint32_t y = i < b.d_.size() ? b.d_[i] : 0u;
    out[i] = x ^ y;
  }
  return BigInt::from_mag(std::move(out), false);
}

BigInt BigInt::shl(uint64_t bits) const {
  if (is_zero()) return BigInt();
  if (bit_length() + bits > bigint_bit_limit()) math_fail(ErrorCode::LimitExceeded);
  return BigInt::from_mag(shl_mag(d_, bits), neg_);
}

BigInt BigInt::shr(uint64_t bits) const {
  if (negative()) math_fail(ErrorCode::InvalidQuery);
  return BigInt::from_mag(shr_mag(d_, bits), false);
}


} // namespace coproc::math
