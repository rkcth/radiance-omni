// coproc_proto — Co-Processor #2: exact BigInt/BigRat internals.
// SPDX-License-Identifier: Apache-2.0
#ifndef COPROC_MATH_BIGINT_HPP
#define COPROC_MATH_BIGINT_HPP

#include <coproc/types.hpp>

#include <compare>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace coproc::math {

inline constexpr size_t kMaxBigIntBits = 4096;

// Runtime-configurable cap (<= kMaxBigIntBits). Kept thread-local so the
// stateless MathCoprocessor can enforce per-instance limits concurrently.
size_t& tls_bigint_bit_limit();
inline size_t bigint_bit_limit() { return tls_bigint_bit_limit(); }

class ScopedBigIntLimit {
public:
  explicit ScopedBigIntLimit(size_t bits) : prev_(tls_bigint_bit_limit()) {
    tls_bigint_bit_limit() =
        bits > kMaxBigIntBits ? kMaxBigIntBits : bits;
  }
  ~ScopedBigIntLimit() { tls_bigint_bit_limit() = prev_; }
  ScopedBigIntLimit(const ScopedBigIntLimit&) = delete;
  ScopedBigIntLimit& operator=(const ScopedBigIntLimit&) = delete;

private:
  size_t prev_;
};

// All fallible math paths throw MathAbort; execute() catches it and returns a
// typed CoResult, so partial output can never escape.
class MathAbort : public std::exception {
public:
  explicit MathAbort(ErrorCode c) noexcept : code(c) {}
  const char* what() const noexcept override { return "math abort"; }
  ErrorCode code;
};

[[noreturn]] inline void math_fail(ErrorCode c) { throw MathAbort(c); }

struct OpContext {
  CancelFlag* cancel = nullptr;
  uint64_t budget = 0; // 0 = unlimited
  uint64_t ops = 0;
  Clock::time_point deadline{};
  bool has_deadline = false;
};

OpContext*& tls_context();

inline void charge_ops(uint64_t cost = 1) {
  OpContext* c = tls_context();
  if (!c) return;
  if (c->cancel && c->cancel->load(std::memory_order_acquire)) {
    math_fail(ErrorCode::Cancelled);
  }
  if (c->budget != 0) {
    if (cost > c->budget || c->ops > c->budget - cost) {
      math_fail(ErrorCode::Timeout);
    }
    c->ops += cost;
  }
  if (c->has_deadline && (c->ops & 0x3FFu) == 0 &&
      Clock::now() > c->deadline) {
    math_fail(ErrorCode::Timeout);
  }
}

class ScopedContext {
public:
  explicit ScopedContext(OpContext& c) : prev_(tls_context()) {
    tls_context() = &c;
  }
  ~ScopedContext() { tls_context() = prev_; }
  ScopedContext(const ScopedContext&) = delete;
  ScopedContext& operator=(const ScopedContext&) = delete;

private:
  OpContext* prev_;
};

// Sign + little-endian base-2^16 magnitude. Hard capped at 4096 bits.
class BigInt {
public:
  BigInt() = default;
  explicit BigInt(int64_t v);
  BigInt(int v) : BigInt(static_cast<int64_t>(v)) {}
  explicit BigInt(uint64_t v);

  static BigInt from_dec(std::string_view s);
  static BigInt from_hex(std::string_view s);
  static BigInt from_bin(std::string_view s);
  static BigInt from_literal(std::string_view s); // optional sign + 0x/0b

  bool is_zero() const noexcept { return d_.empty(); }
  bool negative() const noexcept { return neg_ && !is_zero(); }
  bool fits_u64() const noexcept;
  uint64_t to_u64() const; // throws InvalidQuery on negative/overflow
  size_t bit_length() const noexcept;
  std::string str() const;

  int compare(const BigInt& o) const noexcept;
  friend bool operator==(const BigInt& a, const BigInt& b) noexcept {
    return a.compare(b) == 0;
  }
  friend auto operator<=>(const BigInt& a, const BigInt& b) noexcept {
    return a.compare(b) <=> 0;
  }

  BigInt operator-() const;
  BigInt abs() const;
  friend BigInt operator+(const BigInt& a, const BigInt& b);
  friend BigInt operator-(const BigInt& a, const BigInt& b);
  friend BigInt operator*(const BigInt& a, const BigInt& b);
  friend BigInt operator/(const BigInt& a, const BigInt& b);
  friend BigInt operator%(const BigInt& a, const BigInt& b);
  BigInt pow(uint64_t exp) const;

  friend BigInt gcd(BigInt a, BigInt b);
  friend BigInt lcm(const BigInt& a, const BigInt& b);
  static BigInt fact(uint64_t n);
  static BigInt ncr(uint64_t n, uint64_t r);
  static BigInt powmod(const BigInt& base, const BigInt& exp,
                       const BigInt& mod);

  // Bitwise operations are defined for non-negative operands.
  friend BigInt operator&(const BigInt& a, const BigInt& b);
  friend BigInt operator|(const BigInt& a, const BigInt& b);
  friend BigInt operator^(const BigInt& a, const BigInt& b); // xor
  BigInt shl(uint64_t bits) const;
  BigInt shr(uint64_t bits) const;

private:
  bool neg_ = false;
  std::vector<uint32_t> d_; // base 2^16, little-endian, no high zero limb

  void normalize() noexcept;
  void check_bits() const;
  static BigInt from_mag(std::vector<uint32_t> mag, bool neg);
  static void divmod_mag(const std::vector<uint32_t>& u,
                         const std::vector<uint32_t>& v,
                         std::vector<uint32_t>& q,
                         std::vector<uint32_t>& r);
};

BigInt bipow(const BigInt& base, const BigInt& exp);

class BigRat {
public:
  BigRat() = default; // 0/1
  BigRat(int64_t n) : num_(n) {}
  BigRat(BigInt n) : num_(std::move(n)) {}
  BigRat(BigInt n, BigInt d);

  const BigInt& num() const noexcept { return num_; }
  const BigInt& den() const noexcept { return den_; }
  bool is_zero() const noexcept { return num_.is_zero(); }
  bool is_integer() const noexcept;
  bool negative() const noexcept { return num_.negative(); }
  int compare(const BigRat& o) const;
  friend bool operator==(const BigRat& a, const BigRat& b) {
    return a.num_ == b.num_ && a.den_ == b.den_;
  }
  friend auto operator<=>(const BigRat& a, const BigRat& b) {
    return a.compare(b) <=> 0;
  }

  BigRat operator-() const { return BigRat(-num_, den_); }
  friend BigRat operator+(const BigRat& a, const BigRat& b);
  friend BigRat operator-(const BigRat& a, const BigRat& b);
  friend BigRat operator*(const BigRat& a, const BigRat& b);
  friend BigRat operator/(const BigRat& a, const BigRat& b);
  BigRat pow(int64_t exp) const;
  std::string str() const;

private:
  BigInt num_;
  BigInt den_ = BigInt(1);
  void normalize();
};

bool parse_bigint_literal(std::string_view s, BigInt& out);

} // namespace coproc::math

#endif // COPROC_MATH_BIGINT_HPP