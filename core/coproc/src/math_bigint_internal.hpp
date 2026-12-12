// coproc_proto — shared base-2^16 magnitude helpers for BigInt.
// SPDX-License-Identifier: Apache-2.0
#ifndef COPROC_MATH_BIGINT_INTERNAL_HPP
#define COPROC_MATH_BIGINT_INTERNAL_HPP

#include "math_bigint.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace coproc::math::detail {

constexpr uint32_t kBase = 1u << 16;
constexpr uint32_t kMask = kBase - 1;
constexpr uint64_t kInternalProductBits = 2 * kMaxBigIntBits;

inline int cmp_mag(const std::vector<uint32_t>& a,
                   const std::vector<uint32_t>& b) {
  if (a.size() != b.size()) return a.size() < b.size() ? -1 : 1;
  for (size_t i = a.size(); i-- > 0;) {
    if (a[i] != b[i]) return a[i] < b[i] ? -1 : 1;
  }
  return 0;
}

inline std::vector<uint32_t> add_mag(const std::vector<uint32_t>& a,
                                     const std::vector<uint32_t>& b) {
  std::vector<uint32_t> out;
  out.reserve(std::max(a.size(), b.size()) + 1);
  uint64_t carry = 0;
  for (size_t i = 0; i < std::max(a.size(), b.size()); ++i) {
    const uint64_t sum = carry + (i < a.size() ? a[i] : 0u) +
                         (i < b.size() ? b[i] : 0u);
    out.push_back(static_cast<uint32_t>(sum & kMask));
    carry = sum >> 16;
  }
  if (carry) out.push_back(static_cast<uint32_t>(carry));
  return out;
}

// Requires |a| >= |b|.
inline std::vector<uint32_t> sub_mag(const std::vector<uint32_t>& a,
                                     const std::vector<uint32_t>& b) {
  std::vector<uint32_t> out;
  out.reserve(a.size());
  int64_t borrow = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    int64_t v = static_cast<int64_t>(a[i]) - borrow -
                (i < b.size() ? static_cast<int64_t>(b[i]) : 0);
    if (v < 0) {
      v += kBase;
      borrow = 1;
    } else {
      borrow = 0;
    }
    out.push_back(static_cast<uint32_t>(v));
  }
  while (!out.empty() && out.back() == 0) out.pop_back();
  return out;
}

inline std::vector<uint32_t> mul_mag(const std::vector<uint32_t>& a,
                                     const std::vector<uint32_t>& b) {
  if (a.empty() || b.empty()) return {};
  const size_t bits = a.size() * 16 + b.size() * 16;
  if (bits > kInternalProductBits) math_fail(ErrorCode::LimitExceeded);
  std::vector<uint32_t> out(a.size() + b.size(), 0);
  for (size_t i = 0; i < a.size(); ++i) {
    uint64_t carry = 0;
    for (size_t j = 0; j < b.size(); ++j) {
      const uint64_t cur =
          static_cast<uint64_t>(a[i]) * b[j] + out[i + j] + carry;
      out[i + j] = static_cast<uint32_t>(cur & kMask);
      carry = cur >> 16;
    }
    size_t k = i + b.size();
    while (carry) {
      const uint64_t cur = out[k] + carry;
      out[k] = static_cast<uint32_t>(cur & kMask);
      carry = cur >> 16;
      ++k;
    }
  }
  while (!out.empty() && out.back() == 0) out.pop_back();
  return out;
}

inline std::vector<uint32_t> shl_mag(const std::vector<uint32_t>& a,
                                     uint64_t bits) {
  if (a.empty()) return {};
  if (bits > bigint_bit_limit() + 16) math_fail(ErrorCode::LimitExceeded);
  const size_t limb_shift = static_cast<size_t>(bits / 16);
  const unsigned bit_shift = static_cast<unsigned>(bits % 16);
  std::vector<uint32_t> out(a.size() + limb_shift + 1, 0);
  for (size_t i = 0; i < a.size(); ++i) {
    out[i + limb_shift] |= (a[i] << bit_shift) & kMask;
    if (bit_shift) out[i + limb_shift + 1] |= a[i] >> (16 - bit_shift);
  }
  while (!out.empty() && out.back() == 0) out.pop_back();
  return out;
}

inline std::vector<uint32_t> shr_mag(const std::vector<uint32_t>& a,
                                     uint64_t bits) {
  if (a.empty()) return {};
  const size_t limb_shift = static_cast<size_t>(bits / 16);
  const unsigned bit_shift = static_cast<unsigned>(bits % 16);
  if (limb_shift >= a.size()) return {};
  std::vector<uint32_t> out(a.size() - limb_shift, 0);
  for (size_t i = limb_shift; i < a.size(); ++i) {
    out[i - limb_shift] |= a[i] >> bit_shift;
    if (bit_shift && i + 1 < a.size()) {
      out[i - limb_shift] |= (a[i + 1] << (16 - bit_shift)) & kMask;
    }
  }
  while (!out.empty() && out.back() == 0) out.pop_back();
  return out;
}

inline size_t mag_bits(const std::vector<uint32_t>& a) {
  if (a.empty()) return 0;
  uint32_t top = a.back();
  size_t n = (a.size() - 1) * 16;
  while (top) {
    ++n;
    top >>= 1;
  }
  return n;
}

} // namespace coproc::math::detail

#endif // COPROC_MATH_BIGINT_INTERNAL_HPP