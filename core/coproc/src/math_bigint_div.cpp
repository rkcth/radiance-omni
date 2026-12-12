#include "math_bigint_internal.hpp"

namespace coproc::math {
using namespace detail;
// Knuth Algorithm D, base 2^16.
void BigInt::divmod_mag(const std::vector<uint32_t>& u_in,
                        const std::vector<uint32_t>& v_in,
                        std::vector<uint32_t>& q,
                        std::vector<uint32_t>& r) {
  q.clear();
  r.clear();
  if (v_in.empty()) math_fail(ErrorCode::InvalidQuery);
  if (cmp_mag(u_in, v_in) < 0) {
    r = u_in;
    return;
  }
  if (v_in.size() == 1) {
    uint64_t rem = 0;
    q.assign(u_in.size(), 0);
    for (size_t i = u_in.size(); i-- > 0;) {
      const uint64_t cur = (rem << 16) | u_in[i];
      q[i] = static_cast<uint32_t>(cur / v_in[0]);
      rem = cur % v_in[0];
    }
    while (!q.empty() && q.back() == 0) q.pop_back();
    if (rem) r.push_back(static_cast<uint32_t>(rem));
    return;
  }

  unsigned shift = 0;
  uint32_t top = v_in.back();
  while ((top & 0x8000u) == 0) {
    top <<= 1;
    ++shift;
  }
  std::vector<uint32_t> u = shl_mag(u_in, shift);
  std::vector<uint32_t> v = shl_mag(v_in, shift);
  if (u.size() == u_in.size()) u.push_back(0);
  const size_t n = v.size();
  const size_t m = u.size() - n - 1;
  q.assign(m + 1, 0);

  for (size_t jj = m + 1; jj-- > 0;) {
    const uint64_t numerator = (static_cast<uint64_t>(u[jj + n]) << 16) |
                               u[jj + n - 1];
    uint64_t qhat = numerator / v[n - 1];
    uint64_t rhat = numerator % v[n - 1];
    while (qhat >= kBase ||
           (n >= 2 && qhat * v[n - 2] >
                          ((rhat << 16) | u[jj + n - 2]))) {
      --qhat;
      rhat += v[n - 1];
      if (rhat >= kBase) break;
    }
    int64_t borrow = 0;
    uint64_t carry = 0;
    for (size_t i = 0; i < n; ++i) {
      const uint64_t prod = qhat * v[i] + carry;
      carry = prod >> 16;
      const int64_t cur = static_cast<int64_t>(u[jj + i]) -
                          static_cast<int64_t>(prod & kMask) - borrow;
      if (cur < 0) {
        u[jj + i] = static_cast<uint32_t>(cur + kBase);
        borrow = 1;
      } else {
        u[jj + i] = static_cast<uint32_t>(cur);
        borrow = 0;
      }
    }
    const int64_t cur = static_cast<int64_t>(u[jj + n]) -
                        static_cast<int64_t>(carry) - borrow;
    if (cur < 0) {
      u[jj + n] = static_cast<uint32_t>(cur + kBase);
      --qhat;
      uint64_t c = 0;
      for (size_t i = 0; i < n; ++i) {
        const uint64_t sum = static_cast<uint64_t>(u[jj + i]) + v[i] + c;
        u[jj + i] = static_cast<uint32_t>(sum & kMask);
        c = sum >> 16;
      }
      u[jj + n] = static_cast<uint32_t>((u[jj + n] + c) & kMask);
    } else {
      u[jj + n] = static_cast<uint32_t>(cur);
    }
    q[jj] = static_cast<uint32_t>(qhat);
  }
  while (!q.empty() && q.back() == 0) q.pop_back();
  u.resize(n);
  while (!u.empty() && u.back() == 0) u.pop_back();
  r = shr_mag(u, shift);
}

std::string BigInt::str() const {
  if (is_zero()) return "0";
  std::string out;
  if (neg_) out.push_back('-');
  // Repeated division by 10^4 keeps this simple and deterministic.
  std::vector<uint32_t> tmp = d_;
  std::string digits;
  while (!tmp.empty()) {
    uint64_t rem = 0;
    for (size_t i = tmp.size(); i-- > 0;) {
      const uint64_t cur = (rem << 16) | tmp[i];
      tmp[i] = static_cast<uint32_t>(cur / 10000);
      rem = cur % 10000;
    }
    while (!tmp.empty() && tmp.back() == 0) tmp.pop_back();
    for (int k = 0; k < 4; ++k) {
      digits.push_back(static_cast<char>('0' + rem % 10));
      rem /= 10;
    }
  }
  while (digits.size() > 1 && digits.back() == '0') digits.pop_back();
  out.append(digits.rbegin(), digits.rend());
  return out;
}

BigInt BigInt::from_dec(std::string_view s) {
  if (s.empty()) math_fail(ErrorCode::InvalidQuery);
  BigInt r;
  for (char c : s) {
    if (c < '0' || c > '9') math_fail(ErrorCode::InvalidQuery);
    if (r.bit_length() > bigint_bit_limit() + 4) {
      math_fail(ErrorCode::LimitExceeded);
    }
    r = r * BigInt(10);
    if (c != '0') r = r + BigInt(static_cast<int64_t>(c - '0'));
  }
  return r;
}

BigInt BigInt::from_hex(std::string_view s) {
  if (s.empty()) math_fail(ErrorCode::InvalidQuery);
  BigInt r;
  for (char c : s) {
    unsigned v = 0;
    if (c >= '0' && c <= '9') v = static_cast<unsigned>(c - '0');
    else if (c >= 'a' && c <= 'f') v = static_cast<unsigned>(c - 'a' + 10);
    else if (c >= 'A' && c <= 'F') v = static_cast<unsigned>(c - 'A' + 10);
    else math_fail(ErrorCode::InvalidQuery);
    r = r * BigInt(16);
    if (v) r = r + BigInt(static_cast<int64_t>(v));
    if (r.bit_length() > bigint_bit_limit()) math_fail(ErrorCode::LimitExceeded);
  }
  return r;
}

BigInt BigInt::from_bin(std::string_view s) {
  if (s.empty()) math_fail(ErrorCode::InvalidQuery);
  BigInt r;
  for (char c : s) {
    if (c != '0' && c != '1') math_fail(ErrorCode::InvalidQuery);
    r = r * BigInt(2);
    if (c == '1') r = r + BigInt(1);
    if (r.bit_length() > bigint_bit_limit()) math_fail(ErrorCode::LimitExceeded);
  }
  return r;
}

BigInt BigInt::from_literal(std::string_view s) {
  bool neg = false;
  if (!s.empty() && (s.front() == '+' || s.front() == '-')) {
    neg = s.front() == '-';
    s.remove_prefix(1);
  }
  if (s.empty()) math_fail(ErrorCode::InvalidQuery);
  BigInt r;
  if (s.size() > 2 && s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) {
    r = from_hex(s.substr(2));
  } else if (s.size() > 2 && s[0] == '0' && (s[1] == 'b' || s[1] == 'B')) {
    r = from_bin(s.substr(2));
  } else {
    r = from_dec(s);
  }
  if (neg) r = -r;
  return r;
}

bool parse_bigint_literal(std::string_view s, BigInt& out) {
  try {
    out = BigInt::from_literal(s);
    return true;
  } catch (const MathAbort&) {
    return false;
  }
}

} // namespace coproc::math
