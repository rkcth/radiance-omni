// coproc_proto — Co-Processor #2: equation solving (exact + bracketed numeric).
// SPDX-License-Identifier: Apache-2.0
#include "math_cas_poly.hpp"

#include "math_units.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace coproc::math {
namespace {

using Poly = poly::Poly;
using Monomial = poly::Monomial;

bool is_atomic_var(const Monomial& m, const std::string& var, int64_t& deg) {
  deg = 0;
  for (const auto& [atom, e] : m) {
    if (atom == var) {
      if (e < 0) return false;
      deg = e;
    } else {
      return false;
    }
  }
  return true;
}

bool extract_coeffs(const Expr& expr, const std::string& var,
                    std::vector<BigRat>& coeffs) {
  Poly p = poly::to_poly(expr, true);
  if (poly::poly_degree(p) > tls_poly_degree_limit() ||
      p.size() > tls_ast_node_limit()) {
    math_fail(ErrorCode::LimitExceeded);
  }
  coeffs.assign(poly::poly_degree(p) + 1, BigRat(0));
  for (const auto& [m, c] : p) {
    int64_t deg = 0;
    if (!is_atomic_var(m, var, deg)) return false;
    if (deg < 0 || static_cast<size_t>(deg) >= coeffs.size()) return false;
    coeffs[static_cast<size_t>(deg)] = coeffs[static_cast<size_t>(deg)] + c;
  }
  while (coeffs.size() > 1 && coeffs.back().is_zero()) coeffs.pop_back();
  return true;
}

std::string format_root(const BigRat& r) {
  return format_number(r);
}

std::string format_double(double v) {
  if (std::fabs(v) < 0.5e-11) v = 0.0;
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%.12g", v);
  return std::string(buf);
}

bool rat_is_square(const BigRat& r, BigRat& root) {
  if (r.negative()) return false;
  if (!r.num().fits_u64() || !r.den().fits_u64()) return false;
  const uint64_t n = r.num().to_u64();
  const uint64_t d = r.den().to_u64();
  uint64_t rn = 0, rd = 0;
  while (rn * rn < n) ++rn;
  while (rd * rd < d) ++rd;
  if (rn * rn != n || rd * rd != d) return false;
  root = BigRat(BigInt(rn), BigInt(rd));
  return true;
}

std::vector<BigInt> divisors_of(const BigInt& n) {
  std::vector<BigInt> out;
  if (n.is_zero()) {
    out.emplace_back(0);
    return out;
  }
  if (n.bit_length() > 31) math_fail(ErrorCode::LimitExceeded);
  const uint64_t v = n.to_u64();
  for (uint64_t i = 1; i <= v / i; ++i) {
    if (v % i != 0) continue;
    out.emplace_back(i);
    if (i != v / i) out.emplace_back(v / i);
  }
  std::sort(out.begin(), out.end());
  return out;
}

std::vector<BigRat> rational_root_candidates(const std::vector<BigRat>& coeffs) {
  BigInt lcm_den(1);
  for (const BigRat& c : coeffs) {
    if (c.is_zero()) continue;
    BigInt d = c.den();
    BigInt g = gcd(lcm_den, d);
    lcm_den = lcm_den / g * d;
  }
  std::vector<BigInt> a;
  a.reserve(coeffs.size());
  for (const BigRat& c : coeffs) {
    BigRat v = c * BigRat(lcm_den);
    if (!v.is_integer()) math_fail(ErrorCode::Internal);
    a.push_back(v.num());
  }
  if (a.front().is_zero() || a.back().is_zero()) return {};
  std::vector<BigInt> nums = divisors_of(a.front().abs());
  std::vector<BigInt> dens = divisors_of(a.back().abs());
  if (nums.size() * dens.size() > 65536) math_fail(ErrorCode::LimitExceeded);
  std::vector<BigRat> candidates;
  std::set<std::string> seen;
  for (const BigInt& p : nums) {
    for (const BigInt& q : dens) {
      for (int sign : {1, -1}) {
        BigInt n = p;
        if (sign < 0) n = -n;
        BigRat cand(n, q);
        const std::string key = cand.str();
        if (seen.insert(key).second) candidates.push_back(std::move(cand));
      }
    }
  }
  return candidates;
}

BigRat eval_poly_rat(const std::vector<BigRat>& c, const BigRat& x) {
  BigRat r(0);
  for (size_t i = c.size(); i-- > 0;) r = r * x + c[i];
  return r;
}

BigRat synthetic_div(std::vector<BigRat>& c, const BigRat& root) {
  BigRat carry(0);
  for (size_t i = c.size(); i-- > 0;) {
    BigRat next = c[i] + carry;
    carry = next * root;
    c[i] = next;
  }
  return carry; // remainder
}

void sort_unique_roots(std::vector<BigRat>& roots) {
  std::sort(roots.begin(), roots.end());
  roots.erase(std::unique(roots.begin(), roots.end()), roots.end());
}

bool solve_poly(std::vector<BigRat>& coeffs, std::vector<BigRat>& roots,
                int depth = 0) {
  if (depth > 8) math_fail(ErrorCode::LimitExceeded);
  while (coeffs.size() > 1 && coeffs.back().is_zero()) coeffs.pop_back();
  if (coeffs.size() <= 1) return true;
  if (coeffs.size() == 2) {
    roots.push_back(-coeffs[0] / coeffs[1]);
    return true;
  }
  if (coeffs.size() == 3) {
    const BigRat& a = coeffs[2];
    const BigRat& b = coeffs[1];
    const BigRat& c = coeffs[0];
    const BigRat disc = b * b - BigRat(4) * a * c;
    BigRat sq;
    if (rat_is_square(disc, sq)) {
      roots.push_back((-b + sq) / (BigRat(2) * a));
      roots.push_back((-b - sq) / (BigRat(2) * a));
      return true;
    }
    if (disc.negative()) return true; // no real roots
    // Numeric irrational roots; convert exact coefficients to double safely.
    auto to_double = [](const BigRat& r) -> double {
      if (r.num().bit_length() > 53 || r.den().bit_length() > 53) return 0.0;
      const bool neg = r.num().negative();
      const double v = static_cast<double>(r.num().abs().to_u64()) /
                       static_cast<double>(r.den().to_u64());
      return neg ? -v : v;
    };
    const double ad = to_double(a), bd = to_double(b), cd = to_double(c);
    if (ad == 0.0) {
      roots.push_back(-c / b);
      return true;
    }
    const double dd = std::sqrt(std::max(0.0, bd * bd - 4.0 * ad * cd));
    roots.push_back(BigRat(BigInt(static_cast<int64_t>(std::llround(
                       (-bd + dd) / (2.0 * ad) * 1e12))),
                           BigInt(static_cast<int64_t>(1000000000000LL))));
    roots.push_back(BigRat(BigInt(static_cast<int64_t>(std::llround(
                       (-bd - dd) / (2.0 * ad) * 1e12))),
                           BigInt(static_cast<int64_t>(1000000000000LL))));
    return true;
  }

  for (const BigRat& cand : rational_root_candidates(coeffs)) {
    if (eval_poly_rat(coeffs, cand).is_zero()) {
      roots.push_back(cand);
      std::vector<BigRat> work = coeffs;
      synthetic_div(work, cand);
      // Coefficients are ascending.  The in-place synthetic division leaves
      // the remainder in slot 0 and the quotient in slots 1..n, so drop the
      // front (not the back) before recursing.
      work.erase(work.begin());
      solve_poly(work, roots, depth + 1);
      return true;
    }
  }
  // Numeric fallback: bracketed bisection + safeguarded Newton on a bounded
  // range. Only reached for irreducible higher-degree polynomials.
  auto to_double = [](const BigRat& r) -> double {
    if (r.den().bit_length() > 63 || r.num().bit_length() > 63) return 0.0;
    const bool neg = r.num().negative();
    const double v = static_cast<double>(r.num().abs().to_u64()) /
                     static_cast<double>(r.den().to_u64());
    return neg ? -v : v;
  };
  std::vector<double> dc;
  for (const BigRat& c : coeffs) dc.push_back(to_double(c));
  auto f = [&](double x) {
    double v = 0.0;
    for (size_t i = dc.size(); i-- > 0;) v = v * x + dc[i];
    return v;
  };
  bool found = false;
  const int kSteps = 4096;
  double prev_x = -1000.0;
  double prev_f = f(prev_x);
  for (int i = 1; i <= kSteps && !found; ++i) {
    const double x = -1000.0 + (2000.0 * i) / kSteps;
    const double fx = f(x);
    if (std::isfinite(prev_f) && std::isfinite(fx) &&
        ((prev_f <= 0.0 && fx >= 0.0) || (prev_f >= 0.0 && fx <= 0.0)) &&
        (prev_f != 0.0 || fx != 0.0)) {
      double lo = prev_x, hi = x, flo = prev_f;
      for (int it = 0; it < 200; ++it) {
        double mid = 0.5 * (lo + hi);
        double fm = f(mid);
        if (fm == 0.0) { lo = hi = mid; break; }
        if ((flo <= 0.0 && fm >= 0.0) || (flo >= 0.0 && fm <= 0.0)) {
          hi = mid;
        } else {
          lo = mid;
          flo = fm;
        }
      }
      const double root = 0.5 * (lo + hi);
      roots.push_back(BigRat(BigInt(static_cast<int64_t>(std::llround(root * 1e12))),
                             BigInt(static_cast<int64_t>(1000000000000LL))));
      found = true;
    }
    prev_x = x;
    prev_f = fx;
  }
  return found;
}

} // namespace

std::string solve_equation(const Expr& lhs, const Expr& rhs,
                           std::string_view var) {
  const std::string v(var);
  if (v.empty()) math_fail(ErrorCode::InvalidQuery);
  Expr diff = simplify(make_sub(lhs, rhs));
  std::vector<BigRat> coeffs;
  std::vector<BigRat> roots;
  if (extract_coeffs(diff, v, coeffs)) {
    if (coeffs.size() == 1) return coeffs[0].is_zero() ? "{}" : "{}";
    solve_poly(coeffs, roots);
    sort_unique_roots(roots);
    std::string out = "{";
    for (size_t i = 0; i < roots.size(); ++i) {
      if (i) out += ", ";
      out += format_root(roots[i]);
    }
    out += "}";
    return out;
  }

  // Non-polynomial equation: bracketed numeric root on the simplified expr.
  auto f = [&](double x) -> double {
    bool ok = false;
    const double val = eval_double(diff, v, x, ok);
    return ok ? val : std::numeric_limits<double>::quiet_NaN();
  };
  bool found = false;
  const int kSteps = 4096;
  double prev_x = -1000.0;
  double prev_f = f(prev_x);
  for (int i = 1; i <= kSteps && !found; ++i) {
    const double x = -1000.0 + (2000.0 * i) / kSteps;
    const double fx = f(x);
    if (std::isfinite(prev_f) && std::isfinite(fx) && prev_f * fx < 0.0) {
      double lo = prev_x, hi = x, flo = prev_f;
      for (int it = 0; it < 200; ++it) {
        const double mid = 0.5 * (lo + hi);
        const double fm = f(mid);
        if (!std::isfinite(fm)) break;
        if ((flo <= 0.0 && fm >= 0.0) || (flo >= 0.0 && fm <= 0.0)) hi = mid;
        else { lo = mid; flo = fm; }
      }
      const double root = 0.5 * (lo + hi);
      roots.push_back(BigRat(BigInt(static_cast<int64_t>(std::llround(root * 1e12))),
                             BigInt(static_cast<int64_t>(1000000000000LL))));
      found = true;
    }
    prev_x = x;
    prev_f = fx;
  }
  if (!found) return "{}";
  sort_unique_roots(roots);
  std::string out = "{";
  for (size_t i = 0; i < roots.size(); ++i) {
    if (i) out += ", ";
    out += format_double(std::stod(roots[i].str()));
  }
  out += "}";
  return out;
}

std::string solve_system(const std::vector<std::pair<Expr, Expr>>& equations,
                         const std::vector<std::string>& vars) {
  if (vars.empty() || vars.size() > kMaxMatrixDim ||
      equations.size() < vars.size() || equations.size() > kMaxMatrixDim) {
    math_fail(ErrorCode::InvalidQuery);
  }
  const size_t n = vars.size();
  // Each row: n coefficients + rhs.
  std::vector<std::vector<BigRat>> a(n, std::vector<BigRat>(n + 1, BigRat(0)));
  for (size_t r = 0; r < n; ++r) {
    Expr diff = simplify(make_sub(equations[r].first, equations[r].second));
    Poly p = poly::to_poly(diff, true);
    for (const auto& [m, c] : p) {
      int found = -1;
      for (size_t j = 0; j < n; ++j) {
        if (m.size() == 1 && m.count(vars[j]) && m.at(vars[j]) == 1) {
          found = static_cast<int>(j);
          break;
        }
      }
      if (found >= 0) a[r][static_cast<size_t>(found)] =
          a[r][static_cast<size_t>(found)] + c;
      else if (m.empty()) {
        a[r][n] = a[r][n] - c;
      } else {
        math_fail(ErrorCode::InvalidQuery);
      }
    }
  }
  // Exact rational Gaussian elimination with partial pivoting.
  for (size_t col = 0; col < n; ++col) {
    size_t pivot = col;
    while (pivot < n && a[pivot][col].is_zero()) ++pivot;
    if (pivot == n) math_fail(ErrorCode::InvalidQuery);
    std::swap(a[pivot], a[col]);
    const BigRat pv = a[col][col];
    for (size_t j = col; j <= n; ++j) a[col][j] = a[col][j] / pv;
    for (size_t r = 0; r < n; ++r) {
      if (r == col) continue;
      const BigRat factor = a[r][col];
      if (factor.is_zero()) continue;
      for (size_t j = col; j <= n; ++j) {
        a[r][j] = a[r][j] - factor * a[col][j];
      }
    }
    charge_ops(n);
  }
  std::string out = "[";
  for (size_t i = 0; i < n; ++i) {
    if (i) out += ", ";
    out += vars[i] + "=" + format_root(a[i][n]);
  }
  out += "]";
  return out;
}

} // namespace coproc::math