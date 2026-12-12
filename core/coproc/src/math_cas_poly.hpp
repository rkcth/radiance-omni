// coproc_proto — Co-Processor #2: canonical polynomial utilities.
// SPDX-License-Identifier: Apache-2.0
#ifndef COPROC_MATH_CAS_POLY_HPP
#define COPROC_MATH_CAS_POLY_HPP

#include "math_cas.hpp"

#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace coproc::math::poly {

// Sparse polynomial over symbolic atoms. Atom names are canonical expression
// strings (e.g. "x", "sin(x)", "(x+1)^(-1)").
using Monomial = std::map<std::string, int64_t>;
using Poly = std::map<Monomial, BigRat>;

inline int& tls_depth() {
  static thread_local int depth = 0;
  return depth;
}
struct DepthGuard {
  DepthGuard() {
    if (++tls_depth() > static_cast<int>(tls_ast_depth_limit())) {
      --tls_depth();
      math_fail(ErrorCode::LimitExceeded);
    }
  }
  ~DepthGuard() { --tls_depth(); }
  DepthGuard(const DepthGuard&) = delete;
  DepthGuard& operator=(const DepthGuard&) = delete;
};

bool is_num(const Expr& e);
bool is_const_expr(const Expr& e); // no free symbols except pi/e constants

// Converts polynomial-like expressions. Non-polynomial subexpressions are
// treated as opaque atoms. Throws LimitExceeded when expansion degree/nodes
// exceed caps.
Poly to_poly(const Expr& e, bool expand_powers = true);
Expr from_poly(const Poly& p);
Expr normalize(const Expr& e);

Poly add(const Poly& a, const Poly& b);
Poly mul(const Poly& a, const Poly& b);
Poly scale(const Poly& a, const BigRat& k);
Poly pow_int(const Poly& a, int64_t exp);

uint64_t poly_degree(const Poly& p);
uint64_t poly_terms(const Poly& p);
std::string monomial_key(const Monomial& m, const BigRat& coeff);

Poly divmod(const Poly& num, const Poly& den, const std::string& var,
            Poly& remainder);
bool same_poly(const Poly& a, const Poly& b);

} // namespace coproc::math::poly

#endif // COPROC_MATH_CAS_POLY_HPP