// coproc_proto — Co-Processor #2: canonical simplification + expansion.
// SPDX-License-Identifier: Apache-2.0
#include "math_cas_poly.hpp"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

namespace coproc::math {
namespace {

bool is_const(const Expr& e) { return poly::is_const_expr(e); }

std::string sort_key(const Expr& e) { return expr_string(e); }

bool try_numeric_func(FuncId fn, const BigRat& arg, BigRat& out) {
  if (!arg.is_integer() && !(arg == BigRat(0)) && !(arg == BigRat(1))) {
    return false;
  }
  if (fn == FuncId::Sqrt) {
    if (arg.num().negative()) return false;
    if (!arg.is_integer()) return false;
    if (arg.num().bit_length() > 63) return false;
    const uint64_t n = arg.num().to_u64();
    uint64_t r = 0;
    while (r * r < n) ++r;
    if (r * r == n) { out = BigRat(BigInt(r)); return true; }
    return false;
  }
  if (fn == FuncId::Abs) {
    out = arg.negative() ? -arg : arg;
    return true;
  }
  if (fn == FuncId::Ln && arg == BigRat(1)) { out = BigRat(0); return true; }
  if (fn == FuncId::Exp && arg == BigRat(0)) { out = BigRat(1); return true; }
  if (fn == FuncId::Log10 && arg == BigRat(1)) { out = BigRat(0); return true; }
  if (fn == FuncId::Sin && arg == BigRat(0)) { out = BigRat(0); return true; }
  if (fn == FuncId::Cos && arg == BigRat(0)) { out = BigRat(1); return true; }
  if (fn == FuncId::Tan && arg == BigRat(0)) { out = BigRat(0); return true; }
  if (fn == FuncId::Asin && arg == BigRat(0)) { out = BigRat(0); return true; }
  if (fn == FuncId::Acos && arg == BigRat(0)) {
    out = BigRat(BigInt(1), BigInt(2)); // pi/2 represented separately by caller
    return false;
  }
  if (fn == FuncId::Atan && arg == BigRat(0)) { out = BigRat(0); return true; }
  return false;
}

// Checks for a small integer power: x^n.
bool int_exp(const Expr& e, int64_t& out) {
  if (e->kind != NodeKind::Num || !e->num.is_integer()) return false;
  if (e->num.num().bit_length() > 20) return false;
  const bool neg = e->num.num().negative();
  const uint64_t mag = e->num.num().abs().to_u64();
  out = neg ? -static_cast<int64_t>(mag) : static_cast<int64_t>(mag);
  return true;
}

Expr fold_constants(const Expr& e) {
  if (e->kind == NodeKind::Func && is_const(e->args[0]) &&
      e->args[0]->kind == NodeKind::Num) {
    BigRat out;
    if (try_numeric_func(e->fn, e->args[0]->num, out)) return make_num(out);
    // Exact known pi values.
    if (e->args[0]->kind == NodeKind::Sym) {
      const std::string& n = e->args[0]->name;
      if (n == "pi") {
        if (e->fn == FuncId::Sin) return make_num(BigRat(0));
        if (e->fn == FuncId::Cos) return make_num(BigRat(-1));
        if (e->fn == FuncId::Tan) return make_num(BigRat(0));
      }
    }
    if (e->args[0]->kind == NodeKind::Mul) {
      BigRat coeff(1);
      bool has_pi = false;
      for (const auto& f : e->args[0]->args) {
        if (f->kind == NodeKind::Num) coeff = coeff * f->num;
        else if (f->kind == NodeKind::Sym && f->name == "pi") has_pi = true;
        else { has_pi = false; break; }
      }
      if (has_pi && coeff == BigRat(2) && e->fn == FuncId::Sin) {
        return make_num(BigRat(0));
      }
      if (has_pi && coeff == BigRat(2) && e->fn == FuncId::Cos) {
        return make_num(BigRat(-1));
      }
    }
  }
  if (e->kind == NodeKind::Func && e->fn == FuncId::Sqrt &&
      e->args[0]->kind == NodeKind::Pow) {
    int64_t n = 0;
    if (int_exp(e->args[0]->args[1], n) && n == 2) {
      return make_func(FuncId::Abs, e->args[0]->args[0]);
    }
  }
  return e;
}

bool is_zero_num(const Expr& e) {
  return e->kind == NodeKind::Num && e->num.is_zero();
}
bool is_one_num(const Expr& e) {
  return e->kind == NodeKind::Num && e->num == BigRat(1);
}

} // namespace

Expr simplify(const Expr& e) {
  if (!e) return e;
  switch (e->kind) {
    case NodeKind::Num:
    case NodeKind::Sym: return e;
    case NodeKind::Func: {
      Expr a = simplify(e->args[0]);
      Expr r = make_func(e->fn, a);
      return fold_constants(r);
    }
    case NodeKind::Neg: {
      Expr a = simplify(e->args[0]);
      if (a->kind == NodeKind::Num) return make_num(-a->num);
      if (a->kind == NodeKind::Neg) return a->args[0];
      return make_neg(a);
    }
    case NodeKind::Add:
    case NodeKind::Sub:
    case NodeKind::Mul:
    case NodeKind::Div:
    case NodeKind::Pow:
      break;
  }

  // Polynomial canonicalization catches ordinary +,-,*,/,^ integer cases and
  // gives deterministic term/factor ordering.
  Expr normalized = poly::normalize(e);
  if (normalized->kind != NodeKind::Func && normalized->kind != NodeKind::Sym) {
    try {
      poly::Poly p = poly::to_poly(normalized, true);
      if (p.size() <= tls_ast_node_limit() &&
             poly::poly_degree(p) <= tls_poly_degree_limit()) {
        Expr canonical = poly::from_poly(p);
        canonical = fold_constants(canonical);
        // Avoid regressing factored forms into huge expansions.
        if (expr_string(canonical).size() <= 16384) return canonical;
      }
    } catch (const MathAbort& err) {
      // Resource-cap/cancellation failures are terminal. Other math aborts
      // (e.g. opaque/fractional powers) fall through to local simplification.
      if (err.code == ErrorCode::LimitExceeded ||
          err.code == ErrorCode::Timeout ||
          err.code == ErrorCode::Cancelled) {
        throw;
      }
    }
  }

  switch (normalized->kind) {
    case NodeKind::Add: {
      std::vector<Expr> terms;
      for (const auto& a : normalized->args) terms.push_back(simplify(a));
      std::stable_sort(terms.begin(), terms.end(),
                       [](const Expr& a, const Expr& b) {
                         return sort_key(a) < sort_key(b);
                       });
      return make_add(std::move(terms));
    }
    case NodeKind::Mul: {
      std::vector<Expr> factors;
      for (const auto& a : normalized->args) factors.push_back(simplify(a));
      std::stable_sort(factors.begin(), factors.end(),
                       [](const Expr& a, const Expr& b) {
                         return sort_key(a) < sort_key(b);
                       });
      return make_mul(std::move(factors));
    }
    case NodeKind::Div: {
      Expr a = simplify(normalized->args[0]);
      Expr b = simplify(normalized->args[1]);
      if (b->kind == NodeKind::Num && b->num.is_zero()) {
        math_fail(ErrorCode::InvalidQuery);
      }
      if (a->kind == NodeKind::Num && b->kind == NodeKind::Num) {
        return make_num(a->num / b->num);
      }
      if (is_one_num(b)) return a;
      return make_div(a, b);
    }
    case NodeKind::Pow: {
      Expr a = simplify(normalized->args[0]);
      Expr b = simplify(normalized->args[1]);
      int64_t n = 0;
      if (int_exp(b, n)) {
        if (n == 0) return make_num(BigRat(1));
        if (n == 1) return a;
        if (a->kind == NodeKind::Num) return make_num(a->num.pow(n));
      }
      if (is_zero_num(b)) return make_num(BigRat(1));
      if (is_one_num(a)) return make_num(BigRat(1));
      return make_pow(a, b);
    }
    case NodeKind::Neg: return make_neg(simplify(normalized->args[0]));
    case NodeKind::Sub: return make_sub(simplify(normalized->args[0]),
                                        simplify(normalized->args[1]));
    case NodeKind::Func: return fold_constants(make_func(normalized->fn,
                                                         simplify(normalized->args[0])));
    case NodeKind::Num:
    case NodeKind::Sym: return normalized;
  }
  return normalized;
}

Expr expand(const Expr& e) {
  if (!e) return e;
  if (e->kind == NodeKind::Func) {
    return make_func(e->fn, expand(e->args[0]));
  }
  if (e->kind == NodeKind::Neg) return make_neg(expand(e->args[0]));
  try {
    poly::Poly p = poly::to_poly(e, true);
    if (p.size() > tls_ast_node_limit() ||
        poly::poly_degree(p) > tls_poly_degree_limit()) {
      math_fail(ErrorCode::LimitExceeded);
    }
    return poly::from_poly(p);
  } catch (const MathAbort& err) {
    if (err.code == ErrorCode::LimitExceeded ||
        err.code == ErrorCode::Timeout || err.code == ErrorCode::Cancelled) {
      throw;
    }
  }
  // Fallback: recursively expand children for non-polynomial operands.
  switch (e->kind) {
    case NodeKind::Add: {
      std::vector<Expr> parts;
      for (const auto& a : e->args) parts.push_back(expand(a));
      return poly::normalize(make_add(std::move(parts)));
    }
    case NodeKind::Sub: return poly::normalize(make_sub(expand(e->args[0]),
                                                         expand(e->args[1])));
    case NodeKind::Mul: {
      Expr out = make_num(BigRat(1));
      for (const auto& a : e->args) {
        Expr b = expand(a);
        out = expand(make_mul({out, b}));
        if (expr_string(out).size() > 65536) math_fail(ErrorCode::LimitExceeded);
      }
      return out;
    }
    case NodeKind::Div: return make_div(expand(e->args[0]), expand(e->args[1]));
    case NodeKind::Pow: return make_pow(expand(e->args[0]), expand(e->args[1]));
    default: return e;
  }
}

} // namespace coproc::math