// coproc_proto — Co-Processor #2: symbolic + adaptive Simpson integration.
// SPDX-License-Identifier: Apache-2.0
#include "math_cas_poly.hpp"

#include "math_units.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>

namespace coproc::math {
namespace {

bool has_var(const Expr& e, const std::string& var) {
  if (!e) return false;
  if (e->kind == NodeKind::Sym) return e->name == var;
  for (const auto& a : e->args) {
    if (has_var(a, var)) return true;
  }
  return false;
}

bool is_const(const Expr& e, const std::string& var) { return !has_var(e, var); }

Expr integrate_rec(const Expr& e, const std::string& var) {
  if (is_const(e, var)) return make_mul({e, make_sym(var)});
  switch (e->kind) {
    case NodeKind::Sym:
      if (e->name == var) {
        return make_div(make_pow(make_sym(var), make_num(BigRat(2))),
                        make_num(BigRat(2)));
      }
      break;
    case NodeKind::Neg: return make_neg(integrate_rec(e->args[0], var));
    case NodeKind::Add: {
      std::vector<Expr> parts;
      for (const auto& a : e->args) parts.push_back(integrate_rec(a, var));
      return make_add(std::move(parts));
    }
    case NodeKind::Sub:
      return make_sub(integrate_rec(e->args[0], var),
                      integrate_rec(e->args[1], var));
    case NodeKind::Mul: {
      BigRat coeff(1);
      Expr rest = make_num(BigRat(1));
      std::vector<Expr> factors;
      for (const auto& a : e->args) {
        if (is_const(a, var)) {
          if (a->kind == NodeKind::Num) coeff = coeff * a->num;
          else factors.push_back(a);
        } else {
          factors.push_back(a);
        }
      }
      if (!factors.empty()) rest = factors.size() == 1
          ? factors[0]
          : make_mul(std::move(factors));
      if (rest->kind == NodeKind::Sym && rest->name == var &&
          !(coeff == BigRat(1))) {
        return make_mul({make_num(coeff),
                         make_div(make_pow(make_sym(var), make_num(BigRat(2))),
                                  make_num(BigRat(2)))});
      }
      if (coeff == BigRat(1)) return integrate_rec(rest, var);
      return make_mul({make_num(coeff), integrate_rec(rest, var)});
    }
    case NodeKind::Div:
      if (is_const(e->args[1], var)) {
        return make_div(integrate_rec(e->args[0], var), e->args[1]);
      }
      break;
    case NodeKind::Pow: {
      if (is_const(e->args[1], var) && e->args[0]->kind == NodeKind::Sym &&
          e->args[0]->name == var) {
        if (e->args[1]->kind == NodeKind::Num) {
          const BigRat& n = e->args[1]->num;
          if (n == BigRat(-1)) {
            return make_func(FuncId::Ln, make_func(FuncId::Abs, make_sym(var)));
          }
          if (n.is_integer()) {
            const BigRat np1 = n + BigRat(1);
            return make_div(make_pow(make_sym(var), make_num(np1)),
                            make_num(np1));
          }
        }
      }
      if (e->args[0]->kind == NodeKind::Sym && e->args[0]->name == "e" &&
          e->args[1]->kind == NodeKind::Sym && e->args[1]->name == var) {
        return make_func(FuncId::Exp, make_sym(var));
      }
      break;
    }
    case NodeKind::Func:
      if (e->args[0]->kind == NodeKind::Sym && e->args[0]->name == var) {
        switch (e->fn) {
          case FuncId::Sin:
            return make_neg(make_func(FuncId::Cos, make_sym(var)));
          case FuncId::Cos:
            return make_func(FuncId::Sin, make_sym(var));
          case FuncId::Exp:
            return make_func(FuncId::Exp, make_sym(var));
          case FuncId::Ln:
            return make_sub(make_mul({make_sym(var),
                                      make_func(FuncId::Ln, make_sym(var))}),
                            make_sym(var));
          case FuncId::Tan:
            return make_neg(make_func(FuncId::Ln,
                make_func(FuncId::Abs, make_func(FuncId::Cos, make_sym(var)))));
          case FuncId::Sqrt:
            if (e->args[0]->kind == NodeKind::Sym &&
                e->args[0]->name == var) {
              return make_mul({make_num(BigRat(BigInt(static_cast<int64_t>(2)), BigInt(static_cast<int64_t>(3)))),
                               make_pow(make_sym(var),
                                        make_num(BigRat(BigInt(static_cast<int64_t>(3)), BigInt(static_cast<int64_t>(2)))))});
            }
            break;
          default: break;
        }
      }
      break;
    default: break;
  }
  math_fail(ErrorCode::InvalidQuery);
}

Expr substitute(const Expr& e, const std::string& var, const BigRat& x) {
  if (!e) return e;
  switch (e->kind) {
    case NodeKind::Num: return e;
    case NodeKind::Sym:
      if (e->name == var) return make_num(x);
      return e;
    case NodeKind::Neg: return make_neg(substitute(e->args[0], var, x));
    case NodeKind::Add: {
      std::vector<Expr> parts;
      for (const auto& a : e->args) parts.push_back(substitute(a, var, x));
      return make_add(std::move(parts));
    }
    case NodeKind::Sub:
      return make_sub(substitute(e->args[0], var, x),
                      substitute(e->args[1], var, x));
    case NodeKind::Mul: {
      std::vector<Expr> factors;
      for (const auto& a : e->args) factors.push_back(substitute(a, var, x));
      return make_mul(std::move(factors));
    }
    case NodeKind::Div:
      return make_div(substitute(e->args[0], var, x),
                      substitute(e->args[1], var, x));
    case NodeKind::Pow:
      return make_pow(substitute(e->args[0], var, x),
                      substitute(e->args[1], var, x));
    case NodeKind::Func:
      return make_func(e->fn, substitute(e->args[0], var, x));
  }
  return e;
}

std::string format_fixed(double v) {
  if (std::fabs(v) < 5e-15) v = 0.0;
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%.15g", v);
  return std::string(buf);
}

double adaptive_simpson(const Expr& e, const std::string& var, double a,
                        double b, double eps, int depth) {
  if (depth > 30) math_fail(ErrorCode::LimitExceeded);
  auto f = [&](double x, bool& ok) {
    return eval_double(e, var, x, ok);
  };
  bool ok1 = false, ok2 = false, ok3 = false;
  const double fa = f(a, ok1);
  const double fb = f(b, ok2);
  const double mid = 0.5 * (a + b);
  const double fm = f(mid, ok3);
  if (!ok1 || !ok2 || !ok3) math_fail(ErrorCode::InvalidQuery);
  const double whole = (b - a) * (fa + 4.0 * fm + fb) / 6.0;
  const double left_mid = 0.5 * (a + mid);
  const double right_mid = 0.5 * (mid + b);
  bool okl = false, okr = false;
  const double flm = f(left_mid, okl);
  const double frm = f(right_mid, okr);
  if (!okl || !okr) math_fail(ErrorCode::InvalidQuery);
  const double left = (mid - a) * (fa + 4.0 * flm + fm) / 6.0;
  const double right = (b - mid) * (fm + 4.0 * frm + fb) / 6.0;
  const double delta = left + right - whole;
  if (std::fabs(delta) <= 15.0 * eps) return left + right + delta / 15.0;
  charge_ops(4);
  return adaptive_simpson(e, var, a, mid, eps / 2.0, depth + 1) +
         adaptive_simpson(e, var, mid, b, eps / 2.0, depth + 1);
}

} // namespace

Expr integrate(const Expr& e, std::string_view var) {
  const std::string v(var);
  if (v.empty()) math_fail(ErrorCode::InvalidQuery);
  return simplify(integrate_rec(e, v));
}

std::string integrate_definite(const Expr& e, std::string_view var,
                               const BigRat& a, const BigRat& b) {
  const std::string v(var);
  if (v.empty()) math_fail(ErrorCode::InvalidQuery);
  if (a.num().bit_length() > 1024 || a.den().bit_length() > 1024 ||
      b.num().bit_length() > 1024 || b.den().bit_length() > 1024) {
    math_fail(ErrorCode::LimitExceeded);
  }
  auto to_double = [](const BigRat& r) {
    const bool neg = r.num().negative();
    double out = 0.0;
    if (r.num().bit_length() < 1000) {
      out = static_cast<double>(r.num().abs().to_u64()) /
            static_cast<double>(r.den().to_u64());
    }
    return neg ? -out : out;
  };
  const double da = to_double(a);
  const double db = to_double(b);
  if (!std::isfinite(da) || !std::isfinite(db)) math_fail(ErrorCode::InvalidQuery);
  const double eps = 1e-12 * std::max(1.0, std::fabs(db - da));
  const double result = adaptive_simpson(e, v, da, db, eps, 0);
  if (!std::isfinite(result)) math_fail(ErrorCode::InvalidQuery);

  // Prefer exact endpoint substitution when both the antiderivative and the
  // endpoints are exact.  The numeric quadrature above remains the fallback
  // for transcendental antiderivatives such as ln(2).
  try {
    const Expr primitive = integrate(e, v);
    const Expr lo = simplify(substitute(primitive, v, a));
    const Expr hi = simplify(substitute(primitive, v, b));
    if (lo->kind == NodeKind::Num && hi->kind == NodeKind::Num) {
      return format_number(hi->num - lo->num);
    }
  } catch (const MathAbort& err) {
    if (err.code == ErrorCode::LimitExceeded ||
        err.code == ErrorCode::Timeout || err.code == ErrorCode::Cancelled) {
      throw;
    }
  }

  if (result == 0.0) return "0";
  return format_fixed(result);
}

} // namespace coproc::math