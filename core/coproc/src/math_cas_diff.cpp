// coproc_proto — Co-Processor #2: symbolic differentiation + numeric eval.
// SPDX-License-Identifier: Apache-2.0
#include "math_cas_poly.hpp"

#include <cmath>
#include <limits>
#include <string>

namespace coproc::math {
namespace {

Expr d(const Expr& e, const std::string& var) {
  if (!e) return make_num(BigRat(0));
  switch (e->kind) {
    case NodeKind::Num: return make_num(BigRat(0));
    case NodeKind::Sym:
      return e->name == var ? make_num(BigRat(1)) : make_num(BigRat(0));
    case NodeKind::Neg: return make_neg(d(e->args[0], var));
    case NodeKind::Add: {
      std::vector<Expr> parts;
      for (const auto& a : e->args) parts.push_back(d(a, var));
      return make_add(std::move(parts));
    }
    case NodeKind::Sub:
      return make_sub(d(e->args[0], var), d(e->args[1], var));
    case NodeKind::Mul: {
      std::vector<Expr> terms;
      for (size_t i = 0; i < e->args.size(); ++i) {
        std::vector<Expr> factors;
        for (size_t j = 0; j < e->args.size(); ++j) {
          factors.push_back(j == i ? d(e->args[j], var) : e->args[j]);
        }
        terms.push_back(make_mul(std::move(factors)));
      }
      return make_add(std::move(terms));
    }
    case NodeKind::Div: {
      const Expr& u = e->args[0];
      const Expr& v = e->args[1];
      Expr num = make_sub(make_mul({d(u, var), v}),
                          make_mul({u, d(v, var)}));
      Expr den = make_pow(v, make_num(BigRat(2)));
      return make_div(num, den);
    }
    case NodeKind::Pow: {
      const Expr& u = e->args[0];
      const Expr& v = e->args[1];
      // u^v = exp(v*ln u)
      Expr general = make_mul({make_pow(u, v),
                               d(make_mul({v, make_func(FuncId::Ln, u)}), var)});
      if (v->kind == NodeKind::Num && v->num.is_integer()) {
        Expr power_rule = make_mul(
            {v, make_pow(u, make_num(v->num - BigRat(1))), d(u, var)});
        return power_rule;
      }
      if (u->kind == NodeKind::Sym && u->name == "e") {
        return make_mul({make_pow(u, v), d(v, var)});
      }
      return general;
    }
    case NodeKind::Func: {
      const Expr& a = e->args[0];
      Expr da = d(a, var);
      Expr factor;
      switch (e->fn) {
        case FuncId::Sin: factor = make_func(FuncId::Cos, a); break;
        case FuncId::Cos: factor = make_neg(make_func(FuncId::Sin, a)); break;
        case FuncId::Tan:
          factor = make_div(make_num(BigRat(1)),
                            make_pow(make_func(FuncId::Cos, a),
                                     make_num(BigRat(2))));
          break;
        case FuncId::Asin:
          factor = make_div(make_num(BigRat(1)),
                            make_func(FuncId::Sqrt,
                                      make_sub(make_num(BigRat(1)),
                                               make_pow(a, make_num(BigRat(2))))));
          break;
        case FuncId::Acos:
          factor = make_neg(make_div(
              make_num(BigRat(1)),
              make_func(FuncId::Sqrt,
                        make_sub(make_num(BigRat(1)),
                                 make_pow(a, make_num(BigRat(2)))))));
          break;
        case FuncId::Atan:
          factor = make_div(make_num(BigRat(1)),
                            make_add({make_num(BigRat(1)),
                                      make_pow(a, make_num(BigRat(2)))}));
          break;
        case FuncId::Exp: factor = make_func(FuncId::Exp, a); break;
        case FuncId::Ln:
          factor = make_div(make_num(BigRat(1)), a);
          break;
        case FuncId::Log10:
          factor = make_div(
              make_num(BigRat(1)),
              make_mul({a, make_func(FuncId::Ln, make_num(BigRat(10)))}));
          break;
        case FuncId::Sqrt:
          factor = make_div(
              make_num(BigRat(1)),
              make_mul({make_num(BigRat(2)), make_func(FuncId::Sqrt, a)}));
          break;
        case FuncId::Abs:
          factor = make_div(a, make_func(FuncId::Abs, a));
          break;
      }
      return make_mul({factor, da});
    }
  }
  return make_num(BigRat(0));
}

double eval_rec(const Expr& e, const std::string& var, double x, bool& ok) {
  if (!e || !ok) return 0.0;
  switch (e->kind) {
    case NodeKind::Num: {
      if (e->num.den().bit_length() > 63 || e->num.num().bit_length() > 63) {
        ok = false;
        return 0.0;
      }
      const bool nneg = e->num.num().negative();
      const uint64_t nm = e->num.num().abs().to_u64();
      const uint64_t dm = e->num.den().to_u64();
      if (dm == 0) { ok = false; return 0.0; }
      const double v = static_cast<double>(nm) / static_cast<double>(dm);
      return nneg ? -v : v;
    }
    case NodeKind::Sym:
      if (e->name == var) return x;
      if (e->name == "pi") return std::acos(-1.0);
      if (e->name == "e") return std::exp(1.0);
      ok = false;
      return 0.0;
    case NodeKind::Neg: return -eval_rec(e->args[0], var, x, ok);
    case NodeKind::Add: {
      double v = 0.0;
      for (const auto& a : e->args) v += eval_rec(a, var, x, ok);
      return v;
    }
    case NodeKind::Sub:
      return eval_rec(e->args[0], var, x, ok) - eval_rec(e->args[1], var, x, ok);
    case NodeKind::Mul: {
      double v = 1.0;
      for (const auto& a : e->args) v *= eval_rec(a, var, x, ok);
      return v;
    }
    case NodeKind::Div: {
      const double den = eval_rec(e->args[1], var, x, ok);
      if (den == 0.0) { ok = false; return 0.0; }
      return eval_rec(e->args[0], var, x, ok) / den;
    }
    case NodeKind::Pow: {
      const double a = eval_rec(e->args[0], var, x, ok);
      const double b = eval_rec(e->args[1], var, x, ok);
      return std::pow(a, b);
    }
    case NodeKind::Func: {
      const double a = eval_rec(e->args[0], var, x, ok);
      switch (e->fn) {
        case FuncId::Sin: return std::sin(a);
        case FuncId::Cos: return std::cos(a);
        case FuncId::Tan: return std::tan(a);
        case FuncId::Asin: return std::asin(a);
        case FuncId::Acos: return std::acos(a);
        case FuncId::Atan: return std::atan(a);
        case FuncId::Exp: return std::exp(a);
        case FuncId::Ln: return std::log(a);
        case FuncId::Log10: return std::log10(a);
        case FuncId::Sqrt: return std::sqrt(a);
        case FuncId::Abs: return std::fabs(a);
      }
      break;
    }
  }
  return 0.0;
}

} // namespace

Expr differentiate(const Expr& e, std::string_view var) {
  const std::string v(var);
  if (v.empty()) math_fail(ErrorCode::InvalidQuery);
  return simplify(d(e, v));
}

double eval_double(const Expr& e, const std::string& var, double x, bool& ok) {
  ok = true;
  const double v = eval_rec(e, var, x, ok);
  if (!std::isfinite(v)) ok = false;
  return v;
}

} // namespace coproc::math

namespace coproc::math::poly {

// Polynomial long-division helper used by solve/expand.
Poly divmod(const Poly& num, const Poly& den, const std::string& var,
            Poly& remainder) {
  auto var_deg = [&](const Poly& p) -> int64_t {
    int64_t d = 0;
    for (const auto& [m, c] : p) {
      if (c.is_zero()) continue;
      auto it = m.find(var);
      if (it != m.end()) d = std::max(d, it->second);
    }
    return d;
  };
  Poly rem = num;
  Poly quot;
  int64_t guard = 0;
  while (!rem.empty() && guard++ < 100000) {
    const int64_t rd = var_deg(rem);
    const int64_t dd = var_deg(den);
    if (rd < dd || dd == 0) break;
    Monomial lead_m;
    BigRat lead_c;
    for (const auto& [m, c] : rem) {
      auto it = m.find(var);
      const int64_t d = it == m.end() ? 0 : it->second;
      if (d == rd) { lead_m = m; lead_c = c; break; }
    }
    Monomial den_lm;
    BigRat den_lc;
    for (const auto& [m, c] : den) {
      auto it = m.find(var);
      const int64_t d = it == m.end() ? 0 : it->second;
      if (d == dd) { den_lm = m; den_lc = c; break; }
    }
    if (den_lc.is_zero()) break;
    Monomial qm;
    for (const auto& [atom, e] : lead_m) {
      auto it = den_lm.find(atom);
      const int64_t de = it == den_lm.end() ? 0 : it->second;
      if (e > de) qm[atom] = e - de;
    }
    const BigRat qc = lead_c / den_lc;
    quot[qm] = quot[qm] + qc;
    Poly term{{qm, qc}};
    rem = add(rem, scale(mul(den, term), BigRat(-1)));
  }
  remainder = rem;
  return quot;
}

bool same_poly(const Poly& a, const Poly& b) {
  Poly d = add(a, scale(b, BigRat(-1)));
  return d.empty();
}

} // namespace coproc::math::poly