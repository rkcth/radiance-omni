// coproc_proto — Co-Processor #2: polynomial utilities (part 1).
// SPDX-License-Identifier: Apache-2.0
#include "math_cas_poly.hpp"

#include <algorithm>
#include <set>

namespace coproc::math::poly {

bool is_num(const Expr& e) { return e && e->kind == NodeKind::Num; }

bool is_const_expr(const Expr& e) {
  if (!e) return true;
  switch (e->kind) {
    case NodeKind::Num: return true;
    case NodeKind::Sym: return e->name == "pi" || e->name == "e";
    case NodeKind::Func:
      return e->args.empty() || is_const_expr(e->args[0]);
    default:
      for (const auto& a : e->args) {
        if (!is_const_expr(a)) return false;
      }
      return true;
  }
}

std::string monomial_key(const Monomial& m, const BigRat& coeff) {
  std::string out = "[" + coeff.str() + "]";
  for (const auto& [atom, exp] : m) {
    out += "{" + atom + "^" + BigInt(exp).str() + "}";
  }
  return out;
}

uint64_t poly_degree(const Poly& p) {
  uint64_t d = 0;
  for (const auto& [m, c] : p) {
    if (c.is_zero()) continue;
    uint64_t md = 0;
    for (const auto& [atom, e] : m) {
      if (e < 0) continue;
      md += static_cast<uint64_t>(e);
    }
    d = std::max(d, md);
  }
  return d;
}

uint64_t poly_terms(const Poly& p) { return p.size(); }

Poly add(const Poly& a, const Poly& b) {
  Poly out = a;
  for (const auto& [m, c] : b) {
    auto it = out.find(m);
    if (it == out.end()) out.emplace(m, c);
    else {
      BigRat v = it->second + c;
      if (v.is_zero()) out.erase(it);
      else it->second = v;
    }
  }
  charge_ops(out.size());
  return out;
}

Poly scale(const Poly& a, const BigRat& k) {
  Poly out;
  for (const auto& [m, c] : a) {
    BigRat v = c * k;
    if (!v.is_zero()) out.emplace(m, v);
  }
  charge_ops(out.size());
  return out;
}

Poly mul(const Poly& a, const Poly& b) {
  if (a.empty() || b.empty()) return {};
  if (a.size() > tls_ast_node_limit() || b.size() > tls_ast_node_limit() ||
      a.size() * b.size() > tls_ast_node_limit()) {
    math_fail(ErrorCode::LimitExceeded);
  }
  Poly out;
  for (const auto& [ma, ca] : a) {
    for (const auto& [mb, cb] : b) {
      Monomial m = ma;
      for (const auto& [atom, e] : mb) m[atom] += e;
      for (auto it = m.begin(); it != m.end();) {
        if (it->second == 0) it = m.erase(it); else ++it;
      }
      BigRat c = ca * cb;
      auto it = out.find(m);
      if (it == out.end()) out.emplace(std::move(m), c);
      else {
        BigRat v = it->second + c;
        if (v.is_zero()) out.erase(it);
        else it->second = v;
      }
    }
    charge_ops(b.size());
  }
  if (out.size() > tls_ast_node_limit() || poly_degree(out) > tls_poly_degree_limit()) {
    math_fail(ErrorCode::LimitExceeded);
  }
  return out;
}

Poly pow_int(const Poly& a, int64_t exp) {
  if (exp == 0) return Poly{{Monomial{}, BigRat(1)}};
  if (exp < 0) {
    if (a.size() != 1 || a.begin()->first.empty()) {
      // General rational expressions are represented as atoms; negative
      // powers remain valid only for nonzero rational constants.
      if (a.size() == 1 && a.begin()->first.empty()) {
        return Poly{{Monomial{}, a.begin()->second.pow(exp)}};
      }
      math_fail(ErrorCode::InvalidQuery);
    }
    const auto& [m, c] = *a.begin();
    Monomial inv;
    for (const auto& [atom, e] : m) inv[atom] = -e;
    return Poly{{inv, c.pow(exp)}};
  }
  if (exp > static_cast<int64_t>(tls_poly_degree_limit())) {
    // Check whether the actual polynomial can survive the degree cap.
    const uint64_t deg = poly_degree(a);
    if (deg != 0 && exp * deg > tls_poly_degree_limit()) {
      math_fail(ErrorCode::LimitExceeded);
    }
    if (a.size() > 1) math_fail(ErrorCode::LimitExceeded);
  }
  Poly result{{Monomial{}, BigRat(1)}};
  Poly base = a;
  uint64_t e = static_cast<uint64_t>(exp);
  while (e) {
    if (e & 1) result = mul(result, base);
    e >>= 1;
    if (e) base = mul(base, base);
    if (poly_degree(result) > tls_poly_degree_limit() ||
        result.size() > tls_ast_node_limit()) {
      math_fail(ErrorCode::LimitExceeded);
    }
  }
  return result;
}

Poly to_poly(const Expr& e, bool expand_powers) {
  DepthGuard depth;
  if (!e) return {};
  switch (e->kind) {
    case NodeKind::Num: {
      Poly p;
      if (!e->num.is_zero()) p.emplace(Monomial{}, e->num);
      return p;
    }
    case NodeKind::Sym: {
      Poly p;
      p[Monomial{{e->name, 1}}] = BigRat(1);
      return p;
    }
    case NodeKind::Func: {
      Poly p;
      const std::string atom = expr_string(e);
      p[Monomial{{atom, 1}}] = BigRat(1);
      return p;
    }
    case NodeKind::Neg: return scale(to_poly(e->args[0], expand_powers), BigRat(-1));
    case NodeKind::Add:
    case NodeKind::Sub: {
      Poly out = to_poly(e->args[0], expand_powers);
      for (size_t i = 1; i < e->args.size(); ++i) {
        Poly t = to_poly(e->args[i], expand_powers);
        if (e->kind == NodeKind::Sub) t = scale(t, BigRat(-1));
        out = add(out, t);
      }
      return out;
    }
    case NodeKind::Mul: {
      Poly out{{Monomial{}, BigRat(1)}};
      for (const auto& a : e->args) out = mul(out, to_poly(a, expand_powers));
      return out;
    }
    case NodeKind::Div: {
      Poly a = to_poly(e->args[0], expand_powers);
      if (e->args[1]->kind == NodeKind::Num) {
        if (e->args[1]->num.is_zero()) math_fail(ErrorCode::InvalidQuery);
        return scale(a, BigRat(1) / e->args[1]->num);
      }
      Poly b = to_poly(e->args[1], expand_powers);
      if (b.size() == 1 && b.begin()->first.empty()) {
        if (b.begin()->second.is_zero()) math_fail(ErrorCode::InvalidQuery);
        return scale(a, BigRat(1) / b.begin()->second);
      }
      Poly p;
      const std::string atom = "(" + expr_string(make_div(from_poly(a), from_poly(b))) + ")^(-1)";
      p[Monomial{{atom, 1}}] = BigRat(1);
      return mul(a, p);
    }
    case NodeKind::Pow: {
      if (e->args[1]->kind == NodeKind::Num && e->args[1]->num.is_integer()) {
        Poly base = to_poly(e->args[0], expand_powers);
        if (e->args[1]->num.num().bit_length() > 63) {
          math_fail(ErrorCode::LimitExceeded);
        }
        const bool neg = e->args[1]->num.num().negative();
        const uint64_t mag = e->args[1]->num.num().abs().to_u64();
        if (mag > tls_poly_degree_limit() &&
            (base.size() > 1 || neg || poly_degree(base) != 0)) {
          math_fail(ErrorCode::LimitExceeded);
        }
        return pow_int(base, neg ? -static_cast<int64_t>(mag)
                                 : static_cast<int64_t>(mag));
      }
      Poly p;
      p[Monomial{{expr_string(e), 1}}] = BigRat(1);
      return p;
    }
  }
  return {};
}

Expr from_poly(const Poly& p) {
  if (p.empty()) return make_num(BigRat(0));
  std::vector<Expr> terms;
  for (const auto& [m, coeff] : p) {
    std::vector<Expr> factors;
    if (!(coeff == BigRat(1)) || m.empty()) factors.push_back(make_num(coeff));
    for (const auto& [atom, exp] : m) {
      Expr a;
      // Atom strings are canonical printer output; re-parse them so the
      // resulting AST stays fully structured.
      a = parse_expression(atom);
      if (exp != 1) a = make_pow(a, make_num(BigRat(exp)));
      factors.push_back(std::move(a));
    }
    if (factors.empty()) terms.push_back(make_num(BigRat(1)));
    else if (factors.size() == 1) terms.push_back(std::move(factors[0]));
    else terms.push_back(make_mul(std::move(factors)));
  }
  Expr out = terms.size() == 1 ? terms[0] : make_add(std::move(terms));
  return normalize(out);
}

Expr normalize(const Expr& e) {
  if (!e) return e;
  switch (e->kind) {
    case NodeKind::Num:
    case NodeKind::Sym: return e;
    case NodeKind::Func:
      return make_func(e->fn, normalize(e->args[0]));
    case NodeKind::Neg: {
      Expr a = normalize(e->args[0]);
      if (a->kind == NodeKind::Num) return make_num(-a->num);
      return make_neg(a);
    }
    case NodeKind::Add: {
      BigRat constant;
      std::vector<Expr> flat;
      for (const auto& arg : e->args) {
        Expr a = normalize(arg);
        if (a->kind == NodeKind::Add) {
          for (auto& sub : a->args) flat.push_back(sub);
        } else {
          flat.push_back(a);
        }
      }
      std::vector<Expr> out;
      for (auto& a : flat) {
        if (a->kind == NodeKind::Num) constant = constant + a->num;
        else out.push_back(a);
      }
      if (!(constant == BigRat(0)) || out.empty()) out.push_back(make_num(constant));
      return out.size() == 1 ? out[0] : make_add(std::move(out));
    }
    case NodeKind::Sub: {
      Expr a = normalize(e->args[0]);
      Expr b = normalize(e->args[1]);
      if (a->kind == NodeKind::Num && b->kind == NodeKind::Num) {
        return make_num(a->num - b->num);
      }
      if (b->kind == NodeKind::Num) return make_sub(a, b);
      return make_add({a, make_neg(b)});
    }
    case NodeKind::Mul: {
      BigRat coeff(1);
      std::vector<Expr> factors;
      std::vector<Expr> flat;
      for (const auto& arg : e->args) {
        Expr a = normalize(arg);
        if (a->kind == NodeKind::Mul) {
          for (auto& sub : a->args) flat.push_back(sub);
        } else {
          flat.push_back(a);
        }
      }
      for (auto& a : flat) {
        if (a->kind == NodeKind::Num) coeff = coeff * a->num;
        else if (a->kind == NodeKind::Neg) {
          coeff = -coeff;
          factors.push_back(a->args[0]);
        } else {
          factors.push_back(a);
        }
      }
      if (coeff.is_zero()) return make_num(BigRat(0));
      if (!(coeff == BigRat(1))) factors.insert(factors.begin(), make_num(coeff));
      if (factors.empty()) return make_num(BigRat(1));
      if (factors.size() == 1) return factors[0];
      return make_mul(std::move(factors));
    }
    case NodeKind::Div: {
      Expr a = normalize(e->args[0]);
      Expr b = normalize(e->args[1]);
      if (b->kind == NodeKind::Num) {
        if (b->num.is_zero()) math_fail(ErrorCode::InvalidQuery);
        if (a->kind == NodeKind::Num) return make_num(a->num / b->num);
        if (a->kind == NodeKind::Mul) {
          std::vector<Expr> factors = a->args;
          factors.push_back(make_num(BigRat(1) / b->num));
          return normalize(make_mul(std::move(factors)));
        }
        if (b->num == BigRat(1)) return a;
        return make_div(a, b);
      }
      if (a->kind == NodeKind::Num && a->num.is_zero()) return make_num(BigRat(0));
      return make_div(a, b);
    }
    case NodeKind::Pow: {
      Expr a = normalize(e->args[0]);
      Expr b = normalize(e->args[1]);
      if (a->kind == NodeKind::Num && b->kind == NodeKind::Num) {
        if (b->num.is_integer() && b->num.num().bit_length() <= 20) {
          const int64_t n = b->num.num().negative()
              ? -static_cast<int64_t>(b->num.num().abs().to_u64())
              : static_cast<int64_t>(b->num.num().to_u64());
          return make_num(a->num.pow(n));
        }
      }
      if (b->kind == NodeKind::Num && b->num == BigRat(1)) return a;
      if (b->kind == NodeKind::Num && b->num.is_zero()) return make_num(BigRat(1));
      return make_pow(a, b);
    }
  }
  return e;
}

} // namespace coproc::math::poly