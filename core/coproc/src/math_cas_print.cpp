// coproc_proto — Co-Processor #2: canonical AST printer.
// SPDX-License-Identifier: Apache-2.0
#include "math_cas.hpp"

namespace coproc::math {
namespace {

int precedence(const Expr& e) {
  switch (e->kind) {
    case NodeKind::Add: case NodeKind::Sub: return 1;
    case NodeKind::Mul: return 2;
    case NodeKind::Div: return 3;
    case NodeKind::Neg: return 4;
    case NodeKind::Pow: return 5;
    default: return 6;
  }
}

// One shared depth counter for both constructor and destructor. (A
// function-local static in each member would be two distinct variables.)
thread_local int tls_print_depth = 0;

struct DepthGuard {
  DepthGuard() {
    if (++tls_print_depth > static_cast<int>(tls_ast_depth_limit())) {
      --tls_print_depth;
      math_fail(ErrorCode::LimitExceeded);
    }
  }
  ~DepthGuard() { --tls_print_depth; }
};

} // namespace

std::string expr_string(const Expr& e) {
  DepthGuard depth;
  if (!e) return "";
  switch (e->kind) {
    case NodeKind::Num: return e->num.str();
    case NodeKind::Sym: return e->name;
    case NodeKind::Func: return std::string(func_name(e->fn)) + "(" +
                                expr_string(e->args[0]) + ")";
    case NodeKind::Neg: return "-(" + expr_string(e->args[0]) + ")";
    case NodeKind::Pow: {
      const std::string base = expr_string(e->args[0]);
      const std::string exp = expr_string(e->args[1]);
      const bool par_base = precedence(e->args[0]) < precedence(e);
      return (par_base ? "(" + base + ")" : base) + "^(" + exp + ")";
    }
    case NodeKind::Add:
    case NodeKind::Mul: {
      const bool mul = e->kind == NodeKind::Mul;
      std::string out;
      for (size_t i = 0; i < e->args.size(); ++i) {
        const bool need_par = precedence(e->args[i]) < precedence(e);
        std::string part = expr_string(e->args[i]);
        if (need_par) part = "(" + part + ")";
        if (i) out += mul ? "*" : "+";
        out += part;
      }
      return out;
    }
    case NodeKind::Sub: {
      std::string a = expr_string(e->args[0]);
      std::string b = expr_string(e->args[1]);
      if (precedence(e->args[0]) < precedence(e)) a = "(" + a + ")";
      if (precedence(e->args[1]) <= precedence(e)) b = "(" + b + ")";
      return a + "-" + b;
    }
    case NodeKind::Div: {
      std::string a = expr_string(e->args[0]);
      std::string b = expr_string(e->args[1]);
      if (precedence(e->args[0]) < precedence(e)) a = "(" + a + ")";
      if (precedence(e->args[1]) <= precedence(e)) b = "(" + b + ")";
      return a + "/" + b;
    }
  }
  return "";
}

} // namespace coproc::math}
