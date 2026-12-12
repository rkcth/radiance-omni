// coproc_proto — Co-Processor #2: symbolic CAS internals.
// SPDX-License-Identifier: Apache-2.0
#ifndef COPROC_MATH_CAS_HPP
#define COPROC_MATH_CAS_HPP

#include "math_bigint.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace coproc::math {

inline constexpr size_t kMaxAstDepth = 64;
inline constexpr size_t kMaxAstNodes = 2048;
inline constexpr size_t kMaxPolyDegree = 64;
inline constexpr size_t kMaxMatrixDim = 16;

// Runtime caps for the current thread. Each stateless MathCoprocessor installs
// its configured limits via ScopedMathLimits; defaults are the hard maxima.
size_t& tls_ast_depth_limit();
size_t& tls_ast_node_limit();
size_t& tls_poly_degree_limit();

class ScopedMathLimits {
public:
  ScopedMathLimits(size_t ast_depth, size_t ast_nodes, size_t poly_degree);
  ~ScopedMathLimits();
  ScopedMathLimits(const ScopedMathLimits&) = delete;
  ScopedMathLimits& operator=(const ScopedMathLimits&) = delete;

private:
  size_t prev_depth_;
  size_t prev_nodes_;
  size_t prev_poly_;
};

enum class NodeKind : uint8_t {
  Num, Sym, Add, Sub, Mul, Div, Pow, Neg, Func
};

enum class FuncId : uint8_t {
  Sin, Cos, Tan, Asin, Acos, Atan, Exp, Ln, Log10, Sqrt, Abs
};

struct Node;
using Expr = std::shared_ptr<const Node>;

struct Node {
  NodeKind kind = NodeKind::Num;
  FuncId fn = FuncId::Sin;
  BigRat num;
  std::string name;
  std::vector<Expr> args;
};

bool func_from_name(std::string_view name, FuncId& out);
std::string_view func_name(FuncId fn);

Expr make_num(const BigRat& value);
Expr make_sym(std::string name);
Expr make_func(FuncId fn, Expr arg);
Expr make_neg(Expr a);
Expr make_add(std::vector<Expr> terms);
Expr make_mul(std::vector<Expr> factors);
Expr make_sub(Expr a, Expr b);
Expr make_div(Expr a, Expr b);
Expr make_pow(Expr a, Expr b);

// Strict recursive-descent parser (implicit multiplication, depth/node caps).
Expr parse_expression(std::string_view text);
std::string expr_string(const Expr& e);

Expr simplify(const Expr& e);
Expr expand(const Expr& e);
Expr differentiate(const Expr& e, std::string_view var);

// equation is supplied as already-separated lhs/rhs expressions.
std::string solve_equation(const Expr& lhs, const Expr& rhs,
                           std::string_view var);
std::string solve_system(const std::vector<std::pair<Expr, Expr>>& equations,
                         const std::vector<std::string>& vars);

Expr integrate(const Expr& e, std::string_view var);
std::string integrate_definite(const Expr& e, std::string_view var,
                               const BigRat& a, const BigRat& b);

// Numeric evaluator used by root polishing/definite integration.
double eval_double(const Expr& e, const std::string& var, double x, bool& ok);

// Matrix/vector parsing and exact operations. Dimension is 1 for vectors.
struct MatrixValue {
  size_t rows = 0;
  size_t cols = 0;
  std::vector<Expr> cell; // row-major, simplified exact expressions
  const Expr& at(size_t r, size_t c) const { return cell[r * cols + c]; }
  Expr& at(size_t r, size_t c) { return cell[r * cols + c]; }
};
MatrixValue parse_matrix(std::string_view text);
std::string matrix_string(const MatrixValue& m);
std::string matrix_det(const MatrixValue& m);
std::string matrix_inv(const MatrixValue& m);
std::string matrix_matmul(const MatrixValue& a, const MatrixValue& b);
std::string matrix_dot(const MatrixValue& a, const MatrixValue& b);
std::string matrix_cross(const MatrixValue& a, const MatrixValue& b);
std::string matrix_norm(const MatrixValue& a);

} // namespace coproc::math

#endif // COPROC_MATH_CAS_HPP