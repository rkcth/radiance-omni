// coproc_proto — Co-Processor #2: compact exact matrices and vectors.
// SPDX-License-Identifier: Apache-2.0
#include "math_cas_poly.hpp"

#include <algorithm>
#include <cctype>
#include <string>
#include <string_view>
#include <vector>

namespace coproc::math {
namespace {

std::string trim(std::string_view s) {
  size_t b = 0, e = s.size();
  while (b < e && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
  while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
  return std::string(s.substr(b, e - b));
}

bool split_top_level(std::string_view body, char delim, std::vector<std::string>& out) {
  out.clear();
  size_t start = 0;
  int depth = 0;
  for (size_t i = 0; i <= body.size(); ++i) {
    const char c = i < body.size() ? body[i] : delim;
    if (c == '[' || c == '(' || c == '{') ++depth;
    else if (c == ']' || c == ')' || c == '}') --depth;
    if (i == body.size() || (c == delim && depth == 0)) {
      out.push_back(trim(body.substr(start, i - start)));
      start = i + 1;
    }
  }
  return !out.empty();
}

MatrixValue build_matrix(const std::vector<std::vector<std::string>>& rows) {
  if (rows.empty() || rows.size() > kMaxMatrixDim || rows[0].empty() ||
      rows[0].size() > kMaxMatrixDim) {
    math_fail(ErrorCode::LimitExceeded);
  }
  MatrixValue m;
  m.rows = rows.size();
  m.cols = rows[0].size();
  for (const auto& row : rows) {
    if (row.size() != m.cols) math_fail(ErrorCode::InvalidQuery);
    for (const auto& cell : row) {
      if (cell.empty()) math_fail(ErrorCode::InvalidQuery);
      m.cell.push_back(simplify(parse_expression(cell)));
    }
  }
  return m;
}

Expr determinant_rec(const MatrixValue& m) {
  const size_t n = m.rows;
  if (n == 1) return m.at(0, 0);
  if (n == 2) {
    return simplify(make_sub(make_mul({m.at(0, 0), m.at(1, 1)}),
                             make_mul({m.at(0, 1), m.at(1, 0)})));
  }
  std::vector<Expr> terms;
  for (size_t col = 0; col < n; ++col) {
    if (m.at(0, col)->kind == NodeKind::Num && m.at(0, col)->num.is_zero()) {
      continue;
    }
    MatrixValue sub;
    sub.rows = n - 1;
    sub.cols = n - 1;
    for (size_t r = 1; r < n; ++r) {
      for (size_t c = 0; c < n; ++c) {
        if (c != col) sub.cell.push_back(m.at(r, c));
      }
    }
    Expr term = make_mul({m.at(0, col), determinant_rec(sub)});
    terms.push_back((col & 1) ? make_neg(term) : term);
    charge_ops();
  }
  if (terms.empty()) return make_num(BigRat(0));
  return simplify(make_add(std::move(terms)));
}

} // namespace

MatrixValue parse_matrix(std::string_view text) {
  const std::string s = trim(text);
  if (s.size() < 2) math_fail(ErrorCode::InvalidQuery);
  const char open = s.front();
  const char close = s.back();
  if (!((open == '[' && close == ']') || (open == '{' && close == '}') ||
        (open == '(' && close == ')'))) {
    math_fail(ErrorCode::InvalidQuery);
  }
  const std::string body = s.substr(1, s.size() - 2);
  if (body.empty()) math_fail(ErrorCode::InvalidQuery);
  // Matrix rows use ';'. If absent, decide between a single row [..] and
  // comma-separated rows [[..],[..]].
  if (body.find(';') != std::string::npos) {
    std::vector<std::string> row_text;
    if (!split_top_level(body, ';', row_text)) math_fail(ErrorCode::InvalidQuery);
    std::vector<std::vector<std::string>> rows;
    for (const std::string& rt : row_text) {
      std::string r = trim(rt);
      if (r.size() >= 2 && r.front() == '[' && r.back() == ']') {
        r = r.substr(1, r.size() - 2);
      }
      std::vector<std::string> cells;
      split_top_level(r, ',', cells);
      rows.push_back(std::move(cells));
    }
    return build_matrix(rows);
  }
  if (open == '[' && body.front() == '[') {
    std::vector<std::string> row_text;
    split_top_level(body, ',', row_text);
    std::vector<std::vector<std::string>> rows;
    for (const std::string& rt : row_text) {
      std::string r = trim(rt);
      if (r.size() < 2 || r.front() != '[' || r.back() != ']') {
        math_fail(ErrorCode::InvalidQuery);
      }
      std::vector<std::string> cells;
      split_top_level(r.substr(1, r.size() - 2), ',', cells);
      rows.push_back(std::move(cells));
    }
    return build_matrix(rows);
  }
  std::vector<std::string> cells;
  split_top_level(body, ',', cells);
  return build_matrix({cells});
}

std::string matrix_string(const MatrixValue& m) {
  std::string out = "[";
  for (size_t r = 0; r < m.rows; ++r) {
    if (r) out += "; ";
    for (size_t c = 0; c < m.cols; ++c) {
      if (c) out += ", ";
      out += expr_string(m.at(r, c));
    }
  }
  out += "]";
  return out;
}

std::string matrix_det(const MatrixValue& m) {
  if (m.rows != m.cols) math_fail(ErrorCode::InvalidQuery);
  if (m.rows > kMaxMatrixDim) math_fail(ErrorCode::LimitExceeded);
  return expr_string(simplify(determinant_rec(m)));
}

std::string matrix_inv(const MatrixValue& m) {
  if (m.rows != m.cols) math_fail(ErrorCode::InvalidQuery);
  const size_t n = m.rows;
  if (n == 0 || n > kMaxMatrixDim) math_fail(ErrorCode::InvalidQuery);
  // Gauss-Jordan on an augmented matrix of exact expressions.
  std::vector<std::vector<Expr>> a(n, std::vector<Expr>(2 * n));
  for (size_t r = 0; r < n; ++r) {
    for (size_t c = 0; c < n; ++c) a[r][c] = m.at(r, c);
    for (size_t c = 0; c < n; ++c) {
      a[r][n + c] = make_num(BigRat(static_cast<int64_t>(r == c ? 1 : 0)));
    }
  }
  for (size_t col = 0; col < n; ++col) {
    size_t pivot = col;
    while (pivot < n) {
      Expr p = simplify(a[pivot][col]);
      if (!(p->kind == NodeKind::Num && p->num.is_zero())) break;
      ++pivot;
    }
    if (pivot == n) math_fail(ErrorCode::InvalidQuery);
    std::swap(a[pivot], a[col]);
    Expr pv = a[col][col];
    for (size_t j = 0; j < 2 * n; ++j) a[col][j] = simplify(make_div(a[col][j], pv));
    for (size_t r = 0; r < n; ++r) {
      if (r == col) continue;
      Expr factor = a[r][col];
      if (factor->kind == NodeKind::Num && factor->num.is_zero()) continue;
      for (size_t j = 0; j < 2 * n; ++j) {
        a[r][j] = simplify(make_sub(a[r][j], make_mul({factor, a[col][j]})));
      }
    }
    charge_ops(n);
  }
  MatrixValue out;
  out.rows = out.cols = n;
  for (size_t r = 0; r < n; ++r) {
    for (size_t c = 0; c < n; ++c) out.cell.push_back(simplify(a[r][n + c]));
  }
  return matrix_string(out);
}

std::string matrix_matmul(const MatrixValue& a, const MatrixValue& b) {
  if (a.cols != b.rows) math_fail(ErrorCode::InvalidQuery);
  MatrixValue out;
  out.rows = a.rows;
  out.cols = b.cols;
  for (size_t r = 0; r < a.rows; ++r) {
    for (size_t c = 0; c < b.cols; ++c) {
      Expr sum = make_num(BigRat(0));
      for (size_t k = 0; k < a.cols; ++k) {
        sum = make_add({sum, make_mul({a.at(r, k), b.at(k, c)})});
      }
      out.cell.push_back(simplify(sum));
    }
  }
  return matrix_string(out);
}

std::string matrix_dot(const MatrixValue& a, const MatrixValue& b) {
  if (a.rows * a.cols != b.rows * b.cols || a.rows == 0) {
    math_fail(ErrorCode::InvalidQuery);
  }
  Expr sum = make_num(BigRat(0));
  for (size_t i = 0; i < a.cell.size(); ++i) {
    sum = make_add({sum, make_mul({a.cell[i], b.cell[i]})});
  }
  return expr_string(simplify(sum));
}

std::string matrix_cross(const MatrixValue& a, const MatrixValue& b) {
  if (a.rows * a.cols != 3 || b.rows * b.cols != 3) {
    math_fail(ErrorCode::InvalidQuery);
  }
  std::vector<Expr> out;
  out.push_back(simplify(make_sub(make_mul({a.cell[1], b.cell[2]}),
                                  make_mul({a.cell[2], b.cell[1]}))));
  out.push_back(simplify(make_sub(make_mul({a.cell[2], b.cell[0]}),
                                  make_mul({a.cell[0], b.cell[2]}))));
  out.push_back(simplify(make_sub(make_mul({a.cell[0], b.cell[1]}),
                                  make_mul({a.cell[1], b.cell[0]}))));
  MatrixValue m;
  m.rows = 1;
  m.cols = 3;
  m.cell = std::move(out);
  return matrix_string(m);
}

std::string matrix_norm(const MatrixValue& a) {
  if (a.rows == 0) math_fail(ErrorCode::InvalidQuery);
  Expr sum = make_num(BigRat(0));
  for (const auto& c : a.cell) {
    sum = make_add({sum, make_pow(c, make_num(BigRat(2)))});
  }
  Expr norm = make_func(FuncId::Sqrt, sum);
  return expr_string(simplify(norm));
}

} // namespace coproc::math