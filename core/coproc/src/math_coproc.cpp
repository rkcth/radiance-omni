// coproc_proto — Co-Processor #2: <math>/<cas> exact calculator + symbolic CAS.
// SPDX-License-Identifier: Apache-2.0
#include <coproc/math_coproc.hpp>
#include <coproc/cos_bus_abi_v1.h>

#include "math_cas.hpp"
#include "math_numeric.hpp"
#include "math_units.hpp"
#include "math_workbench.hpp"

#include <algorithm>
#include <cctype>
#include <new>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace coproc {
namespace {

using math::BigRat;
using math::Expr;

std::string trim(std::string_view s) {
  size_t b = 0;
  size_t e = s.size();
  while (b < e && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
  while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
  return std::string(s.substr(b, e - b));
}

bool is_ident_start(char c) {
  return std::isalpha(static_cast<unsigned char>(c)) || c == '_';
}
bool is_ident_char(char c) {
  return std::isalnum(static_cast<unsigned char>(c)) || c == '_';
}

// Splits on a delimiter only when all bracket forms are balanced.
std::vector<std::string> split_top_level(std::string_view s, char delim) {
  std::vector<std::string> out;
  int round = 0;
  int square = 0;
  int curly = 0;
  size_t start = 0;
  for (size_t i = 0; i <= s.size(); ++i) {
    const char c = i < s.size() ? s[i] : delim;
    if (i < s.size()) {
      if (c == '(') ++round;
      else if (c == ')') --round;
      else if (c == '[') ++square;
      else if (c == ']') --square;
      else if (c == '{') ++curly;
      else if (c == '}') --curly;
      if (round < 0 || square < 0 || curly < 0) {
        math::math_fail(ErrorCode::InvalidQuery);
      }
    }
    if (i == s.size() || (c == delim && round == 0 && square == 0 && curly == 0)) {
      out.push_back(trim(s.substr(start, i - start)));
      start = i + 1;
    }
  }
  if (round != 0 || square != 0 || curly != 0) {
    math::math_fail(ErrorCode::InvalidQuery);
  }
  return out;
}

size_t find_top_level(std::string_view s, char needle) {
  int round = 0;
  int square = 0;
  int curly = 0;
  for (size_t i = 0; i < s.size(); ++i) {
    const char c = s[i];
    if (c == '(') ++round;
    else if (c == ')') --round;
    else if (c == '[') ++square;
    else if (c == ']') --square;
    else if (c == '{') ++curly;
    else if (c == '}') --curly;
    else if (c == needle && round == 0 && square == 0 && curly == 0) return i;
    if (round < 0 || square < 0 || curly < 0) {
      math::math_fail(ErrorCode::InvalidQuery);
    }
  }
  return std::string_view::npos;
}

size_t find_to_keyword(std::string_view s) {
  int round = 0;
  int square = 0;
  int curly = 0;
  for (size_t i = 0; i < s.size(); ++i) {
    const char c = s[i];
    if (c == '(') ++round;
    else if (c == ')') --round;
    else if (c == '[') ++square;
    else if (c == ']') --square;
    else if (c == '{') ++curly;
    else if (c == '}') --curly;
    else if (c == 't' && round == 0 && square == 0 && curly == 0 &&
             i + 2 <= s.size() && s.substr(i, 2) == "to" &&
             (i == 0 || std::isspace(static_cast<unsigned char>(s[i - 1]))) &&
             (i + 2 == s.size() ||
              std::isspace(static_cast<unsigned char>(s[i + 2])))) {
      return i;
    }
    if (round < 0 || square < 0 || curly < 0) {
      math::math_fail(ErrorCode::InvalidQuery);
    }
  }
  return std::string_view::npos;
}

// `name(args)` with a single balanced outer call. Returns false for ordinary
// expression syntax such as `sin(x)` so it can fall through to the CAS.
bool split_call(const std::string& text, std::string& name, std::string& args) {
  const std::string s = trim(text);
  if (s.size() < 3 || !is_ident_start(s.front())) return false;
  size_t i = 1;
  while (i < s.size() && is_ident_char(s[i])) ++i;
  const size_t name_end = i;
  while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
  if (i >= s.size() || s[i] != '(') return false;

  int round = 0;
  int square = 0;
  int curly = 0;
  size_t close = std::string::npos;
  for (size_t j = i; j < s.size(); ++j) {
    const char c = s[j];
    if (c == '(') ++round;
    else if (c == ')') --round;
    else if (c == '[') ++square;
    else if (c == ']') --square;
    else if (c == '{') ++curly;
    else if (c == '}') --curly;
    if (round < 0 || square < 0 || curly < 0) {
      math::math_fail(ErrorCode::InvalidQuery);
    }
    if (round == 0 && square == 0 && curly == 0) {
      close = j;
      break;
    }
  }
  if (close != s.size() - 1) return false;
  name = s.substr(0, name_end);
  args = s.substr(i + 1, close - i - 1);
  return true;
}

std::string simple_var(std::string_view text) {
  const std::string v = trim(text);
  if (v.empty() || !is_ident_start(v.front())) {
    math::math_fail(ErrorCode::InvalidQuery);
  }
  for (char c : v) {
    if (!is_ident_char(c)) math::math_fail(ErrorCode::InvalidQuery);
  }
  return v;
}

Expr parse_expr(std::string_view text) {
  const std::string s = trim(text);
  if (s.empty()) math::math_fail(ErrorCode::InvalidQuery);
  return math::parse_expression(s);
}

std::vector<std::string> split_args(std::string_view s) {
  // Commas and semicolons are equivalent argument separators at this level.
  // Semicolons inside bracketed matrices remain untouched.
  std::vector<std::string> out;
  int round = 0;
  int square = 0;
  int curly = 0;
  size_t start = 0;
  for (size_t i = 0; i <= s.size(); ++i) {
    const char c = i < s.size() ? s[i] : ',';
    if (i < s.size()) {
      if (c == '(') ++round;
      else if (c == ')') --round;
      else if (c == '[') ++square;
      else if (c == ']') --square;
      else if (c == '{') ++curly;
      else if (c == '}') --curly;
      if (round < 0 || square < 0 || curly < 0) {
        math::math_fail(ErrorCode::InvalidQuery);
      }
    }
    if (i == s.size() ||
        ((c == ',' || c == ';') && round == 0 && square == 0 && curly == 0)) {
      out.push_back(trim(s.substr(start, i - start)));
      start = i + 1;
    }
  }
  if (round != 0 || square != 0 || curly != 0) {
    math::math_fail(ErrorCode::InvalidQuery);
  }
  return out;
}

bool is_plain_identifier(std::string_view s) {
  if (s.empty() || !is_ident_start(s.front())) return false;
  for (char c : s) {
    if (!is_ident_char(c)) return false;
  }
  return true;
}

bool is_known_function_name(std::string_view name) {
  static constexpr std::string_view kNames[] = {
      "sin", "cos", "tan", "asin", "acos", "atan", "exp", "ln",
      "log10", "sqrt", "abs", "gcd", "lcm", "fact", "ncr", "powmod",
      "floor", "ceil", "min", "max", "pi", "e"};
  for (auto n : kNames) {
    if (name == n) return true;
  }
  return false;
}

std::vector<std::string> infer_vars(const std::vector<std::string>& equations) {
  std::vector<std::string> vars;
  for (const auto& eq : equations) {
    for (size_t i = 0; i < eq.size();) {
      if (!is_ident_start(eq[i])) {
        ++i;
        continue;
      }
      const size_t b = i++;
      while (i < eq.size() && is_ident_char(eq[i])) ++i;
      const std::string name = eq.substr(b, i - b);
      if (is_known_function_name(name)) continue;
      if (std::find(vars.begin(), vars.end(), name) == vars.end()) {
        vars.push_back(name);
      }
    }
  }
  return vars;
}

std::pair<Expr, Expr> parse_equation(std::string_view text) {
  const std::string s = trim(text);
  if (s.empty()) math::math_fail(ErrorCode::InvalidQuery);
  const size_t eq = find_top_level(s, '=');
  if (eq == std::string_view::npos) {
    return {parse_expr(s), math::make_num(BigRat(0))};
  }
  if (find_top_level(std::string_view(s).substr(eq + 1), '=') !=
      std::string_view::npos) {
    math::math_fail(ErrorCode::InvalidQuery);
  }
  return {parse_expr(std::string_view(s).substr(0, eq)),
          parse_expr(std::string_view(s).substr(eq + 1))};
}

std::vector<std::string> parse_var_list(std::string_view text) {
  std::string s = trim(text);
  if (s.size() >= 2 && s.front() == '[' && s.back() == ']') {
    s = trim(std::string_view(s).substr(1, s.size() - 2));
  }
  std::vector<std::string> vars;
  for (auto& part : split_args(s)) {
    if (part.empty()) continue;
    vars.push_back(simple_var(part));
  }
  return vars;
}

std::string command_simplify(const std::string& args, bool expand) {
  const auto parts = split_args(args);
  if (parts.size() != 1) math::math_fail(ErrorCode::InvalidQuery);
  const Expr e = parse_expr(parts[0]);
  return math::expr_string(expand ? math::expand(e) : math::simplify(e));
}

std::string command_diff(const std::string& args) {
  const auto parts = split_args(args);
  if (parts.size() != 2) math::math_fail(ErrorCode::InvalidQuery);
  const Expr e = parse_expr(parts[0]);
  const std::string var = simple_var(parts[1]);
  return math::expr_string(math::differentiate(e, var));
}

std::string command_integrate(const std::string& args) {
  const auto parts = split_args(args);
  if (parts.size() != 2 && parts.size() != 4) {
    math::math_fail(ErrorCode::InvalidQuery);
  }
  const Expr e = parse_expr(parts[0]);
  const std::string var = simple_var(parts[1]);
  if (parts.size() == 2) return math::expr_string(math::integrate(e, var));
  BigRat a;
  BigRat b;
  if (!math::eval_numeric_expr(parts[2], a) ||
      !math::eval_numeric_expr(parts[3], b)) {
    math::math_fail(ErrorCode::InvalidQuery);
  }
  return math::integrate_definite(e, var, a, b);
}

std::string command_solve(const std::string& args) {
  const auto parts = split_args(args);
  if (parts.size() != 2) math::math_fail(ErrorCode::InvalidQuery);
  auto [lhs, rhs] = parse_equation(parts[0]);
  const std::string var = simple_var(parts[1]);
  return math::solve_equation(lhs, rhs, var);
}

std::string command_solve_sys(const std::string& args) {
  auto parts = split_args(args);
  if (parts.empty()) math::math_fail(ErrorCode::InvalidQuery);

  std::vector<std::string> equations;
  std::vector<std::string> vars;
  const bool bracketed_equations =
      parts.front().size() >= 2 && parts.front().front() == '[' &&
      parts.front().back() == ']';

  if (bracketed_equations) {
    equations = split_args(std::string_view(parts.front())
                               .substr(1, parts.front().size() - 2));
    parts.erase(parts.begin());
    if (!parts.empty() && parts.front().size() >= 2 &&
        parts.front().front() == '[' && parts.front().back() == ']') {
      vars = parse_var_list(parts.front());
      parts.erase(parts.begin());
    } else {
      while (!parts.empty() && is_plain_identifier(parts.back())) {
        vars.insert(vars.begin(), parts.back());
        parts.pop_back();
      }
      if (vars.empty()) {
        // A bracketed equation list was supplied without variables; infer
        // names unless any leftover tokens prove the call is malformed.
        if (!parts.empty()) math::math_fail(ErrorCode::InvalidQuery);
      }
    }
    if (!parts.empty()) math::math_fail(ErrorCode::InvalidQuery);
  } else {
    if (parts.back().size() >= 2 && parts.back().front() == '[' &&
        parts.back().back() == ']') {
      vars = parse_var_list(parts.back());
      parts.pop_back();
    } else {
      while (!parts.empty() && is_plain_identifier(parts.back())) {
        vars.insert(vars.begin(), parts.back());
        parts.pop_back();
      }
    }
    equations = std::move(parts);
  }

  equations.erase(std::remove_if(equations.begin(), equations.end(),
                                 [](const std::string& s) { return s.empty(); }),
                  equations.end());
  if (equations.empty()) math::math_fail(ErrorCode::InvalidQuery);
  if (vars.empty()) vars = infer_vars(equations);
  if (vars.empty() || vars.size() > math::kMaxMatrixDim ||
      equations.size() < vars.size()) {
    math::math_fail(ErrorCode::InvalidQuery);
  }

  std::vector<std::pair<Expr, Expr>> parsed;
  parsed.reserve(equations.size());
  for (const auto& eq : equations) parsed.push_back(parse_equation(eq));
  return math::solve_system(parsed, vars);
}

math::MatrixValue parse_matrix_arg(const std::string& text) {
  const std::string s = trim(text);
  if (s.empty()) math::math_fail(ErrorCode::InvalidQuery);
  return math::parse_matrix(s);
}

std::string command_matrix(const std::string& name, const std::string& args) {
  const auto parts = split_args(args);
  if (name == "det" || name == "inv" || name == "norm" || name == "transpose") {
    if (parts.size() != 1) math::math_fail(ErrorCode::InvalidQuery);
    const math::MatrixValue m = parse_matrix_arg(parts[0]);
    if (name == "det") return math::matrix_det(m);
    if (name == "inv") return math::matrix_inv(m);
    if (name == "norm") return math::matrix_norm(m);
    math::MatrixValue out;
    out.rows = m.cols;
    out.cols = m.rows;
    out.cell.reserve(m.cell.size());
    for (size_t c = 0; c < m.cols; ++c) {
      for (size_t r = 0; r < m.rows; ++r) out.cell.push_back(m.at(r, c));
    }
    return math::matrix_string(out);
  }
  if (parts.size() != 2) math::math_fail(ErrorCode::InvalidQuery);
  const math::MatrixValue a = parse_matrix_arg(parts[0]);
  const math::MatrixValue b = parse_matrix_arg(parts[1]);
  if (name == "matmul") return math::matrix_matmul(a, b);
  if (name == "dot") return math::matrix_dot(a, b);
  if (name == "cross") return math::matrix_cross(a, b);
  math::math_fail(ErrorCode::InvalidQuery);
}

std::string command_convert(const std::string& args) {
  const auto parts = split_args(args);
  if (parts.size() == 1) return math::convert_units_query(parts[0]);
  if (parts.size() == 2) return math::convert_units(parts[0], parts[1]);
  math::math_fail(ErrorCode::InvalidQuery);
}

std::string eval_statement(const std::string& statement) {
  const std::string s = trim(statement);
  if (s.empty()) math::math_fail(ErrorCode::InvalidQuery);

  // Unit conversion: "5 kg to g" (also accept the documented arrow spelling
  // for direct execute() calls; StreamParser rejects '>' before dispatch).
  const size_t to = find_to_keyword(s);
  if (to != std::string_view::npos) return math::convert_units_query(s);
  const size_t arrow = s.find("->");
  if (arrow != std::string::npos) {
    return math::convert_units(std::string_view(s).substr(0, arrow),
                               std::string_view(s).substr(arrow + 2));
  }

  std::string name;
  std::string args;
  if (split_call(s, name, args)) {
    if (name == "simplify") return command_simplify(args, false);
    if (name == "expand") return command_simplify(args, true);
    if (name == "diff" || name == "differentiate") return command_diff(args);
    if (name == "integrate" || name == "integral") return command_integrate(args);
    if (name == "solve") return command_solve(args);
    if (name == "solve_sys" || name == "solve_system") {
      return command_solve_sys(args);
    }
    if (name == "det" || name == "inv" || name == "norm" ||
        name == "transpose" || name == "matmul" || name == "dot" ||
        name == "cross") {
      return command_matrix(name, args);
    }
    if (name == "convert") return command_convert(args);
    // Unknown call syntax is still valid CAS syntax (sin, cos, gcd, ...).
  }

  BigRat value;
  if (math::eval_numeric_expr(s, value)) return math::format_numeric(value);
  const Expr e = math::simplify(math::parse_expression(s));
  return math::expr_string(e);
}

} // namespace

MathCoprocessor::MathCoprocessor(MathConfig cfg)
    : cfg_(std::move(cfg)), env_store_(std::make_unique<math::MathEnvStore>()) {}

MathCoprocessor::~MathCoprocessor() = default;

bool MathCoprocessor::is_supported_tag(std::string_view tag, bool allow_cas_alias) {
  return tag == "math" || (allow_cas_alias && tag == "cas");
}

CoResult MathCoprocessor::execute(const CoRequest& req, CancelFlag& cancel_flag) {
  if (cancel_flag.load(std::memory_order_acquire)) {
    return CoResult::fail(ErrorCode::Cancelled);
  }
  if (!req.tag.empty() && req.tag != cfg_.tag &&
      !is_supported_tag(req.tag, cfg_.allow_cas_alias)) {
    return CoResult::fail(ErrorCode::Denied);
  }
  if (req.query.empty()) return CoResult::fail(ErrorCode::InvalidQuery);
  if (req.query.size() > cfg_.max_input_bytes) {
    return CoResult::fail(ErrorCode::LimitExceeded);
  }
  for (unsigned char c : req.query) {
    if (c == '\0') return CoResult::fail(ErrorCode::InvalidQuery);
  }

  math::ScopedBigIntLimit bigint_limit(cfg_.max_bigint_bits);
  math::ScopedMathLimits math_limits(cfg_.max_ast_depth, cfg_.max_ast_nodes,
                                     cfg_.max_poly_degree);
  math::OpContext ctx;
  ctx.cancel = &cancel_flag;
  ctx.budget = cfg_.deterministic_budget;
  if (req.deterministic_budget > 0 &&
      (ctx.budget == 0 || req.deterministic_budget < ctx.budget)) {
    ctx.budget = req.deterministic_budget;
  }
  ctx.deadline = Clock::now() + cfg_.timeout;
  ctx.has_deadline = true;
  math::ScopedContext context(ctx);

  try {
    math::TurnEnv env = (!req.session_id.empty() && env_store_)
                            ? env_store_->load_copy(req.session_id)
                            : math::TurnEnv{};
    const std::vector<std::string> statements = split_top_level(req.query, ';');
    std::string out;
    CosStatus agg_status = COS_STATUS_OK;
    CosCode agg_code = COS_CODE_EXACT;
    CosSeverity agg_sev = COS_SEVERITY_INFO;
    for (const auto& raw_statement : statements) {
      if (cancel_flag.load(std::memory_order_acquire)) {
        return CoResult::fail(ErrorCode::Cancelled);
      }
      const std::string trimmed_stmt = trim(raw_statement);
      if (trimmed_stmt.empty()) {
        if (statements.size() > 1) continue; // tolerate trailing semicolon
        math::math_fail(ErrorCode::InvalidQuery);
      }
      std::string piece;
      CosStatus st = COS_STATUS_OK;
      CosCode cd = COS_CODE_EXACT;
      CosSeverity sv = COS_SEVERITY_INFO;

      math::WorkbenchOutcome wb = math::eval_workbench_statement(trimmed_stmt, env);
      if (wb.handled) {
        piece = std::move(wb.output);
        st = wb.status;
        cd = wb.code;
        sv = wb.severity;
      } else {
        const std::string stmt =
            env.vars.empty() ? trimmed_stmt : math::substitute_env_vars(trimmed_stmt, env);
        piece = eval_statement(stmt);
        // Classify approximate / unknown CAS outcomes for cos_bus_abi_v1 metadata.
        if (piece == "no solution" || piece == "infinitely many solutions") {
          cd = COS_CODE_UNKNOWN;
          sv = COS_SEVERITY_WARN;
        } else if (piece.find('.') != std::string::npos) {
          std::string cname, cargs;
          if (split_call(stmt, cname, cargs) && cname == "norm") {
            cd = COS_CODE_APPROX;
          }
        }
      }

      if (st == COS_STATUS_PARTIAL && agg_status == COS_STATUS_OK) agg_status = st;
      if (st == COS_STATUS_ERR) agg_status = st;
      if (cd == COS_CODE_UNKNOWN) agg_code = COS_CODE_UNKNOWN;
      else if (cd == COS_CODE_APPROX && agg_code == COS_CODE_EXACT) agg_code = COS_CODE_APPROX;
      if (sv > agg_sev) agg_sev = sv;

      const size_t extra = out.empty() ? piece.size() : piece.size() + 1;
      if (piece.size() > cfg_.max_output_bytes ||
          out.size() > cfg_.max_output_bytes - piece.size() ||
          extra > cfg_.max_output_bytes) {
        return CoResult::fail(ErrorCode::LimitExceeded);
      }
      if (!out.empty()) out.push_back('\n');
      out += piece;
    }
    if (cancel_flag.load(std::memory_order_acquire)) {
      return CoResult::fail(ErrorCode::Cancelled);
    }
    if (!req.session_id.empty() && env_store_) {
      env_store_->store_copy(req.session_id, std::move(env));
    }
    CoResult res = CoResult::ok(std::move(out));
    res.has_cos_meta = true;
    res.cos_status = static_cast<uint32_t>(agg_status);
    res.cos_code = static_cast<uint32_t>(agg_code);
    res.cos_severity = static_cast<uint32_t>(agg_sev);
    return res;
  } catch (const math::MathAbort& e) {
    return CoResult::fail(e.code);
  } catch (const std::bad_alloc&) {
    return CoResult::fail(ErrorCode::LimitExceeded);
  } catch (...) {
    return CoResult::fail(ErrorCode::Internal);
  }
}

} // namespace coproc