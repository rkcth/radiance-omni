// coproc_proto — Co-Processor #2: AST constructors + recursive-descent parser.
// SPDX-License-Identifier: Apache-2.0
#include "math_cas.hpp"

#include <cctype>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace coproc::math {
namespace {

struct Budget {
  size_t depth = 0;
  size_t nodes = 0;
};
Budget*& budget_ref() {
  static thread_local Budget* b = nullptr;
  return b;
}

void add_node() {
  if (Budget* b = budget_ref()) {
    if (++b->nodes > tls_ast_node_limit()) math_fail(ErrorCode::LimitExceeded);
  }
}

struct DepthGuard {
  DepthGuard() {
    if (Budget* b = budget_ref()) {
      if (++b->depth > tls_ast_depth_limit()) math_fail(ErrorCode::LimitExceeded);
    }
  }
  ~DepthGuard() {
    if (Budget* b = budget_ref()) --b->depth;
  }
};

std::string trim(std::string_view s) {
  size_t b = 0, e = s.size();
  while (b < e && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
  while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
  return std::string(s.substr(b, e - b));
}

struct Token {
  enum class Kind { End, Num, Ident, Op, LParen, RParen, Comma } kind =
      Kind::End;
  std::string_view text;
  char op = 0;
};

class Lexer {
public:
  explicit Lexer(std::string_view s) : s_(s) { next(); }
  const Token& tok() const { return t_; }
  void next() {
    while (pos_ < s_.size() &&
           std::isspace(static_cast<unsigned char>(s_[pos_]))) ++pos_;
    if (pos_ >= s_.size()) {
      t_ = Token{};
      return;
    }
    const char c = s_[pos_];
    if (c == '(') { t_.kind = Token::Kind::LParen; t_.text = s_.substr(pos_++, 1); return; }
    if (c == ')') { t_.kind = Token::Kind::RParen; t_.text = s_.substr(pos_++, 1); return; }
    if (c == ',') { t_.kind = Token::Kind::Comma; t_.text = s_.substr(pos_++, 1); return; }
    if (c == '*' && pos_ + 1 < s_.size() && s_[pos_ + 1] == '*') {
      t_.kind = Token::Kind::Op;
      t_.op = '^';
      t_.text = s_.substr(pos_, 2);
      pos_ += 2;
      return;
    }
    if (c == '+' || c == '-' || c == '*' || c == '/' || c == '^') {
      t_.kind = Token::Kind::Op;
      t_.op = c;
      t_.text = s_.substr(pos_++, 1);
      return;
    }
    if (std::isdigit(static_cast<unsigned char>(c)) || c == '.') {
      const size_t start = pos_;
      bool dot = false;
      while (pos_ < s_.size()) {
        const char d = s_[pos_];
        if (std::isdigit(static_cast<unsigned char>(d))) ++pos_;
        else if (d == '.' && !dot) { dot = true; ++pos_; }
        else break;
      }
      if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
        const size_t save = pos_++;
        if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
        const size_t digits = pos_;
        while (pos_ < s_.size() &&
               std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        if (digits == pos_) pos_ = save;
      }
      t_.kind = Token::Kind::Num;
      t_.text = s_.substr(start, pos_ - start);
      return;
    }
    if (std::isalpha(static_cast<unsigned char>(c)) || c == '_') {
      const size_t start = pos_;
      while (pos_ < s_.size()) {
        const char d = s_[pos_];
        if (std::isalnum(static_cast<unsigned char>(d)) || d == '_') ++pos_;
        else break;
      }
      t_.kind = Token::Kind::Ident;
      t_.text = s_.substr(start, pos_ - start);
      return;
    }
    t_.kind = Token::Kind::Op;
    t_.op = c;
    t_.text = s_.substr(pos_++, 1);
  }

private:
  std::string_view s_;
  size_t pos_ = 0;
  Token t_;
};

BigRat parse_number_text(std::string_view s) {
  if (s.empty()) math_fail(ErrorCode::InvalidQuery);
  size_t i = 0;
  const size_t is = i;
  while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) ++i;
  BigInt ip = i > is ? BigInt::from_dec(s.substr(is, i - is)) : BigInt();
  BigInt fp;
  size_t fd = 0;
  if (i < s.size() && s[i] == '.') {
    ++i;
    const size_t fs = i;
    while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) ++i;
    fd = i - fs;
    fp = fd ? BigInt::from_dec(s.substr(fs, fd)) : BigInt();
  }
  if (i == 0 || (i == is && fd == 0)) math_fail(ErrorCode::InvalidQuery);
  int64_t exp = 0;
  if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
    ++i;
    bool neg = false;
    if (i < s.size() && (s[i] == '+' || s[i] == '-')) neg = s[i++] == '-';
    if (i >= s.size() || !std::isdigit(static_cast<unsigned char>(s[i]))) {
      math_fail(ErrorCode::InvalidQuery);
    }
    while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) {
      if (exp > 100000) math_fail(ErrorCode::LimitExceeded);
      exp = exp * 10 + (s[i++] - '0');
    }
    if (neg) exp = -exp;
  }
  if (i != s.size()) math_fail(ErrorCode::InvalidQuery);
  BigRat v(ip);
  if (fd) v = v + BigRat(fp, BigInt(10).pow(static_cast<uint64_t>(fd)));
  if (exp > 0) v = v * BigRat(BigInt(10).pow(static_cast<uint64_t>(exp)));
  if (exp < 0) {
    if (exp < -100000) math_fail(ErrorCode::LimitExceeded);
    v = v / BigRat(BigInt(10).pow(static_cast<uint64_t>(-exp)));
  }
  return v;
}

class Parser {
public:
  explicit Parser(std::string_view s) : lex_(s) {}

  Expr parse() {
    Expr e = add();
    if (lex_.tok().kind != Token::Kind::End) math_fail(ErrorCode::InvalidQuery);
    return e;
  }

private:
  Lexer lex_;

  bool starts_unary() const {
    // Only an operand start can continue implicit multiplication; '+'/'-'
    // are handled by add() (binary) or unary() (prefix), never as implicit
    // multiplication. Otherwise "2+3*4" becomes "2*3*4" and "(x+1)^2"
    // becomes "(x*(+1))^2".
    const auto k = lex_.tok().kind;
    return k == Token::Kind::Num || k == Token::Kind::Ident ||
           k == Token::Kind::LParen;
  }

  Expr add() {
    DepthGuard depth;
    Expr a = mul();
    for (;;) {
      if (lex_.tok().kind == Token::Kind::Op &&
          (lex_.tok().op == '+' || lex_.tok().op == '-')) {
        const char op = lex_.tok().op;
        lex_.next();
        Expr b = mul();
        a = op == '+' ? make_add({a, b}) : make_sub(a, b);
      } else {
        return a;
      }
    }
  }

  Expr mul() {
    Expr a = unary();
    for (;;) {
      if (lex_.tok().kind == Token::Kind::Op &&
          (lex_.tok().op == '*' || lex_.tok().op == '/')) {
        const char op = lex_.tok().op;
        lex_.next();
        Expr b = unary();
        a = op == '*' ? make_mul({a, b}) : make_div(a, b);
      } else if (starts_unary()) {
        Expr b = unary();
        a = make_mul({a, b});
      } else {
        return a;
      }
    }
  }

  Expr unary() {
    if (lex_.tok().kind == Token::Kind::Op &&
        (lex_.tok().op == '+' || lex_.tok().op == '-')) {
      const char op = lex_.tok().op;
      lex_.next();
      Expr v = unary();
      return op == '-' ? make_neg(v) : v;
    }
    return power();
  }

  Expr power() {
    Expr base = primary();
    if (lex_.tok().kind == Token::Kind::Op && lex_.tok().op == '^') {
      lex_.next();
      Expr exp = unary(); // right associative
      return make_pow(base, exp);
    }
    return base;
  }

  Expr primary() {
    DepthGuard depth;
    const Token t = lex_.tok();
    if (t.kind == Token::Kind::Num) {
      lex_.next();
      return make_num(parse_number_text(t.text));
    }
    if (t.kind == Token::Kind::LParen) {
      lex_.next();
      Expr e = add();
      if (lex_.tok().kind != Token::Kind::RParen) {
        math_fail(ErrorCode::InvalidQuery);
      }
      lex_.next();
      return e;
    }
    if (t.kind == Token::Kind::Ident) {
      lex_.next();
      const std::string name(t.text);
      if (lex_.tok().kind == Token::Kind::LParen) {
        lex_.next();
        std::vector<Expr> args;
        if (lex_.tok().kind != Token::Kind::RParen) {
          for (;;) {
            args.push_back(add());
            if (lex_.tok().kind != Token::Kind::Comma) break;
            lex_.next();
          }
        }
        if (lex_.tok().kind != Token::Kind::RParen) {
          math_fail(ErrorCode::InvalidQuery);
        }
        lex_.next();
        FuncId fn = FuncId::Sin;
        if (!func_from_name(name, fn) || args.size() != 1) {
          math_fail(ErrorCode::InvalidQuery);
        }
        return make_func(fn, args[0]);
      }
      if (name == "pi") return make_sym("pi");
      if (name == "e") return make_sym("e");
      return make_sym(name);
    }
    math_fail(ErrorCode::InvalidQuery);
  }
};

} // namespace

bool func_from_name(std::string_view name, FuncId& out) {
  struct Entry { std::string_view n; FuncId f; };
  static const Entry kEntries[] = {
      {"sin", FuncId::Sin},   {"cos", FuncId::Cos},
      {"tan", FuncId::Tan},   {"asin", FuncId::Asin},
      {"acos", FuncId::Acos}, {"atan", FuncId::Atan},
      {"exp", FuncId::Exp},   {"ln", FuncId::Ln},
      {"log10", FuncId::Log10}, {"sqrt", FuncId::Sqrt},
      {"abs", FuncId::Abs},
  };
  for (const auto& e : kEntries) {
    if (e.n == name) { out = e.f; return true; }
  }
  return false;
}

std::string_view func_name(FuncId fn) {
  switch (fn) {
    case FuncId::Sin: return "sin";
    case FuncId::Cos: return "cos";
    case FuncId::Tan: return "tan";
    case FuncId::Asin: return "asin";
    case FuncId::Acos: return "acos";
    case FuncId::Atan: return "atan";
    case FuncId::Exp: return "exp";
    case FuncId::Ln: return "ln";
    case FuncId::Log10: return "log10";
    case FuncId::Sqrt: return "sqrt";
    case FuncId::Abs: return "abs";
  }
  return "";
}

Expr make_num(const BigRat& value) {
  auto n = std::make_shared<Node>();
  n->kind = NodeKind::Num;
  n->num = value;
  add_node();
  return n;
}

Expr make_sym(std::string name) {
  auto n = std::make_shared<Node>();
  n->kind = NodeKind::Sym;
  n->name = std::move(name);
  add_node();
  return n;
}

Expr make_func(FuncId fn, Expr arg) {
  auto n = std::make_shared<Node>();
  n->kind = NodeKind::Func;
  n->fn = fn;
  n->args.push_back(std::move(arg));
  add_node();
  return n;
}

Expr make_neg(Expr a) {
  if (a->kind == NodeKind::Num) return make_num(-a->num);
  auto n = std::make_shared<Node>();
  n->kind = NodeKind::Neg;
  n->args.push_back(std::move(a));
  add_node();
  return n;
}

Expr make_add(std::vector<Expr> terms) {
  auto n = std::make_shared<Node>();
  n->kind = NodeKind::Add;
  n->args = std::move(terms);
  add_node();
  return n;
}

Expr make_mul(std::vector<Expr> factors) {
  auto n = std::make_shared<Node>();
  n->kind = NodeKind::Mul;
  n->args = std::move(factors);
  add_node();
  return n;
}

Expr make_sub(Expr a, Expr b) {
  auto n = std::make_shared<Node>();
  n->kind = NodeKind::Sub;
  n->args.push_back(std::move(a));
  n->args.push_back(std::move(b));
  add_node();
  return n;
}

Expr make_div(Expr a, Expr b) {
  auto n = std::make_shared<Node>();
  n->kind = NodeKind::Div;
  n->args.push_back(std::move(a));
  n->args.push_back(std::move(b));
  add_node();
  return n;
}

Expr make_pow(Expr a, Expr b) {
  auto n = std::make_shared<Node>();
  n->kind = NodeKind::Pow;
  n->args.push_back(std::move(a));
  n->args.push_back(std::move(b));
  add_node();
  return n;
}

Expr parse_expression(std::string_view text) {
  const std::string cleaned = trim(text);
  if (cleaned.empty()) math_fail(ErrorCode::InvalidQuery);
  Budget b;
  Budget* prev = budget_ref();
  budget_ref() = &b;
  struct Restore { Budget* p; ~Restore() { budget_ref() = p; } } restore{prev};
  return Parser(cleaned).parse();
}

size_t& tls_ast_depth_limit() {
  static thread_local size_t limit = kMaxAstDepth;
  return limit;
}
size_t& tls_ast_node_limit() {
  static thread_local size_t limit = kMaxAstNodes;
  return limit;
}
size_t& tls_poly_degree_limit() {
  static thread_local size_t limit = kMaxPolyDegree;
  return limit;
}

ScopedMathLimits::ScopedMathLimits(size_t ast_depth, size_t ast_nodes,
                                   size_t poly_degree)
    : prev_depth_(tls_ast_depth_limit()),
      prev_nodes_(tls_ast_node_limit()),
      prev_poly_(tls_poly_degree_limit()) {
  tls_ast_depth_limit() = ast_depth > kMaxAstDepth ? kMaxAstDepth : ast_depth;
  tls_ast_node_limit() = ast_nodes > kMaxAstNodes ? kMaxAstNodes : ast_nodes;
  tls_poly_degree_limit() =
      poly_degree > kMaxPolyDegree ? kMaxPolyDegree : poly_degree;
}
ScopedMathLimits::~ScopedMathLimits() {
  tls_ast_depth_limit() = prev_depth_;
  tls_ast_node_limit() = prev_nodes_;
  tls_poly_degree_limit() = prev_poly_;
}

} // namespace coproc::math
