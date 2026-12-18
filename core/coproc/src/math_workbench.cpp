/*
 * OMNI-ONLY — DO NOT UPSTREAM
 *
 * math_workbench.cpp — Gate G4.0 80/20 <math> Workbench implementation.
 */
#include "math_workbench.hpp"
#include "math_numeric.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <iomanip>
#include <limits>
#include <sstream>
#include <utility>

namespace coproc::math {

void MathEnvStore::evict_locked(Clock::time_point now) {
  for (auto it = envs_.begin(); it != envs_.end();) {
    if (now - it->second.last_used > kTtl) it = envs_.erase(it);
    else ++it;
  }
  while (envs_.size() >= kMaxTurns) {
    auto oldest = envs_.begin();
    for (auto it = envs_.begin(); it != envs_.end(); ++it) {
      if (it->second.last_used < oldest->second.last_used) oldest = it;
    }
    envs_.erase(oldest);
  }
}

TurnEnv MathEnvStore::load_copy(const std::string& key) {
  std::lock_guard<std::mutex> lk(mu_);
  const auto now = Clock::now();
  auto it = envs_.find(key);
  if (it != envs_.end() && (now - it->second.last_used <= kTtl)) {
    it->second.last_used = now;
    return it->second;
  }
  TurnEnv fresh;
  fresh.last_used = now;
  return fresh;
}

void MathEnvStore::store_copy(const std::string& key, TurnEnv env) {
  std::lock_guard<std::mutex> lk(mu_);
  const auto now = Clock::now();
  env.last_used = now;
  if (envs_.find(key) == envs_.end()) evict_locked(now);
  envs_[key] = std::move(env);
}

void MathEnvStore::reset(const std::string& key) {
  std::lock_guard<std::mutex> lk(mu_);
  envs_.erase(key);
}

namespace {

std::string trim(std::string_view s) {
  size_t b = 0, e = s.size();
  while (b < e && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
  while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
  return std::string(s.substr(b, e - b));
}

bool is_ident_start(char c) noexcept {
  return std::isalpha(static_cast<unsigned char>(c)) || c == '_';
}
bool is_ident_char(char c) noexcept {
  return std::isalnum(static_cast<unsigned char>(c)) || c == '_';
}
bool is_simple_ident(std::string_view s) noexcept {
  if (s.empty() || !is_ident_start(s.front())) return false;
  for (char c : s) if (!is_ident_char(c)) return false;
  return true;
}

std::vector<std::string> split_comma_args(std::string_view s) {
  std::vector<std::string> out;
  int r = 0, sq = 0, cu = 0;
  size_t start = 0;
  for (size_t i = 0; i <= s.size(); ++i) {
    const char c = i < s.size() ? s[i] : ',';
    if (i < s.size()) {
      if (c == '(') ++r; else if (c == ')') --r;
      else if (c == '[') ++sq; else if (c == ']') --sq;
      else if (c == '{') ++cu; else if (c == '}') --cu;
      if (r < 0 || sq < 0 || cu < 0) math_fail(ErrorCode::InvalidQuery);
    }
    if (i == s.size() || (c == ',' && r == 0 && sq == 0 && cu == 0)) {
      out.push_back(trim(s.substr(start, i - start)));
      start = i + 1;
    }
  }
  if (r != 0 || sq != 0 || cu != 0) math_fail(ErrorCode::InvalidQuery);
  return out;
}

bool split_outer_call(std::string_view text, std::string& name, std::string& args) {
  std::string s = trim(text);
  if (s.size() < 3 || !is_ident_start(s.front())) return false;
  size_t i = 1;
  while (i < s.size() && is_ident_char(s[i])) ++i;
  const size_t name_end = i;
  while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
  if (i >= s.size() || s[i] != '(') return false;
  int r = 0, sq = 0, cu = 0;
  size_t close = std::string::npos;
  for (size_t j = i; j < s.size(); ++j) {
    char c = s[j];
    if (c == '(') ++r; else if (c == ')') --r;
    else if (c == '[') ++sq; else if (c == ']') --sq;
    else if (c == '{') ++cu; else if (c == '}') --cu;
    if (r < 0 || sq < 0 || cu < 0) math_fail(ErrorCode::InvalidQuery);
    if (r == 0 && sq == 0 && cu == 0) { close = j; break; }
  }
  if (close != s.size() - 1) return false;
  name = s.substr(0, name_end);
  args = s.substr(i + 1, close - i - 1);
  return true;
}

size_t find_top_level_str(std::string_view s, std::string_view needle) {
  int r = 0, sq = 0, cu = 0;
  for (size_t i = 0; i + needle.size() <= s.size(); ++i) {
    char c = s[i];
    if (r == 0 && sq == 0 && cu == 0 && s.substr(i, needle.size()) == needle) return i;
    if (c == '(') ++r; else if (c == ')') --r;
    else if (c == '[') ++sq; else if (c == ']') --sq;
    else if (c == '{') ++cu; else if (c == '}') --cu;
  }
  return std::string_view::npos;
}

// =========================================================== Number theory

struct ExtGcdRes {
  BigInt g;
  BigInt x;
  BigInt y;
};

ExtGcdRes big_extgcd(const BigInt& a, const BigInt& b) {
  BigInt old_r = a, r = b;
  BigInt old_s(1), s(0);
  BigInt old_t(0), t(1);
  while (!r.is_zero()) {
    charge_ops();
    BigInt q = old_r / r;
    BigInt nr = old_r - q * r;
    old_r = std::move(r); r = std::move(nr);
    BigInt ns = old_s - q * s;
    old_s = std::move(s); s = std::move(ns);
    BigInt nt = old_t - q * t;
    old_t = std::move(t); t = std::move(nt);
  }
  if (old_r.negative()) {
    old_r = -old_r;
    old_s = -old_s;
    old_t = -old_t;
  }
  return {std::move(old_r), std::move(old_s), std::move(old_t)};
}

BigInt big_modinv(const BigInt& a, const BigInt& m) {
  if (m <= BigInt(0)) math_fail(ErrorCode::InvalidQuery);
  if (m == BigInt(1)) return BigInt(0);
  auto eg = big_extgcd(a, m);
  if (eg.g != BigInt(1)) math_fail(ErrorCode::InvalidQuery);
  BigInt x = eg.x % m;
  if (x.negative()) x = x + m;
  return x;
}

bool is_prime_u64(uint64_t n) {
  if (n < 2) return false;
  if (n == 2 || n == 3) return true;
  if ((n & 1u) == 0 || n % 3 == 0) return false;
  uint64_t d = n - 1;
  int s = 0;
  while ((d & 1u) == 0) { d >>= 1u; ++s; }
  auto mulmod = [&](uint64_t a, uint64_t b) -> uint64_t {
    return static_cast<uint64_t>((static_cast<unsigned __int128>(a) * b) % n);
  };
  auto powmod_u64 = [&](uint64_t a, uint64_t e) -> uint64_t {
    uint64_t r = 1;
    a %= n;
    while (e > 0) {
      if (e & 1u) r = mulmod(r, a);
      a = mulmod(a, a);
      e >>= 1u;
    }
    return r;
  };
  static constexpr uint64_t kBases[] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37};
  for (uint64_t a : kBases) {
    if (a >= n) break;
    charge_ops();
    uint64_t x = powmod_u64(a, d);
    if (x == 1 || x == n - 1) continue;
    bool comp = true;
    for (int r = 1; r < s; ++r) {
      x = mulmod(x, x);
      if (x == n - 1) { comp = false; break; }
    }
    if (comp) return false;
  }
  return true;
}

bool is_prime_bigint(const BigInt& n) {
  if (n < BigInt(2)) return false;
  if (n.fits_u64()) return is_prime_u64(n.to_u64());
  if (n.bit_length() > 256) math_fail(ErrorCode::LimitExceeded);
  static constexpr uint64_t kSmall[] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37};
  for (uint64_t p : kSmall) {
    if ((n % BigInt(p)).is_zero()) return false;
  }
  BigInt nm1 = n - BigInt(1);
  BigInt d = nm1;
  int s = 0;
  while ((d % BigInt(2)).is_zero()) {
    d = d / BigInt(2);
    ++s;
  }
  for (uint64_t a : kSmall) {
    charge_ops(16);
    BigInt x = BigInt::powmod(BigInt(a), d, n);
    if (x == BigInt(1) || x == nm1) continue;
    bool comp = true;
    for (int r = 1; r < s; ++r) {
      charge_ops(8);
      x = (x * x) % n;
      if (x == nm1) { comp = false; break; }
    }
    if (comp) return false;
  }
  return true;
}

uint64_t u64_gcd(uint64_t a, uint64_t b) noexcept {
  while (b) { uint64_t t = a % b; a = b; b = t; }
  return a;
}

uint64_t pollard_rho(uint64_t n) {
  if ((n & 1u) == 0) return 2;
  if (n % 3 == 0) return 3;
  auto f = [&](uint64_t x, uint64_t c) -> uint64_t {
    return static_cast<uint64_t>(
        (static_cast<unsigned __int128>(x) * x + c) % n);
  };
  for (uint64_t c = 1; c < 32; ++c) {
    uint64_t x = 2, y = 2, d = 1;
    uint64_t iters = 0;
    while (d == 1 && iters < 200000) {
      charge_ops();
      x = f(x, c);
      y = f(f(y, c), c);
      uint64_t diff = x > y ? (x - y) : (y - x);
      d = u64_gcd(diff, n);
      ++iters;
    }
    if (d > 1 && d < n) return d;
  }
  return n;
}

void factor_u64_rec(uint64_t n, std::vector<uint64_t>& factors, bool& incomplete) {
  if (n <= 1) return;
  if (is_prime_u64(n)) { factors.push_back(n); return; }
  uint64_t d = pollard_rho(n);
  if (d == n) {
    incomplete = true;
    factors.push_back(n);
    return;
  }
  factor_u64_rec(d, factors, incomplete);
  factor_u64_rec(n / d, factors, incomplete);
}

std::string format_factorization(const BigInt& raw_n, bool& incomplete) {
  incomplete = false;
  if (raw_n.is_zero()) return "0";
  bool neg = raw_n.negative();
  BigInt n = raw_n.abs();
  if (n == BigInt(1)) return neg ? "-1" : "1";
  if (!n.fits_u64()) {
    incomplete = true;
    return raw_n.str();
  }
  uint64_t un = n.to_u64();
  std::vector<uint64_t> pf;
  for (uint64_t p = 2; p * p <= un && p <= 1000; ++p) {
    while (un % p == 0) { pf.push_back(p); un /= p; charge_ops(); }
  }
  if (un > 1) factor_u64_rec(un, pf, incomplete);
  std::sort(pf.begin(), pf.end());
  std::string out = neg ? "-" : "";
  for (size_t i = 0; i < pf.size();) {
    size_t j = i;
    while (j < pf.size() && pf[j] == pf[i]) ++j;
    if (i > 0) out += " * ";
    out += std::to_string(pf[i]);
    if (j - i > 1) out += "^" + std::to_string(j - i);
    i = j;
  }
  return out;
}

BigInt big_perm(uint64_t n, uint64_t k) {
  if (k > n) return BigInt(0);
  if (k > 10000) math_fail(ErrorCode::LimitExceeded);
  BigInt acc(1);
  for (uint64_t i = 0; i < k; ++i) {
    charge_ops();
    acc = acc * BigInt(n - i);
  }
  return acc;
}

std::string bigrat_to_decimal(const BigRat& v, int digits) {
  if (digits < 1) digits = 1;
  if (digits > 50) digits = 50;
  bool neg = v.negative();
  BigInt num = v.num().abs();
  BigInt den = v.den();
  BigInt scale = BigInt(10).pow(static_cast<uint64_t>(digits));
  BigInt scaled = num * scale;
  BigInt q = scaled / den;
  BigInt r = scaled % den;
  if (r * BigInt(2) >= den) q = q + BigInt(1);
  std::string s = q.str();
  if (static_cast<int>(s.size()) <= digits) {
    s = std::string(static_cast<size_t>(digits + 1 - static_cast<int>(s.size())), '0') + s;
  }
  std::string ip = s.substr(0, s.size() - static_cast<size_t>(digits));
  std::string fp = s.substr(s.size() - static_cast<size_t>(digits));
  while (fp.size() > 1 && fp.back() == '0') fp.pop_back();
  return (neg && (ip != "0" || fp != "0") ? "-" : "") + ip + "." + fp;
}

// =========================================================== Env-aware Evaluator

class EnvEvaluator {
public:
  EnvEvaluator(TurnEnv& env, int rec_depth = 0) : env_(env), rec_depth_(rec_depth) {}

  bool eval_exact(std::string_view expr, BigRat& out,
                  const std::unordered_map<std::string, BigRat>* locals = nullptr) {
    src_ = expr;
    pos_ = 0;
    locals_ = locals;
    numeric_ = true;
    next();
    BigRat v = parse_or();
    skip();
    if (!numeric_ || pos_ != src_.size()) return false;
    out = std::move(v);
    return true;
  }

  bool eval_approx(std::string_view expr, double& out,
                   const std::unordered_map<std::string, BigRat>* locals = nullptr) {
    src_ = expr;
    pos_ = 0;
    locals_ = locals;
    approx_ok_ = true;
    next();
    double v = parse_double_add();
    skip();
    if (!approx_ok_ || pos_ != src_.size() || !std::isfinite(v)) return false;
    out = v;
    return true;
  }

private:
  TurnEnv& env_;
  int rec_depth_ = 0;
  const std::unordered_map<std::string, BigRat>* locals_ = nullptr;
  std::string_view src_;
  size_t pos_ = 0;
  bool numeric_ = true;
  bool approx_ok_ = true;
  int ast_depth_ = 0;

  enum class K { End, Num, Ident, Op, Cmp, LP, RP, Comma } kind_ = K::End;
  std::string_view text_;

  void skip() {
    while (pos_ < src_.size() && std::isspace(static_cast<unsigned char>(src_[pos_]))) ++pos_;
  }

  void next() {
    skip();
    if (pos_ >= src_.size()) { kind_ = K::End; text_ = {}; return; }
    char c = src_[pos_];
    if (c == '(') { kind_ = K::LP; text_ = src_.substr(pos_++, 1); return; }
    if (c == ')') { kind_ = K::RP; text_ = src_.substr(pos_++, 1); return; }
    if (c == ',') { kind_ = K::Comma; text_ = src_.substr(pos_++, 1); return; }
    if (pos_ + 1 < src_.size()) {
      std::string_view two = src_.substr(pos_, 2);
      if (two == "<=" || two == ">=" || two == "==" || two == "!=") {
        kind_ = K::Cmp; text_ = two; pos_ += 2; return;
      }
      if (two == "**") {
        kind_ = K::Op; text_ = "^"; pos_ += 2; return;
      }
      if (two == "//") {
        kind_ = K::Op; text_ = two; pos_ += 2; return;
      }
    }
    if (c == '<' || c == '>') { kind_ = K::Cmp; text_ = src_.substr(pos_++, 1); return; }
    if (c == '+' || c == '-' || c == '*' || c == '/' || c == '%' || c == '^' || c == '!') {
      kind_ = K::Op; text_ = src_.substr(pos_++, 1); return;
    }
    if (c == '0' && pos_ + 2 < src_.size() &&
        (src_[pos_ + 1] == 'x' || src_[pos_ + 1] == 'X' ||
         src_[pos_ + 1] == 'b' || src_[pos_ + 1] == 'B' ||
         src_[pos_ + 1] == 'o' || src_[pos_ + 1] == 'O')) {
      size_t st = pos_;
      pos_ += 2;
      while (pos_ < src_.size() && std::isxdigit(static_cast<unsigned char>(src_[pos_]))) ++pos_;
      kind_ = K::Num; text_ = src_.substr(st, pos_ - st); return;
    }
    if (std::isdigit(static_cast<unsigned char>(c)) || c == '.') {
      size_t st = pos_;
      bool dot = false;
      while (pos_ < src_.size()) {
        char d = src_[pos_];
        if (std::isdigit(static_cast<unsigned char>(d))) ++pos_;
        else if (d == '.' && !dot) { dot = true; ++pos_; }
        else break;
      }
      if (pos_ < src_.size() && (src_[pos_] == 'e' || src_[pos_] == 'E')) {
        size_t save = pos_++;
        if (pos_ < src_.size() && (src_[pos_] == '+' || src_[pos_] == '-')) ++pos_;
        size_t ds = pos_;
        while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_]))) ++pos_;
        if (ds == pos_) pos_ = save;
      }
      kind_ = K::Num; text_ = src_.substr(st, pos_ - st); return;
    }
    if (is_ident_start(c)) {
      size_t st = pos_;
      while (pos_ < src_.size() && is_ident_char(src_[pos_])) ++pos_;
      kind_ = K::Ident; text_ = src_.substr(st, pos_ - st); return;
    }
    kind_ = K::Op; text_ = src_.substr(pos_++, 1);
  }

  BigRat parse_num_lit() {
    BigRat out;
    if (!eval_numeric_expr(text_, out)) { numeric_ = false; return BigRat(0); }
    return out;
  }

  // Exact expression hierarchy: or -> and -> cmp -> add -> mul -> unary -> pow -> primary
  BigRat parse_or() {
    BigRat a = parse_and();
    while (kind_ == K::Ident && text_ == "or") {
      next();
      BigRat b = parse_and();
      a = BigRat((!a.is_zero() || !b.is_zero()) ? 1 : 0);
    }
    return a;
  }

  BigRat parse_and() {
    BigRat a = parse_cmp();
    while (kind_ == K::Ident && text_ == "and") {
      next();
      BigRat b = parse_cmp();
      a = BigRat((!a.is_zero() && !b.is_zero()) ? 1 : 0);
    }
    return a;
  }

  BigRat parse_cmp() {
    BigRat a = parse_add();
    if (kind_ == K::Cmp) {
      std::string op(text_);
      next();
      BigRat b = parse_add();
      if (!numeric_) return BigRat(0);
      bool r = false;
      if (op == "<") r = (a < b);
      else if (op == "<=") r = (a <= b);
      else if (op == ">") r = (a > b);
      else if (op == ">=") r = (a >= b);
      else if (op == "==") r = (a == b);
      else if (op == "!=") r = (a != b);
      return BigRat(r ? 1 : 0);
    }
    return a;
  }

  BigRat parse_add() {
    BigRat a = parse_mul();
    while (kind_ == K::Op && (text_ == "+" || text_ == "-")) {
      char op = text_[0];
      next();
      BigRat b = parse_mul();
      if (!numeric_) return BigRat(0);
      a = (op == '+') ? (a + b) : (a - b);
    }
    return a;
  }

  BigRat parse_mul() {
    BigRat a = parse_unary();
    for (;;) {
      std::string op;
      if (kind_ == K::Op && (text_ == "*" || text_ == "/" || text_ == "%" || text_ == "//")) {
        op = std::string(text_);
        next();
      } else if (kind_ == K::Num || kind_ == K::LP ||
                 (kind_ == K::Ident && text_ != "and" && text_ != "or")) {
        op = "*";
      } else {
        break;
      }
      BigRat b = parse_unary();
      if (!numeric_) return BigRat(0);
      if (op == "*") a = a * b;
      else if (op == "/") {
        if (b.is_zero()) math_fail(ErrorCode::InvalidQuery);
        a = a / b;
      } else if (op == "//") {
        if (!a.is_integer() || !b.is_integer() || b.is_zero()) math_fail(ErrorCode::InvalidQuery);
        BigInt q = a.num() / b.num();
        BigInt r = a.num() % b.num();
        if (!r.is_zero() && (r.negative() != b.num().negative())) q = q - BigInt(1);
        a = BigRat(q);
      } else {
        if (!a.is_integer() || !b.is_integer() || b.is_zero()) math_fail(ErrorCode::InvalidQuery);
        a = BigRat(a.num() % b.num());
      }
    }
    return a;
  }

  BigRat parse_unary() {
    if (++ast_depth_ > 64) math_fail(ErrorCode::LimitExceeded);
    BigRat v;
    if (kind_ == K::Op && (text_ == "+" || text_ == "-")) {
      char op = text_[0];
      next();
      v = parse_unary();
      if (op == '-') v = -v;
    } else if (kind_ == K::Ident && text_ == "not") {
      next();
      v = parse_unary();
      v = BigRat(v.is_zero() ? 1 : 0);
    } else {
      v = parse_pow();
    }
    --ast_depth_;
    return v;
  }

  BigRat parse_pow() {
    BigRat base = parse_primary();
    while (kind_ == K::Op && text_ == "!") {
      next();
      if (!numeric_) return BigRat(0);
      if (!base.is_integer() || base.negative() || base.num().bit_length() > 63) {
        math_fail(ErrorCode::InvalidQuery);
      }
      uint64_t n = base.num().to_u64();
      if (n > 4096) math_fail(ErrorCode::LimitExceeded);
      base = BigRat(BigInt::fact(n));
    }
    if (kind_ == K::Op && text_ == "^") {
      next();
      BigRat e = parse_unary();
      if (!numeric_) return BigRat(0);
      if (!e.is_integer() || e.num().bit_length() > 63) math_fail(ErrorCode::InvalidQuery);
      uint64_t mag = e.num().abs().to_u64();
      if (mag > 1000000) math_fail(ErrorCode::LimitExceeded);
      base = base.pow(e.negative() ? -static_cast<int64_t>(mag) : static_cast<int64_t>(mag));
    }
    return base;
  }

  // Raw balanced argument splitter starting right after '(' for lazy constructs like `if(...)`.
  std::vector<std::string> take_raw_call_args() {
    size_t start = pos_;
    int depth = 1;
    std::vector<std::string> raw;
    size_t seg = start;
    while (pos_ < src_.size() && depth > 0) {
      char c = src_[pos_];
      if (c == '(') ++depth;
      else if (c == ')') {
        --depth;
        if (depth == 0) {
          raw.push_back(trim(src_.substr(seg, pos_ - seg)));
          ++pos_;
          break;
        }
      } else if (c == ',' && depth == 1) {
        raw.push_back(trim(src_.substr(seg, pos_ - seg)));
        seg = pos_ + 1;
      }
      ++pos_;
    }
    if (depth != 0) math_fail(ErrorCode::InvalidQuery);
    next();
    return raw;
  }

  BigRat parse_primary() {
    charge_ops();
    if (kind_ == K::Num) {
      BigRat v = parse_num_lit();
      next();
      return v;
    }
    if (kind_ == K::LP) {
      next();
      BigRat v = parse_or();
      if (kind_ != K::RP) math_fail(ErrorCode::InvalidQuery);
      next();
      return v;
    }
    if (kind_ == K::Ident) {
      std::string name(text_);
      // Special lazy form `if(cond, then_expr, else_expr)` so recursion terminates!
      if (name == "if") {
        skip();
        if (pos_ < src_.size() && src_[pos_] == '(') {
          ++pos_;
          auto rargs = take_raw_call_args();
          if (rargs.size() != 3) math_fail(ErrorCode::InvalidQuery);
          BigRat cond;
          EnvEvaluator sub(env_, rec_depth_ + 1);
          if (!sub.eval_exact(rargs[0], cond, locals_)) { numeric_ = false; return BigRat(0); }
          BigRat out;
          EnvEvaluator br(env_, rec_depth_ + 1);
          if (!br.eval_exact(cond.is_zero() ? rargs[2] : rargs[1], out, locals_)) {
            numeric_ = false;
            return BigRat(0);
          }
          return out;
        }
      }
      // Special lazy forms `sum(expr, var, lo, hi)`, `prod(...)`, `count(...)`
      if (name == "sum" || name == "prod" || name == "count") {
        skip();
        if (pos_ < src_.size() && src_[pos_] == '(') {
          ++pos_;
          auto rargs = take_raw_call_args();
          if (rargs.size() == 4) {
            std::string var = trim(rargs[1]);
            if (!is_simple_ident(var)) math_fail(ErrorCode::InvalidQuery);
            BigRat lo_r, hi_r;
            EnvEvaluator e_lo(env_, rec_depth_ + 1), e_hi(env_, rec_depth_ + 1);
            if (!e_lo.eval_exact(rargs[2], lo_r, locals_) || !e_hi.eval_exact(rargs[3], hi_r, locals_) ||
                !lo_r.is_integer() || !hi_r.is_integer()) {
              math_fail(ErrorCode::InvalidQuery);
            }
            if (lo_r.num().bit_length() > 62 || hi_r.num().bit_length() > 62) {
              math_fail(ErrorCode::LimitExceeded);
            }
            int64_t lo = lo_r.negative() ? -static_cast<int64_t>(lo_r.num().abs().to_u64())
                                         : static_cast<int64_t>(lo_r.num().to_u64());
            int64_t hi = hi_r.negative() ? -static_cast<int64_t>(hi_r.num().abs().to_u64())
                                         : static_cast<int64_t>(hi_r.num().to_u64());
            if (hi >= lo && (hi - lo) > 10000) math_fail(ErrorCode::LimitExceeded);
            BigRat acc(name == "prod" ? 1 : 0);
            std::unordered_map<std::string, BigRat> loc;
            if (locals_) loc = *locals_;
            for (int64_t k = lo; k <= hi; ++k) {
              charge_ops();
              loc[var] = BigRat(BigInt(k));
              BigRat val;
              EnvEvaluator ev(env_, rec_depth_ + 1);
              if (!ev.eval_exact(rargs[0], val, &loc)) { numeric_ = false; return BigRat(0); }
              if (name == "sum") acc = acc + val;
              else if (name == "prod") acc = acc * val;
              else if (!val.is_zero()) acc = acc + BigRat(1);
            }
            return acc;
          }
          // Fall through if not 4-arg form
          numeric_ = false;
          return BigRat(0);
        }
      }

      next();
      bool is_fn = false;
      std::vector<BigRat> args;
      if (kind_ == K::LP) {
        is_fn = true;
        next();
        if (kind_ != K::RP) {
          for (;;) {
            args.push_back(parse_or());
            if (kind_ != K::Comma) break;
            next();
          }
        }
        if (kind_ != K::RP) math_fail(ErrorCode::InvalidQuery);
        next();
      }
      if (!numeric_) return BigRat(0);

      if (!is_fn) {
        if (locals_) {
          if (auto it = locals_->find(name); it != locals_->end()) return it->second;
        }
        if (auto it = env_.vars.find(name); it != env_.vars.end()) return it->second;
        if (name == "true") return BigRat(1);
        if (name == "false") return BigRat(0);
        numeric_ = false;
        return BigRat(0);
      }

      // User-defined memoized function call
      if (auto fit = env_.funcs.find(name); fit != env_.funcs.end()) {
        const UserFunc& uf = fit->second;
        if (args.size() != uf.params.size()) math_fail(ErrorCode::InvalidQuery);
        if (rec_depth_ >= 256) math_fail(ErrorCode::LimitExceeded);
        std::string mkey = name + "(";
        for (size_t i = 0; i < args.size(); ++i) {
          if (i > 0) mkey.push_back(',');
          mkey += format_numeric(args[i]);
        }
        mkey.push_back(')');
        if (auto mit = env_.memo.find(mkey); mit != env_.memo.end()) return mit->second;
        std::unordered_map<std::string, BigRat> loc;
        for (size_t i = 0; i < uf.params.size(); ++i) loc[uf.params[i]] = args[i];
        BigRat res;
        EnvEvaluator sub(env_, rec_depth_ + 1);
        if (!sub.eval_exact(uf.body, res, &loc)) { numeric_ = false; return BigRat(0); }
        if (env_.memo.size() < TurnEnv::kMaxMemo) env_.memo[mkey] = res;
        return res;
      }

      // Built-in numeric/number-theory functions
      auto need = [&](size_t n) { if (args.size() != n) math_fail(ErrorCode::InvalidQuery); };
      if (name == "gcd") {
        need(2);
        if (!args[0].is_integer() || !args[1].is_integer()) math_fail(ErrorCode::InvalidQuery);
        return BigRat(gcd(args[0].num(), args[1].num()));
      }
      if (name == "lcm") {
        need(2);
        if (!args[0].is_integer() || !args[1].is_integer()) math_fail(ErrorCode::InvalidQuery);
        return BigRat(lcm(args[0].num(), args[1].num()));
      }
      if (name == "powmod" || name == "modpow") {
        need(3);
        if (!args[0].is_integer() || !args[1].is_integer() || !args[2].is_integer()) {
          math_fail(ErrorCode::InvalidQuery);
        }
        return BigRat(BigInt::powmod(args[0].num(), args[1].num(), args[2].num()));
      }
      if (name == "modinv") {
        need(2);
        if (!args[0].is_integer() || !args[1].is_integer()) math_fail(ErrorCode::InvalidQuery);
        return BigRat(big_modinv(args[0].num(), args[1].num()));
      }
      if (name == "isprime") {
        need(1);
        if (!args[0].is_integer()) return BigRat(0);
        return BigRat(is_prime_bigint(args[0].num()) ? 1 : 0);
      }
      if (name == "ncr" || name == "comb") {
        need(2);
        if (!args[0].is_integer() || !args[1].is_integer() || args[0].negative() || args[1].negative()) {
          math_fail(ErrorCode::InvalidQuery);
        }
        return BigRat(BigInt::ncr(args[0].num().to_u64(), args[1].num().to_u64()));
      }
      if (name == "perm" || name == "npr") {
        need(2);
        if (!args[0].is_integer() || !args[1].is_integer() || args[0].negative() || args[1].negative()) {
          math_fail(ErrorCode::InvalidQuery);
        }
        return BigRat(big_perm(args[0].num().to_u64(), args[1].num().to_u64()));
      }
      if (name == "fact" || name == "factorial") {
        need(1);
        if (!args[0].is_integer() || args[0].negative()) math_fail(ErrorCode::InvalidQuery);
        uint64_t n = args[0].num().to_u64();
        if (n > 4096) math_fail(ErrorCode::LimitExceeded);
        return BigRat(BigInt::fact(n));
      }
      if (name == "abs") { need(1); return args[0].negative() ? -args[0] : args[0]; }
      if (name == "min") {
        if (args.empty()) math_fail(ErrorCode::InvalidQuery);
        BigRat m = args[0];
        for (const auto& v : args) if (v < m) m = v;
        return m;
      }
      if (name == "max") {
        if (args.empty()) math_fail(ErrorCode::InvalidQuery);
        BigRat m = args[0];
        for (const auto& v : args) if (m < v) m = v;
        return m;
      }
      if (name == "floor" || name == "ceil") {
        need(1);
        if (args[0].is_integer()) return args[0];
        BigInt q = args[0].num() / args[0].den();
        if (args[0].negative() && name == "floor") q = q - BigInt(1);
        if (!args[0].negative() && name == "ceil") q = q + BigInt(1);
        return BigRat(q);
      }
      if (name == "pow") {
        need(2);
        if (!args[1].is_integer()) math_fail(ErrorCode::InvalidQuery);
        uint64_t mag = args[1].num().abs().to_u64();
        if (mag > 1000000) math_fail(ErrorCode::LimitExceeded);
        return args[0].pow(args[1].negative() ? -static_cast<int64_t>(mag) : static_cast<int64_t>(mag));
      }
      if (name == "sqrt") {
        need(1);
        if (args[0].is_integer() && !args[0].negative() && args[0].num().fits_u64()) {
          uint64_t n = args[0].num().to_u64();
          uint64_t r = static_cast<uint64_t>(std::sqrt(static_cast<double>(n)));
          while ((r + 1) * (r + 1) <= n) ++r;
          while (r * r > n) --r;
          if (r * r == n) return BigRat(BigInt(r));
        }
        numeric_ = false;
        return BigRat(0);
      }
      numeric_ = false;
      return BigRat(0);
    }
    numeric_ = false;
    return BigRat(0);
  }

  // Double fallback evaluator for transcendental `evalf(...)`
  double bigrat_to_double(const BigRat& v) {
    return std::strtod(bigrat_to_decimal(v, 18).c_str(), nullptr);
  }
  double parse_double_add() {
    double a = parse_double_mul();
    while (kind_ == K::Op && (text_ == "+" || text_ == "-")) {
      char op = text_[0]; next();
      double b = parse_double_mul();
      a = (op == '+') ? (a + b) : (a - b);
    }
    return a;
  }
  double parse_double_mul() {
    double a = parse_double_unary();
    for (;;) {
      char op = 0;
      if (kind_ == K::Op && (text_ == "*" || text_ == "/")) { op = text_[0]; next(); }
      else if (kind_ == K::Num || kind_ == K::LP || kind_ == K::Ident) { op = '*'; }
      else break;
      double b = parse_double_unary();
      if (op == '*') a *= b;
      else { if (b == 0.0) { approx_ok_ = false; return 0.0; } a /= b; }
    }
    return a;
  }
  double parse_double_unary() {
    if (kind_ == K::Op && (text_ == "+" || text_ == "-")) {
      char op = text_[0]; next();
      double v = parse_double_unary();
      return op == '-' ? -v : v;
    }
    return parse_double_pow();
  }
  double parse_double_pow() {
    double a = parse_double_primary();
    if (kind_ == K::Op && text_ == "^") {
      next();
      double b = parse_double_unary();
      return std::pow(a, b);
    }
    return a;
  }
  double parse_double_primary() {
    if (kind_ == K::Num) {
      double v = std::strtod(std::string(text_).c_str(), nullptr);
      next();
      return v;
    }
    if (kind_ == K::LP) {
      next();
      double v = parse_double_add();
      if (kind_ != K::RP) approx_ok_ = false;
      next();
      return v;
    }
    if (kind_ == K::Ident) {
      std::string name(text_);
      next();
      bool is_fn = false;
      std::vector<double> args;
      if (kind_ == K::LP) {
        is_fn = true; next();
        if (kind_ != K::RP) {
          for (;;) {
            args.push_back(parse_double_add());
            if (kind_ != K::Comma) break;
            next();
          }
        }
        if (kind_ != K::RP) approx_ok_ = false;
        next();
      }
      if (!is_fn) {
        if (name == "pi") return 3.14159265358979323846;
        if (name == "e") return 2.71828182845904523536;
        if (locals_) {
          if (auto it = locals_->find(name); it != locals_->end()) return bigrat_to_double(it->second);
        }
        if (auto it = env_.vars.find(name); it != env_.vars.end()) return bigrat_to_double(it->second);
        approx_ok_ = false;
        return 0.0;
      }
      if (args.size() == 1) {
        double x = args[0];
        if (name == "sin") return std::sin(x);
        if (name == "cos") return std::cos(x);
        if (name == "tan") return std::tan(x);
        if (name == "asin") return std::asin(x);
        if (name == "acos") return std::acos(x);
        if (name == "atan") return std::atan(x);
        if (name == "exp") return std::exp(x);
        if (name == "ln" || name == "log") return std::log(x);
        if (name == "log10") return std::log10(x);
        if (name == "log2") return std::log2(x);
        if (name == "sqrt") return std::sqrt(x);
        if (name == "abs") return std::fabs(x);
        if (name == "floor") return std::floor(x);
        if (name == "ceil") return std::ceil(x);
      }
      approx_ok_ = false;
      return 0.0;
    }
    approx_ok_ = false;
    return 0.0;
  }
};

// =========================================================== Rational Matrix & Stats

std::vector<BigRat> parse_rat_list(std::string_view text, TurnEnv& env) {
  std::string s = trim(text);
  if (s.size() >= 2 && ((s.front() == '[' && s.back() == ']') || (s.front() == '(' && s.back() == ')'))) {
    s = trim(std::string_view(s).substr(1, s.size() - 2));
  }
  auto items = split_comma_args(s);
  if (items.empty() || (items.size() == 1 && items[0].empty())) math_fail(ErrorCode::InvalidQuery);
  if (items.size() > 1024) math_fail(ErrorCode::LimitExceeded);
  std::vector<BigRat> out;
  out.reserve(items.size());
  for (const auto& it : items) {
    BigRat v;
    EnvEvaluator ev(env);
    if (!ev.eval_exact(it, v)) math_fail(ErrorCode::InvalidQuery);
    out.push_back(std::move(v));
  }
  return out;
}

std::vector<std::vector<BigRat>> parse_rat_matrix(std::string_view text, TurnEnv& env) {
  MatrixValue mv = parse_matrix(substitute_env_vars(text, env));
  std::vector<std::vector<BigRat>> m(mv.rows, std::vector<BigRat>(mv.cols));
  for (size_t r = 0; r < mv.rows; ++r) {
    for (size_t c = 0; c < mv.cols; ++c) {
      const Expr& e = mv.at(r, c);
      if (e->kind == NodeKind::Num) m[r][c] = e->num;
      else {
        BigRat v;
        EnvEvaluator ev(env);
        if (!ev.eval_exact(expr_string(e), v)) math_fail(ErrorCode::InvalidQuery);
        m[r][c] = std::move(v);
      }
    }
  }
  return m;
}

std::string format_rat_matrix(const std::vector<std::vector<BigRat>>& m) {
  std::string out = "[";
  for (size_t r = 0; r < m.size(); ++r) {
    if (r > 0) out += ", ";
    out.push_back('[');
    for (size_t c = 0; c < m[r].size(); ++c) {
      if (c > 0) out += ", ";
      out += format_numeric(m[r][c]);
    }
    out.push_back(']');
  }
  out.push_back(']');
  return out;
}

void rref_inplace(std::vector<std::vector<BigRat>>& a) {
  const size_t rows = a.size();
  const size_t cols = rows ? a[0].size() : 0;
  size_t lead = 0;
  for (size_t r = 0; r < rows && lead < cols; ++r) {
    size_t i = r;
    while (i < rows && a[i][lead].is_zero()) ++i;
    while (i == rows) {
      ++lead;
      if (lead == cols) return;
      i = r;
      while (i < rows && a[i][lead].is_zero()) ++i;
    }
    if (i != r) std::swap(a[i], a[r]);
    BigRat lv = a[r][lead];
    for (size_t c = 0; c < cols; ++c) { charge_ops(); a[r][c] = a[r][c] / lv; }
    for (size_t rr = 0; rr < rows; ++rr) {
      if (rr == r || a[rr][lead].is_zero()) continue;
      BigRat f = a[rr][lead];
      for (size_t c = 0; c < cols; ++c) { charge_ops(); a[rr][c] = a[rr][c] - f * a[r][c]; }
    }
    ++lead;
  }
}

} // namespace

std::string substitute_env_vars(std::string_view expr, const TurnEnv& env) {
  if (env.vars.empty()) return std::string(expr);
  std::string out;
  out.reserve(expr.size() + 16);
  for (size_t i = 0; i < expr.size();) {
    if (is_ident_start(expr[i])) {
      size_t st = i++;
      while (i < expr.size() && is_ident_char(expr[i])) ++i;
      std::string id(expr.substr(st, i - st));
      // Do not substitute if followed by '(' (function call)
      size_t j = i;
      while (j < expr.size() && std::isspace(static_cast<unsigned char>(expr[j]))) ++j;
      if (j < expr.size() && expr[j] == '(') {
        out.append(id);
      } else if (auto it = env.vars.find(id); it != env.vars.end()) {
        out.push_back('(');
        out.append(format_numeric(it->second));
        out.push_back(')');
      } else {
        out.append(id);
      }
    } else {
      out.push_back(expr[i++]);
    }
  }
  return out;
}

WorkbenchOutcome eval_workbench_statement(std::string_view statement, TurnEnv& env) {
  WorkbenchOutcome res;
  std::string s = trim(statement);
  if (s.empty()) return res;

  if (s == "reset()" || s == "clear_env()") {
    env.vars.clear();
    env.funcs.clear();
    env.memo.clear();
    res.handled = true;
    res.output = "OK";
    return res;
  }

  // 1. Assignment or function definition: `name := expr`, `f(x, y) := expr`, or `let x = expr`
  size_t def_pos = find_top_level_str(s, ":=");
  if (def_pos != std::string_view::npos) {
    std::string lhs = trim(std::string_view(s).substr(0, def_pos));
    std::string rhs = trim(std::string_view(s).substr(def_pos + 2));
    if (lhs.empty() || rhs.empty()) math_fail(ErrorCode::InvalidQuery);
    std::string fname, fargs;
    if (split_outer_call(lhs, fname, fargs)) {
      if (env.funcs.size() >= TurnEnv::kMaxFuncs && env.funcs.find(fname) == env.funcs.end()) {
        math_fail(ErrorCode::LimitExceeded);
      }
      auto params = split_comma_args(fargs);
      if (params.empty() || params.size() > 3) math_fail(ErrorCode::InvalidQuery);
      for (const auto& p : params) {
        if (!is_simple_ident(p)) math_fail(ErrorCode::InvalidQuery);
      }
      env.funcs[fname] = UserFunc{std::move(params), rhs};
      env.memo.clear(); // invalidate memo cache on redefinition
      res.handled = true;
      res.output = fname + "(" + fargs + ") := " + rhs;
      return res;
    }
    if (!is_simple_ident(lhs)) math_fail(ErrorCode::InvalidQuery);
    if (env.vars.size() >= TurnEnv::kMaxVars && env.vars.find(lhs) == env.vars.end()) {
      math_fail(ErrorCode::LimitExceeded);
    }
    BigRat val;
    EnvEvaluator ev(env);
    if (!ev.eval_exact(rhs, val)) math_fail(ErrorCode::InvalidQuery);
    env.vars[lhs] = val;
    env.memo.clear();
    res.handled = true;
    res.output = format_numeric(val);
    return res;
  }
  if (s.rfind("let ", 0) == 0) {
    size_t eq = find_top_level_str(s, "=");
    if (eq != std::string_view::npos) {
      std::string lhs = trim(std::string_view(s).substr(4, eq - 4));
      std::string rhs = trim(std::string_view(s).substr(eq + 1));
      if (!is_simple_ident(lhs) || rhs.empty()) math_fail(ErrorCode::InvalidQuery);
      if (env.vars.size() >= TurnEnv::kMaxVars && env.vars.find(lhs) == env.vars.end()) {
        math_fail(ErrorCode::LimitExceeded);
      }
      BigRat val;
      EnvEvaluator ev(env);
      if (!ev.eval_exact(rhs, val)) math_fail(ErrorCode::InvalidQuery);
      env.vars[lhs] = val;
      env.memo.clear();
      res.handled = true;
      res.output = format_numeric(val);
      return res;
    }
  }

  // 2. Top-level workbench commands
  std::string name, args_str;
  if (split_outer_call(s, name, args_str)) {
    if (name == "evalf") {
      auto parts = split_comma_args(args_str);
      if (parts.empty() || parts.size() > 2) math_fail(ErrorCode::InvalidQuery);
      int digits = 15;
      if (parts.size() == 2) {
        BigRat dr;
        EnvEvaluator ed(env);
        if (!ed.eval_exact(parts[1], dr) || !dr.is_integer()) math_fail(ErrorCode::InvalidQuery);
        digits = static_cast<int>(dr.num().to_u64());
        if (digits < 1 || digits > 50) math_fail(ErrorCode::LimitExceeded);
      }
      BigRat exact_val;
      EnvEvaluator ev(env);
      if (ev.eval_exact(parts[0], exact_val)) {
        res.handled = true;
        res.code = COS_CODE_APPROX;
        res.output = bigrat_to_decimal(exact_val, digits);
        return res;
      }
      double dv = 0.0;
      EnvEvaluator evd(env);
      if (evd.eval_approx(parts[0], dv)) {
        std::ostringstream os;
        os << std::setprecision(std::min(digits, 15)) << dv;
        res.handled = true;
        res.code = COS_CODE_APPROX;
        res.output = os.str();
        return res;
      }
      math_fail(ErrorCode::InvalidQuery);
    }

    if (name == "extgcd") {
      auto parts = split_comma_args(args_str);
      if (parts.size() != 2) math_fail(ErrorCode::InvalidQuery);
      BigRat a, b;
      EnvEvaluator e1(env), e2(env);
      if (!e1.eval_exact(parts[0], a) || !e2.eval_exact(parts[1], b) ||
          !a.is_integer() || !b.is_integer()) {
        math_fail(ErrorCode::InvalidQuery);
      }
      auto eg = big_extgcd(a.num(), b.num());
      res.handled = true;
      res.output = "(" + eg.g.str() + ", " + eg.x.str() + ", " + eg.y.str() + ")";
      return res;
    }

    if (name == "isprime") {
      auto parts = split_comma_args(args_str);
      if (parts.size() != 1) math_fail(ErrorCode::InvalidQuery);
      BigRat a;
      EnvEvaluator e1(env);
      if (!e1.eval_exact(parts[0], a) || !a.is_integer()) math_fail(ErrorCode::InvalidQuery);
      res.handled = true;
      res.output = is_prime_bigint(a.num()) ? "true" : "false";
      return res;
    }

    if (name == "factor") {
      auto parts = split_comma_args(args_str);
      if (parts.size() != 1) math_fail(ErrorCode::InvalidQuery);
      BigRat a;
      EnvEvaluator e1(env);
      if (e1.eval_exact(parts[0], a) && a.is_integer()) {
        bool incomplete = false;
        res.output = format_factorization(a.num(), incomplete);
        res.handled = true;
        if (incomplete) {
          res.status = COS_STATUS_PARTIAL;
          res.code = COS_CODE_UNKNOWN;
          res.severity = COS_SEVERITY_WARN;
        }
        return res;
      }
      return res; // fall through if symbolic
    }

    if (name == "rref") {
      auto parts = split_comma_args(args_str);
      if (parts.size() != 1) math_fail(ErrorCode::InvalidQuery);
      auto m = parse_rat_matrix(parts[0], env);
      rref_inplace(m);
      res.handled = true;
      res.output = format_rat_matrix(m);
      return res;
    }

    if (name == "solve_lin") {
      auto parts = split_comma_args(args_str);
      if (parts.size() != 2) math_fail(ErrorCode::InvalidQuery);
      auto A = parse_rat_matrix(parts[0], env);
      auto b = parse_rat_list(parts[1], env);
      if (A.empty() || A.size() != b.size()) math_fail(ErrorCode::InvalidQuery);
      const size_t rows = A.size();
      const size_t cols = A[0].size();
      std::vector<std::vector<BigRat>> aug(rows, std::vector<BigRat>(cols + 1));
      for (size_t r = 0; r < rows; ++r) {
        for (size_t c = 0; c < cols; ++c) aug[r][c] = A[r][c];
        aug[r][cols] = b[r];
      }
      rref_inplace(aug);
      size_t rank = 0;
      for (size_t r = 0; r < rows; ++r) {
        bool all_zero = true;
        for (size_t c = 0; c < cols; ++c) {
          if (!aug[r][c].is_zero()) { all_zero = false; break; }
        }
        if (all_zero) {
          if (!aug[r][cols].is_zero()) {
            res.handled = true;
            res.code = COS_CODE_UNKNOWN;
            res.output = "NO_SOLUTION";
            return res;
          }
        } else {
          ++rank;
        }
      }
      if (rank < cols) {
        res.handled = true;
        res.code = COS_CODE_UNKNOWN;
        res.output = "INFINITE_SOLUTIONS";
        return res;
      }
      std::string out = "[";
      for (size_t c = 0; c < cols; ++c) {
        if (c > 0) out += ", ";
        out += format_numeric(aug[c][cols]);
      }
      out.push_back(']');
      res.handled = true;
      res.output = std::move(out);
      return res;
    }

    if (name == "mean" || name == "median" || name == "var" || name == "svar" ||
        name == "std" || name == "sstd") {
      auto vals = parse_rat_list(args_str, env);
      const size_t n = vals.size();
      if (name == "mean") {
        BigRat s(0);
        for (const auto& v : vals) s = s + v;
        res.handled = true;
        res.output = format_numeric(s / BigRat(BigInt(static_cast<uint64_t>(n))));
        return res;
      }
      if (name == "median") {
        std::sort(vals.begin(), vals.end());
        BigRat med = (n & 1u) ? vals[n / 2] : ((vals[n / 2 - 1] + vals[n / 2]) / BigRat(2));
        res.handled = true;
        res.output = format_numeric(med);
        return res;
      }
      const bool sample = (name == "svar" || name == "sstd");
      if (sample && n < 2) math_fail(ErrorCode::InvalidQuery);
      BigRat sum(0);
      for (const auto& v : vals) sum = sum + v;
      BigRat mu = sum / BigRat(BigInt(static_cast<uint64_t>(n)));
      BigRat sq(0);
      for (const auto& v : vals) {
        BigRat d = v - mu;
        sq = sq + d * d;
      }
      BigRat variance = sq / BigRat(BigInt(static_cast<uint64_t>(sample ? (n - 1) : n)));
      if (name == "var" || name == "svar") {
        res.handled = true;
        res.output = format_numeric(variance);
        return res;
      }
      double dv = std::sqrt(std::strtod(bigrat_to_decimal(variance, 18).c_str(), nullptr));
      std::ostringstream os;
      os << std::setprecision(15) << dv;
      res.handled = true;
      res.code = COS_CODE_APPROX;
      res.output = os.str();
      return res;
    }

    if ((name == "sum" || name == "prod") && split_comma_args(args_str).size() == 1) {
      auto vals = parse_rat_list(args_str, env);
      BigRat acc(name == "prod" ? 1 : 0);
      for (const auto& v : vals) acc = (name == "sum") ? (acc + v) : (acc * v);
      res.handled = true;
      res.output = format_numeric(acc);
      return res;
    }
  }

  // 3. Try env-aware exact evaluation when the statement uses env vars/funcs or new builtins
  //    (sum/prod/count/modinv/modpow/comb/perm/if/isprime) so existing CAS/unit/matrix paths stay untouched.
  const bool uses_new =
      !env.vars.empty() || !env.funcs.empty() ||
      s.find("sum(") != std::string::npos || s.find("prod(") != std::string::npos ||
      s.find("count(") != std::string::npos || s.find("modinv(") != std::string::npos ||
      s.find("modpow(") != std::string::npos || s.find("comb(") != std::string::npos ||
      s.find("perm(") != std::string::npos || s.find("npr(") != std::string::npos ||
      s.find("if(") != std::string::npos || s.find("isprime(") != std::string::npos ||
      s.find("//") != std::string::npos;
  if (uses_new && find_top_level_str(s, "->") == std::string_view::npos &&
      s.find(" to ") == std::string::npos) {
    BigRat val;
    EnvEvaluator ev(env);
    if (ev.eval_exact(s, val)) {
      res.handled = true;
      res.output = format_numeric(val);
      return res;
    }
  }

  return res;
}

} // namespace coproc::math
