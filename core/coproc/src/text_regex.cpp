// coproc_proto — bounded Thompson-NFA regex engine for <text>.
// SPDX-License-Identifier: Apache-2.0
#include "text_regex.hpp"

#include <algorithm>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace coproc {
namespace text_detail {
namespace {

constexpr size_t kMaxParseDepth = 256;

CharSet set_digit() {
  CharSet s;
  for (unsigned char c = '0'; c <= '9'; ++c) s.add(c);
  return s;
}
CharSet set_space() {
  CharSet s;
  for (unsigned char c : {' ', '\t', '\n', '\r', '\f', '\v'}) s.add(c);
  return s;
}
CharSet set_word() {
  CharSet s;
  for (unsigned char c = '0'; c <= '9'; ++c) s.add(c);
  for (unsigned char c = 'A'; c <= 'Z'; ++c) s.add(c);
  for (unsigned char c = 'a'; c <= 'z'; ++c) s.add(c);
  s.add('_');
  for (int c = 0x80; c <= 0xFF; ++c) s.add(static_cast<unsigned char>(c));
  return s;
}
CharSet set_any_except_newline() {
  CharSet s;
  for (int c = 0; c <= 0xFF; ++c) {
    if (c != '\n') s.add(static_cast<unsigned char>(c));
  }
  return s;
}
CharSet set_singleton(unsigned char c) {
  CharSet s;
  s.add(c);
  return s;
}

struct ReNode {
  enum class Kind : uint8_t { Set, Seq, Alt, Star, Plus, Quest, Bol, Eol };
  Kind kind = Kind::Set;
  CharSet set;
  std::vector<std::unique_ptr<ReNode>> kids;
};

class Parser {
public:
  explicit Parser(std::string_view pattern) : p_(pattern) {}

  ErrorCode parse(std::unique_ptr<ReNode>& out) {
    std::unique_ptr<ReNode> root;
    const ErrorCode e = parse_alt(root, 0);
    if (e != ErrorCode::Ok) return e;
    if (pos_ != p_.size()) return ErrorCode::InvalidQuery;
    out = std::move(root);
    return ErrorCode::Ok;
  }

private:
  std::string_view p_;
  size_t pos_ = 0;

  static std::unique_ptr<ReNode> leaf(ReNode::Kind k) {
    auto n = std::make_unique<ReNode>();
    n->kind = k;
    return n;
  }

  ErrorCode parse_alt(std::unique_ptr<ReNode>& out, size_t depth) {
    if (depth > kMaxParseDepth) return ErrorCode::InvalidQuery;
    std::vector<std::unique_ptr<ReNode>> branches;
    for (;;) {
      std::unique_ptr<ReNode> branch;
      const ErrorCode e = parse_concat(branch, depth);
      if (e != ErrorCode::Ok) return e;
      branches.push_back(std::move(branch));
      if (pos_ < p_.size() && p_[pos_] == '|') {
        ++pos_;
        continue;
      }
      break;
    }
    if (branches.empty()) {
      out = leaf(ReNode::Kind::Seq);
      return ErrorCode::Ok;
    }
    if (branches.size() == 1) {
      out = std::move(branches[0]);
      return ErrorCode::Ok;
    }
    auto node = leaf(ReNode::Kind::Alt);
    node->kids = std::move(branches);
    out = std::move(node);
    return ErrorCode::Ok;
  }

  ErrorCode parse_concat(std::unique_ptr<ReNode>& out, size_t depth) {
    auto node = leaf(ReNode::Kind::Seq);
    while (pos_ < p_.size() && p_[pos_] != '|' && p_[pos_] != ')') {
      std::unique_ptr<ReNode> atom;
      const ErrorCode e = parse_repeat(atom, depth);
      if (e != ErrorCode::Ok) return e;
      node->kids.push_back(std::move(atom));
    }
    out = std::move(node);
    return ErrorCode::Ok;
  }

  ErrorCode parse_repeat(std::unique_ptr<ReNode>& out, size_t depth) {
    std::unique_ptr<ReNode> atom;
    const ErrorCode e = parse_atom(atom, depth);
    if (e != ErrorCode::Ok) return e;
    if (pos_ >= p_.size()) {
      out = std::move(atom);
      return ErrorCode::Ok;
    }
    ReNode::Kind kind;
    switch (p_[pos_]) {
      case '*': kind = ReNode::Kind::Star; break;
      case '+': kind = ReNode::Kind::Plus; break;
      case '?': kind = ReNode::Kind::Quest; break;
      default:
        out = std::move(atom);
        return ErrorCode::Ok;
    }
    ++pos_;
    // Reject chained quantifiers (a**, a+?) which are almost always mistakes.
    if (pos_ < p_.size() &&
        (p_[pos_] == '*' || p_[pos_] == '+' || p_[pos_] == '?')) {
      return ErrorCode::InvalidQuery;
    }
    auto wrap = leaf(kind);
    wrap->kids.push_back(std::move(atom));
    out = std::move(wrap);
    return ErrorCode::Ok;
  }

  ErrorCode parse_atom(std::unique_ptr<ReNode>& out, size_t depth) {
    if (pos_ >= p_.size()) return ErrorCode::InvalidQuery;
    const char c = p_[pos_++];
    switch (c) {
      case '(':
        return parse_group(out, depth + 1);
      case '[': {
        auto node = leaf(ReNode::Kind::Set);
        const ErrorCode e = parse_class(node->set);
        if (e != ErrorCode::Ok) return e;
        out = std::move(node);
        return ErrorCode::Ok;
      }
      case '.': {
        auto node = leaf(ReNode::Kind::Set);
        node->set = set_any_except_newline();
        out = std::move(node);
        return ErrorCode::Ok;
      }
      case '^':
        out = leaf(ReNode::Kind::Bol);
        return ErrorCode::Ok;
      case '$':
        out = leaf(ReNode::Kind::Eol);
        return ErrorCode::Ok;
      case '\\': {
        CharSet s;
        const ErrorCode e = parse_escape(s);
        if (e != ErrorCode::Ok) return e;
        auto node = leaf(ReNode::Kind::Set);
        node->set = s;
        out = std::move(node);
        return ErrorCode::Ok;
      }
      case '*':
      case '+':
      case '?':
      case ')':
      case ']':
      case '{':
      case '}':
        // Quantifiers with no atom and unbalanced/brace syntax are unsupported
        // in this deliberately small linear-time engine.
        return ErrorCode::InvalidQuery;
      default: {
        auto node = leaf(ReNode::Kind::Set);
        node->set = set_singleton(static_cast<unsigned char>(c));
        out = std::move(node);
        return ErrorCode::Ok;
      }
    }
  }

  ErrorCode parse_group(std::unique_ptr<ReNode>& out, size_t depth) {
    if (depth > kMaxParseDepth) return ErrorCode::InvalidQuery;
    std::unique_ptr<ReNode> inner;
    const ErrorCode e = parse_alt(inner, depth);
    if (e != ErrorCode::Ok) return e;
    if (pos_ >= p_.size() || p_[pos_] != ')') return ErrorCode::InvalidQuery;
    ++pos_;
    out = std::move(inner);
    return ErrorCode::Ok;
  }

  // Parses a class item, possibly a multi-byte set for \d/\w/\s. Returns
  // false if this item is a set escape that cannot participate in a range.
  ErrorCode parse_class_item(CharSet& out, bool& is_single, unsigned char& single) {
    if (pos_ >= p_.size()) return ErrorCode::InvalidQuery;
    const char c = p_[pos_++];
    if (c == '\\') return parse_escape_class(out, is_single, single);
    is_single = true;
    single = static_cast<unsigned char>(c);
    out = set_singleton(single);
    return ErrorCode::Ok;
  }

  ErrorCode parse_escape_class(CharSet& out, bool& is_single,
                               unsigned char& single) {
    if (pos_ >= p_.size()) return ErrorCode::InvalidQuery;
    const char c = p_[pos_++];
    switch (c) {
      case 'd':
      case 'D':
      case 'w':
      case 'W':
      case 's':
      case 'S': {
        CharSet s = (c == 'd' || c == 'D')
                        ? set_digit()
                        : ((c == 'w' || c == 'W') ? set_word() : set_space());
        if (c == 'D' || c == 'W' || c == 'S') s.negate();
        out = s;
        is_single = false;
        return ErrorCode::Ok;
      }
      case 'n': out = set_singleton('\n'); break;
      case 't': out = set_singleton('\t'); break;
      case 'r': out = set_singleton('\r'); break;
      case 'f': out = set_singleton('\f'); break;
      case 'v': out = set_singleton('\v'); break;
      case '0': out = set_singleton('\0'); break;
      case 'x': {
        unsigned char v = 0;
        if (!parse_hex2(v)) return ErrorCode::InvalidQuery;
        out = set_singleton(v);
        break;
      }
      default:
        if (c >= '1' && c <= '9') return ErrorCode::InvalidQuery; // backreference
        out = set_singleton(static_cast<unsigned char>(c));
        break;
    }
    is_single = true;
    single = 0;
    for (int c = 0; c <= 0xFF; ++c) {
      if (out.has(static_cast<unsigned char>(c))) {
        single = static_cast<unsigned char>(c);
        break;
      }
    }
    return ErrorCode::Ok;
  }

  ErrorCode parse_escape(CharSet& out) {
    if (pos_ >= p_.size()) return ErrorCode::InvalidQuery;
    const char c = p_[pos_++];
    switch (c) {
      case 'd': out = set_digit(); return ErrorCode::Ok;
      case 'D': out = set_digit(); out.negate(); return ErrorCode::Ok;
      case 'w': out = set_word(); return ErrorCode::Ok;
      case 'W': out = set_word(); out.negate(); return ErrorCode::Ok;
      case 's': out = set_space(); return ErrorCode::Ok;
      case 'S': out = set_space(); out.negate(); return ErrorCode::Ok;
      case 'n': out = set_singleton('\n'); return ErrorCode::Ok;
      case 't': out = set_singleton('\t'); return ErrorCode::Ok;
      case 'r': out = set_singleton('\r'); return ErrorCode::Ok;
      case 'f': out = set_singleton('\f'); return ErrorCode::Ok;
      case 'v': out = set_singleton('\v'); return ErrorCode::Ok;
      case '0': out = set_singleton('\0'); return ErrorCode::Ok;
      case 'x': {
        unsigned char v = 0;
        if (!parse_hex2(v)) return ErrorCode::InvalidQuery;
        out = set_singleton(v);
        return ErrorCode::Ok;
      }
      default:
        if (c >= '1' && c <= '9') return ErrorCode::InvalidQuery;
        // Escaped metacharacters and ordinary characters are literals.
        out = set_singleton(static_cast<unsigned char>(c));
        return ErrorCode::Ok;
    }
  }

  bool parse_hex2(unsigned char& value) {
    if (p_.size() - pos_ < 2) return false;
    auto hex = [](char c) -> int {
      if (c >= '0' && c <= '9') return c - '0';
      if (c >= 'a' && c <= 'f') return c - 'a' + 10;
      if (c >= 'A' && c <= 'F') return c - 'A' + 10;
      return -1;
    };
    const int hi = hex(p_[pos_]);
    const int lo = hex(p_[pos_ + 1]);
    if (hi < 0 || lo < 0) return false;
    value = static_cast<unsigned char>((hi << 4) | lo);
    pos_ += 2;
    return true;
  }

  ErrorCode parse_class(CharSet& out) {
    out = CharSet{};
    bool negate = false;
    if (pos_ < p_.size() && p_[pos_] == '^') {
      negate = true;
      ++pos_;
    }
    bool first = true;
    bool have_any = false;
    CharSet total;
    while (pos_ < p_.size() && (p_[pos_] != ']' || first)) {
      first = false;
      CharSet item;
      bool is_single = false;
      unsigned char single = 0;
      const ErrorCode e = parse_class_item(item, is_single, single);
      if (e != ErrorCode::Ok) return e;
      // Range only when both endpoints are single literal bytes.
      if (is_single && pos_ < p_.size() && p_[pos_] == '-' &&
          pos_ + 1 < p_.size() && p_[pos_ + 1] != ']') {
        ++pos_; // '-'
        CharSet rhs;
        bool rhs_single = false;
        unsigned char rhs_value = 0;
        const ErrorCode re = parse_class_item(rhs, rhs_single, rhs_value);
        if (re != ErrorCode::Ok) return re;
        if (!rhs_single || single > rhs_value) return ErrorCode::InvalidQuery;
        for (int c = single; c <= rhs_value; ++c) {
          total.add(static_cast<unsigned char>(c));
        }
        have_any = true;
        continue;
      }
      for (int c = 0; c <= 0xFF; ++c) {
        if (item.has(static_cast<unsigned char>(c))) {
          total.add(static_cast<unsigned char>(c));
        }
      }
      have_any = true;
    }
    if (pos_ >= p_.size() || p_[pos_] != ']') return ErrorCode::InvalidQuery;
    ++pos_;
    if (!have_any) return ErrorCode::InvalidQuery;
    if (negate) total.negate();
    out = total;
    return ErrorCode::Ok;
  }
};

struct Frag {
  int start = -1;
  std::vector<std::pair<int, int>> outs; // (instruction, slot 0=x 1=y)
};

class Compiler {
public:
  explicit Compiler(size_t max_states) : max_states_(max_states) {}

  ErrorCode compile(const std::unique_ptr<ReNode>& root, RegexProgram& out) {
    Frag frag;
    const ErrorCode e = emit(root, frag);
    if (e != ErrorCode::Ok) return e;
    const int match = add(RegexProgram::Op::Match);
    if (match < 0) return ErrorCode::LimitExceeded;
    for (auto [pc, slot] : frag.outs) patch(pc, slot, match);
    out.start = frag.start;
    out.code = std::move(code_);
    return ErrorCode::Ok;
  }

private:
  std::vector<RegexProgram::Inst> code_;
  size_t max_states_;

  int add(RegexProgram::Op op) {
    if (code_.size() >= max_states_) return -1;
    RegexProgram::Inst inst;
    inst.op = op;
    code_.push_back(std::move(inst));
    return static_cast<int>(code_.size()) - 1;
  }

  void patch(int pc, int slot, int target) {
    if (slot == 0) code_[static_cast<size_t>(pc)].x = target;
    else code_[static_cast<size_t>(pc)].y = target;
  }

  static std::vector<std::pair<int, int>> concat_outs(
      std::vector<std::pair<int, int>> a,
      const std::vector<std::pair<int, int>>& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
  }

  ErrorCode emit(const std::unique_ptr<ReNode>& node, Frag& out) {
    switch (node->kind) {
      case ReNode::Kind::Set: {
        const int pc = add(RegexProgram::Op::Char);
        if (pc < 0) return ErrorCode::LimitExceeded;
        code_[static_cast<size_t>(pc)].set = node->set;
        out.start = pc;
        out.outs = {{pc, 0}};
        return ErrorCode::Ok;
      }
      case ReNode::Kind::Bol:
      case ReNode::Kind::Eol: {
        const int pc = add(node->kind == ReNode::Kind::Bol
                               ? RegexProgram::Op::Bol
                               : RegexProgram::Op::Eol);
        if (pc < 0) return ErrorCode::LimitExceeded;
        out.start = pc;
        out.outs = {{pc, 0}};
        return ErrorCode::Ok;
      }
      case ReNode::Kind::Seq: {
        if (node->kids.empty()) {
          const int pc = add(RegexProgram::Op::Jmp);
          if (pc < 0) return ErrorCode::LimitExceeded;
          out.start = pc;
          out.outs = {{pc, 0}};
          return ErrorCode::Ok;
        }
        Frag acc;
        const ErrorCode first = emit(node->kids[0], acc);
        if (first != ErrorCode::Ok) return first;
        for (size_t i = 1; i < node->kids.size(); ++i) {
          Frag next;
          const ErrorCode e = emit(node->kids[i], next);
          if (e != ErrorCode::Ok) return e;
          for (auto [pc, slot] : acc.outs) patch(pc, slot, next.start);
          acc.start = acc.start;
          acc.outs = std::move(next.outs);
        }
        out = std::move(acc);
        return ErrorCode::Ok;
      }
      case ReNode::Kind::Alt: {
        if (node->kids.empty()) return ErrorCode::InvalidQuery;
        std::vector<Frag> branches(node->kids.size());
        std::vector<std::pair<int, int>> outs;
        for (size_t i = 0; i < node->kids.size(); ++i) {
          const ErrorCode e = emit(node->kids[i], branches[i]);
          if (e != ErrorCode::Ok) return e;
          outs = concat_outs(std::move(outs), branches[i].outs);
        }
        // Right-associated split chain: b0 | b1 | b2 | ...
        int start = branches.back().start;
        for (size_t i = node->kids.size() - 1; i-- > 0;) {
          const int split = add(RegexProgram::Op::Split);
          if (split < 0) return ErrorCode::LimitExceeded;
          code_[static_cast<size_t>(split)].x = branches[i].start;
          code_[static_cast<size_t>(split)].y = start;
          start = split;
        }
        out.start = start;
        out.outs = std::move(outs);
        return ErrorCode::Ok;
      }
      case ReNode::Kind::Star: {
        const int split = add(RegexProgram::Op::Split);
        if (split < 0) return ErrorCode::LimitExceeded;
        Frag child;
        const ErrorCode e = emit(node->kids[0], child);
        if (e != ErrorCode::Ok) return e;
        code_[static_cast<size_t>(split)].x = child.start;
        for (auto [pc, slot] : child.outs) patch(pc, slot, split);
        out.start = split;
        out.outs = {{split, 1}};
        return ErrorCode::Ok;
      }
      case ReNode::Kind::Plus: {
        Frag child;
        const ErrorCode e = emit(node->kids[0], child);
        if (e != ErrorCode::Ok) return e;
        const int split = add(RegexProgram::Op::Split);
        if (split < 0) return ErrorCode::LimitExceeded;
        code_[static_cast<size_t>(split)].x = child.start;
        for (auto [pc, slot] : child.outs) patch(pc, slot, split);
        out.start = child.start;
        out.outs = {{split, 1}};
        return ErrorCode::Ok;
      }
      case ReNode::Kind::Quest: {
        const int split = add(RegexProgram::Op::Split);
        if (split < 0) return ErrorCode::LimitExceeded;
        Frag child;
        const ErrorCode e = emit(node->kids[0], child);
        if (e != ErrorCode::Ok) return e;
        code_[static_cast<size_t>(split)].x = child.start;
        out.start = split;
        out.outs = concat_outs({{split, 1}}, child.outs);
        return ErrorCode::Ok;
      }
    }
    return ErrorCode::InvalidQuery;
  }
};

class Nfa {
public:
  Nfa(const RegexProgram& program, std::string_view input, Exec& exec)
      : prog_(program),
        input_(input),
        exec_(exec),
        capacity_(program.code.size()),
        cur_seen_(program.code.size(), 0),
        next_seen_(program.code.size(), 0),
        // Each generation has at most `code.size()` live threads, plus a
        // freshly seeded copy; scratch is bounded by epsilon edges (< 2*N).
        storage_a_(new Thread[program.code.size() * 2 + 2]),
        storage_b_(new Thread[program.code.size() * 2 + 2]),
        scratch_(new Thread[program.code.size() * 4 + 4]) {
    clist_ = storage_a_.get();
    nlist_ = storage_b_.get();
    list_capacity_ = capacity_ * 2 + 2;
  }

  bool run(bool full_match, size_t& match_begin, size_t& match_end,
           ErrorCode& error) {
    error = ErrorCode::Ok;
    found_ = false;
    best_start_ = 0;
    best_end_ = 0;
    if (prog_.code.empty() || capacity_ == 0) {
      error = ErrorCode::Internal;
      return false;
    }

    size_t clock_counter = 0;
    for (size_t pos = 0; pos <= input_.size(); ++pos) {
      if (exec_.cancelled()) {
        error = ErrorCode::Cancelled;
        return false;
      }
      if (exec_.budget_limited) {
        if (exec_.budget == 0) {
          error = ErrorCode::Timeout;
          return false;
        }
        --exec_.budget;
      }
      // steady_clock is comparatively expensive: poll it periodically while
      // still bounding cancellation latency by a small fixed byte window.
      if ((++clock_counter & 0xFFu) == 0 && exec_.past_deadline()) {
        error = ErrorCode::Timeout;
        return false;
      }
      ++generation_;
      if (generation_ == 0) { // wrapped: clear marks
        std::fill(cur_seen_.begin(), cur_seen_.end(), 0);
        std::fill(next_seen_.begin(), next_seen_.end(), 0);
        generation_ = 1;
      }
      // Seed every position until a leftmost match is known; existing threads
      // were seeded at earlier positions and keep priority (append last).
      if ((full_match && pos == 0) || (!full_match && !found_)) {
        if (!add_thread(clist_, clist_n_, cur_seen_, prog_.start, pos, pos)) {
          error = abort_error();
          return false;
        }
      }
      for (size_t ti = 0; ti < clist_n_; ++ti) {
        const Thread t = clist_[ti];
        if (t.pc < 0 || static_cast<size_t>(t.pc) >= prog_.code.size()) {
          error = ErrorCode::Internal;
          return false;
        }
        const RegexProgram::Inst& inst = prog_.code[static_cast<size_t>(t.pc)];
        switch (inst.op) {
          case RegexProgram::Op::Char:
            if (pos < input_.size() &&
                inst.set.has(static_cast<unsigned char>(input_[pos]))) {
              if (!add_thread(nlist_, nlist_n_, next_seen_, inst.x, t.start,
                              pos + 1)) {
                error = abort_error();
                return false;
              }
            }
            break;
          case RegexProgram::Op::Match:
            if (full_match && pos != input_.size()) break;
            if (!found_ || t.start < best_start_ ||
                (t.start == best_start_ && pos > best_end_)) {
              found_ = true;
              best_start_ = t.start;
              best_end_ = pos;
            }
            break;
          case RegexProgram::Op::Split:
          case RegexProgram::Op::Jmp:
          case RegexProgram::Op::Bol:
          case RegexProgram::Op::Eol:
            error = ErrorCode::Internal; // handled by add_thread
            return false;
        }
      }
      std::swap(clist_, nlist_);
      std::swap(clist_n_, nlist_n_);
      nlist_n_ = 0;
      cur_seen_.swap(next_seen_);
      std::fill(next_seen_.begin(), next_seen_.end(), 0);
      if (found_ && clist_n_ == 0) break;
    }
    if (found_) {
      match_begin = best_start_;
      match_end = best_end_;
    }
    return found_;
  }

private:
  struct Thread {
    int pc;
    size_t start;
  };

  const RegexProgram& prog_;
  std::string_view input_;
  Exec& exec_;
  size_t capacity_;
  size_t list_capacity_ = 0;
  Thread* clist_ = nullptr;
  Thread* nlist_ = nullptr;
  size_t clist_n_ = 0;
  size_t nlist_n_ = 0;
  std::vector<uint32_t> cur_seen_;
  std::vector<uint32_t> next_seen_;
  std::unique_ptr<Thread[]> storage_a_;
  std::unique_ptr<Thread[]> storage_b_;
  std::unique_ptr<Thread[]> scratch_;
  uint32_t generation_ = 0;
  bool found_ = false;
  bool charge_failed_ = false;
  size_t best_start_ = 0;
  size_t best_end_ = 0;

  ErrorCode abort_error() const noexcept {
    if (charge_failed_) return ErrorCode::Timeout;
    return ErrorCode::Internal;
  }

  // Follows epsilon/assertion transitions iteratively, preserving priority
  // order. `pos` is the input position at which assertions evaluate.
  bool add_thread(Thread* list, size_t& list_n, std::vector<uint32_t>& seen,
                  int pc, size_t start, size_t pos) {
    size_t scratch_n = 0;
    const size_t scratch_capacity = capacity_ * 4 + 4;
    scratch_[scratch_n++] = {pc, start};
    while (scratch_n != 0) {
      const Thread t = scratch_[--scratch_n];
      if (t.pc < 0 || static_cast<size_t>(t.pc) >= prog_.code.size()) {
        return false;
      }
      if (!charge()) return false;
      uint32_t& mark = seen[static_cast<size_t>(t.pc)];
      if (mark == generation_) continue;
      mark = generation_;
      const RegexProgram::Inst& inst = prog_.code[static_cast<size_t>(t.pc)];
      switch (inst.op) {
        case RegexProgram::Op::Jmp:
          if (scratch_n >= scratch_capacity) return false;
          scratch_[scratch_n++] = {inst.x, t.start};
          break;
        case RegexProgram::Op::Split:
          // Lower-priority branch pushed first so x is followed first.
          if (scratch_n + 2 > scratch_capacity) return false;
          scratch_[scratch_n++] = {inst.y, t.start};
          scratch_[scratch_n++] = {inst.x, t.start};
          break;
        case RegexProgram::Op::Bol:
          if (pos == 0) {
            if (scratch_n >= scratch_capacity) return false;
            scratch_[scratch_n++] = {inst.x, t.start};
          }
          break;
        case RegexProgram::Op::Eol:
          if (pos == input_.size()) {
            if (scratch_n >= scratch_capacity) return false;
            scratch_[scratch_n++] = {inst.x, t.start};
          }
          break;
        case RegexProgram::Op::Char:
        case RegexProgram::Op::Match:
          if (list_n >= list_capacity_) return false;
          list[list_n++] = t;
          break;
      }
    }
    return true;
  }

  bool charge() {
    if (exec_.budget_limited) {
      if (exec_.budget == 0) {
        charge_failed_ = true;
        return false;
      }
      --exec_.budget;
    }
    return true;
  }
};} // namespace

ErrorCode regex_compile(std::string_view pattern, size_t max_states,
                        RegexProgram& out) {
  if (max_states == 0) return ErrorCode::LimitExceeded;
  Parser parser(pattern);
  std::unique_ptr<ReNode> root;
  const ErrorCode parsed = parser.parse(root);
  if (parsed != ErrorCode::Ok) return parsed;
  Compiler compiler(max_states);
  return compiler.compile(root, out);
}

bool regex_find(const RegexProgram& program, std::string_view input,
                bool full_match, Exec& exec, size_t& match_begin,
                size_t& match_end, ErrorCode& error) {
  Nfa nfa(program, input, exec);
  return nfa.run(full_match, match_begin, match_end, error);
}

} // namespace text_detail
} // namespace coproc