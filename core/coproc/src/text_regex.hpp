// coproc_proto — bounded Thompson-NFA regex engine for <text>.
// SPDX-License-Identifier: Apache-2.0
#ifndef COPROC_TEXT_REGEX_HPP
#define COPROC_TEXT_REGEX_HPP

#include <coproc/types.hpp>
#include "text_internal.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace coproc {
namespace text_detail {

// Byte-oriented character set. Non-ASCII UTF-8 bytes are ordinary literal
// bytes; '.' matches any byte except '\n'. Class escapes follow ASCII rules
// plus bytes >= 0x80 for \w so UTF-8 words stay contiguous.
struct CharSet {
  std::array<uint64_t, 4> bits{};

  void add(unsigned char c) noexcept { bits[c >> 6] |= 1ULL << (c & 63); }
  bool has(unsigned char c) const noexcept {
    return (bits[c >> 6] >> (c & 63)) & 1ULL;
  }
  CharSet& negate() noexcept {
    for (auto& w : bits) w = ~w;
    return *this;
  }
};

struct RegexProgram {
  enum class Op : uint8_t { Char, Split, Jmp, Match, Bol, Eol };

  struct Inst {
    Op op = Op::Match;
    int x = -1;
    int y = -1;
    CharSet set; // valid iff op == Char
  };

  std::vector<Inst> code;
  int start = 0;
};

// Compiles pattern. On error: InvalidQuery (syntax / unsupported construct /
// backreference) or LimitExceeded (more than max_states instructions).
ErrorCode regex_compile(std::string_view pattern, size_t max_states,
                        RegexProgram& out);

// Leftmost-longest search. Returns true if a match exists. match_begin/end
// receive byte offsets.
bool regex_find(const RegexProgram& program, std::string_view input,
                bool full_match, Exec& exec, size_t& match_begin,
                size_t& match_end, ErrorCode& error);

} // namespace text_detail
} // namespace coproc

#endif // COPROC_TEXT_REGEX_HPP