// coproc_proto — internal helpers for the <text> co-processor.
// SPDX-License-Identifier: Apache-2.0
#ifndef COPROC_TEXT_INTERNAL_HPP
#define COPROC_TEXT_INTERNAL_HPP

#include <coproc/types.hpp>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace coproc {
namespace text_detail {

// Shared per-call execution context: cooperative cancellation, a deterministic
// operation budget (0 == unlimited), and a hard wall deadline.
struct Exec {
  CancelFlag* cancel = nullptr;
  uint64_t budget = 0;
  bool budget_limited = false; // distinguishes exhausted from unlimited
  bool budget_exhausted = false; // set when a charge cannot be satisfied
  Clock::time_point deadline{};
  bool has_deadline = false;

  bool cancelled() const noexcept {
    return cancel != nullptr && cancel->load(std::memory_order_relaxed);
  }
  bool charge(uint64_t cost) noexcept {
    if (!budget_limited) return true;
    if (cost > budget) {
      budget = 0;
      budget_exhausted = true;
      return false;
    }
    budget -= cost;
    return true;
  }
  bool past_deadline() const noexcept {
    return has_deadline && Clock::now() >= deadline;
  }
};

// Full loop checkpoint. Deterministic-budget exhaustion is reported as Timeout
// (same convention as <sym>/<math>); static size/depth caps use LimitExceeded.
inline ErrorCode checkpoint(Exec& e, uint64_t cost = 1) noexcept {
  if (e.cancelled()) return ErrorCode::Cancelled;
  if (!e.charge(cost)) return ErrorCode::Timeout;
  if (e.past_deadline()) return ErrorCode::Timeout;
  return ErrorCode::Ok;
}

// Cheap poll: cancellation + wall deadline without charging the budget.
inline ErrorCode poll(Exec& e) noexcept {
  if (e.cancelled()) return ErrorCode::Cancelled;
  if (e.past_deadline()) return ErrorCode::Timeout;
  return ErrorCode::Ok;
}

inline bool is_ascii_space(unsigned char c) noexcept {
  return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' ||
         c == '\v';
}

inline bool is_ascii_digit(unsigned char c) noexcept {
  return c >= '0' && c <= '9';
}

inline bool is_ascii_alpha(unsigned char c) noexcept {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}

inline bool is_ascii_word_byte(unsigned char c) noexcept {
  // Non-ASCII bytes are treated as word bytes so UTF-8 words stay intact.
  return is_ascii_alpha(c) || is_ascii_digit(c) || c == '_' || c >= 0x80;
}

inline unsigned char ascii_lower(unsigned char c) noexcept {
  return (c >= 'A' && c <= 'Z') ? static_cast<unsigned char>(c + ('a' - 'A')) : c;
}

// Strict UTF-8 decoder. Returns 0 for invalid/truncated input, else the number
// of bytes in the decoded code point. Rejects overlongs, surrogates and values
// above U+10FFFF.
size_t utf8_decode(std::string_view s, size_t i, uint32_t& cp) noexcept;

// Validates strict UTF-8. On failure `bad_offset` is the first invalid byte;
// if `error` is non-null it receives Cancelled/Timeout when the scan itself
// was interrupted (bad_offset is then meaningless).
bool utf8_validate(std::string_view s, uint64_t& codepoints,
                   size_t& bad_offset, Exec* exec = nullptr,
                   ErrorCode* error = nullptr) noexcept;

void utf8_append(std::string& out, uint32_t cp);

} // namespace text_detail
} // namespace coproc

#endif // COPROC_TEXT_INTERNAL_HPP