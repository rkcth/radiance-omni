// coproc_proto — strict UTF-8 helpers for the <text> co-processor.
// SPDX-License-Identifier: Apache-2.0
#include "text_internal.hpp"

namespace coproc {
namespace text_detail {

size_t utf8_decode(std::string_view s, size_t i, uint32_t& cp) noexcept {
  if (i >= s.size()) return 0;
  const unsigned char c0 = static_cast<unsigned char>(s[i]);
  if (c0 < 0x80) {
    cp = c0;
    return 1;
  }
  if (c0 >= 0xC2 && c0 <= 0xDF) {
    if (i + 1 >= s.size()) return 0;
    const unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
    if ((c1 & 0xC0) != 0x80) return 0;
    cp = (static_cast<uint32_t>(c0 & 0x1F) << 6) |
         static_cast<uint32_t>(c1 & 0x3F);
    return 2;
  }
  if (c0 >= 0xE0 && c0 <= 0xEF) {
    if (i + 2 >= s.size()) return 0;
    const unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
    const unsigned char c2 = static_cast<unsigned char>(s[i + 2]);
    if ((c1 & 0xC0) != 0x80 || (c2 & 0xC0) != 0x80) return 0;
    // Overlong (U+0000..U+07FF encoded in 3 bytes) and UTF-16 surrogates.
    if (c0 == 0xE0 && c1 < 0xA0) return 0;
    if (c0 == 0xED && c1 >= 0xA0) return 0;
    cp = (static_cast<uint32_t>(c0 & 0x0F) << 12) |
         (static_cast<uint32_t>(c1 & 0x3F) << 6) |
         static_cast<uint32_t>(c2 & 0x3F);
    return 3;
  }
  if (c0 >= 0xF0 && c0 <= 0xF4) {
    if (i + 3 >= s.size()) return 0;
    const unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
    const unsigned char c2 = static_cast<unsigned char>(s[i + 2]);
    const unsigned char c3 = static_cast<unsigned char>(s[i + 3]);
    if ((c1 & 0xC0) != 0x80 || (c2 & 0xC0) != 0x80 ||
        (c3 & 0xC0) != 0x80) {
      return 0;
    }
    // Overlong (below U+10000) or above U+10FFFF.
    if (c0 == 0xF0 && c1 < 0x90) return 0;
    if (c0 == 0xF4 && c1 >= 0x90) return 0;
    cp = (static_cast<uint32_t>(c0 & 0x07) << 18) |
         (static_cast<uint32_t>(c1 & 0x3F) << 12) |
         (static_cast<uint32_t>(c2 & 0x3F) << 6) |
         static_cast<uint32_t>(c3 & 0x3F);
    return 4;
  }
  // Continuation byte without a lead, or 0xC0/0xC1 (overlong), 0xF5..0xFF.
  return 0;
}

bool utf8_validate(std::string_view s, uint64_t& codepoints,
                   size_t& bad_offset, Exec* exec, ErrorCode* error) noexcept {
  codepoints = 0;
  bad_offset = 0;
  if (error != nullptr) *error = ErrorCode::Ok;
  size_t i = 0;
  uint64_t since_check = 0;
  while (i < s.size()) {
    if (exec != nullptr && since_check >= 64) {
      since_check = 0;
      const ErrorCode e = checkpoint(*exec);
      if (e != ErrorCode::Ok) {
        if (error != nullptr) *error = e;
        return false;
      }
    }
    uint32_t cp = 0;
    const size_t n = utf8_decode(s, i, cp);
    if (n == 0) {
      bad_offset = i;
      return false;
    }
    i += n;
    ++codepoints;
    ++since_check;
  }
  return true;
}

void utf8_append(std::string& out, uint32_t cp) {
  if (cp <= 0x7F) {
    out.push_back(static_cast<char>(cp));
  } else if (cp <= 0x7FF) {
    out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else if (cp <= 0xFFFF) {
    out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else {
    out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  }
}

} // namespace text_detail
} // namespace coproc