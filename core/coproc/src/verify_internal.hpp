// OMNI-ONLY — DO NOT UPSTREAM
// coproc_proto — internal helpers shared by <verify> sub-verifiers.
// SPDX-License-Identifier: Apache-2.0
#ifndef COPROC_VERIFY_INTERNAL_HPP
#define COPROC_VERIFY_INTERNAL_HPP

#include <coproc/types.hpp>
#include "text_internal.hpp"

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace coproc {
namespace verify_detail {

struct Diag {
  size_t line = 1;
  size_t col = 1;
  std::string msg;
};

struct VerifyReport {
  ErrorCode abort_code = ErrorCode::Ok; // non-Ok only on Cancel/Timeout/Limit/InvalidQuery
  std::string summary;                  // e.g. "defs=2, lines=14"
  std::vector<Diag> errors;
  std::vector<Diag> warnings;
};

inline void add_diag(std::vector<Diag>& dst, size_t max_diags,
                     size_t line, size_t col, std::string msg) {
  if (dst.size() < max_diags) {
    dst.push_back(Diag{line, col, std::move(msg)});
  }
}

std::string format_report(std::string_view lang, const VerifyReport& rep,
                          size_t max_output_bytes);

VerifyReport verify_python(std::string_view src, size_t max_diags,
                           text_detail::Exec& exec);

VerifyReport verify_cpp(std::string_view src, size_t max_diags,
                        text_detail::Exec& exec);

VerifyReport verify_js_ts(std::string_view src, bool is_ts, size_t max_diags,
                          text_detail::Exec& exec);

} // namespace verify_detail
} // namespace coproc

#endif // COPROC_VERIFY_INTERNAL_HPP
