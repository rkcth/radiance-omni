/*
 * OMNI-ONLY — DO NOT UPSTREAM
 *
 * verify_sqlite.hpp — Hardened :memory:-only SQLite 3.55.0 SQL/schema validator
 * for <verify> (extensions disabled, ATTACH/file I/O blocked by authorizer,
 * max_page_count capped, cooperative cancellation/deadline via progress handler).
 */
#ifndef COPROC_VERIFY_SQLITE_HPP
#define COPROC_VERIFY_SQLITE_HPP

#include <coproc/types.hpp>
#include "text_internal.hpp"

#include <cstddef>
#include <string_view>

namespace coproc::verify_detail {

CoResult verify_sqlite_memory(std::string_view sql,
                              size_t max_output_bytes,
                              text_detail::Exec& exec);

} // namespace coproc::verify_detail

#endif // COPROC_VERIFY_SQLITE_HPP
