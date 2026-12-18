/*
 * OMNI-ONLY — DO NOT UPSTREAM
 *
 * verify_musicxml.hpp — XML well-formedness + MusicXML 4.0 structural
 * element-order and exact measure beat-sum validator for <verify>.
 */
#ifndef COPROC_VERIFY_MUSICXML_HPP
#define COPROC_VERIFY_MUSICXML_HPP

#include "text_internal.hpp"
#include "verify_internal.hpp"

#include <cstddef>
#include <string_view>

namespace coproc::verify_detail {

VerifyReport verify_musicxml(std::string_view xml,
                             bool require_musicxml,
                             size_t max_diags,
                             text_detail::Exec& exec);

} // namespace coproc::verify_detail

#endif // COPROC_VERIFY_MUSICXML_HPP
