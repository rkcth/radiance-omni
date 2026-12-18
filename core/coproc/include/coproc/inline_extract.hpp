/*
 * OMNI-ONLY — DO NOT UPSTREAM
 *
 * inline_extract.hpp — Zero-TTFT linear O(N) Markdown fenced code block
 * extractor for request-scoped <sym> and <verify lang="diff"> indexing.
 * Enforces strict per-file, file-count, and total-byte caps (`truncated=true`).
 */
#ifndef COPROC_INLINE_EXTRACT_HPP
#define COPROC_INLINE_EXTRACT_HPP

#include <coproc/types.hpp>

#include <cstddef>
#include <string_view>
#include <vector>

namespace coproc {

struct InlineExtractLimits {
  size_t max_files = 16;
  size_t max_file_bytes = 64u * 1024u;
  size_t max_total_bytes = 256u * 1024u;
};

struct InlineExtractResult {
  std::vector<InlineFile> files;
  bool truncated = false;
};

/// Appends fenced code blocks found in `text` into `acc` while enforcing `lim`.
/// Recognizes ```lang, ```lang:path, ```lang path, ```lang title="path", and
/// preceding `File: `path`` / `// file: path` hints.
void extract_fenced_blocks_into(std::string_view text,
                                InlineExtractResult& acc,
                                const InlineExtractLimits& lim = {});

} // namespace coproc

#endif // COPROC_INLINE_EXTRACT_HPP
