/* omni_canonical.h -- Shared canonical .omni v1.0 wire construction, I/O, and SemVer helpers.
 *
 * OMNI-ONLY — DO NOT UPSTREAM (Omni-Only: true (do not upstream))
 *
 * Single source of truth for OmniHeader, OmniSectionEntry, OmniFooter, alignment padding,
 * Merkle digest, and tail layout simulation shared across omni-pack, omni-cvec, diff, and patch.
 */
#pragma once

#include "../../abi/omni_hats_format.h"
#include "omni.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace rad {

/* Overflow-safe power-of-two alignment helper. Returns false on overflow or invalid alignment. */
bool omni_align_up_checked(uint64_t x, uint64_t align, uint64_t* out);

/* Unchecked align_up (callers must ensure align is power of two and x + align - 1 does not overflow). */
inline uint64_t omni_align_up(uint64_t x, uint64_t align) {
    return (x + (align - 1ull)) & ~(align - 1ull);
}

/* Header IEEE 802.3 CRC32 over bytes [0x00 .. 0x38). */
uint32_t omni_compute_header_crc32(const OmniHeader& h);

/* Footer Merkle root SHA-256(footer[0..32) || dir_bytes). */
std::array<uint8_t, 32> omni_compute_footer_merkle(const OmniFooter& f, const void* dir_bytes,
                                                   size_t dir_size);

/* Compute OmniHeader::flags from active (non-tombstone) sections. */
uint32_t omni_compute_header_flags(const std::vector<OmniSectionInfo>& sections);

/* Pack an OmniSectionInfo into the wire 128-byte OmniSectionEntry. */
void omni_pack_section_entry(const OmniSectionInfo& s, OmniSectionEntry* out);

/* Build canonical OmniFooter (and optionally packed OmniSectionEntry directory). */
OmniFooter omni_build_canonical_footer(uint32_t artifact_version, uint64_t dir_off,
                                       const std::vector<OmniSectionInfo>& sections,
                                       std::vector<OmniSectionEntry>* raw_dir_out = nullptr);

/* Build canonical 64-byte OmniHeader with computed flags and IEEE CRC32. */
OmniHeader omni_build_canonical_header(uint32_t artifact_version, uint32_t section_align,
                                       uint64_t created_epoch, uint64_t weights_off,
                                       uint64_t weights_size, uint64_t footer_off,
                                       const std::vector<OmniSectionInfo>& sections);

/* Build the exact zero-padded preamble page [0 .. hdr.section_align) for whole-file SHA-256. */
std::vector<uint8_t> omni_build_header_page(const OmniHeader& hdr);

/* Spec for a trailing section in canonical tail layout simulation. */
struct OmniCanonicalTailSectionSpec {
    uint32_t section_type             = 0;
    uint32_t flags                    = 0;
    std::string name;
    uint32_t section_artifact_version = 0;
    uint64_t size                     = 0;
    uint64_t generation               = 1;
    uint8_t  sha256[32]               = {0};
};

/* Result of deterministic in-memory canonical tail reconstruction. */
struct OmniCanonicalLayout {
    OmniHeader                    header{};
    OmniFooter                    footer{};
    std::vector<OmniSectionInfo>  sections;
    std::vector<OmniSectionEntry> raw_dir;
    uint64_t                      dir_offset  = 0;
    uint64_t                      footer_off  = 0;
    uint64_t                      file_size   = 0;
};

/* Deterministically simulate the exact reconstructed .omni layout starting from unchanged
 * `prefix_sections` ending at `tail_base`, followed by `tail_specs` in exact order.
 * Shared by `omni-cvec diff` (Merkle self-assertion) and `omni-cvec patch` (deterministic header). */
int omni_simulate_canonical_layout(const std::vector<OmniSectionInfo>& prefix_sections,
                                   uint64_t tail_base,
                                   uint32_t section_align,
                                   uint32_t artifact_version,
                                   uint64_t created_epoch,
                                   const std::vector<OmniCanonicalTailSectionSpec>& tail_specs,
                                   OmniCanonicalLayout* out,
                                   std::string* err = nullptr);

/* Low-level exact I/O and durability helpers. */
int omni_pread_exact(int fd, void* dst, size_t n, uint64_t off, const std::string& path,
                     std::string* err = nullptr);
int omni_pwrite_exact(int fd, const void* src, size_t n, uint64_t off, const std::string& path,
                      std::string* err = nullptr);
int omni_write_zeros_at(int fd, uint64_t from, uint64_t to, const std::string& path,
                        std::string* err = nullptr);
int omni_fsync_fd(int fd, const std::string& path, std::string* err = nullptr);
int omni_fdatasync_fd(int fd, const std::string& path, std::string* err = nullptr);
int omni_fsync_parent_dir(const std::string& file_path, std::string* err = nullptr);

/* SemVer parsing & comparison with Radiance Omni `-omni.N` post-release awareness.
 * Ordering: 3.2.0-rc.1 < 3.2.0 < 3.2.0-omni.1 < 3.2.0-omni.2 < 3.2.1.
 * Returns true if `s` is a valid SemVer string (optionally prefixed with 'v'/'V'). */
bool omni_is_valid_semver(const std::string& s);

/* Returns < 0 if a < b, 0 if a == b, > 0 if a > b.
 * Sets *ok = false if either string fails strict SemVer parsing. */
int omni_compare_semver(const std::string& a, const std::string& b, bool* ok = nullptr);

}  /* namespace rad */
