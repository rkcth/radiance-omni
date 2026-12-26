/* omni_canonical.cpp -- Shared canonical .omni v1.0 wire construction, I/O, and SemVer helpers.
 *
 * OMNI-ONLY — DO NOT UPSTREAM (Omni-Only: true (do not upstream))
 */
#include "omni_canonical.h"
#include "crypto_hash.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <limits>
#include <unistd.h>

namespace rad {

bool omni_align_up_checked(uint64_t x, uint64_t align, uint64_t* out) {
    if (!out || align == 0 || (align & (align - 1ull)) != 0) return false;
    const uint64_t mask = align - 1ull;
    if (x > std::numeric_limits<uint64_t>::max() - mask) return false;
    *out = (x + mask) & ~mask;
    return true;
}

uint32_t omni_compute_header_crc32(const OmniHeader& h) {
    return crc32_ieee(&h, 56u); /* bytes [0x00 .. 0x38) */
}

std::array<uint8_t, 32> omni_compute_footer_merkle(const OmniFooter& f, const void* dir_bytes,
                                                   size_t dir_size) {
    Sha256 sha;
    sha.update(&f, 32u); /* footer[0..32) */
    if (dir_size > 0 && dir_bytes) sha.update(dir_bytes, dir_size);
    return sha.finish();
}

uint32_t omni_compute_header_flags(const std::vector<OmniSectionInfo>& sections) {
    uint32_t flags = 0;
    for (const auto& s : sections) {
        if (s.is_tombstone()) continue;
        if (s.section_type == OMNI_SEC_WEIGHTS)        flags |= OMNI_FLAG_HAS_WEIGHTS;
        else if (s.section_type == OMNI_SEC_TOKENIZER) flags |= OMNI_FLAG_HAS_TOKENIZER;
        else if (s.section_type == OMNI_SEC_DRAFTER)   flags |= OMNI_FLAG_HAS_DRAFTER;
        else if (s.section_type == OMNI_SEC_HATS)      flags |= OMNI_FLAG_HAS_HATS;
        else if (s.section_type == OMNI_SEC_NPACK)     flags |= OMNI_FLAG_HAS_NPACK;
        else if (s.section_type == OMNI_SEC_NSOCK)     flags |= OMNI_FLAG_HAS_NSOCK;
    }
    return flags;
}

void omni_pack_section_entry(const OmniSectionInfo& s, OmniSectionEntry* out) {
    *out = OmniSectionEntry{};
    out->section_type             = s.section_type;
    out->flags                    = s.flags;
    const size_t nlen = std::min<size_t>(s.name.size(), sizeof(out->name) - 1);
    if (nlen > 0) std::memcpy(out->name, s.name.data(), nlen);
    out->section_artifact_version = s.section_artifact_version;
    out->reserved                 = 0;
    out->offset                   = s.offset;
    out->size                     = s.size;
    out->padded_size              = s.padded_size;
    out->generation               = s.generation;
    std::memcpy(out->sha256, s.sha256, 32);
}

OmniFooter omni_build_canonical_footer(uint32_t artifact_version, uint64_t dir_off,
                                       const std::vector<OmniSectionInfo>& sections,
                                       std::vector<OmniSectionEntry>* raw_dir_out) {
    std::vector<OmniSectionEntry> raw_dir(sections.size());
    for (size_t i = 0; i < sections.size(); ++i)
        omni_pack_section_entry(sections[i], &raw_dir[i]);

    const uint64_t dir_size_u64 = (uint64_t)raw_dir.size() * sizeof(OmniSectionEntry);
    const uint32_t dir_size = (dir_size_u64 <= std::numeric_limits<uint32_t>::max())
                                  ? (uint32_t)dir_size_u64
                                  : 0u;
    OmniFooter ftr{};
    std::memcpy(ftr.footer_magic, OMNI_FOOTER_MAGIC_STR, 8);
    ftr.format_major     = OMNI_FORMAT_MAJOR_V1;
    ftr.format_minor     = OMNI_FORMAT_MINOR_V0;
    ftr.artifact_version = artifact_version;
    ftr.directory_offset = dir_off;
    ftr.directory_size   = dir_size;
    ftr.section_count    = (dir_size_u64 <= std::numeric_limits<uint32_t>::max())
                               ? (uint32_t)raw_dir.size()
                               : 0u;
    const auto merkle = omni_compute_footer_merkle(ftr, raw_dir.data(), dir_size);
    std::memcpy(ftr.directory_sha256, merkle.data(), 32);

    if (raw_dir_out) *raw_dir_out = std::move(raw_dir);
    return ftr;
}

OmniHeader omni_build_canonical_header(uint32_t artifact_version, uint32_t section_align,
                                       uint64_t created_epoch, uint64_t weights_off,
                                       uint64_t weights_size, uint64_t footer_off,
                                       const std::vector<OmniSectionInfo>& sections) {
    OmniHeader hdr{};
    std::memcpy(hdr.magic, OMNI_MAGIC_STR, 8);
    hdr.format_major         = OMNI_FORMAT_MAJOR_V1;
    hdr.format_minor         = OMNI_FORMAT_MINOR_V0;
    hdr.artifact_version     = artifact_version;
    hdr.flags                = omni_compute_header_flags(sections);
    hdr.section_align        = section_align;
    hdr.created_epoch        = created_epoch;
    hdr.weights_offset       = weights_off;
    hdr.weights_size         = weights_size;
    hdr.latest_footer_offset = footer_off;
    hdr.header_crc32         = omni_compute_header_crc32(hdr);
    hdr.reserved             = 0;
    return hdr;
}

std::vector<uint8_t> omni_build_header_page(const OmniHeader& hdr) {
    /* Cap section_align to OMNI_ALIGN_2M (2 MiB) so malformed headers can never OOM. */
    size_t page_sz = OMNI_SECTION_ALIGN;
    if (hdr.section_align >= OMNI_SECTION_ALIGN && hdr.section_align <= OMNI_ALIGN_2M &&
        (hdr.section_align & (hdr.section_align - 1u)) == 0) {
        page_sz = (size_t)hdr.section_align;
    }
    std::vector<uint8_t> page(page_sz, 0u);
    std::memcpy(page.data(), &hdr, sizeof(OmniHeader));
    return page;
}

int omni_simulate_canonical_layout(const std::vector<OmniSectionInfo>& prefix_sections,
                                   uint64_t tail_base,
                                   uint32_t section_align,
                                   uint32_t artifact_version,
                                   uint64_t created_epoch,
                                   const std::vector<OmniCanonicalTailSectionSpec>& tail_specs,
                                   OmniCanonicalLayout* out,
                                   std::string* err) {
    if (!out) return RAD_E_INVAL;
    if (section_align < OMNI_SECTION_ALIGN || section_align > OMNI_ALIGN_2M ||
        (section_align & (section_align - 1u)) != 0) {
        if (err) *err = "canonical layout: invalid section_align";
        return RAD_E_INVAL;
    }
    if (artifact_version < 1) {
        if (err) *err = "canonical layout: artifact_version must be >= 1";
        return RAD_E_INVAL;
    }
    if ((tail_base % section_align) != 0) {
        if (err) *err = "canonical layout: tail_base not aligned to section_align";
        return RAD_E_INVAL;
    }

    OmniCanonicalLayout res{};
    res.sections = prefix_sections;
    uint64_t cur = tail_base;

    uint64_t weights_off = 0;
    uint64_t weights_size = 0;
    for (const auto& s : prefix_sections) {
        if (!s.is_tombstone() && s.section_type == OMNI_SEC_WEIGHTS) {
            weights_off = s.offset;
            weights_size = s.size;
        }
    }

    for (const auto& sp : tail_specs) {
        uint64_t sec_off = 0;
        if (!omni_align_up_checked(cur, section_align, &sec_off)) {
            if (err) *err = "canonical layout: section offset overflow";
            return RAD_E_FORMAT;
        }
        uint64_t padded = 0;
        if (!omni_align_up_checked(sp.size, section_align, &padded)) {
            if (err) *err = "canonical layout: section padded_size overflow";
            return RAD_E_FORMAT;
        }
        if (sec_off > std::numeric_limits<uint64_t>::max() - padded) {
            if (err) *err = "canonical layout: section end overflow";
            return RAD_E_FORMAT;
        }

        OmniSectionInfo info{};
        info.section_type             = sp.section_type;
        info.flags                    = sp.flags;
        info.name                     = sp.name;
        info.section_artifact_version = sp.section_artifact_version;
        info.offset                   = sec_off;
        info.size                     = sp.size;
        info.padded_size              = padded;
        info.generation               = sp.generation;
        std::memcpy(info.sha256, sp.sha256, 32);

        if (!info.is_tombstone() && info.section_type == OMNI_SEC_WEIGHTS) {
            weights_off = info.offset;
            weights_size = info.size;
        }

        res.sections.push_back(std::move(info));
        cur = sec_off + padded;
    }

    uint64_t dir_off = 0;
    if (!omni_align_up_checked(cur, section_align, &dir_off)) {
        if (err) *err = "canonical layout: directory offset overflow";
        return RAD_E_FORMAT;
    }
    const uint64_t dir_size_u64 = (uint64_t)res.sections.size() * sizeof(OmniSectionEntry);
    if (dir_size_u64 > std::numeric_limits<uint32_t>::max() ||
        dir_off > std::numeric_limits<uint64_t>::max() - dir_size_u64 - sizeof(OmniFooter)) {
        if (err) *err = "canonical layout: directory/footer size overflow";
        return RAD_E_FORMAT;
    }

    res.dir_offset = dir_off;
    res.footer_off = dir_off + dir_size_u64;
    res.file_size  = res.footer_off + sizeof(OmniFooter);
    res.footer     = omni_build_canonical_footer(artifact_version, dir_off, res.sections, &res.raw_dir);
    res.header     = omni_build_canonical_header(artifact_version, section_align, created_epoch,
                                                 weights_off, weights_size, res.footer_off,
                                                 res.sections);
    *out = std::move(res);
    return RAD_OK;
}

int omni_pread_exact(int fd, void* dst, size_t n, uint64_t off, const std::string& path,
                     std::string* err) {
    uint8_t* p = static_cast<uint8_t*>(dst);
    size_t rem = n;
    uint64_t cur = off;
    while (rem > 0) {
        const ssize_t got = ::pread(fd, p, rem, (off_t)cur);
        if (got < 0) {
            if (errno == EINTR) continue;
            if (err) *err = path + ": pread failed (" + std::strerror(errno) + ")";
            return RAD_E_IO;
        }
        if (got == 0) {
            if (err) *err = path + ": unexpected EOF";
            return RAD_E_FORMAT;
        }
        p += got;
        cur += (uint64_t)got;
        rem -= (size_t)got;
    }
    return RAD_OK;
}

int omni_pwrite_exact(int fd, const void* src, size_t n, uint64_t off, const std::string& path,
                      std::string* err) {
    const uint8_t* p = static_cast<const uint8_t*>(src);
    size_t rem = n;
    uint64_t cur = off;
    while (rem > 0) {
        const ssize_t put = ::pwrite(fd, p, rem, (off_t)cur);
        if (put < 0) {
            if (errno == EINTR) continue;
            if (err) *err = path + ": pwrite failed (" + std::strerror(errno) + ")";
            return RAD_E_IO;
        }
        p += put;
        cur += (uint64_t)put;
        rem -= (size_t)put;
    }
    return RAD_OK;
}

int omni_write_zeros_at(int fd, uint64_t from, uint64_t to, const std::string& path,
                        std::string* err) {
    if (to <= from) return RAD_OK;
    static const uint8_t kZero[65536] = {0};
    uint64_t cur = from;
    while (cur < to) {
        const size_t n = (size_t)std::min<uint64_t>(to - cur, sizeof(kZero));
        RAD_TRY(omni_pwrite_exact(fd, kZero, n, cur, path, err));
        cur += n;
    }
    return RAD_OK;
}

int omni_fsync_fd(int fd, const std::string& path, std::string* err) {
    while (::fsync(fd) != 0) {
        if (errno == EINTR) continue;
        if (err) *err = path + ": fsync failed (" + std::strerror(errno) + ")";
        return RAD_E_IO;
    }
    return RAD_OK;
}

int omni_fdatasync_fd(int fd, const std::string& path, std::string* err) {
    while (::fdatasync(fd) != 0) {
        if (errno == EINTR) continue;
        if (err) *err = path + ": fdatasync failed (" + std::strerror(errno) + ")";
        return RAD_E_IO;
    }
    return RAD_OK;
}

int omni_fsync_parent_dir(const std::string& file_path, std::string* err) {
    std::filesystem::path p(file_path);
    std::filesystem::path dir = p.parent_path();
    if (dir.empty()) dir = ".";
    const int dfd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dfd < 0) {
        if (err) *err = dir.string() + ": open dir for fsync failed (" + std::strerror(errno) + ")";
        return RAD_E_IO;
    }
    int rc = RAD_OK;
    while (::fsync(dfd) != 0) {
        if (errno == EINTR) continue;
        /* Some virtual filesystems return EINVAL/EROFS on dir fsync; treat EIO/ENOSPC as fatal. */
        if (errno != EINVAL && errno != EROFS) {
            if (err) *err = dir.string() + ": dir fsync failed (" + std::strerror(errno) + ")";
            rc = RAD_E_IO;
        }
        break;
    }
    ::close(dfd);
    return rc;
}

namespace {

struct SuffixTok {
    bool        is_num = false;
    uint64_t    num    = 0;
    std::string text;
};

struct ParsedSemver {
    uint64_t               major = 0;
    uint64_t               minor = 0;
    uint64_t               patch = 0;
    int                    rank  = 1; /* 0 = prerelease, 1 = final, 2 = -omni.N post-release */
    std::vector<SuffixTok> tokens;
};

bool parse_u64_strict(const std::string& s, size_t pos, size_t len, uint64_t* out) {
    if (len == 0) return false;
    uint64_t v = 0;
    for (size_t i = 0; i < len; ++i) {
        const unsigned char c = (unsigned char)s[pos + i];
        if (!std::isdigit(c)) return false;
        const uint64_t d = (uint64_t)(c - '0');
        if (v > (std::numeric_limits<uint64_t>::max() - d) / 10ull) return false;
        v = v * 10ull + d;
    }
    *out = v;
    return true;
}

bool parse_semver_impl(const std::string& raw, ParsedSemver* out) {
    if (!out) return false;
    size_t start = 0;
    size_t end = raw.size();
    while (start < end && std::isspace((unsigned char)raw[start])) ++start;
    while (end > start && std::isspace((unsigned char)raw[end - 1])) --end;
    if (start >= end) return false;
    if (raw[start] == 'v' || raw[start] == 'V') ++start;
    if (start >= end) return false;

    std::string s = raw.substr(start, end - start);
    /* Validate printable allowed characters and strip +build metadata. */
    for (char ch : s) {
        const unsigned char u = (unsigned char)ch;
        const bool ok = std::isalnum(u) || ch == '.' || ch == '-' || ch == '_' || ch == '+';
        if (!ok) return false;
    }
    const size_t plus = s.find('+');
    if (plus != std::string::npos) {
        if (plus + 1 >= s.size()) return false;
        s.resize(plus);
    }

    std::string core = s;
    std::string suffix;
    const size_t dash = s.find('-');
    if (dash != std::string::npos) {
        core = s.substr(0, dash);
        suffix = s.substr(dash + 1);
        if (suffix.empty()) return false;
    }

    const size_t dot1 = core.find('.');
    if (dot1 == std::string::npos) return false;
    const size_t dot2 = core.find('.', dot1 + 1);
    if (dot2 == std::string::npos) return false;
    if (core.find('.', dot2 + 1) != std::string::npos) return false;

    ParsedSemver p{};
    if (!parse_u64_strict(core, 0, dot1, &p.major)) return false;
    if (!parse_u64_strict(core, dot1 + 1, dot2 - dot1 - 1, &p.minor)) return false;
    if (!parse_u64_strict(core, dot2 + 1, core.size() - dot2 - 1, &p.patch)) return false;

    if (suffix.empty()) {
        p.rank = 1;
        *out = std::move(p);
        return true;
    }

    std::string low = suffix;
    for (char& ch : low) ch = (char)std::tolower((unsigned char)ch);
    /* Radiance Omni overlay releases (-omni or -omni.N) sort strictly above bare MAJOR.MINOR.PATCH.
     * Unrelated words like `-omnibus` remain standard pre-release identifiers (rank 0). */
    const bool is_omni_post = (low == "omni") ||
                              (low.size() > 5 && low.rfind("omni.", 0) == 0 &&
                               std::all_of(low.begin() + 5, low.end(),
                                           [](unsigned char c) { return std::isdigit(c) != 0; }));
    p.rank = is_omni_post ? 2 : 0;

    /* Split suffix into numeric and alphabetic chunks (matching scripts/radiance-omni). */
    size_t i = 0;
    while (i < low.size()) {
        if (low[i] == '.' || low[i] == '-' || low[i] == '_') {
            ++i;
            continue;
        }
        if (std::isdigit((unsigned char)low[i])) {
            size_t j = i;
            while (j < low.size() && std::isdigit((unsigned char)low[j])) ++j;
            SuffixTok tok{};
            tok.is_num = true;
            if (!parse_u64_strict(low, i, j - i, &tok.num)) return false;
            p.tokens.push_back(std::move(tok));
            i = j;
        } else if (std::isalpha((unsigned char)low[i])) {
            size_t j = i;
            while (j < low.size() && std::isalpha((unsigned char)low[j])) ++j;
            SuffixTok tok{};
            tok.is_num = false;
            tok.text = low.substr(i, j - i);
            p.tokens.push_back(std::move(tok));
            i = j;
        } else {
            return false;
        }
    }
    if (p.tokens.empty()) return false;
    *out = std::move(p);
    return true;
}

}  /* namespace */

bool omni_is_valid_semver(const std::string& s) {
    ParsedSemver tmp{};
    return parse_semver_impl(s, &tmp);
}

int omni_compare_semver(const std::string& a, const std::string& b, bool* ok) {
    ParsedSemver pa{}, pb{};
    const bool valid = parse_semver_impl(a, &pa) && parse_semver_impl(b, &pb);
    if (ok) *ok = valid;
    if (!valid) return 0;

    if (pa.major != pb.major) return (pa.major < pb.major) ? -1 : 1;
    if (pa.minor != pb.minor) return (pa.minor < pb.minor) ? -1 : 1;
    if (pa.patch != pb.patch) return (pa.patch < pb.patch) ? -1 : 1;
    if (pa.rank != pb.rank)   return (pa.rank < pb.rank)   ? -1 : 1;

    const size_t n = std::min(pa.tokens.size(), pb.tokens.size());
    for (size_t i = 0; i < n; ++i) {
        const auto& ta = pa.tokens[i];
        const auto& tb = pb.tokens[i];
        if (ta.is_num != tb.is_num) return ta.is_num ? -1 : 1;
        if (ta.is_num) {
            if (ta.num != tb.num) return (ta.num < tb.num) ? -1 : 1;
        } else {
            if (ta.text != tb.text) return (ta.text < tb.text) ? -1 : 1;
        }
    }
    if (pa.tokens.size() != pb.tokens.size())
        return (pa.tokens.size() < pb.tokens.size()) ? -1 : 1;
    return 0;
}

}  /* namespace rad */
