/* omni_patch.cpp -- < 1 MB .omnipatch v1 delta updater (diff, inspect, patch, recover).
 *
 * OMNI-ONLY — DO NOT UPSTREAM (Omni-Only: true (do not upstream))
 */
#include "omni_patch.h"
#include "crypto_hash.h"
#include "hats.h"
#include "npack.h"
#include "omni.h"
#include "omni_canonical.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cctype>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <limits>
#include <map>
#include <random>
#include <set>
#include <sys/file.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>
#include <utility>

#ifdef __linux__
#include <linux/fs.h>
#endif

#ifndef RAD_OMNI_ENGINE_SEMVER
#define RAD_OMNI_ENGINE_SEMVER "3.4.0"
#endif

namespace rad {
namespace {

static_assert(std::endian::native == std::endian::little,
              "omni_patch requires little-endian wire layout");

constexpr size_t   kStreamChunkBytes     = 4u << 20;  /* 4 MiB streaming I/O */
constexpr uint64_t kCopyDiskMarginBytes  = 512ull << 20; /* 512 MiB Mode-B safety margin */

std::atomic<int> g_fault_point{0};

bool check_fault(OmniPatchFaultPoint expected, std::string* err) {
    const int cur = g_fault_point.load(std::memory_order_acquire);
    if (cur != 0 && cur == static_cast<int>(expected)) {
        g_fault_point.store(0, std::memory_order_release);
        if (err) *err = "injected crash fault at stage " + std::to_string(cur);
        return true;
    }
    return false;
}

bool is_all_zero(const uint8_t* p, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (p[i] != 0) return false;
    }
    return true;
}

bool is_hex64(const std::string& s) {
    if (s.size() != 64) return false;
    for (char c : s) {
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F')))
            return false;
    }
    return true;
}

std::string to_lower_ascii(std::string s) {
    for (char& c : s) c = (char)std::tolower((unsigned char)c);
    return s;
}

bool is_known_section_type(uint32_t t) {
    return t >= OMNI_SEC_WEIGHTS && t <= OMNI_SEC_NSOCK;
}

std::string random_hex16() {
    static std::atomic<uint64_t> counter{0};
    uint64_t a = 0, b = 0;
    try {
        std::random_device rd;
        a = ((uint64_t)rd() << 32) ^ (uint64_t)rd();
        b = ((uint64_t)rd() << 32) ^ (uint64_t)rd();
    } catch (...) {
        a = (uint64_t)::getpid() * 0x9e3779b97f4a7c15ull;
        b = (uint64_t)counter.fetch_add(1, std::memory_order_relaxed) + 0xbf58476d1ce4e5b9ull;
    }
    a ^= counter.fetch_add(1, std::memory_order_relaxed);
    char buf[33];
    std::snprintf(buf, sizeof(buf), "%016llx", (unsigned long long)(a ^ b));
    return std::string(buf);
}

/* Explicit little-endian helpers (zero UB even on unaligned buffers). */
inline uint16_t rd_le16(const uint8_t* p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}
inline uint32_t rd_le32(const uint8_t* p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
inline uint64_t rd_le64(const uint8_t* p) {
    return (uint64_t)rd_le32(p) | ((uint64_t)rd_le32(p + 4) << 32);
}
inline void wr_le16(uint8_t* p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xffu);
    p[1] = (uint8_t)((v >> 8) & 0xffu);
}
inline void wr_le32(uint8_t* p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xffu);
    p[1] = (uint8_t)((v >> 8) & 0xffu);
    p[2] = (uint8_t)((v >> 16) & 0xffu);
    p[3] = (uint8_t)((v >> 24) & 0xffu);
}
inline void wr_le64(uint8_t* p, uint64_t v) {
    wr_le32(p, (uint32_t)(v & 0xffffffffu));
    wr_le32(p + 4, (uint32_t)(v >> 32));
}

void encode_patch_header(const OmniPatchHeader& h, uint8_t out[256]) {
    std::memset(out, 0, 256);
    std::memcpy(out + 0x00, h.magic, 8);
    wr_le16(out + 0x08, h.format_major);
    wr_le16(out + 0x0A, h.format_minor);
    wr_le32(out + 0x0C, h.container_abi);
    wr_le32(out + 0x10, h.flags);
    wr_le32(out + 0x14, h.op_count);
    wr_le32(out + 0x18, h.source_artifact_version);
    wr_le32(out + 0x1C, h.target_artifact_version);
    wr_le64(out + 0x20, h.base_weights_offset);
    wr_le64(out + 0x28, h.base_weights_size);
    std::memcpy(out + 0x30, h.base_weights_sha256, 32);
    std::memcpy(out + 0x50, h.source_dir_sha256, 32);
    std::memcpy(out + 0x70, h.target_dir_sha256, 32);
    std::memcpy(out + 0x90, h.min_engine_semver, 32);
    std::memcpy(out + 0xB0, h.target_artifact_semver, 32);
    wr_le64(out + 0xD0, h.meta_offset);
    wr_le64(out + 0xD8, h.meta_size);
    wr_le64(out + 0xE0, h.ops_offset);
    wr_le64(out + 0xE8, h.payloads_offset);
    wr_le64(out + 0xF0, h.total_size);
    const uint32_t crc = crc32_ieee(out, 0xF8);
    wr_le32(out + 0xF8, crc);
    wr_le32(out + 0xFC, h.reserved);
}

void decode_patch_header(const uint8_t in[256], OmniPatchHeader* h) {
    *h = OmniPatchHeader{};
    std::memcpy(h->magic, in + 0x00, 8);
    h->format_major            = rd_le16(in + 0x08);
    h->format_minor            = rd_le16(in + 0x0A);
    h->container_abi           = rd_le32(in + 0x0C);
    h->flags                   = rd_le32(in + 0x10);
    h->op_count                = rd_le32(in + 0x14);
    h->source_artifact_version = rd_le32(in + 0x18);
    h->target_artifact_version = rd_le32(in + 0x1C);
    h->base_weights_offset     = rd_le64(in + 0x20);
    h->base_weights_size       = rd_le64(in + 0x28);
    std::memcpy(h->base_weights_sha256, in + 0x30, 32);
    std::memcpy(h->source_dir_sha256, in + 0x50, 32);
    std::memcpy(h->target_dir_sha256, in + 0x70, 32);
    std::memcpy(h->min_engine_semver, in + 0x90, 32);
    std::memcpy(h->target_artifact_semver, in + 0xB0, 32);
    h->meta_offset             = rd_le64(in + 0xD0);
    h->meta_size               = rd_le64(in + 0xD8);
    h->ops_offset              = rd_le64(in + 0xE0);
    h->payloads_offset         = rd_le64(in + 0xE8);
    h->total_size              = rd_le64(in + 0xF0);
    h->header_crc32            = rd_le32(in + 0xF8);
    h->reserved                = rd_le32(in + 0xFC);
}

void encode_patch_op(const OmniPatchOp& op, uint8_t out[128]) {
    std::memset(out, 0, 128);
    wr_le32(out + 0x00, op.op_kind);
    wr_le32(out + 0x04, op.section_type);
    wr_le32(out + 0x08, op.section_flags);
    wr_le32(out + 0x0C, op.section_artifact_version);
    std::memcpy(out + 0x10, op.name, 48);
    wr_le64(out + 0x40, op.payload_offset);
    wr_le64(out + 0x48, op.payload_size);
    std::memcpy(out + 0x50, op.payload_sha256, 32);
    wr_le64(out + 0x70, op.target_generation);
    wr_le64(out + 0x78, op.reserved);
}

void decode_patch_op(const uint8_t in[128], OmniPatchOp* op) {
    *op = OmniPatchOp{};
    op->op_kind                  = rd_le32(in + 0x00);
    op->section_type             = rd_le32(in + 0x04);
    op->section_flags            = rd_le32(in + 0x08);
    op->section_artifact_version = rd_le32(in + 0x0C);
    std::memcpy(op->name, in + 0x10, 48);
    op->payload_offset           = rd_le64(in + 0x40);
    op->payload_size             = rd_le64(in + 0x48);
    std::memcpy(op->payload_sha256, in + 0x50, 32);
    op->target_generation        = rd_le64(in + 0x70);
    op->reserved                 = rd_le64(in + 0x78);
}

void encode_patch_footer(const OmniPatchFooter& f, uint8_t out[64]) {
    std::memset(out, 0, 64);
    std::memcpy(out + 0x00, f.footer_magic, 8);
    wr_le16(out + 0x08, f.format_major);
    wr_le16(out + 0x0A, f.format_minor);
    wr_le32(out + 0x0C, f.target_artifact_version);
    std::memcpy(out + 0x10, f.patch_sha256, 32);
    wr_le64(out + 0x30, f.total_size);
    wr_le64(out + 0x38, f.reserved);
}

void decode_patch_footer(const uint8_t in[64], OmniPatchFooter* f) {
    *f = OmniPatchFooter{};
    std::memcpy(f->footer_magic, in + 0x00, 8);
    f->format_major            = rd_le16(in + 0x08);
    f->format_minor            = rd_le16(in + 0x0A);
    f->target_artifact_version = rd_le32(in + 0x0C);
    std::memcpy(f->patch_sha256, in + 0x10, 32);
    f->total_size              = rd_le64(in + 0x30);
    f->reserved                = rd_le64(in + 0x38);
}

struct LoadedPatch {
    OmniPatchHeader          header{};
    OmniPatchFooter          footer{};
    Json                     manifest;
    std::vector<OmniPatchOp> ops;
    std::vector<uint8_t>     raw_bytes;
    bool                     is_exact    = false;
    bool                     is_wildcard = false;
    std::string              min_engine_semver;
    std::string              target_artifact_semver;
    /* Exact-source manifest fields (populated when is_exact == true). */
    uint64_t                 source_file_size        = 0;
    uint64_t                 prefix_end_offset       = 0;
    uint64_t                 prefix_section_count    = 0;
    std::vector<uint32_t>    prefix_artifact_versions;
    uint64_t                 target_created_epoch    = 0;
    uint64_t                 target_file_size        = 0;
    std::string              target_whole_file_sha256;
    std::string              source_whole_file_sha256;
};

int load_and_validate_patch(const std::string& patch_path, LoadedPatch* out, std::string* err) {
    if (!out) return RAD_E_INVAL;
    auto fail = [&](int code, const std::string& why) {
        if (err) *err = patch_path + ": " + why;
        return code;
    };
    if (patch_path.empty()) return fail(RAD_E_INVAL, "empty .omnipatch path");

    const int fd = ::open(patch_path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    if (fd < 0) {
        if (errno == ELOOP) return fail(RAD_E_INVAL, "refusing symlink .omnipatch (O_NOFOLLOW)");
        return fail(RAD_E_IO, std::string("cannot open (") + std::strerror(errno) + ")");
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        ::close(fd);
        return fail(RAD_E_IO, "not a regular file");
    }
    const uint64_t file_size = (uint64_t)st.st_size;
    if (file_size < sizeof(OmniPatchHeader) + sizeof(OmniPatchFooter)) {
        ::close(fd);
        return fail(RAD_E_FORMAT, "file shorter than OmniPatchHeader + OmniPatchFooter (320 B)");
    }
    if (file_size > OMNIPATCH_MAX_TOTAL_BYTES) {
        ::close(fd);
        return fail(RAD_E_FORMAT, "patch exceeds 64 MiB hard cap (" + std::to_string(file_size) + " B)");
    }

    LoadedPatch lp{};
    lp.raw_bytes.resize((size_t)file_size);
    const int rrc = omni_pread_exact(fd, lp.raw_bytes.data(), lp.raw_bytes.size(), 0, patch_path, err);
    ::close(fd);
    if (rrc != RAD_OK) return rrc;

    /* 1. Decode & validate 256 B header + IEEE CRC32. */
    decode_patch_header(lp.raw_bytes.data(), &lp.header);
    const OmniPatchHeader& h = lp.header;
    if (std::memcmp(h.magic, OMNIPATCH_MAGIC_STR, 8) != 0)
        return fail(RAD_E_FORMAT, "invalid OMNIPTC1 magic");
    if (h.format_major != OMNIPATCH_FORMAT_MAJOR_V1 || h.format_minor != OMNIPATCH_FORMAT_MINOR_V0)
        return fail(RAD_E_UNSUPPORTED, "unsupported .omnipatch format version " +
                                       std::to_string(h.format_major) + "." +
                                       std::to_string(h.format_minor));
    if (h.reserved != 0)
        return fail(RAD_E_FORMAT, "non-zero header.reserved");
    const uint32_t expected_crc = crc32_ieee(lp.raw_bytes.data(), 0xF8);
    if (h.header_crc32 != expected_crc)
        return fail(RAD_E_FORMAT, "OmniPatchHeader CRC32 mismatch");

    if ((h.flags & ~OMNIPATCH_FLAG_KNOWN_MASK) != 0)
        return fail(RAD_E_FORMAT, "unknown header flags bits set");
    lp.is_exact    = (h.flags & OMNIPATCH_FLAG_EXACT_SOURCE_DIR) != 0;
    lp.is_wildcard = (h.flags & OMNIPATCH_FLAG_WILDCARD_SOURCE) != 0;
    if (lp.is_exact == lp.is_wildcard)
        return fail(RAD_E_FORMAT, "flags must set exactly one of EXACT_SOURCE_DIR or WILDCARD_SOURCE");

    if (h.op_count < 1 || h.op_count > OMNIPATCH_MAX_OPS)
        return fail(RAD_E_FORMAT, "op_count out of range [1, 256]: " + std::to_string(h.op_count));
    if (h.target_artifact_version < 1)
        return fail(RAD_E_FORMAT, "target_artifact_version must be >= 1");
    if (h.total_size != file_size)
        return fail(RAD_E_FORMAT, "header.total_size does not match file size");

    if (lp.is_exact) {
        if (h.source_artifact_version < 1)
            return fail(RAD_E_FORMAT, "EXACT_SOURCE_DIR patch requires source_artifact_version >= 1");
        if (is_all_zero(h.source_dir_sha256, 32) || is_all_zero(h.target_dir_sha256, 32))
            return fail(RAD_E_FORMAT, "EXACT_SOURCE_DIR patch requires non-zero source/target dir hashes");
    } else {
        if (!is_all_zero(h.source_dir_sha256, 32) || !is_all_zero(h.target_dir_sha256, 32))
            return fail(RAD_E_FORMAT, "WILDCARD_SOURCE patch requires all-zero source/target dir hashes");
    }

    const void* nul_min = std::memchr(h.min_engine_semver, '\0', sizeof(h.min_engine_semver));
    const void* nul_tgt = std::memchr(h.target_artifact_semver, '\0', sizeof(h.target_artifact_semver));
    if (!nul_min || !nul_tgt)
        return fail(RAD_E_FORMAT, "semver header field is not NUL-terminated");
    lp.min_engine_semver = std::string(h.min_engine_semver);
    lp.target_artifact_semver = std::string(h.target_artifact_semver);
    if (!omni_is_valid_semver(lp.min_engine_semver))
        return fail(RAD_E_FORMAT, "invalid min_engine_semver '" + lp.min_engine_semver + "'");
    if (!omni_is_valid_semver(lp.target_artifact_semver))
        return fail(RAD_E_FORMAT, "invalid target_artifact_semver '" + lp.target_artifact_semver + "'");

    /* 2. Decode & verify 64 B footer + whole-patch SHA-256 over [0 .. EOF-64). */
    const uint64_t footer_off = file_size - sizeof(OmniPatchFooter);
    decode_patch_footer(lp.raw_bytes.data() + footer_off, &lp.footer);
    const OmniPatchFooter& f = lp.footer;
    if (std::memcmp(f.footer_magic, OMNIPATCH_FOOTER_MAGIC_STR, 8) != 0)
        return fail(RAD_E_FORMAT, "invalid OMPTFTR1 footer magic");
    if (f.format_major != h.format_major || f.format_minor != h.format_minor ||
        f.target_artifact_version != h.target_artifact_version || f.total_size != h.total_size ||
        f.reserved != 0)
        return fail(RAD_E_FORMAT, "footer fields do not mirror header or reserved != 0");
    const auto actual_patch_sha = sha256_bytes(lp.raw_bytes.data(), (size_t)footer_off);
    if (std::memcmp(actual_patch_sha.data(), f.patch_sha256, 32) != 0)
        return fail(RAD_E_FORMAT, "footer patch_sha256 mismatch");

    /* 3. Verify canonical offsets with overflow-safe arithmetic. */
    if (h.meta_offset != sizeof(OmniPatchHeader))
        return fail(RAD_E_FORMAT, "meta_offset must equal 256");
    if (h.meta_size < 1 || h.meta_size > OMNIPATCH_MAX_META_BYTES)
        return fail(RAD_E_FORMAT, "meta_size out of range [1, 1 MiB]");
    if (h.meta_size > footer_off - h.meta_offset)
        return fail(RAD_E_FORMAT, "meta region exceeds footer offset");

    uint64_t expected_ops_off = 0;
    if (!omni_align_up_checked(h.meta_offset + h.meta_size, 8u, &expected_ops_off) ||
        h.ops_offset != expected_ops_off)
        return fail(RAD_E_FORMAT, "ops_offset does not match canonical align_up(meta_end, 8)");

    const uint64_t ops_bytes = (uint64_t)h.op_count * sizeof(OmniPatchOp);
    if (h.ops_offset > footer_off || ops_bytes > footer_off - h.ops_offset)
        return fail(RAD_E_FORMAT, "ops table exceeds footer offset");

    uint64_t expected_pay_off = 0;
    if (!omni_align_up_checked(h.ops_offset + ops_bytes, 64u, &expected_pay_off) ||
        h.payloads_offset != expected_pay_off || h.payloads_offset > footer_off)
        return fail(RAD_E_FORMAT, "payloads_offset does not match canonical align_up(ops_end, 64)");

    /* Zero-padding hygiene between regions. */
    if (!is_all_zero(lp.raw_bytes.data() + h.meta_offset + h.meta_size,
                     (size_t)(h.ops_offset - (h.meta_offset + h.meta_size))))
        return fail(RAD_E_FORMAT, "non-zero padding between meta and ops table");
    if (!is_all_zero(lp.raw_bytes.data() + h.ops_offset + ops_bytes,
                     (size_t)(h.payloads_offset - (h.ops_offset + ops_bytes))))
        return fail(RAD_E_FORMAT, "non-zero padding between ops table and payloads");

    /* 4. Parse PatchManifest JSON. */
    try {
        const std::string meta_txt(reinterpret_cast<const char*>(lp.raw_bytes.data() + h.meta_offset),
                                   (size_t)h.meta_size);
        lp.manifest = Json::parse(meta_txt);
    } catch (const std::exception& e) {
        return fail(RAD_E_FORMAT, std::string("invalid PatchManifest JSON: ") + e.what());
    }
    if (!lp.manifest.is_object())
        return fail(RAD_E_FORMAT, "PatchManifest root must be a JSON object");
    if (!lp.manifest.contains("patch_schema") || !lp.manifest["patch_schema"].is_number_integer() ||
        lp.manifest["patch_schema"].get<int64_t>() != 1)
        return fail(RAD_E_FORMAT, "PatchManifest patch_schema must equal 1");

    auto req_u64 = [&](const char* key, uint64_t* dst) -> bool {
        if (!lp.manifest.contains(key)) return false;
        const Json& v = lp.manifest[key];
        if (v.is_number_unsigned()) { *dst = v.get<uint64_t>(); return true; }
        if (v.is_number_integer() && v.get<int64_t>() >= 0) { *dst = (uint64_t)v.get<int64_t>(); return true; }
        return false;
    };
    if (lp.is_exact) {
        if (!req_u64("source_file_size", &lp.source_file_size) ||
            !req_u64("prefix_end_offset", &lp.prefix_end_offset) ||
            !req_u64("prefix_section_count", &lp.prefix_section_count) ||
            !req_u64("target_created_epoch", &lp.target_created_epoch) ||
            !req_u64("target_file_size", &lp.target_file_size)) {
            return fail(RAD_E_FORMAT, "EXACT PatchManifest missing required integer layout fields");
        }
        if (!lp.manifest.contains("target_whole_file_sha256") ||
            !lp.manifest["target_whole_file_sha256"].is_string() ||
            !is_hex64(lp.manifest["target_whole_file_sha256"].get<std::string>())) {
            return fail(RAD_E_FORMAT, "EXACT PatchManifest missing valid 64-hex target_whole_file_sha256");
        }
        lp.target_whole_file_sha256 = to_lower_ascii(lp.manifest["target_whole_file_sha256"].get<std::string>());
        if (lp.manifest.contains("prefix_artifact_versions")) {
            const Json& pav = lp.manifest["prefix_artifact_versions"];
            if (!pav.is_array() || pav.size() != lp.prefix_section_count)
                return fail(RAD_E_FORMAT, "PatchManifest prefix_artifact_versions length mismatch");
            for (const auto& item : pav) {
                uint64_t v = 0;
                if (item.is_number_unsigned()) v = item.get<uint64_t>();
                else if (item.is_number_integer() && item.get<int64_t>() >= 0) v = (uint64_t)item.get<int64_t>();
                else return fail(RAD_E_FORMAT, "PatchManifest prefix_artifact_versions invalid entry");
                if (v > std::numeric_limits<uint32_t>::max())
                    return fail(RAD_E_FORMAT, "PatchManifest prefix_artifact_versions entry exceeds UINT32_MAX");
                lp.prefix_artifact_versions.push_back((uint32_t)v);
            }
        }
    }
    if (lp.manifest.contains("source_whole_file_sha256")) {
        if (!lp.manifest["source_whole_file_sha256"].is_string() ||
            !is_hex64(lp.manifest["source_whole_file_sha256"].get<std::string>())) {
            return fail(RAD_E_FORMAT, "PatchManifest source_whole_file_sha256 must be a 64-hex string");
        }
        lp.source_whole_file_sha256 = to_lower_ascii(lp.manifest["source_whole_file_sha256"].get<std::string>());
    }

    /* 5. Decode & validate all OmniPatchOps, payload bounds/overlaps, hashes, and inner formats. */
    lp.ops.resize(h.op_count);
    std::set<std::pair<uint32_t, std::string>> seen_keys;
    std::vector<std::pair<uint64_t, uint64_t>> payload_ranges;
    bool saw_manifest_upsert = false;
    int  default_hats_ops = 0;

    for (uint32_t i = 0; i < h.op_count; ++i) {
        decode_patch_op(lp.raw_bytes.data() + h.ops_offset + (uint64_t)i * sizeof(OmniPatchOp),
                        &lp.ops[i]);
        const OmniPatchOp& op = lp.ops[i];
        if (op.reserved != 0)
            return fail(RAD_E_FORMAT, "op[" + std::to_string(i) + "] has non-zero reserved");
        if (op.op_kind < OMNIPATCH_OP_UPSERT_SECTION || op.op_kind > OMNIPATCH_OP_RELOCATE_SECTION)
            return fail(RAD_E_FORMAT, "op[" + std::to_string(i) + "] has invalid op_kind");
        if (lp.is_exact && (op.op_kind == OMNIPATCH_OP_REMOVE_SECTION || op.op_kind == OMNIPATCH_OP_SET_FLAGS))
            return fail(RAD_E_FORMAT, "EXACT patch only permits UPSERT_SECTION and RELOCATE_SECTION ops");
        if (op.section_type == OMNI_SEC_WEIGHTS)
            return fail(RAD_E_FORMAT, "op[" + std::to_string(i) + "] illegally targets OMNI_SEC_WEIGHTS");
        if (!is_known_section_type(op.section_type))
            return fail(RAD_E_FORMAT, "op[" + std::to_string(i) + "] has unknown section_type");
        if ((op.section_flags & ~OMNI_SEC_FLAG_KNOWN_MASK) != 0)
            return fail(RAD_E_FORMAT, "op[" + std::to_string(i) + "] has unknown section_flags bits");
        if ((op.section_flags & OMNI_SEC_FLAG_TOMBSTONE) != 0)
            return fail(RAD_E_FORMAT, "op[" + std::to_string(i) + "] illegally sets TOMBSTONE flag");

        const void* nul_name = std::memchr(op.name, '\0', sizeof(op.name));
        if (!nul_name || nul_name == op.name)
            return fail(RAD_E_FORMAT, "op[" + std::to_string(i) + "] has empty or unterminated name");
        const std::string op_name(op.name);
        if (!seen_keys.insert({op.section_type, op_name}).second)
            return fail(RAD_E_FORMAT, "duplicate op for section (" +
                                      std::string(omni_section_type_name(op.section_type)) + ", '" +
                                      op_name + "')");

        if (lp.is_exact && op.target_generation < 1)
            return fail(RAD_E_FORMAT, "op[" + std::to_string(i) + "] requires target_generation >= 1 in EXACT mode");

        if (op.section_type == OMNI_SEC_HATS && op.op_kind != OMNIPATCH_OP_REMOVE_SECTION &&
            (op.section_flags & OMNI_SEC_FLAG_DEFAULT) != 0) {
            ++default_hats_ops;
            if (default_hats_ops > 1)
                return fail(RAD_E_FORMAT, "multiple OMNI_SEC_FLAG_DEFAULT HATS sections in patch");
        }

        if (op.op_kind == OMNIPATCH_OP_UPSERT_SECTION) {
            if (op.payload_offset < h.payloads_offset || op.payload_offset > footer_off ||
                op.payload_size > footer_off - op.payload_offset) {
                return fail(RAD_E_FORMAT, "op[" + std::to_string(i) + "] payload range out of bounds");
            }
            payload_ranges.push_back({op.payload_offset, op.payload_offset + op.payload_size});
            const uint8_t* pdata = lp.raw_bytes.data() + op.payload_offset;
            const auto actual_sha = sha256_bytes(pdata, (size_t)op.payload_size);
            if (std::memcmp(actual_sha.data(), op.payload_sha256, 32) != 0)
                return fail(RAD_E_FORMAT, "op[" + std::to_string(i) + "] ('" + op_name + "') payload SHA-256 mismatch");

            /* Validate embedded HATS / NPACK / NSOCK / MANIFEST payloads fail-closed. */
            if (op.section_type == OMNI_SEC_HATS) {
                HatsFile hf;
                std::string herr;
                if (hf.open_memory(pdata, (size_t)op.payload_size, op_name,
                                   /*verify_sha256=*/true, /*check_finite=*/true, &herr) != RAD_OK) {
                    return fail(RAD_E_FORMAT, "op[" + std::to_string(i) + "] invalid .hats payload: " + herr);
                }
            } else if (op.section_type == OMNI_SEC_NPACK || op.section_type == OMNI_SEC_NSOCK) {
                NpackFile nf;
                std::string nerr;
                const NpackKind kind = (op.section_type == OMNI_SEC_NPACK) ? NpackKind::Npk1 : NpackKind::Nsk1;
                if (nf.open_memory(pdata, (size_t)op.payload_size, op_name, kind,
                                   /*verify_sha256=*/true, /*check_finite=*/true, &nerr) != RAD_OK) {
                    return fail(RAD_E_FORMAT, "op[" + std::to_string(i) + "] invalid npack/nsock payload: " + nerr);
                }
            } else if (op.section_type == OMNI_SEC_MANIFEST) {
                if (op_name != "manifest")
                    return fail(RAD_E_FORMAT, "OMNI_SEC_MANIFEST op must have canonical name 'manifest'");
                saw_manifest_upsert = true;
                try {
                    const std::string mtxt(reinterpret_cast<const char*>(pdata), (size_t)op.payload_size);
                    const Json mj = Json::parse(mtxt);
                    if (!mj.is_object())
                        return fail(RAD_E_FORMAT, "MANIFEST payload root must be JSON object");
                    if (!mj.contains("artifact_version") || !mj["artifact_version"].is_number_integer() ||
                        (uint64_t)mj["artifact_version"].get<int64_t>() != h.target_artifact_version) {
                        return fail(RAD_E_FORMAT, "MANIFEST artifact_version does not match header.target_artifact_version");
                    }
                    if (!mj.contains("artifact_semver") || !mj["artifact_semver"].is_string() ||
                        mj["artifact_semver"].get<std::string>() != lp.target_artifact_semver) {
                        return fail(RAD_E_FORMAT, "MANIFEST artifact_semver does not match header.target_artifact_semver");
                    }
                } catch (const std::exception& e) {
                    return fail(RAD_E_FORMAT, std::string("invalid MANIFEST JSON payload: ") + e.what());
                }
            }
        } else if (op.op_kind == OMNIPATCH_OP_RELOCATE_SECTION) {
            if (op.payload_offset != 0)
                return fail(RAD_E_FORMAT, "RELOCATE op must have payload_offset == 0");
            if (op.payload_size > 0 && is_all_zero(op.payload_sha256, 32))
                return fail(RAD_E_FORMAT, "RELOCATE op with non-zero size requires non-zero payload_sha256");
        } else {
            /* REMOVE_SECTION or SET_FLAGS (wildcard mode only). */
            if (op.payload_offset != 0 || op.payload_size != 0 || !is_all_zero(op.payload_sha256, 32))
                return fail(RAD_E_FORMAT, "REMOVE/SET_FLAGS op must have zero payload offset/size/sha256");
        }
    }

    if (!saw_manifest_upsert)
        return fail(RAD_E_FORMAT, "patch must include an OMNI_SEC_MANIFEST UPSERT_SECTION op");

    /* Verify non-overlapping payload ranges. */
    std::sort(payload_ranges.begin(), payload_ranges.end());
    for (size_t i = 1; i < payload_ranges.size(); ++i) {
        if (payload_ranges[i].first < payload_ranges[i - 1].second)
            return fail(RAD_E_FORMAT, "overlapping payload ranges in patch");
    }

    *out = std::move(lp);
    return RAD_OK;
}

bool read_matching_sidecar_sha256(const std::string& omni_path, const struct stat& st,
                                  const std::string& expected_source_sha) {
    if (expected_source_sha.empty()) return false;
    const std::string sc_path = omni_path + ".sha256.json";
    const int fd = ::open(sc_path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    if (fd < 0) return false;
    struct stat sc_st{};
    if (::fstat(fd, &sc_st) != 0 || !S_ISREG(sc_st.st_mode) || sc_st.st_size <= 0 || sc_st.st_size > 65536) {
        ::close(fd);
        return false;
    }
    std::string txt((size_t)sc_st.st_size, '\0');
    if (omni_pread_exact(fd, txt.data(), txt.size(), 0, sc_path, nullptr) != RAD_OK) {
        ::close(fd);
        return false;
    }
    ::close(fd);
    try {
        const Json j = Json::parse(txt);
        if (!j.is_object()) return false;
        const std::string base = std::filesystem::path(omni_path).filename().string();
        if (!j.contains("filename") || !j["filename"].is_string() || j["filename"].get<std::string>() != base)
            return false;
        if (!j.contains("size_bytes") || !j["size_bytes"].is_number_integer() ||
            j["size_bytes"].get<int64_t>() != (int64_t)st.st_size)
            return false;
        if (!j.contains("mtime_ns") || !j["mtime_ns"].is_number_integer()) return false;
        const __int128 st_mtime_ns = (__int128)st.st_mtim.tv_sec * 1000000000 + (__int128)st.st_mtim.tv_nsec;
        const __int128 sc_mtime_ns = (__int128)j["mtime_ns"].get<int64_t>();
        if (sc_mtime_ns != st_mtime_ns &&
            !(st.st_mtim.tv_nsec == 0 && (sc_mtime_ns / 1000000000) == (__int128)st.st_mtim.tv_sec))
            return false;
        if (!j.contains("sha256") || !j["sha256"].is_string()) return false;
        return to_lower_ascii(j["sha256"].get<std::string>()) == expected_source_sha;
    } catch (...) {
        return false;
    }
}

int write_file_atomic(const std::string& dst_path, const void* data, size_t len, mode_t mode,
                      std::string* err) {
    const std::string tmp_path = dst_path + ".tmp." + random_hex16();
    const int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, mode);
    if (fd < 0) {
        if (err) *err = tmp_path + ": cannot create temp file (" + std::strerror(errno) + ")";
        return RAD_E_IO;
    }
    int rc = omni_pwrite_exact(fd, data, len, 0, tmp_path, err);
    if (rc == RAD_OK) rc = omni_fsync_fd(fd, tmp_path, err);
    ::close(fd);
    if (rc != RAD_OK) {
        ::unlink(tmp_path.c_str());
        return rc;
    }
#ifdef _WIN32
    if (rad_win_rename(tmp_path.c_str(), dst_path.c_str()) != 0) {
#else
    if (::rename(tmp_path.c_str(), dst_path.c_str()) != 0) {
#endif
        if (err) *err = dst_path + ": rename failed (" + std::strerror(errno) + ")";
        ::unlink(tmp_path.c_str());
        return RAD_E_IO;
    }
    return omni_fsync_parent_dir(dst_path, err);
}

/* Stream-read [align .. tail_base) ONCE, updating both weights_sha and whole_file_sha. */
int stream_verify_prefix_once(int fd, const std::string& path,
                              uint64_t align, uint64_t tail_base,
                              uint64_t weights_off, uint64_t weights_size,
                              const uint8_t expected_weights_sha[32],
                              const std::vector<uint8_t>& new_header_page,
                              Sha256* whole_file_sha,
                              std::string* err) {
    /* Verify bytes [sizeof(OmniHeader) .. align) on disk are canonical zeros so that hashing
     * `new_header_page` equals the exact bytes present on disk after writing the 64 B header. */
    if (align > sizeof(OmniHeader)) {
        std::vector<uint8_t> pad(align - sizeof(OmniHeader));
        RAD_TRY(omni_pread_exact(fd, pad.data(), pad.size(), sizeof(OmniHeader), path, err));
        if (!is_all_zero(pad.data(), pad.size())) {
            if (err) *err = path + ": non-zero bytes in header preamble padding [64..align)";
            return RAD_E_FORMAT;
        }
    }
    whole_file_sha->update(new_header_page.data(), new_header_page.size());

    Sha256 w_sha;
    std::vector<uint8_t> buf(kStreamChunkBytes);
    uint64_t cur = align;
    const uint64_t w_end = weights_off + weights_size;
    while (cur < tail_base) {
        const size_t n = (size_t)std::min<uint64_t>(tail_base - cur, buf.size());
        RAD_TRY(omni_pread_exact(fd, buf.data(), n, cur, path, err));
        whole_file_sha->update(buf.data(), n);

        /* Feed overlap with [weights_off .. w_end) into weights_sha. */
        if (weights_size > 0) {
            const uint64_t ov_lo = std::max(cur, weights_off);
            const uint64_t ov_hi = std::min(cur + n, w_end);
            if (ov_hi > ov_lo) {
                w_sha.update(buf.data() + (ov_lo - cur), (size_t)(ov_hi - ov_lo));
            }
        }
        cur += n;
    }

    if (weights_size > 0) {
        const auto actual_w = w_sha.finish();
        if (std::memcmp(actual_w.data(), expected_weights_sha, 32) != 0) {
            if (err) {
                *err = path + ": WEIGHTS SHA-256 mismatch (expected " +
                       sha256_to_hex(expected_weights_sha) + ", got " +
                       sha256_to_hex(actual_w.data()) + "); refusing to patch";
            }
            return RAD_E_FORMAT;
        }
    }
    return RAD_OK;
}

int stream_tail_into_sha(int fd, const std::string& path, uint64_t from, uint64_t to,
                         Sha256* sha, std::string* err) {
    std::vector<uint8_t> buf(kStreamChunkBytes);
    uint64_t cur = from;
    while (cur < to) {
        const size_t n = (size_t)std::min<uint64_t>(to - cur, buf.size());
        RAD_TRY(omni_pread_exact(fd, buf.data(), n, cur, path, err));
        sha->update(buf.data(), n);
        cur += n;
    }
    return RAD_OK;
}

/* Restore original tail + header onto target_fd (used for automatic rollback and recover). */
int restore_from_rollback_image(int target_fd, const std::string& target_path,
                                uint64_t tail_base, uint64_t orig_file_size,
                                const uint8_t orig_header[64],
                                const std::vector<uint8_t>& orig_tail_bytes,
                                const uint8_t orig_dir_sha256[32],
                                std::string* err) {
    if (!orig_tail_bytes.empty()) {
        RAD_TRY(omni_pwrite_exact(target_fd, orig_tail_bytes.data(), orig_tail_bytes.size(),
                                  tail_base, target_path, err));
    }
    while (::ftruncate(target_fd, (off_t)orig_file_size) != 0) {
        if (errno == EINTR) continue;
        if (err) *err = target_path + ": rollback ftruncate failed (" + std::strerror(errno) + ")";
        return RAD_E_IO;
    }
    RAD_TRY(omni_fdatasync_fd(target_fd, target_path, err));
    RAD_TRY(omni_pwrite_exact(target_fd, orig_header, 64, 0, target_path, err));
    RAD_TRY(omni_fsync_fd(target_fd, target_path, err));

    OmniFile check;
    RAD_TRY(check.open_fd(target_fd, target_path, /*verify_all_sections=*/false, err,
                          /*take_shared_lock=*/false, /*check_rollback_journal=*/false));
    if (std::memcmp(check.footer().directory_sha256, orig_dir_sha256, 32) != 0 ||
        check.file_size() != orig_file_size) {
        if (err) *err = target_path + ": post-rollback verification failed";
        return RAD_E_FORMAT;
    }
    return RAD_OK;
}

/* Clone [0 .. copy_bytes) from src_fd to dst_fd using FICLONE, copy_file_range, or 4 MiB stream. */
int clone_prefix_file(int src_fd, const std::string& src_path,
                      int dst_fd, const std::string& dst_path,
                      uint64_t copy_bytes, bool* used_reflink, std::string* err) {
    if (used_reflink) *used_reflink = false;
#ifdef FICLONE
    if (::ioctl(dst_fd, FICLONE, src_fd) == 0) {
        if (used_reflink) *used_reflink = true;
        return RAD_OK;
    }
#endif
    /* Check disk free space before allocating full copy. */
    struct statvfs vfs{};
    if (::fstatvfs(dst_fd, &vfs) == 0) {
        const uint64_t avail = (uint64_t)vfs.f_bavail * (uint64_t)vfs.f_frsize;
        if (copy_bytes > std::numeric_limits<uint64_t>::max() - kCopyDiskMarginBytes ||
            avail < copy_bytes + kCopyDiskMarginBytes) {
            if (err) {
                *err = dst_path + ": insufficient disk space for out-of-place copy (need " +
                       std::to_string(copy_bytes + kCopyDiskMarginBytes) + " B, available " +
                       std::to_string(avail) + " B)";
            }
            return RAD_E_IO;
        }
    }

    uint64_t pos = 0;
#ifdef __linux__
    while (pos < copy_bytes) {
        off_t in_off = (off_t)pos;
        off_t out_off = (off_t)pos;
        const size_t chunk = (size_t)std::min<uint64_t>(copy_bytes - pos, 64ull << 20);
        const ssize_t copied = ::copy_file_range(src_fd, &in_off, dst_fd, &out_off, chunk, 0);
        if (copied < 0) {
            if (errno == EINTR) continue;
            if (errno == EXDEV || errno == ENOSYS || errno == EINVAL || errno == EOPNOTSUPP) {
                break; /* fall back to pread/pwrite loop */
            }
            if (err) *err = dst_path + ": copy_file_range failed (" + std::strerror(errno) + ")";
            return RAD_E_IO;
        }
        if (copied == 0) break;
        pos += (uint64_t)copied;
    }
#endif
    if (pos < copy_bytes) {
        std::vector<uint8_t> buf(kStreamChunkBytes);
        while (pos < copy_bytes) {
            const size_t n = (size_t)std::min<uint64_t>(copy_bytes - pos, buf.size());
            RAD_TRY(omni_pread_exact(src_fd, buf.data(), n, pos, src_path, err));
            RAD_TRY(omni_pwrite_exact(dst_fd, buf.data(), n, pos, dst_path, err));
            pos += n;
        }
    }
    return RAD_OK;
}

bool same_prefix_section(const OmniSectionInfo& a, const OmniSectionInfo& b) {
    return a.section_type == b.section_type &&
           a.flags == b.flags &&
           a.name == b.name &&
           a.offset == b.offset &&
           a.size == b.size &&
           a.padded_size == b.padded_size &&
           a.generation == b.generation &&
           std::memcmp(a.sha256, b.sha256, 32) == 0;
}

void write_rollback_header_le(const OmniRollbackHeader& rh, uint8_t out[304]) {
    std::memset(out, 0, 304);
    std::memcpy(out + 0x00, rh.magic, 8);
    wr_le32(out + 0x08, rh.version);
    wr_le32(out + 0x0C, rh.reserved0);
    wr_le64(out + 0x10, rh.target_dev);
    wr_le64(out + 0x18, rh.target_ino);
    wr_le64(out + 0x20, rh.orig_file_size);
    wr_le64(out + 0x28, rh.tail_base);
    wr_le64(out + 0x30, rh.orig_tail_size);
    wr_le64(out + 0x38, rh.target_file_size);
    std::memcpy(out + 0x40, rh.orig_header, 64);
    std::memcpy(out + 0x80, rh.orig_dir_sha256, 32);
    std::memcpy(out + 0xA0, rh.target_dir_sha256, 32);
    wr_le32(out + 0xC0, rh.target_artifact_version);
    wr_le32(out + 0xC4, rh.reserved1);
    wr_le64(out + 0xC8, rh.reserved2);
    std::memcpy(out + 0xD0, rh.target_header, 64);
    std::memcpy(out + 0x110, rh.target_whole_sha256, 32);
}

void read_rollback_header_le(const uint8_t in[304], OmniRollbackHeader* rh) {
    *rh = OmniRollbackHeader{};
    std::memcpy(rh->magic, in + 0x00, 8);
    rh->version                 = rd_le32(in + 0x08);
    rh->reserved0               = rd_le32(in + 0x0C);
    rh->target_dev              = rd_le64(in + 0x10);
    rh->target_ino              = rd_le64(in + 0x18);
    rh->orig_file_size          = rd_le64(in + 0x20);
    rh->tail_base               = rd_le64(in + 0x28);
    rh->orig_tail_size          = rd_le64(in + 0x30);
    rh->target_file_size        = rd_le64(in + 0x38);
    std::memcpy(rh->orig_header, in + 0x40, 64);
    std::memcpy(rh->orig_dir_sha256, in + 0x80, 32);
    std::memcpy(rh->target_dir_sha256, in + 0xA0, 32);
    rh->target_artifact_version = rd_le32(in + 0xC0);
    rh->reserved1               = rd_le32(in + 0xC4);
    rh->reserved2               = rd_le64(in + 0xC8);
    std::memcpy(rh->target_header, in + 0xD0, 64);
    std::memcpy(rh->target_whole_sha256, in + 0x110, 32);
}

}  /* namespace */

void omni_patch_set_fault_injection(OmniPatchFaultPoint fp) {
    g_fault_point.store(static_cast<int>(fp), std::memory_order_release);
}

const char* omni_patch_op_kind_name(uint32_t op_kind) {
    switch (op_kind) {
        case OMNIPATCH_OP_UPSERT_SECTION:   return "upsert";
        case OMNIPATCH_OP_REMOVE_SECTION:   return "remove";
        case OMNIPATCH_OP_SET_FLAGS:        return "set_flags";
        case OMNIPATCH_OP_RELOCATE_SECTION: return "relocate";
        default:                            return "unknown";
    }
}

/* ================================================================== omni_patch_diff */

int omni_patch_diff(const OmniPatchDiffOptions& opts, std::string* err) {
    auto fail = [&](int code, const std::string& why) {
        if (err) *err = "omni_patch_diff: " + why;
        return code;
    };
    if (opts.old_omni_path.empty() || opts.new_omni_path.empty() || opts.out_patch_path.empty())
        return fail(RAD_E_INVAL, "old_omni_path, new_omni_path, and out_patch_path are required");
    if (!omni_is_valid_semver(opts.min_engine_semver))
        return fail(RAD_E_INVAL, "invalid --min-engine semver '" + opts.min_engine_semver + "'");
    if (opts.min_engine_semver.size() >= sizeof(OmniPatchHeader::min_engine_semver))
        return fail(RAD_E_INVAL, "min_engine_semver exceeds 31 bytes");

    OmniFile old_f, new_f;
    RAD_TRY(old_f.open(opts.old_omni_path, /*verify_all_sections=*/false, err));
    RAD_TRY(new_f.open(opts.new_omni_path, /*verify_all_sections=*/false, err));

    /* Never allow out_patch_path to overwrite either input .omni container! */
    if (opts.out_patch_path == opts.old_omni_path || opts.out_patch_path == opts.new_omni_path) {
        return fail(RAD_E_INVAL, "out_patch_path cannot equal old_omni_path or new_omni_path");
    }
    {
        struct stat st_out{}, st_old{}, st_new{};
        if (::stat(opts.out_patch_path.c_str(), &st_out) == 0 &&
            ::fstat(old_f.fd(), &st_old) == 0 && ::fstat(new_f.fd(), &st_new) == 0) {
            if ((st_out.st_dev == st_old.st_dev && st_out.st_ino == st_old.st_ino) ||
                (st_out.st_dev == st_new.st_dev && st_out.st_ino == st_new.st_ino)) {
                return fail(RAD_E_INVAL, "out_patch_path aliases an input .omni container inode");
            }
        }
    }

    const OmniSectionInfo* old_w = old_f.weights_section();
    const OmniSectionInfo* new_w = new_f.weights_section();
    if (!old_w || !new_w)
        return fail(RAD_E_FORMAT, "both old and new .omni containers must contain a WEIGHTS section");
    if (old_f.header().section_align != new_f.header().section_align)
        return fail(RAD_E_FORMAT, "old and new .omni containers have mismatched section_align");
    if (old_w->offset != new_w->offset || old_w->size != new_w->size ||
        std::memcmp(old_w->sha256, new_w->sha256, 32) != 0)
        return fail(RAD_E_FORMAT, "WEIGHTS section differs between old and new .omni; cannot create delta patch");

    const std::string target_semver = new_f.artifact_semver().empty() ? "1.0.0" : new_f.artifact_semver();
    if (!omni_is_valid_semver(target_semver) ||
        target_semver.size() >= sizeof(OmniPatchHeader::target_artifact_semver))
        return fail(RAD_E_FORMAT, "new .omni MANIFEST has invalid artifact_semver '" + target_semver + "'");

    const uint32_t align = new_f.header().section_align;

    /* Find longest contiguous identical prefix starting at offset `align` (always stops before MANIFEST). */
    std::vector<OmniSectionInfo> prefix_sections;
    uint64_t tail_base = align;
    const size_t min_secs = std::min(old_f.sections().size(), new_f.sections().size());
    for (size_t i = 0; i < min_secs; ++i) {
        const auto& os = old_f.sections()[i];
        const auto& ns = new_f.sections()[i];
        if (ns.section_type == OMNI_SEC_MANIFEST) break;
        if (!same_prefix_section(os, ns)) break;
        if (ns.offset != tail_base) break;
        prefix_sections.push_back(ns);
        tail_base = ns.offset + ns.padded_size;
    }
    if (prefix_sections.empty() || prefix_sections[0].section_type != OMNI_SEC_WEIGHTS)
        return fail(RAD_E_FORMAT, "WEIGHTS must be the first contiguous section at section_align");

    /* Build lookup of old trailing sections available for zero-byte RELOCATE_SECTION. */
    std::map<std::pair<uint32_t, std::string>, const OmniSectionInfo*> old_tail_map;
    for (const auto& os : old_f.sections()) {
        if (!os.is_tombstone() && os.offset >= tail_base) {
            old_tail_map[{os.section_type, os.name}] = &os;
        }
    }

    /* Emit ops for every trailing section of new.omni in its EXACT directory order.
     * Pre-check cumulative UPSERT payload bytes against OMNIPATCH_MAX_TOTAL_BYTES before reading! */
    std::vector<OmniPatchOp> ops;
    std::vector<std::vector<uint8_t>> upsert_payloads;
    std::vector<OmniCanonicalTailSectionSpec> sim_tail_specs;
    std::set<std::pair<uint32_t, std::string>> new_tail_keys;
    uint64_t cumulative_upsert_bytes = 0;

    for (size_t i = prefix_sections.size(); i < new_f.sections().size(); ++i) {
        const auto& ns = new_f.sections()[i];
        if (ns.is_tombstone()) continue;
        if (ns.section_type == OMNI_SEC_WEIGHTS)
            return fail(RAD_E_FORMAT, "unexpected WEIGHTS section after prefix");

        new_tail_keys.insert({ns.section_type, ns.name});

        OmniPatchOp op{};
        op.section_type             = ns.section_type;
        op.section_flags            = ns.flags;
        op.section_artifact_version = ns.section_artifact_version;
        const size_t nlen = std::min<size_t>(ns.name.size(), sizeof(op.name) - 1);
        std::memcpy(op.name, ns.name.data(), nlen);
        op.payload_size             = ns.size;
        std::memcpy(op.payload_sha256, ns.sha256, 32);
        op.target_generation        = opts.wildcard_source ? 0ull : ns.generation;
        op.reserved                 = 0;

        bool can_relocate = false;
        if (!opts.wildcard_source && ns.section_type != OMNI_SEC_MANIFEST) {
            auto it = old_tail_map.find({ns.section_type, ns.name});
            if (it != old_tail_map.end() &&
                it->second->size == ns.size &&
                std::memcmp(it->second->sha256, ns.sha256, 32) == 0) {
                can_relocate = true;
            }
        }

        if (can_relocate) {
            op.op_kind = OMNIPATCH_OP_RELOCATE_SECTION;
            op.payload_offset = 0;
            upsert_payloads.emplace_back();
        } else {
            if (ns.size > OMNIPATCH_MAX_TOTAL_BYTES ||
                cumulative_upsert_bytes > OMNIPATCH_MAX_TOTAL_BYTES - ns.size) {
                return fail(RAD_E_FORMAT, "cumulative UPSERT payload size exceeds 64 MiB hard cap");
            }
            cumulative_upsert_bytes += ns.size;
            op.op_kind = OMNIPATCH_OP_UPSERT_SECTION;
            std::vector<uint8_t> sec_bytes;
            RAD_TRY(new_f.read_section_bytes(ns, &sec_bytes, /*verify_sha256=*/true, err));
            upsert_payloads.push_back(std::move(sec_bytes));
        }

        OmniCanonicalTailSectionSpec sp{};
        sp.section_type             = ns.section_type;
        sp.flags                    = ns.flags;
        sp.name                     = ns.name;
        sp.section_artifact_version = ns.section_artifact_version;
        sp.size                     = ns.size;
        sp.generation               = ns.generation;
        std::memcpy(sp.sha256, ns.sha256, 32);
        sim_tail_specs.push_back(std::move(sp));
        ops.push_back(op);
    }

    /* In wildcard mode, emit REMOVE_SECTION for old trailing sections removed in new.omni. */
    if (opts.wildcard_source) {
        for (const auto& kv : old_tail_map) {
            if (kv.first.first == OMNI_SEC_MANIFEST) continue;
            if (new_tail_keys.count(kv.first)) continue;
            OmniPatchOp rop{};
            rop.op_kind      = OMNIPATCH_OP_REMOVE_SECTION;
            rop.section_type = kv.first.first;
            const size_t nlen = std::min<size_t>(kv.first.second.size(), sizeof(rop.name) - 1);
            std::memcpy(rop.name, kv.first.second.data(), nlen);
            ops.push_back(rop);
            upsert_payloads.emplace_back();
        }
    }

    if (ops.empty() || ops.size() > OMNIPATCH_MAX_OPS)
        return fail(RAD_E_FORMAT, "trailing op count out of bounds [1, 256]: " + std::to_string(ops.size()));

    /* Mandatory in-memory Merkle self-assertion: prove canonical reconstruction matches new.omni bit-for-bit! */
    if (!opts.wildcard_source) {
        OmniCanonicalLayout sim{};
        RAD_TRY(omni_simulate_canonical_layout(prefix_sections, tail_base, align,
                                               new_f.artifact_version(),
                                               new_f.header().created_epoch,
                                               sim_tail_specs, &sim, err));
        if (sim.file_size != new_f.file_size()) {
            return fail(RAD_E_FORMAT, "canonical layout self-assertion failed: simulated file_size (" +
                                      std::to_string(sim.file_size) + ") != new.omni (" +
                                      std::to_string(new_f.file_size()) +
                                      "); ensure new.omni was written canonically without dead holes");
        }
        if (std::memcmp(sim.footer.directory_sha256, new_f.footer().directory_sha256, 32) != 0) {
            return fail(RAD_E_FORMAT, "canonical layout self-assertion failed: simulated directory_sha256 != new.omni");
        }
        if (std::memcmp(&sim.header, &new_f.header(), sizeof(OmniHeader)) != 0) {
            return fail(RAD_E_FORMAT, "canonical layout self-assertion failed: simulated OmniHeader != new.omni");
        }
    }

    /* Hash whole new.omni & old.omni directly through their already-open locked file descriptors. */
    std::string new_whole_sha, old_whole_sha;
    RAD_TRY(new_f.hash_whole_file(&new_whole_sha, err));
    RAD_TRY(old_f.hash_whole_file(&old_whole_sha, err));

    Json pav = Json::array();
    for (const auto& ps : prefix_sections) pav.push_back((uint64_t)ps.section_artifact_version);

    Json meta = Json::object();
    meta["patch_schema"]             = 1;
    meta["source_file_size"]         = old_f.file_size();
    meta["prefix_end_offset"]        = tail_base;
    meta["prefix_section_count"]     = (uint64_t)prefix_sections.size();
    meta["prefix_artifact_versions"] = std::move(pav);
    meta["target_created_epoch"]     = new_f.header().created_epoch;
    meta["target_file_size"]         = new_f.file_size();
    if (!opts.wildcard_source) {
        meta["source_whole_file_sha256"] = old_whole_sha;
        meta["target_whole_file_sha256"] = new_whole_sha;
    }
    const std::string meta_str = meta.dump(2);
    if (meta_str.empty() || meta_str.size() > OMNIPATCH_MAX_META_BYTES)
        return fail(RAD_E_FORMAT, "PatchManifest JSON exceeds 1 MiB cap");

    const uint64_t meta_off = sizeof(OmniPatchHeader);
    uint64_t ops_off = 0, payloads_off = 0;
    if (!omni_align_up_checked(meta_off + meta_str.size(), 8u, &ops_off) ||
        !omni_align_up_checked(ops_off + (uint64_t)ops.size() * sizeof(OmniPatchOp), 64u, &payloads_off))
        return fail(RAD_E_FORMAT, "patch offset overflow");

    uint64_t cur_pay = payloads_off;
    for (size_t i = 0; i < ops.size(); ++i) {
        if (ops[i].op_kind == OMNIPATCH_OP_UPSERT_SECTION) {
            if (upsert_payloads[i].size() > OMNIPATCH_MAX_TOTAL_BYTES ||
                cur_pay > OMNIPATCH_MAX_TOTAL_BYTES - upsert_payloads[i].size()) {
                return fail(RAD_E_FORMAT, "generated .omnipatch exceeds 64 MiB hard cap");
            }
            ops[i].payload_offset = cur_pay;
            cur_pay += upsert_payloads[i].size();
        }
    }
    const uint64_t footer_off = cur_pay;
    if (footer_off > OMNIPATCH_MAX_TOTAL_BYTES - sizeof(OmniPatchFooter))
        return fail(RAD_E_FORMAT, "generated .omnipatch exceeds 64 MiB hard cap");
    const uint64_t total_size = footer_off + sizeof(OmniPatchFooter);

    OmniPatchHeader hdr{};
    std::memcpy(hdr.magic, OMNIPATCH_MAGIC_STR, 8);
    hdr.format_major            = OMNIPATCH_FORMAT_MAJOR_V1;
    hdr.format_minor            = OMNIPATCH_FORMAT_MINOR_V0;
    hdr.container_abi           = OMNI_FORMAT_MAJOR_V1;
    hdr.flags                   = opts.wildcard_source ? OMNIPATCH_FLAG_WILDCARD_SOURCE
                                                       : OMNIPATCH_FLAG_EXACT_SOURCE_DIR;
    hdr.op_count                = (uint32_t)ops.size();
    hdr.source_artifact_version = opts.wildcard_source ? 0u : old_f.artifact_version();
    hdr.target_artifact_version = new_f.artifact_version();
    hdr.base_weights_offset     = new_w->offset;
    hdr.base_weights_size       = new_w->size;
    std::memcpy(hdr.base_weights_sha256, new_w->sha256, 32);
    if (!opts.wildcard_source) {
        std::memcpy(hdr.source_dir_sha256, old_f.footer().directory_sha256, 32);
        std::memcpy(hdr.target_dir_sha256, new_f.footer().directory_sha256, 32);
    }
    std::memcpy(hdr.min_engine_semver, opts.min_engine_semver.data(), opts.min_engine_semver.size());
    std::memcpy(hdr.target_artifact_semver, target_semver.data(), target_semver.size());
    hdr.meta_offset             = meta_off;
    hdr.meta_size               = meta_str.size();
    hdr.ops_offset              = ops_off;
    hdr.payloads_offset         = payloads_off;
    hdr.total_size              = total_size;
    hdr.reserved                = 0;

    std::vector<uint8_t> out_buf((size_t)total_size, 0u);
    encode_patch_header(hdr, out_buf.data());
    std::memcpy(out_buf.data() + meta_off, meta_str.data(), meta_str.size());
    for (size_t i = 0; i < ops.size(); ++i) {
        encode_patch_op(ops[i], out_buf.data() + ops_off + (uint64_t)i * sizeof(OmniPatchOp));
        if (ops[i].op_kind == OMNIPATCH_OP_UPSERT_SECTION && !upsert_payloads[i].empty()) {
            std::memcpy(out_buf.data() + ops[i].payload_offset,
                        upsert_payloads[i].data(), upsert_payloads[i].size());
        }
    }

    OmniPatchFooter ftr{};
    std::memcpy(ftr.footer_magic, OMNIPATCH_FOOTER_MAGIC_STR, 8);
    ftr.format_major            = hdr.format_major;
    ftr.format_minor            = hdr.format_minor;
    ftr.target_artifact_version = hdr.target_artifact_version;
    ftr.total_size              = hdr.total_size;
    ftr.reserved                = 0;
    const auto patch_digest = sha256_bytes(out_buf.data(), (size_t)footer_off);
    std::memcpy(ftr.patch_sha256, patch_digest.data(), 32);
    encode_patch_footer(ftr, out_buf.data() + footer_off);

    RAD_TRY(write_file_atomic(opts.out_patch_path, out_buf.data(), out_buf.size(), 0644, err));

    /* Self-verify the emitted .omnipatch before returning success. */
    LoadedPatch verify_lp;
    RAD_TRY(load_and_validate_patch(opts.out_patch_path, &verify_lp, err));
    return RAD_OK;
}

/* ================================================================== omni_patch_inspect */

int omni_patch_inspect(const std::string& patch_path, OmniPatchInspectResult* out, std::string* err) {
    if (!out) return RAD_E_INVAL;
    LoadedPatch lp;
    RAD_TRY(load_and_validate_patch(patch_path, &lp, err));

    OmniPatchInspectResult res{};
    res.header    = lp.header;
    res.footer    = lp.footer;
    res.manifest  = lp.manifest;
    res.ops       = lp.ops;
    res.file_size = lp.raw_bytes.size();

    Json j = Json::object();
    j["format_version"]          = std::to_string(lp.header.format_major) + "." + std::to_string(lp.header.format_minor);
    j["mode"]                    = lp.is_exact ? "exact_source_dir" : "wildcard_source";
    j["container_abi"]           = (int64_t)lp.header.container_abi;
    j["source_artifact_version"] = (int64_t)lp.header.source_artifact_version;
    j["target_artifact_version"] = (int64_t)lp.header.target_artifact_version;
    j["min_engine_semver"]       = lp.min_engine_semver;
    j["target_artifact_semver"]  = lp.target_artifact_semver;
    j["base_weights_offset"]     = (int64_t)lp.header.base_weights_offset;
    j["base_weights_size"]       = (int64_t)lp.header.base_weights_size;
    j["base_weights_sha256"]     = sha256_to_hex(lp.header.base_weights_sha256);
    j["source_dir_sha256"]       = sha256_to_hex(lp.header.source_dir_sha256);
    j["target_dir_sha256"]       = sha256_to_hex(lp.header.target_dir_sha256);
    j["patch_sha256"]            = sha256_to_hex(lp.footer.patch_sha256);
    j["total_size"]              = (int64_t)lp.header.total_size;
    j["manifest"]                = lp.manifest;

    Json jops = Json::array();
    for (const auto& op : lp.ops) {
        Json jo = Json::object();
        jo["op"]                       = omni_patch_op_kind_name(op.op_kind);
        jo["section_type"]             = omni_section_type_name(op.section_type);
        jo["name"]                     = std::string(op.name);
        jo["section_flags"]            = (int64_t)op.section_flags;
        jo["section_artifact_version"] = (int64_t)op.section_artifact_version;
        jo["payload_size"]             = (int64_t)op.payload_size;
        jo["payload_sha256"]           = sha256_to_hex(op.payload_sha256);
        jo["target_generation"]        = (int64_t)op.target_generation;
        jops.push_back(std::move(jo));
    }
    j["ops"] = std::move(jops);
    res.json_view = std::move(j);

    *out = std::move(res);
    return RAD_OK;
}

/* ================================================================== omni_patch_apply */

int omni_patch_apply(const OmniPatchApplyOptions& opts, OmniPatchApplyResult* out, std::string* err) {
    auto fail = [&](int code, const std::string& why) {
        if (err) *err = "omni_patch_apply: " + why;
        return code;
    };
    if (opts.target_omni_path.empty() || opts.patch_path.empty())
        return fail(RAD_E_INVAL, "target_omni_path and patch_path are required");

    /* 1. Validate .omnipatch completely before touching target. */
    LoadedPatch lp;
    RAD_TRY(load_and_validate_patch(opts.patch_path, &lp, err));

    /* 2. Enforce engine SemVer & container ABI gate. */
    const std::string local_engine = opts.engine_semver_override.empty()
                                         ? std::string(RAD_OMNI_ENGINE_SEMVER)
                                         : opts.engine_semver_override;
    if (lp.header.container_abi != OMNI_FORMAT_MAJOR_V1) {
        return fail(RAD_E_UNSUPPORTED, "patch requires container_abi " +
                                       std::to_string(lp.header.container_abi) +
                                       ", but this engine supports ABI " +
                                       std::to_string(OMNI_FORMAT_MAJOR_V1));
    }
    bool sem_ok = false;
    const int sem_cmp = omni_compare_semver(local_engine, lp.min_engine_semver, &sem_ok);
    if (!sem_ok || sem_cmp < 0) {
        return fail(RAD_E_UNSUPPORTED, "patch requires engine >= v" + lp.min_engine_semver +
                                       " (installed engine: v" + local_engine + ")");
    }

    const bool mode_b = !opts.out_omni_path.empty() && opts.out_omni_path != opts.target_omni_path;

    /* 3. Lock-first open of target .omni (O_NOFOLLOW + S_ISREG + flock). */
    const int open_flags = (mode_b || opts.dry_run)
                               ? (O_RDONLY | O_CLOEXEC | O_NOFOLLOW)
                               : (O_RDWR | O_CLOEXEC | O_NOFOLLOW);
    const int target_fd = ::open(opts.target_omni_path.c_str(), open_flags);
    if (target_fd < 0) {
        if (errno == ELOOP)
            return fail(RAD_E_INVAL, opts.target_omni_path + ": refusing symlink target (O_NOFOLLOW)");
        return fail(RAD_E_IO, opts.target_omni_path + ": cannot open (" + std::strerror(errno) + ")");
    }
    struct FdGuard {
        int fd = -1;
        bool locked = false;
        ~FdGuard() {
            if (fd >= 0) {
                if (locked) (void)::flock(fd, LOCK_UN);
                ::close(fd);
            }
        }
    } tguard{target_fd, false};

    struct stat tst{};
    if (::fstat(target_fd, &tst) != 0 || !S_ISREG(tst.st_mode))
        return fail(RAD_E_IO, opts.target_omni_path + ": not a regular file");

    const int lock_op = (mode_b || opts.dry_run) ? (LOCK_SH | LOCK_NB) : (LOCK_EX | LOCK_NB);
    for (;;) {
        if (::flock(target_fd, lock_op) == 0) {
            tguard.locked = true;
            break;
        }
        if (errno == EINTR) continue;
        if (errno == EWOULDBLOCK || errno == EAGAIN)
            return fail(RAD_E_IO, opts.target_omni_path + ": file is currently locked by another process (stop running server or use -o <out.omni>)");
        if ((mode_b || opts.dry_run) && (errno == EOPNOTSUPP || errno == ENOSYS))
            break;
        return fail(RAD_E_IO, opts.target_omni_path + ": flock failed (" + std::strerror(errno) + ")");
    }

    /* Check for active rollback journal before proceeding (fail closed). */
    const std::string rb_path = OmniFile::rollback_journal_path(opts.target_omni_path);
    struct stat rb_st{};
    if (::lstat(rb_path.c_str(), &rb_st) == 0 || errno != ENOENT) {
        return fail(RAD_E_STATE, opts.target_omni_path + ": active rollback journal '" + rb_path +
                                 "' detected; run 'omni-cvec recover " + opts.target_omni_path + "' first");
    }

    /* 4. Open container via lock-aware open_fd (zero lock collision!). */
    OmniFile orig;
    RAD_TRY(orig.open_fd(target_fd, opts.target_omni_path, /*verify_all_sections=*/false, err,
                         /*take_shared_lock=*/false, /*check_rollback_journal=*/true));

    /* 5. Cheap WEIGHTS metadata check BEFORE idempotency or reading multi-GB WEIGHTS. */
    const OmniSectionInfo* orig_w = orig.weights_section();
    if (!orig_w)
        return fail(RAD_E_FORMAT, "target .omni has no WEIGHTS section");
    if (orig.header().weights_offset != lp.header.base_weights_offset ||
        orig.header().weights_size != lp.header.base_weights_size ||
        std::memcmp(orig_w->sha256, lp.header.base_weights_sha256, 32) != 0) {
        return fail(RAD_E_FORMAT, "target .omni WEIGHTS metadata does not match patch base_weights");
    }

    /* 6. Authenticated idempotency check (Mode A in-place; verifies actual payload bytes fail-closed!). */
    bool already_patched = false;
    if (!mode_b) {
        if (lp.is_exact) {
            if (std::memcmp(orig.footer().directory_sha256, lp.header.target_dir_sha256, 32) == 0 &&
                orig.file_size() == lp.target_file_size &&
                orig.header().created_epoch == lp.target_created_epoch &&
                orig.header().artifact_version == lp.header.target_artifact_version) {
                already_patched = true;
            }
        } else {
            if (orig.artifact_version() == lp.header.target_artifact_version) {
                bool all_match = true;
                for (const auto& op : lp.ops) {
                    const OmniSectionInfo* s = orig.find_section(op.section_type, std::string(op.name));
                    if (op.op_kind == OMNIPATCH_OP_REMOVE_SECTION) {
                        if (s != nullptr) { all_match = false; break; }
                    } else if (op.op_kind == OMNIPATCH_OP_SET_FLAGS) {
                        if (!s || s->flags != op.section_flags) { all_match = false; break; }
                    } else {
                        if (!s || s->flags != op.section_flags || s->size != op.payload_size ||
                            std::memcmp(s->sha256, op.payload_sha256, 32) != 0) {
                            all_match = false;
                            break;
                        }
                    }
                }
                already_patched = all_match;
            }
        }
    }
    if (already_patched) {
        /* Authenticate payload bytes before claiming already_patched so corrupted files never pass! */
        std::string verified_whole_sha;
        if (lp.is_exact) {
            RAD_TRY(orig.hash_whole_file(&verified_whole_sha, err));
            if (verified_whole_sha != lp.target_whole_file_sha256) {
                return fail(RAD_E_FORMAT,
                            "target .omni metadata matches patched v" +
                            std::to_string(orig.artifact_version()) +
                            " but whole-file SHA-256 verification FAILED (expected " +
                            lp.target_whole_file_sha256 + ", got " + verified_whole_sha + ")");
            }
        } else {
            OmniFile full_chk;
            RAD_TRY(full_chk.open_fd(target_fd, opts.target_omni_path, /*verify_all_sections=*/true,
                                     err, /*take_shared_lock=*/false, /*check_rollback_journal=*/false));
            RAD_TRY(full_chk.hash_whole_file(&verified_whole_sha, err));
        }
        if (out) {
            out->already_patched         = true;
            out->dry_run                 = opts.dry_run;
            out->old_artifact_version    = orig.artifact_version();
            out->new_artifact_version    = orig.artifact_version();
            out->final_path              = opts.target_omni_path;
            out->final_directory_sha256  = orig.directory_sha256_hex();
            out->final_whole_file_sha256 = verified_whole_sha;
            out->final_file_size         = orig.file_size();
            out->patch_bytes             = lp.raw_bytes.size();
        }
        return RAD_OK;
    }

    if (lp.header.source_artifact_version != 0 &&
        orig.artifact_version() != lp.header.source_artifact_version) {
        return fail(RAD_E_FORMAT, "target artifact_version v" + std::to_string(orig.artifact_version()) +
                                  " does not match required source v" +
                                  std::to_string(lp.header.source_artifact_version));
    }
    if (!opts.allow_downgrade && lp.header.target_artifact_version <= orig.artifact_version()) {
        return fail(RAD_E_INVAL, "patch target v" + std::to_string(lp.header.target_artifact_version) +
                                 " is not newer than target v" + std::to_string(orig.artifact_version()) +
                                 " (pass --allow-downgrade to override)");
    }

    const uint32_t align = orig.header().section_align;
    uint64_t tail_base = 0;
    std::vector<OmniSectionInfo> prefix_sections;

    if (lp.is_exact) {
        if (std::memcmp(orig.footer().directory_sha256, lp.header.source_dir_sha256, 32) != 0 ||
            orig.file_size() != lp.source_file_size) {
            return fail(RAD_E_FORMAT, "target .omni directory_sha256 or file_size does not match EXACT patch source");
        }
        if (lp.prefix_section_count == 0 || lp.prefix_section_count > orig.sections().size())
            return fail(RAD_E_FORMAT, "patch prefix_section_count out of range for target .omni");
        for (size_t i = 0; i < (size_t)lp.prefix_section_count; ++i) {
            OmniSectionInfo ps = orig.sections()[i];
            if (i < lp.prefix_artifact_versions.size()) {
                ps.section_artifact_version = lp.prefix_artifact_versions[i];
            }
            prefix_sections.push_back(std::move(ps));
        }
        tail_base = lp.prefix_end_offset;
        const auto& last_pre = prefix_sections.back();
        if (last_pre.offset + last_pre.padded_size != tail_base || (tail_base % align) != 0 ||
            tail_base > orig.file_size()) {
            return fail(RAD_E_FORMAT, "patch prefix_end_offset does not align with target prefix sections");
        }
    } else {
        /* Wildcard mode: preserve WEIGHTS (and contiguous untouched immutable prefix before the
         * first mutable tail OR any section explicitly targeted by an op in lp.ops). */
        std::set<std::pair<uint32_t, std::string>> touched_keys;
        for (const auto& op : lp.ops) {
            touched_keys.insert({op.section_type, std::string(op.name)});
        }
        uint64_t cur_end = align;
        for (const auto& s : orig.sections()) {
            if (s.section_type == OMNI_SEC_WEIGHTS || s.section_type == OMNI_SEC_TOKENIZER ||
                s.section_type == OMNI_SEC_DRAFTER) {
                if (s.section_type != OMNI_SEC_WEIGHTS &&
                    touched_keys.count({s.section_type, s.name}) != 0) {
                    break;
                }
                if (s.offset == cur_end) {
                    prefix_sections.push_back(s);
                    cur_end = s.offset + s.padded_size;
                    continue;
                }
            }
            break;
        }
        if (prefix_sections.empty() || prefix_sections[0].section_type != OMNI_SEC_WEIGHTS)
            return fail(RAD_E_FORMAT, "target .omni WEIGHTS section is not at canonical prefix offset");
        tail_base = cur_end;

        /* Authenticate every preserved non-WEIGHTS prefix section (TOKENIZER / DRAFTER) in
         * 4 MiB streaming chunks so corrupted prefix bytes are never silently preserved. */
        std::vector<uint8_t> chunk_buf;
        for (const auto& ps : prefix_sections) {
            if (ps.section_type == OMNI_SEC_WEIGHTS || ps.is_tombstone()) continue;
            if (chunk_buf.empty()) chunk_buf.resize(4u << 20);
            Sha256 psha;
            uint64_t rem = ps.size;
            uint64_t pos = ps.offset;
            while (rem > 0) {
                const size_t n = (size_t)std::min<uint64_t>(rem, chunk_buf.size());
                RAD_TRY(omni_pread_exact(target_fd, chunk_buf.data(), n, pos, opts.target_omni_path, err));
                psha.update(chunk_buf.data(), n);
                pos += n;
                rem -= n;
            }
            const auto d = psha.finish();
            if (std::memcmp(d.data(), ps.sha256, 32) != 0) {
                return fail(RAD_E_FORMAT, "preserved prefix section '" + ps.name +
                                          "' SHA-256 verification FAILED (corrupt target .omni)");
            }
        }
    }

    /* Build target trailing section plan (and resolve RELOCATE/wildcard-kept sources). */
    struct WriteSectionPlan {
        OmniCanonicalTailSectionSpec spec;
        bool                         from_patch_payload = false;
        uint64_t                     patch_payload_off  = 0;
        uint64_t                     orig_tail_rel_off  = 0; /* offset inside orig_tail_bytes */
    };
    std::vector<WriteSectionPlan> write_plan;

    std::map<std::pair<uint32_t, std::string>, const OmniSectionInfo*> orig_tail_by_key;
    uint64_t max_orig_gen = 1;
    for (const auto& s : orig.sections()) {
        max_orig_gen = std::max(max_orig_gen, s.generation);
        if (!s.is_tombstone() && s.offset >= tail_base) {
            orig_tail_by_key[{s.section_type, s.name}] = &s;
        }
    }

    if (lp.is_exact) {
        for (const auto& op : lp.ops) {
            WriteSectionPlan wp{};
            wp.spec.section_type             = op.section_type;
            wp.spec.flags                    = op.section_flags;
            wp.spec.name                     = std::string(op.name);
            wp.spec.section_artifact_version = op.section_artifact_version;
            wp.spec.size                     = op.payload_size;
            wp.spec.generation               = op.target_generation;
            std::memcpy(wp.spec.sha256, op.payload_sha256, 32);

            if (op.op_kind == OMNIPATCH_OP_UPSERT_SECTION) {
                wp.from_patch_payload = true;
                wp.patch_payload_off  = op.payload_offset;
            } else {
                auto it = orig_tail_by_key.find({op.section_type, wp.spec.name});
                if (it == orig_tail_by_key.end() ||
                    it->second->size != op.payload_size ||
                    std::memcmp(it->second->sha256, op.payload_sha256, 32) != 0) {
                    return fail(RAD_E_FORMAT, "RELOCATE source section '" + wp.spec.name +
                                              "' missing or mismatched in target .omni");
                }
                wp.from_patch_payload = false;
                wp.orig_tail_rel_off  = it->second->offset - tail_base;
            }
            write_plan.push_back(std::move(wp));
        }
    } else {
        /* Wildcard mode: start with existing trailing sections, apply REMOVE / SET_FLAGS / UPSERT / RELOCATE. */
        if (max_orig_gen == std::numeric_limits<uint64_t>::max())
            return fail(RAD_E_FORMAT, "target container generation counter exhausted (UINT64_MAX)");
        std::map<std::pair<uint32_t, std::string>, const OmniPatchOp*> op_map;
        bool incoming_sets_default_hats = false;
        for (const auto& op : lp.ops) {
            op_map[{op.section_type, std::string(op.name)}] = &op;
            if (op.section_type == OMNI_SEC_HATS && op.op_kind != OMNIPATCH_OP_REMOVE_SECTION &&
                (op.section_flags & OMNI_SEC_FLAG_DEFAULT) != 0) {
                incoming_sets_default_hats = true;
            }
        }
        std::set<std::pair<uint32_t, std::string>> handled;
        const uint64_t next_gen = max_orig_gen + 1ull;

        for (size_t i = prefix_sections.size(); i < orig.sections().size(); ++i) {
            const auto& os = orig.sections()[i];
            if (os.is_tombstone()) continue;
            auto key = std::make_pair(os.section_type, os.name);
            auto it = op_map.find(key);
            if (it == op_map.end()) {
                /* Always drop any prior MANIFEST section since every patch provides canonical 'manifest'. */
                if (os.section_type == OMNI_SEC_MANIFEST) continue;
                WriteSectionPlan wp{};
                wp.spec.section_type             = os.section_type;
                wp.spec.flags                    = os.flags;
                if (os.section_type == OMNI_SEC_HATS && incoming_sets_default_hats) {
                    wp.spec.flags &= ~OMNI_SEC_FLAG_DEFAULT;
                }
                wp.spec.name                     = os.name;
                wp.spec.section_artifact_version = os.section_artifact_version;
                wp.spec.size                     = os.size;
                wp.spec.generation               = os.generation;
                std::memcpy(wp.spec.sha256, os.sha256, 32);
                wp.from_patch_payload = false;
                wp.orig_tail_rel_off  = os.offset - tail_base;
                write_plan.push_back(std::move(wp));
                continue;
            }
            handled.insert(key);
            const OmniPatchOp& op = *it->second;
            if (op.op_kind == OMNIPATCH_OP_REMOVE_SECTION) continue;

            WriteSectionPlan wp{};
            wp.spec.section_type             = os.section_type;
            wp.spec.flags                    = op.section_flags;
            wp.spec.name                     = os.name;
            wp.spec.section_artifact_version = (op.op_kind == OMNIPATCH_OP_SET_FLAGS)
                                                   ? os.section_artifact_version
                                                   : op.section_artifact_version;
            wp.spec.size                     = (op.op_kind == OMNIPATCH_OP_SET_FLAGS) ? os.size : op.payload_size;
            wp.spec.generation               = op.target_generation ? op.target_generation : next_gen;
            if (op.op_kind == OMNIPATCH_OP_SET_FLAGS) {
                std::memcpy(wp.spec.sha256, os.sha256, 32);
                wp.from_patch_payload = false;
                wp.orig_tail_rel_off  = os.offset - tail_base;
            } else if (op.op_kind == OMNIPATCH_OP_RELOCATE_SECTION) {
                if (os.size != op.payload_size || std::memcmp(os.sha256, op.payload_sha256, 32) != 0)
                    return fail(RAD_E_FORMAT, "RELOCATE source mismatch for '" + os.name + "'");
                std::memcpy(wp.spec.sha256, op.payload_sha256, 32);
                wp.from_patch_payload = false;
                wp.orig_tail_rel_off  = os.offset - tail_base;
            } else {
                std::memcpy(wp.spec.sha256, op.payload_sha256, 32);
                wp.from_patch_payload = true;
                wp.patch_payload_off  = op.payload_offset;
            }
            write_plan.push_back(std::move(wp));
        }

        /* Append brand-new UPSERT ops not present in original container. */
        for (const auto& op : lp.ops) {
            auto key = std::make_pair(op.section_type, std::string(op.name));
            if (handled.count(key)) continue;
            if (op.op_kind != OMNIPATCH_OP_UPSERT_SECTION) continue;
            WriteSectionPlan wp{};
            wp.spec.section_type             = op.section_type;
            wp.spec.flags                    = op.section_flags;
            wp.spec.name                     = std::string(op.name);
            wp.spec.section_artifact_version = op.section_artifact_version;
            wp.spec.size                     = op.payload_size;
            wp.spec.generation               = op.target_generation ? op.target_generation : next_gen;
            std::memcpy(wp.spec.sha256, op.payload_sha256, 32);
            wp.from_patch_payload = true;
            wp.patch_payload_off  = op.payload_offset;
            write_plan.push_back(std::move(wp));
        }
    }

    std::vector<OmniCanonicalTailSectionSpec> tail_specs;
    tail_specs.reserve(write_plan.size());
    for (const auto& wp : write_plan) tail_specs.push_back(wp.spec);

    const uint64_t created_epoch = lp.is_exact ? lp.target_created_epoch : orig.header().created_epoch;
    OmniCanonicalLayout sim{};
    RAD_TRY(omni_simulate_canonical_layout(prefix_sections, tail_base, align,
                                           lp.header.target_artifact_version, created_epoch,
                                           tail_specs, &sim, err));

    if (lp.is_exact) {
        if (std::memcmp(sim.footer.directory_sha256, lp.header.target_dir_sha256, 32) != 0 ||
            sim.file_size != lp.target_file_size) {
            return fail(RAD_E_FORMAT, "simulated post-patch layout does not match patch target_dir_sha256/target_file_size");
        }
    }

    if (opts.dry_run) {
        if (mode_b && !opts.force) {
            struct stat ost{};
            if (::lstat(opts.out_omni_path.c_str(), &ost) == 0 || errno != ENOENT) {
                return fail(RAD_E_INVAL, opts.out_omni_path + ": output already exists (pass --force to overwrite)");
            }
        }
        if (out) {
            out->already_patched         = false;
            out->dry_run                 = true;
            out->old_artifact_version    = orig.artifact_version();
            out->new_artifact_version    = lp.header.target_artifact_version;
            out->final_path              = mode_b ? opts.out_omni_path : opts.target_omni_path;
            out->final_directory_sha256  = sha256_to_hex(sim.footer.directory_sha256);
            out->final_whole_file_sha256 = lp.target_whole_file_sha256;
            out->final_file_size         = sim.file_size;
            out->patch_bytes             = lp.raw_bytes.size();
        }
        return RAD_OK;
    }

    /* 7. Single-pass cryptographic WEIGHTS + prefix hash (1x read instead of 4x!). */
    const std::vector<uint8_t> new_hdr_page = omni_build_header_page(sim.header);
    Sha256 whole_file_sha;
    bool hashed_prefix = false;
    const bool allow_fast_skip = opts.fast_weights_check &&
                                 read_matching_sidecar_sha256(opts.target_omni_path, tst,
                                                              lp.source_whole_file_sha256);
    if (!allow_fast_skip) {
        RAD_TRY(stream_verify_prefix_once(target_fd, opts.target_omni_path, align, tail_base,
                                          orig_w->offset, orig_w->size, lp.header.base_weights_sha256,
                                          new_hdr_page, &whole_file_sha, err));
        hashed_prefix = true;
    }

    /* Read original tail bytes [tail_base .. orig.file_size()) into memory (bounded to O(MB)). */
    const uint64_t orig_tail_size = orig.file_size() - tail_base;
    if (orig_tail_size > (256ull << 20)) {
        return fail(RAD_E_FORMAT, "original trailing tail exceeds 256 MiB safety cap");
    }
    std::vector<uint8_t> orig_tail_bytes((size_t)orig_tail_size);
    if (orig_tail_size > 0) {
        RAD_TRY(omni_pread_exact(target_fd, orig_tail_bytes.data(), orig_tail_bytes.size(),
                                 tail_base, opts.target_omni_path, err));
    }

    /* Pre-verify every RELOCATE/copied trailing section's bytes before mutating anything! */
    for (const auto& wp : write_plan) {
        if (!wp.from_patch_payload) {
            if (wp.orig_tail_rel_off > orig_tail_bytes.size() ||
                wp.spec.size > orig_tail_bytes.size() - wp.orig_tail_rel_off) {
                return fail(RAD_E_FORMAT, "relocated section '" + wp.spec.name + "' out of tail bounds");
            }
            const auto d = sha256_bytes(orig_tail_bytes.data() + wp.orig_tail_rel_off, (size_t)wp.spec.size);
            if (std::memcmp(d.data(), wp.spec.sha256, 32) != 0) {
                return fail(RAD_E_FORMAT, "relocated section '" + wp.spec.name + "' SHA-256 mismatch on disk");
            }
        }
    }

    /* Helper to write the canonical tail + directory + footer starting at tail_base onto any fd. */
    auto write_canonical_tail = [&](int dst_fd, const std::string& dst_path) -> int {
        uint64_t cur = tail_base;
        for (size_t i = 0; i < write_plan.size(); ++i) {
            const auto& wp = write_plan[i];
            const auto& sec = sim.sections[prefix_sections.size() + i];
            RAD_TRY(omni_write_zeros_at(dst_fd, cur, sec.offset, dst_path, err));
            if (wp.spec.size > 0) {
                const uint8_t* src_ptr = wp.from_patch_payload
                                             ? (lp.raw_bytes.data() + wp.patch_payload_off)
                                             : (orig_tail_bytes.data() + wp.orig_tail_rel_off);
                RAD_TRY(omni_pwrite_exact(dst_fd, src_ptr, (size_t)wp.spec.size, sec.offset, dst_path, err));
            }
            RAD_TRY(omni_write_zeros_at(dst_fd, sec.offset + wp.spec.size,
                                        sec.offset + sec.padded_size, dst_path, err));
            cur = sec.offset + sec.padded_size;
        }
        RAD_TRY(omni_write_zeros_at(dst_fd, cur, sim.dir_offset, dst_path, err));
        if (!sim.raw_dir.empty()) {
            RAD_TRY(omni_pwrite_exact(dst_fd, sim.raw_dir.data(),
                                      sim.raw_dir.size() * sizeof(OmniSectionEntry),
                                      sim.dir_offset, dst_path, err));
        }
        RAD_TRY(omni_pwrite_exact(dst_fd, &sim.footer, sizeof(OmniFooter), sim.footer_off, dst_path, err));
        return RAD_OK;
    };

    /* ============================================================== Mode B: Out-of-Place Copy */
    if (mode_b) {
        if (!opts.force) {
            struct stat ost{};
            if (::lstat(opts.out_omni_path.c_str(), &ost) == 0 || errno != ENOENT) {
                return fail(RAD_E_INVAL, opts.out_omni_path + ": output already exists (pass --force to overwrite)");
            }
        }
        const std::string tmp_out = opts.out_omni_path + ".tmp." + random_hex16();
        const int out_fd = ::open(tmp_out.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0644);
        if (out_fd < 0)
            return fail(RAD_E_IO, tmp_out + ": cannot create (" + std::strerror(errno) + ")");
        struct OutCleanup {
            int fd = -1;
            std::string path;
            bool committed = false;
            ~OutCleanup() {
                if (fd >= 0) ::close(fd);
                if (!committed && !path.empty()) ::unlink(path.c_str());
            }
        } oc{out_fd, tmp_out, false};

        bool used_reflink = false;
        RAD_TRY(clone_prefix_file(target_fd, opts.target_omni_path, out_fd, tmp_out, tail_base, &used_reflink, err));
        RAD_TRY(write_canonical_tail(out_fd, tmp_out));
        while (::ftruncate(out_fd, (off_t)sim.file_size) != 0) {
            if (errno == EINTR) continue;
            return fail(RAD_E_IO, tmp_out + ": ftruncate failed (" + std::strerror(errno) + ")");
        }
        RAD_TRY(omni_fdatasync_fd(out_fd, tmp_out, err));
        /* Write full canonical header page [0 .. align) on Mode B output. */
        RAD_TRY(omni_pwrite_exact(out_fd, new_hdr_page.data(), new_hdr_page.size(), 0, tmp_out, err));
        RAD_TRY(omni_fsync_fd(out_fd, tmp_out, err));

        /* Mandatory post-patch verification directly on out_fd! */
        OmniFile verified;
        RAD_TRY(verified.open_fd(out_fd, tmp_out, /*verify_all_sections=*/false, err,
                                 /*take_shared_lock=*/false, /*check_rollback_journal=*/false));
        if (std::memcmp(&verified.header(), &sim.header, sizeof(OmniHeader)) != 0 ||
            std::memcmp(verified.footer().directory_sha256, sim.footer.directory_sha256, 32) != 0 ||
            verified.file_size() != sim.file_size) {
            return fail(RAD_E_FORMAT, "post-patch verification mismatch on out-of-place target");
        }
        std::string final_whole_sha;
        if (hashed_prefix) {
            /* Hash the ACTUAL output file written (out_fd) so cloned/copied bytes are authenticated. */
            RAD_TRY(verified.hash_whole_file(&final_whole_sha, err));
            if (lp.is_exact && final_whole_sha != lp.target_whole_file_sha256) {
                return fail(RAD_E_FORMAT, "post-patch whole-file SHA-256 mismatch (expected " +
                                          lp.target_whole_file_sha256 + ", got " + final_whole_sha + ")");
            }
        }
        verified.close();
        ::close(oc.fd);
        oc.fd = -1;

        if (!opts.force) {
            /* Atomic no-clobber publish via linkat + unlink. */
            if (::linkat(AT_FDCWD, tmp_out.c_str(), AT_FDCWD, opts.out_omni_path.c_str(), 0) != 0) {
                return fail(RAD_E_IO, opts.out_omni_path + ": atomic no-clobber publish failed (" +
                                      std::strerror(errno) + ")");
            }
            ::unlink(tmp_out.c_str());
        } else {
#ifdef _WIN32
            if (rad_win_rename(tmp_out.c_str(), opts.out_omni_path.c_str()) != 0) {
#else
            if (::rename(tmp_out.c_str(), opts.out_omni_path.c_str()) != 0) {
#endif
                return fail(RAD_E_IO, opts.out_omni_path + ": rename failed (" + std::strerror(errno) + ")");
            }
        }
        oc.committed = true;
        RAD_TRY(omni_fsync_parent_dir(opts.out_omni_path, err));

        if (out) {
            out->already_patched         = false;
            out->dry_run                 = false;
            out->old_artifact_version    = orig.artifact_version();
            out->new_artifact_version    = lp.header.target_artifact_version;
            out->final_path              = opts.out_omni_path;
            out->final_directory_sha256  = sha256_to_hex(sim.footer.directory_sha256);
            out->final_whole_file_sha256 = final_whole_sha;
            out->final_file_size         = sim.file_size;
            out->patch_bytes             = lp.raw_bytes.size();
        }
        return RAD_OK;
    }

    /* ============================================================== Mode A: In-Place Journaled */
    /* A1. Atomically create & commit `.omnipatch-rollback` journal before mutating target. */
    OmniRollbackHeader rh{};
    std::memcpy(rh.magic, OMNIPATCH_ROLLBACK_MAGIC_STR, 8);
    rh.version                 = 1u;
    rh.target_dev              = (uint64_t)tst.st_dev;
    rh.target_ino              = (uint64_t)tst.st_ino;
    rh.orig_file_size          = orig.file_size();
    rh.tail_base               = tail_base;
    rh.orig_tail_size          = orig_tail_size;
    rh.target_file_size        = sim.file_size;
    std::memcpy(rh.orig_header, &orig.header(), sizeof(OmniHeader));
    std::memcpy(rh.orig_dir_sha256, orig.footer().directory_sha256, 32);
    std::memcpy(rh.target_dir_sha256, sim.footer.directory_sha256, 32);
    rh.target_artifact_version = lp.header.target_artifact_version;
    std::memcpy(rh.target_header, &sim.header, sizeof(OmniHeader));

    uint8_t rh_bytes[304];
    write_rollback_header_le(rh, rh_bytes);

    Sha256 rb_sha;
    rb_sha.update(rh_bytes, sizeof(rh_bytes));
    if (!orig_tail_bytes.empty()) rb_sha.update(orig_tail_bytes.data(), orig_tail_bytes.size());
    const auto rb_digest = rb_sha.finish();

    const std::string rb_tmp = rb_path + ".tmp." + random_hex16();
    {
        const int rfd = ::open(rb_tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0600);
        if (rfd < 0)
            return fail(RAD_E_IO, rb_tmp + ": cannot create rollback journal (" + std::strerror(errno) + ")");
        int rc = omni_pwrite_exact(rfd, rh_bytes, sizeof(rh_bytes), 0, rb_tmp, err);
        if (rc == RAD_OK && !orig_tail_bytes.empty())
            rc = omni_pwrite_exact(rfd, orig_tail_bytes.data(), orig_tail_bytes.size(),
                                   sizeof(rh_bytes), rb_tmp, err);
        if (rc == RAD_OK)
            rc = omni_pwrite_exact(rfd, rb_digest.data(), 32,
                                   sizeof(rh_bytes) + orig_tail_bytes.size(), rb_tmp, err);
        if (rc == RAD_OK) rc = omni_fsync_fd(rfd, rb_tmp, err);
        ::close(rfd);
        if (rc != RAD_OK) {
            ::unlink(rb_tmp.c_str());
            return rc;
        }
    }
    if (check_fault(OmniPatchFaultPoint::AfterJournalTmpWrite, err)) return RAD_E_IO;

#ifdef _WIN32
    if (rad_win_rename(rb_tmp.c_str(), rb_path.c_str()) != 0) {
#else
    if (::rename(rb_tmp.c_str(), rb_path.c_str()) != 0) {
#endif
        ::unlink(rb_tmp.c_str());
        return fail(RAD_E_IO, rb_path + ": atomic journal commit rename failed (" + std::strerror(errno) + ")");
    }
    RAD_TRY(omni_fsync_parent_dir(rb_path, err));
    if (check_fault(OmniPatchFaultPoint::AfterJournalRename, err)) return RAD_E_IO;

    /* Helper for automatic rollback if any write/verify step fails. */
    auto auto_rollback = [&](const std::string& reason, int code) -> int {
        std::string rb_err;
        if (restore_from_rollback_image(target_fd, opts.target_omni_path, tail_base, orig.file_size(),
                                        rh.orig_header, orig_tail_bytes, rh.orig_dir_sha256,
                                        &rb_err) == RAD_OK) {
            ::unlink(rb_path.c_str());
            (void)omni_fsync_parent_dir(rb_path, nullptr);
            if (err) *err = reason + " (automatically rolled back to original container)";
        } else {
            if (err) *err = reason + " (rollback failed: " + rb_err + "; run 'omni-cvec recover " +
                            opts.target_omni_path + "')";
        }
        return code;
    };

    /* A2. Write new tail + directory + footer + fdatasync (+ ftruncate if smaller). */
    std::string step_err;
    if (write_canonical_tail(target_fd, opts.target_omni_path) != RAD_OK) {
        step_err = err ? *err : "tail write failed";
        return auto_rollback(step_err, RAD_E_IO);
    }
    if (omni_fdatasync_fd(target_fd, opts.target_omni_path, &step_err) != RAD_OK)
        return auto_rollback(step_err, RAD_E_IO);

    if (sim.file_size < orig.file_size()) {
        while (::ftruncate(target_fd, (off_t)sim.file_size) != 0) {
            if (errno == EINTR) continue;
            return auto_rollback("ftruncate failed: " + std::string(std::strerror(errno)), RAD_E_IO);
        }
        if (omni_fdatasync_fd(target_fd, opts.target_omni_path, &step_err) != RAD_OK)
            return auto_rollback(step_err, RAD_E_IO);
    }
    if (check_fault(OmniPatchFaultPoint::AfterTailWrite, err)) return RAD_E_IO;

    /* A3. Commit 64-byte OmniHeader at offset 0 + fsync. */
    if (omni_pwrite_exact(target_fd, &sim.header, sizeof(OmniHeader), 0,
                          opts.target_omni_path, &step_err) != RAD_OK)
        return auto_rollback(step_err, RAD_E_IO);
    if (omni_fsync_fd(target_fd, opts.target_omni_path, &step_err) != RAD_OK)
        return auto_rollback(step_err, RAD_E_IO);
    if (check_fault(OmniPatchFaultPoint::AfterHeaderWrite, err)) return RAD_E_IO;

    /* A4. Mandatory post-patch verification (NEVER disableable!). */
    OmniFile verified;
    if (verified.open_fd(target_fd, opts.target_omni_path, /*verify_all_sections=*/false, &step_err,
                         /*take_shared_lock=*/false, /*check_rollback_journal=*/false) != RAD_OK) {
        return auto_rollback("post-patch open_fd failed: " + step_err, RAD_E_FORMAT);
    }
    if (std::memcmp(verified.footer().directory_sha256, sim.footer.directory_sha256, 32) != 0 ||
        verified.file_size() != sim.file_size) {
        return auto_rollback("post-patch directory_sha256 or file_size mismatch", RAD_E_FORMAT);
    }
    std::string final_whole_sha;
    if (hashed_prefix) {
        if (stream_tail_into_sha(target_fd, opts.target_omni_path, tail_base, sim.file_size,
                                 &whole_file_sha, &step_err) != RAD_OK) {
            return auto_rollback("post-patch tail hash failed: " + step_err, RAD_E_IO);
        }
        const auto d = whole_file_sha.finish();
        final_whole_sha = sha256_to_hex(d.data());
        if (lp.is_exact && final_whole_sha != lp.target_whole_file_sha256) {
            return auto_rollback("post-patch whole-file SHA-256 mismatch (expected " +
                                 lp.target_whole_file_sha256 + ", got " + final_whole_sha + ")",
                                 RAD_E_FORMAT);
        }
    }
    verified.close();

    if (check_fault(OmniPatchFaultPoint::BeforeJournalUnlink, err)) return RAD_E_IO;

    /* A5. Clean commit: unlink rollback journal + fsync parent directory. */
    if (::unlink(rb_path.c_str()) != 0)
        return fail(RAD_E_IO, rb_path + ": unlink rollback journal failed (" + std::strerror(errno) + ")");
    RAD_TRY(omni_fsync_parent_dir(rb_path, err));

    if (out) {
        out->already_patched         = false;
        out->dry_run                 = false;
        out->old_artifact_version    = orig.artifact_version();
        out->new_artifact_version    = lp.header.target_artifact_version;
        out->final_path              = opts.target_omni_path;
        out->final_directory_sha256  = sha256_to_hex(sim.footer.directory_sha256);
        out->final_whole_file_sha256 = final_whole_sha;
        out->final_file_size         = sim.file_size;
        out->patch_bytes             = lp.raw_bytes.size();
    }
    return RAD_OK;
}

/* ================================================================== omni_patch_recover */

int omni_patch_recover(const std::string& target_omni_path, OmniPatchRecoverResult* out,
                       std::string* err) {
    auto fail = [&](int code, const std::string& why) {
        if (err) *err = "omni_patch_recover: " + why;
        return code;
    };
    if (target_omni_path.empty()) return fail(RAD_E_INVAL, "target_omni_path is required");

    const int target_fd = ::open(target_omni_path.c_str(), O_RDWR | O_CLOEXEC | O_NOFOLLOW);
    if (target_fd < 0) {
        if (errno == ELOOP) return fail(RAD_E_INVAL, target_omni_path + ": refusing symlink target (O_NOFOLLOW)");
        return fail(RAD_E_IO, target_omni_path + ": cannot open (" + std::strerror(errno) + ")");
    }
    struct FdGuard {
        int fd = -1;
        bool locked = false;
        ~FdGuard() {
            if (fd >= 0) {
                if (locked) (void)::flock(fd, LOCK_UN);
                ::close(fd);
            }
        }
    } tguard{target_fd, false};

    struct stat tst{};
    if (::fstat(target_fd, &tst) != 0 || !S_ISREG(tst.st_mode))
        return fail(RAD_E_IO, target_omni_path + ": not a regular file");

    for (;;) {
        if (::flock(target_fd, LOCK_EX | LOCK_NB) == 0) {
            tguard.locked = true;
            break;
        }
        if (errno == EINTR) continue;
        if (errno == EWOULDBLOCK || errno == EAGAIN)
            return fail(RAD_E_IO, target_omni_path + ": exclusively locked by another process");
        return fail(RAD_E_IO, target_omni_path + ": flock(LOCK_EX) failed (" + std::strerror(errno) + ")");
    }

    const std::string rb_path = OmniFile::rollback_journal_path(target_omni_path);

    /* Remove any stale uncommitted `.omnipatch-rollback.tmp.*` siblings first. */
    size_t cleaned_tmps = 0;
    {
        std::filesystem::path p(rb_path);
        std::filesystem::path dir = p.parent_path();
        if (dir.empty()) dir = ".";
        const std::string tmp_prefix = p.filename().string() + ".tmp.";
        std::error_code ec;
        for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
            const std::string fn = entry.path().filename().string();
            if (fn.rfind(tmp_prefix, 0) == 0) {
                if (::unlink(entry.path().string().c_str()) == 0) ++cleaned_tmps;
            }
        }
    }

    struct stat rb_st{};
    if (::lstat(rb_path.c_str(), &rb_st) != 0) {
        if (errno == ENOENT) {
            if (cleaned_tmps > 0) (void)omni_fsync_parent_dir(rb_path, nullptr);
            if (out) {
                out->action = (cleaned_tmps > 0) ? OmniPatchRecoverResult::Action::StaleTempCleaned
                                                 : OmniPatchRecoverResult::Action::NoneNeeded;
                out->detail = (cleaned_tmps > 0)
                                  ? ("cleaned " + std::to_string(cleaned_tmps) + " uncommitted temp journal(s)")
                                  : "no rollback journal present";
            }
            return RAD_OK;
        }
        return fail(RAD_E_IO, rb_path + ": lstat failed (" + std::strerror(errno) + ")");
    }

    /* Validate committed rollback journal using fstat() on the opened fd (zero lstat TOCTOU,
     * bounded allocation <= 256 MiB tail cap!). */
    const int rfd = ::open(rb_path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    if (rfd < 0)
        return fail(RAD_E_IO, rb_path + ": cannot open rollback journal (" + std::strerror(errno) + ")");
    struct stat rfd_st{};
    if (::fstat(rfd, &rfd_st) != 0 || !S_ISREG(rfd_st.st_mode)) {
        ::close(rfd);
        return fail(RAD_E_FORMAT, rb_path + ": rollback journal is not a regular file");
    }
    const uint64_t rb_size = (uint64_t)rfd_st.st_size;
    constexpr uint64_t kMaxRollbackFileSize = sizeof(OmniRollbackHeader) + (256ull << 20) + 32u;
    if (rb_size < sizeof(OmniRollbackHeader) + 32u || rb_size > kMaxRollbackFileSize) {
        ::close(rfd);
        return fail(RAD_E_FORMAT, rb_path + ": rollback journal size out of valid bounds");
    }
    std::vector<uint8_t> rb_bytes((size_t)rb_size);
    const int rrc = omni_pread_exact(rfd, rb_bytes.data(), rb_bytes.size(), 0, rb_path, err);
    ::close(rfd);
    if (rrc != RAD_OK) return rrc;

    const size_t body_len = rb_bytes.size() - 32u;
    const auto actual_sha = sha256_bytes(rb_bytes.data(), body_len);
    if (std::memcmp(actual_sha.data(), rb_bytes.data() + body_len, 32) != 0)
        return fail(RAD_E_FORMAT, rb_path + ": rollback journal SHA-256 corrupted (refusing automatic restore)");

    OmniRollbackHeader rh{};
    read_rollback_header_le(rb_bytes.data(), &rh);
    if (std::memcmp(rh.magic, OMNIPATCH_ROLLBACK_MAGIC_STR, 8) != 0 || rh.version != 1u ||
        rh.reserved0 != 0 || rh.reserved1 != 0 || rh.reserved2 != 0)
        return fail(RAD_E_FORMAT, rb_path + ": invalid rollback journal magic/version/reserved");
    if (body_len < sizeof(OmniRollbackHeader) ||
        (uint64_t)(body_len - sizeof(OmniRollbackHeader)) != rh.orig_tail_size)
        return fail(RAD_E_FORMAT, rb_path + ": rollback journal length mismatch");
    if (rh.tail_base > rh.orig_file_size ||
        rh.orig_file_size - rh.tail_base != rh.orig_tail_size ||
        rh.orig_file_size < sizeof(OmniHeader) + sizeof(OmniFooter) ||
        rh.target_file_size < sizeof(OmniHeader) + sizeof(OmniFooter))
        return fail(RAD_E_FORMAT, rb_path + ": rollback journal geometry invariants violated");
    if (rh.target_dev != (uint64_t)tst.st_dev || rh.target_ino != (uint64_t)tst.st_ino)
        return fail(RAD_E_FORMAT, rb_path + ": rollback journal (st_dev, st_ino) does not match target file");

    /* Validate embedded orig_header magic & CRC32 BEFORE attempting any destructive restore! */
    OmniHeader orig_hdr_check{};
    std::memcpy(&orig_hdr_check, rh.orig_header, sizeof(OmniHeader));
    if (!omni_is_magic(orig_hdr_check.magic, sizeof(orig_hdr_check.magic)) ||
        orig_hdr_check.header_crc32 != omni_compute_header_crc32(orig_hdr_check)) {
        return fail(RAD_E_FORMAT, rb_path + ": embedded orig_header in rollback journal failed CRC32");
    }

    std::vector<uint8_t> orig_tail_bytes(rb_bytes.begin() + sizeof(OmniRollbackHeader),
                                         rb_bytes.begin() + (ptrdiff_t)body_len);

    /* Classify target file state: Completed Target / Untouched Original / Interrupted Partial. */
    OmniFile cur;
    std::string cur_err;
    const bool cur_valid = (cur.open_fd(target_fd, target_omni_path, /*verify_all_sections=*/false,
                                        &cur_err, /*take_shared_lock=*/false,
                                        /*check_rollback_journal=*/false) == RAD_OK);

    if (cur_valid) {
        /* Case 1: Patch already committed — require FULL 64-byte target OmniHeader equality,
         * exact target directory_sha256, exact target_file_size, AND verified payload SHA-256
         * for every trailing section at offset >= rh.tail_base! */
        bool all_tail_ok = true;
        if (!is_all_zero(rh.target_dir_sha256, 32) &&
            std::memcmp(&cur.header(), rh.target_header, sizeof(OmniHeader)) == 0 &&
            std::memcmp(cur.footer().directory_sha256, rh.target_dir_sha256, 32) == 0 &&
            cur.file_size() == rh.target_file_size) {
            for (const auto& s : cur.sections()) {
                if (s.is_tombstone() || s.offset < rh.tail_base) continue;
                std::vector<uint8_t> tmp;
                if (cur.read_section_bytes(s, &tmp, /*verify_sha256=*/true, nullptr) != RAD_OK) {
                    all_tail_ok = false;
                    break;
                }
            }
            if (all_tail_ok) {
                /* Ensure committed header + tail are durable on disk BEFORE removing the rollback journal! */
                RAD_TRY(omni_fsync_fd(target_fd, target_omni_path, err));
                if (::unlink(rb_path.c_str()) != 0)
                    return fail(RAD_E_IO, rb_path + ": unlink failed (" + std::strerror(errno) + ")");
                RAD_TRY(omni_fsync_parent_dir(rb_path, err));
                if (out) {
                    out->action = OmniPatchRecoverResult::Action::CompletedTargetFinalized;
                    out->detail = "patch already committed (v" + std::to_string(cur.artifact_version()) +
                                  "); fsynced target and removed completed journal";
                }
                return RAD_OK;
            }
        }
        /* Case 2: Target truly untouched — verify FULL 64-byte orig_header, exact orig_file_size,
         * AND byte-for-byte equality of on-disk tail [tail_base..orig_file_size) vs orig_tail_bytes! */
        if (std::memcmp(&cur.header(), rh.orig_header, sizeof(OmniHeader)) == 0 &&
            std::memcmp(cur.footer().directory_sha256, rh.orig_dir_sha256, 32) == 0 &&
            cur.file_size() == rh.orig_file_size) {
            bool tail_byte_identical = true;
            if (!orig_tail_bytes.empty()) {
                std::vector<uint8_t> disk_tail(orig_tail_bytes.size());
                if (omni_pread_exact(target_fd, disk_tail.data(), disk_tail.size(),
                                     rh.tail_base, target_omni_path, nullptr) != RAD_OK ||
                    std::memcmp(disk_tail.data(), orig_tail_bytes.data(), orig_tail_bytes.size()) != 0) {
                    tail_byte_identical = false;
                }
            }
            if (tail_byte_identical) {
                if (::unlink(rb_path.c_str()) != 0)
                    return fail(RAD_E_IO, rb_path + ": unlink failed (" + std::strerror(errno) + ")");
                RAD_TRY(omni_fsync_parent_dir(rb_path, err));
                if (out) {
                    out->action = OmniPatchRecoverResult::Action::UntouchedOriginalCleaned;
                    out->detail = "original container verified byte-identical (v" +
                                  std::to_string(cur.artifact_version()) + "); removed journal";
                }
                return RAD_OK;
            }
        }
    }

    /* Case 3: Interrupted partial write — restore original tail + header and re-verify! */
    cur.close();
    RAD_TRY(restore_from_rollback_image(target_fd, target_omni_path, rh.tail_base, rh.orig_file_size,
                                        rh.orig_header, orig_tail_bytes, rh.orig_dir_sha256, err));
    if (::unlink(rb_path.c_str()) != 0)
        return fail(RAD_E_IO, rb_path + ": unlink failed after rollback (" + std::strerror(errno) + ")");
    RAD_TRY(omni_fsync_parent_dir(rb_path, err));

    if (out) {
        out->action = OmniPatchRecoverResult::Action::RolledBackToOriginal;
        out->detail = "restored original container and verified directory_sha256";
    }
    return RAD_OK;
}

}  /* namespace rad */
