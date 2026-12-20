/* omni.cpp -- Native C++ reader and append-only writer for .omni v1.0 containers. */
#include "omni.h"
#include "crypto_hash.h"
#include "hats.h"
#include "npack.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace rad {
namespace {

constexpr size_t kStreamChunkBytes = 4u << 20; /* 4 MiB streaming I/O buffer */

inline uint64_t align_up_u64(uint64_t x, uint64_t a) {
    return (x + (a - 1ull)) & ~(a - 1ull);
}

int pread_exact(int fd, void* dst, size_t n, uint64_t off, const std::string& path,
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

int pwrite_exact(int fd, const void* src, size_t n, uint64_t off, const std::string& path,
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

int write_zeros_at(int fd, uint64_t from, uint64_t to, const std::string& path, std::string* err) {
    if (to <= from) return RAD_OK;
    static const uint8_t kZero[65536] = {0};
    uint64_t cur = from;
    while (cur < to) {
        const size_t n = (size_t)std::min<uint64_t>(to - cur, sizeof(kZero));
        RAD_TRY(pwrite_exact(fd, kZero, n, cur, path, err));
        cur += n;
    }
    return RAD_OK;
}

uint32_t compute_header_crc32(const OmniHeader& h) {
    return crc32_ieee(&h, 56u); /* bytes [0x00 .. 0x38) */
}

std::array<uint8_t, 32> compute_footer_merkle(const OmniFooter& f, const void* dir_bytes,
                                              size_t dir_size) {
    Sha256 sha;
    sha.update(&f, 32u); /* footer[0..32) */
    sha.update(dir_bytes, dir_size);
    return sha.finish();
}

void pack_section_entry(const OmniSectionInfo& s, OmniSectionEntry* out) {
    *out = OmniSectionEntry{};
    out->section_type             = s.section_type;
    out->flags                    = s.flags;
    const size_t nlen = std::min<size_t>(s.name.size(), sizeof(out->name) - 1);
    std::memcpy(out->name, s.name.data(), nlen);
    out->section_artifact_version = s.section_artifact_version;
    out->reserved                 = 0;
    out->offset                   = s.offset;
    out->size                     = s.size;
    out->padded_size              = s.padded_size;
    out->generation               = s.generation;
    std::memcpy(out->sha256, s.sha256, 32);
}

uint32_t compute_header_flags(const std::vector<OmniSectionInfo>& sections) {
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

int read_whole_file(const std::string& path, std::vector<uint8_t>* out, std::string* err) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        if (err) *err = path + ": cannot open (" + std::strerror(errno) + ")";
        return RAD_E_IO;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        if (err) *err = path + ": not a regular file";
        ::close(fd);
        return RAD_E_IO;
    }
    out->resize((size_t)st.st_size);
    const int rc = pread_exact(fd, out->data(), out->size(), 0, path, err);
    ::close(fd);
    return rc;
}

int stream_file_into_section(int dst_fd, const std::string& dst_path, uint64_t* cur_off,
                             const std::string& src_path, uint32_t section_type,
                             const std::string& name, uint32_t flags, uint32_t art_ver,
                             uint64_t generation, uint32_t align, OmniSectionInfo* out,
                             std::string* err) {
    const int src_fd = ::open(src_path.c_str(), O_RDONLY | O_CLOEXEC);
    if (src_fd < 0) {
        if (err) *err = src_path + ": cannot open (" + std::strerror(errno) + ")";
        return RAD_E_IO;
    }
    struct stat st{};
    if (::fstat(src_fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        if (err) *err = src_path + ": not a regular file";
        ::close(src_fd);
        return RAD_E_IO;
    }

    const uint64_t sec_off = align_up_u64(*cur_off, align);
    if (write_zeros_at(dst_fd, *cur_off, sec_off, dst_path, err) != RAD_OK) {
        ::close(src_fd);
        return RAD_E_IO;
    }

    std::vector<uint8_t> buf(kStreamChunkBytes);
    Sha256 sha;
    uint64_t total = 0;
    uint64_t wpos = sec_off;
    uint8_t first4[4] = {0, 0, 0, 0};
    size_t first4_got = 0;
    for (;;) {
        const ssize_t n = ::read(src_fd, buf.data(), buf.size());
        if (n < 0) {
            if (errno == EINTR) continue;
            if (err) *err = src_path + ": read failed (" + std::strerror(errno) + ")";
            ::close(src_fd);
            return RAD_E_IO;
        }
        if (n == 0) break;
        if (first4_got < 4) {
            const size_t take = std::min<size_t>((size_t)n, 4 - first4_got);
            std::memcpy(first4 + first4_got, buf.data(), take);
            first4_got += take;
        }
        sha.update(buf.data(), (size_t)n);
        if (pwrite_exact(dst_fd, buf.data(), (size_t)n, wpos, dst_path, err) != RAD_OK) {
            ::close(src_fd);
            return RAD_E_IO;
        }
        wpos += (uint64_t)n;
        total += (uint64_t)n;
    }
    ::close(src_fd);

    uint32_t eff_flags = flags;
    if (first4_got == 4 && std::memcmp(first4, "RAD1", 4) == 0)
        eff_flags |= OMNI_SEC_FLAG_RAD_CONTAINER;

    const uint64_t padded = align_up_u64(total, align);
    RAD_TRY(write_zeros_at(dst_fd, sec_off + total, sec_off + padded, dst_path, err));
    *cur_off = sec_off + padded;

    *out = OmniSectionInfo{};
    out->section_type             = section_type;
    out->flags                    = eff_flags;
    out->name                     = name;
    out->section_artifact_version = art_ver;
    out->offset                   = sec_off;
    out->size                     = total;
    out->padded_size              = padded;
    out->generation               = generation;
    const auto digest = sha.finish();
    std::memcpy(out->sha256, digest.data(), 32);
    return RAD_OK;
}

int write_bytes_section(int dst_fd, const std::string& dst_path, uint64_t* cur_off,
                        const void* data, size_t size, uint32_t section_type,
                        const std::string& name, uint32_t flags, uint32_t art_ver,
                        uint64_t generation, uint32_t align, OmniSectionInfo* out,
                        std::string* err) {
    const uint64_t sec_off = align_up_u64(*cur_off, align);
    RAD_TRY(write_zeros_at(dst_fd, *cur_off, sec_off, dst_path, err));
    if (size > 0)
        RAD_TRY(pwrite_exact(dst_fd, data, size, sec_off, dst_path, err));
    const uint64_t padded = align_up_u64((uint64_t)size, align);
    RAD_TRY(write_zeros_at(dst_fd, sec_off + size, sec_off + padded, dst_path, err));
    *cur_off = sec_off + padded;

    uint32_t eff_flags = flags;
    if (size >= 4 && std::memcmp(data, "RAD1", 4) == 0)
        eff_flags |= OMNI_SEC_FLAG_RAD_CONTAINER;

    *out = OmniSectionInfo{};
    out->section_type             = section_type;
    out->flags                    = eff_flags;
    out->name                     = name;
    out->section_artifact_version = art_ver;
    out->offset                   = sec_off;
    out->size                     = size;
    out->padded_size              = padded;
    out->generation               = generation;
    const auto digest = sha256_bytes(data, size);
    std::memcpy(out->sha256, digest.data(), 32);
    return RAD_OK;
}

Json hats_profile_meta_json(const HatsFile& hf, uint64_t generation) {
    Json p = Json::object();
    p["artifact_version"] = (int64_t)hf.artifact_version();
    if (!hf.artifact_semver().empty()) p["artifact_semver"] = hf.artifact_semver();
    p["format_version"] = "1.0";
    const Json& m = hf.manifest();
    if (m.contains("mode"))       p["mode"]        = m["mode"];
    if (m.contains("model_hint")) p["model_hint"]  = m["model_hint"];
    if (m.contains("layer_range")) p["layer_range"] = m["layer_range"];
    if (m.contains("cast") && m["cast"].is_object()) {
        const auto& c = m["cast"];
        if (c.contains("n_routes"))  p["n_routes"]  = c["n_routes"];
        if (c.contains("n_experts")) p["n_experts"] = c["n_experts"];
    }
    p["content_sha256"] = hf.sha256_hex();
    p["generation"]     = (int64_t)generation;
    return p;
}

}  /* namespace */

std::string OmniSectionInfo::sha256_hex() const {
    return sha256_to_hex(sha256);
}

bool omni_is_magic(const void* data, size_t size) {
    return data != nullptr && size >= 8 &&
           std::memcmp(data, OMNI_MAGIC_STR, 8) == 0;
}

bool omni_file_is_magic(const std::string& path) {
    if (path.empty()) return false;
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    uint8_t buf[8] = {};
    const ssize_t n = ::read(fd, buf, sizeof(buf));
    ::close(fd);
    return n == 8 && omni_is_magic(buf, 8);
}

const char* omni_section_type_name(uint32_t section_type) {
    switch (section_type) {
        case OMNI_SEC_WEIGHTS:   return "weights";
        case OMNI_SEC_TOKENIZER: return "tokenizer";
        case OMNI_SEC_DRAFTER:   return "drafter";
        case OMNI_SEC_HATS:      return "hats";
        case OMNI_SEC_MANIFEST:  return "manifest";
        case OMNI_SEC_CONFIG:    return "config";
        case OMNI_SEC_CUSTOM:    return "custom";
        case OMNI_SEC_NPACK:     return "npack";
        case OMNI_SEC_NSOCK:     return "nsock";
        default:                 return "unknown";
    }
}

OmniFile::~OmniFile() { close(); }

void OmniFile::close() {
    if (fd_ >= 0) ::close(fd_);
    fd_ = -1;
    path_.clear();
    file_size_ = 0;
    hdr_ = OmniHeader{};
    ftr_ = OmniFooter{};
    sections_.clear();
    manifest_text_.clear();
    manifest_ = Json{};
    artifact_semver_.clear();
    hw_profiles_.clear();
}

int OmniFile::open(const std::string& path, bool verify_all_sections, std::string* err) {
    close();
    auto fail = [&](int code, const std::string& why) {
        if (err) *err = path + ": " + why;
        close();
        return code;
    };
    if (path.empty()) return fail(RAD_E_INVAL, "empty .omni path");
    path_ = path;
    fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd_ < 0) return fail(RAD_E_IO, std::string("cannot open (") + std::strerror(errno) + ")");

    struct stat st{};
    if (::fstat(fd_, &st) != 0 || !S_ISREG(st.st_mode))
        return fail(RAD_E_IO, "not a regular file");
    file_size_ = (uint64_t)st.st_size;
    if (file_size_ < sizeof(OmniHeader) + sizeof(OmniFooter))
        return fail(RAD_E_FORMAT, "file shorter than OmniHeader + OmniFooter (128 B)");

    /* 1. Read & verify 64 B OmniHeader + IEEE CRC32. */
    if (pread_exact(fd_, &hdr_, sizeof(OmniHeader), 0, path_, err) != RAD_OK) {
        close();
        return RAD_E_IO;
    }
    if (!omni_is_magic(hdr_.magic, sizeof(hdr_.magic)))
        return fail(RAD_E_FORMAT, "invalid OMNI magic");
    if (hdr_.format_major != OMNI_FORMAT_MAJOR_V1)
        return fail(RAD_E_UNSUPPORTED, "unsupported OMNI format major version " +
                                       std::to_string(hdr_.format_major));
    if (hdr_.artifact_version < 1)
        return fail(RAD_E_FORMAT, "invalid OMNI header artifact_version 0 (must be >= 1)");
    if (hdr_.section_align < OMNI_SECTION_ALIGN ||
        (hdr_.section_align & (hdr_.section_align - 1u)) != 0)
        return fail(RAD_E_FORMAT, "invalid OMNI section_align " + std::to_string(hdr_.section_align));
    const uint32_t expected_crc = compute_header_crc32(hdr_);
    if (hdr_.header_crc32 != expected_crc)
        return fail(RAD_E_FORMAT, "OMNI header CRC32 mismatch");

    /* 2. Read & verify 64 B OmniFooter at EOF-64 (authoritative). */
    const uint64_t footer_off = file_size_ - sizeof(OmniFooter);
    if (pread_exact(fd_, &ftr_, sizeof(OmniFooter), footer_off, path_, err) != RAD_OK) {
        close();
        return RAD_E_IO;
    }
    if (std::memcmp(ftr_.footer_magic, OMNI_FOOTER_MAGIC_STR, 8) != 0)
        return fail(RAD_E_FORMAT, "invalid OMNI footer magic");
    if (ftr_.format_major != OMNI_FORMAT_MAJOR_V1)
        return fail(RAD_E_UNSUPPORTED, "unsupported OMNI footer format major version " +
                                       std::to_string(ftr_.format_major));
    if (ftr_.artifact_version < 1)
        return fail(RAD_E_FORMAT, "invalid OMNI footer artifact_version 0");
    if ((ftr_.directory_offset % hdr_.section_align) != 0)
        return fail(RAD_E_FORMAT, "OMNI directory_offset not aligned to section_align");
    if ((uint64_t)ftr_.section_count * sizeof(OmniSectionEntry) != (uint64_t)ftr_.directory_size)
        return fail(RAD_E_FORMAT, "OMNI footer directory_size != section_count * 128");
    if (ftr_.directory_offset > footer_off ||
        (uint64_t)ftr_.directory_size > footer_off - ftr_.directory_offset)
        return fail(RAD_E_FORMAT, "OMNI directory out of file bounds");

    /* 3. Read section directory & verify Merkle root SHA-256(footer[0..32) || dir_bytes). */
    std::vector<OmniSectionEntry> raw_dir(ftr_.section_count);
    if (ftr_.directory_size > 0) {
        if (pread_exact(fd_, raw_dir.data(), ftr_.directory_size, ftr_.directory_offset,
                        path_, err) != RAD_OK) {
            close();
            return RAD_E_IO;
        }
    }
    const auto merkle = compute_footer_merkle(ftr_, raw_dir.data(), ftr_.directory_size);
    if (std::memcmp(merkle.data(), ftr_.directory_sha256, 32) != 0)
        return fail(RAD_E_FORMAT, "OMNI footer Merkle directory_sha256 mismatch");

    /* 4. Validate each OmniSectionEntry. */
    sections_.reserve(ftr_.section_count);
    for (uint32_t i = 0; i < ftr_.section_count; ++i) {
        const OmniSectionEntry& e = raw_dir[i];
        const void* nul = std::memchr(e.name, '\0', sizeof(e.name));
        if (!nul || nul == e.name)
            return fail(RAD_E_FORMAT, "OMNI section[" + std::to_string(i) + "] has empty name");
        const size_t nlen = (size_t)(static_cast<const char*>(nul) - e.name);
        if ((e.offset % hdr_.section_align) != 0)
            return fail(RAD_E_FORMAT, "OMNI section '" + std::string(e.name, nlen) +
                                      "' offset not aligned to section_align");
        if (e.offset > ftr_.directory_offset || e.size > ftr_.directory_offset - e.offset)
            return fail(RAD_E_FORMAT, "OMNI section '" + std::string(e.name, nlen) +
                                      "' lies outside container bounds");

        OmniSectionInfo info{};
        info.section_type             = e.section_type;
        info.flags                    = e.flags;
        info.name                     = std::string(e.name, nlen);
        info.section_artifact_version = e.section_artifact_version;
        info.offset                   = e.offset;
        info.size                     = e.size;
        info.padded_size              = e.padded_size;
        info.generation               = e.generation;
        std::memcpy(info.sha256, e.sha256, 32);
        sections_.push_back(std::move(info));
    }

    /* 5. Verify metadata sections (MANIFEST, HATS, CONFIG) + optionally all sections (WEIGHTS). */
    for (const auto& s : sections_) {
        if (s.is_tombstone()) continue;
        const bool is_meta = (s.section_type == OMNI_SEC_MANIFEST ||
                              s.section_type == OMNI_SEC_HATS ||
                              s.section_type == OMNI_SEC_CONFIG ||
                              s.section_type == OMNI_SEC_NPACK ||
                              s.section_type == OMNI_SEC_NSOCK);
        if (verify_all_sections || is_meta) {
            if (verify_section_sha256(s, err) != RAD_OK) {
                close();
                return RAD_E_FORMAT;
            }
        }
    }

    /* 6. Parse MANIFEST JSON if present (extract artifact_semver & hardware.profiles[]). */
    if (const OmniSectionInfo* ms = find_section(OMNI_SEC_MANIFEST)) {
        std::vector<uint8_t> mbytes;
        if (read_section_bytes(*ms, &mbytes, /*verify_sha256=*/false, err) != RAD_OK) {
            close();
            return RAD_E_FORMAT;
        }
        manifest_text_.assign(reinterpret_cast<const char*>(mbytes.data()), mbytes.size());
        try {
            manifest_ = Json::parse(manifest_text_);
        } catch (const std::exception& e) {
            return fail(RAD_E_FORMAT, std::string("invalid OMNI MANIFEST JSON: ") + e.what());
        }
        if (!manifest_.is_object())
            return fail(RAD_E_FORMAT, "OMNI MANIFEST root must be a JSON object");
        if (const auto sv = manifest_.find("artifact_semver"); sv != manifest_.end() && sv->is_string())
            artifact_semver_ = sv->get<std::string>();
        if (const auto hw = manifest_.find("hardware"); hw != manifest_.end() && hw->is_object()) {
            if (const auto pr = hw->find("profiles"); pr != hw->end() && pr->is_array()) {
                for (const auto& item : *pr) {
                    if (!item.is_object()) continue;
                    OmniHardwareProfile hp{};
                    if (item.contains("name") && item["name"].is_string())
                        hp.name = item["name"].get<std::string>();
                    if (item.contains("min_vram_gb") && item["min_vram_gb"].is_number())
                        hp.min_vram_gb = item["min_vram_gb"].get<double>();
                    if (item.contains("min_system_ram_gb") && item["min_system_ram_gb"].is_number())
                        hp.min_system_ram_gb = item["min_system_ram_gb"].get<double>();
                    if (item.contains("mode") && item["mode"].is_string())
                        hp.mode = item["mode"].get<std::string>();
                    if (item.contains("quant") && item["quant"].is_string())
                        hp.quant = item["quant"].get<std::string>();
                    if (item.contains("recommended_context") && item["recommended_context"].is_number_integer())
                        hp.recommended_context = item["recommended_context"].get<int64_t>();
                    if (item.contains("notes") && item["notes"].is_string())
                        hp.notes = item["notes"].get<std::string>();
                    hw_profiles_.push_back(std::move(hp));
                }
            }
        }
    }

    return RAD_OK;
}

std::string OmniFile::directory_sha256_hex() const {
    return sha256_to_hex(ftr_.directory_sha256);
}

const OmniSectionInfo* OmniFile::find_section(uint32_t section_type, const std::string& name) const {
    for (const auto& s : sections_) {
        if (s.is_tombstone()) continue;
        if (s.section_type == section_type && (name.empty() || s.name == name))
            return &s;
    }
    return nullptr;
}

const OmniSectionInfo* OmniFile::default_hats_section() const {
    const OmniSectionInfo* first_hats = nullptr;
    for (const auto& s : sections_) {
        if (s.is_tombstone() || s.section_type != OMNI_SEC_HATS) continue;
        if (s.is_default()) return &s;
        if (!first_hats) first_hats = &s;
    }
    return first_hats;
}

std::vector<const OmniSectionInfo*> OmniFile::hats_sections() const {
    std::vector<const OmniSectionInfo*> out;
    for (const auto& s : sections_) {
        if (!s.is_tombstone() && s.section_type == OMNI_SEC_HATS) out.push_back(&s);
    }
    return out;
}

const OmniSectionInfo* OmniFile::default_npack_section() const {
    const OmniSectionInfo* first_npack = nullptr;
    for (const auto& s : sections_) {
        if (s.is_tombstone() || s.section_type != OMNI_SEC_NPACK) continue;
        if (s.is_default()) return &s;
        if (!first_npack) first_npack = &s;
    }
    return first_npack;
}

std::vector<const OmniSectionInfo*> OmniFile::npack_sections() const {
    std::vector<const OmniSectionInfo*> out;
    for (const auto& s : sections_) {
        if (!s.is_tombstone() && s.section_type == OMNI_SEC_NPACK) out.push_back(&s);
    }
    return out;
}

const OmniSectionInfo* OmniFile::default_nsock_section() const {
    const OmniSectionInfo* first_nsock = nullptr;
    for (const auto& s : sections_) {
        if (s.is_tombstone() || s.section_type != OMNI_SEC_NSOCK) continue;
        if (s.is_default()) return &s;
        if (!first_nsock) first_nsock = &s;
    }
    return first_nsock;
}

std::vector<const OmniSectionInfo*> OmniFile::nsock_sections() const {
    std::vector<const OmniSectionInfo*> out;
    for (const auto& s : sections_) {
        if (!s.is_tombstone() && s.section_type == OMNI_SEC_NSOCK) out.push_back(&s);
    }
    return out;
}

int OmniFile::verify_section_sha256(const OmniSectionInfo& sec, std::string* err) const {
    if (fd_ < 0) return RAD_E_STATE;
    Sha256 sha;
    std::vector<uint8_t> buf(std::min<size_t>((size_t)sec.size, kStreamChunkBytes));
    uint64_t rem = sec.size;
    uint64_t pos = sec.offset;
    while (rem > 0) {
        const size_t n = (size_t)std::min<uint64_t>(rem, buf.size());
        RAD_TRY(pread_exact(fd_, buf.data(), n, pos, path_, err));
        sha.update(buf.data(), n);
        pos += n;
        rem -= n;
    }
    const auto actual = sha.finish();
    if (std::memcmp(actual.data(), sec.sha256, 32) != 0) {
        if (err) *err = path_ + ": OMNI section '" + sec.name + "' SHA-256 mismatch (expected " +
                        sha256_to_hex(sec.sha256) + ", got " + sha256_to_hex(actual.data()) + ")";
        return RAD_E_FORMAT;
    }
    return RAD_OK;
}

int OmniFile::read_section_bytes(const OmniSectionInfo& sec, std::vector<uint8_t>* out,
                                 bool verify_sha256, std::string* err) const {
    if (!out || fd_ < 0) return RAD_E_INVAL;
    out->resize((size_t)sec.size);
    if (sec.size > 0)
        RAD_TRY(pread_exact(fd_, out->data(), (size_t)sec.size, sec.offset, path_, err));
    if (verify_sha256) {
        const auto actual = sha256_bytes(out->data(), out->size());
        if (std::memcmp(actual.data(), sec.sha256, 32) != 0) {
            if (err) *err = path_ + ": OMNI section '" + sec.name + "' SHA-256 mismatch";
            return RAD_E_FORMAT;
        }
    }
    return RAD_OK;
}

/* ================================================================== writer / mutators */

int omni_pack(const OmniPackOptions& opts, std::string* err) {
    auto fail = [&](int code, const std::string& why) {
        if (err) *err = "omni_pack: " + why;
        return code;
    };
    if (opts.out_path.empty()) return fail(RAD_E_INVAL, "output path is empty");
    if (opts.artifact_version < 1) return fail(RAD_E_INVAL, "artifact_version must be >= 1");
    const uint32_t align = opts.section_align ? opts.section_align : OMNI_SECTION_ALIGN;
    if (align < OMNI_SECTION_ALIGN || (align & (align - 1u)) != 0)
        return fail(RAD_E_INVAL, "section_align must be a power of two >= 4096");

    const int fd = ::open(opts.out_path.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd < 0)
        return fail(RAD_E_IO, opts.out_path + ": cannot create (" + std::strerror(errno) + ")");

    /* Reserve 4 KiB (or section_align) preamble for OmniHeader + zero pad. */
    uint64_t cur = align;
    if (write_zeros_at(fd, 0, cur, opts.out_path, err) != RAD_OK) {
        ::close(fd);
        return RAD_E_IO;
    }

    std::vector<OmniSectionInfo> sections;
    uint64_t weights_off = 0, weights_size = 0;

    if (!opts.weights_path.empty()) {
        OmniSectionInfo ws{};
        const int rc = stream_file_into_section(
            fd, opts.out_path, &cur, opts.weights_path, OMNI_SEC_WEIGHTS,
            opts.weights_name.empty() ? "weights" : opts.weights_name,
            OMNI_SEC_FLAG_DEFAULT, opts.artifact_version, /*generation=*/1, align, &ws, err);
        if (rc != RAD_OK) { ::close(fd); return rc; }
        weights_off  = ws.offset;
        weights_size = ws.size;
        sections.push_back(std::move(ws));
    }

    Json hats_profiles = Json::object();
    bool any_default_hats = false;
    for (const auto& h : opts.hats) if (h.is_default) any_default_hats = true;

    for (size_t i = 0; i < opts.hats.size(); ++i) {
        const auto& hi = opts.hats[i];
        std::vector<uint8_t> hbytes;
        if (read_whole_file(hi.path, &hbytes, err) != RAD_OK) { ::close(fd); return RAD_E_IO; }
        HatsFile hf;
        if (hf.open_memory(hbytes.data(), hbytes.size(), hi.path, /*verify_sha256=*/true,
                           /*check_finite=*/true, err) != RAD_OK) {
            ::close(fd);
            return RAD_E_FORMAT;
        }
        const std::string hname = hi.name.empty() ? "default" : hi.name;
        const bool is_def = hi.is_default || (!any_default_hats && i == 0);
        OmniSectionInfo hs{};
        const int rc = write_bytes_section(
            fd, opts.out_path, &cur, hbytes.data(), hbytes.size(), OMNI_SEC_HATS, hname,
            is_def ? OMNI_SEC_FLAG_DEFAULT : 0u, hf.artifact_version(), /*generation=*/1,
            align, &hs, err);
        if (rc != RAD_OK) { ::close(fd); return rc; }
        hats_profiles[hname] = hats_profile_meta_json(hf, 1);
        sections.push_back(std::move(hs));
    }

    Json npack_profiles = Json::object();
    size_t default_npack_count = 0;
    for (const auto& np : opts.npacks) if (np.is_default) ++default_npack_count;
    if (default_npack_count > 1) {
        ::close(fd);
        return fail(RAD_E_INVAL, "multiple default NPACK inputs specified");
    }
    const bool any_default_npack = (default_npack_count > 0);
    for (size_t i = 0; i < opts.npacks.size(); ++i) {
        const auto& ni = opts.npacks[i];
        const std::string nname = ni.name.empty() ? "default" : ni.name;
        if (npack_profiles.contains(nname)) {
            ::close(fd);
            return fail(RAD_E_INVAL, "duplicate NPACK section name '" + nname + "'");
        }
        std::vector<uint8_t> nbytes;
        if (read_whole_file(ni.path, &nbytes, err) != RAD_OK) { ::close(fd); return RAD_E_IO; }
        NpackFile nf;
        if (nf.open_memory(nbytes.data(), nbytes.size(), ni.path, NpackKind::Npk1,
                           /*verify_sha256=*/true, /*check_finite=*/true, err) != RAD_OK) {
            ::close(fd);
            return RAD_E_FORMAT;
        }
        const bool is_def = ni.is_default || (!any_default_npack && i == 0);
        OmniSectionInfo ns{};
        const int rc = write_bytes_section(
            fd, opts.out_path, &cur, nbytes.data(), nbytes.size(), OMNI_SEC_NPACK, nname,
            is_def ? OMNI_SEC_FLAG_DEFAULT : 0u, nf.artifact_version(), /*generation=*/1,
            align, &ns, err);
        if (rc != RAD_OK) { ::close(fd); return rc; }
        Json pm = Json::object();
        pm["artifact_version"] = (int64_t)nf.artifact_version();
        pm["flags"]            = (int64_t)nf.flags();
        pm["content_sha256"]   = nf.sha256_hex();
        pm["generation"]       = 1;
        npack_profiles[nname]  = std::move(pm);
        sections.push_back(std::move(ns));
    }

    Json nsock_profiles = Json::object();
    size_t default_nsock_count = 0;
    for (const auto& ns_in : opts.nsocks) if (ns_in.is_default) ++default_nsock_count;
    if (default_nsock_count > 1) {
        ::close(fd);
        return fail(RAD_E_INVAL, "multiple default NSOCK inputs specified");
    }
    const bool any_default_nsock = (default_nsock_count > 0);
    for (size_t i = 0; i < opts.nsocks.size(); ++i) {
        const auto& ni = opts.nsocks[i];
        const std::string nname = ni.name.empty() ? "default" : ni.name;
        if (nsock_profiles.contains(nname)) {
            ::close(fd);
            return fail(RAD_E_INVAL, "duplicate NSOCK section name '" + nname + "'");
        }
        std::vector<uint8_t> nbytes;
        if (read_whole_file(ni.path, &nbytes, err) != RAD_OK) { ::close(fd); return RAD_E_IO; }
        NpackFile nf;
        if (nf.open_memory(nbytes.data(), nbytes.size(), ni.path, NpackKind::Nsk1,
                           /*verify_sha256=*/true, /*check_finite=*/true, err) != RAD_OK) {
            ::close(fd);
            return RAD_E_FORMAT;
        }
        const bool is_def = ni.is_default || (!any_default_nsock && i == 0);
        OmniSectionInfo ns{};
        const int rc = write_bytes_section(
            fd, opts.out_path, &cur, nbytes.data(), nbytes.size(), OMNI_SEC_NSOCK, nname,
            is_def ? OMNI_SEC_FLAG_DEFAULT : 0u, nf.artifact_version(), /*generation=*/1,
            align, &ns, err);
        if (rc != RAD_OK) { ::close(fd); return rc; }
        Json pm = Json::object();
        pm["artifact_version"] = (int64_t)nf.artifact_version();
        pm["flags"]            = (int64_t)nf.flags();
        pm["content_sha256"]   = nf.sha256_hex();
        pm["generation"]       = 1;
        nsock_profiles[nname]  = std::move(pm);
        sections.push_back(std::move(ns));
    }

    /* Build MANIFEST JSON section. */
    Json man = Json::object();
    man["format"]           = "omni";
    man["format_version"]   = "1.0";
    man["artifact_version"] = (int64_t)opts.artifact_version;
    if (!opts.artifact_semver.empty()) man["artifact_semver"] = opts.artifact_semver;
    if (!opts.model_name.empty())      man["model_name"]      = opts.model_name;
    if (!opts.arch_id.empty())         man["arch_id"]         = opts.arch_id;
    if (!opts.quant.empty())           man["quant"]           = opts.quant;
    if (opts.hardware.is_object() && !opts.hardware.empty()) man["hardware"] = opts.hardware;
    if (!hats_profiles.empty())        man["hats_profiles"]   = hats_profiles;
    if (!npack_profiles.empty())       man["npack_profiles"]  = npack_profiles;
    if (!nsock_profiles.empty())       man["nsock_profiles"]  = nsock_profiles;

    const std::string man_str = man.dump(2);
    OmniSectionInfo ms{};
    if (write_bytes_section(fd, opts.out_path, &cur, man_str.data(), man_str.size(),
                            OMNI_SEC_MANIFEST, "manifest", OMNI_SEC_FLAG_DEFAULT,
                            opts.artifact_version, /*generation=*/1, align, &ms, err) != RAD_OK) {
        ::close(fd);
        return RAD_E_IO;
    }
    sections.push_back(std::move(ms));

    /* Write 4 KiB-aligned section directory. */
    const uint64_t dir_off = align_up_u64(cur, align);
    if (write_zeros_at(fd, cur, dir_off, opts.out_path, err) != RAD_OK) {
        ::close(fd);
        return RAD_E_IO;
    }
    std::vector<OmniSectionEntry> raw_dir(sections.size());
    for (size_t i = 0; i < sections.size(); ++i) pack_section_entry(sections[i], &raw_dir[i]);
    const uint32_t dir_size = (uint32_t)(raw_dir.size() * sizeof(OmniSectionEntry));
    if (pwrite_exact(fd, raw_dir.data(), dir_size, dir_off, opts.out_path, err) != RAD_OK) {
        ::close(fd);
        return RAD_E_IO;
    }
    const uint64_t footer_off = dir_off + dir_size;

    /* Write 64 B Merkle-rooted OmniFooter. */
    OmniFooter ftr{};
    std::memcpy(ftr.footer_magic, OMNI_FOOTER_MAGIC_STR, 8);
    ftr.format_major     = OMNI_FORMAT_MAJOR_V1;
    ftr.format_minor     = OMNI_FORMAT_MINOR_V0;
    ftr.artifact_version = opts.artifact_version;
    ftr.directory_offset = dir_off;
    ftr.directory_size   = dir_size;
    ftr.section_count    = (uint32_t)raw_dir.size();
    const auto merkle = compute_footer_merkle(ftr, raw_dir.data(), dir_size);
    std::memcpy(ftr.directory_sha256, merkle.data(), 32);
    if (pwrite_exact(fd, &ftr, sizeof(OmniFooter), footer_off, opts.out_path, err) != RAD_OK) {
        ::close(fd);
        return RAD_E_IO;
    }

    /* Write 64 B OmniHeader with IEEE CRC32 at offset 0. */
    OmniHeader hdr{};
    std::memcpy(hdr.magic, OMNI_MAGIC_STR, 8);
    hdr.format_major         = OMNI_FORMAT_MAJOR_V1;
    hdr.format_minor         = OMNI_FORMAT_MINOR_V0;
    hdr.artifact_version     = opts.artifact_version;
    hdr.flags                = compute_header_flags(sections);
    hdr.section_align        = align;
    hdr.created_epoch        = (uint64_t)std::time(nullptr);
    hdr.weights_offset       = weights_off;
    hdr.weights_size         = weights_size;
    hdr.latest_footer_offset = footer_off;
    hdr.header_crc32         = compute_header_crc32(hdr);
    hdr.reserved             = 0;
    if (pwrite_exact(fd, &hdr, sizeof(OmniHeader), 0, opts.out_path, err) != RAD_OK) {
        ::close(fd);
        return RAD_E_IO;
    }

    ::close(fd);
    return RAD_OK;
}

int omni_cvec_add(const std::string& omni_path, const std::string& hats_path,
                  const std::string& name, bool set_default, const std::string& out_path,
                  uint32_t new_version, std::string* err) {
    /* 1. Validate existing .omni index and incoming .hats bundle. */
    OmniFile orig;
    RAD_TRY(orig.open(omni_path, /*verify_all_sections=*/false, err));

    std::vector<uint8_t> hbytes;
    RAD_TRY(read_whole_file(hats_path, &hbytes, err));
    HatsFile hf;
    RAD_TRY(hf.open_memory(hbytes.data(), hbytes.size(), hats_path, /*verify_sha256=*/true,
                           /*check_finite=*/true, err));

    const std::string sec_name = name.empty() ? "default" : name;
    const uint32_t align = orig.header().section_align;
    const uint32_t target_ver = (new_version >= 1) ? new_version : (orig.artifact_version() + 1u);
    uint64_t max_gen = 1;
    for (const auto& s : orig.sections()) max_gen = std::max(max_gen, s.generation);
    const uint64_t next_gen = max_gen + 1ull;

    std::string target_path = out_path.empty() ? omni_path : out_path;
    const bool in_place = (target_path == omni_path);

    /* Copy existing bytes verbatim if writing to a new sibling path (e.g. model-v1.omni -> model-v2.omni). */
    if (!in_place) {
        const int src_fd = ::open(omni_path.c_str(), O_RDONLY | O_CLOEXEC);
        if (src_fd < 0) {
            if (err) *err = omni_path + ": cannot open (" + std::strerror(errno) + ")";
            return RAD_E_IO;
        }
        const int dst_fd = ::open(target_path.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
        if (dst_fd < 0) {
            ::close(src_fd);
            if (err) *err = target_path + ": cannot create (" + std::strerror(errno) + ")";
            return RAD_E_IO;
        }
        std::vector<uint8_t> buf(kStreamChunkBytes);
        uint64_t pos = 0;
        for (;;) {
            const ssize_t n = ::read(src_fd, buf.data(), buf.size());
            if (n < 0) {
                if (errno == EINTR) continue;
                ::close(src_fd); ::close(dst_fd);
                if (err) *err = omni_path + ": read failed";
                return RAD_E_IO;
            }
            if (n == 0) break;
            if (pwrite_exact(dst_fd, buf.data(), (size_t)n, pos, target_path, err) != RAD_OK) {
                ::close(src_fd); ::close(dst_fd);
                return RAD_E_IO;
            }
            pos += (uint64_t)n;
        }
        ::close(src_fd);
        ::close(dst_fd);
    }

    /* 2. Append-only update: ZERO weight bytes touched at offset 4096! */
    const int fd = ::open(target_path.c_str(), O_RDWR | O_CLOEXEC);
    if (fd < 0) {
        if (err) *err = target_path + ": cannot open rw (" + std::strerror(errno) + ")";
        return RAD_E_IO;
    }
    uint64_t cur = orig.file_size();
    OmniHeader hdr = orig.header();

    /* Keep all existing sections except old MANIFEST and any HATS with the same name. */
    std::vector<OmniSectionInfo> next_sections;
    bool had_other_default_hats = false;
    for (const auto& s : orig.sections()) {
        if (s.section_type == OMNI_SEC_MANIFEST) continue;
        if (s.section_type == OMNI_SEC_HATS && s.name == sec_name) continue;
        OmniSectionInfo copy = s;
        if (copy.section_type == OMNI_SEC_HATS) {
            if (set_default) copy.flags &= ~OMNI_SEC_FLAG_DEFAULT;
            else if (copy.is_default()) had_other_default_hats = true;
        }
        next_sections.push_back(std::move(copy));
    }

    const bool make_default = set_default || !had_other_default_hats;
    OmniSectionInfo new_hats{};
    if (write_bytes_section(fd, target_path, &cur, hbytes.data(), hbytes.size(),
                            OMNI_SEC_HATS, sec_name,
                            make_default ? OMNI_SEC_FLAG_DEFAULT : 0u,
                            hf.artifact_version(), next_gen, align, &new_hats, err) != RAD_OK) {
        ::close(fd);
        return RAD_E_IO;
    }
    next_sections.push_back(std::move(new_hats));

    /* Update MANIFEST JSON with bumped artifact_version & hats_profiles. */
    Json man = orig.manifest().is_object() ? orig.manifest() : Json::object();
    man["format"]           = "omni";
    man["format_version"]   = "1.0";
    man["artifact_version"] = (int64_t)target_ver;
    if (!man.contains("hats_profiles") || !man["hats_profiles"].is_object())
        man["hats_profiles"] = Json::object();
    man["hats_profiles"][sec_name] = hats_profile_meta_json(hf, next_gen);

    const std::string man_str = man.dump(2);
    OmniSectionInfo new_man{};
    if (write_bytes_section(fd, target_path, &cur, man_str.data(), man_str.size(),
                            OMNI_SEC_MANIFEST, "manifest", OMNI_SEC_FLAG_DEFAULT,
                            target_ver, next_gen, align, &new_man, err) != RAD_OK) {
        ::close(fd);
        return RAD_E_IO;
    }
    next_sections.push_back(std::move(new_man));

    /* Write new 4 KiB-aligned directory + new Merkle footer at EOF. */
    const uint64_t dir_off = align_up_u64(cur, align);
    if (write_zeros_at(fd, cur, dir_off, target_path, err) != RAD_OK) {
        ::close(fd);
        return RAD_E_IO;
    }
    std::vector<OmniSectionEntry> raw_dir(next_sections.size());
    for (size_t i = 0; i < next_sections.size(); ++i)
        pack_section_entry(next_sections[i], &raw_dir[i]);
    const uint32_t dir_size = (uint32_t)(raw_dir.size() * sizeof(OmniSectionEntry));
    if (pwrite_exact(fd, raw_dir.data(), dir_size, dir_off, target_path, err) != RAD_OK) {
        ::close(fd);
        return RAD_E_IO;
    }
    const uint64_t footer_off = dir_off + dir_size;

    OmniFooter ftr{};
    std::memcpy(ftr.footer_magic, OMNI_FOOTER_MAGIC_STR, 8);
    ftr.format_major     = OMNI_FORMAT_MAJOR_V1;
    ftr.format_minor     = OMNI_FORMAT_MINOR_V0;
    ftr.artifact_version = target_ver;
    ftr.directory_offset = dir_off;
    ftr.directory_size   = dir_size;
    ftr.section_count    = (uint32_t)raw_dir.size();
    const auto merkle = compute_footer_merkle(ftr, raw_dir.data(), dir_size);
    std::memcpy(ftr.directory_sha256, merkle.data(), 32);
    if (pwrite_exact(fd, &ftr, sizeof(OmniFooter), footer_off, target_path, err) != RAD_OK) {
        ::close(fd);
        return RAD_E_IO;
    }

    /* Update 64 B header at offset 0 (preserving weights_offset / weights_size). */
    hdr.artifact_version     = target_ver;
    hdr.flags                = compute_header_flags(next_sections);
    hdr.latest_footer_offset = footer_off;
    hdr.header_crc32         = compute_header_crc32(hdr);
    if (pwrite_exact(fd, &hdr, sizeof(OmniHeader), 0, target_path, err) != RAD_OK) {
        ::close(fd);
        return RAD_E_IO;
    }
    ::close(fd);
    return RAD_OK;
}

int omni_cvec_remove(const std::string& omni_path, const std::string& name,
                     const std::string& out_path, uint32_t new_version, std::string* err) {
    if (name.empty()) {
        if (err) *err = "omni_cvec_remove: profile name is required";
        return RAD_E_INVAL;
    }
    OmniFile orig;
    RAD_TRY(orig.open(omni_path, /*verify_all_sections=*/false, err));

    bool found = false;
    for (const auto& s : orig.sections()) {
        if (!s.is_tombstone() && s.section_type == OMNI_SEC_HATS && s.name == name) {
            found = true;
            break;
        }
    }
    if (!found) {
        if (err) *err = omni_path + ": no embedded HATS section named '" + name + "'";
        return RAD_E_NOTFOUND;
    }

    const uint32_t align = orig.header().section_align;
    const uint32_t target_ver = (new_version >= 1) ? new_version : (orig.artifact_version() + 1u);
    uint64_t max_gen = 1;
    for (const auto& s : orig.sections()) max_gen = std::max(max_gen, s.generation);
    const uint64_t next_gen = max_gen + 1ull;

    std::string target_path = out_path.empty() ? omni_path : out_path;
    const bool in_place = (target_path == omni_path);

    if (!in_place) {
        const int src_fd = ::open(omni_path.c_str(), O_RDONLY | O_CLOEXEC);
        if (src_fd < 0) {
            if (err) *err = omni_path + ": cannot open (" + std::strerror(errno) + ")";
            return RAD_E_IO;
        }
        const int dst_fd = ::open(target_path.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
        if (dst_fd < 0) {
            ::close(src_fd);
            if (err) *err = target_path + ": cannot create (" + std::strerror(errno) + ")";
            return RAD_E_IO;
        }
        std::vector<uint8_t> buf(kStreamChunkBytes);
        uint64_t pos = 0;
        for (;;) {
            const ssize_t n = ::read(src_fd, buf.data(), buf.size());
            if (n < 0) {
                if (errno == EINTR) continue;
                ::close(src_fd); ::close(dst_fd);
                if (err) *err = omni_path + ": read failed";
                return RAD_E_IO;
            }
            if (n == 0) break;
            if (pwrite_exact(dst_fd, buf.data(), (size_t)n, pos, target_path, err) != RAD_OK) {
                ::close(src_fd); ::close(dst_fd);
                return RAD_E_IO;
            }
            pos += (uint64_t)n;
        }
        ::close(src_fd);
        ::close(dst_fd);
    }

    const int fd = ::open(target_path.c_str(), O_RDWR | O_CLOEXEC);
    if (fd < 0) {
        if (err) *err = target_path + ": cannot open rw (" + std::strerror(errno) + ")";
        return RAD_E_IO;
    }
    uint64_t cur = orig.file_size();
    OmniHeader hdr = orig.header();

    std::vector<OmniSectionInfo> next_sections;
    bool has_default_hats = false;
    int first_hats_idx = -1;
    int auto_hats_idx = -1;
    for (const auto& s : orig.sections()) {
        if (s.section_type == OMNI_SEC_MANIFEST) continue;
        if (s.section_type == OMNI_SEC_HATS && s.name == name) continue;
        if (s.section_type == OMNI_SEC_HATS && !s.is_tombstone()) {
            if (s.is_default()) has_default_hats = true;
            if (first_hats_idx < 0) first_hats_idx = (int)next_sections.size();
            if (s.name == "auto" && auto_hats_idx < 0) auto_hats_idx = (int)next_sections.size();
        }
        next_sections.push_back(s);
    }
    if (!has_default_hats && first_hats_idx >= 0) {
        const int promote_idx = auto_hats_idx >= 0 ? auto_hats_idx : first_hats_idx;
        next_sections[(size_t)promote_idx].flags |= OMNI_SEC_FLAG_DEFAULT;
    }

    Json man = orig.manifest().is_object() ? orig.manifest() : Json::object();
    man["format"]           = "omni";
    man["format_version"]   = "1.0";
    man["artifact_version"] = (int64_t)target_ver;
    if (man.contains("hats_profiles") && man["hats_profiles"].is_object()) {
        man["hats_profiles"].erase(name);
    }

    const std::string man_str = man.dump(2);
    OmniSectionInfo new_man{};
    if (write_bytes_section(fd, target_path, &cur, man_str.data(), man_str.size(),
                            OMNI_SEC_MANIFEST, "manifest", OMNI_SEC_FLAG_DEFAULT,
                            target_ver, next_gen, align, &new_man, err) != RAD_OK) {
        ::close(fd);
        return RAD_E_IO;
    }
    next_sections.push_back(std::move(new_man));

    const uint64_t dir_off = align_up_u64(cur, align);
    if (write_zeros_at(fd, cur, dir_off, target_path, err) != RAD_OK) {
        ::close(fd);
        return RAD_E_IO;
    }
    std::vector<OmniSectionEntry> raw_dir(next_sections.size());
    for (size_t i = 0; i < next_sections.size(); ++i)
        pack_section_entry(next_sections[i], &raw_dir[i]);
    const uint32_t dir_size = (uint32_t)(raw_dir.size() * sizeof(OmniSectionEntry));
    if (pwrite_exact(fd, raw_dir.data(), dir_size, dir_off, target_path, err) != RAD_OK) {
        ::close(fd);
        return RAD_E_IO;
    }
    const uint64_t footer_off = dir_off + dir_size;

    OmniFooter ftr{};
    std::memcpy(ftr.footer_magic, OMNI_FOOTER_MAGIC_STR, 8);
    ftr.format_major     = OMNI_FORMAT_MAJOR_V1;
    ftr.format_minor     = OMNI_FORMAT_MINOR_V0;
    ftr.artifact_version = target_ver;
    ftr.directory_offset = dir_off;
    ftr.directory_size   = dir_size;
    ftr.section_count    = (uint32_t)raw_dir.size();
    const auto merkle = compute_footer_merkle(ftr, raw_dir.data(), dir_size);
    std::memcpy(ftr.directory_sha256, merkle.data(), 32);
    if (pwrite_exact(fd, &ftr, sizeof(OmniFooter), footer_off, target_path, err) != RAD_OK) {
        ::close(fd);
        return RAD_E_IO;
    }

    hdr.artifact_version     = target_ver;
    hdr.flags                = compute_header_flags(next_sections);
    hdr.latest_footer_offset = footer_off;
    hdr.header_crc32         = compute_header_crc32(hdr);
    if (pwrite_exact(fd, &hdr, sizeof(OmniHeader), 0, target_path, err) != RAD_OK) {
        ::close(fd);
        return RAD_E_IO;
    }
    ::close(fd);
    return RAD_OK;
}

int omni_cvec_extract(const std::string& omni_path, const std::string& name,
                      const std::string& out_path, std::string* err) {
    OmniFile of;
    RAD_TRY(of.open(omni_path, /*verify_all_sections=*/false, err));
    const OmniSectionInfo* sec = name.empty()
        ? of.default_hats_section()
        : of.find_section(OMNI_SEC_HATS, name);
    if (!sec) {
        if (err) *err = omni_path + ": no embedded HATS section" +
                        (name.empty() ? "" : (" named '" + name + "'"));
        return RAD_E_NOTFOUND;
    }
    std::vector<uint8_t> bytes;
    RAD_TRY(of.read_section_bytes(*sec, &bytes, /*verify_sha256=*/true, err));
    HatsFile hf;
    RAD_TRY(hf.open_memory(bytes.data(), bytes.size(), sec->name, /*verify_sha256=*/true,
                           /*check_finite=*/true, err));

    const int fd = ::open(out_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd < 0) {
        if (err) *err = out_path + ": cannot create (" + std::strerror(errno) + ")";
        return RAD_E_IO;
    }
    const int rc = pwrite_exact(fd, bytes.data(), bytes.size(), 0, out_path, err);
    ::close(fd);
    return rc;
}

}  /* namespace rad */
