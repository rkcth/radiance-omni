/* npack.cpp -- Native C++ zero-copy reader and writer for .npack (NPK1) and .nsock (NSK1) bundles.
 *
 * OMNI-ONLY — DO NOT UPSTREAM
 */
#include "npack.h"
#include "crypto_hash.h"
#include "omni.h"
#include "rad_plugin.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_set>

static_assert(std::endian::native == std::endian::little,
              "NPK1/NSK1 wire format requires a little-endian host");

namespace rad {
namespace {

bool align_up_u64_checked(uint64_t x, uint64_t a, uint64_t* out) {
    if (a == 0 || (a & (a - 1ull)) != 0) return false;
    uint64_t added = 0;
    if (__builtin_add_overflow(x, a - 1ull, &added)) return false;
    *out = added & ~(a - 1ull);
    return true;
}

/* Strict RFC 3629 UTF-8 validation (also rejects embedded NUL bytes). */
bool is_valid_utf8_no_nul(const uint8_t* s, size_t n) {
    size_t i = 0;
    while (i < n) {
        const uint8_t c = s[i];
        if (c == 0x00u) return false;
        if (c < 0x80u) {
            ++i;
            continue;
        }
        if ((c & 0xE0u) == 0xC0u) {
            if (i + 1 >= n) return false;
            const uint8_t c1 = s[i + 1];
            if ((c1 & 0xC0u) != 0x80u) return false;
            const uint32_t cp = ((uint32_t)(c & 0x1Fu) << 6) | (uint32_t)(c1 & 0x3Fu);
            if (cp < 0x80u) return false; /* overlong */
            i += 2;
        } else if ((c & 0xF0u) == 0xE0u) {
            if (i + 2 >= n) return false;
            const uint8_t c1 = s[i + 1], c2 = s[i + 2];
            if ((c1 & 0xC0u) != 0x80u || (c2 & 0xC0u) != 0x80u) return false;
            const uint32_t cp = ((uint32_t)(c & 0x0Fu) << 12) |
                                ((uint32_t)(c1 & 0x3Fu) << 6) |
                                (uint32_t)(c2 & 0x3Fu);
            if (cp < 0x800u || (cp >= 0xD800u && cp <= 0xDFFFu)) return false;
            i += 3;
        } else if ((c & 0xF8u) == 0xF0u) {
            if (i + 3 >= n) return false;
            const uint8_t c1 = s[i + 1], c2 = s[i + 2], c3 = s[i + 3];
            if ((c1 & 0xC0u) != 0x80u || (c2 & 0xC0u) != 0x80u || (c3 & 0xC0u) != 0x80u)
                return false;
            const uint32_t cp = ((uint32_t)(c & 0x07u) << 18) |
                                ((uint32_t)(c1 & 0x3Fu) << 12) |
                                ((uint32_t)(c2 & 0x3Fu) << 6) |
                                (uint32_t)(c3 & 0x3Fu);
            if (cp < 0x10000u || cp > 0x10FFFFu) return false;
            i += 4;
        } else {
            return false;
        }
    }
    return true;
}

bool check_tensor_finite(const uint8_t* ptr, uint64_t numel, uint32_t dtype,
                         const std::string& label, const std::string& tname,
                         std::string* err) {
    auto fail = [&](const std::string& msg) {
        if (err) *err = label + ": " + msg;
        return false;
    };
    if (dtype == NPK_DTYPE_F32) {
        for (uint64_t i = 0; i < numel; ++i) {
            float v = 0.0f;
            std::memcpy(&v, ptr + i * 4ull, sizeof(float));
            if (!std::isfinite(v))
                return fail("non-finite F32 value detected in NPACK tensor '" + tname + "'");
        }
    } else if (dtype == NPK_DTYPE_F16) {
        for (uint64_t i = 0; i < numel; ++i) {
            uint16_t h = 0;
            std::memcpy(&h, ptr + i * 2ull, sizeof(uint16_t));
            if ((h & 0x7C00u) == 0x7C00u)
                return fail("non-finite F16 value detected in NPACK tensor '" + tname + "'");
        }
    } else if (dtype == NPK_DTYPE_BF16) {
        for (uint64_t i = 0; i < numel; ++i) {
            uint16_t b = 0;
            std::memcpy(&b, ptr + i * 2ull, sizeof(uint16_t));
            if ((b & 0x7F80u) == 0x7F80u)
                return fail("non-finite BF16 value detected in NPACK tensor '" + tname + "'");
        }
    }
    return true;
}

bool is_valid_ascii_name(const char* name, size_t nlen) {
    if (nlen == 0 || nlen > 63) return false;
    for (size_t i = 0; i < nlen; ++i) {
        const unsigned char c = static_cast<unsigned char>(name[i]);
        if (c < 0x20u || c > 0x7Eu) return false;
    }
    return true;
}

bool is_float_dtype(uint32_t dt) {
    return dt == NPK_DTYPE_F32 || dt == NPK_DTYPE_F16 || dt == NPK_DTYPE_BF16;
}

}  /* namespace */

bool npack_is_npk1_magic(const void* data, size_t size) {
    return data != nullptr && size >= 8 &&
           std::memcmp(data, NPACK_MAGIC_STR, 8) == 0;
}

bool npack_is_nsk1_magic(const void* data, size_t size) {
    return data != nullptr && size >= 8 &&
           std::memcmp(data, NSOCK_MAGIC_STR, 8) == 0;
}

bool npack_is_magic(const void* data, size_t size) {
    return npack_is_npk1_magic(data, size) || npack_is_nsk1_magic(data, size);
}

bool npack_file_is_magic(const std::string& path) {
    if (path.empty()) return false;
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    uint8_t buf[8] = {};
    const ssize_t n = ::read(fd, buf, sizeof(buf));
    ::close(fd);
    return n == 8 && npack_is_magic(buf, 8);
}

const char* npack_kind_name(NpackKind kind) {
    switch (kind) {
        case NpackKind::Npk1: return "NPK1";
        case NpackKind::Nsk1: return "NSK1";
        case NpackKind::Any:
        default:              return "ANY";
    }
}

const char* npack_dtype_name(uint32_t dtype) {
    switch (dtype) {
        case NPK_DTYPE_F32:  return "f32";
        case NPK_DTYPE_F16:  return "f16";
        case NPK_DTYPE_BF16: return "bf16";
        case NPK_DTYPE_I32:  return "i32";
        case NPK_DTYPE_I64:  return "i64";
        case NPK_DTYPE_U64:  return "u64";
        case NPK_DTYPE_U8:   return "u8";
        default:             return "unknown";
    }
}

size_t npack_dtype_itemsize(uint32_t dtype) {
    switch (dtype) {
        case NPK_DTYPE_F32:  return 4;
        case NPK_DTYPE_F16:  return 2;
        case NPK_DTYPE_BF16: return 2;
        case NPK_DTYPE_I32:  return 4;
        case NPK_DTYPE_I64:  return 8;
        case NPK_DTYPE_U64:  return 8;
        case NPK_DTYPE_U8:   return 1;
        default:             return 0;
    }
}

float npack_f16_to_f32(uint16_t h) { return rad_f16_to_f32(h); }

float npack_bf16_to_f32(uint16_t b) { return rad_bf16_to_f32(b); }

NpackFile::~NpackFile() { close(); }

void NpackFile::close() {
    if (mmapped_ && base_) {
        ::munmap(const_cast<uint8_t*>(base_), size_);
    }
    if (fd_ >= 0) {
        ::close(fd_);
    }
    base_    = nullptr;
    size_    = 0;
    mmapped_ = false;
    fd_      = -1;
    owned_.clear();
    label_.clear();
    kind_ = NpackKind::Any;
    hdr_  = NpackHeader{};
    ftr_  = NpackFooter{};
    manifest_text_.clear();
    manifest_ = Json{};
    meta_     = NpackManifestInfo{};
    tensors_.clear();
    by_name_.clear();
}

int NpackFile::open(const std::string& path, NpackKind expected_kind,
                    bool verify_sha256, bool check_finite, std::string* err) {
    close();
    if (path.empty()) {
        if (err) *err = "empty .npack/.nsock path";
        return RAD_E_INVAL;
    }
    label_ = path;
    fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd_ < 0) {
        if (err) *err = path + ": cannot open (" + std::strerror(errno) + ")";
        return RAD_E_IO;
    }
    struct stat st{};
    if (::fstat(fd_, &st) != 0 || !S_ISREG(st.st_mode)) {
        if (err) *err = path + ": not a regular file";
        close();
        return RAD_E_IO;
    }
    if (st.st_size < (off_t)(sizeof(NpackHeader) + sizeof(NpackFooter))) {
        if (err) *err = path + ": file too small to be an NPK1/NSK1 bundle";
        close();
        return RAD_E_FORMAT;
    }
    if ((uint64_t)st.st_size > (uint64_t)std::numeric_limits<size_t>::max()) {
        if (err) *err = path + ": file too large to mmap on this platform";
        close();
        return RAD_E_FORMAT;
    }
    size_ = (size_t)st.st_size;
    void* m = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (m == MAP_FAILED) {
        if (err) *err = path + ": mmap failed (" + std::strerror(errno) + ")";
        close();
        return RAD_E_IO;
    }
    base_    = static_cast<const uint8_t*>(m);
    mmapped_ = true;
    const int rc = parse_and_validate(expected_kind, verify_sha256, check_finite, err);
    if (rc != RAD_OK) close();
    return rc;
}

int NpackFile::open_memory(const uint8_t* data, size_t size, const std::string& label,
                           NpackKind expected_kind, bool verify_sha256, bool check_finite,
                           std::string* err) {
    close();
    if (!data || size < sizeof(NpackHeader) + sizeof(NpackFooter)) {
        if (err) *err = label + ": NPACK buffer too small";
        return RAD_E_FORMAT;
    }
    label_   = label;
    base_    = data;
    size_    = size;
    mmapped_ = false;
    const int rc = parse_and_validate(expected_kind, verify_sha256, check_finite, err);
    if (rc != RAD_OK) close();
    return rc;
}

int NpackFile::open_owned(std::vector<uint8_t> bytes, const std::string& label,
                          NpackKind expected_kind, bool verify_sha256, bool check_finite,
                          std::string* err) {
    close();
    if (bytes.size() < sizeof(NpackHeader) + sizeof(NpackFooter)) {
        if (err) *err = label + ": NPACK buffer too small";
        return RAD_E_FORMAT;
    }
    label_   = label;
    owned_   = std::move(bytes);
    base_    = owned_.data();
    size_    = owned_.size();
    mmapped_ = false;
    const int rc = parse_and_validate(expected_kind, verify_sha256, check_finite, err);
    if (rc != RAD_OK) close();
    return rc;
}

int NpackFile::parse_and_validate(NpackKind expected_kind, bool verify_sha256,
                                  bool check_finite, std::string* err) {
    auto fail = [&](int code, const std::string& why) {
        if (err) *err = label_ + ": " + why;
        return code;
    };

    if (!base_ || size_ < sizeof(NpackHeader) + sizeof(NpackFooter))
        return fail(RAD_E_FORMAT, "NPACK buffer shorter than header+footer (128 B)");
    if ((size_ % NPACK_TENSOR_ALIGN) != 0)
        return fail(RAD_E_FORMAT, "NPACK total size " + std::to_string(size_) +
                                  " is not 64-byte aligned");

    std::memcpy(&hdr_, base_, sizeof(NpackHeader));

    const char* exp_fmagic = nullptr;
    if (npack_is_npk1_magic(hdr_.magic, sizeof(hdr_.magic))) {
        kind_      = NpackKind::Npk1;
        exp_fmagic = NPACK_FOOTER_MAGIC_STR;
        if ((hdr_.flags & NPK_FLAG_IS_SOCKET) != 0)
            return fail(RAD_E_FORMAT, "NPK1 container illegally sets NPK_FLAG_IS_SOCKET");
    } else if (npack_is_nsk1_magic(hdr_.magic, sizeof(hdr_.magic))) {
        kind_      = NpackKind::Nsk1;
        exp_fmagic = NSOCK_FOOTER_MAGIC_STR;
        if ((hdr_.flags & NPK_FLAG_IS_SOCKET) == 0)
            return fail(RAD_E_FORMAT, "NSK1 container missing mandatory NPK_FLAG_IS_SOCKET flag");
    } else {
        return fail(RAD_E_FORMAT, "invalid NPK1/NSK1 magic");
    }

    if (expected_kind != NpackKind::Any && kind_ != expected_kind) {
        return fail(RAD_E_FORMAT, std::string("expected ") + npack_kind_name(expected_kind) +
                                  " container, got " + npack_kind_name(kind_));
    }
    if (hdr_.format_major != NPACK_FORMAT_MAJOR_V1) {
        return fail(RAD_E_UNSUPPORTED, "unsupported NPACK format major version " +
                                       std::to_string(hdr_.format_major));
    }
    if (hdr_.format_minor > NPACK_FORMAT_MINOR_V1) {
        return fail(RAD_E_UNSUPPORTED, "unsupported NPACK format minor version " +
                                       std::to_string(hdr_.format_minor));
    }
    if ((hdr_.flags & ~NPK_FLAG_KNOWN_MASK) != 0) {
        return fail(RAD_E_UNSUPPORTED, "unsupported unknown NPACK header flag bits");
    }
    if (hdr_.artifact_version < 1)
        return fail(RAD_E_FORMAT, "invalid artifact_version 0 (must be >= 1)");
    if (hdr_.total_size != (uint64_t)size_) {
        return fail(RAD_E_FORMAT, "header total_size (" + std::to_string(hdr_.total_size) +
                                  ") != actual size (" + std::to_string(size_) + ")");
    }

    const uint64_t footer_off = hdr_.total_size - sizeof(NpackFooter);
    std::memcpy(&ftr_, base_ + footer_off, sizeof(NpackFooter));
    if (std::memcmp(ftr_.footer_magic, exp_fmagic, 8) != 0)
        return fail(RAD_E_FORMAT, "invalid footer magic");
    if (ftr_.artifact_version != hdr_.artifact_version)
        return fail(RAD_E_FORMAT, "header/footer artifact_version mismatch");
    if (ftr_.flags != hdr_.flags)
        return fail(RAD_E_FORMAT, "header/footer flags mismatch");
    if (ftr_.total_size != hdr_.total_size)
        return fail(RAD_E_FORMAT, "header/footer total_size mismatch");
    if (ftr_.reserved != 0)
        return fail(RAD_E_FORMAT, "footer reserved field must be 0");

    if (verify_sha256) {
        const auto actual = sha256_bytes(base_, (size_t)footer_off);
        if (std::memcmp(actual.data(), ftr_.content_sha256, 32) != 0) {
            return fail(RAD_E_FORMAT,
                        "SHA-256 integrity mismatch: expected " +
                        sha256_to_hex(ftr_.content_sha256) + ", got " +
                        sha256_to_hex(actual.data()));
        }
    }

    /* Overflow-safe exact canonical layout checks (subtraction/checked arithmetic only). */
    if (hdr_.manifest_offset != sizeof(NpackHeader) || hdr_.manifest_size == 0)
        return fail(RAD_E_FORMAT, "invalid manifest offset/size");
    if (hdr_.tensor_table_offset < hdr_.manifest_offset ||
        hdr_.manifest_size > hdr_.tensor_table_offset - hdr_.manifest_offset)
        return fail(RAD_E_FORMAT, "manifest overlaps tensor descriptor table");
    uint64_t expected_table_off = 0;
    if (!align_up_u64_checked(hdr_.manifest_offset + hdr_.manifest_size, 8ull, &expected_table_off) ||
        hdr_.tensor_table_offset != expected_table_off)
        return fail(RAD_E_FORMAT, "tensor_table_offset does not match align_up(manifest_end, 8)");
    if (hdr_.tensor_table_offset > hdr_.data_offset)
        return fail(RAD_E_FORMAT, "tensor_table_offset > data_offset");
    if ((uint64_t)hdr_.tensor_count >
        (hdr_.data_offset - hdr_.tensor_table_offset) / sizeof(NpackTensorDesc))
        return fail(RAD_E_FORMAT, "tensor descriptor table overlaps data region");
    uint64_t expected_data_off = 0;
    const uint64_t table_bytes = (uint64_t)hdr_.tensor_count * sizeof(NpackTensorDesc);
    if (!align_up_u64_checked(hdr_.tensor_table_offset + table_bytes, NPACK_TENSOR_ALIGN,
                              &expected_data_off) ||
        hdr_.data_offset != expected_data_off)
        return fail(RAD_E_FORMAT, "data_offset does not match align_up(table_end, 64)");
    if (hdr_.data_offset > footer_off)
        return fail(RAD_E_FORMAT, "data_offset exceeds footer_offset");

    /* Strict UTF-8 JSON manifest validation. */
    const uint8_t* man_ptr = base_ + hdr_.manifest_offset;
    if (!is_valid_utf8_no_nul(man_ptr, (size_t)hdr_.manifest_size))
        return fail(RAD_E_FORMAT, "manifest contains invalid UTF-8 or embedded NUL byte");

    manifest_text_.assign(reinterpret_cast<const char*>(man_ptr), (size_t)hdr_.manifest_size);
    try {
        manifest_ = Json::parse(manifest_text_);
    } catch (const std::exception& e) {
        return fail(RAD_E_FORMAT, std::string("invalid UTF-8 JSON manifest: ") + e.what());
    }
    if (!manifest_.is_object())
        return fail(RAD_E_FORMAT, "manifest root must be a JSON object");

    RAD_TRY(parse_manifest_metadata(err));

    /* Validate tensor descriptor table and payloads. */
    tensors_.reserve(hdr_.tensor_count);
    by_name_.reserve((size_t)hdr_.tensor_count * 2u + 1u);
    struct Span { uint64_t lo, hi; size_t idx; };
    std::vector<Span> spans;
    spans.reserve(hdr_.tensor_count);

    for (uint32_t i = 0; i < hdr_.tensor_count; ++i) {
        NpackTensorDesc d{};
        std::memcpy(&d,
                    base_ + hdr_.tensor_table_offset + (uint64_t)i * sizeof(NpackTensorDesc),
                    sizeof(NpackTensorDesc));
        if (d.flags != 0) {
            return fail(RAD_E_UNSUPPORTED, "tensor[" + std::to_string(i) +
                                           "] has unsupported non-zero flags in v1");
        }
        if (d.reserved0 != 0) {
            return fail(RAD_E_FORMAT, "tensor[" + std::to_string(i) + "] reserved0 must be 0");
        }
        const void* nul = std::memchr(d.name, '\0', sizeof(d.name));
        if (!nul || nul == d.name) {
            return fail(RAD_E_FORMAT, "tensor[" + std::to_string(i) +
                                      "] has missing/empty NUL-terminated name");
        }
        const size_t nlen = (size_t)(static_cast<const char*>(nul) - d.name);
        for (size_t p = nlen + 1; p < sizeof(d.name); ++p) {
            if (d.name[p] != '\0') {
                return fail(RAD_E_FORMAT, "tensor[" + std::to_string(i) +
                                          "] name has non-NUL trailing padding bytes");
            }
        }
        if (!is_valid_ascii_name(d.name, nlen)) {
            return fail(RAD_E_FORMAT, "tensor[" + std::to_string(i) +
                                      "] name contains non-ASCII or control characters");
        }
        std::string tname(d.name, nlen);
        if (by_name_.count(tname))
            return fail(RAD_E_FORMAT, "duplicate tensor name '" + tname + "'");

        const size_t itemsize = npack_dtype_itemsize(d.dtype);
        if (itemsize == 0) {
            return fail(RAD_E_FORMAT, "unsupported dtype " + std::to_string(d.dtype) +
                                      " for tensor '" + tname + "'");
        }
        if (d.ndim < 1 || d.ndim > 4) {
            return fail(RAD_E_FORMAT, "invalid ndim " + std::to_string(d.ndim) +
                                      " for tensor '" + tname + "'");
        }

        uint64_t numel = 1;
        for (uint32_t k = 0; k < d.ndim; ++k) {
            if (d.shape[k] == 0)
                return fail(RAD_E_FORMAT, "zero dim in tensor '" + tname + "'");
            if (__builtin_mul_overflow(numel, d.shape[k], &numel))
                return fail(RAD_E_FORMAT, "shape overflow in tensor '" + tname + "'");
        }
        for (uint32_t k = d.ndim; k < 4; ++k) {
            if (d.shape[k] != 0)
                return fail(RAD_E_FORMAT, "non-zero unused dim in tensor '" + tname + "'");
        }

        uint64_t expected_bytes = 0;
        if (__builtin_mul_overflow(numel, (uint64_t)itemsize, &expected_bytes) ||
            expected_bytes != d.byte_size) {
            return fail(RAD_E_FORMAT, "tensor '" + tname + "' byte_size mismatch");
        }
        if ((d.data_offset % NPACK_TENSOR_ALIGN) != 0) {
            return fail(RAD_E_FORMAT, "tensor '" + tname + "' data_offset not 64-byte aligned");
        }
        if (d.data_offset < hdr_.data_offset || d.data_offset > footer_off ||
            d.byte_size > footer_off - d.data_offset) {
            return fail(RAD_E_FORMAT, "tensor '" + tname + "' payload out of bounds");
        }

        const uint8_t* ptr = base_ + d.data_offset;
        if (check_finite) {
            if (!check_tensor_finite(ptr, numel, d.dtype, label_, tname, err))
                return RAD_E_FORMAT;
        }

        NpackTensorView tv{};
        tv.name        = std::move(tname);
        tv.dtype       = d.dtype;
        tv.ndim        = d.ndim;
        tv.flags       = d.flags;
        for (int k = 0; k < 4; ++k) tv.shape[k] = d.shape[k];
        tv.data_offset = d.data_offset;
        tv.byte_size   = d.byte_size;
        tv.data        = ptr;

        const size_t idx = tensors_.size();
        by_name_.emplace(tv.name, idx);
        spans.push_back({d.data_offset, d.data_offset + d.byte_size, idx});
        tensors_.push_back(std::move(tv));
    }

    std::sort(spans.begin(), spans.end(), [](const Span& a, const Span& b) {
        return a.lo < b.lo;
    });
    for (size_t i = 1; i < spans.size(); ++i) {
        if (spans[i].lo < spans[i - 1].hi) {
            return fail(RAD_E_FORMAT, "overlapping tensors '" +
                                      tensors_[spans[i - 1].idx].name + "' and '" +
                                      tensors_[spans[i].idx].name + "'");
        }
    }

    return validate_tensor_semantics(err);
}

int NpackFile::parse_manifest_metadata(std::string* err) {
    auto fail = [&](const std::string& why) {
        if (err) *err = label_ + ": " + why;
        return RAD_E_FORMAT;
    };

    meta_ = NpackManifestInfo{};

    if (const auto it = manifest_.find("format"); it != manifest_.end()) {
        if (!it->is_string()) return fail("manifest.format must be a string");
        meta_.format = it->get<std::string>();
        const char* expected = npack_kind_name(kind_);
        if (meta_.format != expected) {
            return fail("manifest.format '" + meta_.format + "' disagrees with binary magic '" +
                        expected + "'");
        }
    }
    if (const auto it = manifest_.find("format_major"); it != manifest_.end()) {
        if (!it->is_number_integer() || it->get<int64_t>() != (int64_t)hdr_.format_major)
            return fail("manifest.format_major disagrees with binary header");
    }
    if (const auto it = manifest_.find("format_minor"); it != manifest_.end()) {
        if (!it->is_number_integer() || it->get<int64_t>() != (int64_t)hdr_.format_minor)
            return fail("manifest.format_minor disagrees with binary header");
    }
    if (const auto it = manifest_.find("artifact_version"); it != manifest_.end()) {
        if (!it->is_number_integer() || it->get<int64_t>() != (int64_t)hdr_.artifact_version)
            return fail("manifest.artifact_version disagrees with binary header");
    }

    if (const auto it = manifest_.find("model_arch_id"); it != manifest_.end()) {
        if (!it->is_string()) return fail("manifest.model_arch_id must be a string");
        meta_.model_arch_id = it->get<std::string>();
    }
    if (const auto it = manifest_.find("bus_anchor_sha256"); it != manifest_.end()) {
        if (!it->is_string()) return fail("manifest.bus_anchor_sha256 must be a string");
        meta_.bus_anchor_sha256 = it->get<std::string>();
    }
    if (const auto it = manifest_.find("weight_dtype"); it != manifest_.end()) {
        if (!it->is_string()) return fail("manifest.weight_dtype must be a string");
        meta_.weight_dtype = it->get<std::string>();
    }

    int64_t bus_dim_val = 0;
    int64_t d_ring_val  = 0;
    if (const auto it = manifest_.find("bus_dim"); it != manifest_.end()) {
        if (!it->is_number_integer() || it->get<int64_t>() <= 0)
            return fail("manifest.bus_dim must be a positive integer");
        bus_dim_val = it->get<int64_t>();
    }
    if (const auto it = manifest_.find("d_ring"); it != manifest_.end()) {
        if (!it->is_number_integer() || it->get<int64_t>() <= 0)
            return fail("manifest.d_ring must be a positive integer");
        d_ring_val = it->get<int64_t>();
    }
    if (bus_dim_val > 0 && d_ring_val > 0 && bus_dim_val != d_ring_val)
        return fail("manifest.bus_dim and manifest.d_ring disagree");
    meta_.d_ring = d_ring_val > 0 ? d_ring_val : bus_dim_val;

    if ((hdr_.flags & NPK_FLAG_RING_BUS_512) != 0 && meta_.d_ring != 512) {
        return fail("NPK_FLAG_RING_BUS_512 set but manifest d_ring/bus_dim is " +
                    std::to_string(meta_.d_ring) + " (expected 512)");
    }

    if (const auto it = manifest_.find("d_core"); it != manifest_.end()) {
        if (!it->is_number_integer() || it->get<int64_t>() <= 0)
            return fail("manifest.d_core must be a positive integer");
        meta_.d_core = it->get<int64_t>();
    }
    if (const auto it = manifest_.find("n_hc"); it != manifest_.end()) {
        if (!it->is_number_integer() || it->get<int64_t>() <= 0)
            return fail("manifest.n_hc must be a positive integer");
        meta_.n_hc = it->get<int64_t>();
    }
    if ((hdr_.flags & NPK_FLAG_PER_STREAM) != 0) {
        if (kind_ == NpackKind::Nsk1 && meta_.n_hc <= 1)
            return fail("NPK_FLAG_PER_STREAM set on NSK1 but manifest.n_hc <= 1");
        if (meta_.n_hc > 0 && meta_.n_hc <= 1)
            return fail("NPK_FLAG_PER_STREAM set but manifest.n_hc <= 1");
    }
    if (const auto it = manifest_.find("n_slots"); it != manifest_.end()) {
        if (!it->is_number_integer() || it->get<int64_t>() <= 0 || it->get<int64_t>() > 1024)
            return fail("manifest.n_slots must be in 1..1024");
        meta_.n_slots = it->get<int64_t>();
    }

    if (const auto it = manifest_.find("slot_layer_ids"); it != manifest_.end()) {
        if (!it->is_array()) return fail("manifest.slot_layer_ids must be an array");
        if (it->empty() || it->size() > 1024)
            return fail("manifest.slot_layer_ids length must be in 1..1024");
        meta_.slot_layer_ids.reserve(it->size());
        std::unordered_set<int32_t> seen_layers;
        for (const auto& elem : *it) {
            if (!elem.is_number_integer())
                return fail("manifest.slot_layer_ids entries must be integers");
            const int64_t lid = elem.get<int64_t>();
            if (lid < 0 || lid > std::numeric_limits<int32_t>::max())
                return fail("manifest.slot_layer_ids entry out of range");
            if (!seen_layers.insert((int32_t)lid).second)
                return fail("duplicate layer id in manifest.slot_layer_ids");
            meta_.slot_layer_ids.push_back((int32_t)lid);
        }
        if (meta_.n_slots > 0 && (int64_t)meta_.slot_layer_ids.size() != meta_.n_slots) {
            return fail("manifest.slot_layer_ids length disagrees with manifest.n_slots");
        }
        if (meta_.n_slots == 0) {
            meta_.n_slots = (int64_t)meta_.slot_layer_ids.size();
        }
    }

    if (const auto it = manifest_.find("norm_cap_rho"); it != manifest_.end()) {
        if (!it->is_number()) return fail("manifest.norm_cap_rho must be a number");
        const double rho = it->get<double>();
        if (!std::isfinite(rho) || rho <= 0.0)
            return fail("manifest.norm_cap_rho must be finite and > 0");
        meta_.norm_cap_rho = rho;
    }

    if (const auto it = manifest_.find("engram"); it != manifest_.end()) {
        if (!it->is_object()) return fail("manifest.engram must be an object");
        if (const auto de = it->find("d_e"); de != it->end()) {
            if (!de->is_number_integer() || de->get<int64_t>() <= 0)
                return fail("manifest.engram.d_e must be a positive integer");
            meta_.engram_d_e = de->get<int64_t>();
        }
        if (const auto vm = it->find("vocab"); vm != it->end()) {
            if (!vm->is_object()) return fail("manifest.engram.vocab must be an object");
            if (const auto na = vm->find("num_active_slots"); na != vm->end()) {
                if (!na->is_number_integer() || na->get<int64_t>() < 0)
                    return fail("manifest.engram.vocab.num_active_slots must be >= 0");
                meta_.engram_num_active     = na->get<int64_t>();
                meta_.has_engram_num_active = true;
            }
        }
    }

    if (const auto it = manifest_.find("kvmem"); it != manifest_.end()) {
        if (!it->is_object()) return fail("manifest.kvmem must be an object");
        if (const auto ns = it->find("num_slots"); ns != it->end()) {
            if (!ns->is_number_integer() || ns->get<int64_t>() <= 0)
                return fail("manifest.kvmem.num_slots must be a positive integer");
            meta_.kvmem_num_slots = ns->get<int64_t>();
        }
    }

    if (const auto it = manifest_.find("cast_gate"); it != manifest_.end()) {
        if (!it->is_object()) return fail("manifest.cast_gate must be an object");
        if (const auto gl = it->find("gate_layer"); gl != it->end()) {
            if (!gl->is_number_integer() || gl->get<int64_t>() < 0 ||
                gl->get<int64_t>() > std::numeric_limits<int32_t>::max())
                return fail("manifest.cast_gate.gate_layer must be a non-negative integer");
            meta_.cast_gate_layer = (int32_t)gl->get<int64_t>();
        }
        if (const auto tg = it->find("tau_gate"); tg != it->end()) {
            if (!tg->is_number() || !std::isfinite(tg->get<double>()))
                return fail("manifest.cast_gate.tau_gate must be a finite number");
            meta_.cast_tau_gate = tg->get<double>();
        }
        if (const auto fs = it->find("full_stream"); fs != it->end()) {
            if (!fs->is_boolean()) return fail("manifest.cast_gate.full_stream must be a boolean");
            meta_.cast_full_stream     = fs->get<bool>();
            meta_.has_cast_full_stream = true;
        }
    }

    if (const auto it = manifest_.find("flow_gate"); it != manifest_.end()) {
        if (!it->is_object()) return fail("manifest.flow_gate must be an object");
        meta_.has_flow_gate = true;
    }

    return RAD_OK;
}

int NpackFile::validate_tensor_semantics(std::string* err) {
    auto fail = [&](const std::string& why) {
        if (err) *err = label_ + ": " + why;
        return RAD_E_FORMAT;
    };

    /* 1. Pillar 2 Engram open-addressed hash table & active_table invariants. */
    const NpackTensorView* ht_keys  = find("engram.ht_keys");
    const NpackTensorView* ht_slots = find("engram.ht_slots");
    const NpackTensorView* act_tab  = find("engram.active_table");
    const NpackTensorView* inv_freq = find("engram.inv_freq_scale");

    if ((ht_keys != nullptr) != (ht_slots != nullptr))
        return fail("engram.ht_keys and engram.ht_slots must both be present");

    int64_t n_active = meta_.engram_num_active;
    bool    has_n_active = meta_.has_engram_num_active;
    if (act_tab) {
        if (act_tab->ndim != 2 || !is_float_dtype(act_tab->dtype))
            return fail("engram.active_table must be a 2D float tensor");
        if (has_n_active && (uint64_t)n_active != act_tab->shape[0])
            return fail("engram.active_table rows disagree with manifest num_active_slots");
        if (act_tab->shape[0] > (uint64_t)std::numeric_limits<int64_t>::max())
            return fail("engram.active_table rows overflow int64");
        n_active     = (int64_t)act_tab->shape[0];
        has_n_active = true;
        if (meta_.engram_d_e > 0 && (uint64_t)meta_.engram_d_e != act_tab->shape[1])
            return fail("engram.active_table cols disagree with manifest engram.d_e");
    }

    if (ht_keys && ht_slots) {
        if (!has_n_active || n_active <= 0)
            return fail("engram.ht_keys present without positive active_table/num_active_slots bound");
        if (ht_keys->ndim != 1 || ht_keys->dtype != NPK_DTYPE_U64)
            return fail("engram.ht_keys must be 1D U64");
        if (ht_slots->ndim != 1 || ht_slots->dtype != NPK_DTYPE_I32)
            return fail("engram.ht_slots must be 1D I32");
        const uint64_t cap = ht_keys->shape[0];
        if (cap == 0 || (cap & (cap - 1ull)) != 0)
            return fail("engram.ht_keys length must be a power of two");
        if (ht_slots->shape[0] != cap)
            return fail("engram.ht_slots length must match engram.ht_keys");

        uint64_t empty_buckets = 0;
        std::unordered_set<uint64_t> seen_keys;
        seen_keys.reserve((size_t)std::min<uint64_t>(cap, 65536ull));
        for (uint64_t j = 0; j < cap; ++j) {
            uint64_t k = 0;
            int32_t  s = 0;
            std::memcpy(&k, ht_keys->data + j * 8ull, sizeof(uint64_t));
            std::memcpy(&s, ht_slots->data + j * 4ull, sizeof(int32_t));
            if (s < 0 || (int64_t)s > n_active)
                return fail("engram.ht_slots index out of range [0..num_active_slots]");
            if (k == 0) {
                ++empty_buckets;
                if (s != 0) return fail("engram.ht_slots non-zero for empty key bucket");
            } else {
                if (s == 0) return fail("engram.ht_slots zero for occupied key bucket");
                if (!seen_keys.insert(k).second)
                    return fail("duplicate non-zero key in engram.ht_keys");
            }
        }
        if (empty_buckets == 0)
            return fail("engram.ht_keys has zero empty buckets (unbounded linear probe)");
    }

    if (inv_freq) {
        if (inv_freq->ndim != 1 || inv_freq->dtype != NPK_DTYPE_F32)
            return fail("engram.inv_freq_scale must be 1D F32");
        if (!has_n_active || inv_freq->shape[0] != (uint64_t)n_active + 1ull)
            return fail("engram.inv_freq_scale length must equal 1 + num_active_slots");
    }

    /* 2. CAST gate tensor invariants (1D [d_gate] for K=1 OR 2D [K, d_gate] for 1<=K<=8). */
    const NpackTensorView* cg_v   = find("cast_gate.v");
    const NpackTensorView* cg_mu  = find("cast_gate.mu");
    const NpackTensorView* cg_tau = find("cast_gate.tau");
    if ((cg_v != nullptr) != (cg_mu != nullptr))
        return fail("cast_gate.v and cast_gate.mu must both be present");
    if (cg_tau != nullptr && (!cg_v || !cg_mu))
        return fail("cast_gate.tau requires cast_gate.v and cast_gate.mu");
    if (cg_v && cg_mu) {
        if ((cg_v->ndim != 1 && cg_v->ndim != 2) || cg_v->dtype != NPK_DTYPE_F32 ||
            cg_mu->ndim != cg_v->ndim || cg_mu->dtype != NPK_DTYPE_F32)
            return fail("cast_gate.v and cast_gate.mu must be matching 1D or 2D F32");
        if (cg_v->ndim == 1) {
            if (cg_v->shape[0] != cg_mu->shape[0] || cg_v->shape[0] == 0)
                return fail("cast_gate.v and cast_gate.mu length mismatch");
        } else {
            if (cg_v->shape[0] != cg_mu->shape[0] || cg_v->shape[1] != cg_mu->shape[1] ||
                cg_v->shape[0] == 0 || cg_v->shape[0] > 8u || cg_v->shape[1] == 0)
                return fail("cast_gate.v and cast_gate.mu 2D shape must be [1..8, d_gate]");
        }
        const uint64_t k_proto = (cg_v->ndim == 2) ? cg_v->shape[0] : 1u;
        if (cg_tau) {
            if (cg_tau->ndim != 1 || cg_tau->dtype != NPK_DTYPE_F32 || cg_tau->shape[0] != k_proto)
                return fail("cast_gate.tau must be 1D F32 with length K matching cast_gate.v");
        }
    }

    /* 3. NSK1 Socket Adapter per-slot tensor invariants (unconditional fail-closed). */
    if (kind_ == NpackKind::Nsk1) {
        if (meta_.n_slots <= 0 || meta_.d_core <= 0 || meta_.d_ring <= 0 || meta_.n_hc <= 0)
            return fail("NSK1 socket manifest missing positive n_slots, d_core, d_ring, or n_hc");
        for (int64_t s = 0; s < meta_.n_slots; ++s) {
            const std::string pfx = "socket.s" + std::to_string(s) + ".";
            const NpackTensorView* hc_read = find(pfx + "hc_read");
            const NpackTensorView* mu      = find(pfx + "mu");
            const NpackTensorView* wq      = find(pfx + "w_query_out");
            const NpackTensorView* wv      = find(pfx + "w_value_in");
            const NpackTensorView* ss      = find(pfx + "stream_scale");
            if (!hc_read || !mu || !wq || !wv || !ss)
                return fail("NSK1 socket missing required tensors for slot " + std::to_string(s));
            if (hc_read->ndim != 1 || hc_read->dtype != NPK_DTYPE_F32 ||
                hc_read->shape[0] != (uint64_t)meta_.n_hc)
                return fail(pfx + "hc_read shape/dtype mismatch");
            if (mu->ndim != 1 || mu->dtype != NPK_DTYPE_F32 ||
                mu->shape[0] != (uint64_t)meta_.d_core)
                return fail(pfx + "mu shape/dtype mismatch");
            if (wq->ndim != 2 || !is_float_dtype(wq->dtype) ||
                wq->shape[0] != (uint64_t)meta_.d_ring || wq->shape[1] != (uint64_t)meta_.d_core)
                return fail(pfx + "w_query_out shape/dtype mismatch");
            if (wv->ndim != 2 || !is_float_dtype(wv->dtype) ||
                wv->shape[0] != (uint64_t)meta_.d_core || wv->shape[1] != (uint64_t)meta_.d_ring)
                return fail(pfx + "w_value_in shape/dtype mismatch");
            if (ss->ndim != 1 || ss->dtype != NPK_DTYPE_F32 ||
                ss->shape[0] != (uint64_t)meta_.n_hc)
                return fail(pfx + "stream_scale shape/dtype mismatch");
        }
    }

    return RAD_OK;
}

std::string NpackFile::sha256_hex() const {
    return sha256_to_hex(ftr_.content_sha256);
}

const NpackTensorView* NpackFile::find(const std::string& name) const {
    const auto it = by_name_.find(name);
    return it == by_name_.end() ? nullptr : &tensors_[it->second];
}

bool NpackFile::read_f32(const NpackTensorView& t, std::vector<float>* out,
                         std::string* err) const {
    if (!out || !t.data) return false;
    if (!is_float_dtype(t.dtype)) {
        if (err) {
            *err = label_ + ": tensor '" + t.name + "' dtype '" + npack_dtype_name(t.dtype) +
                   "' cannot be converted to f32";
        }
        return false;
    }
    const uint64_t n = t.numel();
    const size_t itemsize = npack_dtype_itemsize(t.dtype);
    uint64_t expected_bytes = 0;
    if (n == 0 || itemsize == 0 ||
        __builtin_mul_overflow(n, (uint64_t)itemsize, &expected_bytes) ||
        expected_bytes != t.byte_size ||
        n > (uint64_t)std::numeric_limits<size_t>::max() / sizeof(float)) {
        if (err) *err = label_ + ": tensor '" + t.name + "' invalid view dimensions/size";
        return false;
    }
    out->resize((size_t)n);
    if (t.dtype == NPK_DTYPE_F32) {
        std::memcpy(out->data(), t.data, (size_t)n * sizeof(float));
        return true;
    }
    if (t.dtype == NPK_DTYPE_F16) {
        for (uint64_t i = 0; i < n; ++i) {
            uint16_t h = 0;
            std::memcpy(&h, t.data + i * 2ull, 2);
            (*out)[(size_t)i] = npack_f16_to_f32(h);
        }
        return true;
    }
    for (uint64_t i = 0; i < n; ++i) {
        uint16_t b = 0;
        std::memcpy(&b, t.data + i * 2ull, 2);
        (*out)[(size_t)i] = npack_bf16_to_f32(b);
    }
    return true;
}

int npack_validate_socket_compat(const NpackFile& pack, const NpackFile& sock,
                                 const std::string& expected_model_arch,
                                 std::string* err) {
    auto fail = [&](const std::string& why) {
        if (err) *err = "npack/nsock compat: " + why;
        return RAD_E_FORMAT;
    };
    if (!pack.is_open() || !sock.is_open())
        return fail("both pack and socket files must be open");
    if (pack.kind() != NpackKind::Npk1)
        return fail("first argument is not an NPK1 ring pack");
    if (sock.kind() != NpackKind::Nsk1)
        return fail("second argument is not an NSK1 socket adapter");

    const NpackManifestInfo& pm = pack.meta();
    const NpackManifestInfo& sm = sock.meta();

    if (pm.d_ring <= 0 || sm.d_ring <= 0 || pm.d_ring != sm.d_ring) {
        return fail("ring bus dimension mismatch: pack=" + std::to_string(pm.d_ring) +
                    " vs socket=" + std::to_string(sm.d_ring));
    }
    if (pm.n_slots <= 0 || sm.n_slots <= 0 || pm.n_slots != sm.n_slots) {
        return fail("slot count mismatch: pack=" + std::to_string(pm.n_slots) +
                    " vs socket=" + std::to_string(sm.n_slots));
    }
    const bool pack_bus512 = (pack.flags() & NPK_FLAG_RING_BUS_512) != 0;
    const bool sock_bus512 = (sock.flags() & NPK_FLAG_RING_BUS_512) != 0;
    if (pack_bus512 != sock_bus512) {
        return fail("asymmetric NPK_FLAG_RING_BUS_512 between pack and socket");
    }
    if (pack_bus512) {
        if (pm.bus_anchor_sha256.empty() || sm.bus_anchor_sha256.empty())
            return fail("NPK_FLAG_RING_BUS_512 requires non-empty bus_anchor_sha256 on both pack and socket");
    }
    if ((!pm.bus_anchor_sha256.empty() || !sm.bus_anchor_sha256.empty()) &&
        pm.bus_anchor_sha256 != sm.bus_anchor_sha256) {
        return fail("bus_anchor_sha256 mismatch: pack='" + pm.bus_anchor_sha256 +
                    "' vs socket='" + sm.bus_anchor_sha256 + "'");
    }
    if (sm.model_arch_id.empty()) {
        return fail("socket manifest missing required model_arch_id");
    }
    if (!expected_model_arch.empty() && sm.model_arch_id != expected_model_arch) {
        return fail("socket model_arch_id '" + sm.model_arch_id +
                    "' does not match expected '" + expected_model_arch + "'");
    }
    if (!pm.model_arch_id.empty() && pm.model_arch_id != sm.model_arch_id) {
        return fail("pack model_arch_id '" + pm.model_arch_id +
                    "' does not match socket model_arch_id '" + sm.model_arch_id + "'");
    }
    if (!pm.slot_layer_ids.empty() && !sm.slot_layer_ids.empty() &&
        pm.slot_layer_ids != sm.slot_layer_ids) {
        return fail("pack and socket slot_layer_ids mappings disagree");
    }
    if (const NpackTensorView* cg_v = pack.find("cast_gate.v")) {
        const uint64_t gdim = (cg_v->ndim == 2) ? cg_v->shape[1] : cg_v->shape[0];
        const bool ok_bus  = (gdim == (uint64_t)sm.d_ring);
        const bool ok_core = (sm.d_core > 0 && gdim == (uint64_t)sm.d_core);
        uint64_t full_dim = 0;
        const bool ok_full = (sm.d_core > 0 && sm.n_hc > 0 &&
                              !__builtin_mul_overflow((uint64_t)sm.d_core, (uint64_t)sm.n_hc, &full_dim) &&
                              gdim == full_dim);
        bool valid = false;
        if (pm.has_cast_full_stream) {
            valid = pm.cast_full_stream ? (ok_full || ok_bus) : (ok_bus || ok_core);
        } else {
            valid = (ok_bus || ok_core || ok_full);
        }
        if (!valid) {
            return fail("cast_gate.v dim (" + std::to_string(gdim) +
                        ") incompatible with socket (d_ring=" + std::to_string(sm.d_ring) +
                        ", d_core=" + std::to_string(sm.d_core) +
                        ", n_hc=" + std::to_string(sm.n_hc) + ")");
        }
    }
    return RAD_OK;
}

int npack_open_from_omni(const OmniFile& omni, const std::string& section_name,
                         NpackFile* out, NpackKind expected_kind,
                         bool verify_sha256, bool check_finite, std::string* err) {
    if (out) out->close();
    if (!out || !omni.is_open()) {
        if (err) *err = "npack_open_from_omni: invalid arguments or closed OmniFile";
        return RAD_E_INVAL;
    }

    const OmniSectionInfo* sec = nullptr;
    if (expected_kind == NpackKind::Nsk1) {
        sec = section_name.empty() ? omni.default_nsock_section()
                                   : omni.find_section(OMNI_SEC_NSOCK, section_name);
    } else if (expected_kind == NpackKind::Npk1) {
        sec = section_name.empty() ? omni.default_npack_section()
                                   : omni.find_section(OMNI_SEC_NPACK, section_name);
    } else {
        sec = section_name.empty() ? omni.default_npack_section()
                                   : omni.find_section(OMNI_SEC_NPACK, section_name);
        if (!sec) {
            sec = section_name.empty() ? omni.default_nsock_section()
                                       : omni.find_section(OMNI_SEC_NSOCK, section_name);
        }
    }

    if (!sec) {
        if (err) {
            *err = omni.path() + ": no embedded " +
                   (expected_kind == NpackKind::Nsk1 ? "NSOCK" : "NPACK") +
                   " section" + (section_name.empty() ? "" : (" named '" + section_name + "'"));
        }
        return RAD_E_NOTFOUND;
    }

    const NpackKind pinned_kind =
        (sec->section_type == OMNI_SEC_NSOCK) ? NpackKind::Nsk1 : NpackKind::Npk1;

    std::vector<uint8_t> bytes;
    RAD_TRY(omni.read_section_bytes(*sec, &bytes, verify_sha256, err));
    const std::string label = omni.path() + "#" + sec->name;
    return out->open_owned(std::move(bytes), label, pinned_kind,
                           verify_sha256, check_finite, err);
}

int npack_open_from_omni_file(const std::string& omni_path, const std::string& section_name,
                              NpackFile* out, NpackKind expected_kind,
                              bool verify_sha256, bool check_finite, std::string* err) {
    OmniFile omni;
    RAD_TRY(omni.open(omni_path, /*verify_all_sections=*/false, err));
    return npack_open_from_omni(omni, section_name, out, expected_kind,
                                verify_sha256, check_finite, err);
}

/* ================================================================== writer */

int npack_serialize(NpackKind kind, const Json& manifest,
                    const std::vector<NpackTensorWrite>& tensors,
                    uint32_t flags, uint32_t artifact_version,
                    uint16_t format_minor, std::vector<uint8_t>* out,
                    std::string* err) {
    auto fail = [&](const std::string& why) {
        if (err) *err = "npack_serialize: " + why;
        return RAD_E_INVAL;
    };
    if (!out) return fail("null output buffer");
    if (artifact_version < 1) return fail("artifact_version must be >= 1");
    if (!manifest.is_object()) return fail("manifest must be a JSON object");

    if (tensors.size() > (size_t)std::numeric_limits<uint32_t>::max())
        return fail("tensor count exceeds UINT32_MAX");
    if (format_minor > NPACK_FORMAT_MINOR_V1)
        return fail("unsupported format_minor");
    if ((flags & ~NPK_FLAG_KNOWN_MASK) != 0)
        return fail("unsupported unknown NPACK header flag bits");

    const char* magic  = nullptr;
    const char* fmagic = nullptr;
    if (kind == NpackKind::Npk1) {
        magic  = NPACK_MAGIC_STR;
        fmagic = NPACK_FOOTER_MAGIC_STR;
        if ((flags & NPK_FLAG_IS_SOCKET) != 0)
            return fail("NPK1 container must not set NPK_FLAG_IS_SOCKET");
    } else if (kind == NpackKind::Nsk1) {
        magic  = NSOCK_MAGIC_STR;
        fmagic = NSOCK_FOOTER_MAGIC_STR;
        flags |= NPK_FLAG_IS_SOCKET;
    } else {
        return fail("kind must be NpackKind::Npk1 or NpackKind::Nsk1");
    }

    std::unordered_map<std::string, bool> seen;
    for (const auto& t : tensors) {
        if (!is_valid_ascii_name(t.name.data(), t.name.size()) ||
            t.name.find('\0') != std::string::npos)
            return fail("invalid tensor name '" + t.name + "'");
        if (t.flags != 0)
            return fail("tensor '" + t.name + "' flags must be 0 in v1");
        if (!seen.emplace(t.name, true).second)
            return fail("duplicate tensor name '" + t.name + "'");
        const size_t itemsize = npack_dtype_itemsize(t.dtype);
        if (itemsize == 0) return fail("unsupported dtype for tensor '" + t.name + "'");
        if (t.shape.empty() || t.shape.size() > 4)
            return fail("tensor '" + t.name + "' ndim must be 1..4");
        uint64_t numel = 1;
        for (uint64_t d : t.shape) {
            if (d == 0 || __builtin_mul_overflow(numel, d, &numel))
                return fail("invalid shape for tensor '" + t.name + "'");
        }
        uint64_t expected = 0;
        if (__builtin_mul_overflow(numel, (uint64_t)itemsize, &expected) ||
            expected != (uint64_t)t.byte_size || !t.data)
            return fail("byte_size mismatch or null data for tensor '" + t.name + "'");
        if (!check_tensor_finite(static_cast<const uint8_t*>(t.data), numel, t.dtype,
                                 "npack_serialize", t.name, err))
            return RAD_E_INVAL;
    }

    const std::string man_str = manifest.dump();
    if (man_str.empty() ||
        !is_valid_utf8_no_nul(reinterpret_cast<const uint8_t*>(man_str.data()), man_str.size()))
        return fail("manifest serialization produced invalid UTF-8");

    const uint64_t manifest_off  = sizeof(NpackHeader);
    const uint64_t manifest_size = man_str.size();
    uint64_t manifest_end = 0, table_off = 0, table_end = 0, data_off = 0;
    if (__builtin_add_overflow(manifest_off, manifest_size, &manifest_end) ||
        !align_up_u64_checked(manifest_end, 8ull, &table_off))
        return fail("manifest size overflow");
    uint64_t table_size = 0;
    if (__builtin_mul_overflow((uint64_t)tensors.size(), (uint64_t)sizeof(NpackTensorDesc),
                               &table_size) ||
        __builtin_add_overflow(table_off, table_size, &table_end) ||
        !align_up_u64_checked(table_end, NPACK_TENSOR_ALIGN, &data_off))
        return fail("tensor table size overflow");

    std::vector<NpackTensorDesc> descs(tensors.size());
    uint64_t cur = data_off;
    for (size_t i = 0; i < tensors.size(); ++i) {
        if (!align_up_u64_checked(cur, NPACK_TENSOR_ALIGN, &cur))
            return fail("payload offset overflow");
        NpackTensorDesc d{};
        std::memcpy(d.name, tensors[i].name.data(), tensors[i].name.size());
        d.dtype       = tensors[i].dtype;
        d.ndim        = (uint32_t)tensors[i].shape.size();
        d.flags       = tensors[i].flags;
        d.reserved0   = 0;
        for (size_t k = 0; k < tensors[i].shape.size(); ++k) d.shape[k] = tensors[i].shape[k];
        d.data_offset = cur;
        d.byte_size   = tensors[i].byte_size;
        descs[i]      = d;
        if (__builtin_add_overflow(cur, (uint64_t)tensors[i].byte_size, &cur))
            return fail("payload size overflow");
    }

    uint64_t footer_off = 0, total_size = 0;
    if (!align_up_u64_checked(cur, NPACK_TENSOR_ALIGN, &footer_off) ||
        __builtin_add_overflow(footer_off, (uint64_t)sizeof(NpackFooter), &total_size))
        return fail("total file size overflow");
    if (total_size > (uint64_t)std::numeric_limits<size_t>::max() ||
        total_size > (uint64_t)out->max_size())
        return fail("total file size exceeds addressable memory");

    NpackHeader hdr{};
    std::memcpy(hdr.magic, magic, 8);
    hdr.format_major        = NPACK_FORMAT_MAJOR_V1;
    hdr.format_minor        = format_minor;
    hdr.artifact_version    = artifact_version;
    hdr.flags               = flags;
    hdr.tensor_count        = (uint32_t)tensors.size();
    hdr.manifest_offset     = manifest_off;
    hdr.manifest_size       = manifest_size;
    hdr.tensor_table_offset = table_off;
    hdr.data_offset         = data_off;
    hdr.total_size          = total_size;

    out->assign((size_t)total_size, 0u);
    std::memcpy(out->data(), &hdr, sizeof(NpackHeader));
    std::memcpy(out->data() + manifest_off, man_str.data(), man_str.size());
    if (!descs.empty())
        std::memcpy(out->data() + table_off, descs.data(), (size_t)table_size);
    for (size_t i = 0; i < tensors.size(); ++i)
        std::memcpy(out->data() + descs[i].data_offset, tensors[i].data, tensors[i].byte_size);

    const auto digest = sha256_bytes(out->data(), (size_t)footer_off);
    NpackFooter ftr{};
    std::memcpy(ftr.footer_magic, fmagic, 8);
    ftr.artifact_version = artifact_version;
    ftr.flags            = flags;
    std::memcpy(ftr.content_sha256, digest.data(), 32);
    ftr.total_size       = total_size;
    ftr.reserved         = 0;
    std::memcpy(out->data() + footer_off, &ftr, sizeof(NpackFooter));
    return RAD_OK;
}

int npack_write_file(const std::string& path, NpackKind kind, const Json& manifest,
                     const std::vector<NpackTensorWrite>& tensors,
                     uint32_t flags, uint32_t artifact_version,
                     uint16_t format_minor, std::string* err) {
    if (path.empty()) {
        if (err) *err = "npack_write_file: empty path";
        return RAD_E_INVAL;
    }
    std::vector<uint8_t> blob;
    RAD_TRY(npack_serialize(kind, manifest, tensors, flags, artifact_version,
                            format_minor, &blob, err));

    /* Atomic temp-file write + fsync + close check + rename to avoid partial files or SIGBUS. */
    static std::atomic<uint64_t> tmp_seq{0};
    const std::string tmp_path = path + ".tmp." + std::to_string((long)::getpid()) + "." +
                                 std::to_string(tmp_seq.fetch_add(1, std::memory_order_relaxed));
    const int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
    if (fd < 0) {
        if (err) *err = tmp_path + ": cannot create (" + std::strerror(errno) + ")";
        return RAD_E_IO;
    }
    size_t off = 0;
    while (off < blob.size()) {
        const ssize_t n = ::write(fd, blob.data() + off, blob.size() - off);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) {
            if (err) *err = tmp_path + ": write failed (" + std::strerror(errno) + ")";
            ::close(fd);
            ::unlink(tmp_path.c_str());
            return RAD_E_IO;
        }
        off += (size_t)n;
    }
    if (::fsync(fd) != 0 && errno != EINVAL && errno != EROFS) {
        if (err) *err = tmp_path + ": fsync failed (" + std::strerror(errno) + ")";
        ::close(fd);
        ::unlink(tmp_path.c_str());
        return RAD_E_IO;
    }
    if (::close(fd) != 0) {
        if (err) *err = tmp_path + ": close failed (" + std::strerror(errno) + ")";
        ::unlink(tmp_path.c_str());
        return RAD_E_IO;
    }
    if (::rename(tmp_path.c_str(), path.c_str()) != 0) {
        if (err) *err = path + ": atomic rename failed (" + std::strerror(errno) + ")";
        ::unlink(tmp_path.c_str());
        return RAD_E_IO;
    }
    return RAD_OK;
}

}  /* namespace rad */
