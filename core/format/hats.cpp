/* hats.cpp -- Native C++ reader and writer for single-file .hats v1.0 bundles. */
#include "hats.h"
#include "crypto_hash.h"
#include "rad_plugin.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace rad {
namespace {

inline uint64_t align_up_u64(uint64_t x, uint64_t a) {
    return (x + (a - 1ull)) & ~(a - 1ull);
}

bool check_tensor_finite(const uint8_t* ptr, uint64_t numel, uint16_t dtype,
                         bool require_positive, const std::string& label,
                         const std::string& tname, std::string* err) {
    auto fail = [&](const std::string& msg) {
        if (err) *err = label + ": " + msg;
        return false;
    };
    if (dtype == HATS_DTYPE_F32) {
        const float* p = reinterpret_cast<const float*>(ptr);
        for (uint64_t i = 0; i < numel; ++i) {
            float v = 0.0f;
            std::memcpy(&v, p + i, sizeof(float));
            if (!std::isfinite(v))
                return fail("non-finite value detected in HATS tensor '" + tname + "'");
            if (require_positive && !(v > 0.0f))
                return fail("HATS tensor '" + tname + "' must be strictly positive (> 0)");
        }
    } else if (dtype == HATS_DTYPE_F16) {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(ptr);
        for (uint64_t i = 0; i < numel; ++i) {
            uint16_t h = 0;
            std::memcpy(&h, p + i, sizeof(uint16_t));
            const float v = hats_f16_to_f32(h);
            if (!std::isfinite(v))
                return fail("non-finite F16 value detected in HATS tensor '" + tname + "'");
            if (require_positive && !(v > 0.0f))
                return fail("HATS tensor '" + tname + "' must be strictly positive (> 0)");
        }
    } else if (dtype == HATS_DTYPE_BF16) {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(ptr);
        for (uint64_t i = 0; i < numel; ++i) {
            uint16_t b = 0;
            std::memcpy(&b, p + i, sizeof(uint16_t));
            if ((b & 0x7F80u) == 0x7F80u)
                return fail("non-finite BF16 value detected in HATS tensor '" + tname + "'");
            if (require_positive) {
                const float v = hats_bf16_to_f32(b);
                if (!(v > 0.0f))
                    return fail("HATS tensor '" + tname + "' must be strictly positive (> 0)");
            }
        }
    } else if (dtype == HATS_DTYPE_F64) {
        const double* p = reinterpret_cast<const double*>(ptr);
        for (uint64_t i = 0; i < numel; ++i) {
            double v = 0.0;
            std::memcpy(&v, p + i, sizeof(double));
            if (!std::isfinite(v))
                return fail("non-finite F64 value detected in HATS tensor '" + tname + "'");
            if (require_positive && !(v > 0.0))
                return fail("HATS tensor '" + tname + "' must be strictly positive (> 0)");
        }
    }
    return true;
}

uint32_t derive_hats_flags(const Json& m, const std::vector<HatsTensorWrite>& tensors) {
    uint32_t flags = 0;
    if (m.contains("per_stream") && m["per_stream"].is_boolean() && m["per_stream"].get<bool>())
        flags |= HATS_FLAG_PER_STREAM;
    if (m.contains("hc_streams") && m["hc_streams"].is_number_integer() &&
        m["hc_streams"].get<int64_t>() > 1)
        flags |= HATS_FLAG_PER_STREAM;
    const bool is_cast = m.contains("mode") && m["mode"].is_string() && m["mode"].get<std::string>() == "cast";
    if (!is_cast && ((m.contains("condition_layer") && !m["condition_layer"].is_null()) ||
                     (m.contains("condition_layer2") && !m["condition_layer2"].is_null())))
        flags |= HATS_FLAG_HAS_CONDITIONAL;
    if (m.contains("auto_refusal") && m["auto_refusal"].is_object()) {
        const auto& ar = m["auto_refusal"];
        if (ar.contains("enabled") && ar["enabled"].is_boolean() && ar["enabled"].get<bool>())
            flags |= HATS_FLAG_HAS_CONDITIONAL;
    }
    for (const auto& t : tensors) {
        if (t.name == "router.ood_basis" || t.name == "router.ood_whiten" ||
            t.name == "router.ood_inv_std")
            flags |= HATS_FLAG_HAS_OOD;
        if (t.name.rfind("tgate.", 0) == 0 || t.name.rfind("gate.", 0) == 0)
            flags |= HATS_FLAG_HAS_TOKEN_GATES;
        if (t.name == "condition.w" || t.name == "condition.mu" ||
            t.name == "condition.w2" || t.name == "condition.mu2" ||
            t.name == "refusal.condition.w" || t.name == "refusal.condition.mu" ||
            t.name == "refusal.condition.w2" || t.name == "refusal.condition.mu2")
            flags |= HATS_FLAG_HAS_CONDITIONAL;
    }
    if (m.contains("cast") && m["cast"].is_object()) {
        const auto& c = m["cast"];
        if (c.contains("think_exit") && c["think_exit"].is_object() &&
            ((c["think_exit"].contains("enabled") && c["think_exit"]["enabled"].is_boolean() &&
              c["think_exit"]["enabled"].get<bool>())
#ifdef RAD_OMNI_ONLY
             || (c["think_exit"].contains("loop_detect") && c["think_exit"]["loop_detect"].is_boolean() &&
                 c["think_exit"]["loop_detect"].get<bool>())
#endif
             ))
            flags |= HATS_FLAG_HAS_THINK_EXIT;
        if (c.contains("think_exit_by_effort") && c["think_exit_by_effort"].is_object() &&
            !c["think_exit_by_effort"].empty())
            flags |= HATS_FLAG_HAS_THINK_EXIT;
        if (c.contains("ttc_route_n") && c["ttc_route_n"].is_array()) {
            for (const auto& v : c["ttc_route_n"]) {
                if (v.is_number_integer() && v.get<int64_t>() > 1) {
                    flags |= HATS_FLAG_HAS_TTC_ROUTE_N;
                    break;
                }
            }
        }
    }
#ifdef RAD_OMNI_ONLY
    /* OMNI-ONLY -- DO NOT UPSTREAM: Activity-Routed DFlash2 Control Vectors (`draft_cvec`). */
    if (m.contains("draft_cvec") && m["draft_cvec"].is_object())
        flags |= HATS_FLAG_HAS_DRAFT_CVEC;
    for (const auto& t : tensors) {
        if (t.name.rfind("draft.direction.", 0) == 0) {
            flags |= HATS_FLAG_HAS_DRAFT_CVEC;
            break;
        }
    }
#endif
    return flags;
}

}  /* namespace */

bool hats_is_magic(const void* data, size_t size) {
    return data != nullptr && size >= 8 &&
           std::memcmp(data, HATS_MAGIC_STR, 8) == 0;
}

bool hats_file_is_magic(const std::string& path) {
    if (path.empty()) return false;
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    uint8_t buf[8] = {};
    const ssize_t n = ::read(fd, buf, sizeof(buf));
    ::close(fd);
    return n == 8 && hats_is_magic(buf, 8);
}

const char* hats_dtype_name(uint16_t dtype) {
    switch (dtype) {
        case HATS_DTYPE_F32:  return "f32";
        case HATS_DTYPE_F16:  return "f16";
        case HATS_DTYPE_BF16: return "bf16";
        case HATS_DTYPE_F64:  return "f64";
        case HATS_DTYPE_I32:  return "i32";
        case HATS_DTYPE_I64:  return "i64";
        case HATS_DTYPE_U8:   return "u8";
        default:              return "unknown";
    }
}

size_t hats_dtype_itemsize(uint16_t dtype) {
    switch (dtype) {
        case HATS_DTYPE_F32:  return 4;
        case HATS_DTYPE_F16:  return 2;
        case HATS_DTYPE_BF16: return 2;
        case HATS_DTYPE_F64:  return 8;
        case HATS_DTYPE_I32:  return 4;
        case HATS_DTYPE_I64:  return 8;
        case HATS_DTYPE_U8:   return 1;
        default:              return 0;
    }
}

float hats_f16_to_f32(uint16_t h) { return rad_f16_to_f32(h); }

float hats_bf16_to_f32(uint16_t b) { return rad_bf16_to_f32(b); }

HatsFile::~HatsFile() { close(); }

void HatsFile::close() {
    if (mmapped_ && base_) {
        ::munmap(const_cast<uint8_t*>(base_), size_);
    }
    if (fd_ >= 0) {
        ::close(fd_);
    }
    base_ = nullptr;
    size_ = 0;
    mmapped_ = false;
    fd_ = -1;
    owned_.clear();
    label_.clear();
    hdr_ = HatsHeader{};
    ftr_ = HatsFooter{};
    manifest_text_.clear();
    manifest_ = Json{};
    artifact_semver_.clear();
    tensors_.clear();
    by_name_.clear();
}

int HatsFile::open(const std::string& path, bool verify_sha256, bool check_finite,
                   std::string* err) {
    close();
    if (path.empty()) {
        if (err) *err = "empty .hats path";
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
    if (st.st_size < (off_t)(sizeof(HatsHeader) + sizeof(HatsFooter))) {
        if (err) *err = path + ": file too small to be a .hats bundle";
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
    base_ = static_cast<const uint8_t*>(m);
    mmapped_ = true;
    const int rc = parse_and_validate(verify_sha256, check_finite, err);
    if (rc != RAD_OK) close();
    return rc;
}

int HatsFile::open_memory(const uint8_t* data, size_t size, const std::string& label,
                          bool verify_sha256, bool check_finite, std::string* err) {
    close();
    if (!data || size < sizeof(HatsHeader) + sizeof(HatsFooter)) {
        if (err) *err = label + ": HATS buffer too small";
        return RAD_E_FORMAT;
    }
    label_ = label;
    base_ = data;
    size_ = size;
    mmapped_ = false;
    const int rc = parse_and_validate(verify_sha256, check_finite, err);
    if (rc != RAD_OK) close();
    return rc;
}

int HatsFile::open_owned(std::vector<uint8_t> bytes, const std::string& label,
                         bool verify_sha256, bool check_finite, std::string* err) {
    close();
    if (bytes.size() < sizeof(HatsHeader) + sizeof(HatsFooter)) {
        if (err) *err = label + ": HATS buffer too small";
        return RAD_E_FORMAT;
    }
    label_ = label;
    owned_ = std::move(bytes);
    base_ = owned_.data();
    size_ = owned_.size();
    mmapped_ = false;
    const int rc = parse_and_validate(verify_sha256, check_finite, err);
    if (rc != RAD_OK) close();
    return rc;
}

int HatsFile::parse_and_validate(bool verify_sha256, bool check_finite, std::string* err) {
    auto fail = [&](int code, const std::string& why) {
        if (err) *err = label_ + ": " + why;
        return code;
    };

    if (size_ < sizeof(HatsHeader) + sizeof(HatsFooter))
        return fail(RAD_E_FORMAT, "HATS buffer shorter than header+footer (128 B)");
    if ((size_ % HATS_TENSOR_ALIGN) != 0)
        return fail(RAD_E_FORMAT, "HATS total size " + std::to_string(size_) +
                                  " is not 64-byte aligned");

    std::memcpy(&hdr_, base_, sizeof(HatsHeader));
    if (!hats_is_magic(hdr_.magic, sizeof(hdr_.magic)))
        return fail(RAD_E_FORMAT, "invalid HATS magic");
    if (hdr_.format_major != HATS_FORMAT_MAJOR_V1)
        return fail(RAD_E_UNSUPPORTED, "unsupported HATS format major version " +
                                       std::to_string(hdr_.format_major));
    if (hdr_.artifact_version < 1)
        return fail(RAD_E_FORMAT, "invalid HATS artifact_version 0 (must be >= 1)");
    if (hdr_.total_size != (uint64_t)size_)
        return fail(RAD_E_FORMAT, "HATS header total_size (" + std::to_string(hdr_.total_size) +
                                  ") != actual size (" + std::to_string(size_) + ")");

    const uint64_t footer_off = hdr_.total_size - sizeof(HatsFooter);
    std::memcpy(&ftr_, base_ + footer_off, sizeof(HatsFooter));
    if (std::memcmp(ftr_.footer_magic, HATS_FOOTER_MAGIC_STR, 8) != 0)
        return fail(RAD_E_FORMAT, "invalid HATS footer magic");
    if (ftr_.artifact_version != hdr_.artifact_version)
        return fail(RAD_E_FORMAT, "HATS header/footer artifact_version mismatch");
    if (ftr_.flags != hdr_.flags)
        return fail(RAD_E_FORMAT, "HATS header/footer flags mismatch");
    if (ftr_.total_size != hdr_.total_size)
        return fail(RAD_E_FORMAT, "HATS header/footer total_size mismatch");

    if (verify_sha256) {
        const auto actual = sha256_bytes(base_, (size_t)footer_off);
        if (std::memcmp(actual.data(), ftr_.content_sha256, 32) != 0) {
            return fail(RAD_E_FORMAT,
                        "HATS SHA-256 integrity mismatch: expected " +
                        sha256_to_hex(ftr_.content_sha256) + ", got " +
                        sha256_to_hex(actual.data()));
        }
    }

    if (hdr_.manifest_offset < sizeof(HatsHeader) || hdr_.manifest_size == 0)
        return fail(RAD_E_FORMAT, "invalid HATS manifest offset/size");
    if (hdr_.manifest_offset > hdr_.tensor_table_offset ||
        hdr_.manifest_size > hdr_.tensor_table_offset - hdr_.manifest_offset)
        return fail(RAD_E_FORMAT, "HATS manifest overlaps tensor descriptor table");
    if ((hdr_.tensor_table_offset % 8ull) != 0)
        return fail(RAD_E_FORMAT, "HATS tensor_table_offset not 8-byte aligned");
    if (hdr_.tensor_table_offset > hdr_.data_offset)
        return fail(RAD_E_FORMAT, "HATS tensor_table_offset > data_offset");
    if ((uint64_t)hdr_.tensor_count > (hdr_.data_offset - hdr_.tensor_table_offset) / sizeof(HatsTensorDesc))
        return fail(RAD_E_FORMAT, "HATS tensor descriptor table overlaps data section");
    if ((hdr_.data_offset % HATS_TENSOR_ALIGN) != 0)
        return fail(RAD_E_FORMAT, "HATS data_offset not 64-byte aligned");
    if (hdr_.data_offset > footer_off)
        return fail(RAD_E_FORMAT, "HATS data_offset exceeds footer_offset");

    manifest_text_.assign(reinterpret_cast<const char*>(base_ + hdr_.manifest_offset),
                          (size_t)hdr_.manifest_size);
    try {
        manifest_ = Json::parse(manifest_text_);
    } catch (const std::exception& e) {
        return fail(RAD_E_FORMAT, std::string("invalid HATS UTF-8 JSON manifest: ") + e.what());
    }
    if (!manifest_.is_object())
        return fail(RAD_E_FORMAT, "HATS manifest root must be a JSON object");

    const auto mv = manifest_.find("artifact_version");
    if (mv == manifest_.end() || !mv->is_number_integer() ||
        mv->get<int64_t>() != (int64_t)hdr_.artifact_version) {
        return fail(RAD_E_FORMAT, "HATS manifest artifact_version disagrees with binary header");
    }
    if (const auto sv = manifest_.find("artifact_semver"); sv != manifest_.end() && sv->is_string())
        artifact_semver_ = sv->get<std::string>();

    tensors_.reserve(hdr_.tensor_count);
    by_name_.reserve(hdr_.tensor_count * 2 + 1);
    struct Span { uint64_t lo, hi; size_t idx; };
    std::vector<Span> spans;
    spans.reserve(hdr_.tensor_count);

    for (uint32_t i = 0; i < hdr_.tensor_count; ++i) {
        HatsTensorDesc d{};
        std::memcpy(&d, base_ + hdr_.tensor_table_offset + (uint64_t)i * sizeof(HatsTensorDesc),
                    sizeof(HatsTensorDesc));
        const void* nul = std::memchr(d.name, '\0', sizeof(d.name));
        if (!nul || nul == d.name)
            return fail(RAD_E_FORMAT, "HATS tensor[" + std::to_string(i) +
                                      "] has missing/empty NUL-terminated name");
        const size_t nlen = (size_t)(static_cast<const char*>(nul) - d.name);
        std::string tname(d.name, nlen);
        if (by_name_.count(tname))
            return fail(RAD_E_FORMAT, "duplicate HATS tensor name '" + tname + "'");

        const size_t itemsize = hats_dtype_itemsize(d.dtype);
        if (itemsize == 0)
            return fail(RAD_E_FORMAT, "unsupported HATS dtype " + std::to_string(d.dtype) +
                                      " for tensor '" + tname + "'");
        if (d.ndim < 1 || d.ndim > 4)
            return fail(RAD_E_FORMAT, "invalid ndim " + std::to_string(d.ndim) +
                                      " for tensor '" + tname + "'");

        uint64_t numel = 1;
        for (uint16_t k = 0; k < d.ndim; ++k) {
            if (d.shape[k] == 0)
                return fail(RAD_E_FORMAT, "zero dim in HATS tensor '" + tname + "'");
            if (__builtin_mul_overflow(numel, d.shape[k], &numel))
                return fail(RAD_E_FORMAT, "shape overflow in HATS tensor '" + tname + "'");
        }
        for (uint16_t k = d.ndim; k < 4; ++k) {
            if (d.shape[k] != 0)
                return fail(RAD_E_FORMAT, "non-zero unused dim in HATS tensor '" + tname + "'");
        }
        uint64_t expected_bytes = 0;
        if (__builtin_mul_overflow(numel, (uint64_t)itemsize, &expected_bytes) ||
            expected_bytes != d.byte_size) {
            return fail(RAD_E_FORMAT, "HATS tensor '" + tname + "' byte_size mismatch");
        }
        if ((d.data_offset % HATS_TENSOR_ALIGN) != 0)
            return fail(RAD_E_FORMAT, "HATS tensor '" + tname + "' data_offset not 64-byte aligned");
        if (d.data_offset < hdr_.data_offset || d.data_offset > footer_off ||
            d.byte_size > footer_off - d.data_offset) {
            return fail(RAD_E_FORMAT, "HATS tensor '" + tname + "' payload out of bounds");
        }

        const uint8_t* ptr = base_ + d.data_offset;
        if (check_finite) {
            const bool req_pos = (tname == "router.ood_whiten" || tname == "router.ood_inv_std");
            if (!check_tensor_finite(ptr, numel, d.dtype, req_pos, label_, tname, err))
                return RAD_E_FORMAT;
        }

        HatsTensorView tv{};
        tv.name        = std::move(tname);
        tv.dtype       = d.dtype;
        tv.ndim        = d.ndim;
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
            return fail(RAD_E_FORMAT, "overlapping HATS tensors '" +
                                      tensors_[spans[i - 1].idx].name + "' and '" +
                                      tensors_[spans[i].idx].name + "'");
        }
    }

    return RAD_OK;
}

std::string HatsFile::sha256_hex() const {
    return sha256_to_hex(ftr_.content_sha256);
}

const HatsTensorView* HatsFile::find(const std::string& name) const {
    const auto it = by_name_.find(name);
    return it == by_name_.end() ? nullptr : &tensors_[it->second];
}

bool HatsFile::read_f32(const HatsTensorView& t, std::vector<float>* out, std::string* err) const {
    if (!out || !t.data) return false;
    const int64_t n = t.numel();
    out->resize((size_t)n);
    if (t.dtype == HATS_DTYPE_F32) {
        std::memcpy(out->data(), t.data, (size_t)n * sizeof(float));
        return true;
    }
    if (t.dtype == HATS_DTYPE_F16) {
        for (int64_t i = 0; i < n; ++i) {
            uint16_t h = 0;
            std::memcpy(&h, t.data + (size_t)i * 2, 2);
            (*out)[(size_t)i] = hats_f16_to_f32(h);
        }
        return true;
    }
    if (t.dtype == HATS_DTYPE_BF16) {
        for (int64_t i = 0; i < n; ++i) {
            uint16_t b = 0;
            std::memcpy(&b, t.data + (size_t)i * 2, 2);
            (*out)[(size_t)i] = hats_bf16_to_f32(b);
        }
        return true;
    }
    if (t.dtype == HATS_DTYPE_F64) {
        for (int64_t i = 0; i < n; ++i) {
            double v = 0.0;
            std::memcpy(&v, t.data + (size_t)i * 8, 8);
            (*out)[(size_t)i] = (float)v;
        }
        return true;
    }
    if (err) *err = label_ + ": tensor '" + t.name + "' dtype '" + hats_dtype_name(t.dtype) +
                    "' cannot be converted to f32";
    return false;
}

/* ================================================================== writer */

int hats_serialize(const Json& manifest, const std::vector<HatsTensorWrite>& tensors,
                   uint32_t artifact_version, const std::string& artifact_semver,
                   std::vector<uint8_t>* out, std::string* err, uint32_t flags_override) {
    auto fail = [&](const std::string& why) {
        if (err) *err = "hats_serialize: " + why;
        return RAD_E_INVAL;
    };
    if (!out) return fail("null output buffer");
    if (artifact_version < 1) return fail("artifact_version must be >= 1");
    if (!manifest.is_object()) return fail("manifest must be a JSON object");

    Json norm = manifest;
    norm["format"]           = "hats";
    norm["format_version"]   = "1.0";
    norm["artifact_version"] = (int64_t)artifact_version;
    if (!artifact_semver.empty()) norm["artifact_semver"] = artifact_semver;

    std::unordered_map<std::string, bool> seen;
    for (const auto& t : tensors) {
        if (t.name.empty() || t.name.size() > 63 || t.name.find('\0') != std::string::npos)
            return fail("invalid tensor name '" + t.name + "'");
        if (!seen.emplace(t.name, true).second)
            return fail("duplicate tensor name '" + t.name + "'");
        const size_t itemsize = hats_dtype_itemsize(t.dtype);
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
        const bool req_pos = (t.name == "router.ood_whiten" || t.name == "router.ood_inv_std");
        if (!check_tensor_finite(static_cast<const uint8_t*>(t.data), numel, t.dtype,
                                 req_pos, "hats_serialize", t.name, err))
            return RAD_E_INVAL;
    }

    const uint32_t eff_flags = (flags_override == 0xFFFFFFFFu)
        ? derive_hats_flags(norm, tensors)
        : flags_override;

    const std::string man_str = norm.dump(2);
    const uint64_t manifest_off  = sizeof(HatsHeader);
    const uint64_t manifest_size = man_str.size();
    const uint64_t table_off     = align_up_u64(manifest_off + manifest_size, 8ull);
    const uint64_t table_size    = (uint64_t)tensors.size() * sizeof(HatsTensorDesc);
    const uint64_t data_off      = align_up_u64(table_off + table_size, HATS_TENSOR_ALIGN);

    std::vector<HatsTensorDesc> descs(tensors.size());
    uint64_t cur = data_off;
    for (size_t i = 0; i < tensors.size(); ++i) {
        cur = align_up_u64(cur, HATS_TENSOR_ALIGN);
        HatsTensorDesc d{};
        std::memcpy(d.name, tensors[i].name.data(), tensors[i].name.size());
        d.dtype       = tensors[i].dtype;
        d.ndim        = (uint16_t)tensors[i].shape.size();
        d.flags       = 0;
        for (size_t k = 0; k < tensors[i].shape.size(); ++k) d.shape[k] = tensors[i].shape[k];
        d.data_offset = cur;
        d.byte_size   = tensors[i].byte_size;
        d.reserved    = 0;
        descs[i]      = d;
        cur += tensors[i].byte_size;
    }

    const uint64_t footer_off = align_up_u64(cur, HATS_TENSOR_ALIGN);
    const uint64_t total_size = footer_off + sizeof(HatsFooter);

    HatsHeader hdr{};
    std::memcpy(hdr.magic, HATS_MAGIC_STR, 8);
    hdr.format_major        = HATS_FORMAT_MAJOR_V1;
    hdr.format_minor        = HATS_FORMAT_MINOR_V0;
    hdr.artifact_version    = artifact_version;
    hdr.flags               = eff_flags;
    hdr.tensor_count        = (uint32_t)tensors.size();
    hdr.manifest_offset     = manifest_off;
    hdr.manifest_size       = manifest_size;
    hdr.tensor_table_offset = table_off;
    hdr.data_offset         = data_off;
    hdr.total_size          = total_size;

    out->assign((size_t)total_size, 0u);
    std::memcpy(out->data(), &hdr, sizeof(HatsHeader));
    std::memcpy(out->data() + manifest_off, man_str.data(), man_str.size());
    if (!descs.empty())
        std::memcpy(out->data() + table_off, descs.data(), (size_t)table_size);
    for (size_t i = 0; i < tensors.size(); ++i)
        std::memcpy(out->data() + descs[i].data_offset, tensors[i].data, tensors[i].byte_size);

    const auto digest = sha256_bytes(out->data(), (size_t)footer_off);
    HatsFooter ftr{};
    std::memcpy(ftr.footer_magic, HATS_FOOTER_MAGIC_STR, 8);
    ftr.artifact_version = artifact_version;
    ftr.flags            = eff_flags;
    std::memcpy(ftr.content_sha256, digest.data(), 32);
    ftr.total_size       = total_size;
    ftr.reserved         = 0;
    std::memcpy(out->data() + footer_off, &ftr, sizeof(HatsFooter));
    return RAD_OK;
}

int hats_write_file(const std::string& path, const Json& manifest,
                    const std::vector<HatsTensorWrite>& tensors,
                    uint32_t artifact_version, const std::string& artifact_semver,
                    std::string* err, uint32_t flags_override) {
    std::vector<uint8_t> blob;
    RAD_TRY(hats_serialize(manifest, tensors, artifact_version, artifact_semver, &blob, err,
                           flags_override));
    const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd < 0) {
        if (err) *err = path + ": cannot create (" + std::strerror(errno) + ")";
        return RAD_E_IO;
    }
    size_t off = 0;
    while (off < blob.size()) {
        const ssize_t n = ::write(fd, blob.data() + off, blob.size() - off);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) {
            if (err) *err = path + ": write failed (" + std::strerror(errno) + ")";
            ::close(fd);
            return RAD_E_IO;
        }
        off += (size_t)n;
    }
    ::close(fd);
    return RAD_OK;
}

}  /* namespace rad */
