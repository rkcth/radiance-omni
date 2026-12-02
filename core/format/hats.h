/* hats.h -- Native C++ reader and writer for single-file .hats v1.0 control-vector bundles.
 *
 * Wire format frozen in abi/omni_hats_format.h:
 *   [64 B HatsHeader]
 *   [UTF-8 JSON Manifest] [pad -> 8 B]
 *   [T * 128 B HatsTensorDesc table] [pad -> 64 B]
 *   [64-byte aligned row-major tensor payload blob] [pad -> 64 B]
 *   [64 B HatsFooter (whole-file SHA-256)]
 *
 * A standalone .hats file is byte-for-byte identical to an OMNI_SEC_HATS section inside an
 * .omni file, so open_memory() mounts embedded HATS sections with zero copying.
 */
#pragma once

#include "../../abi/omni_hats_format.h"
#include "../rad_internal.h"
#include "../util/json.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace rad {

struct HatsTensorView {
    std::string    name;
    uint16_t       dtype       = HATS_DTYPE_F32;
    uint16_t       ndim        = 0;
    uint64_t       shape[4]    = {0, 0, 0, 0}; /* C-contiguous row-major */
    uint64_t       data_offset = 0;
    uint64_t       byte_size   = 0;
    const uint8_t* data        = nullptr;

    int64_t numel() const {
        if (ndim == 0) return 0;
        int64_t n = 1;
        for (uint16_t d = 0; d < ndim; ++d) n *= (int64_t)shape[d];
        return n;
    }
};

/* Quick magic checks (no allocation). */
bool hats_is_magic(const void* data, size_t size);
bool hats_file_is_magic(const std::string& path);

const char* hats_dtype_name(uint16_t dtype);
size_t      hats_dtype_itemsize(uint16_t dtype);

/* Scalar float promotion helpers. */
float hats_f16_to_f32(uint16_t h);
float hats_bf16_to_f32(uint16_t b);

class HatsFile {
public:
    HatsFile() = default;
    ~HatsFile();
    HatsFile(const HatsFile&) = delete;
    HatsFile& operator=(const HatsFile&) = delete;

    /* mmap a standalone .hats v1.0 file on disk and fail-closed validate it. */
    int open(const std::string& path, bool verify_sha256 = true, bool check_finite = true,
             std::string* err = nullptr);

    /* Validate an external read-only memory slice (zero-copy; caller must keep memory alive). */
    int open_memory(const uint8_t* data, size_t size, const std::string& label,
                    bool verify_sha256 = true, bool check_finite = true,
                    std::string* err = nullptr);

    /* Take ownership of an in-memory buffer and validate it (used for uploads). */
    int open_owned(std::vector<uint8_t> bytes, const std::string& label,
                   bool verify_sha256 = true, bool check_finite = true,
                   std::string* err = nullptr);

    void close();

    bool is_open() const { return base_ != nullptr; }
    const std::string&   label()         const { return label_; }
    const HatsHeader&    header()        const { return hdr_; }
    const HatsFooter&    footer()        const { return ftr_; }
    const std::string&   manifest_text() const { return manifest_text_; }
    const Json&          manifest()      const { return manifest_; }
    uint32_t             artifact_version() const { return hdr_.artifact_version; }
    const std::string&   artifact_semver()  const { return artifact_semver_; }
    std::string          sha256_hex()       const;

    const std::vector<HatsTensorView>& tensors() const { return tensors_; }
    const HatsTensorView* find(const std::string& name) const;

    /* Copy tensor values (F32, F16, BF16, or F64) promoted to float32 into `out`. */
    bool read_f32(const HatsTensorView& t, std::vector<float>* out, std::string* err = nullptr) const;

private:
    int parse_and_validate(bool verify_sha256, bool check_finite, std::string* err);

    std::string          label_;
    const uint8_t*       base_  = nullptr;
    size_t               size_  = 0;
    bool                 mmapped_ = false;
    int                  fd_    = -1;
    std::vector<uint8_t> owned_;

    HatsHeader           hdr_{};
    HatsFooter           ftr_{};
    std::string          manifest_text_;
    Json                 manifest_;
    std::string          artifact_semver_;

    std::vector<HatsTensorView>             tensors_;
    std::unordered_map<std::string, size_t> by_name_;
};

/* ================================================================== writer */

struct HatsTensorWrite {
    std::string          name;
    uint16_t             dtype = HATS_DTYPE_F32;
    std::vector<uint64_t> shape; /* C-contiguous row-major (1..4 dims) */
    const void*          data  = nullptr;
    size_t               byte_size = 0;
};

/* Serialize a manifest JSON object + named row-major tensors into exact .hats v1.0 wire bytes.
 * Sets format="hats", format_version="1.0", artifact_version, and optional artifact_semver in the
 * emitted manifest JSON. Automatically derives header flags when `flags_override == 0xFFFFFFFFu`. */
int hats_serialize(const Json& manifest, const std::vector<HatsTensorWrite>& tensors,
                   uint32_t artifact_version, const std::string& artifact_semver,
                   std::vector<uint8_t>* out, std::string* err = nullptr,
                   uint32_t flags_override = 0xFFFFFFFFu);

int hats_write_file(const std::string& path, const Json& manifest,
                    const std::vector<HatsTensorWrite>& tensors,
                    uint32_t artifact_version, const std::string& artifact_semver,
                    std::string* err = nullptr, uint32_t flags_override = 0xFFFFFFFFu);

}  /* namespace rad */
