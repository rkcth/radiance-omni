/* npack.h -- Native C++ zero-copy reader and writer for .npack (NPK1) and .nsock (NSK1) bundles.
 *
 * OMNI-ONLY — DO NOT UPSTREAM
 *
 * Wire format frozen in abi/omni_npack_format.h (100% byte-compatible with npk1_format.py):
 *   [64 B NpackHeader]
 *   [UTF-8 JSON Manifest] [pad -> 8 B]
 *   [T * 128 B NpackTensorDesc table] [pad -> 64 B]
 *   [64-byte aligned row-major tensor payload blob] [pad -> 64 B]
 *   [64 B NpackFooter (whole-file SHA-256)]
 *
 * Standalone .npack / .nsock files are byte-for-byte identical to OMNI_SEC_NPACK (8) /
 * OMNI_SEC_NSOCK (9) sections embedded inside an .omni bundle.
 */
#pragma once

#include "../../abi/omni_npack_format.h"
#include "../rad_internal.h"
#include "../util/json.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace rad {

class OmniFile;

enum class NpackKind : uint8_t {
    Any  = 0,
    Npk1 = 1, /* .npack / .ring skill pack ("NPK1\0\0\0\x01") */
    Nsk1 = 2, /* .nsock universal socket adapter ("NSK1\0\0\0\x01") */
};

struct NpackTensorView {
    std::string    name;
    uint32_t       dtype       = NPK_DTYPE_F32;
    uint32_t       ndim        = 0;
    uint32_t       flags       = 0;
    uint64_t       shape[4]    = {0, 0, 0, 0}; /* C-contiguous row-major */
    uint64_t       data_offset = 0;
    uint64_t       byte_size   = 0;
    const uint8_t* data        = nullptr;

    uint64_t numel() const {
        if (ndim == 0 || ndim > 4) return 0;
        uint64_t n = 1;
        for (uint32_t d = 0; d < ndim; ++d) {
            if (__builtin_mul_overflow(n, shape[d], &n)) return 0;
        }
        return n;
    }
};

struct NpackManifestInfo {
    std::string          format;
    std::string          model_arch_id;
    std::string          bus_anchor_sha256;
    std::string          weight_dtype;
    int64_t              d_ring             = 0; /* bus_dim (NPK1) or d_ring (NSK1) */
    int64_t              d_core             = 0;
    int64_t              n_hc               = 0;
    int64_t              n_slots            = 0;
    std::vector<int32_t> slot_layer_ids;
    double               norm_cap_rho       = 0.0;
    int64_t              engram_d_e            = 0;
    int64_t              engram_num_active     = 0;
    bool                 has_engram_num_active = false;
    int64_t              kvmem_num_slots       = 0;
    int32_t              cast_gate_layer       = -1;
    double               cast_tau_gate         = 0.0;
    bool                 cast_full_stream      = false;
    bool                 has_cast_full_stream  = false;
    bool                 has_flow_gate         = false;
};

/* Quick magic checks (no allocation). */
bool npack_is_npk1_magic(const void* data, size_t size);
bool npack_is_nsk1_magic(const void* data, size_t size);
bool npack_is_magic(const void* data, size_t size);
bool npack_file_is_magic(const std::string& path);

const char* npack_kind_name(NpackKind kind);
const char* npack_dtype_name(uint32_t dtype);
size_t      npack_dtype_itemsize(uint32_t dtype);

/* Scalar float promotion helpers. */
float npack_f16_to_f32(uint16_t h);
float npack_bf16_to_f32(uint16_t b);

class NpackFile {
public:
    NpackFile() = default;
    ~NpackFile();
    NpackFile(const NpackFile&) = delete;
    NpackFile& operator=(const NpackFile&) = delete;

    /* mmap a standalone .npack (NPK1) or .nsock (NSK1) file on disk and fail-closed validate it. */
    int open(const std::string& path, NpackKind expected_kind = NpackKind::Any,
             bool verify_sha256 = true, bool check_finite = true,
             std::string* err = nullptr);

    /* Validate an external read-only memory slice (zero-copy; caller must keep memory alive). */
    int open_memory(const uint8_t* data, size_t size, const std::string& label,
                    NpackKind expected_kind = NpackKind::Any,
                    bool verify_sha256 = true, bool check_finite = true,
                    std::string* err = nullptr);

    /* Take ownership of an in-memory buffer and fail-closed validate it. */
    int open_owned(std::vector<uint8_t> bytes, const std::string& label,
                   NpackKind expected_kind = NpackKind::Any,
                   bool verify_sha256 = true, bool check_finite = true,
                   std::string* err = nullptr);

    void close();

    bool                     is_open()          const { return base_ != nullptr; }
    NpackKind                kind()             const { return kind_; }
    bool                     is_socket()        const { return kind_ == NpackKind::Nsk1; }
    const std::string&       label()            const { return label_; }
    const NpackHeader&       header()           const { return hdr_; }
    const NpackFooter&       footer()           const { return ftr_; }
    const std::string&       manifest_text()    const { return manifest_text_; }
    const Json&              manifest()         const { return manifest_; }
    const NpackManifestInfo& meta()             const { return meta_; }
    uint32_t                 artifact_version() const { return hdr_.artifact_version; }
    uint32_t                 flags()            const { return hdr_.flags; }
    std::string              sha256_hex()       const;

    const std::vector<NpackTensorView>& tensors() const { return tensors_; }
    const NpackTensorView* find(const std::string& name) const;

    /* Copy tensor values (F32, F16, or BF16) promoted to float32 into `out`. */
    bool read_f32(const NpackTensorView& t, std::vector<float>* out,
                  std::string* err = nullptr) const;

private:
    int parse_and_validate(NpackKind expected_kind, bool verify_sha256,
                           bool check_finite, std::string* err);
    int parse_manifest_metadata(std::string* err);
    int validate_tensor_semantics(std::string* err);

    std::string          label_;
    const uint8_t*       base_    = nullptr;
    size_t               size_    = 0;
    bool                 mmapped_ = false;
    int                  fd_      = -1;
    std::vector<uint8_t> owned_;

    NpackKind            kind_ = NpackKind::Any;
    NpackHeader          hdr_{};
    NpackFooter          ftr_{};
    std::string          manifest_text_;
    Json                 manifest_;
    NpackManifestInfo    meta_{};

    std::vector<NpackTensorView>            tensors_;
    std::unordered_map<std::string, size_t> by_name_;
};

/* Cross-validate compatibility between a ring pack (NPK1) and a socket adapter (NSK1).
 * Checks kind, bus dimension (d_ring), slot count, bus_anchor_sha256, flags, and model_arch_id. */
int npack_validate_socket_compat(const NpackFile& pack, const NpackFile& sock,
                                 const std::string& expected_model_arch = "",
                                 std::string* err = nullptr);

/* Load and fail-closed validate an embedded OMNI_SEC_NPACK (8) or OMNI_SEC_NSOCK (9) section
 * directly from an open OmniFile or .omni file path. If `section_name` is empty, opens the
 * default (or first active) matching section. */
int npack_open_from_omni(const OmniFile& omni, const std::string& section_name,
                         NpackFile* out, NpackKind expected_kind = NpackKind::Npk1,
                         bool verify_sha256 = true, bool check_finite = true,
                         std::string* err = nullptr);

int npack_open_from_omni_file(const std::string& omni_path, const std::string& section_name,
                              NpackFile* out, NpackKind expected_kind = NpackKind::Npk1,
                              bool verify_sha256 = true, bool check_finite = true,
                              std::string* err = nullptr);

/* ================================================================== writer */

struct NpackTensorWrite {
    std::string           name;
    uint32_t              dtype     = NPK_DTYPE_F32;
    uint32_t              flags     = 0;
    std::vector<uint64_t> shape; /* C-contiguous row-major (1..4 dims) */
    const void*           data      = nullptr;
    size_t                byte_size = 0;
};

/* Serialize a manifest JSON object + named row-major tensors into exact NPK1 or NSK1 wire bytes
 * (64-byte aligned, SHA-256 footer over [0 .. total_size - 64)). */
int npack_serialize(NpackKind kind, const Json& manifest,
                    const std::vector<NpackTensorWrite>& tensors,
                    uint32_t flags, uint32_t artifact_version,
                    uint16_t format_minor, std::vector<uint8_t>* out,
                    std::string* err = nullptr);

int npack_write_file(const std::string& path, NpackKind kind, const Json& manifest,
                     const std::vector<NpackTensorWrite>& tensors,
                     uint32_t flags, uint32_t artifact_version,
                     uint16_t format_minor, std::string* err = nullptr);

}  /* namespace rad */
