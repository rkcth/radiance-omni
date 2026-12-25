/* omni.h -- Native C++ reader and append-only writer for .omni v1.0 containers.
 *
 * Wire layout frozen in abi/omni_hats_format.h:
 *   0x0000           [64 B]      OmniHeader (magic="OMNI\0\0\0\x01", IEEE CRC32)
 *   0x0040..0x0FFF   [4,032 B]   Zero padding
 *   0x1000 (4 KiB)   [W B]       WEIGHTS section (e.g. verbatim RAD2 container -> zero-copy mmap)
 *   ...    (4 KiB)   [...]       Optional TOKENIZER, DRAFTER, CONFIG, HATS sections
 *   ...    (4 KiB)   [M B]       MANIFEST JSON (artifact_version, hardware.profiles[], hats_profiles)
 *   dir_off (4 KiB)  [S * 128 B] OmniSectionEntry[section_count]
 *   EOF - 64         [64 B]      OmniFooter (magic="OMNIFTR\x01", Merkle SHA-256)
 */
#pragma once

#include "../../abi/omni_hats_format.h"
#include "../rad_internal.h"
#include "../util/json.h"

#include <cstdint>
#include <string>
#include <vector>

namespace rad {

struct OmniSectionInfo {
    uint32_t    section_type             = 0;
    uint32_t    flags                    = 0;
    std::string name;
    uint32_t    section_artifact_version = 0;
    uint64_t    offset                   = 0;
    uint64_t    size                     = 0;
    uint64_t    padded_size              = 0;
    uint64_t    generation               = 0;
    uint8_t     sha256[32]               = {0};

    bool is_default()       const { return (flags & OMNI_SEC_FLAG_DEFAULT) != 0; }
    bool is_rad_container() const { return (flags & OMNI_SEC_FLAG_RAD_CONTAINER) != 0; }
    bool is_tombstone()     const { return (flags & OMNI_SEC_FLAG_TOMBSTONE) != 0; }
    std::string sha256_hex() const;
};

struct OmniHardwareProfile {
    std::string name;
    double      min_vram_gb         = 0.0;
    double      min_system_ram_gb   = 0.0;
    std::string mode;
    std::string quant;
    int64_t     recommended_context = 0;
    std::string notes;
};

bool        omni_is_magic(const void* data, size_t size);
bool        omni_file_is_magic(const std::string& path);
const char* omni_section_type_name(uint32_t section_type);

class OmniFile {
public:
    OmniFile() = default;
    ~OmniFile();
    OmniFile(const OmniFile&) = delete;
    OmniFile& operator=(const OmniFile&) = delete;

    /* Open and verify header CRC32, footer Merkle SHA-256, section bounds/alignment, and metadata
     * sections (MANIFEST + HATS SHA-256). Set `verify_all_sections=true` to also stream-hash the
     * full WEIGHTS section (used by `omni-cvec verify` and tests).
     * Fails closed if a sibling `<path>.omnipatch-rollback` transaction journal exists. */
    int open(const std::string& path, bool verify_all_sections = false, std::string* err = nullptr);

    /* Open and verify from an already-open caller-owned file descriptor (never closed by OmniFile).
     * Used by lock-first `omni-cvec patch` and `omni-cvec recover` while holding `LOCK_EX`. */
    int open_fd(int fd, const std::string& path, bool verify_all_sections = false,
                std::string* err = nullptr, bool take_shared_lock = false,
                bool check_rollback_journal = true);

    /* Canonical sibling rollback journal path for an .omni container (`<path>.omnipatch-rollback`). */
    static std::string rollback_journal_path(const std::string& path);

    void close();

    bool is_open() const { return fd_ >= 0; }
    const std::string& path() const { return path_; }
    uint64_t           file_size() const { return file_size_; }
    const OmniHeader&  header() const { return hdr_; }
    const OmniFooter&  footer() const { return ftr_; }
    uint32_t           artifact_version() const { return ftr_.artifact_version; }
    const std::string& artifact_semver()  const { return artifact_semver_; }
    const std::string& manifest_text()    const { return manifest_text_; }
    const Json&        manifest()         const { return manifest_; }
    std::string        directory_sha256_hex() const;

    const std::vector<OmniSectionInfo>& sections() const { return sections_; }
    const OmniSectionInfo* find_section(uint32_t section_type,
                                        const std::string& name = "") const;
    const OmniSectionInfo* weights_section() const { return find_section(OMNI_SEC_WEIGHTS); }
    const OmniSectionInfo* tokenizer_section() const { return find_section(OMNI_SEC_TOKENIZER); }
    const OmniSectionInfo* drafter_section() const { return find_section(OMNI_SEC_DRAFTER); }
    const OmniSectionInfo* default_hats_section() const;
    std::vector<const OmniSectionInfo*> hats_sections() const;
    const OmniSectionInfo* default_npack_section() const;
    std::vector<const OmniSectionInfo*> npack_sections() const;
    const OmniSectionInfo* default_nsock_section() const;
    std::vector<const OmniSectionInfo*> nsock_sections() const;

    const std::vector<OmniHardwareProfile>& hardware_profiles() const { return hw_profiles_; }

    /* Read an entire section's logical payload bytes (verifying SHA-256 when verify_sha256=true). */
    int read_section_bytes(const OmniSectionInfo& sec, std::vector<uint8_t>* out,
                           bool verify_sha256 = true, std::string* err = nullptr) const;

    /* Compute whole-file SHA-256 directly over this open, locked file descriptor (zero reopen TOCTOU). */
    int hash_whole_file(std::string* hex_out, std::string* err = nullptr) const;

    /* Access raw underlying fd (read-only consumers & same-fd stat/identity checks). */
    int fd() const { return fd_; }

private:
    int verify_section_sha256(const OmniSectionInfo& sec, std::string* err) const;

    std::string                      path_;
    int                              fd_        = -1;
    bool                             owns_fd_   = false;
    bool                             locked_sh_ = false;
    uint64_t                         file_size_ = 0;
    OmniHeader                       hdr_{};
    OmniFooter                       ftr_{};
    std::vector<OmniSectionInfo>     sections_;
    std::string                      manifest_text_;
    Json                             manifest_;
    std::string                      artifact_semver_;
    std::vector<OmniHardwareProfile> hw_profiles_;
};

/* ================================================================== writer / mutators */

struct OmniHatsInput {
    std::string name;        /* logical profile name, e.g. "default", "coding" */
    std::string path;        /* path to standalone .hats v1.0 file */
    bool        is_default = false;
};

struct OmniNpackInput {
    std::string name;        /* logical pack/socket name, e.g. "coding-core", "qwen4" */
    std::string path;        /* path to standalone .npack (NPK1) or .nsock (NSK1) file */
    bool        is_default = false;
};

struct OmniPackOptions {
    std::string                 out_path;
    std::string                 weights_path;      /* .rad container (required unless metadata-only) */
    std::string                 weights_name = "weights";
    std::vector<OmniHatsInput>  hats;
    std::vector<OmniNpackInput> npacks;            /* optional embedded OMNI_SEC_NPACK (8) bundles */
    std::vector<OmniNpackInput> nsocks;            /* optional embedded OMNI_SEC_NSOCK (9) sockets */
    uint32_t                    artifact_version = 1;
    std::string                 artifact_semver  = "1.0.0";
    std::string                 model_name;
    std::string                 arch_id;
    std::string                 quant;
    Json                        hardware;          /* optional JSON object with profiles[] */
    uint32_t                    section_align    = OMNI_SECTION_ALIGN;
    uint64_t                    created_epoch    = 0; /* 0 = current UTC epoch */
};

/* Stream-pack a .rad container + optional .hats bundles + manifest into a verified .omni v1.0 file. */
int omni_pack(const OmniPackOptions& opts, std::string* err = nullptr);

/* Append or replace a named .hats section inside an existing .omni container without rewriting the
 * WEIGHTS section at offset 4096. When `out_path` is empty or equals `omni_path`, updates in-place
 * in O(MB) time; otherwise clones prefix + appends into `out_path`. Automatically bumps
 * `artifact_version` to `old + 1` (or `new_version` if >= 1) and increments `generation`. */
int omni_cvec_add(const std::string& omni_path, const std::string& hats_path,
                  const std::string& name, bool set_default, const std::string& out_path,
                  uint32_t new_version = 0, std::string* err = nullptr);

/* Remove a named .hats section from an existing .omni container's active directory & manifest
 * without touching the WEIGHTS section at offset 4096 (append-only directory/footer update). */
int omni_cvec_remove(const std::string& omni_path, const std::string& name,
                     const std::string& out_path, uint32_t new_version = 0,
                     std::string* err = nullptr);

/* Extract a named (or default if name empty) embedded .hats section verbatim to `out_path`,
 * verifying both section SHA-256 and inner .hats SHA-256. */
int omni_cvec_extract(const std::string& omni_path, const std::string& name,
                      const std::string& out_path, std::string* err = nullptr);

}  /* namespace rad */
