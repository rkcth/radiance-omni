/* omni_patch_format.h -- Frozen little-endian wire layout for .omnipatch v1 delta updaters.
 *
 * OMNI-ONLY — DO NOT UPSTREAM (Omni-Only: true (do not upstream))
 *
 * Pure C11 / C++20 header with fixed-width little-endian structs and compile-time size/offset
 * assertions. Does NOT modify abi/rad_abi.h or RAD_ABI_VERSION.
 *
 * Wire layout:
 *   Offset 0x0000          [256 B]       OmniPatchHeader (magic="OMNIPTC1", CRC32 over [0..248))
 *   Offset 0x0100          [M_meta B]    PatchManifest JSON (UTF-8, 1 <= meta_size <= 1 MiB)
 *   Offset ops_offset      [K * 128 B]   OmniPatchOp[op_count] (8-byte aligned, 1 <= K <= 256)
 *   Offset payloads_offset [P B]         Concatenated raw section payloads (64-byte aligned)
 *   Offset EOF - 64        [64 B]        OmniPatchFooter (magic="OMPTFTR1", SHA-256 over [0..EOF-64))
 */
#ifndef RADIANCE_OMNI_PATCH_FORMAT_H
#define RADIANCE_OMNI_PATCH_FORMAT_H

#include "omni_hats_format.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifdef __cplusplus
#define OMNI_PATCH_STATIC_ASSERT(cond, msg) static_assert((cond), msg)
#else
#define OMNI_PATCH_STATIC_ASSERT(cond, msg) _Static_assert((cond), msg)
#endif

#define OMNIPATCH_MAGIC_STR          "OMNIPTC1"
#define OMNIPATCH_FOOTER_MAGIC_STR   "OMPTFTR1"
#define OMNIPATCH_ROLLBACK_MAGIC_STR "OMPRLBK1"
#define OMNIPATCH_FORMAT_MAJOR_V1    1u
#define OMNIPATCH_FORMAT_MINOR_V0    0u
#define OMNIPATCH_MAX_OPS            256u
#define OMNIPATCH_MAX_META_BYTES     (1u << 20)    /* 1 MiB */
#define OMNIPATCH_MAX_TOTAL_BYTES    (64u << 20)   /* 64 MiB hard cap */

enum OmniPatchOpKind {
    OMNIPATCH_OP_UPSERT_SECTION   = 1, /* Write new/updated payload bytes in exact op order */
    OMNIPATCH_OP_REMOVE_SECTION   = 2, /* Wildcard mode only: omit named section from active directory */
    OMNIPATCH_OP_SET_FLAGS        = 3, /* Wildcard mode only: update flags without changing payload */
    OMNIPATCH_OP_RELOCATE_SECTION = 4, /* Copy unchanged trailing section bytes from verified rollback image */
};

#define OMNIPATCH_FLAG_EXACT_SOURCE_DIR  (1u << 0) /* Exact-source canonical reconstruction */
#define OMNIPATCH_FLAG_WILDCARD_SOURCE   (1u << 1) /* Applies to any container matching base weights */
#define OMNIPATCH_FLAG_KNOWN_MASK        (OMNIPATCH_FLAG_EXACT_SOURCE_DIR | OMNIPATCH_FLAG_WILDCARD_SOURCE)

#define OMNI_SEC_FLAG_KNOWN_MASK         (OMNI_SEC_FLAG_DEFAULT | OMNI_SEC_FLAG_RAD_CONTAINER | OMNI_SEC_FLAG_TOMBSTONE)

typedef struct OmniPatchHeader {
    uint8_t  magic[8];                  /* [0x00] "OMNIPTC1" */
    uint16_t format_major;              /* [0x08] 1 */
    uint16_t format_minor;              /* [0x0A] 0 */
    uint32_t container_abi;             /* [0x0C] Required .omni container format_major (1) */
    uint32_t flags;                     /* [0x10] OMNIPATCH_FLAG_* (exactly one of EXACT or WILDCARD) */
    uint32_t op_count;                  /* [0x14] K (1 <= K <= 256) */
    uint32_t source_artifact_version;   /* [0x18] Required source version (>0 if EXACT; 0=any if WILDCARD) */
    uint32_t target_artifact_version;   /* [0x1C] Authoritative new artifact_version (>= 1) */
    uint64_t base_weights_offset;       /* [0x20] Must equal target .omni hdr.weights_offset (4096) */
    uint64_t base_weights_size;         /* [0x28] Must equal target .omni hdr.weights_size */
    uint8_t  base_weights_sha256[32];   /* [0x30] Exact SHA-256 of untouched WEIGHTS [weights_offset..+size) */
    uint8_t  source_dir_sha256[32];     /* [0x50] Required source directory_sha256 if EXACT; all-0 if WILDCARD */
    uint8_t  target_dir_sha256[32];     /* [0x70] Required post-patch directory_sha256 if EXACT; all-0 if WILDCARD */
    char     min_engine_semver[32];     /* [0x90] NUL-terminated ASCII semver (e.g. "3.2.0") */
    char     target_artifact_semver[32];/* [0xB0] NUL-terminated ASCII semver (e.g. "3.2.0") */
    uint64_t meta_offset;               /* [0xD0] Must equal 256 */
    uint64_t meta_size;                 /* [0xD8] PatchManifest JSON bytes (1..OMNIPATCH_MAX_META_BYTES) */
    uint64_t ops_offset;                /* [0xE0] Must equal align_up(meta_offset + meta_size, 8) */
    uint64_t payloads_offset;           /* [0xE8] Must equal align_up(ops_offset + op_count * 128, 64) */
    uint64_t total_size;                /* [0xF0] Exact .omnipatch file size (<= OMNIPATCH_MAX_TOTAL_BYTES) */
    uint32_t header_crc32;              /* [0xF8] IEEE 802.3 CRC32 over bytes [0x00 .. 0xF8) */
    uint32_t reserved;                  /* [0xFC] Must be 0 */
} OmniPatchHeader;                      /* Exact 256 bytes */

typedef struct OmniPatchOp {
    uint32_t op_kind;                   /* [0x00] OmniPatchOpKind (1..4) */
    uint32_t section_type;              /* [0x04] OmniSectionType (OMNI_SEC_WEIGHTS ALWAYS FORBIDDEN) */
    uint32_t section_flags;             /* [0x08] OMNI_SEC_FLAG_* (unknown bits rejected) */
    uint32_t section_artifact_version;  /* [0x0C] e.g. embedded .hats artifact_version */
    char     name[48];                  /* [0x10] UTF-8 NUL-padded section name (memchr '\0' required, non-empty) */
    uint64_t payload_offset;            /* [0x40] Absolute offset inside .omnipatch (0 for non-UPSERT) */
    uint64_t payload_size;              /* [0x48] Exact payload byte size (0 for REMOVE/SET_FLAGS; expected size for RELOCATE) */
    uint8_t  payload_sha256[32];        /* [0x50] SHA-256 of payload (UPSERT & RELOCATE; all-0 for REMOVE/SET_FLAGS) */
    uint64_t target_generation;         /* [0x70] Explicit section generation in target directory (>= 1 for EXACT; 0=auto+1 for WILDCARD) */
    uint64_t reserved;                  /* [0x78] Must be 0 */
} OmniPatchOp;                          /* Exact 128 bytes */

typedef struct OmniPatchFooter {
    uint8_t  footer_magic[8];           /* [0x00] "OMPTFTR1" */
    uint16_t format_major;              /* [0x08] Must mirror header.format_major (1) */
    uint16_t format_minor;              /* [0x0A] Must mirror header.format_minor (0) */
    uint32_t target_artifact_version;   /* [0x0C] Must mirror header.target_artifact_version */
    uint8_t  patch_sha256[32];          /* [0x10] SHA-256(patch[0 .. total_size - 64)) */
    uint64_t total_size;                /* [0x30] Must mirror header.total_size */
    uint64_t reserved;                  /* [0x38] Must be 0 */
} OmniPatchFooter;                      /* Exact 64 bytes */

/* Fixed header prefix for <model.omni>.omnipatch-rollback transaction journal.
 * Followed by orig_tail_size bytes of original tail [tail_base .. orig_file_size)
 * and a trailing 32-byte SHA-256 over [0 .. sizeof(OmniRollbackHeader) + orig_tail_size). */
typedef struct OmniRollbackHeader {
    uint8_t  magic[8];                  /* [0x00] "OMPRLBK1" */
    uint32_t version;                   /* [0x08] 1 */
    uint32_t reserved0;                 /* [0x0C] 0 */
    uint64_t target_dev;                /* [0x10] stat.st_dev of target .omni */
    uint64_t target_ino;                /* [0x18] stat.st_ino of target .omni */
    uint64_t orig_file_size;            /* [0x20] Original target file size before mutation */
    uint64_t tail_base;                 /* [0x28] Start offset of mutable tail */
    uint64_t orig_tail_size;            /* [0x30] orig_file_size - tail_base */
    uint64_t target_file_size;          /* [0x38] Expected new file size after patch (always > 0) */
    uint8_t  orig_header[64];           /* [0x40] Original 64-byte OmniHeader at offset 0 */
    uint8_t  orig_dir_sha256[32];       /* [0x80] Original directory_sha256 */
    uint8_t  target_dir_sha256[32];     /* [0xA0] Target directory_sha256 (always populated) */
    uint32_t target_artifact_version;   /* [0xC0] Expected target artifact_version */
    uint32_t reserved1;                 /* [0xC4] 0 */
    uint64_t reserved2;                 /* [0xC8] 0 */
    uint8_t  target_header[64];         /* [0xD0] Full expected 64-byte post-patch OmniHeader */
    uint8_t  target_whole_sha256[32];   /* [0x110] Expected whole-file SHA-256 (if computed; else 0) */
} OmniRollbackHeader;                   /* Exact 304 bytes */

/* Compile-time size & layout verification */
OMNI_PATCH_STATIC_ASSERT(sizeof(OmniPatchHeader) == 256, "OmniPatchHeader must be 256 bytes");
OMNI_PATCH_STATIC_ASSERT(offsetof(OmniPatchHeader, magic) == 0x00, "OmniPatchHeader.magic offset");
OMNI_PATCH_STATIC_ASSERT(offsetof(OmniPatchHeader, container_abi) == 0x0C, "OmniPatchHeader.container_abi offset");
OMNI_PATCH_STATIC_ASSERT(offsetof(OmniPatchHeader, base_weights_offset) == 0x20, "OmniPatchHeader.base_weights_offset offset");
OMNI_PATCH_STATIC_ASSERT(offsetof(OmniPatchHeader, base_weights_sha256) == 0x30, "OmniPatchHeader.base_weights_sha256 offset");
OMNI_PATCH_STATIC_ASSERT(offsetof(OmniPatchHeader, source_dir_sha256) == 0x50, "OmniPatchHeader.source_dir_sha256 offset");
OMNI_PATCH_STATIC_ASSERT(offsetof(OmniPatchHeader, target_dir_sha256) == 0x70, "OmniPatchHeader.target_dir_sha256 offset");
OMNI_PATCH_STATIC_ASSERT(offsetof(OmniPatchHeader, min_engine_semver) == 0x90, "OmniPatchHeader.min_engine_semver offset");
OMNI_PATCH_STATIC_ASSERT(offsetof(OmniPatchHeader, target_artifact_semver) == 0xB0, "OmniPatchHeader.target_artifact_semver offset");
OMNI_PATCH_STATIC_ASSERT(offsetof(OmniPatchHeader, meta_offset) == 0xD0, "OmniPatchHeader.meta_offset offset");
OMNI_PATCH_STATIC_ASSERT(offsetof(OmniPatchHeader, ops_offset) == 0xE0, "OmniPatchHeader.ops_offset offset");
OMNI_PATCH_STATIC_ASSERT(offsetof(OmniPatchHeader, payloads_offset) == 0xE8, "OmniPatchHeader.payloads_offset offset");
OMNI_PATCH_STATIC_ASSERT(offsetof(OmniPatchHeader, total_size) == 0xF0, "OmniPatchHeader.total_size offset");
OMNI_PATCH_STATIC_ASSERT(offsetof(OmniPatchHeader, header_crc32) == 0xF8, "OmniPatchHeader.header_crc32 offset");
OMNI_PATCH_STATIC_ASSERT(offsetof(OmniPatchHeader, reserved) == 0xFC, "OmniPatchHeader.reserved offset");

OMNI_PATCH_STATIC_ASSERT(sizeof(OmniPatchOp) == 128, "OmniPatchOp must be 128 bytes");
OMNI_PATCH_STATIC_ASSERT(offsetof(OmniPatchOp, op_kind) == 0x00, "OmniPatchOp.op_kind offset");
OMNI_PATCH_STATIC_ASSERT(offsetof(OmniPatchOp, name) == 0x10, "OmniPatchOp.name offset");
OMNI_PATCH_STATIC_ASSERT(offsetof(OmniPatchOp, payload_offset) == 0x40, "OmniPatchOp.payload_offset offset");
OMNI_PATCH_STATIC_ASSERT(offsetof(OmniPatchOp, payload_size) == 0x48, "OmniPatchOp.payload_size offset");
OMNI_PATCH_STATIC_ASSERT(offsetof(OmniPatchOp, payload_sha256) == 0x50, "OmniPatchOp.payload_sha256 offset");
OMNI_PATCH_STATIC_ASSERT(offsetof(OmniPatchOp, target_generation) == 0x70, "OmniPatchOp.target_generation offset");
OMNI_PATCH_STATIC_ASSERT(offsetof(OmniPatchOp, reserved) == 0x78, "OmniPatchOp.reserved offset");

OMNI_PATCH_STATIC_ASSERT(sizeof(OmniPatchFooter) == 64, "OmniPatchFooter must be 64 bytes");
OMNI_PATCH_STATIC_ASSERT(offsetof(OmniPatchFooter, footer_magic) == 0x00, "OmniPatchFooter.footer_magic offset");
OMNI_PATCH_STATIC_ASSERT(offsetof(OmniPatchFooter, patch_sha256) == 0x10, "OmniPatchFooter.patch_sha256 offset");
OMNI_PATCH_STATIC_ASSERT(offsetof(OmniPatchFooter, total_size) == 0x30, "OmniPatchFooter.total_size offset");
OMNI_PATCH_STATIC_ASSERT(offsetof(OmniPatchFooter, reserved) == 0x38, "OmniPatchFooter.reserved offset");

OMNI_PATCH_STATIC_ASSERT(sizeof(OmniRollbackHeader) == 304, "OmniRollbackHeader must be 304 bytes");
OMNI_PATCH_STATIC_ASSERT(offsetof(OmniRollbackHeader, orig_header) == 0x40, "OmniRollbackHeader.orig_header offset");
OMNI_PATCH_STATIC_ASSERT(offsetof(OmniRollbackHeader, orig_dir_sha256) == 0x80, "OmniRollbackHeader.orig_dir_sha256 offset");
OMNI_PATCH_STATIC_ASSERT(offsetof(OmniRollbackHeader, target_dir_sha256) == 0xA0, "OmniRollbackHeader.target_dir_sha256 offset");
OMNI_PATCH_STATIC_ASSERT(offsetof(OmniRollbackHeader, target_header) == 0xD0, "OmniRollbackHeader.target_header offset");
OMNI_PATCH_STATIC_ASSERT(offsetof(OmniRollbackHeader, target_whole_sha256) == 0x110, "OmniRollbackHeader.target_whole_sha256 offset");

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif /* RADIANCE_OMNI_PATCH_FORMAT_H */
