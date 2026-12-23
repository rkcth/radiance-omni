/* omni_hats_format.h -- Frozen binary layouts for .hats v1.0 and .omni v1.0 containers.
 *
 * Pure C11 / C++20 header with fixed-width little-endian structs and compile-time size checks.
 * Does NOT modify abi/rad_abi.h or RAD_ABI_VERSION (ABI 46 remains 100% unchanged).
 *
 * A standalone .hats file is byte-for-byte identical to an OMNI_SEC_HATS section embedded inside
 * an .omni file. All tensor shapes in .hats are C-contiguous row-major (no GGUF dim reversal).
 */
#ifndef RADIANCE_OMNI_HATS_FORMAT_H
#define RADIANCE_OMNI_HATS_FORMAT_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ================================================================== .hats v1.0 */

#define HATS_MAGIC_STR          "HATS\0\0\0\x01"
#define HATS_FOOTER_MAGIC_STR   "HATSFTR\x01"
#define HATS_FORMAT_MAJOR_V1    1u
#define HATS_FORMAT_MINOR_V0    0u
#define HATS_TENSOR_ALIGN       64u

/* HatsHeader::flags bitmask */
#define HATS_FLAG_PER_STREAM       (1u << 0)
#define HATS_FLAG_HAS_OOD          (1u << 1)
#define HATS_FLAG_HAS_TOKEN_GATES  (1u << 2)
#define HATS_FLAG_HAS_CONDITIONAL  (1u << 3)
#define HATS_FLAG_HAS_THINK_EXIT   (1u << 4)
#define HATS_FLAG_HAS_TTC_ROUTE_N  (1u << 5)
#define HATS_FLAG_HAS_DRAFT_CVEC   (1u << 6)  /* OMNI-ONLY -- DO NOT UPSTREAM */

/* HatsTensorDesc::dtype codes */
enum HatsDtype {
    HATS_DTYPE_F32  = 0,
    HATS_DTYPE_F16  = 1,
    HATS_DTYPE_BF16 = 2,
    HATS_DTYPE_F64  = 3,
    HATS_DTYPE_I32  = 4,
    HATS_DTYPE_I64  = 5,
    HATS_DTYPE_U8   = 6,
};

typedef struct HatsHeader {
    uint8_t  magic[8];            /* "HATS\0\0\0\x01" */
    uint16_t format_major;        /* 1 */
    uint16_t format_minor;        /* 0 */
    uint32_t artifact_version;    /* >= 1, monotonic (e.g. 1, 2, 3...) */
    uint32_t flags;               /* HATS_FLAG_* bitmask */
    uint32_t tensor_count;        /* T */
    uint64_t manifest_offset;     /* 64 */
    uint64_t manifest_size;       /* UTF-8 JSON byte length */
    uint64_t tensor_table_offset; /* align_up(manifest_offset + manifest_size, 8) */
    uint64_t data_offset;         /* align_up(tensor_table_offset + T*128, 64) */
    uint64_t total_size;          /* exact total file size (64-byte aligned) */
} HatsHeader;                     /* 64 bytes */

typedef struct HatsTensorDesc {
    char     name[64];            /* UTF-8, NUL-padded (max 63 bytes + NUL) */
    uint16_t dtype;               /* HatsDtype enum */
    uint16_t ndim;                /* 1..4 */
    uint32_t flags;               /* 0 */
    uint64_t shape[4];            /* C-contiguous row-major; unused dims 0 */
    uint64_t data_offset;         /* absolute byte offset (% 64 == 0) */
    uint64_t byte_size;           /* exact payload byte size */
    uint64_t reserved;            /* 0 */
} HatsTensorDesc;                 /* 128 bytes */

typedef struct HatsFooter {
    uint8_t  footer_magic[8];     /* "HATSFTR\x01" */
    uint32_t artifact_version;    /* mirrors header.artifact_version */
    uint32_t flags;               /* mirrors header.flags */
    uint8_t  content_sha256[32];  /* SHA-256(bytes[0 .. total_size - 64)) */
    uint64_t total_size;          /* mirrors header.total_size */
    uint64_t reserved;            /* 0 */
} HatsFooter;                     /* 64 bytes */

/* ================================================================== .omni v1.0 */

#define OMNI_MAGIC_STR          "OMNI\0\0\0\x01"
#define OMNI_FOOTER_MAGIC_STR   "OMNIFTR\x01"
#define OMNI_FORMAT_MAJOR_V1    1u
#define OMNI_FORMAT_MINOR_V0    0u
#define OMNI_SECTION_ALIGN      4096u
#define OMNI_ALIGN_2M           (2u * 1024u * 1024u)

/* OmniHeader::flags bitmask */
#define OMNI_FLAG_HAS_WEIGHTS     (1u << 0)
#define OMNI_FLAG_HAS_TOKENIZER   (1u << 1)
#define OMNI_FLAG_HAS_DRAFTER     (1u << 2)
#define OMNI_FLAG_HAS_HATS        (1u << 3)
#define OMNI_FLAG_FOOTER_ONLY     (1u << 4)
#define OMNI_FLAG_HAS_NPACK       (1u << 5) /* OMNI-ONLY — DO NOT UPSTREAM */
#define OMNI_FLAG_HAS_NSOCK       (1u << 6) /* OMNI-ONLY — DO NOT UPSTREAM */

/* OmniSectionEntry::section_type codes */
enum OmniSectionType {
    OMNI_SEC_WEIGHTS   = 1,
    OMNI_SEC_TOKENIZER = 2,
    OMNI_SEC_DRAFTER   = 3,
    OMNI_SEC_HATS      = 4,
    OMNI_SEC_MANIFEST  = 5,
    OMNI_SEC_CONFIG    = 6,
    OMNI_SEC_CUSTOM    = 7,
    OMNI_SEC_NPACK     = 8, /* Embedded NPK1 .npack/.ring bundle (OMNI-ONLY) */
    OMNI_SEC_NSOCK     = 9, /* Embedded NSK1 .nsock Socket Adapter (OMNI-ONLY) */
};

/* OmniSectionEntry::flags bitmask */
#define OMNI_SEC_FLAG_DEFAULT        (1u << 0)
#define OMNI_SEC_FLAG_RAD_CONTAINER  (1u << 1)
#define OMNI_SEC_FLAG_TOMBSTONE      (1u << 2)

typedef struct OmniHeader {
    uint8_t  magic[8];             /* "OMNI\0\0\0\x01" */
    uint16_t format_major;         /* 1 */
    uint16_t format_minor;         /* 0 */
    uint32_t artifact_version;     /* >= 1, monotonic */
    uint32_t flags;                /* OMNI_FLAG_* bitmask */
    uint32_t section_align;        /* 4096 (or 2097152) */
    uint64_t created_epoch;        /* Unix UTC seconds */
    uint64_t weights_offset;       /* 4096 (or 0 if no weights) */
    uint64_t weights_size;         /* exact WEIGHTS section byte size */
    uint64_t latest_footer_offset; /* file_size - 64 (hint; EOF-64 is authoritative) */
    uint32_t header_crc32;         /* IEEE CRC32 of bytes [0x00 .. 0x38) */
    uint32_t reserved;             /* 0 */
} OmniHeader;                      /* 64 bytes */

typedef struct OmniSectionEntry {
    uint32_t section_type;             /* OmniSectionType enum */
    uint32_t flags;                    /* OMNI_SEC_FLAG_* bitmask */
    char     name[48];                 /* UTF-8, NUL-padded */
    uint32_t section_artifact_version; /* e.g., embedded .hats artifact_version */
    uint32_t reserved;                 /* 0 */
    uint64_t offset;                   /* % section_align == 0 */
    uint64_t size;                     /* exact logical payload size */
    uint64_t padded_size;              /* align_up(size, section_align) */
    uint64_t generation;               /* monotonic append generation (1, 2, 3...) */
    uint8_t  sha256[32];               /* SHA-256(section[offset .. offset + size)) */
} OmniSectionEntry;                    /* 128 bytes */

typedef struct OmniFooter {
    uint8_t  footer_magic[8];      /* "OMNIFTR\x01" */
    uint16_t format_major;         /* 1 */
    uint16_t format_minor;         /* 0 */
    uint32_t artifact_version;     /* authoritative monotonic container version */
    uint64_t directory_offset;     /* % section_align == 0 */
    uint32_t directory_size;       /* section_count * 128 */
    uint32_t section_count;        /* active sections */
    uint8_t  directory_sha256[32]; /* SHA-256(footer[0..32) || dir_bytes) */
} OmniFooter;                      /* 64 bytes */

#ifdef __cplusplus
static_assert(sizeof(HatsHeader)       == 64,  "HatsHeader must be 64 bytes");
static_assert(sizeof(HatsTensorDesc)   == 128, "HatsTensorDesc must be 128 bytes");
static_assert(sizeof(HatsFooter)       == 64,  "HatsFooter must be 64 bytes");
static_assert(sizeof(OmniHeader)       == 64,  "OmniHeader must be 64 bytes");
static_assert(sizeof(OmniSectionEntry) == 128, "OmniSectionEntry must be 128 bytes");
static_assert(sizeof(OmniFooter)       == 64,  "OmniFooter must be 64 bytes");
#else
_Static_assert(sizeof(HatsHeader)       == 64,  "HatsHeader must be 64 bytes");
_Static_assert(sizeof(HatsTensorDesc)   == 128, "HatsTensorDesc must be 128 bytes");
_Static_assert(sizeof(HatsFooter)       == 64,  "HatsFooter must be 64 bytes");
_Static_assert(sizeof(OmniHeader)       == 64,  "OmniHeader must be 64 bytes");
_Static_assert(sizeof(OmniSectionEntry) == 128, "OmniSectionEntry must be 128 bytes");
_Static_assert(sizeof(OmniFooter)       == 64,  "OmniFooter must be 64 bytes");
#endif

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif /* RADIANCE_OMNI_HATS_FORMAT_H */
