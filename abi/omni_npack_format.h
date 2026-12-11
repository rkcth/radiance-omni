/* omni_npack_format.h -- Frozen binary layouts for .npack (NPK1) and .nsock (NSK1) containers
 * and FlowGate prefix-state persistence structs.
 *
 * OMNI-ONLY — DO NOT UPSTREAM
 *
 * Pure C11 / C++20 header with fixed-width little-endian structs and compile-time size,
 * alignment, and offset checks. Does NOT modify abi/rad_abi.h or RAD_ABI_VERSION (ABI 50 remains
 * 100% unchanged).
 *
 * Wire layout (little-endian, 64-byte aligned, matching qwen4_hats_v3/npack_v1/npk1_format.py):
 *   [0 .. 64)                      NpackHeader (64 B exact)
 *   [64 .. 64 + manifest_size)     UTF-8 JSON Manifest + NUL padding to 8 B boundary
 *   [tensor_table_offset ..)       NpackTensorDesc[T] (T * 128 B exact) + NUL padding to 64 B
 *   [data_offset .. total - 64)    64-byte-aligned C-contiguous row-major tensor payloads
 *   [total - 64 .. total)          NpackFooter (64 B exact, SHA-256 over [0 .. total - 64))
 *
 * A standalone .npack (NPK1) or .nsock (NSK1) file is byte-for-byte identical to an
 * OMNI_SEC_NPACK (8) or OMNI_SEC_NSOCK (9) section embedded inside an .omni bundle.
 */
#ifndef RADIANCE_OMNI_NPACK_FORMAT_H
#define RADIANCE_OMNI_NPACK_FORMAT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ================================================================== NPK1 / NSK1 containers */

#define NPACK_MAGIC_STR          "NPK1\0\0\0\x01"
#define NPACK_FOOTER_MAGIC_STR   "NPK1FTR\x01"
#define NSOCK_MAGIC_STR          "NSK1\0\0\0\x01"
#define NSOCK_FOOTER_MAGIC_STR   "NSK1FTR\x01"

#define NPACK_FORMAT_MAJOR_V1    1u
#define NPACK_FORMAT_MINOR_V0    0u
#define NPACK_FORMAT_MINOR_V1    1u
#define NPACK_TENSOR_ALIGN       64u

/* NpackHeader::flags bitmask */
#define NPK_FLAG_HAS_ENGRAM       (1u << 0)  /* Pillar 2 sparse n-gram sidecar */
#define NPK_FLAG_HAS_KVMEM        (1u << 1)  /* Pillar 3 semantic KV bank + NULL */
#define NPK_FLAG_HAS_CVEC         (1u << 2)  /* Pillar 1 residual CVEC directions */
#define NPK_FLAG_HAS_CAST_GATE    (1u << 3)  /* Turn-level CAST router gate */
#define NPK_FLAG_PER_STREAM       (1u << 4)  /* hc > 1 multi-stream (e.g. Qwen4 hc=4) */
#define NPK_FLAG_VOCAB_EXACT_HT   (1u << 5)  /* Exact open-addressed u64 hash table */
#define NPK_FLAG_VOCAB_HASH2      (1u << 6)  /* Dual-hash bucket mode */
#define NPK_FLAG_KVMEM_LOWRANK    (1u << 7)  /* Optional q_proj / v_proj matrices */
#define NPK_FLAG_UTF8_DUAL_HASH   (1u << 8)  /* Tokenizer-agnostic UTF-8 (exact + ASCII casefold) */
#define NPK_FLAG_RING_BUS_512     (1u << 9)  /* Universal d_ring=512 Ring Bus (Socket Adapter) */
#define NPK_FLAG_FLOW_GATE        (1u << 10) /* Per-Flow / Phase-Transition boundary + EMA gate */
#define NPK_FLAG_IS_SOCKET        (1u << 11) /* NSK1 Universal Ring Socket Adapter container */
#define NPK_FLAG_KNOWN_MASK       ((1u << 12) - 1u)

/* NpackTensorDesc::dtype codes (little-endian wire values) */
enum NpackDtype {
    NPK_DTYPE_F32  = 0,
    NPK_DTYPE_F16  = 1,
    NPK_DTYPE_BF16 = 2,
    NPK_DTYPE_I32  = 4,
    NPK_DTYPE_I64  = 5,
    NPK_DTYPE_U64  = 7,
    NPK_DTYPE_U8   = 8,
};

typedef struct NpackHeader {
    uint8_t  magic[8];            /* "NPK1\0\0\0\x01" or "NSK1\0\0\0\x01" */
    uint16_t format_major;        /* 1 */
    uint16_t format_minor;        /* 0 or 1 */
    uint32_t artifact_version;    /* >= 1, monotonic */
    uint32_t flags;               /* NPK_FLAG_* bitmask */
    uint32_t tensor_count;        /* T */
    uint64_t manifest_offset;     /* 64 */
    uint64_t manifest_size;       /* UTF-8 JSON byte length */
    uint64_t tensor_table_offset; /* align_up(manifest_offset + manifest_size, 8) */
    uint64_t data_offset;         /* align_up(tensor_table_offset + T * 128, 64) */
    uint64_t total_size;          /* exact total file size (64-byte aligned) */
} NpackHeader;                    /* 64 bytes */

typedef struct NpackTensorDesc {
    char     name[64];            /* ASCII, NUL-padded (1..63 bytes + NUL) */
    uint32_t dtype;               /* enum NpackDtype */
    uint32_t ndim;                /* 1..4 */
    uint32_t flags;               /* per-tensor flags (0 in v1) */
    uint32_t reserved0;           /* 0 */
    uint64_t shape[4];            /* C-contiguous row-major; unused dims 0 */
    uint64_t data_offset;         /* absolute byte offset (% 64 == 0) */
    uint64_t byte_size;           /* exact payload byte size */
} NpackTensorDesc;                /* 128 bytes */

typedef struct NpackFooter {
    uint8_t  footer_magic[8];     /* "NPK1FTR\x01" or "NSK1FTR\x01" */
    uint32_t artifact_version;    /* mirrors header.artifact_version */
    uint32_t flags;               /* mirrors header.flags */
    uint8_t  content_sha256[32];  /* SHA-256(bytes[0 .. total_size - 64)) */
    uint64_t total_size;          /* mirrors header.total_size */
    uint64_t reserved;            /* 0 */
} NpackFooter;                    /* 64 bytes */

/* ================================================================== FlowGate prefix state */

#define NPK_PREFIX_ROLLING_BYTES  96u
#define NPK_FSM_MAX_DEPTH         8u
#define NPK_FLOW_MAX_RINGS        16u

/* RadNpackPrefixStateTierA::fsm_flags bitmask */
#define NPK_FSM_OVERFLOW          (1u << 0)  /* nesting > 8: fail-closed, forces active_mask = 0 */
#define NPK_FSM_IN_FENCE          (1u << 1)  /* inside fenced code block */
#define NPK_FSM_IN_THINK          (1u << 2)  /* inside <think>...</think> */
#define NPK_FSM_IN_TOOL           (1u << 3)  /* inside <tool_call>...</tool_call> */
#define NPK_FSM_IN_HARNESS        (1u << 4)  /* inside <nn_completion> or harness tool hint */
#define NPK_FSM_ROLLING_SATURATED (1u << 5)  /* 96 B rolling window shifted out left prefix */

/* Structural tag codes stored in RadNpackPrefixStateTierA::fsm_tag_stack[8] */
#define NPK_TAG_NONE              0u
#define NPK_TAG_FENCE             1u
#define NPK_TAG_THINK             2u
#define NPK_TAG_TOOL_CALL         3u
#define NPK_TAG_NN_COMPLETION     4u

/* Fixed-size POD persisted in radpcs checkpoint metadata & RAD_KV_CONV spec_node snapshots. */
typedef struct RadNpackPrefixStateTierA {
    uint8_t  rolling_bytes[96];   /* 96 B rolling UTF-8 suffix window */
    uint8_t  rolling_len;         /* valid bytes in [0..96] */
    uint8_t  fsm_depth;           /* active nesting depth in [0..8] */
    uint8_t  fsm_flags;           /* NPK_FSM_* bitmask (bit 0 = OVERFLOW fail-closed) */
    uint8_t  reserved0;           /* 0 */
    uint8_t  fsm_tag_stack[8];    /* fixed-depth=8 tag/fence type stack */
    uint32_t active_mask;         /* current Tier-A ring bitmask (0 on OVERFLOW) */
    uint8_t  pad[16];             /* reserved / alignment headroom */
} RadNpackPrefixStateTierA;       /* 128 bytes */

typedef struct RadNpackPrefixStateFull {
    RadNpackPrefixStateTierA a;   /* 128 B */
    float    flow_ema[16];        /* 64 B: per-ring Tier-B EMA scores */
} RadNpackPrefixStateFull;        /* 192 bytes */

/* ================================================================== compile-time layout checks */

#ifdef __cplusplus
#define NPK_STATIC_ASSERT(cond, msg) static_assert((cond), msg)
#define NPK_ALIGNOF(T) alignof(T)
#else
#define NPK_STATIC_ASSERT(cond, msg) _Static_assert((cond), msg)
#define NPK_ALIGNOF(T) _Alignof(T)
#endif

NPK_STATIC_ASSERT(sizeof(NpackHeader)              == 64,  "NpackHeader must be 64 bytes");
NPK_STATIC_ASSERT(sizeof(NpackTensorDesc)          == 128, "NpackTensorDesc must be 128 bytes");
NPK_STATIC_ASSERT(sizeof(NpackFooter)              == 64,  "NpackFooter must be 64 bytes");
NPK_STATIC_ASSERT(sizeof(RadNpackPrefixStateTierA) == 128, "RadNpackPrefixStateTierA must be 128 bytes");
NPK_STATIC_ASSERT(sizeof(RadNpackPrefixStateFull)  == 192, "RadNpackPrefixStateFull must be 192 bytes");

NPK_STATIC_ASSERT(NPK_ALIGNOF(NpackHeader)              == NPK_ALIGNOF(uint64_t), "NpackHeader alignment");
NPK_STATIC_ASSERT(NPK_ALIGNOF(NpackTensorDesc)          == NPK_ALIGNOF(uint64_t), "NpackTensorDesc alignment");
NPK_STATIC_ASSERT(NPK_ALIGNOF(NpackFooter)              == NPK_ALIGNOF(uint64_t), "NpackFooter alignment");
NPK_STATIC_ASSERT(NPK_ALIGNOF(RadNpackPrefixStateTierA) == NPK_ALIGNOF(uint32_t), "RadNpackPrefixStateTierA alignment");
NPK_STATIC_ASSERT(NPK_ALIGNOF(RadNpackPrefixStateFull)  == NPK_ALIGNOF(float),    "RadNpackPrefixStateFull alignment");

NPK_STATIC_ASSERT(offsetof(NpackHeader, manifest_offset)       == 24,  "NpackHeader::manifest_offset");
NPK_STATIC_ASSERT(offsetof(NpackHeader, total_size)            == 56,  "NpackHeader::total_size");
NPK_STATIC_ASSERT(offsetof(NpackTensorDesc, dtype)             == 64,  "NpackTensorDesc::dtype");
NPK_STATIC_ASSERT(offsetof(NpackTensorDesc, shape)             == 80,  "NpackTensorDesc::shape");
NPK_STATIC_ASSERT(offsetof(NpackTensorDesc, data_offset)       == 112, "NpackTensorDesc::data_offset");
NPK_STATIC_ASSERT(offsetof(NpackTensorDesc, byte_size)         == 120, "NpackTensorDesc::byte_size");
NPK_STATIC_ASSERT(offsetof(NpackFooter, content_sha256)        == 16,  "NpackFooter::content_sha256");
NPK_STATIC_ASSERT(offsetof(NpackFooter, total_size)            == 48,  "NpackFooter::total_size");
NPK_STATIC_ASSERT(offsetof(RadNpackPrefixStateTierA, active_mask) == 108, "RadNpackPrefixStateTierA::active_mask");
NPK_STATIC_ASSERT(offsetof(RadNpackPrefixStateFull, flow_ema)  == 128, "RadNpackPrefixStateFull::flow_ema");

#undef NPK_STATIC_ASSERT
#undef NPK_ALIGNOF

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif /* RADIANCE_OMNI_NPACK_FORMAT_H */
