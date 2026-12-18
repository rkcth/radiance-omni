/*
 * OMNI-ONLY — DO NOT UPSTREAM
 *
 * cos_bus_abi_v1.h — Frozen v1.0 C ABI for Radiance Omni COS-USB Co-Processor Bus.
 *
 * Pure C99/C11 + C++ compatible versioned ABI defining:
 *  - Frozen 7-tag v1 ABI tag table: {kb, math, verify, lua, sym, text, music}
 *    mapping 1:1 to observation tags {<kb_out>, ..., <music_out>}
 *  - Separated canonical status enums (CosStatus, CosCode, CosSeverity)
 *  - Per-turn resource ledger configuration & generation-guarded commit structs
 *  - Cloneable CoprocSession C ABI lifecycle (future-proofing llama.cpp & Core 0)
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef COPROC_COS_BUS_ABI_V1_H
#define COPROC_COS_BUS_ABI_V1_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define COS_BUS_ABI_VERSION_MAJOR 1u
#define COS_BUS_ABI_VERSION_MINOR 0u
#define COS_BUS_ABI_VERSION       ((COS_BUS_ABI_VERSION_MAJOR << 16) | COS_BUS_ABI_VERSION_MINOR)

/* Frozen v1 ABI 7-tag enumeration (exact 1:1 match with G2 workbench tag set).
 * Legacy <store>/<recall> and parked <py> are intentionally excluded from v1 ABI. */
typedef enum CosTagId {
    COS_TAG_KB     = 0,
    COS_TAG_MATH   = 1,
    COS_TAG_VERIFY = 2,
    COS_TAG_LUA    = 3,
    COS_TAG_SYM    = 4,
    COS_TAG_TEXT   = 5,
    COS_TAG_MUSIC  = 6,
    COS_TAG_COUNT  = 7,
    COS_TAG_UNKNOWN = 0xFF
} CosTagId;

typedef struct CosTagSpec {
    CosTagId    id;
    const char* tag_name;        /* e.g. "kb" */
    const char* open_tag;        /* e.g. "<kb>" */
    const char* close_tag;       /* e.g. "</kb>" */
    const char* obs_tag_name;    /* e.g. "kb_out" */
    const char* obs_close_tag;   /* e.g. "</kb_out>" */
} CosTagSpec;

/* Separated canonical transport status. */
typedef enum CosStatus {
    COS_STATUS_OK          = 0,
    COS_STATUS_ERR         = 1,
    COS_STATUS_PARTIAL     = 2,
    COS_STATUS_EMPTY       = 3,
    COS_STATUS_TIMEOUT     = 4,
    COS_STATUS_UNSUPPORTED = 5
} CosStatus;

/* Separated canonical domain / control-plane result code. */
typedef enum CosCode {
    COS_CODE_EXACT                = 0,
    COS_CODE_APPROX               = 1,
    COS_CODE_UNKNOWN              = 2,
    COS_CODE_INSUFFICIENT_CONTEXT = 3,
    COS_CODE_SYNTAX_DIAG          = 4,
    COS_CODE_BUDGET_EXCEEDED      = 5,
    COS_CODE_DUPLICATE_CALL       = 6,
    COS_CODE_STALE_GEN            = 7,
    COS_CODE_INVALID_QUERY        = 8
} CosCode;

/* Separated canonical severity level. */
typedef enum CosSeverity {
    COS_SEVERITY_INFO  = 0,
    COS_SEVERITY_WARN  = 1,
    COS_SEVERITY_ERROR = 2
} CosSeverity;

/* Default per-turn resource ledger limits (Gate G1 frozen defaults). */
#define COS_LEDGER_DEFAULT_MAX_CALLS          8u
#define COS_LEDGER_DEFAULT_MAX_OBS_TOKENS     4096u
#define COS_LEDGER_DEFAULT_MAX_EXEC_MS        10000u
#define COS_LEDGER_DEFAULT_RESERVED_FINAL_CTX 2048u

#define COS_ENVELOPE_DEFAULT_MAX_BYTES        4096u
#define COS_ENVELOPE_DEFAULT_MAX_TOKENS       1024u

/* Versioned per-turn resource ledger configuration. */
typedef struct CosLedgerConfigC {
    uint32_t struct_size;        /* sizeof(CosLedgerConfigC) */
    uint32_t abi_version;        /* COS_BUS_ABI_VERSION */
    uint32_t max_calls;          /* default 8 */
    uint32_t max_obs_tokens;     /* default 4096 */
    uint64_t max_exec_ms;        /* default 10000 */
    uint32_t reserved_final_ctx; /* default 2048 */
    uint8_t  duplicate_breaker;  /* 1 = enabled (default), 0 = disabled */
    uint8_t  reserved[3];
} CosLedgerConfigC;

/* Versioned per-call envelope formatting limits. */
typedef struct CosEnvelopeOptionsC {
    uint32_t struct_size;          /* sizeof(CosEnvelopeOptionsC) */
    uint32_t abi_version;          /* COS_BUS_ABI_VERSION */
    uint32_t max_payload_bytes;    /* default 4096 */
    uint32_t max_payload_tokens;   /* default 1024 */
    uint8_t  mark_truncated_partial; /* 1 = upgrade OK -> PARTIAL on truncation */
    uint8_t  reserved[3];
} CosEnvelopeOptionsC;

/* Versioned execution request passed to a cloneable CoprocSession. */
typedef struct CosExecRequestC {
    uint32_t    struct_size;          /* sizeof(CosExecRequestC) */
    uint32_t    abi_version;          /* COS_BUS_ABI_VERSION */
    const char* tag;                  /* e.g. "kb" */
    const char* query;                /* UTF-8 query body */
    size_t      query_len;
    uint32_t    remaining_ctx_tokens; /* caller remaining context before reservation */
    uint32_t    reserved;
    uint64_t    expected_gen_id;      /* 0 = use current gen; >0 enforces exact gen match */
} CosExecRequestC;

/* Versioned execution response populated by CoprocSession::exec.
 * Caller releases heap-allocated buffers with cos_exec_response_free(). */
typedef struct CosExecResponseC {
    uint32_t    struct_size;      /* sizeof(CosExecResponseC) */
    uint32_t    abi_version;      /* COS_BUS_ABI_VERSION */
    uint64_t    call_id;          /* monotonic unique call_id */
    uint64_t    gen_id;           /* request_gen_id active during call */
    CosTagId    tag_id;
    CosStatus   status;
    CosCode     code;
    CosSeverity severity;
    uint32_t    obs_tokens;       /* estimated or exact observation token count */
    uint64_t    exec_ms;          /* elapsed execution time in ms */
    int32_t     hits;             /* >= 0 if applicable, -1 otherwise */
    uint8_t     truncated;        /* 1 if payload was truncated to cap */
    uint8_t     committed;        /* 1 if atomically committed to turn ledger */
    uint8_t     reserved[2];
    char*       envelope;         /* NUL-terminated canonical <tag_out ...>...</tag_out> */
    size_t      envelope_len;
    char*       payload;          /* NUL-terminated raw payload (empty on error) */
    size_t      payload_len;
} CosExecResponseC;

/* Versioned atomic commit delta for async workers completing out-of-band. */
typedef struct CosCommitDeltaC {
    uint32_t struct_size;          /* sizeof(CosCommitDeltaC) */
    uint32_t abi_version;          /* COS_BUS_ABI_VERSION */
    uint32_t obs_tokens;
    uint32_t remaining_ctx_tokens;
    uint64_t exec_ms;
} CosCommitDeltaC;

/* Versioned ledger snapshot for observability and testing. */
typedef struct CosLedgerStatsC {
    uint32_t struct_size;
    uint32_t abi_version;
    uint64_t current_gen_id;
    uint64_t next_call_id;
    uint32_t calls_used;
    uint32_t obs_tokens_used;
    uint64_t exec_ms_used;
    uint32_t unique_calls_seen;
    uint32_t reserved;
} CosLedgerStatsC;

/* Opaque C ABI session handle (backed by C++ coproc::CoprocSession). */
typedef struct CosSessionHandle CosSessionHandle;

/* Tag & enum lookup tables. */
const CosTagSpec* cos_v1_tag_table(size_t* out_count);
CosTagId          cos_tag_from_name(const char* name);
const char*       cos_tag_name(CosTagId id);
const char*       cos_obs_tag_name(CosTagId id);
int               cos_is_v1_abi_tag(const char* name);

const char* cos_status_str(CosStatus status);
const char* cos_code_str(CosCode code);
const char* cos_severity_str(CosSeverity severity);

/* Default struct initializers. */
CosLedgerConfigC    cos_ledger_config_default(void);
CosEnvelopeOptionsC cos_envelope_options_default(void);

/* Cloneable CoprocSession C ABI functions.
 * `bus_opaque` is a `coproc::CoprocBus*` (borrowed; must outlive sessions). */
CosSessionHandle* cos_session_create(void* bus_opaque,
                                     const char* tenant,
                                     const CosLedgerConfigC* ledger_cfg,
                                     const CosEnvelopeOptionsC* env_opts);
CosSessionHandle* cos_session_clone(const CosSessionHandle* src);
void              cos_session_destroy(CosSessionHandle* session);
uint64_t          cos_session_reset_turn(CosSessionHandle* session);
uint64_t          cos_session_current_gen(const CosSessionHandle* session);
CosCode           cos_session_commit_if_gen(CosSessionHandle* session,
                                            uint64_t gen_id,
                                            const CosCommitDeltaC* delta,
                                            CosStatus* out_status,
                                            CosSeverity* out_severity);
int               cos_session_exec(CosSessionHandle* session,
                                   const CosExecRequestC* req,
                                   CosExecResponseC* out_resp);
void              cos_session_stats(const CosSessionHandle* session,
                                    CosLedgerStatsC* out_stats);
void              cos_exec_response_free(CosExecResponseC* resp);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* COPROC_COS_BUS_ABI_V1_H */
