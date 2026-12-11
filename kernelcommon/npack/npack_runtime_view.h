/* OMNI-ONLY — DO NOT UPSTREAM: Radiance Omni npack v1 Universal Ring Bus Runtime View. */
/* npack_runtime_view.h -- Pure C11/C++20 zero-ABI-break runtime descriptor shared between
 * core/npack_runtime.{h,cpp} and architecture plugins (e.g. arch/qwen4exp_fp8/qwen4exp_fp8.cpp).
 *
 * Installed into <prefix>/include/radiance/ alongside npack_wire.h and npack_schemas.h.
 * Does NOT modify abi/rad_abi.h (RAD_ABI_VERSION stays 50u).
 *
 * Architecture plugins query `rad_get_npack_runtime(build_slot)` through a weak C symbol:
 *   - When no .nsock is mounted (or in standalone no-core arch tests), it returns NULL and the
 *     plugin declares zero buffers and zero ops (100% bit-exact stock model, 0 overhead).
 *   - When mounted, every device weight table (ring_descs, cast_params, seq_active) lives at a
 *     fixed device address updated via H2D memcpy on hot-mount/unmount so PassTape / HIP Graphs
 *     never capture stale per-ring pointers.
 */
#ifndef RADIANCE_OMNI_NPACK_RUNTIME_VIEW_H
#define RADIANCE_OMNI_NPACK_RUNTIME_VIEW_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RAD_NPACK_RUNTIME_VIEW_MAGIC   0x4E504B52u /* "NPKR" */
#define RAD_NPACK_RUNTIME_VIEW_VERSION 1u
#define RAD_NPACK_MAX_SLOTS            16u
#define RAD_NPACK_MAX_CAST_LAYERS      4u

/* Per-slot fixed-address device pointers for one Universal Ring Socket attachment layer. */
typedef struct RadNpackSlotView {
    int32_t     layer_idx;     /* target transformer layer index (e.g. 7, 15, 23, 31, 35) */
    uint32_t    reserved0;     /* 0 */
    const void* hc_read;       /* [hc] f32 */
    const void* mu_s;          /* [d_core] f32 */
    const void* w_query_out;   /* [d_ring, d_core] bf16 (or f32 when socket_weights_f32 != 0) */
    const void* w_value_in;    /* [d_core, d_ring] bf16 (or f32 when socket_weights_f32 != 0) */
    const void* stream_scale;  /* [hc] f32 */
    const void* ring_descs;    /* [16] RadNpackRingSlotDesc (fixed-address device buffer) */
} RadNpackSlotView;

/* Per-layer fixed-address device pointers for turn-level CAST router gates (e.g. layer 15). */
typedef struct RadNpackCastLayerView {
    int32_t     layer_idx;     /* target layer index (-1 if unused) */
    uint32_t    d_gate;        /* d_core (pooled) or hc * d_core (full-stream) */
    uint32_t    n_gates;       /* fixed capacity (<= 16; unused slots have ring_bit >= 16) */
    uint32_t    reserved0;     /* 0 */
    const void* v_gate;        /* [16, d_gate] f32 (unit-normalized directions) */
    const void* mu_gate;       /* [16, d_gate] f32 (centering offsets) */
    const void* gate_params;   /* [16] RadNpackCastGateParam (fixed-address device buffer) */
    const void* hc_read;       /* optional [hc] f32 when d_gate == d_core; NULL for full-stream */
} RadNpackCastLayerView;

/* Read-only runtime view handed from core/npack_runtime to an architecture plugin per build_slot. */
typedef struct RadNpackRuntimeView {
    uint32_t               magic;              /* RAD_NPACK_RUNTIME_VIEW_MAGIC */
    uint32_t               version;            /* RAD_NPACK_RUNTIME_VIEW_VERSION */
    uint32_t               d_core;             /* model n_embd (e.g. 2048) */
    uint32_t               d_ring;             /* universal bus dim (e.g. 512) */
    uint32_t               n_hc;               /* residual streams (e.g. 4 for Qwen4) */
    uint32_t               n_slots;            /* active socket slots in [1..RAD_NPACK_MAX_SLOTS] */
    uint32_t               max_seqs;           /* seq_active capacity (e.g. 256) */
    uint32_t               max_probes;         /* u64 probe keys per token (kRadNpackMaxProbes=32) */
    uint32_t               socket_weights_f32; /* 0 = BF16 socket GEMM weights, 1 = F32 */
    uint32_t               n_cast_layers;      /* [0..RAD_NPACK_MAX_CAST_LAYERS] */
    float                  norm_cap_rho;       /* post-broadcast per-stream norm cap (e.g. 0.15f) */
    float                  bus_norm_cap;       /* optional bus-space norm pre-clamp (0.0f = off) */
    uint32_t*              seq_active;         /* [max_seqs] u32 fixed-address device buffer */
    const uint32_t*        n_rings_host;       /* live count of mounted rings [0..16] (__atomic_load_n) */
    const uint32_t*        step_active_host;   /* 1 iff current step has >=1 active npack row */
    const uint64_t*        generation_host;    /* live mount/unmount generation (__atomic_load_n) */
    RadNpackSlotView       slots[RAD_NPACK_MAX_SLOTS];
    RadNpackCastLayerView  cast_layers[RAD_NPACK_MAX_CAST_LAYERS];
} RadNpackRuntimeView;

/* Weak host symbol resolved by dlopen'd architecture plugins at declare/step time.
 * Returns NULL when no socket is mounted for `build_slot` or when linked without rad_core. */
#if defined(__GNUC__) || defined(__clang__)
__attribute__((weak, visibility("default")))
#endif
const RadNpackRuntimeView* rad_get_npack_runtime(int build_slot);

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif /* RADIANCE_OMNI_NPACK_RUNTIME_VIEW_H */
