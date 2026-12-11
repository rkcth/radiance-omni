/* OMNI-ONLY — DO NOT UPSTREAM: Radiance Omni npack v1 Universal Ring Bus Kernels. */
/* npack_schemas.h -- Extension op schemas for npack v1 Ring Bus ops shared across kernel libraries.
 *
 * Keeps abi/rad_abi.h and abi/rad_op_schemas.h (RAD_ABI_VERSION 50u) completely untouched while
 * guaranteeing 0 schema disagreements across libref, libr4d, core/build, and docs/OPS.md.
 */
#pragma once

#include <string.h>

#include "rad_op_schemas.h"

static const RadParamSpec kNpackSp_socket_q[] = {
    { "M",         RAD_P_INT, RAD_REQUIRED, 0 },
    { "d_core",    RAD_P_INT, RAD_REQUIRED, 0 },
    { "hc",        RAD_P_INT, RAD_REQUIRED, 0 },
    { "d_ring",    RAD_P_INT, RAD_REQUIRED, 0 },
    { "max_seqs",  RAD_P_INT, RAD_REQUIRED, 0 },
    { "normalize", RAD_P_INT, RAD_OPTIONAL, 0 },
    { "dtype",     RAD_P_STR, RAD_REQUIRED, 0 },
};
static const RadOperandSpec kNpackSo_socket_q[] = {
    { "h",           RAD_OPD_IN,  0 },
    { "hc_read",     RAD_OPD_IN,  0 },
    { "mu_s",        RAD_OPD_IN,  0 },
    { "w_query_out", RAD_OPD_IN,  0 },
    { "on_rows",     RAD_OPD_IN,  0 },
    { "seq_active",  RAD_OPD_IN,  0 },
    { "q_bus",       RAD_OPD_OUT, 0 },
    { "rms_hbar",    RAD_OPD_OUT, 0 },
};

static const RadParamSpec kNpackSp_bus_eval[] = {
    { "M",            RAD_P_INT, RAD_REQUIRED, 0 },
    { "d_ring",       RAD_P_INT, RAD_REQUIRED, 0 },
    { "n_rings",      RAD_P_INT, RAD_REQUIRED, 0 },
    { "max_probes",   RAD_P_INT, RAD_REQUIRED, 0 },
    { "max_seqs",     RAD_P_INT, RAD_REQUIRED, 0 },
    { "bus_norm_cap", RAD_P_F64, RAD_OPTIONAL, 0 },
    { "dtype",        RAD_P_STR, RAD_REQUIRED, 0 },
};
static const RadOperandSpec kNpackSo_bus_eval[] = {
    { "q_bus",      RAD_OPD_IN,  0 },
    { "probe_keys", RAD_OPD_IN,  1 },
    { "ring_descs", RAD_OPD_IN,  0 },
    { "on_rows",    RAD_OPD_IN,  0 },
    { "seq_active", RAD_OPD_IN,  0 },
    { "row_scales", RAD_OPD_IN,  1 },
    { "v_bus",      RAD_OPD_OUT, 0 },
    { "v_active",   RAD_OPD_OUT, 0 },
};

static const RadParamSpec kNpackSp_socket_inject[] = {
    { "M",            RAD_P_INT, RAD_REQUIRED, 0 },
    { "d_core",       RAD_P_INT, RAD_REQUIRED, 0 },
    { "hc",           RAD_P_INT, RAD_REQUIRED, 0 },
    { "d_ring",       RAD_P_INT, RAD_REQUIRED, 0 },
    { "max_seqs",     RAD_P_INT, RAD_REQUIRED, 0 },
    { "norm_cap_rho", RAD_P_F64, RAD_REQUIRED, 0 },
    { "dtype",        RAD_P_STR, RAD_REQUIRED, 0 },
};
static const RadOperandSpec kNpackSo_socket_inject[] = {
    { "h",            RAD_OPD_INOUT, 0 },
    { "v_bus",        RAD_OPD_IN,    0 },
    { "rms_hbar",     RAD_OPD_IN,    0 },
    { "v_active",     RAD_OPD_IN,    0 },
    { "w_value_in",   RAD_OPD_IN,    0 },
    { "stream_scale", RAD_OPD_IN,    0 },
    { "on_rows",      RAD_OPD_IN,    0 },
    { "seq_active",   RAD_OPD_IN,    0 },
};

static const RadParamSpec kNpackSp_cast_gate[] = {
    { "M",        RAD_P_INT, RAD_REQUIRED, 0 },
    { "d_core",   RAD_P_INT, RAD_REQUIRED, 0 },
    { "hc",       RAD_P_INT, RAD_REQUIRED, 0 },
    { "d_gate",   RAD_P_INT, RAD_REQUIRED, 0 },
    { "n_gates",  RAD_P_INT, RAD_REQUIRED, 0 },
    { "max_seqs", RAD_P_INT, RAD_REQUIRED, 0 },
    { "dtype",    RAD_P_STR, RAD_REQUIRED, 0 },
};
static const RadOperandSpec kNpackSo_cast_gate[] = {
    { "h",           RAD_OPD_IN,    0 },
    { "v_gate",      RAD_OPD_IN,    0 },
    { "mu_gate",     RAD_OPD_IN,    0 },
    { "gate_params", RAD_OPD_IN,    0 },
    { "on_rows",     RAD_OPD_IN,    0 },
    { "seq_active",  RAD_OPD_INOUT, 0 },
    { "hc_read",     RAD_OPD_IN,    1 },
    { "scores_out",  RAD_OPD_OUT,   1 },
};

static const RadOpSchema kNpackExtraSchemas[] = {
    {
        "hc_npack_socket_q",
        kNpackSp_socket_q,
        (int)(sizeof(kNpackSp_socket_q) / sizeof(kNpackSp_socket_q[0])),
        kNpackSo_socket_q,
        (int)(sizeof(kNpackSo_socket_q) / sizeof(kNpackSo_socket_q[0])),
        "npack v1 Kernel 1: constrained hc_read stream pooling, RMSNorm(h_bar) - mu_s centering, "
        "and W_query_out projection into Universal Ring Bus space (optional L2 norm, default 1)."
    },
    {
        "hc_npack_bus_eval",
        kNpackSp_bus_eval,
        (int)(sizeof(kNpackSp_bus_eval) / sizeof(kNpackSp_bus_eval[0])),
        kNpackSo_bus_eval,
        (int)(sizeof(kNpackSo_bus_eval) / sizeof(kNpackSo_bus_eval[0])),
        "npack v1 Kernel 2: multi-ring bus-space evaluation fusing open-addressed u64 Engram HT "
        "lookup + silence gate, KVMem cosine/NULL softmax + V-read early-exit, per-ring fp16 row "
        "scales, and optional bus-space norm pre-clamp."
    },
    {
        "hc_npack_socket_inject",
        kNpackSp_socket_inject,
        (int)(sizeof(kNpackSp_socket_inject) / sizeof(kNpackSp_socket_inject[0])),
        kNpackSo_socket_inject,
        (int)(sizeof(kNpackSo_socket_inject) / sizeof(kNpackSo_socket_inject[0])),
        "npack v1 Kernel 3: W_value_in bus decode scaled by dynamic RMS(h_bar), per-stream "
        "stream_scale broadcast, exact post-broadcast per-stream residual norm cap "
        "||delta_{s,c}||_2 <= rho * ||h_{s,c}||_2, and BF16 residual add (bit-exact skip on silent)."
    },
    {
        "hc_npack_cast_gate",
        kNpackSp_cast_gate,
        (int)(sizeof(kNpackSp_cast_gate) / sizeof(kNpackSp_cast_gate[0])),
        kNpackSo_cast_gate,
        (int)(sizeof(kNpackSo_cast_gate) / sizeof(kNpackSo_cast_gate[0])),
        "npack v1 zero-sync prefill-last CAST router gate: evaluates cos(x - mu_gate, v_gate) >= "
        "tau_gate for n_gates and latches seq_active[seq_slot] bits without host synchronization."
    },
};

enum { NPACK_EXTRA_SCHEMA_COUNT = (int)(sizeof(kNpackExtraSchemas) / sizeof(kNpackExtraSchemas[0])) };

static inline const RadOpSchema* npack_extra_schema_find(const char* op) {
    if (!op) return NULL;
    for (int i = 0; i < NPACK_EXTRA_SCHEMA_COUNT; ++i) {
        if (strcmp(kNpackExtraSchemas[i].op, op) == 0) return &kNpackExtraSchemas[i];
    }
    return NULL;
}
