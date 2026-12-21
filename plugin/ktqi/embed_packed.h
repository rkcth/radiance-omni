/* SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright 2026 keptn42 */
/* embed_packed.h -- `embed_lookup_packed`, host gather for per-row lossless packed tables (Issue #326).
 *
 * Reads a `scheme = "ktq_hpack"` table (header, uint64 offsets, packed bitstream, optional scale)
 * directly from the container's mmap or locked RAM copy on CPU, decoding requested rows into BF16
 * or F32. Registered as host-only (RAD_DOMAIN_HOST) so Radiance's planner pins all planes to
 * Tier::Mapped / Site::Host (zero VRAM) without core changes.
 */
#ifndef KTQI_EMBED_PACKED_H
#define KTQI_EMBED_PACKED_H

#include "rad_abi.h"
#include "rad_encoding.h"

#ifdef __cplusplus
extern "C" {
#endif

#define EMBED_PACKED_OP    "embed_lookup_packed"
#define EMBED_PACKED_N_OPD 6

enum {
    EMBED_PACKED_TOKENS  = 0,
    EMBED_PACKED_HEADER  = 1,
    EMBED_PACKED_OFFSETS = 2,
    EMBED_PACKED_STREAM  = 3,
    EMBED_PACKED_SCALE   = 4, /* optional: NULL for BF16 payload */
    EMBED_PACKED_X       = 5,
};

const RadOpSchema* embed_packed_schema(void);
int embed_packed_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int embed_packed_layout(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                        const int* sel, const RadTensor* planes, int n_planes, RadLayout* out);
int embed_packed_host_launch(const RadArgs* a, RadStream s);

#ifdef __cplusplus
}
#endif

#endif /* KTQI_EMBED_PACKED_H */
