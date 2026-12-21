/* SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright 2026 keptn42 */
/* ktq_hpack.h -- self-contained per-row lossless Huffman host lookup table codec (Issue #326).
 *
 * Encodes host-resident lookup tables (token_embd, Qwen4 PLE, Hy4 Engram) in a compact `.rad`
 * encoding (`scheme = "ktq_hpack"`), satisfying Radiance's `rad_enc_valid()` contract (plane 0 is
 * TILED `"codes"` with `block[0] == 1, block[1] >= 1`):
 *   - codes    TILED i64 [1 x cols]           `rows` uint64 byte start offsets; bit 63 marks raw row
 *                                             (last row ends at `header.stream_used_bytes`)
 *   - header   TABLE u8  [1 x 576]            magic, version, payload, flags, group, rows, cols,
 *                                             stream_used_bytes, canonical Huffman lengths (<=12b),
 *                                             CRC32
 *   - stream   TABLE u8  [1 x stream_cap]     contiguous packed row bitstream
 *   - scale    TILED bf16|f32 [1 x group]     optional scale plane (i8 / fp8_e4m3; omitted for bf16)
 *
 * Payloads:
 *   - KTQ_HPACK_I8       (1): symmetric int8 codes + per-row or per-group bf16/f32 scale
 *   - KTQ_HPACK_F8E4M3   (2): FP8 E4M3FN codes + per-row or global bf16/f32 scale
 *   - KTQ_HPACK_BF16     (3): bit-exact BF16 split into exponent (table 0) + sign/mantissa (table 1)
 */
#ifndef KTQ_HPACK_H
#define KTQ_HPACK_H

#include "rad_encoding.h"
#include "rad_types.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define KTQ_HPACK_SCHEME        "ktq_hpack"
#define KTQ_HPACK_VERSION       1u
#define KTQ_HPACK_HEADER_BYTES  576
#define KTQ_HPACK_MAX_BITS      12
#define KTQ_HPACK_LUT_SIZE      (1u << KTQ_HPACK_MAX_BITS)
#define KTQ_HPACK_ROW_RAW_FLAG  (UINT64_C(1) << 63)
#define KTQ_HPACK_ROW_OFF_MASK  (~KTQ_HPACK_ROW_RAW_FLAG)

enum {
    KTQ_HPACK_I8     = 1,
    KTQ_HPACK_F8E4M3 = 2,
    KTQ_HPACK_BF16   = 3,
};

enum {
    KTQ_HPACK_FLAG_INTERLEAVE4  = 1u << 0, /* 4-way interleaved row streams (cols >= 512) */
    KTQ_HPACK_FLAG_GLOBAL_SCALE = 1u << 1, /* single global scalar scale [1 x 1] */
};

enum {
    KTQ_HPACK_PLANE_OFFSETS = 0, /* role "codes": TILED i64 [1 x cols] -> [rows, 1] */
    KTQ_HPACK_PLANE_HEADER  = 1, /* role "header": TABLE u8 [1 x 576] */
    KTQ_HPACK_PLANE_STREAM  = 2, /* role "stream": TABLE u8 [1 x stream_cap] */
    KTQ_HPACK_PLANE_SCALE   = 3, /* role "scale": optional TILED/TABLE bf16|f32 */
};

typedef struct KtqHpackHeader {
    uint32_t version;
    uint32_t payload;
    uint32_t flags;
    uint32_t group;
    uint64_t rows;
    uint64_t cols;
    uint64_t stream_used_bytes;
    uint8_t  lens0[256];
    uint8_t  lens1[256];
    uint32_t crc32;
} KtqHpackHeader;

typedef struct KtqHpackEncTable {
    uint16_t rcode[256]; /* LSB-first bit-reversed canonical code */
    uint8_t  len[256];   /* 0 = unused, 1..KTQ_HPACK_MAX_BITS */
} KtqHpackEncTable;

typedef struct KtqHpackDecLut {
    uint16_t lut0[KTQ_HPACK_LUT_SIZE]; /* (sym << 4) | len */
    uint16_t lut1[KTQ_HPACK_LUT_SIZE]; /* second stream for BF16 sign/mantissa */
    uint32_t payload;
    uint32_t flags;
    uint32_t group;
    uint32_t crc32;
    uint64_t rows;
    uint64_t cols;
    uint64_t stream_used_bytes;
} KtqHpackDecLut;

/* Header serialization and integrity checks (little-endian wire format). */
uint32_t ktq_hpack_crc32(const uint8_t* data, size_t n);
int      ktq_hpack_header_write(const KtqHpackHeader* h, uint8_t out[KTQ_HPACK_HEADER_BYTES]);
int      ktq_hpack_header_read(const uint8_t in[KTQ_HPACK_HEADER_BYTES], KtqHpackHeader* out);

/* Length-limited canonical Huffman code construction and flat LUT builder. */
int ktq_hpack_build_lengths(const uint64_t counts[256], int max_bits, uint8_t lens[256]);
int ktq_hpack_build_enc_table(const uint8_t lens[256], KtqHpackEncTable* out);
int ktq_hpack_build_dec_lut(const KtqHpackHeader* h, KtqHpackDecLut* out);

/* Per-row raw-byte size (1 byte/elem for i8/fp8, 2 bytes/elem for bf16). */
int64_t ktq_hpack_raw_row_bytes(uint32_t payload, int64_t cols);

/* Encode one row (u8 payload for i8/fp8, or uint16_t BF16 payload).
 * Returns written byte count, sets *is_raw=1 when raw fallback was used, or < 0 on error. */
int64_t ktq_hpack_encode_row_u8(const uint8_t* row, int64_t cols, const KtqHpackEncTable* t0,
                                uint32_t flags, uint8_t* dst, size_t dst_cap, int* is_raw);
int64_t ktq_hpack_encode_row_bf16(const uint16_t* row, int64_t cols, const KtqHpackEncTable* t0,
                                  const KtqHpackEncTable* t1, uint32_t flags,
                                  uint8_t* dst, size_t dst_cap, int* is_raw);

/* Decode one row (raw or Huffman-packed) directly to uint8_t / BF16 / F32.
 * `row_scale` points to row's scale elements (1 element for per-row or global, cols/group for grouped),
 * `scale_dtype` is RAD_BF16 or RAD_F32 (ignored for BF16 payload). */
int ktq_hpack_decode_row_u8(const KtqHpackDecLut* dec, const uint8_t* src, size_t src_len,
                            int is_raw, uint8_t* dst);
int ktq_hpack_decode_row_bf16_raw(const KtqHpackDecLut* dec, const uint8_t* src, size_t src_len,
                                  int is_raw, uint16_t* dst);
int ktq_hpack_decode_row_to_bf16(const KtqHpackDecLut* dec, const uint8_t* src, size_t src_len,
                                 int is_raw, const void* row_scale, uint32_t scale_dtype,
                                 float mult, uint16_t* dst_bf16);
int ktq_hpack_decode_row_to_f32(const KtqHpackDecLut* dec, const uint8_t* src, size_t src_len,
                                int is_raw, const void* row_scale, uint32_t scale_dtype,
                                float mult, float* dst_f32);

/* Quantize/pack a full [rows, cols] f32 weight into header/offsets/stream/scale planes.
 * `group == 0` means per-row (cols); `group == -1` (fp8_e4m3 only) means one global scalar scale.
 * Returns RAD_OK on success, RAD_E_NOMEM / RAD_E_INVAL if stream_cap is too small (writes exact
 * needed bytes to *used_bytes_out when non-null). */
int ktq_hpack_pack_f32(const float* src, int64_t rows, int64_t cols, uint32_t payload,
                       uint32_t scale_dtype, int64_t group,
                       uint8_t header_out[KTQ_HPACK_HEADER_BYTES], uint64_t* offsets_out,
                       uint8_t* stream_out, int64_t stream_cap, void* scale_out,
                       int64_t* used_bytes_out);

/* RadEncoding helpers for scheme = "ktq_hpack" (header-only so arch plugins need not link ktq_hpack.c). */
static inline int ktq_hpack_encoding_is(const RadEncoding* enc) {
    return enc != NULL && rad_enc_is(enc, KTQ_HPACK_SCHEME);
}

static inline int ktq_hpack_encoding_make(int64_t rows, int64_t cols, uint32_t payload,
                                          uint32_t scale_dtype, int64_t group,
                                          int64_t stream_cap, RadEncoding* out) {
    if (!out || rows <= 0 || cols <= 0 || stream_cap <= 0) return RAD_E_SHAPE;
    if (payload != KTQ_HPACK_I8 && payload != KTQ_HPACK_F8E4M3 && payload != KTQ_HPACK_BF16)
        return RAD_E_DTYPE;
    rad_enc_clear(out);
    rad_enc_copy_str(out->scheme, KTQ_HPACK_SCHEME);
    if (rad_enc_add_plane(out, "codes", RAD_I64, 1, cols) < 0) return RAD_E_INVAL;
    if (rad_enc_add_table(out, "header", RAD_U8, 1, KTQ_HPACK_HEADER_BYTES) < 0) return RAD_E_INVAL;
    if (rad_enc_add_table(out, "stream", RAD_U8, 1, stream_cap) < 0) return RAD_E_INVAL;
    if (payload != KTQ_HPACK_BF16) {
        if (scale_dtype != RAD_BF16 && scale_dtype != RAD_F32) return RAD_E_DTYPE;
        if (payload == KTQ_HPACK_F8E4M3 && group < 0) {
            if (rad_enc_add_table(out, "scale", scale_dtype, 1, 1) < 0) return RAD_E_INVAL;
        } else {
            const int64_t bc = (group <= 0 || group == cols) ? 0 : group;
            if (bc > 0 && (cols % bc) != 0) return RAD_E_SHAPE;
            if (rad_enc_add_plane(out, "scale", scale_dtype, 1, bc) < 0) return RAD_E_INVAL;
        }
    }
    return rad_enc_valid(out) ? RAD_OK : RAD_E_FORMAT;
}

static inline int ktq_hpack_encoding_read(const RadEncoding* enc, int64_t* cols_out,
                                          int64_t* stream_cap_out, int* has_scale_out,
                                          uint32_t* scale_dtype_out, int64_t* scale_block_col_out,
                                          int* global_scale_out) {
    if (!ktq_hpack_encoding_is(enc)) return RAD_E_DTYPE;
    if (!rad_enc_valid(enc) || enc->n_planes < 3 || enc->n_planes > 4) return RAD_E_FORMAT;
    const RadEncPlane* po = rad_enc_plane(enc, "codes");
    const RadEncPlane* ph = rad_enc_plane(enc, "header");
    const RadEncPlane* ps = rad_enc_plane(enc, "stream");
    if (!po || !ph || !ps) return RAD_E_FORMAT;
    if (po != &enc->plane[KTQ_HPACK_PLANE_OFFSETS] ||
        ph != &enc->plane[KTQ_HPACK_PLANE_HEADER] ||
        ps != &enc->plane[KTQ_HPACK_PLANE_STREAM])
        return RAD_E_FORMAT;
    if (po->kind != RAD_PLANE_TILED || po->dtype != RAD_I64 ||
        po->block[0] != 1 || po->block[1] <= 0)
        return RAD_E_FORMAT;
    if (ph->kind != RAD_PLANE_TABLE || ph->dtype != RAD_U8 ||
        ph->extent[0] != 1 || ph->extent[1] != KTQ_HPACK_HEADER_BYTES)
        return RAD_E_FORMAT;
    if (ps->kind != RAD_PLANE_TABLE || ps->dtype != RAD_U8 ||
        ps->extent[0] != 1 || ps->extent[1] <= 0)
        return RAD_E_FORMAT;

    const RadEncPlane* psc = rad_enc_plane(enc, "scale");
    if (enc->n_planes == 4 && (!psc || psc != &enc->plane[KTQ_HPACK_PLANE_SCALE]))
        return RAD_E_FORMAT;
    int has_scale = 0, global_sc = 0;
    uint32_t sc_dt = 0;
    int64_t sc_bc = 0;
    if (psc) {
        if (psc->dtype != RAD_BF16 && psc->dtype != RAD_F32) return RAD_E_DTYPE;
        has_scale = 1;
        sc_dt = psc->dtype;
        if (psc->kind == RAD_PLANE_TABLE) {
            if (psc->extent[0] != 1 || psc->extent[1] != 1) return RAD_E_FORMAT;
            global_sc = 1;
            sc_bc = 0;
        } else {
            if (psc->block[0] != 1 || psc->block[1] < 0) return RAD_E_FORMAT;
            sc_bc = psc->block[1];
        }
    }
    if (cols_out) *cols_out = po->block[1];
    if (stream_cap_out) *stream_cap_out = ps->extent[1];
    if (has_scale_out) *has_scale_out = has_scale;
    if (scale_dtype_out) *scale_dtype_out = sc_dt;
    if (scale_block_col_out) *scale_block_col_out = sc_bc;
    if (global_scale_out) *global_scale_out = global_sc;
    return RAD_OK;
}

/* Scalar conversion helpers exposed for tests. */
float    ktq_hpack_e4m3_to_f32(uint8_t b);
uint8_t  ktq_hpack_f32_to_e4m3(float f);
uint16_t ktq_hpack_f32_to_bf16(float f);
float    ktq_hpack_bf16_to_f32(uint16_t h);

#ifdef __cplusplus
}
#endif

#endif /* KTQ_HPACK_H */
