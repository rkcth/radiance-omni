/* SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
 * SPDX-FileCopyrightText: Copyright 2026 Hero422
 * SPDX-FileCopyrightText: Copyright 2026 keptn42 */
/* ktqi_encoding.h -- KTQ weight encoding, "ktqi" (with dual-read compatibility for legacy "exl3i" containers
 * until r0.9.0, issue #71): the trellis at any rate K = m / 16 (m even, 2..128: fractional rates, 1/8 steps,
 * sub-1 K), in its one codebook, mad. A transform that names any other codebook is refused. Header-only C.
 *
 * Why not a TILED plane of the trellis: a whole-bit encoding keeps one K-bit symbol a weight in a uK plane, which
 * needs a whole number of bits a weight. At a fractional rate, position i of a tile takes D(i) = KA or KA + 1 bits,
 * and under the 1/8-step patterns the 16 positions a weight row owns in a tile do not even sum to the same count on
 * every row, so no core dtype and block makes a TILED plane of it. The record does: exllamav3's own tile stream.
 *
 *   scheme     "ktqi"                         (legacy "exl3i" accepted on read until r0.9.0, issue #71)
 *   transform  "<codebook>/h128/k<rate>"      "mad/h128/k2.625", "mad/h128/k0.5": the codebook (mad: IQR's computed
 *                                              code on the int8 grid; version 4: a reader older than that refuses
 *                                              it), the rotation (Hadamard block 128, both sides), the rate in
 *                                              canonical %g form
 *   plane 0    codes   u1  TILED [1 x cols]   one bit a row, zero: the core's encoding rule wants a "codes" plane
 *                                              first; this scheme's data is the record (plane 1)
 *   plane 1    record  u32 TABLE [rows/16 x (cols/16) m/2]
 *                                              the trellis: table row t = weight rows [16 t, 16 t + 16), its cols/16
 *                                              tiles in k order, each 8 K = m/2 little-endian u32 words, one
 *                                              MSB-first ring (common/ktqi_decode.h); a stacked gate_up's up rows
 *                                              follow its gate rows
 *   plane 2    suh     f16 TILED [0 x 1]      input scales
 *   plane 3    svh     f16 TILED [1 x 0]      output scales
 *   plane 4    suh.1   f16 TILED [0 x 1]      STACKED gate_up only: the up half's input scales
 *
 * Row order (version 3): a transform ending "/r16" ("mad/h128/k4/r16") says the weight's rows are stored in R16
 * order (the output head): stored row s holds vocabulary row ((s >> 4) & 7) N / 8 + (s >> 7) 16 + (s & 15), i.e.
 * each 128-row Hadamard block takes one 16-row run from each eighth of the rows (rows a multiple of 128, not stacked).
 * The codes were searched in that basis, so the order stays; the kernel writes output s at that row. A reader older
 * than version 3 refuses the transform (rather than serve the rows permuted).
 *
 * The step pattern is not stored: rate m / 16 has one, the even spread ktqi_mask(m % 16) (exllamav3's frac_mask),
 * and a rate below 1 reads its 0-bit steps salted (ktqi_decode.h). The file is the format; a reader that does not
 * know a rate refuses the encoding.
 *
 * Note: a TABLE plane of a weight declared over several planes goes whole to every slice; the dense op declares each
 * ktqi plane as its own single-plane weight, which the loader cuts in the plane's own elements (core/format/share.cpp)
 * -- the record by 16-row groups, suh / suh.1 along K, svh along the rows -- so a tensor-parallel split is the rank's
 * planes, and the kernel's layout hook (plugins/ktqi/nt.c) checks and transposes them at the op's per-rank geometry. */
#ifndef KTQI_ENCODING_H
#define KTQI_ENCODING_H

#include "rad_encoding.h"
#if __has_include("ktqi_decode.h")
#include "ktqi_decode.h"
#else
#include "../common/ktqi_decode.h"
#endif

#include <limits.h>
#include <stdio.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define KTQI_ENCODING_VERSION 4   /* 3: the R16 row order (transform suffix /r16); 4: codebook mad */
#define KTQI_ROWS_R16_SUFFIX "/r16"
#define KTQI_SCHEME "ktqi"
/* Legacy EXL3 dual-read compatibility scheme alias (removed in r0.9.0, issue #71). */
#define KTQI_LEGACY_SCHEME "exl3i"

enum { KTQI_PLANE_CODES = 0, KTQI_PLANE_RECORD = 1, KTQI_PLANE_SUH = 2, KTQI_PLANE_SVH = 3,
       KTQI_PLANE_SUH1 = 4 };

/* True when encoding `e` uses the legacy "exl3i" scheme alias (removed in r0.9.0, issue #71). */
static inline int ktqi_encoding_is_legacy(const RadEncoding* e) {
    return e && rad_enc_is(e, KTQI_LEGACY_SCHEME);
}

/* True when encoding `e` uses the canonical "ktqi" scheme or the legacy "exl3i" read alias. */
static inline int ktqi_encoding_is(const RadEncoding* e) {
    return e && (rad_enc_is(e, KTQI_SCHEME) || rad_enc_is(e, KTQI_LEGACY_SCHEME));
}

/* Words of the record a 16-row table row holds for `cols` input features at rate m / 16. */
static inline int64_t ktqi_row_words(int64_t cols, int m) { return cols / 16 * (m / 2); }

/* The encoding of a [rows, cols] weight at rate m / 16 in codebook cb (KTQI_CB_*); `stacked` adds suh.1.
 * Always writes the canonical KTQI_SCHEME ("ktqi").
 * RAD_OK, or RAD_E_INVAL for a rate ktqi_rate_ok refuses, an unknown codebook or a shape not in 16s. */
static inline int ktqi_encoding_make(int m, int cb, int stacked, int64_t rows, int64_t cols, RadEncoding* out) {
    char t[RAD_ENC_STR], r[16];
    const char* cbn = ktqi_codebook_name(cb);
    if (!out || !cbn || !ktqi_rate_ok(m) || rows <= 0 || cols <= 0 || rows % 16 || cols % 16) return RAD_E_INVAL;
    if (cols / 16 > INT64_MAX / (m / 2)) return RAD_E_INVAL;
    rad_enc_clear(out);
    rad_enc_copy_str(out->scheme, KTQI_SCHEME);
    snprintf(t, sizeof t, "%s/h128/k%.5s", cbn, ktqi_rate_str(m, r));   /* rates are at most 5 characters */
    rad_enc_copy_str(out->transform, t);
    rad_enc_add_plane(out, "codes", RAD_U1, 1, cols);
    rad_enc_add_table(out, "record", RAD_U32, rows / 16, ktqi_row_words(cols, m));
    rad_enc_add_plane(out, "suh", RAD_F16, 0, 1);
    rad_enc_add_plane(out, "svh", RAD_F16, 1, 0);
    if (stacked) rad_enc_add_plane(out, "suh.1", RAD_F16, 0, 1);
    return RAD_OK;
}

/* R16 row order (version 3): output row s of the weight is row ktqi_r16_row(s, rows) of the natural order. */
static inline int64_t ktqi_r16_row(int64_t s, int64_t rows) { return ((s >> 4) & 7) * (rows / 8) + (s >> 7) * 16 + (s & 15); }
/* The same encoding with the R16 row order: RAD_OK, or RAD_E_INVAL when the rows are not a multiple of 128, the weight
 * is stacked (suh.1) or the transform has no room. */
static inline int ktqi_encoding_make_r16(int m, int cb, int stacked, int64_t rows, int64_t cols, RadEncoding* out) {
    char t[RAD_ENC_STR];
    const int rc = ktqi_encoding_make(m, cb, stacked, rows, cols, out);
    if (rc != RAD_OK) return rc;
    if (stacked || rows % 128) return RAD_E_INVAL;
    if (strlen(out->transform) + strlen(KTQI_ROWS_R16_SUFFIX) >= RAD_ENC_STR) return RAD_E_INVAL;
    snprintf(t, sizeof t, "%s%s", out->transform, KTQI_ROWS_R16_SUFFIX);
    rad_enc_copy_str(out->transform, t);
    return RAD_OK;
}

/* Read one back: accepts canonical "ktqi" and legacy "exl3i" (removed in r0.9.0, issue #71).
 * RAD_E_UNSUPPORTED when the scheme is neither ktqi nor exl3i (a decoder answers that and the core asks the next);
 * RAD_E_FORMAT when it says ktqi/exl3i but is not exactly what ktqi_encoding_make writes for some rate, codebook,
 * stacking and shape; RAD_OK with the fields filled (any pointer may be null). */
static inline int ktqi_encoding_read_r16(const RadEncoding* e, int* m, int* cb, int* stacked, int64_t* rows,
                                         int64_t* cols, int* r16) {
    RadEncoding want;
    char buf[RAD_ENC_STR];
    char* k;
    int mm, c, s, o;
    int64_t r, cl;
    size_t n;
    const size_t ns = strlen(KTQI_ROWS_R16_SUFFIX);
    if (!e || !ktqi_encoding_is(e)) return RAD_E_UNSUPPORTED;
    if (e->n_planes < 4 || e->n_planes > 5) return RAD_E_FORMAT;
    memcpy(buf, e->transform, RAD_ENC_STR);
    buf[RAD_ENC_STR - 1] = 0;
    n = strlen(buf);
    o = n > ns && !strcmp(buf + n - ns, KTQI_ROWS_R16_SUFFIX);
    if (o) buf[n - ns] = 0;
    k = strstr(buf, "/h128/k");
    if (!k) return RAD_E_FORMAT;
    *k = 0;
    c = ktqi_codebook_from_name(buf);
    mm = ktqi_rate_parse(k + 7);
    s = e->n_planes == 5;
    cl = e->plane[KTQI_PLANE_CODES].block[1];
    if (e->plane[KTQI_PLANE_RECORD].extent[0] <= 0 || e->plane[KTQI_PLANE_RECORD].extent[0] > INT64_MAX / 16)
        return RAD_E_FORMAT;
    r = e->plane[KTQI_PLANE_RECORD].extent[0] * 16;
    if (c < 0 || mm < 0 || (o ? ktqi_encoding_make_r16(mm, c, s, r, cl, &want) : ktqi_encoding_make(mm, c, s, r, cl, &want)) != RAD_OK)
        return RAD_E_FORMAT;
    if (ktqi_encoding_is_legacy(e)) rad_enc_copy_str(want.scheme, KTQI_LEGACY_SCHEME);
    if (!rad_enc_equal(e, &want))
        return RAD_E_FORMAT;
    if (m) *m = mm;
    if (cb) *cb = c;
    if (stacked) *stacked = s;
    if (rows) *rows = r;
    if (cols) *cols = cl;
    if (r16) *r16 = o;
    return RAD_OK;
}
/* ktqi_encoding_read_r16 without the row order (an R16 weight reads too; ask ktqi_encoding_read_r16 for it). */
static inline int ktqi_encoding_read(const RadEncoding* e, int* m, int* cb, int* stacked, int64_t* rows,
                                     int64_t* cols) {
    return ktqi_encoding_read_r16(e, m, cb, stacked, rows, cols, 0);
}

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif  /* KTQI_ENCODING_H */
