/* SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
 * SPDX-FileCopyrightText: Copyright 2026 Hero422
 * SPDX-FileCopyrightText: Copyright 2026 keptn42
 * Derived from turboderp/exllamav3 specification (MIT, clean-room C99 transcription), modified for KTQ. */
/* ktq_decode.h -- shared KTQ numerics for ktqi decoders: fp16 conversions, 128-point
 * Sylvester Hadamard, and trellis tile <-> ring-position permutation. Plain C99, no dependencies.
 *
 * The oracle for ktqi weight values lives in ktqi_decode.h; everything here is the arithmetic
 * that its decode and the device kernels (embed_ktqi.hip, ktqi_rerank.hip) transcribe line by line.
 *
 * Thread safety: every function is reentrant (no static state). Build with -ffp-contract=off.
 */
#ifndef KTQ_DECODE_H
#define KTQ_DECODE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    KTQ_HAD = 128,   /* rotation block size; both feature counts are multiples of it */
};

/* Return codes. Negative is failure. */
enum { KTQ_OK = 0, KTQ_E_ARG = -1, KTQ_E_SHAPE = -2, KTQ_E_NOMEM = -3 };

/* ------------------------------------------------------------------ fp16 */
float    ktq_half_to_float(uint16_t h);
/* Round to nearest even, ONE rounding of the exact double; overflow to inf, nan to 0x7E00. */
uint16_t ktq_half_from_double(double x);

/* ------------------------------------------------------------------ the tile */
/* Position p (0..255) -> tile row r (k axis, 0..15) and tile column c (n axis, 0..15). */
void ktq_pos_to_tile(int p, int* r, int* c);
/* Tile (r, c) -> position. */
int  ktq_tile_to_pos(int r, int c);

/* ------------------------------------------------------------------ the rotation */
/* Normalised natural-order Sylvester Hadamard over each block of 128 of v[0..n), in place:
 * butterfly (a+b low, a-b high) in f32, then * (float)(1/sqrt(128)). KTQ_E_SHAPE unless n % 128 == 0. */
int ktq_had128(float* v, int64_t n);

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif  /* KTQ_DECODE_H */
