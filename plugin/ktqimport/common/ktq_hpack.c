/* SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright 2026 keptn42 */
/* ktq_hpack.c -- self-contained per-row lossless Huffman host lookup table codec (Issue #326). */
#include "ktq_hpack.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#if defined(__unix__) || defined(__APPLE__)
#include <pthread.h>
#endif

static const uint8_t kMagic[8] = { 'K', 'T', 'Q', 'H', 'P', 'K', '1', '\0' };

/* ------------------------------------------------------------------ little-endian helpers */
static void put_u32(uint8_t* p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static uint32_t get_u32(const uint8_t* p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static void put_u64(uint8_t* p, uint64_t v) {
    put_u32(p, (uint32_t)(v & 0xFFFFFFFFu));
    put_u32(p + 4, (uint32_t)(v >> 32));
}

static uint64_t get_u64(const uint8_t* p) {
    return (uint64_t)get_u32(p) | ((uint64_t)get_u32(p + 4) << 32);
}

static void put_u16(uint8_t* p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
}

static uint16_t get_u16(const uint8_t* p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

/* ------------------------------------------------------------------ dtype conversions */
uint16_t ktq_hpack_f32_to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof u);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x40u);
    return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

float ktq_hpack_bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f;
    memcpy(&f, &u, sizeof f);
    return f;
}

float ktq_hpack_e4m3_to_f32(uint8_t b) {
    const uint32_t s = (uint32_t)(b >> 7) << 31;
    const uint32_t e = (b >> 3) & 0xFu;
    const uint32_t m = b & 0x7u;
    uint32_t u;
    if (e == 0xFu && m == 0x7u) {
        u = s | 0x7FC00000u; /* NaN */
    } else if (e == 0u) {
        if (m == 0u) {
            u = s;
        } else {
            /* Subnormal: m * 2^-9 */
            float v = ldexpf((float)m, -9);
            if (s) v = -v;
            return v;
        }
    } else {
        u = s | ((e + (127u - 7u)) << 23) | (m << 20);
    }
    float f;
    memcpy(&f, &u, sizeof f);
    return f;
}

uint8_t ktq_hpack_f32_to_e4m3(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof u);
    const uint8_t sign = (uint8_t)((u >> 24) & 0x80u);
    const uint32_t abs_u = u & 0x7FFFFFFFu;
    if (abs_u > 0x7F800000u) return (uint8_t)(sign | 0x7Fu); /* NaN */
    float af;
    memcpy(&af, &abs_u, sizeof af);
    if (af >= 448.0f) return (uint8_t)(sign | 0x7Eu);        /* max finite = 448 */
    if (af == 0.0f) return sign;
    /* Nearest-even quantization over the 126 finite non-negative E4M3FN values. */
    if (af < ldexpf(1.0f, -6)) {
        /* Subnormal regime: multiples of 2^-9 in [0..7] -> or promotes to 1.0 * 2^-6 (0x08). */
        const float scaled = ldexpf(af, 9);
        const int q = (int)nearbyintf(scaled);
        if (q <= 0) return sign;
        if (q >= 8) return (uint8_t)(sign | 0x08u);
        return (uint8_t)(sign | (uint8_t)q);
    }
    const int exp_f32 = (int)((abs_u >> 23) & 0xFFu) - 127;
    int e = exp_f32 + 7;
    const uint32_t mant23 = abs_u & 0x7FFFFFu;
    /* Round mant23 (23 bits) to 3 bits (shift 20) using round-to-nearest-even. */
    uint32_t m = mant23 >> 20;
    const uint32_t rem = mant23 & 0xFFFFFu;
    if (rem > 0x80000u || (rem == 0x80000u && (m & 1u))) {
        ++m;
        if (m == 8u) {
            m = 0u;
            ++e;
        }
    }
    if (e >= 15 && m >= 7u) return (uint8_t)(sign | 0x7Eu);
    if (e > 15) return (uint8_t)(sign | 0x7Eu);
    return (uint8_t)(sign | ((uint8_t)e << 3) | (uint8_t)m);
}

static float load_scale_elem(const void* sc, uint32_t dt, int64_t idx) {
    if (dt == RAD_F32) return ((const float*)sc)[idx];
    return ktq_hpack_bf16_to_f32(((const uint16_t*)sc)[idx]);
}

static void store_scale_elem(void* sc, uint32_t dt, int64_t idx, float v) {
    if (dt == RAD_F32) {
        ((float*)sc)[idx] = v;
    } else {
        ((uint16_t*)sc)[idx] = ktq_hpack_f32_to_bf16(v);
    }
}

/* ------------------------------------------------------------------ CRC32 (IEEE 802.3) */
uint32_t ktq_hpack_crc32(const uint8_t* data, size_t n) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < n; ++i) {
        crc ^= (uint32_t)data[i];
        for (int b = 0; b < 8; ++b) {
            const uint32_t mask = (uint32_t)-(int32_t)(crc & 1u);
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return ~crc;
}

/* ------------------------------------------------------------------ Header read / write */
int ktq_hpack_header_write(const KtqHpackHeader* h, uint8_t out[KTQ_HPACK_HEADER_BYTES]) {
    if (!h || !out) return RAD_E_INVAL;
    if (h->version != KTQ_HPACK_VERSION) return RAD_E_FORMAT;
    if (h->payload != KTQ_HPACK_I8 && h->payload != KTQ_HPACK_F8E4M3 &&
        h->payload != KTQ_HPACK_BF16)
        return RAD_E_FORMAT;
    memset(out, 0, KTQ_HPACK_HEADER_BYTES);
    memcpy(out + 0, kMagic, 8);
    put_u32(out + 8, h->version);
    put_u32(out + 12, h->payload);
    put_u32(out + 16, h->flags);
    put_u32(out + 20, h->group);
    put_u64(out + 24, h->rows);
    put_u64(out + 32, h->cols);
    put_u64(out + 40, h->stream_used_bytes);
    memcpy(out + 48, h->lens0, 256);
    memcpy(out + 304, h->lens1, 256);
    /* Bytes 560..571 reserved (0); bytes 572..575 CRC32 over bytes 0..571. */
    const uint32_t crc = ktq_hpack_crc32(out, 572);
    put_u32(out + 572, crc);
    return RAD_OK;
}

int ktq_hpack_header_read(const uint8_t in[KTQ_HPACK_HEADER_BYTES], KtqHpackHeader* out) {
    if (!in || !out) return RAD_E_INVAL;
    if (memcmp(in, kMagic, 8) != 0) return RAD_E_FORMAT;
    const uint32_t want_crc = get_u32(in + 572);
    const uint32_t got_crc = ktq_hpack_crc32(in, 572);
    if (want_crc != got_crc) return RAD_E_FORMAT;
    KtqHpackHeader h;
    memset(&h, 0, sizeof h);
    h.version = get_u32(in + 8);
    h.payload = get_u32(in + 12);
    h.flags = get_u32(in + 16);
    h.group = get_u32(in + 20);
    h.rows = get_u64(in + 24);
    h.cols = get_u64(in + 32);
    h.stream_used_bytes = get_u64(in + 40);
    memcpy(h.lens0, in + 48, 256);
    memcpy(h.lens1, in + 304, 256);
    h.crc32 = want_crc;
    if (h.version != KTQ_HPACK_VERSION) return RAD_E_FORMAT;
    if (h.payload != KTQ_HPACK_I8 && h.payload != KTQ_HPACK_F8E4M3 &&
        h.payload != KTQ_HPACK_BF16)
        return RAD_E_FORMAT;
    if (h.rows == 0 || h.cols == 0) return RAD_E_SHAPE;
    *out = h;
    return RAD_OK;
}

/* ------------------------------------------------------------------ Length-limited canonical Huffman */
typedef struct SymFreq {
    uint64_t freq;
    int      sym;
} SymFreq;

static int cmp_sym_desc(const void* a, const void* b) {
    const SymFreq* x = (const SymFreq*)a;
    const SymFreq* y = (const SymFreq*)b;
    if (x->freq != y->freq) return x->freq > y->freq ? -1 : 1;
    return x->sym - y->sym;
}

int ktq_hpack_build_lengths(const uint64_t counts[256], int max_bits, uint8_t lens[256]) {
    if (!counts || !lens || max_bits < 8 || max_bits > KTQ_HPACK_MAX_BITS) return RAD_E_INVAL;
    memset(lens, 0, 256);

    SymFreq syms[256];
    int n = 0;
    for (int s = 0; s < 256; ++s) {
        if (counts[s] > 0) {
            syms[n].freq = counts[s];
            syms[n].sym = s;
            ++n;
        }
    }
    if (n == 0) return RAD_OK;
    if (n == 1) {
        lens[syms[0].sym] = 1;
        return RAD_OK;
    }

    qsort(syms, (size_t)n, sizeof syms[0], cmp_sym_desc);

    /* Standard Huffman tree via two sorted queues (O(n), exact depths). */
    /* Leaves are in ascending order at leaf[0..n-1] = syms[n-1..0]. */
    uint64_t weight[512];
    int parent[512];
    int depth[512];
    for (int i = 0; i < n; ++i) {
        weight[i] = syms[n - 1 - i].freq;
        parent[i] = -1;
        depth[i] = 0;
    }
    int leaf_i = 0, node_i = n, node_end = n;
    for (int step = 0; step < n - 1; ++step) {
        int c[2];
        for (int k = 0; k < 2; ++k) {
            if (leaf_i < n && (node_i >= node_end || weight[leaf_i] <= weight[node_i])) {
                c[k] = leaf_i++;
            } else {
                c[k] = node_i++;
            }
        }
        const int id = node_end++;
        weight[id] = weight[c[0]] + weight[c[1]];
        parent[c[0]] = id;
        parent[c[1]] = id;
        parent[id] = -1;
        depth[id] = 0;
    }
    for (int i = node_end - 2; i >= 0; --i) {
        depth[i] = depth[parent[i]] + 1;
    }

    /* Map back to descending frequency order: len_d[0] is most frequent symbol. */
    int len_d[256];
    const uint32_t kraft_max = 1u << max_bits;
    uint32_t kraft = 0;
    for (int i = 0; i < n; ++i) {
        int d = depth[n - 1 - i];
        if (d < 1) d = 1;
        if (d > max_bits) d = max_bits;
        len_d[i] = d;
        kraft += 1u << (max_bits - d);
    }

    /* Enforce Kraft inequality (kraft <= 2^max_bits) by lengthening lowest-frequency symbols. */
    while (kraft > kraft_max) {
        int pick = -1;
        for (int i = n - 1; i >= 0; --i) {
            if (len_d[i] < max_bits) {
                pick = i;
                break;
            }
        }
        if (pick < 0) return RAD_E_STATE;
        len_d[pick] += 1;
        kraft -= 1u << (max_bits - len_d[pick]);
    }

    /* Tighten spare Kraft budget by shortening highest-frequency symbols where safe. */
    while (kraft < kraft_max) {
        int pick = -1;
        for (int i = 0; i < n; ++i) {
            if (len_d[i] > 1) {
                const uint32_t delta = 1u << (max_bits - len_d[i]);
                if (kraft + delta <= kraft_max) {
                    pick = i;
                    break;
                }
            }
        }
        if (pick < 0) break;
        const uint32_t delta = 1u << (max_bits - len_d[pick]);
        len_d[pick] -= 1;
        kraft += delta;
    }

    for (int i = 0; i < n; ++i) {
        lens[syms[i].sym] = (uint8_t)len_d[i];
    }
    return RAD_OK;
}

static uint16_t bitrev_u16(uint16_t code, int len) {
    uint16_t r = 0;
    for (int i = 0; i < len; ++i) {
        r = (uint16_t)((r << 1) | ((code >> i) & 1u));
    }
    return r;
}

static int validate_and_assign_codes(const uint8_t lens[256], uint16_t rcodes[256], int* n_active) {
    int bl_count[KTQ_HPACK_MAX_BITS + 1];
    memset(bl_count, 0, sizeof bl_count);
    int active = 0;
    uint32_t kraft = 0;
    for (int s = 0; s < 256; ++s) {
        const uint8_t l = lens[s];
        if (l == 0) continue;
        if (l > KTQ_HPACK_MAX_BITS) return RAD_E_FORMAT;
        bl_count[l]++;
        active++;
        kraft += 1u << (KTQ_HPACK_MAX_BITS - l);
    }
    if (kraft > KTQ_HPACK_LUT_SIZE) return RAD_E_FORMAT;
    uint16_t next_code[KTQ_HPACK_MAX_BITS + 1];
    uint32_t code = 0;
    next_code[0] = 0;
    for (int bits = 1; bits <= KTQ_HPACK_MAX_BITS; ++bits) {
        code = (code + (uint32_t)bl_count[bits - 1]) << 1;
        next_code[bits] = (uint16_t)code;
    }
    memset(rcodes, 0, 256 * sizeof(uint16_t));
    for (int s = 0; s < 256; ++s) {
        const uint8_t l = lens[s];
        if (l == 0) continue;
        const uint16_t c = next_code[l]++;
        rcodes[s] = bitrev_u16(c, l);
    }
    if (n_active) *n_active = active;
    return RAD_OK;
}

int ktq_hpack_build_enc_table(const uint8_t lens[256], KtqHpackEncTable* out) {
    if (!lens || !out) return RAD_E_INVAL;
    memset(out, 0, sizeof *out);
    const int rc = validate_and_assign_codes(lens, out->rcode, NULL);
    if (rc != RAD_OK) return rc;
    memcpy(out->len, lens, 256);
    return RAD_OK;
}

static int build_one_dec_lut(const uint8_t lens[256], uint16_t lut[KTQ_HPACK_LUT_SIZE]) {
    uint16_t rcodes[256];
    int active = 0;
    const int rc = validate_and_assign_codes(lens, rcodes, &active);
    if (rc != RAD_OK) return rc;
    memset(lut, 0, KTQ_HPACK_LUT_SIZE * sizeof(uint16_t));
    if (active == 0) return RAD_OK;
    for (int s = 0; s < 256; ++s) {
        const uint8_t l = lens[s];
        if (l == 0) continue;
        const uint16_t entry = (uint16_t)(((uint16_t)s << 4) | (uint16_t)l);
        const uint32_t step = 1u << l;
        for (uint32_t idx = rcodes[s]; idx < KTQ_HPACK_LUT_SIZE; idx += step) {
            lut[idx] = entry;
        }
    }
    return RAD_OK;
}

int ktq_hpack_build_dec_lut(const KtqHpackHeader* h, KtqHpackDecLut* out) {
    if (!h || !out) return RAD_E_INVAL;
    memset(out, 0, sizeof *out);
    int rc = build_one_dec_lut(h->lens0, out->lut0);
    if (rc != RAD_OK) return rc;
    if (h->payload == KTQ_HPACK_BF16) {
        rc = build_one_dec_lut(h->lens1, out->lut1);
        if (rc != RAD_OK) return rc;
    }
    out->payload = h->payload;
    out->flags = h->flags;
    out->group = h->group;
    out->crc32 = h->crc32;
    out->rows = h->rows;
    out->cols = h->cols;
    out->stream_used_bytes = h->stream_used_bytes;
    return RAD_OK;
}

int64_t ktq_hpack_raw_row_bytes(uint32_t payload, int64_t cols) {
    if (cols <= 0) return 0;
    if (payload == KTQ_HPACK_BF16) return cols * 2;
    if (payload == KTQ_HPACK_I8 || payload == KTQ_HPACK_F8E4M3) return cols;
    return 0;
}

/* ------------------------------------------------------------------ Bitstream encode */
typedef struct BitWriter {
    uint8_t* dst;
    size_t   cap;
    size_t   pos;
    uint64_t buf;
    int      nbits;
    int      overflow;
} BitWriter;

static inline void bw_put(BitWriter* w, uint16_t rcode, uint8_t len) {
    w->buf |= (uint64_t)rcode << w->nbits;
    w->nbits += (int)len;
    while (w->nbits >= 8) {
        if (w->pos < w->cap) {
            w->dst[w->pos++] = (uint8_t)(w->buf & 0xFFu);
        } else {
            w->overflow = 1;
        }
        w->buf >>= 8;
        w->nbits -= 8;
    }
}

static inline void bw_flush(BitWriter* w) {
    if (w->nbits > 0) {
        if (w->pos < w->cap) {
            w->dst[w->pos++] = (uint8_t)(w->buf & 0xFFu);
        } else {
            w->overflow = 1;
        }
        w->buf = 0;
        w->nbits = 0;
    }
}

static int64_t encode_stream_u8(const uint8_t* row, int64_t start, int64_t step, int64_t cols,
                                const KtqHpackEncTable* t0, uint8_t* dst, size_t cap) {
    BitWriter w = { dst, cap, 0, 0, 0, 0 };
    for (int64_t i = start; i < cols; i += step) {
        const uint8_t s = row[i];
        const uint8_t l = t0->len[s];
        if (l == 0) return -1;
        bw_put(&w, t0->rcode[s], l);
        if (w.overflow) return -2;
    }
    bw_flush(&w);
    return w.overflow ? -2 : (int64_t)w.pos;
}

static int64_t encode_stream_bf16(const uint16_t* row, int64_t start, int64_t step, int64_t cols,
                                  const KtqHpackEncTable* t0, const KtqHpackEncTable* t1,
                                  uint8_t* dst, size_t cap) {
    BitWriter w = { dst, cap, 0, 0, 0, 0 };
    for (int64_t i = start; i < cols; i += step) {
        const uint16_t h = row[i];
        const uint8_t exp = (uint8_t)((h >> 7) & 0xFFu);
        const uint8_t sm  = (uint8_t)(((h >> 8) & 0x80u) | (h & 0x7Fu));
        const uint8_t l0 = t0->len[exp], l1 = t1->len[sm];
        if (l0 == 0 || l1 == 0) return -1;
        bw_put(&w, t0->rcode[exp], l0);
        bw_put(&w, t1->rcode[sm], l1);
        if (w.overflow) return -2;
    }
    bw_flush(&w);
    return w.overflow ? -2 : (int64_t)w.pos;
}

int64_t ktq_hpack_encode_row_u8(const uint8_t* row, int64_t cols, const KtqHpackEncTable* t0,
                                uint32_t flags, uint8_t* dst, size_t dst_cap, int* is_raw) {
    if (!row || !t0 || !dst || !is_raw || cols <= 0) return RAD_E_INVAL;
    const size_t raw_bytes = (size_t)cols;
    if (dst_cap < raw_bytes) return RAD_E_NOMEM;
    const size_t pack_budget = raw_bytes > 0 ? raw_bytes - 1 : 0; /* strictly smaller than raw */
    const int use4 = (flags & KTQ_HPACK_FLAG_INTERLEAVE4) && cols >= 512 && cols <= 65535;
    int ok = 1;
    size_t used = 0;

    if (use4) {
        if (pack_budget <= 6) {
            ok = 0;
        } else {
            size_t off = 6;
            uint16_t slen[3] = { 0, 0, 0 };
            for (int lane = 0; lane < 4; ++lane) {
                const int64_t n = encode_stream_u8(row, lane, 4, cols, t0, dst + off,
                                                   pack_budget - off);
                if (n < 0) { ok = 0; break; }
                if (lane < 3) {
                    if (n > 65535) { ok = 0; break; }
                    slen[lane] = (uint16_t)n;
                }
                off += (size_t)n;
            }
            if (ok) {
                put_u16(dst + 0, slen[0]);
                put_u16(dst + 2, slen[1]);
                put_u16(dst + 4, slen[2]);
                used = off;
            }
        }
    } else {
        const int64_t n = encode_stream_u8(row, 0, 1, cols, t0, dst, pack_budget);
        if (n < 0) ok = 0;
        else used = (size_t)n;
    }

    if (ok && used < raw_bytes) {
        *is_raw = 0;
        return (int64_t)used;
    }
    memcpy(dst, row, raw_bytes);
    *is_raw = 1;
    return (int64_t)raw_bytes;
}

int64_t ktq_hpack_encode_row_bf16(const uint16_t* row, int64_t cols, const KtqHpackEncTable* t0,
                                  const KtqHpackEncTable* t1, uint32_t flags,
                                  uint8_t* dst, size_t dst_cap, int* is_raw) {
    if (!row || !t0 || !t1 || !dst || !is_raw || cols <= 0) return RAD_E_INVAL;
    if ((uint64_t)cols > (uint64_t)(SIZE_MAX / 2)) return RAD_E_NOMEM;
    const size_t raw_bytes = (size_t)cols * 2;
    if (dst_cap < raw_bytes) return RAD_E_NOMEM;
    const size_t pack_budget = raw_bytes > 0 ? raw_bytes - 1 : 0;
    const int use4 = (flags & KTQ_HPACK_FLAG_INTERLEAVE4) && cols >= 512 && cols <= 65535;
    int ok = 1;
    size_t used = 0;

    if (use4) {
        if (pack_budget <= 6) {
            ok = 0;
        } else {
            size_t off = 6;
            uint16_t slen[3] = { 0, 0, 0 };
            for (int lane = 0; lane < 4; ++lane) {
                const int64_t n = encode_stream_bf16(row, lane, 4, cols, t0, t1, dst + off,
                                                     pack_budget - off);
                if (n < 0) { ok = 0; break; }
                if (lane < 3) {
                    if (n > 65535) { ok = 0; break; }
                    slen[lane] = (uint16_t)n;
                }
                off += (size_t)n;
            }
            if (ok) {
                put_u16(dst + 0, slen[0]);
                put_u16(dst + 2, slen[1]);
                put_u16(dst + 4, slen[2]);
                used = off;
            }
        }
    } else {
        const int64_t n = encode_stream_bf16(row, 0, 1, cols, t0, t1, dst, pack_budget);
        if (n < 0) ok = 0;
        else used = (size_t)n;
    }

    if (ok && used < raw_bytes) {
        *is_raw = 0;
        return (int64_t)used;
    }
    memcpy(dst, row, raw_bytes);
    *is_raw = 1;
    return (int64_t)raw_bytes;
}

/* ------------------------------------------------------------------ Fast Bitstream decode */
typedef struct BitReader {
    const uint8_t* p;
    const uint8_t* end;
    uint64_t       buf;
    int            nbits;
} BitReader;

static inline void br_init(BitReader* r, const uint8_t* p, size_t len) {
    r->p = p;
    r->end = p + len;
    r->buf = 0;
    r->nbits = 0;
}

static inline void br_refill(BitReader* r) {
    if (r->p + 8 <= r->end) {
        uint64_t word;
        memcpy(&word, r->p, sizeof word);
        r->buf |= word << r->nbits;
        const int consume = (63 - r->nbits) >> 3;
        r->p += consume;
        r->nbits += consume << 3;
    } else {
        while (r->nbits <= 56 && r->p < r->end) {
            r->buf |= (uint64_t)(*r->p++) << r->nbits;
            r->nbits += 8;
        }
    }
}

static inline uint8_t br_sym(BitReader* r, const uint16_t lut[KTQ_HPACK_LUT_SIZE]) {
    if (r->nbits < KTQ_HPACK_MAX_BITS) br_refill(r);
    const uint16_t e = lut[r->buf & (KTQ_HPACK_LUT_SIZE - 1u)];
    const int len = (int)(e & 15u);
    r->buf >>= len;
    r->nbits -= len;
    return (uint8_t)(e >> 4);
}

int ktq_hpack_decode_row_u8(const KtqHpackDecLut* dec, const uint8_t* src, size_t src_len,
                            int is_raw, uint8_t* dst) {
    if (!dec || !src || !dst) return RAD_E_INVAL;
    const int64_t cols = (int64_t)dec->cols;
    if (is_raw) {
        if (src_len < (size_t)cols) return RAD_E_FORMAT;
        memcpy(dst, src, (size_t)cols);
        return RAD_OK;
    }
    const int use4 = (dec->flags & KTQ_HPACK_FLAG_INTERLEAVE4) && cols >= 512 && cols <= 65535;
    if (use4) {
        if (src_len < 6) return RAD_E_FORMAT;
        const size_t l0 = get_u16(src + 0);
        const size_t l1 = get_u16(src + 2);
        const size_t l2 = get_u16(src + 4);
        if (6 + l0 + l1 + l2 > src_len) return RAD_E_FORMAT;
        const size_t l3 = src_len - (6 + l0 + l1 + l2);
        BitReader r0, r1, r2, r3;
        br_init(&r0, src + 6, l0);
        br_init(&r1, src + 6 + l0, l1);
        br_init(&r2, src + 6 + l0 + l1, l2);
        br_init(&r3, src + 6 + l0 + l1 + l2, l3);
        const uint16_t* const lut = dec->lut0;
        const int64_t cols4 = cols & ~(int64_t)3;
        for (int64_t i = 0; i < cols4; i += 4) {
            if (r0.nbits < KTQ_HPACK_MAX_BITS) br_refill(&r0);
            if (r1.nbits < KTQ_HPACK_MAX_BITS) br_refill(&r1);
            if (r2.nbits < KTQ_HPACK_MAX_BITS) br_refill(&r2);
            if (r3.nbits < KTQ_HPACK_MAX_BITS) br_refill(&r3);
            const uint16_t e0 = lut[r0.buf & (KTQ_HPACK_LUT_SIZE - 1u)];
            const uint16_t e1 = lut[r1.buf & (KTQ_HPACK_LUT_SIZE - 1u)];
            const uint16_t e2 = lut[r2.buf & (KTQ_HPACK_LUT_SIZE - 1u)];
            const uint16_t e3 = lut[r3.buf & (KTQ_HPACK_LUT_SIZE - 1u)];
            r0.buf >>= (e0 & 15u); r0.nbits -= (int)(e0 & 15u);
            r1.buf >>= (e1 & 15u); r1.nbits -= (int)(e1 & 15u);
            r2.buf >>= (e2 & 15u); r2.nbits -= (int)(e2 & 15u);
            r3.buf >>= (e3 & 15u); r3.nbits -= (int)(e3 & 15u);
            dst[i + 0] = (uint8_t)(e0 >> 4);
            dst[i + 1] = (uint8_t)(e1 >> 4);
            dst[i + 2] = (uint8_t)(e2 >> 4);
            dst[i + 3] = (uint8_t)(e3 >> 4);
        }
        if (cols4 + 0 < cols) dst[cols4 + 0] = br_sym(&r0, lut);
        if (cols4 + 1 < cols) dst[cols4 + 1] = br_sym(&r1, lut);
        if (cols4 + 2 < cols) dst[cols4 + 2] = br_sym(&r2, lut);
        if (r0.nbits < 0 || r1.nbits < 0 || r2.nbits < 0 || r3.nbits < 0) return RAD_E_FORMAT;
        return RAD_OK;
    }
    BitReader r;
    br_init(&r, src, src_len);
    const uint16_t* const lut = dec->lut0;
    for (int64_t i = 0; i < cols; ++i) {
        dst[i] = br_sym(&r, lut);
    }
    return r.nbits < 0 ? RAD_E_FORMAT : RAD_OK;
}

int ktq_hpack_decode_row_bf16_raw(const KtqHpackDecLut* dec, const uint8_t* src, size_t src_len,
                                  int is_raw, uint16_t* dst) {
    if (!dec || !src || !dst) return RAD_E_INVAL;
    const int64_t cols = (int64_t)dec->cols;
    if (is_raw) {
        if (src_len < (size_t)cols * 2) return RAD_E_FORMAT;
        memcpy(dst, src, (size_t)cols * 2);
        return RAD_OK;
    }
    const int use4 = (dec->flags & KTQ_HPACK_FLAG_INTERLEAVE4) && cols >= 512 && cols <= 65535;
    const uint16_t* const l0t = dec->lut0;
    const uint16_t* const l1t = dec->lut1;
    if (use4) {
        if (src_len < 6) return RAD_E_FORMAT;
        const size_t l0 = get_u16(src + 0);
        const size_t l1 = get_u16(src + 2);
        const size_t l2 = get_u16(src + 4);
        if (6 + l0 + l1 + l2 > src_len) return RAD_E_FORMAT;
        const size_t l3 = src_len - (6 + l0 + l1 + l2);
        BitReader r0, r1, r2, r3;
        br_init(&r0, src + 6, l0);
        br_init(&r1, src + 6 + l0, l1);
        br_init(&r2, src + 6 + l0 + l1, l2);
        br_init(&r3, src + 6 + l0 + l1 + l2, l3);
        const int64_t cols4 = cols & ~(int64_t)3;
        for (int64_t i = 0; i < cols4; i += 4) {
            const uint8_t ex0 = br_sym(&r0, l0t), sm0 = br_sym(&r0, l1t);
            const uint8_t ex1 = br_sym(&r1, l0t), sm1 = br_sym(&r1, l1t);
            const uint8_t ex2 = br_sym(&r2, l0t), sm2 = br_sym(&r2, l1t);
            const uint8_t ex3 = br_sym(&r3, l0t), sm3 = br_sym(&r3, l1t);
            dst[i + 0] = (uint16_t)(((uint16_t)(sm0 & 0x80u) << 8) | ((uint16_t)ex0 << 7) | (sm0 & 0x7Fu));
            dst[i + 1] = (uint16_t)(((uint16_t)(sm1 & 0x80u) << 8) | ((uint16_t)ex1 << 7) | (sm1 & 0x7Fu));
            dst[i + 2] = (uint16_t)(((uint16_t)(sm2 & 0x80u) << 8) | ((uint16_t)ex2 << 7) | (sm2 & 0x7Fu));
            dst[i + 3] = (uint16_t)(((uint16_t)(sm3 & 0x80u) << 8) | ((uint16_t)ex3 << 7) | (sm3 & 0x7Fu));
        }
        BitReader* rem_r[3] = { &r0, &r1, &r2 };
        for (int64_t k = 0; cols4 + k < cols; ++k) {
            const uint8_t ex = br_sym(rem_r[k], l0t);
            const uint8_t sm = br_sym(rem_r[k], l1t);
            dst[cols4 + k] = (uint16_t)(((uint16_t)(sm & 0x80u) << 8) | ((uint16_t)ex << 7) | (sm & 0x7Fu));
        }
        if (r0.nbits < 0 || r1.nbits < 0 || r2.nbits < 0 || r3.nbits < 0) return RAD_E_FORMAT;
        return RAD_OK;
    }
    BitReader r;
    br_init(&r, src, src_len);
    for (int64_t i = 0; i < cols; ++i) {
        const uint8_t ex = br_sym(&r, l0t);
        const uint8_t sm = br_sym(&r, l1t);
        dst[i] = (uint16_t)(((uint16_t)(sm & 0x80u) << 8) | ((uint16_t)ex << 7) | (sm & 0x7Fu));
    }
    return r.nbits < 0 ? RAD_E_FORMAT : RAD_OK;
}

static float g_e4m3_f32_tab[256];

static void ktq_hpack_init_e4m3_tab(void) {
    for (int i = 0; i < 256; ++i) g_e4m3_f32_tab[i] = ktq_hpack_e4m3_to_f32((uint8_t)i);
}

#if defined(__unix__) || defined(__APPLE__)
static pthread_once_t g_e4m3_once = PTHREAD_ONCE_INIT;
static const float* e4m3_f32_table(void) {
    (void)pthread_once(&g_e4m3_once, ktq_hpack_init_e4m3_tab);
    return g_e4m3_f32_tab;
}
#else
static volatile int g_e4m3_ready = 0;
static volatile unsigned char g_e4m3_lock = 0;
static const float* e4m3_f32_table(void) {
    if (__atomic_load_n(&g_e4m3_ready, __ATOMIC_ACQUIRE)) return g_e4m3_f32_tab;
    while (__atomic_test_and_set(&g_e4m3_lock, __ATOMIC_ACQUIRE)) {}
    if (!__atomic_load_n(&g_e4m3_ready, __ATOMIC_RELAXED)) {
        ktq_hpack_init_e4m3_tab();
        __atomic_store_n(&g_e4m3_ready, 1, __ATOMIC_RELEASE);
    }
    __atomic_clear(&g_e4m3_lock, __ATOMIC_RELEASE);
    return g_e4m3_f32_tab;
}
#endif

int ktq_hpack_decode_row_to_bf16(const KtqHpackDecLut* dec, const uint8_t* src, size_t src_len,
                                 int is_raw, const void* row_scale, uint32_t scale_dtype,
                                 float mult, uint16_t* dst_bf16) {
    if (!dec || !src || !dst_bf16) return RAD_E_INVAL;
    const int64_t cols = (int64_t)dec->cols;
    if (dec->payload == KTQ_HPACK_BF16) {
        const int rc = ktq_hpack_decode_row_bf16_raw(dec, src, src_len, is_raw, dst_bf16);
        if (rc != RAD_OK) return rc;
        if (mult != 1.0f) {
            for (int64_t i = 0; i < cols; ++i) {
                dst_bf16[i] = ktq_hpack_f32_to_bf16(ktq_hpack_bf16_to_f32(dst_bf16[i]) * mult);
            }
        }
        return RAD_OK;
    }
    if (!row_scale) return RAD_E_INVAL;
    uint8_t stack_buf[8192];
    uint8_t* codes = (cols <= (int64_t)sizeof stack_buf) ? stack_buf : (uint8_t*)malloc((size_t)cols);
    if (!codes) return RAD_E_NOMEM;
    const int rc = ktq_hpack_decode_row_u8(dec, src, src_len, is_raw, codes);
    if (rc != RAD_OK) {
        if (codes != stack_buf) free(codes);
        return rc;
    }
    const int64_t grp = (dec->flags & KTQ_HPACK_FLAG_GLOBAL_SCALE)
                            ? cols
                            : (dec->group > 0 ? (int64_t)dec->group : cols);
    if (dec->payload == KTQ_HPACK_I8) {
        if (grp >= cols) {
            const float sc = load_scale_elem(row_scale, scale_dtype, 0);
            for (int64_t i = 0; i < cols; ++i) {
                dst_bf16[i] = ktq_hpack_f32_to_bf16((float)(int8_t)codes[i] * sc * mult);
            }
        } else {
            for (int64_t g = 0, gi = 0; g < cols; g += grp, ++gi) {
                const float sc = load_scale_elem(row_scale, scale_dtype, gi);
                const int64_t end = (g + grp < cols) ? (g + grp) : cols;
                for (int64_t i = g; i < end; ++i) {
                    dst_bf16[i] = ktq_hpack_f32_to_bf16((float)(int8_t)codes[i] * sc * mult);
                }
            }
        }
    } else if (dec->payload == KTQ_HPACK_F8E4M3) {
        const float* const tab = e4m3_f32_table();
        if (grp >= cols) {
            const float sc = load_scale_elem(row_scale, scale_dtype, 0);
            for (int64_t i = 0; i < cols; ++i) {
                dst_bf16[i] = ktq_hpack_f32_to_bf16(tab[codes[i]] * sc * mult);
            }
        } else {
            for (int64_t g = 0, gi = 0; g < cols; g += grp, ++gi) {
                const float sc = load_scale_elem(row_scale, scale_dtype, gi);
                const int64_t end = (g + grp < cols) ? (g + grp) : cols;
                for (int64_t i = g; i < end; ++i) {
                    dst_bf16[i] = ktq_hpack_f32_to_bf16(tab[codes[i]] * sc * mult);
                }
            }
        }
    } else {
        if (codes != stack_buf) free(codes);
        return RAD_E_DTYPE;
    }
    if (codes != stack_buf) free(codes);
    return RAD_OK;
}

int ktq_hpack_decode_row_to_f32(const KtqHpackDecLut* dec, const uint8_t* src, size_t src_len,
                                int is_raw, const void* row_scale, uint32_t scale_dtype,
                                float mult, float* dst_f32) {
    if (!dec || !src || !dst_f32) return RAD_E_INVAL;
    const int64_t cols = (int64_t)dec->cols;
    if (dec->payload == KTQ_HPACK_BF16) {
        uint16_t stack_h[8192];
        uint16_t* h = (cols <= 8192) ? stack_h : (uint16_t*)malloc((size_t)cols * sizeof(uint16_t));
        if (!h) return RAD_E_NOMEM;
        const int rc = ktq_hpack_decode_row_bf16_raw(dec, src, src_len, is_raw, h);
        if (rc == RAD_OK) {
            for (int64_t i = 0; i < cols; ++i) dst_f32[i] = ktq_hpack_bf16_to_f32(h[i]) * mult;
        }
        if (h != stack_h) free(h);
        return rc;
    }
    if (!row_scale) return RAD_E_INVAL;
    uint8_t stack_buf[8192];
    uint8_t* codes = (cols <= (int64_t)sizeof stack_buf) ? stack_buf : (uint8_t*)malloc((size_t)cols);
    if (!codes) return RAD_E_NOMEM;
    const int rc = ktq_hpack_decode_row_u8(dec, src, src_len, is_raw, codes);
    if (rc != RAD_OK) {
        if (codes != stack_buf) free(codes);
        return rc;
    }
    const int64_t grp = (dec->flags & KTQ_HPACK_FLAG_GLOBAL_SCALE)
                            ? cols
                            : (dec->group > 0 ? (int64_t)dec->group : cols);
    if (dec->payload == KTQ_HPACK_I8) {
        if (grp >= cols) {
            const float sc = load_scale_elem(row_scale, scale_dtype, 0);
            for (int64_t i = 0; i < cols; ++i) dst_f32[i] = (float)(int8_t)codes[i] * sc * mult;
        } else {
            for (int64_t g = 0, gi = 0; g < cols; g += grp, ++gi) {
                const float sc = load_scale_elem(row_scale, scale_dtype, gi);
                const int64_t end = (g + grp < cols) ? (g + grp) : cols;
                for (int64_t i = g; i < end; ++i) dst_f32[i] = (float)(int8_t)codes[i] * sc * mult;
            }
        }
    } else if (dec->payload == KTQ_HPACK_F8E4M3) {
        const float* const tab = e4m3_f32_table();
        if (grp >= cols) {
            const float sc = load_scale_elem(row_scale, scale_dtype, 0);
            for (int64_t i = 0; i < cols; ++i) dst_f32[i] = tab[codes[i]] * sc * mult;
        } else {
            for (int64_t g = 0, gi = 0; g < cols; g += grp, ++gi) {
                const float sc = load_scale_elem(row_scale, scale_dtype, gi);
                const int64_t end = (g + grp < cols) ? (g + grp) : cols;
                for (int64_t i = g; i < end; ++i) dst_f32[i] = tab[codes[i]] * sc * mult;
            }
        }
    } else {
        if (codes != stack_buf) free(codes);
        return RAD_E_DTYPE;
    }
    if (codes != stack_buf) free(codes);
    return RAD_OK;
}

/* ------------------------------------------------------------------ Full-table quantize & pack */
int ktq_hpack_pack_f32(const float* src, int64_t rows, int64_t cols, uint32_t payload,
                       uint32_t scale_dtype, int64_t group,
                       uint8_t header_out[KTQ_HPACK_HEADER_BYTES], uint64_t* offsets_out,
                       uint8_t* stream_out, int64_t stream_cap, void* scale_out,
                       int64_t* used_bytes_out) {
    if (!src || !header_out || !offsets_out || !stream_out || rows <= 0 || cols <= 0 || stream_cap <= 0)
        return RAD_E_INVAL;
    if (payload != KTQ_HPACK_I8 && payload != KTQ_HPACK_F8E4M3 && payload != KTQ_HPACK_BF16)
        return RAD_E_DTYPE;

    const int global_scale = (payload == KTQ_HPACK_F8E4M3 && group < 0);
    const int64_t grp = (payload == KTQ_HPACK_BF16 || global_scale || group == 0) ? cols : group;
    if (payload != KTQ_HPACK_BF16) {
        if (!scale_out) return RAD_E_INVAL;
        if (scale_dtype != RAD_BF16 && scale_dtype != RAD_F32) return RAD_E_DTYPE;
        if (!global_scale && (grp <= 0 || (cols % grp) != 0)) return RAD_E_SHAPE;
    }

    const int64_t ng = global_scale ? 1 : (cols / grp);
    uint64_t counts0[256], counts1[256];
    memset(counts0, 0, sizeof counts0);
    memset(counts1, 0, sizeof counts1);

    /* Pass 1: quantize rows and build exact symbol histograms.
     * Keep quantized rows in a temporary buffer so Pass 2 encodes the identical bytes. */
    uint8_t* q_u8 = NULL;
    uint16_t* q_bf16 = NULL;
    if (payload == KTQ_HPACK_BF16) {
        if ((uint64_t)rows > (uint64_t)SIZE_MAX / ((size_t)cols * sizeof(uint16_t))) return RAD_E_NOMEM;
        q_bf16 = (uint16_t*)malloc((size_t)rows * (size_t)cols * sizeof(uint16_t));
        if (!q_bf16) return RAD_E_NOMEM;
        for (int64_t r = 0; r < rows; ++r) {
            const float* sr = src + r * cols;
            uint16_t* dr = q_bf16 + r * cols;
            for (int64_t c = 0; c < cols; ++c) {
                const uint16_t h = ktq_hpack_f32_to_bf16(sr[c]);
                dr[c] = h;
                counts0[(h >> 7) & 0xFFu]++;
                counts1[((h >> 8) & 0x80u) | (h & 0x7Fu)]++;
            }
        }
    } else {
        if ((uint64_t)rows > (uint64_t)SIZE_MAX / (size_t)cols) return RAD_E_NOMEM;
        q_u8 = (uint8_t*)malloc((size_t)rows * (size_t)cols);
        if (!q_u8) return RAD_E_NOMEM;

        float g_scale = 1.0f;
        if (global_scale) {
            float amax = 0.0f;
            const int64_t total = rows * cols;
            for (int64_t i = 0; i < total; ++i) {
                const float a = fabsf(src[i]);
                if (a > amax) amax = a;
            }
            const float raw_s = amax > 0.0f ? (amax / 448.0f) : 1.0f;
            store_scale_elem(scale_out, scale_dtype, 0, raw_s);
            g_scale = load_scale_elem(scale_out, scale_dtype, 0);
            if (!(g_scale > 0.0f)) g_scale = 1.0f;
        }

        const float denom = (payload == KTQ_HPACK_I8) ? 127.0f : 448.0f;
        for (int64_t r = 0; r < rows; ++r) {
            const float* sr = src + r * cols;
            uint8_t* dr = q_u8 + r * cols;
            if (global_scale) {
                const float inv = 1.0f / g_scale;
                for (int64_t c = 0; c < cols; ++c) {
                    const uint8_t b = ktq_hpack_f32_to_e4m3(sr[c] * inv);
                    dr[c] = b;
                    counts0[b]++;
                }
            } else {
                for (int64_t gi = 0; gi < ng; ++gi) {
                    const int64_t c0 = gi * grp;
                    float amax = 0.0f;
                    for (int64_t c = 0; c < grp; ++c) {
                        const float a = fabsf(sr[c0 + c]);
                        if (a > amax) amax = a;
                    }
                    const float raw_s = amax > 0.0f ? (amax / denom) : 1.0f;
                    store_scale_elem(scale_out, scale_dtype, r * ng + gi, raw_s);
                    float sc = load_scale_elem(scale_out, scale_dtype, r * ng + gi);
                    if (!(sc > 0.0f)) sc = 1.0f;
                    const float inv = 1.0f / sc;
                    if (payload == KTQ_HPACK_I8) {
                        for (int64_t c = 0; c < grp; ++c) {
                            float q = nearbyintf(sr[c0 + c] * inv);
                            if (isnan(q)) q = 0.0f;
                            if (q > 127.0f) q = 127.0f;
                            if (q < -127.0f) q = -127.0f;
                            const uint8_t b = (uint8_t)(int8_t)q;
                            dr[c0 + c] = b;
                            counts0[b]++;
                        }
                    } else {
                        for (int64_t c = 0; c < grp; ++c) {
                            const uint8_t b = ktq_hpack_f32_to_e4m3(sr[c0 + c] * inv);
                            dr[c0 + c] = b;
                            counts0[b]++;
                        }
                    }
                }
            }
        }
    }

    /* Build canonical Huffman tables. */
    KtqHpackHeader hdr;
    memset(&hdr, 0, sizeof hdr);
    hdr.version = KTQ_HPACK_VERSION;
    hdr.payload = payload;
    hdr.flags = (cols >= 512 && cols <= 65535) ? KTQ_HPACK_FLAG_INTERLEAVE4 : 0u;
    if (global_scale) hdr.flags |= KTQ_HPACK_FLAG_GLOBAL_SCALE;
    hdr.group = (payload == KTQ_HPACK_BF16 || global_scale) ? 0u : (uint32_t)grp;
    hdr.rows = (uint64_t)rows;
    hdr.cols = (uint64_t)cols;

    int rc = ktq_hpack_build_lengths(counts0, KTQ_HPACK_MAX_BITS, hdr.lens0);
    if (rc == RAD_OK && payload == KTQ_HPACK_BF16) {
        rc = ktq_hpack_build_lengths(counts1, KTQ_HPACK_MAX_BITS, hdr.lens1);
    }
    KtqHpackEncTable et0, et1;
    if (rc == RAD_OK) rc = ktq_hpack_build_enc_table(hdr.lens0, &et0);
    if (rc == RAD_OK && payload == KTQ_HPACK_BF16) {
        rc = ktq_hpack_build_enc_table(hdr.lens1, &et1);
    }
    if (rc != RAD_OK) {
        free(q_u8);
        free(q_bf16);
        return rc;
    }

    /* Pass 2: pack every row into stream_out (tracking exact total even on cap overflow). */
    const size_t raw_rb = (size_t)ktq_hpack_raw_row_bytes(payload, cols);
    uint8_t* row_tmp = (uint8_t*)malloc(raw_rb);
    if (!row_tmp) {
        free(q_u8);
        free(q_bf16);
        return RAD_E_NOMEM;
    }

    int64_t pos = 0;
    int overflow = 0;
    for (int64_t r = 0; r < rows; ++r) {
        int is_raw = 0;
        int64_t n = 0;
        if (payload == KTQ_HPACK_BF16) {
            n = ktq_hpack_encode_row_bf16(q_bf16 + r * cols, cols, &et0, &et1, hdr.flags,
                                          row_tmp, raw_rb, &is_raw);
        } else {
            n = ktq_hpack_encode_row_u8(q_u8 + r * cols, cols, &et0, hdr.flags,
                                        row_tmp, raw_rb, &is_raw);
        }
        if (n < 0) {
            rc = (int)n;
            break;
        }
        offsets_out[r] = (uint64_t)pos | (is_raw ? KTQ_HPACK_ROW_RAW_FLAG : 0u);
        if (pos + n <= stream_cap) {
            memcpy(stream_out + pos, row_tmp, (size_t)n);
        } else {
            overflow = 1;
        }
        pos += n;
    }
    if (used_bytes_out) *used_bytes_out = pos;

    free(row_tmp);
    free(q_u8);
    free(q_bf16);
    if (rc != RAD_OK) return rc;
    if (overflow) return RAD_E_NOMEM;

    if (pos < stream_cap) {
        memset(stream_out + pos, 0, (size_t)(stream_cap - pos));
    }
    hdr.stream_used_bytes = (uint64_t)pos;
    return ktq_hpack_header_write(&hdr, header_out);
}

