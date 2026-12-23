/* SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright 2026 keptn42 */
/* embed_packed.cpp -- host kernel, schema, shape, and layout hooks for `embed_lookup_packed`. */
#include "embed_packed.h"
#include "ktq_hpack.h"
#include "rad_encoding.h"
#include "rad_plugin.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace {

const RadParamSpec kParams[] = {
    { "M",            RAD_P_INT, RAD_REQUIRED, 0 },
    { "n_embd",       RAD_P_INT, RAD_REQUIRED, 0 },
    { "n_vocab",      RAD_P_INT, RAD_REQUIRED, 0 },
    { "group",        RAD_P_INT, RAD_OPTIONAL, 0 },
    { "mult",         RAD_P_F64, RAD_OPTIONAL, 0 },
    { "dtype",        RAD_P_STR, RAD_OPTIONAL, 0 },
    { "vocab_offset", RAD_P_INT, RAD_OPTIONAL, 0 },
};

const RadOperandSpec kOperands[] = {
    { "tokens",  RAD_OPD_IN,     0 },
    { "header",  RAD_OPD_WEIGHT, 0 },
    { "offsets", RAD_OPD_WEIGHT, 0 },
    { "stream",  RAD_OPD_WEIGHT, 0 },
    { "scale",   RAD_OPD_WEIGHT, 1 },
    { "x",       RAD_OPD_OUT,    0 },
};

const RadOpSchema kSchema = {
    EMBED_PACKED_OP, kParams, 7, kOperands, EMBED_PACKED_N_OPD,
    "Host gather from a per-row lossless Huffman packed table (scheme ktq_hpack: header, uint64 "
    "offsets, packed bitstream, optional scale). Supports symmetric int8, FP8 E4M3, and bit-exact "
    "BF16 payloads; negative token id writes a zero row, id >= n_vocab fails with RAD_E_INVAL.",
};

struct Geom {
    int64_t ne, nv, group, voff;
    float   mult;
    uint32_t out_dt;
};

int parse_geom(const RadParam* p, int n_p, Geom* g) {
    g->ne = rad_param_geti(p, n_p, "n_embd", 0);
    g->nv = rad_param_geti(p, n_p, "n_vocab", 0);
    g->group = rad_param_geti(p, n_p, "group", 0);
    g->voff = rad_param_geti(p, n_p, "vocab_offset", 0);
    g->mult = (float)rad_param_getf(p, n_p, "mult", 1.0);
    const char* dt = rad_param_gets(p, n_p, "dtype", "bf16");
    if (!dt || std::strcmp(dt, "bf16") == 0) g->out_dt = RAD_BF16;
    else if (std::strcmp(dt, "f32") == 0) g->out_dt = RAD_F32;
    else return RAD_E_DTYPE;
    if (g->ne <= 0 || g->nv <= 0 || g->voff < 0) return RAD_E_SHAPE;
    if (g->group > 0 && (g->ne % g->group) != 0) return RAD_E_SHAPE;
    return RAD_OK;
}

/* Thread-safe cache of decoded flat 4096-entry Huffman LUTs keyed on (header ptr, crc32). */
struct LutCacheEntry {
    const uint8_t* ptr = nullptr;
    uint32_t       crc = 0;
    uint64_t       rows = 0;
    uint64_t       cols = 0;
    std::shared_ptr<KtqHpackDecLut> lut;
};

constexpr size_t kLutCacheCap = 32;
std::mutex g_lut_mu;
LutCacheEntry g_lut_cache[kLutCacheCap];
size_t g_lut_next = 0;

int get_dec_lut(const uint8_t* hdr_bytes, std::shared_ptr<KtqHpackDecLut>* out) {
    /* Fast CRC check from trailer bytes 572..575 before acquiring mutex. */
    const uint32_t crc = (uint32_t)hdr_bytes[572] | ((uint32_t)hdr_bytes[573] << 8) |
                         ((uint32_t)hdr_bytes[574] << 16) | ((uint32_t)hdr_bytes[575] << 24);
    {
        std::lock_guard<std::mutex> lk(g_lut_mu);
        for (size_t i = 0; i < kLutCacheCap; ++i) {
            const LutCacheEntry& e = g_lut_cache[i];
            if (e.ptr == hdr_bytes && e.crc == crc && e.lut) {
                *out = e.lut;
                return RAD_OK;
            }
        }
    }
    KtqHpackHeader h{};
    const int rc = ktq_hpack_header_read(hdr_bytes, &h);
    if (rc != RAD_OK) return rc;
    auto dec = std::make_shared<KtqHpackDecLut>();
    const int lrc = ktq_hpack_build_dec_lut(&h, dec.get());
    if (lrc != RAD_OK) return lrc;
    {
        std::lock_guard<std::mutex> lk(g_lut_mu);
        LutCacheEntry& slot = g_lut_cache[g_lut_next % kLutCacheCap];
        slot.ptr = hdr_bytes;
        slot.crc = h.crc32;
        slot.rows = h.rows;
        slot.cols = h.cols;
        slot.lut = dec;
        g_lut_next = (g_lut_next + 1) % kLutCacheCap;
    }
    *out = std::move(dec);
    return RAD_OK;
}

inline int64_t read_token_id(const RadTensor* tk, int64_t idx) {
    if (tk->dtype == RAD_I32) {
        return (int64_t)((const int32_t*)tk->data)[idx];
    }
    if (tk->dtype == RAD_I64) {
        return ((const int64_t*)tk->data)[idx];
    }
    return -1;
}

}  /* namespace */

extern "C" {

const RadOpSchema* embed_packed_schema(void) { return &kSchema; }

int embed_packed_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    Geom g;
    if (!out || parse_geom(p, n_p, &g) != RAD_OK) return RAD_E_UNSUPPORTED;
    const int64_t M = rad_param_getdim(p, n_p, "M", 0);
    if (M <= 0) return RAD_E_UNSUPPORTED;
    RadOpdDesc d{};
    d.idx_const = -1;
    d.fill = RAD_FILL_NORMAL;
    d.rank = 2;
    switch (operand) {
    case EMBED_PACKED_TOKENS:
        d.dtype = RAD_I32; d.rank = 1; d.shape[0] = M; d.fill = RAD_FILL_INDEX; d.idx_max = g.nv;
        break;
    case EMBED_PACKED_HEADER:
        d.dtype = RAD_U8; d.shape[0] = 1; d.shape[1] = KTQ_HPACK_HEADER_BYTES; d.fill = RAD_FILL_INDEX;
        break;
    case EMBED_PACKED_OFFSETS:
        d.dtype = RAD_I64; d.shape[0] = g.nv; d.shape[1] = 1; d.fill = RAD_FILL_INDEX;
        break;
    case EMBED_PACKED_STREAM:
        d.dtype = RAD_U8; d.shape[0] = 1; d.shape[1] = g.nv * g.ne; d.fill = RAD_FILL_INDEX;
        break;
    case EMBED_PACKED_SCALE: {
        const int64_t ng = (g.group > 0) ? (g.ne / g.group) : 1;
        d.dtype = RAD_BF16; d.shape[0] = g.nv; d.shape[1] = ng;
        break;
    }
    case EMBED_PACKED_X:
        d.dtype = g.out_dt; d.shape[0] = M; d.shape[1] = g.ne;
        break;
    default:
        return RAD_E_SHAPE;
    }
    *out = d;
    return RAD_OK;
}

int embed_packed_layout(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                        const int* sel, const RadTensor* planes, int n_planes, RadLayout* out) {
    (void)planes; (void)n_planes; (void)out;
    Geom g;
    if (parse_geom(p, n_p, &g) != RAD_OK) return RAD_E_SHAPE;
    int64_t cols = 0, scap = 0, sbc = 0;
    int has_sc = 0, gsc = 0;
    uint32_t sdt = 0;
    if (!enc || !sel || ktq_hpack_encoding_read(enc, &cols, &scap, &has_sc, &sdt, &sbc, &gsc) != RAD_OK)
        return RAD_E_DTYPE;
    if (cols != g.ne) return RAD_E_SHAPE;
    const int want = operand == EMBED_PACKED_HEADER  ? KTQ_HPACK_PLANE_HEADER
                   : operand == EMBED_PACKED_OFFSETS ? KTQ_HPACK_PLANE_OFFSETS
                   : operand == EMBED_PACKED_STREAM  ? KTQ_HPACK_PLANE_STREAM
                   : operand == EMBED_PACKED_SCALE   ? KTQ_HPACK_PLANE_SCALE
                   : -1;
    if (want < 0) return RAD_E_SHAPE;
    if (want == KTQ_HPACK_PLANE_SCALE && !has_sc) return RAD_E_SHAPE;
    if (sel[0] != want) return RAD_E_SHAPE;
    return RAD_E_UNSUPPORTED; /* read directly as stored (weight_file_direct == true) */
}

int embed_packed_host_launch(const RadArgs* a, RadStream s) {
    (void)s;
    if (!a || !a->t || a->n_t != EMBED_PACKED_N_OPD) return RAD_E_INVAL;
    Geom g;
    const int grc = parse_geom(a->p, a->n_p, &g);
    if (grc != RAD_OK) return grc;

    const RadTensor* tk  = rad_arg_in(a, EMBED_PACKED_TOKENS);
    const RadTensor* hdr = rad_arg_in(a, EMBED_PACKED_HEADER);
    const RadTensor* off = rad_arg_in(a, EMBED_PACKED_OFFSETS);
    const RadTensor* stm = rad_arg_in(a, EMBED_PACKED_STREAM);
    const RadTensor* sc  = &a->t[EMBED_PACKED_SCALE]; /* optional */
    const RadTensor* x   = rad_arg_in(a, EMBED_PACKED_X);
    if (!tk || !hdr || !off || !stm || !x) return RAD_E_INVAL;
    if (!tk->data || !hdr->data || !off->data || !stm->data || !x->data) return RAD_E_INVAL;

    if (tk->dtype != RAD_I32 && tk->dtype != RAD_I64) return RAD_E_DTYPE;
    if (hdr->dtype != RAD_U8 || off->dtype != RAD_I64 || stm->dtype != RAD_U8) return RAD_E_DTYPE;
    if (x->dtype != RAD_BF16 && x->dtype != RAD_F32) return RAD_E_DTYPE;
    if (!rad_tensor_is_contiguous(tk) || !rad_tensor_is_contiguous(hdr) ||
        !rad_tensor_is_contiguous(off) || !rad_tensor_is_contiguous(stm))
        return RAD_E_STRIDE;

    if (rad_tensor_numel(hdr) < KTQ_HPACK_HEADER_BYTES) return RAD_E_SHAPE;
    if (rad_tensor_numel(off) < g.nv) return RAD_E_SHAPE;

    const int64_t x_numel = rad_tensor_numel(x);
    if (x_numel <= 0 || (x_numel % g.ne) != 0) return RAD_E_SHAPE;
    const int64_t M = x_numel / g.ne;
    if (rad_tensor_numel(tk) < M) return RAD_E_SHAPE;

    /* x may be [M, n_embd] (possibly pitched on dim 0) or [T, H * n_embd] (contiguous). */
    const bool x_contig = rad_tensor_is_contiguous(x);
    const int64_t x_row_stride = (x->rank == 2 && x->shape[1] == g.ne && x->stride[1] == 1)
                                     ? x->stride[0]
                                     : (x_contig ? g.ne : -1);
    if (x_row_stride < g.ne) return RAD_E_STRIDE;

    std::shared_ptr<KtqHpackDecLut> dec;
    const int drc = get_dec_lut((const uint8_t*)hdr->data, &dec);
    if (drc != RAD_OK) return drc;
    if ((int64_t)dec->rows != g.nv || (int64_t)dec->cols != g.ne) return RAD_E_SHAPE;

    const int64_t stream_bytes = rad_tensor_numel(stm);
    if (dec->stream_used_bytes > (uint64_t)stream_bytes) return RAD_E_FORMAT;

    const bool need_scale = (dec->payload != KTQ_HPACK_BF16);
    const bool global_sc = (dec->flags & KTQ_HPACK_FLAG_GLOBAL_SCALE) != 0;
    int64_t sc_ng = 1;
    uint32_t sc_dt = RAD_BF16;
    int64_t sc_elem_bytes = 2;
    if (need_scale) {
        if (!sc->data) return RAD_E_INVAL;
        if (sc->dtype != RAD_BF16 && sc->dtype != RAD_F32) return RAD_E_DTYPE;
        if (!rad_tensor_is_contiguous(sc)) return RAD_E_STRIDE;
        sc_dt = sc->dtype;
        sc_elem_bytes = (sc_dt == RAD_F32) ? 4 : 2;
        if (global_sc) {
            if (rad_tensor_numel(sc) < 1) return RAD_E_SHAPE;
            sc_ng = 1;
        } else {
            const int64_t grp = dec->group > 0 ? (int64_t)dec->group : g.ne;
            if (grp <= 0 || (g.ne % grp) != 0) return RAD_E_SHAPE;
            sc_ng = g.ne / grp;
            if (rad_tensor_numel(sc) < g.nv * sc_ng) return RAD_E_SHAPE;
        }
    }

    const uint64_t* const offsets = (const uint64_t*)off->data;
    const uint8_t* const stream = (const uint8_t*)stm->data;
    const uint8_t* const sc_base = need_scale ? (const uint8_t*)sc->data : nullptr;
    const int64_t x_elem_bytes = (x->dtype == RAD_F32) ? 4 : 2;

    /* Validate token bounds upfront (matching libavx/libref embed_lookup_planes semantics). */
    if (g.voff == 0 && a->world_size <= 1) {
        for (int64_t m = 0; m < M; ++m) {
            const int64_t id = read_token_id(tk, m);
            if (id >= g.nv) return RAD_E_INVAL;
        }
    }

    auto work_range = [&](int64_t m0, int64_t m1, int* err_out) {
        int local_rc = RAD_OK;
        for (int64_t m = m0; m < m1; ++m) {
#if defined(__GNUC__) || defined(__clang__)
            if (m + 4 < m1) {
                const int64_t pf_id = read_token_id(tk, m + 4) - g.voff;
                if (pf_id >= 0 && pf_id < g.nv) {
                    __builtin_prefetch(&offsets[pf_id], 0, 1);
                    const uint64_t pf_off = offsets[pf_id] & KTQ_HPACK_ROW_OFF_MASK;
                    if (pf_off < (uint64_t)stream_bytes) {
                        __builtin_prefetch(stream + pf_off, 0, 1);
                    }
                    if (need_scale && !global_sc) {
                        __builtin_prefetch(sc_base + pf_id * sc_ng * sc_elem_bytes, 0, 1);
                    }
                }
            }
#endif
            const int64_t id = read_token_id(tk, m) - g.voff;
            uint8_t* dst_row = (uint8_t*)x->data + m * x_row_stride * x_elem_bytes;
            if (id < 0 || id >= g.nv) {
                std::memset(dst_row, 0, (size_t)(g.ne * x_elem_bytes));
                continue;
            }
            const uint64_t raw0 = offsets[id];
            const uint64_t o0 = raw0 & KTQ_HPACK_ROW_OFF_MASK;
            const uint64_t o1 = (id + 1 < g.nv)
                                    ? (offsets[id + 1] & KTQ_HPACK_ROW_OFF_MASK)
                                    : dec->stream_used_bytes;
            const int is_raw = (raw0 & KTQ_HPACK_ROW_RAW_FLAG) != 0;
            if (o1 < o0 || o1 > dec->stream_used_bytes || o1 > (uint64_t)stream_bytes) {
                local_rc = RAD_E_FORMAT;
                break;
            }
            const void* row_sc = nullptr;
            if (need_scale) {
                row_sc = global_sc ? sc_base : (sc_base + id * sc_ng * sc_elem_bytes);
            }
            const int rrc = (x->dtype == RAD_BF16)
                                ? ktq_hpack_decode_row_to_bf16(dec.get(), stream + o0,
                                                               (size_t)(o1 - o0), is_raw, row_sc,
                                                               sc_dt, g.mult, (uint16_t*)dst_row)
                                : ktq_hpack_decode_row_to_f32(dec.get(), stream + o0,
                                                              (size_t)(o1 - o0), is_raw, row_sc,
                                                              sc_dt, g.mult, (float*)dst_row);
            if (rrc != RAD_OK) {
                local_rc = rrc;
                break;
            }
        }
        *err_out = local_rc;
    };

    /* Single-threaded on decode / small batches (zero sync latency); threaded on prefill batches. */
    const unsigned hw = std::thread::hardware_concurrency();
    const int ws = a->world_size > 1 ? a->world_size : 1;
    const unsigned max_thr = std::max(1u, std::min(8u, (hw ? hw : 4u) / (unsigned)ws));
    if (M >= 192 && M * g.ne >= 30720 && max_thr > 1) {
        const unsigned nt = std::min<unsigned>(max_thr, (unsigned)(M / 64));
        std::vector<std::thread> pool;
        std::vector<int> errs(nt, RAD_OK);
        pool.reserve(nt - 1);
        const int64_t chunk = (M + (int64_t)nt - 1) / (int64_t)nt;
        for (unsigned t = 1; t < nt; ++t) {
            const int64_t lo = (int64_t)t * chunk;
            const int64_t hi = std::min(M, lo + chunk);
            pool.emplace_back([&, lo, hi, t]() { work_range(lo, hi, &errs[t]); });
        }
        work_range(0, std::min(M, chunk), &errs[0]);
        for (auto& th : pool) th.join();
        for (int e : errs) if (e != RAD_OK) return e;
        return RAD_OK;
    }

    int rc = RAD_OK;
    work_range(0, M, &rc);
    return rc;
}

}  /* extern "C" */
