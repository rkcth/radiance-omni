/* SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright 2026 keptn42 */
/* ktq_host_table.h -- shared host-table declaration and issue helper (Issue #326).
 *
 * Supports two unsharded model-level host-table encodings alongside stock BF16 / E4M3 tables:
 *   1. Planes (`embed_lookup_planes`): affine int8/u8/i4/u4 codes + per-row (`block=1x*` where
 *      `block[1] == 0`) or per-group `bf16`/`f32` scale + optional unsigned LUT plane.
 *   2. Packed (`embed_lookup_packed`): self-contained `ktq_hpack` canonical Huffman packed table
 *      (576-byte header, uint64 row offsets, contiguous bitstream, optional scale plane).
 *
 * Every plane is declared as a model-level weight (`grp_model()`, `RAD_SHARD_NONE`) read only by
 * `embed_lookup_planes` or `embed_lookup_packed` into a `RAD_DOMAIN_HOST` output buffer, so the
 * Radiance planner pins the table in host memory (`Tier::Mapped` / `Site::Host`) with zero VRAM.
 */
#ifndef KTQ_HOST_TABLE_H
#define KTQ_HOST_TABLE_H

#include <arch/rad_arch.h>
#include "ktq_hpack.h"

#include <vector>

namespace rad {
namespace ktq {

struct KtqHostTable {
    enum class Kind {
        None   = 0,
        Planes = 1,
        Packed = 2,
    };

    Kind       kind         = Kind::None;
    int64_t    rows         = 0;
    int64_t    width        = 0;
    int64_t    group        = 0;
    int64_t    stream_cap   = 0;
    uint32_t   codes_dtype  = 0;
    uint32_t   scale_dtype  = 0;
    uint32_t   lut_dtype    = 0;
    int64_t    lut_ext0     = 0;
    int64_t    lut_ext1     = 0;
    bool       has_scale    = false;
    bool       global_scale = false;
    bool       has_lut      = false;

    /* Planes: w0=codes, w1=scale, w2=table(opt)
     * Packed: w0=header, w1=offsets, w2=stream, w3=scale(opt) */
    rad_weight w0 = 0;
    rad_weight w1 = 0;
    rad_weight w2 = 0;
    rad_weight w3 = 0;

    bool active() const { return kind != Kind::None; }
    bool is_planes() const { return kind == Kind::Planes; }
    bool is_packed() const { return kind == Kind::Packed; }

    const char* form() const {
        if (kind == Kind::Planes) return "planes (embed_lookup_planes)";
        if (kind == Kind::Packed) return "ktq_hpack (embed_lookup_packed)";
        return "none";
    }

    static bool probe(const RadEncoding& te, int64_t n_rows, int64_t n_cols,
                      KtqHostTable* out = nullptr) {
        if (n_rows <= 0 || n_cols <= 0) return false;
        KtqHostTable t{};
        t.rows = n_rows;
        t.width = n_cols;

        if (ktq_hpack_encoding_is(&te)) {
            int64_t enc_cols = 0, scap = 0, sc_bc = 0;
            int has_sc = 0, gsc = 0;
            uint32_t sdt = 0;
            if (ktq_hpack_encoding_read(&te, &enc_cols, &scap, &has_sc, &sdt, &sc_bc, &gsc) != RAD_OK)
                return false;
            if (enc_cols != n_cols || scap <= 0) return false;
            if (has_sc) {
                if (sdt != RAD_BF16 && sdt != RAD_F32) return false;
                if (!gsc) {
                    const int64_t grp = (sc_bc == 0) ? n_cols : sc_bc;
                    if (grp <= 0 || (n_cols % grp) != 0) return false;
                    t.group = grp;
                }
            }
            t.kind = Kind::Packed;
            t.stream_cap = scap;
            t.has_scale = has_sc != 0;
            t.global_scale = gsc != 0;
            t.scale_dtype = sdt;
            if (out) *out = t;
            return true;
        }

        if (rad_enc_is(&te, "affine") && !te.transform[0]) {
            const RadEncPlane* cp = rad_enc_plane(&te, "codes");
            const RadEncPlane* sp = rad_enc_plane(&te, "scale");
            const RadEncPlane* tp = rad_enc_plane(&te, "table");
            if (!cp || !sp) return false;
            if (te.n_planes != 2 + (tp ? 1 : 0)) return false;
            if (cp->dtype != RAD_I8 && cp->dtype != RAD_U8 &&
                cp->dtype != RAD_I4 && cp->dtype != RAD_U4)
                return false;
            if (cp->block[0] != 1 || cp->block[1] != 1) return false;
            if (sp->dtype != RAD_BF16 && sp->dtype != RAD_F32) return false;
            if (sp->block[0] != 1 || sp->block[1] < 0) return false;
            const int64_t grp = (sp->block[1] == 0) ? n_cols : sp->block[1];
            if (grp <= 0 || (n_cols % grp) != 0) return false;
            if (tp) {
                if (cp->dtype == RAD_I8 || cp->dtype == RAD_I4) return false;
                const int64_t need = (int64_t)1 << rad_dtype_bits(cp->dtype);
                if (tp->extent[0] <= 0 || tp->extent[1] <= 0 ||
                    tp->extent[0] * tp->extent[1] < need)
                    return false;
                t.has_lut = true;
                t.lut_dtype = tp->dtype;
                t.lut_ext0 = tp->extent[0];
                t.lut_ext1 = tp->extent[1];
            }
            t.kind = Kind::Planes;
            t.group = grp;
            t.codes_dtype = cp->dtype;
            t.has_scale = true;
            t.scale_dtype = sp->dtype;
            if (out) *out = t;
            return true;
        }
        return false;
    }

    int declare_weights(RadBuilder* b, rad::arch::Names& nm, const char* src, const char* stem,
                        int64_t n_rows, int64_t n_cols, const RadEncoding& te,
                        bool primary_name_is_src = false) {
        if (!probe(te, n_rows, n_cols, this)) return RAD_E_DTYPE;
        using namespace rad::arch;
        if (kind == Kind::Planes) {
            w0 = primary_name_is_src
                     ? decl_view(b, src, nullptr, "codes", codes_dtype, { rows, width },
                                 RAD_ACCESS_VOCAB, RAD_SHARD_NONE, grp_model())
                     : decl_view(b, nm.f("%s.codes", stem), src, "codes", codes_dtype,
                                 { rows, width }, RAD_ACCESS_VOCAB, RAD_SHARD_NONE, grp_model());
            w1 = decl_view(b, nm.f("%s.scale", stem), src, "scale", scale_dtype,
                           { rows, width / group }, RAD_ACCESS_VOCAB, RAD_SHARD_NONE, grp_model());
            w2 = has_lut ? decl_view(b, nm.f("%s.table", stem), src, "table", lut_dtype,
                                     { lut_ext0, lut_ext1 }, RAD_ACCESS_PER_TOKEN,
                                     RAD_SHARD_NONE, grp_model())
                         : 0;
            w3 = 0;
            return (w0 && w1 && (!has_lut || w2)) ? RAD_OK : RAD_E_INVAL;
        }
        w0 = decl_view(b, nm.f("%s.header", stem), src, "header", RAD_U8,
                       { 1, KTQ_HPACK_HEADER_BYTES }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                       grp_model());
        w1 = decl_view(b, nm.f("%s.offsets", stem), src, "codes", RAD_I64, { rows, 1 },
                       RAD_ACCESS_VOCAB, RAD_SHARD_NONE, grp_model());
        w2 = decl_view(b, nm.f("%s.stream", stem), src, "stream", RAD_U8, { 1, stream_cap },
                       RAD_ACCESS_VOCAB, RAD_SHARD_NONE, grp_model());
        if (has_scale) {
            if (global_scale) {
                w3 = decl_view(b, nm.f("%s.scale", stem), src, "scale", scale_dtype, { 1, 1 },
                               RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_model());
            } else {
                w3 = decl_view(b, nm.f("%s.scale", stem), src, "scale", scale_dtype,
                               { rows, width / group }, RAD_ACCESS_VOCAB, RAD_SHARD_NONE,
                               grp_model());
            }
        } else {
            w3 = 0;
        }
        return (w0 && w1 && w2 && (!has_scale || w3)) ? RAD_OK : RAD_E_INVAL;
    }

    rad_op declare_op(RadBuilder* b, int64_t max_rows, const char* dtype, double mult,
                      rad_buf in_ids, rad_buf out_host) const {
        if (!active() || max_rows <= 0 || !out_host) return 0;
        using namespace rad::arch;
        std::vector<RadParam> ps;
        ps.push_back(RAD_RANGE("M", 1, max_rows));
        ps.push_back(RAD_INT("n_embd", width));
        ps.push_back(RAD_INT("n_vocab", rows));
        if (kind == Kind::Planes) {
            ps.push_back(RAD_INT("group", group));
            ps.push_back(RAD_STR("dtype", dtype));
            if (mult != 1.0) ps.push_back(RAD_F64("mult", mult));
            const rad_weight wt[3] = { w0, w1, w2 };
            const rad_op raw = rad_decl_op(b, "embed_lookup_planes", ps.data(), (int)ps.size(), wt,
                                           w2 ? 3 : 2);
            return in_ids ? rw(b, raw, { in_ids }, { out_host }) : rw(b, raw, {}, { out_host });
        }
        if (has_scale && !global_scale && group > 0) ps.push_back(RAD_INT("group", group));
        if (mult != 1.0) ps.push_back(RAD_F64("mult", mult));
        ps.push_back(RAD_STR("dtype", dtype));
        const rad_weight wt[4] = { w0, w1, w2, w3 };
        const rad_op raw = rad_decl_op(b, "embed_lookup_packed", ps.data(), (int)ps.size(), wt,
                                       w3 ? 4 : 3);
        return in_ids ? rw(b, raw, { in_ids }, { out_host }) : rw(b, raw, {}, { out_host });
    }

    void issue(RadCtx* c, rad_op op, int64_t n_rows, const RadOperand& ids_opd,
               const RadOperand& out_opd) const {
        if (kind == Kind::Planes) {
            RAD_ISSUE_N(c, op, n_rows, ids_opd, RAD_W(w0), RAD_W(w1),
                        w2 ? RAD_W(w2) : RAD_NONE, out_opd);
        } else if (kind == Kind::Packed) {
            RAD_ISSUE_N(c, op, n_rows, ids_opd, RAD_W(w0), RAD_W(w1), RAD_W(w2),
                        w3 ? RAD_W(w3) : RAD_NONE, out_opd);
        }
    }
};

}  /* namespace ktq */
}  /* namespace rad */

#endif /* KTQ_HOST_TABLE_H */
