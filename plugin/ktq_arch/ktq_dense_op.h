// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 Hero422
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// SPDX-FileCopyrightText: Copyright 2026 rkcth / Radiance Omni
// Derived from StillDeadcode/radiance arch/common (v2.9.0), modified for KTQ.
// Modified by Radiance Omni: added Wave 2 decl_gated_fold_i8 compatibility stub.
#ifndef KTQ_DENSE_OP_H
#define KTQ_DENSE_OP_H

#include "ktqi_encoding.h"
#include "ktq_act.h"
#include "ktqi_abi.h"   /* AQ: ktqi_actq's operands, KTQI_AQ_* */
#include "ktqi_rerank.h"
#include "ktq_kernel_opts.h"   /* the model's kernel options (int8_verify) */
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <climits>
#include <algorithm>
#include <initializer_list>
#include <rad_abi.h>
#include <rad_builder.h>
#include <arch/rad_linear.h>   /* the stock rotated-int8 (i8a8h) weight forms and views */
#include <mutex>
#include <string>
#include <unordered_set>
#include <vector>

namespace rad::ktq {

/* Optional rotated-i8 gated fold (matches upstream v2.11.0 decl_gated_fold_i8): probes
 * gemm_nt_q_gated with RAD_OP_OPT (M=1..min(rows,64), dtype="i8a8h", act="silu") and cleanly
 * returns 0 when no plain-i8 gemm_nt_q_gated kernel resolves, so callers take the unfused path. */
inline rad_op decl_gated_fold_i8(RadBuilder* b, int64_t rows, int64_t N, int64_t K, rad_weight w,
                                 rad_weight ws, std::initializer_list<rad_buf> reads,
                                 std::initializer_list<rad_buf> writes, int64_t* gated_rows,
                                 double limit = 0.0) {
    if (!b || !gated_rows || rows <= 0 || N % 256 || K % 128) return 0;
    if (!rad_op_declared(b, "gemm_nt_q_gated")) return 0;
    const int64_t hi = rows < 64 ? rows : 64;
    const rad_op raw = limit > 0.0
        ? RAD_OP_OPT(b, "gemm_nt_q_gated",
                     RAD_PARAMS(RAD_RANGE("M", 1, hi), RAD_INT("N", N), RAD_INT("K", K),
                                RAD_INT("group", rad::arch::RAD_SCALE_GROUP),
                                RAD_STR("dtype", "i8a8h"),
                                RAD_STR("act", "silu"),
                                RAD_F64("limit", limit)),
                     RAD_WEIGHTS(w, ws))
        : RAD_OP_OPT(b, "gemm_nt_q_gated",
                     RAD_PARAMS(RAD_RANGE("M", 1, hi), RAD_INT("N", N), RAD_INT("K", K),
                                RAD_INT("group", rad::arch::RAD_SCALE_GROUP),
                                RAD_STR("dtype", "i8a8h"),
                                RAD_STR("act", "silu")),
                     RAD_WEIGHTS(w, ws));
    if (!raw || !rad_op_resolved(b, raw)) return 0;
    const rad_op op = rad::arch::rw(b, raw, reads, writes);
    if (op) *gated_rows = hi;
    return op;
}

/* The dense op for KTQ weights (include/ktqi_encoding.h: any rate in 1/8 steps, mad), served by the
 * ktqi kernel library (include/ktqi_abi.h). */
constexpr const char* kKtqiDenseOp = KTQI_OP_NT;
#ifndef KTQI_OP_PREP
#define KTQI_OP_PREP "ktqi_nt_prep"
#endif
constexpr const char* kKtqiNtPrepOp = KTQI_OP_PREP;

/* Context tag printed in stderr diagnostics; set per declare via KtqActScope. */
inline const char*& ktq_log_tag() { static thread_local const char* tag = "ktq"; return tag; }

/* Holds declared weight handles for a KTQ linear projection. */
struct KtqDenseWeight {
    rad_weight w_codes = 0;   /* ktqi: the record plane */
    rad_weight w_suh = 0;
    rad_weight w_svh = 0;
    rad_weight w_suh1 = 0;    /* optional, present when stacked */

    /* BF16 fallback if unquantized */
    rad_weight w_bf16 = 0;

    bool is_ktq = false;      /* a ktqi (or legacy exl3i) trellis weight with suh / svh, served by the dense op */
    bool is_ktqi = false;     /* the op is ktqi_dense (== is_ktq: ktqi is the only trellis scheme served) */
    int  r16 = 0;             /* ktqi: the rows are stored in R16 order (the head) */
    bool replicated = false;  /* ktqi, R16 at world > 1: an R16 head's rows are permuted in stored form, so a rank's
                               * vocab slice is not a slice of the record; the weight serves whole on every rank
                               * (the engine's whole-vocab logits layout, read from rank 0) */
    char rate[16] = "";       /* ktqi: the rate's canonical text */
    int bits = 4;
    int codebook = KTQI_CB_MAD;
    const char* cb_name = "mad";
    char act[KTQ_ACT_STR] = "f16";   /* the activation mode (ktq_act.h), from the container's metadata */
    int64_t codes_bytes = 0;         /* exact byte size of pf_weight() on this rank (for prefetch clamping) */

    /* A stock rotated-int8 weight (ktq_i8_encoding: radiance's i8a8h form, int8 codes with a bf16 scale a (row, 128 of K)
     * under fwht128, or IQ8R's u8 scale a (row, 256) under a bf16 one a row), read by stock gemm_nt_q (i8a8h) over the
     * rotated int8 activation pair its shared-input group's KtqI8In writes once from the group's bf16 input. */
    bool is_i8 = false;
    rad_weight w_i8 = 0, w_i8_scale = 0;   /* the codes view and the scale view (rad_linear.h decl_w8h_views) */
    int64_t i8_group = 0;                  /* the scale group along K, which the activation pair shares */
    rad_buf i8_q8 = 0, i8_s8 = 0;          /* the activation pair, set by the group's KtqI8In::declare */
    const char* name = nullptr;            /* the logical weight's name, for refusals */

    /* The primary weight handle read from memory during decode, for prefetch_beside. */
    rad_weight pf_weight() const { return is_ktq ? w_codes : is_i8 ? w_i8 : w_bf16; }

    /* Clamped prefetch byte count for pf_weight(): KTQI_DT_TILES has rad_dtype_bits() == 0 so
     * libr4d's prefetch cannot self-clamp past the end of the weight buffer. */
    int64_t pf_bytes(int64_t max_bytes) const {
        return codes_bytes > 0 && codes_bytes < max_bytes ? codes_bytes : max_bytes;
    }
};

/* The container metadata the weights' activation modes are read from (ktq_act.h keys), set for the length of one
 * declare by KtqActScope: the block helpers declare weights without the model metadata in hand. */
inline const RadModelMeta*& ktq_act_meta() { static thread_local const RadModelMeta* m = nullptr; return m; }
struct KtqActScope {
    const RadModelMeta* prev_meta = nullptr;
    const char* prev_tag = nullptr;
    explicit KtqActScope(const RadModelMeta* m, const char* tag = "ktq")
        : prev_meta(ktq_act_meta()), prev_tag(ktq_log_tag()) {
        ktq_act_meta() = m;
        ktq_log_tag() = tag ? tag : "ktq";
    }
    ~KtqActScope() {
        ktq_act_meta() = prev_meta;
        ktq_log_tag() = prev_tag;
    }
    KtqActScope(const KtqActScope&) = delete;
    KtqActScope& operator=(const KtqActScope&) = delete;
};

/* The mode of weight `name`: its key's value ("ktq.act.<name>", or legacy "exl3.act.<name>" until r0.9.0, issue #71),
 * "f16" when absent. RAD_E_FORMAT for a value ktq_act.h does not parse (never read as f16: the weight was chosen for
 * some mode). */
inline int ktq_act_of(const char* name, char* out) {
    char key[320];
    KtqAct a{};
    std::snprintf(out, KTQ_ACT_STR, "f16");
    const RadModelMeta* m = ktq_act_meta();
    if (!m || ktq_act_key(name, key, sizeof key) != 0) return RAD_OK;
    const char* v = rad_meta_gets(m, key, nullptr);
    bool from_legacy = false;
    if (!v) {
        char legacy_key[320];
        if (ktq_act_legacy_key(name, legacy_key, sizeof legacy_key) == 0) {
            v = rad_meta_gets(m, legacy_key, nullptr);
            if (v) {
                std::snprintf(key, sizeof key, "%s", legacy_key);
                from_legacy = true;
            }
        }
    }
    if (!v) {
        v = rad_meta_gets(m, "ktq.act.*", nullptr);
        if (v) std::snprintf(key, sizeof key, "ktq.act.*");
    }
    if (!v) {
        v = rad_meta_gets(m, "exl3.act.*", nullptr);
        if (v) {
            std::snprintf(key, sizeof key, "exl3.act.*");
            from_legacy = true;
        }
    }
    if (from_legacy) {
        static int warned_legacy_act = 0;
        if (__atomic_exchange_n(&warned_legacy_act, 1, __ATOMIC_RELAXED) == 0) {
            std::fprintf(stderr,
                         "radiance: %s: note: reading legacy 'exl3.act.*' activation metadata "
                         "(compatibility alias; will be removed in r0.9.0)\n",
                         ktq_log_tag());
        }
    }
    if (!v) return RAD_OK;
    if (ktq_act_parse(v, &a) != 0) {
        std::fprintf(stderr, "radiance: %s: '%s' = '%s': not an activation mode (f16, a8t, a8g<N>)\n",
                     ktq_log_tag(), key, v);
        return RAD_E_FORMAT;
    }
    ktq_act_str(&a, out);
    return RAD_OK;
}

/* Declared names outlive the declare that made them (rad_arch.h Names); the helpers here have no Names in hand. The engine's
 * arena probe declares at several step sizes on parallel threads, so the pool is locked, and node-based: a stored string never
 * moves, and a name asked again (every re-declare) is the same string. */
inline const char* ktq_name(const std::string& s) {
    static std::mutex mu;
    static std::unordered_set<std::string> pool;
    std::lock_guard<std::mutex> lock(mu);
    return pool.insert(s).first->c_str();
}

/* A container entry stored as one of radiance's own rotated-int8 forms, served per tensor beside the ktqi weights:
 * plain int8 codes under fwht128 with a bf16 scale a (row, 128 of K) (libquant `codes=i8 group=128 scale=bf16
 * transform=fwht128`), or IQ8R (the same at a u8 scale a (row, 256) under a bf16 one a row). The narrower i8a8h forms
 * (signed, zero point, table, grid, trellis codes) are not taken. */
inline bool ktq_i8_encoding(const RadEncoding& e) {
    return rad::arch::linear_w8h_form(e) == rad::arch::W8hForm::I8;
}

/* A shared-input group (attention q / k / v, GDN qkv / z; gate_up is one weight) runs one activation mode: the
 * mix writes one mode for the group, and a container whose metadata gives its members different
 * modes is refused here, by name, instead of serving a mode mix no search priced. */
inline int ktq_act_same(const char* group, int layer, std::initializer_list<const KtqDenseWeight*> ws) {
    /* a group with an int8 member reads stock's int8 pair, whatever the metadata's mode: KtqI8In checks it whole */
    for (const KtqDenseWeight* w : ws) if (w->is_i8) return RAD_OK;
    const KtqDenseWeight* first = nullptr;
    for (const KtqDenseWeight* w : ws) {
        if (!first) { first = w; continue; }
        if (std::strcmp(first->act, w->act) != 0) {
            std::fprintf(stderr, "radiance: %s: blk.%d %s: one activation mode a shared-input group, got '%s' and '%s'\n",
                         ktq_log_tag(), layer, group, first->act, w->act);
            return RAD_E_FORMAT;
        }
    }
    return RAD_OK;
}

/* Helper to declare weight planes for ktqi (record / suh / svh; accepts legacy exl3i containers until r0.9.0) or
 * fallback to BF16. `world` is the serve's tensor parallelism: a sharded ktqi weight's planes are this rank's slice
 * of the container's (record rows /16, svh rows, suh K along the weight's shard; the core cuts a single-plane
 * declaration in the plane's own elements at load), so `rows` / `cols` are the rank's extents and the container's are
 * `rows * world` / `cols * world` down the sharded dimension. When `span_total > 0`, the rank reads [span_lo, span_hi)
 * of `span_total` rows (RAD_SHARD_ROW, leaving `w_suh` unspanned) or columns (RAD_SHARD_COL, slicing `w_codes` and
 * `w_suh`/`w_suh1` and leaving `w_svh` unspanned). An R16 weight (the head's row order) cannot be cut that way: at
 * world > 1 it serves whole on every rank (out->replicated) with the container's extents. */
inline int decl_ktq_weight_span(RadBuilder* b, const char* name, int64_t rows, int64_t cols,
                                int shard, RadWeightGroup grp, int n_parts, const int64_t* parts,
                                KtqDenseWeight* out, int world = 1,
                                int64_t span_lo = 0, int64_t span_hi = 0, int64_t span_total = 0) {
    if (!b || !name || !out || rows <= 0 || cols <= 0 || world < 1 || span_total < 0 ||
        n_parts < 0 || n_parts > RAD_MAX_ROW_PARTS || (n_parts > 0 && !parts))
        return RAD_E_INVAL;
    if (n_parts > 0 && span_total > INT64_MAX / n_parts)
        return RAD_E_INVAL;
    const bool spanned = span_total > 0;
    if (!spanned && shard == RAD_SHARD_ROW && rows > INT64_MAX / world)
        return RAD_E_INVAL;
    if (!spanned && shard == RAD_SHARD_COL && cols > INT64_MAX / world)
        return RAD_E_INVAL;
    if (spanned) {
        if (world == 1) return RAD_E_INVAL;
        if (shard != RAD_SHARD_ROW && shard != RAD_SHARD_COL) return RAD_E_INVAL;
        if (shard == RAD_SHARD_COL && n_parts > 0) return RAD_E_INVAL;
        if (span_lo < 0 || span_lo >= span_hi || span_hi > span_total) return RAD_E_INVAL;
        const int64_t span_w = span_hi - span_lo;
        if (shard == RAD_SHARD_ROW && n_parts > 0) {
            int64_t sum = 0;
            for (int i = 0; i < n_parts; ++i) {
                if (parts[i] != span_w || sum > INT64_MAX - parts[i]) return RAD_E_INVAL;
                sum += parts[i];
            }
            if (sum != rows) return RAD_E_INVAL;
        } else if (span_w != (shard == RAD_SHARD_ROW ? rows : cols)) {
            return RAD_E_INVAL;
        }
    }
    *out = KtqDenseWeight{};

    RadEncoding enc{};
    int64_t logical_shape[RAD_MAX_RANK] = {0};
    uint32_t rank = 0;
    int stacked = 0;

    auto apply_row_span = [&](rad_weight hw, int64_t div) -> int {
        if (n_parts >= 2) {
            int64_t lo[RAD_MAX_ROW_PARTS], hi[RAD_MAX_ROW_PARTS], tot[RAD_MAX_ROW_PARTS];
            for (int i = 0; i < n_parts; ++i) {
                lo[i]  = span_lo / div;
                hi[i]  = span_hi / div;
                tot[i] = span_total / div;
            }
            return rad_weight_shard_span_parts(b, hw, lo, hi, tot, n_parts) == RAD_OK
                       ? RAD_OK : RAD_E_SHAPE;
        }
        return rad_weight_shard_span(b, hw, span_lo / div, span_hi / div) == RAD_OK
                   ? RAD_OK : RAD_E_SHAPE;
    };

    /* The encoding is the container entry's: at convert time the recipe decides it, at load time
     * it is the entry itself. Querying the checkpoint's source name would answer bf16 (the
     * checkpoint's own) and fall every weight back to a gemm_nt. */
    int status = rad_weight_encoding(b, name, &enc, logical_shape, &rank);
    if (status == RAD_OK && ktq_i8_encoding(enc)) {
        /* A stock rotated-int8 entry: the views LinearQ declares for it (codes, and the scale plane named
         * `<base>.scale`), split as the ktqi record would be along the same shard, rows in 16s and K in whole scale
         * groups. The op and its activation pair come from decl_ktq_proj and the group's KtqI8In. */
        const int64_t wg = rad::arch::linear_w8h_group(enc);
        const int64_t erw = (spanned && shard == RAD_SHARD_ROW)
                                ? (n_parts > 0 ? span_total * n_parts : span_total)
                                : ((shard == RAD_SHARD_ROW) ? rows * world : rows);
        const int64_t ecw = (spanned && shard == RAD_SHARD_COL)
                                ? span_total : ((shard == RAD_SHARD_COL) ? cols * world : cols);
        if (rank != 2 || logical_shape[0] != erw || logical_shape[1] != ecw) {
            std::fprintf(stderr, "radiance: %s: '%s' is an int8 weight [%lld, %lld] declared as [%lld, %lld] at %d rank(s)\n",
                         ktq_log_tag(), name, (long long)logical_shape[0], (long long)logical_shape[1],
                         (long long)rows, (long long)cols, world);
            return RAD_E_SHAPE;
        }
        if (rows % 16 || cols % wg ||
            (spanned && shard == RAD_SHARD_COL && (span_lo % wg || span_hi % wg))) {
            std::fprintf(stderr, "radiance: %s: '%s' is an int8 weight of [%lld, %lld] on this rank: it takes rows in 16s "
                                 "and K in whole %lld-column scale groups\n", ktq_log_tag(), name, (long long)rows,
                         (long long)cols, (long long)wg);
            return RAD_E_SHAPE;
        }
        rad::arch::RowParts rp;
        for (int i = 0; i < n_parts; ++i) rp.w[i] = rp.s[i] = parts[i];
        rp.n = n_parts;
        std::string base(name);
        if (base.size() > 7 && base.compare(base.size() - 7, 7, ".weight") == 0) base.resize(base.size() - 7);
        const char* sn = ktq_name(base + ".scale");
        bool two = false;
        RAD_ARCH_TRY(rad::arch::decl_w8h_views(b, name, sn, enc, rows, cols, wg, false, RAD_ACCESS_PER_TOKEN, shard, grp,
                                               rp, &out->w_i8, &out->w_i8_scale, &two));
        if (spanned && world > 1) {
            const bool col = shard == RAD_SHARD_COL;
            if (!col) {
                RAD_ARCH_TRY(apply_row_span(out->w_i8, 1));
                RAD_ARCH_TRY(apply_row_span(out->w_i8_scale, 1));
            } else {
                if (rad_weight_shard_span(b, out->w_i8, span_lo, span_hi) != RAD_OK) return RAD_E_SHAPE;
                /* a one-level scale plane is [N, K / group]: a column span is cut in groups (LinearQ::declare) */
                const bool by_group = col && !two;
                if (rad_weight_shard_span(b, out->w_i8_scale, by_group ? span_lo / wg : span_lo,
                                          by_group ? span_hi / wg : span_hi) != RAD_OK)
                    return RAD_E_SHAPE;
            }
        }
        out->is_i8 = true;
        out->i8_group = wg;
        out->name = ktq_name(name);
        out->bits = 8;
        std::snprintf(out->rate, sizeof out->rate, "i8");
        if (ktq_act_of(name, out->act) != RAD_OK) return RAD_E_FORMAT;
        out->codes_bytes = rows * cols;
    } else if (status == RAD_OK && ktqi_encoding_is(&enc)) {
        int m = 0, cb = 0, r16 = 0;
        int64_t er = 0, ec = 0;
        if (ktqi_encoding_read_r16(&enc, &m, &cb, &stacked, &er, &ec, &r16) != RAD_OK) {
            std::fprintf(stderr, "radiance: %s: '%s' is a ktqi weight with an encoding ktqi does not serve "
                                 "(mad, any rate in 1/8 steps): refused at load\n", ktq_log_tag(), name);
            return RAD_E_FORMAT;
        }
        if (r16 && spanned) {
            std::fprintf(stderr, "radiance: %s: '%s' is an R16 weight and does not take a row span\n",
                         ktq_log_tag(), name);
            return RAD_E_UNSUPPORTED;
        }
        out->r16 = r16;
        const int64_t erw = (spanned && shard == RAD_SHARD_ROW)
                                ? (n_parts > 0 ? span_total * n_parts : span_total)
                                : ((shard == RAD_SHARD_ROW) ? rows * world : rows);
        const int64_t ecw = (spanned && shard == RAD_SHARD_COL)
                                ? span_total : ((shard == RAD_SHARD_COL) ? cols * world : cols);
        if (er != erw || ec != ecw) {
            std::fprintf(stderr, "radiance: %s: '%s' is a ktqi weight [%lld, %lld] declared as [%lld, %lld] "
                                 "at %d rank(s): the record splits by row (and the scales follow it) only along the "
                                 "shard, and an R16 weight serves whole\n", ktq_log_tag(), name, (long long)er,
                         (long long)ec, (long long)rows, (long long)cols, world);
            return RAD_E_SHAPE;
        }
        if (r16 && world > 1) {   /* the R16 head: its stored rows are not the vocab's, so a rank's slice is not one */
            rows = er;
            cols = ec;
            shard = RAD_SHARD_NONE;
            out->replicated = true;
        }
        out->is_ktq = true;
        out->is_ktqi = true;
        ktqi_rate_str(m, out->rate);
        out->bits = m;   /* ktqi: 16 K */
        out->codebook = cb;
        out->cb_name = ktqi_codebook_name(cb);
        if (ktq_act_of(name, out->act) != RAD_OK) return RAD_E_FORMAT;

        /* ktqi_dense takes K and N in whole 128-feature blocks (the rank's extents at tp > 1) */
        if ((rows % 128 != 0) || (cols % 128 != 0)) {
            std::fprintf(stderr, "radiance: %s: '%s' is a ktqi weight of [%lld, %lld] on this rank: "
                                 "ktqi_dense takes rows and columns in multiples of 128\n", ktq_log_tag(), name,
                         (long long)rows, (long long)cols);
            return RAD_E_SHAPE;
        }
        if (spanned && shard == RAD_SHARD_ROW &&
            ((span_lo % 128 != 0) || (span_hi % 128 != 0) || (span_total % 128 != 0))) {
            std::fprintf(stderr, "radiance: %s: '%s' span [%lld, %lld) / %lld must align to 128-row blocks\n",
                         ktq_log_tag(), name, (long long)span_lo, (long long)span_hi, (long long)span_total);
            return RAD_E_SHAPE;
        }
        if (spanned && shard == RAD_SHARD_COL &&
            ((span_lo % 128 != 0) || ((span_hi - span_lo) % 128 != 0))) {
            std::fprintf(stderr, "radiance: %s: '%s' column span [%lld, %lld) must align to 128-col blocks\n",
                         ktq_log_tag(), name, (long long)span_lo, (long long)span_hi);
            return RAD_E_SHAPE;
        }

        auto fmt_plane = [&](char* dst, size_t cap, const char* suf) -> bool {
            const int n = std::snprintf(dst, cap, "%s.%s", name, suf);
            return n > 0 && (size_t)n < cap;
        };

        /* The record table: one row a 16 weight rows, (cols / 16) m / 2 words. `source` names the logical
         * weight these planes are a view OF -- the builder answers the weight's encoding from it (looking up
         * the 'name.record' view itself would find nothing and hand the hook a plain single-plane encoding it
         * cannot read); the encoding is the container entry's. */
        RadWeightDecl dc{};
        dc.source = name;
        dc.planes = "record";
        dc.dtype = RAD_U32;
        dc.rank = 2;
        dc.shape[0] = rows / 16;
        dc.shape[1] = ktqi_row_words(cols, m);
        dc.access = RAD_ACCESS_PER_TOKEN;
        dc.shard = shard;
        dc.group = grp;
        if (n_parts > 0 && parts) {
            dc.n_row_parts = n_parts;
            for (int i = 0; i < n_parts; ++i) {
                if (parts[i] % 128) return RAD_E_SHAPE;
                dc.row_parts[i] = parts[i] / 16;
            }
        }
        char wname[256];
        if (!fmt_plane(wname, sizeof wname, "record")) return RAD_E_INVAL;
        out->w_codes = rad_decl_weight(b, wname, &dc);
        out->codes_bytes = (rows / 16) * ktqi_row_words(cols, m) * 4;

        /* 2. suh [1, K] */
        RadWeightDecl dsuh{};
        dsuh.source = name;
        dsuh.planes = "suh";
        dsuh.dtype = RAD_F16;
        dsuh.rank = 2;
        dsuh.shape[0] = 1;
        dsuh.shape[1] = cols;
        dsuh.access = RAD_ACCESS_PER_TOKEN;
        /* suh runs along K: a column-sharded weight's rank owns its K slice of it, a row-sharded one reads it whole */
        dsuh.shard = shard == RAD_SHARD_COL ? RAD_SHARD_COL : RAD_SHARD_NONE;
        dsuh.group = grp;
        if (!fmt_plane(wname, sizeof wname, "suh")) return RAD_E_INVAL;
        out->w_suh = rad_decl_weight(b, wname, &dsuh);

        /* 3. svh [N, 1] */
        RadWeightDecl dsvh{};
        dsvh.source = name;
        dsvh.planes = "svh";
        dsvh.dtype = RAD_F16;
        dsvh.rank = 2;
        dsvh.shape[0] = rows;
        dsvh.shape[1] = 1;
        dsvh.access = RAD_ACCESS_PER_TOKEN;
        /* svh runs along N: split with the rows, whole when the weight is split by columns */
        dsvh.shard = shard == RAD_SHARD_ROW ? RAD_SHARD_ROW : RAD_SHARD_NONE;
        dsvh.group = grp;
        if (n_parts > 0 && parts && dsvh.shard == RAD_SHARD_ROW) {   /* svh's rows follow the codes' parts */
            dsvh.n_row_parts = n_parts;
            for (int i = 0; i < n_parts; ++i) dsvh.row_parts[i] = parts[i];
        }
        if (!fmt_plane(wname, sizeof wname, "svh")) return RAD_E_INVAL;
        out->w_svh = rad_decl_weight(b, wname, &dsvh);

        /* 4. optional suh1 [1, K] if stacked */
        if (stacked) {
            RadWeightDecl dsuh1{};
            dsuh1.source = name;
            dsuh1.planes = "suh.1";
            dsuh1.dtype = RAD_F16;
            dsuh1.rank = 2;
            dsuh1.shape[0] = 1;
            dsuh1.shape[1] = cols;
            dsuh1.access = RAD_ACCESS_PER_TOKEN;
            dsuh1.shard = shard == RAD_SHARD_COL ? RAD_SHARD_COL : RAD_SHARD_NONE;
            dsuh1.group = grp;
            if (!fmt_plane(wname, sizeof wname, "suh1")) return RAD_E_INVAL;
            out->w_suh1 = rad_decl_weight(b, wname, &dsuh1);
        }

        if (!out->w_codes || !out->w_suh || !out->w_svh || (stacked && !out->w_suh1))
            return RAD_E_INVAL;

        if (spanned && world > 1) {
            if (shard == RAD_SHARD_ROW) {
                RAD_ARCH_TRY(apply_row_span(out->w_codes, 16));
                RAD_ARCH_TRY(apply_row_span(out->w_svh, 1));
            } else {
                if (rad_weight_shard_span(b, out->w_codes, ktqi_row_words(span_lo, m),
                                          ktqi_row_words(span_hi, m)) != RAD_OK)
                    return RAD_E_SHAPE;
                if (rad_weight_shard_span(b, out->w_suh, span_lo, span_hi) != RAD_OK) return RAD_E_SHAPE;
                if (out->w_suh1 &&
                    rad_weight_shard_span(b, out->w_suh1, span_lo, span_hi) != RAD_OK)
                    return RAD_E_SHAPE;
            }
        }
    } else {
        out->is_ktq = false;
        if (n_parts > 0 && parts) {
            out->w_bf16 = rad::arch::decl_w_n(b, name, RAD_BF16, {rows, cols},
                                              RAD_ACCESS_PER_TOKEN, shard, grp, 0, parts, n_parts);
        } else {
            out->w_bf16 = rad::arch::decl_w(b, name, RAD_BF16, {rows, cols},
                                            RAD_ACCESS_PER_TOKEN, shard, grp);
        }
        if (!out->w_bf16) return RAD_E_INVAL;
        out->codes_bytes = rows * cols * 2;
        if (spanned && world > 1) {
            if (shard == RAD_SHARD_ROW && n_parts >= 2) {
                RAD_ARCH_TRY(apply_row_span(out->w_bf16, 1));
            } else if (rad_weight_shard_span(b, out->w_bf16, span_lo, span_hi) != RAD_OK) {
                return RAD_E_SHAPE;
            }
        }
    }
    return RAD_OK;
}

inline int decl_ktq_weight(RadBuilder* b, const char* name, int64_t rows, int64_t cols,
                           int shard, RadWeightGroup grp, int n_parts, const int64_t* parts,
                           KtqDenseWeight* out, int world = 1) {
    return decl_ktq_weight_span(b, name, rows, cols, shard, grp, n_parts, parts, out, world, 0, 0, 0);
}

/* ---- AQ (ktqi_abi.h version 3): the producer writes its consumers' int8 planes.
 * At a prefill step of KTQI_AQ_MIN_ROWS rows or more (the A8 path's threshold, KTQI_A8_MIN_ROWS in ktqi) a producer
 * whose consumers are all ktqi A8 weights (a8g128, mad: ktq_aq_weight) runs as ktqi_actq with its stage folded in
 * (pre rmsnorm / silu_mul / mul: the same bf16 values, ktqi_abi.h), writing each consumer's plane to the shared row
 * buffer `aq`; the consumers read their planes there instead of quantising the bf16 output themselves. Below the
 * threshold (decode) the producer and the consumers are issued as before -- except at KTQI_AQ_XB_ISSUE_ROWS (1) row
 * when every consumer is mad (version 4): the site's xb op writes the GEMV's rows (form xb) to its own small buffer.
 * The test pins aq_off and aq_xb_off (KtqTestPins) leave AQ out, or the decode band's alone. */

struct KtqTestPins {
    bool aq_off = false;      /* no AQ site: each consumer quantises the bf16 output itself */
    bool aq_xb_off = false;   /* no decode-band AQ site (form xb): each mad GEMV quantises its rows */
    bool nt_prep_off = false; /* no multi-suh ktqi_nt_prep site */
    bool rerank_off = false;  /* no ktqi_rerank: the drafter keeps the coarse head's scores */
    int  fuse_off = 0;        /* KTQ_FUSE_* bits (ktq_fuse.h): those step fusions are not declared */
};
inline KtqTestPins& ktq_test_pins() {
    static KtqTestPins p;
    return p;
}

inline bool ktq_aq_weight(const KtqDenseWeight& w) {
    /* R16 weights (lm_head) do not accept aq past T > 8 (nt.c); never attach KtqAq to them. */
    return w.is_ktqi && !w.r16 && w.codebook == KTQI_CB_MAD && std::strcmp(w.act, "a8g128") == 0;
}
inline bool ktq_aq_enabled() { return !ktq_test_pins().aq_off; }
/* The decode band's AQ (form xb, mad consumers). */
inline bool ktq_aq_xb_enabled() { return !ktq_test_pins().aq_xb_off; }
/* ktqi's A8 threshold (ktqi_abi.h); with the model's int8_verify option (ktq_kernel_opts.h) ktqi reads the int8 form
 * from KTQI_AQ_I8V_MIN_ROWS rows, so the sites issue from there -- the same option decl_ktq_proj gives every consumer */
inline int64_t ktq_aq_min_rows() {
    return ktq_kernel_opts().int8_verify ? KTQI_AQ_I8V_MIN_ROWS : KTQI_AQ_MIN_ROWS;
}

/* The row buffer every site shares (u8 [max_tok, width]), declared by the first site that turns on: a container AQ
 * serves nowhere (f16 weights) carries none. The decode band's (ktqi_abi.h version 4, form xb: the mad GEMV's
 * rows, at most KTQI_AQ_XB_MAX_ROWS) is its own small buffer, [rows_xb, width_xb], declared likewise. */
struct KtqAqBuf {
    const char* name = nullptr;
    int64_t     rows = 0, width = 0;
    rad_buf     buf = 0;
    const char* name_xb = nullptr;
    int64_t     rows_xb = 0, width_xb = 0;
    rad_buf     buf_xb = 0;
    rad_buf get(RadBuilder* b) {
        if (!buf && name && rows > 0 && width > 0) buf = rad::arch::decl_b(b, name, RAD_U8, { rows, width });
        return buf;
    }
    rad_buf get_xb(RadBuilder* b) {
        if (!buf_xb && name_xb && rows_xb > 0 && width_xb > 0) buf_xb = rad::arch::decl_b(b, name_xb, RAD_U8, { rows_xb, width_xb });
        return buf_xb;
    }
};

/* One producer site: ktqi_actq over x [T, K] (x2: mul's second factor; g: rmsnorm's gain; h: where the stage's bf16
 * value also goes, for a reader that is not a consumer) for consumers `ws` (a stacked weight takes two planes). */
struct KtqAq {
    rad_op  op = 0;   /* 0: AQ does not serve this site */
    rad_op  op_xb = 0;   /* the decode band's (form xb), when every consumer is mad: 0 off */
    rad_op  op_res = 0, op_xb_res = 0;   /* version 5 (declare_res): op / op_xb with the residual add x += res first */
    rad_op  op_sw = 0, op_xb_sw = 0;     /* version 10 (declare_sandwich): post_norm(res) + x + [scale] + rmsnorm + actq */
    rad_buf aq = 0, aq_xb = 0, x = 0, x2 = 0, h = 0, res = 0;
    rad_buf sw_x = 0, sw_res = 0;
    rad_weight g = 0, sw_g = 0, sw_post = 0, sw_scl = 0;
    rad_weight s[KTQI_AQ_MAX_PLANES] = {};
    int     planes = 0;
    int64_t min_rows = 0;
    int64_t max_tok = 0, K = 0, x_width = 0;   /* declare's, for declare_res / issue_rows */
    double  eps = 0, wadd = 0;
    bool    all_mad = false;

    /* The plane consumer i's weight starts at (its aq_plane). */
    static int plane_of(std::initializer_list<const KtqDenseWeight*> ws, const KtqDenseWeight* w) {
        int p = 0;
        for (const KtqDenseWeight* v : ws) {
            if (v == w) return p;
            p += v->w_suh1 ? 2 : 1;
        }
        return -1;
    }

    /* Declares the site when every consumer is an AQ weight and the planes fit; else leaves op 0 (the caller declares
     * its consumers without aq). */
    int declare(RadBuilder* b, int64_t max_tok, int64_t K, const char* pre, double eps, double wadd, uint32_t act_dtype,
                std::initializer_list<const KtqDenseWeight*> ws, KtqAqBuf* ab, rad_buf x_buf, rad_buf x2_buf,
                rad_weight gain, rad_buf h_buf, bool allow_xb = true, double limit = 0.0, bool reserve_xb = false) {
        *this = KtqAq{};
        if (!b || !pre || !x_buf || max_tok <= 0 || K <= 0) return RAD_E_INVAL;
        const bool norm = std::strcmp(pre, "rmsnorm") == 0;
        const bool clamped = std::strcmp(pre, "swiglu_clamped") == 0;
        if (norm && !gain) return RAD_E_INVAL;
        if (clamped && (!std::isfinite(limit) || !(limit > 0.0))) return RAD_E_INVAL;
        if (!ktq_aq_enabled() || !ab || act_dtype != RAD_BF16 || K % 128) return RAD_OK;
        if (!rad_op_declared(b, KTQI_OP_ACTQ)) return RAD_OK;   /* a ktqi from before version 3 */
        int n = 0;
        for (const KtqDenseWeight* w : ws) {
            if (!w || !ktq_aq_weight(*w)) return RAD_OK;
            if (n + (w->w_suh1 ? 2 : 1) > KTQI_AQ_MAX_PLANES) return RAD_OK;
            s[n++] = w->w_suh;
            if (w->w_suh1) s[n++] = w->w_suh1;
        }
        if (n == 0) return RAD_OK;
        if (ab->rows < max_tok || ab->width < ktqi_aq_row_bytes(K, n)) return RAD_E_INVAL;
        for (int i = n; i < KTQI_AQ_MAX_PLANES; ++i) s[i] = s[0];   /* weights fill their slots in order: s0 stands in */
        RadParam p[6] = { RAD_RANGE("M", 1, max_tok), RAD_INT("K", K), RAD_INT("planes", n), RAD_STR("pre", pre) };
        int np = 4;
        if (norm) { p[np++] = RAD_F64("eps", eps); p[np++] = RAD_F64("wadd", wadd); }
        else if (clamped) { p[np++] = RAD_F64("limit", limit); }
        std::vector<rad_weight> wts(s, s + KTQI_AQ_MAX_PLANES);
        if (norm) wts.push_back(gain);
        rad_op o = rad_decl_op(b, KTQI_OP_ACTQ, p, np, wts.data(), (int)wts.size());
        if (!o || !rad_op_resolved(b, o)) return RAD_OK;   /* no kernel: the site stays off */
        const rad_buf aq_buf = ab->get(b);
        if (!aq_buf) return RAD_E_INVAL;
        if (x2_buf && h_buf) rad::arch::rw(b, o, { x_buf, x2_buf }, { aq_buf, h_buf });
        else if (x2_buf)     rad::arch::rw(b, o, { x_buf, x2_buf }, { aq_buf });
        else if (h_buf)      rad::arch::rw(b, o, { x_buf }, { aq_buf, h_buf });
        else                 rad::arch::rw(b, o, { x_buf }, { aq_buf });
        op = o; aq = aq_buf; x = x_buf; x2 = x2_buf; h = h_buf; g = norm ? gain : 0; planes = n;
        min_rows = ktq_aq_min_rows();
        const bool pair_x = std::strcmp(pre, "silu_mul") == 0 || std::strcmp(pre, "gelu_mul") == 0 || clamped;
        this->max_tok = max_tok; this->K = K; this->x_width = pair_x ? 2 * K : K;
        this->eps = eps; this->wadd = wadd;
        /* version 4: the decode band's rows in the mad GEMV's form, when every consumer is mad */
        all_mad = true;
        for (const KtqDenseWeight* w : ws) all_mad = all_mad && w->codebook == KTQI_CB_MAD;
        if (allow_xb && all_mad && ktq_aq_xb_enabled()) {
            const int64_t mx = std::min<int64_t>(max_tok, KTQI_AQ_XB_ISSUE_ROWS);
            RadParam px[7] = { RAD_RANGE("M", 1, mx), RAD_INT("K", K), RAD_INT("planes", n), RAD_STR("pre", pre),
                               RAD_STR("form", "xb") };
            int npx = 5;
            if (norm) { px[npx++] = RAD_F64("eps", eps); px[npx++] = RAD_F64("wadd", wadd); }
            else if (clamped) { px[npx++] = RAD_F64("limit", limit); }
            rad_op ox = rad_decl_op(b, KTQI_OP_ACTQ, px, npx, wts.data(), (int)wts.size());
            if (ox && rad_op_resolved(b, ox) && ab->name_xb) {
                if (ab->rows_xb < mx || ab->width_xb < ktqi_aq_xb_row_bytes(K, n)) return RAD_E_INVAL;
                const rad_buf xb_buf = ab->get_xb(b);
                if (!xb_buf) return RAD_E_INVAL;
                if (x2_buf && h_buf) rad::arch::rw(b, ox, { x_buf, x2_buf }, { xb_buf, h_buf });
                else if (x2_buf)     rad::arch::rw(b, ox, { x_buf, x2_buf }, { xb_buf });
                else if (h_buf)      rad::arch::rw(b, ox, { x_buf }, { xb_buf, h_buf });
                else                 rad::arch::rw(b, ox, { x_buf }, { xb_buf });
                op_xb = ox; aq_xb = xb_buf;
            }
        } else if (reserve_xb && all_mad && ktq_aq_xb_enabled() && ab->name_xb) {
            const int64_t mx = std::min<int64_t>(max_tok, KTQI_AQ_XB_ISSUE_ROWS);
            if (ab->rows_xb >= mx && ab->width_xb >= ktqi_aq_xb_row_bytes(K, n)) {
                aq_xb = ab->get_xb(b);
                if (!aq_xb) return RAD_E_INVAL;
            }
        }
        return RAD_OK;
    }

    /* Version 5, an rmsnorm site that is on: its forms (int8, and xb where op_xb is) with the residual add folded in --
     * x = bf16(x + res) written back to x, the norm of that (libr4d's add_rmsnorm; ktqi_abi.h res / xo). `res_buf`
     * the block output the previous block left unadded (ktq_fuse.h addnorm); h may be it. A form ktqi does not
     * serve stays 0 (the add is then issued alone before the site). */
    void declare_res(RadBuilder* b, rad_buf res_buf) {
        if (!op || !g || !res_buf) return;
        std::vector<rad_weight> wts(s, s + KTQI_AQ_MAX_PLANES);
        wts.push_back(g);
        for (int xb = 0; xb < 2; ++xb) {
            if (xb && !op_xb) continue;
            const int64_t mx = xb ? std::min<int64_t>(max_tok, KTQI_AQ_XB_ISSUE_ROWS) : max_tok;
            RadParam p[] = { RAD_RANGE("M", 1, mx), RAD_INT("K", K), RAD_INT("planes", planes), RAD_STR("pre", "rmsnorm"),
                             RAD_F64("eps", eps), RAD_F64("wadd", wadd), RAD_INT("res", 1), RAD_STR("form", "xb") };
            const rad_op o = rad_decl_op(b, KTQI_OP_ACTQ, p, xb ? 8 : 7, wts.data(), (int)wts.size());
            if (!o || !rad_op_resolved(b, o)) continue;
            const rad_buf out = xb ? aq_xb : aq;
            if (h) rad::arch::rw(b, o, { x, res_buf }, { out, h, x });
            else   rad::arch::rw(b, o, { x, res_buf }, { out, x });
            (xb ? op_xb_res : op_res) = o;
        }
        if (op_res || op_xb_res) res = res_buf;
    }

    /* Version 10: fold the Gemma 4 sandwich-norm junction directly into ktqi_actq:
     *   x_res = bf16((x_res + rmsnorm(branch; w_post)) * [w_scalar])
     *   out   = actq(rmsnorm(x_res; gain))
     * Removes dead junction.q8/s8 writes, b_h round-trips, and libgeneric chain breaks at TP1
     * and non-AR-fused TP2/TP4 steps (prefill, int8_verify, and overlap slices). */
    void declare_sandwich(RadBuilder* b, KtqAqBuf* ab, rad_buf x_res_buf, rad_buf branch_buf,
                          rad_weight gain, rad_weight w_post, rad_weight w_scalar,
                          double eps_in, double wadd_in, bool allow_xb = true,
                          double post_eps_in = 0.0) {
        if (!op || !b || !ab || !x_res_buf || !branch_buf || !gain || !w_post) return;
        std::vector<rad_weight> wts(s, s + KTQI_AQ_MAX_PLANES);
        wts.push_back(gain);
        wts.push_back(w_post);
        if (w_scalar) wts.push_back(w_scalar);
        const int has_scl = w_scalar ? 1 : 0;
        const bool custom_post_eps = post_eps_in > 0.0 && post_eps_in != eps_in;
        for (int xb = 0; xb < 2; ++xb) {
            if (xb && (!allow_xb || !all_mad || !ktq_aq_xb_enabled() || !ab->name_xb)) continue;
            const int64_t mx = xb ? std::min<int64_t>(max_tok, KTQI_AQ_XB_ISSUE_ROWS) : max_tok;
            if (xb && (ab->rows_xb < mx || ab->width_xb < ktqi_aq_xb_row_bytes(K, planes))) continue;
            RadParam p[11] = { RAD_RANGE("M", 1, mx), RAD_INT("K", K), RAD_INT("planes", planes),
                               RAD_STR("pre", "rmsnorm"), RAD_F64("eps", eps_in), RAD_F64("wadd", wadd_in),
                               RAD_INT("res", 1), RAD_INT("post", 1), RAD_INT("scale", has_scl) };
            int np = 9;
            if (custom_post_eps) p[np++] = RAD_F64("post_eps", post_eps_in);
            if (xb) p[np++] = RAD_STR("form", "xb");
            const rad_op o = rad_decl_op(b, KTQI_OP_ACTQ, p, np, wts.data(), (int)wts.size());
            if (!o || !rad_op_resolved(b, o)) continue;
            rad_buf out = aq;
            if (xb) {
                if (!aq_xb) aq_xb = ab->get_xb(b);
                if (!aq_xb) continue;
                out = aq_xb;
            }
            rad::arch::rw(b, o, { x_res_buf, branch_buf }, { out, x_res_buf });
            (xb ? op_xb_sw : op_sw) = o;
        }
        if (op_sw || op_xb_sw) {
            sw_x = x_res_buf;
            sw_res = branch_buf;
            sw_g = gain;
            sw_post = w_post;
            sw_scl = w_scalar;
        }
    }

    bool sandwich_at(int64_t T) const {
        if (T <= 0) return false;
        if (T < min_rows) return op_xb_sw != 0 && T <= KTQI_AQ_XB_ISSUE_ROWS;
        return op_sw != 0;
    }
    bool sandwich_rows_at(int64_t n) const { return op_sw != 0 && n >= min_rows; }

    const KtqAq* issue_sandwich(RadCtx* c, int64_t T) const {
        using rad::arch::brows;
        if (T <= 0) return nullptr;
        const bool xb = op_xb_sw != 0 && T < min_rows && T <= KTQI_AQ_XB_ISSUE_ROWS;
        if (!xb && (!op_sw || T < min_rows)) return nullptr;
        const rad_op o = xb ? op_xb_sw : op_sw;
        const rad_buf out = xb ? aq_xb : aq;
        if (sw_scl)
            RAD_ISSUE_N(c, o, T, brows(sw_x, T),
                        RAD_W(s[0]), RAD_W(s[1]), RAD_W(s[2]), RAD_W(s[3]), RAD_W(s[4]), RAD_W(s[5]),
                        brows(out, T), RAD_NONE, RAD_W(sw_g), RAD_NONE, brows(sw_res, T), brows(sw_x, T),
                        RAD_W(sw_post), RAD_W(sw_scl));
        else
            RAD_ISSUE_N(c, o, T, brows(sw_x, T),
                        RAD_W(s[0]), RAD_W(s[1]), RAD_W(s[2]), RAD_W(s[3]), RAD_W(s[4]), RAD_W(s[5]),
                        brows(out, T), RAD_NONE, RAD_W(sw_g), RAD_NONE, brows(sw_res, T), brows(sw_x, T),
                        RAD_W(sw_post));
        return this;
    }

    const KtqAq* issue_sandwich_rows(RadCtx* c, int64_t r0, int64_t n) const {
        using rad::arch::brows;
        using rad::arch::brow_slice;
        if (!op_sw || n < min_rows) return nullptr;
        if (sw_scl)
            RAD_ISSUE_N(c, op_sw, n, brow_slice(sw_x, r0, n, K),
                        RAD_W(s[0]), RAD_W(s[1]), RAD_W(s[2]), RAD_W(s[3]), RAD_W(s[4]), RAD_W(s[5]),
                        brows(aq, n), RAD_NONE, RAD_W(sw_g), RAD_NONE, brow_slice(sw_res, r0, n, K),
                        brow_slice(sw_x, r0, n, K), RAD_W(sw_post), RAD_W(sw_scl));
        else
            RAD_ISSUE_N(c, op_sw, n, brow_slice(sw_x, r0, n, K),
                        RAD_W(s[0]), RAD_W(s[1]), RAD_W(s[2]), RAD_W(s[3]), RAD_W(s[4]), RAD_W(s[5]),
                        brows(aq, n), RAD_NONE, RAD_W(sw_g), RAD_NONE, brow_slice(sw_res, r0, n, K),
                        brow_slice(sw_x, r0, n, K), RAD_W(sw_post));
        return this;
    }

    /* This step's rows take the decode band's form (the xb site): below the A8 threshold, at most
     * KTQI_AQ_XB_ISSUE_ROWS rows (batch-1 decode: where every mad consumer takes the GEMV). */
    bool xb_at(int64_t T) const { return op_xb && T > 0 && T < min_rows && T <= KTQI_AQ_XB_ISSUE_ROWS; }
    /* Whether the consumer reads aq_xb (either regular op_xb or sandwich op_xb_sw). */
    bool xb_buf_at(int64_t T) const {
        return aq_xb != 0 && T > 0 && T < min_rows && T <= KTQI_AQ_XB_ISSUE_ROWS && (op_xb || op_xb_sw);
    }
    /* This step's rows are the site's (issue() returns it): the decode band's or the A8 path's. A caller that would
     * fold the producer's stage into another op (ktq_fuse.h) asks here first. */
    bool takes(int64_t T) const { return T > 0 && (xb_at(T) || (op && T >= min_rows)); }
    /* ... and the form it takes has the residual add (declare_res) */
    bool res_at(int64_t T) const { return T > 0 && (xb_at(T) ? op_xb_res != 0 : op_res && op && T >= min_rows); }

    /* Issues the fused producer when this step takes it (T at the threshold or above) and returns the site for the
     * consumers' issue_ktq_proj; null: the caller issues the producer and the consumers as without AQ. `add`: with
     * the residual add folded in (the caller has checked res_at). */
    const KtqAq* issue(RadCtx* c, int64_t T, bool add = false) const {
        using rad::arch::brows;
        if (T <= 0) return nullptr;
        const bool xb = xb_at(T);
        if (!xb && (!op || T < min_rows)) return nullptr;
        const rad_op o = xb ? (add ? op_xb_res : op_xb) : (add ? op_res : op);
        if (!o || (add && !res)) return nullptr;
        const rad_buf out = xb ? aq_xb : aq;
        if (add)
            RAD_ISSUE_N(c, o, T, brows(x, T),
                        RAD_W(s[0]), RAD_W(s[1]), RAD_W(s[2]), RAD_W(s[3]), RAD_W(s[4]), RAD_W(s[5]),
                        brows(out, T), RAD_NONE, RAD_W(g), h ? brows(h, T) : RAD_NONE, brows(res, T), brows(x, T));
        else
            RAD_ISSUE_N(c, o, T, brows(x, T),
                        RAD_W(s[0]), RAD_W(s[1]), RAD_W(s[2]), RAD_W(s[3]), RAD_W(s[4]), RAD_W(s[5]),
                        brows(out, T), x2 ? brows(x2, T) : RAD_NONE, g ? RAD_W(g) : RAD_NONE,
                        h ? brows(h, T) : RAD_NONE);
        return this;
    }

    /* Issues the fused producer over rows [r0, r0 + n) of x into rows [0, n) of aq (for prefill
     * overlap slices executed sequentially on lane 0; never in the xb decode band). */
    const KtqAq* issue_rows(RadCtx* c, int64_t r0, int64_t n) const {
        using rad::arch::brows;
        using rad::arch::brow_slice;
        if (!op || n < min_rows) return nullptr;
        RAD_ISSUE_N(c, op, n, brow_slice(x, r0, n, x_width),
                    RAD_W(s[0]), RAD_W(s[1]), RAD_W(s[2]), RAD_W(s[3]), RAD_W(s[4]), RAD_W(s[5]),
                    brows(aq, n), x2 ? brow_slice(x2, r0, n, K) : RAD_NONE,
                    g ? RAD_W(g) : RAD_NONE, h ? brow_slice(h, r0, n, K) : RAD_NONE);
        return this;
    }
};

/* The shared row buffer's width: the widest site's row (ktqi_aq_row_bytes), in 16-byte steps. */
inline int64_t ktq_aq_row_width(std::initializer_list<std::pair<int64_t, int>> sites) {
    int64_t w = 0;
    for (const auto& s : sites) w = std::max<int64_t>(w, ktqi_aq_row_bytes(s.first, s.second));
    return (w + 15) / 16 * 16;
}
/* The decode band's (form xb): the widest site's ktqi_aq_xb_row_bytes (256-byte steps already). */
inline int64_t ktq_aq_xb_row_width(std::initializer_list<std::pair<int64_t, int>> sites) {
    int64_t w = 0;
    for (const auto& s : sites) w = std::max<int64_t>(w, ktqi_aq_xb_row_bytes(s.first, s.second));
    return w;
}

/* ---- Multi-suh single-read f16 rotation (ktqi_nt_prep): reads a shared activation x [T, K] once
 * and writes up to 6 rotated f16 planes [T, planes * K] for ktqi_dense consumers (both act=f16 at
 * any T >= 1 and act=a8* in their f16 band below ktq_aq_min_rows()). Zero .rad format changes.
 * KTQ_FUSE_NT_PREP=0 disables; KTQ_FUSE_NT_PREP_MIN_T (default 1) sets minimum T to fuse. */

inline bool ktq_nt_prep_weight(const KtqDenseWeight& w) {
    return w.is_ktqi && !w.r16 && w.codebook == KTQI_CB_MAD;
}
inline bool ktq_nt_prep_enabled() {
    if (ktq_test_pins().nt_prep_off) return false;
    const char* v = std::getenv("KTQ_FUSE_NT_PREP");
    return !(v && v[0] == '0' && v[1] == '\0');
}
inline int64_t ktq_nt_prep_min_t() {
    const char* s = std::getenv("KTQ_FUSE_NT_PREP_MIN_T");
    if (!s || !*s) return 1;
    char* end = nullptr;
    const long v = std::strtol(s, &end, 10);
    if (end == s || *end != '\0' || v < 1 || v > 4096) return 1;
    return (int64_t)v;
}

struct KtqNtPrepBuf {
    const char* name = nullptr;
    int64_t     rows = 0, width = 0;   /* max rows capacity; width in f16 elements, multiple of 128 */
    rad_buf     buf = 0;
    int64_t     alloc_rows = 0;
    rad_buf get(RadBuilder* b, int64_t want_rows = 0) {
        if (!buf && name && rows > 0 && width > 0) {
            const int64_t r = (want_rows > 0 && want_rows < rows) ? want_rows : rows;
            buf = rad::arch::decl_b(b, name, RAD_F16, { r, width });
            if (buf) alloc_rows = r;
        }
        return buf;
    }
};

inline int64_t ktq_nt_prep_row_width(std::initializer_list<std::pair<int64_t, int>> sites) {
    int64_t w = 0;
    for (const auto& s : sites) w = std::max<int64_t>(w, s.first * (int64_t)s.second);
    return (w + 127) / 128 * 128;
}

struct KtqNtPrep {
    rad_op     op = 0;
    rad_buf    buf = 0, x = 0;
    rad_weight s[KTQI_AQ_MAX_PLANES] = {};
    int        planes = 0;
    int64_t    min_rows = 1;
    int64_t    max_rows = 0;
    int64_t    K = 0;

    static int plane_of(std::initializer_list<const KtqDenseWeight*> ws, const KtqDenseWeight* w) {
        return KtqAq::plane_of(ws, w);
    }

    int declare(RadBuilder* b, int64_t max_tok, int64_t K_in, uint32_t act_dtype,
                std::initializer_list<const KtqDenseWeight*> ws, KtqNtPrepBuf* pb, rad_buf x_buf,
                const KtqAq* aq_site = nullptr) {
        *this = KtqNtPrep{};
        if (!b || !x_buf || max_tok <= 0 || K_in <= 0) return RAD_E_INVAL;
        if (!ktq_nt_prep_enabled() || !pb || (act_dtype != RAD_BF16 && act_dtype != RAD_F16) ||
            (K_in % 128) != 0)
            return RAD_OK;
        if (!rad_op_declared(b, kKtqiNtPrepOp)) return RAD_OK;
        int n = 0;
        bool all_f16 = true;
        bool any_a8g128 = false;
        for (const KtqDenseWeight* w : ws) {
            if (!w || !ktq_nt_prep_weight(*w)) return RAD_OK;
            if (n + (w->w_suh1 ? 2 : 1) > KTQI_AQ_MAX_PLANES) return RAD_OK;
            if (std::strcmp(w->act, "f16") != 0) all_f16 = false;
            if (std::strcmp(w->act, "a8g128") == 0) any_a8g128 = true;
            s[n++] = w->w_suh;
            if (w->w_suh1) s[n++] = w->w_suh1;
        }
        if (n < 2) return RAD_OK;
        int64_t hi = max_tok;
        int64_t lo = ktq_nt_prep_min_t();
        if (!all_f16) {
            const int64_t a8_lim = (aq_site && aq_site->op)
                ? aq_site->min_rows
                : (any_a8g128 ? ktq_aq_min_rows() : (int64_t)KTQI_AQ_MIN_ROWS);
            hi = std::min<int64_t>(hi, a8_lim - 1);
            /* Leave T=1 to mad_gemv / aq_xb on a8g128 weights (byte-sum GEMV beats f16 nt_pass at T=1). */
            if (any_a8g128 && lo < KTQI_AQ_XB_ISSUE_ROWS + 1) lo = KTQI_AQ_XB_ISSUE_ROWS + 1;
        }
        if (pb->buf && pb->alloc_rows > 0 && hi > pb->alloc_rows) hi = pb->alloc_rows;
        if (hi < lo) return RAD_OK;
        if (pb->rows < hi || pb->width < (int64_t)n * K_in || (pb->width % 8) != 0) return RAD_E_INVAL;
        RadParam p[3] = { RAD_RANGE("M", lo, hi), RAD_INT("K", K_in), RAD_INT("planes", n) };
        const rad_op o = rad_decl_op(b, kKtqiNtPrepOp, p, 3, s, n);
        if (!o || !rad_op_resolved(b, o)) return RAD_OK;
        const rad_buf out_buf = pb->get(b, hi);
        if (!out_buf) return RAD_E_INVAL;
        rad::arch::rw(b, o, { x_buf }, { out_buf });
        op = o;
        buf = out_buf;
        x = x_buf;
        planes = n;
        min_rows = lo;
        max_rows = hi;
        K = K_in;
        return RAD_OK;
    }

    bool takes(int64_t T) const { return op != 0 && T >= min_rows && T <= max_rows; }

    const KtqNtPrep* issue(RadCtx* c, int64_t T) const {
        using rad::arch::brows;
        if (!takes(T)) return nullptr;
        RAD_ISSUE_N(c, op, T, brows(x, T),
                    planes > 0 ? RAD_W(s[0]) : RAD_NONE,
                    planes > 1 ? RAD_W(s[1]) : RAD_NONE,
                    planes > 2 ? RAD_W(s[2]) : RAD_NONE,
                    planes > 3 ? RAD_W(s[3]) : RAD_NONE,
                    planes > 4 ? RAD_W(s[4]) : RAD_NONE,
                    planes > 5 ? RAD_W(s[5]) : RAD_NONE,
                    brows(buf, T));
        return this;
    }

    const KtqNtPrep* issue_rows(RadCtx* c, int64_t r0, int64_t n) const {
        using rad::arch::brows;
        using rad::arch::brow_slice;
        if (!takes(n)) return nullptr;
        RAD_ISSUE_N(c, op, n, brow_slice(x, r0, n, K),
                    planes > 0 ? RAD_W(s[0]) : RAD_NONE,
                    planes > 1 ? RAD_W(s[1]) : RAD_NONE,
                    planes > 2 ? RAD_W(s[2]) : RAD_NONE,
                    planes > 3 ? RAD_W(s[3]) : RAD_NONE,
                    planes > 4 ? RAD_W(s[4]) : RAD_NONE,
                    planes > 5 ? RAD_W(s[5]) : RAD_NONE,
                    brows(buf, n));
        return this;
    }
};

/* The int8 activation pair of a shared-input group whose weights are stock rotated-int8 (KtqDenseWeight::is_i8): one
 * had_quant_act_i8g over the group's bf16 input `x` (the 128-wide Hadamard, then int8 with an f32 scale a (row, group)),
 * written once for every member, as stock LinearQ reads a fed pair (rad_linear.h ActQ::q8_fed / q8_rot). A group is
 * int8 as a whole or not at all: its members share one input and one quantiser, so a group mixing int8 with ktqi or
 * bf16 members is refused by name (the allocation switches q / k / v, GDN qkv / z / ab together). Its producer writes
 * the bf16 input as for a bf16 weight (the group's KtqAq site is off: its consumers are not ktqi A8 weights). */
struct KtqI8In {
    rad_op  op_q = 0;   /* 0: the group is not int8 */
    rad_buf x = 0, q8 = 0, s8 = 0;
    int64_t K = 0, group = 0;

    /* `site` names the pair's buffers (`<site>.q8`, `<site>.s8`); x_buf [max_tok, K] bf16, the members' input. */
    int declare(RadBuilder* b, const char* site, int64_t max_tok, int64_t K_in, rad_buf x_buf,
                std::initializer_list<KtqDenseWeight*> ws) {
        *this = KtqI8In{};
        const KtqDenseWeight* i8w = nullptr;
        const KtqDenseWeight* other = nullptr;
        for (const KtqDenseWeight* w : ws) (w->is_i8 ? i8w : other) = w;
        if (!i8w) return RAD_OK;
        if (other) {
            std::fprintf(stderr, "radiance: %s: %s: a shared-input group is int8 as a whole or not at all: '%s' is int8 "
                                 "and a sibling is %s\n", ktq_log_tag(), site, i8w->name,
                         other->is_ktq ? "a ktqi weight" : "bf16");
            return RAD_E_FORMAT;
        }
        const int64_t wg = i8w->i8_group;
        for (const KtqDenseWeight* w : ws) {
            if (w->i8_group != wg) {
                std::fprintf(stderr, "radiance: %s: %s: the group's int8 weights keep one scale a %lld and a %lld of K; "
                                     "they read one activation pair\n", ktq_log_tag(), site, (long long)wg,
                             (long long)w->i8_group);
                return RAD_E_FORMAT;
            }
        }
        if (!b || !site || !x_buf || max_tok <= 0 || K_in <= 0 || K_in % wg) return RAD_E_INVAL;
        q8 = rad::arch::decl_b(b, ktq_name(std::string(site) + ".q8"), RAD_I8, { max_tok, K_in });
        s8 = rad::arch::decl_b(b, ktq_name(std::string(site) + ".s8"), RAD_F32, { max_tok, K_in / wg });
        if (!q8 || !s8) return RAD_E_INVAL;
        const rad_op o = rad::arch::decl_quant_act(b, "had_quant_act_i8g", max_tok, K_in, (int)wg, x_buf, q8, s8);
        if (!o || !rad_op_resolved(b, o)) {
            std::fprintf(stderr, "radiance: %s: %s: int8 weights need had_quant_act_i8g (libr4d), which no loaded kernel "
                                 "library serves\n", ktq_log_tag(), site);
            return RAD_E_UNSUPPORTED;
        }
        op_q = o; x = x_buf; K = K_in; group = wg;
        for (KtqDenseWeight* w : ws) { w->i8_q8 = q8; w->i8_s8 = s8; }
        return RAD_OK;
    }

    /* The pair for rows [0, T) of x, after the producer wrote them and before the members read them. */
    void issue(RadCtx* c, int64_t T) const {
        using rad::arch::brow_slice;
        if (op_q && T > 0)
            RAD_ISSUE_N(c, op_q, T, brow_slice(x, 0, T, K), brow_slice(q8, 0, T, K), brow_slice(s8, 0, T, K / group));
    }
    /* ... for rows [r0, r0 + n), into the same rows of the pair (issue_ktq_proj_rows reads them there) */
    void issue_rows(RadCtx* c, int64_t r0, int64_t n) const {
        using rad::arch::brow_slice;
        if (op_q && n > 0)
            RAD_ISSUE_N(c, op_q, n, brow_slice(x, r0, n, K), brow_slice(q8, r0, n, K),
                        brow_slice(s8, r0, n, K / group));
    }
};

/* Helper to declare projection op: ktqi_dense (if ktqi), gemm_nt_q at i8a8h (a stock rotated-int8 weight, over its group's
 * KtqI8In pair) or gemm_nt (if BF16). site (KtqAq) and/or prep (KtqNtPrep): the op reads its producer-prepared planes
 * from aq_plane (ktqi_abi.h; RAD_U8 for KtqAq, RAD_F16 for KtqNtPrep). */
inline rad_op decl_ktq_proj(RadBuilder* b, int64_t max_tok, int64_t N, int64_t K,
                            const char* default_dtype, const KtqDenseWeight& wt,
                            rad_buf in_act, rad_buf out_act,
                            const KtqAq* site = nullptr, int aq_plane = 0,
                            const KtqNtPrep* prep = nullptr) {
    if (wt.is_i8) {
        if (!wt.i8_q8 || !wt.i8_s8) {
            std::fprintf(stderr, "radiance: %s: '%s' is an int8 weight in a place that serves only ktqi or bf16 weights "
                                 "(no int8 activation pair is declared for it)\n", ktq_log_tag(), wt.name);
            return 0;
        }
        (void)in_act;
        return rad::arch::decl_gemm_q(b, max_tok, N, K, (int)wt.i8_group, "i8a8h", wt.w_i8, wt.w_i8_scale,
                                      { wt.i8_q8, wt.i8_s8 }, out_act);
    }
    if (wt.is_ktq) {
        std::vector<rad_weight> wts = { wt.w_codes, wt.w_suh, wt.w_svh };
        if (wt.w_suh1) wts.push_back(wt.w_suh1);

        const bool aq      = wt.is_ktqi && site && site->op;
        const bool prep_on = wt.is_ktqi && prep && prep->op;
        if (aq && prep_on && site->planes != prep->planes) return 0;
        const int n_planes = aq ? site->planes : (prep_on ? prep->planes : 0);
        if (n_planes > 0 && (aq_plane < 0 || aq_plane + (wt.w_suh1 ? 1 : 0) >= n_planes)) return 0;
        RadParam params[] = {
            RAD_RANGE("M", 1, max_tok),
            RAD_INT("N", N),
            RAD_INT("K", K),
            RAD_STR("rate", wt.rate),
            RAD_STR("codebook", wt.cb_name),
            RAD_STR("act", wt.act),         /* ktqi_abi.h: every declaration, f16 included */
            RAD_INT("int8_verify", ktq_kernel_opts().int8_verify),   /* version 8: the model's kernel options */
            RAD_INT("aq_plane", aq_plane),
            RAD_INT("aq_planes", n_planes)
        };
        rad_op op = rad_decl_op(b, kKtqiDenseOp, params, n_planes > 0 ? 9 : 7, wts.data(), (int)wts.size());
        if (!op) return 0;
        /* with aq the rows `a` names are the site's input (KtqAq::rows): read for its row count only */
        rad_buf reads[5];
        int nr = 0;
        reads[nr++] = in_act;
        if (aq) {
            reads[nr++] = site->aq;
            if (site->aq_xb) reads[nr++] = site->aq_xb;
            reads[nr++] = site->x;
        }
        if (prep_on) reads[nr++] = prep->buf;
        rad_op_reads(b, op, reads, nr);
        rad_op_writes(b, op, &out_act, 1);
        return op;
    } else {
        RadParam params[] = {
            RAD_RANGE("M", 1, max_tok),
            RAD_INT("N", N),
            RAD_INT("K", K),
            RAD_STR("dtype", default_dtype)
        };
        rad_op op = rad_decl_op(b, "gemm_nt", params, 4, &wt.w_bf16, 1);
        if (!op) return 0;
        return rad::arch::rw(b, op, { in_act }, { out_act });
    }
}

/* A row span of a ktqi weight (ktqi_abi.h version 9): output rows [row0, row0 + N) of the weight's rec_rows, the planes
 * the whole weight's (the replicated R16 head split over the ranks); no AQ. Issued as issue_ktq_proj issues the whole. */
inline rad_op decl_ktq_proj_span(RadBuilder* b, int64_t max_tok, int64_t N, int64_t K, const KtqDenseWeight& wt,
                                 int64_t row0, int64_t rec_rows, rad_buf in_act, rad_buf out_act) {
    if (!wt.is_ktqi) return 0;   /* int8 and bf16 weights have no row span op */
    std::vector<rad_weight> wts = { wt.w_codes, wt.w_suh, wt.w_svh };
    if (wt.w_suh1) wts.push_back(wt.w_suh1);
    RadParam params[] = {
        RAD_RANGE("M", 1, max_tok),
        RAD_INT("N", N),
        RAD_INT("K", K),
        RAD_STR("rate", wt.rate),
        RAD_STR("codebook", wt.cb_name),
        RAD_STR("act", wt.act),
        RAD_INT("int8_verify", ktq_kernel_opts().int8_verify),
        RAD_INT("row0", row0),
        RAD_INT("rec_rows", rec_rows)
    };
    rad_op op = rad_decl_op(b, kKtqiDenseOp, params, 9, wts.data(), (int)wts.size());
    if (!op) return 0;
    return rad::arch::rw(b, op, { in_act }, { out_act });
}

/* Helper to issue projection at step time. aq: the site quantised this step's rows (KtqAq::issue returned non-null);
 * prep: ktqi_nt_prep pre-rotated this step's f16 planes (KtqNtPrep::issue returned non-null); both null: in_act. */
inline void issue_ktq_proj(RadCtx* c, rad_op op, int64_t T,
                           const KtqDenseWeight& wt, rad_buf in_act, rad_buf out_act,
                           const KtqAq* aq = nullptr, const KtqNtPrep* prep = nullptr) {
    /* RAD_ISSUE_N: the band is T's (the logits run at n_out rows, not the step's n_tok) */
    if (wt.is_i8) {   /* the group's KtqI8In wrote the pair's rows [0, T); operands as LinearQ::step issues them */
        RAD_ISSUE_N(c, op, T, rad::arch::brows(wt.i8_q8, T), rad::arch::brows(wt.i8_s8, T),
                    RAD_W(wt.w_i8), RAD_W(wt.w_i8_scale), rad::arch::brows(out_act, T), RAD_NONE, RAD_NONE);
        return;
    }
    if (wt.is_ktq && aq) {
        RAD_ISSUE_N(c, op, T, rad::arch::brows(aq->x, T),
                  RAD_W(wt.w_codes), RAD_W(wt.w_suh), RAD_W(wt.w_svh), wt.w_suh1 ? RAD_W(wt.w_suh1) : RAD_NONE,
                  rad::arch::brows(out_act, T), rad::arch::brows(aq->xb_buf_at(T) ? aq->aq_xb : aq->aq, T));
    } else if (wt.is_ktq && prep) {
        RAD_ISSUE_N(c, op, T, rad::arch::brows(in_act, T),
                  RAD_W(wt.w_codes), RAD_W(wt.w_suh), RAD_W(wt.w_svh), wt.w_suh1 ? RAD_W(wt.w_suh1) : RAD_NONE,
                  rad::arch::brows(out_act, T), rad::arch::brows(prep->buf, T));
    } else if (wt.is_ktq) {
        if (wt.w_suh1) {
            RAD_ISSUE_N(c, op, T, rad::arch::brows(in_act, T),
                      RAD_W(wt.w_codes), RAD_W(wt.w_suh), RAD_W(wt.w_svh), RAD_W(wt.w_suh1),
                      rad::arch::brows(out_act, T));
        } else {
            RAD_ISSUE_N(c, op, T, rad::arch::brows(in_act, T),
                      RAD_W(wt.w_codes), RAD_W(wt.w_suh), RAD_W(wt.w_svh), RAD_NONE,
                      rad::arch::brows(out_act, T));
        }
    } else {
        RAD_ISSUE_N(c, op, T, rad::arch::brows(in_act, T), RAD_W(wt.w_bf16), rad::arch::brows(out_act, T));
    }
}

/* Helper to issue projection over a row slice [r0, r0 + rows) for multi-pass blocks.
 * When out_r0 >= 0, writes into [out_r0, out_r0 + rows) of out_act instead of [r0, r0 + rows). */
inline void issue_ktq_proj_rows(RadCtx* c, rad_op op, int64_t rows, int64_t r0,
                                const KtqDenseWeight& wt, rad_buf in_act, int64_t in_w,
                                rad_buf out_act, int64_t out_w, const KtqAq* aq = nullptr,
                                int64_t out_r0 = -1, const KtqNtPrep* prep = nullptr) {
    using rad::arch::brow_slice;
    const int64_t yr0 = out_r0 >= 0 ? out_r0 : r0;
    if (wt.is_i8) {   /* the group's KtqI8In wrote the pair's rows [r0, r0 + rows) (issue_rows) */
        RAD_ISSUE_N(c, op, rows, brow_slice(wt.i8_q8, r0, rows, in_w),
                    brow_slice(wt.i8_s8, r0, rows, in_w / wt.i8_group), RAD_W(wt.w_i8), RAD_W(wt.w_i8_scale),
                    brow_slice(out_act, yr0, rows, out_w), RAD_NONE, RAD_NONE);
        return;
    }
    if (wt.is_ktq && aq) {
        const int64_t aw = aq->x_width > 0 ? aq->x_width : in_w;
        RAD_ISSUE_N(c, op, rows, brow_slice(aq->x, r0, rows, aw),
                    RAD_W(wt.w_codes), RAD_W(wt.w_suh), RAD_W(wt.w_svh),
                    wt.w_suh1 ? RAD_W(wt.w_suh1) : RAD_NONE,
                    brow_slice(out_act, yr0, rows, out_w),
                    rad::arch::brows(aq->xb_buf_at(rows) ? aq->aq_xb : aq->aq, rows));
    } else if (wt.is_ktq && prep) {
        RAD_ISSUE_N(c, op, rows, brow_slice(in_act, r0, rows, in_w),
                    RAD_W(wt.w_codes), RAD_W(wt.w_suh), RAD_W(wt.w_svh),
                    wt.w_suh1 ? RAD_W(wt.w_suh1) : RAD_NONE,
                    brow_slice(out_act, yr0, rows, out_w),
                    rad::arch::brows(prep->buf, rows));
    } else if (wt.is_ktq) {
        if (wt.w_suh1) {
            RAD_ISSUE_N(c, op, rows, brow_slice(in_act, r0, rows, in_w),
                        RAD_W(wt.w_codes), RAD_W(wt.w_suh), RAD_W(wt.w_svh), RAD_W(wt.w_suh1),
                        brow_slice(out_act, yr0, rows, out_w));
        } else {
            RAD_ISSUE_N(c, op, rows, brow_slice(in_act, r0, rows, in_w),
                        RAD_W(wt.w_codes), RAD_W(wt.w_suh), RAD_W(wt.w_svh), RAD_NONE,
                        brow_slice(out_act, yr0, rows, out_w));
        }
    } else {
        RAD_ISSUE_N(c, op, rows, brow_slice(in_act, r0, rows, in_w),
                    RAD_W(wt.w_bf16), brow_slice(out_act, yr0, rows, out_w));
    }
}

/* Declare ktqi_rerank against a KTQ trunk head (natural or replicated R16) for DFlash2 candidate
 * rescoring. Returns the resolved op handle (0 if not applicable or unresolved) and fills
 * rr_w[0..2] with {w_codes, w_suh, w_svh}. */
inline rad_op decl_ktqi_rerank(RadBuilder* b, const KtqDenseWeight& head, const rad::arch::Geom& g,
                               int64_t sr, int64_t rerank_r, bool dh_shard, rad_weight rr_w[3]) {
    if (!head.is_ktqi || (!dh_shard && g.world > 1) || !rad_op_declared(b, KTQI_OP_RERANK))
        return 0;
    if (ktq_test_pins().rerank_off) return 0;
    const rad_weight hw[3] = { head.w_codes, head.w_suh, head.w_svh };
    RadParam rp[7] = {
        RAD_RANGE("M", 1, sr),
        RAD_INT("R", rerank_r),
        RAD_INT("N", head.replicated ? g.n_vocab_all : g.n_vocab),
        RAD_INT("K", g.n_embd),
        RAD_STR("rate", head.rate),
        RAD_STR("codebook", head.cb_name),
        RAD_INT("vocab_off", head.replicated ? 0 : g.vocab_off),
    };
    const rad_op o = rad_decl_op(b, KTQI_OP_RERANK, rp, dh_shard ? 7 : 6, hw, 3);
    if (!o || !rad_op_resolved(b, o)) return 0;
    if (rr_w) {
        for (int i = 0; i < 3; ++i) rr_w[i] = hw[i];
    }
    return o;
}

} /* namespace rad::ktq */

#endif /* KTQ_DENSE_OP_H */
