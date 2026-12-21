// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 eddie168
// Derived from StillDeadcode/radiance arch/common/rad_block_hc.h (v2.9.0).
/* rad_block_hc_f32.h -- opt-in f32-residual HyperConn declaration helpers for qwen4_ktq.
 *
 * Stock <arch/rad_block_hc.h> declares BF16 ops (hc_enter, hc_read, hc_write, ar_hc_write) with
 * dtype=g.dtype. When f32-residual is enabled, these helpers populate the same HcEnter / HyperConn
 * structs with the out-of-tree libr4d_qwen4moe ops (hc_enter_f32, hc_read_f32, hc_write_f32) so
 * HcEnter::step and HyperConn::read / read_pieces / write run unchanged over an f32 stream h and
 * f32 write gains inj while leaving the default BF16 path untouched.
 */
#ifndef RAD_BLOCK_HC_F32_H
#define RAD_BLOCK_HC_F32_H

#include <arch/rad_block_hc.h>

#include <cstdio>

namespace qwen4exp_ktq {

using namespace rad::arch;

inline int hc_enter_declare_f32(HcEnter& e, RadBuilder* b, const Geom& geom, int64_t hc_,
                                rad_buf x_, rad_buf h_) {
    e.g  = geom;
    e.hc = hc_;
    e.x  = x_;
    e.h  = h_;
    e.op = 0;
    if (hc_ <= 1 || !x_ || !h_) return RAD_E_INVAL;
    if (!rad_op_declared(b, "hc_enter_f32")) {
        std::fprintf(stderr,
                     "radiance: hc_enter_f32 is not declared; load libr4d_qwen4moe.so in "
                     "server.kernels to enable f32-residual\n");
        return RAD_E_UNSUPPORTED;
    }
    e.op = rw(b, RAD_OP(b, "hc_enter_f32",
                  RAD_PARAMS(RAD_RANGE("M", 1, geom.max_tok), RAD_INT("n", geom.n_embd),
                             RAD_INT("hc", hc_), RAD_STR("dtype", "f32")),
                  RAD_NOWEIGHTS),
              {x_}, {h_});
    return e.op ? RAD_OK : RAD_E_INVAL;
}

inline int hc_declare_f32(HyperConn& hc, RadBuilder* b, Names& nm, const Geom& geom,
                          const char* name, const HyperConn::Config& cfg,
                          const HyperConn::Wire& wire, const HyperConn::Src& src) {
    hc.g = geom;
    hc.c = cfg;
    hc.w = wire;
    hc.mix_e4m3 = false;
    hc.op_read = hc.op_write = hc.op_wread = 0;
    hc.op_ar_write = hc.op_ar_write6 = 0;
    hc.op_ar_gather_write = hc.op_ar_gather_write6 = 0;
    hc.gather_rows = hc.gather_rows6 = 0;
    hc.wread_rows = 0;

    if (hc.c.hc <= 1 || hc.c.lowrank <= 0 || hc.g.n_embd <= 0) {
        std::fprintf(stderr,
                     "radiance: %s: hc = %lld, lowrank = %lld -- a gated residual needs hc > 1 "
                     "and a positive waist\n",
                     name, (long long)hc.c.hc, (long long)hc.c.lowrank);
        return RAD_E_INVAL;
    }
    if (hc.c.hc > 8) {
        std::fprintf(stderr,
                     "radiance: %s: f32-residual supports hc_count in 2..8 (got %lld)\n",
                     name, (long long)hc.c.hc);
        return RAD_E_UNSUPPORTED;
    }
    if (!src.norm || !src.mix_down || !src.mix_up) return RAD_E_INVAL;
    if (hc.c.inject && (!src.inject_w || !hc.w.inj)) {
        std::fprintf(stderr, "radiance: %s: inject is on but %s is missing\n", name,
                     src.inject_w ? "the inj buffer" : "block_inject_weight");
        return RAD_E_INVAL;
    }
    if (!hc.c.inject && (src.inject_w || hc.w.inj)) {
        std::fprintf(stderr,
                     "radiance: %s: inject is off, so neither block_inject_weight nor an inj "
                     "buffer may be passed\n", name);
        return RAD_E_INVAL;
    }
    if (hc.c.quant && (hc.c.codes_i8 ? (!hc.w.x.q8 || !hc.w.x.s8) : (!hc.w.x.q || !hc.w.x.s)))
        return RAD_E_INVAL;
    hc.xrot = hc.c.quant && hc.c.codes_i8 && hc.w.x.q8_rot;
    if (hc.xrot && hc.c.rotate) {
        std::fprintf(stderr,
                     "radiance: %s: the block input's own codes are the rotated ones "
                     "(ActQ::q8_rot), so there is no second rotated pair to ask for\n", name);
        return RAD_E_INVAL;
    }
    if (hc.c.rotate && (!hc.c.quant || !hc.w.rq || !hc.w.rs)) {
        std::fprintf(stderr,
                     "radiance: %s: the rotated codes need the plain ones (quant) and the "
                     "rq/rs pair on the wire\n", name);
        return RAD_E_INVAL;
    }
    if (!hc.w.h || !hc.w.x.x) return RAD_E_INVAL;

    if (!rad_op_declared(b, "hc_read_f32") || (hc.c.inject && !rad_op_declared(b, "hc_write_f32"))) {
        std::fprintf(stderr,
                     "radiance: %s: f32-residual requires hc_read_f32 and hc_write_f32 "
                     "(load libr4d_qwen4moe.so in server.kernels)\n", name);
        return RAD_E_UNSUPPORTED;
    }

    const int64_t HN = hc.hn();

    const char* nn = nm.f("%s_norm.weight", name);
    const char* dn = nm.f("%s_down.weight", name);
    const char* un = nm.f("%s_up.weight", name);
    const char* in = nm.f("%s_inject.weight", name);
    RAD_ARCH_TRY(map_copy(b, nn, src.norm));
    RAD_ARCH_TRY(map_copy(b, dn, src.mix_down));
    RAD_ARCH_TRY(map_copy(b, un, src.mix_up));
    if (hc.c.inject) RAD_ARCH_TRY(map_copy(b, in, src.inject_w));

    const uint32_t mdt    = weight_codes_dtype(b, dn, RAD_BF16);
    const uint32_t mdt_up = weight_codes_dtype(b, un, RAD_BF16);
    if (mdt != RAD_BF16 || mdt_up != RAD_BF16) {
        std::fprintf(stderr,
                     "radiance: %s: f32-residual requires BF16 HyperConn mixing weights "
                     "(got %s and %s; FP8 E4M3 mixing weights are not supported)\n",
                     name, rad_dtype_name(mdt), rad_dtype_name(mdt_up));
        return RAD_E_UNSUPPORTED;
    }

    hc.w_norm = decl_w(b, nn, RAD_F32, {HN}, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_model());
    hc.w_down = decl_w(b, dn, RAD_BF16, {hc.c.lowrank, HN}, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                       grp_model());
    hc.w_up   = decl_w(b, un, RAD_BF16, {HN, hc.c.lowrank}, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                       grp_model());
    if (hc.c.inject)
        hc.w_inj = decl_w(b, in, RAD_BF16, {hc.c.hc, HN}, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                          grp_model());
    if (!hc.w_norm || !hc.w_down || !hc.w_up || (hc.c.inject && !hc.w_inj)) return RAD_E_INVAL;

    const rad_weight wts[4] = { hc.w_norm, hc.w_down, hc.w_up, hc.w_inj };
    const int n_wts = hc.c.inject ? 4 : 3;

    rad_buf wr[6] = { hc.w.x.x, 0, 0, 0, 0, 0 };
    int n_wr = 1;
    if (hc.c.inject) wr[n_wr++] = hc.w.inj;
    if (hc.xrot) {
        hc.pq = decl_b(b, nm.f("%s.plain.q8", name), RAD_I8, { hc.g.max_tok, hc.g.n_embd });
        hc.ps = decl_b(b, nm.f("%s.plain.s8", name), RAD_F32, { hc.g.max_tok, scale_groups(hc.g.n_embd) });
        if (!hc.pq || !hc.ps || hc.w.x.g8 != RAD_SCALE_GROUP) return RAD_E_INVAL;
        wr[n_wr++] = hc.pq;     wr[n_wr++] = hc.ps;
        wr[n_wr++] = hc.w.x.q8; wr[n_wr++] = hc.w.x.s8;
    } else {
        if (hc.c.quant) {
            wr[n_wr++] = hc.c.codes_i8 ? hc.w.x.q8 : hc.w.x.q;
            wr[n_wr++] = hc.c.codes_i8 ? hc.w.x.s8 : hc.w.x.s;
        }
        if (hc.c.rotate) {
            wr[n_wr++] = hc.w.rq;
            wr[n_wr++] = hc.w.rs;
        }
    }

    const int64_t read_max = (hc.c.read_rows > 0 && hc.c.read_rows < hc.g.max_tok)
                                 ? hc.c.read_rows : hc.g.max_tok;
    hc.op_read = RAD_OP(b, "hc_read_f32",
                        RAD_PARAMS(RAD_RANGE("M", 1, read_max),
                                   RAD_INT("n", hc.g.n_embd),
                                   RAD_INT("hc", hc.c.hc), RAD_INT("lowrank", hc.c.lowrank),
                                   RAD_F64("eps", hc.g.eps), RAD_STR("dtype", "f32"),
                                   RAD_F64("wadd", hc.g.wadd),
                                   RAD_INT("inject", hc.c.inject ? 1 : 0),
                                   RAD_INT("group", hc.c.quant ? RAD_SCALE_GROUP : 0),
                                   RAD_INT("rotate", (hc.c.rotate || hc.xrot) ? 1 : 0),
                                   RAD_STR("mix", "bf16")),
                        wts, n_wts);
    if (!hc.op_read) return RAD_E_INVAL;
    {
        const rad_buf rd[1] = { hc.w.h };
        rad_op_reads (b, hc.op_read, rd, 1);
        rad_op_writes(b, hc.op_read, wr, n_wr);
    }
    for (int i = 0; i < 6; ++i) hc.wr_[i] = wr[i];
    hc.n_wr_ = n_wr;

    if (hc.c.inject) {
        hc.op_write = rw(b, RAD_OP(b, "hc_write_f32",
                            RAD_PARAMS(RAD_RANGE("M", 1, hc.g.max_tok), RAD_INT("n", hc.g.n_embd),
                                       RAD_INT("hc", hc.c.hc), RAD_STR("dtype", "f32")),
                            RAD_NOWEIGHTS),
                         {hc.w.x.x, hc.w.inj, hc.w.h}, {hc.w.h});
        if (!hc.op_write) return RAD_E_INVAL;
    }
    return RAD_OK;
}

}  /* namespace qwen4exp_ktq */

#endif /* RAD_BLOCK_HC_F32_H */
