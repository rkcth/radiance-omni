/* OMNI-ONLY — DO NOT UPSTREAM: Radiance Omni npack v1 Universal Ring Bus Architecture Block. */
/* rad_block_npack.h -- Architecture plugin block helper for npack v1 Universal Ring Socket +
 * stacked skill rings (hc_npack_cast_gate, hc_npack_socket_q, hc_npack_bus_eval,
 * hc_npack_socket_inject).
 *
 * Zero-overhead stock guarantee:
 *   Queries `rad_get_npack_runtime ? rad_get_npack_runtime(rad_build_slot(ctx)) : nullptr`.
 *   When NULL (no .nsock mounted, or standalone no-core arch_test), declares ZERO buffers,
 *   ZERO ops, ZERO scratch, and emits ZERO launches (100% bit-exact stock model).
 *
 * PassTape / HIP-Graph safety:
 *   All device descriptor tables (ring_descs, gate_params, seq_active) live at fixed device
 *   addresses updated via H2D memcpy on mount/unmount, and pass_key_bits() folds live
 *   npack mount generation into the architecture's pass_key() whenever mounted.
 */
#pragma once

#include "rad_arch.h"
#include "npack_runtime_view.h"
#include "npack_wire.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace rad {
namespace arch {

/* Model-wide shared buffers and runtime view for npack v1 (one per Model instance). */
struct HcNpackShared {
    const RadNpackRuntimeView* rt         = nullptr;
    rad_buf                    b_on_rows  = 0; /* [T, 2] i32 derived ("npack_on_rows") */
    rad_buf                    b_probes   = 0; /* [T, max_probes * 2] i32 derived ("npack_probe_keys") */
    rad_buf                    b_q_bus    = 0; /* [T, d_ring] f32 shared scratch */
    rad_buf                    b_rms_hbar = 0; /* [T] f32 shared scratch */
    rad_buf                    b_v_bus    = 0; /* [T, d_ring] f32 shared scratch */
    rad_buf                    b_v_active = 0; /* [T] i32 (u32 0/1) shared scratch */
    int64_t                    d_core     = 0;
    int64_t                    d_ring     = 0;
    int64_t                    hc         = 0;
    int64_t                    max_seqs   = 0;
    int64_t                    max_probes = 0;
    uint32_t                   w_dtype    = RAD_BF16;

    bool on() const { return rt != nullptr && b_on_rows != 0; }

    /* True iff mounted, at least one ring is mounted, AND the current step has >= 1 active row.
     * When false, HcNpackLayer::step() emits ZERO kernel launches and step_serial() skips wflush()
     * (100.000% zero-overhead bit-exact stock for req_mask == 0 requests even with rings mounted!). */
    bool step_active() const {
        if (!on()) return false;
        if (rt->n_rings_host && __atomic_load_n(rt->n_rings_host, __ATOMIC_ACQUIRE) == 0u) return false;
        if (rt->step_active_host && __atomic_load_n(rt->step_active_host, __ATOMIC_ACQUIRE) == 0u) return false;
        return true;
    }

    /* Full 64-bit splitmix64 of live generation + step_active folded into pass_key(). Returns 0
     * when unmounted so stock pass_key() is 100% untouched. */
    uint64_t mix_pass_key(uint64_t base_key) const {
        if (!on() || base_key == 0ull) return base_key;
        const uint64_t gen = rt->generation_host
                                 ? __atomic_load_n(rt->generation_host, __ATOMIC_ACQUIRE)
                                 : 0ull;
        const uint64_t act = step_active() ? 1ull : 0ull;
        uint64_t z = base_key ^ ((gen + 1ull) * 0x9E3779B97F4A7C15ULL) ^ (act << 63);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z = z ^ (z >> 31);
        return z ? z : 1ull;
    }

    int declare(RadBuilder* b, Names& nm, const Geom& g, const RadBuildCtx* ctx,
                int64_t hc_streams) {
        *this = HcNpackShared{};
        if (!b || !ctx || g.n_embd <= 0 || g.max_tok <= 0 || hc_streams < 1) return RAD_OK;
        /* Only bf16 residual streams are supported by hc_npack_socket_inject in v1. */
        if (g.act_dtype != RAD_BF16) return RAD_OK;
        if (!rad_get_npack_runtime) return RAD_OK;

        const RadNpackRuntimeView* v = rad_get_npack_runtime(rad_build_slot(ctx));
        if (!v || v->magic != RAD_NPACK_RUNTIME_VIEW_MAGIC ||
            v->version != RAD_NPACK_RUNTIME_VIEW_VERSION) {
            return RAD_OK;
        }
        if ((int64_t)v->d_core != g.n_embd || (int64_t)v->n_hc != hc_streams ||
            v->d_ring == 0u || v->n_slots == 0u || v->n_slots > RAD_NPACK_MAX_SLOTS ||
            v->max_seqs == 0u || !v->seq_active) {
            std::fprintf(stderr, "radiance: npack: runtime view geometry mismatch "
                                 "(view d_core=%u hc=%u vs model n_embd=%lld hc=%lld)\n",
                         v->d_core, v->n_hc, (long long)g.n_embd, (long long)hc_streams);
            return RAD_E_INVAL;
        }

        rt         = v;
        d_core     = (int64_t)v->d_core;
        d_ring     = (int64_t)v->d_ring;
        hc         = (int64_t)v->n_hc;
        max_seqs   = (int64_t)v->max_seqs;
        max_probes = (int64_t)(v->max_probes > 0u ? v->max_probes : kRadNpackMaxProbes);
        w_dtype    = v->socket_weights_f32 ? RAD_F32 : RAD_BF16;

        const int64_t T = g.max_tok;

        /* Derived per-step control buffers (both RAD_I32 to satisfy BatchBuilder's derived ABI). */
        {
            RadBufDecl d{};
            d.dtype    = RAD_I32;
            d.rank     = 2;
            d.shape[0] = T;
            d.shape[1] = kRadNpackOnRowWords;
            d.kind     = RAD_BUF_DERIVED;
            d.domain   = RAD_DOMAIN_DEVICE;
            d.derive   = "npack_on_rows";
            b_on_rows  = rad_decl_buffer(b, nm.f("npack_on_rows"), &d);
            if (!b_on_rows) return RAD_E_INVAL;
        }
        {
            RadBufDecl d{};
            d.dtype    = RAD_I32;
            d.rank     = 2;
            d.shape[0] = T;
            d.shape[1] = max_probes * 2; /* [T, max_probes] u64 bit-packed into i32 pairs */
            d.kind     = RAD_BUF_DERIVED;
            d.domain   = RAD_DOMAIN_DEVICE;
            d.derive   = "npack_probe_keys";
            b_probes   = rad_decl_buffer(b, nm.f("npack_probe_keys"), &d);
            if (!b_probes) return RAD_E_INVAL;
        }

        /* Shared per-step scratch buffers reused across all 5 socket attachment slots. */
        b_q_bus    = decl_b(b, nm.f("npack_q_bus"),    RAD_F32, {T, d_ring});
        b_rms_hbar = decl_b(b, nm.f("npack_rms_hbar"), RAD_F32, {T});
        b_v_bus    = decl_b(b, nm.f("npack_v_bus"),    RAD_F32, {T, d_ring});
        b_v_active = decl_b(b, nm.f("npack_v_active"), RAD_I32, {T});
        if (!b_q_bus || !b_rms_hbar || !b_v_bus || !b_v_active) return RAD_E_INVAL;

        return RAD_OK;
    }
};

/* Per-layer Universal Ring Bus hook (active only on socket layers and/or CAST gate layers). */
struct HcNpackLayer {
    const HcNpackShared* shared     = nullptr;
    rad_buf              b_h        = 0;
    int32_t              slot_idx   = -1; /* index into rt->slots[], or -1 */
    int32_t              cast_idx   = -1; /* index into rt->cast_layers[], or -1 */
    rad_op               op_cast    = 0;
    rad_op               op_q       = 0;
    rad_op               op_bus     = 0;
    rad_op               op_inj     = 0;

    bool steered() const { return op_cast != 0 || op_q != 0; }
    bool active_this_step() const { return steered() && shared && shared->step_active(); }

    int declare(RadBuilder* b, const char* name, const Geom& g, int64_t layer,
                const HcNpackShared* sh, rad_buf stream) {
        *this = HcNpackLayer{};
        if (!b || !sh || !sh->on() || !stream) return RAD_OK;

        const RadNpackRuntimeView* rt = sh->rt;
        for (uint32_t ci = 0; ci < rt->n_cast_layers && ci < RAD_NPACK_MAX_CAST_LAYERS; ++ci) {
            if (rt->cast_layers[ci].layer_idx == (int32_t)layer) {
                cast_idx = (int32_t)ci;
                break;
            }
        }
        for (uint32_t si = 0; si < rt->n_slots && si < RAD_NPACK_MAX_SLOTS; ++si) {
            if (rt->slots[si].layer_idx == (int32_t)layer) {
                slot_idx = (int32_t)si;
                break;
            }
        }
        if (cast_idx < 0 && slot_idx < 0) return RAD_OK;

        shared = sh;
        b_h    = stream;

        if (cast_idx >= 0) {
            const RadNpackCastLayerView& cl = rt->cast_layers[(size_t)cast_idx];
            op_cast = rw(b, RAD_OP(b, "hc_npack_cast_gate",
                RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok),
                           RAD_INT("d_core", sh->d_core),
                           RAD_INT("hc", sh->hc),
                           RAD_INT("d_gate", (int64_t)cl.d_gate),
                           RAD_INT("n_gates", (int64_t)cl.n_gates),
                           RAD_INT("max_seqs", sh->max_seqs),
                           RAD_STR("dtype", g.dtype)),
                RAD_NOWEIGHTS),
                {b_h, sh->b_on_rows}, {});
            if (!op_cast) {
                std::fprintf(stderr, "radiance: %s: hc_npack_cast_gate resolves to no kernel\n", name);
                return RAD_E_INVAL;
            }
        }

        if (slot_idx >= 0) {
            op_q = rw(b, RAD_OP(b, "hc_npack_socket_q",
                RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok),
                           RAD_INT("d_core", sh->d_core),
                           RAD_INT("hc", sh->hc),
                           RAD_INT("d_ring", sh->d_ring),
                           RAD_INT("max_seqs", sh->max_seqs),
                           RAD_INT("normalize", 1),
                           RAD_STR("dtype", g.dtype)),
                RAD_NOWEIGHTS),
                {b_h, sh->b_on_rows}, {sh->b_q_bus, sh->b_rms_hbar});
            if (!op_q) {
                std::fprintf(stderr, "radiance: %s: hc_npack_socket_q resolves to no kernel\n", name);
                return RAD_E_INVAL;
            }

            op_bus = rw(b, RAD_OP(b, "hc_npack_bus_eval",
                RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok),
                           RAD_INT("d_ring", sh->d_ring),
                           RAD_INT("n_rings", (int64_t)kRadNpackMaxRings),
                           RAD_INT("max_probes", sh->max_probes),
                           RAD_INT("max_seqs", sh->max_seqs),
                           RAD_F64("bus_norm_cap", (double)rt->bus_norm_cap),
                           RAD_STR("dtype", g.dtype)),
                RAD_NOWEIGHTS),
                {sh->b_q_bus, sh->b_probes, sh->b_on_rows}, {sh->b_v_bus, sh->b_v_active});
            if (!op_bus) {
                std::fprintf(stderr, "radiance: %s: hc_npack_bus_eval resolves to no kernel\n", name);
                return RAD_E_INVAL;
            }

            op_inj = rw(b, RAD_OP(b, "hc_npack_socket_inject",
                RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok),
                           RAD_INT("d_core", sh->d_core),
                           RAD_INT("hc", sh->hc),
                           RAD_INT("d_ring", sh->d_ring),
                           RAD_INT("max_seqs", sh->max_seqs),
                           RAD_F64("norm_cap_rho", (double)rt->norm_cap_rho),
                           RAD_STR("dtype", g.dtype)),
                RAD_NOWEIGHTS),
                {b_h, sh->b_v_bus, sh->b_rms_hbar, sh->b_v_active, sh->b_on_rows}, {b_h});
            if (!op_inj) {
                std::fprintf(stderr, "radiance: %s: hc_npack_socket_inject resolves to no kernel\n", name);
                return RAD_E_INVAL;
            }
        }
        return RAD_OK;
    }

    void step(RadCtx* c, const RadBatch* batch, int64_t r0, int64_t rn) const {
        if (!active_this_step() || !batch || rn <= 0) return;
        if (batch->draft_pass != 0) return;
        const RadNpackRuntimeView* rt = shared->rt;

        const int64_t h_pitch = shared->hc * shared->d_core;
        const RadOperand op_h   = brow_slice(b_h, r0, rn, h_pitch);
        const RadOperand op_on  = brow_slice(shared->b_on_rows, r0, rn, kRadNpackOnRowWords);
        const RadOperand op_seq = praw(rt->seq_active, RAD_I32, shared->max_seqs);

        /* 1. Turn-level CAST router gate runs FIRST so same-layer Ring slots observe latched bits. */
        if (op_cast && cast_idx >= 0) {
            const RadNpackCastLayerView& cl = rt->cast_layers[(size_t)cast_idx];
            const RadOperand op_hcr = cl.hc_read ? praw(cl.hc_read, RAD_F32, shared->hc) : RAD_NONE;
            RAD_ISSUE_N(c, op_cast, rn,
                        op_h,
                        praw2(cl.v_gate, RAD_F32, (int64_t)cl.n_gates, (int64_t)cl.d_gate),
                        praw2(cl.mu_gate, RAD_F32, (int64_t)cl.n_gates, (int64_t)cl.d_gate),
                        praw2(cl.gate_params, RAD_I32, (int64_t)cl.n_gates, kRadNpackCastParamWords),
                        op_on,
                        op_seq,
                        op_hcr,
                        RAD_NONE);
        }

        /* 2. Universal Ring Bus socket_q -> bus_eval -> socket_inject. */
        if (op_q && slot_idx >= 0) {
            const RadNpackSlotView& sv = rt->slots[(size_t)slot_idx];
            const RadOperand op_qbus = brow_slice(shared->b_q_bus, r0, rn, shared->d_ring);
            const RadOperand op_rms  = brow_slice(shared->b_rms_hbar, r0, rn, 1);
            const RadOperand op_vbus = brow_slice(shared->b_v_bus, r0, rn, shared->d_ring);
            const RadOperand op_vact = brow_slice(shared->b_v_active, r0, rn, 1);

            RAD_ISSUE_N(c, op_q, rn,
                        op_h,
                        praw(sv.hc_read, RAD_F32, shared->hc),
                        praw(sv.mu_s, RAD_F32, shared->d_core),
                        praw2(sv.w_query_out, shared->w_dtype, shared->d_ring, shared->d_core),
                        op_on,
                        op_seq,
                        op_qbus,
                        op_rms);

            const auto* pk_base = static_cast<const uint64_t*>(rad_buf_ptr(c, shared->b_probes));
            const RadOperand op_pk = pk_base
                ? praw2(pk_base + r0 * shared->max_probes, RAD_I64, rn, shared->max_probes)
                : RAD_NONE;

            RAD_ISSUE_N(c, op_bus, rn,
                        op_qbus,
                        op_pk,
                        praw2(sv.ring_descs, RAD_I32, (int64_t)kRadNpackMaxRings,
                              kRadNpackRingDescWords),
                        op_on,
                        op_seq,
                        RAD_NONE, /* row_scales optional */
                        op_vbus,
                        op_vact);

            RAD_ISSUE_N(c, op_inj, rn,
                        op_h,
                        op_vbus,
                        op_rms,
                        op_vact,
                        praw2(sv.w_value_in, shared->w_dtype, shared->d_core, shared->d_ring),
                        praw(sv.stream_scale, RAD_F32, shared->hc),
                        op_on,
                        op_seq);
        }
    }
};

}  /* namespace arch */
}  /* namespace rad */
