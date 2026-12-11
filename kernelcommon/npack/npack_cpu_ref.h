/* OMNI-ONLY — DO NOT UPSTREAM: Radiance Omni npack v1 Universal Ring Bus Kernels. */
/* npack_cpu_ref.h -- Exact FP32-accumulated CPU reference implementations for npack v1 kernels.
 *
 * Matches qwen4_hats_v3/npack_v1/ring_bus_modules.py math-for-math:
 *   1. npack_socket_project_q : constrained hc_read pooling + RMSNorm(h_bar) - mu_s + W_query_out
 *   2. npack_bus_engram       : open-addressed u64 HT lookup + mean-normalized e_t + L2-normed
 *                               k_bus gate + hard-zero eng_eps early-exit -> delta_bus
 *   3. npack_bus_kvmem        : FP32 cosine scoring + eff_null_logit softmax + hard-zero kv_eps
 *                               early-exit skipping V_bus read -> delta_bus
 *   4. npack_bus_eval         : multi-ring stacking + fp16 row_scales + optional bus_norm_cap
 *   5. npack_socket_inject_v  : W_value_in * RMS(h_bar) + stream_scale + exact per-stream residual
 *                               norm cap ||delta_{s,c}||_2 <= rho * ||h_{s,c}||_2 + BF16 add
 *   6. npack_cast_gate        : zero-sync prefill-last cos(x - mu_gate, v_gate) >= tau_gate latch
 */
#pragma once

#include "npack_wire.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace rad {
namespace npack_ref {

/* Helper to read a scalar from BF16, F16, or F32 weight/activation arrays. */
enum class ElemDtype : uint32_t {
    BF16 = 0u,
    F16  = 1u,
    F32  = 2u,
};

static inline float load_elem(const void* base, size_t idx, ElemDtype dt) {
    if (dt == ElemDtype::BF16) {
        return rad_npack_bf16_to_f32(static_cast<const uint16_t*>(base)[idx]);
    }
    if (dt == ElemDtype::F16) {
        return rad_npack_f16_to_f32(static_cast<const uint16_t*>(base)[idx]);
    }
    return static_cast<const float*>(base)[idx];
}

static inline void store_bf16_add(uint16_t* dst, float delta_f32) {
    const uint16_t d_bf = rad_npack_f32_to_bf16(delta_f32);
    const float    sum  = rad_npack_bf16_to_f32(*dst) + rad_npack_bf16_to_f32(d_bf);
    *dst = rad_npack_f32_to_bf16(sum);
}

/* ------------------------------------------------------------------ 1. npack_socket_project_q */
static inline void npack_socket_project_q(
    const void* h, ElemDtype h_dt, size_t h_ld,
    const float* hc_read,
    const float* mu_s,
    const void* w_query_out, ElemDtype w_dt, size_t w_ld,
    const uint32_t* on_rows,
    const uint32_t* seq_active, uint32_t max_seqs,
    float* q_bus, size_t q_ld,
    float* rms_hbar,
    uint32_t M, uint32_t d_core, uint32_t hc, uint32_t d_ring,
    bool normalize_q = true) {
    if (M == 0u || d_core == 0u || hc == 0u || d_ring == 0u) return;

    float hc_w[kRadNpackMaxHc] = {};
    float abs_sum = 0.0f;
    for (uint32_t c = 0u; c < hc; ++c) abs_sum += std::fabs(hc_read[c]);
    const float inv_abs = 1.0f / (abs_sum > 1e-6f ? abs_sum : 1e-6f);
    for (uint32_t c = 0u; c < hc; ++c) hc_w[c] = hc_read[c] * inv_abs;

    std::vector<float> h_centered(d_core, 0.0f);

    for (uint32_t m = 0u; m < M; ++m) {
        float* q_row = q_bus + (size_t)m * q_ld;
        const uint32_t eff_mask = rad_npack_row_active_mask(on_rows, m, seq_active, max_seqs);
        if (eff_mask == 0u) {
            rms_hbar[m] = 0.0f;
            for (uint32_t j = 0u; j < d_ring; ++j) q_row[j] = 0.0f;
            continue;
        }

        const size_t h_base = (size_t)m * h_ld;
        float ss = 0.0f;
        for (uint32_t i = 0u; i < d_core; ++i) {
            float acc = 0.0f;
            for (uint32_t c = 0u; c < hc; ++c) {
                acc += hc_w[c] * load_elem(h, h_base + (size_t)c * d_core + i, h_dt);
            }
            h_centered[i] = acc;
            ss += acc * acc;
        }
        const float rms = std::sqrt(ss / (float)d_core + 1e-6f);
        rms_hbar[m] = rms;
        const float inv_rms = 1.0f / rms;
        for (uint32_t i = 0u; i < d_core; ++i) {
            h_centered[i] = h_centered[i] * inv_rms - mu_s[i];
        }

        float q_ss = 0.0f;
        for (uint32_t j = 0u; j < d_ring; ++j) {
            const size_t w_base = (size_t)j * w_ld;
            float dot = 0.0f;
            for (uint32_t i = 0u; i < d_core; ++i) {
                dot += load_elem(w_query_out, w_base + i, w_dt) * h_centered[i];
            }
            q_row[j] = dot;
            q_ss += dot * dot;
        }

        if (normalize_q) {
            const float q_norm = std::sqrt(q_ss);
            const float inv_qn = 1.0f / (q_norm > 1e-6f ? q_norm : 1e-6f);
            for (uint32_t j = 0u; j < d_ring; ++j) q_row[j] *= inv_qn;
        }
    }
}

/* ------------------------------------------------------------------ 2. npack_bus_engram */
/* Evaluates one ring's Pillar 2 Engram for a single active row `q_unit[d_ring]` and accumulates
 * `scale * alpha_eff * (W_v_bus @ e_t)` into `delta_bus[d_ring]`.
 * Returns true iff Engram fired with a strictly non-zero gate (alpha_eff > 0 and K >= 1). */
static inline bool npack_bus_engram_row(
    const float* q_unit, uint32_t d_ring,
    const uint64_t* probe_row, uint32_t max_probes,
    const RadNpackRingSlotDesc& ring,
    float ring_scale,
    float* delta_bus) {
    if ((ring.flags & kRadNpackRingHasEngram) == 0u) return false;
    if (!(ring_scale > 0.0f) || !std::isfinite(ring_scale)) return false;
    if (!probe_row || max_probes == 0u || ring.eng_d_e == 0u || ring.eng_n_active == 0u) return false;
    if (!ring.eng_active_table || !ring.eng_w_k_bus || !ring.eng_w_v_bus) return false;

    uint32_t max_hits = ring.eng_max_hits;
    if (max_hits == 0u || max_hits > kRadNpackMaxHits) max_hits = kRadNpackMaxHits;

    const bool direct_slots = (ring.flags & kRadNpackRingDirectSlots) != 0u;
    const auto* ht_keys  = reinterpret_cast<const uint64_t*>((uintptr_t)ring.eng_ht_keys);
    const auto* ht_slots = reinterpret_cast<const int32_t*>((uintptr_t)ring.eng_ht_slots);

    int32_t hits[kRadNpackMaxHits] = {};
    uint32_t n_hits = 0u;
    const uint32_t scan_p = max_probes < kRadNpackMaxProbes ? max_probes : kRadNpackMaxProbes;
    for (uint32_t p = 0u; p < scan_p && n_hits < max_hits; ++p) {
        const uint64_t key = probe_row[p];
        if (key == 0ull) continue;
        int32_t slot = 0;
        if (direct_slots) {
            if (key <= (uint64_t)ring.eng_n_active) slot = (int32_t)key;
        } else {
            slot = rad_npack_ht_probe(ht_keys, ht_slots, ring.eng_ht_cap, ring.eng_n_active, key);
        }
        if (slot <= 0) continue;
        bool dup = false;
        for (uint32_t h = 0u; h < n_hits; ++h) {
            if (hits[h] == slot) { dup = true; break; }
        }
        if (!dup) hits[n_hits++] = slot;
    }

    if (n_hits == 0u) return false;

    const ElemDtype w_dt =
        (ring.flags & kRadNpackRingWeightsF32) != 0u ? ElemDtype::F32 : ElemDtype::BF16;
    const void* act_tab = reinterpret_cast<const void*>((uintptr_t)ring.eng_active_table);
    const float* idf    = reinterpret_cast<const float*>((uintptr_t)ring.eng_inv_freq);
    const void* w_k     = reinterpret_cast<const void*>((uintptr_t)ring.eng_w_k_bus);
    const void* w_v     = reinterpret_cast<const void*>((uintptr_t)ring.eng_w_v_bus);
    const uint32_t d_e  = ring.eng_d_e;

    /* Mean-normalized multi-hit embedding e_t[d_e] (matching _lookup_table_mean_scatter_free). */
    std::vector<float> e_t(d_e, 0.0f);
    const float inv_hits = 1.0f / (float)n_hits;
    for (uint32_t h = 0u; h < n_hits; ++h) {
        const uint32_t s = (uint32_t)hits[h];
        const float sw = idf ? idf[s] : 1.0f;
        const size_t row_off = (size_t)(s - 1u) * d_e;
        for (uint32_t k = 0u; k < d_e; ++k) {
            e_t[k] += load_elem(act_tab, row_off + k, w_dt) * sw;
        }
    }
    for (uint32_t k = 0u; k < d_e; ++k) e_t[k] *= inv_hits;

    /* k_raw = W_k_bus @ e_t, k_bus = F.normalize(k_raw, eps=1e-6), cos = dot(q_unit, k_bus). */
    float k_ss = 0.0f;
    float qk_dot = 0.0f;
    for (uint32_t j = 0u; j < d_ring; ++j) {
        const size_t row_off = (size_t)j * d_e;
        float kr = 0.0f;
        for (uint32_t k = 0u; k < d_e; ++k) {
            kr += load_elem(w_k, row_off + k, w_dt) * e_t[k];
        }
        k_ss += kr * kr;
        qk_dot += q_unit[j] * kr;
    }
    const float k_norm = std::sqrt(k_ss);
    const float cos_sim = qk_dot / (k_norm > 1e-6f ? k_norm : 1e-6f);

    float s_g = ring.eng_s_gate;
    if (s_g < 1.0f) s_g = 1.0f;
    if (s_g > 32.0f) s_g = 32.0f;
    const float logit = s_g * cos_sim + ring.eng_b_gate;
    const float alpha = 1.0f / (1.0f + std::exp(-logit));

    float alpha_eff = alpha;
    if (ring.eng_eps > 0.0f) {
        const float eps = ring.eng_eps < (1.0f - 1e-6f) ? ring.eng_eps : (1.0f - 1e-6f);
        if (alpha <= eps) return false; /* Hard-zero early exit: skips W_v_bus read! */
        alpha_eff = (alpha - eps) / (1.0f - eps);
    }
    if (!(alpha_eff > 0.0f) || !std::isfinite(alpha_eff)) return false;

    const float mult = ring_scale * alpha_eff;
    for (uint32_t j = 0u; j < d_ring; ++j) {
        const size_t row_off = (size_t)j * d_e;
        float vr = 0.0f;
        for (uint32_t k = 0u; k < d_e; ++k) {
            vr += load_elem(w_v, row_off + k, w_dt) * e_t[k];
        }
        delta_bus[j] += mult * vr;
    }
    return true;
}

/* Batch helper for direct unit tests of Pillar 2 Engram alone. */
static inline void npack_bus_engram(
    const float* q_bus, size_t q_ld,
    const uint64_t* probe_keys, size_t p_ld, uint32_t max_probes,
    const RadNpackRingSlotDesc& ring,
    float* delta_bus, size_t d_ld,
    uint32_t* active_out,
    uint32_t M, uint32_t d_ring,
    float ring_scale = 1.0f) {
    std::vector<float> q_u(d_ring, 0.0f);
    for (uint32_t m = 0u; m < M; ++m) {
        const float* qr = q_bus + (size_t)m * q_ld;
        float qs = 0.0f;
        for (uint32_t j = 0u; j < d_ring; ++j) qs += qr[j] * qr[j];
        const float qn = std::sqrt(qs);
        const float inv_qn = 1.0f / (qn > 1e-6f ? qn : 1e-6f);
        for (uint32_t j = 0u; j < d_ring; ++j) q_u[j] = qr[j] * inv_qn;

        const uint64_t* pr = probe_keys ? (probe_keys + (size_t)m * p_ld) : nullptr;
        const bool fired = npack_bus_engram_row(q_u.data(), d_ring, pr, max_probes,
                                                ring, ring_scale, delta_bus + (size_t)m * d_ld);
        if (active_out) active_out[m] = fired ? 1u : 0u;
    }
}

/* ------------------------------------------------------------------ 3. npack_bus_kvmem */
/* Evaluates one ring's Pillar 3 KVMem for a single active row `q_unit[d_ring]` and accumulates
 * `scale * gate_mult * sum_m(p_m * V_bus[m])` into `delta_bus[d_ring]`.
 * Early-exits BEFORE reading `V_bus` when `1 - p_null <= kv_eps`. */
static inline bool npack_bus_kvmem_row(
    const float* q_unit, uint32_t d_ring,
    const RadNpackRingSlotDesc& ring,
    float ring_scale,
    float* delta_bus) {
    if ((ring.flags & kRadNpackRingHasKvmem) == 0u) return false;
    if (!(ring_scale > 0.0f) || !std::isfinite(ring_scale)) return false;
    if (ring.kv_num_slots == 0u || !ring.kv_keys || !ring.kv_values) return false;

    const ElemDtype w_dt =
        (ring.flags & kRadNpackRingWeightsF32) != 0u ? ElemDtype::F32 : ElemDtype::BF16;
    const void* keys   = reinterpret_cast<const void*>((uintptr_t)ring.kv_keys);
    const void* values = reinterpret_cast<const void*>((uintptr_t)ring.kv_values);
    const uint32_t M_kv = ring.kv_num_slots;

    std::vector<float> logits(M_kv, 0.0f);
    float max_l = ring.kv_eff_null_logit;
    for (uint32_t s = 0u; s < M_kv; ++s) {
        const size_t row_off = (size_t)s * d_ring;
        float dot = 0.0f;
        float ks  = 0.0f;
        for (uint32_t j = 0u; j < d_ring; ++j) {
            const float kv = load_elem(keys, row_off + j, w_dt);
            dot += q_unit[j] * kv;
            ks  += kv * kv;
        }
        const float kn = std::sqrt(ks);
        const float lg = (dot / (kn > 1e-6f ? kn : 1e-6f)) * ring.kv_eff_scale;
        logits[s] = lg;
        if (lg > max_l) max_l = lg;
    }

    const float e_null = std::exp(ring.kv_eff_null_logit - max_l);
    float sum_e = e_null;
    for (uint32_t s = 0u; s < M_kv; ++s) {
        const float e = std::exp(logits[s] - max_l);
        logits[s] = e;
        sum_e += e;
    }
    if (!(sum_e > 0.0f) || !std::isfinite(sum_e)) return false;

    const float inv_sum  = 1.0f / sum_e;
    const float p_null   = e_null * inv_sum;
    const float non_null = 1.0f - p_null;

    float gate_mult = 1.0f;
    if (ring.kv_eps > 0.0f) {
        const float eps = ring.kv_eps < (1.0f - 1e-6f) ? ring.kv_eps : (1.0f - 1e-6f);
        if (non_null <= eps) return false; /* Hard-zero early exit: skips V_bus read! */
        const float eff_active = (non_null - eps) / (1.0f - eps);
        gate_mult = eff_active / (non_null > 1e-8f ? non_null : 1e-8f);
    }
    if (!(gate_mult > 0.0f) || !std::isfinite(gate_mult)) return false;

    const float weight_scale = ring_scale * gate_mult * inv_sum;
    for (uint32_t s = 0u; s < M_kv; ++s) {
        const float w = logits[s] * weight_scale;
        const size_t row_off = (size_t)s * d_ring;
        for (uint32_t j = 0u; j < d_ring; ++j) {
            delta_bus[j] += w * load_elem(values, row_off + j, w_dt);
        }
    }
    return true;
}

/* Batch helper for direct unit tests of Pillar 3 KVMem alone. */
static inline void npack_bus_kvmem(
    const float* q_bus, size_t q_ld,
    const RadNpackRingSlotDesc& ring,
    float* delta_bus, size_t d_ld,
    uint32_t* active_out,
    uint32_t M, uint32_t d_ring,
    float ring_scale = 1.0f) {
    std::vector<float> q_u(d_ring, 0.0f);
    for (uint32_t m = 0u; m < M; ++m) {
        const float* qr = q_bus + (size_t)m * q_ld;
        float qs = 0.0f;
        for (uint32_t j = 0u; j < d_ring; ++j) qs += qr[j] * qr[j];
        const float qn = std::sqrt(qs);
        const float inv_qn = 1.0f / (qn > 1e-6f ? qn : 1e-6f);
        for (uint32_t j = 0u; j < d_ring; ++j) q_u[j] = qr[j] * inv_qn;

        const bool fired = npack_bus_kvmem_row(q_u.data(), d_ring, ring, ring_scale,
                                               delta_bus + (size_t)m * d_ld);
        if (active_out) active_out[m] = fired ? 1u : 0u;
    }
}

/* ------------------------------------------------------------------ 4. npack_bus_eval */
static inline void npack_bus_eval(
    const float* q_bus, size_t q_ld,
    const uint64_t* probe_keys, size_t p_ld, uint32_t max_probes,
    const RadNpackRingSlotDesc* ring_descs, uint32_t n_rings,
    const uint32_t* on_rows,
    const uint32_t* seq_active, uint32_t max_seqs,
    const uint16_t* row_scales_f16, /* optional [max_seqs, 16] f16 */
    float* v_bus, size_t v_ld,
    uint32_t* v_active,
    uint32_t M, uint32_t d_ring,
    float bus_norm_cap = 0.0f) {
    if (M == 0u || d_ring == 0u) return;
    if (n_rings > kRadNpackMaxRings) n_rings = kRadNpackMaxRings;

    std::vector<float> q_u(d_ring, 0.0f);

    for (uint32_t m = 0u; m < M; ++m) {
        float* v_row = v_bus + (size_t)m * v_ld;
        for (uint32_t j = 0u; j < d_ring; ++j) v_row[j] = 0.0f;

        const uint32_t eff_mask = rad_npack_eff_mask(on_rows, m, seq_active, max_seqs, n_rings);
        if (eff_mask == 0u) {
            v_active[m] = 0u;
            continue;
        }

        const float* qr = q_bus + (size_t)m * q_ld;
        float qs = 0.0f;
        for (uint32_t j = 0u; j < d_ring; ++j) qs += qr[j] * qr[j];
        const float qn = std::sqrt(qs);
        const float inv_qn = 1.0f / (qn > 1e-6f ? qn : 1e-6f);
        for (uint32_t j = 0u; j < d_ring; ++j) q_u[j] = qr[j] * inv_qn;

        const uint32_t seq_slot = rad_npack_on_seq_slot(on_rows[(size_t)m * 2u + 1u]);
        const uint64_t* pr = (probe_keys && max_probes > 0u)
                                 ? (probe_keys + (size_t)m * p_ld) : nullptr;

        bool any_fired = false;
        for (uint32_t r = 0u; r < n_rings; ++r) {
            if (((eff_mask >> r) & 1u) == 0u) continue;
            const RadNpackRingSlotDesc& ring = ring_descs[r];
            float r_scale = ring.ring_weight;
            if (row_scales_f16 && seq_slot < max_seqs) {
                r_scale *= rad_npack_f16_to_f32(row_scales_f16[(size_t)seq_slot * kRadNpackMaxRings + r]);
            }
            if (!(r_scale > 0.0f) || !std::isfinite(r_scale)) continue;

            if (npack_bus_engram_row(q_u.data(), d_ring, pr, max_probes, ring, r_scale, v_row))
                any_fired = true;
            if (npack_bus_kvmem_row(q_u.data(), d_ring, ring, r_scale, v_row))
                any_fired = true;
        }

        if (!any_fired) {
            v_active[m] = 0u;
            continue;
        }

        float v_ss = 0.0f;
        for (uint32_t j = 0u; j < d_ring; ++j) v_ss += v_row[j] * v_row[j];
        if (!(v_ss > 0.0f) || !std::isfinite(v_ss)) {
            for (uint32_t j = 0u; j < d_ring; ++j) v_row[j] = 0.0f;
            v_active[m] = 0u;
            continue;
        }

        if (bus_norm_cap > 0.0f && std::isfinite(bus_norm_cap)) {
            const float v_norm = std::sqrt(v_ss);
            if (v_norm > bus_norm_cap) {
                const float sc = bus_norm_cap / v_norm;
                for (uint32_t j = 0u; j < d_ring; ++j) v_row[j] *= sc;
            }
        }
        v_active[m] = 1u;
    }
}

/* ------------------------------------------------------------------ 5. npack_socket_inject_v */
static inline void npack_socket_inject_v(
    uint16_t* h_bf16, size_t h_ld,
    const float* v_bus, size_t v_ld,
    const float* rms_hbar,
    const uint32_t* v_active,
    const void* w_value_in, ElemDtype w_dt, size_t w_ld,
    const float* stream_scale,
    const uint32_t* on_rows,
    const uint32_t* seq_active, uint32_t max_seqs,
    uint32_t M, uint32_t d_core, uint32_t hc, uint32_t d_ring,
    float norm_cap_rho) {
    if (M == 0u || d_core == 0u || hc == 0u || d_ring == 0u) return;

    std::vector<float> delta_core(d_core, 0.0f);

    for (uint32_t m = 0u; m < M; ++m) {
        /* Exact 0.000000 bit-identical skip when inactive or silent! */
        if (v_active && v_active[m] == 0u) continue;
        const uint32_t eff_mask = rad_npack_row_active_mask(on_rows, m, seq_active, max_seqs);
        if (eff_mask == 0u) continue;

        const float rms = rms_hbar[m];
        if (!(rms > 0.0f) || !std::isfinite(rms)) continue;

        const float* vr = v_bus + (size_t)m * v_ld;
        float d_ss = 0.0f;
        for (uint32_t i = 0u; i < d_core; ++i) {
            const size_t w_base = (size_t)i * w_ld;
            float dot = 0.0f;
            for (uint32_t j = 0u; j < d_ring; ++j) {
                dot += load_elem(w_value_in, w_base + j, w_dt) * vr[j];
            }
            const float d = dot * rms;
            delta_core[i] = d;
            d_ss += d * d;
        }
        if (!(d_ss > 0.0f) || !std::isfinite(d_ss)) continue;
        const float d_core_norm = std::sqrt(d_ss);

        uint16_t* h_row = h_bf16 + (size_t)m * h_ld;
        for (uint32_t c = 0u; c < hc; ++c) {
            const float ss_c = stream_scale[c];
            if (ss_c == 0.0f || !std::isfinite(ss_c)) continue;

            uint16_t* hs = h_row + (size_t)c * d_core;
            float h_ss = 0.0f;
            for (uint32_t i = 0u; i < d_core; ++i) {
                const float hv = rad_npack_bf16_to_f32(hs[i]);
                h_ss += hv * hv;
            }
            const float h_norm = std::sqrt(h_ss);
            const float d_stream_norm = std::fabs(ss_c) * d_core_norm;
            const float denom = d_stream_norm > 1e-6f ? d_stream_norm : 1e-6f;
            float cap_scale = (norm_cap_rho * h_norm) / denom;
            if (cap_scale > 1.0f) cap_scale = 1.0f;
            if (!(cap_scale > 0.0f) || !std::isfinite(cap_scale)) continue;

            const float eff_s = ss_c * cap_scale;
            for (uint32_t i = 0u; i < d_core; ++i) {
                store_bf16_add(&hs[i], delta_core[i] * eff_s);
            }
        }
    }
}

/* ------------------------------------------------------------------ 6. npack_cast_gate */
static inline void npack_cast_gate(
    const void* h, ElemDtype h_dt, size_t h_ld,
    const float* v_gate, size_t v_ld,
    const float* mu_gate, size_t mu_ld,
    const RadNpackCastGateParam* gate_params, uint32_t n_gates,
    const uint32_t* on_rows,
    uint32_t* seq_active, uint32_t max_seqs,
    const float* hc_read_opt, /* optional [hc] f32; nullptr = uniform mean 1/hc */
    float* scores_out, size_t sc_ld, /* optional [M, n_gates] f32 */
    uint32_t M, uint32_t d_core, uint32_t hc, uint32_t d_gate) {
    if (M == 0u || d_core == 0u || hc == 0u || d_gate == 0u || n_gates == 0u) return;

    const bool full_stream = (d_gate == hc * d_core);
    const bool pooled      = (!full_stream && d_gate == d_core);
    if (!full_stream && !pooled) return;

    float hc_w[kRadNpackMaxHc] = {};
    if (pooled) {
        if (hc_read_opt) {
            float abs_sum = 0.0f;
            for (uint32_t c = 0u; c < hc; ++c) abs_sum += std::fabs(hc_read_opt[c]);
            const float inv = 1.0f / (abs_sum > 1e-6f ? abs_sum : 1e-6f);
            for (uint32_t c = 0u; c < hc; ++c) hc_w[c] = hc_read_opt[c] * inv;
        } else {
            const float inv = 1.0f / (float)hc;
            for (uint32_t c = 0u; c < hc; ++c) hc_w[c] = inv;
        }
    }

    std::vector<float> x(d_gate, 0.0f);

    for (uint32_t m = 0u; m < M; ++m) {
        const uint32_t w1       = on_rows[(size_t)m * 2u + 1u];
        const uint32_t phase    = rad_npack_on_phase(w1);
        const uint32_t seq_slot = rad_npack_on_seq_slot(w1);

        if ((phase & kRadNpackPhasePrefillLast) == 0u || seq_slot >= max_seqs) {
            if (scores_out) {
                for (uint32_t g = 0u; g < n_gates; ++g) scores_out[(size_t)m * sc_ld + g] = 0.0f;
            }
            continue;
        }

        const size_t h_base = (size_t)m * h_ld;
        if (full_stream) {
            for (uint32_t i = 0u; i < d_gate; ++i) x[i] = load_elem(h, h_base + i, h_dt);
        } else {
            for (uint32_t i = 0u; i < d_core; ++i) {
                float acc = 0.0f;
                for (uint32_t c = 0u; c < hc; ++c) {
                    acc += hc_w[c] * load_elem(h, h_base + (size_t)c * d_core + i, h_dt);
                }
                x[i] = acc;
            }
        }

        uint32_t eval_bits = 0u;
        uint32_t pass_bits = 0u;
        bool clear_other = false;

        for (uint32_t g = 0u; g < n_gates; ++g) {
            const RadNpackCastGateParam& gp = gate_params[g];
            if ((gp.flags & kRadNpackCastFlagClearOther) != 0u) clear_other = true;
            const float* vg = v_gate + (size_t)g * v_ld;
            const float* mg = mu_gate + (size_t)g * mu_ld;

            float dot = 0.0f, c_ss = 0.0f, v_ss = 0.0f;
            for (uint32_t i = 0u; i < d_gate; ++i) {
                const float ci = x[i] - mg[i];
                const float vi = vg[i];
                dot  += ci * vi;
                c_ss += ci * ci;
                v_ss += vi * vi;
            }
            const float c_norm = std::sqrt(c_ss);
            const float v_norm = std::sqrt(v_ss);
            const float denom =
                (c_norm > 1e-8f ? c_norm : 1e-8f) * (v_norm > 1e-8f ? v_norm : 1e-8f);
            const float cos_val = dot / denom;
            if (scores_out) scores_out[(size_t)m * sc_ld + g] = cos_val;

            if (gp.ring_bit < kRadNpackMaxRings) {
                const uint32_t bit = 1u << gp.ring_bit;
                eval_bits |= bit;
                if (std::isfinite(cos_val) && std::isfinite(gp.tau_gate) &&
                    cos_val >= gp.tau_gate) {
                    pass_bits |= bit;
                }
            }
        }

        if (clear_other) {
            seq_active[seq_slot] = pass_bits;
        } else {
            seq_active[seq_slot] = (seq_active[seq_slot] & ~eval_bits) | pass_bits;
        }
    }
}

}  /* namespace npack_ref */
}  /* namespace rad */
