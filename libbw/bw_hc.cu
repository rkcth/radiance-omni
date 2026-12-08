/* bw_hc.cu -- HATS / CAST v3+ & Code-000 CUDA kernels for NVIDIA Blackwell sm_120:
 *   - hc_project         (control vector projection/add + dual per-stream layout + conditional probe)
 *   - hc_cast_route      (ridge router + full-stream router + OOD whitening modes 0/1/2 + top-2)
 *   - hc_cast_add        (phase-gated steering + modes 0..4 incl. expert_target_cos + token gates)
 *   - hc_token_gate_eval (commit-only read-only Leaky-PID + Code-000 soft-ramp token_gates)
 *
 * Fixes all P0 & P1 review findings:
 *   - WAR-safe block_sum_f64 from bw_common.cuh (no shared-memory race / deadlock).
 *   - Exact TensorView rowoff/laststride/offlin addressing.
 *   - Reads gate_tbl[0] ON DEVICE in bw_hc_cast_add_kernel (never injects inactive slots).
 *   - Zeroes u_out[r * n_gates + k] for ALL (r, k) in Pass 1 (no stale garbage for slot >= max_slots).
 *   - Uses llround() instead of llrint() to match libref/ref_hc.cpp on .5 ties.
 *   - Deterministic last-row-wins rule when multiple rows map to the same slot in hc_cast_route.
 *   - 64-bit (-static_cast<int64_t>(sw) - 1) offset math + strict ood_rank/ood_whiten/numel checks.
 */
#include "bw_common.cuh"

#include <cmath>

namespace {

__device__ __forceinline__ int32_t bw_f32_as_i32(float f) {
    return static_cast<int32_t>(__float_as_int(f));
}
__device__ __forceinline__ float bw_i32_as_f32(int32_t i) {
    return __int_as_float(i);
}

/* ================================================================== hc_project */

template <int kThreads>
__global__ void bw_hc_project_cond_probe_kernel(const void* h, bw::TensorView hv_t,
                                                const void* cond_on, bw::TensorView conv,
                                                const float* ctbl, void* cond_state,
                                                int64_t rows, int64_t n, int64_t hc,
                                                int64_t layer_idx, int64_t cond_slots,
                                                int64_t cond_stride) {
    const int64_t r = static_cast<int64_t>(blockIdx.x);
    if (r >= rows) return;
    const int32_t cflag = static_cast<int32_t>(bw::ld_int(conv.dtype, cond_on, bw::offlin(conv, r)));
    if ((cflag & 0xF) != 2) return;
    const int64_t slot = (cflag >> 16) & 0xFF;
    const int64_t card = (cflag >> 8) & 0xFF;
    if (slot < 0 || slot >= cond_slots || card < 0 || card >= 256) return;

    const float* rec = ctbl + slot * cond_stride;
    const int32_t clayer = bw_f32_as_i32(rec[0]);
    if (clayer < 1) return;

    const uint32_t ew  = static_cast<uint32_t>(bw_f32_as_i32(rec[4]));
    const bool  ext_ok = ((ew & 0xFFFFFF00u) == 0x524B3200u);
    int64_t probe2_off = 0;
    if (ext_ok && ((ew & 0x2u) != 0u)) {
        const uint64_t p2lo = static_cast<uint32_t>(bw_f32_as_i32(rec[10]));
        const uint64_t p2hi = static_cast<uint32_t>(bw_f32_as_i32(rec[11]));
        probe2_off = static_cast<int64_t>((p2hi << 32) | p2lo);
    }
    const int64_t p2_min = cond_slots * cond_stride + 512ll * cond_slots;
    const bool  has_probe2 = (probe2_off >= p2_min && (probe2_off & 15ll) == 0 &&
                              probe2_off <= INT64_MAX - 2 * n);
    int32_t clayer2 = clayer;
    if (has_probe2) {
        const int32_t raw_l2 = bw_f32_as_i32(rec[12]);
        if (raw_l2 >= 1) clayer2 = raw_l2;
    }
    const bool hit1 = (static_cast<int64_t>(clayer) == layer_idx);
    const bool hit2 = has_probe2 && (static_cast<int64_t>(clayer2) == layer_idx);
    if (!hit1 && !hit2) return;

    const float tau    = rec[1];
    const bool  invert = bw_f32_as_i32(rec[2]) != 0;
    const bool  has_mu = bw_f32_as_i32(rec[3]) != 0;
    const float* chat  = rec + 16;
    const float* mu    = rec + 16 + n;
    const float inv_hc = 1.0f / static_cast<float>(hc);
    const int64_t hn   = hc * n;
    const int64_t hb   = bw::rowoff(hv_t, r, hn);
    const int64_t hs   = bw::laststride(hv_t);

    if (!(hit1 && hit2)) {
        const float* p_chat   = hit1 ? chat : (ctbl + probe2_off);
        const float* p_mu     = p_chat + n;
        const bool   p_has_mu = hit1 ? has_mu : ((ew & 0x8u) != 0u);
        const float  p_tau    = hit1 ? tau : rec[5];
        const bool   p_inv    = hit1 ? invert : ((ew & 0x4u) != 0u);
        const bool   is_late  = has_probe2 && (hit1 ? (clayer > clayer2) : (clayer2 > clayer));
        double dot = 0.0, ss = 0.0;
        for (int64_t j = threadIdx.x; j < n; j += kThreads) {
            float hsum = 0.0f;
            for (int64_t c = 0; c < hc; ++c) hsum += bw::ld_dt(hv_t.dtype, h, hb + (c * n + j) * hs);
            const float d = hsum * inv_hc - (p_has_mu ? p_mu[j] : 0.0f);
            dot += static_cast<double>(d) * static_cast<double>(p_chat[j]);
            ss  += static_cast<double>(d) * static_cast<double>(d);
        }
        dot = bw::block_sum_f64<kThreads>(dot);
        ss  = bw::block_sum_f64<kThreads>(ss);

        if (threadIdx.x == 0) {
            const float score = static_cast<float>(dot / sqrt(ss + 1e-12));
            const bool  act   = p_inv ? (score <= p_tau) : (score >= p_tau);
            const size_t idx  = static_cast<size_t>(card * cond_slots + slot);
            int32_t* cact_p = static_cast<int32_t*>(cond_state);
            float*   csc_p  = static_cast<float*>(cond_state) + static_cast<size_t>(256 * cond_slots);
            if (!is_late) {
                cact_p[idx] = act ? 1 : 0;
                csc_p[idx]  = score;
            } else {
                const float   early_tau = hit1 ? rec[5] : tau;
                const bool    early_inv = hit1 ? ((ew & 0x4u) != 0u) : invert;
                const int32_t prev_act  = cact_p[idx];
                const float   prev_sc   = csc_p[idx];
                const float   m_early   = early_inv ? (early_tau - prev_sc) : (prev_sc - early_tau);
                const float   m_late    = p_inv     ? (p_tau     - score)   : (score   - p_tau);
                cact_p[idx] = (prev_act != 0 || act) ? 1 : 0;
                csc_p[idx]  = (m_late > m_early || (m_early != m_early)) ? score : prev_sc;
            }
        }
        return;
    }

    const float tau2    = rec[5];
    const bool  invert2 = (ew & 0x4u) != 0u;
    const bool  has_mu2 = (ew & 0x8u) != 0u;
    const float* chat2  = ctbl + probe2_off;
    const float* mu2    = chat2 + n;
    const bool share_ss = (!has_mu && !has_mu2);
    double dot1 = 0.0, ss1 = 0.0, dot2 = 0.0, ss2 = 0.0;
    for (int64_t j = threadIdx.x; j < n; j += kThreads) {
        float hsum = 0.0f;
        for (int64_t c = 0; c < hc; ++c) hsum += bw::ld_dt(hv_t.dtype, h, hb + (c * n + j) * hs);
        const float hbar = hsum * inv_hc;
        const float d1 = hbar - (has_mu ? mu[j] : 0.0f);
        dot1 += static_cast<double>(d1) * static_cast<double>(chat[j]);
        ss1  += static_cast<double>(d1) * static_cast<double>(d1);
        const float d2 = has_mu2 ? (hbar - mu2[j]) : hbar;
        dot2 += static_cast<double>(d2) * static_cast<double>(chat2[j]);
        if (!share_ss) ss2 += static_cast<double>(d2) * static_cast<double>(d2);
    }
    dot1 = bw::block_sum_f64<kThreads>(dot1);
    ss1  = bw::block_sum_f64<kThreads>(ss1);
    dot2 = bw::block_sum_f64<kThreads>(dot2);
    ss2  = share_ss ? ss1 : bw::block_sum_f64<kThreads>(ss2);

    if (threadIdx.x == 0) {
        const float score1 = static_cast<float>(dot1 / sqrt(ss1 + 1e-12));
        const float score2 = static_cast<float>(dot2 / sqrt(ss2 + 1e-12));
        const bool  act1   = invert  ? (score1 <= tau)  : (score1 >= tau);
        const bool  act2   = invert2 ? (score2 <= tau2) : (score2 >= tau2);
        const float m1     = invert  ? (tau - score1)   : (score1 - tau);
        const float m2     = invert2 ? (tau2 - score2)  : (score2 - tau2);
        const size_t idx   = static_cast<size_t>(card * cond_slots + slot);
        int32_t* cact_p = static_cast<int32_t*>(cond_state);
        float*   csc_p  = static_cast<float*>(cond_state) + static_cast<size_t>(256 * cond_slots);
        cact_p[idx] = (act1 || act2) ? 1 : 0;
        csc_p[idx]  = (m2 > m1) ? score2 : score1;
    }
}

template <int kThreads>
__global__ void bw_hc_project_apply_kernel(void* h, bw::TensorView hv_t,
                                           const float* v, const void* on, bw::TensorView onv,
                                           const void* cond_on, bw::TensorView conv,
                                           const float* ctbl, const int32_t* cact_p,
                                           int64_t rows, int64_t n, int64_t hc,
                                           int64_t vstride, float scale,
                                           int has_cond, int64_t layer_idx,
                                           int64_t cond_slots, int64_t cond_stride) {
    const int64_t k = static_cast<int64_t>(blockIdx.x);
    if (k >= rows * hc) return;
    const int64_t r = k / hc;
    const int64_t c = k % hc;
    const int64_t sw = bw::ld_int(onv.dtype, on, bw::offlin(onv, r));
    if (sw == 0) return;

    int64_t rslot = -1;
    if (has_cond) {
        const int32_t cflag = static_cast<int32_t>(bw::ld_int(conv.dtype, cond_on, bw::offlin(conv, r)));
        if (cflag != 0) {
            const int ph = cflag & 0xF;
            const int64_t slot = (cflag >> 16) & 0xFF;
            const int64_t card = (cflag >> 8) & 0xFF;
            if (slot < 0 || slot >= cond_slots || card < 0 || card >= 256 || ph == 1) return;
            if (ph == 2) {
                const float* rec = ctbl + slot * cond_stride;
                const int32_t clayer = bw_f32_as_i32(rec[0]);
                if (clayer < 1) return;
                int32_t early_layer = clayer;
                const uint32_t ew = static_cast<uint32_t>(bw_f32_as_i32(rec[4]));
                if ((ew & 0xFFFFFF00u) == 0x524B3200u && (ew & 0x2u) != 0u) {
                    const uint64_t p2lo = static_cast<uint32_t>(bw_f32_as_i32(rec[10]));
                    const uint64_t p2hi = static_cast<uint32_t>(bw_f32_as_i32(rec[11]));
                    const int64_t p2off = static_cast<int64_t>((p2hi << 32) | p2lo);
                    const int64_t p2_min = cond_slots * cond_stride + 512ll * cond_slots;
                    if (p2off >= p2_min && (p2off & 15ll) == 0 && p2off <= INT64_MAX - 2 * n) {
                        const int32_t clayer2 = bw_f32_as_i32(rec[12]);
                        if (clayer2 >= 1 && clayer2 < early_layer) early_layer = clayer2;
                    }
                }
                if (layer_idx < static_cast<int64_t>(early_layer)) return;
            }
            if (cact_p[card * cond_slots + slot] == 0) return;
            rslot = slot;
        } else if (sw > 0) {
            const uint32_t ew0 = static_cast<uint32_t>(bw_f32_as_i32(ctbl[4]));
            if ((ew0 & 0xFFFFFF00u) == 0x524B3200u) {
                if (cond_slots == 1) {
                    rslot = 0;
                } else {
                    const uint64_t blo = static_cast<uint32_t>(bw_f32_as_i32(ctbl[8]));
                    const uint64_t bhi = static_cast<uint32_t>(bw_f32_as_i32(ctbl[9]));
                    const int64_t belems = static_cast<int64_t>((bhi << 32) | blo);
                    if (belems > 0 && ((sw - 1) % belems) == 0) rslot = (sw - 1) / belems;
                }
            }
        }
    }

    const int64_t hb = bw::rowoff(hv_t, r, hc * n);
    const int64_t hs = bw::laststride(hv_t);
    if (sw < 0) {
        const float* vp = v + (-sw - 1) + c * vstride;
        for (int64_t i = threadIdx.x; i < n; i += kThreads) {
            const int64_t idx = hb + (c * n + i) * hs;
            bw::st_dt(hv_t.dtype, h, idx, bw::ld_dt(hv_t.dtype, h, idx) + scale * vp[i]);
        }
        return;
    }
    int64_t dir2_off = 0;
    if (has_cond && rslot >= 0 && rslot < cond_slots) {
        const float* rec = ctbl + rslot * cond_stride;
        const uint32_t ew = static_cast<uint32_t>(bw_f32_as_i32(rec[4]));
        if ((ew & 0xFFFFFF00u) == 0x524B3200u && (ew & 0x1u) != 0u) {
            const uint64_t lo = static_cast<uint32_t>(bw_f32_as_i32(rec[6]));
            const uint64_t hi = static_cast<uint32_t>(bw_f32_as_i32(rec[7]));
            dir2_off = static_cast<int64_t>((hi << 32) | lo);
        }
    }
    const float* vp = v + (sw - 1) + c * vstride;
    if (dir2_off > 0) {
        const float* vp2 = vp + dir2_off;
        double acc1 = 0.0, acc2 = 0.0;
        for (int64_t i = threadIdx.x; i < n; i += kThreads) {
            const int64_t idx = hb + (c * n + i) * hs;
            const double hval = static_cast<double>(bw::ld_dt(hv_t.dtype, h, idx));
            acc1 += hval * static_cast<double>(vp[i]);
            acc2 += hval * static_cast<double>(vp2[i]);
        }
        acc1 = bw::block_sum_f64<kThreads>(acc1);
        acc2 = bw::block_sum_f64<kThreads>(acc2);
        const float g1 = static_cast<float>(acc1 * static_cast<double>(scale));
        const float g2 = static_cast<float>(acc2 * static_cast<double>(scale));
        for (int64_t i = threadIdx.x; i < n; i += kThreads) {
            const int64_t idx = hb + (c * n + i) * hs;
            bw::st_dt(hv_t.dtype, h, idx,
                      bw::ld_dt(hv_t.dtype, h, idx) - g1 * vp[i] - g2 * vp2[i]);
        }
        return;
    }
    double acc = 0.0;
    for (int64_t i = threadIdx.x; i < n; i += kThreads) {
        const int64_t idx = hb + (c * n + i) * hs;
        acc += static_cast<double>(bw::ld_dt(hv_t.dtype, h, idx)) * static_cast<double>(vp[i]);
    }
    acc = bw::block_sum_f64<kThreads>(acc);
    const float g = static_cast<float>(acc * static_cast<double>(scale));
    for (int64_t i = threadIdx.x; i < n; i += kThreads) {
        const int64_t idx = hb + (c * n + i) * hs;
        bw::st_dt(hv_t.dtype, h, idx, bw::ld_dt(hv_t.dtype, h, idx) - g * vp[i]);
    }
}

/* ================================================================== hc_cast_route */

__device__ __forceinline__ bool bw_row_writes_think(int32_t flag, int seq_slots, int* out_slot) {
    const bool per_tok = (flag & 0x10) != 0;
    const int ph = flag & 0xF;
    if (!per_tok && ph != 1 && ph != 5 && ph != 6) return false;
    if (per_tok && ph == 0) return false;
    const int slot = (flag >> 8) & 0xFF;
    const bool ws = (!per_tok || ph == 1 || ph == 5) &&
                    slot >= 0 && slot < seq_slots && (!per_tok || slot < 256);
    if (out_slot) *out_slot = slot;
    return ws;
}

__device__ __forceinline__ bool bw_row_writes_out(int32_t flag, int out_slots, int* out_slot) {
    if ((flag & 0x40) == 0 || out_slots <= 0) return false;
    const bool per_tok = (flag & 0x10) != 0;
    const bool also_out = (flag & 0x80) != 0;
    const int ph = flag & 0xF;
    const bool is_out_only = (ph == 7) && !per_tok;
    if (!is_out_only && !(also_out && (ph == 1 || ph == 5 || ph == 6))) return false;
    const int slot = (flag >> 8) & 0xFF;
    if (out_slot) *out_slot = slot;
    return slot >= 0 && slot < out_slots;
}

__device__ __forceinline__ int32_t bw_cast_select_route(const double* s_scores, int n_routes,
                                                        const float* bias, int has_meta,
                                                        uint32_t head_mask, uint32_t ctx_bits,
                                                        float min_margin, float soft_margin,
                                                        float top2_min_score) {
    int best1_r = -1, best2_r = -1, n_elig = 0;
    double best1_s = -1e30, best2_s = -1e30, best3_s = -1e30;
    for (int c = 0; c < n_routes && c < 16; ++c) {
        if (((head_mask >> c) & 1u) == 0u) continue;
        if (has_meta) {
            const uint32_t meta = static_cast<uint32_t>(static_cast<int>(bias[n_routes + c]));
            const uint32_t req  = (meta >> 16) & 0xFu;
            const uint32_t forb = (meta >> 20) & 0xFu;
            if (((ctx_bits & req) != req) || ((ctx_bits & forb) != 0u)) continue;
        }
        ++n_elig;
        const double sc = s_scores[c];
        if (sc > best1_s) {
            best3_s = best2_s;
            best2_s = best1_s; best2_r = best1_r;
            best1_s = sc;      best1_r = c;
        } else if (sc > best2_s) {
            best3_s = best2_s;
            best2_s = sc;      best2_r = c;
        } else if (sc > best3_s) {
            best3_s = sc;
        }
    }
    if (n_elig <= 0 || best1_r < 0) return -1;
    bool top2_active = false;
    if (has_meta && top2_min_score > 0.0f && n_elig >= 2 && best2_r >= 0 &&
        best2_s >= static_cast<double>(top2_min_score)) {
        const uint32_t cmask = static_cast<uint32_t>(static_cast<int>(bias[n_routes + best1_r])) & 0xFFFFu;
        top2_active = ((cmask >> best2_r) & 1u) != 0;
    }
    const double margin = (n_elig == 1)
        ? 1e9
        : (top2_active
            ? ((n_elig >= 3) ? (best1_s - best3_s) : best1_s)
            : (best1_s - best2_s));
    int best = best1_r;
    if (n_elig > 1 && margin < static_cast<double>(min_margin)) best = -1;
    if (best < 0) return -1;
    double w1 = 1.0;
    int cq = 0;
    if (soft_margin > 0.0f && n_routes > 1) {
        double conf = (n_elig == 1) ? 1.0 : (margin / static_cast<double>(soft_margin));
        if (conf < 0.25) conf = 0.25;
        if (conf > 1.0)  conf = 1.0;
        cq = static_cast<int>(llround(conf * 128.0));
        if (cq < 32)  cq = 32;
        if (cq > 128) cq = 128;
        w1 = static_cast<double>(cq) * (1.0 / 128.0);
    }
    int w2_q6 = 0;
    int r2_pack = 0;
    if (top2_active) {
        double denom = best1_s - static_cast<double>(top2_min_score);
        if (denom < 0.25) denom = 0.25;
        double ratio = (best2_s - static_cast<double>(top2_min_score)) / denom;
        if (ratio < 0.0) ratio = 0.0;
        if (ratio > 1.0) ratio = 1.0;
        const double w2 = w1 * ratio;
        w2_q6 = static_cast<int>(llround(w2 * 64.0));
        if (w2_q6 < 0)  w2_q6 = 0;
        if (w2_q6 > 64) w2_q6 = 64;
        if (w2_q6 > 0) r2_pack = best2_r & 0xF;
    }
    return (w2_q6 << 17) | (cq << 8) | (r2_pack << 4) | (best & 0xF);
}

template <int kThreads>
__global__ void bw_hc_cast_route_kernel(const void* h, bw::TensorView hv_t,
                                        const float* rt,
                                        const void* on, bw::TensorView onv,
                                        int32_t* sr, int32_t* tr, int64_t tok_cap,
                                        float* ood_out, int64_t ood_cap,
                                        int64_t rows, int64_t n, int64_t hc,
                                        int n_routes, int seq_slots, int total_seq_elems,
                                        int has_meta,
                                        float min_margin, float soft_margin, float top2_min_score,
                                        int ood_rank, int ood_whiten, int full_stream) {
    const int64_t r = static_cast<int64_t>(blockIdx.x);
    if (r >= rows) return;

    const int32_t flag = static_cast<int32_t>(bw::ld_int(onv.dtype, on, bw::offlin(onv, r)));
    const bool per_tok = (flag & 0x10) != 0;
    const uint32_t turn_ctx = (static_cast<uint32_t>(flag) >> 16) & 0xFu;
    const int ph = flag & 0xF;

    const int32_t* fmeta = ((flag & 0x40) != 0 && total_seq_elems >= 16)
                               ? (sr + (total_seq_elems - 16)) : nullptr;
    const bool fact_hdr_ok = (fmeta != nullptr && fmeta[0] == 0x48415432);
    const int out_slots = fact_hdr_ok ? fmeta[4] : 0;
    int32_t* sr_out = (fact_hdr_ok && out_slots > 0 && out_slots <= total_seq_elems - 16)
                          ? (sr + (total_seq_elems - 16 - out_slots)) : nullptr;
    const bool fact_mode = (sr_out != nullptr);
    const int eff_seq_slots = sr_out
                                  ? ((seq_slots < total_seq_elems - 16 - out_slots)
                                         ? seq_slots : (total_seq_elems - 16 - out_slots))
                                  : seq_slots;
    const bool is_out_only = (ph == 7) && !per_tok && fact_mode;
    if (!per_tok && ph != 1 && ph != 5 && ph != 6 && !is_out_only) return;
    if (per_tok && ph == 0) return;

    int slot = (flag >> 8) & 0xFF;
    const bool write_tok  = per_tok && (tr != nullptr) && (r < tok_cap);
    bool       write_slot = !is_out_only && bw_row_writes_think(flag, eff_seq_slots, &slot);
    bool       write_out  = fact_mode && bw_row_writes_out(flag, out_slots, &slot);
    /* Enforce libref's deterministic "last row wins" rule independently for THINK and OUTPUT slots. */
    if (write_slot) {
        for (int64_t r2 = r + 1; r2 < rows; ++r2) {
            const int32_t f2 = static_cast<int32_t>(bw::ld_int(onv.dtype, on, bw::offlin(onv, r2)));
            int s2 = -1;
            if (bw_row_writes_think(f2, eff_seq_slots, &s2) && s2 == slot) {
                write_slot = false;
                break;
            }
        }
    }
    if (write_out) {
        for (int64_t r2 = r + 1; r2 < rows; ++r2) {
            const int32_t f2 = static_cast<int32_t>(bw::ld_int(onv.dtype, on, bw::offlin(onv, r2)));
            int s2 = -1;
            if (bw_row_writes_out(f2, out_slots, &s2) && s2 == slot) {
                write_out = false;
                break;
            }
        }
    }
    if (!write_tok && !write_slot && !write_out) return;

    const int64_t hn = hc * n;
    const int64_t rw = full_stream ? hn : n;
    const int64_t hb = bw::rowoff(hv_t, r, hn);
    const int64_t hs = bw::laststride(hv_t);
    const double inv_hc = 1.0 / static_cast<double>(hc);

    auto load_centered = [=] __device__ (int64_t j) -> double {
        if (full_stream) {
            return static_cast<double>(bw::ld_dt(hv_t.dtype, h, hb + j * hs)) - static_cast<double>(rt[j]);
        }
        double hsum = 0.0;
        for (int64_t c = 0; c < hc; ++c)
            hsum += static_cast<double>(bw::ld_dt(hv_t.dtype, h, hb + (c * n + j) * hs));
        return hsum * inv_hc - static_cast<double>(rt[j]);
    };

    double ss = 0.0;
    for (int64_t j = threadIdx.x; j < rw; j += kThreads) {
        const double d = load_centered(j);
        ss += d * d;
    }
    ss = bw::block_sum_f64<kThreads>(ss);
    const double inv_norm = 1.0 / sqrt(ss + 1e-12);

    /* Optional OOD subspace abstention (with optional diagonal whitening mode 1/2). */
    if (ood_rank > 0 || ood_whiten > 0) {
        const float* ood_hdr = rt + (1 + n_routes) * rw + 2 * n_routes;
        const double tau_ood = static_cast<double>(ood_hdr[0]);
        const float* u_ood   = ood_hdr + 1;
        const float* ws      = (ood_whiten > 0) ? (u_ood + static_cast<int64_t>(ood_rank) * rw) : nullptr;

        double norm_sq = ss;
        if (ws) {
            double ss_w = 0.0;
            for (int64_t j = threadIdx.x; j < rw; j += kThreads) {
                const double wd = load_centered(j) * static_cast<double>(ws[j]);
                ss_w += wd * wd;
            }
            norm_sq = bw::block_sum_f64<kThreads>(ss_w);
        }
        const bool ood_norm = (ood_whiten != 2);
        const double s_ood  = ood_norm ? (1.0 / sqrt(norm_sq + 1e-12)) : 1.0;
        const double z_sq   = ood_norm ? (norm_sq * s_ood * s_ood) : norm_sq;
        double proj_sq = 0.0;
        for (int k = 0; k < ood_rank; ++k) {
            const float* uk = u_ood + static_cast<int64_t>(k) * rw;
            double acc = 0.0;
            for (int64_t j = threadIdx.x; j < rw; j += kThreads) {
                double d = load_centered(j);
                if (ws) d *= static_cast<double>(ws[j]);
                acc += d * static_cast<double>(uk[j]);
            }
            acc = bw::block_sum_f64<kThreads>(acc);
            const double pk = acc * s_ood;
            proj_sq += pk * pk;
        }
        const double rem = z_sq - proj_sq;
        const double d_ood = sqrt(rem > 0.0 ? rem : 0.0);
        if (threadIdx.x == 0 && write_slot && ood_out && slot < ood_cap) {
            ood_out[slot] = static_cast<float>(d_ood);
        }
        if (tau_ood > 0.0 && d_ood > tau_ood) {
            if (threadIdx.x == 0) {
                if (write_tok)  tr[r]        = -1;
                if (write_slot) sr[slot]     = -1;
                if (write_out)  sr_out[slot] = -1;
            }
            return;
        }
    }

    const float* bias = rt + (1 + n_routes) * rw;
    __shared__ double s_scores[16];
    for (int c = 0; c < n_routes; ++c) {
        const float* wc = rt + static_cast<int64_t>(1 + c) * rw;
        double acc = 0.0;
        for (int64_t j = threadIdx.x; j < rw; j += kThreads) {
            acc += load_centered(j) * static_cast<double>(wc[j]);
        }
        acc = bw::block_sum_f64<kThreads>(acc);
        if (threadIdx.x == 0) s_scores[c] = static_cast<double>(bias[c]) + acc * inv_norm;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        if (write_tok || write_slot) {
            const uint32_t tmask = fact_mode ? (static_cast<uint32_t>(fmeta[1]) & 0xFFFFu) : 0xFFFFu;
            const int32_t out_val = bw_cast_select_route(
                s_scores, n_routes, bias, has_meta, tmask, turn_ctx,
                min_margin, soft_margin, top2_min_score);
            if (write_tok)  tr[r]    = out_val;
            if (write_slot) sr[slot] = out_val;
        }
        if (write_out) {
            const uint32_t omask = static_cast<uint32_t>(fmeta[2]) & 0xFFFFu;
            const float out_mm   = (fmeta[3] >= 0) ? __int_as_float(fmeta[3]) : min_margin;
            sr_out[slot] = bw_cast_select_route(
                s_scores, n_routes, bias, has_meta, omask, 0u,
                out_mm, soft_margin, top2_min_score);
        }
    }
}

/* ================================================================== hc_cast_add */

template <int kThreads>
__device__ void bw_apply_stream_steer(void* h, int64_t hb, int64_t hs,
                                      int64_t c, int64_t n, uint32_t h_dt,
                                      const float* d1, float s1, const float* d2, float s2,
                                      int mode, float target_proj) {
    if (mode == 0) {
        for (int64_t j = threadIdx.x; j < n; j += kThreads) {
            const int64_t idx = hb + (c * n + j) * hs;
            float v = bw::ld_dt(h_dt, h, idx);
            if (d1) v += s1 * d1[j];
            if (d2) v += s2 * d2[j];
            bw::st_dt(h_dt, h, idx, v);
        }
        __syncthreads();
        return;
    }
    double h_sq = 0.0, v_sq = 0.0, hv = 0.0;
    for (int64_t j = threadIdx.x; j < n; j += kThreads) {
        const int64_t idx = hb + (c * n + j) * hs;
        const double hj = static_cast<double>(bw::ld_dt(h_dt, h, idx));
        double vj = 0.0;
        if (d1) vj += static_cast<double>(s1) * static_cast<double>(d1[j]);
        if (d2) vj += static_cast<double>(s2) * static_cast<double>(d2[j]);
        h_sq += hj * hj;
        v_sq += vj * vj;
        hv   += hj * vj;
    }
    h_sq = bw::block_sum_f64<kThreads>(h_sq);
    v_sq = bw::block_sum_f64<kThreads>(v_sq);
    hv   = bw::block_sum_f64<kThreads>(hv);
    if (!isfinite(h_sq) || !isfinite(v_sq) || !isfinite(hv) || h_sq <= 1e-24 || v_sq <= 1e-24) return;

    const double h_norm = sqrt(h_sq);
    const double v_norm = sqrt(v_sq);
    double coeff_h = 1.0, coeff_v = 1.0;
    if (mode == 4) {
        /* RAD_STEER_GEODESIC_COS: two-pass direct orthogonal residual (immune to h_sq - proj^2
         * cancellation on antiparallel h = -k*v); FP64 transcendentals computed on thread 0 only. */
        if (!isfinite(target_proj)) return;
        const double proj   = hv / v_norm;
        const double c0     = fmin(1.0, fmax(-1.0, proj / h_norm));
        const double c_star = fmin(1.0, fmax(-1.0, static_cast<double>(target_proj)));
        if (c0 >= c_star) return;
        const double proj_scale = hv / v_sq;
        double perp_sq = 0.0;
        for (int64_t j = threadIdx.x; j < n; j += kThreads) {
            const int64_t idx = hb + (c * n + j) * hs;
            const double hj = static_cast<double>(bw::ld_dt(h_dt, h, idx));
            double vj = 0.0;
            if (d1) vj += static_cast<double>(s1) * static_cast<double>(d1[j]);
            if (d2) vj += static_cast<double>(s2) * static_cast<double>(d2[j]);
            const double pj = hj - proj_scale * vj;
            perp_sq += pj * pj;
        }
        perp_sq = bw::block_sum_f64<kThreads>(perp_sq);
        if (!isfinite(perp_sq)) return;
        __shared__ double s_geo[3];
        if (threadIdx.x == 0) {
            const double alpha = (v_norm < 1.0) ? v_norm : 1.0;
            double c_new = c_star;
            double s_new = sqrt(fmax(0.0, 1.0 - c_star * c_star));
            if (alpha < 1.0) {
                const double th0 = acos(c0);
                const double th1 = acos(c_star);
                const double th  = th0 - alpha * (th0 - th1);
                c_new = cos(th);
                s_new = sin(th);
            }
            double active = 0.0, a_v = 0.0, a_p = 0.0;
            if (perp_sq <= 1e-12 * h_sq) {
                if (c_new >= 1.0 - 1e-6) {
                    active = 1.0;
                    a_v = h_norm / v_norm;
                    a_p = 0.0;
                }
            } else {
                const double perp_norm = sqrt(perp_sq);
                active = 1.0;
                a_v = (h_norm * c_new) / v_norm;
                a_p = (h_norm * s_new) / perp_norm;
            }
            s_geo[0] = active;
            s_geo[1] = a_v;
            s_geo[2] = a_p;
        }
        __syncthreads();
        const bool do_write = (s_geo[0] != 0.0);
        const double a_v = s_geo[1];
        const double a_p = s_geo[2];
        __syncthreads();
        if (!do_write) return;
        for (int64_t j = threadIdx.x; j < n; j += kThreads) {
            const int64_t idx = hb + (c * n + j) * hs;
            const double hj = static_cast<double>(bw::ld_dt(h_dt, h, idx));
            double vj = 0.0;
            if (d1) vj += static_cast<double>(s1) * static_cast<double>(d1[j]);
            if (d2) vj += static_cast<double>(s2) * static_cast<double>(d2[j]);
            const double pj = hj - proj_scale * vj;
            bw::st_dt(h_dt, h, idx, static_cast<float>(a_v * vj + a_p * pj));
        }
        __syncthreads();
        return;
    } else {
        double step = 1.0;
        double post_sq = h_sq + 2.0 * hv + v_sq;
        if (mode == 2 || mode == 3) {
            if (!isfinite(target_proj)) return;
            const double proj = hv / v_norm;
            const double t_star = (mode == 3) ? (static_cast<double>(target_proj) * h_norm)
                                              : static_cast<double>(target_proj);
            double delta = t_star - proj;
            if (delta <= 0.0) return;
            if (delta > v_norm) delta = v_norm;
            step = delta / v_norm;
            post_sq = h_sq + 2.0 * delta * proj + delta * delta;
        }
        const double renorm = h_norm / sqrt(post_sq > 1e-24 ? post_sq : 1e-24);
        coeff_h = renorm;
        coeff_v = step * renorm;
    }
    for (int64_t j = threadIdx.x; j < n; j += kThreads) {
        const int64_t idx = hb + (c * n + j) * hs;
        const double hj = static_cast<double>(bw::ld_dt(h_dt, h, idx));
        double vj = 0.0;
        if (d1) vj += static_cast<double>(s1) * static_cast<double>(d1[j]);
        if (d2) vj += static_cast<double>(s2) * static_cast<double>(d2[j]);
        bw::st_dt(h_dt, h, idx, static_cast<float>(coeff_h * hj + coeff_v * vj));
    }
    __syncthreads();
}

template <int kThreads>
__global__ void bw_hc_cast_add_kernel(void* h, bw::TensorView hv_t,
                                      const float* dp, const int32_t* rm, int64_t rm_nel,
                                      const int32_t* sr, const void* on, bw::TensorView onv,
                                      const int32_t* tr, int64_t tok_cap,
                                      const float* gate_u, const float* gate_tbl, int has_gates,
                                      int64_t rows, int64_t n, int64_t hc,
                                      int n_routes, int n_experts, int seq_slots, int total_seq_elems,
                                      int post_router, int inject_mode, float target_proj,
                                      int layer_idx, int n_gates, int per_stream) {
    const int64_t k = static_cast<int64_t>(blockIdx.x);
    if (k >= rows * hc) return;
    const int64_t r = k / hc;
    const int64_t c = k % hc;

    const int64_t dir_e_stride = per_stream ? (hc * n) : n;
    const int64_t dir_s_stride = per_stream ? n : 0;
    const int64_t s_cnt        = per_stream ? hc : 1;
    const int64_t hb = bw::rowoff(hv_t, r, hc * n);
    const int64_t hs = bw::laststride(hv_t);

    const int32_t flag = static_cast<int32_t>(bw::ld_int(onv.dtype, on, bw::offlin(onv, r)));
    const bool per_tok = (flag & 0x10) != 0;
    const int phase = flag & 0xF;
    const bool base_phase_ok =
        (!per_tok || post_router) &&
        ((phase >= 2 && phase <= 4) ||
         ((phase == 5 || phase == 6 || phase == 8 || phase == 9) && post_router));

    if (base_phase_ok) {
        const int eff_phase = (phase == 5 || phase == 6 || phase == 8) ? 4 : (phase == 9 ? 2 : phase);
        int32_t sr_val = -1;
        if (per_tok) {
            if (tr && r < tok_cap) sr_val = tr[r];
        } else {
            const int slot = (flag >> 8) & 0xFF;
            const int32_t* fmeta = ((flag & 0x40) != 0 && total_seq_elems >= 16)
                                       ? (sr + (total_seq_elems - 16)) : nullptr;
            const bool fact_hdr_ok = (fmeta != nullptr && fmeta[0] == 0x48415432);
            const int out_slots = fact_hdr_ok ? fmeta[4] : 0;
            const int32_t* sr_out = (fact_hdr_ok && out_slots > 0 && out_slots <= total_seq_elems - 16)
                                        ? (sr + (total_seq_elems - 16 - out_slots)) : nullptr;
            if (eff_phase == 4 && sr_out != nullptr) {
                if (slot >= 0 && slot < out_slots) sr_val = sr_out[slot];
            } else {
                const int eff_seq_slots = sr_out
                                              ? ((seq_slots < total_seq_elems - 16 - out_slots)
                                                     ? seq_slots : (total_seq_elems - 16 - out_slots))
                                              : seq_slots;
                if (slot >= 0 && slot < eff_seq_slots) sr_val = sr[slot];
            }
        }
        if (sr_val >= 0) {
            const int r1 = sr_val & 0xF;
            const int r2 = (sr_val >> 4) & 0xF;
            if (r1 < n_routes) {
                const int sq = (flag >> 20) & 0x3FF;
                const float step_alpha = sq ? static_cast<float>(sq) * (1.0f / 128.0f) : 1.0f;
                const int cq = (sr_val >> 8) & 0x1FF;
                const float w1 = cq ? static_cast<float>(cq) * (1.0f / 128.0f) : 1.0f;
                const int w2_q6 = (sr_val >> 17) & 0x7F;
                const float w2 = static_cast<float>(w2_q6) * (1.0f / 64.0f);
                const int p_idx = eff_phase - 2;
                const int e1_raw = rm[r1 * 3 + p_idx];
                const int e1 = (e1_raw >= 0 && e1_raw < n_experts) ? e1_raw : -1;
                int e2 = -1;
                if (w2 > 0.0f && r2 < n_routes) {
                    const int e2_raw = rm[r2 * 3 + p_idx];
                    if (e2_raw >= 0 && e2_raw < n_experts && e2_raw != e1) e2 = e2_raw;
                }
                if (e1 >= 0 || e2 >= 0) {
                    const float eff_s1 = w1 * step_alpha;
                    const float eff_s2 = w2 * step_alpha;
                    int row_mode = (inject_mode == 5) ? 4 : ((inject_mode == 4) ? 3 : inject_mode);
                    int mode_e   = (e1 >= 0) ? e1 : e2;
                    if (inject_mode == 3) {
                        const int64_t mode_off = static_cast<int64_t>(n_routes) * 3;
                        const int m1 = (e1 >= 0 && mode_off + e1 < rm_nel) ? rm[mode_off + e1] : 0;
                        const int m2 = (e2 >= 0 && mode_off + e2 < rm_nel) ? rm[mode_off + e2] : 0;
                        row_mode = (m1 >= m2) ? m1 : m2;
                        if ((row_mode >= 2 && row_mode <= 4) && m1 != row_mode && m2 == row_mode) mode_e = e2;
                    }
                    const int64_t tp_base = static_cast<int64_t>(n_routes) * 3 + n_experts;
                    const float* d1 = (e1 >= 0) ? (dp + static_cast<int64_t>(e1) * dir_e_stride + c * dir_s_stride) : nullptr;
                    const float* d2 = (e2 >= 0) ? (dp + static_cast<int64_t>(e2) * dir_e_stride + c * dir_s_stride) : nullptr;
                    float tp = target_proj;
                    if (inject_mode == 3 && (row_mode >= 2 && row_mode <= 4) && mode_e >= 0 && layer_idx >= 0) {
                        const int64_t tp_idx = tp_base + (static_cast<int64_t>(layer_idx) * n_experts + mode_e) * s_cnt + (per_stream ? c : 0);
                        if (tp_idx >= 0 && tp_idx < rm_nel) tp = bw_i32_as_f32(rm[tp_idx]);
                    }
                    bw_apply_stream_steer<kThreads>(h, hb, hs, c, n, hv_t.dtype, d1, eff_s1, d2, eff_s2, row_mode, tp);
                }
            }
        }
    }

    /* Read active gate count strictly from device gate_tbl[0] matching libref/ref_hc.cpp:671. */
    const int active_gates = (has_gates && gate_u && gate_tbl)
        ? min(n_gates, min(max(0, static_cast<int>(gate_tbl[0])), 4)) : 0;
    if (active_gates > 0 && phase != 0) {
        const int64_t tp_base = static_cast<int64_t>(n_routes) * 3 + n_experts;
        const bool per_gate_mu = (static_cast<int>(gate_tbl[2]) & 1) != 0;
        for (int g = 0; g < active_gates; ++g) {
            const float u = gate_u[r * n_gates + g];
            if (!(u > 0.0f)) continue;
            const float* cfg = gate_tbl + 16 + g * 16;
            const int ge = static_cast<int>(cfg[9]);
            if (ge < 0 || ge >= n_experts) continue;
            const int gm = static_cast<int>(cfg[10]);
            float gt = cfg[11];
            if (per_gate_mu && inject_mode == 3 && (gm >= 2 && gm <= 4) && layer_idx >= 0) {
                const int64_t tp_idx = tp_base + (static_cast<int64_t>(layer_idx) * n_experts + ge) * s_cnt + (per_stream ? c : 0);
                if (tp_idx >= 0 && tp_idx < rm_nel) gt = bw_i32_as_f32(rm[tp_idx]);
            }
            const float* dg = dp + static_cast<int64_t>(ge) * dir_e_stride + c * dir_s_stride;
            bw_apply_stream_steer<kThreads>(h, hb, hs, c, n, hv_t.dtype, dg, u, nullptr, 0.0f, gm, gt);
        }
    }
}

/* ================================================================== hc_token_gate_eval */

/* Pass 1: compute raw per-row scores [rows, n_gates] AND unconditionally zero u_out for every
 * (r, k) so rows with slot >= max_slots never retain uninitialized arena garbage in Pass 2. */
template <int kThreads>
__global__ void bw_hc_tgate_scores_kernel(const void* h, bw::TensorView hv_t,
                                          const float* tbl,
                                          const void* on, bw::TensorView onv,
                                          float* sc_out, float* u_out,
                                          int64_t rows, int64_t n, int64_t hc, int n_gates) {
    const int64_t r = static_cast<int64_t>(blockIdx.x);
    if (r >= rows) return;

    if (threadIdx.x == 0) {
        for (int k = 0; k < n_gates; ++k) u_out[r * n_gates + k] = 0.0f;
    }

    const int active_k  = min(n_gates, min(max(0, static_cast<int>(tbl[0])), 4));
    const int tbl_flags = static_cast<int>(tbl[2]);
    const bool per_gate_mu = (tbl_flags & 1) != 0;
    const bool gate_full   = ((tbl_flags & 2) != 0) && (hc > 1);
    const int64_t hn = hc * n;
    const int64_t gw = gate_full ? hn : n;
    const float* mu_base = tbl + 80;
    const float* W_base  = tbl + 80 + (per_gate_mu ? (n_gates * gw) : gw);

    const int32_t flag = static_cast<int32_t>(bw::ld_int(onv.dtype, on, bw::offlin(onv, r)));
    const int ph = flag & 0xF;
    const bool post_tool = (flag & 0x20) != 0;
    bool any_elig = false;
    bool elig[4] = { false, false, false, false };
    for (int k = 0; k < active_k; ++k) {
        const uint32_t pmask = static_cast<uint32_t>(static_cast<int>(tbl[16 + k * 16 + 8]));
        const bool ok = (ph >= 1 && ph <= 6) && (((pmask >> ph) & 1u) != 0) &&
                        (((pmask & 0x80u) == 0u) || post_tool);
        elig[k] = ok;
        any_elig = any_elig || ok;
    }
    if (!any_elig) {
        if (threadIdx.x == 0) {
            for (int k = 0; k < n_gates; ++k) sc_out[r * n_gates + k] = nanf("");
        }
        return;
    }

    const int64_t hb = bw::rowoff(hv_t, r, hn);
    const int64_t hs = bw::laststride(hv_t);
    const double inv_hc = 1.0 / static_cast<double>(hc);
    auto load_h = [=] __device__ (int64_t j) -> double {
        if (gate_full) return static_cast<double>(bw::ld_dt(hv_t.dtype, h, hb + j * hs));
        double hsum = 0.0;
        for (int64_t c = 0; c < hc; ++c)
            hsum += static_cast<double>(bw::ld_dt(hv_t.dtype, h, hb + (c * n + j) * hs));
        return hsum * inv_hc;
    };

    if (!per_gate_mu) {
        double ss = 0.0;
        for (int64_t j = threadIdx.x; j < gw; j += kThreads) {
            const double d = load_h(j) - static_cast<double>(mu_base[j]);
            ss += d * d;
        }
        ss = bw::block_sum_f64<kThreads>(ss);
        const double inv_norm = 1.0 / sqrt(ss + 1e-12);
        for (int k = 0; k < n_gates; ++k) {
            if (!elig[k]) {
                if (threadIdx.x == 0) sc_out[r * n_gates + k] = nanf("");
                continue;
            }
            const float* cfg = tbl + 16 + k * 16;
            const float* wk  = W_base + static_cast<int64_t>(k) * gw;
            double acc = 0.0;
            for (int64_t j = threadIdx.x; j < gw; j += kThreads) {
                const double d = load_h(j) - static_cast<double>(mu_base[j]);
                acc += d * static_cast<double>(wk[j]);
            }
            acc = bw::block_sum_f64<kThreads>(acc);
            if (threadIdx.x == 0) {
                const double gsign = (cfg[12] != 0.0f) ? static_cast<double>(cfg[14]) : 1.0;
                sc_out[r * n_gates + k] = static_cast<float>(static_cast<double>(cfg[7]) + gsign * acc * inv_norm);
            }
        }
    } else {
        for (int k = 0; k < n_gates; ++k) {
            if (!elig[k]) {
                if (threadIdx.x == 0) sc_out[r * n_gates + k] = nanf("");
                continue;
            }
            const float* cfg  = tbl + 16 + k * 16;
            const float* mu_k = mu_base + static_cast<int64_t>(k) * gw;
            const float* wk   = W_base  + static_cast<int64_t>(k) * gw;
            double ss = 0.0, acc = 0.0;
            for (int64_t j = threadIdx.x; j < gw; j += kThreads) {
                const double d = load_h(j) - static_cast<double>(mu_k[j]);
                ss  += d * d;
                acc += d * static_cast<double>(wk[j]);
            }
            ss  = bw::block_sum_f64<kThreads>(ss);
            acc = bw::block_sum_f64<kThreads>(acc);
            if (threadIdx.x == 0) {
                const double inv_norm = 1.0 / sqrt(ss + 1e-12);
                const double gsign = (cfg[12] != 0.0f) ? static_cast<double>(cfg[14]) : 1.0;
                sc_out[r * n_gates + k] = static_cast<float>(static_cast<double>(cfg[7]) + gsign * acc * inv_norm);
            }
        }
    }
}

/* Pass 2: speculative-local Leaky-PID / soft-ramp preview chained per (slot, gate) strictly in
 * registers (NEVER mutating `st_in`), matching libref/ref_hc.cpp bit-for-bit! */
__global__ void bw_hc_tgate_pid_kernel(const float* tbl,
                                       const void* on, bw::TensorView onv,
                                       const float* st_in,
                                       const float* sc_out, float* u_out,
                                       int64_t rows, int n_gates, int max_slots) {
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid >= max_slots * n_gates) return;
    const int k    = tid % n_gates;
    const int slot = tid / n_gates;

    const int active_k = min(n_gates, min(max(0, static_cast<int>(tbl[0])), 4));
    const float* cfg = tbl + 16 + k * 16;
    const float kp     = cfg[0];
    const float ki     = cfg[1];
    const float kd     = cfg[2];
    const float gamma  = cfg[3];
    const float i_max  = cfg[4];
    const float u_max  = cfg[5];
    const float thresh = cfg[6];

    float st0 = st_in[(slot * n_gates + k) * 2];
    float st1 = st_in[(slot * n_gates + k) * 2 + 1];

    for (int64_t r = 0; r < rows; ++r) {
        const int32_t flag = static_cast<int32_t>(bw::ld_int(onv.dtype, on, bw::offlin(onv, r)));
        const int row_slot = (flag >> 8) & 0xFF;
        if (row_slot != slot) continue;
        const float sc = sc_out[r * n_gates + k];
        if (!isfinite(sc) || k >= active_k) {
            u_out[r * n_gates + k] = 0.0f;
            continue;
        }
        if (cfg[12] != 0.0f) {
            const float tau_hi = cfg[13];
            const float gscale = cfg[15];
            float e_t = 0.0f;
            if (tau_hi > thresh) {
                const float t = (sc - thresh) / (tau_hi - thresh);
                e_t = t < 0.0f ? 0.0f : (t > 1.0f ? 1.0f : t);
            } else {
                e_t = (sc >= thresh) ? 1.0f : 0.0f;
            }
            const bool pid_on = (ki != 0.0f || kd != 0.0f || gamma != 0.0f);
            if (!pid_on) {
                u_out[r * n_gates + k] = e_t * gscale;
                st0 = 0.0f;
                st1 = e_t;
            } else {
                const float u_raw = kp * e_t + ki * st0 + kd * (e_t - st1);
                float I_next = gamma * st0 + e_t;
                if (I_next < 0.0f) I_next = 0.0f;
                if (I_next > i_max) I_next = i_max;
                float u_c = u_raw < 0.0f ? 0.0f : (u_raw > u_max ? u_max : u_raw);
                u_out[r * n_gates + k] = u_c * gscale;
                st0 = I_next;
                st1 = e_t;
            }
            continue;
        }
        const float e = sc - thresh;
        float I_next = gamma * st0 + e;
        if (I_next < 0.0f) I_next = 0.0f;
        if (I_next > i_max) I_next = i_max;
        const float p_term = kp * (e > 0.0f ? e : 0.0f);
        const float i_term = ki * I_next;
        const float d_err  = e - st1;
        const float d_term = kd * (d_err > 0.0f ? d_err : 0.0f);
        float u = p_term + i_term + d_term;
        if (u < 0.0f) u = 0.0f;
        if (u > u_max) u = u_max;
        u_out[r * n_gates + k] = u;
        st0 = I_next;
        st1 = e;
    }
}

}  /* namespace */

extern "C" int bw_rad_hc_project(const RadArgs* a, RadStream s) {
    const RadTensor* h  = rad_arg_in(a, 0);
    const RadTensor* v  = rad_arg_in(a, 1);
    const RadTensor* on = rad_arg_in(a, 2);
    if (!h || !v || !on) return RAD_E_INVAL;
    const int64_t n  = rad_args_geti_or(a, "n", 0);
    const int64_t hc = rad_args_geti_or(a, "hc", 1);
    const float   sc = static_cast<float>(rad_args_getf_or(a, "scale", 1.0));
    if (n <= 0 || hc < 1) return RAD_E_SHAPE;
    const int64_t v_nel = rad_tensor_numel(v);
    const bool per_stream = (hc > 1 && v_nel == hc * n);
    if (v_nel < n || (v_nel != n && !per_stream)) return RAD_E_SHAPE;
    const int64_t hn = hc * n;
    const int64_t rows = bw::tensor_rows_for(h, hn);
    if (rows <= 0 || rad_tensor_numel(on) < rows) return RAD_E_SHAPE;

    const RadTensor* cond_on    = rad_arg_in(a, 3);
    const RadTensor* cond_tbl   = rad_arg_in(a, 4);
    const RadTensor* cond_state = rad_arg_in(a, 5);
    const int64_t layer_idx  = rad_args_geti_or(a, "layer_idx", 0);
    const int64_t cond_slots = rad_args_geti_or(a, "cond_slots", 0);
    if (v->dtype != RAD_F32 || bw::laststride(bw::make_view(v)) != 1) return RAD_E_UNSUPPORTED;
    const int has_cond = (cond_on && cond_tbl && cond_state && cond_slots > 0) ? 1 : 0;
    if (has_cond && (n > (INT64_MAX / 8) || cond_slots > 65535)) return RAD_E_SHAPE;
    const int64_t cond_stride = ((16 + 2 * n + 15) & ~15ll);
    if (has_cond) {
        int64_t tbl_need = 0, p2_min = 0;
        if (__builtin_mul_overflow(cond_slots, cond_stride, &tbl_need) ||
            __builtin_add_overflow(tbl_need, 512ll * cond_slots, &p2_min))
            return RAD_E_SHAPE;
        (void)p2_min;
        if (rad_tensor_numel(cond_on) < rows ||
            rad_tensor_numel(cond_tbl) < tbl_need ||
            rad_tensor_numel(cond_state) < 2ll * 256 * cond_slots)
            return RAD_E_SHAPE;
    }

    bw::drain_stale_error("bw_hc_project");
    cudaStream_t stream = bw::to_cuda_stream(s);
    constexpr int kT = 256;

    if (has_cond) {
        bw_hc_project_cond_probe_kernel<kT><<<static_cast<unsigned>(rows), kT, 0, stream>>>(
            h->data, bw::make_view(h), cond_on->data, bw::make_view(cond_on),
            static_cast<const float*>(cond_tbl->data), cond_state->data,
            rows, n, hc, layer_idx, cond_slots, cond_stride);
        const int rc = bw::check_cuda(cudaGetLastError());
        if (rc != RAD_OK) return rc;
    }

    bw_hc_project_apply_kernel<kT><<<static_cast<unsigned>(rows * hc), kT, 0, stream>>>(
        h->data, bw::make_view(h), static_cast<const float*>(v->data),
        on->data, bw::make_view(on),
        has_cond ? cond_on->data : nullptr, bw::make_view(cond_on),
        has_cond ? static_cast<const float*>(cond_tbl->data) : nullptr,
        has_cond ? static_cast<const int32_t*>(cond_state->data) : nullptr,
        rows, n, hc, per_stream ? n : 0, sc,
        has_cond, layer_idx, cond_slots, cond_stride);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_hc_cast_route(const RadArgs* a, RadStream s) {
    const RadTensor* h    = rad_arg_in(a, 0);
    const RadTensor* rtbl = rad_arg_in(a, 1);
    const RadTensor* on   = rad_arg_in(a, 2);
    const RadTensor* seq  = rad_arg_in(a, 3);
    const RadTensor* tok  = rad_arg_in(a, 4);  /* optional */
    const RadTensor* ood  = rad_arg_in(a, 5);  /* optional */
    if (!h || !rtbl || !on || !seq) return RAD_E_INVAL;

    const int64_t n  = rad_args_geti_or(a, "n", 0);
    const int64_t hc = rad_args_geti_or(a, "hc", 1);
    const int n_routes  = static_cast<int>(rad_args_geti_or(a, "n_routes", 1));
    const int max_slots = static_cast<int>(rad_args_geti_or(a, "max_slots", 256));
    const float min_margin     = static_cast<float>(rad_args_getf_or(a, "min_margin", 0.0));
    const float soft_margin    = static_cast<float>(rad_args_getf_or(a, "soft_margin", 0.0));
    const float top2_min_score = static_cast<float>(rad_args_getf_or(a, "top2_min_score", 0.0));
    const int ood_rank    = static_cast<int>(rad_args_geti_or(a, "ood_rank", 0));
    const int ood_whiten  = static_cast<int>(rad_args_geti_or(a, "ood_whiten_mode", 0));
    const int full_stream = (rad_args_geti_or(a, "router_full_stream", 0) != 0 && hc > 1) ? 1 : 0;
    if (n <= 0 || hc < 1 || n_routes < 1 || n_routes > 16 || max_slots < 1 ||
        ood_rank < 0 || ood_rank > 128 || ood_whiten < 0 || ood_whiten > 2)
        return RAD_E_SHAPE;

    const int64_t hn = hc * n;
    const int64_t rw = full_stream ? hn : n;
    const int64_t rows = bw::tensor_rows_for(h, hn);
    const int64_t need_rtbl = (1 + n_routes) * rw + 2 * n_routes
        + ((ood_rank > 0 || ood_whiten > 0) ? (1 + static_cast<int64_t>(ood_rank) * rw + (ood_whiten > 0 ? rw : 0)) : 0);
    if (rows <= 0 || rad_tensor_numel(on) < rows || rad_tensor_numel(seq) < max_slots ||
        rad_tensor_numel(rtbl) < need_rtbl)
        return RAD_E_SHAPE;

    int32_t* sr = static_cast<int32_t*>(seq->data);
    int32_t* tr = nullptr;
    int64_t tok_cap = 0;
    int seq_slots = max_slots;
    if (tok) {
        tr = static_cast<int32_t*>(tok->data);
        tok_cap = (tok->rank >= 1 && tok->shape[0] > 0) ? tok->shape[0] : 0;
        if (seq_slots > 256) seq_slots = 256;
    } else if (max_slots > 256) {
        tr = sr + 256;
        tok_cap = (max_slots - 256 < 4096) ? (max_slots - 256) : 4096;
        seq_slots = 256;
    }
    const int has_meta = (rad_tensor_numel(rtbl) >= (1 + n_routes) * rw + 2 * n_routes) ? 1 : 0;

    bw::drain_stale_error("bw_hc_cast_route");
    constexpr int kT = 256;
    bw_hc_cast_route_kernel<kT><<<static_cast<unsigned>(rows), kT, 0, bw::to_cuda_stream(s)>>>(
        h->data, bw::make_view(h), static_cast<const float*>(rtbl->data),
        on->data, bw::make_view(on), sr, tr, tok_cap,
        ood ? static_cast<float*>(ood->data) : nullptr, ood ? rad_tensor_numel(ood) : 0,
        rows, n, hc, n_routes, seq_slots, max_slots, has_meta, min_margin, soft_margin, top2_min_score,
        ood_rank, ood_whiten, full_stream);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_hc_cast_add(const RadArgs* a, RadStream s) {
    const RadTensor* h    = rad_arg_in(a, 0);
    const RadTensor* dir  = rad_arg_in(a, 1);
    const RadTensor* rmap = rad_arg_in(a, 2);
    const RadTensor* seq  = rad_arg_in(a, 3);
    const RadTensor* on   = rad_arg_in(a, 4);
    const RadTensor* tok  = rad_arg_in(a, 5);  /* optional */
    const RadTensor* gu   = rad_arg_in(a, 6);  /* optional */
    const RadTensor* gt   = rad_arg_in(a, 7);  /* optional */
    if (!h || !dir || !rmap || !seq || !on) return RAD_E_INVAL;

    const int64_t n  = rad_args_geti_or(a, "n", 0);
    const int64_t hc = rad_args_geti_or(a, "hc", 1);
    const int n_routes    = static_cast<int>(rad_args_geti_or(a, "n_routes", 1));
    const int n_experts   = static_cast<int>(rad_args_geti_or(a, "n_experts", 1));
    const int max_slots   = static_cast<int>(rad_args_geti_or(a, "max_slots", 256));
    const int post_router = static_cast<int>(rad_args_geti_or(a, "post_router", 0));
    const int inject_mode = static_cast<int>(rad_args_geti_or(a, "inject_mode", 0));
    const float target_proj = static_cast<float>(rad_args_getf_or(a, "target_proj", 0.0));
    const int layer_idx   = static_cast<int>(rad_args_geti_or(a, "layer_idx", 0));
    const int n_gates     = static_cast<int>(rad_args_geti_or(a, "n_gates", 0));
    if (n <= 0 || hc < 1 || n_routes < 1 || n_experts < 1 || max_slots < 1) return RAD_E_SHAPE;

    const int64_t hn = hc * n;
    const int64_t rows = bw::tensor_rows_for(h, hn);
    if (rows <= 0 || rad_tensor_numel(on) < rows || rad_tensor_numel(seq) < max_slots ||
        rad_tensor_numel(rmap) < static_cast<int64_t>(n_routes) * 3)
        return RAD_E_SHAPE;

    const int64_t dir_nel = rad_tensor_numel(dir);
    const bool per_stream = (hc > 1 && dir_nel == static_cast<int64_t>(n_experts) * hc * n);
    if (!per_stream && dir_nel < static_cast<int64_t>(n_experts) * n) return RAD_E_SHAPE;

    const int32_t* sr = static_cast<const int32_t*>(seq->data);
    const int32_t* tr = nullptr;
    int64_t tok_cap = 0;
    int seq_slots = max_slots;
    if (tok) {
        tr = static_cast<const int32_t*>(tok->data);
        tok_cap = (tok->rank >= 1 && tok->shape[0] > 0) ? tok->shape[0] : 0;
        if (seq_slots > 256) seq_slots = 256;
    } else if (max_slots > 256) {
        tr = sr + 256;
        tok_cap = (max_slots - 256 < 4096) ? (max_slots - 256) : 4096;
        seq_slots = 256;
    }
    const int has_gates = (n_gates > 0 && gu && gt) ? 1 : 0;
    if (has_gates && rad_tensor_numel(gu) < rows * n_gates) return RAD_E_SHAPE;

    bw::drain_stale_error("bw_hc_cast_add");
    constexpr int kT = 256;
    bw_hc_cast_add_kernel<kT><<<static_cast<unsigned>(rows * hc), kT, 0, bw::to_cuda_stream(s)>>>(
        h->data, bw::make_view(h), static_cast<const float*>(dir->data),
        static_cast<const int32_t*>(rmap->data), rad_tensor_numel(rmap),
        sr, on->data, bw::make_view(on), tr, tok_cap,
        has_gates ? static_cast<const float*>(gu->data) : nullptr,
        has_gates ? static_cast<const float*>(gt->data) : nullptr,
        has_gates, rows, n, hc, n_routes, n_experts, seq_slots, max_slots,
        post_router, inject_mode, target_proj, layer_idx, n_gates, per_stream ? 1 : 0);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_hc_token_gate_eval(const RadArgs* a, RadStream s) {
    const RadTensor* h       = rad_arg_in(a, 0);
    const RadTensor* gtbl    = rad_arg_in(a, 1);
    const RadTensor* on      = rad_arg_in(a, 2);
    const RadTensor* gstate  = rad_arg_in(a, 3);
    const RadTensor* rscores = rad_arg_in(a, 4);
    const RadTensor* ru      = rad_arg_in(a, 5);
    if (!h || !gtbl || !on || !gstate || !rscores || !ru) return RAD_E_INVAL;

    const int64_t n  = rad_args_geti_or(a, "n", 0);
    const int64_t hc = rad_args_geti_or(a, "hc", 1);
    const int n_gates   = static_cast<int>(rad_args_geti_or(a, "n_gates", 1));
    const int max_slots = static_cast<int>(rad_args_geti_or(a, "max_slots", 256));
    if (n <= 0 || hc < 1 || n_gates < 1 || n_gates > 4 || max_slots < 1) return RAD_E_SHAPE;

    const int64_t hn = hc * n;
    const int64_t rows = bw::tensor_rows_for(h, hn);
    if (rows <= 0 || rad_tensor_numel(on) < rows ||
        rad_tensor_numel(gstate) < static_cast<int64_t>(max_slots) * n_gates * 2 ||
        rad_tensor_numel(rscores) < rows * n_gates ||
        rad_tensor_numel(ru) < rows * n_gates)
        return RAD_E_SHAPE;

    bw::drain_stale_error("bw_hc_token_gate_eval");
    cudaStream_t stream = bw::to_cuda_stream(s);
    constexpr int kT = 256;
    bw_hc_tgate_scores_kernel<kT><<<static_cast<unsigned>(rows), kT, 0, stream>>>(
        h->data, bw::make_view(h), static_cast<const float*>(gtbl->data),
        on->data, bw::make_view(on),
        static_cast<float*>(rscores->data), static_cast<float*>(ru->data),
        rows, n, hc, n_gates);
    const int rc = bw::check_cuda(cudaGetLastError());
    if (rc != RAD_OK) return rc;

    const int total_sg = max_slots * n_gates;
    const unsigned grid = static_cast<unsigned>((total_sg + 127) / 128);
    bw_hc_tgate_pid_kernel<<<grid, 128, 0, stream>>>(
        static_cast<const float*>(gtbl->data),
        on->data, bw::make_view(on),
        static_cast<const float*>(gstate->data),
        static_cast<const float*>(rscores->data), static_cast<float*>(ru->data),
        rows, n_gates, max_slots);
    return bw::check_cuda(cudaGetLastError());
}
