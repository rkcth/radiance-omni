/* r4d_qkv_norm_rope_i4r.hip -- per-head norms, rotary, and rotated i4r/i6r paged KV store in
 * one dispatch (Gemma 4 sliding h256 & full h512, plus h128).
 *
 * Matches libgeneric/gen_qkv_norm_rope.hip bit-for-bit on Q/K/V outputs and r4d_kv_i4r::store_head
 * / abi/rad_kv_i4r.h bit-for-bit on cached i4r/i6r bytes. */
#include "r4d.h"
#include "r4d_args.h"
#include "r4d_chain.h"
#include "r4d_common.h"
#include "r4d_emit.h"
#include "r4d_kv_i4r.h"
#include "rad_kv_i4r.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace {

constexpr uint32_t kWave = 32;

template <uint32_t HD>
__device__ __forceinline__ float head_ss(const uint16_t* __restrict__ x, uint32_t P, float* lds) {
    float ss = 0.0f;
    if (threadIdx.x < P)
        for (uint32_t i = threadIdx.x; i < HD; i += P) {
            const float v = bf16_to_f32(x[i]);
            ss += v * v;
        }
    ss = r4d_wave_sum(ss);
    const uint32_t lane = threadIdx.x & (kWave - 1), wave = threadIdx.x / kWave;
    if (lane == 0) lds[wave] = ss;
    __syncthreads();
    float s = 0.0f;
#pragma unroll
    for (uint32_t w = 0; w < HD / kWave; ++w) s += lds[w];
    return s;
}

template <uint32_t HD>
__device__ __forceinline__ void rotate(const uint16_t* __restrict__ nb, uint16_t* __restrict__ out,
                                       float p0, uint32_t rot, uint32_t nfreq, int den, float theta,
                                       uint16_t* __restrict__ st) {
    const uint32_t half = rot / 2, t = threadIdx.x;
    if (t < half) {
        float inv = 1.0f / powf(theta, (float)(2 * t) / (float)den);
        if (t >= nfreq) inv = 0.0f;
        const float ang = p0 * inv;
        float c, s;
        sincosf(ang, &s, &c);
        const float x0 = bf16_to_f32(nb[t]), x1 = bf16_to_f32(nb[t + half]);
        const uint16_t y0 = f32_to_bf16(x0 * c - x1 * s), y1 = f32_to_bf16(x0 * s + x1 * c);
        out[t]        = y0;
        out[t + half] = y1;
        if (st) { st[t] = y0; st[t + half] = y1; }
    }
    for (uint32_t i = rot + t; i < HD; i += HD) {
        out[i] = nb[i];
        if (st) st[i] = nb[i];
    }
}

template <uint32_t HD, bool VK, int K_BITS, int V_BITS>
__device__ __forceinline__ void qkv_norm_rope_i4r_body(
    uint16_t* __restrict__ q, uint16_t* __restrict__ k, uint16_t* __restrict__ v,
    const int32_t* __restrict__ pos, const void* __restrict__ qw, const void* __restrict__ kw,
    uint32_t nq, uint32_t nkv, uint32_t pq, uint32_t pk, uint32_t pv,
    uint32_t q_ld, uint32_t k_ld, uint32_t v_ld, float eps, float wadd,
    uint32_t rot, uint32_t nfreq, int den, float theta, float rscale, uint32_t n_pos,
    uint32_t m_rows, const int32_t* __restrict__ slot, void* __restrict__ kvc, uint32_t n_slot,
    uint32_t block_size, uint32_t n_blocks, int wf32, uint32_t vnorm, float wht_norm,
    int rot_mask) {
    constexpr int VPL = (int)HD / 32;
    __shared__ float l1[HD / kWave], l2[HD / kWave];
    __shared__ uint16_t nb[HD];
    __shared__ uint16_t sb[HD];
    __shared__ uint16_t vb[VK ? HD : 1];
    /* 1-D grid over (m, hh): avoids blockIdx.y on gfx12 where CWSR restores TTMP7 upper bits. */
    const uint32_t heads = nq + nkv + (VK ? 0u : nkv);
    const uint32_t m = blockIdx.x / heads, hh = blockIdx.x % heads, t = threadIdx.x;
    if (m >= m_rows) return;
    const float div = rscale != 0.0f ? rscale : 1.0f;
    const float p0 = m < n_pos ? (float)pos[m] / div : 0.0f;
    constexpr size_t ROW = (size_t)HD * (K_BITS + V_BITS) / 8 + 4;
    size_t base = 0;
    bool put = false;
    if (m < n_slot) {
        const int32_t sl = slot[m];
        if (sl >= 0 && (uint32_t)sl / block_size < n_blocks) {
            put = true;
            base = ((size_t)((uint32_t)sl / block_size) * nkv * block_size +
                    (size_t)((uint32_t)sl % block_size)) * ROW;
        }
    }
    const size_t head_step = (size_t)block_size * ROW;
    const int lane = (int)(t & 31u), wave = (int)(t >> 5);

    if (hh >= nq + nkv) {
        const uint32_t h = hh - nq - nkv;
        uint16_t* __restrict__ x = v + (size_t)m * v_ld + (size_t)h * HD;
        if (vnorm) {
            const float s = rsqrtf(head_ss<HD>(x, pv, l1) / (float)HD + eps);
            __syncthreads();
            for (uint32_t i = t; i < HD; i += HD) {
                const uint16_t y = f32_to_bf16(bf16_to_f32(x[i]) * s);
                x[i] = y;
                sb[i] = y;
            }
        } else {
            for (uint32_t i = t; i < HD; i += HD) sb[i] = x[i];
        }
        if (put) {
            __syncthreads();
            if (wave == 0) {
                float xv[VPL];
#pragma unroll
                for (int j = 0; j < VPL; ++j) xv[j] = bf16_to_f32(sb[lane * VPL + j]);
                uint8_t* r0 = (uint8_t*)kvc + base + (size_t)h * head_step;
                r4d_i4r::store_head_kv<(int)HD, V_BITS, K_BITS, V_BITS>(
                    xv, lane, 1, wht_norm, (rot_mask >> 1) & 1, r0, nullptr);
            }
        }
        return;
    }

    const bool isq = hh < nq;
    const uint32_t h = isq ? hh : hh - nq;
    uint16_t* __restrict__ x = isq ? q + (size_t)m * q_ld + (size_t)h * HD
                                   : k + (size_t)m * k_ld + (size_t)h * HD;
    const void* __restrict__ w = isq ? qw : kw;

    if (VK && !isq) {
        uint16_t* __restrict__ vo = v + (size_t)m * v_ld + (size_t)h * HD;
        const float sv = rsqrtf(head_ss<HD>(x, pv, l2) / (float)HD + eps);
        for (uint32_t i = t; i < HD; i += HD) {
            const uint16_t y = f32_to_bf16(bf16_to_f32(x[i]) * sv);
            vo[i] = y;
            vb[i] = y;
        }
    }
    const float s = rsqrtf(head_ss<HD>(x, isq ? pq : pk, l1) / (float)HD + eps);
    for (uint32_t i = t; i < HD; i += HD) {
        const float g = wf32 ? ((const float*)w)[i] : bf16_to_f32(((const uint16_t*)w)[i]);
        nb[i] = f32_to_bf16(bf16_to_f32(x[i]) * s * (g + wadd));
    }
    __syncthreads();
    uint16_t* const st = (!isq) ? sb : nullptr;
    if (m < n_pos) rotate<HD>(nb, x, p0, rot, nfreq, den, theta, st);
    else for (uint32_t i = t; i < HD; i += HD) { x[i] = nb[i]; if (st) st[i] = nb[i]; }
    if (!isq && put) {
        __syncthreads();
        uint8_t* r0 = (uint8_t*)kvc + base + (size_t)h * head_step;
        if (wave == 0) {
            float xk[VPL];
#pragma unroll
            for (int j = 0; j < VPL; ++j) xk[j] = bf16_to_f32(sb[lane * VPL + j]);
            r4d_i4r::store_head_kv<(int)HD, K_BITS, K_BITS, V_BITS>(
                xk, lane, 0, wht_norm, rot_mask & 1, r0, nullptr);
        } else if constexpr (VK) {
            if (wave == 1) {
                float xv[VPL];
#pragma unroll
                for (int j = 0; j < VPL; ++j) xv[j] = bf16_to_f32(vb[lane * VPL + j]);
                r4d_i4r::store_head_kv<(int)HD, V_BITS, K_BITS, V_BITS>(
                    xv, lane, 1, wht_norm, (rot_mask >> 1) & 1, r0, nullptr);
            }
        }
    }
}

#define R4D_QNR_I4R_PARAMS                                                                       \
    uint16_t* __restrict__ q, uint16_t* __restrict__ k, uint16_t* __restrict__ v,                \
    const int32_t* __restrict__ pos, const void* __restrict__ qw, const void* __restrict__ kw,   \
    uint32_t nq, uint32_t nkv, uint32_t pq, uint32_t pk, uint32_t pv,                            \
    uint32_t q_ld, uint32_t k_ld, uint32_t v_ld, float eps, float wadd,                          \
    uint32_t rot, uint32_t nfreq, int den, float theta, float rscale, uint32_t n_pos,            \
    uint32_t m_rows, const int32_t* __restrict__ slot, void* __restrict__ kvc, uint32_t n_slot,  \
    uint32_t block_size, uint32_t n_blocks, int wf32, uint32_t vnorm, float wht_norm,            \
    int rot_mask
#define R4D_QNR_I4R_ARGS                                                                         \
    q, k, v, pos, qw, kw, nq, nkv, pq, pk, pv, q_ld, k_ld, v_ld, eps, wadd, rot, nfreq, den,     \
    theta, rscale, n_pos, m_rows, slot, kvc, n_slot, block_size, n_blocks, wf32, vnorm,          \
    wht_norm, rot_mask

template <uint32_t HD, bool VK, int K_BITS, int V_BITS>
__global__ __launch_bounds__(HD) void qkv_norm_rope_i4r_kernel(R4D_QNR_I4R_PARAMS) {
    qkv_norm_rope_i4r_body<HD, VK, K_BITS, V_BITS>(R4D_QNR_I4R_ARGS);
}
template <uint32_t HD, bool VK, int K_BITS, int V_BITS>
__global__ __launch_bounds__(HD) void r4dchain_qkv_norm_rope_i4r(R4D_QNR_I4R_PARAMS) {
    r4d_chain_wait();
    qkv_norm_rope_i4r_body<HD, VK, K_BITS, V_BITS>(R4D_QNR_I4R_ARGS);
    r4d_chain_done();
}
#undef R4D_QNR_I4R_ARGS
#undef R4D_QNR_I4R_PARAMS

}  // namespace

enum { QNR_Q = 0, QNR_K, QNR_V, QNR_POS, QNR_QW, QNR_KW, QNR_SLOT, QNR_CACHE };

extern "C" int r4d_rad_qkv_norm_rope_kv_store_i4r(const RadArgs* a, RadStream stream) {
    const RadTensor* q  = r4d_opt(a, QNR_Q);
    const RadTensor* k  = r4d_opt(a, QNR_K);
    const RadTensor* v  = r4d_opt(a, QNR_V);
    const RadTensor* ps = r4d_opt(a, QNR_POS);
    const RadTensor* qw = r4d_opt(a, QNR_QW);
    const RadTensor* kw = r4d_opt(a, QNR_KW);
    const RadTensor* sm = r4d_opt(a, QNR_SLOT);
    const RadTensor* kv = r4d_opt(a, QNR_CACHE);
    if (!q || !k || !v || !sm || !kv) return R4D_NO(RAD_E_INVAL);
    if (!ps || !qw || !kw) return R4D_NO(RAD_E_UNSUPPORTED);
    if (q->dtype != RAD_BF16 || k->dtype != RAD_BF16 || v->dtype != RAD_BF16)
        return R4D_NO(RAD_E_DTYPE);
    if (ps->dtype != RAD_I32 || ps->rank != 1 || !r4d_contig(ps)) return R4D_NO(RAD_E_SHAPE);
    if (qw->dtype != kw->dtype || (qw->dtype != RAD_BF16 && qw->dtype != RAD_F32))
        return R4D_NO(RAD_E_DTYPE);
    if (sm->dtype != RAD_I32 || !r4d_contig(sm) || !r4d_contig(kv)) return R4D_NO(RAD_E_STRIDE);

    const char* kvd = r4d_gets(a, "kv_dtype");
    const uint32_t want = kvd ? rad_dtype_parse(kvd) : (uint32_t)RAD_DT_INVALID;
    const int k_bits = rad_kvr_k_bits(kv->dtype);
    const int v_bits = rad_kvr_v_bits(kv->dtype);
    if (!k_bits || !v_bits || kv->dtype != want) return R4D_NO(RAD_E_DTYPE);

    const long long hd  = r4d_geti_or(a, "head_dim", 0);
    const long long nq  = r4d_geti_or(a, "n_head", 0);
    const long long nkv = r4d_geti_or(a, "n_head_kv", 0);
    const long long rot = r4d_geti_or(a, "rotary_dim", hd);
    const long long vk  = r4d_geti_or(a, "v_from_k", 0);
    const long long vn  = r4d_geti_or(a, "v_norm", 1);
    const long long bs  = r4d_geti_or(a, "block_size", 0);
    if (hd != 128 && hd != 256 && hd != 512) return R4D_NO(RAD_E_SHAPE);
    if (vk && !vn) return R4D_NO(RAD_E_INVAL);
    if (nq < 0 || nkv <= 0 || rot < 0 || rot > hd || (rot & 1)) return R4D_NO(RAD_E_SHAPE);
    if (r4d_numel(qw) != hd || r4d_numel(kw) != hd) return R4D_NO(RAD_E_SHAPE);

    const long long rowe = rad_kvr_row_bytes_kv(hd, k_bits, v_bits);
    if (bs <= 0 || kv->rank != 4 || kv->shape[1] != nkv || kv->shape[2] != bs ||
        kv->shape[3] != rowe)
        return R4D_NO(RAD_E_SHAPE);

    const char* mode = r4d_gets(a, "mode");
    if (mode && std::strcmp(mode, "neox")) return R4D_NO(RAD_E_UNSUPPORTED);
    if (r4d_getf(a, "yarn_factor", 0.0) != 0.0) return R4D_NO(RAD_E_UNSUPPORTED);
    if (r4d_getf(a, "q_mult", 1.0) != 1.0) return R4D_NO(RAD_E_UNSUPPORTED);
    const char* lad = r4d_gets(a, "ladder");
    long long den = rot;
    if (lad) {
        if (!std::strcmp(lad, "head")) den = hd;
        else if (std::strcmp(lad, "rotary")) return R4D_NO(RAD_E_UNSUPPORTED);
    }
    const long long nfreq = rot / 2;
    const long long rot_l = (den == hd && rot < hd) ? hd : rot;

    long long M = 0, Mk = 0, Mv = 0;
    const long long q_ld = nq ? r4d_rows_pitch(q, nq * hd, &M) : 0;
    const long long k_ld = r4d_rows_pitch(k, nkv * hd, &Mk);
    const long long v_ld = r4d_rows_pitch(v, nkv * hd, &Mv);
    if (q_ld < 0 || k_ld < 0 || v_ld < 0) return R4D_NO(RAD_E_STRIDE);
    if (!nq) M = Mk;
    const long long Mp = r4d_numel(ps);
    const long long nslot = r4d_numel(sm);
    if (Mp <= 0 || M < Mp || Mk != M || Mv != M || nslot <= 0 || nslot > M)
        return R4D_NO(RAD_E_SHAPE);

    const uint32_t pq = nq ? (uint32_t)std::min<long long>(kR4dSumLanes, hd) : (uint32_t)hd;
    const uint32_t pk = (uint32_t)std::min<long long>(kR4dSumLanes, hd);
    const uint32_t pv = (uint32_t)std::min<long long>(256, hd);
    const float eps   = (float)r4d_getf(a, "eps", 1e-6);
    const float wadd  = (float)r4d_getf(a, "wadd", 0.0);
    const float theta = (float)r4d_getf(a, "theta", 10000.0);
    const float rsc   = (float)r4d_getf(a, "scale", 1.0);
    const int wf32    = (qw->dtype == RAD_F32) ? 1 : 0;
    const float wht_norm = rad_kv_i4r_norm((int)hd);
    const int rot_mask   = rad_kv_i4r_rot_mask();
    const uint32_t heads = (uint32_t)(nq + nkv + (vk ? 0 : nkv));
    const uint32_t grid_rows = r4d_cliff_rows((uint32_t)M, heads, (uint32_t)(hd / kWave));
    const dim3 grid(grid_rows * heads);
    const bool chain = r4d_geti_or(a, "chain", 0) != 0 && M <= 64;

    int emit_rc = RAD_OK;
#ifdef RAD_OMNI_ONLY
    if (!((k_bits == 4 && v_bits == 4) || (k_bits == 6 && v_bits == 6) ||
          (k_bits == 6 && v_bits == 4)))
        return R4D_NO(RAD_E_DTYPE);
#else
    if (!((k_bits == 4 && v_bits == 4) || (k_bits == 6 && v_bits == 6)))
        return R4D_NO(RAD_E_DTYPE);
#endif
#define R4D_QNR_E(HD, VK_, KB_, VB_, CH_)                                                        \
    emit_rc = R4D_EMIT(                                                                          \
        stream,                                                                                  \
        (CH_ ? r4dchain_qkv_norm_rope_i4r<HD, VK_, KB_, VB_>                                     \
             : qkv_norm_rope_i4r_kernel<HD, VK_, KB_, VB_>),                                     \
        grid, dim3(HD), 0, (uint16_t*)r4d_wp(q), (uint16_t*)r4d_wp(k), (uint16_t*)r4d_wp(v),     \
        (const int32_t*)r4d_p(ps), r4d_p(qw), r4d_p(kw), (uint32_t)nq, (uint32_t)nkv, pq, pk,    \
        pv, (uint32_t)q_ld, (uint32_t)k_ld, (uint32_t)v_ld, eps, wadd, (uint32_t)rot_l,          \
        (uint32_t)nfreq, (int)den, theta, rsc, (uint32_t)Mp, (uint32_t)M,                        \
        (const int32_t*)r4d_p(sm), r4d_wp(kv), (uint32_t)nslot, (uint32_t)bs,                    \
        (uint32_t)kv->shape[0], wf32, (uint32_t)(vn ? 1 : 0), wht_norm, rot_mask)
#ifdef RAD_OMNI_ONLY
#define R4D_QNR_B(HD, VK_)                                                                       \
    do {                                                                                         \
        if (k_bits == 6 && v_bits == 6) {                                                        \
            if (chain) R4D_QNR_E(HD, VK_, 6, 6, true);                                           \
            else       R4D_QNR_E(HD, VK_, 6, 6, false);                                          \
        } else if (k_bits == 6 && v_bits == 4) {                                                 \
            if (chain) R4D_QNR_E(HD, VK_, 6, 4, true);                                           \
            else       R4D_QNR_E(HD, VK_, 6, 4, false);                                          \
        } else {                                                                                 \
            if (chain) R4D_QNR_E(HD, VK_, 4, 4, true);                                           \
            else       R4D_QNR_E(HD, VK_, 4, 4, false);                                          \
        }                                                                                        \
    } while (0)
#else
#define R4D_QNR_B(HD, VK_)                                                                       \
    do {                                                                                         \
        if (k_bits == 6) {                                                                       \
            if (chain) R4D_QNR_E(HD, VK_, 6, 6, true);                                           \
            else       R4D_QNR_E(HD, VK_, 6, 6, false);                                          \
        } else {                                                                                 \
            if (chain) R4D_QNR_E(HD, VK_, 4, 4, true);                                           \
            else       R4D_QNR_E(HD, VK_, 4, 4, false);                                          \
        }                                                                                        \
    } while (0)
#endif
#define R4D_QNR_HD(HD)                                                                           \
    do { if (vk) R4D_QNR_B(HD, true); else R4D_QNR_B(HD, false); } while (0)
    if (hd == 128)      R4D_QNR_HD(128);
    else if (hd == 256) R4D_QNR_HD(256);
    else                R4D_QNR_HD(512);
#undef R4D_QNR_HD
#undef R4D_QNR_B
#undef R4D_QNR_E
    return emit_rc;
}
