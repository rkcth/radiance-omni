/* OMNI-ONLY — DO NOT UPSTREAM (Omni-Only: true (do not upstream))
 * bw_prokv.cu -- NVIDIA Ada (sm_89) & Blackwell (sm_120) CUDA kernels for Gemma-4 global-layer
 * lossless <bos> sink tokens and PRO-KV (arXiv:2612.19709, mu_K = mu_V * w_kn + V-centering).
 *
 * Implements all 4 Gemma-4 PRO-KV ops at head_dim = 512:
 *   - gemma4_prokv_update    (freezes per-sequence FP64-accumulated mu_V and mu_K = mu_V * w_kn on pos[0]==0)
 *   - gemma4_prokv_qnr_store (fused QKV RMSNorm + proportional RoPE + <bos> sink capture +
 *                             PRO-KV centering + paged KV store for bf16, i8, i4r, i6r, i6-4r)
 *   - attn_paged_prokv       (GQA-cooperative Split-KV FlashDecoding + SM120/SM89 Tensor-Core FA2
 *                             TC512 prefill & Split-KV verify with Kronecker H_64 mu_K fusion)
 *   - attn_paged_prokv_tree  (DFlash2 tree + linear verify for q_len <= 64, supporting d=7 & d=15)
 *
 * Portability & Graph-safety guarantees:
 *   - Zero GCC-only builtins (__builtin_*_overflow, __int128, _Float16, ext_vector_type),
 *     zero bare `long` in host-device kernel signatures (`int32_t`/`int64_t` only) for clean
 *     Windows `nvcc -ccbin cl.exe` compilation across sm_89 and sm_120.
 *   - Explicit zero-padded by-value kernel config structs (`static_assert` verified) for CUDA Graph
 *     `tape_diff` byte-exactness; static SMEM <= 44 KiB (zero `cudaFuncSetAttribute`).
 *   - Strict 4-byte alignment on rotated KV rows (NEVER `uint2` on odd `i4r`/`i6r`/`i6-4r` slots).
 */
#include "bw_plugin.h"

#ifdef RAD_OMNI_ONLY

#include "bw_common.cuh"
#include "bw_attn_logic.h"
#include "bw_kv_i4r.cuh"
#include "rad_builder.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace {

constexpr int     kProkvHd              = 512;
constexpr int     kProkvMaxSplits       = 64;
constexpr int64_t kProkvMaxScratchBytes = 32LL * 1024LL * 1024LL;
constexpr int     kProkvSplitStride     = kProkvHd + 4; /* 512 O + m + l + l_cent + pad (16B aligned) */

/* Per-(slot, kv_head) byte layout in RAD_KV_LINEAR prokv_state [n_states, nkv, 7, 512] i32:
 *   [0 * HD .. 1 * HD)  float    mu_k[512]
 *   [1 * HD .. 2 * HD)  float    mu_v[512]
 *   [2 * HD .. 4 * HD)  uint16_t sink_k[4][512]
 *   [4 * HD .. 6 * HD)  uint16_t sink_v[4][512]
 *   [6 * HD .. 7 * HD)  int32_t  flags (word 0)
 */
__device__ __forceinline__ uint8_t* pk_head_ptr(void* base, int64_t slot, int64_t kh,
                                                int64_t nkv, int64_t hd) {
    const size_t off = (static_cast<size_t>(slot) * static_cast<size_t>(nkv) +
                        static_cast<size_t>(kh)) *
                       static_cast<size_t>(RAD_PROKV_STATE_ROWS) *
                       static_cast<size_t>(hd) * sizeof(int32_t);
    return static_cast<uint8_t*>(base) + off;
}

__device__ __forceinline__ const uint8_t* pk_head_cptr(const void* base, int64_t slot, int64_t kh,
                                                       int64_t nkv, int64_t hd) {
    const size_t off = (static_cast<size_t>(slot) * static_cast<size_t>(nkv) +
                        static_cast<size_t>(kh)) *
                       static_cast<size_t>(RAD_PROKV_STATE_ROWS) *
                       static_cast<size_t>(hd) * sizeof(int32_t);
    return static_cast<const uint8_t*>(base) + off;
}

__device__ __forceinline__ float*          pk_mu_k(uint8_t* h)                      { return reinterpret_cast<float*>(h); }
__device__ __forceinline__ float*          pk_mu_v(uint8_t* h, int64_t hd)          { return reinterpret_cast<float*>(h + 4 * hd); }
__device__ __forceinline__ uint16_t*       pk_sink_k(uint8_t* h, int64_t hd, int j) { return reinterpret_cast<uint16_t*>(h + (8 + 2 * j) * hd); }
__device__ __forceinline__ uint16_t*       pk_sink_v(uint8_t* h, int64_t hd, int j) { return reinterpret_cast<uint16_t*>(h + (16 + 2 * j) * hd); }
__device__ __forceinline__ int32_t*        pk_flags(uint8_t* h, int64_t hd)         { return reinterpret_cast<int32_t*>(h + 24 * hd); }

__device__ __forceinline__ const float*    pk_mu_kc(const uint8_t* h)                      { return reinterpret_cast<const float*>(h); }
__device__ __forceinline__ const float*    pk_mu_vc(const uint8_t* h, int64_t hd)          { return reinterpret_cast<const float*>(h + 4 * hd); }
__device__ __forceinline__ const uint16_t* pk_sink_kc(const uint8_t* h, int64_t hd, int j) { return reinterpret_cast<const uint16_t*>(h + (8 + 2 * j) * hd); }
__device__ __forceinline__ const uint16_t* pk_sink_vc(const uint8_t* h, int64_t hd, int j) { return reinterpret_cast<const uint16_t*>(h + (16 + 2 * j) * hd); }
__device__ __forceinline__ const int32_t*  pk_flagsc(const uint8_t* h, int64_t hd)         { return reinterpret_cast<const int32_t*>(h + 24 * hd); }

__device__ __forceinline__ float pk_neg_inf() {
    return -__int_as_float(0x7f800000);
}

__device__ __forceinline__ float pk_nan_fmaxf(float a, float b) {
    return (isnan(a) || isnan(b)) ? NAN : fmaxf(a, b);
}

__device__ __forceinline__ uint32_t pk_pack_bf16x2(float lo, float hi) {
    return static_cast<uint32_t>(bw::f32_to_bf16(lo)) |
           (static_cast<uint32_t>(bw::f32_to_bf16(hi)) << 16);
}

__device__ __forceinline__ uint32_t pk_ld_u32_pair(const uint16_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 16);
}

__device__ __forceinline__ uint16_t pk_i8_to_bf16(int8_t v) {
    return static_cast<uint16_t>(__float_as_uint(static_cast<float>(v)) >> 16);
}

__device__ __forceinline__ float pk_load_i8_scale(const uint8_t* row_ptr, int64_t hd, int half) {
    const uint8_t* sp = row_ptr + 2 * hd + 2 * half;
    const uint16_t hs = static_cast<uint16_t>(sp[0]) | (static_cast<uint16_t>(sp[1]) << 8);
    return bw::f16_to_f32(hs);
}

__device__ __forceinline__ float pk_scale_p_v(float pv, float vs, float tile_vmax,
                                              float inv_vmax, bool tile_v_nonfinite) {
    if (tile_v_nonfinite) return (pv != 0.0f) ? (pv * vs) : 0.0f;
    if (inv_vmax > 0.0f)  return pv * (vs * inv_vmax);
    if (tile_vmax > 0.0f && isfinite(tile_vmax)) return pv * (vs / tile_vmax);
    return 0.0f;
}

__device__ __forceinline__ int pk_sv_swiz16(int d, int col) {
    return col ^ (((d >> 3) & 7) << 1);
}

__device__ __forceinline__ void pk_mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1));
#elif defined(__CUDA_ARCH__)
#error "pk_mma_m16n8k16_bf16 requires sm_80 or newer"
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

/* 64-point ascending-stride Sylvester FWHT across 32 lanes (2 elements/lane: 2*lane, 2*lane+1). */
__device__ __forceinline__ void pk_fwht64_pair(float& a, float& b, int lane) {
    {
        const float u = a, v = b;
        a = __fadd_rn(u, v);
        b = __fsub_rn(u, v);
    }
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const float pa = __shfl_xor_sync(0xffffffffu, a, d);
        const float pb = __shfl_xor_sync(0xffffffffu, b, d);
        const bool hi  = (lane & d) != 0;
        a = hi ? __fsub_rn(pa, a) : __fadd_rn(a, pa);
        b = hi ? __fsub_rn(pb, b) : __fadd_rn(b, pb);
    }
}

/* Binary search cu_seqlens [n_seq + 1] for token index m (handles empty sequences cleanly). */
__device__ __forceinline__ int64_t pk_find_seq_bs(const int32_t* __restrict__ cu, int64_t n_seq,
                                                  int64_t m) {
    int64_t lo = 0, hi = n_seq - 1;
    while (lo < hi) {
        const int64_t mid = (lo + hi) >> 1;
        if (m < static_cast<int64_t>(cu[mid + 1])) hi = mid;
        else                                       lo = mid + 1;
    }
    return lo;
}

__device__ __forceinline__ bool pk_row_in_cu(int64_t row, const int32_t* __restrict__ cu,
                                             int64_t n_seq, int64_t* seq_out,
                                             int64_t* q_start_out, int64_t* q_len_out) {
    const int64_t cu_beg = static_cast<int64_t>(cu[0]);
    const int64_t cu_end = static_cast<int64_t>(cu[n_seq]);
    if (row < cu_beg || row >= cu_end) return false;
    const int64_t seq = pk_find_seq_bs(cu, n_seq, row);
    const int64_t qs  = static_cast<int64_t>(cu[seq]);
    const int64_t qe  = static_cast<int64_t>(cu[seq + 1]);
    if (qe <= qs) return false;
    if (seq_out)     *seq_out     = seq;
    if (q_start_out) *q_start_out = qs;
    if (q_len_out)   *q_len_out   = qe - qs;
    return true;
}

__device__ __forceinline__ float pk_load_descale(const void* ptr, const bw::TensorView& tv,
                                                 int64_t nel, int64_t seq, int64_t kv_heads,
                                                 int64_t kvh) {
    if (!ptr || nel <= 0) return 1.0f;
    int64_t idx = 0;
    if (nel >= (seq + 1) * kv_heads) idx = seq * kv_heads + kvh;
    else if (nel >= kv_heads)        idx = kvh;
    return bw::ld_dt(tv.dtype, ptr, bw::offlin(tv, idx));
}

/* Host helper: validate prokv_state [n_states, nkv, 7, 512] RAD_I32 contiguous tensor. */
static inline bool pk_check_state(const RadTensor* st, int64_t nkv, int64_t hd) {
    if (!st || !st->data || st->dtype != RAD_I32 || st->rank != 4) return false;
    if (st->shape[0] <= 0 || st->shape[1] != nkv ||
        st->shape[2] != RAD_PROKV_STATE_ROWS || st->shape[3] != hd)
        return false;
    if (st->stride[3] != 1 || st->stride[2] != hd ||
        st->stride[1] != RAD_PROKV_STATE_ROWS * hd ||
        st->stride[0] != nkv * RAD_PROKV_STATE_ROWS * hd)
        return false;
    if ((reinterpret_cast<uintptr_t>(st->data) & 3u) != 0u) return false;
    return true;
}

/* Host helper: validate rank-1/2/3+ head tensor view (supports pitched fused-QKV column slices). */
static inline bool pk_head_view(const RadTensor* t, int64_t heads, int64_t hd,
                                int64_t* rows, int64_t* rs, int64_t* hs, int64_t* ds) {
    if (!t || !t->data || heads <= 0 || hd <= 0) return false;
    if (t->rank >= 3) {
        const uint32_t k = t->rank;
        if (t->shape[k - 1] != hd || t->shape[k - 2] != heads) return false;
        int64_t n = 1;
        for (uint32_t i = 0; i + 2 < k; ++i) {
            if (t->shape[i] < 0) return false;
            if (bw::bw_checked_mul_i64(n, t->shape[i], &n)) return false;
        }
        for (uint32_t i = 0; i + 3 < k; ++i) {
            if (t->shape[i] > 1 && t->stride[i] != t->stride[i + 1] * t->shape[i + 1]) return false;
        }
        *rows = n;
        *rs   = t->stride[k - 3];
        *hs   = t->stride[k - 2];
        *ds   = t->stride[k - 1];
        return true;
    }
    if (t->rank == 2) {
        int64_t cols = 0;
        if (t->shape[0] < 0 || bw::bw_checked_mul_i64(heads, hd, &cols) || t->shape[1] != cols)
            return false;
        int64_t hs_v = 0;
        if (bw::bw_checked_mul_i64(hd, t->stride[1], &hs_v)) return false;
        *rows = t->shape[0];
        *rs   = t->stride[0];
        *ds   = t->stride[1];
        *hs   = hs_v;
        return true;
    }
    if (t->rank == 1) {
        int64_t cols = 0, hs_v = 0, rs_v = 0;
        if (t->shape[0] < 0 || bw::bw_checked_mul_i64(heads, hd, &cols) || cols <= 0 ||
            (t->shape[0] % cols) != 0)
            return false;
        if (bw::bw_checked_mul_i64(hd, t->stride[0], &hs_v) ||
            bw::bw_checked_mul_i64(cols, t->stride[0], &rs_v))
            return false;
        *rows = t->shape[0] / cols;
        *ds   = t->stride[0];
        *hs   = hs_v;
        *rs   = rs_v;
        return true;
    }
    return false;
}

static inline int pk_kv_mode_from_dt(uint32_t dt) {
    switch (dt) {
        case RAD_BF16:  return 0;
        case RAD_I8:    return 2;
        case RAD_I4R:   return 3;
        case RAD_I6R:   return 4;
        case RAD_I6_4R: return 5;
        default:        return -1;
    }
}

/* ================================================================== 1. gemma4_prokv_update */

struct ProkvUpdateCfg {
    int64_t  n_seq;
    int64_t  nkv;
    int64_t  n_states;
    int64_t  m_rows;
    int64_t  k_rs;
    int64_t  k_hs;
    int64_t  k_ds;
    int64_t  kw_ds;
    int64_t  sidx_rs;
    float    eps;
    float    wadd;
    int32_t  n_sink;
    int32_t  prokv;
    int32_t  wf32;
    int32_t  pad0;
};
static_assert(sizeof(ProkvUpdateCfg) == 9 * sizeof(int64_t) + 2 * sizeof(float) + 4 * sizeof(int32_t),
              "ProkvUpdateCfg must have zero implicit padding");
static_assert(std::is_trivially_copyable<ProkvUpdateCfg>::value,
              "ProkvUpdateCfg must be trivially copyable");

__global__ __launch_bounds__(kProkvHd)
void bw_prokv_update_kernel(const uint16_t* __restrict__ k,
                            const void* __restrict__ kw,
                            const int32_t* __restrict__ pos,
                            const int32_t* __restrict__ cu,
                            const int32_t* __restrict__ sidx,
                            int32_t* __restrict__ st,
                            ProkvUpdateCfg cfg) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x);
    const int64_t s   = idx / cfg.nkv;
    const int64_t kh  = idx % cfg.nkv;
    const int32_t t   = static_cast<int32_t>(threadIdx.x);
    if (s >= cfg.n_seq) return;

    const int64_t slot = static_cast<int64_t>(sidx[s * cfg.sidx_rs]);
    if (slot < 0 || slot >= cfg.n_states) return;

    const int64_t r0 = static_cast<int64_t>(cu[s]);
    int64_t       r1 = static_cast<int64_t>(cu[s + 1]);
    if (r1 > cfg.m_rows) r1 = cfg.m_rows;
    if (r0 < 0 || r0 >= cfg.m_rows || r0 >= r1) return;

    /* Fail closed: only compute/reset PRO-KV state on a fresh chunk starting at pos 0.
     * Subsequent chunks and prefix-resumed suffixes keep frozen state (or remain inactive). */
    if (pos[r0] != 0) return;

    uint8_t* hp = pk_head_ptr(st, slot, kh, cfg.nkv, kProkvHd);
    int32_t* fl = pk_flags(hp, kProkvHd);
    if (!cfg.prokv) {
        if (t == 0) *fl = RAD_PROKV_F_FROZEN;
        return;
    }

    double acc = 0.0;
    int64_t cnt = 0;
    for (int64_t r = r0; r < r1; ++r) {
        if (static_cast<int64_t>(pos[r]) < static_cast<int64_t>(cfg.n_sink)) continue;
        const float x  = bw::bf16_to_f32(k[r * cfg.k_rs + kh * cfg.k_hs + static_cast<int64_t>(t) * cfg.k_ds]);
        const float ss = bw::block_sum_f32<kProkvHd>(x * x);
        const float sv = 1.0f / sqrtf(ss / static_cast<float>(kProkvHd) + cfg.eps);
        const float vn = bw::bf16_to_f32(bw::f32_to_bf16(x * sv));
        acc += static_cast<double>(vn);
        ++cnt;
    }

    float* muk = pk_mu_k(hp);
    float* muv = pk_mu_v(hp, kProkvHd);
    if (cnt > 0) {
        const float mv = static_cast<float>(acc / static_cast<double>(cnt));
        const int64_t kw_i = static_cast<int64_t>(t) * cfg.kw_ds;
        const float wk = (cfg.wf32 ? static_cast<const float*>(kw)[kw_i]
                                   : bw::bf16_to_f32(static_cast<const uint16_t*>(kw)[kw_i])) + cfg.wadd;
        muv[t] = mv;
        muk[t] = mv * wk;
        __threadfence_block();
        __syncthreads();
        if (t == 0) *fl = (RAD_PROKV_F_FROZEN | RAD_PROKV_F_ACTIVE);
    } else {
        muv[t] = 0.0f;
        muk[t] = 0.0f;
        __threadfence_block();
        __syncthreads();
        if (t == 0) *fl = RAD_PROKV_F_FROZEN;
    }
}

/* ================================================================== 2. gemma4_prokv_qnr_store */

struct ProkvQnrCfg {
    int64_t  m_rows;
    int64_t  nq;
    int64_t  nkv;
    int64_t  n_seq;
    int64_t  n_states;
    int64_t  n_blocks;
    int64_t  block_size;
    int64_t  q_rs, q_hs, q_ds;
    int64_t  k_rs, k_hs, k_ds;
    int64_t  v_rs, v_hs, v_ds;
    int64_t  qw_ds, kw_ds;
    int64_t  kv_sb, kv_sh, kv_so, kv_sd;
    int64_t  sidx_rs;
    float    eps;
    float    wadd;
    float    theta;
    float    rscale;
    float    wht_norm;
    int32_t  nfreq;
    int32_t  den;
    int32_t  qw_f32;
    int32_t  kw_f32;
    int32_t  n_sink;
    int32_t  prokv;
    int32_t  rot_mask;
};
static_assert(sizeof(ProkvQnrCfg) == 23 * sizeof(int64_t) + 5 * sizeof(float) + 7 * sizeof(int32_t),
              "ProkvQnrCfg must have zero implicit padding");
static_assert(std::is_trivially_copyable<ProkvQnrCfg>::value,
              "ProkvQnrCfg must be trivially copyable");

template <int KV_MODE>
__global__ __launch_bounds__(kProkvHd)
void bw_prokv_qnr_store_kernel(uint16_t* __restrict__ q,
                               uint16_t* __restrict__ k,
                               uint16_t* __restrict__ v,
                               const int32_t* __restrict__ pos,
                               const void* __restrict__ qw,
                               const void* __restrict__ kw,
                               const int32_t* __restrict__ slot_map,
                               void* __restrict__ kvc,
                               const int32_t* __restrict__ cu,
                               const int32_t* __restrict__ seqused,
                               const int32_t* __restrict__ sidx,
                               int32_t* __restrict__ st,
                               ProkvQnrCfg cfg) {
    constexpr int HD     = kProkvHd;
    constexpr int HALF   = HD / 2;
    constexpr int VPL    = HD / 32;
    constexpr int K_BITS = (KV_MODE == 4 || KV_MODE == 5) ? 6 : (KV_MODE == 3 ? 4 : 0);
    constexpr int V_BITS = (KV_MODE == 4) ? 6 : ((KV_MODE == 3 || KV_MODE == 5) ? 4 : 0);

    __shared__ float   s_k[HD];
    __shared__ float   s_v[HD];
    __shared__ float   s_tmp[HD];
    __shared__ int32_t s_flags;

    const int64_t heads = cfg.nq + cfg.nkv;
    const int64_t blk_i = static_cast<int64_t>(blockIdx.x);
    const int64_t m     = blk_i / heads;
    const int64_t hh    = blk_i % heads;
    const int32_t t     = static_cast<int32_t>(threadIdx.x);
    if (m >= cfg.m_rows) return;

    const float div = (cfg.rscale != 0.0f) ? cfg.rscale : 1.0f;
    const float p0  = static_cast<float>(pos[m]) / div;

    if (hh < cfg.nq) {
        const int64_t qb = m * cfg.q_rs + hh * cfg.q_hs;
        const float xv   = bw::bf16_to_f32(q[qb + static_cast<int64_t>(t) * cfg.q_ds]);
        const float ss   = bw::block_sum_f32<HD>(xv * xv);
        const float sc   = 1.0f / sqrtf(ss / static_cast<float>(HD) + cfg.eps);
        const int64_t wi = static_cast<int64_t>(t) * cfg.qw_ds;
        const float g    = (cfg.qw_f32 ? static_cast<const float*>(qw)[wi]
                                       : bw::bf16_to_f32(static_cast<const uint16_t*>(qw)[wi])) + cfg.wadd;
        s_tmp[t] = bw::bf16_to_f32(bw::f32_to_bf16(xv * sc * g));
        __syncthreads();
        if (t < HALF) {
            const float inv = (t < cfg.nfreq)
                            ? (1.0f / powf(cfg.theta, static_cast<float>(2 * t) / static_cast<float>(cfg.den)))
                            : 0.0f;
            float sn, cs;
            sincosf(p0 * inv, &sn, &cs);
            const float x0 = s_tmp[t];
            const float x1 = s_tmp[t + HALF];
            q[qb + static_cast<int64_t>(t) * cfg.q_ds]        = bw::f32_to_bf16(x0 * cs - x1 * sn);
            q[qb + static_cast<int64_t>(t + HALF) * cfg.q_ds] = bw::f32_to_bf16(x0 * sn + x1 * cs);
        }
        return;
    }

    const int64_t h  = hh - cfg.nq;
    const int64_t kb = m * cfg.k_rs + h * cfg.k_hs;
    const int64_t vb = m * cfg.v_rs + h * cfg.v_hs;

    const float xraw = bw::bf16_to_f32(k[kb + static_cast<int64_t>(t) * cfg.k_ds]);
    const float ss   = bw::block_sum_f32<HD>(xraw * xraw);
    const float sc   = 1.0f / sqrtf(ss / static_cast<float>(HD) + cfg.eps);

    const uint16_t v_b16 = bw::f32_to_bf16(xraw * sc);
    v[vb + static_cast<int64_t>(t) * cfg.v_ds] = v_b16;
    const float v_norm = bw::bf16_to_f32(v_b16);

    const int64_t wi = static_cast<int64_t>(t) * cfg.kw_ds;
    const float g    = (cfg.kw_f32 ? static_cast<const float*>(kw)[wi]
                                   : bw::bf16_to_f32(static_cast<const uint16_t*>(kw)[wi])) + cfg.wadd;
    const uint16_t k_b16 = bw::f32_to_bf16(xraw * sc * g);
    const float k_norm   = bw::bf16_to_f32(k_b16);
    s_tmp[t] = k_norm;
    __syncthreads();

    /* Uncentered rotated K (written back to k and kept for sink / uncentered store).
     * Keep (cos_t, sin_t) in registers so do_center reuses them with zero duplicate powf/sincosf. */
    float cos_t = 1.0f, sin_t = 0.0f;
    if (t < HALF) {
        const float inv = (t < cfg.nfreq)
                        ? (1.0f / powf(cfg.theta, static_cast<float>(2 * t) / static_cast<float>(cfg.den)))
                        : 0.0f;
        sincosf(p0 * inv, &sin_t, &cos_t);
        const float x0 = s_tmp[t];
        const float x1 = s_tmp[t + HALF];
        const uint16_t y0 = bw::f32_to_bf16(x0 * cos_t - x1 * sin_t);
        const uint16_t y1 = bw::f32_to_bf16(x0 * sin_t + x1 * cos_t);
        k[kb + static_cast<int64_t>(t) * cfg.k_ds]        = y0;
        k[kb + static_cast<int64_t>(t + HALF) * cfg.k_ds] = y1;
        s_k[t]        = bw::bf16_to_f32(y0);
        s_k[t + HALF] = bw::bf16_to_f32(y1);
    }
    s_v[t] = v_norm;
    __syncthreads();

    const int64_t sl = static_cast<int64_t>(slot_map[m]);
    const bool put = (sl >= 0 && (sl / cfg.block_size) < cfg.n_blocks);

    const bool in_cu = (m >= static_cast<int64_t>(cu[0]) && m < static_cast<int64_t>(cu[cfg.n_seq]));
    uint8_t* hp = nullptr;
    int64_t kv_pos = -1;
    int64_t rel = 0;
    if (in_cu) {
        const int64_t seq  = pk_find_seq_bs(cu, cfg.n_seq, m);
        const int64_t qlen = static_cast<int64_t>(cu[seq + 1]) - static_cast<int64_t>(cu[seq]);
        rel                = m - static_cast<int64_t>(cu[seq]);
        kv_pos             = static_cast<int64_t>(seqused[seq]) - qlen + rel;
        const int64_t st_slot = static_cast<int64_t>(sidx[seq * cfg.sidx_rs]);
        if (st_slot >= 0 && st_slot < cfg.n_states) {
            hp = pk_head_ptr(st, st_slot, h, cfg.nkv, HD);
        }
    }
    /* Read flags via atomicOr(..., 0) once per CTA to avoid PTX non-atomic/atomic data races
     * with sibling sink CTAs executing atomicOr on the same (st_slot, h) flags word. */
    if (t == 0) {
        s_flags = hp ? atomicOr(pk_flags(hp, HD), 0) : 0;
    }
    __syncthreads();
    const int32_t flags = s_flags;

    /* Never capture unaccepted speculative draft branches (tbase > 0 && rel > 0) or
     * masked-out tokens (slot_mapping < 0) into the lossless <bos> sink slots. */
    const bool sink_safe = put && ((kv_pos - rel == 0) || (rel == 0));
    const bool do_sink   = (hp != nullptr && sink_safe && cfg.n_sink > 0 &&
                            kv_pos >= 0 && kv_pos < static_cast<int64_t>(cfg.n_sink));
    const bool do_center = (hp != nullptr && cfg.prokv != 0 && !do_sink &&
                            (flags & RAD_PROKV_F_ACTIVE) != 0);

    if (do_sink) {
        pk_sink_k(hp, HD, static_cast<int>(kv_pos))[t] = bw::f32_to_bf16(s_k[t]);
        pk_sink_v(hp, HD, static_cast<int>(kv_pos))[t] = v_b16;
        __threadfence();
        __syncthreads();
        if (t == 0) atomicOr(pk_flags(hp, HD), 1 << (4 + static_cast<int>(kv_pos)));
    } else if (do_center) {
        const float* muk = pk_mu_k(hp);
        const float* muv = pk_mu_v(hp, HD);
        s_tmp[t] = k_norm - muk[t];
        s_v[t]   = v_norm - muv[t];
        __syncthreads();
        if (t < HALF) {
            const float x0 = s_tmp[t];
            const float x1 = s_tmp[t + HALF];
            s_k[t]        = x0 * cos_t - x1 * sin_t;
            s_k[t + HALF] = x0 * sin_t + x1 * cos_t;
        }
        __syncthreads();
    }

    if (!put) return;
    const int64_t blk = sl / cfg.block_size;
    const int64_t off = sl % cfg.block_size;
    const int64_t kv_base = blk * cfg.kv_sb + h * cfg.kv_sh + off * cfg.kv_so;

    if constexpr (KV_MODE == 0) {
        uint16_t* dst = static_cast<uint16_t*>(kvc);
        dst[kv_base + static_cast<int64_t>(t) * cfg.kv_sd]        = bw::f32_to_bf16(s_k[t]);
        dst[kv_base + static_cast<int64_t>(HD + t) * cfg.kv_sd]   = bw::f32_to_bf16(s_v[t]);
    } else if constexpr (KV_MODE == 2) {
        uint8_t* r0 = static_cast<uint8_t*>(kvc) + kv_base;
        const float amk = bw::block_max_f32<HD>(fabsf(s_k[t]));
        const float amv = bw::block_max_f32<HD>(fabsf(s_v[t]));
        const uint16_t h16k = bw::f32_to_f16(fminf(amk / 127.0f, 515.0f));
        const uint16_t h16v = bw::f32_to_f16(fminf(amv / 127.0f, 515.0f));
        const float sck = bw::f16_to_f32(h16k);
        const float scv = bw::f16_to_f32(h16v);
        const float rk  = (sck > 0.0f) ? rintf(s_k[t] / sck) : 0.0f;
        const float rv  = (scv > 0.0f) ? rintf(s_v[t] / scv) : 0.0f;
        reinterpret_cast<int8_t*>(r0)[t]      = static_cast<int8_t>(fminf(fmaxf(rk, -127.0f), 127.0f));
        reinterpret_cast<int8_t*>(r0)[HD + t] = static_cast<int8_t>(fminf(fmaxf(rv, -127.0f), 127.0f));
        if (t == 0) {
            r0[2 * HD + 0] = static_cast<uint8_t>(h16k & 0xFFu);
            r0[2 * HD + 1] = static_cast<uint8_t>(h16k >> 8);
            r0[2 * HD + 2] = static_cast<uint8_t>(h16v & 0xFFu);
            r0[2 * HD + 3] = static_cast<uint8_t>(h16v >> 8);
        }
    } else {
        uint8_t* r0 = static_cast<uint8_t*>(kvc) + kv_base;
        const int lane = t & 31;
        const int wid  = t >> 5;
        if (wid == 0) {
            float xkv[VPL];
#pragma unroll
            for (int j = 0; j < VPL; ++j) xkv[j] = s_k[lane * VPL + j];
            bw_kvr::store_head_kv<HD, K_BITS, V_BITS, 0>(
                xkv, lane, cfg.wht_norm, cfg.rot_mask & 1, r0, nullptr);
        } else if (wid == 1) {
            float xkv[VPL];
#pragma unroll
            for (int j = 0; j < VPL; ++j) xkv[j] = s_v[lane * VPL + j];
            bw_kvr::store_head_kv<HD, K_BITS, V_BITS, 1>(
                xkv, lane, cfg.wht_norm, (cfg.rot_mask >> 1) & 1, r0, nullptr);
        }
    }
}

/* ================================================================== 3 & 4. attn_paged_prokv[_tree] */

struct ProkvAttnCfg {
    int64_t  rows;
    int64_t  n_seq;
    int64_t  fixed_q_len;
    int64_t  q_heads;
    int64_t  kv_heads;
    int64_t  gqa;
    int64_t  max_blocks;
    int64_t  bt_rs;
    int64_t  bt_cs;
    int64_t  q_rs, q_hs, q_ds;
    int64_t  o_rs, o_hs, o_ds;
    int64_t  kv_blocks;
    int64_t  kv_sb, kv_sh, kv_so, kv_sd;
    int64_t  sidx_rs;
    int64_t  n_states;
    int64_t  kdes_nel;
    int64_t  vdes_nel;
    bw::TensorView kdes_v;
    bw::TensorView vdes_v;
    float    scale;
    float    theta;
    float    rscale;
    float    wht_norm;
    int32_t  causal;
    int32_t  window;
    int32_t  n_sink;
    int32_t  prokv;
    int32_t  nfreq;
    int32_t  den;
    int32_t  n_splits;
    int32_t  rot_mask;
    int32_t  has_kdes;
    int32_t  has_vdes;
    int32_t  has_tpar;
    int32_t  pad0;
};
static_assert(sizeof(ProkvAttnCfg) == 24 * sizeof(int64_t) + 2 * sizeof(bw::TensorView) +
                                          4 * sizeof(float) + 12 * sizeof(int32_t),
              "ProkvAttnCfg must have zero implicit padding");
static_assert(std::is_trivially_copyable<ProkvAttnCfg>::value,
              "ProkvAttnCfg must be trivially copyable");

struct ProkvQueryBounds {
    int64_t  seq;
    int64_t  q_start;
    int64_t  q_len_s;
    int64_t  ctx_len;
    int64_t  k_lo;
    int64_t  k_hi;
    int64_t  base;
    uint64_t tmask;
    int32_t  tree;
    int32_t  valid;
};

__device__ __forceinline__ ProkvQueryBounds pk_compute_query_bounds(
    int64_t row, const int32_t* __restrict__ seqused,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ tpar,
    const ProkvAttnCfg& cfg) {
    ProkvQueryBounds qb{};
    qb.valid = 0;

    int64_t seq = 0, q_start = 0, q_len_s = cfg.fixed_q_len;
    if (cu_seqlens) {
        if (!pk_row_in_cu(row, cu_seqlens, cfg.n_seq, &seq, &q_start, &q_len_s)) return qb;
    } else {
        seq     = row / cfg.fixed_q_len;
        q_start = seq * cfg.fixed_q_len;
        q_len_s = cfg.fixed_q_len;
    }

    const int64_t qi      = row - q_start;
    const int64_t ctx_len = static_cast<int64_t>(seqused[seq]);
    const int64_t max_ctx = cfg.max_blocks * 16;
    const int64_t base    = ctx_len - q_len_s;
    const int64_t q_pos   = base + qi;

    int32_t  tree  = 0;
    uint64_t tmask = 0;
    int64_t  tdep  = 0;
    if (cfg.has_tpar && tpar && qi >= 0 && qi < 64) {
        int32_t pj = tpar[row];
        if (pj != -2) {
            tree  = 1;
            tmask = 1ull << qi;
            for (int64_t at = qi; pj >= 0 && static_cast<int64_t>(pj) < at; ) {
                tmask |= 1ull << pj;
                ++tdep;
                at = static_cast<int64_t>(pj);
                pj = tpar[q_start + pj];
            }
        }
    }
    const int64_t wpos = tree ? (base + tdep) : q_pos;

    int64_t k_lo = 0;
    int64_t k_hi = cfg.causal ? (q_pos + 1) : ctx_len;
    if (k_hi > ctx_len) k_hi = ctx_len;
    if (cfg.window > 0) {
        const int64_t w_lo = wpos - static_cast<int64_t>(cfg.window) + 1;
        if (w_lo > k_lo) k_lo = w_lo;
        if (!cfg.causal) {
            const int64_t w_hi = wpos + static_cast<int64_t>(cfg.window);
            if (w_hi < k_hi) k_hi = w_hi;
        }
    }
    if (k_lo < 0)       k_lo = 0;
    if (k_hi < 0)       k_hi = 0;
    if (k_hi > max_ctx) k_hi = max_ctx;
    if (k_lo > k_hi)    k_lo = k_hi;

    qb.seq     = seq;
    qb.q_start = q_start;
    qb.q_len_s = q_len_s;
    qb.ctx_len = ctx_len;
    qb.k_lo    = (ctx_len > 0) ? k_lo : 0;
    qb.k_hi    = (ctx_len > 0) ? k_hi : 0;
    qb.base    = base;
    qb.tmask   = tmask;
    qb.tree    = tree;
    qb.valid   = 1;
    return qb;
}

template <int KV_MODE>
__device__ __forceinline__ void pk_unpack_kv_lane(const void* kv, int64_t kv_row, int64_t kv_sd,
                                                  int half, int lane, float (&out)[16]) {
    constexpr int HD     = kProkvHd;
    constexpr int K_BITS = (KV_MODE == 4 || KV_MODE == 5) ? 6 : (KV_MODE == 3 ? 4 : 0);
    constexpr int V_BITS = (KV_MODE == 4) ? 6 : ((KV_MODE == 3 || KV_MODE == 5) ? 4 : 0);
    if constexpr (KV_MODE >= 3) {
        const uint8_t* rp = static_cast<const uint8_t*>(kv) + kv_row;
        if (half == 0) bw_kvr::unpack_lane_kv<HD, K_BITS, V_BITS, 0>(rp, lane, out);
        else           bw_kvr::unpack_lane_kv<HD, K_BITS, V_BITS, 1>(rp, lane, out);
    } else if constexpr (KV_MODE == 2) {
        const uint8_t* rp = static_cast<const uint8_t*>(kv) + kv_row;
        const float sc = pk_load_i8_scale(rp, HD, half);
        const int8_t* p = reinterpret_cast<const int8_t*>(rp) + half * HD + lane * 16;
#pragma unroll
        for (int j = 0; j < 16; ++j) out[j] = static_cast<float>(p[j]) * sc;
    } else {
        const uint16_t* kv16 = static_cast<const uint16_t*>(kv);
        const int64_t hbase  = kv_row + (half ? static_cast<int64_t>(HD) : 0) * kv_sd;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            out[j] = bw::bf16_to_f32(kv16[hbase + static_cast<int64_t>(lane * 16 + j) * kv_sd]);
        }
    }
}

/* ---- Regime A: GQA-Cooperative Split-KV FlashDecoding (decode & low-grid tree verify) ---- */
template <int KV_MODE, bool TREE>
__global__ __launch_bounds__(512, 1)
void bw_prokv_gqa_kernel(const uint16_t* __restrict__ q,
                         const void* __restrict__ kv,
                         const int32_t* __restrict__ block_table,
                         const int32_t* __restrict__ seqused,
                         const void* __restrict__ k_descale,
                         const void* __restrict__ v_descale,
                         const int32_t* __restrict__ cu_seqlens,
                         const int32_t* __restrict__ tpar,
                         const int32_t* __restrict__ sidx,
                         const int32_t* __restrict__ st,
                         uint16_t* __restrict__ out,
                         float* __restrict__ scratch,
                         ProkvAttnCfg cfg) {
    constexpr int HD  = kProkvHd;
    constexpr int VPL = HD / 32; /* 16 */

    const int64_t blk  = static_cast<int64_t>(blockIdx.x);
    const int64_t sp   = blk % cfg.n_splits;
    const int64_t rkvh = blk / cfg.n_splits;
    const int64_t kvh  = rkvh % cfg.kv_heads;
    const int64_t row  = rkvh / cfg.kv_heads;
    if (row >= cfg.rows) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int n_thr = static_cast<int>(blockDim.x);
    const int64_t qh       = kvh * cfg.gqa + wid;
    const int64_t head_idx = row * cfg.q_heads + qh;

    const ProkvQueryBounds qb = pk_compute_query_bounds(row, seqused, cu_seqlens, tpar, cfg);
    if (!qb.valid) {
        if (cfg.n_splits > 1 && lane == 0) {
            float* dst = scratch + (head_idx * cfg.n_splits + sp) * kProkvSplitStride;
            dst[HD]     = pk_neg_inf();
            dst[HD + 1] = 0.0f;
            dst[HD + 2] = 0.0f;
        }
        return;
    }

    int64_t s_lo = qb.k_lo;
    int64_t s_hi = qb.k_hi;
    if (cfg.n_splits > 1) {
        const int64_t span  = (qb.k_hi > qb.k_lo) ? (qb.k_hi - qb.k_lo) : 0;
        const int64_t chunk = (span + cfg.n_splits - 1) / cfg.n_splits;
        s_lo = qb.k_lo + sp * chunk;
        s_hi = (s_lo + chunk < qb.k_hi) ? (s_lo + chunk) : qb.k_hi;
        if (s_lo >= s_hi) {
            if (lane == 0) {
                float* dst = scratch + (head_idx * cfg.n_splits + sp) * kProkvSplitStride;
                dst[HD]     = pk_neg_inf();
                dst[HD + 1] = 0.0f;
                dst[HD + 2] = 0.0f;
            }
            return;
        }
    }

    /* Transposed SMEM [j * 32 + lane] for 0-way bank conflicts; s_muk shares storage with s_k. */
    __shared__ union {
        float k[VPL * 32];
        float muk[HD];
    } u_sk;
    __shared__ float   s_v[VPL * 32];
    __shared__ float   s_invf[64];
    __shared__ float   s_cstep[64];
    __shared__ float   s_sstep[64];
    __shared__ int32_t s_tdepth[TREE ? 64 : 1];

    const int64_t st_slot = static_cast<int64_t>(sidx[qb.seq * cfg.sidx_rs]);
    const uint8_t* hp     = (st_slot >= 0 && st_slot < cfg.n_states)
                          ? pk_head_cptr(st, st_slot, kvh, cfg.kv_heads, HD)
                          : nullptr;
    const int32_t flags   = hp ? *pk_flagsc(hp, HD) : 0;
    const bool mu_act     = (hp != nullptr && cfg.prokv != 0 && (flags & RAD_PROKV_F_ACTIVE) != 0);
    const bool has_sink   = (hp != nullptr && cfg.n_sink > 0);
    const float div       = (cfg.rscale != 0.0f) ? cfg.rscale : 1.0f;

    if (mu_act) {
        const float* muk_g = pk_mu_kc(hp);
        for (int d = tid; d < HD; d += n_thr) u_sk.muk[d] = muk_g[d];
        for (int i = tid; i < 64; i += n_thr) {
            if (i < cfg.nfreq) {
                const float iv = (1.0f / powf(cfg.theta, static_cast<float>(2 * i) / static_cast<float>(cfg.den))) / div;
                float sn, cs;
                sincosf(iv, &sn, &cs);
                s_invf[i]  = iv;
                s_cstep[i] = cs;
                s_sstep[i] = sn;
            } else {
                s_invf[i]  = 0.0f;
                s_cstep[i] = 1.0f;
                s_sstep[i] = 0.0f;
            }
        }
    }
    if constexpr (TREE) {
        if (cfg.has_tpar && tpar) {
            const int64_t nst = (qb.q_len_s < 64) ? qb.q_len_s : 64;
            for (int r = tid; r < 64; r += n_thr) {
                int32_t par = (static_cast<int64_t>(r) < nst) ? tpar[qb.q_start + r] : -2;
                if (par != -2) {
                    int32_t dep = 0;
                    for (int at = r; par >= 0 && par < at; ) {
                        ++dep;
                        at  = par;
                        par = tpar[qb.q_start + par];
                    }
                    s_tdepth[r] = static_cast<int32_t>(qb.base) + dep;
                } else {
                    s_tdepth[r] = static_cast<int32_t>(qb.base) + r;
                }
            }
        }
    }
    __syncthreads();

    const uint16_t* q_ptr = q + row * cfg.q_rs + qh * cfg.q_hs;
    float q_reg[VPL];
    float acc[VPL];
#pragma unroll
    for (int j = 0; j < VPL; ++j) {
        q_reg[j] = bw::bf16_to_f32(q_ptr[static_cast<int64_t>(lane * VPL + j) * cfg.q_ds]);
        acc[j]   = 0.0f;
    }

    /* Compute PRO-KV A_rot, B_rot, C_unrot in UNROTATED basis BEFORE forward WHT! */
    float A_rot0 = 0.0f, B_rot0 = 0.0f, A_rot1 = 0.0f, B_rot1 = 0.0f, C_unrot = 0.0f;
    if (mu_act) {
        float c_part = 0.0f;
#pragma unroll
        for (int j = 0; j < VPL; ++j) {
            const int d = lane * VPL + j;
            const bool is_rot = (d < cfg.nfreq) || (d >= 256 && d < 256 + cfg.nfreq);
            if (!is_rot) c_part = fmaf(q_reg[j], u_sk.muk[d], c_part);
        }
        C_unrot = bw::warp_sum_f32(c_part);

        const int p0 = lane * 2;
        const int p1 = p0 + 1;
        if (p0 < cfg.nfreq) {
            const float q0 = bw::bf16_to_f32(q_ptr[static_cast<int64_t>(p0) * cfg.q_ds]);
            const float q1 = bw::bf16_to_f32(q_ptr[static_cast<int64_t>(256 + p0) * cfg.q_ds]);
            const float m0 = u_sk.muk[p0];
            const float m1 = u_sk.muk[256 + p0];
            A_rot0 = fmaf(q0, m0, q1 * m1);
            B_rot0 = fmaf(-q0, m1, q1 * m0);
        }
        if (p1 < cfg.nfreq) {
            const float q0 = bw::bf16_to_f32(q_ptr[static_cast<int64_t>(p1) * cfg.q_ds]);
            const float q1 = bw::bf16_to_f32(q_ptr[static_cast<int64_t>(256 + p1) * cfg.q_ds]);
            const float m0 = u_sk.muk[p1];
            const float m1 = u_sk.muk[256 + p1];
            A_rot1 = fmaf(q0, m0, q1 * m1);
            B_rot1 = fmaf(-q0, m1, q1 * m0);
        }
    }
    if constexpr (KV_MODE >= 3) {
        bw_kvr::fwd<HD>(q_reg, lane, cfg.wht_norm, cfg.rot_mask & 1);
    }
    /* All warps finished reading u_sk.muk; u_sk.k is now safe to write. */
    __syncthreads();

    const float kd = cfg.has_kdes
                   ? pk_load_descale(k_descale, cfg.kdes_v, cfg.kdes_nel, qb.seq, cfg.kv_heads, kvh)
                   : 1.0f;
    const float vd = cfg.has_vdes
                   ? pk_load_descale(v_descale, cfg.vdes_v, cfg.vdes_nel, qb.seq, cfg.kv_heads, kvh)
                   : 1.0f;
    const int32_t* bt_row = block_table + qb.seq * cfg.bt_rs;

    float m_max  = pk_neg_inf();
    float l_sum  = 0.0f;
    float l_cent = 0.0f;

    /* Pre-loop lossless <bos> sink pass (unscaled by k_descale/v_descale, never added to l_cent). */
    if (has_sink && s_lo < static_cast<int64_t>(cfg.n_sink)) {
        const int64_t sink_end = (s_hi < static_cast<int64_t>(cfg.n_sink))
                               ? s_hi
                               : static_cast<int64_t>(cfg.n_sink);
        for (int64_t sj = s_lo; sj < sink_end; ++sj) {
            if ((flags & (1 << (4 + static_cast<int>(sj)))) == 0) continue;
            if (!bw_attn::key_visible(sj, qb.k_lo, qb.k_hi, qb.tree, qb.base, qb.tmask)) continue;

            if (cfg.gqa >= 2) {
                if (wid == 0) {
                    const uint16_t* skp = pk_sink_kc(hp, HD, static_cast<int>(sj));
                    float sk[VPL];
#pragma unroll
                    for (int j = 0; j < VPL; ++j) sk[j] = bw::bf16_to_f32(skp[lane * VPL + j]);
                    if constexpr (KV_MODE >= 3) bw_kvr::fwd<HD>(sk, lane, cfg.wht_norm, cfg.rot_mask & 1);
#pragma unroll
                    for (int j = 0; j < VPL; ++j) u_sk.k[j * 32 + lane] = sk[j];
                } else if (wid == 1) {
                    const uint16_t* svp = pk_sink_vc(hp, HD, static_cast<int>(sj));
                    float sv[VPL];
#pragma unroll
                    for (int j = 0; j < VPL; ++j) sv[j] = bw::bf16_to_f32(svp[lane * VPL + j]);
                    if constexpr (KV_MODE >= 3) bw_kvr::fwd<HD>(sv, lane, cfg.wht_norm, (cfg.rot_mask >> 1) & 1);
#pragma unroll
                    for (int j = 0; j < VPL; ++j) s_v[j * 32 + lane] = sv[j];
                }
                __syncthreads();
            } else {
                const uint16_t* skp = pk_sink_kc(hp, HD, static_cast<int>(sj));
                const uint16_t* svp = pk_sink_vc(hp, HD, static_cast<int>(sj));
                float tmp[VPL];
#pragma unroll
                for (int j = 0; j < VPL; ++j) tmp[j] = bw::bf16_to_f32(skp[lane * VPL + j]);
                if constexpr (KV_MODE >= 3) bw_kvr::fwd<HD>(tmp, lane, cfg.wht_norm, cfg.rot_mask & 1);
#pragma unroll
                for (int j = 0; j < VPL; ++j) u_sk.k[j * 32 + lane] = tmp[j];
#pragma unroll
                for (int j = 0; j < VPL; ++j) tmp[j] = bw::bf16_to_f32(svp[lane * VPL + j]);
                if constexpr (KV_MODE >= 3) bw_kvr::fwd<HD>(tmp, lane, cfg.wht_norm, (cfg.rot_mask >> 1) & 1);
#pragma unroll
                for (int j = 0; j < VPL; ++j) s_v[j * 32 + lane] = tmp[j];
            }

            float dot_p = 0.0f;
#pragma unroll
            for (int j = 0; j < VPL; ++j) dot_p = fmaf(q_reg[j], u_sk.k[j * 32 + lane], dot_p);
            const float score = bw::warp_sum_f32(dot_p) * cfg.scale;
            if (score != pk_neg_inf()) {
                const float m_new = pk_nan_fmaxf(m_max, score);
                const float alpha = (m_max == pk_neg_inf()) ? 0.0f : expf(m_max - m_new);
                const float p_val = (m_new == pk_neg_inf()) ? 0.0f : expf(score - m_new);
                l_sum  = l_sum * alpha + p_val;
                l_cent = l_cent * alpha;
                m_max  = m_new;
#pragma unroll
                for (int j = 0; j < VPL; ++j)
                    acc[j] = fmaf(p_val, s_v[j * 32 + lane], acc[j] * alpha);
            }
            if (cfg.gqa >= 2) __syncthreads();
        }
    }

    /* Main non-sink KV loop with periodic-anchored trig recurrence for PRO-KV Delta_s. */
    const float invf0  = mu_act ? s_invf[lane * 2 + 0]  : 0.0f;
    const float invf1  = mu_act ? s_invf[lane * 2 + 1]  : 0.0f;
    const float cstep0 = mu_act ? s_cstep[lane * 2 + 0] : 1.0f;
    const float sstep0 = mu_act ? s_sstep[lane * 2 + 0] : 0.0f;
    const float cstep1 = mu_act ? s_cstep[lane * 2 + 1] : 1.0f;
    const float sstep1 = mu_act ? s_sstep[lane * 2 + 1] : 0.0f;
    float cs0 = 1.0f, sn0 = 0.0f, cs1 = 1.0f, sn1 = 0.0f;
    int64_t last_lin_k = -2;

    for (int64_t k_pos = s_lo; k_pos < s_hi; ++k_pos) {
        if (has_sink && k_pos < static_cast<int64_t>(cfg.n_sink) &&
            ((flags & (1 << (4 + static_cast<int>(k_pos)))) != 0)) {
            continue;
        }
        if constexpr (TREE) {
            if (qb.tree && k_pos >= qb.base) {
                const int64_t rel = k_pos - qb.base;
                if (rel >= 64 || !((qb.tmask >> rel) & 1ull)) continue;
            }
        }
        const int64_t blk_idx = k_pos >> 4;
        const int64_t blk_off = k_pos & 15;
        if (blk_idx < 0 || blk_idx >= cfg.max_blocks) break;
        const int32_t phys_blk = bt_row[blk_idx * cfg.bt_cs];
        if (phys_blk < 0 || phys_blk >= cfg.kv_blocks) continue;

        const int64_t kv_row = static_cast<int64_t>(phys_blk) * cfg.kv_sb
                             + kvh * cfg.kv_sh
                             + blk_off * cfg.kv_so;

        float dot_p = 0.0f;
        if (cfg.gqa >= 2) {
            if (wid == 0) {
                float kv_tmp[VPL];
                pk_unpack_kv_lane<KV_MODE>(kv, kv_row, cfg.kv_sd, 0, lane, kv_tmp);
#pragma unroll
                for (int j = 0; j < VPL; ++j) u_sk.k[j * 32 + lane] = kv_tmp[j];
            } else if (wid == 1) {
                float kv_tmp[VPL];
                pk_unpack_kv_lane<KV_MODE>(kv, kv_row, cfg.kv_sd, 1, lane, kv_tmp);
#pragma unroll
                for (int j = 0; j < VPL; ++j) s_v[j * 32 + lane] = kv_tmp[j];
            }
            __syncthreads();
#pragma unroll
            for (int j = 0; j < VPL; ++j) dot_p = fmaf(q_reg[j], u_sk.k[j * 32 + lane], dot_p);
        } else {
            float kv_tmp[VPL];
            pk_unpack_kv_lane<KV_MODE>(kv, kv_row, cfg.kv_sd, 0, lane, kv_tmp);
#pragma unroll
            for (int j = 0; j < VPL; ++j) dot_p = fmaf(q_reg[j], kv_tmp[j], dot_p);
            pk_unpack_kv_lane<KV_MODE>(kv, kv_row, cfg.kv_sd, 1, lane, kv_tmp);
#pragma unroll
            for (int j = 0; j < VPL; ++j) s_v[j * 32 + lane] = kv_tmp[j];
        }

        float dot = bw::warp_sum_f32(dot_p) * kd;
        if (mu_act) {
            const bool is_tree_key = TREE && cfg.has_tpar && tpar &&
                                     k_pos >= qb.base && k_pos < qb.ctx_len &&
                                     (k_pos - qb.base) < 64;
            if (is_tree_key) {
                const float pj = static_cast<float>(s_tdepth[k_pos - qb.base]);
                sincosf(pj * invf0, &sn0, &cs0);
                sincosf(pj * invf1, &sn1, &cs1);
                last_lin_k = -2;
            } else if (k_pos == last_lin_k + 1 && (k_pos & 15) != 0) {
                const float c0 = cs0, s0 = sn0, c1 = cs1, s1 = sn1;
                cs0 = fmaf(c0, cstep0, -s0 * sstep0);
                sn0 = fmaf(s0, cstep0,  c0 * sstep0);
                cs1 = fmaf(c1, cstep1, -s1 * sstep1);
                sn1 = fmaf(s1, cstep1,  c1 * sstep1);
                last_lin_k = k_pos;
            } else {
                const float pj = static_cast<float>(k_pos);
                sincosf(pj * invf0, &sn0, &cs0);
                sincosf(pj * invf1, &sn1, &cs1);
                last_lin_k = k_pos;
            }
            float ds = fmaf(A_rot0, cs0, B_rot0 * sn0);
            ds = fmaf(A_rot1, cs1, fmaf(B_rot1, sn1, ds));
            dot += bw::warp_sum_f32(ds) + C_unrot;
        }

        const float score = dot * cfg.scale;
        if (score != pk_neg_inf()) {
            const float m_new = pk_nan_fmaxf(m_max, score);
            const float alpha = (m_max == pk_neg_inf()) ? 0.0f : expf(m_max - m_new);
            const float p_val = (m_new == pk_neg_inf()) ? 0.0f : expf(score - m_new);
            l_sum  = l_sum * alpha + p_val;
            l_cent = l_cent * alpha + p_val;
            m_max  = m_new;
            const float pv = p_val * vd;
#pragma unroll
            for (int j = 0; j < VPL; ++j)
                acc[j] = fmaf(pv, s_v[j * 32 + lane], acc[j] * alpha);
        }
        if (cfg.gqa >= 2) __syncthreads();
    }

    if (cfg.n_splits > 1) {
        float* dst = scratch + (head_idx * cfg.n_splits + sp) * kProkvSplitStride;
#pragma unroll
        for (int j = 0; j < VPL; ++j) dst[j * 32 + lane] = acc[j];
        if (lane == 0) {
            dst[HD]     = m_max;
            dst[HD + 1] = l_sum;
            dst[HD + 2] = l_cent;
        }
        return;
    }

    const bool bad     = (__any_sync(0xffffffffu, isnan(m_max) || isnan(l_sum)) != 0);
    const bool has_out = !bad && (__all_sync(0xffffffffu, l_sum > 0.0f) != 0);
    const float w_mu   = (mu_act && has_out) ? (l_cent / l_sum) : 0.0f;
    if (has_out) {
        const float inv_l = 1.0f / l_sum;
#pragma unroll
        for (int j = 0; j < VPL; ++j) acc[j] *= inv_l;
        if constexpr (KV_MODE >= 3) {
            bw_kvr::inv<HD>(acc, lane, cfg.wht_norm, (cfg.rot_mask >> 1) & 1);
        }
        if (mu_act && w_mu != 0.0f) {
            const float* muv_g = pk_mu_vc(hp, HD);
#pragma unroll
            for (int j = 0; j < VPL; ++j)
                acc[j] = fmaf(w_mu, muv_g[lane * VPL + j], acc[j]);
        }
    }
    uint16_t* o_ptr = out + row * cfg.o_rs + qh * cfg.o_hs;
#pragma unroll
    for (int j = 0; j < VPL; ++j) {
        const float val = bad ? NAN : (has_out ? acc[j] : 0.0f);
        o_ptr[static_cast<int64_t>(lane * VPL + j) * cfg.o_ds] = bw::f32_to_bf16(val);
    }
}

/* ---- Split-KV Combine Kernel (shared by GQA Split-KV and TC512 Split-KV) ---- */
template <bool ROT_OUT>
__global__ void bw_prokv_combine_kernel(const float* __restrict__ scratch,
                                        const int32_t* __restrict__ cu_seqlens,
                                        const int32_t* __restrict__ sidx,
                                        const int32_t* __restrict__ st,
                                        uint16_t* __restrict__ out,
                                        ProkvAttnCfg cfg) {
    constexpr int HD  = kProkvHd;
    constexpr int VPL = HD / 32;

    const int64_t head_idx = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x & 31);
    if (head_idx >= cfg.rows * cfg.q_heads) return;

    const int64_t qh  = head_idx % cfg.q_heads;
    const int64_t row = head_idx / cfg.q_heads;
    const int64_t kvh = qh / cfg.gqa;

    int64_t seq = 0;
    if (cu_seqlens) {
        if (!pk_row_in_cu(row, cu_seqlens, cfg.n_seq, &seq, nullptr, nullptr)) return;
    } else {
        seq = row / cfg.fixed_q_len;
    }

    const int64_t st_slot = static_cast<int64_t>(sidx[seq * cfg.sidx_rs]);
    const uint8_t* hp     = (st_slot >= 0 && st_slot < cfg.n_states)
                          ? pk_head_cptr(st, st_slot, kvh, cfg.kv_heads, HD)
                          : nullptr;
    const int32_t flags   = hp ? *pk_flagsc(hp, HD) : 0;
    const bool mu_act     = (hp != nullptr && cfg.prokv != 0 && (flags & RAD_PROKV_F_ACTIVE) != 0);

    const float* base_p = scratch + head_idx * cfg.n_splits * kProkvSplitStride;
    float m_glob = pk_neg_inf();
    bool any_nan = false;
    for (int32_t sp = 0; sp < cfg.n_splits; ++sp) {
        const float ms = base_p[sp * kProkvSplitStride + HD];
        const float ls = base_p[sp * kProkvSplitStride + HD + 1];
        if (isnan(ms) || isnan(ls)) { any_nan = true; continue; }
        if (ls > 0.0f && ms > m_glob) m_glob = ms;
    }

    float acc[VPL];
#pragma unroll
    for (int j = 0; j < VPL; ++j) acc[j] = 0.0f;

    float l_glob  = 0.0f;
    float lc_glob = 0.0f;
    if (!any_nan && m_glob > pk_neg_inf()) {
        for (int32_t sp = 0; sp < cfg.n_splits; ++sp) {
            const float* src = base_p + sp * kProkvSplitStride;
            const float ms   = src[HD];
            const float ls   = src[HD + 1];
            const float lcs  = src[HD + 2];
            if (!(ls > 0.0f) || ms == pk_neg_inf()) continue;
            const float w = expf(ms - m_glob);
            l_glob  += ls * w;
            lc_glob += lcs * w;
#pragma unroll
            for (int j = 0; j < VPL; ++j) acc[j] = fmaf(src[j * 32 + lane], w, acc[j]);
        }
        if (isnan(l_glob)) any_nan = true;
    }

    const bool bad     = (__any_sync(0xffffffffu, any_nan) != 0);
    const bool has_out = !bad && (__all_sync(0xffffffffu, l_glob > 0.0f) != 0);
    const float w_mu   = (mu_act && has_out) ? (lc_glob / l_glob) : 0.0f;
    if (has_out) {
        const float inv_l = 1.0f / l_glob;
#pragma unroll
        for (int j = 0; j < VPL; ++j) acc[j] *= inv_l;
        if constexpr (ROT_OUT) {
            bw_kvr::inv<HD>(acc, lane, cfg.wht_norm, (cfg.rot_mask >> 1) & 1);
        }
        if (mu_act && w_mu != 0.0f) {
            const float* muv_g = pk_mu_vc(hp, HD);
#pragma unroll
            for (int j = 0; j < VPL; ++j)
                acc[j] = fmaf(w_mu, muv_g[lane * VPL + j], acc[j]);
        }
    }
    uint16_t* o_ptr = out + row * cfg.o_rs + qh * cfg.o_hs;
#pragma unroll
    for (int j = 0; j < VPL; ++j) {
        const float val = bad ? NAN : (has_out ? acc[j] : 0.0f);
        o_ptr[static_cast<int64_t>(lane * VPL + j) * cfg.o_ds] = bw::f32_to_bf16(val);
    }
}

/* ---- Regime B: 4-Warp Quarter-D Tensor-Core TC512 Prefill & Split-KV Verify ----
 * Uses mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 with BM=16, BN=16, 4 warps = 128 threads.
 * Static SMEM budget: ~43.6 KiB <= 48 KiB default limit (0 cudaFuncSetAttribute, CUDA-Graph safe!).
 * Fuses k_sc * kd * K_code + R(RoPE(mu_k, k_pos)) directly into sK via exact Kronecker H_64 identity. */
template <int KV_MODE, bool TREE, bool SPLIT_KV>
__global__ __launch_bounds__(128, 2)
void bw_prokv_tc512_kernel(const uint16_t* __restrict__ q,
                           const void* __restrict__ kv,
                           const int32_t* __restrict__ block_table,
                           const int32_t* __restrict__ seqused,
                           const void* __restrict__ k_descale,
                           const void* __restrict__ v_descale,
                           const int32_t* __restrict__ cu_seqlens,
                           const int32_t* __restrict__ tpar,
                           const int32_t* __restrict__ sidx,
                           const int32_t* __restrict__ st,
                           uint16_t* __restrict__ out,
                           float* __restrict__ scratch,
                           ProkvAttnCfg cfg) {
    constexpr int HD         = kProkvHd; /* 512 */
    constexpr int VPL        = HD / 32;  /* 16 */
    constexpr int BM         = 16;
    constexpr int BN         = 16;
    constexpr int QUARTER_D  = 128;
    constexpr int K_TILES_Q  = QUARTER_D / 16; /* 8 */
    constexpr int D_BLKS_Q   = QUARTER_D / 8;  /* 16 */
    constexpr int SK_HSTRIDE = 512 + 8;        /* 520 bf16 = 1040 B */
    constexpr int SV_HSTRIDE = 18;             /* 18 bf16 = 36 B = 9 banks (near-conflict-free; saves 6 KiB SMEM to stay <= 44 KiB) */
    constexpr int K_BITS     = (KV_MODE == 4 || KV_MODE == 5) ? 6 : (KV_MODE == 3 ? 4 : 0);
    constexpr int V_BITS     = (KV_MODE == 4) ? 6 : ((KV_MODE == 3 || KV_MODE == 5) ? 4 : 0);

    union Smem512 {
        struct {
            alignas(16) uint16_t sQ[BM][SK_HSTRIDE];        /* 16,640 B */
            union {
                alignas(16) uint16_t sK[BN][SK_HSTRIDE];    /* 16,640 B */
                alignas(16) uint16_t sV_T[HD][SV_HSTRIDE];  /* 18,432 B */
            } kv;
        } run;                                              /* 35,072 B */
        alignas(16) float wht[BM][HD + 4];                  /* 33,024 B */
    };
    union ScratchAux {
        float s_partial[4][16][16];                         /* 4,096 B (Phase B/D) */
        float s_rot_w[4][128];                              /* 2,048 B (Phase A) */
    };
    __shared__ Smem512    smem;
    __shared__ ScratchAux aux;
    __shared__ float      s_muk[HD];                        /* 2,048 B */
    __shared__ float      s_mrot0[128];                     /* 512 B */
    __shared__ float      s_invf[64];                       /* 256 B */
    __shared__ float      s_vsc[BN];
    __shared__ int32_t    s_valid_k[BN];
    __shared__ int32_t    s_is_sink[BN];
    __shared__ int32_t    s_v_nf[4];
    __shared__ int32_t    s_bad_row[BM];
    __shared__ float      s_kd;
    __shared__ float      s_vd;

    __shared__ int64_t    s_row[BM];
    __shared__ int64_t    s_qh[BM];
    __shared__ int64_t    s_seq[BM];
    __shared__ int64_t    s_klo[BM];
    __shared__ int64_t    s_khi[BM];
    __shared__ int64_t    s_base[BM];
    __shared__ uint64_t   s_tmask[BM];
    __shared__ int32_t    s_tree[BM];
    __shared__ int32_t    s_valid_q[BM];
    __shared__ int64_t    s_seq_list[BM];
    __shared__ int32_t    s_n_seqs;
    __shared__ int64_t    s_tile_klo;
    __shared__ int64_t    s_tile_khi;
    __shared__ int32_t    s_tdepth[TREE ? 64 : 1];

    const int tid    = static_cast<int>(threadIdx.x);
    const int wid    = tid >> 5;
    const int d_base = wid * QUARTER_D;
    const int lane   = tid & 31;
    const int grp    = lane >> 2; /* 0..7 */
    const int tg     = lane & 3;  /* 0..3 */

    const int64_t raw_blk = static_cast<int64_t>(blockIdx.x);
    const int64_t sp      = SPLIT_KV ? (raw_blk % cfg.n_splits) : 0;
    const int64_t blk     = SPLIT_KV ? (raw_blk / cfg.n_splits) : raw_blk;

    int64_t kvh = 0, item_base = 0, item_limit = 0, row_base = 0;
    if (!cu_seqlens) {
        const int64_t items_per_seq = cfg.fixed_q_len * cfg.gqa;
        const int64_t tiles_per_seq = (items_per_seq + BM - 1) / BM;
        const int64_t tile_in_seq   = blk % tiles_per_seq;
        const int64_t rem           = blk / tiles_per_seq;
        kvh                         = rem % cfg.kv_heads;
        const int64_t seq_fixed     = rem / cfg.kv_heads;
        if (seq_fixed >= cfg.n_seq) return;
        item_base  = tile_in_seq * BM;
        item_limit = items_per_seq;
        row_base   = seq_fixed * cfg.fixed_q_len;
    } else {
        const int64_t total_items = cfg.rows * cfg.gqa;
        const int64_t n_tiles     = (total_items + BM - 1) / BM;
        const int64_t tile_idx    = blk % n_tiles;
        kvh                       = blk / n_tiles;
        if (kvh >= cfg.kv_heads) return;
        item_base  = tile_idx * BM;
        item_limit = total_items;
        row_base   = 0;
    }

    if (tid < BM) {
        const int64_t q_item = item_base + tid;
        if (q_item < item_limit) {
            const int64_t row = row_base + (q_item / cfg.gqa);
            const int64_t qh  = kvh * cfg.gqa + (q_item % cfg.gqa);
            const ProkvQueryBounds qb = pk_compute_query_bounds(row, seqused, cu_seqlens, tpar, cfg);
            s_row[tid] = row; s_qh[tid] = qh; s_seq[tid] = qb.seq;
            s_klo[tid] = qb.k_lo; s_khi[tid] = qb.k_hi; s_base[tid] = qb.base;
            s_tmask[tid] = qb.tmask; s_tree[tid] = qb.tree; s_valid_q[tid] = qb.valid;
        } else {
            s_row[tid] = 0; s_qh[tid] = 0; s_seq[tid] = -1;
            s_klo[tid] = 0; s_khi[tid] = 0; s_base[tid] = 0;
            s_tmask[tid] = 0; s_tree[tid] = 0; s_valid_q[tid] = 0;
        }
    }
    __syncthreads();

    if (tid == 0) {
        int32_t ns = 0;
        for (int m = 0; m < BM; ++m) {
            if (!s_valid_q[m]) continue;
            const int64_t sq = s_seq[m];
            bool seen = false;
            for (int k = 0; k < ns; ++k) if (s_seq_list[k] == sq) { seen = true; break; }
            if (!seen) s_seq_list[ns++] = sq;
        }
        s_n_seqs = ns;
    }
    __syncthreads();

    const int32_t n_seqs = s_n_seqs;
    if (n_seqs == 0) return;

    /* Precompute s_invf[0..63] once per CTA. */
    const float div = (cfg.rscale != 0.0f) ? cfg.rscale : 1.0f;
    if (tid < 64) {
        s_invf[tid] = (tid < cfg.nfreq)
                    ? (1.0f / powf(cfg.theta, static_cast<float>(2 * tid) / static_cast<float>(cfg.den))) / div
                    : 0.0f;
    }

    /* Load Q into smem.run.sQ[16][520] ONCE (rotating via bw_kvr::fwd<512> for KV_MODE >= 3). */
    for (int r = wid; r < BM; r += 4) {
        if constexpr (KV_MODE >= 3) {
            float qv[VPL];
            if (s_valid_q[r]) {
                const uint16_t* qp = q + s_row[r] * cfg.q_rs + s_qh[r] * cfg.q_hs;
#pragma unroll
                for (int j = 0; j < VPL; ++j)
                    qv[j] = bw::bf16_to_f32(qp[static_cast<int64_t>(lane * VPL + j) * cfg.q_ds]);
                bw_kvr::fwd<HD>(qv, lane, cfg.wht_norm, cfg.rot_mask & 1);
            } else {
#pragma unroll
                for (int j = 0; j < VPL; ++j) qv[j] = 0.0f;
            }
#pragma unroll
            for (int j = 0; j < VPL; ++j) smem.run.sQ[r][lane * VPL + j] = bw::f32_to_bf16(qv[j]);
        } else {
            if (s_valid_q[r]) {
                const uint16_t* qp = q + s_row[r] * cfg.q_rs + s_qh[r] * cfg.q_hs;
                for (int d = lane; d < HD; d += 32)
                    smem.run.sQ[r][d] = qp[static_cast<int64_t>(d) * cfg.q_ds];
            } else {
                for (int d = lane; d < HD; d += 32) smem.run.sQ[r][d] = 0u;
            }
        }
    }
    __syncthreads();

    const int r0 = grp;
    const int r1 = grp + 8;
    const bool valid0 = (s_valid_q[r0] != 0);
    const bool valid1 = (s_valid_q[r1] != 0);

    float m_max0 = pk_neg_inf(), l_sum0 = 0.0f, l_cent0 = 0.0f;
    float m_max1 = pk_neg_inf(), l_sum1 = 0.0f, l_cent1 = 0.0f;
    float o_acc[D_BLKS_Q][4];
#pragma unroll
    for (int db = 0; db < D_BLKS_Q; ++db) {
        o_acc[db][0] = 0.0f; o_acc[db][1] = 0.0f;
        o_acc[db][2] = 0.0f; o_acc[db][3] = 0.0f;
    }

    for (int32_t si = 0; si < n_seqs; ++si) {
        const int64_t cur_seq = s_seq_list[si];
        if (tid == 0) {
            int64_t klo = INT64_MAX, khi = 0;
            for (int m = 0; m < BM; ++m) {
                if (s_valid_q[m] && s_seq[m] == cur_seq && s_klo[m] < s_khi[m]) {
                    if (s_klo[m] < klo) klo = s_klo[m];
                    if (s_khi[m] > khi) khi = s_khi[m];
                }
            }
            s_tile_klo = (klo == INT64_MAX) ? 0 : klo;
            s_tile_khi = (klo == INT64_MAX) ? 0 : khi;
            s_kd = cfg.has_kdes
                 ? pk_load_descale(k_descale, cfg.kdes_v, cfg.kdes_nel, cur_seq, cfg.kv_heads, kvh)
                 : 1.0f;
            s_vd = cfg.has_vdes
                 ? pk_load_descale(v_descale, cfg.vdes_v, cfg.vdes_nel, cur_seq, cfg.kv_heads, kvh)
                 : 1.0f;
        }
        __syncthreads();

        const int64_t tile_klo = s_tile_klo;
        const int64_t tile_khi = s_tile_khi;
        if (tile_klo >= tile_khi) { __syncthreads(); continue; }

        const int64_t cur_qstart = cu_seqlens ? static_cast<int64_t>(cu_seqlens[cur_seq])
                                              : (cur_seq * cfg.fixed_q_len);
        const int64_t cur_qlen   = cu_seqlens ? (static_cast<int64_t>(cu_seqlens[cur_seq + 1]) - cur_qstart)
                                              : cfg.fixed_q_len;
        const int64_t cur_ctx    = static_cast<int64_t>(seqused[cur_seq]);
        const int64_t cur_tbase  = cur_ctx - cur_qlen;

        const int64_t st_slot = static_cast<int64_t>(sidx[cur_seq * cfg.sidx_rs]);
        const uint8_t* hp     = (st_slot >= 0 && st_slot < cfg.n_states)
                              ? pk_head_cptr(st, st_slot, kvh, cfg.kv_heads, HD)
                              : nullptr;
        const int32_t flags   = hp ? *pk_flagsc(hp, HD) : 0;
        const bool mu_act     = (hp != nullptr && cfg.prokv != 0 && (flags & RAD_PROKV_F_ACTIVE) != 0);
        const bool has_sink   = (hp != nullptr && cfg.n_sink > 0);
        const float kd        = s_kd;
        const float vd        = s_vd;

        if (mu_act) {
            const float* muk_g = pk_mu_kc(hp);
            if (tid < 64) {
                const float mk0 = muk_g[tid];
                const float mk1 = muk_g[256 + tid];
                s_mrot0[tid]      = isfinite(mk0) ? mk0 : 0.0f;
                s_mrot0[64 + tid] = isfinite(mk1) ? mk1 : 0.0f;
            }
            if (wid == 0) {
                float mu_u[VPL];
#pragma unroll
                for (int j = 0; j < VPL; ++j) {
                    const int d = lane * VPL + j;
                    const bool is_r = (d < cfg.nfreq) || (d >= 256 && d < 256 + cfg.nfreq);
                    const float mv  = is_r ? 0.0f : muk_g[d];
                    mu_u[j] = isfinite(mv) ? mv : 0.0f;
                }
                if constexpr (KV_MODE >= 3) {
                    if (cfg.rot_mask & 1) {
                        bw_kvr::fwd<HD>(mu_u, lane, cfg.wht_norm, 1);
                    }
                }
#pragma unroll
                for (int j = 0; j < VPL; ++j) s_muk[lane * VPL + j] = mu_u[j];
            }
        }
        if constexpr (TREE) {
            if (cfg.has_tpar && tpar && tid < 64) {
                const int64_t nst = (cur_qlen < 64) ? cur_qlen : 64;
                int32_t par = (static_cast<int64_t>(tid) < nst) ? tpar[cur_qstart + tid] : -2;
                if (par != -2) {
                    int32_t dep = 0;
                    for (int at = tid; par >= 0 && par < at; ) {
                        ++dep;
                        at  = par;
                        par = tpar[cur_qstart + par];
                    }
                    s_tdepth[tid] = static_cast<int32_t>(cur_tbase) + dep;
                } else {
                    s_tdepth[tid] = static_cast<int32_t>(cur_tbase) + tid;
                }
            }
        }
        __syncthreads();

        const bool r0_active   = valid0 && (s_seq[r0] == cur_seq);
        const bool r1_active   = valid1 && (s_seq[r1] == cur_seq);
        const bool warp_active = (__ballot_sync(0xffffffffu, r0_active || r1_active) != 0u);
        const int32_t* bt_row  = block_table + cur_seq * cfg.bt_rs;

        const int64_t nkt   = (tile_khi - tile_klo + BN - 1) / BN;
        const int64_t per   = SPLIT_KV ? ((nkt + cfg.n_splits - 1) / cfg.n_splits) : nkt;
        const int64_t kt_lo = SPLIT_KV ? ((sp * per < nkt) ? (sp * per) : nkt) : 0;
        const int64_t kt_hi = SPLIT_KV ? (((kt_lo + per) < nkt) ? (kt_lo + per) : nkt) : nkt;

        for (int64_t kt = kt_lo; kt < kt_hi; ++kt) {
            const int64_t k_tile = tile_klo + kt * BN;

            /* ---- Phase A: Load/Unpack K and fuse k_sc * kd * K_code + R(RoPE(mu_k)) into sK ---- */
            for (int n = wid; n < BN; n += 4) {
                const int64_t k_pos = k_tile + n;
                const bool in_range = (k_pos < tile_khi);
                const bool is_sink_n = in_range && has_sink &&
                                       k_pos < static_cast<int64_t>(cfg.n_sink) &&
                                       ((flags & (1 << (4 + static_cast<int>(k_pos)))) != 0);
                int32_t phys_blk = -1;
                int64_t blk_off  = 0;
                if (in_range && !is_sink_n) {
                    const int64_t blk_idx = k_pos >> 4;
                    blk_off = k_pos & 15;
                    if (blk_idx >= 0 && blk_idx < cfg.max_blocks)
                        phys_blk = bt_row[blk_idx * cfg.bt_cs];
                }
                const bool blk_ok = (!is_sink_n) && (phys_blk >= 0 && phys_blk < cfg.kv_blocks);
                const bool k_ok   = is_sink_n || blk_ok;
                if (lane == 0) {
                    s_valid_k[n] = k_ok ? 1 : 0;
                    s_is_sink[n] = is_sink_n ? 1 : 0;
                }

                float xm[VPL];
                if (is_sink_n) {
                    const uint16_t* sk_src = pk_sink_kc(hp, HD, static_cast<int>(k_pos)) + lane * VPL;
#pragma unroll
                    for (int j = 0; j < VPL; ++j) xm[j] = bw::bf16_to_f32(sk_src[j]);
                    if constexpr (KV_MODE >= 3) {
                        if (cfg.rot_mask & 1) bw_kvr::fwd<HD>(xm, lane, cfg.wht_norm, 1);
                    }
                } else if (blk_ok) {
                    const int64_t kv_row = static_cast<int64_t>(phys_blk) * cfg.kv_sb
                                         + kvh * cfg.kv_sh + blk_off * cfg.kv_so;
                    if (mu_act) {
                        float* s_rot_w = aux.s_rot_w[wid];
                        const float kpos = (TREE && cfg.has_tpar && tpar &&
                                            k_pos >= cur_tbase && k_pos < cur_ctx &&
                                            (k_pos - cur_tbase) < 64)
                                         ? static_cast<float>(s_tdepth[k_pos - cur_tbase])
                                         : static_cast<float>(k_pos);
                        const int p0 = lane * 2;
                        const int p1 = p0 + 1;
                        float r0_0 = 0.0f, r1_0 = 0.0f, r0_1 = 0.0f, r1_1 = 0.0f;
                        if (p0 < cfg.nfreq) {
                            float sn, cs;
                            sincosf(kpos * s_invf[p0], &sn, &cs);
                            const float m0 = s_mrot0[p0], m1 = s_mrot0[64 + p0];
                            r0_0 = fmaf(m0, cs, -m1 * sn);
                            r1_0 = fmaf(m0, sn,  m1 * cs);
                        }
                        if (p1 < cfg.nfreq) {
                            float sn, cs;
                            sincosf(kpos * s_invf[p1], &sn, &cs);
                            const float m0 = s_mrot0[p1], m1 = s_mrot0[64 + p1];
                            r0_1 = fmaf(m0, cs, -m1 * sn);
                            r1_1 = fmaf(m0, sn,  m1 * cs);
                        }
                        if constexpr (KV_MODE >= 3) {
                            if (cfg.rot_mask & 1) {
                                const uint32_t sb0 = bw_kvr::sign_bits(p0, 2);
                                const uint32_t sb4 = bw_kvr::sign_bits(256 + p0, 2);
                                const float x0_0 = __uint_as_float(__float_as_uint(r0_0) ^ ((sb0 & 1u) << 31));
                                const float x0_1 = __uint_as_float(__float_as_uint(r0_1) ^ (((sb0 >> 1) & 1u) << 31));
                                const float x4_0 = __uint_as_float(__float_as_uint(r1_0) ^ ((sb4 & 1u) << 31));
                                const float x4_1 = __uint_as_float(__float_as_uint(r1_1) ^ (((sb4 >> 1) & 1u) << 31));
                                float yp0 = x0_0 + x4_0, yp1 = x0_1 + x4_1;
                                float ym0 = x0_0 - x4_0, ym1 = x0_1 - x4_1;
                                pk_fwht64_pair(yp0, yp1, lane);
                                pk_fwht64_pair(ym0, ym1, lane);
                                s_rot_w[p0]      = yp0 * cfg.wht_norm;
                                s_rot_w[p1]      = yp1 * cfg.wht_norm;
                                s_rot_w[64 + p0] = ym0 * cfg.wht_norm;
                                s_rot_w[64 + p1] = ym1 * cfg.wht_norm;
                                __syncwarp();
                                const float* rsrc = s_rot_w + (lane >= 16 ? 64 : 0) + (lane & 3) * 16;
                                const float* usrc = s_muk + lane * 16;
#pragma unroll
                                for (int j = 0; j < VPL; ++j) xm[j] = usrc[j] + rsrc[j];
                                __syncwarp();
                            } else {
                                s_rot_w[p0]      = r0_0;
                                s_rot_w[p1]      = r0_1;
                                s_rot_w[64 + p0] = r1_0;
                                s_rot_w[64 + p1] = r1_1;
                                __syncwarp();
                                const float* usrc = s_muk + lane * 16;
                                if (lane < 4) {
#pragma unroll
                                    for (int j = 0; j < VPL; ++j) xm[j] = usrc[j] + s_rot_w[lane * 16 + j];
                                } else if (lane >= 16 && lane < 20) {
#pragma unroll
                                    for (int j = 0; j < VPL; ++j) xm[j] = usrc[j] + s_rot_w[64 + (lane - 16) * 16 + j];
                                } else {
#pragma unroll
                                    for (int j = 0; j < VPL; ++j) xm[j] = usrc[j];
                                }
                                __syncwarp();
                            }
                        } else {
                            s_rot_w[p0]      = r0_0;
                            s_rot_w[p1]      = r0_1;
                            s_rot_w[64 + p0] = r1_0;
                            s_rot_w[64 + p1] = r1_1;
                            __syncwarp();
                            const float* usrc = s_muk + lane * 16;
                            if (lane < 4) {
#pragma unroll
                                for (int j = 0; j < VPL; ++j) xm[j] = usrc[j] + s_rot_w[lane * 16 + j];
                            } else if (lane >= 16 && lane < 20) {
#pragma unroll
                                for (int j = 0; j < VPL; ++j) xm[j] = usrc[j] + s_rot_w[64 + (lane - 16) * 16 + j];
                            } else {
#pragma unroll
                                for (int j = 0; j < VPL; ++j) xm[j] = usrc[j];
                            }
                            __syncwarp();
                        }
                    } else {
#pragma unroll
                        for (int j = 0; j < VPL; ++j) xm[j] = 0.0f;
                    }

                    /* Add kd * K_stored (strictly 4-byte aligned for rotated KV!). */
                    float kv_u[VPL];
                    pk_unpack_kv_lane<KV_MODE>(kv, kv_row, cfg.kv_sd, 0, lane, kv_u);
#pragma unroll
                    for (int j = 0; j < VPL; ++j) xm[j] = fmaf(kd, kv_u[j], xm[j]);
                } else {
#pragma unroll
                    for (int j = 0; j < VPL; ++j) xm[j] = 0.0f;
                }

#pragma unroll
                for (int j = 0; j < VPL; ++j)
                    smem.run.kv.sK[n][lane * VPL + j] = bw::f32_to_bf16(xm[j]);
            }
            __syncthreads();

            /* ---- Phase B: 4-way Quarter-D QK-MMA (8 MMAs/warp) ---- */
            {
                float s_acc[2][4] = { { 0.0f, 0.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 0.0f, 0.0f } };
                if (warp_active) {
#pragma unroll 1
                    for (int ktq = 0; ktq < K_TILES_Q; ++ktq) {
                        const int koff = d_base + ktq * 16;
                        const uint32_t a0 = pk_ld_u32_pair(&smem.run.sQ[grp][koff + tg * 2]);
                        const uint32_t a1 = pk_ld_u32_pair(&smem.run.sQ[grp + 8][koff + tg * 2]);
                        const uint32_t a2 = pk_ld_u32_pair(&smem.run.sQ[grp][koff + tg * 2 + 8]);
                        const uint32_t a3 = pk_ld_u32_pair(&smem.run.sQ[grp + 8][koff + tg * 2 + 8]);
#pragma unroll
                        for (int nt = 0; nt < 2; ++nt) {
                            const uint32_t b0 = pk_ld_u32_pair(&smem.run.kv.sK[nt * 8 + grp][koff + tg * 2]);
                            const uint32_t b1 = pk_ld_u32_pair(&smem.run.kv.sK[nt * 8 + grp][koff + tg * 2 + 8]);
                            pk_mma_m16n8k16_bf16(s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3],
                                                 a0, a1, a2, a3, b0, b1);
                        }
                    }
#pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        const int c0 = nt * 8 + tg * 2;
                        aux.s_partial[wid][grp][c0]         = s_acc[nt][0];
                        aux.s_partial[wid][grp][c0 + 1]     = s_acc[nt][1];
                        aux.s_partial[wid][grp + 8][c0]     = s_acc[nt][2];
                        aux.s_partial[wid][grp + 8][c0 + 1] = s_acc[nt][3];
                    }
                }
            }
            __syncthreads();

            /* ---- Phase C: Load & transpose V into sV_T[512][18] (36 B stride, <= 44 KiB SMEM) ---- */
            bool warp_v_nf = false;
            for (int n = wid; n < BN; n += 4) {
                const int64_t k_pos = k_tile + n;
                const bool is_sink_n = (s_is_sink[n] != 0);
                const bool k_ok      = (s_valid_k[n] != 0);
                if (is_sink_n) {
                    const uint16_t* sv_src = pk_sink_vc(hp, HD, static_cast<int>(k_pos)) + lane * VPL;
                    float xv[VPL];
#pragma unroll
                    for (int j = 0; j < VPL; ++j) xv[j] = bw::bf16_to_f32(sv_src[j]);
                    if constexpr (KV_MODE >= 3) {
                        if ((cfg.rot_mask >> 1) & 1) bw_kvr::fwd<HD>(xv, lane, cfg.wht_norm, 1);
                    }
                    if (lane == 0) s_vsc[n] = 1.0f;
#pragma unroll
                    for (int j = 0; j < VPL; ++j) {
                        const int d = lane * VPL + j;
                        const uint16_t vb = bw::f32_to_bf16(xv[j]);
                        if ((vb & 0x7f80u) == 0x7f80u) warp_v_nf = true;
                        smem.run.kv.sV_T[d][pk_sv_swiz16(d, n)] = vb;
                    }
                } else if (k_ok) {
                    const int64_t blk_idx  = k_pos >> 4;
                    const int64_t blk_off  = k_pos & 15;
                    const int32_t phys_blk = bt_row[blk_idx * cfg.bt_cs];
                    const int64_t kv_row   = static_cast<int64_t>(phys_blk) * cfg.kv_sb
                                           + kvh * cfg.kv_sh + blk_off * cfg.kv_so;
                    if constexpr (KV_MODE >= 3) {
                        const uint8_t* rp = static_cast<const uint8_t*>(kv) + kv_row;
                        const float v_sc  = bw_kvr::load_scale_kv<HD, K_BITS, V_BITS, 1>(rp);
                        const float v_eff = v_sc * vd;
                        if (lane == 0) {
                            s_vsc[n] = v_eff;
                            if (!isfinite(v_eff)) warp_v_nf = true;
                        }
                        uint16_t vb[VPL];
                        bw_kvr::unpack_lane_bf16_unscaled_kv<HD, K_BITS, V_BITS, 1>(rp, lane, v_sc, vb);
#pragma unroll
                        for (int j = 0; j < VPL; ++j) {
                            const int d = lane * VPL + j;
                            smem.run.kv.sV_T[d][pk_sv_swiz16(d, n)] = vb[j];
                        }
                    } else if constexpr (KV_MODE == 2) {
                        const uint8_t* rp = static_cast<const uint8_t*>(kv) + kv_row;
                        const float v_eff = pk_load_i8_scale(rp, HD, 1) * vd;
                        if (lane == 0) {
                            s_vsc[n] = v_eff;
                            if (!isfinite(v_eff)) warp_v_nf = true;
                        }
                        const int8_t* vp = reinterpret_cast<const int8_t*>(rp) + HD;
                        for (int d = lane; d < HD; d += 32)
                            smem.run.kv.sV_T[d][pk_sv_swiz16(d, n)] = pk_i8_to_bf16(vp[d]);
                    } else {
                        if (lane == 0) {
                            s_vsc[n] = vd;
                            if (!isfinite(vd)) warp_v_nf = true;
                        }
                        const uint16_t* kv16 = static_cast<const uint16_t*>(kv);
                        for (int d = lane; d < HD; d += 32) {
                            const uint16_t vv_b = kv16[kv_row + static_cast<int64_t>(HD + d) * cfg.kv_sd];
                            if ((vv_b & 0x7f80u) == 0x7f80u) warp_v_nf = true;
                            smem.run.kv.sV_T[d][pk_sv_swiz16(d, n)] = vv_b;
                        }
                    }
                } else {
                    if (lane == 0) s_vsc[n] = 0.0f;
                    for (int d = lane; d < HD; d += 32)
                        smem.run.kv.sV_T[d][pk_sv_swiz16(d, n)] = 0u;
                }
            }
            const int32_t any_v_nf = (__ballot_sync(0xffffffffu, warp_v_nf) != 0u) ? 1 : 0;
            if (lane == 0) s_v_nf[wid] = any_v_nf;
            __syncthreads();
            const bool tile_v_nonfinite = ((s_v_nf[0] | s_v_nf[1] | s_v_nf[2] | s_v_nf[3]) != 0);

            /* ---- Phase D: 4-quarter sum + Online Softmax (with l_cent) + Quarter-D PV-MMA ---- */
            if (warp_active) {
                float s_acc[2][4];
                float m_tile0 = pk_neg_inf(), m_tile1 = pk_neg_inf();
                float tile_vmax0 = 0.0f, tile_vmax1 = 0.0f;
                uint32_t vis_mask0 = 0u, vis_mask1 = 0u;
                const float eff_scale = cfg.scale;
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        const int col = nt * 8 + tg * 2 + c;
                        const int bit = nt * 2 + c;
                        const int64_t k_pos = k_tile + col;
                        const bool k_ok     = (s_valid_k[col] != 0);
                        const float avs     = fabsf(s_vsc[col]);

                        const float raw0 = (aux.s_partial[0][grp][col] + aux.s_partial[1][grp][col])
                                         + (aux.s_partial[2][grp][col] + aux.s_partial[3][grp][col]);
                        const bool vis0 = r0_active && k_ok &&
                                          bw_attn::key_visible(k_pos, s_klo[r0], s_khi[r0],
                                                               s_tree[r0], s_base[r0], s_tmask[r0]);
                        const float sv0 = vis0 ? (raw0 * eff_scale) : pk_neg_inf();
                        s_acc[nt][c] = sv0;
                        if (vis0 && (sv0 != pk_neg_inf() || isnan(sv0))) {
                            vis_mask0 |= (1u << bit);
                            m_tile0 = pk_nan_fmaxf(m_tile0, sv0);
                            if (isfinite(avs)) tile_vmax0 = fmaxf(tile_vmax0, avs);
                        }

                        const float raw1 = (aux.s_partial[0][grp + 8][col] + aux.s_partial[1][grp + 8][col])
                                         + (aux.s_partial[2][grp + 8][col] + aux.s_partial[3][grp + 8][col]);
                        const bool vis1 = r1_active && k_ok &&
                                          bw_attn::key_visible(k_pos, s_klo[r1], s_khi[r1],
                                                               s_tree[r1], s_base[r1], s_tmask[r1]);
                        const float sv1 = vis1 ? (raw1 * eff_scale) : pk_neg_inf();
                        s_acc[nt][2 + c] = sv1;
                        if (vis1 && (sv1 != pk_neg_inf() || isnan(sv1))) {
                            vis_mask1 |= (1u << bit);
                            m_tile1 = pk_nan_fmaxf(m_tile1, sv1);
                            if (isfinite(avs)) tile_vmax1 = fmaxf(tile_vmax1, avs);
                        }
                    }
                }
                m_tile0    = pk_nan_fmaxf(m_tile0, __shfl_xor_sync(0xffffffffu, m_tile0, 1));
                m_tile0    = pk_nan_fmaxf(m_tile0, __shfl_xor_sync(0xffffffffu, m_tile0, 2));
                m_tile1    = pk_nan_fmaxf(m_tile1, __shfl_xor_sync(0xffffffffu, m_tile1, 1));
                m_tile1    = pk_nan_fmaxf(m_tile1, __shfl_xor_sync(0xffffffffu, m_tile1, 2));
                tile_vmax0 = fmaxf(tile_vmax0, __shfl_xor_sync(0xffffffffu, tile_vmax0, 1));
                tile_vmax0 = fmaxf(tile_vmax0, __shfl_xor_sync(0xffffffffu, tile_vmax0, 2));
                tile_vmax1 = fmaxf(tile_vmax1, __shfl_xor_sync(0xffffffffu, tile_vmax1, 1));
                tile_vmax1 = fmaxf(tile_vmax1, __shfl_xor_sync(0xffffffffu, tile_vmax1, 2));

                const float raw_inv0  = (!tile_v_nonfinite && tile_vmax0 > 0.0f && isfinite(tile_vmax0)) ? (1.0f / tile_vmax0) : 0.0f;
                const float raw_inv1  = (!tile_v_nonfinite && tile_vmax1 > 0.0f && isfinite(tile_vmax1)) ? (1.0f / tile_vmax1) : 0.0f;
                const float inv_vmax0 = isfinite(raw_inv0) ? raw_inv0 : 0.0f;
                const float inv_vmax1 = isfinite(raw_inv1) ? raw_inv1 : 0.0f;
                const bool upd0 = r0_active && (m_tile0 != pk_neg_inf() || isnan(m_tile0));
                const bool upd1 = r1_active && (m_tile1 != pk_neg_inf() || isnan(m_tile1));

                float m_new0 = m_max0, alpha0 = 1.0f, l_tile0 = 0.0f, lc_tile0 = 0.0f;
                if (upd0) {
                    m_new0 = pk_nan_fmaxf(m_max0, m_tile0);
                    alpha0 = (m_max0 == pk_neg_inf()) ? 0.0f : expf(m_max0 - m_new0);
#pragma unroll
                    for (int db = 0; db < D_BLKS_Q; ++db) { o_acc[db][0] *= alpha0; o_acc[db][1] *= alpha0; }
#pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
                        for (int c = 0; c < 2; ++c) {
                            const int col = nt * 8 + tg * 2 + c;
                            if ((vis_mask0 >> (nt * 2 + c)) & 1u) {
                                const float pv = isnan(m_new0) ? NAN : expf(s_acc[nt][c] - m_new0);
                                l_tile0 += pv;
                                if (!s_is_sink[col]) lc_tile0 += pv;
                                s_acc[nt][c] = pk_scale_p_v(pv, s_vsc[col], tile_vmax0, inv_vmax0, tile_v_nonfinite);
                            } else {
                                s_acc[nt][c] = 0.0f;
                            }
                        }
                    }
                } else {
                    s_acc[0][0] = 0.0f; s_acc[0][1] = 0.0f; s_acc[1][0] = 0.0f; s_acc[1][1] = 0.0f;
                }

                float m_new1 = m_max1, alpha1 = 1.0f, l_tile1 = 0.0f, lc_tile1 = 0.0f;
                if (upd1) {
                    m_new1 = pk_nan_fmaxf(m_max1, m_tile1);
                    alpha1 = (m_max1 == pk_neg_inf()) ? 0.0f : expf(m_max1 - m_new1);
#pragma unroll
                    for (int db = 0; db < D_BLKS_Q; ++db) { o_acc[db][2] *= alpha1; o_acc[db][3] *= alpha1; }
#pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
                        for (int c = 0; c < 2; ++c) {
                            const int col = nt * 8 + tg * 2 + c;
                            if ((vis_mask1 >> (nt * 2 + c)) & 1u) {
                                const float pv = isnan(m_new1) ? NAN : expf(s_acc[nt][2 + c] - m_new1);
                                l_tile1 += pv;
                                if (!s_is_sink[col]) lc_tile1 += pv;
                                s_acc[nt][2 + c] = pk_scale_p_v(pv, s_vsc[col], tile_vmax1, inv_vmax1, tile_v_nonfinite);
                            } else {
                                s_acc[nt][2 + c] = 0.0f;
                            }
                        }
                    }
                } else {
                    s_acc[0][2] = 0.0f; s_acc[0][3] = 0.0f; s_acc[1][2] = 0.0f; s_acc[1][3] = 0.0f;
                }

                l_tile0  += __shfl_xor_sync(0xffffffffu, l_tile0, 1);
                l_tile0  += __shfl_xor_sync(0xffffffffu, l_tile0, 2);
                lc_tile0 += __shfl_xor_sync(0xffffffffu, lc_tile0, 1);
                lc_tile0 += __shfl_xor_sync(0xffffffffu, lc_tile0, 2);
                l_tile1  += __shfl_xor_sync(0xffffffffu, l_tile1, 1);
                l_tile1  += __shfl_xor_sync(0xffffffffu, l_tile1, 2);
                lc_tile1 += __shfl_xor_sync(0xffffffffu, lc_tile1, 1);
                lc_tile1 += __shfl_xor_sync(0xffffffffu, lc_tile1, 2);
                if (upd0) { l_sum0 = l_sum0 * alpha0 + l_tile0; l_cent0 = l_cent0 * alpha0 + lc_tile0; m_max0 = m_new0; }
                if (upd1) { l_sum1 = l_sum1 * alpha1 + l_tile1; l_cent1 = l_cent1 * alpha1 + lc_tile1; m_max1 = m_new1; }

                const bool any_upd = (__ballot_sync(0xffffffffu, upd0 || upd1) != 0u);
                if (any_upd) {
                    if (!tile_v_nonfinite) {
                        const bool need_mma = (__ballot_sync(0xffffffffu,
                            (upd0 && tile_vmax0 > 0.0f) || (upd1 && tile_vmax1 > 0.0f)) != 0u);
                        if (need_mma) {
                            uint32_t pa0       = pk_pack_bf16x2(s_acc[0][0], s_acc[0][1]);
                            const uint32_t pa1 = pk_pack_bf16x2(s_acc[0][2], s_acc[0][3]);
                            const uint32_t pa2 = pk_pack_bf16x2(s_acc[1][0], s_acc[1][1]);
                            const uint32_t pa3 = pk_pack_bf16x2(s_acc[1][2], s_acc[1][3]);
#pragma unroll
                            for (int db = 0; db < D_BLKS_Q; ++db) {
                                const int d_row = d_base + db * 8 + grp;
                                const uint32_t vb0 = pk_ld_u32_pair(&smem.run.kv.sV_T[d_row][pk_sv_swiz16(d_row, tg * 2)]);
                                const uint32_t vb1 = pk_ld_u32_pair(&smem.run.kv.sV_T[d_row][pk_sv_swiz16(d_row, tg * 2 + 8)]);
                                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                                pk_mma_m16n8k16_bf16(t0, t1, t2, t3, pa0, pa1, pa2, pa3, vb0, vb1);
                                if (upd0 && tile_vmax0 > 0.0f) {
                                    o_acc[db][0] = fmaf(t0, tile_vmax0, o_acc[db][0]);
                                    o_acc[db][1] = fmaf(t1, tile_vmax0, o_acc[db][1]);
                                }
                                if (upd1 && tile_vmax1 > 0.0f) {
                                    o_acc[db][2] = fmaf(t2, tile_vmax1, o_acc[db][2]);
                                    o_acc[db][3] = fmaf(t3, tile_vmax1, o_acc[db][3]);
                                }
                                if ((db & 3) == 3) {
#if defined(__CUDA_ARCH__)
                                    asm volatile("" : "+r"(pa0) : "f"(o_acc[db][0]), "f"(o_acc[db][2]));
#endif
                                }
                            }
                        }
                    } else {
                        const int quad_base = grp * 4;
#pragma unroll
                        for (int nt = 0; nt < 2; ++nt) {
#pragma unroll 1
                            for (int src_tg = 0; src_tg < 4; ++src_tg) {
                                const int src_lane  = quad_base + src_tg;
                                const uint32_t vm0  = __shfl_sync(0xffffffffu, vis_mask0, src_lane);
                                const uint32_t vm1  = __shfl_sync(0xffffffffu, vis_mask1, src_lane);
                                const float p00     = __shfl_sync(0xffffffffu, s_acc[nt][0], src_lane);
                                const float p01     = __shfl_sync(0xffffffffu, s_acc[nt][1], src_lane);
                                const float p10     = __shfl_sync(0xffffffffu, s_acc[nt][2], src_lane);
                                const float p11     = __shfl_sync(0xffffffffu, s_acc[nt][3], src_lane);
#pragma unroll 1
                                for (int c = 0; c < 2; ++c) {
                                    const int col     = nt * 8 + src_tg * 2 + c;
                                    const float pv0   = (c == 0) ? p00 : p01;
                                    const float pv1   = (c == 0) ? p10 : p11;
                                    const bool act0   = upd0 && (((vm0 >> (nt * 2 + c)) & 1u) != 0u);
                                    const bool act1   = upd1 && (((vm1 >> (nt * 2 + c)) & 1u) != 0u);
                                    if (act0 || act1) {
#pragma unroll
                                        for (int db = 0; db < D_BLKS_Q; ++db) {
                                            const int d0 = d_base + db * 8 + tg * 2;
                                            const int d1 = d0 + 1;
                                            const float v0 = bw::bf16_to_f32(smem.run.kv.sV_T[d0][pk_sv_swiz16(d0, col)]);
                                            const float v1 = bw::bf16_to_f32(smem.run.kv.sV_T[d1][pk_sv_swiz16(d1, col)]);
                                            if (act0) { o_acc[db][0] += pv0 * v0; o_acc[db][1] += pv0 * v1; }
                                            if (act1) { o_acc[db][2] += pv1 * v0; o_acc[db][3] += pv1 * v1; }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    /* ---- Epilogue ---- */
    if constexpr (SPLIT_KV) {
        __syncthreads(); /* smem.run is dead; stage into smem.wht[16][516] for coalesced transposed write. */
        if (wid == 0 && tg == 0) {
            smem.wht[grp][HD]         = m_max0;
            smem.wht[grp][HD + 1]     = l_sum0;
            smem.wht[grp][HD + 2]     = l_cent0;
            smem.wht[grp + 8][HD]     = m_max1;
            smem.wht[grp + 8][HD + 1] = l_sum1;
            smem.wht[grp + 8][HD + 2] = l_cent1;
        }
#pragma unroll
        for (int db = 0; db < D_BLKS_Q; ++db) {
            const int d0 = d_base + db * 8 + tg * 2;
            smem.wht[grp][d0]         = o_acc[db][0];
            smem.wht[grp][d0 + 1]     = o_acc[db][1];
            smem.wht[grp + 8][d0]     = o_acc[db][2];
            smem.wht[grp + 8][d0 + 1] = o_acc[db][3];
        }
        __syncthreads();
        for (int r = wid; r < BM; r += 4) {
            if (s_valid_q[r]) {
                const int64_t head_idx = s_row[r] * cfg.q_heads + s_qh[r];
                float* dst = scratch + (head_idx * cfg.n_splits + sp) * kProkvSplitStride;
#pragma unroll
                for (int j = 0; j < VPL; ++j)
                    dst[j * 32 + lane] = smem.wht[r][lane * VPL + j];
                if (lane == 0) {
                    dst[HD]     = smem.wht[r][HD];
                    dst[HD + 1] = smem.wht[r][HD + 1];
                    dst[HD + 2] = smem.wht[r][HD + 2];
                }
            }
        }
        return;
    }

    const bool bad0  = valid0 && (isnan(m_max0) || isnan(l_sum0));
    const bool bad1  = valid1 && (isnan(m_max1) || isnan(l_sum1));
    const float inv0 = bad0 ? NAN : ((valid0 && l_sum0 > 0.0f) ? (1.0f / l_sum0) : 0.0f);
    const float inv1 = bad1 ? NAN : ((valid1 && l_sum1 > 0.0f) ? (1.0f / l_sum1) : 0.0f);
    const float wmu0 = (!bad0 && valid0 && l_sum0 > 0.0f) ? (l_cent0 / l_sum0) : 0.0f;
    const float wmu1 = (!bad1 && valid1 && l_sum1 > 0.0f) ? (l_cent1 / l_sum1) : 0.0f;

    __syncthreads(); /* smem.run is dead; repurpose smem.wht[16][516] for inv-WHT + mu_V restore! */
    if (wid == 0 && tg == 0) {
        s_bad_row[grp]     = bad0 ? 1 : 0;
        s_bad_row[grp + 8] = bad1 ? 1 : 0;
        smem.wht[grp][HD]     = wmu0;
        smem.wht[grp + 8][HD] = wmu1;
    }
#pragma unroll
    for (int db = 0; db < D_BLKS_Q; ++db) {
        const int d0 = d_base + db * 8 + tg * 2;
        smem.wht[grp][d0]         = (valid0 && !bad0) ? (o_acc[db][0] * inv0) : 0.0f;
        smem.wht[grp][d0 + 1]     = (valid0 && !bad0) ? (o_acc[db][1] * inv0) : 0.0f;
        smem.wht[grp + 8][d0]     = (valid1 && !bad1) ? (o_acc[db][2] * inv1) : 0.0f;
        smem.wht[grp + 8][d0 + 1] = (valid1 && !bad1) ? (o_acc[db][3] * inv1) : 0.0f;
    }
    __syncthreads();

    for (int r = wid; r < BM; r += 4) {
        if (!s_valid_q[r]) continue;
        uint16_t* o_ptr = out + s_row[r] * cfg.o_rs + s_qh[r] * cfg.o_hs;
        if (s_bad_row[r]) {
#pragma unroll
            for (int j = 0; j < VPL; ++j)
                o_ptr[static_cast<int64_t>(lane * VPL + j) * cfg.o_ds] = bw::f32_to_bf16(NAN);
        } else {
            float ov[VPL];
#pragma unroll
            for (int j = 0; j < VPL; ++j) ov[j] = smem.wht[r][lane * VPL + j];
            if constexpr (KV_MODE >= 3) {
                bw_kvr::inv<HD>(ov, lane, cfg.wht_norm, (cfg.rot_mask >> 1) & 1);
            }
            const float w_mu = smem.wht[r][HD];
            if (cfg.prokv != 0 && w_mu != 0.0f) {
                const int64_t slot_r = static_cast<int64_t>(sidx[s_seq[r] * cfg.sidx_rs]);
                if (slot_r >= 0 && slot_r < cfg.n_states) {
                    const uint8_t* hpr = pk_head_cptr(st, slot_r, kvh, cfg.kv_heads, HD);
                    if ((*pk_flagsc(hpr, HD) & RAD_PROKV_F_ACTIVE) != 0) {
                        const float* muv_r = pk_mu_vc(hpr, HD);
#pragma unroll
                        for (int j = 0; j < VPL; ++j)
                            ov[j] = fmaf(w_mu, muv_r[lane * VPL + j], ov[j]);
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < VPL; ++j)
                o_ptr[static_cast<int64_t>(lane * VPL + j) * cfg.o_ds] = bw::f32_to_bf16(ov[j]);
        }
    }
}

/* ---- Static Split-KV envelope & launch-time split selection ---- */
static inline int64_t pk_compute_scratch_bytes(int64_t max_seqs, int64_t q_len,
                                               int64_t q_heads, int64_t max_ctx) {
    if (q_heads <= 0) return 0;
    if (max_ctx > 0 && max_ctx < 64) return 0;
    const int64_t ql = (q_len > 1) ? q_len : 1;
    const int64_t rows_cap = (max_seqs > 0)
                           ? ((max_seqs >= 32 || ql >= 32) ? 32 : std::min<int64_t>(32, max_seqs * ql))
                           : 32;
    int64_t per_split = 0;
    if (bw::bw_checked_mul_i64(rows_cap, q_heads, &per_split) ||
        bw::bw_checked_mul_i64(per_split, static_cast<int64_t>(kProkvSplitStride) * static_cast<int64_t>(sizeof(float)), &per_split) ||
        per_split <= 0)
        return 0;

    int64_t want_sp = (384 + rows_cap * q_heads - 1) / (rows_cap * q_heads);
    if (want_sp < 24) want_sp = 24;
    if (want_sp > kProkvMaxSplits) want_sp = kProkvMaxSplits;
    const int64_t cap_sp = std::max<int64_t>(1, kProkvMaxScratchBytes / per_split);
    int64_t splits = std::min(want_sp, cap_sp);
    if (max_ctx > 0) {
        const int64_t max_by_ctx = std::max<int64_t>(1, max_ctx / 32);
        splits = std::min(splits, max_by_ctx);
    }
    if (splits < 2) return 0;
    int64_t need = 0;
    if (bw::bw_checked_mul_i64(per_split, splits, &need)) return 0;
    return (need + 255) & ~static_cast<int64_t>(255);
}

static inline int32_t pk_choose_gqa_splits(int64_t rows, int64_t q_heads, int64_t kv_heads,
                                           int64_t max_ctx, int64_t scratch_bytes) {
    if (rows <= 0 || q_heads <= 0 || kv_heads <= 0 || rows > 32 || max_ctx < 64 || scratch_bytes <= 0)
        return 1;
    int64_t per_split = 0;
    if (bw::bw_checked_mul_i64(rows, q_heads, &per_split) ||
        bw::bw_checked_mul_i64(per_split, static_cast<int64_t>(kProkvSplitStride) * static_cast<int64_t>(sizeof(float)), &per_split) ||
        per_split <= 0)
        return 1;
    int64_t rqh = 0, rkvh = 0;
    if (bw::bw_checked_mul_i64(rows, q_heads, &rqh) || rqh <= 0 ||
        bw::bw_checked_mul_i64(rows, kv_heads, &rkvh) || rkvh <= 0)
        return 1;
    const int64_t max_by_mem = scratch_bytes / per_split;
    const int64_t max_by_ctx = max_ctx / 32;
    int64_t want = (384 + rqh - 1) / rqh;
    const int64_t want_gqa = (192 + rkvh - 1) / rkvh;
    if (want_gqa > want) want = want_gqa;
    if (want < 4) want = 4;
    const int64_t sp = std::min({ want, static_cast<int64_t>(kProkvMaxSplits), max_by_mem, max_by_ctx });
    return (sp >= 2) ? static_cast<int32_t>(sp) : 1;
}

static inline int32_t pk_choose_tc_splits(int64_t rows, int64_t n_base_tiles, int64_t q_heads,
                                          int64_t max_ctx, int64_t scratch_bytes) {
    if (rows <= 0 || n_base_tiles <= 0 || n_base_tiles >= 96 || rows > 32 ||
        max_ctx < 1024 || scratch_bytes <= 0)
        return 1;
    int64_t per_split = 0;
    if (bw::bw_checked_mul_i64(rows, q_heads, &per_split) ||
        bw::bw_checked_mul_i64(per_split, static_cast<int64_t>(kProkvSplitStride) * static_cast<int64_t>(sizeof(float)), &per_split) ||
        per_split <= 0)
        return 1;
    const int64_t max_by_mem = scratch_bytes / per_split;
    const int64_t max_by_ctx = max_ctx / 128; /* >= 8 BN=16 tiles per split */
    const int64_t want       = (192 + n_base_tiles - 1) / n_base_tiles;
    const int64_t sp = std::min({ want, static_cast<int64_t>(kProkvMaxSplits), max_by_mem, max_by_ctx });
    return (sp >= 2) ? static_cast<int32_t>(sp) : 1;
}

template <int KV_MODE, bool TREE>
static int pk_launch_attn_mode(const RadArgs* a,
                               const RadTensor* q, const RadTensor* kv,
                               const RadTensor* bt, const RadTensor* su,
                               const RadTensor* kd, const RadTensor* vd,
                               const RadTensor* cus, const RadTensor* tpar,
                               const RadTensor* sidx, const RadTensor* st,
                               const RadTensor* out,
                               const ProkvAttnCfg& cfg, bool use_tc,
                               int64_t n_tc_base_tiles, cudaStream_t cs) {
    const uint16_t* q_p    = static_cast<const uint16_t*>(q->data);
    const int32_t*  bt_p   = static_cast<const int32_t*>(bt->data);
    const int32_t*  su_p   = static_cast<const int32_t*>(su->data);
    const void*     kd_p   = kd ? kd->data : nullptr;
    const void*     vd_p   = vd ? vd->data : nullptr;
    const int32_t*  cu_p   = cus ? static_cast<const int32_t*>(cus->data) : nullptr;
    const int32_t*  tp_p   = (TREE && tpar) ? static_cast<const int32_t*>(tpar->data) : nullptr;
    const int32_t*  si_p   = static_cast<const int32_t*>(sidx->data);
    const int32_t*  st_p   = static_cast<const int32_t*>(st->data);
    uint16_t*       out_p  = static_cast<uint16_t*>(out->data);
    float*          sc_p   = (cfg.n_splits > 1) ? static_cast<float*>(a->scratch) : nullptr;

    if (use_tc) {
        int64_t total_blks = n_tc_base_tiles;
        if (cfg.n_splits > 1 &&
            bw::bw_checked_mul_i64(n_tc_base_tiles, static_cast<int64_t>(cfg.n_splits), &total_blks))
            return RAD_E_SHAPE;
        if (!bw::grid_fits_1d(total_blks)) return RAD_E_SHAPE;
        const unsigned grid = static_cast<unsigned>(total_blks);
        if (cfg.n_splits > 1) {
            bw_prokv_tc512_kernel<KV_MODE, TREE, true><<<grid, 128, 0, cs>>>(
                q_p, kv->data, bt_p, su_p, kd_p, vd_p, cu_p, tp_p, si_p, st_p, out_p, sc_p, cfg);
        } else {
            bw_prokv_tc512_kernel<KV_MODE, TREE, false><<<grid, 128, 0, cs>>>(
                q_p, kv->data, bt_p, su_p, kd_p, vd_p, cu_p, tp_p, si_p, st_p, out_p, nullptr, cfg);
        }
    } else {
        int64_t grid_i64 = 0;
        if (bw::bw_checked_mul_i64(cfg.rows, cfg.kv_heads, &grid_i64) ||
            bw::bw_checked_mul_i64(grid_i64, static_cast<int64_t>(cfg.n_splits), &grid_i64) ||
            !bw::grid_fits_1d(grid_i64))
            return RAD_E_SHAPE;
        const unsigned grid = static_cast<unsigned>(grid_i64);
        const unsigned blk  = static_cast<unsigned>(cfg.gqa * 32);
        bw_prokv_gqa_kernel<KV_MODE, TREE><<<grid, blk, 0, cs>>>(
            q_p, kv->data, bt_p, su_p, kd_p, vd_p, cu_p, tp_p, si_p, st_p, out_p, sc_p, cfg);
    }

    const int rc1 = bw::check_cuda(cudaGetLastError());
    if (rc1 != RAD_OK || cfg.n_splits <= 1) return rc1;

    constexpr int kCombineThreads = 256;
    int64_t n_warps2 = 0, n_thr2 = 0, num2 = 0;
    if (bw::bw_checked_mul_i64(cfg.rows, cfg.q_heads, &n_warps2) ||
        bw::bw_checked_mul_i64(n_warps2, 32, &n_thr2) ||
        bw::bw_checked_add_i64(n_thr2, kCombineThreads - 1, &num2))
        return RAD_E_SHAPE;
    const int64_t grid2_i64 = num2 / kCombineThreads;
    if (!bw::grid_fits_1d(grid2_i64)) return RAD_E_SHAPE;
    constexpr bool kRotOut = (KV_MODE >= 3);
    bw_prokv_combine_kernel<kRotOut><<<static_cast<unsigned>(grid2_i64), kCombineThreads, 0, cs>>>(
        sc_p, cu_p, si_p, st_p, out_p, cfg);
    return bw::check_cuda(cudaGetLastError());
}

static int bw_attn_paged_prokv_impl(const RadArgs* a, RadStream s, bool is_tree) {
    const int need = is_tree ? 11 : 10;
    if (!a || a->n_t < need) return RAD_E_INVAL;
    const RadTensor* q    = rad_arg_in(a, 0);
    const RadTensor* kv   = rad_arg_in(a, 1);
    const RadTensor* bt   = rad_arg_in(a, 2);
    const RadTensor* su   = rad_arg_in(a, 3);
    const RadTensor* kd   = rad_arg_in(a, 4); /* optional */
    const RadTensor* vd   = rad_arg_in(a, 5); /* optional */
    const RadTensor* cus  = rad_arg_in(a, 6); /* optional */
    const RadTensor* out  = rad_arg_in(a, 7);
    const RadTensor* tpar = is_tree ? rad_arg_in(a, 8) : nullptr;
    const RadTensor* sidx = rad_arg_in(a, is_tree ? 9 : 8);
    const RadTensor* st   = rad_arg_in(a, is_tree ? 10 : 9);
    if (!q || !kv || !bt || !su || !out || !sidx || !st) return RAD_E_INVAL;
    if (!q->data || !kv->data || !bt->data || !su->data || !out->data || !sidx->data || !st->data)
        return RAD_E_INVAL;
    if (cus && !cus->data) return RAD_E_INVAL;
    if (is_tree && (!tpar || !tpar->data)) return RAD_E_INVAL;

    if (q->dtype != RAD_BF16 || out->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (bt->dtype != RAD_I32 || su->dtype != RAD_I32 || (cus && cus->dtype != RAD_I32) ||
        (tpar && tpar->dtype != RAD_I32) || sidx->dtype != RAD_I32 || st->dtype != RAD_I32)
        return RAD_E_DTYPE;
    if ((kd && !bw::is_float_dt(kd->dtype)) || (vd && !bw::is_float_dt(vd->dtype)))
        return RAD_E_DTYPE;

    const int kv_mode = pk_kv_mode_from_dt(kv->dtype);
    if (kv_mode < 0) return RAD_E_DTYPE;
    if (const char* kvd = rad_args_gets_or(a, "kv_dtype", nullptr)) {
        if (*kvd) {
            const uint32_t want = rad_dtype_parse(kvd);
            if (want == static_cast<uint32_t>(RAD_DT_INVALID) || want != kv->dtype) return RAD_E_DTYPE;
        }
    }

    const int64_t hd     = rad_args_geti_or(a, "head_dim", kProkvHd);
    const int64_t gqa    = rad_args_geti_or(a, "gqa", 1);
    const int64_t bs     = rad_args_geti_or(a, "block_size", 16);
    const int64_t causal = rad_args_geti_or(a, "causal", 1);
    const int64_t window = rad_args_geti_or(a, "window", 0);
    const int64_t n_sink = rad_args_geti_or(a, "n_sink", 0);
    const int64_t prokv  = rad_args_geti_or(a, "prokv", 0);
    const int64_t rot    = rad_args_geti_or(a, "rotary_dim", hd);
    const char*   ladder = rad_args_gets_or(a, "ladder", "head");
    if (ladder && std::strcmp(ladder, "head") != 0) return RAD_E_UNSUPPORTED;
    if (is_tree && causal == 0) return RAD_E_UNSUPPORTED;
    if (hd != kProkvHd || bs != 16 || window < 0 || window > INT32_MAX) return RAD_E_SHAPE;
    if (gqa != 1 && gqa != 2 && gqa != 4 && gqa != 8 && gqa != 16) return RAD_E_SHAPE;
    if (n_sink < 0 || n_sink > RAD_PROKV_MAX_SINK) return RAD_E_SHAPE;
    if (rot <= 0 || rot > 128 || (rot & 1) != 0) return RAD_E_SHAPE;

    const int64_t row_e = rad_kv_row_elems(kv->dtype, hd);
    if (kv->rank != 4 || kv->shape[0] <= 0 || kv->shape[1] <= 0 || kv->shape[2] != 16 ||
        kv->shape[3] != row_e || kv->stride[3] != 1)
        return RAD_E_SHAPE;
    if (kv_mode >= 3 && ((kv->stride[2] & 3) != 0 || (kv->stride[1] & 3) != 0 ||
                         (kv->stride[0] & 3) != 0 ||
                         (reinterpret_cast<uintptr_t>(kv->data) & 3u) != 0u))
        return RAD_E_STRIDE;

    const int64_t kvh = kv->shape[1];
    if (!pk_check_state(st, kvh, hd)) return RAD_E_SHAPE;
    int64_t qh = 0;
    if (bw::bw_checked_mul_i64(kvh, gqa, &qh) || qh <= 0) return RAD_E_SHAPE;

    int64_t q_rows = 0, q_rs = 0, q_hs = 0, q_ds = 1;
    int64_t o_rows = 0, o_rs = 0, o_hs = 0, o_ds = 1;
    if (!pk_head_view(q, qh, hd, &q_rows, &q_rs, &q_hs, &q_ds) ||
        !pk_head_view(out, qh, hd, &o_rows, &o_rs, &o_hs, &o_ds))
        return RAD_E_SHAPE;
    if (q_rows <= 0 || o_rows < q_rows) return RAD_E_SHAPE;

    const int64_t n_seq = rad_tensor_numel(su);
    if (n_seq <= 0 || !bw::is_contig_tensor(su)) return RAD_E_SHAPE;
    if (!cus && (q_rows % n_seq) != 0) return RAD_E_SHAPE;
    if (cus && (rad_tensor_numel(cus) != n_seq + 1 || !bw::is_contig_tensor(cus)))
        return RAD_E_SHAPE;
    if (tpar && (rad_tensor_numel(tpar) < q_rows || !bw::is_contig_tensor(tpar)))
        return RAD_E_SHAPE;
    if ((sidx->rank >= 2 && sidx->shape[0] < n_seq) ||
        (sidx->rank < 2 && rad_tensor_numel(sidx) < n_seq))
        return RAD_E_SHAPE;
    const int64_t sidx_rs = (sidx->rank >= 1) ? sidx->stride[0] : 1;

    const int64_t fixed_q_len = cus ? 0 : (q_rows / n_seq);
    if (is_tree && !cus && fixed_q_len > 64) return RAD_E_UNSUPPORTED;

    if (bt->rank >= 2 && bt->shape[bt->rank - 2] < n_seq) return RAD_E_SHAPE;
    const int64_t max_blocks = (bt->rank >= 2) ? bt->shape[bt->rank - 1]
                                               : (rad_tensor_numel(bt) / n_seq);
    const int64_t bt_cs      = (bt->rank >= 2) ? bt->stride[bt->rank - 1]
                                               : ((bt->rank == 1) ? bt->stride[0] : 1);
    int64_t bt_rs = 0;
    if (bt->rank >= 2) bt_rs = bt->stride[bt->rank - 2];
    else if (bw::bw_checked_mul_i64(max_blocks, bt_cs, &bt_rs)) return RAD_E_SHAPE;
    int64_t need_bt = 0;
    if (max_blocks <= 0 || max_blocks > INT32_MAX / 16 ||
        bw::bw_checked_mul_i64(n_seq, max_blocks, &need_bt) || rad_tensor_numel(bt) < need_bt)
        return RAD_E_SHAPE;

    const double scale  = rad_args_getf_or(a, "scale", 1.0 / std::sqrt(static_cast<double>(hd)));
    const double theta  = rad_args_getf_or(a, "theta", 1000000.0);
    const double rscale = rad_args_getf_or(a, "rope_scale", 1.0);
    if (!std::isfinite(scale) || !std::isfinite(theta) || theta <= 0.0 || !std::isfinite(rscale))
        return RAD_E_INVAL;

    ProkvAttnCfg cfg{};
    std::memset(&cfg, 0, sizeof cfg);
    cfg.rows        = q_rows;
    cfg.n_seq       = n_seq;
    cfg.fixed_q_len = fixed_q_len;
    cfg.q_heads     = qh;
    cfg.kv_heads    = kvh;
    cfg.gqa         = gqa;
    cfg.max_blocks  = max_blocks;
    cfg.bt_rs       = bt_rs;
    cfg.bt_cs       = bt_cs;
    cfg.q_rs        = q_rs;
    cfg.q_hs        = q_hs;
    cfg.q_ds        = q_ds;
    cfg.o_rs        = o_rs;
    cfg.o_hs        = o_hs;
    cfg.o_ds        = o_ds;
    cfg.kv_blocks   = kv->shape[0];
    cfg.kv_sb       = kv->stride[0];
    cfg.kv_sh       = kv->stride[1];
    cfg.kv_so       = kv->stride[2];
    cfg.kv_sd       = kv->stride[3];
    cfg.sidx_rs     = sidx_rs;
    cfg.n_states    = st->shape[0];
    cfg.has_kdes    = kd ? 1 : 0;
    cfg.has_vdes    = vd ? 1 : 0;
    cfg.kdes_nel    = kd ? rad_tensor_numel(kd) : 0;
    cfg.vdes_nel    = vd ? rad_tensor_numel(vd) : 0;
    cfg.kdes_v      = bw::make_view(kd);
    cfg.vdes_v      = bw::make_view(vd);
    cfg.scale       = static_cast<float>(scale);
    cfg.theta       = static_cast<float>(theta);
    cfg.rscale      = static_cast<float>(rscale);
    cfg.wht_norm    = (kv_mode >= 3) ? rad_kv_i4r_norm(kProkvHd) : 1.0f;
    cfg.causal      = (causal != 0) ? 1 : 0;
    cfg.window      = static_cast<int32_t>(window);
    cfg.n_sink      = static_cast<int32_t>(n_sink);
    cfg.prokv       = (prokv != 0) ? 1 : 0;
    cfg.nfreq       = static_cast<int32_t>(rot / 2);
    cfg.den         = kProkvHd;
    cfg.rot_mask    = (kv_mode >= 3) ? rad_kv_i4r_rot_mask() : 0;
    cfg.has_tpar    = is_tree ? 1 : 0;

    const int64_t q_len_eff = bw_attn::effective_q_len(q_rows, n_seq, cus != nullptr);
    const int64_t max_ctx   = max_blocks * 16;
    const int64_t avail_sc  = (a->scratch && a->scratch_bytes > 0) ? a->scratch_bytes : 0;

    /* Route multi-token prefill & verify (q_len_eff >= 2 && q_len_eff * gqa >= 16) to TC512
     * Tensor-Core FA2; route single-token decode (q_len_eff == 1) and narrow batches to GQA Split-KV. */
    const bool use_tc = (q_len_eff >= 2) && (q_len_eff >= (16 + gqa - 1) / gqa);
    int64_t n_tc_base_tiles = 0;
    if (use_tc) {
        if (!cus) {
            int64_t items_per_seq = 0, items_pad = 0, seq_kvh = 0;
            if (bw::bw_checked_mul_i64(fixed_q_len, gqa, &items_per_seq) ||
                bw::bw_checked_add_i64(items_per_seq, 15, &items_pad) ||
                bw::bw_checked_mul_i64(n_seq, kvh, &seq_kvh) ||
                bw::bw_checked_mul_i64(seq_kvh, items_pad / 16, &n_tc_base_tiles))
                return RAD_E_SHAPE;
        } else {
            int64_t total_items = 0, items_pad = 0;
            if (bw::bw_checked_mul_i64(q_rows, gqa, &total_items) ||
                bw::bw_checked_add_i64(total_items, 15, &items_pad) ||
                bw::bw_checked_mul_i64(items_pad / 16, kvh, &n_tc_base_tiles))
                return RAD_E_SHAPE;
        }
        cfg.n_splits = pk_choose_tc_splits(q_rows, n_tc_base_tiles, qh, max_ctx, avail_sc);
    } else {
        cfg.n_splits = pk_choose_gqa_splits(q_rows, qh, kvh, max_ctx, avail_sc);
    }

    bw::drain_stale_error(is_tree ? "bw_attn_paged_prokv_tree" : "bw_attn_paged_prokv");
    cudaStream_t cs = bw::to_cuda_stream(s);

#define BW_PROKV_DISPATCH(MODE_)                                                              \
    if (is_tree)                                                                              \
        return pk_launch_attn_mode<MODE_, true>(a, q, kv, bt, su, kd, vd, cus, tpar, sidx,    \
                                                st, out, cfg, use_tc, n_tc_base_tiles, cs);   \
    else                                                                                      \
        return pk_launch_attn_mode<MODE_, false>(a, q, kv, bt, su, kd, vd, cus, tpar, sidx,   \
                                                 st, out, cfg, use_tc, n_tc_base_tiles, cs);

    switch (kv_mode) {
        case 0: BW_PROKV_DISPATCH(0);
        case 2: BW_PROKV_DISPATCH(2);
        case 3: BW_PROKV_DISPATCH(3);
        case 4: BW_PROKV_DISPATCH(4);
        case 5: BW_PROKV_DISPATCH(5);
        default: return RAD_E_DTYPE;
    }
#undef BW_PROKV_DISPATCH
}

}  /* namespace */

extern "C" {

int bw_rad_gemma4_prokv_update(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 6) return RAD_E_INVAL;
    const RadTensor* k    = rad_arg_in(a, 0);
    const RadTensor* kw   = rad_arg_in(a, 1);
    const RadTensor* pos  = rad_arg_in(a, 2);
    const RadTensor* cus  = rad_arg_in(a, 3);
    const RadTensor* sidx = rad_arg_in(a, 4);
    const RadTensor* st   = rad_arg_in(a, 5);
    if (!k || !kw || !pos || !cus || !sidx || !st) return RAD_E_INVAL;
    if (!k->data || !kw->data || !pos->data || !cus->data || !sidx->data || !st->data)
        return RAD_E_INVAL;

    const int64_t hd     = rad_args_geti_or(a, "head_dim", 0);
    const int64_t nkv    = rad_args_geti_or(a, "n_head_kv", 0);
    const int64_t n_sink = rad_args_geti_or(a, "n_sink", 0);
    const int64_t prokv  = rad_args_geti_or(a, "prokv", 0);
    if (hd != kProkvHd || nkv <= 0 || n_sink < 0 || n_sink > RAD_PROKV_MAX_SINK) return RAD_E_SHAPE;
    if (k->dtype != RAD_BF16 || (kw->dtype != RAD_BF16 && kw->dtype != RAD_F32)) return RAD_E_DTYPE;
    if (pos->dtype != RAD_I32 || cus->dtype != RAD_I32 || sidx->dtype != RAD_I32 || st->dtype != RAD_I32)
        return RAD_E_DTYPE;
    if (!pk_check_state(st, nkv, hd)) return RAD_E_SHAPE;
    if (rad_tensor_numel(kw) != hd || (kw->rank > 1 && !bw::is_contig_tensor(kw))) return RAD_E_SHAPE;

    int64_t m_rows = 0, k_rs = 0, k_hs = 0, k_ds = 1;
    if (!pk_head_view(k, nkv, hd, &m_rows, &k_rs, &k_hs, &k_ds)) return RAD_E_SHAPE;
    const int64_t n_seq = rad_tensor_numel(cus) - 1;
    if (m_rows <= 0 || n_seq <= 0 || rad_tensor_numel(pos) < m_rows) return RAD_E_SHAPE;
    if ((sidx->rank >= 2 && sidx->shape[0] < n_seq) ||
        (sidx->rank < 2 && rad_tensor_numel(sidx) < n_seq))
        return RAD_E_SHAPE;
    if (!bw::is_contig_tensor(pos) || !bw::is_contig_tensor(cus))
        return RAD_E_STRIDE;

    const double eps  = rad_args_getf_or(a, "eps", 1e-6);
    const double wadd = rad_args_getf_or(a, "wadd", 0.0);
    if (!std::isfinite(eps) || !std::isfinite(wadd)) return RAD_E_INVAL;

    int64_t grid_i64 = 0;
    if (bw::bw_checked_mul_i64(n_seq, nkv, &grid_i64) || !bw::grid_fits_1d(grid_i64))
        return RAD_E_SHAPE;

    ProkvUpdateCfg cfg{};
    std::memset(&cfg, 0, sizeof cfg);
    cfg.n_seq    = n_seq;
    cfg.nkv      = nkv;
    cfg.n_states = st->shape[0];
    cfg.m_rows   = m_rows;
    cfg.k_rs     = k_rs;
    cfg.k_hs     = k_hs;
    cfg.k_ds     = k_ds;
    cfg.kw_ds    = (kw->rank == 1) ? kw->stride[0] : 1;
    cfg.sidx_rs  = (sidx->rank >= 1) ? sidx->stride[0] : 1;
    cfg.eps      = static_cast<float>(eps);
    cfg.wadd     = static_cast<float>(wadd);
    cfg.n_sink   = static_cast<int32_t>(n_sink);
    cfg.prokv    = (prokv != 0) ? 1 : 0;
    cfg.wf32     = (kw->dtype == RAD_F32) ? 1 : 0;

    bw::drain_stale_error("bw_gemma4_prokv_update");
    bw_prokv_update_kernel<<<static_cast<unsigned>(grid_i64), kProkvHd, 0, bw::to_cuda_stream(s)>>>(
        static_cast<const uint16_t*>(k->data), kw->data,
        static_cast<const int32_t*>(pos->data), static_cast<const int32_t*>(cus->data),
        static_cast<const int32_t*>(sidx->data), static_cast<int32_t*>(st->data), cfg);
    return bw::check_cuda(cudaGetLastError());
}

int bw_rad_gemma4_prokv_qnr_store(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 12) return RAD_E_INVAL;
    const RadTensor* q    = rad_arg_in(a, 0);
    const RadTensor* k    = rad_arg_in(a, 1);
    const RadTensor* v    = rad_arg_in(a, 2);
    const RadTensor* pos  = rad_arg_in(a, 3);
    const RadTensor* qw   = rad_arg_in(a, 4);
    const RadTensor* kw   = rad_arg_in(a, 5);
    const RadTensor* sm   = rad_arg_in(a, 6);
    const RadTensor* kv   = rad_arg_in(a, 7);
    const RadTensor* cus  = rad_arg_in(a, 8);
    const RadTensor* su   = rad_arg_in(a, 9);
    const RadTensor* sidx = rad_arg_in(a, 10);
    const RadTensor* st   = rad_arg_in(a, 11);
    if (!q || !k || !v || !pos || !qw || !kw || !sm || !kv || !cus || !su || !sidx || !st)
        return RAD_E_INVAL;
    if (!k->data || !v->data || !pos->data || !qw->data || !kw->data || !sm->data ||
        !kv->data || !cus->data || !su->data || !sidx->data || !st->data)
        return RAD_E_INVAL;

    if (q->dtype != RAD_BF16 || k->dtype != RAD_BF16 || v->dtype != RAD_BF16) return RAD_E_DTYPE;
    if ((qw->dtype != RAD_BF16 && qw->dtype != RAD_F32) ||
        (kw->dtype != RAD_BF16 && kw->dtype != RAD_F32))
        return RAD_E_DTYPE;
    if (pos->dtype != RAD_I32 || sm->dtype != RAD_I32 || cus->dtype != RAD_I32 ||
        su->dtype != RAD_I32 || sidx->dtype != RAD_I32 || st->dtype != RAD_I32)
        return RAD_E_DTYPE;

    const int kv_mode = pk_kv_mode_from_dt(kv->dtype);
    if (kv_mode < 0) return RAD_E_DTYPE;
    if (const char* kvd = rad_args_gets_or(a, "kv_dtype", nullptr)) {
        if (*kvd) {
            const uint32_t want = rad_dtype_parse(kvd);
            if (want == static_cast<uint32_t>(RAD_DT_INVALID) || want != kv->dtype) return RAD_E_DTYPE;
        }
    }

    const int64_t hd     = rad_args_geti_or(a, "head_dim", 0);
    const int64_t nq     = rad_args_geti_or(a, "n_head", 0);
    const int64_t nkv    = rad_args_geti_or(a, "n_head_kv", 0);
    const int64_t rot    = rad_args_geti_or(a, "rotary_dim", hd);
    const int64_t vk     = rad_args_geti_or(a, "v_from_k", 1);
    const int64_t v_norm = rad_args_geti_or(a, "v_norm", 0);
    const int64_t bs     = rad_args_geti_or(a, "block_size", 0);
    const int64_t n_sink = rad_args_geti_or(a, "n_sink", 0);
    const int64_t prokv  = rad_args_geti_or(a, "prokv", 0);
    const double  q_mult = rad_args_getf_or(a, "q_mult", 1.0);
    const char*   mode   = rad_args_gets_or(a, "mode", "neox");
    const char*   ladder = rad_args_gets_or(a, "ladder", "head");
    if (!vk || v_norm != 0 || q_mult != 1.0 ||
        (mode && std::strcmp(mode, "neox") != 0) ||
        (ladder && std::strcmp(ladder, "head") != 0))
        return RAD_E_UNSUPPORTED;
    if (hd != kProkvHd || nq < 0 || nkv <= 0 || bs <= 0 ||
        rot <= 0 || rot > 128 || (rot & 1) != 0 ||
        n_sink < 0 || n_sink > RAD_PROKV_MAX_SINK)
        return RAD_E_SHAPE;

    const int64_t row_e = rad_kv_row_elems(kv->dtype, hd);
    if (kv->rank != 4 || kv->shape[0] <= 0 || kv->shape[1] != nkv || kv->shape[2] != bs ||
        kv->shape[3] != row_e || kv->stride[3] != 1)
        return RAD_E_SHAPE;
    if (kv_mode >= 3 && ((kv->stride[2] & 3) != 0 || (kv->stride[1] & 3) != 0 ||
                         (kv->stride[0] & 3) != 0 ||
                         (reinterpret_cast<uintptr_t>(kv->data) & 3u) != 0u))
        return RAD_E_STRIDE;
    if (!pk_check_state(st, nkv, hd)) return RAD_E_SHAPE;
    if (rad_tensor_numel(qw) != hd || (qw->rank > 1 && !bw::is_contig_tensor(qw)) ||
        rad_tensor_numel(kw) != hd || (kw->rank > 1 && !bw::is_contig_tensor(kw)))
        return RAD_E_SHAPE;

    int64_t mq = 0, q_rs = 0, q_hs = 0, q_ds = 1;
    int64_t mk = 0, k_rs = 0, k_hs = 0, k_ds = 1;
    int64_t mv = 0, v_rs = 0, v_hs = 0, v_ds = 1;
    if (nq > 0 && (!q->data || !pk_head_view(q, nq, hd, &mq, &q_rs, &q_hs, &q_ds))) return RAD_E_SHAPE;
    if (!pk_head_view(k, nkv, hd, &mk, &k_rs, &k_hs, &k_ds)) return RAD_E_SHAPE;
    if (!pk_head_view(v, nkv, hd, &mv, &v_rs, &v_hs, &v_ds)) return RAD_E_SHAPE;
    const int64_t m_rows = (nq > 0) ? mq : mk;
    if (m_rows <= 0 || mk != m_rows || mv != m_rows) return RAD_E_SHAPE;

    const int64_t n_seq = rad_tensor_numel(su);
    if (n_seq <= 0 || rad_tensor_numel(cus) != n_seq + 1 ||
        rad_tensor_numel(pos) < m_rows || rad_tensor_numel(sm) < m_rows)
        return RAD_E_SHAPE;
    if ((sidx->rank >= 2 && sidx->shape[0] < n_seq) ||
        (sidx->rank < 2 && rad_tensor_numel(sidx) < n_seq))
        return RAD_E_SHAPE;
    if (!bw::is_contig_tensor(pos) || !bw::is_contig_tensor(sm) ||
        !bw::is_contig_tensor(cus) || !bw::is_contig_tensor(su))
        return RAD_E_STRIDE;

    const double eps    = rad_args_getf_or(a, "eps", 1e-6);
    const double wadd   = rad_args_getf_or(a, "wadd", 0.0);
    const double theta  = rad_args_getf_or(a, "theta", 1000000.0);
    const double rscale = rad_args_getf_or(a, "scale", 1.0);
    if (!std::isfinite(eps) || !std::isfinite(wadd) || !std::isfinite(theta) ||
        theta <= 0.0 || !std::isfinite(rscale))
        return RAD_E_INVAL;

    int64_t heads_tot = 0, grid_i64 = 0;
    if (bw::bw_checked_add_i64(nq, nkv, &heads_tot) ||
        bw::bw_checked_mul_i64(m_rows, heads_tot, &grid_i64) || !bw::grid_fits_1d(grid_i64))
        return RAD_E_SHAPE;

    ProkvQnrCfg cfg{};
    std::memset(&cfg, 0, sizeof cfg);
    cfg.m_rows     = m_rows;
    cfg.nq         = nq;
    cfg.nkv        = nkv;
    cfg.n_seq      = n_seq;
    cfg.n_states   = st->shape[0];
    cfg.n_blocks   = kv->shape[0];
    cfg.block_size = bs;
    cfg.q_rs = q_rs; cfg.q_hs = q_hs; cfg.q_ds = q_ds;
    cfg.k_rs = k_rs; cfg.k_hs = k_hs; cfg.k_ds = k_ds;
    cfg.v_rs = v_rs; cfg.v_hs = v_hs; cfg.v_ds = v_ds;
    cfg.qw_ds      = (qw->rank == 1) ? qw->stride[0] : 1;
    cfg.kw_ds      = (kw->rank == 1) ? kw->stride[0] : 1;
    cfg.kv_sb      = kv->stride[0];
    cfg.kv_sh      = kv->stride[1];
    cfg.kv_so      = kv->stride[2];
    cfg.kv_sd      = kv->stride[3];
    cfg.sidx_rs    = (sidx->rank >= 1) ? sidx->stride[0] : 1;
    cfg.eps        = static_cast<float>(eps);
    cfg.wadd       = static_cast<float>(wadd);
    cfg.theta      = static_cast<float>(theta);
    cfg.rscale     = static_cast<float>(rscale);
    cfg.wht_norm   = (kv_mode >= 3) ? rad_kv_i4r_norm(kProkvHd) : 1.0f;
    cfg.nfreq      = static_cast<int32_t>(rot / 2);
    cfg.den        = kProkvHd;
    cfg.qw_f32     = (qw->dtype == RAD_F32) ? 1 : 0;
    cfg.kw_f32     = (kw->dtype == RAD_F32) ? 1 : 0;
    cfg.n_sink     = static_cast<int32_t>(n_sink);
    cfg.prokv      = (prokv != 0) ? 1 : 0;
    cfg.rot_mask   = (kv_mode >= 3) ? rad_kv_i4r_rot_mask() : 0;

    bw::drain_stale_error("bw_gemma4_prokv_qnr_store");
    cudaStream_t cs = bw::to_cuda_stream(s);
    const unsigned grid = static_cast<unsigned>(grid_i64);

#define BW_PROKV_QNR_LAUNCH(MODE_)                                                             \
    bw_prokv_qnr_store_kernel<MODE_><<<grid, kProkvHd, 0, cs>>>(                               \
        static_cast<uint16_t*>(q->data), static_cast<uint16_t*>(k->data),                      \
        static_cast<uint16_t*>(v->data), static_cast<const int32_t*>(pos->data),               \
        qw->data, kw->data, static_cast<const int32_t*>(sm->data), kv->data,                   \
        static_cast<const int32_t*>(cus->data), static_cast<const int32_t*>(su->data),         \
        static_cast<const int32_t*>(sidx->data), static_cast<int32_t*>(st->data), cfg)

    switch (kv_mode) {
        case 0: BW_PROKV_QNR_LAUNCH(0); break;
        case 2: BW_PROKV_QNR_LAUNCH(2); break;
        case 3: BW_PROKV_QNR_LAUNCH(3); break;
        case 4: BW_PROKV_QNR_LAUNCH(4); break;
        case 5: BW_PROKV_QNR_LAUNCH(5); break;
        default: return RAD_E_DTYPE;
    }
#undef BW_PROKV_QNR_LAUNCH
    return bw::check_cuda(cudaGetLastError());
}

int64_t bw_rad_attn_paged_prokv_scratch(const RadArgs* a) {
    if (!a) return 0;
    const bool have_t = (a->t && a->n_t >= 4 &&
                         a->t[0].rank > 0 && a->t[1].rank > 0 &&
                         a->t[2].rank > 0 && a->t[3].rank > 0);
    int64_t hd       = rad_args_geti_or(a, "head_dim", kProkvHd);
    int64_t gqa      = rad_args_geti_or(a, "gqa", 1);
    int64_t bs       = rad_args_geti_or(a, "block_size", 16);
    int64_t q_heads  = rad_args_geti_or(a, "n_head", 0);
    int64_t max_seqs = rad_args_geti_or(a, "max_seqs", 0);
    int64_t q_len    = static_cast<int64_t>(rad_param_getdim(a->p, a->n_p, "q_len", 1));
    int64_t max_ctx  = rad_args_geti_or(a, "max_ctx", 0);

    if (have_t) {
        const RadTensor* q  = &a->t[0];
        const RadTensor* kv = &a->t[1];
        const RadTensor* bt = &a->t[2];
        const RadTensor* su = &a->t[3];
        if (hd <= 0 && q->rank >= 3) hd = q->shape[q->rank - 1];
        if (bs <= 0 && kv->rank == 4) bs = kv->shape[2];
        if (q_heads <= 0 && kv->rank == 4 && gqa > 0) {
            int64_t inferred = 0;
            if (!bw::bw_checked_mul_i64(gqa, kv->shape[1], &inferred)) q_heads = inferred;
        }
        const int64_t nseq = rad_tensor_numel(su);
        if (max_seqs <= 0 && nseq > 0) max_seqs = nseq;
        if (hd > 0 && q_heads > 0 && nseq > 0) {
            int64_t qh_hd = 0;
            if (!bw::bw_checked_mul_i64(q_heads, hd, &qh_hd) && qh_hd > 0) {
                const int64_t t_rows = rad_tensor_numel(q) / qh_hd;
                if (t_rows > 0) { max_seqs = t_rows; q_len = 1; }
            }
        }
        if (max_ctx <= 0 && nseq > 0 && bs > 0) {
            const int64_t maxb = (bt->rank >= 2) ? bt->shape[bt->rank - 1]
                                                 : (rad_tensor_numel(bt) / nseq);
            int64_t inferred_ctx = 0;
            if (maxb > 0 && !bw::bw_checked_mul_i64(maxb, bs, &inferred_ctx))
                max_ctx = inferred_ctx;
        }
    }
    if (hd != kProkvHd) return 0;
    if (q_heads <= 0) q_heads = (gqa > 0) ? (gqa * 8) : 32;
    return pk_compute_scratch_bytes(max_seqs, q_len, q_heads, max_ctx);
}

int bw_rad_attn_paged_prokv(const RadArgs* a, RadStream s) {
    return bw_attn_paged_prokv_impl(a, s, false);
}

int bw_rad_attn_paged_prokv_tree(const RadArgs* a, RadStream s) {
    return bw_attn_paged_prokv_impl(a, s, true);
}

}  /* extern "C" */

#endif /* RAD_OMNI_ONLY */
