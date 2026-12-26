/* bw_sdsa.cu -- NemoChonk Sparse DSA & Sparse MQA Blackwell (sm_120) CUDA kernels:
 *   - dsa_quant        (power-of-two E4M3 quantization per row, no Hadamard)
 *   - kv_store_fp8ds   (528-byte/D-scaled FP8 K|V paged KV store with per-128 pow2 scales)
 *   - dsa_index_store  (paged U8 indexer key+scale scatter, unfused FP8 & fused BF16 LayerNorm)
 *   - dsa_token_score  (multi-head FP8 ReLU causal remote indexer scoring + optional cu_part)
 *   - dsa_token_select (bit-exact deterministic 4-pass radix top-k union local sliding window)
 *   - mqa_attn_sparse  (sparse MQA over selected physical slots, bf16/f16/f32/fp8_ds KV,
 *                       plus optional fused FWHT-128 int8 output quantization)
 *
 * All kernels are 100% CUDA-Graph safe (zero cudaMalloc/cudaFree/host-sync) and designed for
 * 0 B local stack / 0 B register spills under nvcc -arch=sm_120.
 */
#include "bw_common.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace {

constexpr int64_t kFp8Group = 128;
constexpr float   kE4m3Max  = 448.0f;

__device__ __forceinline__ float sdsa_ceil_pow2_bits(float x) {
    if (!(x > 0.0f)) return 0.0f;
    if (isinf(x)) return x;
    uint32_t u = __float_as_uint(x);
    u = (u + 0x7FFFFFu) & 0x7F800000u;
    return __uint_as_float(u);
}

__device__ __forceinline__ float sdsa_group_scale(float amax, float floor_amax, float* inv) {
    const float top = fmaxf(amax, floor_amax);
    const float s   = sdsa_ceil_pow2_bits(top / kE4m3Max);
    *inv = (s == 0.0f) ? 0.0f : (1.0f / s);
    return s;
}

__device__ __forceinline__ uint8_t sdsa_code_e4m3(float x, float inv) {
    float v = x * inv;
    if (v > kE4m3Max)  v = kE4m3Max;
    if (v < -kE4m3Max) v = -kE4m3Max;
    return bw::f32_to_fp8e4m3(v);
}

__device__ __forceinline__ float sdsa_ld_f32_bytes(const uint8_t* p) {
    const uint32_t u = static_cast<uint32_t>(p[0])
                     | (static_cast<uint32_t>(p[1]) << 8)
                     | (static_cast<uint32_t>(p[2]) << 16)
                     | (static_cast<uint32_t>(p[3]) << 24);
    return __uint_as_float(u);
}

__device__ __forceinline__ void sdsa_st_f32_bytes(uint8_t* p, float f) {
    const uint32_t u = __float_as_uint(f);
    p[0] = static_cast<uint8_t>(u & 0xFFu);
    p[1] = static_cast<uint8_t>((u >> 8) & 0xFFu);
    p[2] = static_cast<uint8_t>((u >> 16) & 0xFFu);
    p[3] = static_cast<uint8_t>((u >> 24) & 0xFFu);
}

__device__ __forceinline__ uint32_t sdsa_key_f32(float v, int32_t slot) {
    if (slot < 0 || !isfinite(v)) return 0u;
    uint32_t bits = 0u;
    if (v != 0.0f) bits = __float_as_uint(v);
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

__device__ __forceinline__ void sdsa_fwht128_warp(float v[4], int lane) {
    {
        const float a0 = v[0] + v[1], a1 = v[0] - v[1];
        const float a2 = v[2] + v[3], a3 = v[2] - v[3];
        v[0] = a0 + a2; v[1] = a1 + a3;
        v[2] = a0 - a2; v[3] = a1 - a3;
    }
#pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const bool hi = (lane & mask) != 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float p = __shfl_xor_sync(0xFFFFFFFFu, v[j], mask);
            v[j] = hi ? (p - v[j]) : (v[j] + p);
        }
    }
}

__device__ __forceinline__ int8_t sdsa_quant_i8(float x, float inv) {
    const float c = x * inv;
    if (isnan(c)) return 0;
    if (c >= 127.0f)  return 127;
    if (c <= -127.0f) return -127;
    return static_cast<int8_t>(rintf(c));
}

struct SdsaRowsOf {
    int64_t rows;
    int64_t per;
    int64_t rs;
    int64_t piece;

    __device__ __forceinline__ int64_t off(int64_t i) const {
        return (i / per) * rs + (i % per) * piece;
    }
};
static_assert(sizeof(SdsaRowsOf) == 32, "SdsaRowsOf must have zero implicit padding");
static_assert(std::is_trivially_copyable<SdsaRowsOf>::value, "SdsaRowsOf must be trivially copyable");

static inline SdsaRowsOf sdsa_rows_of_n(const RadTensor& t, int64_t n) {
    SdsaRowsOf r{ 0, 1, 0, 0 };
    if (t.rank == 3 && t.shape[1] == 1 && t.shape[0] >= 1 && t.shape[2] >= n &&
        (t.shape[2] % n) == 0 && t.stride[2] == 1 && t.stride[0] >= t.shape[2]) {
        r.per   = t.shape[2] / n;
        r.rows  = t.shape[0] * r.per;
        r.rs    = t.stride[0];
        r.piece = n;
        return r;
    }
    if (t.rank != 2 || t.shape[0] < 1 || t.shape[1] < n || (t.shape[1] % n) != 0 ||
        t.stride[1] != 1 || t.stride[0] < t.shape[1])
        return r;
    r.per   = t.shape[1] / n;
    r.rows  = t.shape[0] * r.per;
    r.rs    = t.stride[0];
    r.piece = n;
    return r;
}

static inline bool sdsa_parse_head_mat(const RadTensor* t, int64_t M, int64_t heads, int64_t dim,
                                       int64_t* rs, int64_t* hs) {
    if (!t || t->shape[0] < M) return false;
    if (t->rank == 3) {
        if (t->shape[1] != heads || t->shape[2] != dim) return false;
        if (t->stride[2] != 1 || t->stride[1] < dim || t->stride[0] < heads * t->stride[1])
            return false;
        *rs = t->stride[0];
        *hs = t->stride[1];
        return true;
    }
    if (t->rank == 2) {
        if (t->shape[1] != heads * dim) return false;
        if (t->stride[1] != 1 || t->stride[0] < heads * dim) return false;
        *rs = t->stride[0];
        *hs = dim;
        return true;
    }
    return false;
}

/* ================================================================== 1. dsa_quant */

/* 1 warp per logical row (4 warps/CTA = 128 threads, 0 SMEM, 0 spills) for n <= 256. */
__global__ __launch_bounds__(128, 6) void bw_dsa_quant_warp_kernel(
    const uint16_t* __restrict__ x, SdsaRowsOf xr,
    uint8_t* __restrict__ q, SdsaRowsOf qr,
    float* __restrict__ s, SdsaRowsOf sr,
    int64_t M, int64_t n, float floor_amax) {
    const int64_t r    = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int     lane = threadIdx.x & 31;
    if (r >= M) return;

    const int64_t xb = xr.off(r);
    const int64_t qb = qr.off(r);
    float lm = 0.0f;
    for (int64_t d = lane; d < n; d += 32) {
        const float af = fabsf(bw::bf16_to_f32(x[xb + d]));
        if (af > lm) lm = af;
    }
    const float amax = bw::warp_max_f32(lm);
    float inv = 0.0f;
    const float sc = sdsa_group_scale(amax, floor_amax, &inv);
    if (lane == 0) s[sr.off(r)] = sc;
    for (int64_t d = lane; d < n; d += 32) {
        q[qb + d] = sdsa_code_e4m3(bw::bf16_to_f32(x[xb + d]), inv);
    }
}

/* 1 CTA (256 threads) per logical row for n > 256 (up to 4096). */
__global__ __launch_bounds__(256) void bw_dsa_quant_cta_kernel(
    const uint16_t* __restrict__ x, SdsaRowsOf xr,
    uint8_t* __restrict__ q, SdsaRowsOf qr,
    float* __restrict__ s, SdsaRowsOf sr,
    int64_t M, int64_t n, float floor_amax) {
    const int64_t r = static_cast<int64_t>(blockIdx.x);
    if (r >= M) return;
    const int64_t xb = xr.off(r);
    const int64_t qb = qr.off(r);
    float lm = 0.0f;
    for (int64_t d = threadIdx.x; d < n; d += 256) {
        const float af = fabsf(bw::bf16_to_f32(x[xb + d]));
        if (af > lm) lm = af;
    }
    const float amax = bw::block_max_f32<256>(lm);
    float inv = 0.0f;
    const float sc = sdsa_group_scale(amax, floor_amax, &inv);
    if (threadIdx.x == 0) s[sr.off(r)] = sc;
    for (int64_t d = threadIdx.x; d < n; d += 256) {
        q[qb + d] = sdsa_code_e4m3(bw::bf16_to_f32(x[xb + d]), inv);
    }
}

/* ================================================================== 2. kv_store_fp8ds */

/* 1 warp per (token t, 128-wide group g): 4 elems/lane in scalar regs -> 0 SMEM, 0 spills. */
__global__ __launch_bounds__(128, 6) void bw_kv_store_fp8ds_kernel(
    const void* __restrict__ k, SdsaRowsOf kr, uint32_t k_dt,
    const void* __restrict__ v, SdsaRowsOf vr, uint32_t v_dt,
    const void* __restrict__ sm, bw::TensorView smv,
    uint8_t* __restrict__ kv, int64_t kv_ps, int64_t kv_ts,
    int64_t M, int64_t D, int64_t bs, int64_t groups, int64_t max_slots) {
    const int64_t gid  = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int     lane = threadIdx.x & 31;
    if (gid >= M * groups) return;

    const int64_t t  = gid / groups;
    const int64_t g  = gid % groups;
    const int64_t sl = bw::ld_int(smv.dtype, sm, bw::offlin(smv, t));
    if (sl < 0 || sl >= max_slots) return;

    const int64_t half_g = groups >> 1;
    const bool    is_v   = (g >= half_g);
    const void*   src    = is_v ? v : k;
    const uint32_t sdt   = is_v ? v_dt : k_dt;
    const int64_t base   = (is_v ? vr.off(t) : kr.off(t)) + (g % half_g) * kFp8Group;
    const int64_t c0     = static_cast<int64_t>(lane) * 4;

    const float x0 = bw::ld_dt(sdt, src, base + c0 + 0);
    const float x1 = bw::ld_dt(sdt, src, base + c0 + 1);
    const float x2 = bw::ld_dt(sdt, src, base + c0 + 2);
    const float x3 = bw::ld_dt(sdt, src, base + c0 + 3);

    const float lm   = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
    const float amax = bw::warp_max_f32(lm);
    float inv = 0.0f;
    const float sc = sdsa_group_scale(amax, 0.0f, &inv);

    uint8_t* dst = kv + (sl / bs) * kv_ps + (sl % bs) * kv_ts;
    const int64_t doff = g * kFp8Group + c0;
    dst[doff + 0] = sdsa_code_e4m3(x0, inv);
    dst[doff + 1] = sdsa_code_e4m3(x1, inv);
    dst[doff + 2] = sdsa_code_e4m3(x2, inv);
    dst[doff + 3] = sdsa_code_e4m3(x3, inv);
    if (lane == 0) sdsa_st_f32_bytes(dst + 2 * D + 4 * g, sc);
}

/* ================================================================== 3. dsa_index_store */

__global__ __launch_bounds__(128) void bw_dsa_index_store_unfused_kernel(
    const uint8_t* __restrict__ k, int64_t k_rs,
    const float* __restrict__ ks, int64_t ks_rs,
    const int32_t* __restrict__ sm, int64_t sm_ds,
    uint8_t* __restrict__ cache, int64_t cp, int64_t ct,
    int64_t M, int64_t n, int64_t bs, int64_t max_slots) {
    const int64_t m = static_cast<int64_t>(blockIdx.x);
    if (m >= M) return;
    const int64_t slot = static_cast<int64_t>(sm[m * sm_ds]);
    if (slot < 0 || slot >= max_slots) return;

    uint8_t*       dst = cache + (slot / bs) * cp + (slot % bs) * ct;
    const uint8_t* src = k + m * k_rs;
    for (int64_t i = threadIdx.x; i < n; i += 128) dst[i] = src[i];
    if (threadIdx.x == 0) sdsa_st_f32_bytes(dst + n, ks[m * ks_rs]);
}

__global__ __launch_bounds__(128) void bw_dsa_index_store_fused_kernel(
    const uint16_t* __restrict__ k, int64_t k_rs,
    const int32_t* __restrict__ sm, int64_t sm_ds,
    uint8_t* __restrict__ cache, int64_t cp, int64_t ct,
    const float* __restrict__ nw, const float* __restrict__ nb,
    const uint16_t* __restrict__ gin, int64_t gin_rs,
    float* __restrict__ gout, int64_t gout_rs, int64_t gate_cols,
    int64_t M, int64_t n, int64_t bs, int64_t max_slots, float eps) {
    const int64_t m = static_cast<int64_t>(blockIdx.x);
    if (m >= M) return;

    if (gin) {
        const uint16_t* gp = gin + m * gin_rs;
        float*          op = gout + m * gout_rs;
        for (int64_t j = threadIdx.x; j < gate_cols; j += 128) op[j] = bw::bf16_to_f32(gp[j]);
    }

    const int64_t slot = static_cast<int64_t>(sm[m * sm_ds]);
    if (slot < 0 || slot >= max_slots) return;

    const uint16_t* xp = k + m * k_rs;
    float sum = 0.0f;
    for (int64_t i = threadIdx.x; i < n; i += 128) sum += bw::bf16_to_f32(xp[i]);
    const float mean = bw::block_sum_f32<128>(sum) / static_cast<float>(n);

    float ss = 0.0f;
    for (int64_t i = threadIdx.x; i < n; i += 128) {
        const float d = bw::bf16_to_f32(xp[i]) - mean;
        ss += d * d;
    }
    const float inv_std = 1.0f / sqrtf(bw::block_sum_f32<128>(ss) / static_cast<float>(n) + eps);

    float lm = 0.0f;
    for (int64_t i = threadIdx.x; i < n; i += 128) {
        float v = (bw::bf16_to_f32(xp[i]) - mean) * inv_std * nw[i];
        if (nb) v += nb[i];
        const float y = bw::bf16_to_f32(bw::f32_to_bf16(v));
        const float af = fabsf(y);
        if (af > lm) lm = af;
    }
    const float amax = bw::block_max_f32<128>(lm);
    float inv = 0.0f;
    const float sc = sdsa_group_scale(amax, 0.0f, &inv);

    uint8_t* dst = cache + (slot / bs) * cp + (slot % bs) * ct;
    for (int64_t i = threadIdx.x; i < n; i += 128) {
        float v = (bw::bf16_to_f32(xp[i]) - mean) * inv_std * nw[i];
        if (nb) v += nb[i];
        const float y = bw::bf16_to_f32(bw::f32_to_bf16(v));
        dst[i] = sdsa_code_e4m3(y, inv);
    }
    if (threadIdx.x == 0) sdsa_st_f32_bytes(dst + n, sc);
}

/* ================================================================== 4. dsa_token_score */

__global__ void bw_dsa_cu_part_kernel(const int32_t* cu, int64_t cu_s0,
                                      int32_t* cu_part, int64_t cup_s0,
                                      int64_t n_elems, int64_t row0) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_elems) return;
    cu_part[i * cup_s0] = static_cast<int32_t>(static_cast<int64_t>(cu[i * cu_s0]) - row0);
}

struct BwDsaScoreParams {
    const uint8_t* q;
    const float*   qs;
    const float*   gate;
    const uint8_t* cache;
    const int32_t* bt;
    const int32_t* pos;
    const int32_t* cu;
    float*         out;

    int64_t rows, cols, row0, n, h, win, bs, seqs, pages;
    int64_t q_s0, q_s1;
    int64_t qs_s0, qs_s1;
    int64_t g_s0, g_s1;
    int64_t cp, ct;
    int64_t bt_s0, bt_s1;
    int64_t pos_s0, cu_s0, out_s0;
    float   norm;
    uint32_t pad0;
};
static_assert(sizeof(BwDsaScoreParams) % 8 == 0, "BwDsaScoreParams must have zero implicit padding");
static_assert(std::is_trivially_copyable<BwDsaScoreParams>::value,
              "BwDsaScoreParams must be trivially copyable");

/* 1 warp per (o, t), 4 warps/CTA (128 threads), 1D flattened grid (no rows<=65535 cap), 0 SMEM, 0 spills. */
__global__ __launch_bounds__(128, 6) void bw_dsa_token_score_kernel(BwDsaScoreParams p) {
    const int64_t wid_g = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int     lane  = threadIdx.x & 31;
    const int64_t o     = wid_g / p.cols;
    const int64_t t     = wid_g % p.cols;
    if (o >= p.rows) return;

    const int64_t r = p.row0 + o;
    int64_t seq = -1;
    for (int64_t s = 0; s < p.seqs; ++s) {
        const int64_t b0 = static_cast<int64_t>(p.cu[s * p.cu_s0]);
        const int64_t e0 = static_cast<int64_t>(p.cu[(s + 1) * p.cu_s0]);
        if (r >= b0 && r < e0) { seq = s; break; }
    }
    const int64_t pos_r = (seq >= 0) ? static_cast<int64_t>(p.pos[r * p.pos_s0]) : -1;
    const int64_t remote_end = (seq >= 0 && pos_r >= 0)
        ? ((pos_r - p.win + 1 > 0) ? (pos_r - p.win + 1) : 0)
        : 0;
    if (seq < 0 || t >= remote_end) {
        if (lane == 0) p.out[o * p.out_s0 + t] = -INFINITY;
        return;
    }

    const int64_t pg = static_cast<int64_t>(p.bt[seq * p.bt_s0 + (t / p.bs) * p.bt_s1]);
    if (pg < 0 || pg >= p.pages) {
        if (lane == 0) p.out[o * p.out_s0 + t] = -INFINITY;
        return;
    }

    const uint8_t* kp   = p.cache + pg * p.cp + (t % p.bs) * p.ct;
    const float    k_sc = sdsa_ld_f32_bytes(kp + p.n);

    float sum = 0.0f;
    for (int64_t head = 0; head < p.h; ++head) {
        const uint8_t* qp = p.q + r * p.q_s0 + head * p.q_s1;
        float dot = 0.0f;
        for (int64_t d = lane; d < p.n; d += 32) {
            dot += bw::fp8e4m3_to_f32(qp[d]) * bw::fp8e4m3_to_f32(kp[d]);
        }
        dot = bw::warp_sum_f32(dot);
        if (lane == 0) {
            const float qsv = p.qs[r * p.qs_s0 + head * p.qs_s1];
            const float gv  = p.gate[r * p.g_s0 + head * p.g_s1];
            const float relu_dot = (dot < 0.0f) ? 0.0f : dot;
            sum += relu_dot * qsv * gv;
        }
    }
    if (lane == 0) p.out[o * p.out_s0 + t] = sum * k_sc * p.norm;
}

/* ================================================================== 5. dsa_token_select */

/* Block-level exclusive prefix sum of boolean flags across 256 threads (8 warps, 32 B SMEM).
 * Returns exclusive offset for this thread and writes block total to *out_total. */
__device__ __forceinline__ int sdsa_block_flag_scan256(int flag, int* s_warp_cnt, int* out_total) {
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    const uint32_t mask = __ballot_sync(0xFFFFFFFFu, flag != 0);
    const int w_off = __popc(mask & ((1u << lane) - 1u));
    if (lane == 0) s_warp_cnt[wid] = __popc(mask);
    __syncthreads();
    if (wid == 0) {
        int v = (lane < 8) ? s_warp_cnt[lane] : 0;
        /* Inclusive scan across 8 lanes (full-warp 0xFFFFFFFFu mask for Volta+/sm_120 ITS),
         * then shift for exclusive. */
        int tot = v;
        for (int d = 1; d < 8; d <<= 1) {
            const int o = __shfl_up_sync(0xFFFFFFFFu, tot, d);
            if (lane < 8 && lane >= d) tot += o;
        }
        if (lane < 8) s_warp_cnt[lane] = tot - v;
        if (lane == 7) s_warp_cnt[8] = tot;
    }
    __syncthreads();
    const int tot   = s_warp_cnt[8];
    const int wbase = s_warp_cnt[wid];
    __syncthreads();
    *out_total = tot;
    return wbase + w_off;
}

struct BwDsaSelectParams {
    const float*   scores;
    const int32_t* bt;
    const int32_t* pos;
    const int32_t* cu;
    int32_t*       slots;
    int32_t*       len;

    int64_t M, topk, win, bs, seqs, max_tok, sc_cols, sc_ld;
    int64_t bt_s0, bt_s1, pos_s0, cu_s0, sl_s0, len_s0;
};
static_assert(sizeof(BwDsaSelectParams) % 8 == 0, "BwDsaSelectParams must have zero implicit padding");
static_assert(std::is_trivially_copyable<BwDsaSelectParams>::value,
              "BwDsaSelectParams must be trivially copyable");

/* 1 CTA (256 threads) per row m: bit-exact deterministic top-k via 4-pass 8-bit MSB radix select.
 * Zero global scratch, ~1.1 KB SMEM, 0 B register spills. */
__global__ __launch_bounds__(256, 2) void bw_dsa_token_select_kernel(BwDsaSelectParams p) {
    const int64_t m = static_cast<int64_t>(blockIdx.x);
    if (m >= p.M) return;

    __shared__ uint32_t s_hist[256];
    __shared__ int      s_warp[10];
    __shared__ uint32_t s_prefix;
    __shared__ int64_t  s_rem_k;
    __shared__ int64_t  s_live_cnt;

    const int tid = threadIdx.x;
    int32_t* dst = p.slots + m * p.sl_s0;
    const int64_t cap = p.topk + p.win;

    int64_t seq = -1;
    for (int64_t s = 0; s < p.seqs; ++s) {
        const int64_t b0 = static_cast<int64_t>(p.cu[s * p.cu_s0]);
        const int64_t e0 = static_cast<int64_t>(p.cu[(s + 1) * p.cu_s0]);
        if (m >= b0 && m < e0) { seq = s; break; }
    }
    const int64_t pos_m = (seq >= 0) ? static_cast<int64_t>(p.pos[m * p.pos_s0]) : -1;
    if (seq < 0 || pos_m < 0) {
        for (int64_t i = tid; i < cap; i += 256) dst[i] = -1;
        if (tid == 0) p.len[m * p.len_s0] = 0;
        return;
    }

    const int64_t win_lo  = (pos_m - p.win + 1 > 0) ? (pos_m - p.win + 1) : 0;
    const int64_t win_hi  = ((pos_m + 1) < p.max_tok) ? (pos_m + 1) : p.max_tok;
    const int64_t s_cols  = p.scores ? ((p.sc_cols < p.max_tok) ? p.sc_cols : p.max_tok) : p.max_tok;
    const int64_t rem_end = (win_lo < s_cols) ? win_lo : s_cols;
    const float*  srow    = p.scores ? (p.scores + m * p.sc_ld) : nullptr;

    auto slot_of = [&](int64_t t) -> int32_t {
        const int64_t pg = static_cast<int64_t>(p.bt[seq * p.bt_s0 + (t / p.bs) * p.bt_s1]);
        return (pg >= 0) ? static_cast<int32_t>(pg * p.bs + (t % p.bs)) : -1;
    };

    /* Pass 0: count live remote candidates. */
    if (tid == 0) s_live_cnt = 0;
    __syncthreads();
    int64_t local_live = 0;
    for (int64_t t = tid; t < rem_end; t += 256) {
        const int32_t sl = slot_of(t);
        const float   v  = srow ? srow[t] : 0.0f;
        if (sdsa_key_f32(v, sl) != 0u) ++local_live;
    }
    /* Reduce local_live across block via s_hist[0..7] (warp sums). */
    const int lane = tid & 31;
    const int wid  = tid >> 5;
    int64_t wsum = local_live;
    for (int off = 16; off > 0; off >>= 1) {
        const uint32_t lo = static_cast<uint32_t>(static_cast<uint64_t>(wsum) & 0xFFFFFFFFu);
        const uint32_t hi = static_cast<uint32_t>(static_cast<uint64_t>(wsum) >> 32);
        const uint32_t olo = __shfl_xor_sync(0xFFFFFFFFu, lo, off);
        const uint32_t ohi = __shfl_xor_sync(0xFFFFFFFFu, hi, off);
        wsum += static_cast<int64_t>((static_cast<uint64_t>(ohi) << 32) | olo);
    }
    if (lane == 0) {
        s_hist[wid * 2 + 0] = static_cast<uint32_t>(static_cast<uint64_t>(wsum) & 0xFFFFFFFFu);
        s_hist[wid * 2 + 1] = static_cast<uint32_t>(static_cast<uint64_t>(wsum) >> 32);
    }
    __syncthreads();
    if (tid == 0) {
        int64_t tot = 0;
        for (int w = 0; w < 8; ++w) {
            tot += static_cast<int64_t>(
                (static_cast<uint64_t>(s_hist[w * 2 + 1]) << 32) | s_hist[w * 2 + 0]);
        }
        s_live_cnt = tot;
    }
    __syncthreads();

    int64_t out_n = 0;
    const int64_t live_cnt = s_live_cnt;

    if (live_cnt <= p.topk) {
        /* Emit all live remote slots in ascending token order. */
        for (int64_t base = 0; base < rem_end; base += 256) {
            const int64_t t  = base + tid;
            int32_t       sl = -1;
            int           ok = 0;
            if (t < rem_end) {
                sl = slot_of(t);
                const float v = srow ? srow[t] : 0.0f;
                ok = (sdsa_key_f32(v, sl) != 0u) ? 1 : 0;
            }
            int blk_tot = 0;
            const int off = sdsa_block_flag_scan256(ok, s_warp, &blk_tot);
            if (ok) dst[out_n + off] = sl;
            out_n += blk_tot;
        }
    } else {
        /* 4-pass MSB 8-bit radix selection for exact topk-th largest key. */
        if (tid == 0) {
            s_prefix = 0u;
            s_rem_k  = p.topk;
        }
        __syncthreads();

        uint32_t fixed_mask = 0u;
        for (int pass = 0; pass < 4; ++pass) {
            const int shift = 24 - pass * 8;
            s_hist[tid] = 0u;
            __syncthreads();
            const uint32_t pref = s_prefix;
            for (int64_t t = tid; t < rem_end; t += 256) {
                const int32_t  sl = slot_of(t);
                const float    v  = srow ? srow[t] : 0.0f;
                const uint32_t k  = sdsa_key_f32(v, sl);
                if (k != 0u && ((k & fixed_mask) == pref)) {
                    atomicAdd(&s_hist[(k >> shift) & 0xFFu], 1u);
                }
            }
            __syncthreads();
            if (tid == 0) {
                int64_t rem = s_rem_k;
                for (int b = 255; b >= 0; --b) {
                    const int64_t cnt = static_cast<int64_t>(s_hist[b]);
                    if (rem <= cnt) {
                        s_prefix = pref | (static_cast<uint32_t>(b) << shift);
                        s_rem_k  = rem;
                        break;
                    }
                    rem -= cnt;
                }
            }
            __syncthreads();
            fixed_mask |= (0xFFu << shift);
        }

        const uint32_t thr = s_prefix;

        /* Pass A: emit strictly > thr in ascending token order. */
        for (int64_t base = 0; base < rem_end; base += 256) {
            const int64_t t  = base + tid;
            int32_t       sl = -1;
            int           ok = 0;
            if (t < rem_end) {
                sl = slot_of(t);
                const float v = srow ? srow[t] : 0.0f;
                const uint32_t k = sdsa_key_f32(v, sl);
                ok = (k > thr) ? 1 : 0;
            }
            int blk_tot = 0;
            const int off = sdsa_block_flag_scan256(ok, s_warp, &blk_tot);
            if (ok) dst[out_n + off] = sl;
            out_n += blk_tot;
        }

        /* Pass B: emit == thr in ascending token order until out_n == topk. */
        for (int64_t base = 0; base < rem_end && out_n < p.topk; base += 256) {
            const int64_t t  = base + tid;
            int32_t       sl = -1;
            int           ok = 0;
            if (t < rem_end) {
                sl = slot_of(t);
                const float v = srow ? srow[t] : 0.0f;
                const uint32_t k = sdsa_key_f32(v, sl);
                ok = (k == thr && k != 0u) ? 1 : 0;
            }
            int blk_tot = 0;
            const int off = sdsa_block_flag_scan256(ok, s_warp, &blk_tot);
            if (ok && (out_n + off < p.topk)) dst[out_n + off] = sl;
            out_n += blk_tot;
            if (out_n > p.topk) out_n = p.topk;
        }
    }

    /* Append local sliding window [win_lo, win_hi) in ascending token order. */
    for (int64_t base = win_lo; base < win_hi; base += 256) {
        const int64_t t  = base + tid;
        int32_t       sl = -1;
        int           ok = 0;
        if (t < win_hi) {
            sl = slot_of(t);
            ok = (sl >= 0) ? 1 : 0;
        }
        int blk_tot = 0;
        const int off = sdsa_block_flag_scan256(ok, s_warp, &blk_tot);
        if (ok && (out_n + off < cap)) dst[out_n + off] = sl;
        out_n += blk_tot;
        if (out_n > cap) out_n = cap;
    }

    for (int64_t i = out_n + tid; i < cap; i += 256) dst[i] = -1;
    if (tid == 0) p.len[m * p.len_s0] = static_cast<int32_t>(out_n);
}

/* ================================================================== 6. mqa_attn_sparse */

struct BwMqaSparseParams {
    const void*    q;
    const void*    kv;
    const int32_t* slots;
    const int32_t* len;
    void*          out;

    int64_t M, heads, D, bs, max_slots, max_sel;
    int64_t q_rs, q_hs, o_rs, o_hs;
    int64_t kv_ps, kv_ts;
    int64_t sl_rs, sl_cs, len_s0;

    float    scale;
    uint32_t q_dt, kv_dt, fp8;
};
static_assert(sizeof(BwMqaSparseParams) % 8 == 0, "BwMqaSparseParams must have zero implicit padding");
static_assert(std::is_trivially_copyable<BwMqaSparseParams>::value,
              "BwMqaSparseParams must be trivially copyable");

__device__ __forceinline__ float mqa_kv_at(const BwMqaSparseParams& p, int64_t kb, int64_t c) {
    if (!p.fp8) return bw::ld_dt(p.kv_dt, p.kv, kb + c);
    const uint8_t* rp = static_cast<const uint8_t*>(p.kv) + kb;
    const float sc = sdsa_ld_f32_bytes(rp + 2 * p.D + 4 * (c / kFp8Group));
    return bw::fp8e4m3_to_f32(rp[c]) * sc;
}

/* Fast register-resident warp kernel for D <= 256 (8 scalar regs/lane -> 0 SMEM, 0 spills). */
__global__ __launch_bounds__(128, 4) void bw_mqa_attn_sparse_warp_kernel(BwMqaSparseParams p) {
    const int64_t rh   = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int     lane = threadIdx.x & 31;
    if (rh >= p.M * p.heads) return;

    const int64_t r  = rh / p.heads;
    const int64_t h  = rh % p.heads;
    const int64_t qb = r * p.q_rs + h * p.q_hs;
    const int64_t ob = r * p.o_rs + h * p.o_hs;

    int64_t live = static_cast<int64_t>(p.len[r * p.len_s0]);
    if (live < 0) live = 0;
    if (live > p.max_sel) live = p.max_sel;

    /* Load Q into 8 scalar registers per lane (up to D = 256). */
    const float q0 = (lane +   0 < p.D) ? bw::ld_dt(p.q_dt, p.q, qb + lane +   0) : 0.0f;
    const float q1 = (lane +  32 < p.D) ? bw::ld_dt(p.q_dt, p.q, qb + lane +  32) : 0.0f;
    const float q2 = (lane +  64 < p.D) ? bw::ld_dt(p.q_dt, p.q, qb + lane +  64) : 0.0f;
    const float q3 = (lane +  96 < p.D) ? bw::ld_dt(p.q_dt, p.q, qb + lane +  96) : 0.0f;
    const float q4 = (lane + 128 < p.D) ? bw::ld_dt(p.q_dt, p.q, qb + lane + 128) : 0.0f;
    const float q5 = (lane + 160 < p.D) ? bw::ld_dt(p.q_dt, p.q, qb + lane + 160) : 0.0f;
    const float q6 = (lane + 192 < p.D) ? bw::ld_dt(p.q_dt, p.q, qb + lane + 192) : 0.0f;
    const float q7 = (lane + 224 < p.D) ? bw::ld_dt(p.q_dt, p.q, qb + lane + 224) : 0.0f;

    /* Pass 1: exact global maximum logit across valid selected slots. */
    float mx = -INFINITY;
    int   any_valid = 0;
    for (int64_t k = 0; k < live; ++k) {
        const int64_t sl = static_cast<int64_t>(p.slots[r * p.sl_rs + k * p.sl_cs]);
        if (sl < 0 || sl >= p.max_slots) continue;
        any_valid = 1;
        const int64_t kb = (sl / p.bs) * p.kv_ps + (sl % p.bs) * p.kv_ts;
        float dot = 0.0f;
        if (lane +   0 < p.D) dot += q0 * mqa_kv_at(p, kb, lane +   0);
        if (lane +  32 < p.D) dot += q1 * mqa_kv_at(p, kb, lane +  32);
        if (lane +  64 < p.D) dot += q2 * mqa_kv_at(p, kb, lane +  64);
        if (lane +  96 < p.D) dot += q3 * mqa_kv_at(p, kb, lane +  96);
        if (lane + 128 < p.D) dot += q4 * mqa_kv_at(p, kb, lane + 128);
        if (lane + 160 < p.D) dot += q5 * mqa_kv_at(p, kb, lane + 160);
        if (lane + 192 < p.D) dot += q6 * mqa_kv_at(p, kb, lane + 192);
        if (lane + 224 < p.D) dot += q7 * mqa_kv_at(p, kb, lane + 224);
        const float l = bw::warp_sum_f32(dot) * p.scale;
        if (l > mx) mx = l;
    }

    if (!any_valid) {
        if (lane +   0 < p.D) bw::st_dt(p.q_dt, p.out, ob + lane +   0, 0.0f);
        if (lane +  32 < p.D) bw::st_dt(p.q_dt, p.out, ob + lane +  32, 0.0f);
        if (lane +  64 < p.D) bw::st_dt(p.q_dt, p.out, ob + lane +  64, 0.0f);
        if (lane +  96 < p.D) bw::st_dt(p.q_dt, p.out, ob + lane +  96, 0.0f);
        if (lane + 128 < p.D) bw::st_dt(p.q_dt, p.out, ob + lane + 128, 0.0f);
        if (lane + 160 < p.D) bw::st_dt(p.q_dt, p.out, ob + lane + 160, 0.0f);
        if (lane + 192 < p.D) bw::st_dt(p.q_dt, p.out, ob + lane + 192, 0.0f);
        if (lane + 224 < p.D) bw::st_dt(p.q_dt, p.out, ob + lane + 224, 0.0f);
        return;
    }

    /* Pass 2: softmax weights (rounded to q_dt before PV) and V accumulation. */
    float den = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (int64_t k = 0; k < live; ++k) {
        const int64_t sl = static_cast<int64_t>(p.slots[r * p.sl_rs + k * p.sl_cs]);
        if (sl < 0 || sl >= p.max_slots) continue;
        const int64_t kb = (sl / p.bs) * p.kv_ps + (sl % p.bs) * p.kv_ts;
        float dot = 0.0f;
        if (lane +   0 < p.D) dot += q0 * mqa_kv_at(p, kb, lane +   0);
        if (lane +  32 < p.D) dot += q1 * mqa_kv_at(p, kb, lane +  32);
        if (lane +  64 < p.D) dot += q2 * mqa_kv_at(p, kb, lane +  64);
        if (lane +  96 < p.D) dot += q3 * mqa_kv_at(p, kb, lane +  96);
        if (lane + 128 < p.D) dot += q4 * mqa_kv_at(p, kb, lane + 128);
        if (lane + 160 < p.D) dot += q5 * mqa_kv_at(p, kb, lane + 160);
        if (lane + 192 < p.D) dot += q6 * mqa_kv_at(p, kb, lane + 192);
        if (lane + 224 < p.D) dot += q7 * mqa_kv_at(p, kb, lane + 224);
        const float l  = bw::warp_sum_f32(dot) * p.scale;
        const float pr = expf(l - mx);
        den += pr;
        const float pb = bw::round_dt(p.q_dt, pr);
        if (lane +   0 < p.D) a0 += pb * mqa_kv_at(p, kb, p.D + lane +   0);
        if (lane +  32 < p.D) a1 += pb * mqa_kv_at(p, kb, p.D + lane +  32);
        if (lane +  64 < p.D) a2 += pb * mqa_kv_at(p, kb, p.D + lane +  64);
        if (lane +  96 < p.D) a3 += pb * mqa_kv_at(p, kb, p.D + lane +  96);
        if (lane + 128 < p.D) a4 += pb * mqa_kv_at(p, kb, p.D + lane + 128);
        if (lane + 160 < p.D) a5 += pb * mqa_kv_at(p, kb, p.D + lane + 160);
        if (lane + 192 < p.D) a6 += pb * mqa_kv_at(p, kb, p.D + lane + 192);
        if (lane + 224 < p.D) a7 += pb * mqa_kv_at(p, kb, p.D + lane + 224);
    }

    const float inv = 1.0f / den;
    if (lane +   0 < p.D) bw::st_dt(p.q_dt, p.out, ob + lane +   0, a0 * inv);
    if (lane +  32 < p.D) bw::st_dt(p.q_dt, p.out, ob + lane +  32, a1 * inv);
    if (lane +  64 < p.D) bw::st_dt(p.q_dt, p.out, ob + lane +  64, a2 * inv);
    if (lane +  96 < p.D) bw::st_dt(p.q_dt, p.out, ob + lane +  96, a3 * inv);
    if (lane + 128 < p.D) bw::st_dt(p.q_dt, p.out, ob + lane + 128, a4 * inv);
    if (lane + 160 < p.D) bw::st_dt(p.q_dt, p.out, ob + lane + 160, a5 * inv);
    if (lane + 192 < p.D) bw::st_dt(p.q_dt, p.out, ob + lane + 192, a6 * inv);
    if (lane + 224 < p.D) bw::st_dt(p.q_dt, p.out, ob + lane + 224, a7 * inv);
}

/* General fallback for D > 256 (1 CTA of 128 threads per (r, h), tiled in 128-wide chunks). */
__global__ __launch_bounds__(128) void bw_mqa_attn_sparse_gen_kernel(BwMqaSparseParams p) {
    const int64_t rh  = static_cast<int64_t>(blockIdx.x);
    const int     tid = threadIdx.x;
    if (rh >= p.M * p.heads) return;

    const int64_t r  = rh / p.heads;
    const int64_t h  = rh % p.heads;
    const int64_t qb = r * p.q_rs + h * p.q_hs;
    const int64_t ob = r * p.o_rs + h * p.o_hs;

    int64_t live = static_cast<int64_t>(p.len[r * p.len_s0]);
    if (live < 0) live = 0;
    if (live > p.max_sel) live = p.max_sel;

    float mx = -INFINITY;
    int   any_valid = 0;
    for (int64_t k = 0; k < live; ++k) {
        const int64_t sl = static_cast<int64_t>(p.slots[r * p.sl_rs + k * p.sl_cs]);
        if (sl < 0 || sl >= p.max_slots) continue;
        any_valid = 1;
        const int64_t kb = (sl / p.bs) * p.kv_ps + (sl % p.bs) * p.kv_ts;
        float dot = 0.0f;
        for (int64_t c = tid; c < p.D; c += 128)
            dot += bw::ld_dt(p.q_dt, p.q, qb + c) * mqa_kv_at(p, kb, c);
        const float l = bw::block_sum_f32<128>(dot) * p.scale;
        if (l > mx) mx = l;
    }

    if (!any_valid) {
        for (int64_t c = tid; c < p.D; c += 128) bw::st_dt(p.q_dt, p.out, ob + c, 0.0f);
        return;
    }

    for (int64_t c0 = 0; c0 < p.D; c0 += 128) {
        const int64_t c = c0 + tid;
        float den = 0.0f, acc = 0.0f;
        for (int64_t k = 0; k < live; ++k) {
            const int64_t sl = static_cast<int64_t>(p.slots[r * p.sl_rs + k * p.sl_cs]);
            if (sl < 0 || sl >= p.max_slots) continue;
            const int64_t kb = (sl / p.bs) * p.kv_ps + (sl % p.bs) * p.kv_ts;
            float dot = 0.0f;
            for (int64_t d = tid; d < p.D; d += 128)
                dot += bw::ld_dt(p.q_dt, p.q, qb + d) * mqa_kv_at(p, kb, d);
            const float l  = bw::block_sum_f32<128>(dot) * p.scale;
            const float pr = expf(l - mx);
            den += pr;
            if (c < p.D) acc += bw::round_dt(p.q_dt, pr) * mqa_kv_at(p, kb, p.D + c);
        }
        if (c < p.D) bw::st_dt(p.q_dt, p.out, ob + c, acc / den);
    }
}

/* Chained FWHT-128 + int8 quantizer for mqa_attn_sparse's optional (o_q, o_scale). */
template <int kHalves>
__global__ __launch_bounds__(128, 6) void bw_mqa_quant_o_had_i8g_kernel(
    const void* __restrict__ out, uint32_t out_dt, int64_t o_rs, int64_t o_hs,
    int8_t* __restrict__ oq, int64_t oq_rs,
    float* __restrict__ os, int64_t os_rs,
    int64_t M, int64_t heads, int64_t D) {
    constexpr int64_t kGroup = 128 * kHalves;
    const int64_t ngrp_h = D / kGroup;
    const int64_t tot_g  = M * heads * ngrp_h;
    const int64_t gid    = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int     lane   = threadIdx.x & 31;
    if (gid >= tot_g) return;

    const int64_t rh = gid / ngrp_h;
    const int64_t gi = gid % ngrp_h;
    const int64_t r  = rh / heads;
    const int64_t h  = rh % heads;
    const int64_t ob = r * o_rs + h * o_hs + gi * kGroup;
    const int64_t oqb = r * oq_rs + h * D + gi * kGroup;
    const int64_t osb = r * os_rs + h * ngrp_h + gi;

    float v0[4];
    const int64_t c0 = lane * 4;
#pragma unroll
    for (int j = 0; j < 4; ++j) v0[j] = bw::ld_dt(out_dt, out, ob + c0 + j);
    sdsa_fwht128_warp(v0, lane);
    float lm = fmaxf(fmaxf(fabsf(v0[0]), fabsf(v0[1])), fmaxf(fabsf(v0[2]), fabsf(v0[3])));

    float v1[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    if constexpr (kHalves == 2) {
        const int64_t c1 = 128 + lane * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) v1[j] = bw::ld_dt(out_dt, out, ob + c1 + j);
        sdsa_fwht128_warp(v1, lane);
        lm = fmaxf(lm, fmaxf(fmaxf(fabsf(v1[0]), fabsf(v1[1])), fmaxf(fabsf(v1[2]), fabsf(v1[3]))));
    }

    const float amax = bw::warp_max_f32(lm);
    float sc  = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 1.0f;
    float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    if (!isfinite(sc) || !isfinite(inv)) { sc = 1.0f; inv = 0.0f; }

    if (lane == 0) os[osb] = sc;
#pragma unroll
    for (int j = 0; j < 4; ++j) oq[oqb + c0 + j] = sdsa_quant_i8(v0[j], inv);
    if constexpr (kHalves == 2) {
        const int64_t c1 = 128 + lane * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) oq[oqb + c1 + j] = sdsa_quant_i8(v1[j], inv);
    }
}

}  /* namespace */

/* ================================================================== C launch shims */

extern "C" int bw_rad_dsa_quant(const RadArgs* a, RadStream s) {
    const RadTensor* x  = rad_arg_in(a, 0);
    const RadTensor* q  = rad_arg_in(a, 1);
    const RadTensor* sc = rad_arg_in(a, 2);
    if (!x || !q || !sc) return RAD_E_INVAL;
    const int64_t n = rad_args_geti_or(a, "n", 0);
    const float floor_amax = static_cast<float>(rad_args_getf_or(a, "floor", 0.0));
    if (n < 1 || n > 4096 || !std::isfinite(floor_amax) || floor_amax < 0.0f) return RAD_E_SHAPE;
    if (x->dtype != RAD_BF16 || q->dtype != RAD_F8E4M3 || sc->dtype != RAD_F32) return RAD_E_DTYPE;

    const SdsaRowsOf xr = sdsa_rows_of_n(*x, n);
    const SdsaRowsOf qr = sdsa_rows_of_n(*q, n);
    const SdsaRowsOf sr = sdsa_rows_of_n(*sc, 1);
    if (xr.rows < 1 || qr.rows < xr.rows || sr.rows < xr.rows) return RAD_E_SHAPE;
    const int64_t M_cap = rad_args_geti_or(a, "M", xr.rows);
    const int64_t M     = std::min<int64_t>(xr.rows, M_cap);
    if (M < 1) return RAD_E_SHAPE;

    bw::drain_stale_error("bw_dsa_quant");
    if (n <= 256) {
        const int64_t grid64 = (M + 3) / 4;
        if (!bw::grid_fits_1d(grid64)) return RAD_E_SHAPE;
        bw_dsa_quant_warp_kernel<<<static_cast<unsigned>(grid64), 128, 0, bw::to_cuda_stream(s)>>>(
            static_cast<const uint16_t*>(x->data), xr,
            static_cast<uint8_t*>(q->data), qr,
            static_cast<float*>(sc->data), sr, M, n, floor_amax);
    } else {
        if (!bw::grid_fits_1d(M)) return RAD_E_SHAPE;
        bw_dsa_quant_cta_kernel<<<static_cast<unsigned>(M), 256, 0, bw::to_cuda_stream(s)>>>(
            static_cast<const uint16_t*>(x->data), xr,
            static_cast<uint8_t*>(q->data), qr,
            static_cast<float*>(sc->data), sr, M, n, floor_amax);
    }
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_kv_store_fp8ds(const RadArgs* a, RadStream s) {
    const RadTensor* k  = rad_arg_in(a, 0);
    const RadTensor* v  = rad_arg_in(a, 1);
    const RadTensor* sm = rad_arg_in(a, 2);
    const RadTensor* kv = rad_arg_in(a, 3);
    if (!k || !v || !sm || !kv) return RAD_E_INVAL;
    const int64_t D  = rad_args_geti_or(a, "head_dim", 0);
    const int64_t bs = rad_args_geti_or(a, "block_size", 0);
    if (D < kFp8Group || (D % kFp8Group) != 0 || bs < 1) return RAD_E_SHAPE;
    if (!bw::is_float_dt(k->dtype) || v->dtype != k->dtype) return RAD_E_DTYPE;
    if (kv->dtype != RAD_U8 || (sm->dtype != RAD_I32 && sm->dtype != RAD_I64)) return RAD_E_DTYPE;

    const int64_t groups = 2 * D / kFp8Group;
    const int64_t row    = 2 * D + 4 * groups;
    if (kv->rank != 4 || kv->shape[0] < 1 || kv->shape[1] != 1 || kv->shape[2] != bs ||
        kv->shape[3] < row || kv->stride[3] != 1 || kv->stride[2] < row ||
        kv->stride[0] < bs * kv->stride[2])
        return RAD_E_SHAPE;
    const int64_t M_t = rad_tensor_numel(sm);
    const int64_t M   = std::min<int64_t>(M_t, rad_args_geti_or(a, "M", M_t));
    if (M < 1) return RAD_E_SHAPE;
    const SdsaRowsOf kr = sdsa_rows_of_n(*k, D);
    const SdsaRowsOf vr = sdsa_rows_of_n(*v, D);
    if (kr.rows < M || vr.rows < M) return RAD_E_SHAPE;

    const int64_t max_slots = kv->shape[0] * bs;
    const int64_t grid64    = (M * groups + 3) / 4;
    if (!bw::grid_fits_1d(grid64)) return RAD_E_SHAPE;

    bw::drain_stale_error("bw_kv_store_fp8ds");
    bw_kv_store_fp8ds_kernel<<<static_cast<unsigned>(grid64), 128, 0, bw::to_cuda_stream(s)>>>(
        k->data, kr, k->dtype, v->data, vr, v->dtype,
        sm->data, bw::make_view(sm), static_cast<uint8_t*>(kv->data),
        kv->stride[0], kv->stride[2], M, D, bs, groups, max_slots);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_dsa_index_store(const RadArgs* a, RadStream s) {
    const RadTensor* k     = rad_arg_in(a, 0);
    const RadTensor* ks    = rad_arg_in(a, 1);
    const RadTensor* sm    = rad_arg_in(a, 2);
    const RadTensor* cache = rad_arg_in(a, 3);
    const RadTensor* nw    = rad_arg_in(a, 4);
    const RadTensor* nb    = rad_arg_in(a, 5);
    const RadTensor* gin   = rad_arg_in(a, 6);
    const RadTensor* gout  = rad_arg_in(a, 7);
    if (!k || !sm || !cache) return RAD_E_INVAL;
    if (sm->dtype != RAD_I32 || cache->dtype != RAD_U8) return RAD_E_DTYPE;

    const bool fused = (k->dtype == RAD_BF16);
    if (!fused && k->dtype != RAD_F8E4M3) return RAD_E_DTYPE;
    if (!fused) {
        if (!ks || nw || nb || gin || gout) return RAD_E_INVAL;
        if (ks->dtype != RAD_F32) return RAD_E_DTYPE;
    } else {
        if (ks || !nw || ((gin != nullptr) != (gout != nullptr))) return RAD_E_INVAL;
        if (nw->dtype != RAD_F32 || (nb && nb->dtype != RAD_F32)) return RAD_E_DTYPE;
        if (gin && (gin->dtype != RAD_BF16 || gout->dtype != RAD_F32)) return RAD_E_DTYPE;
    }

    const int64_t M_t = (sm->rank >= 1) ? sm->shape[0] : 0;
    const int64_t M_b = rad_args_geti_or(a, "M", M_t);
    const int64_t M   = std::min<int64_t>(M_t, M_b);
    const int64_t n   = rad_args_geti_or(a, "n", 0);
    const int64_t bs  = rad_args_geti_or(a, "block_size", 0);
    if (M_t < 1 || M_b < 1 || M < 1 || n < 4 || (n % 4) != 0 || bs < 1) return RAD_E_SHAPE;
    if (sm->rank != 1 || sm->shape[0] < M || sm->stride[0] < 1) return RAD_E_SHAPE;
    if (cache->rank != 4 || cache->shape[0] < 1 || cache->shape[1] != 1 || cache->shape[2] != bs ||
        cache->shape[3] < n + 4 || (cache->shape[3] % 4) != 0 || cache->stride[3] != 1 ||
        cache->stride[2] < cache->shape[3] || (cache->stride[2] % 4) != 0 ||
        cache->stride[0] < bs * cache->stride[2] || (cache->stride[0] % 4) != 0 ||
        (reinterpret_cast<uintptr_t>(cache->data) & 3u) != 0u)
        return RAD_E_SHAPE;

    const int64_t max_slots = cache->shape[0] * bs;
    if (!bw::grid_fits_1d(M)) return RAD_E_SHAPE;

    bw::drain_stale_error("bw_dsa_index_store");
    if (!fused) {
        if (k->rank != 2 || k->shape[0] < M || k->shape[1] != n || k->stride[1] != 1 ||
            k->stride[0] < n)
            return RAD_E_SHAPE;
        if (ks->rank == 1) {
            if (ks->shape[0] < M || ks->stride[0] < 1) return RAD_E_SHAPE;
        } else if (ks->rank == 2) {
            if (ks->shape[0] < M || ks->shape[1] != 1 || ks->stride[0] < 1) return RAD_E_SHAPE;
        } else {
            return RAD_E_SHAPE;
        }
        bw_dsa_index_store_unfused_kernel<<<static_cast<unsigned>(M), 128, 0, bw::to_cuda_stream(s)>>>(
            static_cast<const uint8_t*>(k->data), k->stride[0],
            static_cast<const float*>(ks->data), ks->stride[0],
            static_cast<const int32_t*>(sm->data), sm->stride[0],
            static_cast<uint8_t*>(cache->data), cache->stride[0], cache->stride[2],
            M, n, bs, max_slots);
    } else {
        const float eps = static_cast<float>(rad_args_getf_or(a, "eps", 1e-6));
        if (!std::isfinite(eps) || eps < 0.0f) return RAD_E_SHAPE;
        if (k->rank != 2 || k->shape[0] < M || k->shape[1] < n || k->stride[1] != 1 ||
            k->stride[0] < k->shape[1])
            return RAD_E_SHAPE;
        if (nw->rank != 1 || nw->shape[0] < n || nw->stride[0] != 1) return RAD_E_SHAPE;
        if (nb && (nb->rank != 1 || nb->shape[0] < n || nb->stride[0] != 1)) return RAD_E_SHAPE;
        int64_t gate_cols = 0;
        if (gin) {
            if (gin->rank != 2 || gout->rank != 2 || gin->shape[0] < M || gout->shape[0] < M ||
                gin->shape[1] < 1 || gout->shape[1] != gin->shape[1] || gin->stride[1] != 1 ||
                gin->stride[0] < gin->shape[1] || gout->stride[1] != 1 ||
                gout->stride[0] < gout->shape[1])
                return RAD_E_SHAPE;
            gate_cols = gin->shape[1];
        }
        bw_dsa_index_store_fused_kernel<<<static_cast<unsigned>(M), 128, 0, bw::to_cuda_stream(s)>>>(
            static_cast<const uint16_t*>(k->data), k->stride[0],
            static_cast<const int32_t*>(sm->data), sm->stride[0],
            static_cast<uint8_t*>(cache->data), cache->stride[0], cache->stride[2],
            static_cast<const float*>(nw->data), nb ? static_cast<const float*>(nb->data) : nullptr,
            gin ? static_cast<const uint16_t*>(gin->data) : nullptr, gin ? gin->stride[0] : 0,
            gout ? static_cast<float*>(gout->data) : nullptr, gout ? gout->stride[0] : 0, gate_cols,
            M, n, bs, max_slots, eps);
    }
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_dsa_token_score(const RadArgs* a, RadStream s) {
    if (!a || !a->t || a->n_t < 8) return RAD_E_INVAL;
    for (int i = 0; i < 8; ++i) {
        if (!rad_arg_in(a, i)) return RAD_E_INVAL;
    }
    RadTensor q = a->t[0], qs = a->t[1];
    const RadTensor &gate = a->t[2], &cache = a->t[3], &bt = a->t[4], &pos = a->t[5],
                    &cu = a->t[6], &out = a->t[7];
    const RadTensor* cu_part = rad_arg_in(a, 8);

    const int64_t n      = rad_args_geti_or(a, "n", 0);
    const int64_t h      = rad_args_geti_or(a, "heads", 0);
    const int64_t win    = rad_args_geti_or(a, "window", -1);
    const int64_t bs     = rad_args_geti_or(a, "block_size", 0);
    const int64_t seqs_p = rad_args_geti_or(a, "seqs", 0);
    const int64_t part   = rad_args_geti_or(a, "row_part", -1);
    const int64_t M_t    = (out.rank == 2) ? out.shape[0]
                                           : ((out.rank == 1 && gate.rank >= 1) ? gate.shape[0] : 0);
    const int64_t M_b    = rad_args_geti_or(a, "M", M_t);
    const int64_t M_p    = std::min<int64_t>(M_t, M_b);

    if (h > 0 && q.rank == 2 && qs.rank == 2 && qs.shape[1] == 1 && gate.rank == 2 &&
        q.shape[0] == gate.shape[0] * h && qs.shape[0] == q.shape[0]) {
        q.rank      = 3;
        q.shape[0]  = gate.shape[0];
        q.shape[2]  = q.shape[1];
        q.shape[1]  = h;
        q.stride[2] = q.stride[1];
        q.stride[1] = q.stride[0];
        q.stride[0] *= h;
        qs.shape[0]  = gate.shape[0];
        qs.shape[1]  = h;
        qs.stride[1] = qs.stride[0];
        qs.stride[0] *= h;
    }

    if (M_t < 1 || M_b < 1 || M_p < 1 || n < 4 || (n % 4) != 0 || h < 1 || h > 64 || win < 0 ||
        bs < 1 || seqs_p < 1)
        return RAD_E_SHAPE;
    if (q.dtype != RAD_F8E4M3 || qs.dtype != RAD_F32 || gate.dtype != RAD_F32 ||
        cache.dtype != RAD_U8 || bt.dtype != RAD_I32 || pos.dtype != RAD_I32 ||
        cu.dtype != RAD_I32 || out.dtype != RAD_F32)
        return RAD_E_DTYPE;
    if (cu_part && part < 0) return RAD_E_INVAL;
    if (cu_part && cu_part->dtype != RAD_I32) return RAD_E_DTYPE;

    const int64_t rows = M_p;
    if (part > 0 && part > INT64_MAX / rows) return RAD_E_SHAPE;
    const int64_t row0 = (part > 0) ? (part * rows) : 0;
    if (row0 > INT64_MAX - rows) return RAD_E_SHAPE;
    const int64_t row_end = row0 + rows;
    if (bt.rank != 2 || bt.shape[0] < 1 || bt.shape[1] < 1 || bt.stride[1] < 1 ||
        bt.stride[0] < bt.shape[1] * bt.stride[1])
        return RAD_E_SHAPE;

    int64_t out_cols = 0, out_stride = 0;
    if (out.rank == 2) {
        if (out.shape[0] < rows || out.shape[1] < 1 || out.stride[1] != 1 ||
            out.stride[0] < out.shape[1] || out.shape[1] > bt.shape[1] * bs)
            return RAD_E_SHAPE;
        out_cols   = out.shape[1];
        out_stride = out.stride[0];
    } else if (out.rank == 1) {
        const int64_t live_cols = bt.shape[1] * bs;
        if (live_cols < 1 || out.stride[0] != 1 || out.shape[0] < rows * live_cols)
            return RAD_E_SHAPE;
        out_cols   = live_cols;
        out_stride = live_cols;
    } else {
        return RAD_E_SHAPE;
    }

    if (q.rank != 3 || q.shape[0] < row_end || q.shape[1] != h || q.shape[2] != n ||
        q.stride[2] != 1 || q.stride[1] < n || q.stride[0] < h * q.stride[1])
        return RAD_E_SHAPE;
    if (qs.rank != 2 || qs.shape[0] < row_end || qs.shape[1] != h || qs.stride[1] < 1 ||
        qs.stride[0] < h * qs.stride[1])
        return RAD_E_SHAPE;
    if (gate.rank != 2 || gate.shape[0] < row_end || gate.shape[1] != h ||
        gate.stride[1] < 1 || gate.stride[0] < h * gate.stride[1])
        return RAD_E_SHAPE;
    if (pos.rank != 1 || pos.shape[0] < row_end || pos.stride[0] < 1) return RAD_E_SHAPE;
    if (cache.rank != 4 || cache.shape[0] < 1 || cache.shape[1] != 1 || cache.shape[2] != bs ||
        cache.shape[3] < n + 4 || (cache.shape[3] % 4) != 0 || cache.stride[3] != 1 ||
        cache.stride[2] < cache.shape[3] || (cache.stride[2] % 4) != 0 ||
        cache.stride[0] < bs * cache.stride[2] || (cache.stride[0] % 4) != 0 ||
        (reinterpret_cast<uintptr_t>(cache.data) & 3u) != 0u)
        return RAD_E_SHAPE;
    if (cu.rank != 1 || cu.shape[0] != bt.shape[0] + 1 || cu.stride[0] < 1) return RAD_E_SHAPE;
    if (cu_part && (cu_part->rank != 1 || cu_part->shape[0] != cu.shape[0] || cu_part->stride[0] < 1))
        return RAD_E_SHAPE;

    /* Validate ALL kernel grids before launching any kernel (no partial cu_part mutation). */
    const int64_t cu_ng = cu_part ? ((cu.shape[0] + 127) / 128) : 0;
    if (cu_part && !bw::grid_fits_1d(cu_ng)) return RAD_E_SHAPE;
    if (rows > INT64_MAX / out_cols) return RAD_E_SHAPE;
    const int64_t tot_warps = rows * out_cols;
    const int64_t gx = (tot_warps + 3) / 4;
    if (!bw::grid_fits_1d(gx)) return RAD_E_SHAPE;

    bw::drain_stale_error("bw_dsa_token_score");
    if (cu_part) {
        bw_dsa_cu_part_kernel<<<static_cast<unsigned>(cu_ng), 128, 0, bw::to_cuda_stream(s)>>>(
            static_cast<const int32_t*>(cu.data), cu.stride[0],
            static_cast<int32_t*>(cu_part->data), cu_part->stride[0], cu.shape[0], row0);
        const cudaError_t e0 = cudaGetLastError();
        if (e0 != cudaSuccess) return bw::check_cuda(e0);
    }

    BwDsaScoreParams p{};
    p.q      = static_cast<const uint8_t*>(q.data);
    p.qs     = static_cast<const float*>(qs.data);
    p.gate   = static_cast<const float*>(gate.data);
    p.cache  = static_cast<const uint8_t*>(cache.data);
    p.bt     = static_cast<const int32_t*>(bt.data);
    p.pos    = static_cast<const int32_t*>(pos.data);
    p.cu     = static_cast<const int32_t*>(cu.data);
    p.out    = static_cast<float*>(out.data);
    p.rows   = rows;
    p.cols   = out_cols;
    p.row0   = row0;
    p.n      = n;
    p.h      = h;
    p.win    = win;
    p.bs     = bs;
    p.seqs   = bt.shape[0];
    p.pages  = cache.shape[0];
    p.q_s0   = q.stride[0];   p.q_s1   = q.stride[1];
    p.qs_s0  = qs.stride[0];  p.qs_s1  = qs.stride[1];
    p.g_s0   = gate.stride[0]; p.g_s1  = gate.stride[1];
    p.cp     = cache.stride[0]; p.ct   = cache.stride[2];
    p.bt_s0  = bt.stride[0];  p.bt_s1  = bt.stride[1];
    p.pos_s0 = pos.stride[0];
    p.cu_s0  = cu.stride[0];
    p.out_s0 = out_stride;
    p.norm   = 1.0f / std::sqrt(static_cast<float>(h * n));

    bw_dsa_token_score_kernel<<<static_cast<unsigned>(gx), 128, 0, bw::to_cuda_stream(s)>>>(p);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_dsa_token_select(const RadArgs* a, RadStream s) {
    if (!a || !a->t || a->n_t < 6) return RAD_E_INVAL;
    const RadTensor* scores = rad_arg_in(a, 0);
    const RadTensor* bt     = rad_arg_in(a, 1);
    const RadTensor* pos    = rad_arg_in(a, 2);
    const RadTensor* cu     = rad_arg_in(a, 3);
    const RadTensor* slots  = rad_arg_in(a, 4);
    const RadTensor* len    = rad_arg_in(a, 5);
    if (!bt || !pos || !cu || !slots || !len) return RAD_E_INVAL;
    if ((scores && scores->dtype != RAD_F32) || bt->dtype != RAD_I32 || pos->dtype != RAD_I32 ||
        cu->dtype != RAD_I32 || slots->dtype != RAD_I32 || len->dtype != RAD_I32)
        return RAD_E_DTYPE;

    const int64_t M_t    = (pos->rank >= 1) ? pos->shape[0] : 0;
    const int64_t M_b    = rad_args_geti_or(a, "M", M_t);
    const int64_t M      = std::min<int64_t>(M_t, M_b);
    const int64_t topk   = rad_args_geti_or(a, "topk", 0);
    const int64_t win    = rad_args_geti_or(a, "window", -1);
    const int64_t bs     = rad_args_geti_or(a, "block_size", 0);
    const int64_t seqs_p = rad_args_geti_or(a, "seqs", 0);
    if (M_t < 1 || M_b < 1 || M < 1 || topk < 1 || win < 0 || bs < 1 || seqs_p < 1 ||
        topk > INT64_MAX - win)
        return RAD_E_SHAPE;

    if (bt->rank != 2 || bt->shape[0] < 1 || bt->shape[1] < 1 || bt->stride[1] < 1 ||
        bt->stride[0] < bt->shape[1] * bt->stride[1])
        return RAD_E_SHAPE;
    if (cu->rank != 1 || cu->shape[0] != bt->shape[0] + 1 || cu->stride[0] < 1) return RAD_E_SHAPE;
    if (pos->rank != 1 || pos->shape[0] < M || pos->stride[0] < 1) return RAD_E_SHAPE;
    if (slots->rank != 2 || slots->shape[0] < M || slots->shape[1] < topk + win ||
        slots->stride[1] != 1 || slots->stride[0] < topk + win)
        return RAD_E_SHAPE;
    if (len->rank != 1 || len->shape[0] < M || len->stride[0] < 1) return RAD_E_SHAPE;

    const int64_t max_tok = bt->shape[1] * bs;
    int64_t sc_cols = max_tok, sc_ld = 0;
    if (scores) {
        if (scores->rank == 2) {
            if (scores->shape[0] < M || scores->shape[1] < 1 || scores->stride[1] != 1 ||
                scores->stride[0] < scores->shape[1])
                return RAD_E_SHAPE;
            sc_cols = scores->shape[1];
            sc_ld   = scores->stride[0];
        } else if (scores->rank == 1) {
            if (max_tok < 1 || scores->stride[0] != 1 || scores->shape[0] < M * max_tok)
                return RAD_E_SHAPE;
            sc_cols = max_tok;
            sc_ld   = max_tok;
        } else {
            return RAD_E_SHAPE;
        }
    }

    if (!bw::grid_fits_1d(M)) return RAD_E_SHAPE;
    BwDsaSelectParams p{};
    p.scores  = scores ? static_cast<const float*>(scores->data) : nullptr;
    p.bt      = static_cast<const int32_t*>(bt->data);
    p.pos     = static_cast<const int32_t*>(pos->data);
    p.cu      = static_cast<const int32_t*>(cu->data);
    p.slots   = static_cast<int32_t*>(slots->data);
    p.len     = static_cast<int32_t*>(len->data);
    p.M       = M;
    p.topk    = topk;
    p.win     = win;
    p.bs      = bs;
    p.seqs    = bt->shape[0];
    p.max_tok = max_tok;
    p.sc_cols = sc_cols;
    p.sc_ld   = sc_ld;
    p.bt_s0   = bt->stride[0];
    p.bt_s1   = bt->stride[1];
    p.pos_s0  = pos->stride[0];
    p.cu_s0   = cu->stride[0];
    p.sl_s0   = slots->stride[0];
    p.len_s0  = len->stride[0];

    bw::drain_stale_error("bw_dsa_token_select");
    bw_dsa_token_select_kernel<<<static_cast<unsigned>(M), 256, 0, bw::to_cuda_stream(s)>>>(p);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_mqa_attn_sparse(const RadArgs* a, RadStream s) {
    if (!a || !a->t || a->n_t < 5) return RAD_E_INVAL;
    const RadTensor* q     = rad_arg_in(a, 0);
    const RadTensor* kv    = rad_arg_in(a, 1);
    const RadTensor* slots = rad_arg_in(a, 2);
    const RadTensor* len   = rad_arg_in(a, 3);
    const RadTensor* out   = rad_arg_in(a, 4);
    const RadTensor* oq    = rad_arg_in(a, 5);
    const RadTensor* os    = rad_arg_in(a, 6);
    if (!q || !kv || !slots || !len || !out) return RAD_E_INVAL;
    if ((oq != nullptr) != (os != nullptr)) return RAD_E_INVAL;

    const int64_t M_t   = (q->rank >= 2) ? q->shape[0] : 0;
    const int64_t M     = std::min<int64_t>(M_t, rad_args_geti_or(a, "M", M_t));
    const int64_t heads = rad_args_geti_or(a, "heads", 0);
    const int64_t D     = rad_args_geti_or(a, "head_dim", 0);
    const int64_t bs    = rad_args_geti_or(a, "block_size", 0);
    const float   scale = static_cast<float>(rad_args_getf_or(a, "scale", 0.0));
    const char*   kvd   = rad_args_gets_or(a, "kv_dtype", "");

    if (!bw::is_float_dt(q->dtype) || out->dtype != q->dtype) return RAD_E_DTYPE;
    if (slots->dtype != RAD_I32 || len->dtype != RAD_I32) return RAD_E_DTYPE;
    bool fp8 = false;
    if (kvd && *kvd) {
        if (std::strcmp(kvd, "fp8_ds") == 0) {
            if (kv->dtype != RAD_U8) return RAD_E_DTYPE;
            fp8 = true;
        } else if (std::strcmp(kvd, "bf16") == 0) {
            if (kv->dtype != RAD_BF16) return RAD_E_DTYPE;
        } else if (std::strcmp(kvd, "f32") == 0 || std::strcmp(kvd, "fp32") == 0) {
            if (kv->dtype != RAD_F32) return RAD_E_DTYPE;
        } else if (std::strcmp(kvd, "f16") == 0 || std::strcmp(kvd, "fp16") == 0) {
            if (kv->dtype != RAD_F16) return RAD_E_DTYPE;
        } else {
            return RAD_E_DTYPE;
        }
    } else if (kv->dtype != q->dtype) {
        return RAD_E_DTYPE;
    }

    if (M < 1 || heads < 1 || D < 1 || bs < 1 || (fp8 && (D % kFp8Group) != 0)) return RAD_E_SHAPE;
    if (!std::isfinite(scale) || scale <= 0.0f) return RAD_E_INVAL;

    int64_t q_rs = 0, q_hs = 0, o_rs = 0, o_hs = 0, oq_rs = 0, os_rs = 0, qgroup = 0;
    if (!sdsa_parse_head_mat(q, M, heads, D, &q_rs, &q_hs)) return RAD_E_SHAPE;
    if (!sdsa_parse_head_mat(out, M, heads, D, &o_rs, &o_hs)) return RAD_E_SHAPE;

    if (oq) {
        if (oq->dtype != RAD_I8 || os->dtype != RAD_F32) return RAD_E_DTYPE;
        if ((D % 128) != 0) return RAD_E_SHAPE;
        const int64_t qcols = heads * D;
        if (oq->rank == 2) {
            if (oq->shape[0] < M || oq->shape[1] != qcols || oq->stride[1] != 1 ||
                oq->stride[0] < qcols)
                return RAD_E_SHAPE;
            oq_rs = oq->stride[0];
        } else if (oq->rank == 3) {
            if (oq->shape[0] < M || oq->shape[1] != heads || oq->shape[2] != D ||
                oq->stride[2] != 1 || oq->stride[1] != D || oq->stride[0] < qcols)
                return RAD_E_SHAPE;
            oq_rs = oq->stride[0];
        } else {
            return RAD_E_SHAPE;
        }
        const int64_t sc128 = heads * (D / 128);
        const int64_t sc256 = ((D % 256) == 0) ? (heads * (D / 256)) : -1;
        if (os->rank == 2) {
            if (os->shape[0] < M || os->stride[1] != 1 || os->stride[0] < os->shape[1])
                return RAD_E_SHAPE;
            if (os->shape[1] == sc128) qgroup = 128;
            else if (sc256 > 0 && os->shape[1] == sc256) qgroup = 256;
            else return RAD_E_SHAPE;
            os_rs = os->stride[0];
        } else if (os->rank == 3) {
            if (os->shape[0] < M || os->shape[1] != heads || os->stride[2] != 1)
                return RAD_E_SHAPE;
            if (os->shape[2] == D / 128) qgroup = 128;
            else if (sc256 > 0 && os->shape[2] == D / 256) qgroup = 256;
            else return RAD_E_SHAPE;
            const int64_t ngrp = D / qgroup;
            if (os->stride[1] != ngrp || os->stride[0] < heads * ngrp) return RAD_E_SHAPE;
            os_rs = os->stride[0];
        } else {
            return RAD_E_SHAPE;
        }
    }

    const int64_t groups = 2 * D / kFp8Group;
    const int64_t row    = fp8 ? (2 * D + 4 * groups) : (2 * D);
    if (kv->rank != 4 || kv->shape[0] < 1 || kv->shape[1] != 1 || kv->shape[2] != bs ||
        kv->shape[3] < row || kv->stride[3] != 1 || kv->stride[2] < row ||
        kv->stride[0] < bs * kv->stride[2])
        return RAD_E_SHAPE;
    if (slots->rank != 2 || slots->shape[0] < M || slots->shape[1] < 1 || slots->stride[1] < 1 ||
        slots->stride[0] < slots->shape[1] * slots->stride[1])
        return RAD_E_SHAPE;
    if (len->rank != 1 || len->shape[0] < M || len->stride[0] < 1) return RAD_E_SHAPE;

    BwMqaSparseParams p{};
    p.q         = q->data;
    p.kv        = kv->data;
    p.slots     = static_cast<const int32_t*>(slots->data);
    p.len       = static_cast<const int32_t*>(len->data);
    p.out       = out->data;
    p.M         = M;
    p.heads     = heads;
    p.D         = D;
    p.bs        = bs;
    p.max_slots = kv->shape[0] * bs;
    p.max_sel   = slots->shape[1];
    p.q_rs      = q_rs;
    p.q_hs      = q_hs;
    p.o_rs      = o_rs;
    p.o_hs      = o_hs;
    p.kv_ps     = kv->stride[0];
    p.kv_ts     = kv->stride[2];
    p.sl_rs     = slots->stride[0];
    p.sl_cs     = slots->stride[1];
    p.len_s0    = len->stride[0];
    p.scale     = scale;
    p.q_dt      = q->dtype;
    p.kv_dt     = kv->dtype;
    p.fp8       = fp8 ? 1u : 0u;

    /* Validate aliasing and ALL kernel grids before launching any kernel (no partial writes). */
    if (D > 256 && q->data == out->data) return RAD_E_INVAL;
    if (M > INT64_MAX / heads) return RAD_E_SHAPE;
    const int64_t mh     = M * heads;
    const int64_t grid64 = (D <= 256) ? ((mh + 3) / 4) : mh;
    if (!bw::grid_fits_1d(grid64)) return RAD_E_SHAPE;
    int64_t qgrid = 0;
    if (oq) {
        const int64_t ngrp_h = D / qgroup;
        if (mh > INT64_MAX / ngrp_h) return RAD_E_SHAPE;
        qgrid = (mh * ngrp_h + 3) / 4;
        if (!bw::grid_fits_1d(qgrid)) return RAD_E_SHAPE;
    }

    bw::drain_stale_error("bw_mqa_attn_sparse");
    if (D <= 256) {
        bw_mqa_attn_sparse_warp_kernel<<<static_cast<unsigned>(grid64), 128, 0, bw::to_cuda_stream(s)>>>(p);
    } else {
        bw_mqa_attn_sparse_gen_kernel<<<static_cast<unsigned>(grid64), 128, 0, bw::to_cuda_stream(s)>>>(p);
    }
    const cudaError_t e1 = cudaGetLastError();
    if (e1 != cudaSuccess) return bw::check_cuda(e1);

    if (oq) {
        if (qgroup == 128) {
            bw_mqa_quant_o_had_i8g_kernel<1><<<static_cast<unsigned>(qgrid), 128, 0, bw::to_cuda_stream(s)>>>(
                out->data, out->dtype, o_rs, o_hs,
                static_cast<int8_t*>(oq->data), oq_rs,
                static_cast<float*>(os->data), os_rs, M, heads, D);
        } else {
            bw_mqa_quant_o_had_i8g_kernel<2><<<static_cast<unsigned>(qgrid), 128, 0, bw::to_cuda_stream(s)>>>(
                out->data, out->dtype, o_rs, o_hs,
                static_cast<int8_t*>(oq->data), oq_rs,
                static_cast<float*>(os->data), os_rs, M, heads, D);
        }
        return bw::check_cuda(cudaGetLastError());
    }
    return RAD_OK;
}
