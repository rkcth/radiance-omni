/* bw_iqr.cu -- Blackwell sm_120 quantized GEMMs, IQR V1-V4 TrellisMad, i8a8/IQ8R, DFlash2
 * w2a8/w8a8, INT8 LM head (lm_row), and W4 fragment dequantization.
 *
 * Architecture & optimizations (NVIDIA Blackwell GB202/GB203, sm_120):
 *   1. IQR-V4 TrellisMad (`bw_gemm_iqr`):
 *        - Decode (M <= 4): 4-warp x 32-lane cooperative hash-dot (`dp4a.u32.s32`) + Split-K,
 *          vectorized uint4/uint2 loads, precomputed `mids` crossing words, per-lane f32 acc.
 *        - Verify (5 <= M <= 16, DFlash2 T=16): 4-warp decode-once into sW[4][16][144] + Split-K
 *          + `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` Tensor Core IMMA.
 *        - Batched / Prefill (17 <= M <= 64: BM=64 4-warp; M > 64: BM=128 8-warp cooperative
 *          half-unit decode): 64x64 / 128x64 decode-once SMEM-tiled `m16n8k32` IMMA + two-pass
 *          deterministic Split-K (`SK = 2..16`) using pre-allocated `RadArgs::scratch` (0 dynamic
 *          allocations, 100% CUDA Graph safe), `kk`-outer `nt`-inner MMA loop (8x fewer sA reads).
 *        - Specialized instantiations for kRowF32, kBf16, kE4m3Tensor, and LRB=5 (single-FMA
 *          rounding matching libquant/libr4d), plus generic fallback covering all built IQR forms.
 *   2. `bw_gemm_i8a8` (group=128 & IQ8R group=256), `bw_gemm_w2a8` (pure-ALU 2-bit unpack, zero
 *      constant-cache serialization), `bw_gemm_w8a8`:
 *        - Small-M (M <= 4 for w2a8, M <= 16 for i8a8/w8a8): 8-lane-per-row int4 + 4x __dp4a.
 *        - MMA (`M >= 5` for w2a8 with BM=16/64/128; `M > 16` for i8a8/w8a8): SMEM-tiled
 *          `mma.sync.aligned.m16n8k32` Tensor Core IMMA with single weight read up to M=128.
 *   3. `bw_logits_gemm_i8` (`lm_row`):
 *        - `M >= 5` with BF16 X: exact BF16 `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`
 *          with BM=16/64/128 x BN=64 x BK=64 (int8 -128..127 is 100% exact in BF16; 1x weight read
 *          up to M=128; arbitrary non-multiple NV safe with zero warp-sync deadlock).
 *        - `M <= 4` or non-BF16 X: safe 8-lane sub-warp mask `0xFFu << (threadIdx.x & 24)` + SMEM X.
 */
#include "bw_common.cuh"
#include "bw_iqr.h"
#include "bw_iqr_common.cuh"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace {

using namespace bw_iqr;

/* ================================================================== safe warp/PTX helpers */

__device__ __forceinline__ float bw_warp_sum_f32(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

/* Safe 8-lane sub-warp reduction: exact 8-bit active mask prevents warp-sync deadlock when
 * trailing lanes in the same warp exit early (e.g., NV % 4 != 0 on Ripple-65B NV=100278). */
__device__ __forceinline__ float bw_sub8_sum_f32(float v) {
    const uint32_t mask = 0xFFu << (threadIdx.x & 24);
    v += __shfl_xor_sync(mask, v, 4);
    v += __shfl_xor_sync(mask, v, 2);
    v += __shfl_xor_sync(mask, v, 1);
    return v;
}

using bw_iqr_dev::MadLaneBits;

/* Unsigned-byte x signed-byte 4-way dot product (`dp4a.u32.s32`). */
__device__ __forceinline__ int32_t bw_dp4a_u32_s32(uint32_t u, int32_t s, int32_t acc) {
    return bw_iqr_dev::dp4a_u32_s32(u, s, acc);
}

/* Tensor Core INT8 IMMA (`sm_80..sm_120`): D[16,8] += A[16,32] * B[32,8] (B col-major = W[8,32] row-major). */
__device__ __forceinline__ void bw_mma_s8_m16n8k32(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    bw_iqr_dev::mma_s8_m16n8k32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
}

/* Tensor Core BF16 HMMA (`sm_80..sm_120`): D[16,8] (f32) += A[16,16] (bf16) * B[16,8] (bf16 col-major = W[8,16]). */
__device__ __forceinline__ void bw_mma_bf16_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ uint32_t bw_pack4_i8(int32_t v0, int32_t v1, int32_t v2, int32_t v3) {
    const uint32_t p01 = __byte_perm(static_cast<uint32_t>(v0), static_cast<uint32_t>(v1), 0x0040u);
    const uint32_t p23 = __byte_perm(static_cast<uint32_t>(v2), static_cast<uint32_t>(v3), 0x0040u);
    return __byte_perm(p01, p23, 0x5410u);
}

/* Single-FMA TrellisMad rb rounding (matches libquant/lq_grid.cpp:1037-1042 & r4d_iqr_dec.h:337-338). */
__device__ __forceinline__ int32_t bw_mad_rb_round(int32_t val, float rq) {
    return static_cast<int32_t>(fmaf(static_cast<float>(val), rq, 12582912.0f) - 12582912.0f);
}

/* Pure-ALU register unpack of 1 byte of 4 x 2-bit unsigned codes -> 4 packed s8 bytes.
 * Eliminates 32-way constant-cache warp serialization on random 2-bit weight payloads. */
__device__ __forceinline__ uint32_t bw_unpack_u2_byte(uint32_t b) {
    const uint32_t t = (b & 0x0Fu) | ((b & 0xF0u) << 12);
    return (t & 0x00030003u) | ((t & 0x000C000Cu) << 6);
}

/* Convert 2 signed bytes from `w4` into packed bf16x2 (low=byte at byte_shift0, high=byte at byte_shift1).
 * Uses unsigned shifts + int8_t cast (zero signed-shift UB). Every int8_t in [-128, 127] is exact in BF16. */
__device__ __forceinline__ uint32_t bw_s8x2_to_bf16x2(uint32_t w4, int byte_shift0, int byte_shift1) {
    const float f0 = static_cast<float>(static_cast<int8_t>((w4 >> byte_shift0) & 0xFFu));
    const float f1 = static_cast<float>(static_cast<int8_t>((w4 >> byte_shift1) & 0xFFu));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t out;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(f0), "f"(f1));
    return out;
#else
    return static_cast<uint32_t>(bw::f32_to_bf16(f0)) |
           (static_cast<uint32_t>(bw::f32_to_bf16(f1)) << 16);
#endif
}

/* Split-K planning constants & cached per-device SM count (metadata-only, CUDA-Graph safe). */
constexpr int64_t kIqrMaxScratchBytes = 32LL * 1024 * 1024;  /* 32 MiB cap for FP32 partials */
constexpr int     kIqrMaxSplitK       = 16;

static int bw_get_sm_count() {
    static std::atomic<int> s_sm[16] = {};
    int dev = 0;
    const cudaError_t e0 = cudaGetDevice(&dev);
    if (e0 != cudaSuccess) {
        (void)cudaGetLastError();
        return 188;
    }
    if (dev >= 0 && dev < 16) {
        const int v = s_sm[dev].load(std::memory_order_relaxed);
        if (v > 0) return v;
        int sms = 0;
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sms > 0) {
            s_sm[dev].store(sms, std::memory_order_relaxed);
            return sms;
        }
        (void)cudaGetLastError();
    }
    return 188;  /* RTX PRO 6000 default on GPU-free hosts */
}

static inline int choose_iqr_splitk(int64_t M, int64_t N, int64_t nkb,
                                    int64_t base_blocks, int min_kb_per_split,
                                    int num_sms, int64_t avail_scratch) {
    if (avail_scratch <= 0 || M <= 0 || N <= 0 || base_blocks <= 0 ||
        nkb < static_cast<int64_t>(2 * min_kb_per_split))
        return 1;
    const int64_t target_blocks = static_cast<int64_t>(num_sms) * 4;
    if (base_blocks >= target_blocks) return 1;

    if (N > avail_scratch / static_cast<int64_t>(sizeof(float))) return 1;
    const int64_t row_bytes = N * static_cast<int64_t>(sizeof(float));
    if (M > avail_scratch / row_bytes) return 1;
    const int64_t elem_bytes = M * row_bytes;
    const int64_t max_sk_mem = avail_scratch / elem_bytes;
    if (max_sk_mem < 2) return 1;

    const int64_t max_sk_k = nkb / min_kb_per_split;
    const int64_t want_sk  = (target_blocks + base_blocks - 1) / base_blocks;

    int64_t sk = want_sk;
    if (sk > kIqrMaxSplitK) sk = kIqrMaxSplitK;
    if (sk > max_sk_k)      sk = max_sk_k;
    if (sk > max_sk_mem)    sk = max_sk_mem;
    return (sk >= 2) ? static_cast<int>(sk) : 1;
}

/* ================================================================== 1. dequant_w4 */

__device__ __constant__ int kW4Koff[8] = { 0, 8, 1, 9, 2, 10, 3, 11 };

__global__ void bw_dequant_w4_kernel(const uint32_t* Wq, const uint32_t* Ws,
                                     void* Y, bw::TensorView yv,
                                     int64_t N, int64_t K, int64_t group, int twos) {
    const int64_t total_words = (N * K) / 8;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_words) return;

    const int64_t nkb = K / 64;
    const int64_t ng  = K / group;

    const int s  = static_cast<int>(idx & 3);
    const int r  = static_cast<int>((idx >> 2) & 15);
    const int lh = static_cast<int>((idx >> 6) & 1);
    const int kb = static_cast<int>((idx >> 7) % nkb);
    const int t  = static_cast<int>((idx >> 7) / nkb);

    const int64_t row_n = static_cast<int64_t>(t) * 16 + r;
    const uint32_t w = Wq[idx];
    const int64_t kbase = static_cast<int64_t>(kb) * 64 + static_cast<int64_t>(s) * 16 + 4 * lh;
    const uint32_t sz = Ws[(static_cast<int64_t>(t) * ng + kbase / group) * 16 + r];
    const float sc   = bw::f16_to_f32(static_cast<uint16_t>(sz & 0xFFFFu));
    const float nz   = bw::f16_to_f32(static_cast<uint16_t>(sz >> 16));
    const float zero = -nz - 1024.0f;

    const int64_t yb = bw::rowoff(yv, row_n, K);
    const int64_t ys = bw::laststride(yv);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int nib = static_cast<int>((w >> (4 * i)) & 0xFu);
        const float q = twos ? static_cast<float>((nib ^ 8) - 8) : static_cast<float>(nib);
        const int64_t k = kbase + kW4Koff[i];
        bw::st_dt(yv.dtype, Y, yb + k * ys, (q - (twos ? 0.0f : zero)) * sc);
    }
}

/* ================================================================== 2. IQR-V4 helpers */

__device__ __forceinline__ int32_t bw_load_a4(const int8_t* A, const bw::TensorView& av,
                                              int64_t row, int64_t K, int64_t k_col,
                                              bool a_contig) {
    if (a_contig) {
        return *reinterpret_cast<const int32_t*>(A + row * av.stride[0] + k_col);
    }
    const int64_t ab = bw::rowoff(av, row, K);
    const int64_t as = bw::laststride(av);
    return static_cast<int32_t>(bw_pack4_i8(
        A[ab + (k_col + 0) * as], A[ab + (k_col + 1) * as],
        A[ab + (k_col + 2) * as], A[ab + (k_col + 3) * as]));
}

__device__ __forceinline__ uint16_t iqr_own_scale_bf16(const uint8_t* S, uint32_t sc_kind,
                                                       int64_t N, int64_t nkb,
                                                       int64_t row, int64_t kb, float tscale) {
    const int64_t idx = tile_major(row, kb, nkb);
    if (sc_kind == kBf16) {
        return reinterpret_cast<const uint16_t*>(S)[idx];
    }
    const float s2v = (sc_kind == kE4m3Row)
        ? reinterpret_cast<const float*>(S + align256(N * nkb))[row]
        : tscale;
    return bw::f32_to_bf16(s2v * bw::fp8e4m3_to_f32(S[idx]));
}

__device__ __forceinline__ float iqr_block_scale(const uint8_t* S, uint32_t sc_kind, uint32_t lrb,
                                                 int64_t N, int64_t nkb,
                                                 int64_t row, int64_t kb, float tscale) {
    if (sc_kind == kRowF32) return 1.0f;
    if (lrb != 0) {
        Form f {};
        f.scale = sc_kind;
        f.lrb   = lrb;
        const uint16_t* bp = reinterpret_cast<const uint16_t*>(S + blk_off(f, N, nkb * 128));
        return bw::bf16_to_f32(bp[(row >> lrb) * nkb + kb]);
    }
    return bw::bf16_to_f32(iqr_own_scale_bf16(S, sc_kind, N, nkb, row, kb, tscale));
}

__device__ __forceinline__ float iqr_rb_ratio(const uint8_t* S, uint32_t sc_kind, uint32_t lrb,
                                              int64_t N, int64_t nkb,
                                              int64_t row, int64_t kb, float tscale) {
    if (lrb == 0) return 1.0f;
    const float so = bw::bf16_to_f32(iqr_own_scale_bf16(S, sc_kind, N, nkb, row, kb, tscale));
    Form f {};
    f.scale = sc_kind;
    f.lrb   = lrb;
    const uint16_t* bp = reinterpret_cast<const uint16_t*>(S + blk_off(f, N, nkb * 128));
    const float sb = bw::bf16_to_f32(bp[(row >> lrb) * nkb + kb]);
    return (sb > 0.0f) ? __fdiv_rn(so, sb) : 0.0f;
}

__device__ __forceinline__ float iqr_col_factor(const uint8_t* S, int64_t N, int64_t kb) {
    const float* cf = reinterpret_cast<const float*>(S + align256(N * static_cast<int64_t>(sizeof(float))));
    return cf[kb];
}

__device__ __forceinline__ float iqr_row_scale(const uint8_t* S, int64_t row) {
    return reinterpret_cast<const float*>(S)[row];
}

/* ================================================================== 2a. Split-K Deterministic Reduce
 *
 * Sums `SK` FP32 partial buffers in strict ascending `sk = 0..SK-1` order (100% bit-deterministic,
 * zero float atomics), applies `kRowF32` row scale ONCE, and narrows to `yv.dtype` ONCE.
 * Fast path vectorizes 4 contiguous elements (`float4` -> `uint2` BF16) since `N % 16 == 0`.
 */
template <bool kRowScale, bool kFastBf16Contig>
__global__ void bw_iqr_splitk_reduce_kernel(
    const float* __restrict__ partial,
    const uint8_t* __restrict__ S,
    void* __restrict__ Y, bw::TensorView yv,
    int64_t M, int64_t N, int SK) {
    if constexpr (kFastBf16Contig) {
        const int64_t total4 = (M * N) >> 2;
        const int64_t idx4   = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (idx4 >= total4) return;

        float4 sum { 0.0f, 0.0f, 0.0f, 0.0f };
        for (int sk = 0; sk < SK; ++sk) {
            const float4 v = reinterpret_cast<const float4*>(
                partial + static_cast<int64_t>(sk) * (total4 << 2))[idx4];
            sum.x += v.x;
            sum.y += v.y;
            sum.z += v.z;
            sum.w += v.w;
        }
        if constexpr (kRowScale) {
            const int64_t n4 = idx4 % (N >> 2);
            const float4 rsc = reinterpret_cast<const float4*>(S)[n4];
            sum.x *= rsc.x;
            sum.y *= rsc.y;
            sum.z *= rsc.z;
            sum.w *= rsc.w;
        }
        const uint32_t b01 = static_cast<uint32_t>(bw::f32_to_bf16(sum.x)) |
                             (static_cast<uint32_t>(bw::f32_to_bf16(sum.y)) << 16);
        const uint32_t b23 = static_cast<uint32_t>(bw::f32_to_bf16(sum.z)) |
                             (static_cast<uint32_t>(bw::f32_to_bf16(sum.w)) << 16);
        reinterpret_cast<uint2*>(Y)[idx4] = make_uint2(b01, b23);
    } else {
        const int64_t total = M * N;
        const int64_t idx   = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (idx >= total) return;

        float sum = 0.0f;
        for (int sk = 0; sk < SK; ++sk) {
            sum += partial[static_cast<int64_t>(sk) * total + idx];
        }
        const int64_t m = idx / N;
        const int64_t n = idx - m * N;
        if constexpr (kRowScale) {
            sum *= iqr_row_scale(S, n);
        }
        bw::st_dt(yv.dtype, Y, bw::rowoff(yv, m, N) + n * bw::laststride(yv), sum);
    }
}

/* ================================================================== 2b. IQR-V4 Decode (M <= 4)
 *
 * Per-lane accumulation inside the K loop -> ONE warp reduction after K exits (64x fewer shuffles!).
 * Uses inline PTX `dp4a.u32.s32` hash-dot for LRB==0 + optional Split-K along `blockIdx.z`.
 */
template <int B, int L, uint32_t SC, int LRB, int BM>
__global__ __launch_bounds__(128, (BM >= 4 ? 2 : 4)) void bw_gemm_iqr_mad_decode_kernel(
    const int8_t* __restrict__ A, bw::TensorView av,
    const void* __restrict__ As, bw::TensorView asv,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ S,
    void* __restrict__ Y, bw::TensorView yv,
    float* __restrict__ partial,
    int64_t M, int64_t N, int64_t K,
    int64_t nkb, int64_t ub, int64_t run_tiles,
    int64_t tail_byte_off, bool a_contig, int SK) {
    constexpr int kWarps = 4;
    const int64_t rt = static_cast<int64_t>(blockIdx.x);
    const int64_t m0 = static_cast<int64_t>(blockIdx.y) * BM;
    const int     sk = static_cast<int>(blockIdx.z);
    if (rt * 16 >= N || m0 >= M || sk >= SK) return;

    const int64_t kb_beg = (nkb * sk) / SK;
    const int64_t kb_end = (nkb * (sk + 1)) / SK;

    const uint32_t* mp   = reinterpret_cast<const uint32_t*>(W + tail_byte_off);
    const uint32_t  madA = mp[0] & 0xFFFFFFu;
    const uint32_t  madB = mp[1];
    const float   tscale = (SC == kE4m3Tensor)
                               ? *reinterpret_cast<const float*>(S + align256(N * nkb))
                               : 1.0f;

    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    const int64_t rp = ((rt % run_tiles) == 0) ? (rt + run_tiles - 1) : (rt - 1);
    const int64_t m_live = ((M - m0) < BM) ? (M - m0) : BM;

    /* Hoist As row offsets & laststride outside K loop. */
    int64_t as_row[BM];
    const int64_t as_ls = bw::laststride(asv);
#pragma unroll
    for (int m = 0; m < BM; ++m)
        as_row[m] = (m < m_live) ? bw::rowoff(asv, m0 + m, nkb) : 0;

    float acc[16][BM];
#pragma unroll
    for (int q = 0; q < 16; ++q)
#pragma unroll
        for (int m = 0; m < BM; ++m)
            acc[q][m] = 0.0f;

    MadLaneBits<B, L, LRB> mb;

    for (int64_t kb = kb_beg + wid; kb < kb_end; kb += kWarps) {
        mb.load(W, ub, nkb, rt, rp, kb, lane);

        const int64_t k_col = kb * 128 + lane * 4;
        int32_t  a4[BM];
        uint32_t a_rep[BM][4];
        int32_t  bias[BM];
        float    as_m[BM];
        const float cf = (SC == kRowF32) ? iqr_col_factor(S, N, kb) : 1.0f;

#pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < m_live) {
                a4[m]   = bw_load_a4(A, av, m0 + m, K, k_col, a_contig);
                as_m[m] = bw::ld_dt(asv.dtype, As, as_row[m] + kb * as_ls) * cf;
                if constexpr (LRB == 0) {
                    bias[m]     = -bw_dp4a_u32_s32(0x7E7E7E7Eu, a4[m], 0);
                    a_rep[m][0] = __byte_perm(static_cast<uint32_t>(a4[m]), 0u, 0x00000000u);
                    a_rep[m][1] = __byte_perm(static_cast<uint32_t>(a4[m]), 0u, 0x11111111u);
                    a_rep[m][2] = __byte_perm(static_cast<uint32_t>(a4[m]), 0u, 0x22222222u);
                    a_rep[m][3] = __byte_perm(static_cast<uint32_t>(a4[m]), 0u, 0x33333333u);
                }
            } else {
                a4[m] = 0; as_m[m] = 0.0f; bias[m] = 0;
            }
        }

        float row_rq_lane = 1.0f;
        if constexpr (LRB != 0) {
            if (lane < 16) row_rq_lane = iqr_rb_ratio(S, SC, LRB, N, nkb, rt * 16 + lane, kb, tscale);
        }

#pragma unroll
        for (int q = 0; q < 16; ++q) {
            const int r = 15 - q;
            const float wsc = (SC == kRowF32)
                                  ? 1.0f
                                  : iqr_block_scale(S, SC, LRB, N, nkb, rt * 16 + r, kb, tscale);
            const float rq = (LRB != 0) ? __shfl_sync(0xFFFFFFFFu, row_rq_lane, r) : 1.0f;
            if constexpr (LRB == 0) {
                uint32_t h[4];
#pragma unroll
                for (int e = 0; e < 4; ++e)
                    h[e] = (mb.state_at(e, q) * madA + madB) & 0x3F3F3F3Fu;
#pragma unroll
                for (int m = 0; m < BM; ++m) {
                    if (m < m_live) {
                        int32_t d = bias[m];
                        d = bw_dp4a_u32_s32(h[0], static_cast<int32_t>(a_rep[m][0]), d);
                        d = bw_dp4a_u32_s32(h[1], static_cast<int32_t>(a_rep[m][1]), d);
                        d = bw_dp4a_u32_s32(h[2], static_cast<int32_t>(a_rep[m][2]), d);
                        d = bw_dp4a_u32_s32(h[3], static_cast<int32_t>(a_rep[m][3]), d);
                        acc[r][m] = fmaf(static_cast<float>(d), as_m[m] * wsc, acc[r][m]);
                    }
                }
            } else {
                int32_t wv[4];
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const uint32_t h = (mb.state_at(e, q) * madA + madB) & 0x3F3F3F3Fu;
                    const int32_t v  = __dp4a(static_cast<int32_t>(h), 0x01010101, -126);
                    wv[e] = bw_mad_rb_round(v, rq);
                }
                const int32_t w4 = static_cast<int32_t>(bw_pack4_i8(wv[0], wv[1], wv[2], wv[3]));
#pragma unroll
                for (int m = 0; m < BM; ++m) {
                    if (m < m_live) {
                        const int32_t d = __dp4a(w4, a4[m], 0);
                        acc[r][m] = fmaf(static_cast<float>(d), as_m[m] * wsc, acc[r][m]);
                    }
                }
            }
        }
    }

    /* Reduce once across 32 lanes per (row, m), then across 4 warps in SMEM. */
    __shared__ float smem[kWarps][BM][17];
#pragma unroll
    for (int r = 0; r < 16; ++r) {
#pragma unroll
        for (int m = 0; m < BM; ++m) {
            const float v = (m < m_live) ? bw_warp_sum_f32(acc[r][m]) : 0.0f;
            if (lane == 0) smem[wid][m][r] = v;
        }
    }
    __syncthreads();

    if (wid == 0 && lane < 16) {
        const int64_t row_n = rt * 16 + lane;
        if (SK > 1) {
            const int64_t sk_base = static_cast<int64_t>(sk) * M * N;
#pragma unroll
            for (int m = 0; m < BM; ++m) {
                if (m < m_live) {
                    const float sum = smem[0][m][lane] + smem[1][m][lane] +
                                      smem[2][m][lane] + smem[3][m][lane];
                    partial[sk_base + (m0 + m) * N + row_n] = sum;
                }
            }
        } else {
            const float rsc = (SC == kRowF32) ? iqr_row_scale(S, row_n) : 1.0f;
            const int64_t ys = bw::laststride(yv);
#pragma unroll
            for (int m = 0; m < BM; ++m) {
                if (m < m_live) {
                    const float sum = smem[0][m][lane] + smem[1][m][lane] +
                                      smem[2][m][lane] + smem[3][m][lane];
                    bw::st_dt(yv.dtype, Y, bw::rowoff(yv, m0 + m, N) + row_n * ys, sum * rsc);
                }
            }
        }
    }
}

/* ================================================================== 2c. IQR-V4 Verify IMMA (5 <= M <= 16)
 *
 * Grid (N/16, 1, SK): saturates all 188 SMs for DFlash2 T=16 verify and small-batch decode!
 * 4 warps split across K; each warp decodes its 16x128 unit into sW[wid][16][144] and runs
 * `kk`-outer `nt`-inner Tensor Core `m16n8k32` IMMA (2x fewer sA SMEM loads, interleaved MMAs).
 */
template <int B, int L, uint32_t SC, int LRB>
__global__ __launch_bounds__(128, 4) void bw_gemm_iqr_mad_verify_mma_kernel(
    const int8_t* __restrict__ A, bw::TensorView av,
    const void* __restrict__ As, bw::TensorView asv,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ S,
    void* __restrict__ Y, bw::TensorView yv,
    float* __restrict__ partial,
    int64_t M, int64_t N, int64_t K,
    int64_t nkb, int64_t ub, int64_t run_tiles,
    int64_t tail_byte_off, bool a_contig, int SK) {
    constexpr int kWarps = 4;
    const int64_t rt = static_cast<int64_t>(blockIdx.x);
    const int     sk = static_cast<int>(blockIdx.z);
    if (rt * 16 >= N || sk >= SK) return;

    const int64_t kb_beg = (nkb * sk) / SK;
    const int64_t kb_end = (nkb * (sk + 1)) / SK;

    const uint32_t* mp   = reinterpret_cast<const uint32_t*>(W + tail_byte_off);
    const uint32_t  madA = mp[0] & 0xFFFFFFu;
    const uint32_t  madB = mp[1];
    const float   tscale = (SC == kE4m3Tensor)
                               ? *reinterpret_cast<const float*>(S + align256(N * nkb))
                               : 1.0f;

    const int lane    = threadIdx.x & 31;
    const int wid     = threadIdx.x >> 5;
    const int groupID = lane >> 2;
    const int tid4    = lane & 3;
    const int64_t rp  = ((rt % run_tiles) == 0) ? (rt + run_tiles - 1) : (rt - 1);

    union alignas(16) SmemVerify {
        struct {
            alignas(16) int8_t W[kWarps][16][144];
            alignas(16) int8_t A[kWarps][16][144];
        } tile;
        float red[kWarps][16][17];
    };
    __shared__ SmemVerify sm;

    const int64_t as_ls = bw::laststride(asv);
    const int64_t as_r0 = (groupID < M)     ? bw::rowoff(asv, groupID,     nkb) : 0;
    const int64_t as_r8 = (groupID + 8 < M) ? bw::rowoff(asv, groupID + 8, nkb) : 0;

    float acc[2][4] = { { 0.0f, 0.0f, 0.0f, 0.0f }, { 0.0f, 0.0f, 0.0f, 0.0f } };

    for (int64_t kb = kb_beg + wid; kb < kb_end; kb += kWarps) {
        {
            MadLaneBits<B, L, LRB> mb;
            mb.load(W, ub, nkb, rt, rp, kb, lane);
            float row_rq_lane = 1.0f;
            if constexpr (LRB != 0) {
                if (lane < 16) row_rq_lane = iqr_rb_ratio(S, SC, LRB, N, nkb, rt * 16 + lane, kb, tscale);
            }

            /* Decode 16x128 weight unit directly into sW[wid][r][4*lane..4*lane+3] (0 bank conflicts). */
#pragma unroll
            for (int q = 0; q < 16; ++q) {
                const int r = 15 - q;
                const float rq = (LRB != 0) ? __shfl_sync(0xFFFFFFFFu, row_rq_lane, r) : 1.0f;
                int32_t wv[4];
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const uint32_t h = (mb.state_at(e, q) * madA + madB) & 0x3F3F3F3Fu;
                    int32_t v = __dp4a(static_cast<int32_t>(h), 0x01010101, -126);
                    if constexpr (LRB != 0) v = bw_mad_rb_round(v, rq);
                    wv[e] = v;
                }
                *reinterpret_cast<uint32_t*>(&sm.tile.W[wid][r][lane * 4]) =
                    bw_pack4_i8(wv[0], wv[1], wv[2], wv[3]);
            }
        }

        /* Load M x 128 activations into sA[wid][0..15][0..127] (32 lanes x 4 bytes per row). */
        const int64_t k_col = kb * 128 + lane * 4;
#pragma unroll
        for (int m = 0; m < 16; ++m) {
            const uint32_t a4 = (m < M) ? static_cast<uint32_t>(bw_load_a4(A, av, m, K, k_col, a_contig)) : 0u;
            *reinterpret_cast<uint32_t*>(&sm.tile.A[wid][m][lane * 4]) = a4;
        }
        __syncwarp();

        const float cf  = (SC == kRowF32) ? iqr_col_factor(S, N, kb) : 1.0f;
        const float as0 = (groupID < M)     ? bw::ld_dt(asv.dtype, As, as_r0 + kb * as_ls) * cf : 0.0f;
        const float as8 = (groupID + 8 < M) ? bw::ld_dt(asv.dtype, As, as_r8 + kb * as_ls) * cf : 0.0f;

        int32_t c[2][4] = { { 0, 0, 0, 0 }, { 0, 0, 0, 0 } };
#pragma unroll
        for (int kk = 0; kk < 128; kk += 32) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.tile.A[wid][groupID][kk + tid4 * 4]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.tile.A[wid][groupID + 8][kk + tid4 * 4]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.tile.A[wid][groupID][kk + 16 + tid4 * 4]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.tile.A[wid][groupID + 8][kk + 16 + tid4 * 4]);
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.tile.W[wid][nt * 8 + groupID][kk + tid4 * 4]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.tile.W[wid][nt * 8 + groupID][kk + 16 + tid4 * 4]);
                bw_mma_s8_m16n8k32(c[nt][0], c[nt][1], c[nt][2], c[nt][3], a0, a1, a2, a3, b0, b1);
            }
        }
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int n0 = nt * 8 + tid4 * 2;
            const float ws0 = (SC == kRowF32) ? 1.0f : iqr_block_scale(S, SC, LRB, N, nkb, rt * 16 + n0 + 0, kb, tscale);
            const float ws1 = (SC == kRowF32) ? 1.0f : iqr_block_scale(S, SC, LRB, N, nkb, rt * 16 + n0 + 1, kb, tscale);
            acc[nt][0] = fmaf(static_cast<float>(c[nt][0]), as0 * ws0, acc[nt][0]);
            acc[nt][1] = fmaf(static_cast<float>(c[nt][1]), as0 * ws1, acc[nt][1]);
            acc[nt][2] = fmaf(static_cast<float>(c[nt][2]), as8 * ws0, acc[nt][2]);
            acc[nt][3] = fmaf(static_cast<float>(c[nt][3]), as8 * ws1, acc[nt][3]);
        }
        __syncwarp();
    }

    __syncthreads();
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const int n0 = nt * 8 + tid4 * 2;
        sm.red[wid][groupID][n0 + 0]     = acc[nt][0];
        sm.red[wid][groupID][n0 + 1]     = acc[nt][1];
        sm.red[wid][groupID + 8][n0 + 0] = acc[nt][2];
        sm.red[wid][groupID + 8][n0 + 1] = acc[nt][3];
    }
    __syncthreads();

    /* Reduce 4 warps across 16x16 = 256 elements (128 threads x 2 elements). */
    if (SK > 1) {
        const int64_t sk_base = static_cast<int64_t>(sk) * M * N;
        for (int idx = threadIdx.x; idx < 256; idx += 128) {
            const int m = idx >> 4;
            const int r = idx & 15;
            if (m < M) {
                const int64_t row_n = rt * 16 + r;
                const float sum = sm.red[0][m][r] + sm.red[1][m][r] +
                                  sm.red[2][m][r] + sm.red[3][m][r];
                partial[sk_base + m * N + row_n] = sum;
            }
        }
    } else {
        const int64_t ys = bw::laststride(yv);
        for (int idx = threadIdx.x; idx < 256; idx += 128) {
            const int m = idx >> 4;
            const int r = idx & 15;
            if (m < M) {
                const int64_t row_n = rt * 16 + r;
                const float rsc = (SC == kRowF32) ? iqr_row_scale(S, row_n) : 1.0f;
                const float sum = sm.red[0][m][r] + sm.red[1][m][r] +
                                  sm.red[2][m][r] + sm.red[3][m][r];
                bw::st_dt(yv.dtype, Y, bw::rowoff(yv, m, N) + row_n * ys, sum * rsc);
            }
        }
    }
}

/* ================================================================== 2d. IQR-V4 Batched / Prefill IMMA (M > 16)
 *
 * BM=64 (17 <= M <= 64, 4 warps = 128 threads) and BM=128 (M > 64, 8 warps = 256 threads).
 * Grid ((N + 63) / 64, (M + BM - 1) / BM, SK):
 *   - BM=128 reads weights ONCE for batched DFlash2 M=96/128 (eliminating 2x GDDR7 re-read!).
 *   - Cooperative half-unit decode on BM=128 cuts per-warp trellis MAD ALU in half (8 rows/warp).
 *   - `kk`-outer `nt`-inner IMMA loop cuts `sA` SMEM loads 8x and keeps 8 independent MMAs in flight.
 *   - Split-K (`blockIdx.z`) saturates all 188 SMs on low-N shapes (`ffn_down`, `o_proj`, `q/k/v_proj`).
 */
template <int Q0, int Q1, int B, int L, uint32_t SC, int LRB>
__device__ __forceinline__ void bw_iqr_decode_q_range(
    const MadLaneBits<B, L, LRB>& mb,
    int8_t (&sW)[64][144],
    int dec_unit, int lane, uint32_t madA, uint32_t madB, float row_rq_lane) {
#pragma unroll
    for (int q = Q0; q < Q1; ++q) {
        const int r = 15 - q;
        const float rq = (LRB != 0) ? __shfl_sync(0xFFFFFFFFu, row_rq_lane, r) : 1.0f;
        int32_t wv[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const uint32_t h = (mb.state_at(e, q) * madA + madB) & 0x3F3F3F3Fu;
            int32_t v = __dp4a(static_cast<int32_t>(h), 0x01010101, -126);
            if constexpr (LRB != 0) v = bw_mad_rb_round(v, rq);
            wv[e] = v;
        }
        *reinterpret_cast<uint32_t*>(&sW[dec_unit * 16 + r][lane * 4]) =
            bw_pack4_i8(wv[0], wv[1], wv[2], wv[3]);
    }
}

template <int B, int L, uint32_t SC, int LRB, int BM>
__global__ __launch_bounds__((BM / 16) * 32, (BM == 128 ? 2 : 4)) void bw_gemm_iqr_mad_prefill_mma_kernel(
    const int8_t* __restrict__ A, bw::TensorView av,
    const void* __restrict__ As, bw::TensorView asv,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ S,
    void* __restrict__ Y, bw::TensorView yv,
    float* __restrict__ partial,
    int64_t M, int64_t N, int64_t K,
    int64_t nkb, int64_t ub, int64_t run_tiles,
    int64_t tail_byte_off, bool a_contig, int SK) {
    static_assert(BM == 64 || BM == 128, "BM must be 64 or 128");
    constexpr int kWarps   = BM / 16;
    constexpr int kThreads = kWarps * 32;

    const int64_t n_tile0 = static_cast<int64_t>(blockIdx.x) * 4; /* in 16-row units */
    const int64_t m0      = static_cast<int64_t>(blockIdx.y) * BM;
    const int     sk      = static_cast<int>(blockIdx.z);
    if (n_tile0 * 16 >= N || m0 >= M || sk >= SK) return;

    const int64_t kb_beg = (nkb * sk) / SK;
    const int64_t kb_end = (nkb * (sk + 1)) / SK;

    const uint32_t* mp   = reinterpret_cast<const uint32_t*>(W + tail_byte_off);
    const uint32_t  madA = mp[0] & 0xFFFFFFu;
    const uint32_t  madB = mp[1];
    const float   tscale = (SC == kE4m3Tensor)
                               ? *reinterpret_cast<const float*>(S + align256(N * nkb))
                               : 1.0f;

    const int lane    = threadIdx.x & 31;
    const int wid     = threadIdx.x >> 5;
    const int groupID = lane >> 2;
    const int tid4    = lane & 3;
    const int64_t n_units_total = N / 16;

    /* For BM=64: 4 warps each decode 1 full 16-row unit (q=0..15).
     * For BM=128: 8 warps cooperatively decode 4 units (2 warps/unit, compile-time 0..7 or 8..15!). */
    const int     dec_unit = (BM == 128) ? (wid & 3) : wid;
    const int     dec_half = (BM == 128) ? (wid >> 2) : 0;
    const int64_t my_rt    = n_tile0 + dec_unit;
    const bool    my_rt_valid = (my_rt < n_units_total);
    const int64_t my_rp    = my_rt_valid
                                 ? (((my_rt % run_tiles) == 0) ? (my_rt + run_tiles - 1) : (my_rt - 1))
                                 : 0;

    alignas(16) __shared__ int8_t sW[64][144];
    alignas(16) __shared__ int8_t sA[BM][144];
    __shared__ float  sWsc[64];

    const int64_t as_ls   = bw::laststride(asv);
    const bool    warp_m_active = (m0 + wid * 16 < M);
    const int64_t m_w0    = m0 + wid * 16 + groupID;
    const int64_t m_w8    = m0 + wid * 16 + groupID + 8;
    const int64_t as_r0   = (m_w0 < M) ? bw::rowoff(asv, m_w0, nkb) : 0;
    const int64_t as_r8   = (m_w8 < M) ? bw::rowoff(asv, m_w8, nkb) : 0;

    float acc[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt)
#pragma unroll
        for (int j = 0; j < 4; ++j)
            acc[nt][j] = 0.0f;

    const int mr0 = wid * 16 + groupID;
    const int mr8 = wid * 16 + groupID + 8;

    for (int64_t kb = kb_beg; kb < kb_end; ++kb) {
        /* 1. Cooperative trellis decode into sW[0..63][0..127] (scoped to free regs before IMMA).
         * Compile-time q bounds guarantee `mb.state_at(e, q)` folds all indices to registers (0 spills). */
        {
            if (my_rt_valid) {
                MadLaneBits<B, L, LRB> mb;
                mb.load(W, ub, nkb, my_rt, my_rp, kb, lane);
                float row_rq_lane = 1.0f;
                if constexpr (LRB != 0) {
                    if (lane < 16) row_rq_lane = iqr_rb_ratio(S, SC, LRB, N, nkb, my_rt * 16 + lane, kb, tscale);
                }
                if constexpr (BM == 128) {
                    if (dec_half == 0) bw_iqr_decode_q_range<0, 8, B, L, SC, LRB>(mb, sW, dec_unit, lane, madA, madB, row_rq_lane);
                    else               bw_iqr_decode_q_range<8, 16, B, L, SC, LRB>(mb, sW, dec_unit, lane, madA, madB, row_rq_lane);
                } else {
                    bw_iqr_decode_q_range<0, 16, B, L, SC, LRB>(mb, sW, dec_unit, lane, madA, madB, row_rq_lane);
                }
                if (dec_half == 0 && lane < 16) {
                    sWsc[dec_unit * 16 + lane] = (SC == kRowF32)
                                                     ? 1.0f
                                                     : iqr_block_scale(S, SC, LRB, N, nkb, my_rt * 16 + lane, kb, tscale);
                }
            } else {
                if constexpr (BM == 128) {
                    if (dec_half == 0) {
#pragma unroll
                        for (int q = 0; q < 8; ++q)
                            *reinterpret_cast<uint32_t*>(&sW[dec_unit * 16 + (15 - q)][lane * 4]) = 0u;
                    } else {
#pragma unroll
                        for (int q = 8; q < 16; ++q)
                            *reinterpret_cast<uint32_t*>(&sW[dec_unit * 16 + (15 - q)][lane * 4]) = 0u;
                    }
                } else {
#pragma unroll
                    for (int r = 0; r < 16; ++r)
                        *reinterpret_cast<uint32_t*>(&sW[dec_unit * 16 + r][lane * 4]) = 0u;
                }
                if (dec_half == 0 && lane < 16) sWsc[dec_unit * 16 + lane] = 0.0f;
            }
        }

        /* 2. All kThreads cooperatively load BM x 128 A bytes (kThreads x 4 int4 = BM * 128 B). */
        const int64_t k_base = kb * 128;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int idx  = threadIdx.x + s * kThreads; /* 0..BM*8-1 */
            const int ml   = idx >> 3;                   /* 0..BM-1 */
            const int kl16 = (idx & 7) << 4;             /* 0..112 step 16 */
            const int64_t mg = m0 + ml;
            int4 av4 { 0, 0, 0, 0 };
            if (mg < M) {
                if (a_contig) {
                    av4 = *reinterpret_cast<const int4*>(A + mg * av.stride[0] + k_base + kl16);
                } else {
                    av4.x = bw_load_a4(A, av, mg, K, k_base + kl16 + 0,  false);
                    av4.y = bw_load_a4(A, av, mg, K, k_base + kl16 + 4,  false);
                    av4.z = bw_load_a4(A, av, mg, K, k_base + kl16 + 8,  false);
                    av4.w = bw_load_a4(A, av, mg, K, k_base + kl16 + 12, false);
                }
            }
            *reinterpret_cast<int4*>(&sA[ml][kl16]) = av4;
        }
        __syncthreads();

        /* 3. Active warps run kk-outer nt-inner IMMA (8x fewer sA reads, 8 independent MMAs). */
        if (warp_m_active) {
            const float cf  = (SC == kRowF32) ? iqr_col_factor(S, N, kb) : 1.0f;
            const float as0 = (m_w0 < M) ? bw::ld_dt(asv.dtype, As, as_r0 + kb * as_ls) * cf : 0.0f;
            const float as8 = (m_w8 < M) ? bw::ld_dt(asv.dtype, As, as_r8 + kb * as_ls) * cf : 0.0f;

            int32_t c[8][4];
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) { c[nt][0] = 0; c[nt][1] = 0; c[nt][2] = 0; c[nt][3] = 0; }

#pragma unroll
            for (int kk = 0; kk < 128; kk += 32) {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sA[mr0][kk + tid4 * 4]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sA[mr8][kk + tid4 * 4]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sA[mr0][kk + 16 + tid4 * 4]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sA[mr8][kk + 16 + tid4 * 4]);
#pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sW[nt * 8 + groupID][kk + tid4 * 4]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sW[nt * 8 + groupID][kk + 16 + tid4 * 4]);
                    bw_mma_s8_m16n8k32(c[nt][0], c[nt][1], c[nt][2], c[nt][3], a0, a1, a2, a3, b0, b1);
                }
            }
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int n_loc = nt * 8 + tid4 * 2;
                const float ws0 = (SC == kRowF32) ? 1.0f : sWsc[n_loc + 0];
                const float ws1 = (SC == kRowF32) ? 1.0f : sWsc[n_loc + 1];
                acc[nt][0] = fmaf(static_cast<float>(c[nt][0]), as0 * ws0, acc[nt][0]);
                acc[nt][1] = fmaf(static_cast<float>(c[nt][1]), as0 * ws1, acc[nt][1]);
                acc[nt][2] = fmaf(static_cast<float>(c[nt][2]), as8 * ws0, acc[nt][2]);
                acc[nt][3] = fmaf(static_cast<float>(c[nt][3]), as8 * ws1, acc[nt][3]);
            }
        }
        __syncthreads();
    }

    if (!warp_m_active) return;

    /* 4. Epilogue: write unscaled partials (SK > 1) or apply kRowF32 scale and store Y (SK == 1). */
    const int64_t n0g = n_tile0 * 16;
    if (SK > 1) {
        const int64_t sk_base = static_cast<int64_t>(sk) * M * N;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int64_t nc0 = n0g + nt * 8 + tid4 * 2;
            const int64_t nc1 = nc0 + 1;
            if (nc0 < N) {
                if (m_w0 < M) partial[sk_base + m_w0 * N + nc0] = acc[nt][0];
                if (m_w8 < M) partial[sk_base + m_w8 * N + nc0] = acc[nt][2];
            }
            if (nc1 < N) {
                if (m_w0 < M) partial[sk_base + m_w0 * N + nc1] = acc[nt][1];
                if (m_w8 < M) partial[sk_base + m_w8 * N + nc1] = acc[nt][3];
            }
        }
    } else {
        const int64_t ys = bw::laststride(yv);
        const int64_t y0 = (m_w0 < M) ? bw::rowoff(yv, m_w0, N) : 0;
        const int64_t y8 = (m_w8 < M) ? bw::rowoff(yv, m_w8, N) : 0;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int64_t nc0 = n0g + nt * 8 + tid4 * 2;
            const int64_t nc1 = nc0 + 1;
            if (nc0 < N) {
                const float rsc0 = (SC == kRowF32) ? iqr_row_scale(S, nc0) : 1.0f;
                if (m_w0 < M) bw::st_dt(yv.dtype, Y, y0 + nc0 * ys, acc[nt][0] * rsc0);
                if (m_w8 < M) bw::st_dt(yv.dtype, Y, y8 + nc0 * ys, acc[nt][2] * rsc0);
            }
            if (nc1 < N) {
                const float rsc1 = (SC == kRowF32) ? iqr_row_scale(S, nc1) : 1.0f;
                if (m_w0 < M) bw::st_dt(yv.dtype, Y, y0 + nc1 * ys, acc[nt][1] * rsc1);
                if (m_w8 < M) bw::st_dt(yv.dtype, Y, y8 + nc1 * ys, acc[nt][3] * rsc1);
            }
        }
    }
}

/* ================================================================== 2d. Generic IQR fallback */

template <int BM>
__global__ void bw_gemm_iqr_generic_kernel(
    const int8_t* __restrict__ A, bw::TensorView av,
    const void* __restrict__ As, bw::TensorView asv,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ S,
    void* __restrict__ Y, bw::TensorView yv,
    int64_t M, int64_t N, int64_t K, Form f, bool a_contig) {
    constexpr int kWarps = 4;
    const int64_t rt = static_cast<int64_t>(blockIdx.x);
    const int64_t m0 = static_cast<int64_t>(blockIdx.y) * BM;
    if (rt * 16 >= N || m0 >= M) return;

    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    const int64_t nkb = K / 128;
    const float tscale = (f.scale == kE4m3Tensor)
                             ? *reinterpret_cast<const float*>(S + align256(N * nkb))
                             : 1.0f;
    const int64_t ub  = unit_bytes(f);
    const int64_t lb  = lane_bits(f);
    const int B       = static_cast<int>(f.bits);
    const int L       = static_cast<int>(f.L);
    const int64_t m_live = ((M - m0) < BM) ? (M - m0) : BM;

    const int64_t run_tiles = is_trellis(f.kind) ? (static_cast<int64_t>(1) << (f.lrun - 4u)) : 1;
    const int64_t rp = is_trellis(f.kind)
                           ? (((rt % run_tiles) == 0) ? (rt + run_tiles - 1) : (rt - 1))
                           : rt;

    const uint8_t* tail = W + aux_off(f, N, K);
    const int8_t*  tab  = reinterpret_cast<const int8_t*>(tail);
    uint32_t madA = 0, madB = 0;
    if (f.kind == kTrellisMad) {
        const uint32_t* mp = reinterpret_cast<const uint32_t*>(tail);
        madA = mp[0];
        madB = mp[1];
    }

    int64_t as_row[BM];
    const int64_t as_ls = bw::laststride(asv);
#pragma unroll
    for (int m = 0; m < BM; ++m)
        as_row[m] = (m < m_live) ? bw::rowoff(asv, m0 + m, nkb) : 0;

    float acc[16][BM];
#pragma unroll
    for (int r = 0; r < 16; ++r)
#pragma unroll
        for (int m = 0; m < BM; ++m)
            acc[r][m] = 0.0f;

    auto read_bits = [](const uint8_t* base, int64_t bit_off, int nbits) -> uint32_t {
        const uint8_t* p = base + (bit_off >> 3);
        const int sh = static_cast<int>(bit_off & 7);
        uint64_t v = 0;
        const int nb = (sh + nbits + 7) >> 3;
        for (int i = 0; i < nb; ++i) v |= static_cast<uint64_t>(p[i]) << (8 * i);
        return static_cast<uint32_t>((v >> sh) & ((1ull << nbits) - 1ull));
    };

    for (int64_t kb = wid; kb < nkb; kb += kWarps) {
        const uint8_t* u_cur = W + (rt * nkb + kb) * ub;
        const uint8_t* u_prv = W + (rp * nkb + kb) * ub;
        const int64_t  k_col = kb * 128 + lane * 4;

        int32_t a4[BM];
        float   as_m[BM];
        const float cf = (f.scale == kRowF32) ? iqr_col_factor(S, N, kb) : 1.0f;
#pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < m_live) {
                a4[m]   = bw_load_a4(A, av, m0 + m, K, k_col, a_contig);
                as_m[m] = bw::ld_dt(asv.dtype, As, as_row[m] + kb * as_ls) * cf;
            } else {
                a4[m] = 0; as_m[m] = 0.0f;
            }
        }

        float row_rq_lane = 1.0f;
        if (f.lrb != 0 && lane < 16)
            row_rq_lane = iqr_rb_ratio(S, f.scale, f.lrb, N, nkb, rt * 16 + lane, kb, tscale);
        const uint8_t* zero_blk = (f.kind == kZero) ? (tail + (rt * nkb + kb) * 16) : nullptr;

        for (int r = 0; r < 16; ++r) {
            const float rq = (f.lrb != 0) ? __shfl_sync(0xFFFFFFFFu, row_rq_lane, r) : 1.0f;
            int32_t wv[4];
            if (is_trellis(f.kind)) {
                const int q    = 15 - r;
                const int kCB  = 16 * B;
                const int kLM  = L - B;
                for (int e = 0; e < 4; ++e) {
                    const int64_t lbase = static_cast<int64_t>(lane) * lb + e * kCB;
                    const int bit_pos   = q * B;
                    uint32_t st;
                    if (bit_pos + L <= kCB) {
                        st = read_bits(u_cur, lbase + bit_pos, L);
                    } else {
                        const int take_cur = kCB - bit_pos;
                        const int take_prv = L - take_cur;
                        const uint32_t lo  = read_bits(u_cur, lbase + bit_pos, take_cur);
                        const uint32_t hi  = read_bits(u_prv, lbase, take_prv);
                        st = lo | (hi << take_cur);
                    }
                    (void)kLM;
                    int32_t val = (f.kind == kTrellisMad)
                                      ? static_cast<int32_t>(trellis_mad_val(st, madA, madB))
                                      : static_cast<int32_t>(tab[st]);
                    if (f.lrb != 0) {
                        val = (f.kind == kTrellisMad)
                                  ? bw_mad_rb_round(val, rq)
                                  : static_cast<int32_t>(rintf(static_cast<float>(val) * rq));
                    }
                    wv[e] = val;
                }
            } else if (f.kind == kGrid) {
                const int vlen = 1 << f.lv;
                const int per  = 4 >> f.lv;
                for (int e = 0; e < per; ++e) {
                    const uint32_t code = read_bits(u_cur, static_cast<int64_t>(lane) * lb + (r * per + e) * B, B);
                    for (int j = 0; j < vlen; ++j)
                        wv[e * vlen + j] = static_cast<int32_t>(tab[static_cast<int64_t>(code) * vlen + j]);
                }
            } else {
                const int32_t z = zero_blk ? static_cast<int32_t>(zero_blk[r]) : 0;
                for (int e = 0; e < 4; ++e) {
                    const uint32_t code = read_bits(u_cur, static_cast<int64_t>(lane) * lb + (r * 4 + e) * B, B);
                    if (f.kind == kTable)       wv[e] = static_cast<int32_t>(tab[code]);
                    else if (f.kind == kZero)   wv[e] = static_cast<int32_t>(code) - z;
                    else                        wv[e] = static_cast<int32_t>(code) - ((code & (1u << (B - 1))) ? (1 << B) : 0);
                }
            }

            const int32_t w4 = static_cast<int32_t>(bw_pack4_i8(wv[0], wv[1], wv[2], wv[3]));
            const float wsc  = (f.scale == kRowF32)
                                   ? 1.0f
                                   : iqr_block_scale(S, f.scale, f.lrb, N, nkb, rt * 16 + r, kb, tscale);
#pragma unroll
            for (int m = 0; m < BM; ++m) {
                if (m < m_live) {
                    const int32_t d = __dp4a(w4, a4[m], 0);
                    acc[r][m] = fmaf(static_cast<float>(d), as_m[m] * wsc, acc[r][m]);
                }
            }
        }
    }

    __shared__ float smem[kWarps][BM][17];
#pragma unroll
    for (int r = 0; r < 16; ++r) {
#pragma unroll
        for (int m = 0; m < BM; ++m) {
            const float v = (m < m_live) ? bw_warp_sum_f32(acc[r][m]) : 0.0f;
            if (lane == 0) smem[wid][m][r] = v;
        }
    }
    __syncthreads();

    if (wid == 0 && lane < 16) {
        const int64_t row_n = rt * 16 + lane;
        const float rsc = (f.scale == kRowF32) ? iqr_row_scale(S, row_n) : 1.0f;
        const int64_t ys = bw::laststride(yv);
#pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < m_live) {
                float sum = smem[0][m][lane] + smem[1][m][lane] +
                            smem[2][m][lane] + smem[3][m][lane];
                bw::st_dt(yv.dtype, Y, bw::rowoff(yv, m0 + m, N) + row_n * ys, sum * rsc);
            }
        }
    }
}

template <int B, int L, uint32_t SC, int LRB>
void launch_iqr_mad(const int8_t* A, bw::TensorView av, const void* As, bw::TensorView asv,
                    const uint8_t* W, const uint8_t* S, void* Y, bw::TensorView yv,
                    int64_t M, int64_t N, int64_t K, int64_t nkb, int64_t ub, int64_t run_tiles,
                    int64_t tail_byte_off, bool a_contig, bool y_bf16_contig,
                    void* scratch, int64_t scratch_bytes, int num_sms, cudaStream_t cs) {
    float* partial = (scratch && scratch_bytes > 0 && bw::is_aligned16(scratch))
                         ? static_cast<float*>(scratch)
                         : nullptr;
    const int64_t avail_sc = partial ? scratch_bytes : 0;

    auto launch_reduce = [&](int SK) {
        if (SK <= 1) return;
        constexpr bool kRowSc = (SC == kRowF32);
        if (y_bf16_contig) {
            const int64_t total4 = (M * N) >> 2;
            const unsigned rg = static_cast<unsigned>((total4 + 255) / 256);
            bw_iqr_splitk_reduce_kernel<kRowSc, true><<<rg, 256, 0, cs>>>(
                partial, S, Y, yv, M, N, SK);
        } else {
            const int64_t total = M * N;
            const unsigned rg = static_cast<unsigned>((total + 255) / 256);
            bw_iqr_splitk_reduce_kernel<kRowSc, false><<<rg, 256, 0, cs>>>(
                partial, S, Y, yv, M, N, SK);
        }
    };

    if (M > 64) {
        const int64_t gx = (N + 63) / 64;
        const int64_t gy = (M + 127) / 128;
        const int SK = choose_iqr_splitk(M, N, nkb, gx * gy, 2, num_sms, avail_sc);
        dim3 grid(static_cast<unsigned>(gx), static_cast<unsigned>(gy), static_cast<unsigned>(SK));
        bw_gemm_iqr_mad_prefill_mma_kernel<B, L, SC, LRB, 128><<<grid, 256, 0, cs>>>(
            A, av, As, asv, W, S, Y, yv, partial, M, N, K, nkb, ub, run_tiles, tail_byte_off, a_contig, SK);
        launch_reduce(SK);
        return;
    }
    if (M > 16) {
        const int64_t gx = (N + 63) / 64;
        const int64_t gy = (M + 63) / 64;
        const int SK = choose_iqr_splitk(M, N, nkb, gx * gy, 2, num_sms, avail_sc);
        dim3 grid(static_cast<unsigned>(gx), static_cast<unsigned>(gy), static_cast<unsigned>(SK));
        bw_gemm_iqr_mad_prefill_mma_kernel<B, L, SC, LRB, 64><<<grid, 128, 0, cs>>>(
            A, av, As, asv, W, S, Y, yv, partial, M, N, K, nkb, ub, run_tiles, tail_byte_off, a_contig, SK);
        launch_reduce(SK);
        return;
    }
    if (M >= 5) {
        const int64_t gx = N / 16;
        const int SK = choose_iqr_splitk(M, N, nkb, gx, 4, num_sms, avail_sc);
        dim3 grid(static_cast<unsigned>(gx), 1u, static_cast<unsigned>(SK));
        bw_gemm_iqr_mad_verify_mma_kernel<B, L, SC, LRB><<<grid, 128, 0, cs>>>(
            A, av, As, asv, W, S, Y, yv, partial, M, N, K, nkb, ub, run_tiles, tail_byte_off, a_contig, SK);
        launch_reduce(SK);
        return;
    }
    auto go = [&](auto bm_tag) {
        constexpr int BM = decltype(bm_tag)::value;
        const int64_t gx = N / 16;
        const int64_t gy = (M + BM - 1) / BM;
        const int SK = choose_iqr_splitk(M, N, nkb, gx * gy, 4, num_sms, avail_sc);
        dim3 grid(static_cast<unsigned>(gx), static_cast<unsigned>(gy), static_cast<unsigned>(SK));
        bw_gemm_iqr_mad_decode_kernel<B, L, SC, LRB, BM><<<grid, 128, 0, cs>>>(
            A, av, As, asv, W, S, Y, yv, partial, M, N, K, nkb, ub, run_tiles, tail_byte_off, a_contig, SK);
        launch_reduce(SK);
    };
    if (M == 1)      go(std::integral_constant<int, 1>{});
    else if (M <= 2) go(std::integral_constant<int, 2>{});
    else             go(std::integral_constant<int, 4>{});
}

/* ================================================================== 3. bw_gemm_i8a8 (g=128 & IQ8R g=256) */

template <int BM, int kHalves>
__global__ __launch_bounds__(128, (BM >= 8 ? 4 : 6)) void bw_gemm_i8a8_decode_kernel(
    const int8_t* __restrict__ A, bw::TensorView av,
    const void* __restrict__ As, bw::TensorView asv,
    const int8_t* __restrict__ W,
    const uint16_t* __restrict__ Ws,
    void* __restrict__ Y, bw::TensorView yv,
    int64_t M, int64_t N, int64_t K, bool a_contig) {
    constexpr int64_t kGroup = 128 * kHalves;
    const int64_t row_n = static_cast<int64_t>(blockIdx.x) * (blockDim.x >> 3) + (threadIdx.x >> 3);
    const int64_t m0    = static_cast<int64_t>(blockIdx.y) * BM;
    const int sub       = threadIdx.x & 7;
    if (row_n >= N || m0 >= M) return;

    const int64_t ng     = K / kGroup;
    const int64_t m_live = ((M - m0) < BM) ? (M - m0) : BM;

    int64_t as_row[BM];
    const int64_t as_ls = bw::laststride(asv);
#pragma unroll
    for (int m = 0; m < BM; ++m)
        as_row[m] = (m < m_live) ? bw::rowoff(asv, m0 + m, ng) : 0;

    float acc[BM];
#pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    const int8_t*   w_row  = W + row_n * K;
    const uint16_t* ws_row = Ws + row_n * ng;

    for (int64_t gi = 0; gi < ng; ++gi) {
        const float wsc = bw::bf16_to_f32(ws_row[gi]);
        int32_t gsum[BM];
#pragma unroll
        for (int m = 0; m < BM; ++m) gsum[m] = 0;

#pragma unroll
        for (int h = 0; h < kHalves; ++h) {
            const int64_t k_off = gi * kGroup + h * 128 + sub * 16;
            const int4 wv = *reinterpret_cast<const int4*>(w_row + k_off);
#pragma unroll
            for (int m = 0; m < BM; ++m) {
                if (m < m_live) {
                    int4 av4;
                    if (a_contig) {
                        av4 = *reinterpret_cast<const int4*>(A + (m0 + m) * av.stride[0] + k_off);
                    } else {
                        av4.x = bw_load_a4(A, av, m0 + m, K, k_off + 0,  false);
                        av4.y = bw_load_a4(A, av, m0 + m, K, k_off + 4,  false);
                        av4.z = bw_load_a4(A, av, m0 + m, K, k_off + 8,  false);
                        av4.w = bw_load_a4(A, av, m0 + m, K, k_off + 12, false);
                    }
                    int32_t s = gsum[m];
                    s = __dp4a(wv.x, av4.x, s);
                    s = __dp4a(wv.y, av4.y, s);
                    s = __dp4a(wv.z, av4.z, s);
                    s = __dp4a(wv.w, av4.w, s);
                    gsum[m] = s;
                }
            }
        }
        /* Per-lane accumulation with libref fold order (sub * sa) * sb; reduce ONCE after K! */
#pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < m_live) {
                const float asc = bw::ld_dt(asv.dtype, As, as_row[m] + gi * as_ls);
                acc[m] = fmaf(static_cast<float>(gsum[m]) * asc, wsc, acc[m]);
            }
        }
    }

    const int64_t ys = bw::laststride(yv);
#pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (m < m_live) {
            const float tot = bw_sub8_sum_f32(acc[m]);
            if (sub == 0)
                bw::st_dt(yv.dtype, Y, bw::rowoff(yv, m0 + m, N) + row_n * ys, tot);
        }
    }
}

/* 64x64 SMEM-tiled Tensor Core IMMA prefill for i8a8 (group=128 & IQ8R group=256). */
template <int kHalves>
__global__ __launch_bounds__(128, 4) void bw_gemm_i8a8_mma_kernel(
    const int8_t* __restrict__ A, bw::TensorView av,
    const void* __restrict__ As, bw::TensorView asv,
    const int8_t* __restrict__ W,
    const uint16_t* __restrict__ Ws,
    void* __restrict__ Y, bw::TensorView yv,
    int64_t M, int64_t N, int64_t K, bool a_contig) {
    constexpr int64_t kGroup = 128 * kHalves;
    const int64_t n0 = static_cast<int64_t>(blockIdx.x) * 64;
    const int64_t m0 = static_cast<int64_t>(blockIdx.y) * 64;
    if (n0 >= N || m0 >= M) return;

    const int lane    = threadIdx.x & 31;
    const int wid     = threadIdx.x >> 5;
    const int groupID = lane >> 2;
    const int tid4    = lane & 3;
    const int64_t ng  = K / kGroup;

    alignas(16) __shared__ int8_t sW[64][144];
    alignas(16) __shared__ int8_t sA[64][144];
    __shared__ float  sWsc[64];

    const int64_t as_ls = bw::laststride(asv);
    const int64_t m_w0  = m0 + wid * 16 + groupID;
    const int64_t m_w8  = m0 + wid * 16 + groupID + 8;
    const int64_t as_r0 = (m_w0 < M) ? bw::rowoff(asv, m_w0, ng) : 0;
    const int64_t as_r8 = (m_w8 < M) ? bw::rowoff(asv, m_w8, ng) : 0;

    float acc[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt)
#pragma unroll
        for (int j = 0; j < 4; ++j)
            acc[nt][j] = 0.0f;

    const int mr0 = wid * 16 + groupID;
    const int mr8 = wid * 16 + groupID + 8;

    for (int64_t gi = 0; gi < ng; ++gi) {
        if (threadIdx.x < 64) {
            const int64_t nr = n0 + threadIdx.x;
            sWsc[threadIdx.x] = (nr < N) ? bw::bf16_to_f32(Ws[nr * ng + gi]) : 0.0f;
        }
        int32_t g_c[8][4];
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) { g_c[nt][0] = 0; g_c[nt][1] = 0; g_c[nt][2] = 0; g_c[nt][3] = 0; }

#pragma unroll
        for (int h = 0; h < kHalves; ++h) {
            const int64_t k_base = gi * kGroup + h * 128;
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int idx  = threadIdx.x + s * 128;
                const int rl   = idx >> 3;
                const int kl16 = (idx & 7) << 4;
                const int64_t nr = n0 + rl;
                const int64_t mg = m0 + rl;
                int4 wv4 { 0, 0, 0, 0 };
                if (nr < N) wv4 = *reinterpret_cast<const int4*>(W + nr * K + k_base + kl16);
                *reinterpret_cast<int4*>(&sW[rl][kl16]) = wv4;

                int4 av4 { 0, 0, 0, 0 };
                if (mg < M) {
                    if (a_contig) {
                        av4 = *reinterpret_cast<const int4*>(A + mg * av.stride[0] + k_base + kl16);
                    } else {
                        av4.x = bw_load_a4(A, av, mg, K, k_base + kl16 + 0,  false);
                        av4.y = bw_load_a4(A, av, mg, K, k_base + kl16 + 4,  false);
                        av4.z = bw_load_a4(A, av, mg, K, k_base + kl16 + 8,  false);
                        av4.w = bw_load_a4(A, av, mg, K, k_base + kl16 + 12, false);
                    }
                }
                *reinterpret_cast<int4*>(&sA[rl][kl16]) = av4;
            }
            __syncthreads();

#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
                for (int kk = 0; kk < 128; kk += 32) {
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sA[mr0][kk + tid4 * 4]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sA[mr8][kk + tid4 * 4]);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sA[mr0][kk + 16 + tid4 * 4]);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sA[mr8][kk + 16 + tid4 * 4]);
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sW[nt * 8 + groupID][kk + tid4 * 4]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sW[nt * 8 + groupID][kk + 16 + tid4 * 4]);
                    bw_mma_s8_m16n8k32(g_c[nt][0], g_c[nt][1], g_c[nt][2], g_c[nt][3], a0, a1, a2, a3, b0, b1);
                }
            }
            if (h + 1 < kHalves) __syncthreads();
        }

        const float as0 = (m_w0 < M) ? bw::ld_dt(asv.dtype, As, as_r0 + gi * as_ls) : 0.0f;
        const float as8 = (m_w8 < M) ? bw::ld_dt(asv.dtype, As, as_r8 + gi * as_ls) : 0.0f;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int n_loc = nt * 8 + tid4 * 2;
            const float ws0 = sWsc[n_loc + 0];
            const float ws1 = sWsc[n_loc + 1];
            acc[nt][0] = fmaf(static_cast<float>(g_c[nt][0]) * as0, ws0, acc[nt][0]);
            acc[nt][1] = fmaf(static_cast<float>(g_c[nt][1]) * as0, ws1, acc[nt][1]);
            acc[nt][2] = fmaf(static_cast<float>(g_c[nt][2]) * as8, ws0, acc[nt][2]);
            acc[nt][3] = fmaf(static_cast<float>(g_c[nt][3]) * as8, ws1, acc[nt][3]);
        }
        __syncthreads();
    }

    const int64_t ys = bw::laststride(yv);
    const int64_t y0 = (m_w0 < M) ? bw::rowoff(yv, m_w0, N) : 0;
    const int64_t y8 = (m_w8 < M) ? bw::rowoff(yv, m_w8, N) : 0;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int64_t nc0 = n0 + nt * 8 + tid4 * 2;
        const int64_t nc1 = nc0 + 1;
        if (nc0 < N) {
            if (m_w0 < M) bw::st_dt(yv.dtype, Y, y0 + nc0 * ys, acc[nt][0]);
            if (m_w8 < M) bw::st_dt(yv.dtype, Y, y8 + nc0 * ys, acc[nt][2]);
        }
        if (nc1 < N) {
            if (m_w0 < M) bw::st_dt(yv.dtype, Y, y0 + nc1 * ys, acc[nt][1]);
            if (m_w8 < M) bw::st_dt(yv.dtype, Y, y8 + nc1 * ys, acc[nt][3]);
        }
    }
}

/* ================================================================== 4. DFlash2 bw_gemm_w2a8 & bw_gemm_w8a8 */

template <int BM>
__global__ __launch_bounds__(128, (BM >= 8 ? 4 : 6)) void bw_gemm_w2a8_decode_kernel(
    const int8_t* __restrict__ A, bw::TensorView av,
    const void* __restrict__ As, bw::TensorView asv,
    const uint8_t* __restrict__ W,
    const uint32_t* __restrict__ Wsz,
    const void* __restrict__ Asum, bw::TensorView asumv,
    void* __restrict__ Y, bw::TensorView yv,
    int64_t M, int64_t N, int64_t K, int64_t mpad, bool a_contig) {
    const int64_t row_n = static_cast<int64_t>(blockIdx.x) * 16 + (threadIdx.x >> 3);
    const int64_t m0    = static_cast<int64_t>(blockIdx.y) * BM;
    const int sub       = threadIdx.x & 7;
    if (row_n >= N || m0 >= M) return;

    const int64_t ng     = K / 128;
    const int64_t m_live = ((M - m0) < BM) ? (M - m0) : BM;

    float acc[BM];
#pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    const uint8_t*  w_row   = W + row_n * (K / 4);
    const uint32_t* wsz_row = Wsz + row_n * ng;

    for (int64_t gi = 0; gi < ng; ++gi) {
        const int64_t k_off = gi * 128 + sub * 16;
        const uint32_t wp4  = *reinterpret_cast<const uint32_t*>(w_row + (k_off >> 2));
        const int32_t w0 = static_cast<int32_t>(bw_unpack_u2_byte(wp4 & 0xFFu));
        const int32_t w1 = static_cast<int32_t>(bw_unpack_u2_byte((wp4 >> 8) & 0xFFu));
        const int32_t w2 = static_cast<int32_t>(bw_unpack_u2_byte((wp4 >> 16) & 0xFFu));
        const int32_t w3 = static_cast<int32_t>(bw_unpack_u2_byte(wp4 >> 24));

        const uint32_t sz = wsz_row[gi];
        const float wsc   = bw::f16_to_f32(static_cast<uint16_t>(sz & 0xFFFFu));
        const float zero  = static_cast<float>(sz >> 16);

#pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < m_live) {
                int4 av4;
                if (a_contig) {
                    av4 = *reinterpret_cast<const int4*>(A + (m0 + m) * av.stride[0] + k_off);
                } else {
                    av4.x = bw_load_a4(A, av, m0 + m, K, k_off + 0,  false);
                    av4.y = bw_load_a4(A, av, m0 + m, K, k_off + 4,  false);
                    av4.z = bw_load_a4(A, av, m0 + m, K, k_off + 8,  false);
                    av4.w = bw_load_a4(A, av, m0 + m, K, k_off + 12, false);
                }
                int32_t s = 0;
                s = __dp4a(w0, av4.x, s);
                s = __dp4a(w1, av4.y, s);
                s = __dp4a(w2, av4.z, s);
                s = __dp4a(w3, av4.w, s);
                float contrib = static_cast<float>(s);
                if (sub == 0) {
                    const float as_g = bw::ld_dt(asumv.dtype, Asum, bw::offlin(asumv, gi * mpad + (m0 + m)));
                    contrib -= zero * as_g;
                }
                acc[m] = fmaf(contrib, wsc, acc[m]);
            }
        }
    }

    const int64_t ys = bw::laststride(yv);
#pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (m < m_live) {
            const float tot = bw_sub8_sum_f32(acc[m]);
            if (sub == 0) {
                const float asc = bw::ld_dt(asv.dtype, As, bw::offlin(asv, m0 + m));
                bw::st_dt(yv.dtype, Y, bw::rowoff(yv, m0 + m, N) + row_n * ys, tot * asc);
            }
        }
    }
}

/* SMEM-tiled IMMA for w2a8 with pure-ALU 2-bit unpack (0 constant-cache stalls):
 *   - kWarpsM=1, kWarpsN=4 (BM=16,  BN=64, 128 threads): DFlash2 c=1 verify (M=5..16)
 *   - kWarpsM=4, kWarpsN=1 (BM=64,  BN=64, 128 threads): medium batch (M=17..64)
 *   - kWarpsM=8, kWarpsN=1 (BM=128, BN=64, 256 threads): batched DFlash2 M=96/128 (1x weight read!)
 */
template <int kWarpsM, int kWarpsN>
__global__ __launch_bounds__(32 * kWarpsM * kWarpsN, (kWarpsM == 8 ? 2 : 4)) void bw_gemm_w2a8_mma_kernel(
    const int8_t* __restrict__ A, bw::TensorView av,
    const void* __restrict__ As, bw::TensorView asv,
    const uint8_t* __restrict__ W,
    const uint32_t* __restrict__ Wsz,
    const void* __restrict__ Asum, bw::TensorView asumv,
    void* __restrict__ Y, bw::TensorView yv,
    int64_t M, int64_t N, int64_t K, int64_t mpad, bool a_contig) {
    constexpr int BM       = kWarpsM * 16;
    constexpr int kWarps   = kWarpsM * kWarpsN;
    constexpr int kThreads = kWarps * 32;
    constexpr int kNTiles  = 8 / kWarpsN;

    const int64_t n0 = static_cast<int64_t>(blockIdx.x) * 64;
    const int64_t m0 = static_cast<int64_t>(blockIdx.y) * BM;
    if (n0 >= N || m0 >= M) return;

    const int lane    = threadIdx.x & 31;
    const int wid     = threadIdx.x >> 5;
    const int wid_m   = wid / kWarpsN;
    const int wid_n   = wid % kWarpsN;
    const int groupID = lane >> 2;
    const int tid4    = lane & 3;
    const int64_t ng  = K / 128;

    alignas(16) __shared__ int8_t   sW[64][144];
    alignas(16) __shared__ int8_t   sA[BM][144];
    __shared__ uint32_t sWsz[64];

    const bool    warp_m_active = (m0 + wid_m * 16 < M);
    const int     mr0 = wid_m * 16 + groupID;
    const int     mr8 = mr0 + 8;
    const int64_t m_w0 = m0 + mr0;
    const int64_t m_w8 = m0 + mr8;
    const int     n_warp_base = wid_n * kNTiles * 8;

    float acc[kNTiles][4];
#pragma unroll
    for (int nt = 0; nt < kNTiles; ++nt)
#pragma unroll
        for (int j = 0; j < 4; ++j)
            acc[nt][j] = 0.0f;

    for (int64_t gi = 0; gi < ng; ++gi) {
        if (threadIdx.x < 64) {
            const int64_t nr = n0 + threadIdx.x;
            sWsz[threadIdx.x] = (nr < N) ? Wsz[nr * ng + gi] : 0u;
        }
        const int64_t k_base = gi * 128;

        /* Cooperatively unpack 64 x 128 u2 weights via pure register ALU (0 constant-cache stalls). */
#pragma unroll
        for (int idx = threadIdx.x; idx < 512; idx += kThreads) {
            const int rl   = idx >> 3;
            const int kl16 = (idx & 7) << 4;
            const int64_t nr = n0 + rl;
            uint4 wv4 { 0u, 0u, 0u, 0u };
            if (nr < N) {
                const uint32_t wp4 = *reinterpret_cast<const uint32_t*>(W + nr * (K / 4) + ((k_base + kl16) >> 2));
                wv4.x = bw_unpack_u2_byte(wp4 & 0xFFu);
                wv4.y = bw_unpack_u2_byte((wp4 >> 8) & 0xFFu);
                wv4.z = bw_unpack_u2_byte((wp4 >> 16) & 0xFFu);
                wv4.w = bw_unpack_u2_byte(wp4 >> 24);
            }
            *reinterpret_cast<uint4*>(&sW[rl][kl16]) = wv4;
        }

        /* Cooperatively load BM x 128 activations. */
#pragma unroll
        for (int idx = threadIdx.x; idx < BM * 8; idx += kThreads) {
            const int ml   = idx >> 3;
            const int kl16 = (idx & 7) << 4;
            const int64_t mg = m0 + ml;
            int4 av4 { 0, 0, 0, 0 };
            if (mg < M) {
                if (a_contig) {
                    av4 = *reinterpret_cast<const int4*>(A + mg * av.stride[0] + k_base + kl16);
                } else {
                    av4.x = bw_load_a4(A, av, mg, K, k_base + kl16 + 0,  false);
                    av4.y = bw_load_a4(A, av, mg, K, k_base + kl16 + 4,  false);
                    av4.z = bw_load_a4(A, av, mg, K, k_base + kl16 + 8,  false);
                    av4.w = bw_load_a4(A, av, mg, K, k_base + kl16 + 12, false);
                }
            }
            *reinterpret_cast<int4*>(&sA[ml][kl16]) = av4;
        }
        __syncthreads();

        if (warp_m_active) {
            const float as_g0 = (m_w0 < M) ? bw::ld_dt(asumv.dtype, Asum, bw::offlin(asumv, gi * mpad + m_w0)) : 0.0f;
            const float as_g8 = (m_w8 < M) ? bw::ld_dt(asumv.dtype, Asum, bw::offlin(asumv, gi * mpad + m_w8)) : 0.0f;

            int32_t c[kNTiles][4];
#pragma unroll
            for (int nt = 0; nt < kNTiles; ++nt) { c[nt][0] = 0; c[nt][1] = 0; c[nt][2] = 0; c[nt][3] = 0; }

#pragma unroll
            for (int kk = 0; kk < 128; kk += 32) {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sA[mr0][kk + tid4 * 4]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sA[mr8][kk + tid4 * 4]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sA[mr0][kk + 16 + tid4 * 4]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sA[mr8][kk + 16 + tid4 * 4]);
#pragma unroll
                for (int nt = 0; nt < kNTiles; ++nt) {
                    const int w_row = n_warp_base + nt * 8 + groupID;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sW[w_row][kk + tid4 * 4]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sW[w_row][kk + 16 + tid4 * 4]);
                    bw_mma_s8_m16n8k32(c[nt][0], c[nt][1], c[nt][2], c[nt][3], a0, a1, a2, a3, b0, b1);
                }
            }

#pragma unroll
            for (int nt = 0; nt < kNTiles; ++nt) {
                const int n_loc    = n_warp_base + nt * 8 + tid4 * 2;
                const uint32_t sz0 = sWsz[n_loc + 0], sz1 = sWsz[n_loc + 1];
                const float sc0    = bw::f16_to_f32(static_cast<uint16_t>(sz0 & 0xFFFFu));
                const float zp0    = static_cast<float>(sz0 >> 16);
                const float sc1    = bw::f16_to_f32(static_cast<uint16_t>(sz1 & 0xFFFFu));
                const float zp1    = static_cast<float>(sz1 >> 16);
                acc[nt][0] = fmaf(static_cast<float>(c[nt][0]) - zp0 * as_g0, sc0, acc[nt][0]);
                acc[nt][1] = fmaf(static_cast<float>(c[nt][1]) - zp1 * as_g0, sc1, acc[nt][1]);
                acc[nt][2] = fmaf(static_cast<float>(c[nt][2]) - zp0 * as_g8, sc0, acc[nt][2]);
                acc[nt][3] = fmaf(static_cast<float>(c[nt][3]) - zp1 * as_g8, sc1, acc[nt][3]);
            }
        }
        __syncthreads();
    }

    if (!warp_m_active) return;

    const float asc0 = (m_w0 < M) ? bw::ld_dt(asv.dtype, As, bw::offlin(asv, m_w0)) : 0.0f;
    const float asc8 = (m_w8 < M) ? bw::ld_dt(asv.dtype, As, bw::offlin(asv, m_w8)) : 0.0f;
    const int64_t ys = bw::laststride(yv);
    const int64_t y0 = (m_w0 < M) ? bw::rowoff(yv, m_w0, N) : 0;
    const int64_t y8 = (m_w8 < M) ? bw::rowoff(yv, m_w8, N) : 0;
#pragma unroll
    for (int nt = 0; nt < kNTiles; ++nt) {
        const int64_t nc0 = n0 + n_warp_base + nt * 8 + tid4 * 2;
        const int64_t nc1 = nc0 + 1;
        if (nc0 < N) {
            if (m_w0 < M) bw::st_dt(yv.dtype, Y, y0 + nc0 * ys, acc[nt][0] * asc0);
            if (m_w8 < M) bw::st_dt(yv.dtype, Y, y8 + nc0 * ys, acc[nt][2] * asc8);
        }
        if (nc1 < N) {
            if (m_w0 < M) bw::st_dt(yv.dtype, Y, y0 + nc1 * ys, acc[nt][1] * asc0);
            if (m_w8 < M) bw::st_dt(yv.dtype, Y, y8 + nc1 * ys, acc[nt][3] * asc8);
        }
    }
}

template <int BM>
__global__ __launch_bounds__(128, (BM >= 8 ? 4 : 6)) void bw_gemm_w8a8_decode_kernel(
    const int8_t* __restrict__ A, bw::TensorView av,
    const void* __restrict__ As, bw::TensorView asv,
    const int8_t* __restrict__ W,
    const uint16_t* __restrict__ Ws,
    void* __restrict__ Y, bw::TensorView yv,
    int64_t M, int64_t N, int64_t K, bool a_contig) {
    const int64_t row_n = static_cast<int64_t>(blockIdx.x) * 16 + (threadIdx.x >> 3);
    const int64_t m0    = static_cast<int64_t>(blockIdx.y) * BM;
    const int sub       = threadIdx.x & 7;
    if (row_n >= N || m0 >= M) return;

    const int64_t ng     = K / 128;
    const int64_t m_live = ((M - m0) < BM) ? (M - m0) : BM;

    float acc[BM];
#pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    const int8_t*   w_row  = W + row_n * K;
    const uint16_t* ws_row = Ws + row_n * ng;

    for (int64_t gi = 0; gi < ng; ++gi) {
        const float wsc = bw::f16_to_f32(ws_row[gi]);
        const int64_t k_off = gi * 128 + sub * 16;
        const int4 wv = *reinterpret_cast<const int4*>(w_row + k_off);
#pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < m_live) {
                int4 av4;
                if (a_contig) {
                    av4 = *reinterpret_cast<const int4*>(A + (m0 + m) * av.stride[0] + k_off);
                } else {
                    av4.x = bw_load_a4(A, av, m0 + m, K, k_off + 0,  false);
                    av4.y = bw_load_a4(A, av, m0 + m, K, k_off + 4,  false);
                    av4.z = bw_load_a4(A, av, m0 + m, K, k_off + 8,  false);
                    av4.w = bw_load_a4(A, av, m0 + m, K, k_off + 12, false);
                }
                int32_t s = 0;
                s = __dp4a(wv.x, av4.x, s);
                s = __dp4a(wv.y, av4.y, s);
                s = __dp4a(wv.z, av4.z, s);
                s = __dp4a(wv.w, av4.w, s);
                acc[m] = fmaf(static_cast<float>(s), wsc, acc[m]);
            }
        }
    }

    const int64_t ys = bw::laststride(yv);
#pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (m < m_live) {
            const float tot = bw_sub8_sum_f32(acc[m]);
            if (sub == 0) {
                const float asc = bw::ld_dt(asv.dtype, As, bw::offlin(asv, m0 + m));
                bw::st_dt(yv.dtype, Y, bw::rowoff(yv, m0 + m, N) + row_n * ys, tot * asc);
            }
        }
    }
}

__global__ __launch_bounds__(128, 4) void bw_gemm_w8a8_mma_kernel(
    const int8_t* __restrict__ A, bw::TensorView av,
    const void* __restrict__ As, bw::TensorView asv,
    const int8_t* __restrict__ W,
    const uint16_t* __restrict__ Ws,
    void* __restrict__ Y, bw::TensorView yv,
    int64_t M, int64_t N, int64_t K, bool a_contig) {
    const int64_t n0 = static_cast<int64_t>(blockIdx.x) * 64;
    const int64_t m0 = static_cast<int64_t>(blockIdx.y) * 64;
    if (n0 >= N || m0 >= M) return;

    const int lane    = threadIdx.x & 31;
    const int wid     = threadIdx.x >> 5;
    const int groupID = lane >> 2;
    const int tid4    = lane & 3;
    const int64_t ng  = K / 128;

    alignas(16) __shared__ int8_t sW[64][144];
    alignas(16) __shared__ int8_t sA[64][144];
    __shared__ float  sWsc[64];

    const int64_t m_w0 = m0 + wid * 16 + groupID;
    const int64_t m_w8 = m0 + wid * 16 + groupID + 8;

    float acc[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt)
#pragma unroll
        for (int j = 0; j < 4; ++j)
            acc[nt][j] = 0.0f;

    const int mr0 = wid * 16 + groupID;
    const int mr8 = wid * 16 + groupID + 8;

    for (int64_t gi = 0; gi < ng; ++gi) {
        if (threadIdx.x < 64) {
            const int64_t nr = n0 + threadIdx.x;
            sWsc[threadIdx.x] = (nr < N) ? bw::f16_to_f32(Ws[nr * ng + gi]) : 0.0f;
        }
        const int64_t k_base = gi * 128;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int idx  = threadIdx.x + s * 128;
            const int rl   = idx >> 3;
            const int kl16 = (idx & 7) << 4;
            const int64_t nr = n0 + rl;
            const int64_t mg = m0 + rl;
            int4 wv4 { 0, 0, 0, 0 };
            if (nr < N) wv4 = *reinterpret_cast<const int4*>(W + nr * K + k_base + kl16);
            *reinterpret_cast<int4*>(&sW[rl][kl16]) = wv4;

            int4 av4 { 0, 0, 0, 0 };
            if (mg < M) {
                if (a_contig) {
                    av4 = *reinterpret_cast<const int4*>(A + mg * av.stride[0] + k_base + kl16);
                } else {
                    av4.x = bw_load_a4(A, av, mg, K, k_base + kl16 + 0,  false);
                    av4.y = bw_load_a4(A, av, mg, K, k_base + kl16 + 4,  false);
                    av4.z = bw_load_a4(A, av, mg, K, k_base + kl16 + 8,  false);
                    av4.w = bw_load_a4(A, av, mg, K, k_base + kl16 + 12, false);
                }
            }
            *reinterpret_cast<int4*>(&sA[rl][kl16]) = av4;
        }
        __syncthreads();

#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            int32_t c0 = 0, c1 = 0, c2 = 0, c3 = 0;
#pragma unroll
            for (int kk = 0; kk < 128; kk += 32) {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sA[mr0][kk + tid4 * 4]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sA[mr8][kk + tid4 * 4]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sA[mr0][kk + 16 + tid4 * 4]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sA[mr8][kk + 16 + tid4 * 4]);
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sW[nt * 8 + groupID][kk + tid4 * 4]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sW[nt * 8 + groupID][kk + 16 + tid4 * 4]);
                bw_mma_s8_m16n8k32(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
            }
            const int n_loc = nt * 8 + tid4 * 2;
            const float ws0 = sWsc[n_loc + 0], ws1 = sWsc[n_loc + 1];
            acc[nt][0] = fmaf(static_cast<float>(c0), ws0, acc[nt][0]);
            acc[nt][1] = fmaf(static_cast<float>(c1), ws1, acc[nt][1]);
            acc[nt][2] = fmaf(static_cast<float>(c2), ws0, acc[nt][2]);
            acc[nt][3] = fmaf(static_cast<float>(c3), ws1, acc[nt][3]);
        }
        __syncthreads();
    }

    const float asc0 = (m_w0 < M) ? bw::ld_dt(asv.dtype, As, bw::offlin(asv, m_w0)) : 0.0f;
    const float asc8 = (m_w8 < M) ? bw::ld_dt(asv.dtype, As, bw::offlin(asv, m_w8)) : 0.0f;
    const int64_t ys = bw::laststride(yv);
    const int64_t y0 = (m_w0 < M) ? bw::rowoff(yv, m_w0, N) : 0;
    const int64_t y8 = (m_w8 < M) ? bw::rowoff(yv, m_w8, N) : 0;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int64_t nc0 = n0 + nt * 8 + tid4 * 2;
        const int64_t nc1 = nc0 + 1;
        if (nc0 < N) {
            if (m_w0 < M) bw::st_dt(yv.dtype, Y, y0 + nc0 * ys, acc[nt][0] * asc0);
            if (m_w8 < M) bw::st_dt(yv.dtype, Y, y8 + nc0 * ys, acc[nt][2] * asc8);
        }
        if (nc1 < N) {
            if (m_w0 < M) bw::st_dt(yv.dtype, Y, y0 + nc1 * ys, acc[nt][1] * asc0);
            if (m_w8 < M) bw::st_dt(yv.dtype, Y, y8 + nc1 * ys, acc[nt][3] * asc8);
        }
    }
}

/* ================================================================== 5. INT8 LM head (lm_row)
 *
 * - Safe 8-lane sub-warp mask `0xFFu << (threadIdx.x & 24)` (zero deadlock on NV % 4 != 0).
 * - SMEM X broadcast across all 16 vocab rows in the CTA (16x less L1/L2 traffic on X).
 * - Register-only int8 sign extraction (zero `&wv` stack spill) + hoisted sub-warp reduction.
 */
__device__ __forceinline__ float bw_dot4_s8_f32(int32_t w4, const float* xp) {
    const float w0 = static_cast<float>((w4 << 24) >> 24);
    const float w1 = static_cast<float>((w4 << 16) >> 24);
    const float w2 = static_cast<float>((w4 << 8)  >> 24);
    const float w3 = static_cast<float>(w4 >> 24);
    float p = fmaf(w0, xp[0], 0.0f);
    p = fmaf(w1, xp[1], p);
    p = fmaf(w2, xp[2], p);
    p = fmaf(w3, xp[3], p);
    return p;
}

template <int BM>
__global__ __launch_bounds__(128, (BM >= 8 ? 4 : 6)) void bw_logits_gemm_i8_kernel(
    const void* __restrict__ X, bw::TensorView xv,
    const uint8_t* __restrict__ W,
    void* __restrict__ L, bw::TensorView lv,
    int64_t M, int64_t NV, int64_t K, int64_t row_bytes, bool x_bf16_contig) {
    const int64_t row_n = static_cast<int64_t>(blockIdx.x) * 16 + (threadIdx.x >> 3);
    const int64_t m0    = static_cast<int64_t>(blockIdx.y) * BM;
    const int sub       = threadIdx.x & 7;
    if (m0 >= M) return;

    const int64_t nkb    = K / 128;
    const int64_t m_live = ((M - m0) < BM) ? (M - m0) : BM;
    const bool    row_ok = (row_n < NV);

    /* Hoist X row bases outside K loop. */
    int64_t x_row[BM];
    const int64_t x_ls = bw::laststride(xv);
#pragma unroll
    for (int m = 0; m < BM; ++m)
        x_row[m] = (m < m_live) ? bw::rowoff(xv, m0 + m, K) : 0;

    /* Shared X tile [BM][128] loaded once per 128-K block and shared by all 16 vocab rows. */
    __shared__ float sX[BM][132];

    float acc[BM];
#pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    const uint8_t*  w_row  = row_ok ? (W + row_n * row_bytes) : W;
    const uint16_t* ws_row = reinterpret_cast<const uint16_t*>(w_row + K);

    for (int64_t kb = 0; kb < nkb; ++kb) {
        const int64_t k_base = kb * 128;
        /* Cooperative load of [m_live][128] X values into SMEM (128 threads = 1 elem/thread/row). */
        if (x_bf16_contig) {
            const uint16_t* xbf = static_cast<const uint16_t*>(X);
            if (threadIdx.x < 16) {
                /* 16 threads x uint4 (8 BF16s) = 128 elements per row! */
                const int c0 = threadIdx.x * 8;
#pragma unroll
                for (int m = 0; m < BM; ++m) {
                    if (m < m_live) {
                        const uint4 v = *reinterpret_cast<const uint4*>(xbf + x_row[m] + k_base + c0);
                        sX[m][c0 + 0] = bw::bf16_to_f32(static_cast<uint16_t>(v.x & 0xFFFFu));
                        sX[m][c0 + 1] = bw::bf16_to_f32(static_cast<uint16_t>(v.x >> 16));
                        sX[m][c0 + 2] = bw::bf16_to_f32(static_cast<uint16_t>(v.y & 0xFFFFu));
                        sX[m][c0 + 3] = bw::bf16_to_f32(static_cast<uint16_t>(v.y >> 16));
                        sX[m][c0 + 4] = bw::bf16_to_f32(static_cast<uint16_t>(v.z & 0xFFFFu));
                        sX[m][c0 + 5] = bw::bf16_to_f32(static_cast<uint16_t>(v.z >> 16));
                        sX[m][c0 + 6] = bw::bf16_to_f32(static_cast<uint16_t>(v.w & 0xFFFFu));
                        sX[m][c0 + 7] = bw::bf16_to_f32(static_cast<uint16_t>(v.w >> 16));
                    }
                }
            }
        } else {
            const int c = threadIdx.x;
#pragma unroll
            for (int m = 0; m < BM; ++m) {
                if (m < m_live)
                    sX[m][c] = bw::ld_dt(xv.dtype, X, x_row[m] + (k_base + c) * x_ls);
            }
        }
        __syncthreads();

        if (row_ok) {
            const float wsc = bw::bf16_to_f32(ws_row[kb]);
            const int64_t k_off = k_base + sub * 16;
            const int4 wv = *reinterpret_cast<const int4*>(w_row + k_off);
            const int sx_off = sub * 16;
#pragma unroll
            for (int m = 0; m < BM; ++m) {
                if (m < m_live) {
                    const float* xp = &sX[m][sx_off];
                    float p = bw_dot4_s8_f32(wv.x, xp + 0)
                            + bw_dot4_s8_f32(wv.y, xp + 4)
                            + bw_dot4_s8_f32(wv.z, xp + 8)
                            + bw_dot4_s8_f32(wv.w, xp + 12);
                    acc[m] = fmaf(p, wsc, acc[m]);
                }
            }
        }
        __syncthreads();
    }

    /* Reduce once per row after K exits (all 8 lanes of each active row participate cleanly). */
    if (row_ok) {
        const int64_t ls = bw::laststride(lv);
#pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < m_live) {
                const float tot = bw_sub8_sum_f32(acc[m]);
                if (sub == 0)
                    bw::st_dt(lv.dtype, L, bw::rowoff(lv, m0 + m, NV) + row_n * ls, tot);
            }
        }
    }
}

/* Tensor Core BF16 HMMA for INT8 LM head (lm_row):
 * Every int8_t in [-128, 127] is 100% EXACT in BF16 (0 quantization error vs FP64 reference!).
 *   - kWarpsM=1, kWarpsN=4 (BM=16,  BN=64, BK=64, 128 threads): M=5..16 (c=1 DF2, c=6 DF2 OFF)
 *   - kWarpsM=4, kWarpsN=1 (BM=64,  BN=64, BK=64, 128 threads): M=17..64
 *   - kWarpsM=8, kWarpsN=1 (BM=128, BN=64, BK=64, 256 threads): M>64 (c=6 M=96, c=8 M=128 -> 1x read!)
 * Arbitrary non-multiple NV (e.g. Ripple-65B NV=100278) is 100% safe: all threads hit every barrier,
 * out-of-bounds vocab rows load 0 into SMEM, and epilogue bounds-checks nc0/nc1 < NV.
 */
template <int kWarpsM, int kWarpsN>
__global__ __launch_bounds__(32 * kWarpsM * kWarpsN, (kWarpsM == 8 ? 2 : 4)) void bw_logits_gemm_i8_mma_kernel(
    const void* __restrict__ X, bw::TensorView xv,
    const uint8_t* __restrict__ W,
    void* __restrict__ L, bw::TensorView lv,
    int64_t M, int64_t NV, int64_t K, int64_t row_bytes, bool x_bf16_contig) {
    constexpr int BM       = kWarpsM * 16;
    constexpr int kWarps   = kWarpsM * kWarpsN;
    constexpr int kThreads = kWarps * 32;
    constexpr int kNTiles  = 8 / kWarpsN;

    const int64_t n0 = static_cast<int64_t>(blockIdx.x) * 64;
    const int64_t m0 = static_cast<int64_t>(blockIdx.y) * BM;
    if (n0 >= NV || m0 >= M) return;

    const int lane    = threadIdx.x & 31;
    const int wid     = threadIdx.x >> 5;
    const int wid_m   = wid / kWarpsN;
    const int wid_n   = wid % kWarpsN;
    const int groupID = lane >> 2;
    const int tid4    = lane & 3;
    const int64_t nkb = K / 128;

    /* Row stride 72 uint16_t = 144 bytes = 36 banks (4 mod 32) -> 0 bank conflicts! */
    alignas(16) __shared__ uint16_t sW[64][72];
    alignas(16) __shared__ uint16_t sX[BM][72];
    __shared__ float sWsc[64];

    const bool    warp_m_active = (m0 + wid_m * 16 < M);
    const int     mr0 = wid_m * 16 + groupID;
    const int     mr8 = mr0 + 8;
    const int64_t m_w0 = m0 + mr0;
    const int64_t m_w8 = m0 + mr8;
    const int     n_warp_base = wid_n * kNTiles * 8;
    const int64_t x_ls = bw::laststride(xv);
    const uint16_t* xbf = static_cast<const uint16_t*>(X);

    float acc[kNTiles][4];
#pragma unroll
    for (int nt = 0; nt < kNTiles; ++nt)
#pragma unroll
        for (int j = 0; j < 4; ++j)
            acc[nt][j] = 0.0f;

    for (int64_t kb = 0; kb < nkb; ++kb) {
        if (threadIdx.x < 64) {
            const int64_t nr = n0 + threadIdx.x;
            if (nr < NV) {
                const uint16_t* ws_row = reinterpret_cast<const uint16_t*>(W + nr * row_bytes + K);
                sWsc[threadIdx.x] = bw::bf16_to_f32(ws_row[kb]);
            } else {
                sWsc[threadIdx.x] = 0.0f;
            }
        }

#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int64_t k_base = kb * 128 + half * 64;

            /* 1. Cooperatively load 64x64 int8 weights -> exact BF16 in sW[64][64] (512 x 8 elem). */
#pragma unroll
            for (int idx = threadIdx.x; idx < 512; idx += kThreads) {
                const int rl  = idx >> 3;         /* 0..63 */
                const int kl8 = (idx & 7) << 3;   /* 0..56 step 8 */
                const int64_t nr = n0 + rl;
                uint4 wbf4 { 0u, 0u, 0u, 0u };
                if (nr < NV) {
                    const uint2 w2 = *reinterpret_cast<const uint2*>(W + nr * row_bytes + k_base + kl8);
                    wbf4.x = bw_s8x2_to_bf16x2(w2.x, 0,  8);
                    wbf4.y = bw_s8x2_to_bf16x2(w2.x, 16, 24);
                    wbf4.z = bw_s8x2_to_bf16x2(w2.y, 0,  8);
                    wbf4.w = bw_s8x2_to_bf16x2(w2.y, 16, 24);
                }
                *reinterpret_cast<uint4*>(&sW[rl][kl8]) = wbf4;
            }

            /* 2. Cooperatively load BMx64 BF16 activations into sX[BM][64] (BM*8 x 8 elem). */
#pragma unroll
            for (int idx = threadIdx.x; idx < BM * 8; idx += kThreads) {
                const int ml  = idx >> 3;
                const int kl8 = (idx & 7) << 3;
                const int64_t mg = m0 + ml;
                uint4 xv4 { 0u, 0u, 0u, 0u };
                if (mg < M) {
                    if (x_bf16_contig) {
                        xv4 = *reinterpret_cast<const uint4*>(xbf + mg * xv.stride[0] + k_base + kl8);
                    } else {
                        const int64_t xr = bw::rowoff(xv, mg, K);
                        const uint16_t h0 = xbf[xr + (k_base + kl8 + 0) * x_ls];
                        const uint16_t h1 = xbf[xr + (k_base + kl8 + 1) * x_ls];
                        const uint16_t h2 = xbf[xr + (k_base + kl8 + 2) * x_ls];
                        const uint16_t h3 = xbf[xr + (k_base + kl8 + 3) * x_ls];
                        const uint16_t h4 = xbf[xr + (k_base + kl8 + 4) * x_ls];
                        const uint16_t h5 = xbf[xr + (k_base + kl8 + 5) * x_ls];
                        const uint16_t h6 = xbf[xr + (k_base + kl8 + 6) * x_ls];
                        const uint16_t h7 = xbf[xr + (k_base + kl8 + 7) * x_ls];
                        xv4.x = static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16);
                        xv4.y = static_cast<uint32_t>(h2) | (static_cast<uint32_t>(h3) << 16);
                        xv4.z = static_cast<uint32_t>(h4) | (static_cast<uint32_t>(h5) << 16);
                        xv4.w = static_cast<uint32_t>(h6) | (static_cast<uint32_t>(h7) << 16);
                    }
                }
                *reinterpret_cast<uint4*>(&sX[ml][kl8]) = xv4;
            }
            __syncthreads();

            /* 3. Active warps run kk-outer nt-inner BF16 HMMA and fold group scale in FP32. */
            if (warp_m_active) {
                float c[kNTiles][4];
#pragma unroll
                for (int nt = 0; nt < kNTiles; ++nt) {
                    c[nt][0] = 0.0f; c[nt][1] = 0.0f; c[nt][2] = 0.0f; c[nt][3] = 0.0f;
                }

#pragma unroll
                for (int kk = 0; kk < 64; kk += 16) {
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sX[mr0][kk + tid4 * 2]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sX[mr8][kk + tid4 * 2]);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sX[mr0][kk + 8 + tid4 * 2]);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sX[mr8][kk + 8 + tid4 * 2]);
#pragma unroll
                    for (int nt = 0; nt < kNTiles; ++nt) {
                        const int w_row = n_warp_base + nt * 8 + groupID;
                        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sW[w_row][kk + tid4 * 2]);
                        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sW[w_row][kk + 8 + tid4 * 2]);
                        bw_mma_bf16_m16n8k16(c[nt][0], c[nt][1], c[nt][2], c[nt][3], a0, a1, a2, a3, b0, b1);
                    }
                }
#pragma unroll
                for (int nt = 0; nt < kNTiles; ++nt) {
                    const int n_loc = n_warp_base + nt * 8 + tid4 * 2;
                    const float ws0 = sWsc[n_loc + 0];
                    const float ws1 = sWsc[n_loc + 1];
                    acc[nt][0] = fmaf(c[nt][0], ws0, acc[nt][0]);
                    acc[nt][1] = fmaf(c[nt][1], ws1, acc[nt][1]);
                    acc[nt][2] = fmaf(c[nt][2], ws0, acc[nt][2]);
                    acc[nt][3] = fmaf(c[nt][3], ws1, acc[nt][3]);
                }
            }
            __syncthreads();
        }
    }

    if (!warp_m_active) return;

    const int64_t ls = bw::laststride(lv);
    const int64_t l0 = (m_w0 < M) ? bw::rowoff(lv, m_w0, NV) : 0;
    const int64_t l8 = (m_w8 < M) ? bw::rowoff(lv, m_w8, NV) : 0;
#pragma unroll
    for (int nt = 0; nt < kNTiles; ++nt) {
        const int64_t nc0 = n0 + n_warp_base + nt * 8 + tid4 * 2;
        const int64_t nc1 = nc0 + 1;
        if (nc0 < NV) {
            if (m_w0 < M) bw::st_dt(lv.dtype, L, l0 + nc0 * ls, acc[nt][0]);
            if (m_w8 < M) bw::st_dt(lv.dtype, L, l8 + nc0 * ls, acc[nt][2]);
        }
        if (nc1 < NV) {
            if (m_w0 < M) bw::st_dt(lv.dtype, L, l0 + nc1 * ls, acc[nt][1]);
            if (m_w8 < M) bw::st_dt(lv.dtype, L, l8 + nc1 * ls, acc[nt][3]);
        }
    }
}

}  /* namespace */

/* ================================================================== C ABI entry points */

extern "C" int bw_rad_dequant_w4(const RadArgs* a, RadStream s) {
    const RadTensor* wq = rad_arg_in(a, 0);
    const RadTensor* ws = rad_arg_in(a, 1);
    const RadTensor* ty = rad_arg_in(a, 2);
    if (!wq || !ws || !ty) return RAD_E_INVAL;
    if (wq->dtype != RAD_I4 || ws->dtype != RAD_F32) return RAD_E_DTYPE;
    if (ty->dtype != RAD_BF16 && ty->dtype != RAD_F16 && ty->dtype != RAD_F32) return RAD_E_DTYPE;

    const int64_t N     = rad_args_geti_or(a, "N", 0);
    const int64_t K     = rad_args_geti_or(a, "K", 0);
    const int64_t group = rad_args_geti_or(a, "group", 128);
    const int twos      = static_cast<int>(rad_args_geti_or(a, "twos", 1));
    if (N <= 0 || K <= 0 || group <= 0 || (N % 16) != 0 || (K % 64) != 0 || (K % group) != 0)
        return RAD_E_SHAPE;
    if (rad_tensor_numel(wq) < N * K || rad_tensor_numel(ws) < N * (K / group) ||
        rad_tensor_numel(ty) < N * K)
        return RAD_E_SHAPE;

    bw::drain_stale_error("bw_dequant_w4");
    const int64_t words = (N * K) / 8;
    const unsigned grid = static_cast<unsigned>((words + 255) / 256);
    bw_dequant_w4_kernel<<<grid, 256, 0, bw::to_cuda_stream(s)>>>(
        static_cast<const uint32_t*>(wq->data),
        static_cast<const uint32_t*>(ws->data),
        ty->data, bw::make_view(ty), N, K, group, twos);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int64_t bw_rad_gemm_iqr_scratch(const RadArgs* a) {
    if (!a) return 0;
    const int64_t N = rad_args_geti_or(a, "N", 0);
    const int64_t K = rad_args_geti_or(a, "K", 0);
    const int64_t G = rad_args_geti_or(a, "group", 128);
    if (N <= 0 || K <= 0 || G != 128 || (N % 16) != 0 || (K % 128) != 0) return 0;

    const int64_t nkb = K / 128;
    if (nkb < 4) return 0;

    const int num_sms = bw_get_sm_count();
    const int64_t target_blocks = static_cast<int64_t>(num_sms) * 4;
    const int64_t min_n_blocks = (N + 63) / 64;
    if (min_n_blocks >= target_blocks) return 0;  /* Already saturates GPU at SK=1 for all M */

    int64_t m_cap = rad_args_geti_or(a, "M", 128);
    if (m_cap <= 0) m_cap = 128;

    /* Evaluate worst-case Split-K partial bytes across M regimes up to m_cap (capped at 32 MiB). */
    const int64_t probes[] = {
        m_cap,
        (m_cap < 16)  ? m_cap : 16,
        (m_cap < 64)  ? m_cap : 64,
        (m_cap < 128) ? m_cap : 128,
        (m_cap < 256) ? m_cap : 256,
        (m_cap < 512) ? m_cap : 512,
    };
    int64_t worst = 0;
    for (int64_t Mp : probes) {
        if (Mp <= 0) continue;
        int64_t base_blocks = 0;
        int min_kb = 4;
        if (Mp > 64) {
            base_blocks = ((N + 63) / 64) * ((Mp + 127) / 128);
            min_kb = 2;
        } else if (Mp > 16) {
            base_blocks = ((N + 63) / 64) * ((Mp + 63) / 64);
            min_kb = 2;
        } else {
            base_blocks = N / 16;
            min_kb = 4;
        }
        const int sk = choose_iqr_splitk(Mp, N, nkb, base_blocks, min_kb, num_sms, kIqrMaxScratchBytes);
        if (sk >= 2) {
            const int64_t bytes = static_cast<int64_t>(sk) * Mp * N * static_cast<int64_t>(sizeof(float));
            if (bytes > worst) worst = bytes;
        }
    }
    if (worst > kIqrMaxScratchBytes) worst = kIqrMaxScratchBytes;
    return (worst + 255) & ~static_cast<int64_t>(255);
}

extern "C" int bw_rad_gemm_iqr(const RadArgs* a, RadStream s) {
    const RadTensor* A  = rad_arg_in(a, 0);
    const RadTensor* As = rad_arg_in(a, 1);
    const RadTensor* W  = rad_arg_in(a, 2);
    const RadTensor* S  = rad_arg_in(a, 3);
    const RadTensor* Y  = rad_arg_in(a, 4);
    if (!A || !As || !W || !S || !Y) return RAD_E_INVAL;
    if (A->dtype != RAD_I8) return RAD_E_DTYPE;
    if ((W->dtype & ~kWordMask) != BW_DT_IQR_W || (S->dtype & ~kWordMask) != BW_DT_IQR_S)
        return RAD_E_DTYPE;
    const uint32_t fw = W->dtype & kWordMask;
    if (fw != (S->dtype & kWordMask) || !built(fw)) return RAD_E_DTYPE;

    const Form f = form(fw);
    const int64_t N = rad_args_geti_or(a, "N", 0);
    const int64_t K = rad_args_geti_or(a, "K", 0);
    const int64_t G = rad_args_geti_or(a, "group", 128);
    if (N <= 0 || K <= 0 || G != 128 || (N % 16) != 0 || (K % 128) != 0) return RAD_E_SHAPE;
    if (is_trellis(f.kind) && (f.lrun < 4u || f.lrun > 15u || (N % (static_cast<int64_t>(1) << f.lrun)) != 0))
        return RAD_E_SHAPE;
    if (!bw::is_aligned16(W->data) || !bw::is_aligned16(S->data)) return RAD_E_STRIDE;

    const int64_t M = bw::tensor_rows_for(A, K);
    const int64_t nkb = K / 128;
    if (M <= 0 || rad_tensor_numel(As) < M * nkb || rad_tensor_numel(Y) < M * N)
        return RAD_E_SHAPE;

    const int64_t ub        = unit_bytes(f);
    const int64_t run_tiles = is_trellis(f.kind) ? (static_cast<int64_t>(1) << (f.lrun - 4u)) : 1;
    const bool a_contig     = (A->rank == 2 && A->shape[1] == K && A->stride[1] == 1 &&
                               (A->stride[0] & 15) == 0 && bw::is_aligned16(A->data));
    const bool y_bf16_contig = (Y->dtype == RAD_BF16 && bw::is_contig_tensor(Y) &&
                                bw::is_aligned16(Y->data));

    cudaStream_t cs = bw::to_cuda_stream(s);
    bw::drain_stale_error("bw_gemm_iqr");

    if (f.kind == kTrellisMad) {
        const int64_t tail_byte_off = aux_off(f, N, K);
        const auto* Ap = static_cast<const int8_t*>(A->data);
        const auto* Wp = static_cast<const uint8_t*>(W->data);
        const auto* Sp = static_cast<const uint8_t*>(S->data);
        const auto  av  = bw::make_view(A);
        const auto  asv = bw::make_view(As);
        const auto  yv  = bw::make_view(Y);
        const int   num_sms = bw_get_sm_count();

#define DISPATCH_MAD(BVAL, LVAL, SCVAL, LRBVAL)                                              \
        do {                                                                                 \
            launch_iqr_mad<BVAL, LVAL, SCVAL, LRBVAL>(                                       \
                Ap, av, As->data, asv, Wp, Sp, Y->data, yv, M, N, K, nkb, ub, run_tiles,     \
                tail_byte_off, a_contig, y_bf16_contig, a->scratch, a->scratch_bytes,        \
                num_sms, cs);                                                                \
            return bw::check_cuda(cudaGetLastError());                                       \
        } while (0)

        if (f.lrb == 0 && f.scale == kRowF32) {
            if (f.bits == 2 && f.L == 15) DISPATCH_MAD(2, 15, kRowF32, 0);
            if (f.bits == 2 && f.L == 16) DISPATCH_MAD(2, 16, kRowF32, 0);
            if (f.bits == 3 && f.L == 16) DISPATCH_MAD(3, 16, kRowF32, 0);
            if (f.bits == 4 && f.L == 16) DISPATCH_MAD(4, 16, kRowF32, 0);
            if (f.bits == 5 && f.L == 16) DISPATCH_MAD(5, 16, kRowF32, 0);
            if (f.bits == 6 && f.L == 16) DISPATCH_MAD(6, 16, kRowF32, 0);
            if (f.bits == 7 && f.L == 16) DISPATCH_MAD(7, 16, kRowF32, 0);
        } else if (f.lrb == 0 && f.scale == kBf16) {
            if (f.bits == 2 && f.L == 16) DISPATCH_MAD(2, 16, kBf16, 0);
            if (f.bits == 3 && f.L == 16) DISPATCH_MAD(3, 16, kBf16, 0);
            if (f.bits == 4 && f.L == 16) DISPATCH_MAD(4, 16, kBf16, 0);
            if (f.bits == 5 && f.L == 16) DISPATCH_MAD(5, 16, kBf16, 0);
            if (f.bits == 6 && f.L == 16) DISPATCH_MAD(6, 16, kBf16, 0);
            if (f.bits == 7 && f.L == 16) DISPATCH_MAD(7, 16, kBf16, 0);
        } else if (f.lrb == 0 && f.scale == kE4m3Tensor) {
            if (f.bits == 2 && f.L == 16) DISPATCH_MAD(2, 16, kE4m3Tensor, 0);
            if (f.bits == 3 && f.L == 16) DISPATCH_MAD(3, 16, kE4m3Tensor, 0);
            if (f.bits == 4 && f.L == 16) DISPATCH_MAD(4, 16, kE4m3Tensor, 0);
            if (f.bits == 5 && f.L == 16) DISPATCH_MAD(5, 16, kE4m3Tensor, 0);
            if (f.bits == 6 && f.L == 16) DISPATCH_MAD(6, 16, kE4m3Tensor, 0);
            if (f.bits == 7 && f.L == 16) DISPATCH_MAD(7, 16, kE4m3Tensor, 0);
        } else if (f.lrb == 5 && f.scale == kE4m3Tensor && f.L == 16) {
            if (f.bits == 2) DISPATCH_MAD(2, 16, kE4m3Tensor, 5);
            if (f.bits == 3) DISPATCH_MAD(3, 16, kE4m3Tensor, 5);
            if (f.bits == 4) DISPATCH_MAD(4, 16, kE4m3Tensor, 5);
            if (f.bits == 5) DISPATCH_MAD(5, 16, kE4m3Tensor, 5);
            if (f.bits == 6) DISPATCH_MAD(6, 16, kE4m3Tensor, 5);
            if (f.bits == 7) DISPATCH_MAD(7, 16, kE4m3Tensor, 5);
        }
#undef DISPATCH_MAD
    }

    auto go_gen = [&](auto bm_tag) {
        constexpr int BM = decltype(bm_tag)::value;
        dim3 grid(static_cast<unsigned>(N / 16), static_cast<unsigned>((M + BM - 1) / BM));
        bw_gemm_iqr_generic_kernel<BM><<<grid, 128, 0, cs>>>(
            static_cast<const int8_t*>(A->data), bw::make_view(A),
            As->data, bw::make_view(As),
            static_cast<const uint8_t*>(W->data),
            static_cast<const uint8_t*>(S->data),
            Y->data, bw::make_view(Y), M, N, K, f, a_contig);
    };
    if (M == 1)      go_gen(std::integral_constant<int, 1>{});
    else if (M <= 4) go_gen(std::integral_constant<int, 4>{});
    else             go_gen(std::integral_constant<int, 8>{});
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_gemm_i8a8(const RadArgs* a, RadStream s) {
    const RadTensor* A  = rad_arg_in(a, 0);
    const RadTensor* As = rad_arg_in(a, 1);
    const RadTensor* W  = rad_arg_in(a, 2);
    const RadTensor* Ws = rad_arg_in(a, 3);
    const RadTensor* Y  = rad_arg_in(a, 4);
    if (!A || !As || !W || !Ws || !Y) return RAD_E_INVAL;
    if (A->dtype != RAD_I8 || W->dtype != RAD_I8 || Ws->dtype != RAD_BF16) return RAD_E_DTYPE;

    const int64_t N = rad_args_geti_or(a, "N", 0);
    const int64_t K = rad_args_geti_or(a, "K", 0);
    const int64_t G = rad_args_geti_or(a, "group", 128);
    if (N <= 0 || K <= 0 || (G != 128 && G != 256) || (N % 16) != 0 || (K % G) != 0)
        return RAD_E_SHAPE;
    const int64_t M  = bw::tensor_rows_for(A, K);
    const int64_t ng = K / G;
    if (M <= 0 || rad_tensor_numel(As) < M * ng || rad_tensor_numel(W) < N * K ||
        rad_tensor_numel(Ws) < N * ng || rad_tensor_numel(Y) < M * N)
        return RAD_E_SHAPE;
    if (!bw::is_aligned16(W->data) || !bw::is_contig_tensor(W) || !bw::is_contig_tensor(Ws))
        return RAD_E_STRIDE;

    const bool a_contig = (A->rank == 2 && A->shape[1] == K && A->stride[1] == 1 &&
                           (A->stride[0] & 15) == 0 && bw::is_aligned16(A->data));
    cudaStream_t cs = bw::to_cuda_stream(s);
    bw::drain_stale_error("bw_gemm_i8a8");

    if (M > 16) {
        dim3 grid(static_cast<unsigned>((N + 63) / 64), static_cast<unsigned>((M + 63) / 64));
        if (G == 256) {
            bw_gemm_i8a8_mma_kernel<2><<<grid, 128, 0, cs>>>(
                static_cast<const int8_t*>(A->data), bw::make_view(A),
                As->data, bw::make_view(As),
                static_cast<const int8_t*>(W->data),
                static_cast<const uint16_t*>(Ws->data),
                Y->data, bw::make_view(Y), M, N, K, a_contig);
        } else {
            bw_gemm_i8a8_mma_kernel<1><<<grid, 128, 0, cs>>>(
                static_cast<const int8_t*>(A->data), bw::make_view(A),
                As->data, bw::make_view(As),
                static_cast<const int8_t*>(W->data),
                static_cast<const uint16_t*>(Ws->data),
                Y->data, bw::make_view(Y), M, N, K, a_contig);
        }
        return bw::check_cuda(cudaGetLastError());
    }

    auto go = [&](auto bm_tag, auto h_tag) {
        constexpr int BM = decltype(bm_tag)::value;
        constexpr int H  = decltype(h_tag)::value;
        /* Saturate all 188 SM120 SMs on low-N projections (N<=2048 -> 4 rows/CTA, N<=4096 -> 8 rows/CTA). */
        const int rows_per_cta = (N <= 2048 && M <= 8) ? 4 : ((N <= 4096 && M <= 8) ? 8 : 16);
        const unsigned threads = static_cast<unsigned>(rows_per_cta * 8);
        dim3 grid(static_cast<unsigned>((N + rows_per_cta - 1) / rows_per_cta),
                  static_cast<unsigned>((M + BM - 1) / BM));
        bw_gemm_i8a8_decode_kernel<BM, H><<<grid, threads, 0, cs>>>(
            static_cast<const int8_t*>(A->data), bw::make_view(A),
            As->data, bw::make_view(As),
            static_cast<const int8_t*>(W->data),
            static_cast<const uint16_t*>(Ws->data),
            Y->data, bw::make_view(Y), M, N, K, a_contig);
    };
    if (G == 256) {
        if (M == 1)      go(std::integral_constant<int, 1>{}, std::integral_constant<int, 2>{});
        else if (M <= 4) go(std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{});
        else if (M <= 8) go(std::integral_constant<int, 8>{}, std::integral_constant<int, 2>{});
        else             go(std::integral_constant<int, 16>{}, std::integral_constant<int, 2>{});
    } else {
        if (M == 1)      go(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{});
        else if (M <= 4) go(std::integral_constant<int, 4>{}, std::integral_constant<int, 1>{});
        else if (M <= 8) go(std::integral_constant<int, 8>{}, std::integral_constant<int, 1>{});
        else             go(std::integral_constant<int, 16>{}, std::integral_constant<int, 1>{});
    }
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_gemm_w2a8(const RadArgs* a, RadStream s) {
    const RadTensor* A    = rad_arg_in(a, 0);
    const RadTensor* As   = rad_arg_in(a, 1);
    const RadTensor* W    = rad_arg_in(a, 2);
    const RadTensor* Wsz  = rad_arg_in(a, 3);
    const RadTensor* Y    = rad_arg_in(a, 4);
    const RadTensor* Asum = rad_arg_in(a, 5);
    if (!A || !As || !W || !Wsz || !Y || !Asum) return RAD_E_INVAL;
    if (A->dtype != RAD_I8 || W->dtype != BW_DT_W2_PACK || Wsz->dtype != BW_DT_W2_SZ)
        return RAD_E_DTYPE;

    const int64_t N = rad_args_geti_or(a, "N", 0);
    const int64_t K = rad_args_geti_or(a, "K", 0);
    const int64_t G = rad_args_geti_or(a, "group", 128);
    if (N <= 0 || K <= 0 || G != 128 || (N % 16) != 0 || (K % 128) != 0) return RAD_E_SHAPE;
    const int64_t M    = bw::tensor_rows_for(A, K);
    const int64_t ng   = K / 128;
    const int64_t mpad = (M + 15) / 16 * 16;
    if (M <= 0 || rad_tensor_numel(As) < M || rad_tensor_numel(Asum) < ng * mpad ||
        rad_tensor_numel(Y) < M * N)
        return RAD_E_SHAPE;

    const bool a_contig = (A->rank == 2 && A->shape[1] == K && A->stride[1] == 1 &&
                           (A->stride[0] & 15) == 0 && bw::is_aligned16(A->data));
    cudaStream_t cs = bw::to_cuda_stream(s);
    bw::drain_stale_error("bw_gemm_w2a8");

    if (M > 64) {
        dim3 grid(static_cast<unsigned>((N + 63) / 64), static_cast<unsigned>((M + 127) / 128));
        bw_gemm_w2a8_mma_kernel<8, 1><<<grid, 256, 0, cs>>>(
            static_cast<const int8_t*>(A->data), bw::make_view(A),
            As->data, bw::make_view(As),
            static_cast<const uint8_t*>(W->data),
            static_cast<const uint32_t*>(Wsz->data),
            Asum->data, bw::make_view(Asum),
            Y->data, bw::make_view(Y), M, N, K, mpad, a_contig);
        return bw::check_cuda(cudaGetLastError());
    }
    if (M > 16) {
        dim3 grid(static_cast<unsigned>((N + 63) / 64), static_cast<unsigned>((M + 63) / 64));
        bw_gemm_w2a8_mma_kernel<4, 1><<<grid, 128, 0, cs>>>(
            static_cast<const int8_t*>(A->data), bw::make_view(A),
            As->data, bw::make_view(As),
            static_cast<const uint8_t*>(W->data),
            static_cast<const uint32_t*>(Wsz->data),
            Asum->data, bw::make_view(Asum),
            Y->data, bw::make_view(Y), M, N, K, mpad, a_contig);
        return bw::check_cuda(cudaGetLastError());
    }
    if (M >= 5) {
        dim3 grid(static_cast<unsigned>((N + 63) / 64), 1u);
        bw_gemm_w2a8_mma_kernel<1, 4><<<grid, 128, 0, cs>>>(
            static_cast<const int8_t*>(A->data), bw::make_view(A),
            As->data, bw::make_view(As),
            static_cast<const uint8_t*>(W->data),
            static_cast<const uint32_t*>(Wsz->data),
            Asum->data, bw::make_view(Asum),
            Y->data, bw::make_view(Y), M, N, K, mpad, a_contig);
        return bw::check_cuda(cudaGetLastError());
    }

    auto go = [&](auto bm_tag) {
        constexpr int BM = decltype(bm_tag)::value;
        dim3 grid(static_cast<unsigned>((N + 15) / 16), static_cast<unsigned>((M + BM - 1) / BM));
        bw_gemm_w2a8_decode_kernel<BM><<<grid, 128, 0, cs>>>(
            static_cast<const int8_t*>(A->data), bw::make_view(A),
            As->data, bw::make_view(As),
            static_cast<const uint8_t*>(W->data),
            static_cast<const uint32_t*>(Wsz->data),
            Asum->data, bw::make_view(Asum),
            Y->data, bw::make_view(Y), M, N, K, mpad, a_contig);
    };
    if (M == 1) go(std::integral_constant<int, 1>{});
    else        go(std::integral_constant<int, 4>{});
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_gemm_w8a8(const RadArgs* a, RadStream s) {
    const RadTensor* A  = rad_arg_in(a, 0);
    const RadTensor* As = rad_arg_in(a, 1);
    const RadTensor* W  = rad_arg_in(a, 2);
    const RadTensor* Ws = rad_arg_in(a, 3);
    const RadTensor* Y  = rad_arg_in(a, 4);
    if (!A || !As || !W || !Ws || !Y) return RAD_E_INVAL;
    if (A->dtype != RAD_I8 || W->dtype != BW_DT_W8_PACK || Ws->dtype != BW_DT_W8_S)
        return RAD_E_DTYPE;

    const int64_t N = rad_args_geti_or(a, "N", 0);
    const int64_t K = rad_args_geti_or(a, "K", 0);
    const int64_t G = rad_args_geti_or(a, "group", 128);
    if (N <= 0 || K <= 0 || G != 128 || (N % 16) != 0 || (K % 128) != 0) return RAD_E_SHAPE;
    const int64_t M = bw::tensor_rows_for(A, K);
    if (M <= 0 || rad_tensor_numel(As) < M || rad_tensor_numel(Y) < M * N) return RAD_E_SHAPE;
    if (!bw::is_aligned16(W->data)) return RAD_E_STRIDE;

    const bool a_contig = (A->rank == 2 && A->shape[1] == K && A->stride[1] == 1 &&
                           (A->stride[0] & 15) == 0 && bw::is_aligned16(A->data));
    cudaStream_t cs = bw::to_cuda_stream(s);
    bw::drain_stale_error("bw_gemm_w8a8");

    if (M > 16) {
        dim3 grid(static_cast<unsigned>((N + 63) / 64), static_cast<unsigned>((M + 63) / 64));
        bw_gemm_w8a8_mma_kernel<<<grid, 128, 0, cs>>>(
            static_cast<const int8_t*>(A->data), bw::make_view(A),
            As->data, bw::make_view(As),
            static_cast<const int8_t*>(W->data),
            static_cast<const uint16_t*>(Ws->data),
            Y->data, bw::make_view(Y), M, N, K, a_contig);
        return bw::check_cuda(cudaGetLastError());
    }

    auto go = [&](auto bm_tag) {
        constexpr int BM = decltype(bm_tag)::value;
        dim3 grid(static_cast<unsigned>((N + 15) / 16), static_cast<unsigned>((M + BM - 1) / BM));
        bw_gemm_w8a8_decode_kernel<BM><<<grid, 128, 0, cs>>>(
            static_cast<const int8_t*>(A->data), bw::make_view(A),
            As->data, bw::make_view(As),
            static_cast<const int8_t*>(W->data),
            static_cast<const uint16_t*>(Ws->data),
            Y->data, bw::make_view(Y), M, N, K, a_contig);
    };
    if (M == 1)      go(std::integral_constant<int, 1>{});
    else if (M <= 4) go(std::integral_constant<int, 4>{});
    else if (M <= 8) go(std::integral_constant<int, 8>{});
    else             go(std::integral_constant<int, 16>{});
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_logits_gemm_i8(const RadArgs* a, RadStream s) {
    const RadTensor* X = rad_arg_in(a, 0);
    const RadTensor* W = rad_arg_in(a, 1);
    const RadTensor* L = rad_arg_in(a, 2);
    if (!X || !W || !L) return RAD_E_INVAL;
    if (W->dtype != BW_DT_I8_LM) return RAD_E_DTYPE;

    const int64_t NV = rad_args_geti_or(a, "n_vocab", 0);
    const int64_t K  = rad_args_geti_or(a, "n_embd", 0);
    if (NV <= 0 || K <= 0 || (K % 128) != 0) return RAD_E_SHAPE;
    const int64_t M = bw::tensor_rows_for(X, K);
    if (M <= 0 || rad_tensor_numel(L) < M * NV) return RAD_E_SHAPE;
    if (!bw::is_aligned16(W->data)) return RAD_E_STRIDE;

    const int64_t rb = lm_row_bytes(K);
    const bool x_bf16_contig = (X->dtype == RAD_BF16 && X->rank == 2 && X->shape[1] == K &&
                                X->stride[1] == 1 && (X->stride[0] & 7) == 0 &&
                                bw::is_aligned16(X->data));
    cudaStream_t cs = bw::to_cuda_stream(s);
    bw::drain_stale_error("bw_logits_gemm_i8");

    if (X->dtype == RAD_BF16 && M >= 5) {
        if (M > 64) {
            dim3 grid(static_cast<unsigned>((NV + 63) / 64), static_cast<unsigned>((M + 127) / 128));
            bw_logits_gemm_i8_mma_kernel<8, 1><<<grid, 256, 0, cs>>>(
                X->data, bw::make_view(X),
                static_cast<const uint8_t*>(W->data),
                L->data, bw::make_view(L), M, NV, K, rb, x_bf16_contig);
        } else if (M > 16) {
            dim3 grid(static_cast<unsigned>((NV + 63) / 64), static_cast<unsigned>((M + 63) / 64));
            bw_logits_gemm_i8_mma_kernel<4, 1><<<grid, 128, 0, cs>>>(
                X->data, bw::make_view(X),
                static_cast<const uint8_t*>(W->data),
                L->data, bw::make_view(L), M, NV, K, rb, x_bf16_contig);
        } else {
            dim3 grid(static_cast<unsigned>((NV + 63) / 64), 1u);
            bw_logits_gemm_i8_mma_kernel<1, 4><<<grid, 128, 0, cs>>>(
                X->data, bw::make_view(X),
                static_cast<const uint8_t*>(W->data),
                L->data, bw::make_view(L), M, NV, K, rb, x_bf16_contig);
        }
        return bw::check_cuda(cudaGetLastError());
    }

    auto go = [&](auto bm_tag) {
        constexpr int BM = decltype(bm_tag)::value;
        dim3 grid(static_cast<unsigned>((NV + 15) / 16), static_cast<unsigned>((M + BM - 1) / BM));
        bw_logits_gemm_i8_kernel<BM><<<grid, 128, 0, cs>>>(
            X->data, bw::make_view(X),
            static_cast<const uint8_t*>(W->data),
            L->data, bw::make_view(L), M, NV, K, rb, x_bf16_contig);
    };
    if (M == 1)      go(std::integral_constant<int, 1>{});
    else if (M <= 4) go(std::integral_constant<int, 4>{});
    else if (M <= 8) go(std::integral_constant<int, 8>{});
    else             go(std::integral_constant<int, 16>{});
    return bw::check_cuda(cudaGetLastError());
}
