/* bw_lora_logic.h -- pure host/device tiling, multi-adapter routing, scale-grid, and
 * dtype conversion helpers shared between libbw/bw_lora.cu and tests/bw_lora_test.cpp.
 *
 * Pure C++17/20 header (no CUDA headers) so CPU unit tests verify exact multi-adapter slot
 * routing, scale-grid sizing, MMA/tiled shrink & expand math, and base-row immutability.
 */
#pragma once

#include "rad_abi.h"

#include <cstdint>

#ifdef __CUDACC__
#define BW_LORA_HD __host__ __device__ __forceinline__
#else
#define BW_LORA_HD inline
#endif

namespace bw_lora {

constexpr int kShMT      = 16;   /* shrink MMA row tile */
constexpr int kShJT      = 16;   /* shrink MMA rank tile */
constexpr int kShStep    = 32;   /* shrink MMA K step (2 x m16n8k16) */
constexpr int kExMT      = 32;   /* exact expand row tile */
constexpr int kExNT      = 128;  /* exact expand col tile */
constexpr int kExJC      = 32;   /* exact expand rank slab */
constexpr int kMmMT      = 64;   /* expand_mm MMA row tile */
constexpr int kMmNT      = 64;   /* expand_mm MMA col tile */
constexpr int kMmJC      = 32;   /* expand_mm MMA rank slab (2 x m16n8k16) */
constexpr int kZMax      = 16;   /* max blockIdx.z adapter-pass fanout */
constexpr int kZGrid     = 256;  /* fan out passes across z only while base grid < kZGrid */

/* Activation / output dtype tag used to instantiate LoRA kernel templates. */
enum ActTag {
    kBF16 = 0,
    kF16  = 1,
    kF32  = 2,
    kE4M3 = 3,
    kE5M2 = 4,
    kI8   = 5,
};

/* Distinct valid adapter slots (>= 0) in ascending order from a tile's slot array (-1 = base). */
BW_LORA_HD int distinct_slots(const int* s, int* out, int n) {
    int k = 0;
    for (int i = 0; i < n; ++i) {
        const int v = s[i];
        if (v < 0) continue;
        int p = 0;
        while (p < k && out[p] < v) ++p;
        if (p < k && out[p] == v) continue;
        for (int q = k; q > p; --q) out[q] = out[q - 1];
        out[p] = v;
        ++k;
    }
    return k;
}

/* Fan out a tile's distinct adapter passes across blockIdx.z when the base grid is small. */
inline int z_fan(int64_t base_grid, int64_t S, int64_t M, int64_t tile_m) {
    if (base_grid <= 0 || S <= 0 || M <= 0 || tile_m <= 0) return 1;
    int64_t z = (base_grid >= kZGrid) ? 1 : (kZGrid / base_grid);
    if (z > S)      z = S;
    if (z > kZMax)  z = kZMax;
    if (z > M)      z = M;
    if (z > tile_m) z = tile_m;
    return (z < 1) ? 1 : static_cast<int>(z);
}

/* Scale-stream group width matching libref/ref_gemm.h:grid_block. */
inline int64_t grid_block(int64_t ext, int64_t blocks) {
    if (ext <= 0) return 1;
    if (blocks <= 1) return ext;
    const int64_t lo = (ext + blocks - 1) / blocks;
    int64_t b = 1;
    while (b < lo) b <<= 1;
    return ((ext + b - 1) / b == blocks) ? b : lo;
}

/* Whether lora_shrink uses the SM120 BF16 Tensor-Core MMA path (exact on BF16/E4M3/E5M2/I8
 * inputs when scale group is whole 32-wide steps or single-group across K) vs the exact FP32
 * scalar warp-per-rank path (F16, F32, or unaligned group < K). */
inline bool use_shrink_mma(int adt, int64_t K, int64_t group, bool has_scale) {
    if (adt == kF16 || adt == kF32) return false;
    if (adt == kBF16) return !has_scale;
    if (has_scale) {
        if (group <= 0) return false;
        if ((group % kShStep) != 0 && group < K) return false;
    }
    return true;
}

}  /* namespace bw_lora */
