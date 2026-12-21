/* bw_ar_logic.h -- shared constants and sizing/sharding helpers for libbw collectives.
 *
 * Pure C++ (zero CUDA headers) so host unit tests and bw_ar.cu execute the exact same shard
 * partitioning, slot sizing, and grid-clamping arithmetic.
 */
#ifndef RAD_BW_AR_LOGIC_H
#define RAD_BW_AR_LOGIC_H

#include <cstdint>

#ifdef __CUDACC__
#define BW_AR_HD __host__ __device__ __forceinline__
#else
#define BW_AR_HD inline
#endif

namespace bw_ar {

constexpr int     kMaxRanks             = 8;
constexpr int     kMaxPeers             = kMaxRanks - 1;
constexpr int     kMaxBlocks            = 256;
constexpr int     kOneShotDefaultBlocks = 24;
constexpr int     kTwoShotDefaultBlocks = 32;
constexpr int     kOneShotMaxElems      = 65536;
constexpr int64_t kTwoShotMaxElems      = 268435456LL;

constexpr int64_t align16(int64_t v) {
    return (v + 15LL) & ~15LL;
}

/* Element byte size for libbw collective dtype codes:
 *   0 = bf16 (2), 1 = f16 (2), 2 = f32 (4), 3 = i32/u32 (4), 4 = i8/u8 (1). */
constexpr int dtype_esize(int dtype_code) {
    return (dtype_code == 2 || dtype_code == 3) ? 4 : (dtype_code == 4 ? 1 : 2);
}

static_assert(dtype_esize(0) == 2 && dtype_esize(1) == 2 &&
              dtype_esize(2) == 4 && dtype_esize(3) == 4 && dtype_esize(4) == 1,
              "bw_ar::dtype_esize mapping mismatch");

/* Per-slot byte capacity (16-byte aligned, minimum 16 bytes) for `max_numel` elements.
 * Returns 0 on signed overflow so callers can reject oversized allocations cleanly. */
constexpr int64_t slot_bytes_for(int64_t max_numel, int dtype_code) {
    if (max_numel <= 0) return 16LL;
    const int64_t es = static_cast<int64_t>(dtype_esize(dtype_code));
    if (max_numel > (INT64_MAX - 15LL) / es) return 0LL;
    return align16(max_numel * es);
}

/* Number of scratch slots per rank: double-buffered (parity 0/1) x source rank slots.
 * At world_size == 2 there is only 1 remote peer, so 2 slots suffice; at world_size > 2
 * each (parity, source_rank) pair gets its own slot (2 * world_size). */
constexpr int scratch_slot_count(int world_size) {
    return world_size == 2 ? 2 : 2 * world_size;
}

/* Flag array words per rank: 1 per block at world_size == 2, world_size per block at width. */
constexpr int64_t flag_word_count(int world_size, int max_blocks) {
    return static_cast<int64_t>(max_blocks) * (world_size == 2 ? 1 : world_size);
}

/* Sequence counter array words: [0, max_blocks) handshake + [max_blocks, 2*max_blocks) parity. */
constexpr int64_t seq_word_count(int max_blocks) {
    return 2LL * static_cast<int64_t>(max_blocks);
}

/* Even shard partition of `n16` 16-byte words across `world` ranks.
 * Writes `world + 1` prefix boundaries into `off[0..world]` such that:
 *   off[0] == 0, off[world] == n16, and each shard differs by at most 1 word. */
BW_AR_HD void shard_bounds(int64_t n16, int world, int64_t* off) {
    if (!off || world <= 0) return;
    off[0] = 0;
    const int64_t base = n16 / world;
    const int64_t rem  = n16 % world;
    for (int r = 0; r < world; ++r) {
        off[r + 1] = off[r] + base + (r < rem ? 1 : 0);
    }
}

/* Balanced contiguous partition of `total` items across `nb` blocks (overflow-free for int64_t).
 * When `total >= nb`, every block gets at least 1 item and sizes differ by at most 1. */
BW_AR_HD void block_bounds(int64_t total, int b, int nb, int64_t& lo, int64_t& hi) {
    if (nb <= 0 || total <= 0 || b < 0 || b >= nb) {
        lo = 0;
        hi = 0;
        return;
    }
    const int64_t base = total / nb;
    const int64_t rem  = total % nb;
    const int64_t bi   = static_cast<int64_t>(b);
    lo = bi * base + (bi < rem ? bi : rem);
    hi = lo + base + (bi < rem ? 1 : 0);
}

/* Clamp grid block count to [1, min(cap, max_blocks, work_units)] without 64->32 truncation. */
constexpr int clamp_blocks(int64_t work_units, int cap, int max_blocks) {
    int64_t lim = cap < max_blocks ? static_cast<int64_t>(cap) : static_cast<int64_t>(max_blocks);
    if (lim < 1) lim = 1;
    int64_t nb = work_units < lim ? work_units : lim;
    if (nb < 1) nb = 1;
    return static_cast<int>(nb);
}

}  /* namespace bw_ar */

#endif /* RAD_BW_AR_LOGIC_H */
