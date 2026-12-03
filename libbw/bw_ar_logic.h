/* bw_ar_logic.h -- shared constants and sizing/sharding helpers for libbw collectives.
 *
 * Pure C++ (zero CUDA headers) so host unit tests and bw_ar.cu execute the exact same shard
 * partitioning, slot sizing, and grid-clamping arithmetic.
 */
#ifndef RAD_BW_AR_LOGIC_H
#define RAD_BW_AR_LOGIC_H

#include <cstdint>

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

/* Element byte size for libbw collective dtype codes: 0 = bf16, 1 = f16, 2 = f32. */
constexpr int dtype_esize(int dtype_code) {
    return dtype_code == 2 ? 4 : 2;
}

/* Per-slot byte capacity (16-byte aligned, minimum 16 bytes) for `max_numel` elements. */
constexpr int64_t slot_bytes_for(int64_t max_numel, int dtype_code) {
    const int64_t raw = max_numel * static_cast<int64_t>(dtype_esize(dtype_code));
    return raw <= 0 ? 16LL : align16(raw);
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
inline void shard_bounds(int64_t n16, int world, int64_t* off) {
    if (!off || world <= 0) return;
    off[0] = 0;
    const int64_t base = n16 / world;
    const int64_t rem  = n16 % world;
    for (int r = 0; r < world; ++r) {
        off[r + 1] = off[r] + base + (r < rem ? 1 : 0);
    }
}

/* Clamp grid block count to [1, min(cap, max_blocks, work_units)]. */
constexpr int clamp_blocks(int work_units, int cap, int max_blocks) {
    int nb = work_units < cap ? work_units : cap;
    if (nb > max_blocks) nb = max_blocks;
    if (nb < 1) nb = 1;
    return nb;
}

}  /* namespace bw_ar */

#endif /* RAD_BW_AR_LOGIC_H */
