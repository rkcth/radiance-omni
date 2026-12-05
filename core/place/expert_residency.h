/* expert_residency.h -- write-on-close hot-expert VRAM residency persistence
 * (--expert-residency-save FILE).
 *
 * When running `expert_tiered` with < 100% of routed trunk experts statically fitting in VRAM,
 * the heat engine converges over many steps onto the workload's hot experts. On a cold restart,
 * those experts would otherwise start cold in `0..K-1` / static-imatrix order and suffer PCIe
 * stream misses until heat re-discovers them.
 *
 * This module captures the exact ordered hot `(layer, expert)` VRAM residency set on graceful
 * shutdown into a tiny (~20-60 KB), versioned, SHA-256-fingerprinted, CRC32C-checksummed binary
 * file, and reloads it at startup before `Planner::plan()` runs so those exact hot experts land
 * straight in VRAM from token 0.
 *
 * Design guarantees:
 *   - Strictly write-on-close ONLY: zero serving-time disk writes, zero background threads,
 *     zero overhead when OFF (default OFF).
 *   - KV-loan-safe auto-skip at 100% residency: automatically skips writing ONLY when static
 *     placement AND live residency both hold 100% of routed experts in VRAM (so temporary KV-loan
 *     expansion to 100% during idle periods does NOT falsely skip saving a <100% static plan!).
 *   - Crash-safe atomic write: mkostemp(`<path>.tmp.XXXXXX`, 0600) -> fsync(fd) -> rename ->
 *     parent-dir fsync.
 *   - Resilient startup load: verifies ownership, header CRC32C, full model/TP/rank fingerprint,
 *     pre-allocation file-size bounds, and payload CRC32C + true EOF. Any mismatch, corruption,
 *     truncation, or out-of-range expert id degrades cleanly to a cold start (zero crash). */
#pragma once

#include "place/heat.h"
#include "place/planner.h"

#include <cstdint>
#include <string>
#include <vector>

namespace rad {

struct RankResidencyTable {
    int32_t rank = 0;
    int32_t total_routed = 0;
    /* Static Plan VRAM count (`mu.tier == Tier::VRAM`), independent of temporary KV loans.
     * -1 means unspecified (defaults to `resident_routed` for legacy/synthetic unit fixtures). */
    int32_t plan_resident_routed = -1;
    /* Live VRAM count at shutdown (`heat->tier(u) == Tier::VRAM`). */
    int32_t resident_routed = 0;
    /* Ordered: [0 .. resident_routed) are currently VRAM-resident trunk experts (hottest first),
     * followed optionally by warm non-resident trunk experts (heat > 0 or prior warm_rank >= 0). */
    std::vector<WarmExpertEntry> entries;
};

struct ExpertResidencySnapshot {
    int32_t tp_world = 1;
    std::vector<RankResidencyTable> ranks;
};

struct ExpertResidencyStats {
    int64_t ranks = 0;
    int64_t total_routed = 0;
    int64_t plan_resident_routed = 0;
    int64_t resident_routed = 0;
    int64_t entries = 0;
    int64_t bytes = 0;
    bool    skipped_all_resident = false;
};

/* Snapshot the current routed trunk-expert residency across all ranks.
 * Must be called when rank threads are stopped (or in unit tests where heat is quiescent).
 * Sets `*all_resident_out` to true ONLY when total_routed == 0 OR both static plan residency and
 * live residency are 100% in VRAM (preventing temporary KV-loan false skips). */
ExpertResidencySnapshot collect_expert_residency(const std::vector<const Plan*>& plans,
                                                 const std::vector<const HeatEngine*>& heats,
                                                 int32_t tp_world,
                                                 bool* all_resident_out = nullptr);

/* Save a residency snapshot atomically to `path`.
 * Automatically skips writing (returns RAD_OK with `out->skipped_all_resident = true`) when
 * 100% of routed experts already fit statically AND live in VRAM (or there are 0 routed experts). */
int expert_residency_save_file(const std::string& path, const std::string& identity,
                               const ExpertResidencySnapshot& snap,
                               ExpertResidencyStats* out = nullptr);

/* Load and verify a residency snapshot from `path`.
 * Never deletes `path` (unlike single-use KV cache files, a residency hint stays reusable across
 * crashes until the next clean shutdown atomically updates it). */
int expert_residency_load_file(const std::string& path, const std::string& identity,
                               ExpertResidencySnapshot* out,
                               ExpertResidencyStats* stats_out = nullptr);

}  /* namespace rad */
