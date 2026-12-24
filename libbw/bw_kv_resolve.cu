/* bw_kv_resolve.cu -- NVIDIA Ada (sm_89) & Blackwell (sm_120) CUDA device-resident kv_resolve
 * for live host-RAM sparse-KV streaming (`--kv-resident` / `--kv-host-tokens`).
 *
 * Clean-room CUDA implementation matching libref/ref_kvstream.cpp and docs/OPS.md ("kv_resolve")
 * bit-for-bit across all 7 contract steps:
 *   1. Wrapping i32 epoch bump (`ctl[0] + 1`).
 *   2. Parallel lookup over `sel[q, 0..nsel[q])`: hits atomically stamp `slot_state[s, 0] = epoch`
 *      with single-writer heat saturation (`heat_up`, clamped at 3) and entry caching in SMEM;
 *      misses atomically claim `res[b]: -1 -> -2` and append to the bounded SMEM claim list.
 *   3. Canonical ascending miss order (bitonic sort in SMEM or scratch, or exact parallel prefix
 *      scan over `res` when claims exceed ring depth `slots`).
 *   4. Single-thread identity-first -> free-slot -> CLOCK second-chance victim selection (`heat >> 1`)
 *      from `ctl[1]`, never evicting a slot stamped by the current epoch.
 *   5. Atomic-free (thread 0) update of `res`, `slot_block`, `slot_state`, plus parallel relaxation
 *      of any unplaced claims (`-2 -> -1`) and latching `ctl[3] = 1` on ring overflow.
 *   6. Multi-warp parallel PCIe block copy from pinned zero-copy `host[miss_block[k]]` to
 *      `kv_cache[miss_slot[k]]` (3-tier alignment-safe: 4x unrolled uint4 / uint32_t / uint8_t,
 *      strictly 64-bit byte offsets for > 4 GiB host mirrors).
 *   7. Parallel rewrite of every valid `sel` entry to its ring slot (or slot 0 on overflow) plus
 *      exact `ctl[0..12]` bookkeeping.
 *
 * 100% device-resident (zero host syncs, zero driver queries in the hot path, <= 48 KiB SMEM on
 * both sm_89 and sm_120, zero stack/local spills, CUDA-Graph recordable).
 */
#include "bw_common.cuh"

#include <climits>
#include <cstdint>

namespace {

constexpr int kThreads     = 1024;
constexpr int kWarps       = kThreads / 32;
/* Architectural 48 KiB SMEM floor guaranteed on sm_89 & sm_120 without cudaFuncSetAttribute.
 * Static SMEM is < 256 B; 12000 * 4 = 48000 B leaves > 896 B headroom under 49152 B. */
constexpr int kDynRoomInts = 12000;
constexpr int kClaimMaxCap = 8192;   /* largest power of two <= kDynRoomInts */
/* Cap ring depth at 2^29 so next_pow2(slots) <= 2^29 fits without signed/unsigned shift overflow. */
constexpr int64_t kMaxSlots = (1LL << 29);

static inline int64_t bw_kv_pow2ceil(int64_t n) {
    int64_t p = 1;
    while (p < n && p < kMaxSlots) p <<= 1;
    return p;
}

__device__ __forceinline__ int32_t bw_kv_heat_up(int32_t h) {
    return h < 0 ? 1 : (h < 3 ? h + 1 : 3);
}

__device__ __forceinline__ int32_t bw_kv_heat_down(int32_t h) {
    return h > 0 ? (h >> 1) : 0;
}

/* In-place bitonic sort of `n` distinct claim IDs ascending, padded to next power of 2 with INT32_MAX.
 * Uses uint32_t indices so `k <<= 1` and `n2 <<= 1` never trigger signed overflow for n <= 2^29. */
__device__ __forceinline__ void bw_kv_sort_claims(int32_t* list, int n, int tid) {
    const uint32_t nu = static_cast<uint32_t>(n);
    uint32_t n2 = 1u;
    while (n2 < nu) n2 <<= 1;
    for (uint32_t i = nu + static_cast<uint32_t>(tid); i < n2; i += static_cast<uint32_t>(kThreads)) {
        list[i] = INT32_MAX;
    }
    __syncthreads();
    for (uint32_t k = 2u; k <= n2; k <<= 1) {
        for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
            for (uint32_t i = static_cast<uint32_t>(tid); i < n2; i += static_cast<uint32_t>(kThreads)) {
                const uint32_t ixj = i ^ j;
                if (ixj > i) {
                    const int32_t a = list[i];
                    const int32_t b = list[ixj];
                    const bool up = (i & k) == 0u;
                    if (up ? (a > b) : (a < b)) {
                        list[i]   = b;
                        list[ixj] = a;
                    }
                }
            }
            __syncthreads();
        }
    }
}

__global__ __launch_bounds__(kThreads, 1) void bw_kv_resolve_kernel(
    int32_t* __restrict__ sel, const int32_t* __restrict__ nsel,
    int32_t* __restrict__ res, int32_t* __restrict__ slot_block,
    int32_t* __restrict__ slot_state, int32_t* __restrict__ ctl,
    const uint8_t* __restrict__ host, uint8_t* __restrict__ cache,
    int32_t* __restrict__ miss_block, int32_t* __restrict__ miss_slot,
    int M, int blocks, int slots, int pitch, int bbytes, int sst_ld, int cap, int ecache) {

    __shared__ int32_t  s_epoch, s_nmiss, s_distinct, s_placed, s_overflow, s_claims, s_used;
    __shared__ int32_t  s_free, s_wc;
    __shared__ uint64_t s_lookups;
    __shared__ int32_t  s_warp[kWarps];

    extern __shared__ int32_t s_dyn[];
    int32_t* const s_list = s_dyn;
    int32_t* const s_ent  = s_dyn + cap;

    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wid  = tid >> 5;

    /* ---- 1. Epoch bump (wrapping unsigned arithmetic) ---- */
    if (tid == 0) {
        s_epoch    = static_cast<int32_t>(static_cast<uint32_t>(ctl[0]) + 1u);
        s_lookups  = 0u;
        s_claims   = 0;
        s_used     = 0;
        s_distinct = 0;
        s_nmiss    = 0;
        s_placed   = 0;
        s_overflow = 0;
        s_free     = 0;
        s_wc       = 0;
        ctl[2]     = 0;
    }
    __syncthreads();
    const int32_t epoch = s_epoch;

    /* ---- 2. Parallel lookup, hit stamping, and atomic miss claim ---- */
    uint64_t lookups = 0u;
    for (int q = 0; q < M; ++q) {
        int n = nsel[q];
        if (n < 0) n = 0;
        if (n > pitch) n = pitch;
        lookups += static_cast<uint64_t>(n);
        for (int i = tid; i < n; i += kThreads) {
            const int64_t e = static_cast<int64_t>(q) * pitch + i;
            const int32_t b = sel[e];
            if (static_cast<uint32_t>(b) >= static_cast<uint32_t>(blocks)) continue;
            const int32_t s = res[b];
            const bool valid_hit = (s >= 0 && s < slots);
            if (ecache > 0) s_ent[e] = valid_hit ? s : -1;
            if (valid_hit) {
                const int64_t st_idx = static_cast<int64_t>(s) * sst_ld;
                if (atomicExch(&slot_state[st_idx], epoch) != epoch) {
                    slot_state[st_idx + 1] = bw_kv_heat_up(slot_state[st_idx + 1]);
                }
            } else if (s == -1) {
                if (atomicCAS(&res[b], -1, -2) == -1) {
                    const int k = atomicAdd(&s_claims, 1);
                    if (k < cap) s_list[k] = b;
                }
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        s_lookups  = lookups;
        s_distinct = s_claims;
    }
    __syncthreads();

    /* ---- 3. Canonical ascending miss order ---- */
    const int claims = s_distinct;
    const int want   = (claims < slots) ? claims : slots;
    if (claims > 0) {
        if (claims <= cap) {
            bw_kv_sort_claims(s_list, claims, tid);
            for (int i = tid; i < want; i += kThreads) miss_block[i] = s_list[i];
        } else if (claims <= slots) {
            /* Wide launch exceeding SMEM claim cap: gather distinct claims into scratch & sort. */
            if (tid == 0) s_wc = 0;
            __syncthreads();
            for (int q = 0; q < M; ++q) {
                int n = nsel[q];
                if (n < 0) n = 0;
                if (n > pitch) n = pitch;
                for (int i = tid; i < n; i += kThreads) {
                    const int32_t b = sel[static_cast<int64_t>(q) * pitch + i];
                    if (static_cast<uint32_t>(b) >= static_cast<uint32_t>(blocks)) continue;
                    if (atomicCAS(&res[b], -2, -3) == -2) {
                        const int k = atomicAdd(&s_wc, 1);
                        if (k < slots) miss_block[k] = b;
                    }
                }
            }
            __syncthreads();
            const int gathered = (s_wc < slots) ? s_wc : slots;
            for (int i = tid; i < gathered; i += kThreads) {
                res[miss_block[i]] = -2;
            }
            __syncthreads();
            bw_kv_sort_claims(miss_block, claims, tid);
        } else {
            /* Overflow (`claims > slots`): scan `res[0..blocks)` in ascending order via two-level
             * warp prefix sum so the smallest `slots` claimed blocks are placed deterministically. */
            const int64_t chunk = (static_cast<int64_t>(blocks) + kThreads - 1) / kThreads;
            const int64_t lo64  = static_cast<int64_t>(tid) * chunk;
            const int lo        = (lo64 < blocks) ? static_cast<int>(lo64) : blocks;
            const int hi        = (lo64 + chunk < blocks) ? static_cast<int>(lo64 + chunk) : blocks;
            const bool vec4   = (lo < hi) && ((lo & 3) == 0) && ((hi & 3) == 0) &&
                                ((reinterpret_cast<uintptr_t>(res) & 15u) == 0u);
            int c = 0;
            if (vec4) {
                const int4* const r4 = reinterpret_cast<const int4*>(res);
                for (int i = lo >> 2; i < (hi >> 2); ++i) {
                    const int4 v = r4[i];
                    c += (v.x == -2) + (v.y == -2) + (v.z == -2) + (v.w == -2);
                }
            } else {
                for (int b = lo; b < hi; ++b) c += (res[b] == -2);
            }
            int wscan = c;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const int v = __shfl_up_sync(0xffffffffu, wscan, off);
                if (lane >= off) wscan += v;
            }
            if (lane == 31) s_warp[wid] = wscan;
            __syncthreads();
            if (wid == 0) {
                int bscan = s_warp[lane];
#pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    const int v = __shfl_up_sync(0xffffffffu, bscan, off);
                    if (lane >= off) bscan += v;
                }
                s_warp[lane] = bscan;
            }
            __syncthreads();
            const int warp_base = (wid > 0) ? s_warp[wid - 1] : 0;
            int pos = warp_base + (wscan - c);
            if (vec4) {
                const int4* const r4 = reinterpret_cast<const int4*>(res);
                for (int i = lo >> 2; i < (hi >> 2); ++i) {
                    const int4 v = r4[i];
                    if (v.x == -2 && pos < slots) miss_block[pos++] = (i << 2);
                    if (v.y == -2 && pos < slots) miss_block[pos++] = (i << 2) + 1;
                    if (v.z == -2 && pos < slots) miss_block[pos++] = (i << 2) + 2;
                    if (v.w == -2 && pos < slots) miss_block[pos++] = (i << 2) + 3;
                }
            } else {
                for (int b = lo; b < hi; ++b) {
                    if (res[b] == -2 && pos < slots) miss_block[pos++] = b;
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            s_nmiss    = want;
            s_overflow = (claims > slots) ? 1 : 0;
            s_placed   = 0;
        }
        __syncthreads();
    }

    /* ---- 3b. Parallel count of free unstamped slots ---- */
    if (claims > 0) {
        int nf = 0;
        for (int s = tid; s < slots; s += kThreads) {
            if (slot_block[s] < 0 && slot_state[static_cast<int64_t>(s) * sst_ld] != epoch) ++nf;
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) nf += __shfl_xor_sync(0xffffffffu, nf, off);
        if (lane == 0 && nf != 0) atomicAdd(&s_free, nf);
    }
    __syncthreads();

    /* ---- 4 & 5. Victim selection (identity -> free -> CLOCK) & map updates ---- */
    if (tid == 0 && claims > 0) {
        int hand = ctl[1];
        if (hand < 0 || hand >= slots) hand = 0;
        int placed    = 0;
        bool overflow = (s_overflow != 0);
        int free_left = s_free;
        const int nmiss = s_nmiss;

        for (int k = 0; k < nmiss; ++k) {
            const int32_t b = miss_block[k];
            int victim = -1;
            /* Identity slot first (never evicts, leaves CLOCK hand untouched). */
            if (b < slots) {
                const int64_t wst = static_cast<int64_t>(b) * sst_ld;
                if (slot_state[wst] != epoch && (slot_block[b] < 0 || slot_block[b] == b)) {
                    victim = b;
                }
            }
            /* Free slot scan in CLOCK hand order before evicting any resident block. */
            if (victim < 0 && free_left > 0) {
                int h = hand;
                for (int scanned = 0; scanned < slots; ++scanned) {
                    const int s = h;
                    h = (h + 1 == slots) ? 0 : (h + 1);
                    if (slot_state[static_cast<int64_t>(s) * sst_ld] == epoch) continue;
                    if (slot_block[s] >= 0) continue;
                    victim = s;
                    hand   = h;
                    break;
                }
                if (victim < 0) free_left = 0;
            }
            /* CLOCK sweep with 2-bit saturating heat counter (at most 3 * slots steps). */
            if (victim < 0) {
                const int64_t limit = 3LL * static_cast<int64_t>(slots);
                for (int64_t scanned = 0; scanned < limit; ++scanned) {
                    const int s = hand;
                    hand = (hand + 1 == slots) ? 0 : (hand + 1);
                    const int64_t sst_idx = static_cast<int64_t>(s) * sst_ld;
                    if (slot_state[sst_idx] == epoch) continue;
                    const int32_t old = slot_block[s];
                    if (old >= 0 && old < blocks && slot_state[sst_idx + 1] > 0) {
                        slot_state[sst_idx + 1] = bw_kv_heat_down(slot_state[sst_idx + 1]);
                        continue;
                    }
                    victim = s;
                    break;
                }
            }
            if (victim < 0) {
                overflow = true;
                break;
            }
            const int s = victim;
            const int32_t old = slot_block[s];
            if (old < 0 && free_left > 0) --free_left;
            if (old >= 0 && old < blocks) res[old] = -1;
            const int64_t sst_idx = static_cast<int64_t>(s) * sst_ld;
            slot_block[s]           = b;
            slot_state[sst_idx]     = epoch;
            slot_state[sst_idx + 1] = bw_kv_heat_up(slot_state[sst_idx + 1]);
            res[b]                  = s;
            miss_slot[k]            = s;
            ++placed;
        }
        ctl[1] = hand;
        ctl[2] = placed;
        if (overflow) ctl[3] = 1;
        s_placed = placed;
    }
    __syncthreads();

    /* Revert any unplaced claims (-2 -> -1) so no -2 state ever escapes the kernel. */
    if (claims > 0) {
        if (claims <= slots) {
            for (int k = s_placed + tid; k < claims; k += kThreads) {
                const int32_t b = miss_block[k];
                if (res[b] == -2) res[b] = -1;
            }
        } else {
            for (int q = 0; q < M; ++q) {
                int n = nsel[q];
                if (n < 0) n = 0;
                if (n > pitch) n = pitch;
                for (int i = tid; i < n; i += kThreads) {
                    const int32_t b = sel[static_cast<int64_t>(q) * pitch + i];
                    if (static_cast<uint32_t>(b) >= static_cast<uint32_t>(blocks)) continue;
                    if (res[b] == -2) res[b] = -1;
                }
            }
        }
    }
    __syncthreads();

    /* ---- 6. Parallel host-to-device block copies (1 warp per miss, 64-bit offsets) ---- */
    const int placed = s_placed;
    if (placed > 0) {
        const bool align16 = ((bbytes & 15) == 0) &&
                             ((reinterpret_cast<uintptr_t>(host) & 15u) == 0u) &&
                             ((reinterpret_cast<uintptr_t>(cache) & 15u) == 0u);
        const bool align4  = ((bbytes & 3) == 0) &&
                             ((reinterpret_cast<uintptr_t>(host) & 3u) == 0u) &&
                             ((reinterpret_cast<uintptr_t>(cache) & 3u) == 0u);
        if (align16) {
            const int64_t vec = static_cast<int64_t>(bbytes >> 4);
            for (int k = wid; k < placed; k += kWarps) {
                const uint4* __restrict__ const src =
                    reinterpret_cast<const uint4*>(host) +
                    static_cast<int64_t>(miss_block[k]) * vec;
                uint4* __restrict__ const dst =
                    reinterpret_cast<uint4*>(cache) +
                    static_cast<int64_t>(miss_slot[k]) * vec;
                int64_t i = lane;
                for (; i + 96 < vec; i += 128) {
                    const uint4 a = src[i];
                    const uint4 b = src[i + 32];
                    const uint4 c = src[i + 64];
                    const uint4 d = src[i + 96];
                    dst[i]      = a;
                    dst[i + 32] = b;
                    dst[i + 64] = c;
                    dst[i + 96] = d;
                }
                for (; i < vec; i += 32) dst[i] = src[i];
            }
        } else if (align4) {
            const int64_t n32 = static_cast<int64_t>(bbytes >> 2);
            for (int k = wid; k < placed; k += kWarps) {
                const uint32_t* __restrict__ const src =
                    reinterpret_cast<const uint32_t*>(host) +
                    static_cast<int64_t>(miss_block[k]) * n32;
                uint32_t* __restrict__ const dst =
                    reinterpret_cast<uint32_t*>(cache) +
                    static_cast<int64_t>(miss_slot[k]) * n32;
                for (int64_t i = lane; i < n32; i += 32) dst[i] = src[i];
            }
        } else {
            const int64_t nb = static_cast<int64_t>(bbytes);
            for (int k = wid; k < placed; k += kWarps) {
                const uint8_t* __restrict__ const src =
                    host + static_cast<int64_t>(miss_block[k]) * nb;
                uint8_t* __restrict__ const dst =
                    cache + static_cast<int64_t>(miss_slot[k]) * nb;
                for (int64_t i = lane; i < nb; i += 32) dst[i] = src[i];
            }
        }
    }

    /* ---- 7. Parallel rewrite of `sel` entries from logical block IDs -> ring slots ---- */
    for (int q = 0; q < M; ++q) {
        int n = nsel[q];
        if (n < 0) n = 0;
        if (n > pitch) n = pitch;
        for (int i = tid; i < n; i += kThreads) {
            const int64_t e = static_cast<int64_t>(q) * pitch + i;
            const int32_t b = sel[e];
            if (static_cast<uint32_t>(b) >= static_cast<uint32_t>(blocks)) continue;
            int32_t s = (ecache > 0) ? s_ent[e] : -1;
            if (s < 0) s = res[b];
            sel[e] = (s >= 0 && s < slots) ? s : 0;
        }
    }

    /* ---- Bookkeeping: count slots stamped with `epoch` directly (bit-exact with libref even
     * across 2^32 wrapping epoch collisions or zeroed slot_state when ctl[0] == -1). ---- */
    int32_t my_used = 0;
    for (int s = tid; s < slots; s += kThreads) {
        if (slot_state[static_cast<int64_t>(s) * sst_ld] == epoch) ++my_used;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) my_used += __shfl_xor_sync(0xffffffffu, my_used, off);
    if (lane == 0) s_warp[wid] = my_used;
    __syncthreads();
    if (wid == 0) {
        int32_t bu = s_warp[lane];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) bu += __shfl_xor_sync(0xffffffffu, bu, off);
        if (lane == 0) s_used = bu;
    }
    __syncthreads();

    if (tid == 0) {
        const int64_t uni64 = static_cast<int64_t>(s_used) + static_cast<int64_t>(s_distinct) -
                              static_cast<int64_t>(placed);
        const int32_t uni   = (uni64 > INT32_MAX) ? INT32_MAX : static_cast<int32_t>(uni64);
        if (uni > ctl[10]) ctl[10] = uni;
        if (placed > ctl[11]) ctl[11] = placed;
        if (s_distinct > ctl[12]) ctl[12] = s_distinct;
        uint64_t* const ctr = reinterpret_cast<uint64_t*>(ctl + 4);
        ctr[0] += static_cast<uint64_t>(placed);
        ctr[1] += s_lookups;
        ctr[2] += 1u;
        ctl[0] = epoch;
    }
}

/* Verify that a rank >= 2 block plane has dense contiguous trailing extents totaling `bbytes`
 * and exact row byte stride `bbytes`. Size-1 inner dims may carry any stride without breaking
 * byte contiguity (e.g. MLA n_head_kv == 1 views). */
static inline int bw_kv_check_block_plane(const RadTensor* t, int64_t min_rows, int64_t bbytes) {
    if (!t || t->rank < 2 || t->rank > RAD_MAX_RANK || t->shape[0] < min_rows) return RAD_E_SHAPE;
    const int64_t eb = rad_dtype_bytes(t->dtype, 1);
    if (eb <= 0) return RAD_E_DTYPE;
    int64_t acc = 1;
    for (int d = static_cast<int>(t->rank) - 1; d >= 1; --d) {
        if (t->shape[d] <= 0) return RAD_E_SHAPE;
        if (t->shape[d] > 1 && t->stride[d] != acc) return RAD_E_STRIDE;
        if (acc > INT64_MAX / t->shape[d]) return RAD_E_SHAPE;
        acc *= t->shape[d];
    }
    if (t->stride[0] != acc) return RAD_E_STRIDE;
    if (acc > INT64_MAX / eb) return RAD_E_SHAPE;
    return (acc * eb == bbytes) ? RAD_OK : RAD_E_STRIDE;
}

}  /* namespace */

extern "C" int64_t bw_rad_kv_resolve_scratch(const RadArgs* a) {
    const int64_t slots = rad_args_geti_or(a, "slots", 0);
    if (slots <= 0 || slots > kMaxSlots) return 0;
    const int64_t nlist = bw_kv_pow2ceil(slots);
    return (nlist + slots) * static_cast<int64_t>(sizeof(int32_t));
}

extern "C" int bw_rad_kv_resolve(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 8) return RAD_E_INVAL;
    const RadTensor* se = rad_arg_in(a, 0);
    const RadTensor* ns = rad_arg_in(a, 1);
    const RadTensor* re = rad_arg_in(a, 2);
    const RadTensor* sb = rad_arg_in(a, 3);
    const RadTensor* st = rad_arg_in(a, 4);
    const RadTensor* ct = rad_arg_in(a, 5);
    const RadTensor* ho = rad_arg_in(a, 6);
    const RadTensor* ca = rad_arg_in(a, 7);
    if (!se || !ns || !re || !sb || !st || !ct || !ho || !ca) return RAD_E_INVAL;

    const RadTensor* state[] = { se, ns, re, sb, st, ct };
    for (const RadTensor* t : state) {
        if (t->dtype != RAD_I32) return RAD_E_DTYPE;
        if ((reinterpret_cast<uintptr_t>(t->data) & 3u) != 0u) return RAD_E_STRIDE;
    }

    const int64_t band           = rad_args_geti_or(a, "M", 0);
    const int64_t blocks         = rad_args_geti_or(a, "blocks", 0);
    const int64_t slots_decl     = rad_args_geti_or(a, "slots", 0);
    const int64_t declared_pitch = rad_args_geti_or(a, "sel_pitch", 0);
    const int64_t bbytes         = rad_args_geti_or(a, "block_bytes", 0);

    if (se->rank != 2 || st->rank != 2) return RAD_E_SHAPE;
    if (ns->rank != 1 || re->rank != 1 || sb->rank != 1 || ct->rank != 1) return RAD_E_SHAPE;
    const int64_t M     = se->shape[0];
    const int64_t pitch = se->stride[0];
    const int64_t slots = rad_tensor_numel(sb);

    if (M <= 0 || blocks <= 0 || slots <= 0 || slots_decl <= 0 || slots_decl > kMaxSlots ||
        slots > slots_decl || declared_pitch <= 0 || pitch <= 0 || bbytes <= 0)
        return RAD_E_SHAPE;
    if (band > 0 && M > band) return RAD_E_SHAPE;
    if (se->stride[1] != 1) return RAD_E_STRIDE;
    if (se->shape[1] < declared_pitch) return RAD_E_SHAPE;
    if (pitch != declared_pitch) return RAD_E_STRIDE;
    if (M > INT32_MAX || blocks > INT32_MAX || pitch > INT32_MAX ||
        bbytes > INT32_MAX || st->stride[0] > INT32_MAX)
        return RAD_E_SHAPE;
    if (M > INT64_MAX / pitch) return RAD_E_SHAPE;

    if (rad_tensor_numel(ns) < M || ns->stride[0] != 1) return RAD_E_SHAPE;
    if (rad_tensor_numel(re) < blocks || re->stride[0] != 1) return RAD_E_SHAPE;
    if (sb->stride[0] != 1) return RAD_E_SHAPE;
    if (st->shape[0] < slots || st->shape[1] < 2) return RAD_E_SHAPE;
    if (st->stride[1] != 1 || st->stride[0] < 2) return RAD_E_STRIDE;
    if (rad_tensor_numel(ct) < 16 || ct->stride[0] != 1) return RAD_E_SHAPE;
    if ((reinterpret_cast<uintptr_t>(ct->data) & 7u) != 0u) return RAD_E_STRIDE;

    const int hrc = bw_kv_check_block_plane(ho, blocks, bbytes);
    if (hrc != RAD_OK) return hrc;
    const int crc = bw_kv_check_block_plane(ca, slots, bbytes);
    if (crc != RAD_OK) return crc;

    const int64_t nlist = bw_kv_pow2ceil(slots);
    const int64_t need  = (nlist + slots) * static_cast<int64_t>(sizeof(int32_t));
    if (!a->scratch || a->scratch_bytes < need) return RAD_E_INVAL;
    if ((reinterpret_cast<uintptr_t>(a->scratch) & 3u) != 0u) return RAD_E_STRIDE;

    int32_t* const miss_block = static_cast<int32_t*>(a->scratch);
    int32_t* const miss_slot  = miss_block + nlist;

    const int64_t entries = M * pitch;
    int cap = 1;
    while (static_cast<int64_t>(cap) < entries && cap < kClaimMaxCap) cap <<= 1;
    const int ecache = (entries <= static_cast<int64_t>(kDynRoomInts - cap))
                           ? static_cast<int>(entries)
                           : 0;
    const size_t dyn_smem = static_cast<size_t>(cap + ecache) * sizeof(int32_t);

    bw::drain_stale_error("bw_kv_resolve");
    bw_kv_resolve_kernel<<<1, kThreads, dyn_smem, bw::to_cuda_stream(s)>>>(
        static_cast<int32_t*>(se->data),
        static_cast<const int32_t*>(ns->data),
        static_cast<int32_t*>(re->data),
        static_cast<int32_t*>(sb->data),
        static_cast<int32_t*>(st->data),
        static_cast<int32_t*>(ct->data),
        static_cast<const uint8_t*>(ho->data),
        static_cast<uint8_t*>(ca->data),
        miss_block,
        miss_slot,
        static_cast<int>(M),
        static_cast<int>(blocks),
        static_cast<int>(slots),
        static_cast<int>(pitch),
        static_cast<int>(bbytes),
        static_cast<int>(st->stride[0]),
        cap,
        ecache);
    return bw::check_cuda(cudaGetLastError());
}
