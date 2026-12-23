/* SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright 2026 keptn42 */
/* ktqi_slot_table.h -- lock-free lookup, mutex-guarded insert, and rad_plugin_freed slot
 * recycling for per-(device, stream, output) device counter blocks.
 *
 * Keeps at most kSlots <= 256 live counter blocks per device in a fixed-size open-addressing table
 * (no heap allocation on the step path). Lookups on published entries take no lock and remain
 * data-race-free under C++20 atomics even while another thread calls freed() during model unload. */
#ifndef KTQI_SLOT_TABLE_H
#define KTQI_SLOT_TABLE_H

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>

template <int kSlots, int kTabSize = 2048, int kMaxEntries = 1024, int kMaxDevs = 64>
struct KtqiSlotTable {
    static constexpr int kMaskWords = (kSlots + 63) / 64;
    static_assert(kSlots > 0 && kSlots <= 256, "kSlots fits in multi-word uint64_t bitmap");
    static_assert((kTabSize & (kTabSize - 1)) == 0, "kTabSize must be a power of two");
    static_assert(kMaxEntries < kTabSize, "table must keep empty slots for probing");

    struct Ent {
        std::atomic<uintptr_t> tag{0};
        std::atomic<int> dev{0};
        std::atomic<void*> s{nullptr};
        std::atomic<const void*> k{nullptr};
        std::atomic<int> slot{0};
        std::atomic<unsigned*> p{nullptr};
    };

    struct Saved {
        uintptr_t tag;
        int dev;
        void* s;
        const void* k;
        int slot;
        unsigned* p;
    };

    std::mutex mu_;
    std::atomic<uint64_t> gen_{0};
    Ent tab_[kTabSize];
    Saved keep_[kMaxEntries]{};   /* guarded by mu_; avoids a large stack frame in freed() */
    int n_ = 0;
    uint64_t used_mask_[kMaxDevs][kMaskWords]{};

    static uintptr_t hash_tag(int dev, void* stream, const void* key) {
        const uintptr_t h = (uintptr_t)dev * 0x9E3779B97F4A7C15ull ^
                            (uintptr_t)stream ^
                            (uintptr_t)key * 0xFF51AFD7ED558CCDull;
        uintptr_t tg = h * 0xC2B2AE3D27D4EB4Full;
        tg ^= tg >> 29;
        return tg | 1u;
    }

    template <class GetBaseFn>
    unsigned* lookup_or_alloc(int dev, void* stream, const void* key,
                              size_t stride_elems, GetBaseFn get_base) {
        if (dev < 0 || dev >= kMaxDevs) return nullptr;
        const uintptr_t tg = hash_tag(dev, stream, key);

        /* Fast lock-free read path guarded by even generation counter. */
        const uint64_t g0 = gen_.load(std::memory_order_acquire);
        if ((g0 & 1u) == 0u) {
            int j = (int)(tg & (kTabSize - 1));
            for (int probe = 0; probe < kTabSize; ++probe) {
                const uintptr_t t = tab_[j].tag.load(std::memory_order_acquire);
                if (!t) break;
                if (t == tg &&
                    tab_[j].dev.load(std::memory_order_relaxed) == dev &&
                    tab_[j].s.load(std::memory_order_relaxed) == stream &&
                    tab_[j].k.load(std::memory_order_relaxed) == key) {
                    unsigned* p = tab_[j].p.load(std::memory_order_relaxed);
                    std::atomic_thread_fence(std::memory_order_seq_cst);
                    if (gen_.load(std::memory_order_acquire) == g0) return p;
                    break;
                }
                j = (j + 1) & (kTabSize - 1);
            }
        }

        std::lock_guard<std::mutex> g(mu_);
        int i = (int)(tg & (kTabSize - 1));
        for (int probe = 0; probe < kTabSize; ++probe) {
            const uintptr_t t = tab_[i].tag.load(std::memory_order_relaxed);
            if (!t) break;
            if (t == tg &&
                tab_[i].dev.load(std::memory_order_relaxed) == dev &&
                tab_[i].s.load(std::memory_order_relaxed) == stream &&
                tab_[i].k.load(std::memory_order_relaxed) == key) {
                return tab_[i].p.load(std::memory_order_relaxed);
            }
            i = (i + 1) & (kTabSize - 1);
        }
        if (n_ >= kMaxEntries) return nullptr;
        int slot = -1;
        for (int w = 0; w < kMaskWords; ++w) {
            const int rem = kSlots - w * 64;
            const uint64_t full = (rem >= 64) ? ~uint64_t(0) : ((uint64_t(1) << rem) - 1u);
            const uint64_t avail = (~used_mask_[dev][w]) & full;
            if (avail) {
                int bit = 0;
                while (((avail >> bit) & 1u) == 0u) ++bit;
                slot = w * 64 + bit;
                break;
            }
        }
        if (slot < 0) return nullptr;
        unsigned* base = get_base();
        if (!base) return nullptr;
        unsigned* ptr = base + (size_t)slot * stride_elems;
        tab_[i].dev.store(dev, std::memory_order_relaxed);
        tab_[i].s.store(stream, std::memory_order_relaxed);
        tab_[i].k.store(key, std::memory_order_relaxed);
        tab_[i].slot.store(slot, std::memory_order_relaxed);
        tab_[i].p.store(ptr, std::memory_order_relaxed);
        tab_[i].tag.store(tg, std::memory_order_release);
        used_mask_[dev][slot / 64] |= (uint64_t(1) << (slot % 64));
        ++n_;
        return ptr;
    }

    /* Drop every entry whose key falls inside [base, base + bytes) and recycle its slot.
     * Contract: rad_plugin_freed() runs only after all GPU streams using [base, base + bytes)
     * have synchronized, so recycled counter blocks are idle and reset to zero. */
    template <class DropFn>
    void freed_cb(const void* base, int64_t bytes, DropFn on_drop) {
        if (!base || bytes <= 0) return;
        const uintptr_t lo = (uintptr_t)base;
        const uintptr_t hi = lo + (uintptr_t)bytes;
        if (hi < lo) return;

        std::lock_guard<std::mutex> g(mu_);
        int n_keep = 0;
        bool dropped = false;

        for (int i = 0; i < kTabSize; ++i) {
            const uintptr_t t = tab_[i].tag.load(std::memory_order_relaxed);
            if (!t) continue;
            const void* k = tab_[i].k.load(std::memory_order_relaxed);
            const uintptr_t ka = (uintptr_t)k;
            if (ka >= lo && ka < hi) {
                on_drop(tab_[i].dev.load(std::memory_order_relaxed),
                        tab_[i].slot.load(std::memory_order_relaxed));
                dropped = true;
                continue;
            }
            if (n_keep < kMaxEntries) {
                keep_[n_keep++] = {
                    t,
                    tab_[i].dev.load(std::memory_order_relaxed),
                    tab_[i].s.load(std::memory_order_relaxed),
                    k,
                    tab_[i].slot.load(std::memory_order_relaxed),
                    tab_[i].p.load(std::memory_order_relaxed),
                };
            }
        }
        if (!dropped) return;

        /* Odd generation + seq_cst fence keep subsequent tab_ mutations ordered after gen_ becomes odd. */
        gen_.fetch_add(1u, std::memory_order_acq_rel);
        std::atomic_thread_fence(std::memory_order_seq_cst);
        for (int i = 0; i < kTabSize; ++i) tab_[i].tag.store(0u, std::memory_order_relaxed);
        for (int d = 0; d < kMaxDevs; ++d)
            for (int w = 0; w < kMaskWords; ++w) used_mask_[d][w] = 0u;
        n_ = 0;

        for (int m = 0; m < n_keep; ++m) {
            int j = (int)(keep_[m].tag & (kTabSize - 1));
            while (tab_[j].tag.load(std::memory_order_relaxed) != 0u) j = (j + 1) & (kTabSize - 1);
            tab_[j].dev.store(keep_[m].dev, std::memory_order_relaxed);
            tab_[j].s.store(keep_[m].s, std::memory_order_relaxed);
            tab_[j].k.store(keep_[m].k, std::memory_order_relaxed);
            tab_[j].slot.store(keep_[m].slot, std::memory_order_relaxed);
            tab_[j].p.store(keep_[m].p, std::memory_order_relaxed);
            tab_[j].tag.store(keep_[m].tag, std::memory_order_release);
            used_mask_[keep_[m].dev][keep_[m].slot / 64] |= (uint64_t(1) << (keep_[m].slot % 64));
            ++n_;
        }
        gen_.fetch_add(1u, std::memory_order_release);
    }

    void freed(const void* base, int64_t bytes) {
        freed_cb(base, bytes, [](int, int) {});
    }
};

#endif /* KTQI_SLOT_TABLE_H */
