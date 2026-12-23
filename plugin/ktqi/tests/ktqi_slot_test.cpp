// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* ktqi_slot_test.cpp -- host unit test for KtqiSlotTable keying and rad_plugin_freed recycling. */
#include "ktqi_slot_table.h"
#include <atomic>
#include <cstdio>
#include <cstdint>
#include <set>
#include <thread>
#include <vector>

namespace {

int FAILS = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        ++FAILS;
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
}

void test_key_isolation_and_recycling() {
    KtqiSlotTable<64, 2048, 1024> tab;
    std::vector<unsigned> pool(64 * 16, 0u);
    auto get_base = [&]() -> unsigned* { return pool.data(); };

    void* s0 = reinterpret_cast<void*>(0x1000);
    void* s1 = reinterpret_cast<void*>(0x2000);
    const void* y0 = reinterpret_cast<const void*>(0x100000);
    const void* y1 = reinterpret_cast<const void*>(0x104000);

    /* Concurrent launches on one stream write distinct outputs and need distinct counter blocks. */
    unsigned* p0 = tab.lookup_or_alloc(0, s0, y0, 16, get_base);
    unsigned* p1 = tab.lookup_or_alloc(0, s0, y1, 16, get_base);
    unsigned* p0_again = tab.lookup_or_alloc(0, s0, y0, 16, get_base);
    unsigned* p0_s1 = tab.lookup_or_alloc(0, s1, y0, 16, get_base);
    check(p0 != nullptr && p1 != nullptr && p0 != p1, "distinct outputs on one stream get distinct slots");
    check(p0_again == p0, "same (dev, stream, output) reuses slot");
    check(p0_s1 != nullptr && p0_s1 != p0, "distinct streams get distinct slots");

    /* Unrelated freed range keeps live entries intact. */
    tab.freed(reinterpret_cast<const void*>(0x900000), 4096);
    check(tab.lookup_or_alloc(0, s0, y0, 16, get_base) == p0, "unrelated freed keeps entry");

    /* Free y0 only; y1 remains live and y0's slot is recycled on next allocation. */
    tab.freed(y0, 4096);
    check(tab.lookup_or_alloc(0, s0, y1, 16, get_base) == p1, "other output survives selective freed");
    tab.freed(y1, 4096);

    /* Fill all 64 slots on device 0, confirm 65th fails, then free and recycle across 4 rounds (256 pointers). */
    for (int round = 0; round < 4; ++round) {
        const uintptr_t arena = 0x20000000ull + (uintptr_t)round * 0x1000000ull;
        std::set<unsigned*> seen;
        for (int i = 0; i < 64; ++i) {
            const void* key = reinterpret_cast<const void*>(arena + (uintptr_t)i * 4096u);
            unsigned* p = tab.lookup_or_alloc(0, s0, key, 16, get_base);
            check(p != nullptr, "slot alloc within 64 succeeds");
            seen.insert(p);
        }
        check(seen.size() == 64, "all 64 slots are distinct");
        const void* extra = reinterpret_cast<const void*>(arena + 64u * 4096u);
        check(tab.lookup_or_alloc(0, s0, extra, 16, get_base) == nullptr, "65th slot on full device returns null");
        tab.freed(reinterpret_cast<const void*>(arena), 64 * 4096);
    }

    /* Separate devices have independent 64-slot budgets. */
    unsigned* d0 = tab.lookup_or_alloc(0, s0, y0, 16, get_base);
    unsigned* d1 = tab.lookup_or_alloc(1, s0, y0, 16, get_base);
    check(d0 != nullptr && d1 != nullptr, "independent devices allocate cleanly");
}

void test_concurrent_lookup_and_freed() {
    KtqiSlotTable<64, 2048, 1024> tab;
    std::vector<unsigned> pool(64 * 16, 0u);
    auto get_base = [&]() -> unsigned* { return pool.data(); };

    void* s0 = reinterpret_cast<void*>(0x3000);
    const uintptr_t pinned_base = 0x40000000ull;
    const uintptr_t churn_base  = 0x50000000ull;

    std::vector<unsigned*> pinned(8, nullptr);
    for (int i = 0; i < 8; ++i) {
        const void* k = reinterpret_cast<const void*>(pinned_base + (uintptr_t)i * 4096u);
        pinned[(size_t)i] = tab.lookup_or_alloc(0, s0, k, 16, get_base);
        check(pinned[(size_t)i] != nullptr, "pinned slot allocates");
    }

    std::atomic<bool> stop{false};
    std::atomic<int> bad{0};
    std::vector<std::thread> readers;
    for (int t = 0; t < 4; ++t) {
        readers.emplace_back([&, t]() {
            int it = 0;
            while (!stop.load(std::memory_order_relaxed)) {
                const int idx = (t + it++) & 7;
                const void* k = reinterpret_cast<const void*>(pinned_base + (uintptr_t)idx * 4096u);
                unsigned* got = tab.lookup_or_alloc(0, s0, k, 16, get_base);
                if (got != pinned[(size_t)idx]) bad.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }

    for (int round = 0; round < 64; ++round) {
        const uintptr_t base = churn_base + (uintptr_t)round * 0x100000ull;
        for (int i = 0; i < 16; ++i) {
            const void* k = reinterpret_cast<const void*>(base + (uintptr_t)i * 4096u);
            unsigned* p = tab.lookup_or_alloc(0, s0, k, 16, get_base);
            if (!p) bad.fetch_add(1, std::memory_order_relaxed);
        }
        tab.freed(reinterpret_cast<const void*>(base), 16 * 4096);
    }

    stop.store(true, std::memory_order_relaxed);
    for (auto& th : readers) th.join();
    check(bad.load() == 0, "concurrent lock-free lookups stay consistent across freed() rebuilds");
}

void test_multi_word_256_slots() {
    KtqiSlotTable<256, 2048, 1024> tab;
    std::vector<unsigned> pool(256 * 8, 0u);
    auto get_base = [&]() -> unsigned* { return pool.data(); };
    void* s0 = reinterpret_cast<void*>(0x4000);
    const uintptr_t arena = 0x60000000ull;

    std::set<unsigned*> seen;
    for (int i = 0; i < 256; ++i) {
        const void* key = reinterpret_cast<const void*>(arena + (uintptr_t)i * 4096u);
        unsigned* p = tab.lookup_or_alloc(0, s0, key, 8, get_base);
        check(p != nullptr, "256-slot table allocates all 256 slots");
        seen.insert(p);
    }
    check(seen.size() == 256, "all 256 slots across 4 bitmap words are distinct");
    const void* extra = reinterpret_cast<const void*>(arena + 256u * 4096u);
    check(tab.lookup_or_alloc(0, s0, extra, 8, get_base) == nullptr, "257th slot returns null");

    /* Free middle range [100, 200) across bitmap word boundaries and verify reuse. */
    tab.freed(reinterpret_cast<const void*>(arena + 100u * 4096u), 100 * 4096);
    check(tab.lookup_or_alloc(0, s0, reinterpret_cast<const void*>(arena + 250u * 4096u), 8, get_base) != nullptr,
          "slot in 4th bitmap word survives selective freed");
    for (int i = 0; i < 100; ++i) {
        const void* key = reinterpret_cast<const void*>(arena + (uintptr_t)(300 + i) * 4096u);
        check(tab.lookup_or_alloc(0, s0, key, 8, get_base) != nullptr, "recycled 100 slots reallocate");
    }
    check(tab.lookup_or_alloc(0, s0, reinterpret_cast<const void*>(arena + 500u * 4096u), 8, get_base) == nullptr,
          "table full again after reallocating 100 recycled slots");
}

}  /* namespace */

int main() {
    test_key_isolation_and_recycling();
    test_concurrent_lookup_and_freed();
    test_multi_word_256_slots();
    std::fprintf(stderr, "%s: %d failure(s)\n", FAILS ? "FAIL" : "ok", FAILS);
    return FAILS ? 1 : 0;
}
