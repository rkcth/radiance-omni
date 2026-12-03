/* bw_ar_test.cpp -- host-side unit tests for libbw multi-GPU collective sizing & sharding logic. */
#include "rad_test.h"

#include "../libbw/bw_ar_logic.h"

#include <cstdint>

TEST(shard_bounds_partitions_contiguously_and_evenly) {
    const int worlds[] = { 2, 3, 4, 8 };
    const int64_t counts[] = { 0, 1, 2, 3, 7, 8, 9, 15, 16, 17, 64, 1025, 65536, 1000003 };
    for (int ws : worlds) {
        for (int64_t n16 : counts) {
            int64_t off[bw_ar::kMaxRanks + 1] = {};
            bw_ar::shard_bounds(n16, ws, off);
            CHECK(off[0] == 0);
            CHECK(off[ws] == n16);
            int64_t min_len = off[1] - off[0];
            int64_t max_len = off[1] - off[0];
            for (int r = 0; r < ws; ++r) {
                const int64_t len = off[r + 1] - off[r];
                CHECK(len >= 0);
                if (len < min_len) min_len = len;
                if (len > max_len) max_len = len;
            }
            CHECK(max_len - min_len <= 1);
        }
    }
}

TEST(slot_sizing_and_counts) {
    /* 16-byte aligned minimum slot sizing across bf16 (0), f16 (1), f32 (2). */
    CHECK(bw_ar::slot_bytes_for(1, 0) == 16);
    CHECK(bw_ar::slot_bytes_for(8, 0) == 16);
    CHECK(bw_ar::slot_bytes_for(9, 0) == 32);
    CHECK(bw_ar::slot_bytes_for(8, 1) == 16);
    CHECK(bw_ar::slot_bytes_for(4, 2) == 16);
    CHECK(bw_ar::slot_bytes_for(5, 2) == 32);
    CHECK(bw_ar::slot_bytes_for(4096 * 5120LL, 0) == 4096LL * 5120LL * 2LL);

    /* Double-buffered scratch slot counts. */
    CHECK(bw_ar::scratch_slot_count(2) == 2);
    CHECK(bw_ar::scratch_slot_count(3) == 6);
    CHECK(bw_ar::scratch_slot_count(4) == 8);
    CHECK(bw_ar::scratch_slot_count(8) == 16);

    /* Flag and sequence counter array dimensions. */
    CHECK(bw_ar::flag_word_count(2, bw_ar::kMaxBlocks) == bw_ar::kMaxBlocks);
    CHECK(bw_ar::flag_word_count(4, bw_ar::kMaxBlocks) == 4 * bw_ar::kMaxBlocks);
    CHECK(bw_ar::flag_word_count(8, bw_ar::kMaxBlocks) == 8 * bw_ar::kMaxBlocks);
    CHECK(bw_ar::seq_word_count(bw_ar::kMaxBlocks) == 2 * bw_ar::kMaxBlocks);
}

TEST(clamp_blocks_respects_bounds) {
    CHECK(bw_ar::clamp_blocks(0, 24, 256) == 1);
    CHECK(bw_ar::clamp_blocks(1, 24, 256) == 1);
    CHECK(bw_ar::clamp_blocks(10, 24, 256) == 10);
    CHECK(bw_ar::clamp_blocks(100, 24, 256) == 24);
    CHECK(bw_ar::clamp_blocks(100, 300, 256) == 100);
    CHECK(bw_ar::clamp_blocks(400, 300, 256) == 256);
    CHECK(bw_ar::clamp_blocks(500, 256, 64) == 64);
}

RAD_TEST_MAIN()
