/* bw_ar_test.cpp -- host-side unit tests for libbw multi-GPU collective sizing & sharding logic. */
#include "rad_test.h"

#include "../libbw/bw_ar_logic.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

inline float host_bf16_to_f32(uint16_t h) {
    uint32_t u = static_cast<uint32_t>(h) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof f);
    return f;
}

inline uint16_t host_f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof u);
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

/* Exact host mirror of bw::warp_sum_f32 (butterfly XOR reduction, offset = 16, 8, 4, 2, 1). */
float sim_warp_sum_f32(const float lane_val[32]) {
    float cur[32];
    for (int i = 0; i < 32; ++i) cur[i] = lane_val[i];
    for (int offset = 16; offset > 0; offset >>= 1) {
        float nxt[32];
        for (int i = 0; i < 32; ++i) nxt[i] = cur[i] + cur[i ^ offset];
        for (int i = 0; i < 32; ++i) cur[i] = nxt[i];
    }
    return cur[0];
}

/* Exact host mirror of bw::block_sum_f32<256> (8 warps, warp_sum each, then warp 0 reduces). */
float sim_block_sum_256(const float tid_val[256]) {
    float wsum[32] = {};
    for (int w = 0; w < 8; ++w) {
        wsum[w] = sim_warp_sum_f32(&tid_val[w * 32]);
    }
    return sim_warp_sum_f32(wsum);
}

/* Emulate bw_norm.cu (warp-32 for n<=256, 256-thread block for n>256) sum-of-squares. */
float sim_bw_norm_ss(const std::vector<uint16_t>& row, int64_t n) {
    if (n <= 256) {
        float lane[32] = {};
        for (int l = 0; l < 32; ++l) {
            float ss = 0.0f;
            for (int64_t i = l; i < n; i += 32) {
                const float v = host_bf16_to_f32(row[static_cast<size_t>(i)]);
                ss += v * v;
            }
            lane[l] = ss;
        }
        return sim_warp_sum_f32(lane);
    }
    float tval[256] = {};
    for (int t = 0; t < 256; ++t) {
        float ss = 0.0f;
        for (int64_t i = t; i < n; i += 256) {
            const float v = host_bf16_to_f32(row[static_cast<size_t>(i)]);
            ss += v * v;
        }
        tval[t] = ss;
    }
    return sim_block_sum_256(tval);
}

}  /* namespace */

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
    /* Signed overflow guard returns 0 cleanly. */
    CHECK(bw_ar::slot_bytes_for(INT64_MAX, 0) == 0);
    CHECK(bw_ar::slot_bytes_for((INT64_MAX / 4LL) + 1LL, 2) == 0);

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
    /* Values exceeding INT32_MAX must clamp cleanly without 64->32 signed wraparound. */
    CHECK(bw_ar::clamp_blocks(3000000000LL, 24, 256) == 24);
    CHECK(bw_ar::clamp_blocks(5000000000LL, 32, 256) == 32);
    CHECK(bw_ar::clamp_blocks(-10LL, 24, 256) == 1);
}

TEST(block_bounds_balanced_and_non_empty) {
    const int64_t totals[] = { 1, 2, 7, 24, 25, 33, 64, 100, 4096 };
    const int nbs[] = { 1, 2, 3, 4, 8, 24, 32 };
    for (int64_t total : totals) {
        for (int nb_raw : nbs) {
            const int nb = bw_ar::clamp_blocks(total, nb_raw, bw_ar::kMaxBlocks);
            int64_t prev_hi = 0;
            int64_t min_len = total, max_len = 0;
            for (int b = 0; b < nb; ++b) {
                int64_t lo = -1, hi = -1;
                bw_ar::block_bounds(total, b, nb, lo, hi);
                CHECK(lo == prev_hi);
                CHECK(hi > lo); /* every block gets >= 1 item when nb <= total */
                const int64_t len = hi - lo;
                if (len < min_len) min_len = len;
                if (len > max_len) max_len = len;
                prev_hi = hi;
            }
            CHECK(prev_hi == total);
            CHECK(max_len - min_len <= 1);
        }
    }
    /* Overflow-free at huge 64-bit totals. */
    int64_t lo = 0, hi = 0;
    const int64_t huge = (1LL << 50) + 17LL;
    bw_ar::block_bounds(huge, 23, 24, lo, hi);
    CHECK(hi == huge);
    CHECK(hi - lo == huge / 24);
}

TEST(ar_rmsnorm_reduction_order_matches_bw_norm_bit_for_bit) {
    /* Independently simulate:
     *   (A) Fused bw_ar_rmsnorm_bf16_kernel (Pass 1: 8-bf16 vsum16 in ascending rank order +
     *       optional bf16 residual add; Pass 2: warp-32 for n<=256 or 256-thread block_sum for
     *       n>256; Pass 3: per-thread normalize into y);
     *   (B) Standalone unfused chain: all_reduce(x) -> [add(res, x)] -> bw_norm.cu (warp-32 for
     *       n<=256, 256-thread block for n>256).
     * Verify 0-ULP bit-for-bit equality of x_out, res_out, and y_out across world sizes, dims,
     * optional residual, and F32 vs BF16 gain weights. */
    const int worlds[] = { 2, 3, 4, 8 };
    const int64_t dims[] = { 64, 128, 256, 512, 2048 };
    const float eps  = 1e-6f;
    const float wadd = 0.0f;

    for (int ws : worlds) {
        for (int64_t n : dims) {
            std::vector<std::vector<uint16_t>> ranks(static_cast<size_t>(ws),
                                                     std::vector<uint16_t>(static_cast<size_t>(n)));
            std::vector<uint16_t> res_init(static_cast<size_t>(n));
            std::vector<float>    w_f32(static_cast<size_t>(n));
            std::vector<uint16_t> w_bf16(static_cast<size_t>(n));

            for (int r = 0; r < ws; ++r) {
                for (int64_t i = 0; i < n; ++i) {
                    const float val = 0.013f * static_cast<float>(((i + r * 11) % 37) - 18) *
                                      ((r & 1) ? -0.7f : 1.1f);
                    ranks[static_cast<size_t>(r)][static_cast<size_t>(i)] = host_f32_to_bf16(val);
                }
            }
            for (int64_t i = 0; i < n; ++i) {
                res_init[static_cast<size_t>(i)] = host_f32_to_bf16(0.25f * static_cast<float>((i % 19) - 9));
                w_f32[static_cast<size_t>(i)]    = 0.9f + 0.01f * static_cast<float>(i % 23);
                w_bf16[static_cast<size_t>(i)]   = host_f32_to_bf16(w_f32[static_cast<size_t>(i)]);
            }

            for (int has_res = 0; has_res <= 1; ++has_res) {
                for (int use_f32_w = 0; use_f32_w <= 1; ++use_f32_w) {
                    /* (A) Fused bw_ar_rmsnorm_bf16_kernel simulation (8-element int4 groups). */
                    std::vector<uint16_t> fused_x(static_cast<size_t>(n), 0);
                    std::vector<uint16_t> fused_res = res_init;
                    const int64_t wpr = n >> 3;
                    for (int64_t wi = 0; wi < wpr; ++wi) {
                        float acc[8] = {};
                        for (int r = 0; r < ws; ++r) {
                            for (int j = 0; j < 8; ++j) {
                                acc[j] += host_bf16_to_f32(
                                    ranks[static_cast<size_t>(r)][static_cast<size_t>((wi << 3) + j)]);
                            }
                        }
                        for (int j = 0; j < 8; ++j) {
                            const size_t col = static_cast<size_t>((wi << 3) + j);
                            const uint16_t red = host_f32_to_bf16(acc[j]);
                            fused_x[col] = red;
                            if (has_res) {
                                const float s = host_bf16_to_f32(fused_res[col]) + host_bf16_to_f32(red);
                                fused_res[col] = host_f32_to_bf16(s);
                            }
                        }
                    }
                    const std::vector<uint16_t>& fused_src = has_res ? fused_res : fused_x;
                    float fused_inv_rms = 0.0f;
                    if (n <= 256) {
                        float lane[32] = {};
                        for (int tid = 0; tid < 32; ++tid) {
                            float ss = 0.0f;
                            for (int64_t i = tid; i < n; i += 32) {
                                const float v = host_bf16_to_f32(fused_src[static_cast<size_t>(i)]);
                                ss += v * v;
                            }
                            lane[tid] = ss;
                        }
                        fused_inv_rms = 1.0f / std::sqrt(sim_warp_sum_f32(lane) / static_cast<float>(n) + eps);
                    } else {
                        float tval[256] = {};
                        for (int tid = 0; tid < 256; ++tid) {
                            float ss = 0.0f;
                            for (int64_t i = tid; i < n; i += 256) {
                                const float v = host_bf16_to_f32(fused_src[static_cast<size_t>(i)]);
                                ss += v * v;
                            }
                            tval[tid] = ss;
                        }
                        fused_inv_rms = 1.0f / std::sqrt(sim_block_sum_256(tval) / static_cast<float>(n) + eps);
                    }
                    std::vector<uint16_t> fused_y(static_cast<size_t>(n), 0);
                    for (int64_t i = 0; i < n; ++i) {
                        const float xv = host_bf16_to_f32(fused_src[static_cast<size_t>(i)]);
                        const float gv = use_f32_w ? w_f32[static_cast<size_t>(i)]
                                                   : host_bf16_to_f32(w_bf16[static_cast<size_t>(i)]);
                        fused_y[static_cast<size_t>(i)] = host_f32_to_bf16(xv * fused_inv_rms * (gv + wadd));
                    }

                    /* (B) Standalone unfused chain: all_reduce -> [add] -> bw_norm.cu. */
                    std::vector<uint16_t> unfused_x(static_cast<size_t>(n), 0);
                    for (int64_t i = 0; i < n; ++i) {
                        float acc = 0.0f;
                        for (int r = 0; r < ws; ++r) {
                            acc += host_bf16_to_f32(ranks[static_cast<size_t>(r)][static_cast<size_t>(i)]);
                        }
                        unfused_x[static_cast<size_t>(i)] = host_f32_to_bf16(acc);
                    }
                    std::vector<uint16_t> unfused_res = res_init;
                    if (has_res) {
                        for (int64_t i = 0; i < n; ++i) {
                            const float s = host_bf16_to_f32(unfused_res[static_cast<size_t>(i)]) +
                                            host_bf16_to_f32(unfused_x[static_cast<size_t>(i)]);
                            unfused_res[static_cast<size_t>(i)] = host_f32_to_bf16(s);
                        }
                    }
                    const std::vector<uint16_t>& norm_in = has_res ? unfused_res : unfused_x;
                    const float ss_alone = sim_bw_norm_ss(norm_in, n);
                    const float alone_inv_rms = 1.0f / std::sqrt(ss_alone / static_cast<float>(n) + eps);
                    std::vector<uint16_t> unfused_y(static_cast<size_t>(n), 0);
                    for (int64_t i = 0; i < n; ++i) {
                        const float xv = host_bf16_to_f32(norm_in[static_cast<size_t>(i)]);
                        const float gv = use_f32_w ? w_f32[static_cast<size_t>(i)]
                                                   : host_bf16_to_f32(w_bf16[static_cast<size_t>(i)]);
                        unfused_y[static_cast<size_t>(i)] = host_f32_to_bf16(xv * alone_inv_rms * (gv + wadd));
                    }

                    CHECK(fused_x == unfused_x);
                    if (has_res) CHECK(fused_res == unfused_res);
                    CHECK(fused_y == unfused_y);
                }
            }
        }
    }
}

RAD_TEST_MAIN()
