/* sample_topk_filter_test -- the filtered top-k select's decisions, on the host.
 *
 * libgeneric's filtered_topk_sort (gen_sample_stages_f32.hip, RADIANCE_SAMPLE_TOPK_FILTER=1) must
 * return the radix path's set: the k largest words fkey(logit) << 32 | ~id. Its kernel runs only on
 * a card (gen_sample_topk_filter_ab holds its bytes there, old against new and both against the
 * oracle); this replays its decisions -- coarse bins, buffer capacity, whole-group, id-select and
 * refine exits -- in a host model (sample_topk_filter_cases.h) over the same adversarial rows, and
 * shows the rows reach every exit, so the card run exercises each. */
#include "rad_test.h"

#include "sample_topk_filter_cases.h"

#include <cstdio>
#include <string>
#include <vector>

using namespace topk_filter;

namespace {

/* The vocabulary shapes the RDNA4 engine samples: Inkling's 248320 whole, and a TP=2 shard. */
const uint32_t kVocab[] = { 248320, 124160 };
const uint32_t kKs[]    = { 2, 5, 20, 64, 1024, 2048, 3000, 4096 };

int g_exits[X_N];

int one(uint32_t n, int pat, uint32_t k, uint64_t seed) {
    std::vector<float> row(n);
    fill(row, pat, seed, k);
    const std::vector<uint64_t> want = oracle_words(row.data(), n, k);
    int ex = -1, rounds = 0;
    const std::vector<uint64_t> got = model_words(row.data(), n, k, &ex, &rounds);
    if (got != want) {
        std::fprintf(stderr, "  model differs: n=%u %s k=%u exit=%s rounds=%d (%zu vs %zu words)\n",
                     n, pattern_name(pat), k, exit_name(ex), rounds, got.size(), want.size());
    }
    CHECK(got == want);
    if (ex >= 0 && ex < X_N) ++g_exits[ex];
    return ex;
}

}  // namespace

TEST(filtered_model_matches_oracle) {
    for (uint32_t n : kVocab)
        for (int p = 0; p < P_COUNT; ++p)
            for (uint32_t k : kKs) {
                if (n != kVocab[0] && k >= 2048) continue;
                one(n, p, k, 0x51ed270b9e3779b9ull ^ (uint64_t)(p * 131 + k));
            }
    /* Every exit the kernel has is reached by these rows, so the card A/B runs each one. */
    for (int x = 0; x < X_N; ++x) {
        std::printf("  exit %-10s %d rows\n", exit_name(x), g_exits[x]);
    }
    for (int x = 0; x < X_N; ++x) CHECK(g_exits[x] > 0);
    CHECK_EQ(scan_faults(), 0L);
}

/* The id buffer's capacity edge: a k-th coarse bin of exactly 8192 - 2k ids is buffered at the
 * 11-bit pass; one more id sends the row to the 22-bit pass. 6144 / 6145 at k = 1024. */
TEST(filtered_model_capacity_edge) {
    for (uint32_t k : { 20u, 1024u, 2048u, 3000u }) {
        CHECK_EQ(one(248320, P_CAP_EQ, k, 11), (int)X_BUFFER0);
        const int ex = one(248320, P_CAP_PLUS1, k, 12);
        CHECK(ex == X_BUFFER1 || ex == X_WHOLE1);
    }
    CHECK_EQ(scan_faults(), 0L);
}

/* A vocabulary narrower than the candidate width (k clamps to n_vocab, the kernel's rule) and odd
 * sizes. */
TEST(filtered_model_small_vocab) {
    for (uint32_t n : { 3u, 64u, 1000u, 1023u, 4095u })
        for (int p = 0; p < P_COUNT; ++p)
            for (uint32_t k : { 2u, 5u, 1000u, 4096u }) {
                const uint32_t kk = std::min(k, n);
                if (kk < 2) continue;
                one(n, p, kk, 0x77ull + n + (uint64_t)p * 7 + k);
            }
    CHECK_EQ(scan_faults(), 0L);
}

/* The last-bits refine and the overlapping final digit: rows of a few hundred values that differ
 * only in the low key bits and in the id, so the refine runs down to bit 0 of the word. */
TEST(filtered_model_refine_to_the_last_bit) {
    for (uint32_t k : { 2u, 3u, 7u, 100u, 1000u }) {
        const uint32_t n = 4096;
        std::vector<float> row(n);
        Rng rng(k * 977u + 1);
        for (uint32_t i = 0; i < n; ++i) row[i] = bits_f(0x3f800000u + (rng.bits() & 3u));
        const std::vector<uint64_t> want = oracle_words(row.data(), n, k);
        int ex = -1, rounds = 0;
        CHECK(model_words(row.data(), n, k, &ex, &rounds) == want);
        CHECK(ex == X_BUFFER0 || ex == X_BUFFER1 || ex == X_BUFFER2 || ex == X_WHOLE0 ||
              ex == X_WHOLE1 || ex == X_WHOLE2);
    }
}

RAD_TEST_MAIN()
