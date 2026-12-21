// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 Hero422
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// SPDX-FileCopyrightText: Copyright 2026 rkcth
/* ktqi_plan_tab_test.cpp -- ktqi_plan_tab.h (the compile-time lane plans RateFrac reads) against ktqi_plan() (the
 * run-time plan, itself checked against the oracle by ktqi_plan_test.c): every fractional / sub-1 rate (m even 2..126,
 * m % 16 != 0), every lane, both runs, every field the kernels read (woff, shift, off, xr), and zero rows at integer
 * m. The table is a constexpr object here, so this also proves it fits the compiler's constant-evaluation budget.
 * And RateFrac's JOIN (the byte-sum GEMV at KA 1..3, m 18..62): for every lane run 0's words are its first word and one of
 * run 1's two -- de1 - de0 is 0 or 1, and run 0's second word (de0) is run 1's first when they differ, its second when not. */
#include "ktqi_plan.h"
#include "ktqi_plan_tab.h"
#include <stdio.h>

static constexpr ktqi_pt::Tab kTab = ktqi_pt::build();

int main() {
    long bad = 0, n = 0;
    for (int m = 2; m <= 126; m += 2) {
        for (int lane = 0; lane < 32; ++lane) {
            const uint32_t* e = kTab.e[m / 2][lane];
            if (m % 16 == 0) { bad += (e[0] | e[1] | e[2] | e[3]) != 0; continue; }
            KtqiPlan P;
            ktqi_plan(&P, lane, m / 16, ktqi_mask_n(m % 16));
            for (int r = 0; r < 2; ++r) {
                const uint32_t w = e[2 * r], o = e[2 * r + 1];
                bad += (w >> 24) != P.shift[r];
                for (int x = 0; x < 3; ++x) bad += (int)((w >> (8 * x)) & 0xFF) != P.woff[r][x];
                for (int i = 0; i < 4; ++i) {
                    bad += ((o >> (8 * i)) & 0xFF) != P.off[r][i];
                    const uint32_t xr = m < 16 ? (kTab.xr[m / 2][lane][2 * r + (i >> 1)] >> (16 * (i & 1))) & 0xFFFF : 0;
                    bad += xr != P.xr[r][i];
                    ++n;
                }
            }
        }
    }
    long jbad = 0, jn = 0;
    for (int m = 18; m < 64; m += 2) {
        if (m % 16 == 0) continue;
        for (int lane = 0; lane < 32; ++lane, ++jn) {
            const uint32_t* e = kTab.e[m / 2][lane];
            const int de0 = (int)((e[0] >> 16) & 0xFF), de1 = (int)((e[2] >> 16) & 0xFF);
            const int r1w0 = (int)((e[2] >> 8) & 0xFF), r1w1 = de1;   /* run 1's two words (de1 - 1 mod WORDS, de1) */
            jbad += !(de1 == de0 || de1 == de0 + 1);
            jbad += (de1 != de0 ? r1w0 : r1w1) != de0;
        }
    }
    /* NW=2 reach for m < 86 (covers K5.125/5.25 at m=82,84), MODE=2 off[1..2] <= 16, and JOIN3 (m=86..126). */
    long j3bad = 0, j3n = 0, m2bad = 0, nw2bad = 0, k5bad = 0;
    for (int m = 2; m <= 84; m += 2) {
        if (m % 16 == 0) continue;
        for (int lane = 0; lane < 32; ++lane) {
            const uint32_t* e = kTab.e[m / 2][lane];
            for (int r = 0; r < 2; ++r)
                for (int i = 0; i < 4; ++i)
                    nw2bad += ((e[2 * r + 1] >> (8 * i)) & 0xFFu) > 16u;
        }
    }
    for (int m = 86; m <= 126; m += 2) {
        if (m % 16 == 0) continue;
        const int words = m / 2;
        for (int lane = 0; lane < 32; ++lane, ++j3n) {
            const uint32_t* e = kTab.e[m / 2][lane];
            const int de0 = (int)((e[0] >> 16) & 0xFF), de1 = (int)((e[2] >> 16) & 0xFF);
            const int r1w0 = (int)(e[2] & 0xFF), r1w1 = (int)((e[2] >> 8) & 0xFF);
            const int diff = de1 - de0;
            j3bad += !(diff == 1 || diff == 2) || de0 < 0 || de1 >= words;
            j3bad += (diff == 1 ? r1w1 : r1w0) != de0;
            for (int r = 0; r < 2; ++r) {
                const uint32_t o = e[2 * r + 1];
                m2bad += ((o >> 8) & 0xFFu) > 16u;
                m2bad += ((o >> 16) & 0xFFu) > 16u;
            }
        }
    }
    /* Integer K4/K5 3-load word sharing invariant (Plan<BITS>: woff[0][1] == woff[1][0] for all 32 lanes). */
    for (int bits = 4; bits <= 5; ++bits) {
        const int words = 8 * bits;
        for (int lane = 0; lane < 32; ++lane) {
            const int nn = lane & 15, h = lane >> 4;
            const int base = 32 * (nn & 7) + 4 * (nn >> 3) + 16 * h;
            const int de0 = ((base + 4) * bits - 1) >> 5;
            const int de1 = ((base + 12) * bits - 1) >> 5;
            const int r1w0 = (de1 - 1) + (((de1 - 1) >> 31) & words);
            k5bad += (de0 != r1w0);
        }
    }
    const long tot_bad = bad + jbad + j3bad + m2bad + nw2bad + k5bad;
    printf("ktqi plan table: %ld lane-positions over 56 rates vs ktqi_plan(), %ld diff; "
           "JOIN %ld/%ld bad; JOIN3 %ld/%ld bad; MODE2-ubfe %ld bad; NW2(<86) %ld bad; K4/K5-share %ld bad\n"
           "PLAN TAB %s\n",
           n, bad, jn, jbad, j3n, j3bad, m2bad, nw2bad, k5bad, tot_bad ? "FAIL" : "PASS");
    return tot_bad != 0;
}
