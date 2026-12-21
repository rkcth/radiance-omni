/* SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
 * SPDX-FileCopyrightText: Copyright 2026 Hero422
 * SPDX-FileCopyrightText: Copyright 2026 keptn42
 * SPDX-FileCopyrightText: Copyright 2026 rkcth */
/* ktqi_plan_test.c -- ktqi_plan.h against the oracle (common/ktqi_decode.c), on the host: for every fractional
 * rate (m even, 2..126, m % 16 != 0), every lane and both runs, the lane's extraction exactly as the device does it
 * (alignbit of words woff, a third word and `mid` past KA 4, ubfe at off, the salt XOR) must give the oracle's state
 * for each of the lane's 8 positions, over random tiles. Exit 1 on any difference. */
#include "ktqi_plan.h"
#include "ktqi_decode.h"
#include <stdio.h>
#include <stdlib.h>

static uint32_t alignbit(uint32_t hi, uint32_t lo, unsigned s) { return (uint32_t)((((uint64_t)hi << 32) | lo) >> (s & 31)); }
static uint32_t ubfe(uint32_t x, unsigned o, unsigned w) { return (x >> o) & ((1u << w) - 1u); }

int main(void) {
    long bad = 0, n = 0;
    uint32_t seed = 12345;
    for (int m = 2; m <= 126; m += 2) {
        if (m % 16 == 0) continue;
        const int ka = m / 16, W = m / 2, nw = m >= 86 ? 3 : 2;
        const unsigned mask = ktqi_mask_n(m % 16);
        if ((int)mask != ktqi_mask(m % 16)) { printf("mask %d differs\n", m); return 1; }
        for (int t = 0; t < 64; ++t) {
            uint32_t w[64];
            uint16_t val[256], st[256];
            for (int i = 0; i < W; ++i) { seed = seed * 1664525u + 1013904223u; w[i] = seed ^ (seed >> 13); }
            ktqi_decode_tile(w, m, KTQI_CB_MAD, val, st);   /* the states do not depend on the codebook */
            for (int lane = 0; lane < 32; ++lane) {
                KtqiPlan P;
                ktqi_plan(&P, lane, ka, mask);
                const int nn = lane & 15, h = lane >> 4, base = 32 * (nn & 7) + 4 * (nn >> 3) + 16 * h;
                const int join3_jsel = (P.woff[1][2] - P.woff[0][2]) == 1;
                for (int r = 0; r < 2; ++r) {
                    const uint32_t a0 = w[P.woff[r][0]], a1 = w[P.woff[r][1]];
                    /* Mirror RateFrac<CB,2,true> JOIN3: for m >= 86, run 0's 3rd word is shared from run 1. */
                    const uint32_t a2 = (nw == 3 && r == 0)
                        ? (join3_jsel ? w[P.woff[1][1]] : w[P.woff[1][0]])
                        : w[P.woff[r][2]];
                    const uint32_t lo = alignbit(a1, a2, P.shift[r]);
                    const uint32_t hi = nw == 3 ? alignbit(a0, a1, P.shift[r]) : 0;
                    for (int i = 0; i < 4; ++i) {
                        const unsigned off = P.off[r][i];
                        if (off > (nw == 3 ? 32u : 16u)) { printf("m %d lane %d run %d: off %u out of reach\n", m, lane, r, off); return 1; }
                        /* Mirror RateFrac::hashes MODE=2: st[0] via alignbit(hi, lo, off[0]), st[1..2] via ubfe(lo). */
                        uint32_t s;
                        if (nw == 3 && i == 0) s = ubfe(alignbit(hi, lo, off), 0, 16);
                        else if (nw == 3 && (i == 1 || i == 2)) {
                            if (off > 16u) { printf("m %d lane %d run %d i %d: MODE=2 off %u > 16\n", m, lane, r, i, off); return 1; }
                            s = ubfe(lo, off, 16);
                        } else {
                            s = ubfe(lo, off, 16);
                        }
                        const int q = base + 8 * r + i;
                        /* the oracle's states are the raw windows; the codebook reads state ^ salt at a 0-bit step */
                        bad += s != st[q];
                        bad += (s ^ P.xr[r][i]) != (ktqi_d(q, ka, mask) ? st[q] : (st[q] ^ ktqi_salt16(q)));
                        ++n;
                    }
                }
            }
        }
    }
    printf("ktqi plan: %ld lane-positions over 56 fractional rates, %ld differences\nPLAN %s\n", n, bad, bad ? "FAIL" : "PASS");
    return bad != 0;
}
