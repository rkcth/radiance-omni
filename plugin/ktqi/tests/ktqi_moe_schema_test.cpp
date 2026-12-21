// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 Hero422
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// SPDX-FileCopyrightText: Copyright 2026 Nunze
/* ktqi_moe_schema_test.cpp -- verifies the moe_ktq_gate_up / moe_ktq_down / moe_ktq_up schemas
 * declared by ktqi (common/ktqimport/include/ktqi_moe_abi.h). */
#include "ktqi_moe_abi.h"

#include <cstdio>
#include <cstring>

static int fails = 0;

int main() {
    if (ktqi_moe_schema_count() != 6) {
        std::printf("FAIL: ktqi declares %d moe ops, want 6\n", ktqi_moe_schema_count());
        return 1;
    }
    const RadOpSchema* g = ktqi_moe_schema_at(0), *d = ktqi_moe_schema_at(1), *u = ktqi_moe_schema_at(2);
    const RadOpSchema* g4 = ktqi_moe_schema_at(3), *d4 = ktqi_moe_schema_at(4), *dg = ktqi_moe_schema_at(5);
    if (!g || !d || !u || !g4 || !d4 || !dg || std::strcmp(g->op, "moe_ktq_gate_up") != 0 ||
        std::strcmp(d->op, "moe_ktq_down") != 0 || std::strcmp(u->op, "moe_ktq_up") != 0 ||
        std::strcmp(g4->op, "moe_ktq_gate_up_mod4") != 0 ||
        std::strcmp(d4->op, "moe_ktq_down_mod4") != 0 ||
        std::strcmp(dg->op, "moe_ktq_down_gather") != 0) {
        std::printf("FAIL: unexpected op names\n");
        return 1;
    }
    if (dg->n_params != 12 || dg->n_operands != KTQI_DNG_N_OPD ||
        std::strcmp(dg->params[10].key, "hc") != 0 || std::strcmp(dg->params[11].key, "act") != 0) {
        std::printf("FAIL: moe_ktq_down_gather param or operand count mismatch\n");
        ++fails;
    }
    if (g->n_params != 15 || g->n_operands != KTQI_GU_N_OPD || std::strcmp(g->params[14].key, "glu") != 0) {
        std::printf("FAIL: gate_up slot 14 or operand count mismatch\n");
        ++fails;
    }
    if (d->n_params != 10 || d->n_operands != KTQI_DN_N_OPD) {
        std::printf("FAIL: down param or operand count mismatch\n");
        ++fails;
    }
    if (u->n_params != 12 || u->n_operands != KTQI_UP_N_OPD ||
        std::strcmp(u->params[10].key, "act") != 0 || u->params[10].type != RAD_P_STR ||
        u->params[10].required != RAD_REQUIRED ||
        std::strcmp(u->params[11].key, "limit") != 0 || u->params[11].type != RAD_P_F64 ||
        u->params[11].required != RAD_OPTIONAL) {
        std::printf("FAIL: moe_ktq_up schema slots 10..11 or operand count mismatch\n");
        ++fails;
    }
    for (int i = 0; i < 10; ++i) {
        if (std::strcmp(u->params[i].key, d->params[i].key) != 0 ||
            u->params[i].type != d->params[i].type ||
            u->params[i].required != d->params[i].required) {
            std::printf("FAIL: moe_ktq_up param %d differs from moe_ktq_down\n", i);
            ++fails;
        }
    }
    if (u->operands[KTQI_UP_A].role != RAD_OPD_IN || u->operands[KTQI_UP_A].optional != 0 ||
        u->operands[KTQI_UP_DN_SUH].role != RAD_OPD_WTAB || u->operands[KTQI_UP_DN_SUH].optional != 1 ||
        u->operands[KTQI_UP_H].role != RAD_OPD_OUT || u->operands[KTQI_UP_H].optional != 0) {
        std::printf("FAIL: moe_ktq_up operand role/optionality mismatch\n");
        ++fails;
    }
    const KtqiMoePos* pu = ktqi_moe_positions(KTQI_MOE_UP);
    if (!pu || pu->n_opd != KTQI_UP_N_OPD ||
        pu->plane[0][KTQI_MP_SUH1] != -1 || pu->plane[1][KTQI_MP_SUH1] != -1 ||
        pu->plane[0][KTQI_MP_RECORD] != KTQI_UP_RECORD ||
        pu->plane[0][KTQI_MP_DN_SUH] != KTQI_UP_DN_SUH) {
        std::printf("FAIL: moe_ktq_up position table mismatch\n");
        ++fails;
    }
    if (g4->n_operands != KTQI_GU4_N_OPD || d4->n_operands != KTQI_DN4_N_OPD) {
        std::printf("FAIL: mod4 operand count mismatch\n");
        ++fails;
    }
    const KtqiMoePos* pg4 = ktqi_moe_positions(KTQI_MOE_GATE_UP4);
    const KtqiMoePos* pd4 = ktqi_moe_positions(KTQI_MOE_DOWN4);
    if (!pg4 || pg4->n_opd != KTQI_GU4_N_OPD || !pd4 || pd4->n_opd != KTQI_DN4_N_OPD ||
        pg4->plane[3][KTQI_MP_RECORD] < 0 || pd4->plane[3][KTQI_MP_RECORD] < 0) {
        std::printf("FAIL: mod4 position table mismatch\n");
        ++fails;
    }
    std::printf(fails ? "FAIL (%d)\n" : "PASS\n", fails);
    return fails ? 1 : 0;
}
