// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// SPDX-FileCopyrightText: Copyright 2026 Nunze
// Derived from StillDeadcode/radiance arch/common (v2.9.0), modified for KTQ.
/* ktqi_moe_bank.h -- shared KTQ routed expert bank (probe, declare, issue).
 *
 * Single source of truth for KTQ routed MoE experts across all OOT architecture
 * plugins (`MoeQKTQ` in `rad_block_moe_q_ktq.h` and `Gemma4Moe` in `gemma4_ktq.cpp`).
 *
 * Supports:
 *   - Whole experts per rank (TP1 or expert parallelism, RAD_SHARD_NONE).
 *   - Width-sharded TP2/TP4 experts (`!ep && world > 1`, F = F_all / world, F % 128 == 0):
 *     gate_up record and svh use RAD_SHARD_ROW (with 2 row_parts {F/16, F/16} / {F, F}
 *     when gated), down record and suh use RAD_SHARD_COL, gate_up suh/suh.1 and down svh
 *     stay RAD_SHARD_NONE.
 *   - Both gated (`KTQI_OP_MOE_GU`, default silu or explicit `glu` e.g. "gelu_tanh",
 *     optional `limit > 0`) and ungated (`KTQI_OP_MOE_UP`, `act = "relu2"`).
 *   - Dual-read compatibility for legacy "exl3i" expert containers until r0.9.0 (issue #71).
 */
#ifndef KTQI_MOE_BANK_H
#define KTQI_MOE_BANK_H

#include <arch/rad_arch.h>
#include "ktqi_moe_abi.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace rad::ktq {

/* Force whole-expert EP placement over width-sharding when RADIANCE_EXPERTS_WHOLE=1
 * (or optional arch-specific env override such as RADIANCE_HY4_EXPERTS_WHOLE=1). */
inline bool experts_whole_env(const char* extra_env = nullptr) {
    if (extra_env && *extra_env) {
        const char* s = std::getenv(extra_env);
        if (s && std::strcmp(s, "1") == 0) return true;
    }
    const char* e = std::getenv("RADIANCE_EXPERTS_WHOLE");
    return e && std::strcmp(e, "1") == 0;
}

struct KtqiMoeBank {
    static constexpr int64_t kMaxCohorts = 8;
    struct Cohort {
        int64_t     base = 0, len = 0;
        int         m[2] = { 0, 0 };
        char        rate[2][16] = { "", "" };
        const char* cb = nullptr;
        rad_op      op_gu = 0, op_dn = 0;
    };

    int                     m[2] = { 0, 0 };
    char                    rate[2][16] = { "", "" };
    const char*             cb[2] = { nullptr, nullptr };
    std::vector<Cohort>     cohorts;
    std::vector<rad_weight> gu[4];
    std::vector<rad_weight> dn[3];
    rad_op                  op_gu = 0;
    rad_op                  op_dn = 0;
    int                     ncls = 2;

    template <class GidFn>
    int read_expert_enc(RadBuilder* b, rad::arch::Names& nm, int l, int64_t e, int64_t D,
                        int64_t F_full, bool ungated, GidFn&& gid_fn, const char* diag_tag,
                        int out_m[2], const char* out_cb[2], std::string out_name[2]) const {
        const int64_t gu_mult = ungated ? 1 : 2;
        const char* const stem[2] = { ungated ? "ffn_up_exps" : "ffn_gate_up_exps", "ffn_down_exps" };
        const long long ge = (long long)gid_fn(e);
        for (int proj = 0; proj < 2; ++proj) {
            const int64_t rows = proj == 0 ? gu_mult * F_full : D;
            const int64_t cols = proj == 0 ? D : F_full;
            const int want_stacked = (proj == 0 && !ungated) ? 1 : 0;
            const std::string name = nm.f("blk.%d.%s.%lld.weight", l, stem[proj], ge);
            out_name[proj] = name;
            RadEncoding enc{};
            if (rad_weight_encoding(b, name.c_str(), &enc, nullptr, nullptr) != RAD_OK) {
                std::fprintf(stderr,
                             "radiance: %s: '%s' has no encoding the builder knows; the routed "
                             "experts are served as KTQ records (ktqi), so convert the "
                             "experts with a ktqi recipe\n",
                             diag_tag, name.c_str());
                return RAD_E_DTYPE;
            }
            int em = 0, ecb = 0, st = 0, r16 = 0;
            int64_t er = 0, ec = 0;
            if (ktqi_encoding_read_r16(&enc, &em, &ecb, &st, &er, &ec, &r16) != RAD_OK ||
                st != want_stacked || r16) {
                char en[256];
                rad_enc_format(&enc, en, sizeof en);
                std::fprintf(stderr,
                             "radiance: %s: '%s' is %s, which the KTQ expert ops do not "
                             "read (the routed experts are ktqi records, %s, in natural row "
                             "order); convert the experts with a ktqi recipe\n",
                             diag_tag, name.c_str(), en,
                             want_stacked ? "gate_up stacked" : (proj == 0 ? "up plain" : "down plain"));
                return RAD_E_DTYPE;
            }
            if (er != rows || ec != cols) {
                std::fprintf(stderr,
                             "radiance: %s: '%s' is %lld x %lld and the config's experts are "
                             "%lld x %lld (moe_intermediate_size %lld, hidden %lld); convert "
                             "the padded checkpoint\n",
                             diag_tag, name.c_str(), (long long)er, (long long)ec,
                             (long long)rows, (long long)cols, (long long)F_full, (long long)D);
                return RAD_E_SHAPE;
            }
            out_m[proj] = em;
            out_cb[proj] = ktqi_codebook_name(ecb);
        }
        return RAD_OK;
    }

    /* Inspect every local expert's two container encodings (`gate_up`/`up` and `down`)
     * assuming a single-rate layer (callers that do not permute multi-rate routers). */
    template <class GidFn>
    int probe(RadBuilder* b, rad::arch::Names& nm, int l, int64_t n_local, int64_t D,
              int64_t F_full, bool ungated, GidFn&& gid_fn, const char* diag_tag = "ktq") {
        m[0] = m[1] = 0;
        rate[0][0] = rate[1][0] = '\0';
        cb[0] = cb[1] = nullptr;
        cohorts.clear();
        for (int64_t e = 0; e < n_local; ++e) {
            int em[2] = { 0, 0 };
            const char* ecb[2] = { nullptr, nullptr };
            std::string name[2];
            const int rc = read_expert_enc(b, nm, l, e, D, F_full, ungated, gid_fn, diag_tag,
                                           em, ecb, name);
            if (rc != RAD_OK) return rc;
            for (int proj = 0; proj < 2; ++proj) {
                if (!m[proj]) {
                    m[proj] = em[proj];
                    cb[proj] = ecb[proj];
                    ktqi_rate_str(em[proj], rate[proj]);
                } else if (em[proj] != m[proj] || std::strcmp(ecb[proj], cb[proj]) != 0) {
                    char r[16];
                    std::fprintf(stderr,
                                 "radiance: %s: '%s' is %s/k%s and layer %d's first expert %s/k%s; "
                                 "the experts of one layer and projection must share one rate and "
                                 "codebook (one table of experts takes one encoding). Requantise "
                                 "the layer's experts at one rate\n",
                                 diag_tag, name[proj].c_str(), ecb[proj],
                                 ktqi_rate_str(em[proj], r), l, cb[proj], rate[proj]);
                    return RAD_E_DTYPE;
                }
            }
        }
        if (!cb[0] || !cb[1] || std::strcmp(cb[0], cb[1]) != 0) {
            std::fprintf(stderr,
                         "radiance: %s: layer %d's experts: gate_up is %s and down %s; the two "
                         "ops take one codebook\n",
                         diag_tag, l, cb[0] ? cb[0] : "(none)", cb[1] ? cb[1] : "(none)");
            return RAD_E_DTYPE;
        }
        if (n_local > 0) {
            Cohort co{};
            co.base = 0;
            co.len = n_local;
            co.m[0] = m[0];
            co.m[1] = m[1];
            std::strcpy(co.rate[0], rate[0]);
            std::strcpy(co.rate[1], rate[1]);
            co.cb = cb[0];
            cohorts.push_back(co);
        }
        return RAD_OK;
    }

    /* Inspect place-ordered local experts across one or more contiguous rate cohorts
     * (used by MoeQKTQ after rate cohort grouping and router permutation). */
    template <class GidFn>
    int probe_cohorts(RadBuilder* b, rad::arch::Names& nm, int l, int64_t n_local, int64_t D,
                      int64_t F_full, bool ungated, GidFn&& gid_fn, const char* diag_tag = "ktq") {
        m[0] = m[1] = 0;
        rate[0][0] = rate[1][0] = '\0';
        cb[0] = cb[1] = nullptr;
        cohorts.clear();
        if (n_local <= 0) return RAD_E_INVAL;
        for (int64_t e = 0; e < n_local; ++e) {
            int em[2] = { 0, 0 };
            const char* ecb[2] = { nullptr, nullptr };
            std::string name[2];
            const int rc = read_expert_enc(b, nm, l, e, D, F_full, ungated, gid_fn, diag_tag,
                                           em, ecb, name);
            if (rc != RAD_OK) return rc;
            if (!ecb[0] || !ecb[1] || std::strcmp(ecb[0], ecb[1]) != 0) {
                std::fprintf(stderr,
                             "radiance: %s: layer %d's experts: gate_up is %s and down %s; the two "
                             "ops take one codebook\n",
                             diag_tag, l, ecb[0] ? ecb[0] : "(none)", ecb[1] ? ecb[1] : "(none)");
                return RAD_E_DTYPE;
            }
            if (!cohorts.empty() &&
                cohorts.back().m[0] == em[0] &&
                cohorts.back().m[1] == em[1] &&
                std::strcmp(cohorts.back().cb, ecb[0]) == 0) {
                ++cohorts.back().len;
                continue;
            }
            for (const Cohort& prev : cohorts) {
                if (prev.m[0] == em[0] && prev.m[1] == em[1] && std::strcmp(prev.cb, ecb[0]) == 0) {
                    std::fprintf(stderr,
                                 "radiance: %s: layer %d's KTQ rate cohort k%s/k%s is not contiguous "
                                 "in place order\n",
                                 diag_tag, l, prev.rate[0], prev.rate[1]);
                    return RAD_E_UNSUPPORTED;
                }
            }
            Cohort co{};
            co.base = e;
            co.len = 1;
            co.m[0] = em[0];
            co.m[1] = em[1];
            ktqi_rate_str(em[0], co.rate[0]);
            ktqi_rate_str(em[1], co.rate[1]);
            co.cb = ecb[0];
            cohorts.push_back(co);
        }
        if ((int64_t)cohorts.size() > kMaxCohorts) {
            std::fprintf(stderr,
                         "radiance: %s: layer %d's %lld KTQ experts span %zu rate cohorts (max %lld)\n",
                         diag_tag, l, (long long)n_local, cohorts.size(), (long long)kMaxCohorts);
            return RAD_E_DTYPE;
        }
        m[0] = cohorts[0].m[0];
        m[1] = cohorts[0].m[1];
        std::strcpy(rate[0], cohorts[0].rate[0]);
        std::strcpy(rate[1], cohorts[0].rate[1]);
        cb[0] = cb[1] = cohorts[0].cb;
        return RAD_OK;
    }

    int ensure_cohorts(int l, int64_t n_local) {
        if (cohorts.empty()) {
            if (!m[0] || !m[1] || !cb[0] || !cb[1] || std::strcmp(cb[0], cb[1]) != 0) {
                std::fprintf(stderr,
                             "radiance: layer %d's KTQ experts: encodings unknown (no model "
                             "behind the builder) or gate_up and down in different codebooks\n",
                             l);
                return RAD_E_DTYPE;
            }
            Cohort co{};
            co.base = 0;
            co.len = n_local;
            co.m[0] = m[0];
            co.m[1] = m[1];
            if (rate[0][0]) std::strcpy(co.rate[0], rate[0]); else ktqi_rate_str(m[0], co.rate[0]);
            if (rate[1][0]) std::strcpy(co.rate[1], rate[1]); else ktqi_rate_str(m[1], co.rate[1]);
            co.cb = cb[0];
            cohorts.push_back(co);
            return RAD_OK;
        }
        if (cohorts.size() == 1 && cohorts[0].base == 0 && cohorts[0].len != n_local)
            cohorts[0].len = n_local;
        int64_t sum = 0;
        for (const Cohort& co : cohorts) {
            if (!co.m[0] || !co.m[1] || !co.cb || co.base != sum || co.len <= 0) return RAD_E_DTYPE;
            sum += co.len;
        }
        return sum == n_local ? RAD_OK : RAD_E_INVAL;
    }

    /* Declare parity-ordered weight plane views and KTQ expert ops (one pair per rate cohort).
     * `F` is this rank's local intermediate width (`F_full / world` when `!ep && world > 1`,
     * or `F_full` when EP / TP1). */
    template <class GidFn>
    int declare(RadBuilder* b, rad::arch::Names& nm, int l, int world, bool ep, int64_t n_local,
                int64_t top_k, int64_t rows, int64_t D, int64_t F, bool ungated,
                double swiglu_limit, const char* glu, GidFn&& gid_fn, rad_buf buf_in,
                rad_buf buf_sorted, rad_buf buf_eoff, rad_buf buf_h, rad_buf buf_edn) {
        if (n_local < 2 || n_local % 2) {
            std::fprintf(stderr,
                         "radiance: layer %d holds %lld KTQ experts on this rank; the ops "
                         "take two equal parity tables\n",
                         l, (long long)n_local);
            return RAD_E_INVAL;
        }
        const int crc = ensure_cohorts(l, n_local);
        if (crc != RAD_OK) return crc;
        for (const Cohort& co : cohorts) {
            if (co.len < 2 || co.len % 2) {
                std::fprintf(stderr,
                             "radiance: layer %d serves %lld KTQ experts of rate k%s/k%s on this rank; "
                             "two parity tables require an even count per rate cohort\n",
                             l, (long long)co.len, co.rate[0], co.rate[1]);
                return RAD_E_INVAL;
            }
        }
        if (top_k < 1 || rows < 1 || world < 1 || D < 128 || F < 128) return RAD_E_INVAL;
        if (D % 128 || F % 128) return RAD_E_SHAPE;

        ncls = 2;
        const int64_t gu_mult = ungated ? 1 : 2;
        const bool shard_w = !ep && world > 1;
        const int sh_row = shard_w ? RAD_SHARD_ROW : RAD_SHARD_NONE;
        const int sh_col = shard_w ? RAD_SHARD_COL : RAD_SHARD_NONE;
        const int gu_nparts = (shard_w && !ungated) ? 2 : 0;
        static const char* const gu_role[4] = { "record", "suh", "suh.1", "svh" };
        static const char* const dn_role[3] = { "record", "suh", "svh" };

        for (int proj = 0; proj < 2; ++proj) {
            const bool has_suh1 = (proj == 0 && !ungated);
            const int np = has_suh1 ? 4 : 3;
            const char* stem = proj == 0 ? (ungated ? "ffn_up_exps" : "ffn_gate_up_exps") : "ffn_down_exps";
            const int64_t R = proj == 0 ? gu_mult * F : D;
            const int64_t C = proj == 0 ? D : F;
            for (int p = 0; p < np; ++p) {
                const char* role = has_suh1 ? gu_role[p] : dn_role[p];
                const bool rec = p == 0;
                const bool per_row = std::strcmp(role, "svh") == 0;
                const int64_t r_dim = rec ? R / 16 : per_row ? R : 1;
                const int shard = proj == 0 ? ((rec || per_row) ? sh_row : RAD_SHARD_NONE)
                                            : (!per_row ? sh_col : RAD_SHARD_NONE);
                const int n_parts = (proj == 0 && (rec || per_row)) ? gu_nparts : 0;
                const int64_t parts[2] = { rec ? F / 16 : F, rec ? F / 16 : F };
                std::vector<rad_weight>& run = proj == 0 ? gu[p] : dn[p];
                run.clear();
                run.reserve((size_t)n_local);
                for (const Cohort& co : cohorts) {
                    const int64_t c_dim = rec ? ktqi_row_words(C, co.m[proj]) : per_row ? 1 : C;
                    for (int q = 0; q < 2; ++q) {
                        for (int64_t j = q; j < co.len; j += 2) {
                            const int64_t e = co.base + j;
                            const long long ge = (long long)gid_fn(e);
                            const std::string weight = nm.f("blk.%d.%s.%lld.weight", l, stem, ge);
                            const rad_weight h = rad::arch::decl_view(
                                b, nm.f("blk.%d.%s.%lld.weight.%s", l, stem, ge, role),
                                weight.c_str(), role, rec ? (uint32_t)RAD_U32 : (uint32_t)RAD_F16,
                                { r_dim, c_dim }, RAD_ACCESS_CONDITIONAL, shard,
                                rad::arch::grp_expert_slot(l, (int)e, proj),
                                n_parts ? parts : nullptr, n_parts);
                            if (!h) return RAD_E_INVAL;
                            run.push_back(h);
                        }
                    }
                }
            }
        }

        std::vector<rad_weight> tab;
        const auto tables = [&](const Cohort& co, bool first_proj) {
            tab.clear();
            const int n_t = first_proj ? (ungated ? 4 : 5) : 3;
            const int own_t = first_proj ? (ungated ? 3 : 4) : 3;
            const int64_t half = co.len / 2;
            for (int q = 0; q < 2; ++q) {
                for (int t = 0; t < n_t; ++t) {
                    const std::vector<rad_weight>& run =
                        first_proj ? (t < own_t ? gu[t] : dn[1]) : dn[t];
                    for (int64_t i = 0; i < half; ++i)
                        tab.push_back(run[(size_t)(co.base + q * half + i)]);
                }
            }
        };

        for (Cohort& co : cohorts) {
            tables(co, true);
            if (ungated) {
                std::vector<RadParam> gp = {
                    RAD_RANGE("M", 1, rows), RAD_INT("N", F), RAD_INT("K", D),
                    RAD_INT("n_expert", co.len), RAD_INT("top_k", top_k),
                    RAD_STR("dtype", co.rate[0]), RAD_STR("codebook", co.cb),
                    RAD_INT("N_odd", F), RAD_INT("K_odd", D), RAD_INT("h_rot", 1),
                    RAD_STR("act", "relu2")
                };
                if (swiglu_limit > 0.0) gp.push_back(RAD_F64("limit", swiglu_limit));
                co.op_gu = rad::arch::rw(
                    b, rad_decl_op(b, KTQI_OP_MOE_UP, gp.data(), (int)gp.size(),
                                   tab.data(), (int)tab.size()),
                    { buf_in, buf_sorted, buf_eoff }, { buf_h });
            } else {
                std::vector<RadParam> gp = {
                    RAD_RANGE("M", 1, rows), RAD_INT("N", 2 * F), RAD_INT("K", D),
                    RAD_INT("n_expert", co.len), RAD_INT("top_k", top_k),
                    RAD_STR("dtype", co.rate[0]), RAD_STR("codebook", co.cb),
                    RAD_INT("N_odd", 2 * F), RAD_INT("K_odd", D), RAD_INT("h_rot", 1),
                    RAD_INT("a_rot", 0)
                };
                if (swiglu_limit > 0.0) gp.push_back(RAD_F64("limit", swiglu_limit));
                if (glu && *glu) gp.push_back(RAD_STR("glu", glu));
                co.op_gu = rad::arch::rw(
                    b, rad_decl_op(b, KTQI_OP_MOE_GU, gp.data(), (int)gp.size(),
                                   tab.data(), (int)tab.size()),
                    { buf_in, buf_sorted, buf_eoff }, { buf_h });
            }
            if (!co.op_gu) return RAD_E_INVAL;
        }

        for (Cohort& co : cohorts) {
            tables(co, false);
            std::vector<RadParam> dp = {
                RAD_RANGE("M", 1, rows), RAD_INT("N", D), RAD_INT("K", F),
                RAD_INT("n_expert", co.len), RAD_INT("top_k", top_k),
                RAD_STR("dtype", co.rate[1]), RAD_STR("codebook", co.cb),
                RAD_INT("N_odd", D), RAD_INT("K_odd", F), RAD_INT("h_rot", 1)
            };
            co.op_dn = rad::arch::rw(
                b, rad_decl_op(b, KTQI_OP_MOE_DN, dp.data(), (int)dp.size(),
                               tab.data(), (int)tab.size()),
                { buf_h, buf_sorted, buf_eoff }, { buf_edn });
            if (!co.op_dn) return RAD_E_INVAL;
        }
        op_gu = cohorts[0].op_gu;
        op_dn = cohorts[0].op_dn;

        if (cohorts.size() > 1) {
            std::string desc;
            for (size_t i = 0; i < cohorts.size(); ++i) {
                char buf[96];
                std::snprintf(buf, sizeof buf, "%s%lldx k%s/k%s",
                              i ? " + " : "", (long long)cohorts[i].len,
                              cohorts[i].rate[0], cohorts[i].rate[1]);
                desc += buf;
            }
            rad_note(b, "layer %d: KTQ experts in %zu rate cohorts (%s, %s), %lld a rank (%s)",
                     l, cohorts.size(), desc.c_str(), cb[0], (long long)n_local,
                     shard_w ? "width-sharded" : "whole");
        } else if (glu && *glu) {
            rad_note(b, "layer %d: KTQ experts %s k%s / down k%s (%s), %lld a rank (%s), %s",
                     l, ungated ? "up" : "gate_up", rate[0], rate[1], cb[0], (long long)n_local,
                     shard_w ? "width-sharded" : "whole", glu);
        } else {
            rad_note(b, "layer %d: KTQ experts %s k%s / down k%s (%s), %lld a rank, swiglu limit %g",
                     l, ungated ? "up" : "gate_up", rate[0], rate[1], cb[0], (long long)n_local,
                     swiglu_limit);
        }
        return RAD_OK;
    }

    /* Declare four-class (e mod 4) width-sharded weight plane views and _mod4 KTQ expert ops.
     * Expert j in a cohort gets intermediate columns [ff_lo4[j % 4], ff_hi4[j % 4]) (all multiples of 128). */
    template <class GidFn>
    int declare_mod4(RadBuilder* b, rad::arch::Names& nm, int l, int64_t n_local,
                     int64_t top_k, int64_t rows, int64_t D, const int64_t ff_lo4[4],
                     const int64_t ff_hi4[4], double swiglu_limit, const char* glu,
                     GidFn&& gid_fn, rad_buf buf_in, rad_buf buf_sorted, rad_buf buf_eoff,
                     rad_buf buf_h, rad_buf buf_edn) {
        if (n_local < 4 || (cohorts.size() <= 1 && (n_local % 4))) {
            std::fprintf(stderr,
                         "radiance: layer %d slices %lld KTQ experts on this rank; the _mod4 ops "
                         "take at least four experts per rate cohort\n",
                         l, (long long)n_local);
            return RAD_E_INVAL;
        }
        const int crc = ensure_cohorts(l, n_local);
        if (crc != RAD_OK) return crc;
        for (const Cohort& co : cohorts) {
            if (co.len < 4) {
                std::fprintf(stderr,
                             "radiance: layer %d serves %lld KTQ experts of rate k%s/k%s on this rank; "
                             "four classes need at least one each\n",
                             l, (long long)co.len, co.rate[0], co.rate[1]);
                return RAD_E_INVAL;
            }
        }
        if (top_k < 1 || rows < 1 || D < 128 || D % 128) return RAD_E_SHAPE;
        int64_t wq[4] = { 0, 0, 0, 0 };
        for (int q = 0; q < 4; ++q) {
            wq[q] = ff_hi4[q] - ff_lo4[q];
            if (ff_lo4[q] < 0 || wq[q] < 128 || (ff_lo4[q] % 128) || (wq[q] % 128)) return RAD_E_SHAPE;
        }

        ncls = 4;
        static const char* const gu_role[4] = { "record", "suh", "suh.1", "svh" };
        static const char* const dn_role[3] = { "record", "suh", "svh" };

        for (int proj = 0; proj < 2; ++proj) {
            const int np = proj == 0 ? 4 : 3;
            const char* stem = proj == 0 ? "ffn_gate_up_exps" : "ffn_down_exps";
            for (int p = 0; p < np; ++p) {
                const char* role = proj == 0 ? gu_role[p] : dn_role[p];
                const bool rec = p == 0;
                const bool per_row = std::strcmp(role, "svh") == 0;
                const bool cut = proj == 0 ? (rec || per_row) : !per_row;
                const int shard = !cut ? RAD_SHARD_NONE : (proj == 0 ? RAD_SHARD_ROW : RAD_SHARD_COL);
                std::vector<rad_weight>& run = proj == 0 ? gu[p] : dn[p];
                run.clear();
                run.reserve((size_t)n_local);
                for (const Cohort& co : cohorts) {
                    for (int q = 0; q < 4; ++q) {
                        const int64_t R = proj == 0 ? 2 * wq[q] : D;
                        const int64_t C = proj == 0 ? D : wq[q];
                        const int64_t r_dim = rec ? R / 16 : per_row ? R : 1;
                        const int64_t c_dim = rec ? ktqi_row_words(C, co.m[proj]) : per_row ? 1 : C;
                        const int64_t parts[2] = { rec ? wq[q] / 16 : wq[q], rec ? wq[q] / 16 : wq[q] };
                        const bool stacked = cut && proj == 0;
                        const int64_t sp_lo = !cut ? 0
                                            : proj == 0 ? (rec ? ff_lo4[q] / 16 : ff_lo4[q])
                                                        : (rec ? ktqi_row_words(ff_lo4[q], co.m[1]) : ff_lo4[q]);
                        const int64_t sp_hi = !cut ? 0
                                            : proj == 0 ? (rec ? ff_hi4[q] / 16 : ff_hi4[q])
                                                        : (rec ? ktqi_row_words(ff_hi4[q], co.m[1]) : ff_hi4[q]);
                        for (int64_t j = q; j < co.len; j += 4) {
                            const int64_t e = co.base + j;
                            const long long ge = (long long)gid_fn(e);
                            const std::string weight = nm.f("blk.%d.%s.%lld.weight", l, stem, ge);
                            const rad_weight h = rad::arch::decl_view(
                                b, nm.f("blk.%d.%s.%lld.weight.%s", l, stem, ge, role),
                                weight.c_str(), role, rec ? (uint32_t)RAD_U32 : (uint32_t)RAD_F16,
                                { r_dim, c_dim }, RAD_ACCESS_CONDITIONAL, shard,
                                rad::arch::grp_expert_slot(l, (int)e, proj),
                                stacked ? parts : nullptr, stacked ? 2 : 0);
                            if (!h) return RAD_E_INVAL;
                            if (cut) {
                                const int rc = rad_weight_shard_span(b, h, sp_lo, sp_hi);
                                if (rc != RAD_OK) return rc;
                            }
                            run.push_back(h);
                        }
                    }
                }
            }
        }

        std::vector<rad_weight> tab;
        const auto tables = [&](const Cohort& co, bool first_proj) {
            tab.clear();
            const int n_t = first_proj ? 5 : 3;
            int64_t off_q = 0;
            for (int q = 0; q < 4; ++q) {
                const int64_t nq = ktqi_moe_class_entries(co.len, 4, q);
                for (int t = 0; t < n_t; ++t) {
                    const std::vector<rad_weight>& run =
                        first_proj ? (t < 4 ? gu[t] : dn[1]) : dn[t];
                    for (int64_t i = 0; i < nq; ++i)
                        tab.push_back(run[(size_t)(co.base + off_q + i)]);
                }
                off_q += nq;
            }
        };

        for (Cohort& co : cohorts) {
            tables(co, true);
            std::vector<RadParam> gp = {
                RAD_RANGE("M", 1, rows), RAD_INT("N", 2 * wq[0]), RAD_INT("K", D),
                RAD_INT("n_expert", co.len), RAD_INT("top_k", top_k),
                RAD_STR("dtype", co.rate[0]), RAD_STR("codebook", co.cb),
                RAD_INT("N_1", 2 * wq[1]), RAD_INT("K_1", D),
                RAD_INT("N_2", 2 * wq[2]), RAD_INT("K_2", D),
                RAD_INT("N_3", 2 * wq[3]), RAD_INT("K_3", D),
                RAD_INT("h_rot", 1), RAD_INT("a_rot", 0)
            };
            if (swiglu_limit > 0.0) gp.push_back(RAD_F64("limit", swiglu_limit));
            if (glu && *glu) gp.push_back(RAD_STR("glu", glu));
            co.op_gu = rad::arch::rw(
                b, rad_decl_op(b, KTQI_OP_MOE_GU4, gp.data(), (int)gp.size(),
                               tab.data(), (int)tab.size()),
                { buf_in, buf_sorted, buf_eoff }, { buf_h });
            if (!co.op_gu) return RAD_E_INVAL;
        }

        for (Cohort& co : cohorts) {
            tables(co, false);
            std::vector<RadParam> dp = {
                RAD_RANGE("M", 1, rows), RAD_INT("N", D), RAD_INT("K", wq[0]),
                RAD_INT("n_expert", co.len), RAD_INT("top_k", top_k),
                RAD_STR("dtype", co.rate[1]), RAD_STR("codebook", co.cb),
                RAD_INT("N_1", D), RAD_INT("K_1", wq[1]),
                RAD_INT("N_2", D), RAD_INT("K_2", wq[2]),
                RAD_INT("N_3", D), RAD_INT("K_3", wq[3]),
                RAD_INT("h_rot", 1)
            };
            co.op_dn = rad::arch::rw(
                b, rad_decl_op(b, KTQI_OP_MOE_DN4, dp.data(), (int)dp.size(),
                               tab.data(), (int)tab.size()),
                { buf_h, buf_sorted, buf_eoff }, { buf_edn });
            if (!co.op_dn) return RAD_E_INVAL;
        }
        op_gu = cohorts[0].op_gu;
        op_dn = cohorts[0].op_dn;

        rad_note(b, "layer %d: KTQ experts gate_up k%s / down k%s (%s) as %s / %s, a slice of each of %lld: "
                    "columns [%lld, %lld) [%lld, %lld) [%lld, %lld) [%lld, %lld) of experts mod 4, swiglu limit %g",
                 l, rate[0], rate[1], cb[0], KTQI_OP_MOE_GU4, KTQI_OP_MOE_DN4, (long long)n_local,
                 (long long)ff_lo4[0], (long long)ff_hi4[0], (long long)ff_lo4[1], (long long)ff_hi4[1],
                 (long long)ff_lo4[2], (long long)ff_hi4[2], (long long)ff_lo4[3], (long long)ff_hi4[3],
                 swiglu_limit);
        return RAD_OK;
    }

    /* Optional fused down + deterministic int32 fixed-point gather + shared/HyperConn write op
     * (`moe_ktq_down_gather`). Single-cohort parity-ordered `dn[0..2]` tables only. */
    rad_op declare_down_gather(RadBuilder* b, int64_t n_local, int64_t top_k, int64_t rows,
                               int64_t D, int64_t F, int64_t hc, bool sig,
                               rad_buf buf_h, rad_buf buf_sorted, rad_buf buf_eoff,
                               rad_buf buf_ew, rad_buf buf_y, rad_buf buf_sh, rad_buf buf_sg,
                               rad_buf buf_inj, rad_buf buf_hc_h) const {
        const char* env = std::getenv("RADIANCE_KTQ_DOWN_GATHER");
        if (env && env[0] == '0' && !env[1]) return 0;
        if (cohorts.size() > 1) return 0;
        if (ncls != 2 || !rad_op_declared(b, KTQI_OP_MOE_DNG) || n_local < 2 || n_local % 2) return 0;
        if (dn[0].empty() || dn[1].empty() || dn[2].empty()) return 0;
        const int64_t half = n_local / 2;
        std::vector<rad_weight> tab;
        tab.reserve((size_t)(n_local * 3));
        for (int q = 0; q < 2; ++q)
            for (int t = 0; t < 3; ++t)
                for (int64_t i = 0; i < half; ++i)
                    tab.push_back(dn[t][(size_t)(q * half + i)]);
        std::vector<RadParam> dp = {
            RAD_RANGE("M", 1, rows), RAD_INT("N", D), RAD_INT("K", F),
            RAD_INT("n_expert", n_local), RAD_INT("top_k", top_k),
            RAD_STR("dtype", rate[1]), RAD_STR("codebook", cb[1]),
            RAD_INT("N_odd", D), RAD_INT("K_odd", F), RAD_INT("h_rot", 1),
            RAD_INT("hc", hc), RAD_STR("act", sig ? "sigmoid" : "none"),
        };
        const rad_op op = rad_decl_op(b, KTQI_OP_MOE_DNG, dp.data(), (int)dp.size(),
                                      tab.data(), (int)tab.size());
        if (!op || !rad_op_resolved(b, op)) return 0;
        std::vector<rad_buf> rd = { buf_h, buf_sorted, buf_eoff, buf_ew };
        if (buf_sh && buf_sg) { rd.push_back(buf_sh); rd.push_back(buf_sg); }
        if (hc > 0 && buf_inj && buf_hc_h) { rd.push_back(buf_inj); rd.push_back(buf_hc_h); }
        std::vector<rad_buf> wr;
        if (buf_y) wr.push_back(buf_y);
        if (hc > 0 && buf_hc_h) wr.push_back(buf_hc_h);
        rad_op_reads(b, op, rd.data(), (int)rd.size());
        rad_op_writes(b, op, wr.data(), (int)wr.size());
        return op;
    }

    void issue_down_gather(RadCtx* c, rad_op op_h, int64_t n_local, int64_t top_k, int64_t rows,
                           RadOperand in_h, rad_buf buf_sorted, rad_buf buf_eoff,
                           RadOperand ew, RadOperand out_y, RadOperand sh, RadOperand sg,
                           RadOperand inj, RadOperand hc_h) const {
        const KtqiMoePos* pos = ktqi_moe_positions(KTQI_MOE_DOWN_GATHER);
        if (!pos) return;
        const KtqiMoePos& at = *pos;
        static const int slot_dn[3] = { KTQI_MP_RECORD, KTQI_MP_SUH, KTQI_MP_SVH };
        const int64_t half = n_local / 2;
        RadOperand opd[KTQI_DNG_N_OPD];
        for (RadOperand& o : opd) o = RAD_NONE;
        opd[KTQI_DNG_H]      = in_h;
        opd[KTQI_DNG_SORTED] = rad::arch::brows(buf_sorted, rows * top_k);
        opd[KTQI_DNG_OFFSET] = rad::arch::brows(buf_eoff, n_local + 1);
        opd[KTQI_DNG_EW]     = ew;
        opd[KTQI_DNG_Y]      = out_y;
        opd[KTQI_DNG_SH]     = sh;
        opd[KTQI_DNG_SG]     = sg;
        opd[KTQI_DNG_INJ]    = inj;
        opd[KTQI_DNG_HC_H]   = hc_h;
        for (int q = 0; q < 2; ++q)
            for (int t = 0; t < 3; ++t)
                opd[at.plane[q][slot_dn[t]]] = RAD_WTAB(dn[t][(size_t)(q * half)], half);
        rad_issue(c, op_h, opd, KTQI_DNG_N_OPD, rows);
    }

    void issue(RadCtx* c, rad_op op_h, int op, int64_t n_local, int64_t top_k, int64_t rows,
               RadOperand in, rad_buf buf_sorted, rad_buf buf_eoff, RadOperand out) const {
        if (ncls == 4) {
            if (op == KTQI_MOE_GATE_UP) op = KTQI_MOE_GATE_UP4;
            else if (op == KTQI_MOE_DOWN) op = KTQI_MOE_DOWN4;
        }
        const KtqiMoePos* pos = ktqi_moe_positions(op);
        if (!pos) return;
        const KtqiMoePos& at = *pos;
        static const int slot_gu[5] = { KTQI_MP_RECORD, KTQI_MP_SUH, KTQI_MP_SUH1,
                                        KTQI_MP_SVH, KTQI_MP_DN_SUH };
        static const int slot_up[4] = { KTQI_MP_RECORD, KTQI_MP_SUH,
                                        KTQI_MP_SVH, KTQI_MP_DN_SUH };
        static const int slot_dn[3] = { KTQI_MP_RECORD, KTQI_MP_SUH, KTQI_MP_SVH };
        const bool gate_up = op == KTQI_MOE_GATE_UP || op == KTQI_MOE_GATE_UP4;
        const bool is_up = op == KTQI_MOE_UP;
        const int n_tabs = gate_up ? 5 : is_up ? 4 : 3;
        const int* slots = gate_up ? slot_gu : is_up ? slot_up : slot_dn;
        const int nc = ncls;
        RadOperand opd[KTQI_GU4_N_OPD];
        static_assert((int)KTQI_GU4_N_OPD >= (int)KTQI_GU_N_OPD &&
                      (int)KTQI_GU4_N_OPD >= (int)KTQI_DN4_N_OPD &&
                      (int)KTQI_GU4_N_OPD >= (int)KTQI_UP_N_OPD &&
                      (int)KTQI_GU4_N_OPD >= (int)KTQI_DN_N_OPD,
                      "opd buffer must hold every MoE KTQI op");
        if (cohorts.size() <= 1) {
            for (RadOperand& o : opd) o = RAD_NONE;
            opd[at.x] = in;
            opd[at.sorted] = rad::arch::brows(buf_sorted, rows * top_k);
            opd[at.offset] = rad::arch::brows(buf_eoff, n_local + 1);
            opd[at.y] = out;
            int64_t off_q = 0;
            for (int q = 0; q < nc; ++q) {
                const int64_t nq = ktqi_moe_class_entries(n_local, nc, q);
                for (int t = 0; t < n_tabs; ++t) {
                    const std::vector<rad_weight>& run =
                        (gate_up || is_up) ? (t < n_tabs - 1 ? gu[t] : dn[1]) : dn[t];
                    opd[at.plane[q][slots[t]]] = RAD_WTAB(run[(size_t)off_q], nq);
                }
                off_q += nq;
            }
            rad_issue(c, op_h, opd, at.n_opd, rows);
            return;
        }
        for (const Cohort& co : cohorts) {
            for (RadOperand& o : opd) o = RAD_NONE;
            opd[at.x] = in;
            opd[at.sorted] = rad::arch::brows(buf_sorted, rows * top_k);
            opd[at.offset] = rad::arch::brow_slice(buf_eoff, co.base, co.len + 1, 1);
            opd[at.y] = out;
            int64_t off_q = 0;
            for (int q = 0; q < nc; ++q) {
                const int64_t nq = ktqi_moe_class_entries(co.len, nc, q);
                for (int t = 0; t < n_tabs; ++t) {
                    const std::vector<rad_weight>& run =
                        (gate_up || is_up) ? (t < n_tabs - 1 ? gu[t] : dn[1]) : dn[t];
                    opd[at.plane[q][slots[t]]] = RAD_WTAB(run[(size_t)(co.base + off_q)], nq);
                }
                off_q += nq;
            }
            rad_issue(c, (gate_up || is_up) ? co.op_gu : co.op_dn, opd, at.n_opd, rows);
        }
    }
};

}  // namespace rad::ktq

#endif  // KTQI_MOE_BANK_H
