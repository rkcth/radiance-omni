/* npack_kernel_cpu_test.cpp -- Exhaustive CPU reference, libref ABI dispatch, PyTorch golden
 * parity, and ASan/UBSan/LSan hostile-boundary tests for npack v1 Universal Ring Bus kernels.
 *
 * OMNI-ONLY — DO NOT UPSTREAM
 */
#include "rad_test.h"
#include "rad_abi.h"
#include "rad_plugin.h"
#include "npack_cpu_ref.h"
#include "npack_golden_vectors.h"

#include <dlfcn.h>

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

using namespace rad::npack_ref;

namespace {

RadTensor make_t2(void* p, uint32_t dt, int64_t r, int64_t c, int64_t ld = -1) {
    RadTensor t{};
    t.data      = p;
    t.dtype     = dt;
    t.rank      = 2;
    t.shape[0]  = r;
    t.shape[1]  = c;
    t.stride[1] = 1;
    t.stride[0] = (ld >= 0) ? ld : c;
    return t;
}

RadTensor make_t1(void* p, uint32_t dt, int64_t n) {
    RadTensor t{};
    t.data      = p;
    t.dtype     = dt;
    t.rank      = 1;
    t.shape[0]  = n;
    t.stride[0] = 1;
    return t;
}

RadParam p_i(const char* k, int64_t v) {
    RadParam p{};
    p.key  = k;
    p.kind = RAD_P_INT;
    p.ival = v;
    return p;
}

RadParam p_f(const char* k, double v) {
    RadParam p{};
    p.key  = k;
    p.kind = RAD_P_F64;
    p.dval = v;
    return p;
}

RadParam p_s(const char* k, const char* s) {
    RadParam p{};
    p.key  = k;
    p.kind = RAD_P_STR;
    p.sval = s;
    return p;
}

const RadKernelInfo* find_ref_op(const char* op_name) {
    using CountFn = int (*)(void);
    using AtFn    = const RadKernelInfo* (*)(int);
    static void*   handle   = nullptr;
    static CountFn count_fn = nullptr;
    static AtFn    at_fn    = nullptr;
    if (!handle) {
        const char* home = std::getenv("RADIANCE_HOME");
        std::string path = home ? (std::string(home) + "/kernels/libref.so") : "libref.so";
        handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!handle) return nullptr;
        count_fn = reinterpret_cast<CountFn>(dlsym(handle, "rad_kernel_count"));
        at_fn    = reinterpret_cast<AtFn>(dlsym(handle, "rad_kernel_at"));
    }
    if (!count_fn || !at_fn) return nullptr;
    const int n = count_fn();
    for (int i = 0; i < n; ++i) {
        const RadKernelInfo* k = at_fn(i);
        if (k && k->op && std::strcmp(k->op, op_name) == 0) return k;
    }
    return nullptr;
}

std::vector<RadNpackRingSlotDesc> build_golden_ring_descs() {
    using namespace npack_golden;
    std::vector<RadNpackRingSlotDesc> d(4);
    auto fill = [&](size_t r, const uint64_t* htk, const int32_t* hts,
                    const uint16_t* act, const float* idf, const uint16_t* wk,
                    const uint16_t* wv, const uint16_t* kvk, const uint16_t* kvv,
                    float sg, float bg, float eeps, float knull, float ksc, float keps) {
        RadNpackRingSlotDesc x{};
        x.eng_ht_keys       = (uint64_t)(uintptr_t)htk;
        x.eng_ht_slots      = (uint64_t)(uintptr_t)hts;
        x.eng_active_table  = (uint64_t)(uintptr_t)act;
        x.eng_inv_freq      = (uint64_t)(uintptr_t)idf;
        x.eng_w_k_bus       = (uint64_t)(uintptr_t)wk;
        x.eng_w_v_bus       = (uint64_t)(uintptr_t)wv;
        x.kv_keys           = (uint64_t)(uintptr_t)kvk;
        x.kv_values         = (uint64_t)(uintptr_t)kvv;
        x.flags             = kRadNpackRingHasEngram | kRadNpackRingHasKvmem;
        x.eng_ht_cap        = kHtCap;
        x.eng_n_active      = kNAct;
        x.eng_d_e           = kDe;
        x.eng_max_hits      = 8u;
        x.eng_s_gate        = sg;
        x.eng_b_gate        = bg;
        x.eng_eps           = eeps;
        x.kv_num_slots      = kMKv;
        x.kv_eff_null_logit = knull;
        x.kv_eff_scale      = ksc;
        x.kv_eps            = keps;
        x.ring_weight       = 1.0f;
        d[r] = x;
    };
    fill(0, kR0HtKeys, kR0HtSlots, kR0ActTab, kR0InvFreq, kR0WkBus, kR0WvBus, kR0KvKeys, kR0KvVals,
         kR0EngSGate, kR0EngBGate, kR0EngEps, kR0KvNull, kR0KvScale, kR0KvEps);
    fill(1, kR1HtKeys, kR1HtSlots, kR1ActTab, kR1InvFreq, kR1WkBus, kR1WvBus, kR1KvKeys, kR1KvVals,
         kR1EngSGate, kR1EngBGate, kR1EngEps, kR1KvNull, kR1KvScale, kR1KvEps);
    fill(2, kR2HtKeys, kR2HtSlots, kR2ActTab, kR2InvFreq, kR2WkBus, kR2WvBus, kR2KvKeys, kR2KvVals,
         kR2EngSGate, kR2EngBGate, kR2EngEps, kR2KvNull, kR2KvScale, kR2KvEps);
    fill(3, kR3HtKeys, kR3HtSlots, kR3ActTab, kR3InvFreq, kR3WkBus, kR3WvBus, kR3KvKeys, kR3KvVals,
         kR3EngSGate, kR3EngBGate, kR3EngEps, kR3KvNull, kR3KvScale, kR3KvEps);
    return d;
}

}  /* namespace */

/* 1. Direct CPU reference vs PyTorch ring_bus_modules.py golden vectors (all 9 scenarios!). */
TEST(npack_cpu_ref_pytorch_golden_parity) {
    using namespace npack_golden;
    const auto descs = build_golden_ring_descs();

    std::vector<float>    q_out(kM * kDRing, -1.0f);
    std::vector<float>    rms_out(kM, -1.0f);
    std::vector<float>    v_out(kM * kDRing, -1.0f);
    std::vector<uint32_t> v_act(kM, 99u);
    std::vector<uint16_t> h_io(kHIn, kHIn + kM * kHc * kDCore);

    npack_socket_project_q(
        h_io.data(), ElemDtype::BF16, kHc * kDCore,
        kHcRead, kMuS,
        kWQueryOut, ElemDtype::BF16, kDCore,
        kOnRows, kSeqActive, kMaxSeqs,
        q_out.data(), kDRing, rms_out.data(),
        kM, kDCore, kHc, kDRing, /*normalize_q=*/true);

    float max_q_diff = 0.0f, max_rms_diff = 0.0f;
    for (size_t i = 0; i < q_out.size(); ++i)
        max_q_diff = std::max(max_q_diff, std::fabs(q_out[i] - kQRef[i]));
    for (size_t i = 0; i < rms_out.size(); ++i)
        max_rms_diff = std::max(max_rms_diff, std::fabs(rms_out[i] - kRmsRef[i]));
    CHECK(max_q_diff < 1e-5f);
    CHECK(max_rms_diff < 1e-5f);

    npack_bus_eval(
        q_out.data(), kDRing,
        kProbeKeys, kMaxProbes, kMaxProbes,
        descs.data(), 4u,
        kOnRows, kSeqActive, kMaxSeqs,
        kRowScalesF16,
        v_out.data(), kDRing, v_act.data(),
        kM, kDRing, /*bus_norm_cap=*/0.0f);

    float max_v_diff = 0.0f;
    for (uint32_t m = 0; m < kM; ++m) {
        CHECK_EQ(v_act[m], kVActRef[m]);
        for (uint32_t j = 0; j < kDRing; ++j) {
            max_v_diff = std::max(max_v_diff, std::fabs(v_out[m * kDRing + j] - kVRef[m * kDRing + j]));
        }
    }
    CHECK(max_v_diff < 1e-5f);

    npack_socket_inject_v(
        h_io.data(), kHc * kDCore,
        v_out.data(), kDRing, rms_out.data(), v_act.data(),
        kWValueIn, ElemDtype::BF16, kDRing,
        kStreamScale, kOnRows, kSeqActive, kMaxSeqs,
        kM, kDCore, kHc, kDRing, kRho);

    float max_h_diff_active = 0.0f;
    for (uint32_t m = 0; m < kM; ++m) {
        const size_t base = (size_t)m * kHc * kDCore;
        if (kVActRef[m] == 0u) {
            /* Silent / gated-off rows MUST be bit-for-bit identical (0.000000)! */
            for (size_t i = 0; i < kHc * kDCore; ++i) {
                CHECK_EQ(h_io[base + i], kHIn[base + i]);
                CHECK_EQ(h_io[base + i], kHOutRef[base + i]);
            }
        } else {
            for (size_t i = 0; i < kHc * kDCore; ++i) {
                const float d = std::fabs(rad_npack_bf16_to_f32(h_io[base + i]) -
                                          rad_npack_bf16_to_f32(kHOutRef[base + i]));
                max_h_diff_active = std::max(max_h_diff_active, d);
            }
        }
    }
    CHECK(max_h_diff_active < 1e-3f);

    /* Row 7 extreme residual norm cap invariant: ||delta_{s,c}||_2 <= rho * ||h_{s,c}||_2 per stream. */
    for (uint32_t c = 0; c < kHc; ++c) {
        const size_t base = (size_t)7u * kHc * kDCore + (size_t)c * kDCore;
        double h2 = 0.0, d2 = 0.0;
        for (uint32_t i = 0; i < kDCore; ++i) {
            const double hv = rad_npack_bf16_to_f32(kHIn[base + i]);
            const double nv = rad_npack_bf16_to_f32(h_io[base + i]);
            h2 += hv * hv;
            d2 += (nv - hv) * (nv - hv);
        }
        const double h_norm = std::sqrt(h2);
        const double d_norm = std::sqrt(d2);
        /* Within BF16 rounding tolerance of rho * ||h||_2, and strictly triggered near cap. */
        CHECK(d_norm <= (double)kRho * h_norm * 1.02 + 1e-2);
        CHECK(d_norm >= (double)kRho * h_norm * 0.90);
    }

    /* CAST gate parity: full-stream (2 gates: pos & neg) and pooled-stream (1 gate: pos). */
    std::vector<uint32_t> on_cast(kM * 2u, 0u);
    on_cast[0] = 0u;
    on_cast[1] = rad_npack_pack_on_w1(2u, kRadNpackPhasePrefillLast);
    /* Row 1 is decode: must NOT overwrite seq_active[2]! */
    on_cast[2] = 0u;
    on_cast[3] = rad_npack_pack_on_w1(2u, kRadNpackPhaseDecode);

    std::vector<uint32_t> seq_act(kMaxSeqs, 0x0002u); /* bit 1 initially set, must be cleared by gate 1 */
    RadNpackCastGateParam gps_full[2] = {
        { 0.5f, 0u, 0u, 0u },
        { 0.5f, 1u, 0u, 0u },
    };
    std::vector<float> scores_full(kM * 2u, -9.0f);
    npack_cast_gate(
        kHIn, ElemDtype::BF16, kHc * kDCore,
        kVFull, kHc * kDCore, kMuFull, kHc * kDCore,
        gps_full, 2u, on_cast.data(), seq_act.data(), kMaxSeqs,
        nullptr, scores_full.data(), 2u, kM, kDCore, kHc, kHc * kDCore);
    CHECK(std::fabs(scores_full[0] - kScFull[0]) < 1e-5f);
    CHECK(std::fabs(scores_full[1] - kScFull[1]) < 1e-5f);
    CHECK_EQ(scores_full[2], 0.0f);
    CHECK_EQ(seq_act[2], 0x0001u); /* bit 0 latched ON, bit 1 cleared OFF */

    RadNpackCastGateParam gp_pool = { 0.5f, 3u, 0u, 0u };
    std::vector<float> scores_pool(kM, -9.0f);
    npack_cast_gate(
        kHIn, ElemDtype::BF16, kHc * kDCore,
        kVPool, kDCore, kMuPool, kDCore,
        &gp_pool, 1u, on_cast.data(), seq_act.data(), kMaxSeqs,
        nullptr, scores_pool.data(), 1u, kM, kDCore, kHc, kDCore);
    CHECK(std::fabs(scores_pool[0] - kScPool[0]) < 1e-5f);
    CHECK_EQ(seq_act[2], 0x0009u); /* preserved bit 0, latched bit 3 ON */
}

/* 2. libref.so ABI dispatch parity (including normalize=0 fused path + bus_norm_cap). */
TEST(npack_libref_abi_dispatch_parity) {
    using namespace npack_golden;
    const RadKernelInfo* kq  = find_ref_op("hc_npack_socket_q");
    const RadKernelInfo* kb  = find_ref_op("hc_npack_bus_eval");
    const RadKernelInfo* ki  = find_ref_op("hc_npack_socket_inject");
    const RadKernelInfo* kcg = find_ref_op("hc_npack_cast_gate");
    CHECK(kq != nullptr);
    CHECK(kb != nullptr);
    CHECK(ki != nullptr);
    CHECK(kcg != nullptr);

    const auto descs = build_golden_ring_descs();
    std::vector<uint32_t> desc_u32(descs.size() * kRadNpackRingDescWords);
    std::memcpy(desc_u32.data(), descs.data(), descs.size() * sizeof(RadNpackRingSlotDesc));

    std::vector<uint16_t> h_io(kHIn, kHIn + kM * kHc * kDCore);
    std::vector<float>    q_raw(kM * kDRing, 0.0f);
    std::vector<float>    rms(kM, 0.0f);
    std::vector<float>    v_bus(kM * kDRing, 0.0f);
    std::vector<uint32_t> v_act(kM, 0u);
    std::vector<uint32_t> on_rows(kOnRows, kOnRows + kM * 2u);
    std::vector<uint32_t> seq_act(kSeqActive, kSeqActive + kMaxSeqs);
    std::vector<uint16_t> scales(kRowScalesF16, kRowScalesF16 + kMaxSeqs * 16u);
    std::vector<int64_t>  pk_i64(kM * kMaxProbes);
    std::memcpy(pk_i64.data(), kProbeKeys, kM * kMaxProbes * sizeof(uint64_t));

    /* Test normalize=0 in K1 feeding K2 LDS L2-norm -> must match normalize=1 golden! */
    RadTensor tq_opds[8] = {
        make_t2(h_io.data(), RAD_BF16, kM, kHc * kDCore),
        make_t1(const_cast<float*>(kHcRead), RAD_F32, kHc),
        make_t1(const_cast<float*>(kMuS), RAD_F32, kDCore),
        make_t2(const_cast<uint16_t*>(kWQueryOut), RAD_BF16, kDRing, kDCore),
        make_t2(on_rows.data(), RAD_U32, kM, 2),
        make_t1(seq_act.data(), RAD_U32, kMaxSeqs),
        make_t2(q_raw.data(), RAD_F32, kM, kDRing),
        make_t1(rms.data(), RAD_F32, kM),
    };
    RadParam pq[7] = {
        p_i("M", kM), p_i("d_core", kDCore), p_i("hc", kHc), p_i("d_ring", kDRing),
        p_i("max_seqs", kMaxSeqs), p_i("normalize", 0), p_s("dtype", "bf16"),
    };
    RadArgs aq{}; aq.t = tq_opds; aq.n_t = 8; aq.p = pq; aq.n_p = 7;
    CHECK_EQ(kq->launch(&aq, nullptr), RAD_OK);

    RadTensor tb_opds[8] = {
        make_t2(q_raw.data(), RAD_F32, kM, kDRing),
        make_t2(pk_i64.data(), RAD_I64, kM, kMaxProbes),
        make_t2(desc_u32.data(), RAD_U32, 4, kRadNpackRingDescWords),
        make_t2(on_rows.data(), RAD_U32, kM, 2),
        make_t1(seq_act.data(), RAD_U32, kMaxSeqs),
        make_t2(scales.data(), RAD_F16, kMaxSeqs, 16),
        make_t2(v_bus.data(), RAD_F32, kM, kDRing),
        make_t1(v_act.data(), RAD_U32, kM),
    };
    RadParam pb[7] = {
        p_i("M", kM), p_i("d_ring", kDRing), p_i("n_rings", 4),
        p_i("max_probes", kMaxProbes), p_i("max_seqs", kMaxSeqs),
        p_f("bus_norm_cap", 0.0), p_s("dtype", "bf16"),
    };
    RadArgs ab{}; ab.t = tb_opds; ab.n_t = 8; ab.p = pb; ab.n_p = 7;
    CHECK_EQ(kb->launch(&ab, nullptr), RAD_OK);

    for (uint32_t m = 0; m < kM; ++m) CHECK_EQ(v_act[m], kVActRef[m]);
    float max_vd = 0.0f;
    for (size_t i = 0; i < v_bus.size(); ++i)
        max_vd = std::max(max_vd, std::fabs(v_bus[i] - kVRef[i]));
    CHECK(max_vd < 1e-5f);

    RadTensor ti_opds[8] = {
        make_t2(h_io.data(), RAD_BF16, kM, kHc * kDCore),
        make_t2(v_bus.data(), RAD_F32, kM, kDRing),
        make_t1(rms.data(), RAD_F32, kM),
        make_t1(v_act.data(), RAD_U32, kM),
        make_t2(const_cast<uint16_t*>(kWValueIn), RAD_BF16, kDCore, kDRing),
        make_t1(const_cast<float*>(kStreamScale), RAD_F32, kHc),
        make_t2(on_rows.data(), RAD_U32, kM, 2),
        make_t1(seq_act.data(), RAD_U32, kMaxSeqs),
    };
    RadParam pi[7] = {
        p_i("M", kM), p_i("d_core", kDCore), p_i("hc", kHc), p_i("d_ring", kDRing),
        p_i("max_seqs", kMaxSeqs), p_f("norm_cap_rho", kRho), p_s("dtype", "bf16"),
    };
    RadArgs ai{}; ai.t = ti_opds; ai.n_t = 8; ai.p = pi; ai.n_p = 7;
    CHECK_EQ(ki->launch(&ai, nullptr), RAD_OK);

    for (uint32_t m = 0; m < kM; ++m) {
        const size_t base = (size_t)m * kHc * kDCore;
        if (kVActRef[m] == 0u) {
            for (size_t i = 0; i < kHc * kDCore; ++i) CHECK_EQ(h_io[base + i], kHIn[base + i]);
        } else {
            for (size_t i = 0; i < kHc * kDCore; ++i) {
                const float d = std::fabs(rad_npack_bf16_to_f32(h_io[base + i]) -
                                          rad_npack_bf16_to_f32(kHOutRef[base + i]));
                CHECK(d < 1e-3f);
            }
        }
    }

    /* Bus-space pre-clamp test: bus_norm_cap = 0.25 must strictly cap ||v_bus[m]||_2 <= 0.25! */
    pb[5] = p_f("bus_norm_cap", 0.25);
    CHECK_EQ(kb->launch(&ab, nullptr), RAD_OK);
    for (uint32_t m = 0; m < kM; ++m) {
        double ss = 0.0;
        for (uint32_t j = 0; j < kDRing; ++j) {
            const double v = v_bus[m * kDRing + j];
            ss += v * v;
        }
        CHECK(std::sqrt(ss) <= 0.25 + 1e-5);
    }

    /* Ranged-M band test (RAD_RANGE("M", 1, 1024) with live tensor rows kM < 1024):
     * Must accept live rows <= Mband and reject live rows > Mband with RAD_E_SHAPE! */
    pq[0] = p_i("M", 1024);
    pb[0] = p_i("M", 1024);
    pb[5] = p_f("bus_norm_cap", 0.0);
    pi[0] = p_i("M", 1024);
    CHECK_EQ(kq->launch(&aq, nullptr), RAD_OK);
    CHECK_EQ(kb->launch(&ab, nullptr), RAD_OK);
    CHECK_EQ(ki->launch(&ai, nullptr), RAD_OK);
    pq[0] = p_i("M", kM - 1);
    pb[0] = p_i("M", kM - 1);
    pi[0] = p_i("M", kM - 1);
    CHECK_EQ(kq->launch(&aq, nullptr), RAD_E_SHAPE);
    CHECK_EQ(kb->launch(&ab, nullptr), RAD_E_SHAPE);
    CHECK_EQ(ki->launch(&ai, nullptr), RAD_E_SHAPE);
}

/* 3. Hostile boundary, strided padding, corrupted hash table, and error-path tests (ASan/UBSan). */
TEST(npack_hostile_boundaries_and_sanitizer_safety) {
    /* (a) Corrupted hash table: non-pow2 cap, full table with zero empty buckets, OOB slot_id. */
    uint64_t bad_keys[4] = { 11ull, 22ull, 33ull, 44ull }; /* 0 empty buckets! */
    int32_t  bad_slots[4] = { 1, 999, -5, 2 };
    CHECK_EQ(rad_npack_ht_probe(bad_keys, bad_slots, 3u, 4u, 11ull), 0);  /* non-pow2 */
    CHECK_EQ(rad_npack_ht_probe(bad_keys, bad_slots, 4u, 4u, 99ull), 0);  /* full table miss -> terminates! */
    CHECK_EQ(rad_npack_ht_probe(bad_keys, bad_slots, 4u, 4u, 22ull), 0);  /* slot 999 > n_active -> 0 */
    CHECK_EQ(rad_npack_ht_probe(bad_keys, bad_slots, 4u, 4u, 33ull), 0);  /* negative slot -> 0 */
    CHECK_EQ(rad_npack_ht_probe(bad_keys, bad_slots, 4u, 4u, 44ull), 2);  /* valid slot -> 2 */
    CHECK_EQ(rad_npack_ht_probe(bad_keys, bad_slots, 4u, 4u, 0ull),  0);  /* key 0 sentinel -> 0 */

    /* (b) Strided rows with guard sentinels + non-multiple-of-8 dims (d_core=13, hc=3, d_ring=7). */
    const uint32_t M = 3, d_core = 13, hc = 3, d_ring = 7, max_seqs = 4;
    const size_t h_ld = hc * d_core + 5; /* misaligned non-trivial pitch */
    const size_t q_ld = d_ring + 3;
    const uint16_t kSentinel = 0x55AAu;
    std::vector<uint16_t> h(M * h_ld, kSentinel);
    for (uint32_t m = 0; m < M; ++m)
        for (uint32_t i = 0; i < hc * d_core; ++i)
            h[m * h_ld + i] = rad_npack_f32_to_bf16(0.1f * (float)((m + 1) * (i + 1) % 11) - 0.4f);

    std::vector<float> hc_read = { 0.25f, 0.50f, 0.25f };
    std::vector<float> mu_s(d_core, 0.05f);
    std::vector<uint16_t> wq(d_ring * d_core, rad_npack_f32_to_bf16(0.2f));
    std::vector<uint16_t> wv(d_core * d_ring, rad_npack_f32_to_bf16(0.2f));
    std::vector<float> ss = { 1.0f, 0.5f, 0.0f }; /* stream 2 scale 0 -> untouched! */
    std::vector<uint32_t> on_rows = {
        rad_npack_pack_on_w0(1u, 1u), rad_npack_pack_on_w1(0u, kRadNpackPhaseDecode),
        rad_npack_pack_on_w0(0u, 0u), rad_npack_pack_on_w1(1u, kRadNpackPhaseDecode),
        rad_npack_pack_on_w0(1u, 0u), rad_npack_pack_on_w1(99u, kRadNpackPhaseDecode), /* seq_slot OOB -> inactive */
    };
    std::vector<uint32_t> seq_act(max_seqs, 0xFFFFu);
    std::vector<float> q_bus(M * q_ld, -7.0f);
    std::vector<float> rms(M, -7.0f);

    npack_socket_project_q(
        h.data(), ElemDtype::BF16, h_ld,
        hc_read.data(), mu_s.data(),
        wq.data(), ElemDtype::BF16, d_core,
        on_rows.data(), seq_act.data(), max_seqs,
        q_bus.data(), q_ld, rms.data(),
        M, d_core, hc, d_ring, true);

    /* Guard columns in q_bus MUST be untouched! */
    for (uint32_t m = 0; m < M; ++m)
        for (size_t j = d_ring; j < q_ld; ++j) CHECK_EQ(q_bus[m * q_ld + j], -7.0f);
    CHECK(rms[0] > 0.0f);
    CHECK_EQ(rms[1], 0.0f);
    CHECK_EQ(rms[2], 0.0f);

    std::vector<float> v_bus(M * q_ld, 0.5f);
    std::vector<uint32_t> v_act = { 1u, 1u, 1u };
    const auto h_before = h;
    npack_socket_inject_v(
        h.data(), h_ld, v_bus.data(), q_ld, rms.data(), v_act.data(),
        wv.data(), ElemDtype::BF16, d_ring, ss.data(),
        on_rows.data(), seq_act.data(), max_seqs,
        M, d_core, hc, d_ring, 0.35f);

    /* Guard padding, silent rows 1 & 2, and stream 2 (scale=0) MUST be bit-identical! */
    for (uint32_t m = 0; m < M; ++m)
        for (size_t i = hc * d_core; i < h_ld; ++i) CHECK_EQ(h[m * h_ld + i], kSentinel);
    for (uint32_t i = 0; i < hc * d_core; ++i) {
        CHECK_EQ(h[1 * h_ld + i], h_before[1 * h_ld + i]);
        CHECK_EQ(h[2 * h_ld + i], h_before[2 * h_ld + i]);
    }
    for (uint32_t i = 0; i < d_core; ++i) {
        CHECK_EQ(h[0 * h_ld + 2 * d_core + i], h_before[0 * h_ld + 2 * d_core + i]);
    }

    /* (c) M == 0 returns RAD_OK and invalid params return RAD_E_* cleanly. */
    const RadKernelInfo* kq  = find_ref_op("hc_npack_socket_q");
    const RadKernelInfo* kb  = find_ref_op("hc_npack_bus_eval");
    const RadKernelInfo* ki  = find_ref_op("hc_npack_socket_inject");
    const RadKernelInfo* kcg = find_ref_op("hc_npack_cast_gate");
    CHECK(kq && kb && ki && kcg);

    RadArgs bad{};
    CHECK_EQ(kq->launch(&bad, nullptr), RAD_E_INVAL);
    CHECK_EQ(kb->launch(&bad, nullptr), RAD_E_INVAL);
    CHECK_EQ(ki->launch(&bad, nullptr), RAD_E_INVAL);
    CHECK_EQ(kcg->launch(&bad, nullptr), RAD_E_INVAL);

    /* Duplicate seq_slot in CAST gate: last PREFILL_LAST row wins! */
    std::vector<float> hf(2 * 8, 0.0f);
    for (int i = 0; i < 8; ++i) { hf[i] = 1.0f; hf[8 + i] = -1.0f; }
    std::vector<float> vg(8, 1.0f), mg(8, 0.0f);
    RadNpackCastGateParam gp = { 0.5f, 0u, kRadNpackCastFlagClearOther, 0u };
    std::vector<uint32_t> on_dup = {
        0u, rad_npack_pack_on_w1(1u, kRadNpackPhasePrefillLast),
        0u, rad_npack_pack_on_w1(1u, kRadNpackPhasePrefillLast),
    };
    std::vector<uint32_t> sa_dup(4, 0x00FFu);
    npack_cast_gate(hf.data(), ElemDtype::F32, 8, vg.data(), 8, mg.data(), 8,
                    &gp, 1u, on_dup.data(), sa_dup.data(), 4u, nullptr, nullptr, 0,
                    2u, 8u, 1u, 8u);
    CHECK_EQ(sa_dup[1], 0u); /* Row 1 (-1) overwrote Row 0 (+1) and cleared other bits */
}

/* 4. Optional full Qwen4-scale PyTorch binary golden check (when NPACK_GOLDEN_BIN is set). */
TEST(npack_optional_full_qwen4_pytorch_golden) {
    const char* path = std::getenv("NPACK_GOLDEN_BIN");
    if (!path || !path[0]) return;

    std::ifstream f(path, std::ios::binary);
    CHECK(f.good());

    uint32_t hdr[10] = {};
    float rho = 0.0f;
    f.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
    f.read(reinterpret_cast<char*>(&rho), sizeof(rho));
    const uint32_t M = hdr[0], d_core = hdr[1], hc = hdr[2], d_ring = hdr[3];
    const uint32_t d_e = hdr[4], m_kv = hdr[5], n_act = hdr[6], ht_cap = hdr[7];
    const uint32_t max_probes = hdr[8], max_seqs = hdr[9];

    auto rd_vec = [&](auto& v, size_t n) {
        v.resize(n);
        f.read(reinterpret_cast<char*>(v.data()), (std::streamsize)(n * sizeof(v[0])));
        CHECK(f.good());
    };
    std::vector<uint16_t> h_in, wq, wv, scales, h_out_ref;
    std::vector<float> hc_read, mu_s, ss, q_ref, rms_ref, v_ref, v_full, mu_full, sc_full, v_pool, mu_pool, sc_pool;
    std::vector<uint64_t> probe_keys;
    std::vector<uint32_t> on_rows, seq_active, v_act_ref;
    rd_vec(h_in, M * hc * d_core);
    rd_vec(hc_read, hc);
    rd_vec(mu_s, d_core);
    rd_vec(wq, d_ring * d_core);
    rd_vec(wv, d_core * d_ring);
    rd_vec(ss, hc);
    rd_vec(probe_keys, M * max_probes);
    rd_vec(on_rows, M * 2u);
    rd_vec(seq_active, max_seqs);
    rd_vec(scales, max_seqs * 16u);
    rd_vec(q_ref, M * d_ring);
    rd_vec(rms_ref, M);
    rd_vec(v_ref, M * d_ring);
    rd_vec(v_act_ref, M);
    rd_vec(h_out_ref, M * hc * d_core);
    rd_vec(v_full, 2u * hc * d_core);
    rd_vec(mu_full, 2u * hc * d_core);
    rd_vec(sc_full, 2u);
    rd_vec(v_pool, d_core);
    rd_vec(mu_pool, d_core);
    rd_vec(sc_pool, 1u);

    struct RingBuf {
        std::vector<uint64_t> ht_keys;
        std::vector<int32_t>  ht_slots;
        std::vector<uint16_t> act, wk, wv, kvk, kvv;
        std::vector<float>    idf;
    };
    std::vector<RingBuf> rbufs(4);
    std::vector<RadNpackRingSlotDesc> descs(4);
    for (int r = 0; r < 4; ++r) {
        float prm[7] = {};
        f.read(reinterpret_cast<char*>(prm), sizeof(prm));
        rd_vec(rbufs[r].ht_keys, ht_cap);
        rd_vec(rbufs[r].ht_slots, ht_cap);
        rd_vec(rbufs[r].act, n_act * d_e);
        rd_vec(rbufs[r].idf, 1u + n_act);
        rd_vec(rbufs[r].wk, d_ring * d_e);
        rd_vec(rbufs[r].wv, d_ring * d_e);
        rd_vec(rbufs[r].kvk, m_kv * d_ring);
        rd_vec(rbufs[r].kvv, m_kv * d_ring);

        RadNpackRingSlotDesc x{};
        x.eng_ht_keys       = (uint64_t)(uintptr_t)rbufs[r].ht_keys.data();
        x.eng_ht_slots      = (uint64_t)(uintptr_t)rbufs[r].ht_slots.data();
        x.eng_active_table  = (uint64_t)(uintptr_t)rbufs[r].act.data();
        x.eng_inv_freq      = (uint64_t)(uintptr_t)rbufs[r].idf.data();
        x.eng_w_k_bus       = (uint64_t)(uintptr_t)rbufs[r].wk.data();
        x.eng_w_v_bus       = (uint64_t)(uintptr_t)rbufs[r].wv.data();
        x.kv_keys           = (uint64_t)(uintptr_t)rbufs[r].kvk.data();
        x.kv_values         = (uint64_t)(uintptr_t)rbufs[r].kvv.data();
        x.flags             = kRadNpackRingHasEngram | kRadNpackRingHasKvmem;
        x.eng_ht_cap        = ht_cap;
        x.eng_n_active      = n_act;
        x.eng_d_e           = d_e;
        x.eng_max_hits      = 8u;
        x.eng_s_gate        = prm[0];
        x.eng_b_gate        = prm[1];
        x.eng_eps           = prm[2];
        x.kv_num_slots      = m_kv;
        x.kv_eff_null_logit = prm[3];
        x.kv_eff_scale      = prm[4];
        x.kv_eps            = prm[5];
        x.ring_weight       = prm[6];
        descs[r] = x;
    }

    std::vector<float> q_out(M * d_ring), rms_out(M), v_out(M * d_ring);
    std::vector<uint32_t> v_act(M);
    std::vector<uint16_t> h_io = h_in;

    npack_socket_project_q(h_io.data(), ElemDtype::BF16, hc * d_core, hc_read.data(), mu_s.data(),
                           wq.data(), ElemDtype::BF16, d_core, on_rows.data(), seq_active.data(),
                           max_seqs, q_out.data(), d_ring, rms_out.data(), M, d_core, hc, d_ring, true);
    npack_bus_eval(q_out.data(), d_ring, probe_keys.data(), max_probes, max_probes,
                   descs.data(), 4u, on_rows.data(), seq_active.data(), max_seqs, scales.data(),
                   v_out.data(), d_ring, v_act.data(), M, d_ring, 0.0f);
    npack_socket_inject_v(h_io.data(), hc * d_core, v_out.data(), d_ring, rms_out.data(), v_act.data(),
                          wv.data(), ElemDtype::BF16, d_ring, ss.data(), on_rows.data(),
                          seq_active.data(), max_seqs, M, d_core, hc, d_ring, rho);

    float max_q = 0.0f, max_v = 0.0f, max_h = 0.0f;
    for (size_t i = 0; i < q_out.size(); ++i) max_q = std::max(max_q, std::fabs(q_out[i] - q_ref[i]));
    for (size_t i = 0; i < v_out.size(); ++i) max_v = std::max(max_v, std::fabs(v_out[i] - v_ref[i]));
    for (uint32_t m = 0; m < M; ++m) {
        CHECK_EQ(v_act[m], v_act_ref[m]);
        const size_t base = (size_t)m * hc * d_core;
        if (v_act_ref[m] == 0u) {
            for (size_t i = 0; i < hc * d_core; ++i) CHECK_EQ(h_io[base + i], h_in[base + i]);
        } else {
            for (size_t i = 0; i < hc * d_core; ++i) {
                max_h = std::max(max_h, std::fabs(rad_npack_bf16_to_f32(h_io[base + i]) -
                                                  rad_npack_bf16_to_f32(h_out_ref[base + i])));
            }
        }
    }
    CHECK(max_q < 1e-5f);
    CHECK(max_v < 1e-5f);
    CHECK(max_h < 1e-3f);
}

RAD_TEST_MAIN()
