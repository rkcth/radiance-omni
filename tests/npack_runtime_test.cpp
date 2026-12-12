/* npack_runtime_test.cpp -- End-to-end host/CPU tests for NpackRuntime, fixed-address
 * RadNpackRuntimeView registration, derive.cpp staging (prefill, chunked prefill, prefix-cache
 * hit, decode, DFlash2 speculative tree), and full 4-kernel execution on real/synthetic .nsock +
 * .npack fixtures.
 *
 * OMNI-ONLY — DO NOT UPSTREAM
 */
#include "rad_test.h"

#include "npack_cpu_ref.h"
#include "npack_runtime.h"
#include "rad_core.h"
#include "sched/derive.h"
#include "server/oai.h"
#include "util/json.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace rad;

namespace {

uint16_t f32_to_bf16(float v) {
    return rad_npack_f32_to_bf16(v);
}

/* Create a small self-contained synthetic .nsock + .npack pair on disk (under /tmp) so tests
 * pass hermetically in any environment without requiring external model fixtures. */
struct TempFixture {
    std::string dir;
    std::string nsock_path;
    std::string npack_path;

    static constexpr int64_t kDCore = 32;
    static constexpr int64_t kDRing = 512;
    static constexpr int64_t kHc    = 4;
    static constexpr int64_t kSlots = 2;
    static constexpr int64_t kDe    = 8;
    static constexpr int64_t kKvM   = 4;
    static constexpr int64_t kCap   = 16;
    static constexpr int64_t kNAct  = 2;

    ~TempFixture() {
        if (!dir.empty()) {
            std::error_code ec;
            std::filesystem::remove_all(dir, ec);
        }
    }

    bool build(uint64_t target_key_exact) {
        dir = "/tmp/rad_npack_rt_test_" + std::to_string((unsigned long long)reinterpret_cast<uintptr_t>(this));
        std::filesystem::create_directories(dir);
        nsock_path = dir + "/test.nsock";
        npack_path = dir + "/test.npack";

        const std::string anchor = "0123456789abcdef";

        /* 1. Build NSK1 socket */
        Json sm = Json::object();
        sm["format"]            = "NSK1";
        sm["format_major"]      = 1;
        sm["format_minor"]      = 1;
        sm["artifact_version"]  = 1;
        sm["model_arch_id"]     = "qwen4exp";
        sm["bus_anchor_sha256"] = anchor;
        sm["d_core"]            = kDCore;
        sm["d_ring"]            = kDRing;
        sm["n_hc"]              = kHc;
        sm["n_slots"]           = kSlots;
        sm["slot_layer_ids"]    = Json::array({ 7, 15 });
        sm["norm_cap_rho"]      = 0.15;
        sm["weight_dtype"]      = "bf16";

        std::vector<float> hc_read = { 0.25f, 0.25f, 0.25f, 0.25f };
        std::vector<float> mu(kDCore, 0.0f);
        std::vector<uint16_t> wq((size_t)(kDRing * kDCore), f32_to_bf16(0.0f));
        std::vector<uint16_t> wv((size_t)(kDCore * kDRing), f32_to_bf16(0.0f));
        const int64_t diag = std::min(kDRing, kDCore);
        for (int64_t i = 0; i < diag; ++i) {
            wq[(size_t)(i * kDCore + i)] = f32_to_bf16(1.0f);
            wv[(size_t)(i * kDRing + i)] = f32_to_bf16(1.0f);
        }
        std::vector<float> sscale = { 1.0f, 1.0f, 1.0f, 1.0f };

        std::vector<NpackTensorWrite> st;
        for (int64_t s = 0; s < kSlots; ++s) {
            const std::string p = "socket.s" + std::to_string(s) + ".";
            st.push_back({ p + "hc_read", NPK_DTYPE_F32, 0, { kHc }, hc_read.data(), hc_read.size() * 4 });
            st.push_back({ p + "mu", NPK_DTYPE_F32, 0, { kDCore }, mu.data(), mu.size() * 4 });
            st.push_back({ p + "w_query_out", NPK_DTYPE_BF16, 0, { kDRing, kDCore }, wq.data(), wq.size() * 2 });
            st.push_back({ p + "w_value_in", NPK_DTYPE_BF16, 0, { kDCore, kDRing }, wv.data(), wv.size() * 2 });
            st.push_back({ p + "stream_scale", NPK_DTYPE_F32, 0, { kHc }, sscale.data(), sscale.size() * 4 });
        }
        std::string err;
        const uint32_t sflags = NPK_FLAG_IS_SOCKET | NPK_FLAG_RING_BUS_512 | NPK_FLAG_PER_STREAM;
        if (npack_write_file(nsock_path, NpackKind::Nsk1, sm, st, sflags, 1, 1, &err) != RAD_OK) {
            return false;
        }

        /* 2. Build NPK1 ring pack with Engram + KVMem + CAST Gate (at L15) + FlowGate */
        Json pm = Json::object();
        pm["format"]            = "NPK1";
        pm["format_major"]      = 1;
        pm["format_minor"]      = 1;
        pm["artifact_version"]  = 1;
        pm["bus_anchor_sha256"] = anchor;
        pm["bus_dim"]           = kDRing;
        pm["d_ring"]            = kDRing;
        pm["n_slots"]           = kSlots;
        pm["weight_dtype"]      = "bf16";
        pm["engram"]            = Json::object({
            { "d_e", kDe },
            { "silence_eps", 0.05 },
            { "vocab", Json::object({
                { "num_active_slots", kNAct },
                { "table_cap", kCap },
                { "max_hits_per_token", 8 },
            }) },
        });
        pm["kvmem"] = Json::object({ { "num_slots", kKvM } });
        pm["cast_gate"] = Json::object({
            { "gate_layer", 15 },
            { "tau_gate", 0.25 },
            { "full_stream", true },
            { "dim", kHc * kDCore },
        });
        pm["flow_gate"] = Json::object({
            { "default_mask", 0 },
            { "fence_mask", 1 },
            { "think_mask", 0 },
            { "tool_call_mask", 1 },
            { "harness_mask", 1 },
            { "combine_or", 1 },
        });

        std::vector<uint64_t> ht_keys(kCap, 0);
        std::vector<int32_t>  ht_slots(kCap, 0);
        const size_t bucket = static_cast<size_t>(target_key_exact & (kCap - 1));
        ht_keys[bucket]  = target_key_exact;
        ht_slots[bucket] = 1;
        std::vector<float> inv_freq = { 0.0f, 1.0f, 1.0f };
        std::vector<uint16_t> act_tab((size_t)(kNAct * kDe), f32_to_bf16(0.5f));
        std::vector<uint16_t> wk((size_t)(kDRing * kDe), f32_to_bf16(0.25f));
        std::vector<uint16_t> wv_e((size_t)(kDRing * kDe), f32_to_bf16(0.25f));
        std::vector<float> eng_p = { 8.0f, 1.0f, 0.05f, 0.0f };

        std::vector<uint16_t> kv_k((size_t)(kKvM * kDRing), f32_to_bf16(0.25f));
        std::vector<uint16_t> kv_v((size_t)(kKvM * kDRing), f32_to_bf16(0.35f));
        std::vector<float> kv_p = { 0.5f, 16.0f, 0.05f, 0.0f };

        std::vector<float> cg_v((size_t)(kHc * kDCore), 0.0f);
        std::vector<float> cg_mu((size_t)(kHc * kDCore), 0.0f);
        cg_v[0] = 1.0f;

        std::vector<NpackTensorWrite> pt;
        pt.push_back({ "engram.ht_keys", NPK_DTYPE_U64, 0, { kCap }, ht_keys.data(), ht_keys.size() * 8 });
        pt.push_back({ "engram.ht_slots", NPK_DTYPE_I32, 0, { kCap }, ht_slots.data(), ht_slots.size() * 4 });
        pt.push_back({ "engram.inv_freq_scale", NPK_DTYPE_F32, 0, { kNAct + 1 }, inv_freq.data(), inv_freq.size() * 4 });
        pt.push_back({ "engram.active_table", NPK_DTYPE_BF16, 0, { kNAct, kDe }, act_tab.data(), act_tab.size() * 2 });
        for (int64_t s = 0; s < kSlots; ++s) {
            const std::string pe = "engram.s" + std::to_string(s) + ".";
            pt.push_back({ pe + "w_k_bus", NPK_DTYPE_BF16, 0, { kDRing, kDe }, wk.data(), wk.size() * 2 });
            pt.push_back({ pe + "w_v_bus", NPK_DTYPE_BF16, 0, { kDRing, kDe }, wv_e.data(), wv_e.size() * 2 });
            pt.push_back({ pe + "params", NPK_DTYPE_F32, 0, { 4 }, eng_p.data(), eng_p.size() * 4 });
            const std::string pk = "kvmem.s" + std::to_string(s) + ".";
            pt.push_back({ pk + "keys", NPK_DTYPE_BF16, 0, { kKvM, kDRing }, kv_k.data(), kv_k.size() * 2 });
            pt.push_back({ pk + "values", NPK_DTYPE_BF16, 0, { kKvM, kDRing }, kv_v.data(), kv_v.size() * 2 });
            pt.push_back({ pk + "params", NPK_DTYPE_F32, 0, { 4 }, kv_p.data(), kv_p.size() * 4 });
        }
        pt.push_back({ "cast_gate.v", NPK_DTYPE_F32, 0, { kHc * kDCore }, cg_v.data(), cg_v.size() * 4 });
        pt.push_back({ "cast_gate.mu", NPK_DTYPE_F32, 0, { kHc * kDCore }, cg_mu.data(), cg_mu.size() * 4 });

        const uint32_t pflags = NPK_FLAG_HAS_ENGRAM | NPK_FLAG_HAS_KVMEM | NPK_FLAG_HAS_CAST_GATE |
                                NPK_FLAG_VOCAB_EXACT_HT | NPK_FLAG_UTF8_DUAL_HASH |
                                NPK_FLAG_RING_BUS_512 | NPK_FLAG_FLOW_GATE;
        return npack_write_file(npack_path, NpackKind::Npk1, pm, pt, pflags, 1, 1, &err) == RAD_OK;
    }
};

}  /* namespace */

/* 1. Socket + Ring mount/unmount lifecycle, weak rad_get_npack_runtime registry, & fixed addresses. */
TEST(npack_runtime_mount_unmount_and_slot_registry) {
    const std::string_view parts[2] = { "PLAN", "." };
    const uint64_t key_plan = npack_hash_lexeme_ngram(parts, 2, 0);
    TempFixture fx;
    CHECK(fx.build(key_plan));

    constexpr int kSlot = 3;
    CHECK(rad_get_npack_runtime(kSlot) == nullptr);

    NpackRuntime rt;
    std::string err;
    std::vector<NpackRankTarget> targets = { { /*device_id=*/-1, /*build_slot=*/kSlot } };
    const int rc_sk = rt.load_socket(fx.nsock_path, "qwen4exp", TempFixture::kDCore, TempFixture::kHc, 40,
                                     targets, 32u, &err);
    if (rc_sk != RAD_OK) std::fprintf(stderr, "load_socket err: %s\n", err.c_str());
    CHECK_EQ(rc_sk, RAD_OK);
    if (rc_sk != RAD_OK) return;
    CHECK(rt.socket_loaded());
    CHECK_EQ(rt.n_rings_active(), 0u);

    const RadNpackRuntimeView* v = rad_get_npack_runtime(kSlot);
    CHECK(v != nullptr);
    CHECK_EQ(v->magic, RAD_NPACK_RUNTIME_VIEW_MAGIC);
    CHECK_EQ(v->d_core, (uint32_t)TempFixture::kDCore);
    CHECK_EQ(v->d_ring, (uint32_t)TempFixture::kDRing);
    CHECK_EQ(v->n_slots, (uint32_t)TempFixture::kSlots);
    const void* desc_ptr_before = v->slots[0].ring_descs;
    const void* seq_ptr_before  = v->seq_active;
    const uint64_t gen0 = rt.generation();

    CHECK_EQ(rt.mount_ring("test-ring", fx.npack_path, 1.0f, &err), RAD_OK);
    CHECK_EQ(rt.n_rings_active(), 1u);
    CHECK(rt.generation() > gen0);
    /* Fixed-address PassTape invariant: ring_descs and seq_active pointers MUST NOT move! */
    CHECK_EQ(v->slots[0].ring_descs, desc_ptr_before);
    CHECK_EQ(v->seq_active, seq_ptr_before);
    CHECK_EQ(v->n_cast_layers, 1u);
    CHECK_EQ(v->cast_layers[0].layer_idx, 15);
    CHECK_EQ(rt.resolve_ring_mask({ "test-ring" }), 1u);

    /* Unmount clears descriptor & bumps generation without moving fixed addresses. */
    const uint64_t gen1 = rt.generation();
    CHECK(rt.unmount_ring("test-ring"));
    CHECK_EQ(rt.n_rings_active(), 0u);
    CHECK(rt.generation() > gen1);
    CHECK_EQ(v->slots[0].ring_descs, desc_ptr_before);

    rt.clear();
    CHECK(rad_get_npack_runtime(kSlot) == nullptr);
}

/* 2. derive.cpp staging (npack_on_rows + npack_probe_keys) & full 4-kernel CPU reference execution. */
TEST(npack_runtime_derive_and_full_4kernel_cpu_execution) {
    const std::string_view parts[2] = { "PLAN", "." };
    const uint64_t key_plan = npack_hash_lexeme_ngram(parts, 2, 0);
    TempFixture fx;
    CHECK(fx.build(key_plan));

    NpackRuntime rt;
    std::string err;
    CHECK_EQ(rt.load_socket(fx.nsock_path, "qwen4exp", TempFixture::kDCore, TempFixture::kHc, 40,
                            { { -1, 4 } }, 16u, &err), RAD_OK);
    CHECK_EQ(rt.mount_ring("test-ring", fx.npack_path, 1.0f, &err), RAD_OK);

    NpackVocabRawBytes vrb;
    vrb.build_from_raw_table(
        { "<tool_call>", "PLAN", ".", "md", "</tool_call>", "hello", " world" },
        /*is_sentencepiece=*/false);
    rt.set_vocab_raw(std::move(vrb));

    /* Check derive_index registration. */
    const int idx_on = derive_index("npack_on_rows");
    const int idx_pk = derive_index("npack_probe_keys");
    CHECK(idx_on >= 0 && idx_pk >= 0);

    /* Two sequences in one batch:
     *   seq 0 (card=1, req_mask=1): "<tool_call>PLAN.md" (prefill, 4 tokens -> PrefillLast at tok 3)
     *   seq 1 (card=2, req_mask=0): "hello world" (stock request -> MUST get exact 0!) */
    Request r0{}, r1{};
    r0.prompt = { 0, 1, 2, 3 };
    r0.npack_req_mask = 1u;
    r1.prompt = { 5, 6 };
    r1.npack_req_mask = 0u;

    StepPlan plan{};
    plan.n_tok = 6;
    StepEntry e0{}; e0.req = &r0; e0.card = 1; e0.is_prefill = true; e0.ctx_len = 0; e0.n_tokens = 4;
    StepEntry e1{}; e1.req = &r1; e1.card = 2; e1.is_prefill = true; e1.ctx_len = 0; e1.n_tokens = 2;
    plan.e = { e0, e1 };

    const int32_t cu[3]   = { 0, 4, 6 };
    const int32_t pos[6]  = { 0, 1, 2, 3, 0, 1 };
    const int32_t toks[6] = { 0, 1, 2, 3, 5, 6 };

    DeriveInput in{};
    in.plan       = &plan;
    in.cu_seqlens = cu;
    in.positions  = pos;
    in.token_ids  = toks;
    in.n_tok      = 6;
    in.n_seq      = 2;
    in.npack_rt   = &rt;

    std::vector<int32_t> on_buf(6 * kRadNpackOnRowWords, 0);
    std::vector<int32_t> pk_buf(6 * kRadNpackMaxProbes * 2, 0);
    int64_t n_on = 0, n_pk = 0;
    CHECK_EQ(derive_row(idx_on)->fn(in, on_buf.data(), (int64_t)on_buf.size(), &n_on), RAD_OK);
    CHECK_EQ(derive_row(idx_pk)->fn(in, pk_buf.data(), (int64_t)pk_buf.size(), &n_pk), RAD_OK);
    CHECK_EQ(n_on, 6 * (int64_t)kRadNpackOnRowWords);
    CHECK_EQ(n_pk, 6 * (int64_t)kRadNpackMaxProbes * 2);

    const auto* uon = reinterpret_cast<const uint32_t*>(on_buf.data());
    const auto* upk = reinterpret_cast<const uint64_t*>(pk_buf.data());

    /* Early prefill rows (0..2) must mask out CAST-gated ring bit 0 (zero stale seq_active bleed!). */
    CHECK_EQ(uon[0 * 2 + 0] & 0xFFFFu, 0u);
    CHECK_EQ(uon[2 * 2 + 0] & 0xFFFFu, 0u);
    /* PrefillLast row (3): inside <tool_call>, active bit 0 ON + phase PrefillLast + seq_slot 1! */
    CHECK_EQ(uon[3 * 2 + 0] & 0xFFFFu, 1u);
    CHECK_EQ(rad_npack_on_seq_slot(uon[3 * 2 + 1]), 1u);
    CHECK_EQ(rad_npack_on_phase(uon[3 * 2 + 1]), kRadNpackPhasePrefillLast);
    /* Stock sequence rows (4..5): exact 0! */
    CHECK_EQ(uon[4 * 2 + 0], 0u);
    CHECK_EQ(uon[5 * 2 + 0], 0u);

    /* Token 2 (".") completed "PLAN" + "." -> probe keys row 2 MUST contain key_plan! */
    bool found_plan_key = false;
    for (uint32_t j = 0; j < kRadNpackMaxProbes; ++j) {
        if (upk[2 * kRadNpackMaxProbes + j] == key_plan) found_plan_key = true;
    }
    CHECK(found_plan_key);

    /* Now run all 4 CPU reference kernels through the mounted RadNpackRuntimeView! */
    const RadNpackRuntimeView* v = rt.rank_view(0);
    CHECK(v != nullptr);
    const size_t H_stride = (size_t)(v->n_hc * v->d_core);
    std::vector<uint16_t> h_bf16(6 * H_stride, f32_to_bf16(0.1f));
    /* Row 3 (PrefillLast for seq 0): strong +2.0 on dim 0 so CAST cosine >> 0.25 -> latches ON! */
    h_bf16[3 * H_stride + 0] = f32_to_bf16(2.0f);
    const std::vector<uint16_t> h_orig = h_bf16;

    /* 1. CAST gate at L15 */
    const RadNpackCastLayerView& cl = v->cast_layers[0];
    npack_ref::npack_cast_gate(
        h_bf16.data(), npack_ref::ElemDtype::BF16, H_stride,
        static_cast<const float*>(cl.v_gate), cl.d_gate,
        static_cast<const float*>(cl.mu_gate), cl.d_gate,
        static_cast<const RadNpackCastGateParam*>(cl.gate_params), cl.n_gates,
        uon, v->seq_active, v->max_seqs, nullptr, nullptr, 0,
        6, v->d_core, v->n_hc, cl.d_gate);
    CHECK_EQ(v->seq_active[1], 1u); /* seq 0 latched ON */
    CHECK_EQ(v->seq_active[2], 0u); /* stock seq 1 untouched */

    /* 2. socket_q -> bus_eval -> socket_inject at slot 1 (L15) */
    const RadNpackSlotView& sv = v->slots[1];
    std::vector<float> q_bus(6 * v->d_ring, 0.0f);
    std::vector<float> rms_h(6, 0.0f);
    std::vector<float> v_bus(6 * v->d_ring, 0.0f);
    std::vector<uint32_t> v_act(6, 0u);

    npack_ref::npack_socket_project_q(
        h_bf16.data(), npack_ref::ElemDtype::BF16, H_stride,
        static_cast<const float*>(sv.hc_read), static_cast<const float*>(sv.mu_s),
        sv.w_query_out, npack_ref::ElemDtype::BF16, v->d_core,
        uon, v->seq_active, v->max_seqs, q_bus.data(), v->d_ring, rms_h.data(),
        6, v->d_core, v->n_hc, v->d_ring, true);

    npack_ref::npack_bus_eval(
        q_bus.data(), v->d_ring, upk, v->max_probes, v->max_probes,
        static_cast<const RadNpackRingSlotDesc*>(sv.ring_descs), kRadNpackMaxRings,
        uon, v->seq_active, v->max_seqs, nullptr, v_bus.data(), v->d_ring, v_act.data(),
        6, v->d_ring, 0.0f);

    npack_ref::npack_socket_inject_v(
        h_bf16.data(), H_stride, v_bus.data(), v->d_ring,
        rms_h.data(), v_act.data(), sv.w_value_in, npack_ref::ElemDtype::BF16, v->d_ring,
        static_cast<const float*>(sv.stream_scale), uon, v->seq_active, v->max_seqs,
        6, v->d_core, v->n_hc, v->d_ring, v->norm_cap_rho);

    /* Row 3 (active domain row) MUST be steered (v_act[3] == 1 and h changed)! */
    CHECK_EQ(v_act[3], 1u);
    bool row3_changed = false;
    for (size_t j = 0; j < H_stride; ++j) {
        if (h_bf16[3 * H_stride + j] != h_orig[3 * H_stride + j]) { row3_changed = true; break; }
    }
    CHECK(row3_changed);

    /* Stock rows 4 & 5 MUST be 100.000% bit-identical to h_orig! */
    for (size_t row = 4; row < 6; ++row) {
        CHECK_EQ(v_act[row], 0u);
        for (size_t j = 0; j < H_stride; ++j) {
            CHECK_EQ(h_bf16[row * H_stride + j], h_orig[row * H_stride + j]);
        }
    }

    /* 3. Verify DFlash2 speculative verify tree (closing </tool_call> snaps OFF without hurting sibling!). */
    r0.output.clear();
    StepPlan dec_plan{};
    dec_plan.n_tok = 3;
    StepEntry de0{}; de0.req = &r0; de0.card = 1; de0.is_prefill = false; de0.ctx_len = 4; de0.n_tokens = 3;
    dec_plan.e = { de0 };
    const int32_t dcu[2]     = { 0, 3 };
    const int32_t dpos[3]    = { 4, 5, 5 };
    const int32_t dtoks[3]   = { 4, 5, 1 }; /* node 0: </tool_call>, node 1 (p=0): hello, node 2 (p=-1): PLAN */
    const int32_t dparent[3] = { -1, 0, -1 };

    DeriveInput din{};
    din.plan        = &dec_plan;
    din.cu_seqlens  = dcu;
    din.positions   = dpos;
    din.token_ids   = dtoks;
    din.spec_parent = dparent;
    din.n_tok       = 3;
    din.n_seq       = 1;
    din.npack_rt    = &rt;

    std::vector<int32_t> don(3 * kRadNpackOnRowWords, 0);
    int64_t n_don = 0;
    CHECK_EQ(derive_row(idx_on)->fn(din, don.data(), (int64_t)don.size(), &n_don), RAD_OK);
    const auto* udon = reinterpret_cast<const uint32_t*>(don.data());
    CHECK_EQ(udon[0 * 2 + 0] & 0xFFFFu, 0u); /* node 0: </tool_call> snaps OFF immediately! */
    CHECK_EQ(udon[1 * 2 + 0] & 0xFFFFu, 0u); /* node 1 (child of 0): stays OFF! */
    CHECK_EQ(udon[2 * 2 + 0] & 0xFFFFu, 1u); /* node 2 (sibling from root): still inside <tool_call> -> ON! */
}

/* 3. Real Step-1.5 Qwen4-35B-A3B binary fixtures (.nsock + .npack) load & verify when present. */
TEST(npack_runtime_real_qwen4_fixtures_interop) {
    const std::string nsock =
        "/srv/ai/radiance-tests/inkling-official-586-development/qwen4_hats_v3/npack_v1/runs/qwen4_v1/qwen4_35b_a3b.nsock";
    const std::string npack =
        "/srv/ai/radiance-tests/inkling-official-586-development/qwen4_hats_v3/npack_v1/runs/qwen4_v1/nimblenewt_v2.npack";
    if (!std::filesystem::exists(nsock) || !std::filesystem::exists(npack)) return;

    NpackRuntime rt;
    std::string err;
    CHECK_EQ(rt.load_socket(nsock, "qwen4exp", 2048, 4, 40, { { -1, 5 } }, 256u, &err), RAD_OK);
    CHECK_EQ(rt.d_core(), 2048u);
    CHECK_EQ(rt.d_ring(), 512u);
    CHECK_EQ(rt.n_hc(), 4u);
    CHECK_EQ(rt.n_slots(), 5u);

    CHECK_EQ(rt.mount_ring("nimblenewt", npack, 1.0f, &err), RAD_OK);
    CHECK_EQ(rt.n_rings_active(), 1u);
    const RadNpackRuntimeView* v = rad_get_npack_runtime(5);
    CHECK(v != nullptr);
    CHECK_EQ(v->n_cast_layers, 1u);
    CHECK_EQ(v->cast_layers[0].layer_idx, 15);
    CHECK_EQ(v->cast_layers[0].d_gate, 8192u);
    CHECK_EQ(v->slots[0].layer_idx, 7);
    CHECK_EQ(v->slots[1].layer_idx, 15);
    CHECK_EQ(v->slots[2].layer_idx, 23);
    CHECK_EQ(v->slots[3].layer_idx, 31);
    CHECK_EQ(v->slots[4].layer_idx, 35);
    rt.clear();
    CHECK(rad_get_npack_runtime(5) == nullptr);
}

/* 4. Ergo PR-3b hardening regressions: slot collision rollback, quiesce-before-free on hot
 * remount/unmount, prefix-cache slot reuse seq_active reset, zero-overhead stock step_active=0,
 * and multi-sequence BatchBuilder::h_parent (-2 linear, -1 anchor, sequence-local p_rel). */
TEST(npack_runtime_ergo_hardening_regressions) {
    const std::string_view parts[2] = { "PLAN", "." };
    const uint64_t key_plan = npack_hash_lexeme_ngram(parts, 2, 0);
    TempFixture fx;
    CHECK(fx.build(key_plan));

    /* A) TP>1 / multi-engine slot collision fails closed and rolls back earlier ranks! */
    NpackRuntime rt1, rt2;
    std::string err;
    CHECK_EQ(rt1.load_socket(fx.nsock_path, "qwen4exp", TempFixture::kDCore, TempFixture::kHc, 40,
                             { { -1, 10 }, { -1, 11 } }, 16u, &err), RAD_OK);
    /* rt2 asks for slots 12 (free) and 11 (collides with rt1): MUST fail and NOT leave 12 dangling! */
    CHECK(rt2.load_socket(fx.nsock_path, "qwen4exp", TempFixture::kDCore, TempFixture::kHc, 40,
                          { { -1, 12 }, { -1, 11 } }, 16u, &err) != RAD_OK);
    CHECK(rad_get_npack_runtime(12) == nullptr);
    CHECK(rad_get_npack_runtime(11) != nullptr);

    /* B) Hot remount & unmount invoke quiesce_fn before freeing replaced ring buffers! */
    int quiesce_calls = 0;
    rt1.set_quiesce_fn([&]() { ++quiesce_calls; });
    CHECK_EQ(rt1.mount_ring("r0", fx.npack_path, 1.0f, &err), RAD_OK);
    CHECK_EQ(quiesce_calls, 0); /* fresh mount has no replaced ring */
    CHECK_EQ(rt1.mount_ring("r0", fx.npack_path, 0.8f, &err), RAD_OK);
    CHECK_EQ(quiesce_calls, 1); /* replace MUST quiesce before freeing old ring */
    CHECK(rt1.unmount_ring("r0"));
    CHECK_EQ(quiesce_calls, 2); /* unmount MUST quiesce before freeing old ring */
    CHECK_EQ(rt1.n_rings_active(), 0u);

    /* C) Prefix-cache hit (ctx_len > 0) on a reused card MUST clear stale seq_active[card],
     * AND req_mask==0 batch MUST clear step_active_host to 0 (true zero-launch stock)! */
    CHECK_EQ(rt1.mount_ring("r0", fx.npack_path, 1.0f, &err), RAD_OK);
    NpackVocabRawBytes vrb;
    vrb.build_from_raw_table({ "<tool_call>", "PLAN", ".", "md", "</tool_call>" }, false);
    rt1.set_vocab_raw(std::move(vrb));

    const RadNpackRuntimeView* v0 = rt1.rank_view(0);
    CHECK(v0 != nullptr);
    /* Simulate stale seq_active[3] = 1 left behind by an earlier finished request! */
    v0->seq_active[3] = 1u;

    Request r_hit{};
    r_hit.id = 9001;
    r_hit.prompt = { 0, 1, 2, 3 };
    r_hit.npack_req_mask = 1u;

    StepPlan p_hit{};
    p_hit.n_tok = 1;
    StepEntry eh{}; eh.req = &r_hit; eh.seq = 9001; eh.card = 3; eh.is_prefill = true; eh.ctx_len = 3; eh.n_tokens = 1;
    p_hit.e = { eh };
    const int32_t cu1[2] = { 0, 1 }, pos1[1] = { 3 }, tok1[1] = { 3 };
    DeriveInput in1{};
    in1.plan = &p_hit; in1.cu_seqlens = cu1; in1.positions = pos1; in1.token_ids = tok1;
    in1.n_tok = 1; in1.n_seq = 1; in1.npack_rt = &rt1;
    std::vector<int32_t> on1(2, 0);
    int64_t n1 = 0;
    CHECK_EQ(rt1.derive_on_rows(in1, on1.data(), 2, &n1), RAD_OK);
    CHECK_EQ(v0->seq_active[3], 0u); /* Stale bit cleared even on ctx_len == 3 prefix-cache hit! */
    CHECK_EQ(__atomic_load_n(v0->step_active_host, __ATOMIC_ACQUIRE), 1u);

    /* Now run a pure stock batch (req_mask == 0): step_active_host MUST drop to 0! */
    Request r_stk{};
    r_stk.id = 9002;
    r_stk.prompt = { 1, 2 };
    r_stk.npack_req_mask = 0u;
    StepPlan p_stk{};
    p_stk.n_tok = 2;
    StepEntry es{}; es.req = &r_stk; es.seq = 9002; es.card = 4; es.is_prefill = true; es.ctx_len = 0; es.n_tokens = 2;
    p_stk.e = { es };
    const int32_t cus[2] = { 0, 2 }, poss[2] = { 0, 1 }, toks[2] = { 1, 2 };
    DeriveInput ins{};
    ins.plan = &p_stk; ins.cu_seqlens = cus; ins.positions = poss; ins.token_ids = toks;
    ins.n_tok = 2; ins.n_seq = 1; ins.npack_rt = &rt1;
    std::vector<int32_t> ons(4, 0);
    int64_t ns = 0;
    CHECK_EQ(rt1.derive_on_rows(ins, ons.data(), 4, &ns), RAD_OK);
    CHECK_EQ(__atomic_load_n(v0->step_active_host, __ATOMIC_ACQUIRE), 0u);

    rt1.clear();
    CHECK(rad_get_npack_runtime(10) == nullptr);
    CHECK(rad_get_npack_runtime(11) == nullptr);
}

TEST(npack_pr4_api_salt_default_and_cast_lock) {
    /* 1. Ring name validation and path stem derivation. */
    CHECK(npack_ring_name_ok("nimblenewt"));
    CHECK(npack_ring_name_ok("coding-core_v1.2"));
    CHECK(!npack_ring_name_ok(""));
    CHECK(!npack_ring_name_ok("auto"));
    CHECK(!npack_ring_name_ok("ALL"));
    CHECK(!npack_ring_name_ok("off"));
    CHECK(!npack_ring_name_ok("none"));
    CHECK(!npack_ring_name_ok("default"));
    CHECK(!npack_ring_name_ok("../escape"));
    CHECK(!npack_ring_name_ok("has space"));
    CHECK(!npack_ring_name_ok(std::string(64, 'a')));
    CHECK_EQ(npack_default_ring_name_from_path("/a/b/nimblenewt_v2.npack"), "nimblenewt_v2");
    CHECK_EQ(npack_default_ring_name_from_path("auto.npack"), "ring");

    /* 2. Mount fixture rings, test default modes, KV-salt isolation, atomic resolve_request,
     * explicit-off override of AutoAll, and lock_declared_cast_layers(). */
    const std::string_view parts[2] = { "PLAN", "." };
    const uint64_t key_plan = npack_hash_lexeme_ngram(parts, 2, 0);
    TempFixture fx;
    CHECK(fx.build(key_plan));
    NpackRuntime rt;
    std::string err;
    std::vector<NpackRankTarget> t = { NpackRankTarget{-1, 14} };
    CHECK_EQ(rt.load_socket(fx.nsock_path, "qwen4exp", TempFixture::kDCore, TempFixture::kHc, 40,
                            t, 16, &err), RAD_OK);
    CHECK_EQ(rt.mount_ring("ring-a", fx.npack_path, 1.0f, &err), RAD_OK);
    CHECK_EQ(rt.mount_ring("ring-b", fx.npack_path, 0.5f, &err), RAD_OK);

    /* Reject invalid ring names and non-positive/NaN weights. */
    CHECK_EQ(rt.mount_ring("auto", fx.npack_path, 1.0f, &err), RAD_E_INVAL);
    CHECK_EQ(rt.mount_ring("ring-c", fx.npack_path, 0.0f, &err), RAD_E_INVAL);
    CHECK_EQ(rt.mount_ring("ring-c", fx.npack_path, -1.0f, &err), RAD_E_INVAL);

    /* KV-salt isolation: stock(0)==0, distinct non-zero salts for A, B, A+B, and weight change. */
    const uint64_t s0  = rt.salt_for_mask(0u);
    const uint64_t sa  = rt.salt_for_mask(1u);
    const uint64_t sb  = rt.salt_for_mask(2u);
    const uint64_t sab = rt.salt_for_mask(3u);
    CHECK_EQ(s0, 0ull);
    CHECK(sa != 0ull && sb != 0ull && sab != 0ull);
    CHECK(sa != sb && sa != sab && sb != sab);

    /* Default mode AutoAll + Named + Off, plus atomic resolve_request(). */
    CHECK_EQ(rt.set_default_mode(NpackDefaultMode::AutoAll, {}, &err), RAD_OK);
    CHECK_EQ(rt.default_req_mask(), 3u);
    CHECK_EQ(rt.default_mode_str(), "auto");

    uint32_t m = 0u; uint64_t s = 0ull;
    CHECK_EQ(rt.resolve_request(-1, {}, "", &m, &s, &err), RAD_OK);
    CHECK_EQ(m, 3u); CHECK_EQ(s, sab);

    /* Explicit off ("npack": false) MUST override AutoAll default! */
    CHECK_EQ(rt.resolve_request(0, {}, "ring-a", &m, &s, &err), RAD_OK);
    CHECK_EQ(m, 0u); CHECK_EQ(s, 0ull);

    /* Verify derive_on_rows honors npack_req_explicit=true with mask=0 under AutoAll! */
    Request r_off{};
    r_off.id = 9101;
    r_off.prompt = { 0, 1 };
    r_off.npack_req_explicit = true;
    r_off.npack_req_mask = 0u;
    StepPlan p_off{};
    p_off.n_tok = 2;
    StepEntry eo{}; eo.req = &r_off; eo.seq = 9101; eo.card = 0; eo.is_prefill = true; eo.n_tokens = 2;
    p_off.e = { eo };
    const int32_t cu[2] = { 0, 2 }, pos[2] = { 0, 1 }, tok[2] = { 0, 1 };
    DeriveInput in_off{};
    in_off.plan = &p_off; in_off.cu_seqlens = cu; in_off.positions = pos; in_off.token_ids = tok;
    in_off.n_tok = 2; in_off.n_seq = 1; in_off.npack_rt = &rt;
    std::vector<int32_t> on_off(4, 0);
    int64_t n_off = 0;
    CHECK(!rt.has_active_in_plan(p_off));
    CHECK_EQ(rt.derive_on_rows(in_off, on_off.data(), 4, &n_off), RAD_OK);
    CHECK_EQ(__atomic_load_n(rt.rank_view(0)->step_active_host, __ATOMIC_ACQUIRE), 0u);

    /* Switch default to Off, verify soft X-Radiance-Project hint activates matching ring, ignores unknown. */
    CHECK_EQ(rt.set_default_mode(NpackDefaultMode::Off, {}, &err), RAD_OK);
    CHECK_EQ(rt.resolve_request(-1, {}, "ring-b", &m, &s, &err), RAD_OK);
    CHECK_EQ(m, 2u); CHECK_EQ(s, sb);
    CHECK_EQ(rt.resolve_request(-1, {}, "unknown-project-name", &m, &s, &err), RAD_OK);
    CHECK_EQ(m, 0u); CHECK_EQ(s, 0ull);

    /* Explicit named list errors cleanly on unknown ring. */
    CHECK_EQ(rt.resolve_request(2, {"ring-a"}, "", &m, &s, &err), RAD_OK);
    CHECK_EQ(m, 1u); CHECK_EQ(s, sa);
    CHECK_EQ(rt.resolve_request(2, {"nonexistent"}, "", &m, &s, &err), RAD_E_NOTFOUND);

    /* Lock declared CAST layers: remounting same CAST layer succeeds; new undeclared CAST layer rejected! */
    rt.lock_declared_cast_layers();
    uint32_t m_pre = 0u; uint64_t s_pre = 0ull, gen_pre = 0ull;
    CHECK_EQ(rt.resolve_request(2, {"ring-a"}, "", &m_pre, &s_pre, &err, &gen_pre), RAD_OK);
    CHECK(gen_pre > 0ull);
    CHECK_EQ(rt.mount_ring("ring-a", fx.npack_path, 1.25f, &err), RAD_OK);
    const uint64_t sa2 = rt.salt_for_mask(1u);
    CHECK(sa2 != 0ull && sa2 != sa); /* weight change invalidates KV prefix salt! */

    /* Ergo P1 regression: an in-flight Request pinned to `gen_pre` before bit 0 was replaced MUST
     * NOT silently execute the replacement ring at bit 0! */
    {
        Request r_stale{};
        r_stale.id = 9102;
        r_stale.prompt = { 0, 1 };
        r_stale.npack_req_explicit = true;
        r_stale.npack_req_mask = m_pre;
        r_stale.npack_salt = s_pre;
        r_stale.npack_gen = gen_pre;
        StepPlan p_st{};
        p_st.n_tok = 2;
        StepEntry es{}; es.req = &r_stale; es.seq = 9102; es.card = 1; es.is_prefill = true; es.n_tokens = 2;
        p_st.e = { es };
        DeriveInput in_st{};
        in_st.plan = &p_st; in_st.cu_seqlens = cu; in_st.positions = pos; in_st.token_ids = tok;
        in_st.n_tok = 2; in_st.n_seq = 1; in_st.npack_rt = &rt;
        std::vector<int32_t> on_st(4, -1);
        int64_t n_st = 0;
        CHECK_EQ(rt.derive_on_rows(in_st, on_st.data(), 4, &n_st), RAD_OK);
        CHECK_EQ(__atomic_load_n(rt.rank_view(0)->step_active_host, __ATOMIC_ACQUIRE), 0u);
    }

    /* Ergo P1 regression: stamp_request_defaults() stamps salt + gen onto internal requests. */
    {
        CHECK_EQ(rt.set_default_mode(NpackDefaultMode::AutoAll, {}, &err), RAD_OK);
        Request r_int{};
        rt.stamp_request_defaults(&r_int);
        CHECK(r_int.npack_req_explicit);
        CHECK_EQ(r_int.npack_req_mask, 3u);
        CHECK(r_int.npack_salt != 0ull);
        CHECK(r_int.npack_gen > 0ull);
        CHECK_EQ(rt.set_default_mode(NpackDefaultMode::Off, {}, &err), RAD_OK);
    }

    /* Build a copy of fx.npack with CAST gate on undeclared layer 7 -> must fail RAD_E_UNSUPPORTED. */
    {
        NpackFile orig;
        CHECK_EQ(orig.open(fx.npack_path, NpackKind::Npk1, true, true, &err), RAD_OK);
        Json mj = orig.manifest();
        mj["cast_gate"]["gate_layer"] = 7;
        std::vector<NpackTensorWrite> wts;
        for (const auto& tv : orig.tensors()) {
            NpackTensorWrite wt{};
            wt.name = tv.name; wt.dtype = tv.dtype; wt.flags = tv.flags;
            for (uint32_t d = 0; d < tv.ndim; ++d) wt.shape.push_back(tv.shape[d]);
            wt.data = tv.data; wt.byte_size = tv.byte_size;
            wts.push_back(std::move(wt));
        }
        const std::string alt_path = fx.npack_path + ".alt_cast7";
        CHECK_EQ(npack_write_file(alt_path, NpackKind::Npk1, mj, wts, orig.flags(), 1u, 1u, &err),
                 RAD_OK);
        CHECK_EQ(rt.mount_ring("ring-bad-cast", alt_path, 1.0f, &err), RAD_E_UNSUPPORTED);
        std::error_code ec;
        std::filesystem::remove(alt_path, ec);
    }

    /* Admin list_json schema & include_paths=false redaction. */
    const Json j_adm = Json::parse(rt.list_json(true));
    CHECK(j_adm["loaded"].get<bool>());
    CHECK(j_adm.contains("socket_path"));
    CHECK_EQ(j_adm["rings"].size(), 2u);
    const Json j_pub = Json::parse(rt.list_json(false));
    CHECK(!j_pub.contains("socket_path"));
    CHECK(!j_pub["rings"][0].contains("path"));

    rt.clear();
}

TEST(npack_pr4_oai_request_parsing) {
    server::ApiError err;
    /* precheck_request must accept npack & npacks in all supported NimbleNewt shapes and reject conflicts. */
    CHECK_EQ(server::precheck_request(
        R"({"model":"qwen4","messages":[{"role":"user","content":"hi"}],"npacks":["coding-core","nimblenewt"]})",
        server::Endpoint::Chat, false, &err), RAD_OK);
    CHECK_EQ(server::precheck_request(
        R"({"model":"qwen4","messages":[{"role":"user","content":"hi"}],"npack":"auto"})",
        server::Endpoint::Chat, false, &err), RAD_OK);
    CHECK_EQ(server::precheck_request(
        R"({"model":"qwen4","messages":[{"role":"user","content":"hi"}],"npack":false})",
        server::Endpoint::Chat, false, &err), RAD_OK);
    CHECK_EQ(server::precheck_request(
        R"({"model":"qwen4","messages":[{"role":"user","content":"hi"}],"npacks":[]})",
        server::Endpoint::Chat, false, &err), RAD_OK);
    CHECK_EQ(server::precheck_request(
        R"({"model":"qwen4","messages":[{"role":"user","content":"hi"}],"npack":false,"npacks":["nimblenewt"]})",
        server::Endpoint::Chat, false, &err), RAD_E_INVAL);
    CHECK_EQ(server::precheck_request(
        R"({"model":"qwen4","messages":[{"role":"user","content":"hi"}],"npack":123})",
        server::Endpoint::Chat, false, &err), RAD_E_INVAL);
    CHECK_EQ(server::precheck_request(
        R"({"model":"qwen4","messages":[{"role":"user","content":"hi"}],"npacks":[""]})",
        server::Endpoint::Chat, false, &err), RAD_E_INVAL);
}

TEST(npack_multi_prototype_cast_gate) {
    const std::string_view parts[2] = { "PLAN", "." };
    const uint64_t key_plan = npack_hash_lexeme_ngram(parts, 2, 0);
    TempFixture fx;
    CHECK(fx.build(key_plan));
    std::string err;

    /* Rewrite fixture .npack with K=4 orthogonal CAST prototypes + per-prototype tau[4]. */
    NpackFile orig;
    CHECK_EQ(orig.open(fx.npack_path, NpackKind::Npk1, true, true, &err), RAD_OK);
    const size_t dg = static_cast<size_t>(TempFixture::kHc * TempFixture::kDCore);
    constexpr uint64_t K = 4u;
    std::vector<float> v4(K * dg, 0.0f);
    std::vector<float> mu4(K * dg, 0.0f);
    std::vector<float> tau4 = { 0.8f, 0.8f, 0.5f, 0.8f };
    for (uint64_t k = 0; k < K; ++k) {
        v4[k * dg + k] = 1.0f; /* prototype k fires on coordinate k */
    }

    const std::string k4_path = fx.npack_path + ".k4";
    {
        std::vector<NpackTensorWrite> wts;
        for (const auto& tv : orig.tensors()) {
            if (tv.name == "cast_gate.v" || tv.name == "cast_gate.mu" || tv.name == "cast_gate.tau")
                continue;
            NpackTensorWrite wt{};
            wt.name = tv.name;
            wt.dtype = tv.dtype;
            wt.flags = tv.flags;
            for (uint32_t d = 0; d < tv.ndim; ++d) wt.shape.push_back(tv.shape[d]);
            wt.data = tv.data;
            wt.byte_size = tv.byte_size;
            wts.push_back(std::move(wt));
        }
        wts.push_back({ "cast_gate.v", NPK_DTYPE_F32, 0, { K, dg }, v4.data(), v4.size() * 4 });
        wts.push_back({ "cast_gate.mu", NPK_DTYPE_F32, 0, { K, dg }, mu4.data(), mu4.size() * 4 });
        wts.push_back({ "cast_gate.tau", NPK_DTYPE_F32, 0, { K }, tau4.data(), tau4.size() * 4 });
        CHECK_EQ(npack_write_file(k4_path, NpackKind::Npk1, orig.manifest(), wts, orig.flags(), 1, 1, &err), RAD_OK);
    }

    /* Hostile K=9 must fail closed in NpackFile::open. */
    const std::string bad_k9_path = fx.npack_path + ".bad_k9";
    {
        std::vector<float> v9(9u * dg, 0.0f);
        std::vector<NpackTensorWrite> wts;
        for (const auto& tv : orig.tensors()) {
            if (tv.name == "cast_gate.v" || tv.name == "cast_gate.mu") continue;
            NpackTensorWrite wt{};
            wt.name = tv.name;
            wt.dtype = tv.dtype;
            wt.flags = tv.flags;
            for (uint32_t d = 0; d < tv.ndim; ++d) wt.shape.push_back(tv.shape[d]);
            wt.data = tv.data;
            wt.byte_size = tv.byte_size;
            wts.push_back(std::move(wt));
        }
        wts.push_back({ "cast_gate.v", NPK_DTYPE_F32, 0, { 9u, dg }, v9.data(), v9.size() * 4 });
        wts.push_back({ "cast_gate.mu", NPK_DTYPE_F32, 0, { 9u, dg }, v9.data(), v9.size() * 4 });
        CHECK_EQ(npack_write_file(bad_k9_path, NpackKind::Npk1, orig.manifest(), wts, orig.flags(), 1, 1, &err), RAD_OK);
        NpackFile bad_f;
        CHECK(bad_f.open(bad_k9_path, NpackKind::Npk1, true, true, &err) != RAD_OK);
    }

    NpackRuntime rt;
    std::vector<NpackRankTarget> targets = { NpackRankTarget{-1, 15} };
    CHECK_EQ(rt.load_socket(fx.nsock_path, "qwen4exp", TempFixture::kDCore, TempFixture::kHc, 40,
                            targets, 8, &err), RAD_OK);
    CHECK_EQ(rt.mount_ring("coding", k4_path, 1.0f, &err), RAD_OK);

    const Json j = Json::parse(rt.list_json(false));
    CHECK_EQ(j["rings"][0]["cast_n_proto"].get<uint32_t>(), 4u);

    const RadNpackRuntimeView* v = rt.rank_view(0);
    CHECK(v != nullptr);
    CHECK_EQ(v->n_cast_layers, 1u);
    const RadNpackCastLayerView& cl = v->cast_layers[0];
    CHECK_EQ(cl.n_gates, kRadNpackMaxCastGates);

    /* 2 rows: seq_slot 1 aligns with prototype 2 (fires); seq_slot 2 aligns with orthogonal coord 5 (silent). */
    std::vector<uint16_t> h_bf16(2u * dg, 0u);
    h_bf16[0u * dg + 2u] = rad_npack_f32_to_bf16(1.0f); /* matches proto #2 (tau=0.5) */
    h_bf16[1u * dg + 5u] = rad_npack_f32_to_bf16(1.0f); /* orthogonal to all 4 protos */
    const uint32_t on_rows[4] = {
        rad_npack_pack_on_w0(1u, 0u), rad_npack_pack_on_w1(1u, kRadNpackPhasePrefillLast),
        rad_npack_pack_on_w0(1u, 0u), rad_npack_pack_on_w1(2u, kRadNpackPhasePrefillLast),
    };
    v->seq_active[1] = 0u;
    v->seq_active[2] = 1u; /* pre-set to verify miss clears bit 0 */

    npack_ref::npack_cast_gate(
        h_bf16.data(), npack_ref::ElemDtype::BF16, dg,
        static_cast<const float*>(cl.v_gate), cl.d_gate,
        static_cast<const float*>(cl.mu_gate), cl.d_gate,
        static_cast<const RadNpackCastGateParam*>(cl.gate_params), cl.n_gates,
        on_rows, v->seq_active, v->max_seqs, nullptr, nullptr, 0,
        2u, v->d_core, v->n_hc, cl.d_gate);
    CHECK_EQ(v->seq_active[1], 1u); /* proto #2 fired -> bit 0 latched ON */
    CHECK_EQ(v->seq_active[2], 0u); /* all 4 protos missed -> bit 0 latched OFF */

    rt.clear();
    std::error_code ec;
    std::filesystem::remove(k4_path, ec);
    std::filesystem::remove(bad_k9_path, ec);
}

RAD_TEST_MAIN()
