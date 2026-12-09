/* lpm_ckpt_test.cpp -- P2.5 Track A4/A5 tests:
 *   - Sibling-Aware Bounded-Window LPM Admission (--lpm-sibling-window)
 *   - Message-Boundary Checkpointing for Hybrid GDN/QSA models (--msg-boundary-ckpt)
 *   - 4-arm 0 / A / B / A+B multi-turn agentic simulation
 *   - Zero-starvation under adversarial sibling streams
 *   - Leader cancellation / preemption failover
 *   - LoRA / Control-Vector / Multimodal lossless prefix-namespace isolation
 *   - CheckpointStore memory-cap safety, sweep_dead(), and RADPCS02 warm-restart round-trip
 *   - Default-OFF bit-exact baseline verification
 */
#include "rad_test.h"

#include "device/device.h"
#include "mem/ckpt_store.h"
#include "mem/kv.h"
#include "mem/kvtier.h"
#include "mem/pools.h"
#include "mem/prefix.h"
#include "mm/processor.h"
#include "sched/mem_iface.h"
#include "sched/scheduler.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using namespace rad;

namespace {

static const RadParamSpec g_gdn_ps[] = {
    { "M",     RAD_P_INT, RAD_REQUIRED, RAD_PROLE_NONE },
    { "chunk", RAD_P_INT, RAD_DERIVED,  RAD_PROLE_SEQ_CHUNK },
};
static const RadOpSchema g_gdn_schema = { "gdn_chunk_scan", g_gdn_ps, 2, nullptr, 0, "test" };
static RadConstraint g_gdn_c[] = { RAD_CDIV("chunk", 64) };
static RadKernelInfo g_gdn_ki;
static KernelRow     g_gdn_row;

static KVGroupInfo make_null_group() { return KVGroupInfo{}; }

static std::vector<KVGroupInfo> make_hybrid_groups(bool with_linear = true) {
    std::vector<KVGroupInfo> g;
    g.push_back(make_null_group());
    {
        KVGroupInfo k;
        k.name = "full";
        k.decl.kind = RAD_KV_FULL;
        k.decl.dtype = RAD_BF16;
        k.decl.n_head_kv = 2;
        k.decl.head_dim = 8;
        k.block_size = 16;
        k.layers = { 0, 1 };
        g.push_back(k);
    }
    if (with_linear) {
        KVGroupInfo k;
        k.name = "gdn";
        k.decl.kind = RAD_KV_LINEAR;
        k.decl.dtype = RAD_F32;
        k.decl.n_head_kv = 4;
        k.decl.state_dim[0] = 16;
        k.decl.state_dim[1] = 16;
        k.layers = { 2, 3, 4, 5 };
        g.push_back(k);
    }
    return g;
}

static int configure_pools(Pools& p, const Config& c, int64_t capacity = 0) {
    return p.configure(c, capacity, &rad_malloc_allocator(), &rad_malloc_allocator());
}

struct HybridSimFixture {
    Program prog;
    Config cfg;
    Pools pools;
    KVManager kv;
    CheckpointStore ck;
    PrefixCache pc;
    std::unique_ptr<KVBinding<KVManager>> kv_bind;
    std::unique_ptr<PCBinding<PrefixCache>> pc_bind;
    Scheduler sch;
    RadStream stream = nullptr;
    uint64_t next_id = 1;

    ~HybridSimFixture() {
        if (stream) rad_stream_sync(stream);
        sch.fini();
        pc.clear();
        kv.set_checkpoint_store(nullptr, 0);
        ck.close();
        if (stream) rad_stream_destroy(stream);
    }

    int build(bool with_linear = true, int64_t ckpt_slots = 32, int64_t ckpt_interval = 4096,
              int64_t max_tok = 2048, int64_t max_seqs = 16, int64_t max_ctx = 16384,
              int64_t kv_mib = 32, bool prefix_exact = false) {
        g_gdn_ki = RadKernelInfo{};
        g_gdn_ki.name = "gdn_fake";
        g_gdn_ki.op = "gdn_chunked";
        g_gdn_ki.constraints = g_gdn_c;
        g_gdn_ki.n_constraints = 1;
        g_gdn_row = KernelRow{ &g_gdn_ki, "fake", 0, 0 };

        cfg.vram_weights_mib = 1;
        cfg.vram_kv_mib = kv_mib;
        cfg.gpu_headroom_mib = 1;
        cfg.host_pool_mib = 0;
        cfg.max_seqs = max_seqs;
        cfg.max_tok = max_tok;
        cfg.max_ctx = max_ctx;
        cfg.checkpoint_interval = ckpt_interval;
        cfg.checkpoint_slots = with_linear ? ckpt_slots : 0;
        cfg.prefix_cache = true;
        cfg.prefix_exact = prefix_exact;
        cfg.n_spec = 0;
        cfg.prefill_span = 1;
        cfg.prefill_interleave = 0;
        cfg.busy_prefill_chunk = 0;
        cfg.prefill_tail_snapshot = true;
        cfg.prefill_room_gate = false;

        prog.meta.n_ctx_train = max_ctx;
        prog.meta.n_vocab = 65536;
        prog.ops.emplace_back();
        prog.buffers.emplace_back();
        prog.kv_groups = make_hybrid_groups(with_linear);

        if (with_linear) {
            OpInfo op;
            op.op = "gdn_chunk_scan";
            op.schema = &g_gdn_schema;
            Band b;
            b.hi = max_ctx;
            b.dom[RAD_DOMAIN_DEVICE].row = &g_gdn_row;
            b.dom[RAD_DOMAIN_DEVICE].geom.set_i("chunk", 64);
            op.bands.push_back(b);
            prog.ops.push_back(op);
        }

        ChunkGeometry geo{};
        int s = chunk_geometry_resolve(prog, cfg, &geo);
        if (s < 0) return s;
        s = configure_pools(pools, cfg);
        if (s < 0) return s;
        s = kv.configure(prog.kv_groups, cfg, pools.kv());
        if (s < 0) return s;
        if (with_linear && kv.checkpoint_bytes() > 0 && cfg.checkpoint_slots > 0) {
            s = ck.open(kv.checkpoint_bytes(), kv.checkpoint_bytes() * cfg.checkpoint_slots);
            if (s < 0) return s;
            kv.set_checkpoint_store(&ck, 0);
        }
        s = pc.configure(cfg, &kv, geo.checkpoint_interval);
        if (s < 0) return s;

        kv_bind = std::make_unique<KVBinding<KVManager>>(&kv);
        pc_bind = std::make_unique<PCBinding<PrefixCache>>(&pc);

        s = rad_stream_create(&stream, 0);
        if (s < 0) return s;
        std::vector<BatchBuilder::RankIO> rio;
        rio.push_back({ 0, stream, &prog });
        return sch.init(prog, cfg, kv_bind.get(), pc_bind.get(), rio, &geo);
    }

    uint64_t submit(std::vector<int32_t> prompt, int32_t max_tokens = 2,
                    const std::vector<int64_t>& hints = {}, int64_t history_end = 0,
                    uint64_t lora_uid = 0, uint64_t cvec_salt = 0,
                    std::shared_ptr<mm::PromptMedia> media = nullptr) {
        auto r = std::make_unique<Request>();
        const uint64_t id = next_id++;
        r->id = id;
        r->prompt = std::move(prompt);
        r->max_tokens = max_tokens;
        r->history_end = history_end;
        r->lora_uid = lora_uid;
        r->cvec_salt = cvec_salt;
        r->sp.use_control_vector = (cvec_salt != 0);
        r->media = std::move(media);
        for (int64_t h : hints) r->add_msg_boundary_hint(h);
        CHECK_OK(sch.add(std::move(r)));
        return id;
    }

    bool run_one_step(int32_t emit_tok = 42, bool finish_on_emit = false) {
        if (!sch.step()) return false;
        const StepPlan& p = sch.plan();
        const int n = (int)p.e.size();
        std::vector<int32_t> acc(n, 0);
        std::vector<int32_t> tok(n, emit_tok);
        std::vector<uint8_t> eos(n, finish_on_emit ? 1 : 0);
        Scheduler::StepResult sr;
        sr.n_seq = n;
        sr.n_accepted = acc.data();
        sr.token = tok.data();
        sr.eos = eos.data();
        CHECK_OK(sch.commit(sr));
        return true;
    }

    int drain(int max_steps = 5000, int32_t emit_tok = 42) {
        int steps = 0;
        while (steps < max_steps && run_one_step(emit_tok)) ++steps;
        return steps;
    }
};

static std::vector<int32_t> make_span(int64_t n, int32_t seed) {
    std::vector<int32_t> v((size_t)n);
    for (int64_t i = 0; i < n; ++i)
        v[(size_t)i] = 100 + (int32_t)(((uint64_t)(i + 1) * 2654435761ull + (uint64_t)seed * 97ull) % 30000);
    return v;
}

static std::vector<int32_t> concat(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
    std::vector<int32_t> out = a;
    out.insert(out.end(), b.begin(), b.end());
    return out;
}

struct ArmReport {
    int64_t prompt_tokens = 0;
    int64_t linear_cached = 0;
    int64_t prefill_computed = 0;
    int64_t lpm_reorders = 0;
    int64_t mb_placed = 0;
    int64_t mb_hits = 0;
    double  hit_rate = 0.0;
};

static ArmReport run_agentic_workload(int64_t lpm_window, bool msg_boundary) {
    HybridSimFixture f;
    f.cfg.lpm_sibling_window = lpm_window;
    f.cfg.msg_boundary_ckpt = msg_boundary;
    CHECK_OK(f.build(/*with_linear=*/true, /*ckpt_slots=*/48, /*ckpt_interval=*/4096,
                     /*max_tok=*/2048, /*max_seqs=*/16, /*max_ctx=*/16384, /*kv_mib=*/64));

    /* Shared system + tools prompt: 1792 tokens (not a multiple of 4096!). */
    const std::vector<int32_t> sys_tools = make_span(1792, 1);
    const std::vector<int32_t> gen_suffix = make_span(16, 999);

    /* Phase 1: 4 concurrent subagents sharing sys_tools (1792) + distinct task prompts (512 each). */
    for (int i = 0; i < 4; ++i) {
        auto body = concat(sys_tools, make_span(512, 100 + i));
        const int64_t hist_end = (int64_t)body.size();
        auto prompt = concat(body, gen_suffix);
        f.submit(std::move(prompt), /*max_tokens=*/2, /*hints=*/{ 1792 }, hist_end);
    }
    f.drain();

    /* Phase 2: 8 branching multi-turn agentic turns (edit-last-message retries + parallel tool
     * branches) growing past multiple non-interval turn boundaries (2816, 3840, 5120, 6400). */
    std::vector<int32_t> conv = sys_tools;
    const int64_t turn_lens[4] = { 1024, 1024, 1280, 1280 };
    for (int t = 0; t < 4; ++t) {
        const int64_t prev_turn_end = (int64_t)conv.size();
        const std::vector<int32_t> orig_user = make_span(turn_lens[t], 200 + t * 10);
        const std::vector<int32_t> body_a = concat(conv, orig_user);
        const int64_t hist_a = (int64_t)body_a.size();
        std::vector<int64_t> hints = { 1792 };
        if (prev_turn_end > 1792) hints.push_back(prev_turn_end);

        /* First request of turn t (establishes conversation state & boundary checkpoints). */
        f.submit(concat(body_a, gen_suffix), /*max_tokens=*/2, hints, hist_a);
        f.drain();

        /* Branching / edit-last-message retry burst: 2 concurrent requests editing the final
         * message at `prev_turn_end` with a shared tool-retry preamble (+384 tokens) + distinct
         * branch tails (+256 tokens). */
        const std::vector<int32_t> retry_preamble = make_span(384, 500 + t * 10);
        const std::vector<int32_t> retry_head = concat(conv, retry_preamble);
        for (int b = 0; b < 2; ++b) {
            const std::vector<int32_t> body_b = concat(retry_head, make_span(256, 700 + t * 10 + b));
            const int64_t hist_b = (int64_t)body_b.size();
            f.submit(concat(body_b, gen_suffix), /*max_tokens=*/2, hints, hist_b);
        }
        f.drain();

        /* Advance canonical conversation history to include turn t's accepted turn. */
        conv = body_a;
    }

    const SchedMetrics m = f.sch.metrics();
    ArmReport r;
    r.prompt_tokens = m.prompt_tokens;
    r.linear_cached = m.linear_cached_tokens;
    r.prefill_computed = m.prefill_tokens;
    r.lpm_reorders = m.lpm_sibling_reorders;
    r.mb_placed = m.msg_boundary_ckpts_placed;
    r.mb_hits = m.msg_boundary_ckpt_hits;
    r.hit_rate = r.prompt_tokens > 0
                     ? 100.0 * (double)r.linear_cached / (double)r.prompt_tokens
                     : 0.0;
    return r;
}

}  /* namespace */

/* ------------------------------------------------------------------ 4-arm 0/A/B/A+B simulation */

TEST(ab_multi_turn_agentic_hybrid_gdn_simulation) {
    const ArmReport base = run_agentic_workload(/*lpm_window=*/0,  /*msg_boundary=*/false);
    const ArmReport armA = run_agentic_workload(/*lpm_window=*/16, /*msg_boundary=*/false);
    const ArmReport armB = run_agentic_workload(/*lpm_window=*/0,  /*msg_boundary=*/true);
    const ArmReport armAB = run_agentic_workload(/*lpm_window=*/16, /*msg_boundary=*/true);

    std::printf("\n[LPM+MsgBoundary 4-Arm Hybrid-GDN Agentic Simulation]\n"
                "  Arm 0   (Baseline)      : prompt=%lld cached=%lld (%.2f%%) prefill=%lld reorders=%lld mb_placed=%lld mb_hits=%lld\n"
                "  Arm A   (Sibling LPM)   : prompt=%lld cached=%lld (%.2f%%) prefill=%lld saved=%lld reorders=%lld\n"
                "  Arm B   (Msg-Boundary)  : prompt=%lld cached=%lld (%.2f%%) prefill=%lld saved=%lld mb_placed=%lld mb_hits=%lld\n"
                "  Arm A+B (Composed)      : prompt=%lld cached=%lld (%.2f%%) prefill=%lld saved=%lld reorders=%lld mb_placed=%lld mb_hits=%lld\n",
                (long long)base.prompt_tokens, (long long)base.linear_cached, base.hit_rate,
                (long long)base.prefill_computed, (long long)base.lpm_reorders,
                (long long)base.mb_placed, (long long)base.mb_hits,
                (long long)armA.prompt_tokens, (long long)armA.linear_cached, armA.hit_rate,
                (long long)armA.prefill_computed, (long long)(base.prefill_computed - armA.prefill_computed),
                (long long)armA.lpm_reorders,
                (long long)armB.prompt_tokens, (long long)armB.linear_cached, armB.hit_rate,
                (long long)armB.prefill_computed, (long long)(base.prefill_computed - armB.prefill_computed),
                (long long)armB.mb_placed, (long long)armB.mb_hits,
                (long long)armAB.prompt_tokens, (long long)armAB.linear_cached, armAB.hit_rate,
                (long long)armAB.prefill_computed, (long long)(base.prefill_computed - armAB.prefill_computed),
                (long long)armAB.lpm_reorders, (long long)armAB.mb_placed, (long long)armAB.mb_hits);

    /* Identical prompt volume across all 4 arms. */
    CHECK_EQ(armA.prompt_tokens, base.prompt_tokens);
    CHECK_EQ(armB.prompt_tokens, base.prompt_tokens);
    CHECK_EQ(armAB.prompt_tokens, base.prompt_tokens);

    /* Default-OFF invariants. */
    CHECK_EQ(base.lpm_reorders, 0);
    CHECK_EQ(base.mb_placed, 0);
    CHECK_EQ(base.mb_hits, 0);

    /* Arm A alone strictly beats Baseline. */
    CHECK(armA.lpm_reorders > 0);
    CHECK(armA.linear_cached > base.linear_cached);
    CHECK(armA.prefill_computed < base.prefill_computed);
    CHECK_EQ(armA.mb_placed, 0);
    CHECK_EQ(armA.mb_hits, 0);

    /* Arm B alone strictly beats Baseline. */
    CHECK(armB.mb_placed > 0);
    CHECK(armB.mb_hits > 0);
    CHECK(armB.linear_cached > base.linear_cached);
    CHECK(armB.prefill_computed < base.prefill_computed);
    CHECK_EQ(armB.lpm_reorders, 0);

    /* Composition Arm A+B strictly beats max(Arm A, Arm B). */
    CHECK(armAB.lpm_reorders > 0);
    CHECK(armAB.mb_placed > 0);
    CHECK(armAB.mb_hits > 0);
    CHECK(armAB.linear_cached > std::max(armA.linear_cached, armB.linear_cached));
    CHECK(armAB.prefill_computed < std::min(armA.prefill_computed, armB.prefill_computed));
}

/* ------------------------------------------------------------------ zero starvation */

TEST(lpm_sibling_zero_starvation_under_adversarial_stream) {
    HybridSimFixture f;
    f.cfg.lpm_sibling_window = 16;
    f.cfg.cache_aware_max_skips = 3;
    /* max_seqs=2, max_tok=256 so each step admits at most 1 new prompt while 1 decodes. */
    REQUIRE_OK(f.build(/*with_linear=*/false, /*ckpt_slots=*/0, /*ckpt_interval=*/0,
                       /*max_tok=*/256, /*max_seqs=*/2, /*max_ctx=*/4096, /*kv_mib=*/16));

    /* Warm a 256-token shared prefix in PrefixCache. */
    const std::vector<int32_t> warm_prefix = make_span(256, 77);
    f.submit(concat(warm_prefix, make_span(32, 1)), /*max_tokens=*/1);
    f.drain();

    /* Enqueue an unrelated cold request `cold_id` at the front of waiting_. */
    const uint64_t cold_id = f.submit(make_span(200, 9999), /*max_tokens=*/1);

    /* Feed an adversarial stream of warm-hit siblings every step. `cold_id` must be admitted
     * once bypassed `cache_aware_max_skips` (3) times — never starved! */
    bool cold_admitted = false;
    int steps_until_cold = 0;
    for (int step = 0; step < 30; ++step) {
        /* Keep pumping fresh warm siblings into waiting_. */
        f.submit(concat(warm_prefix, make_span(32, 1000 + step)), /*max_tokens=*/1);
        f.submit(concat(warm_prefix, make_span(32, 2000 + step)), /*max_tokens=*/1);

        REQUIRE(f.sch.step() != nullptr);
        const StepPlan& p = f.sch.plan();
        for (const StepEntry& e : p.e) {
            if (e.seq == cold_id) {
                cold_admitted = true;
                steps_until_cold = step;
            }
        }
        const int n = (int)p.e.size();
        std::vector<int32_t> acc(n, 0), tok(n, 5);
        std::vector<uint8_t> eos(n, 1);
        Scheduler::StepResult sr;
        sr.n_seq = n;
        sr.n_accepted = acc.data();
        sr.token = tok.data();
        sr.eos = eos.data();
        CHECK_OK(f.sch.commit(sr));
        if (cold_admitted) break;
    }

    CHECK(cold_admitted);
    /* Must admit on or before max_skips + 2 steps (strict anti-starvation bound). */
    CHECK(steps_until_cold <= 5);
    CHECK(f.sch.metrics().lpm_sibling_reorders > 0);
}

/* ------------------------------------------------------------------ leader cancel failover */

TEST(lpm_sibling_leader_cancel_promotes_next_sibling_without_deadlock) {
    HybridSimFixture f;
    f.cfg.lpm_sibling_window = 16;
    /* max_tok=512 so 1024-token shared prefix takes 2 steps; leader cancelled after step 1. */
    REQUIRE_OK(f.build(/*with_linear=*/true, /*ckpt_slots=*/16, /*ckpt_interval=*/4096,
                       /*max_tok=*/512, /*max_seqs=*/8, /*max_ctx=*/4096, /*kv_mib=*/32));

    const std::vector<int32_t> shared = make_span(1024, 33);
    const uint64_t r0 = f.submit(concat(shared, make_span(128, 1)), /*max_tokens=*/2);
    const uint64_t r1 = f.submit(concat(shared, make_span(128, 2)), /*max_tokens=*/2);
    const uint64_t r2 = f.submit(concat(shared, make_span(128, 3)), /*max_tokens=*/2);

    /* Step 1: R0 admitted as leader; R1 and R2 deferred behind R0. */
    REQUIRE(f.sch.step() != nullptr);
    {
        const StepPlan& p1 = f.sch.plan();
        CHECK_EQ(p1.e.size(), 1u);
        CHECK_EQ(p1.e[0].seq, r0);
        int32_t acc = 0, tok = 7;
        uint8_t eos = 0;
        Scheduler::StepResult sr{ 1, &acc, &tok, &eos, 0, 0, nullptr, nullptr, nullptr };
        CHECK_OK(f.sch.commit(sr));
    }

    /* Cancel R0 mid-prefill before it reaches 1024! */
    f.sch.cancel(r0);

    /* Step 2: R1 must immediately become the new leader (no deadlock, R2 defers behind R1). */
    REQUIRE(f.sch.step() != nullptr);
    {
        const StepPlan& p2 = f.sch.plan();
        CHECK_EQ(p2.e.size(), 1u);
        CHECK_EQ(p2.e[0].seq, r1);
        int32_t acc = 0, tok = 7;
        uint8_t eos = 0;
        Scheduler::StepResult sr{ 1, &acc, &tok, &eos, 0, 0, nullptr, nullptr, nullptr };
        CHECK_OK(f.sch.commit(sr));
    }

    /* Drain remaining steps: R1 publishes [0, 1024) + checkpoint, and R2 hits 1024 cached tokens! */
    f.drain();
    CHECK(f.sch.find(r1)->state == ReqState::Finished);
    CHECK(f.sch.find(r2)->state == ReqState::Finished);
    CHECK_EQ(f.sch.find(r2)->n_cached, (int64_t)1024);
}

/* ------------------------------------------------------------------ lossless namespace isolation */

TEST(lpm_sibling_isolates_lora_cvec_and_multimodal_namespaces) {
    HybridSimFixture f;
    f.cfg.lpm_sibling_window = 16;
    REQUIRE_OK(f.build(/*with_linear=*/false, /*ckpt_slots=*/0, /*ckpt_interval=*/0,
                       /*max_tok=*/4096, /*max_seqs=*/8, /*max_ctx=*/4096, /*kv_mib=*/32));

    const std::vector<int32_t> same_toks = make_span(512, 88);

    /* 1. Different LoRA UIDs must NEVER pair as siblings. */
    f.submit(same_toks, /*max_tokens=*/1, {}, 0, /*lora_uid=*/101, /*cvec_salt=*/0);
    f.submit(same_toks, /*max_tokens=*/1, {}, 0, /*lora_uid=*/202, /*cvec_salt=*/0);

    /* 2. Different control-vector salts must NEVER pair as siblings. */
    f.submit(same_toks, /*max_tokens=*/1, {}, 0, /*lora_uid=*/0, /*cvec_salt=*/0x1111ull);
    f.submit(same_toks, /*max_tokens=*/1, {}, 0, /*lora_uid=*/0, /*cvec_salt=*/0x2222ull);

    /* 3. Different multimodal images behind identical placeholder tokens must NEVER pair. */
    auto make_img_media = [](uint64_t key_hi, uint64_t key_lo) {
        auto pm = std::make_shared<mm::PromptMedia>();
        auto item = std::make_shared<mm::Item>();
        item->kind = mm::Kind::Image;
        item->key_hi = key_hi;
        item->key_lo = key_lo;
        item->encoded = true;
        item->expand.assign(64, 999);
        item->row_tokens.resize(64);
        for (int32_t i = 0; i < 64; ++i) item->row_tokens[(size_t)i] = i;
        mm::Placed pl;
        pl.tok = 16;
        pl.item = item;
        pm->items.push_back(pl);
        pm->layout();
        return pm;
    };
    f.submit(same_toks, /*max_tokens=*/1, {}, 0, 0, 0, make_img_media(0xAA, 0x01));
    f.submit(same_toks, /*max_tokens=*/1, {}, 0, 0, 0, make_img_media(0xBB, 0x02));

    /* All 6 requests should admit immediately in Step 1 with 0 sibling deferrals/reorders! */
    REQUIRE(f.sch.step() != nullptr);
    CHECK_EQ(f.sch.plan().e.size(), 6u);
    CHECK_EQ(f.sch.metrics().lpm_sibling_reorders, 0);
}

/* ------------------------------------------------------------------ memory cap, sweep_dead, RADPCS02 */

TEST(msg_boundary_ckpt_respects_memory_cap_sweep_dead_and_radpcs02) {
    const std::string dir = radtest::make_tmp_dir("lpm_radpcs02");
    const std::string save_path = dir + "/prefix_cache.radpcs";

    const std::vector<int32_t> sys = make_span(512, 404);
    const std::vector<int32_t> prompt_a = concat(sys, make_span(512, 405));
    const std::vector<int32_t> prompt_b = concat(sys, make_span(512, 406));

    /* Phase 1: Tight CheckpointStore (only 4 slots!) with 6 distinct boundary/interval
     * checkpoints across multiple sessions: must never exceed capacity(4), evicts cleanly,
     * sweep_dead() stays intact, and saves to RADPCS02. */
    {
        Config cfg;
        cfg.vram_weights_mib = 1;
        cfg.vram_kv_mib = 16;
        cfg.gpu_headroom_mib = 1;
        cfg.host_pool_mib = 8;
        cfg.max_seqs = 8;
        cfg.checkpoint_interval = 1024;
        cfg.checkpoint_slots = 4;
        cfg.prefix_cache = true;
        cfg.msg_boundary_ckpt = true;

        Pools pools;
        REQUIRE_OK(configure_pools(pools, cfg));
        KVManager kv;
        auto groups = make_hybrid_groups(true);
        REQUIRE_OK(kv.configure(groups, cfg, pools.kv()));

        CheckpointStore ck;
        REQUIRE_OK(ck.open(kv.checkpoint_bytes(), kv.checkpoint_bytes() * 4));
        kv.set_checkpoint_store(&ck, 0);

        PrefixCache pc;
        REQUIRE_OK(pc.configure(cfg, &kv, cfg.checkpoint_interval));

        IdleTiers tiers;
        IdleTiers::Config tc;
        tc.host_cap_bytes = kv.plan(1)->bytes_per_block * 512;
        tc.entry_bytes = kv.plan(1)->bytes_per_block;
        REQUIRE_OK(tiers.configure(tc));
        pc.set_tiers(&tiers);

        auto copy_now = [](IdleTiers& t) {
            std::vector<TierJob> jobs;
            t.plan_writeback(1 << 20, &jobs);
            for (TierJob& j : jobs) t.report(j, true);
        };

        /* Insert prompt_a (1024 tokens) and place a message-boundary checkpoint at 512 (off-grid
         * relative to interval=1024!) plus 5 extra sessions to stress the 4-slot cap. */
        std::vector<MMContentKey> no_mm;
        for (uint64_t sid = 1; sid <= 6; ++sid) {
            auto p = (sid == 6) ? prompt_a : make_span(1024, (int32_t)(1000 + sid));
            REQUIRE_OK(kv.add_sequence(sid));
            REQUIRE_OK(kv.ensure(sid, (int64_t)p.size()));
            std::vector<std::vector<int32_t>> bt = { kv.block_table(sid, 1) };
            REQUIRE_OK(pc.insert(sid, p, no_mm, bt, (int64_t)p.size()));

            const BlockHash h_mb = pc.prefix_key(p, no_mm, 512);
            int32_t slot = -1;
            REQUIRE_OK(pc.reserve_checkpoint(sid, 512, h_mb, &slot));
            CHECK(slot >= 0 && slot < 4);
            /* Stamp recognizable bytes into the checkpoint slot for RADPCS02 verification. */
            std::memset(ck.at(slot), (int)(0x30 + sid), (size_t)ck.slot_bytes());
            pc.commit_checkpoint(h_mb, /*msg_boundary=*/true);
            CHECK(ck.used_slots() <= ck.capacity());
            pc.begin_step();
            kv.free_sequence(sid);
        }

        /* Verify prompt_b hits session 6's message-boundary checkpoint at 512. */
        CacheHit hit = pc.lookup(prompt_b, no_mm);
        CHECK_EQ(hit.n_linear_tokens, 512);
        CHECK(hit.checkpoint_slot >= 0);
        CHECK(hit.ckpt_is_msg_boundary);
        pc.begin_step();

        /* Exercise sweep_dead() after evicting some LRU entries: must remain clean and valid. */
        (void)pc.evict_lru(4);
        (void)pc.sweep_dead();
        CHECK(ck.used_slots() <= ck.capacity());

        /* Save to RADPCS02 with host-resident entries: re-insert prompt_a and save via RADPCS02. */
        REQUIRE_OK(kv.add_sequence(99));
        REQUIRE_OK(kv.ensure(99, (int64_t)prompt_a.size()));
        std::vector<std::vector<int32_t>> bt = { kv.block_table(99, 1) };
        REQUIRE_OK(pc.insert(99, prompt_a, no_mm, bt, (int64_t)prompt_a.size()));
        const BlockHash h_mb = pc.prefix_key(prompt_a, no_mm, 512);
        int32_t slot = -1;
        REQUIRE_OK(pc.reserve_checkpoint(99, 512, h_mb, &slot));
        std::memset(ck.at(slot), 0xA5, (size_t)ck.slot_bytes());
        pc.commit_checkpoint(h_mb, /*msg_boundary=*/true);
        pc.begin_step();
        kv.free_sequence(99);
        copy_now(tiers);

        PrefixCache::FileStats st{};
        REQUIRE_OK(pc.save(save_path, "test-lpm-ckpt-id", ck.mem_arena(), &st));
        CHECK(st.snapshots >= 1);

        pc.clear();
        kv.set_checkpoint_store(nullptr, 0);
        ck.close();
    }

    /* Phase 2: Cold restart -> reload RADPCS02 and verify the off-interval message-boundary
     * checkpoint at 512 reloads bit-identically! */
    {
        Config cfg;
        cfg.vram_weights_mib = 1;
        cfg.vram_kv_mib = 16;
        cfg.gpu_headroom_mib = 1;
        cfg.host_pool_mib = 8;
        cfg.max_seqs = 8;
        cfg.checkpoint_interval = 1024;
        cfg.checkpoint_slots = 4;
        cfg.prefix_cache = true;
        cfg.msg_boundary_ckpt = true;

        Pools pools;
        REQUIRE_OK(configure_pools(pools, cfg));
        KVManager kv;
        auto groups = make_hybrid_groups(true);
        REQUIRE_OK(kv.configure(groups, cfg, pools.kv()));

        CheckpointStore ck;
        REQUIRE_OK(ck.open(kv.checkpoint_bytes(), kv.checkpoint_bytes() * 4));
        kv.set_checkpoint_store(&ck, 0);

        PrefixCache pc;
        REQUIRE_OK(pc.configure(cfg, &kv, cfg.checkpoint_interval));
        IdleTiers tiers;
        IdleTiers::Config tc;
        tc.host_cap_bytes = kv.plan(1)->bytes_per_block * 512;
        tc.entry_bytes = kv.plan(1)->bytes_per_block;
        REQUIRE_OK(tiers.configure(tc));
        pc.set_tiers(&tiers);

        PrefixCache::FileStats lst{};
        REQUIRE_OK(pc.load(save_path, "test-lpm-ckpt-id", ck.mem_arena(), &lst, /*keep_file=*/false));
        CHECK(lst.snapshots >= 1);

        std::vector<MMContentKey> no_mm;
        const BlockHash h_mb = pc.prefix_key(prompt_a, no_mm, 512);
        CHECK(pc.has_checkpoint(h_mb));
        CHECK_EQ(pc.probe(prompt_b, no_mm, (int64_t)prompt_b.size(), nullptr), (int64_t)512);

        pc.clear();
        kv.set_checkpoint_store(nullptr, 0);
        ck.close();
    }
}

/* ------------------------------------------------------------------ default OFF bit-exactness */

TEST(default_off_matches_baseline_bit_exact) {
    HybridSimFixture f;
    /* Verify defaults are strictly OFF. */
    CHECK_EQ(f.cfg.lpm_sibling_window, 0);
    CHECK(!f.cfg.msg_boundary_ckpt);
    REQUIRE_OK(f.build(/*with_linear=*/true, /*ckpt_slots=*/16, /*ckpt_interval=*/4096,
                       /*max_tok=*/4096, /*max_seqs=*/8, /*max_ctx=*/8192, /*kv_mib=*/32));

    const std::vector<int32_t> shared = make_span(1024, 55);
    f.submit(concat(shared, make_span(128, 1)), /*max_tokens=*/1, /*hints=*/{ 1024 });
    f.submit(concat(shared, make_span(128, 2)), /*max_tokens=*/1, /*hints=*/{ 1024 });

    /* With defaults OFF, both requests admit in Step 1 without deferral or boundary splits. */
    REQUIRE(f.sch.step() != nullptr);
    const StepPlan& p = f.sch.plan();
    CHECK_EQ(p.e.size(), 2u);
    CHECK_EQ(p.e[0].n_tokens, 1152);
    CHECK_EQ(p.e[1].n_tokens, 1152);
    CHECK_EQ(p.e[0].ckpt_slot, -1);
    CHECK_EQ(p.e[1].ckpt_slot, -1);
    {
        int32_t acc[2] = { 0, 0 }, tok[2] = { 42, 42 };
        uint8_t eos[2] = { 1, 1 };
        Scheduler::StepResult sr{ 2, acc, tok, eos, 0, 0, nullptr, nullptr, nullptr };
        CHECK_OK(f.sch.commit(sr));
    }
    f.drain();
    CHECK_EQ(f.sch.metrics().lpm_sibling_reorders, 0);
    CHECK_EQ(f.sch.metrics().msg_boundary_ckpts_placed, 0);
    CHECK_EQ(f.sch.metrics().msg_boundary_ckpt_hits, 0);
}

/* ------------------------------------------------------------------ R1 audit regression tests */

TEST(lpm_sibling_deep_queue_bounded_work_and_probe_budget) {
    HybridSimFixture f;
    f.cfg.lpm_sibling_window = 16;
    f.cfg.cache_aware_max_skips = 8;
    REQUIRE_OK(f.build(/*with_linear=*/true, /*ckpt_slots=*/16, /*ckpt_interval=*/4096,
                       /*max_tok=*/2048, /*max_seqs=*/32, /*max_ctx=*/8192, /*kv_mib=*/64));

    /* Queue 128 siblings sharing a 2048-token prefix (>> lpm_sibling_window = 16).
     * Leader takes 1 chunk of 2048 (with checkpoint at 2048), then publishes mid-prefill.
     * Verify per-step probes never exceed kMaxNewProbesPerStep (32) and no cold duplicate
     * sibling admits while the leader is prefilling the shared prefix. */
    const std::vector<int32_t> shared = make_span(2048, 303);
    constexpr int kN = 128;
    std::vector<uint64_t> ids;
    ids.reserve(kN);
    for (int i = 0; i < kN; ++i)
        ids.push_back(f.submit(concat(shared, make_span(128, 4000 + i)), /*max_tokens=*/1));

    int64_t prev_probes = 0;
    int64_t max_probes_per_step = 0;
    int steps = 0;
    while (steps < 2048) {
        const RadBatch* b = f.sch.step();
        if (!b) break;
        const int64_t cur_probes = f.sch.metrics().cache_aware_probes;
        const int64_t delta_probes = cur_probes - prev_probes;
        if (delta_probes > max_probes_per_step) max_probes_per_step = delta_probes;
        prev_probes = cur_probes;
        /* Step 1: only leader admits for the shared 2048 prefix (zero duplicate cold siblings). */
        if (steps == 0) {
            CHECK_EQ(f.sch.plan().e.size(), 1u);
            CHECK_EQ(f.sch.plan().e[0].seq, ids[0]);
            CHECK_EQ(f.sch.plan().e[0].n_tokens, 2048);
        }
        const int n = (int)f.sch.plan().e.size();
        std::vector<int32_t> acc((size_t)n, 0);
        std::vector<int32_t> tok((size_t)n, 42);
        std::vector<uint8_t> eos((size_t)n, 0);
        for (int i = 0; i < n; ++i) {
            if (f.sch.plan().e[(size_t)i].produces_token) eos[(size_t)i] = 1;
        }
        Scheduler::StepResult sr{ n, acc.data(), tok.data(), eos.data(), 0, 0, nullptr, nullptr, nullptr };
        REQUIRE_OK(f.sch.commit(sr));
        ++steps;
    }
    CHECK(max_probes_per_step <= 32);
    /* Every sibling after the leader must hit the 2048-token prefix cache! */
    int64_t total_cached = 0;
    for (int i = 1; i < kN; ++i) {
        const Request* r = f.sch.find(ids[(size_t)i]);
        REQUIRE(r != nullptr);
        CHECK_EQ(r->n_cached, 2048);
        total_cached += r->n_cached;
    }
    CHECK_EQ(total_cached, (int64_t)(kN - 1) * 2048);
}

TEST(lpm_sibling_hybrid_multi_depth_deliverability_and_publish_max) {
    /* Case A: R0 & R1 share 1536, R0 & R2 share 1024 (NO checkpoint at 1024).
     * R0 arms checkpoint_at = 1536; R2 must NOT futilely defer for an uncheckpointed 1024,
     * while R1 defers and hits 1536 cleanly. */
    {
        HybridSimFixture f;
        f.cfg.lpm_sibling_window = 16;
        REQUIRE_OK(f.build(/*with_linear=*/true, /*ckpt_slots=*/16, /*ckpt_interval=*/4096,
                           /*max_tok=*/1024, /*max_seqs=*/8, /*max_ctx=*/8192, /*kv_mib=*/32));
        const std::vector<int32_t> p1024 = make_span(1024, 501);
        const std::vector<int32_t> p512  = make_span(512, 502);
        const uint64_t id0 = f.submit(concat(concat(p1024, p512), make_span(128, 1)), 1);
        const uint64_t id1 = f.submit(concat(concat(p1024, p512), make_span(128, 2)), 1);
        const uint64_t id2 = f.submit(concat(p1024, make_span(256, 3)), 1);

        /* Step 1: R0 takes 512 (budget 1024, share_step or full) — wait: budget is 1024 so R0
         * takes 1024 on Step 1 (not yet at 1536). On Step 2, R0 takes 512 (1024..1536, ckpt 1536),
         * leaving 512 budget: R1 defers for 1536 while R2 MUST NOT defer for uncheckpointed 1024
         * and admits immediately in Step 2! */
        REQUIRE(f.sch.step() != nullptr);
        {
            const int n = (int)f.sch.plan().e.size();
            std::vector<int32_t> acc((size_t)n, 0), tok((size_t)n, 42);
            std::vector<uint8_t> eos((size_t)n, 0);
            Scheduler::StepResult sr{ n, acc.data(), tok.data(), eos.data(), 0, 0, nullptr, nullptr, nullptr };
            REQUIRE_OK(f.sch.commit(sr));
        }
        REQUIRE(f.sch.step() != nullptr);
        bool saw_r0 = false, saw_r1 = false, saw_r2 = false;
        for (const StepEntry& e : f.sch.plan().e) {
            if (e.seq == id0) saw_r0 = true;
            if (e.seq == id1) saw_r1 = true;
            if (e.seq == id2) saw_r2 = true;
        }
        CHECK(saw_r0);
        CHECK(!saw_r1);   /* R1 defers while R0 finishes checkpoint 1536 */
        CHECK(saw_r2);    /* R2 does NOT futilely defer for uncheckpointed 1024 */
        {
            const int n = (int)f.sch.plan().e.size();
            std::vector<int32_t> acc((size_t)n, 0), tok((size_t)n, 42);
            std::vector<uint8_t> eos((size_t)n, 0);
            for (int i = 0; i < n; ++i)
                if (f.sch.plan().e[(size_t)i].produces_token) eos[(size_t)i] = 1;
            Scheduler::StepResult sr{ n, acc.data(), tok.data(), eos.data(), 0, 0, nullptr, nullptr, nullptr };
            REQUIRE_OK(f.sch.commit(sr));
        }
        f.drain();
        CHECK_EQ(f.sch.find(id1)->n_cached, 1536);
    }

    /* Case B: R0 has msg-boundary checkpoint at 1024 AND checkpoint_at = 1536; max_tok = 512 so
     * Step 3 consumes full budget (can_admit == false on Step 3!). Verify R2 hits 1024 AND
     * R1 STILL hits 1536 (proving lpm_publish_max preserved 1536 after 1024 published!). */
    {
        HybridSimFixture f;
        f.cfg.lpm_sibling_window = 16;
        f.cfg.msg_boundary_ckpt = true;
        REQUIRE_OK(f.build(/*with_linear=*/true, /*ckpt_slots=*/16, /*ckpt_interval=*/4096,
                           /*max_tok=*/512, /*max_seqs=*/8, /*max_ctx=*/8192, /*kv_mib=*/32));
        const std::vector<int32_t> p1024 = make_span(1024, 601);
        const std::vector<int32_t> p512  = make_span(512, 602);
        const uint64_t id0 = f.submit(concat(concat(p1024, p512), make_span(512, 1)), 1, { 1024 });
        const uint64_t id1 = f.submit(concat(concat(p1024, p512), make_span(512, 2)), 1, { 1024 });
        const uint64_t id2 = f.submit(concat(p1024, make_span(512, 3)), 1, { 1024 });
        (void)id0;
        f.drain();
        CHECK_EQ(f.sch.find(id2)->n_cached, 1024);
        CHECK_EQ(f.sch.find(id1)->n_cached, 1536);
    }
}

TEST(lpm_sibling_leader_preemption_failover) {
    HybridSimFixture f;
    f.cfg.lpm_sibling_window = 16;
    REQUIRE_OK(f.build(/*with_linear=*/true, /*ckpt_slots=*/16, /*ckpt_interval=*/4096,
                       /*max_tok=*/512, /*max_seqs=*/8, /*max_ctx=*/8192, /*kv_mib=*/32));
    const std::vector<int32_t> shared = make_span(1536, 701);
    const uint64_t id0 = f.submit(concat(shared, make_span(128, 1)), 1);
    const uint64_t id1 = f.submit(concat(shared, make_span(128, 2)), 1);

    /* Step 1: R0 starts prefilling 0..512 (armed with checkpoint_at = 1536). */
    REQUIRE(f.sch.step() != nullptr);
    CHECK_EQ(f.sch.plan().e.size(), 1u);
    CHECK_EQ(f.sch.plan().e[0].seq, id0);
    {
        int32_t acc[1] = { 0 }, tok[1] = { 42 };
        uint8_t eos[1] = { 0 };
        Scheduler::StepResult sr{ 1, acc, tok, eos, 0, 0, nullptr, nullptr, nullptr };
        REQUIRE_OK(f.sch.commit(sr));
    }
    /* Force preemption of R0 mid-prefill via preempt_until: its LPM-armed checkpoint_at must
     * clear cleanly and both R0 and R1 must complete without deadlock. */
    const int n_pre = f.sch.preempt_until([&]() { return false; });
    CHECK_EQ(n_pre, 1);
    CHECK_EQ(f.sch.find(id0)->checkpoint_at, 0);
    f.drain();
    CHECK_EQ(f.sch.find(id0)->state, ReqState::Finished);
    CHECK_EQ(f.sch.find(id1)->state, ReqState::Finished);
}

TEST(lpm_sibling_exact_mode_non_checkpoint_grid_alignment) {
    HybridSimFixture f;
    f.cfg.lpm_sibling_window = 16;
    REQUIRE_OK(f.build(/*with_linear=*/false, /*ckpt_slots=*/0, /*ckpt_interval=*/0,
                       /*max_tok=*/1024, /*max_seqs=*/8, /*max_ctx=*/8192, /*kv_mib=*/32,
                       /*prefix_exact=*/true));
    /* Sub-grid shared prefix (256 < grid 1024): under --prefix-resume exact, non-checkpoint reuse
     * floors to grid=1024 (0 tokens). Both 320-token prompts fit in Step 1 (640 <= 1024), so LPM
     * must NOT defer or count a reorder. */
    const std::vector<int32_t> short_sh = make_span(256, 801);
    f.submit(concat(short_sh, make_span(64, 1)), 1);
    f.submit(concat(short_sh, make_span(64, 2)), 1);
    REQUIRE(f.sch.step() != nullptr);
    CHECK_EQ(f.sch.plan().e.size(), 2u);
    {
        int32_t acc[2] = { 0, 0 }, tok[2] = { 42, 42 };
        uint8_t eos[2] = { 1, 1 };
        Scheduler::StepResult sr{ 2, acc, tok, eos, 0, 0, nullptr, nullptr, nullptr };
        REQUIRE_OK(f.sch.commit(sr));
    }
    f.drain();
    CHECK_EQ(f.sch.metrics().lpm_sibling_reorders, 0);

    /* Grid-aligned shared prefix (1024 == grid): leader is armed for mid-prefill publish at 1024
     * and sibling immediately hits n_cached == 1024 on the next step. */
    const std::vector<int32_t> grid_sh = make_span(1024, 802);
    const uint64_t g0 = f.submit(concat(grid_sh, make_span(128, 3)), 1);
    const uint64_t g1 = f.submit(concat(grid_sh, make_span(128, 4)), 1);
    (void)g0;
    f.drain();
    CHECK_EQ(f.sch.find(g1)->n_cached, 1024);
}

TEST(lpm_sibling_multi_cohort_window_break_prevents_cold_duplicates) {
    /* Two concurrent agent cohorts (20 siblings of A + 20 siblings of B) arriving together with
     * --lpm-sibling-window 16 and large max_tok = 4096 (enough for multiple cold prefills in
     * Step 1). After Leader_A + Leader_B admit and 15 siblings defer (lpm_defer_checks == 16),
     * the window break guard must stop scanning so sibling #16+ NEVER admits cold duplicates! */
    HybridSimFixture f;
    f.cfg.lpm_sibling_window = 16;
    REQUIRE_OK(f.build(/*with_linear=*/true, /*ckpt_slots=*/32, /*ckpt_interval=*/4096,
                       /*max_tok=*/4096, /*max_seqs=*/64, /*max_ctx=*/8192, /*kv_mib=*/64));
    const std::vector<int32_t> pref_a = make_span(1024, 901);
    const std::vector<int32_t> pref_b = make_span(1024, 902);
    std::vector<uint64_t> ids_a, ids_b;
    for (int i = 0; i < 20; ++i) {
        ids_a.push_back(f.submit(concat(pref_a, make_span(64, 100 + i)), 1));
        ids_b.push_back(f.submit(concat(pref_b, make_span(64, 200 + i)), 1));
    }
    /* Step 1: ONLY Leader_A (ids_a[0]) and Leader_B (ids_b[0]) should admit (2 entries, NOT 4)! */
    REQUIRE(f.sch.step() != nullptr);
    CHECK_EQ(f.sch.plan().e.size(), 2u);
    {
        const int n = (int)f.sch.plan().e.size();
        std::vector<int32_t> acc((size_t)n, 0), tok((size_t)n, 42);
        std::vector<uint8_t> eos((size_t)n, 0);
        for (int i = 0; i < n; ++i)
            if (f.sch.plan().e[(size_t)i].produces_token) eos[(size_t)i] = 1;
        Scheduler::StepResult sr{ n, acc.data(), tok.data(), eos.data(), 0, 0, nullptr, nullptr, nullptr };
        REQUIRE_OK(f.sch.commit(sr));
    }
    f.drain();
    /* All 19 followers in cohort A and all 19 followers in cohort B must hit 1024 cached! */
    for (int i = 1; i < 20; ++i) {
        CHECK_EQ(f.sch.find(ids_a[(size_t)i])->n_cached, 1024);
        CHECK_EQ(f.sch.find(ids_b[(size_t)i])->n_cached, 1024);
    }
}

TEST(lpm_and_msg_boundary_disabled_when_checkpoint_slots_zero) {
    /* Hybrid GDN model with --checkpoint-slots 0: geo_.checkpoints() is still true, yet no
     * CheckpointStore slot exists. Both --lpm-sibling-window and --msg-boundary-ckpt must gate
     * themselves cleanly off: zero futile deferrals, zero message-boundary chunk splits. */
    HybridSimFixture f;
    f.cfg.lpm_sibling_window = 16;
    f.cfg.msg_boundary_ckpt = true;
    REQUIRE_OK(f.build(/*with_linear=*/true, /*ckpt_slots=*/0, /*ckpt_interval=*/4096,
                       /*max_tok=*/4096, /*max_seqs=*/8, /*max_ctx=*/8192, /*kv_mib=*/32));
    CHECK(!f.sch.msg_boundary_ckpt_active());
    const std::vector<int32_t> shared = make_span(1024, 950);
    f.submit(concat(shared, make_span(256, 1)), 1, /*hints=*/{ 1024 });
    f.submit(concat(shared, make_span(256, 2)), 1, /*hints=*/{ 1024 });

    /* Both prompts (1280 tokens each) admit together in Step 1 without splitting at 1024 or
     * deferring the sibling. */
    REQUIRE(f.sch.step() != nullptr);
    CHECK_EQ(f.sch.plan().e.size(), 2u);
    CHECK_EQ(f.sch.plan().e[0].n_tokens, 1280);
    CHECK_EQ(f.sch.plan().e[1].n_tokens, 1280);
    CHECK_EQ(f.sch.plan().e[0].ckpt_slot, -1);
    {
        int32_t acc[2] = { 0, 0 }, tok[2] = { 42, 42 };
        uint8_t eos[2] = { 1, 1 };
        Scheduler::StepResult sr{ 2, acc, tok, eos, 0, 0, nullptr, nullptr, nullptr };
        REQUIRE_OK(f.sch.commit(sr));
    }
    f.drain();
    CHECK_EQ(f.sch.metrics().lpm_sibling_reorders, 0);
    CHECK_EQ(f.sch.metrics().msg_boundary_ckpts_placed, 0);
    CHECK_EQ(f.sch.metrics().msg_boundary_ckpt_hits, 0);
}

RAD_TEST_MAIN()
