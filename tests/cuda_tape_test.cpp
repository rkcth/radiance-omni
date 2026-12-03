/* cuda_tape_test.cpp -- host-side unit tests for core/device/cuda_tape.h.
 *
 * Exercises the exact TapeEngine state machine used by core/device/cuda_device.cpp over a
 * faithful in-memory mock of the CUDA Graph Runtime API (stream capture, fork/join validation,
 * instantiation, launch counting, node inspection, event completion, and handle leak tracking).
 */
#include "rad_test.h"

#include "device/cuda_tape.h"

#include <cstdint>
#include <cstring>
#include <memory>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

using rad::RadTape;
using namespace rad::cuda_tape;

struct MockStream {
    int id = 0;
};

struct MockEvent {
    int  id    = 0;
    bool ready = true;
};

struct MockGraph {
    int                              id = 0;
    std::vector<NodeDesc>            nodes;
    std::vector<std::pair<int, int>> edges;
};

struct MockExec {
    int        id       = 0;
    MockGraph* graph    = nullptr;
    int        launches = 0;
};

struct MockRuntime {
    struct CaptureState {
        MockGraph*         graph = nullptr;
        std::set<MockStream*> streams;
        std::set<MockStream*> unjoined;
        std::unordered_map<MockStream*, int> last_node;
        std::unordered_map<MockEvent*, std::pair<MockStream*, int>> ev_node;
    };

    int next_graph_id = 1;
    int next_exec_id  = 1;
    int next_event_id = 1;

    std::unordered_map<MockStream*, CaptureState*> active_cap;
    std::set<MockGraph*> live_graphs;
    std::set<MockExec*>  live_execs;
    std::set<MockEvent*> live_events;

    int total_launches = 0;
    std::vector<int> launched_exec_ids;
    std::string last_error;
    bool events_complete_immediately = true;
    int  live_ops_outside_capture = 0;

    static void* host_memset_tag() {
        static int tag = 0;
        return &tag;
    }

    int add_node(MockStream* s, const NodeDesc& nd) {
        auto it = active_cap.find(s);
        if (it == active_cap.end() || !it->second) {
            ++live_ops_outside_capture;
            return -1;
        }
        CaptureState* cs = it->second;
        const int idx = static_cast<int>(cs->graph->nodes.size());
        cs->graph->nodes.push_back(nd);
        auto prev = cs->last_node.find(s);
        if (prev != cs->last_node.end()) {
            cs->graph->edges.emplace_back(prev->second, idx);
        }
        cs->last_node[s] = idx;
        return idx;
    }

    void launch_kernel(MockStream* s, const void* fn, uint32_t gx, uint32_t bx, uint32_t smem,
                       const std::vector<uint8_t>& args) {
        NodeDesc nd;
        nd.kind          = NodeKind::Kernel;
        nd.rec_kind      = 0;
        nd.func          = fn;
        nd.grid[0]       = gx; nd.grid[1]  = 1; nd.grid[2]  = 1;
        nd.block[0]      = bx; nd.block[1] = 1; nd.block[2] = 1;
        nd.smem_bytes    = smem;
        nd.has_arg_bytes = true;
        nd.arg_bytes     = args;
        (void)add_node(s, nd);
    }

    void launch_memcpy(MockStream* s, void* dst, const void* src, size_t bytes) {
        NodeDesc nd;
        nd.kind     = NodeKind::Memcpy;
        nd.rec_kind = 0;
        nd.dst_ptr  = dst;
        nd.src_ptr  = src;
        nd.width    = bytes;
        nd.height   = 1;
        nd.depth    = 1;
        (void)add_node(s, nd);
    }

    void launch_host_memset(MockStream* s, HostMemsetPayload* payload) {
        NodeDesc nd;
        nd.kind           = NodeKind::Host;
        nd.rec_kind       = 0;
        nd.host_fn        = host_memset_tag();
        nd.host_data      = payload;
        nd.is_host_memset = (payload != nullptr);
        if (payload) nd.host_memset = *payload;
        (void)add_node(s, nd);
    }

    int record_event(MockEvent* e, MockStream* s) {
        auto it = active_cap.find(s);
        if (it != active_cap.end() && it->second) {
            NodeDesc nd;
            nd.kind      = NodeKind::EventRecord;
            nd.rec_kind  = 1;
            nd.event_ptr = e;
            const int idx = add_node(s, nd);
            it->second->ev_node[e] = { s, idx };
        } else {
            e->ready = events_complete_immediately;
        }
        return RAD_OK;
    }

    int wait_event(MockStream* dst, MockEvent* e) {
        /* If `e` was recorded on a capturing stream, `dst` forks into / joins that capture. */
        CaptureState* cap = nullptr;
        MockStream* src = nullptr;
        int src_node = -1;
        for (const auto& kv : active_cap) {
            auto eit = kv.second->ev_node.find(e);
            if (eit != kv.second->ev_node.end()) {
                cap      = kv.second;
                src      = eit->second.first;
                src_node = eit->second.second;
                break;
            }
        }
        if (cap) {
            const bool dst_was_in = (active_cap.find(dst) != active_cap.end());
            active_cap[dst] = cap;
            cap->streams.insert(dst);
            if (!dst_was_in) cap->unjoined.insert(dst);
            if (dst_was_in && src != dst) cap->unjoined.erase(src);

            NodeDesc nd;
            nd.kind      = NodeKind::EventWait;
            nd.rec_kind  = 1;
            nd.event_ptr = e;
            const int idx = add_node(dst, nd);
            if (src_node >= 0) cap->graph->edges.emplace_back(src_node, idx);
        }
        return RAD_OK;
    }
};

struct MockTapeOps {
    using StreamT = MockStream*;
    using EventT  = MockEvent*;
    using GraphT  = MockGraph*;
    using ExecT   = MockExec*;

    MockRuntime* rt = nullptr;

    void set_error(const char* msg) const {
        rt->last_error = msg ? msg : "";
    }

    int begin_capture(StreamT s) const {
        if (rt->active_cap.count(s)) return RAD_E_STATE;
        auto* cs = new MockRuntime::CaptureState();
        cs->graph = new MockGraph();
        cs->graph->id = rt->next_graph_id++;
        cs->streams.insert(s);
        rt->active_cap[s] = cs;
        rt->live_graphs.insert(cs->graph);
        return RAD_OK;
    }

    int end_capture(StreamT s, GraphT* out_graph) const {
        auto it = rt->active_cap.find(s);
        if (it == rt->active_cap.end() || !it->second) return RAD_E_STATE;
        MockRuntime::CaptureState* cs = it->second;
        const bool had_unjoined = !cs->unjoined.empty();
        MockGraph* g = cs->graph;
        for (MockStream* ms : cs->streams) rt->active_cap.erase(ms);
        delete cs;
        if (had_unjoined) {
            rt->live_graphs.erase(g);
            delete g;
            *out_graph = nullptr;
            rt->last_error = "cudaErrorStreamCaptureUnjoined";
            return RAD_E_DEVICE;
        }
        *out_graph = g;
        return RAD_OK;
    }

    int capture_node_count(StreamT s, int* out_count) const {
        auto it = rt->active_cap.find(s);
        if (it == rt->active_cap.end() || !it->second) {
            *out_count = 0;
            return RAD_OK;
        }
        *out_count = static_cast<int>(it->second->graph->nodes.size());
        return RAD_OK;
    }

    int instantiate(GraphT g, ExecT* out_exec) const {
        auto* ex = new MockExec();
        ex->id = rt->next_exec_id++;
        ex->graph = g;
        rt->live_execs.insert(ex);
        *out_exec = ex;
        return RAD_OK;
    }

    int launch(ExecT ex, StreamT) const {
        if (!ex || !rt->live_execs.count(ex)) return RAD_E_INVAL;
        ++ex->launches;
        ++rt->total_launches;
        rt->launched_exec_ids.push_back(ex->id);
        /* Run any captured host-memset nodes to verify live payload safety on every replay. */
        if (ex->graph) {
            for (const NodeDesc& nd : ex->graph->nodes) {
                if (nd.kind == NodeKind::Host && nd.is_host_memset && nd.host_data) {
                    const auto* p = static_cast<const HostMemsetPayload*>(nd.host_data);
                    if (p->dst && p->bytes > 0) std::memset(p->dst, p->value & 0xFF, p->bytes);
                }
            }
        }
        return RAD_OK;
    }

    void destroy_exec(ExecT ex) const {
        if (!ex) return;
        rt->live_execs.erase(ex);
        delete ex;
    }

    void destroy_graph(GraphT g) const {
        if (!g) return;
        rt->live_graphs.erase(g);
        delete g;
    }

    int create_event(EventT* out) const {
        auto* ev = new MockEvent();
        ev->id = rt->next_event_id++;
        ev->ready = true;
        rt->live_events.insert(ev);
        *out = ev;
        return RAD_OK;
    }

    void destroy_event(EventT ev) const {
        if (!ev) return;
        rt->live_events.erase(ev);
        delete ev;
    }

    int record_event(EventT ev, StreamT s) const {
        return rt->record_event(ev, s);
    }

    int wait_event(StreamT s, EventT ev) const {
        return rt->wait_event(s, ev);
    }

    int query_event(EventT ev) const {
        if (!ev) return RAD_E_INVAL;
        return ev->ready ? 1 : 0;
    }

    int stream_is_capturing(StreamT s, bool* out_active) const {
        *out_active = (rt->active_cap.count(s) != 0);
        return RAD_OK;
    }

    int inspect_graph(GraphT g, GraphSnapshot* out) const {
        if (!g || !out) return RAD_E_INVAL;
        out->nodes = g->nodes;
        out->edges = g->edges;
        return RAD_OK;
    }
};

using Engine = TapeEngine<MockTapeOps>;

const int kKernelA = 1;
const int kKernelB = 2;
const int kKernelC = 3;

}  /* namespace */

TEST(single_stretch_capture_executes_and_replays) {
    MockRuntime rt;
    Engine eng(MockTapeOps{ &rt });
    MockStream s0{ 0 };

    /* Refuses tape_begin before stream is bound. */
    CHECK(eng.tape_begin() == RAD_E_STATE);

    eng.set_stream(&s0);
    CHECK(eng.tape_begin() == RAD_OK);
    CHECK(eng.tape_begin() == RAD_E_STATE); /* nested begin refused */
    CHECK(eng.tape_mark() == 0);

    rt.launch_kernel(&s0, &kKernelA, 16, 256, 0, { 1, 2, 3, 4 });
    CHECK(eng.tape_mark() == 1);
    rt.launch_kernel(&s0, &kKernelB, 32, 128, 1024, { 5, 6 });
    CHECK(eng.tape_mark() == 2);
    rt.launch_kernel(&s0, &kKernelC, 8, 64, 0, { 7, 8, 9 });
    CHECK(eng.tape_mark() == 3);

    /* Nothing launched yet while capturing; closing launches the captured stretch once. */
    CHECK(rt.total_launches == 0);
    RadTape t = eng.tape_end(1);
    CHECK(t != nullptr);
    CHECK(rt.total_launches == 1);
    CHECK(eng.tape_len(t) == 3);

    /* Replay launches the exact same exec again. */
    CHECK(eng.tape_play(t, 0, 3) == RAD_OK);
    CHECK(rt.total_launches == 2);
    CHECK(rt.launched_exec_ids.size() == 2);
    CHECK(rt.launched_exec_ids[0] == rt.launched_exec_ids[1]);

    eng.tape_destroy(t);
    CHECK(rt.live_graphs.empty());
    CHECK(rt.live_execs.empty());
    CHECK(rt.live_events.empty());
}

TEST(per_stretch_cuts_and_alignment) {
    MockRuntime rt;
    Engine eng(MockTapeOps{ &rt });
    MockStream s0{ 0 };
    eng.set_stream(&s0);
    CHECK(eng.tape_begin() == RAD_OK);

    /* Stretch 0: [0, 2) */
    rt.launch_kernel(&s0, &kKernelA, 4, 64, 0, { 1 });
    rt.launch_kernel(&s0, &kKernelB, 4, 64, 0, { 2 });
    CHECK(eng.tape_cut() == 2);
    CHECK(rt.total_launches == 1); /* Stretch 0 executed immediately at cut */

    /* Stretch 1: [2, 5) followed by pause (live host-work seam) */
    rt.launch_kernel(&s0, &kKernelA, 8, 64, 0, { 3 });
    rt.launch_kernel(&s0, &kKernelB, 8, 64, 0, { 4 });
    rt.launch_kernel(&s0, &kKernelC, 8, 64, 0, { 5 });
    eng.tape_pause(1);
    CHECK(rt.total_launches == 2); /* Stretch 1 executed on pause */
    CHECK(eng.tape_mark() == 5);
    /* Live op while paused is NOT captured into the tape. */
    rt.launch_kernel(&s0, &kKernelA, 1, 1, 0, { 99 });
    CHECK(rt.live_ops_outside_capture == 1);
    CHECK(eng.tape_mark() == 5);
    eng.tape_pause(0);

    /* Stretch 2: [5, 7) */
    rt.launch_kernel(&s0, &kKernelB, 2, 32, 0, { 6 });
    rt.launch_kernel(&s0, &kKernelC, 2, 32, 0, { 7 });
    CHECK(eng.tape_cut() == 7);
    CHECK(rt.total_launches == 3);

    RadTape t = eng.tape_end(1);
    CHECK(t != nullptr);
    CHECK(eng.tape_len(t) == 7);
    CHECK(rt.total_launches == 3); /* trailing empty capture discarded without extra launch */

    /* Exact single-stretch and multi-stretch aligned plays succeed. */
    CHECK(eng.tape_play(t, 0, 2) == RAD_OK);
    CHECK(rt.total_launches == 4);
    CHECK(eng.tape_play(t, 2, 5) == RAD_OK);
    CHECK(rt.total_launches == 5);
    CHECK(eng.tape_play(t, 5, 7) == RAD_OK);
    CHECK(rt.total_launches == 6);
    CHECK(eng.tape_play(t, 2, 7) == RAD_OK); /* spans stretches 1 and 2 */
    CHECK(rt.total_launches == 8);
    CHECK(eng.tape_play(t, 0, 7) == RAD_OK); /* spans all 3 stretches */
    CHECK(rt.total_launches == 11);

    /* Empty plays aligned on stretch boundaries are valid no-ops. */
    CHECK(eng.tape_play(t, 0, 0) == RAD_OK);
    CHECK(eng.tape_play(t, 2, 2) == RAD_OK);
    CHECK(eng.tape_play(t, 5, 5) == RAD_OK);
    CHECK(eng.tape_play(t, 7, 7) == RAD_OK);
    CHECK(rt.total_launches == 11);

    /* Misaligned / invalid ranges are strictly refused. */
    CHECK(eng.tape_play(t, 1, 2) == RAD_E_INVAL);
    CHECK(eng.tape_play(t, 0, 3) == RAD_E_INVAL);
    CHECK(eng.tape_play(t, 2, 6) == RAD_E_INVAL);
    CHECK(eng.tape_play(t, 1, 6) == RAD_E_INVAL);
    CHECK(eng.tape_play(t, 1, 1) == RAD_E_INVAL);
    CHECK(eng.tape_play(t, -1, 2) == RAD_E_INVAL);
    CHECK(eng.tape_play(t, 5, 2) == RAD_E_INVAL);
    CHECK(eng.tape_play(t, 0, 8) == RAD_E_INVAL);
    CHECK(eng.tape_play(nullptr, 0, 0) == RAD_E_INVAL);
    CHECK(rt.total_launches == 11);

    eng.tape_destroy(t);
    CHECK(rt.live_graphs.empty());
    CHECK(rt.live_execs.empty());
    CHECK(rt.live_events.empty());
}

TEST(nested_pause_and_empty_stretch_elision) {
    MockRuntime rt;
    Engine eng(MockTapeOps{ &rt });
    MockStream s0{ 0 };
    eng.set_stream(&s0);
    CHECK(eng.tape_begin() == RAD_OK);

    rt.launch_kernel(&s0, &kKernelA, 1, 32, 0, {});
    CHECK(eng.tape_cut() == 1);
    /* Cut immediately followed by nested pause: empty stretch elided cleanly. */
    eng.tape_pause(1);
    eng.tape_pause(1);
    rt.launch_kernel(&s0, &kKernelB, 1, 32, 0, {}); /* live while depth == 2 */
    eng.tape_pause(0);
    rt.launch_kernel(&s0, &kKernelB, 1, 32, 0, {}); /* still paused, depth == 1 */
    CHECK(rt.live_ops_outside_capture == 2);
    eng.tape_pause(0);

    /* Back in capture (depth == 0). */
    rt.launch_kernel(&s0, &kKernelC, 2, 32, 0, {});
    RadTape t = eng.tape_end(1);
    CHECK(t != nullptr);
    CHECK(eng.tape_len(t) == 2);
    CHECK(eng.tape_play(t, 0, 1) == RAD_OK);
    CHECK(eng.tape_play(t, 1, 2) == RAD_OK);

    eng.tape_destroy(t);
    CHECK(rt.live_graphs.empty());
    CHECK(rt.live_execs.empty());
    CHECK(rt.live_events.empty());
}

TEST(second_lane_fork_join_and_auto_join) {
    MockRuntime rt;
    Engine eng(MockTapeOps{ &rt });
    MockStream s0{ 0 }, s1{ 1 };
    MockEvent  e0{ 10 }, e1{ 11 };

    /* Case 1: Explicit fork and join inside capture. */
    eng.set_stream(&s0);
    CHECK(eng.tape_begin() == RAD_OK);
    rt.launch_kernel(&s0, &kKernelA, 4, 64, 0, { 1 });
    rt.record_event(&e0, &s0);
    eng.note_event_record(&e0, &s0);
    rt.wait_event(&s1, &e0);
    eng.note_event_wait(&s1, &e0);
    rt.launch_kernel(&s1, &kKernelB, 4, 64, 0, { 2 });
    rt.record_event(&e1, &s1);
    eng.note_event_record(&e1, &s1);
    rt.wait_event(&s0, &e1);
    eng.note_event_wait(&s0, &e1);
    rt.launch_kernel(&s0, &kKernelC, 4, 64, 0, { 3 });
    RadTape t_explicit = eng.tape_end(1);
    CHECK(t_explicit != nullptr);
    /* 3 kernels + 4 explicit event nodes = 7 nodes, zero auto-join nodes needed. */
    CHECK(eng.tape_len(t_explicit) == 7);

    /* Case 2: Side stream still unjoined at tape_end -> deterministic auto-join prevents error. */
    CHECK(eng.tape_begin() == RAD_OK);
    rt.launch_kernel(&s0, &kKernelA, 4, 64, 0, { 1 });
    rt.record_event(&e0, &s0);
    eng.note_event_record(&e0, &s0);
    rt.wait_event(&s1, &e0);
    eng.note_event_wait(&s1, &e0);
    rt.launch_kernel(&s1, &kKernelB, 4, 64, 0, { 2 });
    RadTape t_auto = eng.tape_end(1);
    CHECK(t_auto != nullptr);
    /* 2 kernels + 2 fork events + 2 auto-join events = 6 nodes. */
    CHECK(eng.tape_len(t_auto) == 6);

    eng.tape_destroy(t_explicit);
    eng.tape_destroy(t_auto);
    CHECK(rt.live_graphs.empty());
    CHECK(rt.live_execs.empty());
    CHECK(rt.live_events.empty());
}

TEST(host_memset_captured_replay_and_diff) {
    MockRuntime rt;
    Engine eng(MockTapeOps{ &rt });
    MockStream s0{ 0 };
    uint8_t buf[16] = {};

    auto record_one = [&](int fill_val) -> RadTape {
        eng.set_stream(&s0);
        CHECK(eng.tape_begin() == RAD_OK);
        HostMemsetPayload* p = eng.alloc_captured_host_memset(&s0, buf, fill_val, sizeof buf);
        CHECK(p != nullptr);
        rt.launch_host_memset(&s0, p);
        return eng.tape_end(1);
    };

    RadTape t1 = record_one(0x5A);
    CHECK(t1 != nullptr);
    CHECK(buf[0] == 0x5A && buf[15] == 0x5A);

    /* Overwrite buffer and replay twice to prove payload survives across repeated launches. */
    std::memset(buf, 0x00, sizeof buf);
    CHECK(eng.tape_play(t1, 0, 1) == RAD_OK);
    CHECK(buf[0] == 0x5A && buf[15] == 0x5A);
    std::memset(buf, 0x11, sizeof buf);
    CHECK(eng.tape_play(t1, 0, 1) == RAD_OK);
    CHECK(buf[0] == 0x5A && buf[15] == 0x5A);

    /* Second identical recording has a distinct HostMemsetPayload* address but identical values. */
    RadTape t2 = record_one(0x5A);
    CHECK(t2 != nullptr);
    char why[256] = {};
    CHECK(eng.tape_diff(t1, t2, why, static_cast<int>(sizeof why)) == -1);

    /* Different fill value is detected by tape_diff. */
    RadTape t3 = record_one(0x3C);
    CHECK(t3 != nullptr);
    CHECK(eng.tape_diff(t1, t3, why, static_cast<int>(sizeof why)) == 0);
    CHECK(std::strstr(why, "host memset") != nullptr);

    eng.tape_destroy(t1);
    eng.tape_destroy(t2);
    eng.tape_destroy(t3);
    CHECK(rt.live_graphs.empty());
    CHECK(rt.live_execs.empty());
    CHECK(rt.live_events.empty());
}

TEST(tape_diff_detects_every_mismatch) {
    MockRuntime rt;
    Engine eng(MockTapeOps{ &rt });
    MockStream s0{ 0 };
    uint8_t src[32] = {}, dst[32] = {};

    auto record_pair = [&](uint32_t gx, const std::vector<uint8_t>& args, size_t copy_bytes,
                           const void* k2) -> RadTape {
        eng.set_stream(&s0);
        CHECK(eng.tape_begin() == RAD_OK);
        rt.launch_kernel(&s0, &kKernelA, gx, 128, 0, args);
        rt.launch_memcpy(&s0, dst, src, copy_bytes);
        rt.launch_kernel(&s0, k2, 8, 64, 256, { 10, 20 });
        return eng.tape_end(1);
    };

    RadTape base = record_pair(16, { 1, 2, 3, 4 }, 32, &kKernelB);
    RadTape same = record_pair(16, { 1, 2, 3, 4 }, 32, &kKernelB);
    RadTape diff_grid = record_pair(32, { 1, 2, 3, 4 }, 32, &kKernelB);
    RadTape diff_arg  = record_pair(16, { 1, 2, 9, 4 }, 32, &kKernelB);
    RadTape diff_copy = record_pair(16, { 1, 2, 3, 4 }, 16, &kKernelB);
    RadTape diff_func = record_pair(16, { 1, 2, 3, 4 }, 32, &kKernelC);

    char why[256] = {};
    CHECK(eng.tape_diff(base, same, why, static_cast<int>(sizeof why)) == -1);
    CHECK(eng.tape_diff(base, diff_grid, why, static_cast<int>(sizeof why)) == 0);
    CHECK(eng.tape_diff(base, diff_arg,  why, static_cast<int>(sizeof why)) == 0);
    CHECK(std::strstr(why, "byte 2") != nullptr);
    CHECK(eng.tape_diff(base, diff_copy, why, static_cast<int>(sizeof why)) == 1);
    CHECK(eng.tape_diff(base, diff_func, why, static_cast<int>(sizeof why)) == 2);

    eng.tape_destroy(base);
    eng.tape_destroy(same);
    eng.tape_destroy(diff_grid);
    eng.tape_destroy(diff_arg);
    eng.tape_destroy(diff_copy);
    eng.tape_destroy(diff_func);
}

TEST(tape_record_and_set_overlap) {
    MockRuntime rt;
    Engine eng(MockTapeOps{ &rt });
    MockStream s0{ 0 };
    MockEvent  e0{ 20 };
    eng.set_stream(&s0);
    CHECK(eng.tape_begin() == RAD_OK);
    rt.launch_kernel(&s0, &kKernelA, 4, 64, 0, { 1 });
    rt.record_event(&e0, &s0);
    eng.note_event_record(&e0, &s0);
    rt.launch_kernel(&s0, &kKernelB, 4, 64, 0, { 2 });
    RadTape t = eng.tape_end(1);
    CHECK(t != nullptr);
    CHECK(eng.tape_len(t) == 3);

    int kind = -1;
    uint32_t q0 = 0, q1 = 0, q2 = 0;
    CHECK(eng.tape_record(t, 0, &kind, &q0) == RAD_OK && kind == 0 && q0 > 0);
    CHECK(eng.tape_record(t, 1, &kind, &q1) == RAD_OK && kind == 1 && q1 == q0);
    CHECK(eng.tape_record(t, 2, &kind, &q2) == RAD_OK && kind == 0 && q2 == q0);
    CHECK(eng.tape_record(t, 3, &kind, &q2) == RAD_E_INVAL);

    CHECK(eng.tape_set_overlap(t, 0, 1) == RAD_OK);
    CHECK(eng.tape_set_overlap(t, 1, 1) == RAD_E_INVAL); /* event record cannot overlap */
    CHECK(eng.tape_set_overlap(t, 2, 1) == RAD_OK);
    CHECK(eng.tape_set_overlap(t, -1, 1) == RAD_E_INVAL);

    eng.tape_destroy(t);
}

TEST(deferred_destroy_and_keep_zero_retirement) {
    MockRuntime rt;
    rt.events_complete_immediately = false; /* Simulate GPU still busy on play. */
    Engine eng(MockTapeOps{ &rt });
    MockStream s0{ 0 };
    eng.set_stream(&s0);

    CHECK(eng.tape_begin() == RAD_OK);
    rt.launch_kernel(&s0, &kKernelA, 4, 64, 0, { 1 });
    RadTape t = eng.tape_end(1);
    CHECK(t != nullptr);

    /* Destroy while GPU event is still pending: tape must stay retired, not freed immediately. */
    eng.tape_destroy(t);
    CHECK(eng.retired_count() == 1);
    CHECK(rt.live_execs.size() == 1);

    /* Also test keep=0 after stretch 0 already launched: deferred retirement keeps exec alive. */
    CHECK(eng.tape_begin() == RAD_OK);
    rt.launch_kernel(&s0, &kKernelA, 2, 32, 0, { 2 });
    CHECK(eng.tape_cut() == 1);
    rt.launch_kernel(&s0, &kKernelB, 2, 32, 0, { 3 });
    CHECK(eng.tape_end(0) == nullptr);
    CHECK(eng.retired_count() == 2);
    CHECK(rt.live_execs.size() == 2);

    /* Complete all pending GPU events and reap -> all handles cleanly destroyed. */
    for (MockEvent* ev : rt.live_events) ev->ready = true;
    eng.tape_reap();
    CHECK(eng.retired_count() == 0);
    CHECK(rt.live_graphs.empty());
    CHECK(rt.live_execs.empty());
    CHECK(rt.live_events.empty());
}

TEST(uncapturable_op_refuses_recording) {
    MockRuntime rt;
    Engine eng(MockTapeOps{ &rt });
    MockStream s0{ 0 };
    eng.set_stream(&s0);
    CHECK(eng.tape_begin() == RAD_OK);
    rt.launch_kernel(&s0, &kKernelA, 4, 64, 0, { 1 });
    eng.note_uncapturable(&s0, "rad_stream_sync called during CUDA stream capture");
    RadTape t = eng.tape_end(1);
    CHECK(t == nullptr);
    CHECK(rt.last_error.find("rad_stream_sync") != std::string::npos);
    CHECK(rt.live_graphs.empty());
    CHECK(rt.live_execs.empty());
    CHECK(rt.live_events.empty());
}

RAD_TEST_MAIN()
