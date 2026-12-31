/* cuda_tape_test.cpp -- host-side unit tests for core/device/cuda_tape.h.
 *
 * Exercises the exact TapeEngine state machine used by core/device/cuda_device.cpp over a
 * faithful in-memory mock of the CUDA 12.8 Graph Runtime API:
 *   - Internal `record_event_internal` / `wait_event_internal` create graph dependency edges
 *     WITHOUT adding spurious event nodes (matching real CUDA stream capture).
 *   - External `record_event_external` (for RAD_EVENT_HOST_WAIT events) adds an EventRecord node
 *     that re-signals the event on every graph launch/replay.
 *   - Waiting internally on a non-captured event fails with `cudaErrorStreamCaptureIsolation`.
 *   - Re-using a forked side stream after join without joining again fails with
 *     `cudaErrorStreamCaptureUnjoined`.
 *   - Tests permuted `cudaGraphGetNodes` order, mid-stretch `tape_pause` audit equivalence,
 *     zero silent dropped work on `bad` / `inspect_graph` failure, and partial play retirement.
 */
#include "rad_test.h"

#include "device/cuda_tape.h"

#include <algorithm>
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
    int  id           = 0;
    bool ready        = true;
    int  signal_count = 0;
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
        MockGraph*            graph   = nullptr;
        MockStream*           primary = nullptr;
        std::set<MockStream*> streams;
        /* Streams that have emitted work or forked since their last join into primary. */
        std::set<MockStream*> unjoined;
        std::unordered_map<MockStream*, int> last_node;
        /* Internal capture events map to (source stream, source node index). */
        std::unordered_map<MockEvent*, std::pair<MockStream*, int>> internal_ev;
    };

    int next_graph_id = 1;
    int next_exec_id  = 1;
    int next_event_id = 1;

    std::unordered_map<MockStream*, CaptureState*> active_cap;
    std::set<MockGraph*> live_graphs;
    std::set<MockExec*>  live_execs;
    std::set<MockEvent*> live_events;

    int  total_launches             = 0;
    int  total_kernels_executed     = 0;
    int  live_ops_outside_capture   = 0;
    int  fail_launch_after          = -1; /* >=0: fail launch when total_launches == value */
    bool fail_inspect               = false;
    bool permute_get_nodes          = false;
    bool events_complete_immediately = true;
    std::vector<int> launched_exec_ids;
    std::vector<std::pair<MockStream*, MockStream*>> live_stream_syncs;
    std::unordered_map<MockEvent*, MockStream*>      last_ext_rec_stream;
    std::string      last_error;

    static void* host_memset_tag() {
        static int tag = 0;
        return &tag;
    }

    int add_node(MockStream* s, const NodeDesc& nd) {
        auto it = active_cap.find(s);
        if (it == active_cap.end() || !it->second) {
            ++live_ops_outside_capture;
            if (nd.kind == NodeKind::Kernel) ++total_kernels_executed;
            return -1;
        }
        CaptureState* cs = it->second;
        const int idx = static_cast<int>(cs->graph->nodes.size());
        cs->graph->nodes.push_back(nd);
        auto prev = cs->last_node.find(s);
        if (prev != cs->last_node.end() && prev->second >= 0) {
            cs->graph->edges.emplace_back(prev->second, idx);
        }
        cs->last_node[s] = idx;
        /* Any work emitted on a side stream marks it unjoined until joined back into primary! */
        if (s != cs->primary) cs->unjoined.insert(s);
        return idx;
    }

    void launch_kernel(MockStream* s, const void* fn, uint32_t gx, uint32_t bx, uint32_t smem,
                       const std::vector<uint8_t>& args, const char* func_name = nullptr,
                       bool is_opaque_driver_launch = false) {
        NodeDesc nd;
        nd.kind          = NodeKind::Kernel;
        nd.rec_kind      = 0;
        nd.func          = fn;
        if (func_name) nd.func_name = func_name;
        nd.grid[0]       = gx; nd.grid[1]  = 1; nd.grid[2]  = 1;
        nd.block[0]      = bx; nd.block[1] = 1; nd.block[2] = 1;
        nd.smem_bytes    = smem;
        const bool cmp_args =
            rad::cuda_tape::should_compare_cuda_kernel_args(func_name, is_opaque_driver_launch);
        nd.has_arg_bytes = cmp_args;
        if (cmp_args) nd.arg_bytes = args;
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

    void launch_other(MockStream* s, int other_type) {
        NodeDesc nd;
        nd.kind       = NodeKind::Other;
        nd.rec_kind   = 0;
        nd.other_type = other_type;
        (void)add_node(s, nd);
    }

    void launch_empty(MockStream* s) {
        NodeDesc nd;
        nd.kind     = NodeKind::Empty;
        nd.rec_kind = 1;
        (void)add_node(s, nd);
    }

    /* Internal event record: creates NO graph node; tracks dependency frontier inside capture. */
    int record_event_internal(MockEvent* e, MockStream* s) {
        auto it = active_cap.find(s);
        if (it != active_cap.end() && it->second) {
            CaptureState* cs = it->second;
            auto prev = cs->last_node.find(s);
            const int node_idx = (prev != cs->last_node.end()) ? prev->second : -1;
            cs->internal_ev[e] = { s, node_idx };
        } else {
            e->ready = events_complete_immediately;
            ++e->signal_count;
        }
        return RAD_OK;
    }

    /* External event record: emits a real EventRecord node during capture (or signals live). */
    int record_event_external(MockEvent* e, MockStream* s) {
        auto it = active_cap.find(s);
        if (it != active_cap.end() && it->second) {
            NodeDesc nd;
            nd.kind      = NodeKind::EventRecord;
            nd.rec_kind  = 1;
            nd.event_ptr = e;
            (void)add_node(s, nd);
        } else {
            e->ready = events_complete_immediately;
            ++e->signal_count;
            last_ext_rec_stream[e] = s;
        }
        return RAD_OK;
    }

    int wait_event_external(MockStream* dst, MockEvent* e) {
        if (active_cap.count(dst)) {
            NodeDesc nd;
            nd.kind      = NodeKind::EventWait;
            nd.rec_kind  = 1;
            nd.event_ptr = e;
            (void)add_node(dst, nd);
            return RAD_OK;
        }
        auto it = last_ext_rec_stream.find(e);
        if (it != last_ext_rec_stream.end()) {
            live_stream_syncs.emplace_back(it->second, dst);
        }
        return RAD_OK;
    }

    /* Internal event wait: strictly enforces CUDA's capture isolation rules. */
    int wait_event_internal(MockStream* dst, MockEvent* e) {
        auto dst_it = active_cap.find(dst);
        const bool dst_capturing = (dst_it != active_cap.end() && dst_it->second != nullptr);

        CaptureState* src_cap = nullptr;
        MockStream*   src     = nullptr;
        int           src_node = -1;
        for (const auto& kv : active_cap) {
            if (!kv.second) continue;
            auto eit = kv.second->internal_ev.find(e);
            if (eit != kv.second->internal_ev.end()) {
                src_cap  = kv.second;
                src      = eit->second.first;
                src_node = eit->second.second;
                break;
            }
        }

        if (dst_capturing && !src_cap) {
            /* Capturing stream waiting internally on a non-captured event is illegal in CUDA! */
            last_error = "cudaErrorStreamCaptureIsolation";
            return RAD_E_DEVICE;
        }
        if (src_cap) {
            active_cap[dst] = src_cap;
            src_cap->streams.insert(dst);
            if (dst != src_cap->primary) {
                src_cap->unjoined.insert(dst);
                if (src_node >= 0 && !src_cap->last_node.count(dst)) {
                    src_cap->last_node[dst] = src_node;
                }
            } else if (src != dst) {
                src_cap->unjoined.erase(src);
                if (src_node >= 0 && src_cap->last_node.count(dst) &&
                    src_cap->last_node[dst] >= 0 && src_cap->last_node[dst] != src_node) {
                    /* Track join dependency for next node on primary via edge if needed. */
                }
            }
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
        cs->graph   = new MockGraph();
        cs->graph->id = rt->next_graph_id++;
        cs->primary = s;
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
        if (rt->fail_launch_after >= 0 && rt->total_launches == rt->fail_launch_after) {
            rt->last_error = "injected launch failure";
            return RAD_E_DEVICE;
        }
        ++ex->launches;
        ++rt->total_launches;
        rt->launched_exec_ids.push_back(ex->id);
        if (ex->graph) {
            for (const NodeDesc& nd : ex->graph->nodes) {
                if (nd.kind == NodeKind::Kernel) ++rt->total_kernels_executed;
                if (nd.kind == NodeKind::Host && nd.is_host_memset && nd.host_data) {
                    const auto* p = static_cast<const HostMemsetPayload*>(nd.host_data);
                    if (p->dst && p->bytes > 0) std::memset(p->dst, p->value & 0xFF, p->bytes);
                }
                if (nd.kind == NodeKind::EventRecord && nd.event_ptr) {
                    auto* ev = const_cast<MockEvent*>(static_cast<const MockEvent*>(nd.event_ptr));
                    ev->ready = rt->events_complete_immediately;
                    ++ev->signal_count;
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

    int record_event_internal(EventT ev, StreamT s) const {
        return rt->record_event_internal(ev, s);
    }

    int wait_event_internal(StreamT s, EventT ev) const {
        return rt->wait_event_internal(s, ev);
    }

    int record_event_external(EventT ev, StreamT s) const {
        return rt->record_event_external(ev, s);
    }

    int wait_event_external(StreamT s, EventT ev) const {
        return rt->wait_event_external(s, ev);
    }

    int sync_stream(StreamT s) const {
        /* Enforce CUDA's real rule: cudaStreamSynchronize on an actively capturing stream fails
         * with cudaErrorStreamCaptureUnsupported! */
        if (rt->active_cap.count(s)) {
            rt->last_error = "cudaErrorStreamCaptureUnsupported";
            return RAD_E_DEVICE;
        }
        return RAD_OK;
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
        if (rt->fail_inspect) return RAD_E_DEVICE;
        if (!rt->permute_get_nodes || g->nodes.size() <= 1) {
            out->nodes = g->nodes;
            out->edges = g->edges;
            return RAD_OK;
        }
        /* Reverse node enumeration order (simulating unspecified cudaGraphGetNodes order). */
        const size_t n = g->nodes.size();
        out->nodes.resize(n);
        for (size_t i = 0; i < n; ++i) out->nodes[n - 1 - i] = g->nodes[i];
        out->edges.clear();
        for (const auto& e : g->edges) {
            out->edges.emplace_back(static_cast<int>(n - 1 - static_cast<size_t>(e.first)),
                                    static_cast<int>(n - 1 - static_cast<size_t>(e.second)));
        }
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

    CHECK(eng.tape_begin() == RAD_E_STATE);

    eng.set_stream(&s0);
    CHECK(eng.tape_begin() == RAD_OK);
    CHECK(eng.tape_begin() == RAD_E_STATE);
    CHECK(eng.tape_mark() == 0);

    rt.launch_kernel(&s0, &kKernelA, 16, 256, 0, { 1, 2, 3, 4 });
    CHECK(eng.tape_mark() == 1);
    rt.launch_kernel(&s0, &kKernelB, 32, 128, 1024, { 5, 6 });
    CHECK(eng.tape_mark() == 2);
    rt.launch_kernel(&s0, &kKernelC, 8, 64, 0, { 7, 8, 9 });
    CHECK(eng.tape_mark() == 3);

    CHECK(rt.total_launches == 0);
    RadTape t = eng.tape_end(1);
    CHECK(t != nullptr);
    CHECK(rt.total_launches == 1);
    CHECK(rt.total_kernels_executed == 3);
    CHECK(eng.tape_len(t) == 3);

    CHECK(eng.tape_play(t, 0, 3) == RAD_OK);
    CHECK(rt.total_launches == 2);
    CHECK(rt.total_kernels_executed == 6);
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

    rt.launch_kernel(&s0, &kKernelA, 4, 64, 0, { 1 });
    rt.launch_kernel(&s0, &kKernelB, 4, 64, 0, { 2 });
    CHECK(eng.tape_cut() == 2);
    CHECK(rt.total_launches == 1);

    rt.launch_kernel(&s0, &kKernelA, 8, 64, 0, { 3 });
    rt.launch_kernel(&s0, &kKernelB, 8, 64, 0, { 4 });
    rt.launch_kernel(&s0, &kKernelC, 8, 64, 0, { 5 });
    eng.tape_pause(1);
    CHECK(rt.total_launches == 2);
    CHECK(eng.tape_mark() == 5);
    rt.launch_kernel(&s0, &kKernelA, 1, 1, 0, { 99 });
    CHECK(rt.live_ops_outside_capture == 1);
    eng.tape_pause(0);

    rt.launch_kernel(&s0, &kKernelB, 2, 32, 0, { 6 });
    rt.launch_kernel(&s0, &kKernelC, 2, 32, 0, { 7 });
    CHECK(eng.tape_cut() == 7);
    CHECK(rt.total_launches == 3);

    RadTape t = eng.tape_end(1);
    CHECK(t != nullptr);
    CHECK(eng.tape_len(t) == 7);
    CHECK(rt.total_launches == 3);

    CHECK(eng.tape_play(t, 0, 2) == RAD_OK);
    CHECK(eng.tape_play(t, 2, 5) == RAD_OK);
    CHECK(eng.tape_play(t, 5, 7) == RAD_OK);
    CHECK(eng.tape_play(t, 2, 7) == RAD_OK);
    CHECK(eng.tape_play(t, 0, 7) == RAD_OK);

    CHECK(eng.tape_play(t, 0, 0) == RAD_OK);
    CHECK(eng.tape_play(t, 2, 2) == RAD_OK);
    CHECK(eng.tape_play(t, 5, 5) == RAD_OK);
    CHECK(eng.tape_play(t, 7, 7) == RAD_OK);

    CHECK(eng.tape_play(t, 1, 2) == RAD_E_INVAL);
    CHECK(eng.tape_play(t, 0, 3) == RAD_E_INVAL);
    CHECK(eng.tape_play(t, 2, 6) == RAD_E_INVAL);
    CHECK(eng.tape_play(t, 1, 6) == RAD_E_INVAL);
    CHECK(eng.tape_play(t, 1, 1) == RAD_E_INVAL);
    CHECK(eng.tape_play(t, -1, 2) == RAD_E_INVAL);
    CHECK(eng.tape_play(t, 5, 2) == RAD_E_INVAL);
    CHECK(eng.tape_play(t, 0, 8) == RAD_E_INVAL);
    CHECK(eng.tape_play(nullptr, 0, 0) == RAD_E_INVAL);

    eng.tape_destroy(t);
    CHECK(rt.live_graphs.empty());
    CHECK(rt.live_execs.empty());
    CHECK(rt.live_events.empty());
}

TEST(second_lane_stays_attached_across_cuts_pauses_and_post_join_reuse) {
    MockRuntime rt;
    Engine eng(MockTapeOps{ &rt });
    MockStream s0{ 0 }, s1{ 1 };
    MockEvent  e0{ 10 }, e1{ 11 };

    eng.set_stream(&s0, &s1);
    CHECK(eng.tape_begin() == RAD_OK);

    /* Stretch 0: lane 0 + lane 1 join + post-join reuse on lane 1 without re-forking! */
    rt.launch_kernel(&s0, &kKernelA, 4, 64, 0, { 1 });
    rt.launch_kernel(&s1, &kKernelB, 4, 64, 0, { 2 });
    CHECK(rt.record_event_internal(&e1, &s1) == RAD_OK);
    eng.note_event_record(&e1, &s1);
    CHECK(rt.wait_event_internal(&s0, &e1) == RAD_OK);
    eng.note_event_wait(&s0, &e1);
    /* Post-join reuse on s1 without another lane_join(0,1): must still auto-join cleanly! */
    rt.launch_kernel(&s1, &kKernelC, 4, 64, 0, { 3 });

    /* Cut stretch (e.g. route_report): s1 MUST re-attach automatically to stretch 1! */
    CHECK(eng.tape_cut() == 3);
    CHECK(rt.live_ops_outside_capture == 0);

    /* Stretch 1: work directly on s1 after cut, followed by cross-stretch join into s0! */
    rt.launch_kernel(&s1, &kKernelB, 2, 64, 0, { 4 });
    CHECK(rt.record_event_internal(&e0, &s1) == RAD_OK);
    eng.note_event_record(&e0, &s1);
    CHECK(rt.wait_event_internal(&s0, &e0) == RAD_OK); /* must NOT fail isolation! */
    eng.note_event_wait(&s0, &e0);
    rt.launch_kernel(&s0, &kKernelA, 2, 64, 0, { 5 });

    /* Pause + resume: s1 MUST re-attach automatically to stretch 2! */
    eng.tape_pause(1);
    eng.tape_pause(0);
    rt.launch_kernel(&s1, &kKernelC, 1, 32, 0, { 6 });

    RadTape t = eng.tape_end(1);
    CHECK(t != nullptr);
    CHECK(rt.live_ops_outside_capture == 0);
    CHECK(eng.tape_len(t) == 6);
    CHECK(rt.total_kernels_executed == 6);

    CHECK(eng.tape_play(t, 0, 6) == RAD_OK);
    CHECK(rt.total_kernels_executed == 12);

    eng.tape_destroy(t);
    CHECK(rt.live_graphs.empty());
    CHECK(rt.live_execs.empty());
    CHECK(rt.live_events.empty());
}

TEST(external_host_touch_event_resignals_on_every_replay) {
    MockRuntime rt;
    Engine eng(MockTapeOps{ &rt });
    MockStream s0{ 0 };
    MockEvent  host_touch_ev{ 99, true, 0 };

    eng.set_stream(&s0);
    CHECK(eng.tape_begin() == RAD_OK);
    rt.launch_kernel(&s0, &kKernelA, 4, 64, 0, { 1 });
    CHECK(rt.record_event_external(&host_touch_ev, &s0) == RAD_OK);
    CHECK(eng.tape_cut() == 2);
    CHECK(host_touch_ev.signal_count == 1); /* launched during recording */

    RadTape t = eng.tape_end(1);
    CHECK(t != nullptr);
    CHECK(eng.tape_play(t, 0, 2) == RAD_OK);
    CHECK(host_touch_ev.signal_count == 2); /* re-signaled on replay #1 */
    CHECK(eng.tape_play(t, 0, 2) == RAD_OK);
    CHECK(host_touch_ev.signal_count == 3); /* re-signaled on replay #2 */

    eng.tape_destroy(t);
}

TEST(mid_stretch_pause_does_not_cause_false_audit_diff) {
    MockRuntime rt;
    Engine eng(MockTapeOps{ &rt });
    MockStream s0{ 0 };
    eng.set_stream(&s0);

    /* Pass 1: one-time mid-stretch tape_pause (e.g. first-generation weight wait) splits [0,3). */
    CHECK(eng.tape_begin() == RAD_OK);
    rt.launch_kernel(&s0, &kKernelA, 4, 64, 0, { 1 });
    eng.tape_pause(1);
    eng.tape_pause(0);
    rt.launch_kernel(&s0, &kKernelB, 4, 64, 0, { 2 });
    rt.launch_kernel(&s0, &kKernelC, 4, 64, 0, { 3 });
    RadTape t1 = eng.tape_end(1);
    CHECK(t1 != nullptr);
    CHECK(eng.tape_len(t1) == 3);

    /* Pass 2 (audit): no pause -> single stretch [0,3) with identical nodes. */
    CHECK(eng.tape_begin() == RAD_OK);
    rt.launch_kernel(&s0, &kKernelA, 4, 64, 0, { 1 });
    rt.launch_kernel(&s0, &kKernelB, 4, 64, 0, { 2 });
    rt.launch_kernel(&s0, &kKernelC, 4, 64, 0, { 3 });
    RadTape t2 = eng.tape_end(1);
    CHECK(t2 != nullptr);
    CHECK(eng.tape_len(t2) == 3);

    char why[256] = {};
    CHECK(eng.tape_diff(t1, t2, why, static_cast<int>(sizeof why)) == -1);

    eng.tape_destroy(t1);
    eng.tape_destroy(t2);
}

TEST(permuted_graph_node_order_canonicalizes_for_tape_diff) {
    MockRuntime rt;
    Engine eng(MockTapeOps{ &rt });
    MockStream s0{ 0 };
    eng.set_stream(&s0);

    rt.permute_get_nodes = false;
    CHECK(eng.tape_begin() == RAD_OK);
    rt.launch_kernel(&s0, &kKernelA, 4, 64, 0, { 1 });
    rt.launch_kernel(&s0, &kKernelB, 4, 64, 0, { 2 });
    rt.launch_kernel(&s0, &kKernelC, 4, 64, 0, { 3 });
    RadTape t1 = eng.tape_end(1);
    CHECK(t1 != nullptr);

    rt.permute_get_nodes = true;
    CHECK(eng.tape_begin() == RAD_OK);
    rt.launch_kernel(&s0, &kKernelA, 4, 64, 0, { 1 });
    rt.launch_kernel(&s0, &kKernelB, 4, 64, 0, { 2 });
    rt.launch_kernel(&s0, &kKernelC, 4, 64, 0, { 3 });
    RadTape t2 = eng.tape_end(1);
    CHECK(t2 != nullptr);

    char why[256] = {};
    CHECK(eng.tape_diff(t1, t2, why, static_cast<int>(sizeof why)) == -1);

    eng.tape_destroy(t1);
    eng.tape_destroy(t2);
}

TEST(uncapturable_op_still_executes_captured_work_before_refusing_tape) {
    MockRuntime rt;
    Engine eng(MockTapeOps{ &rt });
    MockStream s0{ 0 };
    eng.set_stream(&s0);

    CHECK(eng.tape_begin() == RAD_OK);
    rt.launch_kernel(&s0, &kKernelA, 4, 64, 0, { 1 });
    rt.launch_kernel(&s0, &kKernelB, 4, 64, 0, { 2 });
    CHECK(rt.total_kernels_executed == 0);

    /* Uncapturable sync MUST flush & execute the active stretch FIRST so sync_stream(&s0) runs
     * legally outside capture (never hitting cudaErrorStreamCaptureUnsupported)! */
    CHECK(eng.note_uncapturable(&s0, "rad_stream_sync called during CUDA stream capture") == RAD_OK);
    CHECK(rt.total_kernels_executed == 2);
    CHECK(eng.ops().sync_stream(&s0) == RAD_OK);

    /* Subsequent ops after an uncapturable sync run eagerly and still execute! */
    rt.launch_kernel(&s0, &kKernelC, 4, 64, 0, { 3 });
    CHECK(rt.total_kernels_executed == 3);
    CHECK(rt.live_ops_outside_capture == 1);

    /* tape_end(1) refuses to keep the tape cleanly with zero dropped kernels. */
    RadTape t = eng.tape_end(1);
    CHECK(t == nullptr);
    CHECK(rt.total_kernels_executed == 3);
    CHECK(rt.last_error.find("rad_stream_sync") != std::string::npos);

    /* Same if inspect_graph fails: captured kernels still execute, tape is refused. */
    rt.fail_inspect = true;
    CHECK(eng.tape_begin() == RAD_OK);
    rt.launch_kernel(&s0, &kKernelC, 4, 64, 0, { 4 });
    CHECK(eng.tape_end(1) == nullptr);
    CHECK(rt.total_kernels_executed == 4);
    rt.fail_inspect = false;

    eng.tape_reap();
    CHECK(rt.live_graphs.empty());
    CHECK(rt.live_execs.empty());
    CHECK(rt.live_events.empty());
}

TEST(dual_lane_pause_and_play_order_primary_and_secondary) {
    MockRuntime rt;
    Engine eng(MockTapeOps{ &rt });
    MockStream s0{ 0 }, s1{ 1 };
    eng.set_stream(&s0, &s1);

    CHECK(eng.tape_begin() == RAD_OK);
    rt.launch_kernel(&s0, &kKernelA, 4, 64, 0, { 1 });
    rt.launch_kernel(&s1, &kKernelB, 4, 64, 0, { 2 });

    /* Pause closes & launches stretch 0 on s0, MUST order s0 -> s1 before live work on s1! */
    rt.live_stream_syncs.clear();
    eng.tape_pause(1);
    CHECK(!rt.live_stream_syncs.empty());
    CHECK(rt.live_stream_syncs.back().first == &s0 && rt.live_stream_syncs.back().second == &s1);

    /* Live work on s1 during pause (e.g. table_refresh / resolve_weight). */
    rt.launch_kernel(&s1, &kKernelC, 2, 32, 0, { 3 });

    /* Resuming capture MUST order s1 -> s0 before beginning stretch 1! */
    rt.live_stream_syncs.clear();
    eng.tape_pause(0);
    CHECK(!rt.live_stream_syncs.empty());
    CHECK(rt.live_stream_syncs.back().first == &s1 && rt.live_stream_syncs.back().second == &s0);

    rt.launch_kernel(&s0, &kKernelA, 4, 64, 0, { 4 });
    RadTape t = eng.tape_end(1);
    CHECK(t != nullptr);

    /* Replay MUST order s1 -> s0 before launching AND s0 -> s1 after launching! */
    rt.live_stream_syncs.clear();
    CHECK(eng.tape_play(t, 0, eng.tape_len(t)) == RAD_OK);
    CHECK(rt.live_stream_syncs.size() == 2);
    CHECK(rt.live_stream_syncs[0].first == &s1 && rt.live_stream_syncs[0].second == &s0);
    CHECK(rt.live_stream_syncs[1].first == &s0 && rt.live_stream_syncs[1].second == &s1);

    eng.tape_destroy(t);
    CHECK(rt.live_graphs.empty());
    CHECK(rt.live_execs.empty());
    CHECK(rt.live_events.empty());
}

TEST(tape_pause_commit_failure_is_sticky_on_next_cut) {
    MockRuntime rt;
    Engine eng(MockTapeOps{ &rt });
    MockStream s0{ 0 };
    eng.set_stream(&s0);

    CHECK(eng.tape_begin() == RAD_OK);
    rt.launch_kernel(&s0, &kKernelA, 4, 64, 0, { 1 });

    /* Inject launch failure during tape_pause(1): commit error must stick and propagate out of
     * the next tape_cut() and tape_mark() so Ctx aborts the step instead of silently succeeding! */
    rt.fail_launch_after = rt.total_launches;
    eng.tape_pause(1);
    rt.fail_launch_after = -1;
    eng.tape_pause(0);

    CHECK(eng.tape_mark() < 0);
    CHECK(eng.tape_cut() < 0);
    CHECK(eng.tape_end(1) == nullptr);

    eng.tape_reap();
    CHECK(rt.live_graphs.empty());
    CHECK(rt.live_execs.empty());
    CHECK(rt.live_events.empty());
}

TEST(dual_lane_mid_stretch_pause_does_not_cause_false_audit_diff) {
    MockRuntime rt;
    Engine eng(MockTapeOps{ &rt });
    MockStream s0{ 0 }, s1{ 1 };
    eng.set_stream(&s0, &s1);

    /* Pass 1: P1 (kKernelC) on s0, L1 (kKernelB) on s1, mid-stretch pause, P2 (kKernelA) on s0.
     * Note kKernelA < kKernelB < kKernelC in pointer/desc order so a global sort of Pass 2 puts
     * P2 ahead of L1 while Pass 1 split them across a pause boundary! */
    CHECK(eng.tape_begin() == RAD_OK);
    rt.launch_kernel(&s0, &kKernelC, 4, 64, 0, { 1 });
    rt.launch_kernel(&s1, &kKernelB, 4, 64, 0, { 2 });
    eng.tape_pause(1);
    eng.tape_pause(0);
    rt.launch_kernel(&s0, &kKernelA, 4, 64, 0, { 3 });
    RadTape t1 = eng.tape_end(1);
    CHECK(t1 != nullptr);

    /* Pass 2: identical ops with NO mid-stretch pause. */
    CHECK(eng.tape_begin() == RAD_OK);
    rt.launch_kernel(&s0, &kKernelC, 4, 64, 0, { 1 });
    rt.launch_kernel(&s1, &kKernelB, 4, 64, 0, { 2 });
    rt.launch_kernel(&s0, &kKernelA, 4, 64, 0, { 3 });
    RadTape t2 = eng.tape_end(1);
    CHECK(t2 != nullptr);

    char why[256] = {};
    CHECK(eng.tape_diff(t1, t2, why, static_cast<int>(sizeof why)) == -1);

    /* Verify a real mismatch across different stretch counts is STILL detected! */
    CHECK(eng.tape_begin() == RAD_OK);
    rt.launch_kernel(&s0, &kKernelC, 4, 64, 0, { 1 });
    rt.launch_kernel(&s1, &kKernelB, 4, 64, 0, { 2 });
    rt.launch_kernel(&s0, &kKernelA, 4, 64, 0, { 99 }); /* arg differs */
    RadTape t3 = eng.tape_end(1);
    CHECK(t3 != nullptr);
    CHECK(eng.tape_diff(t1, t3, why, static_cast<int>(sizeof why)) >= 0);

    eng.tape_destroy(t1);
    eng.tape_destroy(t2);
    eng.tape_destroy(t3);
}

TEST(identical_parallel_nodes_with_distinct_children_canonicalize_invariantly) {
    MockRuntime rt;
    Engine eng(MockTapeOps{ &rt });
    MockStream s0{ 0 }, s1{ 1 };
    eng.set_stream(&s0, &s1);

    /* Two parallel Empty nodes (identical NodeDesc!) feeding distinct children (kKernelA on s0,
     * kKernelC on s1). Reverse cudaGraphGetNodes enumeration on Pass 2 must STILL produce the
     * exact same canonical node indices and edges! */
    rt.permute_get_nodes = false;
    CHECK(eng.tape_begin() == RAD_OK);
    rt.launch_empty(&s0);
    rt.launch_kernel(&s0, &kKernelA, 4, 64, 0, { 1 });
    rt.launch_empty(&s1);
    rt.launch_kernel(&s1, &kKernelC, 4, 64, 0, { 2 });
    RadTape t1 = eng.tape_end(1);
    CHECK(t1 != nullptr);

    rt.permute_get_nodes = true;
    CHECK(eng.tape_begin() == RAD_OK);
    rt.launch_empty(&s0);
    rt.launch_kernel(&s0, &kKernelA, 4, 64, 0, { 1 });
    rt.launch_empty(&s1);
    rt.launch_kernel(&s1, &kKernelC, 4, 64, 0, { 2 });
    RadTape t2 = eng.tape_end(1);
    CHECK(t2 != nullptr);

    char why[256] = {};
    CHECK(eng.tape_diff(t1, t2, why, static_cast<int>(sizeof why)) == -1);

    eng.tape_destroy(t1);
    eng.tape_destroy(t2);
}

TEST(opaque_other_node_refuses_tape_at_end_without_dropping_work) {
    MockRuntime rt;
    Engine eng(MockTapeOps{ &rt });
    MockStream s0{ 0 };
    eng.set_stream(&s0);

    CHECK(eng.tape_begin() == RAD_OK);
    rt.launch_kernel(&s0, &kKernelA, 4, 64, 0, { 1 });
    rt.launch_other(&s0, 42);
    RadTape t = eng.tape_end(1);
    CHECK(t == nullptr);
    CHECK(rt.total_kernels_executed == 1);
    CHECK(rt.last_error.find("opaque") != std::string::npos);

    eng.tape_reap();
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

    std::memset(buf, 0x00, sizeof buf);
    CHECK(eng.tape_play(t1, 0, 1) == RAD_OK);
    CHECK(buf[0] == 0x5A && buf[15] == 0x5A);

    RadTape t2 = record_one(0x5A);
    CHECK(t2 != nullptr);
    char why[256] = {};
    CHECK(eng.tape_diff(t1, t2, why, static_cast<int>(sizeof why)) == -1);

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
    CHECK(rt.record_event_external(&e0, &s0) == RAD_OK);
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
    CHECK(eng.tape_set_overlap(t, 1, 1) == RAD_E_INVAL);
    CHECK(eng.tape_set_overlap(t, 2, 1) == RAD_OK);
    CHECK(eng.tape_set_overlap(t, -1, 1) == RAD_E_INVAL);

    eng.tape_destroy(t);
}

TEST(deferred_destroy_and_partial_play_failure_safety) {
    MockRuntime rt;
    rt.events_complete_immediately = false;
    Engine eng(MockTapeOps{ &rt });
    MockStream s0{ 0 };
    eng.set_stream(&s0);

    CHECK(eng.tape_begin() == RAD_OK);
    rt.launch_kernel(&s0, &kKernelA, 4, 64, 0, { 1 });
    CHECK(eng.tape_cut() == 1);
    rt.launch_kernel(&s0, &kKernelB, 4, 64, 0, { 2 });
    RadTape t = eng.tape_end(1);
    CHECK(t != nullptr);

    /* Complete capture-time launches first, then inject failure on stretch 1 during replay. */
    for (MockEvent* ev : rt.live_events) ev->ready = true;
    rt.fail_launch_after = rt.total_launches + 1; /* stretch 0 launches, stretch 1 fails */
    CHECK(eng.tape_play(t, 0, 2) == RAD_E_DEVICE);
    rt.fail_launch_after = -1;

    /* Destroy must STILL keep `t` retired because stretch 0 launched and its event is pending! */
    eng.tape_destroy(t);
    CHECK(eng.retired_count() == 1);
    CHECK(rt.live_execs.size() == 2);

    /* Also test keep=0 after stretch 0 already launched: stretch 1 is discarded unlaunched. */
    CHECK(eng.tape_begin() == RAD_OK);
    rt.launch_kernel(&s0, &kKernelA, 2, 32, 0, { 2 });
    CHECK(eng.tape_cut() == 1);
    rt.launch_kernel(&s0, &kKernelB, 2, 32, 0, { 3 });
    CHECK(eng.tape_end(0) == nullptr);
    CHECK(eng.retired_count() == 2);
    CHECK(rt.live_execs.size() == 3);

    for (MockEvent* ev : rt.live_events) ev->ready = true;
    eng.tape_reap();
    CHECK(eng.retired_count() == 0);
    CHECK(rt.live_graphs.empty());
    CHECK(rt.live_execs.empty());
    CHECK(rt.live_events.empty());
}

TEST(radiance_cuda_kernel_name_classification_and_arg_policy) {
    using rad::cuda_tape::is_radiance_cuda_kernel_name;
    using rad::cuda_tape::should_compare_cuda_kernel_args;

    /* Radiance-owned kernels: unmangled, Itanium ABI (Linux + Windows nvcc PTX/cubin), MSVC ABI. */
    CHECK(is_radiance_cuda_kernel_name("bw_embed_lookup_kernel"));
    CHECK(is_radiance_cuda_kernel_name("rad_step_advance_cuda"));
    CHECK(is_radiance_cuda_kernel_name("_Z21rad_step_advance_cudaN3rad11AdvanceArgsE"));
    CHECK(is_radiance_cuda_kernel_name("_Z19rad_wtab_patch_cudaN3rad9WtabPatchE"));
    CHECK(is_radiance_cuda_kernel_name("_Z20bw_fill_vec16_kernelP5uint4xS_"));
    CHECK(is_radiance_cuda_kernel_name("_ZL17bw_rmsnorm_kernelILi256EEEvPKv"));
    CHECK(is_radiance_cuda_kernel_name(
        "_ZN12_GLOBAL__N_122bw_embed_lookup_kernelEPKvN2bw10TensorViewES1_S3_PvS3_xxxxf"));
    CHECK(is_radiance_cuda_kernel_name(
        "_ZN32_INTERNAL_10_bw_norm_cu_1a2b3c4d17bw_rmsnorm_kernelILi256EEEvPKvN2bw10TensorViewE"));
    CHECK(is_radiance_cuda_kernel_name(
        "_ZNL12_GLOBAL__N_117bw_rmsnorm_kernelILi256EEEvPKv"));
    CHECK(is_radiance_cuda_kernel_name("_ZN3fooB5cxx1110bw_my_kernEv"));
    CHECK(is_radiance_cuda_kernel_name(
        "?bw_embed_lookup_kernel@?A0x1234abcd@@YAXPEBXUTensorView@bw@@@Z"));
    CHECK(is_radiance_cuda_kernel_name(
        "??$bw_rmsnorm_kernel@$0BAA@@?A0x1234abcd@@YAXPEBXUTensorView@bw@@@Z"));
    CHECK(is_radiance_cuda_kernel_name("?rad_step_advance_cuda@@YAXUAdvanceArgs@rad@@@Z"));

    /* External NVIDIA cuBLASLt / CUTLASS / nvjet kernels must NOT be classified as Radiance-owned. */
    CHECK(!is_radiance_cuda_kernel_name("nvjet_tst_128x64_64x4_2x1_v_bz_TNT"));
    CHECK(!is_radiance_cuda_kernel_name(
        "cutlass_80_tensorop_bf16_s16816gemm_bf16_128x128_32x4_tn_align8"));
    CHECK(!is_radiance_cuda_kernel_name(
        "ampere_bf16_s16816gemm_bf16_128x128_ldg8_stages_64x3_tn"));
    CHECK(!is_radiance_cuda_kernel_name(
        "sm80_xmma_gemm_bf16bf16_bf16f32_f32_tn_n_tilesize64x64x32_stage5_kernel"));
    CHECK(!is_radiance_cuda_kernel_name("sm120_xmma_gemm_bf16_tn_kernel"));
    CHECK(!is_radiance_cuda_kernel_name("_ZN7cutlass6KernelINS_4gemm6kernel4GemmEEE"));
    CHECK(!is_radiance_cuda_kernel_name("_ZN6cublas14splitKreduce_kEv"));
    /* Enclosing namespace, ABI tag, template scope, or param type must not spoof kernel ident. */
    CHECK(!is_radiance_cuda_kernel_name("_ZN7cutlass10nvjet_kernEPN2bw10TensorViewE"));
    CHECK(!is_radiance_cuda_kernel_name("_ZN32_INTERNAL_10_bw_norm_cu_1a2b3c4d11helper_kernEv"));
    CHECK(!is_radiance_cuda_kernel_name("_ZN13bw_state_editB2v111helper_kernEv"));
    CHECK(!is_radiance_cuda_kernel_name("_ZN6bw_ext3FooIiE11vendor_kernEv"));
    CHECK(!is_radiance_cuda_kernel_name("_ZN6bw_bad!"));
    CHECK(!is_radiance_cuda_kernel_name("?bw_missing_at_delimiter"));
    /* Malformed / adversarial / empty inputs must never crash or misclassify. */
    CHECK(!is_radiance_cuda_kernel_name(nullptr));
    CHECK(!is_radiance_cuda_kernel_name(""));
    CHECK(!is_radiance_cuda_kernel_name("_Z999999999999999999999bw_overflow"));
    CHECK(!is_radiance_cuda_kernel_name("_Z0bw_zero"));
    CHECK(!is_radiance_cuda_kernel_name("_Z99bw_short"));
    CHECK(!is_radiance_cuda_kernel_name("?"));
    CHECK(!is_radiance_cuda_kernel_name("??$"));

    /* Policy gating: named Radiance -> compare; named external -> skip; unnamed -> Runtime only. */
    CHECK(should_compare_cuda_kernel_args("_ZN12_GLOBAL__N_117bw_rmsnorm_kernelILi256EEEv", false));
    CHECK(should_compare_cuda_kernel_args("bw_embed_lookup_kernel", true));
    CHECK(!should_compare_cuda_kernel_args("nvjet_tst_128x64_64x4_2x1_v_bz_TNT", false));
    CHECK(!should_compare_cuda_kernel_args("nvjet_tst_128x64_64x4_2x1_v_bz_TNT", true));
    CHECK(should_compare_cuda_kernel_args(nullptr, false));
    CHECK(!should_compare_cuda_kernel_args(nullptr, true));
}

TEST(cublaslt_opaque_padding_drift_does_not_fail_dflash2_audit) {
    /* Reproduces the live RTX 5080 (sm_120) DFlash2 draft_pass=1 record-2 audit mismatch:
     *   record 0: bw_embed_lookup_kernel (372 B, Radiance-owned)
     *   record 1: bw_rmsnorm_kernel<256> (364 B, Radiance-owned)
     *   record 2: cuBLASLt nvjet_* BF16 gemm_nt (360 B, byte 260 differs across cold/warm calls) */
    MockRuntime rt;
    Engine eng(MockTapeOps{ &rt });
    MockStream s0{ 0 };

    const char* kEmbedName = "_ZN12_GLOBAL__N_122bw_embed_lookup_kernelEPKv";
    const char* kNormName  = "_ZN12_GLOBAL__N_117bw_rmsnorm_kernelILi256EEEvPKv";
    const char* kLtName    = "nvjet_tst_128x64_64x4_2x1_v_bz_TNT";

    std::vector<uint8_t> embed_args(372, 0x11);
    std::vector<uint8_t> norm_args(364, 0x22);
    std::vector<uint8_t> lt_args_rec(360, 0x33);
    std::vector<uint8_t> lt_args_aud = lt_args_rec;
    lt_args_aud[260] = 0x99; /* uninitialized struct padding / unused epilogue residue */

    auto record_dflash2 = [&](const std::vector<uint8_t>& e_args,
                              const std::vector<uint8_t>& lt_args,
                              const void* lt_fn, uint32_t lt_grid) -> RadTape {
        eng.set_stream(&s0);
        CHECK(eng.tape_begin() == RAD_OK);
        rt.launch_kernel(&s0, &kKernelA, 416, 256, 0, e_args, kEmbedName, false);
        rt.launch_kernel(&s0, &kKernelB,  16, 256, 0, norm_args, kNormName, false);
        rt.launch_kernel(&s0, lt_fn, lt_grid, 128, 16384, lt_args, kLtName, true);
        return eng.tape_end(1);
    };

    RadTape t_rec       = record_dflash2(embed_args, lt_args_rec, &kKernelC, 26);
    RadTape t_aud       = record_dflash2(embed_args, lt_args_aud, &kKernelC, 26);
    RadTape t_diff_grid = record_dflash2(embed_args, lt_args_aud, &kKernelC, 52);
    RadTape t_diff_fn   = record_dflash2(embed_args, lt_args_aud, &kKernelA, 26);
    std::vector<uint8_t> embed_args_bad = embed_args;
    embed_args_bad[8] ^= 0xFF;
    RadTape t_diff_bw   = record_dflash2(embed_args_bad, lt_args_aud, &kKernelC, 26);

    char why[384] = {};
    /* Identical cuBLASLt kernel with differing byte-260 padding passes audit cleanly. */
    CHECK(eng.tape_diff(t_rec, t_aud, why, static_cast<int>(sizeof why)) == -1);
    /* Real launch-config or algorithm changes on the cuBLASLt node are STILL caught at record 2! */
    CHECK(eng.tape_diff(t_rec, t_diff_grid, why, static_cast<int>(sizeof why)) == 2);
    CHECK(std::strstr(why, kLtName) != nullptr);
    CHECK(eng.tape_diff(t_rec, t_diff_fn, why, static_cast<int>(sizeof why)) == 2);
    /* Real argument drift on any Radiance bw_* kernel is STILL caught with the kernel name! */
    CHECK(eng.tape_diff(t_rec, t_diff_bw, why, static_cast<int>(sizeof why)) == 0);
    CHECK(std::strstr(why, kEmbedName) != nullptr);
    CHECK(std::strstr(why, "byte 8") != nullptr);

    /* Very long mangled kernel names (400+ chars) must NOT truncate the diagnostic byte offset. */
    const std::string long_bw_name = "bw_long_" + std::string(400, 'x');
    eng.set_stream(&s0);
    CHECK(eng.tape_begin() == RAD_OK);
    rt.launch_kernel(&s0, &kKernelA, 16, 128, 0, embed_args, long_bw_name.c_str(), false);
    RadTape t_long_a = eng.tape_end(1);
    eng.set_stream(&s0);
    CHECK(eng.tape_begin() == RAD_OK);
    rt.launch_kernel(&s0, &kKernelA, 16, 128, 0, embed_args_bad, long_bw_name.c_str(), false);
    RadTape t_long_b = eng.tape_end(1);
    CHECK(eng.tape_diff(t_long_a, t_long_b, why, static_cast<int>(sizeof why)) == 0);
    CHECK(std::strstr(why, "byte 8") != nullptr);

    eng.tape_destroy(t_long_a);
    eng.tape_destroy(t_long_b);
    eng.tape_destroy(t_rec);
    eng.tape_destroy(t_aud);
    eng.tape_destroy(t_diff_grid);
    eng.tape_destroy(t_diff_fn);
    eng.tape_destroy(t_diff_bw);
}

RAD_TEST_MAIN()
