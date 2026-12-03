/* cuda_tape.h -- per-stretch CUDA Graph recording, replay, and audit engine.
 *
 * Pure C++ state machine parameterized on `Ops` so the exact same implementation drives
 * `core/device/cuda_device.cpp` (over CUDA Runtime/Driver Graph APIs) AND host-only unit tests
 * (`tests/cuda_tape_test.cpp` over a faithful mock CUDA Graph driver).
 *
 * Design invariants:
 *   1. Per-stretch capture: `tape_begin()` starts stream capture on the primary stream bound by
 *      `tape_set_stream(primary, secondary)` and immediately forks `secondary` (lane 1, if live)
 *      into the same capture graph so both lanes remain attached across every cut and pause.
 *      `tape_mark()` queries live node count without interrupting capture.
 *      `tape_cut()` (at host-work seams) and `tape_pause(true)` (nesting 0 -> 1) close the
 *      current capture into a `cudaGraph_t`, instantiate a `cudaGraphExec_t`, and IMMEDIATELY
 *      launch it on the primary stream so recording executes the pass for real.
 *   2. Zero silent dropped work: whenever `launch_now` is true (i.e. step has not aborted), any
 *      non-empty captured graph is ALWAYS instantiated and launched even if `tape->bad` was set
 *      or graph inspection failed. If `end_capture`, `instantiate`, or `launch` itself fails,
 *      `tape_cut()` returns a negative error code so `Ctx` aborts the step cleanly.
 *   3. Stretch alignment: `tape_play(t, from, to)` validates that `[from, to)` aligns exactly to
 *      whole captured stretches `[s_first..s_last]` and refuses misaligned sub-ranges with
 *      `RAD_E_INVAL`.
 *   4. Second-lane fork/join: every forked side stream (including `secondary`) is unconditionally
 *      joined back into `primary` via an internal capture event before `end_capture`, preventing
 *      `cudaErrorStreamCaptureUnjoined` on post-join reuse and `cudaErrorStreamCaptureIsolation`
 *      across stretch boundaries.
 *   5. Audit stability: graph nodes and edges are canonicalized via Kahn's topological sort so
 *      `tape_diff` is invariant to arbitrary `cudaGraphGetNodes` enumeration order, and flattened
 *      record comparison prevents false mismatches when a one-time `tape_pause` splits a stretch
 *      on pass #1 but not on pass #2.
 *   6. Host-pinned memset callbacks & deferred reclamation: `HostMemsetPayload` lives inside the
 *      `Tape`, and `tape_destroy()` / `tape_end(0)` retire launched tapes behind a completion
 *      event on the primary stream (falling back to stream sync if event recording fails).
 */
#ifndef RAD_CORE_DEVICE_CUDA_TAPE_H
#define RAD_CORE_DEVICE_CUDA_TAPE_H

#include "device.h"
#include "rad_abi.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <new>
#include <queue>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace rad {
namespace cuda_tape {

constexpr uint64_t kCudaTapeMagic = 0x5241444355545031ULL; /* "RADCUTP1" */

/* Host-pinned memset payload owned by a CudaTape across repeated graph launches. */
struct HostMemsetPayload {
    void*  dst   = nullptr;
    int    value = 0;
    size_t bytes = 0;
};

/* Normalized per-node description extracted from a captured graph for `tape_record` and `tape_diff`. */
enum class NodeKind : uint8_t {
    Kernel      = 0,
    Memcpy      = 1,
    Memset      = 2,
    Host        = 3,
    EventRecord = 4,
    EventWait   = 5,
    Empty       = 6,
    Other       = 7,
};

struct NodeDesc {
    NodeKind             kind          = NodeKind::Other;
    /* Record kind exposed by DeviceBackend::tape_record: 0 = dispatch/work, 1 = event/sync. */
    int                  rec_kind      = 0;
    /* Kernel fields */
    const void*          func          = nullptr;
    uint32_t             grid[3]       = { 0, 0, 0 };
    uint32_t             block[3]      = { 0, 0, 0 };
    uint32_t             smem_bytes    = 0;
    bool                 has_arg_bytes = false;
    std::vector<uint8_t> arg_bytes;
    /* Memcpy fields */
    const void*          src_ptr       = nullptr;
    void*                dst_ptr       = nullptr;
    const void*          src_array     = nullptr;
    void*                dst_array     = nullptr;
    size_t               src_pos[3]    = { 0, 0, 0 };
    size_t               dst_pos[3]    = { 0, 0, 0 };
    size_t               src_pitch     = 0;
    size_t               dst_pitch     = 0;
    size_t               width         = 0;
    size_t               height        = 0;
    size_t               depth         = 0;
    int                  copy_kind     = 0;
    /* Memset / Host-memset fields */
    int                  fill_val      = 0;
    size_t               elem_size     = 0;
    /* Host callback fields */
    const void*          host_fn       = nullptr;
    const void*          host_data     = nullptr;
    bool                 is_host_memset = false;
    HostMemsetPayload    host_memset{};
    /* Event fields */
    const void*          event_ptr     = nullptr;
    /* Unrecognized/opaque node type (e.g. child graph or conditional node). */
    int                  other_type    = -1;
};

struct GraphSnapshot {
    std::vector<NodeDesc>            nodes;
    std::vector<std::pair<int, int>> edges;
};

/* Deterministic strict-weak ordering on NodeDesc used to break ties during topological
 * canonicalization of captured DAGs. */
inline bool node_desc_less(const NodeDesc& a, const NodeDesc& b) {
    if (a.kind != b.kind) return a.kind < b.kind;
    if (a.func != b.func) return a.func < b.func;
    for (int i = 0; i < 3; ++i) if (a.grid[i] != b.grid[i]) return a.grid[i] < b.grid[i];
    for (int i = 0; i < 3; ++i) if (a.block[i] != b.block[i]) return a.block[i] < b.block[i];
    if (a.smem_bytes != b.smem_bytes) return a.smem_bytes < b.smem_bytes;
    if (a.has_arg_bytes != b.has_arg_bytes) return a.has_arg_bytes < b.has_arg_bytes;
    if (a.arg_bytes != b.arg_bytes) return a.arg_bytes < b.arg_bytes;
    if (a.dst_ptr != b.dst_ptr) return a.dst_ptr < b.dst_ptr;
    if (a.src_ptr != b.src_ptr) return a.src_ptr < b.src_ptr;
    if (a.dst_array != b.dst_array) return a.dst_array < b.dst_array;
    if (a.src_array != b.src_array) return a.src_array < b.src_array;
    for (int i = 0; i < 3; ++i) if (a.src_pos[i] != b.src_pos[i]) return a.src_pos[i] < b.src_pos[i];
    for (int i = 0; i < 3; ++i) if (a.dst_pos[i] != b.dst_pos[i]) return a.dst_pos[i] < b.dst_pos[i];
    if (a.src_pitch != b.src_pitch) return a.src_pitch < b.src_pitch;
    if (a.dst_pitch != b.dst_pitch) return a.dst_pitch < b.dst_pitch;
    if (a.width != b.width) return a.width < b.width;
    if (a.height != b.height) return a.height < b.height;
    if (a.depth != b.depth) return a.depth < b.depth;
    if (a.copy_kind != b.copy_kind) return a.copy_kind < b.copy_kind;
    if (a.fill_val != b.fill_val) return a.fill_val < b.fill_val;
    if (a.elem_size != b.elem_size) return a.elem_size < b.elem_size;
    if (a.host_fn != b.host_fn) return a.host_fn < b.host_fn;
    if (a.is_host_memset != b.is_host_memset) return a.is_host_memset < b.is_host_memset;
    if (a.is_host_memset) {
        if (a.host_memset.dst != b.host_memset.dst) return a.host_memset.dst < b.host_memset.dst;
        if (a.host_memset.value != b.host_memset.value) return a.host_memset.value < b.host_memset.value;
        if (a.host_memset.bytes != b.host_memset.bytes) return a.host_memset.bytes < b.host_memset.bytes;
    } else if (a.host_data != b.host_data) {
        return a.host_data < b.host_data;
    }
    if (a.event_ptr != b.event_ptr) return a.event_ptr < b.event_ptr;
    return a.other_type < b.other_type;
}

/* Reorder `snap.nodes` and remap `snap.edges` into a deterministic topological order so
 * `tape_diff` is independent of arbitrary `cudaGraphGetNodes` enumeration order. */
inline void canonicalize_snapshot(GraphSnapshot* snap) {
    if (!snap || snap->nodes.size() <= 1) {
        if (snap) std::sort(snap->edges.begin(), snap->edges.end());
        return;
    }
    const size_t n = snap->nodes.size();
    std::vector<std::vector<int>> adj(n);
    std::vector<int> indeg(n, 0);
    std::sort(snap->edges.begin(), snap->edges.end());
    snap->edges.erase(std::unique(snap->edges.begin(), snap->edges.end()), snap->edges.end());
    for (const auto& e : snap->edges) {
        if (e.first >= 0 && e.second >= 0 &&
            static_cast<size_t>(e.first) < n && static_cast<size_t>(e.second) < n &&
            e.first != e.second) {
            adj[static_cast<size_t>(e.first)].push_back(e.second);
            ++indeg[static_cast<size_t>(e.second)];
        }
    }

    auto cmp = [&](int lhs, int rhs) {
        /* priority_queue pops the largest element, so invert `node_desc_less` for min-heap. */
        if (node_desc_less(snap->nodes[static_cast<size_t>(lhs)],
                           snap->nodes[static_cast<size_t>(rhs)])) {
            return false;
        }
        if (node_desc_less(snap->nodes[static_cast<size_t>(rhs)],
                           snap->nodes[static_cast<size_t>(lhs)])) {
            return true;
        }
        return lhs > rhs;
    };
    std::priority_queue<int, std::vector<int>, decltype(cmp)> pq(cmp);
    for (size_t i = 0; i < n; ++i) {
        if (indeg[i] == 0) pq.push(static_cast<int>(i));
    }

    std::vector<int> order;
    order.reserve(n);
    while (!pq.empty()) {
        const int u = pq.top();
        pq.pop();
        order.push_back(u);
        for (int v : adj[static_cast<size_t>(u)]) {
            if (--indeg[static_cast<size_t>(v)] == 0) pq.push(v);
        }
    }
    if (order.size() != n) {
        /* Defensive fallback (CUDA graphs are always acyclic). */
        std::sort(snap->edges.begin(), snap->edges.end());
        return;
    }

    std::vector<int> old_to_new(n, 0);
    std::vector<NodeDesc> new_nodes;
    new_nodes.reserve(n);
    for (size_t new_idx = 0; new_idx < n; ++new_idx) {
        const int old_idx = order[new_idx];
        old_to_new[static_cast<size_t>(old_idx)] = static_cast<int>(new_idx);
        new_nodes.push_back(std::move(snap->nodes[static_cast<size_t>(old_idx)]));
    }
    for (auto& e : snap->edges) {
        e.first  = old_to_new[static_cast<size_t>(e.first)];
        e.second = old_to_new[static_cast<size_t>(e.second)];
    }
    std::sort(snap->edges.begin(), snap->edges.end());
    snap->nodes = std::move(new_nodes);
}

/* Compare two normalized NodeDesc entries. Returns true if equal; otherwise writes a human-readable
 * difference into `why` and returns false. */
inline bool node_desc_equal(const NodeDesc& a, const NodeDesc& b, char* why, int cap) {
    auto fail = [&](const char* msg) {
        if (why && cap > 0) std::snprintf(why, static_cast<size_t>(cap), "%s", msg);
        return false;
    };
    if (a.kind != b.kind) {
        if (why && cap > 0) {
            std::snprintf(why, static_cast<size_t>(cap), "node kind %u against %u",
                          static_cast<unsigned>(a.kind), static_cast<unsigned>(b.kind));
        }
        return false;
    }
    switch (a.kind) {
        case NodeKind::Kernel:
            if (a.func != b.func) {
                if (why && cap > 0) {
                    std::snprintf(why, static_cast<size_t>(cap), "kernel func %p against %p",
                                  a.func, b.func);
                }
                return false;
            }
            if (std::memcmp(a.grid, b.grid, sizeof a.grid) != 0 ||
                std::memcmp(a.block, b.block, sizeof a.block) != 0 ||
                a.smem_bytes != b.smem_bytes) {
                if (why && cap > 0) {
                    std::snprintf(why, static_cast<size_t>(cap),
                                  "kernel launch config grid %ux%ux%u block %ux%ux%u smem %u "
                                  "against grid %ux%ux%u block %ux%ux%u smem %u",
                                  a.grid[0], a.grid[1], a.grid[2],
                                  a.block[0], a.block[1], a.block[2], a.smem_bytes,
                                  b.grid[0], b.grid[1], b.grid[2],
                                  b.block[0], b.block[1], b.block[2], b.smem_bytes);
                }
                return false;
            }
            if (a.has_arg_bytes != b.has_arg_bytes) {
                return fail("kernel argument metadata availability differs");
            }
            if (a.has_arg_bytes) {
                if (a.arg_bytes.size() != b.arg_bytes.size() ||
                    (!a.arg_bytes.empty() &&
                     std::memcmp(a.arg_bytes.data(), b.arg_bytes.data(), a.arg_bytes.size()) != 0)) {
                    size_t k = 0;
                    const size_t lim = std::min(a.arg_bytes.size(), b.arg_bytes.size());
                    while (k < lim && a.arg_bytes[k] == b.arg_bytes[k]) ++k;
                    if (why && cap > 0) {
                        std::snprintf(why, static_cast<size_t>(cap),
                                      "kernel arguments differ at byte %zu (%zu vs %zu bytes)",
                                      k, a.arg_bytes.size(), b.arg_bytes.size());
                    }
                    return false;
                }
            }
            return true;

        case NodeKind::Memcpy:
            if (a.src_ptr != b.src_ptr || a.dst_ptr != b.dst_ptr ||
                a.src_array != b.src_array || a.dst_array != b.dst_array ||
                std::memcmp(a.src_pos, b.src_pos, sizeof a.src_pos) != 0 ||
                std::memcmp(a.dst_pos, b.dst_pos, sizeof a.dst_pos) != 0 ||
                a.src_pitch != b.src_pitch || a.dst_pitch != b.dst_pitch ||
                a.width != b.width || a.height != b.height || a.depth != b.depth ||
                a.copy_kind != b.copy_kind) {
                if (why && cap > 0) {
                    std::snprintf(why, static_cast<size_t>(cap),
                                  "memcpy dst=%p src=%p %zux%zux%zu kind=%d against "
                                  "dst=%p src=%p %zux%zux%zu kind=%d",
                                  a.dst_ptr, a.src_ptr, a.width, a.height, a.depth, a.copy_kind,
                                  b.dst_ptr, b.src_ptr, b.width, b.height, b.depth, b.copy_kind);
                }
                return false;
            }
            return true;

        case NodeKind::Memset:
            if (a.dst_ptr != b.dst_ptr || a.dst_pitch != b.dst_pitch ||
                a.fill_val != b.fill_val || a.elem_size != b.elem_size ||
                a.width != b.width || a.height != b.height) {
                if (why && cap > 0) {
                    std::snprintf(why, static_cast<size_t>(cap),
                                  "memset dst=%p val=%d %zux%zu against dst=%p val=%d %zux%zu",
                                  a.dst_ptr, a.fill_val, a.width, a.height,
                                  b.dst_ptr, b.fill_val, b.width, b.height);
                }
                return false;
            }
            return true;

        case NodeKind::Host:
            if (a.host_fn != b.host_fn) {
                if (why && cap > 0) {
                    std::snprintf(why, static_cast<size_t>(cap), "host callback %p against %p",
                                  a.host_fn, b.host_fn);
                }
                return false;
            }
            if (a.is_host_memset || b.is_host_memset) {
                if (a.is_host_memset != b.is_host_memset ||
                    a.host_memset.dst != b.host_memset.dst ||
                    a.host_memset.value != b.host_memset.value ||
                    a.host_memset.bytes != b.host_memset.bytes) {
                    if (why && cap > 0) {
                        std::snprintf(why, static_cast<size_t>(cap),
                                      "host memset dst=%p val=%d bytes=%zu against "
                                      "dst=%p val=%d bytes=%zu",
                                      a.host_memset.dst, a.host_memset.value, a.host_memset.bytes,
                                      b.host_memset.dst, b.host_memset.value, b.host_memset.bytes);
                    }
                    return false;
                }
                return true;
            }
            if (a.host_data != b.host_data) {
                if (why && cap > 0) {
                    std::snprintf(why, static_cast<size_t>(cap), "host callback data %p against %p",
                                  a.host_data, b.host_data);
                }
                return false;
            }
            return true;

        case NodeKind::EventRecord:
        case NodeKind::EventWait:
            if (a.event_ptr != b.event_ptr) {
                if (why && cap > 0) {
                    std::snprintf(why, static_cast<size_t>(cap), "event %p against %p",
                                  a.event_ptr, b.event_ptr);
                }
                return false;
            }
            return true;

        case NodeKind::Empty:
            return true;

        case NodeKind::Other:
            /* Fail closed on opaque/uninspectable node types (e.g. child graphs) so tape_diff
             * never silently approves differing nested graphs. */
            if (why && cap > 0) {
                std::snprintf(why, static_cast<size_t>(cap),
                              "opaque graph node type %d against %d cannot be verified equal",
                              a.other_type, b.other_type);
            }
            return false;
    }
    return true;
}

template <class Ops>
class TapeEngine {
public:
    using StreamT = typename Ops::StreamT;
    using EventT  = typename Ops::EventT;
    using GraphT  = typename Ops::GraphT;
    using ExecT   = typename Ops::ExecT;

    struct Stretch {
        StreamT       stream    = nullptr;
        uint32_t      queue_id  = 0;
        GraphT        graph     = nullptr;
        ExecT         exec      = nullptr;
        int           rec_begin = 0;
        int           rec_end   = 0;
        GraphSnapshot snap;
    };

    struct Tape {
        uint64_t                                        magic           = kCudaTapeMagic;
        StreamT                                         primary         = nullptr;
        uint32_t                                        primary_qid     = 0;
        std::vector<Stretch>                            stretches;
        int                                             total_records   = 0;
        std::vector<uint8_t>                            rec_overlap;
        std::vector<std::unique_ptr<HostMemsetPayload>> host_memsets;
        EventT                                          last_play_ev    = nullptr;
        EventT                                          fork_ev         = nullptr;
        EventT                                          join_ev         = nullptr;
        bool                                            launched        = false;
        bool                                            play_ev_pending = false;
        std::string                                     bad;
    };

    struct ActiveCapture {
        Tape*                               tape        = nullptr;
        StreamT                             primary     = nullptr;
        StreamT                             secondary   = nullptr;
        int                                 pause_depth = 0;
        bool                                capturing   = false;
        std::unordered_map<EventT, StreamT> ev_stream;
        std::vector<StreamT>                all_forked;
    };

    explicit TapeEngine(Ops ops = Ops{}) : ops_(std::move(ops)) {}

    ~TapeEngine() {
        tls_map().erase(this);
        std::vector<Tape*> leftover;
        {
            std::lock_guard<std::mutex> lk(mu_);
            leftover.swap(retired_);
        }
        for (Tape* t : leftover) free_tape_now(t);
    }

    TapeEngine(const TapeEngine&) = delete;
    TapeEngine& operator=(const TapeEngine&) = delete;

    struct ThreadState {
        StreamT       bound_primary   = nullptr;
        StreamT       bound_secondary = nullptr;
        ActiveCapture active;
    };

    static std::unordered_map<const TapeEngine*, ThreadState>& tls_map() {
        thread_local std::unordered_map<const TapeEngine*, ThreadState> map;
        return map;
    }

    ThreadState& tls() {
        return tls_map()[this];
    }

    uint32_t stream_id(StreamT s) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = stream_ids_.find(s);
        if (it != stream_ids_.end()) return it->second;
        const uint32_t id = next_stream_id_++;
        stream_ids_.emplace(s, id);
        return id;
    }

    void forget_stream(StreamT s) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stream_ids_.erase(s);
        }
        auto it = tls_map().find(this);
        if (it == tls_map().end()) return;
        ThreadState& ts = it->second;
        if (ts.bound_primary == s)   ts.bound_primary   = nullptr;
        if (ts.bound_secondary == s) ts.bound_secondary = nullptr;
        if (ts.active.secondary == s) ts.active.secondary = nullptr;
        auto& af = ts.active.all_forked;
        af.erase(std::remove(af.begin(), af.end(), s), af.end());
    }

    void set_stream(StreamT primary, StreamT secondary = nullptr) {
        ThreadState& ts = tls();
        ts.bound_primary   = primary;
        ts.bound_secondary = (secondary != primary) ? secondary : nullptr;
        if (ts.active.tape) {
            ts.active.secondary = ts.bound_secondary;
            if (ts.active.secondary) track_forked(ts.active, ts.active.secondary);
        }
    }

    bool is_capturing_stream(StreamT s) {
        const ThreadState& ts = tls();
        if (!ts.active.tape || !ts.active.capturing || ts.active.pause_depth > 0) return false;
        if (s == ts.active.primary || (ts.active.secondary && s == ts.active.secondary)) return true;
        bool active = false;
        if (ops_.stream_is_capturing(s, &active) == RAD_OK && active) return true;
        return false;
    }

    /* True when `e` was recorded on a capturing stream during the current active stretch. */
    bool is_event_captured(EventT e) {
        const ThreadState& ts = tls();
        if (!ts.active.tape || !ts.active.capturing || ts.active.pause_depth > 0) return false;
        return ts.active.ev_stream.find(e) != ts.active.ev_stream.end();
    }

    /* Allocate a tape-owned HostMemsetPayload while capturing on `s`. Returns nullptr if `s` is
     * not owned by this thread's active tape capture. */
    HostMemsetPayload* alloc_captured_host_memset(StreamT s, void* dst, int value, size_t bytes) {
        ThreadState& ts = tls();
        if (!is_capturing_stream(s) || !ts.active.tape) return nullptr;
        auto payload = std::unique_ptr<HostMemsetPayload>(
            new (std::nothrow) HostMemsetPayload{ dst, value & 0xFF, bytes });
        if (!payload) return nullptr;
        HostMemsetPayload* raw = payload.get();
        ts.active.tape->host_memsets.push_back(std::move(payload));
        return raw;
    }

    void note_event_record(EventT e, StreamT s) {
        ThreadState& ts = tls();
        if (!ts.active.tape || !ts.active.capturing || ts.active.pause_depth > 0) return;
        ts.active.ev_stream[e] = s;
    }

    void note_event_wait(StreamT dst, EventT e) {
        ThreadState& ts = tls();
        if (!ts.active.tape || !ts.active.capturing || ts.active.pause_depth > 0) return;
        auto it = ts.active.ev_stream.find(e);
        if (it == ts.active.ev_stream.end()) return;
        if (dst != ts.active.primary) track_forked(ts.active, dst);
    }

    void note_uncapturable(StreamT s, const char* reason) {
        ThreadState& ts = tls();
        if (!ts.active.tape || !ts.active.capturing || ts.active.pause_depth > 0) return;
        if (s != nullptr && !is_capturing_stream(s)) return;
        if (ts.active.tape->bad.empty()) {
            ts.active.tape->bad = reason ? reason : "uncapturable device operation";
        }
    }

    int tape_begin() {
        ThreadState& ts = tls();
        if (ts.active.tape) {
            ops_.set_error("rad tape(cuda): a capture is already open on this thread");
            return RAD_E_STATE;
        }
        if (!ts.bound_primary) {
            ops_.set_error("rad tape(cuda): no primary stream bound for capture");
            return RAD_E_STATE;
        }
        auto* t = new (std::nothrow) Tape();
        if (!t) return RAD_E_NOMEM;
        t->primary     = ts.bound_primary;
        t->primary_qid = stream_id(t->primary);
        if (ops_.create_event(&t->last_play_ev) != RAD_OK ||
            ops_.create_event(&t->fork_ev) != RAD_OK ||
            ops_.create_event(&t->join_ev) != RAD_OK) {
            free_tape_now(t);
            return RAD_E_DEVICE;
        }

        ts.active.tape        = t;
        ts.active.primary     = t->primary;
        ts.active.secondary   = ts.bound_secondary;
        ts.active.pause_depth = 0;
        ts.active.capturing   = false;
        ts.active.ev_stream.clear();
        ts.active.all_forked.clear();

        const int rc = begin_stretch_locked(ts.active);
        if (rc != RAD_OK) {
            ts.active.tape      = nullptr;
            ts.active.primary   = nullptr;
            ts.active.secondary = nullptr;
            free_tape_now(t);
            return rc;
        }
        return RAD_OK;
    }

    /* Query monotone record count without interrupting an active capture stretch. */
    int tape_mark() {
        ThreadState& ts = tls();
        if (!ts.active.tape) return RAD_E_STATE;
        int live = 0;
        if (ts.active.capturing && ts.active.pause_depth == 0) {
            const int rc = ops_.capture_node_count(ts.active.primary, &live);
            if (rc != RAD_OK) {
                if (ts.active.tape->bad.empty())
                    ts.active.tape->bad = "failed to query active CUDA graph capture node count";
                live = 0;
            }
        }
        return ts.active.tape->total_records + live;
    }

    /* Close and immediately launch the current stretch at a host-work seam, then restart capture
     * if unpaused and the tape is still recordable. Returns negative error if captured work could
     * not be committed to the GPU (preventing silent dropped ops). */
    int tape_cut() {
        ThreadState& ts = tls();
        if (!ts.active.tape) return RAD_E_STATE;
        if (ts.active.capturing) {
            const int rc = close_stretch_locked(ts.active, /*launch_now=*/true);
            if (rc != RAD_OK) {
                if (ts.active.tape->bad.empty())
                    ts.active.tape->bad = "failed to commit captured CUDA graph stretch";
                return rc;
            }
            if (ts.active.pause_depth == 0 && ts.active.tape->bad.empty()) {
                const int brc = begin_stretch_locked(ts.active);
                if (brc != RAD_OK && ts.active.tape->bad.empty()) {
                    ts.active.tape->bad = "failed to restart CUDA graph capture after stretch cut";
                }
            }
        }
        return ts.active.tape->total_records;
    }

    void tape_pause(int on) {
        ThreadState& ts = tls();
        if (!ts.active.tape) return;
        if (on) {
            if (ts.active.pause_depth == 0 && ts.active.capturing) {
                const int rc = close_stretch_locked(ts.active, /*launch_now=*/true);
                if (rc != RAD_OK && ts.active.tape->bad.empty()) {
                    ts.active.tape->bad = "failed to close CUDA graph stretch on pause";
                }
            }
            ++ts.active.pause_depth;
        } else if (ts.active.pause_depth > 0) {
            --ts.active.pause_depth;
            if (ts.active.pause_depth == 0 && !ts.active.capturing && ts.active.tape->bad.empty()) {
                const int brc = begin_stretch_locked(ts.active);
                if (brc != RAD_OK && ts.active.tape->bad.empty()) {
                    ts.active.tape->bad = "failed to resume CUDA graph capture after pause";
                }
            }
        }
    }

    RadTape tape_end(int keep) {
        ThreadState& ts = tls();
        Tape* t = ts.active.tape;
        if (!t) return nullptr;

        if (ts.active.capturing) {
            /* Whenever `keep` is true (step has not aborted), ALWAYS launch any captured non-empty
             * stretch even if `t->bad` is set so captured GPU ops never silently disappear. */
            const int rc = close_stretch_locked(ts.active, /*launch_now=*/(keep != 0));
            if (rc != RAD_OK && t->bad.empty()) {
                t->bad = "failed to end final CUDA graph capture stretch";
            }
        }

        ts.active.tape        = nullptr;
        ts.active.primary     = nullptr;
        ts.active.secondary   = nullptr;
        ts.active.pause_depth = 0;
        ts.active.capturing   = false;
        ts.active.ev_stream.clear();
        ts.active.all_forked.clear();

        tape_reap();

        if (!keep) {
            retire_or_free(t);
            return nullptr;
        }
        if (!t->bad.empty()) {
            char msg[512];
            std::snprintf(msg, sizeof msg, "the pass cannot be recorded: %s", t->bad.c_str());
            ops_.set_error(msg);
            retire_or_free(t);
            return nullptr;
        }
        t->rec_overlap.assign(static_cast<size_t>(t->total_records), 0);
        return static_cast<RadTape>(t);
    }

    int tape_len(RadTape rt) const {
        const Tape* t = tape_of(rt);
        return t ? t->total_records : RAD_E_INVAL;
    }

    int tape_record(RadTape rt, int i, int* kind, uint32_t* queue) const {
        const Tape* t = tape_of(rt);
        if (!t || i < 0 || i >= t->total_records) return RAD_E_INVAL;
        const Stretch* st = find_stretch_for_record(t, i);
        if (!st) return RAD_E_INVAL;
        const size_t local = static_cast<size_t>(i - st->rec_begin);
        if (local >= st->snap.nodes.size()) return RAD_E_INVAL;
        if (kind)  *kind  = st->snap.nodes[local].rec_kind;
        if (queue) *queue = st->queue_id;
        return RAD_OK;
    }

    int tape_set_overlap(RadTape rt, int i, int on) {
        Tape* t = tape_of(rt);
        if (!t || i < 0 || i >= t->total_records) return RAD_E_INVAL;
        const Stretch* st = find_stretch_for_record(t, i);
        if (!st) return RAD_E_INVAL;
        const size_t local = static_cast<size_t>(i - st->rec_begin);
        if (local >= st->snap.nodes.size() || st->snap.nodes[local].rec_kind != 0)
            return RAD_E_INVAL;
        if (static_cast<size_t>(i) < t->rec_overlap.size())
            t->rec_overlap[static_cast<size_t>(i)] = on ? 1 : 0;
        return RAD_OK;
    }

    int tape_play(RadTape rt, int from, int to) {
        Tape* t = tape_of(rt);
        if (!t || from < 0 || to > t->total_records || from > to) {
            char msg[160];
            std::snprintf(msg, sizeof msg,
                          "rad tape(cuda): play of null tape or invalid range [%d, %d)", from, to);
            ops_.set_error(msg);
            return RAD_E_INVAL;
        }
        if (from == to) {
            if (!is_stretch_boundary(t, from)) {
                char msg[160];
                std::snprintf(msg, sizeof msg,
                              "rad tape(cuda): empty play [%d, %d) is not aligned to a stretch boundary",
                              from, to);
                ops_.set_error(msg);
                return RAD_E_INVAL;
            }
            return RAD_OK;
        }

        size_t first = t->stretches.size();
        size_t last  = t->stretches.size();
        for (size_t idx = 0; idx < t->stretches.size(); ++idx) {
            if (t->stretches[idx].rec_begin == from) first = idx;
            if (t->stretches[idx].rec_end   == to)   last  = idx;
        }
        if (first == t->stretches.size() || last == t->stretches.size() || first > last) {
            char msg[192];
            std::snprintf(msg, sizeof msg,
                          "rad tape(cuda): play range [%d, %d) is not aligned to captured stretch boundaries",
                          from, to);
            ops_.set_error(msg);
            return RAD_E_INVAL;
        }
        int cursor = from;
        for (size_t idx = first; idx <= last; ++idx) {
            if (t->stretches[idx].rec_begin != cursor) {
                ops_.set_error("rad tape(cuda): internal gap in stretch range");
                return RAD_E_STATE;
            }
            cursor = t->stretches[idx].rec_end;
        }
        if (cursor != to) {
            ops_.set_error("rad tape(cuda): stretch range does not match play endpoint");
            return RAD_E_STATE;
        }

        ThreadState& ts = tls();
        const bool had_outer = (ts.active.tape != nullptr);
        if (had_outer) tape_pause(1);
        int rc = RAD_OK;
        StreamT last_stream = nullptr;
        for (size_t idx = first; idx <= last; ++idx) {
            const Stretch& st = t->stretches[idx];
            rc = ops_.launch(st.exec, st.stream);
            if (rc != RAD_OK) break;
            t->launched = true;
            last_stream = st.stream;
        }
        /* Always arm last_play_ev whenever at least one stretch launched, even if a later stretch
         * failed, so deferred retirement never frees in-flight exec/host_memset payloads early. */
        if (last_stream) {
            if (t->last_play_ev && ops_.record_event_external(t->last_play_ev, last_stream) == RAD_OK) {
                t->play_ev_pending = true;
            } else {
                /* If completion event recording failed, synchronize immediately so the launched
                 * stretch has completed before any future destruction. */
                (void)ops_.sync_stream(last_stream);
                t->play_ev_pending = false;
            }
        }
        if (had_outer) tape_pause(0);
        return rc;
    }

    int tape_diff(RadTape ra, RadTape rb, char* why, int cap) const {
        const Tape* a = tape_of(ra);
        const Tape* b = tape_of(rb);
        auto say = [&](int at, const char* msg) {
            if (why && cap > 0) {
                std::snprintf(why, static_cast<size_t>(cap), "record %d: %s", at, msg);
            }
            return at;
        };
        if (!a || !b) return say(0, "a null tape");

        /* Compare flattened canonicalized records across stretches so a one-time mid-stretch
         * `tape_pause` on pass #1 (which splits a stretch without changing Ctx's kTapePlay range)
         * does not cause a false audit mismatch against pass #2. */
        const int n = std::min(a->total_records, b->total_records);
        size_t sa_idx = 0, sb_idx = 0;
        for (int i = 0; i < n; ++i) {
            while (sa_idx < a->stretches.size() && i >= a->stretches[sa_idx].rec_end) ++sa_idx;
            while (sb_idx < b->stretches.size() && i >= b->stretches[sb_idx].rec_end) ++sb_idx;
            if (sa_idx >= a->stretches.size() || sb_idx >= b->stretches.size()) {
                return say(i, "internal stretch index out of bounds");
            }
            const Stretch& sa = a->stretches[sa_idx];
            const Stretch& sb = b->stretches[sb_idx];
            if (sa.stream != sb.stream) {
                char buf[192];
                std::snprintf(buf, sizeof buf, "stream %u against %u", sa.queue_id, sb.queue_id);
                return say(i, buf);
            }
            const NodeDesc& na = sa.snap.nodes[static_cast<size_t>(i - sa.rec_begin)];
            const NodeDesc& nb = sb.snap.nodes[static_cast<size_t>(i - sb.rec_begin)];
            char nwhy[384] = {};
            if (!node_desc_equal(na, nb, nwhy, static_cast<int>(sizeof nwhy))) {
                return say(i, nwhy);
            }
        }
        if (a->total_records != b->total_records) {
            char buf[192];
            std::snprintf(buf, sizeof buf, "%d records against %d",
                          a->total_records, b->total_records);
            return say(n, buf);
        }

        /* When stretch boundaries match, also verify canonical DAG edge topology per stretch. */
        if (a->stretches.size() == b->stretches.size()) {
            bool same_bounds = true;
            for (size_t si = 0; si < a->stretches.size(); ++si) {
                if (a->stretches[si].rec_begin != b->stretches[si].rec_begin ||
                    a->stretches[si].rec_end   != b->stretches[si].rec_end) {
                    same_bounds = false;
                    break;
                }
            }
            if (same_bounds) {
                for (size_t si = 0; si < a->stretches.size(); ++si) {
                    if (a->stretches[si].snap.edges != b->stretches[si].snap.edges) {
                        char buf[192];
                        std::snprintf(buf, sizeof buf,
                                      "stretch %zu graph edges differ (%zu against %zu)",
                                      si, a->stretches[si].snap.edges.size(),
                                      b->stretches[si].snap.edges.size());
                        return say(a->stretches[si].rec_begin, buf);
                    }
                }
            }
        }
        return -1;
    }

    void tape_destroy(RadTape rt) {
        Tape* t = tape_of(rt);
        if (!t) return;
        retire_or_free(t);
        tape_reap();
    }

    void tape_reap() {
        std::vector<Tape*> ready;
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (size_t i = 0; i < retired_.size();) {
                Tape* t = retired_[i];
                /* Only treat query_event == 1 (explicitly completed) as idle; keep retired on 0
                 * (not ready) or < 0 (query error) so live GPU handles are never freed early. */
                const bool idle = !t->launched || !t->play_ev_pending || !t->last_play_ev ||
                                  (ops_.query_event(t->last_play_ev) == 1);
                if (idle) {
                    ready.push_back(t);
                    retired_[i] = retired_.back();
                    retired_.pop_back();
                } else {
                    ++i;
                }
            }
        }
        for (Tape* t : ready) free_tape_now(t);
    }

    size_t retired_count() const {
        std::lock_guard<std::mutex> lk(mu_);
        return retired_.size();
    }

    const Ops& ops() const { return ops_; }
    Ops&       ops()       { return ops_; }

private:
    static Tape* tape_of(RadTape rt) {
        auto* p = static_cast<Tape*>(rt);
        return (p && p->magic == kCudaTapeMagic) ? p : nullptr;
    }

    static const Stretch* find_stretch_for_record(const Tape* t, int i) {
        for (const Stretch& st : t->stretches) {
            if (i >= st.rec_begin && i < st.rec_end) return &st;
        }
        return nullptr;
    }

    static bool is_stretch_boundary(const Tape* t, int pos) {
        if (pos == 0 || pos == t->total_records) return true;
        for (const Stretch& st : t->stretches) {
            if (st.rec_begin == pos || st.rec_end == pos) return true;
        }
        return false;
    }

    static void track_forked(ActiveCapture& ac, StreamT side) {
        if (!side || side == ac.primary) return;
        if (std::find(ac.all_forked.begin(), ac.all_forked.end(), side) == ac.all_forked.end()) {
            ac.all_forked.push_back(side);
        }
    }

    int begin_stretch_locked(ActiveCapture& ac) {
        ac.ev_stream.clear();
        ac.all_forked.clear();
        const int rc = ops_.begin_capture(ac.primary);
        if (rc != RAD_OK) return rc;
        ac.capturing = true;

        /* If a second lane (lane1_) is live, immediately fork it into this stretch's capture via
         * an internal event so lane-1 ops are always captured across every stretch boundary. */
        if (ac.secondary && ac.secondary != ac.primary && ac.tape && ac.tape->fork_ev) {
            const int rrc = ops_.record_event_internal(ac.tape->fork_ev, ac.primary);
            const int wrc = (rrc == RAD_OK)
                                ? ops_.wait_event_internal(ac.secondary, ac.tape->fork_ev)
                                : rrc;
            if (wrc != RAD_OK) {
                GraphT drop = nullptr;
                (void)ops_.end_capture(ac.primary, &drop);
                if (drop) ops_.destroy_graph(drop);
                ac.capturing = false;
                return wrc;
            }
            track_forked(ac, ac.secondary);
        }
        return RAD_OK;
    }

    int close_stretch_locked(ActiveCapture& ac, bool launch_now) {
        ac.capturing = false;
        Tape* t = ac.tape;
        if (!t) return RAD_E_STATE;

        /* Unconditionally join every forked side stream back into `primary` via an internal
         * zero-node dependency edge before ending capture, handling both unjoined work and
         * post-join reuse on `lane1_`. */
        if (!ac.all_forked.empty() && t->join_ev) {
            for (StreamT side : ac.all_forked) {
                bool side_active = false;
                if (ops_.stream_is_capturing(side, &side_active) == RAD_OK && side_active) {
                    const int rrc = ops_.record_event_internal(t->join_ev, side);
                    const int wrc = (rrc == RAD_OK)
                                        ? ops_.wait_event_internal(ac.primary, t->join_ev)
                                        : rrc;
                    if (wrc != RAD_OK && t->bad.empty()) {
                        t->bad = "failed to join forked side stream before ending capture";
                    }
                }
            }
        }
        ac.all_forked.clear();
        ac.ev_stream.clear();

        GraphT g = nullptr;
        const int erc = ops_.end_capture(ac.primary, &g);
        if (erc != RAD_OK || !g) {
            if (g) ops_.destroy_graph(g);
            return erc != RAD_OK ? erc : RAD_E_DEVICE;
        }

        /* Discarding an unlaunched stretch because the step already failed (keep == 0). */
        if (!launch_now) {
            ops_.destroy_graph(g);
            return RAD_OK;
        }

        /* Check if the graph has any nodes. Even if inspect_graph fails on an exotic node, we
         * STILL instantiate and launch `g` (marking `t->bad`) so captured GPU work never drops. */
        GraphSnapshot snap;
        const int irc = ops_.inspect_graph(g, &snap);
        bool inspect_ok = (irc == RAD_OK);
        if (!inspect_ok) {
            if (t->bad.empty()) t->bad = "failed to inspect captured CUDA graph nodes";
            snap.nodes.clear();
            snap.edges.clear();
        } else if (snap.nodes.empty()) {
            ops_.destroy_graph(g);
            return RAD_OK;
        } else {
            canonicalize_snapshot(&snap);
        }

        ExecT exec = nullptr;
        const int inst_rc = ops_.instantiate(g, &exec);
        if (inst_rc != RAD_OK || !exec) {
            if (exec) ops_.destroy_exec(exec);
            ops_.destroy_graph(g);
            return inst_rc != RAD_OK ? inst_rc : RAD_E_DEVICE;
        }

        const int lrc = ops_.launch(exec, ac.primary);
        if (lrc != RAD_OK) {
            ops_.destroy_exec(exec);
            ops_.destroy_graph(g);
            return lrc;
        }

        t->launched = true;
        if (t->last_play_ev && ops_.record_event_external(t->last_play_ev, ac.primary) == RAD_OK) {
            t->play_ev_pending = true;
        } else {
            (void)ops_.sync_stream(ac.primary);
            t->play_ev_pending = false;
        }

        Stretch st;
        st.stream    = ac.primary;
        st.queue_id  = t->primary_qid;
        st.graph     = g;
        st.exec      = exec;
        st.rec_begin = t->total_records;
        st.rec_end   = t->total_records + static_cast<int>(snap.nodes.size());
        st.snap      = std::move(snap);

        t->total_records = st.rec_end;
        t->stretches.push_back(std::move(st));
        return RAD_OK;
    }

    void retire_or_free(Tape* t) {
        if (!t) return;
        if (!t->launched) {
            free_tape_now(t);
            return;
        }
        std::lock_guard<std::mutex> lk(mu_);
        retired_.push_back(t);
    }

    void free_tape_now(Tape* t) {
        if (!t) return;
        for (Stretch& st : t->stretches) {
            if (st.exec)  ops_.destroy_exec(st.exec);
            if (st.graph) ops_.destroy_graph(st.graph);
        }
        if (t->join_ev)      ops_.destroy_event(t->join_ev);
        if (t->fork_ev)      ops_.destroy_event(t->fork_ev);
        if (t->last_play_ev) ops_.destroy_event(t->last_play_ev);
        t->magic = 0;
        delete t;
    }

    Ops                                   ops_;
    mutable std::mutex                    mu_;
    std::vector<Tape*>                    retired_;
    std::unordered_map<StreamT, uint32_t> stream_ids_;
    uint32_t                              next_stream_id_ = 1;
};

}  /* namespace cuda_tape */
}  /* namespace rad */

#endif /* RAD_CORE_DEVICE_CUDA_TAPE_H */
