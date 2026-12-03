/* cuda_tape.h -- per-stretch CUDA Graph recording, replay, and audit engine.
 *
 * Pure C++ state machine parameterized on `Ops` so the exact same implementation drives
 * `core/device/cuda_device.cpp` (over CUDA Runtime/Driver Graph APIs) AND host-only unit tests
 * (`tests/cuda_tape_test.cpp` over an in-memory mock graph driver).
 *
 * Design invariants:
 *   1. Per-stretch capture: `tape_begin()` starts stream capture on the primary stream bound by
 *      `tape_set_stream()`. `tape_mark()` queries live node count without interrupting capture so
 *      per-op hazard bookkeeping (`Ctx::issue` -> `haz_note`) keeps all ops inside one graph.
 *      `tape_cut()` (at host-work seams) and `tape_pause(true)` (nesting 0 -> 1) close the
 *      current capture into a `cudaGraph_t`, instantiate a `cudaGraphExec_t`, and IMMEDIATELY
 *      launch it on the primary stream so recording executes the pass for real (including outputs
 *      consumed by mid-pass host ops and the 1024th-play audit pass).
 *   2. Stretch alignment: `tape_play(t, from, to)` validates that `[from, to)` aligns exactly to
 *      whole captured stretches `[s_first..s_last]` and refuses misaligned sub-ranges with
 *      `RAD_E_INVAL`.
 *   3. Second-lane fork/join: side streams forked via `event_record(ev, primary)` +
 *      `event_wait(side, ev)` are tracked; any side stream still unjoined at stretch close is
 *      deterministically joined back to `primary` before `end_capture` so capture never fails with
 *      unjoined-stream errors.
 *   4. Host-pinned memset callbacks: `d_memset_async` on pinned host memory during capture stores
 *      its argument struct inside the `Tape` (never self-deleting on callback) so repeated graph
 *      replays never use-after-free and `tape_diff` compares the payload values directly.
 *   5. Deferred reclamation: `tape_destroy()` (and `tape_end(0)` when earlier stretches already
 *      launched) retires the tape behind a completion event on the primary stream and destroys
 *      graph handles + host-memset payloads only once the GPU has finished executing it.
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
    NodeKind             kind       = NodeKind::Other;
    /* Record kind exposed by DeviceBackend::tape_record: 0 = dispatch/work, 1 = event/sync. */
    int                  rec_kind   = 0;
    /* Kernel fields */
    const void*          func       = nullptr;
    uint32_t             grid[3]    = { 0, 0, 0 };
    uint32_t             block[3]   = { 0, 0, 0 };
    uint32_t             smem_bytes = 0;
    bool                 has_arg_bytes = false;
    std::vector<uint8_t> arg_bytes;
    /* Memcpy fields */
    const void*          src_ptr    = nullptr;
    void*                dst_ptr    = nullptr;
    size_t               src_pitch  = 0;
    size_t               dst_pitch  = 0;
    size_t               width      = 0;
    size_t               height     = 0;
    size_t               depth      = 0;
    int                  copy_kind  = 0;
    /* Memset / Host-memset fields */
    int                  fill_val   = 0;
    size_t               elem_size  = 0;
    /* Host callback fields */
    const void*          host_fn    = nullptr;
    const void*          host_data  = nullptr;
    bool                 is_host_memset = false;
    HostMemsetPayload    host_memset{};
    /* Event fields */
    const void*          event_ptr  = nullptr;
};

struct GraphSnapshot {
    std::vector<NodeDesc>            nodes;
    std::vector<std::pair<int, int>> edges;
};

/* Compare two normalized NodeDesc entries. Returns true if equal; otherwise writes a human-readable
 * difference into `why` and returns false. */
inline bool node_desc_equal(const NodeDesc& a, const NodeDesc& b, char* why, int cap) {
    auto fail = [&](const char* fmt_msg) {
        if (why && cap > 0) std::snprintf(why, static_cast<size_t>(cap), "%s", fmt_msg);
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
                    (a.arg_bytes.size() > 0 &&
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
        case NodeKind::Other:
            return true;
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
        uint64_t                                        magic         = kCudaTapeMagic;
        StreamT                                         primary       = nullptr;
        uint32_t                                        primary_qid   = 0;
        std::vector<Stretch>                            stretches;
        int                                             total_records = 0;
        std::vector<uint8_t>                            rec_overlap;
        std::vector<std::unique_ptr<HostMemsetPayload>> host_memsets;
        EventT                                          last_play_ev    = nullptr;
        EventT                                          join_ev         = nullptr;
        bool                                            launched        = false;
        bool                                            play_ev_pending = false;
        std::string                                     bad;
    };

    struct ActiveCapture {
        Tape*                                 tape        = nullptr;
        StreamT                               primary     = nullptr;
        int                                   pause_depth = 0;
        bool                                  capturing   = false;
        std::unordered_map<EventT, StreamT>   ev_stream;
        std::vector<StreamT>                  forked_unjoined;
    };

    explicit TapeEngine(Ops ops = Ops{}) : ops_(std::move(ops)) {}

    /* Non-copyable; owns retired tape queue. */
    TapeEngine(const TapeEngine&) = delete;
    TapeEngine& operator=(const TapeEngine&) = delete;

    /* Per-thread state accessor. Each TapeEngine instance uses a thread-local slot keyed by
     * `this` so multiple test instances in one process stay strictly isolated. */
    struct ThreadState {
        StreamT       bound_stream = nullptr;
        ActiveCapture active;
    };

    ThreadState& tls() {
        thread_local std::unordered_map<const TapeEngine*, ThreadState> map;
        return map[this];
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
        std::lock_guard<std::mutex> lk(mu_);
        stream_ids_.erase(s);
    }

    void set_stream(StreamT s) {
        tls().bound_stream = s;
    }

    bool is_capturing_stream(StreamT s) {
        const ThreadState& ts = tls();
        if (!ts.active.tape || !ts.active.capturing || ts.active.pause_depth > 0) return false;
        if (s == ts.active.primary) return true;
        bool active = false;
        if (ops_.stream_is_capturing(s, &active) == RAD_OK && active) return true;
        return false;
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
        const StreamT src = it->second;
        if (dst != ts.active.primary) {
            if (src != ts.active.primary && src != dst) {
                auto st = std::find(ts.active.forked_unjoined.begin(),
                                    ts.active.forked_unjoined.end(), src);
                if (st != ts.active.forked_unjoined.end()) ts.active.forked_unjoined.erase(st);
            }
            if (std::find(ts.active.forked_unjoined.begin(), ts.active.forked_unjoined.end(), dst) ==
                ts.active.forked_unjoined.end()) {
                ts.active.forked_unjoined.push_back(dst);
            }
        } else if (src != ts.active.primary) {
            auto jt = std::find(ts.active.forked_unjoined.begin(), ts.active.forked_unjoined.end(), src);
            if (jt != ts.active.forked_unjoined.end()) ts.active.forked_unjoined.erase(jt);
        }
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
        if (!ts.bound_stream) {
            ops_.set_error("rad tape(cuda): no primary stream bound for capture");
            return RAD_E_STATE;
        }
        auto* t = new (std::nothrow) Tape();
        if (!t) return RAD_E_NOMEM;
        t->primary     = ts.bound_stream;
        t->primary_qid = stream_id(t->primary);
        if (ops_.create_event(&t->last_play_ev) != RAD_OK) {
            delete t;
            return RAD_E_DEVICE;
        }
        if (ops_.create_event(&t->join_ev) != RAD_OK) {
            ops_.destroy_event(t->last_play_ev);
            delete t;
            return RAD_E_DEVICE;
        }

        const int rc = ops_.begin_capture(t->primary);
        if (rc != RAD_OK) {
            ops_.destroy_event(t->join_ev);
            ops_.destroy_event(t->last_play_ev);
            delete t;
            return rc;
        }

        ts.active.tape        = t;
        ts.active.primary     = t->primary;
        ts.active.pause_depth = 0;
        ts.active.capturing   = true;
        ts.active.ev_stream.clear();
        ts.active.forked_unjoined.clear();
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

    /* Close the current stretch at a host-work seam and restart capture if unpaused. */
    int tape_cut() {
        ThreadState& ts = tls();
        if (!ts.active.tape) return RAD_E_STATE;
        if (ts.active.capturing) {
            const int rc = close_stretch_locked(ts.active, /*launch_now=*/ts.active.tape->bad.empty());
            if (rc != RAD_OK && ts.active.tape->bad.empty()) {
                ts.active.tape->bad = "failed to close CUDA graph capture stretch";
            }
            if (ts.active.pause_depth == 0 && ts.active.tape->bad.empty()) {
                const int brc = ops_.begin_capture(ts.active.primary);
                if (brc == RAD_OK) {
                    ts.active.capturing = true;
                } else if (ts.active.tape->bad.empty()) {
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
                const int rc = close_stretch_locked(ts.active, /*launch_now=*/ts.active.tape->bad.empty());
                if (rc != RAD_OK && ts.active.tape->bad.empty()) {
                    ts.active.tape->bad = "failed to close CUDA graph stretch on pause";
                }
            }
            ++ts.active.pause_depth;
        } else if (ts.active.pause_depth > 0) {
            --ts.active.pause_depth;
            if (ts.active.pause_depth == 0 && !ts.active.capturing && ts.active.tape->bad.empty()) {
                const int brc = ops_.begin_capture(ts.active.primary);
                if (brc == RAD_OK) {
                    ts.active.capturing = true;
                } else if (ts.active.tape->bad.empty()) {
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
            /* If `keep` is true and capture is clean, launch any final non-empty stretch so the
             * recorded pass executes. If `keep` is false or capture failed, end without launching. */
            const int rc = close_stretch_locked(ts.active, /*launch_now=*/(keep != 0 && t->bad.empty()));
            if (rc != RAD_OK && t->bad.empty()) {
                t->bad = "failed to end final CUDA graph capture stretch";
            }
        }

        ts.active.tape        = nullptr;
        ts.active.primary     = nullptr;
        ts.active.pause_depth = 0;
        ts.active.capturing   = false;
        ts.active.ev_stream.clear();
        ts.active.forked_unjoined.clear();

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
        /* Verify stretches [first..last] tile [from, to) contiguously. */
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

        /* Pause any outer capture on this thread while replaying, matching aql.cpp. */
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
        if (rc == RAD_OK && last_stream && t->last_play_ev) {
            if (ops_.record_event(t->last_play_ev, last_stream) == RAD_OK)
                t->play_ev_pending = true;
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

        const size_t ns = std::min(a->stretches.size(), b->stretches.size());
        for (size_t si = 0; si < ns; ++si) {
            const Stretch& sa = a->stretches[si];
            const Stretch& sb = b->stretches[si];
            if (sa.stream != sb.stream) {
                char buf[192];
                std::snprintf(buf, sizeof buf, "stretch %zu stream %u against %u",
                              si, sa.queue_id, sb.queue_id);
                return say(sa.rec_begin, buf);
            }
            if (sa.rec_begin != sb.rec_begin) {
                char buf[192];
                std::snprintf(buf, sizeof buf, "stretch %zu begins at %d against %d",
                              si, sa.rec_begin, sb.rec_begin);
                return say(std::min(sa.rec_begin, sb.rec_begin), buf);
            }
            const size_t nn = std::min(sa.snap.nodes.size(), sb.snap.nodes.size());
            for (size_t ni = 0; ni < nn; ++ni) {
                char nwhy[384] = {};
                if (!node_desc_equal(sa.snap.nodes[ni], sb.snap.nodes[ni], nwhy,
                                     static_cast<int>(sizeof nwhy))) {
                    return say(sa.rec_begin + static_cast<int>(ni), nwhy);
                }
            }
            if (sa.snap.nodes.size() != sb.snap.nodes.size()) {
                char buf[192];
                std::snprintf(buf, sizeof buf, "stretch %zu has %zu nodes against %zu",
                              si, sa.snap.nodes.size(), sb.snap.nodes.size());
                return say(sa.rec_begin + static_cast<int>(nn), buf);
            }
            if (sa.snap.edges != sb.snap.edges) {
                char buf[192];
                std::snprintf(buf, sizeof buf, "stretch %zu graph edges differ (%zu against %zu)",
                              si, sa.snap.edges.size(), sb.snap.edges.size());
                return say(sa.rec_begin, buf);
            }
        }
        if (a->stretches.size() != b->stretches.size()) {
            char buf[192];
            std::snprintf(buf, sizeof buf, "%zu stretches against %zu",
                          a->stretches.size(), b->stretches.size());
            return say(std::min(a->total_records, b->total_records), buf);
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
                const bool idle = !t->launched || !t->play_ev_pending || !t->last_play_ev ||
                                  (ops_.query_event(t->last_play_ev) != 0);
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

    /* Diagnostic accessor for tests. */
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

    int close_stretch_locked(ActiveCapture& ac, bool launch_now) {
        ac.capturing = false;
        Tape* t = ac.tape;
        if (!t) return RAD_E_STATE;

        /* Deterministically auto-join any forked side stream still unjoined before end_capture. */
        if (!ac.forked_unjoined.empty() && t->join_ev) {
            for (StreamT side : ac.forked_unjoined) {
                bool side_active = false;
                if (ops_.stream_is_capturing(side, &side_active) == RAD_OK && side_active) {
                    const int rrc = ops_.record_event(t->join_ev, side);
                    const int wrc = (rrc == RAD_OK) ? ops_.wait_event(ac.primary, t->join_ev) : rrc;
                    if (wrc != RAD_OK && t->bad.empty()) {
                        t->bad = "failed to auto-join forked side stream before ending capture";
                    }
                }
            }
        }
        ac.forked_unjoined.clear();
        ac.ev_stream.clear();

        GraphT g = nullptr;
        const int erc = ops_.end_capture(ac.primary, &g);
        if (erc != RAD_OK || !g) {
            if (g) ops_.destroy_graph(g);
            return erc != RAD_OK ? erc : RAD_E_DEVICE;
        }

        /* Discarding an unlaunched stretch (keep == 0 or capture already invalidated): destroy
         * the raw graph immediately without wasting inspect/instantiate work. */
        if (!launch_now) {
            ops_.destroy_graph(g);
            return RAD_OK;
        }

        GraphSnapshot snap;
        const int irc = ops_.inspect_graph(g, &snap);
        if (irc != RAD_OK) {
            ops_.destroy_graph(g);
            return irc;
        }

        /* Canonical edge order so tape_diff is insensitive to runtime edge iteration order. */
        std::sort(snap.edges.begin(), snap.edges.end());

        /* Empty 0-node stretch (e.g. tape_cut followed immediately by tape_pause or tape_end):
         * discard cleanly without creating a zero-length stretch. */
        if (snap.nodes.empty()) {
            ops_.destroy_graph(g);
            return RAD_OK;
        }

        ExecT exec = nullptr;
        const int inst_rc = ops_.instantiate(g, &exec);
        if (inst_rc != RAD_OK || !exec) {
            if (exec) ops_.destroy_exec(exec);
            ops_.destroy_graph(g);
            return inst_rc != RAD_OK ? inst_rc : RAD_E_DEVICE;
        }

        Stretch st;
        st.stream    = ac.primary;
        st.queue_id  = t->primary_qid;
        st.graph     = g;
        st.exec      = exec;
        st.rec_begin = t->total_records;
        st.rec_end   = t->total_records + static_cast<int>(snap.nodes.size());
        st.snap      = std::move(snap);

        if (launch_now) {
            const int lrc = ops_.launch(st.exec, st.stream);
            if (lrc != RAD_OK) {
                ops_.destroy_exec(st.exec);
                ops_.destroy_graph(st.graph);
                return lrc;
            }
            t->launched = true;
            if (t->last_play_ev && ops_.record_event(t->last_play_ev, st.stream) == RAD_OK)
                t->play_ev_pending = true;
        }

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
        if (t->last_play_ev) ops_.destroy_event(t->last_play_ev);
        t->magic = 0;
        delete t;
    }

    Ops                                  ops_;
    mutable std::mutex                   mu_;
    std::vector<Tape*>                   retired_;
    std::unordered_map<StreamT, uint32_t> stream_ids_;
    uint32_t                             next_stream_id_ = 1;
};

}  /* namespace cuda_tape */
}  /* namespace rad */

#endif /* RAD_CORE_DEVICE_CUDA_TAPE_H */
