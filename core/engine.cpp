/* engine.cpp -- the step loop and the server: Engine construction, the per-rank threads, the
 * step loop and the server it runs under. Bring-up, the drafters and the buffer probe live in
 * their own files (engine_priv.h).
 */
#include "engine_priv.h"
#ifdef RAD_OMNI_ONLY
#include "head_screen.h"
#endif
#include "place/expert_memory.h"
#include "place/expert_residency.h"
#include "format/omni.h"
#include "format/rope_override.h"
#include "format/tunecache.h"
#include "util/persist_fs.h"
#include "util/simd.h"
#include "gen/driver.h"
#include "gen/audio_driver.h"
#include "gen/video_driver.h"
#include "gen/restoration_driver.h"
#include "gen/shape_driver.h"
#include "gen/filter_driver.h"
#include "kld.h"
#include "mm/processor.h"
#include "mm/media.h"

#include "build/startup.h"
#include "build/rad_build.h"
#include "sched/derive.h"
#include "device/device.h"
#include "format/radfile.h"
#include "gen_config.h"
#include "kvstream/bringup.h"
#include "kvstream/stage.h"
#include "sample/accept.h"
#include "sched/scheduler.h"
#include "server/bridges.h"
#include "server/front.h"
#include "server/server.h"
#include "server/sink.h"
#include "server/liveview.h"
#include "text/tokenizer.h"
#include "util/stallwatch.h"

#include <numeric>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <cstdlib>
#include <climits>
#include <cmath>
#include <algorithm>
#include <map>
#include <fstream>
#include <functional>
#include <utility>
#include <vector>
#include <thread>
#include <sys/stat.h>
#include <sys/mman.h>
#include <unistd.h>

#ifdef RAD_ENABLE_KV_ROLLBACK_TEST_HOOK
#include <string>
#endif

namespace rad {

#ifdef RAD_ENABLE_KV_ROLLBACK_TEST_HOOK
namespace {
struct KVRollbackTestEvidence {
    bool waiting_for_greedy = false;
    std::string report_path;
    uint64_t seq = 0;
    int step = -1;
    int proposals = 0;
    int accepted = -1;
    int32_t group = -1;
    int64_t prefix_before = 0;
    int64_t rollback_tokens_before = 0;
    int64_t rollback_to_tokens = 0;
    int64_t prefix_after_rollback = -1;
    int64_t first_block_pos = 0;
    int64_t block_size = 0;
    int64_t n_layers = 0;
    int64_t bytes_per_layer = 0;
    std::vector<int32_t> logical_blocks;
    std::vector<int32_t> physical_slots;
    std::vector<uint8_t> before;
    uint64_t after_hash = 0;
    bool bytes_equal = false;
    bool mapping_equal = false;
    bool negative_control_detected = false;
};

uint64_t kv_test_hash(const std::vector<uint8_t>& bytes) {
    uint64_t h = 14695981039346656037ull;
    for (uint8_t b : bytes) h = (h ^ b) * 1099511628211ull;
    return h;
}

bool kv_test_bytes_equal(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin());
}

template<class RankT>
bool kv_test_snapshot(RankT& rank, uint64_t seq, int32_t group, int64_t prefix_tokens,
                      int64_t* first_block_pos, std::vector<int32_t>* logical,
                      std::vector<int32_t>* physical, std::vector<uint8_t>* bytes) {
    const KVGroupPlan* p = rank.kv.plan(group);
    if (!p || p->zero || !p->paged() || p->kind != RAD_KV_FULL || p->streamed() ||
        p->n_layers <= 0 || p->block_size <= 0 || !p->base) return false;
    const auto& table = rank.kv.block_table(seq, group);
    const int64_t first_pos = rank.kv.first_block_pos(seq, group);
    if (first_pos < 0 || prefix_tokens < first_pos) return false;
    const int64_t complete = (prefix_tokens - first_pos) / p->block_size;
    if (complete <= 0 || complete > (int64_t)table.size()) return false;
    if (first_block_pos) *first_block_pos = first_pos;
    /* Snapshot every complete block in the retained pre-verify prefix. The trailing partial
     * block is omitted because accepted verify tokens may legitimately fill its unused slots. */
    const int64_t nblocks = complete;
    const int64_t layer_bytes = p->layer_bytes_per_block();
    const int64_t block_bytes = p->n_layers * layer_bytes;
    if (nblocks <= 0 || layer_bytes <= 0 || p->bytes_per_block != block_bytes) return false;
    if (rad_dev_set(rank.device) < 0 || rad_stream_sync(rank.ctx.stream()) < 0) return false;
    logical->clear();
    physical->clear();
    logical->reserve((size_t)nblocks);
    physical->reserve((size_t)nblocks);
    bytes->resize((size_t)nblocks * (size_t)block_bytes);
    for (int64_t b = 0; b < nblocks; ++b) {
        const int32_t id = table[(size_t)b];
        if (id < 0 || id >= p->pool_blocks()) return false;
        logical->push_back((int32_t)(first_pos / p->block_size + b));
        physical->push_back(id);
        for (int64_t layer = 0; layer < p->n_layers; ++layer) {
            const auto* src = static_cast<const uint8_t*>(p->base) +
                              layer * p->layer_stride() + (int64_t)id * layer_bytes;
            auto* dst = bytes->data() + b * block_bytes + layer * layer_bytes;
            if (rad_memcpy_async(dst, src, layer_bytes, rank.ctx.stream()) < 0) return false;
        }
    }
    return rad_stream_sync(rank.ctx.stream()) >= 0;
}

void kv_test_write_report(const KVRollbackTestEvidence& e, bool greedy, int greedy_token,
                          int64_t tokens_at_greedy) {
    if (e.report_path.empty()) return;
    std::ofstream f(e.report_path, std::ios::trunc);
    if (!f) return;
    f << "{\"partial_rejection_observed\":true,\"step\":" << e.step
      << ",\"sequence\":" << e.seq << ",\"proposals\":" << e.proposals
      << ",\"accepted\":" << e.accepted << ",\"group\":" << e.group
      << ",\"prefix_tokens_before_verify\":" << e.prefix_before
      << ",\"rollback_tokens_before\":" << e.rollback_tokens_before
      << ",\"rollback_to_tokens\":" << e.rollback_to_tokens
      << ",\"prefix_tokens_after\":" << e.prefix_after_rollback
      << ",\"first_block_pos\":" << e.first_block_pos
      << ",\"block_size\":" << e.block_size << ",\"layers\":" << e.n_layers
      << ",\"bytes_per_layer\":" << e.bytes_per_layer << ",\"logical_blocks\":[";
    for (size_t i = 0; i < e.logical_blocks.size(); ++i) f << (i ? "," : "") << e.logical_blocks[i];
    f << "],\"physical_slots\":[";
    for (size_t i = 0; i < e.physical_slots.size(); ++i) f << (i ? "," : "") << e.physical_slots[i];
    f << "],\"committed_prefix_bytes\":" << e.before.size()
      << ",\"before_hash\":" << kv_test_hash(e.before)
      << ",\"after_hash\":" << e.after_hash
      << ",\"bytes_equal\":" << (e.bytes_equal ? "true" : "false")
      << ",\"mapping_equal\":" << (e.mapping_equal ? "true" : "false")
      << ",\"negative_control_detected\":" << (e.negative_control_detected ? "true" : "false")
      << ",\"next_greedy_decode_observed\":" << (greedy ? "true" : "false")
      << ",\"tokens_at_next_greedy_decode\":" << (greedy ? tokens_at_greedy : -1)
      << ",\"next_greedy_token\":" << (greedy ? greedy_token : -1) << "}\n";
}

KVRollbackTestEvidence& kv_test_evidence() {
    static KVRollbackTestEvidence e;
    return e;
}

template<class Output, class Ranks>
void kv_test_before_commit(const StepPlan& plan, const Output& so, int step, Ranks& ranks) {
    auto& e = kv_test_evidence();
    if (!e.waiting_for_greedy && !e.report_path.empty() && e.accepted < 0) {
        for (size_t i = 0; i < plan.e.size(); ++i) {
            const StepEntry& entry = plan.e[i];
            if (entry.seq == e.seq && step == e.step && entry.n_spec == e.proposals &&
                (so.accepted[i] <= 0 || so.accepted[i] >= e.proposals)) {
                e = KVRollbackTestEvidence{};
                return;
            }
        }
    }
    if (!e.waiting_for_greedy) return;
    for (size_t i = 0; i < plan.e.size(); ++i) {
        const StepEntry& entry = plan.e[i];
        if (entry.seq == e.seq && entry.req && entry.req->sp.greedy() &&
            so.first_row[i] >= 0) {
            kv_test_write_report(e, true, so.token[i], ranks[0]->kv.seq_tokens(e.seq));
            e.waiting_for_greedy = false;
            break;
        }
    }
}

template<class Ranks>
void kv_test_prepare(const StepPlan& plan, int step, Ranks& ranks) {
    auto& e = kv_test_evidence();
    if (!e.report_path.empty() || e.waiting_for_greedy) return;
    const char* path = std::getenv("RADIANCE_TEST_KV_ROLLBACK_REPORT");
    if (!path || !*path) return;
    for (const StepEntry& entry : plan.e) {
        if (!entry.req || entry.n_spec != 7) continue;
        const int64_t prefix = entry.ctx_len;
        for (int32_t g = 0; g < ranks[0]->kv.n_groups(); ++g) {
            const KVGroupPlan* p = ranks[0]->kv.plan(g);
            if (!p || p->kind != RAD_KV_FULL || p->zero || p->streamed() ||
                prefix < p->block_size) continue;
            KVRollbackTestEvidence candidate;
            candidate.report_path = path;
            candidate.seq = entry.seq;
            candidate.step = step;
            candidate.proposals = entry.n_spec;
            candidate.group = g;
            candidate.prefix_before = prefix;
            candidate.block_size = p->block_size;
            candidate.n_layers = p->n_layers;
            candidate.bytes_per_layer = p->layer_bytes_per_block();
            if (!kv_test_snapshot(*ranks[0], entry.seq, g, prefix, &candidate.first_block_pos,
                                  &candidate.logical_blocks, &candidate.physical_slots,
                                  &candidate.before)) continue;
            e = std::move(candidate);
            return;
        }
    }
}

template<class RankT>
void kv_test_rollback(uint64_t seq, int proposals, int accepted, int64_t valid,
                      bool before, RankT& rank) {
    auto& e = kv_test_evidence();
    if (e.report_path.empty() || e.waiting_for_greedy || seq != e.seq ||
        proposals != e.proposals || proposals != 7 || accepted <= 0 || accepted >= proposals)
        return;
    if (before) {
        e.accepted = accepted;
        e.rollback_tokens_before = rank.kv.seq_tokens(seq);
        e.rollback_to_tokens = valid;
        return;
    }
    std::vector<int32_t> logical, physical;
    std::vector<uint8_t> after;
    int64_t first_block_pos = -1;
    const bool copied = kv_test_snapshot(rank, seq, e.group, std::min(e.prefix_before, valid),
                                         &first_block_pos, &logical, &physical, &after);
    bool mapping_equal = copied && first_block_pos == e.first_block_pos &&
                         logical == e.logical_blocks && physical == e.physical_slots;
    const bool bytes_equal = copied && kv_test_bytes_equal(after, e.before);
    e.after_hash = copied ? kv_test_hash(after) : 0;
    e.bytes_equal = bytes_equal;
    std::vector<uint8_t> mutated = e.before;
    if (!mutated.empty()) mutated[0] ^= 1;
    e.negative_control_detected = !mutated.empty() && !kv_test_bytes_equal(e.before, mutated);
    const int64_t after_tokens = rank.kv.seq_tokens(seq);
    mapping_equal = mapping_equal && after_tokens == e.rollback_to_tokens;
    e.mapping_equal = mapping_equal;
    e.prefix_after_rollback = after_tokens;
    kv_test_write_report(e, false, -1, -1);
    e.waiting_for_greedy = true;
    (void)valid;  // rollback's requested length is emitted by the manager as after_tokens
}
} // namespace
#endif

/* Fair FIFO per-card step/remap gate: every GPU step (TP=1 and TP>=2) and every TpCardPause
 * acquires its cards' gates exclusively in ascending card order. Serializing per-card GPU steps
 * prevents concurrent HSA compute/copy queues on the same card from triggering MES CWSR wave
 * preemption (which exposes gfx1201 CWSR state-restore hazards) and prevents refill_weights'
 * host-pinned KFD maps from colliding with co-resident kernels. Strict FIFO tickets prevent any
 * starvation between TP=1, TP>=2, and VMem remaps, while single-model workloads stay uncontended
 * (`waiting == 0`) and keep ahead-pipelining with zero per-step lock overhead. */
struct CardGate {
    std::mutex mu;
    std::condition_variable cv;
    uint64_t next_ticket = 0;
    uint64_t serving = 0;
    std::atomic<int> waiting{0};

    void lock() {
        std::unique_lock<std::mutex> lk(mu);
        const uint64_t my = next_ticket++;
        if (my != serving) {
            waiting.fetch_add(1, std::memory_order_release);
            cv.wait(lk, [&] { return my == serving; });
            waiting.fetch_sub(1, std::memory_order_acq_rel);
        }
    }
    void unlock() {
        std::lock_guard<std::mutex> lk(mu);
        ++serving;
        cv.notify_all();
    }
};

/* Owner ids for the device layer (engine_owner), one per engine; 0 is no engine. */
namespace {
std::atomic<int> g_next_owner{1};
std::mutex                                  g_tp_mu;
std::map<int, int>                          g_card_active;
std::map<int, int>                          g_tp_active;
std::map<int, int>                          g_tp_step_active;
std::map<int, int>                          g_tp_pause;
std::map<int, std::unique_ptr<CardGate>>    g_tp_card_gate;
thread_local int                            t_tp_step_lock_depth = 0;
thread_local int                            t_tp_card_pause_depth = 0;

std::vector<int> sorted_unique_cards(const std::vector<int>& cards) {
    std::vector<int> sorted = cards;
    std::sort(sorted.begin(), sorted.end());
    sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());
    return sorted;
}
}

bool tp_step_lock_held() { return t_tp_step_lock_depth > 0; }

void tp_gate_add(const std::vector<int>& cards) {
    const std::vector<int> sorted = sorted_unique_cards(cards);
    if (sorted.empty()) return;
    const bool multi = sorted.size() > 1;
    std::lock_guard<std::mutex> lk(g_tp_mu);
    for (int c : sorted) {
        ++g_card_active[c];
        if (multi) ++g_tp_active[c];
        if (!g_tp_card_gate.count(c)) g_tp_card_gate[c] = std::make_unique<CardGate>();
    }
}

void tp_gate_remove(const std::vector<int>& cards) {
    const std::vector<int> sorted = sorted_unique_cards(cards);
    if (sorted.empty()) return;
    const bool multi = sorted.size() > 1;
    std::lock_guard<std::mutex> lk(g_tp_mu);
    for (int c : sorted) {
        auto cit = g_card_active.find(c);
        if (cit != g_card_active.end() && cit->second > 0) --cit->second;
        if (multi) {
            auto it = g_tp_active.find(c);
            if (it != g_tp_active.end() && it->second > 0) --it->second;
        }
    }
}

bool tp_gate_contended(const std::vector<int>& cards) {
    const std::vector<int> sorted = sorted_unique_cards(cards);
    if (sorted.empty()) return false;
    const bool multi = sorted.size() > 1;
    std::lock_guard<std::mutex> lk(g_tp_mu);
    for (int c : sorted) {
        if (multi) {
            auto it = g_tp_active.find(c);
            if (it != g_tp_active.end() && it->second > 1) return true;
        }
        auto pit = g_tp_pause.find(c);
        if (pit != g_tp_pause.end() && pit->second > 0) return true;
        auto git = g_tp_card_gate.find(c);
        if (git != g_tp_card_gate.end() && git->second &&
            git->second->waiting.load(std::memory_order_acquire) > 0)
            return true;
    }
    return false;
}

static std::vector<int> all_active_cards_locked() {
    std::vector<int> out;
    for (const auto& [card, cnt] : g_card_active)
        if (cnt > 0) out.push_back(card);
    return out;
}

TpStepLock::TpStepLock(const std::vector<int>& c, bool acquire) {
    if (!acquire) return;
    const std::vector<int> sorted = sorted_unique_cards(c);
    if (sorted.empty()) return;
    cards = sorted;
    gates.reserve(sorted.size());
    {
        std::lock_guard<std::mutex> lk(g_tp_mu);
        for (int card : sorted) {
            ++g_tp_step_active[card];
            auto& p = g_tp_card_gate[card];
            if (!p) p = std::make_unique<CardGate>();
            gates.push_back(p.get());
        }
    }
    for (CardGate* g : gates) g->lock();
    ++t_tp_step_lock_depth;
}

TpStepLock::~TpStepLock() {
    if (gates.empty()) return;
    for (size_t i = gates.size(); i-- > 0;) gates[i]->unlock();
    --t_tp_step_lock_depth;
    std::lock_guard<std::mutex> lk(g_tp_mu);
    for (int card : cards) {
        auto it = g_tp_step_active.find(card);
        if (it != g_tp_step_active.end() && --it->second <= 0) g_tp_step_active.erase(it);
    }
}

TpCardPause::TpCardPause(const std::vector<int>& c) {
    if (t_tp_step_lock_depth > 0) {
        RAD_ERR("card gate: TpCardPause entered while holding TpStepLock on the same thread; "
                "skipping pause to avoid self-deadlock");
        return;
    }
    if (t_tp_card_pause_depth > 0) {
        /* Same-thread nesting (e.g. Engine::start() -> load_weights() -> copy_table()): outer
         * pause already holds the active card gates; do not re-enter the non-recursive FIFO
         * ticket lock on the same thread. */
        ++t_tp_card_pause_depth;
        entered = true;
        nested = true;
        return;
    }
    /* Pause every active card, every card with an in-flight TpStepLock (e.g. unpark/refill on
     * parked cards removed from g_card_active), and every card explicitly named in `c`, because
     * dev_settle_maps() and pinned host alloc/free modify KFD page tables and flush TLBs across
     * cards. Always acquired in strictly ascending card order to match TpStepLock. */
    std::vector<int> targets;
    {
        std::lock_guard<std::mutex> lk(g_tp_mu);
        targets = all_active_cards_locked();
        for (const auto& [card, cnt] : g_tp_step_active)
            if (cnt > 0) targets.push_back(card);
        targets.insert(targets.end(), c.begin(), c.end());
        targets = sorted_unique_cards(targets);
        for (int card : targets) {
            ++g_tp_pause[card];
            cards.push_back(card);
            auto& p = g_tp_card_gate[card];
            if (!p) p = std::make_unique<CardGate>();
            gates.push_back(p.get());
        }
    }
    for (CardGate* g : gates) g->lock();
    ++t_tp_card_pause_depth;
    entered = true;
}

TpCardPause::~TpCardPause() {
    if (entered) --t_tp_card_pause_depth;
    if (nested) return;
    for (size_t i = gates.size(); i-- > 0;) gates[i]->unlock();
    gates.clear();
    if (cards.empty()) return;
    std::lock_guard<std::mutex> lk(g_tp_mu);
    for (int card : cards) {
        auto it = g_tp_pause.find(card);
        if (it != g_tp_pause.end() && it->second > 0) --it->second;
    }
}

int run_with_card_pause(const std::vector<int>& cards, const std::function<int()>& fn) {
    TpCardPause pause(cards);
    return fn ? fn() : RAD_OK;
}

int run_with_all_cards_pause(const std::function<int()>& fn) {
    TpCardPause pause({});
    return fn ? fn() : RAD_OK;
}

int run_with_step_lock(const std::vector<int>& cards, const std::function<int()>& fn) {
    TpStepLock lock(cards, true);
    return fn ? fn() : RAD_OK;
}

/* The operator's RADIANCE_* names, captured at construction for the diagnostics report. */
Engine::Engine(Config cfg)
    : cfg_(std::move(cfg)), owner_(g_next_owner.fetch_add(1)),
      env_set_(diag::env_names(environ, "RADIANCE_")) {}

/* Every rank's compute stream, the mover's transfer stream and the KV tiers' copy stream,
 * synchronised. A tier copy reads the KV pool long after the step that issued it, and nothing on
 * the compute stream waits for it, so memory leaving the card must wait for it here: a gather over
 * a range just unbacked is a GPU memory fault. The compute stream goes first because the copy is
 * ordered after it. */
int Engine::drain_streams() {
    drain_export_pump();
    drain_p2p_snaps();
    const int device = dev_current();
    int status = RAD_OK;
    for (auto& rank : ranks_) {
        auto check = [&](int rc, const char* stream) {
            if (rc >= 0) return;
            RAD_ERR("memory handoff: rank %d %s did not drain: %s (%s)", rank->index,
                    stream, rad_strerror(rc), rad_dev_last_error());
            if (status >= 0) status = rc;
        };
        /* First: under RADIANCE_MOVER_SHARE=dma the compute stream then waits for the mover's DMA
         * copies, which no stream carries, so its sync covers them. */
        check(rank->mover.drain_dma(), "mover DMA copies");
        if (RadStream stream = rank->ctx.stream()) check(rank->ctx.quiesce(), "compute streams");
        if (RadStream stream = rank->mover.transfer_stream()) check(rad_stream_sync(stream), "expert transfer stream");
        check(rank->tierx.quiesce(), "KV transfer stream");
    }
    if (d2h_stream_owned_ && d2h_stream_ && !ranks_.empty() && ranks_[0]) {
        if (rad_dev_set(ranks_[0]->device) < 0) {
            RAD_ERR("memory handoff: rank 0 d2h stream device switch failed");
            if (status >= 0) status = RAD_E_DEVICE;
        } else {
            const int rc = rad_stream_sync(d2h_stream_);
            if (rc < 0) {
                RAD_ERR("memory handoff: rank 0 d2h stream did not drain: %s (%s)",
                        rad_strerror(rc), rad_dev_last_error());
                if (status >= 0) status = rc;
            }
        }
    }
    if (map_fence_pending_.load(std::memory_order_acquire)) {
        const int rc = dev_settle_maps();
        if (rc >= 0) map_fence_pending_.store(false, std::memory_order_release);
        else if (status >= 0) status = rc;
    }
    if (device >= 0 && rad_dev_set(device) < 0 && status >= 0) status = RAD_E_DEVICE;
    memory_fence_status_.store(status, std::memory_order_release);
    return status;
}

int Engine::drain_tier_streams() {
    const int device = dev_current();
    int status = RAD_OK;
    for (auto& rank : ranks_) {
        const int rc = rank->tierx.quiesce();
        if (rc < 0) {
            RAD_ERR("KV ownership handoff: rank %d transfer did not drain: %s", rank->index,
                    rad_strerror(rc));
            if (status >= 0) status = rc;
        }
    }
    if (device >= 0 && rad_dev_set(device) < 0 && status >= 0) status = RAD_E_DEVICE;
    if (status < 0) memory_fence_status_.store(status, std::memory_order_release);
    return status;
}

int Engine::drain_restore_events() {
    const int device = dev_current();
    int status = RAD_OK;
    for (auto& rank : ranks_) {
        const int rc = rank->tierx.quiesce_restore();
        if (rc < 0) {
            RAD_ERR("KV handoff restore: rank %d restore event did not complete: %s", rank->index,
                    rad_strerror(rc));
            if (status >= 0) status = rc;
        }
    }
    if (device >= 0 && rad_dev_set(device) < 0 && status >= 0) status = RAD_E_DEVICE;
    if (status < 0) memory_fence_status_.store(status, std::memory_order_release);
    return status;
}

int Engine::report_tier_jobs(std::vector<TierJob>& jobs, const std::vector<char>& ok,
                             uint64_t now) {
    /* A failed restore may have written a follower's shard even when the leader failed first.
     * Shared block IDs cannot be recycled until every rank's transfer has stopped. */
    bool failed = ok.size() < jobs.size();
    for (char good : ok) failed = failed || !good;
    if (failed) RAD_TRY(drain_tier_streams());
    return ranks_[0]->tierx.report_pass(jobs, ok, now);
}

int Engine::prepare_unload() {
    if (!producers_stopped()) return RAD_E_STATE;
    return drain_streams();
}

int Engine::retry_memory_fence() {
    if (producers_stopped()) return prepare_unload();
    /* A parked loop sleeps in hold_point and cannot service a quiet callback. Refuse
     * promptly; unload can retry after an explicit producer shutdown. */
    if (parked_.load(std::memory_order_acquire)) return RAD_E_STATE;
    if (stopping_.load(std::memory_order_acquire) || !serving_.load(std::memory_order_acquire))
        return RAD_E_STATE;
    return run_quiet([] { return RAD_OK; });
}

int Engine::release_deferred_quietly() {
    RAD_TRY(drain_streams());
    sched_.release_deferred();
    return RAD_OK;
}

std::vector<int> Engine::rank_devices() const {
    std::vector<int> cards;
    cards.reserve(ranks_.size());
    for (auto& r : ranks_) cards.push_back(r->device);
    return cards;
}

/* The step loop's rest point for a park: idle, nothing issued that still runs. The streams are
 * drained before the loop answers, so the fleet may page the memory out at once. */
void Engine::hold_point(StallWatch* watch) {
    if (!hold_req_.load(std::memory_order_acquire)) return;
    if (hold_status_.load(std::memory_order_acquire) < 0) return;
    const int status = drain_streams();
    if (status < 0) {
        hold_status_.store(status, std::memory_order_release);
        hold_cv_.notify_all();
        return;
    }
    const std::vector<int> tp_cards = rank_devices();
    tp_gate_remove(tp_cards);
    hold_ack_.store(true, std::memory_order_release);
    /* Wake any run_quiet() caller so it does not wait for the duration of the park. */
    {
        std::lock_guard<std::mutex> qlk(quiet_mu_);
    }
    quiet_cv_.notify_all();
    /* A park lasts as long as the fleet keeps the model off its cards. The loop sleeps until the
     * hold clears or the engine stops, waking once a second besides to mark the step watch, so a
     * model parked for minutes is not reported as a step that stopped (and is not woken a thousand
     * times a second to look). */
    {
        std::unique_lock<std::mutex> lk(hold_mu_);
        while (hold_req_.load(std::memory_order_acquire) && !stopping_.load(std::memory_order_acquire)) {
            hold_cv_.wait_for(lk, std::chrono::seconds(1));
            if (watch) watch->progress();
        }
        lk.unlock();
        tp_gate_add(tp_cards);
    }
    hold_ack_.store(false, std::memory_order_release);
}

void Engine::hold_release() {
    {
        std::lock_guard<std::mutex> lk(hold_mu_);
        hold_req_.store(false, std::memory_order_release);
    }
    hold_cv_.notify_all();
}

void Engine::wake_hold() {
    { std::lock_guard<std::mutex> lk(hold_mu_); }
    hold_cv_.notify_all();
}

int Engine::park(int64_t drain_ms, const PageOut& req, PageResult* got, std::string* why) {
    using clk = std::chrono::steady_clock;
    const auto secs = [](clk::time_point a, clk::time_point b) {
        return std::chrono::duration<double>(b - a).count();
    };
    const auto t0 = clk::now();
    auto page_out = [&] {
        TpCardPause pause(rank_devices());
        PageOut r = req;
        r.discard_elastic = true;
        return dev_page_out(owner_, r, got);
    };
    /* Already parked: more of it leaves. */
    if (parked_.load()) {
        EngineScope es(owner_, cfg_.served_model_name.c_str());
        const int rc = page_out();
        got->out_s = secs(t0, clk::now());
        if (rc < 0) {
            *why = std::string("paging out failed: ") + rad_dev_last_error();
            return rc;
        }
        return RAD_OK;
    }
    if (!VMem::supported()) {
        *why = "the card has no virtual memory manager, so nothing can leave it at the same address";
        return RAD_E_UNSUPPORTED;
    }
    SrvPin srv_pin = pin_srv();
    if (!front_ || !srv_pin) {
        *why = "the engine is not serving behind a front";
        return RAD_E_STATE;
    }
    server::Server* const srv = srv_pin.srv;
    const std::string& name = cfg_.served_model_name;
    auto reattach = [&] {
        if (!srv_is_closing() && !stop_requested_.load(std::memory_order_acquire) &&
            !front_->stopping() && loop_status_.load(std::memory_order_acquire) >= 0)
            front_->attach(name, front_aliases_copy(), srv);
    };
    if (!front_->detach(name, (int)std::min<int64_t>(drain_ms, INT32_MAX))) {
        RAD_WARN("model %s: responses still open after %lld ms; ending them to park",
                 name.c_str(), (long long)drain_ms);
        srv->end_streams(true);
        const bool gone = front_->detach(name, 60000);
        srv->end_streams(false);
        if (!gone) {
            *why = "responses still held a minute after they were ended";
            reattach();
            return RAD_E_STATE;
        }
    }
    hold_status_.store(RAD_OK, std::memory_order_release);
    hold_req_.store(true, std::memory_order_release);
    sched_.wake();
    for (int i = 0; i < 60000 && !hold_ack_.load(std::memory_order_acquire); ++i) {
        if (loop_status_.load(std::memory_order_acquire) < 0 ||
            hold_status_.load(std::memory_order_acquire) < 0 ||
            stop_requested_.load(std::memory_order_acquire) ||
            front_->stopping() || srv_is_closing()) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    if (!hold_ack_.load(std::memory_order_acquire)) {
        hold_release();
        reattach();
        const int status = hold_status_.load(std::memory_order_acquire);
        *why = status < 0 ? "the device streams did not drain; memory remains resident"
                          : "the step loop did not come to rest";
        return status < 0 ? status : RAD_E_STATE;
    }
    const auto t1 = clk::now();
    EngineScope es(owner_, name.c_str());
    /* What need not be copied: the expert slab once its units are back at their host copies
     * (the heat engine fills it again after the restore), the KV cache once its index is reset
     * (nothing runs, so no block is live), and the activation arena above its fixed region:
     * transients live within one step, and the loop rests between steps. A unit still in a slot
     * the arena lent keeps the arena copied. */
    /* Reclaim can itself submit copies. Any failure aborts the handoff before paging or
     * discarding memory, and leaves the engine owned and charged for a fenced retry. */
    auto refuse = [&](int status, const char* operation) {
        memory_fence_status_.store(status, std::memory_order_release);
        (void)xflex_settle();
        *why = std::string(operation) + "; memory remains owned";
        hold_release();
        reattach();
        return status;
    };
    std::vector<std::pair<const void*, int64_t>> spare;
    for (auto& r : ranks_) {
        if (rad_dev_set(r->device) < 0) return refuse(RAD_E_DEVICE, "selecting the park device failed");
        if (r->mover.flex_capacity() > 0) {
            for (int lender : {Mover::kLendKV, Mover::kLendArena, Mover::kLendFleet})
                if (const int rc = r->mover.reclaim(lender, 0, &r->heat); rc < 0)
                    return refuse(rc, "recalling expert slots failed");
        }
        /* A prompt chunk cut here left the next chunk's first layers staged in the arena's top,
         * which is discarded below. */
        r->stager.forget_ring();
        if (r->heat.enabled())
            if (const int rc = r->mover.drop_slab(&r->heat, &spare); rc < 0)
                return refuse(rc, "emptying the expert slab failed");
        const int64_t fixed = r->program.arena_fixed_bytes, top = r->ctx.arena_bytes();
        if (r->ctx.arena_base() && top > fixed && r->mover.loan_held(Mover::kLendArena) == 0)
            spare.push_back({ (const char*)r->ctx.arena_base() + fixed, top - fixed });
    }
    if (const int rc = drain_streams(); rc < 0) return refuse(rc, "post-recall device fence failed");
    int unback_rc = RAD_OK;
    const char* unback_op = nullptr;
    {
        TpCardPause pause(rank_devices());
        for (auto& r : ranks_) {
            if (rad_dev_set(r->device) < 0) {
                unback_rc = RAD_E_DEVICE;
                unback_op = "selecting the park device failed";
                break;
            }
            if (r->mover.loan_held(Mover::kLendFleet) == 0) {
                if (const int rc = r->mover.set_loan(Mover::kLendFleet, 0); rc < 0) {
                    unback_rc = rc;
                    unback_op = "withdrawing the expert loan failed";
                    break;
                }
                if (const int rc = r->xflex.decommit(0, r->xflex.size()); rc < 0) {
                    unback_rc = rc;
                    unback_op = "unbacking the expert loan failed";
                    break;
                }
            }
        }
        if (unback_rc >= 0 && !spare.empty()) dev_page_discard(owner_, spare);
    }
    if (unback_rc < 0) return refuse(unback_rc, unback_op);
    xflex_restore_.clear();
    (void)xflex_settle();
    if (cfg_.prefix_cache) {
        if (pump_ && !ranks_.empty() && ranks_[0]->tierx.enabled() &&
            rad_dev_set(ranks_[0]->device) >= 0) {
            const auto lk = sched_.hold();
            while ((!pump_->copy.empty() || ranks_[0]->tiers.writeback_waiting()) && flush_copies()) {}
        }
        (void)sched_.drop_vram_prefix_cache();
    } else enc_cache_.clear();
    clear_vision_cache();
    {
        std::string merge_err;
        if (const int mrc = merge_before_park(&merge_err); mrc < 0)
            return refuse(mrc, ("restoring merged LoRA base weights failed: " + merge_err).c_str());
    }
    const auto t2 = clk::now();
    const int rc = page_out();
    got->quiet_s = secs(t0, t1);
    got->slab_s = secs(t1, t2);
    got->out_s = secs(t2, clk::now());
    if (rc < 0) {
        /* Whatever left comes back, and the model serves as before. */
        *why = std::string("paging out failed: ") + rad_dev_last_error();
        if (page_back_in(nullptr) < 0)
            fatal("model %s: paging rollback failed; refusing to resume with missing weights or backing",
                  name.c_str());
        hold_release();
        reattach();
        return rc;
    }
    parked_.store(true, std::memory_order_release);
    return RAD_OK;
}

int64_t Engine::flex_bytes() const {
    const int64_t x = xflex_bytes_.load(std::memory_order_acquire);
    if (ranks_.empty() || !ranks_[0]->kv.flex()) return x;
    return x + std::max<int64_t>(ranks_[0]->pools.kv().committed() - flex_floor_bytes_, 0);
}

int64_t Engine::flex_release(int64_t bytes, bool preempt, int64_t wait_ms, bool kv) {
    if (bytes <= 0 || ranks_.empty() || parked_.load()) return 0;
    const bool has_kv = kv && ranks_[0]->kv.flex();
    if (!has_kv && xflex_bytes_.load() <= 0) return 0;
    std::unique_lock<std::mutex> lk(flex_mu_);
    if (flex_pending_.load(std::memory_order_acquire)) return RAD_E_STATE;
    flex_want_ = bytes;
    flex_preempt_ = preempt;
    flex_kv_ = has_kv;
    /* One owner holds this handoff until completion or timeout. A service that was waiting
     * on the mutex must recheck pending before touching this or a subsequent request. */
    flex_got_ = 0;
    flex_done_ = false;
    flex_status_ = RAD_OK;
    flex_pending_.store(true, std::memory_order_release);
    flex_cv_.wait_for(lk, std::chrono::milliseconds(wait_ms), [&] {
        return flex_done_ || stopping_.load(std::memory_order_acquire);
    });
    flex_pending_.store(false, std::memory_order_release);
    return flex_done_ && flex_status_ < 0 ? flex_status_ : std::max<int64_t>(flex_got_, 0);
}

/* On the step loop's thread, between steps with nothing issued ahead: the expert slab's fleet loan
 * first, then (unless only the experts' flex was asked for) the cache's free top, the prefix
 * cache and, with `flex_preempt_`, the running requests, until `flex_want_` bytes can go; then the
 * mark moves on every rank and the stripes above it are unbacked. */
void Engine::flex_service() {
    if (!flex_pending_.load(std::memory_order_acquire)) return;
    std::lock_guard<std::mutex> lk(flex_mu_);
    if (!flex_pending_.load(std::memory_order_acquire) || flex_done_) return;
    flex_status_ = drain_streams();
    if (flex_status_ < 0) {
        flex_done_ = true;
        flex_cv_.notify_all();
        return;
    }
    /* The experts' loan first: giving it back is an address change for each unit in it. */
    int64_t xgot = 0;
    {
        TpCardPause pause(rank_devices());
        xgot = xflex_give(flex_want_);
    }
    if (xgot < 0) {
        flex_status_ = (int)xgot;
        memory_fence_status_.store(flex_status_, std::memory_order_release);
        flex_done_ = true;
        flex_cv_.notify_all();
        return;
    }
    if (xgot >= flex_want_ || !flex_kv_) {
        flex_got_ = xgot;
        flex_done_ = true;
        flex_cv_.notify_all();
        return;
    }
    KVManager& k0 = ranks_[0]->kv;
    const int64_t tb = std::max<int64_t>(k0.flex_token_bytes(), 1);
    const int64_t want = (flex_want_ - xgot + tb - 1) / tb;
    const int64_t floor_loan = k0.flex_floor_loan();
    const int64_t cur = sched_.locked([&] { return k0.loan_tokens(); });
    /* spare_tokens() counts from the top of the carve, and a flex carve's top is the unbacked
     * reservation: what is free below the live mark is that less the loan. Never below the floor
     * the claim pays for. */
    auto room_locked = [&] {
        return std::max<int64_t>(std::min(k0.spare_tokens() - cur, floor_loan - cur), 0);
    };
    auto room = [&] { return sched_.locked(room_locked); };
    int64_t spare = room();
    /* What the floor lets go however empty the cache is. Past that, evicting or preempting costs
     * conversations and frees nothing the fleet can have. */
    const int64_t goal = std::min(want, std::max<int64_t>(floor_loan - cur, 0));
    if (spare < goal && cfg_.prefix_cache) {
        (void)sched_.evict_prefix_until([&] { return room_locked() >= goal; });
        spare = room();
    }
    if (spare < goal && flex_preempt_) {
        const int n = sched_.preempt_until([&] { return room_locked() >= goal; });
        if (sched_.has_deferred()) sched_.release_deferred();
        if (n > 0)
            RAD_INFO("flex: %d running request(s) go back to the queue so a higher-priority model "
                     "takes the cache", n);
        spare = room();
    }
    const int64_t take = std::min(goal, spare);
    const int64_t before = ranks_[0]->pools.kv().committed();
    if (take > 0 && sched_.locked([&] { return k0.set_loan(cur + take); }) == RAD_OK) {
        for (size_t i = 1; i < ranks_.size(); ++i) (void)ranks_[i]->kv.set_loan(cur + take);
        TpCardPause pause(rank_devices());
        for (auto& r : ranks_) {
            (void)rad_dev_set(r->device);
            if (const int rc = r->kv.flex_unback_above(cur + take); rc < 0)
                RAD_WARN("flex: rank %d could not unback its cache above the new mark: %s (%s)",
                         r->index, rad_strerror(rc), rad_dev_last_error());
        }
        (void)rad_dev_set(ranks_[0]->device);
    }
    flex_got_ = xgot + std::max<int64_t>(before - ranks_[0]->pools.kv().committed(), 0);
    RAD_INFO("flex: asked for %s, the cache could give %lld of %lld tokens, gave back %s",
             humanb(flex_want_).c_str(), (long long)take, (long long)want, humanb(flex_got_).c_str());
    flex_done_ = true;
    flex_cv_.notify_all();
}

/* The slab's backed bytes a card after a recall, the most any rank still has backed; also clears
 * what the slab asks the fleet for. */
int64_t Engine::xflex_settle() {
    int64_t left = 0;
    for (auto& r : ranks_) left = std::max(left, r->xflex.committed());
    xflex_bytes_.store(left, std::memory_order_release);
    xflex_want_.store(0, std::memory_order_release);
    return left;
}

/* On the step loop, every stream drained: the slab's units in the fleet's slots past the new loan
 * go back to their host copies (Mover::reclaim), and the granules they leave are unbacked. The
 * bytes given back on each card. The slab does not grow again for five seconds, so the model that
 * asked for the room gets it first. */
int64_t Engine::xflex_give(int64_t bytes) {
    const int64_t current = xflex_bytes_.load(std::memory_order_acquire);
    if (bytes <= 0 || current <= 0) return 0;
    const int64_t granule = std::max<int64_t>(VMem::granularity(), 1);
    const int64_t amount = bytes >= current ? current : align_up(bytes, granule);
    const int64_t target = std::max<int64_t>(current - amount, 0);
    std::vector<int64_t> keep(ranks_.size()), offer(ranks_.size());
    int64_t previous_usable = current;
    /* Physical backing can differ after a failed grow. A recall may reduce, never increase,
     * each rank's published capacity. Any still-held units remain physically backed. */
    for (size_t index = 0; index < ranks_.size(); ++index) {
        auto& rank = *ranks_[index];
        if (rad_dev_set(rank.device) < 0) return RAD_E_DEVICE;
        const int64_t suffix = rank.xflex.committed_suffix();
        const int64_t usable = std::min(rank.mover.loan_offered(Mover::kLendFleet), suffix);
        previous_usable = std::min(previous_usable, usable);
        offer[index] = std::min(target, usable);
        if (rank.mover.flex_capacity() > 0) {
            const int status = rank.mover.reclaim(Mover::kLendFleet, offer[index], &rank.heat);
            if (status < 0) return status;
        }
        const int64_t held = align_up(rank.mover.loan_held(Mover::kLendFleet), granule);
        if (held > suffix) return RAD_E_STATE;
        keep[index] = std::max(offer[index], held);
    }
    for (size_t index = 0; index < ranks_.size(); ++index)
        RAD_TRY(ranks_[index]->mover.set_loan(Mover::kLendFleet, offer[index]));
    int status = RAD_OK;
    for (size_t index = 0; index < ranks_.size(); ++index) {
        auto& rank = *ranks_[index];
        int rc = rad_dev_set(rank.device);
        if (rc >= 0) rc = rank.xflex.decommit(0, std::max<int64_t>(rank.xflex.size() - keep[index], 0));
        if (rc < 0) {
            RAD_WARN("expert flex: rank %d backing recall failed: %s (%s)", rank.index,
                     rad_strerror(rc), rad_dev_last_error());
            if (status >= 0) status = rc;
        }
    }
    (void)rad_dev_set(ranks_[0]->device);
    const int64_t remaining = xflex_settle();
    xflex_retry_ns_ = rad_mono_ns() + 5000000000ull;
    if (status < 0) return status;
    const int64_t released = std::max<int64_t>(current - remaining, 0);
    if (released > 0) xflex_restore_.recalled(previous_usable, *std::min_element(offer.begin(), offer.end()));
    if (released > 0)
        RAD_INFO("expert flex: the slab gave back %s a card, keeps %s", humanb(released).c_str(),
                 humanb(remaining).c_str());
    return released;
}

/* Full suffix commits are idempotent. In particular, a previous partial TP operation may have
 * left fewer pages on one rank than the fleet's conservative maximum reports. Never skip those
 * pages just because another rank still has them. A failed grow keeps its partial backing
 * charged and its old loans unchanged; rolling back the whole range could unmap live experts. */
int Engine::xflex_grow_to(int64_t bytes, ExpertMemoryOps& memory, const std::vector<int>& cards) {
    if (bytes <= 0 || memory.rank_count() != ranks_.size()) return RAD_E_INVAL;
    int64_t missing = 0;
    for (size_t rank = 0; rank < ranks_.size(); ++rank) {
        const VMem& range = memory.memory(rank);
        if (bytes > range.size()) return RAD_E_INVAL;
        missing = std::max(missing, bytes - range.committed_bytes(range.size() - bytes, bytes));
    }
    const bool granted = missing > 0;
    if (granted && !broker_->flex_grow(cards, missing)) return RAD_E_FULL;
    struct Reservation {
        VramBroker* broker;
        ~Reservation() { if (broker) broker->flex_done(); }
    } reservation{granted ? broker_ : nullptr};
    TpCardPause pause(cards);
    for (size_t rank = 0; rank < ranks_.size(); ++rank) {
        int status = memory.select(rank);
        if (status >= 0) {
            VMem& range = memory.memory(rank);
            status = memory.commit(rank, range.size() - bytes, bytes);
        }
        if (status < 0) {
            if (const int fence = memory.settle(); fence < 0) {
                map_fence_pending_.store(true, std::memory_order_release);
                memory_fence_status_.store(fence, std::memory_order_release);
            }
            xflex_settle();
            return status;
        }
    }
    /* A previous commit may have mapped its pages but failed the translation-settle step.
     * Even an entirely idempotent retry must complete that fence before exposing the pages. */
    const int settled = memory.settle();
    if (settled < 0) {
        map_fence_pending_.store(true, std::memory_order_release);
        memory_fence_status_.store(settled, std::memory_order_release);
        xflex_settle();
        return settled;
    }
    if (map_fence_pending_.load(std::memory_order_acquire) && drain_streams() < 0)
        return memory_fence_status();
    for (size_t rank = 0; rank < ranks_.size(); ++rank) {
        const VMem& range = memory.memory(rank);
        if (!range.is_committed(range.size() - bytes, bytes)) {
            xflex_settle();
            return RAD_E_STATE;
        }
    }
    for (auto& rank : ranks_) {
        if (rank->mover.loan_offered(Mover::kLendFleet) < bytes)
            RAD_TRY(rank->mover.set_loan(Mover::kLendFleet, bytes));
    }
    xflex_settle();
    return RAD_OK;
}

/* Every tenth of a second on the step loop. While recently busy, or restoring backing a
 * peer's recall removed, the slab grows a GiB at a time into memory the fleet says no model
 * holds. Idle restoration stops at its previous watermark and never advertises eviction demand.
 * The slab grows
 * again only once the units fill what it already has, leaving no more than the turnover slots and
 * half a step empty (an empty slot is VRAM nothing uses). A refusal is remembered, so the fleet
 * can make room for it (expert_flex_wanted), and asked again a second later; a backing that fails
 * waits five seconds. */
void Engine::xflex_tick(bool busy, const std::vector<int>& cards) {
    if (xflex_cap_ <= 0 || !broker_) return;
    const uint64_t now = rad_mono_ns();
    if (busy) xflex_busy_ns_ = now;
    if (now - xflex_ns_ < 100000000ull) return;
    xflex_ns_ = now;
    const int64_t cur = xflex_bytes_.load(std::memory_order_acquire);
    // Physical charge is the maximum across ranks. Only a settled suffix offered on
    // every rank is usable, and can satisfy an idle restoration watermark.
    int64_t usable = map_fence_pending_.load(std::memory_order_acquire) ? 0 : cur;
    for (const auto& rank : ranks_)
        usable = std::min({usable, rank->xflex.committed_suffix(),
                           rank->mover.loan_offered(Mover::kLendFleet)});
    const bool idle_restore = now - xflex_busy_ns_ > 5000000000ull;
    const int64_t restore_limit = xflex_restore_.limit(usable, xflex_cap_);
    const int64_t limit = idle_restore ? restore_limit : xflex_cap_;
    if (idle_restore) xflex_want_.store(0, std::memory_order_release);
    if (usable >= limit) {
        xflex_want_.store(0, std::memory_order_release);
        return;
    }
    if (now < xflex_retry_ns_ || (idle_restore && !xflex_restore_.ready(now))) return;
    const Mover& m0 = ranks_[0]->mover;
    const int64_t g = std::max<int64_t>(VMem::granularity(), 1);
    int64_t step = std::min<int64_t>(((int64_t)1 << 30) / g * g, limit - usable);
    if (usable == cur) {
        const int64_t spare = m0.flex_offered_bytes() - m0.flex_used_bytes() - m0.turnover_bytes();
        if (spare > step / 2) return;
        /* Fit the tail of the tightest card without remapping for every spare page. Only
         * size ordinary growth here: a repair can need fewer pages than its loan delta.
         * Room is a hint; flex_grow still reserves the exact bytes across all ranks. */
        const int64_t chunk = align_up(int64_t{128} << 20, g);
        if (step > chunk) {
            const int64_t room = broker_->flex_room(cards);
            if (room < step) {
                step = room / chunk * chunk;
                if (step > 0 && spare > step / 2) return;
            }
        }
    }
    struct RankMemory final : ExpertMemoryOps {
        std::vector<std::unique_ptr<Rank>>& ranks;
        explicit RankMemory(std::vector<std::unique_ptr<Rank>>& r) : ranks(r) {}
        size_t rank_count() const override { return ranks.size(); }
        VMem& memory(size_t rank) override { return ranks[rank]->xflex; }
        int select(size_t rank) override { return rad_dev_set(ranks[rank]->device); }
    } memory(ranks_);
    const int64_t to = usable + step;
    const int status = step > 0 ? xflex_grow_to(to, memory, cards) : RAD_E_FULL;
    (void)rad_dev_set(ranks_[0]->device);
    if (status < 0) {
        if (status == RAD_E_FULL) {
            xflex_want_.store(xflex_restore_.refused(now, idle_restore, xflex_cap_ - usable),
                              std::memory_order_release);
            if (!idle_restore) xflex_retry_ns_ = now + 1000000000ull;
        } else {
            xflex_want_.store(0, std::memory_order_release);
            xflex_retry_ns_ = now + 5000000000ull;
            RAD_WARN("expert flex: growing to %s a card failed: %s (%s)",
                     humanb(to).c_str(), rad_strerror(status), rad_dev_last_error());
        }
        return;
    }
    xflex_want_.store(0, std::memory_order_release);
    (void)xflex_restore_.limit(to, xflex_cap_);
    if (idle_restore && to >= restore_limit)
        RAD_INFO("expert flex: restored previous %s of backing a card while idle; "
                 "cached expert fill continues", humanb(to).c_str());
    if (to >= xflex_cap_ || cur == 0)
        RAD_INFO("expert flex: the slab grows into memory no model holds: %s a card of up to %s",
                 humanb(to).c_str(), humanb(xflex_cap_).c_str());
}

/* What the fleet could still grow the cache by, for admission, every tenth of a second. */
void Engine::flex_room_tick(uint64_t now_ns) {
    if (!broker_ || ranks_.empty() || !ranks_[0]->kv.flex()) return;
    if (now_ns - flex_room_ns_ < 100000000ull) return;
    flex_room_ns_ = now_ns;
    const int64_t tb = std::max<int64_t>(ranks_[0]->kv.flex_token_bytes(), 1);
    ranks_[0]->kv.set_flex_room(broker_->flex_room(rank_devices()) / tb);
}

int64_t Engine::release_host_spare() {
    if (!parked_.load() || ck_released_.load() || !ck_store_.enabled() || ck_store_.used_slots() > 0) return 0;
    EngineScope es(owner_, cfg_.served_model_name.c_str());
    ck_slot_   = ck_store_.slot_bytes();
    ck_cap_    = ck_store_.cap_bytes();
    ck_slots_  = ck_store_.capacity();
    ck_pinned_ = ck_store_.pinned_bytes();
    {
        TpCardPause pause(rank_devices());
        ck_store_.close();
    }
    ck_released_.store(true, std::memory_order_release);
    return ck_pinned_;
}

int Engine::repin_host_spare(std::string* why) {
    if (!ck_released_.load()) return RAD_OK;
    const bool force_buffered = cfg_.checkpoint_io == "buffered";
    int rc = RAD_OK;
    {
        TpCardPause pause(rank_devices());
        rc = cfg_.checkpoint_dir.empty()
                 ? ck_store_.open(ck_slot_, ck_cap_)
                 : ck_store_.open_disk(cfg_.checkpoint_dir.c_str(), ck_slot_, ck_slots_,
                                       (int)cfg_.checkpoint_staging_slots,
                                       /*allow_buffered=*/true, force_buffered);
    }
    if (rc != RAD_OK) {
        *why = cfg_.checkpoint_dir.empty()
                   ? "the checkpoint slots' " + humanb(ck_pinned_) +
                         " of pinned host memory could not be pinned again: " + rad_strerror(rc)
                   : "the disk checkpoint store in " + cfg_.checkpoint_dir + " (" +
                         humanb(ck_pinned_) + " pinned staging) could not be reopened: " +
                         rad_strerror(rc);
        return rc;
    }
    ck_released_.store(false, std::memory_order_release);
    return RAD_OK;
}

int Engine::unpark(std::string* why) { return unpark_with(why, nullptr); }

int Engine::page_back_in(int64_t* left) {
    std::vector<PageSpan> refill;
    {
        TpCardPause pause(rank_devices());
        if (const int rc = dev_page_in_begin(owner_, left, &refill); rc < 0) return rc;
    }
    /* Hold the card gate across all active cards while refill_weights() pins host staging buffers
     * and issues async GPU copy blits, so neither its KFD host-pin lock/unlock nor its GPU copy
     * stream collides with a co-resident model's active compute kernels. */
    int frc = RAD_OK;
    {
        std::vector<int> hold_cards = rank_devices();
        {
            std::lock_guard<std::mutex> lk(g_tp_mu);
            const std::vector<int> active = all_active_cards_locked();
            hold_cards.insert(hold_cards.end(), active.begin(), active.end());
        }
        TpStepLock gpu_active(hold_cards, true);
        frc = refill_weights(refill, "restore", [this] { return dev_page_in_cleared(owner_); });
    }
    int erc = RAD_OK;
    std::string elastic_why;
    int irc = RAD_OK;
    {
        TpCardPause pause(rank_devices());
        /* Drain in-flight page-in copies and swap their mappings BEFORE committing elastic VMem
         * ranges and settling page tables on the same cards. */
        irc = dev_page_in_end(owner_);
        if (frc >= 0 && irc >= 0) {
            erc = dev_page_in_elastic(owner_);
            if (erc < 0) {
                const char* w = rad_dev_last_error();
                elastic_why = w && *w ? w : rad_strerror(erc);
            }
        }
    }
    if (frc < 0) {
        device_set_error("the weights paged back empty could not be read from the container again (%s)",
                         rad_strerror(frc));
        return frc;
    }
    if (irc < 0) return irc;
    if (erc < 0) {
        device_set_error("the KV cache and expert ranges could not be backed again: %s",
                         elastic_why.c_str());
        return erc;
    }
    /* The elastic KV pool was discarded on park and re-backed with fresh, uninitialised pages.
     * Re-initialise the kvstream residency maps and control counters carved out of it on every
     * rank (as configure_kv does at bring-up) and reset stream_prev_ so cumulative counter deltas
     * start from zero again. */
    const int prev_dev = dev_current();
    for (auto& r : ranks_) {
        if (r->kv.stream_cost().groups <= 0) continue;
        if (rad_dev_set(r->device) < 0) {
            (void)rad_dev_set(prev_dev);
            device_set_error("selecting rank %d device for kvstream restore failed", r->index);
            return RAD_E_DEVICE;
        }
        if (const int krc = kvstream_fill(r->kv); krc < 0) {
            (void)rad_dev_set(prev_dev);
            device_set_error("kvstream maps on rank %d could not be re-initialised after restore: %s",
                             r->index, rad_strerror(krc));
            return krc;
        }
    }
    (void)rad_dev_set(prev_dev);
    stream_prev_.clear();
    return RAD_OK;
}

int Engine::unpark_live(std::string* why, int64_t* left) {
    *left = 0;
    return unpark_with(why, left);
}

/* unpark() with `left` null, unpark_live() otherwise: the memory comes back (whole, or live with
 * `left` bytes still in host memory), the step loop leaves its rest, and the front routes to the
 * model again. */
int Engine::unpark_with(std::string* why, int64_t* left) {
    if (!parked_.load()) return RAD_OK;
    EngineScope es(owner_, cfg_.served_model_name.c_str());
    /* The snapshot store is pinned again beside the page-in (q27's 4 GiB takes 0.2-0.3 s), not
     * before it: neither waits on the other, and the step loop stays at rest until both are done.
     * On a failure of either the fleet unloads the model, so the order of the two is free. */
    std::string pin_why;
    int pin_rc = RAD_OK;
    std::thread pin;
    if (ck_released_.load())
        pin = std::thread([&] {
            EngineScope pes(owner_, cfg_.served_model_name.c_str());
            pin_rc = repin_host_spare(&pin_why);
        });
    const int prc = page_back_in(left);
    if (pin.joinable()) pin.join();
    if (prc < 0) {
        *why = std::string("paging in failed: ") + rad_dev_last_error();
        return prc;
    }
    if (pin_rc < 0) {
        *why = pin_why;
        return pin_rc;
    }
    parked_.store(false, std::memory_order_release);
    hold_release();
    while (hold_ack_.load(std::memory_order_acquire) && !stopping_.load())
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    if (SrvPin srv_pin = pin_srv()) {
        if (!stop_requested_.load(std::memory_order_acquire) && !front_->stopping() &&
            loop_status_.load(std::memory_order_acquire) >= 0)
            front_->attach(cfg_.served_model_name, front_aliases_copy(), srv_pin.srv);
    }
    return RAD_OK;
}

int Engine::run_quiet(const std::function<int()>& fn) {
    std::lock_guard<std::mutex> caller(quiet_call_mu_);
    std::unique_lock<std::mutex> lk(quiet_mu_);
    quiet_fn_ = &fn;
    quiet_done_ = false;
    quiet_pending_.store(true, std::memory_order_release);
    sched_.wake();
    /* Polled for a stop: the step loop may end without passing a step boundary again,
     * or park into hold_point() where quiet_service() does not run. */
    while (!quiet_cv_.wait_for(lk, std::chrono::milliseconds(50), [&] {
        return quiet_done_ || stopping_.load(std::memory_order_acquire) ||
               hold_ack_.load(std::memory_order_acquire) ||
               parked_.load(std::memory_order_acquire);
    })) {}
    quiet_pending_.store(false, std::memory_order_release);
    quiet_fn_ = nullptr;
    return quiet_done_ ? quiet_rc_ : RAD_E_STATE;
}

/* On the step loop's thread, with nothing issued ahead: every rank's streams drained (the compute
 * stream and the mover's, as for a park), then run_quiet's function. */
void Engine::quiet_service() {
    if (!quiet_pending_.load(std::memory_order_acquire)) return;
    std::lock_guard<std::mutex> lk(quiet_mu_);
    if (quiet_done_ || !quiet_fn_) return;
    const int dev = dev_current();
    quiet_rc_ = drain_streams();
    if (quiet_rc_ >= 0) {
        for (auto& rk : ranks_) rk->mover.flush_invalidations();
        TpCardPause pause(rank_devices());
        quiet_rc_ = (*quiet_fn_)();
    }
    (void)rad_dev_set(dev);
    quiet_done_ = true;
    quiet_cv_.notify_all();
}

int32_t* Engine::Readback::reserve(int64_t count) {
    if (count <= n) return p;
    if (p) rad_dev_free(p, RAD_MEM_HOST_PINNED);
    p = static_cast<int32_t*>(rad_dev_alloc(count * (int64_t)sizeof(int32_t), RAD_MEM_HOST_PINNED));
    n = p ? count : 0;
    return p;
}

void Engine::Readback::reset() {
    if (p) {
        rad_dev_free(p, RAD_MEM_HOST_PINNED);
        p = nullptr;
        n = 0;
    }
}

Engine::Readback::~Readback() {
    reset();
}

static void destroy_dev_events(const std::vector<RadEvent>& ev, const std::vector<int>& dev) {
    const int prev = dev_current();
    bool switched = false;
    for (size_t i = 0; i < ev.size(); ++i) {
        if (!ev[i]) continue;
        if (i < dev.size() && dev[i] >= 0) { (void)rad_dev_set(dev[i]); switched = true; }
        rad_event_destroy(ev[i]);
    }
    if (switched && prev >= 0) (void)rad_dev_set(prev);
}

int sync_dev_events(const std::vector<RadEvent>& ev, const std::vector<int>& dev) {
    const int prev = dev_current();
    bool switched = false;
    int st = RAD_OK;
    for (size_t i = 0; i < ev.size(); ++i) {
        if (!ev[i]) continue;
        if (i < dev.size() && dev[i] >= 0) { (void)rad_dev_set(dev[i]); switched = true; }
        const int es = rad_event_sync(ev[i]);
        if (es < 0 && st >= 0) st = es;
    }
    if (switched && prev >= 0) (void)rad_dev_set(prev);
    return st;
}

Engine::ExportEvents::~ExportEvents() { destroy_dev_events(ev, dev); }

Engine::P2PSnapPending::~P2PSnapPending() { destroy_dev_events(d2h_ev, d2h_dev); }

void Engine::poll_p2p_snaps_locked() {
    if (p2p_snap_pending_.empty()) return;
    const int prev = dev_current();
    bool switched = false;
    for (auto it = p2p_snap_pending_.begin(); it != p2p_snap_pending_.end(); ) {
        bool all_done = true;
        bool err = false;
        for (size_t i = 0; i < it->second.d2h_ev.size(); ++i) {
            if (!it->second.d2h_ev[i]) continue;
            if (i < it->second.d2h_dev.size() && it->second.d2h_dev[i] >= 0) {
                (void)rad_dev_set(it->second.d2h_dev[i]);
                switched = true;
            }
            const int q = rad_event_query(it->second.d2h_ev[i]);
            if (q == 0) { all_done = false; break; }
            if (q < 0) { err = true; break; }
        }
        if (err) {
            /* Fence all ranks before deciding whether either the destination ck_store_ slot or
             * the source P2P snapshot slot is safe to recycle. */
            const bool fenced = sync_dev_events(it->second.d2h_ev, it->second.d2h_dev) >= 0 &&
                                drain_tier_streams() >= 0;
            RAD_ERR("handoff: P2P snapshot D2H persistence failed on checkpoint slot %d; retiring "
                    "slot%s", it->first, fenced ? "" : " (keeping slot and parcel pinned)");
            if (!ranks_.empty()) ranks_[0]->prefix.retire_ckpt_slot(it->first, fenced);
            if (!fenced && it->second.parcel) {
                std::lock_guard<std::mutex> qlk(export_q_mu_);
                parcel_kept_.push_back(it->second.parcel);
            }
            it = p2p_snap_pending_.erase(it);
        } else if (all_done) {
            it = p2p_snap_pending_.erase(it);
        } else {
            ++it;
        }
    }
    if (switched && prev >= 0) (void)rad_dev_set(prev);
}

int Engine::fence_p2p_snap_locked(int32_t ck_slot) {
    auto it = p2p_snap_pending_.find(ck_slot);
    if (it == p2p_snap_pending_.end()) return RAD_OK;
    const int st = sync_dev_events(it->second.d2h_ev, it->second.d2h_dev);
    if (st < 0) {
        if (it->second.parcel) {
            std::lock_guard<std::mutex> qlk(export_q_mu_);
            parcel_kept_.push_back(it->second.parcel);
        }
        p2p_snap_pending_.erase(it);
        return st;
    }
    p2p_snap_pending_.erase(it);
    return RAD_OK;
}

void Engine::drain_p2p_snaps() {
    std::unordered_map<int32_t, P2PSnapPending> pending;
    {
        const auto lk = sched_.hold();
        pending.swap(p2p_snap_pending_);
    }
    for (auto& kv : pending) (void)sync_dev_events(kv.second.d2h_ev, kv.second.d2h_dev);
}

Engine::~Engine() {
    /* An on-demand prefix-cache save writes pinned host-tier and checkpoint slots outside the
     * scheduler lock (save_prefix_cache): wait for it before any arena is closed. */
    { std::lock_guard<std::mutex> save_lk(prefix_save_mu_); }
    export_pump_stop();
    if (p2p_stream_sink_) p2p_stream_sink_->close();
    {
        std::lock_guard<std::mutex> lk(p2p_peers_mu_);
        for (auto& pr : p2p_arena_wakes_)
            if (auto a = pr.first.lock()) a->remove_wake(pr.second);
        p2p_arena_wakes_.clear();
    }
    /* A destructor cannot retain ownership for a retry. Do not unwind through allocations
     * the device might still use: the established device-fault policy is a process restart. */
    if (!producers_stopped() || drain_streams() < 0)
        fatal("model %s: refusing to free memory after a failed device fence; exiting for restart",
              cfg_.served_model_name.c_str());
    export_ev_pool_.clear();
    depth_log_stats("final");
    /* The control vector's per-rank direction copies. Uploaded at declare, outside any arena, so
     * nothing else frees them; each rank's copy is freed with that rank's device bound, since the
     * allocator is per device. */
    for (const auto& r : ranks_) {
        if (!r || (size_t) r->index >= cvec_views_.size()) continue;
        if (rad_dev_set(r->device) < 0) continue;
        const float* d = cvec_views_[(size_t) r->index].dir;
        if (d) {
            rad_dev_free((void*) d, RAD_MEM_DEVICE);
            cvec_views_[(size_t) r->index].dir = nullptr;
        }
        if ((size_t) r->index < cast_devs_.size() && cast_devs_[(size_t) r->index].base)
            control_vector_free_cast(&cast_devs_[(size_t) r->index]);
    }
    if (softshield_tap_dev_ && !ranks_.empty() && ranks_[0] &&
        rad_dev_set(ranks_[0]->device) >= 0) {
        rad_dev_free(softshield_tap_dev_, RAD_MEM_DEVICE);
        softshield_tap_dev_ = nullptr;
    }
    npack_rt_.clear();
#ifdef RAD_OMNI_ONLY
    if (omni_kb_load_fut_.valid()) {
        try { (void)omni_kb_load_fut_.get(); } catch (...) {}
    }
    sched_.clear_coproc_runtime();
    coproc_rt_.clear();
    coproc_tok_.reset();
    state_edit_fini();
#endif
    cvec_views_.clear();
    cast_devs_.clear();
    softshield_scales_host_.clear();
    merge_release();
    /* --profile-ops prints its final table here, the last point where the program still holds
     * the op table the rows name. */
    if (cfg_.profile_ops) for (auto& r : ranks_) r->ctx.dump_profile();
    if (!ranks_.empty() && ranks_[0]) (void)rad_dev_set(ranks_[0]->device);
    if (stream_ctl_p_) { rad_dev_free(stream_ctl_p_, RAD_MEM_HOST_PINNED); stream_ctl_p_ = nullptr; }
    if (cast_pid_scores_h_) { rad_dev_free(cast_pid_scores_h_, RAD_MEM_HOST_PINNED); cast_pid_scores_h_ = nullptr; }
    if (cast_pid_state_h_)  { rad_dev_free(cast_pid_state_h_,  RAD_MEM_HOST_PINNED); cast_pid_state_h_  = nullptr; }
    if (softshield_tap_h_)  { rad_dev_free(softshield_tap_h_,  RAD_MEM_HOST_PINNED); softshield_tap_h_  = nullptr; }
    for (float* p : kld_host_) if (p) rad_dev_free(p, RAD_MEM_HOST_PINNED);
    kld_host_.clear();
    if (pooled_host_) { rad_dev_free(pooled_host_, RAD_MEM_HOST_PINNED); pooled_host_ = nullptr; }
    readback_.reset();
    enc_readback_.reset();
    for (auto& r : ranks_) if (r->score_host) rad_dev_free(r->score_host, RAD_MEM_HOST_PINNED);
    for (auto& r : ranks_) if (r->think_exit_h) {
        rad_dev_free(r->think_exit_h, RAD_MEM_HOST_PINNED);
        r->think_exit_h = nullptr;
        r->think_exit_cap = 0;
    }
#ifdef RAD_OMNI_ONLY
    for (auto& r : ranks_) {
        if (ranks_.size() > 1) (void)rad_dev_set(r->device);
        for (int s = 0; s < 2; ++s) {
            if (r->head_screen_extra_ev[s]) {
                rad_event_destroy(r->head_screen_extra_ev[s]);
                r->head_screen_extra_ev[s] = nullptr;
            }
            r->head_screen_extra_armed[s] = false;
        }
        if (r->head_screen_extra_h) {
            rad_dev_free(r->head_screen_extra_h, RAD_MEM_HOST_PINNED);
            r->head_screen_extra_h = nullptr;
            r->head_screen_extra_cap = 0;
        }
    }
    if (!ranks_.empty() && ranks_[0]) (void)rad_dev_set(ranks_[0]->device);
#endif
    /* The tiering summary, here for the same reason, and only for a dynamic plan. Its per-layer
     * residency histogram shows whether the global ranking starved a layer, which a hit rate
     * cannot. */
    for (auto& r : ranks_) {
        if (!r->heat.enabled()) continue;
        LogRank lr(r->index);
        RAD_INFO("%s", r->heat.report().c_str());
        RAD_INFO("  routing evidence: %llu layer-histograms credited, %llu layer-sweeps found "
                 "nothing new, %llu dropped by a ring shallower than the run-ahead",
                 (unsigned long long)r->heat_credited, (unsigned long long)r->heat_idle,
                 (unsigned long long)r->ctx.route_dropped());
        RAD_INFO("%s", r->mover.report().c_str());
    }
    /* Drain the transfer streams before the contexts. Ctx::shutdown drains the compute streams
     * and frees the arena, but the mover's stream also copies into the arena (the prefill
     * stager's ring, lent slab slots) and would otherwise drain only later, with the mover. A fill
     * landing in a freed arena is a GPU memory fault. */
    if (d2h_stream_owned_ && d2h_stream_) {
        if (!ranks_.empty() && ranks_[0]) (void)rad_dev_set(ranks_[0]->device);
        (void)rad_stream_sync(d2h_stream_);
    }
    for (auto& r : ranks_) {
        (void)r->mover.drain_dma();
        if (RadStream s = r->mover.transfer_stream()) (void)rad_stream_sync(s);
        r->tierx.quiesce();
    }
    /* Pause co-resident GPU steps while tearing down streams, pinned pools, and VMem mappings so
     * KFD never sends REMOVE_QUEUE mid-kernel on another model. Skip when this Engine owns no
     * device or pinned resources (e.g. Engine::prompt_server() temporary tokenizer-only build). */
    const std::vector<int> teardown_cards = rank_devices();
    const bool owns_dev_resources = !ranks_.empty() || !card_copies_.empty() ||
                                    ck_store_.enabled() || cards_claimed_ ||
                                    step_end_ != nullptr || tok_end_ != nullptr ||
                                    d2h_stream_ != nullptr;
    {
        std::optional<TpCardPause> pause;
        if (owns_dev_resources) pause.emplace(teardown_cards);
        /* The step batch's staging, events and media buffers (BatchBuilder), freed BEFORE ctx.shutdown()
         * destroys the rank streams that BatchBuilder::free_media() may sync, and while the ranks' KV
         * managers the scheduler releases sequences into still exist. */
        sched_.fini();
        /* Drain and close the checkpoint store before destroying rank streams/contexts so any
         * in-flight disk writes and RadEvents complete cleanly while the device layer is alive. */
        ck_store_.close();
        for (auto& r : ranks_) {
            /* Shared (RADIANCE_MOVER_SHARE), the mover's stream is the one ctx.shutdown destroys, and
             * its DMA copies may still reach the arena it frees. */
            if (r->mover.detach_compute() < 0)
                fatal("rank %d: refusing to free memory after the mover's copies did not drain: %s",
                      r->index, rad_dev_last_error());
            r->ctx.shutdown();
        }
        if (cards_claimed_) {
            const std::vector<int> cards = rank_devices();
            (void)rad_dev_cards_claim(cards.data(), (int)cards.size(), 0);
            cards_claimed_ = false;
        }
        /* The streamed groups' host mirrors are pinned outside every pool; freed after the contexts,
         * since a pass reads them. Safe after a failed bring-up. */
        for (auto& r : ranks_) r->kv.free_stream(rad_device_allocator());
        step_state_fini();
        ranks_.clear();
        for (TableCopy& c : table_copies_) table_copy_free(&c);
        table_copies_.clear();
        for (TableCopy& c : table_files_) ::munmap(c.base, c.bytes);
        table_files_.clear();
        for (void* p : card_copies_) rad_dev_free(p, RAD_MEM_HOST_MAPPED);
        card_copies_.clear();
    }
    for (TableShare& t : table_shares_) table_share_close(&t);
    table_shares_.clear();
    if (reg_) reg_->close();
    if (slot_base_ >= 0) rad_engine_release(plugins_.arch_plugin, slot_base_, cfg_.tp);
}

/* ================================================================== 7. serve */
/* The step loop, where every component meets. Threading per spec §1: HTTP threads feed a request
 * queue, one scheduler thread produces one step, and one thread per tensor-parallel rank owns one
 * device.
 *
 * The batch is shared by pointer and the handoff is a barrier (rank_barrier.h), entered twice per
 * step: to release the ranks against the batch, and to join them before the sampler's answer is
 * read. The scheduler thread takes part, so the width is tp + 1.
 */

int Engine::declare_sampler(int rank, RadBuilder* b, int64_t logits_width, bool sizing) {
    Rank& r = *ranks_[(size_t)rank];
    /* A sizing declare uses a throwaway sampler: the chain must be in the Program so the buffer
     * list matches, but the rank's sampler keeps the real declare's handles. */
    Sampler scratch;
    Sampler& smp = sizing ? scratch : r.sampler;
    rad_buf scratch_tok = 0;
    rad_buf& tok = sizing ? scratch_tok : r.tok_buf;

    SamplerConfig sc{};
    sc.n_vocab       = meta_.n_vocab;
    /* This rank's vocabulary width, from the declared logits buffer (see rad_tools_declare).
     * meta_.n_vocab is the whole model's on every rank. */
    sc.n_vocab_local = logits_width > 0 ? logits_width : meta_.n_vocab;
    /* This rank's first vocabulary row, which the width cannot tell. The rule restates
     * arch/common/rad_arch.h's shard_begin rather than passing through the ABI, and is checked
     * against the declared width, so a plugin that shards differently is refused at startup
     * instead of sampling with the wrong ids. */
    sc.vocab_off = 0;
    if (sc.n_vocab_local < sc.n_vocab) {
        /* rad_arch.h vocab_per_rank: the even share when tp divides the vocabulary, otherwise
         * ceil(n / tp) rounded up to a 128-row block so a block-scaled head can be cut there; the
         * last rank is short. */
        const int64_t ceil_per = (sc.n_vocab + cfg_.tp - 1) / cfg_.tp;
        const int64_t per = (sc.n_vocab % cfg_.tp == 0) ? sc.n_vocab / cfg_.tp
                                                        : (ceil_per + 127) / 128 * 128;
        sc.vocab_off = per * rank;
        const int64_t want = std::min<int64_t>(per, sc.n_vocab - sc.vocab_off);
        if (sc.vocab_off >= sc.n_vocab || want != sc.n_vocab_local) {
            RAD_ERR("rank %d declared %lld logits columns of a %lld-token vocabulary at --tp %d; "
                    "the contiguous equal split this sampler assumes wants %lld. The plugin and "
                    "core/engine.cpp disagree about which rows this rank owns.",
                    rank, (long long)sc.n_vocab_local, (long long)sc.n_vocab, cfg_.tp,
                    (long long)want);
            return RAD_E_INVAL;
        }
    }
    const int64_t slot_seqs = cfg_.effective_slot_seqs();
    sc.max_seqs      = slot_seqs;
    sc.max_spec      = cfg_.n_spec;
    /* The real step bound, not the sizing declare's level: the sampler's planes must be the same
     * buffers in every declare of the program (plan_level compares them), and a step can sample
     * no more rows than the real bound lets it carry tokens. */
    sc.max_tok       = cfg_.max_tok;
    sc.rank          = rank;
    sc.world_size    = cfg_.tp;
    sc.draft_coupling = cfg_.draft_coupling;
    sc.draft_verify_block = cfg_.draft_verify_block;
    sc.draft_verify_traversal = cfg_.draft_verify_traversal;
    if (mguard_.loaded()) {
        sc.multilingual_guard           = true;
        sc.multilingual_guard_top_k     = mguard_cfg_.top_k;
        sc.multilingual_guard_d_model   = mguard_.d_model();
        sc.multilingual_guard_n_groups  = mguard_.n_groups();
        sc.multilingual_guard_n_classes = mguard_.n_classes();
        static_cast<Builder*>(b)->set_keep_logits_hidden(true);
    }
    if (loop_breaker_mode_ != LoopBreakerMode::Off) {
        sc.logit_bias_per_row = (int64_t)LoopBreakerSeqState::kMaxBiasesPerRow;
    }
    RAD_TRY(smp.declare(b, sc));

    /* Where the chain writes the sampled ids. The engine declares it because rad-kbench drives the
     * same chain against its own buffer. PERSIST, since the step loop copies it back after the
     * step, when a transient's storage may belong to another buffer. One id per sampler row,
     * capped as the rows are (SamplerConfig::max_tok). */
    RadBufDecl d{};
    d.dtype    = RAD_I32;
    d.rank     = 1;
    d.shape[0] = slot_seqs * (cfg_.n_spec > 0 ? cfg_.n_spec + 1 : 1);
    if (cfg_.max_tok > 0)
        d.shape[0] = std::min<int64_t>(d.shape[0], std::max<int64_t>(cfg_.max_tok, slot_seqs));
    d.kind     = RAD_BUF_PERSIST;
    tok = rad_decl_buffer(b, "sampler.tokens", &d);
    return tok ? RAD_OK : RAD_E_STATE;
}

/* ------------------------------------------------------------------ the tiering seam
 *
 * The heat engine dispatches per step, not per layer: the mover relocates only between steps
 * (Ctx::run_step syncs the residency table once at its top), so a mid-step table edit would be
 * seen by some issues and not others.
 *
 * It runs once per step, after the step's forward pass is queued:
 *
 *   - After, so it runs under the pass instead of in front of it (ahead of a draft pass the
 *     device is idle). Its changes cannot reach the pass just issued: table edits apply at the
 *     next run_step, and a freed slot is quarantined behind an event recorded after this pass.
 *   - On the trunk pass only, since a swap rarely clears the hysteresis between passes of one
 *     step and each call ranks the whole movable set. Draft-pass histograms accumulate in the
 *     step's bank and are credited next step, weighted by pass count.
 *   - `begin_dispatch` only retires; the issue call below is the other half. Retiring without
 *     issuing stalls the mover (mover.h).
 *   - It credits the previous step's histograms, whose copies land asynchronously while that step
 *     runs (spec §5.5); `histogram_ready` says which have landed.
 *
 * On long prefill chunks the host runs many steps ahead of the card, so most histograms have not
 * landed and are skipped (about 2% credited with 2048-token chunks, nearly all at decode shapes).
 * The counters report this, and the link panel's expert-streaming share reads near zero for the
 * same reason.
 *
 * `heat_seen` prevents crediting a bank twice: a bank keeps its counts until the next report, so a
 * step where a layer did not route (a drafter pass) would re-credit the stale plane.
 */
/* Every landed histogram of a step before `before_step`, oldest first per layer, into
 * `r.heat_rows`; nothing is credited yet. */
void Engine::find_histograms(Rank& r, int before_step) {
    const int n_layer = r.ctx.n_route_layers();
    if ((int)r.heat_seen.size() != n_layer) r.heat_seen.assign((size_t)n_layer, -1);
    /* Find all histograms first, then credit them in order. Each is a card-written row in host
     * memory (every line a cache miss), and one credit is too little work to hide the next fetch.
     * Prefetching two rows ahead keeps 32 lines in flight, about what one core sustains. */
    int8_t landed[kRouteBanks];
    std::memset(landed, -1, sizeof landed);
    std::vector<Rank::HeatRow>& rows = r.heat_rows;
    rows.clear();
    for (int l = 0; l < n_layer; ++l) {
        /* Drain every landed histogram for the layer. The host runs this once per issued step,
         * possibly far ahead of the card, so several may have landed since the last visit, and the
         * newest is often still in flight. */
        int seen = r.heat_seen[(size_t)l];
        bool any = false;
        for (;;) {
            const int bank = r.ctx.next_histogram(l, seen, before_step, landed);
            if (bank < 0) break;
            const int32_t* h = r.ctx.last_histogram(l, bank);
            if (!h) break;
            rows.push_back({l, bank, h});
            seen = r.ctx.last_histogram_step(l, bank);
            any = true;
        }
        if (!any) ++r.heat_idle;
    }
}

/* --expert-stats: one found histogram into the rank's tally (place/xstats.h), from the same row
 * the heat engine reads. The caller holds the tally. */
static void xstats_credit(XsTally* xs, Ctx& ctx, int layer, int bank, const int32_t* h) {
    const RadRouting* rt = ctx.last_routing(layer);
    const int64_t n = rt ? std::min<int64_t>(rt->n_expert, ctx.route_n_expert()) : 0;
    xs->credit(layer, ctx.last_histogram_step(layer, bank), h, n,
               ctx.last_histogram_reports(layer, bank), rt ? rt->top_k : 0);
}

/* The drain alone, for the tally, where the heat engine is off or the engine is stopping
 * (`before_step` INT_MAX once the streams are drained). */
void Engine::xstats_drain(Rank& r, XsTally* xs, int before_step) {
    find_histograms(r, before_step);
    std::lock_guard<std::mutex> lk(xs->mutex());
    for (const Rank::HeatRow& hr : r.heat_rows) {
        xstats_credit(xs, r.ctx, hr.layer, hr.bank, hr.h);
        r.heat_seen[(size_t)hr.layer] = r.ctx.last_histogram_step(hr.layer, hr.bank);
        r.ctx.mark_credited(hr.layer, hr.bank);
        ++r.heat_credited;
    }
    xs->note_dropped(r.ctx.route_dropped());
}

void Engine::tiering_dispatch(Rank& r, int step) {
    XsTally* const xs = xstats_ ? xstats_->tally(r.index) : nullptr;
    if (!r.heat.enabled()) {
        if (xs) xstats_drain(r, xs, step);
        return;
    }

    r.mover.begin_dispatch(step, &r.heat);

    find_histograms(r, step);
    std::vector<Rank::HeatRow>& rows = r.heat_rows;
    const int32_t n_ex = (int32_t)r.ctx.route_n_expert();
    constexpr size_t kAhead = 2;
    std::unique_lock<std::mutex> xl;
    if (xs) xl = std::unique_lock<std::mutex>(xs->mutex());
    for (size_t i = 0; i < rows.size() && i < kAhead; ++i) r.heat.prefetch(rows[i].h, n_ex);
    for (size_t i = 0; i < rows.size(); ++i) {
        if (i + kAhead < rows.size()) r.heat.prefetch(rows[i + kAhead].h, n_ex);
        const Rank::HeatRow& hr = rows[i];
        /* A bank can hold several passes (a draft head reports once per pass into one bank), so
         * weight it by the report count, or the layer's experts are underpriced and drained. */
        const int reps = r.ctx.last_histogram_reports(hr.layer, hr.bank);
        const bool pf = r.ctx.last_histogram_prefill(hr.layer, hr.bank);
        r.heat.observe(hr.layer, hr.h, n_ex, reps > 1 ? (float)reps : 1.0f, pf);
        /* The row is in cache now. */
        if (xs) xstats_credit(xs, r.ctx, hr.layer, hr.bank, hr.h);
        r.heat_seen[(size_t)hr.layer] = r.ctx.last_histogram_step(hr.layer, hr.bank);
        r.ctx.mark_credited(hr.layer, hr.bank);
        ++r.heat_credited;
    }
    if (xs) {
        xs->note_dropped(r.ctx.route_dropped());
        xl.unlock();
    }

    /* Swaps go behind every trunk pass, one the prefill stager armed included, so the residency
     * follows a long prompt's routing as it does when nothing is staged. They share the transfer
     * stream with the stager's copies, but each promotion is a unit the stager no longer copies
     * in later passes, so long prompts stay flat while follow-up turns on the cached context hit
     * VRAM more and run faster.
     *
     * Fill after the swaps: swaps are the policy's decisions, fills only use spare memory, and a
     * fill must not take a move record the next swap needs. The turnover slots stay free behind
     * a staged pass as behind any other, since its swaps use them. */
    /* Optional rate-limit of heat sweep + balance during steady decode (RADIANCE_TIER_THROTTLE=1
     * = v2.6.0 every-2-steps; 0 = Omni every-step). Default 1; toggleable for Section 5 A/B. */
    static const bool tier_throttle = [] {
        const char* e = std::getenv("RADIANCE_TIER_THROTTLE");
        return !e || std::atoi(e) != 0;
    }();
    if (!tier_throttle || !rows.empty() || (step & 1) == 0) {
        if (!tier_throttle || (step & 1) == 0) {
            std::vector<Swap> swaps;
            if (r.heat.step(&swaps) < 0) return;
            /* What the turnover slots follow (MoverConfig::turnover_adaptive). */
            r.mover.swap_demand((int64_t)swaps.size());
            for (const Swap& s : swaps) {
                /* Contract: every proposed unit is busy until `issue` takes it or `abandon`
                 * returns it; a dropped proposal stays busy forever. */
                if (r.mover.issue(s, &r.heat) < 0) r.heat.abandon(s);
            }
        }
        (void)r.mover.balance(&r.heat);
    }
}

/* ------------------------------------------------------------------ --expert-stats
 *
 * Which model-wide expert each index of each rank's histogram is (place/xstats.h, XsMap): index e
 * is the rank's unit with group expert e, and the container's directory entry for that unit's
 * weight names the expert in the model's numbering. A checkpoint served directly has no such entry
 * and the map falls back to rank order. */
int Engine::xstats_open() {
    if (cfg_.expert_stats.empty()) return RAD_OK;
    const int n_layer = ranks_[0]->ctx.n_route_layers();
    if (n_layer <= 0) {
        RAD_WARN("--expert-stats: '%s' routes no experts; there is nothing to count and %s is not "
                 "written", meta_.name ? meta_.name : "the model", cfg_.expert_stats.c_str());
        return RAD_OK;
    }
    constexpr int32_t kUnset = INT32_MIN, kClash = -3;
    std::vector<std::vector<std::vector<int32_t>>> ids(ranks_.size());
    for (size_t ri = 0; ri < ranks_.size(); ++ri) {
        const Program& P = ranks_[ri]->program;
        auto& layers = ids[ri];
        layers.assign((size_t)n_layer, {});
        for (size_t w = 1; w < P.weights.size(); ++w) {
            const WeightInfo& wi = P.weights[w];
            const int32_t l = wi.decl.group.layer, e = wi.decl.group.expert;
            if (l < 0 || l >= n_layer || e < 0) continue;
            std::vector<int32_t>& row = layers[(size_t)l];
            if ((size_t)e >= row.size()) row.resize((size_t)e + 1, kUnset);
            const RadFileEntry* fe = file_ ? file_->find(wi.source) : nullptr;
            const int32_t g = fe && fe->layer == l && fe->expert >= 0 ? fe->expert : -1;
            int32_t& at = row[(size_t)e];
            /* Every weight of one unit must name the same expert. */
            at = at == kUnset ? g : at == g ? at : kClash;
        }
        for (auto& row : layers)
            for (int32_t& v : row) if (v == kUnset || v < 0) v = -1;
    }
    std::vector<int32_t> n_model((size_t)n_layer, 0);
    for (int l = 0; l < n_layer && l < meta_.n_layers; ++l) n_model[(size_t)l] = (int32_t)meta_.n_expert;
    XsMap map;
    RAD_TRY(xs_map_build(ids, n_model, (int32_t)meta_.n_layers, &map));

    XsSnapshot info;
    info.model = meta_.name ? meta_.name : "";
    info.arch = meta_.arch_id ? meta_.arch_id : "";
    info.container = cfg_.model;
    xstats_ = std::make_unique<ExpertStats>();
    if (const int st = xstats_->init(cfg_.expert_stats, map, std::move(info)); st < 0) {
        RAD_ERR("--expert-stats: cannot write %s", cfg_.expert_stats.c_str());
        xstats_.reset();
        return st;
    }
    std::map<std::string, int> how;
    int32_t mx = 0;
    for (int l = 0; l < n_layer; ++l) {
        if (map.n_expert[(size_t)l] <= 0) continue;
        ++how[map.how[(size_t)l]];
        mx = std::max(mx, map.n_expert[(size_t)l]);
    }
    std::string hs;
    for (const auto& [k, v] : how) hs += fmt("%s%d by %s", hs.empty() ? "" : ", ", v, k.c_str());
    int counting = 0;
    for (size_t ri = 0; ri < ranks_.size(); ++ri) counting += xstats_->tally((int)ri) != nullptr;
    RAD_INFO("expert stats: %d routed layers (up to %d experts; ids %s), counted on %d of %d "
             "rank%s, written to %s every 30 s and at shutdown",
             n_layer, (int)mx, hs.c_str(), counting, cfg_.tp, cfg_.tp == 1 ? "" : "s",
             cfg_.expert_stats.c_str());
    xstats_->start();
    return RAD_OK;
}

void Engine::xstats_close() {
    if (!xstats_) return;
    xstats_->stop();
    /* The banks of the last steps are still in the ring: drain each counting rank's stream, then
     * credit them. Not after a step-loop error, where a stream may never drain. */
    if (loop_status_.load(std::memory_order_acquire) >= 0) {
        for (auto& r : ranks_) {
            XsTally* xs = xstats_->tally(r->index);
            if (!xs) continue;
            if (rad_dev_set(r->device) < 0 || rad_stream_sync(r->ctx.stream()) < 0) continue;
            xstats_drain(*r, xs, INT_MAX);
        }
        if (ranks_.size() > 1) (void)rad_dev_set(ranks_[0]->device);
    }
    (void)xstats_->write(true);
}

/* ------------------------------------------------------------------ the rank thread */
void Engine::rank_loop(int index) {
    Rank& r = *ranks_[(size_t)index];
    if (r.ctx.bind_thread() < 0) {
        RAD_ERR("rank %d: could not bind its device", index);
        step_status_.store(RAD_E_DEVICE, std::memory_order_release);
    }

    for (;;) {
        barrier_->arrive_and_wait();                    /* released against this step's batch */
        if (ranks_stopping_.load(std::memory_order_acquire)) break;

        const RadBatch* b = step_batch_.load(std::memory_order_acquire);
        if (b) {
            const int what = issue_what_.load(std::memory_order_acquire);
            if (what == kIssueModelRank0 && index != 0) {
                /* Rank-0-only replicated encoder pass: peer TP ranks skip encoder execution. */
                barrier_->arrive_and_wait();
                continue;
            }
            const bool model_only = (what == kIssueModel || what == kIssueModelRank0);
            /* This rank's view of the step, pointing at this card's staging. Its upload was issued
             * on this rank's stream, so no cross-rank fence is needed. */
            const RadBatch* mine = gen_ ? gen_->batch_for(index) : sched_.batch_for(index);
            if (!mine) {
                RAD_ERR("rank %d: the builder has no batch for this rank", index);
                step_status_.store(RAD_E_STATE, std::memory_order_release);
                if (b->draft_pass == 0 && b->n_out > 0 && !model_only &&
                    mguard_.loaded() && !score_only_ && !embedding_)
                    abort_multilingual_guard_tp(RAD_E_STATE);
                barrier_->arrive_and_wait();
                continue;
            }
            b = mine;
            /* --expert-stats files each pass's step kind for the drain, which reads it a step or
             * more later. An encoder pass is not a step of the token stream. */
            if (xstats_ && what != kIssueSampler && b->enc == 0)
                if (XsTally* xs = xstats_->tally(index)) xs->issued(*b);
            if (what != kIssueSampler)
                r.ctx.set_out_ids_identity(!gen_ && !mguard_.loaded() &&
                                           r.program.logits_hidden_buf == RAD_NULL_HANDLE &&
                                           sched_.out_ids_identity(b) ? 1 : 0);
            int s = what == kIssueSampler ? RAD_OK : r.ctx.run_step(b);
            if (s < 0) {
                RAD_ERR("rank %d step %d: %s", index, b->step, r.ctx.step_error());
                step_status_.store(s, std::memory_order_release);
                if (b->draft_pass == 0 && b->n_out > 0 && !model_only &&
                    mguard_.loaded() && !score_only_ && !embedding_)
                    abort_multilingual_guard_tp(s);
            } else if (b->n_out > 0 && !model_only) {
                /* Wait for the scheduler's sampler staging, which runs while the device executes
                 * the forward pass enqueued above, so the wait is hidden behind device work. */
                int bst = RAD_OK;
                {
                    std::unique_lock<std::mutex> lk(build_mu_);
                    build_cv_.wait(lk, [this] { return build_ready_; });
                    bst = build_status_;
                }
                /* The sampler chain goes on the same stream behind the model with no host sync
                 * (spec §13). */
                if (bst >= 0) {
                    /* The scored rows first: the sampler may rewrite a row in place. */
                    if (b->draft_pass == 0 && !score_rows_.empty()) s = issue_scored_rows(r);
                    /* Opt-in HATS v3 Zero-KL Gated Rank-2 Margin Multilingual Guard (0 overhead when off). */
                    if (s >= 0 && b->draft_pass == 0 && mguard_.loaded() && !score_only_)
                        s = issue_multilingual_guard(r, b);
                    else if (s < 0 && b->draft_pass == 0 && mguard_.loaded() && !score_only_)
                        abort_multilingual_guard_tp(s);
                    /* Stage-2 zero-KV </think> sampler logit bias + opt-in CPU loop-breaker
                     * sparse logit bias (empty when disabled -> 0 overhead, 0 B extra VRAM). */
                    if (s >= 0 && b->draft_pass == 0 &&
                        (!think_exit_rows_.empty() || !loop_breaker_rows_.empty()))
                        s = issue_think_exit_rows(r);
                    if (s >= 0) s = r.sampler.run(&r.ctx, r.program.logits_buf, r.tok_buf);
                    if (s < 0) {
                        RAD_ERR("rank %d step %d: sampler: %s", index, b->step, rad_strerror(s));
                        step_status_.store(s, std::memory_order_release);
                    }
                } else if (b->draft_pass == 0 && mguard_.loaded() && !score_only_ && !embedding_) {
                    abort_multilingual_guard_tp(bst);
                }
            }
            /* Behind the pass, once a step: see tiering_dispatch. */
            if (s >= 0 && b->draft_pass == 0 && !model_only) tiering_dispatch(r, b->step);

        }
        barrier_->arrive_and_wait();                    /* joined; the scheduler may read */
    }
}

/* ------------------------------------------------------------------ the scheduler thread */
int Engine::prepare_release(const RadBatch* b, bool rank0_only, bool ahead) {
#ifndef RAD_OMNI_ONLY
    (void)ahead;
#endif
    /* The arena level, recalling lent arena memory if this step needs it. Every rank thread is
     * parked, so the level can change and a recall can drain both streams. */
    if (const int as = arena_step(b, rank0_only); as < 0) return as;
    /* A rank-0-only encoder pass touches no KV cache and no peer cards (and only holds rank 0's
     * TpStepLock), so follower KV sync and kvstream range binding are skipped until the next
     * token step. */
    if (rank0_only && b && b->enc != 0) {
#ifdef RAD_OMNI_ONLY
        for (auto& rk : ranks_) rk->ctx.set_head_screen_step(false, false);
#endif
        return RAD_OK;
    }
    /* Grow the followers' pools to match rank 0's before the step's block table is used:
     * admission grew rank 0's cache and the new ids are already in the table. Done here, not on
     * the 100 ms arbiter tick, because the step is about to run; safe because every rank thread is
     * parked. */
    for (size_t i = 1; i < ranks_.size(); ++i) {
        if (rad_dev_set(ranks_[i]->device) < 0) continue;
        if (ranks_[i]->kv.follow(ranks_[0]->kv) < 0)
            step_status_.store(RAD_E_NOMEM, std::memory_order_release);
    }
    if (ranks_.size() > 1) (void)rad_dev_set(ranks_[0]->device);
    /* The stage's ranges for every rank (kvstream/stage.h, "Volume"): the blocks the step's own
     * tables name. Rank 0's allocator hands out the block ids every rank uses, and the ranks are
     * parked, so no allocation races the read. */
    kvstream_step_runs(ranks_[0]->kv, b, sched_.step_seqs(b), &stage_runs_,
                       sched_.step_seq_ctx(b), &stage_copy_runs_);
    kvstream_bound_live(&ranks_[0]->ctx, stage_runs_, &stage_copy_runs_);
    for (size_t i = 1; i < ranks_.size(); ++i) {
        bool differ = false;
        for (size_t g = 0; g < stage_runs_.size(); ++g) {
            const RadKVStream* s0 = ranks_[0]->kv.stream_view((int)g);
            const RadKVStream* si = ranks_[i]->kv.stream_view((int)g);
            if (s0 && si && s0->block_bytes > 0 && si->block_bytes > 0 &&
                si->block_bytes != s0->block_bytes) {
                differ = true;
                break;
            }
        }
        if (!differ) {
            kvstream_bound_live(&ranks_[i]->ctx, stage_runs_, &stage_copy_runs_);
        } else {
            auto scale_vec = [&](const std::vector<std::vector<KVStageRun>>& src) {
                std::vector<std::vector<KVStageRun>> scaled = src;
                for (size_t g = 0; g < scaled.size(); ++g) {
                    const RadKVStream* s0 = ranks_[0]->kv.stream_view((int)g);
                    const RadKVStream* si = ranks_[i]->kv.stream_view((int)g);
                    if (!s0 || !si || s0->block_bytes <= 0 || si->block_bytes <= 0 ||
                        si->block_bytes == s0->block_bytes)
                        continue;
                    for (KVStageRun& r : scaled[g]) {
                        r.off   = (r.off   / s0->block_bytes) * si->block_bytes;
                        r.bytes = (r.bytes / s0->block_bytes) * si->block_bytes;
                    }
                }
                return scaled;
            };
            const auto scaled_runs = scale_vec(stage_runs_);
            const auto scaled_copy = scale_vec(stage_copy_runs_);
            kvstream_bound_live(&ranks_[i]->ctx, scaled_runs, &scaled_copy);
        }
    }
    /* A checkpoint inside the step: every rank's Ctx copies into its stage (Ctx::set_ckpt_snap). */
    RAD_TRY(issue_cast_out_route_seeds());
    RAD_TRY(issue_think_loop_route_writes());
#ifdef RAD_OMNI_ONLY
    RAD_TRY(prepare_head_screen_step(b, ahead));
#endif
    return ckpt_stage_arm(b);
}

#ifdef RAD_OMNI_ONLY
int Engine::prepare_head_screen_step(const RadBatch* b, bool ahead) {
    if (cfg_.head_screen == HeadScreenMode::Off || ranks_.empty() ||
        ranks_[0]->program.head_screen_sites.empty()) {
        for (auto& rk : ranks_) rk->ctx.set_head_screen_step(false, false);
        return RAD_OK;
    }
    const HeadScreenSite& site0 = ranks_[0]->program.head_screen_sites[0];
    bool all_ready = true;
    for (const auto& rk : ranks_) {
        if (rk->program.head_screen_sites.empty() || !rk->program.head_screen_sites[0].packed_ready) {
            all_ready = false;
            break;
        }
    }

    HeadScreenStepQuery q{};
    q.mode                   = cfg_.head_screen;
    q.site_ready             = all_ready;
    q.k                      = site0.k;
    q.max_m                  = site0.max_m;
    q.max_extra              = site0.max_extra;
    q.n_out                  = b ? b->n_out : 0;
    q.draft_pass             = b ? b->draft_pass : 0;
    q.enc                    = b ? b->enc : 0;
    q.gen                    = b ? b->gen : 0;
    q.score_only             = score_only_;
    q.has_score_rows         = !ahead && !score_rows_.empty();
    q.embedding              = embedding_;
    q.kld_record             = !cfg_.kld_record.empty();
    q.kld_ref                = !cfg_.kld_ref.empty();
    q.head_screen_eval       = cfg_.head_screen_eval;
    q.draft_coupling         = cfg_.draft_coupling;
    q.ahead_step             = ahead;
    q.has_think_or_loop_bias = !ahead && (!think_exit_rows_.empty() || !loop_breaker_rows_.empty());
    q.has_think_exit_forced  = !ahead && !think_exit_forced_.empty();
    q.has_mguard             = mguard_.loaded();
    if (ahead) {
        if ((!cast_route_pending_.empty() && cast_cfg_.route_sampling) ||
            loop_breaker_mode_ != LoopBreakerMode::Off) {
            q.has_ahead_pending_guard = true;
        }
    }

    std::vector<HeadScreenRowReq> reqs;
    if (!gen_ && b && b->draft_pass == 0 && b->enc == 0) {
        /* When issuing ahead, Scheduler::step_next() populated plan_next_ while sched_.plan()
         * still describes the in-flight step. */
        const StepPlan& plan = ahead ? sched_.plan_next() : sched_.plan();
        int32_t row = 0;
        for (const StepEntry& e : plan.e) {
            if (!e.produces_token) continue;
            HeadScreenRowReq rr{};
            rr.first_row = row;
            rr.n_spec    = std::max<int32_t>(0, e.n_spec);
            if (!e.req) {
                rr.has_unknown_req = true;
            } else {
                const SamplingParams& sp = e.req->sp;
                if (ahead && e.req->token_scores != nullptr) {
                    q.has_score_rows = true;
                }
                if (ahead && think_loop_guard_cfg_.any_enabled()) {
                    const auto it = think_loop_guard_states_.find(e.seq);
                    if (it == think_loop_guard_states_.end() ||
                        (it->second.phase() != ThinkGuardPhase::Disabled &&
                         it->second.phase() != ThinkGuardPhase::ExitedThink)) {
                        q.has_ahead_pending_guard = true;
                    }
                }
                rr.n_probs            = sp.n_probs;
                rr.top_k              = sp.top_k;
                rr.is_greedy          = sp.greedy();
                rr.has_logit_modifier = (sp.thinking_budget >= 0) ||
                                        (sp.thinking_min_tokens > 0) ||
                                        (sp.min_tokens > 0) ||
                                        !sp.suppress_tokens.empty() ||
                                        (sp.ngram_ban_n > 0) ||
                                        (sp.rep_penalty != 1.0f) ||
                                        (sp.freq_penalty != 0.0f) ||
                                        (sp.pres_penalty != 0.0f) ||
                                        (sp.dry_multiplier > 0.0f) ||
                                        (sp.xtc_probability > 0.0f);
                rr.has_grammar          = !sp.grammar.empty() || sp.grammar_program != nullptr;
                rr.grammar_lazy         = sp.grammar_lazy;
                rr.grammar_constraining = rr.has_grammar &&
                    (!ranks_[0]->sampler.has_request(e.req->id) ||
                     ranks_[0]->sampler.request_grammar_constraining(e.req->id));
                rr.has_tree_verify      = plan.spec_is_tree ||
                                          (e.draft_parent != nullptr) ||
                                          (e.req->draft_parent != nullptr);
                rr.device_only_drafts   = e.dev;
                rr.host_draft_tokens    = (!e.dev && e.n_spec > 0)
                                              ? (e.draft ? e.draft : e.req->draft)
                                              : nullptr;
            }
            reqs.push_back(rr);
            row += 1 + std::max<int32_t>(0, e.n_spec);
        }
    }

    const HeadScreenStepDecision dec = evaluate_head_screen_step(q, reqs.data(), reqs.size());
    const size_t slot_buf = (b ? (size_t)(b->step & 1) : 0u);
    int ret = RAD_OK;
    for (size_t ri = 0; ri < ranks_.size(); ++ri) {
        auto& rk = ranks_[ri];
        rk->ctx.set_head_screen_step(dec.active, dec.has_extra);
        if (dec.active && dec.has_extra && !dec.extra_ids.empty()) {
            if (ranks_.size() > 1) (void)rad_dev_set(rk->device);
            const HeadScreenSite& site = rk->program.head_screen_sites[0];
            void* dst = rk->ctx.buf_ptr(site.extra_idx);
            if (dst) {
                const int64_t need = (int64_t)dec.extra_ids.size();
                if (need > rk->head_screen_extra_cap) {
                    const int64_t ncap = std::max<int64_t>(
                        need, (int64_t)site.max_m * (int64_t)site.max_extra);
                    int32_t* buf = static_cast<int32_t*>(
                        rad_dev_alloc(2 * ncap * (int64_t)sizeof(int32_t), RAD_MEM_HOST_PINNED));
                    if (!buf) { ret = RAD_E_NOMEM; break; }
                    if (rk->head_screen_extra_h) {
                        for (int s = 0; s < 2; ++s) {
                            if (rk->head_screen_extra_armed[s] && rk->head_screen_extra_ev[s]) {
                                (void)rad_event_sync(rk->head_screen_extra_ev[s]);
                                rk->head_screen_extra_armed[s] = false;
                            }
                        }
                        rad_dev_free(rk->head_screen_extra_h, RAD_MEM_HOST_PINNED);
                    }
                    rk->head_screen_extra_h = buf;
                    rk->head_screen_extra_cap = ncap;
                }
                if (!rk->head_screen_extra_ev[slot_buf]) {
                    ret = rad_event_create(&rk->head_screen_extra_ev[slot_buf]);
                    if (ret < 0) break;
                }
                if (rk->head_screen_extra_armed[slot_buf]) {
                    ret = rad_event_sync(rk->head_screen_extra_ev[slot_buf]);
                    if (ret < 0) break;
                    rk->head_screen_extra_armed[slot_buf] = false;
                }
                int32_t* stage = rk->head_screen_extra_h + (int64_t)slot_buf * rk->head_screen_extra_cap;
                const int64_t bytes = need * (int64_t)sizeof(int32_t);
                std::memcpy(stage, dec.extra_ids.data(), (size_t)bytes);
                ret = rad_memcpy_async(dst, stage, bytes, rk->ctx.stream());
                if (ret < 0) break;
                ret = rad_event_record(rk->head_screen_extra_ev[slot_buf], rk->ctx.stream());
                if (ret < 0) break;
                rk->head_screen_extra_armed[slot_buf] = true;
            }
        }
    }
    if (ranks_.size() > 1 && dec.active && dec.has_extra) (void)rad_dev_set(ranks_[0]->device);
    return ret;
}
#endif

int Engine::issue_ahead(const RadBatch** out) {
    *out = nullptr;
    if (!pipelining_) return RAD_OK;
    /* Commit-only CAST PID token gates and Stage-2 </think> / Muse <|eom|> exit read committed
     * state after sched_.commit(res) + think_exit_commit_step(). Note issue_ahead() only issues
     * kIssueModel (never stage_think_exit_rows()), and still bails whenever think_exit_any_active_,
     * think_exit_pending_, or think_exit_force_pos_ is active so commit/force-close settle strictly
     * before advancing speculative drafts. Opt-in Guard-2 fence tracking only skips issue-ahead on
     * non-tree steps that actually carry an active, unsuppressed CAST sequence (leaving non-CAST,
     * Guard-1 tool traffic, and legacy bundles at full pipelining). */
    if (cvec_.has_cast_gates() || cvec_.has_think_exit() || effective_think_loop_enabled() ||
        think_exit_any_active_ || !think_exit_pending_.empty() || !think_exit_force_pos_.empty() ||
        think_loop_any_active_ || !think_loop_pending_.empty() || !think_loop_route_writes_.empty() ||
#ifdef RAD_OMNI_ONLY
        think_loop_guard_any_active_ ||
        state_edit_pending_in_plan(sched_.plan()) ||
#endif
        (mguard_.loaded() && !mguard_gpu_active_) ||
        loop_breaker_any_active_) return RAD_OK;
    if (softshield_.loaded() && softshield_tap_rt_[kSoftShieldTapRtBound] != 0) {
        if (softshield_copied_rows_ > 0) return RAD_OK;
        for (const StepEntry& e : sched_.plan().e) {
            if (e.req && e.req->use_cast &&
                !cast_steer_suppressed(*e.req, cast_cfg_.suppress_steer_on_tools)) {
                return RAD_OK;
            }
        }
    }
    if (npack_rt_.has_active_in_plan(sched_.plan())) return RAD_OK;
    if (!tree_ && cvec_.has_cast() && cast_cfg_.suspend_in_code_fences) {
        for (const StepEntry& e : sched_.plan().e) {
            if (e.req && e.req->use_cast &&
                !cast_steer_suppressed(*e.req, cast_cfg_.suppress_steer_on_tools)) {
                return RAD_OK;
            }
        }
    }
    /* A flex release or a quiet window waits for a step boundary with nothing in flight. */
    if (flex_pending_.load(std::memory_order_acquire) || quiet_pending_.load(std::memory_order_acquire))
        return RAD_OK;
    for (int i = 0; i < serial_rows_ && serial_done_ > 0; ++i)
        /* --draft-depth adaptive: the row's own chain (Engine::depth_row_nodes); else the rounds
         * every row ran. */
        sched_.expect_draft(serial_row_[(size_t)i].seq, depth_row_nodes(i));
    for (int i = 0; i < block_rows_; ++i) {
        const int k_exp = (depth_cfg_.on && !tree_ && (size_t)i < depth_of_.size() && depth_of_[(size_t)i] > 0)
                              ? std::min(depth_of_[(size_t)i], block_steps_)
                              : block_steps_;
        sched_.expect_draft(block_row_[(size_t)i].seq, k_exp);
    }
    const RadBatch* nb = sched_.step_next();
    if (!nb) return RAD_OK;
#ifdef RAD_ENABLE_KV_ROLLBACK_TEST_HOOK
    kv_test_prepare(sched_.plan(), nb->step, ranks_);
#endif
    /* Its rows' tokens, positions and slots, advanced on the card behind this step's acceptance
     * and drafts. */
    RAD_TRY(advance_all(ADV_TRUNK, 0, false));
    RAD_TRY(prepare_release(nb, false, true));
    issue_what_.store(kIssueModel, std::memory_order_release);
    step_batch_.store(nb, std::memory_order_release);
    barrier_->arrive_and_wait();
    barrier_->arrive_and_wait();
    const int st = step_status_.load(std::memory_order_acquire);
    if (st < 0) {
        RAD_ERR("step %d, issued ahead, failed: %s -- the engine cannot continue", nb->step,
                rad_strerror(st));
        return st;
    }
    *out = nb;
    return RAD_OK;
}

void Engine::phase_mark(int p) {
    const auto now = std::chrono::steady_clock::now();
    phase_us_[p] += std::chrono::duration<double, std::micro>(now - phase_t_).count();
    phase_t_ = now;
}

/* Every error exit from the step loop goes through here, which does three things:
 *
 *   - aborts the barrier, so the parked rank threads see `stopping_`;
 *   - fails every queued or running request and answers its connection; the scheduler then
 *     refuses new submissions;
 *   - sets `loop_status_`, which run_server watches to stop HTTP, so the process exits with the
 *     error instead of queueing requests nothing will drain (spec §17). */
int Engine::fail_loop(int st) {
    stopping_.store(true, std::memory_order_release);
    ranks_stopping_.store(true, std::memory_order_release);
    wake_hold();
    if (barrier_) barrier_->abort();
    sched_.shutdown("the engine stopped on an error and is not serving", st < 0 ? st : RAD_E_STATE);
    if (cvec_slots_) cvec_slots_->close();
    loop_status_.store(st < 0 ? st : RAD_E_STATE, std::memory_order_release);
    return st;
}

int Engine::step_loop() {
    /* The batch is built on rank 0's stream into rank 0's memory, so this thread binds rank 0's
     * device; the backend's current device is thread-local and starts at device 0. */
    if (rad_dev_set(ranks_[0]->device) < 0)
        RAD_ERR("step loop: could not bind rank 0's device");
    const std::vector<int> tp_cards = rank_devices();
    const TpGateActive tp_active(tp_cards);
    StepOut so;
    int idle = 0;
    std::vector<uint64_t> cancel;
    /* Not in KL mode: its scored rows are copied out of the logits buffer after collection, and a
     * pass issued ahead would overwrite them. */
    pipelining_ = !cfg_.kld() && !cfg_.calib() && !embedding_ &&
                  !(mguard_.loaded() && !mguard_gpu_active_) &&
                  (serial_drafting() || block_drafting() || cfg_.n_spec <= 0 ||
                   cfg_.grammar_jump_only);
    early_ids_ = !cfg_.kld() && !embedding_;
    /* A tree's acceptance moves K and V on the card behind the step issued ahead. The KL mode
     * drafts nothing and an embedding model declares no drafter, so no server reaches this today;
     * it keeps a tree from running unverified should another path turn pipelining off. */
    if (tree_ && !pipelining_) {
        RAD_ERR("speculation: drafter '%s' proposes trees, which are verified only on steps issued "
                "ahead, and this server issues none; ask the plugin for a chain", drafter_.name);
        return fail_loop(RAD_E_UNSUPPORTED);
    }
    const bool t_on = (int)log_level() >= (int)Log::Debug;
#ifdef RAD_ENABLE_KV_ROLLBACK_TEST_HOOK
    if (std::getenv("RADIANCE_TEST_KV_ROLLBACK_REPORT")) {
        sched_.set_kv_rollback_test_hook([this](uint64_t seq, int proposals, int accepted,
                                                int64_t valid, bool before) {
            if (!ranks_.empty()) kv_test_rollback(seq, proposals, accepted, valid, before,
                                                   *ranks_[0]);
        });
    }
#endif
    /* The next step's forward pass when already issued behind the previous step, before its
     * readback (Scheduler::step_next). */
    const RadBatch* ahead = nullptr;
    /* Held across every GPU-active window (including an in-flight `ahead` step) so TP>=2 engines
     * never deadlock on overlapping cards and TpCardPause waits cleanly around VMem remaps. */
    std::optional<TpStepLock> tp_lock;
    /* Tracks whether a GPU step has been launched without a confirmed full drain yet, so
     * lora_epoch_ only advances on real GPU completions rather than host loop iterations. */
    bool gpu_work_pending = false;
    /* Declared after `so` and `tp_lock` so any exit (error or shutdown) drains every rank's GPU
     * stream before releasing `tp_lock` or unwinding stack buffers such as `so.lg`. */
    struct StepExitGuard {
        Engine* self;
        std::optional<TpStepLock>& tp_lock;
        bool& gpu_work_pending;
        ~StepExitGuard() {
            if (gpu_work_pending || tp_lock) {
                if (self->drain_streams() < 0)
                    fatal("step loop: refusing to unwind stack buffers or release TP gate after "
                          "a failed device drain");
                gpu_work_pending = false;
                self->sched_.flush_tps_pending();
                self->reclaim_tps_events();
            }
            tp_lock.reset();
        }
    } step_exit_guard{ this, tp_lock, gpu_work_pending };
    /* A step that runs for 20 s reports where the step loop waits: its syscall and its stack.
     * Every iteration, idle or not, marks progress, so only a stuck step is reported. */
    rad::StallWatch step_watch("step", 20000);
    while (!stopping_.load(std::memory_order_acquire)) {
        step_watch.progress();
        phase_t_ = std::chrono::steady_clock::now();
        /* Release tp_lock before host/fleet boundary operations that acquire their own TpStepLock
         * (run_encodes) or TpCardPause (flex_service, quiet_service, KV flex grow), or when
         * another thread is waiting to pause the card for VMem remaps. */
        if (!ahead && tp_lock &&
            (sched_.encode_due() ||
             flex_pending_.load(std::memory_order_acquire) ||
             quiet_pending_.load(std::memory_order_acquire) ||
             tp_gate_contended(tp_cards) ||
             (broker_ && !ranks_.empty() && ranks_[0]->kv.flex()))) {
            if (gpu_work_pending) {
                const int drc = drain_streams();
                if (drc < 0)
                    fatal("step loop: refusing to release card gate after a failed device drain (%s)",
                          rad_strerror(drc));
                gpu_work_pending = false;
                sched_.flush_tps_pending();
                reclaim_tps_events();
            }
            tp_lock.reset();
        }
        /* Encode at most one pass of media for waiting requests while nothing is in flight and
         * decode interleave is not holding prefill/encode work back. */
        if (!ahead && sched_.encode_due()) {
            if (const int es = run_encodes(); es < 0) return fail_loop(es);
        }
        if (!ahead) {
            flex_service();
            quiet_service();
            flex_room_tick(rad_mono_ns());
        }
        const bool issued = ahead != nullptr;
        const RadBatch* b = ahead;
        ahead = nullptr;
        /* Read before the step looks for work, so a request added after it found none still wakes
         * the idle wait below. */
        const uint64_t woke = issued ? 0 : sched_.wake_seq();
        int step_st = RAD_OK;
        if (issued) sched_.promote_next();
        else        b = sched_.step(&step_st);
        if (step_st < 0) return fail_loop(step_st);
        if (memory_fence_status() < 0) return fail_loop(memory_fence_status());
        if (!b) {
            if (gpu_work_pending) {
                if (const int rc = drain_streams(); rc < 0) return fail_loop(rc);
                gpu_work_pending = false;
                sched_.flush_tps_pending();
                reclaim_tps_events();
            }
            tp_lock.reset();
            /* Streams are confirmed drained; any cooling LoRA slot is now safe to reuse. */
            lora_epoch_.fetch_add(lora::kSlotCoolRounds, std::memory_order_acq_rel);
            /* Idle: back off in small steps instead of spinning; the first wait is short so a new
             * request into an empty engine is not delayed. */
            step_batch_.store(nullptr, std::memory_order_release);
            drain_completed();
            sched_.publish(/*idle=*/true);
            for (auto& rk : ranks_) rk->ctx.ct_idle();   /* the CPU tail's workers may sleep */
            /* Work is waiting only on the encoder: loop immediately. */
            if (sched_.encodes_pending()) { idle = 0; continue; }
            /* Release deferred by the last step. A request cancelled while a drafter pass was being
             * built keeps its blocks until the passes naming them run (Scheduler::cancel), and
             * commit() normally releases them; an idle engine makes no commit, and those blocks
             * may be what blocks the next admission. Drain the streams first so no in-flight pass
             * still reads them. */
            if (sched_.has_deferred()) {
                if (const int rc = release_deferred_quietly(); rc < 0) return fail_loop(rc);
            }
            /* Parcels imported on a step that did not wait on the device (e.g. a non-final prefill
             * chunk or a refused admission) may still be read by either transfer streams or
             * ctx.stream() (checkpoint_restore_from_raw on a pending P2P snapshot). Drain all
             * streams before dropping the holds. */
            if (!import_hold_.empty()) {
                if (const int rc = drain_streams(); rc < 0) return fail_loop(rc);
                import_hold_.clear();
            }
            tier_tick();
            if (p2p_stream_sink_ && p2p_stream_sink_->pending()) {
                idle = 0;
                continue;
            }
            if (sched_.exports_pending() > 0) {
                idle = 0;
                continue;
            }
            if (!p2p_snap_pending_.empty() && idle > 20) idle = 20;
            /* A park waits here once the tiers' copies and async restores have landed, before the
             * idle work that would touch the card (the loan's fills). */
            const bool tier_busy = pump_ && (!pump_->copy.empty() ||
                                             pump_->restore_active.load(std::memory_order_acquire));
            if (hold_req_.load(std::memory_order_acquire) && !tier_busy) {
                hold_point(&step_watch);
                continue;
            }
            expire_tick(rad_mono_ns());
            loan_tick(/*idle=*/true);
            xflex_tick(/*busy=*/false, tp_cards);
            /* A request (or a cancel, a park, a quiet call) wakes the wait at once; otherwise it
             * lengthens, up to 20 ms, which the periodic idle work above tolerates. While an async
             * host-tier restore is in flight on an otherwise idle engine, keep the poll short so
             * admission happens as soon as DMA signals. */
            if (pump_ && pump_->restore_active.load(std::memory_order_acquire)) idle = 1;
            else if (idle < 200) ++idle;
            sched_.wait_idle(woke, std::chrono::microseconds(idle * 100));
            continue;
        }
        idle = 0;
        if (t_on) phase_mark(PH_PLAN);

        clear_fresh_states();

        /* Entries that want logits rows, in BatchBuilder's out_ids order: those with
         * produces_token, 1 + n_spec rows each. Row and sequence indices differ (a mid-prompt
         * chunk produces no row). */
        const StepPlan& plan = sched_.plan();
#ifdef RAD_ENABLE_KV_ROLLBACK_TEST_HOOK
        kv_test_prepare(plan, b->step, ranks_);
#endif
        /* One entry per request; Sampler::build_step expands each into 1 + n_draft rows itself
         * (giving each position its RNG coordinate), so one push per row would stage (1+n)^2 rows.
         * `first_row` indexes sampled tokens, so it counts rows. */
        so.reqs.clear();
        so.first_row.assign(plan.e.size(), -1);
        int32_t logit_row = 0;
        for (size_t i = 0; i < plan.e.size(); ++i) {
            const StepEntry& e = plan.e[i];
            if (!e.produces_token) continue;
            so.first_row[i] = logit_row;
            logit_row += 1 + e.n_spec;
            so.reqs.push_back(const_cast<Request*>(e.req));
        }
        so.n_rows = logit_row;
        if (const int ss = stage_scored_rows(plan, so, cancel); ss < 0) return fail_loop(ss);
        stage_think_exit_rows(plan, so);
#ifdef RAD_OMNI_ONLY
        stage_think_loop_guard_rows(plan, so);
        state_edit_prepare_step(plan);
#endif
        /* Arm CPU-fallback TP rendezvous before releasing rank threads so any rank failing
         * run_step() can abort peers cleanly before build_cv_ opens. */
        if (mguard_.loaded() && !mguard_gpu_active_ && so.n_rows > 0 && !score_only_ && !embedding_)
            mguard_tp_.begin_step(ranks_.size());
        stage_softshield_step(plan);
        stage_loop_breaker_rows(plan, so);

        /* The sampler's host work, run while the ranks enqueue (see build_mu_ in engine.h). It
         * touches only request state and host grammar automata; Sampler::run issues the uploads
         * after the gate opens.
         *
         * Cancellations are collected, not applied: the rank threads read scheduler state through
         * batch_for() meanwhile. They are applied after the join, before collect_step. */
        auto stage_sampler = [&]() -> int {
        if (!so.reqs.empty() && !embedding_) {
            /* Per-request sampler state is built on first sight: the grammar (compiled at
             * admission) is positioned and DRY sequence breakers are resolved against the
             * vocabulary. Without this, `grammar` and `dry_sequence_breakers` would silently do
             * nothing. Every rank does it, since each masks its own vocabulary shard.
             *
             * A failure (e.g. a left-recursive grammar) cancels the request, not the engine. The
             * server compiles at admission, so this should be unreachable. */
            for (Request* rq : so.reqs) {
                if (!rq) continue;
                bool failed = false;
                for (auto& rk : ranks_) {
                    if (rk->sampler.has_request(rq->id)) continue;
                    std::string err;
                    if (rk->sampler.begin_request(rq->id, rq->sp, &err, &rq->prompt) < 0) {
                        RAD_ERR("sampler: request %llu could not be started: %s; cancelling it",
                                (unsigned long long)rq->id, err.c_str());
                        failed = true;
                        break;
                    }
                }
                if (failed) {
                    for (auto& rk : ranks_) rk->sampler.end_request(rq->id);
                    cancel.push_back(rq->id);
                    continue;
                }
                rq->speculation_fixed = ranks_[0]->sampler.speculation_fixed(rq->id);
            }
            if (t_on) phase_mark(PH_BEGIN);
            for (auto& rk : ranks_) {
                if (!think_exit_forced_.empty())
                    rk->sampler.set_think_exit_forced(think_exit_forced_);
                const int s = rk->sampler.build_step(so.reqs, b->step);
                if (s < 0) { RAD_ERR("sampler build_step: %s", rad_strerror(s)); return s; }
                /* A request the sampler could not serve is cancelled; the step goes on. */
                for (uint64_t id : rk->sampler.take_failed()) cancel.push_back(id);
            }
            if (t_on) phase_mark(PH_BUILD);
        }
        /* Stage multilingual guard rows AFTER Sampler::build_step() so Guard 1 can observe each
         * row's live lazy-grammar constraint state (`row_grammar_constrained`) before build_cv_
         * wakes the rank threads for issue_multilingual_guard(). */
        stage_multilingual_guard_rows(plan, so);
        return RAD_OK;
        };

        /* No clear here: `cancel` is empty when the step's staging begins (applied and cleared at
         * the join below), and stage_scored_rows may already have filled it — a scored request
         * whose pinned rows could not be allocated rides the same deferred path. */
        int bst = RAD_OK;

        /* RADIANCE_LOG_STEPS: one line per step with its phase and each sequence's slot, query
         * length and context. Off by default (one line per decode step). */
        static const bool log_steps = std::getenv("RADIANCE_LOG_STEPS") != nullptr;
        if (log_steps) {
            std::string s = fmt("step %d %s n_seq=%lld n_tok=%lld", b->step,
                                b->phase == RAD_PHASE_PREFILL ? "prefill" :
                                b->phase == RAD_PHASE_DECODE  ? "decode"  : "MIXED",
                                (long long)b->n_seq, (long long)b->n_tok);
            for (int i = 0; i < b->n_seq && i < 8; ++i)
                s += fmt("  [%d] slot=%d q=%d ctx=%d", i, plan.e[(size_t)i].slot,
                         plan.e[(size_t)i].n_tokens, plan.e[(size_t)i].ctx_len);
            RAD_INFO("%s", s.c_str());
        }

        /* Restore the recurrent half of a prefix hit before the step that reads it (the adopted
         * blocks carry the attention layers), copying from the snapshot's host slot. Enqueued on
         * each rank's stream before the release, so no synchronisation is needed.
         *
         * Under the scheduler's lock, because an HTTP thread's cancel mutates the sequence table.
         * Taken only when the step has a restore. */
        bool any_restore = false;
        for (const StepEntry& e : plan.e) if (e.ckpt_restore >= 0) { any_restore = true; break; }
        if (any_restore) {
            auto restore_one = [&](const StepEntry& e,
                                   const CheckpointStore::RestoreHandle* rh) -> int {
                if (!state_slots_of(e.seq, &ckpt_slots_)) return RAD_OK;
                if (ranks_[0]->kv.has_window_snapshot() &&
                    !ranks_[0]->kv.window_rows(e.seq, e.ctx_len, &ckpt_win_)) {
                    RAD_ERR("sequence %llu: no window rows at %d to restore into",
                            (unsigned long long)e.seq, (int)e.ctx_len);
                    return RAD_E_STATE;
                }
                auto pit = p2p_snap_pending_.find(e.ckpt_restore);
                const bool use_p2p_snap =
                    pit != p2p_snap_pending_.end() && pit->second.parcel &&
                    pit->second.parcel->p2p_arena &&
                    pit->second.parcel->p2p_snap_slot.load(std::memory_order_acquire) >= 0;
                const int32_t p2p_slot = use_p2p_snap
                    ? pit->second.parcel->p2p_snap_slot.load(std::memory_order_acquire)
                    : -1;
                if (use_p2p_snap) import_hold_.push_back(pit->second.parcel);
                for (size_t ri = 0; ri < ranks_.size(); ++ri) {
                    auto& rk = ranks_[ri];
                    if (ranks_.size() > 1) (void)rad_dev_set(rk->device);
                    if (use_p2p_snap) rad_dev_host_wrote();
                    int s = use_p2p_snap
                        ? rk->kv.checkpoint_restore_from_raw(
                              ckpt_slots_.data(), (int)ckpt_slots_.size(),
                              pit->second.parcel->p2p_arena->snap_at((int)ri, p2p_slot),
                              rk->ctx.stream(), &ckpt_win_)
                        : rk->kv.checkpoint_restore(ckpt_slots_.data(), (int)ckpt_slots_.size(),
                                                    e.ckpt_restore, rk->ctx.stream(), &ckpt_win_,
                                                    rh ? rh->ptr : nullptr);
                    if (s >= 0 && rh && !use_p2p_snap)
                        s = ck_store_.record_restore_event(*rh, ri, rk->ctx.stream());
                    if (s < 0) {
                        RAD_ERR("could not restore sequence %llu from checkpoint slot %d on "
                                "rank %d: %s", (unsigned long long)e.seq,
                                (int)e.ckpt_restore, (int)ri, rad_strerror(s));
                        if (ranks_.size() > 1) (void)rad_dev_set(ranks_[0]->device);
                        return s;
                    }
                }
                if (ranks_.size() > 1) (void)rad_dev_set(ranks_[0]->device);
                return RAD_OK;
            };
            if (ck_store_.disk_mode()) {
                for (const StepEntry& e : plan.e) {
                    if (e.ckpt_restore < 0) continue;
                    const bool alive = sched_.locked([&]() -> bool {
                        return state_slots_of(e.seq, &ckpt_slots_);
                    });
                    if (!alive) continue;
                    CheckpointStore::RestoreHandle rh;
                    const int ar = ck_store_.acquire_restore(e.ckpt_restore, &rh);
                    if (ar == RAD_E_INVAL || ar == RAD_E_IO) {
                        RAD_WARN("checkpoint restore skipped for sequence %llu (slot %d): %s; "
                                 "cancelling request", (unsigned long long)e.seq,
                                 (int)e.ckpt_restore, rad_strerror(ar));
                        if (ar == RAD_E_IO) sched_.retire_ckpt_slot(e.ckpt_restore);
                        if (e.req) cancel.push_back(e.req->id);
                        continue;
                    }
                    if (ar < 0) {
                        RAD_ERR("could not read checkpoint slot %d for sequence %llu from disk: %s",
                                (int)e.ckpt_restore, (unsigned long long)e.seq, rad_strerror(ar));
                        return fail_loop(ar);
                    }
                    const int rs = sched_.locked([&]() -> int {
                        const int s = restore_one(e, &rh);
                        ck_store_.finish_restore(rh);
                        return s;
                    });
                    if (rs < 0) return fail_loop(rs);
                }
            } else {
                const int rs = sched_.locked([&]() -> int {
                    for (const StepEntry& e : plan.e) {
                        if (e.ckpt_restore < 0) continue;
                        const int s = restore_one(e, nullptr);
                        if (s < 0) return s;
                    }
                    return RAD_OK;
                });
                if (rs < 0) return fail_loop(rs);
            }
        }

        /* Host time before the release, with the device idle; time between the two arrivals is
         * the ranks enqueueing. The split separates host-bound from device-bound steps. */
        if (t_on) phase_mark(PH_PRE);

        /* Acquire the per-card FIFO step gate exclusively before launching GPU work so co-resident
         * engines never overlap compute/copy queues on the same card and pause cleanly for
         * TpCardPause around KFD page-table remaps and teardown. When uncontended, tp_lock stays
         * held across pipelined `ahead` steps with zero per-step lock overhead. */
        if (!tp_cards.empty() && !tp_lock) {
            tp_lock.emplace(tp_cards, true);
            step_watch.progress();
        }
        const bool tp_shared = tp_gate_contended(tp_cards);
        /* A real step is running: any pending prefix-cache TTL idle-stop signal is now stale. */
        prefix_ttl_stop_pending_.store(false, std::memory_order_release);

        gpu_work_pending = true;
        if (!issued) {
            /* Reset the gate while every rank is parked, so none sees a stale ready flag. */
            {
                std::lock_guard<std::mutex> lk(build_mu_);
                build_ready_  = false;
                build_status_ = RAD_OK;
            }
            if (const int ps = prepare_release(b); ps < 0) return fail_loop(ps);
            /* An embedding program has no sampler to issue behind its pass. */
            issue_what_.store(embedding_ ? kIssueModel : kIssueAll, std::memory_order_release);
            step_batch_.store(b, std::memory_order_release);
            barrier_->arrive_and_wait();      /* release the ranks */
            {
                /* Stage the sampler while the ranks enqueue and the device runs the pass. */
                bst = stage_sampler();
                {
                    std::lock_guard<std::mutex> lk(build_mu_);
                    build_ready_  = true;
                    build_status_ = bst;
                }
                build_cv_.notify_all();
            }
            barrier_->arrive_and_wait();      /* wait for them */
        } else {
            /* The forward pass was issued ahead and the previous step has now committed, so the
             * sampler is staged from the correct state and its chain queued behind the running
             * pass. */
            bst = stage_sampler();
            {
                std::lock_guard<std::mutex> lk(build_mu_);
                build_ready_  = true;
                build_status_ = bst;
            }
            issue_what_.store(kIssueSampler, std::memory_order_release);
            step_batch_.store(b, std::memory_order_release);
            barrier_->arrive_and_wait();
            barrier_->arrive_and_wait();
        }
        if (t_on) phase_mark(PH_RANKS);

        /* Deferred out of the staging, where the rank threads were reading the scheduler. */
        for (uint64_t id : cancel) sched_.cancel(id);
        cancel.clear();

        /* A staging failure is known only after the ranks were released; the gate passed it to
         * them, so they skipped the sampler and reached the join. */
        if (bst < 0) return fail_loop(bst);

        int st = step_status_.load(std::memory_order_acquire);
        if (st < 0) {
            /* A device fault is not recoverable in-process (spec §17). */
            RAD_ERR("step %d failed: %s -- the engine cannot continue", b->step, rad_strerror(st));
            return fail_loop(st);
        }

        /* Snapshot after the step that produced the state (save_checkpoints). Where a block
         * drafter's window rides in the snapshot, its context pass must store the step's rows
         * first, so the card's driver saves right behind that pass instead. */
        if (!(block_drafting() && drafter_snap_)) {
            const int ss = save_checkpoints();
            if (ss < 0) return fail_loop(ss);
        }

        if (t_on) phase_mark(PH_SAVE);
        /* Optional CAST routing readback: enqueued asynchronously onto `d2h_stream_` (borrowed
         * mover stream or owned transfer stream, zero mid-step compute-stream sync) and consumed
         * right before `sched_.commit(res)`. Drafter passes issued below never run the trunk HC
         * router, so `seq_route`/`ood_dist` stay untouched until `issue_ahead`'s `cast_d2h_done_`
         * fence. */
        issue_cast_route_readback();
        /* Optional conditional projection trace (RADIANCE_CAST_TRACE=1; zero sync when off). */
        if (cvec_.cond_n_slots > 0 && !cvec_views_.empty() && cvec_views_[0].dir) {
            const std::vector<int32_t> cp_trace = sched_.take_cond_proj_trace();
            if (!cp_trace.empty() && !ranks_.empty() && ranks_[0] &&
                rad_dev_set(ranks_[0]->device) >= 0) {
                const int n_slots = cvec_.cond_n_slots;
                const int64_t state_off =
                    cond_proj_dir_elems(n_slots, cvec_.n_layers, cvec_.dir_width()) +
                    cond_proj_tbl_elems(n_slots, cvec_.n_embd);
                const int64_t state_elems = cond_proj_state_elems(n_slots);
                std::vector<float> state_h((size_t) state_elems, 0.0f);
                const float* dev_state = cvec_views_[0].dir + state_off;
                if (rad_memcpy_async(state_h.data(), dev_state, state_elems * 4,
                                     ranks_[0]->ctx.stream()) >= 0 &&
                    rad_stream_sync(ranks_[0]->ctx.stream()) >= 0) {
                    const int32_t* act_h = reinterpret_cast<const int32_t*>(state_h.data());
                    const float*   sc_h  = state_h.data() + (size_t) kCondProjMaxSeqSlots * (size_t) n_slots;
                    for (int32_t packed : cp_trace) {
                        const int slot = (packed >> 16) & 0xFF;
                        const int card = packed & 0xFF;
                        if (slot < 0 || slot >= n_slots || card < 0 || card >= kCondProjMaxSeqSlots) continue;
                        std::string sname = std::to_string(slot);
                        int clayer = cvec_.condition_layer;
                        int clayer2 = cvec_.has_condition_probe2()
                                          ? (cvec_.condition_probe2_layer >= 1
                                                 ? cvec_.condition_probe2_layer
                                                 : cvec_.condition_layer)
                                          : -1;
                        float tau = cvec_.condition_threshold;
                        bool inv = cvec_.condition_invert;
                        bool has_p2 = cvec_.has_condition_probe2();
                        float tau2 = cvec_.condition_threshold2;
                        bool inv2 = cvec_.condition_invert2;
                        if (cvec_slots_)
                            (void) cvec_slots_->slot_cond_meta(slot, &sname, &clayer, &tau, &inv,
                                                               &has_p2, &tau2, &inv2, &clayer2);
                        const size_t idx = (size_t) card * (size_t) n_slots + (size_t) slot;
                        if (has_p2 && clayer2 >= 1 && clayer2 != clayer) {
                            RAD_INFO("cond_proj slot=%s card=%d layer=%d layer2=%d score=%.4f tau=%.4f invert=%d "
                                     "tau2=%.4f invert2=%d active=%d",
                                     sname.c_str(), card, clayer, clayer2, (double) sc_h[idx], (double) tau,
                                     inv ? 1 : 0, (double) tau2, inv2 ? 1 : 0, (int) act_h[idx]);
                        } else if (has_p2) {
                            RAD_INFO("cond_proj slot=%s card=%d layer=%d score=%.4f tau=%.4f invert=%d "
                                     "tau2=%.4f invert2=%d active=%d",
                                     sname.c_str(), card, clayer, (double) sc_h[idx], (double) tau,
                                     inv ? 1 : 0, (double) tau2, inv2 ? 1 : 0, (int) act_h[idx]);
                        } else {
                            RAD_INFO("cond_proj slot=%s card=%d layer=%d score=%.4f tau=%.4f invert=%d active=%d",
                                     sname.c_str(), card, clayer, (double) sc_h[idx], (double) tau,
                                     inv ? 1 : 0, (int) act_h[idx]);
                        }
                    }
                }
            }
        }
        /* Queue the drafter's passes behind the step before waiting: the card computes acceptance
         * itself and every pass reads it there (sched/advance.h), so one wait covers the whole
         * step. */
        st = block_drafting() ? issue_block_drafter(b->step, so)
                              : issue_serial_drafter(b->step, so);
        if (st < 0) return fail_loop(st);
        /* Behind the step's last resolve and before its end event, so collect_step's wait covers it. */
        st = stream_probe_issue(b);
        if (st < 0) return fail_loop(st);
        st = cast_pid_probe_issue(b);
        if (st < 0) return fail_loop(st);
        st = softshield_probe_issue(b);
        if (st < 0) return fail_loop(st);
        /* For a non-final prefill chunk (no sampled row, so collect_step will not wait on
         * step_end_), arm a local event on rank 0's stream so Scheduler::step_finished can credit
         * its tokens when the GPU finishes the chunk rather than at enqueue time. */
        RadEvent step_tps_ev = nullptr;
        if (!embedding_ && so.n_rows <= 0) {
            reclaim_tps_events();
            if (prefill_ev_free_n_ == 0) {
                sched_.poll_tps_pending();
                reclaim_tps_events();
            }
            if (prefill_ev_free_n_ > 0)
                step_tps_ev = prefill_ev_free_[--prefill_ev_free_n_];
        }
        st = mark_step_end(b, so);
        if (st < 0) return fail_loop(st);
        if (step_tps_ev) {
            st = rad_event_record(step_tps_ev, ranks_[0]->ctx.stream());
            if (st < 0) return fail_loop(st);
        }
        /* If an async CAST route D2H copy is in flight on d2h_stream_, fence rank 0's compute
         * stream on the GPU before issuing the next step ahead so seq_route/ood_dist cannot race. */
        if (!cast_route_pending_.empty() && cast_route_on_d2h_ && cast_d2h_done_ &&
            !ranks_.empty() && ranks_[0]) {
            int f_st = rad_dev_set(ranks_[0]->device);
            if (f_st >= 0) f_st = rad_event_wait(ranks_[0]->ctx.stream(), cast_d2h_done_);
            if (f_st < 0) {
                const int d_st = d2h_stream_ ? rad_stream_sync(d2h_stream_) : f_st;
                if (d_st < 0) return fail_loop(d_st);
            }
        }
        /* Then the next step's forward pass, before this step is read back. Its rows continue from
         * the card's acceptance and verify the new drafts; its sampler waits for this step's
         * commit. The card runs straight on while the host waits, commits and stages.
         * Skipped while another engine or TpCardPause contends on our cards so the GPUs drain
         * before releasing tp_lock. */
        if (!tp_shared) {
            st = issue_ahead(&ahead);
            if (st < 0) return fail_loop(st);
        }
        st = embedding_ ? collect_pooled(b, so) : collect_step(b, so);
        /* Release tp_lock only once every rank's GPU work for this step has actually drained.
         * Non-final prefill chunks (so.n_rows <= 0) skip waiting in collect_step(), and early-ID
         * draft steps (so.early) leave drafter collectives running until rad_event_sync(step_end_)
         * below, so keep tp_lock held across so.early or drain explicitly before releasing. */
        if (tp_lock && !ahead && !so.early &&
            (tp_cards.size() > 1 || tp_gate_contended(tp_cards))) {
            const int drc = drain_streams();
            if (drc < 0)
                fatal("step loop: refusing to release TP gate after a failed device drain (%s)",
                      rad_strerror(drc));
            tp_lock.reset();
            gpu_work_pending = false;
        }
        /* The CPU tail (core/runtime/cputail.h): merges that ran past the watchdog (the card
         * recomputed them, the output is correct) and the switch-off, logged. */
        for (auto& rk : ranks_) rk->ctx.ct_poll();
        if (t_on) phase_mark(PH_COLLECT);
        if (st < 0) return fail_loop(st);
        /* The step's sampler chain, verify op included, has returned: one line at the first
         * coupled verify that actually completed. */
        couple_verify_evidence(b->step);
        if (cfg_.kld()) {
            st = score_rows(b, so);
            if (st < 0) return fail_loop(st);
        }

        /* Buffer probe after the trunk step; drafters dump after their own passes. */
        dump_buffers(ranks_[0]->ctx, b->step);

        /* --profile-ops also prints during the run. Counters are cumulative, so each dump covers
         * the run so far. Every 32 steps by default (RADIANCE_PROFILE_EVERY): per-op timing
         * synchronises around every launch (over a thousand per step on a large model), so a
         * profiled step is several times slower. */
        static const int prof_every = [] {
            const char* v = std::getenv("RADIANCE_PROFILE_EVERY");
            const int n = (v && *v) ? (int)std::strtol(v, nullptr, 10) : 32;
            return n > 0 ? n : 32;
        }();
        if (cfg_.profile_ops && b->step > 0 && (b->step % prof_every) == 0)
            for (auto& rk : ranks_) rk->ctx.dump_profile();

        /* One line per step at -vv, the only log view of the loop itself. */
        RAD_TRACE("step %d: %lld tok / %lld seq, %lld logit row(s) -> tokens %s", b->step,
                  (long long)b->n_tok, (long long)b->n_seq, (long long)b->n_out,
                  so.token.empty() ? "(none)" : fmt("%d%s", so.token[0],
                                                    so.token.size() > 1 ? " ..." : "").c_str());
        /* And the input ids (first 32): wrong ids look like a wrong forward pass from the logits
         * alone. */
        if ((int)log_level() >= (int)Log::Trace && b->n_tok > 0 && b->token_ids) {
            std::string ids;
            const int64_t n = std::min<int64_t>(b->n_tok, 32);
            std::vector<int32_t> host((size_t)n);
            if (rad_memcpy_async(host.data(), b->token_ids, n * 4, ranks_[0]->ctx.stream()) >= 0 &&
                rad_stream_sync(ranks_[0]->ctx.stream()) >= 0) {
                for (int64_t i = 0; i < n; ++i) ids += fmt("%s%d", i ? " " : "", host[(size_t)i]);
                RAD_TRACE("step %d in: [%s%s]", b->step, ids.c_str(),
                          b->n_tok > n ? " ..." : "");
            }
        }

        /* Complete deferred CAST route readback BEFORE sched_.commit(res) publishes tokens/done
         * to Request::sink (server TTC waits on cast_route() != -2 || n_produced() > 0). */
        finish_cast_route_readback();
        Scheduler::StepResult res{};
        res.n_seq      = (int)plan.e.size();
        res.n_accepted = so.accepted.data();
        res.token      = so.token.data();
        res.eos        = so.eos.data();
        if (!so.lp.empty()) {
            res.lp        = so.lp.data();
            res.first_row = so.first_row.data();
        }
        res.path = so.path.empty() ? nullptr : so.path.data();
#ifdef RAD_ENABLE_KV_ROLLBACK_TEST_HOOK
        kv_test_before_commit(plan, so, b->step, ranks_);
#endif
#ifdef RAD_OMNI_ONLY
        think_loop_guard_pre_commit(plan, so);
#endif
        st = sched_.commit(res);
        if (t_on) phase_mark(PH_COMMIT);
        if (st < 0) { RAD_ERR("commit: %s", rad_strerror(st)); return fail_loop(st); }
        think_exit_commit_step(plan, so, res);
        think_loop_commit_step(plan, so, res);
#ifdef RAD_OMNI_ONLY
        think_loop_guard_commit_step(plan, so, res);
#endif
        multilingual_guard_commit_step(plan, so, res);
        loop_breaker_commit_step(plan, so, res);

        /* With the ids read ahead of the drafter's passes, the commit streamed the tokens while
         * the card ran them. Wait for the passes now, BEFORE reading any step_end_-fenced D2H
         * copies (cast_pid_scores_h_, stream_ctl_p_) or reusing slots the commit released. */
        if (so.early) {
            st = rad_event_sync(step_end_);
            if (st < 0) { RAD_ERR("step %d: waiting for its draft passes: %s", b->step,
                                  rad_strerror(st)); return fail_loop(st); }
            so.early = false;
            if (tp_lock && !ahead &&
                (tp_cards.size() > 1 || tp_gate_contended(tp_cards))) {
                const int drc = drain_streams();
                if (drc < 0)
                    fatal("step loop: refusing to release TP gate after a failed device drain (%s)",
                          rad_strerror(drc));
                tp_lock.reset();
                gpu_work_pending = false;
            }
        }
        /* Advance LoRA slot cooling epoch only once this step actually synced on the GPU. */
        if (embedding_ || so.n_rows > 0) {
            lora_epoch_.fetch_add(1, std::memory_order_acq_rel);
            if (!ahead) gpu_work_pending = false;
        }
#ifdef RAD_OMNI_ONLY
        if (state_edit_active_) {
            bool se_launched = false;
            const int se_st = state_edit_post_commit(plan, (bool)tp_lock, tp_cards, &se_launched);
            if (se_st < 0) return fail_loop(se_st);
            if (tp_lock && se_launched) gpu_work_pending = true;
        }
#endif
        if (so.n_rows > 0 || embedding_) import_hold_.clear();
        /* Non-final chunked prefill (so.n_rows == 0) skipped collect_step() event sync, so fence
         * rank 0's compute stream before reading cast_pid_scores_h_ / mutating cast_pid_state_h_. */
        if (cast_pid_copied_rows_ > 0 && so.n_rows == 0 && !embedding_ && !ranks_.empty() && ranks_[0]) {
            if (rad_dev_set(ranks_[0]->device) < 0 || rad_stream_sync(ranks_[0]->ctx.stream()) < 0) {
                RAD_ERR("step %d: waiting for CAST PID probe on chunked prefill: %s",
                        b->step, rad_dev_last_error());
                return fail_loop(RAD_E_DEVICE);
            }
        }
        st = cast_pid_commit_step(plan, so, res);
        if (st < 0) return fail_loop(st);
        softshield_commit_step(plan, so, res);
        /* The step has drained, so its counters are readable. A chunk that produced no row did not
         * wait, so its copy is read on a later step; a finished prompt or request always produced
         * a row. */
        if (so.n_rows > 0) {
            st = stream_probe_take(b, res.n_prefill_done > 0, res.n_finished > 0);
            if (st < 0) return fail_loop(st);
        }

        /* The drafter for the next step already ran on the card; what remains is to check its
         * acceptance against the host's and publish its proposals. Each driver returns
         * immediately for a kind that is not its own. */
        st = block_drafting() ? finish_block_drafter(so) : finish_serial_drafter(so);
        if (st < 0) return fail_loop(st);
        /* --draft-depth-load: the step's time and tokens, for the rule's rate and prices. */
        if (depth_load_on_) depth_step_note(b, so);
#ifdef RAD_OMNI_ONLY
        if (causal_ewma_on_) causal_ewma_step_note(b, so);
#endif
        /* The step ends here, after its draft rounds, so step timing includes them
         * (Scheduler::step_finished). Non-final prefill chunks that did not sync with the device
         * pass their completion event so prefill_tps credits them on real GPU completion. */
        const bool step_synced = embedding_ || so.n_rows > 0 || !gpu_work_pending;
        if (step_synced) {
            if (step_tps_ev) prefill_ev_free_[prefill_ev_free_n_++] = step_tps_ev;
            sched_.step_finished();
        } else {
            sched_.step_finished(step_tps_ev, /*synced=*/false);
        }
        reclaim_tps_events();
        tier_tick();
        loan_tick(/*idle=*/false);
        if (xflex_cap_ > 0 && broker_ && !ahead) {
            if (tp_lock) {
                if (gpu_work_pending) {
                    const int drc = drain_streams();
                    if (drc < 0)
                        fatal("step loop: refusing to release card gate after a failed device drain (%s)",
                              rad_strerror(drc));
                    gpu_work_pending = false;
                    sched_.flush_tps_pending();
                    reclaim_tps_events();
                }
                tp_lock.reset();
            }
            xflex_tick(/*busy=*/true, tp_cards);
        }
        const uint64_t now = rad_mono_ns();
        arena_tick(now);
        expire_tick(now);
        drain_completed();
        sched_.publish(/*idle=*/false);

        /* One line every 128 steps; the phases sum to the step. `ranks` is the enqueue; device time
         * shows up in `collect`, the step's only host synchronisation. */
        if (t_on) {
            phase_mark(PH_DRAFT);
            if (++phase_n_ == 128) {
                double tot = 0;
                for (int i = 0; i < PH_N; ++i) tot += phase_us_[i];
                RAD_DEBUG("step %s: %.2f ms = plan %.2f begin %.2f build %.2f pre %.2f "
                          "ranks %.2f save %.2f collect %.2f commit %.2f draft %.2f (mean/128)",
                          b->phase == RAD_PHASE_DECODE ? "decode" : "other", tot / 128000.0,
                          phase_us_[PH_PLAN] / 128000.0,  phase_us_[PH_BEGIN] / 128000.0,
                          phase_us_[PH_BUILD] / 128000.0, phase_us_[PH_PRE] / 128000.0,
                          phase_us_[PH_RANKS] / 128000.0, phase_us_[PH_SAVE] / 128000.0,
                          phase_us_[PH_COLLECT] / 128000.0, phase_us_[PH_COMMIT] / 128000.0,
                          phase_us_[PH_DRAFT] / 128000.0);
                for (int i = 0; i < PH_N; ++i) phase_us_[i] = 0;
                phase_n_ = 0;
            }
        }
    }
    return RAD_OK;
}

/* Issue the copy of the sampled ids into pinned memory behind the sampler, without waiting.
 * Issued by a drafter before its passes (a head sampling through the sampler's buffer overwrites
 * the ids), otherwise just before the wait.
 *
 * With `fence` (a drafter queueing its passes behind the step) the copy records tok_end_, so
 * collect_step waits for the ids alone (StepOut::early). Not at -vv, whose logits row is a
 * pageable copy read in collect_step. */
int Engine::collect_issue(StepOut& so, bool fence) {
    so.rb = nullptr;
    so.lg.clear();
    so.early = false;
    if (so.n_rows <= 0) return RAD_OK;
    Rank& r0 = *ranks_[0];
    void* src = r0.ctx.buf_ptr(r0.tok_buf);
    if (!src) {
        RAD_ERR("the sampler's token buffer has no address -- it was declared but never planned");
        return RAD_E_STATE;
    }
    so.rb = readback_.reserve(so.n_rows);
    if (!so.rb) return RAD_E_NOMEM;
    RAD_TRY(rad_memcpy_async(so.rb, src, (int64_t)so.n_rows * 4, r0.ctx.stream()));

    /* The first logits row at -vv, the only direct view of the forward pass's output (rad-kbench
     * checks single ops, not whole layers). Clamp to rank 0's local vocab shard so TP>=2 never
     * reads past logits_buf. */
    int64_t nv = r0.sampler.config().n_vocab_local;
    if (r0.program.logits_buf < r0.program.buffers.size()) {
        const RadBufDecl& ld = r0.program.buffers[r0.program.logits_buf].decl;
        if (ld.rank >= 2 && ld.shape[1] > 0 && (nv <= 0 || nv > ld.shape[1]))
            nv = ld.shape[1];
    }
    if (nv <= 0) nv = meta_.n_vocab;
    if ((int)log_level() >= (int)Log::Trace && nv > 0) {
        void* lp = r0.ctx.buf_ptr(r0.program.logits_buf);
        if (lp) {
            so.lg.resize((size_t)nv);
            RAD_TRY(rad_memcpy_async(so.lg.data(), lp, nv * 4, r0.ctx.stream()));
        }
        return RAD_OK;
    }
    if (fence && early_ids_) {
        RAD_TRY(rad_event_record(tok_end_, r0.ctx.stream()));
        so.early = true;
    }
    return RAD_OK;
}

/* ================================================================== KV streaming's counters
 *
 * Each streamed group's device control block holds the resolve's cumulative counters, the largest
 * union, misses and claims of one launch, and the overflow latch (libref/ref_kvstream.cpp, "The
 * control block"). They show at run time whether the ring's depth holds; a launch that overflowed
 * is failed, not served (docs/KV-STREAMING.md §3.4).
 *
 * The step path never waits on the card: the 64-byte copy per group is enqueued on rank 0's compute
 * stream behind the step's last resolve and before its end event, and the commit that already
 * waits for that event reads it. One rank's counters stand for all, since every rank resolves the
 * same block ids through identically built maps. The counters are cumulative, so the metrics are
 * charged the deltas. */
int Engine::stream_probe_issue(const RadBatch* b) {
    if (!b || b->n_kv_groups <= 0 || ranks_.empty()) return RAD_OK;
    const size_t n = (size_t)b->n_kv_groups;
    if (stream_ctl_n_ < n) {
        if (stream_ctl_p_) rad_dev_free(stream_ctl_p_, RAD_MEM_HOST_PINNED);
        stream_ctl_p_ = static_cast<int32_t*>(
            rad_dev_alloc((int64_t)n * 16 * (int64_t)sizeof(int32_t), RAD_MEM_HOST_PINNED));
        stream_ctl_n_ = stream_ctl_p_ ? n : 0;
        if (!stream_ctl_p_) {
            RAD_ERR("kv streaming: no pinned host memory for the resolve's counters");
            return RAD_E_NOMEM;
        }
        /* Zeroed, so a group whose first copy has not landed reads as no calls yet. */
        std::memset(stream_ctl_p_, 0, n * 16 * sizeof(int32_t));
    }
    RadStream st = ranks_[0]->ctx.stream();
    for (size_t i = 0; i < n; ++i) {
        const RadKVStream* sv = b->kv[i].stream;
        if (!sv || !sv->ctl) continue;
        if (rad_memcpy_async(stream_ctl_p_ + i * 16, sv->ctl, 16 * 4, st) < 0) {
            RAD_ERR("kv streaming: the resolve's counters could not be copied to the host: %s",
                    rad_dev_last_error());
            return RAD_E_STATE;
        }
    }
    return RAD_OK;
}

/* Commit-only CAST v3+ Leaky-PID token gate probe: copies raw per-row scores [n_tok, 4] D2H
 * behind the step's forward pass and before mark_step_end, so collect_step's wait covers it.
 * Zero overhead when no token gates are configured (cvec_.has_cast_gates() == false). */
int Engine::cast_pid_probe_issue(const RadBatch* b) {
    cast_pid_copied_rows_ = 0;
    if (!cvec_.has_cast_gates() || !b || !(b->control_vector & 8) || b->n_tok <= 0 ||
        ranks_.empty() || cast_devs_.empty() || !cast_devs_[0].gate_scores)
        return RAD_OK;
    if (!cast_pid_scores_h_) {
        cast_pid_scores_h_ = static_cast<float*>(
            rad_dev_alloc(kCastGateScoresBytes, RAD_MEM_HOST_PINNED));
        if (!cast_pid_scores_h_) {
            RAD_ERR("cast pid: no pinned host memory for gate scores");
            return RAD_E_NOMEM;
        }
    }
    if (!cast_pid_state_h_) {
        cast_pid_state_h_ = static_cast<float*>(
            rad_dev_alloc(kCastGateStateBytes, RAD_MEM_HOST_PINNED));
        if (!cast_pid_state_h_) {
            RAD_ERR("cast pid: no pinned host memory for gate state");
            return RAD_E_NOMEM;
        }
        std::memset(cast_pid_state_h_, 0, (size_t) kCastGateStateBytes);
    }
    const int64_t rows = std::min<int64_t>(b->n_tok, kCastPerTokCap);
    const int64_t bytes = rows * kCastMaxTokenGates * (int64_t) sizeof(float);
    if (rad_dev_set(ranks_[0]->device) < 0 ||
        rad_memcpy_async(cast_pid_scores_h_, cast_devs_[0].gate_scores, bytes,
                         ranks_[0]->ctx.stream()) < 0) {
        RAD_ERR("cast pid: failed to copy gate scores to host: %s", rad_dev_last_error());
        return RAD_E_STATE;
    }
    cast_pid_copied_rows_ = rows;
    return RAD_OK;
}

/* Commit-only Leaky-PID host recurrence: advances (I_slot, e_prev) ONLY for rows that were
 * committed by sched_.commit(res) (0..so.accepted[i] on speculative verify). Rejected draft
 * tokens NEVER mutate slot_pid_state! Uploads the 8 KB state table to every rank before the
 * next step starts. */
int Engine::cast_pid_commit_step(const StepPlan& plan, const StepOut& so,
                                 const Scheduler::StepResult& /*res*/) {
    if (!cvec_.has_cast_gates() || cast_pid_copied_rows_ <= 0 ||
        !cast_pid_scores_h_ || !cast_pid_state_h_)
        return RAD_OK;
    if (cast_pid_last_u_.size() < (size_t)(kCastMaxSeqSlots * kCastMaxTokenGates))
        cast_pid_last_u_.assign((size_t)(kCastMaxSeqSlots * kCastMaxTokenGates), 0.0f);
    bool dirty = false;
    int64_t row_base = 0;
    for (size_t i = 0; i < plan.e.size(); ++i) {
        const StepEntry& e = plan.e[i];
        const int64_t n_tok = std::max<int64_t>(0, e.n_tokens);
        if (e.req && e.req->use_cast && e.card >= 0 && e.card < kCastMaxSeqSlots &&
            row_base < cast_pid_copied_rows_) {
            const int card = e.card;
            float* card_st = cast_pid_state_h_ + (size_t)(card * kCastMaxTokenGates * 2);
            float* card_u  = cast_pid_last_u_.data() + (size_t)(card * kCastMaxTokenGates);
            if ((e.is_prefill && e.ctx_len == 0) || cast_pid_card_seq_[(size_t) card] != e.seq) {
                std::memset(card_st, 0, (size_t)(kCastMaxTokenGates * 2) * sizeof(float));
                std::memset(card_u,  0, (size_t)(kCastMaxTokenGates) * sizeof(float));
                cast_pid_card_seq_[(size_t) card] = e.seq;
                dirty = true;
            }
            const int avail = (int) std::min<int64_t>(n_tok, cast_pid_copied_rows_ - row_base);
            int n_commit = avail;
            const float* scores_row = cast_pid_scores_h_ + (size_t)(row_base * kCastMaxTokenGates);
            float tree_scores[(RAD_SCHED_MAX_SPEC + 1) * kCastMaxTokenGates];
            if (!e.is_prefill) {
                int32_t acc = (i < so.accepted.size()) ? so.accepted[i] : 0;
                if (acc < 0) acc = 0;
                if (acc > e.n_spec) acc = e.n_spec;
                if (plan.spec_is_tree && !so.path.empty() && acc > 0 && avail > 0) {
                    /* Under tree speculation, accepted tokens live at {0, path[0], ..., path[acc-1]}. */
                    int gathered = 0;
                    std::memcpy(tree_scores, scores_row, (size_t)kCastMaxTokenGates * sizeof(float));
                    gathered = 1;
                    for (int32_t t = 0; t < acc && gathered <= RAD_SCHED_MAX_SPEC; ++t) {
                        const size_t pi = i * RAD_SCHED_MAX_SPEC + (size_t)t;
                        if (pi >= so.path.size()) break;
                        const int32_t idx = so.path[pi];
                        if (idx < 0 || idx >= avail) break;
                        std::memcpy(tree_scores + (size_t)gathered * kCastMaxTokenGates,
                                    scores_row + (size_t)idx * kCastMaxTokenGates,
                                    (size_t)kCastMaxTokenGates * sizeof(float));
                        ++gathered;
                    }
                    scores_row = tree_scores;
                    n_commit = gathered;
                } else {
                    n_commit = std::min(1 + acc, avail);
                }
            }
            if (cast_pid_commit_rows(cvec_.cast_gates, kCastMaxTokenGates, card, kCastMaxSeqSlots,
                                     scores_row, n_commit, cast_pid_state_h_,
                                     cast_pid_last_u_.data()) > 0) {
                dirty = true;
            }
            if (i < so.eos.size() && so.eos[i] && !(e.req && e.req->ignore_eos)) {
                std::memset(card_st, 0, (size_t)(kCastMaxTokenGates * 2) * sizeof(float));
                std::memset(card_u,  0, (size_t)(kCastMaxTokenGates) * sizeof(float));
                cast_pid_card_seq_[(size_t) card] = 0;
                dirty = true;
            }
        }
        row_base += n_tok;
    }
    cast_pid_copied_rows_ = 0;
    if (!dirty) return RAD_OK;
    for (size_t ri = 0; ri < ranks_.size(); ++ri) {
        if (!ranks_[ri] || ri >= cast_devs_.size() || !cast_devs_[ri].gate_state) continue;
        if (rad_dev_set(ranks_[ri]->device) < 0 ||
            rad_memcpy_async(cast_devs_[ri].gate_state, cast_pid_state_h_, kCastGateStateBytes,
                             ranks_[ri]->ctx.stream()) < 0) {
            RAD_ERR("cast pid: rank %zu: failed to upload committed gate state: %s",
                    ri, rad_dev_last_error());
            return RAD_E_STATE;
        }
    }
    if (ranks_.size() > 1 && ranks_[0]) (void) rad_dev_set(ranks_[0]->device);
    return RAD_OK;
}

/* Snapshot active decode CAST entries before sched_.commit(res) so softshield_commit_step never
 * touches retired Request pointers and knows each sequence's pre-step <think> / draft state.
 * Zero overhead and zero heap allocations when OFF (or on the hot path when ON). */
void Engine::stage_softshield_step(const StepPlan& plan) {
    softshield_step_snap_.clear();
    if (!softshield_.loaded() || softshield_tap_rt_[kSoftShieldTapRtBound] == 0) return;
    int64_t row_base = 0;
    for (size_t i = 0; i < plan.e.size(); ++i) {
        const StepEntry& e = plan.e[i];
        const int64_t n_tok = std::max<int64_t>(0, e.n_tokens);
        if (e.req && e.req->use_cast && e.card >= 0 && e.card < kCastMaxSeqSlots && n_tok > 0) {
            if (e.is_prefill) {
                /* Fresh admission or KV preemption re-prefill from ctx_len==0: schedule a clean
                 * per-card reset so stale pre-preemption shield state can never survive. */
                if (e.ctx_len == 0) {
                    SoftShieldStepEntry sn{};
                    sn.plan_idx         = i;
                    sn.seq              = e.seq;
                    sn.card             = e.card;
                    sn.is_prefill_reset = true;
                    softshield_step_snap_.push_back(sn);
                }
            } else if (!cast_steer_suppressed(*e.req, cast_cfg_.suppress_steer_on_tools)) {
                SoftShieldStepEntry sn{};
                sn.plan_idx   = i;
                sn.seq        = e.seq;
                sn.card       = e.card;
                sn.row_base   = row_base;
                sn.n_tok      = n_tok;
                sn.n_spec     = e.n_spec;
                sn.ignore_eos = e.req->ignore_eos;

                ReasoningSpan rspan = e.req->sp.reasoning;
                if (cast_cfg_.explicit_reasoning.has_close_seq()) {
                    rspan.copy_close_from(cast_cfg_.explicit_reasoning, /*update_single=*/true);
                } else if (!rspan.has_close_seq() && cast_cfg_.default_reasoning.has_close_seq()) {
                    rspan.copy_close_from(cast_cfg_.default_reasoning, /*update_single=*/true);
                }
                if (cast_cfg_.explicit_reasoning.effective_open_len() > 0) {
                    rspan.copy_open_from(cast_cfg_.explicit_reasoning, /*update_single=*/true);
                } else if (rspan.effective_open_len() <= 0 &&
                           cast_cfg_.default_reasoning.effective_open_len() > 0) {
                    rspan.copy_open_from(cast_cfg_.default_reasoning, /*update_single=*/true);
                }
                sn.has_reasoning = rspan.has_close_seq();
                if (sn.has_reasoning) {
                    if (!rspan.starts_open &&
                        !reasoning_prompt_closed_think(e.req->prompt, rspan) &&
                        reasoning_prompt_starts_open(e.req->prompt, rspan))
                        rspan.starts_open = true;
                    sn.span = rspan;
                    sn.base_rc.start(rspan);
                    for (int32_t tok : e.req->output) {
                        sn.base_rc.push(rspan, tok);
                        if (sn.base_rc.st == ReasoningCount::Done) break;
                    }
                    sn.empty_output_before = e.req->output.empty();
                }
                if (!e.dev && e.n_spec > 0) {
                    const int32_t* dtok = e.draft ? e.draft : e.req->draft;
                    const int32_t  dlen = e.draft ? e.n_draft : e.req->n_draft;
                    if (dtok && dlen > 0) {
                        const int nd = std::min<int>({ dlen, e.n_spec, RAD_SCHED_MAX_SPEC });
                        sn.n_draft = nd;
                        std::memcpy(sn.draft, dtok, (size_t) nd * sizeof(int32_t));
                    }
                }
                softshield_step_snap_.push_back(sn);
            }
        }
        row_base += n_tok;
    }
}

/* Enqueue async D2H copy of rank 0's tapped target-layer decode rows right before mark_step_end
 * so collect_step's existing step_end_ sync covers it with zero extra stream drains. */
int Engine::softshield_probe_issue(const RadBatch* b) {
    softshield_copied_rows_ = 0;
    if (!softshield_.loaded() || softshield_tap_rt_[kSoftShieldTapRtBound] == 0 ||
        !softshield_tap_dev_ || !softshield_tap_h_ || !b || !(b->control_vector & 8) ||
        b->draft_pass != 0 || b->enc != 0 || b->phase == RAD_PHASE_PREFILL ||
        ranks_.empty() || !ranks_[0])
        return RAD_OK;
    if (softshield_tap_rt_[kSoftShieldTapRtCopyErr] != 0) {
        RAD_WARN("cognitive softshield: rank 0 target-layer tap D2D copy failed on step %d; "
                 "skipping EMA update for this step", b->step);
        softshield_tap_rt_[kSoftShieldTapRtCopyErr] = 0;
        return RAD_OK;
    }
    const int64_t dec_rows = (b->phase == RAD_PHASE_MIXED) ? b->n_tok_decode : b->n_tok;
    if (dec_rows > softshield_tap_max_rows_ && !softshield_cap_warned_) {
        RAD_WARN("cognitive softshield: step %d has %lld decode rows > tap capacity %lld; "
                 "trailing rows will skip probe updates on saturated steps",
                 b->step, (long long) dec_rows, (long long) softshield_tap_max_rows_);
        softshield_cap_warned_ = true;
    }
    const int64_t rows = std::clamp<int64_t>(dec_rows, 0, softshield_tap_max_rows_);
    const int64_t rbytes = softshield_tap_rt_[kSoftShieldTapRtRowBytes];
    if (rows <= 0 || rbytes <= 0) return RAD_OK;
    const int64_t bytes = rows * rbytes;
    if (rad_dev_set(ranks_[0]->device) < 0 ||
        rad_memcpy_async(softshield_tap_h_, softshield_tap_dev_, bytes,
                         ranks_[0]->ctx.stream()) < 0) {
        RAD_ERR("cognitive softshield: failed to copy tapped layer rows to host: %s",
                rad_dev_last_error());
        return RAD_E_STATE;
    }
    softshield_copied_rows_ = rows;
    return RAD_OK;
}

/* Commit-only EMA + Schmitt-trigger hysteresis update on accepted OUTPUT rows ONLY.
 * Rejected speculative drafts never mutate per-sequence state; transitions out of <think>
 * start a clean EMA window on the first OUTPUT token; probe evaluations follow `eval_stride`
 * (token 0 + every Nth committed OUTPUT token, matching the live-validated chunk cadence). */
void Engine::softshield_commit_step(const StepPlan& plan, const StepOut& so,
                                    const Scheduler::StepResult& res) {
    if (!softshield_.loaded() || softshield_tap_rt_[kSoftShieldTapRtBound] == 0) return;
    static const bool trace = []() {
        const char* e = std::getenv("RADIANCE_CAST_TRACE");
        return e && *e && std::strcmp(e, "0") != 0;
    }();
    const uint8_t* const base_h = static_cast<const uint8_t*>(softshield_tap_h_);
    const int32_t tap_dtype     = (int32_t) softshield_tap_rt_[kSoftShieldTapRtDtype];
    const int64_t tap_n_embd    = softshield_tap_rt_[kSoftShieldTapRtNEmbd];
    const int64_t tap_hc        = softshield_tap_rt_[kSoftShieldTapRtHc];
    const int64_t tap_rbytes    = softshield_tap_rt_[kSoftShieldTapRtRowBytes];

    for (const SoftShieldStepEntry& sn : softshield_step_snap_) {
        const int card = sn.card;
        if (card < 0 || card >= kCastMaxSeqSlots) continue;
        if (sn.is_prefill_reset) {
            softshield_states_[(size_t) card].reset();
            softshield_card_factor_[(size_t) card]  = 0.0f;
            softshield_was_in_think_[(size_t) card] = false;
            softshield_card_seq_[(size_t) card]     = sn.seq;
            continue;
        }
        if (softshield_card_seq_[(size_t) card] != sn.seq) {
            softshield_states_[(size_t) card].reset();
            softshield_card_factor_[(size_t) card]  = 0.0f;
            softshield_was_in_think_[(size_t) card] = false;
            softshield_card_seq_[(size_t) card]     = sn.seq;
        }
        const size_t i = sn.plan_idx;
        bool finished = (i < so.eos.size() && so.eos[i] && !sn.ignore_eos);
        if (!finished) {
            uint64_t comm_out = 0;
            bool comm_live = true;
            if (sched_.committed_seq(sn.seq, &comm_out, &comm_live) && !comm_live)
                finished = true;
        }
        if (finished) {
            softshield_states_[(size_t) card].reset();
            softshield_card_factor_[(size_t) card]  = 0.0f;
            softshield_card_seq_[(size_t) card]     = 0;
            softshield_was_in_think_[(size_t) card] = false;
            continue;
        }
        if (!base_h || softshield_copied_rows_ <= 0 || tap_rbytes <= 0) continue;

        ReasoningCount rc = sn.base_rc;
        bool empty_out = sn.empty_output_before;
        auto is_think_now = [&]() -> bool {
            if (!sn.has_reasoning) return false;
            return (rc.st == ReasoningCount::Think) ||
                   (rc.st == ReasoningCount::Lead && empty_out && sn.span.starts_open);
        };

        CognitiveSoftShieldResult last_res{};
        auto eval_row = [&](int64_t local_ridx) {
            if (is_think_now()) {
                softshield_was_in_think_[(size_t) card] = true;
                softshield_card_factor_[(size_t) card]  = 0.0f;
                return;
            }
            if (softshield_was_in_think_[(size_t) card]) {
                /* Fresh OUTPUT segment right after </think>: clear any stale state. */
                softshield_states_[(size_t) card].reset();
                softshield_was_in_think_[(size_t) card] = false;
            }
            auto& st = softshield_states_[(size_t) card];
            const uint64_t out_idx = st.output_tokens++;
            if (!softshield_.should_eval_token(out_idx)) return;
            const int64_t abs_row = sn.row_base + local_ridx;
            if (local_ridx < 0 || local_ridx >= sn.n_tok || abs_row >= softshield_copied_rows_)
                return;
            const void* row_ptr = base_h + (size_t)(abs_row * tap_rbytes);
            softshield_.step_raw(row_ptr, tap_dtype, tap_n_embd, tap_hc, &st, &last_res);
        };

        /* Row 0: always committed (last committed token entering this decode step). */
        eval_row(0);

        /* Accepted speculative draft rows ONLY (chain or tree path). Rejected drafts skipped! */
        int32_t acc = (i < so.accepted.size()) ? so.accepted[i] : 0;
        if (acc < 0) acc = 0;
        if (acc > sn.n_spec) acc = sn.n_spec;
        const int32_t* path = (!so.path.empty() && plan.spec_is_tree)
                                  ? so.path.data() + i * RAD_SCHED_MAX_SPEC
                                  : nullptr;
        for (int32_t j = 0; j < acc; ++j) {
            const int32_t d    = path ? (path[j] - 1) : j;
            const int32_t ridx = path ? path[j] : (j + 1);
            if (sn.has_reasoning && d >= 0 && d < sn.n_draft) {
                rc.push(sn.span, sn.draft[d]);
                empty_out = false;
            }
            eval_row(ridx);
        }

        softshield_card_factor_[(size_t) card] =
            softshield_was_in_think_[(size_t) card]
                ? 0.0f
                : softshield_states_[(size_t) card].shield_factor;

        if (trace && last_res.valid) {
            RAD_INFO("cast trace: softshield seq=%llu card=%d out_tok=%llu raw=%.4f ema=%.4f "
                     "factor=%.3f active=%d head=%d",
                     (unsigned long long) sn.seq, card,
                     (unsigned long long) softshield_states_[(size_t) card].output_tokens,
                     (double) last_res.raw_shield, (double) last_res.ema_shield,
                     (double) last_res.shield_factor,
                     last_res.shield_active ? 1 : 0, last_res.active_head);
        }
    }
    softshield_step_snap_.clear();
    softshield_copied_rows_ = 0;

    if (res.n_finished > 0) {
        for (size_t c = 0; c < (size_t) kCastMaxSeqSlots; ++c) {
            const uint64_t sid = softshield_card_seq_[c];
            if (sid == 0) continue;
            uint64_t comm_out = 0;
            bool comm_live = true;
            if (sched_.committed_seq(sid, &comm_out, &comm_live) && !comm_live) {
                softshield_states_[c].reset();
                softshield_card_factor_[c]  = 0.0f;
                softshield_card_seq_[c]     = 0;
                softshield_was_in_think_[c] = false;
            }
        }
    }
}

bool Engine::effective_effort_think_cap_enabled() const {
#ifdef RAD_OMNI_ONLY
    return cfg_.hats_effort_think_cap &&
           (cfg_.omni_defaults || cfg_.given.count("--hats-effort-think-cap") > 0);
#else
    return false;
#endif
}

bool Engine::effective_think_loop_enabled() const {
#ifdef RAD_OMNI_ONLY
    if (cfg_.given.count("--hats-think-loop-exit") > 0)
        return cfg_.hats_think_loop_exit;
    return cvec_.has_think_loop_detect();
#else
    return false;
#endif
}

/* Stage-2 Zero-KV `</think>` / Muse `<|eom|>` sampler logit-bias / deterministic force-close exit:
 * computes per-row boosts and deterministic single-/multi-token close overrides from strictly
 * committed (in_think, t_think, pid_u, force_pos) while ranks are parked. Also applies any
 * Stage-2 trigger armed by the OMNI-ONLY Thinking-Only Soft Loop Breaker (strictly inside thinking
 * phase, never touching visible answers/code/JSON/tool calls) and stages `think_loop_pending_`
 * for post-commit advancement in `think_loop_commit_step()`. Disabled by default when neither
 * `.hats` think_exit, effort cap, nor thinking-loop detection applies -> immediate return. */
void Engine::stage_think_exit_rows(const StepPlan& plan, const StepOut& so) {
    think_exit_rows_.clear();
    think_exit_forced_.clear();
    think_exit_pending_.clear();
    think_loop_pending_.clear();
    const bool effort_cap_on = effective_effort_think_cap_enabled();
    const bool think_loop_on = effective_think_loop_enabled();
    if ((!cvec_.has_think_exit() && !effort_cap_on && !think_loop_on) || score_only_ || embedding_) {
        think_exit_any_active_ = false;
        think_loop_any_active_ = false;
        return;
    }
    if (so.n_rows <= 0) {
        /* Keep pipelining paused across chunked-prefill steps when any sequence is mid-force-close
         * or has an armed thinking-loop intervention so a subsequent step cannot clobber state. */
        if (think_exit_force_pos_.empty()) think_exit_any_active_ = false;
        bool any_loop_armed = false;
        for (const auto& kv : think_loop_states_) {
            if (kv.second.is_armed()) { any_loop_armed = true; break; }
        }
        think_loop_any_active_ = any_loop_armed || !think_loop_route_writes_.empty();
        return;
    }
    think_exit_any_active_ = !think_exit_force_pos_.empty();
    bool any_loop_active_here = false;

    const int64_t max_model_len = cfg_.max_ctx > 0 ? cfg_.max_ctx : meta_.n_ctx_train;
    /* Account for 1-deep pipelining + worst-case speculative verify window across 2 in-flight
     * steps + current step's speculative rows (`3 * RAD_SCHED_MAX_SPEC + 16`). */
    const int64_t pipe_lead = 3 * (int64_t) RAD_SCHED_MAX_SPEC + 16;
    const bool is_muse_model = (is_muse_chat_fmt_ || muse_think_channel_.valid());
#ifdef RAD_OMNI_ONLY
    const bool cli_loop_given = (cfg_.given.count("--hats-think-loop-exit") > 0);
    const bool cli_loop_val   = cfg_.hats_think_loop_exit;
#else
    const bool cli_loop_given = false;
    const bool cli_loop_val   = false;
#endif

    std::vector<CastThinkExitRowAction> actions;
    for (size_t i = 0; i < plan.e.size(); ++i) {
        const StepEntry& e = plan.e[i];
        if (!e.produces_token || i >= so.first_row.size() || so.first_row[i] < 0) continue;
        const Request* r = e.req;
        if (!r) continue;

        const bool guard1_suppressed =
            cast_steer_suppressed(*r, cast_cfg_.suppress_steer_on_tools);
        const int32_t eff_cap =
            (effort_cap_on && !r->cvec_explicit_off)
                ? cast_resolve_effort_think_cap(r->reasoning_effort, r->reasoning_effort_explicit,
                                                r->max_tokens_explicit, max_model_len, true)
                : 0;

        ThinkLoopResolvedConfig resolved = think_loop_resolve_step_config(
            cvec_, r->use_cast, r->cvec_explicit_off, guard1_suppressed, is_muse_model,
            r->reasoning_effort, r->cast_turn_ctx, eff_cap, think_loop_on,
            cli_loop_given, cli_loop_val);
        if (resolved.bypassed) {
            /* Explicit `"control_vector": false` -> 100% bypassed for exact stock A/B parity. */
            if (!think_loop_states_.empty()) think_loop_states_.erase(e.seq);
            if (e.card >= 0 && e.card < kCastMaxSeqSlots &&
                think_loop_steer_seq_[(size_t)e.card] == e.seq) {
                think_loop_steer_phase_[(size_t)e.card] = 0;
                think_loop_steer_seq_[(size_t)e.card]   = 0;
            }
            continue;
        }
        CastThinkExitConfig cfg = resolved.cfg;
        const bool has_base = resolved.has_base;
        const CastThinkExitConfig* base_ptr = resolved.base_ptr;
        const char* te_bucket = resolved.bucket;
        if (!cfg.enabled && !cfg.loop_detect) continue;

        const float gate_u_max =
            (has_base && cfg.pid_gate_index >= 0 &&
             (size_t) cfg.pid_gate_index < cvec_.cast_gates.size())
                ? cvec_.cast_gates[(size_t) cfg.pid_gate_index].u_max
                : 1.0f;
        float pid_u = 0.0f;
        if (has_base && !guard1_suppressed && cfg.pid_gate_index >= 0 && e.card >= 0 &&
            e.card < kCastMaxSeqSlots && !cast_pid_last_u_.empty() &&
            cast_pid_card_seq_[(size_t) e.card] == e.seq) {
            const size_t u_idx = (size_t)(e.card * kCastMaxTokenGates + cfg.pid_gate_index);
            if (u_idx < cast_pid_last_u_.size()) pid_u = cast_pid_last_u_[u_idx];
        }

        auto near_exit_ceiling = [&](bool in_think, int64_t t_think, bool may_enter_soon) -> bool {
            if (!cfg.enabled) return false;
            if (!in_think && !may_enter_soon) return false;
            if (cfg.max_think_tokens > 0 && t_think + pipe_lead >= (int64_t) cfg.max_think_tokens)
                return true;
            const CastThinkExitBudget bud =
                cast_think_exit_resolve_budget(cfg, (int64_t) r->max_tokens);
            if (bud.active && (int64_t) r->output.size() + pipe_lead >= bud.rstart)
                return true;
            return false;
        };

        auto near_stage1_entry = [&](bool in_think, int64_t t_think) -> bool {
            if (!cfg.loop_detect || cfg.loop_steer_expert < 0 || !in_think) return false;
            return t_think + pipe_lead >= (int64_t) cfg.loop_min_think_tokens;
        };

        const int n_pos = 1 + std::max<int>(0, e.n_spec);
        actions.clear();

        /* Muse Glimmer 1.5 (`RAD_CHAT_ARGS_MUSE`): strict channel-aware `to=self` -> `<|eom|>`
         * tracking so `<|eom|>` is ONLY biased inside `to=self<|message|>` and NEVER inside
         * `to=user`, `to=commentary`, or `to=<tool>` ATEM channels. Muse models NEVER fall back to
         * channel-blind `cast_think_exit_plan_rows()` (if channel info is unavailable or a bundle
         * specifies an incompatible close token, skip think_exit safely instead). */
        if (is_muse_model) {
            const bool muse_cfg_ok =
                muse_think_channel_.valid() &&
                (meta_.n_vocab <= 0 || muse_think_channel_.eom_tok < meta_.n_vocab) &&
                (cfg.think_close_len == 0 ||
                 (cfg.think_close_len == 1 && cfg.think_close_seq[0] == muse_think_channel_.eom_tok)) &&
                (cfg.think_close_token < 0 || cfg.think_close_token == muse_think_channel_.eom_tok);
            if (!muse_cfg_ok) continue;

            if (cfg.loop_detect) {
                auto& tr = think_loop_states_[e.seq];
                if (!tr.initialized || !tr.is_muse) {
                    tr.init_muse(muse_think_channel_, r->prompt,
                                 static_cast<uint32_t>(std::max<int32_t>(16, cfg.loop_min_span)));
                }
                cfg = tr.effective_think_exit(cfg);
                if (tr.stage() == ThinkLoopStage::Stage2Exit) think_exit_any_active_ = true;
                if (tr.is_armed()) any_loop_active_here = true;
                think_loop_pending_.push_back(ThinkLoopPending{
                    e.seq, e.card, e.is_prefill, /*is_muse=*/true, cfg });
            }
            if (!cfg.enabled) continue;

            bool base_in_self = false;
            int64_t base_self_body = 0;
            CastMuseChannelState::State base_state = CastMuseChannelState::Header;
            const bool active = cast_think_exit_plan_rows_muse(
                cfg, muse_think_channel_, r->prompt, r->output, pid_u, gate_u_max,
                (int64_t) r->max_tokens, so.first_row[i], n_pos, e.draft, (int) e.n_draft,
                e.draft_parent, plan.spec_is_tree, &actions, &base_in_self, &base_self_body,
                &base_state);
            /* Pause pipelining inside `InSelf` or `Header` (handles same-turn re-entry) when
             * approaching the exit ceiling, while keeping `InOther` (`to=user` answer) pipelined. */
            if (active || near_exit_ceiling(base_in_self, base_self_body,
                                            base_state == CastMuseChannelState::Header))
                think_exit_any_active_ = true;
            if (active && base_ptr && base_ptr->has_turn_adaptive()) {
                static const bool te_trace = []() {
                    const char* ev = std::getenv("RADIANCE_CAST_TRACE");
                    return ev && *ev && std::strcmp(ev, "0") != 0;
                }();
                if (te_trace) {
                    const CastThinkExitBudget bud =
                        cast_think_exit_resolve_budget(cfg, (int64_t) r->max_tokens);
                    RAD_INFO("cast trace: think_exit muse adaptive seq=%llu ctx=0x%x bucket=%s "
                             "max_think=%d reserve=%lld min_think=%lld%s",
                             (unsigned long long) e.seq, (unsigned) r->cast_turn_ctx, te_bucket,
                             (int) cfg.max_think_tokens,
                             (long long)(bud.active ? bud.eff_reserve : cfg.reserve_output_tokens),
                             (long long) bud.eff_min_think, bud.scaled ? " (scaled)" : "");
                }
            }
            for (const CastThinkExitRowAction& act : actions) {
                if (act.force)
                    think_exit_forced_.push_back(Sampler::ForcedRow{ act.row, act.tok });
                else if (act.boost > 0.0f)
                    think_exit_rows_.push_back(ThinkExitRow{ act.row, act.tok, act.boost });
            }
            continue;
        }

        ReasoningSpan def_span = think_exit_default_span_;
        if (!def_span.has_close_seq() && think_exit_default_tok_ >= 0) {
            def_span.close = think_exit_default_tok_;
            def_span.set_close_seq(&think_exit_default_tok_, 1);
        }
        const ReasoningSpan span =
            cast_think_exit_resolve_span(cfg, r->sp.reasoning, def_span, meta_.n_vocab);
        if (!span.has_close_seq()) continue;

        if (cfg.loop_detect && !think_loop_effort_is_off(r->reasoning_effort) &&
            (span.starts_open || !reasoning_prompt_closed_think(r->prompt, span))) {
            auto& tr = think_loop_states_[e.seq];
            if (!tr.initialized || tr.is_muse) {
                /* Trust chat-template `starts_open` when the request already carried a span
                 * (so `enable_thinking: false` prompts mentioning literal `<think>`/`[THINK]`
                 * never flip `starts_open` on); probe prompt tail only when no span was set. */
                const bool probe_prompt_open = !r->sp.reasoning.has_close_seq();
                tr.init_span(span, r->prompt,
                             static_cast<uint32_t>(std::max<int32_t>(16, cfg.loop_min_span)),
                             probe_prompt_open);
            }
            if (tr.has_think) {
                cfg = tr.effective_think_exit(cfg);
                if (tr.stage() == ThinkLoopStage::Stage2Exit) think_exit_any_active_ = true;
                if (tr.is_armed() || near_stage1_entry(tr.was_in_think, tr.rc.body))
                    any_loop_active_here = true;
                think_loop_pending_.push_back(ThinkLoopPending{
                    e.seq, e.card, e.is_prefill, /*is_muse=*/false, cfg });
            }
        }
        if (!cfg.enabled) continue;

        uint8_t prev_fp = 0;
        if (span.effective_close_len() > 1) {
            const auto fit = think_exit_force_pos_.find(e.seq);
            if (fit != think_exit_force_pos_.end()) prev_fp = fit->second;
        }

        uint8_t base_matched = 0;
        uint64_t full_force_mask = 0;
        ReasoningCount base_rc{};
        const bool active = cast_think_exit_plan_rows(
            cfg, span, r->prompt, r->output, prev_fp, pid_u, gate_u_max, (int64_t) r->max_tokens,
            so.first_row[i], n_pos, e.draft, (int) e.n_draft, e.draft_parent, plan.spec_is_tree,
            &actions, &base_matched, &full_force_mask, &base_rc);
        const bool base_in_think =
            (base_rc.st == ReasoningCount::Think) ||
            (base_rc.st == ReasoningCount::Lead && r->output.empty() && span.starts_open);
        if (active || prev_fp > 0 ||
            near_exit_ceiling(base_in_think, base_rc.body, base_rc.st == ReasoningCount::Lead)) {
            think_exit_any_active_ = true;
        }
        if (active && base_ptr && base_ptr->has_turn_adaptive()) {
            static const bool te_trace = []() {
                const char* ev = std::getenv("RADIANCE_CAST_TRACE");
                return ev && *ev && std::strcmp(ev, "0") != 0;
            }();
            if (te_trace) {
                const CastThinkExitBudget bud =
                    cast_think_exit_resolve_budget(cfg, (int64_t) r->max_tokens);
                RAD_INFO("cast trace: think_exit adaptive seq=%llu ctx=0x%x bucket=%s "
                         "max_think=%d reserve=%lld min_think=%lld%s",
                         (unsigned long long) e.seq, (unsigned) r->cast_turn_ctx, te_bucket,
                         (int) cfg.max_think_tokens,
                         (long long)(bud.active ? bud.eff_reserve : cfg.reserve_output_tokens),
                         (long long) bud.eff_min_think, bud.scaled ? " (scaled)" : "");
            }
        }

        for (const CastThinkExitRowAction& act : actions) {
            if (act.force)
                think_exit_forced_.push_back(Sampler::ForcedRow{ act.row, act.tok });
            else if (act.boost > 0.0f)
                think_exit_rows_.push_back(ThinkExitRow{ act.row, act.tok, act.boost });
        }

        if (span.effective_close_len() > 1 && (active || prev_fp > 0)) {
            ThinkExitPending pend;
            pend.seq = e.seq;
            pend.plan_idx = i;
            pend.span = span;
            pend.base_rc = base_rc;
            pend.full_force_mask = full_force_mask;
            pend.prev_force_pos = prev_fp;
            pend.n_draft = std::min<int>((int) e.n_draft, RAD_SCHED_MAX_SPEC);
            if (e.draft && pend.n_draft > 0) {
                for (int d = 0; d < pend.n_draft; ++d) pend.draft[d] = e.draft[d];
            } else {
                pend.n_draft = 0;
            }
            think_exit_pending_.push_back(pend);
        }
    }

    if (!any_loop_active_here) {
        for (const auto& kv : think_loop_states_) {
            if (kv.second.is_armed()) { any_loop_active_here = true; break; }
        }
    }
    think_loop_any_active_ = any_loop_active_here;
}

/* Post-commit advancement for OMNI-ONLY Thinking-Only Soft Loop Breaker.
 * Runs strictly AFTER `finish_cast_route_readback()` + `sched_.commit(res)` and BEFORE the next
 * step's `sched_.step()` (`d_cast_on_rows`) and `prepare_release()` (`issue_think_loop_route_writes`),
 * eliminating 1-step `seq_route`/`cast_on_rows` phase desyncs, handling KV preemption/re-prefill
 * re-binding cleanly, and reading committed tokens thread-safely under Scheduler's mutex. */
void Engine::think_loop_commit_step(const StepPlan& /*plan*/, const StepOut& /*so*/,
                                    const Scheduler::StepResult& /*res*/) {
    if (think_loop_pending_.empty()) return;

    auto queue_route_write = [&](uint64_t seq, int32_t card, int32_t raw_route) {
        if (card < 0 || card >= kCastMaxSeqSlots) return;
        for (ThinkLoopRouteWrite& w : think_loop_route_writes_) {
            if (w.card == card) {
                w.seq       = seq;
                w.raw_route = raw_route;
                return;
            }
        }
        think_loop_route_writes_.push_back(ThinkLoopRouteWrite{ seq, card, raw_route });
    };

    auto erase_route_write = [&](uint64_t seq, int32_t card) {
        if (think_loop_route_writes_.empty()) return;
        think_loop_route_writes_.erase(
            std::remove_if(think_loop_route_writes_.begin(), think_loop_route_writes_.end(),
                           [seq, card](const ThinkLoopRouteWrite& w) {
                               return w.seq == seq && w.card == card;
                           }),
            think_loop_route_writes_.end());
    };

    auto clear_stage1_for_seq = [&](uint64_t seq, int32_t card) {
        if (card >= 0 && card < kCastMaxSeqSlots &&
            think_loop_steer_seq_[(size_t)card] == seq) {
            think_loop_steer_phase_[(size_t)card] = 0;
            think_loop_steer_seq_[(size_t)card]   = 0;
            /* Explicitly restore base_route (INCLUDING -1 abstained!) whenever recorded. */
            if (think_loop_base_route_seq_[(size_t)card] == seq) {
                queue_route_write(seq, card, think_loop_base_route_[(size_t)card]);
            } else {
                erase_route_write(seq, card);
            }
        }
        /* Clear any stale binding left on a previous card after KV preemption. */
        for (size_t c = 0; c < (size_t)kCastMaxSeqSlots; ++c) {
            if (think_loop_steer_seq_[c] == seq) {
                think_loop_steer_seq_[c]   = 0;
                think_loop_steer_phase_[c] = 0;
                erase_route_write(seq, (int32_t)c);
            }
        }
    };

    auto bind_stage1_card = [&](uint64_t seq, int32_t card, int32_t expert) -> bool {
        if (card < 0 || card >= kCastMaxSeqSlots) return false;
        if (think_loop_base_route_seq_[(size_t)card] != seq) return false;
        int32_t r_match = -1, steer_phase = 0;
        if (!think_loop_resolve_steer_route(cvec_, expert, &r_match, &steer_phase))
            return false;
        for (size_t c = 0; c < (size_t)kCastMaxSeqSlots; ++c) {
            if ((int32_t)c != card && think_loop_steer_seq_[c] == seq) {
                think_loop_steer_seq_[c]   = 0;
                think_loop_steer_phase_[c] = 0;
                erase_route_write(seq, (int32_t)c);
            }
        }
        think_loop_steer_phase_[(size_t)card] = steer_phase;
        think_loop_steer_seq_[(size_t)card]   = seq;
        queue_route_write(seq, card, r_match);
        return true;
    };

    for (const ThinkLoopPending& pend : think_loop_pending_) {
        auto it = think_loop_states_.find(pend.seq);
        if (it == think_loop_states_.end()) continue;
        ThinkLoopStreamTracker& tr = it->second;

        size_t total_out = 0;
        const bool live = sched_.copy_output_tail(pend.seq, tr.output_seen,
                                                  &think_loop_tail_buf_, &total_out);
        if (!live) continue;

        /* Defensive rollback if output somehow shrank (never expected on monotonic seq ids). */
        if (total_out < tr.output_seen) {
            clear_stage1_for_seq(pend.seq, pend.card);
            tr.reset();
            continue;
        }

        CastThinkExitConfig eff_cfg = pend.cfg;
        /* Require a recorded base route on `pend.card` before allowing Stage-1 route overwrite;
         * otherwise fall back directly to Stage 2 smooth think_exit so base route can never leak. */
        if (eff_cfg.loop_steer_expert >= 0 &&
            (pend.card < 0 || pend.card >= kCastMaxSeqSlots ||
             think_loop_base_route_seq_[(size_t)pend.card] != pend.seq)) {
            eff_cfg.loop_steer_expert = -1;
        }

        auto on_event = [&](const ThinkLoopStepEvent& ev) {
            if (ev.left_think) {
                clear_stage1_for_seq(pend.seq, pend.card);
                return;
            }
            if (ev.triggered)
                think_loop_triggers_.fetch_add(1, std::memory_order_relaxed);
            if (ev.stage1_entered) {
                RAD_INFO("think_loop_breaker: seq=%llu stage1_steer reason=%s think_tok=%lld "
                         "expert=%d grace=%d",
                         (unsigned long long) pend.seq, think_loop_reason_name(ev.reason),
                         (long long) ev.think_tokens, (int) ev.active_steer_expert,
                         (int) eff_cfg.loop_grace_tokens);
                (void)bind_stage1_card(pend.seq, pend.card, ev.active_steer_expert);
            }
            if (ev.stage1_recovered) {
                RAD_INFO("think_loop_breaker: seq=%llu stage1_recovered think_tok=%lld",
                         (unsigned long long) pend.seq, (long long) ev.think_tokens);
                clear_stage1_for_seq(pend.seq, pend.card);
            }
            if (ev.stage2_entered) {
                think_loop_exits_.fetch_add(1, std::memory_order_relaxed);
                RAD_INFO("think_loop_breaker: seq=%llu soft_exit reason=%s think_tok=%lld "
                         "(span=%u rep=%u uniq4=%u/%u) -> arming smooth think_exit",
                         (unsigned long long) pend.seq, think_loop_reason_name(ev.reason),
                         (long long) ev.think_tokens, ev.matched_span, ev.matched_repeats,
                         ev.unique_4grams, ev.novelty_window);
                clear_stage1_for_seq(pend.seq, pend.card);
            }
        };

        /* KV preemption / re-prefill recovery: if a sequence re-prefilled after preemption while
         * still in Stage1Steer, `hc_cast_route` just wrote `base_route` to `seq_route[card]`;
         * re-bind `think_loop_steer_*` and re-queue `r_match` for the next decode step! */
        const bool was_stage1 = (tr.stage() == ThinkLoopStage::Stage1Steer);
        if (!think_loop_tail_buf_.empty()) {
            tr.push_committed_tokens(
                think_loop_tail_buf_.data(), think_loop_tail_buf_.size(), eff_cfg,
                pend.is_muse ? &muse_think_channel_ : nullptr, on_event);
        }
        if (tr.stage() == ThinkLoopStage::Stage1Steer &&
            (pend.is_prefill ||
             (was_stage1 && pend.card >= 0 && pend.card < kCastMaxSeqSlots &&
              (think_loop_steer_seq_[(size_t)pend.card] != pend.seq ||
               think_loop_base_route_seq_[(size_t)pend.card] != pend.seq)))) {
            if (!bind_stage1_card(pend.seq, pend.card, tr.active_steer_expert())) {
                /* Preemption + prefix-cache reuse skipped prefill-last routing (so `base_route`
                 * is unavailable for this card): clear any stale `think_loop_steer_seq_` bindings
                 * across all cards and exit Stage 1 cleanly so stale/foreign routes are never used. */
                clear_stage1_for_seq(pend.seq, pend.card);
                tr.state.stage               = ThinkLoopStage::Idle;
                tr.state.active_steer_expert = -1;
                tr.state.stage1_elapsed      = 0u;
                if (tr.state.stage1_episodes < 255u) ++tr.state.stage1_episodes;
            }
        }
    }
    think_loop_pending_.clear();

    bool any_loop_armed = false;
    for (const auto& kv : think_loop_states_) {
        if (kv.second.is_armed()) { any_loop_armed = true; break; }
    }
    if (any_loop_armed || !think_loop_route_writes_.empty()) {
        think_loop_any_active_ = true;
    }
}

void Engine::think_exit_commit_step(const StepPlan& plan, const StepOut& so,
                                    const Scheduler::StepResult& res) {
    if (think_exit_pending_.empty() && think_exit_force_pos_.empty()) return;
    static const bool trace = []() {
        const char* e = std::getenv("RADIANCE_CAST_TRACE");
        return e && *e && std::strcmp(e, "0") != 0;
    }();
    for (const ThinkExitPending& pend : think_exit_pending_) {
        const size_t i = pend.plan_idx;
        if (i >= plan.e.size()) continue;
        const StepEntry& e = plan.e[i];
        if (i < so.eos.size() && so.eos[i] && !(e.req && e.req->ignore_eos)) {
            think_exit_force_pos_.erase(pend.seq);
            continue;
        }
        uint64_t comm_out = 0;
        bool comm_live = true;
        if (sched_.committed_seq(pend.seq, &comm_out, &comm_live) && !comm_live) {
            think_exit_force_pos_.erase(pend.seq);
            continue;
        }
        int32_t committed[RAD_SCHED_MAX_SPEC + 1];
        int32_t row_idx[RAD_SCHED_MAX_SPEC + 1];
        int n_new = 0;
        const int32_t acc = (i < so.accepted.size()) ? std::max<int32_t>(0, so.accepted[i]) : 0;
        const int32_t* path = (!so.path.empty() && plan.spec_is_tree)
                                  ? so.path.data() + i * RAD_SCHED_MAX_SPEC
                                  : nullptr;
        for (int32_t j = 0; j < acc && n_new < RAD_SCHED_MAX_SPEC; ++j) {
            const int32_t d = path ? (path[j] - 1) : j;
            const int32_t ridx = path ? (j == 0 ? 0 : path[j - 1]) : j;
            if (d >= 0 && d < pend.n_draft) {
                row_idx[n_new]   = ridx;
                committed[n_new] = pend.draft[d];
                ++n_new;
            } else if (j < pend.n_draft) {
                row_idx[n_new]   = j;
                committed[n_new] = pend.draft[j];
                ++n_new;
            }
        }
        if (i < so.token.size()) {
            const int32_t bonus_ridx = (path && acc > 0) ? path[acc - 1] : acc;
            row_idx[n_new]   = bonus_ridx;
            committed[n_new] = so.token[i];
            ++n_new;
        }

        const uint8_t next_fp = cast_think_exit_advance_force_pos(
            pend.span, pend.prev_force_pos, pend.base_rc, pend.full_force_mask,
            committed, n_new, row_idx);
        if (next_fp > 0) {
            think_exit_force_pos_[pend.seq] = next_fp;
        } else {
            think_exit_force_pos_.erase(pend.seq);
        }
        if (trace && (pend.prev_force_pos != next_fp || next_fp > 0)) {
            RAD_INFO("cast trace: think_exit seq=%llu force_pos %u -> %u (n_new=%d, len=%d)",
                     (unsigned long long) pend.seq, (unsigned) pend.prev_force_pos,
                     (unsigned) next_fp, n_new, pend.span.effective_close_len());
        }
    }
    think_exit_pending_.clear();
    if (res.n_finished > 0 && !think_exit_force_pos_.empty()) {
        for (auto it = think_exit_force_pos_.begin(); it != think_exit_force_pos_.end(); ) {
            uint64_t comm_out = 0;
            bool comm_live = true;
            if (sched_.committed_seq(it->first, &comm_out, &comm_live) && !comm_live)
                it = think_exit_force_pos_.erase(it);
            else
                ++it;
        }
    }
}

#ifdef RAD_OMNI_ONLY
/* OMNI-ONLY — DO NOT UPSTREAM (Omni-Only: true (do not upstream)):
 * v3.3.0 Arm B2-Net Thinking-Only Loop Breaker & Universal Remaining-Budget Safety Net.
 * Runs right after stage_think_exit_rows() so any row already forced by HATS think_exit=1
 * is respected without duplication or double-counting. */
void Engine::stage_think_loop_guard_rows(const StepPlan& plan, const StepOut& so) {
    think_loop_guard_pending_.clear();
    if (!think_loop_guard_cfg_.any_enabled() || score_only_ || embedding_) {
        think_loop_guard_any_active_ = false;
        return;
    }
    if (so.n_rows <= 0) {
        bool any_sync = false;
        for (const auto& kv : think_loop_guard_states_) {
            if (kv.second.needs_sync_step()) { any_sync = true; break; }
        }
        think_loop_guard_any_active_ = any_sync;
        return;
    }

    const int64_t pipe_lead = 3 * (int64_t)RAD_SCHED_MAX_SPEC + 16;
    const bool is_muse_model = (is_muse_chat_fmt_ || muse_think_channel_.valid());
    bool any_active = false;
    std::vector<ThinkGuardRowAction> actions;

    for (size_t i = 0; i < plan.e.size(); ++i) {
        const StepEntry& e = plan.e[i];
        if (!e.produces_token || i >= so.first_row.size() || so.first_row[i] < 0) continue;
        const Request* r = e.req;
        if (!r || r->state != ReqState::Running) continue;

        ThinkLoopGuardSeq& guard = think_loop_guard_states_[e.seq];
        if (!guard.initialized()) {
            const bool effort_off = think_guard_effort_is_off(r->reasoning_effort);
            if (is_muse_model) {
                guard.init_muse(muse_think_channel_, r->prompt, effort_off,
                                think_loop_guard_cfg_.loop_breaker_enabled);
            } else {
                ReasoningSpan span = think_guard_resolve_span(
                    r->sp.reasoning, think_loop_guard_default_span_, meta_.n_vocab);
                /* Always allow prompt-open probing (not gated on `!has_close_seq()`) so both
                 * normal chat templates and assistant `<think>\n...` prefills enter `InThink`
                 * cleanly while closed `<think>...</think>` prompts stay `Disabled`.
                 * For assistant prefills (`add_generation_prompt == false`), do not inherit a
                 * fallback `default_span_.starts_open = true` when an explicit opener exists; let
                 * `continued_text` + prompt scan decide authoritatively. */
                const bool is_prefill = r->is_assistant_prefill || !r->cast_continued_text.empty();
                if (is_prefill && !r->sp.reasoning.starts_open && span.effective_open_len() > 0) {
                    span.starts_open = false;
                }
                const bool probe_prompt_open = true;
                const bool deep_prompt_scan  = !r->sp.reasoning.has_close_seq() || is_prefill;
                guard.init_span(span, r->prompt, probe_prompt_open, effort_off,
                                think_loop_guard_cfg_.loop_breaker_enabled,
                                deep_prompt_scan,
                                r->cast_continued_text,
                                think_loop_guard_open_tag_,
                                think_loop_guard_close_tag_);
            }
        }
        guard.set_last_max_tokens((int64_t)r->max_tokens);
        if (guard.phase() == ThinkGuardPhase::Disabled ||
            guard.phase() == ThinkGuardPhase::ExitedThink) {
            continue;
        }

        const CastMuseChannelInfo* muse_ptr = is_muse_model ? &muse_think_channel_ : nullptr;
        guard.sync_committed(r->output, think_loop_guard_cfg_, muse_ptr);
        if (guard.phase() == ThinkGuardPhase::ExitedThink) continue;

        const int n_pos = 1 + std::max<int>(0, e.n_spec);
        const int32_t* raw_draft = e.draft ? e.draft : r->draft;
        const int raw_ndraft     = (int)(e.draft ? e.n_draft : r->n_draft);
        const bool host_drafts_available = !e.dev && raw_draft != nullptr && raw_ndraft > 0;
        const int32_t* draft_toks = host_drafts_available ? raw_draft : nullptr;
        const int n_draft = host_drafts_available
                                ? std::min<int>(raw_ndraft, RAD_SCHED_MAX_SPEC)
                                : 0;
        const int32_t* draft_par = (host_drafts_available && plan.spec_is_tree)
                                       ? (e.draft ? e.draft_parent : r->draft_parent)
                                       : nullptr;

        actions.clear();
        ThinkGuardStepPlan sp{};
        const bool forced_here = guard.plan_step(
            think_loop_guard_cfg_, muse_ptr,
            (int64_t)r->output.size(), (int64_t)r->max_tokens,
            so.first_row[i], n_pos,
            draft_toks, n_draft, draft_par,
            plan.spec_is_tree, host_drafts_available,
            &actions, &sp);

        bool any_emitted = false;
        bool deduped = false;
        for (const ThinkGuardRowAction& act : actions) {
            bool already_forced = false;
            for (const Sampler::ForcedRow& fr : think_exit_forced_) {
                if (fr.row == act.row) { already_forced = true; break; }
            }
            const int local_k = act.row - so.first_row[i];
            if (already_forced) {
                /* HATS think_exit=1 already owns this forced close row -> zero double-count. */
                if (local_k >= 0 && local_k < kThinkGuardMaxPos) {
                    sp.row_forced[local_k] = false;
                    sp.row_final[local_k]  = false;
                    deduped = true;
                }
                continue;
            }
            think_exit_forced_.push_back(Sampler::ForcedRow{ act.row, act.tok });
            any_emitted = true;
        }
        if (deduped) sp.recompute_flags();

        const bool near = guard.near_trigger_boundary(
            (int64_t)r->output.size(), (int64_t)r->max_tokens, pipe_lead, think_loop_guard_cfg_);
        guard.set_near_boundary(near);
        if (forced_here || any_emitted || guard.needs_sync_step()) {
            any_active = true;
        }

        ThinkLoopGuardPending pend{};
        pend.seq                   = e.seq;
        pend.plan_idx              = i;
        pend.base_out_len          = r->output.size();
        pend.is_muse               = is_muse_model;
        pend.host_drafts_available = host_drafts_available;
        pend.n_draft               = n_draft;
        for (int d = 0; d < n_draft; ++d) pend.draft[d] = draft_toks[d];
        pend.step_plan             = sp;
        think_loop_guard_pending_.push_back(pend);
    }

    if (!any_active) {
        for (const auto& kv : think_loop_guard_states_) {
            if (kv.second.needs_sync_step()) { any_active = true; break; }
        }
    }
    think_loop_guard_any_active_ = any_active;
}

void Engine::think_loop_guard_pre_commit(const StepPlan& plan, const StepOut& so) {
    if (think_loop_guard_pending_.empty()) return;
    for (const ThinkLoopGuardPending& pend : think_loop_guard_pending_) {
        if (!pend.step_plan.any_final) continue;
        const size_t i = pend.plan_idx;
        if (i >= plan.e.size()) continue;
        const StepEntry& e = plan.e[i];
        if (!e.req || !e.req->sink) continue;

        const int32_t acc = (i < so.accepted.size())
                                ? std::clamp<int32_t>(so.accepted[i], 0, RAD_SCHED_MAX_SPEC)
                                : 0;
        const int32_t* path =
            (!so.path.empty() && plan.spec_is_tree &&
             (i + 1u) * (size_t)RAD_SCHED_MAX_SPEC <= so.path.size())
                ? so.path.data() + i * RAD_SCHED_MAX_SPEC
                : nullptr;
        bool marked = false;
        for (int32_t j = 0; j < acc; ++j) {
            const int32_t ridx = path ? (j == 0 ? 0 : path[j - 1]) : j;
            if (ridx < 0 || ridx >= kThinkGuardMaxPos) continue;
            if (!pend.step_plan.row_final[ridx]) continue;
            bool tok_ok = false;
            if (pend.host_drafts_available) {
                const int32_t d = path ? (path[j] - 1) : j;
                if (d >= 0 && d < pend.n_draft)
                    tok_ok = (pend.draft[d] == pend.step_plan.row_forced_tok[ridx]);
            } else if (ridx == 0) {
                /* On-device draft 0 was accepted against forced row 0 (Server also verifies
                 * `!g.think.inside()` before bypassing Layer-2 code-fence lookahead). */
                tok_ok = true;
            }
            if (tok_ok) {
                server::sink_forced_think_close_pos(
                    e.req->sink, static_cast<int64_t>(pend.base_out_len + (size_t)j + 1u));
                marked = true;
                break;
            }
        }
        if (!marked && i < so.token.size()) {
            const int32_t bonus_ridx = (path && acc > 0) ? path[acc - 1] : acc;
            if (bonus_ridx >= 0 && bonus_ridx < kThinkGuardMaxPos &&
                pend.step_plan.row_final[bonus_ridx] &&
                so.token[i] == pend.step_plan.row_forced_tok[bonus_ridx]) {
                server::sink_forced_think_close_pos(
                    e.req->sink, static_cast<int64_t>(pend.base_out_len + (size_t)acc + 1u));
            }
        }
    }
}

void Engine::think_loop_guard_commit_step(const StepPlan& plan, const StepOut& so,
                                          const Scheduler::StepResult& /*res*/) {
    if (!think_loop_guard_cfg_.any_enabled() || score_only_ || embedding_) {
        think_loop_guard_pending_.clear();
        think_loop_guard_any_active_ = false;
        return;
    }

    const int64_t pipe_lead = 3 * (int64_t)RAD_SCHED_MAX_SPEC + 16;
    const bool is_muse_model = (is_muse_chat_fmt_ || muse_think_channel_.valid());
    const CastMuseChannelInfo* default_muse_ptr = is_muse_model ? &muse_think_channel_ : nullptr;

    auto record_event = [&](uint64_t seq, const ThinkGuardCommitEvent& ev) {
        if (ev.closed_by != ThinkGuardTrigger::None) {
            switch (ev.closed_by) {
                case ThinkGuardTrigger::VerbatimLoop:
                case ThinkGuardTrigger::LowNoveltyLoop:
                    think_loop_breaks_.fetch_add(1, std::memory_order_relaxed);
                    break;
                case ThinkGuardTrigger::SafetyNet:
                    think_safety_net_closes_.fetch_add(1, std::memory_order_relaxed);
                    break;
                case ThinkGuardTrigger::SoftCeiling:
                    think_ceiling_closes_.fetch_add(1, std::memory_order_relaxed);
                    break;
                case ThinkGuardTrigger::None:
                    break;
            }
            RAD_INFO("think_loop_guard: seq=%llu forced_close reason=%s think_tok=%lld",
                     (unsigned long long)seq,
                     think_guard_trigger_name(ev.closed_by),
                     (long long)ev.think_tokens);
        } else if (ev.latched != ThinkGuardTrigger::None && !ev.exited_think) {
            RAD_INFO("think_loop_guard: seq=%llu latched reason=%s think_tok=%lld "
                     "(span=%u rep=%u uniq4=%u/509)",
                     (unsigned long long)seq,
                     think_guard_trigger_name(ev.latched),
                     (long long)ev.think_tokens,
                     ev.matched_span, ev.matched_repeats, ev.unique_4grams);
        }
    };

    if (!think_loop_guard_pending_.empty()) {
        for (const ThinkLoopGuardPending& pend : think_loop_guard_pending_) {
            auto it = think_loop_guard_states_.find(pend.seq);
            if (it == think_loop_guard_states_.end()) continue;
            ThinkLoopGuardSeq& guard = it->second;

            const size_t i = pend.plan_idx;
            int32_t step_toks[kThinkGuardMaxPos];
            int32_t row_idx[kThinkGuardMaxPos];
            int n_step = 0;

            const int32_t acc = (i < so.accepted.size())
                                    ? std::clamp<int32_t>(so.accepted[i], 0, RAD_SCHED_MAX_SPEC)
                                    : 0;
            const int32_t* path =
                (!so.path.empty() && plan.spec_is_tree &&
                 (i + 1u) * (size_t)RAD_SCHED_MAX_SPEC <= so.path.size())
                    ? so.path.data() + i * RAD_SCHED_MAX_SPEC
                    : nullptr;
            for (int32_t j = 0; j < acc && n_step < RAD_SCHED_MAX_SPEC; ++j) {
                const int32_t d    = path ? (path[j] - 1) : j;
                const int32_t ridx = path ? (j == 0 ? 0 : path[j - 1]) : j;
                row_idx[n_step]    = ridx;
                step_toks[n_step]  = (pend.host_drafts_available && d >= 0 && d < pend.n_draft)
                                         ? pend.draft[d] : -1;
                ++n_step;
            }
            if (i < so.token.size() && n_step < kThinkGuardMaxPos) {
                const int32_t bonus_ridx = (path && acc > 0) ? path[acc - 1] : acc;
                row_idx[n_step]   = bonus_ridx;
                step_toks[n_step] = so.token[i];
                ++n_step;
            }

            size_t total_out = 0;
            const bool live = sched_.copy_output_tail(pend.seq, guard.output_seen(),
                                                      &think_loop_guard_tail_buf_, &total_out);
            const CastMuseChannelInfo* muse_ptr = pend.is_muse ? &muse_think_channel_ : nullptr;
            ThinkGuardCommitEvent ev{};

            if (live && !think_loop_guard_tail_buf_.empty()) {
                const int n_tail = (int)think_loop_guard_tail_buf_.size();
                /* Pair tail tokens with exact computed step row indices (preserving tree row_idx
                 * even when e.dev == true). */
                const int32_t* rows_ptr = (n_tail <= n_step) ? row_idx : nullptr;
                ev = guard.commit_tokens(think_loop_guard_tail_buf_.data(), n_tail, rows_ptr,
                                         rows_ptr ? &pend.step_plan : nullptr,
                                         think_loop_guard_cfg_, muse_ptr);
            } else if (!live && n_step > 0 && pend.host_drafts_available) {
                ev = guard.commit_tokens(step_toks, n_step, row_idx, &pend.step_plan,
                                         think_loop_guard_cfg_, muse_ptr);
            } else if (!live && n_step == 1 && step_toks[0] >= 0) {
                ev = guard.commit_tokens(step_toks, 1, row_idx, &pend.step_plan,
                                         think_loop_guard_cfg_, muse_ptr);
            } else if (!live && !pend.host_drafts_available && acc >= 1 &&
                       pend.step_plan.row_forced[0]) {
                /* On-device draft 0 matched forced row 0 and a later token finished the seq:
                 * synthesize token 0 so forced-close telemetry is preserved cleanly. */
                const int32_t ftok0 = pend.step_plan.row_forced_tok[0];
                const int32_t r0    = 0;
                ev = guard.commit_tokens(&ftok0, 1, &r0, &pend.step_plan,
                                         think_loop_guard_cfg_, muse_ptr);
            }

            record_event(pend.seq, ev);
            if (live) {
                const bool near = guard.near_trigger_boundary(
                    (int64_t)total_out, guard.last_max_tokens(), pipe_lead, think_loop_guard_cfg_);
                guard.set_near_boundary(near);
            }
        }
        think_loop_guard_pending_.clear();
    } else if (!think_loop_guard_states_.empty()) {
        /* Defensive fallback for pipelined steps that bypassed stage_think_loop_guard_rows():
         * ingest committed tokens for every live tracked sequence in plan.e and refresh boundary. */
        for (const StepEntry& e : plan.e) {
            if (!e.produces_token) continue;
            auto it = think_loop_guard_states_.find(e.seq);
            if (it == think_loop_guard_states_.end()) continue;
            ThinkLoopGuardSeq& guard = it->second;
            if (guard.phase() == ThinkGuardPhase::Disabled ||
                guard.phase() == ThinkGuardPhase::ExitedThink) {
                continue;
            }
            size_t total_out = 0;
            const bool live = sched_.copy_output_tail(e.seq, guard.output_seen(),
                                                      &think_loop_guard_tail_buf_, &total_out);
            if (!live) continue;
            if (!think_loop_guard_tail_buf_.empty()) {
                const ThinkGuardCommitEvent ev = guard.commit_tokens(
                    think_loop_guard_tail_buf_.data(), (int)think_loop_guard_tail_buf_.size(),
                    nullptr, nullptr, think_loop_guard_cfg_,
                    guard.is_muse() ? default_muse_ptr : nullptr);
                record_event(e.seq, ev);
            }
            const bool near = guard.near_trigger_boundary(
                (int64_t)total_out, guard.last_max_tokens(), pipe_lead, think_loop_guard_cfg_);
            guard.set_near_boundary(near);
        }
    }

    bool any_sync = false;
    for (const auto& kv : think_loop_guard_states_) {
        if (kv.second.needs_sync_step()) { any_sync = true; break; }
    }
    think_loop_guard_any_active_ = any_sync;
}

/* ------------------------------------------------------------------ state_edit (OMNI-ONLY) */
int Engine::state_edit_bringup() {
    state_edit_fini();
    if (cfg_.state_edit_path.empty() || score_only_ || embedding_) return RAD_OK;
    if (ranks_.empty() || !ranks_[0] || !reg_) return RAD_E_STATE;

    /* Discover the trunk RAD_KV_LINEAR recurrent state group (`kv_gdn_state` or `kv_gdp_state`). */
    const Program& prog0 = ranks_[0]->program;
    int32_t target_grp = -1;
    for (size_t gi = 0; gi < prog0.kv_groups.size(); ++gi) {
        const KVGroupInfo& kg = prog0.kv_groups[gi];
        if (kg.drafter || kg.decl.kind != RAD_KV_LINEAR) continue;
        if (kg.name == "kv_gdn_state" || kg.name == "kv_gdp_state") {
            target_grp = static_cast<int32_t>(gi);
            break;
        }
    }
    if (target_grp < 0) {
        RAD_ERR("state_edit: --state-edit '%s' requires a GDN/GDP recurrent state group "
                "(kv_gdn_state or kv_gdp_state), which this model does not declare",
                cfg_.state_edit_path.c_str());
        return RAD_E_UNSUPPORTED;
    }

    std::string err;
    const int lrc = state_edit_adapter_.load(cfg_.state_edit_path, &err);
    if (lrc != RAD_OK) {
        RAD_ERR("%s", err.empty() ? "state_edit: failed to load adapter" : err.c_str());
        state_edit_fini();
        return lrc;
    }

    const KVGroupInfo& kvg0 = prog0.kv_groups[static_cast<size_t>(target_grp)];
    if (kvg0.decl.state_dim[0] != state_edit_adapter_.head_v ||
        kvg0.decl.state_dim[1] != state_edit_adapter_.head_k) {
        RAD_ERR("state_edit: state head dims mismatch: model has [%lld, %lld], adapter has [%lld, %lld]",
                (long long)kvg0.decl.state_dim[0], (long long)kvg0.decl.state_dim[1],
                (long long)state_edit_adapter_.head_v, (long long)state_edit_adapter_.head_k);
        state_edit_fini();
        return RAD_E_SHAPE;
    }

    /* Map adapter layers to pool layer indices [0..kvg0.layers.size()-1]. */
    std::unordered_map<int32_t, int32_t> global_to_pool;
    for (size_t pi = 0; pi < kvg0.layers.size(); ++pi) {
        global_to_pool[kvg0.layers[pi]] = static_cast<int32_t>(pi);
    }
    state_edit_pool_layers_.clear();
    if (!state_edit_adapter_.layers.empty()) {
        state_edit_pool_layers_.reserve(state_edit_adapter_.layers.size());
        for (int32_t gl : state_edit_adapter_.layers) {
            auto it = global_to_pool.find(gl);
            if (it == global_to_pool.end()) {
                RAD_ERR("state_edit: adapter layer %d is not a recurrent layer in %s",
                        (int)gl, kvg0.name.c_str());
                state_edit_fini();
                return RAD_E_SHAPE;
            }
            state_edit_pool_layers_.push_back(it->second);
        }
    } else {
        if (static_cast<int64_t>(kvg0.layers.size()) != state_edit_adapter_.n_layers) {
            RAD_ERR("state_edit: adapter layer count (%lld) does not match %s layer count (%zu)",
                    (long long)state_edit_adapter_.n_layers, kvg0.name.c_str(), kvg0.layers.size());
            state_edit_fini();
            return RAD_E_SHAPE;
        }
        state_edit_pool_layers_.resize(kvg0.layers.size());
        for (size_t pi = 0; pi < kvg0.layers.size(); ++pi)
            state_edit_pool_layers_[pi] = static_cast<int32_t>(pi);
    }

    state_edit_first_pool_layer_  = state_edit_pool_layers_.empty() ? 0 : state_edit_pool_layers_[0];
    state_edit_contiguous_layers_ = true;
    for (size_t i = 0; i < state_edit_pool_layers_.size(); ++i) {
        if (state_edit_pool_layers_[i] != state_edit_first_pool_layer_ + static_cast<int32_t>(i)) {
            state_edit_contiguous_layers_ = false;
            break;
        }
    }

    /* Compute and verify per-rank TP head spans and total head count (no overlap or gaps). */
    int64_t total_heads = 0;
    int64_t running_off = 0;
    std::vector<uint8_t> head_covered(static_cast<size_t>(state_edit_adapter_.n_head_all), 0);
    const int pref_domain = (reg_ && reg_->no_device_code()) ? RAD_DOMAIN_HOST : RAD_DOMAIN_DEVICE;
    state_edit_ranks_.assign(ranks_.size(), StateEditRankDev{});

    for (size_t ri = 0; ri < ranks_.size(); ++ri) {
        auto& rk = ranks_[ri];
        if (!rk || static_cast<size_t>(target_grp) >= rk->program.kv_groups.size()) {
            state_edit_fini();
            return RAD_E_STATE;
        }
        const KVGroupInfo& kg = rk->program.kv_groups[static_cast<size_t>(target_grp)];
        const int64_t n_local = kg.decl.n_head_kv;
        const int64_t h_off   = (kg.head_off >= 0) ? kg.head_off : running_off;
        running_off += n_local;
        total_heads += n_local;
        if (n_local <= 0 || h_off < 0 || h_off > state_edit_adapter_.n_head_all ||
            n_local > state_edit_adapter_.n_head_all - h_off) {
            RAD_ERR("state_edit: rank %zu head span [%lld, +%lld) exceeds adapter heads %lld",
                    ri, (long long)h_off, (long long)n_local,
                    (long long)state_edit_adapter_.n_head_all);
            state_edit_fini();
            return RAD_E_SHAPE;
        }
        for (int64_t h = h_off; h < h_off + n_local; ++h) {
            if (head_covered[static_cast<size_t>(h)]) {
                RAD_ERR("state_edit: overlapping TP head %lld across ranks", (long long)h);
                state_edit_fini();
                return RAD_E_SHAPE;
            }
            head_covered[static_cast<size_t>(h)] = 1;
        }

        Geometry geom;
        geom.set_i("n_layers", state_edit_contiguous_layers_ ? state_edit_adapter_.n_layers : 1);
        geom.set_i("n_head",   n_local);
        geom.set_i("head_v",   state_edit_adapter_.head_v);
        geom.set_i("head_k",   state_edit_adapter_.head_k);
        const KernelRow* krow = reg_->select("recurrent_state_edit", geom, pref_domain, nullptr, false);
        if (!krow && pref_domain == RAD_DOMAIN_DEVICE) {
            RAD_ERR("state_edit: no device kernel resolved for op 'recurrent_state_edit'");
            state_edit_fini();
            return RAD_E_UNSUPPORTED;
        }
        if (!krow || !krow->info) {
            RAD_ERR("state_edit: no kernel resolved for op 'recurrent_state_edit'");
            state_edit_fini();
            return RAD_E_UNSUPPORTED;
        }

        std::vector<float> h_bias, h_gain;
        const int src_rc = state_edit_adapter_.slice_for_rank(h_off, n_local, &h_bias, &h_gain);
        if (src_rc != RAD_OK) {
            state_edit_fini();
            return src_rc;
        }

        const int64_t b_bytes = static_cast<int64_t>(h_bias.size() * sizeof(float));
        const int64_t g_bytes = static_cast<int64_t>(h_gain.size() * sizeof(float));
        if (rad_dev_set(rk->device) < 0) {
            state_edit_fini();
            return RAD_E_DEVICE;
        }
        void* d_b = rad_dev_alloc(b_bytes, RAD_MEM_DEVICE);
        void* d_g = rad_dev_alloc(g_bytes, RAD_MEM_DEVICE);
        if (!d_b || !d_g) {
            if (d_b) rad_dev_free(d_b, RAD_MEM_DEVICE);
            if (d_g) rad_dev_free(d_g, RAD_MEM_DEVICE);
            state_edit_fini();
            return RAD_E_NOMEM;
        }

        RadStream upload_s = nullptr;
        int up_rc = rad_stream_create(&upload_s, 0);
        if (up_rc >= 0) up_rc = rad_memcpy_async(d_b, h_bias.data(), b_bytes, upload_s);
        if (up_rc >= 0) up_rc = rad_memcpy_async(d_g, h_gain.data(), g_bytes, upload_s);
        if (up_rc >= 0) up_rc = rad_stream_sync(upload_s);
        if (upload_s) rad_stream_destroy(upload_s);
        if (up_rc < 0) {
            rad_dev_free(d_b, RAD_MEM_DEVICE);
            rad_dev_free(d_g, RAD_MEM_DEVICE);
            RAD_ERR("state_edit: failed to upload adapter buffers to rank %zu: %s",
                    ri, rad_strerror(up_rc));
            state_edit_fini();
            return up_rc;
        }

        state_edit_ranks_[ri] = StateEditRankDev{
            rk->device, d_b, d_g, h_off, n_local, krow->info
        };
    }
    if (!ranks_.empty() && ranks_[0]) (void)rad_dev_set(ranks_[0]->device);

    if (total_heads != state_edit_adapter_.n_head_all) {
        RAD_ERR("state_edit: total rank heads (%lld) != adapter heads (%lld)",
                (long long)total_heads, (long long)state_edit_adapter_.n_head_all);
        state_edit_fini();
        return RAD_E_SHAPE;
    }

    const float eff_scale = state_edit_adapter_.base_scale * cfg_.state_edit_scale;
    const float eps       = state_edit_adapter_.epsilon;
    if (!std::isfinite(eff_scale) || eff_scale < 0.0f || !std::isfinite(eps) || eps < 0.0f) {
        RAD_ERR("state_edit: non-finite or negative effective scale (%.6g) or epsilon (%.6g)",
                (double)eff_scale, (double)eps);
        state_edit_fini();
        return RAD_E_INVAL;
    }
    state_edit_kv_group_  = target_grp;
    state_edit_eff_scale_ = eff_scale;
    state_edit_eps_       = eps;
    state_edit_tracker_.clear();
    state_edit_tracker_.configure(cfg_.state_edit_route_gate, cfg_.state_edit_skip_nothink,
                                  cfg_.state_edit_routes);
    state_edit_active_    = true;
    state_edit_applied_count_.store(0, std::memory_order_relaxed);

    if (cfg_.state_edit_route_gate) {
        if (cvec_.has_cast()) {
            cast_cfg_.track_state_edit_route = true;
        } else {
            RAD_WARN("state_edit: --state-edit-route-gate on requested without a loaded CAST "
                     "router; route-gated edits will stay inactive (fail-closed)");
        }
    }

    /* Release host float copies now that per-rank device copies are uploaded. */
    state_edit_adapter_.bias_vk.clear();
    state_edit_adapter_.bias_vk.shrink_to_fit();
    state_edit_adapter_.gain.clear();
    state_edit_adapter_.gain.shrink_to_fit();

    RAD_INFO("state_edit: ACTIVE %s (%lld layers, %lld heads, %lldx%lld, eff_scale=%.4g, "
             "eps=%.1e, route_gate=%s[%s], skip_nothink=%s, kv_group=%s, batched=%d, kernel=%s)",
             state_edit_adapter_.adapter_name.c_str(),
             (long long)state_edit_adapter_.n_layers,
             (long long)state_edit_adapter_.n_head_all,
             (long long)state_edit_adapter_.head_v,
             (long long)state_edit_adapter_.head_k,
             (double)state_edit_eff_scale_,
             (double)state_edit_eps_,
             cfg_.state_edit_route_gate ? "on" : "off",
             cfg_.state_edit_routes.c_str(),
             cfg_.state_edit_skip_nothink ? "on" : "off",
             kvg0.name.c_str(),
             state_edit_contiguous_layers_ ? 1 : 0,
             state_edit_ranks_[0].kernel ? state_edit_ranks_[0].kernel->name : "none");
    return RAD_OK;
}

void Engine::state_edit_fini() {
    for (StateEditRankDev& rk : state_edit_ranks_) {
        if ((rk.bias_dev || rk.gain_dev) && rad_dev_set(rk.device) >= 0) {
            if (rk.bias_dev) { rad_dev_free(rk.bias_dev, RAD_MEM_DEVICE); rk.bias_dev = nullptr; }
            if (rk.gain_dev) { rad_dev_free(rk.gain_dev, RAD_MEM_DEVICE); rk.gain_dev = nullptr; }
        }
    }
    if (!ranks_.empty() && ranks_[0]) (void)rad_dev_set(ranks_[0]->device);
    state_edit_ranks_.clear();
    state_edit_adapter_.clear();
    state_edit_tracker_.clear();
    state_edit_pool_layers_.clear();
    state_edit_kv_group_          = -1;
    state_edit_contiguous_layers_ = false;
    state_edit_first_pool_layer_  = 0;
    state_edit_eff_scale_         = 0.0f;
    state_edit_eps_               = 1e-12f;
    state_edit_active_            = false;
}

bool Engine::state_edit_pending_in_plan(const StepPlan& plan) const {
    if (!state_edit_active_ || state_edit_eff_scale_ == 0.0f) return false;
    for (const StepEntry& e : plan.e) {
        if (!e.is_prefill || !e.produces_token || !e.req) continue;
        if (e.req->parcel_out || e.req->embed) continue;
        if (!state_edit_tracker_.has_applied(e.seq)) return true;
    }
    return false;
}

void Engine::state_edit_prepare_step(const StepPlan& plan) {
    if (!state_edit_active_) return;
    for (const StepEntry& e : plan.e) {
        if (e.is_prefill)
            state_edit_tracker_.on_prefill_chunk(e.seq, e.ctx_len, e.ckpt_restore >= 0);
    }
}

int Engine::state_edit_post_commit(const StepPlan& plan, bool have_tp_lock,
                                   const std::vector<int>& tp_cards, bool* out_launched) {
    if (out_launched) *out_launched = false;
    if (!state_edit_active_ || state_edit_eff_scale_ == 0.0f || state_edit_kv_group_ < 0 ||
        ranks_.empty() || !ranks_[0])
        return RAD_OK;

    struct PendingEdit {
        uint64_t seq  = 0;
        int32_t  slot = -1;
    };
    std::vector<PendingEdit> edits;
    sched_.locked([&]() -> int {
        for (const StepEntry& e : plan.e) {
            if (!e.is_prefill || !e.produces_token) continue;
            /* Resolve via Scheduler's live table (never dereference e.req after commit()). */
            const Request* r = sched_.live_req_locked(e.slot, e.seq);
            const bool is_running = (r != nullptr && r->state == ReqState::Running);
            if (!is_running) {
                state_edit_tracker_.on_finish(e.seq);
                continue;
            }
            /* Skip disaggregated prefill parcels (exported async by export_pump_loop) & embeds. */
            if (r->parcel_out || r->embed) continue;

            ReasoningSpan rspan = r->sp.reasoning;
            if (!rspan.has_close_seq()) {
                if (cast_cfg_.explicit_reasoning.has_close_seq())
                    rspan.copy_close_from(cast_cfg_.explicit_reasoning, /*update_single=*/true);
                else if (cast_cfg_.default_reasoning.has_close_seq())
                    rspan.copy_close_from(cast_cfg_.default_reasoning, /*update_single=*/true);
                else if (loop_breaker_default_span_.has_close_seq())
                    rspan.copy_close_from(loop_breaker_default_span_, /*update_single=*/true);
            }
            if (rspan.effective_open_len() == 0) {
                if (cast_cfg_.explicit_reasoning.effective_open_len() > 0)
                    rspan.copy_open_from(cast_cfg_.explicit_reasoning, /*update_single=*/true);
                else if (cast_cfg_.default_reasoning.effective_open_len() > 0)
                    rspan.copy_open_from(cast_cfg_.default_reasoning, /*update_single=*/true);
                else if (loop_breaker_default_span_.effective_open_len() > 0)
                    rspan.copy_open_from(loop_breaker_default_span_, /*update_single=*/true);
            }
            const bool think_off =
                (r->reasoning_effort == "off" || r->reasoning_effort == "none" ||
                 reasoning_prompt_closed_think(r->prompt, rspan));
            if (!state_edit_tracker_.should_apply(e.seq, e.is_prefill, e.produces_token,
                                                  is_running, think_off, cvec_.cast_route_names)) {
                continue;
            }
            const int32_t slot = ranks_[0]->kv.state_slot(e.seq, state_edit_kv_group_);
            if (slot >= 0) edits.push_back(PendingEdit{ e.seq, slot });
        }
        return RAD_OK;
    });

    if (edits.empty()) return RAD_OK;

    /* Acquire TP card gate locally if step_loop already released it before commit.
     * Invariant: if local_lock is held and ANY rank launched GPU work, drain all streams
     * before releasing local_lock on EVERY exit path (including partial multi-rank failure). */
    std::optional<TpStepLock> local_lock;
    if (!have_tp_lock && !tp_cards.empty()) local_lock.emplace(tp_cards, true);

    bool any_launched = false;
    int  err_rc       = RAD_OK;
    for (const PendingEdit& pe : edits) {
        for (size_t ri = 0; ri < ranks_.size(); ++ri) {
            auto& rk = ranks_[ri];
            const KVGroupPlan* gp = rk->kv.plan(state_edit_kv_group_);
            if (!gp || !gp->base) { err_rc = RAD_E_STATE; break; }
            void* st0 = rk->kv.state_ptr(state_edit_kv_group_, 0, pe.slot);
            if (!st0) { err_rc = RAD_E_STATE; break; }
            if (ranks_.size() > 1 && rad_dev_set(rk->device) < 0) { err_rc = RAD_E_DEVICE; break; }
            bool rank_launched = false;
            const int rc = state_edit_launch_rank(
                state_edit_ranks_[ri], st0, gp->dtype, gp->layer_stride(),
                state_edit_adapter_.head_v, state_edit_adapter_.head_k,
                state_edit_pool_layers_, state_edit_contiguous_layers_,
                state_edit_first_pool_layer_, state_edit_eff_scale_, state_edit_eps_,
                rk->ctx.stream(), &rank_launched);
            if (rank_launched) any_launched = true;
            if (rc != RAD_OK) {
                RAD_ERR("state_edit: rank %zu launch failed for seq=%llu slot=%d: %s",
                        ri, (unsigned long long)pe.seq, (int)pe.slot, rad_strerror(rc));
                err_rc = rc;
                break;
            }
        }
        if (ranks_.size() > 1) (void)rad_dev_set(ranks_[0]->device);
        if (err_rc != RAD_OK) break;
        state_edit_tracker_.mark_applied(pe.seq);
        state_edit_applied_count_.fetch_add(1, std::memory_order_relaxed);
    }

    /* Drain whenever we own local_lock OR on any error after launching GPU work (so fail_loop
     * teardown and TP gate release can never race in-flight state-edit kernels). */
    if (any_launched && (local_lock || err_rc != RAD_OK)) {
        const int drc = drain_streams();
        if (drc < 0)
            fatal("state_edit: refusing to release TP gate after a failed device drain (%s)",
                  rad_strerror(drc));
    }
    if (out_launched) *out_launched = (err_rc == RAD_OK) && any_launched && !local_lock;
    return err_rc;
}
#endif /* RAD_OMNI_ONLY */

static void publish_cast_route_events(const ControlVector& cvec,
                                      Scheduler& sched,
                                      const std::vector<CastRouteEvent>& route_events,
                                      const int32_t* routes_h, const int32_t* out_routes_h,
                                      const float* ood_h, bool has_ood, bool has_out,
                                      bool cast_trace_on, CastOutRouteCache* out_cache,
                                      const std::string& profile_id = "",
                                      bool route_sampling_enabled = false,
                                      const std::function<bool(const SamplingParams&)>& admit_fn = nullptr,
                                      int32_t* base_route_by_card = nullptr,
                                      uint64_t* base_route_seq_by_card = nullptr,
                                      uint64_t* steer_seq_by_card = nullptr,
                                      int32_t* steer_phase_by_card = nullptr
#ifdef RAD_OMNI_ONLY
                                      , StateEditSeqTracker* state_edit_tracker = nullptr
#endif
                                      ) {
    for (const CastRouteEvent& ev : route_events) {
        const int32_t card = ev.card;
        if (card < 0 || card >= kCastMaxSeqSlots) continue;
        if (has_out && out_routes_h && ev.cache_output_route &&
            ev.last_user_hash != 0 && out_cache) {
            out_cache->put(ev.last_user_hash, out_routes_h[card]);
        }
        const int32_t raw = routes_h[card];
        if (base_route_by_card && base_route_seq_by_card) {
            base_route_by_card[card]     = raw;
            base_route_seq_by_card[card] = ev.req_id;
        }
        /* Clear any stale Stage-1 steering binding left on `card` by a previously preempted seq. */
        if (steer_seq_by_card && steer_phase_by_card &&
            steer_seq_by_card[card] != 0 && steer_seq_by_card[card] != ev.req_id) {
            steer_seq_by_card[card]   = 0;
            steer_phase_by_card[card] = 0;
        }
        const int32_t rt1 = raw < 0 ? -1 : (raw & 0xF);
        if (ev.notify_sink) sched.publish_cast_route(ev.req_id, rt1);
#ifdef RAD_OMNI_ONLY
        /* Only latch final prefill-last routing events (`log_route == true`), never phase-7
         * `cold_user_pos` events which only write seq_out_route and leave seq_route stale. */
        if (state_edit_tracker && ev.log_route) state_edit_tracker->on_cast_route(ev.req_id, rt1);
#endif
        if (ev.apply_route_sampling && route_sampling_enabled) {
            int32_t eff_rt = rt1;
            if (eff_rt < 0 && has_out && out_routes_h && out_routes_h[card] >= 0)
                eff_rt = out_routes_h[card] & 0xF;
            SamplingParams applied{};
            if (sched.apply_cast_route_sampling(ev.req_id, eff_rt, cvec, profile_id,
                                                route_sampling_enabled, admit_fn, &applied)) {
                const char* rnm = (eff_rt >= 0 && (size_t)eff_rt < cvec.cast_route_names.size())
                                      ? cvec.cast_route_names[(size_t)eff_rt].c_str()
                                      : "none";
                if (cast_trace_on) {
                    RAD_INFO("hats: seq=%llu route=%d (%s) -> sampling T=%.2f top_p=%.2f top_k=%d pres_pen=%.2f",
                             (unsigned long long)ev.req_id, eff_rt, rnm,
                             (double)applied.temp, (double)applied.top_p,
                             applied.top_k, (double)applied.pres_penalty);
                } else {
                    RAD_DEBUG("hats: seq=%llu route=%d (%s) -> sampling T=%.2f top_p=%.2f top_k=%d pres_pen=%.2f",
                              (unsigned long long)ev.req_id, eff_rt, rnm,
                              (double)applied.temp, (double)applied.top_p,
                              applied.top_k, (double)applied.pres_penalty);
                }
            }
        }
        if (!cast_trace_on || !ev.log_route) continue;
        const int32_t rt2 = raw < 0 ? -1 : ((raw >> 4) & 0xF);
        const int32_t cq  = raw < 0 ? 0  : ((raw >> 8) & 0x1FF);
        const int32_t w2q = raw < 0 ? 0  : ((raw >> 17) & 0x7F);
        const char* rn1 = (rt1 >= 0 && (size_t)rt1 < cvec.cast_route_names.size())
                              ? cvec.cast_route_names[(size_t)rt1].c_str()
                              : "none";
        if (has_out && out_routes_h) {
            const int32_t oraw = out_routes_h[card];
            const int32_t ort  = oraw < 0 ? -1 : (oraw & 0xF);
            const char* orn = (ort >= 0 && (size_t)ort < cvec.cast_route_names.size())
                                  ? cvec.cast_route_names[(size_t)ort].c_str()
                                  : "none";
            if (has_ood && ood_h) {
                RAD_INFO("cast: card=%d ctx=0x%x -> think_route=%d (%s) out_route=%d (%s) ood_dist=%.4f",
                         card, (unsigned) ev.turn_ctx, rt1, rn1, ort, orn, (double) ood_h[card]);
            } else {
                RAD_INFO("cast: card=%d ctx=0x%x -> think_route=%d (%s) out_route=%d (%s)",
                         card, (unsigned) ev.turn_ctx, rt1, rn1, ort, orn);
            }
            continue;
        }
        if (has_ood && ood_h) {
            const float d_ood = ood_h[card];
            const int abstained = (rt1 < 0 && d_ood > cvec.cast_ood_max_dist) ? 1 : 0;
            if (w2q > 0) {
                const char* rn2 = (rt2 >= 0 && (size_t)rt2 < cvec.cast_route_names.size())
                                      ? cvec.cast_route_names[(size_t)rt2].c_str()
                                      : "none";
                const double w1 = cq > 0 ? (double)cq / 128.0 : 1.0;
                RAD_INFO("cast: card=%d -> route1=%d (%s, w1=%.3f) + route2=%d (%s, w2=%.3f, ood_dist=%.4f, abstained=%d)",
                         card, rt1, rn1, w1, rt2, rn2, (double)w2q / 64.0,
                         (double)d_ood, abstained);
            } else if (cq > 0) {
                RAD_INFO("cast: card=%d -> route=%d (%s, conf=%.3f, ood_dist=%.4f, abstained=%d)",
                         card, rt1, rn1, (double)cq / 128.0, (double)d_ood, abstained);
            } else {
                RAD_INFO("cast: card=%d -> route=%d (%s, ood_dist=%.4f, abstained=%d)",
                         card, rt1, rn1, (double)d_ood, abstained);
            }
        } else if (w2q > 0) {
            const char* rn2 = (rt2 >= 0 && (size_t)rt2 < cvec.cast_route_names.size())
                                  ? cvec.cast_route_names[(size_t)rt2].c_str()
                                  : "none";
            const double w1 = cq > 0 ? (double)cq / 128.0 : 1.0;
            RAD_INFO("cast: card=%d -> route1=%d (%s, w1=%.3f) + route2=%d (%s, w2=%.3f)",
                     card, rt1, rn1, w1, rt2, rn2, (double)w2q / 64.0);
        } else if (cq > 0) {
            RAD_INFO("cast: card=%d -> route=%d (%s, conf=%.3f)", card, rt1, rn1, (double)cq / 128.0);
        } else {
            RAD_INFO("cast: card=%d -> route=%d (%s)", card, rt1, rn1);
        }
    }
}

/* Pre-seed persisted OUTPUT_ROUTE entries for warm multi-turn tool requests onto every rank's
 * CastDevice::seq_out_route before step launch (4 bytes async H2D per dirty card using event-
 * fenced double-buffered pinned staging; immediate O(1) return with 0 overhead when empty). */
int Engine::issue_cast_out_route_seeds() {
    if (cast_out_seeds_.empty()) return RAD_OK;
    if (!cvec_.cast_factorized_output_route || cast_devs_.empty()) {
        cast_out_seeds_.clear();
        return RAD_OK;
    }
    const int sb = (cast_out_seed_buf_ ^= 1);
    int32_t* const sh = cast_out_seed_h_[sb];
    const bool have_events = (sh != nullptr && cast_out_seed_done_[sb].size() == ranks_.size());
    int st = RAD_OK;
    if (sh && cast_out_seed_busy_[sb]) {
        for (size_t ri = 0; ri < ranks_.size(); ++ri) {
            if (!ranks_[ri] || ri >= cast_out_seed_done_[sb].size() || !cast_out_seed_done_[sb][ri])
                continue;
            if (rad_dev_set(ranks_[ri]->device) < 0 ||
                rad_event_sync(cast_out_seed_done_[sb][ri]) < 0) {
                st = RAD_E_STATE;
                break;
            }
        }
        cast_out_seed_busy_[sb] = false;
        if (st < 0) {
            if (ranks_.size() > 1 && ranks_[0]) (void) rad_dev_set(ranks_[0]->device);
            cast_out_seeds_.clear();
            RAD_ERR("cast: failed waiting on prior OUTPUT_ROUTE seed DMA: %s", rad_dev_last_error());
            return st;
        }
    }
    if (sh) {
        for (const CastOutRouteSeed& sd : cast_out_seeds_) {
            if (sd.card >= 0 && sd.card < kCastMaxSeqSlots) sh[sd.card] = sd.out_route;
        }
    }
    bool any_recorded = false;
    for (size_t ri = 0; ri < ranks_.size(); ++ri) {
        if (!ranks_[ri] || ri >= cast_devs_.size() || !cast_devs_[ri].seq_out_route) continue;
        if (rad_dev_set(ranks_[ri]->device) < 0) { st = RAD_E_STATE; break; }
        const RadStream cst = ranks_[ri]->ctx.stream();
        bool queued_rank = false;
        for (const CastOutRouteSeed& sd : cast_out_seeds_) {
            if (sd.card < 0 || sd.card >= kCastMaxSeqSlots) continue;
            const int32_t* src = sh ? &sh[sd.card] : &sd.out_route;
            if (rad_memcpy_async(cast_devs_[ri].seq_out_route + sd.card, src,
                                 sizeof(int32_t), cst) < 0) {
                st = RAD_E_STATE;
                break;
            }
            queued_rank = true;
        }
        if (queued_rank) {
            if (have_events && cast_out_seed_done_[sb][ri]) {
                if (rad_event_record(cast_out_seed_done_[sb][ri], cst) == RAD_OK) {
                    any_recorded = true;
                } else {
                    (void) rad_stream_sync(cst);
                    if (st == RAD_OK) st = RAD_E_STATE;
                }
            } else {
                if (rad_stream_sync(cst) < 0 && st == RAD_OK) st = RAD_E_STATE;
            }
        }
        if (st < 0) break;
    }
    if (any_recorded) cast_out_seed_busy_[sb] = true;
    if (ranks_.size() > 1 && ranks_[0]) (void) rad_dev_set(ranks_[0]->device);
    cast_out_seeds_.clear();
    if (st < 0) {
        RAD_ERR("cast: failed to upload persisted OUTPUT_ROUTE seed: %s", rad_dev_last_error());
    }
    return st;
}

/* OMNI-ONLY: Upload Stage-1 thinking-loop brevity-expert route overrides (and restores on
 * recovery / Stage-2 escalation / thinking exit) onto every rank's CastDevice::seq_route before
 * step launch. Immediate O(1) return with 0 overhead on healthy steps. */
int Engine::issue_think_loop_route_writes() {
    if (think_loop_route_writes_.empty()) return RAD_OK;
    if (!cvec_.has_cast() || cast_devs_.empty()) {
        think_loop_route_writes_.clear();
        return RAD_OK;
    }
    /* Filter out stale writes for sequences cancelled or preempted off `w.card` between steps so
     * a newly admitted sequence on that card can never have its GPU `seq_route[card]` clobbered. */
    think_loop_route_writes_.erase(
        std::remove_if(think_loop_route_writes_.begin(), think_loop_route_writes_.end(),
                       [&](const ThinkLoopRouteWrite& w) {
                           if (w.card < 0 || w.card >= kCastMaxSeqSlots) return true;
                           if (!sched_.seq_owns_card(w.seq, w.card)) {
                               if (think_loop_steer_seq_[(size_t)w.card] == w.seq) {
                                   think_loop_steer_seq_[(size_t)w.card]   = 0;
                                   think_loop_steer_phase_[(size_t)w.card] = 0;
                               }
                               return true;
                           }
                           return false;
                       }),
        think_loop_route_writes_.end());
    if (think_loop_route_writes_.empty()) return RAD_OK;

    int st = RAD_OK;
    for (size_t ri = 0; ri < ranks_.size(); ++ri) {
        if (!ranks_[ri] || ri >= cast_devs_.size() || !cast_devs_[ri].seq_route) continue;
        if (rad_dev_set(ranks_[ri]->device) < 0) { st = RAD_E_STATE; break; }
        const RadStream cst = ranks_[ri]->ctx.stream();
        bool queued = false;
        for (const ThinkLoopRouteWrite& w : think_loop_route_writes_) {
            if (w.card < 0 || w.card >= kCastMaxSeqSlots) continue;
            if (rad_memcpy_async(cast_devs_[ri].seq_route + w.card, &w.raw_route,
                                 sizeof(int32_t), cst) < 0) {
                st = RAD_E_STATE;
                break;
            }
            queued = true;
        }
        if (queued && rad_stream_sync(cst) < 0 && st == RAD_OK) st = RAD_E_STATE;
        if (st < 0) break;
    }
    if (ranks_.size() > 1 && ranks_[0]) (void) rad_dev_set(ranks_[0]->device);
    think_loop_route_writes_.clear();
    if (st < 0) {
        RAD_ERR("think_loop_breaker: failed to upload Stage-1 CAST route override: %s",
                rad_dev_last_error());
    }
    return st;
}

/* Enqueue CAST seq_route/ood_dist readback asynchronously onto `d2h_stream_` via an event chain
 * so the compute stream is never drained mid-step. Falls back gracefully if `d2h_stream_` was not
 * created. */
void Engine::issue_cast_route_readback() {
    cast_route_pending_.clear();
    cast_route_has_ood_ = false;
    cast_route_has_out_ = false;
    cast_route_on_d2h_  = false;
    if (!cvec_.has_cast() || cast_devs_.empty() || !cast_devs_[0].seq_route) return;
    auto route_events = sched_.take_cast_route_events();
    if (route_events.empty() || ranks_.empty() || !ranks_[0]) return;
    if (rad_dev_set(ranks_[0]->device) < 0) return;

    static const bool cast_trace_on = []() {
        const char* e = std::getenv("RADIANCE_CAST_TRACE");
        return e && *e && std::strcmp(e, "0") != 0;
    }();
    const bool has_ood = cast_trace_on && cvec_.has_cast_ood() &&
                         cast_devs_[0].ood_dist != nullptr;
    const bool has_out = cvec_.cast_factorized_output_route &&
                         cast_devs_[0].seq_out_route != nullptr;

    if (d2h_stream_ && cast_d2h_ready_ && cast_d2h_done_ && cast_routes_h_ && cast_ood_h_ &&
        (!has_out || cast_out_routes_h_ != nullptr)) {
        const RadStream cst = ranks_[0]->ctx.stream();
        const int64_t rbytes = kCastMaxSeqSlots * (int64_t)sizeof(int32_t);
        const int64_t obytes = kCastMaxSeqSlots * (int64_t)sizeof(float);
        /* When d2h_stream_ borrows mover.transfer_stream() and TierExec has a host-tier restore
         * or copy-out in flight on that same stream, issue the tiny (~1 KiB) CAST route D2H
         * asynchronously on the compute stream instead so CAST readback never queues behind a
         * multi-GB host-tier transfer and stalls active decode steps. */
        const bool transfer_busy = !d2h_stream_owned_ &&
            (export_inflight_.load(std::memory_order_acquire) > 0 ||
             (ranks_[0]->tierx.enabled() && pump_ &&
              (!pump_->copy.empty() || pump_->restore_active.load(std::memory_order_acquire))));
        const RadStream copy_stream = transfer_busy ? cst : d2h_stream_;
        std::unique_lock<std::mutex> tierx_lk(tierx_mu_, std::defer_lock);
        if (!transfer_busy && !d2h_stream_owned_) tierx_lk.lock();
        bool d2h_queued = false;
        bool ok = transfer_busy
            ? true
            : (rad_event_record(cast_d2h_ready_, cst) >= 0 &&
               rad_event_wait(d2h_stream_, cast_d2h_ready_) >= 0);
        if (ok) {
            d2h_queued = true;
            ok = (rad_memcpy_async(cast_routes_h_, cast_devs_[0].seq_route, rbytes, copy_stream) >= 0 &&
                  (!has_out ||
                   rad_memcpy_async(cast_out_routes_h_, cast_devs_[0].seq_out_route, rbytes, copy_stream) >= 0) &&
                  (!has_ood ||
                   rad_memcpy_async(cast_ood_h_, cast_devs_[0].ood_dist, obytes, copy_stream) >= 0) &&
                  rad_event_record(cast_d2h_done_, copy_stream) >= 0);
        }
        if (ok) {
            cast_route_pending_ = std::move(route_events);
            cast_route_has_ood_ = has_ood;
            cast_route_has_out_ = has_out;
            cast_route_on_d2h_  = !transfer_busy;
            return;
        }
        /* Partial async enqueue failed: drain copy_stream so no untracked DMA remains in flight. */
        if (d2h_queued) (void)rad_stream_sync(copy_stream);
    }

    /* Fallback when dedicated d2h_stream_ is unavailable: synchronous readback on compute stream. */
    int32_t routes_h[kCastMaxSeqSlots];
    int32_t out_routes_h[kCastMaxSeqSlots];
    float   ood_h[kCastMaxSeqSlots] = {};
    const RadStream cst = ranks_[0]->ctx.stream();
    const bool ok_r  = rad_memcpy_async(routes_h, cast_devs_[0].seq_route,
                                        sizeof(routes_h), cst) >= 0;
    const bool ok_or = !has_out ||
                       rad_memcpy_async(out_routes_h, cast_devs_[0].seq_out_route,
                                        sizeof(out_routes_h), cst) >= 0;
    const bool ok_o  = !has_ood ||
                       rad_memcpy_async(ood_h, cast_devs_[0].ood_dist,
                                        sizeof(ood_h), cst) >= 0;
    const bool synced = (!ok_r && !(has_out && ok_or) && !(has_ood && ok_o))
                            ? false
                            : (rad_stream_sync(cst) >= 0);
    if (ok_r && ok_or && ok_o && synced) {
        std::string prof_id;
#ifdef RAD_OMNI_ONLY
        if (const rad::omni::ModelDefaultProfile* prof = rad::omni::match_model_profile(
                meta_.arch_id ? meta_.arch_id : "", meta_.name ? meta_.name : "",
                rad::omni::effective_model_gqa(meta_.n_head, meta_.n_head_kv, cfg_.tp))) {
            prof_id = prof->profile_id;
        }
#endif
        auto admit_fn = [this](const SamplingParams& sp) -> bool {
            return ranks_.empty() || !ranks_[0] || ranks_[0]->sampler.check_request(sp, nullptr) == RAD_OK;
        };
        publish_cast_route_events(cvec_, sched_, route_events, routes_h,
                                  has_out ? out_routes_h : nullptr, ood_h,
                                  has_ood, has_out, cast_trace_on, &cast_out_route_cache_,
                                  prof_id, cast_cfg_.route_sampling, admit_fn,
                                  think_loop_base_route_.data(),
                                  think_loop_base_route_seq_.data(),
                                  think_loop_steer_seq_.data(),
                                  think_loop_steer_phase_.data()
#ifdef RAD_OMNI_ONLY
                                  , state_edit_active_ ? &state_edit_tracker_ : nullptr
#endif
                                  );
    }
}

void Engine::finish_cast_route_readback() {
    if (cast_route_pending_.empty()) return;
    auto route_events = std::move(cast_route_pending_);
    cast_route_pending_.clear();
    const bool has_ood = cast_route_has_ood_;
    const bool has_out = cast_route_has_out_;
    cast_route_has_ood_ = false;
    cast_route_has_out_ = false;
    cast_route_on_d2h_ = false;
    if (!cast_d2h_done_ || !cast_routes_h_) return;
    if (ranks_.empty() || !ranks_[0] || rad_dev_set(ranks_[0]->device) < 0) return;
    const int ev_st = rad_event_sync(cast_d2h_done_);
    if (ev_st < 0) {
        RAD_WARN("cast: async route readback sync failed (%s); dropping %zu route event(s)",
                 rad_strerror(ev_st), route_events.size());
        return;
    }

    static const bool cast_trace_on = []() {
        const char* e = std::getenv("RADIANCE_CAST_TRACE");
        return e && *e && std::strcmp(e, "0") != 0;
    }();
    std::string prof_id;
#ifdef RAD_OMNI_ONLY
    if (const rad::omni::ModelDefaultProfile* prof = rad::omni::match_model_profile(
            meta_.arch_id ? meta_.arch_id : "", meta_.name ? meta_.name : "",
            rad::omni::effective_model_gqa(meta_.n_head, meta_.n_head_kv, cfg_.tp))) {
        prof_id = prof->profile_id;
    }
#endif
    auto admit_fn = [this](const SamplingParams& sp) -> bool {
        return ranks_.empty() || !ranks_[0] || ranks_[0]->sampler.check_request(sp, nullptr) == RAD_OK;
    };
    publish_cast_route_events(cvec_, sched_, route_events, cast_routes_h_,
                              has_out ? cast_out_routes_h_ : nullptr, cast_ood_h_,
                              has_ood, has_out, cast_trace_on, &cast_out_route_cache_,
                              prof_id, cast_cfg_.route_sampling, admit_fn,
                              think_loop_base_route_.data(),
                              think_loop_base_route_seq_.data(),
                              think_loop_steer_seq_.data(),
                              think_loop_steer_phase_.data()
#ifdef RAD_OMNI_ONLY
                              , state_edit_active_ ? &state_edit_tracker_ : nullptr
#endif
                              );
}

/* Apply staged sparse logit biases (Stage-2 `</think>` boosts and opt-in CPU loop-breaker
 * penalties/ramps) on the owning vocabulary shard right before Sampler::run.
 * Merging both sources into one deduplicated call avoids overwriting `Sampler`'s single-buffered
 * pinned staging while an async H2D copy is in flight and uses ZERO extra GPU VRAM.
 * Fast path: uploads staged (row, local_tok, boost) entries async H2D and issues `sample_logit_bias`
 * directly on device with ZERO `rad_stream_sync`.
 * Fallback path (when `sample_logit_bias` did not resolve or entries exceed staging cap): uses
 * per-rank pinned host staging (`r.think_exit_h`) so async D2H/H2D DMA never references a
 * stack vector (no UAF on host/async streams, no pageable stream drain on AQL).
 * Finite-only (`std::isfinite`) guard ensures `-inf` / `NaN` logits are never altered, and
 * `sample_mask` inside Sampler::run still overrides forbidden grammar tokens to `-inf`. */
int Engine::issue_think_exit_rows(Rank& r) {
    if (think_exit_rows_.empty() && loop_breaker_rows_.empty()) return RAD_OK;
    const SamplerConfig& scfg = r.sampler.config();
    const int64_t width = scfg.n_vocab_local;
    const int64_t voff  = scfg.vocab_off;
    const int64_t n_rows = r.sampler.staged_rows();
    if (n_rows <= 0) return RAD_OK;
    char* const logits  = static_cast<char*>(r.ctx.buf_ptr(r.program.logits_buf));
    if (!logits || width <= 0) return RAD_E_STATE;

    auto& active = r.logit_bias_scratch;
    active.clear();
    for (const ThinkExitRow& tr : think_exit_rows_) {
        if (tr.row >= 0 && tr.row < n_rows && tr.tok >= voff && tr.tok < voff + width &&
            tr.boost > 0.0f && std::isfinite(tr.boost)) {
            active.push_back(Rank::ShardBias{ tr.row, (int32_t)(tr.tok - voff), tr.tok, tr.boost });
        }
    }
    for (const ThinkExitRow& tr : loop_breaker_rows_) {
        if (tr.row >= 0 && tr.row < n_rows && tr.tok >= voff && tr.tok < voff + width &&
            tr.boost != 0.0f && std::isfinite(tr.boost)) {
            active.push_back(Rank::ShardBias{ tr.row, (int32_t)(tr.tok - voff), tr.tok, tr.boost });
        }
    }
    if (active.empty()) return RAD_OK;

    /* Deduplicate identical (row, col) entries by summing finite deltas so neither device nor
     * host-RMW fallback touches the same logit cell twice in one step. */
    if (active.size() > 1) {
        std::sort(active.begin(), active.end(),
                  [](const Rank::ShardBias& a, const Rank::ShardBias& b) {
                      if (a.row != b.row) return a.row < b.row;
                      return a.col < b.col;
                  });
        size_t w = 0;
        for (size_t i = 0; i < active.size(); ++i) {
            if (w > 0 && active[w - 1].row == active[i].row &&
                active[w - 1].col == active[i].col) {
                active[w - 1].delta += active[i].delta;
            } else {
                active[w++] = active[i];
            }
        }
        size_t keep = 0;
        for (size_t i = 0; i < w; ++i) {
            if (std::isfinite(active[i].delta) && active[i].delta != 0.0f) {
                active[keep++] = active[i];
            }
        }
        active.resize(keep);
        if (active.empty()) return RAD_OK;
    }

    static const bool trace = []() {
        const char* e = std::getenv("RADIANCE_CAST_TRACE");
        return e && *e && std::strcmp(e, "0") != 0;
    }();

    if (r.sampler.has_logit_bias()) {
        const int64_t cap = r.sampler.bias_cap();
        if ((int64_t)active.size() > cap) {
            /* Prioritize positive </think> exit boosts first, then largest magnitude penalties,
             * so the zero-sync GPU path is NEVER bypassed into a blocking rad_stream_sync. */
            std::partial_sort(active.begin(), active.begin() + (ptrdiff_t)cap, active.end(),
                              [](const Rank::ShardBias& a, const Rank::ShardBias& b) {
                                  const bool ap = a.delta > 0.0f;
                                  const bool bp = b.delta > 0.0f;
                                  if (ap != bp) return ap;
                                  const float am = std::fabs(a.delta);
                                  const float bm = std::fabs(b.delta);
                                  if (am != bm) return am > bm;
                                  if (a.row != b.row) return a.row < b.row;
                                  return a.col < b.col;
                              });
            active.resize((size_t)cap);
        }
        const int64_t need = (int64_t)active.size();
        auto& pairs = r.logit_bias_pairs;
        auto& vals  = r.logit_bias_vals;
        pairs.resize((size_t)need * 2);
        vals.resize((size_t)need);
        for (size_t j = 0; j < active.size(); ++j) {
            const Rank::ShardBias& sb = active[j];
            pairs[2 * j]     = sb.row;
            pairs[2 * j + 1] = sb.col;
            vals[j]          = sb.delta;
            if (trace)
                RAD_INFO("cast trace: logit_bias row=%d tok=%d delta=%.3f (gpu)",
                         sb.row, sb.tok, (double) sb.delta);
        }
        return r.sampler.apply_logit_bias(&r.ctx, r.program.logits_buf, n_rows,
                                          pairs.data(), vals.data(), need);
    }

    /* Fallback when sample_logit_bias op did not resolve (single-rank or non-GPU backends):
     * guard against peer-rank failure under TP before touching rad_stream_sync. */
    if (ranks_.size() > 1) {
        const int peer_st = step_status_.load(std::memory_order_acquire);
        if (peer_st < 0) return peer_st;
    }
    const int64_t need = (int64_t)active.size();
    if (need > r.think_exit_cap) {
        const int64_t ncap = std::max<int64_t>(need, std::max<int64_t>(64, r.think_exit_cap * 2));
        float* buf = static_cast<float*>(
            rad_dev_alloc(ncap * (int64_t) sizeof(float), RAD_MEM_HOST_PINNED));
        if (!buf) return RAD_E_NOMEM;
        if (r.think_exit_h) {
            (void) rad_stream_sync(r.ctx.stream());
            rad_dev_free(r.think_exit_h, RAD_MEM_HOST_PINNED);
        }
        r.think_exit_h = buf;
        r.think_exit_cap = ncap;
    }

    const RadStream st = r.ctx.stream();
    int rc = RAD_OK;
    bool queued = false;
    for (size_t j = 0; j < active.size(); ++j) {
        const Rank::ShardBias& sb = active[j];
        const int64_t elem = (int64_t) sb.row * width + (int64_t) sb.col;
        rc = rad_memcpy_async(&r.think_exit_h[j], logits + elem * (int64_t) sizeof(float),
                              sizeof(float), st);
        if (rc < 0) break;
        queued = true;
    }
    if (queued) {
        const int sr = rad_stream_sync(st);
        if (rc >= 0) rc = sr;
    }
    if (rc < 0) return rc;

    bool wrote = false;
    for (size_t j = 0; j < active.size(); ++j) {
        const Rank::ShardBias& sb = active[j];
        const float cur = r.think_exit_h[j];
        if (!std::isfinite(cur) || !std::isfinite(sb.delta) || sb.delta == 0.0f) continue;
        const float v = cur + sb.delta;
        if (!std::isfinite(v)) continue;
        r.think_exit_h[j] = v;
        const int64_t elem = (int64_t) sb.row * width + (int64_t) sb.col;
        rc = rad_memcpy_async(logits + elem * (int64_t) sizeof(float), &r.think_exit_h[j],
                              sizeof(float), st);
        if (rc < 0) break;
        wrote = true;
        if (trace)
            RAD_INFO("cast trace: logit_bias row=%d tok=%d delta=%.3f logit=%.3f",
                     sb.row, sb.tok, (double) sb.delta, (double) v);
    }
    if (wrote && rc < 0) (void)rad_stream_sync(st);
    return rc;
}

/* ------------------------------------------------------------------ multilingual vocab guard */

void Engine::stage_multilingual_guard_rows(const StepPlan& plan, const StepOut& so) {
    mguard_step_seqs_.clear();
    mguard_gpu_step_issued_ = false;
    if (!mguard_.loaded() || so.n_rows <= 0 || score_only_ || embedding_) return;

    mguard_step_seqs_.reserve(plan.e.size());
    for (size_t i = 0; i < plan.e.size(); ++i) {
        const StepEntry& e = plan.e[i];
        if (!e.produces_token || i >= so.first_row.size() || so.first_row[i] < 0) continue;
        const Request* r = e.req;
        if (!r) continue;

        auto [it, inserted] = mguard_states_.try_emplace(e.seq);
        MguardSeqEntry& entry = it->second;
        if (inserted) {
            entry.state.reset();
            entry.fence = MguardFenceState{};
            entry.think = ReasoningCount{};
            entry.rspan = ReasoningSpan{};
            entry.fence_seen = 0;
            entry.fence_init = false;
            entry.has_think = false;
            entry.was_in_think = false;
            entry.gpu_slot = -1;
            entry.gpu_needs_reset = true;
            if (mguard_cfg_.enable_prompt_relax && !r->prompt.empty()) {
                entry.state.init_prompt_relax(mguard_, r->prompt.data(), r->prompt.size());
            }
            if (mguard_cfg_.enable_prompt_prior) {
                if ((r->mguard_prompt_flags & kMguardPromptBitFromUserTurns) != 0u) {
                    entry.state.init_prompt_prior_from_scan(
                        mguard_, MguardPromptScan::unpack(r->mguard_prompt_flags));
                } else if (vocab_view_ && !r->prompt.empty()) {
                    const int32_t nv = vocab_view_->n_tokens();
                    std::string prompt_text;
                    prompt_text.reserve(std::min<size_t>(r->prompt.size() * 4u, 65536u));
                    for (int32_t tok : r->prompt) {
                        if (tok < 0 || tok >= nv) continue;
                        if (vocab_ && vocab_->type(tok) == RAD_TT_CONTROL) continue;
                        prompt_text.append(vocab_view_->token_piece(tok));
                    }
                    entry.state.init_prompt_prior(mguard_, prompt_text,
                                                  r->prompt.data(), r->prompt.size());
                } else if (!r->prompt.empty()) {
                    entry.state.init_prompt_prior(mguard_, {}, r->prompt.data(), r->prompt.size());
                }
            }
        }
        /* Acquire a GPU slot on admission or retry on later steps if slots were temporarily full
         * under KV preemption (never permanently leave a sequence unguarded). */
        if (mguard_gpu_active_ && entry.gpu_slot < 0) {
            if (!mguard_free_slots_.empty()) {
                entry.gpu_slot = mguard_free_slots_.back();
                mguard_free_slots_.pop_back();
                entry.gpu_needs_reset = true;
            } else if (!mguard_slot_exhaust_warned_) {
                mguard_slot_exhaust_warned_ = true;
                RAD_WARN("multilingual guard: all %lld GPU sequence slots are occupied "
                         "(likely heavy KV preemption); new sequences will attach as soon as "
                         "a slot frees", (long long)mguard_gpu_seq_cap_);
            }
        }

        /* O(1) amortized incremental Guard-2 fence + <think> boundary tracking over committed
         * `r->output[entry.fence_seen .. end)` so an unclosed fence inside `<think>` never
         * permanently suspends the answer after `</think>`, and post-`</think>` EMA cold-starts. */
        const bool use_fence = mguard_cfg_.enable_code_tool_guard && mguard_fence_vocab_ &&
                               !mguard_fence_vocab_->flags.empty();
        if (use_fence) {
            if (!entry.fence_init) {
                entry.fence_init = true;
                entry.rspan = r->sp.reasoning;
                if (entry.rspan.has_close_seq() && !entry.rspan.starts_open &&
                    entry.rspan.open >= 0 && !r->prompt.empty() &&
                    r->prompt.back() == entry.rspan.open) {
                    entry.rspan.starts_open = true;
                }
                if (!r->cast_continued_text.empty()) {
                    entry.fence.feed_text(r->cast_continued_text,
                                          mguard_fence_vocab_->match_tool_open_text,
                                          mguard_fence_vocab_->match_tool_close_text);
                }
                if (entry.rspan.has_close_seq()) {
                    entry.think.start(entry.rspan);
                    entry.has_think = true;
                    entry.was_in_think = entry.think.inside();
                }
            }
            if (entry.fence_seen > r->output.size()) {
                entry.fence = MguardFenceState{};
                if (!r->cast_continued_text.empty()) {
                    entry.fence.feed_text(r->cast_continued_text,
                                          mguard_fence_vocab_->match_tool_open_text,
                                          mguard_fence_vocab_->match_tool_close_text);
                }
                entry.fence_seen = 0;
                if (entry.has_think) {
                    entry.think = ReasoningCount{};
                    entry.think.start(entry.rspan);
                    entry.was_in_think = entry.think.inside();
                }
            }
            for (; entry.fence_seen < r->output.size(); ++entry.fence_seen) {
                const int32_t tok = r->output[entry.fence_seen];
                if (entry.has_think) {
                    const bool prev_in = entry.was_in_think;
                    entry.think.push(entry.rspan, tok);
                    const bool now_in = entry.think.inside();
                    entry.was_in_think = now_in;
                    if (prev_in && !now_in) {
                        /* Leaving </think>: always reset fence state so an unclosed fence inside
                         * <think> never leaks into the answer. Reset EMA/active-group state ONLY
                         * when </think> is the final newly committed token (non-speculative or
                         * rejected-draft bonus token); if </think> was an accepted draft token
                         * earlier in this batch, the subsequent row(s) on Step N already snapped
                         * and committed post-</think> EMA, so resetting again would wipe them. */
                        entry.fence = MguardFenceState{};
                        if (entry.fence_seen + 1 == r->output.size()) {
                            entry.state.ema_initialized = false;
                            entry.state.active_group    = -1;
                            std::memset(entry.state.ema_scores, 0, sizeof(entry.state.ema_scores));
                            entry.gpu_needs_reset = true;
                        }
                        continue;
                    }
                }
                entry.fence.feed_token(tok, *mguard_fence_vocab_);
            }
        }

        MguardStepSeq ms{};
        ms.seq       = e.seq;
        ms.plan_idx  = i;
        ms.first_row = so.first_row[i];
        ms.n_pos     = std::min<int32_t>(1 + std::max<int32_t>(0, e.n_spec),
                                         RAD_SCHED_MAX_SPEC + 1);
        ms.is_tree   = plan.spec_is_tree;
        /* Guard 1: active JSON/GBNF/tool schema -> exact 0.0f auto-zero.
         * Eager grammars suspend statically; lazy grammars (e.g. OpenAI tool-calling replies)
         * only suspend rows where the grammar is actively constraining (`row_grammar_constrained`),
         * keeping unconstrained prose guarded while suspending tool-call JSON. */
        const bool eager_grammar =
            (!r->sp.grammar.empty() || r->sp.grammar_program != nullptr) && !r->sp.grammar_lazy;
        for (int32_t j = 0; j < ms.n_pos; ++j) {
            const bool lazy_constr = !ranks_.empty() &&
                ranks_[0]->sampler.row_grammar_constrained(ms.first_row + j);
            ms.row_guard1[j] = (eager_grammar || lazy_constr) ? 1u : 0u;
        }
        ms.committed_state  = entry.state;

        const bool use_host_draft = !e.is_prefill;
        const int32_t* draft_toks = use_host_draft ? (e.draft ? e.draft : r->draft) : nullptr;
        const int32_t  raw_dlen   = use_host_draft ? (e.draft ? e.n_draft : r->n_draft) : 0;
        const int32_t  draft_len  = std::min<int32_t>(raw_dlen, std::max<int32_t>(0, ms.n_pos - 1));
        const int32_t* draft_par  = ms.is_tree
                                        ? (e.draft_parent ? e.draft_parent
                                                          : (use_host_draft ? r->draft_parent : nullptr))
                                        : nullptr;
        for (int32_t d = 0; d < ms.n_pos - 1; ++d) {
            ms.draft_parent[d] = (draft_par && draft_par[d] >= 0 && draft_par[d] <= d)
                                     ? draft_par[d]
                                     : d;
        }

        /* Propagate committed incremental fence state across speculative draft rows
         * (including fenced blocks inside <think> and speculative </think> transitions). */
        if (use_fence) {
            MguardFenceState fence[RAD_SCHED_MAX_SPEC + 1];
            ReasoningCount   think_row[RAD_SCHED_MAX_SPEC + 1];
            bool             in_think[RAD_SCHED_MAX_SPEC + 1];
            fence[0]     = entry.fence;
            think_row[0] = entry.think;
            in_think[0]  = entry.was_in_think;
            ms.row_guard2[0] = fence[0].suspended() ? 1u : 0u;
            for (int32_t j = 1; j < ms.n_pos; ++j) {
                const int32_t d  = j - 1;
                const int32_t p  = ms.is_tree ? ms.draft_parent[d] : d;
                const int32_t pi = (p >= 0 && p < j) ? p : 0;
                fence[j]     = fence[pi];
                think_row[j] = think_row[pi];
                in_think[j]  = in_think[pi];
                if (draft_toks && d < draft_len) {
                    const int32_t dtok = draft_toks[d];
                    bool reset_on_close = false;
                    if (entry.has_think) {
                        const bool prev_in = in_think[j];
                        think_row[j].push(entry.rspan, dtok);
                        const bool now_in = think_row[j].inside();
                        in_think[j] = now_in;
                        if (prev_in && !now_in) {
                            fence[j] = MguardFenceState{};
                            ms.row_reset_ema[j] = 1u;
                            reset_on_close = true;
                        }
                    }
                    if (!reset_on_close)
                        fence[j].feed_token(dtok, *mguard_fence_vocab_);
                }
                ms.row_guard2[j] = fence[j].suspended() ? 1u : 0u;
            }
        }

        mguard_step_seqs_.push_back(ms);
    }

    if (!mguard_step_seqs_.empty() && mguard_gpu_active_) {
        const int32_t k_gpu = (int32_t)std::min<int64_t>(
            std::clamp(mguard_cfg_.top_k, 1, kMultilingualGuardMaxTopK),
            ranks_[0]->sampler.mguard_k());
        RadMguardRowDesc blank{};
        blank.seq_slot     = -1;
        blank.parent_row   = -1;
        blank.n_pos        = 1;
        blank.top_k        = k_gpu;
        blank.anchor_group = -1;
        mguard_row_desc_host_.assign((size_t)so.n_rows, blank);

        for (const MguardStepSeq& ms : mguard_step_seqs_) {
            auto it = mguard_states_.find(ms.seq);
            if (it == mguard_states_.end()) continue;
            const MguardSeqEntry& entry = it->second;
            if (entry.gpu_slot < 0) continue;

            uint32_t mask_u32[8]{};
            for (int w = 0; w < 4; ++w) {
                const uint64_t v = entry.state.prompt_relaxed_mask[w];
                mask_u32[2 * w + 0] = (uint32_t)(v & 0xFFFFFFFFULL);
                mask_u32[2 * w + 1] = (uint32_t)(v >> 32);
            }
            const bool row_anchored =
                mguard_cfg_.enable_prompt_prior && entry.state.is_prompt_anchored();

            for (int32_t j = 0; j < ms.n_pos; ++j) {
                const int32_t row = ms.first_row + j;
                if (row < 0 || row >= so.n_rows) continue;
                RadMguardRowDesc& rd = mguard_row_desc_host_[(size_t)row];
                rd = RadMguardRowDesc{};
                rd.seq_slot = entry.gpu_slot;
                if (j == 0) {
                    rd.parent_row = -1;
                    rd.n_pos      = ms.n_pos;
                } else {
                    const int32_t d  = j - 1;
                    const int32_t p  = ms.is_tree ? ms.draft_parent[d] : d;
                    const int32_t pi = (p >= 0 && p < j) ? p : 0;
                    rd.parent_row = ms.first_row + pi;
                    rd.n_pos      = 0;
                }
                rd.top_k = k_gpu;
                uint32_t fl = 0u;
                if (ms.row_guard1[j] != 0u ||
                    (mguard_cfg_.enable_code_tool_guard && ms.row_guard2[j] != 0u)) {
                    fl |= kRadMguardFlagSuspended;
                }
                if ((j == 0 && entry.gpu_needs_reset) || ms.row_reset_ema[j] != 0u)
                    fl |= kRadMguardFlagResetState;
                if (mguard_cfg_.enable_prompt_relax) fl |= kRadMguardFlagPromptRelax;
                if (j == 0 && ms.n_pos == 1)         fl |= kRadMguardFlagCommitInplace;
                if (row_anchored) {
                    fl |= kRadMguardFlagPromptAnchored;
                    rd.anchor_group      = entry.state.prompt_anchor_group;
                    rd.disallow_group_lo = (uint32_t)(entry.state.prompt_disallow_group_mask & 0xFFFFFFFFULL);
                    rd.disallow_group_hi = (uint32_t)(entry.state.prompt_disallow_group_mask >> 32);
                } else {
                    rd.anchor_group      = -1;
                    rd.disallow_group_lo = 0u;
                    rd.disallow_group_hi = 0u;
                }
                rd.flags = fl;
                std::memcpy(rd.prompt_relaxed_mask, mask_u32, sizeof(mask_u32));
            }
        }

        mguard_commit_host_.clear();
        for (const auto& kv : mguard_pending_commits_) {
            mguard_commit_host_.push_back(kv.first);
            mguard_commit_host_.push_back(kv.second);
        }
    }
}

void Engine::abort_multilingual_guard_tp(int err) {
    if (mguard_gpu_active_ || ranks_.size() <= 1) return;
    mguard_tp_.abort(err < 0 ? err : RAD_E_STATE);
}

int Engine::issue_multilingual_guard(Rank& r, const RadBatch* /*b*/) {
    if (r.index == 0) r.mguard_step_rows = 0;
    if (!mguard_.loaded() || mguard_step_seqs_.empty()) return RAD_OK;

    const int pre_st = step_status_.load(std::memory_order_acquire);
    if (pre_st < 0) {
        abort_multilingual_guard_tp(pre_st);
        return pre_st;
    }

    const int64_t n_rows = r.sampler.staged_rows();
    if (n_rows <= 0) return RAD_OK;

    /* Zero-Sync GPU Fast Path: ZERO D2H copies, ZERO rad_stream_sync(), ZERO CPU TP rendezvous! */
    if (mguard_gpu_active_) {
        if (n_rows != (int64_t)mguard_row_desc_host_.size() ||
            r.program.logits_hidden_buf == RAD_NULL_HANDLE)
            return RAD_E_STATE;
        const int rc = r.sampler.run_mguard_gpu(
            &r.ctx, r.program.logits_hidden_buf, r.program.logits_buf, n_rows,
            mguard_row_desc_host_.data(),
            mguard_commit_host_.empty() ? nullptr : mguard_commit_host_.data(),
            (int64_t)(mguard_commit_host_.size() / 2));
        if (rc >= 0 && r.index == 0) mguard_gpu_step_issued_ = true;
        return rc;
    }

    const bool multi_rank = ranks_.size() > 1;
    const uint64_t want_epoch = multi_rank ? mguard_tp_.want_epoch() : 0;
    MguardTpRendezvous::Decision dec{};

    if (r.index == 0) {
        int     status   = RAD_OK;
        int64_t n_active = 0;
        struct PublishGuard {
            Engine*                       eng;
            bool                          multi;
            uint64_t                      epoch;
            int*                          st;
            int64_t*                      nact;
            MguardTpRendezvous::Decision* out;
            ~PublishGuard() {
                if (!multi) {
                    out->status   = *st;
                    out->n_active = (*st >= 0) ? *nact : 0;
                    out->aborted  = (*st < 0);
                    return;
                }
                *out = eng->mguard_tp_.publish_rank0(epoch, *st, *nact);
            }
        } pub{ this, multi_rank, want_epoch, &status, &n_active, &dec };

        do {
            if (multi_rank) {
                status = mguard_tp_.wait_followers_before_sync();
                if (status < 0) break;
            }

            if (r.program.logits_hidden_buf == RAD_NULL_HANDLE ||
                (size_t)r.program.logits_hidden_buf >= r.program.buffers.size())
                break;

            const BufferInfo& bi = r.program.buffers[r.program.logits_hidden_buf];
            if (bi.decl.rank != 2 || bi.decl.shape[1] != (int64_t)mguard_.d_model() ||
                n_rows > bi.decl.shape[0])
                break;

            const uint32_t dtype = bi.decl.dtype;
            if (dtype != RAD_BF16 && dtype != RAD_F32 && dtype != RAD_F16) break;
            const int64_t elem_b     = (dtype == RAD_F32) ? 4 : 2;
            const int64_t row_bytes  = (int64_t)mguard_.d_model() * elem_b;
            const int64_t copy_bytes = n_rows * row_bytes;

            const void* h_ptr = r.ctx.buf_ptr(r.program.logits_hidden_buf);
            if (!h_ptr) { status = RAD_E_STATE; break; }

            const RadStream cst = r.ctx.stream();
            if (copy_bytes > r.mguard_h_cap_bytes || !r.mguard_h_stage) {
                void* nb = rad_dev_alloc(copy_bytes, RAD_MEM_HOST_PINNED);
                if (!nb) { status = RAD_E_NOMEM; break; }
                if (r.mguard_h_stage) {
                    (void)rad_stream_sync(cst);
                    rad_dev_free(r.mguard_h_stage, RAD_MEM_HOST_PINNED);
                }
                r.mguard_h_stage     = nb;
                r.mguard_h_cap_bytes = copy_bytes;
            }

            status = rad_memcpy_async(r.mguard_h_stage, h_ptr, copy_bytes, cst);
            if (status < 0) break;
            status = rad_stream_sync(cst);
            if (status < 0) break;

            const int32_t K = mguard_.n_groups();
            mguard_shared_row_active_.assign((size_t)n_rows, 0u);
            mguard_shared_row_group_.assign((size_t)n_rows, -1);
            mguard_shared_row_gate_.assign((size_t)n_rows, 0.0f);
            r.mguard_step_scores.assign((size_t)n_rows * (size_t)K, std::nanf(""));
            r.mguard_step_rows = n_rows;

            const uint8_t* h_base = static_cast<const uint8_t*>(r.mguard_h_stage);
            MultilingualGuardState row_states[RAD_SCHED_MAX_SPEC + 1];

            for (const MguardStepSeq& ms : mguard_step_seqs_) {
                for (int32_t j = 0; j < ms.n_pos; ++j) {
                    const int32_t row = ms.first_row + j;
                    if (row < 0 || row >= n_rows) continue;

                    float scores[kMultilingualGuardMaxGroups];
                    bool  finite = false;
                    const uint8_t* rp = h_base + (size_t)row * (size_t)row_bytes;
                    if (dtype == RAD_BF16) {
                        finite = mguard_.project_scores_bf16(
                            reinterpret_cast<const uint16_t*>(rp), scores);
                    } else if (dtype == RAD_F32) {
                        finite = mguard_.project_scores(
                            reinterpret_cast<const float*>(rp), scores);
                    } else {
                        finite = mguard_.project_scores_f16(
                            reinterpret_cast<const uint16_t*>(rp), scores);
                    }

                    if (finite) {
                        std::memcpy(r.mguard_step_scores.data() + (size_t)row * (size_t)K,
                                    scores, (size_t)K * sizeof(float));
                    }

                    if (j == 0) {
                        row_states[0] = ms.committed_state;
                    } else {
                        const int32_t d = j - 1;
                        const int32_t p = ms.is_tree ? ms.draft_parent[d] : d;
                        row_states[j] = (p >= 0 && p < j) ? row_states[p] : row_states[0];
                    }
                    if (ms.row_reset_ema[j] != 0u) {
                        row_states[j].ema_initialized = false;
                        row_states[j].active_group    = -1;
                        std::memset(row_states[j].ema_scores, 0, sizeof(row_states[j].ema_scores));
                    }
                    row_states[j].set_schema_suspended(ms.row_guard1[j] != 0u);
                    row_states[j].set_external_suspended(ms.row_guard2[j] != 0);

                    int32_t k_act = -1;
                    float   g     = 0.0f;
                    if (finite) {
                        mguard_.step_gate_scores(mguard_cfg_, row_states[j], scores, &k_act, &g);
                    }
                    if (k_act >= 0 && g > 0.0f) {
                        mguard_shared_row_active_[(size_t)row] = 1u;
                        mguard_shared_row_group_[(size_t)row]  = k_act;
                        mguard_shared_row_gate_[(size_t)row]   = g;
                        ++n_active;
                    }
                }
            }
        } while (false);
    } else {
        dec = mguard_tp_.wait_follower(want_epoch);
    }

    if (dec.aborted || dec.status < 0) return dec.status < 0 ? dec.status : RAD_E_STATE;
    if (dec.n_active == 0) return RAD_OK;

    if (!r.sampler.has_mguard_probe()) return RAD_OK;
    const int32_t k = (int32_t)std::min<int64_t>(
        std::clamp(mguard_cfg_.top_k, 1, kMultilingualGuardMaxTopK),
        r.sampler.mguard_k());
    if (k <= 0) return RAD_OK;

    r.mguard_cand_ids.assign((size_t)n_rows * (size_t)k, -1);
    r.mguard_cand_vals.assign((size_t)n_rows * (size_t)k, -INFINITY);
    bool any_probe_active = false;
    int pst = r.sampler.probe_raw_topk_stage(&r.ctx, r.program.logits_buf, n_rows,
                                             mguard_shared_row_active_.data(), k,
                                             &any_probe_active);
    if (multi_rank) pst = mguard_tp_.sync_before_collective(pst);
    if (pst < 0) return pst;
    if (!any_probe_active) return RAD_OK;
    RAD_TRY(r.sampler.probe_raw_topk_finish(&r.ctx, n_rows,
                                            mguard_shared_row_active_.data(), k,
                                            r.mguard_cand_ids.data(), r.mguard_cand_vals.data()));

    const SamplerConfig& scfg = r.sampler.config();
    const int64_t voff  = scfg.vocab_off;
    const int64_t width = scfg.n_vocab_local;

    r.mguard_bias_pairs.clear();
    r.mguard_bias_vals.clear();
    for (const MguardStepSeq& ms : mguard_step_seqs_) {
        for (int32_t j = 0; j < ms.n_pos; ++j) {
            const int32_t row = ms.first_row + j;
            if (row < 0 || row >= n_rows || !mguard_shared_row_active_[(size_t)row]) continue;
            MultilingualGuardState scratch_st = ms.committed_state;
            mguard_.compute_sparse_biases(
                mguard_cfg_, scratch_st,
                mguard_shared_row_group_[(size_t)row], mguard_shared_row_gate_[(size_t)row],
                r.mguard_cand_ids.data() + (size_t)row * (size_t)k,
                r.mguard_cand_vals.data() + (size_t)row * (size_t)k,
                k, row, voff, voff + width,
                &r.mguard_bias_pairs, &r.mguard_bias_vals, 1.0f);
        }
    }

    if (r.mguard_bias_vals.empty()) return RAD_OK;

    const int64_t n_entries = (int64_t)r.mguard_bias_vals.size();
    if (r.sampler.has_mguard_logit_bias() && n_entries <= r.sampler.mguard_bias_cap()) {
        return r.sampler.apply_mguard_logit_bias(&r.ctx, r.program.logits_buf, n_rows,
                                                 r.mguard_bias_pairs.data(),
                                                 r.mguard_bias_vals.data(), n_entries);
    }

    const RadStream cst = r.ctx.stream();
    char* const logits = static_cast<char*>(r.ctx.buf_ptr(r.program.logits_buf));
    if (!logits || width <= 0) return RAD_E_STATE;
    if (n_entries > r.mguard_rmw_cap) {
        const int64_t ncap = std::max<int64_t>(n_entries, std::max<int64_t>(64, r.mguard_rmw_cap * 2));
        float* buf = static_cast<float*>(
            rad_dev_alloc(ncap * (int64_t)sizeof(float), RAD_MEM_HOST_PINNED));
        if (!buf) return RAD_E_NOMEM;
        if (r.mguard_rmw_h) {
            (void)rad_stream_sync(cst);
            rad_dev_free(r.mguard_rmw_h, RAD_MEM_HOST_PINNED);
        }
        r.mguard_rmw_h   = buf;
        r.mguard_rmw_cap = ncap;
    }

    struct WriteItem { int64_t elem; float val; };
    std::vector<WriteItem> writes;
    writes.reserve((size_t)n_entries);
    for (int64_t j = 0; j < n_entries; ++j) {
        const int32_t row = r.mguard_bias_pairs[(size_t)(2 * j)];
        const int32_t col = r.mguard_bias_pairs[(size_t)(2 * j + 1)];
        const float   d   = r.mguard_bias_vals[(size_t)j];
        if (!std::isfinite(d) || row < 0 || row >= n_rows || col < 0 || col >= width) continue;
        const int32_t gid = (int32_t)(voff + (int64_t)col);
        const int32_t* rids  = r.mguard_cand_ids.data() + (size_t)row * (size_t)k;
        const float*   rvals = r.mguard_cand_vals.data() + (size_t)row * (size_t)k;
        float cur = std::nanf("");
        for (int32_t c = 0; c < k; ++c) {
            if (rids[c] == gid) { cur = rvals[c]; break; }
        }
        if (!std::isfinite(cur)) continue;
        writes.push_back({ (int64_t)row * width + (int64_t)col, cur + d });
    }
    if (writes.empty()) return RAD_OK;
    std::sort(writes.begin(), writes.end(),
              [](const WriteItem& a, const WriteItem& b) { return a.elem < b.elem; });
    const size_t nw = writes.size();
    for (size_t j = 0; j < nw; ++j) r.mguard_rmw_h[j] = writes[j].val;
    for (size_t j = 0; j < nw; ) {
        size_t end = j + 1;
        while (end < nw && writes[end].elem == writes[end - 1].elem + 1) ++end;
        const int64_t count = (int64_t)(end - j);
        RAD_TRY(rad_memcpy_async(logits + writes[j].elem * (int64_t)sizeof(float),
                                 &r.mguard_rmw_h[j], count * (int64_t)sizeof(float), cst));
        j = end;
    }
    return RAD_OK;
}

/* Advance persistent per-sequence EMA/hysteresis strictly on committed rows (0..so.accepted[i])
 * so rejected speculative draft tokens never corrupt sequence language state. */
void Engine::multilingual_guard_commit_step(const StepPlan& plan, const StepOut& so,
                                            const Scheduler::StepResult& /*res*/) {
    if (!mguard_.loaded() || mguard_step_seqs_.empty() || ranks_.empty() || !ranks_[0]) return;
    if (mguard_gpu_active_) {
        if (!mguard_gpu_step_issued_) {
            mguard_step_seqs_.clear();
            return;
        }
        mguard_gpu_step_issued_ = false;
        mguard_pending_commits_.clear();
        for (const MguardStepSeq& ms : mguard_step_seqs_) {
            const size_t i = ms.plan_idx;
            if (i >= plan.e.size()) continue;
            auto it = mguard_states_.find(ms.seq);
            if (it == mguard_states_.end() || it->second.gpu_slot < 0) continue;
            it->second.gpu_needs_reset = false;
            if (ms.n_pos <= 1) continue; /* n_pos == 1 already committed in-place on GPU! */

            const int32_t acc = (i < so.accepted.size()) ? std::max<int32_t>(0, so.accepted[i]) : 0;
            const int32_t* path =
                (ms.is_tree && (i + 1) * (size_t)RAD_SCHED_MAX_SPEC <= so.path.size())
                    ? so.path.data() + i * RAD_SCHED_MAX_SPEC
                    : nullptr;
            int32_t last_ridx = 0;
            int32_t n_comm = 1;
            for (int32_t j = 0; j < acc && n_comm < ms.n_pos; ++j) {
                const int32_t next_r = path ? path[j] : (j + 1);
                if (next_r >= 0 && next_r < ms.n_pos) {
                    last_ridx = next_r;
                    ++n_comm;
                }
            }
            mguard_pending_commits_.emplace_back(it->second.gpu_slot, ms.first_row + last_ridx);
        }
        mguard_step_seqs_.clear();
        return;
    }
    const Rank& r0 = *ranks_[0];
    const int32_t K = mguard_.n_groups();
    if (r0.mguard_step_rows <= 0 ||
        r0.mguard_step_scores.size() < (size_t)r0.mguard_step_rows * (size_t)K) {
        mguard_step_seqs_.clear();
        return;
    }

    for (const MguardStepSeq& ms : mguard_step_seqs_) {
        const size_t i = ms.plan_idx;
        if (i >= plan.e.size()) continue;
        auto it = mguard_states_.find(ms.seq);
        if (it == mguard_states_.end()) continue;

        const int32_t acc = (i < so.accepted.size()) ? std::max<int32_t>(0, so.accepted[i]) : 0;
        const int32_t* path =
            (ms.is_tree && (i + 1) * (size_t)RAD_SCHED_MAX_SPEC <= so.path.size())
                ? so.path.data() + i * RAD_SCHED_MAX_SPEC
                : nullptr;

        /* Committed rows in chronological order: root row 0, then each accepted draft's row. */
        int32_t committed_ridx[RAD_SCHED_MAX_SPEC + 1];
        int32_t n_comm = 0;
        committed_ridx[n_comm++] = 0;
        for (int32_t j = 0; j < acc && n_comm < ms.n_pos; ++j) {
            const int32_t next_r = path ? path[j] : (j + 1);
            if (next_r >= 0 && next_r < ms.n_pos) committed_ridx[n_comm++] = next_r;
        }

        MultilingualGuardState& st = it->second.state;
        for (int32_t c = 0; c < n_comm; ++c) {
            const int32_t ridx = committed_ridx[c];
            const int32_t row  = ms.first_row + ridx;
            if (row < 0 || row >= r0.mguard_step_rows) continue;
            const float* sc = r0.mguard_step_scores.data() + (size_t)row * (size_t)K;
            if (ms.row_reset_ema[ridx] != 0u) {
                st.ema_initialized = false;
                st.active_group    = -1;
                std::memset(st.ema_scores, 0, sizeof(st.ema_scores));
            }
            st.set_schema_suspended(ms.row_guard1[ridx] != 0u);
            st.set_external_suspended(ms.row_guard2[ridx] != 0);
            int32_t k_act = -1;
            float   g     = 0.0f;
            mguard_.step_gate_scores(mguard_cfg_, st, sc, &k_act, &g);
        }
    }
    mguard_step_seqs_.clear();
}

/* ------------------------------------------------------------------ pure-CPU loop-breaker */

void Engine::stage_loop_breaker_rows(const StepPlan& plan, const StepOut& so) {
    loop_breaker_rows_.clear();
    loop_breaker_any_active_ = false;
    if (loop_breaker_mode_ == LoopBreakerMode::Off || !loop_breaker_vocab_ ||
        so.n_rows <= 0 || score_only_ || embedding_) {
        return;
    }

    LoopBreakerBias row_buf[LoopBreakerSeqState::kMaxBiasesPerRow];

    for (size_t i = 0; i < plan.e.size(); ++i) {
        const StepEntry& e = plan.e[i];
        if (!e.produces_token || i >= so.first_row.size() || so.first_row[i] < 0) continue;
        const Request* r = e.req;
        if (!r || r->state != ReqState::Running) continue;

        auto [it, inserted] = loop_breaker_states_.try_emplace(e.seq);
        LoopBreakerSeqEntry& entry = it->second;
        if (!entry.initialized) {
            const bool effort_off = (r->reasoning_effort == "none" || r->reasoning_effort == "off");
            const bool req_had_span = r->sp.reasoning.has_close_seq();
            ReasoningSpan rspan = r->sp.reasoning;
            if (!req_had_span && loop_breaker_default_span_.has_close_seq()) {
                rspan = loop_breaker_default_span_;
            } else if (req_had_span && rspan.effective_open_len() <= 0 &&
                       loop_breaker_default_span_.effective_open_len() > 0) {
                rspan.copy_open_from(loop_breaker_default_span_, /*update_single=*/true);
            }
            if (meta_.n_vocab > 0 && rspan.has_close_seq()) {
                const int clen = rspan.effective_close_len();
                for (int ci = 0; ci < clen; ++ci) {
                    const int32_t t = rspan.effective_close_tok(ci);
                    if (t < 0 || (int64_t)t >= meta_.n_vocab) {
                        rspan = ReasoningSpan{};
                        break;
                    }
                }
            }
            if (!effort_off && rspan.has_close_seq()) {
                /* Trust chat-template `starts_open` when the request already carried a span
                 * (so literal `<think>` in a user message under `enable_thinking=false` never
                 * flips `starts_open` on); inspect the raw prompt tail only for raw completions. */
                if (!req_had_span && !rspan.starts_open &&
                    !reasoning_prompt_closed_think(r->prompt, rspan) &&
                    reasoning_prompt_starts_open(r->prompt, rspan)) {
                    rspan.starts_open = true;
                }
                entry.span = rspan;
                entry.think.start(entry.span);
                entry.has_think    = true;
                entry.was_in_think = entry.think.inside();
                entry.ctrl.reset(entry.was_in_think);
            } else {
                entry.span         = ReasoningSpan{};
                entry.think        = ReasoningCount{};
                entry.has_think    = false;
                entry.was_in_think = false;
                entry.ctrl.reset(false);
            }
            entry.output_seen = 0;
            entry.initialized = true;
        }

        if (!entry.has_think) continue;

        /* Defensive reset if output ever shrank (e.g. sequence recycle / rollback). */
        if (entry.output_seen > r->output.size()) {
            entry.think.start(entry.span);
            entry.was_in_think = entry.think.inside();
            entry.ctrl.reset(entry.was_in_think);
            entry.output_seen = 0;
        }

        /* Commit-only incremental ingestion over strictly committed generated tokens
         * `r->output[output_seen .. end)`: never feeds prompt tokens, never double-feeds
         * on preemption re-prefill, and never ingests rejected speculative draft tokens. */
        for (; entry.output_seen < r->output.size(); ++entry.output_seen) {
            const int32_t tok = r->output[entry.output_seen];
            const bool prev_in = entry.was_in_think;
            entry.think.push(entry.span, tok);
            const bool now_in = entry.think.inside();
            entry.was_in_think = now_in;
            if (prev_in && !now_in) {
                entry.ctrl.on_leave_think();
                continue;
            }
            if (!prev_in || !now_in || tok < 0) continue;
            const LoopBreakerStepEvents ev = entry.ctrl.commit_token(
                static_cast<uint32_t>(tok), /*in_think_now=*/true,
                *loop_breaker_vocab_, loop_breaker_cfg_);
            if (ev.c1_stage1_entered) lb_c1_stage1_.fetch_add(1, std::memory_order_relaxed);
            if (ev.c1_stage2_entered) lb_c1_stage2_.fetch_add(1, std::memory_order_relaxed);
            if (ev.c2_nudge_entered)  lb_c2_nudge_.fetch_add(1, std::memory_order_relaxed);
            if (ev.c2_stage2_entered) lb_c2_stage2_.fetch_add(1, std::memory_order_relaxed);
        }

        if (entry.ctrl.active()) loop_breaker_any_active_ = true;

        /* Strict `!e.is_prefill` + `<think>`-only gate: never emit biases during prefill or
         * preemption re-prefill, and never emit biases outside `<think>`. */
        if (e.is_prefill || !entry.was_in_think || !entry.ctrl.active()) continue;

        const int32_t n_pos = std::min<int32_t>(1 + std::max<int32_t>(0, e.n_spec),
                                                RAD_SCHED_MAX_SPEC + 1);
        const bool use_host_draft = !e.dev;
        const int32_t* draft_toks = use_host_draft ? (e.draft ? e.draft : r->draft) : nullptr;
        const int32_t  raw_dlen   = use_host_draft ? (e.draft ? e.n_draft : r->n_draft) : 0;
        const int32_t  draft_len  = std::min<int32_t>(raw_dlen, std::max<int32_t>(0, n_pos - 1));
        const int32_t* draft_par  = (use_host_draft && plan.spec_is_tree)
                                        ? (e.draft ? e.draft_parent : r->draft_parent)
                                        : nullptr;

        ReasoningCount think_row[RAD_SCHED_MAX_SPEC + 1];
        uint32_t       depth_row[RAD_SCHED_MAX_SPEC + 1];
        think_row[0] = entry.think;
        depth_row[0] = 0;

        /* When speculative drafts live on device (`e.dev`) or host draft tokens are unavailable,
         * only bias row 0 (committed state) so unobserved draft rows never leak past `</think>`. */
        const int32_t j_lim = (use_host_draft && draft_toks) ? (1 + draft_len) : 1;
        for (int32_t j = 1; j < j_lim; ++j) {
            const int32_t d  = j - 1;
            const int32_t p  = (plan.spec_is_tree && draft_par && draft_par[d] >= 0 &&
                                draft_par[d] <= d)
                                   ? draft_par[d]
                                   : d;
            const int32_t pi = (p >= 0 && p < j) ? p : 0;
            think_row[j] = think_row[pi];
            depth_row[j] = depth_row[pi] + 1u;
            think_row[j].push(entry.span, draft_toks[d]);
        }

        for (int32_t j = 0; j < j_lim; ++j) {
            if (!think_row[j].inside()) continue;
            const uint32_t nb = entry.ctrl.plan_row_biases(
                /*in_think_now=*/true, entry.span, think_row[j].close_matched, depth_row[j],
                *loop_breaker_vocab_, loop_breaker_cfg_,
                row_buf, LoopBreakerSeqState::kMaxBiasesPerRow);
            const int32_t row = so.first_row[i] + j;
            for (uint32_t k = 0; k < nb; ++k) {
                loop_breaker_rows_.push_back(ThinkExitRow{ row, row_buf[k].tok, row_buf[k].bias });
            }
        }
    }
}

void Engine::loop_breaker_commit_step(const StepPlan& /*plan*/, const StepOut& /*so*/,
                                      const Scheduler::StepResult& res) {
    if (loop_breaker_mode_ == LoopBreakerMode::Off || loop_breaker_states_.empty()) return;
    /* Sequence erasure is owned solely by `drain_completed()` so an issued-ahead step carrying
     * a finishing sequence never recreates/replays its state. Only refresh `any_active_` here. */
    if (res.n_finished > 0) {
        bool any_active = false;
        for (const auto& kv : loop_breaker_states_) {
            uint64_t comm_out = 0;
            bool comm_live = true;
            if (sched_.committed_seq(kv.first, &comm_out, &comm_live) && comm_live &&
                kv.second.ctrl.active()) {
                any_active = true;
                break;
            }
        }
        loop_breaker_any_active_ = any_active;
    }
}

/* Read what stream_probe_issue() enqueued, charge the metrics and, at a prompt's or request's
 * end, log the group's line. A newly latched overflow fails every request prefilling in the step
 * just committed and clears the latch on the card, so the next request is measured on its own;
 * the map stays consistent, because the resolve reverts a claim it could not place. */
int Engine::stream_probe_take(const RadBatch* b, bool prefill_done, bool request_end) {
    if (!b || !stream_ctl_p_ || b->n_kv_groups <= 0) return RAD_OK;
    const size_t n = (size_t)b->n_kv_groups;
    if (stream_prev_.size() < n) stream_prev_.assign(n, StreamRead{});
    RadStream st = ranks_[0]->ctx.stream();
    bool       overflowed = false;
    std::string overflow_why;
    for (size_t i = 0; i < n; ++i) {
        const RadKVStream* sv = b->kv[i].stream;
        if (!sv) continue;
        const int32_t* c = stream_ctl_p_ + i * 16;
        /* The counters are three u64s from ctl[4], hence the 8-byte alignment. */
        const uint64_t* ctr = (const uint64_t*)(c + 4);
        StreamRead r;
        r.group       = (int32_t)b->kv[i].group;
        r.misses      = (int64_t)ctr[0];
        r.lookups     = (int64_t)ctr[1];
        r.resolves    = (int64_t)ctr[2];
        r.overflow    = c[3] != 0;
        r.max_union   = c[10];
        r.max_misses  = c[11];
        r.max_claims  = c[12];
        r.slots       = sv->slots;
        r.block_bytes = sv->block_bytes;
        const StreamRead& p = stream_prev_[i];
        const int64_t dm = r.misses - p.misses;
        ranks_[0]->kv.note_stream_traffic(dm, dm * r.block_bytes);
        if (dm > 0 && (sv->covered == 0 || ranks_[0]->kv.stream_past_ring(r.group, b->step & 1)))
            ranks_[0]->kv.break_stream_identity(r.group);
        if (request_end || prefill_done) stream_report(request_end ? "request end" : "prefill complete", r, p);
        if (r.overflow && !p.overflow && !overflowed) {
            overflowed = true;
            const KVGroupPlan* gp = ranks_[0]->kv.plan(r.group);
            const int64_t bs = gp && gp->block_size > 0 ? gp->block_size : 1;
            /* The largest union since bring-up, which for the failing request is the launch that
             * overflowed. */
            overflow_why = fmt(
                "kv streaming overflow: group '%s' ring holds %lld blocks (%lld tokens) and one "
                "resolve launch selected %lld distinct blocks, %lld of them not resident, so the "
                "request is failed; raise --kv-resident above %lld tokens",
                gp ? gp->name.c_str() : "?", (long long)r.slots, (long long)(r.slots * bs),
                (long long)r.max_union, (long long)r.max_misses,
                (long long)(r.max_union * bs));
            RAD_ERR("%s", overflow_why.c_str());
        }
        stream_prev_[i] = r;
    }
    if (overflowed) {
        (void)sched_.fail_prefilling(overflow_why.c_str());
        for (size_t i = 0; i < n; ++i) {
            const RadKVStream* sv = b->kv[i].stream;
            if (sv && sv->ctl) (void)rad_memset_async(sv->ctl + 3, 0, 4, st);
        }
    }
    return RAD_OK;
}

/* One line per group: the cumulative counters, the misses since the previous report and the three
 * largest-launch figures a ring and a claim list are sized from. A launch claims at most
 * `max_seqs * sel_pitch` blocks; a larger `largest launch claims` means that derivation is wrong. */
void Engine::stream_report(const char* when, const StreamRead& r, const StreamRead& prev) {
    const KVGroupPlan* gp = ranks_.empty() ? nullptr : ranks_[0]->kv.plan(r.group);
    RAD_INFO("kv streaming: group '%s' %s: %lld resolves, %lld lookups, %lld misses (+%lld this "
             "interval); ring %lld blocks, largest launch union %lld distinct blocks, largest "
             "launch misses %lld, largest launch claims %lld, overflow %s",
             gp ? gp->name.c_str() : "?", when, (long long)r.resolves, (long long)r.lookups,
             (long long)r.misses, (long long)(r.misses - prev.misses), (long long)r.slots,
             (long long)r.max_union, (long long)r.max_misses, (long long)r.max_claims,
             r.overflow ? "LATCHED" : "no");
}

void Engine::reclaim_tps_events() {
    const int room = Scheduler::kTpsPendingCap - prefill_ev_free_n_;
    if (room <= 0) return;
    const int n = sched_.take_retired_tps_events(prefill_ev_free_ + prefill_ev_free_n_, room);
    prefill_ev_free_n_ += n;
}

int Engine::mark_step_end(const RadBatch* b, StepOut& so) {
    if (embedding_) RAD_TRY(collect_pooled_issue(b, so));
    else if (so.n_rows > 0 && !so.rb) RAD_TRY(collect_issue(so));
    return rad_event_record(step_end_, ranks_[0]->ctx.stream());
}

/* Issue the copy of an embedding step's pooled rows (the first n_seq) into pinned memory on rank
 * 0's stream; every rank holds the same vectors. collect_pooled waits. */
int Engine::collect_pooled_issue(const RadBatch* b, StepOut& /*so*/) {
    if (b->n_seq <= 0) return RAD_OK;
    Rank& r0 = *ranks_[0];
    const void* src = r0.ctx.buf_ptr(r0.program.pooled_buf);
    if (!src) {
        RAD_ERR("the pooled output was declared but never planned");
        return RAD_E_STATE;
    }
    return rad_memcpy_async(pooled_host_, src,
                            (int64_t)b->n_seq * pooled_dim_ * (int64_t)sizeof(float),
                            r0.ctx.stream());
}

/* Hand each sequence's vector to its sink, and set eos for every sequence so the commit finishes
 * it: an embedding request is one step long. The token is never emitted (Request::embed). */
int Engine::collect_pooled(const RadBatch* b, StepOut& so) {
    const StepPlan& plan = sched_.plan();
    so.token.assign(plan.e.size(), 0);
    so.accepted.assign(plan.e.size(), 0);
    so.eos.assign(plan.e.size(), 1);
    if (plan.e.empty()) return RAD_OK;
    RAD_TRY(rad_event_sync(step_end_));
    if ((int64_t)plan.e.size() != (int64_t)b->n_seq) {
        RAD_ERR("an embedding step planned %zu sequences and its batch carries %lld",
                plan.e.size(), (long long)b->n_seq);
        return RAD_E_STATE;
    }
    for (size_t i = 0; i < plan.e.size(); ++i) {
        const StepEntry& e = plan.e[i];
        if (!e.req) continue;
        if (!e.produces_token) {
            RAD_ERR("an embedding step carried part of request %llu's input; an encoder must see "
                    "the whole of it in one step", (unsigned long long)e.req->id);
            return RAD_E_STATE;
        }
        const float* row = pooled_host_ + (int64_t)i * pooled_dim_;
        server::sink_embedding(e.req->sink, row, pooled_dim_);
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ the checkpoint stage */
/* After the KV carve, the snapshot store and Scheduler::init. Every rank carved a stage or none
 * did (KVManager::plan_groups decides on the same config and plans). */
int Engine::ckpt_stage_open() {
    bool staged = !ranks_.empty() && ck_store_.enabled();
    for (auto& rk : ranks_) staged = staged && rk->kv.ckpt_stage() != nullptr;
    if (!staged) return RAD_OK;
    ck_stage_off_.assign(ranks_.size(), {});
    ck_stage_lb_.assign(ranks_.size(), {});
    for (size_t ri = 0; ri < ranks_.size(); ++ri)
        ranks_[ri]->kv.ckpt_stage_layout(&ck_stage_off_[ri], &ck_stage_lb_[ri]);
    ckpt_inside_ = ckpt_snap_ok_;
    sched_.set_ckpt_inside(ckpt_inside_);
    RAD_INFO("checkpoint stage: %s a rank on the card; %s",
             humanb(ranks_[0]->kv.ckpt_stage_bytes()).c_str(),
             ckpt_inside_ ? "a prompt's tail snapshot is taken inside its last chunk"
                          : "every snapshot at a chunk's end");
    return RAD_OK;
}

int Engine::ckpt_stage_arm(const RadBatch* b) {
    if (ck_stage_off_.empty() || ck_stage_off_.size() != ranks_.size() || ck_stage_off_[0].empty())
        return RAD_OK;
    const StepEntry* in = nullptr;
    if (b && b->ckpt_cut > 0)
        for (const StepEntry& e : sched_.plan().e)
            if (e.ckpt_slot >= 0 && e.ckpt_tok >= 0 && e.ckpt_tok + 1 < e.n_tokens) in = &e;
    if (!in) {
        for (size_t ri = 0; ri < ranks_.size(); ++ri)
            ranks_[ri]->ctx.set_ckpt_snap(nullptr, ckpt_slots_, ck_stage_off_[ri], ck_stage_lb_[ri]);
        return RAD_OK;
    }
    if (in->ckpt_tok + 1 != b->ckpt_cut || !state_slots_of(in->seq, &ckpt_slots_)) {
        RAD_ERR("step %d: sequence %llu's checkpoint inside the step (row %d) is not the batch's "
                "(%d), or its state slots are gone", b->step, (unsigned long long)in->seq,
                (int)in->ckpt_tok, (int)b->ckpt_cut);
        return RAD_E_STATE;
    }
    /* The step writes the stage; the last snapshot left it on the same stream (save_checkpoints). */
    for (size_t ri = 0; ri < ranks_.size(); ++ri)
        ranks_[ri]->ctx.set_ckpt_snap(ranks_[ri]->kv.ckpt_stage(), ckpt_slots_,
                                      ck_stage_off_[ri], ck_stage_lb_[ri]);
    return RAD_OK;
}

/* Snapshot after the step that produced the state. Linear state is what the chunk's last token
 * leaves, so the chunker ended the chunk at the checkpoint and copy 0 holds exactly that state; a
 * window snapshot is the window's rows behind the checkpoint, which may lie inside the chunk
 * (plan_chunk) and are still held when it ends. The copy to the host slot is issued before
 * collect_step's readback and before any step issued ahead, which orders the next write of the
 * state after it. Under the scheduler's lock, as the restore. A block drafter's window in the
 * snapshot (drafter_snap_) is saved behind the drafter's context pass (issue_block_drafter),
 * which writes only the drafter's groups. */
int Engine::save_checkpoints() {
    const StepPlan& plan = sched_.plan();
    bool any_save = false;
    for (const StepEntry& e : plan.e)
        if (e.ckpt_slot >= 0 && e.ckpt_tok >= 0) { any_save = true; break; }
    if (any_save) {
        const int ss = sched_.locked([&]() -> int {
            for (const StepEntry& e : plan.e) {
                if (e.ckpt_slot < 0 || e.ckpt_tok < 0) continue;
                if (ckpt_save_skip_) continue;     /* marked by the caller; nothing copied */
                /* A request cancelled while the step was in flight (including a disk checkpoint
                 * restore failure that skipped restoring its recurrent state) still holds its live
                 * state slots until commit() runs; do not overwrite the checkpoint slot with
                 * unrestored or cancelled state. */
                if (!e.req || e.req->state != ReqState::Running) {
                    sched_.skip_ckpt_commit_locked(e.seq, (int64_t)e.ctx_len + e.ckpt_tok + 1);
                    continue;
                }
                if (!state_slots_of(e.seq, &ckpt_slots_)) continue;
                /* The window behind the checkpoint position. This step's chunk reaches it, and
                 * a window slides only from a step's first query, so a miss in a trunk group is a
                 * broken invariant, and committing the slot would leave it holding another
                 * sequence's pages. */
                bool bad_drafter = false;
                if (ranks_[0]->kv.has_window_snapshot() &&
                    !ranks_[0]->kv.window_rows(e.seq, e.ctx_len + e.ckpt_tok + 1,
                                               &ckpt_win_, &bad_drafter)) {
                    /* Only the drafter's window missing: the drafter is an optimisation, so skip
                     * this checkpoint (not committed, counted) instead of failing the engine. */
                    if (bad_drafter) {
                        const int n_bad = ++ckpt_win_missing_;
                        if (n_bad <= 4 || n_bad % 64 == 0)
                            RAD_WARN("sequence %llu: the drafter's window behind checkpoint %d is "
                                     "not held; checkpoint not committed (occurrence %d; first 4, "
                                     "then every 64th)", (unsigned long long)e.seq,
                                     (int)(e.ctx_len + e.ckpt_tok + 1), n_bad);
                        sched_.skip_ckpt_commit_locked(e.seq, (int64_t)e.ctx_len + e.ckpt_tok + 1);
                        continue;
                    }
                    RAD_ERR("sequence %llu: the window behind checkpoint %d is not held",
                            (unsigned long long)e.seq, (int)(e.ctx_len + e.ckpt_tok + 1));
                    return RAD_E_STATE;
                }
                /* A checkpoint inside the step is in the stage already (rad_ckpt_snap) and goes
                 * to the host slot from there in one copy; one at the chunk's end is copied from
                 * the live slots. Fence any async P2P snapshot persistence still writing this slot. */
                if (const int fs = fence_p2p_snap_locked(e.ckpt_slot); fs < 0) {
                    RAD_ERR("sequence %llu: could not fence pending P2P snapshot on slot %d: %s",
                            (unsigned long long)e.seq, (int)e.ckpt_slot, rad_strerror(fs));
                    return fs;
                }
                const bool inside = e.ckpt_tok + 1 < e.n_tokens && !ck_stage_off_.empty();
                const bool disk = ck_store_.disk_mode();
                CheckpointStore::SaveHandle sh;
                if (disk) {
                    const int bs = ck_store_.begin_save(e.ckpt_slot, &sh);
                    if (bs == RAD_E_FULL) {
                        const int n_busy = ++ckpt_disk_busy_;
                        if (n_busy <= 4 || n_busy % 64 == 0)
                            RAD_WARN("sequence %llu: disk checkpoint staging ring busy at pos %d; "
                                     "checkpoint not committed (occurrence %d; first 4, then every "
                                     "64th)", (unsigned long long)e.seq,
                                     (int)(e.ctx_len + e.ckpt_tok + 1), n_busy);
                        sched_.skip_ckpt_commit_locked(e.seq, (int64_t)e.ctx_len + e.ckpt_tok + 1);
                        continue;
                    }
                    if (bs < 0) {
                        RAD_ERR("could not stage sequence %llu into disk checkpoint slot %d: %s",
                                (unsigned long long)e.seq, (int)e.ckpt_slot, rad_strerror(bs));
                        return bs;
                    }
                }
                for (size_t ri = 0; ri < ranks_.size(); ++ri) {
                    auto& rk = ranks_[ri];
                    if (ranks_.size() > 1) (void)rad_dev_set(rk->device);
                    int s = RAD_OK;
                    if (!inside) {
                        s = rk->kv.checkpoint_save(ckpt_slots_.data(), (int)ckpt_slots_.size(),
                                                   e.ckpt_slot, rk->ctx.stream(), &ckpt_win_,
                                                   disk ? sh.ptr : nullptr);
                    } else {
                        /* The layers the step did not snapshot (rad_ckpt_snap) are the ones it did
                         * not change: a drafter head's state, which moves only in the drafter's
                         * passes behind this copy. */
                        s = rk->kv.checkpoint_stage_rest(
                            ckpt_slots_.data(), (int)ckpt_slots_.size(), rk->ctx.stream(),
                            [&](size_t g, int64_t li) { return rk->ctx.ckpt_snapped(g, li); });
                        if (s >= 0)
                            s = rk->kv.checkpoint_stage_out(e.ckpt_slot, rk->ctx.stream(),
                                                            disk ? sh.ptr : nullptr);
                    }
                    if (s >= 0 && disk)
                        s = ck_store_.record_save_event(sh, ri, rk->ctx.stream());
                    if (s < 0) {
                        /* Rank ri may already have enqueued async D2H copies into sh.ptr before
                         * failing (or before record_save_event failed); drain its stream before
                         * abort_save marks sh Free. */
                        if (disk) {
                            (void)rad_stream_sync(rk->ctx.stream());
                            ck_store_.abort_save(sh);
                        }
                        RAD_ERR("rank %d could not snapshot sequence %llu into checkpoint slot "
                                "%d: %s", rk->index, (unsigned long long)e.seq,
                                (int)e.ckpt_slot, rad_strerror(s));
                        if (ranks_.size() > 1) (void)rad_dev_set(ranks_[0]->device);
                        return s;
                    }
                }
                if (ranks_.size() > 1) (void)rad_dev_set(ranks_[0]->device);
                /* RADIANCE_DEBUG_CKPT_HASH=1: wait for the snapshot and log a digest of each
                 * rank's shard, to compare two builds' snapshots byte for byte, and the range of
                 * each group the slot stores at f32. */
                static const bool hash_on = [] {
                    const char* h = std::getenv("RADIANCE_DEBUG_CKPT_HASH");
                    return h && h[0] == '1';
                }();
                if (hash_on) {
                    for (size_t ri = 0; ri < ranks_.size(); ++ri) {
                        auto& rk = ranks_[ri];
                        if (ranks_.size() > 1) (void)rad_dev_set(rk->device);
                        (void)rad_stream_sync(rk->ctx.stream());
                        const unsigned char* p = disk
                            ? (const unsigned char*)sh.ptr + rk->kv.checkpoint_rank_off()
                            : (const unsigned char*)rk->kv.checkpoint_ptr(e.ckpt_slot);
                        const int64_t nb = rk->kv.checkpoint_bytes();
                        const uint64_t h = p ? fnv1a64(p, (size_t)nb) : kFnv1a64Basis;
                        RAD_INFO("ckpt-hash seq=%llu pos=%lld rank=%zu inside=%d bytes=%lld %016llx",
                                 (unsigned long long)e.seq,
                                 (long long)(e.ctx_len + e.ckpt_tok + 1), ri,
                                 (int)(e.ckpt_tok + 1 < e.n_tokens), (long long)nb,
                                 (unsigned long long)h);
                        int64_t off = 0;
                        for (const KVGroupPlan& gp : rk->kv.plans()) {
                            if (!gp.stateful()) continue;
                            const int64_t gb = gp.ck_layer_bytes_per_state() * gp.n_layers;
                            if (p && gp.ck_dtype == RAD_F32 && off + gb <= nb) {
                                const float* x = (const float*)(p + off);
                                float mx = 0.0f;
                                int64_t tiny = 0, over = 0, nz = 0;
                                for (int64_t j = 0; j < gb / 4; ++j) {
                                    const float a = std::fabs(x[j]);
                                    if (a > mx) mx = a;
                                    if (a != 0.0f) ++nz;
                                    if (a != 0.0f && a < 6.103515625e-05f) ++tiny;
                                    if (a > 65504.0f) ++over;
                                }
                                RAD_INFO("ckpt-range seq=%llu rank=%zu group=%s elements=%lld "
                                         "nonzero=%lld max_abs=%g below_f16_normal=%lld "
                                         "above_f16_max=%lld", (unsigned long long)e.seq, ri,
                                         gp.name.c_str(), (long long)(gb / 4), (long long)nz,
                                         (double)mx, (long long)tiny, (long long)over);
                            }
                            off += gb;
                        }
                    }
                    if (ranks_.size() > 1) (void)rad_dev_set(ranks_[0]->device);
                }
                if (disk) ck_store_.commit_save(sh);
            }
            return RAD_OK;
        });
        if (ss < 0) return ss;
    }
    return RAD_OK;
}

/* Scored rows (Request::token_scores): the logits row at a scored prompt's last position, copied
 * to the host before the sampler can rewrite it in place. stage_scored_rows picks the rows while
 * every rank is parked; issue_scored_rows copies one row per rank stream ahead of its sampler;
 * collect_scored_rows reads each request's ids after the step's wait, before the commit. A whole
 * row is copied (512 KB at a 128K vocabulary), which is cheaper than one copy per id.
 *
 * The pinned host buffer is grow-only and its growth is the one part of staging that can fail
 * on resources rather than on a broken program: then the scored requests are the ones cancelled
 * (into `cancel`, applied the way the sampler's cancellations are), not the engine — a request
 * whose scores the box cannot hold is that request's failure, and every other row on this step
 * and every other connection on the server keeps running. */
int Engine::stage_scored_rows(const StepPlan& plan, const StepOut& so,
                              std::vector<uint64_t>& cancel) {
    score_rows_.clear();
    score_only_ = false;
    score_ids_.clear();
    if (embedding_) return RAD_OK;
    std::vector<uint64_t> scored;
    for (size_t i = 0; i < plan.e.size(); ++i) {
        const Request* r = plan.e[i].req;
        if (so.first_row[i] < 0 || !r || !r->token_scores || !r->output.empty()) continue;
        score_rows_.push_back({ so.first_row[i], r->token_scores.get() });
        scored.push_back(r->id);
    }
    if (score_rows_.empty()) return RAD_OK;
    const int64_t n = (int64_t)score_rows_.size();

    /* A scored step reads back the hidden rows and the candidates' table rows instead of whole
     * logits rows (BatchBuilder set the flag on the same facts). */
    const RadBatch* b0 = sched_.batch_for(0);
    score_only_ = b0 && b0->score_only;
    if (score_only_) {
        const Program& p = ranks_[0]->program;
        score_embd_ = p.buffers[p.score_hidden].decl.shape[1];
        for (const auto& sr : score_rows_)
            for (int32_t t : sr.second->tokens) score_ids_.push_back(t);
        std::sort(score_ids_.begin(), score_ids_.end());
        score_ids_.erase(std::unique(score_ids_.begin(), score_ids_.end()), score_ids_.end());
    }
    bool host_failed = false;
    /* The step-wide sibling of the scheduler's kMaxScoredCandidates. That cap bounds one
     * request's candidate list; this one bounds the step's union of them, which otherwise grows
     * toward the whole vocabulary. The readback below is pinned host memory sized by the union and
     * never shrinks, so a step is refused by its count before the allocation is tried: a
     * gigabyte-scale pin that succeeds would stay pinned. The cap is sixteen requests at the
     * per-request maximum; a scored request names a few dozen ids. A step past it is refused the
     * way an allocation failure is: the scored requests cancel and the engine goes on. */
    static const size_t kMaxScoredStepIds = 1u << 16;
    if (score_only_ && score_ids_.size() > kMaxScoredStepIds) {
        RAD_ERR("scored rows: the step names %zu candidate rows, over the step budget of %zu; "
                "cancelling the scored requests, not the engine",
                score_ids_.size(), kMaxScoredStepIds);
        cancel.insert(cancel.end(), scored.begin(), scored.end());
        score_rows_.clear();
        score_only_ = false;
        score_ids_.clear();
        return RAD_OK;
    }
    int64_t failed_rows = 0;
    for (auto& rk : ranks_) {
        const int64_t width = rk->sampler.config().n_vocab_local;
        /* In floats: n logits rows, or the bf16 hidden and table rows of a scored step. */
        int64_t rows = n;
        if (score_only_) {
            const int64_t need = ((n + (int64_t)score_ids_.size()) * score_embd_ + 1) / 2;
            rows = std::max(rows, (need + width - 1) / width);
        }
        if (rows <= rk->score_rows_cap) continue;
        if (ranks_.size() > 1) RAD_TRY(rad_dev_set(rk->device));
        if (rk->score_host) rad_dev_free(rk->score_host, RAD_MEM_HOST_PINNED);
        rk->score_host = static_cast<float*>(
            rad_dev_alloc(rows * width * (int64_t)sizeof(float), RAD_MEM_HOST_PINNED));
        rk->score_rows_cap = rk->score_host ? rows : 0;
        if (!rk->score_host) { host_failed = true; failed_rows = rows; break; }
    }
    if (ranks_.size() > 1) RAD_TRY(rad_dev_set(ranks_[0]->device));
    if (host_failed) {
        RAD_ERR("scored rows: no pinned memory for %lld logits rows; cancelling the scored "
                "requests, not the engine", (long long)failed_rows);
        cancel.insert(cancel.end(), scored.begin(), scored.end());
        score_rows_.clear();
        score_only_ = false;
        score_ids_.clear();
    }
    return RAD_OK;
}

int Engine::issue_scored_rows(Rank& r) {
    const int64_t width = r.sampler.config().n_vocab_local;
    char* const logits = static_cast<char*>(r.ctx.buf_ptr(r.program.logits_buf));
    if (!logits || !r.score_host) return RAD_E_STATE;
    if (score_only_) {
        /* The plugin left the hidden rows and ran no lm_head: read back each scored row's hidden
         * state and the table rows its candidates name, then zero the logits rows the sampler is
         * about to read, so the token it draws (and the caller discards) is drawn from defined
         * values. One rank (BatchBuilder). */
        const int64_t rb = score_embd_ * (int64_t)sizeof(uint16_t);
        const char* hid = static_cast<const char*>(r.ctx.buf_ptr(r.program.score_hidden));
        const char* tab = static_cast<const char*>(r.ctx.weight_ptr(r.program.score_table));
        if (!hid || !tab) return RAD_E_STATE;
        char* host = reinterpret_cast<char*>(r.score_host);
        const int64_t n = (int64_t)score_rows_.size();
        for (int64_t k = 0; k < n; ++k)
            RAD_TRY(rad_memcpy_async(host + k * rb, hid + (int64_t)score_rows_[(size_t)k].first * rb,
                                     rb, r.ctx.stream()));
        for (size_t j = 0; j < score_ids_.size(); ++j)
            RAD_TRY(rad_memcpy_async(host + (n + (int64_t)j) * rb, tab + (int64_t)score_ids_[j] * rb,
                                     rb, r.ctx.stream()));
        return rad_memset_async(logits, 0, n * width * (int64_t)sizeof(float), r.ctx.stream());
    }
    for (size_t k = 0; k < score_rows_.size(); ++k)
        RAD_TRY(rad_memcpy_async(r.score_host + (int64_t)k * width,
                                 logits + (int64_t)score_rows_[k].first * width * 4,
                                 width * 4, r.ctx.stream()));
    return RAD_OK;
}

/* A scored step's logits: the dot product of a row's hidden state with each candidate's table row,
 * bf16 operands widened exactly and summed in f64, then rounded once to f32. */
static float score_dot(const uint16_t* h, const uint16_t* w, int64_t n) {
    double acc = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        const float a = __builtin_bit_cast(float, (uint32_t)h[i] << 16);
        const float b = __builtin_bit_cast(float, (uint32_t)w[i] << 16);
        acc += (double)a * (double)b;
    }
    return (float)acc;
}

int Engine::collect_scored_rows() {
    if (score_rows_.empty()) return RAD_OK;
    /* collect_step's wait fences rank 0's stream; every other rank's copies are fenced here. */
    for (size_t i = 1; i < ranks_.size(); ++i) {
        RAD_TRY(rad_dev_set(ranks_[i]->device));
        RAD_TRY(rad_stream_sync(ranks_[i]->ctx.stream()));
    }
    if (ranks_.size() > 1) RAD_TRY(rad_dev_set(ranks_[0]->device));
    if (score_only_) {
        const uint16_t* host = reinterpret_cast<const uint16_t*>(ranks_[0]->score_host);
        const int64_t n = (int64_t)score_rows_.size();
        for (int64_t k = 0; k < n; ++k) {
            TokenScores& ts = *score_rows_[(size_t)k].second;
            ts.logits.assign(ts.tokens.size(), 0.0f);
            for (size_t j = 0; j < ts.tokens.size(); ++j) {
                const auto it = std::lower_bound(score_ids_.begin(), score_ids_.end(), ts.tokens[j]);
                const int64_t c = it - score_ids_.begin();
                ts.logits[j] = score_dot(host + k * score_embd_, host + (n + c) * score_embd_,
                                         score_embd_);
            }
        }
        score_rows_.clear();
        score_only_ = false;
        return RAD_OK;
    }
    for (size_t k = 0; k < score_rows_.size(); ++k) {
        TokenScores& ts = *score_rows_[k].second;
        ts.logits.assign(ts.tokens.size(), 0.0f);
        for (size_t j = 0; j < ts.tokens.size(); ++j) {
            const int64_t t = ts.tokens[j];
            for (auto& rk : ranks_) {
                const SamplerConfig& sc = rk->sampler.config();
                if (t < sc.vocab_off || t >= sc.vocab_off + sc.n_vocab_local) continue;
                ts.logits[j] = rk->score_host[(int64_t)k * sc.n_vocab_local + (t - sc.vocab_off)];
                break;
            }
        }
    }
    score_rows_.clear();
    return RAD_OK;
}

/* One sampled row's logprobs into the step's table, sized on first use. A non-finite row
 * (RAD_E_INVAL) is left at token -1, and the scheduler fails only that request. A row outside the
 * step, or never staged for logprobs, is an engine error. */
int Engine::row_logprobs(StepOut& so, int32_t row, int32_t token, int32_t at) {
    if (so.lp.empty()) so.lp.resize((size_t)so.n_rows);
    if (at < 0) at = row;
    if (row < 0 || row >= so.n_rows || at >= so.n_rows) return RAD_E_STATE;
    TokenLogprobs& lp = so.lp[(size_t)at];
    const int s = ranks_[0]->sampler.logprobs_for(row, token, &lp);
    if (s == RAD_E_INVAL) { lp = TokenLogprobs{}; return RAD_OK; }
    return s;
}

/* Wait for the sampled ids and build the scheduler's per-sequence arrays. The step path's only
 * host synchronisation: the host needs the tokens to commit and stream them (spec §5.4). */
int Engine::collect_step(const RadBatch* b, StepOut& so) {
    const StepPlan& plan = sched_.plan();
    so.token.assign(plan.e.size(), 0);
    so.accepted.assign(plan.e.size(), 0);
    so.eos.assign(plan.e.size(), 0);
    so.stop_cut.assign(plan.e.size(), 0);
    so.lp.clear();
    so.path.clear();
    if (so.n_rows <= 0) return RAD_OK;

    so.rows.resize((size_t)so.n_rows);
    /* Wait on an event, not the stream: a step issued ahead is queued behind it. With early ids
     * that is the ids' own copy; the step loop waits for the rest after the commit. */
    RAD_TRY(rad_event_sync(so.early ? tok_end_ : step_end_));
    std::memcpy(so.rows.data(), so.rb, (size_t)so.n_rows * sizeof(int32_t));
    so.rb = nullptr;
    RAD_TRY(collect_scored_rows());
    const std::vector<float>& lg = so.lg;
    const int64_t nv = (int64_t)lg.size();
    if (nv > 0) {
        /* Top three of the first sampled row, to tell a fixed spike in the distribution from a
         * sampler that ignores it. */
        int64_t i0 = 0, i1 = 0, i2 = 0;
        for (int64_t i = 1; i < nv; ++i) {
            if (lg[(size_t)i] > lg[(size_t)i0])      { i2 = i1; i1 = i0; i0 = i; }
            else if (lg[(size_t)i] > lg[(size_t)i1]) { i2 = i1; i1 = i; }
            else if (lg[(size_t)i] > lg[(size_t)i2]) { i2 = i; }
        }
        double sum = 0, amax = 0;
        for (int64_t i = 0; i < nv; ++i) { sum += lg[(size_t)i]; amax = std::max(amax, (double)std::fabs(lg[(size_t)i])); }
        RAD_TRACE("step %d logits: top %lld=%.4f  %lld=%.4f  %lld=%.4f   mean %.4f  amax %.4f",
                  b->step, (long long)i0, (double)lg[(size_t)i0], (long long)i1,
                  (double)lg[(size_t)i1], (long long)i2, (double)lg[(size_t)i2],
                  sum / (double)nv, amax);
    }

    for (size_t i = 0; i < plan.e.size(); ++i) {
        if (so.first_row[i] < 0) continue;
        const StepEntry& e = plan.e[i];

        if (e.n_spec > 0) {
            /* Accept draft[k] when it equals the token the target itself drew at position k. This
             * is exact at any temperature without rejection sampling or probability planes,
             * because the sampler gives every verified position its own RNG coordinate
             * (`p.pos = n_out + k`, sampler.cpp): y_k is the target's own draw at that output
             * position, and each later token is conditioned on a prefix accepted only because it
             * matched. The output is a draw from the target.
             *
             * It is not byte-identical to non-speculative decoding above temperature 0: a verify
             * step computes 1 + n_spec rows and split-K depends on M, so logits differ slightly
             * and a pick near a CDF boundary can flip. Greedy output matches exactly; both are
             * deterministic.
             *
             * The cost is a lower acceptance rate than rejection sampling (P(y == x) instead of
             * min(1, p/q)). `so.rows` holds the sampled tokens (the argmax at temperature 0). */
            if (!e.req) continue;
            int32_t out[RAD_SCHED_MAX_SPEC + 1] = { 0 };
            int32_t acc = 0;
            /* A tree step verifies every proposal as a tree (a chain one as the chain-shaped
             * tree), as the card's acceptance does; `path` names the accepted nodes. */
            int32_t path[RAD_SCHED_MAX_SPEC] = { 0 };
            const bool tree = plan.spec_is_tree;
            if (tree)
                RAD_TRY(accept_tree(e.draft, e.draft_parent, e.n_spec,
                                    &so.rows[(size_t)so.first_row[i]], out, path, &acc));
            else
                RAD_TRY(accept_greedy(e.draft, e.n_spec, &so.rows[(size_t)so.first_row[i]], out,
                                      &acc));

            /* Truncated at the first end-of-generation token or active per-request stop token
             * (once `min_tokens` has been reached), so `accepted` and `token` (which drive the KV
             * rollback, the conv cursor and the emitted text) say how far the step really got.
             * `so.eos[i]` stays strictly `is_eog`; `Scheduler::commit` handles `stop_token_ids`
             * independently of `ignore_eos` and grammar `min_tokens` suppression. */
            const int64_t out_before = e.req ? (int64_t)e.req->output.size() : 0;
            const int64_t min_toks   = e.req ? (int64_t)e.req->sp.min_tokens : 0;
            auto is_stop_id = [&](int32_t t) {
                if (!e.req) return false;
                for (int32_t sid : e.req->sp.stop_token_ids)
                    if (sid == t) return true;
                return false;
            };
            for (int32_t k = 0; k < acc; ++k) {
                const bool eog = vocab_ && vocab_->is_eog(out[k]);
                const bool stop_hit = out_before + k >= min_toks && is_stop_id(out[k]);
                if (eog || stop_hit) {
                    if (!eog && stop_hit) so.stop_cut[i] = 1;
                    acc = k;
                    break;
                }
            }

            so.accepted[i] = acc;
            so.token[i]    = out[acc];
            so.eos[i]      = (vocab_ && vocab_->is_eog(so.token[i])) ? 1 : 0;
            if (tree) {
                if (so.path.empty()) so.path.assign(plan.e.size() * RAD_SCHED_MAX_SPEC, 0);
                for (int32_t t = 0; t < acc; ++t) so.path[i * RAD_SCHED_MAX_SPEC + t] = path[t];
            }
            /* Each emitted token's logprobs come from its own row, the distribution it was drawn
             * from: on a tree, the row of the node it follows. They are filed as the entry's j-th
             * emitted token (StepResult::lp), whichever row they came from. */
            if (e.req && e.req->sp.n_probs >= 0)
                for (int32_t j = 0; j <= acc; ++j) {
                    const int32_t from = tree && j > 0 ? path[j - 1] : j;
                    RAD_TRY(row_logprobs(so, so.first_row[i] + from, out[j],
                                         so.first_row[i] + j));
                }
            /* Advance the grammar over every emitted token, accepted drafts included, up to the
             * truncated `acc`, so it sees exactly what the client sees. */
            if (e.req)
                for (auto& rk : ranks_)
                    for (int32_t j = 0; j <= acc; ++j) {
                        const int as = rk->sampler.accept_token(e.req->id, out[j]);
                        /* A parse that outgrew the grammar's bounds fails the request at its next
                         * mask; not an engine defect. */
                        if (as == RAD_E_FULL || as == RAD_E_NOMEM)
                            RAD_WARN("engine: req %llu: its grammar's parse outgrew the bounds a "
                                     "grammar may use at token %d; the request fails at its next "
                                     "step", (unsigned long long)e.req->id, out[j]);
                        else if (as < 0)
                            RAD_ERR("engine: req %llu emitted token %d (position %d of %d "
                                    "accepted, n_spec %d) that its grammar forbids -- the mask and "
                                    "the pick disagree. The same condition on the speculative WALK "
                                    "is expected and is a debug line in gbnf.cpp; only this one, "
                                    "on an ACCEPTED token, is a defect.",
                                    (unsigned long long)e.req->id, out[j], j, acc, e.n_spec);
                    }
            continue;
        }
        so.token[i] = so.rows[(size_t)so.first_row[i]];
        so.eos[i]   = (vocab_ && vocab_->is_eog(so.token[i])) ? 1 : 0;
        if (e.req && e.req->sp.n_probs >= 0)
            RAD_TRY(row_logprobs(so, so.first_row[i], so.token[i]));
        /* Advance the grammar on every rank: each builds the mask for its own vocabulary shard from
         * its own automaton. */
        if (e.req)
            for (auto& rk : ranks_) rk->sampler.accept_token(e.req->id, so.token[i]);
    }

    /* Update may_speculate here, because a lazy grammar becomes constraining inside accept_token
     * above; a stale value would give a constrained request a draft the sampler refuses. */
    for (size_t i = 0; i < plan.e.size(); ++i) {
        const StepEntry& e = plan.e[i];
        if (!e.req) continue;
        Request* r = const_cast<Request*>(e.req);
        r->may_speculate = ranks_[0]->sampler.allows_speculation(r->id);
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ the KV loan */
/* The only place the boundary between the KV cache and the expert slab moves.
 *
 * The budget divides the card once at startup, so an unused KV block is VRAM no expert can use.
 * The cache therefore lends what it does not hold at addresses it already owns: no allocation,
 * mapping or driver call. There is exactly one lender, so the same memory is never in two pools.
 *
 * The order is the safety argument:
 *
 *   1. the cache reports what it can spare (above its highest held block, less its buffer);
 *   2. the cache's mark is set to the larger of that and what any rank's slab actually holds, so
 *      a shrink completes only as units leave the slots;
 *   3. only then are the slabs told the offer, which they fill into or drain out of.
 *
 * A request that cannot wait for a shrink takes the blocks at once through a callback into every
 * slab (KVManager::set_reclaim, installed in start()). */
void Engine::loan_tick(bool idle) {
    if (!lending_) return;
    const uint64_t now = rad_mono_ns();
    if (now - loan_last_ns_ < 100000000ull) return;    /* 100 ms */
    loan_last_ns_ = now;

    /* Under the scheduler's lock: the loan moves rank 0's live mark and free count, which an HTTP
     * thread's cancel changes and /metrics reads under that lock. */
    const auto lk = sched_.hold();
    Rank& lead = *ranks_[0];

    /* tier_tick has already released every entry whose host copy landed, so `spare` counts
     * finished conversations. The loan grows only in steps of at least a prefill chunk, so small
     * fluctuations do not move the boundary; it shrinks at once, the cache regaining blocks as the
     * slabs vacate them. */
    const int64_t cur   = lead.kv.loan_tokens();
    const int64_t spare = lead.kv.spare_tokens();
    const int64_t chunk = std::max<int64_t>(cfg_.max_tok, 1);
    int64_t offer = cur;
    if (spare < cur || (spare >= cur + chunk && (idle || !sched_.prefill_active_locked()))) offer = spare;
    int64_t held = 0;
    for (auto& r : ranks_) held = std::max(held, r->mover.loan_held(Mover::kLendKV));

    /* The cache moves first when the loan grows, the slabs first when it shrinks, so no block is
     * ever both a cache block and a slab slot. */
    if (lead.kv.set_loan(std::max(offer, held)) < 0) {
        RAD_ERR("kv loan: the cache refused a loan of %lld tokens it said it could spare; lending "
                "stops", (long long)std::max(offer, held));
        lending_ = false;
        return;
    }
    for (size_t i = 1; i < ranks_.size(); ++i) (void)ranks_[i]->kv.follow(lead.kv);
    for (auto& r : ranks_) {
        if (rad_dev_set(r->device) < 0) continue;
        (void)r->mover.set_loan(Mover::kLendKV, offer);
        if (idle) {
            const int st = r->mover.idle_tick(&r->heat);
            if (st < 0) RAD_WARN("rank %d: filling the lent slots while idle: %s", r->index,
                                 rad_strerror(st));
        }
    }
    (void)rad_dev_set(ranks_[0]->device);
}

/* ------------------------------------------------------------------ the arena's level */
/* Pick the step's arena level and how much of the arena the slab may keep. A step's rows are its
 * tokens or, for the drafter's passes, one per drafted position per sequence; the smallest level
 * serving that many is used, else the full plan, which lends nothing.
 *
 * If the level needs memory the slab holds, it is reclaimed synchronously before the step: units
 * in those slots revert to their host copies (an address change, not a copy) and both streams
 * that can read a slot are drained. A prefill pays this on its first chunk only, since the loan
 * does not regrow until steps have been small for a while (arena_tick). */
int Engine::arena_step(const RadBatch* b, bool rank0_only) {
    if (arena_rows_.size() <= 1 || !b) return RAD_OK;
    /* An encoder pass needs the full plan: its activations are sized by the pass, and a plugin
     * declares them small under shape_probe. */
    const int64_t per_seq = std::max<int64_t>(1 + std::max(cfg_.n_spec, 0), drafter_.block);
    const int64_t need = b->enc ? INT64_MAX : std::max<int64_t>(
        b->n_tok, (int64_t)b->n_seq * per_seq);
    const int level = arena_level(need);
    const uint64_t now = rad_mono_ns();
    arena_last_ = arena_rows_[(size_t)level];
    if (arena_last_ >= arena_floor_) { arena_floor_ = arena_last_; arena_floor_ns_ = now; }
    /* Whether the next step continues a prompt, so the stager stages its first layers at this
     * step's end. Never for a step issued ahead (a decode step whose plan the scheduler does not
     * hold). */
    const bool more = b->phase != RAD_PHASE_DECODE && sched_.prefill_continues();
    const size_t n_ranks = rank0_only ? std::min<size_t>(1, ranks_.size()) : ranks_.size();
    for (size_t ri = 0; ri < n_ranks; ++ri) {
        auto& r = ranks_[ri];
        const int64_t allow = r->arena_lent[(size_t)level];
        if (r->mover.loan(Mover::kLendArena) > allow ||
            r->mover.loan_held(Mover::kLendArena) > allow) {
            RAD_TRY(rad_dev_set(r->device));
            const int st = r->mover.reclaim(Mover::kLendArena, allow, &r->heat);
            if (st < 0) {
                RAD_ERR("rank %d: taking the arena back from the expert slab for a %lld-token step: "
                        "%s", r->index, (long long)b->n_tok, rad_strerror(st));
                return st;
            }
        }
        RAD_TRY(r->ctx.set_level(level));
        /* The full plan lends nothing, so its top (the staging region) is the step's ring; the
         * span's shared level keeps a place of its own for it (stager.h); every other level
         * lends both. */
        char* const ring = level == 0 ? r->stager.ring_full()
                         : arena_last_ == arena_span_rows_ && r->arena_low_off >= 0
                               ? r->stager.ring_low() : nullptr;
        r->stager.set_ring(ring);
        /* The next step's first layers go ahead only from the full plan, into the region at the
         * top that no level's buffers use. At the shared level the ring is memory the full plan
         * computes in, and a copy still going there when such a step starts would race it; a
         * pass's own copies are behind its own ops, which wait for them. */
        r->stager.set_next_prefill(more && level == 0);
    }
    if (ranks_.size() > 1) (void)rad_dev_set(ranks_[0]->device);
    return RAD_OK;
}

/* Starts the planned tier copy on every rank's transfer stream; a rank that fails to start keeps
 * its error in copy_st. */
void Engine::issue_planned_copy(TierPump& P) {
    std::lock_guard<std::mutex> tlk(tierx_mu_);
    P.copy_st.assign(ranks_.size(), 0);
    for (size_t i = 0; i < ranks_.size(); ++i) {
        const int st = ranks_[i]->tierx.issue_copy(P.copy, ranks_[i]->ctx.stream());
        if (st < 0) P.copy_st[i] = st;
    }
    if (ranks_.size() > 1) (void)rad_dev_set(ranks_[0]->device);
}

int Engine::arena_level(int64_t rows) const { return arena_level_for(arena_rows_, rows); }

/* The arena loan grows only after large steps stop. A prefill is chunks with decode steps between,
 * and lending after every chunk would refill and recall the slab each time. So the floor (the
 * largest step seen) holds for two seconds after it was last reached, then falls to the latest
 * step's size. */
void Engine::arena_tick(uint64_t now_ns) {
    if (arena_rows_.size() <= 1) return;
    if (arena_last_ < arena_floor_ && now_ns - arena_floor_ns_ > 2000000000ull) {
        arena_floor_ = arena_last_;
        arena_floor_ns_ = now_ns;
    }
    const int level = arena_level(arena_floor_);
    for (auto& r : ranks_) {
        const int64_t want = r->arena_lent[(size_t)level];
        if (want <= r->mover.loan(Mover::kLendArena)) continue;
        if (rad_dev_set(r->device) < 0) continue;
        (void)r->mover.set_loan(Mover::kLendArena, want);
    }
    if (ranks_.size() > 1) (void)rad_dev_set(ranks_[0]->device);
}

/* ------------------------------------------------------------------ the idle-tier tick */
/* Runs every iteration, busy or idle. A host copy is reported once its event signals, so the
 * first tick after it lands collects it and hands out the next; a slower clock would only delay
 * releasing a finished conversation's VRAM. When the host tier has refused a copy for lack of
 * arena room, room is made at once.
 *
 * The scheduler's lock covers only the bookkeeping (planning and reporting touch rank 0's
 * manager, the prefix cache and the index an HTTP cancel changes). Issuing and polling touch none
 * of that, and a transfer's records stay pending while it is out. */
bool Engine::poll_restore_locked() {
    if (!pump_ || !pump_->restore_active.load(std::memory_order_relaxed) ||
        ranks_.empty() || !ranks_[0]->tierx.enabled())
        return false;
    TierPump& P = *pump_;
    TierPump::PendingRestore& R = P.restore;
    Rank& lead = *ranks_[0];
    bool all = true, all_ok = true;
    for (size_t i = 0; i < ranks_.size(); ++i) {
        if (R.rank_st[i] == 0) R.rank_st[i] = ranks_[i]->tierx.restore_state();
        if (R.rank_st[i] == 0) all = false;
        else if (R.rank_st[i] < 0) all_ok = false;
    }
    if (ranks_.size() > 1) (void)rad_dev_set(lead.device);
    if (!all) return false;

    const uint64_t now = rad_mono_ns();
    std::vector<char> final_ok(R.jobs.size(), 0);
    for (size_t i = 0; i < R.jobs.size(); ++i)
        final_ok[i] = (all_ok && i < R.enqueued_ok.size() && R.enqueued_ok[i]) ? 1 : 0;

    RestoreResult final_res = all_ok ? R.plan_res : RestoreResult::Cut;
    std::vector<BlockHash> held_keys;
    const int rep = report_tier_jobs(R.jobs, final_ok, now);
    if (rep < 0) {
        final_res = RestoreResult::Cut;
    } else {
        PrefixCache& pc = lead.prefix;
        const std::vector<int32_t>& cg = pc.entry_groups();
        held_keys.reserve(R.jobs.size());
        bool streams_drained = false;
        bool drain_failed = false;
        for (size_t i = 0; i < R.jobs.size(); ++i) {
            TierJob& j = R.jobs[i];
            if (!final_ok[i]) { final_res = RestoreResult::Cut; continue; }
            const int rb = pc.rebind(j.key, j.blocks);
            if (rb == RAD_OK) {
                held_keys.push_back(j.key);
            } else if (rb == RAD_E_STATE) {
                /* Key was republished in VRAM by another sequence while the restore was in flight:
                 * release our redundant reservations and re-point IdleTiers at the live resident
                 * blocks so report_pass()'s j.blocks assignment cannot point at freed blocks. */
                if (!streams_drained && !drain_failed) {
                    if (drain_tier_streams() < 0) { drain_failed = true; final_res = RestoreResult::Cut; }
                    else streams_drained = true;
                }
                if (streams_drained) {
                    for (size_t k = 0; k < cg.size() && k < j.blocks.size(); ++k)
                        if (j.blocks[k] >= 0) lead.kv.release_block(cg[k], j.blocks[k]);
                }
                std::vector<int32_t> live_blocks;
                if (pc.resident_blocks(j.key, &live_blocks))
                    lead.tiers.rebound(j.key, live_blocks, now, 0);
                else
                    lead.tiers.forget(j.key);
                held_keys.push_back(j.key);
            } else {
                /* No entry to land in: release the reserved blocks and forget the tier record,
                 * which would otherwise release them later from under their next owner. */
                if (!streams_drained && !drain_failed) {
                    if (drain_tier_streams() < 0) { drain_failed = true; final_res = RestoreResult::Cut; }
                    else streams_drained = true;
                }
                if (streams_drained) {
                    for (size_t k = 0; k < cg.size() && k < j.blocks.size(); ++k)
                        if (j.blocks[k] >= 0) lead.kv.release_block(cg[k], j.blocks[k]);
                }
                lead.tiers.forget(j.key);
            }
        }
    }
    lead.tiers.note_restore((int64_t)(now - R.t0_ns));
    const uint64_t done_id = R.req_id;
    const bool cancelled = R.cancelled;
    std::vector<uint64_t> waiters = std::move(R.waiters);
    P.restore = {};
    P.restore_active.store(false, std::memory_order_release);
    if (!cancelled) {
        if (!held_keys.empty()) lead.prefix.hold_keys(done_id, held_keys);
        P.restore_done[done_id] = final_res;
        P.restore_completed_ids.push_back(done_id);
    }
    /* Always release secondary warm waiters so Scheduler::step() clears their restoring bit
     * even if admission is capped or the primary request was cancelled mid-restore. */
    for (uint64_t wid : waiters) P.restore_completed_ids.push_back(wid);
    return true;
}

void Engine::tier_tick() {
    Rank& lead = *ranks_[0];
    if (!pump_ || !lead.tierx.enabled()) {
        if (sched_.exporting() > 0 || sched_.exports_pending() > 0) {
            export_due_.clear();
            sched_.take_exports(&export_due_);
            for (const Scheduler::ExportDue& d : export_due_)
                sched_.finish_export(d.id, d.gen, RAD_E_UNSUPPORTED, true, d.is_final,
                                     /*copy_owned=*/false);
            export_due_.clear();
        }
        return;
    }
    if (p2p_stream_sink_ && p2p_stream_sink_->pending()) drain_stream_imports();
    if (!p2p_snap_pending_.empty()) {
        const auto lk = sched_.hold();
        poll_p2p_snaps_locked();
    }

    TierPump& P = *pump_;
    const uint64_t now = rad_mono_ns();

    /* ---- an async restore that has landed on every rank is rebound ------------------------- */
    bool restore_landed = false;
    if (P.restore_active.load(std::memory_order_acquire)) {
        const auto lk = sched_.hold();
        restore_landed = poll_restore_locked();
    }
    if (restore_landed) sched_.wake();

    auto finish_idle_copy = [&](bool wait) -> int {
        if (P.copy.empty()) return RAD_OK;
        bool all = true, good = true;
        for (size_t i = 0; i < ranks_.size(); ++i) {
            if (P.copy_st[i] == 0)
                P.copy_st[i] = wait ? ranks_[i]->tierx.wait_copy() : ranks_[i]->tierx.copy_state();
            if (P.copy_st[i] == 0) all = false;
            else if (P.copy_st[i] < 0) good = false;
        }
        if (ranks_.size() > 1) (void)rad_dev_set(lead.device);
        if (!all) return RAD_OK;
        if (lead.tierx.verifying_replicated()) {
            for (size_t i = 1; i < ranks_.size(); ++i)
                for (const TierJob& j : P.copy) {
                    uint64_t sum = 0;
                    if (ranks_[i]->tierx.take_replicated_sum(j.key, &sum) && good &&
                        !lead.tiers.doomed(j.key))
                        (void)lead.tierx.verify_replicated(j, (int)i, sum);
                }
        }
        const std::vector<char> ok(P.copy.size(), good ? 1 : 0);
        int st = RAD_OK;
        {
            const auto lk = sched_.hold();
            st = report_tier_jobs(P.copy, ok, now);
        }
        P.copy.clear();
        return st;
    };

    /* ---- prefill-only requests (and streaming chunks) handed off to async export_thread_ ---- */
    if (sched_.exports_pending() > 0) {
        if (export_inflight_.load(std::memory_order_acquire) == 0) (void)finish_idle_copy(true);
        export_pump_start();
        export_due_.clear();
        sched_.take_exports(&export_due_);
        std::vector<Export> batch;
        for (Scheduler::ExportDue& d : export_due_) {
            int snap_err = RAD_OK;
            bool snap_queued = false;
            bool tail_ref_held = false;
            {
                /* P1 fix: acquire export_copy_refs under sched_.hold() BEFORE queuing any
                 * snapshot DMA on ctx.stream() so preemption/cancel cannot free live slots
                 * while the GPU copy is in flight. */
                const auto lk = sched_.hold();
                if (!sched_.begin_export_locked(d.id, d.gen, d.is_final)) continue;
                tail_ref_held = true;
                if (d.is_final && d.parcel && d.parcel->snap_slot >= 0) {
                    d.parcel->has_snapshot = false;
                    if (!state_slots_of(d.id, &ckpt_slots_) ||
                        (lead.kv.has_window_snapshot() &&
                         !lead.kv.window_rows(d.id, d.parcel->n_tokens, &ckpt_win_))) {
                        snap_err = RAD_E_STATE;
                    } else {
                        int32_t ps = -1;
                        const bool exact = parcel_layout_.geom_matches(d.parcel->p2p_target_layout);
                        /* checkpoint_save_to_p2p_sliced() does not narrow checkpoint dtypes; when
                         * geometry differs and checkpoint_dtype is narrowed, skip P2P snap alloc
                         * so we fall back cleanly to the converting host checkpoint_save_to() path. */
                        const bool p2p_snap_ok = exact || lead.kv.checkpoint_dtype() == 0;
                        if (p2p_snap_ok && d.parcel->is_p2p() && d.parcel->p2p_arena &&
                            d.parcel->p2p_arena->snaps_enabled())
                            ps = d.parcel->p2p_arena->alloc_snap();
                        if (ps >= 0) {
                            d.parcel->p2p_snap_slot.store(ps, std::memory_order_release);
                            for (size_t ri = 0; ri < ranks_.size(); ++ri) {
                                auto& rk = ranks_[ri];
                                if (ranks_.size() > 1) (void)rad_dev_set(rk->device);
                                snap_queued = true;
                                snap_err = exact
                                    ? rk->kv.checkpoint_save_to_raw(
                                          ckpt_slots_.data(), (int)ckpt_slots_.size(),
                                          d.parcel->p2p_arena->snap_at((int)ri, ps),
                                          rk->ctx.stream(), &ckpt_win_)
                                    : rk->kv.checkpoint_save_to_p2p_sliced(
                                          ckpt_slots_.data(), (int)ckpt_slots_.size(), (int32_t)ri,
                                          parcel_layout_, d.parcel->p2p_target_layout,
                                          *d.parcel->p2p_arena, ps, rk->ctx.stream(), &ckpt_win_);
                                if (snap_err < 0) break;
                            }
                            if (ranks_.size() > 1) (void)rad_dev_set(lead.device);
                            if (snap_err == RAD_OK) {
                                d.parcel->has_snapshot = true;
                                d.parcel->p2p_snap_ready = true;
                            }
                        } else {
                            for (auto& rk : ranks_) {
                                if (ranks_.size() > 1) (void)rad_dev_set(rk->device);
                                snap_queued = true;
                                snap_err = rk->kv.checkpoint_save_to(ckpt_slots_.data(),
                                                                     (int)ckpt_slots_.size(),
                                                                     d.parcel->snapshot(),
                                                                     rk->ctx.stream(), &ckpt_win_);
                                if (snap_err < 0) break;
                            }
                            if (ranks_.size() > 1) (void)rad_dev_set(lead.device);
                            if (snap_err == RAD_OK) d.parcel->has_snapshot = true;
                        }
                    }
                }
            }
            (void)tail_ref_held;

            std::shared_ptr<ExportEvents> evs;
            {
                std::lock_guard<std::mutex> qlk(export_q_mu_);
                if (!export_ev_pool_.empty()) {
                    evs = std::move(export_ev_pool_.back());
                    export_ev_pool_.pop_back();
                }
            }
            if (!evs) {
                evs = std::make_shared<ExportEvents>();
                evs->ev.assign(ranks_.size(), nullptr);
                evs->dev.assign(ranks_.size(), -1);
                for (size_t i = 0; i < ranks_.size(); ++i) {
                    evs->dev[i] = ranks_[i]->device;
                    if (ranks_.size() > 1) (void)rad_dev_set(ranks_[i]->device);
                    if (rad_event_create(&evs->ev[i]) != RAD_OK) {
                        evs->ev[i] = nullptr;
                        if (snap_err == RAD_OK) snap_err = RAD_E_DEVICE;
                    }
                }
            }
            evs->incomplete = false;
            for (size_t i = 0; i < ranks_.size(); ++i) {
                if (ranks_.size() > 1) (void)rad_dev_set(ranks_[i]->device);
                if (!evs->ev[i] || rad_event_record(evs->ev[i], ranks_[i]->ctx.stream()) != RAD_OK) {
                    if (snap_err == RAD_OK) snap_err = RAD_E_DEVICE;
                    if (ranks_[i]->ctx.quiesce() < 0) evs->incomplete = true;
                }
            }
            if (ranks_.size() > 1) (void)rad_dev_set(lead.device);

            int64_t cur = d.from_entry;
            if (d.parcel && d.parcel->p2p_streaming && d.parcel->p2p_arena) {
                const int64_t cap = d.parcel->p2p_arena->capacity_slots();
                const int64_t ring_share = cap >= 8 ? (cap / 4) : std::max<int64_t>(1, cap / 2);
                const int64_t max_sub = std::min<int64_t>(ring_share,
                                                          std::max<int64_t>(1, P.max_copy));
                while (d.to_entry - cur > max_sub) {
                    bool sub_ok = false;
                    {
                        const auto lk = sched_.hold();
                        sub_ok = sched_.begin_export_locked(d.id, d.gen, /*is_final=*/false);
                    }
                    if (!sub_ok) break;
                    Export x;
                    x.id = d.id; x.gen = d.gen; x.parcel = d.parcel;
                    x.from_entry = cur; x.to_entry = cur + max_sub;
                    x.is_final = false; x.ready_ev = evs; x.t0 = now;
                    batch.push_back(std::move(x));
                    cur += max_sub;
                }
            }
            Export x;
            x.id = d.id; x.gen = d.gen; x.parcel = std::move(d.parcel);
            x.from_entry = cur; x.to_entry = d.to_entry;
            x.is_final = d.is_final; x.snap_queued = snap_queued; x.snap_err = snap_err;
            x.ready_ev = std::move(evs); x.t0 = now;
            batch.push_back(std::move(x));
        }
        if (!batch.empty()) {
            {
                std::lock_guard<std::mutex> qlk(export_q_mu_);
                export_inflight_.fetch_add((int64_t)batch.size(), std::memory_order_acq_rel);
                for (Export& x : batch) export_q_.push_back(std::move(x));
            }
            export_q_cv_.notify_one();
        }
    }

    /* While export_thread_ owns tierx for handoff exports, skip idle writebacks on step_loop. */
    if (export_inflight_.load(std::memory_order_acquire) == 0) {
        if (finish_idle_copy(false) < 0) return;

        /* ---- the next idle writeback copy -------------------------------------------------- */
        if (P.copy.empty() && !P.restore_active.load(std::memory_order_acquire) &&
            lead.tiers.writeback_waiting()) {
            {
                const auto lk = sched_.hold();
                lead.tiers.plan_writeback(P.max_copy, &P.copy);
            }
            if (!P.copy.empty()) issue_planned_copy(P);
        }
    }

    /* ---- what is not live leaves VRAM -------------------------------------------------------- */
    /* Release an entry once its host copy has landed, if the expert slab can use the blocks; a
     * later turn restores it with a copy. Otherwise (no lending, or the loan already covers every
     * slab slot) it stays in VRAM, and a request needing room takes it through trim. Snapshots
     * are already in host memory. Stragglers with no host copy coming go too (PrefixCache::
     * drop_clean): a few thousand such tokens near the top of the pool would otherwise hold the
     * whole loan at zero until the server restarts. Freshly rebound blocks are pinned via
     * PrefixCache::hold_keys until admission, so drop_clean skips only those while continuing to
     * release unrelated clean entries; skip only while an async restore is actively in flight. */
    if (lending_) {
        int64_t ceiling = 0;
        for (auto& r : ranks_) ceiling = std::max(ceiling, r->mover.loan_ceiling(Mover::kLendKV));
        const auto lk = sched_.hold();
        if (!P.restore_active.load(std::memory_order_acquire) &&
            lead.kv.loan_tokens() < ceiling)
            (void)lead.prefix.drop_clean(ceiling);
    }

    /* ---- capacity ---------------------------------------------------------------------------- */
    /* When the host arena refused copies, drop host-only entries worth less than them to make
     * room (IdleTiers::plan). Drops move no bytes, so the plan is reported at once. */
    if (lead.tiers.starved()) {
        std::vector<TierJob> jobs;
        lead.tiers.plan(P.slow_budget, &jobs);
        if (!jobs.empty()) {
            const std::vector<char> ok(jobs.size(), 1);
            const auto lk = sched_.hold();
            if (report_tier_jobs(jobs, ok, now) < 0) return;
        }
    }
}

void Engine::expire_tick(uint64_t now_ns) {
    if (cfg_.prefix_cache_ttl <= 0 || now_ns - expire_last_ns_ < 1000000000ull) return;
    expire_last_ns_ = now_ns;
    /* --prefix-cache-ttl-stop: normal expiry still discards older entries; only the last cached
     * entry is kept, and the fleet stops the idle model gracefully so --prefix-cache-save keeps
     * it. Without that switch the last entry expires like every other one. */
    PrefixCache& pc = ranks_[0]->prefix;
    if (!pc.enabled()) {
        prefix_ttl_stop_pending_.store(false, std::memory_order_release);
        return;
    }
    const auto lk = sched_.hold();
    bool stopped = false;
    (void)pc.expire(now_ns, (uint64_t)cfg_.prefix_cache_ttl * 1000000000ull,
                    cfg_.prefix_cache_ttl_stop, &stopped);
    prefix_ttl_stop_pending_.store(stopped, std::memory_order_release);
}

bool Engine::flush_copies() {
    if (!pump_ || !ranks_[0]->tierx.enabled()) return false;
    if (export_inflight_.load(std::memory_order_acquire) > 0) return false;
    TierPump& P = *pump_;
    /* Copies and restores share each rank's transfer stream; never stall on wait_copy or enqueue
     * new writebacks while an async restore is in flight. */
    if (P.restore_active.load(std::memory_order_acquire)) return false;
    Rank& lead = *ranks_[0];
    bool landed = false;
    const uint64_t t0 = rad_mono_ns();
    /* Counted only when something was in flight or waiting. */
    struct Note {
        IdleTiers& t; uint64_t t0; bool worked = false;
        ~Note() { if (worked) t.note_flush((int64_t)(rad_mono_ns() - t0)); }
    } note{lead.tiers, t0};
    /* Bounded: each round lands one batch of P.max_copy entries; a larger shortfall cannot be
     * relieved in one step. */
    for (int round = 0; round < 64; ++round) {
        if (P.copy.empty()) {
            if (!lead.tiers.writeback_waiting()) break;
            lead.tiers.plan_writeback(P.max_copy, &P.copy);
            if (P.copy.empty()) break;
            issue_planned_copy(P);
        }
        note.worked = true;
        bool good = true;
        for (size_t i = 0; i < ranks_.size(); ++i) {
            if (P.copy_st[i] == 0) P.copy_st[i] = ranks_[i]->tierx.wait_copy();
            if (P.copy_st[i] < 0) good = false;
        }
        if (ranks_.size() > 1) (void)rad_dev_set(lead.device);
        const std::vector<char> ok(P.copy.size(), good ? 1 : 0);
        if (report_tier_jobs(P.copy, ok, rad_mono_ns()) < 0) return false;
        P.copy.clear();
        landed = landed || good;
    }
    return landed;
}

/* ============================================================================
 * OMNI-ONLY — DO NOT UPSTREAM
 * Origin: hardened write-on-close persistence inspired by StillDeadcode/radiance#797
 *         (Tangenius), plus radiance-omni hot-expert VRAM residency persistence.
 * ============================================================================ */
/* ------------------------------------------------------------------ write-on-close persistence */
/* Hardened --prefix-cache-save (inspired by StillDeadcode/radiance PR #797 by Tangenius) and
 * --expert-residency-save: zero serving-time disk writes (except explicit operator-locked
 * POST /admin/prefix-cache/save), complete identity fingerprinting, atomic tmp + fsync + rename +
 * parent-dir fsync (never fsyncing under sched_.hold()). */

static std::string build_and_plugins_fingerprint(const LoadedPlugins& plugins) {
    std::string id = fmt("radiance %s; machine %s; host %d", RAD_VERSION,
                         rad_machine_key().c_str(), (int)device_is_host());
    const std::string exe_fp = persist::proc_self_exe_fingerprint();
    if (!exe_fp.empty()) id += "; exe " + exe_fp;
    id += fmt("; arch_plugin %s@%s id %s quant %s; libs %s",
              plugins.arch_plugin.c_str(), plugins.arch_version.c_str(),
              plugins.arch_id.c_str(), plugins.arch_quant.c_str(),
              plugins.libraries().c_str());
    if (plugins.registry) {
        std::vector<std::string> pfps;
        pfps.reserve(plugins.registry->plugins().size());
        for (const Plugin& p : plugins.registry->plugins()) {
            const std::string fp = persist::file_stat_fingerprint(p.path.c_str());
            pfps.push_back(p.name + "@" + p.version + "=" + (fp.empty() ? p.path : fp));
        }
        std::sort(pfps.begin(), pfps.end());
        for (const std::string& s : pfps) id += "; so " + s;
    }
    return id;
}

std::string Engine::prefix_file_identity() const {
    if (!file_ || ranks_.empty()) return std::string();
    const std::string model_fp = persist::file_stat_fingerprint(file_->path());
    if (model_fp.empty()) return std::string();

    std::string id = build_and_plugins_fingerprint(plugins_);
    id += "; model " + model_fp;
    if (omni_) id += "; omni " + omni_->directory_sha256_hex();

    if (side_) {
        const std::string side_fp = persist::file_stat_fingerprint(side_->path());
        id += "; sidecar " + (side_fp.empty() ? std::string(side_->path()) : side_fp);
    } else {
        id += "; sidecar none";
    }

    const char* gdn_anchor = std::getenv("RADIANCE_GDN_ANCHOR");
    const char* gdn_sr     = std::getenv("RADIANCE_GDN_SR");
    id += fmt("; meta %s %s; det %d max_ctx %lld; tp %d wire %d min_kb %lld; kv %s state %s "
              "ckpt %s gdn_anchor %s gdn_sr %s; interval %lld; resume %s grid %lld; ck_disk %d",
              meta_.name ? meta_.name : "", meta_.quant ? meta_.quant : "",
              (int)cfg_.deterministic, (long long)cfg_.max_ctx,
              cfg_.tp, cfg_.tp_wire_exact, (long long)cfg_.tp_wire_min_kb,
              cfg_.kv_cache_dtype.c_str(), cfg_.state_cache_dtype.c_str(),
              cfg_.checkpoint_dtype.c_str(),
              (gdn_anchor && gdn_anchor[0]) ? gdn_anchor : "off",
              (gdn_sr && gdn_sr[0]) ? gdn_sr : "default",
              (long long)geo_.checkpoint_interval,
              cfg_.prefix_exact ? "exact" : "nearest",
              (long long)geo_.grid, ck_store_.disk_mode() ? 1 : 0);
#ifdef RAD_OMNI_ONLY
    if (cfg_.kv_sliding_bf16 || cfg_.kv_sink_tokens > 0 || cfg_.kv_prokv) {
        id += fmt("; kv_swa_bf16 %d kv_sink %d kv_prokv %d",
                  (int)cfg_.kv_sliding_bf16, cfg_.kv_sink_tokens, (int)cfg_.kv_prokv);
    }
#endif

    /* Rotary / YaRN identity: both CLI override string and effective post-override KV keys. */
    id += "; rope_cli " + (cfg_.rope_scaling.empty() ? std::string("container") : cfg_.rope_scaling);
    id += "; rope_eff " + rope_identity(meta_kv_k_, meta_kv_v_);

    /* Control vector / HATS / CAST identity:
     *   - Single-vector salt (`cvec_salt_`) hashes all weights, scales, router, gates, and auto-refusal.
     *   - Under `cvec_slots_`, each request carries its own content-derived `req.cvec_salt` hashed into
     *     every BlockHash. `cvec_default_` is runtime-mutable and already partitioned by BlockHash salt,
     *     so it is intentionally excluded. Float CAST parameters use exact IEEE-754 hex bits. */
    id += fmt("; cvec loaded=%d slotted=%d cast=%d salt=%016llx",
              (int)cvec_.loaded(), (int)(cvec_slots_ != nullptr), (int)cvec_.has_cast(),
              (unsigned long long)cvec_salt_);
    if (cvec_.has_cast()) {
        uint32_t boost_bits = 0;
        std::memcpy(&boost_bits, &cast_cfg_.prefill_out_boost, sizeof boost_bits);
        id += fmt("; cast ta=%lld rs=%lld re=%lld boost=%08x sk=%d rr=%d ptr=%d ptt=%d st=%d cf=%d",
                  (long long)cast_cfg_.think_after, (long long)cast_cfg_.think_ramp_start,
                  (long long)cast_cfg_.think_ramp_end, (unsigned)boost_bits,
                  (int)cast_cfg_.prefill_suffix_k, (int)cast_cfg_.reroute_on_think_close,
                  (int)cast_cfg_.per_token_route, (int)cast_cfg_.post_tool_token,
                  (int)cast_cfg_.suppress_steer_on_tools, (int)cast_cfg_.suspend_in_code_fences);
    }

    /* Per-rank resolved KV group declarations (exact resolved dtype, geometry, SR bits) AND
     * KVGroupPlan layouts for EVERY rank (handles uneven TP head splits, auto dtypes, and
     * checkpoint dtypes cleanly). */
    const HostArena* ck_arena = ck_store_.mem_arena();
    id += fmt("; ranks %zu entry_bytes %lld ck_bytes %lld",
              ranks_.size(), (long long)ranks_[0]->tiers.entry_bytes(),
              (long long)(ck_arena && ck_arena->enabled() ? ck_arena->slot_bytes() : 0));
    for (size_t ri = 0; ri < ranks_.size(); ++ri) {
        if (!ranks_[ri]) continue;
        id += fmt("; r%d", ranks_[ri]->index);
        for (const KVGroupInfo& g : ranks_[ri]->program.kv_groups) {
            id += fmt("|g:%s:%d:%u:%lld:%lld:%lld:%lld:%lld:%lld:%lld:%lld:%zu:%d:%d:%d:%d",
                      g.name.c_str(), g.decl.kind, (unsigned)g.decl.dtype,
                      (long long)g.decl.window, (long long)g.decl.n_head_kv,
                      (long long)g.decl.head_dim, (long long)g.decl.state_dim[0],
                      (long long)g.decl.state_dim[1], (long long)g.decl.conv_width,
                      (long long)g.block_size, (long long)g.bytes_per_block, g.layers.size(),
                      (int)g.zero, (int)g.dense_read, (int)g.replicated, (int)g.drafter);
        }
        for (const KVGroupPlan& p : ranks_[ri]->kv.plans()) {
            id += fmt("|p:%s:%d:%u:%u:%lld:%lld:%lld:%lld:%lld:%lld:%d:%lld:%d:%d:%d",
                      p.name.c_str(), p.kind, (unsigned)p.dtype, (unsigned)p.ck_dtype,
                      (long long)p.n_layers, (long long)p.block_size,
                      (long long)p.bytes_per_block, (long long)p.bytes_per_state,
                      (long long)p.conv_slots, (long long)p.window_blocks,
                      (int)p.runtime_win, (long long)p.runtime_tokens,
                      (int)p.win_snap, (int)p.replicated, (int)p.drafter);
        }
    }
    return id;
}

static void note_prefix_file(const char* did, const std::string& path,
                             const PrefixCache::FileStats& st, int64_t block, uint64_t t0) {
    RAD_INFO("prefix cache: %s %lld entries (%lld tokens), %lld snapshot(s) and %lld session(s), "
             "%s in %.2f s (%s)", did, (long long)st.entries, (long long)(st.entries * block),
             (long long)st.snapshots, (long long)st.sessions, humanb(st.bytes).c_str(),
             (double)(rad_mono_ns() - t0) * 1e-9, path.c_str());
}

void Engine::prefix_file_load() {
    cached_prefix_identity_.clear();
    cached_prefix_ck_bytes_ = 0;
    prefix_file_loaded_     = false;
    prefix_target_unsafe_   = false;
    if (cfg_.prefix_cache_save.empty() || ranks_.empty()) return;
    if (cfg_.deterministic) {
        RAD_INFO("prefix cache: --prefix-cache-save skipped under --deterministic");
        return;
    }
    if (!ranks_[0]->tiers.host_on()) {
        RAD_WARN("prefix cache: --prefix-cache-save needs a host tier (--prefix-cache-mib); "
                 "nothing will be loaded or saved");
        return;
    }
    /* Capture immutable startup identity and checkpoint slot size once (prevents rolling-update
     * TOCTOU and Fleet release_host_spare() ck_store_.close() identity drift at shutdown). */
    cached_prefix_identity_ = prefix_file_identity();
    if (cached_prefix_identity_.empty()) {
        RAD_WARN("prefix cache: --prefix-cache-save needs a .rad/.omni container to fingerprint "
                 "the model; it is off for %s", cfg_.model.c_str());
        return;
    }
    const HostArena* ck_arena = ck_store_.mem_arena();
    cached_prefix_ck_bytes_ = (ck_arena && ck_arena->enabled()) ? ck_arena->slot_bytes() : 0;
    const uint64_t t0 = rad_mono_ns();
    PrefixCache::FileStats st;
    const auto lk = sched_.hold();   /* a session release from an HTTP thread waits */
    const int rc = ranks_[0]->prefix.load(cfg_.prefix_cache_save, cached_prefix_identity_,
                                          ck_store_.mem_arena(), &st, cfg_.prefix_cache_save_keep);
    if (rc == RAD_E_NOTFOUND) {
        RAD_INFO("prefix cache: no %s to load, starting cold", cfg_.prefix_cache_save.c_str());
    } else if (rc == RAD_OK) {
        prefix_file_loaded_ = true;
        note_prefix_file(cfg_.prefix_cache_save_keep ? "loaded (kept)" : "loaded",
                         cfg_.prefix_cache_save, st, ranks_[0]->prefix.block_size(), t0);
    } else if (rc == RAD_E_FORMAT) {
        /* If the target is a symlink, foreign-owned, or non-RADPCS02 user file, disable shutdown
         * save immediately so hitting Ctrl-C never clobbers an unrelated file. */
        if (!persist::verify_overwrite_safe(cfg_.prefix_cache_save, "RADPCS02", 8)) {
            RAD_WARN("prefix cache: %s is not a valid owned RADPCS02 file; disabling save on "
                     "shutdown for this path", cfg_.prefix_cache_save.c_str());
            cached_prefix_identity_.clear();
            prefix_target_unsafe_ = true;
        }
    } else {
        RAD_WARN("prefix cache: reading %s failed (%s), starting cold",
                 cfg_.prefix_cache_save.c_str(), rad_strerror(rc));
        if (!persist::verify_overwrite_safe(cfg_.prefix_cache_save, "RADPCS02", 8)) {
            cached_prefix_identity_.clear();
            prefix_target_unsafe_ = true;
        }
    }
}

/* After the step loop and every rank thread have stopped and drain_streams() has synced every
 * rank's compute/checkpoint stream: drain any in-flight P1.1 async restore first (binding each
 * rank's device explicitly), then land both already-in-flight and queued host writebacks so the
 * last served turns are included in the write-on-close snapshot. */
void Engine::prefix_file_save() {
    if (cfg_.prefix_cache_save.empty() || ranks_.empty() || cfg_.deterministic) return;
    const std::string& id = cached_prefix_identity_;
    if (id.empty()) return;
    std::lock_guard<std::mutex> save_lk(prefix_save_mu_);
    const uint64_t t0 = rad_mono_ns();
    if (rad_dev_set(ranks_[0]->device) < 0) {
        RAD_WARN("prefix cache: cannot bind rank 0 device at shutdown; skipping save");
        return;
    }

    PrefixCache::StagedSave staged;
    int rc = RAD_OK;
    int64_t block = 0;
    {
        const auto lk = sched_.hold();

        /* Drain any in-flight P1.1 async host->VRAM restore before touching transfer streams or
         * reading host arena slots. */
        if (pump_ && pump_->restore_active.load(std::memory_order_acquire)) {
            TierPump& P = *pump_;
            for (size_t i = 0; i < ranks_.size(); ++i) {
                if (i < P.restore.rank_st.size() && P.restore.rank_st[i] == 0 &&
                    ranks_[i]->tierx.enabled()) {
                    if (rad_dev_set(ranks_[i]->device) < 0)
                        P.restore.rank_st[i] = RAD_E_DEVICE;
                    else
                        P.restore.rank_st[i] = ranks_[i]->tierx.wait_restore();
                }
            }
            if (ranks_.size() > 1 && rad_dev_set(ranks_[0]->device) < 0) return;
            (void)poll_restore_locked();
        }

        /* Land both any already-in-flight P.copy batch and every queued writeback (up to 64 batches
         * per flush_copies() call) and fence any pending P2P snapshots. */
        while ((pump_ && !pump_->copy.empty()) || ranks_[0]->tiers.writeback_waiting()) {
            if (!flush_copies()) break;
        }
        while (!p2p_snap_pending_.empty())
            fence_p2p_snap_locked(p2p_snap_pending_.begin()->first);

        block = ranks_[0]->prefix.block_size();
        /* When startup did not load a matching file (cold start or cross-model mismatch) and nothing
         * was cached during this run, skip writing a 0-entry file so an existing snapshot belonging
         * to another model is never clobbered on a quick Ctrl-C. Pass cached_prefix_ck_bytes_ so
         * a parked model whose empty ck_store_ was released by Fleet::release_spares() still
         * writes an identity matching the next startup. */
        rc = ranks_[0]->prefix.save_stage(cfg_.prefix_cache_save, id, ck_store_.mem_arena(),
                                          &staged, /*skip_if_empty=*/!prefix_file_loaded_,
                                          cached_prefix_ck_bytes_);
    }

    PrefixCache::FileStats st;
    if (rc == RAD_OK) rc = PrefixCache::commit_staged(&staged, &st);
    if (rc == RAD_OK && st.skipped_empty)
        RAD_INFO("prefix cache: host tier is empty after cold start; skipping save (%s)",
                 cfg_.prefix_cache_save.c_str());
    else if (rc == RAD_OK)
        note_prefix_file("saved", cfg_.prefix_cache_save, st, block, t0);
    else if (rc == RAD_E_UNSUPPORTED)
        RAD_WARN("prefix cache: --prefix-cache-save without a host tier (--prefix-cache-mib) "
                 "saves nothing");
}

/* On-demand save from an HTTP thread (POST /admin/prefix-cache/save).
 * Security (P0): clients may NOT choose an arbitrary filesystem path; always writes strictly to
 * the operator-configured --prefix-cache-save target, fences async P2P snapshots and per-rank
 * compute streams (checkpoint D2H copies) under sched_.hold(), then snapshots the metadata and
 * PINS every host-tier and checkpoint slot it will write (prepare_save, idea from upstream #876).
 * The whole multi-GB payload write, fflush/fsync/rename and dir fsync then run with neither
 * sched_.hold() nor T.mu_ held, so a live save no longer stalls decoding; pinned slots are never
 * recycled, rewritten in place or evicted until finish_save() unpins them under the lock. */
int Engine::save_prefix_cache(const std::string& path, PrefixSaveStats* out, std::string* why) {
    if (!path.empty()) {
        if (why) *why = "client-supplied path is not permitted; configure --prefix-cache-save at startup";
        return RAD_E_INVAL;
    }
    const std::string& target = cfg_.prefix_cache_save;
    if (target.empty()) {
        if (why) *why = "--prefix-cache-save is not configured";
        return RAD_E_INVAL;
    }
    if (cfg_.deterministic) {
        if (why) *why = "prefix cache save is disabled under --deterministic";
        return RAD_E_UNSUPPORTED;
    }
    if (ranks_.empty()) {
        if (why) *why = "engine has no active ranks";
        return RAD_E_UNSUPPORTED;
    }
    if (!ranks_[0]->tiers.host_on()) {
        if (why) *why = "prefix cache save requires a host tier (--prefix-cache-mib)";
        return RAD_E_UNSUPPORTED;
    }
    const std::string& id = cached_prefix_identity_;
    if (id.empty()) {
        if (prefix_target_unsafe_) {
            if (why) *why = "prefix cache save disabled: target is not a valid owned RADPCS02 file";
            return RAD_E_FORMAT;
        }
        if (why) *why = "prefix cache save requires a stat-able .rad/.omni container to fingerprint the model";
        return RAD_E_UNSUPPORTED;
    }

    std::lock_guard<std::mutex> save_lk(prefix_save_mu_);
    const uint64_t t0 = rad_mono_ns();
    PrefixCache::StagedSave staged;
    PrefixCache::SaveSnapshot snap;
    HostArena* ck_arena = ck_store_.mem_arena();
    int rc = RAD_OK;
    int64_t block = 0;
    auto prepare = [&]() -> int {
        const auto lk = sched_.hold();
        /* Fence every pending P2P snapshot inside the same scheduler lock that stages the cache,
         * never erasing a slot before its D2H event lands so the step thread cannot restore an
         * unfenced snapshot mid-flight. */
        while (!p2p_snap_pending_.empty()) {
            const int fs = fence_p2p_snap_locked(p2p_snap_pending_.begin()->first);
            if (fs < 0) return fs;
        }
        block = ranks_[0]->prefix.block_size();
        return ranks_[0]->prefix.prepare_save(id, ck_arena, &snap, /*skip_if_empty=*/false,
                                              cached_prefix_ck_bytes_);
    };
    /* When memory-mode checkpoints are active on a serving engine, prepare inside run_quiet() so
     * every rank's asynchronous D2H checkpoint copy into ck_store_ has completed on the step-loop
     * thread before pinning and reading the host slots off-lock. */
    if (ck_arena && ck_arena->enabled() && serving_.load(std::memory_order_acquire) &&
        !parked_.load(std::memory_order_acquire)) {
        rc = run_quiet(prepare);
        if (rc == RAD_E_STATE) {
            if (why) *why = "engine is stopping or parking";
            return rc;
        }
    } else {
        rc = prepare();
    }
    /* sched_.hold() and T.mu_ are now released: the payload write, fflush + fsync + rename +
     * fclose + dir fsync execute completely outside the scheduler lock. */
    PrefixCache::FileStats st;
    auto unpin_now = [&]() {
        if (snap.host_pinned || snap.ck_pinned) {
            const auto lk = sched_.hold();
            ranks_[0]->prefix.finish_save(&snap, ck_arena);
        }
    };
    struct UnpinGuard {
        decltype(unpin_now)& fn;
        ~UnpinGuard() { fn(); }
    } unpin_guard{ unpin_now };
    if (rc == RAD_OK) rc = PrefixCache::write_staged(target, snap, &staged);
    /* Every host/checkpoint slot has been read into the temp file: release pins BEFORE fflush/fsync/
     * rename so deferred frees and eviction resume immediately without waiting on disk barriers. */
    unpin_now();
    if (rc == RAD_OK) rc = PrefixCache::commit_staged(&staged, &st);
    if (rc == RAD_E_UNSUPPORTED) {
        if (why) *why = "prefix cache save requires a host tier (--prefix-cache-mib)";
        return rc;
    }
    if (rc < 0) {
        if (why) *why = fmt("writing %s failed (%s)", target.c_str(), rad_strerror(rc));
        return rc;
    }
    /* Now that this process owns a RADPCS02 snapshot on disk, a subsequent /reset_prefix_cache
     * or TTL expiry followed by clean shutdown must overwrite it rather than skipping on empty. */
    prefix_file_loaded_ = true;
    note_prefix_file("saved", target, st, block, t0);
    if (out) {
        out->path      = target;
        out->entries   = st.entries;
        out->tokens    = st.entries * block;
        out->snapshots = st.snapshots;
        out->sessions  = st.sessions;
        out->bytes     = st.bytes;
    }
    return RAD_OK;
}

/* ---- --expert-residency-save (write-on-close hot-expert VRAM residency) ---- */
std::string Engine::expert_residency_identity() const {
    if (ranks_.empty()) return std::string();
    std::string id = "expert_residency";
    if (file_) {
        const std::string mfp = persist::file_stat_fingerprint(file_->path());
        id += "; model " + (mfp.empty() ? std::string(file_->path()) : mfp);
        if (omni_) id += "; omni " + omni_->directory_sha256_hex();
    } else {
        id += "; ckpt " + persist::path_or_canonical(cfg_.model.c_str());
    }
    if (side_) {
        const std::string sfp = persist::file_stat_fingerprint(side_->path());
        id += "; sidecar " + (sfp.empty() ? std::string(side_->path()) : sfp);
    } else {
        id += "; sidecar none";
    }
    id += fmt("; meta %s %s L=%d E=%d arch=%s/%s; tp=%d split=%s draft_exp=%s ranks=%zu",
              meta_.name ? meta_.name : "", meta_.quant ? meta_.quant : "",
              (int)meta_.n_layers, (int)meta_.n_expert,
              plugins_.arch_id.c_str(), plugins_.arch_quant.c_str(),
              cfg_.tp, cfg_.expert_split.empty() ? "even" : cfg_.expert_split.c_str(),
              cfg_.draft_expert_placement.c_str(), ranks_.size());

    /* Per-rank declared routed TRUNK expert topology (excluding mtp.* draft-head experts,
     * matching collect_expert_residency() and Planner::build_units()): computed strictly from
     * r->program so it is identical at Engine::plan() (load) and at Engine::serve() shutdown. */
    for (size_t ri = 0; ri < ranks_.size(); ++ri) {
        const Program& prog = ranks_[ri]->program;
        std::vector<std::pair<int32_t, int32_t>> routed;
        for (size_t w = 1; w < prog.weights.size(); ++w) {
            const WeightInfo& wi = prog.weights[w];
            if (wi.decl.access == RAD_ACCESS_CONDITIONAL &&
                wi.decl.group.layer >= 0 && wi.decl.group.expert >= 0 &&
                wi.name.rfind("mtp.", 0) != 0) {
                routed.emplace_back(wi.decl.group.layer, wi.decl.group.expert);
            }
        }
        std::sort(routed.begin(), routed.end());
        routed.erase(std::unique(routed.begin(), routed.end()), routed.end());
        uint32_t topo_crc = 0u;
        if (!routed.empty()) {
            std::vector<int32_t> flat;
            flat.reserve(routed.size() * 2);
            for (const auto& le : routed) {
                flat.push_back(le.first);
                flat.push_back(le.second);
            }
            topo_crc = simd::crc32c(0u, flat.data(), flat.size() * sizeof(int32_t));
        }
        id += fmt("; r%d=%zu:%08x", ranks_[ri]->index, routed.size(), (unsigned)topo_crc);
    }
    return id;
}

void Engine::expert_residency_load() {
    warm_residency_.clear();
    cached_expert_identity_.clear();
    if (cfg_.expert_residency_save.empty() || ranks_.empty()) return;
    if (cfg_.deterministic) {
        RAD_INFO("expert residency: --expert-residency-save skipped under --deterministic");
        return;
    }
    if (cfg_.kld() || cfg_.calib() || cfg_.diagnose_mode() || cfg_.autodiagnose_mode()) return;

    /* Capture immutable startup identity once (prevents rolling-update TOCTOU at shutdown). */
    cached_expert_identity_ = expert_residency_identity();
    if (cached_expert_identity_.empty()) return;

    const uint64_t t0 = rad_mono_ns();
    ExpertResidencySnapshot snap;
    ExpertResidencyStats st;
    const int rc = expert_residency_load_file(cfg_.expert_residency_save, cached_expert_identity_,
                                              &snap, &st);
    if (rc == RAD_E_NOTFOUND) {
        RAD_INFO("expert residency: no %s to load, starting cold",
                 cfg_.expert_residency_save.c_str());
        return;
    }
    if (rc != RAD_OK) {
        if (rc == RAD_E_FORMAT) {
            if (!persist::verify_overwrite_safe(cfg_.expert_residency_save, "RADEXR01", 8)) {
                RAD_WARN("expert residency: %s is not a valid owned RADEXR01 file; disabling "
                         "save on shutdown for this path", cfg_.expert_residency_save.c_str());
                cached_expert_identity_.clear();
            }
        } else {
            RAD_WARN("expert residency: reading %s failed (%s), starting cold",
                     cfg_.expert_residency_save.c_str(), rad_strerror(rc));
            if (!persist::verify_overwrite_safe(cfg_.expert_residency_save, "RADEXR01", 8))
                cached_expert_identity_.clear();
        }
        return;
    }

    warm_residency_.resize(ranks_.size());
    int64_t applied_ranks = 0, applied_entries = 0;
    for (RankResidencyTable& rt : snap.ranks) {
        for (size_t ri = 0; ri < ranks_.size(); ++ri) {
            if (ranks_[ri]->index == rt.rank) {
                applied_entries += (int64_t)rt.entries.size();
                warm_residency_[ri] = std::move(rt.entries);
                ++applied_ranks;
                break;
            }
        }
    }
    if (applied_entries > 0) {
        RAD_INFO("expert residency: loaded %lld hot expert rank(s) (%lld/%lld previously resident) "
                 "across %lld rank(s), %s in %.2f ms (%s)",
                 (long long)applied_entries, (long long)st.resident_routed,
                 (long long)st.total_routed, (long long)applied_ranks,
                 humanb(st.bytes).c_str(), (double)(rad_mono_ns() - t0) * 1e-6,
                 cfg_.expert_residency_save.c_str());
    }
}

void Engine::expert_residency_save() {
    if (cfg_.expert_residency_save.empty() || ranks_.empty()) return;
    if (cfg_.deterministic) {
        RAD_INFO("expert residency: skipped save under --deterministic");
        return;
    }

    bool any_expert_tiered = false;
    uint64_t total_dispatches = 0;
    std::vector<const Plan*> plans;
    std::vector<const HeatEngine*> heats;
    plans.reserve(ranks_.size());
    heats.reserve(ranks_.size());
    for (const auto& r : ranks_) {
        if (r->plan.strategy == Strategy::ExpertTiered) any_expert_tiered = true;
        if (r->heat.enabled()) total_dispatches += r->heat.stats().dispatches;
        plans.push_back(&r->plan);
        heats.push_back(&r->heat);
    }

    if (!any_expert_tiered) {
        RAD_INFO("expert residency: placement is not expert_tiered; skipping save (%s)",
                 cfg_.expert_residency_save.c_str());
        return;
    }

    bool all_resident = false;
    const ExpertResidencySnapshot snap = collect_expert_residency(plans, heats, cfg_.tp,
                                                                  &all_resident);
    int64_t total_routed = 0;
    for (const RankResidencyTable& rt : snap.ranks) total_routed += rt.total_routed;
    if (all_resident) {
        if (total_routed == 0)
            RAD_INFO("expert residency: model has no routed trunk experts; skipping save (%s)",
                     cfg_.expert_residency_save.c_str());
        else
            RAD_INFO("expert residency: all %lld routed experts already fit in VRAM (100%% "
                     "resident); skipping save (%s)", (long long)total_routed,
                     cfg_.expert_residency_save.c_str());
        return;
    }
    /* Always skip saving when 0 routing dispatches occurred so a zero-request restart never
     * overwrites or degrades an intact warm snapshot already on disk. */
    if (total_dispatches == 0) {
        RAD_INFO("expert residency: no routing dispatches observed; skipping save (%s)",
                 cfg_.expert_residency_save.c_str());
        return;
    }

    const std::string& id = cached_expert_identity_;
    if (id.empty()) return;
    const uint64_t t0 = rad_mono_ns();
    ExpertResidencyStats st;
    const int rc = expert_residency_save_file(cfg_.expert_residency_save, id, snap, &st);
    if (rc == RAD_OK && !st.skipped_all_resident) {
        RAD_INFO("expert residency: saved %lld/%lld resident experts (%lld ranked entries) across "
                 "%lld rank(s), %s in %.2f ms (%s)",
                 (long long)st.resident_routed, (long long)st.total_routed,
                 (long long)st.entries, (long long)st.ranks, humanb(st.bytes).c_str(),
                 (double)(rad_mono_ns() - t0) * 1e-6, cfg_.expert_residency_save.c_str());
    } else if (rc < 0 && rc != RAD_E_FORMAT) {
        RAD_WARN("expert residency: saving %s failed (%s)",
                 cfg_.expert_residency_save.c_str(), rad_strerror(rc));
    }
}

/* Drop the sampler's per-request state for requests that reached a terminal state. The server
 * drains their text through the sink and calls reap(), which releases the Request; only the HTTP
 * thread knows when it has stopped writing. */
void Engine::drain_completed() {
    /* Taken, not read: HTTP cancels append to the list, and nothing else consumes it, so each id
     * is seen exactly once. */
    sched_.take_completed(&done_);
    for (uint64_t id : done_) {
        think_exit_force_pos_.erase(id);
        if (!think_loop_states_.empty()) think_loop_states_.erase(id);
        if (!think_loop_route_writes_.empty()) {
            think_loop_route_writes_.erase(
                std::remove_if(think_loop_route_writes_.begin(), think_loop_route_writes_.end(),
                               [id](const ThinkLoopRouteWrite& w) { return w.seq == id; }),
                think_loop_route_writes_.end());
        }
        for (size_t c = 0; c < (size_t)kCastMaxSeqSlots; ++c) {
            if (think_loop_steer_seq_[c] == id) {
                think_loop_steer_seq_[c]   = 0;
                think_loop_steer_phase_[c] = 0;
            }
            if (think_loop_base_route_seq_[c] == id) {
                think_loop_base_route_seq_[c] = 0;
                think_loop_base_route_[c]     = -1;
            }
        }
        if (cvec_.cast_factorized_output_route) {
            for (uint64_t& sid : cast_out_valid_seq_)
                if (sid == id) sid = 0;
        }
        if (!mguard_states_.empty()) {
            auto mit = mguard_states_.find(id);
            if (mit != mguard_states_.end()) {
                if (mit->second.gpu_slot >= 0) {
                    const int32_t freed = mit->second.gpu_slot;
                    mguard_pending_commits_.erase(
                        std::remove_if(mguard_pending_commits_.begin(),
                                       mguard_pending_commits_.end(),
                                       [freed](const std::pair<int32_t, int32_t>& kv) {
                                           return kv.first == freed;
                                       }),
                        mguard_pending_commits_.end());
                    mguard_free_slots_.push_back(freed);
                }
                mguard_states_.erase(mit);
            }
        }
        if (!loop_breaker_states_.empty()) loop_breaker_states_.erase(id);
#ifdef RAD_OMNI_ONLY
        if (!think_loop_guard_states_.empty()) think_loop_guard_states_.erase(id);
        if (state_edit_active_) state_edit_tracker_.on_finish(id);
#endif
        for (auto& rk : ranks_) rk->sampler.end_request(id);
    }
    if (!done_.empty()) {
        bool any_loop_armed = false;
        for (const auto& kv : think_loop_states_) {
            if (kv.second.is_armed()) { any_loop_armed = true; break; }
        }
        think_loop_any_active_ = any_loop_armed || !think_loop_route_writes_.empty();
#ifdef RAD_OMNI_ONLY
        bool any_guard_sync = false;
        for (const auto& kv : think_loop_guard_states_) {
            if (kv.second.needs_sync_step()) { any_guard_sync = true; break; }
        }
        think_loop_guard_any_active_ = any_guard_sync;
#endif
    }
}

/* Zero freshly assigned recurrent slots before the step that reads them. The manager records the
 * grab but cannot write (StateClear in core/mem/kv.h); the list is empty except on a sequence's
 * first step. Each rank clears by its own plan: the slot number is the scheduler's, but the state
 * size depends on the heads this rank holds, which can differ per rank (rad_arch.h
 * remainder_place). */
void Engine::clear_fresh_states() {
    for (const StateClear& c : ranks_[0]->kv.state_clears()) {
        for (auto& rk : ranks_) {
            const KVGroupPlan* gp = rk->kv.plan(c.group);
            if (!gp || !gp->stateful()) continue;
            const int64_t bytes = gp->layer_bytes_per_state();
            for (int64_t l = 0; l < gp->n_layers; ++l)
                if (void* p = rk->kv.state_ptr(c.group, (int32_t)l, c.slot))
                    rad_memset_async(p, 0, bytes, rk->ctx.stream());
        }
    }
    ranks_[0]->kv.clear_state_clears();
}

int Engine::serve(std::unique_ptr<StallWatch> watch) {
    EngineScope es(owner_, cfg_.served_model_name.c_str());
    startup_watch_ = std::move(watch);
    if (ranks_.empty() || !ranks_[0]->ctx.program()) {
        RAD_ERR("serve: start() has not run, or stopped at --debug-graph");
        return RAD_E_STATE;
    }
    /* Offline residual capture uses process-wide env vars and a single output/span file: enforce
     * at most one capture engine lifetime per process (neither concurrent nor sequential reuse). */
    if (const char* cap_env = std::getenv("RADIANCE_CVEC_CAPTURE_FILE"); cap_env && *cap_env) {
        if (cfg_.kld()) {
            RAD_ERR("RADIANCE_CVEC_CAPTURE_FILE is incompatible with --kld / scoring mode");
            return RAD_E_UNSUPPORTED;
        }
        if (cfg_.max_seqs != 1 || cfg_.effective_slot_seqs() != 1) {
            RAD_ERR("RADIANCE_CVEC_CAPTURE_FILE requires max-num-seqs: 1 (got max_seqs=%lld, effective_slot_seqs=%lld)",
                    (long long)cfg_.max_seqs, (long long)cfg_.effective_slot_seqs());
            return RAD_E_INVAL;
        }
        static std::atomic<bool> g_capture_engine_used{false};
        if (g_capture_engine_used.exchange(true, std::memory_order_acq_rel)) {
            RAD_ERR("RADIANCE_CVEC_CAPTURE_FILE supports at most one capture engine lifetime per process");
            return RAD_E_UNSUPPORTED;
        }
    }
    embedding_ = ranks_[0]->program.pooled_buf != RAD_NULL_HANDLE;
    const bool audio_gen = ranks_[0]->program.is_audio_generator();
    const bool video_gen = ranks_[0]->program.is_video_generator();
    const bool shape_gen = ranks_[0]->program.is_shape_generator();
    const bool filter = ranks_[0]->program.is_image_filter();
    const bool restoration = ranks_[0]->program.is_restoration();
    if (restoration && ranks_.size() != 1) {
        RAD_ERR("the restoration engine requires tensor parallelism of one");
        return RAD_E_UNSUPPORTED;
    }
    const bool generator = ranks_[0]->program.is_pass_driven();
    if (ranks_[0]->program.logits_buf == RAD_NULL_HANDLE && !embedding_ && !generator) {
        RAD_ERR("the '%s' plugin declared no logits buffer (rad_declare_logits), no pooled output "
                "(rad_declare_pooled) and no generator (rad_declare_generator, "
                "rad_declare_audio_generator, rad_declare_video_generator, "
                "rad_declare_shape_generator, rad_declare_image_filter), so a step produces "
                "nothing anyone can read. An encoder-only plugin cannot serve.",
                plugins_.arch_plugin.c_str());
        return RAD_E_UNSUPPORTED;
    }
    if (generator) {
        const char* const what = audio_gen ? "audio" : video_gen ? "video"
                               : shape_gen ? "shapes" : filter ? "larger pictures"
                               : restoration ? "restorations" : "images";
        if (cfg_.kld() || cfg_.n_spec > 0) {
            RAD_ERR("the '%s' plugin makes %s: --kld and speculative decoding have no tokens to "
                    "work on", plugins_.arch_plugin.c_str(), what);
            return RAD_E_UNSUPPORTED;
        }
        for (size_t i = 1; i < ranks_.size(); ++i)
            if (ranks_[i]->program.is_audio_generator() != audio_gen ||
                ranks_[i]->program.is_video_generator() != video_gen ||
                ranks_[i]->program.is_shape_generator() != shape_gen ||
                ranks_[i]->program.is_image_filter() != filter ||
                ranks_[i]->program.is_restoration() != restoration ||
                !ranks_[i]->program.is_pass_driven()) {
                RAD_ERR("rank %zu declared a different generator from rank 0's", i);
                return RAD_E_STATE;
            }
        cfg_.prefix_cache = false;
        prefix_off_why_ = audio_gen
            ? "an audio generator: a prompt is read by its own request's frames and by nothing "
              "after them"
            : video_gen
            ? "a video generator: a prompt is read by its own request's steps and keeps no KV"
            : restoration
            ? "a restoration model: each image tile comes from the source and keeps no KV"
            : shape_gen
            ? "a shape generator: a picture is read by its own request's steps and keeps no KV"
            : filter
            ? "an image filter: a picture is read by its own request's tiles and keeps no KV"
            : "an image generator: a conditioning is read by its own request's images and by "
              "nothing after them";
        decide("--no-prefix-cache", "prefix caching off", prefix_off_why_);
    }
    if (embedding_) {
        if (cfg_.kld() || cfg_.n_spec > 0) {
            RAD_ERR("the '%s' plugin is an embedding model: it generates nothing, so --kld and "
                    "speculative decoding have nothing to work on", plugins_.arch_plugin.c_str());
            return RAD_E_UNSUPPORTED;
        }
        const Program& p0 = ranks_[0]->program;
        pooled_dim_ = p0.buffers[p0.pooled_buf].decl.shape[1];
        for (size_t i = 1; i < ranks_.size(); ++i) {
            const Program& pi = ranks_[i]->program;
            if (pi.pooled_buf == RAD_NULL_HANDLE ||
                pi.buffers[pi.pooled_buf].decl.shape[1] != pooled_dim_) {
                RAD_ERR("rank %zu declared a different pooled output from rank 0's", i);
                return RAD_E_STATE;
            }
        }
        pooled_host_ = static_cast<float*>(
            rad_dev_alloc(cfg_.max_seqs * pooled_dim_ * (int64_t)sizeof(float),
                          RAD_MEM_HOST_PINNED));
        if (!pooled_host_) {
            RAD_ERR("no pinned host memory for a step's pooled rows (%lld x %lld f32)",
                    (long long)cfg_.max_seqs, (long long)pooled_dim_);
            return RAD_E_NOMEM;
        }
        /* No prefix cache: an encoder keeps no KV, and with bidirectional attention a shared
         * prefix does not compute to the same rows. */
        cfg_.prefix_cache = false;
        prefix_off_why_ = "an embedding model: an encoder keeps no KV to reuse, and attending both "
                          "ways means a shared prefix does not compute to the same rows";
        decide("--no-prefix-cache", "prefix caching off", prefix_off_why_);
        RAD_INFO("embedding model: %lld-wide pooled vectors, one step an input, up to %lld "
                 "tokens an input", (long long)pooled_dim_, (long long)cfg_.max_tok);
    }

    /* The scheduler drives one block manager, rank 0's. Block ids are identical on every rank:
     * all carve the same block count (Engine::configure_kv caps each at the smallest rank's), even
     * where a group's share differs in bytes or is zero (rad_kv_group_zero). Only the pool base
     * differs per rank (KVPoolBinding). Check the counts, since a mismatch would make one block
     * table mean different things on different cards. */
    for (size_t i = 1; i < ranks_.size(); ++i) {
        const auto& a = ranks_[0]->kv.plans();
        const auto& c = ranks_[i]->kv.plans();
        if (a.size() != c.size()) {
            RAD_ERR("rank %zu carved %zu KV groups and rank 0 carved %zu", i, c.size(), a.size());
            return RAD_E_STATE;
        }
        for (size_t g = 0; g < a.size(); ++g) {
            if (a[g].n_blocks == c[g].n_blocks && a[g].n_states == c[g].n_states) continue;
            RAD_ERR("KV group '%s': rank 0 carved %lld blocks / %lld states, rank %zu carved "
                    "%lld / %lld. One block table serves every rank, so they must agree.",
                    a[g].name.c_str(), (long long)a[g].n_blocks, (long long)a[g].n_states,
                    i, (long long)c[g].n_blocks, (long long)c[g].n_states);
            return RAD_E_STATE;
        }
    }

    /* Back to rank 0's device before building the scheduler: the loops above left this thread on
     * the last rank's device, and the scheduler's staging buffers and event must live on rank 0,
     * whose stream it is given (spec §1). */
    RAD_TRY(rad_dev_set(ranks_[0]->device));

    kv_iface_ = std::make_unique<KVBinding<KVManager>>(&ranks_[0]->kv);
    for (auto& r : ranks_) r->ctx.set_kv_iface(kv_iface_.get());
    pc_iface_ = std::make_unique<PCBinding<PrefixCache>>(&ranks_[0]->prefix);
    /* The control vector's identity partitions the block cache (PCBinding::salt_id): a request
     * that runs with the projection on never adopts a block or a linear-state snapshot produced
     * without it, or the other way round. Zero with no vector loaded, and then every chain hashes
     * exactly as it did before the feature existed. */
    auto* pc_bind = static_cast<PCBinding<PrefixCache>*>(pc_iface_.get());
    pc_bind->salt_id = cvec_salt_;
    pc_bind->cast_suppress_steer_on_tools = cast_cfg_.suppress_steer_on_tools;
    /* The restore path, installed only when the tiers are on. The scheduler calls it before the
     * admission lookup without knowing about tiers, so it is a callable rather than an include in
     * core/sched.
     *
     * Every rank restores its own shard. Rank 0's TierExec holds the policy: it allocates the
     * blocks and reports the job, and the others follow into the same block ids. A failure only
     * shortens the prefix, so no error is returned. */
    if (ranks_[0]->tierx.enabled()) {
        auto* b = static_cast<PCBinding<PrefixCache>*>(pc_iface_.get());
        /* Called inside Scheduler::step() under its lock, which makes touching the cache and rank
         * 0's manager safe; nothing here may call back into the scheduler.
         *
         * Host-tier restores run asynchronously on each rank's transfer stream without stalling
         * the compute stream: the requesting sequence parks in Scheduler::admit_one() while
         * already-resident decode requests keep stepping, and is admitted on the first step after
         * every rank's DMA completion event signals. */
        b->restore_fn = [this, b](const Request& req, bool whole_only) -> RestoreResult {
            if (req.parcel_in) handoff_import(req);
            if (!pump_) return RestoreResult::Whole;
            /* Match PCBinding::lookup/insert/probe_hit identically: pass the base salt whenever
             * manual projection or CAST is active so media_keys() applies the exact same
             * kCastSuppressSalt transform for direct Engine::submit() callers with cvec_salt==0. */
            const uint64_t salt = (req.sp.use_control_vector || req.use_cast)
                                      ? (req.cvec_salt ? req.cvec_salt : b->salt_id)
                                      : 0;
            TierPump& P = *pump_;
            auto done_it = P.restore_done.find(req.id);
            if (done_it != P.restore_done.end()) {
                const RestoreResult rr = done_it->second;
                P.restore_done.erase(done_it);
                /* If extreme pressure trimmed part of the chain back off-device before admission
                 * ran, re-enter planning instead of proceeding with a degraded hit. */
                if (!(rr == RestoreResult::Whole && b->has_restorable(req, salt)))
                    return rr;
            }
            if (P.restore_active.load(std::memory_order_relaxed)) {
                if (P.restore.req_id == req.id) return RestoreResult::Pending;
                /* Do not hold up cold or already-resident requests behind another request's
                 * in-flight DMA restore. */
                if (!b->has_restorable(req, salt)) return RestoreResult::Whole;
                auto& w = P.restore.waiters;
                if (std::find(w.begin(), w.end(), req.id) == w.end()) w.push_back(req.id);
                return RestoreResult::Pending;
            }
            const uint64_t t0 = rad_mono_ns();
            /* Room is made before anything is planned (PCBinding::restore_plan): a chain the free
             * list cannot hold would otherwise come back only as far as it reaches. One block
             * table serves every rank, so what rank 0's cache gives up is room on every rank. */
            RestoreResult res = RestoreResult::Whole;
            const std::vector<BlockHash> want = b->restore_plan(req, salt, whole_only, &res);
            if (want.empty()) return res;
            /* The whole chain in one restore. With 4-token blocks a long conversation is tens of
             * thousands of entries; batched, it is one launch per (group, layer) per staging batch
             * and one copy per run of arena slots instead of a round trip per entry. */
            std::vector<TierJob> jobs;
            jobs.reserve(want.size());
            for (const BlockHash& h : want) {
                TierJob j;
                if (!ranks_[0]->tierx.plan_promote(h, &j)) break;
                jobs.push_back(std::move(j));
            }
            /* A record still in flight ends the chain here, as a short reservation does below. */
            if (jobs.size() < want.size()) res = RestoreResult::Cut;
            if (jobs.empty()) return res;
            std::vector<char> ok(jobs.size(), 1);
            {
                std::lock_guard<std::mutex> tlk(tierx_mu_);
                for (auto& r : ranks_) {
                    std::vector<char> mine;
                    (void)r->tierx.issue_restore(jobs, /*compute=*/nullptr, &mine);
                    for (size_t i = 0; i < ok.size(); ++i)
                        ok[i] = ok[i] && i < mine.size() && mine[i];
                }
                /* Back to rank 0's device: the admission continues on rank 0's pool. */
                if (ranks_.size() > 1) (void)rad_dev_set(ranks_[0]->device);
            }
            P.restore = {};
            P.restore.req_id = req.id;
            P.restore.t0_ns = t0;
            P.restore.plan_res = res;
            P.restore.cancelled = false;
            P.restore.jobs = std::move(jobs);
            P.restore.enqueued_ok = std::move(ok);
            P.restore.rank_st.assign(ranks_.size(), 0);
            P.restore_active.store(true, std::memory_order_release);
            /* Poll once immediately: synchronous backends (and m == 0 cuts) finish here
             * without parking the request for an extra step. */
            (void)poll_restore_locked();
            done_it = P.restore_done.find(req.id);
            if (done_it != P.restore_done.end()) {
                const RestoreResult rr = done_it->second;
                P.restore_done.erase(done_it);
                return rr;
            }
            return RestoreResult::Pending;
        };
        b->poll_restores_fn = [this](std::vector<uint64_t>* completed_ids) -> bool {
            const bool landed = poll_restore_locked();
            if (pump_ && !pump_->restore_completed_ids.empty()) {
                if (completed_ids) {
                    completed_ids->insert(completed_ids->end(),
                                          pump_->restore_completed_ids.begin(),
                                          pump_->restore_completed_ids.end());
                }
                pump_->restore_completed_ids.clear();
                return true;
            }
            return landed;
        };
        b->cancel_restore_fn = [this](uint64_t req_id) {
            if (!pump_) return;
            TierPump& P = *pump_;
            if (P.restore_active.load(std::memory_order_relaxed)) {
                if (P.restore.req_id == req_id) P.restore.cancelled = true;
                auto& w = P.restore.waiters;
                w.erase(std::remove(w.begin(), w.end(), req_id), w.end());
            }
            P.restore_done.erase(req_id);
            auto& ids = P.restore_completed_ids;
            ids.erase(std::remove(ids.begin(), ids.end(), req_id), ids.end());
        };
        /* An eviction that would lose an entry waits for its copy instead. Called by the prefix
         * cache binding under the scheduler's lock when dropping already-copied entries did not
         * free enough: all waiting copies are landed now, so those entries can leave VRAM. */
        b->flush_fn = [this]() -> bool { return flush_copies(); };
    }
    /* Per-rank card, stream and program. The batch is built once and shared by pointer on the
     * host (spec §1), but its device side is staged per rank: reading another card's staging is a
     * PCIe read and unordered against the copies that fill it (see Set in batch.h). */
    std::vector<BatchBuilder::RankIO> rio;
    rio.reserve(ranks_.size());
    rank_stream_views_.assign(ranks_.size(), {});
    for (size_t r = 0; r < ranks_.size(); ++r) {
        const size_t ng = ranks_[r]->program.kv_groups.size();
        rank_stream_views_[r].resize(ng, nullptr);
        for (size_t g = 0; g < ng; ++g)
            rank_stream_views_[r][g] = ranks_[r]->kv.stream_view((int32_t)g);
    }
    for (size_t r = 0; r < ranks_.size(); ++r) {
        auto& rk = ranks_[r];
        rio.push_back({ rk->device, rk->ctx.stream(), &rk->program, rk->pools.kv().base(),
                        rank_stream_views_[r].data() });
    }
    if (filter) {
        /* As for the image generator below. */
        std::vector<gen::FilterDriver::RankIO> gio;
        for (auto& rk : ranks_) gio.push_back({ rk->device, rk->ctx.stream() });
        auto d = std::make_unique<gen::FilterDriver>();
        RAD_TRY(d->init(ranks_[0]->program, gio));
        flt_gen_ = d.get();
        gen_ = std::move(d);
        RAD_TRY(rad_dev_set(ranks_[0]->device));
    } else if (restoration) {
        auto d = std::make_unique<gen::RestorationDriver>();
        RAD_TRY(d->init(ranks_[0]->program, ranks_[0]->device, ranks_[0]->ctx.stream(),
                        rad_tools_encode_geom(plugins_)));
        restoration_ = d.get();
        gen_ = std::move(d);
    } else if (shape_gen) {
        /* As for the image generator below. */
        std::vector<gen::ShapeDriver::RankIO> gio;
        for (auto& rk : ranks_) gio.push_back({ rk->device, rk->ctx.stream() });
        auto d = std::make_unique<gen::ShapeDriver>();
        RAD_TRY(d->init(ranks_[0]->program, gio));
        shp_gen_ = d.get();
        gen_ = std::move(d);
        RAD_TRY(rad_dev_set(ranks_[0]->device));
    } else if (video_gen) {
        /* As for the image generator below; the plugin lays out each request's rows. */
        std::vector<gen::VideoDriver::RankIO> gio;
        for (auto& rk : ranks_) gio.push_back({ rk->device, rk->ctx.stream() });
        auto d = std::make_unique<gen::VideoDriver>();
        RAD_TRY(d->init(ranks_[0]->program, rad_tools_video_positions(plugins_), gio,
                        rad_tools_video_pack(plugins_), rad_tools_encode_geom(plugins_)));
        vid_gen_ = d.get();
        gen_ = std::move(d);
        RAD_TRY(rad_dev_set(ranks_[0]->device));
    } else if (audio_gen) {
        /* As for the image generator below. */
        std::vector<gen::AudioDriver::RankIO> gio;
        for (auto& rk : ranks_) gio.push_back({ rk->device, rk->ctx.stream() });
        auto d = std::make_unique<gen::AudioDriver>();
        RAD_TRY(d->init(ranks_[0]->program, kv_iface_.get(), gio));
        aud_gen_ = d.get();
        gen_ = std::move(d);
        RAD_TRY(rad_dev_set(ranks_[0]->device));
    } else if (generator) {
        /* The generator's driver replaces the scheduler, which is never initialised, so its
         * token-step staging is never allocated. */
        std::vector<gen::Driver::RankIO> gio;
        for (auto& rk : ranks_) gio.push_back({ rk->device, rk->ctx.stream() });
        auto d = std::make_unique<gen::Driver>();
        RAD_TRY(d->init(ranks_[0]->program, kv_iface_.get(), gio));
        img_gen_ = d.get();
        gen_ = std::move(d);
        RAD_TRY(rad_dev_set(ranks_[0]->device));
    } else {
        Config sched_cfg = cfg_;
        sched_cfg.max_seqs = cfg_.effective_slot_seqs();
        sched_.set_enc_rank0_only(enc_rank0_only_);
        RAD_TRY(sched_.init(ranks_[0]->program, sched_cfg, kv_iface_.get(), pc_iface_.get(), rio, &geo_));
        const size_t enc_cache_bytes = cfg_.mm_encoder_cache_mib > 0
                                           ? (size_t)cfg_.mm_encoder_cache_mib << 20
                                           : 0;
        enc_cache_.set_max_bytes(enc_cache_bytes);
        sched_.set_encoder_cache(enc_cache_bytes > 0 ? &enc_cache_ : nullptr);
        if (cvec_.has_cast()) sched_.set_cast_config(cast_cfg_);
        if (npack_rt_.socket_loaded()) sched_.set_npack_runtime(&npack_rt_);
#ifdef RAD_OMNI_ONLY
        if (coproc_rt_.enabled() && coproc_tok_) {
            const Tokenizer* ctok = coproc_tok_.get();
            sched_.set_coproc_runtime(
                &coproc_rt_,
                [ctok](int32_t id) -> std::string { return ctok->piece(id, /*render_special=*/true); },
                [ctok](std::string_view text, std::vector<int32_t>& out) -> int {
                    return ctok->encode(text, out, /*add_special=*/false, /*parse_special=*/false);
                });
        }
#endif
        if (cfg_.grammar_jump_forward) {
            sched_.set_grammar_jump_fn([this](const Request& r, int max_steps, int32_t* out_ids) -> int {
                if (ranks_.empty() || !ranks_[0]) return 0;
                return ranks_[0]->sampler.peek_forced_tokens(r, max_steps, out_ids);
            });
        }
    }
    /* The smallest step the prefill stager overlaps. A chunk held back for other work
     * (--busy-prefill-chunk) stays at or above it; below it every routed layer reads its pooled
     * experts synchronously, which costs far more than sharing the step saves. The maximum over
     * ranks, since the step waits for the slowest. */
    {
        int64_t stage_rows = 0;
        for (auto& rk : ranks_)
            if (rk->stager.enabled()) stage_rows = std::max(stage_rows, rk->stager.min_rows());
        sched_.set_stage_rows(stage_rows);
        /* The shortest prompt a span pays for where routed experts are read from host memory: a
         * spanned step runs at the full plan, which lends the expert slab nothing, while every
         * other step runs at the span's shared level and lends it the span's extra rows. On
         * Qwen3.8-Flash-Next at TP2 (two R9700, 12 GiB host pool) the span loses to one-interval
         * steps up to 12K tokens and wins from 18K, hence eight intervals. With every expert on
         * the card there is no such cost and every lone prefill spans. */
        const int64_t span_auto = stage_rows > 0 && arena_span_rows_ > 0
                                      ? 8 * std::max<int64_t>(geo_.checkpoint_interval, 0) : 0;
        /* --prefill-span-min N says it for the deployment: where the routed pass covers the whole
         * spanned step (--prefill-span-pass step) the span pays from the second interval on. */
        sched_.set_span_min(cfg_.prefill_span_min >= 0 ? cfg_.prefill_span_min : span_auto);
    }
    RAD_TRY(ckpt_stage_open());

    for (auto& r : ranks_) r->sampler.attach_vocab(vocab_view_.get());

    if (const int xs = xstats_open(); xs < 0) return xs;

    /* Before the step loop, so no request is admitted against a half-loaded prefix cache. */
    const bool serving = !cfg_.kld() && !cfg_.calib() && !cfg_.diagnose_mode() && !cfg_.autodiagnose_mode();
    if (serving) prefix_file_load();

    barrier_ = std::make_unique<RankBarrier>(cfg_.tp + 1);
    stopping_.store(false, std::memory_order_release);
    ranks_stopping_.store(false, std::memory_order_release);
    step_status_.store(RAD_OK, std::memory_order_release);
    loop_status_.store(RAD_OK, std::memory_order_release);
    done_.reserve((size_t)cfg_.effective_slot_seqs());

    rank_threads_.clear();
    producers_stopped_.store(false, std::memory_order_release);
    for (int i = 0; i < cfg_.tp; ++i)
        rank_threads_.emplace_back([this, i] {
            EngineScope es(owner_, cfg_.served_model_name.c_str());
            rank_loop(i);
        });
    std::atomic<bool> stepped{false};
    std::thread stepper([this, &stepped] {
        EngineScope es(owner_, cfg_.served_model_name.c_str());
        if (gen_) gen_loop(); else step_loop();
        /* Abort the barrier only after the step/gen loop has finished its last step and joined
         * all rank threads, so ranks are guaranteed parked at the release barrier rather than
         * running r.ctx.run_step() concurrently with teardown. */
        stopping_.store(true, std::memory_order_release);
        ranks_stopping_.store(true, std::memory_order_release);
        if (barrier_) barrier_->abort();
        stepped.store(true, std::memory_order_release);
    });

    if (cfg_.kld() || cfg_.calib() || cfg_.diagnose_mode() || cfg_.autodiagnose_mode()) {
        print_startup_report(RAD_OK);
        startup_watch_.reset();
    }
    int s = cfg_.autodiagnose_mode() ? run_autodiagnose()
          : cfg_.diagnose_mode()     ? run_diagnose()
          : cfg_.kld()               ? run_kld()
          : cfg_.calib()             ? run_calib()
                                     : run_server();
    startup_watch_.reset();

    /* Stop the step loop before the server's storage is destroyed: Request::sink points into it,
     * and an unfinished request still writes there (server.h). Do not abort the barrier here while
     * stepper/ranks may be mid-step; stepper aborts it once every rank is parked. */
    stopping_.store(true, std::memory_order_release);
    wake_hold();
    if (!gen_) sched_.wake();
    if (cvec_slots_) cvec_slots_->close();
    /* A step loop that does not come back holds its cards and every model waiting for them, and
     * only a restart can free them, so past five minutes the process exits as for a GPU fault. */
    for (int t = 0; !stepped.load(std::memory_order_acquire); ++t) {
        if (t == 30000)
            fatal("model %s: the step loop has not come back five minutes after it was stopped; "
                  "exiting so a restart can bring the server back", cfg_.served_model_name.c_str());
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    if (stepper.joinable()) stepper.join();
    for (auto& t : rank_threads_) if (t.joinable()) t.join();
    rank_threads_.clear();
    producers_stopped_.store(true, std::memory_order_release);
    xstats_close();
    /* A step-loop error takes precedence over the transport's status. */
    const int ls = loop_status_.load(std::memory_order_acquire);
    /* Write-on-close persistence runs ONLY on a clean shutdown (zero serving-time disk writes).
     * Drain every rank's compute/checkpoint/P2P streams BEFORE prefix_file_save() so no in-flight
     * async D2H checkpoint write can be serialized into RADPCS02. */
    if (serving && ls >= 0 && s >= 0) {
        if (drain_streams() >= 0) {
            prefix_file_save();
        } else {
            RAD_WARN("prefix cache: device stream drain failed at shutdown; skipping save to "
                     "avoid persisting torn checkpoints");
        }
        expert_residency_save();
    }
    return ls < 0 ? ls : s;
}

/* The state slots a sequence owns, one per KV group, -1 where the group is not stateful. Read from
 * rank 0 and applied to every rank: only rank 0's KVManager tracks sequences (kv_iface_), and
 * every rank's pool has identical geometry, so a slot index means the same offset everywhere. */
bool Engine::state_slots_of(uint64_t seq, std::vector<int32_t>* out) const {
    const KVManager& kv = ranks_[0]->kv;
    out->assign((size_t)kv.n_groups(), -1);
    bool any = false;
    for (int32_t g = 0; g < kv.n_groups(); ++g) {
        const KVGroupPlan* p = kv.plan(g);
        if (!p || !p->stateful()) continue;
        const int32_t s = kv.state_slot(seq, g);
        if (s < 0) return false;      /* the sequence is gone, or holds no state to copy */
        (*out)[(size_t)g] = s;
        any = true;
    }
    /* A window snapshot is a snapshot with no state slots (KVManager::has_window_snapshot). */
    return any || (kv.has_window_snapshot() && kv.has_sequence(seq));
}

/* ------------------------------------------------------------------ the HTTP frontend */
int Engine::cvec_acquire(const std::string& name, CvecSlots::Lease* out, std::string* err) {
    if (!cvec_slots_) {
        if (err) *err = "this deployment has no control-vector slots";
        return RAD_E_UNSUPPORTED;
    }
    return cvec_slots_->acquire(name, out, err);
}

/* One rank at a time, each on a stream of its own, as lora_copy. The host copies a park keeps of
 * the table no longer describe it once it is written, so they are dropped on both sides of the
 * write. Only RAD_OK or RAD_E_DEVICE: a failure may leave the block part written. */
int Engine::cvec_copy(int slot, const std::vector<float>& rows,
                      const std::vector<float>& rows2,
                      const std::vector<float>& cond_rec,
                      const std::vector<float>& probe2_rec, std::string* err) {
    const int64_t bytes = (int64_t)rows.size() * (int64_t)sizeof(float);
    const bool has_cond_arena = cvec_.cond_n_slots > 0 && !cond_rec.empty();
    const int64_t cond_off = has_cond_arena
        ? (cond_proj_dir_elems(cvec_.cond_n_slots, cvec_.n_layers, cvec_.dir_width()) +
           (int64_t) slot * (int64_t) cond_rec.size())
        : 0;
    const int64_t cond_bytes = (int64_t) cond_rec.size() * (int64_t) sizeof(float);
    const bool has_probe2_arena = cvec_.cond_ext && cvec_.cond_n_slots > 0 &&
                                  (int64_t) probe2_rec.size() == cond_proj_probe2_stride(cvec_.n_embd);
    const int64_t probe2_slot_off = has_probe2_arena
        ? (cond_proj_probe2_base_off(cvec_.cond_n_slots, cvec_.n_layers, cvec_.dir_width(), cvec_.n_embd) +
           (int64_t) slot * (int64_t) probe2_rec.size())
        : 0;
    const int64_t probe2_bytes = (int64_t) probe2_rec.size() * (int64_t) sizeof(float);
    const bool has_dir2_arena = cvec_.cond_ext && cvec_.cond_n_slots > 0 &&
                                rows2.size() == rows.size() && !rows2.empty();
    const int64_t dir2_slot_off = has_dir2_arena
        ? (cond_proj_dir2_off(cvec_.cond_n_slots, cvec_.n_layers, cvec_.dir_width(), cvec_.n_embd) +
           (int64_t) slot * (int64_t) rows2.size())
        : 0;
    for (const auto& r : ranks_) {
        const size_t ri = (size_t)r->index;
        const float* dir = ri < cvec_views_.size() ? cvec_views_[ri].dir : nullptr;
        if (!dir || rad_dev_set(r->device) < 0) {
            *err = fmt("rank %zu: no control-vector table to write", ri);
            return RAD_E_DEVICE;
        }
        float* dst   = const_cast<float*>(dir) + (size_t)slot * rows.size();
        float* cdst  = has_cond_arena   ? (const_cast<float*>(dir) + cond_off) : nullptr;
        float* p2dst = has_probe2_arena ? (const_cast<float*>(dir) + probe2_slot_off) : nullptr;
        float* d2dst = has_dir2_arena   ? (const_cast<float*>(dir) + dir2_slot_off) : nullptr;
        RadStream st{};
        if (rad_stream_create(&st, 0) < 0) {
            *err = fmt("rank %zu: no copy stream", ri);
            return RAD_E_DEVICE;
        }
        dev_page_invalidate(dst, bytes);
        if (cdst) dev_page_invalidate(cdst, cond_bytes);
        if (p2dst) dev_page_invalidate(p2dst, probe2_bytes);
        if (d2dst) dev_page_invalidate(d2dst, bytes);
        int rc = rad_memcpy_async(dst, rows.data(), bytes, st);
        if (rc >= 0 && cdst) rc = rad_memcpy_async(cdst, cond_rec.data(), cond_bytes, st);
        if (rc >= 0 && p2dst) rc = rad_memcpy_async(p2dst, probe2_rec.data(), probe2_bytes, st);
        if (rc >= 0 && d2dst) rc = rad_memcpy_async(d2dst, rows2.data(), bytes, st);
        const int sy = rad_stream_sync(st);
        rad_stream_destroy(st);
        dev_page_invalidate(dst, bytes);
        if (cdst) dev_page_invalidate(cdst, cond_bytes);
        if (p2dst) dev_page_invalidate(p2dst, probe2_bytes);
        if (d2dst) dev_page_invalidate(d2dst, bytes);
        if (rc < 0 || sy < 0) {
            *err = fmt("rank %zu: the copy into control-vector slot %d failed: %s", ri, slot,
                       rad_dev_last_error());
            return RAD_E_DEVICE;
        }
    }
    std::copy(rows.begin(), rows.end(), cvec_.dir.begin() + (size_t)slot * rows.size());
    if (has_cond_arena && (size_t)(cond_off + (int64_t) cond_rec.size()) <= cvec_.dir.size())
        std::copy(cond_rec.begin(), cond_rec.end(), cvec_.dir.begin() + (size_t) cond_off);
    if (has_probe2_arena && (size_t)(probe2_slot_off + (int64_t) probe2_rec.size()) <= cvec_.dir.size())
        std::copy(probe2_rec.begin(), probe2_rec.end(), cvec_.dir.begin() + (size_t) probe2_slot_off);
    if (has_dir2_arena && (size_t)(dir2_slot_off + (int64_t) rows2.size()) <= cvec_.dir.size())
        std::copy(rows2.begin(), rows2.end(), cvec_.dir.begin() + (size_t) dir2_slot_off);
    return RAD_OK;
}

int Engine::cvec_write(int slot, const std::vector<float>& rows,
                       const std::vector<float>& rows2,
                       const std::vector<float>& cond_rec,
                       const std::vector<float>& probe2_rec, std::string* err) {
    /* A step loop that is parked, or resting for a park, sleeps and would never run the copy; a
     * parked model's memory is off the card too. One that is stopping may not pass another step. */
    if (parked() || hold_req_.load(std::memory_order_acquire)) {
        *err = "the model is parked or parking; retry once a request has woken it";
        return RAD_E_STATE;
    }
    if (stopping() || !serving()) {
        *err = "the engine is not serving; nothing was written";
        return RAD_E_STATE;
    }
    bool touched = false;
    const int rc = run_quiet([&]() -> int {
        touched = true;
        return cvec_copy(slot, rows, rows2, cond_rec, probe2_rec, err);
    });
    if (rc < 0 && !touched) {
        *err = "the engine is stopping or its device fence failed; nothing was written";
        return RAD_E_STATE;
    }
    return rc;
}

std::string Engine::cvec_list_json() const {
    if (!cvec_slots_) return "{}";
    Json o = Json::parse(cvec_slots_->json());
    o["default"] = cvec_default_.load();
    return o.dump();
}

static std::string cvec_cond_summary(const ControlVector& cv) {
    if (!cv.has_condition()) return {};
    std::string s = fmt(", cond L%d tau=%.3f%s", cv.condition_layer,
                        (double)cv.condition_threshold, cv.condition_invert ? " inv" : "");
    if (cv.has_condition_probe2()) {
        const int l2 = cv.condition_probe2_layer >= 1 ? cv.condition_probe2_layer : cv.condition_layer;
        s += fmt(" | probe2 L%d tau2=%.3f%s", l2, (double)cv.condition_threshold2,
                 cv.condition_invert2 ? " inv" : "");
    }
    return s;
}

int Engine::cvec_upload_bytes(const std::string& name, std::vector<uint8_t> bytes,
                              const CvecTune& tune, std::string* err) {
    if (!cvec_slots_) { *err = "this deployment has no control-vector slots"; return RAD_E_UNSUPPORTED; }
    ControlVector cv;
    RAD_TRY(control_vector_load_bytes(std::move(bytes), "upload '" + name + "'",
                                      cvec_slots_->arch(), cvec_slots_->n_embd(),
                                      cvec_slots_->n_layers(), &cv, err, tune, cvec_slots_->n_hc()));
    const int rc = cvec_slots_->install_cond_ext(name, cv, cvec_cond_ext_writer(), err);
    if (rc == RAD_OK)
        RAD_INFO("control vectors: '%s' uploaded (%s): layers %d..%d, strength %.3f%s", name.c_str(),
                 control_vector_mode_name(cv.mode), cv.first, cv.last, (double)cv.user_scale,
                 cvec_cond_summary(cv).c_str());
    return rc;
}

int Engine::cvec_upload_path(const std::string& name, const std::string& path,
                             const CvecTune& tune, std::string* err) {
    if (!cvec_slots_) { *err = "this deployment has no control-vector slots"; return RAD_E_UNSUPPORTED; }
    ControlVector cv;
    RAD_TRY(control_vector_load_upload(path, cvec_slots_->arch(), cvec_slots_->n_embd(),
                                       cvec_slots_->n_layers(), &cv, err, tune, cvec_slots_->n_hc()));
    const int rc = cvec_slots_->install_cond_ext(name, cv, cvec_cond_ext_writer(), err);
    if (rc == RAD_OK)
        RAD_INFO("control vectors: '%s' loaded from %s (%s): layers %d..%d, strength %.3f%s",
                 name.c_str(), path.c_str(), control_vector_mode_name(cv.mode),
                 cv.first, cv.last, (double)cv.user_scale,
                 cvec_cond_summary(cv).c_str());
    return rc;
}

int Engine::cvec_retune(const std::string& name, const CvecTune& tune, std::string* err) {
    if (!cvec_slots_) { *err = "this deployment has no control-vector slots"; return RAD_E_UNSUPPORTED; }
    const int rc = cvec_slots_->retune_cond_ext(name, tune, cvec_cond_ext_writer(), err);
    if (rc == RAD_OK) RAD_INFO("control vectors: '%s' re-tuned", name.c_str());
    return rc;
}

int Engine::cvec_remove(const std::string& name, std::string* err) {
    if (!cvec_slots_) { *err = "this deployment has no control-vector slots"; return RAD_E_UNSUPPORTED; }
    const int rc = cvec_slots_->remove(name, err, &cvec_default_);
    if (rc == RAD_OK) RAD_INFO("control vectors: '%s' deleted", name.c_str());
    return rc;
}

/* The control vector, for /stats and /server_info. `available` is
 * what a client should test before sending the field: without a loaded vector a request that asks
 * for it is refused, so a UI can hide the control rather than offer a switch that fails. */
std::string Engine::cvec_json() const {
    Json o;
    o["available"] = cvec_.loaded();
    o["default"]   = cvec_default_.load();
    if (cvec_.loaded()) {
        /* The family the file was validated against, not a label the UI supplies: this is the same
         * `meta_.arch_id` the loader compared against the file's own model_hint. */
        o["arch"]    = meta_.arch_id ? meta_.arch_id : "";
        o["first"]   = cvec_.first;
        o["last"]    = cvec_.last;
        o["n_embd"]  = cvec_.n_embd;
        o["n_layers"] = cvec_.n_layers;
        o["scale"]   = cvec_.user_scale;
        o["file"]    = cvec_.path;
        CvecMode mode = cvec_.mode;
        if (cvec_slots_) {
            o["first"] = cvec_.has_cast() ? cvec_.cast_first : 0;
            o["last"] = cvec_.has_cast() ? cvec_.cast_last : 0;
            o["scale"] = cvec_.has_cast() ? cvec_.user_scale : 0.0;
            o["file"] = cvec_.has_cast() ? cvec_.path : "";
            o["slots"] = cvec_slots_->size();
            o["default_name"] = cvec_.has_cast() ? kCvecAutoSlot : kCvecDefaultSlot;
            mode = cvec_.has_cast() ? CvecMode::Cast : CvecMode::Project;
            int first = 0, last = 0;
            float strength = 0.0f;
            std::string source;
            if (cvec_slots_->info(kCvecDefaultSlot, &first, &last, &strength, &source, &mode)) {
                o["first"] = first;
                o["last"] = last;
                o["scale"] = strength;
                o["file"] = source;
            }
        }
        if (cvec_.has_cast()) {
            o["cast"] = true;
            o["cast_router_layer"] = cvec_.cast_router_layer;
            o["cast_routes"] = cvec_.cast_route_names;
            o["cast_experts"] = cvec_.cast_expert_names;
            o["route_sampling"] = cast_cfg_.route_sampling;
#ifdef RAD_OMNI_ONLY
            o["tools_neutral"] = rad::omni::hats_tools_neutral_effective(cfg_);
#endif
            if (softshield_.loaded() && softshield_tap_rt_[kSoftShieldTapRtBound] != 0) {
                Json ss;
                ss["path"]             = softshield_.path();
                ss["layer"]            = softshield_.layer_idx();
                ss["d_model"]          = softshield_.d_model();
                ss["n_heads"]          = softshield_.n_heads();
                ss["shield_head_mask"] = softshield_.shield_head_mask();
                ss["eval_stride"]      = softshield_.eval_stride();
                ss["ema_alpha"]        = softshield_.ema_alpha();
                ss["hyst_margin"]      = softshield_.hyst_margin();
                ss["tau_shield"]       = softshield_.tau_shield();
                ss["combo_weight"]     = softshield_.combo_weight();
                ss["smooth_ramp"]      = softshield_.is_smooth_ramp();
                o["cognitive_softshield"] = std::move(ss);
            }
        }
        o["mode"]    = control_vector_mode_name(mode);
    }
    return o.dump();
}

/* The engine's part of /server_info: model, cards, KV, drafting and wire, for a running process.
 * The server holds only interfaces, so the engine renders this object and the server splices it in
 * verbatim. */
#ifdef RAD_OMNI_ONLY
static Json causal_dflash2_ewma_to_json(const CausalDflashEwma& snap) {
    Json ew;
    ew["enabled"] = snap.enabled;
    if (snap.enabled) {
        ew["current_depth"]  = snap.current_depth;
        ew["active_bucket"]  = CausalDflashEwma::bucket_label(snap.last_bucket);
        ew["expert_tiered"]  = snap.expert_tiered;
        ew["steps_observed"] = snap.total_steps;
        ew["switches"]       = snap.switches;
        Json cands = Json::array();
        for (int ci = 0; ci < snap.n_cands; ++ci) cands.push_back(snap.cands[ci]);
        ew["candidates"] = std::move(cands);
        Json bks = Json::array();
        for (int b = 0; b < CausalDflashEwma::kBuckets; ++b) {
            const auto& bk = snap.buckets[b];
            Json bj;
            bj["bucket"]        = CausalDflashEwma::bucket_label(b);
            bj["alpha"]         = snap.bucket_alpha(b);
            bj["current_depth"] = (snap.expert_tiered || b >= 2)
                                      ? snap.cands[0]
                                      : snap.cands[bk.cur_ci];
            bj["steps"]         = bk.steps;
            Json ms_map = Json::object();
            for (int ci = 0; ci < snap.n_cands; ++ci) {
                if (bk.ms_n[ci] > 0)
                    ms_map[std::to_string(snap.cands[ci])] = bk.ms[ci];
            }
            bj["step_ms"] = std::move(ms_map);
            bks.push_back(std::move(bj));
        }
        ew["buckets"] = std::move(bks);
    }
    return ew;
}

std::string Engine::causal_dflash2_ewma_json() const {
    if (drafter_.kind != RAD_DRAFT_BLOCK) return {};
    CausalDflashEwma snap;
    {
        std::lock_guard<std::mutex> lk(causal_ewma_mu_);
        snap = causal_ewma_snap_;
    }
    return causal_dflash2_ewma_to_json(snap).dump();
}
#endif

std::string Engine::engine_info() const {
    Json e;
    e["arch"]        = meta_.arch_id ? meta_.arch_id : "";
    e["quant"]       = meta_.quant ? meta_.quant : "";
    e["n_layers"]    = meta_.n_layers;
    e["n_embd"]      = meta_.n_embd;
    e["n_vocab"]     = meta_.n_vocab;
    e["n_ctx_train"] = meta_.n_ctx_train;
    e["container"]   = cfg_.model;

    e["tensor_parallel"]        = cfg_.tp;
    e["tp_wire"]                = cfg_.tp > 1 ? (cfg_.tp_wire_exact ? "exact" : "wht6") : "n/a";
    e["tp_wire_min_kb"]         = cfg_.tp_wire_exact ? 0 : cfg_.tp_wire_min_kb;
    e["tp_attn_split"]          = cfg_.tp_attn_rows ? "rows" : "heads";
    e["weight_prefetch"]        = cfg_.weight_prefetch;
    e["max_num_batched_tokens"] = cfg_.max_tok;
    e["placement"]              = cfg_.placement;
    /* Each lookup table's requested and resolved placement. */
    e["embedding_placement"]    = { { "asked", table_placement_name(cfg_.embedding_placement) },
                                    { "resolved", table_placement_name(cfg_.embedding_resolved) } };
    e["ngram_placement"]        = { { "asked", table_placement_name(cfg_.ngram_placement) },
                                    { "resolved", table_placement_name(cfg_.ngram_resolved) } };
    e["vision_tower_placement"] = { { "asked", table_placement_name(cfg_.tower_placement) },
                                    { "resolved", table_placement_name(cfg_.tower_resolved) } };
    e["prefix_cache"]           = cfg_.prefix_cache;
    e["lpm_sibling_window"]     = cfg_.lpm_sibling_window;
    e["msg_boundary_ckpt"]      = cfg_.msg_boundary_ckpt;
    e["control_vector"]         = Json::parse(cvec_json());
    if (mguard_.loaded()) {
        Json mg;
        mg["enabled"]   = true;
        mg["path"]      = mguard_.path();
        mg["n_groups"]  = mguard_.n_groups();
        mg["d_model"]   = mguard_.d_model();
        mg["n_vocab"]   = mguard_.n_vocab();
        mg["n_classes"] = mguard_.n_classes();
        mg["bytes"]     = (int64_t)mguard_.file_bytes();
        e["multilingual_guard"] = std::move(mg);
    }
    {
        Json lb;
        lb["enabled"]                   = (loop_breaker_mode_ != LoopBreakerMode::Off);
        lb["mode"]                      = loop_breaker_mode_name(loop_breaker_mode_);
        lb["c2_exit"]                   = loop_breaker_cfg_.c2_exit_enabled;
        lb["think_loop_enabled"]        = effective_think_loop_enabled();
        lb["think_loop_triggers_total"] = think_loop_triggers_.load(std::memory_order_relaxed);
        lb["think_loop_exits_total"]    = think_loop_exits_.load(std::memory_order_relaxed);
#ifdef RAD_OMNI_ONLY
        lb["think_loop_breaker_enabled"] = think_loop_guard_cfg_.loop_breaker_enabled;
        lb["think_safety_net_enabled"]   = think_loop_guard_cfg_.safety_net_enabled;
        lb["think_soft_ceiling"]         = think_loop_guard_cfg_.soft_ceiling;
        lb["think_loop_breaks"]          = think_loop_breaks_.load(std::memory_order_relaxed);
        lb["think_safety_net_closes"]    = think_safety_net_closes_.load(std::memory_order_relaxed);
        lb["think_ceiling_closes"]       = think_ceiling_closes_.load(std::memory_order_relaxed);
        {
            const LoopBreakerStats lbs = loop_breaker_stats();
            lb["open_tokens"]  = lbs.think_guard_open_tokens;
            lb["close_tokens"] = lbs.think_guard_close_tokens;
            lb["starts_open"]  = lbs.think_guard_starts_open;
        }
#endif
        e["loop_breaker"] = std::move(lb);
    }
    e["checkpoint_slots"]       = cfg_.checkpoint_slots;
    if (!cfg_.checkpoint_dir.empty()) {
        e["checkpoint_dir"]           = cfg_.checkpoint_dir;
        e["checkpoint_io"]            = cfg_.checkpoint_io;
        e["checkpoint_staging_slots"] = cfg_.checkpoint_staging_slots;
    }
    e["deterministic"]          = cfg_.deterministic;

    Json devs = Json::array();
    for (const auto& r : ranks_) {
        RadDeviceProps p{};
        if (rad_dev_props(r->device, &p) < 0) continue;
        Json d;
        d["rank"]       = r->index;
        d["device"]     = r->device;
        d["name"]       = p.name;
        d["arch"]       = p.arch;
        d["vram_bytes"] = p.vram_bytes;
        d["vram_free"]  = p.vram_free;
        devs.push_back(std::move(d));
    }
    e["devices"] = std::move(devs);

    /* Rank 0's; every rank declares the same graph (see the miss report in
     * engine_bringup.cpp). */
    const Program& p0 = ranks_[0]->program;
    e["ops"]     = (int64_t)p0.ops.size() - 1;
    e["weights"] = (int64_t)p0.weights.size() - 1;

    Json kvs = Json::array();
    const KVManager& kv = ranks_[0]->kv;
    for (int32_t g = 0; g < kv.n_groups(); ++g) {
        const KVGroupPlan* pl = kv.plan(g);
        /* Skip group 0, the sentinel that makes handle 0 mean "none". */
        if (!pl || pl->name.empty() || pl->n_layers <= 0) continue;
        Json k;
        k["name"]     = pl->name;
        k["kind"]     = kv_kind_name(pl->kind);
        k["n_layers"] = pl->n_layers;
        k["bytes"]    = pl->pool_bytes;
        if (pl->paged()) {
            k["block_size"] = pl->block_size;
            k["blocks"]     = pl->n_blocks;
            k["tokens"]     = pl->n_blocks * pl->block_size;
        } else {
            k["states"] = pl->n_seq_states();
        }
        kvs.push_back(std::move(k));
    }
    e["kv_groups"] = std::move(kvs);

    Json sp;
    if (drafter_.kind == RAD_DRAFT_NONE) {
        sp["enabled"] = false;
    } else {
        sp["enabled"] = true;
        sp["drafter"] = drafter_name_;
        sp["kind"]    = drafter_.kind == RAD_DRAFT_BLOCK ? "block" : "serial";
        sp["depth"]   = drafter_.depth;
#ifdef RAD_OMNI_ONLY
        if (drafter_.kind == RAD_DRAFT_BLOCK) {
            CausalDflashEwma snap;
            {
                std::lock_guard<std::mutex> lk(causal_ewma_mu_);
                snap = causal_ewma_snap_;
            }
            sp["causal_dflash2_ewma"] = causal_dflash2_ewma_to_json(snap);
        }
#endif
    }
    sp["grammar_jump_forward"] = cfg_.grammar_jump_forward;
    if (cfg_.grammar_jump_forward)
        sp["grammar_jump_max"] = cfg_.grammar_jump_max;
    e["speculation"] = std::move(sp);
    /* --expert-stats: where the counts are, for a client that reads them. */
    if (xstats_) e["expert_stats"] = { { "file", xstats_->path() }, { "interval_s", 30 } };
    return e.dump();
}

/* ================================================================== sampling defaults */
/* The sampler for a request that sends no sampler settings. Parsing and range checks live in
 * core/gen_config.h; this is the precedence order and the container lookup:
 *
 *   --temp / --top-k / --top-p / --min-p    an operator overriding, field by field, and last
 *   --generation-config PATH                a generation_config.json named outright
 *   <model>.generation.json                 one placed beside the container
 *   the model's `generation.*` metadata     generation_config.json, as the container or the
 *                                          checkpoint carries it
 *   SamplingParams' own defaults            the untruncated floor
 *
 * The flags override field by field. Of the file sources, the first that states anything is used
 * whole, never blended with a lower one.
 *
 * `stated` and `source`, when given, receive what the source in force read and its name ("" for
 * none), which gen_sampling_sources turns into a reason per field. */
SamplingParams resolve_sampling_defaults(const RadModelMeta& meta, bool container,
                                         const Config& cfg, GenSampling* stated,
                                         std::string* source,
                                         uint8_t* explicit_mask_out) {
    GenSampling g;
    std::string src;
    bool explicit_file = false;

    if (!cfg.generation_config.empty() &&
        gen_sampling_from_file(cfg.generation_config, /*required=*/true, &g)) {
        src = cfg.generation_config;
        explicit_file = true;
    }

    if (!g.any()) {
        const std::string side = gen_sidecar_path(cfg.model);
        if (gen_sampling_from_file(side, /*required=*/false, &g)) {
            src = side;
            explicit_file = true;
        }
    }
    if (!g.any()) {
        auto get = [&meta](const char* field) {
            return rad_meta_gets(&meta, (std::string("generation.") + field).c_str(), nullptr);
        };
        if (gen_sampling_from_kv(get, &g)) src = container ? "the container" : "the checkpoint";
    }

    SamplingParams sp = g.onto(SamplingParams{});

#ifdef RAD_OMNI_ONLY
    /* OMNI-ONLY — DO NOT UPSTREAM: Wave-2 per-model recommended sampling defaults:
     * API Request > Explicit Server Config / --generation-config / Sidecar
     *   > Omni Model Profile > Passive Container/Checkpoint metadata > Base. */
    bool omni_gen_fields_used = false;
    const rad::omni::ModelDefaultProfile* omni_prof = rad::omni::match_model_profile(
        meta.arch_id ? meta.arch_id : "", meta.name ? meta.name : "",
        rad::omni::effective_model_gqa(meta.n_head, meta.n_head_kv, cfg.tp));
    if (cfg.omni_defaults && omni_prof && omni_prof->sampling.any() && !explicit_file) {
        sp = rad::omni::resolve_profile_sampling(omni_prof, /*omni_policy_active=*/true,
                                                 g, cfg, &omni_gen_fields_used,
                                                 /*file_is_explicit=*/false);
        if (omni_gen_fields_used) {
            g = GenSampling{};
            if (omni_prof->sampling.temperature) g.temp  = *omni_prof->sampling.temperature;
            if (omni_prof->sampling.top_p)       g.top_p = *omni_prof->sampling.top_p;
            if (omni_prof->sampling.top_k)       g.top_k = *omni_prof->sampling.top_k;
            if (omni_prof->sampling.min_p)       g.min_p = *omni_prof->sampling.min_p;
            src = "omni model profile '" + omni_prof->profile_id + "'";
        }
    }
#endif

    uint8_t explicit_mask = 0;
    if (explicit_file) {
        if (g.temp  >= 0.0f) explicit_mask |= kSamplingExplicitTemp;
        if (g.top_p >= 0.0f) explicit_mask |= kSamplingExplicitTopP;
        if (g.top_k >= 0)    explicit_mask |= kSamplingExplicitTopK;
    }

    std::string over;
    if (cfg.sample_temp  >= 0.0f) { sp.temp  = cfg.sample_temp;  over += " --temp";  explicit_mask |= kSamplingExplicitTemp; }
    if (cfg.sample_top_p >= 0.0f) { sp.top_p = cfg.sample_top_p; over += " --top-p"; explicit_mask |= kSamplingExplicitTopP; }
    if (cfg.sample_min_p >= 0.0f) { sp.min_p = cfg.sample_min_p; over += " --min-p"; }
    if (cfg.sample_top_k >= 0)    { sp.top_k = cfg.sample_top_k; over += " --top-k"; explicit_mask |= kSamplingExplicitTopK; }

    /* The remaining fields have no file source (generation_config.json supplies only the four
     * above): SamplingParams' defaults unless a flag sets them; request_overrides() logs those. */
    if (cfg.sample_typical_p)          sp.typical_p          = *cfg.sample_typical_p;
    if (cfg.sample_rep_penalty)        sp.rep_penalty        = *cfg.sample_rep_penalty;
    if (cfg.sample_pres_penalty) {
        sp.pres_penalty = *cfg.sample_pres_penalty;
        explicit_mask |= kSamplingExplicitPresencePenalty;
    }
    if (explicit_mask_out) *explicit_mask_out = explicit_mask;
    if (cfg.sample_freq_penalty)       sp.freq_penalty       = *cfg.sample_freq_penalty;
    if (cfg.sample_penalty_last_n)     sp.penalty_last_n     = *cfg.sample_penalty_last_n;
    if (cfg.sample_dry_multiplier)     sp.dry_multiplier     = *cfg.sample_dry_multiplier;
    if (cfg.sample_dry_base)           sp.dry_base           = *cfg.sample_dry_base;
    if (cfg.sample_dry_allowed_length) sp.dry_allowed_length = *cfg.sample_dry_allowed_length;
    if (cfg.sample_dry_penalty_last_n) sp.dry_penalty_last_n = *cfg.sample_dry_penalty_last_n;
    if (cfg.sample_dry_seq_breakers)   sp.dry_seq_breakers   = *cfg.sample_dry_seq_breakers;
    if (cfg.sample_xtc_probability)    sp.xtc_probability    = *cfg.sample_xtc_probability;
    if (cfg.sample_xtc_threshold)      sp.xtc_threshold      = *cfg.sample_xtc_threshold;

    const std::string from = src.empty() ? (over.empty() ? "nothing stated it" : "the command line")
                                         : src;
    if (stated) *stated = g;
    if (source) *source = src;
    RAD_INFO("sampling defaults for requests that send none: %s (from %s%s%s)",
             GenSampling::describe(sp).c_str(), from.c_str(),
             over.empty() || src.empty() ? "" : ", overridden by", over.c_str());
    if (src.empty() && over.empty())
        RAD_WARN("this checkpoint states no sampling of its own and none was given, so a request "
                 "that sends no sampler fields is served with the whole vocabulary live at "
                 "temperature 1 -- which ends a reply early often enough to notice. Pass "
                 "--generation-config, or put the checkpoint's generation_config.json beside the "
                 "container as %s.", gen_sidecar_path(cfg.model).c_str());
    return sp;
}

/* "presence_penalty 1.5, max_tokens auto, ...": every request default or bound the command line
 * changed, in the request's field names; "" if none. Excludes the four fields
 * resolve_sampling_defaults reports. */
std::string request_overrides(const Config& c) {
    std::string out;
    auto add = [&out](const std::string& s) { out += (out.empty() ? "" : ", ") + s; };
    char b[64];
    auto f = [&](const char* k, const std::optional<float>& v) {
        if (v) { snprintf(b, sizeof b, "%s %g", k, (double)*v); add(b); }
    };
    auto i = [&](const char* k, const std::optional<int>& v) {
        if (v) add(std::string(k) + " " + std::to_string(*v));
    };
    f("typical_p", c.sample_typical_p);
    f("presence_penalty", c.sample_pres_penalty);
    f("frequency_penalty", c.sample_freq_penalty);
    f("repetition_penalty", c.sample_rep_penalty);
    i("repeat_last_n", c.sample_penalty_last_n);
    f("dry_multiplier", c.sample_dry_multiplier);
    f("dry_base", c.sample_dry_base);
    i("dry_allowed_length", c.sample_dry_allowed_length);
    i("dry_penalty_last_n", c.sample_dry_penalty_last_n);
    if (c.sample_dry_seq_breakers)
        add("dry_sequence_breakers " + std::to_string(c.sample_dry_seq_breakers->size()) +
            " strings");
    f("xtc_probability", c.sample_xtc_probability);
    f("xtc_threshold", c.sample_xtc_threshold);
    if (c.default_max_tokens == 0) add("max_tokens auto");
    else if (c.default_max_tokens > 0) add("max_tokens " + std::to_string(c.default_max_tokens));
    if (c.max_tokens_cap > 0) add("max_tokens capped at " + std::to_string(c.max_tokens_cap));
    if (c.max_n > 0) add("n up to " + std::to_string(c.max_n));
    if (c.max_stop_strings != 64 || c.max_stop_bytes != 4096)
        add("stop up to " + std::to_string(c.max_stop_strings) + " strings of " +
            std::to_string(c.max_stop_bytes) + " bytes");
    for (const auto& [k, v] : c.chat_template_kwargs) add("template " + k + "=" + v);
    if (c.reasoning_format != "auto") add("reasoning_format " + c.reasoning_format);
    if (c.thinking_token_budget >= 0)
        add("thinking_token_budget " + std::to_string(c.thinking_token_budget));
    return out;
}

SamplingParams Engine::sampling_defaults() const {
    return resolve_sampling_defaults(meta_, file_ != nullptr, cfg_);
}

/* A token the model's chat format writes as one of its call delimiters is a call boundary, not a
 * turn's: a reply that closes a call with it must be able to write the next call and text after
 * it. A checkpoint that also lists the token in generation_config.json's eos ids would end every
 * tool-calling turn there, so the id leaves the vocabulary's end-of-generation set. This runs
 * once the vocabulary and the plugins are both loaded (the reply format can be the architecture
 * plugin's) and before anything reads the set: the scheduler and the cards' step state, which cut
 * accepted drafts at it, the grammar index and the reply parser's terminators. */
int Engine::demote_call_delimiters() {
    if (!vocab_own_ || vocab_own_->chat_template().empty()) return RAD_OK;
    const std::vector<int32_t> dropped = vocab_own_->drop_named_eog(
        server::ChatTemplateBridge::eog_call_markers(*vocab_own_,
                                                     rad_tools_chat_format(plugins_, meta_)));
    if (dropped.empty()) return RAD_OK;
    for (int32_t id : dropped)
        RAD_WARN("vocab: token %d \"%s\" is listed as end-of-generation by the checkpoint's "
                 "generation_config.json and is one of this model's tool-call delimiters; a turn "
                 "does not end on it", id, vocab_->text(id).c_str());
    return build_vocab_view();
}

}  /* namespace rad */
