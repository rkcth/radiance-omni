/* scheduler.cpp -- one decision per step. See scheduler.h for the shape and spec §7.1 for why.
 */
#include "scheduler.h"
#include "vision_cache.h"
#include "rad_gdn_anchor.h"
#include "cvec.h"
#include "npack_runtime.h"
#include "mem/parcel.h"
#include "mm/encoder_cache.h"
#include "mm/processor.h"

#include "server/sink.h"

#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>

namespace rad {

/* Microseconds on the monotonic clock, for the live request table only; the step path keeps its
 * own steady_clock points. */
static int64_t mono_us() { return (int64_t)(rad_mono_ns() / 1000u); }

/* Reclaiming KV from the prefix cache for a request: at most kEvictRounds rounds of
 * kEvictBlocks blocks each. Bounded, because an unbounded loop on the scheduler thread stalls the
 * server silently; batched, so a large shortfall does not walk the LRU list block by block. */
static constexpr int kEvictRounds = 256;
static constexpr int kEvictBlocks = 256;

/* ------------------------------------------------------------------ ordering */
/* Priority first, then arrival. A preempted request keeps its original arrival number, so it
 * re-enters at the front of its priority class instead of the back. */
bool Scheduler::ahead_of(int32_t a, int32_t b) const {
    const SchedReq& x = *reqs_[(size_t)a];
    const SchedReq& y = *reqs_[(size_t)b];
    if (x.req->priority != y.req->priority) return x.req->priority > y.req->priority;
    return x.arrival < y.arrival;
}

bool Scheduler::waits_ahead_of(int32_t a, int32_t b) const {
    if (!throughput()) return ahead_of(a, b);
    const SchedReq& x = *reqs_[(size_t)a];
    const SchedReq& y = *reqs_[(size_t)b];
    if (x.req->priority != y.req->priority) return x.req->priority > y.req->priority;
    if (x.aged != y.aged) return x.aged > y.aged;
    if (x.aged) {
        if (x.wait_since_us() != y.wait_since_us()) return x.wait_since_us() < y.wait_since_us();
    } else if (x.cost != y.cost) {
        return x.cost < y.cost;
    }
    return x.arrival < y.arrival;
}

void Scheduler::unscore(SchedReq& s) const {
    s.cost = s.req ? s.seq_len() : 0;
    s.scored_us = 0;
    s.aged = 0;
}

static constexpr int64_t kRescoreUs    = 500000;
static constexpr int     kRescoreStale = 4;
static constexpr int64_t kRestoreDiv   = 8;

void Scheduler::score_waiting() {
    if (!throughput() || waiting_.size() < 2) return;
    const int64_t now = mono_us();
    const int64_t max_wait_us = cfg_.sched_max_wait_ms * 1000;
    auto score = [&](SchedReq& s) {
        const Request& r = *s.req;
        const int64_t len = s.seq_len();
        int64_t done = r.n_computed, off = 0;
        const bool encoded = !r.media ||
            std::all_of(r.media->items.begin(), r.media->items.end(),
                        [](const mm::Placed& p) { return p.item->encoded; });
        if (cfg_.prefix_cache && pc_ && r.n_computed == 0 && encoded) {
            const CacheHit h = pc_->probe(r, &off);
            int64_t hit = h.n_attn_tokens;
            if (geo_.checkpoints() && h.n_linear_tokens < hit) hit = h.n_linear_tokens;
            done = std::max<int64_t>(done, hit);
        }
        off = std::clamp<int64_t>(off, 0, std::max<int64_t>(len - done, 0));
        s.cost = std::max<int64_t>(len - done - off, 0) + off / kRestoreDiv;
        s.scored_us = now;
    };
    int stale = 0;
    for (int pass = 0; pass < 2; ++pass) {
        for (int32_t slot : waiting_) {
            SchedReq& s = *reqs_[(size_t)slot];
            if (!s.req) continue;
            if (pass == 0) {
                if (s.scored_us == 0) score(s);
            } else if (stale < kRescoreStale && now - s.scored_us >= kRescoreUs) {
                score(s);
                ++stale;
            }
        }
    }
    for (int32_t slot : waiting_) {
        SchedReq& s = *reqs_[(size_t)slot];
        if (!s.req || s.aged == 2) continue;
        if (preempt_wait_overdue(s)) {
            s.aged = 2;
            continue;
        }
        if (!s.aged && now - s.wait_since_us() >= max_wait_us) {
            s.aged = 1;
            RAD_DEBUG("sched: request %llu waited %lld ms, past --sched-max-wait-ms; it goes "
                      "first in its priority", (unsigned long long)s.req->id,
                      (long long)((now - s.wait_since_us()) / 1000));
        }
    }
    std::stable_sort(waiting_.begin(), waiting_.end(),
                     [&](int32_t a, int32_t b) { return waits_ahead_of(a, b); });
}

void Scheduler::queue_insert(std::vector<int32_t>& q, int32_t slot) {
    const bool waiting = &q == &waiting_;
    if (waiting && throughput()) unscore(*reqs_[(size_t)slot]);
    auto it = std::lower_bound(q.begin(), q.end(), slot, [&](int32_t a, int32_t b) {
        return waiting ? waits_ahead_of(a, b) : ahead_of(a, b);
    });
    q.insert(it, slot);   /* capacity is reserved, so this moves and does not allocate */
}

void Scheduler::queue_erase(std::vector<int32_t>& q, int32_t slot) {
    auto it = std::find(q.begin(), q.end(), slot);
    if (it != q.end()) q.erase(it);
}

/* ------------------------------------------------------------------ init */
/* Depth 0 and the hybrid between steps (scheduler.h): for tests; a deployment sets them at load. */
int Scheduler::set_draft_depth0(int v) {
    std::lock_guard<std::mutex> lk(mu_);
    if (v == 1 && !draft_.adaptive())
        RAD_WARN("draft depth 0 refused: it acts only under the adaptive window "
                 "(--draft-window adaptive)");
    else
        draft_.set_depth0(v == 1);
    return draft_.depth0() ? 1 : 0;
}

int Scheduler::set_draft_probe(int v) {
    std::lock_guard<std::mutex> lk(mu_);
    if (v >= 2 && v <= 4096) draft_.set_probe_every(v);
    return draft_.probe_every();
}

int Scheduler::set_draft_hybrid(int v) {
    std::lock_guard<std::mutex> lk(mu_);
    if (v == 1 && !draft_head_)
        RAD_WARN("draft hybrid refused: this deployment has no draft head that drafts chains");
    else
        hybrid_ = v == 1;
    return hybrid_ ? 1 : 0;
}

int Scheduler::set_draft_hybrid_match(int v) {
    std::lock_guard<std::mutex> lk(mu_);
    if (v >= 1 && v <= 256) hybrid_match_ = v;
    return hybrid_match_;
}

int Scheduler::init(Program& prog, const Config& cfg, IKVManager* kv, IPrefixCache* pc,
                    const std::vector<BatchBuilder::RankIO>& ranks, const ChunkGeometry* geo) {
    if (!kv || !pc) return RAD_E_INVAL;
    prog_ = &prog;
    cfg_ = cfg;
    kv_ = kv;
    pc_ = pc;
    /* THE STEP RECORD EXISTS ONLY FOR --diagnose. Sized here, once, and never on the serving
     * path: 64 Ki steps is minutes of decode at any step rate this engine reaches and 2.5 MiB, and
     * a record a step is work a serving process has no reader for. A reader that falls further
     * behind is told how many it lost, not handed the wrong ones. The recorder is chosen here so
     * the step path calls one instead of testing the mode on every step. */
    if (cfg_.diagnose_mode()) {
        step_ring_.reset(1u << 16);
        record_step_ = &Scheduler::record_step;
    }

    /* The engine resolves the geometry once, because the prefix cache needs its checkpoint
     * interval first; a caller without one (tests) resolves its own from prog and cfg. Both
     * must use the resolved interval, never the raw flag, so chunks split in one place. */
    if (geo) geo_ = *geo;
    else RAD_TRY(chunk_geometry_resolve(prog, cfg, &geo_));

    /* A verify of more rows than an anchor-form state keeps replay records for is not served:
     * the recurrent kernel leaves such a sequence's state and output unwritten. Every chain draft
     * is cut to fit (the step's window, below), and the cut is said once here. */
    verify_rows_ = RAD_SCHED_MAX_SPEC + 1;
    for (const OpInfo& o : prog.ops) {
        if (o.optional_declined || o.lora_declined) continue;
        const char* form = o.base.get_s("state_form");
        if (!form || std::strcmp(form, "anchor") != 0) continue;
        if (o.op.rfind("gdn_", 0) == 0) {
            long long hk = 0, hv = 0;
            if (!o.base.get_i("head_k", &hk) || !o.base.get_i("head_v", &hv)) continue;
            const int64_t tmax = rad_gdn_anchor_tmax(hk, hv);
            if (tmax > 0 && tmax < verify_rows_) verify_rows_ = (int)tmax;
        } else if (o.op == "gdp_update" || o.op == "nemo_gdp_update_rsplit") {
            long long hk = 0, hv = 0, nh = 0, heads = 0;
            if (!o.base.get_i("head_k", &hk) || !o.base.get_i("head_v", &hv) ||
                !o.base.get_i("householder", &nh) || nh <= 0)
                continue;
            const int64_t rlen = 1 + nh * (hk + hv + 1);
            const int64_t rec_max = rlen > 0 ? (hv * hk) / rlen : 0;
            if (rec_max <= 0) continue;
            int64_t fac_copies = 1;
            if (o.op == "gdp_update") {
                o.base.get_i("heads", &heads);
                for (size_t gi = 0; gi < prog.kv_groups.size(); ++gi) {
                    const auto& ginfo = prog.kv_groups[gi];
                    const auto& d = ginfo.decl;
                    if (d.kind != RAD_KV_LINEAR) continue;
                    if (!o.weights.empty() && !ginfo.layers.empty()) {
                        bool layer_hit = false;
                        for (rad_weight wh : o.weights) {
                            if (wh > 0 && (size_t)wh < prog.weights.size()) {
                                const int32_t wl = prog.weights[(size_t)wh].decl.group.layer;
                                if (wl >= 0 && std::find(ginfo.layers.begin(), ginfo.layers.end(),
                                                         wl) != ginfo.layers.end()) {
                                    layer_hit = true;
                                    break;
                                }
                            }
                        }
                        if (!layer_hit) continue;
                    }
                    if (d.state_dim[0] == hv && d.state_dim[1] == hk &&
                        (heads <= 0 || d.n_head_kv == heads)) {
                        const int64_t w = kv ? kv->state_index_width((int32_t)gi) : 0;
                        fac_copies = (w >= 7) ? 2 : 1;
                        break;
                    }
                }
            }
            const int64_t tmax = fac_copies * rec_max;
            if (tmax > 0 && tmax < verify_rows_) verify_rows_ = (int)tmax;
        }
    }
    const int req_spec = std::max(cfg_.n_spec, cfg_.draft_suffix ? cfg_.draft_suffix_max : 0);
    if (req_spec + 1 > verify_rows_)
        RAD_WARN("speculation: a linear-attention anchor state keeps replay records for %d "
                 "verified row(s) a sequence, so a step verifies at most %d draft(s); the "
                 "window of %d (--num-speculative-tokens, --draft-suffix-max) is cut to that",
                 verify_rows_, verify_rows_ - 1, req_spec);

    kvgeom_ = KVGeom::of(prog.kv_groups);
    for (size_t i = 0; i < kvgeom_.g.size(); ++i) {
        const int64_t w = kv->state_index_width((int32_t)i);
        if (w > 0) kvgeom_.g[i].sidx_width = w;
    }
    has_linear_state_ = false;
    for (const auto& g : kvgeom_.g) if (!g.paged) has_linear_state_ = true;
    has_page_indexed_kv_writer_ = false;
    for (const OpInfo& op : prog.ops) {
        if (op.op == "qsa_work" || op.op == "qsa_block_key" || op.op == "entry_store") {
            has_page_indexed_kv_writer_ = true;
            break;
        }
    }
    if (cfg_.prefix_cache && pc_)
        pc_->set_preserve_tail_attn(has_linear_state_ && geo_.checkpoints() && !geo_.exact &&
                                    !has_page_indexed_kv_writer_);

    /* R-SWA: which groups carry runtime per-sequence windows, and the W they arm a sequence
     * with. Empty unless the engine declared one (KVManager::declare_runtime_window), so a model
     * with a fixed window (gemma4) takes none of the runtime-window paths. */
    rswa_windows_.clear();
    for (size_t i = 1; i < kvgeom_.g.size(); ++i) {
        const int64_t w = kv->runtime_window_tokens((int32_t)i);
        if (w > 0) rswa_windows_.push_back({(int32_t)i, w});
    }
    if (!rswa_windows_.empty())
        RAD_INFO("R-SWA: %zu KV group(s) with a runtime window; a sequence keeps its prompt as the "
                 "reference and decodes into a ring of %lld token(s) after it, and is excluded from "
                 "the prefix cache, checkpoints and speculation",
                 rswa_windows_.size(), (long long)rswa_windows_[0].tokens);

    /* A hit can leave a drafter's own cache short only where a paged group is neither
     * prefix-cached nor carried by the window snapshot a hit resumes from (scheduler.h,
     * hit_holes_draft_). With the cache off cached_groups() is empty and this is true, which
     * costs nothing: no hits are taken, and every first block pass is at ctx_len 0. */
    {
        /* Paged as the cache counts it (KVGroupPlan::paged(), via block_tokens()), not kvgeom_'s
         * `paged` flag, which is also true for an empty placeholder group and would pin this
         * predicate true. */
        size_t n_paged = 0, n_snap = 0;
        for (size_t i = 0; i < kvgeom_.g.size(); ++i) {
            if (kv->block_tokens((int32_t)i) <= 0) continue;
            ++n_paged;
            const auto& cg = pc->cached_groups();
            /* Snapshots are taken only on a checkpoint grid (ChunkGeometry::checkpoints()), the
             * window's alone or beside linear state; without one no window rides in a slot. */
            if (cfg.prefix_cache && geo_.checkpoints() && kv->window_snapshot((int32_t)i) &&
                std::find(cg.begin(), cg.end(), (int32_t)i) == cg.end())
                ++n_snap;
        }
        hit_holes_draft_ = pc->cached_groups().size() + n_snap < n_paged;
        RAD_INFO("draft floor: %zu paged group(s), %zu prefix-cached, %zu in the window snapshot "
                 "-> a hit %s", n_paged, pc->cached_groups().size(), n_snap,
                 hit_holes_draft_ ? "leaves a hole in a drafter's own KV" : "leaves no hole");
    }
    /* The trunk's share: a paged group a trunk layer reads (a bound layer below the trunk's layer
     * count; a drafter borrows from base_layer up) that the cache does not index. Recomputing the
     * tail cannot repair that hole; see scheduler.h. A windowed group is restored by a hit that
     * resumes at a window snapshot (a checkpoint slot carries the trunk's window, with or without
     * linear state beside it); any other such group refuses every hit. */
    hit_holes_trunk_ = false;
    hit_needs_window_ = false;
    for (size_t i = 0; i < prog.kv_groups.size(); ++i) {
        if (kv->block_tokens((int32_t)i) <= 0) continue;
        bool trunk = false;
        for (int l : prog.kv_groups[i].layers) if (l < prog.meta.n_layers) { trunk = true; break; }
        if (!trunk) continue;
        const std::vector<int32_t>& cg = pc->cached_groups();
        if (std::find(cg.begin(), cg.end(), (int32_t)i) != cg.end()) continue;
        if (prog.kv_groups[i].decl.kind == RAD_KV_WINDOW) hit_needs_window_ = true;
        else hit_holes_trunk_ = true;
    }
    if (hit_holes_trunk_ && cfg.prefix_cache)
        RAD_INFO("prefix cache: a trunk layer's paged group is neither prefix-cached nor carried "
                 "by a checkpoint slot -- a hit re-prefills");
    else if (hit_needs_window_ && cfg.prefix_cache)
        RAD_INFO("prefix cache: a trunk layer's windowed group is not prefix-cached -- a hit "
                 "resumes from a window snapshot (a checkpoint slot)");
    if (cfg.prefill_interleave > 0)
        RAD_INFO("scheduler: --prefill-interleave %lld: after a prefill chunk that leaves its "
                 "prompt unfinished while other sequences decode, the next %lld steps carry "
                 "decode rows only and admit nothing", (long long)cfg.prefill_interleave,
                 (long long)cfg.prefill_interleave);
    else if (cfg.prefill_interleave < 0)
        RAD_INFO("scheduler: --prefill-interleave auto: after a prefill chunk that leaves its "
                 "prompt unfinished while other sequences decode, decode-only steps follow for up "
                 "to %.2f of the chunk step's measured time (at most %lld steps)",
                 cfg.prefill_interleave_share, (long long)kInterleaveAutoMax);
    mixed_target_.reset();
    m_.mixed_step_target_prefill_cap = 0;
    if (cfg.mixed_step_target_ms > 0) {
        const int64_t Q = std::max<int64_t>(geo_.quantum, 1);
        /* A mixed step never receives a span's wide lone-prefill budget. Validate the same
         * shared budget step() will use, or a spanned deployment can start even though no legal
         * prefill quantum fits beside a decoder. */
        const int64_t mixed_budget = geo_.shared_tok;
        const int64_t draft_rows = 1 + std::max<int64_t>(cfg.n_spec, 0);
        const int64_t mixed_floor = cfg.max_seqs > 1 ? Q + draft_rows : 0;
        if ((cfg.busy_prefill_chunk > 0 && cfg.busy_prefill_chunk < Q) ||
            (mixed_floor > 0 && mixed_budget < mixed_floor)) {
            RAD_ERR("--mixed-step-target-ms needs room for one legal prefill quantum and "
                    "the active decode rows: quantum=%lld, max_seqs=%lld, draft_rows=%lld, "
                    "mixed_step_budget=%lld, max_num_batched_tokens=%lld, busy_prefill_chunk=%lld",
                    (long long)Q, (long long)cfg.max_seqs, (long long)draft_rows,
                    (long long)mixed_budget,
                    (long long)cfg.max_tok, (long long)cfg.busy_prefill_chunk);
            return RAD_E_INVAL;
        }
        const int64_t max_prefill_quanta = mixed_budget > draft_rows
            ? (mixed_budget - draft_rows) / Q : 0;
        if (cfg.max_seqs > 1 && cfg.max_seqs - 1 > max_prefill_quanta)
            RAD_WARN("--mixed-step-target-ms: this batch budget can carry at most %lld legal "
                     "prefill quantum(s) beside a speculative decode row; with more simultaneous "
                     "prefills, priority and arrival order continue across later steps",
                     (long long)max_prefill_quanta);
        mixed_target_.seed(std::max<int64_t>(Q, geo_.shared_tok / 4), Q, geo_.shared_tok);
        m_.mixed_step_target_prefill_cap = mixed_target_.cap();
        RAD_INFO("scheduler: --mixed-step-target-ms %lld: completed mixed steps teach an adaptive "
                 "aggregate prefill-row cap; while another sequence decodes the cap starts at "
                 "%lld rows and aims for a full mixed-step duration near %lld ms (a soft target)",
                 (long long)cfg.mixed_step_target_ms, (long long)mixed_target_.cap(),
                 (long long)cfg.mixed_step_target_ms);
    }
    interleave_left_ = 0;
    ema_chunk_s_ = 0.0;
    ema_decode_s_ = 0.0;
    held_prefill_ = 0;
    mixed_target_active_ = false;
    mixed_target_prefill_planned_ = 0;
    mixed_target_prefill_continues_ = false;
    draft_refill_ = 0;
    draft_local_window_ = 0;
    if (cfg.n_spec > 0 && prog.drafter.kind == RAD_DRAFT_BLOCK && prog.drafter.window == 0) {
        /* A drafter whose scheduler-staged window is 0 (its full layer reads every position) can
         * still keep some layers in a window group of its own (the split cache): that group is not
         * prefix-cached, so a hit leaves a hole there and only there. The span that must be
         * recomputed is the widest such group's window. */
        for (const KVGroupInfo& g : prog.kv_groups)
            if (g.drafter && g.decl.kind == RAD_KV_WINDOW && g.decl.window > draft_local_window_)
                draft_local_window_ = g.decl.window;
    }
    if (cfg.n_spec > 0 && prog.drafter.kind == RAD_DRAFT_BLOCK &&
        (prog.drafter.window > 0 || draft_local_window_ > 0) && hit_holes_draft_) {
        draft_refill_ = prog.drafter.window > 0 ? (int64_t)prog.drafter.window : draft_local_window_;
        RAD_INFO("draft refill: a prefix hit ends %lld tokens before the prompt's end, so the "
                 "drafter's window is recomputed (--checkpoint-draft-window carries the window in the "
                 "checkpoint slots instead)", (long long)draft_refill_);
    }
    if (pc) pc->set_drafter_floor(draft_refill_);

    /* A tree drafter (rad_drafter_tree): every trunk step verifies its proposals as trees. */
    tree_ = cfg.n_spec > 0 && prog.drafter.kind == RAD_DRAFT_BLOCK && prog.drafter_tree;
    serial_shared_    = cfg.n_spec > 0 && prog.drafter.kind == RAD_DRAFT_SERIAL &&
                        prog.drafter_shared_kv;
    serial_rot_shift_ = serial_shared_ ? prog.drafter_pos_offset : 0;
    if (serial_shared_)
        RAD_INFO("serial drafter: reads the trunk's cache and keeps none -- no history pass, one "
                 "row a drafting sequence, every round at the committed position%s",
                 serial_rot_shift_ ? " (rotated one past it)" : "");

    DraftController::Params dp;
    dp.max_depth = cfg.n_spec;
    dp.head_depth = cfg.n_spec_head > 0 && cfg.n_spec_head < cfg.n_spec ? cfg.n_spec_head : 0;
    /* The adaptive window (draft.h) prices a draft by the measured cost of the step it adds to.
     * A block drafter proposes its block in one pass, but each verified draft is still a verify
     * row, which is not free on a MoE that reads each row's routed experts. So it takes the same
     * policy with fixed rounds: each sequence verifies the first min(D, its stop) of the block.
     * Prompt lookup as the only drafter runs no pass either, and takes the policy the same way:
     * its drafts feed each sequence's estimate and its proposal is cut to the sequence's window.
     * As a fallback beside a head it keeps the step's window and stays out of the head's
     * estimate. The outcome is logged either way. */
    lookup_adapt_ = false;
    /* The verify-path harness (scheduler.h): --debug-draft-oracle names a file of token ids,
     * whitespace or comma separated, a plain greedy run's continuation of the one prompt the test
     * sends; kDebugMiss of the drafts are corrupted. The text must stay the plain run's whatever is
     * accepted. */
    debug_oracle_.clear();
    if (const char* f = cfg.debug_draft_oracle.c_str(); *f && cfg.n_spec > 0) {
        if (FILE* fp = std::fopen(f, "r")) {
            std::string text;
            char buf[4096];
            for (size_t k; (k = std::fread(buf, 1, sizeof buf, fp)) > 0;) text.append(buf, k);
            std::fclose(fp);
            for (char& ch : text)
                if ((ch < '0' || ch > '9') && ch != '-') ch = ' ';
            const char* q = text.c_str();
            for (char* e = nullptr;; q = e) {
                const long long v = std::strtoll(q, &e, 10);
                if (e == q) break;
                if (v >= 0 && v < prog.meta.n_vocab) debug_oracle_.push_back((int32_t)v);
            }
        }
        RAD_WARN("--debug-draft-oracle: prompt lookup proposes from %zu fixed ids in %s, "
                 "%.0f%% of drafts corrupted -- a verify-path test, not a drafter",
                 debug_oracle_.size(), f, 100.0 * kDebugMiss);
    }
    draft_gate_off_ = false;
    if (cfg.draft_max_lanes > 0) {
        if (prog.drafter.kind != RAD_DRAFT_BLOCK || prog.drafter.depth <= 0 || cfg.n_spec <= 0)
            RAD_WARN("--draft-max-lanes %lld: this deployment runs no block drafter, so there is "
                     "nothing to gate (ignored)", (long long)cfg.draft_max_lanes);
        else if (cfg.draft_max_lanes >= cfg.max_seqs)
            RAD_WARN("--draft-max-lanes %lld is not below --max-num-seqs %lld, so the drafter is "
                     "never gated", (long long)cfg.draft_max_lanes, (long long)cfg.max_seqs);
        else
            RAD_INFO("--draft-max-lanes %lld: the block drafter drafts while at most %lld sequences "
                     "decode; above that every sequence takes the plain target step and the drafter "
                     "only runs its context pass (steps gated off: radiance:draft_gated_steps_total)",
                     (long long)cfg.draft_max_lanes, (long long)cfg.draft_max_lanes);
    }
    acc_flips_ = 0;
    gate_flips_ = 0;
    ckpt_skip_.clear();
    if (cfg.draft_min_accept > 0) {
        if (prog.drafter.kind != RAD_DRAFT_BLOCK || prog.drafter.depth <= 0 || cfg.n_spec <= 0)
            RAD_WARN("--draft-min-accept %.2f: this deployment runs no block drafter, so there is "
                     "nothing to gate (ignored)", cfg.draft_min_accept);
        else {
            RAD_INFO("--draft-min-accept %.2f: the block drafter stops for a sequence whose smoothed "
                     "tokens per verify step (after %d verifies) is below %.2f, resumes at %.2f, and "
                     "proposes one block after %lld generated tokens while stopped (doubling after each "
                     "failed probe, up to %lld; steps skipped: radiance:draft_acc_gated_steps_total)",
                     cfg.draft_min_accept, (int)kAccWarm, cfg.draft_min_accept,
                     cfg.draft_min_accept + kAccBand, (long long)kAccProbeFirst,
                     (long long)kAccProbeMax);
            if (cfg.draft_min_accept + kAccBand > 1.0 + (double)cfg.n_spec)
                RAD_WARN("--draft-min-accept %.2f: a verify carries at most %d tokens, below the %.2f "
                         "needed to resume; a stopped sequence would stay stopped",
                         cfg.draft_min_accept, 1 + cfg.n_spec, cfg.draft_min_accept + kAccBand);
        }
    }
    /* One block for an operator: a block drafter's own KV groups and the policy gating it, so a
     * drafter that silently sits out (hit cap, lane gate, acceptance gate) is attributable. Log
     * only; nothing here is read back. */
    if (cfg.n_spec > 0 && prog.drafter.kind == RAD_DRAFT_BLOCK) {
        std::string groups;
        for (size_t i = 0; i < prog.kv_groups.size(); ++i) {
            const KVGroupInfo& g = prog.kv_groups[i];
            if (!g.drafter) continue;
            const char* kind = g.decl.kind == RAD_KV_FULL ? "full" : g.decl.kind == RAD_KV_WINDOW ? "window"
                             : g.decl.kind == RAD_KV_LINEAR ? "linear" : g.decl.kind == RAD_KV_CONV ? "conv"
                             : "ring";
            char buf[256];
            std::snprintf(buf, sizeof buf, "\n    %s: %s, window %lld, %lld block(s), %lld byte(s)",
                          g.name.c_str(), kind, (long long)g.decl.window,
                          (long long)kv->total_blocks((int32_t)i), (long long)kv->pool_bytes((int32_t)i));
            groups += buf;
        }
        if (!groups.empty()) {
            std::string cap = "no hit cap for the drafter";
            if (!cfg.prefix_cache)
                cap = "no hit cap (prefix cache off, no hits are taken)";
            else if (draft_refill_ > 0)
                cap = "a prefix hit ends " + std::to_string((long long)draft_refill_) +
                      " tokens before the prompt's end so the drafter's window is recomputed "
                      "(radiance:draft_refill_tokens_total), " +
                      std::string(prog.drafter.window > 0 ? "drafter window " : "local window ") +
                      std::to_string((long long)(prog.drafter.window > 0 ? (int64_t)prog.drafter.window
                                                                        : draft_local_window_));
            RAD_INFO("draft policy: block drafter depth %d, draft-max-lanes %lld, draft-min-accept %.2f; "
                     "prefix cache %s, hit_holes_draft %s: %s\ndrafter KV groups:%s",
                     cfg.n_spec, (long long)cfg.draft_max_lanes, cfg.draft_min_accept,
                     cfg.prefix_cache ? "on" : "off", hit_holes_draft_ ? "yes" : "no",
                     cap.c_str(), groups.c_str());
        }
    }
    if (cfg.draft_window == DraftWindow::Adaptive) {
        const RadDrafterDecl& dd = prog.drafter;
        if (cfg.n_spec <= 0)
            RAD_WARN("--draft-window adaptive: this deployment does not speculate "
                     "(--num-speculative-tokens %d), so there is no window to adapt", cfg.n_spec);
        else if (cfg.grammar_jump_only) {
            RAD_INFO("--draft-window adaptive: ignored in grammar-jump-only mode (forced tokens "
                     "do not use an adaptive speculative head)");
        } else if ((dd.kind != RAD_DRAFT_SERIAL && dd.kind != RAD_DRAFT_BLOCK) || dd.depth <= 0) {
            dp.adapt = true;
            lookup_adapt_ = true;
            RAD_INFO("--draft-window adaptive with prompt lookup only: each sequence verifies its "
                     "lookup's first min(D, its stop) drafts, %d at most, priced like a head's",
                     cfg.n_spec);
        } else {
            dp.adapt = true;
            if (dd.kind == RAD_DRAFT_BLOCK)
                RAD_INFO("--draft-window adaptive with a block drafter: the block of %d is "
                         "proposed whole, and each sequence verifies the first min(D, its stop) "
                         "of it", dd.depth);
        }
    }
    /* Depth 0, its probes and the hybrid (draft.h; hybrid_ in scheduler.h): --draft-depth0,
     * --draft-probe, --draft-probe-backoff, --draft-hybrid and --draft-hybrid-match, each off
     * (the plain adaptive window) by default. */
    draft_head_ = cfg.n_spec > 0 && (prog.drafter.kind == RAD_DRAFT_SERIAL ||
                                     prog.drafter.kind == RAD_DRAFT_BLOCK) &&
                  prog.drafter.depth > 0 && !tree_;
    {
        dp.depth0 = cfg.draft_depth0;
        dp.probe_every = std::clamp(cfg.draft_probe, 2, 4096);
        dp.backoff = std::clamp(cfg.draft_probe_backoff, 0, DraftController::kBackoffMax);
        hybrid_ = cfg.draft_hybrid;
        hybrid_match_ = std::clamp(cfg.draft_hybrid_match, 1, 256);
        if (dp.depth0 && !dp.adapt)
            RAD_WARN("--draft-depth0 on: depth 0 acts only under the adaptive window, which is off "
                     "(--draft-window)");
        if (dp.depth0 && dp.adapt)
            RAD_INFO("--draft-depth0 on: the adaptive window may choose depth 0 (the plain step), "
                     "probing the drafting depth every %d cycles there (back-off: %d doubling(s))",
                     dp.probe_every, dp.backoff);
        if (hybrid_ && !draft_head_) {
            RAD_WARN("--draft-hybrid on: this deployment has no draft head that drafts chains%s; off",
                     tree_ ? " (a tree head is verified only ahead)" : "");
            hybrid_ = false;
        }
        if (hybrid_)
            RAD_INFO("--draft-hybrid on: a sequence whose prompt lookup matches %d or more tokens back "
                     "verifies the lookup's proposal instead of the head's, and its next step is "
                     "planned after the commit", hybrid_match_);
        hybrid_lookup_ = hybrid_head_ = hybrid_unahead_ = 0;
    }
    RAD_TRY(draft_.configure(dp));
    /* Prompt lookup as the deployment's only drafter verifies a proposal only when it pays
     * (lookup.h). Not configurable: the one deployment property it needs, the cost of a verify
     * row, is measured. */
    {
        const RadDrafterDecl& dd = prog.drafter;
        const bool head =
            (dd.kind == RAD_DRAFT_SERIAL || dd.kind == RAD_DRAFT_BLOCK) && dd.depth > 0;
        lookup_gate_on_ = cfg.n_spec > 0 && !head && !cfg.grammar_jump_only;
        lookup_.configure(lookup_gate_on_ ? cfg.n_spec : 0);
        if (lookup_gate_on_)
            RAD_INFO("prompt lookup: a proposal is verified when its sequence's record says it "
                     "pays for its verify rows at the measured step cost; one held back is still "
                     "scored against the text that follows");
    }
    draft_est_.clear();
    draft_est_.reserve((size_t)cfg.max_seqs);

    RAD_TRY(builder_.init(prog, cfg, geo_, kvgeom_, ranks));
    /* The builder's bound, not a second derivation: the block tables were sized for it. */
    ctx_limit_ = builder_.max_ctx();
    /* The pool's own bound on one sequence, searched once (can_ever_fit is monotonic in the
     * length): add_locked refuses a prompt past it. */
    pool_tokens_ = -1;
    pool_refusal_.clear();
    if (const int64_t top = ctx_limit_ > 0 ? ctx_limit_ : ((int64_t)1 << 40);
        !kv->can_ever_fit(top)) {
        int64_t lo = 0, hi = top;
        if (!kv->can_ever_fit(0)) hi = 0;
        while (hi - lo > 1) {
            const int64_t mid = lo + (hi - lo) / 2;
            if (kv->can_ever_fit(mid)) lo = mid; else hi = mid;
        }
        pool_tokens_ = hi == 0 ? 0 : lo;
        /* Worded for clients that compact a conversation on a context overflow by its message. */
        pool_refusal_ = fmt("This model's maximum context length is %lld tokens, all the KV cache "
                            "holds for one sequence: the prompt exceeds the available context "
                            "size; shorten it or give the cache more room",
                            (long long)pool_tokens_);
    }
    n_deferred_ = 0;
    n_restoring_ = 0;
    closed_ = false;
    closed_status_ = RAD_E_STATE;

    /* Everything the step path touches is reserved here, so a step never calls the allocator. */
    plan_.e.reserve((size_t)cfg.max_seqs);
    part_.reserve((size_t)cfg.max_seqs);
    took_.reserve((size_t)cfg.max_seqs);
    admitted_slots_.reserve((size_t)cfg.max_seqs);
    const int64_t win_reserve = std::max(cfg.cache_aware_window, cfg.lpm_sibling_window);
    if (win_reserve > 0) {
        cache_win_.reserve((size_t)win_reserve);
        cache_win_pos_.reserve((size_t)win_reserve);
    }
    if (cfg.lpm_sibling_window > 1) {
        lpm_leaders_.reserve((size_t)std::max<int64_t>(cfg.max_seqs * 2, 64));
    }
    cache_live_used_.assign(kvgeom_.g.size(), 0);
    running_.reserve((size_t)cfg.max_seqs);
    waiting_.reserve((size_t)cfg.max_seqs * 4 + 64);
    free_slots_.reserve((size_t)cfg.max_seqs);
    free_cards_.resize((size_t)cfg.max_seqs);
    for (int64_t c = 0; c < cfg.max_seqs; ++c)
        free_cards_[(size_t)c] = (int32_t)(cfg.max_seqs - 1 - c);   /* 0 is taken first */
    reqs_.reserve((size_t)cfg.max_seqs);
    completed_.reserve((size_t)cfg.max_seqs);
    committed_.reserve((size_t)cfg.max_seqs);
    by_id_.reserve((size_t)cfg.max_seqs * 2);
    max_in_flight_.store(cfg.max_seqs, std::memory_order_relaxed);
    hit_blocks_.resize(prog.kv_groups.size());
    for (auto& v : hit_blocks_) v.reserve(64);
    spec_est_.reset();
    spec_slots_.clear();
    spec_cands_.clear();
    spec_alloc_.clear();
    spec_pruned_.clear();
    spec_marg_.clear();
    if (cfg.spec_verify_budget > 0 || cfg.spec_online_estimator) {
        const size_t cap_seqs = (size_t)std::max<int64_t>(1, cfg.max_seqs);
        spec_slots_.reserve(cap_seqs);
        spec_cands_.reserve(cap_seqs);
        spec_alloc_.resize(cap_seqs, 0);
        spec_pruned_.resize(cap_seqs, 0);
        spec_marg_.resize(cap_seqs * (size_t)RAD_SCHED_MAX_SPEC, 0.0);
        if (cfg.spec_verify_budget > 0)
            RAD_INFO("--spec-verify-budget %d: capping total decode verify rows sum(1 + k_i) <= %d "
                     "(pure decode k = 0 when concurrency >= %d; lossless)",
                     cfg.spec_verify_budget, cfg.spec_verify_budget, cfg.spec_verify_budget);
        if (cfg.spec_online_estimator)
            RAD_INFO("--spec-online-estimator on: penalized-MLE online q_max acceptance estimator "
                     "with conservative LCB (lossless)");
    }
    if (cfg_.lpm_sibling_window > 1 && !lpm_sibling_eligible()) {
        RAD_WARN("--lpm-sibling-window %lld requested, but sibling LPM admission is inactive "
                 "(requires prefix cache enabled, non-throughput policy, no runtime sliding "
                 "window, and prefix-cached or window-snapshotted trunk groups)",
                 (long long)cfg_.lpm_sibling_window);
    }
    return RAD_OK;
}

void Scheduler::fini() {
    clear_tps_pending();
    for (auto& s : reqs_)
        if (s && s->req && (s->running || s->pending_free)) kv_->free_sequence(s->req->id);
    builder_.fini();
    reqs_.clear();
    free_slots_.clear();
    free_cards_.clear();
    by_id_.clear();
    running_.clear();
    waiting_.clear();
    recent_done_.clear();
}

/* ------------------------------------------------------------------ arrival */
int Scheduler::add(std::unique_ptr<Request> r) {
    int rc;
    {
        std::lock_guard<std::mutex> lk(mu_);
        rc = add_locked(std::move(r));
    }
    wake();
    return rc;
}

/* One lock for all of them, so the step that admits the first finds them all waiting. Otherwise a
 * step could start between two adds and admit a timing-dependent subset, and the batch (and its
 * tie-level rounding) would vary between identical runs. */
void Scheduler::add_all(std::unique_ptr<Request>* rs, size_t n, int* rc) {
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (size_t i = 0; i < n; ++i) rc[i] = add_locked(std::move(rs[i]));
    }
    wake();
}

uint64_t Scheduler::wake_seq() {
    std::lock_guard<std::mutex> lk(wake_mu_);
    return wake_n_;
}

void Scheduler::wait_idle(uint64_t seen, std::chrono::microseconds max) {
    std::unique_lock<std::mutex> lk(wake_mu_);
    wake_cv_.wait_for(lk, max, [&] { return wake_n_ != seen; });
}

int Scheduler::set_max_in_flight(int64_t n) {
    if (n < 1 || n > cfg_.max_seqs) return RAD_E_INVAL;
    max_in_flight_.store(n, std::memory_order_release);
    wake();
    return RAD_OK;
}

void Scheduler::wake() {
    {
        std::lock_guard<std::mutex> lk(wake_mu_);
        ++wake_n_;
    }
    wake_cv_.notify_all();
}

int Scheduler::add_locked(std::unique_ptr<Request> r) {
    if (!r) return RAD_E_INVAL;
    if (r->prompt.empty()) return RAD_E_INVAL;
    if (by_id_.count(r->id)) return RAD_E_DUPLICATE;
    /* An embedding input runs in one step or not at all (Request::embed); one longer than a step
     * could never be admitted. */
    if (r->embed && (int64_t)r->prompt.size() > cfg_.max_tok) return RAD_E_INVAL;
    /* The words a request hands the plugin are bounded by the plugin's declaration. The batch
     * stage refuses a sequence past it, and a refused build restages the step forever -- an
     * over-cap request admitted here would stall every queue behind it. The server-side route
     * caps its own words; this is the promise no future route can miss. */
    if (!r->plugin_words.empty() &&
        (int64_t)r->plugin_words.size() > builder_.plugin_words_cap())
        return RAD_E_INVAL;
    /* Every prompt id, tokenised or client-supplied, names a real vocabulary row: an id past the
     * embedding table is refused at admission, never staged into a pass. Raw id arrays reach here
     * straight from the request body, and an op failing mid-step is a device fault (spec §17) --
     * the whole engine would die for one bad number. Same bound as the scored-prompt check below.
     */
    for (int32_t t : r->prompt)
        if (t < 0 || t >= prog_->meta.n_vocab) {
            RAD_WARN("request %llu refused: prompt token id %d is outside the vocabulary [0, %lld)",
                     (unsigned long long)r->id, t, (long long)prog_->meta.n_vocab);
            return RAD_E_INVAL;
        }
    /* Nor could a prompt the KV pool cannot hold even alone: admission takes only what the pool
     * holds, so it would wait at the head of the queue, and everything behind it, forever. The
     * prompt is the least a request needs: its first token comes from the prefill's last row.
     * RAD_E_FULL with the sink failed here, so the caller answers it as a context overflow. */
    if (!kv_->can_ever_fit((int64_t)r->prompt.size())) {
        RAD_WARN("request %llu refused: its %zu-token prompt is longer than the KV cache can hold "
                 "for one sequence (%lld tokens)", (unsigned long long)r->id, r->prompt.size(),
                 (long long)pool_tokens_);
        server::sink_fail(r->sink, RAD_E_FULL,
                          pool_refusal_.empty() ? "the prompt is longer than the KV cache can "
                                                  "hold for one sequence"
                                                : pool_refusal_.c_str());
        return RAD_E_FULL;
    }
    /* A scored prompt names real vocabulary rows and needs one step's decision; drafts would be
     * proposed for a continuation nobody reads.
     *
     * The candidate COUNT is capped as well as their values: a scored step stages the union of
     * every staged request's candidate list as hidden and table rows in one pinned host buffer,
     * so the lists are that buffer's size and must not be a client's choice. d1's questions name
     * their prompt's written answers -- a few dozen at most -- so the cap leaves every real
     * decision request far under it and refuses only the pathological. A step whose union still
     * outgrows the pinned pool survives: Engine::stage_scored_rows cancels the scored requests
     * rather than the engine. */
    static const size_t kMaxScoredCandidates = 4096;
    if (r->token_scores) {
        if (r->embed || r->token_scores->tokens.empty()) return RAD_E_INVAL;
        if (r->token_scores->tokens.size() > kMaxScoredCandidates) {
            RAD_WARN("request %llu refused: %zu scored candidate ids, over the cap of %zu",
                     (unsigned long long)r->id, r->token_scores->tokens.size(),
                     kMaxScoredCandidates);
            return RAD_E_INVAL;
        }
        for (int32_t t : r->token_scores->tokens)
            if (t < 0 || t >= prog_->meta.n_vocab) return RAD_E_INVAL;
        r->may_speculate = false;
    }
#ifdef RAD_OMNI_ONLY
    /* Fail closed when a client explicitly requests coproc=true on an unsupported server or
     * incompatible request mode (embed, disaggregated prefill, grammar, logprobs, scored). */
    if (r->coproc_req_explicit && r->coproc_enable) {
        if (!coproc_rt_ || !coproc_rt_->enabled() || !coproc_decode_fn_ || !coproc_encode_fn_) {
            RAD_WARN("request %llu refused: coproc=true requested but --coproc is not enabled",
                     (unsigned long long)r->id);
            return RAD_E_UNSUPPORTED;
        }
        if (r->embed || r->parcel_out || !r->sp.grammar.empty() ||
            r->token_scores || r->sp.n_probs >= 0) {
            RAD_WARN("request %llu refused: coproc=true is incompatible with embed/parcel/grammar/logprobs/scored",
                     (unsigned long long)r->id);
            return RAD_E_INVAL;
        }
        for (const auto& t : r->coproc_tags) {
            if (!coproc_rt_->has_tag(t)) {
                RAD_WARN("request %llu refused: requested coproc tag '%s' is not enabled on this model",
                         (unsigned long long)r->id, t.c_str());
                return RAD_E_INVAL;
            }
        }
    }
#else
    if (r->coproc_req_explicit && r->coproc_enable) {
        return RAD_E_UNSUPPORTED;
    }
#endif
    /* With control-vector slots a projected request names its block of the table and holds it. One
     * without both would be hashed into the stock model's prefix cache and read whatever block
     * its offset names, so it is refused here whichever route built it. */
    {
        const int64_t n_slots = cfg_.control_vector_slots;
        const int64_t n_hc = model_hc_streams(prog_->meta);
        const int64_t block = prog_->meta.n_layers * prog_->meta.n_embd * n_hc;
        const bool slotted = n_slots > 0 && r->sp.use_control_vector;
        const int64_t off = r->cvec_offset;
        const int64_t off2 = r->cvec_offset2;
        const int64_t off3 = r->cvec_offset3;
        const bool bad1 =
            slotted ? (!r->cvec_hold || r->cvec_salt == 0 || block <= 0 || off < 0 ||
                       off % block != 0 || off / block >= n_slots)
                    : (off != 0 || (!r->sp.use_control_vector && r->cvec_add));
        const bool bad2 =
            r->cvec_on2
                ? (!slotted || !r->cvec_hold2 || r->cvec_salt == 0 || block <= 0 || off2 < 0 ||
                   off2 % block != 0 || off2 / block >= n_slots)
                : (off2 != 0 || r->cvec_add2 || r->cvec_hold2 != nullptr);
        const bool bad3 =
            r->cvec_on3
                ? (!slotted || !r->cvec_on2 || !r->cvec_hold3 || r->cvec_salt == 0 || block <= 0 ||
                   off3 < 0 || off3 % block != 0 || off3 / block >= n_slots)
                : (off3 != 0 || r->cvec_add3 || r->cvec_hold3 != nullptr);
        if (bad1 || bad2 || bad3) {
            RAD_ERR("request %llu refused: control-vector offset %lld/%lld/%lld does not name a "
                    "held slot",
                    (unsigned long long)r->id, (long long)off, (long long)off2, (long long)off3);
            return RAD_E_INVAL;
        }
    }
    /* The engine has stopped. Fail the sink, which is what the caller listens to, so it is not
     * left waiting on a step that never comes. */
    if (closed_) {
        RAD_WARN("request %llu refused: %s", (unsigned long long)r->id, closed_reason_);
        server::sink_fail(r->sink, closed_status_, closed_reason_);
        return RAD_E_STATE;
    }

    /* OMNI-ONLY: ensure internal/non-server requests inherit consistent (npack_req_mask,
     * npack_salt, npack_gen) before prefix-cache lookup or sibling pairing. */
    if (npack_rt_ && !r->npack_req_explicit) {
        npack_rt_->stamp_request_defaults(r.get());
    }

    int32_t slot;
    if (!free_slots_.empty()) { slot = free_slots_.back(); free_slots_.pop_back(); }
    else { slot = (int32_t)reqs_.size(); reqs_.emplace_back(); }
    if (!reqs_[(size_t)slot]) reqs_[(size_t)slot] = std::make_unique<SchedReq>();

    SchedReq& s = *reqs_[(size_t)slot];
    s.req = std::move(r);
    s.arrival = ++arrival_;
    s.arrived_us = mono_us();
    s.first_tok_us = 0;
    s.preempted_us = 0;
    /* A recycled slot keeps its struct, and the prefill figure is computed from admitted_us
     * whenever it is non-zero: left standing, it would date this request's first token to the
     * admission of whichever request held the slot before. The re-admission guard below needs
     * it zero for the same reason -- a stale stamp would read as an earlier admission. */
    s.admitted_us = 0;
    s.slot = slot;
    s.card = -1;
    s.running = false;
    s.drafter_reset();
    s.acc_ewma = 0.0;
    s.acc_n = 0;
    s.spec_off = false;
    s.probe_at = 0;
    s.probe_gap = kAccProbeFirst;
    s.probing = false;
    s.spec_acc_num = 0.0;
    s.spec_acc_den = 0.0;
    s.spec_budget_starve = 0;
    s.spec_est_skip = 0;
    s.spec_step_cap = -1;
    s.spec_step_want = 0;
    s.spec_est_pruned = false;
    s.spec_last_qmax_n = 0;
    /* A new request's text, so a new estimate. */
    s.adapt.depth = 0;
    s.adapt.held  = 0;
    s.look.started = false;
    s.sched_tokens = 0;
    s.entry = -1;
    s.entry_next = -1;
    s.pending_free = false;
    s.reap_pending = false;
    s.ckpt_src = -1;
    s.hit_attn = 0;
    s.hit_owed = false;
    s.hit_cut = SchedReq::HitCut::None;
    s.draft_refill_given_back = 0;
    s.restoring = false;
    s.attn_cached = 0;
    s.attn_cached_mask = 0;
    /* Slots are reused: a request that inherited `restore_waited` would never wait for a deferred
     * release and its restore would be cut. */
    s.restore_waited = false;
    s.restore_cut = false;
    s.cache_skips = 0;
    s.probe_gen = 0;
    s.probe_hit_cached = 0;
    s.lpm_head_hash = 0;
    s.lpm_head_align = 0;
    s.lpm_publish_at = 0;
    s.lpm_publish_max = 0;
    s.lpm_published_at = 0;
    s.lpm_defer_steps = 0;
    s.lpm_defer_step = 0;
    s.lpm_cached_leader_id = 0;
    s.lpm_cached_shared = 0;
    s.lpm_deferred = false;
    s.lpm_armed_ckpt = false;
    s.hit_msg_boundary = false;
#ifdef RAD_OMNI_ONLY
    s.coproc_parser.reset();
    s.coproc_waiting = false;
    s.coproc_hold_pipe = false;
    if (coproc_rt_ && coproc_rt_->enabled() && coproc_decode_fn_ && coproc_encode_fn_ &&
        !s.req->embed && !s.req->parcel_out && s.req->sp.grammar.empty() &&
        !s.req->token_scores && s.req->sp.n_probs < 0 &&
        (!s.req->coproc_req_explicit || s.req->coproc_enable)) {
        const bool start_think = prompt_starts_in_think(s.req->prompt);
        s.coproc_parser = coproc_rt_->make_parser(s.req->id, s.req->coproc_tenant, start_think,
                                                  s.req->coproc_tags);
    }
#endif
    s.req->state = ReqState::Waiting;

    /* The step path appends to `output`, so its capacity is settled here, on the arrival thread.
     * Bounded by the context's remaining room: reserving a caller's max_tokens as given could ask
     * for gigabytes. */
    int64_t out_cap = s.req->max_tokens > 0 ? (int64_t)s.req->max_tokens : 1;
    const int64_t ctx_room = ctx_limit_ - (int64_t)s.req->prompt.size();
    if (ctx_limit_ > 0 && out_cap > ctx_room) out_cap = ctx_room > 1 ? ctx_room : 1;
    s.req->output.reserve((size_t)out_cap + (size_t)RAD_SCHED_MAX_SPEC);

    by_id_[s.req->id] = slot;
    /* Enough headroom that a step preempting every running request does not grow the queue under
     * the lock. */
    if (waiting_.capacity() < waiting_.size() + (size_t)cfg_.max_seqs + 1)
        waiting_.reserve(waiting_.size() + (size_t)cfg_.max_seqs + 1);
    queue_insert(waiting_, slot);
    return RAD_OK;
}

Request* Scheduler::find(uint64_t id) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = by_id_.find(id);
    return it == by_id_.end() ? nullptr : reqs_[(size_t)it->second]->req.get();
}

bool Scheduler::running(uint64_t id) const {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = by_id_.find(id);
    if (it == by_id_.end()) return false;
    const SchedReq& s = *reqs_[(size_t)it->second];
    return s.req && s.req->state == ReqState::Running;
}

bool Scheduler::committed_seq(uint64_t seq, uint64_t* n_out, bool* live) const {
    std::lock_guard<std::mutex> lk(mu_);
    for (const CommittedSeq& c : committed_)
        if (c.seq == seq) {
            if (n_out) *n_out = c.n_out;
            if (live) *live = c.live;
            return true;
        }
    return false;
}

bool Scheduler::copy_output_tail(uint64_t id, size_t from, std::vector<int32_t>* out,
                                 size_t* out_total) const {
    if (out) out->clear();
    if (out_total) *out_total = 0;
    std::lock_guard<std::mutex> lk(mu_);
    auto it = by_id_.find(id);
    if (it == by_id_.end()) return false;
    const SchedReq& s = *reqs_[(size_t)it->second];
    if (!s.req || s.req->state != ReqState::Running) return false;
    const auto& o = s.req->output;
    if (out_total) *out_total = o.size();
    if (out && from < o.size()) {
        out->assign(o.begin() + (std::ptrdiff_t)from, o.end());
    }
    return true;
}

bool Scheduler::seq_owns_card(uint64_t id, int32_t card) const {
    if (card < 0) return false;
    std::lock_guard<std::mutex> lk(mu_);
    auto it = by_id_.find(id);
    if (it == by_id_.end()) return false;
    const SchedReq& s = *reqs_[(size_t)it->second];
    return s.req && s.req->state == ReqState::Running && s.card == card;
}

int Scheduler::set_draft(uint64_t id, const int32_t* tokens, int n, const int32_t* parents) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = by_id_.find(id);
    if (it == by_id_.end()) return RAD_E_NOTFOUND;
    SchedReq& s = *reqs_[(size_t)it->second];
    if (n < 0) return RAD_E_INVAL;
    /* A tree's parents travel with its tokens; a prefix of a tree is a tree (every parent
     * precedes its child), so the caps below keep them valid. */
    s.draft_tree = parents != nullptr;
    if (parents)
        for (int i = 0; i < n && i < RAD_SCHED_MAX_SPEC; ++i) s.draft_par[i] = parents[i];
    s.req->draft_parent = parents ? s.draft_par : nullptr;

    /* The step issued ahead already verifies these: it was planned with the drafter's count and
     * the card has the tokens. The host copy is what its commit emits accepted tokens from, so it
     * must match that count, unclamped. Under the adaptive window the rounds ran for the deepest
     * sequence and expect_draft() cut this one's count to its window, so a longer proposal is cut
     * to the planned count (the window may have moved at the commit since). */
    if (next_open_ && s.entry_next >= 0) {
        if ((draft_.adaptive() || cfg_.spec_verify_budget > 0 || cfg_.spec_online_estimator) &&
            n > s.draft_next)
            n = s.draft_next;
        if (n != s.draft_next) {
            RAD_ERR("request %llu: %d draft(s) published for a step planned to verify %d",
                    (unsigned long long)id, n, s.draft_next);
            return RAD_E_STATE;
        }
        for (int i = 0; i < n; ++i) s.draft[i] = tokens[i];
        s.n_draft = n;
        s.req->n_draft = n;
        s.req->draft = n ? s.draft : nullptr;
        return RAD_OK;
    }

    /* An ineligible request gets no proposal rather than a refusal, so it decodes one token a step
     * as without a drafter. See Request::may_speculate, and step() for the gate that also catches
     * the n-gram fallback. */
    if (!s.req->may_speculate) {
        s.n_draft = 0; s.req->n_draft = 0; s.req->draft = nullptr;
        return RAD_OK;
    }

    int cap = draft_cap(s);
    if (n > cap) n = cap;
    if (n > RAD_SCHED_MAX_SPEC) n = RAD_SCHED_MAX_SPEC;
    for (int i = 0; i < n; ++i) s.draft[i] = tokens[i];
    s.n_draft = n;
    s.req->n_draft = n;
    s.req->draft = s.draft;
    return RAD_OK;
}

void Scheduler::observe_spec_chain(uint64_t seq, const float* q_max, int n_q, int depth,
                                   int accepted, bool defer_refit) {
    if (!q_max || n_q <= 0 || depth <= 0 || accepted < 0) return;
    bool need_refit = false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        spec_est_.observe_chain(depth, accepted, q_max, n_q, /*auto_refit=*/false);
        need_refit = !defer_refit && spec_est_.refit_due();
        auto it = by_id_.find(seq);
        if (it != by_id_.end()) {
            SchedReq& s = *reqs_[(size_t)it->second];
            const int k = std::min(n_q, SpecOnlineParams::kMaxPos);
            int valid = 0;
            for (int r = 0; r < k; ++r) {
                const float q = q_max[r];
                if (!std::isfinite(q) || q < 0.0f || q > 1.0f) break;
                s.spec_last_qmax[r] = q;
                valid = r + 1;
            }
            if (valid > 0) {
                s.spec_last_qmax_n = valid;
                /* A fresh live verify just settled: cancel any premature skip window (e.g., from
                 * 1-step pipelined issue_ahead lag) so the next step evaluates this fresh q_max. */
                s.spec_est_skip = 0;
            }
        }
    }
    if (need_refit) refresh_spec_estimator();
}

void Scheduler::refresh_spec_estimator() {
    std::lock_guard<std::mutex> fit_lk(spec_fit_mu_);
    bool due = false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (spec_est_.refit_due()) {
            spec_est_.take_fit_snapshot(&spec_fit_snap_);
            due = true;
        }
    }
    if (!due) return;
    SpecOnlineParams fitted;
    if (SpecOnlineEstimator::refit_snapshot(spec_fit_snap_, &fitted)) {
        std::lock_guard<std::mutex> lk(mu_);
        spec_est_.apply_fit_result(fitted);
    }
}

SpecOnlineParams Scheduler::spec_estimator_snapshot() const {
    std::lock_guard<std::mutex> lk(mu_);
    return spec_est_.params();
}

double Scheduler::seq_spec_alpha(const SchedReq& s) {
    /* Censored conditional acceptance rate with Beta(1, 1) prior -> 0.5 at cold start. */
    const double num = (std::isfinite(s.spec_acc_num) && s.spec_acc_num > 0.0) ? s.spec_acc_num : 0.0;
    const double den = (std::isfinite(s.spec_acc_den) && s.spec_acc_den > 0.0) ? s.spec_acc_den : 0.0;
    const double clamped_num = num > den ? den : num;
    return (clamped_num + 1.0) / (den + 2.0);
}

int64_t Scheduler::seq_remaining_tokens(const Request& r) {
    if (r.max_tokens <= 0) return std::numeric_limits<int64_t>::max();
    const int64_t rem = r.max_tokens - (int64_t)r.output.size();
    return rem > 1 ? rem : 1;
}

void Scheduler::resolve_decode_draft_locked(SchedReq& s, Request& r, int depth) {
    const int cap = draft_.adaptive() ? draft_cap(s) : depth;
    bool ngram = false;
    bool suffix = false;
    bool gjump = false;
    /* --draft-suffix: a sequence whose own history ends in a recurring pattern verifies that
     * pattern's earlier continuation in place of the head's draft (the head still drafted
     * behind the step before, so a miss costs nothing but that draft). A function of the
     * committed text alone, so the choice never reads a draw; the rows it verifies carry no
     * coupled state (Request::draft_suffix below), so each is the target's plain draw. */
    const bool can_spec = r.may_speculate && !kv_->has_runtime_window(r.id)
#ifdef RAD_OMNI_ONLY
        && !s.coproc_hold_pipe && !s.coproc_waiting
#endif
        ;
    /* --grammar-jump-forward: lossless token-level GBNF forced-token jump-forward. Forced tokens
     * have post-mask target probability 1.0 (100% acceptance), so they strictly dominate guessed
     * proposals from a draft head, suffix cache, or prompt lookup. */
    if (cfg_.grammar_jump_forward && grammar_jump_fn_ && !r.sp.grammar.empty() && can_spec) {
        int max_jump = std::min({ cfg_.grammar_jump_max, cfg_.n_spec, (int)RAD_SCHED_MAX_SPEC });
        if (r.max_tokens > 0) {
            const int64_t rem = r.max_tokens - (int64_t)r.output.size();
            max_jump = rem > 1 ? (int)std::min<int64_t>(max_jump, rem - 1) : 0;
        }
        if (max_jump > 0) {
            int32_t buf[RAD_SCHED_MAX_SPEC];
            int ng = 0;
            if (s.grammar_jump_cache_n >= 0) {
                /* Reuse the proposal already peeked during `plan_spec_budget_step_locked()` so
                 * `grammar_jump_fn_()` never runs twice for the same sequence in one step. */
                ng = std::min<int>(s.grammar_jump_cache_n, max_jump);
                if (ng > 0) std::copy(s.grammar_jump_cache, s.grammar_jump_cache + ng, buf);
            } else {
                ng = grammar_jump_fn_(r, max_jump, buf);
            }
            if (ng > 0) {
                const int take = std::min(ng, max_jump);
                std::copy(buf, buf + take, s.draft);
                s.n_draft = take;
                s.draft_tree = false;
                gjump = true;
            }
        }
    }
    s.grammar_jump_cache_n = -1;
    if (!gjump && cfg_.draft_suffix && can_spec) {
        int32_t buf[RAD_SCHED_MAX_SPEC];
        const int np = suffix_propose(s, buf);
        if (np > 0) {
            std::copy(buf, buf + np, s.draft);
            s.n_draft = np;
            s.draft_tree = false;
            suffix = true;
        }
    }
    if (gjump) {
        /* Keep s.draft / s.n_draft as proposed by grammar jump-forward. */
    } else if (suffix) ngram = true;
    else if (!can_spec) s.n_draft = 0;
    else if (s.n_draft == 0 && !cfg_.grammar_jump_only) {
        /* As the only drafter under the adaptive window, the lookup is the head: its
         * proposal is cut to the sequence's own window. */
        int match = -1;
        s.n_draft = (int32_t)draft_ngram(s, lookup_adapt_ ? cap : draft_.step_window(), &match);
        ngram = s.n_draft > 0;
        /* The verify gate (lookup.h). Every proposal is offered, so a held one is still
         * scored against the text; the --debug-draft-oracle harness (match < 0) is a
         * verify-path test and always verified. */
        if (ngram && lookup_gate_on_ && match >= 0) {
            const int64_t pos = (int64_t)r.prompt.size() + (int64_t)r.output.size();
            lookup_.offer(s.look, pos, s.draft, s.n_draft, match);
            const double gain = lookup_.expect(s.look, LookupGate::class_of(match), s.n_draft);
            if (lookup_.pays(gain, s.n_draft, gate_rows_, gate_tokens_)) {
                gate_rows_ += s.n_draft;
                gate_tokens_ += gain;
            } else {
                lookup_.held(s.look, s.n_draft);
                s.n_draft = 0;
                ngram = false;
            }
        }
    } else if (hybrid_on() && draft_.head_runs()) {
        /* The hybrid (scheduler.h): the head proposed; a long lookup match takes the
         * window instead, the whole of it. */
        int32_t look[RAD_SCHED_MAX_SPEC];
        int match = 0;
        const int k = lookup_into(s, draft_.next_depth(), look, &match, hybrid_match_);
        if (k > 0 && match >= hybrid_match_) {
            for (int j = 0; j < k; ++j) s.draft[j] = look[j];
            s.n_draft = k;
            ngram = true;
            ++hybrid_lookup_;
        } else {
            ++hybrid_head_;
        }
    }
    if (!ngram && !gjump && s.n_draft > cap) s.n_draft = cap;
    /* A chain never verifies more rows than the program serves (verify_rows_). Use the exact same
     * pure-tree predicate as peek_decode_draft_want_locked so tree-mode requests drafting via
     * ngram/suffix/gjump are also capped to verify_rows_ - 1. */
    const bool tree_step = (!ngram && !suffix && !gjump) && s.draft_tree;
    if (!tree_step && s.n_draft > verify_rows_ - 1) s.n_draft = verify_rows_ - 1;
    s.draft_ngram = ngram;
    s.draft_suffix = suffix;
    /* No verified position at or past the context end: nothing past ctx_limit_ - 1 has a
     * rotary row or block-table column. commit() finishes a sequence before it reaches
     * the limit, so the one token itself always fits. */
    const int64_t spare = ctx_limit_ - 1 - (int64_t)r.n_computed;
    if (ctx_limit_ > 0 && s.n_draft > spare) s.n_draft = spare > 0 ? (int32_t)spare : 0;
#ifdef RAD_OMNI_ONLY
    const int clamped = clamp_coproc_draft_count_locked(s, s.draft, s.n_draft, s.draft_tree);
    if (clamped == 0 && s.draft_tree) s.draft_tree = false;
    s.n_draft = clamped;
#endif
    s.draft_grammar_jump = gjump && s.n_draft > 0;
}

static TokenSeq history_of(const Request& r);

int Scheduler::peek_decode_draft_want_locked(SchedReq& s, const Request& r, int depth,
                                             int64_t* peek_gate_rows, double* peek_gate_tokens,
                                             bool* out_is_head, bool* out_is_grammar_jump) {
    /* Side-effect-free mirror of resolve_decode_draft_locked for Arm A/B pre-planning: never
     * mutates s.draft, s.n_draft, lookup_ metrics, gate_rows_/gate_tokens_, or hybrid counters. */
    const int cap = draft_.adaptive() ? draft_cap(s) : depth;
    const bool can_spec = r.may_speculate && !kv_->has_runtime_window(r.id)
#ifdef RAD_OMNI_ONLY
        && !s.coproc_hold_pipe && !s.coproc_waiting
#endif
        ;
    int n = s.n_draft;
    bool ngram = false;
    bool suffix = false;
    bool gjump = false;
    int32_t buf[RAD_SCHED_MAX_SPEC];
    s.grammar_jump_cache_n = -1;
    if (cfg_.grammar_jump_forward && grammar_jump_fn_ && !r.sp.grammar.empty() && can_spec) {
        int max_jump = std::min({ cfg_.grammar_jump_max, cfg_.n_spec, (int)RAD_SCHED_MAX_SPEC });
        if (r.max_tokens > 0) {
            const int64_t rem = r.max_tokens - (int64_t)r.output.size();
            max_jump = rem > 1 ? (int)std::min<int64_t>(max_jump, rem - 1) : 0;
        }
        if (max_jump > 0) {
            const int ng = grammar_jump_fn_(r, max_jump, buf);
            const int take = ng > 0 ? std::min(ng, max_jump) : 0;
            s.grammar_jump_cache_n = take;
            if (take > 0) {
                std::copy(buf, buf + take, s.grammar_jump_cache);
                n = take;
                gjump = true;
            }
        } else {
            s.grammar_jump_cache_n = 0;
        }
    }
    if (!gjump && cfg_.draft_suffix && can_spec) {
        const int np = suffix_propose(s, buf);
        if (np > 0) {
            n = np;
            suffix = true;
        }
    }
    if (gjump) {
        /* Exact forced-token jump proposal. */
    } else if (suffix) {
        ngram = true;
    } else if (!can_spec) {
        n = 0;
    } else if (n == 0 && !cfg_.grammar_jump_only) {
        const int d = lookup_adapt_ ? cap : draft_.step_window();
        int match = -1;
        if (!debug_oracle_.empty()) {
            const TokenSeq seq = history_of(r);
            if (d > 0 && seq.size() >= 2) {
                const int d_clamped = std::min(d, (int)RAD_SCHED_MAX_SPEC);
                const int64_t avail = (int64_t)debug_oracle_.size() - seq.nb;
                n = avail > 0 ? (int)std::min<int64_t>(d_clamped, avail) : 0;
            }
        } else {
            const int d_clamped = std::min(d, (int)RAD_SCHED_MAX_SPEC);
            const TokenSeq seq = history_of(r);
            if (d_clamped > 0 && seq.size() >= 2) {
                if (s.ngram_ix.owner() != r.id) s.ngram_ix.reset(r.id);
                n = s.ngram_ix.propose(seq, cfg_.spec_ngram_min, cfg_.spec_ngram_max,
                                       d_clamped, buf, &match, LookupGate::kLongMatch);
            }
        }
        ngram = n > 0;
        if (ngram && lookup_gate_on_ && match >= 0 && peek_gate_rows && peek_gate_tokens) {
            const double gain = lookup_.expect(s.look, LookupGate::class_of(match), n);
            if (lookup_.pays(gain, n, *peek_gate_rows, *peek_gate_tokens)) {
                *peek_gate_rows += n;
                *peek_gate_tokens += gain;
            } else {
                n = 0;
                ngram = false;
            }
        }
    } else if (hybrid_on() && draft_.head_runs()) {
        int match = 0;
        const int k = lookup_into(s, draft_.next_depth(), buf, &match, hybrid_match_);
        if (k > 0 && match >= hybrid_match_) {
            n = k;
            ngram = true;
        }
    }
    if (!ngram && !gjump && n > cap) n = cap;
    const bool dtree_peek = (!ngram && !suffix && !gjump) && s.draft_tree;
    if (!dtree_peek && n > verify_rows_ - 1) n = verify_rows_ - 1;
    const int64_t spare = ctx_limit_ - 1 - (int64_t)r.n_computed;
    if (ctx_limit_ > 0 && n > spare) n = spare > 0 ? (int32_t)spare : 0;
#ifdef RAD_OMNI_ONLY
    const int32_t* dptr = (ngram || suffix || gjump) ? buf : s.draft;
    const bool dtree = (!ngram && !suffix && !gjump) && s.draft_tree;
    n = clamp_coproc_draft_count_locked(s, dptr, n, dtree);
#endif
    if (n < 0) n = 0;
    if (n > RAD_SCHED_MAX_SPEC) n = RAD_SCHED_MAX_SPEC;
    if (out_is_head) *out_is_head = (n > 0 && !ngram && !suffix && !gjump);
    if (out_is_grammar_jump) *out_is_grammar_jump = (gjump && n > 0);
    return n;
}

int Scheduler::spec_est_recommend_for_seq_locked(const SchedReq& s, int raw_want,
                                                 double* marg, bool* out_pruned) const {
    if (out_pruned) *out_pruned = false;
    if (raw_want <= 0) return 0;
    /* Active skip window after an Arm B prune: stay at k = 0 until kEstProbeEvery steps elapse,
     * then probe k = 1 to refresh live q_max and acceptance (zero per-sequence latch-off). */
    if (s.spec_est_skip > 0) {
        if (s.spec_est_skip >= SpecOnlineParams::kEstProbeEvery) {
            if (marg) {
                const SpecOnlineParams& ep = spec_est_.params();
                marg[0] = ep.predict_cond_z(1, ep.logit_q_ewma[0], 0.0);
            }
            return 1;
        }
        if (out_pruned) *out_pruned = true;
        return 0;
    }
    const SpecOnlineParams& ep = spec_est_.params();
    const double bias = SpecOnlineEstimator::seq_logit_bias(
        s.spec_acc_num, s.spec_acc_den, ep.global_baseline_prob());
    const float* qptr = s.spec_last_qmax_n > 0 ? s.spec_last_qmax : nullptr;
    const int rec = ep.recommend_depth(
        raw_want, qptr, s.spec_last_qmax_n, SpecOnlineParams::kDefaultRowCost, bias, marg);
    if (rec > 0) return rec;
    /* Cold-start probe: a brand-new sequence (zero history) gets a 1-draft probe even if the
     * server's recent global average was low-acceptance (zero server-wide latch-off). */
    if (s.spec_acc_den == 0.0 && s.spec_last_qmax_n == 0) return 1;
    if (out_pruned) *out_pruned = true;
    return 0;
}

bool Scheduler::spec_est_wants_any_draft_locked(int max_depth) const {
    if (max_depth <= 0) return false;
    const int d_clamped = std::min(max_depth, (int)RAD_SCHED_MAX_SPEC);
    for (const StepEntry& e : plan_.e) {
        if (!e.produces_token || e.slot < 0 || (size_t)e.slot >= reqs_.size()) continue;
        const SchedReq& s = *reqs_[(size_t)e.slot];
        if (!s.req || s.req->id != e.seq || s.req->state != ReqState::Running || !s.running) continue;
        if (!s.req->may_speculate || kv_->has_runtime_window(s.req->id)) continue;
        if (spec_est_recommend_for_seq_locked(s, d_clamped, nullptr, nullptr) > 0) return true;
    }
    return false;
}

void Scheduler::plan_spec_budget_step_locked(int depth, int32_t span_slot) {
    if (cfg_.spec_verify_budget <= 0 && !cfg_.spec_online_estimator) return;
    spec_slots_.clear();
    spec_cands_.clear();
    const size_t cap_seqs = spec_alloc_.size();
    /* When --draft-depth adaptive is on, Engine already chooses live current-step depth from
     * Q_1..Q_j; do not overwrite it with previous-step q_max. Also wait for >= 1 fitted Newton
     * refit before pruning so cold-start uncalibrated priors never stall draft collection. */
    const bool est_ready   = cfg_.spec_online_estimator && spec_est_.refits() > 0;
    const bool est_selects = est_ready && !cfg_.draft_depth_adaptive;
    const bool est_scores  = est_ready;
    int64_t peek_gate_rows = gate_rows_;
    double  peek_gate_tokens = gate_tokens_;
    for (int32_t slot : running_) {
        SchedReq& s = *reqs_[(size_t)slot];
        s.spec_step_cap     = -1;
        s.spec_step_want    = 0;
        s.spec_est_pruned   = false;
        if (!s.req) continue;
        if (span_slot >= 0 && slot != span_slot) continue;
        Request& r = *s.req;
        const int64_t target = s.seq_len();
        const bool prefill = (r.n_computed < (int64_t)r.prompt.size()) || (r.n_computed + 1 < target);
        if (prefill) continue;
        if (spec_slots_.size() >= cap_seqs) break;

        /* Side-effect-free peek of candidate proposal length (head, suffix, n-gram, hybrid,
         * lookup gate) so unscheduled decode sequences are never mutated in mixed steps. */
        bool is_head_prop = false;
        bool is_grammar_jump = false;
        const int raw_want = peek_decode_draft_want_locked(
            s, r, depth, &peek_gate_rows, &peek_gate_tokens, &is_head_prop, &is_grammar_jump);

        const size_t idx = spec_slots_.size();
        spec_slots_.push_back(slot);
        SpecBudgetSeq cand{};
        cand.starve_steps = s.spec_budget_starve;
        cand.remaining_tokens = seq_remaining_tokens(r);
        cand.fallback_alpha = is_grammar_jump ? 1.0 : seq_spec_alpha(s);
        if (is_grammar_jump && raw_want > 0) {
            /* Grammar-forced jump tokens have post-mask probability 1.0: prioritize ahead of
             * uncertain drafts under --spec-verify-budget and never prune via Arm B. */
            double* marg = &spec_marg_[idx * (size_t)RAD_SCHED_MAX_SPEC];
            for (int rj = 0; rj < raw_want; ++rj) marg[rj] = 1.0;
            cand.want = raw_want;
            cand.marginal = marg;
        } else if (is_head_prop && est_selects) {
            double* marg = &spec_marg_[idx * (size_t)RAD_SCHED_MAX_SPEC];
            bool pruned = false;
            const int rec = spec_est_recommend_for_seq_locked(s, raw_want, marg, &pruned);
            s.spec_est_pruned = pruned;
            cand.want = rec;
            cand.marginal = rec > 0 ? marg : nullptr;
        } else if (is_head_prop && est_scores) {
            /* --draft-depth-load already selected live depth; supply calibrated marginals to Arm A. */
            double* marg = &spec_marg_[idx * (size_t)RAD_SCHED_MAX_SPEC];
            const SpecOnlineParams& ep = spec_est_.params();
            const double bias = SpecOnlineEstimator::seq_logit_bias(
                s.spec_acc_num, s.spec_acc_den, ep.global_baseline_prob());
            const float* qptr = s.spec_last_qmax_n > 0 ? s.spec_last_qmax : nullptr;
            (void)ep.recommend_depth(raw_want, qptr, s.spec_last_qmax_n,
                                     SpecOnlineParams::kDefaultRowCost, bias, marg);
            cand.want = raw_want;
            cand.marginal = marg;
        } else {
            cand.want = raw_want;
            cand.marginal = nullptr;
        }
        spec_cands_.push_back(cand);
    }
    const int n_dec = (int)spec_slots_.size();
    if (n_dec <= 0) return;
    spec_budget_allocate(cfg_.spec_verify_budget, spec_cands_.data(), n_dec, spec_alloc_.data());
    for (int i = 0; i < n_dec; ++i) {
        SchedReq& s = *reqs_[(size_t)spec_slots_[(size_t)i]];
        s.spec_step_cap  = (int32_t)spec_alloc_[(size_t)i];
        s.spec_step_want = (int32_t)spec_cands_[(size_t)i].want;
    }
}

void Scheduler::commit_spec_budget_starve_locked(const StepPlan& p) {
    if (cfg_.spec_verify_budget <= 0 && !cfg_.spec_online_estimator) return;
    int64_t total_want = 0, total_alloc = 0, trimmed = 0;
    int64_t n_dec = 0, n_dec_spec_elig = 0, total_emitted_spec = 0;
    const bool est_selects = cfg_.spec_online_estimator && !cfg_.draft_depth_adaptive &&
                             spec_est_.refits() > 0;
    for (const StepEntry& e : p.e) {
        if (e.is_prefill || e.slot < 0 || (size_t)e.slot >= reqs_.size()) continue;
        SchedReq& s = *reqs_[(size_t)e.slot];
        ++n_dec;
        total_emitted_spec += e.n_spec;
        const bool elig = s.req && s.req->may_speculate && !kv_->has_runtime_window(s.req->id);
        if (elig) ++n_dec_spec_elig;
        if (e.n_spec > 0) {
            s.spec_budget_starve = 0;
            s.spec_est_skip      = 0;
        } else {
            const bool arm_a_zeroed = (cfg_.spec_verify_budget > 0 && s.spec_step_want > 0 &&
                                       s.spec_step_cap == 0);
            if (arm_a_zeroed) {
                if (s.spec_budget_starve < UINT32_MAX) ++s.spec_budget_starve;
            } else {
                s.spec_budget_starve = 0;
            }
            /* Advance Arm B skip window whenever Arm B pruned this step OR the drafter bypassed
             * drafting because Arm B predicted k = 0 (ensuring periodic probes fire reliably in
             * both pipelined and non-pipelined modes, without erasing a fresh high-q_max probe). */
            const bool est_bypassed = est_selects && elig && !arm_a_zeroed &&
                                      (s.spec_est_pruned || s.spec_est_skip > 0 ||
                                       spec_est_recommend_for_seq_locked(s, 1, nullptr, nullptr) == 0);
            if (est_bypassed) {
                if (s.spec_est_skip < UINT32_MAX) ++s.spec_est_skip;
                s.spec_last_qmax_n = 0;
            }
        }
        if (cfg_.spec_verify_budget > 0 && s.spec_step_want > 0 && s.spec_step_cap >= 0) {
            total_want  += s.spec_step_want;
            total_alloc += s.spec_step_cap;
            if (s.spec_step_want > s.spec_step_cap) trimmed += (s.spec_step_want - s.spec_step_cap);
        }
        s.spec_step_cap     = -1;
        s.spec_step_want    = 0;
        s.spec_est_pruned   = false;
    }
    if (cfg_.spec_verify_budget > 0) {
        if (trimmed > 0) {
            ++m_.spec_budget_trimmed_steps;
            m_.spec_budget_trimmed_drafts += trimmed;
        }
        if ((total_want > 0 && total_alloc == 0) ||
            (n_dec >= cfg_.spec_verify_budget && n_dec_spec_elig > 0 &&
             total_emitted_spec == 0 && draft_.next_depth() > 0 && draft_.head_runs())) {
            ++m_.spec_budget_zero_steps;
        }
    }
}

/* ------------------------------------------------------------------ cancellation */
/* ------------------------------------------------------------------ the sink
 *
 * `Request::sink` is the server's per-request channel (core/server/sink.h), a `void*` so core/sched
 * does not depend on server types; null means nobody is listening. Tokens reach the client only
 * through a push, and every sink_* call is made from this file. A push returns false only on
 * overflow, after the sink has already failed the request, so false means stop generating. */
static server::Finish finish_of(ReqState st, const std::string& reason) {
    if (st == ReqState::Cancelled) return server::Finish::Cancelled;
    if (st == ReqState::Failed)    return server::Finish::Error;
    if (reason == "length")        return server::Finish::Length;
    return server::Finish::Stop;
}

/* The cache may not own the whole pool: it holds a reference on every block it indexes, and an
 * unbounded cache keeps the pool full, so admission pays eviction on every chunk and a run of
 * distinct large prompts wedges. A fraction of the pool is kept free (what it protects is the
 * ability to admit any sequence), trimmed after a publish rather than during admission.
 *
 * Live sequences count against the reserve too and can put it out of reach; evicting in LRU
 * order until it is met would drop shared entries (freeing nothing) and the conversation just
 * published. So the trim asks only for the blocks it is short, and the cache gives only what
 * frees a block without losing a conversation (PrefixCache::trim). */

/* Drop every entry, in VRAM or not (IPrefixCache::reset): an eviction does not forget an entry
 * the idle tiers hold a copy of. */
int64_t Scheduler::reset_prefix_cache() {
    std::lock_guard<std::mutex> lk(mu_);
    if (!pc_ || !cfg_.prefix_cache) return RAD_E_UNSUPPORTED;
    if (enc_cache_) enc_cache_->clear();
    const int64_t dropped = pc_->reset();
    RAD_INFO("prefix cache: reset, %lld entries dropped", (long long)dropped);
    return dropped;
}

int64_t Scheduler::drop_vram_prefix_cache() {
    std::lock_guard<std::mutex> lk(mu_);
    if (!pc_ || !cfg_.prefix_cache) return RAD_E_UNSUPPORTED;
    const int64_t dropped = pc_->drop_vram();
    const int64_t kept = pc_->entry_count();
    if (kept > 0)
        RAD_INFO("prefix cache: parked, %lld VRAM entries released (%lld kept in host tier)",
                 (long long)dropped, (long long)kept);
    else
        RAD_INFO("prefix cache: reset, %lld entries dropped", (long long)dropped);
    return dropped;
}

int64_t Scheduler::evict_prefix_until(const std::function<bool()>& enough) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!pc_ || !cfg_.prefix_cache) return 0;
    int64_t total = 0;
    /* Doubling, since the blocks that free the top of the pool may be anywhere in the LRU order. */
    for (int64_t n = 64; !enough(); n *= 2) {
        const int64_t done = pc_->trim(n);
        if (done <= 0) break;
        total += done;
    }
    /* What is left has no host copy to fall back on, or one still on its way. */
    if (!enough()) {
        const int64_t dropped = pc_->reset();
        RAD_INFO("prefix cache: reset for room, %lld entries dropped", (long long)dropped);
        total += dropped;
    }
    return total;
}

int Scheduler::preempt_until(const std::function<bool()>& enough) {
    std::lock_guard<std::mutex> lk(mu_);
    int n = 0;
    while (!running_.empty() && !enough()) {
        size_t victim = running_.size();
        for (size_t k = running_.size(); k-- > 0; ) {
            if (!reqs_[(size_t)running_[k]]->export_busy()) { victim = k; break; }
        }
        if (victim == running_.size()) break;
        if (victim + 1 < running_.size()) {
            const int32_t vslot = running_[victim];
            running_.erase(running_.begin() + (ptrdiff_t)victim);
            running_.push_back(vslot);
        }
        if (preempt_back() == PreemptResult::Skipped) break;
        ++n;
    }
    return n;
}

int Scheduler::release_session(const std::string& label, uint64_t id, int64_t keep_tokens,
                               SessionRelease* out) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!pc_ || !cfg_.prefix_cache) return RAD_E_UNSUPPORTED;
    if (label.empty() && id == 0) return RAD_E_INVAL;
    for (const auto& p : reqs_) {
        if (!p || !p->req) continue;
        const Request& r = *p->req;
        if (r.state == ReqState::Finished || r.state == ReqState::Failed ||
            r.state == ReqState::Cancelled)
            continue;
        if ((id != 0 && r.id == id) || (!label.empty() && r.session_label == label))
            return RAD_E_STATE;
    }
    const int rc = pc_->release_session(label, id, keep_tokens, out);
    if (rc == RAD_OK && out) {
        if (label.empty())
            RAD_INFO("prefix cache: session %llu released: %lld entries (%lld tokens), %lld "
                     "snapshots; kept %lld tokens as asked, %lld blocks shared, %lld live",
                     (unsigned long long)id, (long long)out->entries, (long long)out->tokens,
                     (long long)out->snapshots, (long long)out->kept_tokens,
                     (long long)out->kept_shared, (long long)out->kept_live);
        else
            RAD_INFO("prefix cache: session '%s' released (%lld rows): %lld entries (%lld "
                     "tokens), %lld snapshots; kept %lld tokens as asked, %lld blocks shared, "
                     "%lld live",
                     log_sanitize(label).c_str(), (long long)out->sessions, (long long)out->entries,
                     (long long)out->tokens, (long long)out->snapshots,
                     (long long)out->kept_tokens, (long long)out->kept_shared,
                     (long long)out->kept_live);
    }
    return rc;
}

void Scheduler::trim_prefix_cache() {
    if (!pc_ || !cfg_.prefix_cache) return;
    const std::vector<int32_t>& cg = pc_->cached_groups();
    if (cg.empty()) return;
    /* An entry covers the lcm of the cached groups' block sizes and holds lcm / B blocks of a
     * group with B-token blocks (PrefixCache::blocks_per_entry). The trim asks for entries, as
     * many as the group furthest short needs. */
    int64_t entry = 0;
    for (int32_t g : cg) {
        const int64_t bs = kvgeom_.g[(size_t)g].block_size;
        if (bs > 0) entry = entry > 0 ? std::lcm(entry, bs) : bs;
    }
    int64_t short_by = 0;
    for (int32_t g : cg) {
        const int64_t total = kv_->total_blocks(g), bs = kvgeom_.g[(size_t)g].block_size;
        if (total <= 0 || bs <= 0) continue;
        const int64_t reserve = total / 4;          /* a quarter of the pool stays free */
        /* Free against the carve, not free_blocks(): on an elastic pool free_blocks() is bounded
         * by the live mark, so a pool that returned its unused top would read as nearly full and
         * the trim would drain the cache for room the pool can grow back into. */
        const int64_t blocks = reserve - (total - kv_->held_blocks(g));
        const int64_t per = std::max<int64_t>(entry / bs, 1);
        if (blocks > 0) short_by = std::max(short_by, (blocks + per - 1) / per);
    }
    if (short_by > 0) (void)pc_->trim(short_by);
}

/* What a request computed, into the prefix cache, while it still owns the blocks: at its close,
 * and at a preemption, whose recompute then adopts its prompt instead of computing it again.
 * True when published. */
bool Scheduler::publish_prefix(SchedReq& s, int64_t max_tokens) {
    if (cfg_.prefix_cache && pc_ && kv_->has_sequence(s.req->id) &&
        s.req->n_computed > 0 && !kv_->has_runtime_window(s.req->id)) {
        /* R-SWA: a sequence with a runtime window is not published (KVManager::set_window). Its
         * table is a reference plus a ring rather than a prefix from position 0, and the window
         * length is runtime data that no cache key carries; a hit would adopt blocks for a window
         * this sequence does not have. prefix.cpp already skips a windowed group -- this makes the
         * policy explicit, rather than a consequence of the kind declared at build time. */
        const std::vector<int32_t>& cg = pc_->cached_groups();
        pub_blocks_.assign(cg.size(), {});
        bool ok = !cg.empty();
        for (size_t i = 0; i < cg.size(); ++i) {
            /* A rebased table does not describe the prefix from position 0, so it cannot be
             * published. cached_groups() already excludes windowed groups; this is a backstop. */
            if (kv_->first_block_pos(s.req->id, cg[i]) != 0) { ok = false; break; }
            pub_blocks_[i] = kv_->block_table(s.req->id, cg[i]);
        }
        if (ok) {
            int64_t n_pub = s.req->n_computed;
            if (max_tokens >= 0 && max_tokens < n_pub) n_pub = max_tokens;
            if (geo_.exact) {
                const int64_t prompt_done =
                    std::min<int64_t>(n_pub, (int64_t)s.req->prompt.size());
                n_pub = geo_.grid_floor(prompt_done);
                if (s.req->checkpoint_at > 0 && geo_.quantum > 0) {
                    const int64_t keep = s.req->checkpoint_at / geo_.quantum * geo_.quantum;
                    if (keep <= prompt_done && keep > n_pub) n_pub = keep;
                }
                if (n_pub <= 0) return false;
            }
            const int rc = pc_->insert(*s.req, pub_blocks_, n_pub);
            if (rc < 0)
                RAD_DEBUG("prefix cache: request %llu not published: %s",
                          (unsigned long long)s.req->id, rad_strerror(rc));
            trim_prefix_cache();
            return rc >= 0;
        }
    }
    return false;
}

void Scheduler::close_request(SchedReq& s, ReqState st, const char* reason, bool defer_free,
                              bool publish, int status, const char* why) {
    ++step_finished_;
    /* What a slot did, kept apart from the model's totals: the adapter a finished row ran under
     * took the model's compute, and a view that attributes work by adapter reads these. */
    if (st == ReqState::Finished) {
        const int32_t sl = s.req->lora_slot;
        if (sl >= 0 && sl < SchedMetrics::MAX_LORA_SLOTS) {
            SchedMetrics::LoraCount& L = m_.loras[sl];
            ++L.requests;
            L.prompt_tokens += (int64_t)s.req->prompt.size();
            L.output_tokens += (int64_t)s.req->output.size();
        }
    }
    export_end(s);
    if (s.req->parcel_out) {
        int filling = KVParcel::Filling;
        (void)s.req->parcel_out->state.compare_exchange_strong(
            filling, st == ReqState::Cancelled ? RAD_E_CANCELLED : RAD_E_STATE);
    }
    /* Publish before freeing: this is the only moment the whole prefix is both computed and still
     * owned. insert() takes its own KV references, so the blocks survive the free below. Cancelled
     * and failed requests are published too; their prompts were computed, and a client that hangs
     * up mid-answer is likely to ask for that prefix again. */
    if (publish) (void)publish_prefix(s);

    if (s.restoring) {
        s.restoring = false;
        if (n_restoring_ > 0) --n_restoring_;
        ++m_.prefix_restores_cancelled;
    }
    /* Always cancel any pending or completed restore state (even if poll_restores() already
     * cleared s.restoring before cancel arrived). */
    if (cfg_.prefix_cache && pc_) pc_->cancel_restore(s.req->id);
    s.attn_cached = 0;
    s.attn_cached_mask = 0;
    s.lpm_publish_at = 0;
    s.lpm_publish_max = 0;
    s.lpm_published_at = 0;
    s.lpm_defer_steps = 0;
    s.lpm_defer_step = 0;
    s.lpm_cached_leader_id = 0;
    s.lpm_cached_shared = 0;
    s.lpm_deferred = false;
    s.lpm_armed_ckpt = false;
    s.hit_msg_boundary = false;
#ifdef RAD_OMNI_ONLY
    if (s.coproc_parser) {
        s.coproc_parser.reset();
        if (coproc_rt_ && s.req) coproc_rt_->close_stream(s.req->id, s.req->coproc_tenant);
    }
    s.coproc_waiting = false;
    s.coproc_hold_pipe = false;
#endif
    if (cfg_.prefix_cache && pc_) pc_->release(*s.req);
    if (s.req->media) {
        for (mm::Placed& p : s.req->media->items)
            if (p.item) p.item->cancelled.store(true, std::memory_order_release);
        purge_encodes_for_locked(s.req->id);
    }
    /* The control-vector slot may be written again once no request can reach a step: this one is
     * done with it. A step already issued keeps reading the block, and a write waits for the
     * streams to drain (Engine::run_quiet). */
    s.req->cvec_hold.reset();
    s.req->cvec_hold2.reset();
    s.req->cvec_hold3.reset();
    /* Prompt lookup's index is this text's alone. */
    s.ngram_ix.reset();
    s.suffix_ix.reset();
    if (lookup_gate_on_ && s.look.started && s.look.proposed > 0)
        RAD_DEBUG("prompt lookup: request %llu made %lld proposals, held back %lld (%lld drafts, "
                  "%lld of those scored came true); a %d-draft verify costs %.2f plain steps",
                  (unsigned long long)s.req->id, (long long)s.look.proposed,
                  (long long)s.look.held, (long long)s.look.held_drafts,
                  (long long)s.look.held_hits, lookup_.max_depth(),
                  lookup_.step_cost(1 + lookup_.max_depth()) / lookup_.step_cost(1));
    s.look.started = false;
    /* Fold what the draft head did on this text into the next text's starting estimate, once:
     * marking it unstarted makes a second close add nothing. */
    if (draft_.adaptive()) {
        draft_.adapt_retire(s.adapt);
        s.adapt.depth = 0;
    }

    if (defer_free) {
        if (!s.pending_free) ++n_deferred_;
        s.pending_free = true;
    } else if (kv_->has_sequence(s.req->id)) {
        /* A preempted request has had its blocks taken, but the manager may still know the
         * sequence and a state slot; asking first avoids relying on free_sequence() being
         * idempotent. */
        kv_->free_sequence(s.req->id);
    }
    if (!defer_free) drop_card(s);
    s.running = false;
    s.req->state = st;
    if (s.req->finish_reason.empty() && reason) s.req->finish_reason = reason;
    queue_erase(running_, s.slot);
    queue_erase(waiting_, s.slot);
    if (st == ReqState::Finished && !s.req->embed && !running_.empty()) finished_beside_ = true;
    s.n_draft = 0;

    /* Terminal. The sink keeps the first finish, so a cancel racing a natural stop yields one
     * reason. This is the producer's last touch of the sink, which the HTTP thread waits on. */
    if (st == ReqState::Failed && status < 0) server::sink_fail(s.req->sink, status, why);
    else server::sink_finish(s.req->sink, finish_of(st, s.req->finish_reason));

    if (st == ReqState::Failed)         ++m_.failed;
    else if (st == ReqState::Cancelled) ++m_.cancelled;
    else                                ++m_.finished;
    {
        const int64_t now = mono_us();
        const Request& r = *s.req;
        DoneStat ds;
        ds.closed_us            = now;
        ds.stat.id              = r.id;
        ds.stat.state           = (int)st;
        ds.stat.running         = false;
        ds.stat.prompt_tokens   = (int64_t)r.prompt.size();
        ds.stat.computed_tokens = r.n_computed;
        ds.stat.cached_tokens   = r.n_cached;
        ds.stat.output_tokens   = (int64_t)r.output.size();
        ds.stat.max_tokens      = r.max_tokens;
        ds.stat.ctx_tokens      = s.seq_len();
        ds.stat.slot            = s.slot;
        ds.stat.lora_slot       = r.lora_slot;
        ds.stat.age_s           = (double)(now - s.arrived_us) / 1e6;
        ds.stat.ttft_s          = s.first_tok_us ? (double)(s.first_tok_us - s.arrived_us) / 1e6 : -1.0;
        ds.stat.prefill_s       = (s.first_tok_us && s.admitted_us)
                                  ? (double)(s.first_tok_us - s.admitted_us) / 1e6 : -1.0;
        const double dec        = s.first_tok_us ? (double)(now - s.first_tok_us) / 1e6 : 0.0;
        ds.stat.decode_tps      = dec > 1e-3 ? (double)r.output.size() / dec : 0.0;
        while (!recent_done_.empty() && now - recent_done_.front().closed_us > kRecentDoneUs)
            recent_done_.pop_front();
        if (recent_done_.size() >= kRecentDoneCap) recent_done_.pop_front();
        recent_done_.push_back(ds);
    }
    completed_.push_back(s.req->id);
}

/* Reserve a checkpoint slot for the state at `pos`, written after the entry's row `tok`. A
 * refusal leaves the entry without one. */
void Scheduler::reserve_ckpt(StepEntry& e, const Request& r, int64_t pos, int32_t tok) {
    int32_t cs = -1;
    /* R-SWA: a sequence with a runtime window is never checkpointed. The window is runtime data
     * (the prompt's own length), so a slot would describe a window the sequence does not have, and
     * the ring is not the [lo, pos) block list a restore seeds. The prefix cache can never reuse
     * it either, so the copy would be dead weight. */
    if (kv_->has_runtime_window(r.id)) return;
    if (pc_->reserve_checkpoint(r, pos, &cs) < 0 || cs < 0) return;
    e.ckpt_tok = tok;
    e.ckpt_slot = cs;
    ++m_.checkpoints_written;
    if (r.history_end > 0 && pos == r.history_end / geo_.quantum * geo_.quantum)
        RAD_DEBUG("request %llu: a snapshot at %lld, where its chat history ends (%lld)",
                  (unsigned long long)r.id, (long long)pos, (long long)r.history_end);
}

int Scheduler::fail_prefilling(const char* why) {
    std::lock_guard<std::mutex> lk(mu_);
    /* The sink keeps this pointer past the call (Sink::why_). */
    stream_why_ = why ? why : "kv streaming overflow";
    why = stream_why_.c_str();
    int n = 0;
    /* The prompts the step just committed completed; when it produced no row (a middle prefill
     * chunk), every request still prefilling, whose next chunk would read the failed table. */
    const bool by_step = !last_prefill_ids_.empty();
    auto fail = [&](SchedReq& s) {
        if (s.req->state != ReqState::Running && s.req->state != ReqState::Preempted &&
            s.req->state != ReqState::Waiting)
            return;
        /* The next step may already be issued, so blocks it names stay until its commit, as for
         * cancel(). */
        const bool in_flight = in_step(s) || block_holds(s.req->id) || s.export_busy();
        /* RAD_E_FULL: the ring ran out (RAD_E_STATE would read "called in the wrong phase"). */
        close_request(s, ReqState::Failed, "kv_stream_overflow", in_flight,
                      /*publish=*/false, RAD_E_FULL, why);
        ++n;
    };
    if (by_step) {
        for (uint64_t id : last_prefill_ids_) {
            auto it = by_id_.find(id);
            if (it != by_id_.end()) fail(*reqs_[(size_t)it->second]);
        }
    } else {
        std::vector<int32_t> live(running_);
        live.insert(live.end(), waiting_.begin(), waiting_.end());
        for (int32_t slot : live) {
            if (slot < 0 || (size_t)slot >= reqs_.size() || !reqs_[(size_t)slot]) continue;
            SchedReq& s = *reqs_[(size_t)slot];
            if ((int64_t)s.req->n_computed < (int64_t)s.req->prompt.size()) fail(s);
        }
    }
    return n;
}

int Scheduler::fail_media_item(const mm::Item* item, int status, const char* why) {
    if (!item) return 0;
    std::lock_guard<std::mutex> lk(mu_);
    int n = 0;
    for (auto& sp : reqs_) {
        if (!sp || !sp->req || !sp->req->media) continue;
        SchedReq& s = *sp;
        if (s.req->state != ReqState::Running && s.req->state != ReqState::Preempted &&
            s.req->state != ReqState::Waiting)
            continue;
        bool owns = false;
        for (const mm::Placed& p : s.req->media->items)
            if (p.item.get() == item) { owns = true; break; }
        if (!owns) continue;
        const bool in_flight = in_step(s) || block_holds(s.req->id) || s.export_busy();
        close_request(s, ReqState::Failed, "media_error", in_flight,
                      /*publish=*/false, status < 0 ? status : RAD_E_INVAL,
                      why ? why : "media item cannot be encoded");
        ++n;
    }
    return n;
}

int Scheduler::cancel(uint64_t id) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = by_id_.find(id);
    if (it == by_id_.end()) return RAD_E_NOTFOUND;
    SchedReq& s = *reqs_[(size_t)it->second];
    if (s.req->state == ReqState::Finished || s.req->state == ReqState::Cancelled ||
        s.req->state == ReqState::Failed)
        return RAD_OK;

    /* Blocks go back now (spec §14), unless a step in flight or a drafter snapshot still names
     * the request; then commit or sweep_deferred releases them (SchedReq::pending_free). */
    const bool in_flight = in_step(s) || block_holds(id) || s.export_busy();
    close_request(s, ReqState::Cancelled, "cancelled", in_flight);
    /* The idle loop drains what a cancel releases. */
    wake();
    return RAD_OK;
}

/* ------------------------------------------------------------------ the copy out of a prefill */

void Scheduler::export_end(SchedReq& s) {
    s.export_cursor = -1;
    if (!s.exporting) {
        if (s.req && s.req->parcel_out) ++s.export_gen;
        return;
    }
    s.exporting = false;
    ++s.export_gen;
    n_exporting_.fetch_sub(1, std::memory_order_acq_rel);
}

void Scheduler::take_exports(std::vector<ExportDue>* out) {
    if (!out) return;
    std::lock_guard<std::mutex> lk(mu_);
    for (ExportDue& d : exports_) out->push_back(std::move(d));
    exports_.clear();
    n_export_due_.store(0, std::memory_order_release);
}

bool Scheduler::export_live_locked(uint64_t id, uint32_t gen, bool is_final) const {
    auto it = by_id_.find(id);
    if (it == by_id_.end()) return false;
    const SchedReq& s = *reqs_[(size_t)it->second];
    if (!s.req || s.export_gen != gen || s.req->state != ReqState::Running) return false;
    return is_final ? s.exporting : true;
}

bool Scheduler::begin_export_locked(uint64_t id, uint32_t gen, bool is_final) {
    if (!export_live_locked(id, gen, is_final)) return false;
    SchedReq& s = *reqs_[(size_t)by_id_.find(id)->second];
    ++s.export_copy_refs;
    return true;
}

void Scheduler::finish_export(uint64_t id, uint32_t gen, int status, bool fenced, bool is_final,
                              bool copy_owned) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = by_id_.find(id);
    if (it == by_id_.end()) return;
    SchedReq& s = *reqs_[(size_t)it->second];
    if (!s.req) return;
    if (!export_live_locked(id, gen, is_final)) {
        if (status < 0 && !is_final && s.req->parcel_out)
            s.req->parcel_out->stream_failed.store(true, std::memory_order_release);
        if (copy_owned && fenced && s.export_copy_refs > 0) {
            --s.export_copy_refs;
            if (!s.export_busy()) {
                sweep_deferred();
                wake();
            }
        }
        return;
    }
    if (copy_owned && fenced && s.export_copy_refs > 0) --s.export_copy_refs;
    const bool defer = !fenced || in_step(s) || block_holds(id) || s.export_busy();
    if (!is_final) {
        if (status < 0) {
            if (s.req->parcel_out) {
                s.req->parcel_out->stream_failed.store(true, std::memory_order_release);
                s.req->parcel_out->state.store(status, std::memory_order_release);
            }
            close_request(s, ReqState::Failed, "handoff", /*defer_free=*/defer,
                          /*publish=*/true, status,
                          "a streamed prefill chunk could not be copied out for the handoff");
            wake();
        }
        return;
    }
    if (status >= 0) {
        s.req->parcel_out->state.store(KVParcel::Ready, std::memory_order_release);
        close_request(s, ReqState::Finished, "handoff", /*defer_free=*/defer);
    } else {
        s.req->parcel_out->state.store(status, std::memory_order_release);
        close_request(s, ReqState::Failed, "handoff", /*defer_free=*/defer,
                      /*publish=*/true, status, "the prefix could not be copied out for the handoff");
    }
    wake();
}

void Scheduler::publish_cast_route(uint64_t req_id, int32_t route) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = by_id_.find(req_id);
    if (it == by_id_.end()) return;
    const int32_t slot = it->second;
    if (slot < 0 || (size_t)slot >= reqs_.size() || !reqs_[(size_t)slot]) return;
    SchedReq& s = *reqs_[(size_t)slot];
    if (!s.req || !s.req->sink) return;
    if (s.req->state == ReqState::Finished ||
        s.req->state == ReqState::Cancelled ||
        s.req->state == ReqState::Failed)
        return;
    server::sink_cast_route(s.req->sink, route);
}

bool Scheduler::apply_cast_route_sampling(
    uint64_t req_id, int32_t route, const ControlVector& cv,
    const std::string& profile_id, bool route_sampling_enabled,
    const std::function<bool(const SamplingParams&)>& admit_fn,
    SamplingParams* applied_out) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = by_id_.find(req_id);
    if (it == by_id_.end()) return false;
    const int32_t slot = it->second;
    if (slot < 0 || (size_t)slot >= reqs_.size() || !reqs_[(size_t)slot]) return false;
    SchedReq& s = *reqs_[(size_t)slot];
    if (!s.req) return false;
    if (s.req->state == ReqState::Finished ||
        s.req->state == ReqState::Cancelled ||
        s.req->state == ReqState::Failed)
        return false;
    const bool changed = hats_apply_latched_route_to_request(
        s.req.get(), cv, profile_id, route, route_sampling_enabled, admit_fn);
    if (changed && applied_out) *applied_out = s.req->sp;
    return changed;
}

void Scheduler::take_completed(std::vector<uint64_t>* out) {
    if (!out) return;
    out->clear();
    std::lock_guard<std::mutex> lk(mu_);
    if (!next_open_) { out->swap(completed_); return; }
    /* A request the next step still carries is held back: that step's sampler is staged for it
     * after this one commits, so its sampler state must outlive the finish by one step. */
    size_t keep = 0;
    for (uint64_t id : completed_) {
        auto it = by_id_.find(id);
        const bool held = it != by_id_.end() && reqs_[(size_t)it->second]->entry_next >= 0;
        if (held) completed_[keep++] = id;
        else out->push_back(id);
    }
    completed_.resize(keep);
}

void Scheduler::release_locked(SchedReq& s) {
    if (s.pending_free) { free_kv(s); s.pending_free = false; --n_deferred_; }
    if (s.reap_pending) { s.reap_pending = false; --n_deferred_; }
    s.lpm_head_hash = 0;
    s.lpm_head_align = 0;
    s.lpm_publish_at = 0;
    s.lpm_publish_max = 0;
    s.lpm_published_at = 0;
    s.lpm_defer_steps = 0;
    s.lpm_defer_step = 0;
    s.lpm_cached_leader_id = 0;
    s.lpm_cached_shared = 0;
    s.lpm_deferred = false;
    s.lpm_armed_ckpt = false;
    s.hit_msg_boundary = false;
    by_id_.erase(s.req->id);
    s.req.reset();
    free_slots_.push_back(s.slot);
}

void Scheduler::free_kv(SchedReq& s) {
    kv_->free_sequence(s.req->id);
    drop_card(s);
}

void Scheduler::drop_card(SchedReq& s) {
    if (s.card < 0) return;
    free_cards_.push_back(s.card);
    s.card = -1;
}

bool Scheduler::block_holds(uint64_t id) const {
    for (const BlockSeq& d : block_) if (d.seq == id) return true;
    for (const SerialSeq& m : serial_) if (m.seq == id) return true;
    return false;
}

const Request* Scheduler::live_req(int32_t slot, uint64_t id) const {
    if (slot < 0 || (size_t)slot >= reqs_.size() || !reqs_[(size_t)slot]) return nullptr;
    const SchedReq& s = *reqs_[(size_t)slot];
    return (s.req && s.req->id == id) ? s.req.get() : nullptr;
}

void Scheduler::sweep_deferred() {
    if (n_deferred_ <= 0) return;
    for (auto& up : reqs_) {
        if (!up) continue;
        SchedReq& s = *up;
        if (!s.req || (!s.reap_pending && !s.pending_free)) continue;
        if (in_step(s)) continue;
        if (block_holds(s.req->id)) continue;
        if (s.export_busy()) continue;
        if (s.reap_pending) { release_locked(s); continue; }
        /* A free deferred on a drafter snapshot, for a request not yet reaped: only the blocks
         * go back. */
        free_kv(s);
        s.pending_free = false;
        --n_deferred_;
    }
}

bool Scheduler::has_deferred() const {
    std::lock_guard<std::mutex> lk(mu_);
    return n_deferred_ > 0;
}

void Scheduler::release_deferred() {
    std::lock_guard<std::mutex> lk(mu_);
    sweep_deferred();
}

void Scheduler::shutdown(const char* reason, int status) {
    std::lock_guard<std::mutex> lk(mu_);
    closed_ = true;
    closed_reason_ = reason ? reason : "the engine has stopped";
    closed_status_ = status < 0 ? status : RAD_E_STATE;
    /* Copied first: close_request erases from both queues. */
    std::vector<int32_t> live(running_);
    live.insert(live.end(), waiting_.begin(), waiting_.end());
    for (int32_t slot : live) {
        SchedReq& s = *reqs_[(size_t)slot];
        if (!s.req) continue;
        close_request(s, ReqState::Failed, closed_reason_, /*defer_free=*/false,
                      /*publish=*/false, closed_status_, closed_reason_);
    }
    /* Nothing will commit again, so no entry of the last step still owns its slot. */
    step_open_ = false;
    next_open_ = false;
    for (auto& up : reqs_) if (up) { up->entry = -1; up->entry_next = -1; up->export_copy_refs = 0; }
    block_.clear();
    serial_.clear();
    for (auto& e : enc_want_)
        if (e.item) e.item->cancelled.store(true, std::memory_order_release);
    enc_want_.clear();
    sweep_deferred();
}

int Scheduler::reap(uint64_t id) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = by_id_.find(id);
    if (it == by_id_.end()) return RAD_E_NOTFOUND;
    int32_t slot = it->second;
    SchedReq& s = *reqs_[(size_t)slot];
    if (s.req->state == ReqState::Running || s.req->state == ReqState::Waiting ||
        s.req->state == ReqState::Preempted)
        return RAD_E_STATE;
    /* Not while a step in flight or a drafter snapshot still points at the slot
     * (SchedReq::reap_pending). For a drafter snapshot, keeping the Request alive rather than
     * dropping the row also preserves the row mapping the engine sized its readback from. */
    if (in_step(s) || block_holds(id) || s.export_busy()) {
        if (!s.reap_pending) ++n_deferred_;
        s.reap_pending = true;
        return RAD_OK;
    }
    release_locked(s);
    return RAD_OK;
}

int Scheduler::queue_snapshot(uint64_t* out, int max) const {
    std::lock_guard<std::mutex> lk(mu_);
    int n = 0;
    for (int32_t slot : waiting_) {
        if (n >= max) break;
        out[n++] = reqs_[(size_t)slot]->req->id;
    }
    return n;
}

/* Copied out under the step lock rather than handed out as pointers; see ReqStat. */
int Scheduler::requests(ReqStat* out, int max) const {
    std::lock_guard<std::mutex> lk(mu_);
    return requests_locked(out, max);
}

int Scheduler::requests_locked(ReqStat* out, int max) const {
    const int64_t now = mono_us();
    const int32_t n_groups = prog_ ? (int32_t)prog_->kv_groups.size() : 0;

    int n = 0;
    for (const auto& p : reqs_) {
        if (n >= max) break;
        if (!p || !p->req) continue;
        const SchedReq& s = *p;
        const Request&  r = *s.req;
        if (r.state != ReqState::Waiting && r.state != ReqState::Preempted &&
            r.state != ReqState::Running)
            continue;
        ReqStat& o = out[n++];
        o.id              = r.id;
        o.state           = (int)r.state;
        o.running         = s.running;
        o.prompt_tokens   = (int64_t)r.prompt.size();
        o.computed_tokens = r.n_computed;
        o.cached_tokens   = r.n_cached;
        o.output_tokens   = (int64_t)r.output.size();
        o.max_tokens      = r.max_tokens;
        o.ctx_tokens      = s.seq_len();
        /* Blocks add up across paged groups, tokens do not: the groups share one token axis, so
         * summing tokens would count the context once per group against a pool capacity that is
         * one group's. The token figure is the largest group's, comparable with
         * SchedMetrics::kv_tokens_used. */
        o.kv_blocks = o.kv_tokens = 0;
        for (int32_t g = 0; g < n_groups; ++g) {
            const int64_t bt = kv_->block_tokens(g);
            if (bt <= 0) continue;                    /* stateful groups are not paged */
            const int64_t held = (int64_t)kv_->block_table(r.id, g).size();
            o.kv_blocks += held;
            if (held * bt > o.kv_tokens) o.kv_tokens = held * bt;
        }
        o.n_draft         = s.n_draft;
        o.slot            = s.slot;
        o.lora_slot       = r.lora_slot;
        o.age_s           = (double)(now - s.arrived_us) / 1e6;
        o.ttft_s          = s.first_tok_us ? (double)(s.first_tok_us - s.arrived_us) / 1e6 : -1.0;
        o.prefill_s       = (s.first_tok_us && s.admitted_us)
                            ? (double)(s.first_tok_us - s.admitted_us) / 1e6 : -1.0;
        /* Since the first token, not admission, so time spent queued does not read as slow
         * decode. */
        const double dec = s.first_tok_us ? (double)(now - s.first_tok_us) / 1e6 : 0.0;
        o.decode_tps      = dec > 1e-3 ? (double)r.output.size() / dec : 0.0;
    }
    while (!recent_done_.empty() && now - recent_done_.front().closed_us > kRecentDoneUs)
        recent_done_.pop_front();
    for (const DoneStat& ds : recent_done_) {
        if (n >= max) break;
        out[n++] = ds.stat;
    }
    std::sort(out, out + n, [](const ReqStat& a, const ReqStat& b) { return a.id < b.id; });
    return n;
}

/* ------------------------------------------------------------------ drafting */
/* The request's committed history: prompt, then output. */
static TokenSeq history_of(const Request& r) {
    return TokenSeq{ r.prompt.data(), (int64_t)r.prompt.size(), r.output.data(),
                     (int64_t)r.output.size() };
}

/* Prompt-lookup drafting: find where the last few committed tokens last occurred in the same
 * sequence and propose what followed. On code, diffs and JSON it is right often enough to pay,
 * and a wrong guess costs only bandwidth, since the verify still emits the target's token. Built
 * in rather than a plugin because there is no model to load and no extra forward pass.
 *
 * Longest pattern and most recent occurrence first: a longer match predicts better, and falling
 * back to shorter ones only on a miss keeps common bigrams from dragging acceptance down. A
 * declared draft head calls set_draft() before step(), so this only fills an empty proposal.
 *
 * The occurrence comes from the sequence's own index (ngram.h): O(pattern) a lookup, plus the
 * n-grams the last commit added, rather than a scan of the context. */
int Scheduler::draft_ngram(SchedReq& s, int depth, int* match) const {
    if (match) *match = -1;
    if (depth <= 0 || !s.req) return 0;
    const Request& r = *s.req;
    const TokenSeq seq = history_of(r);
    if (seq.size() < 2) return 0;
    if (depth > RAD_SCHED_MAX_SPEC) depth = RAD_SCHED_MAX_SPEC;
    if (!debug_oracle_.empty()) {
        /* The harness: ids n.. of the plain run's continuation, each replaced by its neighbour id
         * where a hash of (n, position) falls under the miss rate. */
        const int64_t n = seq.nb;
        int d = 0;
        for (; d < depth && n + d < (int64_t)debug_oracle_.size(); ++d) {
            uint64_t h = (uint64_t)(n * RAD_SCHED_MAX_SPEC + d + 1) * 0x9E3779B97F4A7C15ull;
            h ^= h >> 31;
            h *= 0xbf58476d1ce4e5b9ull;
            h ^= h >> 29;
            const bool miss = (double)(h >> 11) * 0x1.0p-53 < kDebugMiss;
            const int32_t t = debug_oracle_[(size_t)(n + d)];
            s.draft[d] = miss ? (int32_t)((t + 1) % (int32_t)prog_->meta.n_vocab) : t;
        }
        return d;
    }
    if (s.ngram_ix.owner() != r.id) s.ngram_ix.reset(r.id);
    return s.ngram_ix.propose(seq, cfg_.spec_ngram_min, cfg_.spec_ngram_max, depth, s.draft, match,
                              LookupGate::kLongMatch);
}

/* --draft-suffix: SuffixDecoding's chain for the sequence's committed history (suffix.h). */
int Scheduler::suffix_propose(SchedReq& s, int32_t* out, int* match) {
    if (match) *match = -1;
    if (!s.req) return 0;
    const Request& r = *s.req;
    const TokenSeq seq = history_of(r);
    const SuffixIndex::Out o =
        s.suffix_ix.propose(seq, r.id, cfg_.draft_suffix_min_match,
                            std::min({ cfg_.draft_suffix_max, (int)RAD_SCHED_MAX_SPEC,
                                       verify_rows_ - 1 }),
                            cfg_.draft_suffix_min_score, out);
    if (match && o.n > 0) *match = o.match;
    return o.n;
}

int Scheduler::lookup_into(SchedReq& s, int depth, int32_t* out, int* match, int match_cap) const {
    *match = 0;
    if (depth <= 0 || !s.req) return 0;
    const Request& r = *s.req;
    const TokenSeq seq = history_of(r);
    if (seq.size() < 2) return 0;
    if (depth > RAD_SCHED_MAX_SPEC) depth = RAD_SCHED_MAX_SPEC;
    if (s.ngram_ix.owner() != r.id) s.ngram_ix.reset(r.id);
    int m = -1;
    const int n = s.ngram_ix.propose(seq, cfg_.spec_ngram_min, cfg_.spec_ngram_max, depth, out, &m,
                                     match_cap);
    *match = n > 0 && m > 0 ? m : 0;
    return n;
}

/* ------------------------------------------------------------------ chunking */
int64_t Scheduler::chunk_end(const Request& r, int64_t n_target) const {
    if (rswa_windows_.empty() || !kv_->has_runtime_window(r.id)) return n_target;
    const int64_t prompt = (int64_t)r.prompt.size();
    return std::min(n_target, r.n_computed < prompt ? prompt : r.n_computed + 1);
}

/* A prefill chunk splits at the linear-state checkpoint interval so a checkpoint is always
 * written (spec §7.3; see scheduler.h).
 *
 * The checkpoint clamp comes before the quantum clamp. The interval is a multiple of the quantum,
 * so a chunk clamped to it is already aligned; in the other order a chunk past the checkpoint
 * would be rounded down and miss the boundary. */
int64_t Scheduler::plan_chunk(int64_t n_computed, int64_t n_target, int64_t budget,
                              int64_t* checkpoint_pos, int64_t keep_at, const Request* r) const {
    if (checkpoint_pos) *checkpoint_pos = -1;
    int64_t remaining = n_target - n_computed;
    if (remaining <= 0 || budget <= 0) return 0;

    int64_t want = remaining < budget ? remaining : budget;

    if (geo_.checkpoints() && geo_.exact) {
        /* --prefix-resume exact: checkpoints only where an idle cold prefill of this prompt starts
         * a chunk (ChunkGeometry::grid), so a hit that resumes at one recomputes the cold run's
         * own chunks. Splits at the interval and a span's end as nearest does (below). The tail
         * snapshot is at the start of the prompt's last chunk (tail_checkpoint), a boundary an
         * idle chunk already ends on, so it costs a copy and no step. A step that shares the
         * budget (another request, decode rows) may straddle it, and is split there. */
        const int64_t I = geo_.checkpoint_interval;
        const bool periodic = !geo_.window_ckpt || geo_.window_periodic;
        const int64_t next = periodic ? ((n_computed / I) + 1) * I : INT64_MAX;
        int64_t far = next;
        if (geo_.span > 1 && span_now_ && n_computed >= I && n_computed % I == 0)
            far = n_computed + geo_.span * I;
        if (n_computed + want > far)
            want = far - n_computed;
        else if (n_computed + want > next && n_computed + want < n_target)
            want = (n_computed + want) / I * I - n_computed;
        const int64_t tail = tail_checkpoint(n_target);
        if (tail > n_computed && n_computed + want >= tail) {
            want = tail - n_computed;
            if (checkpoint_pos) *checkpoint_pos = tail;
        } else if (periodic && (n_computed + want) % I == 0 && geo_.on_grid(n_computed + want)) {
            if (checkpoint_pos) *checkpoint_pos = n_computed + want;
        }
        /* A request's own checkpoint (Request::checkpoint_at), wherever it falls, as nearest
         * takes it: the head the request shares with others resumes there by design. */
        const int64_t keep = keep_at / geo_.quantum * geo_.quantum;
        if (keep > n_computed && keep <= n_computed + want && keep <= n_target) {
            want = keep - n_computed;
            if (checkpoint_pos) *checkpoint_pos = keep;
        }
    } else if (geo_.checkpoints()) {
        /* --prefix-resume nearest, or no prefix cache: interval checkpoints, and a tail snapshot
         * as deep in the prompt as the rules below allow. */
        const int64_t I = geo_.checkpoint_interval;
        int64_t next = ((n_computed / I) + 1) * I;      /* strictly after n_computed */
        /* Where a chat prompt's history ends (Request::history_end), on the quantum below it: the
         * next turn of the conversation parts from this prompt there, so a snapshot there is the
         * one it resumes from. It takes the tail snapshot's place (below): that one lies past the
         * history, inside the template's generation prompt, where only an identical prompt reaches
         * it, and as the session's deepest it would be the tip its retention keeps instead of this
         * one. It is taken where the tail would be (tail_checkpoint, at the history's end in place
         * of the prompt's): past the first interval and at least a quarter interval past the
         * interval snapshot below, or the snapshot slot a short prompt (a title or summary
         * request) takes evicts a long conversation's from the store, and a cut that gains little
         * costs a step. Either way no tail snapshot is taken past it. With the prefix cache on
         * (nothing else reads it) and --prefill-tail-snapshot on (an operator who turned the
         * tail's cut off turned this one off too). Not with a window snapshot, which keeps its own
         * margin inside its chunk, and not under exact (above), whose hits resume only on the cold
         * run's grid. */
        const bool chat = r && r->history_end > 0 && r->output.empty() && cfg_.prefix_cache &&
                          cfg_.prefill_tail_snapshot && !geo_.window_ckpt;
        const int64_t hist = chat ? std::max<int64_t>(tail_checkpoint(r->history_end), 0) : 0;
        int64_t hist_cut = hist;    /* 0 once it is taken inside the last chunk instead */
        if ((geo_.window_ckpt && !geo_.window_periodic) || (chat && next > r->history_end)) {
            /* An explicit tail-only policy should not pay for intermediate window copies or chunk
             * splits just to retire those snapshots; and a chat prompt's generation prompt does
             * not split or snapshot on an interval boundary past history_end. */
            next = INT64_MAX;
        }
        /* Otherwise a window keeps interval snapshots too (a tail-only one is unreachable after a
         * prompt edit; the ordinary retention policy bounds their storage), each splitting the
         * prefill at its boundary. The tail's is taken inside the chunk that carries it
         * (wtail below), so it splits nothing. */
        /* A span (ChunkGeometry::span) starts only on an interval boundary past the first
         * interval, and its chunk is the span's intervals in a row, each the piece a span of 1
         * makes a chunk of its own. Not from a prompt's start: the first interval may be served on
         * another path (QSA's dense attention below its exactness bound). Not from a tail
         * checkpoint: the pieces after it would no longer start on the interval. A chunk the
         * budget cuts short of the span's end steps back to the last boundary it crosses.
         * --prefill-span-first on spans from the prompt's start too: the first interval's rows
         * then read QSA's selection, which below the exactness bound holds the same keys as the
         * dense pass (summed in another order). */
        int64_t far = next;
        if (geo_.span > 1 && span_now_ && next < INT64_MAX) {
            if (n_computed % I == 0 && (n_computed >= I || cfg_.prefill_span_first))
                far = n_computed + geo_.span * I;
            else if (!geo_.exact && n_computed >= I && n_computed % I != 0)
                far = next + (geo_.span - 1) * I;
        }
        if (n_computed + want > far)
            want = far - n_computed;
        else if (n_computed + want > next && n_computed + want < n_target)
            want = std::min(n_computed + want, chat ? r->history_end : n_target) / I * I - n_computed;
        /* A window snapshot at the prompt's tail, a block short of its end (the next turn's
         * rendering may differ there), even where the prompt ends on an interval boundary. The
         * window's rows behind it are still held when the chunk ends (a window slides from a
         * step's first query, KVManager::recycle_window), so it is taken inside whichever chunk
         * carries that position, and the prompt is not split there: no extra step. It wins over
         * an interval snapshot at the same chunk's end, which lies past it. */
        const int64_t wtail = geo_.window_ckpt ? tail_checkpoint(n_target) : -1;
        if (wtail > n_computed && wtail <= n_computed + want) {
            if (checkpoint_pos) *checkpoint_pos = wtail;
        } else if ((geo_.window_ckpt && n_computed + want == next) ||
                   (!geo_.window_ckpt && (n_computed + want) % I == 0 &&
                    (!chat || n_computed + want <= r->history_end))) {
            if (checkpoint_pos) *checkpoint_pos = n_computed + want;
        } else if (n_computed + want == n_target) {
            /* Also one at the prompt's tail. The next turn resumes from the deepest snapshot
             * under its hit, which on the interval alone can be nearly an interval short of this
             * prompt's end, re-prefilled every turn. Linear state is what the chunk's last token
             * leaves, so the final chunk splits at the last quantum boundary and the remainder
             * (under a quantum) runs as the next step's chunk (tail_checkpoint decides when that
             * is worth it). A window's tail snapshot is taken above, inside its chunk. */
            /* A prefill alone in its spanned step whose plugin snapshots inside the step
             * (set_ckpt_inside) takes either snapshot below inside its last chunk, at the same
             * position, and runs to the prompt's end: the rows past it would otherwise be a step
             * of their own, which on a routed model reads nearly every expert for a few dozen
             * rows. Its tail snapshot splits nothing, so it is taken however few rows it lies
             * past the interval boundary below it (tail_checkpoint's in_step). */
            const bool inside = ckpt_inside_ && cfg_.prefill_tail_snapshot && geo_.span > 1 &&
                                span_now_ && cfg_.prefill_span > 1 && !geo_.window_ckpt;
            /* A history's end takes the tail's place, inside the last chunk as the tail would be,
             * by the in-step rule (then it cuts nothing, below), or as a cut (the loop at the end). */
            int64_t tail = -1;
            if (chat) {
                const int64_t h = inside ? tail_checkpoint(r->history_end, true) : hist;
                if (h > n_computed && h < n_computed + want) {
                    tail = h;
                    hist_cut = 0;
                }
            } else if (!geo_.window_ckpt) {
                tail = tail_checkpoint(n_target, inside);
            }
            if (inside && tail > n_computed) {
                if (checkpoint_pos) *checkpoint_pos = tail;
            } else if (inside && n_computed + want > next) {
                if (checkpoint_pos)
                    *checkpoint_pos = std::min(n_computed + want, chat ? r->history_end : n_target) / I * I;
            } else if (!cfg_.prefill_tail_snapshot) {
                /* --prefill-tail-snapshot off: neither cut below, so the last chunk runs to the
                 * prompt's end; its snapshot is kept where that end is the tail (no cut). */
                if (tail == n_target && tail > n_computed && checkpoint_pos) *checkpoint_pos = tail;
            } else if (tail > n_computed) {
                want = tail - n_computed;
                if (checkpoint_pos) *checkpoint_pos = tail;
            } else if (n_computed + want > next) {
                /* A spanned last chunk with no tail checkpoint still ends on the last boundary it
                 * crosses, where a span of 1 writes the prompt's deepest checkpoint, and the rest
                 * (under a quarter interval) is the next chunk; otherwise the next turn would
                 * resume up to an interval earlier. */
                want = std::min(n_computed + want, chat ? r->history_end : n_target) / I * I - n_computed;
                if (checkpoint_pos) *checkpoint_pos = n_computed + want;
            }
        }
        /* And one where the request asked (Request::checkpoint_at), on its quantum: the end of a
         * prefix other requests are about to start from. The history's end is kept beside it,
         * not in its place: the shared-head rule (admit_one) and the server's fan-out trunk set
         * checkpoint_at, and a chat request's head and history end are different points that
         * serve different requests. When --msg-boundary-ckpt is enabled, eligible message-boundary
         * hints join the same earliest-cut selection (strictly bounded and spaced by
         * msg_boundary_min_stride()). Whichever target this chunk crosses first cuts it; the next
         * chunk takes the following one. */
        int64_t best_cut = -1;
        auto consider_cut = [&](int64_t at) {
            if (at > n_computed && at <= n_computed + want && at <= n_target) {
                if (best_cut < 0 || at < best_cut) best_cut = at;
            }
        };
        consider_cut(hist_cut);
        consider_cut(keep_at / geo_.quantum * geo_.quantum);
        if (msg_boundary_ckpt_active() && r && r->n_msg_boundary_hints > 0 && r->output.empty()) {
            const int64_t min_s = msg_boundary_min_stride();
            const int64_t upper = chat ? (r->history_end / geo_.quantum * geo_.quantum) : n_target;
            int64_t prev_accepted = 0;
            for (int32_t hi = 0; hi < r->n_msg_boundary_hints && hi < Request::kMaxMsgBoundaryHints;
                 ++hi) {
                const int64_t aligned = r->msg_boundary_hints[hi] / geo_.quantum * geo_.quantum;
                if (aligned < min_s || aligned >= upper || aligned >= n_target) continue;
                if (upper - aligned < min_s) continue;
                if (aligned % I == 0 || aligned - (aligned / I * I) < min_s) continue;
                if (((aligned / I + 1) * I) - aligned < min_s) continue;
                if (prev_accepted > 0 && aligned - prev_accepted < min_s) continue;
                prev_accepted = aligned;
                consider_cut(aligned);
            }
        }
        if (best_cut > 0) {
            want = best_cut - n_computed;
            if (checkpoint_pos) *checkpoint_pos = best_cut;
        }
    }

    if (want < remaining) {
        /* A non-final chunk must end on a quantum boundary measured from the sequence origin,
         * or the next chunk hands the linear kernel a partial tile and attention a partial
         * block. The final chunk may be short. */
        const int64_t Q = geo_.quantum;
        int64_t end = n_computed + want;
        int64_t aligned = end / Q * Q;
        if (aligned <= n_computed) {
            if (checkpoint_pos) *checkpoint_pos = -1;
            return 0;                     /* the budget left cannot hold one quantum */
        }
        if (aligned < end) {
            want = aligned - n_computed;
            /* A checkpoint at the old end goes with it (the chunk that reaches it takes it); a
             * window's tail snapshot the trimmed chunk still carries stays, or the next chunk
             * would start past it and the prompt take none. */
            if (checkpoint_pos && *checkpoint_pos > aligned) *checkpoint_pos = -1;
        }
    }
    if (r) {
        const int64_t fit = bidi_fit(*r, n_computed, n_target, want, budget);
        /* A trimmed chunk keeps a window snapshot it still carries (as above); a grown one drops it. */
        if (fit != want && checkpoint_pos && (fit > want || *checkpoint_pos > n_computed + fit))
            *checkpoint_pos = -1;
        want = fit;
    }
    return want;
}

/* A chunk that ended inside a run read both ways would give the run's rows of this chunk keys the
 * next chunk writes. So it ends before the run, on a quantum (and before every run that lands in,
 * as a video's frames do); a chunk that starts at or inside the run (nothing fits before it) runs
 * to the run's end, rounded up to a quantum unless the sequence ends first, past every run that
 * lands in, or waits for a step that holds that. A run no step holds is cut where the chunk falls,
 * and its rows see the run up to the cut (RadBatch::bidi_used). */
int64_t Scheduler::bidi_fit(const Request& r, int64_t n_computed, int64_t n_target, int64_t want,
                            int64_t budget) const {
    if (!prog_ || !prog_->encoder.bidirectional || !r.media || want <= 0) return want;
    const mm::PromptMedia& pm = *r.media;
    const int64_t Q = std::max<int64_t>(geo_.quantum, 1);
    /* The run read both ways that a chunk ending at `end` would cut, or null. */
    auto cut = [&](int64_t end) -> const mm::RopeLayout::Run* {
        if (end >= n_target) return nullptr;
        const mm::RopeLayout::Run* run = pm.rope.run_at(end);
        if (!run || run->tok == end || pm.items[(size_t)run->item].item->kind == mm::Kind::Audio)
            return nullptr;
        return run;
    };
    int64_t end = n_computed + want;
    for (const mm::RopeLayout::Run* run = cut(end); run; run = cut(end)) {
        const int64_t before = (int64_t)run->tok / Q * Q;
        if (before <= n_computed) break;
        end = before;
    }
    if (!cut(end)) return end - n_computed;
    for (const mm::RopeLayout::Run* run = cut(end); run; run = cut(end))
        end = std::min<int64_t>(n_target, ((int64_t)run->tok + run->n + Q - 1) / Q * Q);
    if (end - n_computed <= budget) return end - n_computed;
    return end - n_computed > cfg_.max_tok ? want : 0;
}

/* The tail checkpoint of a `target`-token prompt, or -1. Under --prefix-resume exact, where its
 * last chunk starts (below). Under nearest, its last quantum boundary, only past the first
 * interval (a shorter prompt is cheap to redo) and only where it gains at least a quarter
 * interval over the interval checkpoint below it, which pays for the extra step; a window
 * snapshot follows its own rule (below). A snapshot taken inside the last chunk (`in_step`)
 * costs no step, only its copy, and is taken wherever it lies past the interval below it. */
int64_t Scheduler::tail_checkpoint(int64_t target, bool in_step) const {
    const int64_t I = geo_.checkpoint_interval, Q = geo_.quantum;
    if (I <= 0 || Q <= 0) return -1;
    if (geo_.exact) {
        /* --prefix-resume exact: where the prompt's last chunk starts on the resume grid, so an
         * exact repeat re-prefills that chunk as the cold run did, and an appended turn that chunk
         * and what it added. A window snapshot keeps nearest's margin (next comment): the grid
         * point under the end less a block. From the first interval on, as nearest's linear-state
         * rule (a window's lower floor, kWindowSnapshotMin, is nearest's only). */
        const int64_t margin = geo_.window_ckpt ? std::max<int64_t>(Q, 16) : 1;
        const int64_t t = geo_.grid_floor(target - margin);
        if (geo_.window_ckpt) return t >= I ? t : -1;
        return t > I ? t : -1;
    }
    const int64_t tail = target / Q * Q;
    /* A window snapshot is taken at the tail of a prompt, a block short of its end: the next turn
     * re-renders the last few tokens (the generation prompt is replaced by the reply), and a
     * snapshot past where the two renderings diverge is unreachable. Prompts that left fewer than
     * ~8 tokens in their last block always missed. It is taken where that position is at least
     * kWindowSnapshotMin, or an interval where that is lower: from a 528-token prompt at a quantum
     * of 16. The snapshot is the only way a hit resumes on a model whose windowed layers the cache
     * does not index, so the floor is low: copying the window out and back costs a few
     * milliseconds, recomputing the prompt a prefill. */
    if (geo_.window_ckpt) {
        const int64_t t = (target - std::max<int64_t>(Q, 16)) / Q * Q;
        return t >= std::min<int64_t>(I, kWindowSnapshotMin) ? t : -1;
    }
    if (in_step) return tail > I && tail % I != 0 ? tail : -1;
    return tail > I && tail - tail / I * I >= std::max<int64_t>(Q, I / 4) ? tail : -1;
}

/* ------------------------------------------------------------------ a prefill sharing a step */
void Scheduler::set_span_min(int64_t tokens) {
    span_min_ = tokens > 0 ? tokens : 0;
    if (geo_.span <= 1) return;
    if (cfg_.prefill_span_min >= 0) {
        /* The deployment's own bound (--prefill-span-min), whatever the experts' placement. */
        if (span_min_ > 0)
            RAD_INFO("scheduler: --prefill-span-min %lld: a prefill spans when it is %lld tokens "
                     "or longer", (long long)cfg_.prefill_span_min, (long long)span_min_);
        else
            RAD_INFO("scheduler: --prefill-span-min 0: every prefill alone in its step spans from "
                     "its second interval on");
    } else if (span_min_ > 0) {
        RAD_INFO("scheduler: --prefill-span: a prefill spans when it is %lld tokens or longer -- "
                 "routed experts are read from host memory, and the arena a spanned step takes is "
                 "room they lose for it", (long long)span_min_);
    }
}

void Scheduler::set_stage_rows(int64_t rows) {
    stage_rows_ = rows > 0 ? rows : 0;
    const int64_t n = cfg_.busy_prefill_chunk;
    if (n == 0) {
        RAD_INFO("scheduler: --busy-prefill-chunk off: a prefill chunk takes every token the step "
                 "has left, so decode rows behind it and requests waiting to start get none until "
                 "it ends");
        return;
    }
    const int64_t Q = std::max<int64_t>(geo_.quantum, 1);
    if (n > 0) {
        RAD_INFO("scheduler: --busy-prefill-chunk %lld: a prefill chunk sharing a step with other "
                 "work takes at most %lld tokens of it", (long long)n, (long long)(n / Q * Q));
        if (stage_rows_ > 0 && n < stage_rows_)
            RAD_WARN("scheduler: --busy-prefill-chunk %lld is under the %lld-token step the prefill "
                     "stager overlaps at: a held-back chunk alone reads every routed layer's "
                     "pooled experts synchronously, which slows a long prefill far more than the "
                     "smaller step saves", (long long)n, (long long)stage_rows_);
        return;
    }
    RAD_INFO("scheduler: --busy-prefill-chunk auto: a prefill chunk sharing a step leaves decode "
             "rows and waiting requests their room and keeps at least %lld tokens%s",
             (long long)std::max(Q, stage_rows_ / Q * Q),
             stage_rows_ > 0 ? " (the prefill stager's smallest pass)" : "");
}

/* How much of the step a prefill chunk may take when other work wants in.
 *
 * Uncapped, a prefill row takes every token the step has left, and on a prompt of a few hundred
 * thousand tokens that lasts a minute or more, during which decode rows behind it get nothing and
 * admission never runs. The cap leaves `reserve` (computed by step()) and never goes under the
 * floor: the smallest step the prefill stager overlaps, rounded down to the quantum, or one
 * quantum with no stager. A smaller step reads every routed layer's pooled experts
 * synchronously, which costs a long prefill far more than sharing saves.
 *
 * Chunks end on the checkpoint interval (plan_chunk), so a chunk held short leaves a remainder,
 * about the size of the reserve, as the next step's whole chunk. When that would be under the
 * floor, the interval is split into two chunks at or above the floor instead. */
int64_t Scheduler::busy_cap(int64_t n_computed, int64_t n_target, int64_t budget,
                            int64_t reserve, bool shared, bool rows_only,
                            int64_t mixed_target_shares, int64_t mixed_target_decode_reserve) const {
    const int64_t mode = cfg_.busy_prefill_chunk;
    if (budget <= 0) return budget;
    const int64_t Q = std::max<int64_t>(geo_.quantum, 1);
    /* Long-prefill fair share (vLLM's long_prefill_token_threshold), applied to whatever cap the
     * rest of this function settles on: when another request is eligible and this one would take a
     * big chunk, hold it to N, floored by the fair share of the token budget. A lone prefill still
     * gets the whole budget, so TTFT does not suffer when there is nobody to starve. Off (0), this
     * is the plain clamp. */
    const auto finish = [&](int64_t cap) -> int64_t {
        const int64_t long_thr = cfg_.long_prefill_token_threshold;
        const int64_t eligible = (int64_t)running_.size() + (int64_t)waiting_.size();
        if (long_thr > 0 && eligible > 1 && n_target - n_computed > long_thr)
            cap = std::min(cap, std::max(long_thr, budget / eligible));
        return std::min(std::max(cap, Q), budget);
    };
    if (mode == 0 && !mixed_target_active_) return finish(budget);
    /* Auto holds a chunk back only for work that would otherwise get nothing this step: rows
     * behind it, or a request waiting to start. Rows planned ahead of it are in the step anyway.
     * An explicit N trades prefill speed for every other row's latency, so it applies whenever
     * the chunk shares the step. */
    if (reserve <= 0 && !(mode > 0 && shared) && !(mixed_target_active_ && shared)) return finish(budget);
    reserve = std::max<int64_t>(reserve, 0);

    int64_t cap = mode == 0 ? budget : budget - reserve;
    if (mode > 0) {
        /* The operator's number, with no floor; set_stage_rows warns when it is under the
         * stager's step. */
        cap = std::min(cap, mode);
    } else if (mode < 0) {
        const int64_t floor = std::max(Q, stage_rows_ / Q * Q);
        cap = std::max(cap, floor);
        const int64_t remaining = n_target - n_computed;
        int64_t span = remaining;                       /* where this run of chunks must end */
        if (geo_.checkpoints() && !geo_.window_ckpt) {
            const int64_t I = geo_.checkpoint_interval;
            span = std::min(span, ((n_computed / I) + 1) * I - n_computed);
        }
        /* ...but not for decode rows alone: their reserve is a few tokens, so the chunk ends a
         * quantum short and the next step finishes the interval, a step pair a prefill already
         * runs when decode rows are ahead of it. Halving would hold a long prompt to
         * half-interval chunks while anything decodes behind it, which costs more. The split is
         * for a share (a waiting request, another prefill), which lasts a step or two. */
        if (!rows_only && cap < span && span - cap < floor && span - floor >= floor)
            cap = span - floor;
    }
    /* Apply the decoder reservation after the auto staging floor. Otherwise the floor can raise
     * a reduced cap back to the whole budget, exclude the decoder, and prevent feedback. */
    if (mixed_target_active_ && mixed_target_decode_reserve > 0)
        cap = std::min(cap, budget - mixed_target_decode_reserve);
    if (mixed_target_active_ && mixed_target_.cap() > 0) {
        mixed_target_shares = std::max<int64_t>(0, mixed_target_shares);
        /* Share the aggregate allowance evenly among this prefill and those expected later in
         * the step. Stable queue order must not let the first request consume the cap while the
         * others receive only a minimum quantum on every step. If the learned cap cannot hold
         * one quantum apiece, the effective allowance grows just enough to make progress; this
         * may miss an impossible target, but it cannot silently starve a queued prompt. */
        const int64_t floor = mixed_target_prefill_planned_ + (mixed_target_shares + 1) * Q;
        const int64_t allowance = std::max(mixed_target_.cap(), floor);
        const int64_t left = std::max<int64_t>(0, allowance - mixed_target_prefill_planned_);
        const int64_t participants = mixed_target_shares + 1;
        const int64_t fair = left / participants / Q * Q;
        if (fair < Q || cap < Q) return 0;
        cap = std::min(cap, fair);
    }
    return finish(cap);
}

/* ------------------------------------------------------------------ decode-only steps */
/* How many decode-only steps follow a chunk that ran beside decoding sequences
 * (--prefill-interleave). N as given; under auto, as many as fit in Config::prefill_interleave_share of a chunk
 * step's measured time at a decode step's, so the prefill gives up at most a fifth of its rate
 * (a quarter of a chunk step) however many sequences decode, and the decoders get the steps that
 * share buys: several where decode steps are cheap beside the chunk, none where one costs more
 * than a quarter of it (they still ride every chunk). One until both costs are measured, which
 * takes the first decode-only step. Both are wall times read off step_finished, so under auto
 * which steps carry a chunk follows the device's timing and differs from run to run; a number
 * schedules the same steps every time. */
void Scheduler::step_cost_locked(bool chunk, double seconds) {
    double& ema = chunk ? ema_chunk_s_ : ema_decode_s_;
    ema = ema > 0.0 ? ema + kInterleaveEma * (seconds - ema) : seconds;
}

void Scheduler::note_step_cost(bool chunk, double seconds) {
    std::lock_guard<std::mutex> lk(mu_);
    if (seconds > 0) step_cost_locked(chunk, seconds);
}

int64_t Scheduler::interleave_steps_for(double chunk_s) const {
    if (cfg_.prefill_interleave >= 0) return cfg_.prefill_interleave;
    if (chunk_s <= 0.0 || ema_decode_s_ <= 0.0) return 1;
    const double n = cfg_.prefill_interleave_share * chunk_s / ema_decode_s_;
    return n >= (double)kInterleaveAutoMax ? kInterleaveAutoMax : (int64_t)n;
}

int64_t Scheduler::interleave_steps() const {
    return interleave_steps_for(ema_chunk_s_);
}

/* ------------------------------------------------------------------ preemption */
Scheduler::PreemptResult Scheduler::preempt_back() {
    int32_t slot = running_.back();
    SchedReq& s = *reqs_[(size_t)slot];
    if (s.export_busy()
#ifdef RAD_OMNI_ONLY
        || s.coproc_waiting
#endif
    ) return PreemptResult::Skipped;
    Request& r = *s.req;

    /* Preemption by recompute: the blocks go back and the request restarts from zero. Its output
     * is the tail of its token sequence, so it simply re-prefills prompt ++ output. What it computed
     * is published first: the recompute adopts it from the cache, and under pressure the cache gives
     * the blocks back (the newest entries last). */
    const bool published = publish_prefix(s);
    if (!published) m_.preempted_tokens += r.n_computed;
    export_end(s);
    kv_->preempt(r.id);
    drop_card(s);
    r.n_computed = 0;
    r.n_cached = 0;
    s.attn_cached = 0;
    s.attn_cached_mask = 0;
    if (s.lpm_armed_ckpt) {
        r.checkpoint_at = 0;
        s.lpm_armed_ckpt = false;
    }
    s.lpm_publish_at = 0;
    s.lpm_publish_max = 0;
    s.lpm_published_at = 0;
    s.lpm_defer_steps = 0;
    s.lpm_defer_step = 0;
    s.lpm_cached_leader_id = 0;
    s.lpm_cached_shared = 0;
    s.lpm_deferred = false;
    s.hit_msg_boundary = false;
    r.n_accepted = 0;
    r.state = ReqState::Preempted;
    s.preempted_us = mono_us();
    server::sink_preempted(r.sink);
    s.drafter_reset();
    /* Also clear the request's own window. The sampler stages 1 + Request::n_draft rows
     * (Sampler::build_step), and a drafter may have set it for the step this preemption removed;
     * left standing, the recompute's first sampled step stages rows its batch lacks and every
     * later request in the step samples another's logits row. */
    r.n_draft = 0;
    r.draft = nullptr;
    r.draft_suffix = false;
    r.draft_grammar_jump = false;
    s.running = false;
    s.cache_skips = 0;
    s.probe_gen = 0;
    s.probe_hit_cached = 0;

    running_.pop_back();
    queue_insert(waiting_, slot);   /* original arrival -> the front of its priority class */
    ++m_.preemptions;
    return published ? PreemptResult::PreemptedPublished : PreemptResult::Preempted;
}

float Scheduler::cached_kv_utilisation() const {
    if (!kv_) return 0.0f;
    float worst = 0.0f;
    auto check_group = [&](int32_t g) {
        if (g < 0 || (size_t)g >= kvgeom_.g.size() || !kvgeom_.g[(size_t)g].paged) return;
        const int64_t tot = kv_->total_blocks(g);
        if (tot <= 0) return;
        const int64_t free_b = std::clamp<int64_t>(kv_->free_blocks(g), 0, tot);
        const float util = 1.0f - (float)free_b / (float)tot;
        if (util > worst) worst = util;
    };
    if (pc_ && !pc_->cached_groups().empty()) {
        for (int32_t g : pc_->cached_groups()) check_group(g);
    } else {
        for (int32_t g = 0; g < (int32_t)kvgeom_.g.size(); ++g) check_group(g);
    }
    return worst;
}

bool Scheduler::media_ready_for_hit(const Request& r, int32_t hit) const {
    if (!r.media) return true;
    const mm::PromptMedia& pm = *r.media;
    const int32_t safe_hit =
        (cfg_.prefix_cache_media_skip && hit > 0) ? media_prefix_safe_reuse(pm, hit) : 0;
    for (size_t pi = 0; pi < pm.items.size(); ++pi) {
        const mm::Item* it = pm.items[pi].item.get();
        if (!it || it->encoded) continue;
        if (safe_hit > 0 && media_item_covered(pm, pi, safe_hit)) continue;
        if (enc_cache_ && prog_) {
            const bool audio = it->kind == mm::Kind::Audio;
            const RadEncoderDecl& enc = audio ? prog_->audio_encoder : prog_->encoder;
            const bool ds41_scoped = !audio && ds41vision::budget() && !it->types.empty() &&
                                     enc.span_rows && enc.patch_dim == 592;
            if (!ds41_scoped) {
                const std::string& enc_name = audio ? prog_->audio_encoder_name : prog_->encoder_name;
                const mm::EncoderCacheKey key = mm::EncoderCache::make_key(*it, enc, enc_name);
                if (key.valid_key() && enc_cache_->contains(key)) continue;
            }
        }
        return false;
    }
    return true;
}

int64_t Scheduler::msg_boundary_min_stride() const {
    const int64_t Q = std::max<int64_t>(geo_.quantum, 1);
    const int64_t I = geo_.checkpoint_interval;
    if (I <= 0) return Q;
    const int64_t quarter = std::max<int64_t>(Q, (I / 4) / Q * Q);
    const int64_t floor_gap = std::min<int64_t>(kSharedHeadMin, quarter);
    return std::max<int64_t>(Q, (floor_gap / Q) * Q);
}

bool Scheduler::is_msg_boundary_pos(const Request& r, int64_t pos) const {
    if (!msg_boundary_ckpt_active() || !r.output.empty() ||
        r.n_msg_boundary_hints <= 0 || pos <= 0 || geo_.quantum <= 0)
        return false;
    const int64_t I = geo_.checkpoint_interval;
    const int64_t Q = geo_.quantum;
    const int64_t min_s = msg_boundary_min_stride();
    const int64_t n_target = (int64_t)r.prompt.size();
    const bool chat = r.history_end > 0 && cfg_.prefill_tail_snapshot;
    const int64_t upper = chat ? (r.history_end / Q * Q) : n_target;
    int64_t prev_accepted = 0;
    for (int32_t hi = 0; hi < r.n_msg_boundary_hints && hi < Request::kMaxMsgBoundaryHints; ++hi) {
        const int64_t aligned = r.msg_boundary_hints[hi] / Q * Q;
        if (aligned < min_s || aligned >= upper || aligned >= n_target) continue;
        if (upper - aligned < min_s) continue;
        if (aligned % I == 0 || aligned - (aligned / I * I) < min_s) continue;
        if (((aligned / I + 1) * I) - aligned < min_s) continue;
        if (prev_accepted > 0 && aligned - prev_accepted < min_s) continue;
        prev_accepted = aligned;
        if (aligned == pos) return true;
    }
    return false;
}

bool Scheduler::lpm_sibling_eligible() const {
    if (cfg_.lpm_sibling_window <= 1 || !cfg_.prefix_cache || !pc_ ||
        throughput() || !rswa_windows_.empty() || hit_holes_trunk_)
        return false;
    if ((has_linear_state_ || hit_needs_window_) &&
        (!geo_.checkpoints() || cfg_.checkpoint_slots == 0))
        return false;
    if (hit_needs_window_ && (!kv_ || !kv_->has_window_snapshot()))
        return false;
    return true;
}

int64_t Scheduler::lpm_prefix_align() const {
    if (!pc_) return 0;
    const std::vector<int32_t>& cg = pc_->cached_groups();
    if (cg.empty()) return 0;
    int64_t entry_bs = 1;
    for (int32_t g : cg) {
        if (g < 0 || (size_t)g >= kvgeom_.g.size()) return 0;
        const int64_t bs = kvgeom_.g[(size_t)g].block_size;
        if (bs <= 0) return 0;
        entry_bs = std::lcm(entry_bs, bs);
    }
    if (geo_.checkpoints() && geo_.quantum > 0)
        return std::lcm(entry_bs, geo_.quantum);
    if (geo_.exact && geo_.grid > 0)
        return std::lcm(entry_bs, geo_.grid);
    return entry_bs;
}

int32_t Scheduler::lpm_effective_hit(const Request& r, int32_t raw_hit) const {
    int32_t h = (r.media && raw_hit > 0) ? media_prefix_safe_reuse(*r.media, raw_hit) : raw_hit;
    if (geo_.exact && !geo_.checkpoints() && geo_.grid > 0 && h > 0)
        h = (int32_t)geo_.grid_floor(h);
    return h;
}

bool Scheduler::pos_is_guaranteed_ckpt(const Request& r, int64_t pos) const {
    if (!geo_.checkpoints() || pos <= 0 || pos >= (int64_t)r.prompt.size()) return false;
    if (is_msg_boundary_pos(r, pos)) return true;
    const int64_t I = geo_.checkpoint_interval;
    const bool periodic = (!geo_.window_ckpt || geo_.window_periodic) && I > 0;
    const bool chat = r.history_end > 0 && r.output.empty() && cfg_.prefix_cache &&
                      cfg_.prefill_tail_snapshot && !geo_.window_ckpt;
    if (periodic && pos % I == 0) {
        if (geo_.exact) return geo_.on_grid(pos);
        if (geo_.window_ckpt) {
            const int64_t wtail = tail_checkpoint((int64_t)r.prompt.size());
            if (wtail > 0 && pos > wtail) return false;
        }
        if ((!chat || pos <= r.history_end) && (geo_.span <= 1 || cfg_.prefill_span <= 1))
            return true;
    }
    if (!geo_.exact && chat) {
        const int64_t hist = std::max<int64_t>(tail_checkpoint(r.history_end), 0);
        if (hist > 0 && hist == pos) return true;
    }
    return false;
}

bool Scheduler::leader_can_deliver_locked(const LpmLeaderInfo& li, int64_t shared) const {
    if (li.slot < 0 || (size_t)li.slot >= reqs_.size()) return false;
    const SchedReq& ls = *reqs_[(size_t)li.slot];
    if (!ls.req || ls.req->n_computed >= shared || shared <= 0) return false;
    if (!geo_.checkpoints()) return true;
    const Request& lr = *ls.req;
    /* If the leader already has a planned chunk in this step reaching or crossing `shared`,
     * it can deliver `shared` iff that chunk actually takes a checkpoint at `shared`. */
    if (ls.entry >= 0 && (size_t)ls.entry < plan_.e.size()) {
        const StepEntry& le = plan_.e[(size_t)ls.entry];
        const int64_t end_after = (int64_t)le.ctx_len + le.n_tokens;
        if (end_after >= shared) {
            return le.ckpt_slot >= 0 && le.ckpt_tok >= 0 &&
                   (int64_t)le.ctx_len + le.ckpt_tok + 1 == shared;
        }
    }
    /* Leader will reach `shared` on a future step: allow deferral only if the leader can be
     * armed at `shared`, already targets `shared`, or is guaranteed to checkpoint at `shared`. */
    const int64_t active_ckpt =
        (lr.checkpoint_at > 0 && geo_.quantum > 0)
            ? (lr.checkpoint_at / geo_.quantum * geo_.quantum)
            : 0;
    if (lr.checkpoint_at == 0 || (ls.lpm_armed_ckpt && active_ckpt <= lr.n_computed))
        return true;
    if (active_ckpt == shared) return true;
    return pos_is_guaranteed_ckpt(lr, shared);
}

int64_t Scheduler::lpm_min_shared(int64_t align) const {
    if (align <= 0) return 0;
    if (geo_.checkpoints() && geo_.checkpoint_interval > 0) {
        const int64_t quarter = std::max<int64_t>(align, (geo_.checkpoint_interval / 4) / align * align);
        const int64_t gap = std::min<int64_t>(kSharedHeadMin, quarter);
        return std::max<int64_t>(align, (gap / align) * align);
    }
    return std::max<int64_t>(align, ((int64_t)64 + align - 1) / align * align);
}

uint64_t Scheduler::lpm_head_hash_of(SchedReq& s, int64_t align) const {
    if (s.lpm_head_align == (int32_t)align && s.lpm_head_hash != 0) return s.lpm_head_hash;
    if (!s.req || align <= 0 || (int64_t)s.req->prompt.size() < align) return 0;
    uint64_t h = 0x243f6a8885a308d3ull ^ ((uint64_t)align * 0x9e3779b97f4a7c15ull);
    const int32_t* p = s.req->prompt.data();
    for (int64_t i = 0; i < align; ++i) {
        h ^= (uint64_t)(uint32_t)p[i] + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        h *= 0xbf58476d1ce4e5b9ull;
    }
    h ^= h >> 31;
    if (h == 0) h = 1;
    s.lpm_head_hash = h;
    s.lpm_head_align = (int32_t)align;
    return h;
}

int64_t Scheduler::sibling_shared_prefix(SchedReq& a, SchedReq& b, int64_t align) const {
    if (!a.req || !b.req || align <= 0) return 0;
    const Request& ra = *a.req;
    const Request& rb = *b.req;
    /* Lossless prefix-cache namespace isolation: LoRA, control vectors, CAST suppression,
     * embeddings, and disaggregated parcels must never be paired as cache siblings. */
    if (ra.embed || rb.embed || ra.parcel_in || rb.parcel_in || ra.parcel_out || rb.parcel_out)
        return 0;
    if (ra.lora_uid != rb.lora_uid || ra.cvec_salt != rb.cvec_salt ||
        ra.npack_salt != rb.npack_salt || ra.npack_req_mask != rb.npack_req_mask ||
        ra.npack_req_explicit != rb.npack_req_explicit ||
        ra.sp.use_control_vector != rb.sp.use_control_vector ||
        ra.use_cast != rb.use_cast || ra.cast_suppress_steer != rb.cast_suppress_steer ||
        ra.cast_tools_neutral != rb.cast_tools_neutral)
        return 0;
    const int64_t lim = std::min((int64_t)ra.prompt.size(), (int64_t)rb.prompt.size()) - 1;
    const int64_t max_pos = (lim / align) * align;
    if (max_pos < align) return 0;
    if (lpm_head_hash_of(a, align) != lpm_head_hash_of(b, align)) return 0;

    int64_t matched = 0;
    while (matched + align <= max_pos) {
        if (std::memcmp(ra.prompt.data() + matched, rb.prompt.data() + matched,
                        (size_t)align * sizeof(int32_t)) != 0)
            break;
        matched += align;
    }
    if (matched <= 0) return 0;

    /* Exact multimodal content-key verification: placeholder token IDs are identical across
     * distinct images, so clamp at the earliest differing media span and rewind bidirectional
     * vision runs identically to admit_one(). */
    if (ra.media || rb.media) {
        if (!ra.media || !rb.media) {
            const mm::PromptMedia& pm = ra.media ? *ra.media : *rb.media;
            for (const mm::RopeLayout::Run& run : pm.rope.runs) {
                if ((int64_t)run.tok < matched) matched = (int64_t)run.tok;
            }
        } else {
            const mm::PromptMedia& pa = *ra.media;
            const mm::PromptMedia& pb = *rb.media;
            const size_t na = pa.rope.runs.size();
            const size_t nb = pb.rope.runs.size();
            size_t ia = 0, ib = 0;
            while (ia < na || ib < nb) {
                const bool ha = ia < na && (int64_t)pa.rope.runs[ia].tok < matched;
                const bool hb = ib < nb && (int64_t)pb.rope.runs[ib].tok < matched;
                if (!ha && !hb) break;
                if (!ha || !hb) {
                    const int64_t t = ha ? (int64_t)pa.rope.runs[ia].tok
                                         : (int64_t)pb.rope.runs[ib].tok;
                    if (t < matched) matched = t;
                    break;
                }
                const mm::RopeLayout::Run& rna = pa.rope.runs[ia];
                const mm::RopeLayout::Run& rnb = pb.rope.runs[ib];
                if (rna.item < 0 || (size_t)rna.item >= pa.items.size() ||
                    !pa.items[(size_t)rna.item].item ||
                    rnb.item < 0 || (size_t)rnb.item >= pb.items.size() ||
                    !pb.items[(size_t)rnb.item].item) {
                    const int64_t t = std::min<int64_t>(rna.tok, rnb.tok);
                    if (t < matched) matched = t;
                    break;
                }
                const mm::Item& ita = *pa.items[(size_t)rna.item].item;
                const mm::Item& itb = *pb.items[(size_t)rnb.item].item;
                if (rna.tok != rnb.tok || rna.n != rnb.n || rna.row0 != rnb.row0 ||
                    ita.key_hi != itb.key_hi || ita.key_lo != itb.key_lo) {
                    const int64_t t = std::min<int64_t>(rna.tok, rnb.tok);
                    if (t < matched) matched = t;
                    break;
                }
                ++ia;
                ++ib;
            }
            if (matched > 0) {
                matched = media_prefix_safe_reuse(pa, (int32_t)matched);
                matched = media_prefix_safe_reuse(pb, (int32_t)matched);
            }
        }
        matched = (matched / align) * align;
    }
    return matched;
}

Scheduler::CacheWindowResult Scheduler::apply_cache_aware_window(size_t* step_new_probes) {
    CacheWindowResult res;
    cache_win_.clear();
    cache_win_pos_.clear();
    const bool lpm_mode = lpm_sibling_eligible();
    const bool legacy_mode = cfg_.cache_aware_window > 1;
    if (throughput() || (!lpm_mode && !legacy_mode) || !cfg_.prefix_cache || !pc_ ||
        waiting_.size() <= 1)
        return res;
    if (!lpm_mode && cached_kv_utilisation() < (float)cfg_.cache_aware_threshold)
        return res;
    res.lpm_mode = lpm_mode;

    const uint64_t gen = pc_->cache_generation();
    size_t local_probes = 0;
    size_t& new_probes = step_new_probes ? *step_new_probes : local_probes;
    auto probe_of = [&](SchedReq& sk, int32_t* out_hit) -> bool {
        if (gen != 0 && sk.probe_gen == gen) {
            *out_hit = sk.probe_hit_cached;
            return true;
        }
        if (new_probes >= kMaxNewProbesPerStep) return false;
        const int32_t h = pc_->probe_hit(*sk.req);
        ++m_.cache_aware_probes;
        ++new_probes;
        if (gen != 0) {
            sk.probe_gen = gen;
            sk.probe_hit_cached = h;
        }
        *out_hit = h;
        return true;
    };
    enum class MediaCheck { Ready, Blocked, BudgetExhausted };
    auto check_media = [&](SchedReq& sk, int32_t* out_hit, bool* probed) -> MediaCheck {
        if (!sk.req || !sk.req->media) return MediaCheck::Ready;
        if (media_waiting_queued(sk)) return MediaCheck::Blocked;
        bool any_unencoded = false;
        for (const mm::Placed& p : sk.req->media->items) {
            if (p.item && !p.item->encoded) { any_unencoded = true; break; }
        }
        if (!any_unencoded) return MediaCheck::Ready;
        if (!*probed) {
            if (!probe_of(sk, out_hit)) return MediaCheck::BudgetExhausted;
            *probed = true;
        }
        return media_ready_for_hit(*sk.req, *out_hit) ? MediaCheck::Ready : MediaCheck::Blocked;
    };

    /* Skip leading media-unready or restoring fresh waiters without side effects so they keep
     * their place waiting on the encoder/host-tier restore without disabling the window or
     * accumulating skips. Cap total scanned slots to keep step-path work O(window).
     * Never skip a preempted request: preempted recomputes keep strict priority. */
    const size_t win_cap = (size_t)std::max(lpm_mode ? cfg_.lpm_sibling_window : (int64_t)0,
                                            legacy_mode ? cfg_.cache_aware_window : (int64_t)0);
    const size_t lead_limit = std::min<size_t>(waiting_.size(), win_cap * 2);
    size_t win_start = 0;
    int32_t s0_hit = 0;
    bool s0_probed = false;
    while (win_start < lead_limit) {
        SchedReq& sw = *reqs_[(size_t)waiting_[win_start]];
        if (!sw.req || sw.req->state != ReqState::Waiting || sw.req->n_computed != 0)
            return res;
        if (sw.restoring) { ++win_start; continue; }
        int32_t h = 0;
        bool p = false;
        const MediaCheck mc = check_media(sw, &h, &p);
        if (mc == MediaCheck::BudgetExhausted) return res;
        if (mc == MediaCheck::Ready) {
            s0_hit = h;
            s0_probed = p;
            break;
        }
        ++win_start;
    }
    if (win_start >= lead_limit || win_start + 1 >= waiting_.size()) return res;

    const int64_t max_skips = std::max<int64_t>(1, cfg_.cache_aware_max_skips);
    const SchedReq& s0 = *reqs_[(size_t)waiting_[win_start]];
    if (s0.cache_skips >= max_skips) return res;
    if (lpm_mode && cfg_.sched_max_wait_ms > 0) {
        const int64_t wait_us = mono_us() - s0.wait_since_us();
        if (wait_us > 0 && wait_us / 1000 >= cfg_.sched_max_wait_ms) return res;
    }

    const int prio0 = s0.req->priority;

    /* Compute live running block usage once per FULL paged KV group for this step, then check
     * whether each younger candidate's uncached prompt blocks can plausibly fit alongside
     * currently running sequences (even assuming full cache reclamation). */
    if (kv_) {
        for (size_t gi = 0; gi < kvgeom_.g.size(); ++gi) {
            const KVGeom::G& g = kvgeom_.g[gi];
            if (g.kind != RAD_KV_FULL || !g.paged || g.block_size <= 0) {
                cache_live_used_[gi] = 0;
                continue;
            }
            int64_t live_used = 0;
            for (int32_t rs : running_) {
                const SchedReq& rr = *reqs_[(size_t)rs];
                if (!rr.req) continue;
                live_used += (int64_t)kv_->block_table(rr.req->id, (int32_t)gi).size();
                live_used += blocks_still_needed(*rr.req, (int32_t)gi, g.block_size);
            }
            cache_live_used_[gi] = live_used;
        }
    }
    auto can_plausibly_fit = [&](const SchedReq& sk, int32_t hit_tok) -> bool {
        if (!kv_ || !sk.req) return true;
        const int64_t need_tok = std::max<int64_t>(1, sk.seq_len() + 1 - (int64_t)hit_tok);
        for (size_t gi = 0; gi < kvgeom_.g.size(); ++gi) {
            const KVGeom::G& g = kvgeom_.g[gi];
            if (g.kind != RAD_KV_FULL || !g.paged || g.block_size <= 0)
                continue;
            const int64_t tot = kv_->total_blocks((int32_t)gi);
            if (tot <= 0) continue;
            const int64_t cand_fresh = (need_tok + g.block_size - 1) / g.block_size;
            if (cache_live_used_[gi] + cand_fresh > tot) return false;
        }
        return true;
    };

    bool needs_reorder = false;
    int32_t min_seen = INT32_MAX;
    const size_t scan_limit = std::min<size_t>(waiting_.size(), win_start + win_cap * 2);
    for (size_t i = win_start; i < scan_limit && cache_win_.size() < win_cap; ++i) {
        const int32_t slot = waiting_[i];
        SchedReq& sk = *reqs_[(size_t)slot];
        if (!sk.req || sk.req->state != ReqState::Waiting || sk.req->n_computed != 0 ||
            sk.req->priority != prio0 || sk.cache_skips >= max_skips)
            break;
        if (sk.restoring) continue;
        int32_t hit = 0;
        bool probed = false;
        if (i == win_start) {
            hit = s0_hit;
            probed = s0_probed;
        } else {
            const MediaCheck mc = check_media(sk, &hit, &probed);
            if (mc == MediaCheck::BudgetExhausted) break;
            if (mc == MediaCheck::Blocked) continue;
        }
        if (!probed && !probe_of(sk, &hit)) break;
        /* Apply bidirectional media boundary rewind (and --prefix-resume exact grid floor in LPM
         * mode) so ranking and fit checks match the prefix hit admit_one() can actually reuse. */
        const int32_t safe_hit = lpm_mode
            ? lpm_effective_hit(*sk.req, hit)
            : ((sk.req->media && hit > 0) ? media_prefix_safe_reuse(*sk.req->media, hit) : hit);
        /* Do not promote a younger candidate that cannot possibly fit alongside running_. */
        const int32_t eff_hit =
            (!cache_win_.empty() && safe_hit > 0 && !can_plausibly_fit(sk, safe_hit)) ? 0
                                                                                      : safe_hit;
        if (eff_hit > min_seen) needs_reorder = true;
        if (eff_hit < min_seen) min_seen = eff_hit;
        CacheWindowEntry entry;
        entry.slot = slot;
        entry.hit = eff_hit;
        entry.orig_idx = (uint32_t)cache_win_.size();
        cache_win_.push_back(entry);
        cache_win_pos_.push_back(i);
    }
    if (cache_win_.size() <= 1) return res;

    if (!lpm_mode) {
        if (!needs_reorder) return res;
        /* Use std::sort with original window index tie-breaker (zero heap allocation, unlike
         * std::stable_sort which invokes get_temporary_buffer / operator new). */
        std::sort(cache_win_.begin(), cache_win_.end(),
                  [](const CacheWindowEntry& a, const CacheWindowEntry& b) {
                      if (a.hit != b.hit) return a.hit > b.hit;
                      return a.orig_idx < b.orig_idx;
                  });
        res.start = cache_win_pos_.front();
        res.end   = cache_win_pos_.back() + 1;
        res.orig_front_slot = waiting_[cache_win_pos_.front()];
        for (size_t i = 0; i < cache_win_.size(); ++i)
            waiting_[cache_win_pos_[i]] = cache_win_[i].slot;
        return res;
    }

    /* Sibling-Aware Bounded-Window LPM grouping: identify groups of waiting requests sharing an
     * uncached prefix (exact token-ID + media match) that is not already being prefilled by an
     * active running leader. The earliest-arrival member of each group becomes its leader and is
     * armed with `sibling_pos` so it publishes the shared prefix (and its checkpoint on hybrid
     * models) as soon as it finishes that prefix. */
    const int64_t align = lpm_prefix_align();
    const int64_t min_shared = lpm_min_shared(align);
    if (align > 0 && min_shared > 0) {
        auto covered_by_running_leader = [&](SchedReq& sk, int32_t cur_hit) -> bool {
            if (sk.lpm_cached_leader_id != 0) {
                for (const LpmLeaderInfo& li : lpm_leaders_) {
                    const SchedReq& ls = *reqs_[(size_t)li.slot];
                    if (!ls.req || ls.req->id != sk.lpm_cached_leader_id) continue;
                    const int64_t sh = sk.lpm_cached_shared;
                    if (sh >= min_shared && sh - cur_hit >= min_shared &&
                        leader_can_deliver_locked(li, sh))
                        return true;
                    break;
                }
            }
            for (const LpmLeaderInfo& li : lpm_leaders_) {
                SchedReq& ls = *reqs_[(size_t)li.slot];
                if (!ls.req) continue;
                const int64_t sh = sibling_shared_prefix(ls, sk, align);
                if (sh >= min_shared && sh - cur_hit >= min_shared &&
                    leader_can_deliver_locked(li, sh)) {
                    sk.lpm_cached_leader_id = ls.req->id;
                    sk.lpm_cached_shared = sh;
                    return true;
                }
            }
            return false;
        };
        int32_t next_gid = 0;
        for (size_t i = 0; i < cache_win_.size(); ++i) {
            if (cache_win_[i].group_id >= 0) continue;
            SchedReq& si = *reqs_[(size_t)cache_win_[i].slot];
            if (!si.req || si.req->embed) continue;
            /* Do not let an un-fittable younger waiter swallow smaller siblings into its group. */
            if (i > 0 && !can_plausibly_fit(si, cache_win_[i].hit)) continue;
            if (covered_by_running_leader(si, cache_win_[i].hit)) continue;
            const int64_t fixed_ckpt =
                (geo_.checkpoints() && si.req->checkpoint_at > 0 && geo_.quantum > 0)
                    ? (si.req->checkpoint_at / geo_.quantum * geo_.quantum)
                    : 0;
            int64_t best_pos = fixed_ckpt;
            if (geo_.checkpoints() && fixed_ckpt == 0) {
                int64_t best_guar = 0;
                for (size_t j = i + 1; j < cache_win_.size(); ++j) {
                    if (cache_win_[j].group_id >= 0) continue;
                    SchedReq& sj = *reqs_[(size_t)cache_win_[j].slot];
                    const int64_t sh = sibling_shared_prefix(si, sj, align);
                    if (sh < min_shared) continue;
                    if (sh - (int64_t)cache_win_[j].hit < min_shared) continue;
                    if (pos_is_guaranteed_ckpt(*si.req, sh)) {
                        if (sh > best_guar) best_guar = sh;
                    } else {
                        if (sh > best_pos) best_pos = sh;
                    }
                }
                if (best_pos <= 0) best_pos = best_guar;
                if (best_pos <= 0) continue;
            }
            int64_t gain = 0;
            int64_t max_sh = 0;
            for (size_t j = i + 1; j < cache_win_.size(); ++j) {
                if (cache_win_[j].group_id >= 0) continue;
                SchedReq& sj = *reqs_[(size_t)cache_win_[j].slot];
                const int64_t sh = sibling_shared_prefix(si, sj, align);
                if (sh < min_shared) continue;
                const int64_t saved = sh - (int64_t)cache_win_[j].hit;
                if (saved < min_shared) continue;
                if (geo_.checkpoints()) {
                    const bool deliverable = (sh == best_pos) || pos_is_guaranteed_ckpt(*si.req, sh);
                    if (!deliverable) continue;
                }
                if (cache_win_[i].group_id < 0) {
                    cache_win_[i].group_id = next_gid++;
                    cache_win_[i].is_leader = true;
                }
                cache_win_[j].group_id = cache_win_[i].group_id;
                gain += saved;
                if (sh > max_sh) max_sh = sh;
            }
            if (cache_win_[i].is_leader && gain > 0) {
                cache_win_[i].sibling_gain = gain;
                cache_win_[i].sibling_pos = max_sh;
                cache_win_[i].sibling_ckpt = (geo_.checkpoints() && fixed_ckpt == 0) ? best_pos : 0;
            }
        }
    }

    auto tier_of = [](const CacheWindowEntry& e) -> int {
        if (e.hit > 0) return 2;
        if (e.is_leader && e.sibling_gain > 0) return 1;
        return 0;
    };
    auto cmp_lpm = [&](const CacheWindowEntry& a, const CacheWindowEntry& b) {
        const int ta = tier_of(a), tb = tier_of(b);
        if (ta != tb) return ta > tb;
        if (ta == 2 && a.hit != b.hit) return a.hit > b.hit;
        if (ta == 1 && a.sibling_gain != b.sibling_gain) return a.sibling_gain > b.sibling_gain;
        return a.orig_idx < b.orig_idx;
    };
    bool lpm_reorder = false;
    for (size_t i = 1; i < cache_win_.size(); ++i) {
        if (cmp_lpm(cache_win_[i], cache_win_[i - 1])) { lpm_reorder = true; break; }
    }
    if (!lpm_reorder) return res;

    std::sort(cache_win_.begin(), cache_win_.end(), cmp_lpm);
    res.start = cache_win_pos_.front();
    res.end   = cache_win_pos_.back() + 1;
    res.orig_front_slot = waiting_[cache_win_pos_.front()];
    for (size_t i = 0; i < cache_win_.size(); ++i)
        waiting_[cache_win_pos_[i]] = cache_win_[i].slot;
    return res;
}

/* ------------------------------------------------------------------ admission */
/* Admission checks the KV budget before a request enters running; a request admitted without the
 * blocks to run would be preempted on its first step, a full recompute for nothing. */
int Scheduler::admit_one(SchedReq& s, int64_t budget, int64_t reserve,
                         int64_t mixed_target_shares) {
    idle_refuse_ = false;
    room_wait_ = false;
    media_wait_ = false;
    if (s.restoring) {
        /* Async host-tier KV restore is still in flight (poll_restores() at step start did not
         * report completion yet): do not run overdue eviction or block ready peers behind it. */
        admit_next_step_ = true;
        return kAdmitWait;
    }
    Request& r = *s.req;

    /* A REQUEST THAT WAS PREEMPTED WAITS FOR ROOM FOR THE WHOLE RECOMPUTE, plus one block of
     * headroom for every sequence already running. Admitting it on a shortfall is what turns
     * preemption into a loop: it prefills a chunk, the pool refuses the next step, it is taken
     * back to zero, and the same chunk is attempted again. The predicate counts blocks the cache
     * can lend back, not cache-held entries, so an overdue request reclaims first; a fresh one
     * reclaims inside ensure() below. */
    if (r.state == ReqState::Preempted) {
        if (preempt_wait_overdue(s)) {
            int rounds = 0;
            while (!preempted_can_prefill(s) && rounds < kEvictRounds &&
                   cfg_.prefix_cache && pc_ && pc_->evict(kEvictBlocks) > 0)
                ++rounds;
            /* Nothing else is running, so a missing state slot will not come back by waiting.
             * Put leaked slots back, then admit. A recompute the empty pool cannot hold is
             * failed below (spec §17) rather than left in kAdmitWait, which parks the engine.
             * A request this pass has just admitted is not in running_ yet, and it runs. */
            if (!preempted_can_prefill(s) && running_.empty() && took_.empty() &&
                n_restoring_ == 0)
                (void)kv_->release_idle_states();
        }
        if (!preempted_can_prefill(s)) {
            if (!(running_.empty() && took_.empty() && n_restoring_ == 0 &&
                  preempt_wait_overdue(s) && kv_->can_ever_fit(s.seq_len())))
                return kAdmitWait;
        }
    }

    if (!kv_->has_sequence(r.id)) RAD_TRY(kv_->add_sequence(r.id));

    /* R-SWA: the visible set becomes [0, prompt) plus a ring of W once the prompt is placed. The
     * floor is this sequence's own prompt length (image tokens included, they are prompt rows),
     * and it is armed here rather than at the prefill's end so no checkpoint is reserved for the
     * sequence: a snapshot would describe a window the sequence no longer has (set_window). */
    auto arm_rswa = [&]() -> int {
        for (const RswaWindow& w : rswa_windows_) {
            const int wrc = kv_->set_window(r.id, (int64_t)r.prompt.size(), w.tokens);
            if (wrc < 0) {
                RAD_WARN("request %llu: runtime window of %lld tokens over a %zu-token prompt: %s",
                         (unsigned long long)r.id, (long long)w.tokens, r.prompt.size(),
                         rad_strerror(wrc));
                return wrc;
            }
        }
        return RAD_OK;
    };
    if (const int wrc = arm_rswa(); wrc < 0) return wrc;

    /* A fresh attempt: nothing looked up or counted yet. A request that kept an earlier
     * attempt's hit (n_computed > 0) keeps what it found. */
    if (r.n_computed == 0) {
        s.ckpt_src = -1;
        s.hit_attn = 0;
        s.attn_cached = 0;
        s.attn_cached_mask = 0;
        s.draft_refill_given_back = 0;
        s.hit_owed = true;
        s.hit_cut = SchedReq::HitCut::None;
        s.hit_msg_boundary = false;
    }

    /* Check what no hit can change first (a free card index, a budget that fits a chunk): a
     * restore copies the whole context back, and an admission refused after it would repeat the
     * copy on the next attempt. */
    if (s.card < 0 && free_cards_.empty()) return RAD_E_FULL;
    if (budget < std::max<int64_t>(geo_.quantum, 1) && budget < s.seq_len() - r.n_computed)
        return RAD_E_FULL;

    if (cfg_.prefill_room_gate && r.state != ReqState::Preempted &&
        (int64_t)r.n_computed < (int64_t)r.prompt.size() &&
        !(running_.empty() && took_.empty()) && !fresh_prefill_could_fit(s)) {
        room_wait_ = true;
        return kAdmitWait;
    }

    if (r.n_computed == 0 && cfg_.prefix_cache) {
        const bool whole_only = n_deferred_ > 0 && !s.restore_waited;
        const RestoreResult rr = pc_->restore(r, whole_only);
        if (r.parcel_in && r.parcel_in->imported) r.parcel_in.reset();
        if (rr == RestoreResult::Pending) {
            if (!s.restoring) {
                s.restoring = true;
                ++n_restoring_;
                ++m_.prefix_restores_async;
            }
            admit_next_step_ = true;
            RAD_DEBUG("admit %llu: waiting for async host-tier KV restore",
                      (unsigned long long)r.id);
            return kAdmitWait;
        }
        if (s.restoring) {
            s.restoring = false;
            if (n_restoring_ > 0) --n_restoring_;
        }
        if (rr == RestoreResult::Declined) {
            s.restore_waited = true;
            admit_next_step_ = true;
            RAD_DEBUG("admit %llu: the restore waits a step for %d deferred release(s)",
                      (unsigned long long)r.id, n_deferred_);
            return RAD_E_FULL;
        }
        s.restore_cut = rr == RestoreResult::Cut;
        HitCap cap;
        const bool capped = refill_cap(r, &cap);
        CacheHit h = pc_->lookup(r, &hit_blocks_, capped ? &cap : nullptr);
        const int32_t orig_attn_tokens = h.n_attn_tokens;
        const int32_t orig_branch_at = h.branch_at;
        const int32_t last = (int32_t)r.prompt.size() - 1;   /* one token must remain to produce logits */
        s.draft_refill_given_back = h.given_back;
        auto resolve_reuse = [&](const CacheHit& hit, bool* win_hit_out, bool log_cut) -> int32_t {
            s.hit_cut = SchedReq::HitCut::None;
            int32_t reuse = hit.n_attn_tokens;
            if (geo_.checkpoints() && hit.n_linear_tokens < reuse) {
                /* A hit between checkpoints reuses the attention blocks but must replay the linear
                 * layers from the last checkpoint (§7.3). RadBatch carries one query length for all
                 * groups (per-group q_lens on RadKVGroupBatch would be needed), so recompute from
                 * the checkpoint instead. */
                reuse = hit.n_linear_tokens;
            }
            if (reuse > last) reuse = last;
            if (reuse < 0) reuse = 0;

            /* --prefix-resume exact: resume only on the grid an idle cold prefill chunks this prompt
             * on (ChunkGeometry::grid), so the tokens recomputed below are cut into the cold run's own
             * chunks. A snapshot is already on it (plan_chunk writes none off it, but for a request's
             * own Request::checkpoint_at); a hit at a block (no snapshot needed) steps back to it. */
            if (geo_.exact && reuse > 0 &&
                !(geo_.checkpoints() && hit.checkpoint_slot >= 0 && reuse == hit.n_linear_tokens)) {
                const int32_t g = (int32_t)geo_.grid_floor(reuse);
                if (g < reuse && log_cut)
                    RAD_DEBUG("admit %llu: prefix hit of %lld tokens resumes at %lld, on the "
                              "%lld-token chunk grid (--prefix-resume exact)", (unsigned long long)r.id,
                              (long long)reuse, (long long)g, (long long)geo_.grid);
                reuse = g;
            }

            /* A hit on a hybrid model needs a checkpoint. The adopted blocks cover the paged
             * attention groups, but nothing covers a recurrent group, whose state lives in a
             * per-sequence slot; skipping tokens also requires restoring that state (`ckpt_src`,
             * then KVManager::checkpoint_restore). `reuse` is already clamped to hit.n_linear_tokens;
             * this guarantees reuse > 0 never happens without a snapshot, which would continue every
             * recurrent layer from stale state and produce fluent but wrong text. */
            if (reuse > 0 && has_linear_state_ && hit.checkpoint_slot < 0) reuse = 0;
            if (hit.n_attn_tokens > 0 && reuse == 0 && geo_.checkpoints()) {
                s.hit_cut = SchedReq::HitCut::NoSnapshot;
                if (log_cut)
                    RAD_DEBUG("admit %llu: prefix hit of %lld tokens reuses nothing -- no snapshot at or "
                              "below it", (unsigned long long)r.id, (long long)hit.n_attn_tokens);
            } else if (reuse < hit.n_attn_tokens) {
                /* Within an interval of the hit is the ordinary case: a turn's tail past its last
                 * checkpoint. Further down, the previous reply was longer than an interval (decode
                 * writes no snapshot), the retention policy kept nothing nearer, or the attention
                 * blocks reach past the snapshot a cut restore stopped at. */
                if (geo_.checkpoints() && hit.n_attn_tokens - reuse > geo_.checkpoint_interval)
                    s.hit_cut = SchedReq::HitCut::ResumedBelow;
                if (log_cut)
                    RAD_DEBUG("admit %llu: prefix hit of %lld tokens resumes at the snapshot at %lld",
                              (unsigned long long)r.id, (long long)hit.n_attn_tokens, (long long)reuse);
            }
            /* A window snapshot covers the trunk's windowed groups at the checkpoint only. The lookup
             * clamped the hit to it (a window counts as state there, and linear state beside it
             * resumes there too), so a hit with a slot is exactly at a snapshot; one without is no
             * hit. */
            const bool win = geo_.checkpoints() && kv_->has_window_snapshot() && reuse > 0 &&
                             hit.checkpoint_slot >= 0 && reuse == hit.n_linear_tokens;

            /* Windowed-group clamp: the trunk's own KV includes a paged group the cache does not
             * index. prefix.cpp skips RAD_KV_WINDOW groups (their blocks below the window are
             * recycled), so the adopted blocks cover the cached groups only, while `used = ctx_len +
             * n_tokens` (batch.cpp) makes each windowed trunk layer read positions below ctx_len this
             * sequence never wrote. grab_block's min-heap (kv.cpp) hands out the blocks the latest
             * tenant wrote, so the model would attend to the previous request's KV. Zero the reuse
             * and re-prefill unless a window snapshot covers it.
             *
             * A drafter's own group (bound at base_layer and above) is not this clamp's business: it
             * rides in the window snapshot where the engine puts it there
             * (IKVManager::window_snapshot; on a model with linear state only under
             * --checkpoint-draft-window), and otherwise draft refill caps the hit so the recompute
             * covers the drafter's window. */
            if (reuse > 0 && (hit_holes_trunk_ || (hit_needs_window_ && !win))) {
                reuse = 0;
                s.hit_cut = SchedReq::HitCut::Window;
                if (log_cut)
                    RAD_DEBUG("admit %llu: prefix hit %lld zeroed -- a trunk paged group is not "
                              "prefix-cached (windowed) and no window snapshot covers it; re-prefilling",
                              (unsigned long long)r.id,
                              (long long)hit.n_attn_tokens);
            }
            *win_hit_out = win && reuse > 0;
            return reuse;
        };

        bool win_hit = false;
        int32_t reuse = resolve_reuse(h, &win_hit, true);

        /* Partial-span media boundary safety:
         * - Causal media runs (!encoder.bidirectional or audio) are bit-consistent when resumed
         *   mid-run; keep `reuse` intact while media_item_covered() requires full coverage so the
         *   partially covered item is still encoded and staged from `run.row0 + (reuse - run.tok)`.
         * - Bidirectional vision runs (encoder.bidirectional != 0) attend across the whole run, so
         *   rewind cleanly before any cut run and re-query checkpoints capped at `safe` when
         *   recurrent or window state is active. */
        constexpr int kMaxBidiRewindQueries = 4;
        int bidi_queries = 0;
        while (r.media && reuse > 0) {
            const int32_t safe = media_prefix_safe_reuse(*r.media, reuse);
            if (safe == reuse) break;
            RAD_DEBUG("admit %llu: prefix hit of %lld tokens cut a bidirectional media span; "
                      "rewinding to %lld",
                      (unsigned long long)r.id, (long long)reuse, (long long)safe);
            if (safe <= 0) {
                reuse = 0;
                h.n_linear_tokens = 0;
                h.checkpoint_slot = -1;
                win_hit = false;
                break;
            }
            if (geo_.checkpoints() || has_linear_state_ || win_hit) {
                if (++bidi_queries > kMaxBidiRewindQueries) {
                    reuse = 0;
                    h.n_linear_tokens = 0;
                    h.checkpoint_slot = -1;
                    win_hit = false;
                    break;
                }
                HitCap mcap;
                mcap.tokens = (int64_t)safe;
                mcap.max_give_back = INT64_MAX;
                h = pc_->lookup(r, &hit_blocks_, &mcap);
                reuse = resolve_reuse(h, &win_hit, false);
                if (reuse > safe) {
                    if (has_linear_state_ || win_hit) {
                        reuse = 0;
                        h.n_linear_tokens = 0;
                        h.checkpoint_slot = -1;
                        win_hit = false;
                    } else {
                        reuse = safe;
                    }
                }
                if (reuse <= 0) break;
                continue;
            }
            reuse = safe;
            break;
        }

        /* Prefix-aware media gate: check readiness before adopting blocks so a request waiting for
         * uncovered items does not thrash adopt/preempt. Items whose entire span lies in [0, reuse)
         * are skipped; only uncovered unencoded items are queued for the encoder. */
        if (r.media && !media_ready(s, reuse)) {
            if (pc_) pc_->hold(r);
            media_wait_ = true;
            return kAdmitWait;
        }

        /* Claim the cached blocks; otherwise the sequence would skip those tokens and attend to
         * blocks it does not own. adopt() takes a whole block multiple, which `reuse` is: a whole
         * number of blocks, or a checkpoint position (on the interval, or on a quantum boundary at
         * a prompt's tail per plan_chunk), both block multiples by geometry.h.
         *
         * On a hybrid model whose prefix hit landed between linear-state checkpoints
         * (`h.n_attn_tokens > reuse` with a valid checkpoint slot), preserve and adopt ALL valid
         * full-attention prefix KV blocks up to `attn_adopt` instead of discarding them back to
         * `reuse`. The linear layers still replay from `reuse`, while BatchBuilder sets
         * `slot_mapping = -1` for adopted full-attention groups across `[reuse, attn_adopt)` so
         * shared CoW prefix blocks are never overwritten and no duplicate blocks are allocated. */
        int32_t attn_adopt = reuse;
        uint64_t attn_mask = 0;
        if (reuse > 0) {
            const std::vector<int32_t>& cg = pc_->cached_groups();
            if (has_linear_state_ && geo_.checkpoints() && !geo_.exact &&
                !has_page_indexed_kv_writer_ && h.checkpoint_slot >= 0 &&
                h.n_attn_tokens > reuse && !r.embed && !cg.empty()) {
                int64_t entry_bs = 1;
                int32_t max_blk_tok = std::min<int32_t>(h.n_attn_tokens, last);
                if (r.media && max_blk_tok > 0)
                    max_blk_tok = media_prefix_safe_reuse(*r.media, max_blk_tok);
                for (size_t i = 0; i < cg.size() && i < hit_blocks_.size(); ++i) {
                    if (cg[i] < 0 || cg[i] >= 64) { entry_bs = 0; break; }
                    const int64_t bs = kvgeom_.g[(size_t)cg[i]].block_size;
                    if (bs <= 0) { entry_bs = 0; break; }
                    entry_bs = std::lcm(entry_bs, bs);
                    const int64_t avail = (int64_t)hit_blocks_[i].size() * bs;
                    if (avail < max_blk_tok) max_blk_tok = (int32_t)avail;
                }
                if (entry_bs > 0) {
                    const int32_t aligned = (int32_t)((max_blk_tok / entry_bs) * entry_bs);
                    if (aligned > reuse) attn_adopt = aligned;
                }
            }
            for (size_t i = 0; i < cg.size() && i < hit_blocks_.size(); ++i) {
                int64_t nb = attn_adopt / kvgeom_.g[(size_t)cg[i]].block_size;
                if ((int64_t)hit_blocks_[i].size() > nb) hit_blocks_[i].resize((size_t)nb);
                if (kv_->adopt(r.id, cg[i], hit_blocks_[i], attn_adopt) < 0) {
                    /* Return what earlier groups adopted, or the recompute would write its KV
                     * into the cache's own blocks. Re-arm R-SWA windows wiped by preempt(). */
                    kv_->preempt(r.id);
                    if (const int wrc = arm_rswa(); wrc < 0) return wrc;
                    reuse = 0;
                    attn_adopt = 0;
                    attn_mask = 0;
                    s.hit_cut = SchedReq::HitCut::Adopt;
                    break;
                }
                if (cg[i] >= 0 && cg[i] < 64) attn_mask |= (uint64_t{1} << cg[i]);
            }
            /* The windowed groups start at the floor of the window behind the hit, in fresh
             * blocks the entry's restore fills from the snapshot. */
            const int seeded = (reuse > 0 && win_hit) ? kv_->seed_window(r.id, reuse) : RAD_OK;
            if (seeded < 0) {
                /* With a drafter's window in the slot (--checkpoint-draft-window) the seed needs
                 * its blocks too, so a full pool drops the whole hit, not only the drafter's part. */
                const int64_t nf = ++m_.window_seed_failures;
                /* Rate-limited: the 1st, 2nd, 4th, 8th ... */
                if ((nf & (nf - 1)) == 0)
                    RAD_INFO("admit %llu: the window behind the prefix hit at %lld could not be "
                             "seeded (%s); the hit is dropped and the prompt re-prefilled "
                             "(%lld such so far; radiance:prefix_window_seed_failures_total)",
                             (unsigned long long)r.id, (long long)reuse, rad_strerror(seeded),
                             (long long)nf);
                kv_->preempt(r.id);
                if (const int wrc = arm_rswa(); wrc < 0) return wrc;
                reuse = 0;
                attn_adopt = 0;
                attn_mask = 0;
                s.hit_cut = SchedReq::HitCut::Adopt;
            }
        }

        /* A head other prompts share (CacheHit::branch_at) that no snapshot lets this request
         * skip: it takes one there on its way past (Request::checkpoint_at), and every later
         * request with the same head skips it -- the same system prompt or instructions in front
         * of a different text, as TranslateGemma's chunks are. The interval and tail snapshots
         * miss it: the head is shorter than an interval, and each prompt's tail is its own. */
        if (geo_.checkpoints() && r.checkpoint_at == 0 && orig_branch_at - reuse >= kSharedHeadMin) {
            r.checkpoint_at = orig_branch_at;
            RAD_DEBUG("admit %llu: a head other prompts share ends at %lld; a snapshot there",
                      (unsigned long long)r.id, (long long)orig_branch_at);
        }

        r.n_computed = reuse;
        r.n_cached = reuse;
        s.attn_cached = (attn_adopt > reuse) ? attn_adopt : 0;
        s.attn_cached_mask = (attn_adopt > reuse) ? attn_mask : 0;
        s.ckpt_src = (reuse > 0 && reuse == h.n_linear_tokens &&
                      (has_linear_state_ || win_hit)) ? h.checkpoint_slot : -1;
        s.hit_msg_boundary = (s.ckpt_src >= 0 && h.ckpt_is_msg_boundary);
        s.hit_attn = orig_attn_tokens;
    }

    /* Re-verify media readiness against the actual r.n_computed (covers both an adopt/seed drop
     * above and an r.n_computed kept from a prior attempt). */
    if (r.media && !media_ready(s, r.n_computed)) {
        if (r.n_computed > 0 || s.ckpt_src >= 0 || s.attn_cached > 0) undo_hit(s);
        if (cfg_.prefix_cache && pc_) pc_->hold(r);
        media_wait_ = true;
        return kAdmitWait;
    }

    /* A fresh prefill is admitted only when its WHOLE prompt plus one decode position fits
     * beside the whole prompt of every runner and their next-token headroom. The generic
     * admission below only reserves this chunk; without this gate a long prompt can reach 100%
     * and then be preempted at the first decode step, wasting the entire prefill. */
    if (cfg_.prefill_room_gate && r.state != ReqState::Preempted && (int64_t)r.n_computed < (int64_t)r.prompt.size()) {
        int rounds = 0;
        while (!fresh_prefill_can_fit(s) && rounds < kEvictRounds &&
               cfg_.prefix_cache && pc_ && pc_->evict(kEvictBlocks) > 0)
            ++rounds;
        if (!fresh_prefill_can_fit(s)) {
            /* A prompt the empty pool cannot hold must not starve the queue: it fails below
             * (spec §17) like the preempted path, rather than waiting forever. */
            if (!kv_->can_ever_fit(s.seq_len() + 1))
                ;   /* fall through: ensure_from() reports the shortfall */
            else if (running_.empty() && took_.empty() && n_restoring_ == 0) {
                /* Nothing is running, so the next step will not free a block or a slot. The
                 * rounds above reclaim at most kEvictRounds x kEvictBlocks entries, less than a
                 * long prompt needs from a cache that fills a large pool (a 370K-token prompt is
                 * 92K four-token entries); with nothing running nothing waits on this thread, so
                 * the cache gives way until the prompt fits or it holds nothing more to give.
                 * A hit kept from the previous bounce (n_computed > 0) can be what can_grow
                 * refuses; drop it once and reclaim again. Still short: refuse, and the step
                 * loop fails this request instead of parking every waiter behind kAdmitWait. */
                const auto drain = [&] {
                    while (!fresh_prefill_can_fit(s) && cfg_.prefix_cache && pc_ &&
                           pc_->evict(kEvictBlocks) > 0) {}
                };
                drain();
                if (!fresh_prefill_can_fit(s) && (r.n_computed > 0 || s.attn_cached > 0)) {
                    undo_hit(s);
                    if (const int wrc = arm_rswa(); wrc < 0) return wrc;
                    drain();
                }
                if (!fresh_prefill_can_fit(s)) (void)kv_->release_idle_states();
                if (!fresh_prefill_can_fit(s)) {
                    idle_refuse_ = true;
                    return RAD_E_NOMEM;
                }
            } else {
                if (r.n_computed > 0 || s.ckpt_src >= 0 || s.attn_cached > 0) undo_hit(s);
                if (cfg_.prefix_cache) pc_->hold(r);
                room_wait_ = true;
                return kAdmitWait;
            }
        }
    }

    /* If the room-gate path above dropped the prefix hit (undo_hit -> n_computed == 0), any
     * skipped unencoded media item is now required before admission. */
    if (r.media && !media_ready(s, r.n_computed)) {
        if (cfg_.prefix_cache && pc_) pc_->hold(r);
        media_wait_ = true;
        return kAdmitWait;
    }

    int64_t target = s.seq_len();
    int64_t ckpt = -1;
    int64_t want;
    if (r.embed) {
        /* The whole input or nothing this step (Request::embed): the next step starts with a
         * whole budget, and add_locked refused an input no budget holds. Not through plan_chunk,
         * whose checkpoint splits would cut every input longer than the interval short, and an
         * input that can only run whole would then never be admitted, nor anything queued behind
         * it. An embedding input is never resumed, so it takes no checkpoint. */
        const int64_t rest = target - (int64_t)r.n_computed;
        want = rest <= budget ? rest : 0;
    } else {
        /* An admission shares the step the same way: otherwise a cold prompt with requests
         * queued behind it takes every token left. The hit is known by now, so the cap applies
         * to what really has to run. */
        const int64_t cap = busy_cap(r.n_computed, target, budget, reserve, !plan_.e.empty(),
                                     false, mixed_target_shares, 0);
        const int64_t end = chunk_end(r, target);
        want = plan_chunk(r.n_computed, end, cap, &ckpt, r.checkpoint_at, &r);
        /* A run read both ways (bidi_fit) the share cannot hold takes the step instead. */
        if (want <= 0 && cap < budget && prog_->encoder.bidirectional &&
            (!mixed_target_active_ || r.media))
            want = plan_chunk(r.n_computed, end, budget, &ckpt, r.checkpoint_at, &r);
        else if (cap < budget && want > 0)
            admit_full_ = plan_chunk(r.n_computed, end, budget, nullptr, r.checkpoint_at, &r);
    }
    int rc = RAD_OK;
    if (want <= 0)                                          rc = RAD_E_FULL;
    else if (s.card < 0 && free_cards_.empty())             rc = RAD_E_FULL;
    else {
        /* The cache gives way to a new request as it does to a running one; with nothing
         * running, no other path would reclaim from it and the request would wait forever. */
        int rounds = 0;
        bool waiting_for_fleet = false;
        while ((rc = kv_->ensure_admission(r.id, r.n_computed + want, r.n_computed,
                                           &waiting_for_fleet)) < 0) {
            /* A mapping or device error is not a shortage eviction can repair. Preserve its
             * status instead of disguising it as an indefinitely retryable allocation wait. */
            if (rc != RAD_E_FULL) {
                admission_failure_ = AdmissionFailure::Allocator;
                break;
            }
            admission_failure_ = waiting_for_fleet ? AdmissionFailure::ExternalCapacity
                                                    : AdmissionFailure::Capacity;
            if (rounds >= kEvictRounds) {
                admission_reclaim_pending_ = true;
                break;
            }
            if (!cfg_.prefix_cache || !pc_ || pc_->evict(kEvictBlocks) <= 0) break;
            ++rounds;
        }
    }
    if (rc < 0) {
        /* Release any adopted blocks (as well as snapshot hits) on a failed admission attempt so
         * an unadmitted waiting request never pins KV blocks against eviction by running or
         * higher-priority requests. pc_->hold(r) below keeps the prefix pinned in cache LRU. */
        if (r.n_computed > 0 || s.ckpt_src >= 0 || s.attn_cached > 0) undo_hit(s);
        /* What the restore brought back stays for the next attempt (IPrefixCache::hold). */
        if (cfg_.prefix_cache) pc_->hold(r);
        return rc;
    }

    /* Counted once per admission, here, where it is known to have happened. */
    if (s.hit_owed) {
        m_.prompt_tokens += (int64_t)r.prompt.size();
        if (cfg_.prefix_cache) {
            m_.attn_cached_tokens += s.hit_attn;
            m_.linear_cached_tokens += r.n_cached;
            if (s.hit_attn > r.n_cached) m_.hit_cut_tokens += s.hit_attn - r.n_cached;
            if (s.attn_cached > r.n_cached)
                m_.attn_preserved_replay_tokens += s.attn_cached - r.n_cached;
            if (s.draft_refill_given_back > 0) {
                m_.draft_refill_tokens += s.draft_refill_given_back;
                ++m_.draft_refills;
            }
            if (s.restore_cut) ++m_.prefix_restore_cuts;
            if (s.hit_msg_boundary) ++m_.msg_boundary_ckpt_hits;
            switch (s.hit_cut) {
                case SchedReq::HitCut::NoSnapshot: ++m_.hit_cut_no_snapshot; break;
                case SchedReq::HitCut::Window:     ++m_.hit_cut_window;      break;
                case SchedReq::HitCut::Adopt:      ++m_.hit_cut_adopt;       break;
                case SchedReq::HitCut::ResumedBelow: ++m_.hit_cut_resumed_below; break;
                case SchedReq::HitCut::None:       break;
            }
        }
        if (r.media && r.n_computed > 0) {
            for (size_t pi = 0; pi < r.media->items.size(); ++pi) {
                const mm::Item* it = r.media->items[pi].item.get();
                if (it && !it->encoded && media_item_covered(*r.media, pi, r.n_computed))
                    ++m_.encode_prefix_skipped;
            }
        }
        s.hit_owed = false;
    }

    if (s.card < 0) { s.card = free_cards_.back(); free_cards_.pop_back(); }
    r.state = ReqState::Running;
    if (!s.admitted_us) s.admitted_us = mono_us();   /* first admission; a re-admit after
                                                     * preemption keeps the original stamp */
    s.preempted_us = 0;
    s.running = true;
    server::sink_admitted(r.sink);
    server::sink_prompt_progress(r.sink, r.n_computed, (int32_t)r.prompt.size(), r.n_cached);
    s.sched_tokens = (int32_t)want;
    s.pending_ckpt = ckpt;
    /* Sequence now owns its adopted KV references; drop any temporary restore/refusal hold. */
    if (cfg_.prefix_cache && pc_) pc_->release(r);
    ++m_.admitted;
    return RAD_OK;
}

void Scheduler::undo_hit(SchedReq& s) {
    Request& r = *s.req;
    /* preempt(), not free_sequence(): the sequence stays known to the manager at zero tokens,
     * where a fresh attempt starts. */
    if (kv_->has_sequence(r.id)) kv_->preempt(r.id);
    r.n_computed = 0;
    r.n_cached = 0;
    s.ckpt_src = -1;
    s.hit_attn = 0;
    s.attn_cached = 0;
    s.attn_cached_mask = 0;
    s.hit_msg_boundary = false;
}

/* The cap a drafter refill puts on a prefix hit (draft_refill_): the hit ends one window before the
 * prompt's end, giving back at most two windows. False when no refill is armed. admit_one and
 * preempted_can_prefill both use it, so the gate credits what admission adopts. */
bool Scheduler::refill_cap(const Request& r, HitCap* cap) const {
    if (draft_refill_ <= 0) return false;
    cap->tokens = std::max<int64_t>(0, (int64_t)r.prompt.size() - draft_refill_);
    cap->max_give_back = 2 * draft_refill_;
    return true;
}

/* The blocks a running request still wants in KV group `g`: enough for its whole prompt if it is
 * still prefilling, else for the next position, minus what it holds, plus one block past that so
 * its next step is not the preemption victim. */
int64_t Scheduler::blocks_still_needed(const Request& r, int32_t g, int64_t block_size) const {
    int64_t goal = r.n_computed + 1;
    if (r.n_computed < (int64_t)r.prompt.size()) goal = std::max(goal, (int64_t)r.prompt.size());
    const int64_t rows = (goal + block_size - 1) / block_size;
    const int64_t held = (int64_t)kv_->block_table(r.id, g).size();
    return std::max<int64_t>(rows - held, 0) + 1;
}

/* Whether a preempted request can be admitted without becoming the next victim. The first
 * requirement is the whole recompute's blocks. The second is the blocks every running sequence
 * still needs: a prefill must be able to finish its prompt, and every runner keeps one block
 * past that. Counting only the next token admits this recompute against the loan those remaining
 * chunks still need; the next ensure then fails and preempt_back() resets that prefill to zero,
 * which is the loop. */
bool Scheduler::preempted_can_prefill(const SchedReq& s) const {
    const Request& r = *s.req;
    const int64_t target = s.seq_len();
    /* Whether the pools hold the recompute plus every runner's remaining need, given `hit` tokens
     * of prefix the recompute adopts without new blocks. The recompute's blocks cover its whole
     * prompt and its first decode position. */
    auto enough = [&](int64_t hit) {
        for (size_t g = 0; g < kvgeom_.g.size(); ++g) {
            const KVGeom::G& gg = kvgeom_.g[g];
            /* FULL groups grow with the prompt. WINDOW and RING groups recycle past their window,
             * so counting ceil(prompt / block) against them keeps every long sparse-attention
             * prompt (DeepSeek-V4.1's QSA) out for good. A group the manager gives no blocks (the
             * sentinel at index 0) asks nothing: counting it would want the whole prompt from a
             * pool of none and keep a preempted request out for good. */
            if (gg.kind != RAD_KV_FULL || !gg.paged || kv_->total_blocks((int32_t)g) <= 0) continue;
            int64_t need = (target + 1 + gg.block_size - 1) / gg.block_size -
                           (int64_t)kv_->block_table(r.id, (int32_t)g).size() - hit / gg.block_size;
            if (need < 0) need = 0;
            auto beside = [&](int32_t slot) {
                const SchedReq& rs = *reqs_[(size_t)slot];
                if (!rs.req || &rs == &s) return;
                need += blocks_still_needed(*rs.req, (int32_t)g, gg.block_size);
            };
            for (int32_t slot : running_) beside(slot);
            for (size_t i : took_) beside(waiting_[i]);
            if (need > kv_->available_blocks((int32_t)g)) return false;
        }
        return true;
    };

    /* The hash-chain lookup costs the request's length in CPU, and this gate runs per waiting
     * slot per scheduling round, under mu_. The zero-credit count answers "yes" without it
     * whenever the pools plainly hold the recompute; the lookup is consulted only when the
     * credit decides, which is precisely when the gate is about to deny anyway. */
    if (!enough(0)) {
        if (!cfg_.prefix_cache || !pc_) return false;
        /* Credit what the recompute ADOPTS, not the raw attention hit: admit_one clamps the
         * attention hit to the linear hit under checkpoints -- the linear layers replay from the
         * checkpoint regardless of how deep the attention matched -- and never adopts the whole
         * prompt, one token staying for the logits. Crediting deeper than admission adopts
         * subtracts blocks the recompute will really need: the preempted request is admitted
         * against a loan it cannot repay, the next ensure preempts it again, and that is the
         * loop this gate exists to stop. The exact-mode grid floor is folded in as a bound too
         * -- crediting less than admission adopts only delays a re-admission by one round,
         * crediting more reopens the loop. */
        /* The same drafter-refill cap and bidirectional media rewind admit_one applies, so the
         * credit never exceeds what admission will actually adopt. */
        HitCap cap;
        const bool capped = refill_cap(r, &cap);
        CacheHit h = pc_->lookup(r, nullptr, capped ? &cap : nullptr);
        const int64_t last = target - 1;
        auto clamp_hit = [&](const CacheHit& ch, bool* win_out) -> int64_t {
            int64_t v = ch.n_attn_tokens;
            if (geo_.checkpoints() && ch.n_linear_tokens < v) v = ch.n_linear_tokens;
            if (v > last) v = last;
            if (v < 0) v = 0;
            if (geo_.exact && v > 0 &&
                !(geo_.checkpoints() && ch.checkpoint_slot >= 0 && v == ch.n_linear_tokens))
                v = geo_.grid_floor(v);
            if (v > 0 && has_linear_state_ && ch.checkpoint_slot < 0) v = 0;
            const bool win = geo_.checkpoints() && kv_->has_window_snapshot() && v > 0 &&
                             ch.checkpoint_slot >= 0 && v == ch.n_linear_tokens;
            if (v > 0 && (hit_holes_trunk_ || (hit_needs_window_ && !win))) v = 0;
            *win_out = win && v > 0;
            return v;
        };
        bool win_hit = false;
        int64_t reuse = clamp_hit(h, &win_hit);
        constexpr int kMaxBidiRewindQueries = 4;
        int bidi_queries = 0;
        while (r.media && reuse > 0) {
            const int32_t safe = media_prefix_safe_reuse(*r.media, (int32_t)reuse);
            if (safe == reuse) break;
            if (safe <= 0) { reuse = 0; win_hit = false; break; }
            if (geo_.checkpoints() || has_linear_state_ || win_hit) {
                if (++bidi_queries > kMaxBidiRewindQueries) { reuse = 0; win_hit = false; break; }
                HitCap mcap{ (int64_t)safe, INT64_MAX };
                h = pc_->lookup(r, nullptr, &mcap);
                reuse = clamp_hit(h, &win_hit);
                if (reuse > safe) {
                    if (has_linear_state_ || win_hit) {
                        reuse = 0;
                        win_hit = false;
                    } else {
                        reuse = (int64_t)safe;
                    }
                }
                continue;
            }
            reuse = safe;
            break;
        }
        int64_t hit = reuse;
        if (reuse > 0 && has_linear_state_ && geo_.checkpoints() && !geo_.exact &&
            !has_page_indexed_kv_writer_ && h.checkpoint_slot >= 0 &&
            h.n_attn_tokens > reuse && !r.embed) {
            const std::vector<int32_t>& cg = pc_->cached_groups();
            int64_t entry_bs = 1;
            for (int32_t g : cg) {
                if (g < 0 || g >= 64) { entry_bs = 0; break; }
                const int64_t bs = kvgeom_.g[(size_t)g].block_size;
                if (bs <= 0) { entry_bs = 0; break; }
                entry_bs = std::lcm(entry_bs, bs);
            }
            if (!cg.empty() && entry_bs > 0) {
                int64_t cap_attn = std::min<int64_t>(h.n_attn_tokens, last);
                if (r.media && cap_attn > 0)
                    cap_attn = media_prefix_safe_reuse(*r.media, (int32_t)cap_attn);
                const int64_t aligned = (cap_attn / entry_bs) * entry_bs;
                if (aligned > hit) hit = aligned;
            }
        }
        if (!enough(hit)) return false;
    }

    /* Stateful groups: the recompute needs its state slots back, and every running sequence must
     * keep the slot it already holds. Paged FULL groups were already checked above with prefix
     * credit, so check only n_computed + 1 here (same as fresh_prefill_can_fit). */
    if (kv_->has_sequence(r.id) && !kv_->can_grow(r.id, (int64_t)r.n_computed + 1)) return false;
    for (int32_t slot : running_) {
        const SchedReq& rs = *reqs_[(size_t)slot];
        if (rs.req && !kv_->can_grow(rs.req->id, rs.req->n_computed + 1)) return false;
    }
    return true;
}

/* Whether a FRESH prefill may start: the whole prompt plus one decode position has to fit in
 * every FULL paged group, beside the whole prompt (or the next position) of every running
 * sequence and of every request this step's admission has already taken, with one block past
 * that for each. Admitting on the first chunk alone lets the pool reach 100% mid-prompt, and
 * preempt_back() then hands back the whole prefill's KV, so the request starts again at zero.
 * WINDOW/RING groups recycle; counting the whole prompt against them livelocks a long chat in
 * Waiting. */
bool Scheduler::prefill_room(const SchedReq& s, bool count_cache) const {
    const Request& r = *s.req;
    const int64_t target = s.seq_len() + 1;             /* prompt + one decode token */

    for (size_t g = 0; g < kvgeom_.g.size(); ++g) {
        const KVGeom::G& gg = kvgeom_.g[g];
        if (gg.kind != RAD_KV_FULL || !gg.paged || kv_->total_blocks((int32_t)g) <= 0) continue;
        int64_t need = (target + gg.block_size - 1) / gg.block_size -
                       (int64_t)kv_->block_table(r.id, (int32_t)g).size();
        if (need < 0) need = 0;
        auto beside = [&](int32_t slot) {
            const SchedReq& rs = *reqs_[(size_t)slot];
            if (!rs.req || &rs == &s) return;
            need += blocks_still_needed(*rs.req, (int32_t)g, gg.block_size);
        };
        for (int32_t slot : running_) beside(slot);
        for (size_t i : took_) beside(waiting_[i]);
        int64_t room = kv_->available_blocks((int32_t)g);
        if (count_cache) room += kv_->cache_only_blocks((int32_t)g);
        if (need > room) return false;
    }
    return true;
}

bool Scheduler::fresh_prefill_could_fit(const SchedReq& s) const {
    return prefill_room(s, /*count_cache=*/true);
}

bool Scheduler::fresh_prefill_can_fit(const SchedReq& s) const {
    const Request& r = *s.req;
    if (!prefill_room(s, /*count_cache=*/false)) return false;

    /* Stateful groups: the fresh prefill needs a state slot, and every running sequence must keep
     * the slot it already holds. Asked at the next position, not the prompt's end: the FULL
     * groups were counted above, and a window or ring group recycles its blocks, so counting the
     * whole prompt there refuses a prompt longer than its window that the model serves (an idle
     * engine then fails it). */
    if (kv_->has_sequence(r.id) && !kv_->can_grow(r.id, (int64_t)r.n_computed + 1)) return false;
    for (int32_t slot : running_) {
        const SchedReq& rs = *reqs_[(size_t)slot];
        if (rs.req && !kv_->can_grow(rs.req->id, rs.req->n_computed + 1)) return false;
    }
    return true;
}

bool Scheduler::preempt_wait_overdue(const SchedReq& s) const {
    if (!s.req || s.req->state != ReqState::Preempted) return false;
    /* 0 means fall back on the next step; a timed request must have been preempted before. */
    if (s.preempted_us <= 0) return false;
    const int64_t wait_ms = throughput() ? std::max<int64_t>(cfg_.preempt_wait_ms, cfg_.sched_max_wait_ms)
                                         : cfg_.preempt_wait_ms;
    if (wait_ms == 0) return true;
    const int64_t waited_ms = (mono_us() - s.preempted_us) / 1000;
    return waited_ms >= wait_ms;
}

/* ------------------------------------------------------------------ the step */
const RadBatch* Scheduler::step(int* status) {
    if (status) *status = RAD_OK;
    std::lock_guard<std::mutex> lk(mu_);
    /* A cycle opens here, so its head depth is chosen here (scheduler.h, draft_cycle). */
    draft_cycle();

    /* The drafter's snapshots describe the previous step and nothing reads them now. block_end()
     * and serial_end() normally clear them; this covers a drafter that stopped part way, so a
     * stale snapshot cannot keep deferring a release. */
    block_.clear();
    serial_.clear();
    /* The last step's admissions have read their snapshots: its forward committed before this. */
    if (pc_) pc_->begin_step();
#ifdef RAD_OMNI_ONLY
    if (coproc_rt_ && coproc_rt_->enabled()) poll_coproc_locked();
#endif

    plan_.reset();
    plan_.spec_is_tree = tree_;
    step_prefill_tok_ = 0;
    step_decode_tok_ = 0;
    mixed_target_prefill_planned_ = 0;
    mixed_target_prefill_continues_ = false;
    if (cfg_.prefix_cache && pc_) {
        restore_done_ids_.clear();
        (void)pc_->poll_restores(&restore_done_ids_);
        for (uint64_t done_id : restore_done_ids_) {
            auto it = by_id_.find(done_id);
            if (it == by_id_.end()) continue;
            SchedReq& sr = *reqs_[(size_t)it->second];
            if (sr.restoring) {
                sr.restoring = false;
                if (n_restoring_ > 0) --n_restoring_;
            }
        }
    }

    /* A preempted prefill waits for the whole-recompute gate so it cannot loop. That wait is
     * bounded here, for every overdue preempted request, not only the queue head: a head that
     * still cannot fit after one victim must not leave the rest of the queue waiting forever.
     * Reclaim cache blocks first (not just once: even with nothing running, cached conversations
     * can hold the pool and the admission predicate below counts only blocks the cache can lend
     * back), then preempt a running request until one overdue request can prefill or nothing is
     * left running. The admission pass below sees the reclaimed blocks; nothing is planned for a
     * victim this step.
     *
     * A request still prefilling its prompt is never a victim while another running request is
     * decoding: killing it throws away a mostly built recompute, and three long prefills over a
     * pool that fits two is exactly when that reset repeats. Past this gate a decoder can still
     * be preempted after its prompt is built. */
    bool overdue = false;
    for (int32_t slot : waiting_) {
        const SchedReq& s = *reqs_[(size_t)slot];
        if (s.req && s.req->state == ReqState::Preempted && !s.restoring &&
            preempt_wait_overdue(s) && !media_waiting_queued(s)) {
            overdue = true;
            break;
        }
    }
    if (overdue) {
        int evict_rounds = 0;
        bool released_states = false;
        for (;;) {
            bool fit = false;
            for (int32_t slot : waiting_) {
                SchedReq& s = *reqs_[(size_t)slot];
                if (!s.req || s.req->state != ReqState::Preempted || s.restoring ||
                    !preempt_wait_overdue(s) || media_waiting_queued(s))
                    continue;
                if (preempted_can_prefill(s)) { fit = true; break; }
            }
            if (fit) break;
            if (evict_rounds < kEvictRounds && pc_ && cfg_.prefix_cache &&
                pc_->evict(kEvictBlocks) > 0) {
                ++evict_rounds;
                continue;
            }
            if (running_.empty()) {
                /* One reclaim of state slots no runner holds. Waiting again changes nothing. */
                if (!released_states && kv_->release_idle_states() > 0) {
                    released_states = true;
                    continue;
                }
                break;
            }
            /* The victim is a decoding request the overdue waiter is ahead of (higher priority, or
             * the same priority and an earlier arrival). Killing a request the waiter is not ahead
             * of just swaps who is at zero: that request is re-admitted at once and the prefill
             * resets forever. A runner still building its prompt is never a victim. */
            int32_t waiter = -1;
            for (int32_t slot : waiting_) {
                const SchedReq& s = *reqs_[(size_t)slot];
                if (s.req && s.req->state == ReqState::Preempted && !s.restoring &&
                    preempt_wait_overdue(s) && !media_waiting_queued(s)) {
                    if (waiter < 0 || ahead_of(slot, waiter)) waiter = slot;
                }
            }
            int32_t victim = -1;
            for (int32_t slot : running_) {
                const SchedReq& sr = *reqs_[(size_t)slot];
                const Request& r = *sr.req;
                if (sr.export_busy()
#ifdef RAD_OMNI_ONLY
                    || sr.coproc_waiting
#endif
                    || r.n_computed < (int64_t)r.prompt.size()) continue;
                if (waiter >= 0 && ahead_of(waiter, slot)) victim = slot;
            }
            if (victim < 0) break;
            const SchedReq& v = *reqs_[(size_t)victim];
            RAD_DEBUG("step: preempted prefill overdue; preempting the lowest-priority running "
                      "request %llu",
                      v.req ? (unsigned long long)v.req->id : 0ull);
            ++m_.preempt_forced;
            /* preempt_back() always takes running_.back(); move the chosen victim there. Popping
             * it leaves the rest of running_ in its sorted order. */
            int32_t back = running_.back();
            if (victim != back) {
                running_.erase(std::find(running_.begin(), running_.end(), victim));
                running_.push_back(victim);
            }
            if (preempt_back() == PreemptResult::PreemptedPublished) evict_rounds = 0;
        }
    }

    int64_t budget = cfg_.max_tok;
    bool preempted_here = false;
    /* --prefill-interleave: after a step that carried a chunk beside decoding sequences, with the
     * prompt continuing, the next N steps carry decode rows only and admit nothing. With nothing
     * decoding there is nothing to give steps to, and the hold is dropped. */
    bool any_decoding = false;
    bool hold_prefill = false;
    held_prefill_ = 0;
    if (cfg_.prefill_interleave != 0 || cfg_.mixed_step_target_ms > 0) {
        for (int32_t slot : running_) {
            const SchedReq& s = *reqs_[(size_t)slot];
            if (!s.req || !s.running) continue;
            const Request& r = *s.req;
            if (r.n_computed < (int64_t)r.prompt.size() || r.n_computed + 1 < s.seq_len()) continue;
            any_decoding = true;
            break;
        }
        if (!any_decoding) interleave_left_ = 0;
        hold_prefill = cfg_.prefill_interleave != 0 && interleave_left_ > 0;
    }
    mixed_target_active_ = cfg_.mixed_step_target_ms > 0 && any_decoding;

    /* A span is for a prefill alone in its step (ChunkGeometry::span). A spanned step takes as
     * long as the intervals it carries, so a decode row riding along would wait that long for its
     * token. The span is taken only when the step can hold nothing but one prefill: a single
     * request in an empty engine, or running requests that all have prompt left with no admission
     * possible. Of several, the one with the fewest prompt tokens left takes the step alone and the
     * others wait for it (shortest remaining first): a step of shared_tok split between them runs
     * well under a spanned step's rate, and the first token of the shortest comes first. Every
     * other step -- one with a decode row, or a request to admit -- is planned at
     * ChunkGeometry::shared_tok as a deployment without a span plans it, --busy-prefill-chunk
     * included. So is the one step after a request finished beside them (finished_beside_): a
     * follow-up turn its client sends at once arrives while that step runs, and waits for it
     * rather than for a span several times as long. Both kinds of chunk end on the same interval
     * grid, so a prompt may switch between them at any step. */
    span_now_ = true;
    struct SpanReset { bool& f; ~SpanReset() { f = true; } } span_reset{span_now_};
    /* The running request a spanned step holds, or -1: every other running request sits it out. */
    int32_t span_slot = -1;
    /* Keyed on the flag, not on whether this model has intervals to span: the engine told the
     * plugin that a step wider than shared_tok is one sequence (RadBuildCtx::max_mixed_tok),
     * whatever the geometry turned out to be. */
    const int64_t admit_cap = max_in_flight();
    if (cfg_.prefill_span > 1) {
        bool lone = false;
        const bool admit_possible = !waiting_.empty() && !free_cards_.empty() &&
                                    (int64_t)running_.size() < admit_cap;
        const bool after_finish = finished_beside_;
        finished_beside_ = false;
        if (!running_.empty() && !admit_possible && !after_finish) {
            int64_t fewest = INT64_MAX;
            for (int32_t slot : running_) {
                const SchedReq& sr = *reqs_[(size_t)slot];
                const Request& rr = *sr.req;
                const int64_t tg = sr.seq_len();
                if (rr.n_computed >= (int64_t)rr.prompt.size() && rr.n_computed + 1 >= tg) {
                    span_slot = -1;           /* a decode row: a shared step */
                    break;
                }
                if (tg - rr.n_computed < fewest) { fewest = tg - rr.n_computed; span_slot = slot; }
            }
            lone = span_slot >= 0;
            /* By the whole prefill, not what is left of it, so a prompt keeps spanning through
             * its last intervals (set_span_min). */
            if (lone && span_min_ > 0) {
                const SchedReq& s0 = *reqs_[(size_t)span_slot];
                lone = std::max<int64_t>((int64_t)s0.req->prompt.size(), s0.seq_len()) >= span_min_;
            }
            if (!lone) span_slot = -1;
        } else if (running_.empty() && waiting_.size() == 1) {
            const SchedReq& w = *reqs_[(size_t)waiting_[0]];
            lone = span_min_ == 0 || (w.req && (int64_t)w.req->prompt.size() >= span_min_);
        }
        span_now_ = lone;
        if (!lone) budget = geo_.shared_tok;
    }

    /* A mixed step takes drafts like any other: the linear blocks run the recurrent path over its
     * decode rows and the chunked path over its prefill rows, so a verifying row rolls back as in
     * a pure decode step. Run through the chunked path (which has no num_accepted operand), its
     * rejected tokens would stay folded into the recurrent state and conv window. */
    const int depth = draft_.next_depth();

    /* What else wants into this step, for --busy-prefill-chunk (busy_cap): each decode row still
     * to be walked needs 1 + the deepest window it can take, each prefill row a share, plus one
     * share when a request waits and a slot is free. Counted down as the loop walks, so a row's
     * reserve is what is behind it. */
    const bool share_step = cfg_.busy_prefill_chunk != 0 || mixed_target_active_;
    const int64_t Q = std::max<int64_t>(geo_.quantum, 1);
    /* An eighth of this step's budget, which under a span is shared_tok for a shared step. */
    const int64_t share_tok = std::max<int64_t>(Q, budget / 8 / Q * Q);
    const int64_t dec_row_tok = 1 + std::max<int64_t>({ (int64_t)depth, (int64_t)draft_.step_window(),
                                                         cfg_.draft_suffix ? (int64_t)cfg_.draft_suffix_max : 0 });
    int64_t behind_dec = 0, behind_pf = 0;
    if (share_step) {
        for (int32_t slot : running_) {
            /* Those a spanned step leaves out take no share of it. */
            if (span_slot >= 0 && slot != span_slot) continue;
            const Request& rr = *reqs_[(size_t)slot]->req;
            const int64_t tg = reqs_[(size_t)slot]->seq_len();
            const bool pf = (rr.n_computed < (int64_t)rr.prompt.size()) || (rr.n_computed + 1 < tg);
            if (pf) ++behind_pf; else behind_dec += dec_row_tok;
        }
    }
    const int64_t admit_room = std::min<int64_t>(
        (int64_t)free_cards_.size(), std::max<int64_t>(0, admit_cap - (int64_t)running_.size()));
    const int64_t mixed_target_waits = mixed_target_active_
        ? std::min<int64_t>((int64_t)waiting_.size(), admit_room) : 0;
    const bool admit_waits = share_step && !waiting_.empty() && !free_cards_.empty() &&
                             (int64_t)running_.size() < admit_cap;
    /* The first prefill chunk held back this step (its index in plan_.e before the sort) and what
     * it would have taken: whatever the work it made room for did not use goes back to it. */
    int32_t capped_at = -1;
    int64_t capped_full = 0;

    /* The verify gate's view of the step: every decoding sequence's own row, before any drafts. */
    if (lookup_gate_on_) {
        gate_rows_ = 0;
        for (int32_t slot : running_) {
            const SchedReq& g = *reqs_[(size_t)slot];
            if (!g.req) continue;
            const Request& gr = *g.req;
            if (gr.n_computed >= (int64_t)gr.prompt.size() && gr.n_computed + 1 >= g.seq_len())
                ++gate_rows_;
        }
        gate_tokens_ = (double)gate_rows_;
    }

    /* Clear any stale per-step grammar-jump peek cache from a prior step. */
    for (int32_t slot : running_) reqs_[(size_t)slot]->grammar_jump_cache_n = -1;

    /* Arm A (--spec-verify-budget) & Arm B (--spec-online-estimator): compute per-sequence decode
     * draft caps before the planning loop so total decode verify rows sum(1 + k_i) <= budget. */
    if (cfg_.spec_verify_budget > 0 || cfg_.spec_online_estimator)
        plan_spec_budget_step_locked(depth, span_slot);

    /* ---------------------------------------------------------- running requests first */
    /* Continuous batching: requests already holding blocks are served before new ones are
     * admitted, so new work never preempts work half done. */
    for (size_t i = 0; i < running_.size(); ) {
        if ((int64_t)plan_.e.size() >= cfg_.max_seqs || budget <= 0) break;
        /* A spanned step holds one sequence (RadBuildCtx::max_mixed_tok): the one chosen above. */
        if (cfg_.prefill_span > 1 && span_now_ && !plan_.e.empty()) break;
        if (span_slot >= 0 && running_[i] != span_slot) { ++i; continue; }

        int32_t slot = running_[i];
        SchedReq& s = *reqs_[(size_t)slot];
        Request& r = *s.req;
        if (s.exporting
#ifdef RAD_OMNI_ONLY
            || s.coproc_waiting
#endif
        ) { ++i; continue; }

        const int64_t target = s.seq_len();
        const bool prefill = (r.n_computed < (int64_t)r.prompt.size()) ||
                             (r.n_computed + 1 < target);
        if (share_step) {
            if (prefill) behind_pf = std::max<int64_t>(0, behind_pf - 1);
            else         behind_dec = std::max<int64_t>(0, behind_dec - dec_row_tok);
        }

        int64_t ckpt = -1;
        int64_t want;
        if (prefill && hold_prefill) { ++held_prefill_; ++i; continue; }
        if (prefill) {
            const int64_t shares = share_step ? behind_pf + (admit_waits ? 1 : 0) : 0;
            const int64_t mixed_target_shares = mixed_target_active_ ? behind_pf + mixed_target_waits : 0;
            const int64_t reserve = share_step ? behind_dec + share_tok * shares : 0;
            const int64_t cap = busy_cap(r.n_computed, target, budget, reserve, !plan_.e.empty(),
                                         /*rows_only=*/shares == 0, mixed_target_shares, behind_dec);
            const int64_t end = chunk_end(r, target);
            want = plan_chunk(r.n_computed, end, cap, &ckpt, r.checkpoint_at, &r);
            /* A run read both ways (bidi_fit) the share cannot hold takes the step instead. */
            if (want <= 0 && cap < budget && prog_->encoder.bidirectional &&
                (!mixed_target_active_ || r.media))
                want = plan_chunk(r.n_computed, end, budget, &ckpt, r.checkpoint_at, &r);
            else if (cap < budget && want > 0 && capped_at < 0) {
                const int64_t full = plan_chunk(r.n_computed, end, budget, nullptr,
                                                r.checkpoint_at, &r);
                if (want < full) { capped_at = (int32_t)plan_.e.size(); capped_full = full; }
            }
            /* A prefill with no room left does not end the walk: it takes nothing this step, but
             * a decode row behind it needs only 1 + its window. With --busy-prefill-chunk off the
             * walk stops here. */
            if (want <= 0 && share_step) { ++i; continue; }
        } else {
            /* A verify step is 1 + n_draft query rows, which is why attention kernels take a
             * query length (spec §10). */
            /* The final speculation gate. It must be here, not only in set_draft, because the
             * n-gram fallback below fills any empty proposal; refusing upstream alone would just
             * swap in a different draft. See Request::may_speculate.
             *
             * The cap is the sequence's own window: `depth`, or under the adaptive policy what
             * its acceptance of the head's drafts pays for. That estimate says nothing about the
             * n-gram fallback, so the fallback is held to the step's window, as deep as the head
             * drafts this step and no deeper. */
            resolve_decode_draft_locked(s, r, depth);
            if (s.spec_step_cap >= 0 && s.n_draft > s.spec_step_cap) s.n_draft = s.spec_step_cap;
            if (s.draft_grammar_jump && s.n_draft <= 0) s.draft_grammar_jump = false;
            want = 1 + s.n_draft;
            if (s.draft_grammar_jump && want > budget && budget >= 1) {
                s.n_draft = (int32_t)(budget - 1);
                if (s.n_draft <= 0) { s.n_draft = 0; s.draft_grammar_jump = false; }
                want = 1 + s.n_draft;
            }
            if (want > budget) {
                want = 0;
                if (s.draft_ngram) {
                    s.n_draft      = 0;
                    s.draft_ngram  = false;
                    s.draft_suffix = false;
                }
            }
        }
        if (want <= 0) break;   /* the budget is spent; the rest of running_ waits a step */

        /* Never evict or preempt another request solely to fit extra grammar-jump draft tokens:
         * trim the jump chain to available KV headroom first. */
        if (!prefill && s.draft_grammar_jump && s.n_draft > 0 &&
            !kv_->can_grow(r.id, r.n_computed + want)) {
            while (s.n_draft > 0) {
                --s.n_draft;
                want = 1 + s.n_draft;
                if (s.n_draft == 0) { s.draft_grammar_jump = false; break; }
                if (kv_->can_grow(r.id, r.n_computed + want)) break;
            }
        }

        /* KV first; on refusal preempt from the back (lowest priority, latest arrival), the one
         * that would be re-admitted last anyway. Reclaiming from the cache is tried first, but
         * only kEvictRounds times; past that the shortfall is preemption's to fix. */
        int evict_rounds = 0;
        bool failed = false, yielded = false, wait_export = false;
        while (kv_->ensure_from(r.id, r.n_computed + want, r.n_computed) < 0) {
            if (++evict_rounds <= kEvictRounds && pc_ && cfg_.prefix_cache &&
                pc_->evict(kEvictBlocks) > 0)
                continue;
            size_t victim_idx = running_.size();
            for (size_t k = running_.size(); k-- > i; ) {
                if (!reqs_[(size_t)running_[k]]->export_busy()) { victim_idx = k; break; }
            }
            const bool no_victim = (victim_idx == running_.size());
            const bool last = victim_idx == i;
            bool other_export_copy = false;
            if (last) {
                for (size_t k = 0; k < running_.size(); ++k) {
                    if (k != i && reqs_[(size_t)running_[k]]->export_busy()) {
                        other_export_copy = true;
                        break;
                    }
                }
            }
            const bool has_export_copy = no_victim || (last && other_export_copy);
            if (!kv_->can_ever_fit(r.n_computed + want) || (last && i == 0 && !has_export_copy)) {
                RAD_WARN("request %llu failed: the KV pool cannot hold %lld tokens%s",
                         (unsigned long long)r.id, (long long)(r.n_computed + want),
                         kv_->can_ever_fit(r.n_computed + want)
                             ? " and nothing else is left to preempt"
                             : " at any occupancy");
                close_request(s, ReqState::Failed, "kv_exhausted", s.export_busy(), true, RAD_E_FULL,
                              "the KV pool cannot hold it");
                failed = true;
                break;
            }
            if (has_export_copy) { wait_export = true; break; }
            if (victim_idx + 1 < running_.size()) {
                const int32_t vslot = running_[victim_idx];
                running_.erase(running_.begin() + (ptrdiff_t)victim_idx);
                running_.push_back(vslot);
            }
            if (preempt_back() == PreemptResult::PreemptedPublished) evict_rounds = 0;
            preempted_here = true;
            if (last) { yielded = true; break; }
        }
        if (failed || yielded) {
            if (capped_at == (int32_t)plan_.e.size()) capped_at = -1;
            continue;
        }
        if (wait_export) {
            if (capped_at == (int32_t)plan_.e.size()) capped_at = -1;
            ++i;
            continue;
        }

        StepEntry e;
        e.req = &r;
        e.seq = r.id;
        e.slot = slot;
        e.card = s.card;
        e.n_tokens = (int32_t)want;
        e.ctx_len = (int32_t)r.n_computed;
        e.n_spec = prefill ? 0 : s.n_draft;
        /* Keep the request's window equal to the entry's. Sampler::build_step sizes its staging
         * from Request::n_draft (1 + n_draft rows) while the batch sizes its logits rows from
         * `n_spec`; setting only one makes the sampler stage the wrong number of rows. Set here,
         * once, where the window is decided. */
        r.n_draft = e.n_spec;
        r.draft   = e.n_spec ? s.draft : nullptr;
        /* One-based: the number of tokens the previous step committed, with the rolling windows
         * read at `n_accepted - 1`, so 0 is never valid. A prefill rolls nothing back, which is
         * 1, as the kernels assume when the operand is absent (ple_conv's contract). Every chunk
         * after the first is warm (`has_init` is the context length), and a warm read at -1 would
         * take the slot before: the previous channel's sample in ple_conv, a foreign token in
         * ngram_ids. */
        e.n_accepted = prefill ? 1 : r.n_accepted + 1;
        e.conv_cursor = s.conv_cursor;
        e.draft = s.draft;
        e.n_draft = s.n_draft;
        e.is_prefill = prefill;
        e.ngram = !prefill && s.draft_ngram && s.n_draft > 0;
        e.suffix = e.ngram && s.draft_suffix;
        e.grammar_jump = !prefill && s.draft_grammar_jump && s.n_draft > 0;
        /* A suffix, hybrid prompt-lookup, or grammar-jump chain has no model node: the coupled
         * sampler binds no state to any row of it (core/sample/sampler.cpp), whatever stale state
         * the head's own draft for these positions left. */
        r.draft_suffix = e.suffix;
        r.draft_ngram  = e.ngram;
        r.draft_grammar_jump = e.grammar_jump;
        /* A tree drafter's parents, unless prompt lookup or grammar jump replaced its proposal
         * with a chain. */
        e.draft_parent = (!prefill && s.draft_tree && !e.ngram && !e.grammar_jump)
                             ? s.draft_par : nullptr;
        r.draft_parent = e.n_spec ? e.draft_parent : nullptr;
        e.produces_token = (r.n_computed + want >= target);
        /* The snapshot a hit resumes from, consumed once: the state is in the slot for the whole
         * sequence after this, and restoring it again on a later chunk would rewind it. */
        e.ckpt_restore = s.ckpt_src;
        s.ckpt_src = -1;
        e.attn_cached = s.attn_cached;
        e.attn_cached_mask = s.attn_cached_mask;
        /* The checkpoint is the state after the chunk's token at `ckpt`: its last, where the split
         * put the interval boundary there, or inside it for a window snapshot (plan_chunk). */
        if (ckpt > 0) reserve_ckpt(e, r, ckpt, (int32_t)(ckpt - r.n_computed - 1));
        s.entry = (int32_t)plan_.e.size();
        s.sched_tokens = (int32_t)want;
        plan_.e.push_back(e);
        plan_.n_tok += want;
        if (prefill && mixed_target_active_) {
            mixed_target_prefill_planned_ += want;
        }
        if (!prefill && s.n_draft > plan_.n_spec) plan_.n_spec = s.n_draft;
        budget -= want;
        ++i;
    }

    /* ---------------------------------------------------------- admission */
    /* Skipped in a step that preempted: the pool just refused a request that already had blocks,
     * so it would refuse a new one, and the queue's front is now the preempted request. */
    if (!preempted_here && !hold_prefill) {
        score_waiting();
        /* `at` walks the queue and `took_` is what it admitted: a request whose media is not
         * encoded yet stays where it is and the one behind it is asked, so the queue is compacted
         * after the walk rather than cut at its front. Only probe/reorder the cache-aware window
         * when an admission can actually proceed this step. */
        const bool can_admit = !waiting_.empty() &&
                               !free_cards_.empty() &&
                               (int64_t)running_.size() < admit_cap &&
                               (int64_t)plan_.e.size() < admit_cap &&
                               budget > 0 &&
                               !(cfg_.prefill_span > 1 && span_now_ && !plan_.e.empty());
        const bool lpm_sibling_on = lpm_sibling_eligible();
        cache_win_.clear();
        cache_win_pos_.clear();
        lpm_leaders_.clear();
        if (lpm_sibling_on && can_admit) {
            for (int32_t rslot : running_) {
                const SchedReq& rs = *reqs_[(size_t)rslot];
                if (!rs.req || rs.req->state != ReqState::Running || rs.req->embed ||
                    rs.pending_free || rs.req->parcel_in || rs.req->parcel_out)
                    continue;
                if (rs.req->n_computed < (int64_t)rs.req->prompt.size()) {
                    lpm_leaders_.push_back(LpmLeaderInfo{ rslot });
                }
            }
        }
        size_t step_new_probes = 0;
        CacheWindowResult cache_win =
            can_admit ? apply_cache_aware_window(&step_new_probes) : CacheWindowResult{};
        bool cache_win_active = cache_win.active();
        const int64_t lpm_align = lpm_sibling_on ? lpm_prefix_align() : 0;
        const int64_t lpm_min_sh = lpm_sibling_on ? lpm_min_shared(lpm_align) : 0;
        const int64_t lpm_max_skips = std::max<int64_t>(1, cfg_.cache_aware_max_skips);
        const uint64_t lpm_gen = (lpm_sibling_on && pc_) ? pc_->cache_generation() : 0;
        const int64_t lpm_now_us = lpm_sibling_on ? mono_us() : 0;
        const uint64_t cur_step_tag = (uint64_t)m_.steps + 1;
        size_t lpm_defer_checks = 0;
        size_t lpm_deferred_this_step = 0;
        auto lpm_window_leader_info = [&](int32_t sl, int64_t* out_ckpt) -> int64_t {
            if (out_ckpt) *out_ckpt = 0;
            if (!lpm_sibling_on) return 0;
            for (const CacheWindowEntry& ce : cache_win_) {
                if (ce.slot == sl) {
                    if (ce.is_leader && ce.sibling_pos > 0) {
                        if (out_ckpt) *out_ckpt = ce.sibling_ckpt;
                        return ce.sibling_pos;
                    }
                    return 0;
                }
            }
            return 0;
        };
        took_.clear();
        admitted_slots_.clear();
        size_t at = 0;
        bool reclaimed_idle_states = false;
        /* True iff `sl` sits ahead of an earlier ready peer in `cache_win_` (some later entry
         * `cache_win_[j]` with `j > k` has `orig_idx < cache_win_[k].orig_idx`, which is both
         * necessary and sufficient for `sl` to move behind an older peer when FIFO order is
         * restored). Unmoved skipped middle waiters, demoted front waiters, and post-window or
         * preempted requests return false and are never torn down. */
        auto is_promoted = [&](int32_t sl) -> bool {
            if (!cache_win_active) return false;
            for (size_t k = 0; k < cache_win_.size(); ++k) {
                if (cache_win_[k].slot != sl) continue;
                const uint32_t oi = cache_win_[k].orig_idx;
                for (size_t j = k + 1; j < cache_win_.size(); ++j)
                    if (cache_win_[j].orig_idx < oi) return true;
                return false;
            }
            return false;
        };
        auto release_promoted_attempt = [&](SchedReq& ps) {
            if (!ps.req) return;
            if (ps.req->n_computed > 0 || ps.attn_cached > 0 || kv_->has_sequence(ps.req->id))
                undo_hit(ps);
            if (kv_->has_sequence(ps.req->id)) kv_->free_sequence(ps.req->id);
            if (cfg_.prefix_cache && pc_) pc_->release(*ps.req);
        };
        auto restore_fifo_fallback = [&]() -> bool {
            if (!cache_win_active || !took_.empty()) return false;
            std::sort(waiting_.begin(), waiting_.end(),
                      [&](int32_t a, int32_t b) { return ahead_of(a, b); });
            cache_win_active = false;
            at = 0;
            lpm_defer_checks = 0;
            lpm_deferred_this_step = 0;
            return true;
        };
        while (at < waiting_.size() &&
               (int64_t)(running_.size() + took_.size()) < admit_cap &&
               (int64_t)plan_.e.size() < admit_cap && budget > 0) {
            /* A step planned for one prefill holds that one (span_now_ above). */
            if (cfg_.prefill_span > 1 && span_now_ && !plan_.e.empty()) break;
            int32_t slot = waiting_[at];
            SchedReq& s = *reqs_[(size_t)slot];
            /* Generation reserves one position after the prompt. An embedding consumes just
             * the prompt, so its exact context boundary fits without a generation slot.
             * close_request removes a refused input from waiting_, so `at` names the next one. */
            if (ctx_limit_ > 0 &&
                (s.seq_len() > ctx_limit_ || (!s.req->embed && s.seq_len() == ctx_limit_))) {
                RAD_WARN("request %llu failed: %lld tokens leave no room in a %lld-token context",
                         (unsigned long long)s.req->id, (long long)s.seq_len(),
                         (long long)ctx_limit_);
                close_request(s, ReqState::Failed, "context_length_exceeded", false, true,
                              RAD_E_FULL, "it leaves no room in the context");
                continue;
            }
            /* Media gate: if an item is already queued for the encoder, wait without repeating a
             * prefix lookup. If prefix caching cannot cover any unencoded item's span, gate here
             * before admission; otherwise admit_one resolves the KV prefix hit first so earlier
             * cached images are never re-encoded. */
            if (s.req->media) {
                if (media_waiting_queued(s)) { ++at; continue; }
                if (!(cfg_.prefix_cache && cfg_.prefix_cache_media_skip && pc_ &&
                      media_has_skippable_span(*s.req)) &&
                    !media_ready(s, s.req->n_computed)) {
                    ++at;
                    continue;
                }
            }
            /* Leave one share for the next queued request when there is one and a slot for it
             * (busy_cap). Embed inputs are whole-or-nothing, so a share could only turn their
             * admission into a refusal. */
            const int64_t areserve =
                share_step && !s.req->embed && at + 1 < waiting_.size() &&
                (int64_t)(running_.size() + took_.size()) + 1 < admit_cap &&
                (int64_t)plan_.e.size() + 1 < admit_cap && free_cards_.size() > 1
                    ? share_tok : 0;
            admit_full_ = 0;
            admit_next_step_ = false;
            admission_failure_ = AdmissionFailure::None;
            admission_reclaim_pending_ = false;
            const int64_t mixed_target_shares = mixed_target_active_
                ? std::min<int64_t>(
                    (int64_t)waiting_.size() - (int64_t)at - 1,
                    std::min<int64_t>(
                        admit_cap - (int64_t)plan_.e.size() - 1,
                        (int64_t)free_cards_.size() - 1))
                : 0;
            /* Sibling-Aware LPM deferral: if an active in-flight leader (in running_ or admitted
             * earlier this step) is prefilling an uncached shared prefix with this fresh waiter,
             * defer this waiter until the leader publishes the shared prefix + checkpoint. Strictly
             * bounded by `--lpm-sibling-window` checks, shared `kMaxNewProbesPerStep` probe budget,
             * and anti-starvation caps (`cache_skips`, `sched_max_wait_ms`, `lpm_defer_steps`),
             * while remaining non-blocking so unrelated waiters behind it still admit. */
            if (lpm_sibling_on && lpm_deferred_this_step > 0 &&
                lpm_defer_checks >= (size_t)cfg_.lpm_sibling_window)
                break;
            const int64_t lpm_wait_us = lpm_sibling_on ? (lpm_now_us - s.wait_since_us()) : 0;
            if (lpm_sibling_on && lpm_align > 0 && lpm_min_sh > 0 && !lpm_leaders_.empty() &&
                lpm_defer_checks < (size_t)cfg_.lpm_sibling_window &&
                s.req->state == ReqState::Waiting && s.req->n_computed == 0 &&
                !s.restoring && !s.req->embed && !s.req->parcel_in && !s.req->parcel_out &&
                s.cache_skips < lpm_max_skips &&
                !(cfg_.sched_max_wait_ms > 0 && lpm_wait_us > 0 &&
                  lpm_wait_us / 1000 >= cfg_.sched_max_wait_ms)) {
                ++lpm_defer_checks;
                int32_t match_leader = -1;
                int64_t match_shared = 0;
                if (s.lpm_cached_leader_id != 0) {
                    for (const LpmLeaderInfo& li : lpm_leaders_) {
                        const SchedReq& ls = *reqs_[(size_t)li.slot];
                        if (!ls.req || ls.req->id != s.lpm_cached_leader_id) continue;
                        if (s.lpm_cached_shared >= lpm_min_sh &&
                            leader_can_deliver_locked(li, s.lpm_cached_shared)) {
                            match_leader = li.slot;
                            match_shared = s.lpm_cached_shared;
                        }
                        break;
                    }
                    if (match_leader < 0) {
                        s.lpm_cached_leader_id = 0;
                        s.lpm_cached_shared = 0;
                    }
                }
                if (match_leader < 0) {
                    for (const LpmLeaderInfo& li : lpm_leaders_) {
                        SchedReq& ls = *reqs_[(size_t)li.slot];
                        const int64_t sh = sibling_shared_prefix(ls, s, lpm_align);
                        if (sh < lpm_min_sh || sh <= match_shared) continue;
                        if (!leader_can_deliver_locked(li, sh)) continue;
                        match_leader = li.slot;
                        match_shared = sh;
                    }
                    if (match_leader >= 0) {
                        s.lpm_cached_leader_id = reqs_[(size_t)match_leader]->req->id;
                        s.lpm_cached_shared = match_shared;
                    }
                }
                if (match_leader >= 0 && match_shared >= lpm_min_sh) {
                    const int64_t step_tok = std::max<int64_t>(cfg_.max_tok, 1);
                    const int64_t est_steps = (match_shared + step_tok - 1) / step_tok + 2;
                    const int64_t max_defer = std::clamp<int64_t>(est_steps, 4, 64);
                    if (s.lpm_defer_steps < max_defer) {
                        int32_t cur_hit = 0;
                        bool have_probe = false;
                        if (lpm_gen != 0 && s.probe_gen == lpm_gen) {
                            cur_hit = s.probe_hit_cached;
                            have_probe = true;
                        } else if (step_new_probes < kMaxNewProbesPerStep) {
                            cur_hit = pc_->probe_hit(*s.req);
                            ++m_.cache_aware_probes;
                            ++step_new_probes;
                            if (lpm_gen != 0) {
                                s.probe_gen = lpm_gen;
                                s.probe_hit_cached = cur_hit;
                            }
                            have_probe = true;
                        }
                        if (!have_probe) {
                            if (lpm_deferred_this_step > 0) break;
                        } else {
                            cur_hit = lpm_effective_hit(*s.req, cur_hit);
                            if (match_shared - cur_hit >= lpm_min_sh) {
                                SchedReq& ls = *reqs_[(size_t)match_leader];
                                if (ls.lpm_publish_at == 0 || match_shared < ls.lpm_publish_at)
                                    ls.lpm_publish_at = match_shared;
                                if (match_shared > ls.lpm_publish_max)
                                    ls.lpm_publish_max = match_shared;
                                if (geo_.checkpoints() && ls.req->n_computed < match_shared) {
                                    const int64_t cur_ckpt =
                                        (ls.req->checkpoint_at > 0 && geo_.quantum > 0)
                                            ? (ls.req->checkpoint_at / geo_.quantum * geo_.quantum)
                                            : 0;
                                    if (ls.req->checkpoint_at == 0 ||
                                        (ls.lpm_armed_ckpt && cur_ckpt <= ls.req->n_computed)) {
                                        ls.req->checkpoint_at = match_shared;
                                        ls.lpm_armed_ckpt = true;
                                    }
                                }
                                if (s.lpm_defer_step != cur_step_tag) {
                                    ++s.lpm_defer_steps;
                                    s.lpm_defer_step = cur_step_tag;
                                }
                                ++lpm_deferred_this_step;
                                if (!s.lpm_deferred) {
                                    s.lpm_deferred = true;
                                    ++m_.lpm_sibling_reorders;
                                }
                                ++at;
                                continue;
                            }
                        }
                    }
                }
            }
            /* Arm a sibling-group leader with its shared prefix target before admit_one() so its
             * very first chunk splits & checkpoints at the shared boundary; rolled back if
             * admission fails. */
            const int64_t prev_ckpt_at = s.req->checkpoint_at;
            const bool    prev_armed_ckpt = s.lpm_armed_ckpt;
            const int64_t prev_pub_at = s.lpm_publish_at;
            const int64_t prev_pub_max = s.lpm_publish_max;
            int64_t leader_ckpt = 0;
            const int64_t leader_pos =
                (s.req->state == ReqState::Waiting && s.req->n_computed == 0 && !s.req->embed)
                    ? lpm_window_leader_info(slot, &leader_ckpt) : 0;
            if (leader_pos > 0) {
                const int64_t pub_first =
                    (leader_ckpt > 0 && s.req->checkpoint_at == 0)
                        ? std::min(leader_pos, leader_ckpt) : leader_pos;
                if (s.lpm_publish_at == 0 || pub_first < s.lpm_publish_at)
                    s.lpm_publish_at = pub_first;
                if (leader_pos > s.lpm_publish_max)
                    s.lpm_publish_max = leader_pos;
                if (geo_.checkpoints() && s.req->checkpoint_at == 0) {
                    s.req->checkpoint_at = (leader_ckpt > 0) ? leader_ckpt : leader_pos;
                    s.lpm_armed_ckpt = true;
                }
            }
            const bool prev_restore_waited = s.restore_waited;
            const int as = admit_one(s, budget, areserve,
                                     std::max<int64_t>(0, mixed_target_shares));
            if (as != RAD_OK && leader_pos > 0) {
                s.req->checkpoint_at = prev_ckpt_at;
                s.lpm_armed_ckpt = prev_armed_ckpt;
                s.lpm_publish_at = prev_pub_at;
                s.lpm_publish_max = prev_pub_max;
            }
            /* An idle engine that cannot start this request will not be able to on the next
             * step either: nothing is running to free a block or a slot. Fail it and ask the
             * next, instead of returning an empty plan forever (every waiter stays Waiting,
             * the GPU idles). A refusal that is only a wait for a deferred restore
             * (admit_next_step_) still waits. */
            if (idle_refuse_ && as < 0 && running_.empty() && took_.empty() && plan_.e.empty() &&
                n_restoring_ == 0 && !admit_next_step_ && s.req) {
                idle_refuse_ = false;
                RAD_WARN("request %llu failed: its prompt of %zu tokens does not fit the KV "
                         "cache with nothing running (%s); a larger cache (gpu memory, "
                         "kv-cache-dtype) or a shorter prompt serves it",
                         (unsigned long long)s.req->id, s.req->prompt.size(), rad_strerror(as));
                close_request(s, ReqState::Failed, "idle_admission", false, true, as,
                              "the prompt does not fit the KV cache with nothing running");
                continue;
            }
            /* A preempted request waiting for its whole-recompute gate lets the next one be asked;
             * an overdue one does not. The room the overdue path made this step is for it, and a
             * request queued behind it would take that room back: a victim just forced off for it,
             * its prompt published, needs almost nothing to come back, and under KV pressure the
             * same victim was forced off and re-admitted 26 times in 16 s while the overdue request
             * waited. */
            if (as == kAdmitWait) {
                if (!media_wait_ && !s.restoring && s.req->state == ReqState::Preempted &&
                    preempt_wait_overdue(s))
                    break;
                /* A fresh prompt waiting for room holds the queue behind it: shorter requests
                 * admitted past it would keep taking the room it waits for, and nothing ages a
                 * waiting fresh request the way an overdue preempted one is aged. If a younger
                 * warm request was promoted ahead of the FIFO front and does not fit, fall back
                 * to FIFO in the same step so an older waiter that does fit is never stalled. */
                if (room_wait_) {
                    if (is_promoted(slot) && !s.restoring) {
                        s.restore_waited = prev_restore_waited;
                        release_promoted_attempt(s);
                        if (restore_fifo_fallback()) continue;
                    }
                    break;
                }
                if (is_promoted(slot) && !s.restoring) {
                    s.restore_waited = prev_restore_waited;
                    release_promoted_attempt(s);
                }
                ++at;
                continue;
            }
            if (as < 0 && admission_failure_ == AdmissionFailure::Allocator) {
                close_request(s, ReqState::Failed, "admission_allocator", false, true, as,
                              "cache allocation failed during admission");
                continue;
            }
            /* Keep FIFO while a runner can free room, or a deferred owner still needs its
             * fence. Otherwise an idle, fresh head has no actor that can repair a shortage:
             * reclaim idle state slots once, then fail it through normal ownership cleanup.
             * Eviction that reached its work bound while progressing gets another pass. */
            if (as < 0 && admission_failure_ == AdmissionFailure::Capacity &&
                s.req && s.req->state != ReqState::Preempted && running_.empty() &&
                took_.empty() && plan_.e.empty() && n_restoring_ == 0 && !admit_next_step_ &&
                n_deferred_ == 0) {
                if (!reclaimed_idle_states) {
                    reclaimed_idle_states = true;
                    if (kv_->release_idle_states() > 0) continue;
                }
                if (!admission_reclaim_pending_) {
                    close_request(s, ReqState::Failed, "admission_capacity", false, true, as,
                                  "cache capacity unavailable on an idle engine");
                    continue;
                }
            }
            /* An overdue preempted prefill on an idle engine that still cannot be admitted will
             * not become admissible by waiting: nothing is running to finish and free the pool.
             * Fail it (spec §17) and ask the next request, instead of parking the step loop. Not
             * when this step admitted someone ahead of it (the budget or a card went to them) or
             * the refusal is a restore waiting a step for deferred releases: both clear by the
             * next step, and failing them lost two of ten preempted requests under KV pressure
             * once their prompts were published at the preemption (1. 11. 2026). */
            if (as < 0 && running_.empty() && took_.empty() && plan_.e.empty() &&
                n_restoring_ == 0 && !admit_next_step_ &&
                admission_failure_ != AdmissionFailure::ExternalCapacity &&
                s.req && s.req->state == ReqState::Preempted &&
                preempt_wait_overdue(s)) {
                RAD_WARN("request %llu failed: overdue preempted prefill could not be admitted "
                         "with nothing running (%s)",
                         (unsigned long long)s.req->id, rad_strerror(as));
                close_request(s, ReqState::Failed, "preempt_admission", false, true, as,
                              "overdue preempted prefill could not be admitted on an idle engine");
                continue;
            }
            if (as < 0) {
                /* If a promoted younger request failed admission, release any tentative prefix
                 * adoption / hold before moving it behind older waiters, and if nothing was
                 * admitted yet, fall back to canonical FIFO order in the same step. */
                if (is_promoted(slot)) {
                    release_promoted_attempt(s);
                    if (restore_fifo_fallback()) continue;
                }
                break;                     /* head of line: do not admit behind it */
            }
            if (admit_full_ > s.sched_tokens && capped_at < 0) {
                capped_at = (int32_t)plan_.e.size();
                capped_full = admit_full_;
            }

            Request& r = *s.req;
            StepEntry e;
            e.req = &r;
            e.seq = r.id;
            e.slot = slot;
            e.card = s.card;
            e.n_tokens = s.sched_tokens;
            e.ctx_len = (int32_t)r.n_computed;
            e.n_spec = 0;
            /* The sampler sizes its staging off the Request's own window, and a request back from
             * preemption may still carry a drafter's proposal. */
            r.n_draft = 0;
            r.draft = nullptr;
            r.draft_parent = nullptr;
            e.n_accepted = 1;               /* one-based; a prefill rolls nothing back */
            e.conv_cursor = s.conv_cursor;
            e.draft = s.draft;
            e.n_draft = 0;
            e.is_prefill = true;
            e.produces_token = (r.n_computed + s.sched_tokens >= s.seq_len());
            /* admit_one just set ckpt_src, and this is the entry it applies to. Consumed once:
             * restoring again on a later chunk would rewind the recurrence to the hit. */
            e.ckpt_restore = s.ckpt_src;
            s.ckpt_src = -1;
            e.attn_cached = s.attn_cached;
            e.attn_cached_mask = s.attn_cached_mask;
            if (s.pending_ckpt > 0)
                reserve_ckpt(e, r, s.pending_ckpt, (int32_t)(s.pending_ckpt - r.n_computed - 1));
            s.entry = (int32_t)plan_.e.size();
            plan_.e.push_back(e);
            plan_.n_tok += s.sched_tokens;
            if (mixed_target_active_) {
                mixed_target_prefill_planned_ += s.sched_tokens;
            }
            budget -= s.sched_tokens;
            s.lpm_defer_steps = 0;
            s.lpm_defer_step = 0;
            s.lpm_cached_leader_id = 0;
            s.lpm_cached_shared = 0;
            s.lpm_deferred = false;
            if (lpm_sibling_on && !r.embed && !r.parcel_in && !r.parcel_out &&
                r.n_computed < (int64_t)r.prompt.size()) {
                lpm_leaders_.push_back(LpmLeaderInfo{ slot });
            }
            took_.push_back(at);
            ++at;
        }
        if (!took_.empty()) {
            for (size_t i : took_) {
                const int32_t slot = waiting_[i];
                reqs_[(size_t)slot]->cache_skips = 0;
                admitted_slots_.push_back(slot);
                queue_insert(running_, slot);
            }
            size_t w = 0, k = 0;
            for (size_t i = 0; i < waiting_.size(); ++i) {
                if (k < took_.size() && took_[k] == i) { ++k; continue; }
                waiting_[w++] = waiting_[i];
            }
            waiting_.resize(w);
            /* Overdue preemptions check fit before the next admission walk.
             * These indices belong to the queue before compaction. */
            took_.clear();
        }
        if (cache_win_active) {
            /* Charge each bypassed still-waiting ready same-priority peer in `cache_win_` one skip
             * so no request can starve behind continuous warm arrivals, then restore canonical
             * FIFO order. Iterating `cache_win_` directly is O(|admitted| * W), immune to mid-step
             * `cache_generation()` bumps, and avoids per-pair EncoderCache lock/lookups; any
             * admitted or closed entry fails the `ReqState::Waiting` check. */
            for (int32_t adm_slot : admitted_slots_) {
                const SchedReq& adm = *reqs_[(size_t)adm_slot];
                if (!adm.req) continue;
                bool jumped = false;
                for (const CacheWindowEntry& ce : cache_win_) {
                    SchedReq& ws = *reqs_[(size_t)ce.slot];
                    if (!ws.req || ws.req->state != ReqState::Waiting || ws.req->n_computed != 0 ||
                        ws.restoring || media_waiting_queued(ws))
                        continue;
                    if (cache_win.lpm_mode && ws.lpm_defer_step == cur_step_tag)
                        continue;
                    if (ws.req->priority == adm.req->priority && ws.arrival < adm.arrival) {
                        ++ws.cache_skips;
                        jumped = true;
                    }
                }
                if (jumped) {
                    if (cache_win.lpm_mode) ++m_.lpm_sibling_reorders;
                    if (!cache_win.lpm_mode ||
                        (cfg_.cache_aware_window > 1 && adm.req->n_cached > 0 &&
                         cached_kv_utilisation() >= (float)cfg_.cache_aware_threshold))
                        ++m_.cache_aware_reorders;
                }
            }
            std::sort(waiting_.begin(), waiting_.end(),
                      [&](int32_t a, int32_t b) { return ahead_of(a, b); });
        }
    }

    /* Budget the held-back chunk reserved for others but they did not use goes back to it. The
     * reserve is a forecast: a decode row drafts less than its window, an admission is refused,
     * a step preempts and skips admission. A chunk held to the stager's floor in a step with
     * nothing else is the slow pass the floor exists to avoid, so the unused budget is returned,
     * as far as plan_chunk allows and only if the pool grants the blocks without preempting. */
    if (capped_at >= 0) {
        StepEntry& e = plan_.e[(size_t)capped_at];
        const Request& r = *e.req;
        SchedReq& s = *reqs_[(size_t)e.slot];
        const int64_t had = e.n_tokens;
        /* An explicit --busy-prefill-chunk N is a ceiling, not a forecast: the chunk grows back
         * to it at most. */
        int64_t limit = std::min(capped_full, had + budget);
        if (cfg_.busy_prefill_chunk > 0) limit = std::min(limit, std::max(had, cfg_.busy_prefill_chunk));
        if (mixed_target_active_ && mixed_target_.cap() > 0) {
            const int64_t other = std::max<int64_t>(0, mixed_target_prefill_planned_ - had);
            const int64_t left = std::max<int64_t>(0, mixed_target_.cap() - other);
            limit = std::min(limit, std::max(had, left));
        }
        int64_t ckpt = -1;
        const int64_t grown = e.ckpt_slot < 0 && limit > had
            ? plan_chunk(r.n_computed, chunk_end(r, s.seq_len()), limit, &ckpt, r.checkpoint_at, &r)
            : had;
        if (grown > had && kv_->ensure_from(r.id, r.n_computed + grown, r.n_computed) >= 0) {
            e.n_tokens = (int32_t)grown;
            e.produces_token = (r.n_computed + grown >= s.seq_len());
            if (ckpt > 0) reserve_ckpt(e, r, ckpt, (int32_t)(ckpt - r.n_computed - 1));
            s.sched_tokens = (int32_t)grown;
            plan_.n_tok += grown - had;
            if (mixed_target_active_) mixed_target_prefill_planned_ += grown - had;
            budget -= grown - had;
        }
        if (e.n_tokens < capped_full) ++m_.prefill_chunks_capped;
    }

    if (plan_.e.empty()) { interleave_left_ = 0; held_prefill_ = 0; return nullptr; }

    /* Decode rows first, so each half is contiguous. The running loop walks `running_` in
     * priority order, interleaving the two kinds; sorted, a block can issue the recurrent path
     * over one run of sequences and the chunked path over the other. cu_seqlens holds absolute
     * row offsets, so a sub-array needs no rebasing (RadBatch::n_seq_decode).
     *
     * Stable, so each half keeps the scheduler's order. `s.entry` indexes this vector and was
     * assigned before the sort, so every one is rewritten here; a stale index makes a request
     * read another's result. */
    {
        part_.clear();
        size_t w = 0;
        for (size_t i = 0; i < plan_.e.size(); ++i) {
            if (plan_.e[i].is_prefill) part_.push_back(plan_.e[i]);
            else plan_.e[w++] = plan_.e[i];
        }
        for (const StepEntry& e : part_) plan_.e[w++] = e;
    }
    for (size_t i = 0; i < plan_.e.size(); ++i) {
        StepEntry& e = plan_.e[i];
        if (e.slot >= 0 && (size_t)e.slot < reqs_.size()) reqs_[(size_t)e.slot]->entry = (int32_t)i;
    }

    /* Phase from what was scheduled; the run phase indexes bucket tables by it. A step with one
     * prefill chunk is MIXED, not DECODE, or it would pick the skinny-GEMM band for a large
     * GEMM. */
    bool any_pf = false; int64_t n_dec = 0;
    for (const StepEntry& e : plan_.e) { if (e.is_prefill) any_pf = true; else ++n_dec; }
    plan_.phase = any_pf && n_dec ? RAD_PHASE_MIXED
                : any_pf         ? RAD_PHASE_PREFILL
                                 : RAD_PHASE_DECODE;
    if (mixed_target_active_) {
        mixed_target_prefill_continues_ = false;
        for (const StepEntry& e : plan_.e)
            if (e.is_prefill && !e.produces_token) mixed_target_prefill_continues_ = true;
    }

    plan_.n_seq_decode = n_dec;
    plan_.n_tok_decode = 0;
    for (int64_t i = 0; i < n_dec; ++i) plan_.n_tok_decode += plan_.e[(size_t)i].n_tokens;
    /* The rows the card's acceptance reads (advance.h), in final order: each entry's token row of
     * its first verified position, its first sampled row, and its draft count. Entries that
     * produce a token get 1 + n_spec sampled rows each, in the order the builder writes out_ids
     * and the engine reads them back. */
    {
        int64_t k = 0;
        int32_t row = 0;
        for (StepEntry& e : plan_.e) {
            e.dev_tok = (int32_t)(k + e.n_tokens - 1 - e.n_spec);
            e.dev_out = e.produces_token ? row : -1;
            e.dev_aux = e.n_spec;
            if (e.produces_token) row += 1 + e.n_spec;
            k += e.n_tokens;
        }
    }
    /* Every snapshot this step restores from must still be in the store. The prefix cache keeps a
     * handed-out snapshot's slot until the next step begins (PrefixCache::begin_step), so this
     * should always hold; it is checked because restoring from a released slot reads another
     * session's state. A step that fails it is abandoned like a failed staging (below): the
     * request gives its hit back and is prefilled again. */
    bool lost_restore = false;
    for (const StepEntry& e : plan_.e) {
        if (e.ckpt_restore < 0 || kv_->checkpoint_held(e.ckpt_restore)) continue;
        RAD_ERR("sequence %llu was to resume from checkpoint slot %d, which the store no longer "
                "holds; its hit is given back and its prompt prefilled again",
                (unsigned long long)e.seq, (int)e.ckpt_restore);
        if (pc_) pc_->retire_ckpt_slot(e.ckpt_restore);
        lost_restore = true;
    }

    step_start_ = std::chrono::steady_clock::now();
    BatchBuilder::BuildFault fault;
    const RadBatch* b = lost_restore ? nullptr : builder_.build(plan_, *kv_, step_, &fault);
    if (!b) {
        /* Staging failed. Nothing was computed, so nothing is committed and n_computed did not
         * advance. If the failure belongs to one request (fault.seq != 0), close only that
         * request with an error so its blocks are released and the remaining requests keep
         * stepping on the next pass. Otherwise, propagate the step-wide or device error status
         * to the caller so the step loop does not mistake a failed build for idle.
         *
         * A restore cannot be re-scheduled: the entry consumed its checkpoint slot, and the next
         * step would run on as if the recurrent state were in place. Such a request gives its
         * hit back and returns to the queue for a fresh lookup. */
        bool closed_offender = false;
        for (StepEntry& e : plan_.e) {
            SchedReq& s = *reqs_[(size_t)e.slot];
            s.entry = -1;
            if (e.ckpt_slot >= 0 && e.ckpt_tok >= 0 && s.req) {
                const int64_t cpos = (int64_t)e.ctx_len + e.ckpt_tok + 1;
                (void)take_ckpt_skip(e.seq, cpos);
                if (pc_) pc_->abort_checkpoint(*s.req, cpos);
            }
            if (!lost_restore && fault.status < 0 && fault.seq != 0 &&
                e.seq == fault.seq && s.req) {
                close_request(s, ReqState::Failed, "batch_build_failed",
                              /*defer_free=*/s.export_busy(), /*publish=*/false,
                              fault.status, fault.why ? fault.why : "step batch build failed");
                closed_offender = true;
                continue;
            }
            if (e.ckpt_restore < 0 || !s.req) continue;
            undo_hit(s);
            drop_card(s);
            if (s.lpm_armed_ckpt) {
                s.req->checkpoint_at = 0;
                s.lpm_armed_ckpt = false;
            }
            s.lpm_publish_at = 0;
            s.lpm_publish_max = 0;
            s.lpm_published_at = 0;
            s.lpm_cached_leader_id = 0;
            s.lpm_cached_shared = 0;
            s.running = false;
            s.req->state = ReqState::Waiting;
            queue_erase(running_, s.slot);
            queue_insert(waiting_, s.slot);
        }
        plan_.reset();
        step_open_ = false;
        if (closed_offender) wake();
        if (!lost_restore && fault.status < 0 && !closed_offender && status)
            *status = fault.status;
        return nullptr;
    }

    /* Step-shape counters, updated only once the batch exists so failed builds never inflate
     * them. `steps_mixed` / `steps` shows how often a step carries both kinds of row.
     * `decode_rows_unspeculated` counts every decode row that took no draft, whatever the reason
     * (depth 0, an ineligible request, nothing to propose). */
    switch (plan_.phase) {
        case RAD_PHASE_PREFILL: ++m_.steps_prefill; break;
        case RAD_PHASE_MIXED:   ++m_.steps_mixed;   break;
        default:                ++m_.steps_decode;  break;
    }
    if (cfg_.spec_verify_budget > 0 || cfg_.spec_online_estimator)
        commit_spec_budget_starve_locked(plan_);
    if (cfg_.prefill_interleave != 0) {
        /* Armed only while a prompt continues past this step: after a last chunk nothing is left
         * to interleave, and holding would only keep the next request out. Nor after a chunk cut
         * at a chat prompt's history end (plan_chunk): what is left is the generation prompt and
         * under a quantum of history, a last chunk in all but name, which runs in the next step. */
        bool continues = false;
        for (const StepEntry& e : plan_.e) {
            if (!e.is_prefill || e.produces_token) continue;
            if (e.req && e.req->history_end > 0 && e.req->output.empty() &&
                (int64_t)e.ctx_len + e.n_tokens == e.req->history_end / geo_.quantum * geo_.quantum)
                continue;
            continues = true;
        }
        if (any_pf) interleave_left_ = any_decoding && (continues || !enc_want_.empty()) ? interleave_steps() : 0;
        else if (interleave_left_ > 0) --interleave_left_;
        if (held_prefill_ > 0) ++m_.steps_held;
    }
    for (const StepEntry& e : plan_.e)
        if (!e.is_prefill && e.n_spec == 0) ++m_.decode_rows_unspeculated;
    ++step_;
    step_open_ = true;
    open_start_ns_.store(step_start_.time_since_epoch().count(), std::memory_order_relaxed);
    open_phase_.store(plan_.phase, std::memory_order_release);
    return b;
}

/* ------------------------------------------------------------------ media */
bool Scheduler::prefill_continues() const {
    std::lock_guard<std::mutex> lk(mu_);
    /* Only the step being released has a plan to read. Between a commit and the next step (an
     * encoder pass is prepared there) `plan_` is the committed step's, whose requests in_step() no
     * longer holds: a cancel and reap may have released one. */
    if (stage_rows_ <= 0 || !step_open_) return false;
    /* The next step is held to decode rows (--prefill-interleave): experts staged for a chunk now
     * would be dropped by that step. */
    if (interleave_left_ > 0) return false;
    for (const StepEntry& e : plan_.e) {
        if (!e.is_prefill || e.slot < 0 || (size_t)e.slot >= reqs_.size() || !reqs_[(size_t)e.slot])
            continue;
        const int64_t left = reqs_[(size_t)e.slot]->seq_len() - ((int64_t)e.ctx_len + e.n_tokens);
        if (left >= stage_rows_) return true;
    }
    return false;
}

bool Scheduler::media_item_covered(const mm::PromptMedia& pm, size_t item_idx,
                                   int64_t n_computed) {
    if (n_computed <= 0) return false;
    bool has_run = false;
    for (const mm::RopeLayout::Run& run : pm.rope.runs) {
        if (run.item != (int32_t)item_idx || run.n <= 0) continue;
        has_run = true;
        if ((int64_t)run.tok + run.n > n_computed) return false;
    }
    return has_run;
}

bool Scheduler::media_has_skippable_span(const Request& r) {
    if (!r.media || r.prompt.size() < 2) return false;
    const int64_t max_reuse = (int64_t)r.prompt.size() - 1;
    const mm::PromptMedia& pm = *r.media;
    for (size_t pi = 0; pi < pm.items.size(); ++pi) {
        const mm::Item* it = pm.items[pi].item.get();
        if (!it || it->encoded) continue;
        if (media_item_covered(pm, pi, max_reuse)) return true;
    }
    return false;
}

bool Scheduler::media_waiting_queued(const SchedReq& s) const {
    if (!s.req || !s.req->media) return false;
    for (const mm::Placed& p : s.req->media->items) {
        if (p.item && !p.item->encoded && p.item->queued) return true;
    }
    return false;
}

int32_t Scheduler::media_prefix_safe_reuse(const mm::PromptMedia& pm, int32_t reuse) const {
    /* Only bidirectional vision runs attend across the whole run and therefore cannot be split
     * across a prefix-cache resume boundary. Causal media runs (and audio) keep `reuse` intact
     * while media_item_covered() ensures any partially covered item is still encoded. */
    if (!prog_ || !prog_->encoder.bidirectional || reuse <= 0 || pm.rope.runs.empty()) return reuse;
    const int64_t align = std::max<int64_t>(geo_.attn_block, 1);
    while (reuse > 0) {
        int64_t limit = reuse;
        for (const mm::RopeLayout::Run& run : pm.rope.runs) {
            if (run.n <= 0 || run.item < 0 || (size_t)run.item >= pm.items.size() ||
                !pm.items[(size_t)run.item].item)
                continue;
            if (pm.items[(size_t)run.item].item->kind == mm::Kind::Audio) continue;
            if ((int64_t)run.tok < reuse && reuse < (int64_t)run.tok + run.n)
                limit = std::min<int64_t>(limit, (int64_t)run.tok);
        }
        if (limit >= reuse) break;
        int64_t next = limit <= 0 ? 0 : (geo_.exact ? geo_.grid_floor(limit) : limit / align * align);
        if (next >= reuse) next = 0;
        reuse = (int32_t)next;
    }
    return reuse;
}

bool Scheduler::media_ready(SchedReq& s, int64_t n_computed) {
    bool ready = true;
    mm::PromptMedia& pm = *s.req->media;
    for (size_t pi = 0; pi < pm.items.size(); ++pi) {
        mm::Placed& p = pm.items[pi];
        if (!p.item) continue;
        mm::Item& it = *p.item;
        if (it.encoded) continue;
        if (cfg_.prefix_cache_media_skip && media_item_covered(pm, pi, n_computed)) continue;
        if (!it.queued && enc_cache_ && prog_) {
            const bool audio = it.kind == mm::Kind::Audio;
            const RadEncoderDecl& enc = audio ? prog_->audio_encoder : prog_->encoder;
            const bool ds41_scoped = !audio && ds41vision::budget() && !it.types.empty() &&
                                     enc.span_rows && enc.patch_dim == 592;
            if (!ds41_scoped) {
                const std::string& enc_name = audio ? prog_->audio_encoder_name : prog_->encoder_name;
                const mm::EncoderCacheKey key = mm::EncoderCache::make_key(it, enc, enc_name);
                if (key.valid_key() && enc_cache_->lookup(key, &it, /*count_miss=*/true)) {
                    it.encoded = true;
                    it.pixels.clear();
                    it.pixels.shrink_to_fit();
                    continue;
                }
            }
        }
        ready = false;
        if (!it.queued) {
            it.queued = true;
            enc_want_.push_back(EncWant{ s.req->id, p.item });
        }
    }
    return ready;
}

int64_t Scheduler::item_encoder_tokens(const mm::Item& it) {
    const int64_t rows = it.n_rows();
    if (rows > 0) return rows;
    const int64_t patches = it.n_seg > 0 ? it.patch_at(it.n_seg) : it.n_patch;
    return patches > 0 ? patches : 1;
}

void Scheduler::purge_encodes_for_locked(uint64_t req_id) {
    if (enc_want_.empty()) return;
    size_t write = 0;
    for (size_t read = 0; read < enc_want_.size(); ++read) {
        if (enc_want_[read].req_id == req_id) {
            if (enc_want_[read].item) enc_want_[read].item->queued = false;
            continue;
        }
        if (write != read) enc_want_[write] = std::move(enc_want_[read]);
        ++write;
    }
    enc_want_.resize(write);
}

bool Scheduler::has_decoding_locked() const {
    for (int32_t slot : running_) {
        const SchedReq& s = *reqs_[(size_t)slot];
        if (s.req && s.running && s.req->n_computed >= (int64_t)s.req->prompt.size()) return true;
    }
    return false;
}

bool Scheduler::has_running() const {
    std::lock_guard<std::mutex> lk(mu_);
    return !running_.empty();
}

bool Scheduler::encodes_pending() const {
    std::lock_guard<std::mutex> lk(mu_);
    return !enc_want_.empty();
}

bool Scheduler::encode_due() const {
    std::lock_guard<std::mutex> lk(mu_);
    if (enc_want_.empty()) return false;
    if (cfg_.prefill_interleave != 0 && interleave_left_ > 0 && has_decoding_locked()) return false;
    return true;
}

/* A pass of the encoder can run for seconds with no step, so no step publishes while it runs.
 * Its start and end are published here instead, and the observers' copy carries the start
 * (SchedMetrics::encode_started_ns): a reader adds the time since, and the encoder reads busy
 * while it encodes rather than all at once when it is done. Both publications wait out a reader
 * instead of skipping, and the end's counter update is made under pub_mu_, so no reader sees the
 * pass ended and its time not yet added, or the time since its start larger than the pass. */
void Scheduler::take_encodes(std::vector<std::shared_ptr<mm::Item>>* out) {
    std::lock_guard<std::mutex> pk(pub_mu_);
    {
        std::lock_guard<std::mutex> lk(mu_);
        out->clear();
        const int64_t max_items = cfg_.mm_max_encoder_items_per_step;
        const int64_t max_tokens = cfg_.mm_max_encoder_tokens_per_step;
        int64_t taken_items = 0;
        int64_t taken_tokens = 0;
        while (!enc_want_.empty()) {
            EncWant& front = enc_want_.front();
            /* Drop stale, already-encoded, or cancelled entries without charging budget. */
            bool live = front.item && !front.item->encoded &&
                        !front.item->cancelled.load(std::memory_order_acquire);
            if (live && front.req_id != 0) {
                auto bi = by_id_.find(front.req_id);
                if (bi == by_id_.end() || !reqs_[(size_t)bi->second] ||
                    !reqs_[(size_t)bi->second]->req) {
                    live = false;
                } else {
                    const ReqState st = reqs_[(size_t)bi->second]->req->state;
                    if (st != ReqState::Waiting && st != ReqState::Preempted) live = false;
                }
            }
            if (!live) {
                if (front.item) front.item->queued = false;
                enc_want_.pop_front();
                continue;
            }
            const int64_t cost = item_encoder_tokens(*front.item);
            /* Forward-progress guarantee: always admit at least one live item per gap even when
             * a single oversized item exceeds mm_max_encoder_tokens_per_step. */
            if (taken_items > 0) {
                if (max_items > 0 && taken_items >= max_items) break;
                if (max_tokens > 0 &&
                    (taken_tokens >= max_tokens || cost > max_tokens - taken_tokens))
                    break;
            }
            out->push_back(std::move(front.item));
            enc_want_.pop_front();
            ++taken_items;
            taken_tokens += cost;
        }
        if (out->empty()) return;
        enc_active_ = (int64_t)out->size();
        enc_started_ns_ = (int64_t)rad_mono_ns();
    }
    publish_held();
}

void Scheduler::requeue_encodes(std::vector<std::shared_ptr<mm::Item>>* items) {
    if (!items || items->empty()) return;
    std::lock_guard<std::mutex> lk(mu_);
    /* Drop any item whose owning request cancelled while this encoder pass ran; live unfinished
     * items stay ahead of newly queued items so one multi-pass request completes without starving. */
    for (auto it = items->rbegin(); it != items->rend(); ++it) {
        if (!*it || (*it)->cancelled.load(std::memory_order_acquire)) continue;
        enc_want_.push_front(EncWant{ 0, std::move(*it) });
    }
    items->clear();
}

void Scheduler::encodes_done(int64_t items, int64_t patches, double wall_s) {
    std::lock_guard<std::mutex> pk(pub_mu_);
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!enc_started_ns_) return;
        const int64_t elapsed_ns = std::max<int64_t>(0, (int64_t)rad_mono_ns() - enc_started_ns_);
        m_.encode_items += items;
        m_.encode_patches += patches;
        m_.encode_ns += elapsed_ns;
        enc_started_ns_ = 0;
        enc_active_ = 0;
        if (cfg_.prefill_interleave != 0 && has_decoding_locked()) {
            const double pass_s = wall_s >= 0.0 ? wall_s : (double)elapsed_ns * 1e-9;
            interleave_left_ = std::max(interleave_left_, interleave_steps_for(pass_s));
        }
    }
    publish_held();
}

/* ------------------------------------------------------------------ the step's head depth */
void Scheduler::draft_cycle() {
    if (!draft_.adaptive()) return;
    /* The rows the opening step will decode: every running sequence past its prompt. Those that
     * may speculate choose D through their estimates; the rest emit one token each, which still
     * counts in the step's yield and cost. A sequence still prefilling is neither. */
    draft_est_.clear();
    int n_rows = 0;
    for (int32_t slot : running_) {
        SchedReq& s = *reqs_[(size_t)slot];
        if (!s.req || !s.running) continue;
        const Request& r = *s.req;
        if (r.n_computed < (int64_t)r.prompt.size() || r.n_computed + 1 < s.seq_len()) continue;
        ++n_rows;
        if (r.may_speculate) draft_est_.push_back(&s.adapt);
    }
    (void)draft_.plan_step(draft_est_.data(), (int)draft_est_.size(), n_rows);
}

/* ------------------------------------------------------------------ the next step */
void Scheduler::expect_draft(uint64_t id, int n) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = by_id_.find(id);
    if (it == by_id_.end()) return;
    SchedReq& s = *reqs_[(size_t)it->second];
    /* Under the adaptive window the rounds ran for the deepest sequence; this one verifies the
     * first of them up to its own window. That is the cap serial_begin used: nothing commits
     * between the two, and D is the cycle's (draft_cycle). */
    if (draft_.adaptive() && n > 0) {
        const int cap = draft_cap(s);
        if (n > cap) n = cap;
    }
    s.draft_next = n > 0 ? n : 0;
}

const RadBatch* Scheduler::step_next() {
    std::lock_guard<std::mutex> lk(mu_);
    const RadBatch* b = step_next_locked();
    if (!b)
        for (const StepEntry& e : plan_.e)
            if (e.slot >= 0 && (size_t)e.slot < reqs_.size() && reqs_[(size_t)e.slot])
                reqs_[(size_t)e.slot]->draft_next = 0;
    return b;
}

void Scheduler::set_eog(std::vector<int32_t> ids) {
    std::lock_guard<std::mutex> lk(mu_);
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    eog_ = std::move(ids);
}

bool Scheduler::is_eog(int32_t id) const {
    return std::binary_search(eog_.begin(), eog_.end(), id);
}

static bool req_has_stop_token_id(const Request& r, int32_t tok) {
    for (int32_t id : r.sp.stop_token_ids)
        if (id == tok) return true;
    return false;
}

/* Whether the step just issued likely ends every request it carries: its token and accepted drafts
 * can reach each request's max_tokens, or its drafts hold an end-of-generation id (unless
 * ignore_eos). A step issued ahead behind it would verify nothing, yet the card would run its
 * forward pass and drafter passes, and a request arriving as the reply ends (a client's next turn)
 * would wait behind them, about a decode step of TTFT. A wrong guess costs one step built after
 * the commit instead of before it. */
bool Scheduler::ends_every_request() const {
    for (const StepEntry& e : plan_.e) {
        if (!e.produces_token || e.slot < 0 || (size_t)e.slot >= reqs_.size()) return false;
        const SchedReq& s = *reqs_[(size_t)e.slot];
        if (!s.req || s.req->state != ReqState::Running) return false;
        const Request& r = *s.req;
        const int32_t n_drafts = e.draft ? std::min(e.n_spec, e.n_draft) : 0;
        if (r.max_tokens > 0 && (int64_t)r.output.size() + 1 + n_drafts >= r.max_tokens) continue;
        if (n_drafts == 0) return false;
        bool end = false;
        for (int32_t k = 0; k < n_drafts && !end; ++k) {
            if ((int64_t)r.output.size() + k < (int64_t)r.sp.min_tokens) continue;
            end = (!r.ignore_eos && is_eog(e.draft[k])) || req_has_stop_token_id(r, e.draft[k]);
        }
        if (!end) return false;
    }
    return !plan_.e.empty();
}

const RadBatch* Scheduler::step_next_locked() {
    if (!step_open_ || next_open_ || plan_.e.empty()) return nullptr;
    /* An admission is a decision about the pool and the queue that the full step makes. */
    if (!waiting_.empty() || !enc_want_.empty() || n_restoring_ > 0) return nullptr;
    /* Once the hold is spent, the held chunk goes into the next full step rather than waiting
     * behind decode steps issued ahead. */
    if (held_prefill_ > 0 && interleave_left_ == 0) return nullptr;
    /* Before the loop below, which reserves the next step's KV. */
    if (ends_every_request()) return nullptr;
    /* The hybrid (scheduler.h): a sequence whose lookup matches long on the text committed so far
     * verifies the lookup's proposal next, which only step() can plan, after the commit. Off, this
     * is never entered and no step is held back from issuing ahead. */
    if (hybrid_on() && draft_.head_runs()) {
        for (const StepEntry& e : plan_.e) {
            if (e.slot < 0 || (size_t)e.slot >= reqs_.size()) continue;
            SchedReq& s = *reqs_[(size_t)e.slot];
            if (!s.req || !s.req->may_speculate) continue;
            int32_t look[RAD_SCHED_MAX_SPEC];
            int match = 0;
            if (lookup_into(s, draft_.next_depth(), look, &match, hybrid_match_) > 0 &&
                match >= hybrid_match_) {
                ++hybrid_unahead_;
                return nullptr;
            }
        }
    }

    plan_next_.reset();
    plan_next_.spec_is_tree = tree_;
    const bool use_spec_budget = cfg_.spec_verify_budget > 0 || cfg_.spec_online_estimator;
    const bool est_ready_next   = cfg_.spec_online_estimator && spec_est_.refits() > 0;
    const bool est_selects_next = est_ready_next && !cfg_.draft_depth_adaptive;
    const bool est_scores_next  = est_ready_next;
    if (use_spec_budget) {
        spec_slots_.clear();
        spec_cands_.clear();
        const size_t cap_seqs = spec_alloc_.size();
        for (const StepEntry& e : plan_.e) {
            if (e.slot < 0 || (size_t)e.slot >= reqs_.size()) return nullptr;
            SchedReq& s = *reqs_[(size_t)e.slot];
            if (!s.req || s.req->state != ReqState::Running || !s.running) return nullptr;
            const Request& r = *s.req;
            if (!e.produces_token || !r.speculation_fixed) return nullptr;
            if (cfg_.draft_suffix && s.suffix_hot) { ++m_.suffix_held_ahead; return nullptr; }
            if (cfg_.grammar_jump_forward && s.grammar_jump_hot) return nullptr;
#ifdef RAD_OMNI_ONLY
            if (s.coproc_hold_pipe || s.coproc_waiting) return nullptr;
#endif
            if (r.token_scores && r.max_tokens > 0 &&
                (int64_t)r.output.size() + 1 >= r.max_tokens) return nullptr;
            if (spec_slots_.size() >= cap_seqs) return nullptr;
            const size_t idx = spec_slots_.size();
            spec_slots_.push_back(e.slot);
            const int raw_want = std::min<int>(std::max<int>(0, s.draft_next), RAD_SCHED_MAX_SPEC);
            SpecBudgetSeq cand{};
            cand.starve_steps = s.spec_budget_starve;
            cand.remaining_tokens = seq_remaining_tokens(r);
            cand.fallback_alpha = seq_spec_alpha(s);
            spec_pruned_[idx] = 0;
            if (est_selects_next && raw_want > 0) {
                double* marg = &spec_marg_[idx * (size_t)RAD_SCHED_MAX_SPEC];
                bool pruned = false;
                const int rec = spec_est_recommend_for_seq_locked(s, raw_want, marg, &pruned);
                spec_pruned_[idx] = pruned ? 1u : 0u;
                cand.want = rec;
                cand.marginal = rec > 0 ? marg : nullptr;
            } else if (est_scores_next && raw_want > 0) {
                double* marg = &spec_marg_[idx * (size_t)RAD_SCHED_MAX_SPEC];
                const SpecOnlineParams& ep = spec_est_.params();
                const double bias = SpecOnlineEstimator::seq_logit_bias(
                    s.spec_acc_num, s.spec_acc_den, ep.global_baseline_prob());
                const float* qptr = s.spec_last_qmax_n > 0 ? s.spec_last_qmax : nullptr;
                (void)ep.recommend_depth(raw_want, qptr, s.spec_last_qmax_n,
                                         SpecOnlineParams::kDefaultRowCost, bias, marg);
                cand.want = raw_want;
                cand.marginal = marg;
            } else {
                cand.want = raw_want;
                cand.marginal = nullptr;
            }
            spec_cands_.push_back(cand);
        }
        spec_budget_allocate(cfg_.spec_verify_budget, spec_cands_.data(),
                             (int)spec_slots_.size(), spec_alloc_.data());
    }
    for (size_t idx = 0; idx < plan_.e.size(); ++idx) {
        const StepEntry& e = plan_.e[idx];
        if (e.slot < 0 || (size_t)e.slot >= reqs_.size()) return nullptr;
        SchedReq& s = *reqs_[(size_t)e.slot];
        if (!s.req || s.req->state != ReqState::Running || !s.running) return nullptr;
        Request& r = *s.req;
        /* A mid-prompt chunk continues as a prefill from where the host knows it is. A grammar
         * that cannot rewind decides at commit whether the next step may speculate; one that can,
         * or no grammar, keeps its answer. */
        if (!e.produces_token || !r.speculation_fixed) return nullptr;
        /* --draft-suffix: a sequence whose history ended in a recurring pattern at the last commit
         * is likely to continue it; its next step is built after the commit, where the lookup can
         * read the committed end (a step issued ahead is made on the card from the head's drafts). */
        if (cfg_.draft_suffix && s.suffix_hot) { ++m_.suffix_held_ahead; return nullptr; }
        /* --grammar-jump-forward: hold 1-step pipelining ONLY when a forced-token jump is ready
         * (`s.grammar_jump_hot`, analogous to `s.suffix_hot`). Non-grammar, `<think>`-deferred,
         * and open-string/enum (`allowed_count > 1`) requests keep full 1-step GPU pipelining. */
        if (cfg_.grammar_jump_forward && s.grammar_jump_hot) return nullptr;
#ifdef RAD_OMNI_ONLY
        if (s.coproc_hold_pipe || s.coproc_waiting) return nullptr;
#endif
        if (r.parcel_out) return nullptr;
        /* A SCORED row (Request::token_scores, a /v1/systemone question) that the step in flight
         * brings to max_tokens gets no step issued ahead: it would run a whole forward pass for a
         * request that finishes at the commit, and max_tokens=1 pays a decode step after its
         * prefill. Scored rows only -- every other decode keeps the step of overlap it had. */
        if (r.token_scores && r.max_tokens > 0 &&
            (int64_t)r.output.size() + 1 >= r.max_tokens) return nullptr;

        /* The furthest context the row can reach: every position this step verifies committed,
         * counted from the last commit rather than this step's own bound (which would add a
         * window of slack per step issued ahead). The card knows the real position; this sizes
         * the pool, the block tables and every host-side ceiling. */
        const int64_t ctx_up = r.n_computed + e.n_tokens;
        const int32_t d      = use_spec_budget ? (int32_t)spec_alloc_[idx] : s.draft_next;
        const int64_t want   = 1 + d;
        if (ctx_limit_ > 0 && ctx_up + want > ctx_limit_) return nullptr;
        if (kv_->ensure_from(r.id, ctx_up + want, r.n_computed) < 0) return nullptr;

        StepEntry n;
        n.req            = &r;
        n.seq            = r.id;
        n.slot           = e.slot;
        n.card           = e.card;
        n.n_tokens       = (int32_t)want;
        n.ctx_len        = (int32_t)ctx_up;
        n.n_spec         = d;
        n.n_accepted     = 1;          /* the card's: StepSlot::n_acc */
        n.conv_cursor    = s.conv_cursor;
        n.draft          = s.draft;    /* published before this step commits (set_draft) */
        /* And the tree drafter's parents, which the card verifies by (ADV_BTAKE took them). */
        n.draft_parent   = tree_ ? s.draft_par : nullptr;
        n.n_draft        = d;
        n.is_prefill     = false;
        n.produces_token = true;
        n.dev            = true;
        plan_next_.e.push_back(n);
        plan_next_.n_tok += want;
        if (d > plan_next_.n_spec) plan_next_.n_spec = d;
    }
    plan_next_.phase        = RAD_PHASE_DECODE;
    plan_next_.n_seq_decode = (int64_t)plan_next_.e.size();
    plan_next_.n_tok_decode = plan_next_.n_tok;
    {
        int64_t k = 0;
        int32_t row = 0;
        for (StepEntry& e : plan_next_.e) {
            e.dev_tok = (int32_t)(k + e.n_tokens - 1 - e.n_spec);
            e.dev_out = row;
            e.dev_aux = e.n_spec;
            row += 1 + e.n_spec;
            k += e.n_tokens;
        }
    }
    const RadBatch* b = builder_.build(plan_next_, *kv_, step_);
    if (!b) { plan_next_.reset(); return nullptr; }
    for (size_t i = 0; i < plan_next_.e.size(); ++i) {
        SchedReq& s = *reqs_[(size_t)plan_next_.e[i].slot];
        s.entry_next = (int32_t)i;
        if (use_spec_budget) {
            s.draft_next      = (int32_t)spec_alloc_[i];
            s.spec_step_cap   = (int32_t)spec_alloc_[i];
            s.spec_step_want  = (int32_t)spec_cands_[i].want;
            s.spec_est_pruned = spec_pruned_[i] != 0;
        }
    }
    if (use_spec_budget) commit_spec_budget_starve_locked(plan_next_);
    next_open_ = true;
    return b;
}

void Scheduler::promote_next() {
    std::lock_guard<std::mutex> lk(mu_);
    if (!next_open_) return;
    /* The other place a cycle opens: the step issued ahead becomes current without step(). Its
     * proposals were counted under the last cycle's D; the next ones are drafted under this one. */
    draft_cycle();
    std::swap(plan_, plan_next_);
    plan_next_.reset();
    step_prefill_tok_ = 0;
    step_decode_tok_  = 0;
    for (size_t i = 0; i < plan_.e.size(); ++i) {
        SchedReq& s = *reqs_[(size_t)plan_.e[i].slot];
        s.entry      = (int32_t)i;
        s.entry_next = -1;
        s.draft_next = 0;
        s.sched_tokens = plan_.e[i].n_tokens;
        if (s.req) {
            s.req->n_draft = plan_.e[i].n_spec;
            s.req->draft = s.draft;
            s.req->draft_parent = tree_ && plan_.e[i].n_spec ? s.draft_par : nullptr;
        }
    }
    ++m_.steps_decode;
    /* A step issued ahead during a hold is one of its decode-only steps. */
    if (interleave_left_ > 0) {
        --interleave_left_;
        if (held_prefill_ > 0) ++m_.steps_held;
    }
    ++m_.steps_ahead;
    for (const StepEntry& e : plan_.e)
        if (e.n_spec == 0) ++m_.decode_rows_unspeculated;
    step_start_ = std::chrono::steady_clock::now();
    ++step_;
    step_open_ = true;
    next_open_ = false;
    open_start_ns_.store(step_start_.time_since_epoch().count(), std::memory_order_relaxed);
    open_phase_.store(RAD_PHASE_DECODE, std::memory_order_release);
}

/* ------------------------------------------------------------------ commit */
/* This may run while the card still runs the drafter's passes behind the step (Engine::StepOut::
 * early). It therefore issues no device work and allocates nothing: what it releases (KV blocks,
 * StepSlot cards, prefix-cache publications) may still be read by those passes, and is reused only
 * by work the engine issues after waiting for step_end_. */
int Scheduler::commit(StepResult& res) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!step_open_) return RAD_E_STATE;
    /* The step's tokens are pushed at one time (Sink::push). */
    const int64_t pushed_ns = server::sink_now_ns();
    /* StepResult's counts describe this step only. */
    step_finished_ = 0;
    last_prefill_ids_.clear();
    if (res.n_seq != (int)plan_.e.size()) {
        RAD_ERR("commit of %d sequences against a step of %d", res.n_seq, (int)plan_.e.size());
        return RAD_E_INVAL;
    }
    step_open_ = false;

    /* What the serial bind reads after commit, copied here while the Requests are still held:
     * reap() may release a finished one before finish_serial_drafter runs. */
    committed_.clear();

    const int32_t W = conv_window();

    /* A mixed step leaves decode rows the same replay factors as a decode step (recurrent path
     * over [0, n_seq_decode), chunked over the rest), so their scratch is not invalidated; the
     * next verify needs it for rollback. This relies on step() sorting decode rows first: one
     * sorted into the prefill half would take the chunked path and leave stale factors. */
    for (int i = 0; i < res.n_seq; ++i) {
        const StepEntry& e = plan_.e[(size_t)i];
        SchedReq& s = *reqs_[(size_t)e.slot];
        Request& r = *s.req;
        if (r.state != ReqState::Running) {
            /* Cancelled between step and commit; its blocks were held until the device finished
             * with them. If the server also reaped it, the sweep at the end of this function
             * returns the slot once every entry is retired. */
            s.entry = -1;
            /* A mark for this step's checkpoint is retired with the entry, not counted: nothing
             * was committed to suppress. Retire any uncommitted reservation so its slot is freed. */
            if (e.ckpt_slot >= 0 && e.ckpt_tok >= 0) {
                const int64_t cpos = (int64_t)e.ctx_len + e.ckpt_tok + 1;
                (void)take_ckpt_skip(e.seq, cpos);
                if (pc_) pc_->abort_checkpoint(r, cpos);
            }
            /* Unless the drafter's snapshot still names it, or the next step carries it: the
             * sweep below, or that step's commit, releases it once nothing does. */
            if (s.pending_free && !block_holds(r.id) && !s.export_busy() &&
                !(next_open_ && s.entry_next >= 0)) {
                free_kv(s);
                s.pending_free = false;
                --n_deferred_;
            }
            committed_.push_back({e.seq, (uint64_t)r.output.size(), false});
            continue;
        }

        /* `ignore_eos` drops the token's termination and nothing else: max_tokens, stop_token_ids
         * and the stop strings below still end the request. See Request::ignore_eos. */
        const int64_t out_before = (int64_t)r.output.size();
        bool eos = res.eos && res.eos[i] && !r.ignore_eos;
        bool stop_tok_hit = false;

        bool overflowed = false;
        /* A token whose requested logprobs could not be computed (TokenLogprobs::token -1) fails
         * the request with the reason; that token and everything after it is not sent. */
        bool lp_failed = false;

        /* The snapshot the engine just took is now readable. Marked here, not at reservation
         * (which happens at planning), so a lookup in between cannot adopt a slot still holding
         * the previous tenant's state. A later restore is enqueued on the same stream behind this
         * save, so issuing the copy is enough. */
        int64_t committed_ckpt_pos = -1;
        if (e.ckpt_slot >= 0 && e.ckpt_tok >= 0 && pc_) {
            const int64_t cpos = (int64_t)e.ctx_len + e.ckpt_tok + 1;
            /* Counted here, when a commit is actually suppressed; retire any uncommitted slot. */
            if (take_ckpt_skip(r.id, cpos)) {
                ++m_.draft_window_stale_ckpts;
                pc_->abort_checkpoint(r, cpos);
            } else {
                const bool is_mb = cfg_.msg_boundary_ckpt && is_msg_boundary_pos(r, cpos);
                if (is_mb) {
                    pc_->commit_checkpoint_boundary(r, cpos);
                    ++m_.msg_boundary_ckpts_placed;
                } else {
                    pc_->commit_checkpoint(r, cpos);
                }
                committed_ckpt_pos = cpos;
            }
        }

        if (e.is_prefill) {
            r.n_computed += e.n_tokens;
            /* Sibling-Aware LPM mid-prefill publish: as soon as an active sibling leader finishes
             * its shared prefix (or commits an intermediate checkpoint below its deepest sibling
             * target), publish its computed prompt blocks so waiting siblings admit as immediate
             * prefix hits on the very next step, preserving any deeper `lpm_publish_max`. */
            const bool hit_pub_target = (s.lpm_publish_at > 0 && r.n_computed >= s.lpm_publish_at);
            const bool hit_mid_ckpt = (committed_ckpt_pos > 0 &&
                                       s.lpm_publish_max >= committed_ckpt_pos &&
                                       committed_ckpt_pos > s.lpm_published_at);
            if (hit_pub_target || hit_mid_ckpt) {
                const int64_t pub_upto = std::min<int64_t>(r.n_computed, (int64_t)r.prompt.size());
                if (pub_upto > s.lpm_published_at) {
                    if (publish_prefix(s, pub_upto)) s.lpm_published_at = pub_upto;
                }
                if (hit_pub_target) {
                    if (s.lpm_publish_max > r.n_computed) {
                        s.lpm_publish_at = s.lpm_publish_max;
                    } else {
                        s.lpm_publish_at = 0;
                        s.lpm_publish_max = 0;
                    }
                }
            }
            /* The chunk is committed: a window group returns its blocks below the window now,
             * not at this sequence's next ensure(), which may be steps away. */
            kv_->trim_window(r.id, r.n_computed);
            step_prefill_tok_ += e.n_tokens;
            server::sink_prompt_progress(r.sink, r.n_computed, (int32_t)r.prompt.size(),
                                         r.n_cached);
            /* Once, when the prompt is fully placed: the usage block's admission accounting.
             * `n_cached` is what the prefix cache supplied. */
            if (r.n_computed >= (int64_t)r.prompt.size()) {
                server::sink_prompt_stats(r.sink, (int32_t)r.prompt.size(), r.n_cached);
                /* From here a decode step reads the ring, and the engine checks the resolve's
                 * overflow. */
                last_prefill_ids_.push_back(r.id);
            }
            if (e.produces_token && res.token && r.embed) {
                /* The answer is the pooled vector the engine already put in the sink; there is
                 * no token to emit, and `eos` ends the request below. */
                if (!s.first_tok_us) s.first_tok_us = mono_us();
            } else if (e.produces_token && r.parcel_out) {
                /* A prefill-only request: what the step sampled is not its to emit. */
            } else if (e.produces_token && res.token) {
                if (!s.first_tok_us) s.first_tok_us = mono_us();
                const int64_t pos_idx = (int64_t)r.output.size();
                r.output.push_back(res.token[i]);
                if (pos_idx >= (int64_t)r.sp.min_tokens && req_has_stop_token_id(r, res.token[i]))
                    stop_tok_hit = true;
                const TokenLogprobs* lp =
                    res.lp && res.first_row[i] >= 0 && r.sp.n_probs >= 0
                        ? &res.lp[res.first_row[i]] : nullptr;
                if (lp && lp->token < 0) lp_failed = true;
                else overflowed = !server::sink_push(r.sink, res.token[i], lp, pushed_ns);
                /* The conv window absorbed this chunk; the cursor advances one committed
                 * position, as in decode. */
                s.conv_cursor = (int32_t)((s.conv_cursor + 1) % (W ? W : 1));
            }
        } else {
            int32_t a = res.n_accepted ? res.n_accepted[i] : 0;
            if (a < 0) a = 0;
            if (a > e.n_spec) a = e.n_spec;
            /* A row issued ahead was staged at the furthest reachable context; it really
             * continued from the committed end. */
            const int64_t ctx0 = e.dev ? r.n_computed : (int64_t)e.ctx_len;

            /* Paged KV rolls back: blocks past the accepted position are freed, since KV written
             * for rejected tokens would be attended to later.
             *
             * Linear state does not. The recurrent state and conv window already absorbed the
             * rejected tokens; libr4d's conv update treats the state cache as a rolling window of
             * width-1 + num_spec entries and reads at the slot the last accepted token left, so a
             * rejection changes the read offset instead of recomputing (spec §10). */
            int64_t valid = ctx0 + 1 + a;
            /* Not while a step issued ahead writes past `valid`; that step's commit rolls back to
             * the end it reaches. Always call rollback() when not pipelined (even if a == e.n_spec)
             * so lookahead or deferred pipelined blocks are reclaimed (KVManager::rollback fast-
             * returns RAD_OK when valid >= s->n_tokens). */
            if (!(next_open_ && s.entry_next >= 0) && !kv_->has_runtime_window(r.id)) {
#ifdef RAD_ENABLE_KV_ROLLBACK_TEST_HOOK
                if (kv_rollback_test_hook_) kv_rollback_test_hook_(r.id, e.n_spec, a, valid, true);
#endif
                int st = kv_->rollback(r.id, valid);
#ifdef RAD_ENABLE_KV_ROLLBACK_TEST_HOOK
                if (st >= 0 && kv_rollback_test_hook_)
                    kv_rollback_test_hook_(r.id, e.n_spec, a, valid, false);
#endif
                if (st < 0) RAD_WARN("kv rollback for request %llu: %s",
                                     (unsigned long long)r.id, rad_strerror(st));
            }
            s.conv_cursor = (int32_t)((s.conv_cursor + 1 + a) % (W ? W : 1));
            r.n_accepted = a;

            /* Accepted drafts first, then the verified token: the sink is a stream, so order here
             * is order in the client's text.
             *
             * The budget is checked per token, because a verify step emits 1 + a at once.
             * Trimming `output` afterwards would leave the overshoot already streamed, so the
             * same prompt at the same max_tokens would come back longer with speculation. */
            int64_t room = r.max_tokens > 0
                         ? r.max_tokens - (int64_t)r.output.size() : (int64_t)1 << 62;
            /* The context bounds it whatever max_tokens says, including no limit. */
            if (ctx_limit_ > 0 && ctx_limit_ - s.seq_len() < room) room = ctx_limit_ - s.seq_len();
            /* `j` is the token's place in the step's emission: its logprobs row is the entry's
             * j-th, when the request asked for them. */
#ifdef RAD_OMNI_ONLY
            bool coproc_triggered = false;
#endif
            auto emit = [&](int32_t t, int32_t j) {
                if (room <= 0 || stop_tok_hit) return;
#ifdef RAD_OMNI_ONLY
                if (coproc_triggered) return;
#endif
                if (t < 0) { lp_failed = true; return; }
                --room;
                if (!s.first_tok_us) s.first_tok_us = mono_us();
                const int64_t pos_idx = (int64_t)r.output.size();
                r.output.push_back(t);
                if (pos_idx >= (int64_t)r.sp.min_tokens && req_has_stop_token_id(r, t))
                    stop_tok_hit = true;
                const TokenLogprobs* lp =
                    res.lp && res.first_row[i] >= 0 && r.sp.n_probs >= 0
                        ? &res.lp[res.first_row[i] + j] : nullptr;
                if (lp_failed || (lp && lp->token < 0)) { lp_failed = true; return; }
                if (!server::sink_push(r.sink, t, lp, pushed_ns)) overflowed = true;
#ifdef RAD_OMNI_ONLY
                if (s.coproc_parser && coproc_decode_fn_ && !stop_tok_hit && !overflowed) {
                    coproc::Token ctok;
                    ctok.text = coproc_decode_fn_(t);
                    ctok.origin = coproc::TokenOrigin::ModelSampled;
                    const auto events = s.coproc_parser->push(ctok);
                    for (const auto& ev : events) {
                        if (ev.kind == coproc::ParserEvent::Kind::CallStarted) {
                            if (coproc_rt_) coproc_rt_->note_call_started();
                            s.coproc_waiting = s.coproc_parser->has_pending_call();
                            s.coproc_hold_pipe = true;
                            coproc_triggered = true;
                        } else if (ev.kind == coproc::ParserEvent::Kind::CallDone) {
                            if (inject_coproc_outcome_locked(s, ev.outcome, pushed_ns)) {
                                overflowed = true;
                            }
                            s.coproc_waiting = false;
                            coproc_triggered = true;
                        }
                    }
                    if (!s.coproc_waiting && s.coproc_parser) {
                        s.coproc_hold_pipe = s.coproc_parser->is_buffering_or_open();
                    }
                }
#endif
            };
            /* On a tree step the accepted drafts are the path's nodes, in path order. */
            const int32_t* path = res.path ? res.path + (size_t)i * RAD_SCHED_MAX_SPEC : nullptr;
            for (int32_t j = 0; j < a; ++j) {
                const int32_t d = path ? path[j] - 1 : j;
                emit(d >= 0 && d < e.n_spec ? s.draft[d] : s.draft[j], j);
            }
            if (res.token) emit(res.token[i], a);
            /* When max_tokens / ctx_limit_ truncates a speculative verify step (a > room), clamp
             * n_computed to the actually stored tokens so close_request()->publish_prefix() does
             * not pass n_tokens > tokens.size() to PrefixCache::insert(). */
            r.n_computed = std::min(valid, (int64_t)(r.prompt.size() + r.output.size()));
            /* The gate's pending proposal against what this step emitted (lookup.h). */
            if (lookup_gate_on_ && s.look.started) {
                TokenSeq ts;
                ts.a = r.prompt.data();
                ts.na = (int64_t)r.prompt.size();
                ts.b = r.output.data();
                ts.nb = (int64_t)r.output.size();
                lookup_.advance(s.look, ts);
            }
            step_decode_tok_ += 1 + a;

            if (e.n_spec > 0) {
                /* Keep exported draft acceptance unpolluted by 100%-forced grammar jump tokens
                 * (grammar jump telemetry is reported separately via grammar_jump_steps/tokens). */
                if (!e.grammar_jump) draft_.observe(e.n_spec, a);
                /* Arm A/B censored per-sequence conditional acceptance EWMA (invariant to k). */
                if ((cfg_.spec_verify_budget > 0 || cfg_.spec_online_estimator) &&
                    !e.grammar_jump && ((!e.ngram && !e.suffix) || !draft_head_)) {
                    constexpr double kSpecAccGamma = 0.85;
                    const double trials = (double)std::min<int32_t>(a + 1, e.n_spec);
                    s.spec_acc_num = kSpecAccGamma * s.spec_acc_num + (double)a;
                    s.spec_acc_den = kSpecAccGamma * s.spec_acc_den + trials;
                }
                /* And this sequence's own estimate under the adaptive window, only when the head
                 * drafted: a prompt-lookup or grammar-jump proposal is accepted on different text
                 * by a different rule. A move takes effect at the next draft; this step's drafter
                 * already ran. */
                if (draft_.adaptive() && !e.grammar_jump && (!e.ngram || lookup_adapt_)) {
                    const int was = s.adapt.depth;
                    const int now = draft_.adapt_observe(s.adapt, e.n_spec, a);
                    if (now != was && was > 0 && (int)log_level() >= (int)Log::Debug) {
                        char est[8 * RAD_SCHED_MAX_SPEC];
                        int o = 0;
                        for (int j = 0; j < draft_.next_depth() && o < (int)sizeof est - 8; ++j)
                            o += std::snprintf(est + o, sizeof est - (size_t)o, "%s%.2f",
                                               j ? " " : "", (double)s.adapt.a[j]);
                        est[o] = 0;
                        RAD_DEBUG("draft window: request %llu stops at %d, was %d (expected "
                                  "tokens a verify %.3f -> %.3f; acceptance by position %s)",
                                  (unsigned long long)r.id, now, was, draft_.yield(s.adapt, was),
                                  draft_.yield(s.adapt, now), est);
                    }
                }
                if (e.suffix) {
                    ++m_.suffix_steps;
                    m_.suffix_rows += e.n_spec;
                    m_.suffix_accepted += a;
                }
                if (e.grammar_jump) {
                    ++m_.grammar_jump_steps;
                    m_.grammar_jump_tokens += a;
                }
                /* --draft-min-accept: the block drafter's steps only; a prompt-lookup, suffix, or
                 * grammar-jump proposal is accepted on different text by a different rule. */
                if (cfg_.draft_min_accept > 0 && !e.ngram && !e.suffix && !e.grammar_jump) {
                    const double obs = 1.0 + (double)a;
                    /* A probe is the one block block_begin proposed while stopped; a verify that was
                     * already in flight when the sequence stopped is an ordinary sample. */
                    const bool probe = s.spec_off && s.probing;
                    const double al = probe ? kAccProbeAlpha : kAccAlpha;
                    s.acc_ewma = s.acc_n == 0 ? obs : s.acc_ewma + al * (obs - s.acc_ewma);
                    ++s.acc_n;
                    s.probing = false;
                    const bool was_off = s.spec_off;
                    if (!s.spec_off && s.acc_n >= kAccWarm && s.acc_ewma < cfg_.draft_min_accept) {
                        s.spec_off = true;
                        s.probe_gap = kAccProbeFirst;
                        s.probe_at = (int64_t)r.output.size() + s.probe_gap;
                    } else if (s.spec_off && s.acc_ewma >= cfg_.draft_min_accept + kAccBand) {
                        s.spec_off = false;
                        s.probe_gap = kAccProbeFirst;
                    } else if (probe) {       /* a failed probe: wait twice as long, up to the cap */
                        s.probe_gap = std::min<int64_t>(2 * s.probe_gap, kAccProbeMax);
                        s.probe_at = (int64_t)r.output.size() + s.probe_gap;
                    }
                    if (s.spec_off != was_off) {
                        ++acc_flips_;
                        if (acc_flips_ <= 8 || (acc_flips_ & 63) == 0)
                            RAD_INFO("--draft-min-accept %.2f: request %llu drafting %s (%.2f tokens "
                                     "a verify; %lld transition(s) so far)", cfg_.draft_min_accept,
                                     (unsigned long long)r.id, s.spec_off ? "off" : "on again",
                                     s.acc_ewma, (long long)acc_flips_);
                    }
                }
                m_.draft_tokens += e.n_spec;
                m_.draft_accepted += a;
                server::sink_drafts(r.sink, e.n_spec, a);
            }
        }
        s.n_draft = 0;
        r.n_draft = 0;
        s.draft_ngram = false;
        s.draft_suffix = false;
        s.draft_grammar_jump = false;
        r.draft_suffix = false;
        r.draft_ngram  = false;
        r.draft_grammar_jump = false;
        s.entry = -1;
        /* --draft-suffix: does the history now end in a pattern that recurred? (step_next_locked) */
        if (cfg_.draft_suffix && e.produces_token && r.state == ReqState::Running) {
            int32_t buf[RAD_SCHED_MAX_SPEC];
            s.suffix_hot = r.may_speculate && suffix_propose(s, buf) > 0;
        } else {
            s.suffix_hot = false;
        }
        /* A request the next step carries (or whose KV blocks an async P2P export is still
         * reading) finishes now but keeps its blocks until both finish. */
        const bool carried = next_open_ && s.entry_next >= 0;
        const bool defer_free = carried || s.export_busy();

        if (r.sp.min_tokens > 0 && out_before < (int64_t)r.sp.min_tokens &&
            (int64_t)r.output.size() <= (int64_t)r.sp.min_tokens && r.sp.grammar.empty())
            eos = false;
        if (stop_tok_hit) eos = true;

        /* Finish. emit() already stops at max_tokens, so the resize below is a backstop: a >=
         * test that can only be == is easy to break quietly later. */
        if (overflowed) {
            /* The sink has already failed the request; stop generating and return its blocks. */
            close_request(s, ReqState::Failed, "sink_overflow", defer_free);
        } else if (lp_failed) {
            close_request(s, ReqState::Failed, "logprobs", defer_free, true, RAD_E_STATE,
                          "the logprobs of a token it generated could not be computed");
        } else if (server::sink_cancelled(r.sink)) {
            /* The client hung up: the blocks go back now (spec §14). */
            close_request(s, ReqState::Cancelled, "cancelled", defer_free);
        } else if (r.parcel_out && e.is_prefill) {
            KVParcel& p = *r.parcel_out;
            const int64_t bt = p.layout.block_tokens;
            const bool done = r.n_computed >= (int64_t)r.prompt.size();
            if (done && !s.exporting && (int64_t)r.prompt.size() != p.n_tokens) {
                close_request(s, ReqState::Failed, "handoff", defer_free, true,
                              RAD_E_INVAL, "its parcel is for another prefix than its prompt");
            } else if (done && !s.exporting) {
                if (s.export_cursor < 0) s.export_cursor = p.first_entry();
                s.exporting = true;
                n_exporting_.fetch_add(1, std::memory_order_acq_rel);
                ExportDue d;
                d.id = r.id;
                d.gen = s.export_gen;
                d.parcel = r.parcel_out;
                d.from_entry = s.export_cursor;
                d.to_entry = p.end_entry();
                d.is_final = true;
                s.export_cursor = p.end_entry();
                exports_.push_back(std::move(d));
                n_export_due_.fetch_add(1, std::memory_order_acq_rel);
            } else if (!done && !s.exporting && p.p2p_streaming && bt > 0) {
                if (p.stream_failed.load(std::memory_order_acquire)) {
                    p.state.store(RAD_E_FULL, std::memory_order_release);
                    close_request(s, ReqState::Failed, "handoff_stream_failed",
                                  carried || s.export_busy(), true, RAD_E_FULL,
                                  "streaming P2P handoff failed on decode");
                } else {
                    if (s.export_cursor < 0) s.export_cursor = p.first_entry();
                    const int64_t completed_end = std::min(r.n_computed / bt, p.end_entry());
                    if (completed_end > s.export_cursor) {
                        ExportDue d;
                        d.id = r.id;
                        d.gen = s.export_gen;
                        d.parcel = r.parcel_out;
                        d.from_entry = s.export_cursor;
                        d.to_entry = completed_end;
                        d.is_final = false;
                        s.export_cursor = completed_end;
                        exports_.push_back(std::move(d));
                        n_export_due_.fetch_add(1, std::memory_order_acq_rel);
                    }
                }
            }
        } else if (r.max_tokens > 0 && (int64_t)r.output.size() >= r.max_tokens) {
            r.output.resize((size_t)r.max_tokens);
            close_request(s, ReqState::Finished, "length", carried);
        } else if (ctx_limit_ > 0 && s.seq_len() >= ctx_limit_) {
            /* The context is full: the same finish as max_tokens, since the generation ran out
             * of room. */
            close_request(s, ReqState::Finished, "length", carried);
        } else if (eos) {
            close_request(s, ReqState::Finished, "stop", carried);
        }
        /* --grammar-jump-forward: does the committed grammar state now have a forced token ready?
         * Evaluated under mu_ after `r.output` is updated, grammar `accept_token` has run, and
         * all terminal Finish transitions above have settled `r.state`, so `step_next_locked()`
         * holds pipelining ONLY when a forced jump is actually ready. Handles `max_tokens <= 0`
         * (unlimited) and skips the 1-step peek when <= 1 token remains before `max_tokens`. */
        if (cfg_.grammar_jump_forward && grammar_jump_fn_ && e.produces_token &&
            r.state == ReqState::Running && !s.exporting &&
            (r.max_tokens <= 0 || (int64_t)r.output.size() + 1 < r.max_tokens) &&
            !r.sp.grammar.empty() && r.may_speculate && !kv_->has_runtime_window(r.id)) {
            int32_t tok = -1;
            s.grammar_jump_hot = grammar_jump_fn_(r, 1, &tok) > 0;
        } else {
            s.grammar_jump_hot = false;
        }
        /* -v: a request ended with a step issued ahead behind it, which ends_every_request did not
         * predict. */
        if (carried && r.state != ReqState::Running && (int)log_level() >= (int)Log::Debug) {
            const int32_t acc = res.n_accepted ? res.n_accepted[i] : 0;
            bool drafted_end = false;
            for (int32_t k = 0; e.draft && k < std::min(e.n_spec, e.n_draft); ++k)
                drafted_end = drafted_end || is_eog(e.draft[k]);
            RAD_DEBUG("request %llu ended (%s) with a step issued ahead behind it: %d token(s) "
                      "this step, %d of %d draft(s) accepted, %zu of max_tokens %d, %s",
                      (unsigned long long)r.id, r.finish_reason.c_str(), (int)acc + 1, (int)acc,
                      (int)e.n_spec, r.output.size(), (int)r.max_tokens,
                      drafted_end ? "an end-of-generation id among the drafts"
                                  : "no end-of-generation id among the drafts");
        }
        committed_.push_back({e.seq, (uint64_t)r.output.size(), r.state == ReqState::Running});
    }

    m_.prefill_tokens += step_prefill_tok_;
    m_.decode_tokens += step_decode_tok_;
    ++m_.steps;

    /* Every entry is retired, so anything deferred on this step, or on a drafter snapshot that
     * block_end() / serial_end() has since cleared, can be released: every pass naming them was
     * issued before this step's readback, and the engine waits for the drafter's passes behind it
     * before issuing anything that could reuse what is released here. */
    sweep_deferred();
    res.n_prefill_done = (int)last_prefill_ids_.size();
    res.n_finished     = step_finished_;
    return RAD_OK;
}

/* ------------------------------------------------------------------ the end of a step */
/* Closes the step's timing after the drafter has run. The next step's drafter runs after commit,
 * the first moment its inputs exist, and its rounds are real forward passes; timed at commit they
 * would be charged to nothing, so step time would read short and `decode_tps` high. A caller that
 * drives only commit() (the scheduler tests) gets counters and no timing.
 *
 * The rate is tokens over wall time across a decayed window, not an average of step rates: the
 * host does not wait on the card every step (a prefill chunk that samples nothing commits while
 * the card still runs it), so per-step rates are skewed by short intervals. Wall time runs from
 * the last step's end (so a step issued ahead is counted once), or from this step's start after
 * an idle gap. A step with no tokens of a kind still adds its time, or that rate would freeze.
 *
 * Host timing, always available. Per-op device timing adds synchronisations that change the
 * mover's slot supply, so profiled runs are not comparable (spec §16). */
void Scheduler::record_step(int64_t ns, int64_t end_ns) {
    diag::StepRecord r;
    r.step = m_.steps;
    r.phase = plan_.phase;
    r.n_seq = (int32_t)plan_.e.size();
    r.prefill_tok = (int32_t)step_prefill_tok_;
    r.decode_tok = (int32_t)step_decode_tok_;
    r.ns = ns;
    r.end_ns = end_ns;
    step_ring_.push(r);
}

void Scheduler::tps_observe_locked(int64_t prefill_tok, int64_t decode_tok,
                                   std::chrono::steady_clock::time_point start,
                                   std::chrono::steady_clock::time_point done) const {
    const bool have_last = last_tps_at_.time_since_epoch().count() != 0;
    if (have_last && done < last_tps_at_) done = last_tps_at_;
    const auto from = (have_last && start - last_tps_at_ < std::chrono::milliseconds(500))
                          ? last_tps_at_ : start;
    const double wall = std::chrono::duration<double>(done - from).count();
    const double aged = have_last
                          ? std::chrono::duration<double>(done - last_tps_at_).count()
                          : wall;
    if (wall > 0.0) {
        constexpr double kWindowS = 1.0;
        const double f = std::exp(-std::max(0.0, aged) / kWindowS);
        tps_win_prefill_ = tps_win_prefill_ * f + (double)prefill_tok;
        tps_win_decode_  = tps_win_decode_  * f + (double)decode_tok;
        tps_win_time_    = tps_win_time_    * f + wall;
        /* At least half a second of time under the rate. After an idle spell the window starts
         * over and a short first step could spike the rate; with the floor the first reads are
         * conservative instead, and the steady (~1 s) window is unaffected. */
        const double t = std::max(tps_win_time_, 0.5);
        tps_prefill_ = (float)(tps_win_prefill_ / t);
        tps_decode_  = (float)(tps_win_decode_  / t);
        /* The decay never reaches zero; below 0.05 tok/s it reads as zero. */
        if (tps_prefill_ < 0.05f) tps_prefill_ = 0.0f;
        if (tps_decode_  < 0.05f) tps_decode_  = 0.0f;
    }
    last_tps_at_ = done;
}

void Scheduler::poll_tps_locked(std::chrono::steady_clock::time_point now) const {
    int64_t pf = 0, dc = 0;
    std::chrono::steady_clock::time_point start{};
    bool any = false;
    while (tps_pend_count_ > 0) {
        const TpsPending& p = tps_pending_[tps_pend_head_];
        if (!p.ev) break;
        const int q = rad_event_query(p.ev);
        if (q <= 0) break;   /* still running on device (0) or device fault (< 0) */
        if (!any || p.start < start) start = p.start;
        any = true;
        pf += p.prefill_tok;
        dc += p.decode_tok;
        if (tps_retired_n_ < kTpsPendingCap)
            tps_retired_[tps_retired_n_++] = p.ev;
        tps_pending_[tps_pend_head_] = {};
        tps_pend_head_ = (tps_pend_head_ + 1) % kTpsPendingCap;
        --tps_pend_count_;
    }
    if (any) {
        if (tps_pend_count_ == 0 && (tps_overflow_prefill_ > 0 || tps_overflow_decode_ > 0)) {
            if (tps_overflow_start_.time_since_epoch().count() != 0 && tps_overflow_start_ < start)
                start = tps_overflow_start_;
            pf += tps_overflow_prefill_;
            dc += tps_overflow_decode_;
            tps_overflow_prefill_ = 0;
            tps_overflow_decode_ = 0;
            tps_overflow_start_ = {};
        }
        tps_observe_locked(pf, dc, start, now);
    }
}

void Scheduler::flush_tps_pending_locked(int64_t extra_prefill, int64_t extra_decode,
                                         std::chrono::steady_clock::time_point extra_start,
                                         bool has_extra,
                                         std::chrono::steady_clock::time_point done) const {
    int64_t pf = extra_prefill + tps_overflow_prefill_;
    int64_t dc = extra_decode + tps_overflow_decode_;
    std::chrono::steady_clock::time_point start = extra_start;
    bool any = has_extra || tps_overflow_prefill_ > 0 || tps_overflow_decode_ > 0;
    if (tps_overflow_start_.time_since_epoch().count() != 0 &&
        (!has_extra || tps_overflow_start_ < start))
        start = tps_overflow_start_;
    tps_overflow_prefill_ = 0;
    tps_overflow_decode_ = 0;
    tps_overflow_start_ = {};

    while (tps_pend_count_ > 0) {
        const TpsPending& p = tps_pending_[tps_pend_head_];
        if (!any || p.start < start) start = p.start;
        any = true;
        pf += p.prefill_tok;
        dc += p.decode_tok;
        if (p.ev && tps_retired_n_ < kTpsPendingCap)
            tps_retired_[tps_retired_n_++] = p.ev;
        tps_pending_[tps_pend_head_] = {};
        tps_pend_head_ = (tps_pend_head_ + 1) % kTpsPendingCap;
        --tps_pend_count_;
    }
    if (any) tps_observe_locked(pf, dc, start, done);
}

void Scheduler::read_tps_locked(float* prefill_tps, float* decode_tps, bool open,
                                std::chrono::steady_clock::time_point open_start,
                                std::chrono::steady_clock::time_point now) const {
    poll_tps_locked(now);
    float pf = tps_prefill_;
    float dc = tps_decode_;
    /* An idle engine runs no steps, so the window would hold the last rate forever. Decay it on
     * the way out (to 37% after half a second idle) without touching the stored window. While a
     * step is open or async chunks are in flight on the device, only idle time before the active
     * burst began counts as idle: a long prefill chunk does not decay its live rate, and a fresh
     * burst after a long idle spell does not resurrect a stale rate. */
    if (last_tps_at_.time_since_epoch().count() != 0) {
        auto active_since = now;
        if (open && open_start.time_since_epoch().count() != 0 && open_start < active_since)
            active_since = open_start;
        if (tps_pend_count_ > 0 && tps_pending_[tps_pend_head_].start < active_since)
            active_since = tps_pending_[tps_pend_head_].start;
        if ((tps_overflow_prefill_ > 0 || tps_overflow_decode_ > 0) &&
            tps_overflow_start_.time_since_epoch().count() != 0 &&
            tps_overflow_start_ < active_since)
            active_since = tps_overflow_start_;
        const double idle = std::chrono::duration<double>(active_since - last_tps_at_).count();
        if (idle > 0.05) {
            const float f = (float)std::exp(-idle / 0.5);
            pf *= f;
            dc *= f;
            if (pf < 0.05f) pf = 0.0f;
            if (dc < 0.05f) dc = 0.0f;
        }
    }
    *prefill_tps = pf;
    *decode_tps  = dc;
}

void Scheduler::poll_tps_pending() {
    std::lock_guard<std::mutex> lk(tps_mu_);
    poll_tps_locked(std::chrono::steady_clock::now());
}

void Scheduler::flush_tps_pending() {
    std::lock_guard<std::mutex> lk(tps_mu_);
    flush_tps_pending_locked(0, 0, {}, /*has_extra=*/false, std::chrono::steady_clock::now());
}

void Scheduler::clear_tps_pending() {
    std::lock_guard<std::mutex> lk(tps_mu_);
    for (int i = 0; i < kTpsPendingCap; ++i) {
        tps_pending_[i] = {};
        tps_retired_[i] = nullptr;
    }
    tps_pend_head_ = 0;
    tps_pend_count_ = 0;
    tps_retired_n_ = 0;
    tps_overflow_prefill_ = 0;
    tps_overflow_decode_ = 0;
    tps_overflow_start_ = {};
}

int Scheduler::take_retired_tps_events(RadEvent* out, int max) {
    if (!out || max <= 0) return 0;
    std::lock_guard<std::mutex> lk(tps_mu_);
    const int n = std::min(max, tps_retired_n_);
    for (int i = 0; i < n; ++i) out[i] = tps_retired_[i];
    const int rem = tps_retired_n_ - n;
    for (int i = 0; i < rem; ++i) tps_retired_[i] = tps_retired_[n + i];
    for (int i = rem; i < tps_retired_n_; ++i) tps_retired_[i] = nullptr;
    tps_retired_n_ = rem;
    return n;
}

void Scheduler::step_finished(RadEvent done_ev, bool synced) {
    std::lock_guard<std::mutex> lk(mu_);
    if (step_start_.time_since_epoch().count() == 0) {
        if (done_ev) {
            std::lock_guard<std::mutex> tlk(tps_mu_);
            if (tps_retired_n_ < kTpsPendingCap)
                tps_retired_[tps_retired_n_++] = done_ev;
        }
        return;   /* no step has run */
    }

    const auto step_end = std::chrono::steady_clock::now();
    const int64_t ns =
        std::chrono::duration_cast<std::chrono::nanoseconds>(step_end - step_start_).count();
    m_.step_ns += ns;
    mixed_target_observe_locked(ns);
    (this->*record_step_)(ns, std::chrono::duration_cast<std::chrono::nanoseconds>(
                                  step_end.time_since_epoch()).count());
    if (plan_.phase == RAD_PHASE_DECODE) {
        m_.step_ns_decode += ns;
        /* The single-sequence floor over the step just timed (rad::DecodeFloor). A mixed step
         * never counts: its decode row shares the step with a prefill chunk. */
        if (plan_.n_seq_decode == 1) {
            decode_floor_.update(ns);
            m_.step_ns_decode_best  = decode_floor_.best();
            m_.step_ns_decode_recent = decode_floor_.recent();
        }
    }

    const auto   from = step_start_ - last_step_at_ < std::chrono::milliseconds(500)
                            ? last_step_at_ : step_start_;
    const double wall = std::chrono::duration<double>(step_end - from).count();
    /* --prefill-interleave auto's two step costs (interleave_steps). */
    if (wall > 0 && cfg_.prefill_interleave < 0)
        step_cost_locked(plan_.phase != RAD_PHASE_DECODE, wall);
    {
        std::lock_guard<std::mutex> tlk(tps_mu_);
        if (!synced) {
            /* Unsynchronised prefill chunk: its kernels are still queued on the device. Poll any
             * earlier chunks that have already completed, then hold this chunk until `done_ev`
             * signals (or a later synced step drains the stream). */
            poll_tps_locked(step_end);
            if (done_ev && tps_pend_count_ < kTpsPendingCap) {
                const int tail = (tps_pend_head_ + tps_pend_count_) % kTpsPendingCap;
                tps_pending_[tail] = TpsPending{ done_ev, step_prefill_tok_, step_decode_tok_,
                                                 step_start_ };
                ++tps_pend_count_;
            } else {
                if (tps_overflow_start_.time_since_epoch().count() == 0 ||
                    step_start_ < tps_overflow_start_)
                    tps_overflow_start_ = step_start_;
                tps_overflow_prefill_ += step_prefill_tok_;
                tps_overflow_decode_  += step_decode_tok_;
                if (done_ev && tps_retired_n_ < kTpsPendingCap)
                    tps_retired_[tps_retired_n_++] = done_ev;
            }
            poll_tps_locked(step_end);
        } else {
            if (done_ev && tps_retired_n_ < kTpsPendingCap)
                tps_retired_[tps_retired_n_++] = done_ev;
            flush_tps_pending_locked(step_prefill_tok_, step_decode_tok_, step_start_,
                                     /*has_extra=*/true, step_end);
        }
        m_.prefill_tps = tps_prefill_;
        m_.decode_tps  = tps_decode_;
    }
    /* The step's cost by query rows, for the prompt-lookup gate (lookup.h): every pure decode
     * step, drafting or not, since the plain step is what a verify is weighed against. */
    if (lookup_gate_on_ && plan_.phase == RAD_PHASE_DECODE && wall > 0) {
        int64_t rows = 0;
        for (const StepEntry& e : plan_.e) rows += e.is_prefill ? 0 : e.n_tokens;
        if (rows > 0) lookup_.step_time(rows, wall * 1e3);
    }
    /* The step's cost by query rows, for the adaptive window (draft.h): the same wall time,
     * including the draft rounds after it, with a step issued ahead counted once. Drafting decode
     * steps only: a step that verified nothing ran no head round. Under depth 0 the cycle decides
     * as well: a step verifying drafts while the head no longer runs (the step after a move to 0)
     * lacks the head's pass and is not a drafting step's time, and a step verifying none while
     * the head runs (the step after a move from 0) carries a pass it does not verify. A plain step
     * at D = 0 is depth 0's price (plain_time). With depth 0 off, `zero` is false and every such
     * step is a drafting sample. */
    if (draft_.adaptive() && plan_.phase == RAD_PHASE_DECODE && wall > 0) {
        const bool head = draft_.head_runs();
        const bool zero = draft_.depth0();
        int64_t rows = 0;
        int n_rows = 0;
        bool any_gjump = false;
        for (const StepEntry& e : plan_.e) {
            rows += e.is_prefill ? 0 : e.n_tokens;
            n_rows += (e.produces_token && !e.is_prefill) ? 1 : 0;
            if (e.grammar_jump) any_gjump = true;
        }
        if (plan_.n_spec > 0 && (head || !zero)) {
            if (rows > 0 && !any_gjump)
                draft_.step_time((int)rows, wall * 1e3, n_rows, (double)step_decode_tok_);
        } else if (plan_.n_spec == 0 && !head && zero && n_rows > 0) {
            draft_.plain_time(n_rows, wall * 1e3);
        }
    }
    last_step_at_ = step_end;
    /* So a second call, or one on a loop iteration that ran no step, charges nothing. */
    step_start_ = {};
    open_phase_.store(-1, std::memory_order_release);
}

/* The mixed-step target's one timing entry point. `step_finished` supplies the live bracket;
 * note_mixed_step_cost supplies a deterministic bracket to scheduler tests and host simulations. */
void Scheduler::mixed_target_observe_locked(int64_t ns) {
    int64_t rows = 0;
    for (const StepEntry& e : plan_.e) if (e.is_prefill) rows += e.n_tokens;
    if (cfg_.mixed_step_target_ms <= 0 || plan_.phase != RAD_PHASE_MIXED ||
        rows <= 0 || plan_.n_seq_decode <= 0 || ns <= 0) return;

    const int64_t target_ns = cfg_.mixed_step_target_ms * 1000000ll;
    ++m_.mixed_step_target_steps;
    if (ns > target_ns) ++m_.mixed_step_target_misses;
    const int64_t before = mixed_target_.cap();
    mixed_target_.observe(rows, ns, target_ns, std::max<int64_t>(geo_.quantum, 1),
                          geo_.shared_tok, mixed_target_prefill_continues_);
    m_.mixed_step_target_prefill_cap = mixed_target_.cap();
    if (mixed_target_.cap() != before && (int)log_level() >= (int)Log::Debug)
        RAD_DEBUG("scheduler: mixed-step target observed %.2f ms over %lld prefill token(s); "
                  "adaptive mixed-prefill cap %lld -> %lld for a %lld ms target",
                  (double)ns / 1e6, (long long)rows, (long long)before,
                  (long long)mixed_target_.cap(), (long long)cfg_.mixed_step_target_ms);
}

void Scheduler::note_mixed_step_cost(int64_t ns) {
    std::lock_guard<std::mutex> lk(mu_);
    mixed_target_observe_locked(ns);
}

uint64_t Scheduler::step_record_count() const {
    std::lock_guard<std::mutex> lk(mu_);
    return step_ring_.count();
}

size_t Scheduler::step_record_capacity() const {
    std::lock_guard<std::mutex> lk(mu_);
    return step_ring_.capacity();
}

uint64_t Scheduler::step_records(uint64_t from, std::vector<diag::StepRecord>* out) const {
    std::lock_guard<std::mutex> lk(mu_);
    return step_ring_.copy_since(from, out);
}

/* ------------------------------------------------------------------ the serial drafter */
/* Which sequences may take a serial draft after the step just run, and what each needs. Called
 * while plan() still describes that step, since everything here indexes into it: the head reads
 * the trunk's hidden states from the buffer the step filled.
 *
 * Head indexing (StepPlan::tok_shift): head index i reads hidden(i) and the token at i + 1,
 * writes K and V at position i, and predicts i + 2. After a step that committed `n_computed`
 * positions the newest index the head can serve is n_computed - 1; that is draft round 1, and
 * each later round is one position further. */
int Scheduler::serial_begin(int* rounds, SerialRow* out, int max) {
    std::lock_guard<std::mutex> lk(mu_);
    serial_.clear();
    if (!rounds || *rounds <= 0 || !out || max <= 0) return 0;

    /* May anything draft? The controller sets depth from measured acceptance; 0 means drafting is
     * off. A step carrying a prefill chunk is no reason to refuse, since its decode rows still
     * take the recurrent path. Neither answer skips the history pass: the head's K and V must be
     * filled either way, e.g. for a sequence still in the middle of a long prompt. */
    const int depth = draft_.next_depth();
    /* Depth 0 holds D at 0 (draft.h): the history pass only. */
    bool may_draft = depth > 0 && draft_.head_runs();
    if (depth > 0 && *rounds > depth) *rounds = depth;
    if (*rounds > RAD_SCHED_MAX_SPEC) *rounds = RAD_SCHED_MAX_SPEC;
    /* Arm A (--spec-verify-budget): when concurrency >= budget, skip serial drafting completely
     * (pure decode, history pass still runs so no KV hole opens); otherwise cap rounds to the
     * total available draft slots across the decode batch. */
    if (may_draft && cfg_.spec_verify_budget > 0) {
        int n_decode = 0;
        for (const StepEntry& e : plan_.e) {
            if (!e.produces_token || e.slot < 0 || (size_t)e.slot >= reqs_.size()) continue;
            const SchedReq& g = *reqs_[(size_t)e.slot];
            if (g.req && g.req->id == e.seq && g.req->state == ReqState::Running && g.running)
                ++n_decode;
        }
        const int d_budget = std::max(0, cfg_.spec_verify_budget - n_decode);
        if (d_budget <= 0) {
            may_draft = false;
        } else if (*rounds > d_budget) {
            *rounds = d_budget;
        }
    }
    /* Arm B (--spec-online-estimator without --draft-depth adaptive): skip serial draft passes
     * whenever every eligible sequence is currently pruned to k = 0 (between periodic probes). */
    if (may_draft && cfg_.spec_online_estimator && !cfg_.draft_depth_adaptive &&
        spec_est_.refits() > 0) {
        int max_rec = 0;
        for (const StepEntry& e : plan_.e) {
            if (!e.produces_token || e.slot < 0 || (size_t)e.slot >= reqs_.size()) continue;
            const SchedReq& g = *reqs_[(size_t)e.slot];
            if (!g.req || g.req->id != e.seq || g.req->state != ReqState::Running || !g.running) continue;
            if (!g.req->may_speculate || kv_->has_runtime_window(g.req->id)) continue;
            const int rec = spec_est_recommend_for_seq_locked(g, *rounds, nullptr, nullptr);
            if (rec > max_rec) max_rec = rec;
        }
        if (max_rec <= 0) may_draft = false;
        else if (max_rec < *rounds) *rounds = max_rec;
    }

    /* Under the adaptive window, no more rounds than the deepest sequence wants. A round is one
     * head pass over every drafting row, and a sequence that wants fewer verifies the first of
     * them (expect_draft, set_draft); a round past the deepest window drafts for nobody. Only a
     * row that will draft counts. With none, the rounds stay as they are, because round 0 is the
     * history pass. The lookahead reservation below then matches the rounds that will run. */
    if (may_draft && draft_.adaptive()) {
        int want = 0;
        for (const StepEntry& e : plan_.e) {
            if (!e.produces_token || e.slot < 0 || (size_t)e.slot >= reqs_.size()) continue;
            SchedReq& s = *reqs_[(size_t)e.slot];
            if (!s.req || s.req->state != ReqState::Running || !s.running ||
                !s.req->may_speculate)
                continue;
            const int c = draft_cap(s);
            if (c > want) want = c;
        }
        if (want > 0 && *rounds > want) *rounds = want;
    }

    int n_draft_rows = 0;
    int64_t cu = 0;                     /* this entry's first token in the step just run */
    for (size_t i = 0; i < plan_.e.size(); ++i) {
        const StepEntry& e = plan_.e[i];
        const int64_t base = cu;
        cu += e.n_tokens;

        if ((int)serial_.size() >= max) continue;
        if (e.slot < 0 || (size_t)e.slot >= reqs_.size()) continue;
        SchedReq& s = *reqs_[(size_t)e.slot];
        if (!s.req || s.req->state != ReqState::Running || !s.running) continue;
        Request& r = *s.req;

        /* The verified positions are the entry's last 1 + n_spec. Round 1 continues from the last
         * committed one, which depends on acceptance the card knows and the host does not yet,
         * so the host bounds it by all of them. A mid-prompt chunk verified nothing. On a
         * pipelined step (e.dev), e.ctx_len was staged as an upper bound before the preceding step
         * committed; r.n_computed holds the actual committed length. */
        const int64_t ctx0 = e.dev ? r.n_computed : (int64_t)e.ctx_len;
        const int64_t vstart = ctx0 + e.n_tokens - 1 - e.n_spec;
        const int64_t head_max = vstart + e.n_spec;
        /* A runtime-window (R-SWA) sequence is never drafted for: its rollback refuses (the ring
         * rewrites slots KVManager::rollback cannot unwind), so a rejected draft would only warn
         * and waste the draft compute. This is the gate kv.cpp's rollback comment states. */
        bool can_draft = may_draft && e.produces_token && r.may_speculate && !kv_->has_runtime_window(r.id);

        /* Lookahead KV: round k writes the head's K and V at head + k - 1, past the committed end,
         * so blocks must exist up to the furthest head acceptance could leave. The next verify
         * writes the trunk's K and V there, so it would reserve them anyway. A row refused
         * lookahead (or too near the context end) still owes its history, which writes positions
         * it already has blocks for; skipping it would leave them unwritten in the head's layer. */
        if (can_draft && ctx_limit_ > 0 && head_max + *rounds > ctx_limit_) can_draft = false;
        if (can_draft && kv_->ensure_from(r.id, head_max + *rounds, r.n_computed) < 0)
            can_draft = false;

        /* The history this step owes: first the positions whose next token the host holds (a
         * prefill chunk's prompt), from the watermark on, clamped to rows this step produced (a
         * prefix hit's adopted blocks have no hidden states here to redo them from); then all
         * 1 + n_spec verified positions, whose next tokens exist only on the card.
         *
         * The last row is draft round 1: the card fills rows past the last committed position
         * with that position again (advance.h, ADV_HIST), so the final row holds round 1's inputs
         * and a drafting row takes its proposal from it (RadBatch::draft_out_ids). The repeats
         * rewrite identical K and V and nothing past it is written, so no query can see a
         * rejected draft's state. */
        const int64_t owed_end = e.produces_token ? vstart : ctx0 + e.n_tokens;
        int64_t hs = s.draft_filled > ctx0 ? s.draft_filled : ctx0;
        if (hs > owed_end) hs = owed_end;
        int64_t lead = owed_end - hs;
        const int64_t verified = e.produces_token ? e.n_spec + 1 : 0;
        int64_t hist_n = lead + verified;

        /* A head with no cache of its own owes no history (rad_drafter_shared_kv). Its one row is
         * round 1's at the committed position, and a non-drafting sequence runs nothing. */
        if (serial_shared_) {
            if (!can_draft) continue;
            hs = vstart;
            lead = 0;
            hist_n = 1;
        }

        if (!can_draft && hist_n <= 0) continue;   /* nothing owed and nothing to draft */

        SerialSeq m{};
        m.seq        = r.id;
        m.slot       = e.slot;
        m.card       = e.card;
        m.attn_cached      = e.attn_cached;
        m.attn_cached_mask = e.attn_cached_mask;
        m.hist_row   = (int32_t)(base + (hs - ctx0));
        m.hist_n     = (int32_t)hist_n;
        /* The shared head's one row sits where the card's acceptance puts it; the host stages
         * the furthest it can be, as for every round. */
        m.hist_pos   = serial_shared_ ? head_max : hs;
        m.dev        = e.produces_token;
        m.dev_tok    = (int32_t)(base + (vstart - ctx0));
        m.dev_out    = e.dev_out;
        m.lead       = (int32_t)lead;
        m.base_pos   = head_max;
        m.draft_idx  = can_draft ? n_draft_rows : -1;
        serial_.push_back(m);

        if (can_draft) {
            out[n_draft_rows].seq  = m.seq;
            out[n_draft_rows].slot = m.slot;
            out[n_draft_rows].card = m.card;
            ++n_draft_rows;
        }
    }
    return n_draft_rows;
}

const RadBatch* Scheduler::serial_batch(int round, int step) {
    /* RADIANCE_DEBUG_STAGE, below. Read before the lock so the timer covers the wait for it. */
    static const bool stg = std::getenv("RADIANCE_DEBUG_STAGE") != nullptr;
    const auto t_stage0 = stg ? std::chrono::steady_clock::now()
                              : std::chrono::steady_clock::time_point{};
    std::lock_guard<std::mutex> lk(mu_);
    if (round < 0 || serial_.empty()) return nullptr;
    /* Round 1 has no pass of its own: the history pass carries it (RadBatch::draft_out_ids). */
    if (round == 1) return nullptr;

    serial_plan_.reset();
    serial_plan_.phase      = RAD_PHASE_DECODE;
    /* The deployment's window, though no draft-pass entry verifies: the pass's KV view is chosen
     * from its row shape against 1 + n_spec (kv_pass_view). */
    serial_plan_.n_spec     = cfg_.n_spec > 0 ? cfg_.n_spec : 0;
    /* Negative is the history pass; positive is draft round r. The sign is what the plugin reads
     * to decide whether the pass ends in the lm_head (rad_runtime.h). */
    serial_plan_.draft_pass = round == 0 ? -1 : round;
    serial_plan_.tok_shift  = 1;           /* the head's own indexing; see StepPlan::tok_shift */
    serial_plan_.e.reserve(serial_.size());

    /* Drafting sequences first, in draft order, then history-only ones. Every round's rows are
     * the drafting sequences in that order, and at depth 1 the history pass is the group's last
     * pass, so its first rows are where the advance that takes the last proposal (ADV_TAKE)
     * reads them. */
    for (int part = 0; part < 2; ++part)
    for (size_t i = 0; i < serial_.size(); ++i) {
        const SerialSeq& m = serial_[i];
        if ((m.draft_idx >= 0) != (part == 0)) continue;
        if (round == 0 && m.hist_n <= 0) continue;      /* nothing owed for this sequence */
        if (round > 0 && m.draft_idx < 0) continue;     /* history only: no token to propose */
        const Request* rq = serial_req(m);
        /* Unreachable while reap() defers on block_holds(); if it happens the round is skipped,
         * costing one step's draft. */
        if (!rq) return nullptr;

        StepEntry e;
        e.req      = rq;
        e.seq      = m.seq;
        e.slot     = m.slot;
        e.card     = m.card;
        e.attn_cached      = m.attn_cached;
        e.attn_cached_mask = m.attn_cached_mask;
        e.n_tokens = round == 0 ? m.hist_n : 1;
        /* A round's position is the card's; the host stages the furthest it can be, which every
         * host-side ceiling reads. History positions are exact. A head with no cache of its own
         * does not step forward, so neither does its ceiling. */
        e.ctx_len  = (int32_t)(round == 0 ? m.hist_pos
                                          : m.base_pos + (serial_shared_ ? 0 : round - 1));
        e.n_spec   = 0;
        /* One-based and constant: a head pass commits exactly the tokens it was given. The head
         * has no linear-state op to read it; it is set to a value the kernels accept. */
        e.n_accepted  = 1;
        e.conv_cursor = 0;
        /* No draft array: a history row's tokens past its lead, and every round's token, come
         * from the card (advance.h); token_at() stages 0 for them, and the positions before the
         * lead are the prompt, staged exactly. */
        e.draft   = nullptr;
        e.n_draft = 0;
        e.is_prefill     = false;
        e.produces_token = round > 0;
        /* The history pass gathers the trunk's hidden states, a whole run of them. Later rounds
         * read the head's own output, which it left in the same buffer. */
        e.hidden_row = round == 0 ? m.hist_row : -1;
        e.draft_out  = round == 0 && m.draft_idx >= 0;
        e.dev      = m.dev;
        e.dev_tok  = m.dev_tok;
        e.dev_out  = m.dev_out;
        e.dev_aux  = round == 0 ? m.lead : 0;
        serial_plan_.e.push_back(e);
        serial_plan_.n_tok += e.n_tokens;
    }
    if (serial_plan_.e.empty()) return nullptr;

    /* RADIANCE_DEBUG_STAGE: splits a draft pass's host staging into the plan loop above and
     * `builder_.build`, reporting the average of each. Both are small next to issuing the pass
     * (engine_draft.cpp has that split). Off by default; two clock reads when on. */
    if (!stg) return builder_.build(serial_plan_, *kv_, step);

    static double acc_plan = 0.0, acc_build = 0.0;
    static long   n_calls = 0;
    const auto t1 = std::chrono::steady_clock::now();
    const RadBatch* b = builder_.build(serial_plan_, *kv_, step);
    const auto t2 = std::chrono::steady_clock::now();
    acc_plan  += std::chrono::duration<double, std::micro>(t1 - t_stage0).count();
    acc_build += std::chrono::duration<double, std::micro>(t2 - t1).count();
    if (++n_calls % 400 == 0)
        RAD_INFO("stage: %ld draft batches; plan %.1f us, build %.1f us a call",
                 n_calls, acc_plan / (double)n_calls, acc_build / (double)n_calls);
    return b;
}

/* The watermark moves to what actually ran, read off the committed sequence: the history pass
 * wrote the head's K and V at n_computed - 1 from the trunk's hidden state and the committed
 * token, so the history is exact up to n_computed. Rounds past it write speculatively and are not
 * counted; redoing them next step costs one head pass over a few tokens. A history-only row is
 * exact up to where its history reached: n_computed if it covered the verified positions, its
 * host-known end otherwise. */
void Scheduler::serial_end(int rounds_done) {
    std::lock_guard<std::mutex> lk(mu_);
    for (const SerialSeq& m : serial_) {
        if (m.slot < 0 || (size_t)m.slot >= reqs_.size()) continue;
        SchedReq& s = *reqs_[(size_t)m.slot];
        if (!s.req || s.req->id != m.seq) continue;
        const int64_t filled = m.dev ? s.req->n_computed
                                     : m.hist_pos + m.hist_n;
        const bool counts = m.dev ? (rounds_done >= 1 || m.draft_idx < 0) : true;
        if (counts && filled > s.draft_filled) s.draft_filled = filled;
    }
    /* The snapshot ends here: every pass naming these rows is built, and keeping them would keep
     * deferring the release of a request cancelled or reaped while the rounds ran. */
    serial_.clear();
}

/* ------------------------------------------------------------------- the block drafter */
/* Which sequences the drafter runs over after the step just committed, and which of them may
 * also propose. Called while plan() still describes that step, because the context pass mirrors
 * it exactly, rejected suffix included: the drafter reads hidden states positionally from its
 * own buffer, so batch row i must be buffer row i. The rejected positions lie in [n_computed,
 * n_computed + the trunk step's block), which a query pass overwrites before anything reads them.
 * The ensure() below covers n_computed + `block`; with the block the trunk step verified that
 * reaches its end. A short block (rad_drafter_short_block) after a long one does not: rejected
 * rows past it fall on pages the commit's rollback freed, whose slot is -1, and every kv_store
 * drops a negative slot. That rule is what keeps such a step from writing into another
 * sequence's pages.
 *
 * On the card the step has not committed yet. The step began at n_computed (a row issued ahead
 * was staged at its furthest reach; it really continued from the committed end, as commit()
 * reads it), and the anchor lands somewhere in [that + n_tokens - n_spec, that + n_tokens]
 * depending on acceptance: the gates take the end that binds them, the query rows the furthest. */
int Scheduler::block_begin(int block, int depth, int window, int32_t mask, BlockRow* out, int max,
                           bool on_card) {
    std::lock_guard<std::mutex> lk(mu_);
    block_.clear();
    block_len_ = 0;
    block_depth_ = 0;
    if (block < 2 || depth <= 0 || depth > block || !out || max <= 0) return 0;
    block_len_   = (int32_t)block;
    block_depth_ = (int32_t)depth;
    block_mask_.assign((size_t)(block - 1), mask);

    /* Not the drafter's declared `depth`: whether the draft policy wants any tokens this step
     * (0 when it has backed off, or depth 0 holds D at 0: then the context pass runs alone). */
    bool may_draft = draft_.head_runs();
    /* Arm A (--spec-verify-budget): when active decode sequences >= verify budget, skip the block
     * query pass completely (pure target decode, never worse than spec-off!) while still running
     * the context pass so drafter KV remains whole for instant resume when load drops. */
    if (may_draft && cfg_.spec_verify_budget > 0) {
        int n_decode = 0;
        for (const StepEntry& e : plan_.e) {
            if (!e.produces_token || e.slot < 0 || (size_t)e.slot >= reqs_.size()) continue;
            const SchedReq& g = *reqs_[(size_t)e.slot];
            if (g.req && g.req->id == e.seq && g.req->state == ReqState::Running && g.running)
                ++n_decode;
        }
        if (n_decode >= cfg_.spec_verify_budget) {
            may_draft = false;
        }
    }
    /* Arm B (--spec-online-estimator without --draft-depth adaptive): skip the block query pass
     * whenever every eligible sequence is currently pruned to k = 0 (between periodic probes);
     * context pass still runs. */
    if (may_draft && cfg_.spec_online_estimator && !cfg_.draft_depth_adaptive &&
        spec_est_.refits() > 0 && !spec_est_wants_any_draft_locked(depth)) {
        may_draft = false;
    }
    /* --draft-max-lanes: above K decoding sequences the drafter sits this step out, which is the
     * existing no-draft path (the same as a controller that has backed off): no query pass, no
     * set_draft, no expect_draft, so the step issued ahead verifies nothing and every sequence
     * takes the plain target step. The load is the sequences this step decodes and that may
     * speculate (not a mid-prefill chunk, not a request that cannot speculate), so an admission
     * still prefilling does not switch drafting off. Nothing is rolled back here: a draft already
     * published was verified by the step just run and its rejected suffix was rolled back by that
     * commit. The context pass below still runs for every row, so each sequence's drafter KV stays
     * whole ([draft_lo, draft_hi) keeps growing) and drafting resumes at once, with no hole and no
     * refill, when the load falls back to K. */
    int64_t gate_load = 0;
    if (cfg_.draft_max_lanes > 0) {
        for (const StepEntry& e : plan_.e) {
            /* a mid-prompt chunk produces no token and is not counted */
            if (!e.produces_token || e.slot < 0 || (size_t)e.slot >= reqs_.size()) continue;
            const SchedReq& g = *reqs_[(size_t)e.slot];
            if (g.req && g.req->id == e.seq && g.req->state == ReqState::Running && g.running &&
                g.req->may_speculate)
                ++gate_load;
        }
        const bool gated = gate_load > cfg_.draft_max_lanes;
        if (gated && may_draft) {
            may_draft = false;
            ++m_.draft_gated_steps;
        }
        if (gated != draft_gate_off_) {
            draft_gate_off_ = gated;
            ++gate_flips_;
            if (gate_flips_ <= 8 || (gate_flips_ & 63) == 0)
                RAD_INFO("--draft-max-lanes %lld: %lld decoding sequence(s), drafting %s "
                         "(%lld transition(s) so far)",
                         (long long)cfg_.draft_max_lanes, (long long)gate_load,
                         gated ? "off (plain target steps)" : "on again", (long long)gate_flips_);
        }
    }
    /* The query pass is `block` tokens per drafting sequence, and the builder's staging arrays
     * are sized at max_tok. Unlike a decode step it can put more rows than sequences in a batch,
     * which on a small token budget would overrun h_tok. Under --prefill-span a step of several
     * sequences is bounded by the shared budget instead (RadBuildCtx::max_mixed_tok), which is
     * max_tok without a span. */
    const int64_t mixed = geo_.shared_tok > 0 ? geo_.shared_tok : cfg_.max_tok;
    if ((int64_t)max * block > mixed) max = (int)(mixed / block);
    if (max <= 0) return 0;

    int n_draft_rows = 0;
    for (size_t i = 0; i < plan_.e.size(); ++i) {
        const StepEntry& e = plan_.e[i];

        BlockSeq d{};
        d.seq      = e.seq;
        d.slot     = e.slot;
        d.card     = e.card;
        d.attn_cached      = e.attn_cached;
        d.attn_cached_mask = e.attn_cached_mask;
        d.ctx_len  = e.ctx_len;
        d.n_tokens = e.n_tokens;
        d.n_spec   = e.produces_token && !e.is_prefill ? e.n_spec : 0;

        /* Every entry of the trunk step gets a row, in order, running or not: the context pass's
         * row i must be the trunk's row i, so leaving out a sequence the commit just finished
         * would shift every later one onto its neighbour's hidden states. It stays as a
         * placeholder (BlockSeq::mirror). */
        SchedReq* sp = (e.slot >= 0 && (size_t)e.slot < reqs_.size()) ? reqs_[(size_t)e.slot].get()
                                                                        : nullptr;
        if (!sp || !sp->req || sp->req->id != e.seq || sp->req->state != ReqState::Running ||
            !sp->running) {
            d.mirror = true;
            block_.push_back(d);
            continue;
        }
        SchedReq& s = *sp;
        Request& r = *s.req;
        if (on_card && e.dev) d.ctx_len = (int32_t)r.n_computed;
        /* The anchor's position, the sequence's committed end: lowest and highest it can be. */
        const int64_t next_lo = on_card ? (int64_t)d.ctx_len + e.n_tokens - e.n_spec : r.n_computed;
        const int64_t next_hi = on_card ? (int64_t)d.ctx_len + e.n_tokens : r.n_computed;
        d.base_pos = next_hi;
        d.dev      = on_card;

        /* May it propose? It needs an anchor token (the one the sampler just chose, so the entry
         * produced one) and a draft cache covering what the block's attention reads. The high end
         * is this step's context pass, about to cover everything up to the trunk's end. The low
         * end is draft_lo, non-zero only after a prefix-cache hit that left a hole. On the card
         * the anchor is the card's, and a request that may not speculate is left out here rather
         * than at set_draft, since the step issued ahead verifies what this pass proposes. */
        const bool can_spec = r.may_speculate && !kv_->has_runtime_window(r.id)
#ifdef RAD_OMNI_ONLY
        && !s.coproc_hold_pipe && !s.coproc_waiting
#endif
        ;
        const bool have_tok = on_card ? e.produces_token && can_spec
                                      : e.produces_token && can_spec && !r.output.empty() && r.n_computed >= 1;
        /* Where this sequence's draft cache starts once the context pass has run: its own floor,
         * or for a sequence that never had one, this step's first row (0 for an ordinary prefill,
         * the hit length after a prefix-cache hit). The binding query row is the lowest, at
         * n_computed, and it reads back to n_computed - window + 1. */
        const int64_t lo = draft_floor(s, (int64_t)d.ctx_len);
        /* A drafter with no staged window of its own but a window group (draft_local_window_)
         * reads only that far back through it; the rest of its cache is whole. */
        const int64_t reach_win = window > 0 ? (int64_t)window : draft_local_window_;
        const bool reach = lo <= 0 ? true
                                   : (reach_win > 0 && next_lo - reach_win + 1 >= lo);

        /* RADIANCE_DEBUG_DRAFT counts which gate declined. A drafter that silently stops
         * proposing looks like collapsed acceptance downstream (accept% is conditional on
         * drafting), and no other counter tells the gates apart. */
        /* --draft-min-accept: a sequence the drafter has stopped for proposes only when its probe
         * is due. The context pass above still covers it, so no hole opens. */
        const bool probe_due = s.spec_off && (int64_t)r.output.size() >= s.probe_at;
        const bool acc_off = cfg_.draft_min_accept > 0 && s.spec_off && !probe_due;
        const bool ok_room = n_draft_rows < max;
        /* The query block writes positions n_computed .. n_computed + block - 1, and none of them
         * may be at or past the end of the context. */
        const bool ok_ctx  = ctx_limit_ <= 0 || next_hi + block <= ctx_limit_;
        const bool ok_kv   = ok_room && ok_ctx && !acc_off &&
                             kv_->ensure_from(r.id, next_hi + block, r.n_computed) >= 0;
        static const bool dbg = [] { const char* v = std::getenv("RADIANCE_DEBUG_DRAFT");
                                     return v && *v && *v != '0'; }();
        if (dbg) {
            static int64_t n_call = 0, n_depth = 0, n_tok = 0, n_reach = 0, n_room = 0, n_acc = 0, n_kv = 0, n_ok = 0;
            ++n_call;
            if (!may_draft)      ++n_depth;
            else if (!have_tok)  ++n_tok;
            else if (!reach)     ++n_reach;
            else if (!ok_room)   ++n_room;
            else if (acc_off)    ++n_acc;
            else if (!ok_kv)     ++n_kv;
            else                 ++n_ok;
            if ((n_call % 256) == 0)
                RAD_INFO("draft gates over %lld asks: ok %lld | declined depth %lld tok %lld "
                         "reach %lld room %lld acc %lld kv %lld  (window %d, floor %lld, ctx_len %lld)",
                         (long long)n_call, (long long)n_ok, (long long)n_depth, (long long)n_tok,
                         (long long)n_reach, (long long)n_room, (long long)n_acc, (long long)n_kv,
                         window, (long long)lo, (long long)e.ctx_len);
        }
        if (may_draft && have_tok && reach && ok_room && ok_ctx && acc_off) ++m_.draft_acc_gated_steps;
        if (may_draft && have_tok && !reach) ++m_.draft_reach_declined_steps;
        if (may_draft && have_tok && reach && ok_kv) {
            if (probe_due) { s.probing = true; s.probe_at = (int64_t)r.output.size() + s.probe_gap; }
            d.can_draft = true;
            out[n_draft_rows].seq  = d.seq;
            out[n_draft_rows].slot = d.slot;
            out[n_draft_rows].card = d.card;
            ++n_draft_rows;
        }
        block_.push_back(d);
    }
    return n_draft_rows;
}

int Scheduler::decoded_seqs() const {
    std::lock_guard<std::mutex> lk(mu_);
    int n = 0;
    for (const StepEntry& e : plan_.e) {
        if (!e.produces_token || e.slot < 0 || (size_t)e.slot >= reqs_.size()) continue;
        const SchedReq& s = *reqs_[(size_t)e.slot];
        if (s.req && s.req->state == ReqState::Running && s.running) ++n;
    }
    return n;
}

const Request* Scheduler::block_req(const BlockSeq& d) const { return live_req(d.slot, d.seq); }
const Request* Scheduler::serial_req(const SerialSeq& m) const { return live_req(m.slot, m.seq); }

void Scheduler::skip_ckpt_commit_locked(uint64_t seq, int64_t pos) {
    for (const auto& k : ckpt_skip_)
        if (k.first == seq && k.second == pos) return;      /* marked already: one entry */
    ckpt_skip_.emplace_back(seq, pos);
}

bool Scheduler::take_ckpt_skip(uint64_t seq, int64_t pos) {
    for (size_t k = 0; k < ckpt_skip_.size(); ++k)
        if (ckpt_skip_[k].first == seq && ckpt_skip_[k].second == pos) {
            ckpt_skip_.erase(ckpt_skip_.begin() + (std::ptrdiff_t)k);
            return true;
        }
    return false;
}

void Scheduler::skip_ckpt_commit(uint64_t seq, int64_t pos) {
    std::lock_guard<std::mutex> lk(mu_);
    skip_ckpt_commit_locked(seq, pos);
}

void Scheduler::retire_ckpt_slot(int32_t slot) {
    std::lock_guard<std::mutex> lk(mu_);
    if (pc_) pc_->retire_ckpt_slot(slot);
}

const RadBatch* Scheduler::block_context(int step) {
    std::lock_guard<std::mutex> lk(mu_);
    if (block_.empty()) return nullptr;

    block_plan_.reset();
    block_plan_.phase      = RAD_PHASE_DECODE;
    block_plan_.draft_pass = -1;           /* the sign is what the plugin reads (rad_runtime.h) */
    block_plan_.e.reserve(block_.size());

    for (const BlockSeq& d : block_) {
        const Request* rq = block_req(d);
        /* Unreachable for a live row while reap() defers on block_holds(); if it happens the pass
         * is skipped, costing one step's draft. A placeholder row may have lost its Request
         * before block_begin (the server reaps a finished request as soon as its sink is done)
         * and needs none: this pass reads no token ids and the builder stages it as padding. */
        if (!rq && !d.mirror) return nullptr;
        StepEntry e;
        e.req        = rq;
        e.seq        = d.seq;
        e.slot       = d.slot;
        e.card       = d.card;
        e.attn_cached      = d.attn_cached;
        e.attn_cached_mask = d.attn_cached_mask;
        e.n_tokens   = d.n_tokens;
        e.ctx_len    = d.ctx_len;
        e.n_spec     = 0;
        e.n_accepted = 1;               /* one-based; nothing in this pass reads it */
        /* The context pass reads tapped hidden states, not token ids: nothing to shift and no
         * draft. */
        e.produces_token = false;
        /* A tree verify's rows are restaged on the card from its accepted path (ADV_CTXTREE):
         * only that path is context, each node at its committed position. Not a placeholder,
         * whose blocks may already be free. */
        if (tree_ && d.dev && !d.mirror && d.n_spec > 0 && d.n_tokens == 1 + d.n_spec) {
            e.dev     = true;
            e.dev_tok = (int32_t)block_plan_.n_tok;
            e.dev_out = -1;
            e.dev_aux = 0;
        }
        block_plan_.e.push_back(e);
        block_plan_.n_tok += e.n_tokens;
    }
    if (block_plan_.e.empty()) return nullptr;
    return builder_.build(block_plan_, *kv_, step);
}

/* One entry per drafting sequence, `block` tokens: the anchor at the sequence's next position,
 * then `block - 1` masks. `out_ids` names the last `depth` rows.
 *
 * At block = depth + 1 those are the mask rows: the anchor predicts nothing and each mask row
 * predicts the token at its own position (vLLM's _prepare_dflash_inputs_kernel: is_sample =
 * query_off >= 1, sample_pos = query_pos). At block = depth it is every row, anchor included,
 * each predicting the token after it: the ordinary next-token relation that a drafter whose
 * reference reads `hidden[:, -block_size:, :]` was trained in. rad_builder.h explains why the
 * plugin states which. */
const RadBatch* Scheduler::block_query(int step) {
    std::lock_guard<std::mutex> lk(mu_);
    if (block_.empty() || block_len_ < 2 || block_depth_ <= 0) return nullptr;
    const int32_t block = block_len_, steps = block - 1, depth = block_depth_;

    block_plan_.reset();
    block_plan_.phase      = RAD_PHASE_DECODE;
    block_plan_.draft_pass = 1;
    block_plan_.tok_shift  = 0;            /* the anchor sits at its own row; see StepPlan */
    block_plan_.e.reserve(block_.size());

    int32_t row = 0;
    for (const BlockSeq& d : block_) {
        if (!d.can_draft) continue;
        const Request* rq = block_req(d);
        if (!rq) return nullptr;   /* see block_context */
        StepEntry e;
        e.req        = rq;
        e.seq        = d.seq;
        e.slot       = d.slot;
        e.card       = d.card;
        e.n_tokens   = block;
        e.ctx_len    = (int32_t)d.base_pos;
        e.n_spec     = 0;
        e.n_accepted = 1;
        /* token_at() walks prompt ++ output ++ draft: index base_pos is the token the sampler just
         * chose (the anchor) and everything past it falls into the mask array. */
        e.draft      = block_mask_.data();
        e.n_draft    = steps;
        e.produces_token = false;
        /* The last `depth` rows of the block: at block = depth + 1 this skips the anchor; at
         * block = depth it starts on it. */
        e.hidden_row = row + block - depth;
        e.hidden_n   = depth;
        /* On the card the anchor, its position and every mask come from the card (ADV_BLOCK),
         * which reads the mask id here; the host staged them at the furthest position. */
        if (d.dev) {
            e.dev     = true;
            e.dev_out = -1;
            e.dev_aux = block_mask_.empty() ? 0 : block_mask_[0];
        }
        block_plan_.e.push_back(e);
        block_plan_.n_tok += block;
        row += block;
    }
    if (block_plan_.e.empty()) return nullptr;
    return builder_.build(block_plan_, *kv_, step);
}

/* The filled range moves over what the context pass wrote. The query pass's K and V are
 * speculative and not counted; the next step's context pass rewrites them from the trunk's real
 * hidden states. */
void Scheduler::block_end() {
    std::lock_guard<std::mutex> lk(mu_);
    for (const BlockSeq& d : block_) {
        if (d.mirror) continue;                /* finished; it has no draft cache to track */
        if (d.slot < 0 || (size_t)d.slot >= reqs_.size() || !reqs_[(size_t)d.slot]) continue;
        SchedReq& s = *reqs_[(size_t)d.slot];
        if (!s.req || s.req->id != d.seq) continue;
        if (s.draft_hi == 0 && s.draft_lo == 0) s.draft_lo = draft_floor(s, d.ctx_len);
        const int64_t hi = (int64_t)d.ctx_len + d.n_tokens;
        if (hi > s.draft_hi) s.draft_hi = hi;
    }
    /* The snapshot ends here: both passes are built, and keeping the rows would keep deferring
     * the release of a request cancelled or reaped while the passes ran. */
    block_.clear();
}

int32_t Scheduler::conv_window() const {
    int32_t W = 1;
    for (const KVGroupInfo& g : prog_->kv_groups)
        if (g.decl.kind == RAD_KV_CONV && g.decl.conv_width > 0)
            W = (int32_t)conv_window_entries(g.decl, cfg_.n_spec);
    return W;
}

/* ------------------------------------------------------------------ metrics */
/* The running encoder pass's time so far, added at read (take_encodes). */
static SchedMetrics with_encode_in_flight(SchedMetrics m) {
    if (m.encode_started_ns) m.encode_ns += (int64_t)rad_mono_ns() - m.encode_started_ns;
    return m;
}

/* The running step's phase and age, read from the atomics the engine thread keeps. */
static void with_open_step(SchedMetrics& m, int phase, int64_t start_ns) {
    m.step_open_phase = phase;
    m.step_open_ns = phase >= 0 ? std::max<int64_t>(0, (int64_t)rad_mono_ns() - start_ns) : 0;
}

SchedMetrics Scheduler::metrics() const {
    std::lock_guard<std::mutex> lk(mu_);
    SchedMetrics m = with_encode_in_flight(metrics_locked());
    const int phase = open_phase_.load(std::memory_order_acquire);
    with_open_step(m, phase, open_start_ns_.load(std::memory_order_relaxed));
    return m;
}

void Scheduler::publish(bool idle) {
    const int64_t now = mono_us();
    if (idle && now - pub_at_us_ < 20000) return;
    {
        std::lock_guard<std::mutex> lk(mu_);
        scratch_m_ = metrics_locked();
        scratch_reqs_.resize(reqs_.size() + recent_done_.size());
        scratch_reqs_.resize((size_t)requests_locked(scratch_reqs_.data(), (int)scratch_reqs_.size()));
    }
    if (!pub_mu_.try_lock()) return;
    pub_m_ = scratch_m_;
    pub_reqs_.swap(scratch_reqs_);
    pub_mu_.unlock();
    pub_at_us_ = now;
}

/* publish() with pub_mu_ already held by the caller, so it cannot be skipped (take_encodes). */
void Scheduler::publish_held() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        scratch_m_ = metrics_locked();
        scratch_reqs_.resize(reqs_.size() + recent_done_.size());
        scratch_reqs_.resize((size_t)requests_locked(scratch_reqs_.data(), (int)scratch_reqs_.size()));
    }
    pub_m_ = scratch_m_;
    pub_reqs_.swap(scratch_reqs_);
    pub_at_us_ = mono_us();
}

SchedMetrics Scheduler::observed_metrics() const {
    SchedMetrics m;
    {
        std::lock_guard<std::mutex> lk(pub_mu_);
        m = with_encode_in_flight(pub_m_);
    }
    const int phase = open_phase_.load(std::memory_order_acquire);
    const int64_t start_ns = open_start_ns_.load(std::memory_order_relaxed);
    with_open_step(m, phase, start_ns);
    {
        std::lock_guard<std::mutex> lk(tps_mu_);
        const auto open_start = phase >= 0 && start_ns > 0
            ? std::chrono::steady_clock::time_point(std::chrono::steady_clock::duration(start_ns))
            : std::chrono::steady_clock::time_point{};
        read_tps_locked(&m.prefill_tps, &m.decode_tps, phase >= 0, open_start,
                        std::chrono::steady_clock::now());
    }
    return m;
}

int Scheduler::observed_requests(ReqStat* out, int max) const {
    std::lock_guard<std::mutex> lk(pub_mu_);
    const int n = std::min(max, (int)pub_reqs_.size());
    std::copy(pub_reqs_.begin(), pub_reqs_.begin() + n, out);
    return n;
}

SchedMetrics Scheduler::metrics_locked() const {
    SchedMetrics m = m_;
    m.step = step_;
    m.running = (int64_t)running_.size();
    for (int32_t slot : running_)
        if (slot >= 0 && slot < (int32_t)reqs_.size() && reqs_[(size_t)slot] && reqs_[(size_t)slot]->req) {
            const int32_t sl = reqs_[(size_t)slot]->req->lora_slot;
            if (sl >= 0 && sl < SchedMetrics::MAX_LORA_SLOTS) ++m.loras[sl].running;
        }
    m.queue_depth = (int64_t)waiting_.size();
    m.restoring = n_restoring_;
    m.preempted_waiting = 0;
    /* Items asked for and not yet encoded, the ones being encoded now among them. */
    m.encode_pending = (int64_t)enc_want_.size() + enc_active_;
    m.encode_started_ns = enc_started_ns_;
    if (enc_cache_) {
        const mm::EncoderCache::Stats cs = enc_cache_->stats();
        m.encode_cache_hits = cs.hits;
        m.encode_cache_misses = cs.misses;
        m.encode_cache_evictions = cs.evictions;
        m.encode_cache_bytes = (int64_t)cs.used_bytes;
    }
    for (int32_t slot : waiting_)
        if (reqs_[(size_t)slot]->req->state == ReqState::Preempted) ++m.preempted_waiting;
    m.aged_waiting = 0;
    m.oldest_wait_ms = 0;
    {
        const int64_t now = mono_us();
        for (int32_t slot : waiting_) {
            const SchedReq& s = *reqs_[(size_t)slot];
            if (s.aged) ++m.aged_waiting;
            m.oldest_wait_ms = std::max<int64_t>(m.oldest_wait_ms, (now - s.wait_since_us()) / 1000);
        }
    }

    const bool open = step_start_.time_since_epoch().count() != 0;
    {
        std::lock_guard<std::mutex> lk(tps_mu_);
        read_tps_locked(&m.prefill_tps, &m.decode_tps, open, step_start_,
                        std::chrono::steady_clock::now());
    }

    const std::vector<KVGroupInfo>& gs = prog_->kv_groups;
    m.n_kv_groups = (int)gs.size();
    if (m.n_kv_groups > RAD_SCHED_MAX_KV_GROUPS) m.n_kv_groups = RAD_SCHED_MAX_KV_GROUPS;
    for (int i = 0; i < m.n_kv_groups; ++i) {
        /* Against the carve and what is held of it, not the live mark. An elastic pool grows
         * back on demand, so a released block is neither occupied nor unavailable; counting it
         * would make an idle server read nearly full and turn the pool's own arbitration into
         * apparent workload pressure for anything watching kv_util. */
        const int64_t tot = kv_->total_blocks(i);
        const int64_t fr  = tot - kv_->held_blocks(i);
        m.kv[i].name = gs[(size_t)i].name.c_str();
        m.kv[i].blocks_total = tot;
        m.kv[i].blocks_free = fr;
        m.kv[i].utilisation = tot > 0 ? (float)(1.0 - (double)fr / (double)tot) : 0.0f;
        m.kv[i].block_tokens = kv_->block_tokens(i);
        m.kv[i].window       = gs[(size_t)i].decl.kind == RAD_KV_WINDOW;
        m.kv[i].bytes_total  = kv_->pool_bytes(i);
        m.kv[i].bytes_used   = kv_->pool_bytes_used(i);
        m.kv[i].bytes_carved = kv_->pool_bytes_carved(i);
    }
    /* Zero on a server whose groups are all resident. */
    m.kv_resident_blocks = kv_->stream_resident_blocks();
    m.kv_stream_misses   = kv_->stream_misses();
    m.kv_stream_bytes_in = kv_->stream_bytes_in();

    if (pc_) { m.prefix_evictions = pc_->evictions();
               m.prefix_ckpt_evictions = pc_->ckpt_evictions();
               const IPrefixCache::CkptCounts cc = pc_->ckpt_counts();
               m.prefix_ckpt_retired = cc.retired;
               m.prefix_ckpt_lru = cc.lru;
               m.prefix_ckpt_refused = cc.refused;
               m.prefix_expired = pc_->expired();
               m.prefix_ckpt_expired = pc_->ckpt_expired();
               m.prefix_released = pc_->released();
               m.prefix_ckpt_released = pc_->ckpt_released();
               for (int f = 0; f < kDropFroms; ++f)
                   for (int w = 0; w < kDropWhys; ++w)
                       m.kv_dropped[f][w] = pc_->dropped(f, w) * pc_->entry_tokens();
               m.prefix_ckpt_dead = pc_->ckpt_dead();
               m.prefix_held_tokens = pc_->held_tokens(); }
    m.attn_hit_rate = m.prompt_tokens
        ? (float)((double)m.attn_cached_tokens / (double)m.prompt_tokens) : 0.0f;
    m.linear_hit_rate = m.prompt_tokens
        ? (float)((double)m.linear_cached_tokens / (double)m.prompt_tokens) : 0.0f;
    m.draft_acceptance = draft_.acceptance();
    if (cfg_.draft_min_accept > 0)
        for (int32_t slot : running_)
            if (reqs_[(size_t)slot]->spec_off) ++m.draft_spec_off_seqs;
    m.draft_depth = draft_.next_depth();
    /* The loop bound is the array's extent, not RAD_SCHED_MAX_SPEC: the values are equal, but gcc
     * cannot prove the boundary index safe through the inlined accessors (which guard with
     * `j < RAD_SCHED_MAX_SPEC ? reach_[j] : 0`) and warns. */
    const int kPos = (int)(sizeof m.draft_pos_reached / sizeof m.draft_pos_reached[0]);
    m.draft_depth_seen = draft_.depth_seen();
    if (m.draft_depth_seen > kPos) m.draft_depth_seen = kPos;
    for (int j = 0; j < m.draft_depth_seen && j < kPos; ++j) {
        m.draft_pos_reached [j] = draft_.reached(j);
        m.draft_pos_accepted[j] = draft_.hits(j);
    }
    m.lookup_proposals   = lookup_.proposed();
    m.lookup_held        = lookup_.held_count();
    m.lookup_held_drafts = lookup_.held_drafts();
    m.lookup_held_hits   = lookup_.held_hits();
    m.draft_zero_cycles  = draft_.zero_cycles();
    m.draft_probe_cycles = draft_.probe_cycles();
    m.draft_zero_moves   = draft_.zero_moves();
    m.hybrid_lookup      = hybrid_lookup_;
    m.hybrid_head        = hybrid_head_;
    m.hybrid_unahead     = hybrid_unahead_;
    if (draft_.adaptive()) {
        m.draft_adaptive = true;
        /* Over the running sequences whose estimate has started; one that has not drafted yet
         * has no window to report. */
        int64_t sum = 0, n = 0;
        for (int32_t slot : running_) {
            const SchedReq& s = *reqs_[(size_t)slot];
            if (s.adapt.depth <= 0) continue;
            /* The window it drafts into: its stop under the step's head depth. */
            sum += draft_.window_of(s.adapt);
            ++n;
        }
        m.draft_depth_adaptive = n ? (float)((double)sum / (double)n) : 0.0f;
        const int kDepth = (int)(sizeof m.draft_verify_depth / sizeof m.draft_verify_depth[0]);
        for (int d = 0; d < kDepth; ++d) m.draft_verify_depth[d] = draft_.verified_at(d);
    }
    return m;
}

#ifdef RAD_OMNI_ONLY
void Scheduler::clear_coproc_runtime() {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& up : reqs_) {
        if (!up) continue;
        if (up->coproc_parser) {
            up->coproc_parser.reset();
            if (coproc_rt_ && up->req) coproc_rt_->close_stream(up->req->id, up->req->coproc_tenant);
        }
        up->coproc_waiting = false;
        up->coproc_hold_pipe = false;
    }
    coproc_rt_        = nullptr;
    coproc_decode_fn_ = nullptr;
    coproc_encode_fn_ = nullptr;
}

int Scheduler::clamp_coproc_draft_count_locked(const SchedReq& s, const int32_t* drafts,
                                               int n_draft, bool is_tree) const {
    if (!s.coproc_parser || !s.coproc_parser->in_think() || n_draft <= 0 ||
        !drafts || !coproc_decode_fn_) {
        return n_draft;
    }
    for (int j = 0; j < n_draft; ++j) {
        if (coproc_decode_fn_(drafts[j]).find('<') != std::string::npos) {
            return is_tree ? 0 : j;
        }
    }
    return n_draft;
}

bool Scheduler::prompt_starts_in_think(const std::vector<int32_t>& prompt) const {
    if (!coproc_decode_fn_ || prompt.empty()) return false;
    const size_t tail_n = std::min<size_t>(prompt.size(), 128u);
    std::string tail;
    tail.reserve(tail_n * 8u);
    for (size_t i = prompt.size() - tail_n; i < prompt.size(); ++i) {
        tail += coproc_decode_fn_(prompt[i]);
    }
    const size_t last_open  = tail.rfind("<think>");
    if (last_open == std::string::npos) return false;
    const size_t last_close = tail.rfind("</think>");
    return last_close == std::string::npos || last_open > last_close;
}

bool Scheduler::inject_coproc_outcome_locked(SchedReq& s, const coproc::CallOutcome& outcome,
                                             int64_t pushed_ns) {
    if (!s.req || !coproc_encode_fn_) return false;
    Request& r = *s.req;
    const std::string rec = CoprocRuntime::format_injection_record(outcome);
    std::vector<int32_t> inj_toks;
    if (coproc_encode_fn_(rec, inj_toks) < 0 || inj_toks.empty()) {
        if (coproc_rt_) coproc_rt_->note_call_done(false, 0);
        return false;
    }

    int64_t room = r.max_tokens > 0
                 ? std::max<int64_t>(0, r.max_tokens - (int64_t)r.output.size() - 1)
                 : ((int64_t)1 << 62);
    if (ctx_limit_ > 0 && ctx_limit_ - 1 - s.seq_len() < room) {
        room = std::max<int64_t>(0, ctx_limit_ - 1 - s.seq_len());
    }
    /* All-or-nothing injection: never emit a truncated partial canonical record. */
    if (static_cast<int64_t>(inj_toks.size()) > room) {
        if (coproc_rt_) coproc_rt_->note_call_done(false, 0);
        return false;
    }
    for (int32_t tok : inj_toks) {
        if (tok < 0) {
            if (coproc_rt_) coproc_rt_->note_call_done(false, 0);
            return false;
        }
    }
    bool overflowed = false;
    for (int32_t tok : inj_toks) {
        r.output.push_back(tok);
        if (!server::sink_push(r.sink, tok, nullptr, pushed_ns)) {
            overflowed = true;
            break;
        }
    }
    /* Leave r.n_computed unchanged so r.n_computed + 1 < s.seq_len() triggers Radiance's
     * native multi-token KV prefill chunk for the injected tokens on the next step, and reset
     * drafter state so DFlash2/MTP stays 100% synchronized with the new KV entries. */
    s.drafter_reset();
    if (coproc_rt_) {
        coproc_rt_->note_call_done(outcome.error == coproc::ErrorCode::Ok && !overflowed,
                                   static_cast<uint64_t>(inj_toks.size()));
    }
    return overflowed;
}

void Scheduler::poll_coproc_locked() {
    const int64_t now_ns = mono_us() * 1000;
    for (size_t i = 0; i < running_.size(); ++i) {
        SchedReq& s = *reqs_[(size_t)running_[i]];
        if (!s.coproc_waiting || !s.coproc_parser || !s.req || s.req->state != ReqState::Running) {
            continue;
        }
        auto ev = s.coproc_parser->poll();
        if (!ev.has_value()) continue;
        s.coproc_waiting = false;
        bool overflowed = false;
        if (ev->kind == coproc::ParserEvent::Kind::CallDone) {
            overflowed = inject_coproc_outcome_locked(s, ev->outcome, now_ns);
        }
        if (overflowed) {
            close_request(s, ReqState::Failed, "sink_overflow", in_step(s) || s.export_busy());
        } else {
            s.coproc_hold_pipe = s.coproc_parser && s.coproc_parser->is_buffering_or_open();
        }
    }
}
#endif

}  /* namespace rad */
