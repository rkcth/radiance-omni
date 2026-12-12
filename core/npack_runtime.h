/* npack_runtime.h -- Runtime manager for npack v1 Universal Ring Socket (.nsock) + stacked
 * skill rings (.npack), device weight uploads, fixed-address descriptor tables, and per-step
 * FlowGate / UTF-8 dual-hash probe staging.
 *
 * OMNI-ONLY — DO NOT UPSTREAM
 *
 * Does NOT modify abi/rad_abi.h (RAD_ABI_VERSION stays 50).
 */
#pragma once

#include "../abi/omni_npack_format.h"
#include "../kernelcommon/npack/npack_runtime_view.h"
#include "../kernelcommon/npack/npack_wire.h"
#include "format/npack.h"
#include "npack_flowgate.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace rad {

class Vocab;
struct DeriveInput;
struct Request;
struct StepPlan;

/* Global per-build-slot registry backing weak `extern "C" rad_get_npack_runtime(int build_slot)`.
 * Returns false on invalid build_slot or collision with another registered runtime view. */
bool npack_register_runtime_view(int build_slot, const RadNpackRuntimeView* view);
void npack_unregister_runtime_view(int build_slot);

/* Valid ring name: 1..63 ASCII chars [a-zA-Z0-9._-], not reserved ("auto","all","none","off",
 * "on","true","false"). */
bool npack_ring_name_ok(const std::string& name);
/* Derive a sanitized ring name stem from a filesystem path (e.g. "/a/nimblenewt_v2.npack" -> "nimblenewt_v2"). */
std::string npack_default_ring_name_from_path(const std::string& path);

enum class NpackDefaultMode : uint8_t {
    Off     = 0,  /* default_req_mask = 0 (stock unless request opts in) */
    AutoAll = 1,  /* default_req_mask = all currently mounted rings (gated by CAST/FlowGate) */
    Named   = 2,  /* default_req_mask = subset matching configured default ring names */
};

struct NpackRankTarget {
    int  device_id = -1;     /* >= 0 for GPU device alloc (RAD_MEM_DEVICE); < 0 for host RAM */
    int  build_slot = -1;    /* engine slot_base + rank (for rad_get_npack_runtime) */
};

struct NpackMountedRingInfo {
    std::string name;
    std::string path;
    std::string sha256_hex;
    uint32_t    bit_index    = 0;
    float       ring_weight  = 1.0f;
    bool        has_engram   = false;
    bool        has_kvmem    = false;
    bool        has_cast     = false;
    bool        has_flowgate = false;
    int32_t     cast_layer   = -1;
};

/* Manages one mounted Universal Ring Socket (.nsock) and 0..16 stacked .npack skill rings across
 * all tensor-parallel ranks of an Engine instance. */
class NpackRuntime {
public:
    NpackRuntime() = default;
    ~NpackRuntime();

    NpackRuntime(const NpackRuntime&) = delete;
    NpackRuntime& operator=(const NpackRuntime&) = delete;

    /* Load & fail-closed validate an .nsock socket file and upload its weights to every target
     * rank. Does not register build slots yet; call register_slots() once slot_base is known
     * (or pass valid build_slot in targets to register immediately). */
    int load_socket(const std::string& nsock_path,
                    const std::string& expected_model_arch,
                    int64_t expected_d_core,
                    int64_t expected_n_hc,
                    int64_t expected_n_layers,
                    const std::vector<NpackRankTarget>& ranks,
                    uint32_t max_seqs = 256u,
                    std::string* err = nullptr);

    /* Mount a validated .npack ring pack into the next free bit [0..15] (or replace an existing
     * ring with the same name). Validates compatibility against the loaded socket, uploads per-
     * ring tensors to every rank, updates fixed-address device ring_descs + cast_params via H2D
     * memcpy, and bumps generation(). */
    int mount_ring(const std::string& name,
                   const std::string& npack_path,
                   float ring_weight = 1.0f,
                   std::string* err = nullptr);

    /* Unmount one ring by name (zeroes its descriptor bit, frees its device buffers, bumps gen). */
    bool unmount_ring(const std::string& name);

    /* Unmount all rings (keeps socket loaded). */
    void unmount_all_rings();

    /* Release all device buffers, unregister all build slots, and reset to unloaded state. */
    void clear();

    /* Build split-UTF-8-safe raw-byte vocabulary LUT from the model's Vocab (call once at load). */
    void set_vocab(const Vocab& vocab);
    void set_vocab_raw(NpackVocabRawBytes vocab);

    /* Optional quiesce callback invoked before freeing replaced/unmounted ring buffers (e.g.
     * Engine::drain_streams()). Guarantees no in-flight compute stream or graph reads freed VRAM. */
    void set_quiesce_fn(std::function<void()> fn);

    /* Register / unregister per-rank RadNpackRuntimeView pointers for rad_get_npack_runtime().
     * Fails closed (rolling back partial registrations) if any slot is invalid or already taken. */
    bool register_slots(const std::vector<int>& build_slots, std::string* err = nullptr);
    void unregister_slots();

    /* Freeze the set of declared CAST gate layers once model declare() completes: hot-mounting a
     * ring after declare() that requires an undeclared CAST layer fails cleanly with
     * RAD_E_UNSUPPORTED rather than silently bypassing its CAST gate. */
    void lock_declared_cast_layers();

    bool     socket_loaded()  const { return socket_loaded_; }
    uint32_t n_rings_active() const { return __atomic_load_n(&n_rings_active_val_, __ATOMIC_ACQUIRE); }
    uint64_t generation()     const { return __atomic_load_n(&generation_val_, __ATOMIC_ACQUIRE); }
    uint32_t d_core()         const { return d_core_; }
    uint32_t d_ring()         const { return d_ring_; }
    uint32_t n_hc()           const { return n_hc_; }
    uint32_t n_slots()        const { return n_slots_; }
    uint32_t max_seqs()       const { return max_seqs_; }
    float    norm_cap_rho()   const { return norm_cap_rho_; }
    float    bus_norm_cap()   const { return bus_norm_cap_; }

    const RadNpackRuntimeView* rank_view(size_t rank_idx) const;
    const NpackVocabRawBytes&  vocab() const { return vocab_; }
    std::vector<NpackMountedRingInfo> list_rings() const;
    /* Admin JSON listing for GET/POST/DELETE /admin/npacks (omits host paths when include_paths=false). */
    std::string list_json(bool include_paths = true) const;

    /* Resolve a list of requested ring names -> active bitmask [0..15]. Returns 0 if none match. */
    uint32_t resolve_ring_mask(const std::vector<std::string>& names,
                               std::string* unknown_name = nullptr) const;
    /* Bitmask of ALL currently mounted rings. */
    uint32_t all_mounted_mask() const;
    /* Deterministic non-zero KV prefix-cache salt for `req_mask` (0 when req_mask == 0). */
    uint64_t salt_for_mask(uint32_t req_mask) const;
    /* Atomic per-request resolution (holds mu_ across mask + salt computation to eliminate TOCTOU
     * with concurrent /admin/npacks hot-mount/unmount).
     *   mode: -1 = deployment default (plus optional soft project_hint match),
     *          0 = explicitly disabled (returns mask=0, salt=0),
     *          1 = auto/all mounted rings,
     *          2 = explicit ring names (errors RAD_E_NOTFOUND on unknown name). */
    int resolve_request(int mode,
                        const std::vector<std::string>& names,
                        const std::string& project_hint,
                        uint32_t* out_mask,
                        uint64_t* out_salt,
                        std::string* err = nullptr,
                        uint64_t* out_gen = nullptr) const;
    /* Stamp default/pre-set npack mask, salt, and generation onto a non-server internal Request
     * before scheduler admission so internal requests never mix Ring-steered and stock KV blocks. */
    void stamp_request_defaults(Request* r) const;
    /* Subset of `req_mask` whose rings have NO CAST gate (bypass_mask for on_rows word 0). */
    uint32_t bypass_mask_for(uint32_t req_mask) const;
    /* Subset of `req_mask` whose rings use Tier-A FlowGate structural gating. */
    uint32_t flowgate_mask_for(uint32_t req_mask) const;

    /* Reset seq_active[seq_slot] = 0 on every rank (host RAM or device memset). */
    void reset_seq_slot(uint32_t seq_slot) const;

    /* Default ring policy for requests that omit `npack`/`npacks` (Off by default). */
    void             set_default_req_mask(uint32_t mask) { default_req_mask_.store(mask, std::memory_order_release); }
    uint32_t         default_req_mask() const { return default_req_mask_.load(std::memory_order_acquire); }
    int              set_default_mode(NpackDefaultMode mode,
                                      const std::vector<std::string>& names = {},
                                      std::string* err = nullptr);
    NpackDefaultMode default_mode() const;
    std::string      default_mode_str() const;
    bool             has_active_in_plan(const StepPlan& plan) const;

    /* Per-step CPU derivation helpers invoked by core/sched/derive.cpp (`npack_on_rows` and
     * `npack_probe_keys`). Thread-safe with respect to concurrent mount/unmount via shared lock. */
    int derive_on_rows(const DeriveInput& in, int32_t* out, int64_t cap, int64_t* n_out) const;
    int derive_probe_keys(const DeriveInput& in, int32_t* out, int64_t cap, int64_t* n_out) const;

private:
    struct DevBuf {
        void*  ptr       = nullptr;
        size_t bytes     = 0;
        int    device_id = -1; /* < 0 => host malloc/free; >= 0 => rad_dev_alloc/free */
    };

    struct RankSocketAlloc {
        int    device_id  = -1;
        int    build_slot = -1;
        std::vector<DevBuf> socket_bufs;
        std::vector<DevBuf> ring_descs;      /* [n_slots] fixed-address [16] RadNpackRingSlotDesc */
        DevBuf              seq_active;      /* fixed-address [max_seqs] u32 */
        struct CastLayerAlloc {
            int32_t layer_idx = -1;
            uint32_t d_gate   = 0;
            DevBuf v_gate;                   /* fixed-address [16, d_gate] f32 */
            DevBuf mu_gate;                  /* fixed-address [16, d_gate] f32 */
            DevBuf gate_params;              /* fixed-address [16] RadNpackCastGateParam */
            const void* hc_read = nullptr;   /* optional [hc] f32 pointer if layer is a socket slot */
        };
        std::vector<CastLayerAlloc> cast_layers;
        RadNpackRuntimeView         view{};
    };

    struct MountedRing {
        bool                 occupied     = false;
        std::string          name;
        std::string          path;
        std::string          sha256_hex;
        float                ring_weight  = 1.0f;
        bool                 has_engram   = false;
        bool                 has_kvmem    = false;
        bool                 has_cast     = false;
        bool                 has_flowgate = false;
        int32_t              cast_layer   = -1;
        uint32_t             cast_d_gate  = 0;
        uint32_t             cast_n_proto = 0;
        float                cast_tau     = 0.0f;
        NpackFlowGate        flow_gate{};
        /* Per-rank uploaded tensors for this ring ([n_ranks][...]). */
        std::vector<std::vector<DevBuf>> rank_bufs;
        /* Per-rank per-slot descriptors built for this ring ([n_ranks][n_slots]). */
        std::vector<std::vector<RadNpackRingSlotDesc>> rank_descs;
        /* Host copy of CAST gate v & mu ([K, d_gate] f32) and per-prototype tau ([K] f32). */
        std::vector<float>   cast_v_host;
        std::vector<float>   cast_mu_host;
        std::vector<float>   cast_taus_host;
    };

    static bool alloc_buf(int device_id, size_t bytes, DevBuf* out, std::string* err);
    static void free_buf(DevBuf* b);
    static bool upload_buf(const DevBuf& dst, const void* src, size_t bytes, size_t dst_off = 0);
    static bool zero_buf(const DevBuf& dst);

    int      sync_rank_tables_locked(std::string* err);
    void     recompute_default_mask_locked();
    uint64_t salt_for_mask_locked(uint32_t req_mask) const;
    void     quiesce_devices_locked() const;
    void     init_views_locked();
    void     publish_cast_layers_locked();
    void     free_ring_locked(MountedRing* r);

    mutable std::mutex        mu_;
    bool                      socket_loaded_   = false;
    bool                      cast_layers_locked_ = false;
    NpackFile                 socket_file_;
    std::string               socket_path_;
    std::string               socket_sha256_hex_;
    std::string               model_arch_id_;
    uint32_t                  d_core_        = 0;
    uint32_t                  d_ring_        = 0;
    uint32_t                  n_hc_          = 0;
    uint32_t                  n_slots_       = 0;
    uint32_t                  max_seqs_      = 256u;
    uint32_t                  socket_f32_    = 0;
    float                     norm_cap_rho_  = 0.15f;
    float                     bus_norm_cap_  = 0.0f;
    std::vector<int32_t>      slot_layers_;

    std::vector<RankSocketAlloc> ranks_;
    MountedRing                  rings_[kRadNpackMaxRings];
    /* Plain C11/C++20 atomic-builtin storage shared with RadNpackRuntimeView (zero type-punning). */
    alignas(4) uint32_t          n_rings_active_val_  = 0u;
    alignas(4) mutable uint32_t  step_has_active_val_ = 0u;
    alignas(8) uint64_t          generation_val_      = 0ull;
    std::atomic<uint32_t>        default_req_mask_{0u};
    NpackDefaultMode             default_mode_ = NpackDefaultMode::Off;
    std::vector<std::string>     default_names_;
    /* Per-bit generation stamp updated on every mount/replace/unmount of slot `b`, so an
     * in-flight Request pinned to `r->npack_gen` never silently executes a replacement ring. */
    uint64_t                     bit_mounted_gen_[kRadNpackMaxRings] = {};
    /* Per-seq-slot last seen Request/StepEntry seq id for cross-request seq_active reset. */
    mutable std::vector<uint64_t> card_last_seq_id_;
    std::function<void()>        quiesce_fn_;

    NpackVocabRawBytes           vocab_;
};

}  /* namespace rad */
