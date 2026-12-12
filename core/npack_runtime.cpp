/* npack_runtime.cpp -- Runtime manager for npack v1 Universal Ring Socket (.nsock) + stacked
 * skill rings (.npack), device uploads, fixed-address descriptor tables, and per-step staging.
 *
 * OMNI-ONLY — DO NOT UPSTREAM
 */
#include "npack_runtime.h"

#include "device/device.h"
#include "rad_core.h"
#include "sched/derive.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>

namespace rad {

namespace {

/* Process-wide slot registry for weak `rad_get_npack_runtime(int build_slot)`. */
std::mutex g_npack_reg_mu;
std::array<const RadNpackRuntimeView*, RAD_MAX_SLOTS> g_npack_reg{};

bool arch_id_compatible(const std::string& file_arch, const std::string& expected_arch) {
    if (file_arch.empty() || expected_arch.empty() || file_arch == expected_arch) return true;
    /* Allow Qwen4 family checkpoint names (e.g. "qwen4_35b_a3b") on "qwen4exp" / "qwen4exp_fp8"
     * when geometry (d_core, n_hc, n_layers) also matches exactly. */
    auto is_qwen4 = [](const std::string& s) {
        return s.rfind("qwen4", 0) == 0;
    };
    if (is_qwen4(file_arch) && is_qwen4(expected_arch)) return true;
    return false;
}

bool tensor_to_f32(const NpackFile& f, const std::string& name, size_t expected_numel,
                   std::vector<float>* out, std::string* err) {
    const NpackTensorView* tv = f.find(name);
    if (!tv) {
        if (err) *err = "missing required tensor '" + name + "'";
        return false;
    }
    if (!f.read_f32(*tv, out, err)) return false;
    if (out->size() != expected_numel) {
        if (err) {
            *err = "tensor '" + name + "' numel " + std::to_string(out->size()) +
                   " != expected " + std::to_string(expected_numel);
        }
        return false;
    }
    return true;
}

uint16_t f32_to_bf16_host(float v) {
    return rad_npack_f32_to_bf16(v);
}

bool tensor_to_weight_bytes(const NpackFile& f, const std::string& name, size_t expected_numel,
                            bool want_f32, std::vector<uint8_t>* out, std::string* err) {
    const NpackTensorView* tv = f.find(name);
    if (!tv) {
        if (err) *err = "missing required weight tensor '" + name + "'";
        return false;
    }
    if (tv->numel() != expected_numel) {
        if (err) {
            *err = "weight tensor '" + name + "' numel " + std::to_string(tv->numel()) +
                   " != expected " + std::to_string(expected_numel);
        }
        return false;
    }
    if (want_f32 && tv->dtype == NPK_DTYPE_F32) {
        out->assign(tv->data, tv->data + tv->byte_size);
        return true;
    }
    if (!want_f32 && tv->dtype == NPK_DTYPE_BF16) {
        out->assign(tv->data, tv->data + tv->byte_size);
        return true;
    }
    std::vector<float> tmp;
    if (!f.read_f32(*tv, &tmp, err)) return false;
    if (want_f32) {
        out->resize(expected_numel * sizeof(float));
        std::memcpy(out->data(), tmp.data(), out->size());
    } else {
        out->resize(expected_numel * sizeof(uint16_t));
        auto* dst = reinterpret_cast<uint16_t*>(out->data());
        for (size_t i = 0; i < expected_numel; ++i) dst[i] = f32_to_bf16_host(tmp[i]);
    }
    return true;
}

}  /* anonymous namespace */

extern "C"
#if defined(__GNUC__) || defined(__clang__)
__attribute__((visibility("default")))
#endif
const RadNpackRuntimeView* rad_get_npack_runtime(int build_slot) {
    if (build_slot < 0 || build_slot >= RAD_MAX_SLOTS) return nullptr;
    std::lock_guard<std::mutex> lk(g_npack_reg_mu);
    return g_npack_reg[(size_t)build_slot];
}

bool npack_register_runtime_view(int build_slot, const RadNpackRuntimeView* view) {
    if (build_slot < 0 || build_slot >= RAD_MAX_SLOTS || !view) return false;
    std::lock_guard<std::mutex> lk(g_npack_reg_mu);
    if (g_npack_reg[(size_t)build_slot] != nullptr && g_npack_reg[(size_t)build_slot] != view) {
        return false;
    }
    g_npack_reg[(size_t)build_slot] = view;
    return true;
}

void npack_unregister_runtime_view(int build_slot) {
    if (build_slot < 0 || build_slot >= RAD_MAX_SLOTS) return;
    std::lock_guard<std::mutex> lk(g_npack_reg_mu);
    g_npack_reg[(size_t)build_slot] = nullptr;
}

bool npack_ring_name_ok(const std::string& name) {
    if (name.empty() || name.size() > 63u) return false;
    for (unsigned char c : name) {
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                        (c >= '0' && c <= '9') || c == '.' || c == '_' || c == '-';
        if (!ok) return false;
    }
    if (name == "." || name == "..") return false;
    std::string low = name;
    for (char& c : low) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    if (low == "auto" || low == "all" || low == "none" || low == "off" ||
        low == "on" || low == "true" || low == "false" || low == "default") {
        return false;
    }
    return true;
}

std::string npack_default_ring_name_from_path(const std::string& path) {
    size_t slash = path.find_last_of("/\\");
    std::string stem = (slash == std::string::npos) ? path : path.substr(slash + 1u);
    if (stem.size() > 6u && stem.compare(stem.size() - 6u, 6u, ".npack") == 0) {
        stem.resize(stem.size() - 6u);
    }
    std::string out;
    out.reserve(std::min<size_t>(stem.size(), 63u));
    for (unsigned char c : stem) {
        if (out.size() >= 63u) break;
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                        (c >= '0' && c <= '9') || c == '.' || c == '_' || c == '-';
        out.push_back(ok ? static_cast<char>(c) : '_');
    }
    if (!npack_ring_name_ok(out)) return "ring";
    return out;
}

/* ================================================================== Device memory helpers */

bool NpackRuntime::alloc_buf(int device_id, size_t bytes, DevBuf* out, std::string* err) {
    if (!out) return false;
    *out = DevBuf{};
    const size_t alloc_sz = std::max<size_t>(bytes, 64u);
    void* p = nullptr;
    if (device_id >= 0) {
        if (rad_dev_set(device_id) != RAD_OK) {
            if (err) *err = "rad_dev_set(" + std::to_string(device_id) + ") failed";
            return false;
        }
        p = rad_dev_alloc(static_cast<int64_t>(alloc_sz), RAD_MEM_DEVICE);
    } else {
        /* 64-byte aligned host allocation for CPU-only / host-backend unit tests. */
        const size_t aligned_sz = (alloc_sz + 63u) & ~size_t(63u);
        p = std::aligned_alloc(64u, aligned_sz);
    }
    if (!p) {
        if (err) *err = "failed to allocate " + std::to_string(alloc_sz) + " bytes";
        return false;
    }
    out->ptr       = p;
    out->bytes     = alloc_sz;
    out->device_id = device_id;
    return true;
}

void NpackRuntime::free_buf(DevBuf* b) {
    if (!b || !b->ptr) return;
    if (b->device_id >= 0) {
        (void)rad_dev_set(b->device_id);
        rad_dev_free(b->ptr, RAD_MEM_DEVICE);
    } else {
        std::free(b->ptr);
    }
    *b = DevBuf{};
}

bool NpackRuntime::upload_buf(const DevBuf& dst, const void* src, size_t bytes, size_t dst_off) {
    if (!dst.ptr || (!src && bytes > 0u)) return false;
    if (dst_off > dst.bytes || bytes > dst.bytes - dst_off) return false;
    if (bytes == 0u) return true;
    auto* dptr = static_cast<uint8_t*>(dst.ptr) + dst_off;
    if (dst.device_id >= 0) {
        if (rad_dev_set(dst.device_id) != RAD_OK) return false;
        RadStream s = nullptr;
        if (rad_stream_create(&s, 0) != RAD_OK || !s) return false;
        const int rc = rad_memcpy_async(dptr, src, static_cast<int64_t>(bytes), s);
        const int sc = (rc == RAD_OK) ? rad_stream_sync(s) : rc;
        rad_stream_destroy(s);
        return sc == RAD_OK;
    }
    std::memcpy(dptr, src, bytes);
    return true;
}

bool NpackRuntime::zero_buf(const DevBuf& dst) {
    if (!dst.ptr || dst.bytes == 0u) return true;
    if (dst.device_id >= 0) {
        if (rad_dev_set(dst.device_id) != RAD_OK) return false;
        RadStream s = nullptr;
        if (rad_stream_create(&s, 0) != RAD_OK || !s) return false;
        const int rc = rad_memset_async(dst.ptr, 0, static_cast<int64_t>(dst.bytes), s);
        const int sc = (rc == RAD_OK) ? rad_stream_sync(s) : rc;
        rad_stream_destroy(s);
        return sc == RAD_OK;
    }
    std::memset(dst.ptr, 0, dst.bytes);
    return true;
}

/* ================================================================== Lifecycle */

NpackRuntime::~NpackRuntime() {
    clear();
}

void NpackRuntime::quiesce_devices_locked() const {
    if (quiesce_fn_) quiesce_fn_();
}

void NpackRuntime::set_quiesce_fn(std::function<void()> fn) {
    std::lock_guard<std::mutex> lk(mu_);
    quiesce_fn_ = std::move(fn);
}

void NpackRuntime::clear() {
    std::lock_guard<std::mutex> lk(mu_);
    __atomic_store_n(&n_rings_active_val_, 0u, __ATOMIC_RELEASE);
    __atomic_store_n(&step_has_active_val_, 0u, __ATOMIC_RELEASE);
    __atomic_fetch_add(&generation_val_, 1ull, __ATOMIC_ACQ_REL);
    default_req_mask_.store(0u, std::memory_order_release);
    for (auto& rk : ranks_) {
        if (rk.build_slot >= 0) {
            npack_unregister_runtime_view(rk.build_slot);
            rk.build_slot = -1;
        }
    }
    quiesce_devices_locked();
    for (uint32_t i = 0; i < kRadNpackMaxRings; ++i) {
        free_ring_locked(&rings_[i]);
    }
    for (auto& rk : ranks_) {
        for (auto& b : rk.socket_bufs) free_buf(&b);
        for (auto& b : rk.ring_descs)  free_buf(&b);
        free_buf(&rk.seq_active);
        for (auto& cl : rk.cast_layers) {
            free_buf(&cl.v_gate);
            free_buf(&cl.mu_gate);
            free_buf(&cl.gate_params);
        }
    }
    ranks_.clear();
    card_last_seq_id_.clear();
    socket_file_.close();
    socket_loaded_      = false;
    cast_layers_locked_ = false;
    socket_path_.clear();
    socket_sha256_hex_.clear();
    model_arch_id_.clear();
    slot_layers_.clear();
    default_mode_ = NpackDefaultMode::Off;
    default_names_.clear();
    default_req_mask_.store(0u, std::memory_order_release);
    std::memset(bit_mounted_gen_, 0, sizeof(bit_mounted_gen_));
    d_core_ = d_ring_ = n_hc_ = n_slots_ = 0u;
}

void NpackRuntime::free_ring_locked(MountedRing* r) {
    if (!r) return;
    for (auto& vec : r->rank_bufs) {
        for (auto& b : vec) free_buf(&b);
    }
    *r = MountedRing{};
}

void NpackRuntime::set_vocab(const Vocab& vocab) {
    std::lock_guard<std::mutex> lk(mu_);
    vocab_.build_from_vocab(vocab);
}

void NpackRuntime::set_vocab_raw(NpackVocabRawBytes vocab) {
    std::lock_guard<std::mutex> lk(mu_);
    vocab_ = std::move(vocab);
}

bool NpackRuntime::register_slots(const std::vector<int>& build_slots, std::string* err) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!socket_loaded_ || build_slots.size() != ranks_.size()) {
        if (err) *err = "register_slots requires loaded socket and exact rank count";
        return false;
    }
    for (auto& rk : ranks_) {
        if (rk.build_slot >= 0) {
            npack_unregister_runtime_view(rk.build_slot);
            rk.build_slot = -1;
        }
    }
    for (size_t i = 0; i < ranks_.size(); ++i) {
        if (build_slots[i] < 0) continue;
        if (!npack_register_runtime_view(build_slots[i], &ranks_[i].view)) {
            for (size_t j = 0; j < i; ++j) {
                if (ranks_[j].build_slot >= 0) {
                    npack_unregister_runtime_view(ranks_[j].build_slot);
                    ranks_[j].build_slot = -1;
                }
            }
            if (err) *err = "failed to uniquely register npack build_slot " + std::to_string(build_slots[i]);
            return false;
        }
        ranks_[i].build_slot = build_slots[i];
    }
    return true;
}

void NpackRuntime::unregister_slots() {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& rk : ranks_) {
        if (rk.build_slot >= 0) {
            npack_unregister_runtime_view(rk.build_slot);
            rk.build_slot = -1;
        }
    }
}

const RadNpackRuntimeView* NpackRuntime::rank_view(size_t rank_idx) const {
    std::lock_guard<std::mutex> lk(mu_);
    if (!socket_loaded_ || rank_idx >= ranks_.size()) return nullptr;
    return &ranks_[rank_idx].view;
}

/* ================================================================== Socket loading */

int NpackRuntime::load_socket(const std::string& nsock_path,
                              const std::string& expected_model_arch,
                              int64_t expected_d_core,
                              int64_t expected_n_hc,
                              int64_t expected_n_layers,
                              const std::vector<NpackRankTarget>& targets,
                              uint32_t max_seqs,
                              std::string* err) {
    clear();
    if (targets.empty()) {
        if (err) *err = "NpackRuntime::load_socket requires at least one rank target";
        return RAD_E_INVAL;
    }
    if (max_seqs == 0u || max_seqs > 65536u) {
        if (err) *err = "invalid max_seqs in NpackRuntime::load_socket";
        return RAD_E_INVAL;
    }

    std::lock_guard<std::mutex> lk(mu_);
    NpackFile f;
    const int rc = f.open(nsock_path, NpackKind::Nsk1, /*verify_sha256=*/true,
                          /*check_finite=*/true, err);
    if (rc != RAD_OK) return rc;

    const NpackManifestInfo& m = f.meta();
    if (m.d_core <= 0 || m.d_ring <= 0 || m.n_hc <= 0 || m.n_slots <= 0 ||
        m.n_slots > (int64_t)RAD_NPACK_MAX_SLOTS ||
        m.n_hc > (int64_t)kRadNpackMaxHc) {
        if (err) *err = "invalid socket geometry in NSK1 manifest";
        return RAD_E_FORMAT;
    }
    if (!arch_id_compatible(m.model_arch_id, expected_model_arch)) {
        if (err) {
            *err = "NSK1 model_arch_id '" + m.model_arch_id +
                   "' != expected '" + expected_model_arch + "'";
        }
        return RAD_E_FORMAT;
    }
    if (expected_d_core > 0 && m.d_core != expected_d_core) {
        if (err) {
            *err = "NSK1 d_core " + std::to_string(m.d_core) +
                   " != model n_embd " + std::to_string(expected_d_core);
        }
        return RAD_E_FORMAT;
    }
    if (expected_n_hc > 0 && m.n_hc != expected_n_hc) {
        if (err) {
            *err = "NSK1 n_hc " + std::to_string(m.n_hc) +
                   " != model hc " + std::to_string(expected_n_hc);
        }
        return RAD_E_FORMAT;
    }
    if ((int64_t)m.slot_layer_ids.size() != m.n_slots) {
        if (err) *err = "NSK1 slot_layer_ids length disagrees with n_slots";
        return RAD_E_FORMAT;
    }
    for (int32_t lid : m.slot_layer_ids) {
        if (lid < 0 || (expected_n_layers > 0 && lid >= expected_n_layers)) {
            if (err) *err = "NSK1 slot layer_idx out of range";
            return RAD_E_FORMAT;
        }
    }

    /* Check socket weight dtype (BF16 preferred, F32 supported). */
    const NpackTensorView* wq0 = f.find("socket.s0.w_query_out");
    if (!wq0) {
        if (err) *err = "NSK1 missing socket.s0.w_query_out";
        return RAD_E_FORMAT;
    }
    const bool want_f32 = (wq0->dtype == NPK_DTYPE_F32);

    /* Extract host copies of all per-slot socket tensors once before uploading per rank. */
    struct HostSlot {
        std::vector<float>   hc_read;
        std::vector<float>   mu;
        std::vector<uint8_t> w_query_out;
        std::vector<uint8_t> w_value_in;
        std::vector<float>   stream_scale;
    };
    const size_t n_slots = static_cast<size_t>(m.n_slots);
    std::vector<HostSlot> hslots(n_slots);
    const size_t d_core_sz = static_cast<size_t>(m.d_core);
    const size_t d_ring_sz = static_cast<size_t>(m.d_ring);
    const size_t n_hc_sz   = static_cast<size_t>(m.n_hc);

    for (size_t s = 0; s < n_slots; ++s) {
        const std::string pfx = "socket.s" + std::to_string(s) + ".";
        if (!tensor_to_f32(f, pfx + "hc_read", n_hc_sz, &hslots[s].hc_read, err) ||
            !tensor_to_f32(f, pfx + "mu", d_core_sz, &hslots[s].mu, err) ||
            !tensor_to_weight_bytes(f, pfx + "w_query_out", d_ring_sz * d_core_sz, want_f32,
                                    &hslots[s].w_query_out, err) ||
            !tensor_to_weight_bytes(f, pfx + "w_value_in", d_core_sz * d_ring_sz, want_f32,
                                    &hslots[s].w_value_in, err) ||
            !tensor_to_f32(f, pfx + "stream_scale", n_hc_sz, &hslots[s].stream_scale, err)) {
            return RAD_E_FORMAT;
        }
    }

    /* Upload socket weights + fixed-address ring_descs + seq_active to each target rank. */
    std::vector<RankSocketAlloc> new_ranks(targets.size());
    auto cleanup_new = [&]() {
        for (auto& rk : new_ranks) {
            for (auto& b : rk.socket_bufs) free_buf(&b);
            for (auto& b : rk.ring_descs)  free_buf(&b);
            free_buf(&rk.seq_active);
            for (auto& cl : rk.cast_layers) {
                free_buf(&cl.v_gate);
                free_buf(&cl.mu_gate);
                free_buf(&cl.gate_params);
            }
        }
    };

    for (size_t ri = 0; ri < targets.size(); ++ri) {
        auto& rk = new_ranks[ri];
        rk.device_id  = targets[ri].device_id;
        rk.build_slot = targets[ri].build_slot;
        rk.socket_bufs.resize(n_slots * 5u);
        rk.ring_descs.resize(n_slots);

        if (!alloc_buf(rk.device_id, static_cast<size_t>(max_seqs) * sizeof(uint32_t),
                       &rk.seq_active, err) ||
            !zero_buf(rk.seq_active)) {
            if (err && err->empty()) *err = "failed to zero seq_active device buffer";
            cleanup_new();
            return RAD_E_DEVICE;
        }

        for (size_t s = 0; s < n_slots; ++s) {
            auto upload_new = [&](size_t idx, const void* src, size_t bytes) -> bool {
                return alloc_buf(rk.device_id, bytes, &rk.socket_bufs[idx], err) &&
                       upload_buf(rk.socket_bufs[idx], src, bytes);
            };
            const size_t base = s * 5u;
            if (!upload_new(base + 0, hslots[s].hc_read.data(), hslots[s].hc_read.size() * sizeof(float)) ||
                !upload_new(base + 1, hslots[s].mu.data(), hslots[s].mu.size() * sizeof(float)) ||
                !upload_new(base + 2, hslots[s].w_query_out.data(), hslots[s].w_query_out.size()) ||
                !upload_new(base + 3, hslots[s].w_value_in.data(), hslots[s].w_value_in.size()) ||
                !upload_new(base + 4, hslots[s].stream_scale.data(), hslots[s].stream_scale.size() * sizeof(float))) {
                cleanup_new();
                return RAD_E_DEVICE;
            }
            if (!alloc_buf(rk.device_id, kRadNpackMaxRings * sizeof(RadNpackRingSlotDesc),
                           &rk.ring_descs[s], err) ||
                !zero_buf(rk.ring_descs[s])) {
                cleanup_new();
                return RAD_E_DEVICE;
            }
        }
    }

    /* Commit loaded socket metadata and rank allocations. */
    socket_file_.close();
    if (socket_file_.open(nsock_path, NpackKind::Nsk1, /*verify_sha256=*/false,
                          /*check_finite=*/false, err) != RAD_OK) {
        cleanup_new();
        return RAD_E_FORMAT;
    }
    socket_loaded_      = true;
    cast_layers_locked_ = false;
    socket_path_        = nsock_path;
    socket_sha256_hex_  = f.sha256_hex();
    model_arch_id_      = m.model_arch_id;
    d_core_        = static_cast<uint32_t>(m.d_core);
    d_ring_        = static_cast<uint32_t>(m.d_ring);
    n_hc_          = static_cast<uint32_t>(m.n_hc);
    n_slots_       = static_cast<uint32_t>(m.n_slots);
    max_seqs_      = max_seqs;
    socket_f32_    = want_f32 ? 1u : 0u;
    norm_cap_rho_  = (m.norm_cap_rho > 0.0) ? static_cast<float>(m.norm_cap_rho) : 0.15f;
    bus_norm_cap_  = 0.0f;
    slot_layers_   = m.slot_layer_ids;
    ranks_         = std::move(new_ranks);
    card_last_seq_id_.assign(max_seqs_, 0ull);
    default_mode_  = NpackDefaultMode::Off;
    default_names_.clear();
    std::memset(bit_mounted_gen_, 0, sizeof(bit_mounted_gen_));
    __atomic_store_n(&n_rings_active_val_, 0u, __ATOMIC_RELEASE);
    __atomic_store_n(&step_has_active_val_, 0u, __ATOMIC_RELEASE);
    default_req_mask_.store(0u, std::memory_order_release);
    __atomic_fetch_add(&generation_val_, 1ull, __ATOMIC_ACQ_REL);

    init_views_locked();
    for (size_t ri = 0; ri < ranks_.size(); ++ri) {
        if (ranks_[ri].build_slot < 0) continue;
        if (!npack_register_runtime_view(ranks_[ri].build_slot, &ranks_[ri].view)) {
            /* Fail closed: roll back all slots and allocations so TP ranks never diverge! */
            for (size_t rj = 0; rj < ri; ++rj) {
                if (ranks_[rj].build_slot >= 0) {
                    npack_unregister_runtime_view(ranks_[rj].build_slot);
                    ranks_[rj].build_slot = -1;
                }
            }
            for (auto& rk : ranks_) {
                rk.build_slot = -1;
                for (auto& b : rk.socket_bufs) free_buf(&b);
                for (auto& b : rk.ring_descs)  free_buf(&b);
                free_buf(&rk.seq_active);
            }
            ranks_.clear();
            card_last_seq_id_.clear();
            socket_file_.close();
            socket_loaded_ = false;
            if (err) *err = "failed to uniquely register npack build_slot for rank " + std::to_string(ri);
            return RAD_E_INVAL;
        }
    }
    return RAD_OK;
}

/* ================================================================== Ring mount / unmount */

int NpackRuntime::mount_ring(const std::string& name,
                             const std::string& npack_path,
                             float ring_weight,
                             std::string* err) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!socket_loaded_) {
        if (err) *err = "cannot mount ring before an .nsock socket is loaded";
        return RAD_E_STATE;
    }
    if (!npack_ring_name_ok(name)) {
        if (err) *err = "invalid ring name '" + name +
                        "' (use 1..63 ASCII [a-zA-Z0-9._-], not a reserved keyword)";
        return RAD_E_INVAL;
    }
    if (!std::isfinite(ring_weight) || ring_weight <= 0.0f || ring_weight > 16.0f) {
        if (err) *err = "ring_weight must be finite in (0, 16]";
        return RAD_E_INVAL;
    }

    NpackFile pk;
    const int rc_open = pk.open(npack_path, NpackKind::Npk1, /*verify_sha256=*/true,
                                /*check_finite=*/true, err);
    if (rc_open != RAD_OK) return rc_open;

    const int rc_cmp = npack_validate_socket_compat(pk, socket_file_, model_arch_id_, err);
    if (rc_cmp != RAD_OK) return rc_cmp;

    /* Find existing bit with same name or first free bit in [0..15]. */
    int target_bit = -1;
    for (uint32_t i = 0; i < kRadNpackMaxRings; ++i) {
        if (rings_[i].occupied && rings_[i].name == name) {
            target_bit = static_cast<int>(i);
            break;
        }
    }
    if (target_bit < 0) {
        for (uint32_t i = 0; i < kRadNpackMaxRings; ++i) {
            if (!rings_[i].occupied) {
                target_bit = static_cast<int>(i);
                break;
            }
        }
    }
    if (target_bit < 0) {
        if (err) *err = "maximum of 16 rings already mounted";
        return RAD_E_FULL;
    }

    const uint32_t fl = pk.flags();
    const bool has_engram = (fl & NPK_FLAG_HAS_ENGRAM) != 0u;
    const bool has_kvmem  = (fl & NPK_FLAG_HAS_KVMEM)  != 0u;
    const bool has_cast   = (fl & NPK_FLAG_HAS_CAST_GATE) != 0u;
    const bool has_fg     = (fl & NPK_FLAG_FLOW_GATE) != 0u;

    /* Determine ring weight dtype (BF16 default; F32 if tensors are F32). */
    bool ring_f32 = false;
    if (has_engram) {
        if (const NpackTensorView* tv = pk.find("engram.active_table")) {
            ring_f32 = (tv->dtype == NPK_DTYPE_F32);
        }
    } else if (has_kvmem) {
        if (const NpackTensorView* tv = pk.find("kvmem.s0.keys")) {
            ring_f32 = (tv->dtype == NPK_DTYPE_F32);
        }
    }

    MountedRing nr{};
    nr.occupied     = true;
    nr.name         = name;
    nr.path         = npack_path;
    nr.sha256_hex   = pk.sha256_hex();
    nr.ring_weight  = ring_weight;
    nr.has_engram   = has_engram;
    nr.has_kvmem    = has_kvmem;
    nr.has_cast     = has_cast;
    nr.has_flowgate = has_fg;

    /* Parse optional FlowGate policy from manifest. */
    if (has_fg) {
        NpackFlowGateConfig fg_cfg{};
        if (const auto it = pk.manifest().find("flow_gate"); it != pk.manifest().end() && it->is_object()) {
            (void)npack_flowgate_config_from_json(*it, &fg_cfg);
        }
        nr.flow_gate.set_config(fg_cfg);
    }

    /* Validate & extract CAST gate if present. */
    if (has_cast) {
        const NpackManifestInfo& pm = pk.meta();
        const int32_t gl = pm.cast_gate_layer;
        if (gl < 0) {
            if (err) *err = "NPK1 CAST gate missing valid gate_layer";
            return RAD_E_FORMAT;
        }
        const NpackTensorView* tv_v   = pk.find("cast_gate.v");
        const NpackTensorView* tv_mu  = pk.find("cast_gate.mu");
        const NpackTensorView* tv_tau = pk.find("cast_gate.tau");
        if (!tv_v || !tv_mu || tv_v->ndim != tv_mu->ndim || tv_v->numel() != tv_mu->numel()) {
            if (err) *err = "NPK1 missing or mismatched cast_gate.v / cast_gate.mu";
            return RAD_E_FORMAT;
        }
        const uint64_t k_proto = (tv_v->ndim == 2) ? tv_v->shape[0] : 1u;
        const uint64_t dg      = (tv_v->ndim == 2) ? tv_v->shape[1] : tv_v->shape[0];
        if (k_proto == 0u || k_proto > kRadNpackMaxCastPrototypes) {
            if (err) *err = "NPK1 cast_gate prototype count K must be in [1..8]";
            return RAD_E_FORMAT;
        }
        if (dg != d_core_ && dg != static_cast<uint64_t>(n_hc_) * d_core_) {
            if (err) *err = "NPK1 cast_gate dim must equal d_core or n_hc * d_core";
            return RAD_E_FORMAT;
        }
        if (!pk.read_f32(*tv_v, &nr.cast_v_host, err) ||
            !pk.read_f32(*tv_mu, &nr.cast_mu_host, err)) {
            return RAD_E_FORMAT;
        }
        if (tv_tau) {
            if (!pk.read_f32(*tv_tau, &nr.cast_taus_host, err) ||
                nr.cast_taus_host.size() != k_proto) {
                if (err && err->empty()) *err = "NPK1 cast_gate.tau length mismatch";
                return RAD_E_FORMAT;
            }
            for (float tk : nr.cast_taus_host) {
                if (!std::isfinite(tk)) {
                    if (err) *err = "NPK1 cast_gate.tau contains non-finite value";
                    return RAD_E_FORMAT;
                }
            }
        } else {
            nr.cast_taus_host.assign(static_cast<size_t>(k_proto),
                                     static_cast<float>(pm.cast_tau_gate));
        }
        nr.cast_layer   = gl;
        nr.cast_d_gate  = static_cast<uint32_t>(dg);
        nr.cast_n_proto = static_cast<uint32_t>(k_proto);
        nr.cast_tau     = nr.cast_taus_host.front();
    }

    /* Extract shared Engram host buffers once. */
    uint32_t eng_ht_cap   = 0u;
    uint32_t eng_n_active = 0u;
    uint32_t eng_d_e      = 0u;
    uint32_t eng_max_hits = kRadNpackMaxHits;
    const NpackTensorView* tv_ht_keys   = nullptr;
    const NpackTensorView* tv_ht_slots  = nullptr;
    const NpackTensorView* tv_inv_freq  = nullptr;
    std::vector<uint8_t>   eng_active_bytes;
    struct HostEngSlot {
        std::vector<uint8_t> wk, wv;
        std::vector<float>   params;
    };
    std::vector<HostEngSlot> eng_slots(n_slots_);

    if (has_engram) {
        tv_ht_keys  = pk.find("engram.ht_keys");
        tv_ht_slots = pk.find("engram.ht_slots");
        tv_inv_freq = pk.find("engram.inv_freq_scale");
        const NpackTensorView* tv_act = pk.find("engram.active_table");
        if (!tv_ht_keys || !tv_ht_slots || !tv_act || tv_act->ndim != 2 ||
            tv_ht_keys->dtype != NPK_DTYPE_U64 || tv_ht_slots->dtype != NPK_DTYPE_I32 ||
            tv_ht_keys->numel() != tv_ht_slots->numel()) {
            if (err) *err = "NPK1 malformed engram hash table or active_table";
            return RAD_E_FORMAT;
        }
        eng_ht_cap   = static_cast<uint32_t>(tv_ht_keys->numel());
        eng_n_active = static_cast<uint32_t>(tv_act->shape[0]);
        eng_d_e      = static_cast<uint32_t>(tv_act->shape[1]);
        if (const auto it_e = pk.manifest().find("engram"); it_e != pk.manifest().end() && it_e->is_object()) {
            if (const auto it_v = it_e->find("vocab"); it_v != it_e->end() && it_v->is_object()) {
                if (const auto it_mh = it_v->find("max_hits_per_token");
                    it_mh != it_v->end() && it_mh->is_number_integer()) {
                    const int64_t mh = it_mh->get<int64_t>();
                    if (mh >= 1 && mh <= (int64_t)kRadNpackMaxHits) eng_max_hits = (uint32_t)mh;
                }
            }
        }
        if (!tensor_to_weight_bytes(pk, "engram.active_table",
                                    static_cast<size_t>(eng_n_active) * eng_d_e,
                                    ring_f32, &eng_active_bytes, err)) {
            return RAD_E_FORMAT;
        }
        for (uint32_t s = 0; s < n_slots_; ++s) {
            const std::string pfx = "engram.s" + std::to_string(s) + ".";
            if (!tensor_to_weight_bytes(pk, pfx + "w_k_bus",
                                        static_cast<size_t>(d_ring_) * eng_d_e,
                                        ring_f32, &eng_slots[s].wk, err) ||
                !tensor_to_weight_bytes(pk, pfx + "w_v_bus",
                                        static_cast<size_t>(d_ring_) * eng_d_e,
                                        ring_f32, &eng_slots[s].wv, err) ||
                !tensor_to_f32(pk, pfx + "params", 4u, &eng_slots[s].params, err)) {
                return RAD_E_FORMAT;
            }
        }
    }

    /* Extract KVMem host buffers once. */
    uint32_t kv_num_slots = 0u;
    struct HostKvSlot {
        std::vector<uint8_t> keys, values;
        std::vector<float>   params;
    };
    std::vector<HostKvSlot> kv_slots(n_slots_);
    if (has_kvmem) {
        const NpackTensorView* tv_k0 = pk.find("kvmem.s0.keys");
        if (!tv_k0 || tv_k0->ndim != 2 || tv_k0->shape[1] != d_ring_) {
            if (err) *err = "NPK1 malformed kvmem.s0.keys";
            return RAD_E_FORMAT;
        }
        kv_num_slots = static_cast<uint32_t>(tv_k0->shape[0]);
        for (uint32_t s = 0; s < n_slots_; ++s) {
            const std::string pfx = "kvmem.s" + std::to_string(s) + ".";
            if (!tensor_to_weight_bytes(pk, pfx + "keys",
                                        static_cast<size_t>(kv_num_slots) * d_ring_,
                                        ring_f32, &kv_slots[s].keys, err) ||
                !tensor_to_weight_bytes(pk, pfx + "values",
                                        static_cast<size_t>(kv_num_slots) * d_ring_,
                                        ring_f32, &kv_slots[s].values, err) ||
                !tensor_to_f32(pk, pfx + "params", 4u, &kv_slots[s].params, err)) {
                return RAD_E_FORMAT;
            }
        }
    }

    /* Upload ring tensors to every rank & populate per-rank RadNpackRingSlotDesc. */
    nr.rank_bufs.resize(ranks_.size());
    nr.rank_descs.resize(ranks_.size());
    for (size_t ri = 0; ri < ranks_.size(); ++ri) {
        const int dev = ranks_[ri].device_id;
        auto& rbufs = nr.rank_bufs[ri];
        auto& rdescs = nr.rank_descs[ri];
        rdescs.assign(n_slots_, RadNpackRingSlotDesc{});

        auto push_upload = [&](const void* src, size_t bytes, uint64_t* out_addr) -> bool {
            DevBuf b{};
            if (!alloc_buf(dev, bytes, &b, err) || !upload_buf(b, src, bytes)) {
                free_buf(&b);
                return false;
            }
            *out_addr = reinterpret_cast<uint64_t>(b.ptr);
            rbufs.push_back(b);
            return true;
        };

        uint64_t a_ht_keys = 0, a_ht_slots = 0, a_active = 0, a_inv_freq = 0;
        if (has_engram) {
            if (!push_upload(tv_ht_keys->data, tv_ht_keys->byte_size, &a_ht_keys) ||
                !push_upload(tv_ht_slots->data, tv_ht_slots->byte_size, &a_ht_slots) ||
                !push_upload(eng_active_bytes.data(), eng_active_bytes.size(), &a_active)) {
                free_ring_locked(&nr);
                return RAD_E_DEVICE;
            }
            if (tv_inv_freq && tv_inv_freq->dtype == NPK_DTYPE_F32 &&
                tv_inv_freq->numel() == static_cast<uint64_t>(eng_n_active) + 1u) {
                if (!push_upload(tv_inv_freq->data, tv_inv_freq->byte_size, &a_inv_freq)) {
                    free_ring_locked(&nr);
                    return RAD_E_DEVICE;
                }
            }
        }

        for (uint32_t s = 0; s < n_slots_; ++s) {
            RadNpackRingSlotDesc& d = rdescs[s];
            d.flags       = (has_engram ? kRadNpackRingHasEngram : 0u) |
                            (has_kvmem  ? kRadNpackRingHasKvmem  : 0u) |
                            (ring_f32   ? kRadNpackRingWeightsF32 : 0u);
            d.ring_weight = ring_weight;

            if (has_engram) {
                uint64_t a_wk = 0, a_wv = 0;
                if (!push_upload(eng_slots[s].wk.data(), eng_slots[s].wk.size(), &a_wk) ||
                    !push_upload(eng_slots[s].wv.data(), eng_slots[s].wv.size(), &a_wv)) {
                    free_ring_locked(&nr);
                    return RAD_E_DEVICE;
                }
                d.eng_ht_keys      = a_ht_keys;
                d.eng_ht_slots     = a_ht_slots;
                d.eng_active_table = a_active;
                d.eng_inv_freq     = a_inv_freq;
                d.eng_w_k_bus      = a_wk;
                d.eng_w_v_bus      = a_wv;
                d.eng_ht_cap       = eng_ht_cap;
                d.eng_n_active     = eng_n_active;
                d.eng_d_e          = eng_d_e;
                d.eng_max_hits     = eng_max_hits;
                d.eng_s_gate       = std::clamp(eng_slots[s].params[0], 1.0f, 32.0f);
                d.eng_b_gate       = eng_slots[s].params[1];
                d.eng_eps          = std::clamp(eng_slots[s].params[2], 0.0f, 0.999f);
            }
            if (has_kvmem) {
                uint64_t a_kk = 0, a_kv = 0;
                if (!push_upload(kv_slots[s].keys.data(), kv_slots[s].keys.size(), &a_kk) ||
                    !push_upload(kv_slots[s].values.data(), kv_slots[s].values.size(), &a_kv)) {
                    free_ring_locked(&nr);
                    return RAD_E_DEVICE;
                }
                d.kv_keys           = a_kk;
                d.kv_values         = a_kv;
                d.kv_num_slots      = kv_num_slots;
                d.kv_eff_null_logit = kv_slots[s].params[0];
                d.kv_eff_scale      = kv_slots[s].params[1];
                d.kv_eps            = std::clamp(kv_slots[s].params[2], 0.0f, 0.999f);
            }
        }
    }

    /* Ensure fixed-address CAST layer tables exist for nr.cast_layer if has_cast. */
    bool added_cast_layer = false;
    if (has_cast) {
        bool found = false;
        for (const auto& cl : ranks_[0].cast_layers) {
            if (cl.layer_idx == nr.cast_layer) {
                if (cl.d_gate != nr.cast_d_gate) {
                    free_ring_locked(&nr);
                    if (err) *err = "conflicting CAST gate dim on same layer";
                    return RAD_E_FORMAT;
                }
                found = true;
                break;
            }
        }
        /* Enforce per-layer prototype capacity (<= kRadNpackMaxCastGates) before mutating state. */
        uint32_t layer_gates_after = nr.cast_n_proto;
        for (uint32_t b = 0; b < kRadNpackMaxRings; ++b) {
            if (b == target_bit || !rings_[b].occupied || !rings_[b].has_cast ||
                rings_[b].cast_layer != nr.cast_layer) {
                continue;
            }
            layer_gates_after += rings_[b].cast_n_proto;
        }
        if (layer_gates_after > kRadNpackMaxCastGates) {
            free_ring_locked(&nr);
            if (err) {
                *err = "exceeded kRadNpackMaxCastGates (" + std::to_string(kRadNpackMaxCastGates) +
                       ") total CAST gate prototypes on layer " + std::to_string(nr.cast_layer);
            }
            return RAD_E_FULL;
        }
        if (!found) {
            if (cast_layers_locked_) {
                free_ring_locked(&nr);
                if (err) {
                    *err = "hot-mounted ring '" + name + "' requires a CAST gate on layer " +
                           std::to_string(nr.cast_layer) +
                           " which was not declared at model startup; mount a ring using that "
                           "CAST layer at startup";
                }
                return RAD_E_UNSUPPORTED;
            }
            if (ranks_[0].cast_layers.size() >= RAD_NPACK_MAX_CAST_LAYERS) {
                free_ring_locked(&nr);
                if (err) *err = "exceeded RAD_NPACK_MAX_CAST_LAYERS distinct CAST gate layers";
                return RAD_E_FULL;
            }
            const size_t vec_bytes =
                static_cast<size_t>(kRadNpackMaxCastGates) * nr.cast_d_gate * sizeof(float);
            const size_t prm_bytes =
                static_cast<size_t>(kRadNpackMaxCastGates) * sizeof(RadNpackCastGateParam);
            for (size_t ri = 0; ri < ranks_.size(); ++ri) {
                RankSocketAlloc::CastLayerAlloc cl{};
                cl.layer_idx = nr.cast_layer;
                cl.d_gate    = nr.cast_d_gate;
                if (!alloc_buf(ranks_[ri].device_id, vec_bytes, &cl.v_gate, err) ||
                    !alloc_buf(ranks_[ri].device_id, vec_bytes, &cl.mu_gate, err) ||
                    !alloc_buf(ranks_[ri].device_id, prm_bytes, &cl.gate_params, err) ||
                    !zero_buf(cl.v_gate) || !zero_buf(cl.mu_gate) || !zero_buf(cl.gate_params)) {
                    free_buf(&cl.v_gate);
                    free_buf(&cl.mu_gate);
                    free_buf(&cl.gate_params);
                    for (size_t rj = 0; rj < ri; ++rj) {
                        auto& prev = ranks_[rj].cast_layers.back();
                        free_buf(&prev.v_gate);
                        free_buf(&prev.mu_gate);
                        free_buf(&prev.gate_params);
                        ranks_[rj].cast_layers.pop_back();
                    }
                    free_ring_locked(&nr);
                    return RAD_E_DEVICE;
                }
                if (cl.d_gate == d_core_) {
                    for (uint32_t s = 0; s < n_slots_; ++s) {
                        if (slot_layers_[s] == cl.layer_idx) {
                            cl.hc_read = ranks_[ri].socket_bufs[s * 5u + 0u].ptr;
                            break;
                        }
                    }
                }
                ranks_[ri].cast_layers.push_back(cl);
            }
            added_cast_layer = true;
        }
    }

    /* Replace old ring at target_bit and sync fixed-address device descriptor tables. */
    MountedRing old_ring = std::move(rings_[target_bit]);
    rings_[target_bit] = std::move(nr);

    const int rc_sync = sync_rank_tables_locked(err);
    if (rc_sync != RAD_OK) {
        free_ring_locked(&rings_[target_bit]);
        rings_[target_bit] = std::move(old_ring);
        if (added_cast_layer) {
            for (auto& rk : ranks_) {
                auto& back = rk.cast_layers.back();
                free_buf(&back.v_gate);
                free_buf(&back.mu_gate);
                free_buf(&back.gate_params);
                rk.cast_layers.pop_back();
            }
        }
        (void)sync_rank_tables_locked(nullptr);
        return rc_sync;
    }

    publish_cast_layers_locked();
    bit_mounted_gen_[target_bit] = __atomic_load_n(&generation_val_, __ATOMIC_ACQUIRE);
    if (old_ring.occupied) {
        quiesce_devices_locked();
        free_ring_locked(&old_ring);
    }
    return RAD_OK;
}

bool NpackRuntime::unmount_ring(const std::string& name) {
    std::lock_guard<std::mutex> lk(mu_);
    for (uint32_t i = 0; i < kRadNpackMaxRings; ++i) {
        if (rings_[i].occupied && rings_[i].name == name) {
            MountedRing old_r = std::move(rings_[i]);
            rings_[i] = MountedRing{};
            if (sync_rank_tables_locked(nullptr) != RAD_OK) {
                rings_[i] = std::move(old_r);
                (void)sync_rank_tables_locked(nullptr);
                return false;
            }
            bit_mounted_gen_[i] = __atomic_load_n(&generation_val_, __ATOMIC_ACQUIRE);
            quiesce_devices_locked();
            free_ring_locked(&old_r);
            return true;
        }
    }
    return false;
}

void NpackRuntime::unmount_all_rings() {
    std::lock_guard<std::mutex> lk(mu_);
    std::array<MountedRing, kRadNpackMaxRings> saved;
    bool any = false;
    for (uint32_t i = 0; i < kRadNpackMaxRings; ++i) {
        if (rings_[i].occupied) {
            saved[i] = std::move(rings_[i]);
            rings_[i] = MountedRing{};
            any = true;
        }
    }
    if (!any) return;
    if (sync_rank_tables_locked(nullptr) != RAD_OK) {
        for (uint32_t i = 0; i < kRadNpackMaxRings; ++i) {
            if (saved[i].occupied) rings_[i] = std::move(saved[i]);
        }
        (void)sync_rank_tables_locked(nullptr);
        return;
    }
    const uint64_t gen_now = __atomic_load_n(&generation_val_, __ATOMIC_ACQUIRE);
    for (uint32_t i = 0; i < kRadNpackMaxRings; ++i) {
        if (saved[i].occupied) bit_mounted_gen_[i] = gen_now;
    }
    quiesce_devices_locked();
    for (uint32_t i = 0; i < kRadNpackMaxRings; ++i) {
        if (saved[i].occupied) free_ring_locked(&saved[i]);
    }
}

int NpackRuntime::sync_rank_tables_locked(std::string* err) {
    uint32_t count_active = 0u;
    for (uint32_t i = 0; i < kRadNpackMaxRings; ++i) {
        if (rings_[i].occupied) ++count_active;
    }

    for (size_t ri = 0; ri < ranks_.size(); ++ri) {
        auto& rk = ranks_[ri];
        for (uint32_t s = 0; s < n_slots_; ++s) {
            std::array<RadNpackRingSlotDesc, kRadNpackMaxRings> host_descs{};
            for (uint32_t b = 0; b < kRadNpackMaxRings; ++b) {
                if (rings_[b].occupied) {
                    host_descs[b] = rings_[b].rank_descs[ri][s];
                }
            }
            if (!upload_buf(rk.ring_descs[s], host_descs.data(),
                            host_descs.size() * sizeof(RadNpackRingSlotDesc))) {
                if (err) *err = "failed to upload ring_descs to rank " + std::to_string(ri);
                return RAD_E_DEVICE;
            }
        }
        for (auto& cl : rk.cast_layers) {
            std::vector<float> v_all(static_cast<size_t>(kRadNpackMaxCastGates) * cl.d_gate, 0.0f);
            std::vector<float> mu_all(static_cast<size_t>(kRadNpackMaxCastGates) * cl.d_gate, 0.0f);
            std::array<RadNpackCastGateParam, kRadNpackMaxCastGates> prms{};
            for (uint32_t g = 0; g < kRadNpackMaxCastGates; ++g) {
                prms[g].ring_bit = 0xFFFFFFFFu;
                prms[g].tau_gate = 0.0f;
                prms[g].flags    = 0u;
                prms[g].reserved = 0u;
            }
            uint32_t g_idx = 0u;
            for (uint32_t b = 0; b < kRadNpackMaxRings; ++b) {
                if (!rings_[b].occupied || !rings_[b].has_cast ||
                    rings_[b].cast_layer != cl.layer_idx) {
                    continue;
                }
                const uint32_t kp = rings_[b].cast_n_proto;
                for (uint32_t k = 0; k < kp && g_idx < kRadNpackMaxCastGates; ++k) {
                    const size_t dst_off = static_cast<size_t>(g_idx) * cl.d_gate;
                    const size_t src_off = static_cast<size_t>(k) * cl.d_gate;
                    std::memcpy(v_all.data() + dst_off, rings_[b].cast_v_host.data() + src_off,
                                cl.d_gate * sizeof(float));
                    std::memcpy(mu_all.data() + dst_off, rings_[b].cast_mu_host.data() + src_off,
                                cl.d_gate * sizeof(float));
                    prms[g_idx].tau_gate = (k < rings_[b].cast_taus_host.size())
                                               ? rings_[b].cast_taus_host[k]
                                               : rings_[b].cast_tau;
                    prms[g_idx].ring_bit = b;
                    prms[g_idx].flags    = 0u;
                    prms[g_idx].reserved = 0u;
                    ++g_idx;
                }
            }
            if (!upload_buf(cl.v_gate, v_all.data(), v_all.size() * sizeof(float)) ||
                !upload_buf(cl.mu_gate, mu_all.data(), mu_all.size() * sizeof(float)) ||
                !upload_buf(cl.gate_params, prms.data(),
                            prms.size() * sizeof(RadNpackCastGateParam))) {
                if (err) *err = "failed to upload CAST gate tables to rank " + std::to_string(ri);
                return RAD_E_DEVICE;
            }
        }
    }

    __atomic_store_n(&n_rings_active_val_, count_active, __ATOMIC_RELEASE);
    recompute_default_mask_locked();
    __atomic_fetch_add(&generation_val_, 1ull, __ATOMIC_ACQ_REL);
    return RAD_OK;
}

void NpackRuntime::lock_declared_cast_layers() {
    std::lock_guard<std::mutex> lk(mu_);
    cast_layers_locked_ = true;
}

void NpackRuntime::recompute_default_mask_locked() {
    uint32_t mask = 0u;
    if (default_mode_ == NpackDefaultMode::AutoAll) {
        for (uint32_t i = 0; i < kRadNpackMaxRings; ++i) {
            if (rings_[i].occupied) mask |= (1u << i);
        }
    } else if (default_mode_ == NpackDefaultMode::Named) {
        for (const std::string& nm : default_names_) {
            for (uint32_t i = 0; i < kRadNpackMaxRings; ++i) {
                if (rings_[i].occupied && rings_[i].name == nm) {
                    mask |= (1u << i);
                    break;
                }
            }
        }
    }
    default_req_mask_.store(mask, std::memory_order_release);
}

int NpackRuntime::set_default_mode(NpackDefaultMode mode,
                                   const std::vector<std::string>& names,
                                   std::string* err) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!socket_loaded_) {
        if (err) *err = "no npack socket loaded";
        return RAD_E_STATE;
    }
    if (mode == NpackDefaultMode::Named) {
        for (const std::string& nm : names) {
            bool found = false;
            for (uint32_t i = 0; i < kRadNpackMaxRings; ++i) {
                if (rings_[i].occupied && rings_[i].name == nm) { found = true; break; }
            }
            if (!found) {
                if (err) *err = "unknown npack ring '" + nm + "' in default list";
                return RAD_E_NOTFOUND;
            }
        }
        default_names_ = names;
    } else {
        default_names_.clear();
    }
    default_mode_ = mode;
    recompute_default_mask_locked();
    return RAD_OK;
}

NpackDefaultMode NpackRuntime::default_mode() const {
    std::lock_guard<std::mutex> lk(mu_);
    return default_mode_;
}

std::string NpackRuntime::default_mode_str() const {
    std::lock_guard<std::mutex> lk(mu_);
    if (default_mode_ == NpackDefaultMode::AutoAll) return "auto";
    if (default_mode_ == NpackDefaultMode::Named) {
        std::string s;
        for (const std::string& nm : default_names_) {
            if (!s.empty()) s.push_back(',');
            s += nm;
        }
        return s.empty() ? std::string("off") : s;
    }
    return "off";
}

uint64_t NpackRuntime::salt_for_mask_locked(uint32_t req_mask) const {
    if (!socket_loaded_ || req_mask == 0u) return 0ull;
    uint64_t h = 14695981039346656037ULL ^ 0x4E5041434B563101ULL;
    auto mix_bytes = [&](const void* p, size_t n) {
        const auto* b = static_cast<const uint8_t*>(p);
        for (size_t i = 0; i < n; ++i) {
            h ^= static_cast<uint64_t>(b[i]);
            h *= 1099511628211ULL;
        }
    };
    mix_bytes(socket_sha256_hex_.data(), socket_sha256_hex_.size());
    bool any = false;
    for (uint32_t b = 0; b < kRadNpackMaxRings; ++b) {
        if ((req_mask & (1u << b)) == 0u || !rings_[b].occupied) continue;
        any = true;
        mix_bytes(&b, sizeof(b));
        mix_bytes(rings_[b].sha256_hex.data(), rings_[b].sha256_hex.size());
        uint32_t wbits = 0u;
        std::memcpy(&wbits, &rings_[b].ring_weight, sizeof(wbits));
        mix_bytes(&wbits, sizeof(wbits));
    }
    if (!any) return 0ull;
    h ^= h >> 30; h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 27; h *= 0x94d049bb133111ebULL;
    h ^= h >> 31;
    return h ? h : 1ull;
}

uint64_t NpackRuntime::salt_for_mask(uint32_t req_mask) const {
    std::lock_guard<std::mutex> lk(mu_);
    return salt_for_mask_locked(req_mask);
}

int NpackRuntime::resolve_request(int mode,
                                  const std::vector<std::string>& names,
                                  const std::string& project_hint,
                                  uint32_t* out_mask,
                                  uint64_t* out_salt,
                                  std::string* err,
                                  uint64_t* out_gen) const {
    if (out_mask) *out_mask = 0u;
    if (out_salt) *out_salt = 0ull;
    if (out_gen)  *out_gen  = 0ull;
    if (mode == 0) return RAD_OK;

    std::lock_guard<std::mutex> lk(mu_);
    if (!socket_loaded_) {
        if (mode > 0) {
            if (err) *err = "this deployment has no npack socket loaded (--npack-socket)";
            return RAD_E_INVAL;
        }
        return RAD_OK;
    }

    uint32_t mask = 0u;
    if (mode < 0) {
        mask = default_req_mask_.load(std::memory_order_acquire);
        /* Soft project hint (X-Radiance-Project): if caller did not explicitly choose npack(s),
         * activate a mounted ring matching the project name without failing on unknown hints. */
        if (!project_hint.empty()) {
            for (uint32_t i = 0; i < kRadNpackMaxRings; ++i) {
                if (rings_[i].occupied && rings_[i].name == project_hint) {
                    mask |= (1u << i);
                    break;
                }
            }
        }
    } else if (mode == 1) {
        for (uint32_t i = 0; i < kRadNpackMaxRings; ++i) {
            if (rings_[i].occupied) mask |= (1u << i);
        }
    } else {
        for (const std::string& nm : names) {
            bool matched = false;
            for (uint32_t i = 0; i < kRadNpackMaxRings; ++i) {
                if (rings_[i].occupied && rings_[i].name == nm) {
                    mask |= (1u << i);
                    matched = true;
                    break;
                }
            }
            if (!matched) {
                if (err) {
                    *err = "unknown npack ring '" + nm + "'; GET /admin/npacks lists mounted rings";
                }
                return RAD_E_NOTFOUND;
            }
        }
    }

    if (out_mask) *out_mask = mask;
    if (out_salt) *out_salt = salt_for_mask_locked(mask);
    if (out_gen)  *out_gen  = mask ? __atomic_load_n(&generation_val_, __ATOMIC_ACQUIRE) : 0ull;
    return RAD_OK;
}

void NpackRuntime::stamp_request_defaults(Request* r) const {
    if (!r || r->npack_req_explicit) return;
    std::lock_guard<std::mutex> lk(mu_);
    r->npack_req_explicit = true;
    if (!socket_loaded_) {
        r->npack_req_mask = 0u;
        r->npack_salt     = 0ull;
        r->npack_gen      = 0ull;
        return;
    }
    uint32_t mounted = 0u;
    for (uint32_t i = 0; i < kRadNpackMaxRings; ++i) {
        if (rings_[i].occupied) mounted |= (1u << i);
    }
    const uint32_t eff = (r->npack_req_mask ? r->npack_req_mask
                                            : default_req_mask_.load(std::memory_order_acquire)) &
                         mounted;
    r->npack_req_mask = eff;
    r->npack_salt     = salt_for_mask_locked(eff);
    r->npack_gen      = eff ? __atomic_load_n(&generation_val_, __ATOMIC_ACQUIRE) : 0ull;
}

std::string NpackRuntime::list_json(bool include_paths) const {
    std::lock_guard<std::mutex> lk(mu_);
    Json o = Json::object();
    o["loaded"]         = socket_loaded_;
    o["d_core"]         = d_core_;
    o["d_ring"]         = d_ring_;
    o["n_hc"]           = n_hc_;
    o["n_slots"]        = n_slots_;
    o["max_seqs"]       = max_seqs_;
    o["max_rings"]      = kRadNpackMaxRings;
    o["generation"]     = __atomic_load_n(&generation_val_, __ATOMIC_ACQUIRE);
    o["default_mask"]   = default_req_mask_.load(std::memory_order_acquire);
    o["norm_cap_rho"]   = norm_cap_rho_;
    o["bus_norm_cap"]   = bus_norm_cap_;
    if (socket_loaded_) {
        o["socket_sha256"] = socket_sha256_hex_;
        if (include_paths && !socket_path_.empty()) o["socket_path"] = socket_path_;
    }
    if (default_mode_ == NpackDefaultMode::AutoAll) {
        o["default_mode"] = "auto";
    } else if (default_mode_ == NpackDefaultMode::Named) {
        o["default_mode"] = "named";
        o["default_rings"] = default_names_;
    } else {
        o["default_mode"] = "off";
    }
    Json cast_arr = Json::array();
    if (!ranks_.empty()) {
        for (const auto& cl : ranks_[0].cast_layers) cast_arr.push_back(cl.layer_idx);
    }
    o["declared_cast_layers"] = std::move(cast_arr);

    Json rings = Json::array();
    for (uint32_t i = 0; i < kRadNpackMaxRings; ++i) {
        if (!rings_[i].occupied) continue;
        Json r = Json::object();
        r["name"]         = rings_[i].name;
        r["bit"]          = i;
        r["sha256"]       = rings_[i].sha256_hex;
        r["weight"]       = rings_[i].ring_weight;
        r["has_engram"]   = rings_[i].has_engram;
        r["has_kvmem"]    = rings_[i].has_kvmem;
        r["has_cast"]     = rings_[i].has_cast;
        r["has_flowgate"] = rings_[i].has_flowgate;
        if (rings_[i].has_cast) {
            r["cast_layer"]   = rings_[i].cast_layer;
            r["cast_tau"]     = rings_[i].cast_tau;
            r["cast_n_proto"] = rings_[i].cast_n_proto;
        }
        if (include_paths && !rings_[i].path.empty()) r["path"] = rings_[i].path;
        rings.push_back(std::move(r));
    }
    o["rings"] = std::move(rings);
    return o.dump();
}

void NpackRuntime::init_views_locked() {
    for (auto& rk : ranks_) {
        RadNpackRuntimeView& v = rk.view;
        std::memset(&v, 0, sizeof(v));
        v.magic              = RAD_NPACK_RUNTIME_VIEW_MAGIC;
        v.version            = RAD_NPACK_RUNTIME_VIEW_VERSION;
        v.d_core             = d_core_;
        v.d_ring             = d_ring_;
        v.n_hc               = n_hc_;
        v.n_slots            = n_slots_;
        v.max_seqs           = max_seqs_;
        v.max_probes         = kRadNpackMaxProbes;
        v.socket_weights_f32 = socket_f32_;
        v.n_cast_layers      = 0u;
        v.norm_cap_rho       = norm_cap_rho_;
        v.bus_norm_cap       = bus_norm_cap_;
        v.seq_active         = static_cast<uint32_t*>(rk.seq_active.ptr);
        v.n_rings_host       = &n_rings_active_val_;
        v.step_active_host   = &step_has_active_val_;
        v.generation_host    = &generation_val_;

        for (uint32_t s = 0; s < n_slots_; ++s) {
            const size_t base = s * 5u;
            v.slots[s].layer_idx    = slot_layers_[s];
            v.slots[s].hc_read      = rk.socket_bufs[base + 0u].ptr;
            v.slots[s].mu_s         = rk.socket_bufs[base + 1u].ptr;
            v.slots[s].w_query_out  = rk.socket_bufs[base + 2u].ptr;
            v.slots[s].w_value_in   = rk.socket_bufs[base + 3u].ptr;
            v.slots[s].stream_scale = rk.socket_bufs[base + 4u].ptr;
            v.slots[s].ring_descs   = rk.ring_descs[s].ptr;
        }
    }
}

void NpackRuntime::publish_cast_layers_locked() {
    for (auto& rk : ranks_) {
        RadNpackRuntimeView& v = rk.view;
        const uint32_t old_n = __atomic_load_n(&v.n_cast_layers, __ATOMIC_RELAXED);
        const uint32_t new_n = static_cast<uint32_t>(rk.cast_layers.size());
        for (uint32_t ci = old_n; ci < new_n && ci < RAD_NPACK_MAX_CAST_LAYERS; ++ci) {
            const auto& cl = rk.cast_layers[ci];
            v.cast_layers[ci].layer_idx   = cl.layer_idx;
            v.cast_layers[ci].d_gate      = cl.d_gate;
            v.cast_layers[ci].n_gates     = kRadNpackMaxCastGates;
            v.cast_layers[ci].v_gate      = cl.v_gate.ptr;
            v.cast_layers[ci].mu_gate     = cl.mu_gate.ptr;
            v.cast_layers[ci].gate_params = cl.gate_params.ptr;
            v.cast_layers[ci].hc_read     = cl.hc_read;
        }
        __atomic_store_n(&v.n_cast_layers, new_n, __ATOMIC_RELEASE);
    }
}

/* ================================================================== Ring queries */

std::vector<NpackMountedRingInfo> NpackRuntime::list_rings() const {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<NpackMountedRingInfo> out;
    for (uint32_t i = 0; i < kRadNpackMaxRings; ++i) {
        if (!rings_[i].occupied) continue;
        NpackMountedRingInfo info{};
        info.name         = rings_[i].name;
        info.path         = rings_[i].path;
        info.sha256_hex   = rings_[i].sha256_hex;
        info.bit_index    = i;
        info.ring_weight  = rings_[i].ring_weight;
        info.has_engram   = rings_[i].has_engram;
        info.has_kvmem    = rings_[i].has_kvmem;
        info.has_cast     = rings_[i].has_cast;
        info.has_flowgate = rings_[i].has_flowgate;
        info.cast_layer   = rings_[i].cast_layer;
        out.push_back(std::move(info));
    }
    return out;
}

uint32_t NpackRuntime::resolve_ring_mask(const std::vector<std::string>& names,
                                         std::string* unknown_name) const {
    std::lock_guard<std::mutex> lk(mu_);
    uint32_t mask = 0u;
    for (const std::string& nm : names) {
        bool matched = false;
        for (uint32_t i = 0; i < kRadNpackMaxRings; ++i) {
            if (rings_[i].occupied && rings_[i].name == nm) {
                mask |= (1u << i);
                matched = true;
                break;
            }
        }
        if (!matched && unknown_name && unknown_name->empty()) *unknown_name = nm;
    }
    return mask;
}

uint32_t NpackRuntime::all_mounted_mask() const {
    std::lock_guard<std::mutex> lk(mu_);
    uint32_t mask = 0u;
    for (uint32_t i = 0; i < kRadNpackMaxRings; ++i) {
        if (rings_[i].occupied) mask |= (1u << i);
    }
    return mask;
}

uint32_t NpackRuntime::bypass_mask_for(uint32_t req_mask) const {
    std::lock_guard<std::mutex> lk(mu_);
    uint32_t bypass = 0u;
    for (uint32_t i = 0; i < kRadNpackMaxRings; ++i) {
        if ((req_mask & (1u << i)) != 0u && rings_[i].occupied && !rings_[i].has_cast) {
            bypass |= (1u << i);
        }
    }
    return bypass;
}

uint32_t NpackRuntime::flowgate_mask_for(uint32_t req_mask) const {
    std::lock_guard<std::mutex> lk(mu_);
    uint32_t fg = 0u;
    for (uint32_t i = 0; i < kRadNpackMaxRings; ++i) {
        if ((req_mask & (1u << i)) != 0u && rings_[i].occupied && rings_[i].has_flowgate) {
            fg |= (1u << i);
        }
    }
    return fg;
}

void NpackRuntime::reset_seq_slot(uint32_t seq_slot) const {
    std::lock_guard<std::mutex> lk(mu_);
    if (!socket_loaded_ || seq_slot >= max_seqs_) return;
    const uint32_t zero = 0u;
    for (const auto& rk : ranks_) {
        (void)upload_buf(rk.seq_active, &zero, sizeof(uint32_t),
                         static_cast<size_t>(seq_slot) * sizeof(uint32_t));
    }
}

/* ================================================================== Per-step staging (derive.cpp) */

namespace {

/* Build the committed Tier-A FlowGate state at stream position `target_pos` for request `r`
 * without ever mutating speculative tokens. Uses `r`'s prompt + committed output tokens so
 * prefix-cache hits, chunked prefill, and DFlash2 speculative rollbacks are 100% exact. */
RadNpackPrefixStateTierA compute_prefix_state_before(const Request& r,
                                                     int64_t target_pos,
                                                     uint64_t gen,
                                                     uint32_t fg_ring_bit,
                                                     const NpackFlowGate& fg,
                                                     const NpackVocabRawBytes& vocab) {
    RadNpackPrefixStateTierA st{};
    npack_prefix_state_init(&st, fg.config().default_mask);
    if (target_pos <= 0 || vocab.empty()) return st;

    const int64_t n_prompt = static_cast<int64_t>(r.prompt.size());
    const int64_t n_out    = static_cast<int64_t>(r.output.size());
    const int64_t avail    = n_prompt + n_out;
    const int64_t limit    = std::min<int64_t>(target_pos, avail);

    int64_t start_pos = 0;
    if (r.npack_flow_cached_pos > 0 && r.npack_flow_cached_pos <= limit &&
        r.npack_flow_cached_gen == gen && r.npack_flow_cached_ring == fg_ring_bit) {
        st        = r.npack_flow_state;
        start_pos = r.npack_flow_cached_pos;
    }

    for (int64_t p = start_pos; p < limit; ++p) {
        const int32_t tid = (p < n_prompt) ? r.prompt[(size_t)p] : r.output[(size_t)(p - n_prompt)];
        (void)fg.step_token_id(st, tid, static_cast<uint64_t>(p), vocab, &st);
    }

    r.npack_flow_state       = st;
    r.npack_flow_cached_pos  = limit;
    r.npack_flow_cached_gen  = gen;
    r.npack_flow_cached_ring = fg_ring_bit;
    return st;
}

/* Resolve parent state in a sequence's step nodes under BatchBuilder::h_parent contract:
 *   h_parent[k] == -2 : linear chain (parent = node_states[ni - 1])
 *   h_parent[k] == -1 : tree verify anchor root (parent = root_st)
 *   0 <= p_rel < ni   : sequence-local tree parent (parent = node_states[p_rel]) */
inline const RadNpackPrefixStateTierA* resolve_node_parent(
    const RadNpackPrefixStateTierA& root_st,
    const std::vector<RadNpackPrefixStateTierA>& node_states,
    size_t ni, int64_t k, const int32_t* spec_parent) {
    if (ni == 0u) return &root_st;
    if (!spec_parent) return &node_states[ni - 1u];
    const int32_t p_rel = spec_parent[k];
    if (p_rel == -1) return &root_st;
    if (p_rel >= 0 && static_cast<size_t>(p_rel) < ni) return &node_states[(size_t)p_rel];
    return &node_states[ni - 1u];
}

}  /* anonymous namespace */

bool NpackRuntime::has_active_in_plan(const StepPlan& plan) const {
    if (!socket_loaded_ || __atomic_load_n(&n_rings_active_val_, __ATOMIC_ACQUIRE) == 0u) return false;
    const uint32_t def_mask = default_req_mask_.load(std::memory_order_acquire);
    for (const StepEntry& e : plan.e) {
        if (!e.req) continue;
        const uint32_t eff = e.req->npack_req_explicit
                                 ? e.req->npack_req_mask
                                 : (e.req->npack_req_mask ? e.req->npack_req_mask : def_mask);
        if (eff != 0u) return true;
    }
    return false;
}

int NpackRuntime::derive_on_rows(const DeriveInput& in, int32_t* out, int64_t cap,
                                 int64_t* n_out) const {
    const int64_t need = in.n_tok * static_cast<int64_t>(kRadNpackOnRowWords);
    if (need > cap) return RAD_E_FULL;
    *n_out = need;

    if (!in.plan || in.plan->draft_pass != 0 || in.n_tok <= 0) {
        __atomic_store_n(&step_has_active_val_, 0u, __ATOMIC_RELEASE);
        if (need > 0) std::memset(out, 0, static_cast<size_t>(need) * sizeof(int32_t));
        return RAD_OK;
    }

    std::lock_guard<std::mutex> lk(mu_);
    const uint32_t n_act = __atomic_load_n(&n_rings_active_val_, __ATOMIC_ACQUIRE);
    if (!socket_loaded_ || n_act == 0u) {
        __atomic_store_n(&step_has_active_val_, 0u, __ATOMIC_RELEASE);
        if (need > 0) std::memset(out, 0, static_cast<size_t>(need) * sizeof(int32_t));
        return RAD_OK;
    }

    const uint64_t cur_gen = __atomic_load_n(&generation_val_, __ATOMIC_ACQUIRE);
    uint32_t mounted_mask = 0u;
    uint32_t no_cast_mask = 0u;
    uint32_t fg_ring_mask = 0u;
    for (uint32_t b = 0; b < kRadNpackMaxRings; ++b) {
        if (!rings_[b].occupied) continue;
        mounted_mask |= (1u << b);
        if (!rings_[b].has_cast) no_cast_mask |= (1u << b);
        if (rings_[b].has_flowgate) fg_ring_mask |= (1u << b);
    }

    const uint32_t def_mask = default_req_mask_.load(std::memory_order_acquire);
    auto live_req_mask = [&](const Request& req) -> uint32_t {
        const uint32_t raw = req.npack_req_explicit
                                 ? req.npack_req_mask
                                 : (req.npack_req_mask ? req.npack_req_mask : def_mask);
        uint32_t m = raw & mounted_mask;
        if (req.npack_gen != 0ull) {
            for (uint32_t b = 0; b < kRadNpackMaxRings; ++b) {
                if ((m & (1u << b)) != 0u && bit_mounted_gen_[b] > req.npack_gen) {
                    m &= ~(1u << b);
                }
            }
        }
        return m;
    };

    bool any_seq_active = false;
    for (int64_t si = 0; si < in.n_seq; ++si) {
        const StepEntry& e = in.plan->e[(size_t)si];
        if (!e.req || e.card < 0 || static_cast<uint32_t>(e.card) >= max_seqs_) continue;
        if (live_req_mask(*e.req) != 0u) { any_seq_active = true; break; }
    }
    if (!any_seq_active) {
        __atomic_store_n(&step_has_active_val_, 0u, __ATOMIC_RELEASE);
        if (need > 0) std::memset(out, 0, static_cast<size_t>(need) * sizeof(int32_t));
        return RAD_OK;
    }

    __atomic_store_n(&step_has_active_val_, 1u, __ATOMIC_RELEASE);
    std::memset(out, 0, static_cast<size_t>(need) * sizeof(int32_t));
    auto* uout = reinterpret_cast<uint32_t*>(out);

    for (int64_t si = 0; si < in.n_seq; ++si) {
        const StepEntry& e = in.plan->e[(size_t)si];
        const Request* r   = e.req;
        if (!r || e.card < 0 || static_cast<uint32_t>(e.card) >= max_seqs_) continue;

        const uint32_t req_mask = live_req_mask(*r);
        if (req_mask == 0u) continue;
        const uint32_t bypass_mask = (r->npack_bypass_mask | (req_mask & no_cast_mask)) & req_mask;

        const int64_t b   = in.cu_seqlens[si];
        const int64_t end = std::min<int64_t>(in.cu_seqlens[si + 1], in.n_tok);
        if (end <= b) continue;

        const int64_t prompt_len = static_cast<int64_t>(r->prompt.size());
        const uint64_t seq_key = e.seq ? e.seq : (r->id ? r->id : reinterpret_cast<uint64_t>(r));
        const uint32_t card_u  = static_cast<uint32_t>(e.card);
        if (card_u < card_last_seq_id_.size() &&
            (card_last_seq_id_[card_u] != seq_key || (e.is_prefill && e.ctx_len == 0))) {
            card_last_seq_id_[card_u] = seq_key;
            if ((req_mask & ~bypass_mask) != 0u) {
                const uint32_t zero = 0u;
                for (const auto& rk : ranks_) {
                    (void)upload_buf(rk.seq_active, &zero, sizeof(uint32_t),
                                     static_cast<size_t>(card_u) * sizeof(uint32_t));
                }
            }
        }

        const uint32_t req_fg_mask = req_mask & fg_ring_mask;
        uint32_t req_fg_bit = 0u;
        const NpackFlowGate* req_fg = nullptr;
        if (req_fg_mask != 0u) {
            for (uint32_t bit = 0; bit < kRadNpackMaxRings; ++bit) {
                if ((req_fg_mask & (1u << bit)) != 0u) {
                    req_fg_bit = bit;
                    req_fg = &rings_[bit].flow_gate;
                    break;
                }
            }
        }
        const bool need_fg = (req_fg != nullptr) && !vocab_.empty() && in.token_ids != nullptr;

        if (!need_fg) {
            for (int64_t k = b; k < end; ++k) {
                const int64_t pos = in.positions ? in.positions[k] : 0;
                uint8_t phase = kRadNpackPhaseDecode;
                uint32_t row_mask = req_mask;
                if (prompt_len > 0) {
                    if (pos < prompt_len - 1) {
                        phase = kRadNpackPhasePrefill;
                        row_mask &= bypass_mask;
                    } else if (pos == prompt_len - 1) {
                        phase = kRadNpackPhasePrefillLast;
                    }
                }
                uout[(size_t)k * 2u + 0u] = rad_npack_pack_on_w0(
                    static_cast<uint16_t>(row_mask & 0xFFFFu),
                    static_cast<uint16_t>(bypass_mask & 0xFFFFu));
                uout[(size_t)k * 2u + 1u] = rad_npack_pack_on_w1(card_u, phase);
            }
            continue;
        }

        const int64_t first_pos = in.positions ? in.positions[b] : 0;
        const RadNpackPrefixStateTierA root_st =
            compute_prefix_state_before(*r, first_pos, cur_gen, req_fg_bit, *req_fg, vocab_);
        const size_t n_nodes = static_cast<size_t>(end - b);
        std::vector<RadNpackPrefixStateTierA> node_states(n_nodes);

        for (size_t ni = 0; ni < n_nodes; ++ni) {
            const int64_t k   = b + static_cast<int64_t>(ni);
            const int64_t pos = in.positions ? in.positions[k] : (first_pos + (int64_t)ni);
            const RadNpackPrefixStateTierA* parent =
                resolve_node_parent(root_st, node_states, ni, k, in.spec_parent);
            const uint32_t fg_mask = req_fg->step_token_id(
                *parent, in.token_ids[k], static_cast<uint64_t>(std::max<int64_t>(0, pos)),
                vocab_, &node_states[ni]);

            uint32_t row_active = req_mask & ~fg_ring_mask;
            if (req_fg_mask != 0u) {
                if (fg_mask == 1u) {
                    /* Standard single-ring binary FlowGate returns bit 0 (0x1) when open: enable
                     * every requested FlowGate ring bit so stacking ring 0 + ring 1 never drops bit >= 1. */
                    row_active |= req_fg_mask;
                } else if (fg_mask != 0u) {
                    const uint32_t direct = req_fg_mask & fg_mask;
                    row_active |= (direct != 0u) ? direct : ((fg_mask & 1u) ? req_fg_mask : 0u);
                }
            }

            uint8_t phase = kRadNpackPhaseDecode;
            if (prompt_len > 0) {
                if (pos < prompt_len - 1) {
                    phase = kRadNpackPhasePrefill;
                    row_active &= bypass_mask;
                } else if (pos == prompt_len - 1) {
                    phase = kRadNpackPhasePrefillLast;
                }
            }
            uout[(size_t)k * 2u + 0u] = rad_npack_pack_on_w0(
                static_cast<uint16_t>(row_active & 0xFFFFu),
                static_cast<uint16_t>(bypass_mask & 0xFFFFu));
            uout[(size_t)k * 2u + 1u] = rad_npack_pack_on_w1(card_u, phase);
        }
    }
    return RAD_OK;
}

int NpackRuntime::derive_probe_keys(const DeriveInput& in, int32_t* out, int64_t cap,
                                    int64_t* n_out) const {
    const int64_t words_per_tok = static_cast<int64_t>(kRadNpackMaxProbes) * 2;
    const int64_t need = in.n_tok * words_per_tok;
    if (need > cap) return RAD_E_FULL;
    *n_out = need;

    if (!in.plan || in.plan->draft_pass != 0 || in.n_tok <= 0 || !in.token_ids) {
        if (need > 0) std::memset(out, 0, static_cast<size_t>(need) * sizeof(int32_t));
        return RAD_OK;
    }

    std::lock_guard<std::mutex> lk(mu_);
    if (!socket_loaded_ || vocab_.empty() ||
        __atomic_load_n(&n_rings_active_val_, __ATOMIC_ACQUIRE) == 0u) {
        if (need > 0) std::memset(out, 0, static_cast<size_t>(need) * sizeof(int32_t));
        return RAD_OK;
    }

    const uint64_t cur_gen = __atomic_load_n(&generation_val_, __ATOMIC_ACQUIRE);
    uint32_t engram_mask  = 0u;
    uint32_t fg_ring_mask = 0u;
    for (uint32_t b = 0; b < kRadNpackMaxRings; ++b) {
        if (!rings_[b].occupied) continue;
        if (rings_[b].has_engram)   engram_mask  |= (1u << b);
        if (rings_[b].has_flowgate) fg_ring_mask |= (1u << b);
    }
    if (engram_mask == 0u) {
        if (need > 0) std::memset(out, 0, static_cast<size_t>(need) * sizeof(int32_t));
        return RAD_OK;
    }

    const uint32_t def_mask = default_req_mask_.load(std::memory_order_acquire);
    std::memset(out, 0, static_cast<size_t>(need) * sizeof(int32_t));
    auto* u64_out = reinterpret_cast<uint64_t*>(out);
    const NpackFlowGate neutral_fg{};

    for (int64_t si = 0; si < in.n_seq; ++si) {
        const StepEntry& e = in.plan->e[(size_t)si];
        const Request* r   = e.req;
        uint32_t raw_req = !r ? 0u
                              : (r->npack_req_explicit
                                     ? r->npack_req_mask
                                     : (r->npack_req_mask ? r->npack_req_mask : def_mask));
        if (r && r->npack_gen != 0ull) {
            for (uint32_t b = 0; b < kRadNpackMaxRings; ++b) {
                if ((raw_req & (1u << b)) != 0u && bit_mounted_gen_[b] > r->npack_gen) {
                    raw_req &= ~(1u << b);
                }
            }
        }
        if (!r || (raw_req & engram_mask) == 0u) continue;

        const int64_t b   = in.cu_seqlens[si];
        const int64_t end = std::min<int64_t>(in.cu_seqlens[si + 1], in.n_tok);
        if (end <= b) continue;

        const uint32_t req_fg_mask = raw_req & fg_ring_mask;
        uint32_t fg_bit = 0xFFFFFFFFu;
        const NpackFlowGate* fg = &neutral_fg;
        if (req_fg_mask != 0u) {
            for (uint32_t bit = 0; bit < kRadNpackMaxRings; ++bit) {
                if ((req_fg_mask & (1u << bit)) != 0u) {
                    fg_bit = bit;
                    fg = &rings_[bit].flow_gate;
                    break;
                }
            }
        }

        const int64_t first_pos = in.positions ? in.positions[b] : 0;
        const RadNpackPrefixStateTierA root_st =
            compute_prefix_state_before(*r, first_pos, cur_gen, fg_bit, *fg, vocab_);
        const size_t n_nodes = static_cast<size_t>(end - b);
        std::vector<RadNpackPrefixStateTierA> node_states(n_nodes);

        for (size_t ni = 0; ni < n_nodes; ++ni) {
            const int64_t k   = b + static_cast<int64_t>(ni);
            const int64_t pos = in.positions ? in.positions[k] : (first_pos + (int64_t)ni);
            const RadNpackPrefixStateTierA* parent =
                resolve_node_parent(root_st, node_states, ni, k, in.spec_parent);
            uint64_t* row_keys = u64_out + static_cast<size_t>(k) * kRadNpackMaxProbes;
            (void)fg->step_token_id(*parent, in.token_ids[k],
                                    static_cast<uint64_t>(std::max<int64_t>(0, pos)),
                                    vocab_, &node_states[ni],
                                    row_keys, kRadNpackMaxProbes);
        }
    }
    return RAD_OK;
}

}  /* namespace rad */
