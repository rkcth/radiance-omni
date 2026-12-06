/* cvec_softshield.cpp -- Opt-in Cognitive-State On-Policy Soft-Shield + EMA + Hysteresis. */
#include "cvec_softshield.h"
#include "rad_core.h"
#include "rad_internal.h"
#include "rad_plugin.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace rad {

namespace {

inline uint16_t rd_u16_le(const uint8_t* p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

inline uint32_t rd_u32_le(const uint8_t* p) {
    return (uint32_t)p[0] |
           ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

inline int32_t rd_i32_le(const uint8_t* p) {
    const uint32_t u = rd_u32_le(p);
    int32_t v = 0;
    std::memcpy(&v, &u, sizeof(v));
    return v;
}

inline float rd_f32_le(const uint8_t* p) {
    const uint32_t u = rd_u32_le(p);
    float v = 0.0f;
    std::memcpy(&v, &u, sizeof(v));
    return v;
}

inline void set_why(std::string* why, const std::string& msg) {
    if (why) *why = msg;
}

inline float load_elem(const void* row, int32_t dtype, int64_t idx) {
    if (dtype == RAD_F32) {
        float v = 0.0f;
        std::memcpy(&v, static_cast<const uint8_t*>(row) + (size_t)idx * 4u, 4u);
        return v;
    }
    uint16_t bits = 0;
    std::memcpy(&bits, static_cast<const uint8_t*>(row) + (size_t)idx * 2u, 2u);
    return (dtype == RAD_BF16) ? rad_bf16_to_f32(bits) : rad_f16_to_f32(bits);
}

/* Specialized branchless fast path for 4-head single-pass dot + norm.
 * Zero heap allocations; 64-element blocks accumulate norm squared in double (avoiding float
 * overflow above ~1.8e19) and 4-head dots in float folded per block into double. Any NaN/Inf in
 * `h` propagates straight into `ss` and is caught once after the loop. */
template <typename Loader>
bool eval_4head_fused(int32_t d, const float* mu, const float* W, Loader&& load_h,
                      double* out_ss, double out_dot[4]) {
    const float* const w0 = W;
    const float* const w1 = W + (size_t)d;
    const float* const w2 = W + (size_t)d * 2u;
    const float* const w3 = W + (size_t)d * 3u;
    double ss = 0.0;
    double d0 = 0.0, d1 = 0.0, d2 = 0.0, d3 = 0.0;
    constexpr int32_t kBlk = 64;
    float xb[kBlk];
    for (int32_t base = 0; base < d; base += kBlk) {
        const int32_t n = std::min<int32_t>(kBlk, d - base);
        if (mu) {
            const float* m = mu + (size_t)base;
            for (int32_t i = 0; i < n; ++i) xb[i] = load_h(base + i) - m[i];
        } else {
            for (int32_t i = 0; i < n; ++i) xb[i] = load_h(base + i);
        }
        const float* a0 = w0 + (size_t)base;
        const float* a1 = w1 + (size_t)base;
        const float* a2 = w2 + (size_t)base;
        const float* a3 = w3 + (size_t)base;
        double b_ss = 0.0;
        float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
        for (int32_t i = 0; i < n; ++i) {
            const float x = xb[i];
            b_ss += (double)x * (double)x;
            b0   += x * a0[i];
            b1   += x * a1[i];
            b2   += x * a2[i];
            b3   += x * a3[i];
        }
        ss += b_ss;
        d0 += (double)b0;
        d1 += (double)b1;
        d2 += (double)b2;
        d3 += (double)b3;
    }
    if (!std::isfinite(ss) || !std::isfinite(d0) || !std::isfinite(d1) ||
        !std::isfinite(d2) || !std::isfinite(d3))
        return false;
    *out_ss = ss;
    out_dot[0] = d0;
    out_dot[1] = d1;
    out_dot[2] = d2;
    out_dot[3] = d3;
    return true;
}

template <typename Loader>
bool eval_nhead_fused(int32_t d, int32_t n_heads, const float* mu, const float* W,
                      Loader&& load_h, double* out_ss, double out_dot[kSoftShieldMaxHeads]) {
    if (n_heads == 4) {
        return eval_4head_fused(d, mu, W, std::forward<Loader>(load_h), out_ss, out_dot);
    }
    double ss = 0.0;
    for (int32_t c = 0; c < n_heads; ++c) out_dot[c] = 0.0;
    for (int32_t j = 0; j < d; ++j) {
        const float hv = load_h(j);
        const double xc = mu ? ((double)hv - (double)mu[j]) : (double)hv;
        ss += xc * xc;
        for (int32_t c = 0; c < n_heads; ++c) {
            out_dot[c] += xc * (double)W[(size_t)c * (size_t)d + (size_t)j];
        }
    }
    if (!std::isfinite(ss)) return false;
    for (int32_t c = 0; c < n_heads; ++c) {
        if (!std::isfinite(out_dot[c])) return false;
    }
    *out_ss = ss;
    return true;
}

}  /* namespace */

void CognitiveSoftShield::clear() {
    loaded_           = false;
    flags_            = 0;
    d_model_          = 0;
    n_heads_          = 0;
    layer_idx_        = 0;
    shield_head_mask_ = 0;
    comm_head_idx_    = -1;
    eval_stride_      = 1;
    ema_alpha_        = 0.65f;
    hyst_margin_      = 0.12f;
    tau_shield_       = 0.60f;
    tau_low_          = 0.48f;
    combo_weight_     = 0.0f;
    path_.clear();
    bias_.clear();
    head_taus_.clear();
    mu_.clear();
    weights_.clear();
}

int CognitiveSoftShield::load(const std::string& path, std::string* why) {
    clear();
    if (path.empty()) {
        set_why(why, "cognitive softshield: empty file path");
        return RAD_E_INVAL;
    }
    /* Open with O_NONBLOCK | O_CLOEXEC BEFORE fstat so a FIFO / named pipe or blocking device
     * node never stalls startup before S_ISREG rejects it. */
    const int fd = ::open(path.c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0) {
        const int err = errno;
        set_why(why, "cognitive softshield: cannot open '" + path + "'");
        return (err == ENOENT) ? RAD_E_NOTFOUND : RAD_E_INVAL;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        ::close(fd);
        set_why(why, "cognitive softshield: '" + path + "' is not a regular file");
        return RAD_E_INVAL;
    }
    if (st.st_size < (off_t)kSoftShieldHeaderBytes) {
        ::close(fd);
        set_why(why, "cognitive softshield: '" + path + "' is truncated (< 64B header)");
        return RAD_E_INVAL;
    }
    if ((uint64_t)st.st_size > kSoftShieldMaxFileBytes) {
        ::close(fd);
        set_why(why, "cognitive softshield: '" + path + "' exceeds 16 MiB safety limit");
        return RAD_E_INVAL;
    }
    const size_t fsz = (size_t)st.st_size;
    std::vector<uint8_t> buf(fsz);
    size_t got = 0;
    while (got < fsz) {
        const ssize_t nr = ::read(fd, buf.data() + got, fsz - got);
        if (nr < 0) {
            if (errno == EINTR) continue;
            ::close(fd);
            set_why(why, "cognitive softshield: I/O error reading '" + path + "'");
            return RAD_E_INVAL;
        }
        if (nr == 0) break;
        got += (size_t)nr;
    }
    /* Probe 1 extra byte to catch concurrent growth or read errors after fsz. */
    uint8_t extra = 0;
    ssize_t nextra = 0;
    do {
        nextra = ::read(fd, &extra, 1);
    } while (nextra < 0 && errno == EINTR);
    const int close_rc = ::close(fd);
    if (got != fsz || nextra != 0 || close_rc != 0) {
        set_why(why, "cognitive softshield: I/O error or size change reading '" + path + "'");
        return RAD_E_INVAL;
    }
    return load_memory(buf.data(), buf.size(), path, why);
}

int CognitiveSoftShield::load_memory(const void* data, size_t size, const std::string& label,
                                     std::string* why) {
    clear();
    if (!data || size < kSoftShieldHeaderBytes) {
        set_why(why, "cognitive softshield '" + label + "': buffer shorter than 64B header");
        return RAD_E_INVAL;
    }
    if ((uint64_t)size > kSoftShieldMaxFileBytes) {
        set_why(why, "cognitive softshield '" + label + "': buffer exceeds 16 MiB safety limit");
        return RAD_E_INVAL;
    }
    const uint8_t* p = static_cast<const uint8_t*>(data);

    if (std::memcmp(p, kSoftShieldMagic, 8) != 0) {
        set_why(why, "cognitive softshield '" + label + "': bad magic (expected Q4CS0001)");
        return RAD_E_INVAL;
    }
    const uint32_t version          = rd_u32_le(p + 8);
    const uint32_t flags            = rd_u32_le(p + 12);
    const uint32_t d_model          = rd_u32_le(p + 16);
    const uint32_t n_heads          = rd_u32_le(p + 20);
    const uint32_t layer_idx        = rd_u32_le(p + 24);
    const uint32_t shield_head_mask = rd_u32_le(p + 28);
    const float    ema_alpha        = rd_f32_le(p + 32);
    const float    hyst_margin      = rd_f32_le(p + 36);
    const float    tau_shield       = rd_f32_le(p + 40);
    const float    combo_weight     = rd_f32_le(p + 44);
    const int32_t  comm_head_idx    = rd_i32_le(p + 48);
    const uint32_t eval_stride      = rd_u32_le(p + 52);

    if (version != kSoftShieldVersion) {
        set_why(why, "cognitive softshield '" + label + "': unsupported version " +
                     std::to_string(version));
        return RAD_E_INVAL;
    }
    if ((flags & ~kSoftShieldKnownFlags) != 0u) {
        set_why(why, "cognitive softshield '" + label + "': unknown header flag bits set");
        return RAD_E_INVAL;
    }
    if (eval_stride < 1u || eval_stride > kSoftShieldMaxStride) {
        set_why(why, "cognitive softshield '" + label + "': eval_stride out of range [1, 64]");
        return RAD_E_INVAL;
    }
    for (size_t i = 56; i < 64; ++i) {
        if (p[i] != 0u) {
            set_why(why, "cognitive softshield '" + label + "': non-zero header padding byte");
            return RAD_E_INVAL;
        }
    }
    if (d_model < 1u || d_model > kSoftShieldMaxDim) {
        set_why(why, "cognitive softshield '" + label + "': d_model out of range [1, 65536]");
        return RAD_E_INVAL;
    }
    if (n_heads < 1u || n_heads > kSoftShieldMaxHeads) {
        set_why(why, "cognitive softshield '" + label + "': n_heads out of range [1, 16]");
        return RAD_E_INVAL;
    }
    if (layer_idx < 1u || layer_idx > kSoftShieldMaxLayer) {
        set_why(why, "cognitive softshield '" + label + "': layer_idx out of range [1, 1023]");
        return RAD_E_INVAL;
    }
    const uint32_t valid_head_mask = (1u << n_heads) - 1u;
    if (shield_head_mask == 0u || (shield_head_mask & ~valid_head_mask) != 0u) {
        set_why(why, "cognitive softshield '" + label + "': invalid shield_head_mask");
        return RAD_E_INVAL;
    }
    if (!std::isfinite(ema_alpha) || ema_alpha <= 0.0f || ema_alpha > 1.0f) {
        set_why(why, "cognitive softshield '" + label + "': ema_alpha must be finite in (0, 1]");
        return RAD_E_INVAL;
    }
    if (!std::isfinite(hyst_margin) || hyst_margin < 0.0f || hyst_margin >= 1.0f) {
        set_why(why, "cognitive softshield '" + label + "': hyst_margin must be finite in [0, 1)");
        return RAD_E_INVAL;
    }
    if (!std::isfinite(tau_shield) || tau_shield <= 0.0f || tau_shield > 1.0f) {
        set_why(why, "cognitive softshield '" + label + "': tau_shield must be finite in (0, 1]");
        return RAD_E_INVAL;
    }
    if (!std::isfinite(combo_weight) || combo_weight < 0.0f || combo_weight > 1.0f) {
        set_why(why, "cognitive softshield '" + label + "': combo_weight must be finite in [0, 1]");
        return RAD_E_INVAL;
    }
    if (combo_weight > 0.0f) {
        if (comm_head_idx < 0 || (uint32_t)comm_head_idx >= n_heads ||
            (shield_head_mask & (1u << (uint32_t)comm_head_idx)) != 0u) {
            set_why(why, "cognitive softshield '" + label +
                         "': combo_weight > 0 requires comm_head_idx in [0, n_heads) disjoint from shield_head_mask");
            return RAD_E_INVAL;
        }
    } else if (comm_head_idx < -1 || (comm_head_idx >= 0 && (uint32_t)comm_head_idx >= n_heads)) {
        set_why(why, "cognitive softshield '" + label + "': comm_head_idx out of range");
        return RAD_E_INVAL;
    }

    const bool     has_mu     = (flags & kSoftShieldFlagHasMu) != 0u;
    const bool     weight_f32 = (flags & kSoftShieldFlagWeightF32) != 0u;
    const uint64_t elem_bytes = weight_f32 ? 4ull : 2ull;

    /* Overflow-checked exact payload byte size calculation. */
    const uint64_t bias_bytes = (uint64_t)n_heads * 4ull;
    const uint64_t taus_bytes = (uint64_t)n_heads * 4ull;
    const uint64_t mu_bytes   = has_mu ? ((uint64_t)d_model * elem_bytes) : 0ull;
    const uint64_t w_elems    = (uint64_t)n_heads * (uint64_t)d_model;
    const uint64_t w_bytes    = w_elems * elem_bytes;
    const uint64_t expected   = (uint64_t)kSoftShieldHeaderBytes + bias_bytes + taus_bytes +
                                mu_bytes + w_bytes;
    if ((uint64_t)size != expected) {
        set_why(why, "cognitive softshield '" + label + "': size mismatch (got " +
                     std::to_string(size) + " bytes, expected " + std::to_string(expected) + ")");
        return RAD_E_INVAL;
    }

    size_t off = kSoftShieldHeaderBytes;
    std::vector<float> bias(n_heads);
    for (uint32_t c = 0; c < n_heads; ++c, off += 4u) {
        const float v = rd_f32_le(p + off);
        if (!std::isfinite(v)) {
            set_why(why, "cognitive softshield '" + label + "': non-finite bias");
            return RAD_E_INVAL;
        }
        bias[c] = v;
    }

    std::vector<float> head_taus(n_heads);
    for (uint32_t c = 0; c < n_heads; ++c, off += 4u) {
        const float v = rd_f32_le(p + off);
        if (!std::isfinite(v) || v <= 0.0f || v > 1.0f) {
            set_why(why, "cognitive softshield '" + label + "': head_taus out of range (0, 1]");
            return RAD_E_INVAL;
        }
        head_taus[c] = v;
    }

    std::vector<float> mu;
    if (has_mu) {
        mu.resize(d_model);
        for (uint32_t j = 0; j < d_model; ++j, off += (size_t)elem_bytes) {
            const float v = weight_f32 ? rd_f32_le(p + off) : rad_f16_to_f32(rd_u16_le(p + off));
            if (!std::isfinite(v)) {
                set_why(why, "cognitive softshield '" + label + "': non-finite mu element");
                return RAD_E_INVAL;
            }
            mu[j] = v;
        }
    }

    std::vector<float> weights((size_t)w_elems);
    for (uint64_t i = 0; i < w_elems; ++i, off += (size_t)elem_bytes) {
        const float v = weight_f32 ? rd_f32_le(p + off) : rad_f16_to_f32(rd_u16_le(p + off));
        if (!std::isfinite(v)) {
            set_why(why, "cognitive softshield '" + label + "': non-finite weight element");
            return RAD_E_INVAL;
        }
        weights[(size_t)i] = v;
    }

    flags_            = flags;
    d_model_          = (int32_t)d_model;
    n_heads_          = (int32_t)n_heads;
    layer_idx_        = (int32_t)layer_idx;
    shield_head_mask_ = shield_head_mask;
    comm_head_idx_    = comm_head_idx;
    eval_stride_      = eval_stride;
    ema_alpha_        = ema_alpha;
    hyst_margin_      = hyst_margin;
    tau_shield_       = tau_shield;
    /* Clamp tau_low_ <= tau_shield so tau_shield < 0.05 never inverts the Schmitt trigger. */
    tau_low_          = std::min(tau_shield, std::max(0.05f, tau_shield - hyst_margin));
    combo_weight_     = combo_weight;
    path_             = label;
    bias_             = std::move(bias);
    head_taus_        = std::move(head_taus);
    mu_               = std::move(mu);
    weights_          = std::move(weights);
    loaded_           = true;
    return RAD_OK;
}

bool CognitiveSoftShield::evaluate_raw(const void* row, int32_t dtype, int64_t n_embd, int64_t hc,
                                       float* out_probs, float* out_raw_shield) const {
    if (!loaded_ || !row || !out_probs || !out_raw_shield) return false;
    if (n_embd <= 0 || hc < 1) return false;
    if (dtype != RAD_F32 && dtype != RAD_BF16 && dtype != RAD_F16) return false;

    const int64_t dm = (int64_t)d_model_;
    const bool full_stream = (hc > 1 && (dm % hc) == 0 && (dm / hc) == n_embd);
    const bool mean_stream = (dm == n_embd);
    if (!full_stream && !mean_stream) return false;

    const float* const mu_p = mu_.empty() ? nullptr : mu_.data();
    const float* const w_p  = weights_.data();
    double ss = 0.0;
    double dot[kSoftShieldMaxHeads]{};
    bool ok = false;

    if (full_stream || hc == 1) {
        if (dtype == RAD_F32) {
            const uint8_t* hp = static_cast<const uint8_t*>(row);
            ok = eval_nhead_fused(d_model_, n_heads_, mu_p, w_p,
                                  [hp](int32_t j) -> float {
                                      float v = 0.0f;
                                      std::memcpy(&v, hp + (size_t)j * 4u, 4u);
                                      return v;
                                  },
                                  &ss, dot);
        } else if (dtype == RAD_BF16) {
            const uint8_t* hp = static_cast<const uint8_t*>(row);
            ok = eval_nhead_fused(d_model_, n_heads_, mu_p, w_p,
                                  [hp](int32_t j) -> float {
                                      uint16_t b = 0;
                                      std::memcpy(&b, hp + (size_t)j * 2u, 2u);
                                      return rad_bf16_to_f32(b);
                                  },
                                  &ss, dot);
        } else {
            const uint8_t* hp = static_cast<const uint8_t*>(row);
            ok = eval_nhead_fused(d_model_, n_heads_, mu_p, w_p,
                                  [hp](int32_t j) -> float {
                                      uint16_t b = 0;
                                      std::memcpy(&b, hp + (size_t)j * 2u, 2u);
                                      return rad_f16_to_f32(b);
                                  },
                                  &ss, dot);
        }
    } else {
        /* Stream-mean over `hc` streams into `n_embd` (matches hc_cast_route / hc_token_gate_eval). */
        const float inv_hc = 1.0f / (float)hc;
        ok = eval_nhead_fused(
            d_model_, n_heads_, mu_p, w_p,
            [row, dtype, n_embd, hc, inv_hc](int32_t j) -> float {
                double acc = 0.0;
                for (int64_t s = 0; s < hc; ++s) {
                    const float v = load_elem(row, dtype, s * n_embd + (int64_t)j);
                    if (!std::isfinite(v)) return std::nanf("");
                    acc += (double)v;
                }
                return (float)(acc * (double)inv_hc);
            },
            &ss, dot);
    }

    if (!ok || !std::isfinite(ss)) return false;

    const double norm = std::max(std::sqrt(ss), 1e-8);
    const double inv_norm = 1.0 / norm;
    double logits[kSoftShieldMaxHeads]{};
    for (int32_t c = 0; c < n_heads_; ++c) {
        logits[c] = (double)bias_[(size_t)c] + dot[c] * inv_norm;
        if (!std::isfinite(logits[c])) return false;
    }

    if (is_softmax()) {
        double mx = logits[0];
        for (int32_t c = 1; c < n_heads_; ++c) mx = std::max(mx, logits[c]);
        double ex[kSoftShieldMaxHeads]{};
        double sum_ex = 0.0;
        for (int32_t c = 0; c < n_heads_; ++c) {
            ex[c] = std::exp(std::clamp(logits[c] - mx, -60.0, 0.0));
            sum_ex += ex[c];
        }
        const double inv_sum = 1.0 / std::max(sum_ex, 1e-12);
        for (int32_t c = 0; c < n_heads_; ++c) out_probs[c] = (float)(ex[c] * inv_sum);
    } else {
        for (int32_t c = 0; c < n_heads_; ++c) {
            const double z = std::clamp(logits[c], -30.0, 30.0);
            out_probs[c] = (float)(1.0 / (1.0 + std::exp(-z)));
        }
    }

    float p_max = 0.0f;
    for (int32_t c = 0; c < n_heads_; ++c) {
        if ((shield_head_mask_ & (1u << (uint32_t)c)) != 0u) {
            p_max = std::max(p_max, out_probs[c]);
        }
    }

    float raw_shield = p_max;
    if (combo_weight_ > 0.0f && comm_head_idx_ >= 0 && comm_head_idx_ < n_heads_) {
        raw_shield = (1.0f - combo_weight_) * p_max +
                     combo_weight_ * (1.0f - out_probs[comm_head_idx_]);
    }
    *out_raw_shield = std::clamp(raw_shield, 0.0f, 1.0f);
    return true;
}

float CognitiveSoftShield::update_state(const float* probs, float raw_shield,
                                        CognitiveSoftShieldState* st) const {
    if (!loaded_ || !probs || !st) return 0.0f;
    if (!std::isfinite(raw_shield)) return st->shield_factor;
    for (int32_t c = 0; c < n_heads_; ++c) {
        if (!std::isfinite(probs[c])) return st->shield_factor;
    }

    const float clamped_raw = std::clamp(raw_shield, 0.0f, 1.0f);
    if (!st->initialized) {
        st->ema_shield = clamped_raw;
        for (int32_t c = 0; c < n_heads_; ++c) st->ema_heads[c] = probs[c];
        st->shield_active = (st->ema_shield >= tau_shield_);
        int32_t best = 0;
        for (int32_t c = 1; c < n_heads_; ++c) {
            if (st->ema_heads[c] > st->ema_heads[best]) best = c;
        }
        st->active_head = best;
        st->initialized = true;
    } else {
        const float a = ema_alpha_;
        const float om_a = 1.0f - a;
        st->ema_shield = a * clamped_raw + om_a * st->ema_shield;
        for (int32_t c = 0; c < n_heads_; ++c) {
            st->ema_heads[c] = a * probs[c] + om_a * st->ema_heads[c];
        }
        /* Binary Schmitt-trigger hysteresis matching step4_train_eval_armB_softshield.py. */
        if (!st->shield_active && st->ema_shield >= tau_shield_) {
            st->shield_active = true;
        } else if (st->shield_active && st->ema_shield <= tau_low_) {
            st->shield_active = false;
        }
        /* Multiclass EMA + margin hysteresis tracker. */
        int32_t cand = 0;
        for (int32_t c = 1; c < n_heads_; ++c) {
            if (st->ema_heads[c] > st->ema_heads[cand]) cand = c;
        }
        if (st->active_head < 0 || st->active_head >= n_heads_) {
            st->active_head = cand;
        } else if (cand != st->active_head &&
                   (st->ema_heads[cand] - st->ema_heads[st->active_head]) >= hyst_margin_) {
            st->active_head = cand;
        }
    }

    float factor = 0.0f;
    if (st->shield_active) {
        factor = 1.0f;
    } else if (is_smooth_ramp() && st->ema_shield > tau_low_) {
        const float denom = tau_shield_ - tau_low_;
        if (denom > 1e-6f) {
            factor = std::clamp((st->ema_shield - tau_low_) / denom, 0.0f, 1.0f);
        }
    }

    st->shield_factor   = factor;
    st->last_raw_shield = clamped_raw;
    for (int32_t c = 0; c < n_heads_; ++c) st->last_probs[c] = probs[c];
    ++st->steps;
    return factor;
}

float CognitiveSoftShield::step_raw(const void* row, int32_t dtype, int64_t n_embd, int64_t hc,
                                    CognitiveSoftShieldState* st,
                                    CognitiveSoftShieldResult* out) const {
    if (out) *out = CognitiveSoftShieldResult{};
    if (!loaded_ || !st) return 0.0f;
    float probs[kSoftShieldMaxHeads]{};
    float raw_shield = 0.0f;
    if (!evaluate_raw(row, dtype, n_embd, hc, probs, &raw_shield)) {
        return st->shield_factor;
    }
    const float factor = update_state(probs, raw_shield, st);
    if (out) {
        for (int32_t c = 0; c < n_heads_; ++c) out->probs[c] = probs[c];
        out->raw_shield    = raw_shield;
        out->ema_shield    = st->ema_shield;
        out->shield_factor = factor;
        out->shield_active = st->shield_active;
        out->active_head   = st->active_head;
        out->valid         = true;
    }
    return factor;
}

float CognitiveSoftShield::compose_alpha_scale(float base_alpha, bool guard1_suppressed,
                                               bool guard2_suspended, float softshield_factor) {
    if (!std::isfinite(base_alpha) || base_alpha <= 0.0f) return 0.0f;
    if (guard1_suppressed || guard2_suspended) return 0.0f;
    if (!std::isfinite(softshield_factor) || softshield_factor <= 0.0f) return base_alpha;
    if (softshield_factor >= 1.0f) return 0.0f;
    return base_alpha * (1.0f - softshield_factor);
}

}  /* namespace rad */
