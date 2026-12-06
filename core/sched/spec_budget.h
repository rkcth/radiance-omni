/* spec_budget.h -- lossless speculative verify-token budget (Arm A) and penalized-MLE online
 * q_max acceptance estimator (Arm B).
 *
 * Clean-room C++ implementation for Radiance Omni (zero engine/GPU dependencies; header-only,
 * zero heap allocation on the step path).
 *
 * Inspired-by:
 *   - PolyStrata (simplexai-labs/PolyStrata, MIT): draft_cap.hpp / gated_proposal.hpp
 *     (per-card verify-token cap preventing high-concurrency c=8..32 speculative regressions).
 *   - SGLang (sgl-project/sglang, Apache-2.0): online_acceptance_estimator.py
 *     (penalized-MLE logistic acceptance estimator on q_max with damped Newton updates).
 *
 * Exactness invariant ([LOSSLESS]):
 *   1. SpecOnlineEstimator reads ONLY q_max_k = max_x Q_k(x) (the largest probability mass of
 *      draft round k's proposal law Q_k, strictly independent of the sampled token x_k and of
 *      target logits/uniforms) and updates its parameters ONLY between steps from already-committed
 *      verifies. Therefore every stopping/depth/budget decision is measurable with respect to
 *      past steps and ancestor draft laws, preserving exact rejection-sampling / maximal-coupling /
 *      traversal target distributions.
 *   2. Positions past the first rejection in a verified chain are right-censored (never counted as
 *      failures), keeping conditional acceptance P(accept_k | accept_{1..k-1}, q_max_k) unbiased
 *      across varying draft depths.
 *   3. SpecBudgetSeq allocation caps sum_i (1 + k_i) <= budget whenever budget >= c and steps all
 *      sequences down to k_i = 0 (pure decode, never worse than spec-off) when budget <= c, while
 *      preserving every sequence's 1 base decode row and preventing draft starvation via bounded
 *      aging.
 */
#pragma once

#include "rad_spechub.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace rad {

namespace spec_detail {

template <size_t N>
constexpr std::array<double, N> filled_array(double v) {
    std::array<double, N> a{};
    for (size_t i = 0; i < N; ++i) a[i] = v;
    return a;
}

/* NaN maps to lo; +Inf clamps to hi and -Inf clamps to lo so monotonicity holds on [-Inf, +Inf]. */
inline double safe_clamp(double v, double lo, double hi) {
    if (std::isnan(v)) return lo;
    return v < lo ? lo : (v > hi ? hi : v);
}

inline double safe_prob(double p, double fallback = 0.5) {
    if (!std::isfinite(p)) return fallback;
    return p < 0.0 ? 0.0 : (p > 1.0 ? 1.0 : p);
}

inline double safe_logit(double p, double eps = 1e-4) {
    if (!std::isfinite(p)) return 0.0;
    const double q = p < eps ? eps : (p > 1.0 - eps ? 1.0 - eps : p);
    return std::log(q / (1.0 - q));
}

inline double safe_sigmoid(double x) {
    if (std::isnan(x)) return 0.5;
    if (x >= 0.0) {
        const double e = std::exp(-x);
        return 1.0 / (1.0 + e);
    }
    const double e = std::exp(x);
    return e / (1.0 + e);
}

inline double safe_log1pexp(double x) {
    if (!std::isfinite(x)) return 0.0;
    if (x > 0.0) return x + std::log1p(std::exp(-x));
    return std::log1p(std::exp(x));
}

}  /* namespace spec_detail */

/* ================================================================== Arm B: Online q_max Estimator */

/* Trivially copyable parameter snapshot used on the decision path (frozen between steps so
 * concurrent readers and step-level decisions see immutable parameters). */
struct SpecOnlineParams {
    static constexpr int    kMaxPos         = (int)RAD_MTP_COUPLE_MAX_ROUNDS;
    static_assert(kMaxPos >= 1 && kMaxPos <= 255, "Obs::pos is uint8_t");
    static constexpr double kProbEps        = 1e-4;
    static constexpr double kDefaultSlope   = 1.0;
    static constexpr double kDefaultPriorQ  = 0.75;
    static constexpr double kLambdaW        = 2.0;    /* L2 ridge precision on slope around 1.0 */
    static constexpr double kLambdaB        = 2.0;    /* L2 ridge precision on intercepts around 0.0 */
    static constexpr double kDefaultLcbZ    = 0.5;    /* conservative lower confidence bound multiplier */
    static constexpr double kDefaultRowCost = 0.12;   /* default marginal verify-row cost ratio */
    static constexpr double kMinSlope       = 0.0;
    static constexpr double kMaxSlope       = 8.0;
    static constexpr double kMinIntercept   = -8.0;
    static constexpr double kMaxIntercept   = 8.0;
    /* Periodic probe interval (steps) when Arm B prunes a sequence to k = 0 so neither a single
     * sequence nor the server can ever latch permanently at k = 0 after a low-acceptance spell. */
    static constexpr uint32_t kEstProbeEvery = 16;

    double  slope = kDefaultSlope;
    std::array<double, (size_t)kMaxPos> intercept = {};
    /* Exact arrowhead-Hessian inverse diagnostics for O(1) conservative LCB:
     *   S       = H_00 - sum_k H_0k^2 / H_kk  >= kLambdaW > 0
     *   D_k     = H_kk                         >= kLambdaB > 0
     *   c_k     = H_0k / H_kk
     *   se_b[k] = 1 / sqrt(D_k)
     */
    double  sqrt_S = 1.4142135623730951;              /* sqrt(kLambdaW) */
    std::array<double, (size_t)kMaxPos> center = {};
    std::array<double, (size_t)kMaxPos> se_b =
        spec_detail::filled_array<(size_t)kMaxPos>(0.7071067811865475);
    /* Smoothed online mean logit(q_max) per position for unobserved future rounds. */
    std::array<double, (size_t)kMaxPos> logit_q_ewma =
        spec_detail::filled_array<(size_t)kMaxPos>(1.0986122886681098);
    double  lcb_z = kDefaultLcbZ;
    int64_t n_chains = 0;
    int64_t n_obs    = 0;
    int64_t n_refits = 0;

    static int clamp_pos_idx(int pos_1based) {
        if (pos_1based <= 1) return 0;
        return pos_1based > kMaxPos ? kMaxPos - 1 : pos_1based - 1;
    }

    /* Point MLE conditional acceptance P(accept_k | accept_{1..k-1}, q_max_k). */
    double predict_cond_mle_z(int pos_1based, double z, double seq_bias = 0.0) const {
        const int idx = clamp_pos_idx(pos_1based);
        const double zc = spec_detail::safe_clamp(z, -10.0, 10.0);
        const double sb = spec_detail::safe_clamp(seq_bias, -4.0, 4.0);
        const double w  = spec_detail::safe_clamp(slope, kMinSlope, kMaxSlope);
        const double b  = spec_detail::safe_clamp(intercept[idx], kMinIntercept, kMaxIntercept);
        return spec_detail::safe_sigmoid(w * zc + b + sb);
    }

    double predict_cond_mle(int pos_1based, double q_max, double seq_bias = 0.0) const {
        const double z = std::isfinite(q_max)
            ? spec_detail::safe_logit(q_max, kProbEps)
            : logit_q_ewma[clamp_pos_idx(pos_1based)];
        return predict_cond_mle_z(pos_1based, z, seq_bias);
    }

    /* Global baseline conditional acceptance at position 1 using the online mean q_max. */
    double global_baseline_prob() const {
        return predict_cond_mle_z(1, logit_q_ewma[0], 0.0);
    }

    /* Conservative LCB conditional acceptance probability, strictly monotone non-decreasing in z:
     *   eta_lcb(z) = (w * z + b_k + seq_bias)
     *                - z_lcb * se_b[k]
     *                - min(z_lcb, 0.5 * w * sqrt_S) * |z - c_k| / sqrt_S
     * Derivative w.r.t. z is >= w - 0.5 * w = 0.5 * w >= 0 everywhere, while both uncertainty
     * terms vanish as observations accumulate (D_k -> inf, S -> inf). */
    double predict_cond_z(int pos_1based, double z, double seq_bias = 0.0) const {
        const int idx = clamp_pos_idx(pos_1based);
        const double zc = spec_detail::safe_clamp(z, -10.0, 10.0);
        const double sb = spec_detail::safe_clamp(seq_bias, -4.0, 4.0);
        const double w  = spec_detail::safe_clamp(slope, kMinSlope, kMaxSlope);
        const double b  = spec_detail::safe_clamp(intercept[idx], kMinIntercept, kMaxIntercept);
        const double zl = lcb_z > 0.0 && std::isfinite(lcb_z) ? lcb_z : 0.0;
        const double sS = sqrt_S > 1e-6 && std::isfinite(sqrt_S) ? sqrt_S : 1.0;
        const double sb_k = se_b[idx] >= 0.0 && std::isfinite(se_b[idx]) ? se_b[idx] : 0.0;
        const double ck = std::isfinite(center[idx]) ? center[idx] : 0.0;
        const double z_slope = std::min(zl, 0.5 * w * sS);
        const double eta = w * zc + b + sb
                         - zl * sb_k
                         - z_slope * std::fabs(zc - ck) / sS;
        return spec_detail::safe_sigmoid(eta);
    }

    double predict_cond(int pos_1based, double q_max, double seq_bias = 0.0) const {
        const double z = std::isfinite(q_max)
            ? spec_detail::safe_logit(q_max, kProbEps)
            : logit_q_ewma[clamp_pos_idx(pos_1based)];
        return predict_cond_z(pos_1based, z, seq_bias);
    }

    /* Marginal acceptance probability P(accept through depth_1based) = prod_{r=1..depth} c_r.
     * Uses q_max[r-1] when r <= n_q and q_max[r-1] is finite in [0, 1]; for r > n_q, carries
     * forward this sequence's last valid observed logit(q_max) (preventing stale global EWMA
     * at deeper positions from latching depth at k = 1), falling back to online logit_q_ewma
     * only when no valid q_max was supplied. Strictly non-increasing in depth_1based. */
    double predict_marginal(int depth_1based, const float* q_max, int n_q,
                            double seq_bias = 0.0) const {
        if (depth_1based <= 0) return 1.0;
        double prod = 1.0;
        bool   has_last_z = false;
        double last_z = 0.0;
        for (int r = 1; r <= depth_1based; ++r) {
            double z = has_last_z ? last_z : logit_q_ewma[clamp_pos_idx(r)];
            if (q_max && r <= n_q) {
                const double q = (double)q_max[r - 1];
                if (std::isfinite(q) && q >= 0.0 && q <= 1.0) {
                    z = spec_detail::safe_logit(q, kProbEps);
                    last_z = z;
                    has_last_z = true;
                }
            }
            prod *= predict_cond_z(r, z, seq_bias);
        }
        return prod;
    }

    /* Choose optimal draft depth k in [0 .. max_spec] maximizing renewal-reward throughput:
     *     argmax_{k in 0..max_spec}  (1 + sum_{r=1..k} P_r) / (1 + row_cost * k)
     * When out_marginal != nullptr, fills out_marginal[0 .. max_spec - 1] with P_1 .. P_{max_spec}. */
    int recommend_depth(int max_spec, const float* q_max, int n_q,
                        double row_cost = kDefaultRowCost,
                        double seq_bias = 0.0,
                        double* out_marginal = nullptr) const {
        if (max_spec <= 0) return 0;
        const double rc = (std::isfinite(row_cost) && row_cost > 1e-6) ? row_cost : kDefaultRowCost;
        double prod = 1.0;
        double expected = 1.0;
        double best_rate = 1.0;   /* k = 0: E(0) / C(0) = 1.0 / 1.0 */
        int    best_k = 0;
        bool   has_last_z = false;
        double last_z = 0.0;
        for (int r = 1; r <= max_spec; ++r) {
            double z = has_last_z ? last_z : logit_q_ewma[clamp_pos_idx(r)];
            if (q_max && r <= n_q) {
                const double q = (double)q_max[r - 1];
                if (std::isfinite(q) && q >= 0.0 && q <= 1.0) {
                    z = spec_detail::safe_logit(q, kProbEps);
                    last_z = z;
                    has_last_z = true;
                }
            }
            prod *= predict_cond_z(r, z, seq_bias);
            if (out_marginal) out_marginal[r - 1] = prod;
            expected += prod;
            const double rate = expected / (1.0 + rc * (double)r);
            if (rate > best_rate) {
                best_rate = rate;
                best_k = r;
            }
        }
        return best_k;
    }
};

static_assert(std::is_trivially_copyable_v<SpecOnlineParams>,
              "SpecOnlineParams must remain trivially copyable for lock-free step snapshots");

/* Stateful online estimator holding a fixed-size sliding ring buffer of censored (pos, z, y)
 * observations and fitting SpecOnlineParams via active-set box-constrained penalized-MLE
 * Newton-Raphson with backtracking line search and O(K) exact arrowhead Schur complement inversion. */
class SpecOnlineEstimator {
public:
    static constexpr int    kMaxPos       = SpecOnlineParams::kMaxPos;
    static constexpr int    kRingCap      = 512;
    static constexpr int    kRefitEvery   = 16;     /* chains between automatic Newton refits */
    static constexpr int    kMaxNewton    = 10;
    static constexpr int    kMaxBacktrack = 8;
    static constexpr double kRecencyDecay = 0.995;  /* exponential recency decay per observation */
    static constexpr double kQEwmaAlpha   = 0.05;

    struct Obs {
        float   z = 0.0f;
        uint8_t pos = 0;
        uint8_t accepted = 0;
    };

    /* POD snapshot of the ring buffer + starting parameters so Scheduler can execute Newton refits
     * completely outside Scheduler::mu_ with zero heap allocation and zero mutex contention. */
    struct FitSnapshot {
        SpecOnlineParams params{};
        Obs ring[kRingCap] = {};
        int ring_head = 0;
        int ring_size = 0;
    };

    SpecOnlineEstimator() { reset(); }

    void reset(double lcb_z = SpecOnlineParams::kDefaultLcbZ) {
        params_ = SpecOnlineParams{};
        params_.lcb_z = (std::isfinite(lcb_z) && lcb_z >= 0.0) ? lcb_z : SpecOnlineParams::kDefaultLcbZ;
        ring_head_ = 0;
        ring_size_ = 0;
        chains_since_refit_ = 0;
        for (int k = 0; k < kMaxPos; ++k) q_ewma_n_[k] = 0;
    }

    /* Record one committed verified chain.
     *   depth:      number of drafted tokens that were actually verified (> 0)
     *   accepted:   number of drafted tokens accepted in [0, depth]
     *   q_max:      per-round top-1 probability max_x Q_r(x) for r = 1 .. n_q
     *   n_q:        length of q_max
     *   auto_refit: if true, runs refit() inline every kRefitEvery chains; if false, caller
     *               checks refit_due() and runs refit_from_snapshot() outside its lock.
     * Right-censored: only positions 1 .. min(depth, accepted + 1) were evaluated by the verify. */
    void observe_chain(int depth, int accepted, const float* q_max, int n_q,
                       bool auto_refit = true) {
        if (depth <= 0 || accepted < 0 || !q_max || n_q <= 0) return;
        if (accepted > depth) accepted = depth;
        const int eval_n = std::min({ depth, n_q, accepted + 1, kMaxPos });
        bool added_any = false;
        for (int r = 0; r < eval_n; ++r) {
            const double q = (double)q_max[r];
            if (!std::isfinite(q) || q < 0.0 || q > 1.0) continue;
            const double z = spec_detail::safe_logit(q, SpecOnlineParams::kProbEps);
            const uint8_t y = (r < accepted) ? 1u : 0u;
            ring_[ring_head_] = Obs{ (float)z, (uint8_t)r, y };
            ring_head_ = (ring_head_ + 1) % kRingCap;
            if (ring_size_ < kRingCap) ++ring_size_;
            ++params_.n_obs;
            /* Update online EWMA of logit(q_max) for position r. */
            const double a = q_ewma_n_[r] < 20 ? 1.0 / (double)(q_ewma_n_[r] + 1) : kQEwmaAlpha;
            params_.logit_q_ewma[r] = q_ewma_n_[r] == 0
                ? z
                : params_.logit_q_ewma[r] + a * (z - params_.logit_q_ewma[r]);
            ++q_ewma_n_[r];
            added_any = true;
        }
        if (!added_any) return;
        ++params_.n_chains;
        ++chains_since_refit_;
        if (auto_refit && chains_since_refit_ >= kRefitEvery) {
            refit();
            chains_since_refit_ = 0;
        }
    }

    bool refit_due() const { return chains_since_refit_ >= kRefitEvery && ring_size_ > 0; }

    /* Copy ring state into `out` (under lock) and clear the pending refit counter. */
    void take_fit_snapshot(FitSnapshot* out) {
        if (!out) return;
        out->params = params_;
        out->ring_head = ring_head_;
        out->ring_size = ring_size_;
        for (int i = 0; i < ring_size_; ++i) out->ring[i] = ring_[i];
        chains_since_refit_ = 0;
    }

    /* Commit fitted parameters produced outside the lock without clobbering newer counters/EWMA. */
    void apply_fit_result(const SpecOnlineParams& fitted) {
        params_.slope  = fitted.slope;
        params_.sqrt_S = fitted.sqrt_S;
        for (int k = 0; k < kMaxPos; ++k) {
            params_.intercept[k]    = fitted.intercept[k];
            params_.center[k]       = fitted.center[k];
            params_.se_b[k]         = fitted.se_b[k];
            params_.logit_q_ewma[k] = fitted.logit_q_ewma[k];
        }
        ++params_.n_refits;
    }

    /* Pure active-set box-constrained Newton-Raphson solver operating on a FitSnapshot (can run
     * completely outside any scheduler mutex). Returns true if valid parameters were fitted. */
    static bool refit_snapshot(const FitSnapshot& snap, SpecOnlineParams* out) {
        if (!out || snap.ring_size <= 0) return false;
        const int ring_size = snap.ring_size > kRingCap ? kRingCap : snap.ring_size;
        const int ring_head = ((snap.ring_head % kRingCap) + kRingCap) % kRingCap;
        const double lw = SpecOnlineParams::kLambdaW;
        const double lb = SpecOnlineParams::kLambdaB;
        const double w0 = SpecOnlineParams::kDefaultSlope;

        double w = spec_detail::safe_clamp(snap.params.slope,
                                           SpecOnlineParams::kMinSlope,
                                           SpecOnlineParams::kMaxSlope);
        double b[kMaxPos];
        for (int k = 0; k < kMaxPos; ++k)
            b[k] = spec_detail::safe_clamp(snap.params.intercept[k],
                                           SpecOnlineParams::kMinIntercept,
                                           SpecOnlineParams::kMaxIntercept);

        /* Precompute recency weights for ring entries (newest -> weight 1.0). */
        double wt[kRingCap];
        const int oldest = (ring_head - ring_size + kRingCap) % kRingCap;
        double cur_w = 1.0;
        for (int age = 0; age < ring_size; ++age) {
            const int idx = (ring_head - 1 - age + kRingCap) % kRingCap;
            wt[idx] = cur_w;
            cur_w *= kRecencyDecay;
        }

        auto eval_nll = [&](double tw, const double* tb) -> double {
            double loss = 0.5 * lw * (tw - w0) * (tw - w0);
            for (int k = 0; k < kMaxPos; ++k) loss += 0.5 * lb * tb[k] * tb[k];
            for (int j = 0; j < ring_size; ++j) {
                const int idx = (oldest + j) % kRingCap;
                const Obs& o = snap.ring[idx];
                const double eta = tw * (double)o.z + tb[o.pos];
                loss += wt[idx] * (spec_detail::safe_log1pexp(eta) - (double)o.accepted * eta);
            }
            return loss;
        };

        double loss = eval_nll(w, b);
        if (!std::isfinite(loss)) return false;

        for (int it = 0; it < kMaxNewton; ++it) {
            double g0 = lw * (w - w0);
            double gk[kMaxPos];
            double H00 = lw;
            double H0k[kMaxPos];
            double Hkk[kMaxPos];
            for (int k = 0; k < kMaxPos; ++k) {
                gk[k]  = lb * b[k];
                H0k[k] = 0.0;
                Hkk[k] = lb;
            }
            for (int j = 0; j < ring_size; ++j) {
                const int idx = (oldest + j) % kRingCap;
                const Obs& o = snap.ring[idx];
                const double z = (double)o.z;
                const double p = spec_detail::safe_sigmoid(w * z + b[o.pos]);
                const double r = wt[idx] * (p - (double)o.accepted);
                const double v = wt[idx] * p * (1.0 - p);
                g0         += r * z;
                gk[o.pos]  += r;
                H00        += v * z * z;
                H0k[o.pos] += v * z;
                Hkk[o.pos] += v;
            }

            /* Active-set reduced-Hessian solve: pin variables at a box boundary whose negative
             * gradient points outward so their constrained zero step never pollutes free coords. */
            const bool pin_w = (w <= SpecOnlineParams::kMinSlope + 1e-12 && g0 > 0.0) ||
                               (w >= SpecOnlineParams::kMaxSlope - 1e-12 && g0 < 0.0);
            bool pin_b[kMaxPos];
            for (int k = 0; k < kMaxPos; ++k) {
                pin_b[k] = (b[k] <= SpecOnlineParams::kMinIntercept + 1e-12 && gk[k] > 0.0) ||
                           (b[k] >= SpecOnlineParams::kMaxIntercept - 1e-12 && gk[k] < 0.0);
            }

            double d0 = 0.0;
            double dk[kMaxPos] = {};
            if (pin_w) {
                for (int k = 0; k < kMaxPos; ++k) {
                    if (pin_b[k]) continue;
                    if (!(Hkk[k] > 1e-12)) return false;
                    dk[k] = gk[k] / Hkk[k];
                }
            } else {
                double S_free = H00;
                double rhs0   = g0;
                bool ok = true;
                for (int k = 0; k < kMaxPos; ++k) {
                    if (pin_b[k]) continue;
                    if (!(Hkk[k] > 1e-12)) { ok = false; break; }
                    const double u_over_d = H0k[k] / Hkk[k];
                    S_free -= u_over_d * H0k[k];
                    rhs0   -= u_over_d * gk[k];
                }
                if (!ok || !(S_free > 1e-12)) break;
                d0 = rhs0 / S_free;
                for (int k = 0; k < kMaxPos; ++k)
                    dk[k] = pin_b[k] ? 0.0 : (gk[k] - H0k[k] * d0) / Hkk[k];
            }

            double max_step = std::fabs(d0);
            double free_grad_dot = (pin_w ? 0.0 : g0 * d0);
            for (int k = 0; k < kMaxPos; ++k) {
                if (pin_b[k]) continue;
                free_grad_dot += gk[k] * dk[k];
                const double a = std::fabs(dk[k]);
                if (a > max_step) max_step = a;
            }
            if (!std::isfinite(free_grad_dot) || free_grad_dot <= 0.0) break;
            if (max_step < 1e-6) break;

            /* Armijo backtracking along the box-projected active-set Newton step. */
            double step = 1.0;
            bool accepted_step = false;
            for (int bt = 0; bt < kMaxBacktrack; ++bt) {
                const double nw = spec_detail::safe_clamp(w - step * d0,
                                                          SpecOnlineParams::kMinSlope,
                                                          SpecOnlineParams::kMaxSlope);
                double nb[kMaxPos];
                double proj_dec = g0 * (w - nw);
                for (int k = 0; k < kMaxPos; ++k) {
                    nb[k] = spec_detail::safe_clamp(b[k] - step * dk[k],
                                                    SpecOnlineParams::kMinIntercept,
                                                    SpecOnlineParams::kMaxIntercept);
                    proj_dec += gk[k] * (b[k] - nb[k]);
                }
                const double nloss = eval_nll(nw, nb);
                if (std::isfinite(nloss) &&
                    nloss <= loss - 1e-4 * (proj_dec > 0.0 ? proj_dec : 0.0) &&
                    (nloss < loss || proj_dec <= 1e-12)) {
                    w = nw;
                    for (int k = 0; k < kMaxPos; ++k) b[k] = nb[k];
                    loss = nloss;
                    accepted_step = true;
                    break;
                }
                step *= 0.5;
            }
            if (!accepted_step) break;
        }

        /* Recompute exact arrowhead Hessian at final (w, b) for conservative LCB covariance, and
         * refresh active-ring recency-weighted logit(q_max) means so unobserved deeper positions
         * never stay frozen at stale pre-regime-shift values after ring_ flushes. */
        double H00 = lw;
        double H0k[kMaxPos] = {};
        double Hkk[kMaxPos];
        double z_num[kMaxPos] = {};
        double z_den[kMaxPos] = {};
        for (int k = 0; k < kMaxPos; ++k) Hkk[k] = lb;
        for (int j = 0; j < ring_size; ++j) {
            const int idx = (oldest + j) % kRingCap;
            const Obs& o = snap.ring[idx];
            const double z = (double)o.z;
            const double p = spec_detail::safe_sigmoid(w * z + b[o.pos]);
            const double v = wt[idx] * p * (1.0 - p);
            H00        += v * z * z;
            H0k[o.pos] += v * z;
            Hkk[o.pos] += v;
            z_num[o.pos] += wt[idx] * z;
            z_den[o.pos] += wt[idx];
        }
        double S = H00;
        for (int k = 0; k < kMaxPos; ++k) {
            if (!(Hkk[k] > 1e-12)) return false;
            S -= (H0k[k] * H0k[k]) / Hkk[k];
        }
        if (!(S > 1e-12) || !std::isfinite(S) || !std::isfinite(w)) return false;
        for (int k = 0; k < kMaxPos; ++k)
            if (!std::isfinite(b[k])) return false;

        *out = snap.params;
        out->slope  = spec_detail::safe_clamp(w, SpecOnlineParams::kMinSlope, SpecOnlineParams::kMaxSlope);
        out->sqrt_S = std::sqrt(S);
        double first_active_z = 0.0;
        bool have_any_z = false;
        for (int k = 0; k < kMaxPos; ++k) {
            if (z_den[k] > 0.0) {
                first_active_z = spec_detail::safe_clamp(z_num[k] / z_den[k], -12.0, 12.0);
                have_any_z = true;
                break;
            }
        }
        double carry_z = have_any_z ? first_active_z : 0.0;
        for (int k = 0; k < kMaxPos; ++k) {
            out->intercept[k] = spec_detail::safe_clamp(b[k],
                                                        SpecOnlineParams::kMinIntercept,
                                                        SpecOnlineParams::kMaxIntercept);
            out->center[k] = H0k[k] / Hkk[k];
            out->se_b[k]   = 1.0 / std::sqrt(Hkk[k]);
            if (z_den[k] > 0.0)
                carry_z = spec_detail::safe_clamp(z_num[k] / z_den[k], -12.0, 12.0);
            out->logit_q_ewma[k] = carry_z;
        }
        return true;
    }

    /* Convenience inline refit for single-threaded callers and tests. */
    void refit() {
        if (ring_size_ <= 0) return;
        FitSnapshot snap;
        take_fit_snapshot(&snap);
        SpecOnlineParams fitted;
        if (refit_snapshot(snap, &fitted)) apply_fit_result(fitted);
    }

    const SpecOnlineParams& params() const { return params_; }
    int64_t chains() const { return params_.n_chains; }
    int64_t observations() const { return params_.n_obs; }
    int64_t refits() const { return params_.n_refits; }

    /* Compute a shrunk per-sequence logit residual relative to the global estimator baseline
     * `p_ref` (avoiding double-counting global acceptance shifts), bounded in [-1.5, +1.5] and
     * zero until at least 2.0 censored trials have been observed for this sequence. */
    static double seq_logit_bias(double acc_num, double acc_den, double p_ref = 0.5) {
        if (!std::isfinite(acc_num) || !std::isfinite(acc_den) || acc_den < 2.0) return 0.0;
        const double num = acc_num < 0.0 ? 0.0 : (acc_num > acc_den ? acc_den : acc_num);
        const double pref = spec_detail::safe_clamp(p_ref, 0.05, 0.95);
        constexpr double kPrior = 6.0;
        const double p_shrunk = (num + pref * kPrior) / (acc_den + kPrior);
        const double bias = spec_detail::safe_logit(p_shrunk, 0.05) -
                            spec_detail::safe_logit(pref, 0.05);
        return spec_detail::safe_clamp(bias, -1.5, 1.5);
    }

private:
    SpecOnlineParams params_{};
    Obs     ring_[kRingCap] = {};
    int     ring_head_ = 0;
    int     ring_size_ = 0;
    int     chains_since_refit_ = 0;
    int64_t q_ewma_n_[kMaxPos] = {};
};

/* ================================================================== Arm A: Per-Card Verify Budget */

struct SpecBudgetSeq {
    int           want = 0;               /* desired draft tokens for this sequence (>= 0) */
    const double* marginal = nullptr;     /* optional [want] marginal probs P(accept through r), non-increasing */
    double        fallback_alpha = 0.5;   /* geometric continuation rate used when marginal == nullptr */
    uint32_t      starve_steps = 0;       /* consecutive decode steps with want > 0 that received k = 0 */
    int64_t       remaining_tokens = std::numeric_limits<int64_t>::max();
};

struct SpecBudgetPolicy {
    /* Anti-starvation aging: slot r=1 gains kStarveStep per starved step, and once starve_steps
     * reaches kStarveForce it gets +kStarveForceBonus so every starved sequence is guaranteed a
     * probe slot whenever budget > c. */
    static constexpr double   kStarveStep       = 0.08;
    static constexpr uint32_t kStarveForce      = 12;
    static constexpr double   kStarveForceBonus = 2.0;
    /* Small priority bonus for sequences close to finishing (<= 32 tokens remaining) on slot r=1
     * so short requests drain promptly and release concurrency/KV. */
    static constexpr double   kRemBonusMax      = 0.15;
    static constexpr int64_t  kRemBonusWindow   = 32;
};

/* Evaluate marginal priority value of assigning the r-th draft slot (1-based) to sequence `s`. */
inline double spec_budget_slot_score(const SpecBudgetSeq& s, int r_1based) {
    if (r_1based <= 0 || r_1based > s.want) return -1.0;
    double p = 0.0;
    if (s.marginal) {
        p = spec_detail::safe_prob(s.marginal[r_1based - 1], 0.0);
    } else {
        const double a = spec_detail::safe_prob(s.fallback_alpha, 0.5);
        p = std::pow(a, (double)r_1based);
    }
    if (r_1based == 1) {
        if (s.starve_steps >= SpecBudgetPolicy::kStarveForce) {
            p += SpecBudgetPolicy::kStarveForceBonus;
        } else if (s.starve_steps > 0) {
            p += std::min(1.0, (double)s.starve_steps * SpecBudgetPolicy::kStarveStep);
        }
        if (s.remaining_tokens > 0 && s.remaining_tokens <= SpecBudgetPolicy::kRemBonusWindow) {
            const double frac = (double)(SpecBudgetPolicy::kRemBonusWindow - s.remaining_tokens + 1) /
                                (double)SpecBudgetPolicy::kRemBonusWindow;
            p += SpecBudgetPolicy::kRemBonusMax * frac;
        }
    }
    return p;
}

/* Allocate speculative draft counts out_k[0 .. n_seq - 1] across `n_seq` concurrent decoding
 * sequences under a total verify-row cap `verify_budget`:
 *   - Every decoding sequence always retains its 1 base decode row.
 *   - Total draft slots sum_i out_k[i] <= max(0, verify_budget - n_seq).
 *   - Therefore sum_i (1 + out_k[i]) <= verify_budget whenever verify_budget >= n_seq, and every
 *     sequence gracefully steps down to out_k[i] = 0 (pure decode) whenever verify_budget <= n_seq.
 *   - Always 0 <= out_k[i] <= max(0, seqs[i].want).
 *   - O(n_seq + d_budget * log(n_seq)) via stack binary max-heap (zero heap allocations).
 *   - Returns total allocated draft slots sum_i out_k[i]. */
inline int spec_budget_allocate(int verify_budget, const SpecBudgetSeq* seqs, int n_seq, int* out_k) {
    if (!out_k || n_seq <= 0) return 0;
    if (!seqs) {
        for (int i = 0; i < n_seq; ++i) out_k[i] = 0;
        return 0;
    }
    /* Disabled (verify_budget <= 0): pass through every sequence's want unchanged. */
    if (verify_budget <= 0) {
        int64_t tot = 0;
        for (int i = 0; i < n_seq; ++i) {
            const int w = seqs[i].want > 0 ? seqs[i].want : 0;
            out_k[i] = w;
            tot += w;
        }
        return tot > (int64_t)std::numeric_limits<int>::max()
            ? std::numeric_limits<int>::max() : (int)tot;
    }
    const int d_budget = verify_budget - n_seq;
    if (d_budget <= 0) {
        for (int i = 0; i < n_seq; ++i) out_k[i] = 0;
        return 0;
    }
    int64_t total_want = 0;
    for (int i = 0; i < n_seq; ++i) {
        const int w = seqs[i].want > 0 ? seqs[i].want : 0;
        total_want += w;
    }
    if (total_want <= (int64_t)d_budget) {
        for (int i = 0; i < n_seq; ++i) out_k[i] = seqs[i].want > 0 ? seqs[i].want : 0;
        return (int)total_want;
    }

    for (int i = 0; i < n_seq; ++i) out_k[i] = 0;

    auto better = [&](int a, double sa, int b, double sb) -> bool {
        if (sa != sb) return sa > sb;
        if (seqs[a].starve_steps != seqs[b].starve_steps)
            return seqs[a].starve_steps > seqs[b].starve_steps;
        if (seqs[a].remaining_tokens != seqs[b].remaining_tokens)
            return seqs[a].remaining_tokens < seqs[b].remaining_tokens;
        return a < b;
    };

    /* Fast O(n_seq + d_budget * log(n_seq)) stack binary max-heap for up to 256 sequences. */
    constexpr int kHeapCap = 256;
    if (n_seq <= kHeapCap) {
        int    heap_idx[kHeapCap];
        double heap_sc[kHeapCap];
        int    hsz = 0;
        for (int i = 0; i < n_seq; ++i) {
            if (seqs[i].want > 0) {
                heap_idx[hsz] = i;
                heap_sc[hsz]  = spec_budget_slot_score(seqs[i], 1);
                ++hsz;
            }
        }
        auto sift_down = [&](int p) {
            while (true) {
                const int l = 2 * p + 1;
                const int r = l + 1;
                int top = p;
                if (l < hsz && better(heap_idx[l], heap_sc[l], heap_idx[top], heap_sc[top])) top = l;
                if (r < hsz && better(heap_idx[r], heap_sc[r], heap_idx[top], heap_sc[top])) top = r;
                if (top == p) break;
                std::swap(heap_idx[p], heap_idx[top]);
                std::swap(heap_sc[p], heap_sc[top]);
                p = top;
            }
        };
        for (int p = hsz / 2 - 1; p >= 0; --p) sift_down(p);

        int allocated = 0;
        while (allocated < d_budget && hsz > 0) {
            const int best = heap_idx[0];
            ++out_k[best];
            ++allocated;
            if (out_k[best] < seqs[best].want) {
                heap_sc[0] = spec_budget_slot_score(seqs[best], out_k[best] + 1);
                sift_down(0);
            } else {
                --hsz;
                if (hsz > 0) {
                    heap_idx[0] = heap_idx[hsz];
                    heap_sc[0]  = heap_sc[hsz];
                    sift_down(0);
                }
            }
        }
        return allocated;
    }

    /* Fallback for unusually large n_seq > 256 (still zero heap allocation). */
    int allocated = 0;
    while (allocated < d_budget) {
        int    best = -1;
        double best_score = -1.0;
        for (int i = 0; i < n_seq; ++i) {
            const int w = seqs[i].want > 0 ? seqs[i].want : 0;
            if (out_k[i] >= w) continue;
            const double sc = spec_budget_slot_score(seqs[i], out_k[i] + 1);
            if (best < 0 || better(i, sc, best, best_score)) {
                best = i;
                best_score = sc;
            }
        }
        if (best < 0) break;
        ++out_k[best];
        ++allocated;
    }
    return allocated;
}

}  /* namespace rad */
