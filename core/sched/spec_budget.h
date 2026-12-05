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

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace rad {

namespace spec_detail {

inline double safe_clamp(double v, double lo, double hi) {
    if (!std::isfinite(v)) return lo;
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
    if (!std::isfinite(x)) return 0.5;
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
    static constexpr int    kMaxPos       = 8;      /* RAD_MTP_COUPLE_MAX_ROUNDS */
    static constexpr double kProbEps      = 1e-4;
    static constexpr double kDefaultSlope = 1.0;
    static constexpr double kDefaultPriorQ = 0.75;
    static constexpr double kLambdaW      = 2.0;    /* L2 ridge precision on slope around 1.0 */
    static constexpr double kLambdaB      = 2.0;    /* L2 ridge precision on intercepts around 0.0 */
    static constexpr double kDefaultLcbZ  = 0.5;    /* conservative lower confidence bound multiplier */
    static constexpr double kDefaultRowCost = 0.12; /* default marginal verify-row cost ratio */
    static constexpr double kMinSlope     = 0.0;
    static constexpr double kMaxSlope     = 8.0;
    static constexpr double kMinIntercept = -8.0;
    static constexpr double kMaxIntercept = 8.0;

    double  slope = kDefaultSlope;
    double  intercept[kMaxPos] = {};
    /* Exact arrowhead-Hessian inverse diagnostics for O(1) conservative LCB:
     *   S     = H_00 - sum_k H_0k^2 / H_kk  >= kLambdaW > 0
     *   D_k   = H_kk                         >= kLambdaB > 0
     *   c_k   = H_0k / H_kk
     *   se_b[k] = 1 / sqrt(D_k)
     */
    double  sqrt_S = 1.4142135623730951;             /* sqrt(kLambdaW) */
    double  center[kMaxPos] = {};
    double  se_b[kMaxPos] = {
        0.7071067811865475, 0.7071067811865475, 0.7071067811865475, 0.7071067811865475,
        0.7071067811865475, 0.7071067811865475, 0.7071067811865475, 0.7071067811865475,
    };
    /* Smoothed online mean logit(q_max) per position for unobserved future rounds. */
    double  logit_q_ewma[kMaxPos] = {
        1.0986122886681098, 1.0986122886681098, 1.0986122886681098, 1.0986122886681098,
        1.0986122886681098, 1.0986122886681098, 1.0986122886681098, 1.0986122886681098,
    };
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
     * Uses q_max[r-1] when r <= n_q and q_max[r-1] is finite in [0, 1], else online logit_q_ewma.
     * Strictly non-increasing in depth_1based (prefix-closed). */
    double predict_marginal(int depth_1based, const float* q_max, int n_q,
                            double seq_bias = 0.0) const {
        if (depth_1based <= 0) return 1.0;
        double prod = 1.0;
        for (int r = 1; r <= depth_1based; ++r) {
            double z = logit_q_ewma[clamp_pos_idx(r)];
            if (q_max && r <= n_q) {
                const double q = (double)q_max[r - 1];
                if (std::isfinite(q) && q >= 0.0 && q <= 1.0)
                    z = spec_detail::safe_logit(q, kProbEps);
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
        for (int r = 1; r <= max_spec; ++r) {
            double z = logit_q_ewma[clamp_pos_idx(r)];
            if (q_max && r <= n_q) {
                const double q = (double)q_max[r - 1];
                if (std::isfinite(q) && q >= 0.0 && q <= 1.0)
                    z = spec_detail::safe_logit(q, kProbEps);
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

/* Stateful online estimator holding a fixed-size sliding ring buffer of censored (pos, z, y)
 * observations and fitting SpecOnlineParams via penalized-MLE Newton-Raphson with backtracking
 * line search and O(K) exact arrowhead Schur complement inversion. */
class SpecOnlineEstimator {
public:
    static constexpr int    kMaxPos       = SpecOnlineParams::kMaxPos;
    static constexpr int    kRingCap      = 512;
    static constexpr int    kRefitEvery   = 16;     /* chains between automatic Newton refits */
    static constexpr int    kMaxNewton    = 6;
    static constexpr int    kMaxBacktrack = 8;
    static constexpr double kRecencyDecay = 0.995;  /* exponential recency decay per observation */
    static constexpr double kQEwmaAlpha   = 0.05;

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
     *   depth:    number of drafted tokens that were actually verified (> 0)
     *   accepted: number of drafted tokens accepted in [0, depth]
     *   q_max:    per-round top-1 probability max_x Q_r(x) for r = 1 .. n_q
     *   n_q:      length of q_max
     * Right-censored: only positions 1 .. min(depth, accepted + 1) were evaluated by the verify. */
    void observe_chain(int depth, int accepted, const float* q_max, int n_q) {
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
        if (++chains_since_refit_ >= kRefitEvery) {
            refit();
            chains_since_refit_ = 0;
        }
    }

    /* Run damped Newton-Raphson on the L2-penalized logistic negative log-likelihood over the
     * sliding ring buffer and update params_ (with exact arrowhead inverse Hessian for LCB). */
    void refit() {
        if (ring_size_ <= 0) return;
        const double lw = SpecOnlineParams::kLambdaW;
        const double lb = SpecOnlineParams::kLambdaB;
        const double w0 = SpecOnlineParams::kDefaultSlope;

        double w = spec_detail::safe_clamp(params_.slope, SpecOnlineParams::kMinSlope, SpecOnlineParams::kMaxSlope);
        double b[kMaxPos];
        for (int k = 0; k < kMaxPos; ++k)
            b[k] = spec_detail::safe_clamp(params_.intercept[k],
                                           SpecOnlineParams::kMinIntercept,
                                           SpecOnlineParams::kMaxIntercept);

        /* Precompute recency weights for ring entries in chronological order (oldest -> newest). */
        double wt[kRingCap];
        const int oldest = (ring_head_ - ring_size_ + kRingCap) % kRingCap;
        double cur_w = 1.0;
        for (int age = 0; age < ring_size_; ++age) {
            const int idx = (ring_head_ - 1 - age + kRingCap) % kRingCap;
            wt[idx] = cur_w;
            cur_w *= kRecencyDecay;
        }

        auto eval_nll = [&](double tw, const double* tb) -> double {
            double loss = 0.5 * lw * (tw - w0) * (tw - w0);
            for (int k = 0; k < kMaxPos; ++k) loss += 0.5 * lb * tb[k] * tb[k];
            for (int j = 0; j < ring_size_; ++j) {
                const int idx = (oldest + j) % kRingCap;
                const Obs& o = ring_[idx];
                const double eta = tw * (double)o.z + tb[o.pos];
                loss += wt[idx] * (spec_detail::safe_log1pexp(eta) - (double)o.accepted * eta);
            }
            return loss;
        };

        double loss = eval_nll(w, b);
        if (!std::isfinite(loss)) return;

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
            for (int j = 0; j < ring_size_; ++j) {
                const int idx = (oldest + j) % kRingCap;
                const Obs& o = ring_[idx];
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
            /* Solve arrowhead SPD system H * d = g via exact O(K) Schur complement. */
            double S = H00;
            double rhs0 = g0;
            bool ok = true;
            for (int k = 0; k < kMaxPos; ++k) {
                if (!(Hkk[k] > 1e-12)) { ok = false; break; }
                const double u_over_d = H0k[k] / Hkk[k];
                S    -= u_over_d * H0k[k];
                rhs0 -= u_over_d * gk[k];
            }
            if (!ok || !(S > 1e-12)) break;
            const double d0 = rhs0 / S;
            double dk[kMaxPos];
            double grad_dot_d = g0 * d0;
            double max_step = std::fabs(d0);
            for (int k = 0; k < kMaxPos; ++k) {
                dk[k] = (gk[k] - H0k[k] * d0) / Hkk[k];
                grad_dot_d += gk[k] * dk[k];
                const double a = std::fabs(dk[k]);
                if (a > max_step) max_step = a;
            }
            if (!std::isfinite(grad_dot_d) || grad_dot_d <= 0.0) break;
            if (max_step < 1e-6) break;

            /* Armijo backtracking line search along the box-projected Newton step. */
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

        /* Recompute exact arrowhead Hessian at final (w, b) for LCB covariance diagnostics. */
        double H00 = lw;
        double H0k[kMaxPos] = {};
        double Hkk[kMaxPos];
        for (int k = 0; k < kMaxPos; ++k) Hkk[k] = lb;
        for (int j = 0; j < ring_size_; ++j) {
            const int idx = (oldest + j) % kRingCap;
            const Obs& o = ring_[idx];
            const double z = (double)o.z;
            const double p = spec_detail::safe_sigmoid(w * z + b[o.pos]);
            const double v = wt[idx] * p * (1.0 - p);
            H00        += v * z * z;
            H0k[o.pos] += v * z;
            Hkk[o.pos] += v;
        }
        double S = H00;
        for (int k = 0; k < kMaxPos; ++k) {
            if (!(Hkk[k] > 1e-12)) return;
            S -= (H0k[k] * H0k[k]) / Hkk[k];
        }
        if (!(S > 1e-12) || !std::isfinite(S) || !std::isfinite(w)) return;
        for (int k = 0; k < kMaxPos; ++k)
            if (!std::isfinite(b[k])) return;

        params_.slope  = spec_detail::safe_clamp(w, SpecOnlineParams::kMinSlope, SpecOnlineParams::kMaxSlope);
        params_.sqrt_S = std::sqrt(S);
        for (int k = 0; k < kMaxPos; ++k) {
            params_.intercept[k] = spec_detail::safe_clamp(b[k],
                                                           SpecOnlineParams::kMinIntercept,
                                                           SpecOnlineParams::kMaxIntercept);
            params_.center[k] = H0k[k] / Hkk[k];
            params_.se_b[k]   = 1.0 / std::sqrt(Hkk[k]);
        }
        ++params_.n_refits;
    }

    const SpecOnlineParams& params() const { return params_; }
    int64_t chains() const { return params_.n_chains; }
    int64_t observations() const { return params_.n_obs; }
    int64_t refits() const { return params_.n_refits; }

    /* Compute a shrunk per-sequence logit bias from its censored EWMA acceptance counts relative
     * to a neutral 0.5 baseline, bounded in [-2.0, +2.0] and zero when unmeasured. */
    static double seq_logit_bias(double acc_num, double acc_den) {
        if (!std::isfinite(acc_num) || !std::isfinite(acc_den) || acc_den <= 1e-6) return 0.0;
        const double num = acc_num < 0.0 ? 0.0 : (acc_num > acc_den ? acc_den : acc_num);
        /* Beta(2, 2) shrinkage prior centered at 0.5 -> logit 0.0. */
        const double prior = 4.0;
        const double p_shrunk = (num + 0.5 * prior) / (acc_den + prior);
        const double bias = spec_detail::safe_logit(p_shrunk, 0.05);
        return spec_detail::safe_clamp(bias, -2.0, 2.0);
    }

private:
    struct Obs {
        float   z = 0.0f;
        uint8_t pos = 0;
        uint8_t accepted = 0;
    };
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
 *   - Zero heap allocations. Returns total allocated draft slots sum_i out_k[i]. */
inline int spec_budget_allocate(int verify_budget, const SpecBudgetSeq* seqs, int n_seq, int* out_k) {
    if (!out_k || n_seq <= 0) return 0;
    if (!seqs) {
        for (int i = 0; i < n_seq; ++i) out_k[i] = 0;
        return 0;
    }
    /* Disabled (verify_budget <= 0): pass through every sequence's want unchanged. */
    if (verify_budget <= 0) {
        int tot = 0;
        for (int i = 0; i < n_seq; ++i) {
            const int w = seqs[i].want > 0 ? seqs[i].want : 0;
            out_k[i] = w;
            tot += w;
        }
        return tot;
    }
    const int d_budget = verify_budget - n_seq;
    if (d_budget <= 0) {
        for (int i = 0; i < n_seq; ++i) out_k[i] = 0;
        return 0;
    }
    int total_want = 0;
    for (int i = 0; i < n_seq; ++i) {
        const int w = seqs[i].want > 0 ? seqs[i].want : 0;
        total_want += w;
    }
    if (total_want <= d_budget) {
        for (int i = 0; i < n_seq; ++i) out_k[i] = seqs[i].want > 0 ? seqs[i].want : 0;
        return total_want;
    }

    for (int i = 0; i < n_seq; ++i) out_k[i] = 0;
    int allocated = 0;
    while (allocated < d_budget) {
        int    best = -1;
        double best_score = -1.0;
        for (int i = 0; i < n_seq; ++i) {
            const int w = seqs[i].want > 0 ? seqs[i].want : 0;
            if (out_k[i] >= w) continue;
            const double sc = spec_budget_slot_score(seqs[i], out_k[i] + 1);
            if (best < 0 || sc > best_score + 1e-12 ||
                (std::fabs(sc - best_score) <= 1e-12 &&
                 (seqs[i].starve_steps > seqs[best].starve_steps ||
                  (seqs[i].starve_steps == seqs[best].starve_steps &&
                   seqs[i].remaining_tokens < seqs[best].remaining_tokens)))) {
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
