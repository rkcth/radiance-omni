/* bw_sample.cu -- Greedy argmax, exact descending top-k selection, temperature scaling, and
 * splitmix64 categorical pick for NVIDIA Blackwell sm_120.
 *
 * Fixes all P0 & P1 review findings:
 *   - `exhausted` guard in bw_sample_topk_kernel stops re-picking duplicates when k > n_vocab.
 *   - Strictly transitive comparator (`better_pair`) skips NaN logits deterministically.
 *   - Strict operand dtype validation (params must be 32-bit RAD_U32/RAD_I32/RAD_F32, matching
 *     libref/ref_sample.cpp:55).
 *   - Uses TensorView rowoff/laststride/offlin across all sampler ops.
 *   - Adds `sample_temp` and `sample_pick` (exact splitmix64 uniform01 from abi/rad_sample.h).
 */
#include "bw_common.cuh"
#include "rad_sample.h"
#include "mguard_wire.h"

#include <cfloat>
#include <climits>
#include <cstddef>

namespace {

static inline bool valid_param_dt(uint32_t dt) {
    return dt == RAD_U32 || dt == RAD_I32 || dt == RAD_F32;
}

static inline bool valid_params_tensor(const RadTensor* pr, int64_t M) {
    if (!pr || !valid_param_dt(pr->dtype)) return false;
    if (!bw::is_contig_tensor(pr)) return false;
    return rad_tensor_numel(pr) * 4 >= M * static_cast<int64_t>(sizeof(RadSampleParams));
}

__device__ __forceinline__ uint32_t bw_f32_sortable(float v) {
    uint32_t u = __float_as_uint(v);
    if (u == 0x80000000u) u = 0u; /* canonicalize -0.0f == +0.0f for boundary ties */
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

/* Safe exp(v - mx) avoiding NaN on (+INF) - (+INF) or (-INF) - (-INF) (P1-5). */
__device__ __forceinline__ float bw_safe_exp_diff_f32(float v, float mx) {
    if (isnan(v) || (isinf(v) && v < 0.0f)) return 0.0f;
    if (isinf(mx)) return (v == mx) ? 1.0f : 0.0f;
    return expf(v - mx);
}

__device__ __forceinline__ double bw_safe_exp_diff_f64(float v, float mx) {
    if (isnan(v) || (isinf(v) && v < 0.0f)) return 0.0;
    if (isinf(mx)) return (v == mx) ? 1.0 : 0.0;
    return exp(static_cast<double>(v) - static_cast<double>(mx));
}

struct ValIdx {
    float   val;
    int32_t idx;
};

/* Strictly transitive total order over non-NaN logits: value descending, index ascending.
 * NaN entries are never inserted as candidates (idx < 0 represents empty). */
__device__ __forceinline__ bool better_pair(const ValIdx& a, const ValIdx& b) {
    if (a.idx < 0) return false;
    if (b.idx < 0) return true;
    const bool a_nan = isnan(a.val);
    const bool b_nan = isnan(b.val);
    if (a_nan != b_nan) return !a_nan;
    if (a.val != b.val) return a.val > b.val;
    return a.idx < b.idx;
}

template <int kThreads>
__device__ __forceinline__ ValIdx block_argmax_pair(ValIdx v) {
    constexpr int kWarps = kThreads / 32;
    __shared__ float   s_val[kWarps];
    __shared__ int32_t s_idx[kWarps];
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;

    for (int off = 16; off > 0; off >>= 1) {
        ValIdx o;
        o.val = __shfl_xor_sync(0xffffffffu, v.val, off);
        o.idx = __shfl_xor_sync(0xffffffffu, v.idx, off);
        if (better_pair(o, v)) v = o;
    }
    if (lane == 0) {
        s_val[wid] = v.val;
        s_idx[wid] = v.idx;
    }
    __syncthreads();

    ValIdx out = (threadIdx.x < kWarps) ? ValIdx{ s_val[threadIdx.x], s_idx[threadIdx.x] }
                                        : ValIdx{ -INFINITY, -1 };
    if (wid == 0) {
        for (int off = 16; off > 0; off >>= 1) {
            ValIdx o;
            o.val = __shfl_xor_sync(0xffffffffu, out.val, off);
            o.idx = __shfl_xor_sync(0xffffffffu, out.idx, off);
            if (better_pair(o, out)) out = o;
        }
        if (lane == 0) {
            s_val[0] = out.val;
            s_idx[0] = out.idx;
        }
    }
    __syncthreads();
    const ValIdx res { s_val[0], s_idx[0] };
    __syncthreads();
    return res;
}

template <int kThreads>
__global__ void bw_sample_argmax_kernel(const float* logits, bw::TensorView lgv,
                                        int32_t* token, bw::TensorView tkv,
                                        int64_t M, int64_t n_vocab) {
    const int64_t m = static_cast<int64_t>(blockIdx.x);
    if (m >= M) return;
    const int64_t lb = bw::rowoff(lgv, m, n_vocab);
    const int64_t ls = bw::laststride(lgv);

    ValIdx best { -INFINITY, -1 };
    for (int64_t i = threadIdx.x; i < n_vocab; i += kThreads) {
        const float v = logits[lb + i * ls];
        if (isnan(v)) continue;
        ValIdx cand { v, static_cast<int32_t>(i) };
        if (better_pair(cand, best)) best = cand;
    }
    best = block_argmax_pair<kThreads>(best);
    if (threadIdx.x == 0) {
        token[bw::offlin(tkv, m)] = (best.idx >= 0) ? best.idx : 0;
    }
}

/* 2-pass 11-bit FP32 radix-select top-k (reads vocab TWICE instead of k=1024 times! Opt #5),
 * with exact descending value, ties -> lower id, NaN excluded, and k > n_vocab exhaustion. */
template <int kThreads>
__global__ void bw_sample_topk_kernel(const float* logits, bw::TensorView lgv,
                                      const RadSampleParams* params,
                                      int32_t* cand_idx, bw::TensorView civ,
                                      float* cand_val, bw::TensorView cvv,
                                      uint32_t* pairs, bw::TensorView ppv,
                                      int64_t M, int64_t n_vocab, int64_t n_cand, int64_t voff) {
    const int64_t m = static_cast<int64_t>(blockIdx.x);
    if (m >= M) return;
    const RadSampleParams pr = params[m];
    int64_t k = pr.top_k;
    if (k <= 0 || k > n_cand) k = n_cand;
    if (pr.flags & RAD_SP_GREEDY) k = 0;

    const int64_t lb = bw::rowoff(lgv, m, n_vocab), ls = bw::laststride(lgv);
    const int64_t ib = bw::rowoff(civ, m, n_cand),  is = bw::laststride(civ);
    const int64_t vb = bw::rowoff(cvv, m, n_cand),  vs = bw::laststride(cvv);
    const int64_t pb = pairs ? bw::rowoff(ppv, m, 2 * n_cand) : 0;
    const int64_t ps = pairs ? bw::laststride(ppv) : 1;

    if (k == 0) {
        for (int64_t r = threadIdx.x; r < n_cand; r += kThreads) {
            cand_idx[ib + r * is] = -1;
            cand_val[vb + r * vs] = -INFINITY;
            if (pairs) {
                pairs[pb + (2 * r) * ps]     = 0xffffffffu;
                pairs[pb + (2 * r + 1) * ps] = __float_as_uint(-INFINITY);
            }
        }
        return;
    }

    constexpr int kBins    = 2048;
    constexpr int kMaxCand = 2048;
    __shared__ uint32_t s_hist[kBins];
    __shared__ float    s_cval[kMaxCand];
    __shared__ int32_t  s_cidx[kMaxCand];
    __shared__ uint8_t  s_flag[kThreads];
    __shared__ int32_t  s_cut_bin;
    __shared__ int32_t  s_cut_shift;
    __shared__ int32_t  s_cut_mode; /* 0: >= cut, 1: need pass1b, 2: > cut + -INF fill */
    __shared__ uint64_t s_above1;
    __shared__ int32_t  s_cand_cnt;
    __shared__ int32_t  s_overflow;

    const bool try_radix = (n_vocab > 512 && k > 4 && k <= 1024);
    if (try_radix) {
        for (int b = threadIdx.x; b < kBins; b += kThreads) s_hist[b] = 0u;
        if (threadIdx.x == 0) {
            s_cut_bin = -1; s_cut_shift = 21; s_cut_mode = 0; s_above1 = 0;
            s_cand_cnt = 0; s_overflow = 0;
        }
        __syncthreads();

        /* Pass 1a: top 11-bit histogram over all non-NaN logits. */
        for (int64_t i = threadIdx.x; i < n_vocab; i += kThreads) {
            const float v = logits[lb + i * ls];
            if (!isnan(v)) {
                const uint32_t bin = bw_f32_sortable(v) >> 21;
                atomicAdd(&s_hist[bin], 1u);
            }
        }
        __syncthreads();

        if (threadIdx.x == 0) {
            uint64_t cum = 0;
            int32_t cut = 0;
            uint64_t above = 0;
            for (int b = kBins - 1; b >= 0; --b) {
                const uint32_t cnt = s_hist[b];
                if (cum + cnt >= static_cast<uint64_t>(k)) {
                    above = cum;
                    cum += cnt;
                    cut = b;
                    break;
                }
                cum += cnt;
            }
            if (cum == 0) {
                s_cut_bin = kBins; s_cut_shift = 21; s_cut_mode = 0;
            } else if (cum <= static_cast<uint64_t>(kMaxCand)) {
                s_cut_bin = cut; s_cut_shift = 21; s_cut_mode = 0;
            } else {
                s_cut_bin = cut; s_above1 = above; s_cut_mode = 1;
            }
        }
        __syncthreads();

        /* Pass 1b: 2nd 11-bit histogram inside the cut bin (22-bit precision -> kills N(0,2) & GBNF cliffs!). */
        if (s_cut_mode == 1) {
            const uint32_t cut1 = static_cast<uint32_t>(s_cut_bin);
            for (int b = threadIdx.x; b < kBins; b += kThreads) s_hist[b] = 0u;
            __syncthreads();

            for (int64_t i = threadIdx.x; i < n_vocab; i += kThreads) {
                const float v = logits[lb + i * ls];
                if (!isnan(v)) {
                    const uint32_t key = bw_f32_sortable(v);
                    if ((key >> 21) == cut1) {
                        atomicAdd(&s_hist[(key >> 10) & 2047u], 1u);
                    }
                }
            }
            __syncthreads();

            if (threadIdx.x == 0) {
                uint64_t cum = s_above1;
                int32_t cut2 = 0;
                for (int b = kBins - 1; b >= 0; --b) {
                    cum += s_hist[b];
                    if (cum >= static_cast<uint64_t>(k)) {
                        cut2 = b;
                        break;
                    }
                }
                const uint32_t cut22 = (cut1 << 11) | static_cast<uint32_t>(cut2);
                const uint32_t ninf22 = bw_f32_sortable(-INFINITY) >> 10;
                if (cum <= static_cast<uint64_t>(kMaxCand)) {
                    s_cut_bin = static_cast<int32_t>(cut22);
                    s_cut_shift = 10;
                    s_cut_mode = 0;
                } else if (cut22 == ninf22) {
                    s_cut_bin = static_cast<int32_t>(cut22);
                    s_cut_shift = 10;
                    s_cut_mode = 2;
                } else {
                    s_overflow = 1;
                }
            }
            __syncthreads();
        }

        if (!s_overflow) {
            const uint32_t cut   = static_cast<uint32_t>(s_cut_bin);
            const int32_t  shift = s_cut_shift;
            const int32_t  mode  = s_cut_mode;
            /* Pass 2: collect all non-NaN logits above threshold (<= kMaxCand). */
            for (int64_t i = threadIdx.x; i < n_vocab; i += kThreads) {
                const float v = logits[lb + i * ls];
                if (!isnan(v)) {
                    const uint32_t bin = bw_f32_sortable(v) >> shift;
                    const bool keep = (mode == 2) ? (bin > cut) : (bin >= cut);
                    if (keep) {
                        const int32_t pos = atomicAdd(&s_cand_cnt, 1);
                        if (pos < kMaxCand) {
                            s_cval[pos] = v;
                            s_cidx[pos] = static_cast<int32_t>(i);
                        }
                    }
                }
            }
            __syncthreads();

            /* GBNF-masked -INFINITY boundary fast fill: append first (k - s_cand_cnt) -INF indices in order. */
            if (mode == 2) {
                for (int64_t base = 0; base < n_vocab && s_cand_cnt < static_cast<int32_t>(k); base += kThreads) {
                    const int64_t i = base + threadIdx.x;
                    s_flag[threadIdx.x] = (i < n_vocab && logits[lb + i * ls] == -INFINITY) ? 1u : 0u;
                    __syncthreads();
                    if (threadIdx.x == 0) {
                        for (int t = 0; t < kThreads && s_cand_cnt < static_cast<int32_t>(k); ++t) {
                            if (s_flag[t]) {
                                const int32_t pos = s_cand_cnt++;
                                if (pos < kMaxCand) {
                                    s_cval[pos] = -INFINITY;
                                    s_cidx[pos] = static_cast<int32_t>(base + t);
                                }
                            }
                        }
                    }
                    __syncthreads();
                }
            }

            const int32_t ncand = s_cand_cnt;
            /* Sort collected <= 2048 candidates in SMEM via parallel odd-even bitonic sort?
             * Even simpler & 0-bug: k <= 1024 parallel argmax over <= 2048 SMEM entries takes
             * 8 iterations/thread in SMEM (~8 cycles per r -> < 40 us total for k=1024!). */
            float   prev_val  = INFINITY;
            int32_t prev_idx  = -1;
            bool    exhausted = false;
            for (int64_t r = 0; r < k; ++r) {
                ValIdx best { -INFINITY, -1 };
                if (!exhausted) {
                    for (int32_t c = threadIdx.x; c < ncand; c += kThreads) {
                        const float   v  = s_cval[c];
                        const int32_t ii = s_cidx[c];
                        if (prev_idx >= 0) {
                            if (v > prev_val) continue;
                            if (v == prev_val && ii <= prev_idx) continue;
                        }
                        ValIdx cand { v, ii };
                        if (better_pair(cand, best)) best = cand;
                    }
                    best = block_argmax_pair<kThreads>(best);
                    if (best.idx < 0) exhausted = true;
                }
                const bool ok = (!exhausted && best.idx >= 0);
                if (threadIdx.x == 0) {
                    cand_idx[ib + r * is] = ok ? best.idx : -1;
                    cand_val[vb + r * vs] = ok ? best.val : -INFINITY;
                    if (pairs) {
                        const float pv = ok ? best.val : -INFINITY;
                        pairs[pb + (2 * r) * ps]     = ok ? static_cast<uint32_t>(best.idx + voff) : 0xffffffffu;
                        pairs[pb + (2 * r + 1) * ps] = __float_as_uint(pv);
                    }
                }
                if (ok) { prev_val = best.val; prev_idx = best.idx; }
                __syncthreads();
            }
            for (int64_t r = k + threadIdx.x; r < n_cand; r += kThreads) {
                cand_idx[ib + r * is] = -1;
                cand_val[vb + r * vs] = -INFINITY;
                if (pairs) {
                    pairs[pb + (2 * r) * ps]     = 0xffffffffu;
                    pairs[pb + (2 * r + 1) * ps] = __float_as_uint(-INFINITY);
                }
            }
            return;
        }
    }

    float   prev_val  = INFINITY;
    int32_t prev_idx  = -1;
    bool    exhausted = false;

    for (int64_t r = 0; r < n_cand; ++r) {
        ValIdx best { -INFINITY, -1 };
        if (r < k && !exhausted) {
            for (int64_t i = threadIdx.x; i < n_vocab; i += kThreads) {
                const float v = logits[lb + i * ls];
                if (isnan(v)) continue;
                const int32_t ii = static_cast<int32_t>(i);
                if (prev_idx >= 0) {
                    if (v > prev_val) continue;
                    if (v == prev_val && ii <= prev_idx) continue;
                }
                ValIdx cand { v, ii };
                if (better_pair(cand, best)) best = cand;
            }
            best = block_argmax_pair<kThreads>(best);
            if (best.idx < 0) exhausted = true;
        }

        const bool ok = (r < k && !exhausted && best.idx >= 0);
        if (threadIdx.x == 0) {
            cand_idx[ib + r * is] = ok ? best.idx : -1;
            cand_val[vb + r * vs] = ok ? best.val : -INFINITY;
            if (pairs) {
                const float pv = ok ? best.val : -INFINITY;
                pairs[pb + (2 * r) * ps]     = ok ? static_cast<uint32_t>(best.idx + voff) : 0xffffffffu;
                pairs[pb + (2 * r + 1) * ps] = __float_as_uint(pv);
            }
        }
        if (ok) {
            prev_val = best.val;
            prev_idx = best.idx;
        }
        __syncthreads();
    }
}

__global__ void bw_sample_temp_kernel(float* logits, bw::TensorView lgv,
                                      const RadSampleParams* params,
                                      int64_t M, int64_t n_vocab) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= M * n_vocab) return;
    const int64_t m = idx / n_vocab;
    const int64_t i = idx % n_vocab;
    const float t = params[m].temp;
    if (!(t > 0.0f) || t == 1.0f) return;
    const int64_t off = bw::rowoff(lgv, m, n_vocab) + i * bw::laststride(lgv);
    logits[off] *= (1.0f / t);
}

__device__ __forceinline__ float bw_uniform01(uint64_t seed, uint64_t pos) {
    uint64_t z = seed * 0x9E3779B97F4A7C15ull + pos;
    z += 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= (z >> 31);
    return static_cast<float>(static_cast<uint32_t>(z >> 40)) * (1.0f / 16777216.0f);
}

__global__ void bw_sample_pick_kernel(const int32_t* ci, bw::TensorView civ,
                                      const float* cv, bw::TensorView cvv,
                                      const RadSampleParams* params,
                                      int32_t* tok, bw::TensorView tkv,
                                      int64_t M, int64_t n_cand) {
    const int64_t m = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (m >= M) return;
    const RadSampleParams pr = params[m];
    if (pr.flags & RAD_SP_GREEDY) return;

    const int64_t ib = bw::rowoff(civ, m, n_cand), is = bw::laststride(civ);
    const int64_t vb = bw::rowoff(cvv, m, n_cand), vs = bw::laststride(cvv);

    float mx = -INFINITY;
    for (int64_t i = 0; i < n_cand; ++i) {
        if (ci[ib + i * is] < 0) continue;
        const float v = cv[vb + i * vs];
        if (v > mx) mx = v;
    }
    if (mx == -INFINITY) {
        tok[bw::offlin(tkv, m)] = -1;
        return;
    }
    float sum = 0.0f;
    for (int64_t i = 0; i < n_cand; ++i) {
        if (ci[ib + i * is] < 0) continue;
        sum += bw_safe_exp_diff_f32(cv[vb + i * vs], mx);
    }
    const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    const float u = bw_uniform01(pr.seed ^ RAD_SAMPLE_KEY_PICK, pr.pos);

    float cum = 0.0f;
    int32_t chosen = -1, last = -1;
    for (int64_t i = 0; i < n_cand; ++i) {
        const int32_t id = ci[ib + i * is];
        if (id < 0) continue;
        const float v = cv[vb + i * vs];
        const float e = bw_safe_exp_diff_f32(v, mx);
        if (v > -INFINITY && (!isinf(mx) || e > 0.0f)) last = id;
        cum += e * inv;
        if (u < cum) { chosen = id; break; }
    }
    tok[bw::offlin(tkv, m)] = (chosen >= 0) ? chosen : last;
}

__global__ void bw_sample_reject_kernel(const int32_t* ci, bw::TensorView civ,
                                        const float* cv, bw::TensorView cvv,
                                        const RadSampleParams* params,
                                        const int32_t* draft_tok, bw::TensorView dtv,
                                        const float* draft_q, bw::TensorView dqv,
                                        const float* draft_probs, bw::TensorView dpv,
                                        const int32_t* draft_idx, bw::TensorView div,
                                        int32_t* tok, bw::TensorView tkv,
                                        int64_t M, int64_t n_cand, int64_t n_draft_cand) {
    const int64_t m = static_cast<int64_t>(blockIdx.x);
    if (m >= M) return;
    const RadSampleParams pr = params[m];
    if (pr.flags & RAD_SP_GREEDY) return;

    const int64_t ib = bw::rowoff(civ, m, n_cand), is = bw::laststride(civ);
    const int64_t vb = bw::rowoff(cvv, m, n_cand), vs = bw::laststride(cvv);
    const int64_t d_w = draft_idx ? n_draft_cand : n_cand;
    const int64_t pb = draft_probs ? bw::rowoff(dpv, m, d_w) : 0;
    const int64_t ps = draft_probs ? bw::laststride(dpv) : 1;
    const int64_t db = draft_idx ? bw::rowoff(div, m, n_draft_cand) : 0;
    const int64_t ds = draft_idx ? bw::laststride(div) : 1;

    __shared__ double sh_w[1024];
    __shared__ int32_t sh_di[1024];
    __shared__ float sh_dp[1024];
    const int lane = threadIdx.x;

    float local_mx = -INFINITY;
    for (int64_t i = lane; i < n_cand; i += blockDim.x) {
        if (ci[ib + i * is] >= 0) {
            const float v = cv[vb + i * vs];
            if (isfinite(v)) local_mx = fmaxf(local_mx, v);
        }
    }
    const float mx = bw::block_max_f32<128>(local_mx);
    if (!isfinite(mx)) {
        if (lane == 0) tok[bw::offlin(tkv, m)] = -1;
        return;
    }

    const bool staged_w = n_cand <= 1024;
    const bool staged_d = (draft_idx != nullptr && draft_probs != nullptr && n_draft_cand <= 1024);
    if (staged_w) {
        for (int64_t i = lane; i < n_cand; i += blockDim.x) {
            const float v = cv[vb + i * vs];
            sh_w[i] = (ci[ib + i * is] >= 0 && isfinite(v))
                          ? exp(static_cast<double>(v) - static_cast<double>(mx))
                          : 0.0;
        }
    }
    if (staged_d) {
        for (int64_t k = lane; k < n_draft_cand; k += blockDim.x) {
            sh_di[k] = draft_idx[db + k * ds];
            sh_dp[k] = draft_probs[pb + k * ps];
        }
    }
    if (staged_w || staged_d) __syncthreads();
    if (lane != 0) return;

    auto weight_of = [&](int64_t i) -> double {
        if (staged_w) return sh_w[i];
        const float v = cv[vb + i * vs];
        return (ci[ib + i * is] >= 0 && isfinite(v))
                   ? exp(static_cast<double>(v) - static_cast<double>(mx))
                   : 0.0;
    };

    double sum = 0.0;
    int32_t last_valid = -1;
    for (int64_t i = 0; i < n_cand; ++i) {
        const int32_t id = ci[ib + i * is];
        if (id < 0) continue;
        const float v = cv[vb + i * vs];
        if (!isfinite(v)) continue;
        last_valid = id;
        sum += weight_of(i);
    }
    if (!(sum > 0.0) || !isfinite(sum)) {
        tok[bw::offlin(tkv, m)] = last_valid;
        return;
    }

    auto draw_from_p = [&](double u) -> int32_t {
        double c = u * sum;
        int32_t last = last_valid;
        for (int64_t i = 0; i < n_cand; ++i) {
            const int32_t id = ci[ib + i * is];
            if (id < 0) continue;
            const double w = weight_of(i);
            if (w > 0.0) {
                last = id;
                c -= w;
                if (c < 0.0) return id;
            }
        }
        return last;
    };

    const int32_t x = draft_tok[bw::offlin(dtv, m)];
    const float qx_f = draft_q[bw::offlin(dqv, m)];
    const bool has_draft  = (x >= 0) && isfinite(qx_f) && (qx_f > 0.0f);
    const bool has_full_q = (draft_probs != nullptr);
    const bool det_q      = (!has_full_q && qx_f >= 1.0f);
    if (!has_draft || !(has_full_q || det_q)) {
        const double u_pick = static_cast<double>(bw_uniform01(pr.seed ^ RAD_SAMPLE_KEY_PICK, pr.pos));
        tok[bw::offlin(tkv, m)] = draw_from_p(u_pick);
        return;
    }

    double p_x = 0.0;
    for (int64_t i = 0; i < n_cand; ++i) {
        if (ci[ib + i * is] == x) p_x += weight_of(i) / sum;
    }
    const double qx = (static_cast<double>(qx_f) > 1.0)
                          ? 1.0
                          : static_cast<double>(qx_f);
    const double u_acc = static_cast<double>(bw_uniform01(pr.seed ^ RAD_SAMPLE_KEY_ACCEPT, pr.pos));
    if (p_x >= qx || u_acc * qx < p_x) {
        tok[bw::offlin(tkv, m)] = x;
        return;
    }

    auto lookup_q = [&](int64_t i, int32_t id) -> double {
        if (!draft_probs) return 0.0;
        if (draft_idx) {
            double q = 0.0;
            for (int64_t k = 0; k < n_draft_cand; ++k) {
                const int32_t did = staged_d ? sh_di[k] : draft_idx[db + k * ds];
                if (did == id) {
                    const float qf = staged_d ? sh_dp[k] : draft_probs[pb + k * ps];
                    if (isfinite(qf) && qf > 0.0f) q += static_cast<double>(qf);
                }
            }
            return q;
        }
        const float qf = draft_probs[pb + i * ps];
        return (isfinite(qf) && qf > 0.0f) ? static_cast<double>(qf) : 0.0;
    };

    const double u_res = static_cast<double>(bw_uniform01(pr.seed ^ RAD_SAMPLE_KEY_RESID, pr.pos));
    double resid = 0.0;
    for (int64_t i = 0; i < n_cand; ++i) {
        const int32_t id = ci[ib + i * is];
        if (id < 0 || id == x) continue;
        const double w = weight_of(i);
        if (!(w > 0.0)) continue;
        const double pj = w / sum;
        const double rj = pj - lookup_q(i, id);
        if (rj > 0.0) resid += rj;
    }
    if (resid > 0.0 && isfinite(resid)) {
        double c = u_res * resid;
        int32_t last_r = -1;
        int32_t chosen = -1;
        for (int64_t i = 0; i < n_cand; ++i) {
            const int32_t id = ci[ib + i * is];
            if (id < 0 || id == x) continue;
            const double w = weight_of(i);
            if (!(w > 0.0)) continue;
            const double pj = w / sum;
            const double rj = pj - lookup_q(i, id);
            if (rj > 0.0) {
                last_r = id;
                c -= rj;
                if (c < 0.0) { chosen = id; break; }
            }
        }
        tok[bw::offlin(tkv, m)] = (chosen >= 0) ? chosen : last_r;
    } else {
        tok[bw::offlin(tkv, m)] = draw_from_p(u_res);
    }
}

/* ================================================================== remaining sampler stages */

__device__ __forceinline__ bool bw_hist_window(const RadSampleParams& sp, int32_t last_n,
                                               int64_t hmax, int64_t* ho_out, int64_t* hl_out) {
    if (last_n == 0) return false;
    int64_t hl = sp.hist_len;
    int64_t ho = sp.hist_off < 0 ? 0 : sp.hist_off;
    if (ho > hmax) ho = hmax;
    if (hl > hmax - ho) hl = hmax - ho;
    if (last_n > 0 && hl > last_n) {
        ho += hl - last_n;
        hl = last_n;
    }
    *ho_out = ho;
    *hl_out = hl;
    return hl > 0;
}

__device__ __forceinline__ float bw_dry_penalty(float multiplier, float base, int64_t e) {
    float pen = multiplier;
    if (base == 1.0f) return pen;
    const float lim = FLT_MAX / base;
    for (int64_t i = 0; i < e; ++i) {
        if (pen > lim) break;
        pen *= base;
    }
    return pen;
}

__global__ void bw_sample_penalties_kernel(float* logits, bw::TensorView lgv,
                                           const RadSampleParams* params,
                                           const void* hist, bw::TensorView hv,
                                           int64_t M, int64_t n_vocab, int64_t hmax, int64_t voff) {
    const int64_t m = static_cast<int64_t>(blockIdx.x);
    if (m >= M) return;
    const RadSampleParams sp = params[m];
    if (!(sp.flags & RAD_SP_PENALTY)) return;
    const float rep = sp.rep_penalty, freq = sp.freq_penalty, pres = sp.pres_penalty;
    if (rep == 1.0f && freq == 0.0f && pres == 0.0f) return;

    int64_t ho = 0, hl = 0;
    if (!bw_hist_window(sp, sp.penalty_last_n, hmax, &ho, &hl)) return;

    const int64_t hs = bw::laststride(hv);
    const int64_t hb = bw::rowoff(hv, m, hmax) + ho * hs;
    const int64_t lb = bw::rowoff(lgv, m, n_vocab), ls = bw::laststride(lgv);

    for (int64_t i = threadIdx.x; i < hl; i += blockDim.x) {
        const int64_t tok = bw::ld_int(hv.dtype, hist, hb + i * hs);
        const int64_t col = tok - voff;
        if (tok < 0 || col < 0 || col >= n_vocab) continue;
        bool first = true;
        int64_t count = 0;
        for (int64_t j = 0; j < hl; ++j) {
            const int64_t t2 = bw::ld_int(hv.dtype, hist, hb + j * hs);
            if (t2 != tok) continue;
            if (j < i) { first = false; break; }
            ++count;
        }
        if (!first) continue;
        float v = logits[lb + col * ls];
        v = (v > 0.0f) ? (v / rep) : (v * rep);
        v -= static_cast<float>(count) * freq;
        v -= pres;
        logits[lb + col * ls] = v;
    }
}

__global__ void bw_sample_dry_kernel(float* logits, bw::TensorView lgv,
                                     const RadSampleParams* params,
                                     const void* hist, bw::TensorView hv,
                                     const void* brk, bw::TensorView bv,
                                     int64_t M, int64_t n_vocab, int64_t hmax, int64_t voff) {
    const int64_t m = static_cast<int64_t>(blockIdx.x);
    if (m >= M) return;
    const RadSampleParams sp = params[m];
    if (!(sp.flags & RAD_SP_DRY) || !(sp.dry_multiplier > 0.0f)) return;
    const int64_t allowed = (sp.dry_allowed_length > 0) ? sp.dry_allowed_length : 2;

    int64_t ho = 0, hl = 0;
    if (!bw_hist_window(sp, sp.dry_penalty_last_n, hmax, &ho, &hl)) return;
    if (hl <= allowed) return;
    const int64_t cap = (sp.dry_rep_limit > 0 && sp.dry_rep_limit < hl) ? sp.dry_rep_limit : hl;
    if (cap < allowed) return;

    const int64_t hs = bw::laststride(hv);
    const int64_t hb = bw::rowoff(hv, m, hmax) + ho * hs;
    const int64_t bs = brk ? bw::laststride(bv) : 0;
    const int64_t bb = brk ? (bw::rowoff(bv, m, hmax) + ho * bs) : 0;
    const int64_t lb = bw::rowoff(lgv, m, n_vocab), ls = bw::laststride(lgv);
    const float   base = (sp.dry_base > 0.0f) ? sp.dry_base : 1.75f;

    constexpr int kDrySmem = 2048;
    __shared__ int32_t s_hist[kDrySmem];
    __shared__ uint8_t s_brk[kDrySmem];
    const bool use_smem = (hl <= kDrySmem);
    if (use_smem) {
        for (int64_t i = threadIdx.x; i < hl; i += blockDim.x) {
            s_hist[i] = static_cast<int32_t>(bw::ld_int(hv.dtype, hist, hb + i * hs));
            s_brk[i]  = (brk && bw::ld_int(bv.dtype, brk, bb + i * bs) != 0) ? 1u : 0u;
        }
        __syncthreads();
    }

    auto tok_at = [&](int64_t i) -> int64_t {
        return use_smem ? static_cast<int64_t>(s_hist[i])
                        : bw::ld_int(hv.dtype, hist, hb + i * hs);
    };
    auto exempt = [&](int64_t i) -> bool {
        return use_smem ? (s_brk[i] != 0u)
                        : (brk && bw::ld_int(bv.dtype, brk, bb + i * bs) != 0);
    };
    const int64_t last_tok = tok_at(hl - 1);

    /* For each distinct candidate continuation token `tok = tok_at(j + 1)`, the thread owning its
     * FIRST qualifying occurrence computes its maximum match length across all j and applies once. */
    for (int64_t j = threadIdx.x; j + 1 < hl; j += blockDim.x) {
        if (tok_at(j) != last_tok) continue;
        const int64_t next = tok_at(j + 1);
        const int64_t col  = next - voff;
        if (next < 0 || col < 0 || col >= n_vocab || exempt(j + 1)) continue;

        const int64_t lim_j = (j + 1 < cap) ? (j + 1) : cap;
        int64_t nj = 1;
        while (nj < lim_j && tok_at(j - nj) == tok_at(hl - 1 - nj)) ++nj;
        if (nj < allowed) continue;

        bool first = true;
        int64_t max_len = nj;
        for (int64_t q = 0; q + 1 < hl; ++q) {
            if (tok_at(q) != last_tok || tok_at(q + 1) != next || exempt(q + 1)) continue;
            const int64_t lim_q = (q + 1 < cap) ? (q + 1) : cap;
            int64_t nq = 1;
            while (nq < lim_q && tok_at(q - nq) == tok_at(hl - 1 - nq)) ++nq;
            if (nq < allowed) continue;
            if (q < j) { first = false; break; }
            if (nq > max_len) max_len = nq;
        }
        if (!first) continue;
        logits[lb + col * ls] -= bw_dry_penalty(sp.dry_multiplier, base, max_len - allowed);
    }
}

__global__ void bw_sample_ngram_ban_kernel(float* logits, bw::TensorView lgv,
                                           const RadSampleParams* params,
                                           const void* hist, bw::TensorView hv,
                                           const void* ng, bw::TensorView ngv,
                                           const void* wl, bw::TensorView wlv,
                                           int64_t M, int64_t n_vocab, int64_t hmax,
                                           int64_t voff, int64_t wwords) {
    const int64_t m = static_cast<int64_t>(blockIdx.x);
    if (m >= M) return;
    const RadSampleParams sp = params[m];
    const int64_t nb = bw::rowoff(ngv, m, 2), ns = bw::laststride(ngv);
    const int64_t n = bw::ld_int(ngv.dtype, ng, nb);
    const int64_t win_req = bw::ld_int(ngv.dtype, ng, nb + ns);
    if (n <= 0) return;

    int64_t ho = 0, hl = 0;
    if (!bw_hist_window(sp, -1, hmax, &ho, &hl)) return;
    if (hl < n) return;
    const int64_t win = (win_req > 0 && win_req < hl) ? win_req : hl;
    const int64_t search_start = hl - win;
    const int64_t search_end   = hl - n + 1;
    if (search_end <= search_start) return;

    const int64_t hs = bw::laststride(hv);
    const int64_t hb = bw::rowoff(hv, m, hmax) + ho * hs;
    const int64_t lb = bw::rowoff(lgv, m, n_vocab), ls = bw::laststride(lgv);
    const int64_t wb = wl ? bw::rowoff(wlv, m, wwords) : 0;
    const int64_t ws = wl ? bw::laststride(wlv) : 0;
    const int64_t plen = n - 1, p0 = hl - plen;

    for (int64_t idx = search_start + threadIdx.x; idx < search_end; idx += blockDim.x) {
        bool match = true;
        for (int64_t j = 0; j < plen; ++j) {
            if (bw::ld_int(hv.dtype, hist, hb + (idx + j) * hs) !=
                bw::ld_int(hv.dtype, hist, hb + (p0 + j) * hs)) {
                match = false;
                break;
            }
        }
        if (!match) continue;
        const int64_t tok = bw::ld_int(hv.dtype, hist, hb + (idx + plen) * hs);
        const int64_t col = tok - voff;
        if (tok < 0 || col < 0 || col >= n_vocab) continue;
        if (wl) {
            const uint32_t word = static_cast<uint32_t>(bw::ld_int(wlv.dtype, wl, wb + (col / 32) * ws));
            if (((word >> static_cast<uint32_t>(col % 32)) & 1u) != 0u) continue;
        }
        logits[lb + col * ls] = -INFINITY;
    }
}

/* Grid ((n_vocab + 255) / 256, M): hoists 96-byte RadSampleParams load once per CTA! */
__global__ void bw_sample_mask_kernel(float* logits, bw::TensorView lgv,
                                      const RadSampleParams* params,
                                      const void* bm, bw::TensorView bmv,
                                      int64_t M, int64_t n_vocab, int64_t words, int64_t mask_rows) {
    const int64_t m = static_cast<int64_t>(blockIdx.y);
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (m >= M) return;
    __shared__ int32_t s_flags;
    __shared__ int32_t s_row;
    if (threadIdx.x == 0) {
        s_flags = params[m].flags;
        s_row   = params[m].mask_row;
    }
    __syncthreads();
    if (i >= n_vocab) return;
    if (!(s_flags & RAD_SP_MASK)) return;
    const int64_t row = static_cast<int64_t>(s_row);
    if (row < 0 || row >= mask_rows) return;
    const int64_t bb = bw::rowoff(bmv, row, words), bs = bw::laststride(bmv);
    const uint32_t word = static_cast<uint32_t>(bw::ld_int(bmv.dtype, bm, bb + (i >> 5) * bs));
    if (!((word >> static_cast<uint32_t>(i & 31)) & 1u)) {
        logits[bw::rowoff(lgv, m, n_vocab) + i * bw::laststride(lgv)] = -INFINITY;
    }
}

__global__ void bw_sample_logit_bias_kernel(float* logits, bw::TensorView lgv,
                                            const void* entries, bw::TensorView env,
                                            const float* values, bw::TensorView vlv,
                                            int64_t M, int64_t n_vocab, int64_t K) {
    const int64_t j = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (j >= K) return;
    const int64_t es = bw::laststride(env);
    const int64_t eb = bw::rowoff(env, j, 2);
    const int64_t row = bw::ld_int(env.dtype, entries, eb);
    const int64_t col = bw::ld_int(env.dtype, entries, eb + es);
    if (row < 0 || row >= M || col < 0 || col >= n_vocab) return;
    for (int64_t prev = 0; prev < j; ++prev) {
        const int64_t pb = bw::rowoff(env, prev, 2);
        if (bw::ld_int(env.dtype, entries, pb) == row &&
            bw::ld_int(env.dtype, entries, pb + es) == col)
            return;
    }
    const int64_t off = bw::rowoff(lgv, row, n_vocab) + col * bw::laststride(lgv);
    float v = logits[off];
    if (!isfinite(v)) return;
    bool changed = false;
    for (int64_t next = j; next < K; ++next) {
        const int64_t nb = bw::rowoff(env, next, 2);
        if (bw::ld_int(env.dtype, entries, nb) == row &&
            bw::ld_int(env.dtype, entries, nb + es) == col) {
            const float b = values[bw::offlin(vlv, next)];
            if (isfinite(b) && b != 0.0f) {
                v += b;
                changed = true;
                if (!isfinite(v)) break;
            }
        }
    }
    if (changed) logits[off] = v;
}

/* Narrowing stages: 0=topp, 1=minp, 2=typical, 3=xtc (1 warp/CTA per row; O(n) SMEM typical_p!). */
__global__ void bw_sample_narrow_kernel(int32_t* ci, bw::TensorView civ,
                                        float* cv, bw::TensorView cvv,
                                        const RadSampleParams* params,
                                        int64_t M, int64_t n_cand, int which) {
    const int64_t m = static_cast<int64_t>(blockIdx.x);
    if (m >= M) return;
    const int lane = threadIdx.x & 31;
    const RadSampleParams sp = params[m];
    if (sp.flags & RAD_SP_GREEDY) return;

    const int64_t ib = bw::rowoff(civ, m, n_cand), is = bw::laststride(civ);
    const int64_t vb = bw::rowoff(cvv, m, n_cand), vs = bw::laststride(cvv);

    auto drop = [&](int64_t i) {
        ci[ib + i * is] = -1;
        cv[vb + i * vs] = -INFINITY;
    };
    auto live = [&](int64_t i) -> bool { return ci[ib + i * is] >= 0; };

    float local_mx = -INFINITY;
    for (int64_t i = lane; i < n_cand; i += 32) {
        if (live(i)) {
            const float v = cv[vb + i * vs];
            if (!isnan(v)) local_mx = fmaxf(local_mx, v);
        }
    }
    const float mx = bw::warp_max_f32(local_mx);
    if (mx == -INFINITY) return;

    if (which == 1) {  /* min_p (parallel across warp) */
        const float p = sp.min_p;
        if (!(p > 0.0f)) return;
        for (int64_t i = lane; i < n_cand; i += 32) {
            if (!live(i)) continue;
            const float v = cv[vb + i * vs];
            if (v == mx) continue;
            if (bw_safe_exp_diff_f32(v, mx) < p) drop(i);
        }
        return;
    }

    float local_sum = 0.0f;
    for (int64_t i = lane; i < n_cand; i += 32)
        if (live(i)) local_sum += bw_safe_exp_diff_f32(cv[vb + i * vs], mx);
    const float sum = bw::warp_sum_f32(local_sum);
    const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;

    if (which == 0) {  /* top_p */
        const float p = sp.top_p;
        if (!(p < 1.0f) || !(p > 0.0f)) return;
        if (lane == 0) {
            float cum = 0.0f;
            bool done = false;
            for (int64_t i = 0; i < n_cand; ++i) {
                if (!live(i)) continue;
                if (done) { drop(i); continue; }
                cum += bw_safe_exp_diff_f32(cv[vb + i * vs], mx) * inv;
                if (cum >= p) done = true;
            }
        }
        return;
    }

    if (which == 2) {  /* typical_p: O(n) SMEM-cached q[] and d[] (kills O(n^2) FP64 cliff!) */
        const float p = sp.typical_p;
        if (!(p < 1.0f) || !(p > 0.0f)) return;
        constexpr int kMaxTyp = 1024;
        __shared__ float   s_q[kMaxTyp];
        __shared__ float   s_d[kMaxTyp];
        __shared__ uint8_t s_used[kMaxTyp];

        if (n_cand <= kMaxTyp) {
            float local_H = 0.0f;
            for (int64_t i = lane; i < n_cand; i += 32) {
                float qi = 0.0f;
                if (live(i)) qi = bw_safe_exp_diff_f32(cv[vb + i * vs], mx) * inv;
                s_q[i]    = qi;
                s_used[i] = (qi > 0.0f) ? 0u : 1u;
                if (qi > 0.0f) local_H -= qi * logf(qi);
            }
            const float H = bw::warp_sum_f32(local_H);
            for (int64_t i = lane; i < n_cand; i += 32) {
                const float qi = s_q[i];
                s_d[i] = (qi > 0.0f) ? fabsf(-logf(qi) - H) : INFINITY;
            }
            __syncwarp();

            /* Repeatedly pick minimum s_d[i] (and ties) until cumulative mass >= p. */
            float mass = 0.0f;
            float cut  = INFINITY;
            bool  have_cut = false;
            while (mass < p) {
                float best_d = INFINITY;
                for (int64_t i = lane; i < n_cand; i += 32)
                    if (!s_used[i] && s_d[i] < best_d) best_d = s_d[i];
                for (int off = 16; off > 0; off >>= 1)
                    best_d = fminf(best_d, __shfl_xor_sync(0xffffffffu, best_d, off));
                if (isinf(best_d)) break;
                float add_m = 0.0f;
                for (int64_t i = lane; i < n_cand; i += 32) {
                    if (!s_used[i] && s_d[i] == best_d) {
                        s_used[i] = 1u;
                        add_m += s_q[i];
                    }
                }
                mass += bw::warp_sum_f32(add_m);
                cut = best_d;
                have_cut = true;
            }
            if (!have_cut || !(mass >= p)) return;
            for (int64_t i = lane; i < n_cand; i += 32) {
                if (!live(i)) continue;
                if (!(s_q[i] > 0.0f) || s_d[i] > cut) drop(i);
            }
            return;
        }

        /* Fallback for n_cand > 1024 */
        if (lane == 0) {
            float H = 0.0f;
            for (int64_t i = 0; i < n_cand; ++i) {
                if (!live(i)) continue;
                const float qi = bw_safe_exp_diff_f32(cv[vb + i * vs], mx) * inv;
                if (qi > 0.0f) H -= qi * logf(qi);
            }
            float cut = 0.0f;
            bool have_cut = false;
            for (int64_t c = 0; c < n_cand; ++c) {
                if (!live(c)) continue;
                const float qc = bw_safe_exp_diff_f32(cv[vb + c * vs], mx) * inv;
                if (!(qc > 0.0f)) continue;
                const float dc = fabsf(-logf(qc) - H);
                float mass = 0.0f;
                for (int64_t i = 0; i < n_cand; ++i) {
                    if (!live(i)) continue;
                    const float qi = bw_safe_exp_diff_f32(cv[vb + i * vs], mx) * inv;
                    if (qi > 0.0f && fabsf(-logf(qi) - H) <= dc) mass += qi;
                }
                if (mass >= p && (!have_cut || dc < cut)) { cut = dc; have_cut = true; }
            }
            if (!have_cut) return;
            for (int64_t i = 0; i < n_cand; ++i) {
                if (!live(i)) continue;
                const float qi = bw_safe_exp_diff_f32(cv[vb + i * vs], mx) * inv;
                if (!(qi > 0.0f) || fabsf(-logf(qi) - H) > cut) drop(i);
            }
        }
        return;
    }

    /* which == 3: XTC */
    if (!(sp.xtc_probability > 0.0f) || !(sp.xtc_threshold > 0.0f)) return;
    if (bw_uniform01(sp.seed ^ RAD_SAMPLE_KEY_XTC, sp.pos) >= sp.xtc_probability) return;
    int32_t local_last  = -1;
    int32_t local_above = 0;
    for (int64_t i = lane; i < n_cand; i += 32) {
        if (!live(i)) continue;
        if (bw_safe_exp_diff_f32(cv[vb + i * vs], mx) * inv >= sp.xtc_threshold) {
            local_last = static_cast<int32_t>(i);
            ++local_above;
        }
    }
    int32_t last_above = local_last;
    int32_t n_above    = local_above;
    for (int off = 16; off > 0; off >>= 1) {
        last_above = max(last_above, __shfl_xor_sync(0xffffffffu, last_above, off));
        n_above   += __shfl_xor_sync(0xffffffffu, n_above, off);
    }
    if (n_above < 2) return;
    for (int64_t i = lane; i < n_cand; i += 32) {
        if (!live(i) || i == last_above) continue;
        if (bw_safe_exp_diff_f32(cv[vb + i * vs], mx) * inv >= sp.xtc_threshold)
            drop(i);
    }
}

template <int kThreads>
__global__ void bw_sample_logprobs_kernel(const float* logits, bw::TensorView lgv,
                                          const RadSampleParams* params,
                                          float* stats, bw::TensorView stv,
                                          int64_t M, int64_t n_vocab, int64_t k, int64_t voff) {
    const int64_t m = static_cast<int64_t>(blockIdx.x);
    if (m >= M) return;
    if (params && !(params[m].flags & RAD_SP_LOGPROBS)) return;

    const int64_t lb = bw::rowoff(lgv, m, n_vocab), ls = bw::laststride(lgv);
    const int64_t w  = 2 + 2 * k;
    const int64_t sb = bw::rowoff(stv, m, w), ss = bw::laststride(stv);

    float local_mx = -INFINITY;
    for (int64_t i = threadIdx.x; i < n_vocab; i += kThreads) {
        const float v = logits[lb + i * ls];
        if (!isnan(v)) local_mx = fmaxf(local_mx, v);
    }
    const float mx = bw::block_max_f32<kThreads>(local_mx);

    double local_sum = 0.0;
    if (!(isinf(mx) && mx < 0.0f)) {
        for (int64_t i = threadIdx.x; i < n_vocab; i += kThreads) {
            const float v = logits[lb + i * ls];
            local_sum += bw_safe_exp_diff_f64(v, mx);
        }
    }
    const double sum = bw::block_sum_f64<kThreads>(local_sum);

    if (threadIdx.x == 0) {
        stats[sb]      = mx;
        stats[sb + ss] = static_cast<float>(sum);
    }

    float   prev_val  = INFINITY;
    int32_t prev_idx  = -1;
    bool    exhausted = false;
    for (int64_t j = 0; j < k; ++j) {
        ValIdx best { -INFINITY, -1 };
        if (!exhausted) {
            for (int64_t i = threadIdx.x; i < n_vocab; i += kThreads) {
                const float v = logits[lb + i * ls];
                if (isnan(v)) continue;
                const int32_t ii = static_cast<int32_t>(i);
                if (prev_idx >= 0) {
                    if (v > prev_val) continue;
                    if (v == prev_val && ii <= prev_idx) continue;
                }
                ValIdx cand { v, ii };
                if (better_pair(cand, best)) best = cand;
            }
            best = block_argmax_pair<kThreads>(best);
            if (best.idx < 0) exhausted = true;
        }
        const bool ok = !exhausted && best.idx >= 0;
        if (threadIdx.x == 0) {
            stats[sb + (2 + 2 * j) * ss] = ok ? static_cast<float>(best.idx + voff) : -1.0f;
            stats[sb + (3 + 2 * j) * ss] = ok ? best.val : -INFINITY;
        }
        if (ok) { prev_val = best.val; prev_idx = best.idx; }
        __syncthreads();
    }
}

}  /* namespace */

extern "C" int bw_rad_sample_argmax(const RadArgs* a, RadStream s) {
    const RadTensor* lg  = rad_arg_in(a, 0);
    const RadTensor* pr  = rad_arg_in(a, 1);
    const RadTensor* tok = rad_arg_in(a, 2);
    if (!lg || !tok) return RAD_E_INVAL;
    if (lg->dtype != RAD_F32 || tok->dtype != RAD_I32) return RAD_E_DTYPE;
    if (pr && !valid_param_dt(pr->dtype)) return RAD_E_DTYPE;
    const int64_t nv = rad_args_geti_or(a, "n_vocab", rad_tensor_lastdim(lg));
    const int64_t M  = bw::tensor_rows_for(lg, nv);
    if (nv <= 0 || M <= 0 || rad_tensor_numel(tok) < M) return RAD_E_SHAPE;
    bw::drain_stale_error("bw_sample_argmax");
    constexpr int kT = 256;
    bw_sample_argmax_kernel<kT><<<static_cast<unsigned>(M), kT, 0, bw::to_cuda_stream(s)>>>(
        static_cast<const float*>(lg->data), bw::make_view(lg),
        static_cast<int32_t*>(tok->data), bw::make_view(tok), M, nv);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_sample_topk(const RadArgs* a, RadStream s) {
    const RadTensor* lg = rad_arg_in(a, 0);
    const RadTensor* pr = rad_arg_in(a, 1);
    const RadTensor* ci = rad_arg_in(a, 2);
    const RadTensor* cv = rad_arg_in(a, 3);
    const RadTensor* pp = rad_arg_in(a, 4);  /* optional */
    if (!lg || !pr || !ci || !cv) return RAD_E_INVAL;
    if (lg->dtype != RAD_F32 || !valid_param_dt(pr->dtype) ||
        ci->dtype != RAD_I32 || cv->dtype != RAD_F32)
        return RAD_E_DTYPE;
    if (pp && pp->dtype != RAD_I32 && pp->dtype != RAD_U32) return RAD_E_DTYPE;
    const int64_t nv   = rad_args_geti_or(a, "n_vocab", rad_tensor_lastdim(lg));
    const int64_t M    = bw::tensor_rows_for(lg, nv);
    if (nv <= 0 || M <= 0) return RAD_E_SHAPE;
    if (!valid_params_tensor(pr, M)) return RAD_E_STRIDE;
    const int64_t nc   = ci->rank >= 2 ? ci->shape[ci->rank - 1] : (rad_tensor_numel(ci) / M);
    const int64_t voff = rad_args_geti_or(a, "vocab_off", 0);
    if (nc <= 0 || rad_tensor_numel(cv) < M * nc) return RAD_E_SHAPE;
    if (pp && rad_tensor_numel(pp) < M * 2 * nc) return RAD_E_SHAPE;

    bw::drain_stale_error("bw_sample_topk");
    constexpr int kT = 256;
    bw_sample_topk_kernel<kT><<<static_cast<unsigned>(M), kT, 0, bw::to_cuda_stream(s)>>>(
        static_cast<const float*>(lg->data), bw::make_view(lg),
        static_cast<const RadSampleParams*>(pr->data),
        static_cast<int32_t*>(ci->data), bw::make_view(ci),
        static_cast<float*>(cv->data), bw::make_view(cv),
        pp ? static_cast<uint32_t*>(pp->data) : nullptr, bw::make_view(pp),
        M, nv, nc, voff);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_sample_temp(const RadArgs* a, RadStream s) {
    const RadTensor* lg = rad_arg_in(a, 0);
    const RadTensor* pr = rad_arg_in(a, 1);
    if (!lg || !pr) return RAD_E_INVAL;
    if (lg->dtype != RAD_F32 || !valid_param_dt(pr->dtype)) return RAD_E_DTYPE;
    const int64_t nv = rad_args_geti_or(a, "n_vocab", rad_tensor_lastdim(lg));
    const int64_t M  = bw::tensor_rows_for(lg, nv);
    if (nv <= 0 || M <= 0) return RAD_E_SHAPE;
    if (!valid_params_tensor(pr, M)) return RAD_E_STRIDE;
    bw::drain_stale_error("bw_sample_temp");
    const unsigned grid = static_cast<unsigned>((M * nv + 255) / 256);
    bw_sample_temp_kernel<<<grid, 256, 0, bw::to_cuda_stream(s)>>>(
        static_cast<float*>(lg->data), bw::make_view(lg),
        static_cast<const RadSampleParams*>(pr->data), M, nv);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_sample_pick(const RadArgs* a, RadStream s) {
    const RadTensor* ci  = rad_arg_in(a, 0);
    const RadTensor* cv  = rad_arg_in(a, 1);
    const RadTensor* pr  = rad_arg_in(a, 2);
    const RadTensor* tok = rad_arg_in(a, 3);
    if (!ci || !cv || !pr || !tok) return RAD_E_INVAL;
    if (ci->dtype != RAD_I32 || cv->dtype != RAD_F32 ||
        !valid_param_dt(pr->dtype) || tok->dtype != RAD_I32)
        return RAD_E_DTYPE;
    const int64_t nc = rad_args_geti_or(a, "n_cand", ci->rank >= 2 ? ci->shape[ci->rank - 1] : 0);
    const int64_t M  = bw::tensor_rows_for(ci, nc);
    if (nc <= 0 || M <= 0 || rad_tensor_numel(cv) < M * nc || rad_tensor_numel(tok) < M)
        return RAD_E_SHAPE;
    if (!valid_params_tensor(pr, M)) return RAD_E_STRIDE;
    bw::drain_stale_error("bw_sample_pick");
    const unsigned grid = static_cast<unsigned>((M + 63) / 64);
    bw_sample_pick_kernel<<<grid, 64, 0, bw::to_cuda_stream(s)>>>(
        static_cast<const int32_t*>(ci->data), bw::make_view(ci),
        static_cast<const float*>(cv->data), bw::make_view(cv),
        static_cast<const RadSampleParams*>(pr->data),
        static_cast<int32_t*>(tok->data), bw::make_view(tok), M, nc);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_sample_reject(const RadArgs* a, RadStream s) {
    const RadTensor* ci  = rad_arg_in(a, 0);
    const RadTensor* cv  = rad_arg_in(a, 1);
    const RadTensor* pr  = rad_arg_in(a, 2);
    const RadTensor* dt  = rad_arg_in(a, 3);
    const RadTensor* dq  = rad_arg_in(a, 4);
    const RadTensor* dp  = rad_arg_in(a, 5);  /* optional */
    const RadTensor* di  = rad_arg_in(a, 6);  /* optional */
    const RadTensor* tok = rad_arg_in(a, 7);
    if (!ci || !cv || !pr || !dt || !dq || !tok) return RAD_E_INVAL;
    if (di && !dp) return RAD_E_INVAL;
    if (ci->dtype != RAD_I32 || cv->dtype != RAD_F32 || !valid_param_dt(pr->dtype) ||
        dt->dtype != RAD_I32 || dq->dtype != RAD_F32 || tok->dtype != RAD_I32 ||
        (dp && dp->dtype != RAD_F32) || (di && di->dtype != RAD_I32))
        return RAD_E_DTYPE;
    const int64_t nc = rad_args_geti_or(a, "n_cand", ci->rank >= 2 ? ci->shape[ci->rank - 1] : 0);
    const int64_t M  = bw::tensor_rows_for(ci, nc);
    if (nc <= 0 || M <= 0 || rad_tensor_numel(cv) < M * nc || rad_tensor_numel(dt) < M ||
        rad_tensor_numel(dq) < M || rad_tensor_numel(tok) < M)
        return RAD_E_SHAPE;
    int64_t n_draft_cand = 0;
    if (di) {
        n_draft_cand = di->rank >= 2 ? di->shape[di->rank - 1] : 0;
        if (n_draft_cand <= 0 || rad_tensor_numel(di) < M * n_draft_cand ||
            rad_tensor_numel(dp) < M * n_draft_cand)
            return RAD_E_SHAPE;
        if (dp->rank >= 2 && dp->shape[dp->rank - 1] != n_draft_cand) return RAD_E_SHAPE;
    } else if (dp) {
        n_draft_cand = nc;
        if (rad_tensor_numel(dp) < M * nc) return RAD_E_SHAPE;
        if (dp->rank >= 2 && dp->shape[dp->rank - 1] != nc) return RAD_E_SHAPE;
    }
    if (!valid_params_tensor(pr, M)) return RAD_E_STRIDE;
    bw::drain_stale_error("bw_sample_reject");
    bw_sample_reject_kernel<<<static_cast<unsigned>(M), 128, 0, bw::to_cuda_stream(s)>>>(
        static_cast<const int32_t*>(ci->data), bw::make_view(ci),
        static_cast<const float*>(cv->data), bw::make_view(cv),
        static_cast<const RadSampleParams*>(pr->data),
        static_cast<const int32_t*>(dt->data), bw::make_view(dt),
        static_cast<const float*>(dq->data), bw::make_view(dq),
        dp ? static_cast<const float*>(dp->data) : nullptr, bw::make_view(dp),
        di ? static_cast<const int32_t*>(di->data) : nullptr, bw::make_view(di),
        static_cast<int32_t*>(tok->data), bw::make_view(tok), M, nc, n_draft_cand);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_sample_penalties(const RadArgs* a, RadStream s) {
    const RadTensor* lg   = rad_arg_in(a, 0);
    const RadTensor* pr   = rad_arg_in(a, 1);
    const RadTensor* hist = rad_arg_in(a, 2);
    if (!lg || !pr || !hist) return RAD_E_INVAL;
    if (lg->dtype != RAD_F32 || !valid_param_dt(pr->dtype)) return RAD_E_DTYPE;
    const int64_t nv   = rad_args_geti_or(a, "n_vocab", rad_tensor_lastdim(lg));
    const int64_t M    = bw::tensor_rows_for(lg, nv);
    const int64_t voff = rad_args_geti_or(a, "vocab_off", 0);
    if (nv <= 0 || M <= 0 || !valid_params_tensor(pr, M)) return RAD_E_SHAPE;
    const int64_t hmax = rad_tensor_numel(hist) / M;
    if (hmax <= 0) return RAD_E_SHAPE;
    bw::drain_stale_error("bw_sample_penalties");
    bw_sample_penalties_kernel<<<static_cast<unsigned>(M), 128, 0, bw::to_cuda_stream(s)>>>(
        static_cast<float*>(lg->data), bw::make_view(lg),
        static_cast<const RadSampleParams*>(pr->data),
        hist->data, bw::make_view(hist), M, nv, hmax, voff);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_sample_dry(const RadArgs* a, RadStream s) {
    const RadTensor* lg   = rad_arg_in(a, 0);
    const RadTensor* pr   = rad_arg_in(a, 1);
    const RadTensor* hist = rad_arg_in(a, 2);
    const RadTensor* brk  = rad_arg_in(a, 3);  /* optional */
    if (!lg || !pr || !hist) return RAD_E_INVAL;
    if (lg->dtype != RAD_F32 || !valid_param_dt(pr->dtype)) return RAD_E_DTYPE;
    const int64_t nv   = rad_args_geti_or(a, "n_vocab", rad_tensor_lastdim(lg));
    const int64_t M    = bw::tensor_rows_for(lg, nv);
    const int64_t voff = rad_args_geti_or(a, "vocab_off", 0);
    if (nv <= 0 || M <= 0 || !valid_params_tensor(pr, M)) return RAD_E_SHAPE;
    const int64_t hmax = rad_tensor_numel(hist) / M;
    if (hmax <= 0 || (brk && rad_tensor_numel(brk) < M * hmax)) return RAD_E_SHAPE;
    bw::drain_stale_error("bw_sample_dry");
    bw_sample_dry_kernel<<<static_cast<unsigned>(M), 128, 0, bw::to_cuda_stream(s)>>>(
        static_cast<float*>(lg->data), bw::make_view(lg),
        static_cast<const RadSampleParams*>(pr->data),
        hist->data, bw::make_view(hist),
        brk ? brk->data : nullptr, bw::make_view(brk),
        M, nv, hmax, voff);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_sample_ngram_ban(const RadArgs* a, RadStream s) {
    const RadTensor* lg   = rad_arg_in(a, 0);
    const RadTensor* pr   = rad_arg_in(a, 1);
    const RadTensor* hist = rad_arg_in(a, 2);
    const RadTensor* ng   = rad_arg_in(a, 3);
    const RadTensor* wl   = rad_arg_in(a, 4);  /* optional */
    if (!lg || !pr || !hist || !ng) return RAD_E_INVAL;
    if (lg->dtype != RAD_F32 || !valid_param_dt(pr->dtype)) return RAD_E_DTYPE;
    if (wl && wl->dtype != RAD_I32 && wl->dtype != RAD_U32) return RAD_E_DTYPE;
    const int64_t nv     = rad_args_geti_or(a, "n_vocab", rad_tensor_lastdim(lg));
    const int64_t M      = bw::tensor_rows_for(lg, nv);
    const int64_t voff   = rad_args_geti_or(a, "vocab_off", 0);
    const int64_t wwords = (nv + 31) / 32;
    if (nv <= 0 || M <= 0 || !valid_params_tensor(pr, M)) return RAD_E_SHAPE;
    const int64_t hmax = rad_tensor_numel(hist) / M;
    if (hmax <= 0 || rad_tensor_numel(ng) < 2 * M || (wl && rad_tensor_numel(wl) < M * wwords))
        return RAD_E_SHAPE;
    bw::drain_stale_error("bw_sample_ngram_ban");
    bw_sample_ngram_ban_kernel<<<static_cast<unsigned>(M), 128, 0, bw::to_cuda_stream(s)>>>(
        static_cast<float*>(lg->data), bw::make_view(lg),
        static_cast<const RadSampleParams*>(pr->data),
        hist->data, bw::make_view(hist), ng->data, bw::make_view(ng),
        wl ? wl->data : nullptr, bw::make_view(wl),
        M, nv, hmax, voff, wwords);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_sample_mask(const RadArgs* a, RadStream s) {
    const RadTensor* lg = rad_arg_in(a, 0);
    const RadTensor* pr = rad_arg_in(a, 1);
    const RadTensor* bm = rad_arg_in(a, 2);
    if (!lg || !pr || !bm) return RAD_E_INVAL;
    if (lg->dtype != RAD_F32 || !valid_param_dt(pr->dtype)) return RAD_E_DTYPE;
    const int64_t nv = rad_args_geti_or(a, "n_vocab", rad_tensor_lastdim(lg));
    const int64_t M  = bw::tensor_rows_for(lg, nv);
    if (nv <= 0 || M <= 0 || !valid_params_tensor(pr, M)) return RAD_E_SHAPE;
    const int64_t words     = (nv + 31) / 32;
    const int64_t mask_rows = rad_tensor_numel(bm) / (words > 0 ? words : 1);
    if (mask_rows <= 0) return RAD_E_SHAPE;
    bw::drain_stale_error("bw_sample_mask");
    dim3 grid(static_cast<unsigned>((nv + 255) / 256), static_cast<unsigned>(M));
    bw_sample_mask_kernel<<<grid, 256, 0, bw::to_cuda_stream(s)>>>(
        static_cast<float*>(lg->data), bw::make_view(lg),
        static_cast<const RadSampleParams*>(pr->data),
        bm->data, bw::make_view(bm), M, nv, words, mask_rows);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_sample_logit_bias(const RadArgs* a, RadStream s) {
    const RadTensor* lg = rad_arg_in(a, 0);
    const RadTensor* en = rad_arg_in(a, 1);
    const RadTensor* vl = rad_arg_in(a, 2);
    if (!lg || !en || !vl) return RAD_E_INVAL;
    if (lg->dtype != RAD_F32 || en->dtype != RAD_I32 || vl->dtype != RAD_F32)
        return RAD_E_DTYPE;
    const int64_t nv = rad_args_geti_or(a, "n_vocab", rad_tensor_lastdim(lg));
    const int64_t M  = bw::tensor_rows_for(lg, nv);
    if (en->rank != 2 || en->shape[1] != 2) return RAD_E_SHAPE;
    const int64_t K  = en->shape[0];
    if (nv <= 0 || M <= 0 || K < 0 || rad_tensor_numel(vl) < K)
        return RAD_E_SHAPE;
    if (K == 0) return RAD_OK;
    bw::drain_stale_error("bw_sample_logit_bias");
    const unsigned grid = static_cast<unsigned>((K + 255) / 256);
    bw_sample_logit_bias_kernel<<<grid, 256, 0, bw::to_cuda_stream(s)>>>(
        static_cast<float*>(lg->data), bw::make_view(lg),
        en->data, bw::make_view(en),
        static_cast<const float*>(vl->data), bw::make_view(vl),
        M, nv, K);
    return bw::check_cuda(cudaGetLastError());
}

static int bw_launch_narrow(const RadArgs* a, RadStream s, int which, const char* who) {
    const RadTensor* ci = rad_arg_in(a, 0);
    const RadTensor* cv = rad_arg_in(a, 1);
    const RadTensor* pr = rad_arg_in(a, 2);
    if (!ci || !cv || !pr) return RAD_E_INVAL;
    if (ci->dtype != RAD_I32 || cv->dtype != RAD_F32 || !valid_param_dt(pr->dtype))
        return RAD_E_DTYPE;
    const int64_t nc = rad_args_geti_or(a, "n_cand", ci->rank >= 2 ? ci->shape[ci->rank - 1] : 0);
    const int64_t M  = bw::tensor_rows_for(ci, nc);
    if (nc <= 0 || M <= 0 || rad_tensor_numel(cv) < M * nc || !valid_params_tensor(pr, M))
        return RAD_E_SHAPE;
    bw::drain_stale_error(who);
    bw_sample_narrow_kernel<<<static_cast<unsigned>(M), 32, 0, bw::to_cuda_stream(s)>>>(
        static_cast<int32_t*>(ci->data), bw::make_view(ci),
        static_cast<float*>(cv->data), bw::make_view(cv),
        static_cast<const RadSampleParams*>(pr->data), M, nc, which);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_sample_topp(const RadArgs* a, RadStream s)    { return bw_launch_narrow(a, s, 0, "bw_sample_topp"); }
extern "C" int bw_rad_sample_minp(const RadArgs* a, RadStream s)    { return bw_launch_narrow(a, s, 1, "bw_sample_minp"); }
extern "C" int bw_rad_sample_typical(const RadArgs* a, RadStream s) { return bw_launch_narrow(a, s, 2, "bw_sample_typical"); }
extern "C" int bw_rad_sample_xtc(const RadArgs* a, RadStream s)     { return bw_launch_narrow(a, s, 3, "bw_sample_xtc"); }

extern "C" int bw_rad_sample_logprobs(const RadArgs* a, RadStream s) {
    const RadTensor* lg = rad_arg_in(a, 0);
    const RadTensor* pr = rad_arg_in(a, 1);  /* optional */
    const RadTensor* st = rad_arg_in(a, 2);
    if (!lg || !st) return RAD_E_INVAL;
    if (lg->dtype != RAD_F32 || st->dtype != RAD_F32) return RAD_E_DTYPE;
    if (pr && !valid_param_dt(pr->dtype)) return RAD_E_DTYPE;
    const int64_t nv   = rad_args_geti_or(a, "n_vocab", rad_tensor_lastdim(lg));
    const int64_t k    = rad_args_geti_or(a, "k", 0);
    const int64_t voff = rad_args_geti_or(a, "vocab_off", 0);
    const int64_t M    = bw::tensor_rows_for(lg, nv);
    const int64_t w    = 2 + 2 * k;
    if (nv <= 0 || k <= 0 || M <= 0 || rad_tensor_numel(st) < M * w) return RAD_E_SHAPE;
    if (pr && !valid_params_tensor(pr, M)) return RAD_E_SHAPE;
    bw::drain_stale_error("bw_sample_logprobs");
    constexpr int kT = 256;
    bw_sample_logprobs_kernel<kT><<<static_cast<unsigned>(M), kT, 0, bw::to_cuda_stream(s)>>>(
        static_cast<const float*>(lg->data), bw::make_view(lg),
        pr ? static_cast<const RadSampleParams*>(pr->data) : nullptr,
        static_cast<float*>(st->data), bw::make_view(st), M, nv, k, voff);
    return bw::check_cuda(cudaGetLastError());
}

namespace {
__global__ void bw_pair_argmax_kernel(const float* pf, bw::TensorView pv,
                                      void* idx, bw::TensorView iv,
                                      void* val, bw::TensorView vv,
                                      int64_t M, int64_t n) {
    const int64_t m = static_cast<int64_t>(blockIdx.x);
    if (m >= M) return;
    const int lane = threadIdx.x & 31;

    int32_t bid = -1;
    float   bv  = -INFINITY;
    for (int64_t j = lane; j < n; j += 32) {
        const float f_id = pf[bw::offlin(pv, (m * n + j) * 2)];
        const int32_t id = __float_as_int(f_id);
        if (id < 0) continue;
        const float v = pf[bw::offlin(pv, (m * n + j) * 2 + 1)];
        if (isnan(v)) continue;
        if (bid < 0 || v > bv || (v == bv && id < bid)) {
            bid = id;
            bv  = v;
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const int32_t oid = __shfl_down_sync(0xffffffffu, bid, off);
        const float   ov  = __shfl_down_sync(0xffffffffu, bv,  off);
        if (oid >= 0 && !isnan(ov) && (bid < 0 || isnan(bv) || ov > bv || (ov == bv && oid < bid))) {
            bid = oid;
            bv  = ov;
        }
    }
    if (lane == 0) {
        bw::st_int(iv.dtype, idx, bw::offlin(iv, m), bid);
        if (val) bw::st_dt(vv.dtype, val, bw::offlin(vv, m), bv);
    }
}
}  /* namespace */

extern "C" int bw_rad_pair_argmax(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 2) return RAD_E_INVAL;
    const RadTensor* p   = rad_arg_in(a, 0);
    const RadTensor* idx = rad_arg_in(a, 1);
    const RadTensor* val = (a->n_t > 2) ? rad_arg_in(a, 2) : nullptr;
    if (!p || !idx) return RAD_E_INVAL;
    if (p->dtype != RAD_F32 || !bw::is_int_dt(idx->dtype)) return RAD_E_DTYPE;
    if (val && !bw::is_float_dt(val->dtype)) return RAD_E_DTYPE;

    const int64_t n = rad_args_geti_or(a, "n", 0);
    if (n <= 0) return RAD_E_SHAPE;
    const int64_t M = rad_tensor_numel(p) / (n * 2);
    if (M <= 0 || rad_tensor_numel(idx) < M || (val && rad_tensor_numel(val) < M)) return RAD_E_SHAPE;

    bw::drain_stale_error("bw_pair_argmax");
    bw_pair_argmax_kernel<<<static_cast<unsigned>(M), 32, 0, bw::to_cuda_stream(s)>>>(
        static_cast<const float*>(p->data), bw::make_view(p),
        idx->data, bw::make_view(idx),
        val ? val->data : nullptr, bw::make_view(val), M, n);
    return bw::check_cuda(cudaGetLastError());
}

/* ================================================================== Multilingual Vocab Guard v2
 * OMNI-ONLY — DO NOT UPSTREAM: Clean-room Blackwell sm_120 CUDA port of sample_mguard_gate and
 * sample_mguard_apply (100% device-resident & CUDA-Graph safe; exact parity with libref/libr4d).
 */
namespace {

static constexpr uint32_t kMgCommitThreads = 64u;
static constexpr uint32_t kMgGateThreads   = 256u;
static constexpr uint32_t kMgApplyThreads  = 64u;
static constexpr uint32_t kMgGateTileD     = 1024u;
static constexpr uint32_t kMgSpWords       = static_cast<uint32_t>(sizeof(RadSampleParams) / 4u);
static constexpr uint32_t kMgSpFlagsWord   = static_cast<uint32_t>(offsetof(RadSampleParams, flags) / 4u);
static constexpr uint32_t kMgSpTopKWord    = static_cast<uint32_t>(offsetof(RadSampleParams, top_k) / 4u);

static inline bool bw_mg_u32_ok(int64_t v) {
    return v >= 0 && v <= static_cast<int64_t>(UINT32_MAX);
}

static inline int64_t bw_mg_rows_pitch(const RadTensor* t, int64_t cols, int64_t* out_rows) {
    if (!t || cols <= 0 || t->rank < 2 || t->shape[t->rank - 1] != cols) return -1;
    if (t->stride[t->rank - 1] != 1) return -1;
    int64_t rows = 1;
    for (uint32_t i = 0; i + 1 < t->rank; ++i) rows *= t->shape[i];
    const int64_t ld = t->stride[t->rank - 2];
    if (rows > 1 && ld < cols) return -1;
    int64_t span = t->shape[t->rank - 2];
    for (int i = static_cast<int>(t->rank) - 3; i >= 0; --i) {
        if (t->shape[i] != 1 && t->stride[i] != span * ld) return -1;
        span *= t->shape[i];
    }
    *out_rows = rows;
    return ld;
}

__device__ __forceinline__ bool bw_mg_cfg_valid_gate(const RadMguardCfg& c, uint32_t K) {
    if (!isfinite(c.tau_on) || !isfinite(c.tau_off) ||
        !isfinite(c.scale_width) || !isfinite(c.ema_alpha) ||
        !isfinite(c.switch_hysteresis) ||
        !isfinite(c.tau_on_anchored) || !isfinite(c.tau_off_anchored))
        return false;
    if (c.tau_off < 0.0f || c.tau_on < c.tau_off) return false;
    if (c.tau_off_anchored < 0.0f || c.tau_on_anchored < c.tau_off_anchored) return false;
    if (!(c.scale_width > 0.0f)) return false;
    if (!(c.ema_alpha > 0.0f) || c.ema_alpha > 1.0f) return false;
    if (c.switch_hysteresis < 0.0f) return false;
    if (c.n_groups != K || K == 0u || K > static_cast<uint32_t>(kRadMguardMaxGroups)) return false;
    return true;
}

__device__ __forceinline__ bool bw_mg_cfg_valid_apply(const RadMguardCfg& c) {
    if (!isfinite(c.margin_lo) || !isfinite(c.margin_hi) ||
        !isfinite(c.native_prob_min) || !isfinite(c.logit_scale) ||
        !isfinite(c.margin_lo_anchored) || !isfinite(c.margin_hi_anchored))
        return false;
    if (c.margin_lo < 0.0f || c.margin_hi < c.margin_lo) return false;
    if (c.margin_lo_anchored < 0.0f || c.margin_hi_anchored < c.margin_lo_anchored) return false;
    if (c.native_prob_min < 0.0f || c.native_prob_min > 1.0f) return false;
    if (!(c.logit_scale > 0.0f)) return false;
    if (c.n_groups == 0u || c.n_groups > static_cast<uint32_t>(kRadMguardMaxGroups)) return false;
    if (c.n_classes == 0u || c.n_classes > static_cast<uint32_t>(kRadMguardMaxClasses)) return false;
    if (c.n_vocab == 0u || c.n_vocab > static_cast<uint32_t>(INT32_MAX)) return false;
    return true;
}

__global__ __launch_bounds__(kMgCommitThreads) void bw_mguard_commit_kernel(
    const int32_t* __restrict__ commit, uint32_t commit_ld, uint32_t n_commit,
    const uint32_t* __restrict__ row_state, uint32_t max_rows,
    uint32_t* __restrict__ seq_state, uint32_t max_seqs) {
    const uint32_t idx = blockIdx.x;
    if (idx >= n_commit) return;
    const int32_t dst = commit[static_cast<size_t>(idx) * commit_ld + 0u];
    const int32_t src = commit[static_cast<size_t>(idx) * commit_ld + 1u];
    if (dst < 0 || static_cast<uint32_t>(dst) >= max_seqs ||
        src < 0 || static_cast<uint32_t>(src) >= max_rows) return;
    for (uint32_t k = idx + 1u; k < n_commit; ++k) {
        const int32_t ks = commit[static_cast<size_t>(k) * commit_ld + 1u];
        if (commit[static_cast<size_t>(k) * commit_ld + 0u] == dst &&
            ks >= 0 && static_cast<uint32_t>(ks) < max_rows) return;
    }
    const uint32_t* __restrict__ sp = row_state + static_cast<size_t>(static_cast<uint32_t>(src)) * kRadMguardStateWords;
    uint32_t*       __restrict__ dp = seq_state + static_cast<size_t>(static_cast<uint32_t>(dst)) * kRadMguardStateWords;
    for (uint32_t w = threadIdx.x; w < static_cast<uint32_t>(kRadMguardStateWords); w += kMgCommitThreads) {
        dp[w] = sp[w];
    }
}

__global__ __launch_bounds__(kMgGateThreads) void bw_mguard_gate_kernel(
    const void* __restrict__ hidden, uint32_t h_dtype, uint32_t h_ld,
    const void* __restrict__ a_proj, uint32_t a_dtype, uint32_t a_ld,
    const uint32_t* __restrict__ cfg_u32,
    const RadMguardRowDesc* __restrict__ row_desc,
    uint32_t* __restrict__ seq_state, uint32_t max_seqs,
    uint32_t* __restrict__ row_state, uint32_t max_rows,
    RadMguardGate* __restrict__ row_gate,
    uint32_t* __restrict__ sample_params_u32,
    uint32_t M, uint32_t D, uint32_t K) {
    __shared__ float    s_h[kMgGateTileD];
    __shared__ float    s_scores[kRadMguardMaxGroups];
    __shared__ float    s_ema[kRadMguardMaxGroups];
    __shared__ uint32_t s_ema_init;
    __shared__ int32_t  s_act_grp;
    __shared__ int32_t  s_k_act;
    __shared__ float    s_g_out;
    __shared__ uint32_t s_cfg_raw[kRadMguardCfgWords];

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t m    = blockIdx.x;
    if (m >= M) return;

    const RadMguardRowDesc& d0 = row_desc[m];
    if (d0.parent_row >= 0) {
        bool covered = false;
        for (int32_t p = static_cast<int32_t>(m) - 1; p >= 0; --p) {
            if (row_desc[p].parent_row < 0) {
                const uint32_t pn = (row_desc[p].n_pos > 1) ? static_cast<uint32_t>(row_desc[p].n_pos) : 1u;
                covered = (static_cast<uint32_t>(p) + pn > m);
                break;
            }
        }
        if (covered) return;
        if (tid == 0u) {
            row_gate[m].k_act = -1;
            row_gate[m].g     = 0.0f;
        }
        uint32_t* sp_row = sample_params_u32 + static_cast<size_t>(m) * kMgSpWords;
        for (uint32_t w = tid; w < kMgSpWords; w += kMgGateThreads) sp_row[w] = 0u;
        __syncthreads();
        if (tid == 0u) {
            sp_row[kMgSpFlagsWord] = RAD_SP_GREEDY;
            sp_row[kMgSpTopKWord]  = 0u;
        }
        return;
    }

    if (d0.seq_slot < 0 || static_cast<uint32_t>(d0.seq_slot) >= max_seqs) {
        uint32_t n_un = (d0.n_pos > 1) ? static_cast<uint32_t>(d0.n_pos) : 1u;
        if (m + n_un > M) n_un = M - m;
        for (uint32_t j = 0u; j < n_un; ++j) {
            const uint32_t r = m + j;
            if (j > 0u && row_desc[r].parent_row < 0) break;
            if (tid == 0u) {
                row_gate[r].k_act = -1;
                row_gate[r].g     = 0.0f;
            }
            uint32_t* sp_row = sample_params_u32 + static_cast<size_t>(r) * kMgSpWords;
            for (uint32_t w = tid; w < kMgSpWords; w += kMgGateThreads) sp_row[w] = 0u;
            __syncthreads();
            if (tid == 0u) {
                sp_row[kMgSpFlagsWord] = RAD_SP_GREEDY;
                sp_row[kMgSpTopKWord]  = 0u;
            }
            __syncthreads();
        }
        return;
    }

    if (tid < static_cast<uint32_t>(kRadMguardCfgWords)) s_cfg_raw[tid] = cfg_u32[tid];
    __syncthreads();
    const RadMguardCfg& cfg = *reinterpret_cast<const RadMguardCfg*>(s_cfg_raw);
    const bool cfg_ok = bw_mg_cfg_valid_gate(cfg, K);

    uint32_t n_pos = (d0.n_pos > 1) ? static_cast<uint32_t>(d0.n_pos) : 1u;
    if (m + n_pos > M) n_pos = M - m;
    const uint32_t seq_slot = static_cast<uint32_t>(d0.seq_slot);

    for (uint32_t j = 0u; j < n_pos; ++j) {
        const uint32_t r = m + j;
        const RadMguardRowDesc& dr = row_desc[r];
        if (j > 0u && dr.parent_row < 0) break;

        if (tid < static_cast<uint32_t>(kRadMguardMaxGroups)) s_scores[tid] = 0.0f;
        __syncthreads();

        for (uint32_t base = 0u; base < D; base += kMgGateTileD) {
            const uint32_t tile_n = (D - base < kMgGateTileD) ? (D - base) : kMgGateTileD;
            if (h_dtype == 0u) {
                const uint16_t* hr = static_cast<const uint16_t*>(hidden) + static_cast<size_t>(r) * h_ld + base;
                for (uint32_t i = tid; i < tile_n; i += kMgGateThreads)
                    s_h[i] = bw::bf16_to_f32(hr[i]);
            } else if (h_dtype == 1u) {
                const uint16_t* hr = static_cast<const uint16_t*>(hidden) + static_cast<size_t>(r) * h_ld + base;
                for (uint32_t i = tid; i < tile_n; i += kMgGateThreads)
                    s_h[i] = bw::f16_to_f32(hr[i]);
            } else {
                const float* hr = static_cast<const float*>(hidden) + static_cast<size_t>(r) * h_ld + base;
                for (uint32_t i = tid; i < tile_n; i += kMgGateThreads)
                    s_h[i] = hr[i];
            }
            __syncthreads();

            for (uint32_t k = warp; k < K; k += (kMgGateThreads / 32u)) {
                float acc = 0.0f;
                if (a_dtype == 0u) {
                    const uint16_t* ar = static_cast<const uint16_t*>(a_proj) + static_cast<size_t>(k) * a_ld + base;
                    for (uint32_t i = lane; i < tile_n; i += 32u)
                        acc += bw::bf16_to_f32(ar[i]) * s_h[i];
                } else {
                    const float* ar = static_cast<const float*>(a_proj) + static_cast<size_t>(k) * a_ld + base;
                    for (uint32_t i = lane; i < tile_n; i += 32u)
                        acc += ar[i] * s_h[i];
                }
                acc = bw::warp_sum_f32(acc);
                if (lane == 0u) s_scores[k] += acc;
            }
            __syncthreads();
        }

        if ((dr.flags & kRadMguardFlagResetState) != 0u) {
            if (tid < static_cast<uint32_t>(kRadMguardMaxGroups)) s_ema[tid] = 0.0f;
            if (tid == 0u) { s_ema_init = 0u; s_act_grp = -1; }
        } else {
            const uint32_t* st_src = nullptr;
            if (j == 0u) {
                st_src = seq_state + static_cast<size_t>(seq_slot) * kRadMguardStateWords;
            } else {
                const uint32_t p = (dr.parent_row >= static_cast<int32_t>(m) && dr.parent_row < static_cast<int32_t>(r))
                                 ? static_cast<uint32_t>(dr.parent_row) : m;
                st_src = row_state + static_cast<size_t>(p) * kRadMguardStateWords;
            }
            if (tid < static_cast<uint32_t>(kRadMguardMaxGroups))
                s_ema[tid] = (tid < K) ? rad_mg_u32_to_f32(st_src[tid]) : 0.0f;
            if (tid == 0u) {
                s_ema_init = st_src[kRadMguardStateInitOff];
                s_act_grp  = static_cast<int32_t>(st_src[kRadMguardStateGroupOff]);
            }
        }
        __syncthreads();

        if (tid == 0u) {
            bool all_finite = true;
            for (uint32_t k = 0u; k < K; ++k) {
                if (!isfinite(s_scores[k])) { all_finite = false; break; }
            }
            int32_t k_act = -1;
            float   g_out = 0.0f;
            if (cfg_ok && all_finite) {
                float alpha = cfg.ema_alpha;
                if (alpha < 1e-6f) alpha = 1e-6f;
                if (alpha > 1.0f)  alpha = 1.0f;
                if (s_ema_init == 0u) {
                    for (uint32_t k = 0u; k < K; ++k) s_ema[k] = s_scores[k];
                    s_ema_init = 1u;
                    s_act_grp  = -1;
                } else {
                    const float keep = 1.0f - alpha;
                    for (uint32_t k = 0u; k < K; ++k)
                        s_ema[k] = keep * s_ema[k] + alpha * s_scores[k];
                }

                if ((dr.flags & kRadMguardFlagSuspended) == 0u) {
                    const int32_t anchor_grp = dr.anchor_group;
                    const bool anchored = ((dr.flags & kRadMguardFlagPromptAnchored) != 0u) &&
                                          (anchor_grp >= 0 && anchor_grp < static_cast<int32_t>(K));
                    const uint64_t disallow_mask =
                        anchored ? ((static_cast<uint64_t>(dr.disallow_group_hi) << 32) |
                                    static_cast<uint64_t>(dr.disallow_group_lo))
                                 : 0ULL;
                    auto is_disallowed = [&](int32_t k) -> bool {
                        return anchored && k >= 0 && k < 64 &&
                               (((disallow_mask >> static_cast<unsigned>(k)) & 1ULL) != 0ULL);
                    };
                    auto eff_tau_on = [&](int32_t k) -> float {
                        if (anchored && k == anchor_grp && cfg.tau_on_anchored > 0.0f &&
                            cfg.tau_on_anchored < cfg.tau_on)
                            return cfg.tau_on_anchored;
                        return cfg.tau_on;
                    };
                    auto eff_tau_off = [&](int32_t k) -> float {
                        if (anchored && k == anchor_grp && cfg.tau_off_anchored > 0.0f &&
                            cfg.tau_off_anchored < cfg.tau_off)
                            return cfg.tau_off_anchored;
                        return cfg.tau_off;
                    };

                    int32_t k_best = -1;
                    float   v_best = -INFINITY;
                    for (uint32_t k = 0u; k < K; ++k) {
                        if (is_disallowed(static_cast<int32_t>(k))) continue;
                        if (k_best < 0 || s_ema[k] > v_best) {
                            v_best = s_ema[k];
                            k_best = static_cast<int32_t>(k);
                        }
                    }
                    int32_t act = s_act_grp;
                    if (act >= static_cast<int32_t>(K) || is_disallowed(act)) act = -1;
                    if (act >= 0) {
                        const float v_cur     = s_ema[act];
                        const float t_on_cur  = eff_tau_on(act);
                        const float t_off_cur = eff_tau_off(act);
                        const bool dead = (t_on_cur == t_off_cur)
                                        ? (v_cur <= t_off_cur) : (v_cur < t_off_cur);
                        if (dead) {
                            act = -1;
                        } else if (k_best >= 0 && k_best != act &&
                                   v_best >= eff_tau_on(k_best) &&
                                   v_best > v_cur + cfg.switch_hysteresis) {
                            act = k_best;
                        }
                    }
                    if (act < 0) {
                        if (k_best >= 0 && v_best >= eff_tau_on(k_best) &&
                            v_best > eff_tau_off(k_best)) {
                            act = k_best;
                        } else if (anchored && !is_disallowed(anchor_grp)) {
                            const float v_anc = s_ema[anchor_grp];
                            if (v_anc >= eff_tau_on(anchor_grp) &&
                                v_anc > eff_tau_off(anchor_grp))
                                act = anchor_grp;
                        }
                    }
                    s_act_grp = act;
                    if (act >= 0) {
                        const float sw = (cfg.scale_width > 1e-6f) ? cfg.scale_width : 1e-6f;
                        float g = (s_ema[act] - eff_tau_off(act)) / sw;
                        if (g < 0.0f) g = 0.0f;
                        if (g > 1.0f) g = 1.0f;
                        if (g > 0.0f) {
                            k_act = act;
                            g_out = g;
                        }
                    }
                }
            }
            s_k_act = k_act;
            s_g_out = g_out;
        }
        __syncthreads();

        const bool commit_inplace = (j == 0u) && (n_pos == 1u) &&
                                    ((dr.flags & kRadMguardFlagCommitInplace) != 0u);
        uint32_t* dst_r = row_state + static_cast<size_t>(r) * kRadMguardStateWords;
        uint32_t* dst_s = commit_inplace
                        ? (seq_state + static_cast<size_t>(seq_slot) * kRadMguardStateWords)
                        : nullptr;
        if (tid < static_cast<uint32_t>(kRadMguardStateWords)) {
            uint32_t word = 0u;
            if (tid < K) word = rad_mg_f32_to_u32(s_ema[tid]);
            else if (tid == static_cast<uint32_t>(kRadMguardStateInitOff))  word = s_ema_init;
            else if (tid == static_cast<uint32_t>(kRadMguardStateGroupOff)) word = static_cast<uint32_t>(s_act_grp);
            dst_r[tid] = word;
            if (dst_s) dst_s[tid] = word;
        }

        uint32_t* sp_row = sample_params_u32 + static_cast<size_t>(r) * kMgSpWords;
        for (uint32_t w = tid; w < kMgSpWords; w += kMgGateThreads) sp_row[w] = 0u;
        __syncthreads();

        if (tid == 0u) {
            row_gate[r].k_act = s_k_act;
            row_gate[r].g     = s_g_out;
            if (s_k_act >= 0 && s_g_out > 0.0f) {
                int32_t tk = dr.top_k;
                if (tk < 1) tk = 1;
                if (tk > kRadMguardMaxTopK) tk = kRadMguardMaxTopK;
                sp_row[kMgSpFlagsWord] = 0u;
                sp_row[kMgSpTopKWord]  = static_cast<uint32_t>(tk);
            } else {
                sp_row[kMgSpFlagsWord] = RAD_SP_GREEDY;
                sp_row[kMgSpTopKWord]  = 0u;
            }
        }
        __syncthreads();
    }
    (void)max_rows;
}

__global__ __launch_bounds__(kMgApplyThreads) void bw_mguard_apply_kernel(
    float* __restrict__ logits, uint32_t lg_ld,
    const int32_t* __restrict__ cand_idx, uint32_t ci_ld,
    const float* __restrict__ cand_val, uint32_t cv_ld,
    const RadMguardGate* __restrict__ row_gate,
    const RadMguardRowDesc* __restrict__ row_desc,
    const uint32_t* __restrict__ cfg_u32,
    const uint8_t* __restrict__ token_class, uint32_t tc_cap,
    const float* __restrict__ class_lut, uint32_t lut_ld, uint32_t lut_rows, uint32_t lut_cols,
    const uint8_t* __restrict__ class_is_script,
    uint32_t M, uint32_t n_vocab, uint32_t n_cand, int64_t vocab_off) {
    __shared__ int32_t  s_id[kRadMguardMaxTopK];
    __shared__ float    s_rz[kRadMguardMaxTopK];
    __shared__ float    s_pen[kRadMguardMaxTopK];
    __shared__ uint8_t  s_nat[kRadMguardMaxTopK];
    __shared__ uint32_t s_cfg_raw[kRadMguardCfgWords];
    __shared__ float    s_w_margin;
    __shared__ int32_t  s_bad;

    const uint32_t m   = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    if (m >= M) return;

    const RadMguardGate gt = row_gate[m];
    if (gt.k_act < 0 || !(gt.g > 0.0f) || !isfinite(gt.g)) return;

    if (tid < static_cast<uint32_t>(kRadMguardCfgWords)) s_cfg_raw[tid] = cfg_u32[tid];
    if (tid == 0u) { s_w_margin = 0.0f; s_bad = 0; }
    __syncthreads();

    const RadMguardCfg& cfg = *reinterpret_cast<const RadMguardCfg*>(s_cfg_raw);
    if (!bw_mg_cfg_valid_apply(cfg)) return;

    const uint32_t K = cfg.n_groups;
    const uint32_t U = cfg.n_classes;
    const uint32_t V = cfg.n_vocab;
    if (K > lut_cols || U > lut_rows || V > tc_cap) return;
    if (static_cast<uint32_t>(gt.k_act) >= K) return;

    const RadMguardRowDesc& dr = row_desc[m];
    const bool prelax = (dr.flags & kRadMguardFlagPromptRelax) != 0u;
    int32_t tk = dr.top_k;
    if (tk < 1) tk = 1;
    if (tk > kRadMguardMaxTopK) tk = kRadMguardMaxTopK;
    const uint32_t k_lim  = static_cast<uint32_t>(tk);
    const uint32_t scan_n = (n_cand < k_lim) ? n_cand : k_lim;

    const int32_t* ci_row = cand_idx + static_cast<size_t>(m) * ci_ld;
    const float*   cv_row = cand_val + static_cast<size_t>(m) * cv_ld;

    for (uint32_t j = tid; j < scan_n; j += kMgApplyThreads) {
        const int32_t id = ci_row[j];
        const float   v  = cv_row[j];
        if (id < 0 || static_cast<uint32_t>(id) >= V || !isfinite(v)) {
            s_id[j]  = -1;
            s_rz[j]  = -INFINITY;
            s_pen[j] = 0.0f;
            s_nat[j] = 0u;
            continue;
        }
        const float rz = v * cfg.logit_scale;
        if (!isfinite(rz)) {
            atomicExch(&s_bad, 1);
            s_id[j]  = -1;
            s_rz[j]  = -INFINITY;
            s_pen[j] = 0.0f;
            s_nat[j] = 0u;
            continue;
        }
        const uint8_t cls = token_class[id];
        const bool relaxed = prelax && rad_mg_is_prompt_relaxed(dr.prompt_relaxed_mask, cls);
        float pen = 0.0f;
        if (!relaxed && static_cast<uint32_t>(cls) < U) {
            const float raw_p = class_lut[static_cast<size_t>(cls) * lut_ld + static_cast<uint32_t>(gt.k_act)];
            if (raw_p < 0.0f && isfinite(raw_p)) pen = raw_p;
        }
        const bool nat = (pen == 0.0f) && (static_cast<uint32_t>(cls) < U) &&
                         ((class_is_script[cls] & kRadMguardClsTrueNative) != 0u) && !relaxed;
        const bool widen = (static_cast<uint32_t>(cls) < U) &&
                           ((class_is_script[cls] & kRadMguardClsForeignWiden) != 0u) && !relaxed;
        s_id[j]  = id;
        s_rz[j]  = rz;
        s_pen[j] = pen;
        s_nat[j] = static_cast<uint8_t>((nat ? 1u : 0u) | (widen ? 2u : 0u));
    }
    __syncthreads();

    if (tid == 0u && s_bad == 0) {
        for (uint32_t j = 1u; j < scan_n; ++j) {
            const int32_t id = s_id[j];
            if (id < 0) continue;
            for (uint32_t p = 0u; p < j; ++p) {
                if (s_id[p] == id) { s_id[j] = -1; break; }
            }
        }
        int32_t top1_j = -1;
        float   z_top  = -INFINITY;
        for (uint32_t j = 0u; j < scan_n; ++j) {
            const int32_t id = s_id[j];
            if (id < 0) continue;
            const float rz = s_rz[j];
            if (top1_j < 0 || rz > z_top || (rz == z_top && id < s_id[top1_j])) {
                z_top  = rz;
                top1_j = static_cast<int32_t>(j);
            }
        }
        if (top1_j >= 0) {
            float w_margin = 1.0f;
            if (s_pen[top1_j] < 0.0f) {
                bool  has_nat  = false;
                float z_native = -INFINITY;
                for (uint32_t j = 0u; j < scan_n; ++j) {
                    if (s_id[j] >= 0 && (s_nat[j] & 1u) != 0u && (!has_nat || s_rz[j] > z_native)) {
                        has_nat  = true;
                        z_native = s_rz[j];
                    }
                }
                if (!has_nat) {
                    w_margin = 0.0f;
                } else {
                    float gap = z_top - z_native;
                    if (gap < 0.0f) gap = 0.0f;
                    float p_native = 0.0f;
                    if (cfg.native_prob_min > 0.0f) {
                        double z_sum = 0.0, nat_sum = 0.0;
                        for (uint32_t j = 0u; j < scan_n; ++j) {
                            if (s_id[j] < 0) continue;
                            const double w = exp(static_cast<double>(s_rz[j]) - static_cast<double>(z_top));
                            z_sum += w;
                            if ((s_nat[j] & 1u) != 0u) nat_sum += w;
                        }
                        p_native = (z_sum > 0.0) ? static_cast<float>(nat_sum / z_sum) : 0.0f;
                    }
                    float m_lo = cfg.margin_lo;
                    float m_hi = cfg.margin_hi;
                    if (((dr.flags & kRadMguardFlagPromptAnchored) != 0u) &&
                        ((s_nat[top1_j] & 2u) != 0u) &&
                        cfg.margin_hi_anchored > m_hi) {
                        if (cfg.margin_lo_anchored > m_lo) m_lo = cfg.margin_lo_anchored;
                        m_hi = (cfg.margin_hi_anchored > m_lo) ? cfg.margin_hi_anchored : m_lo;
                    }
                    if (gap <= m_lo ||
                        (cfg.native_prob_min > 0.0f && p_native >= cfg.native_prob_min)) {
                        w_margin = 1.0f;
                    } else if (gap < m_hi) {
                        const float span = (m_hi - m_lo > 1e-6f) ? (m_hi - m_lo) : 1e-6f;
                        w_margin = (m_hi - gap) / span;
                        if (w_margin < 0.0f) w_margin = 0.0f;
                        if (w_margin > 1.0f) w_margin = 1.0f;
                    } else {
                        w_margin = 0.0f;
                    }
                }
            }
            s_w_margin = w_margin;
        }
    }
    __syncthreads();

    const float w_margin = s_w_margin;
    if (!(w_margin > 0.0f)) return;

    const float eff_scale = (gt.g * w_margin) / cfg.logit_scale;
    float* lg_row = logits + static_cast<size_t>(m) * lg_ld;
    for (uint32_t j = tid; j < scan_n; j += kMgApplyThreads) {
        const int32_t id = s_id[j];
        if (id < 0 || !(s_pen[j] < 0.0f)) continue;
        const float delta = eff_scale * s_pen[j];
        if (!(delta < 0.0f) || !isfinite(delta)) continue;
        const int64_t lcol = static_cast<int64_t>(id) - vocab_off;
        if (lcol < 0 || lcol >= static_cast<int64_t>(n_vocab)) continue;
        const float cur = lg_row[lcol];
        if (!isfinite(cur)) continue;
        lg_row[lcol] = cur + delta;
    }
}

}  /* namespace */

extern "C" int bw_rad_sample_mguard_gate(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 8) return RAD_E_INVAL;
    const RadTensor* hid   = rad_arg_in(a, 0);
    const RadTensor* aproj = rad_arg_in(a, 1);
    const RadTensor* tcfg  = rad_arg_in(a, 2);
    const RadTensor* rdesc = rad_arg_in(a, 3);
    const RadTensor* sstat = rad_arg_in(a, 4);
    const RadTensor* rstat = rad_arg_in(a, 5);
    const RadTensor* rgate = rad_arg_in(a, 6);
    const RadTensor* sprm  = rad_arg_in(a, 7);
    const RadTensor* comm  = (a->n_t > 8) ? rad_arg_in(a, 8) : nullptr;
    if (!hid || !aproj || !tcfg || !rdesc || !sstat || !rstat || !rgate || !sprm)
        return RAD_E_INVAL;

    uint32_t h_dtype = 0u;
    if (hid->dtype == RAD_BF16)      h_dtype = 0u;
    else if (hid->dtype == RAD_F16)  h_dtype = 1u;
    else if (hid->dtype == RAD_F32)  h_dtype = 2u;
    else return RAD_E_DTYPE;

    uint32_t a_dtype = 0u;
    if (aproj->dtype == RAD_BF16)     a_dtype = 0u;
    else if (aproj->dtype == RAD_F32) a_dtype = 1u;
    else return RAD_E_DTYPE;

    if ((tcfg->dtype != RAD_U32 && tcfg->dtype != RAD_I32) ||
        (rdesc->dtype != RAD_U32 && rdesc->dtype != RAD_I32) ||
        (sstat->dtype != RAD_U32 && sstat->dtype != RAD_I32) ||
        (rstat->dtype != RAD_U32 && rstat->dtype != RAD_I32) ||
        (rgate->dtype != RAD_U32 && rgate->dtype != RAD_I32) ||
        (sprm->dtype != RAD_U32 && sprm->dtype != RAD_I32))
        return RAD_E_DTYPE;
    if (comm && comm->dtype != RAD_I32) return RAD_E_DTYPE;
    if (!bw::is_contig_tensor(tcfg) || !bw::is_contig_tensor(rdesc) || !bw::is_contig_tensor(sstat) ||
        !bw::is_contig_tensor(rstat) || !bw::is_contig_tensor(rgate) || !bw::is_contig_tensor(sprm))
        return RAD_E_STRIDE;

    const int64_t D = rad_args_geti_or(a, "d_model", hid->rank >= 2 ? hid->shape[hid->rank - 1] : 0);
    const int64_t K = rad_args_geti_or(a, "n_groups", aproj->rank >= 2 ? aproj->shape[0] : 0);
    if (D <= 0 || K <= 0 || K > kRadMguardMaxGroups || !bw_mg_u32_ok(D)) return RAD_E_SHAPE;

    if (hid->rank < 2 || hid->shape[hid->rank - 1] != D ||
        aproj->rank < 2 || aproj->shape[aproj->rank - 1] != D)
        return RAD_E_SHAPE;
    int64_t M = 0, Ka = 0;
    const int64_t h_ld = bw_mg_rows_pitch(hid, D, &M);
    const int64_t a_ld = bw_mg_rows_pitch(aproj, D, &Ka);
    if (h_ld < 0 || a_ld < 0) return RAD_E_STRIDE;
    if (M <= 0 || Ka < K || !bw::grid_fits_1d(M) || !bw_mg_u32_ok(h_ld) || !bw_mg_u32_ok(a_ld))
        return RAD_E_SHAPE;
    if (rad_tensor_numel(tcfg) < kRadMguardCfgWords ||
        rad_tensor_numel(rdesc) < M * kRadMguardRowDescWords ||
        rad_tensor_numel(rgate) < M * kRadMguardGateWords ||
        rad_tensor_numel(sprm) < M * static_cast<int64_t>(kMgSpWords))
        return RAD_E_SHAPE;

    const int64_t max_seqs = rad_tensor_numel(sstat) / kRadMguardStateWords;
    const int64_t max_rows = rad_tensor_numel(rstat) / kRadMguardStateWords;
    if (max_seqs <= 0 || max_rows < M || !bw_mg_u32_ok(max_seqs) || !bw_mg_u32_ok(max_rows))
        return RAD_E_SHAPE;

    bw::drain_stale_error("bw_sample_mguard_gate");
    cudaStream_t cs = bw::to_cuda_stream(s);

    if (comm) {
        if (comm->rank != 2 || comm->shape[1] != 2) return RAD_E_SHAPE;
        int64_t C = 0;
        const int64_t c_ld = bw_mg_rows_pitch(comm, 2, &C);
        if (c_ld < 0) return RAD_E_STRIDE;
        if (C < 0 || (C > 0 && !bw::grid_fits_1d(C)) || !bw_mg_u32_ok(c_ld)) return RAD_E_SHAPE;
        if (C > 0) {
            bw_mguard_commit_kernel<<<static_cast<unsigned>(C), kMgCommitThreads, 0, cs>>>(
                static_cast<const int32_t*>(comm->data), static_cast<uint32_t>(c_ld), static_cast<uint32_t>(C),
                static_cast<const uint32_t*>(rstat->data), static_cast<uint32_t>(max_rows),
                static_cast<uint32_t*>(sstat->data), static_cast<uint32_t>(max_seqs));
            const int rc = bw::check_cuda(cudaGetLastError());
            if (rc != RAD_OK) return rc;
        }
    }

    bw_mguard_gate_kernel<<<static_cast<unsigned>(M), kMgGateThreads, 0, cs>>>(
        hid->data, h_dtype, static_cast<uint32_t>(h_ld),
        aproj->data, a_dtype, static_cast<uint32_t>(a_ld),
        static_cast<const uint32_t*>(tcfg->data),
        static_cast<const RadMguardRowDesc*>(rdesc->data),
        static_cast<uint32_t*>(sstat->data), static_cast<uint32_t>(max_seqs),
        static_cast<uint32_t*>(rstat->data), static_cast<uint32_t>(max_rows),
        static_cast<RadMguardGate*>(rgate->data),
        static_cast<uint32_t*>(sprm->data),
        static_cast<uint32_t>(M), static_cast<uint32_t>(D), static_cast<uint32_t>(K));
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_sample_mguard_apply(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 9) return RAD_E_INVAL;
    const RadTensor* lg    = rad_arg_in(a, 0);
    const RadTensor* ci    = rad_arg_in(a, 1);
    const RadTensor* cv    = rad_arg_in(a, 2);
    const RadTensor* rgate = rad_arg_in(a, 3);
    const RadTensor* rdesc = rad_arg_in(a, 4);
    const RadTensor* tcfg  = rad_arg_in(a, 5);
    const RadTensor* tcls  = rad_arg_in(a, 6);
    const RadTensor* clut  = rad_arg_in(a, 7);
    const RadTensor* cscr  = rad_arg_in(a, 8);
    if (!lg || !ci || !cv || !rgate || !rdesc || !tcfg || !tcls || !clut || !cscr)
        return RAD_E_INVAL;

    if (lg->dtype != RAD_F32 || cv->dtype != RAD_F32 || clut->dtype != RAD_F32) return RAD_E_DTYPE;
    if (ci->dtype != RAD_I32) return RAD_E_DTYPE;
    if ((rgate->dtype != RAD_U32 && rgate->dtype != RAD_I32) ||
        (rdesc->dtype != RAD_U32 && rdesc->dtype != RAD_I32) ||
        (tcfg->dtype != RAD_U32 && tcfg->dtype != RAD_I32))
        return RAD_E_DTYPE;
    if (tcls->dtype != RAD_U8 || cscr->dtype != RAD_U8) return RAD_E_DTYPE;
    if (!bw::is_contig_tensor(rgate) || !bw::is_contig_tensor(rdesc) ||
        !bw::is_contig_tensor(tcfg) || !bw::is_contig_tensor(tcls) || !bw::is_contig_tensor(cscr))
        return RAD_E_STRIDE;

    const int64_t n_vocab = rad_args_geti_or(a, "n_vocab", lg->rank >= 2 ? lg->shape[lg->rank - 1] : 0);
    const int64_t n_cand  = rad_args_geti_or(a, "n_cand", ci->rank >= 2 ? ci->shape[ci->rank - 1] : 0);
    const int64_t voff    = rad_args_geti_or(a, "vocab_off", 0);
    if (n_vocab <= 0 || n_cand <= 0 || voff < 0 || !bw_mg_u32_ok(n_vocab) || !bw_mg_u32_ok(n_cand))
        return RAD_E_SHAPE;

    if (lg->rank < 2 || lg->shape[lg->rank - 1] != n_vocab ||
        ci->rank < 2 || ci->shape[ci->rank - 1] != n_cand ||
        cv->rank < 2 || cv->shape[cv->rank - 1] != n_cand)
        return RAD_E_SHAPE;
    int64_t M = 0, Mi = 0, Mv = 0, U_rows = 0;
    const int64_t lg_ld = bw_mg_rows_pitch(lg, n_vocab, &M);
    const int64_t ci_ld = bw_mg_rows_pitch(ci, n_cand, &Mi);
    const int64_t cv_ld = bw_mg_rows_pitch(cv, n_cand, &Mv);
    if (lg_ld < 0 || ci_ld < 0 || cv_ld < 0) return RAD_E_STRIDE;
    if (M <= 0 || Mi < M || Mv < M || !bw::grid_fits_1d(M) ||
        !bw_mg_u32_ok(lg_ld) || !bw_mg_u32_ok(ci_ld) || !bw_mg_u32_ok(cv_ld))
        return RAD_E_SHAPE;

    if (clut->rank < 2 || clut->shape[clut->rank - 1] <= 0) return RAD_E_SHAPE;
    const int64_t lut_cols = clut->shape[clut->rank - 1];
    const int64_t lut_ld   = bw_mg_rows_pitch(clut, lut_cols, &U_rows);
    if (lut_ld < 0) return RAD_E_STRIDE;
    if (U_rows <= 0 || !bw_mg_u32_ok(lut_ld) || !bw_mg_u32_ok(U_rows) || !bw_mg_u32_ok(lut_cols))
        return RAD_E_SHAPE;
    if (rad_tensor_numel(rgate) < M * kRadMguardGateWords ||
        rad_tensor_numel(rdesc) < M * kRadMguardRowDescWords ||
        rad_tensor_numel(tcfg) < kRadMguardCfgWords ||
        rad_tensor_numel(cscr) < kRadMguardMaxClasses)
        return RAD_E_SHAPE;

    const int64_t tc_cap = rad_tensor_numel(tcls);
    if (tc_cap <= 0 || !bw_mg_u32_ok(tc_cap)) return RAD_E_SHAPE;

    bw::drain_stale_error("bw_sample_mguard_apply");
    bw_mguard_apply_kernel<<<static_cast<unsigned>(M), kMgApplyThreads, 0, bw::to_cuda_stream(s)>>>(
        static_cast<float*>(lg->data), static_cast<uint32_t>(lg_ld),
        static_cast<const int32_t*>(ci->data), static_cast<uint32_t>(ci_ld),
        static_cast<const float*>(cv->data), static_cast<uint32_t>(cv_ld),
        static_cast<const RadMguardGate*>(rgate->data),
        static_cast<const RadMguardRowDesc*>(rdesc->data),
        static_cast<const uint32_t*>(tcfg->data),
        static_cast<const uint8_t*>(tcls->data), static_cast<uint32_t>(tc_cap),
        static_cast<const float*>(clut->data), static_cast<uint32_t>(lut_ld),
        static_cast<uint32_t>(U_rows), static_cast<uint32_t>(lut_cols),
        static_cast<const uint8_t*>(cscr->data),
        static_cast<uint32_t>(M), static_cast<uint32_t>(n_vocab), static_cast<uint32_t>(n_cand), voff);
    return bw::check_cuda(cudaGetLastError());
}
