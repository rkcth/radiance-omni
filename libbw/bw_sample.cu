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

#include <cfloat>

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
