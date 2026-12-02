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

namespace {

static inline bool valid_param_dt(uint32_t dt) {
    return dt == RAD_U32 || dt == RAD_I32 || dt == RAD_F32;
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

/* Exact iterative block-cooperative top-k: descending value, ties to lower id, NaNs excluded,
 * and stops emitting once candidates are exhausted (k > n_vocab or all-NaN). */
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
        sum += static_cast<float>(exp(static_cast<double>(cv[vb + i * vs] - mx)));
    }
    const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    const float u = bw_uniform01(pr.seed ^ RAD_SAMPLE_KEY_PICK, pr.pos);

    float cum = 0.0f;
    int32_t chosen = -1, last = -1;
    for (int64_t i = 0; i < n_cand; ++i) {
        const int32_t id = ci[ib + i * is];
        if (id < 0) continue;
        const float v = cv[vb + i * vs];
        if (v > -INFINITY) last = id;
        cum += static_cast<float>(exp(static_cast<double>(v - mx))) * inv;
        if (u < cum) { chosen = id; break; }
    }
    tok[bw::offlin(tkv, m)] = (chosen >= 0) ? chosen : last;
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
    if (rad_tensor_numel(pr) * 4 < M * static_cast<int64_t>(sizeof(RadSampleParams)))
        return RAD_E_SHAPE;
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
    if (rad_tensor_numel(pr) * 4 < M * static_cast<int64_t>(sizeof(RadSampleParams)))
        return RAD_E_SHAPE;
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
    if (rad_tensor_numel(pr) * 4 < M * static_cast<int64_t>(sizeof(RadSampleParams)))
        return RAD_E_SHAPE;
    bw::drain_stale_error("bw_sample_pick");
    const unsigned grid = static_cast<unsigned>((M + 63) / 64);
    bw_sample_pick_kernel<<<grid, 64, 0, bw::to_cuda_stream(s)>>>(
        static_cast<const int32_t*>(ci->data), bw::make_view(ci),
        static_cast<const float*>(cv->data), bw::make_view(cv),
        static_cast<const RadSampleParams*>(pr->data),
        static_cast<int32_t*>(tok->data), bw::make_view(tok), M, nc);
    return bw::check_cuda(cudaGetLastError());
}
