/* bw_sample.cu -- Greedy argmax and exact descending top-k selection (ties to lower token id)
 * for NVIDIA Blackwell sm_120.
 */
#include "bw_common.cuh"
#include "rad_sample.h"

namespace {

struct ValIdx {
    float   val;
    int32_t idx;
};

__device__ __forceinline__ bool better_pair(const ValIdx& a, const ValIdx& b) {
    if (a.idx < 0) return false;
    if (b.idx < 0) return true;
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
    return ValIdx{ s_val[0], s_idx[0] };
}

template <int kThreads>
__global__ void bw_sample_argmax_kernel(const float* logits, int32_t* token,
                                        int64_t M, int64_t n_vocab, int64_t lg_pitch) {
    const int64_t m = static_cast<int64_t>(blockIdx.x);
    if (m >= M) return;
    const float* row = logits + m * lg_pitch;
    ValIdx best { -INFINITY, -1 };
    for (int64_t i = threadIdx.x; i < n_vocab; i += kThreads) {
        const float v = row[i];
        ValIdx cand { v, static_cast<int32_t>(i) };
        if (better_pair(cand, best)) best = cand;
    }
    best = block_argmax_pair<kThreads>(best);
    if (threadIdx.x == 0) token[m] = best.idx;
}

/* Exact iterative block-cooperative top-k: guarantees descending order with exact tie-break
 * to the lower token id, matching libref/ref_sample.cpp bit-for-bit. */
template <int kThreads>
__global__ void bw_sample_topk_kernel(const float* logits, const RadSampleParams* params,
                                      int32_t* cand_idx, float* cand_val, uint32_t* pairs,
                                      int64_t M, int64_t n_vocab, int64_t n_cand, int64_t voff,
                                      int64_t lg_pitch, int64_t ci_pitch, int64_t cv_pitch,
                                      int64_t pp_pitch) {
    const int64_t m = static_cast<int64_t>(blockIdx.x);
    if (m >= M) return;
    const RadSampleParams pr = params[m];
    int64_t k = pr.top_k;
    if (k <= 0 || k > n_cand) k = n_cand;
    if (pr.flags & RAD_SP_GREEDY) k = 0;

    const float* row = logits + m * lg_pitch;
    float   prev_val = INFINITY;
    int32_t prev_idx = -1;

    for (int64_t r = 0; r < n_cand; ++r) {
        ValIdx best { -INFINITY, -1 };
        if (r < k) {
            for (int64_t i = threadIdx.x; i < n_vocab; i += kThreads) {
                const float v = row[i];
                const int32_t ii = static_cast<int32_t>(i);
                /* Strictly after (prev_val, prev_idx) in descending (val, -idx) order */
                if (prev_idx >= 0) {
                    if (v > prev_val) continue;
                    if (v == prev_val && ii <= prev_idx) continue;
                }
                ValIdx cand { v, ii };
                if (better_pair(cand, best)) best = cand;
            }
            best = block_argmax_pair<kThreads>(best);
        }

        if (threadIdx.x == 0) {
            const bool ok = (r < k && best.idx >= 0);
            cand_idx[m * ci_pitch + r] = ok ? best.idx : -1;
            cand_val[m * cv_pitch + r] = ok ? best.val : -INFINITY;
            if (pairs) {
                const float pv = ok ? best.val : -INFINITY;
                pairs[m * pp_pitch + 2 * r]     = ok ? static_cast<uint32_t>(best.idx + voff) : 0xffffffffu;
                pairs[m * pp_pitch + 2 * r + 1] = __float_as_uint(pv);
            }
        }
        prev_val = best.val;
        prev_idx = best.idx;
        __syncthreads();
    }
}

}  /* namespace */

extern "C" int bw_rad_sample_argmax(const RadArgs* a, RadStream s) {
    const RadTensor* lg  = rad_arg_in(a, 0);
    const RadTensor* tok = rad_arg_in(a, 2);
    if (!lg || !tok) return RAD_E_INVAL;
    const int64_t nv = rad_args_geti_or(a, "n_vocab", rad_tensor_lastdim(lg));
    const int64_t M  = bw::tensor_rows_for(lg, nv);
    if (nv <= 0 || M <= 0) return RAD_E_SHAPE;
    constexpr int kT = 256;
    bw_sample_argmax_kernel<kT><<<static_cast<unsigned>(M), kT, 0, bw::to_cuda_stream(s)>>>(
        static_cast<const float*>(lg->data), static_cast<int32_t*>(tok->data),
        M, nv, bw::row_pitch(lg, nv));
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_sample_topk(const RadArgs* a, RadStream s) {
    const RadTensor* lg = rad_arg_in(a, 0);
    const RadTensor* pr = rad_arg_in(a, 1);
    const RadTensor* ci = rad_arg_in(a, 2);
    const RadTensor* cv = rad_arg_in(a, 3);
    const RadTensor* pp = rad_arg_in(a, 4);  /* optional */
    if (!lg || !pr || !ci || !cv) return RAD_E_INVAL;
    const int64_t nv   = rad_args_geti_or(a, "n_vocab", rad_tensor_lastdim(lg));
    const int64_t M    = bw::tensor_rows_for(lg, nv);
    const int64_t nc   = ci->rank >= 2 ? ci->shape[ci->rank - 1] : (rad_tensor_numel(ci) / M);
    const int64_t voff = rad_args_geti_or(a, "vocab_off", 0);
    if (nv <= 0 || M <= 0 || nc <= 0) return RAD_E_SHAPE;
    constexpr int kT = 256;
    bw_sample_topk_kernel<kT><<<static_cast<unsigned>(M), kT, 0, bw::to_cuda_stream(s)>>>(
        static_cast<const float*>(lg->data),
        static_cast<const RadSampleParams*>(pr->data),
        static_cast<int32_t*>(ci->data),
        static_cast<float*>(cv->data),
        pp ? static_cast<uint32_t*>(pp->data) : nullptr,
        M, nv, nc, voff,
        bw::row_pitch(lg, nv), bw::row_pitch(ci, nc), bw::row_pitch(cv, nc),
        pp ? bw::row_pitch(pp, 2 * nc) : 0);
    return bw::check_cuda(cudaGetLastError());
}
