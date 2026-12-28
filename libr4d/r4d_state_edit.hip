/* r4d_state_edit.hip -- OMNI-ONLY — DO NOT UPSTREAM:
 * RDNA4 (gfx1201) HIP kernel for one-shot post-prefill LPTune-style recurrent-state editing:
 *   S_new[l, h, v, k] = S[l, h, v, k] + scale * (B[l, h, v, k] + G[l, h, k] * (S[l, h, v, k] / rms_v))
 * where rms_v = sqrt(mean_v(S[l, h, :, k]^2) + eps) reduces along the value axis (dim 2, head_v).
 *
 * Consecutive threads map to consecutive keys k, giving 100% coalesced accesses along K in
 * Radiance's [n_layers, n_head, head_v, head_k] state layout with zero LDS and zero VGPR spills.
 * Supports RAD_F32, RAD_BF16, and RAD_F16 state buffers; exact FP32 arithmetic throughout.
 */
#include "r4d.h"
#include "r4d_common.h"
#include "r4d_launch.h"
#include "r4d_plugin.h"
#include "rad_plugin.h"

#ifdef RAD_OMNI_ONLY

#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>

namespace r4d_state_edit {

enum StateFmt : int { kFmtF32 = 0, kFmtBF16 = 1, kFmtF16 = 2 };

template <int Fmt>
__device__ __forceinline__ float load_elem(const void* base, int64_t idx) {
    if constexpr (Fmt == kFmtF32) {
        return static_cast<const float*>(base)[idx];
    } else if constexpr (Fmt == kFmtBF16) {
        return bf16_to_f32(static_cast<const uint16_t*>(base)[idx]);
    } else {
        return static_cast<float>(static_cast<const _Float16*>(base)[idx]);
    }
}

template <int Fmt>
__device__ __forceinline__ void store_elem(void* base, int64_t idx, float val) {
    if constexpr (Fmt == kFmtF32) {
        static_cast<float*>(base)[idx] = val;
    } else if constexpr (Fmt == kFmtBF16) {
        static_cast<uint16_t*>(base)[idx] = f32_to_bf16(val);
    } else {
        static_cast<_Float16*>(base)[idx] = static_cast<_Float16>(val);
    }
}

template <int Fmt>
__global__ void __launch_bounds__(128)
recurrent_state_edit_kernel(void* __restrict__ state,
                            const float* __restrict__ bias,
                            const float* __restrict__ gain,
                            int64_t s_layer_stride,
                            int64_t H,
                            int64_t V,
                            int64_t K,
                            float scale,
                            float eps_eff) {
    const int64_t h = static_cast<int64_t>(blockIdx.x);
    const int64_t l = static_cast<int64_t>(blockIdx.y);
    const int64_t k = static_cast<int64_t>(blockIdx.z) * 128 + static_cast<int64_t>(threadIdx.x);
    if (k >= K) return;

    const int64_t head_elems = V * K;
    const int64_t s_base     = l * s_layer_stride + h * head_elems + k;
    const float*  b_col      = bias + (l * H + h) * head_elems + k;
    const float   gval       = gain[(l * H + h) * K + k];

    float sum = 0.0f;
#pragma unroll 8
    for (int64_t v = 0; v < V; ++v) {
        const float x = load_elem<Fmt>(state, s_base + v * K);
        sum += x * x;
    }
    const float inv_rms = 1.0f / sqrtf(sum * (1.0f / static_cast<float>(V)) + eps_eff);
#pragma unroll 8
    for (int64_t v = 0; v < V; ++v) {
        const int64_t idx   = s_base + v * K;
        const float   s_old = load_elem<Fmt>(state, idx);
        const float   s_new = s_old + scale * (b_col[v * K] + gval * (s_old * inv_rms));
        store_elem<Fmt>(state, idx, s_new);
    }
}

}  /* namespace r4d_state_edit */

extern "C" int r4d_rad_recurrent_state_edit(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 3) return RAD_E_INVAL;
    const RadTensor* state = &a->t[0];
    const RadTensor* bias  = &a->t[1];
    const RadTensor* gain  = &a->t[2];
    if (!state->data || !bias->data || !gain->data) return RAD_E_INVAL;
    if (state->data == bias->data || state->data == gain->data) return RAD_E_INVAL;

    const int64_t L = rad_args_geti_or(a, "n_layers", 0);
    const int64_t H = rad_args_geti_or(a, "n_head", 0);
    const int64_t V = rad_args_geti_or(a, "head_v", 0);
    const int64_t K = rad_args_geti_or(a, "head_k", 0);
    const float scale = static_cast<float>(rad_args_getf_or(a, "scale", 0.0));
    const float eps   = static_cast<float>(rad_args_getf_or(a, "eps", 1e-12));
    if (L <= 0 || H <= 0 || V <= 0 || K <= 0) return RAD_E_SHAPE;
    if (!std::isfinite(scale) || !std::isfinite(eps) || eps < 0.0f) return RAD_E_INVAL;

    if (state->dtype != RAD_F32 && state->dtype != RAD_BF16 && state->dtype != RAD_F16)
        return RAD_E_UNSUPPORTED;
    if (bias->dtype != RAD_F32 || gain->dtype != RAD_F32) return RAD_E_UNSUPPORTED;

    if (state->rank != 4 || state->shape[0] != L || state->shape[1] != H ||
        state->shape[2] != V || state->shape[3] != K)
        return RAD_E_SHAPE;
    if (bias->rank != 4 || bias->shape[0] != L || bias->shape[1] != H ||
        bias->shape[2] != V || bias->shape[3] != K)
        return RAD_E_SHAPE;
    if (gain->rank != 3 || gain->shape[0] != L || gain->shape[1] != H ||
        gain->shape[2] != K)
        return RAD_E_SHAPE;

    int64_t head_elems = 0, layer_elems = 0, hk_elems = 0, total_b = 0;
    if (__builtin_mul_overflow(V, K, &head_elems) ||
        __builtin_mul_overflow(H, head_elems, &layer_elems) ||
        __builtin_mul_overflow(H, K, &hk_elems) ||
        __builtin_mul_overflow(L, layer_elems, &total_b))
        return RAD_E_SHAPE;
    if (state->stride[3] != 1 || state->stride[2] != K || state->stride[1] != head_elems ||
        (L > 1 && state->stride[0] < layer_elems))
        return RAD_E_STRIDE;
    if (L > 1) {
        int64_t span = 0, end_off = 0;
        if (__builtin_mul_overflow(L - 1, state->stride[0], &span) ||
            __builtin_add_overflow(span, layer_elems, &end_off))
            return RAD_E_STRIDE;
    }
    if (bias->stride[3] != 1 || bias->stride[2] != K || bias->stride[1] != head_elems ||
        (L > 1 && bias->stride[0] != layer_elems))
        return RAD_E_STRIDE;
    if (gain->stride[2] != 1 || gain->stride[1] != K || (L > 1 && gain->stride[0] != hk_elems))
        return RAD_E_STRIDE;

    if (scale == 0.0f) return RAD_OK;

    if (H > 65535 || L > 65535 || K > 65535LL * 128LL) return RAD_E_UNSUPPORTED;
    const int64_t k_blocks = (K - 1) / 128 + 1;

    const float eps_eff = eps >= 1e-30f ? eps : 1e-30f;
    const dim3 grid(static_cast<unsigned>(H), static_cast<unsigned>(L),
                    static_cast<unsigned>(k_blocks));
    const dim3 block(128u);
    const hipStream_t hs = reinterpret_cast<hipStream_t>(stream);

    if (state->dtype == RAD_F32) {
        R4D_KLAUNCH(R4D_KNAME(r4d_state_edit::recurrent_state_edit_kernel<r4d_state_edit::kFmtF32>),
                    grid, block, hs, state->data, static_cast<const float*>(bias->data),
                    static_cast<const float*>(gain->data), state->stride[0], H, V, K,
                    scale, eps_eff);
    } else if (state->dtype == RAD_BF16) {
        R4D_KLAUNCH(R4D_KNAME(r4d_state_edit::recurrent_state_edit_kernel<r4d_state_edit::kFmtBF16>),
                    grid, block, hs, state->data, static_cast<const float*>(bias->data),
                    static_cast<const float*>(gain->data), state->stride[0], H, V, K,
                    scale, eps_eff);
    } else {
        R4D_KLAUNCH(R4D_KNAME(r4d_state_edit::recurrent_state_edit_kernel<r4d_state_edit::kFmtF16>),
                    grid, block, hs, state->data, static_cast<const float*>(bias->data),
                    static_cast<const float*>(gain->data), state->stride[0], H, V, K,
                    scale, eps_eff);
    }
    const hipError_t err = hipGetLastError();
    return err == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

#endif /* RAD_OMNI_ONLY */
