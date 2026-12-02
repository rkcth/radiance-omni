/* bw_norm.cu -- RMSNorm, fused RMSNorm+Add, and LayerNorm CUDA kernels for Blackwell sm_120.
 *
 * Numeric contract: f32 accumulation across the row (warp + block reduction in f32), optional
 * weight `w`, `wadd` (Gemma/Qwen3.5 `1 + w`), `mult`, and exact RTNE narrowing to output dtype.
 * For `rmsnorm_add`: variance is computed on unrounded f32 sum `x + residual`, `residual_out`
 * stores rounded `x + residual`, and the normalized multiply reads the narrowed `residual_out`
 * value, matching libref/ref_elementwise.cpp exactly.
 */
#include "bw_common.cuh"

namespace {

template <int kThreads>
__global__ void bw_rmsnorm_kernel(const void* x, const void* w, void* y,
                                  int64_t rows, int64_t n, int64_t x_pitch, int64_t y_pitch,
                                  uint32_t dt, float eps, float wadd, float mult) {
    const int64_t r = static_cast<int64_t>(blockIdx.x);
    if (r >= rows) return;
    const int64_t xb = r * x_pitch;
    const int64_t yb = r * y_pitch;

    float ss = 0.0f;
    for (int64_t i = threadIdx.x; i < n; i += kThreads) {
        const float v = bw::ld_dt(dt, x, xb + i);
        ss += v * v;
    }
    const float mean_sq = bw::block_sum_f32<kThreads>(ss) / static_cast<float>(n);
    const float inv_rms = rsqrtf(mean_sq + eps);

    for (int64_t i = threadIdx.x; i < n; i += kThreads) {
        const float xv = bw::ld_dt(dt, x, xb + i);
        const float wv = w ? (bw::ld_dt(dt, w, i) + wadd) : (1.0f + wadd);
        bw::st_dt(dt, y, yb + i, xv * inv_rms * wv * mult);
    }
}

template <int kThreads>
__global__ void bw_rmsnorm_add_kernel(const void* x, const void* res, const void* w,
                                      void* y, void* res_out,
                                      int64_t rows, int64_t n,
                                      int64_t x_pitch, int64_t r_pitch,
                                      int64_t y_pitch, int64_t ro_pitch,
                                      uint32_t dt, float eps, float wadd) {
    const int64_t r = static_cast<int64_t>(blockIdx.x);
    if (r >= rows) return;
    const int64_t xb  = r * x_pitch;
    const int64_t rb  = r * r_pitch;
    const int64_t yb  = r * y_pitch;
    const int64_t rob = r * ro_pitch;

    float ss = 0.0f;
    for (int64_t i = threadIdx.x; i < n; i += kThreads) {
        const float sum = bw::ld_dt(dt, x, xb + i) + bw::ld_dt(dt, res, rb + i);
        ss += sum * sum;
        bw::st_dt(dt, res_out, rob + i, sum);
    }
    const float mean_sq = bw::block_sum_f32<kThreads>(ss) / static_cast<float>(n);
    const float inv_rms = rsqrtf(mean_sq + eps);
    __syncthreads();

    for (int64_t i = threadIdx.x; i < n; i += kThreads) {
        const float rv = bw::ld_dt(dt, res_out, rob + i);
        const float wv = bw::ld_dt(dt, w, i) + wadd;
        bw::st_dt(dt, y, yb + i, rv * inv_rms * wv);
    }
}

template <int kThreads>
__global__ void bw_layernorm_kernel(const void* x, const void* w, const void* b, void* y,
                                    int64_t rows, int64_t n, int64_t x_pitch, int64_t y_pitch,
                                    uint32_t dt, float eps) {
    const int64_t r = static_cast<int64_t>(blockIdx.x);
    if (r >= rows) return;
    const int64_t xb = r * x_pitch;
    const int64_t yb = r * y_pitch;

    float sum = 0.0f;
    for (int64_t i = threadIdx.x; i < n; i += kThreads)
        sum += bw::ld_dt(dt, x, xb + i);
    const float mean = bw::block_sum_f32<kThreads>(sum) / static_cast<float>(n);

    float var_sum = 0.0f;
    for (int64_t i = threadIdx.x; i < n; i += kThreads) {
        const float d = bw::ld_dt(dt, x, xb + i) - mean;
        var_sum += d * d;
    }
    const float inv_std = rsqrtf(bw::block_sum_f32<kThreads>(var_sum) / static_cast<float>(n) + eps);

    for (int64_t i = threadIdx.x; i < n; i += kThreads) {
        const float xv = bw::ld_dt(dt, x, xb + i);
        const float wv = bw::ld_dt(dt, w, i);
        const float bv = b ? bw::ld_dt(dt, b, i) : 0.0f;
        bw::st_dt(dt, y, yb + i, (xv - mean) * inv_std * wv + bv);
    }
}

}  /* namespace */

extern "C" int bw_rad_rmsnorm(const RadArgs* a, RadStream s) {
    const RadTensor* x = rad_arg_in(a, 0);
    const RadTensor* w = rad_arg_in(a, 1);  /* optional */
    const RadTensor* y = rad_arg_in(a, 2);
    if (!x || !y) return RAD_E_INVAL;
    const int64_t n = rad_args_geti_or(a, "n", rad_tensor_lastdim(y));
    const int64_t rows = bw::tensor_rows_for(y, n);
    if (n <= 0 || rows <= 0) return RAD_E_SHAPE;
    const float eps  = static_cast<float>(rad_args_getf_or(a, "eps", 1e-6));
    const float wadd = static_cast<float>(rad_args_getf_or(a, "wadd", 0.0));
    const float mult = static_cast<float>(rad_args_getf_or(a, "mult", 1.0));
    constexpr int kT = 256;
    bw_rmsnorm_kernel<kT><<<static_cast<unsigned>(rows), kT, 0, bw::to_cuda_stream(s)>>>(
        x->data, w ? w->data : nullptr, y->data,
        rows, n, bw::row_pitch(x, n), bw::row_pitch(y, n),
        y->dtype, eps, wadd, mult);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_rmsnorm_add(const RadArgs* a, RadStream s) {
    const RadTensor* x   = rad_arg_in(a, 0);
    const RadTensor* res = rad_arg_in(a, 1);
    const RadTensor* w   = rad_arg_in(a, 2);
    const RadTensor* y   = rad_arg_in(a, 3);
    const RadTensor* ro  = rad_arg_in(a, 4);
    if (!x || !res || !w || !y || !ro) return RAD_E_INVAL;
    const int64_t n = rad_args_geti_or(a, "n", rad_tensor_lastdim(y));
    const int64_t rows = bw::tensor_rows_for(y, n);
    if (n <= 0 || rows <= 0) return RAD_E_SHAPE;
    const float eps  = static_cast<float>(rad_args_getf_or(a, "eps", 1e-6));
    const float wadd = static_cast<float>(rad_args_getf_or(a, "wadd", 0.0));
    constexpr int kT = 256;
    bw_rmsnorm_add_kernel<kT><<<static_cast<unsigned>(rows), kT, 0, bw::to_cuda_stream(s)>>>(
        x->data, res->data, w->data, y->data, ro->data,
        rows, n, bw::row_pitch(x, n), bw::row_pitch(res, n),
        bw::row_pitch(y, n), bw::row_pitch(ro, n),
        y->dtype, eps, wadd);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_layernorm(const RadArgs* a, RadStream s) {
    const RadTensor* x = rad_arg_in(a, 0);
    const RadTensor* w = rad_arg_in(a, 1);
    const RadTensor* b = rad_arg_in(a, 2);  /* optional */
    const RadTensor* y = rad_arg_in(a, 3);
    if (!x || !w || !y) return RAD_E_INVAL;
    const int64_t n = rad_args_geti_or(a, "n", rad_tensor_lastdim(y));
    const int64_t rows = bw::tensor_rows_for(y, n);
    if (n <= 0 || rows <= 0) return RAD_E_SHAPE;
    const float eps = static_cast<float>(rad_args_getf_or(a, "eps", 1e-5));
    constexpr int kT = 256;
    bw_layernorm_kernel<kT><<<static_cast<unsigned>(rows), kT, 0, bw::to_cuda_stream(s)>>>(
        x->data, w->data, b ? b->data : nullptr, y->data,
        rows, n, bw::row_pitch(x, n), bw::row_pitch(y, n),
        y->dtype, eps);
    return bw::check_cuda(cudaGetLastError());
}
