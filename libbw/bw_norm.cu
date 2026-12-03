/* bw_norm.cu -- RMSNorm, fused RMSNorm+Add, and LayerNorm CUDA kernels for Blackwell sm_120.
 *
 * Numeric contract:
 *   - f32 accumulation across the row (WAR-safe warp + block reduction in f32).
 *   - Per-operand dtypes (`x->dtype`, `w->dtype`, `b->dtype`, `res->dtype`, `y->dtype`) so F32
 *     norm weights paired with BF16/F16 activations are read accurately.
 *   - Exact libref `rowoff` / `laststride` addressing supporting rank-2 per-head norms
 *     (`[T, H*d]` with `n = d`) and strided rank-3 QKV slices (`[T, H, d]`).
 *   - For `rmsnorm_add`: variance is taken from unrounded f32 sum `x + residual`, `residual_out`
 *     stores narrowed `x + residual`, and the normalized multiply reads the narrowed `residual_out`.
 */
#include "bw_common.cuh"

#include <cmath>

namespace {

/* 1-warp-per-row RMSNorm fast path (4 warps / 128 threads = 4 rows/CTA, 0 SMEM, 0 barriers)
 * for per-head norms (n <= 256, e.g., head_dim = 64/128/256). */
__global__ void bw_rmsnorm_warp_kernel(const void* x, bw::TensorView xv,
                                       const void* w, bw::TensorView wv,
                                       void* y, bw::TensorView yv,
                                       int64_t rows, int64_t n,
                                       float eps, float wadd, float mult) {
    const int64_t r = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane  = threadIdx.x & 31;
    if (r >= rows) return;
    const int64_t xb = bw::rowoff(xv, r, n);
    const int64_t yb = bw::rowoff(yv, r, n);
    const int64_t xs = bw::laststride(xv);
    const int64_t ys = bw::laststride(yv);
    const int64_t ws = w ? bw::laststride(wv) : 1;

    float ss = 0.0f;
    for (int64_t i = lane; i < n; i += 32) {
        const float v = bw::ld_dt(xv.dtype, x, xb + i * xs);
        ss += v * v;
    }
    const float mean_sq = bw::warp_sum_f32(ss) / static_cast<float>(n);
    const float inv_rms = rsqrtf(mean_sq + eps);

    for (int64_t i = lane; i < n; i += 32) {
        const float xval = bw::ld_dt(xv.dtype, x, xb + i * xs);
        const float gval = w ? (bw::ld_dt(wv.dtype, w, i * ws) + wadd) : 1.0f;
        bw::st_dt(yv.dtype, y, yb + i * ys, xval * inv_rms * gval * mult);
    }
}

template <int kThreads>
__global__ void bw_rmsnorm_kernel(const void* x, bw::TensorView xv,
                                  const void* w, bw::TensorView wv,
                                  void* y, bw::TensorView yv,
                                  int64_t rows, int64_t n,
                                  float eps, float wadd, float mult) {
    const int64_t r = static_cast<int64_t>(blockIdx.x);
    if (r >= rows) return;
    const int64_t xb = bw::rowoff(xv, r, n);
    const int64_t yb = bw::rowoff(yv, r, n);
    const int64_t xs = bw::laststride(xv);
    const int64_t ys = bw::laststride(yv);
    const int64_t ws = w ? bw::laststride(wv) : 1;

    float ss = 0.0f;
    for (int64_t i = threadIdx.x; i < n; i += kThreads) {
        const float v = bw::ld_dt(xv.dtype, x, xb + i * xs);
        ss += v * v;
    }
    const float mean_sq = bw::block_sum_f32<kThreads>(ss) / static_cast<float>(n);
    const float inv_rms = rsqrtf(mean_sq + eps);

    for (int64_t i = threadIdx.x; i < n; i += kThreads) {
        const float xval = bw::ld_dt(xv.dtype, x, xb + i * xs);
        const float gval = w ? (bw::ld_dt(wv.dtype, w, i * ws) + wadd) : 1.0f;
        bw::st_dt(yv.dtype, y, yb + i * ys, xval * inv_rms * gval * mult);
    }
}

template <int kThreads>
__global__ void bw_rmsnorm_add_kernel(const void* x, bw::TensorView xv,
                                      const void* res, bw::TensorView rv,
                                      const void* w, bw::TensorView wv,
                                      void* y, bw::TensorView yv,
                                      void* res_out, bw::TensorView rov,
                                      int64_t rows, int64_t n,
                                      float eps, float wadd) {
    const int64_t r = static_cast<int64_t>(blockIdx.x);
    if (r >= rows) return;
    const int64_t xb  = bw::rowoff(xv, r, n);
    const int64_t rb  = bw::rowoff(rv, r, n);
    const int64_t yb  = bw::rowoff(yv, r, n);
    const int64_t rob = bw::rowoff(rov, r, n);
    const int64_t xs  = bw::laststride(xv);
    const int64_t rs  = bw::laststride(rv);
    const int64_t ys  = bw::laststride(yv);
    const int64_t ros = bw::laststride(rov);
    const int64_t ws  = bw::laststride(wv);

    float ss = 0.0f;
    for (int64_t i = threadIdx.x; i < n; i += kThreads) {
        const float sum = bw::ld_dt(xv.dtype, x, xb + i * xs)
                        + bw::ld_dt(rv.dtype, res, rb + i * rs);
        ss += sum * sum;
        bw::st_dt(rov.dtype, res_out, rob + i * ros, sum);
    }
    const float mean_sq = bw::block_sum_f32<kThreads>(ss) / static_cast<float>(n);
    const float inv_rms = rsqrtf(mean_sq + eps);

    for (int64_t i = threadIdx.x; i < n; i += kThreads) {
        const float rval = bw::ld_dt(rov.dtype, res_out, rob + i * ros);
        const float gval = bw::ld_dt(wv.dtype, w, i * ws) + wadd;
        bw::st_dt(yv.dtype, y, yb + i * ys, rval * inv_rms * gval);
    }
}

template <int kThreads>
__global__ void bw_layernorm_kernel(const void* x, bw::TensorView xv,
                                    const void* w, bw::TensorView wv,
                                    const void* b, bw::TensorView bv,
                                    void* y, bw::TensorView yv,
                                    int64_t rows, int64_t n, float eps) {
    const int64_t r = static_cast<int64_t>(blockIdx.x);
    if (r >= rows) return;
    const int64_t xb = bw::rowoff(xv, r, n);
    const int64_t yb = bw::rowoff(yv, r, n);
    const int64_t xs = bw::laststride(xv);
    const int64_t ys = bw::laststride(yv);
    const int64_t ws = bw::laststride(wv);
    const int64_t bs = b ? bw::laststride(bv) : 1;

    float sum = 0.0f;
    for (int64_t i = threadIdx.x; i < n; i += kThreads)
        sum += bw::ld_dt(xv.dtype, x, xb + i * xs);
    const float mean = bw::block_sum_f32<kThreads>(sum) / static_cast<float>(n);

    float var_sum = 0.0f;
    for (int64_t i = threadIdx.x; i < n; i += kThreads) {
        const float d = bw::ld_dt(xv.dtype, x, xb + i * xs) - mean;
        var_sum += d * d;
    }
    const float inv_std = rsqrtf(bw::block_sum_f32<kThreads>(var_sum) / static_cast<float>(n) + eps);

    for (int64_t i = threadIdx.x; i < n; i += kThreads) {
        const float xval = bw::ld_dt(xv.dtype, x, xb + i * xs);
        const float gval = bw::ld_dt(wv.dtype, w, i * ws);
        const float bval = b ? bw::ld_dt(bv.dtype, b, i * bs) : 0.0f;
        bw::st_dt(yv.dtype, y, yb + i * ys, (xval - mean) * inv_std * gval + bval);
    }
}

}  /* namespace */

extern "C" int bw_rad_rmsnorm(const RadArgs* a, RadStream s) {
    const RadTensor* x = rad_arg_in(a, 0);
    const RadTensor* w = rad_arg_in(a, 1);  /* optional */
    const RadTensor* y = rad_arg_in(a, 2);
    if (!x || !y) return RAD_E_INVAL;
    if (!bw::is_float_dt(x->dtype) || !bw::is_float_dt(y->dtype) || (w && !bw::is_float_dt(w->dtype)))
        return RAD_E_DTYPE;
    const int64_t n = rad_args_geti_or(a, "n", rad_tensor_lastdim(y));
    const int64_t rows = bw::tensor_rows_for(y, n);
    if (n <= 0 || rows <= 0 || rad_tensor_numel(x) < rows * n) return RAD_E_SHAPE;
    if (w && rad_tensor_numel(w) < n) return RAD_E_SHAPE;
    const float eps  = static_cast<float>(rad_args_getf_or(a, "eps", 1e-6));
    const float wadd = static_cast<float>(rad_args_getf_or(a, "wadd", 0.0));
    const float mult = static_cast<float>(rad_args_getf_or(a, "mult", 1.0));
    if (!std::isfinite(eps) || eps < 0.0f || !std::isfinite(wadd) || !std::isfinite(mult))
        return RAD_E_INVAL;
    if (!w && wadd != 0.0f) return RAD_E_INVAL;
    bw::drain_stale_error("bw_rmsnorm");
    if (n <= 256) {
        const unsigned grid = static_cast<unsigned>((rows * 32 + 127) / 128);
        bw_rmsnorm_warp_kernel<<<grid, 128, 0, bw::to_cuda_stream(s)>>>(
            x->data, bw::make_view(x),
            w ? w->data : nullptr, bw::make_view(w),
            y->data, bw::make_view(y),
            rows, n, eps, wadd, mult);
    } else {
        constexpr int kT = 256;
        bw_rmsnorm_kernel<kT><<<static_cast<unsigned>(rows), kT, 0, bw::to_cuda_stream(s)>>>(
            x->data, bw::make_view(x),
            w ? w->data : nullptr, bw::make_view(w),
            y->data, bw::make_view(y),
            rows, n, eps, wadd, mult);
    }
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_rmsnorm_add(const RadArgs* a, RadStream s) {
    const RadTensor* x   = rad_arg_in(a, 0);
    const RadTensor* res = rad_arg_in(a, 1);
    const RadTensor* w   = rad_arg_in(a, 2);
    const RadTensor* y   = rad_arg_in(a, 3);
    const RadTensor* ro  = rad_arg_in(a, 4);
    if (!x || !res || !w || !y || !ro) return RAD_E_INVAL;
    if (!bw::is_float_dt(x->dtype) || !bw::is_float_dt(res->dtype) || !bw::is_float_dt(w->dtype) ||
        !bw::is_float_dt(y->dtype) || !bw::is_float_dt(ro->dtype))
        return RAD_E_DTYPE;
    const int64_t n = rad_args_geti_or(a, "n", rad_tensor_lastdim(y));
    const int64_t rows = bw::tensor_rows_for(y, n);
    if (n <= 0 || rows <= 0 || rad_tensor_numel(x) < rows * n ||
        rad_tensor_numel(res) < rows * n || rad_tensor_numel(ro) < rows * n ||
        rad_tensor_numel(w) < n)
        return RAD_E_SHAPE;
    const float eps  = static_cast<float>(rad_args_getf_or(a, "eps", 1e-6));
    const float wadd = static_cast<float>(rad_args_getf_or(a, "wadd", 0.0));
    if (!std::isfinite(eps) || eps < 0.0f || !std::isfinite(wadd)) return RAD_E_INVAL;
    bw::drain_stale_error("bw_rmsnorm_add");
    constexpr int kT = 256;
    bw_rmsnorm_add_kernel<kT><<<static_cast<unsigned>(rows), kT, 0, bw::to_cuda_stream(s)>>>(
        x->data, bw::make_view(x),
        res->data, bw::make_view(res),
        w->data, bw::make_view(w),
        y->data, bw::make_view(y),
        ro->data, bw::make_view(ro),
        rows, n, eps, wadd);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_layernorm(const RadArgs* a, RadStream s) {
    const RadTensor* x = rad_arg_in(a, 0);
    const RadTensor* w = rad_arg_in(a, 1);
    const RadTensor* b = rad_arg_in(a, 2);  /* optional */
    const RadTensor* y = rad_arg_in(a, 3);
    if (!x || !w || !y) return RAD_E_INVAL;
    if (!bw::is_float_dt(x->dtype) || !bw::is_float_dt(w->dtype) || !bw::is_float_dt(y->dtype) ||
        (b && !bw::is_float_dt(b->dtype)))
        return RAD_E_DTYPE;
    const int64_t n = rad_args_geti_or(a, "n", rad_tensor_lastdim(y));
    const int64_t rows = bw::tensor_rows_for(y, n);
    if (n <= 0 || rows <= 0 || rad_tensor_numel(x) < rows * n || rad_tensor_numel(w) < n)
        return RAD_E_SHAPE;
    if (b && rad_tensor_numel(b) < n) return RAD_E_SHAPE;
    const float eps = static_cast<float>(rad_args_getf_or(a, "eps", 1e-5));
    if (!std::isfinite(eps) || eps < 0.0f) return RAD_E_INVAL;
    bw::drain_stale_error("bw_layernorm");
    constexpr int kT = 256;
    bw_layernorm_kernel<kT><<<static_cast<unsigned>(rows), kT, 0, bw::to_cuda_stream(s)>>>(
        x->data, bw::make_view(x),
        w->data, bw::make_view(w),
        b ? b->data : nullptr, bw::make_view(b),
        y->data, bw::make_view(y),
        rows, n, eps);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_rmsnorm_p(const RadArgs* a, RadStream s) {
    const RadTensor* x = rad_arg_in(a, 0);
    const RadTensor* y = rad_arg_in(a, 1);
    if (!x || !y) return RAD_E_INVAL;
    if (!bw::is_float_dt(x->dtype) || !bw::is_float_dt(y->dtype)) return RAD_E_DTYPE;
    const int64_t n = rad_args_geti_or(a, "n", rad_tensor_lastdim(y));
    const int64_t rows = bw::tensor_rows_for(y, n);
    if (n <= 0 || rows <= 0 || rad_tensor_numel(x) < rows * n) return RAD_E_SHAPE;
    const float eps = static_cast<float>(rad_args_getf_or(a, "eps", 1e-6));
    if (!std::isfinite(eps) || eps < 0.0f) return RAD_E_INVAL;
    bw::drain_stale_error("bw_rmsnorm_p");
    if (n <= 256) {
        const unsigned grid = static_cast<unsigned>((rows * 32 + 127) / 128);
        bw_rmsnorm_warp_kernel<<<grid, 128, 0, bw::to_cuda_stream(s)>>>(
            x->data, bw::make_view(x),
            nullptr, bw::TensorView{},
            y->data, bw::make_view(y),
            rows, n, eps, 0.0f, 1.0f);
    } else {
        constexpr int kT = 256;
        bw_rmsnorm_kernel<kT><<<static_cast<unsigned>(rows), kT, 0, bw::to_cuda_stream(s)>>>(
            x->data, bw::make_view(x),
            nullptr, bw::TensorView{},
            y->data, bw::make_view(y),
            rows, n, eps, 0.0f, 1.0f);
    }
    return bw::check_cuda(cudaGetLastError());
}
