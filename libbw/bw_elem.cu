/* bw_elem.cu -- elementwise, gated activations, act_mul, gather_rows, Ripple lerp_sigmoid,
 * embed_lookup, and cast CUDA kernels for NVIDIA Blackwell sm_120.
 *
 * Uses per-operand TensorView (exact libref rowoff/laststride/dtype) across every op.
 */
#include "bw_common.cuh"

#include <cmath>
#include <cstring>

namespace {

__device__ __forceinline__ float bw_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float bw_silu(float x) {
    return x * bw_sigmoid(x);
}

__device__ __forceinline__ float bw_gelu_exact(float x) {
    constexpr float kInvSqrt2 = 0.7071067811865475f;
    return 0.5f * x * (1.0f + erff(x * kInvSqrt2));
}

/* Exact tanh-approx GELU matching libref/ref_elementwise.cpp. */
__device__ __forceinline__ float bw_gelu_tanh(float x) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kCoeff = 0.044715f;
    return 0.5f * x * (1.0f + tanhf(kSqrt2OverPi * (x + kCoeff * x * x * x)));
}

__global__ void bw_binary_i32_kernel(const void* a, bw::TensorView av,
                                     const void* b, bw::TensorView bv,
                                     void* y, bw::TensorView yv,
                                     int64_t rows, int64_t n,
                                     int a_bcast, int b_bcast, int is_mul) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t tot = rows * n;
    if (idx >= tot) return;
    const int64_t r = idx / n;
    const int64_t c = idx % n;
    const int64_t ab = bw::rowoff(av, a_bcast ? 0 : r, n);
    const int64_t bb = bw::rowoff(bv, b_bcast ? 0 : r, n);
    const int64_t yb = bw::rowoff(yv, r, n);
    const uint32_t aval = static_cast<uint32_t>(bw::ld_int(av.dtype, a, ab + c * bw::laststride(av)));
    const uint32_t bval = static_cast<uint32_t>(bw::ld_int(bv.dtype, b, bb + c * bw::laststride(bv)));
    const int32_t out = static_cast<int32_t>(is_mul ? (aval * bval) : (aval + bval));
    bw::st_int(yv.dtype, y, yb + c * bw::laststride(yv), static_cast<int64_t>(out));
}

__global__ void bw_binary_kernel(const void* a, bw::TensorView av,
                                 const void* b, bw::TensorView bv,
                                 void* y, bw::TensorView yv,
                                 int64_t rows, int64_t n,
                                 int a_bcast, int b_bcast,
                                 int is_mul, int has_div, float div_val) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t tot = rows * n;
    if (idx >= tot) return;
    const int64_t r = idx / n;
    const int64_t c = idx % n;
    const int64_t ab = bw::rowoff(av, a_bcast ? 0 : r, n);
    const int64_t bb = bw::rowoff(bv, b_bcast ? 0 : r, n);
    const int64_t yb = bw::rowoff(yv, r, n);
    const float aval = bw::ld_dt(av.dtype, a, ab + c * bw::laststride(av));
    const float bval = bw::ld_dt(bv.dtype, b, bb + c * bw::laststride(bv));
    float out = is_mul ? (aval * bval) : (aval + bval);
    if (!is_mul && has_div) {
        out = bw::round_dt(yv.dtype, out) / div_val;
    }
    bw::st_dt(yv.dtype, y, yb + c * bw::laststride(yv), out);
}

__global__ void bw_mul_weight_kernel(const void* x, bw::TensorView xv,
                                     const void* w, bw::TensorView wv,
                                     void* y, bw::TensorView yv,
                                     int64_t rows, int64_t n, int is_scalar) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= rows * n) return;
    const int64_t r = idx / n;
    const int64_t c = idx % n;
    const int64_t xb = bw::rowoff(xv, r, n);
    const int64_t yb = bw::rowoff(yv, r, n);
    const float xval = bw::ld_dt(xv.dtype, x, xb + c * bw::laststride(xv));
    const float wval = bw::ld_dt(wv.dtype, w, is_scalar ? 0 : (c * bw::laststride(wv)));
    bw::st_dt(yv.dtype, y, yb + c * bw::laststride(yv), xval * wval);
}

__global__ void bw_scale_rows_kernel(const void* x, bw::TensorView xv,
                                     const void* sc, bw::TensorView sv,
                                     const void* add_t, bw::TensorView adv,
                                     void* y, bw::TensorView yv,
                                     int64_t rows, int64_t n, int use_sigmoid) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= rows * n) return;
    const int64_t r = idx / n;
    const int64_t c = idx % n;
    float s = bw::ld_dt(sv.dtype, sc, bw::offlin(sv, r));
    if (use_sigmoid) s = bw_sigmoid(s);
    const int64_t xb = bw::rowoff(xv, r, n);
    const int64_t yb = bw::rowoff(yv, r, n);
    const float xval = bw::ld_dt(xv.dtype, x, xb + c * bw::laststride(xv));
    float prod = xval * s;
    if (add_t) {
        const int64_t adb = bw::rowoff(adv, r, n);
        prod = bw::round_dt(yv.dtype, prod)
             + bw::ld_dt(adv.dtype, add_t, adb + c * bw::laststride(adv));
    }
    bw::st_dt(yv.dtype, y, yb + c * bw::laststride(yv), prod);
}

__global__ void bw_gated_act_kernel(const void* gu, bw::TensorView guv,
                                    void* y, bw::TensorView yv,
                                    int64_t rows, int64_t n,
                                    int mode, float limit) {
    /* mode 0: silu_mul, 1: swiglu_clamped, 2: gelu_mul */
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= rows * n) return;
    const int64_t r = idx / n;
    const int64_t c = idx % n;
    const int64_t gb = bw::rowoff(guv, r, 2 * n);
    const int64_t gs = bw::laststride(guv);
    float g = bw::ld_dt(guv.dtype, gu, gb + c * gs);
    float u = bw::ld_dt(guv.dtype, gu, gb + (n + c) * gs);
    float out = 0.0f;
    if (mode == 0) {
        out = bw_silu(g) * u;
    } else if (mode == 1) {
        if (g > limit) g = limit;
        if (u > limit) u = limit;
        if (u < -limit) u = -limit;
        out = bw_silu(g) * u;
    } else {
        out = bw_gelu_tanh(g) * u;
    }
    const int64_t yb = bw::rowoff(yv, r, n);
    bw::st_dt(yv.dtype, y, yb + c * bw::laststride(yv), out);
}

__global__ void bw_act_mul_kernel(const void* a, bw::TensorView av,
                                  const void* b, bw::TensorView bv,
                                  void* y, bw::TensorView yv,
                                  int64_t rows, int64_t n, int act) {
    /* act: 0=silu, 1=gelu, 2=gelu_tanh, 3=sigmoid, 4=quick_gelu, 5=relu */
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= rows * n) return;
    const int64_t r = idx / n;
    const int64_t c = idx % n;
    const int64_t ab = bw::rowoff(av, r, n);
    const int64_t bb = bw::rowoff(bv, r, n);
    const int64_t yb = bw::rowoff(yv, r, n);
    const float g = bw::ld_dt(av.dtype, a, ab + c * bw::laststride(av));
    float v = 0.0f;
    if (act == 0)      v = bw_silu(g);
    else if (act == 1) v = bw_gelu_exact(g);
    else if (act == 2) v = bw_gelu_tanh(g);
    else if (act == 3) v = bw_sigmoid(g);
    else if (act == 5) v = (g > 0.0f) ? g : 0.0f;
    else               v = bw_sigmoid(bw::round_dt(yv.dtype, g * bw::round_dt(RAD_BF16, 1.702f)));
    const float bv_val = bw::ld_dt(bv.dtype, b, bb + c * bw::laststride(bv));
    bw::st_dt(yv.dtype, y, yb + c * bw::laststride(yv), bw::round_dt(yv.dtype, v) * bv_val);
}

__global__ void bw_lerp_sigmoid_kernel(const void* a, bw::TensorView av,
                                       const void* b, bw::TensorView bv,
                                       const void* w, bw::TensorView wv,
                                       void* y, bw::TensorView yv,
                                       int64_t rows, int64_t n) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= rows * n) return;
    const int64_t r = idx / n;
    const int64_t c = idx % n;
    const float blend = bw::round_dt(yv.dtype, bw_sigmoid(bw::ld_dt(wv.dtype, w, 0)));
    const float inv   = 1.0f - blend;
    const int64_t ab = bw::rowoff(av, r, n);
    const int64_t bb = bw::rowoff(bv, r, n);
    const int64_t yb = bw::rowoff(yv, r, n);
    const float aval = bw::ld_dt(av.dtype, a, ab + c * bw::laststride(av));
    const float bval = bw::ld_dt(bv.dtype, b, bb + c * bw::laststride(bv));
    const float v    = (blend < 0.5f) ? (aval + blend * (bval - aval)) : (bval - inv * (bval - aval));
    bw::st_dt(yv.dtype, y, yb + c * bw::laststride(yv), v);
}

__global__ void bw_embed_lookup_kernel(const void* toks, bw::TensorView tv,
                                       const void* wte, bw::TensorView wv,
                                       void* out, bw::TensorView ov,
                                       int64_t rows, int64_t ne, int64_t nv, int64_t voff,
                                       float mult) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= rows * ne) return;
    const int64_t r = idx / ne;
    const int64_t c = idx % ne;
    const int64_t tid = bw::ld_int(tv.dtype, toks, bw::offlin(tv, r)) - voff;
    float v = 0.0f;
    if (tid >= 0 && tid < nv) {
        const int64_t wb = bw::rowoff(wv, tid, ne);
        v = bw::ld_dt(wv.dtype, wte, wb + c * bw::laststride(wv)) * mult;
    }
    const int64_t ob = bw::rowoff(ov, r, ne);
    bw::st_dt(ov.dtype, out, ob + c * bw::laststride(ov), v);
}

__global__ void bw_gather_rows_kernel(const void* x, bw::TensorView xv,
                                      const void* idx_t, bw::TensorView iv,
                                      void* y, bw::TensorView yv,
                                      int64_t rows, int64_t src_rows, int64_t n) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= rows * n) return;
    const int64_t m = idx / n;
    const int64_t c = idx % n;
    const int64_t src_r = bw::ld_int(iv.dtype, idx_t, bw::offlin(iv, m));
    const int64_t yb = bw::rowoff(yv, m, n);
    float v = 0.0f;
    if (src_r >= 0 && src_r < src_rows) {
        const int64_t xb = bw::rowoff(xv, src_r, n);
        v = bw::ld_dt(xv.dtype, x, xb + c * bw::laststride(xv));
    }
    bw::st_dt(yv.dtype, y, yb + c * bw::laststride(yv), v);
}

__global__ void bw_cast_kernel(const void* x, bw::TensorView xv,
                               void* y, bw::TensorView yv,
                               int64_t rows, int64_t n) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= rows * n) return;
    const int64_t r = idx / n;
    const int64_t c = idx % n;
    const int64_t xb = bw::rowoff(xv, r, n);
    const int64_t yb = bw::rowoff(yv, r, n);
    const int64_t xo = xb + c * bw::laststride(xv);
    const int64_t yo = yb + c * bw::laststride(yv);
    if (xv.dtype == RAD_I32 && yv.dtype == RAD_I32) {
        static_cast<int32_t*>(y)[yo] = static_cast<const int32_t*>(x)[xo];
        return;
    }
    bw::st_dt(yv.dtype, y, yo, bw::ld_dt(xv.dtype, x, xo));
}

__global__ void bw_fill_kernel(void* y, bw::TensorView yv, int64_t rows, int64_t n, float val) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= rows * n) return;
    const int64_t r  = idx / n;
    const int64_t c  = idx % n;
    const int64_t yb = bw::rowoff(yv, r, n);
    bw::st_dt(yv.dtype, y, yb + c * bw::laststride(yv), val);
}

__global__ void bw_unary_act_kernel(const void* x, bw::TensorView xv,
                                    void* y, bw::TensorView yv,
                                    int64_t nel, int which, float cap) {
    /* which: 0=gelu_exact, 1=silu, 2=sigmoid, 3=gelu_tanh, 4=logit_softcap */
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= nel) return;
    const float v = bw::ld_dt(xv.dtype, x, bw::offlin(xv, i));
    float o = v;
    if (which == 0)      o = bw_gelu_exact(v);
    else if (which == 1) o = bw_silu(v);
    else if (which == 2) o = bw_sigmoid(v);
    else if (which == 3) o = bw_gelu_tanh(v);
    else                 o = cap * tanhf(v / cap);
    bw::st_dt(yv.dtype, y, bw::offlin(yv, i), o);
}

__global__ void bw_scale_scalar_kernel(const void* x, bw::TensorView xv,
                                       const void* s, bw::TensorView sv,
                                       void* y, bw::TensorView yv, int64_t nel) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= nel) return;
    const float sc = bw::ld_dt(sv.dtype, s, 0);
    bw::st_dt(yv.dtype, y, bw::offlin(yv, i), bw::ld_dt(xv.dtype, x, bw::offlin(xv, i)) * sc);
}

__global__ void bw_clamp_kernel(const void* x, bw::TensorView xv,
                                const void* lo_t, bw::TensorView lov,
                                const void* hi_t, bw::TensorView hiv,
                                void* y, bw::TensorView yv,
                                int64_t rows, int64_t n) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= rows * n) return;
    const int64_t r = idx / n;
    const int64_t c = idx % n;
    const float lo = bw::ld_dt(lov.dtype, lo_t, 0);
    const float hi = bw::ld_dt(hiv.dtype, hi_t, 0);
    float v = bw::ld_dt(xv.dtype, x, bw::rowoff(xv, r, n) + c * bw::laststride(xv));
    if (v < lo) v = lo;
    if (v > hi) v = hi;
    bw::st_dt(yv.dtype, y, bw::rowoff(yv, r, n) + c * bw::laststride(yv), v);
}

__global__ void bw_scatter_rows_kernel(const void* v, bw::TensorView vv,
                                       const void* idx_t, bw::TensorView iv,
                                       void* x, bw::TensorView xv,
                                       int64_t M, int64_t dst_rows, int64_t n) {
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= M * n) return;
    const int64_t m = tid / n;
    const int64_t c = tid % n;
    const int64_t r = bw::ld_int(iv.dtype, idx_t, bw::offlin(iv, m));
    if (r < 0 || r >= dst_rows) return;
    const float val = bw::ld_dt(vv.dtype, v, bw::rowoff(vv, m, n) + c * bw::laststride(vv));
    bw::st_dt(xv.dtype, x, bw::rowoff(xv, r, n) + c * bw::laststride(xv), val);
}

}  /* namespace */

static int bw_launch_binary(const RadArgs* a, RadStream s, int is_mul) {
    const RadTensor* ta = rad_arg_in(a, 0);
    const RadTensor* tb = rad_arg_in(a, 1);
    const RadTensor* ty = rad_arg_in(a, 2);
    if (!ta || !tb || !ty) return RAD_E_INVAL;
    const int64_t n = rad_args_geti_or(a, "n", rad_tensor_lastdim(ty));
    const int64_t rows = bw::tensor_rows_for(ty, n);
    if (n <= 0 || rows <= 0) return RAD_E_SHAPE;
    const int a_bcast = (rad_tensor_numel(ta) == n && rows > 1) ? 1 : 0;
    const int b_bcast = (rad_tensor_numel(tb) == n && rows > 1) ? 1 : 0;
    if ((!a_bcast && rad_tensor_numel(ta) < rows * n) ||
        (!b_bcast && rad_tensor_numel(tb) < rows * n))
        return RAD_E_SHAPE;
    const RadParam* dp = rad_param_find(a->p, a->n_p, "div");
    const int has_div = (!is_mul && dp && dp->kind == RAD_P_F64) ? 1 : 0;
    const float div_val = has_div ? static_cast<float>(dp->dval) : 1.0f;
    if (has_div && (!std::isfinite(div_val) || div_val == 0.0f)) return RAD_E_INVAL;
    bw::drain_stale_error(is_mul ? "bw_mul" : "bw_add");
    const int64_t tot = rows * n;
    const int64_t grid64 = (tot + 255) / 256;
    if (!bw::grid_fits_1d(grid64)) return RAD_E_SHAPE;
    const unsigned grid = static_cast<unsigned>(grid64);
    if (!has_div && ta->dtype == RAD_I32 && tb->dtype == RAD_I32 && ty->dtype == RAD_I32) {
        bw_binary_i32_kernel<<<grid, 256, 0, bw::to_cuda_stream(s)>>>(
            ta->data, bw::make_view(ta), tb->data, bw::make_view(tb), ty->data, bw::make_view(ty),
            rows, n, a_bcast, b_bcast, is_mul);
    } else {
        bw_binary_kernel<<<grid, 256, 0, bw::to_cuda_stream(s)>>>(
            ta->data, bw::make_view(ta), tb->data, bw::make_view(tb), ty->data, bw::make_view(ty),
            rows, n, a_bcast, b_bcast, is_mul, has_div, div_val);
    }
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_add(const RadArgs* a, RadStream s) { return bw_launch_binary(a, s, 0); }
extern "C" int bw_rad_mul(const RadArgs* a, RadStream s) { return bw_launch_binary(a, s, 1); }

extern "C" int bw_rad_mul_weight(const RadArgs* a, RadStream s) {
    const RadTensor* x = rad_arg_in(a, 0);
    const RadTensor* w = rad_arg_in(a, 1);
    const RadTensor* y = rad_arg_in(a, 2);
    if (!x || !w || !y) return RAD_E_INVAL;
    const int64_t n = rad_args_geti_or(a, "n", rad_tensor_lastdim(y));
    const int64_t rows = bw::tensor_rows_for(y, n);
    if (n <= 0 || rows <= 0 || rad_tensor_numel(x) < rows * n) return RAD_E_SHAPE;
    const int is_scalar = (rad_tensor_numel(w) == 1) ? 1 : 0;
    if (!is_scalar && rad_tensor_numel(w) != n) return RAD_E_SHAPE;
    bw::drain_stale_error("bw_mul_weight");
    const unsigned grid = static_cast<unsigned>((rows * n + 255) / 256);
    bw_mul_weight_kernel<<<grid, 256, 0, bw::to_cuda_stream(s)>>>(
        x->data, bw::make_view(x), w->data, bw::make_view(w), y->data, bw::make_view(y),
        rows, n, is_scalar);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_scale_rows(const RadArgs* a, RadStream s) {
    const RadTensor* x   = rad_arg_in(a, 0);
    const RadTensor* sc  = rad_arg_in(a, 1);
    const RadTensor* add = rad_arg_in(a, 2);  /* optional */
    const RadTensor* y   = rad_arg_in(a, 3);
    if (!x || !sc || !y) return RAD_E_INVAL;
    const int64_t n = rad_args_geti_or(a, "n", rad_tensor_lastdim(y));
    const int64_t rows = bw::tensor_rows_for(y, n);
    if (n <= 0 || rows <= 0 || rad_tensor_numel(x) < rows * n || rad_tensor_numel(sc) < rows)
        return RAD_E_SHAPE;
    if (add && rad_tensor_numel(add) < rows * n) return RAD_E_SHAPE;
    const char* act = rad_args_gets_or(a, "act", "none");
    int use_sigmoid = 0;
    if (std::strcmp(act, "sigmoid") == 0)      use_sigmoid = 1;
    else if (std::strcmp(act, "none") == 0)    use_sigmoid = 0;
    else                                       return RAD_E_INVAL;
    bw::drain_stale_error("bw_scale_rows");
    const unsigned grid = static_cast<unsigned>((rows * n + 255) / 256);
    bw_scale_rows_kernel<<<grid, 256, 0, bw::to_cuda_stream(s)>>>(
        x->data, bw::make_view(x), sc->data, bw::make_view(sc),
        add ? add->data : nullptr, bw::make_view(add),
        y->data, bw::make_view(y), rows, n, use_sigmoid);
    return bw::check_cuda(cudaGetLastError());
}

static int bw_launch_gated_act(const RadArgs* a, RadStream s, int mode) {
    const RadTensor* gu = rad_arg_in(a, 0);
    const RadTensor* y  = rad_arg_in(a, 1);
    if (!gu || !y) return RAD_E_INVAL;
    const int64_t n = rad_args_geti_or(a, "n", rad_tensor_lastdim(y));
    const int64_t rows = bw::tensor_rows_for(y, n);
    if (n <= 0 || rows <= 0 || rad_tensor_numel(gu) < rows * 2 * n) return RAD_E_SHAPE;
    const float limit = static_cast<float>(rad_args_getf_or(a, "limit", 7.0));
    if (mode == 1 && (!std::isfinite(limit) || limit <= 0.0f)) return RAD_E_INVAL;
    bw::drain_stale_error("bw_gated_act");
    const unsigned grid = static_cast<unsigned>((rows * n + 255) / 256);
    bw_gated_act_kernel<<<grid, 256, 0, bw::to_cuda_stream(s)>>>(
        gu->data, bw::make_view(gu), y->data, bw::make_view(y), rows, n, mode, limit);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_silu_mul(const RadArgs* a, RadStream s)       { return bw_launch_gated_act(a, s, 0); }
extern "C" int bw_rad_swiglu_clamped(const RadArgs* a, RadStream s) { return bw_launch_gated_act(a, s, 1); }
extern "C" int bw_rad_gelu_mul(const RadArgs* a, RadStream s)       { return bw_launch_gated_act(a, s, 2); }

extern "C" int bw_rad_act_mul(const RadArgs* a, RadStream s) {
    const RadTensor* ta = rad_arg_in(a, 0);
    const RadTensor* tb = rad_arg_in(a, 1);
    const RadTensor* ty = rad_arg_in(a, 2);
    if (!ta || !tb || !ty) return RAD_E_INVAL;
    const int64_t n = rad_args_geti_or(a, "n", rad_tensor_lastdim(ty));
    const int64_t rows = bw::tensor_rows_for(ty, n);
    if (n <= 0 || rows <= 0 || rad_tensor_numel(ta) < rows * n || rad_tensor_numel(tb) < rows * n)
        return RAD_E_SHAPE;
    const char* act_s = rad_args_gets_or(a, "act", "");
    int act = -1;
    if (std::strcmp(act_s, "silu") == 0)            act = 0;
    else if (std::strcmp(act_s, "gelu") == 0)       act = 1;
    else if (std::strcmp(act_s, "gelu_tanh") == 0)  act = 2;
    else if (std::strcmp(act_s, "sigmoid") == 0)    act = 3;
    else if (std::strcmp(act_s, "quick_gelu") == 0) act = 4;
    else if (std::strcmp(act_s, "relu") == 0)       act = 5;
    if (act < 0) return RAD_E_INVAL;
    bw::drain_stale_error("bw_act_mul");
    const unsigned grid = static_cast<unsigned>((rows * n + 255) / 256);
    bw_act_mul_kernel<<<grid, 256, 0, bw::to_cuda_stream(s)>>>(
        ta->data, bw::make_view(ta), tb->data, bw::make_view(tb), ty->data, bw::make_view(ty),
        rows, n, act);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_lerp_sigmoid(const RadArgs* a, RadStream s) {
    const RadTensor* ta = rad_arg_in(a, 0);
    const RadTensor* tb = rad_arg_in(a, 1);
    const RadTensor* tw = rad_arg_in(a, 2);
    const RadTensor* ty = rad_arg_in(a, 3);
    if (!ta || !tb || !tw || !ty) return RAD_E_INVAL;
    const int64_t n = rad_args_geti_or(a, "n", rad_tensor_lastdim(ty));
    const int64_t rows = bw::tensor_rows_for(ty, n);
    if (n <= 0 || rows <= 0 || rad_tensor_numel(tw) != 1 ||
        rad_tensor_numel(ta) < rows * n || rad_tensor_numel(tb) < rows * n)
        return RAD_E_SHAPE;
    bw::drain_stale_error("bw_lerp_sigmoid");
    const unsigned grid = static_cast<unsigned>((rows * n + 255) / 256);
    bw_lerp_sigmoid_kernel<<<grid, 256, 0, bw::to_cuda_stream(s)>>>(
        ta->data, bw::make_view(ta), tb->data, bw::make_view(tb),
        tw->data, bw::make_view(tw), ty->data, bw::make_view(ty), rows, n);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_embed_lookup(const RadArgs* a, RadStream s) {
    const RadTensor* toks = rad_arg_in(a, 0);
    const RadTensor* wte  = rad_arg_in(a, 1);
    const RadTensor* out  = rad_arg_in(a, 2);
    if (!toks || !wte || !out) return RAD_E_INVAL;
    if (!bw::is_int_or_mask_dt(toks->dtype) || !bw::is_float_dt(wte->dtype) || !bw::is_float_dt(out->dtype))
        return RAD_E_DTYPE;
    const int64_t ne   = rad_args_geti_or(a, "n_embd", rad_tensor_lastdim(out));
    const int64_t nv   = rad_args_geti_or(a, "n_vocab", wte->rank >= 2 ? wte->shape[0] : 0);
    const int64_t voff = rad_args_geti_or(a, "vocab_offset", 0);
    const int64_t rows = bw::tensor_rows_for(out, ne);
    if (ne <= 0 || nv <= 0 || voff < 0 || rows <= 0 ||
        rad_tensor_numel(toks) < rows || rad_tensor_numel(wte) < nv * ne)
        return RAD_E_SHAPE;
    /* NOTE: wscale is strictly layout/quantizer metadata; embed_lookup multiplies ONLY by mult,
     * matching libref/ref_gemm.cpp:592-595 and libr4d/r4d_rows.cpp:2558-2563. */
    const float mult = static_cast<float>(rad_args_getf_or(a, "mult", 1.0));
    if (!std::isfinite(mult)) return RAD_E_INVAL;
    bw::drain_stale_error("bw_embed_lookup");
    const unsigned grid = static_cast<unsigned>((rows * ne + 255) / 256);
    bw_embed_lookup_kernel<<<grid, 256, 0, bw::to_cuda_stream(s)>>>(
        toks->data, bw::make_view(toks), wte->data, bw::make_view(wte),
        out->data, bw::make_view(out), rows, ne, nv, voff, mult);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_gather_rows(const RadArgs* a, RadStream s) {
    const RadTensor* x   = rad_arg_in(a, 0);
    const RadTensor* idx = rad_arg_in(a, 1);
    const RadTensor* y   = rad_arg_in(a, 2);
    if (!x || !idx || !y) return RAD_E_INVAL;
    const int64_t n        = rad_args_geti_or(a, "n", rad_tensor_lastdim(y));
    const int64_t rows     = bw::tensor_rows_for(y, n);
    const int64_t src_rows = bw::tensor_rows_for(x, n);
    if (n <= 0 || rows <= 0 || src_rows <= 0 || rad_tensor_numel(idx) < rows) return RAD_E_SHAPE;
    bw::drain_stale_error("bw_gather_rows");
    const unsigned grid = static_cast<unsigned>((rows * n + 255) / 256);
    bw_gather_rows_kernel<<<grid, 256, 0, bw::to_cuda_stream(s)>>>(
        x->data, bw::make_view(x), idx->data, bw::make_view(idx), y->data, bw::make_view(y),
        rows, src_rows, n);
    return bw::check_cuda(cudaGetLastError());
}

static inline bool bw_cast_fill_dt_ok(uint32_t dt) {
    return dt == RAD_BF16 || dt == RAD_F16 || dt == RAD_F32 || dt == RAD_F8E4M3 || dt == RAD_I32;
}

extern "C" int bw_rad_cast(const RadArgs* a, RadStream s) {
    const RadTensor* x = rad_arg_in(a, 0);
    const RadTensor* y = rad_arg_in(a, 1);
    if (!x || !y) return RAD_E_INVAL;
    if (!bw_cast_fill_dt_ok(x->dtype) || !bw_cast_fill_dt_ok(y->dtype)) return RAD_E_DTYPE;
    const int64_t n = rad_args_geti_or(a, "n", rad_tensor_lastdim(y));
    const int64_t rows = bw::tensor_rows_for(y, n);
    if (n <= 0 || rows <= 0 || rad_tensor_numel(x) < rows * n) return RAD_E_SHAPE;
    bw::drain_stale_error("bw_cast");
    const unsigned grid = static_cast<unsigned>((rows * n + 255) / 256);
    bw_cast_kernel<<<grid, 256, 0, bw::to_cuda_stream(s)>>>(
        x->data, bw::make_view(x), y->data, bw::make_view(y), rows, n);
    return bw::check_cuda(cudaGetLastError());
}

__global__ void bw_fill_vec16_kernel(uint4* __restrict__ y, int64_t n_vec, uint4 pat) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n_vec) y[i] = pat;
}

extern "C" int bw_rad_fill(const RadArgs* a, RadStream s) {
    const RadTensor* y = rad_arg_in(a, 0);
    if (!y) return RAD_E_INVAL;
    if (!bw_cast_fill_dt_ok(y->dtype)) return RAD_E_DTYPE;
    const int64_t n    = rad_args_geti_or(a, "n", rad_tensor_lastdim(y));
    const int64_t rows = bw::tensor_rows_for(y, n);
    if (n <= 0 || rows <= 0) return RAD_E_SHAPE;
    const float val = static_cast<float>(rad_args_getf_or(a, "value", 0.0));
    bw::drain_stale_error("bw_fill");
    const int64_t total = rows * n;
    cudaStream_t cs = bw::to_cuda_stream(s);
    if (bw::is_contig_tensor(y) && bw::is_aligned16(y->data)) {
        const size_t esz = (y->dtype == RAD_BF16 || y->dtype == RAD_F16) ? 2u
                         : (y->dtype == RAD_F32  || y->dtype == RAD_I32) ? 4u : 0u;
        if (esz > 0 && ((static_cast<size_t>(total) * esz) & 15u) == 0u) {
            uint32_t w = 0u;
            if (y->dtype == RAD_BF16) {
                const uint16_t h = rad_f32_to_bf16(val);
                w = static_cast<uint32_t>(h) | (static_cast<uint32_t>(h) << 16);
            } else if (y->dtype == RAD_F16) {
                const uint16_t h = rad_f32_to_f16(val);
                w = static_cast<uint32_t>(h) | (static_cast<uint32_t>(h) << 16);
            } else if (y->dtype == RAD_F32) {
                std::memcpy(&w, &val, 4);
            } else if (y->dtype == RAD_I32) {
                int32_t iv = 0;
                if (!std::isnan(val)) {
                    const float r = std::nearbyintf(val);
                    if (r >= 2147483648.0f)       iv = 2147483647;
                    else if (r <= -2147483648.0f) iv = -2147483647 - 1;
                    else                          iv = static_cast<int32_t>(r);
                }
                std::memcpy(&w, &iv, 4);
            }
            const int64_t n_vec = static_cast<int64_t>((static_cast<size_t>(total) * esz) >> 4);
            const unsigned grid = static_cast<unsigned>((n_vec + 255) / 256);
            bw_fill_vec16_kernel<<<grid, 256, 0, cs>>>(
                static_cast<uint4*>(y->data), n_vec, make_uint4(w, w, w, w));
            return bw::check_cuda(cudaGetLastError());
        }
    }
    const unsigned grid = static_cast<unsigned>((total + 255) / 256);
    bw_fill_kernel<<<grid, 256, 0, cs>>>(
        y->data, bw::make_view(y), rows, n, val);
    return bw::check_cuda(cudaGetLastError());
}

static int bw_launch_unary(const RadArgs* a, RadStream s, int which, float cap, const char* tag) {
    const RadTensor* x = rad_arg_in(a, 0);
    const RadTensor* y = rad_arg_in(a, 1);
    if (!x || !y) return RAD_E_INVAL;
    if (!bw::is_float_dt(x->dtype) || !bw::is_float_dt(y->dtype)) return RAD_E_DTYPE;
    const int64_t nel = rad_tensor_numel(y);
    if (nel <= 0 || rad_tensor_numel(x) < nel) return RAD_E_SHAPE;
    bw::drain_stale_error(tag);
    const unsigned grid = static_cast<unsigned>((nel + 255) / 256);
    bw_unary_act_kernel<<<grid, 256, 0, bw::to_cuda_stream(s)>>>(
        x->data, bw::make_view(x), y->data, bw::make_view(y), nel, which, cap);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_gelu(const RadArgs* a, RadStream s)      { return bw_launch_unary(a, s, 0, 1.0f, "bw_gelu"); }
extern "C" int bw_rad_silu(const RadArgs* a, RadStream s)      { return bw_launch_unary(a, s, 1, 1.0f, "bw_silu"); }
extern "C" int bw_rad_sigmoid(const RadArgs* a, RadStream s)   { return bw_launch_unary(a, s, 2, 1.0f, "bw_sigmoid"); }
extern "C" int bw_rad_gelu_tanh(const RadArgs* a, RadStream s) { return bw_launch_unary(a, s, 3, 1.0f, "bw_gelu_tanh"); }

extern "C" int bw_rad_logit_softcap(const RadArgs* a, RadStream s) {
    const float cap = static_cast<float>(rad_args_getf_or(a, "cap", 30.0));
    if (!(cap > 0.0f) || !std::isfinite(cap)) return RAD_E_INVAL;
    return bw_launch_unary(a, s, 4, cap, "bw_logit_softcap");
}

extern "C" int bw_rad_scale(const RadArgs* a, RadStream s) {
    const RadTensor* x  = rad_arg_in(a, 0);
    const RadTensor* sc = rad_arg_in(a, 1);
    const RadTensor* y  = rad_arg_in(a, 2);
    if (!x || !sc || !y) return RAD_E_INVAL;
    if (!bw::is_float_dt(x->dtype) || !bw::is_float_dt(sc->dtype) || !bw::is_float_dt(y->dtype))
        return RAD_E_DTYPE;
    const int64_t nel = rad_tensor_numel(y);
    if (nel <= 0 || rad_tensor_numel(x) < nel || rad_tensor_numel(sc) < 1) return RAD_E_SHAPE;
    bw::drain_stale_error("bw_scale");
    const unsigned grid = static_cast<unsigned>((nel + 255) / 256);
    bw_scale_scalar_kernel<<<grid, 256, 0, bw::to_cuda_stream(s)>>>(
        x->data, bw::make_view(x), sc->data, bw::make_view(sc), y->data, bw::make_view(y), nel);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_clamp(const RadArgs* a, RadStream s) {
    const RadTensor* x  = rad_arg_in(a, 0);
    const RadTensor* lo = rad_arg_in(a, 1);
    const RadTensor* hi = rad_arg_in(a, 2);
    const RadTensor* y  = rad_arg_in(a, 3);
    if (!x || !lo || !hi || !y) return RAD_E_INVAL;
    if (!bw::is_float_dt(x->dtype) || !bw::is_float_dt(lo->dtype) ||
        !bw::is_float_dt(hi->dtype) || !bw::is_float_dt(y->dtype))
        return RAD_E_DTYPE;
    const int64_t n    = rad_args_geti_or(a, "n", rad_tensor_numel(y));
    const int64_t rows = bw::tensor_rows_for(y, n);
    if (n <= 0 || rows <= 0 || rad_tensor_numel(x) < rows * n ||
        rad_tensor_numel(lo) < 1 || rad_tensor_numel(hi) < 1)
        return RAD_E_SHAPE;
    bw::drain_stale_error("bw_clamp");
    const unsigned grid = static_cast<unsigned>((rows * n + 255) / 256);
    bw_clamp_kernel<<<grid, 256, 0, bw::to_cuda_stream(s)>>>(
        x->data, bw::make_view(x), lo->data, bw::make_view(lo),
        hi->data, bw::make_view(hi), y->data, bw::make_view(y), rows, n);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_scatter_rows(const RadArgs* a, RadStream s) {
    const RadTensor* v   = rad_arg_in(a, 0);
    const RadTensor* idx = rad_arg_in(a, 1);
    const RadTensor* x   = rad_arg_in(a, 2);
    if (!v || !idx || !x) return RAD_E_INVAL;
    if (!bw::is_float_dt(v->dtype) || !bw::is_float_dt(x->dtype)) return RAD_E_DTYPE;
    const int64_t n = rad_args_geti_or(a, "n", rad_tensor_lastdim(v));
    if (n <= 0) return RAD_E_SHAPE;
    const int64_t M        = bw::tensor_rows_for(v, n);
    const int64_t dst_rows = bw::tensor_rows_for(x, n);
    if (M <= 0 || dst_rows <= 0 || rad_tensor_numel(idx) < M) return RAD_E_SHAPE;
    bw::drain_stale_error("bw_scatter_rows");
    const unsigned grid = static_cast<unsigned>((M * n + 255) / 256);
    bw_scatter_rows_kernel<<<grid, 256, 0, bw::to_cuda_stream(s)>>>(
        v->data, bw::make_view(v), idx->data, bw::make_view(idx),
        x->data, bw::make_view(x), M, dst_rows, n);
    return bw::check_cuda(cudaGetLastError());
}
