/* bw_elem.cu -- elementwise, gated activations, Ripple lerp_sigmoid, embed_lookup, and cast
 * CUDA kernels for NVIDIA Blackwell sm_120.
 */
#include "bw_common.cuh"

#include <cstring>

namespace {

__device__ __forceinline__ float bw_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float bw_silu(float x) {
    return x * bw_sigmoid(x);
}

/* Exact tanh-approx GELU matching libref/ref_elementwise.cpp. */
__device__ __forceinline__ float bw_gelu_tanh(float x) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kCoeff = 0.044715f;
    return 0.5f * x * (1.0f + tanhf(kSqrt2OverPi * (x + kCoeff * x * x * x)));
}

__global__ void bw_binary_kernel(const void* a, const void* b, void* y,
                                 int64_t rows, int64_t n,
                                 int64_t a_pitch, int64_t b_pitch, int64_t y_pitch,
                                 int a_bcast, int b_bcast,
                                 uint32_t dt, int is_mul, int has_div, float div_val) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t tot = rows * n;
    if (idx >= tot) return;
    const int64_t r = idx / n;
    const int64_t c = idx % n;
    const float av = bw::ld_dt(dt, a, (a_bcast ? 0 : r) * a_pitch + c);
    const float bv = bw::ld_dt(dt, b, (b_bcast ? 0 : r) * b_pitch + c);
    float out = is_mul ? (av * bv) : (av + bv);
    if (!is_mul && has_div) {
        out = bw::round_dt(dt, out) / div_val;
    }
    bw::st_dt(dt, y, r * y_pitch + c, out);
}

__global__ void bw_mul_weight_kernel(const void* x, const void* w, void* y,
                                     int64_t rows, int64_t n,
                                     int64_t x_pitch, int64_t y_pitch,
                                     uint32_t xdt, uint32_t wdt, uint32_t ydt, int is_scalar) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= rows * n) return;
    const int64_t r = idx / n;
    const int64_t c = idx % n;
    const float xv = bw::ld_dt(xdt, x, r * x_pitch + c);
    const float wv = bw::ld_dt(wdt, w, is_scalar ? 0 : c);
    bw::st_dt(ydt, y, r * y_pitch + c, xv * wv);
}

__global__ void bw_scale_rows_kernel(const void* x, const void* sc, const void* add_t, void* y,
                                     int64_t rows, int64_t n,
                                     int64_t x_pitch, int64_t add_pitch, int64_t y_pitch,
                                     uint32_t xdt, uint32_t sdt, uint32_t ydt, int use_sigmoid) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= rows * n) return;
    const int64_t r = idx / n;
    const int64_t c = idx % n;
    float s = bw::ld_dt(sdt, sc, r);
    if (use_sigmoid) s = bw_sigmoid(s);
    const float xv = bw::ld_dt(xdt, x, r * x_pitch + c);
    float prod = xv * s;
    if (add_t) {
        prod = bw::round_dt(ydt, prod) + bw::ld_dt(ydt, add_t, r * add_pitch + c);
    }
    bw::st_dt(ydt, y, r * y_pitch + c, prod);
}

__global__ void bw_gated_act_kernel(const void* gu, void* y,
                                    int64_t rows, int64_t n,
                                    int64_t gu_pitch, int64_t y_pitch,
                                    uint32_t dt, int mode, float limit) {
    /* mode 0: silu_mul, 1: swiglu_clamped, 2: gelu_mul */
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= rows * n) return;
    const int64_t r = idx / n;
    const int64_t c = idx % n;
    const int64_t gb = r * gu_pitch;
    float g = bw::ld_dt(dt, gu, gb + c);
    float u = bw::ld_dt(dt, gu, gb + n + c);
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
    bw::st_dt(dt, y, r * y_pitch + c, out);
}

__global__ void bw_lerp_sigmoid_kernel(const void* a, const void* b, const void* w, void* y,
                                       int64_t rows, int64_t n,
                                       int64_t a_pitch, int64_t b_pitch, int64_t y_pitch,
                                       uint32_t adt, uint32_t bdt, uint32_t wdt, uint32_t ydt) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= rows * n) return;
    const int64_t r = idx / n;
    const int64_t c = idx % n;
    const float blend = bw::round_dt(ydt, bw_sigmoid(bw::ld_dt(wdt, w, 0)));
    const float inv   = 1.0f - blend;
    const float av = bw::ld_dt(adt, a, r * a_pitch + c);
    const float bv = bw::ld_dt(bdt, b, r * b_pitch + c);
    const float v  = (blend < 0.5f) ? (av + blend * (bv - av)) : (bv - inv * (bv - av));
    bw::st_dt(ydt, y, r * y_pitch + c, v);
}

__global__ void bw_embed_lookup_kernel(const int32_t* toks, const void* wte, void* out,
                                       int64_t rows, int64_t ne, int64_t nv, int64_t voff,
                                       int64_t w_pitch, int64_t o_pitch,
                                       uint32_t wdt, uint32_t odt, float mult) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= rows * ne) return;
    const int64_t r = idx / ne;
    const int64_t c = idx % ne;
    const int64_t tid = static_cast<int64_t>(toks[r]) - voff;
    float v = 0.0f;
    if (tid >= 0 && tid < nv) {
        v = bw::ld_dt(wdt, wte, tid * w_pitch + c) * mult;
    }
    bw::st_dt(odt, out, r * o_pitch + c, v);
}

__global__ void bw_cast_kernel(const void* x, void* y,
                               int64_t rows, int64_t n, int64_t x_pitch, int64_t y_pitch,
                               uint32_t sdt, uint32_t ddt) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= rows * n) return;
    const int64_t r = idx / n;
    const int64_t c = idx % n;
    bw::st_dt(ddt, y, r * y_pitch + c, bw::ld_dt(sdt, x, r * x_pitch + c));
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
    const RadParam* dp = rad_param_find(a->p, a->n_p, "div");
    const int has_div = (!is_mul && dp && dp->kind == RAD_P_F64) ? 1 : 0;
    const float div_val = has_div ? static_cast<float>(dp->dval) : 1.0f;
    const int64_t tot = rows * n;
    const unsigned grid = static_cast<unsigned>((tot + 255) / 256);
    bw_binary_kernel<<<grid, 256, 0, bw::to_cuda_stream(s)>>>(
        ta->data, tb->data, ty->data, rows, n,
        bw::row_pitch(ta, n), bw::row_pitch(tb, n), bw::row_pitch(ty, n),
        a_bcast, b_bcast, ty->dtype, is_mul, has_div, div_val);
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
    if (n <= 0 || rows <= 0) return RAD_E_SHAPE;
    const int is_scalar = (rad_tensor_numel(w) == 1) ? 1 : 0;
    const unsigned grid = static_cast<unsigned>((rows * n + 255) / 256);
    bw_mul_weight_kernel<<<grid, 256, 0, bw::to_cuda_stream(s)>>>(
        x->data, w->data, y->data, rows, n,
        bw::row_pitch(x, n), bw::row_pitch(y, n),
        x->dtype, w->dtype, y->dtype, is_scalar);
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
    if (n <= 0 || rows <= 0) return RAD_E_SHAPE;
    const char* act = rad_args_gets_or(a, "act", "none");
    const int use_sigmoid = (std::strcmp(act, "sigmoid") == 0) ? 1 : 0;
    const unsigned grid = static_cast<unsigned>((rows * n + 255) / 256);
    bw_scale_rows_kernel<<<grid, 256, 0, bw::to_cuda_stream(s)>>>(
        x->data, sc->data, add ? add->data : nullptr, y->data, rows, n,
        bw::row_pitch(x, n), add ? bw::row_pitch(add, n) : 0, bw::row_pitch(y, n),
        x->dtype, sc->dtype, y->dtype, use_sigmoid);
    return bw::check_cuda(cudaGetLastError());
}

static int bw_launch_gated_act(const RadArgs* a, RadStream s, int mode) {
    const RadTensor* gu = rad_arg_in(a, 0);
    const RadTensor* y  = rad_arg_in(a, 1);
    if (!gu || !y) return RAD_E_INVAL;
    const int64_t n = rad_args_geti_or(a, "n", rad_tensor_lastdim(y));
    const int64_t rows = bw::tensor_rows_for(y, n);
    if (n <= 0 || rows <= 0) return RAD_E_SHAPE;
    const float limit = static_cast<float>(rad_args_getf_or(a, "limit", 7.0));
    const unsigned grid = static_cast<unsigned>((rows * n + 255) / 256);
    bw_gated_act_kernel<<<grid, 256, 0, bw::to_cuda_stream(s)>>>(
        gu->data, y->data, rows, n, bw::row_pitch(gu, 2 * n), bw::row_pitch(y, n),
        y->dtype, mode, limit);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_silu_mul(const RadArgs* a, RadStream s)       { return bw_launch_gated_act(a, s, 0); }
extern "C" int bw_rad_swiglu_clamped(const RadArgs* a, RadStream s) { return bw_launch_gated_act(a, s, 1); }
extern "C" int bw_rad_gelu_mul(const RadArgs* a, RadStream s)       { return bw_launch_gated_act(a, s, 2); }

extern "C" int bw_rad_lerp_sigmoid(const RadArgs* a, RadStream s) {
    const RadTensor* ta = rad_arg_in(a, 0);
    const RadTensor* tb = rad_arg_in(a, 1);
    const RadTensor* tw = rad_arg_in(a, 2);
    const RadTensor* ty = rad_arg_in(a, 3);
    if (!ta || !tb || !tw || !ty) return RAD_E_INVAL;
    const int64_t n = rad_args_geti_or(a, "n", rad_tensor_lastdim(ty));
    const int64_t rows = bw::tensor_rows_for(ty, n);
    if (n <= 0 || rows <= 0 || rad_tensor_numel(tw) != 1) return RAD_E_SHAPE;
    const unsigned grid = static_cast<unsigned>((rows * n + 255) / 256);
    bw_lerp_sigmoid_kernel<<<grid, 256, 0, bw::to_cuda_stream(s)>>>(
        ta->data, tb->data, tw->data, ty->data, rows, n,
        bw::row_pitch(ta, n), bw::row_pitch(tb, n), bw::row_pitch(ty, n),
        ta->dtype, tb->dtype, tw->dtype, ty->dtype);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_embed_lookup(const RadArgs* a, RadStream s) {
    const RadTensor* toks = rad_arg_in(a, 0);
    const RadTensor* wte  = rad_arg_in(a, 1);
    const RadTensor* out  = rad_arg_in(a, 2);
    if (!toks || !wte || !out) return RAD_E_INVAL;
    const int64_t ne   = rad_args_geti_or(a, "n_embd", rad_tensor_lastdim(out));
    const int64_t nv   = rad_args_geti_or(a, "n_vocab", wte->rank >= 2 ? wte->shape[0] : 0);
    const int64_t voff = rad_args_geti_or(a, "vocab_offset", 0);
    const int64_t rows = bw::tensor_rows_for(out, ne);
    if (ne <= 0 || nv <= 0 || rows <= 0) return RAD_E_SHAPE;
    const float wscale = static_cast<float>(rad_args_getf_or(a, "wscale", 1.0));
    const float mult   = static_cast<float>(rad_args_getf_or(a, "mult", 1.0)) * wscale;
    const unsigned grid = static_cast<unsigned>((rows * ne + 255) / 256);
    bw_embed_lookup_kernel<<<grid, 256, 0, bw::to_cuda_stream(s)>>>(
        static_cast<const int32_t*>(toks->data), wte->data, out->data,
        rows, ne, nv, voff, bw::row_pitch(wte, ne), bw::row_pitch(out, ne),
        wte->dtype, out->dtype, mult);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_cast(const RadArgs* a, RadStream s) {
    const RadTensor* x = rad_arg_in(a, 0);
    const RadTensor* y = rad_arg_in(a, 1);
    if (!x || !y) return RAD_E_INVAL;
    const int64_t n = rad_args_geti_or(a, "n", rad_tensor_lastdim(y));
    const int64_t rows = bw::tensor_rows_for(y, n);
    if (n <= 0 || rows <= 0) return RAD_E_SHAPE;
    const unsigned grid = static_cast<unsigned>((rows * n + 255) / 256);
    bw_cast_kernel<<<grid, 256, 0, bw::to_cuda_stream(s)>>>(
        x->data, y->data, rows, n, bw::row_pitch(x, n), bw::row_pitch(y, n), x->dtype, y->dtype);
    return bw::check_cuda(cudaGetLastError());
}
