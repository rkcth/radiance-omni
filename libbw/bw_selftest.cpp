/* bw_selftest.cpp -- comprehensive live Blackwell (sm_120) parity harness comparing
 * libbw.so directly against libref.so on every registered kernel and adversarial edge case.
 *
 * Works cleanly on BOTH:
 *   - NVIDIA RTX PRO 6000 (96 GB, GB202, sm_120)
 *   - NVIDIA RTX 5070 Ti  (16 GB GDDR7, GB203, sm_120)
 *
 * Usage:
 *   bw_selftest [--require-gpu] <path/to/libbw.so> <path/to/libref.so>
 *   bw_selftest --catalogue-only <path/to/libbw.so>
 */
#include "rad_abi.h"
#include "rad_plugin.h"
#include "rad_sample.h"

#include <cuda_runtime.h>
#include <dlfcn.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <set>
#include <string>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;
std::set<std::string> g_tested_ops;

void fail_msg(const char* name, const char* reason) {
    ++g_fail;
    std::printf("  FAIL  %-36s %s\n", name, reason);
}

void report(const char* name, const char* op_tag, bool ok, double err, double tol) {
    if (op_tag && *op_tag) g_tested_ops.insert(op_tag);
    if (ok) {
        ++g_pass;
        std::printf("  PASS  %-36s max_err=%.3e (tol=%.1e)\n", name, err, tol);
    } else {
        ++g_fail;
        std::printf("  FAIL  %-36s max_err=%.3e (tol=%.1e)\n", name, err, tol);
    }
}

#define CHECK_CUDA_OP(expr, ok_flag) do { \
    cudaError_t _ce = (expr); \
    if (_ce != cudaSuccess) { \
        std::fprintf(stderr, "CUDA error at line %d: %s (%d)\n", __LINE__, cudaGetErrorString(_ce), (int)_ce); \
        (ok_flag) = false; \
    } \
} while (0)

struct LoadedPlugin {
    void* handle = nullptr;
    const RadPluginInfo* info = nullptr;
    int (*open_fn)(void) = nullptr;
    int (*schema_count)(void) = nullptr;
    const RadOpSchema* (*schema_at)(int) = nullptr;
    int (*kernel_count)(void) = nullptr;
    const RadKernelInfo* (*kernel_at)(int) = nullptr;
    void (*close_fn)(void) = nullptr;
    uint64_t (*lt_hits_fn)(void) = nullptr;
    uint64_t (*fallback_hits_fn)(void) = nullptr;

    bool load(const char* path) {
        handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
        if (!handle) {
            std::fprintf(stderr, "dlopen(%s) failed: %s\n", path, dlerror());
            return false;
        }
        auto abi_fn = reinterpret_cast<uint32_t (*)(void)>(dlsym(handle, "rad_plugin_abi_version"));
        auto info_fn = reinterpret_cast<const RadPluginInfo* (*)(void)>(dlsym(handle, "rad_plugin_info"));
        open_fn      = reinterpret_cast<int (*)(void)>(dlsym(handle, "rad_plugin_open"));
        schema_count = reinterpret_cast<int (*)(void)>(dlsym(handle, "rad_kernel_schema_count"));
        schema_at    = reinterpret_cast<const RadOpSchema* (*)(int)>(dlsym(handle, "rad_kernel_schema_at"));
        kernel_count = reinterpret_cast<int (*)(void)>(dlsym(handle, "rad_kernel_count"));
        kernel_at    = reinterpret_cast<const RadKernelInfo* (*)(int)>(dlsym(handle, "rad_kernel_at"));
        close_fn     = reinterpret_cast<void (*)(void)>(dlsym(handle, "rad_plugin_close"));
        lt_hits_fn       = reinterpret_cast<uint64_t (*)(void)>(dlsym(handle, "bw_gemm_lt_hits"));
        fallback_hits_fn = reinterpret_cast<uint64_t (*)(void)>(dlsym(handle, "bw_gemm_fallback_hits"));
        if (!abi_fn || !info_fn || !schema_count || !schema_at || !kernel_count || !kernel_at) {
            std::fprintf(stderr, "%s missing required plugin exports\n", path);
            return false;
        }
        if (abi_fn() != RAD_ABI_VERSION) {
            std::fprintf(stderr, "%s ABI mismatch: %u vs %u\n", path, abi_fn(), (unsigned)RAD_ABI_VERSION);
            return false;
        }
        info = info_fn();
        return info != nullptr;
    }

    const RadKernelInfo* find_kernel(const char* name) const {
        const int n = kernel_count();
        for (int i = 0; i < n; ++i) {
            const RadKernelInfo* k = kernel_at(i);
            if (k && k->name && std::strcmp(k->name, name) == 0) return k;
        }
        return nullptr;
    }

    const RadKernelInfo* find_op(const char* op) const {
        const int n = kernel_count();
        for (int i = 0; i < n; ++i) {
            const RadKernelInfo* k = kernel_at(i);
            if (k && k->op && std::strcmp(k->op, op) == 0) return k;
        }
        return nullptr;
    }

    ~LoadedPlugin() {
        if (close_fn) close_fn();
        if (handle) dlclose(handle);
    }
};

uint32_t g_rng = 0x13579BDFu;
float rand_f32(float scale = 1.0f) {
    g_rng = g_rng * 1664525u + 1013904223u;
    const float u = static_cast<float>(g_rng >> 8) * (1.0f / 16777216.0f);
    return (u * 2.0f - 1.0f) * scale;
}
uint32_t rand_u32() {
    g_rng = g_rng * 1664525u + 1013904223u;
    return g_rng;
}

RadParam P_I(const char* k, int64_t v)      { return RadParam { k, RAD_P_INT, (long long)v, 0, nullptr, 0.0 }; }
RadParam P_F(const char* k, double v)       { return RadParam { k, RAD_P_F64, 0, 0, nullptr, v }; }
RadParam P_S(const char* k, const char* v)  { return RadParam { k, RAD_P_STR, 0, 0, v, 0.0 }; }

RadTensor make_1d(void* data, uint32_t dt, int64_t n) {
    RadTensor t {};
    t.data = data; t.dtype = dt; t.rank = 1;
    t.shape[0] = n; t.stride[0] = 1;
    return t;
}
RadTensor make_2d(void* data, uint32_t dt, int64_t r, int64_t c, int64_t s0 = -1) {
    RadTensor t {};
    t.data = data; t.dtype = dt; t.rank = 2;
    t.shape[0] = r; t.shape[1] = c;
    t.stride[0] = (s0 > 0) ? s0 : c; t.stride[1] = 1;
    return t;
}
RadTensor make_3d(void* data, uint32_t dt, int64_t a, int64_t b, int64_t c,
                  int64_t s0 = -1, int64_t s1 = -1) {
    RadTensor t {};
    t.data = data; t.dtype = dt; t.rank = 3;
    t.shape[0] = a; t.shape[1] = b; t.shape[2] = c;
    t.stride[2] = 1;
    t.stride[1] = (s1 > 0) ? s1 : c;
    t.stride[0] = (s0 > 0) ? s0 : (b * t.stride[1]);
    return t;
}
RadTensor make_4d(void* data, uint32_t dt, int64_t a, int64_t b, int64_t c, int64_t d) {
    RadTensor t {};
    t.data = data; t.dtype = dt; t.rank = 4;
    t.shape[0] = a; t.shape[1] = b; t.shape[2] = c; t.shape[3] = d;
    t.stride[0] = b * c * d; t.stride[1] = c * d; t.stride[2] = d; t.stride[3] = 1;
    return t;
}
RadTensor make_sample_params_tensor(void* data, int64_t M) {
    return make_2d(data, RAD_F32, M, static_cast<int64_t>(sizeof(RadSampleParams) / sizeof(uint32_t)));
}

struct DevBuf {
    void* ptr = nullptr;
    size_t sz = 0;
    bool ok = true;
    explicit DevBuf(size_t bytes) : sz(bytes) {
        if (bytes > 0) {
            cudaError_t ce = cudaMalloc(&ptr, bytes);
            if (ce != cudaSuccess) {
                std::fprintf(stderr, "cudaMalloc(%zu) failed: %s\n", bytes, cudaGetErrorString(ce));
                ok = false;
            } else {
                /* Pre-poison every device buffer with 0xCD so silent no-op kernels cannot pass! */
                ce = cudaMemset(ptr, 0xCD, bytes);
                if (ce != cudaSuccess) ok = false;
            }
        }
    }
    ~DevBuf() { if (ptr) cudaFree(ptr); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;

    bool upload(const void* src) {
        if (!ok || sz == 0) return ok;
        cudaError_t ce = cudaMemcpy(ptr, src, sz, cudaMemcpyHostToDevice);
        if (ce != cudaSuccess) { ok = false; return false; }
        return true;
    }
    bool download(void* dst) const {
        if (!ok || sz == 0) return ok;
        cudaError_t ce = cudaMemcpy(dst, ptr, sz, cudaMemcpyDeviceToHost);
        return ce == cudaSuccess;
    }
};

double max_abs_diff_bf16(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
    if (a.size() != b.size()) return std::numeric_limits<double>::infinity();
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const float fa = rad_bf16_to_f32(a[i]);
        const float fb = rad_bf16_to_f32(b[i]);
        if (std::isnan(fa) != std::isnan(fb)) return std::numeric_limits<double>::infinity();
        if (std::isnan(fa)) continue;
        const double d = std::fabs(static_cast<double>(fa) - static_cast<double>(fb));
        if (d > m) m = d;
    }
    return m;
}

double max_abs_diff_f32(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return std::numeric_limits<double>::infinity();
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::isnan(a[i]) != std::isnan(b[i])) return std::numeric_limits<double>::infinity();
        if (std::isnan(a[i])) continue;
        if (std::isinf(a[i]) && std::isinf(b[i]) && ((a[i] > 0) == (b[i] > 0))) continue;
        const double d = std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
        if (d > m) m = d;
    }
    return m;
}

bool launch_ref_ok(const LoadedPlugin& ref, const char* op, RadArgs& ra) {
    const RadKernelInfo* k = ref.find_op(op);
    if (!k || !k->launch) {
        std::fprintf(stderr, "libref missing op %s\n", op);
        return false;
    }
    const int rc = k->launch(&ra, nullptr);
    if (rc != RAD_OK) {
        std::fprintf(stderr, "libref(%s) returned %d\n", op, rc);
        return false;
    }
    return true;
}

bool launch_bw_ok(const LoadedPlugin& bw, const char* kname, RadArgs& ba, cudaStream_t s) {
    const RadKernelInfo* k = bw.find_kernel(kname);
    if (!k || !k->launch) {
        std::fprintf(stderr, "libbw missing kernel %s\n", kname);
        return false;
    }
    const int rc = k->launch(&ba, reinterpret_cast<RadStream>(s));
    if (rc != RAD_OK) {
        std::fprintf(stderr, "libbw(%s) returned %d\n", kname, rc);
        return false;
    }
    const cudaError_t ce = cudaStreamSynchronize(s);
    if (ce != cudaSuccess) {
        std::fprintf(stderr, "cudaStreamSynchronize after %s failed: %s\n", kname, cudaGetErrorString(ce));
        return false;
    }
    const cudaError_t le = cudaGetLastError();
    if (le != cudaSuccess) {
        std::fprintf(stderr, "cudaGetLastError after %s failed: %s\n", kname, cudaGetErrorString(le));
        return false;
    }
    return true;
}

/* ================================================================== 1. Norms */

void test_norms(const LoadedPlugin& bw, const LoadedPlugin& ref, cudaStream_t s) {
    /* 1a. rmsnorm: F32 gain + BF16 act + wadd=1 + mult=1.25 */
    {
        const int64_t M = 7, N = 256;
        std::vector<uint16_t> hx(M * N), hy_ref(M * N, 0x1234), hy_bw(M * N, 0x5678);
        std::vector<float> hw(N);
        for (auto& v : hx) v = rad_f32_to_bf16(rand_f32(2.0f));
        for (auto& v : hw) v = rand_f32(0.5f);
        RadParam p[] = { P_I("M", M), P_I("n", N), P_F("eps", 1e-6), P_S("dtype", "bf16"),
                         P_F("wadd", 1.0), P_F("mult", 1.25) };
        RadTensor rt[] = { make_2d(hx.data(), RAD_BF16, M, N), make_1d(hw.data(), RAD_F32, N),
                           make_2d(hy_ref.data(), RAD_BF16, M, N) };
        RadArgs ra { rt, 3, p, 6, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "rmsnorm", ra);
        DevBuf dx(M * N * 2), dw(N * 4), dy(M * N * 2);
        ok = ok && dx.upload(hx.data()) && dw.upload(hw.data());
        RadTensor bt[] = { make_2d(dx.ptr, RAD_BF16, M, N), make_1d(dw.ptr, RAD_F32, N),
                           make_2d(dy.ptr, RAD_BF16, M, N) };
        RadArgs ba { bt, 3, p, 6, nullptr, 0, nullptr, 0, 1, -1, 0 };
        ok = ok && launch_bw_ok(bw, "bw_rmsnorm", ba, s) && dy.download(hy_bw.data());
        const double err = max_abs_diff_bf16(hy_ref, hy_bw);
        report("rmsnorm(f32_w,bf16_x,wadd)", "rmsnorm", ok && err <= 2e-2, err, 2e-2);
    }

    /* 1b. rmsnorm: rank-2 strided per-head view inside fused QKV ([T, H*d] with stride0 > H*d, n=d)! */
    {
        const int64_t T = 4, H = 4, D = 64, pitch = 12 * D;  /* e.g. Q slice inside QKV */
        std::vector<uint16_t> hqkv_ref(T * pitch), hqkv_bw(T * pitch);
        for (auto& v : hqkv_ref) v = rad_f32_to_bf16(rand_f32(1.5f));
        hqkv_bw = hqkv_ref;
        std::vector<float> hw(D);
        for (auto& v : hw) v = rand_f32(0.5f) + 1.0f;
        RadParam p[] = { P_I("M", T * H), P_I("n", D), P_F("eps", 1e-6), P_S("dtype", "bf16") };
        /* Sub-row view: shape=[T, H*D], stride=[pitch, 1], with n=D */
        RadTensor rt[] = { make_2d(hqkv_ref.data(), RAD_BF16, T, H * D, pitch),
                           make_1d(hw.data(), RAD_F32, D),
                           make_2d(hqkv_ref.data(), RAD_BF16, T, H * D, pitch) };
        RadArgs ra { rt, 3, p, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "rmsnorm", ra);
        DevBuf dqkv(T * pitch * 2), dw(D * 4);
        ok = ok && dqkv.upload(hqkv_bw.data()) && dw.upload(hw.data());
        RadTensor bt[] = { make_2d(dqkv.ptr, RAD_BF16, T, H * D, pitch),
                           make_1d(dw.ptr, RAD_F32, D),
                           make_2d(dqkv.ptr, RAD_BF16, T, H * D, pitch) };
        RadArgs ba { bt, 3, p, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
        ok = ok && launch_bw_ok(bw, "bw_rmsnorm", ba, s) && dqkv.download(hqkv_bw.data());
        const double err = max_abs_diff_bf16(hqkv_ref, hqkv_bw);
        report("rmsnorm(rank2_strided_qkv)", "rmsnorm", ok && err <= 2e-2, err, 2e-2);
    }

    /* 1c. rmsnorm_add (F32 weight + BF16 x/residual + wadd=1) */
    {
        const int64_t M = 6, N = 192;
        std::vector<uint16_t> hx(M * N), hres(M * N), hy_ref(M * N), hro_ref(M * N),
                              hy_bw(M * N), hro_bw(M * N);
        std::vector<float> hw(N);
        for (auto& v : hx) v = rad_f32_to_bf16(rand_f32(1.5f));
        for (auto& v : hres) v = rad_f32_to_bf16(rand_f32(1.5f));
        for (auto& v : hw) v = rand_f32(0.4f);
        RadParam p[] = { P_I("M", M), P_I("n", N), P_F("eps", 1e-6), P_S("dtype", "bf16"), P_F("wadd", 1.0) };
        RadTensor rt[] = { make_2d(hx.data(), RAD_BF16, M, N), make_2d(hres.data(), RAD_BF16, M, N),
                           make_1d(hw.data(), RAD_F32, N),
                           make_2d(hy_ref.data(), RAD_BF16, M, N), make_2d(hro_ref.data(), RAD_BF16, M, N) };
        RadArgs ra { rt, 5, p, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "rmsnorm_add", ra);
        DevBuf dx(M * N * 2), dres(M * N * 2), dw(N * 4), dy(M * N * 2), dro(M * N * 2);
        ok = ok && dx.upload(hx.data()) && dres.upload(hres.data()) && dw.upload(hw.data());
        RadTensor bt[] = { make_2d(dx.ptr, RAD_BF16, M, N), make_2d(dres.ptr, RAD_BF16, M, N),
                           make_1d(dw.ptr, RAD_F32, N),
                           make_2d(dy.ptr, RAD_BF16, M, N), make_2d(dro.ptr, RAD_BF16, M, N) };
        RadArgs ba { bt, 5, p, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
        ok = ok && launch_bw_ok(bw, "bw_rmsnorm_add", ba, s) && dy.download(hy_bw.data()) && dro.download(hro_bw.data());
        const double err = std::max(max_abs_diff_bf16(hy_ref, hy_bw), max_abs_diff_bf16(hro_ref, hro_bw));
        report("rmsnorm_add(f32_w,bf16)", "rmsnorm_add", ok && err <= 2e-2, err, 2e-2);
    }

    /* 1d. layernorm (F32 gain + F32 bias + BF16 act) */
    {
        const int64_t M = 6, N = 192;
        std::vector<uint16_t> hx(M * N), hy_ref(M * N), hy_bw(M * N);
        std::vector<float> hw(N), hb(N);
        for (auto& v : hx) v = rad_f32_to_bf16(rand_f32(2.0f));
        for (auto& v : hw) v = rand_f32(0.5f) + 1.0f;
        for (auto& v : hb) v = rand_f32(0.3f);
        RadParam p[] = { P_I("M", M), P_I("n", N), P_F("eps", 1e-5), P_S("dtype", "bf16") };
        RadTensor rt[] = { make_2d(hx.data(), RAD_BF16, M, N), make_1d(hw.data(), RAD_F32, N),
                           make_1d(hb.data(), RAD_F32, N), make_2d(hy_ref.data(), RAD_BF16, M, N) };
        RadArgs ra { rt, 4, p, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "layernorm", ra);
        DevBuf dx(M * N * 2), dw(N * 4), db(N * 4), dy(M * N * 2);
        ok = ok && dx.upload(hx.data()) && dw.upload(hw.data()) && db.upload(hb.data());
        RadTensor bt[] = { make_2d(dx.ptr, RAD_BF16, M, N), make_1d(dw.ptr, RAD_F32, N),
                           make_1d(db.ptr, RAD_F32, N), make_2d(dy.ptr, RAD_BF16, M, N) };
        RadArgs ba { bt, 4, p, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
        ok = ok && launch_bw_ok(bw, "bw_layernorm", ba, s) && dy.download(hy_bw.data());
        const double err = max_abs_diff_bf16(hy_ref, hy_bw);
        report("layernorm(f32_wb,bf16)", "layernorm", ok && err <= 2e-2, err, 2e-2);
    }
}

/* ================================================================== 2. Elementwise */

void test_elem(const LoadedPlugin& bw, const LoadedPlugin& ref, cudaStream_t s) {
    const int64_t M = 6, N = 160;
    std::vector<uint16_t> ha(M * N), hb(M * N), hy_ref(M * N), hy_bw(M * N);
    for (auto& v : ha) v = rad_f32_to_bf16(rand_f32(2.0f));
    for (auto& v : hb) v = rad_f32_to_bf16(rand_f32(2.0f));

    /* 2a. add (with div=2.0 + broadcast b of shape [N]) */
    {
        RadParam p[] = { P_I("M", M), P_I("n", N), P_S("dtype", "bf16"), P_F("div", 2.0) };
        RadTensor rt[] = { make_2d(ha.data(), RAD_BF16, M, N), make_1d(hb.data(), RAD_BF16, N),
                           make_2d(hy_ref.data(), RAD_BF16, M, N) };
        RadArgs ra { rt, 3, p, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "add", ra);
        DevBuf da(M * N * 2), db(N * 2), dy(M * N * 2);
        ok = ok && da.upload(ha.data()) && db.upload(hb.data());
        RadTensor bt[] = { make_2d(da.ptr, RAD_BF16, M, N), make_1d(db.ptr, RAD_BF16, N),
                           make_2d(dy.ptr, RAD_BF16, M, N) };
        RadArgs ba { bt, 3, p, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
        ok = ok && launch_bw_ok(bw, "bw_add", ba, s) && dy.download(hy_bw.data());
        const double err = max_abs_diff_bf16(hy_ref, hy_bw);
        report("add(div=2,bcast)", "add", ok && err == 0.0, err, 0.0);
    }

    /* 2b. mul */
    {
        RadParam p[] = { P_I("M", M), P_I("n", N), P_S("dtype", "bf16") };
        RadTensor rt[] = { make_2d(ha.data(), RAD_BF16, M, N), make_2d(hb.data(), RAD_BF16, M, N),
                           make_2d(hy_ref.data(), RAD_BF16, M, N) };
        RadArgs ra { rt, 3, p, 3, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "mul", ra);
        DevBuf da(M * N * 2), db(M * N * 2), dy(M * N * 2);
        ok = ok && da.upload(ha.data()) && db.upload(hb.data());
        RadTensor bt[] = { make_2d(da.ptr, RAD_BF16, M, N), make_2d(db.ptr, RAD_BF16, M, N),
                           make_2d(dy.ptr, RAD_BF16, M, N) };
        RadArgs ba { bt, 3, p, 3, nullptr, 0, nullptr, 0, 1, -1, 0 };
        ok = ok && launch_bw_ok(bw, "bw_mul", ba, s) && dy.download(hy_bw.data());
        const double err = max_abs_diff_bf16(hy_ref, hy_bw);
        report("mul(bf16)", "mul", ok && err == 0.0, err, 0.0);
    }

    /* 2c. mul_weight (F32 weight vector) */
    {
        std::vector<float> hw(N);
        for (auto& v : hw) v = rand_f32(1.5f);
        RadParam p[] = { P_I("M", M), P_I("n", N), P_S("dtype", "bf16"), P_I("scalar", 0) };
        RadTensor rt[] = { make_2d(ha.data(), RAD_BF16, M, N), make_1d(hw.data(), RAD_F32, N),
                           make_2d(hy_ref.data(), RAD_BF16, M, N) };
        RadArgs ra { rt, 3, p, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "mul_weight", ra);
        DevBuf da(M * N * 2), dw(N * 4), dy(M * N * 2);
        ok = ok && da.upload(ha.data()) && dw.upload(hw.data());
        RadTensor bt[] = { make_2d(da.ptr, RAD_BF16, M, N), make_1d(dw.ptr, RAD_F32, N),
                           make_2d(dy.ptr, RAD_BF16, M, N) };
        RadArgs ba { bt, 3, p, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
        ok = ok && launch_bw_ok(bw, "bw_mul_weight", ba, s) && dy.download(hy_bw.data());
        const double err = max_abs_diff_bf16(hy_ref, hy_bw);
        report("mul_weight(f32_w,bf16)", "mul_weight", ok && err <= 2e-2, err, 2e-2);
    }

    /* 2d. scale_rows (sigmoid + add) */
    {
        std::vector<float> hs(M);
        for (auto& v : hs) v = rand_f32(2.0f);
        RadParam p[] = { P_I("M", M), P_I("n", N), P_S("act", "sigmoid"), P_S("dtype", "bf16") };
        RadTensor rt[] = { make_2d(ha.data(), RAD_BF16, M, N), make_1d(hs.data(), RAD_F32, M),
                           make_2d(hb.data(), RAD_BF16, M, N), make_2d(hy_ref.data(), RAD_BF16, M, N) };
        RadArgs ra { rt, 4, p, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "scale_rows", ra);
        DevBuf dx(M * N * 2), ds(M * 4), dadd(M * N * 2), dy(M * N * 2);
        ok = ok && dx.upload(ha.data()) && ds.upload(hs.data()) && dadd.upload(hb.data());
        RadTensor bt[] = { make_2d(dx.ptr, RAD_BF16, M, N), make_1d(ds.ptr, RAD_F32, M),
                           make_2d(dadd.ptr, RAD_BF16, M, N), make_2d(dy.ptr, RAD_BF16, M, N) };
        RadArgs ba { bt, 4, p, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
        ok = ok && launch_bw_ok(bw, "bw_scale_rows", ba, s) && dy.download(hy_bw.data());
        const double err = max_abs_diff_bf16(hy_ref, hy_bw);
        report("scale_rows(sigmoid+add)", "scale_rows", ok && err <= 2e-2, err, 2e-2);
    }

    /* 2e. silu_mul, swiglu_clamped, gelu_mul */
    {
        std::vector<uint16_t> hgu(M * 2 * N);
        for (auto& v : hgu) v = rad_f32_to_bf16(rand_f32(5.0f));
        DevBuf dgu(M * 2 * N * 2), dy(M * N * 2);
        bool up_ok = dgu.upload(hgu.data());
        const char* ops[] = { "silu_mul", "swiglu_clamped", "gelu_mul" };
        const char* kns[] = { "bw_silu_mul", "bw_swiglu_clamped", "bw_gelu_mul" };
        for (int i = 0; i < 3; ++i) {
            RadParam p[] = { P_I("M", M), P_I("n", N), P_S("dtype", "bf16"), P_F("limit", 3.5) };
            int np = (i == 1) ? 4 : 3;
            RadTensor rt[] = { make_2d(hgu.data(), RAD_BF16, M, 2 * N), make_2d(hy_ref.data(), RAD_BF16, M, N) };
            RadArgs ra { rt, 2, p, np, nullptr, 0, nullptr, 0, 1, -1, 0 };
            bool ok = up_ok && launch_ref_ok(ref, ops[i], ra);
            RadTensor bt[] = { make_2d(dgu.ptr, RAD_BF16, M, 2 * N), make_2d(dy.ptr, RAD_BF16, M, N) };
            RadArgs ba { bt, 2, p, np, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, kns[i], ba, s) && dy.download(hy_bw.data());
            const double err = max_abs_diff_bf16(hy_ref, hy_bw);
            report(ops[i], ops[i], ok && err <= 2e-2, err, 2e-2);
        }
    }

    /* 2f. act_mul (all 6 activations: silu, gelu, gelu_tanh, sigmoid, quick_gelu, relu) */
    {
        const char* acts[] = { "silu", "gelu", "gelu_tanh", "sigmoid", "quick_gelu", "relu" };
        DevBuf da(M * N * 2), db(M * N * 2), dy(M * N * 2);
        bool ok = da.upload(ha.data()) && db.upload(hb.data());
        double worst = 0.0;
        for (const char* act : acts) {
            RadParam p[] = { P_I("M", M), P_I("n", N), P_S("act", act), P_S("dtype", "bf16") };
            RadTensor rt[] = { make_2d(ha.data(), RAD_BF16, M, N), make_2d(hb.data(), RAD_BF16, M, N),
                               make_2d(hy_ref.data(), RAD_BF16, M, N) };
            RadArgs ra { rt, 3, p, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_ref_ok(ref, "act_mul", ra);
            RadTensor bt[] = { make_2d(da.ptr, RAD_BF16, M, N), make_2d(db.ptr, RAD_BF16, M, N),
                               make_2d(dy.ptr, RAD_BF16, M, N) };
            RadArgs ba { bt, 3, p, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_act_mul", ba, s) && dy.download(hy_bw.data());
            worst = std::max(worst, max_abs_diff_bf16(hy_ref, hy_bw));
        }
        report("act_mul(all_6_acts)", "act_mul", ok && worst <= 2e-2, worst, 2e-2);
    }

    /* 2g. lerp_sigmoid */
    {
        std::vector<uint16_t> hw = { rad_f32_to_bf16(0.35f) };
        RadParam p[] = { P_I("M", M), P_I("n", N), P_S("dtype", "bf16") };
        RadTensor rt[] = { make_2d(ha.data(), RAD_BF16, M, N), make_2d(hb.data(), RAD_BF16, M, N),
                           make_1d(hw.data(), RAD_BF16, 1), make_2d(hy_ref.data(), RAD_BF16, M, N) };
        RadArgs ra { rt, 4, p, 3, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "lerp_sigmoid", ra);
        DevBuf da(M * N * 2), db(M * N * 2), dw(2), dy(M * N * 2);
        ok = ok && da.upload(ha.data()) && db.upload(hb.data()) && dw.upload(hw.data());
        RadTensor bt[] = { make_2d(da.ptr, RAD_BF16, M, N), make_2d(db.ptr, RAD_BF16, M, N),
                           make_1d(dw.ptr, RAD_BF16, 1), make_2d(dy.ptr, RAD_BF16, M, N) };
        RadArgs ba { bt, 4, p, 3, nullptr, 0, nullptr, 0, 1, -1, 0 };
        ok = ok && launch_bw_ok(bw, "bw_lerp_sigmoid", ba, s) && dy.download(hy_bw.data());
        const double err = max_abs_diff_bf16(hy_ref, hy_bw);
        report("lerp_sigmoid(Ripple)", "lerp_sigmoid", ok && err <= 1e-2, err, 1e-2);
    }

    /* 2h. embed_lookup (wscale=2.5 MUST NOT rescale, mult=1.25, vocab_offset=4) */
    {
        const int64_t V = 32;
        std::vector<int32_t> htok = { 0, 4, 7, 15, 35, 36 };  /* 0 < offset and 36 >= offset+V -> 0! */
        std::vector<uint16_t> hwte(V * N);
        for (auto& v : hwte) v = rad_f32_to_bf16(rand_f32(1.0f));
        RadParam p[] = { P_I("M", M), P_I("n_embd", N), P_I("n_vocab", V), P_S("dtype", "bf16"),
                         P_I("vocab_offset", 4), P_F("wscale", 2.5), P_F("mult", 1.25) };
        RadTensor rt[] = { make_1d(htok.data(), RAD_I32, M), make_2d(hwte.data(), RAD_BF16, V, N),
                           make_2d(hy_ref.data(), RAD_BF16, M, N) };
        RadArgs ra { rt, 3, p, 7, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "embed_lookup", ra);
        DevBuf dtok(M * 4), dwte(V * N * 2), dy(M * N * 2);
        ok = ok && dtok.upload(htok.data()) && dwte.upload(hwte.data());
        RadTensor bt[] = { make_1d(dtok.ptr, RAD_I32, M), make_2d(dwte.ptr, RAD_BF16, V, N),
                           make_2d(dy.ptr, RAD_BF16, M, N) };
        RadArgs ba { bt, 3, p, 7, nullptr, 0, nullptr, 0, 1, -1, 0 };
        ok = ok && launch_bw_ok(bw, "bw_embed_lookup", ba, s) && dy.download(hy_bw.data());
        const double err = max_abs_diff_bf16(hy_ref, hy_bw);
        report("embed_lookup(wscale_no_mul)", "embed_lookup", ok && err == 0.0, err, 0.0);
    }

    /* 2i. gather_rows (including negative index -> zero row) */
    {
        const int64_t SR = 16;
        std::vector<uint16_t> hx(SR * N);
        for (auto& v : hx) v = rad_f32_to_bf16(rand_f32(2.0f));
        std::vector<int32_t> hidx = { 3, -1, 15, 0, 9, -2 };
        RadParam p[] = { P_I("M", M), P_I("n", N), P_S("dtype", "bf16") };
        RadTensor rt[] = { make_2d(hx.data(), RAD_BF16, SR, N), make_1d(hidx.data(), RAD_I32, M),
                           make_2d(hy_ref.data(), RAD_BF16, M, N) };
        RadArgs ra { rt, 3, p, 3, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "gather_rows", ra);
        DevBuf dx(SR * N * 2), didx(M * 4), dy(M * N * 2);
        ok = ok && dx.upload(hx.data()) && didx.upload(hidx.data());
        RadTensor bt[] = { make_2d(dx.ptr, RAD_BF16, SR, N), make_1d(didx.ptr, RAD_I32, M),
                           make_2d(dy.ptr, RAD_BF16, M, N) };
        RadArgs ba { bt, 3, p, 3, nullptr, 0, nullptr, 0, 1, -1, 0 };
        ok = ok && launch_bw_ok(bw, "bw_gather_rows", ba, s) && dy.download(hy_bw.data());
        const double err = max_abs_diff_bf16(hy_ref, hy_bw);
        report("gather_rows(neg_idx_zero)", "gather_rows", ok && err == 0.0, err, 0.0);
    }

    /* 2j. cast (bf16 -> fp8_e4m3 -> bf16 exact bit parity) */
    {
        std::vector<uint8_t> hfp8_ref(M * N), hfp8_bw(M * N);
        RadParam p1[] = { P_I("M", M), P_I("n", N), P_S("from", "bf16"), P_S("to", "fp8_e4m3") };
        RadTensor rt1[] = { make_2d(ha.data(), RAD_BF16, M, N), make_2d(hfp8_ref.data(), RAD_F8E4M3, M, N) };
        RadArgs ra1 { rt1, 2, p1, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "cast", ra1);
        DevBuf da(M * N * 2), dfp8(M * N);
        ok = ok && da.upload(ha.data());
        RadTensor bt1[] = { make_2d(da.ptr, RAD_BF16, M, N), make_2d(dfp8.ptr, RAD_F8E4M3, M, N) };
        RadArgs ba1 { bt1, 2, p1, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
        ok = ok && launch_bw_ok(bw, "bw_cast", ba1, s) && dfp8.download(hfp8_bw.data());
        bool eq = (hfp8_ref == hfp8_bw);
        report("cast(bf16->fp8_e4m3)", "cast", ok && eq, eq ? 0.0 : 1.0, 0.0);
    }
}

/* ================================================================== 3. RoPE & KV Store */

void test_rope_and_kv(const LoadedPlugin& bw, const LoadedPlugin& ref, cudaStream_t s) {
    /* 3a. rope: neox with band-ceiling M=64 > live rows=2 (tail poisoned!) */
    {
        const int64_t live = 2, band = 64, nh = 4, nkv = 2, hd = 64, row_w = (nh + 2 * nkv) * hd;
        std::vector<uint16_t> hqkv_ref(live * row_w), hqkv_bw(live * row_w);
        for (auto& v : hqkv_ref) v = rad_f32_to_bf16(rand_f32(1.5f));
        hqkv_bw = hqkv_ref;
        std::vector<int32_t> hpos = { 7, 19 };
        RadParam p[] = { P_I("M", band), P_I("head_dim", hd), P_I("n_head", nh), P_I("n_head_kv", nkv),
                         P_F("theta", 1000000.0), P_F("scale", 1.0), P_S("mode", "neox"),
                         P_F("yarn_factor", 1.0), P_F("yarn_low", 1.0), P_F("yarn_high", 1.0) };
        RadTensor rt[] = { make_2d(hqkv_ref.data(), RAD_BF16, live, row_w), make_1d(hpos.data(), RAD_I32, live) };
        RadArgs ra { rt, 2, p, 10, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "rope", ra);
        DevBuf dqkv(live * row_w * 2), dpos(live * 4);
        ok = ok && dqkv.upload(hqkv_bw.data()) && dpos.upload(hpos.data());
        RadTensor bt[] = { make_2d(dqkv.ptr, RAD_BF16, live, row_w), make_1d(dpos.ptr, RAD_I32, live) };
        RadArgs ba { bt, 2, p, 10, nullptr, 0, nullptr, 0, 1, -1, 0 };
        ok = ok && launch_bw_ok(bw, "bw_rope", ba, s) && dqkv.download(hqkv_bw.data());
        const double err = max_abs_diff_bf16(hqkv_ref, hqkv_bw);
        report("rope(neox,band_M>live,yarn=1)", "rope", ok && err <= 2e-2, err, 2e-2);
    }

    /* 3b. rope: ladder="head" (Gemma 4 proportional RoPE) + YaRN enabled */
    {
        const int64_t M = 4, nh = 4, nkv = 2, hd = 128, rdim = 64, row_w = (nh + 2 * nkv) * hd;
        std::vector<uint16_t> hqkv_ref(M * row_w), hqkv_bw(M * row_w);
        for (auto& v : hqkv_ref) v = rad_f32_to_bf16(rand_f32(1.5f));
        hqkv_bw = hqkv_ref;
        std::vector<int32_t> hpos = { 0, 13, 127, 4095 };
        RadParam p[] = { P_I("M", M), P_I("head_dim", hd), P_I("n_head", nh), P_I("n_head_kv", nkv),
                         P_F("theta", 1000000.0), P_F("scale", 1.0), P_S("mode", "neox"),
                         P_I("rotary_dim", rdim), P_S("ladder", "head"),
                         P_F("yarn_factor", 4.0), P_F("yarn_low", 1.0), P_F("yarn_high", 32.0),
                         P_F("yarn_magnitude", 1.1) };
        RadTensor rt[] = { make_2d(hqkv_ref.data(), RAD_BF16, M, row_w), make_1d(hpos.data(), RAD_I32, M) };
        RadArgs ra { rt, 2, p, 13, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "rope", ra);
        DevBuf dqkv(M * row_w * 2), dpos(M * 4);
        ok = ok && dqkv.upload(hqkv_bw.data()) && dpos.upload(hpos.data());
        RadTensor bt[] = { make_2d(dqkv.ptr, RAD_BF16, M, row_w), make_1d(dpos.ptr, RAD_I32, M) };
        RadArgs ba { bt, 2, p, 13, nullptr, 0, nullptr, 0, 1, -1, 0 };
        ok = ok && launch_bw_ok(bw, "bw_rope", ba, s) && dqkv.download(hqkv_bw.data());
        const double err = max_abs_diff_bf16(hqkv_ref, hqkv_bw);
        report("rope(ladder=head,yarn=4)", "rope", ok && err <= 2e-2, err, 2e-2);
    }

    /* 3c. rope: imrope with unequal sections "11 11 10" and multi-component positions [3, M] */
    {
        const int64_t M = 4, nh = 2, nkv = 2, hd = 64, row_w = (nh + 2 * nkv) * hd;
        std::vector<uint16_t> hqkv_ref(M * row_w), hqkv_bw(M * row_w);
        for (auto& v : hqkv_ref) v = rad_f32_to_bf16(rand_f32(1.5f));
        hqkv_bw = hqkv_ref;
        std::vector<int32_t> hpos = { 1, 2, 3, 4,  10, 20, 30, 40,  5, 15, 25, 35 };
        RadParam p[] = { P_I("M", M), P_I("head_dim", hd), P_I("n_head", nh), P_I("n_head_kv", nkv),
                         P_F("theta", 1000000.0), P_F("scale", 1.0), P_S("mode", "imrope"),
                         P_S("sections", "11 11 10") };
        RadTensor rt[] = { make_2d(hqkv_ref.data(), RAD_BF16, M, row_w), make_2d(hpos.data(), RAD_I32, 3, M) };
        RadArgs ra { rt, 2, p, 8, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "rope", ra);
        DevBuf dqkv(M * row_w * 2), dpos(3 * M * 4);
        ok = ok && dqkv.upload(hqkv_bw.data()) && dpos.upload(hpos.data());
        RadTensor bt[] = { make_2d(dqkv.ptr, RAD_BF16, M, row_w), make_2d(dpos.ptr, RAD_I32, 3, M) };
        RadArgs ba { bt, 2, p, 8, nullptr, 0, nullptr, 0, 1, -1, 0 };
        ok = ok && launch_bw_ok(bw, "bw_rope", ba, s) && dqkv.download(hqkv_bw.data());
        const double err = max_abs_diff_bf16(hqkv_ref, hqkv_bw);
        report("rope(imrope_11_11_10)", "rope", ok && err <= 2e-2, err, 2e-2);
    }

    /* 3d. kv_store: fp8_e4m3 + rank-3 strided head view + band M=64 > live=3 */
    {
        const int64_t live = 3, band = 64, nkv = 2, hd = 64, bs = 16, nb = 2;
        const int64_t h_stride = hd + 16;  /* intentionally strided! */
        const int64_t r_stride = nkv * h_stride + 32;
        std::vector<uint16_t> hk(live * r_stride), hv(live * r_stride);
        for (auto& v : hk) v = rad_f32_to_bf16(rand_f32(2.0f));
        for (auto& v : hv) v = rad_f32_to_bf16(rand_f32(2.0f));
        std::vector<int32_t> hslots = { 3, 19, -1 };
        std::vector<uint8_t> hkv_ref(nb * nkv * bs * 2 * hd, 0x5A), hkv_bw = hkv_ref;
        RadParam p[] = { P_I("M", band), P_I("head_dim", hd), P_I("n_head_kv", nkv), P_I("block_size", bs),
                         P_S("kv_dtype", "fp8_e4m3"), P_F("k_scale", 0.5), P_F("v_scale", 0.25) };
        RadTensor rt[] = { make_3d(hk.data(), RAD_BF16, live, nkv, hd, r_stride, h_stride),
                           make_3d(hv.data(), RAD_BF16, live, nkv, hd, r_stride, h_stride),
                           make_1d(hslots.data(), RAD_I32, live),
                           make_4d(hkv_ref.data(), RAD_F8E4M3, nb, nkv, bs, 2 * hd) };
        RadArgs ra { rt, 4, p, 7, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "kv_store", ra);
        DevBuf dk(hk.size() * 2), dv(hv.size() * 2), dsl(live * 4), dkv(hkv_bw.size());
        ok = ok && dk.upload(hk.data()) && dv.upload(hv.data()) && dsl.upload(hslots.data()) && dkv.upload(hkv_bw.data());
        RadTensor bt[] = { make_3d(dk.ptr, RAD_BF16, live, nkv, hd, r_stride, h_stride),
                           make_3d(dv.ptr, RAD_BF16, live, nkv, hd, r_stride, h_stride),
                           make_1d(dsl.ptr, RAD_I32, live),
                           make_4d(dkv.ptr, RAD_F8E4M3, nb, nkv, bs, 2 * hd) };
        RadArgs ba { bt, 4, p, 7, nullptr, 0, nullptr, 0, 1, -1, 0 };
        ok = ok && launch_bw_ok(bw, "bw_kv_store", ba, s) && dkv.download(hkv_bw.data());
        bool eq = (hkv_ref == hkv_bw);
        report("kv_store(fp8,strided,M>live)", "kv_store", ok && eq, eq ? 0.0 : 1.0, 0.0);
    }

    /* 3e. kv_store: bf16 with non-1 k_scale MUST NOT scale BF16! */
    {
        const int64_t M = 2, nkv = 2, hd = 64, bs = 16, nb = 1;
        std::vector<uint16_t> hk(M * nkv * hd), hv(M * nkv * hd);
        for (auto& v : hk) v = rad_f32_to_bf16(rand_f32(2.0f));
        for (auto& v : hv) v = rad_f32_to_bf16(rand_f32(2.0f));
        std::vector<int32_t> hslots = { 0, 5 };
        std::vector<uint16_t> hkv_ref(nb * nkv * bs * 2 * hd, 0), hkv_bw(nb * nkv * bs * 2 * hd, 0);
        RadParam p[] = { P_I("M", M), P_I("head_dim", hd), P_I("n_head_kv", nkv), P_I("block_size", bs),
                         P_S("kv_dtype", "bf16"), P_F("k_scale", 0.5), P_F("v_scale", 0.25) };
        RadTensor rt[] = { make_3d(hk.data(), RAD_BF16, M, nkv, hd), make_3d(hv.data(), RAD_BF16, M, nkv, hd),
                           make_1d(hslots.data(), RAD_I32, M), make_4d(hkv_ref.data(), RAD_BF16, nb, nkv, bs, 2 * hd) };
        RadArgs ra { rt, 4, p, 7, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "kv_store", ra);
        DevBuf dk(hk.size() * 2), dv(hv.size() * 2), dsl(M * 4), dkv(hkv_bw.size() * 2);
        ok = ok && dk.upload(hk.data()) && dv.upload(hv.data()) && dsl.upload(hslots.data()) && dkv.upload(hkv_bw.data());
        RadTensor bt[] = { make_3d(dk.ptr, RAD_BF16, M, nkv, hd), make_3d(dv.ptr, RAD_BF16, M, nkv, hd),
                           make_1d(dsl.ptr, RAD_I32, M), make_4d(dkv.ptr, RAD_BF16, nb, nkv, bs, 2 * hd) };
        RadArgs ba { bt, 4, p, 7, nullptr, 0, nullptr, 0, 1, -1, 0 };
        ok = ok && launch_bw_ok(bw, "bw_kv_store", ba, s) && dkv.download(hkv_bw.data());
        const double err = max_abs_diff_bf16(hkv_ref, hkv_bw);
        report("kv_store(bf16,ignore_scale)", "kv_store", ok && err == 0.0, err, 0.0);
    }
}

/* ================================================================== 4. Paged Attention */

void test_attn_paged(const LoadedPlugin& bw, const LoadedPlugin& ref, cudaStream_t s) {
    RadTensor empty {};

    /* 4a. Peaky Ripple-65B geometry: h128_gqa10, q/k scaled by 8 so softmax is sharp! */
    {
        const int64_t n_seq = 2, q_len = 2, kv_heads = 2, gqa = 10, q_heads = kv_heads * gqa;
        const int64_t hd = 128, bs = 16, ctx = 24, n_blk_seq = 2, n_blocks = n_seq * n_blk_seq;
        const int64_t rows = n_seq * q_len;
        std::vector<uint16_t> hq(rows * q_heads * hd), hkv(n_blocks * kv_heads * bs * 2 * hd);
        std::vector<uint16_t> ho_ref(rows * q_heads * hd), ho_bw(rows * q_heads * hd);
        for (auto& v : hq)  v = rad_f32_to_bf16(rand_f32(3.0f));
        for (auto& v : hkv) v = rad_f32_to_bf16(rand_f32(3.0f));
        std::vector<int32_t> hbt = { 0, 1, 2, 3 };
        std::vector<int32_t> hsu = { (int32_t)ctx, (int32_t)ctx };
        RadParam p[] = { P_I("q_len", q_len), P_I("head_dim", hd), P_I("gqa", gqa), P_I("block_size", bs),
                         P_I("causal", 1), P_I("window", 8), P_S("q_dtype", "bf16"), P_S("kv_dtype", "bf16") };
        RadTensor rt[] = { make_3d(hq.data(), RAD_BF16, rows, q_heads, hd),
                           make_4d(hkv.data(), RAD_BF16, n_blocks, kv_heads, bs, 2 * hd),
                           make_2d(hbt.data(), RAD_I32, n_seq, n_blk_seq),
                           make_1d(hsu.data(), RAD_I32, n_seq),
                           empty, empty, empty,
                           make_3d(ho_ref.data(), RAD_BF16, rows, q_heads, hd) };
        RadArgs ra { rt, 8, p, 8, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "attn_paged", ra);
        DevBuf dq(hq.size() * 2), dkv(hkv.size() * 2), dbt(hbt.size() * 4), dsu(hsu.size() * 4), dout(ho_bw.size() * 2);
        ok = ok && dq.upload(hq.data()) && dkv.upload(hkv.data()) && dbt.upload(hbt.data()) && dsu.upload(hsu.data());
        RadTensor bt[] = { make_3d(dq.ptr, RAD_BF16, rows, q_heads, hd),
                           make_4d(dkv.ptr, RAD_BF16, n_blocks, kv_heads, bs, 2 * hd),
                           make_2d(dbt.ptr, RAD_I32, n_seq, n_blk_seq),
                           make_1d(dsu.ptr, RAD_I32, n_seq),
                           empty, empty, empty,
                           make_3d(dout.ptr, RAD_BF16, rows, q_heads, hd) };
        RadArgs ba { bt, 8, p, 8, nullptr, 0, nullptr, 0, 1, -1, 0 };
        ok = ok && launch_bw_ok(bw, "bw_attn_paged", ba, s) && dout.download(ho_bw.data());
        const double err = max_abs_diff_bf16(ho_ref, ho_bw);
        report("attn_paged(peaky,h128,win=8)", "attn_paged", ok && err <= 3e-2, err, 3e-2);
    }

    /* 4b. Multi-sequence FP8 KV with distinct per-(seq, head) descales + ragged cu_seqlens + padded row! */
    {
        const int64_t n_seq = 2, kv_heads = 2, gqa = 2, q_heads = 4, hd = 64, bs = 16;
        const int64_t n_blk_seq = 2, n_blocks = 4, q_total = 6; /* cu=[0,3,5], row 5 is padded! */
        std::vector<uint16_t> hq(q_total * q_heads * hd), ho_ref(q_total * q_heads * hd, 0), ho_bw(q_total * q_heads * hd, 0);
        std::vector<uint8_t> hkv(n_blocks * kv_heads * bs * 2 * hd);
        for (auto& v : hq) v = rad_f32_to_bf16(rand_f32(2.5f));
        for (auto& v : hkv) v = static_cast<uint8_t>(rand_u32() & 0x77u); /* valid positive fp8 codes */
        std::vector<int32_t> hbt = { 0, 1, 2, 3 };
        std::vector<int32_t> hsu = { 19, 12 };
        std::vector<int32_t> hcu = { 0, 3, 5 };
        std::vector<float> hkds = { 0.25f, 1.5f,  2.0f, 0.5f };  /* [n_seq, kv_heads] */
        std::vector<float> hvds = { 1.2f,  0.4f,  0.8f, 2.5f };
        RadParam p[] = { P_I("q_len", 3), P_I("head_dim", hd), P_I("gqa", gqa), P_I("block_size", bs),
                         P_I("causal", 1), P_I("window", 0), P_S("q_dtype", "bf16"), P_S("kv_dtype", "fp8_e4m3") };
        RadTensor rt[] = { make_3d(hq.data(), RAD_BF16, q_total, q_heads, hd),
                           make_4d(hkv.data(), RAD_F8E4M3, n_blocks, kv_heads, bs, 2 * hd),
                           make_2d(hbt.data(), RAD_I32, n_seq, n_blk_seq),
                           make_1d(hsu.data(), RAD_I32, n_seq),
                           make_2d(hkds.data(), RAD_F32, n_seq, kv_heads),
                           make_2d(hvds.data(), RAD_F32, n_seq, kv_heads),
                           make_1d(hcu.data(), RAD_I32, n_seq + 1),
                           make_3d(ho_ref.data(), RAD_BF16, q_total, q_heads, hd) };
        RadArgs ra { rt, 8, p, 8, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "attn_paged", ra);
        DevBuf dq(hq.size() * 2), dkv(hkv.size()), dbt(hbt.size() * 4), dsu(hsu.size() * 4),
               dcu(hcu.size() * 4), dkds(hkds.size() * 4), dvds(hvds.size() * 4), dout(ho_bw.size() * 2);
        ok = ok && dq.upload(hq.data()) && dkv.upload(hkv.data()) && dbt.upload(hbt.data()) &&
             dsu.upload(hsu.data()) && dcu.upload(hcu.data()) && dkds.upload(hkds.data()) &&
             dvds.upload(hvds.data()) && dout.upload(ho_bw.data());
        RadTensor bt[] = { make_3d(dq.ptr, RAD_BF16, q_total, q_heads, hd),
                           make_4d(dkv.ptr, RAD_F8E4M3, n_blocks, kv_heads, bs, 2 * hd),
                           make_2d(dbt.ptr, RAD_I32, n_seq, n_blk_seq),
                           make_1d(dsu.ptr, RAD_I32, n_seq),
                           make_2d(dkds.ptr, RAD_F32, n_seq, kv_heads),
                           make_2d(dvds.ptr, RAD_F32, n_seq, kv_heads),
                           make_1d(dcu.ptr, RAD_I32, n_seq + 1),
                           make_3d(dout.ptr, RAD_BF16, q_total, q_heads, hd) };
        RadArgs ba { bt, 8, p, 8, nullptr, 0, nullptr, 0, 1, -1, 0 };
        ok = ok && launch_bw_ok(bw, "bw_attn_paged", ba, s) && dout.download(ho_bw.data());
        /* Compare only the 5 active rows (cu[2] = 5). */
        std::vector<uint16_t> sub_ref(ho_ref.begin(), ho_ref.begin() + 5 * q_heads * hd);
        std::vector<uint16_t> sub_bw(ho_bw.begin(), ho_bw.begin() + 5 * q_heads * hd);
        const double err = max_abs_diff_bf16(sub_ref, sub_bw);
        report("attn_paged(fp8_descale+ragged)", "attn_paged", ok && err <= 3e-2, err, 3e-2);
    }

    /* 4c. i8 KV cache (populated via kv_store!) + rank-4 [n_seq, q_len, q_heads, hd] + non-causal */
    {
        const int64_t n_seq = 2, q_len = 2, kv_heads = 2, gqa = 2, q_heads = 4, hd = 64, bs = 16;
        const int64_t n_blk_seq = 1, n_blocks = 2, ctx = 8;
        const int64_t row_el = 2 * hd + 4;
        std::vector<uint16_t> hk(n_seq * ctx * kv_heads * hd), hv(n_seq * ctx * kv_heads * hd);
        for (auto& v : hk) v = rad_f32_to_bf16(rand_f32(2.0f));
        for (auto& v : hv) v = rad_f32_to_bf16(rand_f32(2.0f));
        std::vector<int32_t> hslots(n_seq * ctx);
        for (int s0 = 0; s0 < n_seq; ++s0)
            for (int t = 0; t < ctx; ++t) hslots[s0 * ctx + t] = s0 * bs + t;
        std::vector<int8_t> hkv(n_blocks * kv_heads * bs * row_el, 0);
        RadParam pkv[] = { P_I("M", n_seq * ctx), P_I("head_dim", hd), P_I("n_head_kv", kv_heads),
                           P_I("block_size", bs), P_S("kv_dtype", "i8") };
        RadTensor rtkv[] = { make_3d(hk.data(), RAD_BF16, n_seq * ctx, kv_heads, hd),
                             make_3d(hv.data(), RAD_BF16, n_seq * ctx, kv_heads, hd),
                             make_1d(hslots.data(), RAD_I32, n_seq * ctx),
                             make_4d(hkv.data(), RAD_I8, n_blocks, kv_heads, bs, row_el) };
        RadArgs rakv { rtkv, 4, pkv, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "kv_store", rakv);

        std::vector<uint16_t> hq(n_seq * q_len * q_heads * hd), ho_ref(hq.size()), ho_bw(hq.size());
        for (auto& v : hq) v = rad_f32_to_bf16(rand_f32(2.0f));
        std::vector<int32_t> hbt = { 0, 1 };
        std::vector<int32_t> hsu = { (int32_t)ctx, (int32_t)ctx };
        RadParam pa[] = { P_I("q_len", q_len), P_I("head_dim", hd), P_I("gqa", gqa), P_I("block_size", bs),
                          P_I("causal", 0), P_I("window", 0), P_S("q_dtype", "bf16"), P_S("kv_dtype", "i8") };
        RadTensor rt[] = { make_4d(hq.data(), RAD_BF16, n_seq, q_len, q_heads, hd),
                           make_4d(hkv.data(), RAD_I8, n_blocks, kv_heads, bs, row_el),
                           make_2d(hbt.data(), RAD_I32, n_seq, n_blk_seq),
                           make_1d(hsu.data(), RAD_I32, n_seq),
                           empty, empty, empty,
                           make_4d(ho_ref.data(), RAD_BF16, n_seq, q_len, q_heads, hd) };
        RadArgs ra { rt, 8, pa, 8, nullptr, 0, nullptr, 0, 1, -1, 0 };
        ok = ok && launch_ref_ok(ref, "attn_paged", ra);
        DevBuf dq(hq.size() * 2), dkv(hkv.size()), dbt(hbt.size() * 4), dsu(hsu.size() * 4), dout(ho_bw.size() * 2);
        ok = ok && dq.upload(hq.data()) && dkv.upload(hkv.data()) && dbt.upload(hbt.data()) && dsu.upload(hsu.data());
        RadTensor bt[] = { make_4d(dq.ptr, RAD_BF16, n_seq, q_len, q_heads, hd),
                           make_4d(dkv.ptr, RAD_I8, n_blocks, kv_heads, bs, row_el),
                           make_2d(dbt.ptr, RAD_I32, n_seq, n_blk_seq),
                           make_1d(dsu.ptr, RAD_I32, n_seq),
                           empty, empty, empty,
                           make_4d(dout.ptr, RAD_BF16, n_seq, q_len, q_heads, hd) };
        RadArgs ba { bt, 8, pa, 8, nullptr, 0, nullptr, 0, 1, -1, 0 };
        ok = ok && launch_bw_ok(bw, "bw_attn_paged", ba, s) && dout.download(ho_bw.data());
        const double err = max_abs_diff_bf16(ho_ref, ho_bw);
        report("attn_paged(i8,rank4,noncausal)", "attn_paged", ok && err <= 3e-2, err, 3e-2);
    }
}

/* ================================================================== 5. GEMM & Logits (cuBLASLt verified!) */

void test_gemm_and_logits(const LoadedPlugin& bw, const LoadedPlugin& ref, cudaStream_t s) {
    const RadKernelInfo* kg = bw.find_kernel("bw_gemm_nt");
    const RadKernelInfo* kl = bw.find_kernel("bw_logits_gemm");
    bool init_ok = (kg && kl && kg->init && kg->scratch && kl->init && kl->scratch);
    void* inst = nullptr;
    if (init_ok) init_ok = (kg->init(nullptr, 0, 0, 1, &inst) == RAD_OK);
    const int64_t sc_bytes = init_ok ? kg->scratch(nullptr) : 0;
    DevBuf dscratch(static_cast<size_t>(sc_bytes > 0 ? sc_bytes : 1));
    init_ok = init_ok && dscratch.ok && (sc_bytes > 0);

    const uint64_t lt_before = bw.lt_hits_fn ? bw.lt_hits_fn() : 0;
    const uint64_t fb_before = bw.fallback_hits_fn ? bw.fallback_hits_fn() : 0;

    /* 5a. Non-power-of-2 BF16 gemm_nt + rank-3 flattened [M0, M1, K] */
    {
        const int64_t M0 = 3, M1 = 5, M = M0 * M1, N = 53, K = 117;
        std::vector<uint16_t> ha(M * K), hb(N * K), hy_ref(M * N), hy_bw(M * N);
        for (auto& v : ha) v = rad_f32_to_bf16(rand_f32(0.5f));
        for (auto& v : hb) v = rad_f32_to_bf16(rand_f32(0.5f));
        RadParam p[] = { P_I("M", M), P_I("N", N), P_I("K", K), P_S("dtype", "bf16") };
        RadTensor rt[] = { make_3d(ha.data(), RAD_BF16, M0, M1, K), make_2d(hb.data(), RAD_BF16, N, K),
                           make_3d(hy_ref.data(), RAD_BF16, M0, M1, N) };
        RadArgs ra { rt, 3, p, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = init_ok && launch_ref_ok(ref, "gemm_nt", ra);
        DevBuf da(M * K * 2), db(N * K * 2), dy(M * N * 2);
        ok = ok && da.upload(ha.data()) && db.upload(hb.data());
        RadTensor bt[] = { make_3d(da.ptr, RAD_BF16, M0, M1, K), make_2d(db.ptr, RAD_BF16, N, K),
                           make_3d(dy.ptr, RAD_BF16, M0, M1, N) };
        RadArgs ba { bt, 3, p, 4, dscratch.ptr, sc_bytes, inst, 0, 1, -1, 0 };
        ok = ok && launch_bw_ok(bw, "bw_gemm_nt", ba, s) && dy.download(hy_bw.data());
        const uint64_t lt_after = bw.lt_hits_fn ? bw.lt_hits_fn() : 0;
        const uint64_t fb_after = bw.fallback_hits_fn ? bw.fallback_hits_fn() : 999;
        const double err = max_abs_diff_bf16(hy_ref, hy_bw);
        report("gemm_nt(rank3,np2,cuBLASLt)", "gemm_nt",
               ok && err <= 5e-2 && lt_after > lt_before && fb_after == fb_before, err, 5e-2);
    }

    /* 5b. Multi-stream concurrent gemm_nt (two independent streams, no scratch passed -> per-stream ws!) */
    {
        cudaStream_t s2 = nullptr;
        bool ok = (cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking) == cudaSuccess);
        const int64_t M = 8, N = 64, K = 128;
        std::vector<uint16_t> ha1(M * K), hb1(N * K), hy1_ref(M * N), hy1_bw(M * N);
        std::vector<uint16_t> ha2(M * K), hb2(N * K), hy2_ref(M * N), hy2_bw(M * N);
        for (auto& v : ha1) v = rad_f32_to_bf16(rand_f32(0.5f));
        for (auto& v : hb1) v = rad_f32_to_bf16(rand_f32(0.5f));
        for (auto& v : ha2) v = rad_f32_to_bf16(rand_f32(0.5f));
        for (auto& v : hb2) v = rad_f32_to_bf16(rand_f32(0.5f));
        RadParam p[] = { P_I("M", M), P_I("N", N), P_I("K", K), P_S("dtype", "bf16") };
        RadTensor r1[] = { make_2d(ha1.data(), RAD_BF16, M, K), make_2d(hb1.data(), RAD_BF16, N, K), make_2d(hy1_ref.data(), RAD_BF16, M, N) };
        RadTensor r2[] = { make_2d(ha2.data(), RAD_BF16, M, K), make_2d(hb2.data(), RAD_BF16, N, K), make_2d(hy2_ref.data(), RAD_BF16, M, N) };
        RadArgs ra1 { r1, 3, p, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
        RadArgs ra2 { r2, 3, p, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
        ok = ok && launch_ref_ok(ref, "gemm_nt", ra1) && launch_ref_ok(ref, "gemm_nt", ra2);

        DevBuf da1(M * K * 2), db1(N * K * 2), dy1(M * N * 2);
        DevBuf da2(M * K * 2), db2(N * K * 2), dy2(M * N * 2);
        ok = ok && da1.upload(ha1.data()) && db1.upload(hb1.data()) && da2.upload(ha2.data()) && db2.upload(hb2.data());
        RadTensor b1[] = { make_2d(da1.ptr, RAD_BF16, M, K), make_2d(db1.ptr, RAD_BF16, N, K), make_2d(dy1.ptr, RAD_BF16, M, N) };
        RadTensor b2[] = { make_2d(da2.ptr, RAD_BF16, M, K), make_2d(db2.ptr, RAD_BF16, N, K), make_2d(dy2.ptr, RAD_BF16, M, N) };
        RadArgs ba1 { b1, 3, p, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
        RadArgs ba2 { b2, 3, p, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
        const uint64_t lt_b = bw.lt_hits_fn ? bw.lt_hits_fn() : 0;
        if (ok && kg && kg->launch) {
            int rc1 = kg->launch(&ba1, reinterpret_cast<RadStream>(s));
            int rc2 = kg->launch(&ba2, reinterpret_cast<RadStream>(s2));
            ok = (rc1 == RAD_OK && rc2 == RAD_OK);
            CHECK_CUDA_OP(cudaStreamSynchronize(s), ok);
            CHECK_CUDA_OP(cudaStreamSynchronize(s2), ok);
            ok = ok && dy1.download(hy1_bw.data()) && dy2.download(hy2_bw.data());
        }
        if (s2) cudaStreamDestroy(s2);
        const uint64_t lt_a = bw.lt_hits_fn ? bw.lt_hits_fn() : 0;
        const uint64_t fb_a = bw.fallback_hits_fn ? bw.fallback_hits_fn() : 999;
        const double err = std::max(max_abs_diff_bf16(hy1_ref, hy1_bw), max_abs_diff_bf16(hy2_ref, hy2_bw));
        report("gemm_nt(2_streams,cuBLASLt)", "gemm_nt",
               ok && err <= 5e-2 && lt_a >= lt_b + 2 && fb_a == fb_before, err, 5e-2);
    }

    /* 5c. logits_gemm (bf16 -> f32) */
    {
        const int64_t M = 4, V = 256, E = 128;
        std::vector<uint16_t> hx(M * E), hw(V * E);
        std::vector<float> hl_ref(M * V), hl_bw(M * V);
        for (auto& v : hx) v = rad_f32_to_bf16(rand_f32(0.5f));
        for (auto& v : hw) v = rad_f32_to_bf16(rand_f32(0.5f));
        RadParam p[] = { P_I("M", M), P_I("n_vocab", V), P_I("n_embd", E), P_S("dtype", "bf16") };
        RadTensor rt[] = { make_2d(hx.data(), RAD_BF16, M, E), make_2d(hw.data(), RAD_BF16, V, E),
                           make_2d(hl_ref.data(), RAD_F32, M, V) };
        RadArgs ra { rt, 3, p, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = init_ok && launch_ref_ok(ref, "logits_gemm", ra);
        DevBuf dx(M * E * 2), dw(V * E * 2), dl(M * V * 4);
        ok = ok && dx.upload(hx.data()) && dw.upload(hw.data());
        RadTensor bt[] = { make_2d(dx.ptr, RAD_BF16, M, E), make_2d(dw.ptr, RAD_BF16, V, E),
                           make_2d(dl.ptr, RAD_F32, M, V) };
        RadArgs ba { bt, 3, p, 4, dscratch.ptr, sc_bytes, inst, 0, 1, -1, 0 };
        const uint64_t lt_b = bw.lt_hits_fn ? bw.lt_hits_fn() : 0;
        ok = ok && launch_bw_ok(bw, "bw_logits_gemm", ba, s) && dl.download(hl_bw.data());
        const uint64_t lt_a = bw.lt_hits_fn ? bw.lt_hits_fn() : 0;
        const uint64_t fb_a = bw.fallback_hits_fn ? bw.fallback_hits_fn() : 999;
        const double err = max_abs_diff_f32(hl_ref, hl_bw);
        report("logits_gemm(bf16->f32,Lt)", "logits_gemm",
               ok && err <= 5e-2 && lt_a > lt_b && fb_a == fb_before, err, 5e-2);
    }
}

/* ================================================================== 6. dequant_w4 */

void test_dequant_w4(const LoadedPlugin& bw, const LoadedPlugin& ref, cudaStream_t s) {
    const int64_t N = 32, K = 128, group = 64;
    std::vector<uint32_t> hwq((N * K) / 8), hws(N * (K / group));
    for (auto& v : hwq) v = rand_u32();
    for (auto& v : hws) {
        /* Pack two valid finite f16 halves: lo=scale (~0.1), hi=nz (~-1024 - zero) */
        const uint16_t sc_h = 0x2E66u;  /* ~0.1f in IEEE f16 */
        const uint16_t nz_h = 0xE400u;  /* -1024.0f in IEEE f16 -> zero = 0 */
        v = static_cast<uint32_t>(sc_h) | (static_cast<uint32_t>(nz_h) << 16);
    }
    std::vector<uint16_t> hy_ref(N * K), hy_bw(N * K);
    DevBuf dwq(hwq.size() * 4), dws(hws.size() * 4), dy(N * K * 2);
    bool up = dwq.upload(hwq.data()) && dws.upload(hws.data());
    double worst = 0.0;
    bool ok = up;
    for (int twos : { 1, 0 }) {
        RadParam p[] = { P_I("N", N), P_I("K", K), P_I("group", group), P_S("dtype", "bf16"), P_I("twos", twos) };
        RadTensor rt[] = { make_1d(hwq.data(), RAD_I4, N * K), make_1d(hws.data(), RAD_F32, N * (K / group)),
                           make_2d(hy_ref.data(), RAD_BF16, N, K) };
        RadArgs ra { rt, 3, p, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
        ok = ok && launch_ref_ok(ref, "dequant_w4", ra);
        RadTensor bt[] = { make_1d(dwq.ptr, RAD_I4, N * K), make_1d(dws.ptr, RAD_F32, N * (K / group)),
                           make_2d(dy.ptr, RAD_BF16, N, K) };
        RadArgs ba { bt, 3, p, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
        ok = ok && launch_bw_ok(bw, "bw_dequant_w4", ba, s) && dy.download(hy_bw.data());
        worst = std::max(worst, max_abs_diff_bf16(hy_ref, hy_bw));
    }
    report("dequant_w4(twos=1&0)", "dequant_w4", ok && worst == 0.0, worst, 0.0);
}

/* ================================================================== 7. Sampling */

void test_sampling(const LoadedPlugin& bw, const LoadedPlugin& ref, cudaStream_t s) {
    /* 7a. sample_temp */
    {
        const int64_t M = 4, V = 128;
        std::vector<float> hlg_ref(M * V), hlg_bw(M * V);
        for (auto& v : hlg_ref) v = rand_f32(5.0f);
        hlg_bw = hlg_ref;
        std::vector<RadSampleParams> hpr(M);
        float temps[] = { 0.7f, 1.0f, 0.0f, 1.5f };
        for (int i = 0; i < M; ++i) {
            std::memset(&hpr[i], 0, sizeof(RadSampleParams));
            hpr[i].temp = temps[i];
            if (i == 2) hpr[i].flags = RAD_SP_GREEDY;
        }
        RadParam p[] = { P_I("M", M), P_I("n_vocab", V) };
        RadTensor rt[] = { make_2d(hlg_ref.data(), RAD_F32, M, V), make_sample_params_tensor(hpr.data(), M) };
        RadArgs ra { rt, 2, p, 2, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "sample_temp", ra);
        DevBuf dlg(M * V * 4), dpr(M * sizeof(RadSampleParams));
        ok = ok && dlg.upload(hlg_bw.data()) && dpr.upload(hpr.data());
        RadTensor bt[] = { make_2d(dlg.ptr, RAD_F32, M, V), make_sample_params_tensor(dpr.ptr, M) };
        RadArgs ba { bt, 2, p, 2, nullptr, 0, nullptr, 0, 1, -1, 0 };
        ok = ok && launch_bw_ok(bw, "bw_sample_temp", ba, s) && dlg.download(hlg_bw.data());
        const double err = max_abs_diff_f32(hlg_ref, hlg_bw);
        report("sample_temp(4_rows)", "sample_temp", ok && err <= 1e-5, err, 1e-5);
    }

    /* 7b. sample_argmax (with forced ties -> lower id wins, plus NaN logits!) */
    {
        const int64_t M = 4, V = 64;
        std::vector<float> hlg(M * V);
        for (auto& v : hlg) v = rand_f32(4.0f);
        /* Row 1: exact tie at index 11 and 42 -> 11 must win! */
        hlg[1 * V + 11] = 99.0f;
        hlg[1 * V + 42] = 99.0f;
        /* Row 2: NaN entries interspersed with finite max at index 33 */
        hlg[2 * V + 0] = std::numeric_limits<float>::quiet_NaN();
        hlg[2 * V + 5] = std::numeric_limits<float>::quiet_NaN();
        hlg[2 * V + 33] = 50.0f;
        std::vector<RadSampleParams> hpr(M);
        std::memset(hpr.data(), 0, M * sizeof(RadSampleParams));
        std::vector<int32_t> htok_ref(M, -9), htok_bw(M, -9);
        RadParam p[] = { P_I("M", M), P_I("n_vocab", V) };
        RadTensor rt[] = { make_2d(hlg.data(), RAD_F32, M, V), make_sample_params_tensor(hpr.data(), M),
                           make_1d(htok_ref.data(), RAD_I32, M) };
        RadArgs ra { rt, 3, p, 2, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "sample_argmax", ra);
        DevBuf dlg(M * V * 4), dpr(M * sizeof(RadSampleParams)), dtok(M * 4);
        ok = ok && dlg.upload(hlg.data()) && dpr.upload(hpr.data());
        RadTensor bt[] = { make_2d(dlg.ptr, RAD_F32, M, V), make_sample_params_tensor(dpr.ptr, M),
                           make_1d(dtok.ptr, RAD_I32, M) };
        RadArgs ba { bt, 3, p, 2, nullptr, 0, nullptr, 0, 1, -1, 0 };
        ok = ok && launch_bw_ok(bw, "bw_sample_argmax", ba, s) && dtok.download(htok_bw.data());
        const bool eq = (htok_ref == htok_bw) && htok_bw[1] == 11 && htok_bw[2] == 33;
        report("sample_argmax(ties+NaN)", "sample_argmax", ok && eq, eq ? 0.0 : 1.0, 0.0);
    }

    /* 7c. sample_topk (k > n_vocab exhaustion + ties + NaN + GREEDY + pairs + vocab_off) */
    {
        const int64_t M = 4, V = 6, NC = 10;  /* NC > V tests exhaustion! */
        std::vector<float> hlg(M * V);
        for (auto& v : hlg) v = rand_f32(5.0f);
        hlg[0 * V + 1] = 10.0f; hlg[0 * V + 4] = 10.0f;  /* tie */
        hlg[1 * V + 0] = std::numeric_limits<float>::quiet_NaN();
        hlg[1 * V + 3] = std::numeric_limits<float>::quiet_NaN();
        std::vector<RadSampleParams> hpr(M);
        std::memset(hpr.data(), 0, M * sizeof(RadSampleParams));
        hpr[0].top_k = 10;  /* k > V -> slots 6..9 MUST be -1 / -INF (no duplicates!) */
        hpr[1].top_k = 6;   /* NaNs -> exhausted after 4 finite entries */
        hpr[2].top_k = 3;
        hpr[3].flags = RAD_SP_GREEDY;
        std::vector<int32_t> hci_ref(M * NC), hci_bw(M * NC);
        std::vector<float>   hcv_ref(M * NC), hcv_bw(M * NC);
        std::vector<uint32_t> hp_ref(M * 2 * NC), hp_bw(M * 2 * NC);
        RadParam p[] = { P_I("M", M), P_I("n_vocab", V), P_I("vocab_off", 1000) };
        RadTensor rt[] = { make_2d(hlg.data(), RAD_F32, M, V), make_sample_params_tensor(hpr.data(), M),
                           make_2d(hci_ref.data(), RAD_I32, M, NC), make_2d(hcv_ref.data(), RAD_F32, M, NC),
                           make_2d(hp_ref.data(), RAD_U32, M, 2 * NC) };
        RadArgs ra { rt, 5, p, 3, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "sample_topk", ra);
        DevBuf dlg(M * V * 4), dpr(M * sizeof(RadSampleParams)), dci(M * NC * 4), dcv(M * NC * 4), dp(M * 2 * NC * 4);
        ok = ok && dlg.upload(hlg.data()) && dpr.upload(hpr.data());
        RadTensor bt[] = { make_2d(dlg.ptr, RAD_F32, M, V), make_sample_params_tensor(dpr.ptr, M),
                           make_2d(dci.ptr, RAD_I32, M, NC), make_2d(dcv.ptr, RAD_F32, M, NC),
                           make_2d(dp.ptr, RAD_U32, M, 2 * NC) };
        RadArgs ba { bt, 5, p, 3, nullptr, 0, nullptr, 0, 1, -1, 0 };
        ok = ok && launch_bw_ok(bw, "bw_sample_topk", ba, s) &&
             dci.download(hci_bw.data()) && dcv.download(hcv_bw.data()) && dp.download(hp_bw.data());
        const double err = max_abs_diff_f32(hcv_ref, hcv_bw);
        const bool eq = (hci_ref == hci_bw) && (hp_ref == hp_bw) && (err == 0.0) && (hci_bw[6] == -1);
        report("sample_topk(k>V+NaN+pairs)", "sample_topk", ok && eq, eq ? 0.0 : 1.0, 0.0);
    }

    /* 7d. sample_pick (exact splitmix64 parity with libref) */
    {
        const int64_t M = 4, NC = 8;
        std::vector<int32_t> hci(M * NC);
        std::vector<float> hcv(M * NC);
        std::vector<RadSampleParams> hpr(M);
        std::memset(hpr.data(), 0, M * sizeof(RadSampleParams));
        for (int r = 0; r < M; ++r) {
            hpr[r].seed = 0xCAFEBABE12345678ull + static_cast<uint64_t>(r) * 97ull;
            hpr[r].pos  = static_cast<uint32_t>(r * 13 + 7);
            for (int c = 0; c < NC; ++c) {
                hci[r * NC + c] = (c < 6) ? (100 * r + c) : -1;
                hcv[r * NC + c] = (c < 6) ? (2.0f - 0.35f * c) : -std::numeric_limits<float>::infinity();
            }
        }
        std::vector<int32_t> htok_ref(M, -9), htok_bw(M, -9);
        RadParam p[] = { P_I("M", M), P_I("n_cand", NC) };
        RadTensor rt[] = { make_2d(hci.data(), RAD_I32, M, NC), make_2d(hcv.data(), RAD_F32, M, NC),
                           make_sample_params_tensor(hpr.data(), M), make_1d(htok_ref.data(), RAD_I32, M) };
        RadArgs ra { rt, 4, p, 2, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "sample_pick", ra);
        DevBuf dci(M * NC * 4), dcv(M * NC * 4), dpr(M * sizeof(RadSampleParams)), dtok(M * 4);
        ok = ok && dci.upload(hci.data()) && dcv.upload(hcv.data()) && dpr.upload(hpr.data());
        RadTensor bt[] = { make_2d(dci.ptr, RAD_I32, M, NC), make_2d(dcv.ptr, RAD_F32, M, NC),
                           make_sample_params_tensor(dpr.ptr, M), make_1d(dtok.ptr, RAD_I32, M) };
        RadArgs ba { bt, 4, p, 2, nullptr, 0, nullptr, 0, 1, -1, 0 };
        ok = ok && launch_bw_ok(bw, "bw_sample_pick", ba, s) && dtok.download(htok_bw.data());
        const bool eq = (htok_ref == htok_bw);
        report("sample_pick(splitmix64)", "sample_pick", ok && eq, eq ? 0.0 : 1.0, 0.0);
    }
}

/* ================================================================== 8. HATS / CAST v3+ */

void test_hc_ops(const LoadedPlugin& bw, const LoadedPlugin& ref, cudaStream_t s) {
    RadTensor empty {};

    /* 8a. hc_project (positive/negative on + conditional probe) */
    {
        const int64_t M = 4, N = 128, HC = 2, CS = 2;
        const int64_t cstride = ((16 + 2 * N + 15) & ~15ll);
        std::vector<uint16_t> hh_ref(M * HC * N), hh_bw;
        for (auto& v : hh_ref) v = rad_f32_to_bf16(rand_f32(1.0f));
        hh_bw = hh_ref;
        std::vector<float> hv(N);
        for (auto& v : hv) v = rand_f32(0.1f);
        std::vector<int32_t> hon = { 1, -1, 0, 2 };
        std::vector<int32_t> hcon = { (0 << 16) | 1, (1 << 16) | 1, 0, (2 << 16) | 1 };
        std::vector<float> hctbl(CS * cstride, 0.0f);
        for (int sl = 0; sl < CS; ++sl) {
            float* e = &hctbl[sl * cstride];
            e[0] = 3.0f; e[1] = -0.5f; e[2] = 0.0f; e[3] = 0.1f; e[4] = 0.0f; e[5] = 0.0f; e[6] = 0.0f; e[7] = 1.0f;
            for (int i = 0; i < 2 * N; ++i) e[16 + i] = rand_f32(0.1f);
        }
        std::vector<float> hcst_ref(2 * 256 * CS, 0.0f), hcst_bw(2 * 256 * CS, 0.0f);
        RadParam p[] = { P_I("M", M), P_I("n", N), P_I("hc", HC), P_F("scale", 0.25),
                         P_I("layer_idx", 3), P_I("cond_slots", CS), P_S("dtype", "bf16") };
        RadTensor rt[] = { make_2d(hh_ref.data(), RAD_BF16, M, HC * N), make_1d(hv.data(), RAD_F32, N),
                           make_1d(hon.data(), RAD_I32, M), make_1d(hcon.data(), RAD_I32, M),
                           make_1d(hctbl.data(), RAD_F32, CS * cstride), make_1d(hcst_ref.data(), RAD_F32, 2 * 256 * CS) };
        RadArgs ra { rt, 6, p, 7, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "hc_project", ra);
        DevBuf dh(hh_bw.size() * 2), dv(N * 4), don(M * 4), dcon(M * 4), dctbl(hctbl.size() * 4), dcst(hcst_bw.size() * 4);
        ok = ok && dh.upload(hh_bw.data()) && dv.upload(hv.data()) && don.upload(hon.data()) &&
             dcon.upload(hcon.data()) && dctbl.upload(hctbl.data()) && dcst.upload(hcst_bw.data());
        RadTensor bt[] = { make_2d(dh.ptr, RAD_BF16, M, HC * N), make_1d(dv.ptr, RAD_F32, N),
                           make_1d(don.ptr, RAD_I32, M), make_1d(dcon.ptr, RAD_I32, M),
                           make_1d(dctbl.ptr, RAD_F32, CS * cstride), make_1d(dcst.ptr, RAD_F32, 2 * 256 * CS) };
        RadArgs ba { bt, 6, p, 7, nullptr, 0, nullptr, 0, 1, -1, 0 };
        ok = ok && launch_bw_ok(bw, "bw_hc_project", ba, s) && dh.download(hh_bw.data()) && dcst.download(hcst_bw.data());
        const double err = std::max(max_abs_diff_bf16(hh_ref, hh_bw), max_abs_diff_f32(hcst_ref, hcst_bw));
        report("hc_project(cond_probe)", "hc_project", ok && err <= 2e-2, err, 2e-2);
    }

    /* 8b. hc_cast_route (full_stream + ood_rank=2 + whiten=2 + same-slot last-row-wins!) */
    {
        const int64_t M = 5, N = 64, HC = 4, R = 3, S = 16, ood_r = 2;
        const int64_t rw = HC * N;
        std::vector<uint16_t> hh(M * rw);
        for (auto& v : hh) v = rad_f32_to_bf16(rand_f32(1.0f));
        const int64_t rtbl_sz = (1 + R) * rw + 2 * R + (1 + ood_r * rw);
        std::vector<float> hrtbl(rtbl_sz);
        for (auto& v : hrtbl) v = rand_f32(0.5f);
        hrtbl[(1 + R) * rw + 2 * R] = 1e-4f; /* eps_ood */
        /* Rows 0 and 4 both target slot 1 -> row 4 MUST win deterministically! */
        std::vector<int32_t> hon = { (1 << 8) | 1, (2 << 8) | 1, (3 << 8) | 2, (4 << 8) | 1, (1 << 8) | 1 };
        std::vector<int32_t> hseq_ref(S, -1), hseq_bw(S, -1);
        std::vector<int32_t> htok_ref(M, -1), htok_bw(M, -1);
        std::vector<float>   hood_ref(S, -1.0f), hood_bw(S, -1.0f);
        RadParam p[] = { P_I("M", M), P_I("n", N), P_I("hc", HC), P_I("n_routes", R), P_I("max_slots", S),
                         P_F("min_margin", 0.0), P_F("soft_margin", 0.0), P_F("top2_min_score", -10.0),
                         P_I("ood_rank", ood_r), P_I("ood_whiten_mode", 2), P_I("router_full_stream", 1),
                         P_S("dtype", "bf16") };
        RadTensor rt[] = { make_2d(hh.data(), RAD_BF16, M, rw), make_1d(hrtbl.data(), RAD_F32, rtbl_sz),
                           make_1d(hon.data(), RAD_I32, M), make_1d(hseq_ref.data(), RAD_I32, S),
                           make_1d(htok_ref.data(), RAD_I32, M), make_1d(hood_ref.data(), RAD_F32, S) };
        RadArgs ra { rt, 6, p, 12, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "hc_cast_route", ra);
        DevBuf dh(hh.size() * 2), drtbl(hrtbl.size() * 4), don(M * 4), dseq(S * 4), dtok(M * 4), dood(S * 4);
        ok = ok && dh.upload(hh.data()) && drtbl.upload(hrtbl.data()) && don.upload(hon.data()) &&
             dseq.upload(hseq_bw.data()) && dtok.upload(htok_bw.data()) && dood.upload(hood_bw.data());
        RadTensor bt[] = { make_2d(dh.ptr, RAD_BF16, M, rw), make_1d(drtbl.ptr, RAD_F32, rtbl_sz),
                           make_1d(don.ptr, RAD_I32, M), make_1d(dseq.ptr, RAD_I32, S),
                           make_1d(dtok.ptr, RAD_I32, M), make_1d(dood.ptr, RAD_F32, S) };
        RadArgs ba { bt, 6, p, 12, nullptr, 0, nullptr, 0, 1, -1, 0 };
        ok = ok && launch_bw_ok(bw, "bw_hc_cast_route", ba, s) &&
             dseq.download(hseq_bw.data()) && dtok.download(htok_bw.data()) && dood.download(hood_bw.data());
        const double ood_err = max_abs_diff_f32(hood_ref, hood_bw);
        const bool eq = (hseq_ref == hseq_bw) && (htok_ref == htok_bw) && (ood_err <= 1e-4);
        report("hc_cast_route(ood+last_wins)", "hc_cast_route", ok && eq, ood_err, 1e-4);
    }

    /* 8c. hc_cast_add (all inject modes 0..4 + gate_tbl[0] < n_gates guard!) */
    {
        const int64_t M = 4, N = 64, HC = 4, R = 3, E = 3, S = 16, K_gates = 3;
        const int64_t rw = HC * N;
        std::vector<float> hdir(E * rw);
        for (auto& v : hdir) v = rand_f32(0.3f);
        std::vector<int32_t> hrmap = { 0, 0, 0, 1, 1, 1, 2, 2, 2 };
        std::vector<int32_t> hseq(S, 1);
        std::vector<int32_t> hon = { (0 << 8) | 4, (1 << 8) | 4, (2 << 8) | 4, (3 << 8) | 4 };
        /* gate_tbl[0] = 1 < K_gates=3, while gate_u has huge poison in gate 1 & 2! */
        std::vector<float> hgtbl(80 + (1 + K_gates) * N, 0.0f);
        hgtbl[0] = 1.0f;  /* only 1 active gate! */
        hgtbl[16 + 0] = 0.0f;  /* gate 0 -> expert 0 */
        hgtbl[16 + 4] = 1.0f;  /* gate 0 -> layer_lo = 1 */
        hgtbl[16 + 8] = 10.0f; /* gate 0 -> layer_hi = 10 */
        hgtbl[16 + 1] = 1.0f;  /* inactive gate 1 -> expert 1 (must be IGNORED!) */
        hgtbl[16 + 5] = 0.0f;
        hgtbl[16 + 9] = 10.0f;
        std::vector<float> hgu(M * K_gates, 0.0f);
        for (int r = 0; r < M; ++r) {
            hgu[r * K_gates + 0] = 0.75f;
            hgu[r * K_gates + 1] = 999.0f; /* poison if gate_tbl[0] is ignored! */
            hgu[r * K_gates + 2] = 999.0f;
        }
        double worst = 0.0;
        bool ok = true;
        for (int mode = 0; mode <= 4; ++mode) {
            std::vector<uint16_t> hh_ref(M * rw), hh_bw;
            for (auto& v : hh_ref) v = rad_f32_to_bf16(rand_f32(1.0f));
            hh_bw = hh_ref;
            RadParam p[] = { P_I("M", M), P_I("n", N), P_I("hc", HC), P_I("n_routes", R),
                             P_I("n_experts", E), P_I("max_slots", S), P_I("post_router", 1),
                             P_I("inject_mode", mode), P_F("target_proj", 0.15), P_I("layer_idx", 5),
                             P_I("n_gates", K_gates), P_S("dtype", "bf16") };
            RadTensor rt[] = { make_2d(hh_ref.data(), RAD_BF16, M, rw), make_1d(hdir.data(), RAD_F32, E * rw),
                               make_1d(hrmap.data(), RAD_I32, R * 3), make_1d(hseq.data(), RAD_I32, S),
                               make_1d(hon.data(), RAD_I32, M), empty,
                               make_2d(hgu.data(), RAD_F32, M, K_gates), make_1d(hgtbl.data(), RAD_F32, hgtbl.size()) };
            RadArgs ra { rt, 8, p, 12, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_ref_ok(ref, "hc_cast_add", ra);
            DevBuf dh(hh_bw.size() * 2), ddir(hdir.size() * 4), drmap(hrmap.size() * 4),
                   dseq(S * 4), don(M * 4), dgu(hgu.size() * 4), dgtbl(hgtbl.size() * 4);
            ok = ok && dh.upload(hh_bw.data()) && ddir.upload(hdir.data()) && drmap.upload(hrmap.data()) &&
                 dseq.upload(hseq.data()) && don.upload(hon.data()) && dgu.upload(hgu.data()) && dgtbl.upload(hgtbl.data());
            RadTensor bt[] = { make_2d(dh.ptr, RAD_BF16, M, rw), make_1d(ddir.ptr, RAD_F32, E * rw),
                               make_1d(drmap.ptr, RAD_I32, R * 3), make_1d(dseq.ptr, RAD_I32, S),
                               make_1d(don.ptr, RAD_I32, M), empty,
                               make_2d(dgu.ptr, RAD_F32, M, K_gates), make_1d(dgtbl.ptr, RAD_F32, hgtbl.size()) };
            RadArgs ba { bt, 8, p, 12, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_hc_cast_add", ba, s) && dh.download(hh_bw.data());
            worst = std::max(worst, max_abs_diff_bf16(hh_ref, hh_bw));
        }
        report("hc_cast_add(modes0..4+gtbl0)", "hc_cast_add", ok && worst <= 2e-2, worst, 2e-2);
    }

    /* 8d. hc_token_gate_eval (row_slot >= max_slots poisoned u_out MUST be zeroed + st_in immutable!) */
    {
        const int64_t M = 4, N = 64, HC = 2, K_gates = 2, S = 8;
        std::vector<uint16_t> hh(M * HC * N);
        for (auto& v : hh) v = rad_f32_to_bf16(rand_f32(1.0f));
        std::vector<float> hgtbl(80 + (1 + K_gates) * N, 0.0f);
        hgtbl[0] = static_cast<float>(K_gates);
        for (int k = 0; k < K_gates; ++k) {
            float* gp = &hgtbl[16 + k * 16];
            gp[0] = 0.0f; gp[1] = 0.5f; gp[2] = 0.8f; gp[3] = 0.2f; gp[4] = 0.05f;
            gp[5] = 0.9f; gp[6] = 1.0f; gp[7] = 0.0f; gp[8] = 2.0f; gp[9] = 0.0f;
            gp[10] = (k == 0) ? 0.0f : 1.0f; /* gate 0 soft-ramp, gate 1 PID */
            gp[11] = 0.1f;
        }
        for (size_t i = 80; i < hgtbl.size(); ++i) hgtbl[i] = rand_f32(0.2f);
        /* Row 0: slot 0 active; Row 1: slot 0 active (PID chain); Row 2: slot 99 >= max_slots!; Row 3: off */
        std::vector<int32_t> hon = { (0 << 8) | 1, (0 << 8) | 1, (99 << 8) | 1, 0 };
        std::vector<float> hst_orig(S * K_gates * 2, 0.125f);
        std::vector<float> hst_ref = hst_orig, hst_bw = hst_orig;
        std::vector<float> hsc_ref(M * K_gates, 77.0f), hsc_bw(M * K_gates, 77.0f);
        std::vector<float> hu_ref(M * K_gates, 88.0f),  hu_bw(M * K_gates, 88.0f);
        RadParam p[] = { P_I("M", M), P_I("n", N), P_I("hc", HC), P_I("n_gates", K_gates),
                         P_I("max_slots", S), P_S("dtype", "bf16") };
        RadTensor rt[] = { make_2d(hh.data(), RAD_BF16, M, HC * N), make_1d(hgtbl.data(), RAD_F32, hgtbl.size()),
                           make_1d(hon.data(), RAD_I32, M), make_1d(hst_ref.data(), RAD_F32, hst_ref.size()),
                           make_2d(hsc_ref.data(), RAD_F32, M, K_gates), make_2d(hu_ref.data(), RAD_F32, M, K_gates) };
        RadArgs ra { rt, 6, p, 6, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "hc_token_gate_eval", ra);
        DevBuf dh(hh.size() * 2), dgtbl(hgtbl.size() * 4), don(M * 4), dst(hst_bw.size() * 4),
               dsc(hsc_bw.size() * 4), du(hu_bw.size() * 4);
        ok = ok && dh.upload(hh.data()) && dgtbl.upload(hgtbl.data()) && don.upload(hon.data()) &&
             dst.upload(hst_bw.data()) && dsc.upload(hsc_bw.data()) && du.upload(hu_bw.data());
        RadTensor bt[] = { make_2d(dh.ptr, RAD_BF16, M, HC * N), make_1d(dgtbl.ptr, RAD_F32, hgtbl.size()),
                           make_1d(don.ptr, RAD_I32, M), make_1d(dst.ptr, RAD_F32, hst_bw.size()),
                           make_2d(dsc.ptr, RAD_F32, M, K_gates), make_2d(du.ptr, RAD_F32, M, K_gates) };
        RadArgs ba { bt, 6, p, 6, nullptr, 0, nullptr, 0, 1, -1, 0 };
        ok = ok && launch_bw_ok(bw, "bw_hc_token_gate_eval", ba, s) &&
             dsc.download(hsc_bw.data()) && du.download(hu_bw.data()) && dst.download(hst_bw.data());
        const double err = std::max(max_abs_diff_f32(hsc_ref, hsc_bw), max_abs_diff_f32(hu_ref, hu_bw));
        const bool st_immutable = (hst_bw == hst_orig) && (hu_bw[2 * K_gates] == 0.0f);
        report("hc_token_gate_eval(oob+PID)", "hc_token_gate_eval", ok && st_immutable && err <= 1e-4, err, 1e-4);
    }
}

/* ================================================================== 9. CUDA Event Error Hygiene */

void test_cuda_event_error_hygiene(const LoadedPlugin& bw, cudaStream_t s) {
    /* Trigger a real cudaErrorNotReady via cudaEventQuery, drain it via cudaGetLastError(),
     * and verify a subsequent libbw kernel launch succeeds cleanly. */
    cudaEvent_t ev = nullptr;
    bool ok = (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) == cudaSuccess);
    DevBuf da(1024 * 2), db(1024 * 2), dy(1024 * 2);
    ok = ok && da.ok && db.ok && dy.ok;
    if (ok) {
        /* Queue a small memset + event record, then poll immediately. */
        cudaMemsetAsync(da.ptr, 0, 1024 * 2, s);
        cudaEventRecord(ev, s);
        cudaError_t q = cudaEventQuery(ev);
        if (q == cudaErrorNotReady) (void)cudaGetLastError();
        /* Also test libbw's own stale-error drain if an unchecked cudaErrorNotReady was left pending. */
        RadParam p[] = { P_I("M", 4), P_I("n", 256), P_S("dtype", "bf16") };
        RadTensor bt[] = { make_2d(da.ptr, RAD_BF16, 4, 256), make_2d(db.ptr, RAD_BF16, 4, 256),
                           make_2d(dy.ptr, RAD_BF16, 4, 256) };
        RadArgs ba { bt, 3, p, 3, nullptr, 0, nullptr, 0, 1, -1, 0 };
        ok = launch_bw_ok(bw, "bw_add", ba, s);
    }
    if (ev) cudaEventDestroy(ev);
    report("cuda_event_error_hygiene", nullptr, ok, ok ? 0.0 : 1.0, 0.0);
}

}  /* namespace */

int main(int argc, char** argv) {
    bool catalogue_only = false;
    bool require_gpu    = false;
    const char* bw_path  = nullptr;
    const char* ref_path = nullptr;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--catalogue-only") == 0) {
            catalogue_only = true;
        } else if (std::strcmp(argv[i], "--require-gpu") == 0) {
            require_gpu = true;
        } else if (!bw_path) {
            bw_path = argv[i];
        } else if (!ref_path) {
            ref_path = argv[i];
        }
    }
    if (!bw_path) {
        std::fprintf(stderr, "usage: %s [--catalogue-only|--require-gpu] <libbw.so> [libref.so]\n", argv[0]);
        return 2;
    }

    LoadedPlugin bw;
    if (!bw.load(bw_path)) return 1;
    std::printf("libbw loaded: %s v%s (target=%s, schemas=%d, kernels=%d)\n",
                bw.info->name, bw.info->version, bw.info->build_target,
                bw.schema_count(), bw.kernel_count());
    for (int i = 0; i < bw.kernel_count(); ++i) {
        const RadKernelInfo* k = bw.kernel_at(i);
        std::printf("  [%2d] %-24s op=%-20s prio=%d\n", i, k->name, k->op, k->priority);
    }
    if (catalogue_only) return 0;

    if (!ref_path) {
        std::fprintf(stderr, "libref.so path required for live GPU parity checks\n");
        return 2;
    }
    LoadedPlugin ref;
    if (!ref.load(ref_path)) return 1;

    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        if (require_gpu) {
            std::fprintf(stderr, "FAIL: --require-gpu set but no CUDA GPU is visible!\n");
            return 1;
        }
        std::printf("No CUDA GPU visible -- skipping live GPU parity checks (exit 77)\n");
        return 77;
    }
    cudaDeviceProp p {};
    if (cudaGetDeviceProperties(&p, 0) != cudaSuccess) {
        std::fprintf(stderr, "cudaGetDeviceProperties(0) failed\n");
        return 1;
    }
    size_t freeb = 0, totalb = 0;
    if (cudaMemGetInfo(&freeb, &totalb) != cudaSuccess) {
        std::fprintf(stderr, "cudaMemGetInfo failed\n");
        return 1;
    }
    std::printf("GPU 0: %s (sm_%d%d, %d SMs, %.2f / %.2f GiB free)\n",
                p.name, p.major, p.minor, p.multiProcessorCount,
                static_cast<double>(freeb) / (1024.0 * 1024.0 * 1024.0),
                static_cast<double>(totalb) / (1024.0 * 1024.0 * 1024.0));
    if (bw.open_fn && bw.open_fn() != RAD_OK) {
        std::fprintf(stderr, "FAIL: libbw rad_plugin_open() refused GPU (sm_%d%d < sm_120?)\n", p.major, p.minor);
        return 1;
    }

    cudaStream_t s = nullptr;
    if (cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess) {
        std::fprintf(stderr, "cudaStreamCreateWithFlags failed\n");
        return 1;
    }

    test_norms(bw, ref, s);
    test_elem(bw, ref, s);
    test_rope_and_kv(bw, ref, s);
    test_attn_paged(bw, ref, s);
    test_gemm_and_logits(bw, ref, s);
    test_dequant_w4(bw, ref, s);
    test_sampling(bw, ref, s);
    test_hc_ops(bw, ref, s);
    test_cuda_event_error_hygiene(bw, s);

    /* Assert 100% op coverage: every registered kernel in libbw MUST have been exercised! */
    bool full_cov = true;
    for (int i = 0; i < bw.kernel_count(); ++i) {
        const RadKernelInfo* k = bw.kernel_at(i);
        if (k && k->op && g_tested_ops.find(k->op) == g_tested_ops.end()) {
            fail_msg("coverage_check", (std::string("untested registered op: ") + k->op).c_str());
            full_cov = false;
        }
    }
    if (full_cov) report("coverage_100pct_registered_ops", nullptr, true, 0.0, 0.0);

    cudaStreamDestroy(s);
    std::printf("bw_selftest summary: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
