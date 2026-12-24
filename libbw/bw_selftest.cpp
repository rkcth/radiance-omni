/* bw_selftest.cpp -- comprehensive live Blackwell (sm_120) parity harness comparing
 * libbw.so directly against libref.so on every registered kernel and adversarial edge case.
 *
 * Works cleanly on BOTH:
 *   - NVIDIA RTX PRO 6000 (96 GB, GB202, sm_120)
 *   - NVIDIA RTX 5070 Ti  (16 GB GDDR7, GB203, sm_120)
 *
 * Also supports `--cpu-dry-run` (even on CPU-only builds without CUDA) to execute every
 * libref oracle call, buffer-size check, non-no-op assertion, and expected-value assertion
 * locally before touching GPU hardware.
 *
 * Usage:
 *   bw_selftest [--require-gpu] <path/to/libbw.so> <path/to/libref.so>
 *   bw_selftest --cpu-dry-run <path/to/libbw_or_probe.so> <path/to/libref.so>
 *   bw_selftest --catalogue-only <path/to/libbw_or_probe.so>
 */
#include "rad_abi.h"
#include "rad_plugin.h"
#include "rad_sample.h"
#include "rad_spechub.h"
#include "rad_mtp_rrs.h"
#include "rad_mtp_block.h"
#include "rad_mtp_traversal.h"
#include "bw_iqr.h"
#include "bw_ktqi.h"
#include "bw_ktqi_moe.h"
#include "embed_ktqi.h"
#include "embed_tq.h"
#include "embed_packed.h"
#include "ktq_hpack.h"
#include "ktqi_decode.h"
#include "ktq_decode.h"

#if defined(RAD_HAVE_CUDA) && RAD_HAVE_CUDA
#include <cuda.h>
#include <cuda_runtime.h>
#else
typedef void* cudaStream_t;
#endif

#include <dlfcn.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <limits>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;
bool g_dry_run = false;
std::set<std::string> g_tested_ops;
std::set<std::string> g_tested_kernels;

void fail_msg(const char* name, const char* reason) {
    ++g_fail;
    std::printf("  FAIL  %-38s %s\n", name, reason);
}

void report(const char* name, const char* op_tag, bool ok, double err, double tol) {
    if (op_tag && *op_tag) g_tested_ops.insert(op_tag);
    if (ok) {
        ++g_pass;
        std::printf("  PASS  %-38s metric=%.3e (tol=%.1e)\n", name, err, tol);
    } else {
        ++g_fail;
        std::printf("  FAIL  %-38s metric=%.3e (tol=%.1e)\n", name, err, tol);
    }
    std::fflush(stdout);
}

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
    uint64_t (*mla_lt_hits_fn)(void) = nullptr;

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
        mla_lt_hits_fn   = reinterpret_cast<uint64_t (*)(void)>(dlsym(handle, "bw_mla_lt_hits"));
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

float i32_as_f32(int32_t v) {
    float f = 0.0f;
    std::memcpy(&f, &v, sizeof(f));
    return f;
}
int32_t f32_as_i32(float f) {
    int32_t v = 0;
    std::memcpy(&v, &f, sizeof(v));
    return v;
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

/* Exact BF16 ULP magnitude at |x| (7 mantissa bits -> 2^(exp - 7), min subnormal 2^-133). */
double bf16_ulp(float x) {
    const float ax = std::fabs(x);
    if (!std::isfinite(ax)) return std::numeric_limits<double>::infinity();
    if (ax == 0.0f) return std::ldexp(1.0, -133);
    int e = 0;
    (void)std::frexp(ax, &e);
    const int u_exp = std::max(e - 8, -133);
    return std::ldexp(1.0, u_exp);
}

/* Returns max normalized error `|ref - bw| / max(abs_floor, max_ulps * bf16_ulp(ref))` (<= 1.0 passes). */
double bf16_ulp_check(const std::vector<uint16_t>& ref_v, const std::vector<uint16_t>& bw_v,
                      double max_ulps = 2.0, double abs_floor = 1e-4) {
    if (ref_v.size() != bw_v.size()) return std::numeric_limits<double>::infinity();
    double worst = 0.0;
    for (size_t i = 0; i < ref_v.size(); ++i) {
        const float fa = rad_bf16_to_f32(ref_v[i]);
        const float fb = rad_bf16_to_f32(bw_v[i]);
        if (std::isnan(fa) != std::isnan(fb)) return std::numeric_limits<double>::infinity();
        if (std::isnan(fa) || fa == fb) continue;
        if (std::isinf(fa) || std::isinf(fb)) return std::numeric_limits<double>::infinity();
        const double diff = std::fabs(static_cast<double>(fa) - static_cast<double>(fb));
        const double allowed = std::max(abs_floor, max_ulps * bf16_ulp(fa));
        const double ratio = (allowed > 0.0) ? (diff / allowed) : (diff > 0.0 ? std::numeric_limits<double>::infinity() : 0.0);
        if (ratio > worst) worst = ratio;
    }
    return worst;
}

double max_abs_diff_bf16(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
    if (a.size() != b.size()) return std::numeric_limits<double>::infinity();
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const float fa = rad_bf16_to_f32(a[i]);
        const float fb = rad_bf16_to_f32(b[i]);
        if (std::isnan(fa) != std::isnan(fb)) return std::numeric_limits<double>::infinity();
        if (std::isnan(fa) || fa == fb) continue;
        if (std::isinf(fa) || std::isinf(fb)) return std::numeric_limits<double>::infinity();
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

double f32_rel_check(const std::vector<float>& ref_v, const std::vector<float>& bw_v,
                     double rel_tol = 5e-3, double abs_floor = 1e-3) {
    if (ref_v.size() != bw_v.size()) return std::numeric_limits<double>::infinity();
    double worst = 0.0;
    for (size_t i = 0; i < ref_v.size(); ++i) {
        if (std::isnan(ref_v[i]) != std::isnan(bw_v[i])) return std::numeric_limits<double>::infinity();
        if (std::isnan(ref_v[i])) continue;
        const double diff = std::fabs(static_cast<double>(ref_v[i]) - static_cast<double>(bw_v[i]));
        const double allowed = std::max(abs_floor, rel_tol * std::fabs(static_cast<double>(ref_v[i])));
        const double ratio = diff / allowed;
        if (ratio > worst) worst = ratio;
    }
    return worst;
}

struct DevBuf {
    void* ptr = nullptr;
    size_t sz = 0;
    bool ok = true;
    explicit DevBuf(size_t bytes) : sz(bytes) {
        if (g_dry_run || bytes == 0) return;
#if defined(RAD_HAVE_CUDA) && RAD_HAVE_CUDA
        cudaError_t ce = cudaMalloc(&ptr, bytes);
        if (ce != cudaSuccess) {
            std::fprintf(stderr, "cudaMalloc(%zu) failed: %s\n", bytes, cudaGetErrorString(ce));
            ok = false;
        } else {
            /* Pre-poison every device buffer with 0xCD so silent no-op kernels cannot pass. */
            ce = cudaMemset(ptr, 0xCD, bytes);
            if (ce == cudaSuccess) ce = cudaStreamSynchronize(0);
            if (ce != cudaSuccess) ok = false;
        }
#endif
    }
    ~DevBuf() {
#if defined(RAD_HAVE_CUDA) && RAD_HAVE_CUDA
        if (ptr) cudaFree(ptr);
#endif
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;

    bool upload(const void* src) {
        if (g_dry_run || sz == 0) return ok;
#if defined(RAD_HAVE_CUDA) && RAD_HAVE_CUDA
        if (!ok) return false;
        cudaError_t ce = cudaMemcpy(ptr, src, sz, cudaMemcpyHostToDevice);
        if (ce == cudaSuccess) ce = cudaStreamSynchronize(0);
        if (ce != cudaSuccess) { ok = false; return false; }
        return true;
#else
        (void)src;
        return false;
#endif
    }
    bool download(void* dst) const {
        if (g_dry_run || sz == 0) return ok;
#if defined(RAD_HAVE_CUDA) && RAD_HAVE_CUDA
        if (!ok) return false;
        cudaError_t ce = cudaMemcpy(dst, ptr, sz, cudaMemcpyDeviceToHost);
        return ce == cudaSuccess;
#else
        (void)dst;
        return false;
#endif
    }
};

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
    g_tested_kernels.insert(kname);
    if (g_dry_run) return true;
#if defined(RAD_HAVE_CUDA) && RAD_HAVE_CUDA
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
#else
    (void)ba; (void)s;
    return false;
#endif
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
        bool ok = launch_ref_ok(ref, "rmsnorm", ra) && (hy_ref != hx);
        if (g_dry_run) {
            ok = ok && (bw.find_kernel("bw_rmsnorm") != nullptr);
            report("rmsnorm(f32_w,bf16_x,wadd)[dry]", "rmsnorm", ok, 0.0, 1.0);
        } else {
            DevBuf dx(M * N * 2), dw(N * 4), dy(M * N * 2);
            ok = ok && dx.upload(hx.data()) && dw.upload(hw.data());
            RadTensor bt[] = { make_2d(dx.ptr, RAD_BF16, M, N), make_1d(dw.ptr, RAD_F32, N),
                               make_2d(dy.ptr, RAD_BF16, M, N) };
            RadArgs ba { bt, 3, p, 6, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_rmsnorm", ba, s) && dy.download(hy_bw.data());
            const double ratio = bf16_ulp_check(hy_ref, hy_bw, 2.0, 1e-4);
            report("rmsnorm(f32_w,bf16_x,wadd)", "rmsnorm", ok && ratio <= 1.0, ratio, 1.0);
        }
    }

    /* 1b. rmsnorm: strided QKV slice (P0-1 fixed: rank-3 oracle [T, H, D] with stride0=pitch;
     * verify BOTH rank-3 and rank-2 strided bw_rmsnorm against it, plus contiguous rank-2 [T, H*D]). */
    {
        const int64_t T = 4, H = 4, D = 64, pitch = 12 * D;
        std::vector<uint16_t> hqkv_orig(T * pitch);
        for (auto& v : hqkv_orig) v = rad_f32_to_bf16(rand_f32(1.5f));
        std::vector<uint16_t> hqkv_ref = hqkv_orig;
        std::vector<float> hw(D);
        for (auto& v : hw) v = rand_f32(0.5f) + 1.0f;
        RadParam p[] = { P_I("M", T * H), P_I("n", D), P_F("eps", 1e-6), P_S("dtype", "bf16") };
        /* Rank-3 view: shape=[T, H, D], stride=[pitch, D, 1] -> libref honors stride[0]=pitch! */
        RadTensor rt[] = { make_3d(hqkv_ref.data(), RAD_BF16, T, H, D, pitch, D),
                           make_1d(hw.data(), RAD_F32, D),
                           make_3d(hqkv_ref.data(), RAD_BF16, T, H, D, pitch, D) };
        RadArgs ra { rt, 3, p, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "rmsnorm", ra) && (hqkv_ref != hqkv_orig);
        /* Verify K/V padding region [H*D .. pitch-1] in token 0 was untouched by libref! */
        for (int64_t j = H * D; j < pitch; ++j) {
            if (hqkv_ref[j] != hqkv_orig[j]) ok = false;
        }
        /* Also test contiguous rank-2 [T, H*D] per-head norm (arch/common/rad_block_attn.h). */
        std::vector<uint16_t> hcont_orig(T * H * D), hcont_ref;
        for (auto& v : hcont_orig) v = rad_f32_to_bf16(rand_f32(1.5f));
        hcont_ref = hcont_orig;
        RadTensor rtc[] = { make_2d(hcont_ref.data(), RAD_BF16, T, H * D),
                            make_1d(hw.data(), RAD_F32, D),
                            make_2d(hcont_ref.data(), RAD_BF16, T, H * D) };
        RadArgs rac { rtc, 3, p, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
        ok = ok && launch_ref_ok(ref, "rmsnorm", rac) && (hcont_ref != hcont_orig);

        if (g_dry_run) {
            report("rmsnorm(strided_r3+r2+cont)[dry]", "rmsnorm", ok, 0.0, 1.0);
        } else {
            std::vector<uint16_t> hqkv_bw3(T * pitch), hqkv_bw2(T * pitch), hcont_bw(T * H * D);
            DevBuf dqkv(T * pitch * 2), dcont(T * H * D * 2), dw(D * 4);
            ok = ok && dw.upload(hw.data());

            /* Rank-3 strided */
            ok = ok && dqkv.upload(hqkv_orig.data());
            RadTensor bt3[] = { make_3d(dqkv.ptr, RAD_BF16, T, H, D, pitch, D),
                                make_1d(dw.ptr, RAD_F32, D),
                                make_3d(dqkv.ptr, RAD_BF16, T, H, D, pitch, D) };
            RadArgs ba3 { bt3, 3, p, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_rmsnorm", ba3, s) && dqkv.download(hqkv_bw3.data());

            /* Rank-2 strided */
            ok = ok && dqkv.upload(hqkv_orig.data());
            RadTensor bt2[] = { make_2d(dqkv.ptr, RAD_BF16, T, H * D, pitch),
                                make_1d(dw.ptr, RAD_F32, D),
                                make_2d(dqkv.ptr, RAD_BF16, T, H * D, pitch) };
            RadArgs ba2 { bt2, 3, p, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_rmsnorm", ba2, s) && dqkv.download(hqkv_bw2.data());

            /* Contiguous rank-2 */
            ok = ok && dcont.upload(hcont_orig.data());
            RadTensor btc[] = { make_2d(dcont.ptr, RAD_BF16, T, H * D),
                                make_1d(dw.ptr, RAD_F32, D),
                                make_2d(dcont.ptr, RAD_BF16, T, H * D) };
            RadArgs bac { btc, 3, p, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_rmsnorm", bac, s) && dcont.download(hcont_bw.data());

            const double r3 = bf16_ulp_check(hqkv_ref, hqkv_bw3, 2.0, 1e-4);
            const double r2 = bf16_ulp_check(hqkv_ref, hqkv_bw2, 2.0, 1e-4);
            const double rc = bf16_ulp_check(hcont_ref, hcont_bw, 2.0, 1e-4);
            const double worst = std::max({ r3, r2, rc });
            report("rmsnorm(strided_r3+r2+cont)", "rmsnorm", ok && worst <= 1.0, worst, 1.0);
        }
    }

    /* 1c. rmsnorm_add (F32 weight + BF16 x/residual + wadd=1) */
    {
        const int64_t M = 6, N = 192;
        std::vector<uint16_t> hx(M * N), hres(M * N), hy_ref(M * N, 0x1234), hro_ref(M * N, 0x1234),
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
        bool ok = launch_ref_ok(ref, "rmsnorm_add", ra) && (hy_ref != hx);
        if (g_dry_run) {
            report("rmsnorm_add(f32_w,bf16)[dry]", "rmsnorm_add", ok, 0.0, 1.0);
        } else {
            DevBuf dx(M * N * 2), dres(M * N * 2), dw(N * 4), dy(M * N * 2), dro(M * N * 2);
            ok = ok && dx.upload(hx.data()) && dres.upload(hres.data()) && dw.upload(hw.data());
            RadTensor bt[] = { make_2d(dx.ptr, RAD_BF16, M, N), make_2d(dres.ptr, RAD_BF16, M, N),
                               make_1d(dw.ptr, RAD_F32, N),
                               make_2d(dy.ptr, RAD_BF16, M, N), make_2d(dro.ptr, RAD_BF16, M, N) };
            RadArgs ba { bt, 5, p, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_rmsnorm_add", ba, s) && dy.download(hy_bw.data()) && dro.download(hro_bw.data());
            const double worst = std::max(bf16_ulp_check(hy_ref, hy_bw, 2.0, 1e-4),
                                          bf16_ulp_check(hro_ref, hro_bw, 1.0, 1e-4));
            report("rmsnorm_add(f32_w,bf16)", "rmsnorm_add", ok && worst <= 1.0, worst, 1.0);
        }
    }

    /* 1d. layernorm (F32 gain + F32 bias + BF16 act) */
    {
        const int64_t M = 6, N = 192;
        std::vector<uint16_t> hx(M * N), hy_ref(M * N, 0x1234), hy_bw(M * N);
        std::vector<float> hw(N), hb(N);
        for (auto& v : hx) v = rad_f32_to_bf16(rand_f32(2.0f));
        for (auto& v : hw) v = rand_f32(0.5f) + 1.0f;
        for (auto& v : hb) v = rand_f32(0.3f);
        RadParam p[] = { P_I("M", M), P_I("n", N), P_F("eps", 1e-5), P_S("dtype", "bf16") };
        RadTensor rt[] = { make_2d(hx.data(), RAD_BF16, M, N), make_1d(hw.data(), RAD_F32, N),
                           make_1d(hb.data(), RAD_F32, N), make_2d(hy_ref.data(), RAD_BF16, M, N) };
        RadArgs ra { rt, 4, p, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "layernorm", ra) && (hy_ref != hx);
        if (g_dry_run) {
            report("layernorm(f32_wb,bf16)[dry]", "layernorm", ok, 0.0, 1.0);
        } else {
            DevBuf dx(M * N * 2), dw(N * 4), db(N * 4), dy(M * N * 2);
            ok = ok && dx.upload(hx.data()) && dw.upload(hw.data()) && db.upload(hb.data());
            RadTensor bt[] = { make_2d(dx.ptr, RAD_BF16, M, N), make_1d(dw.ptr, RAD_F32, N),
                               make_1d(db.ptr, RAD_F32, N), make_2d(dy.ptr, RAD_BF16, M, N) };
            RadArgs ba { bt, 4, p, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_layernorm", ba, s) && dy.download(hy_bw.data());
            const double ratio = bf16_ulp_check(hy_ref, hy_bw, 2.0, 1e-4);
            report("layernorm(f32_wb,bf16)", "layernorm", ok && ratio <= 1.0, ratio, 1.0);
        }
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
        if (g_dry_run) {
            report("add(div=2,bcast)[dry]", "add", ok, 0.0, 0.0);
        } else {
            DevBuf da(M * N * 2), db(N * 2), dy(M * N * 2);
            ok = ok && da.upload(ha.data()) && db.upload(hb.data());
            RadTensor bt[] = { make_2d(da.ptr, RAD_BF16, M, N), make_1d(db.ptr, RAD_BF16, N),
                               make_2d(dy.ptr, RAD_BF16, M, N) };
            RadArgs ba { bt, 3, p, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_add", ba, s) && dy.download(hy_bw.data());
            const double err = max_abs_diff_bf16(hy_ref, hy_bw);
            report("add(div=2,bcast)", "add", ok && err == 0.0, err, 0.0);
        }
    }

    /* 2b. mul */
    {
        RadParam p[] = { P_I("M", M), P_I("n", N), P_S("dtype", "bf16") };
        RadTensor rt[] = { make_2d(ha.data(), RAD_BF16, M, N), make_2d(hb.data(), RAD_BF16, M, N),
                           make_2d(hy_ref.data(), RAD_BF16, M, N) };
        RadArgs ra { rt, 3, p, 3, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "mul", ra);
        if (g_dry_run) {
            report("mul(bf16)[dry]", "mul", ok, 0.0, 0.0);
        } else {
            DevBuf da(M * N * 2), db(M * N * 2), dy(M * N * 2);
            ok = ok && da.upload(ha.data()) && db.upload(hb.data());
            RadTensor bt[] = { make_2d(da.ptr, RAD_BF16, M, N), make_2d(db.ptr, RAD_BF16, M, N),
                               make_2d(dy.ptr, RAD_BF16, M, N) };
            RadArgs ba { bt, 3, p, 3, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_mul", ba, s) && dy.download(hy_bw.data());
            const double err = max_abs_diff_bf16(hy_ref, hy_bw);
            report("mul(bf16)", "mul", ok && err == 0.0, err, 0.0);
        }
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
        if (g_dry_run) {
            report("mul_weight(f32_w,bf16)[dry]", "mul_weight", ok, 0.0, 1.0);
        } else {
            DevBuf da(M * N * 2), dw(N * 4), dy(M * N * 2);
            ok = ok && da.upload(ha.data()) && dw.upload(hw.data());
            RadTensor bt[] = { make_2d(da.ptr, RAD_BF16, M, N), make_1d(dw.ptr, RAD_F32, N),
                               make_2d(dy.ptr, RAD_BF16, M, N) };
            RadArgs ba { bt, 3, p, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_mul_weight", ba, s) && dy.download(hy_bw.data());
            const double ratio = bf16_ulp_check(hy_ref, hy_bw, 1.0, 1e-4);
            report("mul_weight(f32_w,bf16)", "mul_weight", ok && ratio <= 1.0, ratio, 1.0);
        }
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
        if (g_dry_run) {
            report("scale_rows(sigmoid+add)[dry]", "scale_rows", ok, 0.0, 1.0);
        } else {
            DevBuf dx(M * N * 2), ds(M * 4), dadd(M * N * 2), dy(M * N * 2);
            ok = ok && dx.upload(ha.data()) && ds.upload(hs.data()) && dadd.upload(hb.data());
            RadTensor bt[] = { make_2d(dx.ptr, RAD_BF16, M, N), make_1d(ds.ptr, RAD_F32, M),
                               make_2d(dadd.ptr, RAD_BF16, M, N), make_2d(dy.ptr, RAD_BF16, M, N) };
            RadArgs ba { bt, 4, p, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_scale_rows", ba, s) && dy.download(hy_bw.data());
            const double ratio = bf16_ulp_check(hy_ref, hy_bw, 2.0, 1e-4);
            report("scale_rows(sigmoid+add)", "scale_rows", ok && ratio <= 1.0, ratio, 1.0);
        }
    }

    /* 2e. silu_mul, swiglu_clamped, gelu_mul (BF16 ULP-relative tolerance!) */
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
            if (g_dry_run) {
                report(ops[i], ops[i], ok, 0.0, 1.0);
            } else {
                RadTensor bt[] = { make_2d(dgu.ptr, RAD_BF16, M, 2 * N), make_2d(dy.ptr, RAD_BF16, M, N) };
                RadArgs ba { bt, 2, p, np, nullptr, 0, nullptr, 0, 1, -1, 0 };
                ok = ok && launch_bw_ok(bw, kns[i], ba, s) && dy.download(hy_bw.data());
                const double ratio = bf16_ulp_check(hy_ref, hy_bw, 2.0, 1e-4);
                report(ops[i], ops[i], ok && ratio <= 1.0, ratio, 1.0);
            }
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
            if (!g_dry_run) {
                RadTensor bt[] = { make_2d(da.ptr, RAD_BF16, M, N), make_2d(db.ptr, RAD_BF16, M, N),
                                   make_2d(dy.ptr, RAD_BF16, M, N) };
                RadArgs ba { bt, 3, p, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
                ok = ok && launch_bw_ok(bw, "bw_act_mul", ba, s) && dy.download(hy_bw.data());
                worst = std::max(worst, bf16_ulp_check(hy_ref, hy_bw, 2.0, 1e-4));
            }
        }
        report("act_mul(all_6_acts)", "act_mul", ok && worst <= 1.0, worst, 1.0);
    }

    /* 2g. lerp_sigmoid */
    {
        std::vector<uint16_t> hw = { rad_f32_to_bf16(0.35f) };
        RadParam p[] = { P_I("M", M), P_I("n", N), P_S("dtype", "bf16") };
        RadTensor rt[] = { make_2d(ha.data(), RAD_BF16, M, N), make_2d(hb.data(), RAD_BF16, M, N),
                           make_1d(hw.data(), RAD_BF16, 1), make_2d(hy_ref.data(), RAD_BF16, M, N) };
        RadArgs ra { rt, 4, p, 3, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "lerp_sigmoid", ra);
        if (g_dry_run) {
            report("lerp_sigmoid(Ripple)[dry]", "lerp_sigmoid", ok, 0.0, 1.0);
        } else {
            DevBuf da(M * N * 2), db(M * N * 2), dw(2), dy(M * N * 2);
            ok = ok && da.upload(ha.data()) && db.upload(hb.data()) && dw.upload(hw.data());
            RadTensor bt[] = { make_2d(da.ptr, RAD_BF16, M, N), make_2d(db.ptr, RAD_BF16, M, N),
                               make_1d(dw.ptr, RAD_BF16, 1), make_2d(dy.ptr, RAD_BF16, M, N) };
            RadArgs ba { bt, 4, p, 3, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_lerp_sigmoid", ba, s) && dy.download(hy_bw.data());
            const double ratio = bf16_ulp_check(hy_ref, hy_bw, 2.0, 1e-4);
            report("lerp_sigmoid(Ripple)", "lerp_sigmoid", ok && ratio <= 1.0, ratio, 1.0);
        }
    }

    /* 2h. embed_lookup (wscale=2.5 MUST NOT rescale, mult=1.25, vocab_offset=4) */
    {
        const int64_t V = 32;
        std::vector<int32_t> htok = { 0, 4, 7, 15, 35, 36 };
        std::vector<uint16_t> hwte(V * N);
        for (auto& v : hwte) v = rad_f32_to_bf16(rand_f32(1.0f));
        RadParam p[] = { P_I("M", M), P_I("n_embd", N), P_I("n_vocab", V), P_S("dtype", "bf16"),
                         P_I("vocab_offset", 4), P_F("wscale", 2.5), P_F("mult", 1.25) };
        RadTensor rt[] = { make_1d(htok.data(), RAD_I32, M), make_2d(hwte.data(), RAD_BF16, V, N),
                           make_2d(hy_ref.data(), RAD_BF16, M, N) };
        RadArgs ra { rt, 3, p, 7, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "embed_lookup", ra);
        if (g_dry_run) {
            report("embed_lookup(wscale_no_mul)[dry]", "embed_lookup", ok, 0.0, 0.0);
        } else {
            DevBuf dtok(M * 4), dwte(V * N * 2), dy(M * N * 2);
            ok = ok && dtok.upload(htok.data()) && dwte.upload(hwte.data());
            RadTensor bt[] = { make_1d(dtok.ptr, RAD_I32, M), make_2d(dwte.ptr, RAD_BF16, V, N),
                               make_2d(dy.ptr, RAD_BF16, M, N) };
            RadArgs ba { bt, 3, p, 7, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_embed_lookup", ba, s) && dy.download(hy_bw.data());
            const double err = max_abs_diff_bf16(hy_ref, hy_bw);
            report("embed_lookup(wscale_no_mul)", "embed_lookup", ok && err == 0.0, err, 0.0);
        }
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
        if (g_dry_run) {
            report("gather_rows(neg_idx_zero)[dry]", "gather_rows", ok, 0.0, 0.0);
        } else {
            DevBuf dx(SR * N * 2), didx(M * 4), dy(M * N * 2);
            ok = ok && dx.upload(hx.data()) && didx.upload(hidx.data());
            RadTensor bt[] = { make_2d(dx.ptr, RAD_BF16, SR, N), make_1d(didx.ptr, RAD_I32, M),
                               make_2d(dy.ptr, RAD_BF16, M, N) };
            RadArgs ba { bt, 3, p, 3, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_gather_rows", ba, s) && dy.download(hy_bw.data());
            const double err = max_abs_diff_bf16(hy_ref, hy_bw);
            report("gather_rows(neg_idx_zero)", "gather_rows", ok && err == 0.0, err, 0.0);
        }
    }

    /* 2j. cast (bf16 -> fp8_e4m3 exact bit parity) */
    {
        std::vector<uint8_t> hfp8_ref(M * N), hfp8_bw(M * N);
        RadParam p1[] = { P_I("M", M), P_I("n", N), P_S("from", "bf16"), P_S("to", "fp8_e4m3") };
        RadTensor rt1[] = { make_2d(ha.data(), RAD_BF16, M, N), make_2d(hfp8_ref.data(), RAD_F8E4M3, M, N) };
        RadArgs ra1 { rt1, 2, p1, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "cast", ra1);
        if (g_dry_run) {
            report("cast(bf16->fp8_e4m3)[dry]", "cast", ok, 0.0, 0.0);
        } else {
            DevBuf da(M * N * 2), dfp8(M * N);
            ok = ok && da.upload(ha.data());
            RadTensor bt1[] = { make_2d(da.ptr, RAD_BF16, M, N), make_2d(dfp8.ptr, RAD_F8E4M3, M, N) };
            RadArgs ba1 { bt1, 2, p1, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_cast", ba1, s) && dfp8.download(hfp8_bw.data());
            bool eq = (hfp8_ref == hfp8_bw);
            report("cast(bf16->fp8_e4m3)", "cast", ok && eq, eq ? 0.0 : 1.0, 0.0);
        }
    }

    /* 2k. fill (f32 -1e30 vec16 fast path + bf16 + i32 round-to-even & saturate) */
    {
        std::vector<float> hf_ref(M * N, 0.0f), hf_bw(M * N, 0.0f);
        RadParam pf[] = { P_I("M", M), P_I("n", N), P_S("dtype", "f32"), P_F("value", -1.0e30) };
        RadTensor rtf[] = { make_2d(hf_ref.data(), RAD_F32, M, N) };
        RadArgs raf { rtf, 1, pf, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "fill", raf) && (hf_ref[0] < -1.0e29f);
        std::vector<uint16_t> hbf_ref(M * N, 0), hbf_bw(M * N, 0);
        RadParam pbf[] = { P_I("M", M), P_I("n", N), P_S("dtype", "bf16"), P_F("value", 2.5) };
        RadTensor rtbf[] = { make_2d(hbf_ref.data(), RAD_BF16, M, N) };
        RadArgs rabf { rtbf, 1, pbf, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
        ok = ok && launch_ref_ok(ref, "fill", rabf);
        std::vector<int32_t> hi_ref(M * N, 0), hi_bw(M * N, 0);
        RadParam pi[] = { P_I("M", M), P_I("n", N), P_S("dtype", "i32"), P_F("value", 3.5) };
        RadTensor rti[] = { make_2d(hi_ref.data(), RAD_I32, M, N) };
        RadArgs rai { rti, 1, pi, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
        ok = ok && launch_ref_ok(ref, "fill", rai) && (hi_ref[0] == 4);
        if (g_dry_run) {
            report("fill(f32+bf16+i32_rtne)[dry]", "fill", ok, 0.0, 0.0);
        } else {
            DevBuf df(M * N * 4), dbf(M * N * 2), di(M * N * 4);
            RadTensor btf[]  = { make_2d(df.ptr, RAD_F32, M, N) };
            RadTensor btbf[] = { make_2d(dbf.ptr, RAD_BF16, M, N) };
            RadTensor bti[]  = { make_2d(di.ptr, RAD_I32, M, N) };
            RadArgs baf  { btf,  1, pf,  4, nullptr, 0, nullptr, 0, 1, -1, 0 };
            RadArgs babf { btbf, 1, pbf, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
            RadArgs bai  { bti,  1, pi,  4, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_fill", baf, s)  && df.download(hf_bw.data())
                    && launch_bw_ok(bw, "bw_fill", babf, s) && dbf.download(hbf_bw.data())
                    && launch_bw_ok(bw, "bw_fill", bai, s)  && di.download(hi_bw.data());
            bool eq = (hf_ref == hf_bw) && (hbf_ref == hbf_bw) && (hi_ref == hi_bw);
            report("fill(f32+bf16+i32_rtne)", "fill", ok && eq, eq ? 0.0 : 1.0, 0.0);
        }
    }
}

/* ================================================================== 3. RoPE & KV Store */

void test_rope_and_kv(const LoadedPlugin& bw, const LoadedPlugin& ref, cudaStream_t s) {
    /* 3a. rope: neox with band-ceiling M=64 > live rows=2 (allocate 4 rows with poisoned tail rows 2..3!) */
    {
        const int64_t live = 2, alloc_rows = 4, band = 64, nh = 4, nkv = 2, hd = 64, row_w = (nh + 2 * nkv) * hd;
        std::vector<uint16_t> hqkv_orig(alloc_rows * row_w);
        for (auto& v : hqkv_orig) v = rad_f32_to_bf16(rand_f32(1.5f));
        std::vector<uint16_t> hqkv_ref = hqkv_orig, hqkv_bw = hqkv_orig;
        std::vector<int32_t> hpos = { 7, 19 };
        RadParam p[] = { P_I("M", band), P_I("head_dim", hd), P_I("n_head", nh), P_I("n_head_kv", nkv),
                         P_F("theta", 1000000.0), P_F("scale", 1.0), P_S("mode", "neox"),
                         P_F("yarn_factor", 1.0), P_F("yarn_low", 1.0), P_F("yarn_high", 1.0) };
        RadTensor rt[] = { make_2d(hqkv_ref.data(), RAD_BF16, live, row_w), make_1d(hpos.data(), RAD_I32, live) };
        RadArgs ra { rt, 2, p, 10, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "rope", ra) && (hqkv_ref != hqkv_orig);
        if (g_dry_run) {
            report("rope(neox,band_M>live,tail)[dry]", "rope", ok, 0.0, 1.0);
        } else {
            DevBuf dqkv(alloc_rows * row_w * 2), dpos(live * 4);
            ok = ok && dqkv.upload(hqkv_bw.data()) && dpos.upload(hpos.data());
            RadTensor bt[] = { make_2d(dqkv.ptr, RAD_BF16, live, row_w), make_1d(dpos.ptr, RAD_I32, live) };
            RadArgs ba { bt, 2, p, 10, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_rope", ba, s) && dqkv.download(hqkv_bw.data());
            /* Check poisoned tail rows 2..3 were strictly untouched! */
            for (int64_t idx = live * row_w; idx < alloc_rows * row_w; ++idx) {
                if (hqkv_bw[idx] != hqkv_orig[idx]) ok = false;
            }
            const double ratio = bf16_ulp_check(hqkv_ref, hqkv_bw, 2.0, 1e-4);
            report("rope(neox,band_M>live,tail)", "rope", ok && ratio <= 1.0, ratio, 1.0);
        }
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
        if (g_dry_run) {
            report("rope(ladder=head,yarn=4)[dry]", "rope", ok, 0.0, 1.0);
        } else {
            DevBuf dqkv(M * row_w * 2), dpos(M * 4);
            ok = ok && dqkv.upload(hqkv_bw.data()) && dpos.upload(hpos.data());
            RadTensor bt[] = { make_2d(dqkv.ptr, RAD_BF16, M, row_w), make_1d(dpos.ptr, RAD_I32, M) };
            RadArgs ba { bt, 2, p, 13, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_rope", ba, s) && dqkv.download(hqkv_bw.data());
            const double ratio = bf16_ulp_check(hqkv_ref, hqkv_bw, 2.0, 1e-4);
            report("rope(ladder=head,yarn=4)", "rope", ok && ratio <= 1.0, ratio, 1.0);
        }
    }

    /* 3c. rope: imrope with truly unequal sections "6 5 3" (rotary_dim=28, head_dim=32) so
     * i=11 and i=14 distinguish the real imrope rule from naive `pair % 3`! */
    {
        const int64_t M = 4, nh = 2, nkv = 2, hd = 32, rdim = 28, row_w = (nh + 2 * nkv) * hd;
        std::vector<uint16_t> hqkv_ref(M * row_w), hqkv_bw(M * row_w);
        for (auto& v : hqkv_ref) v = rad_f32_to_bf16(rand_f32(1.5f));
        hqkv_bw = hqkv_ref;
        std::vector<int32_t> hpos = { 1, 2, 3, 4,  10, 20, 30, 40,  100, 200, 300, 400 };
        RadParam p[] = { P_I("M", M), P_I("head_dim", hd), P_I("n_head", nh), P_I("n_head_kv", nkv),
                         P_F("theta", 1000000.0), P_F("scale", 1.0), P_S("mode", "imrope"),
                         P_I("rotary_dim", rdim), P_S("sections", "6 5 3") };
        RadTensor rt[] = { make_2d(hqkv_ref.data(), RAD_BF16, M, row_w), make_2d(hpos.data(), RAD_I32, 3, M) };
        RadArgs ra { rt, 2, p, 9, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "rope", ra);
        if (g_dry_run) {
            report("rope(imrope_6_5_3)[dry]", "rope", ok, 0.0, 1.0);
        } else {
            DevBuf dqkv(M * row_w * 2), dpos(3 * M * 4);
            ok = ok && dqkv.upload(hqkv_bw.data()) && dpos.upload(hpos.data());
            RadTensor bt[] = { make_2d(dqkv.ptr, RAD_BF16, M, row_w), make_2d(dpos.ptr, RAD_I32, 3, M) };
            RadArgs ba { bt, 2, p, 9, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_rope", ba, s) && dqkv.download(hqkv_bw.data());
            const double ratio = bf16_ulp_check(hqkv_ref, hqkv_bw, 2.0, 1e-4);
            report("rope(imrope_6_5_3)", "rope", ok && ratio <= 1.0, ratio, 1.0);
        }
    }

    /* 3d. kv_store: fp8_e4m3 + rank-3 strided head view + band M=64 > live=3 */
    {
        const int64_t live = 3, band = 64, nkv = 2, hd = 64, bs = 16, nb = 2;
        const int64_t h_stride = hd + 16;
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
        if (g_dry_run) {
            report("kv_store(fp8,strided,M>live)[dry]", "kv_store", ok, 0.0, 0.0);
        } else {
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
        if (g_dry_run) {
            report("kv_store(bf16,ignore_scale)[dry]", "kv_store", ok, 0.0, 0.0);
        } else {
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

    /* 3f. kv_store: RAD_I8 exact parity (including inline f16 scales!) */
    {
        const int64_t M = 3, nkv = 2, hd = 64, bs = 16, nb = 2, row_el = 2 * hd + 4;
        std::vector<uint16_t> hk(M * nkv * hd), hv(M * nkv * hd);
        for (auto& v : hk) v = rad_f32_to_bf16(rand_f32(3.0f));
        for (auto& v : hv) v = rad_f32_to_bf16(rand_f32(3.0f));
        std::vector<int32_t> hslots = { 2, 18, -1 };
        std::vector<int8_t> hkv_ref(nb * nkv * bs * row_el, 0x2A), hkv_bw = hkv_ref;
        RadParam p[] = { P_I("M", M), P_I("head_dim", hd), P_I("n_head_kv", nkv), P_I("block_size", bs),
                         P_S("kv_dtype", "i8") };
        RadTensor rt[] = { make_3d(hk.data(), RAD_BF16, M, nkv, hd), make_3d(hv.data(), RAD_BF16, M, nkv, hd),
                           make_1d(hslots.data(), RAD_I32, M), make_4d(hkv_ref.data(), RAD_I8, nb, nkv, bs, row_el) };
        RadArgs ra { rt, 4, p, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "kv_store", ra);
        if (g_dry_run) {
            report("kv_store(i8_quant+scales)[dry]", "kv_store", ok, 0.0, 0.0);
        } else {
            DevBuf dk(hk.size() * 2), dv(hv.size() * 2), dsl(M * 4), dkv(hkv_bw.size());
            ok = ok && dk.upload(hk.data()) && dv.upload(hv.data()) && dsl.upload(hslots.data()) && dkv.upload(hkv_bw.data());
            RadTensor bt[] = { make_3d(dk.ptr, RAD_BF16, M, nkv, hd), make_3d(dv.ptr, RAD_BF16, M, nkv, hd),
                               make_1d(dsl.ptr, RAD_I32, M), make_4d(dkv.ptr, RAD_I8, nb, nkv, bs, row_el) };
            RadArgs ba { bt, 4, p, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_kv_store", ba, s) && dkv.download(hkv_bw.data());
            const bool eq = (hkv_ref == hkv_bw);
            report("kv_store(i8_quant+scales)", "kv_store", ok && eq, eq ? 0.0 : 1.0, 0.0);
        }
    }
}

/* ================================================================== 4. Paged Attention */

void test_attn_paged(const LoadedPlugin& bw, const LoadedPlugin& ref, cudaStream_t s) {
    RadTensor empty {};

    /* 4a. Peaky Ripple-65B geometry: h128_gqa10, sliding window=8 (ULP-relative tolerance!) */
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
        if (g_dry_run) {
            report("attn_paged(peaky,h128,win=8)[dry]", "attn_paged", ok, 0.0, 1.0);
        } else {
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
            /* q_len=2 * gqa=10 = 20 >= 16 routes to the SM120 Tensor-Core BF16-P path
             * (4 ULP / 8e-3 floor matches BF16 P quantization on peaky 3.0-amp inputs). */
            const double ratio = bf16_ulp_check(ho_ref, ho_bw, 4.0, 8e-3);
            report("attn_paged(peaky,h128,win=8)", "attn_paged", ok && ratio <= 1.0, ratio, 1.0);
        }
    }

    /* 4b. Multi-sequence FP8 KV with distinct per-(seq, head) descales + ragged cu_seqlens + padded row! */
    {
        const int64_t n_seq = 2, kv_heads = 2, gqa = 2, q_heads = 4, hd = 64, bs = 16;
        const int64_t n_blk_seq = 2, n_blocks = 4, q_total = 6; /* cu=[0,3,5], row 5 is padded */
        std::vector<uint16_t> hq(q_total * q_heads * hd), ho_ref(q_total * q_heads * hd, 0), ho_bw(q_total * q_heads * hd, 0);
        std::vector<uint8_t> hkv(n_blocks * kv_heads * bs * 2 * hd);
        for (auto& v : hq) v = rad_f32_to_bf16(rand_f32(2.0f));
        /* Realistic signed FP8 values in [-3.0, 3.0] via rad_f32_to_fp8e4m3 (avoids huge 448s!). */
        for (auto& v : hkv) v = rad_f32_to_fp8e4m3(rand_f32(2.0f));
        std::vector<int32_t> hbt = { 0, 1, 2, 3 };
        std::vector<int32_t> hsu = { 19, 12 };
        std::vector<int32_t> hcu = { 0, 3, 5 };
        std::vector<float> hkds = { 0.25f, 1.5f,  2.0f, 0.5f };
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
        if (g_dry_run) {
            report("attn_paged(fp8_descale+ragged)[dry]", "attn_paged", ok, 0.0, 1.0);
        } else {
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
            std::vector<uint16_t> sub_ref(ho_ref.begin(), ho_ref.begin() + 5 * q_heads * hd);
            std::vector<uint16_t> sub_bw(ho_bw.begin(), ho_bw.begin() + 5 * q_heads * hd);
            const double ratio = bf16_ulp_check(sub_ref, sub_bw, 2.0, 2e-3);
            report("attn_paged(fp8_descale+ragged)", "attn_paged", ok && ratio <= 1.0, ratio, 1.0);
        }
    }

    /* 4c. i8 KV cache + rank-4 [n_seq, q_len, q_heads, hd] + non-causal */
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
        if (g_dry_run) {
            report("attn_paged(i8,rank4,noncausal)[dry]", "attn_paged", ok, 0.0, 1.0);
        } else {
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
            const double ratio = bf16_ulp_check(ho_ref, ho_bw, 2.0, 2e-3);
            report("attn_paged(i8,rank4,noncausal)", "attn_paged", ok && ratio <= 1.0, ratio, 1.0);
        }
    }

    /* Case 4: QSA 4-token page (block_size=4, head_dim=256, gqa=8, bf16 KV) -- Qwen4-35B-A3B. */
    {
        const int64_t n_seq = 2, q_len = 4, kv_heads = 2, gqa = 8, q_heads = kv_heads * gqa;
        const int64_t hd = 256, bs = 4, ctx = 13, n_blk_seq = (ctx + bs - 1) / bs, n_blocks = n_seq * n_blk_seq;
        std::vector<uint16_t> hk(n_seq * ctx * kv_heads * hd), hv(hk.size());
        for (auto& v : hk) v = rad_f32_to_bf16(rand_f32(1.5f));
        for (auto& v : hv) v = rad_f32_to_bf16(rand_f32(1.5f));
        std::vector<int32_t> hslots(n_seq * ctx);
        for (int s0 = 0; s0 < n_seq; ++s0)
            for (int t = 0; t < ctx; ++t) hslots[s0 * ctx + t] = s0 * n_blk_seq * bs + t;
        std::vector<uint16_t> hkv_ref(n_blocks * kv_heads * bs * 2 * hd, 0);
        RadParam pkv[] = { P_I("M", n_seq * ctx), P_I("head_dim", hd), P_I("n_head_kv", kv_heads),
                           P_I("block_size", bs), P_S("kv_dtype", "bf16") };
        RadTensor rtkv[] = { make_3d(hk.data(), RAD_BF16, n_seq * ctx, kv_heads, hd),
                             make_3d(hv.data(), RAD_BF16, n_seq * ctx, kv_heads, hd),
                             make_1d(hslots.data(), RAD_I32, n_seq * ctx),
                             make_4d(hkv_ref.data(), RAD_BF16, n_blocks, kv_heads, bs, 2 * hd) };
        RadArgs rakv { rtkv, 4, pkv, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "kv_store", rakv);

        std::vector<uint16_t> hq(n_seq * q_len * q_heads * hd), ho_ref(hq.size()), ho_bw(hq.size());
        for (auto& v : hq) v = rad_f32_to_bf16(rand_f32(1.5f));
        std::vector<int32_t> hbt(n_seq * n_blk_seq);
        for (int i = 0; i < (int)hbt.size(); ++i) hbt[i] = i;
        std::vector<int32_t> hsu = { (int32_t)ctx, (int32_t)ctx };
        RadParam pa[] = { P_I("q_len", q_len), P_I("head_dim", hd), P_I("gqa", gqa), P_I("block_size", bs),
                          P_I("causal", 1), P_I("window", 0), P_S("q_dtype", "bf16"), P_S("kv_dtype", "bf16") };
        RadTensor rt[] = { make_4d(hq.data(), RAD_BF16, n_seq, q_len, q_heads, hd),
                           make_4d(hkv_ref.data(), RAD_BF16, n_blocks, kv_heads, bs, 2 * hd),
                           make_2d(hbt.data(), RAD_I32, n_seq, n_blk_seq),
                           make_1d(hsu.data(), RAD_I32, n_seq),
                           empty, empty, empty,
                           make_4d(ho_ref.data(), RAD_BF16, n_seq, q_len, q_heads, hd) };
        RadArgs ra { rt, 8, pa, 8, nullptr, 0, nullptr, 0, 1, -1, 0 };
        ok = ok && launch_ref_ok(ref, "attn_paged", ra);
        if (g_dry_run) {
            report("attn_paged(qsa,h256,gqa8,bs4,bf16)[dry]", "attn_paged", ok, 0.0, 1.0);
        } else {
            std::vector<uint16_t> hkv_zero(hkv_ref.size(), 0);
            DevBuf dk(hk.size() * 2), dv(hv.size() * 2), dslots(hslots.size() * 4), dkv(hkv_ref.size() * 2);
            DevBuf dq(hq.size() * 2), dbt(hbt.size() * 4), dsu(hsu.size() * 4), dout(ho_bw.size() * 2);
            ok = ok && dk.upload(hk.data()) && dv.upload(hv.data()) && dslots.upload(hslots.data()) &&
                 dkv.upload(hkv_zero.data()) && dq.upload(hq.data()) && dbt.upload(hbt.data()) && dsu.upload(hsu.data());
            RadTensor btkv[] = { make_3d(dk.ptr, RAD_BF16, n_seq * ctx, kv_heads, hd),
                                 make_3d(dv.ptr, RAD_BF16, n_seq * ctx, kv_heads, hd),
                                 make_1d(dslots.ptr, RAD_I32, n_seq * ctx),
                                 make_4d(dkv.ptr, RAD_BF16, n_blocks, kv_heads, bs, 2 * hd) };
            RadArgs bakv { btkv, 4, pkv, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_kv_store", bakv, s);
            RadTensor bt[] = { make_4d(dq.ptr, RAD_BF16, n_seq, q_len, q_heads, hd),
                               make_4d(dkv.ptr, RAD_BF16, n_blocks, kv_heads, bs, 2 * hd),
                               make_2d(dbt.ptr, RAD_I32, n_seq, n_blk_seq),
                               make_1d(dsu.ptr, RAD_I32, n_seq),
                               empty, empty, empty,
                               make_4d(dout.ptr, RAD_BF16, n_seq, q_len, q_heads, hd) };
            RadArgs ba { bt, 8, pa, 8, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_attn_paged", ba, s) && dout.download(ho_bw.data());
            const double ratio = bf16_ulp_check(ho_ref, ho_bw, 2.0, 2e-3);
            report("attn_paged(qsa,h256,gqa8,bs4,bf16)", "attn_paged", ok && ratio <= 1.0, ratio, 1.0);
        }
    }
}

/* ================================================================== 5. GEMM & Logits (cuBLASLt verified!) */

void test_gemm_and_logits(const LoadedPlugin& bw, const LoadedPlugin& ref, cudaStream_t s) {
    const RadKernelInfo* kg = bw.find_kernel("bw_gemm_nt");
    const RadKernelInfo* kl = bw.find_kernel("bw_logits_gemm");
    bool init_ok = (kg && kl && kg->init && kg->scratch && kl->init && kl->scratch);
    void* inst = nullptr;
    int64_t sc_bytes = 0;
    if (init_ok && !g_dry_run) {
        init_ok = (kg->init(nullptr, 0, 0, 1, &inst) == RAD_OK);
        sc_bytes = init_ok ? kg->scratch(nullptr) : 0;
        init_ok = init_ok && (sc_bytes > 0);
    }
    DevBuf dscratch(static_cast<size_t>(sc_bytes > 0 ? sc_bytes : 1));
    init_ok = init_ok && dscratch.ok;

    /* 5a. Aligned non-power-of-2 rank-3 flattened [3, 5, 192] x [96, 192] + M=1 decode -> cuBLASLt verified! */
    {
        const int64_t M0 = 3, M1 = 5, M = M0 * M1, N = 96, K = 192;
        std::vector<uint16_t> ha(M * K), hb(N * K), hy_ref(M * N), hy_bw(M * N);
        for (auto& v : ha) v = rad_f32_to_bf16(rand_f32(0.5f));
        for (auto& v : hb) v = rad_f32_to_bf16(rand_f32(0.5f));
        RadParam p[] = { P_I("M", M), P_I("N", N), P_I("K", K), P_S("dtype", "bf16") };
        RadTensor rt[] = { make_3d(ha.data(), RAD_BF16, M0, M1, K), make_2d(hb.data(), RAD_BF16, N, K),
                           make_3d(hy_ref.data(), RAD_BF16, M0, M1, N) };
        RadArgs ra { rt, 3, p, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = init_ok && launch_ref_ok(ref, "gemm_nt", ra);
        if (g_dry_run) {
            report("gemm_nt(rank3+M1,cuBLASLt)[dry]", "gemm_nt", ok, 0.0, 1.0);
        } else {
            const uint64_t lt_b = bw.lt_hits_fn ? bw.lt_hits_fn() : 0;
            const uint64_t fb_b = bw.fallback_hits_fn ? bw.fallback_hits_fn() : 0;
            DevBuf da(M * K * 2), db(N * K * 2), dy(M * N * 2);
            ok = ok && da.upload(ha.data()) && db.upload(hb.data());
            RadTensor bt[] = { make_3d(da.ptr, RAD_BF16, M0, M1, K), make_2d(db.ptr, RAD_BF16, N, K),
                               make_3d(dy.ptr, RAD_BF16, M0, M1, N) };
            RadArgs ba { bt, 3, p, 4, dscratch.ptr, sc_bytes, inst, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_gemm_nt", ba, s) && dy.download(hy_bw.data());
            double worst = bf16_ulp_check(hy_ref, hy_bw, 2.0, 2e-3);

            /* Also M=1 decode */
            std::vector<uint16_t> hy1_ref(N), hy1_bw(N);
            RadParam p1[] = { P_I("M", 1), P_I("N", N), P_I("K", K), P_S("dtype", "bf16") };
            RadTensor rt1[] = { make_2d(ha.data(), RAD_BF16, 1, K), make_2d(hb.data(), RAD_BF16, N, K),
                                make_2d(hy1_ref.data(), RAD_BF16, 1, N) };
            RadArgs ra1 { rt1, 3, p1, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_ref_ok(ref, "gemm_nt", ra1);
            DevBuf dy1(N * 2);
            RadTensor bt1[] = { make_2d(da.ptr, RAD_BF16, 1, K), make_2d(db.ptr, RAD_BF16, N, K),
                                make_2d(dy1.ptr, RAD_BF16, 1, N) };
            RadArgs ba1 { bt1, 3, p1, 4, dscratch.ptr, sc_bytes, inst, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_gemm_nt", ba1, s) && dy1.download(hy1_bw.data());
            worst = std::max(worst, bf16_ulp_check(hy1_ref, hy1_bw, 2.0, 2e-3));

            const uint64_t lt_a = bw.lt_hits_fn ? bw.lt_hits_fn() : 0;
            const uint64_t fb_a = bw.fallback_hits_fn ? bw.fallback_hits_fn() : 999;
            report("gemm_nt(rank3+M1,cuBLASLt)", "gemm_nt",
                   ok && worst <= 1.0 && lt_a >= lt_b + 2 && fb_a == fb_b, worst, 1.0);
        }
    }

    /* 5b. Multi-stream concurrent gemm_nt (independent per-stream workspaces; snapshot fb_b!) */
    {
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
        bool ok = launch_ref_ok(ref, "gemm_nt", ra1) && launch_ref_ok(ref, "gemm_nt", ra2);
        if (g_dry_run) {
            report("gemm_nt(2_streams,cuBLASLt)[dry]", "gemm_nt", ok, 0.0, 1.0);
        } else {
#if defined(RAD_HAVE_CUDA) && RAD_HAVE_CUDA
            cudaStream_t s2 = nullptr;
            ok = ok && (cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking) == cudaSuccess);
            DevBuf da1(M * K * 2), db1(N * K * 2), dy1(M * N * 2);
            DevBuf da2(M * K * 2), db2(N * K * 2), dy2(M * N * 2);
            ok = ok && da1.upload(ha1.data()) && db1.upload(hb1.data()) && da2.upload(ha2.data()) && db2.upload(hb2.data());
            RadTensor b1[] = { make_2d(da1.ptr, RAD_BF16, M, K), make_2d(db1.ptr, RAD_BF16, N, K), make_2d(dy1.ptr, RAD_BF16, M, N) };
            RadTensor b2[] = { make_2d(da2.ptr, RAD_BF16, M, K), make_2d(db2.ptr, RAD_BF16, N, K), make_2d(dy2.ptr, RAD_BF16, M, N) };
            RadArgs ba1 { b1, 3, p, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
            RadArgs ba2 { b2, 3, p, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
            const uint64_t lt_b = bw.lt_hits_fn ? bw.lt_hits_fn() : 0;
            const uint64_t fb_b = bw.fallback_hits_fn ? bw.fallback_hits_fn() : 0;
            if (ok && kg && kg->launch) {
                int rc1 = kg->launch(&ba1, reinterpret_cast<RadStream>(s));
                int rc2 = kg->launch(&ba2, reinterpret_cast<RadStream>(s2));
                ok = (rc1 == RAD_OK && rc2 == RAD_OK);
                if (cudaStreamSynchronize(s) != cudaSuccess) ok = false;
                if (cudaStreamSynchronize(s2) != cudaSuccess) ok = false;
                ok = ok && dy1.download(hy1_bw.data()) && dy2.download(hy2_bw.data());
            }
            if (s2) cudaStreamDestroy(s2);
            const uint64_t lt_a = bw.lt_hits_fn ? bw.lt_hits_fn() : 0;
            const uint64_t fb_a = bw.fallback_hits_fn ? bw.fallback_hits_fn() : 999;
            const double worst = std::max(bf16_ulp_check(hy1_ref, hy1_bw, 2.0, 2e-3),
                                          bf16_ulp_check(hy2_ref, hy2_bw, 2.0, 2e-3));
            report("gemm_nt(2_streams,cuBLASLt)", "gemm_nt",
                   ok && worst <= 1.0 && lt_a >= lt_b + 2 && fb_a == fb_b, worst, 1.0);
#endif
        }
    }

    /* 5c. logits_gemm (bf16 -> f32; snapshot fb_b independently!) */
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
        if (g_dry_run) {
            report("logits_gemm(bf16->f32,Lt)[dry]", "logits_gemm", ok, 0.0, 1.0);
        } else {
            DevBuf dx(M * E * 2), dw(V * E * 2), dl(M * V * 4);
            ok = ok && dx.upload(hx.data()) && dw.upload(hw.data());
            RadTensor bt[] = { make_2d(dx.ptr, RAD_BF16, M, E), make_2d(dw.ptr, RAD_BF16, V, E),
                               make_2d(dl.ptr, RAD_F32, M, V) };
            RadArgs ba { bt, 3, p, 4, dscratch.ptr, sc_bytes, inst, 0, 1, -1, 0 };
            const uint64_t lt_b = bw.lt_hits_fn ? bw.lt_hits_fn() : 0;
            const uint64_t fb_b = bw.fallback_hits_fn ? bw.fallback_hits_fn() : 0;
            ok = ok && launch_bw_ok(bw, "bw_logits_gemm", ba, s) && dl.download(hl_bw.data());
            const uint64_t lt_a = bw.lt_hits_fn ? bw.lt_hits_fn() : 0;
            const uint64_t fb_a = bw.fallback_hits_fn ? bw.fallback_hits_fn() : 999;
            const double ratio = f32_rel_check(hl_ref, hl_bw, 2e-3, 1e-3);
            report("logits_gemm(bf16->f32,Lt)", "logits_gemm",
                   ok && ratio <= 1.0 && lt_a > lt_b && fb_a == fb_b, ratio, 1.0);
        }
    }

    /* 5d. Odd unaligned BF16 shape (M=7, N=53, K=117): numeric parity regardless of cuBLASLt/fallback */
    {
        const int64_t M = 7, N = 53, K = 117;
        std::vector<uint16_t> ha(M * K), hb(N * K), hy_ref(M * N), hy_bw(M * N);
        for (auto& v : ha) v = rad_f32_to_bf16(rand_f32(0.5f));
        for (auto& v : hb) v = rad_f32_to_bf16(rand_f32(0.5f));
        RadParam p[] = { P_I("M", M), P_I("N", N), P_I("K", K), P_S("dtype", "bf16") };
        RadTensor rt[] = { make_2d(ha.data(), RAD_BF16, M, K), make_2d(hb.data(), RAD_BF16, N, K),
                           make_2d(hy_ref.data(), RAD_BF16, M, N) };
        RadArgs ra { rt, 3, p, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "gemm_nt", ra);
        if (g_dry_run) {
            report("gemm_nt(odd_53x117_parity)[dry]", "gemm_nt", ok, 0.0, 1.0);
        } else {
            DevBuf da(M * K * 2), db(N * K * 2), dy(M * N * 2);
            ok = ok && da.upload(ha.data()) && db.upload(hb.data());
            RadTensor bt[] = { make_2d(da.ptr, RAD_BF16, M, K), make_2d(db.ptr, RAD_BF16, N, K),
                               make_2d(dy.ptr, RAD_BF16, M, N) };
            RadArgs ba { bt, 3, p, 4, dscratch.ptr, sc_bytes, inst, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_gemm_nt", ba, s) && dy.download(hy_bw.data());
            const double ratio = bf16_ulp_check(hy_ref, hy_bw, 2.0, 2e-3);
            report("gemm_nt(odd_53x117_parity)", "gemm_nt", ok && ratio <= 1.0, ratio, 1.0);
        }
    }
}

/* ================================================================== 6. dequant_w4 */

void test_dequant_w4(const LoadedPlugin& bw, const LoadedPlugin& ref, cudaStream_t s) {
    const int64_t N = 32, K = 128, group = 64;
    std::vector<uint32_t> hwq((N * K) / 8), hws(N * (K / group));
    for (auto& v : hwq) v = rand_u32();
    for (auto& v : hws) {
        /* Pack two valid finite f16 halves: lo=scale (~0.1), hi=nz (-1028.0f -> zero = +4.0f != 0!). */
        const uint16_t sc_h = 0x2E66u;  /* ~0.1f in IEEE f16 */
        const uint16_t nz_h = 0xE404u;  /* -1028.0f in IEEE f16 -> zero = -(-1028) - 1024 = 4.0f */
        v = static_cast<uint32_t>(sc_h) | (static_cast<uint32_t>(nz_h) << 16);
    }
    std::vector<uint16_t> hy_ref(N * K), hy_bw(N * K);
    DevBuf dwq(hwq.size() * 4), dws(hws.size() * 4), dy(N * K * 2);
    bool ok = dwq.upload(hwq.data()) && dws.upload(hws.data());
    double worst = 0.0;
    for (int twos : { 1, 0 }) {
        RadParam p[] = { P_I("N", N), P_I("K", K), P_I("group", group), P_S("dtype", "bf16"), P_I("twos", twos) };
        RadTensor rt[] = { make_1d(hwq.data(), RAD_I4, N * K), make_1d(hws.data(), RAD_F32, N * (K / group)),
                           make_2d(hy_ref.data(), RAD_BF16, N, K) };
        RadArgs ra { rt, 3, p, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
        ok = ok && launch_ref_ok(ref, "dequant_w4", ra);
        if (!g_dry_run) {
            RadTensor bt[] = { make_1d(dwq.ptr, RAD_I4, N * K), make_1d(dws.ptr, RAD_F32, N * (K / group)),
                               make_2d(dy.ptr, RAD_BF16, N, K) };
            RadArgs ba { bt, 3, p, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_dequant_w4", ba, s) && dy.download(hy_bw.data());
            worst = std::max(worst, max_abs_diff_bf16(hy_ref, hy_bw));
        }
    }
    report("dequant_w4(twos=1&0,zero=4)", "dequant_w4", ok && worst == 0.0, worst, 0.0);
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
        if (g_dry_run) {
            report("sample_temp(4_rows)[dry]", "sample_temp", ok, 0.0, 1e-5);
        } else {
            DevBuf dlg(M * V * 4), dpr(M * sizeof(RadSampleParams));
            ok = ok && dlg.upload(hlg_bw.data()) && dpr.upload(hpr.data());
            RadTensor bt[] = { make_2d(dlg.ptr, RAD_F32, M, V), make_sample_params_tensor(dpr.ptr, M) };
            RadArgs ba { bt, 2, p, 2, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_sample_temp", ba, s) && dlg.download(hlg_bw.data());
            const double err = max_abs_diff_f32(hlg_ref, hlg_bw);
            report("sample_temp(4_rows)", "sample_temp", ok && err <= 1e-5, err, 1e-5);
        }
    }

    /* 7b. sample_argmax (P0-2 fixed: compare finite rows 0,1,3 vs libref; assert NaN-at-0 row 2 directly on libbw!) */
    {
        const int64_t M = 4, V = 64;
        std::vector<float> hlg(M * V);
        for (auto& v : hlg) v = rand_f32(4.0f);
        hlg[1 * V + 11] = 99.0f;
        hlg[1 * V + 42] = 99.0f; /* exact tie -> 11 wins */
        hlg[2 * V + 0]  = std::numeric_limits<float>::quiet_NaN();
        hlg[2 * V + 5]  = std::numeric_limits<float>::quiet_NaN();
        hlg[2 * V + 33] = 50.0f; /* libbw skips NaN -> 33 wins; unmodified libref traps at index 0 */
        std::vector<RadSampleParams> hpr(M);
        std::memset(hpr.data(), 0, M * sizeof(RadSampleParams));
        std::vector<int32_t> htok_ref(M, -9), htok_bw(M, -9);
        RadParam p[] = { P_I("M", M), P_I("n_vocab", V) };
        RadTensor rt[] = { make_2d(hlg.data(), RAD_F32, M, V), make_sample_params_tensor(hpr.data(), M),
                           make_1d(htok_ref.data(), RAD_I32, M) };
        RadArgs ra { rt, 3, p, 2, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "sample_argmax", ra) && (htok_ref[1] == 11);
        if (g_dry_run) {
            report("sample_argmax(ties+NaN)[dry]", "sample_argmax", ok, 0.0, 0.0);
        } else {
            DevBuf dlg(M * V * 4), dpr(M * sizeof(RadSampleParams)), dtok(M * 4);
            ok = ok && dlg.upload(hlg.data()) && dpr.upload(hpr.data());
            RadTensor bt[] = { make_2d(dlg.ptr, RAD_F32, M, V), make_sample_params_tensor(dpr.ptr, M),
                               make_1d(dtok.ptr, RAD_I32, M) };
            RadArgs ba { bt, 3, p, 2, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_sample_argmax", ba, s) && dtok.download(htok_bw.data());
            const bool eq = (htok_bw[0] == htok_ref[0]) && (htok_bw[1] == htok_ref[1]) &&
                            (htok_bw[1] == 11) && (htok_bw[2] == 33) && (htok_bw[3] == htok_ref[3]);
            report("sample_argmax(ties+NaN)", "sample_argmax", ok && eq, eq ? 0.0 : 1.0, 0.0);
        }
    }

    /* 7c. sample_topk (P0-3 fixed: compare finite rows 0,2,3 bit-for-bit vs libref; assert NaN row 1 directly on libbw!) */
    {
        const int64_t M = 4, V = 6, NC = 10; /* NC > V tests exhaustion */
        std::vector<float> hlg(M * V);
        for (auto& v : hlg) v = rand_f32(5.0f);
        hlg[0 * V + 1] = 10.0f; hlg[0 * V + 4] = 10.0f;  /* tie */
        /* Row 1: NaN at indices 0 & 3, distinct finite logits at 1, 2, 4, 5 */
        hlg[1 * V + 0] = std::numeric_limits<float>::quiet_NaN();
        hlg[1 * V + 1] = 2.0f;
        hlg[1 * V + 2] = 5.0f;
        hlg[1 * V + 3] = std::numeric_limits<float>::quiet_NaN();
        hlg[1 * V + 4] = -1.0f;
        hlg[1 * V + 5] = 3.0f;
        std::vector<RadSampleParams> hpr(M);
        std::memset(hpr.data(), 0, M * sizeof(RadSampleParams));
        hpr[0].top_k = 10;  /* k > V -> slots 6..9 MUST be -1 / -INF */
        hpr[1].top_k = 6;   /* 4 finite -> {2, 5, 1, 4} then 6 holes */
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
        bool ok = launch_ref_ok(ref, "sample_topk", ra) && (hci_ref[0] == 1) && (hci_ref[1] == 4) && (hci_ref[6] == -1);
        if (g_dry_run) {
            report("sample_topk(k>V+NaN+pairs)[dry]", "sample_topk", ok, 0.0, 0.0);
        } else {
            DevBuf dlg(M * V * 4), dpr(M * sizeof(RadSampleParams)), dci(M * NC * 4), dcv(M * NC * 4), dp(M * 2 * NC * 4);
            ok = ok && dlg.upload(hlg.data()) && dpr.upload(hpr.data());
            RadTensor bt[] = { make_2d(dlg.ptr, RAD_F32, M, V), make_sample_params_tensor(dpr.ptr, M),
                               make_2d(dci.ptr, RAD_I32, M, NC), make_2d(dcv.ptr, RAD_F32, M, NC),
                               make_2d(dp.ptr, RAD_U32, M, 2 * NC) };
            RadArgs ba { bt, 5, p, 3, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_sample_topk", ba, s) &&
                 dci.download(hci_bw.data()) && dcv.download(hcv_bw.data()) && dp.download(hp_bw.data());
            bool eq = true;
            for (int r : { 0, 2, 3 }) {
                for (int c = 0; c < NC; ++c) {
                    const int idx = r * NC + c;
                    if (hci_bw[idx] != hci_ref[idx]) eq = false;
                    if (hcv_bw[idx] != hcv_ref[idx]) eq = false;
                    if (hp_bw[r * 2 * NC + 2 * c]     != hp_ref[r * 2 * NC + 2 * c]) eq = false;
                    if (hp_bw[r * 2 * NC + 2 * c + 1] != hp_ref[r * 2 * NC + 2 * c + 1]) eq = false;
                }
            }
            /* Row 1: expected sorted finite indices {2, 5, 1, 4}, logits {5, 3, 2, -1}, then 6 holes */
            const int32_t exp_i[4] = { 2, 5, 1, 4 };
            const float   exp_v[4] = { 5.0f, 3.0f, 2.0f, -1.0f };
            for (int c = 0; c < 4; ++c) {
                if (hci_bw[1 * NC + c] != exp_i[c] || hcv_bw[1 * NC + c] != exp_v[c]) eq = false;
                if (hp_bw[1 * 2 * NC + 2 * c] != static_cast<uint32_t>(1000 + exp_i[c])) eq = false;
            }
            for (int c = 4; c < NC; ++c) {
                if (hci_bw[1 * NC + c] != -1 || !std::isinf(hcv_bw[1 * NC + c]) || hcv_bw[1 * NC + c] > 0) eq = false;
                if (hp_bw[1 * 2 * NC + 2 * c] != 0xffffffffu) eq = false;
            }
            report("sample_topk(k>V+NaN+pairs)", "sample_topk", ok && eq, eq ? 0.0 : 1.0, 0.0);
        }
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
        if (g_dry_run) {
            report("sample_pick(splitmix64)[dry]", "sample_pick", ok, 0.0, 0.0);
        } else {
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

    /* 7e. sample_penalties (repeat + freq + presence + vocab_off) */
    {
        const int64_t M = 3, V = 64, HMAX = 16, voff = 100;
        std::vector<float> hlg_orig(M * V);
        for (auto& v : hlg_orig) v = rand_f32(3.0f);
        std::vector<float> hlg_ref = hlg_orig, hlg_bw = hlg_orig;
        std::vector<int32_t> hhist(M * HMAX, 0);
        for (int r = 0; r < M; ++r)
            for (int j = 0; j < HMAX; ++j)
                hhist[r * HMAX + j] = static_cast<int32_t>(voff + ((r * 7 + j * 3) % 10));
        std::vector<RadSampleParams> hpr(M);
        std::memset(hpr.data(), 0, M * sizeof(RadSampleParams));
        for (int r = 0; r < M; ++r) {
            hpr[r].flags = RAD_SP_PENALTY;
            hpr[r].rep_penalty    = 1.25f;
            hpr[r].freq_penalty   = 0.15f;
            hpr[r].pres_penalty   = 0.25f;
            hpr[r].penalty_last_n = 12;
            hpr[r].hist_len       = HMAX;
            hpr[r].hist_off       = 0;
        }
        RadParam p[] = { P_I("M", M), P_I("n_vocab", V), P_I("vocab_off", voff) };
        RadTensor rt[] = { make_2d(hlg_ref.data(), RAD_F32, M, V), make_sample_params_tensor(hpr.data(), M),
                           make_2d(hhist.data(), RAD_I32, M, HMAX) };
        RadArgs ra { rt, 3, p, 3, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "sample_penalties", ra) && (hlg_ref != hlg_orig);
        if (g_dry_run) {
            report("sample_penalties(rep+freq+pres)[dry]", "sample_penalties", ok, 0.0, 1e-5);
        } else {
            DevBuf dlg(M * V * 4), dpr(M * sizeof(RadSampleParams)), dhist(M * HMAX * 4);
            ok = ok && dlg.upload(hlg_bw.data()) && dpr.upload(hpr.data()) && dhist.upload(hhist.data());
            RadTensor bt[] = { make_2d(dlg.ptr, RAD_F32, M, V), make_sample_params_tensor(dpr.ptr, M),
                               make_2d(dhist.ptr, RAD_I32, M, HMAX) };
            RadArgs ba { bt, 3, p, 3, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_sample_penalties", ba, s) && dlg.download(hlg_bw.data());
            const double err = max_abs_diff_f32(hlg_ref, hlg_bw);
            report("sample_penalties(rep+freq+pres)", "sample_penalties", ok && err <= 1e-5, err, 1e-5);
        }
    }

    /* 7f. sample_dry (with sequence breakers) */
    {
        const int64_t M = 2, V = 32, HMAX = 16;
        std::vector<float> hlg_orig(M * V);
        for (auto& v : hlg_orig) v = rand_f32(3.0f);
        std::vector<float> hlg_ref = hlg_orig, hlg_bw = hlg_orig;
        /* History with repeating pattern 1,2,3,4,... -> token 4 penalized! */
        std::vector<int32_t> hhist = {
            1, 2, 3, 4, 5, 6, 1, 2, 3, 7, 8, 9, 10, 1, 2, 3,
            2, 3, 4, 5, 2, 3, 4, 6, 7, 8, 9, 2, 3, 4, 2, 3
        };
        std::vector<int32_t> hbrk(M * HMAX, 0);
        hbrk[1 * HMAX + 5] = 1;
        std::vector<RadSampleParams> hpr(M);
        std::memset(hpr.data(), 0, M * sizeof(RadSampleParams));
        for (int r = 0; r < M; ++r) {
            hpr[r].flags = RAD_SP_DRY;
            hpr[r].dry_multiplier     = 0.8f;
            hpr[r].dry_base           = 1.75f;
            hpr[r].dry_allowed_length = 2;
            hpr[r].dry_penalty_last_n = -1;
            hpr[r].hist_len           = HMAX;
        }
        RadParam p[] = { P_I("M", M), P_I("n_vocab", V), P_I("vocab_off", 0) };
        RadTensor rt[] = { make_2d(hlg_ref.data(), RAD_F32, M, V), make_sample_params_tensor(hpr.data(), M),
                           make_2d(hhist.data(), RAD_I32, M, HMAX), make_2d(hbrk.data(), RAD_I32, M, HMAX) };
        RadArgs ra { rt, 4, p, 3, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "sample_dry", ra) && (hlg_ref != hlg_orig);
        if (g_dry_run) {
            report("sample_dry(breakers)[dry]", "sample_dry", ok, 0.0, 1e-4);
        } else {
            DevBuf dlg(M * V * 4), dpr(M * sizeof(RadSampleParams)), dhist(M * HMAX * 4), dbrk(M * HMAX * 4);
            ok = ok && dlg.upload(hlg_bw.data()) && dpr.upload(hpr.data()) && dhist.upload(hhist.data()) && dbrk.upload(hbrk.data());
            RadTensor bt[] = { make_2d(dlg.ptr, RAD_F32, M, V), make_sample_params_tensor(dpr.ptr, M),
                               make_2d(dhist.ptr, RAD_I32, M, HMAX), make_2d(dbrk.ptr, RAD_I32, M, HMAX) };
            RadArgs ba { bt, 4, p, 3, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_sample_dry", ba, s) && dlg.download(hlg_bw.data());
            const double err = max_abs_diff_f32(hlg_ref, hlg_bw);
            report("sample_dry(breakers)", "sample_dry", ok && err <= 1e-4, err, 1e-4);
        }
    }

    /* 7g. sample_ngram_ban (with whitelist) */
    {
        const int64_t M = 2, V = 64, HMAX = 12, WW = (V + 31) / 32;
        std::vector<float> hlg_orig(M * V);
        for (auto& v : hlg_orig) v = rand_f32(3.0f);
        std::vector<float> hlg_ref = hlg_orig, hlg_bw = hlg_orig;
        std::vector<int32_t> hhist = {
            5, 6, 7, 8, 5, 6, 9, 10, 11, 12, 5, 6,
            1, 2, 3, 1, 2, 4, 1, 2, 5, 6, 1, 2
        };
        std::vector<int32_t> hng = { 3, 12, 3, 12 };
        std::vector<uint32_t> hwl(M * WW, 0);
        hwl[0 * WW + 0] = (1u << 7); /* whitelist token 7 in row 0 -> 9 banned, 7 spared! */
        std::vector<RadSampleParams> hpr(M);
        std::memset(hpr.data(), 0, M * sizeof(RadSampleParams));
        for (int r = 0; r < M; ++r) hpr[r].hist_len = HMAX;
        RadParam p[] = { P_I("M", M), P_I("n_vocab", V), P_I("vocab_off", 0) };
        RadTensor rt[] = { make_2d(hlg_ref.data(), RAD_F32, M, V), make_sample_params_tensor(hpr.data(), M),
                           make_2d(hhist.data(), RAD_I32, M, HMAX), make_2d(hng.data(), RAD_I32, M, 2),
                           make_2d(hwl.data(), RAD_U32, M, WW) };
        RadArgs ra { rt, 5, p, 3, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "sample_ngram_ban", ra) && (hlg_ref != hlg_orig);
        if (g_dry_run) {
            report("sample_ngram_ban(whitelist)[dry]", "sample_ngram_ban", ok, 0.0, 0.0);
        } else {
            DevBuf dlg(M * V * 4), dpr(M * sizeof(RadSampleParams)), dhist(M * HMAX * 4), dng(M * 2 * 4), dwl(M * WW * 4);
            ok = ok && dlg.upload(hlg_bw.data()) && dpr.upload(hpr.data()) && dhist.upload(hhist.data()) &&
                 dng.upload(hng.data()) && dwl.upload(hwl.data());
            RadTensor bt[] = { make_2d(dlg.ptr, RAD_F32, M, V), make_sample_params_tensor(dpr.ptr, M),
                               make_2d(dhist.ptr, RAD_I32, M, HMAX), make_2d(dng.ptr, RAD_I32, M, 2),
                               make_2d(dwl.ptr, RAD_U32, M, WW) };
            RadArgs ba { bt, 5, p, 3, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_sample_ngram_ban", ba, s) && dlg.download(hlg_bw.data());
            const double err = max_abs_diff_f32(hlg_ref, hlg_bw);
            report("sample_ngram_ban(whitelist)", "sample_ngram_ban", ok && err == 0.0, err, 0.0);
        }
    }

    /* 7h. sample_mask (GBNF bitmask) */
    {
        const int64_t M = 3, V = 64, MW = (V + 31) / 32;
        std::vector<float> hlg_orig(M * V);
        for (auto& v : hlg_orig) v = rand_f32(3.0f);
        std::vector<float> hlg_ref = hlg_orig, hlg_bw = hlg_orig;
        std::vector<uint32_t> hmask(M * MW);
        for (auto& w : hmask) w = rand_u32();
        std::vector<RadSampleParams> hpr(M);
        std::memset(hpr.data(), 0, M * sizeof(RadSampleParams));
        hpr[0].flags = RAD_SP_MASK;
        hpr[1].flags = 0;
        hpr[2].flags = RAD_SP_MASK;
        RadParam p[] = { P_I("M", M), P_I("n_vocab", V) };
        RadTensor rt[] = { make_2d(hlg_ref.data(), RAD_F32, M, V), make_sample_params_tensor(hpr.data(), M),
                           make_2d(hmask.data(), RAD_U32, M, MW) };
        RadArgs ra { rt, 3, p, 2, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "sample_mask", ra) && (hlg_ref != hlg_orig);
        if (g_dry_run) {
            report("sample_mask(bitmask)[dry]", "sample_mask", ok, 0.0, 0.0);
        } else {
            DevBuf dlg(M * V * 4), dpr(M * sizeof(RadSampleParams)), dmask(M * MW * 4);
            ok = ok && dlg.upload(hlg_bw.data()) && dpr.upload(hpr.data()) && dmask.upload(hmask.data());
            RadTensor bt[] = { make_2d(dlg.ptr, RAD_F32, M, V), make_sample_params_tensor(dpr.ptr, M),
                               make_2d(dmask.ptr, RAD_U32, M, MW) };
            RadArgs ba { bt, 3, p, 2, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_sample_mask", ba, s) && dlg.download(hlg_bw.data());
            const double err = max_abs_diff_f32(hlg_ref, hlg_bw);
            report("sample_mask(bitmask)", "sample_mask", ok && err == 0.0, err, 0.0);
        }
    }

    /* 7i. Candidate narrowers: sample_topp, sample_minp, sample_typical, sample_xtc */
    {
        const int64_t M = 3, NC = 16;
        std::vector<int32_t> hci_orig(M * NC);
        std::vector<float>   hcv_orig(M * NC);
        for (int r = 0; r < M; ++r) {
            for (int c = 0; c < NC; ++c) {
                hci_orig[r * NC + c] = (c < 12) ? (r * 100 + c) : -1;
                hcv_orig[r * NC + c] = (c < 12) ? (4.0f - 0.55f * c) : -std::numeric_limits<float>::infinity();
            }
        }
        std::vector<RadSampleParams> hpr(M);
        std::memset(hpr.data(), 0, M * sizeof(RadSampleParams));
        for (int r = 0; r < M; ++r) {
            hpr[r].flags           = RAD_SP_XTC;
            hpr[r].top_p           = 0.75f;
            hpr[r].min_p           = 0.15f;
            hpr[r].typical_p       = 0.70f;
            hpr[r].xtc_probability = 1.0f;
            hpr[r].xtc_threshold   = 0.05f;
            hpr[r].seed            = 0x123456789ABCDEF0ull + static_cast<uint64_t>(r) * 31ull;
            hpr[r].pos             = static_cast<uint32_t>(r + 3);
        }
        const char* ops[] = { "sample_topp", "sample_minp", "sample_typical", "sample_xtc" };
        const char* kns[] = { "bw_sample_topp", "bw_sample_minp", "bw_sample_typical", "bw_sample_xtc" };
        for (int i = 0; i < 4; ++i) {
            std::vector<int32_t> ci_ref = hci_orig, ci_bw = hci_orig;
            std::vector<float>   cv_ref = hcv_orig, cv_bw = hcv_orig;
            RadParam p[] = { P_I("M", M), P_I("n_cand", NC) };
            RadTensor rt[] = { make_2d(ci_ref.data(), RAD_I32, M, NC), make_2d(cv_ref.data(), RAD_F32, M, NC),
                               make_sample_params_tensor(hpr.data(), M) };
            RadArgs ra { rt, 3, p, 2, nullptr, 0, nullptr, 0, 1, -1, 0 };
            bool ok = launch_ref_ok(ref, ops[i], ra) && (ci_ref != hci_orig);
            if (g_dry_run) {
                report((std::string(ops[i]) + "[dry]").c_str(), ops[i], ok, 0.0, 0.0);
            } else {
                DevBuf dci(M * NC * 4), dcv(M * NC * 4), dpr(M * sizeof(RadSampleParams));
                ok = ok && dci.upload(ci_bw.data()) && dcv.upload(cv_bw.data()) && dpr.upload(hpr.data());
                RadTensor bt[] = { make_2d(dci.ptr, RAD_I32, M, NC), make_2d(dcv.ptr, RAD_F32, M, NC),
                                   make_sample_params_tensor(dpr.ptr, M) };
                RadArgs ba { bt, 3, p, 2, nullptr, 0, nullptr, 0, 1, -1, 0 };
                ok = ok && launch_bw_ok(bw, kns[i], ba, s) && dci.download(ci_bw.data()) && dcv.download(cv_bw.data());
                const bool eq = (ci_ref == ci_bw) && (max_abs_diff_f32(cv_ref, cv_bw) <= 1e-6);
                report(ops[i], ops[i], ok && eq, eq ? 0.0 : 1.0, 0.0);
            }
        }
    }

    /* 7j. sample_logprobs (raw distribution stats + top-k + vocab_off) */
    {
        const int64_t M = 3, V = 64, K = 5, W = 2 + 2 * K, voff = 200;
        std::vector<float> hlg(M * V);
        for (auto& v : hlg) v = rand_f32(4.0f);
        std::vector<RadSampleParams> hpr(M);
        std::memset(hpr.data(), 0, M * sizeof(RadSampleParams));
        hpr[0].flags = RAD_SP_LOGPROBS;
        hpr[1].flags = 0;
        hpr[2].flags = RAD_SP_LOGPROBS;
        std::vector<float> hst_ref(M * W, -99.0f), hst_bw(M * W, -99.0f);
        RadParam p[] = { P_I("M", M), P_I("n_vocab", V), P_I("k", K), P_I("vocab_off", voff) };
        RadTensor rt[] = { make_2d(hlg.data(), RAD_F32, M, V), make_sample_params_tensor(hpr.data(), M),
                           make_2d(hst_ref.data(), RAD_F32, M, W) };
        RadArgs ra { rt, 3, p, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "sample_logprobs", ra) && (hst_ref[0] != -99.0f) && (hst_ref[1 * W] == -99.0f);
        if (g_dry_run) {
            report("sample_logprobs(k=5,voff)[dry]", "sample_logprobs", ok, 0.0, 1e-4);
        } else {
            DevBuf dlg(M * V * 4), dpr(M * sizeof(RadSampleParams)), dst(M * W * 4);
            ok = ok && dlg.upload(hlg.data()) && dpr.upload(hpr.data()) && dst.upload(hst_bw.data());
            RadTensor bt[] = { make_2d(dlg.ptr, RAD_F32, M, V), make_sample_params_tensor(dpr.ptr, M),
                               make_2d(dst.ptr, RAD_F32, M, W) };
            RadArgs ba { bt, 3, p, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_sample_logprobs", ba, s) && dst.download(hst_bw.data());
            const double ratio = f32_rel_check(hst_ref, hst_bw, 1e-4, 1e-4);
            report("sample_logprobs(k=5,voff)", "sample_logprobs", ok && ratio <= 1.0, ratio, 1.0);
        }
    }

    /* 7k. Production sampler stress: V=100278 top_k=0 n_cand=1024 2-level radix-select
     *     (Row 0: peaked N(0,2) + +-0.0 tie; Row 1: GBNF 99.9% -INF masked!), typical n_cand=1024,
     *     and all-(-INF) / +INF logprobs NaN guard (P1-5). */
    {
        const int64_t M = 2, V = 100278, NC = 1024;
        std::vector<float> hlg(static_cast<size_t>(M * V));
        /* Row 0: peaked Gaussian-like distribution + exact tie + -0.0/+0.0 tie -> exercises Pass 1b! */
        for (int64_t i = 0; i < V; ++i) {
            const float g = rand_f32(1.0f) + rand_f32(1.0f) + rand_f32(1.0f) + rand_f32(1.0f);
            hlg[static_cast<size_t>(i)] = g * 1.5f;
        }
        hlg[42] = 25.0f; hlg[100277] = 25.0f;
        hlg[100] = -0.0f; hlg[200] = +0.0f;
        /* Row 1: GBNF-masked (only 64 finite tokens, 100,214 -INF) -> exercises mode==2 -INF fill! */
        for (int64_t i = 0; i < V; ++i)
            hlg[static_cast<size_t>(V + i)] = -std::numeric_limits<float>::infinity();
        for (int64_t j = 0; j < 64; ++j)
            hlg[static_cast<size_t>(V + j * 1500 + 7)] = 10.0f - static_cast<float>(j) * 0.1f;

        std::vector<RadSampleParams> hpr(M);
        std::memset(hpr.data(), 0, M * sizeof(RadSampleParams));
        for (int64_t m = 0; m < M; ++m) {
            hpr[static_cast<size_t>(m)].top_k     = 0; /* k = n_cand = 1024 */
            hpr[static_cast<size_t>(m)].typical_p = 0.85f;
        }
        std::vector<int32_t> ci_ref(static_cast<size_t>(M * NC)), ci_bw(static_cast<size_t>(M * NC));
        std::vector<float>   cv_ref(static_cast<size_t>(M * NC)), cv_bw(static_cast<size_t>(M * NC));
        RadParam pt[] = { P_I("M", M), P_I("n_vocab", V), P_I("vocab_off", 0) };
        RadTensor rtt[] = { make_2d(hlg.data(), RAD_F32, M, V), make_sample_params_tensor(hpr.data(), M),
                            make_2d(ci_ref.data(), RAD_I32, M, NC), make_2d(cv_ref.data(), RAD_F32, M, NC) };
        RadArgs rat { rtt, 4, pt, 3, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "sample_topk", rat) && (ci_ref[0] == 42) && (ci_ref[1] == 100277);
        /* Also run typical_p at n_cand=1024 on top of ci_ref/cv_ref */
        std::vector<int32_t> ci_typ_ref = ci_ref, ci_typ_bw = ci_ref;
        std::vector<float>   cv_typ_ref = cv_ref, cv_typ_bw = cv_ref;
        RadParam pn[] = { P_I("M", M), P_I("n_cand", NC) };
        RadTensor rtn[] = { make_2d(ci_typ_ref.data(), RAD_I32, M, NC), make_2d(cv_typ_ref.data(), RAD_F32, M, NC),
                            make_sample_params_tensor(hpr.data(), M) };
        RadArgs ran { rtn, 3, pn, 2, nullptr, 0, nullptr, 0, 1, -1, 0 };
        ok = ok && launch_ref_ok(ref, "sample_typical", ran);
        if (g_dry_run) {
            report("sample_topk+typical(V=100278,radix+GBNF)[dry]", "sample_topk", ok, 0.0, 0.0);
        } else {
            DevBuf dlg(M * V * 4), dpr(M * sizeof(RadSampleParams)), dci(M * NC * 4), dcv(M * NC * 4);
            ok = ok && dlg.upload(hlg.data()) && dpr.upload(hpr.data());
            RadTensor btt[] = { make_2d(dlg.ptr, RAD_F32, M, V), make_sample_params_tensor(dpr.ptr, M),
                                make_2d(dci.ptr, RAD_I32, M, NC), make_2d(dcv.ptr, RAD_F32, M, NC) };
            RadArgs bat { btt, 4, pt, 3, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_sample_topk", bat, s) &&
                 dci.download(ci_bw.data()) && dcv.download(cv_bw.data());
            const bool topk_eq = (ci_ref == ci_bw) && (cv_ref == cv_bw);
            /* Now narrow the exact same candidates with bw_sample_typical (SMEM!) */
            RadTensor btn[] = { make_2d(dci.ptr, RAD_I32, M, NC), make_2d(dcv.ptr, RAD_F32, M, NC),
                                make_sample_params_tensor(dpr.ptr, M) };
            RadArgs ban { btn, 3, pn, 2, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_sample_typical", ban, s) &&
                 dci.download(ci_typ_bw.data()) && dcv.download(cv_typ_bw.data());
            const bool typ_eq = (ci_typ_ref == ci_typ_bw);
            report("sample_topk+typical(V=100278,radix+GBNF)", "sample_topk", ok && topk_eq && typ_eq,
                   (topk_eq && typ_eq) ? 0.0 : 1.0, 0.0);
        }

        /* All-(-INF) and +INF logprobs NaN guard (P1-5) */
        const int64_t MV = 2, LV = 64, LK = 4, LW = 2 + 2 * LK;
        std::vector<float> hl_edge(MV * LV, -std::numeric_limits<float>::infinity());
        hl_edge[1 * LV + 3] = std::numeric_limits<float>::infinity();
        hl_edge[1 * LV + 9] = 1.0f;
        std::vector<float> hst_bw(MV * LW, 0.0f);
        RadParam pl[] = { P_I("M", MV), P_I("n_vocab", LV), P_I("k", LK), P_I("vocab_off", 0) };
        if (g_dry_run) {
            report("sample_logprobs(all_-inf_+inf_noNaN)[dry]", "sample_logprobs", true, 0.0, 0.0);
        } else {
            DevBuf dlg(MV * LV * 4), dst(MV * LW * 4);
            bool lok = dlg.upload(hl_edge.data());
            RadTensor empty_pr {};
            RadTensor btl[] = { make_2d(dlg.ptr, RAD_F32, MV, LV), empty_pr, make_2d(dst.ptr, RAD_F32, MV, LW) };
            RadArgs bal { btl, 3, pl, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
            lok = lok && launch_bw_ok(bw, "bw_sample_logprobs", bal, s) && dst.download(hst_bw.data());
            const bool no_nan = !std::isnan(hst_bw[1]) && (hst_bw[1] == 0.0f) &&
                                !std::isnan(hst_bw[LW + 1]) && (hst_bw[LW + 1] == 1.0f);
            report("sample_logprobs(all_-inf_+inf_noNaN)", "sample_logprobs", lok && no_nan,
                   no_nan ? 0.0 : 1.0, 0.0);
        }
    }

    /* 7g. sample_logit_bias: finite-only sparse additive bias, duplicate summation,
     *     non-finite/zero bias filtering, and OOB row/col rejection */
    {
        const int64_t M = 4, V = 32, E = 10;
        std::vector<float> hlg_ref(static_cast<size_t>(M * V), 0.0f);
        hlg_ref[0 * V + 3] = 5.0f;
        hlg_ref[1 * V + 5] = -std::numeric_limits<float>::infinity();
        hlg_ref[2 * V + 5] = std::numeric_limits<float>::quiet_NaN();
        hlg_ref[3 * V + 9] = 1.5f;
        std::vector<float> hlg_bw = hlg_ref;
        std::vector<int32_t> pairs = {
            0, 5,   1, 5,   2, 5,   3, 9,   3, 9,
            -1, 0,  0, 32,  0, 3,   0, 3,   0, 3,
        };
        std::vector<float> vals = {
            8.0f, 100.0f, 100.0f, 4.0f, 3.0f,
            50.0f, 50.0f,
            std::numeric_limits<float>::quiet_NaN(),
            std::numeric_limits<float>::infinity(),
            0.0f,
        };
        RadParam p[] = { P_I("M", M), P_I("n_vocab", V) };
        RadTensor rt[] = { make_2d(hlg_ref.data(), RAD_F32, M, V),
                           make_2d(pairs.data(), RAD_I32, E, 2),
                           make_1d(vals.data(), RAD_F32, E) };
        RadArgs ra { rt, 3, p, 2, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "sample_logit_bias", ra) &&
                  std::fabs(hlg_ref[0 * V + 3] - 5.0f) < 1e-6f &&
                  std::fabs(hlg_ref[0 * V + 5] - 8.0f) < 1e-6f &&
                  std::isinf(hlg_ref[1 * V + 5]) && hlg_ref[1 * V + 5] < 0.0f &&
                  std::isnan(hlg_ref[2 * V + 5]) &&
                  std::fabs(hlg_ref[3 * V + 9] - 8.5f) < 1e-6f;
        if (g_dry_run) {
            report("sample_logit_bias(finite+dup)[dry]", "sample_logit_bias", ok, 0.0, 1e-6);
        } else {
            DevBuf dlg(hlg_bw.size() * 4), dp(pairs.size() * 4), dv(vals.size() * 4);
            ok = ok && dlg.upload(hlg_bw.data()) && dp.upload(pairs.data()) && dv.upload(vals.data());
            RadTensor bt[] = { make_2d(dlg.ptr, RAD_F32, M, V),
                               make_2d(dp.ptr, RAD_I32, E, 2),
                               make_1d(dv.ptr, RAD_F32, E) };
            RadArgs ba { bt, 3, p, 2, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_sample_logit_bias", ba, s) && dlg.download(hlg_bw.data());
            /* max_abs_diff_f32 returns +inf on any NaN or +/-inf mismatch (fails closed). */
            const double err = max_abs_diff_f32(hlg_ref, hlg_bw);
            report("sample_logit_bias(finite+dup)", "sample_logit_bias", ok && err <= 1e-6, err, 1e-6);
        }
    }

    /* 7h. sample_reject: exact stochastic rejection sampling across all optional operand modes:
     *     (a) scrambled draft_probs + draft_idx + greedy untouched + no-draft fallback
     *     (b) positional draft_probs without draft_idx
     *     (c) no draft_probs / no draft_idx (deterministic q>=1 reject/resample & q<=0 accept) */
    {
        const RadTensor null_t {};
        /* (a) Scrambled draft shortlist + greedy untouched + no-draft fallback */
        {
            const int64_t M = 5, NC = 4;
            std::vector<int32_t> cidx = {
                11, 4, 14, 1,
                11, 4, 14, 1,
                2,  3, -1, -1,
                11, 4, 14, 1,
                0,  1, -1, -1,
            };
            std::vector<float> cval = {
                1.4f, 1.0f, 0.5f, 0.2f,
                1.4f, 1.0f, 0.5f, 0.2f,
                0.0f, 0.0f, -std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
                1.4f, 1.0f, 0.5f, 0.2f,
                0.0f, 0.0f, -std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
            };
            std::vector<RadSampleParams> hpr(static_cast<size_t>(M));
            for (int64_t m = 0; m < M; ++m) {
                std::memset(&hpr[static_cast<size_t>(m)], 0, sizeof(RadSampleParams));
                hpr[static_cast<size_t>(m)].temp = 1.0f;
                hpr[static_cast<size_t>(m)].seed = 4242ull + static_cast<uint64_t>(m);
            }
            hpr[3].flags = RAD_SP_GREEDY;
            std::vector<int32_t> dtok = { 14, 11, 2, 14, -1 };
            std::vector<float>   dq   = { 0.65f, 0.20f, 0.50f, 0.65f, 0.0f };
            std::vector<float>   dprob = {
                0.05f, 0.65f, 0.20f, 0.10f,
                0.05f, 0.65f, 0.20f, 0.10f,
                0.50f, 0.50f, 0.00f, 0.00f,
                0.05f, 0.65f, 0.20f, 0.10f,
                0.00f, 0.00f, 0.00f, 0.00f,
            };
            std::vector<int32_t> didx = {
                1, 14, 11, 4,
                1, 14, 11, 4,
                2,  3, -1, -1,
                1, 14, 11, 4,
                -1, -1, -1, -1,
            };
            constexpr int32_t kGreedySentinel = 777;
            std::vector<int32_t> htok_ref(static_cast<size_t>(M), -9), htok_bw(static_cast<size_t>(M), -9);
            htok_ref[3] = kGreedySentinel;
            htok_bw[3]  = kGreedySentinel;
            RadParam p[] = { P_I("M", M), P_I("n_cand", NC) };
            RadTensor rt[] = {
                make_2d(cidx.data(), RAD_I32, M, NC),
                make_2d(cval.data(), RAD_F32, M, NC),
                make_sample_params_tensor(hpr.data(), M),
                make_1d(dtok.data(), RAD_I32, M),
                make_1d(dq.data(), RAD_F32, M),
                make_2d(dprob.data(), RAD_F32, M, NC),
                make_2d(didx.data(), RAD_I32, M, NC),
                make_1d(htok_ref.data(), RAD_I32, M),
            };
            RadArgs ra { rt, 8, p, 2, nullptr, 0, nullptr, 0, 1, -1, 0 };
            bool ok = launch_ref_ok(ref, "sample_reject", ra) && (htok_ref[3] == kGreedySentinel);
            for (int64_t m = 0; m < M; ++m) ok = ok && htok_ref[static_cast<size_t>(m)] >= 0;
            if (g_dry_run) {
                report("sample_reject(scrambled+greedy)[dry]", "sample_reject", ok, 0.0, 0.0);
            } else {
                DevBuf dci(cidx.size() * 4), dcv(cval.size() * 4), dpr(hpr.size() * sizeof(RadSampleParams)),
                       ddt(dtok.size() * 4), ddq(dq.size() * 4), ddp(dprob.size() * 4), ddi(didx.size() * 4),
                       dtk(htok_bw.size() * 4);
                ok = ok && dci.upload(cidx.data()) && dcv.upload(cval.data()) && dpr.upload(hpr.data()) &&
                     ddt.upload(dtok.data()) && ddq.upload(dq.data()) && ddp.upload(dprob.data()) &&
                     ddi.upload(didx.data()) && dtk.upload(htok_bw.data());
                RadTensor bt[] = {
                    make_2d(dci.ptr, RAD_I32, M, NC),
                    make_2d(dcv.ptr, RAD_F32, M, NC),
                    make_sample_params_tensor(dpr.ptr, M),
                    make_1d(ddt.ptr, RAD_I32, M),
                    make_1d(ddq.ptr, RAD_F32, M),
                    make_2d(ddp.ptr, RAD_F32, M, NC),
                    make_2d(ddi.ptr, RAD_I32, M, NC),
                    make_1d(dtk.ptr, RAD_I32, M),
                };
                RadArgs ba { bt, 8, p, 2, nullptr, 0, nullptr, 0, 1, -1, 0 };
                ok = ok && launch_bw_ok(bw, "bw_sample_reject", ba, s) && dtk.download(htok_bw.data());
                const bool exact = (htok_ref == htok_bw) && (htok_bw[3] == kGreedySentinel);
                report("sample_reject(scrambled+greedy)", "sample_reject", ok && exact, exact ? 0.0 : 1.0, 0.0);
            }
        }

        /* (b) Positional draft_probs without draft_idx & (c) no draft_probs / no draft_idx (q>=1) */
        {
            const int64_t M = 3, NC = 4;
            std::vector<int32_t> cidx = {
                11, 4, 14, 1,
                11, 4, 14, 1,
                11, 4, 14, 1,
            };
            std::vector<float> cval = {
                1.4f, 1.0f, 0.5f, 0.2f,
                1.4f, 1.0f, 0.5f, 0.2f,
                1.4f, 1.0f, 0.5f, 0.2f,
            };
            std::vector<RadSampleParams> hpr(static_cast<size_t>(M));
            for (int64_t m = 0; m < M; ++m) {
                std::memset(&hpr[static_cast<size_t>(m)], 0, sizeof(RadSampleParams));
                hpr[static_cast<size_t>(m)].temp = 1.0f;
                hpr[static_cast<size_t>(m)].seed = 9001ull + static_cast<uint64_t>(m);
            }
            std::vector<int32_t> dtok  = { 14, 11, 1 };
            std::vector<float>   dq    = { 1.0f, 0.05f, 1.0f };
            std::vector<float>   dprob = {
                0.10f, 0.15f, 0.70f, 0.05f,
                0.05f, 0.45f, 0.30f, 0.20f,
                0.20f, 0.20f, 0.20f, 0.40f,
            };
            RadParam p[] = { P_I("M", M), P_I("n_cand", NC) };
            for (int mode = 0; mode < 2; ++mode) {
                const bool with_dp = (mode == 0);
                std::vector<int32_t> htok_ref(static_cast<size_t>(M), -9), htok_bw(static_cast<size_t>(M), -9);
                RadTensor rt[] = {
                    make_2d(cidx.data(), RAD_I32, M, NC),
                    make_2d(cval.data(), RAD_F32, M, NC),
                    make_sample_params_tensor(hpr.data(), M),
                    make_1d(dtok.data(), RAD_I32, M),
                    make_1d(dq.data(), RAD_F32, M),
                    with_dp ? make_2d(dprob.data(), RAD_F32, M, NC) : null_t,
                    null_t,
                    make_1d(htok_ref.data(), RAD_I32, M),
                };
                RadArgs ra { rt, 8, p, 2, nullptr, 0, nullptr, 0, 1, -1, 0 };
                bool ok = launch_ref_ok(ref, "sample_reject", ra);
                for (int64_t m = 0; m < M; ++m) ok = ok && htok_ref[static_cast<size_t>(m)] >= 0;
                const char* tag_dry = with_dp ? "sample_reject(dp_only)[dry]" : "sample_reject(no_dp_q1)[dry]";
                const char* tag_gpu = with_dp ? "sample_reject(dp_only)"      : "sample_reject(no_dp_q1)";
                if (g_dry_run) {
                    report(tag_dry, "sample_reject", ok, 0.0, 0.0);
                } else {
                    DevBuf dci(cidx.size() * 4), dcv(cval.size() * 4), dpr(hpr.size() * sizeof(RadSampleParams)),
                           ddt(dtok.size() * 4), ddq(dq.size() * 4),
                           ddp(with_dp ? dprob.size() * 4 : 0), dtk(htok_bw.size() * 4);
                    ok = ok && dci.upload(cidx.data()) && dcv.upload(cval.data()) && dpr.upload(hpr.data()) &&
                         ddt.upload(dtok.data()) && ddq.upload(dq.data()) &&
                         (!with_dp || ddp.upload(dprob.data()));
                    RadTensor bt[] = {
                        make_2d(dci.ptr, RAD_I32, M, NC),
                        make_2d(dcv.ptr, RAD_F32, M, NC),
                        make_sample_params_tensor(dpr.ptr, M),
                        make_1d(ddt.ptr, RAD_I32, M),
                        make_1d(ddq.ptr, RAD_F32, M),
                        with_dp ? make_2d(ddp.ptr, RAD_F32, M, NC) : null_t,
                        null_t,
                        make_1d(dtk.ptr, RAD_I32, M),
                    };
                    RadArgs ba { bt, 8, p, 2, nullptr, 0, nullptr, 0, 1, -1, 0 };
                    ok = ok && launch_bw_ok(bw, "bw_sample_reject", ba, s) && dtk.download(htok_bw.data());
                    const bool exact = (htok_ref == htok_bw);
                    report(tag_gpu, "sample_reject", ok && exact, exact ? 0.0 : 1.0, 0.0);
                }
            }
        }
    }
}

/* ================================================================== 7.5 Activation Quantizers & FWHT-128 */

void test_quant_act(const LoadedPlugin& bw, const LoadedPlugin& ref, cudaStream_t s) {
    /* A. had_quant_act_i8g: group=128 (IQR-V4) and group=256 (IQ8R) */
    for (int64_t grp : { int64_t(128), int64_t(256) }) {
        const int64_t M = 5, N = 512, ngrp = N / grp;
        std::vector<uint16_t> hx(M * N);
        for (auto& v : hx) v = rad_f32_to_bf16(rand_f32(2.0f));
        std::vector<int8_t> hq_ref(M * N, 0), hq_bw(M * N, 0);
        std::vector<float>  hs_ref(M * ngrp, 0.0f), hs_bw(M * ngrp, 0.0f);
        RadParam p[] = { P_I("M", M), P_I("n", N), P_I("group", grp), P_S("dtype", "bf16") };
        RadTensor rt[] = { make_2d(hx.data(), RAD_BF16, M, N), make_2d(hq_ref.data(), RAD_I8, M, N),
                           make_2d(hs_ref.data(), RAD_F32, M, ngrp) };
        RadArgs ra { rt, 3, p, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "had_quant_act_i8g", ra);
        const std::string tname = "had_quant_act_i8g(g=" + std::to_string(grp) + ")";
        if (g_dry_run) {
            report((tname + "[dry]").c_str(), "had_quant_act_i8g", ok, 0.0, 1.0);
        } else {
            DevBuf dx(M * N * 2), dq(M * N), ds(M * ngrp * 4);
            ok = ok && dx.upload(hx.data());
            RadTensor bt[] = { make_2d(dx.ptr, RAD_BF16, M, N), make_2d(dq.ptr, RAD_I8, M, N),
                               make_2d(ds.ptr, RAD_F32, M, ngrp) };
            RadArgs ba { bt, 3, p, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
            const char* kn = (grp == 256) ? "bw_had_quant_act_iq8r" : "bw_had_quant_act_i8g";
            ok = ok && launch_bw_ok(bw, kn, ba, s) &&
                 dq.download(hq_bw.data()) && ds.download(hs_bw.data());
            int max_qdiff = 0;
            for (size_t i = 0; i < hq_ref.size(); ++i)
                max_qdiff = std::max(max_qdiff, std::abs(int(hq_ref[i]) - int(hq_bw[i])));
            const double s_ratio = f32_rel_check(hs_ref, hs_bw, 1e-4, 1e-6);
            report(tname.c_str(), "had_quant_act_i8g", ok && max_qdiff <= 1 && s_ratio <= 1.0,
                   double(max_qdiff), 1.0);
        }
    }

    /* B. rmsnorm_had_quant_i8g (g=128 + g=256 IQ8R + res==out_bf16 aliasing check P1-3!) */
    for (int64_t grp : { int64_t(128), int64_t(256) }) {
        const int64_t M = 4, N = 512, ngrp = N / grp;
        const bool alias_res_ob = (grp == 256);
        std::vector<uint16_t> hx(M * N), hres_orig(M * N), hw(N);
        for (auto& v : hx) v = rad_f32_to_bf16(rand_f32(1.0f));
        for (auto& v : hres_orig) v = rad_f32_to_bf16(rand_f32(1.0f));
        for (auto& v : hw) v = rad_f32_to_bf16(0.5f + rand_f32(0.4f));
        std::vector<uint16_t> hres_ref = hres_orig, hres_bw = hres_orig;
        std::vector<uint16_t> hob_ref(M * N, 0), hob_bw(M * N, 0);
        std::vector<int8_t> hq_ref(M * N, 0), hq_bw(M * N, 0);
        std::vector<float>  hs_ref(M * ngrp, 0.0f), hs_bw(M * ngrp, 0.0f);

        RadParam pr1[] = { P_I("M", M), P_I("n", N), P_F("eps", 1e-6), P_S("dtype", "bf16"), P_F("wadd", 0.0) };
        RadTensor rtr1[] = { make_2d(hx.data(), RAD_BF16, M, N), make_2d(hres_orig.data(), RAD_BF16, M, N),
                             make_1d(hw.data(), RAD_BF16, N), make_2d(hob_ref.data(), RAD_BF16, M, N),
                             make_2d(hres_ref.data(), RAD_BF16, M, N) };
        RadArgs rar1 { rtr1, 5, pr1, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
        RadParam pr2[] = { P_I("M", M), P_I("n", N), P_I("group", grp), P_S("dtype", "bf16") };
        RadTensor rtr2[] = { make_2d(hob_ref.data(), RAD_BF16, M, N), make_2d(hq_ref.data(), RAD_I8, M, N),
                             make_2d(hs_ref.data(), RAD_F32, M, ngrp) };
        RadArgs rar2 { rtr2, 3, pr2, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "rmsnorm_add", rar1) && launch_ref_ok(ref, "had_quant_act_i8g", rar2);
        const std::string tname = std::string("rmsnorm_had_quant(g=") + std::to_string(grp) +
                                  (alias_res_ob ? ",res==ob)" : ",res+ob)");
        if (g_dry_run) {
            report((tname + "[dry]").c_str(), "rmsnorm_had_quant_i8g", ok, 0.0, 2.0);
        } else {
            DevBuf dx(M * N * 2), dres(M * N * 2), dw(N * 2), dq(M * N), ds(M * ngrp * 4), dob(M * N * 2);
            ok = ok && dx.upload(hx.data()) && dres.upload(hres_bw.data()) && dw.upload(hw.data());
            RadParam pb[] = { P_I("M", M), P_I("n", N), P_F("eps", 1e-6), P_I("group", grp),
                              P_S("dtype", "bf16"), P_F("wadd", 0.0) };
            void* ob_ptr = alias_res_ob ? dres.ptr : dob.ptr;
            RadTensor bt[] = { make_2d(dx.ptr, RAD_BF16, M, N), make_2d(dres.ptr, RAD_BF16, M, N),
                               make_1d(dw.ptr, RAD_BF16, N), make_2d(dq.ptr, RAD_I8, M, N),
                               make_2d(ds.ptr, RAD_F32, M, ngrp), make_2d(ob_ptr, RAD_BF16, M, N) };
            RadArgs ba { bt, 6, pb, 6, nullptr, 0, nullptr, 0, 1, -1, 0 };
            const char* kn = (grp == 256) ? "bw_rmsnorm_had_quant_iq8r" : "bw_rmsnorm_had_quant_i8g";
            ok = ok && launch_bw_ok(bw, kn, ba, s) &&
                 dres.download(hres_bw.data()) && dq.download(hq_bw.data()) && ds.download(hs_bw.data());
            if (!alias_res_ob) ok = ok && dob.download(hob_bw.data());
            else hob_bw = hres_bw;
            int max_qdiff = 0;
            for (size_t i = 0; i < hq_ref.size(); ++i)
                max_qdiff = std::max(max_qdiff, std::abs(int(hq_ref[i]) - int(hq_bw[i])));
            const double ob_r = bf16_ulp_check(hob_ref, hob_bw, 2.0, 1e-4);
            const double rs_r = alias_res_ob ? 0.0 : bf16_ulp_check(hres_ref, hres_bw, 1.0, 1e-4);
            const double sc_r = f32_rel_check(hs_ref, hs_bw, 1e-2, 1e-4);
            report(tname.c_str(), "rmsnorm_had_quant_i8g",
                   ok && max_qdiff <= 2 && ob_r <= 1.0 && rs_r <= 1.0 && sc_r <= 1.0,
                   double(max_qdiff), 2.0);
        }
    }

    /* C. gated_had_quant_i8g, swiglu_clamped_had_quant_i8g (limit=20.0), & gate_had_quant_i8g (g=128 & 256) */
    for (int64_t grp : { int64_t(128), int64_t(256) }) {
        const int64_t M = 4, N = 512, ngrp = N / grp;
        std::vector<uint16_t> hgu(M * 2 * N), hgate(M * N), hx(M * N);
        for (auto& v : hgu)   v = rad_f32_to_bf16(rand_f32(25.0f));
        for (auto& v : hgate) v = rad_f32_to_bf16(rand_f32(2.0f));
        for (auto& v : hx)    v = rad_f32_to_bf16(rand_f32(2.0f));

        /* gated_had_quant_i8g */
        {
            std::vector<uint16_t> hob_ref(M * N), hob_bw(M * N);
            std::vector<int8_t> hq_ref(M * N), hq_bw(M * N);
            std::vector<float>  hs_ref(M * ngrp), hs_bw(M * ngrp);
            RadParam p1[] = { P_I("M", M), P_I("n", N), P_S("dtype", "bf16") };
            RadTensor rt1[] = { make_2d(hgu.data(), RAD_BF16, M, 2 * N), make_2d(hob_ref.data(), RAD_BF16, M, N) };
            RadArgs ra1 { rt1, 2, p1, 3, nullptr, 0, nullptr, 0, 1, -1, 0 };
            RadParam p2[] = { P_I("M", M), P_I("n", N), P_I("group", grp), P_S("dtype", "bf16") };
            RadTensor rt2[] = { make_2d(hob_ref.data(), RAD_BF16, M, N), make_2d(hq_ref.data(), RAD_I8, M, N),
                                make_2d(hs_ref.data(), RAD_F32, M, ngrp) };
            RadArgs ra2 { rt2, 3, p2, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
            bool ok = launch_ref_ok(ref, "silu_mul", ra1) && launch_ref_ok(ref, "had_quant_act_i8g", ra2);
            const std::string tname = "gated_had_quant(silu,g=" + std::to_string(grp) + ")";
            if (g_dry_run) {
                report((tname + "[dry]").c_str(), "gated_had_quant_i8g", ok, 0.0, 2.0);
            } else {
                DevBuf dgu(M * 2 * N * 2), dq(M * N), ds(M * ngrp * 4), dob(M * N * 2);
                ok = ok && dgu.upload(hgu.data());
                RadParam pb[] = { P_I("M", M), P_I("n", N), P_I("group", grp), P_S("dtype", "bf16"), P_S("act", "silu") };
                RadTensor bt[] = { make_2d(dgu.ptr, RAD_BF16, M, 2 * N), make_2d(dq.ptr, RAD_I8, M, N),
                                   make_2d(ds.ptr, RAD_F32, M, ngrp), make_2d(dob.ptr, RAD_BF16, M, N) };
                RadArgs ba { bt, 4, pb, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
                const char* kn = (grp == 256) ? "bw_gated_had_quant_iq8r" : "bw_gated_had_quant_i8g";
                ok = ok && launch_bw_ok(bw, kn, ba, s) &&
                     dq.download(hq_bw.data()) && ds.download(hs_bw.data()) && dob.download(hob_bw.data());
                int max_qdiff = 0;
                for (size_t i = 0; i < hq_ref.size(); ++i)
                    max_qdiff = std::max(max_qdiff, std::abs(int(hq_ref[i]) - int(hq_bw[i])));
                const double ob_r = bf16_ulp_check(hob_ref, hob_bw, 2.0, 1e-4);
                report(tname.c_str(), "gated_had_quant_i8g",
                       ok && max_qdiff <= 2 && ob_r <= 1.0, double(max_qdiff), 2.0);
            }
        }

        /* swiglu_clamped_had_quant_i8g (Ripple-65B limit=20.0!) */
        {
            std::vector<uint16_t> hob_ref(M * N), hob_bw(M * N);
            std::vector<int8_t> hq_ref(M * N), hq_bw(M * N);
            std::vector<float>  hs_ref(M * ngrp), hs_bw(M * ngrp);
            RadParam p1[] = { P_I("M", M), P_I("n", N), P_F("limit", 20.0), P_S("dtype", "bf16") };
            RadTensor rt1[] = { make_2d(hgu.data(), RAD_BF16, M, 2 * N), make_2d(hob_ref.data(), RAD_BF16, M, N) };
            RadArgs ra1 { rt1, 2, p1, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
            RadParam p2[] = { P_I("M", M), P_I("n", N), P_I("group", grp), P_S("dtype", "bf16") };
            RadTensor rt2[] = { make_2d(hob_ref.data(), RAD_BF16, M, N), make_2d(hq_ref.data(), RAD_I8, M, N),
                                make_2d(hs_ref.data(), RAD_F32, M, ngrp) };
            RadArgs ra2 { rt2, 3, p2, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
            bool ok = launch_ref_ok(ref, "swiglu_clamped", ra1) && launch_ref_ok(ref, "had_quant_act_i8g", ra2);
            const std::string tname = "swiglu_clamped_had_quant(g=" + std::to_string(grp) + ")";
            if (g_dry_run) {
                report((tname + "[dry]").c_str(), "swiglu_clamped_had_quant_i8g", ok, 0.0, 2.0);
            } else {
                DevBuf dgu(M * 2 * N * 2), dq(M * N), ds(M * ngrp * 4), dob(M * N * 2);
                ok = ok && dgu.upload(hgu.data());
                RadParam pb[] = { P_I("M", M), P_I("n", N), P_F("limit", 20.0), P_I("group", grp), P_S("dtype", "bf16") };
                RadTensor bt[] = { make_2d(dgu.ptr, RAD_BF16, M, 2 * N), make_2d(dq.ptr, RAD_I8, M, N),
                                   make_2d(ds.ptr, RAD_F32, M, ngrp), make_2d(dob.ptr, RAD_BF16, M, N) };
                RadArgs ba { bt, 4, pb, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
                const char* kn = (grp == 256) ? "bw_swiglu_clamped_had_quant_iq8r" : "bw_swiglu_clamped_had_quant_i8g";
                ok = ok && launch_bw_ok(bw, kn, ba, s) &&
                     dq.download(hq_bw.data()) && ds.download(hs_bw.data()) && dob.download(hob_bw.data());
                int max_qdiff = 0;
                for (size_t i = 0; i < hq_ref.size(); ++i)
                    max_qdiff = std::max(max_qdiff, std::abs(int(hq_ref[i]) - int(hq_bw[i])));
                const double ob_r = bf16_ulp_check(hob_ref, hob_bw, 2.0, 1e-4);
                report(tname.c_str(), "swiglu_clamped_had_quant_i8g",
                       ok && max_qdiff <= 2 && ob_r <= 1.0, double(max_qdiff), 2.0);
            }
        }

        /* gate_had_quant_i8g */
        {
            std::vector<uint16_t> hob_ref(M * N), hob_bw(M * N);
            std::vector<int8_t> hq_ref(M * N), hq_bw(M * N);
            std::vector<float>  hs_ref(M * ngrp), hs_bw(M * ngrp);
            RadParam p1[] = { P_I("M", M), P_I("n", N), P_S("act", "sigmoid"), P_S("dtype", "bf16") };
            RadTensor rt1[] = { make_2d(hgate.data(), RAD_BF16, M, N), make_2d(hx.data(), RAD_BF16, M, N),
                                make_2d(hob_ref.data(), RAD_BF16, M, N) };
            RadArgs ra1 { rt1, 3, p1, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
            RadParam p2[] = { P_I("M", M), P_I("n", N), P_I("group", grp), P_S("dtype", "bf16") };
            RadTensor rt2[] = { make_2d(hob_ref.data(), RAD_BF16, M, N), make_2d(hq_ref.data(), RAD_I8, M, N),
                                make_2d(hs_ref.data(), RAD_F32, M, ngrp) };
            RadArgs ra2 { rt2, 3, p2, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
            bool ok = launch_ref_ok(ref, "act_mul", ra1) && launch_ref_ok(ref, "had_quant_act_i8g", ra2);
            const std::string tname = "gate_had_quant(sigmoid,g=" + std::to_string(grp) + ")";
            if (g_dry_run) {
                report((tname + "[dry]").c_str(), "gate_had_quant_i8g", ok, 0.0, 2.0);
            } else {
                DevBuf dg(M * N * 2), dx(M * N * 2), dq(M * N), ds(M * ngrp * 4), dob(M * N * 2);
                ok = ok && dg.upload(hgate.data()) && dx.upload(hx.data());
                RadParam pb[] = { P_I("M", M), P_I("n", N), P_I("group", grp), P_S("dtype", "bf16"), P_S("act", "sigmoid") };
                RadTensor bt[] = { make_2d(dg.ptr, RAD_BF16, M, N), make_2d(dx.ptr, RAD_BF16, M, N),
                                   make_2d(dq.ptr, RAD_I8, M, N), make_2d(ds.ptr, RAD_F32, M, ngrp),
                                   make_2d(dob.ptr, RAD_BF16, M, N) };
                RadArgs ba { bt, 5, pb, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
                const char* kn = (grp == 256) ? "bw_gate_had_quant_iq8r" : "bw_gate_had_quant_i8g";
                ok = ok && launch_bw_ok(bw, kn, ba, s) &&
                     dq.download(hq_bw.data()) && ds.download(hs_bw.data()) && dob.download(hob_bw.data());
                int max_qdiff = 0;
                for (size_t i = 0; i < hq_ref.size(); ++i)
                    max_qdiff = std::max(max_qdiff, std::abs(int(hq_ref[i]) - int(hq_bw[i])));
                const double ob_r = bf16_ulp_check(hob_ref, hob_bw, 2.0, 1e-4);
                report(tname.c_str(), "gate_had_quant_i8g",
                       ok && max_qdiff <= 2 && ob_r <= 1.0, double(max_qdiff), 2.0);
            }
        }
    }

    /* D. quant_act_i8g & quant_act_i8 (with group-major asum, M=5 non-multiple of 16) */
    {
        const int64_t M = 5, N = 256, grp = 128, ngrp = N / grp, mpad = ((M + 15) / 16) * 16;
        std::vector<uint16_t> hx(M * N);
        for (auto& v : hx) v = rad_f32_to_bf16(rand_f32(2.0f));

        /* quant_act_i8g */
        {
            std::vector<int8_t> hq_ref(M * N), hq_bw(M * N);
            std::vector<float>  hs_ref(M * ngrp), hs_bw(M * ngrp);
            RadParam p[] = { P_I("M", M), P_I("n", N), P_I("group", grp), P_S("dtype", "bf16") };
            RadTensor rt[] = { make_2d(hx.data(), RAD_BF16, M, N), make_2d(hq_ref.data(), RAD_I8, M, N),
                               make_2d(hs_ref.data(), RAD_F32, M, ngrp) };
            RadArgs ra { rt, 3, p, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
            bool ok = launch_ref_ok(ref, "quant_act_i8g", ra);
            if (g_dry_run) {
                report("quant_act_i8g(g=128)[dry]", "quant_act_i8g", ok, 0.0, 1.0);
            } else {
                DevBuf dx(M * N * 2), dq(M * N), ds(M * ngrp * 4);
                ok = ok && dx.upload(hx.data());
                RadTensor bt[] = { make_2d(dx.ptr, RAD_BF16, M, N), make_2d(dq.ptr, RAD_I8, M, N),
                                   make_2d(ds.ptr, RAD_F32, M, ngrp) };
                RadArgs ba { bt, 3, p, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
                ok = ok && launch_bw_ok(bw, "bw_quant_act_i8g", ba, s) &&
                     dq.download(hq_bw.data()) && ds.download(hs_bw.data());
                int max_qdiff = 0;
                for (size_t i = 0; i < hq_ref.size(); ++i)
                    max_qdiff = std::max(max_qdiff, std::abs(int(hq_ref[i]) - int(hq_bw[i])));
                const double s_r = f32_rel_check(hs_ref, hs_bw, 1e-4, 1e-6);
                report("quant_act_i8g(g=128)", "quant_act_i8g", ok && max_qdiff <= 1 && s_r <= 1.0,
                       double(max_qdiff), 1.0);
            }
        }

        /* quant_act_i8 (with asum) */
        {
            std::vector<int8_t> hq_ref(M * N), hq_bw(M * N);
            std::vector<float>  hs_ref(M), hs_bw(M);
            std::vector<float>  has_ref(ngrp * mpad, 0.0f), has_bw(ngrp * mpad, 0.0f);
            RadParam p[] = { P_I("M", M), P_I("n", N), P_I("group", grp), P_S("dtype", "bf16") };
            RadTensor rt[] = { make_2d(hx.data(), RAD_BF16, M, N), make_2d(hq_ref.data(), RAD_I8, M, N),
                               make_1d(hs_ref.data(), RAD_F32, M), make_2d(has_ref.data(), RAD_F32, ngrp, mpad) };
            RadArgs ra { rt, 4, p, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
            bool ok = launch_ref_ok(ref, "quant_act_i8", ra);
            if (g_dry_run) {
                report("quant_act_i8(step_pos+asum)[dry]", "quant_act_i8", ok, 0.0, 1.0);
            } else {
                DevBuf dx(M * N * 2), dq(M * N), ds(M * 4), das(ngrp * mpad * 4);
                ok = ok && dx.upload(hx.data()) && das.upload(has_bw.data());
                RadTensor bt[] = { make_2d(dx.ptr, RAD_BF16, M, N), make_2d(dq.ptr, RAD_I8, M, N),
                                   make_1d(ds.ptr, RAD_F32, M), make_2d(das.ptr, RAD_F32, ngrp, mpad) };
                RadArgs ba { bt, 4, p, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
                ok = ok && launch_bw_ok(bw, "bw_quant_act_i8", ba, s) &&
                     dq.download(hq_bw.data()) && ds.download(hs_bw.data()) && das.download(has_bw.data());
                int max_qdiff = 0;
                for (size_t i = 0; i < hq_ref.size(); ++i)
                    max_qdiff = std::max(max_qdiff, std::abs(int(hq_ref[i]) - int(hq_bw[i])));
                double max_asdiff = 0.0;
                for (int64_t gi = 0; gi < ngrp; ++gi)
                    for (int64_t r = 0; r < M; ++r)
                        max_asdiff = std::max(max_asdiff, std::fabs(double(has_ref[gi * mpad + r]) - double(has_bw[gi * mpad + r])));
                const double s_r = f32_rel_check(hs_ref, hs_bw, 1e-4, 1e-6);
                report("quant_act_i8(step_pos+asum)", "quant_act_i8",
                       ok && max_qdiff <= 1 && s_r <= 1.0 && max_asdiff <= 4.0, double(max_qdiff), 1.0);
            }
        }
    }
}

/* ================================================================== 7.6 Quantized GEMMs & Layouts (IQR-V4, i8a8/IQ8R, w2a8, w8a8, INT8 LM head) */

void test_quant_gemms(const LoadedPlugin& bw, const LoadedPlugin& ref, cudaStream_t s) {
    (void)ref;
    auto set_str = [](char* dst, const char* src) {
        std::memset(dst, 0, RAD_ENC_STR);
        if (src) std::strncpy(dst, src, RAD_ENC_STR - 1);
    };
    auto run_opd_rt = [&](const RadKernelInfo* k, const RadParam* p, int np, int opd,
                          const RadEncoding* enc, const int* sel, const RadTensor* raw,
                          const std::vector<size_t>& raw_bytes, int nsel,
                          RadLayout* out_L, std::vector<uint8_t>& dev_buf) -> bool {
        if (!k || !k->layout || !k->relayout || !k->unrelayout) return false;
        std::memset(out_L, 0, sizeof(*out_L));
        if (k->layout(p, np, opd, enc, sel, raw, nsel, out_L) != RAD_OK || out_L->bytes <= 0)
            return false;
        dev_buf.assign(static_cast<size_t>(out_L->bytes), 0xCC);
        if (k->relayout(p, np, opd, enc, sel, raw, nsel, dev_buf.data(), out_L->bytes) != RAD_OK)
            return false;
        std::vector<std::vector<uint8_t>> back(static_cast<size_t>(nsel));
        std::vector<RadTensor> back_t(static_cast<size_t>(nsel));
        for (int i = 0; i < nsel; ++i) {
            back[static_cast<size_t>(i)].assign(raw_bytes[static_cast<size_t>(i)], 0xAA);
            back_t[static_cast<size_t>(i)] = raw[i];
            back_t[static_cast<size_t>(i)].data = back[static_cast<size_t>(i)].data();
        }
        if (k->unrelayout(p, np, opd, enc, sel, dev_buf.data(), out_L->bytes, back_t.data(), nsel) != RAD_OK)
            return false;
        for (int i = 0; i < nsel; ++i) {
            if (std::memcmp(raw[i].data, back[static_cast<size_t>(i)].data(),
                            raw_bytes[static_cast<size_t>(i)]) != 0)
                return false;
        }
        return true;
    };

    /* A. All 4 Ripple-65B IQR-V4 TrellisMad tiers + multi-tile tcq_rows=256 + M in {1,16,40} + scale.col! */
    struct IqrCase { const char* tag; int bits; uint32_t dt; int L; int64_t run_len; int64_t N; int64_t K; bool colf; };
    const IqrCase cases[] = {
        { "u2_L15_r256",       2, RAD_U2, 15, 256, 256, 1024, false },
        { "u3_L16_r256",       3, RAD_U3, 16, 256, 256, 1024, false },
        { "u4_L16_r256_colf",  4, RAD_U4, 16, 256, 256, 1024, true  },
        { "u6_L16_r128",       6, RAD_U6, 16, 128, 128, 1024, false },
        { "u4_L16_N80_tails",  4, RAD_U4, 16,  16,  80,  256, true  },
    };
    const RadKernelInfo* k_iqr = bw.find_kernel("bw_gemm_iqr");
    for (const auto& tc : cases) {
        const int64_t N = tc.N, K = tc.K, G = 128, ngrp = K / G, run_len = tc.run_len;
        const size_t row_cbytes = static_cast<size_t>((K * tc.bits + 7) / 8);
        std::vector<uint8_t> hcodes(static_cast<size_t>(N) * row_cbytes, 0);
        for (auto& b : hcodes) b = static_cast<uint8_t>(rand_u32() & 0xFFu);
        std::vector<float> hscale(static_cast<size_t>(N));
        for (auto& v : hscale) v = 0.02f + std::fabs(rand_f32(0.05f));
        std::vector<float> hcolf(static_cast<size_t>(ngrp), 1.0f);
        if (tc.colf) {
            for (auto& v : hcolf) v = 0.7f + std::fabs(rand_f32(0.6f));
        }
        const uint32_t mad_ab[2] = { 0x9E3779B1u, 0x85EBCA77u };
        const int64_t nstates = int64_t(1) << tc.L;
        std::vector<int8_t> htrellis(static_cast<size_t>(nstates));
        for (int64_t st = 0; st < nstates; ++st)
            htrellis[static_cast<size_t>(st)] = bw_iqr::trellis_mad_val(static_cast<uint32_t>(st), mad_ab[0], mad_ab[1]);

        auto set_str = [](auto& dst, const char* s_) {
            std::snprintf(dst, sizeof(dst), "%s", s_);
        };
        RadEncoding enc {};
        set_str(enc.scheme, "trellis");
        set_str(enc.transform, "fwht128");
        enc.n_planes = tc.colf ? 5 : 4;
        set_str(enc.plane[0].role, "codes");
        enc.plane[0].kind = RAD_PLANE_TILED; enc.plane[0].dtype = tc.dt;
        enc.plane[0].block[0] = 1; enc.plane[0].block[1] = 1;
        set_str(enc.plane[1].role, "scale");
        enc.plane[1].kind = RAD_PLANE_TILED; enc.plane[1].dtype = RAD_F32;
        enc.plane[1].block[0] = 1; enc.plane[1].block[1] = 0;
        set_str(enc.plane[2].role, "trellis");
        enc.plane[2].kind = RAD_PLANE_TABLE; enc.plane[2].dtype = RAD_I8;
        enc.plane[2].extent[0] = nstates; enc.plane[2].extent[1] = 1;
        enc.plane[2].block[0] = run_len; enc.plane[2].block[1] = 1;
        set_str(enc.plane[3].role, "trellis.mad");
        enc.plane[3].kind = RAD_PLANE_TABLE; enc.plane[3].dtype = RAD_U32;
        enc.plane[3].extent[0] = 2; enc.plane[3].extent[1] = 1;
        if (tc.colf) {
            set_str(enc.plane[4].role, "scale.col");
            enc.plane[4].kind = RAD_PLANE_TILED; enc.plane[4].dtype = RAD_F32;
            enc.plane[4].block[0] = 0; enc.plane[4].block[1] = 128;
        }

        RadParam lp0[] = { P_I("M", 40), P_I("N", N), P_I("K", K), P_I("group", G), P_S("dtype", "i8a8h") };
        const int sel_w[3] = { 0, 2, 3 };
        RadTensor raw_w[3] = {
            make_2d(hcodes.data(), tc.dt, N, K),
            make_2d(htrellis.data(), RAD_I8, nstates, 1),
            make_2d(const_cast<uint32_t*>(mad_ab), RAD_U32, 2, 1),
        };
        const int sel_s[2] = { 1, 4 };
        RadTensor raw_s[2] = {
            make_2d(hscale.data(), RAD_F32, N, 1),
            make_2d(hcolf.data(), RAD_F32, 1, ngrp),
        };
        RadLayout Lw {}, Ls {};
        std::vector<uint8_t> dev_w, dev_s;
        bool ok = run_opd_rt(k_iqr, lp0, 5, 2, &enc, sel_w, raw_w,
                             { hcodes.size(), htrellis.size(), sizeof(mad_ab) }, 3, &Lw, dev_w);
        if (tc.colf) {
            ok = ok && run_opd_rt(k_iqr, lp0, 5, 3, &enc, sel_s, raw_s,
                                  { hscale.size() * 4, hcolf.size() * 4 }, 2, &Ls, dev_s);
        } else {
            ok = ok && run_opd_rt(k_iqr, lp0, 5, 3, &enc, sel_s, raw_s,
                                  { hscale.size() * 4 }, 1, &Ls, dev_s);
        }

        /* Exact canonical tail-biting trellis decode (P0-2 FIXED!). */
        auto get_code = [&](int64_t r, int64_t k) -> uint32_t {
            const uint8_t* row = hcodes.data() + static_cast<size_t>(r) * row_cbytes;
            const int64_t o = k * tc.bits;
            uint32_t v = 0;
            for (int b = 0; b < tc.bits; ++b)
                if ((row[(o + b) >> 3] >> ((o + b) & 7)) & 1u) v |= (1u << b);
            return v;
        };
        std::vector<int8_t> hw_deq(static_cast<size_t>(N * K), 0);
        const uint32_t smask = (1u << tc.L) - 1u;
        const int span_r = (tc.L + tc.bits - 1) / tc.bits;
        for (int64_t rb = 0; rb < N; rb += run_len) {
            for (int64_t k = 0; k < K; ++k) {
                uint32_t st = 0;
                for (int64_t r = rb + run_len - span_r; r < rb + run_len; ++r)
                    st = ((st << tc.bits) | get_code(r, k)) & smask;
                for (int64_t r = rb; r < rb + run_len; ++r) {
                    st = ((st << tc.bits) | get_code(r, k)) & smask;
                    hw_deq[static_cast<size_t>(r * K + k)] = htrellis[static_cast<size_t>(st)];
                }
            }
        }

        /* Exercise ALL paths & tails: M in {1, 2, 3, 7, 16, 17, 40} on N80_tails; {1, 16, 40} on full tiers! */
        DevBuf dw(dev_w.size()), dsc(dev_s.size());
        if (!g_dry_run) ok = ok && dw.upload(dev_w.data()) && dsc.upload(dev_s.data());
        double worst = 0.0;
        const std::vector<int64_t> m_list = (N == 80)
            ? std::vector<int64_t>{ 1, 2, 3, 7, 16, 17, 40 }
            : std::vector<int64_t>{ 1, 16, 40 };
        for (int64_t M : m_list) {
            std::vector<int8_t> ha(static_cast<size_t>(M * K));
            for (auto& v : ha) v = static_cast<int8_t>((int)(rand_u32() % 201u) - 100);
            std::vector<float> has(static_cast<size_t>(M * ngrp));
            for (auto& v : has) v = 0.01f + std::fabs(rand_f32(0.04f));
            std::vector<uint16_t> hy_ref(static_cast<size_t>(M * N)), hy_bw(static_cast<size_t>(M * N));
            if (!g_dry_run) {
                for (int64_t m = 0; m < M; ++m)
                    for (int64_t n = 0; n < N; ++n) {
                        double acc = 0.0;
                        for (int64_t gi = 0; gi < ngrp; ++gi) {
                            int32_t dot = 0;
                            for (int64_t k = gi * G; k < (gi + 1) * G; ++k)
                                dot += int32_t(ha[static_cast<size_t>(m * K + k)]) *
                                       int32_t(hw_deq[static_cast<size_t>(n * K + k)]);
                            acc += double(dot) * double(has[static_cast<size_t>(m * ngrp + gi)]) *
                                   double(hcolf[static_cast<size_t>(gi)]);
                        }
                        hy_ref[static_cast<size_t>(m * N + n)] =
                            rad_f32_to_bf16(static_cast<float>(acc * double(hscale[static_cast<size_t>(n)])));
                    }
                DevBuf da(M * K), das(M * ngrp * 4), dy(M * N * 2);
                ok = ok && da.upload(ha.data()) && das.upload(has.data());
                RadParam lp[] = { P_I("M", M), P_I("N", N), P_I("K", K), P_I("group", G), P_S("dtype", "i8a8h") };
                RadTensor bt[5] = {
                    make_2d(da.ptr, RAD_I8, M, K),
                    make_2d(das.ptr, RAD_F32, M, ngrp),
                    make_2d(dw.ptr, Lw.dtype, Lw.shape[0], Lw.shape[1]),
                    make_2d(dsc.ptr, Ls.dtype, Ls.shape[0], Ls.shape[1]),
                    make_2d(dy.ptr, RAD_BF16, M, N),
                };
                RadArgs ba { bt, 5, lp, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
                ok = ok && launch_bw_ok(bw, "bw_gemm_iqr", ba, s) && dy.download(hy_bw.data());
                worst = std::max(worst, bf16_ulp_check(hy_ref, hy_bw, 2.0, 2e-3));
            }
        }
        const std::string label = std::string("gemm_nt_q(iqr_") + tc.tag + ",M1/16/40)";
        report((label + (g_dry_run ? "[layout+dry]" : "")).c_str(), "gemm_nt_q", ok && worst <= 1.0, worst, 1.0);
    }

    /* A1b. IQR-V4 Split-K + BM=128 parity: N=1024 K=2048 (full CPU ref at M=1,6,16,96) AND
     * real Ripple-65B low-wave shapes N=1024 K=5120 (k/v_proj) & N=5120 K=40960 (ffn_down)
     * comparing Split-K (with k_iqr->scratch) against SK=1 (scratch=nullptr) + sampled CPU ref! */
    {
        auto set_str = [](auto& dst, const char* s_) { std::snprintf(dst, sizeof(dst), "%s", s_); };
        const int bits = 6, L = 16;
        const int64_t G = 128;
        const uint32_t mad_ab[2] = { 0x9E3779B1u, 0x85EBCA77u };
        const int64_t nstates = int64_t(1) << L;
        std::vector<int8_t> htrellis(static_cast<size_t>(nstates));
        for (int64_t st = 0; st < nstates; ++st)
            htrellis[static_cast<size_t>(st)] = bw_iqr::trellis_mad_val(static_cast<uint32_t>(st), mad_ab[0], mad_ab[1]);

        /* 1) Full CPU reference parity with Split-K scratch across M = {1, 6, 16, 96} on N=1024, K=2048. */
        {
            const int64_t N = 1024, K = 2048, ngrp = K / G, run_len = 256;
            const size_t row_cbytes = static_cast<size_t>((K * bits + 7) / 8);
            std::vector<uint8_t> hcodes(static_cast<size_t>(N) * row_cbytes, 0);
            for (auto& b : hcodes) b = static_cast<uint8_t>(rand_u32() & 0xFFu);
            std::vector<float> hscale(static_cast<size_t>(N));
            for (auto& v : hscale) v = 0.02f + std::fabs(rand_f32(0.05f));
            std::vector<float> hcolf(static_cast<size_t>(ngrp));
            for (auto& v : hcolf) v = 0.7f + std::fabs(rand_f32(0.6f));

            RadEncoding enc {};
            set_str(enc.scheme, "trellis");
            set_str(enc.transform, "fwht128");
            enc.n_planes = 5;
            set_str(enc.plane[0].role, "codes");
            enc.plane[0].kind = RAD_PLANE_TILED; enc.plane[0].dtype = RAD_U6;
            enc.plane[0].block[0] = 1; enc.plane[0].block[1] = 1;
            set_str(enc.plane[1].role, "scale");
            enc.plane[1].kind = RAD_PLANE_TILED; enc.plane[1].dtype = RAD_F32;
            enc.plane[1].block[0] = 1; enc.plane[1].block[1] = 0;
            set_str(enc.plane[2].role, "trellis");
            enc.plane[2].kind = RAD_PLANE_TABLE; enc.plane[2].dtype = RAD_I8;
            enc.plane[2].extent[0] = nstates; enc.plane[2].extent[1] = 1;
            enc.plane[2].block[0] = run_len; enc.plane[2].block[1] = 1;
            set_str(enc.plane[3].role, "trellis.mad");
            enc.plane[3].kind = RAD_PLANE_TABLE; enc.plane[3].dtype = RAD_U32;
            enc.plane[3].extent[0] = 2; enc.plane[3].extent[1] = 1;
            set_str(enc.plane[4].role, "scale.col");
            enc.plane[4].kind = RAD_PLANE_TILED; enc.plane[4].dtype = RAD_F32;
            enc.plane[4].block[0] = 0; enc.plane[4].block[1] = 128;

            RadParam lp0[] = { P_I("M", 96), P_I("N", N), P_I("K", K), P_I("group", G), P_S("dtype", "i8a8h") };
            const int sel_w[3] = { 0, 2, 3 };
            RadTensor raw_w[3] = {
                make_2d(hcodes.data(), RAD_U6, N, K),
                make_2d(htrellis.data(), RAD_I8, nstates, 1),
                make_2d(const_cast<uint32_t*>(mad_ab), RAD_U32, 2, 1),
            };
            const int sel_s[2] = { 1, 4 };
            RadTensor raw_s[2] = { make_2d(hscale.data(), RAD_F32, N, 1), make_2d(hcolf.data(), RAD_F32, 1, ngrp) };
            RadLayout Lw {}, Ls {};
            std::vector<uint8_t> dev_w, dev_s;
            bool ok = run_opd_rt(k_iqr, lp0, 5, 2, &enc, sel_w, raw_w,
                                 { hcodes.size(), htrellis.size(), sizeof(mad_ab) }, 3, &Lw, dev_w) &&
                      run_opd_rt(k_iqr, lp0, 5, 3, &enc, sel_s, raw_s,
                                 { hscale.size() * 4, hcolf.size() * 4 }, 2, &Ls, dev_s);

            RadArgs sc_probe { nullptr, 0, lp0, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
            const int64_t sc_bytes = (k_iqr && k_iqr->scratch) ? k_iqr->scratch(&sc_probe) : 0;
            ok = ok && (g_dry_run ? (k_iqr != nullptr) : (sc_bytes > 0));

            double worst = 0.0;
            if (!g_dry_run) {
                auto get_code = [&](int64_t r, int64_t k) -> uint32_t {
                    const uint8_t* row = hcodes.data() + static_cast<size_t>(r) * row_cbytes;
                    const int64_t o = k * bits;
                    uint32_t v = 0;
                    for (int b = 0; b < bits; ++b)
                        if ((row[(o + b) >> 3] >> ((o + b) & 7)) & 1u) v |= (1u << b);
                    return v;
                };
                std::vector<int8_t> hw_deq(static_cast<size_t>(N * K), 0);
                const uint32_t smask = (1u << L) - 1u;
                const int span_r = (L + bits - 1) / bits;
                for (int64_t rb = 0; rb < N; rb += run_len) {
                    for (int64_t k = 0; k < K; ++k) {
                        uint32_t st = 0;
                        for (int64_t r = rb + run_len - span_r; r < rb + run_len; ++r)
                            st = ((st << bits) | get_code(r, k)) & smask;
                        for (int64_t r = rb; r < rb + run_len; ++r) {
                            st = ((st << bits) | get_code(r, k)) & smask;
                            hw_deq[static_cast<size_t>(r * K + k)] = htrellis[static_cast<size_t>(st)];
                        }
                    }
                }
                DevBuf dw(dev_w.size()), dsc(dev_s.size()), dscratch(static_cast<size_t>(sc_bytes));
                ok = ok && dw.upload(dev_w.data()) && dsc.upload(dev_s.data());
                for (int64_t M : { int64_t(1), int64_t(6), int64_t(16), int64_t(96) }) {
                    std::vector<int8_t> ha(static_cast<size_t>(M * K));
                    for (auto& v : ha) v = static_cast<int8_t>((int)(rand_u32() % 201u) - 100);
                    std::vector<float> has(static_cast<size_t>(M * ngrp));
                    for (auto& v : has) v = 0.01f + std::fabs(rand_f32(0.04f));
                    std::vector<uint16_t> hy_ref(static_cast<size_t>(M * N)), hy_sk(static_cast<size_t>(M * N));
                    for (int64_t m = 0; m < M; ++m)
                        for (int64_t n = 0; n < N; ++n) {
                            double acc = 0.0;
                            for (int64_t gi = 0; gi < ngrp; ++gi) {
                                int32_t dot = 0;
                                for (int64_t k = gi * G; k < (gi + 1) * G; ++k)
                                    dot += int32_t(ha[static_cast<size_t>(m * K + k)]) *
                                           int32_t(hw_deq[static_cast<size_t>(n * K + k)]);
                                acc += double(dot) * double(has[static_cast<size_t>(m * ngrp + gi)]) *
                                       double(hcolf[static_cast<size_t>(gi)]);
                            }
                            hy_ref[static_cast<size_t>(m * N + n)] =
                                rad_f32_to_bf16(static_cast<float>(acc * double(hscale[static_cast<size_t>(n)])));
                        }
                    DevBuf da(M * K), das(M * ngrp * 4), dy(M * N * 2);
                    ok = ok && da.upload(ha.data()) && das.upload(has.data());
                    RadParam lp[] = { P_I("M", M), P_I("N", N), P_I("K", K), P_I("group", G), P_S("dtype", "i8a8h") };
                    RadTensor bt[5] = {
                        make_2d(da.ptr, RAD_I8, M, K),
                        make_2d(das.ptr, RAD_F32, M, ngrp),
                        make_2d(dw.ptr, Lw.dtype, Lw.shape[0], Lw.shape[1]),
                        make_2d(dsc.ptr, Ls.dtype, Ls.shape[0], Ls.shape[1]),
                        make_2d(dy.ptr, RAD_BF16, M, N),
                    };
                    RadArgs ba { bt, 5, lp, 5, dscratch.ptr, sc_bytes, nullptr, 0, 1, -1, 0 };
                    ok = ok && launch_bw_ok(bw, "bw_gemm_iqr", ba, s) && dy.download(hy_sk.data());
                    worst = std::max(worst, bf16_ulp_check(hy_ref, hy_sk, 2.0, 2e-3));
                }
            }
            report(g_dry_run ? "gemm_nt_q(iqr_splitk_N1024_K2048,M1/6/16/96)[dry]"
                             : "gemm_nt_q(iqr_splitk_N1024_K2048,M1/6/16/96)",
                   "gemm_nt_q", ok && worst <= 1.0, worst, 1.0);
        }

        /* 2) Real Ripple-65B Split-K shapes: k/v_proj (N=1024, K=5120) and ffn_down (N=5120, K=40960)
         * verifying Split-K (with scratch) == SK=1 (without scratch) across all M={1, 6, 16, 96}! */
        struct SkShape { const char* tag; int64_t N, K; };
        const SkShape sk_shapes[] = {
            { "kproj_N1024_K5120",   1024,  5120 },
            { "ffndown_N5120_K40960", 5120, 40960 },
        };
        for (const auto& sh : sk_shapes) {
            RadParam lp_sc[] = { P_I("M", 96), P_I("N", sh.N), P_I("K", sh.K), P_I("group", G), P_S("dtype", "i8a8h") };
            RadArgs sc_probe { nullptr, 0, lp_sc, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
            const int64_t sc_bytes = (k_iqr && k_iqr->scratch) ? k_iqr->scratch(&sc_probe) : 0;
            bool ok = (g_dry_run ? (k_iqr != nullptr) : (sc_bytes > 0));
            double worst = 0.0;
            if (!g_dry_run) {
                const int64_t ngrp = sh.K / G;
                bw_iqr::Form f {};
                f.kind = bw_iqr::kTrellisMad; f.bits = 6; f.L = 16; f.scale = bw_iqr::kRowF32; f.lrun = 8;
                const uint32_t fw = bw_iqr::word(f);
                const int64_t wb = bw_iqr::weight_bytes(f, sh.N, sh.K);
                const int64_t sb = bw_iqr::scale_bytes(f, sh.N, sh.K);
                std::vector<uint8_t> dev_w(static_cast<size_t>(wb), 0), dev_s(static_cast<size_t>(sb), 0);
                uint32_t rng_w = 0x12345678u ^ static_cast<uint32_t>(sh.N);
                for (size_t i = 0; i < static_cast<size_t>(bw_iqr::codes_bytes(f, sh.N, sh.K)); i += 4) {
                    rng_w = rng_w * 1664525u + 1013904223u;
                    std::memcpy(dev_w.data() + i, &rng_w, 4);
                }
                std::memcpy(dev_w.data() + bw_iqr::aux_off(f, sh.N, sh.K), mad_ab, sizeof(mad_ab));
                float* sp_row = reinterpret_cast<float*>(dev_s.data());
                for (int64_t r = 0; r < sh.N; ++r) sp_row[r] = 0.01f + std::fabs(rand_f32(0.03f));
                float* sp_cf = reinterpret_cast<float*>(dev_s.data() + bw_iqr::cf_off(f, sh.N, sh.K));
                for (int64_t kb = 0; kb < ngrp; ++kb) sp_cf[kb] = 0.8f + std::fabs(rand_f32(0.4f));

                DevBuf dw(dev_w.size()), dsc(dev_s.size()), dscratch(static_cast<size_t>(sc_bytes));
                ok = ok && dw.upload(dev_w.data()) && dsc.upload(dev_s.data());
                for (int64_t M : { int64_t(1), int64_t(6), int64_t(16), int64_t(96) }) {
                    std::vector<int8_t> ha(static_cast<size_t>(M * sh.K));
                    for (auto& v : ha) v = static_cast<int8_t>((int)(rand_u32() % 201u) - 100);
                    std::vector<float> has(static_cast<size_t>(M * ngrp));
                    for (auto& v : has) v = 0.01f + std::fabs(rand_f32(0.03f));
                    std::vector<uint16_t> hy_sk1(static_cast<size_t>(M * sh.N)), hy_skn(static_cast<size_t>(M * sh.N));
                    DevBuf da(M * sh.K), das(M * ngrp * 4), dy1(M * sh.N * 2), dyn(M * sh.N * 2);
                    ok = ok && da.upload(ha.data()) && das.upload(has.data());
                    RadParam lp[] = { P_I("M", M), P_I("N", sh.N), P_I("K", sh.K), P_I("group", G), P_S("dtype", "i8a8h") };
                    RadTensor bt1[5] = {
                        make_2d(da.ptr, RAD_I8, M, sh.K),
                        make_2d(das.ptr, RAD_F32, M, ngrp),
                        make_2d(dw.ptr, bw_iqr::BW_DT_IQR_W | fw, 1, wb),
                        make_2d(dsc.ptr, bw_iqr::BW_DT_IQR_S | fw, 1, sb),
                        make_2d(dy1.ptr, RAD_BF16, M, sh.N),
                    };
                    RadTensor btn[5] = { bt1[0], bt1[1], bt1[2], bt1[3], make_2d(dyn.ptr, RAD_BF16, M, sh.N) };
                    RadArgs ba1 { bt1, 5, lp, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
                    RadArgs ban { btn, 5, lp, 5, dscratch.ptr, sc_bytes, nullptr, 0, 1, -1, 0 };
                    ok = ok && launch_bw_ok(bw, "bw_gemm_iqr", ba1, s) && dy1.download(hy_sk1.data()) &&
                         launch_bw_ok(bw, "bw_gemm_iqr", ban, s) && dyn.download(hy_skn.data());
                    worst = std::max(worst, bf16_ulp_check(hy_sk1, hy_skn, 2.0, 2e-3));
                }
            }
            const std::string lbl = std::string("gemm_nt_q(iqr_splitk_") + sh.tag + ",M1/6/16/96)" +
                                    (g_dry_run ? "[dry]" : "");
            report(lbl.c_str(), "gemm_nt_q", ok && worst <= 1.0, worst, 1.0);
        }
    }

    /* A2. IQR non-kRowF32 (kBf16 + kE4m3Tensor with LRB=5 single-FMA rounding!) */
    {
        const int64_t M = 16, N = 64, K = 256, G = 128, ngrp = K / G, run_len = 64, rb = 32;
        const int bits = 4, L = 16;
        const size_t row_cbytes = static_cast<size_t>((K * bits + 7) / 8);
        std::vector<uint8_t> hcodes(static_cast<size_t>(N) * row_cbytes, 0);
        for (auto& b : hcodes) b = static_cast<uint8_t>(rand_u32() & 0xFFu);
        std::vector<uint8_t> hsc_fp8(static_cast<size_t>(N * ngrp));
        for (auto& b : hsc_fp8) b = static_cast<uint8_t>(0x30u + (rand_u32() % 24u)); /* positive finite E4M3 */
        float tscale = 0.05f;
        const uint32_t mad_ab[2] = { 0x9E3779B1u, 0x85EBCA77u };
        const int64_t nstates = int64_t(1) << L;
        std::vector<int8_t> htrellis(static_cast<size_t>(nstates));
        for (int64_t st = 0; st < nstates; ++st)
            htrellis[static_cast<size_t>(st)] = bw_iqr::trellis_mad_val(static_cast<uint32_t>(st), mad_ab[0], mad_ab[1]);

        auto set_str = [](auto& dst, const char* s_) {
            std::snprintf(dst, sizeof(dst), "%s", s_);
        };
        RadEncoding enc {};
        set_str(enc.scheme, "trellis");
        set_str(enc.transform, "fwht128");
        enc.n_planes = 5;
        set_str(enc.plane[0].role, "codes");
        enc.plane[0].kind = RAD_PLANE_TILED; enc.plane[0].dtype = RAD_U4;
        enc.plane[0].block[0] = 1; enc.plane[0].block[1] = 1;
        set_str(enc.plane[1].role, "scale");
        enc.plane[1].kind = RAD_PLANE_TILED; enc.plane[1].dtype = RAD_F8E4M3;
        enc.plane[1].block[0] = 1; enc.plane[1].block[1] = 128;
        set_str(enc.plane[2].role, "scale.1");
        enc.plane[2].kind = RAD_PLANE_TILED; enc.plane[2].dtype = RAD_F32;
        enc.plane[2].block[0] = 0; enc.plane[2].block[1] = 0;
        set_str(enc.plane[3].role, "trellis");
        enc.plane[3].kind = RAD_PLANE_TABLE; enc.plane[3].dtype = RAD_I8;
        enc.plane[3].extent[0] = nstates; enc.plane[3].extent[1] = 1;
        enc.plane[3].block[0] = run_len; enc.plane[3].block[1] = rb;
        set_str(enc.plane[4].role, "trellis.mad");
        enc.plane[4].kind = RAD_PLANE_TABLE; enc.plane[4].dtype = RAD_U32;
        enc.plane[4].extent[0] = 2; enc.plane[4].extent[1] = 1;

        RadParam lp[] = { P_I("M", M), P_I("N", N), P_I("K", K), P_I("group", G), P_S("dtype", "i8a8h") };
        const int sel_w[3] = { 0, 3, 4 };
        RadTensor raw_w[3] = {
            make_2d(hcodes.data(), RAD_U4, N, K),
            make_2d(htrellis.data(), RAD_I8, nstates, 1),
            make_2d(const_cast<uint32_t*>(mad_ab), RAD_U32, 2, 1),
        };
        const int sel_s[2] = { 1, 2 };
        RadTensor raw_s[2] = { make_2d(hsc_fp8.data(), RAD_F8E4M3, N, ngrp), make_2d(&tscale, RAD_F32, 1, 1) };
        RadLayout Lw {}, Ls {};
        std::vector<uint8_t> dev_w, dev_s;
        bool ok = run_opd_rt(k_iqr, lp, 5, 2, &enc, sel_w, raw_w,
                             { hcodes.size(), htrellis.size(), sizeof(mad_ab) }, 3, &Lw, dev_w) &&
                  run_opd_rt(k_iqr, lp, 5, 3, &enc, sel_s, raw_s,
                             { hsc_fp8.size(), sizeof(float) }, 2, &Ls, dev_s);

        /* Compute CPU reference with exact tail-biting warmup + LRB=5 single-FMA rounding. */
        const uint32_t lmask = static_cast<uint32_t>((uint64_t(1) << L) - 1u);
        std::vector<int8_t> hw_dec(static_cast<size_t>(N * K), 0);
        std::vector<float> hblk_sc(static_cast<size_t>((N / rb) * ngrp), 0.0f);
        for (int64_t b = 0; b < N / rb; ++b)
            for (int64_t kb = 0; kb < ngrp; ++kb) {
                uint16_t mx = 0;
                for (int64_t r = b * rb; r < (b + 1) * rb; ++r) {
                    const uint16_t own = rad_f32_to_bf16(tscale * rad_fp8e4m3_to_f32(hsc_fp8[static_cast<size_t>(r * ngrp + kb)]));
                    mx = std::max(mx, own);
                }
                hblk_sc[static_cast<size_t>(b * ngrp + kb)] = rad_bf16_to_f32(mx);
            }
        for (int64_t r0 = 0; r0 < N; r0 += run_len) {
            for (int64_t c = 0; c < K; ++c) {
                const int64_t kb = c / G;
                uint32_t state = 0;
                for (int64_t r = r0; r < r0 + run_len; ++r) {
                    const uint32_t code = static_cast<uint32_t>(
                        rad_load_bits(hcodes.data() + static_cast<size_t>(r) * row_cbytes, bits, c));
                    state = ((state << bits) | code) & lmask;
                }
                for (int64_t r = r0; r < r0 + run_len; ++r) {
                    const uint32_t code = static_cast<uint32_t>(
                        rad_load_bits(hcodes.data() + static_cast<size_t>(r) * row_cbytes, bits, c));
                    state = ((state << bits) | code) & lmask;
                    const float so = rad_bf16_to_f32(rad_f32_to_bf16(
                        tscale * rad_fp8e4m3_to_f32(hsc_fp8[static_cast<size_t>(r * ngrp + kb)])));
                    const float sb = hblk_sc[static_cast<size_t>((r / rb) * ngrp + kb)];
                    const float rq = (sb > 0.0f) ? (so / sb) : 0.0f;
                    const float fval = std::fma(static_cast<float>(htrellis[state]), rq, 12582912.0f) - 12582912.0f;
                    hw_dec[static_cast<size_t>(r * K + c)] = static_cast<int8_t>(static_cast<int32_t>(fval));
                }
            }
        }
        DevBuf dw(dev_w.size()), ds(dev_s.size());
        if (!g_dry_run) ok = ok && dw.upload(dev_w.data()) && ds.upload(dev_s.data());
        double worst = 0.0;
        for (int64_t Mt : { int64_t(1), int64_t(16), int64_t(40) }) {
            std::vector<int8_t> ha(static_cast<size_t>(Mt * K));
            for (auto& v : ha) v = static_cast<int8_t>((int)(rand_u32() % 201u) - 100);
            std::vector<float> has(static_cast<size_t>(Mt * ngrp));
            for (auto& v : has) v = 0.01f + std::fabs(rand_f32(0.03f));
            if (!g_dry_run) {
                std::vector<uint16_t> hy_ref(static_cast<size_t>(Mt * N)), hy_bw(static_cast<size_t>(Mt * N));
                for (int64_t m = 0; m < Mt; ++m)
                    for (int64_t n = 0; n < N; ++n) {
                        double acc = 0.0;
                        for (int64_t kb = 0; kb < ngrp; ++kb) {
                            int32_t d = 0;
                            for (int64_t c = kb * G; c < (kb + 1) * G; ++c)
                                d += int32_t(ha[static_cast<size_t>(m * K + c)]) * int32_t(hw_dec[static_cast<size_t>(n * K + c)]);
                            acc += double(d) * double(has[static_cast<size_t>(m * ngrp + kb)]) *
                                   double(hblk_sc[static_cast<size_t>((n / rb) * ngrp + kb)]);
                        }
                        hy_ref[static_cast<size_t>(m * N + n)] = rad_f32_to_bf16(static_cast<float>(acc));
                    }
                DevBuf da(Mt * K), das(Mt * ngrp * 4), dy(Mt * N * 2);
                ok = ok && da.upload(ha.data()) && das.upload(has.data());
                RadParam lpm[] = { P_I("M", Mt), P_I("N", N), P_I("K", K), P_I("group", G), P_S("dtype", "i8a8h") };
                RadTensor bt[] = { make_2d(da.ptr, RAD_I8, Mt, K), make_2d(das.ptr, RAD_F32, Mt, ngrp),
                                   make_2d(dw.ptr, Lw.dtype, Lw.shape[0], Lw.shape[1]),
                                   make_2d(ds.ptr, Ls.dtype, Ls.shape[0], Ls.shape[1]),
                                   make_2d(dy.ptr, RAD_BF16, Mt, N) };
                RadArgs ba { bt, 5, lpm, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
                ok = ok && launch_bw_ok(bw, "bw_gemm_iqr", ba, s) && dy.download(hy_bw.data());
                worst = std::max(worst, bf16_ulp_check(hy_ref, hy_bw, 2.0, 2e-3));
            }
        }
        report(g_dry_run ? "gemm_nt_q(iqr_u4_e4m3_lrb5,M1/16/40)[layout+dry]" : "gemm_nt_q(iqr_u4_e4m3_lrb5,M1/16/40)",
               "gemm_nt_q", ok && worst <= 1.0, worst, 1.0);
    }

    /* B. bw_gemm_i8a8 (g=128) AND bw_gemm_iq8r (g=256 IQ8R, P0-3 FIXED!) across M=1 & M=40! */
    for (int64_t G : { int64_t(128), int64_t(256) }) {
        const bool wide = (G == 256);
        const char* kname = wide ? "bw_gemm_iq8r" : "bw_gemm_i8a8";
        const RadKernelInfo* k_i8 = bw.find_kernel(kname);
        const int64_t N = 128, K = 1024, ngrp = K / G;
        std::vector<int8_t> hw(static_cast<size_t>(N * K));
        for (auto& v : hw) v = static_cast<int8_t>((int)(rand_u32() % 201u) - 100);
        std::vector<uint16_t> hws_bf(static_cast<size_t>(N * ngrp));
        std::vector<uint8_t>  hws_u8(static_cast<size_t>(N * ngrp));
        std::vector<uint16_t> hws_row(static_cast<size_t>(N));
        for (auto& v : hws_bf)  v = rad_f32_to_bf16(0.01f + std::fabs(rand_f32(0.03f)));
        for (auto& v : hws_u8)  v = static_cast<uint8_t>(16u + (rand_u32() % 239u));
        for (auto& v : hws_row) v = rad_f32_to_bf16(0.0001f + std::fabs(rand_f32(0.0002f)));

        RadEncoding enc {};
        set_str(enc.scheme, "affine");
        set_str(enc.transform, "fwht128");
        enc.n_planes = wide ? 3 : 2;
        set_str(enc.plane[0].role, "codes");
        enc.plane[0].kind = RAD_PLANE_TILED; enc.plane[0].dtype = RAD_I8;
        enc.plane[0].block[0] = 1; enc.plane[0].block[1] = 1;
        set_str(enc.plane[1].role, "scale");
        enc.plane[1].kind = RAD_PLANE_TILED; enc.plane[1].dtype = wide ? RAD_U8 : RAD_BF16;
        enc.plane[1].block[0] = 1; enc.plane[1].block[1] = G;
        if (wide) {
            set_str(enc.plane[2].role, "scale.1");
            enc.plane[2].kind = RAD_PLANE_TILED; enc.plane[2].dtype = RAD_BF16;
            enc.plane[2].block[0] = 1; enc.plane[2].block[1] = 0;
        }

        RadParam lp0[] = { P_I("M", 40), P_I("N", N), P_I("K", K), P_I("group", G), P_S("dtype", "i8a8h") };
        const int sel_w[1] = { 0 };
        RadTensor raw_w[1] = { make_2d(hw.data(), RAD_I8, N, K) };
        const int sel_s[2] = { 1, 2 };
        RadTensor raw_s[2] = {
            wide ? make_2d(hws_u8.data(), RAD_U8, N, ngrp) : make_2d(hws_bf.data(), RAD_BF16, N, ngrp),
            make_2d(hws_row.data(), RAD_BF16, N, 1),
        };
        RadLayout Lw {}, Ls {};
        std::vector<uint8_t> dev_w, dev_s;
        bool ok = run_opd_rt(k_i8, lp0, 5, 2, &enc, sel_w, raw_w, { hw.size() }, 1, &Lw, dev_w);
        if (wide) {
            ok = ok && k_i8 && k_i8->layout && k_i8->relayout &&
                 k_i8->layout(lp0, 5, 3, &enc, sel_s, raw_s, 2, &Ls) == RAD_OK && Ls.bytes == N * ngrp * 2;
            if (ok) {
                dev_s.resize(static_cast<size_t>(Ls.bytes));
                ok = k_i8->relayout(lp0, 5, 3, &enc, sel_s, raw_s, 2, dev_s.data(), Ls.bytes) == RAD_OK;
            }
        } else {
            ok = ok && run_opd_rt(k_i8, lp0, 5, 3, &enc, sel_s, raw_s, { hws_bf.size() * 2 }, 1, &Ls, dev_s);
        }

        DevBuf dw(dev_w.size()), dws(dev_s.size());
        if (!g_dry_run) ok = ok && dw.upload(dev_w.data()) && dws.upload(dev_s.data());
        double worst = 0.0;
        for (int64_t M : { int64_t(1), int64_t(40) }) {
            std::vector<int8_t> ha(static_cast<size_t>(M * K));
            for (auto& v : ha) v = static_cast<int8_t>((int)(rand_u32() % 201u) - 100);
            std::vector<float> has(static_cast<size_t>(M * ngrp));
            for (auto& v : has) v = 0.01f + std::fabs(rand_f32(0.03f));
            if (!g_dry_run) {
                std::vector<uint16_t> hy_ref(static_cast<size_t>(M * N)), hy_bw(static_cast<size_t>(M * N));
                for (int64_t m = 0; m < M; ++m)
                    for (int64_t n = 0; n < N; ++n) {
                        double acc = 0.0;
                        for (int64_t gi = 0; gi < ngrp; ++gi) {
                            int32_t d = 0;
                            for (int64_t c = gi * G; c < (gi + 1) * G; ++c)
                                d += int32_t(ha[static_cast<size_t>(m * K + c)]) * int32_t(hw[static_cast<size_t>(n * K + c)]);
                            /* Exact IQ8R scale: bf16(float(u8) * scale.1) — NO /255.0f! (P0-3 FIXED!) */
                            const float wsc = wide
                                ? rad_bf16_to_f32(rad_f32_to_bf16(float(hws_u8[static_cast<size_t>(n * ngrp + gi)]) *
                                                                  rad_bf16_to_f32(hws_row[static_cast<size_t>(n)])))
                                : rad_bf16_to_f32(hws_bf[static_cast<size_t>(n * ngrp + gi)]);
                            acc += double(d) * double(has[static_cast<size_t>(m * ngrp + gi)]) * double(wsc);
                        }
                        hy_ref[static_cast<size_t>(m * N + n)] = rad_f32_to_bf16(static_cast<float>(acc));
                    }
                DevBuf da(M * K), das(M * ngrp * 4), dy(M * N * 2);
                ok = ok && da.upload(ha.data()) && das.upload(has.data());
                RadParam lp[] = { P_I("M", M), P_I("N", N), P_I("K", K), P_I("group", G), P_S("dtype", "i8a8h") };
                RadTensor bt[] = { make_2d(da.ptr, RAD_I8, M, K), make_2d(das.ptr, RAD_F32, M, ngrp),
                                   make_2d(dw.ptr, Lw.dtype, N, K), make_2d(dws.ptr, Ls.dtype, N, ngrp),
                                   make_2d(dy.ptr, RAD_BF16, M, N) };
                RadArgs ba { bt, 5, lp, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
                ok = ok && launch_bw_ok(bw, kname, ba, s) && dy.download(hy_bw.data());
                worst = std::max(worst, bf16_ulp_check(hy_ref, hy_bw, 2.0, 2e-3));
            }
        }
        const std::string label = std::string("gemm_nt_q(") + (wide ? "iq8r_g256" : "i8a8_g128") + ",M1/40)";
        report((label + (g_dry_run ? "[layout+dry]" : "")).c_str(), "gemm_nt_q", ok && worst <= 1.0, worst, 1.0);
    }

    /* B2. bw_gemm_i8a8 decode occupancy variants: N=2560,M=1 (64t, rows_per_cta=8) & N=128,M=10 (128t, rows_per_cta=16). */
    {
        const RadKernelInfo* k_i8 = bw.find_kernel("bw_gemm_i8a8");
        const int64_t K = 256, G = 128, ngrp = K / G;
        struct OccCase { int64_t N, M; const char* tag; };
        const OccCase cases[] = { { 2560, 1, "N2560_M1_64t" }, { 128, 10, "N128_M10_128t" } };
        for (const auto& oc : cases) {
            const std::string lbl = std::string("gemm_nt_q(i8a8_decode_") + oc.tag + ")";
            if (g_dry_run) {
                report((lbl + "[dry]").c_str(), "gemm_nt_q", k_i8 != nullptr, 0.0, 1.0);
                continue;
            }
            std::vector<int8_t> hw(static_cast<size_t>(oc.N * K)), ha(static_cast<size_t>(oc.M * K));
            std::vector<uint16_t> hws(static_cast<size_t>(oc.N * ngrp));
            std::vector<float> has(static_cast<size_t>(oc.M * ngrp));
            for (auto& v : hw)  v = static_cast<int8_t>((int)(rand_u32() % 201u) - 100);
            for (auto& v : ha)  v = static_cast<int8_t>((int)(rand_u32() % 201u) - 100);
            for (auto& v : hws) v = rad_f32_to_bf16(0.01f + std::fabs(rand_f32(0.03f)));
            for (auto& v : has) v = 0.01f + std::fabs(rand_f32(0.03f));
            std::vector<uint16_t> hy_ref(static_cast<size_t>(oc.M * oc.N)), hy_bw(static_cast<size_t>(oc.M * oc.N));
            for (int64_t m = 0; m < oc.M; ++m)
                for (int64_t n = 0; n < oc.N; ++n) {
                    double acc = 0.0;
                    for (int64_t gi = 0; gi < ngrp; ++gi) {
                        int32_t d = 0;
                        for (int64_t c = gi * G; c < (gi + 1) * G; ++c)
                            d += int32_t(ha[static_cast<size_t>(m * K + c)]) * int32_t(hw[static_cast<size_t>(n * K + c)]);
                        acc += double(d) * double(has[static_cast<size_t>(m * ngrp + gi)]) *
                               double(rad_bf16_to_f32(hws[static_cast<size_t>(n * ngrp + gi)]));
                    }
                    hy_ref[static_cast<size_t>(m * oc.N + n)] = rad_f32_to_bf16(static_cast<float>(acc));
                }
            DevBuf da(ha.size()), das(has.size() * 4), dw(hw.size()), dws(hws.size() * 2), dy(hy_bw.size() * 2);
            bool ok = da.upload(ha.data()) && das.upload(has.data()) && dw.upload(hw.data()) && dws.upload(hws.data());
            RadParam lp[] = { P_I("M", oc.M), P_I("N", oc.N), P_I("K", K), P_I("group", G), P_S("dtype", "i8a8h") };
            RadTensor bt[] = { make_2d(da.ptr, RAD_I8, oc.M, K), make_2d(das.ptr, RAD_F32, oc.M, ngrp),
                               make_2d(dw.ptr, RAD_I8, oc.N, K), make_2d(dws.ptr, RAD_BF16, oc.N, ngrp),
                               make_2d(dy.ptr, RAD_BF16, oc.M, oc.N) };
            RadArgs ba { bt, 5, lp, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_gemm_i8a8", ba, s) && dy.download(hy_bw.data());
            const double err = bf16_ulp_check(hy_ref, hy_bw, 2.0, 2e-3);
            report(lbl.c_str(), "gemm_nt_q", ok && err <= 1.0, err, 1.0);
        }
    }

    /* C. bw_gemm_w2a8 (DFlash2 2-bit asymmetric draft head with asum, M=5 decode + M=40 IMMA prefill + RAD_U4 zero round-trip) */
    {
        const RadKernelInfo* k_w2 = bw.find_kernel("bw_gemm_w2a8");
        const int64_t N = 128, K = 256, G = 128, ngrp = K / G;
        std::vector<uint8_t> hw(static_cast<size_t>(N * (K / 4)));
        for (auto& b : hw) b = static_cast<uint8_t>(rand_u32() & 0xFFu);
        std::vector<uint16_t> hws(static_cast<size_t>(N * ngrp));
        std::vector<uint8_t>  hwz(static_cast<size_t>(N * ngrp));
        for (auto& v : hws) v = rad_f32_to_f16(0.05f + std::fabs(rand_f32(0.1f)));
        for (auto& v : hwz) v = static_cast<uint8_t>(rand_u32() & 3u);

        RadEncoding enc {};
        set_str(enc.scheme, "affine");
        enc.n_planes = 3;
        set_str(enc.plane[0].role, "codes");
        enc.plane[0].kind = RAD_PLANE_TILED; enc.plane[0].dtype = RAD_U2;
        enc.plane[0].block[0] = 1; enc.plane[0].block[1] = 1;
        set_str(enc.plane[1].role, "scale");
        enc.plane[1].kind = RAD_PLANE_TILED; enc.plane[1].dtype = RAD_F16;
        enc.plane[1].block[0] = 1; enc.plane[1].block[1] = G;
        set_str(enc.plane[2].role, "zero");
        enc.plane[2].kind = RAD_PLANE_TILED; enc.plane[2].dtype = RAD_U8;
        enc.plane[2].block[0] = 1; enc.plane[2].block[1] = G;

        RadParam lp0[] = { P_I("M", 40), P_I("N", N), P_I("K", K), P_I("group", G), P_S("dtype", "w2a8") };
        const int sel_w[1] = { 0 };
        RadTensor raw_w[1] = { make_2d(hw.data(), RAD_U2, N, K) };
        const int sel_s[2] = { 1, 2 };
        RadTensor raw_s[2] = { make_2d(hws.data(), RAD_F16, N, ngrp), make_2d(hwz.data(), RAD_U8, N, ngrp) };
        RadLayout Lw {}, Ls {}, Lrej {};
        std::vector<uint8_t> dev_w, dev_s;
        bool ok = run_opd_rt(k_w2, lp0, 5, 2, &enc, sel_w, raw_w, { hw.size() }, 1, &Lw, dev_w) &&
                  run_opd_rt(k_w2, lp0, 5, 3, &enc, sel_s, raw_s, { hws.size() * 2, hwz.size() }, 2, &Ls, dev_s);
        /* Also test RAD_U4 packed zero-plane layout/relayout/unrelayout round-trip */
        {
            RadEncoding enc4 = enc;
            enc4.plane[2].dtype = RAD_U4;
            std::vector<uint8_t> hwz4(static_cast<size_t>((N * ngrp + 1) / 2), 0);
            for (int64_t i = 0; i < N * ngrp; ++i)
                hwz4[static_cast<size_t>(i >> 1)] |= static_cast<uint8_t>((hwz[static_cast<size_t>(i)] & 0xFu) << ((i & 1) * 4));
            RadTensor raw_s4[2] = { make_2d(hws.data(), RAD_F16, N, ngrp), make_2d(hwz4.data(), RAD_U4, N, ngrp) };
            RadLayout Ls4 {};
            std::vector<uint8_t> dev_s4;
            ok = ok && run_opd_rt(k_w2, lp0, 5, 3, &enc4, sel_s, raw_s4, { hws.size() * 2, hwz4.size() }, 2, &Ls4, dev_s4);
        }
        /* Also assert bw_gemm_iqr rejects w2a8 cleanly */
        ok = ok && (k_iqr && k_iqr->layout && k_iqr->layout(lp0, 5, 2, &enc, sel_w, raw_w, 1, &Lrej) != RAD_OK);

        DevBuf dw(dev_w.size()), dsz(dev_s.size());
        if (!g_dry_run) ok = ok && dw.upload(dev_w.data()) && dsz.upload(dev_s.data());
        double worst = 0.0;
        for (int64_t M : { int64_t(1), int64_t(5), int64_t(16), int64_t(40), int64_t(96) }) {
            const int64_t mpad = ((M + 15) / 16) * 16;
            std::vector<int8_t> ha_lin(static_cast<size_t>(M * K)), ha_perm(static_cast<size_t>(M * K));
            for (auto& v : ha_lin) v = static_cast<int8_t>((int)(rand_u32() % 201u) - 100);
            for (int64_t m = 0; m < M; ++m)
                for (int64_t c = 0; c < K; ++c)
                    ha_perm[static_cast<size_t>(m * K + bw_iqr::i8_step_pos(c))] = ha_lin[static_cast<size_t>(m * K + c)];
            std::vector<float> has(static_cast<size_t>(M)), hasum(static_cast<size_t>(ngrp * mpad), 0.0f);
            for (auto& v : has) v = 0.01f + std::fabs(rand_f32(0.03f));
            for (int64_t m = 0; m < M; ++m)
                for (int64_t gi = 0; gi < ngrp; ++gi) {
                    int32_t ssum = 0;
                    for (int64_t c = gi * G; c < (gi + 1) * G; ++c) ssum += int32_t(ha_lin[static_cast<size_t>(m * K + c)]);
                    hasum[static_cast<size_t>(gi * mpad + m)] = static_cast<float>(ssum);
                }
            if (!g_dry_run) {
                std::vector<uint16_t> hy_ref(static_cast<size_t>(M * N)), hy_bw(static_cast<size_t>(M * N));
                for (int64_t m = 0; m < M; ++m)
                    for (int64_t n = 0; n < N; ++n) {
                        double acc = 0.0;
                        for (int64_t gi = 0; gi < ngrp; ++gi) {
                            int32_t d = 0;
                            for (int64_t c = gi * G; c < (gi + 1) * G; ++c) {
                                const uint8_t q2 = (hw[static_cast<size_t>(n * (K / 4) + (c >> 2))] >> ((c & 3) * 2)) & 3u;
                                d += int32_t(ha_lin[static_cast<size_t>(m * K + c)]) * int32_t(q2);
                            }
                            const double sc = double(rad_f16_to_f32(hws[static_cast<size_t>(n * ngrp + gi)]));
                            const double zp = double(hwz[static_cast<size_t>(n * ngrp + gi)]);
                            acc += (double(d) - zp * double(hasum[static_cast<size_t>(gi * mpad + m)])) * sc;
                        }
                        hy_ref[static_cast<size_t>(m * N + n)] = rad_f32_to_bf16(static_cast<float>(acc * double(has[static_cast<size_t>(m)])));
                    }
                DevBuf da(M * K), das(M * 4), dy(M * N * 2), dasum(hasum.size() * 4);
                ok = ok && da.upload(ha_perm.data()) && das.upload(has.data()) && dasum.upload(hasum.data());
                RadParam lp[] = { P_I("M", M), P_I("N", N), P_I("K", K), P_I("group", G), P_S("dtype", "w2a8") };
                RadTensor bt[6] = {
                    make_2d(da.ptr, RAD_I8, M, K),
                    make_1d(das.ptr, RAD_F32, M),
                    make_2d(dw.ptr, Lw.dtype, Lw.shape[0], Lw.shape[1]),
                    make_2d(dsz.ptr, Ls.dtype, Ls.shape[0], Ls.shape[1]),
                    make_2d(dy.ptr, RAD_BF16, M, N),
                    make_2d(dasum.ptr, RAD_F32, ngrp, mpad),
                };
                RadArgs ba { bt, 6, lp, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
                ok = ok && launch_bw_ok(bw, "bw_gemm_w2a8", ba, s) && dy.download(hy_bw.data());
                worst = std::max(worst, bf16_ulp_check(hy_ref, hy_bw, 2.0, 2e-3));
            }
        }
        report(g_dry_run ? "gemm_nt_q(w2a8_dflash,M1/5/16/40/96+u4z)[layout+dry]"
                         : "gemm_nt_q(w2a8_dflash,M1/5/16/40/96+u4z)",
               "gemm_nt_q", ok && worst <= 1.0, worst, 1.0);
    }

    /* D. bw_gemm_w8a8 (symmetric i8 * f16[1x128] in i8_step_pos order, M=4 decode + M=40 IMMA prefill) */
    {
        const RadKernelInfo* k_w8 = bw.find_kernel("bw_gemm_w8a8");
        const int64_t N = 128, K = 256, G = 128, ngrp = K / G;
        std::vector<int8_t> hw(static_cast<size_t>(N * K));
        for (auto& v : hw) v = static_cast<int8_t>((int)(rand_u32() % 201u) - 100);
        std::vector<uint16_t> hws(static_cast<size_t>(N * ngrp));
        for (auto& v : hws) v = rad_f32_to_f16(0.02f + std::fabs(rand_f32(0.05f)));

        RadEncoding enc {};
        set_str(enc.scheme, "affine");
        enc.n_planes = 2;
        set_str(enc.plane[0].role, "codes");
        enc.plane[0].kind = RAD_PLANE_TILED; enc.plane[0].dtype = RAD_I8;
        enc.plane[0].block[0] = 1; enc.plane[0].block[1] = 1;
        set_str(enc.plane[1].role, "scale");
        enc.plane[1].kind = RAD_PLANE_TILED; enc.plane[1].dtype = RAD_F16;
        enc.plane[1].block[0] = 1; enc.plane[1].block[1] = G;

        RadParam lp0[] = { P_I("M", 40), P_I("N", N), P_I("K", K), P_I("group", G), P_S("dtype", "w8a8") };
        const int sel_w[1] = { 0 }, sel_s[1] = { 1 };
        RadTensor raw_w[1] = { make_2d(hw.data(), RAD_I8, N, K) };
        RadTensor raw_s[1] = { make_2d(hws.data(), RAD_F16, N, ngrp) };
        RadLayout Lw {}, Ls {};
        std::vector<uint8_t> dev_w, dev_s;
        bool ok = run_opd_rt(k_w8, lp0, 5, 2, &enc, sel_w, raw_w, { hw.size() }, 1, &Lw, dev_w) &&
                  run_opd_rt(k_w8, lp0, 5, 3, &enc, sel_s, raw_s, { hws.size() * 2 }, 1, &Ls, dev_s);

        DevBuf dw(dev_w.size()), dws(dev_s.size());
        if (!g_dry_run) ok = ok && dw.upload(dev_w.data()) && dws.upload(dev_s.data());
        double worst = 0.0;
        for (int64_t M : { int64_t(4), int64_t(40) }) {
            std::vector<int8_t> ha_lin(static_cast<size_t>(M * K)), ha_perm(static_cast<size_t>(M * K));
            for (auto& v : ha_lin) v = static_cast<int8_t>((int)(rand_u32() % 201u) - 100);
            for (int64_t m = 0; m < M; ++m)
                for (int64_t c = 0; c < K; ++c)
                    ha_perm[static_cast<size_t>(m * K + bw_iqr::i8_step_pos(c))] = ha_lin[static_cast<size_t>(m * K + c)];
            std::vector<float> has(static_cast<size_t>(M));
            for (auto& v : has) v = 0.01f + std::fabs(rand_f32(0.03f));
            if (!g_dry_run) {
                std::vector<uint16_t> hy_ref(static_cast<size_t>(M * N)), hy_bw(static_cast<size_t>(M * N));
                for (int64_t m = 0; m < M; ++m)
                    for (int64_t n = 0; n < N; ++n) {
                        double acc = 0.0;
                        for (int64_t gi = 0; gi < ngrp; ++gi) {
                            int32_t d = 0;
                            for (int64_t c = gi * G; c < (gi + 1) * G; ++c)
                                d += int32_t(ha_lin[static_cast<size_t>(m * K + c)]) * int32_t(hw[static_cast<size_t>(n * K + c)]);
                            acc += double(d) * double(rad_f16_to_f32(hws[static_cast<size_t>(n * ngrp + gi)]));
                        }
                        hy_ref[static_cast<size_t>(m * N + n)] = rad_f32_to_bf16(static_cast<float>(acc * double(has[static_cast<size_t>(m)])));
                    }
                DevBuf da(M * K), das(M * 4), dy(M * N * 2);
                ok = ok && da.upload(ha_perm.data()) && das.upload(has.data());
                RadParam lp[] = { P_I("M", M), P_I("N", N), P_I("K", K), P_I("group", G), P_S("dtype", "w8a8") };
                RadTensor bt[] = { make_2d(da.ptr, RAD_I8, M, K), make_1d(das.ptr, RAD_F32, M),
                                   make_2d(dw.ptr, Lw.dtype, N, K), make_2d(dws.ptr, Ls.dtype, N, ngrp),
                                   make_2d(dy.ptr, RAD_BF16, M, N) };
                RadArgs ba { bt, 5, lp, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
                ok = ok && launch_bw_ok(bw, "bw_gemm_w8a8", ba, s) && dy.download(hy_bw.data());
                worst = std::max(worst, bf16_ulp_check(hy_ref, hy_bw, 2.0, 2e-3));
            }
        }
        report(g_dry_run ? "gemm_nt_q(w8a8,M4/40)[layout+dry]" : "gemm_nt_q(w8a8,M4/40)",
               "gemm_nt_q", ok && worst <= 1.0, worst, 1.0);
    }

    /* E. bw_logits_gemm_i8 (non-multiple-of-4/64 vocab NV=1002 matching Ripple NV=100278 % 4 == 2!
     * Covers scalar M=3 + BF16 HMMA BM=16 (M=6,16), BM=64 (M=40), and BM=128 (M=96)!) */
    {
        const RadKernelInfo* k_li8 = bw.find_kernel("bw_logits_gemm_i8");
        const int64_t V = 1002, E = 512, ngrp = E / 128;
        std::vector<int8_t> hw(static_cast<size_t>(V * E));
        for (auto& v : hw) v = static_cast<int8_t>((int)(rand_u32() % 201u) - 100);
        std::vector<uint16_t> hws(static_cast<size_t>(V * ngrp));
        for (auto& v : hws) v = rad_f32_to_bf16(0.01f + std::fabs(rand_f32(0.03f)));

        RadEncoding enc {};
        set_str(enc.scheme, "affine");
        enc.n_planes = 2;
        set_str(enc.plane[0].role, "codes");
        enc.plane[0].kind = RAD_PLANE_TILED; enc.plane[0].dtype = RAD_I8;
        enc.plane[0].block[0] = 1; enc.plane[0].block[1] = 1;
        set_str(enc.plane[1].role, "scale");
        enc.plane[1].kind = RAD_PLANE_TILED; enc.plane[1].dtype = RAD_BF16;
        enc.plane[1].block[0] = 1; enc.plane[1].block[1] = 128;

        RadParam lp0[] = { P_I("M", 96), P_I("n_vocab", V), P_I("n_embd", E), P_S("dtype", "bf16") };
        const int sel_lm[2] = { 0, 1 };
        RadTensor raw_lm[2] = { make_2d(hw.data(), RAD_I8, V, E), make_2d(hws.data(), RAD_BF16, V, ngrp) };
        RadLayout Llm {}, Lrej {};
        std::vector<uint8_t> dev_w;
        bool ok = run_opd_rt(k_li8, lp0, 4, 1, &enc, sel_lm, raw_lm, { hw.size(), hws.size() * 2 }, 2, &Llm, dev_w);

        /* Reject plain BF16 head (must fall through to cuBLASLt bw_logits_gemm!) */
        std::vector<uint16_t> hbf_dummy(static_cast<size_t>(V * E), 0);
        RadEncoding bf_enc {};
        set_str(bf_enc.scheme, "plain");
        bf_enc.n_planes = 1;
        set_str(bf_enc.plane[0].role, "values");
        bf_enc.plane[0].dtype = RAD_BF16;
        const int sel_bf[1] = { 0 };
        RadTensor raw_bf[1] = { make_2d(hbf_dummy.data(), RAD_BF16, V, E) };
        ok = ok && (k_li8 && k_li8->layout && k_li8->layout(lp0, 4, 1, &bf_enc, sel_bf, raw_bf, 1, &Lrej) != RAD_OK);

        if (g_dry_run) {
            report("logits_gemm(i8_lm_row,M3/6/16/40/96)[layout+dry]", "logits_gemm", ok, 0.0, 1.0);
        } else {
            DevBuf dw(dev_w.size());
            ok = ok && dw.upload(dev_w.data());
            double worst = 0.0;
            for (int64_t M : { int64_t(3), int64_t(6), int64_t(16), int64_t(40), int64_t(96) }) {
                std::vector<uint16_t> hx(static_cast<size_t>(M * E));
                for (auto& v : hx) v = rad_f32_to_bf16(rand_f32(1.0f));
                std::vector<float> hl_ref(static_cast<size_t>(M * V)), hl_bw(static_cast<size_t>(M * V));
                for (int64_t m = 0; m < M; ++m)
                    for (int64_t v = 0; v < V; ++v) {
                        double acc = 0.0;
                        for (int64_t gi = 0; gi < ngrp; ++gi) {
                            double d = 0.0;
                            for (int64_t k = gi * 128; k < (gi + 1) * 128; ++k)
                                d += double(rad_bf16_to_f32(hx[static_cast<size_t>(m * E + k)])) *
                                     double(hw[static_cast<size_t>(v * E + k)]);
                            acc += d * double(rad_bf16_to_f32(hws[static_cast<size_t>(v * ngrp + gi)]));
                        }
                        hl_ref[static_cast<size_t>(m * V + v)] = static_cast<float>(acc);
                    }
                DevBuf dx(M * E * 2), dl(M * V * 4);
                ok = ok && dx.upload(hx.data());
                RadParam lp[] = { P_I("M", M), P_I("n_vocab", V), P_I("n_embd", E), P_S("dtype", "bf16") };
                RadTensor bt[] = { make_2d(dx.ptr, RAD_BF16, M, E),
                                   make_2d(dw.ptr, Llm.dtype, V, bw_iqr::lm_row_bytes(E)),
                                   make_2d(dl.ptr, RAD_F32, M, V) };
                RadArgs ba { bt, 3, lp, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
                ok = ok && launch_bw_ok(bw, "bw_logits_gemm_i8", ba, s) && dl.download(hl_bw.data());
                worst = std::max(worst, f32_rel_check(hl_ref, hl_bw, 2e-3, 1e-3));
            }
            report("logits_gemm(i8_lm_row,M3/6/16/40/96)", "logits_gemm", ok && worst <= 1.0, worst, 1.0);
        }
    }
    /* F. Fused qkv_norm_rope_kv_store (hd=128, RoPE + NoPE, bf16 + i8 KV!) */
    for (int kv_is_i8 : { 0, 1 }) {
        for (int rot_dim : { 128, 0 }) {
            const int64_t M = 4, HD = 128, NH = 8, NK = 2, BS = 16, NBLK = 4;
            const int64_t kv_row_el = kv_is_i8 ? (2 * HD + 4) : (2 * HD);
            std::vector<uint16_t> hq_orig(M * NH * HD), hk_orig(M * NK * HD), hv_orig(M * NK * HD);
            std::vector<uint16_t> hqw(HD), hkw(HD);
            for (auto& v : hq_orig) v = rad_f32_to_bf16(rand_f32(1.2f));
            for (auto& v : hk_orig) v = rad_f32_to_bf16(rand_f32(1.2f));
            for (auto& v : hv_orig) v = rad_f32_to_bf16(rand_f32(1.2f));
            for (auto& v : hqw)     v = rad_f32_to_bf16(0.5f + rand_f32(0.4f));
            for (auto& v : hkw)     v = rad_f32_to_bf16(0.5f + rand_f32(0.4f));
            std::vector<int32_t> hpos = { 0, 5, 17, 42 };
            std::vector<int32_t> hsmap = { 1, 16, 33, 60 };

            /* Reference: run rmsnorm on Q & K, then NeoX rope (if rot_dim>0), then kv_store via libref! */
            std::vector<uint16_t> hq_ref = hq_orig, hk_ref = hk_orig, hv_ref = hv_orig;
            std::vector<uint16_t> hq_bw  = hq_orig, hk_bw  = hk_orig, hv_bw  = hv_orig;
            const size_t kv_bytes = static_cast<size_t>(NBLK * NK * BS * kv_row_el * (kv_is_i8 ? 1 : 2));
            std::vector<uint8_t> hkv_ref(kv_bytes, 0), hkv_bw(kv_bytes, 0);

            RadParam pnq[] = { P_I("M", M * NH), P_I("n", HD), P_F("eps", 1e-6), P_S("dtype", "bf16"), P_F("wadd", 0.0) };
            RadTensor rt_nq[] = { make_2d(hq_ref.data(), RAD_BF16, M, NH * HD), make_1d(hqw.data(), RAD_BF16, HD),
                                  make_2d(hq_ref.data(), RAD_BF16, M, NH * HD) };
            RadArgs ra_nq { rt_nq, 3, pnq, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
            RadParam pnk[] = { P_I("M", M * NK), P_I("n", HD), P_F("eps", 1e-6), P_S("dtype", "bf16"), P_F("wadd", 0.0) };
            RadTensor rt_nk[] = { make_2d(hk_ref.data(), RAD_BF16, M, NK * HD), make_1d(hkw.data(), RAD_BF16, HD),
                                  make_2d(hk_ref.data(), RAD_BF16, M, NK * HD) };
            RadArgs ra_nk { rt_nk, 3, pnk, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
            bool ok = launch_ref_ok(ref, "rmsnorm", ra_nq) && launch_ref_ok(ref, "rmsnorm", ra_nk);

            if (rot_dim > 0) {
                /* Pack [Q|K|V] into temp buffer to run libref rope identically */
                const int64_t qkv_w = (NH + 2 * NK) * HD;
                std::vector<uint16_t> hqkv(static_cast<size_t>(M * qkv_w), 0);
                for (int64_t r = 0; r < M; ++r) {
                    std::memcpy(&hqkv[r * qkv_w], &hq_ref[r * NH * HD], NH * HD * 2);
                    std::memcpy(&hqkv[r * qkv_w + NH * HD], &hk_ref[r * NK * HD], NK * HD * 2);
                }
                RadParam prp[] = { P_I("M", M), P_I("head_dim", HD), P_I("n_head", NH), P_I("n_head_kv", NK),
                                   P_F("theta", 1000000.0), P_F("scale", 1.0), P_S("mode", "neox"), P_I("rotary_dim", rot_dim) };
                RadTensor rtrp[] = { make_2d(hqkv.data(), RAD_BF16, M, qkv_w), make_1d(hpos.data(), RAD_I32, M) };
                RadArgs rarp { rtrp, 2, prp, 8, nullptr, 0, nullptr, 0, 1, -1, 0 };
                ok = ok && launch_ref_ok(ref, "rope", rarp);
                for (int64_t r = 0; r < M; ++r) {
                    std::memcpy(&hq_ref[r * NH * HD], &hqkv[r * qkv_w], NH * HD * 2);
                    std::memcpy(&hk_ref[r * NK * HD], &hqkv[r * qkv_w + NH * HD], NK * HD * 2);
                }
            }
            RadParam pkv[] = { P_I("M", M), P_I("head_dim", HD), P_I("n_head_kv", NK),
                               P_I("block_size", BS), P_S("kv_dtype", kv_is_i8 ? "i8" : "bf16") };
            RadTensor rtkv[] = { make_3d(hk_ref.data(), RAD_BF16, M, NK, HD),
                                 make_3d(hv_ref.data(), RAD_BF16, M, NK, HD),
                                 make_1d(hsmap.data(), RAD_I32, M),
                                 make_4d(hkv_ref.data(), kv_is_i8 ? RAD_I8 : RAD_BF16, NBLK, NK, BS, kv_row_el) };
            RadArgs rakv { rtkv, 4, pkv, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_ref_ok(ref, "kv_store", rakv);

            const std::string label = std::string("qkv_norm_rope_kv_store(") +
                                      (kv_is_i8 ? "i8" : "bf16") + "," + (rot_dim ? "rope" : "nope") + ")";
            if (g_dry_run) {
                report((label + "[dry]").c_str(), "qkv_norm_rope_kv_store", ok, 0.0, 1.0);
            } else {
                DevBuf dq(hq_bw.size() * 2), dk(hk_bw.size() * 2), dv(hv_bw.size() * 2),
                       dpos(M * 4), dqw(HD * 2), dkw(HD * 2), dsmap(M * 4), dkv(kv_bytes);
                ok = ok && dq.upload(hq_bw.data()) && dk.upload(hk_bw.data()) && dv.upload(hv_bw.data()) &&
                     dpos.upload(hpos.data()) && dqw.upload(hqw.data()) && dkw.upload(hkw.data()) &&
                     dsmap.upload(hsmap.data()) && dkv.upload(hkv_bw.data());
                RadParam pf[] = { P_I("M", M), P_I("head_dim", HD), P_I("n_head", NH), P_I("n_head_kv", NK),
                                  P_F("theta", 1000000.0), P_F("eps", 1e-6), P_F("scale", 1.0), P_S("mode", "neox"),
                                  P_I("rotary_dim", rot_dim), P_F("wadd", 0.0), P_S("dtype", "bf16"),
                                  P_I("v_norm", 0), P_I("block_size", BS), P_S("kv_dtype", kv_is_i8 ? "i8" : "bf16") };
                RadTensor bt[] = { make_3d(dq.ptr, RAD_BF16, M, NH, HD),
                                   make_3d(dk.ptr, RAD_BF16, M, NK, HD),
                                   make_3d(dv.ptr, RAD_BF16, M, NK, HD),
                                   make_1d(dpos.ptr, RAD_I32, M),
                                   make_1d(dqw.ptr, RAD_BF16, HD),
                                   make_1d(dkw.ptr, RAD_BF16, HD),
                                   make_1d(dsmap.ptr, RAD_I32, M),
                                   make_4d(dkv.ptr, kv_is_i8 ? RAD_I8 : RAD_BF16, NBLK, NK, BS, kv_row_el) };
                RadArgs ba { bt, 8, pf, 14, nullptr, 0, nullptr, 0, 1, -1, 0 };
                ok = ok && launch_bw_ok(bw, "bw_qkv_norm_rope_kv_store", ba, s) &&
                     dq.download(hq_bw.data()) && dk.download(hk_bw.data()) && dkv.download(hkv_bw.data());
                double worst = std::max(bf16_ulp_check(hq_ref, hq_bw, 2.0, 2e-4),
                                        bf16_ulp_check(hk_ref, hk_bw, 2.0, 2e-4));
                if (!kv_is_i8) {
                    std::vector<uint16_t> kr(kv_bytes / 2), kb(kv_bytes / 2);
                    std::memcpy(kr.data(), hkv_ref.data(), kv_bytes);
                    std::memcpy(kb.data(), hkv_bw.data(), kv_bytes);
                    worst = std::max(worst, bf16_ulp_check(kr, kb, 2.0, 2e-4));
                } else {
                    int max_idiff = 0;
                    double max_srel = 0.0;
                    for (size_t row_off = 0; row_off < kv_bytes; row_off += static_cast<size_t>(kv_row_el)) {
                        for (int c = 0; c < 2 * HD; ++c) {
                            max_idiff = std::max(max_idiff, std::abs(int(int8_t(hkv_ref[row_off + c])) - int(int8_t(hkv_bw[row_off + c]))));
                        }
                        /* Also verify BOTH inline f16 K & V scale bytes at [256..259]! */
                        for (int sidx = 0; sidx < 2; ++sidx) {
                            const size_t sb = row_off + static_cast<size_t>(2 * HD + 2 * sidx);
                            const uint16_t hr = static_cast<uint16_t>(hkv_ref[sb]) | (static_cast<uint16_t>(hkv_ref[sb + 1]) << 8);
                            const uint16_t hb = static_cast<uint16_t>(hkv_bw[sb])  | (static_cast<uint16_t>(hkv_bw[sb + 1]) << 8);
                            const float fr = rad_f16_to_f32(hr), fb = rad_f16_to_f32(hb);
                            const double rel = std::fabs(double(fr) - double(fb)) / std::max(1e-4, std::fabs(double(fr)));
                            max_srel = std::max(max_srel, rel);
                        }
                    }
                    if (max_idiff > 2) worst = std::max(worst, double(max_idiff));
                    if (max_srel > 0.02) worst = std::max(worst, max_srel * 100.0);
                }
                report(label.c_str(), "qkv_norm_rope_kv_store", ok && worst <= 1.0, worst, 1.0);
            }
        }
    }

    /* Extra: v_from_k=1 + default v_norm=1 + partial rotary_dim=64 ladder="rotary" */
    {
        const int64_t M = 3, NH = 4, NK = 2, HD = 128, BS = 16, NBLK = 2;
        std::vector<uint16_t> hq(M * NH * HD), hk(M * NK * HD), hv(M * NK * HD, 0), hqw(HD), hkw(HD);
        for (auto& v : hq)  v = rad_f32_to_bf16(rand_f32(2.0f));
        for (auto& v : hk)  v = rad_f32_to_bf16(rand_f32(2.0f));
        for (auto& v : hqw) v = rad_f32_to_bf16(0.5f + std::fabs(rand_f32(1.0f)));
        for (auto& v : hkw) v = rad_f32_to_bf16(0.5f + std::fabs(rand_f32(1.0f)));
        std::vector<int32_t> hpos = { 0, 5, 19 };
        std::vector<int32_t> hsmap = { 1, 17, 3 };

        std::vector<uint16_t> hq_ref = hq, hk_ref = hk, hv_ref = hk; /* v_from_k copies raw K before norm */
        std::vector<uint16_t> hq_bw = hq, hk_bw = hk, hv_bw = hv;
        const int64_t kv_row_el = 2 * HD;
        const size_t kv_bytes = static_cast<size_t>(NBLK * NK * BS * kv_row_el * 2);
        std::vector<uint8_t> hkv_ref(kv_bytes, 0), hkv_bw(kv_bytes, 0);

        std::vector<uint16_t> hones(HD, rad_f32_to_bf16(1.0f));
        RadParam pnq[] = { P_I("M", M * NH), P_I("n", HD), P_F("eps", 1e-6), P_S("dtype", "bf16") };
        RadTensor rtnq[] = { make_2d(hq_ref.data(), RAD_BF16, M * NH, HD), make_1d(hqw.data(), RAD_BF16, HD),
                             make_2d(hq_ref.data(), RAD_BF16, M * NH, HD) };
        RadArgs ra_nq { rtnq, 3, pnq, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
        RadParam pnk[] = { P_I("M", M * NK), P_I("n", HD), P_F("eps", 1e-6), P_S("dtype", "bf16") };
        RadTensor rtnk[] = { make_2d(hk_ref.data(), RAD_BF16, M * NK, HD), make_1d(hkw.data(), RAD_BF16, HD),
                             make_2d(hk_ref.data(), RAD_BF16, M * NK, HD) };
        RadArgs ra_nk { rtnk, 3, pnk, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
        RadTensor rtnv[] = { make_2d(hv_ref.data(), RAD_BF16, M * NK, HD), make_1d(hones.data(), RAD_BF16, HD),
                             make_2d(hv_ref.data(), RAD_BF16, M * NK, HD) };
        RadArgs ra_nv { rtnv, 3, pnk, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "rmsnorm", ra_nq) && launch_ref_ok(ref, "rmsnorm", ra_nk) &&
                  launch_ref_ok(ref, "rmsnorm", ra_nv);

        const int64_t qkv_w = (NH + 2 * NK) * HD;
        std::vector<uint16_t> hqkv(static_cast<size_t>(M * qkv_w), 0);
        for (int64_t r = 0; r < M; ++r) {
            std::memcpy(&hqkv[r * qkv_w], &hq_ref[r * NH * HD], NH * HD * 2);
            std::memcpy(&hqkv[r * qkv_w + NH * HD], &hk_ref[r * NK * HD], NK * HD * 2);
        }
        RadParam prp[] = { P_I("M", M), P_I("head_dim", HD), P_I("n_head", NH), P_I("n_head_kv", NK),
                           P_F("theta", 10000.0), P_F("scale", 1.0), P_S("mode", "neox"), P_I("rotary_dim", 64) };
        RadTensor rtrp[] = { make_2d(hqkv.data(), RAD_BF16, M, qkv_w), make_1d(hpos.data(), RAD_I32, M) };
        RadArgs rarp { rtrp, 2, prp, 8, nullptr, 0, nullptr, 0, 1, -1, 0 };
        ok = ok && launch_ref_ok(ref, "rope", rarp);
        for (int64_t r = 0; r < M; ++r) {
            std::memcpy(&hq_ref[r * NH * HD], &hqkv[r * qkv_w], NH * HD * 2);
            std::memcpy(&hk_ref[r * NK * HD], &hqkv[r * qkv_w + NH * HD], NK * HD * 2);
        }
        RadParam pkv[] = { P_I("M", M), P_I("head_dim", HD), P_I("n_head_kv", NK),
                           P_I("block_size", BS), P_S("kv_dtype", "bf16") };
        RadTensor rtkv[] = { make_3d(hk_ref.data(), RAD_BF16, M, NK, HD),
                             make_3d(hv_ref.data(), RAD_BF16, M, NK, HD),
                             make_1d(hsmap.data(), RAD_I32, M),
                             make_4d(hkv_ref.data(), RAD_BF16, NBLK, NK, BS, kv_row_el) };
        RadArgs rakv { rtkv, 4, pkv, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
        ok = ok && launch_ref_ok(ref, "kv_store", rakv);

        if (g_dry_run) {
            report("qkv_norm_rope_kv_store(v_from_k+rot64)[dry]", "qkv_norm_rope_kv_store", ok, 0.0, 1.0);
        } else {
            DevBuf dq(hq_bw.size() * 2), dk(hk_bw.size() * 2), dv(hv_bw.size() * 2),
                   dpos(M * 4), dqw(HD * 2), dkw(HD * 2), dsmap(M * 4), dkv(kv_bytes);
            ok = ok && dq.upload(hq_bw.data()) && dk.upload(hk_bw.data()) && dv.upload(hv_bw.data()) &&
                 dpos.upload(hpos.data()) && dqw.upload(hqw.data()) && dkw.upload(hkw.data()) &&
                 dsmap.upload(hsmap.data()) && dkv.upload(hkv_bw.data());
            /* Omit v_norm to test default v_norm=1 with v_from_k=1 and partial rotary_dim=64! */
            RadParam pf[] = { P_I("M", M), P_I("head_dim", HD), P_I("n_head", NH), P_I("n_head_kv", NK),
                              P_F("theta", 10000.0), P_F("eps", 1e-6), P_F("scale", 1.0), P_S("mode", "neox"),
                              P_I("rotary_dim", 64), P_F("wadd", 0.0), P_S("dtype", "bf16"),
                              P_I("v_from_k", 1), P_I("block_size", BS), P_S("kv_dtype", "bf16") };
            RadTensor bt[] = { make_3d(dq.ptr, RAD_BF16, M, NH, HD),
                               make_3d(dk.ptr, RAD_BF16, M, NK, HD),
                               make_3d(dv.ptr, RAD_BF16, M, NK, HD),
                               make_1d(dpos.ptr, RAD_I32, M),
                               make_1d(dqw.ptr, RAD_BF16, HD),
                               make_1d(dkw.ptr, RAD_BF16, HD),
                               make_1d(dsmap.ptr, RAD_I32, M),
                               make_4d(dkv.ptr, RAD_BF16, NBLK, NK, BS, kv_row_el) };
            RadArgs ba { bt, 8, pf, 14, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_qkv_norm_rope_kv_store", ba, s) &&
                 dq.download(hq_bw.data()) && dk.download(hk_bw.data()) &&
                 dv.download(hv_bw.data()) && dkv.download(hkv_bw.data());
            std::vector<uint16_t> kr(kv_bytes / 2), kb(kv_bytes / 2);
            std::memcpy(kr.data(), hkv_ref.data(), kv_bytes);
            std::memcpy(kb.data(), hkv_bw.data(), kv_bytes);
            double worst = std::max({ bf16_ulp_check(hq_ref, hq_bw, 2.0, 2e-4),
                                      bf16_ulp_check(hk_ref, hk_bw, 2.0, 2e-4),
                                      bf16_ulp_check(hv_ref, hv_bw, 2.0, 2e-4),
                                      bf16_ulp_check(kr, kb, 2.0, 2e-4) });
            report("qkv_norm_rope_kv_store(v_from_k+rot64)", "qkv_norm_rope_kv_store", ok && worst <= 1.0, worst, 1.0);
        }
    }

    /* G. Fused qkv_norm_rope (hd=256, separate Q/K/V, v_norm=1) */
    {
        const int64_t M = 4, HD = 256, NH = 4, NK = 2;
        std::vector<uint16_t> hq_orig(M * NH * HD), hk_orig(M * NK * HD), hv_orig(M * NK * HD);
        std::vector<uint16_t> hqw(HD), hkw(HD);
        for (auto& v : hq_orig) v = rad_f32_to_bf16(rand_f32(1.0f));
        for (auto& v : hk_orig) v = rad_f32_to_bf16(rand_f32(1.0f));
        for (auto& v : hv_orig) v = rad_f32_to_bf16(rand_f32(1.0f));
        for (auto& v : hqw)     v = rad_f32_to_bf16(0.8f + rand_f32(0.3f));
        for (auto& v : hkw)     v = rad_f32_to_bf16(0.8f + rand_f32(0.3f));
        std::vector<int32_t> hpos = { 0, 7, 19, 63 };

        std::vector<uint16_t> hq_ref = hq_orig, hk_ref = hk_orig, hv_ref = hv_orig;
        std::vector<uint16_t> hq_bw  = hq_orig, hk_bw  = hk_orig, hv_bw  = hv_orig;
        RadParam pnq[] = { P_I("M", M * NH), P_I("n", HD), P_F("eps", 1e-6), P_S("dtype", "bf16"), P_F("wadd", 0.0) };
        RadTensor rt_nq[] = { make_2d(hq_ref.data(), RAD_BF16, M, NH * HD), make_1d(hqw.data(), RAD_BF16, HD),
                              make_2d(hq_ref.data(), RAD_BF16, M, NH * HD) };
        RadArgs ra_nq { rt_nq, 3, pnq, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
        RadParam pnk[] = { P_I("M", M * NK), P_I("n", HD), P_F("eps", 1e-6), P_S("dtype", "bf16"), P_F("wadd", 0.0) };
        RadTensor rt_nk[] = { make_2d(hk_ref.data(), RAD_BF16, M, NK * HD), make_1d(hkw.data(), RAD_BF16, HD),
                              make_2d(hk_ref.data(), RAD_BF16, M, NK * HD) };
        RadArgs ra_nk { rt_nk, 3, pnk, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
        RadParam pnv[] = { P_I("M", M * NK), P_I("n", HD), P_F("eps", 1e-6), P_S("dtype", "bf16") };
        RadTensor rt_nv[] = { make_2d(hv_ref.data(), RAD_BF16, M, NK * HD),
                              make_2d(hv_ref.data(), RAD_BF16, M, NK * HD) };
        RadArgs ra_nv { rt_nv, 2, pnv, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "rmsnorm", ra_nq) &&
                  launch_ref_ok(ref, "rmsnorm", ra_nk) &&
                  launch_ref_ok(ref, "rmsnorm_p", ra_nv);

        const int64_t qkv_w = (NH + 2 * NK) * HD;
        std::vector<uint16_t> hqkv(static_cast<size_t>(M * qkv_w), 0);
        for (int64_t r = 0; r < M; ++r) {
            std::memcpy(&hqkv[r * qkv_w], &hq_ref[r * NH * HD], NH * HD * 2);
            std::memcpy(&hqkv[r * qkv_w + NH * HD], &hk_ref[r * NK * HD], NK * HD * 2);
        }
        RadParam prp[] = { P_I("M", M), P_I("head_dim", HD), P_I("n_head", NH), P_I("n_head_kv", NK),
                           P_F("theta", 10000.0), P_F("scale", 1.0), P_S("mode", "neox"), P_I("rotary_dim", HD) };
        RadTensor rtrp[] = { make_2d(hqkv.data(), RAD_BF16, M, qkv_w), make_1d(hpos.data(), RAD_I32, M) };
        RadArgs rarp { rtrp, 2, prp, 8, nullptr, 0, nullptr, 0, 1, -1, 0 };
        ok = ok && launch_ref_ok(ref, "rope", rarp);
        for (int64_t r = 0; r < M; ++r) {
            std::memcpy(&hq_ref[r * NH * HD], &hqkv[r * qkv_w], NH * HD * 2);
            std::memcpy(&hk_ref[r * NK * HD], &hqkv[r * qkv_w + NH * HD], NK * HD * 2);
        }

        if (g_dry_run) {
            report("qkv_norm_rope(hd256)[dry]", "qkv_norm_rope", ok, 0.0, 1.0);
        } else {
            DevBuf dq(hq_bw.size() * 2), dk(hk_bw.size() * 2), dv(hv_bw.size() * 2),
                   dpos(M * 4), dqw(HD * 2), dkw(HD * 2);
            ok = ok && dq.upload(hq_bw.data()) && dk.upload(hk_bw.data()) && dv.upload(hv_bw.data()) &&
                 dpos.upload(hpos.data()) && dqw.upload(hqw.data()) && dkw.upload(hkw.data());
            RadParam pf[] = { P_I("M", M), P_I("head_dim", HD), P_I("n_head", NH), P_I("n_head_kv", NK),
                              P_F("theta", 10000.0), P_F("eps", 1e-6), P_F("scale", 1.0), P_S("mode", "neox"),
                              P_I("rotary_dim", HD), P_S("ladder", "rotary"), P_F("wadd", 0.0),
                              P_I("v_from_k", 0), P_I("v_norm", 1), P_S("dtype", "bf16") };
            RadTensor bt[] = { make_3d(dq.ptr, RAD_BF16, M, NH, HD), make_3d(dk.ptr, RAD_BF16, M, NK, HD),
                               make_3d(dv.ptr, RAD_BF16, M, NK, HD), make_1d(dpos.ptr, RAD_I32, M),
                               make_1d(dqw.ptr, RAD_BF16, HD), make_1d(dkw.ptr, RAD_BF16, HD) };
            RadArgs ba { bt, 6, pf, 14, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_qkv_norm_rope", ba, s) &&
                 dq.download(hq_bw.data()) && dk.download(hk_bw.data()) && dv.download(hv_bw.data());
            double worst = std::max({ bf16_ulp_check(hq_ref, hq_bw, 2.0, 2e-4),
                                      bf16_ulp_check(hk_ref, hk_bw, 2.0, 2e-4),
                                      bf16_ulp_check(hv_ref, hv_bw, 2.0, 2e-4) });
            report("qkv_norm_rope(hd256)", "qkv_norm_rope", ok && worst <= 1.0, worst, 1.0);
        }
    }

    /* H. Fused qk_norm_rope_gate & qk_norm_rope_gate_kv_store (hd=128, rot=64, bf16 KV) */
    for (int do_store : { 0, 1 }) {
        const int64_t M = 4, HD = 128, NH = 4, NK = 2, ROT = 64, BS = 16, NBLK = 4;
        const int64_t cs_rows = 32;
        std::vector<uint16_t> hqg(M * NH * 2 * HD), hk(M * NK * HD), hv(M * NK * HD);
        std::vector<float> hqw(HD), hkw(HD), hcs(cs_rows * ROT, 0.0f);
        for (auto& v : hqg) v = rad_f32_to_bf16(rand_f32(1.0f));
        for (auto& v : hk)  v = rad_f32_to_bf16(rand_f32(1.0f));
        for (auto& v : hv)  v = rad_f32_to_bf16(rand_f32(1.0f));
        for (auto& v : hqw) v = 0.5f + rand_f32(0.3f);
        for (auto& v : hkw) v = 0.5f + rand_f32(0.3f);
        std::vector<int32_t> hpos = { 0, 3, 11, 25 };
        std::vector<int32_t> hsmap = { 2, 17, 35, 59 };
        RadParam prt[] = { P_I("M", M), P_I("rot", ROT), P_F("theta", 10000.0), P_F("scale", 1.0), P_S("dtype", "f32") };
        RadTensor rtrt[] = { make_1d(hpos.data(), RAD_I32, M), make_2d(hcs.data(), RAD_F32, cs_rows, ROT) };
        RadArgs rart { rtrt, 2, prt, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "rope_table", rart);

        /* Compute exact host oracle for [q|gate] split + RMSNorm + table NeoX RoPE + optional KV store. */
        std::vector<uint16_t> hqo_ref(M * NH * HD, 0), hko_ref(M * NK * HD, 0), hgo_ref(M * NH * HD, 0);
        for (int64_t r = 0; r < M; ++r) {
            const int64_t p = hpos[r];
            for (int64_t h = 0; h < NH; ++h) {
                float ss = 0.0f;
                for (int64_t d = 0; d < HD; ++d) {
                    const float x = rad_bf16_to_f32(hqg[r * NH * 2 * HD + h * 2 * HD + d]);
                    ss += x * x;
                }
                const float inv = 1.0f / std::sqrt(ss / static_cast<float>(HD) + 1e-6f);
                std::vector<float> tmp(HD);
                for (int64_t d = 0; d < HD; ++d) {
                    const float x = rad_bf16_to_f32(hqg[r * NH * 2 * HD + h * 2 * HD + d]);
                    tmp[d] = rad_bf16_to_f32(rad_f32_to_bf16(x * inv * (hqw[d] + 1.0f)));
                    hgo_ref[r * NH * HD + h * HD + d] = hqg[r * NH * 2 * HD + h * 2 * HD + HD + d];
                }
                for (int64_t j = 0; j < ROT / 2; ++j) {
                    const float c = hcs[p * ROT + j], sn = hcs[p * ROT + ROT / 2 + j];
                    const float x0 = tmp[j], x1 = tmp[j + ROT / 2];
                    tmp[j]           = x0 * c - x1 * sn;
                    tmp[j + ROT / 2] = x0 * sn + x1 * c;
                }
                for (int64_t d = 0; d < HD; ++d) hqo_ref[r * NH * HD + h * HD + d] = rad_f32_to_bf16(tmp[d]);
            }
            for (int64_t kh = 0; kh < NK; ++kh) {
                float ss = 0.0f;
                for (int64_t d = 0; d < HD; ++d) {
                    const float x = rad_bf16_to_f32(hk[r * NK * HD + kh * HD + d]);
                    ss += x * x;
                }
                const float inv = 1.0f / std::sqrt(ss / static_cast<float>(HD) + 1e-6f);
                std::vector<float> tmp(HD);
                for (int64_t d = 0; d < HD; ++d) {
                    const float x = rad_bf16_to_f32(hk[r * NK * HD + kh * HD + d]);
                    tmp[d] = rad_bf16_to_f32(rad_f32_to_bf16(x * inv * (hkw[d] + 1.0f)));
                }
                for (int64_t j = 0; j < ROT / 2; ++j) {
                    const float c = hcs[p * ROT + j], sn = hcs[p * ROT + ROT / 2 + j];
                    const float x0 = tmp[j], x1 = tmp[j + ROT / 2];
                    tmp[j]           = x0 * c - x1 * sn;
                    tmp[j + ROT / 2] = x0 * sn + x1 * c;
                }
                for (int64_t d = 0; d < HD; ++d) hko_ref[r * NK * HD + kh * HD + d] = rad_f32_to_bf16(tmp[d]);
            }
        }
        const int64_t kv_row_el = 2 * HD;
        std::vector<uint16_t> hkv_ref(static_cast<size_t>(NBLK * NK * BS * kv_row_el), 0);
        if (do_store) {
            RadParam pkv[] = { P_I("M", M), P_I("head_dim", HD), P_I("n_head_kv", NK),
                               P_I("block_size", BS), P_S("kv_dtype", "bf16") };
            RadTensor rtkv[] = { make_3d(hko_ref.data(), RAD_BF16, M, NK, HD),
                                 make_3d(hv.data(), RAD_BF16, M, NK, HD),
                                 make_1d(hsmap.data(), RAD_I32, M),
                                 make_4d(hkv_ref.data(), RAD_BF16, NBLK, NK, BS, kv_row_el) };
            RadArgs rakv { rtkv, 4, pkv, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_ref_ok(ref, "kv_store", rakv);
        }

        const char* op_name = do_store ? "qk_norm_rope_gate_kv_store" : "qk_norm_rope_gate";
        const char* kn_name = do_store ? "bw_qk_norm_rope_gate_kv_store" : "bw_qk_norm_rope_gate";
        if (g_dry_run) {
            report((std::string(op_name) + "(hd128)[dry]").c_str(), op_name, ok, 0.0, 1.0);
        } else {
            std::vector<uint16_t> hqo_bw(M * NH * HD, 0), hko_bw(M * NK * HD, 0), hgo_bw(M * NH * HD, 0);
            std::vector<uint16_t> hkv_bw(hkv_ref.size(), 0);
            DevBuf dqg(hqg.size() * 2), dk(hk.size() * 2), dcs(hcs.size() * 4), dpos(M * 4),
                   dqw(HD * 4), dkw(HD * 4), dqo(hqo_bw.size() * 2), dko(hko_bw.size() * 2),
                   dgo(hgo_bw.size() * 2), dv(hv.size() * 2), dsmap(M * 4), dkv(hkv_bw.size() * 2);
            ok = ok && dqg.upload(hqg.data()) && dk.upload(hk.data()) && dcs.upload(hcs.data()) &&
                 dpos.upload(hpos.data()) && dqw.upload(hqw.data()) && dkw.upload(hkw.data()) &&
                 dv.upload(hv.data()) && dsmap.upload(hsmap.data()) && dkv.upload(hkv_bw.data());
            RadParam pf[] = { P_I("M", M), P_I("head_dim", HD), P_I("n_head", NH), P_I("n_head_kv", NK),
                              P_I("rot", ROT), P_S("q_dtype", "bf16"), P_F("eps", 1e-6), P_F("wadd", 1.0),
                              P_I("cs_f32", 1), P_I("pos_i64", 0), P_I("block_size", BS), P_S("kv_dtype", "bf16") };
            RadTensor bt[] = { make_2d(dqg.ptr, RAD_BF16, M, NH * 2 * HD), make_2d(dk.ptr, RAD_BF16, M, NK * HD),
                               make_2d(dcs.ptr, RAD_F32, cs_rows, ROT), make_1d(dpos.ptr, RAD_I32, M),
                               make_1d(dqw.ptr, RAD_F32, HD), make_1d(dkw.ptr, RAD_F32, HD),
                               make_2d(dqo.ptr, RAD_BF16, M, NH * HD), make_2d(dko.ptr, RAD_BF16, M, NK * HD),
                               make_2d(dgo.ptr, RAD_BF16, M, NH * HD),
                               make_3d(dv.ptr, RAD_BF16, M, NK, HD), make_1d(dsmap.ptr, RAD_I32, M),
                               make_4d(dkv.ptr, RAD_BF16, NBLK, NK, BS, kv_row_el) };
            RadArgs ba { bt, do_store ? 12 : 9, pf, do_store ? 12 : 10, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, kn_name, ba, s) &&
                 dqo.download(hqo_bw.data()) && dko.download(hko_bw.data()) && dgo.download(hgo_bw.data());
            double worst = std::max({ bf16_ulp_check(hqo_ref, hqo_bw, 2.0, 2e-4),
                                      bf16_ulp_check(hko_ref, hko_bw, 2.0, 2e-4),
                                      bf16_ulp_check(hgo_ref, hgo_bw, 1.0, 1e-6) });
            if (do_store) {
                ok = ok && dkv.download(hkv_bw.data());
                worst = std::max(worst, bf16_ulp_check(hkv_ref, hkv_bw, 2.0, 2e-4));
            }
            report((std::string(op_name) + "(hd128)").c_str(), op_name, ok && worst <= 1.0, worst, 1.0);
        }
    }
}

/* ================================================================== 7.7 DFlash2 Ops */

void test_dflash(const LoadedPlugin& bw, const LoadedPlugin& ref, cudaStream_t s) {
    /* A. dflash_conv (taps=4 & taps=2) */
    for (int64_t taps : { int64_t(4), int64_t(2) }) {
        const int64_t T = 16, D = 64, GS = 16, NG = D / GS, BS = 8;
        std::vector<uint16_t> hx(T * D), hd(T * NG * taps), hb(taps * D);
        for (auto& v : hx) v = rad_f32_to_bf16(rand_f32(1.0f));
        for (auto& v : hd) v = rad_f32_to_bf16(rand_f32(0.5f));
        for (auto& v : hb) v = rad_f32_to_bf16(rand_f32(0.5f));
        std::vector<uint16_t> hy_ref(T * D), hy_bw(T * D);
        RadParam p[] = { P_I("T", T), P_I("hidden_size", D), P_I("taps", taps), P_I("group_size", GS),
                         P_I("NG", NG), P_I("block_size", BS), P_S("dtype", "bf16") };
        RadTensor rt[] = { make_2d(hx.data(), RAD_BF16, T, D), make_2d(hd.data(), RAD_BF16, T, NG * taps),
                           make_2d(hb.data(), RAD_BF16, taps, D), make_2d(hy_ref.data(), RAD_BF16, T, D) };
        RadArgs ra { rt, 4, p, 7, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "dflash_conv", ra);
        const std::string label = "dflash_conv(taps=" + std::to_string(taps) + ")";
        if (g_dry_run) {
            report((label + "[dry]").c_str(), "dflash_conv", ok, 0.0, 1.0);
        } else {
            DevBuf dx(T * D * 2), dd(T * NG * taps * 2), db(taps * D * 2), dy(T * D * 2);
            ok = ok && dx.upload(hx.data()) && dd.upload(hd.data()) && db.upload(hb.data());
            RadTensor bt[] = { make_2d(dx.ptr, RAD_BF16, T, D), make_2d(dd.ptr, RAD_BF16, T, NG * taps),
                               make_2d(db.ptr, RAD_BF16, taps, D), make_2d(dy.ptr, RAD_BF16, T, D) };
            RadArgs ba { bt, 4, p, 7, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_dflash_conv", ba, s) && dy.download(hy_bw.data());
            const double ratio = bf16_ulp_check(hy_ref, hy_bw, 2.0, 1e-4);
            report(label.c_str(), "dflash_conv", ok && ratio <= 1.0, ratio, 1.0);
        }
    }

    /* B. row_topk (f32 + ties + vocab_off + pairs) */
    {
        const int64_t M = 4, N = 64, R = 8, voff = 1000;
        std::vector<float> hx(M * N);
        for (auto& v : hx) v = rand_f32(5.0f);
        hx[0 * N + 7] = 12.0f; hx[0 * N + 41] = 12.0f; /* exact tie -> col 7 before 41 */
        std::vector<int32_t>  hi_ref(M * R), hi_bw(M * R);
        std::vector<float>    hv_ref(M * R), hv_bw(M * R);
        std::vector<uint32_t> hp_ref(M * 2 * R), hp_bw(M * 2 * R);
        RadParam p[] = { P_I("M", M), P_I("N", N), P_I("R", R), P_I("vocab_off", voff), P_S("dtype", "f32") };
        RadTensor rt[] = { make_2d(hx.data(), RAD_F32, M, N), make_2d(hi_ref.data(), RAD_I32, M, R),
                           make_2d(hv_ref.data(), RAD_F32, M, R), make_3d(hp_ref.data(), RAD_F32, M, R, 2) };
        RadArgs ra { rt, 4, p, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "row_topk", ra) && (hi_ref[0] == voff + 7) && (hi_ref[1] == voff + 41);
        if (g_dry_run) {
            report("row_topk(f32+ties+pairs)[dry]", "row_topk", ok, 0.0, 0.0);
        } else {
            DevBuf dx(M * N * 4), di(M * R * 4), dv(M * R * 4), dp(M * 2 * R * 4);
            ok = ok && dx.upload(hx.data());
            RadTensor bt[] = { make_2d(dx.ptr, RAD_F32, M, N), make_2d(di.ptr, RAD_I32, M, R),
                               make_2d(dv.ptr, RAD_F32, M, R), make_3d(dp.ptr, RAD_F32, M, R, 2) };
            RadArgs ba { bt, 4, p, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_row_topk", ba, s) &&
                 di.download(hi_bw.data()) && dv.download(hv_bw.data()) && dp.download(hp_bw.data());
            const bool eq = (hi_ref == hi_bw) && (hv_ref == hv_bw) && (hp_ref == hp_bw);
            report("row_topk(f32+ties+pairs)", "row_topk", ok && eq, eq ? 0.0 : 1.0, 0.0);
        }
    }

    /* B2. row_topk large N=2048 R=32 -> genuinely exercises 2-level radix path + +-0.0 tie! */
    {
        const int64_t M = 2, N = 2048, R = 32, voff = 0;
        std::vector<float> hx(M * N);
        for (int64_t i = 0; i < M * N; ++i)
            hx[static_cast<size_t>(i)] = (rand_f32(1.0f) + rand_f32(1.0f) + rand_f32(1.0f)) * 2.0f;
        hx[0 * N + 11] = 15.0f; hx[0 * N + 1900] = 15.0f;
        hx[1 * N + 5]  = -0.0f; hx[1 * N + 9] = +0.0f;
        std::vector<int32_t>  hi_ref(M * R), hi_bw(M * R);
        std::vector<float>    hv_ref(M * R), hv_bw(M * R);
        std::vector<uint32_t> hp_ref(M * 2 * R), hp_bw(M * 2 * R);
        RadParam p[] = { P_I("M", M), P_I("N", N), P_I("R", R), P_I("vocab_off", voff), P_S("dtype", "f32") };
        RadTensor rt[] = { make_2d(hx.data(), RAD_F32, M, N), make_2d(hi_ref.data(), RAD_I32, M, R),
                           make_2d(hv_ref.data(), RAD_F32, M, R), make_3d(hp_ref.data(), RAD_F32, M, R, 2) };
        RadArgs ra { rt, 4, p, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "row_topk", ra);
        if (g_dry_run) {
            report("row_topk(radix,N=2048,R=32)[dry]", "row_topk", ok, 0.0, 0.0);
        } else {
            DevBuf dx(M * N * 4), di(M * R * 4), dv(M * R * 4), dp(M * 2 * R * 4);
            ok = ok && dx.upload(hx.data());
            RadTensor bt[] = { make_2d(dx.ptr, RAD_F32, M, N), make_2d(di.ptr, RAD_I32, M, R),
                               make_2d(dv.ptr, RAD_F32, M, R), make_3d(dp.ptr, RAD_F32, M, R, 2) };
            RadArgs ba { bt, 4, p, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_row_topk", ba, s) &&
                 di.download(hi_bw.data()) && dv.download(hv_bw.data()) && dp.download(hp_bw.data());
            const bool eq = (hi_ref == hi_bw) && (hv_ref == hv_bw) && (hp_ref == hp_bw);
            report("row_topk(radix,N=2048,R=32)", "row_topk", ok && eq, eq ? 0.0 : 1.0, 0.0);
        }
    }

    /* B3-B5: preserve global g_rng across new tests so downstream test seeds stay deterministic. */
    {
        const uint32_t saved_rng_b35 = g_rng;
        g_rng = 0x5A17C0DEu;

    /* B3. row_topk 2-stage multi-CTA BF16 (N=16384, R=8) with ties, single-lane clustering,
     * NaNs, -INF, vocab_off, and pairs bit-exactness. */
    {
        const int64_t M = 3, N = 16384, R = 8, voff = 4096;
        std::vector<uint16_t> hx(M * N);
        for (int64_t i = 0; i < M * N; ++i)
            hx[static_cast<size_t>(i)] = rad_f32_to_bf16(rand_f32(4.0f));
        /* Row 0: col 0 finite + exact cross-chunk ties + NaN + -INF */
        hx[0 * N + 0]     = rad_f32_to_bf16(1.0f);
        hx[0 * N + 17]    = rad_f32_to_bf16(9.5f);
        hx[0 * N + 8199]  = rad_f32_to_bf16(9.5f);
        hx[0 * N + 16380] = rad_f32_to_bf16(9.5f);
        hx[0 * N + 500]   = 0x7FC0u; /* BF16 NaN -> excluded */
        hx[0 * N + 1234]  = 0xFF80u; /* BF16 -INF */
        /* Row 1: all top-8 clustered inside lane 0's single uint4 load of chunk 0 (cols 0..7)! */
        for (int64_t k = 0; k < 8; ++k)
            hx[1 * N + k] = rad_f32_to_bf16(20.0f - static_cast<float>(k) * 0.25f);
        /* Row 2: fewer than R non-NaN elements (checked directly against exact expected output
         * because libref topk_next does not skip NaN at col 0). */
        for (int64_t j = 0; j < N; ++j) hx[2 * N + j] = 0x7FC0u;
        hx[2 * N + 42]   = rad_f32_to_bf16(-3.0f);
        hx[2 * N + 9001] = 0xFF80u; /* BF16 -INF */
        std::vector<int32_t>  hi_ref(M * R), hi_bw(M * R);
        std::vector<float>    hv_ref(M * R), hv_bw(M * R);
        std::vector<uint32_t> hp_ref(M * 2 * R), hp_bw(M * 2 * R);
        /* Run libref on rows 0..1 (finite col 0), and check row 2 directly against exact expected. */
        RadParam p2[] = { P_I("M", 2), P_I("N", N), P_I("R", R), P_I("vocab_off", voff), P_S("dtype", "bf16") };
        RadTensor rt2[] = { make_2d(hx.data(), RAD_BF16, 2, N), make_2d(hi_ref.data(), RAD_I32, 2, R),
                            make_2d(hv_ref.data(), RAD_F32, 2, R), make_3d(hp_ref.data(), RAD_F32, 2, R, 2) };
        RadArgs ra2 { rt2, 4, p2, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "row_topk", ra2);
        RadParam p[] = { P_I("M", M), P_I("N", N), P_I("R", R), P_I("vocab_off", voff), P_S("dtype", "bf16") };
        RadTensor rt[] = { make_2d(hx.data(), RAD_BF16, M, N), make_2d(hi_ref.data(), RAD_I32, M, R),
                           make_2d(hv_ref.data(), RAD_F32, M, R), make_3d(hp_ref.data(), RAD_F32, M, R, 2) };
        RadArgs ra { rt, 4, p, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
        const RadKernelInfo* ktk = bw.find_kernel("bw_row_topk");
        const int64_t sc_b = (ktk && ktk->scratch) ? ktk->scratch(&ra) : 0;
        if (g_dry_run) {
            report("row_topk(2stage_bf16,N=16384,R=8)[dry]", "row_topk", ok && (ktk != nullptr), 0.0, 0.0);
        } else {
            DevBuf dx(M * N * 2), di(M * R * 4), dv(M * R * 4), dp(M * 2 * R * 4),
                   dsc(static_cast<size_t>(sc_b > 0 ? sc_b : 64));
            ok = ok && (sc_b > 0) && dx.upload(hx.data());
            RadTensor bt[] = { make_2d(dx.ptr, RAD_BF16, M, N), make_2d(di.ptr, RAD_I32, M, R),
                               make_2d(dv.ptr, RAD_F32, M, R), make_3d(dp.ptr, RAD_F32, M, R, 2) };
            RadArgs ba { bt, 4, p, 5, dsc.ptr, sc_b, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_row_topk", ba, s) &&
                 di.download(hi_bw.data()) && dv.download(hv_bw.data()) && dp.download(hp_bw.data());
            /* Populate exact expected row 2 into *_ref so one uniform bit-exact check covers all 3 rows! */
            const int32_t exp_i[8] = { static_cast<int32_t>(voff + 42), static_cast<int32_t>(voff + 9001),
                                       -1, -1, -1, -1, -1, -1 };
            const float   exp_v[8] = { -3.0f, -INFINITY, -INFINITY, -INFINITY,
                                       -INFINITY, -INFINITY, -INFINITY, -INFINITY };
            for (int64_t r = 0; r < R; ++r) {
                hi_ref[2 * R + r] = exp_i[r];
                hv_ref[2 * R + r] = exp_v[r];
                uint32_t id_bits = 0, val_bits = 0;
                std::memcpy(&id_bits, &exp_i[r], 4);
                std::memcpy(&val_bits, &exp_v[r], 4);
                hp_ref[(2 * R + r) * 2 + 0] = id_bits;
                hp_ref[(2 * R + r) * 2 + 1] = val_bits;
            }
            const bool eq = (hi_ref == hi_bw) &&
                            (std::memcmp(hv_ref.data(), hv_bw.data(), hv_ref.size() * 4) == 0) &&
                            (hp_ref == hp_bw);
            report("row_topk(2stage_bf16,N=16384,R=8)", "row_topk", ok && eq, eq ? 0.0 : 1.0, 0.0);
        }
    }

    /* B4. row_topk 2-stage multi-CTA F32 (M=1, odd N=16387 tail, R=16, -0.0f/+0.0f bit-exactness) */
    {
        const int64_t M = 1, N = 16387, R = 16, voff = 0;
        std::vector<float> hx(M * N, -10.0f);
        for (int64_t i = 0; i < N; ++i) hx[static_cast<size_t>(i)] = -5.0f - std::fabs(rand_f32(3.0f));
        hx[5]     = -0.0f;
        hx[9]     = +0.0f;
        hx[16385] = +0.0f; /* in scalar tail past v1<<2! */
        hx[16386] = 1.25f; /* last element in scalar tail! */
        std::vector<int32_t>  hi_ref(M * R), hi_bw(M * R);
        std::vector<float>    hv_ref(M * R), hv_bw(M * R);
        std::vector<uint32_t> hp_ref(M * 2 * R), hp_bw(M * 2 * R);
        RadParam p[] = { P_I("M", M), P_I("N", N), P_I("R", R), P_I("vocab_off", voff), P_S("dtype", "f32") };
        RadTensor rt[] = { make_2d(hx.data(), RAD_F32, M, N), make_2d(hi_ref.data(), RAD_I32, M, R),
                           make_2d(hv_ref.data(), RAD_F32, M, R), make_3d(hp_ref.data(), RAD_F32, M, R, 2) };
        RadArgs ra { rt, 4, p, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "row_topk", ra);
        const RadKernelInfo* ktk = bw.find_kernel("bw_row_topk");
        const int64_t sc_b = (ktk && ktk->scratch) ? ktk->scratch(&ra) : 0;
        if (g_dry_run) {
            report("row_topk(2stage_f32,N=16387,R=16)[dry]", "row_topk", ok && (ktk != nullptr), 0.0, 0.0);
        } else {
            DevBuf dx(M * N * 4), di(M * R * 4), dv(M * R * 4), dp(M * 2 * R * 4),
                   dsc(static_cast<size_t>(sc_b > 0 ? sc_b : 64));
            ok = ok && (sc_b > 0) && dx.upload(hx.data());
            RadTensor bt[] = { make_2d(dx.ptr, RAD_F32, M, N), make_2d(di.ptr, RAD_I32, M, R),
                               make_2d(dv.ptr, RAD_F32, M, R), make_3d(dp.ptr, RAD_F32, M, R, 2) };
            RadArgs ba { bt, 4, p, 5, dsc.ptr, sc_b, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_row_topk", ba, s) &&
                 di.download(hi_bw.data()) && dv.download(hv_bw.data()) && dp.download(hp_bw.data());
            const bool eq = (hi_ref == hi_bw) &&
                            (std::memcmp(hv_ref.data(), hv_bw.data(), hv_ref.size() * 4) == 0) &&
                            (hp_ref == hp_bw);
            report("row_topk(2stage_f32,N=16387,R=16)", "row_topk", ok && eq, eq ? 0.0 : 1.0, 0.0);
        }
    }

    /* B5. row_topk 2-stage BF16 PT=32 (M=4 padded 16B row stride x_ld=16392 for odd N=16389 tail,
     * R=24, +INF, and real regime-breakpoint M=5->4 scratch monotonicity at N=65536 + f16==0)! */
    {
        const int64_t M = 4, N = 16389, x_ld = (N + 7) & ~7LL, R = 24, voff = 0;
        /* Poison trailing stride padding [N..x_ld) with +INF to catch any hypothetical OOB read! */
        std::vector<uint16_t> hx(M * x_ld, 0x7F80u);
        for (int64_t m = 0; m < M; ++m)
            for (int64_t j = 0; j < N; ++j)
                hx[static_cast<size_t>(m * x_ld + j)] = rad_f32_to_bf16(rand_f32(3.0f));
        hx[0 * x_ld + 16388] = 0x7F80u; /* +INF in odd BF16 scalar tail! */
        hx[1 * x_ld + 0]     = 0x7F80u;
        hx[1 * x_ld + 8192]  = 0x7F80u; /* +INF tie across chunks */
        std::vector<int32_t>  hi_ref(M * R), hi_bw(M * R);
        std::vector<float>    hv_ref(M * R), hv_bw(M * R);
        std::vector<uint32_t> hp_ref(M * 2 * R), hp_bw(M * 2 * R);
        RadParam p[] = { P_I("M", M), P_I("N", N), P_I("R", R), P_I("vocab_off", voff), P_S("dtype", "bf16") };
        RadTensor tx_ref = make_2d(hx.data(), RAD_BF16, M, N); tx_ref.stride[0] = x_ld;
        RadTensor rt[] = { tx_ref, make_2d(hi_ref.data(), RAD_I32, M, R),
                           make_2d(hv_ref.data(), RAD_F32, M, R), make_3d(hp_ref.data(), RAD_F32, M, R, 2) };
        RadArgs ra { rt, 4, p, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "row_topk", ra);
        /* Verify n_t==0 scratch monotonicity across M=5->4 regime boundary at N=65536 (nch=128 vs 256)
         * AND dtype="f16" returns 0! */
        RadParam p_plan5[] = { P_I("M", 5), P_I("N", 65536), P_I("R", R), P_I("vocab_off", voff), P_S("dtype", "bf16") };
        RadArgs ra_plan5 { nullptr, 0, p_plan5, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
        RadParam p_plan4[] = { P_I("M", 4), P_I("N", 65536), P_I("R", R), P_I("vocab_off", voff), P_S("dtype", "bf16") };
        RadArgs ra_plan4 { nullptr, 0, p_plan4, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
        RadParam p_f16[]   = { P_I("M", 4), P_I("N", 65536), P_I("R", R), P_I("vocab_off", voff), P_S("dtype", "f16") };
        RadArgs ra_f16 { nullptr, 0, p_f16, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
        const RadKernelInfo* ktk = bw.find_kernel("bw_row_topk");
        const int64_t sc_run   = (ktk && ktk->scratch) ? ktk->scratch(&ra) : 0;
        const int64_t sc_plan5 = (ktk && ktk->scratch) ? ktk->scratch(&ra_plan5) : 0;
        const int64_t sc_plan4 = (ktk && ktk->scratch) ? ktk->scratch(&ra_plan4) : 0;
        const int64_t sc_f16   = (ktk && ktk->scratch) ? ktk->scratch(&ra_f16) : 0;
        if (g_dry_run) {
            report("row_topk(2stage_bf16,N=16389,R=24,PT32)[dry]", "row_topk", ok && (ktk != nullptr), 0.0, 0.0);
        } else {
            DevBuf dx(M * x_ld * 2), di(M * R * 4), dv(M * R * 4), dp(M * 2 * R * 4),
                   dsc(static_cast<size_t>(sc_run > 0 ? sc_run : 64));
            ok = ok && (sc_run > 0) && (sc_plan5 >= sc_plan4) && (sc_plan4 == 4 * 256 * R * 8) && (sc_f16 == 0) &&
                 dx.upload(hx.data());
            RadTensor tx_bw = make_2d(dx.ptr, RAD_BF16, M, N); tx_bw.stride[0] = x_ld;
            RadTensor bt[] = { tx_bw, make_2d(di.ptr, RAD_I32, M, R),
                               make_2d(dv.ptr, RAD_F32, M, R), make_3d(dp.ptr, RAD_F32, M, R, 2) };
            RadArgs ba { bt, 4, p, 5, dsc.ptr, sc_run, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_row_topk", ba, s) &&
                 di.download(hi_bw.data()) && dv.download(hv_bw.data()) && dp.download(hp_bw.data());
            const bool eq = (hi_ref == hi_bw) &&
                            (std::memcmp(hv_ref.data(), hv_bw.data(), hv_ref.size() * 4) == 0) &&
                            (hp_ref == hp_bw);
            report("row_topk(2stage_bf16,N=16389,R=24,PT32)", "row_topk", ok && eq, eq ? 0.0 : 1.0, 0.0);
        }
    }
        g_rng = saved_rng_b35;
    }

    /* C. row_topk_merge (W=4 ranks + holes) */
    {
        const int64_t M = 3, R = 6, W = 4;
        std::vector<uint32_t> hg(M * W * R * 2);
        for (int64_t m = 0; m < M; ++m)
            for (int64_t r = 0; r < W; ++r)
                for (int64_t k = 0; k < R; ++k) {
                    const size_t base = static_cast<size_t>(((m * W + r) * R + k) * 2);
                    const bool hole = (r == W - 1 && k >= R - 2);
                    hg[base + 0] = hole ? 0xffffffffu : static_cast<uint32_t>(r * 100 + k);
                    const float fv = hole ? -std::numeric_limits<float>::infinity() : rand_f32(6.0f);
                    hg[base + 1] = static_cast<uint32_t>(f32_as_i32(fv));
                }
        std::vector<int32_t> hi_ref(M * R), hi_bw(M * R);
        std::vector<float>   hv_ref(M * R), hv_bw(M * R);
        RadParam p[] = { P_I("M", M), P_I("R", R), P_I("world_size", W), P_S("dtype", "f32") };
        RadTensor rt[] = { make_3d(hg.data(), RAD_F32, M, W * R, 2),
                           make_2d(hi_ref.data(), RAD_I32, M, R), make_2d(hv_ref.data(), RAD_F32, M, R) };
        RadArgs ra { rt, 3, p, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "row_topk_merge", ra);
        if (g_dry_run) {
            report("row_topk_merge(W=4+holes)[dry]", "row_topk_merge", ok, 0.0, 0.0);
        } else {
            DevBuf dg(hg.size() * 4), di(M * R * 4), dv(M * R * 4);
            ok = ok && dg.upload(hg.data());
            RadTensor bt[] = { make_3d(dg.ptr, RAD_F32, M, W * R, 2),
                               make_2d(di.ptr, RAD_I32, M, R), make_2d(dv.ptr, RAD_F32, M, R) };
            RadArgs ba { bt, 3, p, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_row_topk_merge", ba, s) &&
                 di.download(hi_bw.data()) && dv.download(hv_bw.data());
            const bool eq = (hi_ref == hi_bw) && (hv_ref == hv_bw);
            report("row_topk_merge(W=4+holes)", "row_topk_merge", ok && eq, eq ? 0.0 : 1.0, 0.0);
        }
    }

    /* D. logit_rerank (BF16 head vs ref AND INT8 lm_row head vs f64 oracle) */
    {
        const int64_t M = 4, R = 8, V = 64, E = 256, voff = 500;
        std::vector<uint16_t> hx(M * E), hw_bf(V * E);
        for (auto& v : hx)    v = rad_f32_to_bf16(rand_f32(1.0f));
        for (auto& v : hw_bf) v = rad_f32_to_bf16(rand_f32(0.5f));
        std::vector<int32_t> hidx_in(M * R);
        for (int64_t m = 0; m < M; ++m)
            for (int64_t c = 0; c < R; ++c)
                hidx_in[m * R + c] = static_cast<int32_t>(voff + ((m * 7 + c * 5) % V));

        /* BF16 head */
        {
            std::vector<int32_t> hi_ref(M * R), hi_bw(M * R);
            std::vector<float>   hv_ref(M * R), hv_bw(M * R);
            std::vector<uint32_t> hp_ref(M * 2 * R), hp_bw(M * 2 * R);
            RadParam p[] = { P_I("M", M), P_I("R", R), P_I("n_vocab", V), P_I("n_embd", E),
                             P_I("vocab_off", voff), P_S("dtype", "bf16") };
            RadTensor rt[] = { make_2d(hx.data(), RAD_BF16, M, E), make_2d(hw_bf.data(), RAD_BF16, V, E),
                               make_2d(hidx_in.data(), RAD_I32, M, R), make_2d(hi_ref.data(), RAD_I32, M, R),
                               make_2d(hv_ref.data(), RAD_F32, M, R), make_3d(hp_ref.data(), RAD_F32, M, R, 2) };
            RadArgs ra { rt, 6, p, 6, nullptr, 0, nullptr, 0, 1, -1, 0 };
            bool ok = launch_ref_ok(ref, "logit_rerank", ra);
            if (g_dry_run) {
                report("logit_rerank(bf16+pairs+inplace)[dry]", "logit_rerank", ok, 0.0, 1e-4);
            } else {
                DevBuf dx(M * E * 2), dw(V * E * 2), di_in(M * R * 4), dv(M * R * 4), dp(M * 2 * R * 4);
                ok = ok && dx.upload(hx.data()) && dw.upload(hw_bf.data()) && di_in.upload(hidx_in.data());
                /* Exercise in-place idx_out == idx_in aliasing (P1-3)! */
                RadTensor bt[] = { make_2d(dx.ptr, RAD_BF16, M, E), make_2d(dw.ptr, RAD_BF16, V, E),
                                   make_2d(di_in.ptr, RAD_I32, M, R), make_2d(di_in.ptr, RAD_I32, M, R),
                                   make_2d(dv.ptr, RAD_F32, M, R), make_3d(dp.ptr, RAD_F32, M, R, 2) };
                RadArgs ba { bt, 6, p, 6, nullptr, 0, nullptr, 0, 1, -1, 0 };
                ok = ok && launch_bw_ok(bw, "bw_logit_rerank_bf16", ba, s) &&
                     di_in.download(hi_bw.data()) && dv.download(hv_bw.data()) && dp.download(hp_bw.data());
                const double err = f32_rel_check(hv_ref, hv_bw, 1e-4, 1e-4);
                const bool eq = (hi_ref == hi_bw) && (err <= 1.0);
                report("logit_rerank(bf16+pairs+inplace)", "logit_rerank", ok && eq, err, 1.0);
            }
        }

        /* INT8 lm_row head */
        {
            const RadKernelInfo* k_ri8 = bw.find_kernel("bw_logit_rerank_i8");
            const int64_t ngrp = E / 128;
            std::vector<int8_t> hw(static_cast<size_t>(V * E));
            for (auto& v : hw) v = static_cast<int8_t>((int)(rand_u32() % 201u) - 100);
            std::vector<uint16_t> hws(static_cast<size_t>(V * ngrp));
            for (auto& v : hws) v = rad_f32_to_bf16(0.01f + std::fabs(rand_f32(0.03f)));
            RadEncoding enc {};
            std::strncpy(enc.scheme, "affine", RAD_ENC_STR - 1);
            enc.n_planes = 2;
            std::strncpy(enc.plane[0].role, "codes", RAD_ENC_STR - 1);
            enc.plane[0].kind = RAD_PLANE_TILED; enc.plane[0].dtype = RAD_I8;
            enc.plane[0].block[0] = 1; enc.plane[0].block[1] = 1;
            std::strncpy(enc.plane[1].role, "scale", RAD_ENC_STR - 1);
            enc.plane[1].kind = RAD_PLANE_TILED; enc.plane[1].dtype = RAD_BF16;
            enc.plane[1].block[0] = 1; enc.plane[1].block[1] = 128;

            RadParam p[] = { P_I("M", M), P_I("R", R), P_I("n_vocab", V), P_I("n_embd", E),
                             P_I("vocab_off", voff), P_S("dtype", "bf16") };
            const int sel[2] = { 0, 1 };
            RadTensor raw[2] = { make_2d(hw.data(), RAD_I8, V, E), make_2d(hws.data(), RAD_BF16, V, ngrp) };
            RadLayout Llm {};
            bool ok = k_ri8 && k_ri8->layout && k_ri8->relayout &&
                      k_ri8->layout(p, 6, 1, &enc, sel, raw, 2, &Llm) == RAD_OK && Llm.bytes > 0;
            std::vector<uint8_t> dev_w(ok ? static_cast<size_t>(Llm.bytes) : 0);
            ok = ok && k_ri8->relayout(p, 6, 1, &enc, sel, raw, 2, dev_w.data(), Llm.bytes) == RAD_OK;

            std::vector<int32_t> hi_ref(static_cast<size_t>(M * R)), hi_bw(static_cast<size_t>(M * R));
            std::vector<float>   hv_ref(static_cast<size_t>(M * R)), hv_bw(static_cast<size_t>(M * R));
            for (int64_t m = 0; m < M; ++m) {
                std::vector<std::pair<float, int32_t>> cand;
                for (int64_t c = 0; c < R; ++c) {
                    const int32_t gid = hidx_in[static_cast<size_t>(m * R + c)];
                    const int32_t lid = gid - static_cast<int32_t>(voff);
                    double acc = 0.0;
                    for (int64_t gi = 0; gi < ngrp; ++gi) {
                        double d = 0.0;
                        for (int64_t k = gi * 128; k < (gi + 1) * 128; ++k)
                            d += double(rad_bf16_to_f32(hx[static_cast<size_t>(m * E + k)])) *
                                 double(hw[static_cast<size_t>(lid * E + k)]);
                        acc += d * double(rad_bf16_to_f32(hws[static_cast<size_t>(lid * ngrp + gi)]));
                    }
                    cand.push_back({ static_cast<float>(acc), gid });
                }
                std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) {
                    return a.first > b.first || (a.first == b.first && a.second < b.second);
                });
                for (int64_t c = 0; c < R; ++c) {
                    hi_ref[static_cast<size_t>(m * R + c)] = cand[static_cast<size_t>(c)].second;
                    hv_ref[static_cast<size_t>(m * R + c)] = cand[static_cast<size_t>(c)].first;
                }
            }
            if (g_dry_run) {
                report("logit_rerank(i8_lm_row)[dry]", "logit_rerank", ok, 0.0, 1e-4);
            } else {
                DevBuf dx(M * E * 2), dw(dev_w.size()), di_in(M * R * 4), di(M * R * 4), dv(M * R * 4);
                ok = ok && dx.upload(hx.data()) && dw.upload(dev_w.data()) && di_in.upload(hidx_in.data());
                RadTensor bt[] = { make_2d(dx.ptr, RAD_BF16, M, E),
                                   make_2d(dw.ptr, Llm.dtype, V, bw_iqr::lm_row_bytes(E)),
                                   make_2d(di_in.ptr, RAD_I32, M, R), make_2d(di.ptr, RAD_I32, M, R),
                                   make_2d(dv.ptr, RAD_F32, M, R) };
                RadArgs ba { bt, 5, p, 6, nullptr, 0, nullptr, 0, 1, -1, 0 };
                ok = ok && launch_bw_ok(bw, "bw_logit_rerank_i8", ba, s) &&
                     di.download(hi_bw.data()) && dv.download(hv_bw.data());
                const double err = f32_rel_check(hv_ref, hv_bw, 1e-4, 1e-4);
                const bool eq = (hi_ref == hi_bw) && (err <= 1.0);
                report("logit_rerank(i8_lm_row)", "logit_rerank", ok && eq, err, 1.0);
            }
        }
    }

    /* E. dflash_select (low-rank trilinear greedy lattice walk, with hp present) */
    {
        const int64_t M = 2, steps = 4, K = 6, R = 8, V = 64;
        std::vector<int32_t> hcand(M * steps * K);
        for (auto& v : hcand) v = static_cast<int32_t>(rand_u32() % static_cast<uint32_t>(V));
        std::vector<float> hunary(M * steps * K);
        for (auto& v : hunary) v = rand_f32(3.0f);
        std::vector<uint16_t> hhp(M * steps * R), hpred(V * R), hsucc(V * R);
        for (auto& v : hhp)   v = rad_f32_to_bf16(rand_f32(1.0f));
        for (auto& v : hpred) v = rad_f32_to_bf16(rand_f32(0.5f));
        for (auto& v : hsucc) v = rad_f32_to_bf16(rand_f32(0.5f));
        std::vector<int32_t> hanch = { 5, 19 };
        std::vector<int32_t> htok_ref(M * steps, -1), htok_bw(M * steps, -1);

        RadParam p[] = { P_I("M", M), P_I("steps", steps), P_I("top_k", K), P_I("rank", R),
                         P_I("n_vocab", V), P_I("anchor_stride", 1), P_S("dtype", "bf16") };
        RadTensor rt[] = { make_3d(hcand.data(), RAD_I32, M, steps, K),
                           make_3d(hunary.data(), RAD_F32, M, steps, K),
                           make_3d(hhp.data(), RAD_BF16, M, steps, R),
                           make_1d(hanch.data(), RAD_I32, M),
                           make_2d(hpred.data(), RAD_BF16, V, R),
                           make_2d(hsucc.data(), RAD_BF16, V, R),
                           make_2d(htok_ref.data(), RAD_I32, M, steps) };
        RadArgs ra { rt, 7, p, 7, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "dflash_select", ra) && (htok_ref[0] >= 0);
        if (g_dry_run) {
            report("dflash_select(trilinear)[dry]", "dflash_select", ok, 0.0, 0.0);
        } else {
            DevBuf dcand(hcand.size() * 4), dun(hunary.size() * 4), dhp(hhp.size() * 2),
                   danch(hanch.size() * 4), dpred(hpred.size() * 2), dsucc(hsucc.size() * 2), dtok(htok_bw.size() * 4);
            ok = ok && dcand.upload(hcand.data()) && dun.upload(hunary.data()) && dhp.upload(hhp.data()) &&
                 danch.upload(hanch.data()) && dpred.upload(hpred.data()) && dsucc.upload(hsucc.data());
            RadTensor bt[] = { make_3d(dcand.ptr, RAD_I32, M, steps, K),
                               make_3d(dun.ptr, RAD_F32, M, steps, K),
                               make_3d(dhp.ptr, RAD_BF16, M, steps, R),
                               make_1d(danch.ptr, RAD_I32, M),
                               make_2d(dpred.ptr, RAD_BF16, V, R),
                               make_2d(dsucc.ptr, RAD_BF16, V, R),
                               make_2d(dtok.ptr, RAD_I32, M, steps) };
            RadArgs ba { bt, 7, p, 7, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_dflash_select", ba, s) && dtok.download(htok_bw.data());
            const bool eq = (htok_ref == htok_bw);
            report("dflash_select(trilinear)", "dflash_select", ok && eq, eq ? 0.0 : 1.0, 0.0);
        }
    }
}

/* ================================================================== 8. HATS / CAST v3+ */

void test_hc_ops(const LoadedPlugin& bw, const LoadedPlugin& ref, cudaStream_t s) {
    RadTensor empty {};

    /* 8a. hc_project (P0-5 fixed: ph=2, bitcast int32 header words, in-bounds hon, non-no-op assertion!) */
    {
        const int64_t M = 4, N = 128, HC = 2, CS = 2;
        const int64_t cstride = ((16 + 2 * N + 15) & ~15ll);
        std::vector<uint16_t> hh_orig(M * HC * N);
        for (auto& v : hh_orig) v = rad_f32_to_bf16(rand_f32(1.0f));
        std::vector<uint16_t> hh_ref = hh_orig, hh_bw = hh_orig;
        std::vector<float> hv(N);
        for (auto& v : hv) v = rand_f32(0.15f);
        /* Row 0: ph=2 slot 0 (tau=-10 -> passes -> probe sets cact=1 & projects h!)
         * Row 1: cond_on=0, on=-1 (unconditional additive steering!)
         * Row 2: off (on=0, cond_on=0)
         * Row 3: ph=2 slot 1 (tau=+10 -> fails -> probe sets cact=0 & skips projection!) */
        std::vector<int32_t> hon  = { 1, -1, 0, 1 };
        std::vector<int32_t> hcon = { (0 << 16) | (0 << 8) | 2, 0, 0, (1 << 16) | (1 << 8) | 2 };
        std::vector<float> hctbl(CS * cstride, 0.0f);
        for (int sl = 0; sl < CS; ++sl) {
            float* e = &hctbl[sl * cstride];
            e[0] = i32_as_f32(3);                  /* clayer == layer_idx (3) */
            e[1] = (sl == 0) ? -10.0f : 10.0f;     /* tau: slot 0 passes, slot 1 fails */
            e[2] = i32_as_f32(0);                  /* invert = 0 */
            e[3] = i32_as_f32(1);                  /* has_mu = 1 */
            for (int i = 0; i < 2 * N; ++i) e[16 + i] = rand_f32(0.1f);
        }
        std::vector<float> hcst_orig(2 * 256 * CS, 0.0f);
        std::vector<float> hcst_ref = hcst_orig, hcst_bw = hcst_orig;
        RadParam p[] = { P_I("M", M), P_I("n", N), P_I("hc", HC), P_F("scale", 0.5),
                         P_I("layer_idx", 3), P_I("cond_slots", CS), P_S("dtype", "bf16") };
        RadTensor rt[] = { make_2d(hh_ref.data(), RAD_BF16, M, HC * N), make_1d(hv.data(), RAD_F32, N),
                           make_1d(hon.data(), RAD_I32, M), make_1d(hcon.data(), RAD_I32, M),
                           make_1d(hctbl.data(), RAD_F32, CS * cstride), make_1d(hcst_ref.data(), RAD_F32, 2 * 256 * CS) };
        RadArgs ra { rt, 6, p, 7, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "hc_project", ra);
        /* Strictly assert non-no-op: h and cond_state MUST have changed! */
        const bool non_noop_ref = (hh_ref != hh_orig) && (hcst_ref != hcst_orig);
        ok = ok && non_noop_ref;
        if (g_dry_run) {
            report("hc_project(cond_probe+active)[dry]", "hc_project", ok, 0.0, 1.0);
        } else {
            DevBuf dh(hh_bw.size() * 2), dv(N * 4), don(M * 4), dcon(M * 4), dctbl(hctbl.size() * 4), dcst(hcst_bw.size() * 4);
            ok = ok && dh.upload(hh_bw.data()) && dv.upload(hv.data()) && don.upload(hon.data()) &&
                 dcon.upload(hcon.data()) && dctbl.upload(hctbl.data()) && dcst.upload(hcst_bw.data());
            RadTensor bt[] = { make_2d(dh.ptr, RAD_BF16, M, HC * N), make_1d(dv.ptr, RAD_F32, N),
                               make_1d(don.ptr, RAD_I32, M), make_1d(dcon.ptr, RAD_I32, M),
                               make_1d(dctbl.ptr, RAD_F32, CS * cstride), make_1d(dcst.ptr, RAD_F32, 2 * 256 * CS) };
            RadArgs ba { bt, 6, p, 7, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_hc_project", ba, s) && dh.download(hh_bw.data()) && dcst.download(hcst_bw.data());
            const bool non_noop_bw = (hh_bw != hh_orig) && (hcst_bw != hcst_orig);
            const double worst = std::max(bf16_ulp_check(hh_ref, hh_bw, 2.0, 1e-4),
                                          f32_rel_check(hcst_ref, hcst_bw, 1e-3, 1e-4));
            report("hc_project(cond_probe+active)", "hc_project", ok && non_noop_bw && worst <= 1.0, worst, 1.0);
        }
    }

    /* 8a2. hc_project (Rank-2 orthogonal projection + split-layer dual-probe condition_layer2 OR-latching) */
    {
        const int64_t M = 2, N = 128, HC = 2, CS = 1;
        const int64_t cstride = ((16 + 2 * N + 15) & ~15ll);
        const int64_t p2_off  = CS * cstride + 512ll * CS;
        const int64_t tbl_nel = p2_off + 2 * N;
        std::vector<uint16_t> hh_orig(M * HC * N);
        for (auto& v : hh_orig) v = rad_f32_to_bf16(rand_f32(1.0f));
        std::vector<uint16_t> hh_ref = hh_orig, hh_bw = hh_orig;
        /* Per-stream bank layout (HC=2): RadTensor v declares shape [HC * N] (per_stream=true),
         * pointing into a contiguous 2*HC*N bank holding distinct orthogonal pairs per stream:
         * [dir1_s0, dir1_s1, dir2_s0, dir2_s1] with dir2_off = HC * N (exact rad_block_hc.h contract). */
        std::vector<float> hv(static_cast<size_t>(2 * HC * N), 0.0f);
        for (int64_t c = 0; c < HC; ++c) {
            double n1 = 0.0, n2 = 0.0;
            for (int64_t i = 0; i < N; ++i) {
                const float a = (i < N / 2) ? (0.1f + 0.01f * static_cast<float>((i + 3 * c) % 7)) : 0.0f;
                const float b = (i >= N / 2) ? (0.1f + 0.01f * static_cast<float>((i + 2 * c) % 5)) : 0.0f;
                hv[static_cast<size_t>(c * N + i)]        = a;
                hv[static_cast<size_t>((HC + c) * N + i)] = b;
                n1 += a * a; n2 += b * b;
            }
            const float inv1 = 1.0f / static_cast<float>(std::sqrt(n1));
            const float inv2 = 1.0f / static_cast<float>(std::sqrt(n2));
            for (int64_t i = 0; i < N; ++i) {
                hv[static_cast<size_t>(c * N + i)]        *= inv1;
                hv[static_cast<size_t>((HC + c) * N + i)] *= inv2;
            }
        }

        /* Row 0 (card 0): early probe at layer 3 fails (tau=+10), late probe at layer 5 passes (tau2=0.0) -> OR-latches!
         * Row 1 (card 1): early probe at layer 3 fails, late probe at layer 5 fails -> stays inactive! */
        std::vector<int32_t> hon  = { 1, 1 };
        std::vector<int32_t> hcon = { (0 << 16) | (0 << 8) | 2, (0 << 16) | (1 << 8) | 2 };
        std::vector<float> hctbl(static_cast<size_t>(tbl_nel), 0.0f);
        const uint64_t dir2_u = static_cast<uint64_t>(HC * N);
        const uint64_t p2_u   = static_cast<uint64_t>(p2_off);
        hctbl[0]  = i32_as_f32(3);                                        /* clayer = 3 */
        hctbl[1]  = 10.0f;                                                /* tau1 = +10 (misses on layer 3) */
        hctbl[2]  = i32_as_f32(0);                                        /* invert1 = 0 */
        hctbl[3]  = i32_as_f32(0);                                        /* has_mu1 = 0 */
        hctbl[4]  = i32_as_f32(static_cast<int32_t>(0x524B3200u | 0x3u)); /* Rank-2 + dual-probe */
        hctbl[5]  = 0.0f;                                                 /* tau2 = 0.0 (row 0 > 0, row 1 < 0) */
        hctbl[6]  = i32_as_f32(static_cast<int32_t>(dir2_u & 0xFFFFFFFFu));
        hctbl[7]  = i32_as_f32(static_cast<int32_t>(dir2_u >> 32));
        hctbl[10] = i32_as_f32(static_cast<int32_t>(p2_u & 0xFFFFFFFFu));
        hctbl[11] = i32_as_f32(static_cast<int32_t>(p2_u >> 32));
        hctbl[12] = i32_as_f32(5);                                        /* clayer2 = 5 */
        for (int64_t i = 0; i < N; ++i) {
            hctbl[16 + i] = hv[i];
            hctbl[static_cast<size_t>(p2_off + i)] = (i == 0) ? 1.0f : 0.0f;
        }
        /* Ensure row 0 has positive hbar[0] (> tau2=0) and row 1 has negative hbar[0] (< tau2=0). */
        for (int64_t c = 0; c < HC; ++c) {
            hh_orig[0 * HC * N + c * N + 0] = rad_f32_to_bf16(2.0f);
            hh_orig[1 * HC * N + c * N + 0] = rad_f32_to_bf16(-2.0f);
        }
        hh_ref = hh_orig; hh_bw = hh_orig;
        std::vector<float> hcst_ref(2 * 256 * CS, 0.0f), hcst_bw(2 * 256 * CS, 0.0f);
        RadParam p3[] = { P_I("M", M), P_I("n", N), P_I("hc", HC), P_F("scale", 0.75),
                          P_I("layer_idx", 3), P_I("cond_slots", CS), P_S("dtype", "bf16") };
        RadParam p5[] = { P_I("M", M), P_I("n", N), P_I("hc", HC), P_F("scale", 0.75),
                          P_I("layer_idx", 5), P_I("cond_slots", CS), P_S("dtype", "bf16") };
        RadTensor rt[] = { make_2d(hh_ref.data(), RAD_BF16, M, HC * N), make_1d(hv.data(), RAD_F32, HC * N),
                           make_1d(hon.data(), RAD_I32, M), make_1d(hcon.data(), RAD_I32, M),
                           make_1d(hctbl.data(), RAD_F32, CS * cstride), make_1d(hcst_ref.data(), RAD_F32, 2 * 256 * CS) };
        RadArgs ra3 { rt, 6, p3, 7, nullptr, 0, nullptr, 0, 1, -1, 0 };
        RadArgs ra5 { rt, 6, p5, 7, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "hc_project", ra3) && launch_ref_ok(ref, "hc_project", ra5);
        int32_t act0 = 0, act1 = 0;
        std::memcpy(&act0, &hcst_ref[0], 4);
        std::memcpy(&act1, &hcst_ref[1], 4);
        ok = ok && (act0 == 1) && (act1 == 0) && (hh_ref != hh_orig);
        if (g_dry_run) {
            report("hc_project(rank2+dual_probe_layer2)[dry]", "hc_project", ok, 0.0, 1.0);
        } else {
            DevBuf dh(hh_bw.size() * 2), dv(hv.size() * 4), don(M * 4), dcon(M * 4), dctbl(hctbl.size() * 4), dcst(hcst_bw.size() * 4);
            ok = ok && dh.upload(hh_bw.data()) && dv.upload(hv.data()) && don.upload(hon.data()) &&
                 dcon.upload(hcon.data()) && dctbl.upload(hctbl.data()) && dcst.upload(hcst_bw.data());
            RadTensor bt[] = { make_2d(dh.ptr, RAD_BF16, M, HC * N), make_1d(dv.ptr, RAD_F32, HC * N),
                               make_1d(don.ptr, RAD_I32, M), make_1d(dcon.ptr, RAD_I32, M),
                               make_1d(dctbl.ptr, RAD_F32, CS * cstride), make_1d(dcst.ptr, RAD_F32, 2 * 256 * CS) };
            RadArgs ba3 { bt, 6, p3, 7, nullptr, 0, nullptr, 0, 1, -1, 0 };
            RadArgs ba5 { bt, 6, p5, 7, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_hc_project", ba3, s) && launch_bw_ok(bw, "bw_hc_project", ba5, s) &&
                 dh.download(hh_bw.data()) && dcst.download(hcst_bw.data());
            const double worst = std::max(bf16_ulp_check(hh_ref, hh_bw, 2.0, 1e-4),
                                          f32_rel_check(hcst_ref, hcst_bw, 1e-3, 1e-4));
            report("hc_project(rank2+dual_probe_layer2)", "hc_project", ok && worst <= 1.0, worst, 1.0);
        }
    }

    /* 8b. hc_cast_route (P0-4 fixed: + rw for ood_whiten_mode=2, positive whitening weights, accept + abstain!) */
    {
        const int64_t M = 5, N = 64, HC = 4, R = 3, S = 16, ood_r = 2;
        const int64_t rw = HC * N;
        std::vector<uint16_t> hh(M * rw);
        for (auto& v : hh) v = rad_f32_to_bf16(rand_f32(1.0f));
        /* Make row 3 far OOD (large norm) so OOD-abstain triggers alongside accepted rows! */
        for (int64_t j = 0; j < rw; ++j) hh[3 * rw + j] = rad_f32_to_bf16(rand_f32(40.0f));
        const int64_t ood_base = (1 + R) * rw + 2 * R;
        const int64_t rtbl_sz  = ood_base + 1 + ood_r * rw + rw;  /* + rw for ood_whiten_mode=2! */
        std::vector<float> hrtbl(rtbl_sz);
        for (int64_t i = 0; i < ood_base; ++i) hrtbl[i] = rand_f32(0.5f);
        hrtbl[ood_base] = 10.0f; /* tau_ood: normal rows pass, row 3 abstains */
        for (int64_t i = ood_base + 1; i < ood_base + 1 + ood_r * rw; ++i) hrtbl[i] = rand_f32(0.1f);
        for (int64_t i = ood_base + 1 + ood_r * rw; i < rtbl_sz; ++i) hrtbl[i] = 0.5f + std::fabs(rand_f32(0.5f)); /* positive ws */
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
        bool ok = launch_ref_ok(ref, "hc_cast_route", ra) && (hseq_ref[4] == -1) && (hseq_ref[1] >= 0);
        if (g_dry_run) {
            report("hc_cast_route(ood+last_wins)[dry]", "hc_cast_route", ok, 0.0, 1e-4);
        } else {
            DevBuf dh(hh.size() * 2), drtbl(hrtbl.size() * 4), don(M * 4), dseq(S * 4), dtok(M * 4), dood(S * 4);
            ok = ok && dh.upload(hh.data()) && drtbl.upload(hrtbl.data()) && don.upload(hon.data()) &&
                 dseq.upload(hseq_bw.data()) && dtok.upload(htok_bw.data()) && dood.upload(hood_bw.data());
            RadTensor bt[] = { make_2d(dh.ptr, RAD_BF16, M, rw), make_1d(drtbl.ptr, RAD_F32, rtbl_sz),
                               make_1d(don.ptr, RAD_I32, M), make_1d(dseq.ptr, RAD_I32, S),
                               make_1d(dtok.ptr, RAD_I32, M), make_1d(dood.ptr, RAD_F32, S) };
            RadArgs ba { bt, 6, p, 12, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_hc_cast_route", ba, s) &&
                 dseq.download(hseq_bw.data()) && dtok.download(htok_bw.data()) && dood.download(hood_bw.data());
            const double ood_err = f32_rel_check(hood_ref, hood_bw, 1e-4, 1e-4);
            const bool eq = (hseq_ref == hseq_bw) && (htok_ref == htok_bw) && (ood_err <= 1.0);
            report("hc_cast_route(ood+last_wins)", "hc_cast_route", ok && eq, ood_err, 1.0);
        }
    }

    /* 8c. hc_cast_add (modes 0..4 + valid active gate cfg[9..11] + gate_tbl[0] guard + non-no-op!) */
    {
        const int64_t M = 4, N = 64, HC = 4, R = 3, E = 3, S = 16, K_gates = 3, layer_idx = 2;
        const int64_t rw = HC * N;
        std::vector<float> hdir(E * rw);
        for (auto& v : hdir) v = rand_f32(0.3f);
        /* Full rmap: R*3 base + E per-expert modes + (layer_idx+1)*E*HC per-layer target_proj floats */
        const int64_t tp_base = R * 3 + E;
        std::vector<int32_t> hrmap(tp_base + (layer_idx + 1) * E * HC, 0);
        hrmap[0] = 0; hrmap[1] = 0; hrmap[2] = 0;
        hrmap[3] = 1; hrmap[4] = 1; hrmap[5] = 1;
        hrmap[6] = 2; hrmap[7] = 2; hrmap[8] = 2;
        hrmap[R * 3 + 0] = 2; hrmap[R * 3 + 1] = 4; hrmap[R * 3 + 2] = 1;
        for (size_t i = tp_base; i < hrmap.size(); ++i) hrmap[i] = f32_as_i32(0.55f);
        std::vector<int32_t> hseq(S, 1);
        std::vector<int32_t> hon = { (0 << 8) | 4, (1 << 8) | 4, (2 << 8) | 4, (3 << 8) | 4 };
        /* gate_tbl[0] = 1 < K_gates=3, valid cfg[9]=ge=0, cfg[10]=gm=0, cfg[11]=gt=0.2 on gate 0;
         * huge poison in inactive gates 1 & 2 (must be ignored because gate_tbl[0]==1!). */
        std::vector<float> hgtbl(80 + (1 + K_gates) * N, 0.0f);
        hgtbl[0] = 1.0f;
        float* cfg0 = &hgtbl[16 + 0 * 16];
        cfg0[9]  = 0.0f;  /* ge = expert 0 (< E=3!) */
        cfg0[10] = 0.0f;  /* gm = additive */
        cfg0[11] = 0.2f;  /* gt */
        float* cfg1 = &hgtbl[16 + 1 * 16];
        cfg1[9]  = 1.0f;  /* valid expert, but gate 1 is INACTIVE (> gate_tbl[0])! */
        cfg1[10] = 0.0f;
        cfg1[11] = 0.2f;
        std::vector<float> hgu(M * K_gates, 0.0f);
        for (int r = 0; r < M; ++r) {
            hgu[r * K_gates + 0] = 0.75f;
            hgu[r * K_gates + 1] = 999.0f;
            hgu[r * K_gates + 2] = 999.0f;
        }
        double worst = 0.0;
        bool ok = true;
        for (int mode = 0; mode <= 5; ++mode) {
            std::vector<uint16_t> hh_orig(M * rw);
            for (auto& v : hh_orig) v = rad_f32_to_bf16(rand_f32(1.0f));
            std::vector<uint16_t> hh_ref = hh_orig, hh_bw = hh_orig;
            RadParam p[] = { P_I("M", M), P_I("n", N), P_I("hc", HC), P_I("n_routes", R),
                             P_I("n_experts", E), P_I("max_slots", S), P_I("post_router", 1),
                             P_I("inject_mode", mode), P_F("target_proj", 0.55), P_I("layer_idx", layer_idx),
                             P_I("n_gates", K_gates), P_S("dtype", "bf16") };
            RadTensor rt[] = { make_2d(hh_ref.data(), RAD_BF16, M, rw), make_1d(hdir.data(), RAD_F32, E * rw),
                               make_1d(hrmap.data(), RAD_I32, hrmap.size()), make_1d(hseq.data(), RAD_I32, S),
                               make_1d(hon.data(), RAD_I32, M), empty,
                               make_2d(hgu.data(), RAD_F32, M, K_gates), make_1d(hgtbl.data(), RAD_F32, hgtbl.size()) };
            RadArgs ra { rt, 8, p, 12, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_ref_ok(ref, "hc_cast_add", ra) && (hh_ref != hh_orig);
            if (!g_dry_run) {
                DevBuf dh(hh_bw.size() * 2), ddir(hdir.size() * 4), drmap(hrmap.size() * 4),
                       dseq(S * 4), don(M * 4), dgu(hgu.size() * 4), dgtbl(hgtbl.size() * 4);
                ok = ok && dh.upload(hh_bw.data()) && ddir.upload(hdir.data()) && drmap.upload(hrmap.data()) &&
                     dseq.upload(hseq.data()) && don.upload(hon.data()) && dgu.upload(hgu.data()) && dgtbl.upload(hgtbl.data());
                RadTensor bt[] = { make_2d(dh.ptr, RAD_BF16, M, rw), make_1d(ddir.ptr, RAD_F32, E * rw),
                                   make_1d(drmap.ptr, RAD_I32, hrmap.size()), make_1d(dseq.ptr, RAD_I32, S),
                                   make_1d(don.ptr, RAD_I32, M), empty,
                                   make_2d(dgu.ptr, RAD_F32, M, K_gates), make_1d(dgtbl.ptr, RAD_F32, hgtbl.size()) };
                RadArgs ba { bt, 8, p, 12, nullptr, 0, nullptr, 0, 1, -1, 0 };
                ok = ok && launch_bw_ok(bw, "bw_hc_cast_add", ba, s) && dh.download(hh_bw.data());
                worst = std::max(worst, bf16_ulp_check(hh_ref, hh_bw, 2.0, 1e-4));
            }
        }
        report("hc_cast_add(modes0..5+geodesic_cos)", "hc_cast_add", ok && worst <= 1.0, worst, 1.0);

        /* 8c-extra: Explicit geodesic_cos 5-branch test (normal, alpha<1, c0>=c*, antiparallel h=-2.5*d, zero). */
        {
            const int64_t MG = 5, NG = 64, HCG = 1, RG = 1, EG = 2, SG = 8;
            std::vector<float> gdir(EG * NG, 0.0f);
            for (int64_t j = 0; j < NG; ++j) {
                const float u = ((j & 1) ? 0.125f : -0.125f); /* ||u|| = sqrt(64 / 64) = 1.0 */
                gdir[0 * NG + j] = u;
                gdir[1 * NG + j] = 0.5f * u; /* alpha = 0.5 */
            }
            std::vector<uint16_t> gh0(MG * NG, rad_f32_to_bf16(0.0f));
            for (int64_t j = 0; j < NG; ++j) {
                gh0[0 * NG + j] = rad_f32_to_bf16(0.5f);                         /* ortho, full rotation */
                gh0[1 * NG + j] = rad_f32_to_bf16(0.5f);                         /* ortho, alpha = 0.5 */
                gh0[2 * NG + j] = rad_f32_to_bf16(3.2f * gdir[j] + 0.3f);        /* c0 > 0.6 -> identity */
                gh0[3 * NG + j] = rad_f32_to_bf16(-2.5f * gdir[j]);              /* antiparallel -> no explosion */
                gh0[4 * NG + j] = rad_f32_to_bf16(0.0f);                         /* zero vector */
            }
            std::vector<uint16_t> gh_ref = gh0, gh_bw = gh0;
            std::vector<int32_t> grmap = { 0, 1, 0 };
            std::vector<int32_t> gsr(SG, 0);
            std::vector<int32_t> gon = { (0 << 8) | 2, (0 << 8) | 3, (0 << 8) | 2, (0 << 8) | 2, (0 << 8) | 2 };
            RadParam pg[] = { P_I("M", MG), P_I("n", NG), P_I("hc", HCG), P_I("n_routes", RG),
                              P_I("n_experts", EG), P_I("max_slots", SG), P_I("post_router", 1),
                              P_I("inject_mode", 5), P_F("target_proj", 0.6), P_I("layer_idx", 0), P_S("dtype", "bf16") };
            RadTensor rtg[] = { make_2d(gh_ref.data(), RAD_BF16, MG, NG), make_1d(gdir.data(), RAD_F32, EG * NG),
                                make_1d(grmap.data(), RAD_I32, grmap.size()), make_1d(gsr.data(), RAD_I32, SG),
                                make_1d(gon.data(), RAD_I32, MG) };
            RadArgs rag { rtg, 5, pg, 11, nullptr, 0, nullptr, 0, 1, -1, 0 };
            bool gok = launch_ref_ok(ref, "hc_cast_add", rag);
            /* Verify antiparallel row 3 did NOT explode norm on ref! */
            double n3_orig = 0.0, n3_ref = 0.0;
            for (int64_t j = 0; j < NG; ++j) {
                const double a = rad_bf16_to_f32(gh0[3 * NG + j]), b = rad_bf16_to_f32(gh_ref[3 * NG + j]);
                n3_orig += a * a; n3_ref += b * b;
            }
            gok = gok && (std::fabs(std::sqrt(n3_ref) - std::sqrt(n3_orig)) < 1e-3);
            if (g_dry_run) {
                gok = gok && (bw.find_kernel("bw_hc_cast_add") != nullptr);
                report("hc_cast_add(geodesic_5branches)[dry]", "hc_cast_add", gok, 0.0, 1.0);
            } else {
                DevBuf dh(gh_bw.size() * 2), ddir(gdir.size() * 4), drm(grmap.size() * 4), dsr(SG * 4), don(MG * 4);
                gok = gok && dh.upload(gh_bw.data()) && ddir.upload(gdir.data()) && drm.upload(grmap.data()) &&
                      dsr.upload(gsr.data()) && don.upload(gon.data());
                RadTensor btg[] = { make_2d(dh.ptr, RAD_BF16, MG, NG), make_1d(ddir.ptr, RAD_F32, EG * NG),
                                    make_1d(drm.ptr, RAD_I32, grmap.size()), make_1d(dsr.ptr, RAD_I32, SG),
                                    make_1d(don.ptr, RAD_I32, MG) };
                RadArgs bag { btg, 5, pg, 11, nullptr, 0, nullptr, 0, 1, -1, 0 };
                gok = gok && launch_bw_ok(bw, "bw_hc_cast_add", bag, s) && dh.download(gh_bw.data());
                const double gerr = bf16_ulp_check(gh_ref, gh_bw, 2.0, 1e-4);
                report("hc_cast_add(geodesic_5branches)", "hc_cast_add", gok && gerr <= 1.0, gerr, 1.0);
            }
        }
    }

    /* 8d. hc_token_gate_eval (soft-ramp gp[12..15] + PID gp[0..6] genuinely active with u > 0 + OOB zero!) */
    {
        const int64_t M = 4, N = 64, HC = 2, K_gates = 2, S = 8;
        std::vector<uint16_t> hh(M * HC * N);
        /* Positive hidden activations so dot(h - mu, w_k) > thresh and BOTH gates fire! */
        for (auto& v : hh) v = rad_f32_to_bf16(0.8f + rand_f32(0.2f));
        std::vector<float> hgtbl(80 + (1 + K_gates) * N, 0.0f);
        hgtbl[0] = static_cast<float>(K_gates);
        /* Gate 0: soft-ramp (cfg[8]=pmask=2 for ph=1, cfg[12]=1.0f, tau_hi=cfg[13]=0.8f, gscale=cfg[15]=1.5f) */
        {
            float* gp = &hgtbl[16 + 0 * 16];
            gp[0] = 0.8f; gp[1] = 0.2f; gp[2] = 0.1f; gp[3] = 0.85f; gp[4] = 1.0f; gp[5] = 2.0f;
            gp[6] = 0.1f; gp[8] = 2.0f; gp[12] = 1.0f; gp[13] = 0.8f; gp[14] = 1.0f; gp[15] = 1.5f;
        }
        /* Gate 1: classic Leaky-PID (cfg[8]=pmask=2 for ph=1, cfg[12]=0.0f, thresh=cfg[6]=0.1f) */
        {
            float* gp = &hgtbl[16 + 1 * 16];
            gp[0] = 0.7f; gp[1] = 0.3f; gp[2] = 0.15f; gp[3] = 0.9f; gp[4] = 1.0f; gp[5] = 2.0f;
            gp[6] = 0.1f; gp[8] = 2.0f; gp[12] = 0.0f;
        }
        /* mu = 0 at offset 80..80+N-1; positive unit-ish w_0 and w_1 at 80+N..80+3N-1 */
        for (int k = 0; k < K_gates; ++k)
            for (int j = 0; j < N; ++j)
                hgtbl[80 + (1 + k) * N + j] = 0.125f;  /* norm=1 -> cos ~ 1.0 >> thresh=0.1 */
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
        /* Strictly assert BOTH soft-ramp (gate 0) and PID (gate 1) produced u > 0 on active rows 0 & 1! */
        const bool active_u = (hu_ref[0] > 0.0f) && (hu_ref[1] > 0.0f) && (hu_ref[2] > 0.0f) && (hu_ref[3] > 0.0f);
        ok = ok && active_u && (hu_ref[2 * K_gates] == 0.0f) && (hst_ref == hst_orig);
        if (g_dry_run) {
            report("hc_token_gate_eval(ramp+PID)[dry]", "hc_token_gate_eval", ok, 0.0, 1e-4);
        } else {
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
            report("hc_token_gate_eval(ramp+PID)", "hc_token_gate_eval", ok && st_immutable && err <= 1e-4, err, 1e-4);
        }
    }
}

/* ================================================================== 9. Wave B1: Elem / Norm / RoPE */

void test_wave_b1_elem_norm_rope(const LoadedPlugin& bw, const LoadedPlugin& ref, cudaStream_t s) {
    const int64_t M = 4, N = 128;
    std::vector<uint16_t> hx(M * N);
    for (auto& v : hx) v = rad_f32_to_bf16(rand_f32(2.0f));

    auto run_unary = [&](const char* op, const char* kname, double ulp_tol,
                         const RadParam* p, int np) {
        std::vector<uint16_t> hy_ref(M * N, 0), hy_bw(M * N, 0);
        RadTensor rt[] = { make_2d(hx.data(), RAD_BF16, M, N), make_2d(hy_ref.data(), RAD_BF16, M, N) };
        RadArgs ra { rt, 2, p, np, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, op, ra);
        if (g_dry_run) {
            ok = ok && (bw.find_kernel(kname) != nullptr);
            report(kname, op, ok, 0.0, 1.0);
        } else {
            DevBuf dx(M * N * 2), dy(M * N * 2);
            ok = ok && dx.upload(hx.data());
            RadTensor bt[] = { make_2d(dx.ptr, RAD_BF16, M, N), make_2d(dy.ptr, RAD_BF16, M, N) };
            RadArgs ba { bt, 2, p, np, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, kname, ba, s) && dy.download(hy_bw.data());
            const double err = bf16_ulp_check(hy_ref, hy_bw, ulp_tol, 1e-4);
            report(kname, op, ok && err <= 1.0, err, 1.0);
        }
    };

    {
        RadParam p[] = { P_I("M", M), P_I("n", N), P_F("eps", 1e-6), P_S("dtype", "bf16") };
        run_unary("rmsnorm_p", "bw_rmsnorm_p", 2.0, p, 4);
    }
    {
        RadParam p[] = { P_I("M", M), P_I("n", N), P_S("dtype", "bf16") };
        run_unary("sigmoid",   "bw_sigmoid",   2.0, p, 3);
        run_unary("silu",      "bw_silu",      2.0, p, 3);
        run_unary("gelu",      "bw_gelu",      2.0, p, 3);
        run_unary("gelu_tanh", "bw_gelu_tanh", 2.0, p, 3);
    }
    {
        RadParam p[] = { P_I("M", M), P_I("n", N), P_F("cap", 1.5), P_S("dtype", "bf16") };
        run_unary("logit_softcap", "bw_logit_softcap", 2.0, p, 4);
    }
    /* scale */
    {
        uint16_t hs = rad_f32_to_bf16(0.375f);
        std::vector<uint16_t> hy_ref(M * N, 0), hy_bw(M * N, 0);
        RadParam p[] = { P_I("M", M), P_I("n", N), P_S("dtype", "bf16") };
        RadTensor rt[] = { make_2d(hx.data(), RAD_BF16, M, N), make_1d(&hs, RAD_BF16, 1),
                           make_2d(hy_ref.data(), RAD_BF16, M, N) };
        RadArgs ra { rt, 3, p, 3, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "scale", ra);
        if (g_dry_run) { report("bw_scale", "scale", ok, 0.0, 1.0); }
        else {
            DevBuf dx(M * N * 2), ds(2), dy(M * N * 2);
            ok = ok && dx.upload(hx.data()) && ds.upload(&hs);
            RadTensor bt[] = { make_2d(dx.ptr, RAD_BF16, M, N), make_1d(ds.ptr, RAD_BF16, 1),
                               make_2d(dy.ptr, RAD_BF16, M, N) };
            RadArgs ba { bt, 3, p, 3, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_scale", ba, s) && dy.download(hy_bw.data());
            const double err = bf16_ulp_check(hy_ref, hy_bw, 1.0, 1e-4);
            report("bw_scale", "scale", ok && err <= 1.0, err, 1.0);
        }
    }
    /* clamp */
    {
        uint16_t hlo = rad_f32_to_bf16(-0.5f), hhi = rad_f32_to_bf16(0.5f);
        std::vector<uint16_t> hy_ref(M * N, 0), hy_bw(M * N, 0);
        RadParam p[] = { P_I("M", M), P_I("n", N), P_S("dtype", "bf16") };
        RadTensor rt[] = { make_2d(hx.data(), RAD_BF16, M, N), make_1d(&hlo, RAD_BF16, 1),
                           make_1d(&hhi, RAD_BF16, 1), make_2d(hy_ref.data(), RAD_BF16, M, N) };
        RadArgs ra { rt, 4, p, 3, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "clamp", ra);
        if (g_dry_run) { report("bw_clamp", "clamp", ok && (bw.find_kernel("bw_clamp") != nullptr), 0.0, 0.0); }
        else {
            DevBuf dx(M * N * 2), dlo(2), dhi(2), dy(M * N * 2);
            ok = ok && dx.upload(hx.data()) && dlo.upload(&hlo) && dhi.upload(&hhi);
            RadTensor bt[] = { make_2d(dx.ptr, RAD_BF16, M, N), make_1d(dlo.ptr, RAD_BF16, 1),
                               make_1d(dhi.ptr, RAD_BF16, 1), make_2d(dy.ptr, RAD_BF16, M, N) };
            RadArgs ba { bt, 4, p, 3, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_clamp", ba, s) && dy.download(hy_bw.data());
            const bool eq = (hy_ref == hy_bw);
            report("bw_clamp", "clamp", ok && eq, eq ? 0.0 : 1.0, 0.0);
        }
    }
    /* scatter_rows */
    {
        const int64_t R = 16;
        std::vector<int32_t> hidx = { 3, 11, 0, 14 };
        std::vector<uint16_t> hdst_ref(R * N, rad_f32_to_bf16(0.25f)), hdst_bw = hdst_ref;
        RadParam p[] = { P_I("M", M), P_I("n", N), P_S("dtype", "bf16") };
        RadTensor rt[] = { make_2d(hx.data(), RAD_BF16, M, N), make_1d(hidx.data(), RAD_I32, M),
                           make_2d(hdst_ref.data(), RAD_BF16, R, N) };
        RadArgs ra { rt, 3, p, 3, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "scatter_rows", ra);
        if (g_dry_run) { report("bw_scatter_rows", "scatter_rows", ok, 0.0, 0.0); }
        else {
            DevBuf dv(M * N * 2), didx(M * 4), dx(R * N * 2);
            ok = ok && dv.upload(hx.data()) && didx.upload(hidx.data()) && dx.upload(hdst_bw.data());
            RadTensor bt[] = { make_2d(dv.ptr, RAD_BF16, M, N), make_1d(didx.ptr, RAD_I32, M),
                               make_2d(dx.ptr, RAD_BF16, R, N) };
            RadArgs ba { bt, 3, p, 3, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_scatter_rows", ba, s) && dx.download(hdst_bw.data());
            report("bw_scatter_rows", "scatter_rows", ok && (hdst_ref == hdst_bw), hdst_ref == hdst_bw ? 0.0 : 1.0, 0.0);
        }
    }
    /* rope_rows (2-tensor pRope schema, high pos=16384!) */
    {
        const int64_t hd = 64, nh = 4, nkv = 2, cols = (nh + 2 * nkv) * hd;
        std::vector<uint16_t> hqkv_ref(M * cols), hqkv_bw;
        for (auto& v : hqkv_ref) v = rad_f32_to_bf16(rand_f32(1.0f));
        hqkv_bw = hqkv_ref;
        std::vector<int32_t> hpos = { 0, 5, 16384, 32767 };
        RadParam p[] = { P_I("M", M), P_I("head_dim", hd), P_I("n_head", nh), P_I("n_head_kv", nkv),
                         P_F("theta", 10000.0), P_F("scale", 1.0), P_S("mode", "neox") };
        RadTensor rt[] = { make_2d(hqkv_ref.data(), RAD_BF16, M, cols), make_1d(hpos.data(), RAD_I32, M) };
        RadArgs ra { rt, 2, p, 7, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "rope_rows", ra);
        if (g_dry_run) { report("bw_rope_rows", "rope_rows", ok && (bw.find_kernel("bw_rope_rows") != nullptr), 0.0, 1.0); }
        else {
            DevBuf dqkv(M * cols * 2), dpos(M * 4);
            ok = ok && dqkv.upload(hqkv_bw.data()) && dpos.upload(hpos.data());
            RadTensor bt[] = { make_2d(dqkv.ptr, RAD_BF16, M, cols), make_1d(dpos.ptr, RAD_I32, M) };
            RadArgs ba { bt, 2, p, 7, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_rope_rows", ba, s) && dqkv.download(hqkv_bw.data());
            const double err = bf16_ulp_check(hqkv_ref, hqkv_bw, 2.0, 1e-3);
            report("bw_rope_rows", "rope_rows", ok && err <= 1.0, err, 1.0);
        }
    }
    /* rope_table (high pos=16384!) + ds41_rope_rows (3-tensor table-driven RoPE, inverse=1!) */
    {
        const int64_t rot = 64, MT = 4, max_ctx = 16400;
        std::vector<int32_t> hpos = { 0, 7, 513, 16384 };
        std::vector<uint16_t> hcs_ref(max_ctx * rot, 0), hcs_bw(max_ctx * rot, 0);
        RadParam pt[] = { P_I("M", MT), P_I("rot", rot), P_F("theta", 10000.0), P_F("scale", 1.0), P_S("dtype", "bf16") };
        RadTensor rtt[] = { make_1d(hpos.data(), RAD_I32, MT), make_2d(hcs_ref.data(), RAD_BF16, max_ctx, rot) };
        RadArgs rat { rtt, 2, pt, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool okt = launch_ref_ok(ref, "rope_table", rat);
        if (g_dry_run) { report("bw_rope_table(pos16384)", "rope_table", okt && (bw.find_kernel("bw_rope_table") != nullptr), 0.0, 1.0); }
        else {
            DevBuf dpos(MT * 4), dcs(max_ctx * rot * 2);
            okt = okt && dpos.upload(hpos.data()) && dcs.upload(hcs_bw.data());
            RadTensor bt[] = { make_1d(dpos.ptr, RAD_I32, MT), make_2d(dcs.ptr, RAD_BF16, max_ctx, rot) };
            RadArgs ba { bt, 2, pt, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
            okt = okt && launch_bw_ok(bw, "bw_rope_table", ba, s) && dcs.download(hcs_bw.data());
            const double err = bf16_ulp_check(hcs_ref, hcs_bw, 2.0, 1e-3);
            report("bw_rope_table(pos16384)", "rope_table", okt && err <= 1.0, err, 1.0);
        }

        const int64_t nh = 4, hd = 96, off = 16;
        std::vector<uint16_t> hx_ref(MT * nh * hd), hx_bw;
        for (auto& v : hx_ref) v = rad_f32_to_bf16(rand_f32(1.0f));
        hx_bw = hx_ref;
        RadParam pd[] = { P_I("M", MT), P_I("n_head", nh), P_I("head_dim", hd), P_I("rot", rot),
                          P_I("off", off), P_S("mode", "neox"), P_I("inverse", 1), P_S("dtype", "bf16") };
        RadTensor rtd[] = { make_2d(hx_ref.data(), RAD_BF16, MT, nh * hd),
                            make_2d(hcs_ref.data(), RAD_BF16, max_ctx, rot),
                            make_1d(hpos.data(), RAD_I32, MT) };
        RadArgs rad { rtd, 3, pd, 8, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool okd = launch_ref_ok(ref, "ds41_rope_rows", rad);
        if (g_dry_run) { report("bw_ds41_rope_rows", "ds41_rope_rows", okd && (bw.find_kernel("bw_ds41_rope_rows") != nullptr), 0.0, 1.0); }
        else {
            DevBuf dx(hx_bw.size() * 2), dcs(hcs_ref.size() * 2), dpos(MT * 4);
            okd = okd && dx.upload(hx_bw.data()) && dcs.upload(hcs_ref.data()) && dpos.upload(hpos.data());
            RadTensor bt[] = { make_2d(dx.ptr, RAD_BF16, MT, nh * hd),
                               make_2d(dcs.ptr, RAD_BF16, max_ctx, rot),
                               make_1d(dpos.ptr, RAD_I32, MT) };
            RadArgs ba { bt, 3, pd, 8, nullptr, 0, nullptr, 0, 1, -1, 0 };
            okd = okd && launch_bw_ok(bw, "bw_ds41_rope_rows", ba, s) && dx.download(hx_bw.data());
            const double err = bf16_ulp_check(hx_ref, hx_bw, 2.0, 1e-3);
            report("bw_ds41_rope_rows", "ds41_rope_rows", okd && err <= 1.0, err, 1.0);
        }
    }
    /* qk_norm_rope (neox + gptj + axial multi-axis!) */
    for (int mode_i = 0; mode_i < 3; ++mode_i) {
        const int64_t hd = 64, nh = 4, nkv = 2, cols = (nh + 2 * nkv) * hd;
        std::vector<uint16_t> hqkv_ref(M * cols), hqkv_bw, hqw(hd), hkw(hd);
        for (auto& v : hqkv_ref) v = rad_f32_to_bf16(rand_f32(1.0f));
        for (auto& v : hqw) v = rad_f32_to_bf16(0.5f + rand_f32(0.3f));
        for (auto& v : hkw) v = rad_f32_to_bf16(0.5f + rand_f32(0.3f));
        hqkv_bw = hqkv_ref;
        const bool is_axial = (mode_i == 2);
        const char* mstr = (mode_i == 0) ? "neox" : (mode_i == 1 ? "gptj" : "axial");
        std::vector<int32_t> hpos = is_axial
            ? std::vector<int32_t>{ 0, 1,  5, 19,  100, 16384,  2048, 4096 }
            : std::vector<int32_t>{ 0, 3, 12, 16384 };
        std::vector<RadParam> pv = {
            P_I("M", M), P_I("head_dim", hd), P_I("n_head", nh), P_I("n_head_kv", nkv),
            P_F("theta", 10000.0), P_F("eps", 1e-6), P_F("scale", 1.0),
            P_S("mode", mstr), P_I("v_norm", 1)
        };
        if (is_axial) {
            pv.push_back(P_S("sections", "16 16"));
            pv.push_back(P_S("comps", "0 1"));
        }
        RadTensor tpos_ref = is_axial ? make_2d(hpos.data(), RAD_I32, 2, M) : make_1d(hpos.data(), RAD_I32, M);
        RadTensor rt[] = { make_2d(hqkv_ref.data(), RAD_BF16, M, cols), tpos_ref,
                           make_1d(hqw.data(), RAD_BF16, hd), make_1d(hkw.data(), RAD_BF16, hd) };
        RadArgs ra { rt, 4, pv.data(), static_cast<int>(pv.size()), nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "qk_norm_rope", ra);
        const std::string label = std::string("bw_qk_norm_rope(") + mstr + ")";
        if (g_dry_run) { report(label.c_str(), "qk_norm_rope", ok && (bw.find_kernel("bw_qk_norm_rope") != nullptr), 0.0, 1.0); }
        else {
            DevBuf dqkv(M * cols * 2), dpos(hpos.size() * 4), dqw(hd * 2), dkw(hd * 2);
            ok = ok && dqkv.upload(hqkv_bw.data()) && dpos.upload(hpos.data()) && dqw.upload(hqw.data()) && dkw.upload(hkw.data());
            RadTensor tpos_bw = is_axial ? make_2d(dpos.ptr, RAD_I32, 2, M) : make_1d(dpos.ptr, RAD_I32, M);
            RadTensor bt[] = { make_2d(dqkv.ptr, RAD_BF16, M, cols), tpos_bw,
                               make_1d(dqw.ptr, RAD_BF16, hd), make_1d(dkw.ptr, RAD_BF16, hd) };
            RadArgs ba { bt, 4, pv.data(), static_cast<int>(pv.size()), nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_qk_norm_rope", ba, s) && dqkv.download(hqkv_bw.data());
            const double err = bf16_ulp_check(hqkv_ref, hqkv_bw, 2.0, 1e-3);
            report(label.c_str(), "qk_norm_rope", ok && err <= 1.0, err, 1.0);
        }
    }
}

/* ================================================================== 10. Wave B1: HC=4 & mHC */

void test_wave_b1_hc_mhc(const LoadedPlugin& bw, const LoadedPlugin& ref, cudaStream_t s) {
    const int64_t M = 4, N = 128, HC = 4, HN = HC * N;
    std::vector<uint16_t> hx(M * N), hh(M * HN);
    for (auto& v : hx) v = rad_f32_to_bf16(rand_f32(1.0f));
    for (auto& v : hh) v = rad_f32_to_bf16(rand_f32(1.0f));

    /* hc_enter */
    {
        std::vector<uint16_t> ho_ref(M * HN, 0), ho_bw(M * HN, 0);
        RadParam p[] = { P_I("M", M), P_I("n", N), P_I("hc", HC), P_S("dtype", "bf16") };
        RadTensor rt[] = { make_2d(hx.data(), RAD_BF16, M, N), make_2d(ho_ref.data(), RAD_BF16, M, HN) };
        RadArgs ra { rt, 2, p, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "hc_enter", ra);
        if (g_dry_run) { report("bw_hc_enter", "hc_enter", ok, 0.0, 0.0); }
        else {
            DevBuf dx(M * N * 2), dh(M * HN * 2);
            ok = ok && dx.upload(hx.data());
            RadTensor bt[] = { make_2d(dx.ptr, RAD_BF16, M, N), make_2d(dh.ptr, RAD_BF16, M, HN) };
            RadArgs ba { bt, 2, p, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_hc_enter", ba, s) && dh.download(ho_bw.data());
            report("bw_hc_enter", "hc_enter", ok && (ho_ref == ho_bw), ho_ref == ho_bw ? 0.0 : 1.0, 0.0);
        }
    }
    /* hc_read (FP8 + rotate=1 with ALL 6 outputs checked, AND lowrank=320 + RAD_I8!) */
    for (int sub = 0; sub < 2; ++sub) {
        const int64_t LR = (sub == 0) ? 16 : 320;
        const uint32_t qdt = (sub == 0) ? RAD_F8E4M3 : RAD_I8;
        std::vector<float> hw(HN);
        std::vector<uint16_t> hdown(LR * HN), hup(HN * LR), hinjw(HC * HN);
        for (auto& v : hw)    v = 0.8f + rand_f32(0.2f);
        for (auto& v : hdown) v = rad_f32_to_bf16(rand_f32(0.2f));
        for (auto& v : hup)   v = rad_f32_to_bf16(rand_f32(0.2f));
        for (auto& v : hinjw) v = rad_f32_to_bf16(rand_f32(0.2f));
        std::vector<uint16_t> hox_ref(M * N, 0), hox_bw(M * N, 0);
        std::vector<uint16_t> hinj_ref(M * HC, 0), hinj_bw(M * HC, 0);
        std::vector<uint8_t>  hq_ref(M * N, 0), hq_bw(M * N, 0), hrq_ref(M * N, 0), hrq_bw(M * N, 0);
        std::vector<float>    hs_ref(M, 0), hs_bw(M, 0), hrs_ref(M, 0), hrs_bw(M, 0);
        RadParam p[] = { P_I("M", M), P_I("n", N), P_I("hc", HC), P_I("lowrank", LR),
                         P_F("eps", 1e-6), P_S("dtype", "bf16"), P_S("mix", "bf16"),
                         P_I("inject", 1), P_I("group", 128), P_I("rotate", 1) };
        RadTensor rt[] = { make_2d(hh.data(), RAD_BF16, M, HN), make_1d(hw.data(), RAD_F32, HN),
                           make_2d(hdown.data(), RAD_BF16, LR, HN), make_2d(hup.data(), RAD_BF16, HN, LR),
                           make_2d(hinjw.data(), RAD_BF16, HC, HN), make_2d(hox_ref.data(), RAD_BF16, M, N),
                           make_2d(hinj_ref.data(), RAD_BF16, M, HC), make_2d(hq_ref.data(), qdt, M, N),
                           make_2d(hs_ref.data(), RAD_F32, M, 1), make_2d(hrq_ref.data(), qdt, M, N),
                           make_2d(hrs_ref.data(), RAD_F32, M, 1) };
        RadArgs ra { rt, 11, p, 10, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "hc_read", ra);
        const char* lbl = (sub == 0) ? "bw_hc_read(fp8+rot)" : "bw_hc_read(lr320+i8+rot)";
        if (g_dry_run) { report(lbl, "hc_read", ok && (bw.find_kernel("bw_hc_read") != nullptr), 0.0, 1.0); }
        else {
            DevBuf dh(M * HN * 2), dw(HN * 4), ddn(LR * HN * 2), dup(HN * LR * 2), diw(HC * HN * 2),
                   dox(M * N * 2), dinj(M * HC * 2), dq(M * N), dsc(M * 4), drq(M * N), drs(M * 4);
            ok = ok && dh.upload(hh.data()) && dw.upload(hw.data()) && ddn.upload(hdown.data()) &&
                 dup.upload(hup.data()) && diw.upload(hinjw.data());
            RadTensor bt[] = { make_2d(dh.ptr, RAD_BF16, M, HN), make_1d(dw.ptr, RAD_F32, HN),
                               make_2d(ddn.ptr, RAD_BF16, LR, HN), make_2d(dup.ptr, RAD_BF16, HN, LR),
                               make_2d(diw.ptr, RAD_BF16, HC, HN), make_2d(dox.ptr, RAD_BF16, M, N),
                               make_2d(dinj.ptr, RAD_BF16, M, HC), make_2d(dq.ptr, qdt, M, N),
                               make_2d(dsc.ptr, RAD_F32, M, 1), make_2d(drq.ptr, qdt, M, N),
                               make_2d(drs.ptr, RAD_F32, M, 1) };
            RadArgs ba { bt, 11, p, 10, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_hc_read", ba, s) && dox.download(hox_bw.data()) &&
                 dinj.download(hinj_bw.data()) && dq.download(hq_bw.data()) && dsc.download(hs_bw.data()) &&
                 drq.download(hrq_bw.data()) && drs.download(hrs_bw.data());
            const double ex = bf16_ulp_check(hox_ref, hox_bw, 2.0, 1e-3);
            const double ei = bf16_ulp_check(hinj_ref, hinj_bw, 2.0, 1e-3);
            const double es = std::max(f32_rel_check(hs_ref, hs_bw, 1e-2, 1e-4),
                                       f32_rel_check(hrs_ref, hrs_bw, 1e-2, 1e-4));
            double eq = 0.0;
            if (qdt == RAD_I8) {
                int max_cd = 0;
                for (size_t idx = 0; idx < static_cast<size_t>(M * N); ++idx) {
                    const int d0 = std::abs(int(int8_t(hq_ref[idx])) - int(int8_t(hq_bw[idx])));
                    const int d1 = std::abs(int(int8_t(hrq_ref[idx])) - int(int8_t(hrq_bw[idx])));
                    max_cd = std::max({ max_cd, d0, d1 });
                }
                eq = static_cast<double>(max_cd); /* <= 1 code diff passes */
            } else {
                std::vector<float> dq_ref(M * N), dq_bw(M * N), drq_ref(M * N), drq_bw(M * N);
                for (int64_t r = 0; r < M; ++r) {
                    for (int64_t c = 0; c < N; ++c) {
                        const size_t idx = static_cast<size_t>(r * N + c);
                        dq_ref[idx]  = rad_fp8e4m3_to_f32(hq_ref[idx])  * hs_ref[r];
                        dq_bw[idx]   = rad_fp8e4m3_to_f32(hq_bw[idx])   * hs_bw[r];
                        drq_ref[idx] = rad_fp8e4m3_to_f32(hrq_ref[idx]) * hrs_ref[r];
                        drq_bw[idx]  = rad_fp8e4m3_to_f32(hrq_bw[idx])  * hrs_bw[r];
                    }
                }
                eq = std::max(f32_rel_check(dq_ref, dq_bw, 0.15, 2e-2),
                              f32_rel_check(drq_ref, drq_bw, 0.15, 2e-2));
            }
            const double worst = std::max({ ex, ei, es, eq });
            report(lbl, "hc_read", ok && worst <= 1.0, worst, 1.0);
        }
    }
    /* hc_read multi-CTA coalesced BF16 fast path (Qwen4-35B-A3B exact shape: hc=4, n=2048, lr=256,
     * rows=1 & rows=8, both BF16-only and Hadamard-quantized i8+rot with scratch!) */
    {
        const RadKernelInfo* k_hc = bw.find_kernel("bw_hc_read");
        const int64_t QHC = 4, QN = 2048, QHN = QHC * QN, QLR = 256, QG = 128, QNG = QN / QG;
        for (int64_t QM : { int64_t(1), int64_t(2), int64_t(3), int64_t(8) }) {
            for (int with_quant : { 0, 1 }) {
                RadParam p[] = { P_I("M", QM), P_I("n", QN), P_I("hc", QHC), P_I("lowrank", QLR),
                                 P_F("eps", 1e-6), P_S("dtype", "bf16"), P_S("mix", "bf16"),
                                 P_I("inject", 1), P_I("group", with_quant ? QG : 0),
                                 P_I("rotate", with_quant) };
                RadArgs sc_probe { nullptr, 0, p, 10, nullptr, 0, nullptr, 0, 1, -1, 0 };
                const int64_t sc_bytes = (k_hc && k_hc->scratch) ? k_hc->scratch(&sc_probe) : 0;
                const std::string lbl = std::string("bw_hc_read_fast(qwen4,M") + std::to_string(QM) +
                                        (with_quant ? "+i8rot)" : "+bf16)");
                if (g_dry_run) {
                    report((lbl + "[dry]").c_str(), "hc_read", k_hc != nullptr, 0.0, 1.0);
                    continue;
                }
                std::vector<uint16_t> qh(QM * QHN), qw_bf(QHN), qdn(QLR * QHN), qup(QHN * QLR), qiw(QHC * QHN);
                std::vector<float>    qw_f32(QHN);
                const bool w_is_f32 = (QM == 8);
                for (auto& v : qh)     v = rad_f32_to_bf16(rand_f32(1.0f));
                for (auto& v : qw_bf)  v = rad_f32_to_bf16(0.8f + rand_f32(0.2f));
                for (auto& v : qw_f32) v = 0.8f + rand_f32(0.2f);
                for (auto& v : qdn)    v = rad_f32_to_bf16(rand_f32(0.15f));
                for (auto& v : qup)    v = rad_f32_to_bf16(rand_f32(0.15f));
                for (auto& v : qiw)    v = rad_f32_to_bf16(rand_f32(0.15f));

                std::vector<uint16_t> qx_ref(QM * QN, 0), qx_bw(QM * QN, 0);
                std::vector<uint16_t> qinj_ref(QM * QHC, 0), qinj_bw(QM * QHC, 0);
                std::vector<uint8_t>  qq_ref(QM * QN, 0), qq_bw(QM * QN, 0), qrq_ref(QM * QN, 0), qrq_bw(QM * QN, 0);
                std::vector<float>    qs_ref(QM * QNG, 0), qs_bw(QM * QNG, 0), qrs_ref(QM * QNG, 0), qrs_bw(QM * QNG, 0);

                RadTensor rt[11] = {
                    make_2d(qh.data(), RAD_BF16, QM, QHN),
                    w_is_f32 ? make_1d(qw_f32.data(), RAD_F32, QHN) : make_1d(qw_bf.data(), RAD_BF16, QHN),
                    make_2d(qdn.data(), RAD_BF16, QLR, QHN), make_2d(qup.data(), RAD_BF16, QHN, QLR),
                    make_2d(qiw.data(), RAD_BF16, QHC, QHN), make_2d(qx_ref.data(), RAD_BF16, QM, QN),
                    make_2d(qinj_ref.data(), RAD_BF16, QM, QHC), make_2d(qq_ref.data(), RAD_I8, QM, QN),
                    make_2d(qs_ref.data(), RAD_F32, QM, QNG), make_2d(qrq_ref.data(), RAD_I8, QM, QN),
                    make_2d(qrs_ref.data(), RAD_F32, QM, QNG),
                };
                const int nt = with_quant ? 11 : 7;
                RadArgs ra { rt, nt, p, 10, nullptr, 0, nullptr, 0, 1, -1, 0 };
                bool ok = (sc_bytes > 0) && launch_ref_ok(ref, "hc_read", ra);

                DevBuf dh(QM * QHN * 2), dw(w_is_f32 ? (QHN * 4) : (QHN * 2)), ddn(QLR * QHN * 2),
                       dup(QHN * QLR * 2), diw(QHC * QHN * 2), dox(QM * QN * 2), dinj(QM * QHC * 2),
                       dq(QM * QN), dsc(QM * QNG * 4), drq(QM * QN), drs(QM * QNG * 4),
                       dscratch(static_cast<size_t>(sc_bytes));
                ok = ok && dh.upload(qh.data()) &&
                     (w_is_f32 ? dw.upload(qw_f32.data()) : dw.upload(qw_bf.data())) &&
                     ddn.upload(qdn.data()) && dup.upload(qup.data()) && diw.upload(qiw.data());
                RadTensor bt[11] = {
                    make_2d(dh.ptr, RAD_BF16, QM, QHN),
                    w_is_f32 ? make_1d(dw.ptr, RAD_F32, QHN) : make_1d(dw.ptr, RAD_BF16, QHN),
                    make_2d(ddn.ptr, RAD_BF16, QLR, QHN), make_2d(dup.ptr, RAD_BF16, QHN, QLR),
                    make_2d(diw.ptr, RAD_BF16, QHC, QHN), make_2d(dox.ptr, RAD_BF16, QM, QN),
                    make_2d(dinj.ptr, RAD_BF16, QM, QHC), make_2d(dq.ptr, RAD_I8, QM, QN),
                    make_2d(dsc.ptr, RAD_F32, QM, QNG), make_2d(drq.ptr, RAD_I8, QM, QN),
                    make_2d(drs.ptr, RAD_F32, QM, QNG),
                };
                RadArgs ba { bt, nt, p, 10, dscratch.ptr, sc_bytes, nullptr, 0, 1, -1, 0 };
                ok = ok && launch_bw_ok(bw, "bw_hc_read", ba, s) && dox.download(qx_bw.data()) &&
                     dinj.download(qinj_bw.data());
                /* Double-BF16-rounded gate (bf16(silu(down)) -> bf16(sigmoid(up)) * N / 4):
                 * a 1-ULP tie-flip on one of 256 down elements can shift x by (1/1024)*|N| <= 2e-3. */
                double worst = std::max(bf16_ulp_check(qx_ref, qx_bw, 2.0, 2e-3),
                                        bf16_ulp_check(qinj_ref, qinj_bw, 2.0, 2e-3));
                if (with_quant) {
                    ok = ok && dq.download(qq_bw.data()) && dsc.download(qs_bw.data()) &&
                         drq.download(qrq_bw.data()) && drs.download(qrs_bw.data());
                    worst = std::max({ worst, f32_rel_check(qs_ref, qs_bw, 1e-2, 1e-4),
                                       f32_rel_check(qrs_ref, qrs_bw, 1e-2, 1e-4) });
                    int max_cd = 0;
                    for (size_t idx = 0; idx < static_cast<size_t>(QM * QN); ++idx) {
                        max_cd = std::max(max_cd, std::abs(int(int8_t(qq_ref[idx])) - int(int8_t(qq_bw[idx]))));
                        max_cd = std::max(max_cd, std::abs(int(int8_t(qrq_ref[idx])) - int(int8_t(qrq_bw[idx]))));
                    }
                    worst = std::max(worst, static_cast<double>(max_cd));
                }
                report(lbl.c_str(), "hc_read", ok && worst <= 1.0, worst, 1.0);
            }
        }
    }
    /* hc_write */
    {
        std::vector<uint16_t> hinj(M * HC), hh_ref = hh, hh_bw = hh;
        for (auto& v : hinj) v = rad_f32_to_bf16(rand_f32(0.5f));
        RadParam p[] = { P_I("M", M), P_I("n", N), P_I("hc", HC), P_S("dtype", "bf16") };
        RadTensor rt[] = { make_2d(hx.data(), RAD_BF16, M, N), make_2d(hinj.data(), RAD_BF16, M, HC),
                           make_2d(hh_ref.data(), RAD_BF16, M, HN) };
        RadArgs ra { rt, 3, p, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "hc_write", ra);
        if (g_dry_run) { report("bw_hc_write", "hc_write", ok, 0.0, 1.0); }
        else {
            DevBuf dy(M * N * 2), dinj(M * HC * 2), dh(M * HN * 2);
            ok = ok && dy.upload(hx.data()) && dinj.upload(hinj.data()) && dh.upload(hh_bw.data());
            RadTensor bt[] = { make_2d(dy.ptr, RAD_BF16, M, N), make_2d(dinj.ptr, RAD_BF16, M, HC),
                               make_2d(dh.ptr, RAD_BF16, M, HN) };
            RadArgs ba { bt, 3, p, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_hc_write", ba, s) && dh.download(hh_bw.data());
            const double err = bf16_ulp_check(hh_ref, hh_bw, 2.0, 1e-4);
            report("bw_hc_write", "hc_write", ok && err <= 1.0, err, 1.0);
        }
    }
    /* mtp_enter: fast multi-CTA uint4 (grouped M=3/8, flat M=1, hc!=4, multi-chunk) + generic fallbacks */
    for (int sub = 0; sub < 7; ++sub) {
        const int64_t mm  = (sub == 0) ? 3 : ((sub == 1) ? 1 : ((sub == 4) ? 8 : ((sub == 6) ? 5 : 2)));
        const int64_t mhc = (sub == 3 || sub == 5) ? 2 : HC;
        const int64_t mhn = mhc * N;
        const int64_t ng  = (sub == 1 || sub == 3) ? 1 : mhc;
        const bool use_sc = (sub != 2 && sub != 3);
        std::vector<uint16_t> mh(mm * mhn), me(mm * N), mfch(N * N), mfce(N * N), mox_ref(mm * mhn), mox_bw(mm * mhn);
        std::vector<float> mwh(mhn), mwe(N);
        for (auto& v : mh)   v = rad_f32_to_bf16(rand_f32(0.5f));
        for (auto& v : me)   v = rad_f32_to_bf16(rand_f32(0.5f));
        for (auto& v : mfch) v = rad_f32_to_bf16(rand_f32(0.15f));
        for (auto& v : mfce) v = rad_f32_to_bf16(rand_f32(0.15f));
        for (auto& v : mwh)  v = rand_f32(0.4f);
        for (auto& v : mwe)  v = rand_f32(0.4f);
        RadParam p[] = { P_I("M", mm), P_I("n", N), P_I("hc", mhc), P_F("eps", 1e-6),
                         P_S("dtype", "bf16"), P_F("wadd", 1.0), P_I("ngroup", ng), P_S("fc", "bf16") };
        RadTensor rt[] = { make_2d(mh.data(), RAD_BF16, mm, mhn), make_2d(me.data(), RAD_BF16, mm, N),
                           make_1d(mwh.data(), RAD_F32, mhn), make_1d(mwe.data(), RAD_F32, N),
                           make_2d(mfch.data(), RAD_BF16, N, N), make_2d(mfce.data(), RAD_BF16, N, N),
                           make_2d(mox_ref.data(), RAD_BF16, mm, mhn) };
        RadArgs ra { rt, 7, p, 8, nullptr, 0, nullptr, 0, 1, -1, 0 };
        const RadKernelInfo* krow = bw.find_kernel("bw_mtp_enter");
        int64_t sc_bytes = (use_sc && krow && krow->scratch) ? krow->scratch(&ra) : 0;
        /* sub == 6: intentionally cap scratch to 2 rows for M=5 to exercise the multi-chunk fast loop! */
        if (sub == 6 && sc_bytes > 0) sc_bytes = ((2 * mhn * 2 + 255) & ~int64_t(255)) + ((2 * N * 2 + 255) & ~int64_t(255));
        bool ok = launch_ref_ok(ref, "mtp_enter", ra) && (krow != nullptr) && (!use_sc || g_dry_run || sc_bytes > 0);
        const char* lbl = (sub == 0) ? "bw_mtp_enter(grouped_m3_sc)"
                        : (sub == 1) ? "bw_mtp_enter(flat_m1_sc)"
                        : (sub == 2) ? "bw_mtp_enter(generic_m2)"
                        : (sub == 3) ? "bw_mtp_enter(flat_generic_hc2_m2)"
                        : (sub == 4) ? "bw_mtp_enter(grouped_m8_sc)"
                        : (sub == 5) ? "bw_mtp_enter(fast_hc2_m2_sc)"
                                     : "bw_mtp_enter(chunked_m5_sc2)";
        if (g_dry_run) { report(lbl, "mtp_enter", ok, 0.0, 1.0); }
        else {
            DevBuf dh(mm * mhn * 2), de(mm * N * 2), dwh(mhn * 4), dwe(N * 4),
                   dfch(N * N * 2), dfce(N * N * 2), dox(mm * mhn * 2),
                   dsc(static_cast<size_t>(sc_bytes > 0 ? sc_bytes : 256));
            ok = ok && dh.upload(mh.data()) && de.upload(me.data()) && dwh.upload(mwh.data()) &&
                 dwe.upload(mwe.data()) && dfch.upload(mfch.data()) && dfce.upload(mfce.data());
            RadTensor bt[] = { make_2d(dh.ptr, RAD_BF16, mm, mhn), make_2d(de.ptr, RAD_BF16, mm, N),
                               make_1d(dwh.ptr, RAD_F32, mhn), make_1d(dwe.ptr, RAD_F32, N),
                               make_2d(dfch.ptr, RAD_BF16, N, N), make_2d(dfce.ptr, RAD_BF16, N, N),
                               make_2d(dox.ptr, RAD_BF16, mm, mhn) };
            RadArgs ba { bt, 7, p, 8, use_sc ? dsc.ptr : nullptr, sc_bytes, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_mtp_enter", ba, s) && dox.download(mox_bw.data());
            const double err = bf16_ulp_check(mox_ref, mox_bw, 2.0, 1e-3);
            report(lbl, "mtp_enter", ok && err <= 1.0, err, 1.0);
        }
    }
    /* mhc_pre + mhc_pre_partial + mhc_pre_finish + mhc_post + mhc_contract + mhc_mix + mhc_collapse + mhc_head */
    {
        const int64_t R = HC * (HC + 2);
        std::vector<float> hfn(R * HN), hsc = { 0.1f, 0.1f, 0.1f }, hbase(R);
        for (auto& v : hfn)   v = rand_f32(0.15f);
        for (auto& v : hbase) v = rand_f32(0.2f);
        std::vector<uint16_t> hox_ref(M * N, 0), hox_bw(M * N, 0);
        std::vector<float> hpost_ref(M * HC, 0), hpost_bw(M * HC, 0);
        std::vector<float> hcomb_ref(M * HC * HC, 0), hcomb_bw(M * HC * HC, 0);
        RadParam pp[] = { P_I("M", M), P_I("n", N), P_I("hc", HC), P_I("iterations", 4),
                          P_F("eps", 1e-6), P_F("hc_eps", 1e-6), P_S("dtype", "bf16") };
        RadTensor rt[] = { make_2d(hh.data(), RAD_BF16, M, HN), make_2d(hfn.data(), RAD_F32, R, HN),
                           make_1d(hsc.data(), RAD_F32, 3), make_1d(hbase.data(), RAD_F32, R),
                           make_2d(hox_ref.data(), RAD_BF16, M, N), make_2d(hpost_ref.data(), RAD_F32, M, HC),
                           make_2d(hcomb_ref.data(), RAD_F32, M, HC * HC) };
        RadArgs ra { rt, 7, pp, 7, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "mhc_pre", ra);
        if (g_dry_run) { report("bw_mhc_pre", "mhc_pre", ok, 0.0, 1.0); }
        else {
            DevBuf dh(M * HN * 2), dfn(R * HN * 4), dsc(3 * 4), db(R * 4),
                   dox(M * N * 2), dpo(M * HC * 4), dco(M * HC * HC * 4);
            ok = ok && dh.upload(hh.data()) && dfn.upload(hfn.data()) && dsc.upload(hsc.data()) && db.upload(hbase.data());
            RadTensor bt[] = { make_2d(dh.ptr, RAD_BF16, M, HN), make_2d(dfn.ptr, RAD_F32, R, HN),
                               make_1d(dsc.ptr, RAD_F32, 3), make_1d(db.ptr, RAD_F32, R),
                               make_2d(dox.ptr, RAD_BF16, M, N), make_2d(dpo.ptr, RAD_F32, M, HC),
                               make_2d(dco.ptr, RAD_F32, M, HC * HC) };
            RadArgs ba { bt, 7, pp, 7, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_mhc_pre", ba, s) && dox.download(hox_bw.data()) &&
                 dpo.download(hpost_bw.data()) && dco.download(hcomb_bw.data());
            const double ex = bf16_ulp_check(hox_ref, hox_bw, 2.0, 1e-3);
            const double ep = std::max(max_abs_diff_f32(hpost_ref, hpost_bw), max_abs_diff_f32(hcomb_ref, hcomb_bw));
            report("bw_mhc_pre", "mhc_pre", ok && ex <= 1.0 && ep <= 1e-4, std::max(ex, ep * 1e4), 1.0);
        }

        /* mhc_pre_partial + mhc_pre_finish (chaining hpart_bw -> mhc_pre_finish & checking ALL 3 outputs!) */
        const int64_t chunk = 128, chunks = HN / chunk, pstr = ((R + 1 + 3) / 4) * 4;
        std::vector<float> hpart_ref(M * chunks * pstr, 0), hpart_bw(M * chunks * pstr, 0);
        RadParam ppa[] = { P_I("M", M), P_I("n", N), P_I("hc", HC), P_I("chunk", chunk),
                           P_I("first", 0), P_I("chunks", chunks), P_S("dtype", "bf16") };
        RadTensor rt_pa[] = { make_2d(hh.data(), RAD_BF16, M, HN), make_2d(hfn.data(), RAD_F32, R, HN),
                              make_2d(hpart_ref.data(), RAD_F32, M, chunks * pstr) };
        RadArgs ra_pa { rt_pa, 3, ppa, 7, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok_pa = launch_ref_ok(ref, "mhc_pre_partial", ra_pa);
        if (g_dry_run) { report("bw_mhc_pre_partial", "mhc_pre_partial", ok_pa && (bw.find_kernel("bw_mhc_pre_partial") != nullptr), 0.0, 1e-4); }
        else {
            DevBuf dh(M * HN * 2), dfn(R * HN * 4), dp(M * chunks * pstr * 4);
            ok_pa = ok_pa && dh.upload(hh.data()) && dfn.upload(hfn.data());
            RadTensor bt[] = { make_2d(dh.ptr, RAD_BF16, M, HN), make_2d(dfn.ptr, RAD_F32, R, HN),
                               make_2d(dp.ptr, RAD_F32, M, chunks * pstr) };
            RadArgs ba { bt, 3, ppa, 7, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok_pa = ok_pa && launch_bw_ok(bw, "bw_mhc_pre_partial", ba, s) && dp.download(hpart_bw.data());
            const double err = max_abs_diff_f32(hpart_ref, hpart_bw);
            report("bw_mhc_pre_partial", "mhc_pre_partial", ok_pa && err <= 1e-3, err, 1e-3);
        }

        std::vector<uint16_t> hfx_ref(M * N, 0), hfx_bw(M * N, 0);
        std::vector<float> hfpo_ref(M * HC, 0), hfpo_bw(M * HC, 0), hfco_ref(M * HC * HC, 0), hfco_bw(M * HC * HC, 0);
        RadParam ppf[] = { P_I("M", M), P_I("n", N), P_I("hc", HC), P_I("iterations", 4),
                           P_F("eps", 1e-6), P_F("hc_eps", 1e-6), P_I("chunk", chunk), P_S("dtype", "bf16") };
        RadTensor rt_pf[] = { make_2d(hpart_ref.data(), RAD_F32, M, chunks * pstr), make_2d(hh.data(), RAD_BF16, M, HN),
                              make_1d(hsc.data(), RAD_F32, 3), make_1d(hbase.data(), RAD_F32, R),
                              make_2d(hfx_ref.data(), RAD_BF16, M, N), make_2d(hfpo_ref.data(), RAD_F32, M, HC),
                              make_2d(hfco_ref.data(), RAD_F32, M, HC * HC) };
        RadArgs ra_pf { rt_pf, 7, ppf, 8, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok_pf = launch_ref_ok(ref, "mhc_pre_finish", ra_pf);
        if (g_dry_run) { report("bw_mhc_pre_finish", "mhc_pre_finish", ok_pf && (bw.find_kernel("bw_mhc_pre_finish") != nullptr), 0.0, 1.0); }
        else {
            DevBuf dp(M * chunks * pstr * 4), dh(M * HN * 2), dsc(12), db(R * 4),
                   dox(M * N * 2), dpo(M * HC * 4), dco(M * HC * HC * 4);
            /* Chain actual GPU partial output hpart_bw into bw_mhc_pre_finish! */
            ok_pf = ok_pf && dp.upload(hpart_bw.data()) && dh.upload(hh.data()) && dsc.upload(hsc.data()) && db.upload(hbase.data());
            RadTensor bt[] = { make_2d(dp.ptr, RAD_F32, M, chunks * pstr), make_2d(dh.ptr, RAD_BF16, M, HN),
                               make_1d(dsc.ptr, RAD_F32, 3), make_1d(db.ptr, RAD_F32, R),
                               make_2d(dox.ptr, RAD_BF16, M, N), make_2d(dpo.ptr, RAD_F32, M, HC),
                               make_2d(dco.ptr, RAD_F32, M, HC * HC) };
            RadArgs ba { bt, 7, ppf, 8, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok_pf = ok_pf && launch_bw_ok(bw, "bw_mhc_pre_finish", ba, s) && dox.download(hfx_bw.data()) &&
                    dpo.download(hfpo_bw.data()) && dco.download(hfco_bw.data());
            const double ex = bf16_ulp_check(hfx_ref, hfx_bw, 2.0, 1e-3);
            const double ep = std::max(max_abs_diff_f32(hfpo_ref, hfpo_bw), max_abs_diff_f32(hfco_ref, hfco_bw));
            report("bw_mhc_pre_finish", "mhc_pre_finish", ok_pf && ex <= 1.0 && ep <= 1e-4, std::max(ex, ep * 1e4), 1.0);
        }

        /* mhc_post */
        {
            std::vector<uint16_t> ho_ref(M * HN, 0), ho_bw(M * HN, 0);
            RadParam p[] = { P_I("M", M), P_I("n", N), P_I("hc", HC), P_S("dtype", "bf16") };
            RadTensor rtp[] = { make_2d(hx.data(), RAD_BF16, M, N), make_2d(hh.data(), RAD_BF16, M, HN),
                                make_2d(hpost_ref.data(), RAD_F32, M, HC), make_2d(hcomb_ref.data(), RAD_F32, M, HC * HC),
                                make_2d(ho_ref.data(), RAD_BF16, M, HN) };
            RadArgs rap { rtp, 5, p, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
            bool ok2 = launch_ref_ok(ref, "mhc_post", rap);
            if (g_dry_run) { report("bw_mhc_post", "mhc_post", ok2, 0.0, 1.0); }
            else {
                DevBuf dx(M * N * 2), dh(M * HN * 2), dpo(M * HC * 4), dco(M * HC * HC * 4), dout(M * HN * 2);
                ok2 = ok2 && dx.upload(hx.data()) && dh.upload(hh.data()) && dpo.upload(hpost_ref.data()) && dco.upload(hcomb_ref.data());
                RadTensor bt[] = { make_2d(dx.ptr, RAD_BF16, M, N), make_2d(dh.ptr, RAD_BF16, M, HN),
                                   make_2d(dpo.ptr, RAD_F32, M, HC), make_2d(dco.ptr, RAD_F32, M, HC * HC),
                                   make_2d(dout.ptr, RAD_BF16, M, HN) };
                RadArgs ba { bt, 5, p, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
                ok2 = ok2 && launch_bw_ok(bw, "bw_mhc_post", ba, s) && dout.download(ho_bw.data());
                const double err = bf16_ulp_check(ho_ref, ho_bw, 2.0, 1e-3);
                report("bw_mhc_post", "mhc_post", ok2 && err <= 1.0, err, 1.0);
            }
        }
        /* mhc_contract */
        {
            std::vector<uint16_t> ho_ref(M * N, 0), ho_bw(M * N, 0);
            RadParam p[] = { P_I("M", M), P_I("n", N), P_I("hc", HC), P_S("dtype", "bf16") };
            RadTensor rtp[] = { make_2d(hh.data(), RAD_BF16, M, HN), make_2d(ho_ref.data(), RAD_BF16, M, N) };
            RadArgs rap { rtp, 2, p, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
            bool ok2 = launch_ref_ok(ref, "mhc_contract", rap);
            if (g_dry_run) { report("bw_mhc_contract", "mhc_contract", ok2, 0.0, 1.0); }
            else {
                DevBuf dh(M * HN * 2), dx(M * N * 2);
                ok2 = ok2 && dh.upload(hh.data());
                RadTensor bt[] = { make_2d(dh.ptr, RAD_BF16, M, HN), make_2d(dx.ptr, RAD_BF16, M, N) };
                RadArgs ba { bt, 2, p, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
                ok2 = ok2 && launch_bw_ok(bw, "bw_mhc_contract", ba, s) && dx.download(ho_bw.data());
                const double err = bf16_ulp_check(ho_ref, ho_bw, 2.0, 1e-4);
                report("bw_mhc_contract", "mhc_contract", ok2 && err <= 1.0, err, 1.0);
            }
        }
        /* mhc_mix + mhc_collapse */
        {
            std::vector<float> hpre_ref(M * HC, 0), hpre_bw(M * HC, 0);
            std::vector<float> hpo2_ref(M * HC, 0), hpo2_bw(M * HC, 0), hco2_ref(M * HC * HC, 0), hco2_bw(M * HC * HC, 0);
            RadTensor rtm[] = { make_2d(hh.data(), RAD_BF16, M, HN), make_2d(hfn.data(), RAD_F32, R, HN),
                                make_1d(hsc.data(), RAD_F32, 3), make_1d(hbase.data(), RAD_F32, R),
                                make_2d(hpre_ref.data(), RAD_F32, M, HC), make_2d(hpo2_ref.data(), RAD_F32, M, HC),
                                make_2d(hco2_ref.data(), RAD_F32, M, HC * HC) };
            RadArgs ram { rtm, 7, pp, 7, nullptr, 0, nullptr, 0, 1, -1, 0 };
            bool okm = launch_ref_ok(ref, "mhc_mix", ram);
            if (g_dry_run) { report("bw_mhc_mix", "mhc_mix", okm, 0.0, 1e-4); }
            else {
                DevBuf dh(M * HN * 2), dfn(R * HN * 4), dsc(12), db(R * 4),
                       dpr(M * HC * 4), dpo(M * HC * 4), dco(M * HC * HC * 4);
                okm = okm && dh.upload(hh.data()) && dfn.upload(hfn.data()) && dsc.upload(hsc.data()) && db.upload(hbase.data());
                RadTensor bt[] = { make_2d(dh.ptr, RAD_BF16, M, HN), make_2d(dfn.ptr, RAD_F32, R, HN),
                                   make_1d(dsc.ptr, RAD_F32, 3), make_1d(db.ptr, RAD_F32, R),
                                   make_2d(dpr.ptr, RAD_F32, M, HC), make_2d(dpo.ptr, RAD_F32, M, HC),
                                   make_2d(dco.ptr, RAD_F32, M, HC * HC) };
                RadArgs ba { bt, 7, pp, 7, nullptr, 0, nullptr, 0, 1, -1, 0 };
                okm = okm && launch_bw_ok(bw, "bw_mhc_mix", ba, s) && dpr.download(hpre_bw.data()) &&
                      dpo.download(hpo2_bw.data()) && dco.download(hco2_bw.data());
                const double err = std::max({ max_abs_diff_f32(hpre_ref, hpre_bw),
                                              max_abs_diff_f32(hpo2_ref, hpo2_bw),
                                              max_abs_diff_f32(hco2_ref, hco2_bw) });
                report("bw_mhc_mix", "mhc_mix", okm && err <= 1e-4, err, 1e-4);
            }

            std::vector<uint16_t> hcx_ref(M * N, 0), hcx_bw(M * N, 0);
            RadParam pc[] = { P_I("M", M), P_I("n", N), P_I("hc", HC), P_S("dtype", "bf16") };
            RadTensor rtc[] = { make_2d(hh.data(), RAD_BF16, M, HN), make_2d(hpre_ref.data(), RAD_F32, M, HC),
                                make_2d(hcx_ref.data(), RAD_BF16, M, N) };
            RadArgs rac { rtc, 3, pc, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
            bool okc = launch_ref_ok(ref, "mhc_collapse", rac);
            if (g_dry_run) { report("bw_mhc_collapse", "mhc_collapse", okc, 0.0, 1.0); }
            else {
                DevBuf dh(M * HN * 2), dpr(M * HC * 4), dx(M * N * 2);
                okc = okc && dh.upload(hh.data()) && dpr.upload(hpre_ref.data());
                RadTensor bt[] = { make_2d(dh.ptr, RAD_BF16, M, HN), make_2d(dpr.ptr, RAD_F32, M, HC),
                                   make_2d(dx.ptr, RAD_BF16, M, N) };
                RadArgs ba { bt, 3, pc, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
                okc = okc && launch_bw_ok(bw, "bw_mhc_collapse", ba, s) && dx.download(hcx_bw.data());
                const double err = bf16_ulp_check(hcx_ref, hcx_bw, 2.0, 1e-4);
                report("bw_mhc_collapse", "mhc_collapse", okc && err <= 1.0, err, 1.0);
            }
        }
        /* mhc_head */
        {
            std::vector<float> hfn_h(HC * HN), hsc_h(HC, 0.25f), hbase_h(HC, 0.1f);
            for (auto& v : hfn_h) v = rand_f32(0.15f);
            std::vector<uint16_t> ho_ref(M * N, 0), ho_bw(M * N, 0);
            RadParam ph[] = { P_I("M", M), P_I("n", N), P_I("hc", HC), P_F("eps", 1e-6),
                              P_F("hc_eps", 1e-6), P_S("dtype", "bf16") };
            RadTensor rth[] = { make_2d(hh.data(), RAD_BF16, M, HN), make_2d(hfn_h.data(), RAD_F32, HC, HN),
                                make_1d(hsc_h.data(), RAD_F32, HC), make_1d(hbase_h.data(), RAD_F32, HC),
                                make_2d(ho_ref.data(), RAD_BF16, M, N) };
            RadArgs rah { rth, 5, ph, 6, nullptr, 0, nullptr, 0, 1, -1, 0 };
            bool okh = launch_ref_ok(ref, "mhc_head", rah);
            if (g_dry_run) { report("bw_mhc_head", "mhc_head", okh, 0.0, 1.0); }
            else {
                DevBuf dh(M * HN * 2), dfn(HC * HN * 4), dsc(HC * 4), db(HC * 4), dx(M * N * 2);
                okh = okh && dh.upload(hh.data()) && dfn.upload(hfn_h.data()) && dsc.upload(hsc_h.data()) && db.upload(hbase_h.data());
                RadTensor bt[] = { make_2d(dh.ptr, RAD_BF16, M, HN), make_2d(dfn.ptr, RAD_F32, HC, HN),
                                   make_1d(dsc.ptr, RAD_F32, HC), make_1d(db.ptr, RAD_F32, HC),
                                   make_2d(dx.ptr, RAD_BF16, M, N) };
                RadArgs ba { bt, 5, ph, 6, nullptr, 0, nullptr, 0, 1, -1, 0 };
                okh = okh && launch_bw_ok(bw, "bw_mhc_head", ba, s) && dx.download(ho_bw.data());
                const double err = bf16_ulp_check(ho_ref, ho_bw, 2.0, 1e-3);
                report("bw_mhc_head", "mhc_head", okh && err <= 1.0, err, 1.0);
            }
        }
    }
    /* stream_gate_add */
    {
        std::vector<uint16_t> hk(M * HN), ho_ref(M * HN, 0), ho_bw(M * HN, 0);
        std::vector<float> hw(HN);
        std::vector<int32_t> hmask = { 1, 0, 1, 1 };
        for (auto& v : hk) v = rad_f32_to_bf16(rand_f32(1.0f));
        for (auto& v : hw) v = 0.75f + rand_f32(0.2f);
        RadParam p[] = { P_I("M", M), P_I("n", N), P_I("hc", HC), P_F("eps", 1e-6),
                         P_F("gate_eps", 1e-6), P_S("dtype", "bf16") };
        RadTensor rt[] = { make_2d(hh.data(), RAD_BF16, M, HN), make_2d(hk.data(), RAD_BF16, M, HN),
                           make_2d(hx.data(), RAD_BF16, M, N), make_1d(hw.data(), RAD_F32, HN),
                           make_2d(ho_ref.data(), RAD_BF16, M, HN), make_1d(hmask.data(), RAD_I32, M) };
        RadArgs ra { rt, 6, p, 6, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "stream_gate_add", ra);
        /* Verify masked rows (hmask[r] != 0) copy h bit-for-bit and unmasked row 1 modifies h! */
        bool mask_ok_ref = true, unmasked_changed_ref = false;
        for (int64_t r = 0; r < M; ++r) {
            for (int64_t j = 0; j < HN; ++j) {
                if (hmask[r] != 0) {
                    if (ho_ref[r * HN + j] != hh[r * HN + j]) mask_ok_ref = false;
                } else if (ho_ref[r * HN + j] != hh[r * HN + j]) {
                    unmasked_changed_ref = true;
                }
            }
        }
        ok = ok && mask_ok_ref && unmasked_changed_ref;
        if (g_dry_run) { report("bw_stream_gate_add(mask)", "stream_gate_add", ok && (bw.find_kernel("bw_stream_gate_add") != nullptr), 0.0, 1.0); }
        else {
            DevBuf dh(M * HN * 2), dk(M * HN * 2), dv(M * N * 2), dw(HN * 4), dout(M * HN * 2), dm(M * 4);
            ok = ok && dh.upload(hh.data()) && dk.upload(hk.data()) && dv.upload(hx.data()) &&
                 dw.upload(hw.data()) && dm.upload(hmask.data());
            RadTensor bt[] = { make_2d(dh.ptr, RAD_BF16, M, HN), make_2d(dk.ptr, RAD_BF16, M, HN),
                               make_2d(dv.ptr, RAD_BF16, M, N), make_1d(dw.ptr, RAD_F32, HN),
                               make_2d(dout.ptr, RAD_BF16, M, HN), make_1d(dm.ptr, RAD_I32, M) };
            RadArgs ba { bt, 6, p, 6, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_stream_gate_add", ba, s) && dout.download(ho_bw.data());
            bool mask_ok_bw = true;
            for (int64_t r = 0; r < M; ++r)
                if (hmask[r] != 0)
                    for (int64_t j = 0; j < HN; ++j)
                        if (ho_bw[r * HN + j] != hh[r * HN + j]) mask_ok_bw = false;
            const double err = bf16_ulp_check(ho_ref, ho_bw, 2.0, 1e-3);
            report("bw_stream_gate_add(mask)", "stream_gate_add", ok && mask_ok_bw && err <= 1.0, err, 1.0);
        }
    }
}

/* ================================================================== 11. Wave B1: GDN & Conv1d */

void test_wave_b1_gdn(const LoadedPlugin& bw, const LoadedPlugin& ref, cudaStream_t s) {
    const int64_t S = 2, q_len = 4, M = S * q_len, Hk = 2, Hv = 4, K = 64, V = 64, W = 4, chunk = 64;
    const int64_t cdim = 2 * Hk * K + Hv * V;
    const RadTensor empty {};

    std::vector<uint16_t> hx(M * cdim), hcw(cdim * W), ha(M * Hv), hb(M * Hv), hz(M * Hv * V);
    std::vector<float> hAlog(Hv), hdtb(Hv), hnw(V);
    for (auto& v : hx)    v = rad_f32_to_bf16(rand_f32(0.5f));
    for (auto& v : hcw)   v = rad_f32_to_bf16(rand_f32(0.4f));
    for (auto& v : ha)    v = rad_f32_to_bf16(rand_f32(0.5f));
    for (auto& v : hb)    v = rad_f32_to_bf16(rand_f32(0.5f));
    for (auto& v : hz)    v = rad_f32_to_bf16(rand_f32(0.5f));
    for (auto& v : hAlog) v = -1.5f + rand_f32(0.3f);
    for (auto& v : hdtb)  v = -0.5f + rand_f32(0.3f);
    for (auto& v : hnw)   v = 0.8f + rand_f32(0.2f);
    std::vector<int32_t> hcu = { 0, static_cast<int32_t>(q_len), static_cast<int32_t>(M) };

    /* 11a. gdn_conv_prep -> gdn_kkt_solve -> gdn_chunk_scan */
    std::vector<uint16_t> hq_ref(M * Hk * K, 0), hk_ref(M * Hk * K, 0), hv_ref(M * Hv * V, 0);
    std::vector<float>    hg_ref(M * Hv, 0), hbe_ref(M * Hv, 0);
    {
        std::vector<uint16_t> hcs_ref(S * cdim * (W - 1), 0), hcs_bw(S * cdim * (W - 1), 0);
        std::vector<int32_t>  hcidx = { 0, 1 }, hhini = { 0, 0 };
        std::vector<uint16_t> hq_bw(M * Hk * K, 0), hk_bw(M * Hk * K, 0), hv_bw(M * Hv * V, 0);
        std::vector<float>    hg_bw(M * Hv, 0), hbe_bw(M * Hv, 0);
        RadParam p[] = { P_I("M", M), P_I("head_k", K), P_I("head_v", V), P_I("chunk", chunk), P_I("conv_width", W) };
        RadTensor rt[] = { make_2d(hx.data(), RAD_BF16, M, cdim), make_2d(hcw.data(), RAD_BF16, cdim, W), empty,
                           make_1d(hAlog.data(), RAD_F32, Hv), make_1d(hdtb.data(), RAD_F32, Hv),
                           make_3d(hcs_ref.data(), RAD_BF16, S, cdim, W - 1), make_1d(hcu.data(), RAD_I32, S + 1),
                           make_2d(ha.data(), RAD_BF16, M, Hv), make_2d(hb.data(), RAD_BF16, M, Hv),
                           make_1d(hcidx.data(), RAD_I32, S), make_1d(hhini.data(), RAD_I32, S),
                           make_3d(hq_ref.data(), RAD_BF16, M, Hk, K), make_3d(hk_ref.data(), RAD_BF16, M, Hk, K),
                           make_3d(hv_ref.data(), RAD_BF16, M, Hv, V), make_2d(hg_ref.data(), RAD_F32, M, Hv),
                           make_2d(hbe_ref.data(), RAD_F32, M, Hv) };
        RadArgs ra { rt, 16, p, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "gdn_conv_prep", ra);
        if (g_dry_run) { report("bw_gdn_conv_prep", "gdn_conv_prep", ok, 0.0, 1.0); }
        else {
            DevBuf dx(hx.size() * 2), dw(hcw.size() * 2), dAl(Hv * 4), ddt(Hv * 4), dcs(hcs_bw.size() * 2),
                   dcu((S + 1) * 4), da(ha.size() * 2), db(hb.size() * 2), dci(S * 4), dhi(S * 4),
                   dq(hq_bw.size() * 2), dk(hk_bw.size() * 2), dv(hv_bw.size() * 2), dg(hg_bw.size() * 4), dbe(hbe_bw.size() * 4);
            ok = ok && dx.upload(hx.data()) && dw.upload(hcw.data()) && dAl.upload(hAlog.data()) && ddt.upload(hdtb.data()) &&
                 dcs.upload(hcs_bw.data()) && dcu.upload(hcu.data()) && da.upload(ha.data()) && db.upload(hb.data()) &&
                 dci.upload(hcidx.data()) && dhi.upload(hhini.data());
            RadTensor bt[] = { make_2d(dx.ptr, RAD_BF16, M, cdim), make_2d(dw.ptr, RAD_BF16, cdim, W), empty,
                               make_1d(dAl.ptr, RAD_F32, Hv), make_1d(ddt.ptr, RAD_F32, Hv),
                               make_3d(dcs.ptr, RAD_BF16, S, cdim, W - 1), make_1d(dcu.ptr, RAD_I32, S + 1),
                               make_2d(da.ptr, RAD_BF16, M, Hv), make_2d(db.ptr, RAD_BF16, M, Hv),
                               make_1d(dci.ptr, RAD_I32, S), make_1d(dhi.ptr, RAD_I32, S),
                               make_3d(dq.ptr, RAD_BF16, M, Hk, K), make_3d(dk.ptr, RAD_BF16, M, Hk, K),
                               make_3d(dv.ptr, RAD_BF16, M, Hv, V), make_2d(dg.ptr, RAD_F32, M, Hv),
                               make_2d(dbe.ptr, RAD_F32, M, Hv) };
            RadArgs ba { bt, 16, p, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_gdn_conv_prep", ba, s) && dq.download(hq_bw.data()) &&
                 dk.download(hk_bw.data()) && dv.download(hv_bw.data()) && dg.download(hg_bw.data()) &&
                 dbe.download(hbe_bw.data()) && dcs.download(hcs_bw.data());
            const double eq = std::max({ bf16_ulp_check(hq_ref, hq_bw, 2.0, 1e-3),
                                         bf16_ulp_check(hk_ref, hk_bw, 2.0, 1e-3),
                                         bf16_ulp_check(hv_ref, hv_bw, 2.0, 1e-3),
                                         bf16_ulp_check(hcs_ref, hcs_bw, 1.0, 1e-4) });
            const double eg = std::max(max_abs_diff_f32(hg_ref, hg_bw), max_abs_diff_f32(hbe_ref, hbe_bw));
            report("bw_gdn_conv_prep", "gdn_conv_prep", ok && eq <= 1.0 && eg <= 1e-4, std::max(eq, eg * 1e4), 1.0);
        }
    }

    /* 11b. gdn_kkt_solve */
    std::vector<uint16_t> hA_ref(M * Hv * chunk, 0), hA_bw(M * Hv * chunk, 0);
    {
        RadParam p[] = { P_I("M", M), P_I("head_k", K), P_I("chunk", chunk) };
        RadTensor rt[] = { make_3d(hk_ref.data(), RAD_BF16, M, Hk, K), make_2d(hbe_ref.data(), RAD_F32, M, Hv),
                           make_2d(hg_ref.data(), RAD_F32, M, Hv), make_1d(hcu.data(), RAD_I32, S + 1),
                           make_3d(hA_ref.data(), RAD_BF16, M, Hv, chunk) };
        RadArgs ra { rt, 5, p, 3, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "gdn_kkt_solve", ra);
        if (g_dry_run) { report("bw_gdn_kkt_solve", "gdn_kkt_solve", ok, 0.0, 1.0); }
        else {
            DevBuf dk(hk_ref.size() * 2), dbe(hbe_ref.size() * 4), dg(hg_ref.size() * 4), dcu((S + 1) * 4), dA(hA_bw.size() * 2);
            ok = ok && dk.upload(hk_ref.data()) && dbe.upload(hbe_ref.data()) && dg.upload(hg_ref.data()) && dcu.upload(hcu.data());
            RadTensor bt[] = { make_3d(dk.ptr, RAD_BF16, M, Hk, K), make_2d(dbe.ptr, RAD_F32, M, Hv),
                               make_2d(dg.ptr, RAD_F32, M, Hv), make_1d(dcu.ptr, RAD_I32, S + 1),
                               make_3d(dA.ptr, RAD_BF16, M, Hv, chunk) };
            RadArgs ba { bt, 5, p, 3, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_gdn_kkt_solve", ba, s) && dA.download(hA_bw.data());
            const double err = bf16_ulp_check(hA_ref, hA_bw, 2.0, 1e-3);
            report("bw_gdn_kkt_solve", "gdn_kkt_solve", ok && err <= 1.0, err, 1.0);
        }
    }

    /* 11c. gdn_chunk_scan */
    {
        std::vector<float> hh0(S * Hv * V * K), hht_ref(S * Hv * V * K, 0), hht_bw(S * Hv * V * K, 0);
        for (auto& v : hh0) v = rand_f32(0.1f);
        std::vector<uint16_t> ho_ref(M * Hv * V, 0), ho_bw(M * Hv * V, 0);
        std::vector<int32_t>  hsidx = { 0, 1 };
        RadParam p[] = { P_I("M", M), P_I("head_k", K), P_I("head_v", V), P_I("chunk", chunk), P_F("scale", 0.125) };
        RadTensor rt[] = { make_3d(hq_ref.data(), RAD_BF16, M, Hk, K), make_3d(hk_ref.data(), RAD_BF16, M, Hk, K),
                           make_3d(hv_ref.data(), RAD_BF16, M, Hv, V), make_3d(hA_ref.data(), RAD_BF16, M, Hv, chunk),
                           make_2d(hg_ref.data(), RAD_F32, M, Hv), make_2d(hbe_ref.data(), RAD_F32, M, Hv),
                           make_4d(hh0.data(), RAD_F32, S, Hv, V, K), make_1d(hcu.data(), RAD_I32, S + 1),
                           make_3d(ho_ref.data(), RAD_BF16, M, Hv, V), make_4d(hht_ref.data(), RAD_F32, S, Hv, V, K),
                           make_1d(hsidx.data(), RAD_I32, S) };
        RadArgs ra { rt, 11, p, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "gdn_chunk_scan", ra);
        if (g_dry_run) { report("bw_gdn_chunk_scan", "gdn_chunk_scan", ok, 0.0, 1.0); }
        else {
            DevBuf dq(hq_ref.size() * 2), dk(hk_ref.size() * 2), dv(hv_ref.size() * 2), dA(hA_ref.size() * 2),
                   dg(hg_ref.size() * 4), dbe(hbe_ref.size() * 4), dh0(hh0.size() * 4), dcu((S + 1) * 4),
                   do_(ho_bw.size() * 2), dht(hht_bw.size() * 4), dsi(S * 4);
            ok = ok && dq.upload(hq_ref.data()) && dk.upload(hk_ref.data()) && dv.upload(hv_ref.data()) &&
                 dA.upload(hA_ref.data()) && dg.upload(hg_ref.data()) && dbe.upload(hbe_ref.data()) &&
                 dh0.upload(hh0.data()) && dcu.upload(hcu.data()) && dsi.upload(hsidx.data());
            RadTensor bt[] = { make_3d(dq.ptr, RAD_BF16, M, Hk, K), make_3d(dk.ptr, RAD_BF16, M, Hk, K),
                               make_3d(dv.ptr, RAD_BF16, M, Hv, V), make_3d(dA.ptr, RAD_BF16, M, Hv, chunk),
                               make_2d(dg.ptr, RAD_F32, M, Hv), make_2d(dbe.ptr, RAD_F32, M, Hv),
                               make_4d(dh0.ptr, RAD_F32, S, Hv, V, K), make_1d(dcu.ptr, RAD_I32, S + 1),
                               make_3d(do_.ptr, RAD_BF16, M, Hv, V), make_4d(dht.ptr, RAD_F32, S, Hv, V, K),
                               make_1d(dsi.ptr, RAD_I32, S) };
            RadArgs ba { bt, 11, p, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_gdn_chunk_scan", ba, s) && do_.download(ho_bw.data()) && dht.download(hht_bw.data());
            const double eo = bf16_ulp_check(ho_ref, ho_bw, 3.0, 2e-3);
            const double es = max_abs_diff_f32(hht_ref, hht_bw);
            report("bw_gdn_chunk_scan", "gdn_chunk_scan", ok && eo <= 1.0 && es <= 1e-3, std::max(eo, es * 1e3), 1.0);
        }
    }

    /* 11c-extra. Multi-chunk slen=70 (> chunk=64) + cu[0]=2 > 0 + K=V=128 + state_fp16=1! */
    {
        const int64_t K128 = 128, V128 = 128, Hk2 = 1, Hv2 = 2, beg = 2, slen = 70, M2 = beg + slen;
        const int64_t cdim2 = 2 * Hk2 * K128 + Hv2 * V128;
        std::vector<uint16_t> x2(M2 * cdim2), cw2(cdim2 * W), a2(M2 * Hv2), b2(M2 * Hv2);
        std::vector<float> Al2(Hv2, -1.2f), dt2(Hv2, -0.4f);
        for (auto& v : x2)  v = rad_f32_to_bf16(rand_f32(0.4f));
        for (auto& v : cw2) v = rad_f32_to_bf16(rand_f32(0.3f));
        for (auto& v : a2)  v = rad_f32_to_bf16(rand_f32(0.4f));
        for (auto& v : b2)  v = rad_f32_to_bf16(rand_f32(0.4f));
        std::vector<int32_t> cu2 = { static_cast<int32_t>(beg), static_cast<int32_t>(M2) };
        std::vector<int32_t> ci2 = { 0 }, hi2 = { 0 };
        std::vector<uint16_t> cs2_r(cdim2 * (W - 1), 0), cs2_b(cdim2 * (W - 1), 0);
        std::vector<uint16_t> q2_r(M2 * Hk2 * K128, 0), k2_r(M2 * Hk2 * K128, 0), v2_r(M2 * Hv2 * V128, 0);
        std::vector<uint16_t> q2_b(M2 * Hk2 * K128, 0), k2_b(M2 * Hk2 * K128, 0), v2_b(M2 * Hv2 * V128, 0);
        std::vector<float> g2_r(M2 * Hv2, 0), be2_r(M2 * Hv2, 0), g2_b(M2 * Hv2, 0), be2_b(M2 * Hv2, 0);
        /* Poison rows [0..beg) so we verify cu[0] > 0 rows are untouched! */
        for (int64_t i = 0; i < beg * Hk2 * K128; ++i) { q2_r[i] = q2_b[i] = 0x3F80; k2_r[i] = k2_b[i] = 0x3F80; }
        RadParam pp2[] = { P_I("M", M2), P_I("head_k", K128), P_I("head_v", V128), P_I("chunk", chunk), P_I("conv_width", W) };
        RadTensor rtp2[] = { make_2d(x2.data(), RAD_BF16, M2, cdim2), make_2d(cw2.data(), RAD_BF16, cdim2, W), empty,
                             make_1d(Al2.data(), RAD_F32, Hv2), make_1d(dt2.data(), RAD_F32, Hv2),
                             make_3d(cs2_r.data(), RAD_BF16, 1, cdim2, W - 1), make_1d(cu2.data(), RAD_I32, 2),
                             make_2d(a2.data(), RAD_BF16, M2, Hv2), make_2d(b2.data(), RAD_BF16, M2, Hv2),
                             make_1d(ci2.data(), RAD_I32, 1), make_1d(hi2.data(), RAD_I32, 1),
                             make_3d(q2_r.data(), RAD_BF16, M2, Hk2, K128), make_3d(k2_r.data(), RAD_BF16, M2, Hk2, K128),
                             make_3d(v2_r.data(), RAD_BF16, M2, Hv2, V128), make_2d(g2_r.data(), RAD_F32, M2, Hv2),
                             make_2d(be2_r.data(), RAD_F32, M2, Hv2) };
        RadArgs rap2 { rtp2, 16, pp2, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok2 = launch_ref_ok(ref, "gdn_conv_prep", rap2);
        std::vector<uint16_t> A2_r(M2 * Hv2 * chunk, 0);
        RadParam pk2[] = { P_I("M", M2), P_I("head_k", K128), P_I("chunk", chunk) };
        RadTensor rtk2[] = { make_3d(k2_r.data(), RAD_BF16, M2, Hk2, K128), make_2d(be2_r.data(), RAD_F32, M2, Hv2),
                             make_2d(g2_r.data(), RAD_F32, M2, Hv2), make_1d(cu2.data(), RAD_I32, 2),
                             make_3d(A2_r.data(), RAD_BF16, M2, Hv2, chunk) };
        RadArgs rak2 { rtk2, 5, pk2, 3, nullptr, 0, nullptr, 0, 1, -1, 0 };
        ok2 = ok2 && launch_ref_ok(ref, "gdn_kkt_solve", rak2);

        std::vector<uint16_t> h0_f16(Hv2 * V128 * K128), ht_f16_r(Hv2 * V128 * K128, 0), ht_f16_b(Hv2 * V128 * K128, 0);
        for (auto& v : h0_f16) v = rad_f32_to_f16(rand_f32(0.05f));
        std::vector<uint16_t> o2_r(M2 * Hv2 * V128, 0), o2_b(M2 * Hv2 * V128, 0);
        RadParam ps2[] = { P_I("M", M2), P_I("head_k", K128), P_I("head_v", V128), P_I("chunk", chunk),
                           P_F("scale", 0.0883883476), P_I("state_fp16", 1) };
        RadTensor rts2[] = { make_3d(q2_r.data(), RAD_BF16, M2, Hk2, K128), make_3d(k2_r.data(), RAD_BF16, M2, Hk2, K128),
                             make_3d(v2_r.data(), RAD_BF16, M2, Hv2, V128), make_3d(A2_r.data(), RAD_BF16, M2, Hv2, chunk),
                             make_2d(g2_r.data(), RAD_F32, M2, Hv2), make_2d(be2_r.data(), RAD_F32, M2, Hv2),
                             make_4d(h0_f16.data(), RAD_F16, 1, Hv2, V128, K128), make_1d(cu2.data(), RAD_I32, 2),
                             make_3d(o2_r.data(), RAD_BF16, M2, Hv2, V128), make_4d(ht_f16_r.data(), RAD_F16, 1, Hv2, V128, K128),
                             make_1d(ci2.data(), RAD_I32, 1) };
        RadArgs ras2 { rts2, 11, ps2, 6, nullptr, 0, nullptr, 0, 1, -1, 0 };
        ok2 = ok2 && launch_ref_ok(ref, "gdn_chunk_scan", ras2);
        if (g_dry_run) {
            report("bw_gdn_chunk_scan(K128+slen70+cu0+fp16)", "gdn_chunk_scan", ok2 && (bw.find_kernel("bw_gdn_chunk_scan") != nullptr), 0.0, 1.0);
        } else {
            DevBuf dx(x2.size() * 2), dcw(cw2.size() * 2), dAl(Hv2 * 4), ddt(Hv2 * 4), dcs(cs2_b.size() * 2),
                   dcu(8), da(a2.size() * 2), db(b2.size() * 2), dci(4), dhi(4),
                   dq(q2_b.size() * 2), dk(k2_b.size() * 2), dv(v2_b.size() * 2), dg(g2_b.size() * 4), dbe(be2_b.size() * 4);
            ok2 = ok2 && dx.upload(x2.data()) && dcw.upload(cw2.data()) && dAl.upload(Al2.data()) && ddt.upload(dt2.data()) &&
                  dcs.upload(cs2_b.data()) && dcu.upload(cu2.data()) && da.upload(a2.data()) && db.upload(b2.data()) &&
                  dci.upload(ci2.data()) && dhi.upload(hi2.data()) && dq.upload(q2_b.data()) && dk.upload(k2_b.data());
            RadTensor btp2[] = { make_2d(dx.ptr, RAD_BF16, M2, cdim2), make_2d(dcw.ptr, RAD_BF16, cdim2, W), empty,
                                 make_1d(dAl.ptr, RAD_F32, Hv2), make_1d(ddt.ptr, RAD_F32, Hv2),
                                 make_3d(dcs.ptr, RAD_BF16, 1, cdim2, W - 1), make_1d(dcu.ptr, RAD_I32, 2),
                                 make_2d(da.ptr, RAD_BF16, M2, Hv2), make_2d(db.ptr, RAD_BF16, M2, Hv2),
                                 make_1d(dci.ptr, RAD_I32, 1), make_1d(dhi.ptr, RAD_I32, 1),
                                 make_3d(dq.ptr, RAD_BF16, M2, Hk2, K128), make_3d(dk.ptr, RAD_BF16, M2, Hk2, K128),
                                 make_3d(dv.ptr, RAD_BF16, M2, Hv2, V128), make_2d(dg.ptr, RAD_F32, M2, Hv2),
                                 make_2d(dbe.ptr, RAD_F32, M2, Hv2) };
            RadArgs bap2 { btp2, 16, pp2, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok2 = ok2 && launch_bw_ok(bw, "bw_gdn_conv_prep", bap2, s) && dq.download(q2_b.data()) && dk.download(k2_b.data());
            /* Verify cu[0]=2 skipped rows 0..1 completely! */
            bool cu0_ok = true;
            for (int64_t i = 0; i < beg * Hk2 * K128; ++i)
                if (q2_b[i] != 0x3F80 || k2_b[i] != 0x3F80) cu0_ok = false;

            DevBuf dA(A2_r.size() * 2), dh0(h0_f16.size() * 2), do_(o2_b.size() * 2), dht(ht_f16_b.size() * 2);
            ok2 = ok2 && dA.upload(A2_r.data()) && dh0.upload(h0_f16.data());
            RadTensor bts2[] = { make_3d(dq.ptr, RAD_BF16, M2, Hk2, K128), make_3d(dk.ptr, RAD_BF16, M2, Hk2, K128),
                                 make_3d(dv.ptr, RAD_BF16, M2, Hv2, V128), make_3d(dA.ptr, RAD_BF16, M2, Hv2, chunk),
                                 make_2d(dg.ptr, RAD_F32, M2, Hv2), make_2d(dbe.ptr, RAD_F32, M2, Hv2),
                                 make_4d(dh0.ptr, RAD_F16, 1, Hv2, V128, K128), make_1d(dcu.ptr, RAD_I32, 2),
                                 make_3d(do_.ptr, RAD_BF16, M2, Hv2, V128), make_4d(dht.ptr, RAD_F16, 1, Hv2, V128, K128),
                                 make_1d(dci.ptr, RAD_I32, 1) };
            RadArgs bas2 { bts2, 11, ps2, 6, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok2 = ok2 && launch_bw_ok(bw, "bw_gdn_chunk_scan", bas2, s) && do_.download(o2_b.data()) && dht.download(ht_f16_b.data());
            /* Check rows [beg..M2) of output + fp16 final state! */
            std::vector<uint16_t> o2_rs(o2_r.begin() + beg * Hv2 * V128, o2_r.end());
            std::vector<uint16_t> o2_bs(o2_b.begin() + beg * Hv2 * V128, o2_b.end());
            const double eo = bf16_ulp_check(o2_rs, o2_bs, 4.0, 3e-3);
            std::vector<float> fht_r(ht_f16_r.size()), fht_b(ht_f16_b.size());
            for (size_t i = 0; i < ht_f16_r.size(); ++i) {
                fht_r[i] = rad_f16_to_f32(ht_f16_r[i]);
                fht_b[i] = rad_f16_to_f32(ht_f16_b[i]);
            }
            const double es = f32_rel_check(fht_r, fht_b, 2e-2, 2e-3);
            const double worst = std::max(eo, es);
            report("bw_gdn_chunk_scan(K128+slen70+cu0+fp16)", "gdn_chunk_scan", ok2 && cu0_ok && worst <= 1.0, worst, 1.0);
        }
    }

    /* 11d. gdn_conv_update & gdn_conv_update_tree */
    const int64_t sl = W - 2 + q_len;
    std::vector<uint16_t> hcs0(S * cdim * sl);
    for (auto& v : hcs0) v = rad_f32_to_bf16(rand_f32(0.4f));
    std::vector<int32_t> hcidx = { 0, 1 }, hnacc = { 1, 1 };
    std::vector<int32_t> hpar = { -1, 0, 0, 1, -1, 0, 1, 1 }; /* branching tree! */
    for (int is_tree = 0; is_tree < 2; ++is_tree) {
        std::vector<uint16_t> hcs_ref = hcs0, hcs_bw = hcs0;
        std::vector<uint16_t> hq1(M * Hk * K, 0), hk1(M * Hk * K, 0), hv1(M * Hv * V, 0);
        std::vector<uint16_t> hq2(M * Hk * K, 0), hk2(M * Hk * K, 0), hv2(M * Hv * V, 0);
        const char* op = is_tree ? "gdn_conv_update_tree" : "gdn_conv_update";
        const char* kn = is_tree ? "bw_gdn_conv_update_tree" : "bw_gdn_conv_update";
        RadParam p[] = { P_I("q_len", q_len), P_I("head_k", K), P_I("head_v", V), P_I("conv_width", W) };
        RadTensor rt[] = { make_2d(hx.data(), RAD_BF16, M, cdim), make_2d(hcw.data(), RAD_BF16, cdim, W), empty,
                           make_3d(hcs_ref.data(), RAD_BF16, S, cdim, sl), make_1d(hcidx.data(), RAD_I32, S),
                           make_1d(hnacc.data(), RAD_I32, S), make_1d(hcu.data(), RAD_I32, S + 1),
                           make_3d(hq1.data(), RAD_BF16, M, Hk, K), make_3d(hk1.data(), RAD_BF16, M, Hk, K),
                           make_3d(hv1.data(), RAD_BF16, M, Hv, V), make_1d(hpar.data(), RAD_I32, M) };
        RadArgs ra { rt, is_tree ? 11 : 10, p, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, op, ra);
        if (g_dry_run) { report(kn, op, ok, 0.0, 1.0); }
        else {
            DevBuf dx(hx.size() * 2), dw(hcw.size() * 2), dcs(hcs_bw.size() * 2), dci(S * 4), dna(S * 4), dcu((S + 1) * 4),
                   dq(hq2.size() * 2), dk(hk2.size() * 2), dv(hv2.size() * 2), dpar(M * 4);
            ok = ok && dx.upload(hx.data()) && dw.upload(hcw.data()) && dcs.upload(hcs_bw.data()) &&
                 dci.upload(hcidx.data()) && dna.upload(hnacc.data()) && dcu.upload(hcu.data()) && dpar.upload(hpar.data());
            RadTensor bt[] = { make_2d(dx.ptr, RAD_BF16, M, cdim), make_2d(dw.ptr, RAD_BF16, cdim, W), empty,
                               make_3d(dcs.ptr, RAD_BF16, S, cdim, sl), make_1d(dci.ptr, RAD_I32, S),
                               make_1d(dna.ptr, RAD_I32, S), make_1d(dcu.ptr, RAD_I32, S + 1),
                               make_3d(dq.ptr, RAD_BF16, M, Hk, K), make_3d(dk.ptr, RAD_BF16, M, Hk, K),
                               make_3d(dv.ptr, RAD_BF16, M, Hv, V), make_1d(dpar.ptr, RAD_I32, M) };
            RadArgs ba { bt, is_tree ? 11 : 10, p, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, kn, ba, s) && dq.download(hq2.data()) && dk.download(hk2.data()) &&
                 dv.download(hv2.data()) && dcs.download(hcs_bw.data());
            const double err = std::max({ bf16_ulp_check(hq1, hq2, 2.0, 1e-3),
                                          bf16_ulp_check(hk1, hk2, 2.0, 1e-3),
                                          bf16_ulp_check(hv1, hv2, 2.0, 1e-3),
                                          bf16_ulp_check(hcs_ref, hcs_bw, 1.0, 1e-4) });
            report(kn, op, ok && err <= 1.0, err, 1.0);
        }
    }

    /* 11e. gdn_recurrent_update & gdn_recurrent_update_tree (per_candidate + anchor) */
    for (int is_tree = 0; is_tree < 2; ++is_tree) {
        const int64_t nslot = S * q_len;
        std::vector<float> hst0(nslot * Hv * V * K);
        for (auto& v : hst0) v = rand_f32(0.1f);
        std::vector<float> hst_ref = hst0, hst_bw = hst0;
        std::vector<int32_t> hsidx(S * q_len);
        for (int64_t i = 0; i < S * q_len; ++i) hsidx[i] = static_cast<int32_t>(i);
        std::vector<uint16_t> ho_ref(M * Hv * V, 0), ho_bw(M * Hv * V, 0);
        const char* op = is_tree ? "gdn_recurrent_update_tree" : "gdn_recurrent_update";
        const char* kn = is_tree ? "bw_gdn_recurrent_update_tree" : "bw_gdn_recurrent_update";
        RadParam p[] = { P_I("q_len", q_len), P_I("head_k", K), P_I("head_v", V), P_I("n_head_v", Hv),
                         P_F("scale", 0.125), P_F("eps", 1e-6), P_S("act", "silu"), P_S("state_form", "per_candidate") };
        RadTensor rt[] = { make_3d(hq_ref.data(), RAD_BF16, M, Hk, K), make_3d(hk_ref.data(), RAD_BF16, M, Hk, K),
                           make_3d(hv_ref.data(), RAD_BF16, M, Hv, V), make_2d(ha.data(), RAD_BF16, M, Hv),
                           make_2d(hb.data(), RAD_BF16, M, Hv), make_1d(hAlog.data(), RAD_F32, Hv),
                           make_1d(hdtb.data(), RAD_F32, Hv), make_4d(hst_ref.data(), RAD_F32, nslot, Hv, V, K),
                           make_2d(hsidx.data(), RAD_I32, S, q_len), make_1d(hnacc.data(), RAD_I32, S),
                           make_1d(hcu.data(), RAD_I32, S + 1), make_3d(hz.data(), RAD_BF16, M, Hv, V),
                           make_1d(hnw.data(), RAD_F32, V), make_3d(ho_ref.data(), RAD_BF16, M, Hv, V),
                           empty, empty, make_1d(hpar.data(), RAD_I32, M) };
        RadArgs ra { rt, is_tree ? 17 : 16, p, 8, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, op, ra);
        if (g_dry_run) { report(kn, op, ok, 0.0, 1.0); }
        else {
            DevBuf dq(hq_ref.size() * 2), dk(hk_ref.size() * 2), dv(hv_ref.size() * 2), da(ha.size() * 2), db(hb.size() * 2),
                   dAl(Hv * 4), ddt(Hv * 4), dst(hst_bw.size() * 4), dsi(hsidx.size() * 4), dna(S * 4), dcu((S + 1) * 4),
                   dz(hz.size() * 2), dnw(V * 4), do_(ho_bw.size() * 2), dpar(M * 4);
            ok = ok && dq.upload(hq_ref.data()) && dk.upload(hk_ref.data()) && dv.upload(hv_ref.data()) &&
                 da.upload(ha.data()) && db.upload(hb.data()) && dAl.upload(hAlog.data()) && ddt.upload(hdtb.data()) &&
                 dst.upload(hst_bw.data()) && dsi.upload(hsidx.data()) && dna.upload(hnacc.data()) &&
                 dcu.upload(hcu.data()) && dz.upload(hz.data()) && dnw.upload(hnw.data()) && dpar.upload(hpar.data());
            RadTensor bt[] = { make_3d(dq.ptr, RAD_BF16, M, Hk, K), make_3d(dk.ptr, RAD_BF16, M, Hk, K),
                               make_3d(dv.ptr, RAD_BF16, M, Hv, V), make_2d(da.ptr, RAD_BF16, M, Hv),
                               make_2d(db.ptr, RAD_BF16, M, Hv), make_1d(dAl.ptr, RAD_F32, Hv),
                               make_1d(ddt.ptr, RAD_F32, Hv), make_4d(dst.ptr, RAD_F32, nslot, Hv, V, K),
                               make_2d(dsi.ptr, RAD_I32, S, q_len), make_1d(dna.ptr, RAD_I32, S),
                               make_1d(dcu.ptr, RAD_I32, S + 1), make_3d(dz.ptr, RAD_BF16, M, Hv, V),
                               make_1d(dnw.ptr, RAD_F32, V), make_3d(do_.ptr, RAD_BF16, M, Hv, V),
                               empty, empty, make_1d(dpar.ptr, RAD_I32, M) };
            RadArgs ba { bt, is_tree ? 17 : 16, p, 8, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, kn, ba, s) && do_.download(ho_bw.data()) && dst.download(hst_bw.data());
            const double eo = bf16_ulp_check(ho_ref, ho_bw, 3.0, 2e-3);
            const double es = max_abs_diff_f32(hst_ref, hst_bw);
            report(kn, op, ok && eo <= 1.0 && es <= 1e-3, std::max(eo, es * 1e3), 1.0);
        }
    }

    /* 11e-extra. gdn_recurrent_update(anchor, chain & tree, na=0 & na=2, RAD_F8E4M3 o_q/o_scale, + tmax host reject!) */
    for (int is_tree = 0; is_tree < 2; ++is_tree) {
        const int64_t nslot = S * 2; /* each sequence gets 1 anchor slot + 1 factor slot */
        std::vector<float> hst0(nslot * Hv * V * K, 0.0f);
        for (int64_t sn = 0; sn < S; ++sn) {
            /* Populate anchor slot (2*sn) with initial state; leave factor slot (2*sn+1) zeroed on step 1! */
            for (int64_t j = 0; j < Hv * V * K; ++j)
                hst0[(2 * sn) * Hv * V * K + j] = rand_f32(0.08f);
        }
        std::vector<float> hst_ref = hst0, hst_bw = hst0;
        /* state_idx[S, 6]: cols 0..2 = anchor (2*sn), cols 3..5 = factor (2*sn+1). */
        std::vector<int32_t> hsidx(S * 6, 0);
        for (int64_t sn = 0; sn < S; ++sn) {
            hsidx[sn * 6 + 0] = hsidx[sn * 6 + 1] = hsidx[sn * 6 + 2] = static_cast<int32_t>(2 * sn);
            hsidx[sn * 6 + 3] = hsidx[sn * 6 + 4] = hsidx[sn * 6 + 5] = static_cast<int32_t>(2 * sn + 1);
        }
        /* Step 1: na={0, 0} records factors; Step 2: na={0, 2} replays seq 1's 2 accepted factors (testing BOTH na=0 & na>0!). */
        std::vector<int32_t> na_step1 = { 0, 0 }, na_step2 = { 0, 2 };
        std::vector<uint16_t> ho_ref(M * Hv * V, 0), ho_bw(M * Hv * V, 0);
        std::vector<uint8_t>  hoq_ref(M * Hv * V, 0), hoq_bw(M * Hv * V, 0);
        std::vector<float>    hosc_ref(M * Hv, 0), hosc_bw(M * Hv, 0);
        const char* op = is_tree ? "gdn_recurrent_update_tree" : "gdn_recurrent_update";
        const char* kn = is_tree ? "bw_gdn_recurrent_update_tree" : "bw_gdn_recurrent_update";
        RadParam p[] = { P_I("q_len", q_len), P_I("head_k", K), P_I("head_v", V), P_I("n_head_v", Hv),
                         P_F("scale", 0.125), P_F("eps", 1e-6), P_S("act", "silu"), P_S("state_form", "anchor") };
        bool ok = true;
        for (int step = 0; step < 2; ++step) {
            auto& hna = (step == 0) ? na_step1 : na_step2;
            RadTensor rt[] = { make_3d(hq_ref.data(), RAD_BF16, M, Hk, K), make_3d(hk_ref.data(), RAD_BF16, M, Hk, K),
                               make_3d(hv_ref.data(), RAD_BF16, M, Hv, V), make_2d(ha.data(), RAD_BF16, M, Hv),
                               make_2d(hb.data(), RAD_BF16, M, Hv), make_1d(hAlog.data(), RAD_F32, Hv),
                               make_1d(hdtb.data(), RAD_F32, Hv), make_4d(hst_ref.data(), RAD_F32, nslot, Hv, V, K),
                               make_2d(hsidx.data(), RAD_I32, S, 6), make_1d(hna.data(), RAD_I32, S),
                               make_1d(hcu.data(), RAD_I32, S + 1), make_3d(hz.data(), RAD_BF16, M, Hv, V),
                               make_1d(hnw.data(), RAD_F32, V), make_3d(ho_ref.data(), RAD_BF16, M, Hv, V),
                               make_2d(hoq_ref.data(), RAD_F8E4M3, M, Hv * V),
                               make_2d(hosc_ref.data(), RAD_F32, M, Hv),
                               make_1d(hpar.data(), RAD_I32, M) };
            RadArgs ra { rt, is_tree ? 17 : 16, p, 8, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_ref_ok(ref, op, ra);
        }
        const std::string lbl = std::string(kn) + "(anchor+fp8oq)";
        if (g_dry_run) {
            const RadKernelInfo* kb = bw.find_kernel(kn);
            ok = ok && (kb != nullptr);
            report(lbl.c_str(), op, ok, 0.0, 1.0);
        } else {
            DevBuf dq(hq_ref.size() * 2), dk(hk_ref.size() * 2), dv(hv_ref.size() * 2), da(ha.size() * 2), db(hb.size() * 2),
                   dAl(Hv * 4), ddt(Hv * 4), dst(hst_bw.size() * 4), dsi(hsidx.size() * 4), dna(S * 4), dcu((S + 1) * 4),
                   dz(hz.size() * 2), dnw(V * 4), do_(ho_bw.size() * 2), doq(hoq_bw.size()), dosc(hosc_bw.size() * 4), dpar(M * 4);
            ok = ok && dq.upload(hq_ref.data()) && dk.upload(hk_ref.data()) && dv.upload(hv_ref.data()) &&
                 da.upload(ha.data()) && db.upload(hb.data()) && dAl.upload(hAlog.data()) && ddt.upload(hdtb.data()) &&
                 dst.upload(hst_bw.data()) && dsi.upload(hsidx.data()) &&
                 dcu.upload(hcu.data()) && dz.upload(hz.data()) && dnw.upload(hnw.data()) && dpar.upload(hpar.data());
            for (int step = 0; step < 2; ++step) {
                auto& hna = (step == 0) ? na_step1 : na_step2;
                ok = ok && dna.upload(hna.data());
                RadTensor bt[] = { make_3d(dq.ptr, RAD_BF16, M, Hk, K), make_3d(dk.ptr, RAD_BF16, M, Hk, K),
                                   make_3d(dv.ptr, RAD_BF16, M, Hv, V), make_2d(da.ptr, RAD_BF16, M, Hv),
                                   make_2d(db.ptr, RAD_BF16, M, Hv), make_1d(dAl.ptr, RAD_F32, Hv),
                                   make_1d(ddt.ptr, RAD_F32, Hv), make_4d(dst.ptr, RAD_F32, nslot, Hv, V, K),
                                   make_2d(dsi.ptr, RAD_I32, S, 6), make_1d(dna.ptr, RAD_I32, S),
                                   make_1d(dcu.ptr, RAD_I32, S + 1), make_3d(dz.ptr, RAD_BF16, M, Hv, V),
                                   make_1d(dnw.ptr, RAD_F32, V), make_3d(do_.ptr, RAD_BF16, M, Hv, V),
                                   make_2d(doq.ptr, RAD_F8E4M3, M, Hv * V),
                                   make_2d(dosc.ptr, RAD_F32, M, Hv),
                                   make_1d(dpar.ptr, RAD_I32, M) };
                RadArgs ba { bt, is_tree ? 17 : 16, p, 8, nullptr, 0, nullptr, 0, 1, -1, 0 };
                ok = ok && launch_bw_ok(bw, kn, ba, s);
            }
            ok = ok && do_.download(ho_bw.data()) && doq.download(hoq_bw.data()) &&
                 dosc.download(hosc_bw.data()) && dst.download(hst_bw.data());
            /* Verify host rejects malformed anchor state_idx width (< 6) with RAD_E_SHAPE,
             * while accepting ranged-band ceiling q_len = 2048 when runtime cu is valid! */
            if (is_tree == 0) {
                const RadKernelInfo* kb = bw.find_kernel(kn);
                RadParam p_bad[] = { P_I("q_len", q_len), P_I("head_k", K), P_I("head_v", V), P_I("n_head_v", Hv),
                                     P_F("scale", 0.125), P_F("eps", 1e-6), P_S("act", "silu"), P_S("state_form", "anchor") };
                RadTensor bt_bad[] = { make_3d(dq.ptr, RAD_BF16, M, Hk, K), make_3d(dk.ptr, RAD_BF16, M, Hk, K),
                                       make_3d(dv.ptr, RAD_BF16, M, Hv, V), make_2d(da.ptr, RAD_BF16, M, Hv),
                                       make_2d(db.ptr, RAD_BF16, M, Hv), make_1d(dAl.ptr, RAD_F32, Hv),
                                       make_1d(ddt.ptr, RAD_F32, Hv), make_4d(dst.ptr, RAD_F32, nslot, Hv, V, K),
                                       make_2d(dsi.ptr, RAD_I32, S, 5), make_1d(dna.ptr, RAD_I32, S),
                                       make_1d(dcu.ptr, RAD_I32, S + 1), make_3d(dz.ptr, RAD_BF16, M, Hv, V),
                                       make_1d(dnw.ptr, RAD_F32, V), make_3d(do_.ptr, RAD_BF16, M, Hv, V),
                                       empty, empty };
                RadArgs ba_bad { bt_bad, 16, p_bad, 8, nullptr, 0, nullptr, 0, 1, -1, 0 };
                ok = ok && kb && kb->launch && (kb->launch(&ba_bad, reinterpret_cast<RadStream>(s)) == RAD_E_SHAPE);

                RadParam p_ceil[] = { P_I("q_len", 2048), P_I("head_k", K), P_I("head_v", V), P_I("n_head_v", Hv),
                                      P_F("scale", 0.125), P_F("eps", 1e-6), P_S("act", "silu"), P_S("state_form", "anchor") };
                RadTensor bt_ceil[] = { make_3d(dq.ptr, RAD_BF16, M, Hk, K), make_3d(dk.ptr, RAD_BF16, M, Hk, K),
                                        make_3d(dv.ptr, RAD_BF16, M, Hv, V), make_2d(da.ptr, RAD_BF16, M, Hv),
                                        make_2d(db.ptr, RAD_BF16, M, Hv), make_1d(dAl.ptr, RAD_F32, Hv),
                                        make_1d(ddt.ptr, RAD_F32, Hv), make_4d(dst.ptr, RAD_F32, nslot, Hv, V, K),
                                        make_2d(dsi.ptr, RAD_I32, S, 6), make_1d(dna.ptr, RAD_I32, S),
                                        make_1d(dcu.ptr, RAD_I32, S + 1), make_3d(dz.ptr, RAD_BF16, M, Hv, V),
                                        make_1d(dnw.ptr, RAD_F32, V), make_3d(do_.ptr, RAD_BF16, M, Hv, V),
                                        empty, empty };
                RadArgs ba_ceil { bt_ceil, 16, p_ceil, 8, nullptr, 0, nullptr, 0, 1, -1, 0 };
                ok = ok && launch_bw_ok(bw, kn, ba_ceil, s);
            }
            const double eo = bf16_ulp_check(ho_ref, ho_bw, 3.0, 2e-3);
            const double es = max_abs_diff_f32(hst_ref, hst_bw);
            const double esc = f32_rel_check(hosc_ref, hosc_bw, 2e-2, 1e-4);
            std::vector<float> dq_r(M * Hv * V), dq_b(M * Hv * V);
            for (int64_t r = 0; r < M; ++r)
                for (int64_t h = 0; h < Hv; ++h)
                    for (int64_t e = 0; e < V; ++e) {
                        const size_t idx = static_cast<size_t>((r * Hv + h) * V + e);
                        dq_r[idx] = rad_fp8e4m3_to_f32(hoq_ref[idx]) * hosc_ref[static_cast<size_t>(r * Hv + h)];
                        dq_b[idx] = rad_fp8e4m3_to_f32(hoq_bw[idx])  * hosc_bw[static_cast<size_t>(r * Hv + h)];
                    }
            const double eq = f32_rel_check(dq_r, dq_b, 0.15, 2e-2);
            const double worst = std::max({ eo, es * 1e3, esc, eq });
            report(lbl.c_str(), op, ok && worst <= 1.0, worst, 1.0);
        }
    }

    /* 11f. gdn_conv_recurrent_update & gdn_conv_recurrent_update_tree (ZERO scratch!) */
    for (int is_tree = 0; is_tree < 2; ++is_tree) {
        const int64_t nslot = S * q_len;
        std::vector<uint16_t> hcs_ref = hcs0, hcs_bw = hcs0;
        std::vector<float> hst0(nslot * Hv * V * K);
        for (auto& v : hst0) v = rand_f32(0.1f);
        std::vector<float> hst_ref = hst0, hst_bw = hst0;
        std::vector<int32_t> hsidx(S * q_len);
        for (int64_t i = 0; i < S * q_len; ++i) hsidx[i] = static_cast<int32_t>(i);
        std::vector<uint16_t> ho_ref(M * Hv * V, 0), ho_bw(M * Hv * V, 0);
        const char* op = is_tree ? "gdn_conv_recurrent_update_tree" : "gdn_conv_recurrent_update";
        const char* kn = is_tree ? "bw_gdn_conv_recurrent_update_tree" : "bw_gdn_conv_recurrent_update";
        RadParam p[] = { P_I("q_len", q_len), P_I("head_k", K), P_I("head_v", V), P_I("conv_width", W),
                         P_I("n_head_v", Hv), P_F("scale", 0.125), P_F("eps", 1e-6),
                         P_S("act", "silu"), P_S("state_form", "per_candidate") };
        RadTensor rt[] = { make_2d(hx.data(), RAD_BF16, M, cdim), make_2d(hcw.data(), RAD_BF16, cdim, W), empty,
                           make_3d(hcs_ref.data(), RAD_BF16, S, cdim, sl), make_1d(hcidx.data(), RAD_I32, S),
                           make_2d(ha.data(), RAD_BF16, M, Hv), make_2d(hb.data(), RAD_BF16, M, Hv),
                           make_1d(hAlog.data(), RAD_F32, Hv), make_1d(hdtb.data(), RAD_F32, Hv),
                           make_4d(hst_ref.data(), RAD_F32, nslot, Hv, V, K), make_2d(hsidx.data(), RAD_I32, S, q_len),
                           make_1d(hnacc.data(), RAD_I32, S), make_1d(hcu.data(), RAD_I32, S + 1),
                           make_3d(hz.data(), RAD_BF16, M, Hv, V), make_1d(hnw.data(), RAD_F32, V),
                           make_3d(ho_ref.data(), RAD_BF16, M, Hv, V), empty, empty, make_1d(hpar.data(), RAD_I32, M) };
        RadArgs ra { rt, is_tree ? 19 : 18, p, 9, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, op, ra);
        if (g_dry_run) { report(kn, op, ok, 0.0, 1.0); }
        else {
            DevBuf dx(hx.size() * 2), dcw(hcw.size() * 2), dcs(hcs_bw.size() * 2), dci(S * 4),
                   da(ha.size() * 2), db(hb.size() * 2), dAl(Hv * 4), ddt(Hv * 4),
                   dst(hst_bw.size() * 4), dsi(hsidx.size() * 4), dna(S * 4), dcu((S + 1) * 4),
                   dz(hz.size() * 2), dnw(V * 4), do_(ho_bw.size() * 2), dpar(M * 4);
            ok = ok && dx.upload(hx.data()) && dcw.upload(hcw.data()) && dcs.upload(hcs_bw.data()) &&
                 dci.upload(hcidx.data()) && da.upload(ha.data()) && db.upload(hb.data()) &&
                 dAl.upload(hAlog.data()) && ddt.upload(hdtb.data()) && dst.upload(hst_bw.data()) &&
                 dsi.upload(hsidx.data()) && dna.upload(hnacc.data()) && dcu.upload(hcu.data()) &&
                 dz.upload(hz.data()) && dnw.upload(hnw.data()) && dpar.upload(hpar.data());
            RadTensor bt[] = { make_2d(dx.ptr, RAD_BF16, M, cdim), make_2d(dcw.ptr, RAD_BF16, cdim, W), empty,
                               make_3d(dcs.ptr, RAD_BF16, S, cdim, sl), make_1d(dci.ptr, RAD_I32, S),
                               make_2d(da.ptr, RAD_BF16, M, Hv), make_2d(db.ptr, RAD_BF16, M, Hv),
                               make_1d(dAl.ptr, RAD_F32, Hv), make_1d(ddt.ptr, RAD_F32, Hv),
                               make_4d(dst.ptr, RAD_F32, nslot, Hv, V, K), make_2d(dsi.ptr, RAD_I32, S, q_len),
                               make_1d(dna.ptr, RAD_I32, S), make_1d(dcu.ptr, RAD_I32, S + 1),
                               make_3d(dz.ptr, RAD_BF16, M, Hv, V), make_1d(dnw.ptr, RAD_F32, V),
                               make_3d(do_.ptr, RAD_BF16, M, Hv, V), empty, empty, make_1d(dpar.ptr, RAD_I32, M) };
            RadArgs ba { bt, is_tree ? 19 : 18, p, 9, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, kn, ba, s) && do_.download(ho_bw.data()) &&
                 dst.download(hst_bw.data()) && dcs.download(hcs_bw.data());
            const double eo = bf16_ulp_check(ho_ref, ho_bw, 3.0, 2e-3);
            const double ec = bf16_ulp_check(hcs_ref, hcs_bw, 1.0, 1e-4);
            const double es = max_abs_diff_f32(hst_ref, hst_bw);
            report(kn, op, ok && eo <= 1.0 && ec <= 1.0 && es <= 1e-3, std::max({ eo, ec, es * 1e3 }), 1.0);
        }
    }

    /* 11f-k128. Coalesced K=128, V=128 GDN kernel coverage: F32 & F16+stochastic_round,
     * per_candidate & anchor (na=0 + na=2), plain & conv-fused, and FP8 oq/osc! */
    {
        const int64_t K128 = 128, V128 = 128, Hk2 = 2, Hv4 = 4, S2 = 2, ql = 3, M2 = S2 * ql;
        const int64_t cdim128 = 2 * Hk2 * K128 + Hv4 * V128;
        std::vector<uint16_t> hq128(M2 * Hk2 * K128), hk128(M2 * Hk2 * K128), hv128(M2 * Hv4 * V128);
        std::vector<uint16_t> ha128(M2 * Hv4), hb128(M2 * Hv4), hz128(M2 * Hv4 * V128);
        std::vector<uint16_t> hx128(M2 * cdim128), hcw128(cdim128 * W), hcs128_0(S2 * cdim128 * sl);
        std::vector<float> hAl128(Hv4), hdt128(Hv4), hnw128(V128);
        for (auto& v : hq128)   v = rad_f32_to_bf16(rand_f32(0.8f));
        for (auto& v : hk128)   v = rad_f32_to_bf16(rand_f32(0.8f));
        for (auto& v : hv128)   v = rad_f32_to_bf16(rand_f32(0.8f));
        for (auto& v : ha128)   v = rad_f32_to_bf16(rand_f32(0.5f));
        for (auto& v : hb128)   v = rad_f32_to_bf16(rand_f32(0.5f));
        for (auto& v : hz128)   v = rad_f32_to_bf16(rand_f32(0.8f));
        for (auto& v : hx128)   v = rad_f32_to_bf16(rand_f32(0.6f));
        for (auto& v : hcw128)  v = rad_f32_to_bf16(rand_f32(0.3f));
        for (auto& v : hcs128_0) v = rad_f32_to_bf16(rand_f32(0.4f));
        for (auto& v : hAl128)  v = -1.5f + rand_f32(0.5f);
        for (auto& v : hdt128)  v = -0.2f + rand_f32(0.3f);
        for (auto& v : hnw128)  v = 0.8f + rand_f32(0.2f);
        std::vector<int32_t> hcu2 = { 0, 3, 6 }, hcidx2 = { 0, 1 };
        std::vector<int32_t> hna_pc = { 1, 2 }, hna_a1 = { 0, 0 }, hna_a2 = { 0, 2 };

        auto f16_state_err = [](const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) -> double {
            double worst = 0.0;
            for (size_t i = 0; i < a.size(); ++i) {
                const float fa = rad_f16_to_f32(a[i]), fb = rad_f16_to_f32(b[i]);
                if (std::isnan(fa) || std::isnan(fb) || std::isinf(fa) || std::isinf(fb)) {
                    if (std::isnan(fa) != std::isnan(fb) || fa != fb)
                        return std::numeric_limits<double>::infinity();
                    continue;
                }
                const double tol = std::max(2e-3, 3e-3 * std::fabs(double(fa)));
                worst = std::max(worst, std::fabs(double(fa) - double(fb)) / tol);
            }
            return worst;
        };

        struct GdnK128Case {
            bool is_conv, is_anchor, is_f16, with_oq;
            const char* lbl;
        };
        const GdnK128Case k128_cases[] = {
            { false, false, false, false, "bw_gdn_k128v128(pc_f32)" },
            { false, false, true,  true,  "bw_gdn_k128v128(pc_f16_sr+fp8oq)" },
            { false, true,  false, true,  "bw_gdn_k128v128(anchor_f32+fp8oq)" },
            { false, true,  true,  false, "bw_gdn_k128v128(anchor_f16_sr)" },
            { true,  false, true,  false, "bw_gdn_conv_k128v128(pc_f16_sr)" },
        };
        for (const auto& gc : k128_cases) {
            const char* op = gc.is_conv ? "gdn_conv_recurrent_update" : "gdn_recurrent_update";
            const char* kn = gc.is_conv ? "bw_gdn_conv_recurrent_update" : "bw_gdn_recurrent_update";
            const int64_t nslot = gc.is_anchor ? (S2 * 2) : (S2 * ql);
            const int64_t si_cols = gc.is_anchor ? 6 : ql;
            std::vector<int32_t> hsidx2(static_cast<size_t>(S2 * si_cols), 0);
            if (gc.is_anchor) {
                for (int64_t sn = 0; sn < S2; ++sn) {
                    hsidx2[sn * 6 + 0] = hsidx2[sn * 6 + 1] = hsidx2[sn * 6 + 2] = static_cast<int32_t>(2 * sn);
                    hsidx2[sn * 6 + 3] = hsidx2[sn * 6 + 4] = hsidx2[sn * 6 + 5] = static_cast<int32_t>(2 * sn + 1);
                }
            } else {
                for (int64_t i = 0; i < S2 * ql; ++i) hsidx2[static_cast<size_t>(i)] = static_cast<int32_t>(i);
            }
            const size_t st_n = static_cast<size_t>(nslot * Hv4 * V128 * K128);
            std::vector<float>    hst_f32_r(gc.is_f16 ? 0 : st_n, 0.0f), hst_f32_b;
            std::vector<uint16_t> hst_f16_r(gc.is_f16 ? st_n : 0, 0),    hst_f16_b;
            if (gc.is_f16) {
                for (int64_t sl_i = 0; sl_i < nslot; ++sl_i) {
                    if (gc.is_anchor && (sl_i & 1)) continue;
                    for (int64_t j = 0; j < Hv4 * V128 * K128; ++j)
                        hst_f16_r[static_cast<size_t>(sl_i * Hv4 * V128 * K128 + j)] = rad_f32_to_f16(rand_f32(0.08f));
                }
                hst_f16_b = hst_f16_r;
            } else {
                for (int64_t sl_i = 0; sl_i < nslot; ++sl_i) {
                    if (gc.is_anchor && (sl_i & 1)) continue;
                    for (int64_t j = 0; j < Hv4 * V128 * K128; ++j)
                        hst_f32_r[static_cast<size_t>(sl_i * Hv4 * V128 * K128 + j)] = rand_f32(0.08f);
                }
                hst_f32_b = hst_f32_r;
            }
            std::vector<uint16_t> hcs_r = hcs128_0, hcs_b = hcs128_0;
            std::vector<uint16_t> ho_r(M2 * Hv4 * V128, 0), ho_b(M2 * Hv4 * V128, 0);
            std::vector<uint8_t>  hoq_r(M2 * Hv4 * V128, 0), hoq_b(M2 * Hv4 * V128, 0);
            std::vector<float>    hosc_r(M2 * Hv4, 0), hosc_b(M2 * Hv4, 0);
            const int nsteps = gc.is_anchor ? 2 : 1;
            const char* sf = gc.is_anchor ? "anchor" : "per_candidate";
            RadParam p_plain[] = { P_I("q_len", ql), P_I("head_k", K128), P_I("head_v", V128), P_I("n_head_v", Hv4),
                                   P_F("scale", 0.0883883476), P_F("eps", 1e-6), P_S("act", "silu"),
                                   P_S("state_form", sf), P_I("stochastic_round", gc.is_f16 ? 1 : 0) };
            RadParam p_conv[]  = { P_I("q_len", ql), P_I("head_k", K128), P_I("head_v", V128), P_I("conv_width", W),
                                   P_I("n_head_v", Hv4), P_F("scale", 0.0883883476), P_F("eps", 1e-6),
                                   P_S("act", "silu"), P_S("state_form", sf), P_I("stochastic_round", gc.is_f16 ? 1 : 0) };
            RadParam* pp = gc.is_conv ? p_conv : p_plain;
            const int np = gc.is_conv ? 10 : 9;
            const uint32_t sdt = gc.is_f16 ? RAD_F16 : RAD_F32;
            void* st_r_ptr = gc.is_f16 ? static_cast<void*>(hst_f16_r.data()) : static_cast<void*>(hst_f32_r.data());

            bool ok = true;
            for (int step = 0; step < nsteps; ++step) {
                auto& hna_cur = gc.is_anchor ? ((step == 0) ? hna_a1 : hna_a2) : hna_pc;
                RadTensor oq_t  = gc.with_oq ? make_2d(hoq_r.data(), RAD_F8E4M3, M2, Hv4 * V128) : empty;
                RadTensor osc_t = gc.with_oq ? make_2d(hosc_r.data(), RAD_F32, M2, Hv4) : empty;
                if (gc.is_conv) {
                    RadTensor rt[] = { make_2d(hx128.data(), RAD_BF16, M2, cdim128), make_2d(hcw128.data(), RAD_BF16, cdim128, W), empty,
                                       make_3d(hcs_r.data(), RAD_BF16, S2, cdim128, sl), make_1d(hcidx2.data(), RAD_I32, S2),
                                       make_2d(ha128.data(), RAD_BF16, M2, Hv4), make_2d(hb128.data(), RAD_BF16, M2, Hv4),
                                       make_1d(hAl128.data(), RAD_F32, Hv4), make_1d(hdt128.data(), RAD_F32, Hv4),
                                       make_4d(st_r_ptr, sdt, nslot, Hv4, V128, K128), make_2d(hsidx2.data(), RAD_I32, S2, si_cols),
                                       make_1d(hna_cur.data(), RAD_I32, S2), make_1d(hcu2.data(), RAD_I32, S2 + 1),
                                       make_3d(hz128.data(), RAD_BF16, M2, Hv4, V128), make_1d(hnw128.data(), RAD_F32, V128),
                                       make_3d(ho_r.data(), RAD_BF16, M2, Hv4, V128), oq_t, osc_t };
                    RadArgs ra { rt, 18, pp, np, nullptr, 0, nullptr, 0, 1, -1, 0 };
                    ok = ok && launch_ref_ok(ref, op, ra);
                } else {
                    RadTensor rt[] = { make_3d(hq128.data(), RAD_BF16, M2, Hk2, K128), make_3d(hk128.data(), RAD_BF16, M2, Hk2, K128),
                                       make_3d(hv128.data(), RAD_BF16, M2, Hv4, V128), make_2d(ha128.data(), RAD_BF16, M2, Hv4),
                                       make_2d(hb128.data(), RAD_BF16, M2, Hv4), make_1d(hAl128.data(), RAD_F32, Hv4),
                                       make_1d(hdt128.data(), RAD_F32, Hv4), make_4d(st_r_ptr, sdt, nslot, Hv4, V128, K128),
                                       make_2d(hsidx2.data(), RAD_I32, S2, si_cols), make_1d(hna_cur.data(), RAD_I32, S2),
                                       make_1d(hcu2.data(), RAD_I32, S2 + 1), make_3d(hz128.data(), RAD_BF16, M2, Hv4, V128),
                                       make_1d(hnw128.data(), RAD_F32, V128), make_3d(ho_r.data(), RAD_BF16, M2, Hv4, V128),
                                       oq_t, osc_t };
                    RadArgs ra { rt, 16, pp, np, nullptr, 0, nullptr, 0, 1, -1, 0 };
                    ok = ok && launch_ref_ok(ref, op, ra);
                }
            }
            if (g_dry_run) {
                report(gc.lbl, op, ok && (bw.find_kernel(kn) != nullptr), 0.0, 1.0);
                continue;
            }
            const size_t st_bytes = st_n * (gc.is_f16 ? 2 : 4);
            DevBuf dq(hq128.size() * 2), dk(hk128.size() * 2), dv(hv128.size() * 2),
                   dx(hx128.size() * 2), dcw(hcw128.size() * 2), dcs(hcs_b.size() * 2), dci(S2 * 4),
                   da(ha128.size() * 2), db(hb128.size() * 2), dAl(Hv4 * 4), ddt(Hv4 * 4),
                   dst(st_bytes), dsi(hsidx2.size() * 4), dna(S2 * 4), dcu((S2 + 1) * 4),
                   dz(hz128.size() * 2), dnw(V128 * 4), do_(ho_b.size() * 2),
                   doq(hoq_b.size()), dosc(hosc_b.size() * 4);
            void* st_b_ptr = gc.is_f16 ? static_cast<void*>(hst_f16_b.data()) : static_cast<void*>(hst_f32_b.data());
            ok = ok && dq.upload(hq128.data()) && dk.upload(hk128.data()) && dv.upload(hv128.data()) &&
                 dx.upload(hx128.data()) && dcw.upload(hcw128.data()) && dcs.upload(hcs_b.data()) && dci.upload(hcidx2.data()) &&
                 da.upload(ha128.data()) && db.upload(hb128.data()) && dAl.upload(hAl128.data()) && ddt.upload(hdt128.data()) &&
                 dst.upload(st_b_ptr) && dsi.upload(hsidx2.data()) && dcu.upload(hcu2.data()) &&
                 dz.upload(hz128.data()) && dnw.upload(hnw128.data());
            for (int step = 0; step < nsteps; ++step) {
                auto& hna_cur = gc.is_anchor ? ((step == 0) ? hna_a1 : hna_a2) : hna_pc;
                ok = ok && dna.upload(hna_cur.data());
                RadTensor oq_t  = gc.with_oq ? make_2d(doq.ptr, RAD_F8E4M3, M2, Hv4 * V128) : empty;
                RadTensor osc_t = gc.with_oq ? make_2d(dosc.ptr, RAD_F32, M2, Hv4) : empty;
                if (gc.is_conv) {
                    RadTensor bt[] = { make_2d(dx.ptr, RAD_BF16, M2, cdim128), make_2d(dcw.ptr, RAD_BF16, cdim128, W), empty,
                                       make_3d(dcs.ptr, RAD_BF16, S2, cdim128, sl), make_1d(dci.ptr, RAD_I32, S2),
                                       make_2d(da.ptr, RAD_BF16, M2, Hv4), make_2d(db.ptr, RAD_BF16, M2, Hv4),
                                       make_1d(dAl.ptr, RAD_F32, Hv4), make_1d(ddt.ptr, RAD_F32, Hv4),
                                       make_4d(dst.ptr, sdt, nslot, Hv4, V128, K128), make_2d(dsi.ptr, RAD_I32, S2, si_cols),
                                       make_1d(dna.ptr, RAD_I32, S2), make_1d(dcu.ptr, RAD_I32, S2 + 1),
                                       make_3d(dz.ptr, RAD_BF16, M2, Hv4, V128), make_1d(dnw.ptr, RAD_F32, V128),
                                       make_3d(do_.ptr, RAD_BF16, M2, Hv4, V128), oq_t, osc_t };
                    RadArgs ba { bt, 18, pp, np, nullptr, 0, nullptr, 0, 1, -1, 0 };
                    ok = ok && launch_bw_ok(bw, kn, ba, s);
                } else {
                    RadTensor bt[] = { make_3d(dq.ptr, RAD_BF16, M2, Hk2, K128), make_3d(dk.ptr, RAD_BF16, M2, Hk2, K128),
                                       make_3d(dv.ptr, RAD_BF16, M2, Hv4, V128), make_2d(da.ptr, RAD_BF16, M2, Hv4),
                                       make_2d(db.ptr, RAD_BF16, M2, Hv4), make_1d(dAl.ptr, RAD_F32, Hv4),
                                       make_1d(ddt.ptr, RAD_F32, Hv4), make_4d(dst.ptr, sdt, nslot, Hv4, V128, K128),
                                       make_2d(dsi.ptr, RAD_I32, S2, si_cols), make_1d(dna.ptr, RAD_I32, S2),
                                       make_1d(dcu.ptr, RAD_I32, S2 + 1), make_3d(dz.ptr, RAD_BF16, M2, Hv4, V128),
                                       make_1d(dnw.ptr, RAD_F32, V128), make_3d(do_.ptr, RAD_BF16, M2, Hv4, V128),
                                       oq_t, osc_t };
                    RadArgs ba { bt, 16, pp, np, nullptr, 0, nullptr, 0, 1, -1, 0 };
                    ok = ok && launch_bw_ok(bw, kn, ba, s);
                }
            }
            ok = ok && do_.download(ho_b.data()) && dst.download(st_b_ptr);
            if (gc.is_conv) ok = ok && dcs.download(hcs_b.data());
            double worst = bf16_ulp_check(ho_r, ho_b, 3.0, 2e-3);
            worst = std::max(worst, gc.is_f16 ? f16_state_err(hst_f16_r, hst_f16_b)
                                              : max_abs_diff_f32(hst_f32_r, hst_f32_b) * 1e3);
            if (gc.is_conv) worst = std::max(worst, bf16_ulp_check(hcs_r, hcs_b, 1.0, 1e-4));
            if (gc.with_oq) {
                ok = ok && doq.download(hoq_b.data()) && dosc.download(hosc_b.data());
                worst = std::max(worst, f32_rel_check(hosc_r, hosc_b, 2e-2, 1e-4));
                std::vector<float> dq_r(M2 * Hv4 * V128), dq_b(M2 * Hv4 * V128);
                for (int64_t r = 0; r < M2; ++r)
                    for (int64_t h = 0; h < Hv4; ++h)
                        for (int64_t e = 0; e < V128; ++e) {
                            const size_t idx = static_cast<size_t>((r * Hv4 + h) * V128 + e);
                            dq_r[idx] = rad_fp8e4m3_to_f32(hoq_r[idx]) * hosc_r[static_cast<size_t>(r * Hv4 + h)];
                            dq_b[idx] = rad_fp8e4m3_to_f32(hoq_b[idx]) * hosc_b[static_cast<size_t>(r * Hv4 + h)];
                        }
                worst = std::max(worst, f32_rel_check(dq_r, dq_b, 0.15, 2e-2));
            }
            report(gc.lbl, op, ok && worst <= 1.0, worst, 1.0);
        }

        /* 11f-k128-ext. Cover ALL remaining <SDT, ANCHOR, HAS_CONV> no-spill GDN instantiations:
         *   - <0,1,0> anchor_f32 + dup_f + act="sigmoid" + RAD_I8 oq/osc
         *   - <0,1,1> conv_anchor_f32 + cb + RAD_I8 oq/osc
         *   - <0,0,1> conv_pc_f32 + cb
         *   - <1,1,1> conv_anchor_f16_sr + dup_f + act="sigmoid" + RAD_I8 oq/osc */
        {
            const uint32_t saved_rng_gdn = g_rng;
            g_rng = 0x6D2B79F5u;
            std::vector<uint16_t> hcb128(cdim128);
            for (auto& v : hcb128) v = rad_f32_to_bf16(rand_f32(0.25f));
            struct ExtGdnCase {
                bool is_conv, is_anchor, is_f16, with_oq;
                const char* lbl;
            };
            const ExtGdnCase ext_cases[] = {
                { false, true,  false, true,  "bw_gdn_k128v128(anchor_f32+dupf+sig+i8oq)" },
                { true,  true,  false, true,  "bw_gdn_conv_k128v128(anchor_f32+cb+i8oq)" },
                { true,  false, false, false, "bw_gdn_conv_k128v128(pc_f32+cb)" },
                { true,  true,  true,  true,  "bw_gdn_conv_k128v128(anchor_f16sr+dupf+i8oq)" },
            };
            for (const auto& ec : ext_cases) {
                const bool is_conv   = ec.is_conv;
                const bool is_anchor = ec.is_anchor;
                const bool is_f16    = ec.is_f16;
                const char* op  = is_conv ? "gdn_conv_recurrent_update" : "gdn_recurrent_update";
                const char* kn  = is_conv ? "bw_gdn_conv_recurrent_update" : "bw_gdn_recurrent_update";
                const char* lbl = ec.lbl;
                const int64_t nslot = is_anchor ? (S2 * 5) : (S2 * ql);
                const int64_t si_cols = is_anchor ? 6 : ql;
                std::vector<int32_t> hsidx_s0(static_cast<size_t>(S2 * si_cols), 0);
                std::vector<int32_t> hsidx_s1(static_cast<size_t>(S2 * si_cols), 0);
                if (is_anchor) {
                    for (int64_t sn = 0; sn < S2; ++sn) {
                        /* Step 0: col[0..2] = state slot (5*sn+0), col[3..5] = distinct factor slots -> dup_f=1 */
                        hsidx_s0[sn * 6 + 0] = static_cast<int32_t>(5 * sn + 0);
                        hsidx_s0[sn * 6 + 1] = static_cast<int32_t>(5 * sn + 0);
                        hsidx_s0[sn * 6 + 2] = static_cast<int32_t>(5 * sn + 0);
                        hsidx_s0[sn * 6 + 3] = static_cast<int32_t>(5 * sn + 1);
                        hsidx_s0[sn * 6 + 4] = static_cast<int32_t>(5 * sn + 2);
                        hsidx_s0[sn * 6 + 5] = static_cast<int32_t>(5 * sn + 3);
                        /* Step 1: seq 0 shifts -1 (c4=5*sn+1 has mark=1 -> mk=0 -> ac=3 -> slot_in=c3=5*sn+0 == fbs[0],
                         *         exercising the exact WAR barrier path when na==0);
                         *         seq 1 shifts +1 (c4=5*sn+3 has mark=3 -> mk=2 -> ac=1 -> slot_in=c1=5*sn+0). */
                        if (sn == 0) {
                            hsidx_s1[sn * 6 + 0] = static_cast<int32_t>(5 * sn + 4);
                            hsidx_s1[sn * 6 + 1] = static_cast<int32_t>(5 * sn + 4);
                            hsidx_s1[sn * 6 + 2] = static_cast<int32_t>(5 * sn + 4);
                            hsidx_s1[sn * 6 + 3] = static_cast<int32_t>(5 * sn + 0);
                            hsidx_s1[sn * 6 + 4] = static_cast<int32_t>(5 * sn + 1);
                            hsidx_s1[sn * 6 + 5] = static_cast<int32_t>(5 * sn + 2);
                        } else {
                            hsidx_s1[sn * 6 + 0] = static_cast<int32_t>(5 * sn + 0);
                            hsidx_s1[sn * 6 + 1] = static_cast<int32_t>(5 * sn + 0);
                            hsidx_s1[sn * 6 + 2] = static_cast<int32_t>(5 * sn + 4);
                            hsidx_s1[sn * 6 + 3] = static_cast<int32_t>(5 * sn + 2);
                            hsidx_s1[sn * 6 + 4] = static_cast<int32_t>(5 * sn + 3);
                            hsidx_s1[sn * 6 + 5] = static_cast<int32_t>(5 * sn + 3);
                        }
                    }
                } else {
                    for (int64_t i = 0; i < S2 * ql; ++i) hsidx_s0[static_cast<size_t>(i)] = static_cast<int32_t>(i);
                    hsidx_s1 = hsidx_s0;
                }
                const size_t st_n = static_cast<size_t>(nslot * Hv4 * V128 * K128);
                std::vector<float>    hst_r(is_f16 ? 0 : st_n, 0.0f), hst_b;
                std::vector<uint16_t> hst16_r(is_f16 ? st_n : 0, 0),  hst16_b;
                if (is_f16) {
                    for (int64_t sn = 0; sn < S2; ++sn) {
                        for (int64_t j = 0; j < Hv4 * V128 * K128; ++j)
                            hst16_r[static_cast<size_t>((5 * sn) * Hv4 * V128 * K128 + j)] = rad_f32_to_f16(rand_f32(0.08f));
                    }
                    hst16_b = hst16_r;
                } else {
                    for (int64_t sl_i = 0; sl_i < nslot; ++sl_i) {
                        if (is_anchor && (sl_i % 5 != 0)) continue;
                        for (int64_t j = 0; j < Hv4 * V128 * K128; ++j)
                            hst_r[static_cast<size_t>(sl_i * Hv4 * V128 * K128 + j)] = rand_f32(0.08f);
                    }
                    hst_b = hst_r;
                }
                std::vector<uint16_t> hcs_r = hcs128_0, hcs_b = hcs128_0;
                std::vector<uint16_t> ho_r(M2 * Hv4 * V128, 0), ho_b(M2 * Hv4 * V128, 0);
                std::vector<int8_t>   hoq_r(M2 * Hv4 * V128, 0), hoq_b(M2 * Hv4 * V128, 0);
                std::vector<float>    hosc_r(M2 * Hv4, 0.0f), hosc_b(M2 * Hv4, 0.0f);
                const char* sf = is_anchor ? "anchor" : "per_candidate";
                RadParam p_plain[] = { P_I("q_len", ql), P_I("head_k", K128), P_I("head_v", V128), P_I("n_head_v", Hv4),
                                       P_F("scale", 0.0883883476), P_F("eps", 1e-6), P_S("act", "sigmoid"),
                                       P_S("state_form", sf), P_I("stochastic_round", is_f16 ? 1 : 0) };
                RadParam p_conv[]  = { P_I("q_len", ql), P_I("head_k", K128), P_I("head_v", V128), P_I("conv_width", W),
                                       P_I("n_head_v", Hv4), P_F("scale", 0.0883883476), P_F("eps", 1e-6),
                                       P_S("act", "sigmoid"), P_S("state_form", sf), P_I("stochastic_round", is_f16 ? 1 : 0) };
                RadParam* pp = is_conv ? p_conv : p_plain;
                const int np = is_conv ? 10 : 9;
                const uint32_t sdt = is_f16 ? RAD_F16 : RAD_F32;
                void* st_r_ptr = is_f16 ? static_cast<void*>(hst16_r.data()) : static_cast<void*>(hst_r.data());
                void* st_b_ptr = is_f16 ? static_cast<void*>(hst16_b.data()) : static_cast<void*>(hst_b.data());
                const int nsteps = is_anchor ? 2 : 1;
                std::vector<int32_t> hna_c1 = { 1, 1 }, hna_c2 = { 1, 2 };
                std::vector<int32_t> hna_a1_s = { 0, 1 }, hna_a2_s = { 0, 2 };
                bool ok = true;
                for (int step = 0; step < nsteps; ++step) {
                    auto& hna_cur = is_anchor ? (is_conv ? ((step == 0) ? hna_c1 : hna_c2)
                                                         : ((step == 0) ? hna_a1_s : hna_a2_s))
                                              : hna_pc;
                    auto& hsidx_cur = (step == 0) ? hsidx_s0 : hsidx_s1;
                    RadTensor oq_t  = ec.with_oq ? make_2d(hoq_r.data(), RAD_I8, M2, Hv4 * V128) : empty;
                    RadTensor osc_t = ec.with_oq ? make_2d(hosc_r.data(), RAD_F32, M2, Hv4) : empty;
                    if (is_conv) {
                        RadTensor rt[] = { make_2d(hx128.data(), RAD_BF16, M2, cdim128), make_2d(hcw128.data(), RAD_BF16, cdim128, W),
                                           make_1d(hcb128.data(), RAD_BF16, cdim128), make_3d(hcs_r.data(), RAD_BF16, S2, cdim128, sl),
                                           make_1d(hcidx2.data(), RAD_I32, S2), make_2d(ha128.data(), RAD_BF16, M2, Hv4),
                                           make_2d(hb128.data(), RAD_BF16, M2, Hv4), make_1d(hAl128.data(), RAD_F32, Hv4),
                                           make_1d(hdt128.data(), RAD_F32, Hv4), make_4d(st_r_ptr, sdt, nslot, Hv4, V128, K128),
                                           make_2d(hsidx_cur.data(), RAD_I32, S2, si_cols), make_1d(hna_cur.data(), RAD_I32, S2),
                                           make_1d(hcu2.data(), RAD_I32, S2 + 1), make_3d(hz128.data(), RAD_BF16, M2, Hv4, V128),
                                           make_1d(hnw128.data(), RAD_F32, V128), make_3d(ho_r.data(), RAD_BF16, M2, Hv4, V128),
                                           oq_t, osc_t };
                        RadArgs ra { rt, 18, pp, np, nullptr, 0, nullptr, 0, 1, -1, 0 };
                        ok = ok && launch_ref_ok(ref, op, ra);
                    } else {
                        RadTensor rt[] = { make_3d(hq128.data(), RAD_BF16, M2, Hk2, K128), make_3d(hk128.data(), RAD_BF16, M2, Hk2, K128),
                                           make_3d(hv128.data(), RAD_BF16, M2, Hv4, V128), make_2d(ha128.data(), RAD_BF16, M2, Hv4),
                                           make_2d(hb128.data(), RAD_BF16, M2, Hv4), make_1d(hAl128.data(), RAD_F32, Hv4),
                                           make_1d(hdt128.data(), RAD_F32, Hv4), make_4d(st_r_ptr, sdt, nslot, Hv4, V128, K128),
                                           make_2d(hsidx_cur.data(), RAD_I32, S2, si_cols), make_1d(hna_cur.data(), RAD_I32, S2),
                                           make_1d(hcu2.data(), RAD_I32, S2 + 1), make_3d(hz128.data(), RAD_BF16, M2, Hv4, V128),
                                           make_1d(hnw128.data(), RAD_F32, V128), make_3d(ho_r.data(), RAD_BF16, M2, Hv4, V128),
                                           oq_t, osc_t };
                        RadArgs ra { rt, 16, pp, np, nullptr, 0, nullptr, 0, 1, -1, 0 };
                        ok = ok && launch_ref_ok(ref, op, ra);
                    }
                }
                if (g_dry_run) {
                    report(lbl, op, ok && (bw.find_kernel(kn) != nullptr), 0.0, 1.0);
                    continue;
                }
                const size_t st_bytes = st_n * (is_f16 ? 2 : 4);
                DevBuf dq(hq128.size() * 2), dk(hk128.size() * 2), dv(hv128.size() * 2),
                       dx(hx128.size() * 2), dcw(hcw128.size() * 2), dcb(hcb128.size() * 2),
                       dcs(hcs_b.size() * 2), dci(S2 * 4),
                       da(ha128.size() * 2), db(hb128.size() * 2), dAl(Hv4 * 4), ddt(Hv4 * 4),
                       dst(st_bytes), dsi(hsidx_s0.size() * 4), dna(S2 * 4), dcu((S2 + 1) * 4),
                       dz(hz128.size() * 2), dnw(V128 * 4), do_(ho_b.size() * 2),
                       doq(hoq_b.size()), dosc(hosc_b.size() * 4);
                ok = ok && dq.upload(hq128.data()) && dk.upload(hk128.data()) && dv.upload(hv128.data()) &&
                     dx.upload(hx128.data()) && dcw.upload(hcw128.data()) && dcb.upload(hcb128.data()) &&
                     dcs.upload(hcs_b.data()) && dci.upload(hcidx2.data()) &&
                     da.upload(ha128.data()) && db.upload(hb128.data()) && dAl.upload(hAl128.data()) &&
                     ddt.upload(hdt128.data()) && dst.upload(st_b_ptr) &&
                     dcu.upload(hcu2.data()) && dz.upload(hz128.data()) && dnw.upload(hnw128.data());
                for (int step = 0; step < nsteps; ++step) {
                    auto& hna_cur = is_anchor ? (is_conv ? ((step == 0) ? hna_c1 : hna_c2)
                                                         : ((step == 0) ? hna_a1_s : hna_a2_s))
                                              : hna_pc;
                    auto& hsidx_cur = (step == 0) ? hsidx_s0 : hsidx_s1;
                    ok = ok && dna.upload(hna_cur.data()) && dsi.upload(hsidx_cur.data());
                    RadTensor oq_t  = ec.with_oq ? make_2d(doq.ptr, RAD_I8, M2, Hv4 * V128) : empty;
                    RadTensor osc_t = ec.with_oq ? make_2d(dosc.ptr, RAD_F32, M2, Hv4) : empty;
                    if (is_conv) {
                        RadTensor bt[] = { make_2d(dx.ptr, RAD_BF16, M2, cdim128), make_2d(dcw.ptr, RAD_BF16, cdim128, W),
                                           make_1d(dcb.ptr, RAD_BF16, cdim128), make_3d(dcs.ptr, RAD_BF16, S2, cdim128, sl),
                                           make_1d(dci.ptr, RAD_I32, S2), make_2d(da.ptr, RAD_BF16, M2, Hv4),
                                           make_2d(db.ptr, RAD_BF16, M2, Hv4), make_1d(dAl.ptr, RAD_F32, Hv4),
                                           make_1d(ddt.ptr, RAD_F32, Hv4), make_4d(dst.ptr, sdt, nslot, Hv4, V128, K128),
                                           make_2d(dsi.ptr, RAD_I32, S2, si_cols), make_1d(dna.ptr, RAD_I32, S2),
                                           make_1d(dcu.ptr, RAD_I32, S2 + 1), make_3d(dz.ptr, RAD_BF16, M2, Hv4, V128),
                                           make_1d(dnw.ptr, RAD_F32, V128), make_3d(do_.ptr, RAD_BF16, M2, Hv4, V128),
                                           oq_t, osc_t };
                        RadArgs ba { bt, 18, pp, np, nullptr, 0, nullptr, 0, 1, -1, 0 };
                        ok = ok && launch_bw_ok(bw, kn, ba, s);
                    } else {
                        RadTensor bt[] = { make_3d(dq.ptr, RAD_BF16, M2, Hk2, K128), make_3d(dk.ptr, RAD_BF16, M2, Hk2, K128),
                                           make_3d(dv.ptr, RAD_BF16, M2, Hv4, V128), make_2d(da.ptr, RAD_BF16, M2, Hv4),
                                           make_2d(db.ptr, RAD_BF16, M2, Hv4), make_1d(dAl.ptr, RAD_F32, Hv4),
                                           make_1d(ddt.ptr, RAD_F32, Hv4), make_4d(dst.ptr, sdt, nslot, Hv4, V128, K128),
                                           make_2d(dsi.ptr, RAD_I32, S2, si_cols), make_1d(dna.ptr, RAD_I32, S2),
                                           make_1d(dcu.ptr, RAD_I32, S2 + 1), make_3d(dz.ptr, RAD_BF16, M2, Hv4, V128),
                                           make_1d(dnw.ptr, RAD_F32, V128), make_3d(do_.ptr, RAD_BF16, M2, Hv4, V128),
                                           oq_t, osc_t };
                        RadArgs ba { bt, 16, pp, np, nullptr, 0, nullptr, 0, 1, -1, 0 };
                        ok = ok && launch_bw_ok(bw, kn, ba, s);
                    }
                }
                ok = ok && do_.download(ho_b.data()) && dst.download(st_b_ptr);
                if (is_conv) ok = ok && dcs.download(hcs_b.data());
                double worst = bf16_ulp_check(ho_r, ho_b, 3.0, 2e-3);
                worst = std::max(worst, is_f16 ? f16_state_err(hst16_r, hst16_b)
                                               : max_abs_diff_f32(hst_r, hst_b) * 1e3);
                if (is_conv) worst = std::max(worst, bf16_ulp_check(hcs_r, hcs_b, 1.0, 1e-4));
                if (ec.with_oq) {
                    /* NOTE: libref/ref_gdn.cpp hardcodes qmax=448.0f even for RAD_I8 o_q, whereas
                     * both libbw and libr4d correctly use qmax=127.0f for RAD_I8. Since ho_b is
                     * already verified against libref (ho_r) above and the kernel quantizes its
                     * stored BF16 output s_o (== ho_b), check exact int8 and bit-identical osc
                     * directly against ho_b using the kernel's exact float arithmetic. */
                    ok = ok && doq.download(hoq_b.data()) && dosc.download(hosc_b.data());
                    int oq_mismatches = 0;
                    for (int64_t r = 0; r < M2; ++r) {
                        for (int64_t h = 0; h < Hv4; ++h) {
                            float am = 0.0f;
                            for (int64_t e = 0; e < V128; ++e) {
                                const float ov = rad_bf16_to_f32(ho_b[static_cast<size_t>((r * Hv4 + h) * V128 + e)]);
                                am = std::max(am, std::fabs(ov));
                            }
                            const float qsc = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 1.0f;
                            float qinv = (qsc > 0.0f) ? (1.0f / qsc) : 0.0f;
                            if (!std::isfinite(qinv)) qinv = 0.0f;
                            uint32_t exp_sc_bits = 0, got_sc_bits = 0;
                            std::memcpy(&exp_sc_bits, &qsc, 4);
                            std::memcpy(&got_sc_bits, &hosc_b[static_cast<size_t>(r * Hv4 + h)], 4);
                            if (exp_sc_bits != got_sc_bits) ++oq_mismatches;
                            for (int64_t e = 0; e < V128; ++e) {
                                const size_t idx = static_cast<size_t>((r * Hv4 + h) * V128 + e);
                                float c = rad_bf16_to_f32(ho_b[idx]) * qinv;
                                if (c > 127.0f)  c = 127.0f;
                                if (c < -127.0f) c = -127.0f;
                                const int8_t exp_q = static_cast<int8_t>(std::isnan(c) ? 0.0f : std::rintf(c));
                                if (hoq_b[idx] != exp_q) ++oq_mismatches;
                            }
                        }
                    }
                    if (oq_mismatches > 0) worst = std::max(worst, 1.0 + static_cast<double>(oq_mismatches));
                }
                report(lbl, op, ok && worst <= 1.0, worst, 1.0);
            }
            g_rng = saved_rng_gdn;
        }
    }

    /* 11g. gdn_gated_rmsnorm */
    {
        const int64_t R = 16, ch = 64;
        std::vector<uint16_t> gx(R * ch), gz(R * ch), go_ref(R * ch, 0), go_bw(R * ch, 0);
        for (auto& v : gx) v = rad_f32_to_bf16(rand_f32(1.0f));
        for (auto& v : gz) v = rad_f32_to_bf16(rand_f32(1.0f));
        RadParam p[] = { P_I("M", R), P_I("channels", ch), P_F("eps", 1e-6), P_S("act", "silu") };
        RadTensor rt[] = { make_2d(gx.data(), RAD_BF16, R, ch), make_2d(gz.data(), RAD_BF16, R, ch),
                           make_1d(hnw.data(), RAD_F32, ch), make_2d(go_ref.data(), RAD_BF16, R, ch) };
        RadArgs ra { rt, 4, p, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "gdn_gated_rmsnorm", ra);
        if (g_dry_run) { report("bw_gdn_gated_rmsnorm", "gdn_gated_rmsnorm", ok, 0.0, 1.0); }
        else {
            DevBuf dx(R * ch * 2), dz(R * ch * 2), dw(ch * 4), do_(R * ch * 2);
            ok = ok && dx.upload(gx.data()) && dz.upload(gz.data()) && dw.upload(hnw.data());
            RadTensor bt[] = { make_2d(dx.ptr, RAD_BF16, R, ch), make_2d(dz.ptr, RAD_BF16, R, ch),
                               make_1d(dw.ptr, RAD_F32, ch), make_2d(do_.ptr, RAD_BF16, R, ch) };
            RadArgs ba { bt, 4, p, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_gdn_gated_rmsnorm", ba, s) && do_.download(go_bw.data());
            const double err = bf16_ulp_check(go_ref, go_bw, 2.0, 1e-3);
            report("bw_gdn_gated_rmsnorm", "gdn_gated_rmsnorm", ok && err <= 1.0, err, 1.0);
        }
    }

    /* 11h. conv1d_dw */
    {
        const int64_t MC = 16, C = 32, KW = 4;
        std::vector<uint16_t> cx(MC * C), cw(C * KW), cb(C), cy_ref(MC * C, 0), cy_bw(MC * C, 0);
        for (auto& v : cx) v = rad_f32_to_bf16(rand_f32(1.0f));
        for (auto& v : cw) v = rad_f32_to_bf16(rand_f32(0.5f));
        for (auto& v : cb) v = rad_f32_to_bf16(rand_f32(0.2f));
        std::vector<int32_t> ccu = { 0, 6, 16 };
        RadParam p[] = { P_I("M", MC), P_I("n", C), P_I("k", KW), P_S("dtype", "bf16") };
        RadTensor rt[] = { make_2d(cx.data(), RAD_BF16, MC, C), make_3d(cw.data(), RAD_BF16, C, 1, KW),
                           make_1d(ccu.data(), RAD_I32, 3), make_2d(cy_ref.data(), RAD_BF16, MC, C),
                           make_1d(cb.data(), RAD_BF16, C) };
        RadArgs ra { rt, 5, p, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "conv1d_dw", ra);
        if (g_dry_run) { report("bw_conv1d_dw", "conv1d_dw", ok, 0.0, 1.0); }
        else {
            DevBuf dx(cx.size() * 2), dw(cw.size() * 2), dcu(12), dy(cy_bw.size() * 2), db(cb.size() * 2);
            ok = ok && dx.upload(cx.data()) && dw.upload(cw.data()) && dcu.upload(ccu.data()) && db.upload(cb.data());
            RadTensor bt[] = { make_2d(dx.ptr, RAD_BF16, MC, C), make_3d(dw.ptr, RAD_BF16, C, 1, KW),
                               make_1d(dcu.ptr, RAD_I32, 3), make_2d(dy.ptr, RAD_BF16, MC, C),
                               make_1d(db.ptr, RAD_BF16, C) };
            RadArgs ba { bt, 5, p, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_conv1d_dw", ba, s) && dy.download(cy_bw.data());
            const double err = bf16_ulp_check(cy_ref, cy_bw, 2.0, 1e-3);
            report("bw_conv1d_dw", "conv1d_dw", ok && err <= 1.0, err, 1.0);
        }
    }
}

/* ================================================================== 12. Wave B1: MoE Suite */

void test_wave_b1_moe(const LoadedPlugin& bw, const LoadedPlugin& ref, cudaStream_t s) {
    const int64_t M = 8, E = 16, K_top = 4, T = M * K_top;
    std::vector<uint16_t> hlg(M * E);
    std::vector<float>    hbias(E);
    for (auto& v : hlg)   v = rad_f32_to_bf16(rand_f32(2.0f));
    for (auto& v : hbias) v = rand_f32(0.3f);

    /* 12a. router_topk */
    std::vector<int32_t> hids_ref(T, -1), hids_bw(T, -1);
    std::vector<uint16_t> hew_ref(T, 0), hew_bw(T, 0);
    {
        RadParam p[] = { P_I("M", M), P_I("n_expert", E), P_I("top_k", K_top), P_I("norm", 1), P_S("dtype", "bf16") };
        RadTensor rt[] = { make_2d(hlg.data(), RAD_BF16, M, E), make_2d(hids_ref.data(), RAD_I32, M, K_top),
                           make_2d(hew_ref.data(), RAD_BF16, M, K_top) };
        RadArgs ra { rt, 3, p, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "router_topk", ra);
        if (g_dry_run) { report("bw_router_topk", "router_topk", ok, 0.0, 1.0); }
        else {
            DevBuf dlg(hlg.size() * 2), did(T * 4), dw(T * 2);
            ok = ok && dlg.upload(hlg.data());
            RadTensor bt[] = { make_2d(dlg.ptr, RAD_BF16, M, E), make_2d(did.ptr, RAD_I32, M, K_top),
                               make_2d(dw.ptr, RAD_BF16, M, K_top) };
            RadArgs ba { bt, 3, p, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_router_topk", ba, s) && did.download(hids_bw.data()) && dw.download(hew_bw.data());
            const double ew = bf16_ulp_check(hew_ref, hew_bw, 2.0, 1e-3);
            report("bw_router_topk", "router_topk", ok && (hids_ref == hids_bw) && ew <= 1.0, ew, 1.0);
        }
    }

    /* 12b. router_sigmoid_topk & router_scored_topk & router_sigmoid_group_topk */
    {
        std::vector<int32_t> i_ref(T, -1), i_bw(T, -1);
        std::vector<uint16_t> w_ref(T, 0), w_bw(T, 0);
        RadParam ps[] = { P_I("M", M), P_I("n_expert", E), P_I("top_k", K_top), P_I("norm", 1),
                          P_F("route_scale", 2.5), P_S("dtype", "bf16") };
        RadTensor rts[] = { make_2d(hlg.data(), RAD_BF16, M, E), make_1d(hbias.data(), RAD_F32, E),
                            make_2d(i_ref.data(), RAD_I32, M, K_top), make_2d(w_ref.data(), RAD_BF16, M, K_top) };
        RadArgs ras { rts, 4, ps, 6, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "router_sigmoid_topk", ras);
        if (g_dry_run) { report("bw_router_sigmoid_topk", "router_sigmoid_topk", ok, 0.0, 1.0); }
        else {
            DevBuf dlg(hlg.size() * 2), db(E * 4), did(T * 4), dw(T * 2);
            ok = ok && dlg.upload(hlg.data()) && db.upload(hbias.data());
            RadTensor bt[] = { make_2d(dlg.ptr, RAD_BF16, M, E), make_1d(db.ptr, RAD_F32, E),
                               make_2d(did.ptr, RAD_I32, M, K_top), make_2d(dw.ptr, RAD_BF16, M, K_top) };
            RadArgs ba { bt, 4, ps, 6, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_router_sigmoid_topk", ba, s) && did.download(i_bw.data()) && dw.download(w_bw.data());
            const double ew = bf16_ulp_check(w_ref, w_bw, 2.0, 1e-3);
            report("bw_router_sigmoid_topk", "router_sigmoid_topk", ok && (i_ref == i_bw) && ew <= 1.0, ew, 1.0);
        }

        RadParam psc[] = { P_I("M", M), P_I("n_expert", E), P_I("top_k", K_top), P_I("norm", 1),
                           P_F("route_scale", 2.0), P_S("score", "sqrtsoftplus"), P_S("dtype", "bf16") };
        RadArgs rasc { rts, 4, psc, 7, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok2 = launch_ref_ok(ref, "router_scored_topk", rasc);
        if (g_dry_run) { report("bw_router_scored_topk", "router_scored_topk", ok2, 0.0, 1.0); }
        else {
            DevBuf dlg(hlg.size() * 2), db(E * 4), did(T * 4), dw(T * 2);
            ok2 = ok2 && dlg.upload(hlg.data()) && db.upload(hbias.data());
            RadTensor bt[] = { make_2d(dlg.ptr, RAD_BF16, M, E), make_1d(db.ptr, RAD_F32, E),
                               make_2d(did.ptr, RAD_I32, M, K_top), make_2d(dw.ptr, RAD_BF16, M, K_top) };
            RadArgs ba { bt, 4, psc, 7, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok2 = ok2 && launch_bw_ok(bw, "bw_router_scored_topk", ba, s) && did.download(i_bw.data()) && dw.download(w_bw.data());
            const double ew = bf16_ulp_check(w_ref, w_bw, 2.0, 1e-3);
            report("bw_router_scored_topk", "router_scored_topk", ok2 && (i_ref == i_bw) && ew <= 1.0, ew, 1.0);
        }

        RadParam pg[] = { P_I("M", M), P_I("n_expert", E), P_I("top_k", K_top), P_I("n_group", 4),
                          P_I("topk_group", 2), P_I("norm", 1), P_F("route_scale", 2.5), P_S("dtype", "bf16") };
        RadArgs rag { rts, 4, pg, 8, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok3 = launch_ref_ok(ref, "router_sigmoid_group_topk", rag);
        if (g_dry_run) { report("bw_router_sigmoid_group_topk", "router_sigmoid_group_topk", ok3, 0.0, 1.0); }
        else {
            DevBuf dlg(hlg.size() * 2), db(E * 4), did(T * 4), dw(T * 2);
            ok3 = ok3 && dlg.upload(hlg.data()) && db.upload(hbias.data());
            RadTensor bt[] = { make_2d(dlg.ptr, RAD_BF16, M, E), make_1d(db.ptr, RAD_F32, E),
                               make_2d(did.ptr, RAD_I32, M, K_top), make_2d(dw.ptr, RAD_BF16, M, K_top) };
            RadArgs ba { bt, 4, pg, 8, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok3 = ok3 && launch_bw_ok(bw, "bw_router_sigmoid_group_topk", ba, s) && did.download(i_bw.data()) && dw.download(w_bw.data());
            const double ew = bf16_ulp_check(w_ref, w_bw, 2.0, 1e-3);
            report("bw_router_sigmoid_group_topk", "router_sigmoid_group_topk", ok3 && (i_ref == i_bw) && ew <= 1.0, ew, 1.0);
        }
    }

    /* 12c. moe_scatter (with protect="2,7") */
    std::vector<int32_t> hst_ref(T, -9), hst_bw(T, -9), hoff_ref(E + 1, -1), hoff_bw(E + 1, -1), hcnt_ref(E, -1), hcnt_bw(E, -1);
    {
        RadParam p[] = { P_I("M", M), P_I("n_expert", E), P_I("top_k", K_top), P_S("protect", "2,7") };
        RadTensor rt[] = { make_2d(hids_ref.data(), RAD_I32, M, K_top), make_1d(hst_ref.data(), RAD_I32, T),
                           make_1d(hoff_ref.data(), RAD_I32, E + 1), make_1d(hcnt_ref.data(), RAD_I32, E) };
        RadArgs ra { rt, 4, p, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "moe_scatter", ra);
        if (g_dry_run) { report("bw_moe_scatter", "moe_scatter", ok, 0.0, 0.0); }
        else {
            DevBuf did(T * 4), dst(T * 4), doff((E + 1) * 4), dcnt(E * 4);
            ok = ok && did.upload(hids_ref.data());
            RadTensor bt[] = { make_2d(did.ptr, RAD_I32, M, K_top), make_1d(dst.ptr, RAD_I32, T),
                               make_1d(doff.ptr, RAD_I32, E + 1), make_1d(dcnt.ptr, RAD_I32, E) };
            RadArgs ba { bt, 4, p, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_moe_scatter", ba, s) && dst.download(hst_bw.data()) &&
                 doff.download(hoff_bw.data()) && dcnt.download(hcnt_bw.data());
            const bool eq = (hst_ref == hst_bw) && (hoff_ref == hoff_bw) && (hcnt_ref == hcnt_bw);
            report("bw_moe_scatter", "moe_scatter", ok && eq, eq ? 0.0 : 1.0, 0.0);
        }
    }

    /* 12d. router_topk_scatter & router_gemm_topk_scatter */
    {
        std::vector<int32_t> i1(T), i2(T), s1(T), s2(T), o1(E + 1), o2(E + 1), c1(E), c2(E);
        std::vector<uint16_t> w1(T), w2(T);
        RadParam p[] = { P_I("M", M), P_I("n_expert", E), P_I("top_k", K_top), P_I("norm", 1), P_S("dtype", "bf16") };
        RadTensor rt[] = { make_2d(hlg.data(), RAD_BF16, M, E), make_2d(i1.data(), RAD_I32, M, K_top),
                           make_2d(w1.data(), RAD_BF16, M, K_top), make_1d(s1.data(), RAD_I32, T),
                           make_1d(o1.data(), RAD_I32, E + 1), make_1d(c1.data(), RAD_I32, E) };
        RadArgs ra { rt, 6, p, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "router_topk_scatter", ra);
        if (g_dry_run) { report("bw_router_topk_scatter", "router_topk_scatter", ok, 0.0, 1.0); }
        else {
            DevBuf dlg(hlg.size() * 2), did(T * 4), dw(T * 2), dst(T * 4), doff((E + 1) * 4), dcnt(E * 4);
            ok = ok && dlg.upload(hlg.data());
            RadTensor bt[] = { make_2d(dlg.ptr, RAD_BF16, M, E), make_2d(did.ptr, RAD_I32, M, K_top),
                               make_2d(dw.ptr, RAD_BF16, M, K_top), make_1d(dst.ptr, RAD_I32, T),
                               make_1d(doff.ptr, RAD_I32, E + 1), make_1d(dcnt.ptr, RAD_I32, E) };
            RadArgs ba { bt, 6, p, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_router_topk_scatter", ba, s) && did.download(i2.data()) &&
                 dw.download(w2.data()) && dst.download(s2.data()) && doff.download(o2.data()) && dcnt.download(c2.data());
            const bool eq = (i1 == i2) && (s1 == s2) && (o1 == o2) && (c1 == c2);
            const double ew = bf16_ulp_check(w1, w2, 2.0, 1e-3);
            report("bw_router_topk_scatter", "router_topk_scatter", ok && eq && ew <= 1.0, ew, 1.0);
        }

        const int64_t KR = 64;
        std::vector<uint16_t> ha(M * KR), hb(E * KR), hgb(KR), hl1(M * E), hl2(M * E), hg1(M), hg2(M);
        for (auto& v : ha)  v = rad_f32_to_bf16(rand_f32(0.5f));
        for (auto& v : hb)  v = rad_f32_to_bf16(rand_f32(0.5f));
        for (auto& v : hgb) v = rad_f32_to_bf16(rand_f32(0.5f));
        RadParam pg[] = { P_I("M", M), P_I("K", KR), P_I("n_expert", E), P_I("top_k", K_top), P_I("norm", 1), P_S("dtype", "bf16") };
        RadTensor rtg[] = { make_2d(ha.data(), RAD_BF16, M, KR), make_2d(hb.data(), RAD_BF16, E, KR),
                            make_2d(hgb.data(), RAD_BF16, 1, KR), make_2d(hl1.data(), RAD_BF16, M, E),
                            make_2d(i1.data(), RAD_I32, M, K_top), make_2d(w1.data(), RAD_BF16, M, K_top),
                            make_1d(s1.data(), RAD_I32, T), make_1d(o1.data(), RAD_I32, E + 1),
                            make_1d(c1.data(), RAD_I32, E), make_2d(hg1.data(), RAD_BF16, M, 1) };
        RadArgs rag { rtg, 10, pg, 6, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool okg = launch_ref_ok(ref, "router_gemm_topk_scatter", rag);
        if (g_dry_run) { report("bw_router_gemm_topk_scatter", "router_gemm_topk_scatter", okg, 0.0, 1.0); }
        else {
            DevBuf da(ha.size() * 2), db(hb.size() * 2), dgb(hgb.size() * 2), dl(hl2.size() * 2),
                   did(T * 4), dw(T * 2), dst(T * 4), doff((E + 1) * 4), dcnt(E * 4), dg(M * 2);
            std::fill(i2.begin(), i2.end(), -77);
            std::fill(w2.begin(), w2.end(), 0x5555);
            std::fill(s2.begin(), s2.end(), -77);
            std::fill(o2.begin(), o2.end(), -77);
            std::fill(c2.begin(), c2.end(), -77);
            okg = okg && da.upload(ha.data()) && db.upload(hb.data()) && dgb.upload(hgb.data());
            RadTensor bt[] = { make_2d(da.ptr, RAD_BF16, M, KR), make_2d(db.ptr, RAD_BF16, E, KR),
                               make_2d(dgb.ptr, RAD_BF16, 1, KR), make_2d(dl.ptr, RAD_BF16, M, E),
                               make_2d(did.ptr, RAD_I32, M, K_top), make_2d(dw.ptr, RAD_BF16, M, K_top),
                               make_1d(dst.ptr, RAD_I32, T), make_1d(doff.ptr, RAD_I32, E + 1),
                               make_1d(dcnt.ptr, RAD_I32, E), make_2d(dg.ptr, RAD_BF16, M, 1) };
            RadArgs ba { bt, 10, pg, 6, nullptr, 0, nullptr, 0, 1, -1, 0 };
            okg = okg && launch_bw_ok(bw, "bw_router_gemm_topk_scatter", ba, s) && dl.download(hl2.data()) &&
                  dg.download(hg2.data()) && did.download(i2.data()) && dw.download(w2.data()) &&
                  dst.download(s2.data()) && doff.download(o2.data()) && dcnt.download(c2.data());
            const bool eq_all = (i1 == i2) && (s1 == s2) && (o1 == o2) && (c1 == c2);
            const double el = std::max({ bf16_ulp_check(hl1, hl2, 2.0, 2e-3),
                                         bf16_ulp_check(hg1, hg2, 2.0, 2e-3),
                                         bf16_ulp_check(w1, w2, 2.0, 2e-3) });
            report("bw_router_gemm_topk_scatter", "router_gemm_topk_scatter", okg && eq_all && el <= 1.0, el, 1.0);
        }

        /* 12d-big. Fused router_gemm_topk_scatter: ne=256 (lreg[0..7]), k=8, M=3 (BM=4, m_live<BM),
         * protect="0,3", expert_base=4, n_local=128, plus -INFINITY logit & all-NaN row! */
        {
            const int64_t MB = 3, EB = 256, NLB = 128, KB = 8, KRB = 128, TB = MB * KB;
            std::vector<uint16_t> ha_b(MB * KRB), hb_b(EB * KRB), hgb_b(KRB), hl1_b(MB * EB), hl2_b(MB * EB);
            std::vector<uint16_t> hg1_b(MB), hg2_b(MB), w1_b(TB, 0), w2_b(TB, 0x5555);
            std::vector<int32_t>  i1_b(TB, -1), i2_b(TB, -77), s1_b(TB, -1), s2_b(TB, -77);
            std::vector<int32_t>  o1_b(NLB + 1, 0), o2_b(NLB + 1, -77), c1_b(NLB, 0), c2_b(NLB, -77);
            for (auto& v : ha_b)  v = rad_f32_to_bf16(rand_f32(0.4f));
            for (auto& v : hb_b)  v = rad_f32_to_bf16(rand_f32(0.4f));
            for (auto& v : hgb_b) v = rad_f32_to_bf16(rand_f32(0.4f));
            /* Make rows 0 & 1 have -inf at expert 5 and distinct well-separated top-8 logits across
             * lreg[0..6], multi-bit used_mask on lane 4 (e=4,36,68,100,164), protected local experts
             * 0 (e=4) and 3 (e=7), and out-of-range drops (e=164,220); row 2 all-NaN! */
            ha_b[0 * KRB + 0] = rad_f32_to_bf16(1.0f);
            ha_b[1 * KRB + 0] = rad_f32_to_bf16(1.0f);
            hb_b[5 * KRB + 0] = 0xFF80u; /* -INFINITY in BF16 */
            const int64_t boost_e[8] = { 4, 7, 36, 68, 100, 131, 164, 220 };
            for (int r = 0; r < 8; ++r)
                hb_b[boost_e[r] * KRB + 1] = rad_f32_to_bf16(8.5f - 0.5f * float(r));
            ha_b[0 * KRB + 1] = rad_f32_to_bf16(1.0f);
            ha_b[1 * KRB + 1] = rad_f32_to_bf16(1.0f);
            ha_b[2 * KRB + 0] = 0x7FC0u; /* qNaN in BF16 -> entire row 2 becomes NaN */
            RadParam pgb[] = { P_I("M", MB), P_I("K", KRB), P_I("n_expert", EB), P_I("n_local", NLB),
                               P_I("top_k", KB), P_I("norm", 1), P_I("expert_base", 4),
                               P_S("protect", "0,3"), P_S("dtype", "bf16") };
            RadTensor rtgb[] = { make_2d(ha_b.data(), RAD_BF16, MB, KRB), make_2d(hb_b.data(), RAD_BF16, EB, KRB),
                                 make_2d(hgb_b.data(), RAD_BF16, 1, KRB), make_2d(hl1_b.data(), RAD_BF16, MB, EB),
                                 make_2d(i1_b.data(), RAD_I32, MB, KB), make_2d(w1_b.data(), RAD_BF16, MB, KB),
                                 make_1d(s1_b.data(), RAD_I32, TB), make_1d(o1_b.data(), RAD_I32, NLB + 1),
                                 make_1d(c1_b.data(), RAD_I32, NLB), make_2d(hg1_b.data(), RAD_BF16, MB, 1) };
            RadArgs ragb { rtgb, 10, pgb, 9, nullptr, 0, nullptr, 0, 1, -1, 0 };
            bool okb = launch_ref_ok(ref, "router_gemm_topk_scatter", ragb);
            if (g_dry_run) {
                report("bw_router_gemm_topk_scatter(E256+prot+base+nan)", "router_gemm_topk_scatter", okb, 0.0, 1.0);
            } else {
                DevBuf da(ha_b.size() * 2), db(hb_b.size() * 2), dgb(hgb_b.size() * 2), dl(hl2_b.size() * 2),
                       did(TB * 4), dw(TB * 2), dst(TB * 4), doff((NLB + 1) * 4), dcnt(NLB * 4), dg(MB * 2);
                okb = okb && da.upload(ha_b.data()) && db.upload(hb_b.data()) && dgb.upload(hgb_b.data());
                RadTensor bt[] = { make_2d(da.ptr, RAD_BF16, MB, KRB), make_2d(db.ptr, RAD_BF16, EB, KRB),
                                   make_2d(dgb.ptr, RAD_BF16, 1, KRB), make_2d(dl.ptr, RAD_BF16, MB, EB),
                                   make_2d(did.ptr, RAD_I32, MB, KB), make_2d(dw.ptr, RAD_BF16, MB, KB),
                                   make_1d(dst.ptr, RAD_I32, TB), make_1d(doff.ptr, RAD_I32, NLB + 1),
                                   make_1d(dcnt.ptr, RAD_I32, NLB), make_2d(dg.ptr, RAD_BF16, MB, 1) };
                RadArgs ba { bt, 10, pgb, 9, nullptr, 0, nullptr, 0, 1, -1, 0 };
                okb = okb && launch_bw_ok(bw, "bw_router_gemm_topk_scatter", ba, s) &&
                      dl.download(hl2_b.data()) && dg.download(hg2_b.data()) && did.download(i2_b.data()) &&
                      dw.download(w2_b.data()) && dst.download(s2_b.data()) && doff.download(o2_b.data()) &&
                      dcnt.download(c2_b.data());
                /* Validate rows 0..1 ids/weights + full scatter (s/o/c) against libref; validate all-NaN
                 * row 2 directly against libbw's NaN-exclusion contract (id=-1, w=0.0f). */
                bool eq_rows01 = (s1_b == s2_b) && (o1_b == o2_b) && (c1_b == c2_b);
                for (int64_t idx = 0; idx < 2 * KB; ++idx)
                    eq_rows01 = eq_rows01 && (i1_b[static_cast<size_t>(idx)] == i2_b[static_cast<size_t>(idx)]);
                bool nan_row_ok = true;
                for (int64_t idx = 2 * KB; idx < 3 * KB; ++idx)
                    nan_row_ok = nan_row_ok && (i2_b[static_cast<size_t>(idx)] == -1) &&
                                 (rad_bf16_to_f32(w2_b[static_cast<size_t>(idx)]) == 0.0f);
                std::vector<uint16_t> w1_01(w1_b.begin(), w1_b.begin() + 2 * KB);
                std::vector<uint16_t> w2_01(w2_b.begin(), w2_b.begin() + 2 * KB);
                const double el = std::max({ bf16_ulp_check(hl1_b, hl2_b, 2.0, 2e-3),
                                             bf16_ulp_check(hg1_b, hg2_b, 2.0, 2e-3),
                                             bf16_ulp_check(w1_01, w2_01, 2.0, 2e-3) });
                report("bw_router_gemm_topk_scatter(E256+prot+base+nan)", "router_gemm_topk_scatter",
                       okb && eq_rows01 && nan_row_ok && el <= 1.0, el, 1.0);
            }
        }
    }

    /* 12e. moe_gather (folded shared + sigmoid gate, PLUS T=576 > 512 exercising scratch path!) */
    for (int big_t = 0; big_t < 2; ++big_t) {
        const int64_t Mg = big_t ? 144 : M;
        const int64_t Tg = Mg * K_top;
        const int64_t N = 64;
        std::vector<uint16_t> hye(Tg * N), hsh(Mg * N), hsg(Mg), hy_ref(Mg * N, 0), hy_bw(Mg * N, 0);
        std::vector<uint16_t> hew_l(Tg);
        std::vector<int32_t>  hst_l(Tg);
        for (auto& v : hye) v = rad_f32_to_bf16(rand_f32(1.0f));
        for (auto& v : hsh) v = rad_f32_to_bf16(rand_f32(1.0f));
        for (auto& v : hsg) v = rad_f32_to_bf16(rand_f32(1.0f));
        if (!big_t) {
            hew_l = hew_ref;
            hst_l = hst_ref;
        } else {
            for (auto& v : hew_l) v = rad_f32_to_bf16(0.1f + std::fabs(rand_f32(0.4f)));
            for (int64_t i = 0; i < Tg; ++i) hst_l[i] = static_cast<int32_t>((i * 7) % Tg);
        }
        RadParam p[] = { P_I("M", Mg), P_I("n", N), P_I("top_k", K_top), P_S("dtype", "bf16"), P_S("act", "sigmoid") };
        RadTensor rt[] = { make_2d(hye.data(), RAD_BF16, Tg, N), make_2d(hew_l.data(), RAD_BF16, Mg, K_top),
                           make_1d(hst_l.data(), RAD_I32, Tg), make_2d(hsh.data(), RAD_BF16, Mg, N),
                           make_1d(hsg.data(), RAD_BF16, Mg), make_2d(hy_ref.data(), RAD_BF16, Mg, N) };
        RadArgs ra { rt, 6, p, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "moe_gather", ra);
        const char* lbl = big_t ? "bw_moe_gather(T576+scratch)" : "bw_moe_gather";
        if (g_dry_run) { report(lbl, "moe_gather", ok && (bw.find_kernel("bw_moe_gather") != nullptr), 0.0, 1.0); }
        else {
            const RadKernelInfo* kg = bw.find_kernel("bw_moe_gather");
            const size_t sc_bytes = (kg && kg->scratch) ? kg->scratch(&ra) : 0;
            if (big_t) ok = ok && (sc_bytes >= static_cast<size_t>(Tg * 4));
            DevBuf dye(hye.size() * 2), dew(hew_l.size() * 2), dst(Tg * 4), dsh(hsh.size() * 2),
                   dsg(Mg * 2), dy(Mg * N * 2), dscr(sc_bytes);
            ok = ok && dye.upload(hye.data()) && dew.upload(hew_l.data()) && dst.upload(hst_l.data()) &&
                 dsh.upload(hsh.data()) && dsg.upload(hsg.data());
            RadTensor bt[] = { make_2d(dye.ptr, RAD_BF16, Tg, N), make_2d(dew.ptr, RAD_BF16, Mg, K_top),
                               make_1d(dst.ptr, RAD_I32, Tg), make_2d(dsh.ptr, RAD_BF16, Mg, N),
                               make_1d(dsg.ptr, RAD_BF16, Mg), make_2d(dy.ptr, RAD_BF16, Mg, N) };
            RadArgs ba { bt, 6, p, 5, dscr.ptr, static_cast<int64_t>(sc_bytes), nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_moe_gather", ba, s) && dy.download(hy_bw.data());
            const double err = bf16_ulp_check(hy_ref, hy_bw, 2.0, 1e-3);
            report(lbl, "moe_gather", ok && err <= 1.0, err, 1.0);
        }
    }

    /* 12f. moe_gemm (BF16, stacked 3D + WTAB pointer table + a_order="sorted" + off[0]>0 protected sentinel!) */
    const int64_t MG = 7, EG = 8, KG_top = 2, TG = MG * KG_top, NG = 64, KK = 256;
    /* Non-identity sorted_tok with dropped -1 slots at rows 12..13 (tail zeroed), AND both decode (<=2) & prefill (>=3)! */
    const uint16_t kProtSentinel = rad_f32_to_bf16(7.25f);
    std::vector<int32_t> gst  = { 13, 11,  9, 2, 7, 4,  0,  5,  10, 1, 6,  3,  -1, -1 };
    std::vector<int32_t> goff = { 0, 4, 5, 6, 9, 10, 11, 12, 12 };
    /* Protected-slice offsets (off[0] = 2 > 0): rows 0..1 owned by regular experts MUST NOT be overwritten! */
    std::vector<int32_t> goff_prot = { 2, 6, 7, 8, 11, 12, 12, 12, 12 };
    auto check_prot_preserved = [&](const std::vector<uint16_t>& y, int64_t n_cols) {
        for (int64_t r = 0; r < goff_prot[0]; ++r)
            for (int64_t c = 0; c < n_cols; ++c)
                if (y[static_cast<size_t>(r * n_cols + c)] != kProtSentinel) return false;
        return true;
    };
    {
        std::vector<uint16_t> ha(MG * KK), hw(EG * NG * KK);
        std::vector<uint16_t> hy_ref(TG * NG, 0x5555), hy_bw(TG * NG, 0x5555);
        for (auto& v : ha) v = rad_f32_to_bf16(rand_f32(0.4f));
        for (auto& v : hw) v = rad_f32_to_bf16(rand_f32(0.4f));
        RadParam p[] = { P_I("M", MG), P_I("N", NG), P_I("K", KK), P_I("n_expert", EG),
                         P_I("top_k", KG_top), P_S("a_order", "token"), P_S("dtype", "bf16") };
        RadTensor rt[] = { make_2d(ha.data(), RAD_BF16, MG, KK), make_3d(hw.data(), RAD_BF16, EG, NG, KK),
                           make_1d(gst.data(), RAD_I32, TG), make_1d(goff.data(), RAD_I32, EG + 1),
                           make_2d(hy_ref.data(), RAD_BF16, TG, NG) };
        RadArgs ra { rt, 5, p, 7, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "moe_gemm", ra);
        if (g_dry_run) { report("bw_moe_gemm(nonid+drop)", "moe_gemm", ok && (bw.find_kernel("bw_moe_gemm") != nullptr), 0.0, 1.0); }
        else {
            DevBuf da(ha.size() * 2), dw(hw.size() * 2), dst(TG * 4), doff((EG + 1) * 4), dy(hy_bw.size() * 2);
            ok = ok && da.upload(ha.data()) && dw.upload(hw.data()) && dst.upload(gst.data()) &&
                 doff.upload(goff.data()) && dy.upload(hy_bw.data());
            RadTensor bt[] = { make_2d(da.ptr, RAD_BF16, MG, KK), make_3d(dw.ptr, RAD_BF16, EG, NG, KK),
                               make_1d(dst.ptr, RAD_I32, TG), make_1d(doff.ptr, RAD_I32, EG + 1),
                               make_2d(dy.ptr, RAD_BF16, TG, NG) };
            RadArgs ba { bt, 5, p, 7, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_moe_gemm", ba, s) && dy.download(hy_bw.data());
            const double err = bf16_ulp_check(hy_ref, hy_bw, 3.0, 2e-3);
            /* Also launch with goff_prot (off[0]=2) and verify rows 0..1 retain kProtSentinel untouched! */
            std::vector<uint16_t> hy_prot(TG * NG, kProtSentinel);
            ok = ok && doff.upload(goff_prot.data()) && dy.upload(hy_prot.data()) &&
                 launch_bw_ok(bw, "bw_moe_gemm", ba, s) && dy.download(hy_prot.data()) &&
                 check_prot_preserved(hy_prot, NG);
            report("bw_moe_gemm(nonid+prot)", "moe_gemm", ok && err <= 1.0, err, 1.0);
        }

        /* WTAB (stride[0] == 0 pointer table) + a_order="sorted" */
        std::vector<uint16_t> ha_s(TG * KK);
        for (auto& v : ha_s) v = rad_f32_to_bf16(rand_f32(0.4f));
        std::vector<uint16_t> hy_sr(TG * NG, 0x5555), hy_sb(TG * NG, 0x5555);
        RadParam ps[] = { P_I("M", MG), P_I("N", NG), P_I("K", KK), P_I("n_expert", EG),
                          P_I("top_k", KG_top), P_S("a_order", "sorted"), P_S("dtype", "bf16") };
        std::vector<const void*> hptrs(EG);
        for (int64_t e = 0; e < EG; ++e) hptrs[e] = hw.data() + e * NG * KK;
        RadTensor wt_ref = make_3d(hptrs.data(), RAD_BF16, EG, NG, KK);
        wt_ref.stride[0] = 0;
        RadTensor rts[] = { make_2d(ha_s.data(), RAD_BF16, TG, KK), wt_ref,
                            make_1d(gst.data(), RAD_I32, TG), make_1d(goff.data(), RAD_I32, EG + 1),
                            make_2d(hy_sr.data(), RAD_BF16, TG, NG) };
        RadArgs ras { rts, 5, ps, 7, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool oks = launch_ref_ok(ref, "moe_gemm", ras);
        if (g_dry_run) { report("bw_moe_gemm(wtab+sorted)", "moe_gemm", oks && (bw.find_kernel("bw_moe_gemm") != nullptr), 0.0, 1.0); }
        else {
            DevBuf da(ha_s.size() * 2), dw(hw.size() * 2), dtab(EG * sizeof(void*)),
                   dst(TG * 4), doff((EG + 1) * 4), dy(hy_sb.size() * 2);
            std::vector<const void*> dptrs(EG);
            for (int64_t e = 0; e < EG; ++e)
                dptrs[e] = static_cast<const uint8_t*>(dw.ptr) + e * NG * KK * 2;
            oks = oks && da.upload(ha_s.data()) && dw.upload(hw.data()) && dtab.upload(dptrs.data()) &&
                  dst.upload(gst.data()) && doff.upload(goff.data()) && dy.upload(hy_sb.data());
            RadTensor wt_bw = make_3d(dtab.ptr, RAD_BF16, EG, NG, KK);
            wt_bw.stride[0] = 0;
            RadTensor bts[] = { make_2d(da.ptr, RAD_BF16, TG, KK), wt_bw,
                                make_1d(dst.ptr, RAD_I32, TG), make_1d(doff.ptr, RAD_I32, EG + 1),
                                make_2d(dy.ptr, RAD_BF16, TG, NG) };
            RadArgs bas { bts, 5, ps, 7, nullptr, 0, nullptr, 0, 1, -1, 0 };
            oks = oks && launch_bw_ok(bw, "bw_moe_gemm", bas, s) && dy.download(hy_sb.data());
            const double err = bf16_ulp_check(hy_sr, hy_sb, 3.0, 2e-3);
            report("bw_moe_gemm(wtab+sorted)", "moe_gemm", oks && err <= 1.0, err, 1.0);
        }
    }

    /* 12g. moe_gemm_q & moe_gemm_q_mod4: i8a8, fp8, w4a8, AND IQR-V4 TrellisMad! */
    const int64_t nkb = KK / 128;
    std::vector<int8_t> hAi8(MG * KK);
    std::vector<float>  hAs(MG * nkb);
    for (auto& v : hAi8) v = static_cast<int8_t>(static_cast<int>(rand_f32(40.0f)));
    for (auto& v : hAs)  v = 0.01f + std::fabs(rand_f32(0.02f));
    const RadTensor empty {};

    /* i8a8 (2-class and 4-class) */
    for (int ncls : { 2, 4 }) {
        const char* op = (ncls == 4) ? "moe_gemm_q_mod4" : "moe_gemm_q";
        const char* kn = (ncls == 4) ? "bw_moe_gemm_i8a8_mod4" : "bw_moe_gemm_i8a8";
        const int64_t ce = EG / ncls;
        std::vector<std::vector<int8_t>>   wcls(ncls, std::vector<int8_t>(ce * NG * KK));
        std::vector<std::vector<uint16_t>> scls(ncls, std::vector<uint16_t>(ce * NG * nkb));
        for (int q = 0; q < ncls; ++q) {
            for (auto& v : wcls[q]) v = static_cast<int8_t>(static_cast<int>(rand_f32(40.0f)));
            for (auto& v : scls[q]) v = rad_f32_to_bf16(0.01f + std::fabs(rand_f32(0.02f)));
        }
        std::vector<uint16_t> hy_ref(TG * NG, 0x5555), hy_bw(TG * NG, 0x5555);
        RadParam p[] = { P_I("M", MG), P_I("N", NG), P_I("K", KK), P_I("n_expert", EG),
                         P_I("top_k", KG_top), P_I("group", 128), P_S("a_order", "token"), P_S("dtype", "i8a8") };
        std::vector<RadTensor> rt;
        rt.push_back(make_2d(hAi8.data(), RAD_I8, MG, KK));
        rt.push_back(make_2d(hAs.data(), RAD_F32, MG, nkb));
        rt.push_back(make_3d(wcls[0].data(), RAD_I8, ce, NG, KK));
        rt.push_back(make_3d(scls[0].data(), RAD_BF16, ce, NG, nkb));
        rt.push_back(make_1d(gst.data(), RAD_I32, TG));
        rt.push_back(make_1d(goff.data(), RAD_I32, EG + 1));
        for (int q = 1; q < ncls; ++q) {
            rt.push_back(make_3d(wcls[q].data(), RAD_I8, ce, NG, KK));
            rt.push_back(make_3d(scls[q].data(), RAD_BF16, ce, NG, nkb));
        }
        rt.push_back(make_2d(hy_ref.data(), RAD_BF16, TG, NG));
        rt.push_back(empty);
        RadArgs ra { rt.data(), static_cast<int>(rt.size()), p, 8, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, op, ra);
        if (g_dry_run) { report(kn, op, ok && (bw.find_kernel(kn) != nullptr), 0.0, 1.0); }
        else {
            DevBuf da(hAi8.size()), das(hAs.size() * 4), dst(TG * 4), doff((EG + 1) * 4), dy(hy_bw.size() * 2);
            std::deque<DevBuf> dw, ds;
            ok = ok && da.upload(hAi8.data()) && das.upload(hAs.data()) && dst.upload(gst.data()) &&
                 doff.upload(goff.data()) && dy.upload(hy_bw.data());
            for (int q = 0; q < ncls; ++q) {
                dw.emplace_back(wcls[q].size());
                ds.emplace_back(scls[q].size() * 2);
                ok = ok && dw.back().upload(wcls[q].data()) && ds.back().upload(scls[q].data());
            }
            std::vector<RadTensor> bt;
            bt.push_back(make_2d(da.ptr, RAD_I8, MG, KK));
            bt.push_back(make_2d(das.ptr, RAD_F32, MG, nkb));
            bt.push_back(make_3d(dw[0].ptr, RAD_I8, ce, NG, KK));
            bt.push_back(make_3d(ds[0].ptr, RAD_BF16, ce, NG, nkb));
            bt.push_back(make_1d(dst.ptr, RAD_I32, TG));
            bt.push_back(make_1d(doff.ptr, RAD_I32, EG + 1));
            for (int q = 1; q < ncls; ++q) {
                bt.push_back(make_3d(dw[q].ptr, RAD_I8, ce, NG, KK));
                bt.push_back(make_3d(ds[q].ptr, RAD_BF16, ce, NG, nkb));
            }
            bt.push_back(make_2d(dy.ptr, RAD_BF16, TG, NG));
            bt.push_back(empty);
            RadArgs ba { bt.data(), static_cast<int>(bt.size()), p, 8, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, kn, ba, s) && dy.download(hy_bw.data());
            const double err = bf16_ulp_check(hy_ref, hy_bw, 2.0, 2e-3);
            report(kn, op, ok && err <= 1.0, err, 1.0);
        }
    }

    /* i8a8 extra: parts=2, N=48 (fy=24) + IQ8R group=256 + off[0]=2 protected sentinel + moe_i8 layout hooks! */
    {
        const int64_t Np = 48, G256 = 256, nkb256 = KK / G256, ce = EG / 2;
        const RadKernelInfo* ki8 = bw.find_kernel("bw_moe_gemm_i8a8");
        auto set_str = [](auto& dst, const char* s_) { std::snprintf(dst, sizeof(dst), "%s", s_); };
        /* Layout hook check 1: G=128 returns RAD_E_UNSUPPORTED (identity zero-copy streaming). */
        RadEncoding enc128 {};
        set_str(enc128.scheme, "affine"); enc128.n_planes = 2;
        set_str(enc128.plane[0].role, "codes"); enc128.plane[0].kind = RAD_PLANE_TILED; enc128.plane[0].dtype = RAD_I8;
        enc128.plane[0].block[0] = 1; enc128.plane[0].block[1] = 1;
        set_str(enc128.plane[1].role, "scale"); enc128.plane[1].kind = RAD_PLANE_TILED; enc128.plane[1].dtype = RAD_BF16;
        enc128.plane[1].block[0] = 1; enc128.plane[1].block[1] = 128;
        RadParam lp128[] = { P_I("M", MG), P_I("N", Np), P_I("K", KK), P_I("n_expert", EG), P_I("top_k", KG_top), P_I("group", 128), P_S("dtype", "i8a8") };
        const int sel0[1] = { 0 };
        RadTensor raw0[1] = { make_2d(nullptr, RAD_I8, Np, KK) };
        RadLayout Ltmp {};
        bool ok_ly = (ki8 && ki8->layout && ki8->layout(lp128, 7, 2, &enc128, sel0, raw0, 1, &Ltmp) == RAD_E_UNSUPPORTED);
        /* Layout hook check 2: IQ8R G=256 fuses 2-plane (RAD_U8 scale * RAD_BF16 scale.1) -> RAD_BF16! */
        RadEncoding enc256 {};
        set_str(enc256.scheme, "affine"); set_str(enc256.transform, "fwht128"); enc256.n_planes = 3;
        set_str(enc256.plane[0].role, "codes");   enc256.plane[0].kind = RAD_PLANE_TILED; enc256.plane[0].dtype = RAD_I8;
        enc256.plane[0].block[0] = 1; enc256.plane[0].block[1] = 1;
        set_str(enc256.plane[1].role, "scale");   enc256.plane[1].kind = RAD_PLANE_TILED; enc256.plane[1].dtype = RAD_U8;
        enc256.plane[1].block[0] = 1; enc256.plane[1].block[1] = G256;
        set_str(enc256.plane[2].role, "scale.1"); enc256.plane[2].kind = RAD_PLANE_TILED; enc256.plane[2].dtype = RAD_BF16;
        enc256.plane[2].block[0] = 1; enc256.plane[2].block[1] = 0;
        RadParam lp256[] = { P_I("M", MG), P_I("N", Np), P_I("K", KK), P_I("n_expert", EG), P_I("top_k", KG_top),
                             P_I("group", G256), P_I("parts", 2), P_S("a_order", "token"), P_S("dtype", "i8a8h") };
        const int sel_s[2] = { 1, 2 };
        std::vector<uint8_t>  su8(Np * nkb256, 64);
        std::vector<uint16_t> srow(Np, rad_f32_to_bf16(0.0005f));
        RadTensor raws[2] = { make_2d(su8.data(), RAD_U8, Np, nkb256), make_2d(srow.data(), RAD_BF16, Np, 1) };
        RadLayout Ls256 {};
        ok_ly = ok_ly && ki8 && ki8->layout && ki8->relayout &&
                ki8->layout(lp256, 9, 2, &enc256, sel0, raw0, 1, &Ltmp) == RAD_E_UNSUPPORTED &&
                ki8->layout(lp256, 9, 3, &enc256, sel_s, raws, 2, &Ls256) == RAD_OK &&
                Ls256.dtype == RAD_BF16 && Ls256.bytes == Np * nkb256 * 2;
        std::vector<uint16_t> fused_s(Np * nkb256, 0);
        if (ok_ly) ok_ly = ki8->relayout(lp256, 9, 3, &enc256, sel_s, raws, 2, fused_s.data(), Ls256.bytes) == RAD_OK;

        /* Run live GPU parity for parts=2, N=48 (fy=24) & group=256 + goff_prot (off[0]=2 preserved)! */
        std::vector<float> hAs256(MG * nkb256);
        for (auto& v : hAs256) v = 0.01f + std::fabs(rand_f32(0.02f));
        std::vector<int8_t>   w0(ce * Np * KK), w1(ce * Np * KK);
        std::vector<uint16_t> s0(ce * Np * nkb256), s1(ce * Np * nkb256);
        for (auto& v : w0) v = static_cast<int8_t>(static_cast<int>(rand_f32(40.0f)));
        for (auto& v : w1) v = static_cast<int8_t>(static_cast<int>(rand_f32(40.0f)));
        for (auto& v : s0) v = rad_f32_to_bf16(0.01f + std::fabs(rand_f32(0.02f)));
        for (auto& v : s1) v = rad_f32_to_bf16(0.01f + std::fabs(rand_f32(0.02f)));
        std::vector<uint16_t> hy_r(TG * Np, kProtSentinel), hy_b(TG * Np, kProtSentinel);
        for (int64_t i = goff_prot[0]; i < goff_prot[EG]; ++i) {
            int64_t e = 0; while (e + 1 < EG && goff_prot[e + 1] <= i) ++e;
            const int64_t tok = gst[i] / KG_top;
            const auto& wc = (e & 1) ? w1 : w0;
            const auto& sc = (e & 1) ? s1 : s0;
            const int64_t ix = e >> 1;
            for (int64_t n = 0; n < Np; ++n) {
                double acc = 0.0;
                for (int64_t kb = 0; kb < nkb256; ++kb) {
                    int32_t d = 0;
                    for (int64_t k = 0; k < G256; ++k)
                        d += int32_t(hAi8[tok * KK + kb * G256 + k]) * int32_t(wc[(ix * Np + n) * KK + kb * G256 + k]);
                    acc += double(d) * double(hAs256[tok * nkb256 + kb]) * double(rad_bf16_to_f32(sc[(ix * Np + n) * nkb256 + kb]));
                }
                hy_r[i * Np + n] = rad_f32_to_bf16(static_cast<float>(acc));
            }
        }
        for (int64_t i = goff_prot[EG]; i < TG; ++i)
            for (int64_t n = 0; n < Np; ++n) hy_r[i * Np + n] = 0;
        if (g_dry_run) {
            report("bw_moe_gemm_i8a8(parts2+g256+prot+layout)", "moe_gemm_q", ok_ly, 0.0, 1.0);
        } else {
            DevBuf da(hAi8.size()), das(hAs256.size() * 4), dw0(w0.size()), ds0(s0.size() * 2),
                   dw1(w1.size()), ds1(s1.size() * 2), dst(TG * 4), doff((EG + 1) * 4), dy(hy_b.size() * 2);
            ok_ly = ok_ly && da.upload(hAi8.data()) && das.upload(hAs256.data()) && dw0.upload(w0.data()) &&
                    ds0.upload(s0.data()) && dw1.upload(w1.data()) && ds1.upload(s1.data()) &&
                    dst.upload(gst.data()) && doff.upload(goff_prot.data()) && dy.upload(hy_b.data());
            RadTensor bt[] = { make_2d(da.ptr, RAD_I8, MG, KK), make_2d(das.ptr, RAD_F32, MG, nkb256),
                               make_3d(dw0.ptr, RAD_I8, ce, Np, KK), make_3d(ds0.ptr, RAD_BF16, ce, Np, nkb256),
                               make_1d(dst.ptr, RAD_I32, TG), make_1d(doff.ptr, RAD_I32, EG + 1),
                               make_3d(dw1.ptr, RAD_I8, ce, Np, KK), make_3d(ds1.ptr, RAD_BF16, ce, Np, nkb256),
                               make_2d(dy.ptr, RAD_BF16, TG, Np), empty };
            RadArgs ba { bt, 10, lp256, 9, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok_ly = ok_ly && launch_bw_ok(bw, "bw_moe_gemm_i8a8", ba, s) && dy.download(hy_b.data()) &&
                    check_prot_preserved(hy_b, Np);
            const double err = bf16_ulp_check(hy_r, hy_b, 2.0, 2e-3);
            report("bw_moe_gemm_i8a8(parts2+g256+prot+layout)", "moe_gemm_q", ok_ly && err <= 1.0, err, 1.0);
        }
    }

    /* i8a8 medium-T (T=80 <= 256): exercises bw_moe_gemm_i8a8_run_decode_kernel<1> (RCAP=8)! */
    {
        const int64_t ML = 10, KL_top = 8, TL = ML * KL_top, EL = 16, NL = 64, KL = 256, nkbL = KL / 128, ceL = EL / 2;
        std::vector<int32_t> loff(EL + 1, 0), lst(TL, 0);
        for (int64_t e = 0; e < EL; ++e) loff[e + 1] = loff[e] + static_cast<int32_t>(TL / EL);
        for (int64_t i = 0; i < TL; ++i) lst[i] = static_cast<int32_t>((i * 11) % TL);
        std::vector<int8_t>   hAL(ML * KL), w0L(ceL * NL * KL), w1L(ceL * NL * KL);
        std::vector<float>    hAsL(ML * nkbL);
        std::vector<uint16_t> s0L(ceL * NL * nkbL), s1L(ceL * NL * nkbL);
        for (auto& v : hAL)  v = static_cast<int8_t>(static_cast<int>(rand_f32(40.0f)));
        for (auto& v : w0L)  v = static_cast<int8_t>(static_cast<int>(rand_f32(40.0f)));
        for (auto& v : w1L)  v = static_cast<int8_t>(static_cast<int>(rand_f32(40.0f)));
        for (auto& v : hAsL) v = 0.01f + std::fabs(rand_f32(0.02f));
        for (auto& v : s0L)  v = rad_f32_to_bf16(0.01f + std::fabs(rand_f32(0.02f)));
        for (auto& v : s1L)  v = rad_f32_to_bf16(0.01f + std::fabs(rand_f32(0.02f)));
        std::vector<uint16_t> hy_ref(TL * NL, 0), hy_bw(TL * NL, 0);
        RadParam pL[] = { P_I("M", ML), P_I("N", NL), P_I("K", KL), P_I("n_expert", EL),
                          P_I("top_k", KL_top), P_I("group", 128), P_S("a_order", "token"), P_S("dtype", "i8a8") };
        RadTensor rtL[] = { make_2d(hAL.data(), RAD_I8, ML, KL), make_2d(hAsL.data(), RAD_F32, ML, nkbL),
                            make_3d(w0L.data(), RAD_I8, ceL, NL, KL), make_3d(s0L.data(), RAD_BF16, ceL, NL, nkbL),
                            make_1d(lst.data(), RAD_I32, TL), make_1d(loff.data(), RAD_I32, EL + 1),
                            make_3d(w1L.data(), RAD_I8, ceL, NL, KL), make_3d(s1L.data(), RAD_BF16, ceL, NL, nkbL),
                            make_2d(hy_ref.data(), RAD_BF16, TL, NL), empty };
        RadArgs raL { rtL, 10, pL, 8, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool okL = launch_ref_ok(ref, "moe_gemm_q", raL);
        if (g_dry_run) {
            report("bw_moe_gemm_i8a8(T80_run_TN1)", "moe_gemm_q", okL && (bw.find_kernel("bw_moe_gemm_i8a8") != nullptr), 0.0, 1.0);
        } else {
            DevBuf da(hAL.size()), das(hAsL.size() * 4), dw0(w0L.size()), ds0(s0L.size() * 2),
                   dw1(w1L.size()), ds1(s1L.size() * 2), dst(TL * 4), doff((EL + 1) * 4), dy(hy_bw.size() * 2);
            okL = okL && da.upload(hAL.data()) && das.upload(hAsL.data()) && dw0.upload(w0L.data()) &&
                  ds0.upload(s0L.data()) && dw1.upload(w1L.data()) && ds1.upload(s1L.data()) &&
                  dst.upload(lst.data()) && doff.upload(loff.data());
            RadTensor btL[] = { make_2d(da.ptr, RAD_I8, ML, KL), make_2d(das.ptr, RAD_F32, ML, nkbL),
                                make_3d(dw0.ptr, RAD_I8, ceL, NL, KL), make_3d(ds0.ptr, RAD_BF16, ceL, NL, nkbL),
                                make_1d(dst.ptr, RAD_I32, TL), make_1d(doff.ptr, RAD_I32, EL + 1),
                                make_3d(dw1.ptr, RAD_I8, ceL, NL, KL), make_3d(ds1.ptr, RAD_BF16, ceL, NL, nkbL),
                                make_2d(dy.ptr, RAD_BF16, TL, NL), empty };
            RadArgs baL { btL, 10, pL, 8, nullptr, 0, nullptr, 0, 1, -1, 0 };
            okL = okL && launch_bw_ok(bw, "bw_moe_gemm_i8a8", baL, s) && dy.download(hy_bw.data());
            const double err = bf16_ulp_check(hy_ref, hy_bw, 2.0, 2e-3);
            report("bw_moe_gemm_i8a8(T80_run_TN1)", "moe_gemm_q", okL && err <= 1.0, err, 1.0);
        }
    }

    /* Preserve global g_rng across new i8a8 run-decode tests so downstream test seeds stay deterministic. */
    {
        const uint32_t saved_rng_moe = g_rng;
        g_rng = 0x9E3779B9u;

    /* i8a8 run-grouped decode TN_ROWS=2 (fy=1040 >= 1024, partial last tile 1040%32==16,
     * sorted order, multi-tile run rlen=10 > kBM=8, off[0]>0 prefix preserved, dropped & trailing zeroed)! */
    {
        const int64_t MR = 4, KR_top = 8, TR = MR * KR_top, ER = 8, NR = 1040, KR = 256;
        const int64_t nkbR = KR / 128, ceR = ER / 2;
        std::vector<int32_t> roff(ER + 1, 2); /* off[0]=2 -> rows 0..1 untouched! */
        const int32_t counts[8] = { 1, 0, 2, 4, 10, 3, 5, 1 }; /* sum=26 -> off[8]=28, rows 28..31 zeroed! */
        for (int64_t e = 0; e < ER; ++e) roff[e + 1] = roff[e] + counts[e];
        std::vector<int32_t> rst(TR, -1);
        for (int64_t i = 2; i < 28; ++i) rst[i] = static_cast<int32_t>((i * 7) % TR);
        rst[12] = -1; /* dropped slot inside an active run (rlen=10) */
        std::vector<int8_t>   hAR(TR * KR), w0R(ceR * NR * KR), w1R(ceR * NR * KR);
        std::vector<float>    hAsR(TR * nkbR);
        std::vector<uint16_t> s0R(ceR * NR * nkbR), s1R(ceR * NR * nkbR);
        for (auto& v : hAR)  v = static_cast<int8_t>(static_cast<int>(rand_f32(40.0f)));
        for (auto& v : w0R)  v = static_cast<int8_t>(static_cast<int>(rand_f32(40.0f)));
        for (auto& v : w1R)  v = static_cast<int8_t>(static_cast<int>(rand_f32(40.0f)));
        for (auto& v : hAsR) v = 0.01f + std::fabs(rand_f32(0.02f));
        for (auto& v : s0R)  v = rad_f32_to_bf16(0.01f + std::fabs(rand_f32(0.02f)));
        for (auto& v : s1R)  v = rad_f32_to_bf16(0.01f + std::fabs(rand_f32(0.02f)));
        const uint16_t sentinel = rad_f32_to_bf16(7.5f);
        std::vector<uint16_t> hy_ref(TR * NR, sentinel), hy_bw(TR * NR, sentinel);
        RadParam pR[] = { P_I("M", MR), P_I("N", NR), P_I("K", KR), P_I("n_expert", ER),
                          P_I("top_k", KR_top), P_I("group", 128), P_S("a_order", "sorted"), P_S("dtype", "i8a8") };
        RadTensor rtR[] = { make_2d(hAR.data(), RAD_I8, TR, KR), make_2d(hAsR.data(), RAD_F32, TR, nkbR),
                            make_3d(w0R.data(), RAD_I8, ceR, NR, KR), make_3d(s0R.data(), RAD_BF16, ceR, NR, nkbR),
                            make_1d(rst.data(), RAD_I32, TR), make_1d(roff.data(), RAD_I32, ER + 1),
                            make_3d(w1R.data(), RAD_I8, ceR, NR, KR), make_3d(s1R.data(), RAD_BF16, ceR, NR, nkbR),
                            make_2d(hy_ref.data(), RAD_BF16, TR, NR), empty };
        RadArgs raR { rtR, 10, pR, 8, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool okR = launch_ref_ok(ref, "moe_gemm_q", raR);
        /* libref zeroes rows < off[0] unconditionally; restore sentinel on [0, off[0]) to match libbw contract! */
        std::fill(hy_ref.begin(), hy_ref.begin() + 2 * NR, sentinel);
        if (g_dry_run) {
            report("bw_moe_gemm_i8a8(run_TN2+rlen10+off0)", "moe_gemm_q", okR && (bw.find_kernel("bw_moe_gemm_i8a8") != nullptr), 0.0, 1.0);
        } else {
            DevBuf da(hAR.size()), das(hAsR.size() * 4), dw0(w0R.size()), ds0(s0R.size() * 2),
                   dw1(w1R.size()), ds1(s1R.size() * 2), dst(TR * 4), doff((ER + 1) * 4), dy(hy_bw.size() * 2);
            okR = okR && da.upload(hAR.data()) && das.upload(hAsR.data()) && dw0.upload(w0R.data()) &&
                  ds0.upload(s0R.data()) && dw1.upload(w1R.data()) && ds1.upload(s1R.data()) &&
                  dst.upload(rst.data()) && doff.upload(roff.data()) && dy.upload(hy_bw.data());
            RadTensor btR[] = { make_2d(da.ptr, RAD_I8, TR, KR), make_2d(das.ptr, RAD_F32, TR, nkbR),
                                make_3d(dw0.ptr, RAD_I8, ceR, NR, KR), make_3d(ds0.ptr, RAD_BF16, ceR, NR, nkbR),
                                make_1d(dst.ptr, RAD_I32, TR), make_1d(doff.ptr, RAD_I32, ER + 1),
                                make_3d(dw1.ptr, RAD_I8, ceR, NR, KR), make_3d(ds1.ptr, RAD_BF16, ceR, NR, nkbR),
                                make_2d(dy.ptr, RAD_BF16, TR, NR), empty };
            RadArgs baR { btR, 10, pR, 8, nullptr, 0, nullptr, 0, 1, -1, 0 };
            okR = okR && launch_bw_ok(bw, "bw_moe_gemm_i8a8", baR, s) && dy.download(hy_bw.data());
            bool prefix_ok = true;
            for (int64_t idx = 0; idx < 2 * NR; ++idx) if (hy_bw[idx] != sentinel) prefix_ok = false;
            bool zero_ok = true;
            for (int64_t idx = 12 * NR; idx < 13 * NR; ++idx) if (hy_bw[idx] != 0) zero_ok = false;
            for (int64_t idx = 28 * NR; idx < TR * NR; ++idx) if (hy_bw[idx] != 0) zero_ok = false;
            const double err = bf16_ulp_check(hy_ref, hy_bw, 2.0, 2e-3);
            report("bw_moe_gemm_i8a8(run_TN2+rlen10+off0)", "moe_gemm_q", okR && prefix_ok && zero_ok && err <= 1.0, err, 1.0);
        }
    }

    /* i8a8 run-decode edge cases: unaligned W (+4B/+1B), non-contig A, F32 weight scales, ag_shift=1, N_odd != N */
    {
        const int64_t ME = 2, KE_top = 4, TE = ME * KE_top, EE = 4, NE0 = 48, NE1 = 32, KE = 256;
        const int64_t nkbE = KE / 128, nagE = KE / 256, ceE = EE / 2;
        std::vector<int32_t> eoff = { 0, 2, 5, 6, 8 };
        std::vector<int32_t> est  = { 0, 4, 1, 5, 2, 3, 6, 7 };
        const int64_t a_stride = KE + 1; /* non-4B-aligned stride -> exercises !a_c4 + !w_a4 byte-wise paths! */
        std::vector<int8_t> hAE(ME * a_stride, 0), w0E(ceE * NE0 * KE + 4, 0), w1E(ceE * NE1 * KE + 1, 0);
        std::vector<float>  hAsE(ME * nagE), s0E(ceE * NE0 * nkbE), s1E(ceE * NE1 * nkbE);
        for (auto& v : hAE)  v = static_cast<int8_t>(static_cast<int>(rand_f32(30.0f)));
        for (auto& v : w0E)  v = static_cast<int8_t>(static_cast<int>(rand_f32(30.0f)));
        for (auto& v : w1E)  v = static_cast<int8_t>(static_cast<int>(rand_f32(30.0f)));
        for (auto& v : hAsE) v = 0.01f + std::fabs(rand_f32(0.02f));
        for (auto& v : s0E)  v = 0.01f + std::fabs(rand_f32(0.02f));
        for (auto& v : s1E)  v = 0.01f + std::fabs(rand_f32(0.02f));
        std::vector<uint16_t> hy_ref(TE * NE0, 0), hy_bw(TE * NE0, 0);
        RadParam pE[] = { P_I("M", ME), P_I("N", NE0), P_I("K", KE), P_I("N_odd", NE1), P_I("K_odd", KE),
                          P_I("n_expert", EE), P_I("top_k", KE_top), P_I("group", 128), P_I("a_group", 256),
                          P_S("a_order", "token"), P_S("dtype", "i8a8") };
        RadTensor tA_ref = make_2d(hAE.data(), RAD_I8, ME, KE); tA_ref.stride[0] = a_stride;
        RadTensor rtE[] = { tA_ref, make_2d(hAsE.data(), RAD_F32, ME, nagE),
                            make_3d(w0E.data() + 4, RAD_I8, ceE, NE0, KE), make_3d(s0E.data(), RAD_F32, ceE, NE0, nkbE),
                            make_1d(est.data(), RAD_I32, TE), make_1d(eoff.data(), RAD_I32, EE + 1),
                            make_3d(w1E.data() + 1, RAD_I8, ceE, NE1, KE), make_3d(s1E.data(), RAD_F32, ceE, NE1, nkbE),
                            make_2d(hy_ref.data(), RAD_BF16, TE, NE0), empty };
        RadArgs raE { rtE, 10, pE, 11, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool okE = launch_ref_ok(ref, "moe_gemm_q", raE);
        if (g_dry_run) {
            report("bw_moe_gemm_i8a8(run_unaligned+f32s+ag256+Nodd)", "moe_gemm_q", okE && (bw.find_kernel("bw_moe_gemm_i8a8") != nullptr), 0.0, 1.0);
        } else {
            DevBuf da(hAE.size()), das(hAsE.size() * 4), dw0(w0E.size()), ds0(s0E.size() * 4),
                   dw1(w1E.size()), ds1(s1E.size() * 4), dst(TE * 4), doff((EE + 1) * 4), dy(hy_bw.size() * 2);
            okE = okE && da.upload(hAE.data()) && das.upload(hAsE.data()) && dw0.upload(w0E.data()) &&
                  ds0.upload(s0E.data()) && dw1.upload(w1E.data()) && ds1.upload(s1E.data()) &&
                  dst.upload(est.data()) && doff.upload(eoff.data());
            RadTensor tA_bw = make_2d(da.ptr, RAD_I8, ME, KE); tA_bw.stride[0] = a_stride;
            RadTensor btE[] = { tA_bw, make_2d(das.ptr, RAD_F32, ME, nagE),
                                make_3d(static_cast<int8_t*>(dw0.ptr) + 4, RAD_I8, ceE, NE0, KE),
                                make_3d(ds0.ptr, RAD_F32, ceE, NE0, nkbE),
                                make_1d(dst.ptr, RAD_I32, TE), make_1d(doff.ptr, RAD_I32, EE + 1),
                                make_3d(static_cast<int8_t*>(dw1.ptr) + 1, RAD_I8, ceE, NE1, KE),
                                make_3d(ds1.ptr, RAD_F32, ceE, NE1, nkbE),
                                make_2d(dy.ptr, RAD_BF16, TE, NE0), empty };
            RadArgs baE { btE, 10, pE, 11, nullptr, 0, nullptr, 0, 1, -1, 0 };
            okE = okE && launch_bw_ok(bw, "bw_moe_gemm_i8a8", baE, s) && dy.download(hy_bw.data());
            const double err = bf16_ulp_check(hy_ref, hy_bw, 2.0, 2e-3);
            report("bw_moe_gemm_i8a8(run_unaligned+f32s+ag256+Nodd)", "moe_gemm_q", okE && err <= 1.0, err, 1.0);
        }
    }

    /* i8a8 large-E fallback (n_expert=520 > 512, T=8 <= 64): exercises bw_moe_gemm_i8a8_decode_kernel! */
    {
        const int64_t MB = 1, KB_top = 8, TB = 8, EB = 520, NB = 32, KB = 128, nkbB = 1, ceB = EB / 2;
        std::vector<int32_t> boff(EB + 1, 0), bst(TB, 0);
        for (int64_t e = 0; e < EB; ++e) {
            const int32_t c = (e == 0 || e == 1 || e == 100 || e == 257 || e == 300 || e == 401 || e == 518 || e == 519) ? 1 : 0;
            boff[e + 1] = boff[e] + c;
        }
        for (int64_t i = 0; i < TB; ++i) bst[i] = static_cast<int32_t>(i);
        std::vector<int8_t>   hAB(MB * KB), w0B(ceB * NB * KB), w1B(ceB * NB * KB);
        std::vector<float>    hAsB(MB * nkbB);
        std::vector<uint16_t> s0B(ceB * NB * nkbB), s1B(ceB * NB * nkbB);
        for (auto& v : hAB)  v = static_cast<int8_t>(static_cast<int>(rand_f32(30.0f)));
        for (auto& v : w0B)  v = static_cast<int8_t>(static_cast<int>(rand_f32(30.0f)));
        for (auto& v : w1B)  v = static_cast<int8_t>(static_cast<int>(rand_f32(30.0f)));
        for (auto& v : hAsB) v = 0.02f;
        for (auto& v : s0B)  v = rad_f32_to_bf16(0.02f);
        for (auto& v : s1B)  v = rad_f32_to_bf16(0.02f);
        std::vector<uint16_t> hy_ref(TB * NB, 0), hy_bw(TB * NB, 0);
        RadParam pB[] = { P_I("M", MB), P_I("N", NB), P_I("K", KB), P_I("n_expert", EB),
                          P_I("top_k", KB_top), P_I("group", 128), P_S("a_order", "token"), P_S("dtype", "i8a8") };
        RadTensor rtB[] = { make_2d(hAB.data(), RAD_I8, MB, KB), make_2d(hAsB.data(), RAD_F32, MB, nkbB),
                            make_3d(w0B.data(), RAD_I8, ceB, NB, KB), make_3d(s0B.data(), RAD_BF16, ceB, NB, nkbB),
                            make_1d(bst.data(), RAD_I32, TB), make_1d(boff.data(), RAD_I32, EB + 1),
                            make_3d(w1B.data(), RAD_I8, ceB, NB, KB), make_3d(s1B.data(), RAD_BF16, ceB, NB, nkbB),
                            make_2d(hy_ref.data(), RAD_BF16, TB, NB), empty };
        RadArgs raB { rtB, 10, pB, 8, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool okB = launch_ref_ok(ref, "moe_gemm_q", raB);
        if (g_dry_run) {
            report("bw_moe_gemm_i8a8(E520_decode_fallback)", "moe_gemm_q", okB && (bw.find_kernel("bw_moe_gemm_i8a8") != nullptr), 0.0, 1.0);
        } else {
            DevBuf da(hAB.size()), das(hAsB.size() * 4), dw0(w0B.size()), ds0(s0B.size() * 2),
                   dw1(w1B.size()), ds1(s1B.size() * 2), dst(TB * 4), doff((EB + 1) * 4), dy(hy_bw.size() * 2);
            okB = okB && da.upload(hAB.data()) && das.upload(hAsB.data()) && dw0.upload(w0B.data()) &&
                  ds0.upload(s0B.data()) && dw1.upload(w1B.data()) && ds1.upload(s1B.data()) &&
                  dst.upload(bst.data()) && doff.upload(boff.data());
            RadTensor btB[] = { make_2d(da.ptr, RAD_I8, MB, KB), make_2d(das.ptr, RAD_F32, MB, nkbB),
                                make_3d(dw0.ptr, RAD_I8, ceB, NB, KB), make_3d(ds0.ptr, RAD_BF16, ceB, NB, nkbB),
                                make_1d(dst.ptr, RAD_I32, TB), make_1d(doff.ptr, RAD_I32, EB + 1),
                                make_3d(dw1.ptr, RAD_I8, ceB, NB, KB), make_3d(ds1.ptr, RAD_BF16, ceB, NB, nkbB),
                                make_2d(dy.ptr, RAD_BF16, TB, NB), empty };
            RadArgs baB { btB, 10, pB, 8, nullptr, 0, nullptr, 0, 1, -1, 0 };
            okB = okB && launch_bw_ok(bw, "bw_moe_gemm_i8a8", baB, s) && dy.download(hy_bw.data());
            const double err = bf16_ulp_check(hy_ref, hy_bw, 2.0, 2e-3);
            report("bw_moe_gemm_i8a8(E520_decode_fallback)", "moe_gemm_q", okB && err <= 1.0, err, 1.0);
        }
    }

    /* i8a8 prefill-T (T=288 > 256): exercises bw_moe_gemm_i8a8_kernel IMMA path! */
    {
        const int64_t MP = 36, KP_top = 8, TP = MP * KP_top, EP = 16, NP = 64, KP = 256, nkbP = KP / 128, ceP = EP / 2;
        std::vector<int32_t> poff(EP + 1, 0), pst(TP, 0);
        for (int64_t e = 0; e < EP; ++e) poff[e + 1] = poff[e] + static_cast<int32_t>(TP / EP);
        for (int64_t i = 0; i < TP; ++i) pst[i] = static_cast<int32_t>((i * 13) % TP);
        std::vector<int8_t>   hAP(MP * KP), w0P(ceP * NP * KP), w1P(ceP * NP * KP);
        std::vector<float>    hAsP(MP * nkbP);
        std::vector<uint16_t> s0P(ceP * NP * nkbP), s1P(ceP * NP * nkbP);
        for (auto& v : hAP)  v = static_cast<int8_t>(static_cast<int>(rand_f32(40.0f)));
        for (auto& v : w0P)  v = static_cast<int8_t>(static_cast<int>(rand_f32(40.0f)));
        for (auto& v : w1P)  v = static_cast<int8_t>(static_cast<int>(rand_f32(40.0f)));
        for (auto& v : hAsP) v = 0.01f + std::fabs(rand_f32(0.02f));
        for (auto& v : s0P)  v = rad_f32_to_bf16(0.01f + std::fabs(rand_f32(0.02f)));
        for (auto& v : s1P)  v = rad_f32_to_bf16(0.01f + std::fabs(rand_f32(0.02f)));
        std::vector<uint16_t> hy_ref(TP * NP, 0), hy_bw(TP * NP, 0);
        RadParam pP[] = { P_I("M", MP), P_I("N", NP), P_I("K", KP), P_I("n_expert", EP),
                          P_I("top_k", KP_top), P_I("group", 128), P_S("a_order", "token"), P_S("dtype", "i8a8") };
        RadTensor rtP[] = { make_2d(hAP.data(), RAD_I8, MP, KP), make_2d(hAsP.data(), RAD_F32, MP, nkbP),
                            make_3d(w0P.data(), RAD_I8, ceP, NP, KP), make_3d(s0P.data(), RAD_BF16, ceP, NP, nkbP),
                            make_1d(pst.data(), RAD_I32, TP), make_1d(poff.data(), RAD_I32, EP + 1),
                            make_3d(w1P.data(), RAD_I8, ceP, NP, KP), make_3d(s1P.data(), RAD_BF16, ceP, NP, nkbP),
                            make_2d(hy_ref.data(), RAD_BF16, TP, NP), empty };
        RadArgs raP { rtP, 10, pP, 8, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool okP = launch_ref_ok(ref, "moe_gemm_q", raP);
        if (g_dry_run) {
            report("bw_moe_gemm_i8a8(T288_imma)", "moe_gemm_q", okP && (bw.find_kernel("bw_moe_gemm_i8a8") != nullptr), 0.0, 1.0);
        } else {
            DevBuf da(hAP.size()), das(hAsP.size() * 4), dw0(w0P.size()), ds0(s0P.size() * 2),
                   dw1(w1P.size()), ds1(s1P.size() * 2), dst(TP * 4), doff((EP + 1) * 4), dy(hy_bw.size() * 2);
            okP = okP && da.upload(hAP.data()) && das.upload(hAsP.data()) && dw0.upload(w0P.data()) &&
                  ds0.upload(s0P.data()) && dw1.upload(w1P.data()) && ds1.upload(s1P.data()) &&
                  dst.upload(pst.data()) && doff.upload(poff.data());
            RadTensor btP[] = { make_2d(da.ptr, RAD_I8, MP, KP), make_2d(das.ptr, RAD_F32, MP, nkbP),
                                make_3d(dw0.ptr, RAD_I8, ceP, NP, KP), make_3d(ds0.ptr, RAD_BF16, ceP, NP, nkbP),
                                make_1d(dst.ptr, RAD_I32, TP), make_1d(doff.ptr, RAD_I32, EP + 1),
                                make_3d(dw1.ptr, RAD_I8, ceP, NP, KP), make_3d(ds1.ptr, RAD_BF16, ceP, NP, nkbP),
                                make_2d(dy.ptr, RAD_BF16, TP, NP), empty };
            RadArgs baP { btP, 10, pP, 8, nullptr, 0, nullptr, 0, 1, -1, 0 };
            okP = okP && launch_bw_ok(bw, "bw_moe_gemm_i8a8", baP, s) && dy.download(hy_bw.data());
            const double err = bf16_ulp_check(hy_ref, hy_bw, 2.0, 2e-3);
            report("bw_moe_gemm_i8a8(T288_imma)", "moe_gemm_q", okP && err <= 1.0, err, 1.0);
        }
    }
        g_rng = saved_rng_moe;
    }

    /* w4a8 (2-class, RAD_I4 weights + RAD_BF16 scales + RAD_I8 activations) */
    {
        const int64_t ce = EG / 2;
        std::vector<uint8_t>  w0(ce * NG * (KK / 2)), w1(ce * NG * (KK / 2));
        std::vector<uint16_t> s0(ce * NG * nkb), s1(ce * NG * nkb);
        for (auto& v : w0) v = static_cast<uint8_t>(rand_u32() & 0xFFu);
        for (auto& v : w1) v = static_cast<uint8_t>(rand_u32() & 0xFFu);
        for (auto& v : s0) v = rad_f32_to_bf16(0.02f + std::fabs(rand_f32(0.03f)));
        for (auto& v : s1) v = rad_f32_to_bf16(0.02f + std::fabs(rand_f32(0.03f)));
        std::vector<uint16_t> hy_ref(TG * NG, 0), hy_bw(TG * NG, 0);
        RadParam p[] = { P_I("M", MG), P_I("N", NG), P_I("K", KK), P_I("n_expert", EG),
                         P_I("top_k", KG_top), P_I("group", 128), P_S("a_order", "token"), P_S("dtype", "w4a8") };
        RadTensor rt[] = { make_2d(hAi8.data(), RAD_I8, MG, KK), make_2d(hAs.data(), RAD_F32, MG, nkb),
                           make_3d(w0.data(), RAD_I4, ce, NG, KK), make_3d(s0.data(), RAD_BF16, ce, NG, nkb),
                           make_1d(gst.data(), RAD_I32, TG), make_1d(goff.data(), RAD_I32, EG + 1),
                           make_3d(w1.data(), RAD_I4, ce, NG, KK), make_3d(s1.data(), RAD_BF16, ce, NG, nkb),
                           make_2d(hy_ref.data(), RAD_BF16, TG, NG), empty };
        RadArgs ra { rt, 10, p, 8, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "moe_gemm_q", ra);
        if (g_dry_run) { report("bw_moe_gemm_w4a8", "moe_gemm_q", ok, 0.0, 1.0); }
        else {
            DevBuf da(hAi8.size()), das(hAs.size() * 4), dw0(w0.size()), ds0(s0.size() * 2),
                   dst(TG * 4), doff((EG + 1) * 4), dw1(w1.size()), ds1(s1.size() * 2), dy(hy_bw.size() * 2);
            ok = ok && da.upload(hAi8.data()) && das.upload(hAs.data()) && dw0.upload(w0.data()) &&
                 ds0.upload(s0.data()) && dst.upload(gst.data()) && doff.upload(goff.data()) &&
                 dw1.upload(w1.data()) && ds1.upload(s1.data()) && dy.upload(hy_bw.data());
            RadTensor bt[] = { make_2d(da.ptr, RAD_I8, MG, KK), make_2d(das.ptr, RAD_F32, MG, nkb),
                               make_3d(dw0.ptr, RAD_I4, ce, NG, KK), make_3d(ds0.ptr, RAD_BF16, ce, NG, nkb),
                               make_1d(dst.ptr, RAD_I32, TG), make_1d(doff.ptr, RAD_I32, EG + 1),
                               make_3d(dw1.ptr, RAD_I4, ce, NG, KK), make_3d(ds1.ptr, RAD_BF16, ce, NG, nkb),
                               make_2d(dy.ptr, RAD_BF16, TG, NG), empty };
            RadArgs ba { bt, 10, p, 8, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_moe_gemm_w4a8", ba, s) && dy.download(hy_bw.data());
            const double err = bf16_ulp_check(hy_ref, hy_bw, 2.0, 2e-3);
            report("bw_moe_gemm_w4a8", "moe_gemm_q", ok && err <= 1.0, err, 1.0);
        }
    }

    /* fp8 (2-class and 4-class) */
    {
        std::vector<uint8_t> hAfp8(MG * KK);
        for (auto& v : hAfp8) v = rad_f32_to_fp8e4m3(rand_f32(2.0f));
        for (int ncls : { 2, 4 }) {
            const char* op = (ncls == 4) ? "moe_gemm_q_mod4" : "moe_gemm_q";
            const char* kn = (ncls == 4) ? "bw_moe_gemm_fp8_mod4" : "bw_moe_gemm_fp8";
            const int64_t ce = EG / ncls, srows = (NG + 127) / 128;
            std::vector<std::vector<uint8_t>>  wcls(ncls, std::vector<uint8_t>(ce * NG * KK));
            std::vector<std::vector<uint16_t>> scls(ncls, std::vector<uint16_t>(ce * srows * nkb));
            for (int q = 0; q < ncls; ++q) {
                for (auto& v : wcls[q]) v = rad_f32_to_fp8e4m3(rand_f32(2.0f));
                for (auto& v : scls[q]) v = rad_f32_to_bf16(0.2f + std::fabs(rand_f32(0.2f)));
            }
            std::vector<uint16_t> hy_ref(TG * NG, 0x5555), hy_bw(TG * NG, 0x5555);
            RadParam p[] = { P_I("M", MG), P_I("N", NG), P_I("K", KK), P_I("n_expert", EG),
                             P_I("top_k", KG_top), P_I("group", 128), P_S("a_order", "token"), P_S("dtype", "fp8a8") };
            std::vector<RadTensor> rt;
            rt.push_back(make_2d(hAfp8.data(), RAD_F8E4M3, MG, KK));
            rt.push_back(make_2d(hAs.data(), RAD_F32, MG, nkb));
            rt.push_back(make_3d(wcls[0].data(), RAD_F8E4M3, ce, NG, KK));
            rt.push_back(make_3d(scls[0].data(), RAD_BF16, ce, srows, nkb));
            rt.push_back(make_1d(gst.data(), RAD_I32, TG));
            rt.push_back(make_1d(goff.data(), RAD_I32, EG + 1));
            for (int q = 1; q < ncls; ++q) {
                rt.push_back(make_3d(wcls[q].data(), RAD_F8E4M3, ce, NG, KK));
                rt.push_back(make_3d(scls[q].data(), RAD_BF16, ce, srows, nkb));
            }
            rt.push_back(make_2d(hy_ref.data(), RAD_BF16, TG, NG));
            rt.push_back(empty);
            RadArgs ra { rt.data(), static_cast<int>(rt.size()), p, 8, nullptr, 0, nullptr, 0, 1, -1, 0 };
            bool ok = launch_ref_ok(ref, op, ra);
            if (g_dry_run) { report(kn, op, ok && (bw.find_kernel(kn) != nullptr), 0.0, 1.0); }
            else {
                DevBuf da(hAfp8.size()), das(hAs.size() * 4), dst(TG * 4), doff((EG + 1) * 4), dy(hy_bw.size() * 2);
                std::deque<DevBuf> dw, ds;
                ok = ok && da.upload(hAfp8.data()) && das.upload(hAs.data()) && dst.upload(gst.data()) &&
                     doff.upload(goff.data()) && dy.upload(hy_bw.data());
                for (int q = 0; q < ncls; ++q) {
                    dw.emplace_back(wcls[q].size());
                    ds.emplace_back(scls[q].size() * 2);
                    ok = ok && dw.back().upload(wcls[q].data()) && ds.back().upload(scls[q].data());
                }
                std::vector<RadTensor> bt;
                bt.push_back(make_2d(da.ptr, RAD_F8E4M3, MG, KK));
                bt.push_back(make_2d(das.ptr, RAD_F32, MG, nkb));
                bt.push_back(make_3d(dw[0].ptr, RAD_F8E4M3, ce, NG, KK));
                bt.push_back(make_3d(ds[0].ptr, RAD_BF16, ce, srows, nkb));
                bt.push_back(make_1d(dst.ptr, RAD_I32, TG));
                bt.push_back(make_1d(doff.ptr, RAD_I32, EG + 1));
                for (int q = 1; q < ncls; ++q) {
                    bt.push_back(make_3d(dw[q].ptr, RAD_F8E4M3, ce, NG, KK));
                    bt.push_back(make_3d(ds[q].ptr, RAD_BF16, ce, srows, nkb));
                }
                bt.push_back(make_2d(dy.ptr, RAD_BF16, TG, NG));
                bt.push_back(empty);
                RadArgs ba { bt.data(), static_cast<int>(bt.size()), p, 8, nullptr, 0, nullptr, 0, 1, -1, 0 };
                ok = ok && launch_bw_ok(bw, kn, ba, s) && dy.download(hy_bw.data());
                const double err = bf16_ulp_check(hy_ref, hy_bw, 2.0, 2e-3);
                report(kn, op, ok && err <= 1.0, err, 1.0);
            }
        }

        /* FP8 extra: partial last block N=160 (ws_rblk=128 -> srows=2) + fp8a8f32 (RAD_F32 scales) + absent w_scale on class 1 + goff_prot! */
        {
            const int64_t Nf = 160, ce = EG / 2, srows = (Nf + 127) / 128; /* 2 */
            std::vector<uint8_t> w0(ce * Nf * KK), w1(ce * Nf * KK);
            std::vector<float>   s0(ce * srows * nkb);
            for (auto& v : w0) v = rad_f32_to_fp8e4m3(rand_f32(2.0f));
            for (auto& v : w1) v = rad_f32_to_fp8e4m3(rand_f32(2.0f));
            for (auto& v : s0) v = 0.2f + std::fabs(rand_f32(0.2f));
            std::vector<uint16_t> hy_r(TG * Nf, kProtSentinel), hy_b(TG * Nf, kProtSentinel);
            for (int64_t i = goff_prot[0]; i < goff_prot[EG]; ++i) {
                int64_t e = 0; while (e + 1 < EG && goff_prot[e + 1] <= i) ++e;
                const int64_t tok = gst[i] / KG_top;
                const auto& wc = (e & 1) ? w1 : w0;
                const int64_t ix = e >> 1;
                for (int64_t n = 0; n < Nf; ++n) {
                    double acc = 0.0;
                    for (int64_t kb = 0; kb < nkb; ++kb) {
                        double d = 0.0;
                        for (int64_t k = 0; k < 128; ++k)
                            d += double(rad_fp8e4m3_to_f32(hAfp8[tok * KK + kb * 128 + k])) *
                                 double(rad_fp8e4m3_to_f32(wc[(ix * Nf + n) * KK + kb * 128 + k]));
                        const float ws = (e & 1) ? 1.0f : s0[(ix * srows + (n / 128)) * nkb + kb];
                        acc += d * double(hAs[tok * nkb + kb]) * double(ws);
                    }
                    hy_r[i * Nf + n] = rad_f32_to_bf16(static_cast<float>(acc));
                }
            }
            for (int64_t i = goff_prot[EG]; i < TG; ++i)
                for (int64_t n = 0; n < Nf; ++n) hy_r[i * Nf + n] = 0;
            RadParam pf[] = { P_I("M", MG), P_I("N", Nf), P_I("K", KK), P_I("n_expert", EG),
                              P_I("top_k", KG_top), P_I("group", 128), P_S("a_order", "token"), P_S("dtype", "fp8a8f32") };
            bool okf = (bw.find_kernel("bw_moe_gemm_fp8") != nullptr);
            if (g_dry_run) { report("bw_moe_gemm_fp8(N160+f32+nullws+prot)", "moe_gemm_q", okf, 0.0, 1.0); }
            else {
                DevBuf da(hAfp8.size()), das(hAs.size() * 4), dw0(w0.size()), ds0(s0.size() * 4),
                       dw1(w1.size()), dst(TG * 4), doff((EG + 1) * 4), dy(hy_b.size() * 2);
                okf = okf && da.upload(hAfp8.data()) && das.upload(hAs.data()) && dw0.upload(w0.data()) &&
                      ds0.upload(s0.data()) && dw1.upload(w1.data()) && dst.upload(gst.data()) &&
                      doff.upload(goff_prot.data()) && dy.upload(hy_b.data());
                RadTensor btf[] = { make_2d(da.ptr, RAD_F8E4M3, MG, KK), make_2d(das.ptr, RAD_F32, MG, nkb),
                                    make_3d(dw0.ptr, RAD_F8E4M3, ce, Nf, KK), make_3d(ds0.ptr, RAD_F32, ce, srows, nkb),
                                    make_1d(dst.ptr, RAD_I32, TG), make_1d(doff.ptr, RAD_I32, EG + 1),
                                    make_3d(dw1.ptr, RAD_F8E4M3, ce, Nf, KK), empty,
                                    make_2d(dy.ptr, RAD_BF16, TG, Nf), empty };
                RadArgs baf { btf, 10, pf, 8, nullptr, 0, nullptr, 0, 1, -1, 0 };
                okf = okf && launch_bw_ok(bw, "bw_moe_gemm_fp8", baf, s) && dy.download(hy_b.data()) &&
                      check_prot_preserved(hy_b, Nf);
                const double err = bf16_ulp_check(hy_r, hy_b, 2.0, 2e-3);
                report("bw_moe_gemm_fp8(N160+f32+nullws+prot)", "moe_gemm_q", okf && err <= 1.0, err, 1.0);
            }
        }
    }

    /* mxfp4a8 (2-class and 4-class + sorted/f32-As/goff_prot) */
    {
        const int64_t ng32 = KK / 32;
        std::vector<uint8_t> hAfp8(MG * KK), hAs_e8(MG * ng32);
        for (auto& v : hAfp8)  v = rad_f32_to_fp8e4m3(rand_f32(2.0f));
        for (auto& v : hAs_e8) v = static_cast<uint8_t>(124 + (rand_u32() % 5));
        for (int ncls : { 2, 4 }) {
            const char* op = (ncls == 4) ? "moe_gemm_q_mod4" : "moe_gemm_q";
            const char* kn = (ncls == 4) ? "bw_moe_gemm_mxfp4a8_mod4" : "bw_moe_gemm_mxfp4a8";
            const int64_t ce = EG / ncls;
            std::vector<std::vector<uint8_t>> wcls(ncls, std::vector<uint8_t>(ce * NG * (KK / 2)));
            std::vector<std::vector<uint8_t>> scls(ncls, std::vector<uint8_t>(ce * NG * ng32));
            for (int q = 0; q < ncls; ++q) {
                for (auto& v : wcls[q]) v = static_cast<uint8_t>(rand_u32() & 0xFFu);
                for (auto& v : scls[q]) v = static_cast<uint8_t>(124 + (rand_u32() % 5));
            }
            std::vector<uint16_t> hy_ref(TG * NG, 0x5555), hy_bw(TG * NG, 0x5555);
            RadParam p[] = { P_I("M", MG), P_I("N", NG), P_I("K", KK), P_I("n_expert", EG),
                             P_I("top_k", KG_top), P_I("group", 32), P_S("a_order", "token"), P_S("dtype", "mxfp4a8") };
            std::vector<RadTensor> rt;
            rt.push_back(make_2d(hAfp8.data(), RAD_F8E4M3, MG, KK));
            rt.push_back(make_2d(hAs_e8.data(), RAD_E8M0, MG, ng32));
            rt.push_back(make_3d(wcls[0].data(), RAD_FP4E2M1, ce, NG, KK));
            rt.push_back(make_3d(scls[0].data(), RAD_E8M0, ce, NG, ng32));
            rt.push_back(make_1d(gst.data(), RAD_I32, TG));
            rt.push_back(make_1d(goff.data(), RAD_I32, EG + 1));
            for (int q = 1; q < ncls; ++q) {
                rt.push_back(make_3d(wcls[q].data(), RAD_FP4E2M1, ce, NG, KK));
                rt.push_back(make_3d(scls[q].data(), RAD_E8M0, ce, NG, ng32));
            }
            rt.push_back(make_2d(hy_ref.data(), RAD_BF16, TG, NG));
            rt.push_back(empty);
            RadArgs ra { rt.data(), static_cast<int>(rt.size()), p, 8, nullptr, 0, nullptr, 0, 1, -1, 0 };
            bool ok = launch_ref_ok(ref, op, ra) && (bw.find_kernel(kn) != nullptr);
            if (g_dry_run) { report(kn, op, ok, 0.0, 1.0); }
            else {
                DevBuf da(hAfp8.size()), das(hAs_e8.size()), dst(TG * 4), doff((EG + 1) * 4), dy(hy_bw.size() * 2);
                std::deque<DevBuf> dw, ds;
                ok = ok && da.upload(hAfp8.data()) && das.upload(hAs_e8.data()) && dst.upload(gst.data()) &&
                     doff.upload(goff.data()) && dy.upload(hy_bw.data());
                for (int q = 0; q < ncls; ++q) {
                    dw.emplace_back(wcls[q].size());
                    ds.emplace_back(scls[q].size());
                    ok = ok && dw.back().upload(wcls[q].data()) && ds.back().upload(scls[q].data());
                }
                std::vector<RadTensor> bt;
                bt.push_back(make_2d(da.ptr, RAD_F8E4M3, MG, KK));
                bt.push_back(make_2d(das.ptr, RAD_E8M0, MG, ng32));
                bt.push_back(make_3d(dw[0].ptr, RAD_FP4E2M1, ce, NG, KK));
                bt.push_back(make_3d(ds[0].ptr, RAD_E8M0, ce, NG, ng32));
                bt.push_back(make_1d(dst.ptr, RAD_I32, TG));
                bt.push_back(make_1d(doff.ptr, RAD_I32, EG + 1));
                for (int q = 1; q < ncls; ++q) {
                    bt.push_back(make_3d(dw[q].ptr, RAD_FP4E2M1, ce, NG, KK));
                    bt.push_back(make_3d(ds[q].ptr, RAD_E8M0, ce, NG, ng32));
                }
                bt.push_back(make_2d(dy.ptr, RAD_BF16, TG, NG));
                bt.push_back(empty);
                RadArgs ba { bt.data(), static_cast<int>(bt.size()), p, 8, nullptr, 0, nullptr, 0, 1, -1, 0 };
                ok = ok && launch_bw_ok(bw, kn, ba, s) && dy.download(hy_bw.data());
                const double err = bf16_ulp_check(hy_ref, hy_bw, 2.0, 5e-3);
                report(kn, op, ok && err <= 1.0, err, 1.0);
            }
        }

        /* MXFP4 extra: a_order="sorted" + RAD_F32 a_scale (a_group=128) + goff_prot (off[0]=2 preserved)! */
        {
            const int64_t ce = EG / 2;
            std::vector<uint8_t> hA_s(TG * KK), w0(ce * NG * (KK / 2)), w1(ce * NG * (KK / 2));
            std::vector<uint8_t> s0(ce * NG * ng32), s1(ce * NG * ng32);
            std::vector<float>   hAs_s(TG * nkb);
            for (auto& v : hA_s)  v = rad_f32_to_fp8e4m3(rand_f32(2.0f));
            for (auto& v : hAs_s) v = 0.05f + std::fabs(rand_f32(0.15f));
            for (auto& v : w0)    v = static_cast<uint8_t>(rand_u32() & 0xFFu);
            for (auto& v : w1)    v = static_cast<uint8_t>(rand_u32() & 0xFFu);
            for (auto& v : s0)    v = static_cast<uint8_t>(124 + (rand_u32() % 5));
            for (auto& v : s1)    v = static_cast<uint8_t>(124 + (rand_u32() % 5));
            std::vector<uint16_t> hy_r(TG * NG, kProtSentinel), hy_b(TG * NG, kProtSentinel);
            auto e2m1 = [](uint8_t nib) -> float {
                static const float lut[8] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f };
                const float mag = lut[nib & 7u];
                return (nib & 8u) ? -mag : mag;
            };
            auto e8m0 = [](uint8_t code) -> float {
                if (code == 0) return 0.0f;
                const uint32_t u = static_cast<uint32_t>(code) << 23;
                float f; std::memcpy(&f, &u, sizeof(f)); return f;
            };
            for (int64_t i = goff_prot[0]; i < goff_prot[EG]; ++i) {
                int64_t e = 0; while (e + 1 < EG && goff_prot[e + 1] <= i) ++e;
                const auto& wc = (e & 1) ? w1 : w0;
                const auto& sc = (e & 1) ? s1 : s0;
                const int64_t ix = e >> 1;
                for (int64_t n = 0; n < NG; ++n) {
                    double acc = 0.0;
                    for (int64_t g = 0; g < ng32; ++g) {
                        double d = 0.0;
                        for (int64_t k = 0; k < 32; ++k) {
                            const int64_t kk = g * 32 + k;
                            const uint8_t wb = wc[(ix * NG + n) * (KK / 2) + (kk >> 1)];
                            const float wf = e2m1((kk & 1) ? static_cast<uint8_t>(wb >> 4) : static_cast<uint8_t>(wb & 0xFu));
                            d += double(rad_fp8e4m3_to_f32(hA_s[i * KK + kk])) * double(wf);
                        }
                        acc += d * double(hAs_s[i * nkb + (g * 32) / 128]) * double(e8m0(sc[(ix * NG + n) * ng32 + g]));
                    }
                    hy_r[i * NG + n] = rad_f32_to_bf16(static_cast<float>(acc));
                }
            }
            for (int64_t i = goff_prot[EG]; i < TG; ++i)
                for (int64_t n = 0; n < NG; ++n) hy_r[i * NG + n] = 0;
            RadParam pm[] = { P_I("M", MG), P_I("N", NG), P_I("K", KK), P_I("n_expert", EG),
                              P_I("top_k", KG_top), P_I("group", 32), P_S("a_order", "sorted"),
                              P_S("dtype", "mxfp4a8"), P_I("a_group", 128) };
            bool okm = (bw.find_kernel("bw_moe_gemm_mxfp4a8") != nullptr);
            if (g_dry_run) { report("bw_moe_gemm_mxfp4a8(sorted+f32+prot)", "moe_gemm_q", okm, 0.0, 1.0); }
            else {
                DevBuf da(hA_s.size()), das(hAs_s.size() * 4), dw0(w0.size()), ds0(s0.size()),
                       dw1(w1.size()), ds1(s1.size()), dst(TG * 4), doff((EG + 1) * 4), dy(hy_b.size() * 2);
                okm = okm && da.upload(hA_s.data()) && das.upload(hAs_s.data()) && dw0.upload(w0.data()) &&
                      ds0.upload(s0.data()) && dw1.upload(w1.data()) && ds1.upload(s1.data()) &&
                      dst.upload(gst.data()) && doff.upload(goff_prot.data()) && dy.upload(hy_b.data());
                RadTensor btm[] = { make_2d(da.ptr, RAD_F8E4M3, TG, KK), make_2d(das.ptr, RAD_F32, TG, nkb),
                                    make_3d(dw0.ptr, RAD_FP4E2M1, ce, NG, KK), make_3d(ds0.ptr, RAD_E8M0, ce, NG, ng32),
                                    make_1d(dst.ptr, RAD_I32, TG), make_1d(doff.ptr, RAD_I32, EG + 1),
                                    make_3d(dw1.ptr, RAD_FP4E2M1, ce, NG, KK), make_3d(ds1.ptr, RAD_E8M0, ce, NG, ng32),
                                    make_2d(dy.ptr, RAD_BF16, TG, NG), empty };
                RadArgs bam { btm, 10, pm, 9, nullptr, 0, nullptr, 0, 1, -1, 0 };
                okm = okm && launch_bw_ok(bw, "bw_moe_gemm_mxfp4a8", bam, s) && dy.download(hy_b.data()) &&
                      check_prot_preserved(hy_b, NG);
                const double err = bf16_ulp_check(hy_r, hy_b, 2.0, 5e-3);
                report("bw_moe_gemm_mxfp4a8(sorted+f32+prot)", "moe_gemm_q", okm && err <= 1.0, err, 1.0);
            }
        }
    }

    /* IQR-V4 TrellisMad (2-class and 4-class, multi-run NG=64 > tcq_rows=32, non-identity sorted_tok + off[0]>0!) */
    for (int ncls : { 2, 4 }) {
        const char* op = (ncls == 4) ? "moe_gemm_q_mod4" : "moe_gemm_q";
        const char* kn = (ncls == 4) ? "bw_moe_gemm_iqr_mod4" : "bw_moe_gemm_iqr";
        const RadKernelInfo* ki = bw.find_kernel(kn);
        const int64_t ce = EG / ncls;
        const uint32_t madA = 0x2468ADu, madB = 0x13579Bu;
        const int64_t tcq_rows = 32;  /* NG = 64 = 2 runs of 32 (4 tiles of 16 -> multi-run wraparound!) */
        const int64_t nstates  = 65536;
        std::vector<int8_t> htrellis(static_cast<size_t>(nstates));
        for (int64_t st = 0; st < nstates; ++st)
            htrellis[static_cast<size_t>(st)] = bw_iqr::trellis_mad_val(static_cast<uint32_t>(st), madA, madB);

        auto set_str = [](auto& dst, const char* s_) {
            std::snprintf(dst, sizeof(dst), "%s", s_);
        };
        RadEncoding enc {};
        set_str(enc.scheme, "trellis");
        set_str(enc.transform, "fwht128");
        enc.n_planes = 5;
        set_str(enc.plane[0].role, "codes");
        enc.plane[0].kind = RAD_PLANE_TILED; enc.plane[0].dtype = RAD_U4;  enc.plane[0].block[0] = 1; enc.plane[0].block[1] = 1;
        set_str(enc.plane[1].role, "scale");
        enc.plane[1].kind = RAD_PLANE_TILED; enc.plane[1].dtype = RAD_F32; enc.plane[1].block[0] = 1; enc.plane[1].block[1] = 0;
        set_str(enc.plane[2].role, "trellis");
        enc.plane[2].kind = RAD_PLANE_TABLE; enc.plane[2].dtype = RAD_I8;  enc.plane[2].extent[0] = nstates; enc.plane[2].extent[1] = 1;
        enc.plane[2].block[0] = tcq_rows; enc.plane[2].block[1] = 1;
        set_str(enc.plane[3].role, "trellis.mad");
        enc.plane[3].kind = RAD_PLANE_TABLE; enc.plane[3].dtype = RAD_U32; enc.plane[3].extent[0] = 2; enc.plane[3].extent[1] = 1;
        set_str(enc.plane[4].role, "scale.col");
        enc.plane[4].kind = RAD_PLANE_TILED; enc.plane[4].dtype = RAD_F32; enc.plane[4].block[0] = 0; enc.plane[4].block[1] = 128;

        RadParam p[] = { P_I("M", MG), P_I("N", NG), P_I("K", KK), P_I("n_expert", EG),
                         P_I("top_k", KG_top), P_I("group", 128), P_S("a_order", "token"), P_S("dtype", "i8a8h") };
        const int sel_w[3] = { 0, 2, 3 }, sel_s[2] = { 1, 4 };
        uint32_t mad_ab[2] = { madA, madB };
        RadTensor dummy_w[3] = { make_2d(nullptr, RAD_U4, NG, KK), make_2d(htrellis.data(), RAD_I8, nstates, 1), make_2d(mad_ab, RAD_U32, 2, 1) };
        RadTensor dummy_s[2] = { make_2d(nullptr, RAD_F32, NG, 1), make_2d(nullptr, RAD_F32, 1, nkb) };
        RadLayout lw {}, ls {};
        bool ok = (ki && ki->layout && ki->relayout &&
                   ki->layout(p, 8, 2, &enc, sel_w, dummy_w, 3, &lw) == RAD_OK &&
                   ki->layout(p, 8, 3, &enc, sel_s, dummy_s, 2, &ls) == RAD_OK);

        /* Build per-expert decoded CPU weights + relayouted device buffers (2 independent runs of tcq_rows=32!). */
        std::vector<std::vector<uint8_t>> packed_w(ncls), packed_s(ncls);
        std::vector<std::vector<int8_t>>  dec_w(EG, std::vector<int8_t>(NG * KK, 0));
        std::vector<std::vector<float>>   row_sc(EG, std::vector<float>(NG, 1.0f));
        std::vector<std::vector<float>>   col_f(EG, std::vector<float>(nkb, 1.0f));
        if (ok) {
            for (int q = 0; q < ncls; ++q) {
                packed_w[q].resize(static_cast<size_t>(ce * lw.bytes));
                packed_s[q].resize(static_cast<size_t>(ce * ls.bytes));
            }
            for (int64_t e = 0; e < EG; ++e) {
                std::vector<uint8_t> codes(NG * (KK / 2));
                for (auto& b : codes) b = static_cast<uint8_t>(rand_u32() & 0xFFu);
                for (auto& v : row_sc[e]) v = 0.02f + std::fabs(rand_f32(0.03f));
                for (auto& v : col_f[e])  v = 0.8f + rand_f32(0.2f);
                /* Exact multi-run tail-biting TrellisMad CPU decode for expert `e`. */
                for (int64_t r0 = 0; r0 < NG; r0 += tcq_rows) {
                    for (int64_t c = 0; c < KK; ++c) {
                        uint32_t st = 0u;
                        for (int64_t j = 0; j < 4; ++j) {
                            const int64_t pr = r0 + (tcq_rows - 4 + j);
                            const uint8_t byte = codes[pr * (KK / 2) + (c >> 1)];
                            const uint32_t nib = (c & 1) ? ((byte >> 4) & 0xFu) : (byte & 0xFu);
                            st = ((st << 4) | nib) & 0xFFFFu;
                        }
                        for (int64_t r = r0; r < r0 + tcq_rows; ++r) {
                            const uint8_t byte = codes[r * (KK / 2) + (c >> 1)];
                            const uint32_t nib = (c & 1) ? ((byte >> 4) & 0xFu) : (byte & 0xFu);
                            st = ((st << 4) | nib) & 0xFFFFu;
                            dec_w[e][r * KK + c] = htrellis[static_cast<size_t>(st)];
                        }
                    }
                }
                const int q = static_cast<int>(e % ncls);
                const int64_t ix = e / ncls;
                RadTensor pw[3] = { make_2d(codes.data(), RAD_U4, NG, KK), make_2d(htrellis.data(), RAD_I8, nstates, 1), make_2d(mad_ab, RAD_U32, 2, 1) };
                RadTensor ps[2] = { make_2d(row_sc[e].data(), RAD_F32, NG, 1), make_2d(col_f[e].data(), RAD_F32, 1, nkb) };
                const int wop = (q == 0) ? 2 : (4 + 2 * q);
                const int sop = wop + 1;
                ok = ok && ki->relayout(p, 8, wop, &enc, sel_w, pw, 3, packed_w[q].data() + ix * lw.bytes, lw.bytes) == RAD_OK &&
                           ki->relayout(p, 8, sop, &enc, sel_s, ps, 2, packed_s[q].data() + ix * ls.bytes, ls.bytes) == RAD_OK;
            }
        }
        /* Exact CPU reference output (preserving rows < goff_prot[0], zeroing rows >= goff_prot[EG]!). */
        std::vector<uint16_t> hy_ref(TG * NG, kProtSentinel), hy_bw(TG * NG, kProtSentinel);
        for (int64_t i = goff_prot[0]; i < goff_prot[EG]; ++i) {
            int64_t e = 0;
            while (e + 1 < EG && goff_prot[e + 1] <= i) ++e;
            const int64_t tok = gst[i] / KG_top;
            for (int64_t n = 0; n < NG; ++n) {
                float acc = 0.0f;
                for (int64_t kb = 0; kb < nkb; ++kb) {
                    int32_t dot = 0;
                    for (int64_t k = 0; k < 128; ++k)
                        dot += static_cast<int32_t>(hAi8[tok * KK + kb * 128 + k]) *
                               static_cast<int32_t>(dec_w[e][n * KK + kb * 128 + k]);
                    acc += static_cast<float>(dot) * hAs[tok * nkb + kb] * col_f[e][kb];
                }
                hy_ref[i * NG + n] = rad_f32_to_bf16(acc * row_sc[e][n]);
            }
        }
        for (int64_t i = goff_prot[EG]; i < TG; ++i)
            for (int64_t n = 0; n < NG; ++n) hy_ref[i * NG + n] = 0;
        if (g_dry_run) { report(kn, op, ok, 0.0, 1.0); }
        else {
            DevBuf da(hAi8.size()), das(hAs.size() * 4), dst(TG * 4), doff((EG + 1) * 4), dy(hy_bw.size() * 2);
            std::deque<DevBuf> dw, ds;
            ok = ok && da.upload(hAi8.data()) && das.upload(hAs.data()) && dst.upload(gst.data()) &&
                 doff.upload(goff_prot.data()) && dy.upload(hy_bw.data());
            for (int q = 0; q < ncls; ++q) {
                dw.emplace_back(packed_w[q].size());
                ds.emplace_back(packed_s[q].size());
                ok = ok && dw.back().upload(packed_w[q].data()) && ds.back().upload(packed_s[q].data());
            }
            std::vector<RadTensor> bt;
            bt.push_back(make_2d(da.ptr, RAD_I8, MG, KK));
            bt.push_back(make_2d(das.ptr, RAD_F32, MG, nkb));
            bt.push_back(make_3d(dw[0].ptr, lw.dtype, ce, NG, KK));
            bt.push_back(make_3d(ds[0].ptr, ls.dtype, ce, NG, nkb));
            bt.push_back(make_1d(dst.ptr, RAD_I32, TG));
            bt.push_back(make_1d(doff.ptr, RAD_I32, EG + 1));
            for (int q = 1; q < ncls; ++q) {
                bt.push_back(make_3d(dw[q].ptr, lw.dtype, ce, NG, KK));
                bt.push_back(make_3d(ds[q].ptr, ls.dtype, ce, NG, nkb));
            }
            bt.push_back(make_2d(dy.ptr, RAD_BF16, TG, NG));
            bt.push_back(empty);
            RadArgs ba { bt.data(), static_cast<int>(bt.size()), p, 8, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, kn, ba, s) && dy.download(hy_bw.data()) && check_prot_preserved(hy_bw, NG);
            const double err = bf16_ulp_check(hy_ref, hy_bw, 2.0, 2e-3);
            report(kn, op, ok && err <= 1.0, err, 1.0);
        }
    }
}

/* ================================================================== 13. CUDA Event Error Hygiene */

void test_cuda_event_error_hygiene(const LoadedPlugin& bw, cudaStream_t s) {
    if (g_dry_run) {
        report("cuda_event_error_hygiene[dry]", nullptr, true, 0.0, 0.0);
        return;
    }
#if defined(RAD_HAVE_CUDA) && RAD_HAVE_CUDA
    cudaEvent_t ev = nullptr;
    bool ok = (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) == cudaSuccess);
    DevBuf da(1024 * 2), db(1024 * 2), dy(1024 * 2);
    ok = ok && da.ok && db.ok && dy.ok;
    if (ok) {
        /* Sub-check A: query event, clear sticky cudaErrorNotReady manually, launch bw_add. */
        cudaMemsetAsync(da.ptr, 0, 1024 * 2, s);
        cudaEventRecord(ev, s);
        cudaError_t q = cudaEventQuery(ev);
        if (q == cudaErrorNotReady) (void)cudaGetLastError();

        /* Sub-check B: intentionally leave a sticky cudaErrorNotReady UNDRAINED to verify
         * bw::drain_stale_error() inside bw_add recovers cleanly without failing the launch! */
        cudaMemsetAsync(db.ptr, 0, 1024 * 2, s);
        cudaEventRecord(ev, s);
        (void)cudaEventQuery(ev);  /* intentionally do NOT call cudaGetLastError() */

        RadParam p[] = { P_I("M", 4), P_I("n", 256), P_S("dtype", "bf16") };
        RadTensor bt[] = { make_2d(da.ptr, RAD_BF16, 4, 256), make_2d(db.ptr, RAD_BF16, 4, 256),
                           make_2d(dy.ptr, RAD_BF16, 4, 256) };
        RadArgs ba { bt, 3, p, 3, nullptr, 0, nullptr, 0, 1, -1, 0 };
        ok = launch_bw_ok(bw, "bw_add", ba, s);
    }
    if (ev) cudaEventDestroy(ev);
    report("cuda_event_error_hygiene", nullptr, ok, ok ? 0.0 : 1.0, 0.0);
#else
    (void)bw; (void)s;
    report("cuda_event_error_hygiene", nullptr, false, 1.0, 0.0);
#endif
}

/* ================================================================== 14. Wave B2A: Dense Quant GEMMs & FP8 Quantizers */

void test_wave_b2a_gemm_quant(const LoadedPlugin& bw, const LoadedPlugin& ref, cudaStream_t s) {
    /* 14a. bw_gemm_fp8a8: decode (M=3, 2D block scales) + prefill sm_120 Tensor Core MMA (M=35, N=36) */
    for (int prefill = 0; prefill <= 1; ++prefill) {
        const int64_t M = prefill ? 35 : 3, N = prefill ? 36 : 32, K = 128, grp = 64;
        const int64_t nkg = K / grp;
        const int64_t nrb = prefill ? N : (N / 16);
        std::vector<uint8_t> hA(M * K), hB(N * K);
        std::vector<float> hAs(M * nkg), hBs(nrb * nkg);
        for (auto& v : hA)  v = rad_f32_to_fp8e4m3(rand_f32(2.0f));
        for (auto& v : hB)  v = rad_f32_to_fp8e4m3(rand_f32(2.0f));
        for (auto& v : hAs) v = 0.05f + std::fabs(rand_f32(0.15f));
        for (auto& v : hBs) v = 0.05f + std::fabs(rand_f32(0.15f));
        std::vector<uint16_t> hy_ref(M * N, 0), hy_bw(M * N, 0);
        RadParam p[] = { P_I("M", M), P_I("N", N), P_I("K", K), P_I("group", grp), P_S("dtype", "fp8a8") };
        RadTensor rt[] = { make_2d(hA.data(), RAD_F8E4M3, M, K), make_2d(hAs.data(), RAD_F32, M, nkg),
                           make_2d(hB.data(), RAD_F8E4M3, N, K), make_2d(hBs.data(), RAD_F32, nrb, nkg),
                           make_2d(hy_ref.data(), RAD_BF16, M, N) };
        RadArgs ra { rt, 5, p, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "gemm_nt_q", ra);
        const char* lbl = prefill ? "bw_gemm_fp8a8(prefill)" : "bw_gemm_fp8a8(2D-block)";
        if (g_dry_run) {
            report(lbl, "gemm_nt_q", ok, 0.0, 0.0);
        } else {
            DevBuf dA(hA.size()), dAs(hAs.size() * 4), dB(hB.size()), dBs(hBs.size() * 4), dY(hy_bw.size() * 2);
            ok = ok && dA.upload(hA.data()) && dAs.upload(hAs.data()) && dB.upload(hB.data())
                    && dBs.upload(hBs.data()) && dY.ok;
            RadTensor bt[] = { make_2d(dA.ptr, RAD_F8E4M3, M, K), make_2d(dAs.ptr, RAD_F32, M, nkg),
                               make_2d(dB.ptr, RAD_F8E4M3, N, K), make_2d(dBs.ptr, RAD_F32, nrb, nkg),
                               make_2d(dY.ptr, RAD_BF16, M, N) };
            RadArgs ba { bt, 5, p, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_gemm_fp8a8", ba, s) && dY.download(hy_bw.data());
            const double err = bf16_ulp_check(hy_ref, hy_bw, 2.0, 5e-3);
            report(lbl, "gemm_nt_q", ok && err <= 1.0, err, 1.0);
        }
    }

    /* 14b. bw_gemm_w4a8: INT8 decode (dp4a), INT8 prefill (sm_120 IMMA m16n8k32), AND FP8 */
    for (int mode = 0; mode <= 2; ++mode) {
        const bool use_fp8 = (mode == 2);
        const int64_t M = (mode == 1) ? 35 : 4, N = (mode == 1) ? 36 : 32, K = 128, grp = 64, nkg = K / grp;
        std::vector<uint8_t> hA(M * K), hB(N * (K / 2));
        std::vector<float> hAs(M * nkg), hBs(N * nkg);
        for (size_t i = 0; i < hA.size(); ++i) {
            hA[i] = use_fp8 ? rad_f32_to_fp8e4m3(rand_f32(2.0f))
                            : static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>(rand_f32(100.0f))));
        }
        for (auto& v : hB)  v = static_cast<uint8_t>(rand_u32() & 0xFFu);
        for (auto& v : hAs) v = 0.02f + std::fabs(rand_f32(0.05f));
        for (auto& v : hBs) v = 0.05f + std::fabs(rand_f32(0.10f));
        std::vector<uint16_t> hy_ref(M * N, 0), hy_bw(M * N, 0);
        const uint32_t adt = use_fp8 ? RAD_F8E4M3 : RAD_I8;
        RadParam p[] = { P_I("M", M), P_I("N", N), P_I("K", K), P_I("group", grp), P_S("dtype", "w4a8") };
        RadTensor rt[] = { make_2d(hA.data(), adt, M, K), make_2d(hAs.data(), RAD_F32, M, nkg),
                           make_2d(hB.data(), RAD_I4, N, K), make_2d(hBs.data(), RAD_F32, N, nkg),
                           make_2d(hy_ref.data(), RAD_BF16, M, N) };
        RadArgs ra { rt, 5, p, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "gemm_nt_q", ra);
        const char* lbl = (mode == 0) ? "bw_gemm_w4a8(i8+dp4a)"
                        : ((mode == 1) ? "bw_gemm_w4a8(i8+imma)" : "bw_gemm_w4a8(fp8)");
        if (g_dry_run) {
            report(lbl, "gemm_nt_q", ok, 0.0, 0.0);
        } else {
            DevBuf dA(hA.size()), dAs(hAs.size() * 4), dB(hB.size()), dBs(hBs.size() * 4), dY(hy_bw.size() * 2);
            ok = ok && dA.upload(hA.data()) && dAs.upload(hAs.data()) && dB.upload(hB.data())
                    && dBs.upload(hBs.data()) && dY.ok;
            RadTensor bt[] = { make_2d(dA.ptr, adt, M, K), make_2d(dAs.ptr, RAD_F32, M, nkg),
                               make_2d(dB.ptr, RAD_I4, N, K), make_2d(dBs.ptr, RAD_F32, N, nkg),
                               make_2d(dY.ptr, RAD_BF16, M, N) };
            RadArgs ba { bt, 5, p, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_gemm_w4a8", ba, s) && dY.download(hy_bw.data());
            const double err = bf16_ulp_check(hy_ref, hy_bw, 2.0, 5e-3);
            report(lbl, "gemm_nt_q", ok && err <= 1.0, err, 1.0);
        }
    }

    /* 14c. bw_gemm_mxfp4a8: single-part MMA prefill (M=35, N=36) AND ParoQuant 2-part MMA (M=18) */
    for (int multi = 0; multi <= 1; ++multi) {
        const int64_t M = multi ? 18 : 35, N = multi ? 32 : 36, K = multi ? 64 : 128, grp = 32;
        const int64_t parts = multi ? 2 : 1;
        const int64_t nkg = K / grp;
        std::vector<uint8_t> hA(M * K * parts), hB(N * (K / 2)), hBs(N * nkg);
        std::vector<uint8_t> hAs_e8(M * nkg * parts);
        for (auto& v : hA)     v = rad_f32_to_fp8e4m3(rand_f32(2.0f));
        for (auto& v : hB)     v = static_cast<uint8_t>(rand_u32() & 0xFFu);
        for (auto& v : hAs_e8) v = static_cast<uint8_t>(123 + (rand_u32() % 5));
        for (auto& v : hBs)    v = static_cast<uint8_t>(123 + (rand_u32() % 5));
        std::vector<uint16_t> hy_ref(M * N, 0), hy_bw(M * N, 0);
        RadParam p[7] = { P_I("M", M), P_I("N", N), P_I("K", K), P_I("group", grp), P_S("dtype", "mxfp4a8"),
                          P_I("pb1", multi ? 16 : 0), P_I("pb2", 0) };
        const int np = multi ? 6 : 5;
        RadTensor rt[] = { make_2d(hA.data(), RAD_F8E4M3, M, K * parts),
                           make_2d(hAs_e8.data(), RAD_E8M0, M, nkg * parts),
                           make_2d(hB.data(), RAD_FP4E2M1, N, K),
                           make_2d(hBs.data(), RAD_E8M0, N, nkg),
                           make_2d(hy_ref.data(), RAD_BF16, M, N) };
        RadArgs ra { rt, 5, p, np, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "gemm_nt_q", ra);
        const char* lbl = multi ? "bw_gemm_mxfp4a8(paro-2part)" : "bw_gemm_mxfp4a8(prefill-e8m0)";
        if (g_dry_run) {
            report(lbl, "gemm_nt_q", ok, 0.0, 0.0);
        } else {
            DevBuf dA(hA.size()), dAs(hAs_e8.size()), dB(hB.size()), dBs(hBs.size()), dY(hy_bw.size() * 2);
            ok = ok && dA.upload(hA.data()) && dAs.upload(hAs_e8.data()) && dB.upload(hB.data())
                    && dBs.upload(hBs.data()) && dY.ok;
            RadTensor bt[] = { make_2d(dA.ptr, RAD_F8E4M3, M, K * parts),
                               make_2d(dAs.ptr, RAD_E8M0, M, nkg * parts),
                               make_2d(dB.ptr, RAD_FP4E2M1, N, K),
                               make_2d(dBs.ptr, RAD_E8M0, N, nkg),
                               make_2d(dY.ptr, RAD_BF16, M, N) };
            RadArgs ba { bt, 5, p, np, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_gemm_mxfp4a8", ba, s) && dY.download(hy_bw.data());
            const double err = bf16_ulp_check(hy_ref, hy_bw, 2.0, 5e-3);
            report(lbl, "gemm_nt_q", ok && err <= 1.0, err, 1.0);
        }
    }

    /* 14c2. bw_gemm_mxfp4a8: decode (M=3) AND W4A4 NVFP4 (1x16 signed F8E4M3 scales) */
    for (int nvfp4 = 0; nvfp4 <= 1; ++nvfp4) {
        const int64_t M = nvfp4 ? 35 : 3, N = nvfp4 ? 36 : 32, K = 128, grp = nvfp4 ? 16 : 32;
        const int64_t nkg = K / grp;
        std::vector<uint8_t> hA(nvfp4 ? static_cast<size_t>(M * (K / 2)) : static_cast<size_t>(M * K));
        std::vector<uint8_t> hB(static_cast<size_t>(N * (K / 2)));
        std::vector<uint8_t> hAs(static_cast<size_t>(M * nkg)), hBs(static_cast<size_t>(N * nkg));
        if (nvfp4) {
            for (auto& v : hA)  v = static_cast<uint8_t>(rand_u32() & 0xFFu);
            for (auto& v : hAs) v = rad_f32_to_fp8e4m3(rand_f32(1.5f)); /* includes negative signed E4M3 */
            for (auto& v : hBs) v = rad_f32_to_fp8e4m3(rand_f32(1.5f));
        } else {
            for (auto& v : hA)  v = rad_f32_to_fp8e4m3(rand_f32(2.0f));
            for (auto& v : hAs) v = static_cast<uint8_t>(123 + (rand_u32() % 5));
            for (auto& v : hBs) v = static_cast<uint8_t>(123 + (rand_u32() % 5));
        }
        for (auto& v : hB) v = static_cast<uint8_t>(rand_u32() & 0xFFu);
        std::vector<uint16_t> hy_ref(static_cast<size_t>(M * N), 0), hy_bw(static_cast<size_t>(M * N), 0);
        const uint32_t adt = nvfp4 ? RAD_FP4E2M1 : RAD_F8E4M3;
        const uint32_t sdt = nvfp4 ? RAD_F8E4M3 : RAD_E8M0;
        RadParam p[] = { P_I("M", M), P_I("N", N), P_I("K", K), P_I("group", grp), P_S("dtype", "mxfp4a8") };
        RadTensor rt[] = { make_2d(hA.data(), adt, M, K), make_2d(hAs.data(), sdt, M, nkg),
                           make_2d(hB.data(), RAD_FP4E2M1, N, K), make_2d(hBs.data(), sdt, N, nkg),
                           make_2d(hy_ref.data(), RAD_BF16, M, N) };
        RadArgs ra { rt, 5, p, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "gemm_nt_q", ra);
        const char* lbl = nvfp4 ? "bw_gemm_mxfp4a8(nvfp4-1x16)" : "bw_gemm_mxfp4a8(decode-e8m0)";
        if (g_dry_run) {
            report(lbl, "gemm_nt_q", ok, 0.0, 0.0);
        } else {
            DevBuf dA(hA.size()), dAs(hAs.size()), dB(hB.size()), dBs(hBs.size()), dY(hy_bw.size() * 2);
            ok = ok && dA.upload(hA.data()) && dAs.upload(hAs.data()) && dB.upload(hB.data())
                    && dBs.upload(hBs.data()) && dY.ok;
            RadTensor bt[] = { make_2d(dA.ptr, adt, M, K), make_2d(dAs.ptr, sdt, M, nkg),
                               make_2d(dB.ptr, RAD_FP4E2M1, N, K), make_2d(dBs.ptr, sdt, N, nkg),
                               make_2d(dY.ptr, RAD_BF16, M, N) };
            RadArgs ba { bt, 5, p, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_gemm_mxfp4a8", ba, s) && dY.download(hy_bw.data());
            const double err = bf16_ulp_check(hy_ref, hy_bw, 2.0, 5e-3);
            report(lbl, "gemm_nt_q", ok && err <= 1.0, err, 1.0);
        }
    }

    /* 14d. bw_gemm_nt_bias: gelu_tanh+res AND alias (res == y) */
    {
        const RadKernelInfo* kg = bw.find_kernel("bw_gemm_nt_bias");
        void* inst = nullptr;
        int64_t sc_bytes = 0;
        bool init_ok = (kg != nullptr);
        if (!g_dry_run && kg && kg->init) {
            init_ok = (kg->init(nullptr, 0, 0, 1, &inst) == RAD_OK);
            sc_bytes = (kg->scratch) ? static_cast<int64_t>(kg->scratch(nullptr)) : 0;
        }
        DevBuf dsc(static_cast<size_t>(sc_bytes > 0 ? sc_bytes : 1));
        for (int alias = 0; alias <= 1; ++alias) {
            const int64_t M = 6, N = 32, K = 64;
            std::vector<uint16_t> hA(M * K), hB(N * K), hBias(N), hRes(M * N);
            for (auto& v : hA)    v = rad_f32_to_bf16(rand_f32(1.0f));
            for (auto& v : hB)    v = rad_f32_to_bf16(rand_f32(0.5f));
            for (auto& v : hBias) v = rad_f32_to_bf16(rand_f32(0.5f));
            for (auto& v : hRes)  v = rad_f32_to_bf16(rand_f32(1.0f));
            std::vector<uint16_t> hy_ref = hRes, hy_bw = hRes;
            RadParam p[] = { P_I("M", M), P_I("N", N), P_I("K", K), P_S("dtype", "bf16"),
                             P_S("act", alias ? "none" : "gelu_tanh") };
            RadTensor rt[] = { make_2d(hA.data(), RAD_BF16, M, K), make_2d(hB.data(), RAD_BF16, N, K),
                               make_1d(hBias.data(), RAD_BF16, N),
                               make_2d(alias ? hy_ref.data() : hRes.data(), RAD_BF16, M, N),
                               make_2d(hy_ref.data(), RAD_BF16, M, N) };
            RadArgs ra { rt, 5, p, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
            bool ok = init_ok && launch_ref_ok(ref, "gemm_nt_bias", ra);
            const char* lbl = alias ? "bw_gemm_nt_bias(alias-res==y)" : "bw_gemm_nt_bias(gelu_tanh+res)";
            if (g_dry_run) {
                report(lbl, "gemm_nt_bias", ok, 0.0, 0.0);
            } else {
                DevBuf dA(hA.size() * 2), dB(hB.size() * 2), dBi(hBias.size() * 2), dR(hRes.size() * 2), dY(hy_bw.size() * 2);
                ok = ok && dsc.ok && dA.upload(hA.data()) && dB.upload(hB.data()) && dBi.upload(hBias.data())
                        && dR.upload(hRes.data()) && dY.upload(hy_bw.data());
                RadTensor bt[] = { make_2d(dA.ptr, RAD_BF16, M, K), make_2d(dB.ptr, RAD_BF16, N, K),
                                   make_1d(dBi.ptr, RAD_BF16, N),
                                   make_2d(alias ? dY.ptr : dR.ptr, RAD_BF16, M, N),
                                   make_2d(dY.ptr, RAD_BF16, M, N) };
                RadArgs ba { bt, 5, p, 5, dsc.ptr, sc_bytes, inst, 0, 1, -1, 0 };
                ok = ok && launch_bw_ok(bw, "bw_gemm_nt_bias", ba, s) && dY.download(hy_bw.data());
                const double err = bf16_ulp_check(hy_ref, hy_bw, 2.0, 5e-3);
                report(lbl, "gemm_nt_bias", ok && err <= 1.0, err, 1.0);
            }
        }
        if (inst && kg && kg->fini) kg->fini(inst);
    }

    /* 14e. bw_gemm_nt_f32: w_dtype=bf16 (cuBLASLt) AND w_dtype=f32 (warp kernel) */
    {
        const RadKernelInfo* kg = bw.find_kernel("bw_gemm_nt_f32");
        void* inst = nullptr;
        int64_t sc_bytes = 0;
        bool init_ok = (kg != nullptr);
        if (!g_dry_run && kg && kg->init) {
            init_ok = (kg->init(nullptr, 0, 0, 1, &inst) == RAD_OK);
            sc_bytes = (kg->scratch) ? static_cast<int64_t>(kg->scratch(nullptr)) : 0;
        }
        DevBuf dsc(static_cast<size_t>(sc_bytes > 0 ? sc_bytes : 1));
        for (int wf32 = 0; wf32 <= 1; ++wf32) {
            const int64_t M = 5, N = 24, K = 64;
            std::vector<uint16_t> hA(M * K), hB16(N * K);
            std::vector<float> hB32(N * K), hy_ref(M * N, 0.0f), hy_bw(M * N, 0.0f);
            for (auto& v : hA)   v = rad_f32_to_bf16(rand_f32(1.5f));
            for (auto& v : hB16) v = rad_f32_to_bf16(rand_f32(0.8f));
            for (auto& v : hB32) v = rand_f32(0.8f);
            RadParam p[] = { P_I("M", M), P_I("N", N), P_I("K", K), P_S("dtype", "bf16"),
                             P_S("w_dtype", wf32 ? "f32" : "bf16") };
            RadTensor rt[] = { make_2d(hA.data(), RAD_BF16, M, K),
                               wf32 ? make_2d(hB32.data(), RAD_F32, N, K) : make_2d(hB16.data(), RAD_BF16, N, K),
                               make_2d(hy_ref.data(), RAD_F32, M, N) };
            RadArgs ra { rt, 3, p, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
            bool ok = init_ok && launch_ref_ok(ref, "gemm_nt_f32", ra);
            const char* lbl = wf32 ? "bw_gemm_nt_f32(w=f32)" : "bw_gemm_nt_f32(w=bf16)";
            if (g_dry_run) {
                report(lbl, "gemm_nt_f32", ok, 0.0, 0.0);
            } else {
                DevBuf dA(hA.size() * 2), dB(wf32 ? hB32.size() * 4 : hB16.size() * 2), dY(hy_bw.size() * 4);
                ok = ok && dsc.ok && dA.upload(hA.data())
                        && (wf32 ? dB.upload(hB32.data()) : dB.upload(hB16.data())) && dY.ok;
                RadTensor bt[] = { make_2d(dA.ptr, RAD_BF16, M, K),
                                   make_2d(dB.ptr, wf32 ? RAD_F32 : RAD_BF16, N, K),
                                   make_2d(dY.ptr, RAD_F32, M, N) };
                RadArgs ba { bt, 3, p, 5, dsc.ptr, sc_bytes, inst, 0, 1, -1, 0 };
                ok = ok && launch_bw_ok(bw, "bw_gemm_nt_f32", ba, s) && dY.download(hy_bw.data());
                const double err = f32_rel_check(hy_ref, hy_bw, 5e-3, 1e-3);
                report(lbl, "gemm_nt_f32", ok && err <= 1.0, err, 1.0);
            }
        }
        if (inst && kg && kg->fini) kg->fini(inst);
    }

    /* 14f. bw_quant_act_fp8: ue8m0=0 AND ue8m0=1 */
    for (int ue8 = 0; ue8 <= 1; ++ue8) {
        const int64_t M = 6, N = 128, grp = 64, ngrp = N / grp;
        std::vector<uint16_t> hX(M * N);
        for (auto& v : hX) v = rad_f32_to_bf16(rand_f32(3.5f));
        std::vector<uint8_t> hQ_ref(M * N), hQ_bw(M * N);
        std::vector<float> hSf_ref(M * ngrp), hSf_bw(M * ngrp);
        RadParam p[] = { P_I("M", M), P_I("n", N), P_I("group", grp), P_S("dtype", "bf16"), P_I("ue8m0", ue8) };
        RadTensor rt[] = { make_2d(hX.data(), RAD_BF16, M, N),
                           make_2d(hQ_ref.data(), RAD_F8E4M3, M, N),
                           make_2d(hSf_ref.data(), RAD_F32, M, ngrp) };
        RadArgs ra { rt, 3, p, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "quant_act_fp8", ra);
        const char* lbl = ue8 ? "bw_quant_act_fp8(ue8m0)" : "bw_quant_act_fp8(f32)";
        if (g_dry_run) {
            report(lbl, "quant_act_fp8", ok, 0.0, 0.0);
        } else {
            DevBuf dX(hX.size() * 2), dQ(hQ_bw.size()), dS(hSf_bw.size() * 4);
            ok = ok && dX.upload(hX.data()) && dQ.ok && dS.ok;
            RadTensor bt[] = { make_2d(dX.ptr, RAD_BF16, M, N),
                               make_2d(dQ.ptr, RAD_F8E4M3, M, N),
                               make_2d(dS.ptr, RAD_F32, M, ngrp) };
            RadArgs ba { bt, 3, p, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_quant_act_fp8", ba, s) && dQ.download(hQ_bw.data())
                    && dS.download(hSf_bw.data());
            const bool q_exact = (hQ_ref == hQ_bw);
            const double sc_err = f32_rel_check(hSf_ref, hSf_bw, ue8 ? 1e-6 : 1e-5, 1e-6);
            report(lbl, "quant_act_fp8", ok && q_exact && sc_err <= 1.0, q_exact ? sc_err : 2.0, 1.0);
        }
    }

    /* 14g. bw_rmsnorm_quant_fp8: residual+out_bf16 AND in-place aliasing (res==out_bf16 & !res x==out_bf16) */
    for (int mode = 0; mode < 3; ++mode) {
        const int64_t M = 6, N = 128, grp = 64, ngrp = N / grp;
        std::vector<uint16_t> hX(M * N), hRes0(M * N), hW(N);
        for (auto& v : hX)    v = rad_f32_to_bf16(rand_f32(2.0f));
        for (auto& v : hRes0) v = rad_f32_to_bf16(rand_f32(1.5f));
        for (auto& v : hW)    v = rad_f32_to_bf16(rand_f32(0.5f));
        std::vector<uint16_t> hX_r = hX, hX_b = hX;
        std::vector<uint16_t> hRes_ref = hRes0, hRes_bw = hRes0, hOut_ref(M * N, 0), hOut_bw(M * N, 0);
        std::vector<uint8_t> hQ_ref(M * N), hQ_bw(M * N);
        std::vector<float> hS_ref(M * ngrp), hS_bw(M * ngrp);
        RadParam p[] = { P_I("M", M), P_I("n", N), P_F("eps", 1e-6), P_I("group", grp),
                         P_S("dtype", "bf16"), P_F("wadd", 1.0) };
        RadTensor empty {};
        RadTensor rt[] = { make_2d(hX_r.data(), RAD_BF16, M, N),
                           (mode == 2) ? empty : make_2d(hRes_ref.data(), RAD_BF16, M, N),
                           make_1d(hW.data(), RAD_BF16, N), make_2d(hQ_ref.data(), RAD_F8E4M3, M, N),
                           make_2d(hS_ref.data(), RAD_F32, M, ngrp),
                           (mode == 1) ? make_2d(hRes_ref.data(), RAD_BF16, M, N)
                                       : ((mode == 2) ? make_2d(hX_r.data(), RAD_BF16, M, N)
                                                      : make_2d(hOut_ref.data(), RAD_BF16, M, N)) };
        RadArgs ra { rt, 6, p, 6, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "rmsnorm_quant_fp8", ra);
        const char* lbl = (mode == 0) ? "bw_rmsnorm_quant_fp8"
                        : ((mode == 1) ? "bw_rmsnorm_quant_fp8(alias-res==ob)" : "bw_rmsnorm_quant_fp8(alias-x==ob)");
        if (g_dry_run) {
            report(lbl, "rmsnorm_quant_fp8", ok, 0.0, 0.0);
        } else {
            DevBuf dX(hX_b.size() * 2), dR(hRes_bw.size() * 2), dW(hW.size() * 2),
                   dQ(hQ_bw.size()), dS(hS_bw.size() * 4), dO(hOut_bw.size() * 2);
            ok = ok && dX.upload(hX_b.data()) && dR.upload(hRes_bw.data()) && dW.upload(hW.data()) && dQ.ok && dS.ok && dO.ok;
            RadTensor bt[] = { make_2d(dX.ptr, RAD_BF16, M, N),
                               (mode == 2) ? empty : make_2d(dR.ptr, RAD_BF16, M, N),
                               make_1d(dW.ptr, RAD_BF16, N), make_2d(dQ.ptr, RAD_F8E4M3, M, N),
                               make_2d(dS.ptr, RAD_F32, M, ngrp),
                               (mode == 1) ? make_2d(dR.ptr, RAD_BF16, M, N)
                                           : ((mode == 2) ? make_2d(dX.ptr, RAD_BF16, M, N)
                                                          : make_2d(dO.ptr, RAD_BF16, M, N)) };
            RadArgs ba { bt, 6, p, 6, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_rmsnorm_quant_fp8", ba, s)
                    && dQ.download(hQ_bw.data()) && dS.download(hS_bw.data())
                    && ((mode == 2) ? dX.download(hX_b.data()) : dR.download(hRes_bw.data()))
                    && ((mode == 0) ? dO.download(hOut_bw.data()) : true);
            std::vector<float> dq_ref(M * N), dq_bw(M * N);
            for (int64_t r = 0; r < M; ++r) {
                for (int64_t c = 0; c < N; ++c) {
                    dq_ref[r * N + c] = rad_fp8e4m3_to_f32(hQ_ref[r * N + c]) * hS_ref[r * ngrp + c / grp];
                    dq_bw[r * N + c]  = rad_fp8e4m3_to_f32(hQ_bw[r * N + c])  * hS_bw[r * ngrp + c / grp];
                }
            }
            const double e_out = (mode == 0) ? std::max(bf16_ulp_check(hRes_ref, hRes_bw, 2.0, 5e-4),
                                                        bf16_ulp_check(hOut_ref, hOut_bw, 2.0, 5e-4))
                               : ((mode == 1) ? bf16_ulp_check(hRes_ref, hRes_bw, 2.0, 5e-4)
                                              : bf16_ulp_check(hX_r, hX_b, 2.0, 5e-4));
            const double e_dq  = f32_rel_check(dq_ref, dq_bw, 0.14, 5e-3);
            const double e_sc  = f32_rel_check(hS_ref, hS_bw, 5e-3, 1e-6);
            const double worst = std::max({ e_out, e_dq, e_sc });
            report(lbl, "rmsnorm_quant_fp8", ok && worst <= 1.0, worst, 1.0);
        }
    }

    /* 14h. bw_gated_quant_fp8: silu+out_bf16 AND sigmoid */
    for (int sig = 0; sig <= 1; ++sig) {
        const int64_t M = 6, N = 128, grp = 64, ngrp = N / grp;
        std::vector<uint16_t> hGU(M * 2 * N), hOut_ref(M * N, 0), hOut_bw(M * N, 0);
        for (auto& v : hGU) v = rad_f32_to_bf16(rand_f32(2.5f));
        std::vector<uint8_t> hQ_ref(M * N), hQ_bw(M * N);
        std::vector<float> hS_ref(M * ngrp), hS_bw(M * ngrp);
        RadParam p[] = { P_I("M", M), P_I("n", N), P_I("group", grp), P_S("dtype", "bf16"),
                         P_S("act", sig ? "sigmoid" : "silu") };
        RadTensor empty {};
        RadTensor rt[] = { make_2d(hGU.data(), RAD_BF16, M, 2 * N), make_2d(hQ_ref.data(), RAD_F8E4M3, M, N),
                           make_2d(hS_ref.data(), RAD_F32, M, ngrp),
                           sig ? empty : make_2d(hOut_ref.data(), RAD_BF16, M, N) };
        RadArgs ra { rt, 4, p, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "gated_quant_fp8", ra);
        const char* lbl = sig ? "bw_gated_quant_fp8(sigmoid)" : "bw_gated_quant_fp8(silu+bf16)";
        if (g_dry_run) {
            report(lbl, "gated_quant_fp8", ok, 0.0, 0.0);
        } else {
            DevBuf dGU(hGU.size() * 2), dQ(hQ_bw.size()), dS(hS_bw.size() * 4), dO(hOut_bw.size() * 2);
            ok = ok && dGU.upload(hGU.data()) && dQ.ok && dS.ok && dO.ok;
            RadTensor bt[] = { make_2d(dGU.ptr, RAD_BF16, M, 2 * N), make_2d(dQ.ptr, RAD_F8E4M3, M, N),
                               make_2d(dS.ptr, RAD_F32, M, ngrp),
                               sig ? empty : make_2d(dO.ptr, RAD_BF16, M, N) };
            RadArgs ba { bt, 4, p, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_gated_quant_fp8", ba, s) && dQ.download(hQ_bw.data())
                    && dS.download(hS_bw.data()) && (sig || dO.download(hOut_bw.data()));
            std::vector<float> dq_ref(M * N), dq_bw(M * N);
            for (int64_t r = 0; r < M; ++r) {
                for (int64_t c = 0; c < N; ++c) {
                    dq_ref[r * N + c] = rad_fp8e4m3_to_f32(hQ_ref[r * N + c]) * hS_ref[r * ngrp + c / grp];
                    dq_bw[r * N + c]  = rad_fp8e4m3_to_f32(hQ_bw[r * N + c])  * hS_bw[r * ngrp + c / grp];
                }
            }
            const double e_out = sig ? 0.0 : bf16_ulp_check(hOut_ref, hOut_bw, 2.0, 5e-4);
            const double e_dq  = f32_rel_check(dq_ref, dq_bw, 0.14, 5e-3);
            const double e_sc  = f32_rel_check(hS_ref, hS_bw, 5e-3, 1e-6);
            const double worst = std::max({ e_out, e_dq, e_sc });
            report(lbl, "gated_quant_fp8", ok && worst <= 1.0, worst, 1.0);
        }
    }

    /* 14h2. bw_gate_quant_fp8: separate gate & x, act=sigmoid (+out_bf16) AND act=silu */
    for (int sig = 0; sig <= 1; ++sig) {
        const int64_t M = 6, N = 128, grp = 64, ngrp = N / grp;
        std::vector<uint16_t> hGate(M * N), hX(M * N), hAct(M * N, 0), hOut_ref(M * N, 0), hOut_bw(M * N, 0);
        for (auto& v : hGate) v = rad_f32_to_bf16(rand_f32(2.5f));
        for (auto& v : hX)    v = rad_f32_to_bf16(rand_f32(2.5f));
        std::vector<uint8_t> hQ_ref(M * N), hQ_bw(M * N);
        std::vector<float> hS_ref(M * ngrp), hS_bw(M * ngrp);
        /* Oracle via libref chain: sigmoid/silu(gate) -> bf16 -> mul(x) -> quant_act_fp8. */
        RadParam pa[] = { P_I("M", M), P_I("n", N), P_S("dtype", "bf16") };
        RadTensor rta[] = { make_2d(hGate.data(), RAD_BF16, M, N), make_2d(hAct.data(), RAD_BF16, M, N) };
        RadArgs raa { rta, 2, pa, 3, nullptr, 0, nullptr, 0, 1, -1, 0 };
        RadParam pm[] = { P_I("n", M * N), P_S("dtype", "bf16") };
        RadTensor rtm[] = { make_1d(hAct.data(), RAD_BF16, M * N), make_1d(hX.data(), RAD_BF16, M * N),
                            make_1d(hOut_ref.data(), RAD_BF16, M * N) };
        RadArgs ram { rtm, 3, pm, 2, nullptr, 0, nullptr, 0, 1, -1, 0 };
        RadParam pq[] = { P_I("M", M), P_I("n", N), P_I("group", grp), P_S("dtype", "bf16"), P_I("ue8m0", 0) };
        RadTensor rtq[] = { make_2d(hOut_ref.data(), RAD_BF16, M, N), make_2d(hQ_ref.data(), RAD_F8E4M3, M, N),
                            make_2d(hS_ref.data(), RAD_F32, M, ngrp) };
        RadArgs raq { rtq, 3, pq, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = (bw.find_kernel("bw_gate_quant_fp8") != nullptr)
               && launch_ref_ok(ref, sig ? "sigmoid" : "silu", raa)
               && launch_ref_ok(ref, "mul", ram)
               && launch_ref_ok(ref, "quant_act_fp8", raq);
        const char* lbl = sig ? "bw_gate_quant_fp8(sigmoid+bf16)" : "bw_gate_quant_fp8(silu)";
        if (g_dry_run) {
            report(lbl, "gate_quant_fp8", ok, 0.0, 0.0);
        } else {
            RadParam pb[] = { P_I("M", M), P_I("n", N), P_I("group", grp), P_S("dtype", "bf16"),
                              P_S("act", sig ? "sigmoid" : "silu") };
            RadTensor empty {};
            DevBuf dG(hGate.size() * 2), dX(hX.size() * 2), dQ(hQ_bw.size()), dS(hS_bw.size() * 4), dO(hOut_bw.size() * 2);
            ok = ok && dG.upload(hGate.data()) && dX.upload(hX.data()) && dQ.ok && dS.ok && dO.ok;
            RadTensor bt[] = { make_2d(dG.ptr, RAD_BF16, M, N), make_2d(dX.ptr, RAD_BF16, M, N),
                               make_2d(dQ.ptr, RAD_F8E4M3, M, N), make_2d(dS.ptr, RAD_F32, M, ngrp),
                               sig ? make_2d(dO.ptr, RAD_BF16, M, N) : empty };
            RadArgs ba { bt, 5, pb, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_gate_quant_fp8", ba, s) && dQ.download(hQ_bw.data())
                    && dS.download(hS_bw.data()) && (!sig || dO.download(hOut_bw.data()));
            std::vector<float> dq_ref(M * N), dq_bw(M * N);
            for (int64_t r = 0; r < M; ++r) {
                for (int64_t c = 0; c < N; ++c) {
                    dq_ref[r * N + c] = rad_fp8e4m3_to_f32(hQ_ref[r * N + c]) * hS_ref[r * ngrp + c / grp];
                    dq_bw[r * N + c]  = rad_fp8e4m3_to_f32(hQ_bw[r * N + c])  * hS_bw[r * ngrp + c / grp];
                }
            }
            const double e_out = sig ? bf16_ulp_check(hOut_ref, hOut_bw, 2.0, 5e-4) : 0.0;
            const double e_dq  = f32_rel_check(dq_ref, dq_bw, 0.14, 5e-3);
            const double e_sc  = f32_rel_check(hS_ref, hS_bw, 5e-3, 1e-6);
            const double worst = std::max({ e_out, e_dq, e_sc });
            report(lbl, "gate_quant_fp8", ok && worst <= 1.0, worst, 1.0);
        }
    }

    /* 14h3 & 14h4. bw_rmsnorm_quant_i8 (per-row i8_step_pos) AND bw_rmsnorm_quant_i8g (per-128) */
    for (int grouped = 0; grouped <= 1; ++grouped) {
        const char* op = grouped ? "rmsnorm_quant_i8g" : "rmsnorm_quant_i8";
        const char* kn = grouped ? "bw_rmsnorm_quant_i8g" : "bw_rmsnorm_quant_i8";
        for (int sandwich = 0; sandwich <= 1; ++sandwich) {
            const int64_t M = 6, N = grouped ? 256 : 128, ngrp = grouped ? (N / 128) : 1;
            const double eps = 1e-6, wadd = 1.0;
            std::vector<uint16_t> hX(M * N), hRes0(M * N), hW(N), hWpost(N);
            for (auto& v : hX)     v = rad_f32_to_bf16(rand_f32(2.0f));
            for (auto& v : hRes0)  v = rad_f32_to_bf16(rand_f32(1.5f));
            for (auto& v : hW)     v = rad_f32_to_bf16(rand_f32(0.5f));
            for (auto& v : hWpost) v = rad_f32_to_bf16(rand_f32(0.5f));
            const float hScalar[1] = { 0.75f };
            std::vector<uint16_t> hPost(M * N, 0), hRes_ref = hRes0, hRes_bw = hRes0;
            std::vector<uint16_t> hOut_ref(M * N, 0), hOut_bw(M * N, 0);
            std::vector<int8_t> hQ_ref(M * N, 0), hQ_bw(M * N, 0);
            std::vector<float> hS_ref(M * ngrp, 0.0f), hS_bw(M * ngrp, 0.0f);

            bool ok = (bw.find_kernel(kn) != nullptr);
            /* Oracle via libref: optional post-norm + residual add + scalar + main rmsnorm + quant_act_i8{,g}. */
            const uint16_t* norm_in = hX.data();
            if (sandwich) {
                RadParam pp[] = { P_I("M", M), P_I("n", N), P_F("eps", eps), P_S("dtype", "bf16"), P_F("wadd", wadd) };
                RadTensor rtp[] = { make_2d(hX.data(), RAD_BF16, M, N), make_1d(hWpost.data(), RAD_BF16, N),
                                    make_2d(hPost.data(), RAD_BF16, M, N) };
                RadArgs rap { rtp, 3, pp, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
                ok = ok && launch_ref_ok(ref, "rmsnorm", rap);
                for (int64_t i = 0; i < M * N; ++i) {
                    float v = rad_bf16_to_f32(rad_f32_to_bf16(rad_bf16_to_f32(hRes_ref[i]) + rad_bf16_to_f32(hPost[i])));
                    hRes_ref[i] = rad_f32_to_bf16(v * hScalar[0]);
                }
                norm_in = hRes_ref.data();
            }
            {
                RadParam pn[] = { P_I("M", M), P_I("n", N), P_F("eps", eps), P_S("dtype", "bf16"), P_F("wadd", wadd) };
                RadTensor rtn[] = { make_2d(const_cast<uint16_t*>(norm_in), RAD_BF16, M, N),
                                    make_1d(hW.data(), RAD_BF16, N), make_2d(hOut_ref.data(), RAD_BF16, M, N) };
                RadArgs ran { rtn, 3, pn, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
                ok = ok && launch_ref_ok(ref, "rmsnorm", ran);
            }
            {
                RadTensor empty {};
                if (grouped) {
                    RadParam pq[] = { P_I("M", M), P_I("n", N), P_I("group", 128), P_S("dtype", "bf16") };
                    RadTensor rtq[] = { make_2d(hOut_ref.data(), RAD_BF16, M, N), make_2d(hQ_ref.data(), RAD_I8, M, N),
                                        make_2d(hS_ref.data(), RAD_F32, M, ngrp) };
                    RadArgs raq { rtq, 3, pq, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
                    ok = ok && launch_ref_ok(ref, "quant_act_i8g", raq);
                } else {
                    RadParam pq[] = { P_I("M", M), P_I("n", N), P_I("group", 128), P_S("dtype", "bf16") };
                    RadTensor rtq[] = { make_2d(hOut_ref.data(), RAD_BF16, M, N), make_2d(hQ_ref.data(), RAD_I8, M, N),
                                        make_1d(hS_ref.data(), RAD_F32, M), empty };
                    RadArgs raq { rtq, 4, pq, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
                    ok = ok && launch_ref_ok(ref, "quant_act_i8", raq);
                }
            }
            const std::string lbl = std::string(kn) + (sandwich ? "(sandwich)" : "(simple)");
            if (g_dry_run) {
                report(lbl.c_str(), op, ok, 0.0, 1.0);
            } else {
                RadParam pb[] = { P_I("M", M), P_I("n", N), P_F("eps", eps), P_S("dtype", "bf16"), P_F("wadd", wadd) };
                RadTensor empty {};
                DevBuf dX(hX.size() * 2), dR(hRes_bw.size() * 2), dW(hW.size() * 2), dWp(hWpost.size() * 2),
                       dScl(sizeof(float)), dQ(hQ_bw.size()), dS(hS_bw.size() * 4), dO(hOut_bw.size() * 2);
                ok = ok && dX.upload(hX.data()) && dR.upload(hRes_bw.data()) && dW.upload(hW.data())
                        && dWp.upload(hWpost.data()) && dScl.upload(hScalar) && dQ.ok && dS.ok && dO.ok;
                RadTensor bt[] = { make_2d(dX.ptr, RAD_BF16, M, N),
                                   sandwich ? make_2d(dR.ptr, RAD_BF16, M, N) : empty,
                                   make_1d(dW.ptr, RAD_BF16, N),
                                   make_2d(dQ.ptr, RAD_I8, M, N),
                                   grouped ? make_2d(dS.ptr, RAD_F32, M, ngrp) : make_1d(dS.ptr, RAD_F32, M),
                                   make_2d(dO.ptr, RAD_BF16, M, N),
                                   sandwich ? make_1d(dWp.ptr, RAD_BF16, N) : empty,
                                   sandwich ? make_1d(dScl.ptr, RAD_F32, 1) : empty };
                RadArgs ba { bt, 8, pb, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
                ok = ok && launch_bw_ok(bw, kn, ba, s) && dQ.download(hQ_bw.data()) && dS.download(hS_bw.data())
                        && dO.download(hOut_bw.data()) && (!sandwich || dR.download(hRes_bw.data()));
                int max_qd = 0;
                for (size_t i = 0; i < hQ_ref.size(); ++i)
                    max_qd = std::max(max_qd, std::abs(int(hQ_ref[i]) - int(hQ_bw[i])));
                const double e_out = std::max(bf16_ulp_check(hOut_ref, hOut_bw, 2.0, 5e-4),
                                              sandwich ? bf16_ulp_check(hRes_ref, hRes_bw, 2.0, 5e-4) : 0.0);
                const double e_sc  = f32_rel_check(hS_ref, hS_bw, 5e-3, 1e-6);
                const double worst = std::max({ e_out, e_sc, double(max_qd) / 2.0 });
                report(lbl.c_str(), op, ok && worst <= 1.0, worst, 1.0);
            }
        }
    }

    /* 14h5 & 14h6. bw_gelu_mul_quant_i8 (per-row i8_step_pos) AND bw_gelu_mul_quant_i8g (per-128) */
    for (int grouped = 0; grouped <= 1; ++grouped) {
        const char* op = grouped ? "gelu_mul_quant_i8g" : "gelu_mul_quant_i8";
        const char* kn = grouped ? "bw_gelu_mul_quant_i8g" : "bw_gelu_mul_quant_i8";
        const int64_t M = 6, N = grouped ? 256 : 128, ngrp = grouped ? (N / 128) : 1;
        std::vector<uint16_t> hGU(M * 2 * N), hOut_ref(M * N, 0), hOut_bw(M * N, 0);
        for (auto& v : hGU) v = rad_f32_to_bf16(rand_f32(2.5f));
        std::vector<int8_t> hQ_ref(M * N, 0), hQ_bw(M * N, 0);
        std::vector<float>  hS_ref(M * ngrp, 0.0f), hS_bw(M * ngrp, 0.0f);
        RadParam pg[] = { P_I("M", M), P_I("n", N), P_S("dtype", "bf16") };
        RadTensor rtg[] = { make_2d(hGU.data(), RAD_BF16, M, 2 * N), make_2d(hOut_ref.data(), RAD_BF16, M, N) };
        RadArgs rag { rtg, 2, pg, 3, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = (bw.find_kernel(kn) != nullptr) && launch_ref_ok(ref, "gelu_mul", rag);
        {
            RadTensor empty {};
            RadParam pq[] = { P_I("M", M), P_I("n", N), P_I("group", 128), P_S("dtype", "bf16") };
            if (grouped) {
                RadTensor rtq[] = { make_2d(hOut_ref.data(), RAD_BF16, M, N), make_2d(hQ_ref.data(), RAD_I8, M, N),
                                    make_2d(hS_ref.data(), RAD_F32, M, ngrp) };
                RadArgs raq { rtq, 3, pq, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
                ok = ok && launch_ref_ok(ref, "quant_act_i8g", raq);
            } else {
                RadTensor rtq[] = { make_2d(hOut_ref.data(), RAD_BF16, M, N), make_2d(hQ_ref.data(), RAD_I8, M, N),
                                    make_1d(hS_ref.data(), RAD_F32, M), empty };
                RadArgs raq { rtq, 4, pq, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
                ok = ok && launch_ref_ok(ref, "quant_act_i8", raq);
            }
        }
        if (g_dry_run) {
            report(kn, op, ok, 0.0, 1.0);
        } else {
            DevBuf dGU(hGU.size() * 2), dQ(hQ_bw.size()), dS(hS_bw.size() * 4), dO(hOut_bw.size() * 2);
            ok = ok && dGU.upload(hGU.data()) && dQ.ok && dS.ok && dO.ok;
            RadTensor bt[] = { make_2d(dGU.ptr, RAD_BF16, M, 2 * N), make_2d(dQ.ptr, RAD_I8, M, N),
                               grouped ? make_2d(dS.ptr, RAD_F32, M, ngrp) : make_1d(dS.ptr, RAD_F32, M),
                               make_2d(dO.ptr, RAD_BF16, M, N) };
            RadArgs ba { bt, 4, pg, 3, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, kn, ba, s) && dQ.download(hQ_bw.data())
                    && dS.download(hS_bw.data()) && dO.download(hOut_bw.data());
            int max_qd = 0;
            for (size_t i = 0; i < hQ_ref.size(); ++i)
                max_qd = std::max(max_qd, std::abs(int(hQ_ref[i]) - int(hQ_bw[i])));
            const double e_out = bf16_ulp_check(hOut_ref, hOut_bw, 2.0, 5e-4);
            const double e_sc  = f32_rel_check(hS_ref, hS_bw, 5e-3, 1e-6);
            const double worst = std::max({ e_out, e_sc, double(max_qd) / 2.0 });
            report(kn, op, ok && worst <= 1.0, worst, 1.0);
        }
    }

    /* 14h7 & 14h8. bw_gemm_nt_q_gated_fp8 AND bw_gemm_nt_q_gated_mxfp4 (decode + prefill MMA) */
    for (int mx = 0; mx <= 1; ++mx) {
        const char* kn = mx ? "bw_gemm_nt_q_gated_mxfp4" : "bw_gemm_nt_q_gated_fp8";
        for (int prefill = 0; prefill <= 1; ++prefill) {
            const int64_t M = prefill ? 35 : 3, N = 128, n = N / 2, K = 128;
            const int64_t kg = mx ? 32 : 64, nkg = K / kg;
            const int64_t qg = 32, ngrp = n / qg;
            const char* act = prefill ? "sigmoid" : "silu";
            std::vector<uint8_t> hA(M * K);
            std::vector<uint8_t> hB(mx ? static_cast<size_t>(N * (K / 2)) : static_cast<size_t>(N * K));
            std::vector<uint8_t> hAs_e8(M * nkg), hBs_e8(N * nkg);
            std::vector<float>   hAs_f(M * nkg), hBs_f(N * nkg);
            for (auto& v : hA) v = rad_f32_to_fp8e4m3(rand_f32(2.0f));
            if (mx) {
                for (auto& v : hB)     v = static_cast<uint8_t>(rand_u32() & 0xFFu);
                for (auto& v : hAs_e8) v = static_cast<uint8_t>(123 + (rand_u32() % 5));
                for (auto& v : hBs_e8) v = static_cast<uint8_t>(123 + (rand_u32() % 5));
            } else {
                for (auto& v : hB)    v = rad_f32_to_fp8e4m3(rand_f32(2.0f));
                for (auto& v : hAs_f) v = 0.05f + std::fabs(rand_f32(0.15f));
                for (auto& v : hBs_f) v = 0.05f + std::fabs(rand_f32(0.15f));
            }
            std::vector<uint8_t>  hQ_ref(M * n), hQ_bw(M * n);
            std::vector<float>    hS_ref(M * ngrp), hS_bw(M * ngrp);
            std::vector<uint16_t> hO_ref(M * n, 0), hO_bw(M * n, 0);
            RadTensor empty {};
            RadParam p[] = { P_I("M", M), P_I("N", N), P_I("K", K), P_I("group", qg),
                             P_S("dtype", mx ? "mxfp4a8" : "fp8a8"), P_S("act", act) };
            RadTensor rt[] = { make_2d(hA.data(), RAD_F8E4M3, M, K),
                               mx ? make_2d(hAs_e8.data(), RAD_E8M0, M, nkg) : make_2d(hAs_f.data(), RAD_F32, M, nkg),
                               make_2d(hB.data(), mx ? RAD_FP4E2M1 : RAD_F8E4M3, N, K),
                               mx ? make_2d(hBs_e8.data(), RAD_E8M0, N, nkg) : make_2d(hBs_f.data(), RAD_F32, N, nkg),
                               make_2d(hQ_ref.data(), RAD_F8E4M3, M, n),
                               make_2d(hS_ref.data(), RAD_F32, M, ngrp),
                               prefill ? empty : make_2d(hO_ref.data(), RAD_BF16, M, n) };
            RadArgs ra { rt, 7, p, 6, nullptr, 0, nullptr, 0, 1, -1, 0 };
            bool ok = (bw.find_kernel(kn) != nullptr) && launch_ref_ok(ref, "gemm_nt_q_gated", ra);
            const std::string lbl = std::string(kn) + (prefill ? "(prefill-sig)" : "(decode-silu)");
            if (g_dry_run) {
                report(lbl.c_str(), "gemm_nt_q_gated", ok, 0.0, 1.0);
            } else {
                DevBuf dA(hA.size()), dAs(mx ? hAs_e8.size() : hAs_f.size() * 4),
                       dB(hB.size()), dBs(mx ? hBs_e8.size() : hBs_f.size() * 4),
                       dQ(hQ_bw.size()), dS(hS_bw.size() * 4), dO(hO_bw.size() * 2);
                ok = ok && dA.upload(hA.data())
                        && (mx ? dAs.upload(hAs_e8.data()) : dAs.upload(hAs_f.data()))
                        && dB.upload(hB.data())
                        && (mx ? dBs.upload(hBs_e8.data()) : dBs.upload(hBs_f.data()))
                        && dQ.ok && dS.ok && dO.ok;
                RadTensor bt[] = { make_2d(dA.ptr, RAD_F8E4M3, M, K),
                                   make_2d(dAs.ptr, mx ? RAD_E8M0 : RAD_F32, M, nkg),
                                   make_2d(dB.ptr, mx ? RAD_FP4E2M1 : RAD_F8E4M3, N, K),
                                   make_2d(dBs.ptr, mx ? RAD_E8M0 : RAD_F32, N, nkg),
                                   make_2d(dQ.ptr, RAD_F8E4M3, M, n),
                                   make_2d(dS.ptr, RAD_F32, M, ngrp),
                                   prefill ? empty : make_2d(dO.ptr, RAD_BF16, M, n) };
                RadArgs ba { bt, 7, p, 6, nullptr, 0, nullptr, 0, 1, -1, 0 };
                ok = ok && launch_bw_ok(bw, kn, ba, s) && dQ.download(hQ_bw.data())
                        && dS.download(hS_bw.data()) && (prefill || dO.download(hO_bw.data()));
                std::vector<float> dq_ref(M * n), dq_bw(M * n);
                for (int64_t r = 0; r < M; ++r) {
                    for (int64_t c = 0; c < n; ++c) {
                        dq_ref[r * n + c] = rad_fp8e4m3_to_f32(hQ_ref[r * n + c]) * hS_ref[r * ngrp + c / qg];
                        dq_bw[r * n + c]  = rad_fp8e4m3_to_f32(hQ_bw[r * n + c])  * hS_bw[r * ngrp + c / qg];
                    }
                }
                const double e_out = prefill ? 0.0 : bf16_ulp_check(hO_ref, hO_bw, 3.0, 5e-3);
                const double e_dq  = f32_rel_check(dq_ref, dq_bw, 0.16, 1e-2);
                const double e_sc  = f32_rel_check(hS_ref, hS_bw, 1e-2, 1e-5);
                const double worst = std::max({ e_out, e_dq, e_sc });
                report(lbl.c_str(), "gemm_nt_q_gated", ok && worst <= 1.0, worst, 1.0);
            }
        }
    }

    /* 14i. bw_embed_lookup_q: FP8 wte + per-row scale + vocab_offset + wscale + ahead */
    {
        const int64_t M = 6, E = 32, V = 16;
        std::vector<int32_t> hTok = { 2, 5, 19, 1, 7, 17 }; /* includes oob (<vocab_offset & >=vocab_offset+V) */
        std::vector<int32_t> hAh  = { 1, 0, 1, 1, 0, 1 };
        std::vector<uint8_t> hWte(V * E);
        std::vector<float> hSc(V);
        for (auto& v : hWte) v = rad_f32_to_fp8e4m3(rand_f32(2.0f));
        for (auto& v : hSc)  v = 0.25f + std::fabs(rand_f32(0.5f));
        std::vector<uint16_t> hx_ref(M * E, 0), hx_bw(M * E, 0);
        RadParam p[] = { P_I("M", M), P_I("n_embd", E), P_I("n_vocab", V), P_S("dtype", "bf16"),
                         P_I("vocab_offset", 2), P_F("wscale", 1.25) };
        RadTensor rt[] = { make_1d(hTok.data(), RAD_I32, M), make_2d(hWte.data(), RAD_F8E4M3, V, E),
                           make_1d(hSc.data(), RAD_F32, V), make_2d(hx_ref.data(), RAD_BF16, M, E),
                           make_1d(hAh.data(), RAD_I32, M) };
        RadArgs ra { rt, 5, p, 6, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "embed_lookup_q", ra);
        if (g_dry_run) {
            report("bw_embed_lookup_q[dry]", "embed_lookup_q", ok, 0.0, 0.0);
        } else {
            DevBuf dT(M * 4), dW(hWte.size()), dS(V * 4), dX(hx_bw.size() * 2), dA(M * 4);
            ok = ok && dT.upload(hTok.data()) && dW.upload(hWte.data()) && dS.upload(hSc.data())
                    && dA.upload(hAh.data()) && dX.ok;
            RadTensor bt[] = { make_1d(dT.ptr, RAD_I32, M), make_2d(dW.ptr, RAD_F8E4M3, V, E),
                               make_1d(dS.ptr, RAD_F32, V), make_2d(dX.ptr, RAD_BF16, M, E),
                               make_1d(dA.ptr, RAD_I32, M) };
            RadArgs ba { bt, 5, p, 6, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_embed_lookup_q", ba, s) && dX.download(hx_bw.data());
            const double err = bf16_ulp_check(hx_ref, hx_bw, 2.0, 5e-4);
            report("bw_embed_lookup_q", "embed_lookup_q", ok && err <= 1.0, err, 1.0);
        }
    }
}

/* ================================================================== 15. Wave B2A: PLE, Vision, & Elementwise */

void test_wave_b2a_ple_vision_elem(const LoadedPlugin& bw, const LoadedPlugin& ref, cudaStream_t s) {
    /* 15a. bw_ple_gate */
    {
        const int64_t M = 6, N = 16, hc = 4, hn = hc * N;
        std::vector<uint16_t> hK(M * hn), hQ(M * hn), hV(M * N), hWk(hn), hWq(hn), hWc(hn);
        for (auto& v : hK)  v = rad_f32_to_bf16(rand_f32(2.0f));
        for (auto& v : hQ)  v = rad_f32_to_bf16(rand_f32(2.0f));
        for (auto& v : hV)  v = rad_f32_to_bf16(rand_f32(2.0f));
        for (auto& v : hWk) v = rad_f32_to_bf16(rand_f32(0.5f));
        for (auto& v : hWq) v = rad_f32_to_bf16(rand_f32(0.5f));
        for (auto& v : hWc) v = rad_f32_to_bf16(rand_f32(0.5f));
        std::vector<uint16_t> hgv_r(M * hn, 0), hgv_b(M * hn, 0), hgvn_r(M * hn, 0), hgvn_b(M * hn, 0);
        RadParam p[] = { P_I("M", M), P_I("n", N), P_I("hc", hc), P_F("eps", 1e-6),
                         P_S("dtype", "bf16"), P_F("wadd", 1.0), P_F("gate_eps", 1e-6) };
        RadTensor rt[] = { make_2d(hK.data(), RAD_BF16, M, hn), make_2d(hQ.data(), RAD_BF16, M, hn),
                           make_2d(hV.data(), RAD_BF16, M, N), make_1d(hWk.data(), RAD_BF16, hn),
                           make_1d(hWq.data(), RAD_BF16, hn), make_1d(hWc.data(), RAD_BF16, hn),
                           make_2d(hgv_r.data(), RAD_BF16, M, hn), make_2d(hgvn_r.data(), RAD_BF16, M, hn) };
        RadArgs ra { rt, 8, p, 7, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "ple_gate", ra);
        if (g_dry_run) {
            report("bw_ple_gate[dry]", "ple_gate", ok, 0.0, 0.0);
        } else {
            DevBuf dK(hK.size() * 2), dQ(hQ.size() * 2), dV(hV.size() * 2),
                   dWk(hn * 2), dWq(hn * 2), dWc(hn * 2), dGV(hgv_b.size() * 2), dGVN(hgvn_b.size() * 2);
            ok = ok && dK.upload(hK.data()) && dQ.upload(hQ.data()) && dV.upload(hV.data())
                    && dWk.upload(hWk.data()) && dWq.upload(hWq.data()) && dWc.upload(hWc.data()) && dGV.ok && dGVN.ok;
            RadTensor bt[] = { make_2d(dK.ptr, RAD_BF16, M, hn), make_2d(dQ.ptr, RAD_BF16, M, hn),
                               make_2d(dV.ptr, RAD_BF16, M, N), make_1d(dWk.ptr, RAD_BF16, hn),
                               make_1d(dWq.ptr, RAD_BF16, hn), make_1d(dWc.ptr, RAD_BF16, hn),
                               make_2d(dGV.ptr, RAD_BF16, M, hn), make_2d(dGVN.ptr, RAD_BF16, M, hn) };
            RadArgs ba { bt, 8, p, 7, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_ple_gate", ba, s)
                    && dGV.download(hgv_b.data()) && dGVN.download(hgvn_b.data());
            const double err = std::max(bf16_ulp_check(hgv_r, hgv_b, 2.0, 5e-4),
                                        bf16_ulp_check(hgvn_r, hgvn_b, 2.0, 5e-4));
            report("bw_ple_gate", "ple_gate", ok && err <= 1.0, err, 1.0);
        }
    }

    /* 15b. bw_ple_conv: dilated causal conv1d + rolling state + resid + has_init + num_accepted */
    {
        const int64_t M = 7, N = 16, wid = 4, dil = 2, st_len = 12, slots = 3;
        std::vector<uint16_t> hX(M * N), hW(N * wid), hRes(M * N), hSt0(slots * N * st_len);
        for (auto& v : hX)   v = rad_f32_to_bf16(rand_f32(1.5f));
        for (auto& v : hW)   v = rad_f32_to_bf16(rand_f32(0.8f));
        for (auto& v : hRes) v = rad_f32_to_bf16(rand_f32(1.0f));
        for (auto& v : hSt0) v = rad_f32_to_bf16(rand_f32(1.0f));
        std::vector<int32_t> hCu = { 0, 3, 7 }, hCidx = { 2, 0 }, hInit = { 0, 1 }, hAcc = { 1, 2 };
        std::vector<uint16_t> hSt_r = hSt0, hSt_b = hSt0, hY_r(M * N, 0), hY_b(M * N, 0);
        RadParam p[] = { P_I("M", M), P_I("n", N), P_I("width", wid), P_I("dilation", dil), P_S("dtype", "bf16") };
        RadTensor rt[] = { make_2d(hX.data(), RAD_BF16, M, N), make_2d(hW.data(), RAD_BF16, N, wid),
                           make_3d(hSt_r.data(), RAD_BF16, slots, N, st_len), make_1d(hCu.data(), RAD_I32, 3),
                           make_2d(hRes.data(), RAD_BF16, M, N), make_1d(hCidx.data(), RAD_I32, 2),
                           make_1d(hInit.data(), RAD_I32, 2), make_1d(hAcc.data(), RAD_I32, 2),
                           make_2d(hY_r.data(), RAD_BF16, M, N) };
        RadArgs ra { rt, 9, p, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "ple_conv", ra);
        if (g_dry_run) {
            report("bw_ple_conv[dry]", "ple_conv", ok, 0.0, 0.0);
        } else {
            DevBuf dX(hX.size() * 2), dW(hW.size() * 2), dSt(hSt_b.size() * 2), dCu(12),
                   dRes(hRes.size() * 2), dCi(8), dIn(8), dAc(8), dY(hY_b.size() * 2);
            ok = ok && dX.upload(hX.data()) && dW.upload(hW.data()) && dSt.upload(hSt_b.data())
                    && dCu.upload(hCu.data()) && dRes.upload(hRes.data()) && dCi.upload(hCidx.data())
                    && dIn.upload(hInit.data()) && dAc.upload(hAcc.data()) && dY.ok;
            RadTensor bt[] = { make_2d(dX.ptr, RAD_BF16, M, N), make_2d(dW.ptr, RAD_BF16, N, wid),
                               make_3d(dSt.ptr, RAD_BF16, slots, N, st_len), make_1d(dCu.ptr, RAD_I32, 3),
                               make_2d(dRes.ptr, RAD_BF16, M, N), make_1d(dCi.ptr, RAD_I32, 2),
                               make_1d(dIn.ptr, RAD_I32, 2), make_1d(dAc.ptr, RAD_I32, 2),
                               make_2d(dY.ptr, RAD_BF16, M, N) };
            RadArgs ba { bt, 9, p, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_ple_conv", ba, s)
                    && dY.download(hY_b.data()) && dSt.download(hSt_b.data());
            const double err = std::max(bf16_ulp_check(hY_r, hY_b, 2.0, 5e-4),
                                        bf16_ulp_check(hSt_r, hSt_b, 1.0, 1e-5));
            report("bw_ple_conv", "ple_conv", ok && err <= 1.0, err, 1.0);
        }
    }

    /* 15c. bw_ngram_ids: eos collapse + ahead_ids + state update */
    {
        const int64_t M = 7, A = 2, H = 4, ng = 3, eos = 2, slots = 2, W = 8;
        std::vector<int32_t> hTok = { 10, 2, 2, 15, 33, 2, 41,  55, 66 };
        std::vector<int32_t> hSt0(slots * W, 0);
        for (size_t i = 0; i < hSt0.size(); ++i) hSt0[i] = static_cast<int32_t>(5 + i);
        std::vector<int32_t> hSt_r = hSt0, hSt_b = hSt0;
        std::vector<int32_t> hCu = { 0, 4, 7 }, hCidx = { 1, 0 }, hInit = { 0, 1 }, hAcc = { 1, 2 };
        std::vector<int64_t> hMul = { 1000003LL, 1000033LL, 1000037LL };
        std::vector<int64_t> hVs  = { 1009LL, 2003LL, 3001LL, 4001LL };
        std::vector<int64_t> hOff = { 0LL, 1009LL, 3012LL, 6013LL };
        std::vector<int32_t> hIds_r(M * H, -1), hIds_b(M * H, -1), hAh_r(A * H, -1), hAh_b(A * H, -1);
        RadParam p[] = { P_I("M", M), P_I("heads", H), P_I("ngram", ng), P_I("eos", eos) };
        RadTensor rt[] = { make_1d(hTok.data(), RAD_I32, M + A), make_2d(hSt_r.data(), RAD_I32, slots, W),
                           make_1d(hCu.data(), RAD_I32, 3), make_1d(hMul.data(), RAD_I64, ng),
                           make_1d(hVs.data(), RAD_I64, H), make_1d(hOff.data(), RAD_I64, H),
                           make_1d(hCidx.data(), RAD_I32, 2), make_1d(hInit.data(), RAD_I32, 2),
                           make_1d(hAcc.data(), RAD_I32, 2), make_2d(hIds_r.data(), RAD_I32, M, H),
                           make_2d(hAh_r.data(), RAD_I32, A, H) };
        RadArgs ra { rt, 11, p, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "ngram_ids", ra);
        if (g_dry_run) {
            report("bw_ngram_ids[dry]", "ngram_ids", ok, 0.0, 0.0);
        } else {
            DevBuf dTok((M + A) * 4), dSt(hSt_b.size() * 4), dCu(12), dMul(ng * 8), dVs(H * 8), dOff(H * 8),
                   dCi(8), dIn(8), dAc(8), dIds(hIds_b.size() * 4), dAh(hAh_b.size() * 4);
            ok = ok && dTok.upload(hTok.data()) && dSt.upload(hSt_b.data()) && dCu.upload(hCu.data())
                    && dMul.upload(hMul.data()) && dVs.upload(hVs.data()) && dOff.upload(hOff.data())
                    && dCi.upload(hCidx.data()) && dIn.upload(hInit.data()) && dAc.upload(hAcc.data())
                    && dIds.ok && dAh.ok;
            RadTensor bt[] = { make_1d(dTok.ptr, RAD_I32, M + A), make_2d(dSt.ptr, RAD_I32, slots, W),
                               make_1d(dCu.ptr, RAD_I32, 3), make_1d(dMul.ptr, RAD_I64, ng),
                               make_1d(dVs.ptr, RAD_I64, H), make_1d(dOff.ptr, RAD_I64, H),
                               make_1d(dCi.ptr, RAD_I32, 2), make_1d(dIn.ptr, RAD_I32, 2),
                               make_1d(dAc.ptr, RAD_I32, 2), make_2d(dIds.ptr, RAD_I32, M, H),
                               make_2d(dAh.ptr, RAD_I32, A, H) };
            RadArgs ba { bt, 11, p, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_ngram_ids", ba, s) && dIds.download(hIds_b.data())
                    && dAh.download(hAh_b.data()) && dSt.download(hSt_b.data());
            const bool eq = (hIds_r == hIds_b) && (hAh_r == hAh_b) && (hSt_r == hSt_b);
            report("bw_ngram_ids", "ngram_ids", ok && eq, eq ? 0.0 : 1.0, 0.0);
        }

        /* 15c2. bw_ngram_ids ckpt_cut (ahead==empty, cu stops at ck=4 < rows, band M_p=M+A) */
        {
            const int64_t M2 = M + A;
            std::vector<int32_t> hSt_r2 = hSt0, hSt_b2 = hSt0, hIds_r2(M2 * H, -1), hIds_b2(M2 * H, -1);
            std::vector<int32_t> hCu2 = { 0, 4 }, hCi2 = { 1 }, hIn2 = { 0 };
            RadTensor empty {};
            RadParam p2[] = { P_I("M", M2), P_I("heads", H), P_I("ngram", ng), P_I("eos", eos) };
            RadTensor rt2[] = { make_1d(hTok.data(), RAD_I32, M2), make_2d(hSt_r2.data(), RAD_I32, slots, W),
                                make_1d(hCu2.data(), RAD_I32, 2), make_1d(hMul.data(), RAD_I64, ng),
                                make_1d(hVs.data(), RAD_I64, H), make_1d(hOff.data(), RAD_I64, H),
                                make_1d(hCi2.data(), RAD_I32, 1), make_1d(hIn2.data(), RAD_I32, 1),
                                empty, make_2d(hIds_r2.data(), RAD_I32, M2, H), empty };
            RadArgs ra2 { rt2, 11, p2, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
            bool ok2 = launch_ref_ok(ref, "ngram_ids", ra2);
            if (g_dry_run) {
                report("bw_ngram_ids(ckpt-cut-no-ahead)[dry]", "ngram_ids", ok2, 0.0, 0.0);
            } else {
                DevBuf dTok(M2 * 4), dSt(hSt_b2.size() * 4), dCu(8), dMul(ng * 8), dVs(H * 8), dOff(H * 8),
                       dCi(4), dIn(4), dIds(hIds_b2.size() * 4);
                ok2 = ok2 && dTok.upload(hTok.data()) && dSt.upload(hSt_b2.data()) && dCu.upload(hCu2.data())
                          && dMul.upload(hMul.data()) && dVs.upload(hVs.data()) && dOff.upload(hOff.data())
                          && dCi.upload(hCi2.data()) && dIn.upload(hIn2.data()) && dIds.upload(hIds_b2.data());
                RadTensor bt2[] = { make_1d(dTok.ptr, RAD_I32, M2), make_2d(dSt.ptr, RAD_I32, slots, W),
                                    make_1d(dCu.ptr, RAD_I32, 2), make_1d(dMul.ptr, RAD_I64, ng),
                                    make_1d(dVs.ptr, RAD_I64, H), make_1d(dOff.ptr, RAD_I64, H),
                                    make_1d(dCi.ptr, RAD_I32, 1), make_1d(dIn.ptr, RAD_I32, 1),
                                    empty, make_2d(dIds.ptr, RAD_I32, M2, H), empty };
                RadArgs ba2 { bt2, 11, p2, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
                ok2 = ok2 && launch_bw_ok(bw, "bw_ngram_ids", ba2, s) && dIds.download(hIds_b2.data())
                          && dSt.download(hSt_b2.data());
                const bool eq2 = (hIds_r2 == hIds_b2) && (hSt_r2 == hSt_b2);
                report("bw_ngram_ids(ckpt-cut-no-ahead)", "ngram_ids", ok2 && eq2, eq2 ? 0.0 : 1.0, 0.0);
            }
        }
    }

    /* 15d. bw_grid_embed, bw_grid_embed_hw (+n_prefix), bw_grid_embed_pad */
    for (int kind = 0; kind < 3; ++kind) {
        const int64_t M = (kind == 1) ? 7 : 5, N = 16, side = 4, npre = (kind == 1) ? 2 : 0;
        std::vector<uint16_t> hX0(M * N), hTbl(side * side * N), hPre(std::max<int64_t>(1, npre) * N);
        for (auto& v : hX0)  v = rad_f32_to_bf16(rand_f32(1.0f));
        for (auto& v : hTbl) v = rad_f32_to_bf16(rand_f32(1.0f));
        for (auto& v : hPre) v = rad_f32_to_bf16(rand_f32(1.0f));
        /* coord: (4, M) = {row, col, H, W} */
        std::vector<int32_t> hCoord(4 * M);
        for (int64_t m = 0; m < M; ++m) {
            if (kind == 1 && m < npre) {
                /* Exercise gr < 0 prefix-token branch in grid_embed_hw! */
                hCoord[0 * M + m] = -1; hCoord[1 * M + m] = static_cast<int32_t>(m);
                hCoord[2 * M + m] = 3;  hCoord[3 * M + m] = 4;
            } else if (kind == 2 && m == 3) {
                hCoord[0 * M + m] = -1; hCoord[1 * M + m] = 5; hCoord[2 * M + m] = 4; hCoord[3 * M + m] = 4;
            } else {
                hCoord[0 * M + m] = static_cast<int32_t>(m % 3);
                hCoord[1 * M + m] = static_cast<int32_t>((m * 2) % 4);
                hCoord[2 * M + m] = 3;
                hCoord[3 * M + m] = 4;
            }
        }
        std::vector<uint16_t> hX_r = hX0, hX_b = hX0;
        const char* op = (kind == 0) ? "grid_embed" : ((kind == 1) ? "grid_embed_hw" : "grid_embed_pad");
        const char* kn = (kind == 0) ? "bw_grid_embed" : ((kind == 1) ? "bw_grid_embed_hw" : "bw_grid_embed_pad");
        RadParam p[] = { P_I("M", M), P_I("n", N), P_I("side", side), P_S("dtype", "bf16"), P_I("n_prefix", npre) };
        const int np = (kind == 1) ? 5 : 4;
        RadTensor rt[] = { make_2d(hX_r.data(), RAD_BF16, M, N), make_2d(hTbl.data(), RAD_BF16, side * side, N),
                           make_2d(hCoord.data(), RAD_I32, 4, M), make_2d(hPre.data(), RAD_BF16, npre, N) };
        const int nt = (kind == 1) ? 4 : 3;
        RadArgs ra { rt, nt, p, np, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, op, ra);
        if (g_dry_run) {
            report(kn, op, ok, 0.0, 0.0);
        } else {
            DevBuf dX(hX_b.size() * 2), dT(hTbl.size() * 2), dC(hCoord.size() * 4), dP(hPre.size() * 2);
            ok = ok && dX.upload(hX_b.data()) && dT.upload(hTbl.data()) && dC.upload(hCoord.data()) && dP.upload(hPre.data());
            RadTensor bt[] = { make_2d(dX.ptr, RAD_BF16, M, N), make_2d(dT.ptr, RAD_BF16, side * side, N),
                               make_2d(dC.ptr, RAD_I32, 4, M), make_2d(dP.ptr, RAD_BF16, npre, N) };
            RadArgs ba { bt, nt, p, np, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, kn, ba, s) && dX.download(hX_b.data());
            const double err = bf16_ulp_check(hX_r, hX_b, 2.0, 5e-4);
            report(kn, op, ok && err <= 1.0, err, 1.0);
        }
    }

    /* 15e. bw_pool_rows & bw_pool_cols */
    for (int cols = 0; cols <= 1; ++cols) {
        const int64_t M = 4, N = 16, K = 4;
        std::vector<uint16_t> hX(cols ? (M * N * K) : (M * K * N));
        for (auto& v : hX) v = rad_f32_to_bf16(rand_f32(2.0f));
        std::vector<uint16_t> hY_r(M * N, 0), hY_b(M * N, 0);
        const char* op = cols ? "pool_cols" : "pool_rows";
        const char* kn = cols ? "bw_pool_cols" : "bw_pool_rows";
        RadParam p[] = { P_I("M", cols ? M : (M * K)), P_I("n", cols ? (N * K) : N),
                         P_I("k", K), P_F("mult", 0.5), P_S("dtype", "bf16") };
        RadTensor rt[] = { make_2d(hX.data(), RAD_BF16, cols ? M : (M * K), cols ? (N * K) : N),
                           make_2d(hY_r.data(), RAD_BF16, M, N) };
        RadArgs ra { rt, 2, p, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, op, ra);
        if (g_dry_run) {
            report(kn, op, ok, 0.0, 0.0);
        } else {
            DevBuf dX(hX.size() * 2), dY(hY_b.size() * 2);
            ok = ok && dX.upload(hX.data()) && dY.ok;
            RadTensor bt[] = { make_2d(dX.ptr, RAD_BF16, cols ? M : (M * K), cols ? (N * K) : N),
                               make_2d(dY.ptr, RAD_BF16, M, N) };
            RadArgs ba { bt, 2, p, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, kn, ba, s) && dY.download(hY_b.data());
            const double err = bf16_ulp_check(hY_r, hY_b, 2.0, 5e-4);
            report(kn, op, ok && err <= 1.0, err, 1.0);
        }
    }

    /* 15f. bw_relu, bw_situ_mul, bw_swiglu_step */
    {
        const int64_t M = 6, N = 32;
        std::vector<uint16_t> hX(M * N), hGU(M * 2 * N), hY_r(M * N, 0), hY_b(M * N, 0);
        for (auto& v : hX)  v = rad_f32_to_bf16(rand_f32(3.0f));
        for (auto& v : hGU) v = rad_f32_to_bf16(rand_f32(4.0f));

        /* relu */
        {
            RadParam p[] = { P_I("M", M), P_I("n", N), P_S("dtype", "bf16") };
            RadTensor rt[] = { make_2d(hX.data(), RAD_BF16, M, N), make_2d(hY_r.data(), RAD_BF16, M, N) };
            RadArgs ra { rt, 2, p, 3, nullptr, 0, nullptr, 0, 1, -1, 0 };
            bool ok = launch_ref_ok(ref, "relu", ra);
            if (g_dry_run) { report("bw_relu[dry]", "relu", ok, 0.0, 0.0); }
            else {
                DevBuf dX(hX.size() * 2), dY(hY_b.size() * 2);
                ok = ok && dX.upload(hX.data()) && dY.ok;
                RadTensor bt[] = { make_2d(dX.ptr, RAD_BF16, M, N), make_2d(dY.ptr, RAD_BF16, M, N) };
                RadArgs ba { bt, 2, p, 3, nullptr, 0, nullptr, 0, 1, -1, 0 };
                ok = ok && launch_bw_ok(bw, "bw_relu", ba, s) && dY.download(hY_b.data());
                const double err = bf16_ulp_check(hY_r, hY_b, 1.0, 1e-5);
                report("bw_relu", "relu", ok && err <= 1.0, err, 1.0);
            }
        }
        /* situ_mul */
        {
            RadParam p[] = { P_I("M", M), P_I("n", N), P_S("dtype", "bf16"), P_F("gate_cap", 2.5), P_F("up_cap", 3.0) };
            RadTensor rt[] = { make_2d(hGU.data(), RAD_BF16, M, 2 * N), make_2d(hY_r.data(), RAD_BF16, M, N) };
            RadArgs ra { rt, 2, p, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
            bool ok = launch_ref_ok(ref, "situ_mul", ra);
            if (g_dry_run) { report("bw_situ_mul[dry]", "situ_mul", ok, 0.0, 0.0); }
            else {
                DevBuf dGU(hGU.size() * 2), dY(hY_b.size() * 2);
                ok = ok && dGU.upload(hGU.data()) && dY.ok;
                RadTensor bt[] = { make_2d(dGU.ptr, RAD_BF16, M, 2 * N), make_2d(dY.ptr, RAD_BF16, M, N) };
                RadArgs ba { bt, 2, p, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
                ok = ok && launch_bw_ok(bw, "bw_situ_mul", ba, s) && dY.download(hY_b.data());
                const double err = bf16_ulp_check(hY_r, hY_b, 2.0, 5e-4);
                report("bw_situ_mul", "situ_mul", ok && err <= 1.0, err, 1.0);
            }
        }
        /* swiglu_step */
        {
            RadParam p[] = { P_I("M", M), P_I("n", N), P_F("limit", 1.5), P_S("dtype", "bf16") };
            RadTensor rt[] = { make_2d(hGU.data(), RAD_BF16, M, 2 * N), make_2d(hY_r.data(), RAD_BF16, M, N) };
            RadArgs ra { rt, 2, p, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
            bool ok = launch_ref_ok(ref, "swiglu_step", ra);
            if (g_dry_run) { report("bw_swiglu_step[dry]", "swiglu_step", ok, 0.0, 0.0); }
            else {
                DevBuf dGU(hGU.size() * 2), dY(hY_b.size() * 2);
                ok = ok && dGU.upload(hGU.data()) && dY.ok;
                RadTensor bt[] = { make_2d(dGU.ptr, RAD_BF16, M, 2 * N), make_2d(dY.ptr, RAD_BF16, M, N) };
                RadArgs ba { bt, 2, p, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
                ok = ok && launch_bw_ok(bw, "bw_swiglu_step", ba, s) && dY.download(hY_b.data());
                const double err = bf16_ulp_check(hY_r, hY_b, 2.0, 5e-4);
                report("bw_swiglu_step", "swiglu_step", ok && err <= 1.0, err, 1.0);
            }
        }
    }

    /* 15g. bw_iota */
    {
        const int64_t M = 19;
        std::vector<int32_t> hy_r(M, 0), hy_b(M, 0);
        RadParam p[] = { P_I("M", M), P_I("start", 3), P_I("step", 2), P_I("period", 5) };
        RadTensor rt[] = { make_1d(hy_r.data(), RAD_I32, M) };
        RadArgs ra { rt, 1, p, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "iota", ra);
        if (g_dry_run) { report("bw_iota[dry]", "iota", ok, 0.0, 0.0); }
        else {
            DevBuf dY(M * 4);
            RadTensor bt[] = { make_1d(dY.ptr, RAD_I32, M) };
            RadArgs ba { bt, 1, p, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && dY.ok && launch_bw_ok(bw, "bw_iota", ba, s) && dY.download(hy_b.data());
            const bool eq = (hy_r == hy_b);
            report("bw_iota", "iota", ok && eq, eq ? 0.0 : 1.0, 0.0);
        }
    }

    /* 15h. bw_scatter_add_rows: duplicate destination indices + negative index */
    {
        const int64_t M = 6, N = 24, dst_rows = 4;
        std::vector<uint16_t> hV(M * N), hX0(dst_rows * N);
        for (auto& v : hV)  v = rad_f32_to_bf16(rand_f32(1.5f));
        for (auto& v : hX0) v = rad_f32_to_bf16(rand_f32(1.0f));
        std::vector<int32_t> hIdx = { 1, 3, 1, -1, 0, 1 };
        std::vector<uint16_t> hX_r = hX0, hX_b = hX0;
        RadParam p[] = { P_I("M", M), P_I("n", N), P_S("dtype", "bf16") };
        RadTensor rt[] = { make_2d(hV.data(), RAD_BF16, M, N), make_1d(hIdx.data(), RAD_I32, M),
                           make_2d(hX_r.data(), RAD_BF16, dst_rows, N) };
        RadArgs ra { rt, 3, p, 3, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "scatter_add_rows", ra);
        if (g_dry_run) { report("bw_scatter_add_rows[dry]", "scatter_add_rows", ok, 0.0, 0.0); }
        else {
            DevBuf dV(hV.size() * 2), dI(M * 4), dX(hX_b.size() * 2);
            ok = ok && dV.upload(hV.data()) && dI.upload(hIdx.data()) && dX.upload(hX_b.data());
            RadTensor bt[] = { make_2d(dV.ptr, RAD_BF16, M, N), make_1d(dI.ptr, RAD_I32, M),
                               make_2d(dX.ptr, RAD_BF16, dst_rows, N) };
            RadArgs ba { bt, 3, p, 3, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_scatter_add_rows", ba, s) && dX.download(hX_b.data());
            const double err = bf16_ulp_check(hX_r, hX_b, 2.0, 5e-4);
            report("bw_scatter_add_rows", "scatter_add_rows", ok && err <= 1.0, err, 1.0);
        }
    }

    /* 15i. bw_pixtral_merge: multi-image variable grids (2x4 + 4x2 = 16 patches, merge=2, BF16 + F32) */
    {
        const int64_t M = 16, N = 16, K = 2, out_rows = M / (K * K), out_cols = N * K * K;
        std::vector<int32_t> hCoord(static_cast<size_t>(4 * M), 0);
        /* Image 0: 2x4 (8 patches), Image 1: 4x2 (8 patches) */
        const int imgs[2][2] = { { 2, 4 }, { 4, 2 } };
        int64_t cur = 0;
        for (int im = 0; im < 2; ++im) {
            const int H = imgs[im][0], W = imgs[im][1];
            for (int r = 0; r < H; ++r) {
                for (int c = 0; c < W; ++c) {
                    hCoord[0 * M + cur] = r;
                    hCoord[1 * M + cur] = c;
                    hCoord[2 * M + cur] = H;
                    hCoord[3 * M + cur] = W;
                    ++cur;
                }
            }
        }
        /* BF16 */
        {
            std::vector<uint16_t> hX(static_cast<size_t>(M * N));
            for (auto& v : hX) v = rad_f32_to_bf16(rand_f32(2.0f));
            std::vector<uint16_t> hY_r(static_cast<size_t>(out_rows * out_cols), 0xBEEFu);
            std::vector<uint16_t> hY_b(static_cast<size_t>(out_rows * out_cols), 0xBEEFu);
            RadParam p[] = { P_I("M", M), P_I("n", N), P_I("merge", K), P_S("dtype", "bf16") };
            RadTensor rt[] = { make_2d(hX.data(), RAD_BF16, M, N),
                               make_2d(hCoord.data(), RAD_I32, 4, M),
                               make_2d(hY_r.data(), RAD_BF16, out_rows, out_cols) };
            RadArgs ra { rt, 3, p, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
            bool ok = launch_ref_ok(ref, "pixtral_merge", ra);
            /* Verify non-no-op output. */
            bool wrote = false;
            for (uint16_t v : hY_r) if (v != 0xBEEFu) { wrote = true; break; }
            ok = ok && wrote;
            /* Hostile boundary checks on libref + real libbw host validation (runs in --cpu-dry-run
             * too whenever real libbw.so is loaded, returning before any CUDA API call). */
            RadParam p_bad[] = { P_I("M", 15), P_I("n", N), P_I("merge", K), P_S("dtype", "bf16") };
            RadTensor rt_bad[] = { make_2d(hX.data(), RAD_BF16, 15, N),
                                   make_2d(hCoord.data(), RAD_I32, 4, 15),
                                   make_2d(hY_b.data(), RAD_BF16, out_rows, out_cols) };
            RadArgs ra_bad { rt_bad, 3, p_bad, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
            const RadKernelInfo* rk = ref.find_kernel("pixtral_merge");
            if (rk && rk->launch) ok = ok && (rk->launch(&ra_bad, nullptr) != RAD_OK);
            const RadKernelInfo* bk_pm = bw.find_kernel("bw_pixtral_merge");
            if (bk_pm && bk_pm->launch && bk_pm->launch(nullptr, nullptr) == RAD_E_INVAL) {
                /* Real libbw.so loaded: exercise pre-launch validation directly on CPU. */
                ok = ok && (bk_pm->launch(&ra_bad, nullptr) == RAD_E_SHAPE);
                RadTensor bt_al[] = { make_2d(hX.data(), RAD_BF16, M, N),
                                      make_2d(hCoord.data(), RAD_I32, 4, M),
                                      make_2d(hX.data(), RAD_BF16, out_rows, out_cols) };
                RadArgs ba_al { bt_al, 3, p, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
                ok = ok && (bk_pm->launch(&ba_al, nullptr) == RAD_E_INVAL);
                RadTensor bt_part[] = { make_2d(hX.data(), RAD_BF16, M, N),
                                        make_2d(hCoord.data(), RAD_I32, 4, M),
                                        make_2d(hX.data() + 1, RAD_BF16, out_rows, out_cols) };
                RadArgs ba_part { bt_part, 3, p, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
                ok = ok && (bk_pm->launch(&ba_part, nullptr) == RAD_E_INVAL);
            }

            if (g_dry_run) {
                report("bw_pixtral_merge(bf16)[dry]", "pixtral_merge", ok, 0.0, 0.0);
            } else {
                DevBuf dX(hX.size() * 2), dC(hCoord.size() * 4), dY(hY_b.size() * 2);
                ok = ok && dX.upload(hX.data()) && dC.upload(hCoord.data()) && dY.upload(hY_b.data());
                RadTensor bt[] = { make_2d(dX.ptr, RAD_BF16, M, N),
                                   make_2d(dC.ptr, RAD_I32, 4, M),
                                   make_2d(dY.ptr, RAD_BF16, out_rows, out_cols) };
                RadArgs ba { bt, 3, p, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
                ok = ok && launch_bw_ok(bw, "bw_pixtral_merge", ba, s) && dY.download(hY_b.data());
                /* Hostile guard: aliasing x==y must return RAD_E_INVAL. */
                RadTensor bt_alias[] = { make_2d(dX.ptr, RAD_BF16, M, N),
                                         make_2d(dC.ptr, RAD_I32, 4, M),
                                         make_2d(dX.ptr, RAD_BF16, out_rows, out_cols) };
                RadArgs ba_alias { bt_alias, 3, p, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
                const RadKernelInfo* bk = bw.find_kernel("bw_pixtral_merge");
                if (bk && bk->launch) ok = ok && (bk->launch(&ba_alias, s) == RAD_E_INVAL);
                report("bw_pixtral_merge(bf16)", "pixtral_merge", ok && hY_r == hY_b,
                       (hY_r == hY_b) ? 0.0 : 1.0, 0.0);
            }
        }
        /* F32 */
        {
            std::vector<float> hX(static_cast<size_t>(M * N));
            for (auto& v : hX) v = rand_f32(3.0f);
            std::vector<float> hY_r(static_cast<size_t>(out_rows * out_cols), -999.0f);
            std::vector<float> hY_b(static_cast<size_t>(out_rows * out_cols), -999.0f);
            RadParam p[] = { P_I("M", M), P_I("n", N), P_I("merge", K), P_S("dtype", "f32") };
            RadTensor rt[] = { make_2d(hX.data(), RAD_F32, M, N),
                               make_2d(hCoord.data(), RAD_I32, 4, M),
                               make_2d(hY_r.data(), RAD_F32, out_rows, out_cols) };
            RadArgs ra { rt, 3, p, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
            bool ok = launch_ref_ok(ref, "pixtral_merge", ra);
            if (g_dry_run) {
                report("bw_pixtral_merge(f32)[dry]", "pixtral_merge", ok, 0.0, 0.0);
            } else {
                DevBuf dX(hX.size() * 4), dC(hCoord.size() * 4), dY(hY_b.size() * 4);
                ok = ok && dX.upload(hX.data()) && dC.upload(hCoord.data()) && dY.upload(hY_b.data());
                RadTensor bt[] = { make_2d(dX.ptr, RAD_F32, M, N),
                                   make_2d(dC.ptr, RAD_I32, 4, M),
                                   make_2d(dY.ptr, RAD_F32, out_rows, out_cols) };
                RadArgs ba { bt, 3, p, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
                ok = ok && launch_bw_ok(bw, "bw_pixtral_merge", ba, s) && dY.download(hY_b.data());
                report("bw_pixtral_merge(f32)", "pixtral_merge", ok && hY_r == hY_b,
                       (hY_r == hY_b) ? 0.0 : 1.0, 0.0);
            }
        }
    }

    /* 15j. bw_window_order: multi-frame ragged windows (5x3 + 3x4 = 27 patches, window=2 and 0) */
    for (int win : { 2, 0 }) {
        const int64_t M = 27;
        std::vector<int32_t> hCrd(static_cast<size_t>(4 * M), 0);
        std::vector<int32_t> hCu = { 0, 15, 27 };
        const int frames[2][2] = { { 5, 3 }, { 3, 4 } };
        int64_t cur = 0;
        for (int f = 0; f < 2; ++f) {
            for (int r = 0; r < frames[f][0]; ++r) {
                for (int c = 0; c < frames[f][1]; ++c) {
                    hCrd[0 * M + cur] = r;
                    hCrd[1 * M + cur] = c;
                    hCrd[2 * M + cur] = frames[f][0];
                    hCrd[3 * M + cur] = frames[f][1];
                    ++cur;
                }
            }
        }
        std::vector<int32_t> hIdx_r(M, -1), hInv_r(M, -1), hPos_r(2 * M, -1), hCuw_r(M + 1, -1);
        std::vector<int32_t> hIdx_b(M, -1), hInv_b(M, -1), hPos_b(2 * M, -1), hCuw_b(M + 1, -1);
        RadParam p[] = { P_I("M", M), P_I("window", win) };
        RadTensor rt[] = { make_2d(hCrd.data(), RAD_I32, 4, M), make_1d(hCu.data(), RAD_I32, 3),
                           make_1d(hIdx_r.data(), RAD_I32, M), make_1d(hInv_r.data(), RAD_I32, M),
                           make_2d(hPos_r.data(), RAD_I32, 2, M), make_1d(hCuw_r.data(), RAD_I32, M + 1) };
        RadArgs ra { rt, 6, p, 2, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "window_order", ra);
        /* Verify bijection idx[inv[p]] == p on reference oracle. */
        for (int64_t q = 0; ok && q < M; ++q) {
            const int32_t sl = hInv_r[static_cast<size_t>(q)];
            if (sl < 0 || sl >= M || hIdx_r[static_cast<size_t>(sl)] != q) ok = false;
        }
        const char* tag = win > 0 ? (g_dry_run ? "bw_window_order(w=2)[dry]" : "bw_window_order(w=2)")
                                  : (g_dry_run ? "bw_window_order(w=0)[dry]" : "bw_window_order(w=0)");
        if (g_dry_run) {
            report(tag, "window_order", ok, 0.0, 0.0);
        } else {
            DevBuf dCrd(hCrd.size() * 4), dCu(hCu.size() * 4),
                   dIdx(M * 4), dInv(M * 4), dPos(2 * M * 4), dCuw((M + 1) * 4);
            ok = ok && dCrd.upload(hCrd.data()) && dCu.upload(hCu.data()) &&
                 dIdx.upload(hIdx_b.data()) && dInv.upload(hInv_b.data()) &&
                 dPos.upload(hPos_b.data()) && dCuw.upload(hCuw_b.data());
            RadTensor bt[] = { make_2d(dCrd.ptr, RAD_I32, 4, M), make_1d(dCu.ptr, RAD_I32, 3),
                               make_1d(dIdx.ptr, RAD_I32, M), make_1d(dInv.ptr, RAD_I32, M),
                               make_2d(dPos.ptr, RAD_I32, 2, M), make_1d(dCuw.ptr, RAD_I32, M + 1) };
            RadArgs ba { bt, 6, p, 2, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_window_order", ba, s) &&
                 dIdx.download(hIdx_b.data()) && dInv.download(hInv_b.data()) &&
                 dPos.download(hPos_b.data()) && dCuw.download(hCuw_b.data());
            const bool exact = (hIdx_r == hIdx_b) && (hInv_r == hInv_b) &&
                               (hPos_r == hPos_b) && (hCuw_r == hCuw_b);
            report(tag, "window_order", ok && exact, exact ? 0.0 : 1.0, 0.0);
        }
        /* Also verify cu == nullptr and P > M (identity tail) + invalid stride rejection. */
        if (win == 2) {
            const int64_t P2 = 30, M2 = 27;
            std::vector<int32_t> hCrd2(static_cast<size_t>(4 * P2), 0);
            for (int64_t r = 0; r < 9; ++r) {
                for (int64_t c = 0; c < 3; ++c) {
                    const int64_t idx0 = r * 3 + c;
                    hCrd2[0 * P2 + idx0] = static_cast<int32_t>(r);
                    hCrd2[1 * P2 + idx0] = static_cast<int32_t>(c);
                    hCrd2[2 * P2 + idx0] = 9;
                    hCrd2[3 * P2 + idx0] = 3;
                }
            }
            std::vector<int32_t> i_r(P2, -1), v_r(P2, -1), pos_r(2 * P2, -1), cuw_r(P2 + 1, -1);
            std::vector<int32_t> i_b(P2, -1), v_b(P2, -1), pos_b(2 * P2, -1), cuw_b(P2 + 1, -1);
            std::vector<int32_t> hCu2 = { 0, static_cast<int32_t>(M2) };
            RadTensor empty_cu {};
            RadParam p2[] = { P_I("M", M2), P_I("window", 2) };
            /* libref requires explicit cu={0, M2}; bw_window_order also supports cu==nullptr. */
            RadTensor rt2[] = { make_2d(hCrd2.data(), RAD_I32, 4, P2), make_1d(hCu2.data(), RAD_I32, 2),
                                make_1d(i_r.data(), RAD_I32, P2), make_1d(v_r.data(), RAD_I32, P2),
                                make_2d(pos_r.data(), RAD_I32, 2, P2), make_1d(cuw_r.data(), RAD_I32, P2 + 1) };
            RadArgs ra2 { rt2, 6, p2, 2, nullptr, 0, nullptr, 0, 1, -1, 0 };
            bool ok2 = launch_ref_ok(ref, "window_order", ra2);
            for (int64_t q = M2; ok2 && q < P2; ++q) {
                if (i_r[static_cast<size_t>(q)] != q || v_r[static_cast<size_t>(q)] != q) ok2 = false;
            }
            const RadKernelInfo* bk_wo = bw.find_kernel("bw_window_order");
            if (bk_wo && bk_wo->launch && bk_wo->launch(nullptr, nullptr) == RAD_E_INVAL) {
                /* Exercise real libbw.so pre-launch stride & overlap guards even in --cpu-dry-run. */
                RadTensor bad_crd = make_2d(hCrd2.data(), RAD_I32, 4, P2);
                bad_crd.stride[0] = P2 - 1;
                RadTensor bt_s[] = { bad_crd, empty_cu, rt2[2], rt2[3], rt2[4], rt2[5] };
                RadArgs ba_s { bt_s, 6, p2, 2, nullptr, 0, nullptr, 0, 1, -1, 0 };
                ok2 = ok2 && (bk_wo->launch(&ba_s, nullptr) == RAD_E_STRIDE);
                RadTensor bt_o[] = { rt2[0], empty_cu, rt2[2], rt2[2], rt2[4], rt2[5] };
                RadArgs ba_o { bt_o, 6, p2, 2, nullptr, 0, nullptr, 0, 1, -1, 0 };
                ok2 = ok2 && (bk_wo->launch(&ba_o, nullptr) == RAD_E_INVAL);
            }
            if (g_dry_run) {
                report("bw_window_order(null_cu+tail)[dry]", "window_order", ok2, 0.0, 0.0);
            } else {
                DevBuf dCrd2(hCrd2.size() * 4), dI2(P2 * 4), dV2(P2 * 4), dPos2(2 * P2 * 4), dCuw2((P2 + 1) * 4);
                ok2 = ok2 && dCrd2.upload(hCrd2.data()) && dI2.upload(i_b.data()) &&
                      dV2.upload(v_b.data()) && dPos2.upload(pos_b.data()) && dCuw2.upload(cuw_b.data());
                RadTensor bt2[] = { make_2d(dCrd2.ptr, RAD_I32, 4, P2), empty_cu,
                                    make_1d(dI2.ptr, RAD_I32, P2), make_1d(dV2.ptr, RAD_I32, P2),
                                    make_2d(dPos2.ptr, RAD_I32, 2, P2), make_1d(dCuw2.ptr, RAD_I32, P2 + 1) };
                RadArgs ba2 { bt2, 6, p2, 2, nullptr, 0, nullptr, 0, 1, -1, 0 };
                ok2 = ok2 && launch_bw_ok(bw, "bw_window_order", ba2, s) &&
                      dI2.download(i_b.data()) && dV2.download(v_b.data()) &&
                      dPos2.download(pos_b.data()) && dCuw2.download(cuw_b.data());
                /* Hostile stride check: crd.stride[0] < crd.shape[1] must fail with RAD_E_STRIDE. */
                RadTensor bad_crd = make_2d(dCrd2.ptr, RAD_I32, 4, P2);
                bad_crd.stride[0] = P2 - 1;
                RadTensor bt_bad[] = { bad_crd, empty_cu, bt2[2], bt2[3], bt2[4], bt2[5] };
                RadArgs ba_bad { bt_bad, 6, p2, 2, nullptr, 0, nullptr, 0, 1, -1, 0 };
                const RadKernelInfo* bk = bw.find_kernel("bw_window_order");
                if (bk && bk->launch) ok2 = ok2 && (bk->launch(&ba_bad, s) == RAD_E_STRIDE);
                const bool exact2 = (i_r == i_b) && (v_r == v_b) && (pos_r == pos_b) && (cuw_r == cuw_b);
                report("bw_window_order(null_cu+tail)", "window_order", ok2 && exact2, exact2 ? 0.0 : 1.0, 0.0);
            }
        }
    }

    /* 15k. bw_table_add: BF16+BF16, BF16+F32, 3D [rows, L, n], and L=1 in-place y==x + L>1 alias refusal */
    for (int t_f32 = 0; t_f32 <= 1; ++t_f32) {
        const int64_t M = 5, N = 13, L = 6;
        std::vector<uint16_t> hX(static_cast<size_t>(M * N));
        std::vector<uint16_t> hT16(static_cast<size_t>(L * N));
        std::vector<float>    hT32(static_cast<size_t>(L * N));
        for (auto& v : hX) v = rad_f32_to_bf16(rand_f32(2.0f));
        for (size_t i = 0; i < hT16.size(); ++i) {
            const float f = rand_f32(1.5f);
            hT16[i] = rad_f32_to_bf16(f);
            hT32[i] = f;
        }
        std::vector<uint16_t> hY_r(static_cast<size_t>(M * L * N), 0), hY_b(static_cast<size_t>(M * L * N), 0);
        RadParam p[] = { P_I("M", M), P_I("n", N), P_I("L", L), P_S("dtype", "bf16") };
        RadTensor rt[] = { make_2d(hX.data(), RAD_BF16, M, N),
                           t_f32 ? make_2d(hT32.data(), RAD_F32, L, N)
                                 : make_2d(hT16.data(), RAD_BF16, L, N),
                           make_3d(hY_r.data(), RAD_BF16, M, L, N) };
        RadArgs ra { rt, 3, p, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "table_add", ra);
        const char* tag = t_f32 ? (g_dry_run ? "bw_table_add(bf16+f32+3d)[dry]" : "bw_table_add(bf16+f32+3d)")
                                : (g_dry_run ? "bw_table_add(bf16+bf16+3d)[dry]" : "bw_table_add(bf16+bf16+3d)");
        if (g_dry_run) {
            report(tag, "table_add", ok, 0.0, 0.0);
        } else {
            DevBuf dX(hX.size() * 2), dT(t_f32 ? hT32.size() * 4 : hT16.size() * 2), dY(hY_b.size() * 2);
            ok = ok && dX.upload(hX.data()) &&
                 (t_f32 ? dT.upload(hT32.data()) : dT.upload(hT16.data())) && dY.ok;
            RadTensor bt[] = { make_2d(dX.ptr, RAD_BF16, M, N),
                               make_2d(dT.ptr, t_f32 ? RAD_F32 : RAD_BF16, L, N),
                               make_3d(dY.ptr, RAD_BF16, M, L, N) };
            RadArgs ba { bt, 3, p, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_table_add", ba, s) && dY.download(hY_b.data());
            /* L > 1 aliasing y == x must return RAD_E_INVAL. */
            RadTensor bt_bad[] = { make_2d(dY.ptr, RAD_BF16, M, N), bt[1], bt[2] };
            RadArgs ba_bad { bt_bad, 3, p, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
            const RadKernelInfo* bk = bw.find_kernel("bw_table_add");
            if (bk && bk->launch) ok = ok && (bk->launch(&ba_bad, s) == RAD_E_INVAL);
            report(tag, "table_add", ok && hY_r == hY_b, (hY_r == hY_b) ? 0.0 : 1.0, 0.0);
        }
    }
    /* L == 1 in-place y == x (Muse i8 vision bias path). */
    {
        const int64_t M = 7, N = 19, L = 1;
        std::vector<uint16_t> hX_r(static_cast<size_t>(M * N)), hT(static_cast<size_t>(N));
        for (auto& v : hX_r) v = rad_f32_to_bf16(rand_f32(2.0f));
        for (auto& v : hT)   v = rad_f32_to_bf16(rand_f32(1.0f));
        std::vector<uint16_t> hX_b = hX_r;
        RadParam p[] = { P_I("M", M), P_I("n", N), P_I("L", L), P_S("dtype", "bf16") };
        RadTensor rt[] = { make_2d(hX_r.data(), RAD_BF16, M, N), make_1d(hT.data(), RAD_BF16, N),
                           make_2d(hX_r.data(), RAD_BF16, M, N) };
        RadArgs ra { rt, 3, p, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "table_add", ra);
        if (g_dry_run) {
            report("bw_table_add(inplace_L1)[dry]", "table_add", ok, 0.0, 0.0);
        } else {
            DevBuf dXY(hX_b.size() * 2), dT(hT.size() * 2);
            ok = ok && dXY.upload(hX_b.data()) && dT.upload(hT.data());
            RadTensor bt[] = { make_2d(dXY.ptr, RAD_BF16, M, N), make_1d(dT.ptr, RAD_BF16, N),
                               make_2d(dXY.ptr, RAD_BF16, M, N) };
            RadArgs ba { bt, 3, p, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_table_add", ba, s) && dXY.download(hX_b.data());
            /* Overlapping output row stride must be rejected with RAD_E_STRIDE. */
            RadTensor bad_y = make_2d(dXY.ptr, RAD_BF16, M, N);
            bad_y.stride[0] = N - 1;
            RadTensor bt_bad[] = { make_2d(dXY.ptr, RAD_BF16, M, N), make_1d(dT.ptr, RAD_BF16, N), bad_y };
            RadArgs ba_bad { bt_bad, 3, p, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
            const RadKernelInfo* bk = bw.find_kernel("bw_table_add");
            if (bk && bk->launch) ok = ok && (bk->launch(&ba_bad, s) == RAD_E_STRIDE);
            report("bw_table_add(inplace_L1)", "table_add", ok && hX_r == hX_b,
                   (hX_r == hX_b) ? 0.0 : 1.0, 0.0);
        }
    }
    /* Rank-5 contiguous tensor [2, 2, 2, 2, 16] (RAD_MAX_RANK==6 folding check). */
    {
        const int64_t R = 16, N = 16, L = 1;
        std::vector<uint16_t> hX(static_cast<size_t>(R * N)), hT(static_cast<size_t>(N));
        for (auto& v : hX) v = rad_f32_to_bf16(rand_f32(2.0f));
        for (auto& v : hT) v = rad_f32_to_bf16(rand_f32(1.0f));
        std::vector<uint16_t> hY_r(static_cast<size_t>(R * N), 0), hY_b(static_cast<size_t>(R * N), 0);
        auto make_5d = [](void* ptr) {
            RadTensor t {};
            t.data = ptr; t.dtype = RAD_BF16; t.rank = 5;
            t.shape[0] = 2; t.shape[1] = 2; t.shape[2] = 2; t.shape[3] = 2; t.shape[4] = 16;
            t.stride[0] = 128; t.stride[1] = 64; t.stride[2] = 32; t.stride[3] = 16; t.stride[4] = 1;
            return t;
        };
        RadParam p[] = { P_I("M", R), P_I("n", N), P_I("L", L), P_S("dtype", "bf16") };
        RadTensor rt[] = { make_5d(hX.data()), make_1d(hT.data(), RAD_BF16, N), make_5d(hY_r.data()) };
        RadArgs ra { rt, 3, p, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "table_add", ra);
        const RadKernelInfo* bk_ta = bw.find_kernel("bw_table_add");
        if (bk_ta && bk_ta->launch && bk_ta->launch(nullptr, nullptr) == RAD_E_INVAL) {
            /* Exercise real libbw.so bw_build_row_map validation directly on CPU:
             * 1. Overlapping output 2D row stride -> RAD_E_STRIDE.
             * 2. Overlapping 3D outer stride (n_outer==2) -> RAD_E_STRIDE.
             * 3. Non-contiguous rank-5 (n_outer==4 > 3) -> RAD_E_STRIDE.
             * 4. L > 1 aliasing y == x -> RAD_E_INVAL. */
            RadTensor bad2 = make_2d(hY_b.data(), RAD_BF16, R, N);
            bad2.stride[0] = N - 1;
            RadTensor bt1[] = { make_2d(hX.data(), RAD_BF16, R, N), make_1d(hT.data(), RAD_BF16, N), bad2 };
            RadArgs ba1 { bt1, 3, p, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && (bk_ta->launch(&ba1, nullptr) == RAD_E_STRIDE);

            RadTensor bad3 = make_3d(hY_b.data(), RAD_BF16, 2, 8, N);
            bad3.stride[0] = 4 * N; bad3.stride[1] = N; bad3.stride[2] = 1;
            RadTensor bt2[] = { make_2d(hX.data(), RAD_BF16, R, N), make_1d(hT.data(), RAD_BF16, N), bad3 };
            RadArgs ba2 { bt2, 3, p, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && (bk_ta->launch(&ba2, nullptr) == RAD_E_STRIDE);

            RadTensor nc5 = make_5d(hY_b.data());
            nc5.stride[0] = 2000; nc5.stride[1] = 800; nc5.stride[2] = 300; nc5.stride[3] = 20; nc5.stride[4] = 1;
            RadTensor bt3[] = { make_5d(hX.data()), make_1d(hT.data(), RAD_BF16, N), nc5 };
            RadArgs ba3 { bt3, 3, p, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && (bk_ta->launch(&ba3, nullptr) == RAD_E_STRIDE);

            RadParam p_l2[] = { P_I("M", R), P_I("n", N / 2), P_I("L", 2), P_S("dtype", "bf16") };
            RadTensor bt4[] = { make_2d(hY_b.data(), RAD_BF16, R, N / 2), make_1d(hT.data(), RAD_BF16, N),
                                make_2d(hY_b.data(), RAD_BF16, R, N) };
            RadArgs ba4 { bt4, 3, p_l2, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && (bk_ta->launch(&ba4, nullptr) == RAD_E_INVAL);
        }
        if (g_dry_run) {
            report("bw_table_add(rank5)[dry]", "table_add", ok, 0.0, 0.0);
        } else {
            DevBuf dX(hX.size() * 2), dT(hT.size() * 2), dY(hY_b.size() * 2);
            ok = ok && dX.upload(hX.data()) && dT.upload(hT.data()) && dY.ok;
            RadTensor bt[] = { make_5d(dX.ptr), make_1d(dT.ptr, RAD_BF16, N), make_5d(dY.ptr) };
            RadArgs ba { bt, 3, p, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_table_add", ba, s) && dY.download(hY_b.data());
            report("bw_table_add(rank5)", "table_add", ok && hY_r == hY_b,
                   (hY_r == hY_b) ? 0.0 : 1.0, 0.0);
        }
    }
}

/* ================================================================== 16. Wave B2A: Split-KV FlashDecoding, Tree & Dense Attention */

void test_wave_b2a_attn_splitkv(const LoadedPlugin& bw, const LoadedPlugin& ref, cudaStream_t s) {
    /* 16a. bw_attn_paged Split-KV FlashDecoding (kv_len=1024, fp8_e4m3, 2 decode seqs) */
    {
        const int64_t M = 2, nh = 8, nkvh = 2, gqa = nh / nkvh, hd = 128, bs = 16, mb = 72;
        const int64_t npages = 144;
        std::vector<uint16_t> hQ(M * nh * hd), hO_r(M * nh * hd, 0), hO_b(M * nh * hd, 0);
        std::vector<uint8_t> hKV(npages * nkvh * bs * 2 * hd);
        for (auto& v : hQ)  v = rad_f32_to_bf16(rand_f32(1.2f));
        for (auto& v : hKV) v = rad_f32_to_fp8e4m3(rand_f32(1.5f));
        std::vector<int32_t> hBT(M * mb, 0), hSeq = { 1024, 777 };
        for (int64_t i = 0; i < M * mb; ++i) hBT[i] = static_cast<int32_t>((i * 37 + 5) % npages);
        std::vector<float> hKd(M * nkvh, 0.4f), hVd(M * nkvh, 0.3f);
        RadParam p[] = { P_I("q_len", 1), P_I("head_dim", hd), P_I("gqa", gqa),
                         P_I("block_size", bs), P_I("causal", 1), P_I("window", 0),
                         P_S("q_dtype", "bf16"), P_S("kv_dtype", "fp8_e4m3") };
        RadTensor empty {};
        RadTensor kv_t = make_4d(hKV.data(), RAD_F8E4M3, npages, nkvh, bs, 2 * hd);
        RadTensor rt[] = { make_3d(hQ.data(), RAD_BF16, M, nh, hd), kv_t,
                           make_2d(hBT.data(), RAD_I32, M, mb), make_1d(hSeq.data(), RAD_I32, M),
                           make_2d(hKd.data(), RAD_F32, M, nkvh), make_2d(hVd.data(), RAD_F32, M, nkvh),
                           empty, make_3d(hO_r.data(), RAD_BF16, M, nh, hd) };
        RadArgs ra { rt, 8, p, 8, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "attn_paged", ra);
        const RadKernelInfo* kg = bw.find_kernel("bw_attn_paged");
        /* Verify declare-time (a->t == nullptr, a->n_t == 0) scratch sizing activates Split-KV! */
        RadParam dp[] = { P_I("q_len", 2048), P_I("head_dim", hd), P_I("gqa", gqa), P_I("n_head", nh),
                          P_I("block_size", bs), P_I("max_seqs", 4), P_I("max_ctx", 4096) };
        RadArgs decl_a { nullptr, 0, dp, 7, nullptr, 0, nullptr, 0, 1, -1, 0 };
        const size_t decl_sc  = (kg && kg->scratch) ? kg->scratch(&decl_a) : 0;
        const size_t sc_bytes = (kg && kg->scratch) ? kg->scratch(&ra) : 0;
        ok = ok && (kg && kg->scratch) && (g_dry_run || (decl_sc > 0 && sc_bytes > 0));
        if (g_dry_run) {
            report("bw_attn_paged(splitkv-1024-fp8)[dry]", "attn_paged", ok, 0.0, 0.0);
        } else {
            DevBuf dQ(hQ.size() * 2), dKV(hKV.size()), dBT(hBT.size() * 4), dSq(M * 4),
                   dKd(hKd.size() * 4), dVd(hVd.size() * 4), dO(hO_b.size() * 2), dSc(sc_bytes);
            ok = ok && dQ.upload(hQ.data()) && dKV.upload(hKV.data()) && dBT.upload(hBT.data())
                    && dSq.upload(hSeq.data()) && dKd.upload(hKd.data()) && dVd.upload(hVd.data())
                    && dO.ok && dSc.ok;
            RadTensor bt[] = { make_3d(dQ.ptr, RAD_BF16, M, nh, hd),
                               make_4d(dKV.ptr, RAD_F8E4M3, npages, nkvh, bs, 2 * hd),
                               make_2d(dBT.ptr, RAD_I32, M, mb), make_1d(dSq.ptr, RAD_I32, M),
                               make_2d(dKd.ptr, RAD_F32, M, nkvh), make_2d(dVd.ptr, RAD_F32, M, nkvh),
                               empty, make_3d(dO.ptr, RAD_BF16, M, nh, hd) };
            RadArgs ba { bt, 8, p, 8, dSc.ptr, static_cast<int64_t>(sc_bytes), nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_attn_paged", ba, s) && dO.download(hO_b.data());
            const double err = bf16_ulp_check(hO_r, hO_b, 2.0, 5e-4);
            report("bw_attn_paged(splitkv-1024-fp8)", "attn_paged", ok && err <= 1.0, err, 1.0);
        }
    }

    /* 16a2. bw_attn_paged RAD_PHASE_MIXED (cu_seqlens[0] > 0 + Split-KV): decode rows 0..1 MUST remain untouched! */
    {
        const int64_t M = 8, nh = 4, nkvh = 2, gqa = 2, hd = 64, bs = 16, mb = 40, npages = 64;
        std::vector<uint16_t> hQ(M * nh * hd), hKV(npages * nkvh * bs * 2 * hd);
        for (auto& v : hQ)  v = rad_f32_to_bf16(rand_f32(1.2f));
        for (auto& v : hKV) v = rad_f32_to_bf16(rand_f32(1.2f));
        const uint16_t kSent = rad_f32_to_bf16(7.75f);
        std::vector<uint16_t> hO_r(M * nh * hd, kSent), hO_b(M * nh * hd, kSent);
        std::vector<int32_t> hBT(1 * mb, 0), hSeq = { 560 }, hCu = { 2, 6 }; /* rows 0,1 decode; 2..5 prefill; 6..7 pad */
        for (int64_t i = 0; i < mb; ++i) hBT[i] = static_cast<int32_t>((i * 7 + 1) % npages);
        RadParam p[] = { P_I("q_len", 4), P_I("head_dim", hd), P_I("gqa", gqa),
                         P_I("block_size", bs), P_I("causal", 1), P_I("window", 0),
                         P_S("q_dtype", "bf16"), P_S("kv_dtype", "bf16") };
        RadTensor empty {};
        RadTensor kv_t = make_4d(hKV.data(), RAD_BF16, npages, nkvh, bs, 2 * hd);
        RadTensor rt[] = { make_3d(hQ.data(), RAD_BF16, M, nh, hd), kv_t,
                           make_2d(hBT.data(), RAD_I32, 1, mb), make_1d(hSeq.data(), RAD_I32, 1),
                           empty, empty, make_1d(hCu.data(), RAD_I32, 2),
                           make_3d(hO_r.data(), RAD_BF16, M, nh, hd) };
        RadArgs ra { rt, 8, p, 8, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "attn_paged", ra);
        const RadKernelInfo* kg = bw.find_kernel("bw_attn_paged");
        const size_t sc_bytes = (kg && kg->scratch) ? kg->scratch(&ra) : 0;
        if (g_dry_run) {
            report("bw_attn_paged(mixed-cu0>0+splitkv)[dry]", "attn_paged", ok, 0.0, 0.0);
        } else {
            DevBuf dQ(hQ.size() * 2), dKV(hKV.size() * 2), dBT(hBT.size() * 4), dSq(4),
                   dCu(8), dO(hO_b.size() * 2), dSc(sc_bytes > 0 ? sc_bytes : 1);
            ok = ok && dQ.upload(hQ.data()) && dKV.upload(hKV.data()) && dBT.upload(hBT.data())
                    && dSq.upload(hSeq.data()) && dCu.upload(hCu.data()) && dO.upload(hO_b.data()) && dSc.ok;
            RadTensor bt[] = { make_3d(dQ.ptr, RAD_BF16, M, nh, hd),
                               make_4d(dKV.ptr, RAD_BF16, npages, nkvh, bs, 2 * hd),
                               make_2d(dBT.ptr, RAD_I32, 1, mb), make_1d(dSq.ptr, RAD_I32, 1),
                               empty, empty, make_1d(dCu.ptr, RAD_I32, 2),
                               make_3d(dO.ptr, RAD_BF16, M, nh, hd) };
            RadArgs ba { bt, 8, p, 8, dSc.ptr, static_cast<int64_t>(sc_bytes), nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_attn_paged", ba, s) && dO.download(hO_b.data());
            bool preserved = true;
            for (int64_t r : { 0, 1, 6, 7 }) {
                for (int64_t c = 0; c < nh * hd; ++c) {
                    if (hO_b[r * nh * hd + c] != kSent) preserved = false;
                }
            }
            /* Compare ONLY active prefill rows [2, 6): libref overwrites out-of-cu rows while libbw preserves them. */
            std::vector<uint16_t> act_r(hO_r.begin() + 2 * nh * hd, hO_r.begin() + 6 * nh * hd);
            std::vector<uint16_t> act_b(hO_b.begin() + 2 * nh * hd, hO_b.begin() + 6 * nh * hd);
            const double err = bf16_ulp_check(act_r, act_b, 2.0, 5e-4);
            report("bw_attn_paged(mixed-cu0>0+splitkv)", "attn_paged", ok && preserved && err <= 1.0, preserved ? err : 99.0, 1.0);
        }
    }

    /* 16b. bw_attn_paged_tree: speculative tree mask + Split-KV (kv_len=540) */
    {
        const int64_t ns = 2, ql = 4, M = ns * ql, nh = 4, nkvh = 2, gqa = nh / nkvh, hd = 64, bs = 16, mb = 40, npages = 80;
        std::vector<uint16_t> hQ(M * nh * hd), hKV(npages * nkvh * bs * 2 * hd),
                              hO_r(M * nh * hd, 0), hO_b(M * nh * hd, 0);
        for (auto& v : hQ)  v = rad_f32_to_bf16(rand_f32(1.2f));
        for (auto& v : hKV) v = rad_f32_to_bf16(rand_f32(1.2f));
        std::vector<int32_t> hBT(ns * mb, 0), hSeq = { 540, 20 }, hCu = { 0, 4, 8 };
        std::vector<int32_t> hPar = { -1, 0, 0, 1,  -1, 0, 1, 1 };
        for (int64_t i = 0; i < ns * mb; ++i) hBT[i] = static_cast<int32_t>((i * 13 + 3) % npages);
        RadParam p[] = { P_I("q_len", ql), P_I("head_dim", hd), P_I("gqa", gqa),
                         P_I("block_size", bs), P_I("causal", 1), P_I("window", 0),
                         P_S("q_dtype", "bf16"), P_S("kv_dtype", "bf16"), P_I("max_seqs", ns) };
        RadTensor empty {};
        RadTensor kv_t = make_4d(hKV.data(), RAD_BF16, npages, nkvh, bs, 2 * hd);
        RadTensor rt[] = { make_3d(hQ.data(), RAD_BF16, M, nh, hd), kv_t,
                           make_2d(hBT.data(), RAD_I32, ns, mb), make_1d(hSeq.data(), RAD_I32, ns),
                           empty, empty, make_1d(hCu.data(), RAD_I32, ns + 1),
                           make_3d(hO_r.data(), RAD_BF16, M, nh, hd), make_1d(hPar.data(), RAD_I32, M) };
        RadArgs ra { rt, 9, p, 9, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "attn_paged_tree", ra);
        const RadKernelInfo* kg = bw.find_kernel("bw_attn_paged_tree");
        const size_t sc_bytes = (kg && kg->scratch) ? kg->scratch(&ra) : 0;
        if (g_dry_run) {
            report("bw_attn_paged_tree[dry]", "attn_paged_tree", ok, 0.0, 0.0);
        } else {
            DevBuf dQ(hQ.size() * 2), dKV(hKV.size() * 2), dBT(hBT.size() * 4), dSq(ns * 4),
                   dCu((ns + 1) * 4), dO(hO_b.size() * 2), dPar(M * 4), dSc(sc_bytes > 0 ? sc_bytes : 1);
            ok = ok && dQ.upload(hQ.data()) && dKV.upload(hKV.data()) && dBT.upload(hBT.data())
                    && dSq.upload(hSeq.data()) && dCu.upload(hCu.data()) && dPar.upload(hPar.data())
                    && dO.ok && dSc.ok;
            RadTensor bt[] = { make_3d(dQ.ptr, RAD_BF16, M, nh, hd),
                               make_4d(dKV.ptr, RAD_BF16, npages, nkvh, bs, 2 * hd),
                               make_2d(dBT.ptr, RAD_I32, ns, mb), make_1d(dSq.ptr, RAD_I32, ns),
                               empty, empty, make_1d(dCu.ptr, RAD_I32, ns + 1),
                               make_3d(dO.ptr, RAD_BF16, M, nh, hd), make_1d(dPar.ptr, RAD_I32, M) };
            RadArgs ba { bt, 9, p, 9, dSc.ptr, static_cast<int64_t>(sc_bytes), nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_attn_paged_tree", ba, s) && dO.download(hO_b.data());
            const double err = bf16_ulp_check(hO_r, hO_b, 2.0, 5e-3);
            report("bw_attn_paged_tree", "attn_paged_tree", ok && err <= 1.0, err, 1.0);
        }
    }

    /* 16c. bw_attn_dense: causal sliding-window varlen AND non-causal ViT (with window_right) */
    for (int vit = 0; vit <= 1; ++vit) {
        const int64_t M = vit ? 8 : 10, kvh = 2, gqa = vit ? 1 : 2, qh = kvh * gqa, hd = vit ? 64 : 128;
        std::vector<uint16_t> hQ(M * qh * hd), hK(M * kvh * hd), hV(M * kvh * hd),
                              hO_r(M * qh * hd, 0), hO_b(M * qh * hd, 0);
        for (auto& v : hQ) v = rad_f32_to_bf16(rand_f32(1.2f));
        for (auto& v : hK) v = rad_f32_to_bf16(rand_f32(1.2f));
        for (auto& v : hV) v = rad_f32_to_bf16(rand_f32(1.2f));
        std::vector<int32_t> hCu = vit ? std::vector<int32_t>{ 0, 5, 8 } : std::vector<int32_t>{ 0, 4, 10 };
        RadParam p[] = { P_I("M", M), P_I("head_dim", hd), P_I("gqa", gqa), P_I("causal", vit ? 0 : 1),
                         P_S("dtype", "bf16"), P_F("scale", 1.0 / std::sqrt(static_cast<double>(hd))),
                         P_I("window", 4), P_I("window_right", vit ? 2 : 0) };
        RadTensor rt[] = { make_3d(hQ.data(), RAD_BF16, M, qh, hd), make_3d(hK.data(), RAD_BF16, M, kvh, hd),
                           make_3d(hV.data(), RAD_BF16, M, kvh, hd), make_1d(hCu.data(), RAD_I32, 3),
                           make_3d(hO_r.data(), RAD_BF16, M, qh, hd) };
        RadArgs ra { rt, 5, p, 8, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "attn_dense", ra);
        const char* lbl = vit ? "bw_attn_dense(vit-noncausal)" : "bw_attn_dense(causal-window)";
        if (g_dry_run) {
            report(lbl, "attn_dense", ok, 0.0, 0.0);
        } else {
            DevBuf dQ(hQ.size() * 2), dK(hK.size() * 2), dV(hV.size() * 2), dCu(12), dO(hO_b.size() * 2);
            ok = ok && dQ.upload(hQ.data()) && dK.upload(hK.data()) && dV.upload(hV.data())
                    && dCu.upload(hCu.data()) && dO.ok;
            RadTensor bt[] = { make_3d(dQ.ptr, RAD_BF16, M, qh, hd), make_3d(dK.ptr, RAD_BF16, M, kvh, hd),
                               make_3d(dV.ptr, RAD_BF16, M, kvh, hd), make_1d(dCu.ptr, RAD_I32, 3),
                               make_3d(dO.ptr, RAD_BF16, M, qh, hd) };
            RadArgs ba { bt, 5, p, 8, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_attn_dense", ba, s) && dO.download(hO_b.data());
            const double err = bf16_ulp_check(hO_r, hO_b, 2.0, 5e-3);
            report(lbl, "attn_dense", ok && err <= 1.0, err, 1.0);
        }
    }
}

/* ================================================================== 17. Wave B2A: MLA & QSA Sparse-KV */

void test_wave_b2a_mla_qsa(const LoadedPlugin& bw, const LoadedPlugin& ref, cudaStream_t s) {
    /* 17a. bw_mla_project: absorb AND expand */
    for (int expand = 0; expand <= 1; ++expand) {
        const int64_t M = 4, H = 4, D = 16, L = 32, ws = 32, woff = expand ? 16 : 0;
        const int64_t in_d = expand ? L : D, out_d = expand ? D : L;
        std::vector<uint16_t> hX(M * H * in_d), hW(H * ws * L), hY_r(M * H * out_d, 0), hY_b(M * H * out_d, 0);
        for (auto& v : hX) v = rad_f32_to_bf16(rand_f32(1.5f));
        for (auto& v : hW) v = rad_f32_to_bf16(rand_f32(0.5f));
        RadParam p[] = { P_I("M", M), P_I("heads", H), P_I("head_dim", D), P_I("latent_dim", L),
                         P_S("mode", expand ? "expand" : "absorb"), P_S("dtype", "bf16"),
                         P_I("w_stride", ws), P_I("w_offset", woff) };
        RadTensor rt[] = { make_3d(hX.data(), RAD_BF16, M, H, in_d), make_2d(hW.data(), RAD_BF16, H * ws, L),
                           make_3d(hY_r.data(), RAD_BF16, M, H, out_d) };
        RadArgs ra { rt, 3, p, 8, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "mla_project", ra);
        const char* lbl = expand ? "bw_mla_project(expand)" : "bw_mla_project(absorb)";
        if (g_dry_run) { report(lbl, "mla_project", ok, 0.0, 0.0); }
        else {
            DevBuf dX(hX.size() * 2), dW(hW.size() * 2), dY(hY_b.size() * 2);
            ok = ok && dX.upload(hX.data()) && dW.upload(hW.data()) && dY.ok;
            RadTensor bt[] = { make_3d(dX.ptr, RAD_BF16, M, H, in_d), make_2d(dW.ptr, RAD_BF16, H * ws, L),
                               make_3d(dY.ptr, RAD_BF16, M, H, out_d) };
            const uint64_t mla_hits_before = bw.mla_lt_hits_fn ? bw.mla_lt_hits_fn() : 0;
            RadArgs ba { bt, 3, p, 8, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_mla_project", ba, s) && dY.download(hY_b.data());
            const uint64_t mla_hits_after = bw.mla_lt_hits_fn ? bw.mla_lt_hits_fn() : 0;
            const bool lt_used = (bw.mla_lt_hits_fn != nullptr) && (mla_hits_after > mla_hits_before);
            const double err = bf16_ulp_check(hY_r, hY_b, 2.0, 5e-3);
            report(lbl, "mla_project", ok && lt_used && err <= 1.0, lt_used ? err : 99.0, 1.0);
        }
    }

    /* 17b. bw_mla_attn: bf16 AND i8 (d=512 with half-scales + Split-KV FlashDecoding) */
    for (int i8 = 0; i8 <= 1; ++i8) {
        const int64_t M = 3, D = 512, H = 4, blk = 16, bs = 16, npages = 24;
        std::vector<uint16_t> hQ(M * H * D), hKV16(npages * 1 * bs * D), hO_r(M * H * D, 0), hO_b(M * H * D, 0);
        std::vector<int8_t> hKV8(npages * 1 * bs * (D + 4));
        for (auto& v : hQ)    v = rad_f32_to_bf16(rand_f32(1.0f));
        for (auto& v : hKV16) v = rad_f32_to_bf16(rand_f32(1.0f));
        for (int64_t row = 0; row < npages * bs; ++row) {
            int8_t* rp = hKV8.data() + row * (D + 4);
            for (int64_t d = 0; d < D; ++d) rp[d] = static_cast<int8_t>(static_cast<int>(rand_f32(90.0f)));
            const uint16_t s0 = rad_f32_to_f16(0.01f + std::fabs(rand_f32(0.02f)));
            const uint16_t s1 = rad_f32_to_f16(0.01f + std::fabs(rand_f32(0.02f)));
            std::memcpy(rp + D, &s0, 2);
            std::memcpy(rp + D + 2, &s1, 2);
        }
        std::vector<int32_t> hBT(M * blk);
        for (int64_t i = 0; i < M * blk; ++i) hBT[i] = static_cast<int32_t>((i * 7 + 3) % npages);
        std::vector<int32_t> hLen = { 210, 145, 250 };
        RadParam p[] = { P_I("M", M), P_I("latent_dim", D), P_I("heads", H), P_I("blocks", blk),
                         P_I("block_size", bs), P_F("scale", 1.0 / std::sqrt(static_cast<double>(D))),
                         P_S("dtype", "bf16"), P_S("kv_dtype", i8 ? "i8" : "bf16") };
        RadTensor rt[] = { make_3d(hQ.data(), RAD_BF16, M, H, D),
                           i8 ? make_4d(hKV8.data(), RAD_I8, npages, 1, bs, D + 4)
                              : make_4d(hKV16.data(), RAD_BF16, npages, 1, bs, D),
                           make_2d(hBT.data(), RAD_I32, M, blk), make_1d(hLen.data(), RAD_I32, M),
                           make_3d(hO_r.data(), RAD_BF16, M, H, D) };
        RadArgs ra { rt, 5, p, 8, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "mla_attn", ra);
        const RadKernelInfo* kg = bw.find_kernel("bw_mla_attn");
        const size_t sc_bytes = (kg && kg->scratch) ? static_cast<size_t>(kg->scratch(&ra)) : 0;
        const char* lbl = i8 ? "bw_mla_attn(i8+d512+splitkv)" : "bw_mla_attn(bf16+d512+splitkv)";
        if (g_dry_run) { report(lbl, "mla_attn", ok, 0.0, 0.0); }
        else {
            DevBuf dQ(hQ.size() * 2), dKV(i8 ? hKV8.size() : hKV16.size() * 2), dBT(hBT.size() * 4),
                   dL(M * 4), dO(hO_b.size() * 2), dSc(sc_bytes > 0 ? sc_bytes : 1);
            ok = ok && dQ.upload(hQ.data()) && (i8 ? dKV.upload(hKV8.data()) : dKV.upload(hKV16.data()))
                    && dBT.upload(hBT.data()) && dL.upload(hLen.data()) && dO.ok && dSc.ok;
            RadTensor bt[] = { make_3d(dQ.ptr, RAD_BF16, M, H, D),
                               make_4d(dKV.ptr, i8 ? RAD_I8 : RAD_BF16, npages, 1, bs, i8 ? (D + 4) : D),
                               make_2d(dBT.ptr, RAD_I32, M, blk), make_1d(dL.ptr, RAD_I32, M),
                               make_3d(dO.ptr, RAD_BF16, M, H, D) };
            RadArgs ba { bt, 5, p, 8, dSc.ptr, static_cast<int64_t>(sc_bytes), nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_mla_attn", ba, s) && dO.download(hO_b.data());
            const double err = bf16_ulp_check(hO_r, hO_b, 2.0, 5e-3);
            report(lbl, "mla_attn", ok && err <= 1.0, err, 1.0);
        }
    }

    /* 17c. bw_mla_attn_sparse: fp8_e4m3 + q_rope + sinks + Split-KV FlashDecoding */
    {
        const int64_t M = 3, H = 4, L = 128, R = 32, bs = 16, npages = 16, kmax = 160;
        std::vector<uint16_t> hQ(M * H * L), hQR(M * H * R), hO_r(M * H * L, 0), hO_b(M * H * L, 0);
        std::vector<uint8_t> hKV(npages * 1 * bs * (L + R));
        std::vector<float> hSinks(H);
        for (auto& v : hQ)     v = rad_f32_to_bf16(rand_f32(1.0f));
        for (auto& v : hQR)    v = rad_f32_to_bf16(rand_f32(1.0f));
        for (auto& v : hKV)    v = rad_f32_to_fp8e4m3(rand_f32(1.5f));
        for (auto& v : hSinks) v = rand_f32(1.0f);
        std::vector<int32_t> hSlots(M * kmax), hLen = { 145, 5, 158 };
        for (int64_t i = 0; i < M * kmax; ++i) hSlots[i] = static_cast<int32_t>((i * 11 + 3) % (npages * bs));
        RadParam p[] = { P_I("M", M), P_I("heads", H), P_I("latent_dim", L), P_I("rope_dim", R),
                         P_I("block_size", bs), P_F("scale", 1.0 / std::sqrt(static_cast<double>(L + R))),
                         P_S("dtype", "bf16"), P_S("kv_dtype", "fp8_e4m3") };
        RadTensor rt[] = { make_3d(hQ.data(), RAD_BF16, M, H, L), make_3d(hQR.data(), RAD_BF16, M, H, R),
                           make_4d(hKV.data(), RAD_F8E4M3, npages, 1, bs, L + R),
                           make_2d(hSlots.data(), RAD_I32, M, kmax), make_1d(hLen.data(), RAD_I32, M),
                           make_1d(hSinks.data(), RAD_F32, H), make_3d(hO_r.data(), RAD_BF16, M, H, L) };
        RadArgs ra { rt, 7, p, 8, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "mla_attn_sparse", ra);
        const RadKernelInfo* kg = bw.find_kernel("bw_mla_attn_sparse");
        const size_t sc_bytes = (kg && kg->scratch) ? static_cast<size_t>(kg->scratch(&ra)) : 0;
        if (g_dry_run) { report("bw_mla_attn_sparse(splitkv)[dry]", "mla_attn_sparse", ok, 0.0, 0.0); }
        else {
            DevBuf dQ(hQ.size() * 2), dQR(hQR.size() * 2), dKV(hKV.size()), dSl(hSlots.size() * 4),
                   dL(M * 4), dSk(H * 4), dO(hO_b.size() * 2), dSc(sc_bytes > 0 ? sc_bytes : 1);
            ok = ok && dQ.upload(hQ.data()) && dQR.upload(hQR.data()) && dKV.upload(hKV.data())
                    && dSl.upload(hSlots.data()) && dL.upload(hLen.data()) && dSk.upload(hSinks.data()) && dO.ok && dSc.ok;
            RadTensor bt[] = { make_3d(dQ.ptr, RAD_BF16, M, H, L), make_3d(dQR.ptr, RAD_BF16, M, H, R),
                               make_4d(dKV.ptr, RAD_F8E4M3, npages, 1, bs, L + R),
                               make_2d(dSl.ptr, RAD_I32, M, kmax), make_1d(dL.ptr, RAD_I32, M),
                               make_1d(dSk.ptr, RAD_F32, H), make_3d(dO.ptr, RAD_BF16, M, H, L) };
            RadArgs ba { bt, 7, p, 8, dSc.ptr, static_cast<int64_t>(sc_bytes), nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_mla_attn_sparse", ba, s) && dO.download(hO_b.data());
            const double err = bf16_ulp_check(hO_r, hO_b, 2.0, 5e-3);
            report("bw_mla_attn_sparse(splitkv)", "mla_attn_sparse", ok && err <= 1.0, err, 1.0);
        }
    }

    /* 17d. bw_qsa_block_key: paged + YaRN + wadd + realistic long-context positions (65536..131072) */
    {
        const int64_t M = 4, N = 32, ratio = 4, rot = 16, npages = 6;
        std::vector<uint16_t> hK(M * ratio * N), hW(N), hO_r(npages * N, 0), hO_b(npages * N, 0);
        for (auto& v : hK) v = rad_f32_to_bf16(rand_f32(1.5f));
        for (auto& v : hW) v = rad_f32_to_bf16(rand_f32(0.5f));
        std::vector<int32_t> hPg = { 5, 1, 3, 2 }, hPos = { 65536, 65540, 100000, 131072 };
        RadParam p[] = { P_I("M", M), P_I("n", N), P_I("ratio", ratio), P_I("rotary_dim", rot),
                         P_I("pos0", 8), P_I("block_size", ratio), P_F("eps", 1e-6), P_F("theta", 10000.0),
                         P_F("scale", 1.0), P_F("wadd", 1.0), P_S("dtype", "bf16"), P_S("mode", "neox"),
                         P_F("yarn_factor", 2.0), P_F("yarn_low", 1.0), P_F("yarn_high", 32.0), P_F("yarn_magnitude", 1.0) };
        RadTensor rt[] = { make_2d(hK.data(), RAD_BF16, M * ratio, N), make_1d(hW.data(), RAD_BF16, N),
                           make_1d(hPg.data(), RAD_I32, M), make_1d(hPos.data(), RAD_I32, M),
                           make_2d(hO_r.data(), RAD_BF16, npages, N) };
        RadArgs ra { rt, 5, p, 16, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "qsa_block_key", ra);
        if (g_dry_run) { report("bw_qsa_block_key[dry]", "qsa_block_key", ok, 0.0, 0.0); }
        else {
            DevBuf dK(hK.size() * 2), dW(N * 2), dPg(M * 4), dPs(M * 4), dO(hO_b.size() * 2);
            ok = ok && dK.upload(hK.data()) && dW.upload(hW.data()) && dPg.upload(hPg.data())
                    && dPs.upload(hPos.data()) && dO.upload(hO_b.data());
            RadTensor bt[] = { make_2d(dK.ptr, RAD_BF16, M * ratio, N), make_1d(dW.ptr, RAD_BF16, N),
                               make_1d(dPg.ptr, RAD_I32, M), make_1d(dPs.ptr, RAD_I32, M),
                               make_2d(dO.ptr, RAD_BF16, npages, N) };
            RadArgs ba { bt, 5, p, 16, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_qsa_block_key", ba, s) && dO.download(hO_b.data());
            const double err = bf16_ulp_check(hO_r, hO_b, 2.0, 5e-4);
            report("bw_qsa_block_key", "qsa_block_key", ok && err <= 1.0, err, 1.0);
        }
    }

    /* 17e. bw_qsa_score */
    {
        const int64_t M = 5, N = 16, H = 4, nb = 6, seqs = 2;
        std::vector<uint16_t> hQ(M * H * N), hBK(nb * N);
        for (auto& v : hQ)  v = rad_f32_to_bf16(rand_f32(1.5f));
        for (auto& v : hBK) v = rad_f32_to_bf16(rand_f32(1.5f));
        std::vector<int32_t> hBT = { 0, 2, 4, 1, 3, 5,  5, 3, 1, 4, 2, 0 };
        std::vector<int32_t> hCu = { 0, 2, 5 }, hNc = { 4, 5 };
        std::vector<float> hSc_r(M * nb, 0.0f), hSc_b(M * nb, 0.0f);
        RadParam p[] = { P_I("M", M), P_I("n", N), P_I("heads", H), P_I("blocks", nb),
                         P_I("seqs", seqs), P_S("dtype", "bf16") };
        RadTensor rt[] = { make_2d(hQ.data(), RAD_BF16, M, H * N), make_2d(hBK.data(), RAD_BF16, nb, N),
                           make_2d(hBT.data(), RAD_I32, seqs, nb), make_1d(hCu.data(), RAD_I32, seqs + 1),
                           make_1d(hNc.data(), RAD_I32, seqs), make_2d(hSc_r.data(), RAD_F32, M, nb) };
        RadArgs ra { rt, 6, p, 6, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "qsa_score", ra);
        if (g_dry_run) { report("bw_qsa_score[dry]", "qsa_score", ok, 0.0, 0.0); }
        else {
            DevBuf dQ(hQ.size() * 2), dBK(hBK.size() * 2), dBT(hBT.size() * 4),
                   dCu((seqs + 1) * 4), dNc(seqs * 4), dSc(hSc_b.size() * 4);
            ok = ok && dQ.upload(hQ.data()) && dBK.upload(hBK.data()) && dBT.upload(hBT.data())
                    && dCu.upload(hCu.data()) && dNc.upload(hNc.data()) && dSc.upload(hSc_b.data());
            RadTensor bt[] = { make_2d(dQ.ptr, RAD_BF16, M, H * N), make_2d(dBK.ptr, RAD_BF16, nb, N),
                               make_2d(dBT.ptr, RAD_I32, seqs, nb), make_1d(dCu.ptr, RAD_I32, seqs + 1),
                               make_1d(dNc.ptr, RAD_I32, seqs), make_2d(dSc.ptr, RAD_F32, M, nb) };
            RadArgs ba { bt, 6, p, 6, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_qsa_score", ba, s) && dSc.download(hSc_b.data());
            const double err = f32_rel_check(hSc_r, hSc_b, 2e-3, 1e-4);
            report("bw_qsa_score", "qsa_score", ok && err <= 1.0, err, 1.0);
        }
    }

    /* 17f. bw_qsa_select: multi-warp nb=128 + signed=0 & signed=1 + ties + dead pages + NaN/-inf + live<=topk */
    for (int sgn = 0; sgn <= 1; ++sgn) {
        const int64_t M = 5, nb = 128, topk = 8, ratio = 4, seqs = 2;
        std::vector<float> hSc(M * nb);
        for (int64_t m = 0; m < M; ++m) {
            for (int64_t b = 0; b < nb; ++b) {
                hSc[m * nb + b] = std::floor(rand_f32(4.0f) * 2.0f) * 0.5f;
            }
            /* Inject NaN and -inf edge cases across multiple warps */
            hSc[m * nb + 7]  = -std::numeric_limits<float>::infinity();
            hSc[m * nb + 73] = std::numeric_limits<float>::quiet_NaN();
        }
        std::vector<int32_t> hBT(seqs * nb);
        for (int64_t i = 0; i < seqs * nb; ++i) hBT[i] = static_cast<int32_t>(100 + i);
        hBT[0 * nb + 5]  = -1;  /* dead page */
        hBT[1 * nb + 65] = -1;  /* dead page in warp 2 */
        /* Seq 0: nc=5 (<= topk branch!); Seq 1: nc=110 (> topk across 4 warps!) */
        std::vector<int32_t> hNc = { 5, 110 }, hPos = { 21, 22, 441, 442, 443 }, hCu = { 0, 2, 5 };
        std::vector<int32_t> hSel_r(M * (topk + 1), -2), hSel_b(M * (topk + 1), -2),
                             hNsel_r(M, 0), hNsel_b(M, 0), hSu_r(M, 0), hSu_b(M, 0);
        RadParam p[] = { P_I("M", M), P_I("blocks", nb), P_I("topk", topk), P_I("ratio", ratio),
                         P_I("seqs", seqs), P_I("signed", sgn) };
        RadTensor rt[] = { make_2d(hSc.data(), RAD_F32, M, nb), make_2d(hBT.data(), RAD_I32, seqs, nb),
                           make_1d(hNc.data(), RAD_I32, seqs), make_1d(hPos.data(), RAD_I32, M),
                           make_1d(hCu.data(), RAD_I32, seqs + 1), make_2d(hSel_r.data(), RAD_I32, M, topk + 1),
                           make_1d(hNsel_r.data(), RAD_I32, M), make_1d(hSu_r.data(), RAD_I32, M) };
        RadArgs ra { rt, 8, p, 6, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "qsa_select", ra);
        const char* lbl = sgn ? "bw_qsa_select(nb128-signed)" : "bw_qsa_select(nb128-unsigned)";
        if (g_dry_run) { report(lbl, "qsa_select", ok, 0.0, 0.0); }
        else {
            DevBuf dSc(hSc.size() * 4), dBT(hBT.size() * 4), dNc(seqs * 4), dPs(M * 4), dCu((seqs + 1) * 4),
                   dSl(hSel_b.size() * 4), dNs(M * 4), dSu(M * 4);
            ok = ok && dSc.upload(hSc.data()) && dBT.upload(hBT.data()) && dNc.upload(hNc.data())
                    && dPs.upload(hPos.data()) && dCu.upload(hCu.data()) && dSl.ok && dNs.ok && dSu.ok;
            RadTensor bt[] = { make_2d(dSc.ptr, RAD_F32, M, nb), make_2d(dBT.ptr, RAD_I32, seqs, nb),
                               make_1d(dNc.ptr, RAD_I32, seqs), make_1d(dPs.ptr, RAD_I32, M),
                               make_1d(dCu.ptr, RAD_I32, seqs + 1), make_2d(dSl.ptr, RAD_I32, M, topk + 1),
                               make_1d(dNs.ptr, RAD_I32, M), make_1d(dSu.ptr, RAD_I32, M) };
            RadArgs ba { bt, 8, p, 6, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_qsa_select", ba, s) && dSl.download(hSel_b.data())
                    && dNs.download(hNsel_b.data()) && dSu.download(hSu_b.data());
            const bool eq = (hSel_r == hSel_b) && (hNsel_r == hNsel_b) && (hSu_r == hSu_b);
            report(lbl, "qsa_select", ok && eq, eq ? 0.0 : 1.0, 0.0);
        }
    }

    /* 17g. bw_qsa_tail_store */
    {
        const int64_t M = 6, N = 16, ratio = 4, ring = 8, seqs = 2;
        std::vector<uint16_t> hK(M * N), hSt0(seqs * 1 * ring * N);
        for (auto& v : hK)   v = rad_f32_to_bf16(rand_f32(1.5f));
        for (auto& v : hSt0) v = rad_f32_to_bf16(rand_f32(1.0f));
        std::vector<int32_t> hPos = { 2, 3, 4,  5, 6, 7 }, hCu = { 0, 3, 6 }, hSidx = { 1, 0 };
        std::vector<uint16_t> hSt_r = hSt0, hSt_b = hSt0;
        RadParam p[] = { P_I("M", M), P_I("n", N), P_I("ratio", ratio), P_I("ring", ring),
                         P_I("seqs", seqs), P_S("dtype", "bf16") };
        RadTensor rt[] = { make_2d(hK.data(), RAD_BF16, M, N), make_1d(hPos.data(), RAD_I32, M),
                           make_1d(hCu.data(), RAD_I32, seqs + 1), make_4d(hSt_r.data(), RAD_BF16, seqs, 1, ring, N),
                           make_1d(hSidx.data(), RAD_I32, seqs) };
        RadArgs ra { rt, 5, p, 6, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "qsa_tail_store", ra);
        if (g_dry_run) { report("bw_qsa_tail_store[dry]", "qsa_tail_store", ok, 0.0, 0.0); }
        else {
            DevBuf dK(hK.size() * 2), dPs(M * 4), dCu((seqs + 1) * 4), dSt(hSt_b.size() * 2), dSi(seqs * 4);
            ok = ok && dK.upload(hK.data()) && dPs.upload(hPos.data()) && dCu.upload(hCu.data())
                    && dSt.upload(hSt_b.data()) && dSi.upload(hSidx.data());
            RadTensor bt[] = { make_2d(dK.ptr, RAD_BF16, M, N), make_1d(dPs.ptr, RAD_I32, M),
                               make_1d(dCu.ptr, RAD_I32, seqs + 1), make_4d(dSt.ptr, RAD_BF16, seqs, 1, ring, N),
                               make_1d(dSi.ptr, RAD_I32, seqs) };
            RadArgs ba { bt, 5, p, 6, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_qsa_tail_store", ba, s) && dSt.download(hSt_b.data());
            const bool eq = (hSt_r == hSt_b);
            report("bw_qsa_tail_store", "qsa_tail_store", ok && eq, eq ? 0.0 : 1.0, 0.0);
        }
    }

    /* 17h. bw_qsa_work: multi-seq with rope(3, M) */
    {
        const int64_t M = 6, N = 16, ratio = 4, ring = 8, seqs = 2, work = 4, mb = 6;
        std::vector<uint16_t> hK(M * N), hSt(seqs * 1 * ring * N);
        for (auto& v : hK)  v = rad_f32_to_bf16(rand_f32(1.5f));
        for (auto& v : hSt) v = rad_f32_to_bf16(rand_f32(1.0f));
        std::vector<int32_t> hPos = { 2, 3, 4,  6, 7, 8 }, hCu = { 0, 3, 6 }, hSidx = { 1, 0 };
        std::vector<int32_t> hBT(seqs * mb);
        for (int64_t i = 0; i < seqs * mb; ++i) hBT[i] = static_cast<int32_t>(10 + i);
        std::vector<int32_t> hRope(3 * M);
        for (int64_t m = 0; m < M; ++m) { hRope[0 * M + m] = hPos[m]; hRope[1 * M + m] = hPos[m] + 1; hRope[2 * M + m] = hPos[m] + 2; }
        std::vector<uint16_t> hStg_r(work * ratio * N, 0), hStg_b(work * ratio * N, 0);
        std::vector<int32_t> hPg_r(work, -1), hPg_b(work, -1), hBp_r(work * 3, -1), hBp_b(work * 3, -1),
                             hNc_r(seqs, 0), hNc_b(seqs, 0);
        RadParam p[] = { P_I("M", M), P_I("n", N), P_I("ratio", ratio), P_I("ring", ring),
                         P_I("seqs", seqs), P_I("work", work), P_S("dtype", "bf16") };
        RadTensor rt[] = { make_2d(hK.data(), RAD_BF16, M, N), make_1d(hPos.data(), RAD_I32, M),
                           make_1d(hCu.data(), RAD_I32, seqs + 1), make_4d(hSt.data(), RAD_BF16, seqs, 1, ring, N),
                           make_1d(hSidx.data(), RAD_I32, seqs), make_2d(hBT.data(), RAD_I32, seqs, mb),
                           make_2d(hRope.data(), RAD_I32, 3, M), make_2d(hStg_r.data(), RAD_BF16, work * ratio, N),
                           make_1d(hPg_r.data(), RAD_I32, work), make_2d(hBp_r.data(), RAD_I32, work, 3),
                           make_1d(hNc_r.data(), RAD_I32, seqs) };
        RadArgs ra { rt, 11, p, 7, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "qsa_work", ra);
        if (g_dry_run) { report("bw_qsa_work[dry]", "qsa_work", ok, 0.0, 0.0); }
        else {
            DevBuf dK(hK.size() * 2), dPs(M * 4), dCu((seqs + 1) * 4), dSt(hSt.size() * 2), dSi(seqs * 4),
                   dBT(hBT.size() * 4), dRp(hRope.size() * 4), dStg(hStg_b.size() * 2),
                   dPg(work * 4), dBp(hBp_b.size() * 4), dNc(seqs * 4);
            ok = ok && dK.upload(hK.data()) && dPs.upload(hPos.data()) && dCu.upload(hCu.data())
                    && dSt.upload(hSt.data()) && dSi.upload(hSidx.data()) && dBT.upload(hBT.data())
                    && dRp.upload(hRope.data()) && dStg.upload(hStg_b.data())
                    && dPg.upload(hPg_b.data()) && dBp.upload(hBp_b.data()) && dNc.ok;
            RadTensor bt[] = { make_2d(dK.ptr, RAD_BF16, M, N), make_1d(dPs.ptr, RAD_I32, M),
                               make_1d(dCu.ptr, RAD_I32, seqs + 1), make_4d(dSt.ptr, RAD_BF16, seqs, 1, ring, N),
                               make_1d(dSi.ptr, RAD_I32, seqs), make_2d(dBT.ptr, RAD_I32, seqs, mb),
                               make_2d(dRp.ptr, RAD_I32, 3, M), make_2d(dStg.ptr, RAD_BF16, work * ratio, N),
                               make_1d(dPg.ptr, RAD_I32, work), make_2d(dBp.ptr, RAD_I32, work, 3),
                               make_1d(dNc.ptr, RAD_I32, seqs) };
            RadArgs ba { bt, 11, p, 7, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_qsa_work", ba, s) && dStg.download(hStg_b.data())
                    && dPg.download(hPg_b.data()) && dBp.download(hBp_b.data()) && dNc.download(hNc_b.data());
            const bool eq = (hStg_r == hStg_b) && (hPg_r == hPg_b) && (hBp_r == hBp_b) && (hNc_r == hNc_b);
            report("bw_qsa_work", "qsa_work", ok && eq, eq ? 0.0 : 1.0, 0.0);
        }
    }
}

/* ================================================================== 18. Live CUDA Driver VMM Smoke Test */

void test_cuda_vmm_live(cudaStream_t s) {
    if (g_dry_run) {
        report("cuda_driver_vmm_live[dry]", nullptr, true, 0.0, 0.0);
        return;
    }
#if defined(RAD_HAVE_CUDA) && RAD_HAVE_CUDA
    void* lib = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!lib) lib = dlopen("libcuda.so", RTLD_LAZY | RTLD_LOCAL);
    bool ok = (lib != nullptr);
    auto fn_init    = lib ? reinterpret_cast<CUresult(*)(unsigned int)>(dlsym(lib, "cuInit")) : nullptr;
    auto fn_dget    = lib ? reinterpret_cast<CUresult(*)(CUdevice*, int)>(dlsym(lib, "cuDeviceGet")) : nullptr;
    auto fn_dattr   = lib ? reinterpret_cast<CUresult(*)(int*, CUdevice_attribute, CUdevice)>(dlsym(lib, "cuDeviceGetAttribute")) : nullptr;
    auto fn_gran    = lib ? reinterpret_cast<CUresult(*)(size_t*, const CUmemAllocationProp*, CUmemAllocationGranularity_flags)>(dlsym(lib, "cuMemGetAllocationGranularity")) : nullptr;
    auto fn_res     = lib ? reinterpret_cast<CUresult(*)(CUdeviceptr*, size_t, size_t, CUdeviceptr, unsigned long long)>(dlsym(lib, "cuMemAddressReserve")) : nullptr;
    auto fn_free    = lib ? reinterpret_cast<CUresult(*)(CUdeviceptr, size_t)>(dlsym(lib, "cuMemAddressFree")) : nullptr;
    auto fn_create  = lib ? reinterpret_cast<CUresult(*)(CUmemGenericAllocationHandle*, size_t, const CUmemAllocationProp*, unsigned long long)>(dlsym(lib, "cuMemCreate")) : nullptr;
    auto fn_map     = lib ? reinterpret_cast<CUresult(*)(CUdeviceptr, size_t, size_t, CUmemGenericAllocationHandle, unsigned long long)>(dlsym(lib, "cuMemMap")) : nullptr;
    auto fn_unmap   = lib ? reinterpret_cast<CUresult(*)(CUdeviceptr, size_t)>(dlsym(lib, "cuMemUnmap")) : nullptr;
    auto fn_rel     = lib ? reinterpret_cast<CUresult(*)(CUmemGenericAllocationHandle)>(dlsym(lib, "cuMemRelease")) : nullptr;
    auto fn_acc     = lib ? reinterpret_cast<CUresult(*)(CUdeviceptr, size_t, const CUmemAccessDesc*, size_t)>(dlsym(lib, "cuMemSetAccess")) : nullptr;
    ok = ok && fn_init && fn_dget && fn_dattr && fn_gran && fn_res && fn_free
            && fn_create && fn_map && fn_unmap && fn_rel && fn_acc;
    if (ok) {
        int dev = 0;
        CUdevice cdev = 0;
        int vmm_ok = 0;
        ok = (cudaGetDevice(&dev) == cudaSuccess) && (fn_init(0) == CUDA_SUCCESS)
          && (fn_dget(&cdev, dev) == CUDA_SUCCESS)
          && (fn_dattr(&vmm_ok, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, cdev) == CUDA_SUCCESS)
          && (vmm_ok != 0);
        CUmemAllocationProp prop {};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = dev;
        size_t gran = 0;
        ok = ok && (fn_gran(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) == CUDA_SUCCESS) && (gran > 0);
        if (ok) {
            CUdeviceptr base = 0;
            const size_t total = gran * 2;
            ok = (fn_res(&base, total, gran, 0, 0) == CUDA_SUCCESS) && (base != 0);
            if (ok) {
                CUmemGenericAllocationHandle h0 = 0, h1 = 0;
                const bool m0 = (fn_create(&h0, gran, &prop, 0) == CUDA_SUCCESS)
                             && (fn_map(base, gran, 0, h0, 0) == CUDA_SUCCESS);
                const bool m1 = m0 && (fn_create(&h1, gran, &prop, 0) == CUDA_SUCCESS)
                             && (fn_map(base + gran, gran, 0, h1, 0) == CUDA_SUCCESS);
                CUmemAccessDesc acc {};
                acc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                acc.location.id   = dev;
                acc.flags         = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                ok = m1 && (fn_acc(base, total, &acc, 1) == CUDA_SUCCESS);
                if (ok) {
                    /* H2D -> D2H round-trip across granule 0, granule 1, AND straddling the boundary verifies RW continuity. */
                    std::vector<uint32_t> h_in(1024), h_out0(1024, 0u), h_out1(1024, 0u), h_outs(1024, 0u);
                    for (size_t i = 0; i < h_in.size(); ++i) h_in[i] = 0xA5000000u ^ static_cast<uint32_t>(i * 2654435761u);
                    void* ptr_g0  = reinterpret_cast<void*>(static_cast<uintptr_t>(base));
                    void* ptr_g1  = reinterpret_cast<void*>(static_cast<uintptr_t>(base + gran));
                    void* ptr_str = reinterpret_cast<void*>(static_cast<uintptr_t>(base + gran - 2048));
                    ok = (cudaMemcpyAsync(ptr_g0,  h_in.data(), h_in.size() * 4, cudaMemcpyHostToDevice, s) == cudaSuccess)
                      && (cudaMemcpyAsync(ptr_g1,  h_in.data(), h_in.size() * 4, cudaMemcpyHostToDevice, s) == cudaSuccess)
                      && (cudaMemcpyAsync(h_out0.data(), ptr_g0, h_out0.size() * 4, cudaMemcpyDeviceToHost, s) == cudaSuccess)
                      && (cudaMemcpyAsync(h_out1.data(), ptr_g1, h_out1.size() * 4, cudaMemcpyDeviceToHost, s) == cudaSuccess)
                      && (cudaMemcpyAsync(ptr_str, h_in.data(), h_in.size() * 4, cudaMemcpyHostToDevice, s) == cudaSuccess)
                      && (cudaMemcpyAsync(h_outs.data(), ptr_str, h_outs.size() * 4, cudaMemcpyDeviceToHost, s) == cudaSuccess)
                      && (cudaStreamSynchronize(s) == cudaSuccess)
                      && (h_in == h_out0) && (h_in == h_out1) && (h_in == h_outs);
                }
                /* Single coalesced cuMemUnmap across both adjacent mappings. */
                if (m1) ok = (fn_unmap(base, total) == CUDA_SUCCESS) && ok;
                else if (m0) (void)fn_unmap(base, gran);
                if (h1) (void)fn_rel(h1);
                if (h0) (void)fn_rel(h0);
                ok = (fn_free(base, total) == CUDA_SUCCESS) && ok;
            }
        }
    }
    if (lib) dlclose(lib);
    report("cuda_driver_vmm_live", nullptr, ok, ok ? 0.0 : 1.0, 0.0);
#else
    (void)s;
    report("cuda_driver_vmm_live", nullptr, false, 1.0, 0.0);
#endif
}

/* ================================================================== 19. Wave B2B: DeepSeek-V4.1 Sparse-KV / Indexer / Engram, Sinks, Markov, PairArgmax, PlaneEmbed */

void test_wave_b2b_ops(const LoadedPlugin& bw, const LoadedPlugin& ref, cudaStream_t s) {
    /* 19a. bw_attn_paged_sink: GQA=4 + Split-KV FlashDecoding + per-head sinks */
    {
        const int64_t ns = 2, ql = 1, M = ns * ql, nh = 8, nkvh = 2, gqa = 4, hd = 64, bs = 16, mb = 40, npages = 80;
        std::vector<uint16_t> hQ(M * nh * hd), hKV(npages * nkvh * bs * 2 * hd), hO_r(M * nh * hd, 0), hO_b(M * nh * hd, 0);
        std::vector<float> hSinks(nh);
        for (auto& v : hQ)     v = rad_f32_to_bf16(rand_f32(1.2f));
        for (auto& v : hKV)    v = rad_f32_to_bf16(rand_f32(1.2f));
        for (auto& v : hSinks) v = rand_f32(2.0f);
        std::vector<int32_t> hBT(ns * mb), hSeq = { 600, 128 };
        for (int64_t i = 0; i < ns * mb; ++i) hBT[i] = static_cast<int32_t>((i * 11 + 5) % npages);
        RadParam p[] = { P_I("q_len", ql), P_I("head_dim", hd), P_I("gqa", gqa), P_I("block_size", bs),
                         P_I("causal", 1), P_I("window", 0), P_S("q_dtype", "bf16"), P_S("kv_dtype", "bf16") };
        RadTensor empty {};
        RadTensor rt[] = { make_3d(hQ.data(), RAD_BF16, M, nh, hd),
                           make_4d(hKV.data(), RAD_BF16, npages, nkvh, bs, 2 * hd),
                           make_2d(hBT.data(), RAD_I32, ns, mb), make_1d(hSeq.data(), RAD_I32, ns),
                           empty, empty, empty, make_1d(hSinks.data(), RAD_F32, nh),
                           make_3d(hO_r.data(), RAD_BF16, M, nh, hd) };
        RadArgs ra { rt, 9, p, 8, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "attn_paged_sink", ra);
        const RadKernelInfo* kg = bw.find_kernel("bw_attn_paged_sink");
        const size_t sc_bytes = (kg && kg->scratch) ? static_cast<size_t>(kg->scratch(&ra)) : 0;
        if (g_dry_run) { report("bw_attn_paged_sink[dry]", "attn_paged_sink", ok, 0.0, 0.0); }
        else {
            DevBuf dQ(hQ.size() * 2), dKV(hKV.size() * 2), dBT(hBT.size() * 4), dSq(ns * 4),
                   dSk(nh * 4), dO(hO_b.size() * 2), dSc(sc_bytes > 0 ? sc_bytes : 1);
            ok = ok && dQ.upload(hQ.data()) && dKV.upload(hKV.data()) && dBT.upload(hBT.data())
                    && dSq.upload(hSeq.data()) && dSk.upload(hSinks.data()) && dO.ok && dSc.ok;
            RadTensor bt[] = { make_3d(dQ.ptr, RAD_BF16, M, nh, hd),
                               make_4d(dKV.ptr, RAD_BF16, npages, nkvh, bs, 2 * hd),
                               make_2d(dBT.ptr, RAD_I32, ns, mb), make_1d(dSq.ptr, RAD_I32, ns),
                               empty, empty, empty, make_1d(dSk.ptr, RAD_F32, nh),
                               make_3d(dO.ptr, RAD_BF16, M, nh, hd) };
            RadArgs ba { bt, 9, p, 8, dSc.ptr, static_cast<int64_t>(sc_bytes), nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_attn_paged_sink", ba, s) && dO.download(hO_b.data());
            const double err = bf16_ulp_check(hO_r, hO_b, 2.0, 5e-4);
            report("bw_attn_paged_sink(gqa4+splitkv)", "attn_paged_sink", ok && err <= 1.0, err, 1.0);
        }
    }

    /* 19b. bw_dflash_markov_greedy (BF16) & bw_dflash_markov_greedy_f32 (F32) */
    for (int f32 = 0; f32 <= 1; ++f32) {
        const int64_t M = 3, steps = 4, R = 8, V = 195, tiles = (V + 63) / 64;
        std::vector<uint16_t> hLg16(M * steps * V), hPred(V * R), hSucc(V * R);
        std::vector<float> hLg32(M * steps * V), hTS_r(M * tiles, 0), hTS_b(M * tiles, 0);
        for (size_t i = 0; i < hLg32.size(); ++i) {
            const float v = rand_f32(3.0f);
            hLg32[i] = v;
            hLg16[i] = rad_f32_to_bf16(v);
        }
        /* Inject NaN logits (step 0 & final step) to prove NaN never beats finite scores. */
        hLg32[steps * V + 3] = std::numeric_limits<float>::quiet_NaN();
        hLg16[steps * V + 3] = 0x7FC0u;
        hLg32[(steps + steps - 1) * V + 5] = std::numeric_limits<float>::quiet_NaN();
        hLg16[(steps + steps - 1) * V + 5] = 0x7FC0u;
        for (auto& v : hPred) v = rad_f32_to_bf16(rand_f32(0.5f));
        for (auto& v : hSucc) v = rad_f32_to_bf16(rand_f32(0.5f));
        std::vector<int32_t> hAnc = { 5, 190, 0 }, hTT_r(M * tiles, 0), hTT_b(M * tiles, 0),
                             hOut_r(M * steps, -1), hOut_b(M * steps, -1);
        const char* op = f32 ? "dflash_markov_greedy_f32" : "dflash_markov_greedy";
        const char* kn = f32 ? "bw_dflash_markov_greedy_f32" : "bw_dflash_markov_greedy";
        RadParam p[] = { P_I("M", M), P_I("steps", steps), P_I("rank", R), P_I("n_vocab", V),
                         P_I("anchor_stride", 1), P_S("dtype", "bf16") };
        RadTensor rt[] = { f32 ? make_2d(hLg32.data(), RAD_F32, M * steps, V)
                               : make_2d(hLg16.data(), RAD_BF16, M * steps, V),
                           make_1d(hAnc.data(), RAD_I32, M),
                           make_2d(hPred.data(), RAD_BF16, V, R), make_2d(hSucc.data(), RAD_BF16, V, R),
                           make_2d(hTS_r.data(), RAD_F32, M, tiles), make_2d(hTT_r.data(), RAD_I32, M, tiles),
                           make_2d(hOut_r.data(), RAD_I32, M, steps) };
        RadArgs ra { rt, 7, p, 6, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, op, ra);
        if (g_dry_run) { report(kn, op, ok, 0.0, 0.0); }
        else {
            DevBuf dLg(f32 ? hLg32.size() * 4 : hLg16.size() * 2), dAn(M * 4),
                   dPr(hPred.size() * 2), dSu(hSucc.size() * 2),
                   dTS(hTS_b.size() * 4), dTT(hTT_b.size() * 4), dOut(hOut_b.size() * 4);
            ok = ok && (f32 ? dLg.upload(hLg32.data()) : dLg.upload(hLg16.data()))
                    && dAn.upload(hAnc.data()) && dPr.upload(hPred.data()) && dSu.upload(hSucc.data())
                    && dTS.ok && dTT.ok && dOut.ok;
            RadTensor bt[] = { make_2d(dLg.ptr, f32 ? RAD_F32 : RAD_BF16, M * steps, V),
                               make_1d(dAn.ptr, RAD_I32, M),
                               make_2d(dPr.ptr, RAD_BF16, V, R), make_2d(dSu.ptr, RAD_BF16, V, R),
                               make_2d(dTS.ptr, RAD_F32, M, tiles), make_2d(dTT.ptr, RAD_I32, M, tiles),
                               make_2d(dOut.ptr, RAD_I32, M, steps) };
            RadArgs ba { bt, 7, p, 6, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, kn, ba, s)
                    && dOut.download(hOut_b.data())
                    && dTS.download(hTS_b.data())
                    && dTT.download(hTT_b.data());
            bool eq = (hOut_r == hOut_b) && (hTT_r == hTT_b);
            double ts_err = 0.0;
            for (size_t i = 0; i < hTS_r.size(); ++i) {
                if (!std::isfinite(hTS_r[i]) || !std::isfinite(hTS_b[i])) {
                    eq = false;
                    ts_err = 99.0;
                } else {
                    ts_err = std::max(ts_err, static_cast<double>(std::fabs(hTS_r[i] - hTS_b[i])));
                }
            }
            if (ts_err > 1e-4) eq = false;
            report(kn, op, ok && eq, eq ? ts_err : std::max(ts_err, 1.0), 1e-4);
        }
    }

    /* 19c. bw_pair_argmax: packed (i32 id, f32 val) with pads & tie-break */
    {
        const int64_t M = 4, N = 12;
        std::vector<float> hP(M * N * 2), hV_r(M, 0), hV_b(M, 0);
        std::vector<int32_t> hI_r(M, -9), hI_b(M, -9);
        for (int64_t m = 0; m < M; ++m) {
            for (int64_t j = 0; j < N; ++j) {
                int32_t id = (m == 3) ? -1 : ((j % 3 == 0) ? -1 : static_cast<int32_t>(100 - j * 5));
                float v = (m == 1 && (j == 2 || j == 7)) ? 3.5f
                        : (m == 2 && j == 4) ? std::numeric_limits<float>::quiet_NaN()
                        : rand_f32(3.0f);
                std::memcpy(&hP[(m * N + j) * 2], &id, 4);
                hP[(m * N + j) * 2 + 1] = v;
            }
        }
        RadParam p[] = { P_I("M", M), P_I("n", N), P_S("dtype", "bf16") };
        RadTensor rt[] = { make_3d(hP.data(), RAD_F32, M, N, 2), make_1d(hI_r.data(), RAD_I32, M),
                           make_1d(hV_r.data(), RAD_F32, M) };
        RadArgs ra { rt, 3, p, 3, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "pair_argmax", ra);
        if (g_dry_run) { report("bw_pair_argmax[dry]", "pair_argmax", ok, 0.0, 0.0); }
        else {
            DevBuf dP(hP.size() * 4), dI(M * 4), dV(M * 4);
            ok = ok && dP.upload(hP.data()) && dI.ok && dV.ok;
            RadTensor bt[] = { make_3d(dP.ptr, RAD_F32, M, N, 2), make_1d(dI.ptr, RAD_I32, M),
                               make_1d(dV.ptr, RAD_F32, M) };
            RadArgs ba { bt, 3, p, 3, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_pair_argmax", ba, s) && dI.download(hI_b.data()) && dV.download(hV_b.data());
            bool eq = (hI_r == hI_b);
            for (int64_t m = 0; m < M; ++m) {
                if (std::isinf(hV_r[m]) && std::isinf(hV_b[m]) && (hV_r[m] < 0) == (hV_b[m] < 0)) continue;
                if (std::fabs(hV_r[m] - hV_b[m]) > 1e-6f) eq = false;
            }
            report("bw_pair_argmax", "pair_argmax", ok && eq, eq ? 0.0 : 1.0, 0.0);
        }
    }

    /* 19d. bw_embed_lookup_planes: i8 direct AND u4 + table + vocab_offset + mult */
    for (int u4tab = 0; u4tab <= 1; ++u4tab) {
        const int64_t M = 5, E = 32, V = 16, G = 8;
        std::vector<int32_t> hTok = { 2, 5, 19, 1, 10 };
        std::vector<uint8_t> hCd(u4tab ? (V * E / 2) : (V * E));
        std::vector<uint16_t> hSc(V * (E / G)), hTab(16), hX_r(M * E, 0), hX_b(M * E, 0);
        for (auto& v : hCd)  v = static_cast<uint8_t>(rand_u32() & 0xFFu);
        for (auto& v : hSc)  v = rad_f32_to_bf16(0.05f + std::fabs(rand_f32(0.15f)));
        for (auto& v : hTab) v = rad_f32_to_bf16(rand_f32(4.0f));
        RadParam p[] = { P_I("M", M), P_I("n_embd", E), P_I("n_vocab", V), P_I("group", G),
                         P_S("dtype", "bf16"), P_I("vocab_offset", 2), P_F("mult", 1.5) };
        RadTensor empty {};
        RadTensor rt[] = { make_1d(hTok.data(), RAD_I32, M),
                           make_2d(hCd.data(), u4tab ? RAD_U4 : RAD_I8, V, E),
                           make_2d(hSc.data(), RAD_BF16, V, E / G),
                           u4tab ? make_1d(hTab.data(), RAD_BF16, 16) : empty,
                           make_2d(hX_r.data(), RAD_BF16, M, E) };
        RadArgs ra { rt, 5, p, 7, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "embed_lookup_planes", ra);
        const char* lbl = u4tab ? "bw_embed_lookup_planes(u4+tab)" : "bw_embed_lookup_planes(i8)";
        if (g_dry_run) { report(lbl, "embed_lookup_planes", ok, 0.0, 0.0); }
        else {
            DevBuf dTk(M * 4), dCd(hCd.size()), dSc(hSc.size() * 2), dTb(hTab.size() * 2), dX(hX_b.size() * 2);
            ok = ok && dTk.upload(hTok.data()) && dCd.upload(hCd.data()) && dSc.upload(hSc.data())
                    && dTb.upload(hTab.data()) && dX.ok;
            RadTensor bt[] = { make_1d(dTk.ptr, RAD_I32, M),
                               make_2d(dCd.ptr, u4tab ? RAD_U4 : RAD_I8, V, E),
                               make_2d(dSc.ptr, RAD_BF16, V, E / G),
                               u4tab ? make_1d(dTb.ptr, RAD_BF16, 16) : empty,
                               make_2d(dX.ptr, RAD_BF16, M, E) };
            RadArgs ba { bt, 5, p, 7, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_embed_lookup_planes", ba, s) && dX.download(hX_b.data());
            const double err = bf16_ulp_check(hX_r, hX_b, 1.0, 1e-5);
            report(lbl, "embed_lookup_planes", ok && err <= 1.0, err, 1.0);
        }
    }

    /* 19e. bw_quant_roundtrip: fp8_e4m3/ue8m0 AND fp4_e2m1/e4m3 */
    for (int fp4 = 0; fp4 <= 1; ++fp4) {
        const int64_t M = 6, N = 128, blk = fp4 ? 16 : 32;
        std::vector<uint16_t> hX0(M * N);
        for (auto& v : hX0) v = rad_f32_to_bf16(rand_f32(3.0f));
        /* Exercise NaN parity: FP8 preserves NaN, FP4 maps NaN -> +0.0f (matching libref). */
        hX0[17] = 0x7FC0u;
        std::vector<uint16_t> hX_r = hX0, hX_b = hX0;
        RadParam p[] = { P_I("M", M), P_I("n", N), P_I("block", blk),
                         P_S("format", fp4 ? "fp4_e2m1" : "fp8_e4m3"),
                         P_S("scale", fp4 ? "e4m3" : "ue8m0"), P_S("dtype", "bf16") };
        RadTensor rt[] = { make_2d(hX_r.data(), RAD_BF16, M, N) };
        RadArgs ra { rt, 1, p, 6, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "quant_roundtrip", ra);
        const char* lbl = fp4 ? "bw_quant_roundtrip(fp4+e4m3)" : "bw_quant_roundtrip(fp8+ue8m0)";
        if (g_dry_run) { report(lbl, "quant_roundtrip", ok, 0.0, 0.0); }
        else {
            DevBuf dX(hX_b.size() * 2);
            ok = ok && dX.upload(hX_b.data());
            RadTensor bt[] = { make_2d(dX.ptr, RAD_BF16, M, N) };
            RadArgs ba { bt, 1, p, 6, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_quant_roundtrip", ba, s) && dX.download(hX_b.data());
            bool exact = true;
            for (size_t i = 0; i < hX_r.size(); ++i) {
                const bool rn = std::isnan(rad_bf16_to_f32(hX_r[i]));
                const bool bn = std::isnan(rad_bf16_to_f32(hX_b[i]));
                if (rn && bn) continue;
                if (hX_r[i] != hX_b[i]) { exact = false; break; }
            }
            report(lbl, "quant_roundtrip", ok && exact, exact ? 0.0 : 1.0, 0.0);
        }
    }

    /* 19f. bw_softmax_pool: channel-wise softmax pool with negative page skip */
    {
        const int64_t M = 5, N = 32, ratio = 4;
        std::vector<float> hSt(M * ratio * 2 * N);
        for (auto& v : hSt) v = rand_f32(2.0f);
        std::vector<int32_t> hPg = { 0, -1, 2, -1, 4 };
        const uint16_t kSent = rad_f32_to_bf16(9.25f);
        std::vector<uint16_t> hO_r(M * N, kSent), hO_b(M * N, kSent);
        RadParam p[] = { P_I("M", M), P_I("n", N), P_I("ratio", ratio), P_S("dtype", "bf16") };
        RadTensor rt[] = { make_2d(hSt.data(), RAD_F32, M * ratio, 2 * N),
                           make_2d(hO_r.data(), RAD_BF16, M, N), make_1d(hPg.data(), RAD_I32, M) };
        RadArgs ra { rt, 3, p, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "softmax_pool", ra);
        if (g_dry_run) { report("bw_softmax_pool[dry]", "softmax_pool", ok, 0.0, 0.0); }
        else {
            DevBuf dSt(hSt.size() * 4), dO(hO_b.size() * 2), dPg(M * 4);
            ok = ok && dSt.upload(hSt.data()) && dO.upload(hO_b.data()) && dPg.upload(hPg.data());
            RadTensor bt[] = { make_2d(dSt.ptr, RAD_F32, M * ratio, 2 * N),
                               make_2d(dO.ptr, RAD_BF16, M, N), make_1d(dPg.ptr, RAD_I32, M) };
            RadArgs ba { bt, 3, p, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_softmax_pool", ba, s) && dO.download(hO_b.data());
            const double err = bf16_ulp_check(hO_r, hO_b, 1.0, 1e-4);
            report("bw_softmax_pool", "softmax_pool", ok && err <= 1.0, err, 1.0);
        }
    }

    /* 19g. bw_entry_store: bf16 AND e4m3_ue8m0_32 exact packing */
    for (int kvf = 0; kvf <= 1; ++kvf) {
        const int64_t M = 4, N = 64, bs = 4;
        const int64_t ne = kvf ? 80 : N; /* rad_kvf_bytes(UE8M0_32, 64) = ceil((64+2)/16)*16 = 80 */
        std::vector<uint16_t> hX(M * N);
        for (auto& v : hX) v = rad_f32_to_bf16(rand_f32(2.0f));
        std::vector<int32_t> hPg = { 3, -1, 0, 2 };
        /* Pre-fill with non-zero poison to prove page==-1 stays untouched and E4M3 pad bytes are zeroed. */
        std::vector<uint16_t> hC16_r(M * bs * (N / bs), 0x5A3Cu), hC16_b(M * bs * (N / bs), 0x5A3Cu);
        std::vector<uint8_t>  hC8_r(M * bs * (ne / bs), 0xA5u),   hC8_b(M * bs * (ne / bs), 0xA5u);
        RadParam p[] = { P_I("M", M), P_I("n", N), P_I("block_size", bs),
                         P_S("dtype", "bf16"), P_S("format", kvf ? "e4m3_ue8m0_32" : "bf16") };
        RadTensor rt[] = { make_2d(hX.data(), RAD_BF16, M, N), make_1d(hPg.data(), RAD_I32, M),
                           kvf ? make_4d(hC8_r.data(), RAD_F8E4M3, M, 1, bs, ne / bs)
                               : make_4d(hC16_r.data(), RAD_BF16, M, 1, bs, N / bs) };
        RadArgs ra { rt, 3, p, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "entry_store", ra);
        const char* lbl = kvf ? "bw_entry_store(e4m3_ue8m0_32)" : "bw_entry_store(bf16)";
        if (g_dry_run) { report(lbl, "entry_store", ok, 0.0, 0.0); }
        else {
            DevBuf dX(hX.size() * 2), dPg(M * 4), dC(kvf ? hC8_b.size() : hC16_b.size() * 2);
            ok = ok && dX.upload(hX.data()) && dPg.upload(hPg.data())
                    && (kvf ? dC.upload(hC8_b.data()) : dC.upload(hC16_b.data()));
            RadTensor bt[] = { make_2d(dX.ptr, RAD_BF16, M, N), make_1d(dPg.ptr, RAD_I32, M),
                               kvf ? make_4d(dC.ptr, RAD_F8E4M3, M, 1, bs, ne / bs)
                                   : make_4d(dC.ptr, RAD_BF16, M, 1, bs, N / bs) };
            RadArgs ba { bt, 3, p, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_entry_store", ba, s)
                    && (kvf ? dC.download(hC8_b.data()) : dC.download(hC16_b.data()));
            const bool exact = kvf ? (hC8_r == hC8_b) : (hC16_r == hC16_b);
            report(lbl, "entry_store", ok && exact, exact ? 0.0 : 1.0, 0.0);
        }
    }

    /* 19h. bw_attn_sparse_sink: window + compressed bf16 & e4m3_ue8m0_32 */
    for (int kvf = 0; kvf <= 1; ++kvf) {
        const int64_t M = 4, H = 4, D = 64, win = 8, ratio = 4, topk = 4, bs = 4, nb = 6, ncb = 8;
        const int64_t cslots = kvf ? 80 : D;
        std::vector<uint16_t> hQ(M * H * D), hWC(nb * bs * D), hCC16(ncb * ratio * (D / ratio));
        std::vector<uint8_t>  hCC8(ncb * ratio * (cslots / ratio));
        for (auto& v : hQ)    v = rad_f32_to_bf16(rand_f32(1.0f));
        for (auto& v : hWC)   v = rad_f32_to_bf16(rand_f32(1.0f));
        for (auto& v : hCC16) v = rad_f32_to_bf16(rand_f32(1.0f));
        for (size_t i = 0; i < hCC8.size(); ++i) hCC8[i] = static_cast<uint8_t>(120 + (i % 10));
        if (kvf) {
            for (int64_t b = 0; b < ncb; ++b) {
                uint8_t* e = hCC8.data() + b * cslots;
                for (int64_t d = 0; d < D; ++d) e[d] = rad_f32_to_fp8e4m3(rand_f32(1.5f));
                e[D] = 126; e[D + 1] = 127;
                for (int64_t z = D + 2; z < cslots; ++z) e[z] = 0;
            }
        }
        std::vector<int32_t> hWBT = { 0, 2, 4, 1, 3, 5 }, hWU = { 20 }, hCBT = { 1, 3, 0, 5, 2, 4, 6, 7 };
        std::vector<int32_t> hSel = { 0, 2, -1, 1,  1, 3, 4, -1,  0, 1, 2, 5,  2, 4, 6, 7 };
        std::vector<int32_t> hPos = { 10, 15, 18, 19 }, hCu = { 0, 4 };
        std::vector<float> hSk(H);
        for (auto& v : hSk) v = rand_f32(1.5f);
        std::vector<uint16_t> hO_r(M * H * D, 0), hO_b(M * H * D, 0);
        RadParam p[] = { P_I("M", M), P_I("heads", H), P_I("dim", D), P_I("window", win), P_I("ratio", ratio),
                         P_I("topk", topk), P_F("scale", 1.0 / std::sqrt(static_cast<double>(D))),
                         P_S("dtype", "bf16"), P_S("latent_format", kvf ? "e4m3_ue8m0_32" : "bf16") };
        RadTensor rt[] = { make_2d(hQ.data(), RAD_BF16, M, H * D),
                           make_4d(hWC.data(), RAD_BF16, nb, 1, bs, D),
                           make_2d(hWBT.data(), RAD_I32, 1, nb), make_1d(hWU.data(), RAD_I32, 1),
                           kvf ? make_4d(hCC8.data(), RAD_F8E4M3, ncb, 1, ratio, cslots / ratio)
                               : make_4d(hCC16.data(), RAD_BF16, ncb, 1, ratio, D / ratio),
                           make_2d(hCBT.data(), RAD_I32, 1, ncb), make_2d(hSel.data(), RAD_I32, M, topk),
                           make_1d(hPos.data(), RAD_I32, M), make_1d(hCu.data(), RAD_I32, 2),
                           make_1d(hSk.data(), RAD_F32, H), make_2d(hO_r.data(), RAD_BF16, M, H * D) };
        RadArgs ra { rt, 11, p, 9, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "attn_sparse_sink", ra);
        const char* lbl = kvf ? "bw_attn_sparse_sink(e4m3)" : "bw_attn_sparse_sink(bf16)";
        if (g_dry_run) { report(lbl, "attn_sparse_sink", ok, 0.0, 0.0); }
        else {
            DevBuf dQ(hQ.size() * 2), dWC(hWC.size() * 2), dWBT(hWBT.size() * 4), dWU(4),
                   dCC(kvf ? hCC8.size() : hCC16.size() * 2), dCBT(hCBT.size() * 4), dSel(hSel.size() * 4),
                   dPos(M * 4), dCu(8), dSk(H * 4), dO(hO_b.size() * 2);
            ok = ok && dQ.upload(hQ.data()) && dWC.upload(hWC.data()) && dWBT.upload(hWBT.data())
                    && dWU.upload(hWU.data()) && (kvf ? dCC.upload(hCC8.data()) : dCC.upload(hCC16.data()))
                    && dCBT.upload(hCBT.data()) && dSel.upload(hSel.data()) && dPos.upload(hPos.data())
                    && dCu.upload(hCu.data()) && dSk.upload(hSk.data()) && dO.ok;
            RadTensor bt[] = { make_2d(dQ.ptr, RAD_BF16, M, H * D),
                               make_4d(dWC.ptr, RAD_BF16, nb, 1, bs, D),
                               make_2d(dWBT.ptr, RAD_I32, 1, nb), make_1d(dWU.ptr, RAD_I32, 1),
                               kvf ? make_4d(dCC.ptr, RAD_F8E4M3, ncb, 1, ratio, cslots / ratio)
                                   : make_4d(dCC.ptr, RAD_BF16, ncb, 1, ratio, D / ratio),
                               make_2d(dCBT.ptr, RAD_I32, 1, ncb), make_2d(dSel.ptr, RAD_I32, M, topk),
                               make_1d(dPos.ptr, RAD_I32, M), make_1d(dCu.ptr, RAD_I32, 2),
                               make_1d(dSk.ptr, RAD_F32, H), make_2d(dO.ptr, RAD_BF16, M, H * D) };
            RadArgs ba { bt, 11, p, 9, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_attn_sparse_sink", ba, s) && dO.download(hO_b.data());
            const double err = bf16_ulp_check(hO_r, hO_b, 2.0, 5e-4);
            report(lbl, "attn_sparse_sink", ok && err <= 1.0, err, 1.0);
        }
    }

    /* 19i. bw_index_score + bw_index_candidates + bw_index_topk (full DeepSeek-V4.1 indexer pipeline!) */
    {
        const int64_t M = 4, H = 4, Dm = 32, ratio = 4, C = 32, blk = 4, kb = 4, topk = 6, ncb = 34;
        const int64_t KW = ((C + blk - 1) / blk + 31) / 32;
        std::vector<uint16_t> hQ(M * H * Dm), hW(M * H), hKC(ncb * ratio * (Dm / ratio));
        for (auto& v : hQ)  v = rad_f32_to_bf16(rand_f32(1.5f));
        /* Include signed head weights so relu(dot)*wh genuinely produces -0.0f for tie-break parity! */
        for (size_t i = 0; i < hW.size(); ++i) {
            const float sgn = (i % 3 == 0) ? -1.0f : 1.0f;
            hW[i] = rad_f32_to_bf16(sgn * (0.2f + std::fabs(rand_f32(0.8f))));
        }
        for (auto& v : hKC) v = rad_f32_to_bf16(rand_f32(1.5f));
        std::vector<int32_t> hBT(ncb);
        for (int64_t i = 0; i < ncb; ++i) hBT[i] = static_cast<int32_t>(i);
        std::vector<int32_t> hPos = { 15, 63, 95, 127 }, hCu = { 0, 4 };
        std::vector<float>   hSc_r(M * C, 0), hSc_b(M * C, 0);
        std::vector<int32_t> hKeep_r(M * KW, 0), hKeep_b(M * KW, 0), hSel_r(M * topk, -9), hSel_b(M * topk, -9);

        RadParam pS[] = { P_I("M", M), P_I("heads", H), P_I("dim", Dm), P_I("ratio", ratio), P_I("width", C),
                          P_F("wscale", 0.5), P_S("dtype", "bf16"), P_I("row_part", -1), P_S("key_format", "bf16") };
        RadTensor rtS[] = { make_2d(hQ.data(), RAD_BF16, M, H * Dm), make_2d(hW.data(), RAD_BF16, M, H),
                            make_4d(hKC.data(), RAD_BF16, ncb, 1, ratio, Dm / ratio),
                            make_2d(hBT.data(), RAD_I32, 1, ncb), make_1d(hPos.data(), RAD_I32, M),
                            make_1d(hCu.data(), RAD_I32, 2), make_2d(hSc_r.data(), RAD_F32, M, C) };
        RadArgs raS { rtS, 7, pS, 9, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool okS = launch_ref_ok(ref, "index_score", raS);

        RadParam pC[] = { P_I("M", M), P_I("width", C), P_I("block", blk), P_I("topk_blocks", kb), P_I("ratio", ratio) };
        RadTensor rtC[] = { make_2d(hSc_r.data(), RAD_F32, M, C), make_1d(hPos.data(), RAD_I32, M),
                            make_2d(hKeep_r.data(), RAD_I32, M, KW) };
        RadArgs raC { rtC, 3, pC, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool okC = launch_ref_ok(ref, "index_candidates", raC);

        RadParam pT[] = { P_I("M", M), P_I("width", C), P_I("topk", topk), P_I("ratio", ratio), P_I("block", blk) };
        RadTensor rtT[] = { make_2d(hSc_r.data(), RAD_F32, M, C), make_2d(hKeep_r.data(), RAD_I32, M, KW),
                            make_1d(hPos.data(), RAD_I32, M), make_2d(hSel_r.data(), RAD_I32, M, topk) };
        RadArgs raT { rtT, 4, pT, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool okT = launch_ref_ok(ref, "index_topk", raT);

        if (g_dry_run) {
            report("bw_index_score[dry]", "index_score", okS, 0.0, 0.0);
            report("bw_index_candidates[dry]", "index_candidates", okC, 0.0, 0.0);
            report("bw_index_topk[dry]", "index_topk", okT, 0.0, 0.0);
        } else {
            DevBuf dQ(hQ.size() * 2), dW(hW.size() * 2), dKC(hKC.size() * 2), dBT(hBT.size() * 4),
                   dPos(M * 4), dCu(8), dSc(hSc_b.size() * 4), dKp(hKeep_b.size() * 4), dSl(hSel_b.size() * 4);
            okS = okS && dQ.upload(hQ.data()) && dW.upload(hW.data()) && dKC.upload(hKC.data())
                      && dBT.upload(hBT.data()) && dPos.upload(hPos.data()) && dCu.upload(hCu.data())
                      && dSc.ok && dKp.ok && dSl.ok;
            RadTensor btS[] = { make_2d(dQ.ptr, RAD_BF16, M, H * Dm), make_2d(dW.ptr, RAD_BF16, M, H),
                                make_4d(dKC.ptr, RAD_BF16, ncb, 1, ratio, Dm / ratio),
                                make_2d(dBT.ptr, RAD_I32, 1, ncb), make_1d(dPos.ptr, RAD_I32, M),
                                make_1d(dCu.ptr, RAD_I32, 2), make_2d(dSc.ptr, RAD_F32, M, C) };
            RadArgs baS { btS, 7, pS, 9, nullptr, 0, nullptr, 0, 1, -1, 0 };
            okS = okS && launch_bw_ok(bw, "bw_index_score", baS, s) && dSc.download(hSc_b.data());
            std::vector<uint16_t> hSc_r16, hSc_b16;
            bool inf_ok = true;
            for (size_t i = 0; i < hSc_r.size(); ++i) {
                if (std::isnan(hSc_r[i]) || std::isnan(hSc_b[i])) {
                    if (!(std::isnan(hSc_r[i]) && std::isnan(hSc_b[i]))) inf_ok = false;
                    continue;
                }
                const bool ri = std::isinf(hSc_r[i]);
                const bool bi = std::isinf(hSc_b[i]);
                if (ri || bi) {
                    if (!(ri && bi && (hSc_r[i] < 0) == (hSc_b[i] < 0))) inf_ok = false;
                } else {
                    hSc_r16.push_back(rad_f32_to_bf16(hSc_r[i]));
                    hSc_b16.push_back(rad_f32_to_bf16(hSc_b[i]));
                }
            }
            const double errS = inf_ok ? bf16_ulp_check(hSc_r16, hSc_b16, 2.0, 5e-3) : 99.0;
            report("bw_index_score", "index_score", okS && inf_ok && errS <= 1.0, errS, 1.0);

            /* Feed exact ref scores into candidates + topk so selection parity is 100% deterministic. */
            okC = okC && dSc.upload(hSc_r.data());
            RadTensor btC[] = { make_2d(dSc.ptr, RAD_F32, M, C), make_1d(dPos.ptr, RAD_I32, M),
                                make_2d(dKp.ptr, RAD_I32, M, KW) };
            RadArgs baC { btC, 3, pC, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
            okC = okC && launch_bw_ok(bw, "bw_index_candidates", baC, s) && dKp.download(hKeep_b.data());
            const bool eqC = (hKeep_r == hKeep_b);
            report("bw_index_candidates", "index_candidates", okC && eqC, eqC ? 0.0 : 1.0, 0.0);

            RadTensor btT[] = { make_2d(dSc.ptr, RAD_F32, M, C), make_2d(dKp.ptr, RAD_I32, M, KW),
                                make_1d(dPos.ptr, RAD_I32, M), make_2d(dSl.ptr, RAD_I32, M, topk) };
            RadArgs baT { btT, 4, pT, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
            okT = okT && launch_bw_ok(bw, "bw_index_topk", baT, s) && dSl.download(hSel_b.data());
            const bool eqT = (hSel_r == hSel_b);
            report("bw_index_topk", "index_topk", okT && eqT, eqT ? 0.0 : 1.0, 0.0);
        }
    }

    /* 19j. bw_token_map: Engram compressed vocabulary id remap with OOB -> -1 */
    {
        const int64_t M = 8, NV = 16;
        std::vector<int32_t> hIds = { 0, 5, -1, 15, 16, 100, 3, 7 }, hTab(NV), hOut_r(M, -9), hOut_b(M, -9);
        for (int64_t i = 0; i < NV; ++i) hTab[i] = static_cast<int32_t>(1000 + i * 7);
        RadParam p[] = { P_I("M", M), P_I("n_vocab", NV) };
        RadTensor rt[] = { make_1d(hIds.data(), RAD_I32, M), make_1d(hTab.data(), RAD_I32, NV),
                           make_1d(hOut_r.data(), RAD_I32, M) };
        RadArgs ra { rt, 3, p, 2, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "token_map", ra);
        if (g_dry_run) { report("bw_token_map[dry]", "token_map", ok, 0.0, 0.0); }
        else {
            DevBuf dId(M * 4), dTb(NV * 4), dOut(M * 4);
            ok = ok && dId.upload(hIds.data()) && dTb.upload(hTab.data()) && dOut.ok;
            RadTensor bt[] = { make_1d(dId.ptr, RAD_I32, M), make_1d(dTb.ptr, RAD_I32, NV),
                               make_1d(dOut.ptr, RAD_I32, M) };
            RadArgs ba { bt, 3, p, 2, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_token_map", ba, s) && dOut.download(hOut_b.data());
            const bool eq = (hOut_r == hOut_b);
            report("bw_token_map", "token_map", ok && eq, eq ? 0.0 : 1.0, 0.0);
        }
    }
}

/* ================================================================== 20. Live CUDA Graph Capture & Replay Test */

void test_cuda_graph_capture_live(const LoadedPlugin& bw, cudaStream_t s) {
    if (g_dry_run) {
        report("cuda_graph_capture_replay_live[dry]", nullptr, true, 0.0, 0.0);
        return;
    }
#if defined(RAD_HAVE_CUDA) && RAD_HAVE_CUDA
    /* Captures a full Wave B2B Blackwell decode/prefill chain at M=8:
     *   bw_rmsnorm -> bw_gemm_nt (cuBLASLt) -> bw_mla_project (batched cuBLASLt) ->
     *   bw_attn_paged (GQA KV head-sharing) -> bw_quant_act_fp8 -> bw_gemm_fp8a8 (sm_120 MMA!) ->
     *   bw_silu_mul -> bw_cast -> bw_sample_argmax
     * Plus captures a cold bw_gemm_nt (scratch==nullptr) on a fresh stream to prove the
     * cudaStreamIsCapturing guard in bw_gemm.cu live! Replays TWICE with distinct inputs
     * and asserts hLog_e1 != hLog_e2 and bit-exact match vs eager execution. */
    const int64_t M = 8, D = 128, V = 64;
    const RadKernelInfo* kRms  = bw.find_kernel("bw_rmsnorm");
    const RadKernelInfo* kGemm = bw.find_kernel("bw_gemm_nt");
    const RadKernelInfo* kMla  = bw.find_kernel("bw_mla_project");
    const RadKernelInfo* kAttn = bw.find_kernel("bw_attn_paged");
    const RadKernelInfo* kQfp8 = bw.find_kernel("bw_quant_act_fp8");
    const RadKernelInfo* kFp8G = bw.find_kernel("bw_gemm_fp8a8");
    const RadKernelInfo* kSilu = bw.find_kernel("bw_silu_mul");
    const RadKernelInfo* kCast = bw.find_kernel("bw_cast");
    const RadKernelInfo* kArgm = bw.find_kernel("bw_sample_argmax");
    bool ok = kRms && kGemm && kMla && kAttn && kQfp8 && kFp8G && kSilu && kCast && kArgm;
    void* gemm_inst = nullptr;
    void* mla_inst  = nullptr;
    int64_t gemm_sc = 0;
    if (ok && kGemm->init) {
        ok = (kGemm->init(nullptr, 0, 0, 1, &gemm_inst) == RAD_OK);
        gemm_sc = kGemm->scratch ? static_cast<int64_t>(kGemm->scratch(nullptr)) : 0;
    }
    if (ok && kMla->init) {
        ok = (kMla->init(nullptr, 0, 0, 1, &mla_inst) == RAD_OK);
    }

    const int64_t mla_H = 4, mla_D = 32, mla_L = 32;  /* mla_H * mla_L == D == 128 */
    const int64_t att_nh = 2, att_gqa = 2, att_hd = 64, att_bs = 16; /* att_nh * att_hd == D == 128 */
    std::vector<uint16_t> hX1(M * D), hX2(M * D), hWrms(D), hW1(D * D);
    std::vector<uint16_t> hWmla(mla_H * mla_D * mla_L), hKV(1 * 1 * att_bs * 2 * att_hd);
    std::vector<int32_t>  hBT = { 0 }, hSq = { 16 };
    std::vector<uint8_t>  hWfp8(2 * V * D);
    std::vector<float>    hWsc(2 * V * 2);
    for (auto& v : hX1)   v = rad_f32_to_bf16(rand_f32(1.5f));
    for (auto& v : hX2)   v = rad_f32_to_bf16(rand_f32(1.5f));
    for (auto& v : hWrms) v = rad_f32_to_bf16(0.8f + rand_f32(0.3f));
    for (auto& v : hW1)   v = rad_f32_to_bf16(rand_f32(0.25f));
    for (auto& v : hWmla) v = rad_f32_to_bf16(rand_f32(0.3f));
    for (auto& v : hKV)   v = rad_f32_to_bf16(rand_f32(1.0f));
    for (auto& v : hWfp8) v = rad_f32_to_fp8e4m3(rand_f32(1.5f));
    for (auto& v : hWsc)  v = 0.05f + std::fabs(rand_f32(0.1f));

    DevBuf dX(M * D * 2), dWrms(D * 2), dNrm(M * D * 2), dW1(D * D * 2), dH1(M * D * 2),
           dWmla(hWmla.size() * 2), dMla(M * D * 2), dKV(hKV.size() * 2), dBT(4), dSq(4), dAttn(M * D * 2),
           dQ8(M * D), dAsc(M * 2 * 4), dWfp8(2 * V * D), dWsc(2 * V * 2 * 4),
           dGU(M * 2 * V * 2), dAct(M * V * 2), dLog(M * V * 4), dTok(M * 4),
           dCold(M * D * 2), dSc(gemm_sc > 0 ? gemm_sc : 1);
    ok = ok && dX.ok && dWrms.upload(hWrms.data()) && dNrm.ok && dW1.upload(hW1.data()) && dH1.ok
            && dWmla.upload(hWmla.data()) && dMla.ok && dKV.upload(hKV.data()) && dBT.upload(hBT.data())
            && dSq.upload(hSq.data()) && dAttn.ok
            && dQ8.ok && dAsc.ok && dWfp8.upload(hWfp8.data()) && dWsc.upload(hWsc.data())
            && dGU.ok && dAct.ok && dLog.ok && dTok.ok && dCold.ok && dSc.ok;

    RadParam pRms[]  = { P_I("M", M), P_I("n", D), P_F("eps", 1e-6), P_S("dtype", "bf16") };
    RadTensor tRms[] = { make_2d(dX.ptr, RAD_BF16, M, D), make_1d(dWrms.ptr, RAD_BF16, D), make_2d(dNrm.ptr, RAD_BF16, M, D) };
    RadArgs aRms { tRms, 3, pRms, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };

    RadParam pGemm[]  = { P_I("M", M), P_I("N", D), P_I("K", D), P_S("dtype", "bf16") };
    RadTensor tGemm[] = { make_2d(dNrm.ptr, RAD_BF16, M, D), make_2d(dW1.ptr, RAD_BF16, D, D), make_2d(dH1.ptr, RAD_BF16, M, D) };
    RadArgs aGemm { tGemm, 3, pGemm, 4, dSc.ptr, gemm_sc, gemm_inst, 0, 1, -1, 0 };

    RadParam pMla[]  = { P_I("M", M), P_I("heads", mla_H), P_I("head_dim", mla_D), P_I("latent_dim", mla_L),
                         P_S("mode", "absorb"), P_S("dtype", "bf16"), P_I("w_stride", mla_D), P_I("w_offset", 0) };
    RadTensor tMla[] = { make_3d(dH1.ptr, RAD_BF16, M, mla_H, mla_D), make_2d(dWmla.ptr, RAD_BF16, mla_H * mla_D, mla_L),
                         make_3d(dMla.ptr, RAD_BF16, M, mla_H, mla_L) };
    RadArgs aMla { tMla, 3, pMla, 8, nullptr, 0, mla_inst, 0, 1, -1, 0 };

    RadTensor empty {};
    RadParam pAttn[]  = { P_I("q_len", M), P_I("head_dim", att_hd), P_I("gqa", att_gqa), P_I("block_size", att_bs),
                          P_I("n_head", att_nh), P_F("scale", 1.0 / 8.0), P_S("q_dtype", "bf16"), P_S("kv_dtype", "bf16") };
    RadTensor tAttn[] = { make_3d(dMla.ptr, RAD_BF16, M, att_nh, att_hd),
                          make_4d(dKV.ptr, RAD_BF16, 1, 1, att_bs, 2 * att_hd),
                          make_2d(dBT.ptr, RAD_I32, 1, 1), make_1d(dSq.ptr, RAD_I32, 1),
                          empty, empty, empty,
                          make_3d(dAttn.ptr, RAD_BF16, M, att_nh, att_hd) };
    RadArgs aAttn { tAttn, 8, pAttn, 8, nullptr, 0, nullptr, 0, 1, -1, 0 };

    RadParam pQfp8[]  = { P_I("M", M), P_I("n", D), P_I("group", 64), P_S("dtype", "bf16") };
    RadTensor tQfp8[] = { make_2d(dAttn.ptr, RAD_BF16, M, D), make_2d(dQ8.ptr, RAD_F8E4M3, M, D), make_2d(dAsc.ptr, RAD_F32, M, 2) };
    RadArgs aQfp8 { tQfp8, 3, pQfp8, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };

    RadParam pFp8G[]  = { P_I("M", M), P_I("N", 2 * V), P_I("K", D), P_I("group", 64), P_S("dtype", "fp8a8") };
    RadTensor tFp8G[] = { make_2d(dQ8.ptr, RAD_F8E4M3, M, D), make_2d(dAsc.ptr, RAD_F32, M, 2),
                          make_2d(dWfp8.ptr, RAD_F8E4M3, 2 * V, D), make_2d(dWsc.ptr, RAD_F32, 2 * V, 2),
                          make_2d(dGU.ptr, RAD_BF16, M, 2 * V) };
    RadArgs aFp8G { tFp8G, 5, pFp8G, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };

    RadParam pSilu[]  = { P_I("M", M), P_I("n", V), P_S("dtype", "bf16") };
    RadTensor tSilu[] = { make_2d(dGU.ptr, RAD_BF16, M, 2 * V), make_2d(dAct.ptr, RAD_BF16, M, V) };
    RadArgs aSilu { tSilu, 2, pSilu, 3, nullptr, 0, nullptr, 0, 1, -1, 0 };

    RadParam pCast[]  = { P_I("M", M), P_I("n", V), P_S("from", "bf16"), P_S("to", "f32") };
    RadTensor tCast[] = { make_2d(dAct.ptr, RAD_BF16, M, V), make_2d(dLog.ptr, RAD_F32, M, V) };
    RadArgs aCast { tCast, 2, pCast, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };

    RadParam pArgm[]  = { P_I("M", M), P_I("n_vocab", V) };
    RadTensor tArgm[] = { make_2d(dLog.ptr, RAD_F32, M, V), empty, make_1d(dTok.ptr, RAD_I32, M) };
    RadArgs aArgm { tArgm, 3, pArgm, 2, nullptr, 0, nullptr, 0, 1, -1, 0 };

    /* Cold bw_gemm_nt (scratch == nullptr) for testing cudaStreamIsCapturing on a fresh stream! */
    RadTensor tCold[] = { make_2d(dNrm.ptr, RAD_BF16, M, D), make_2d(dW1.ptr, RAD_BF16, D, D), make_2d(dCold.ptr, RAD_BF16, M, D) };
    RadArgs aCold { tCold, 3, pGemm, 4, nullptr, 0, gemm_inst, 0, 1, -1, 0 };

    auto run_chain = [&](cudaStream_t st) -> bool {
        RadStream rs = reinterpret_cast<RadStream>(st);
        return (kRms->launch(&aRms, rs) == RAD_OK)
            && (kGemm->launch(&aGemm, rs) == RAD_OK)
            && (kMla->launch(&aMla, rs) == RAD_OK)
            && (kAttn->launch(&aAttn, rs) == RAD_OK)
            && (kQfp8->launch(&aQfp8, rs) == RAD_OK)
            && (kFp8G->launch(&aFp8G, rs) == RAD_OK)
            && (kSilu->launch(&aSilu, rs) == RAD_OK)
            && (kCast->launch(&aCast, rs) == RAD_OK)
            && (kArgm->launch(&aArgm, rs) == RAD_OK);
    };

    /* Eager baseline on hX1 and hX2 (also warms cuBLASLt algo caches prior to capture). */
    std::vector<float> hLog_e1(M * V), hLog_e2(M * V), hLog_g1(M * V), hLog_g2(M * V);
    std::vector<int32_t> hTok_e1(M), hTok_e2(M), hTok_g1(M), hTok_g2(M);
    std::vector<uint16_t> hH1_e1(M * D), hCold_g1(M * D);
    const uint64_t mla_hits_before = bw.mla_lt_hits_fn ? bw.mla_lt_hits_fn() : 0;
    ok = ok && dX.upload(hX1.data()) && run_chain(s) && (cudaStreamSynchronize(s) == cudaSuccess)
            && dLog.download(hLog_e1.data()) && dTok.download(hTok_e1.data()) && dH1.download(hH1_e1.data());
    ok = ok && dX.upload(hX2.data()) && run_chain(s) && (cudaStreamSynchronize(s) == cudaSuccess)
            && dLog.download(hLog_e2.data()) && dTok.download(hTok_e2.data());
    ok = ok && (hLog_e1 != hLog_e2);

    /* Capture main chain + cold scratch==nullptr bw_gemm_nt on a FRESH stream s_cap! */
    cudaStream_t s_cap = nullptr;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    if (ok) {
        ok = (cudaStreamCreateWithFlags(&s_cap, cudaStreamNonBlocking) == cudaSuccess) && (s_cap != nullptr);
    }
    if (ok) {
        ok = (cudaStreamBeginCapture(s_cap, cudaStreamCaptureModeThreadLocal) == cudaSuccess);
        if (ok) ok = run_chain(s_cap) && (kGemm->launch(&aCold, reinterpret_cast<RadStream>(s_cap)) == RAD_OK);
        if (cudaStreamEndCapture(s_cap, &graph) != cudaSuccess || !graph) ok = false;
        const uint64_t mla_hits_after = bw.mla_lt_hits_fn ? bw.mla_lt_hits_fn() : 0;
        if (bw.mla_lt_hits_fn == nullptr || mla_hits_after < mla_hits_before + 3) ok = false;
        if (ok) ok = (cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess) && (exec != nullptr);
        if (ok) {
            ok = dX.upload(hX1.data())
              && (cudaGraphLaunch(exec, s_cap) == cudaSuccess) && (cudaStreamSynchronize(s_cap) == cudaSuccess)
              && dLog.download(hLog_g1.data()) && dTok.download(hTok_g1.data()) && dCold.download(hCold_g1.data())
              && dX.upload(hX2.data())
              && (cudaGraphLaunch(exec, s_cap) == cudaSuccess) && (cudaStreamSynchronize(s_cap) == cudaSuccess)
              && dLog.download(hLog_g2.data()) && dTok.download(hTok_g2.data())
              && (hLog_e1 == hLog_g1) && (hTok_e1 == hTok_g1)
              && (hLog_e2 == hLog_g2) && (hTok_e2 == hTok_g2)
              && (bf16_ulp_check(hH1_e1, hCold_g1, 2.0, 5e-3) <= 1.0);
        }
    }
    if (exec)  cudaGraphExecDestroy(exec);
    if (graph) cudaGraphDestroy(graph);
    if (s_cap) cudaStreamDestroy(s_cap);
    if (mla_inst && kMla && kMla->fini) kMla->fini(mla_inst);
    if (gemm_inst && kGemm && kGemm->fini) kGemm->fini(gemm_inst);
    report("cuda_graph_capture_replay_live", nullptr, ok, ok ? 0.0 : 1.0, 0.0);
#else
    (void)bw; (void)s;
    report("cuda_graph_capture_replay_live", nullptr, false, 1.0, 0.0);
#endif
}

/* ================================================================== 21. Blackwell Runtime Multi-LoRA Ops */

void test_lora_ops(const LoadedPlugin& bw, const LoadedPlugin& ref, cudaStream_t s) {
    const int64_t M = 8, K = 64, N = 48, R = 16, S = 3;
    std::vector<uint16_t> hA(M * K), hLa(S * R * K), hLb(S * N * R);
    std::vector<uint16_t> hY0(M * N), hY_r(M * N), hY_b(M * N);
    std::vector<uint16_t> hYmm_r(M * N), hYmm_b(M * N);
    const uint32_t kTSentinelBits = 0x7fc01234u;
    float kTSentinel = 0.0f;
    std::memcpy(&kTSentinel, &kTSentinelBits, 4);
    std::vector<float> hT_r(M * R, kTSentinel), hT_b(M * R, kTSentinel);
    std::vector<float> hScale(S * N, 0.0f);
    std::vector<int32_t> hSlot = { -1, 0, 1, -1, 2, 0, 1, 2 };

    for (auto& v : hA)  v = rad_f32_to_bf16(rand_f32(0.5f));
    for (auto& v : hLa) v = rad_f32_to_bf16(rand_f32(0.25f));
    for (auto& v : hLb) v = rad_f32_to_bf16(rand_f32(0.25f));
    for (auto& v : hY0) v = rad_f32_to_bf16(rand_f32(1.0f));
    /* Seed base rows (m=0, m=3) of Y with -0.0 (0x8000) to assert bit-exact immutability. */
    for (int64_t n = 0; n < N; ++n) {
        hY0[0 * N + n] = 0x8000u;
        hY0[3 * N + n] = 0x8000u;
    }
    for (int64_t sl = 0; sl < S; ++sl) {
        for (int64_t n = 0; n < N; ++n) {
            hScale[sl * N + n] = (n < (sl + 1) * 16) ? (0.125f * static_cast<float>(sl + 1)) : 0.0f;
        }
    }

    RadParam pS[] = { P_I("M", M), P_I("K", K), P_I("R", R), P_I("S", S), P_I("group", 0), P_S("dtype", "bf16") };
    RadTensor null_t {};
    RadTensor rtS[] = {
        make_2d(hA.data(), RAD_BF16, M, K),
        null_t,
        make_1d(hSlot.data(), RAD_I32, M),
        make_3d(hLa.data(), RAD_BF16, S, R, K),
        make_2d(hT_r.data(), RAD_F32, M, R),
    };
    RadArgs raS { rtS, 5, pS, 6, nullptr, 0, nullptr, 0, 1, -1, 0 };
    bool okS = launch_ref_ok(ref, "lora_shrink", raS);

    hY_r = hY0;
    RadParam pE[] = { P_I("M", M), P_I("N", N), P_I("R", R), P_I("S", S), P_S("dtype", "bf16") };
    RadTensor rtE[] = {
        make_2d(hT_r.data(), RAD_F32, M, R),
        make_1d(hSlot.data(), RAD_I32, M),
        make_3d(hLb.data(), RAD_BF16, S, N, R),
        make_2d(hScale.data(), RAD_F32, S, N),
        make_2d(hY_r.data(), RAD_BF16, M, N),
    };
    RadArgs raE { rtE, 5, pE, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
    bool okE = launch_ref_ok(ref, "lora_expand", raE);

    hYmm_r = hY0;
    RadTensor rtEmm[] = {
        make_2d(hT_r.data(), RAD_F32, M, R),
        make_1d(hSlot.data(), RAD_I32, M),
        make_3d(hLb.data(), RAD_BF16, S, N, R),
        make_2d(hScale.data(), RAD_F32, S, N),
        make_2d(hYmm_r.data(), RAD_BF16, M, N),
    };
    RadArgs raEmm { rtEmm, 5, pE, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
    bool okEmm = launch_ref_ok(ref, "lora_expand_mm", raEmm);

    if (g_dry_run) {
        report("bw_lora_shrink[dry]", "lora_shrink", okS, 0.0, 0.0);
        report("bw_lora_expand[dry]", "lora_expand", okE, 0.0, 0.0);
        report("bw_lora_expand_mm[dry]", "lora_expand_mm", okEmm, 0.0, 0.0);
        return;
    }

    DevBuf dA(hA.size() * 2), dSlot(hSlot.size() * 4), dLa(hLa.size() * 2), dT(hT_b.size() * 4),
           dLb(hLb.size() * 2), dScale(hScale.size() * 4), dY(hY0.size() * 2);
    okS = okS && dA.upload(hA.data()) && dSlot.upload(hSlot.data()) && dLa.upload(hLa.data()) && dT.upload(hT_b.data());
    RadTensor btS[] = {
        make_2d(dA.ptr, RAD_BF16, M, K),
        null_t,
        make_1d(dSlot.ptr, RAD_I32, M),
        make_3d(dLa.ptr, RAD_BF16, S, R, K),
        make_2d(dT.ptr, RAD_F32, M, R),
    };
    RadArgs baS { btS, 5, pS, 6, nullptr, 0, nullptr, 0, 1, -1, 0 };
    okS = okS && launch_bw_ok(bw, "bw_lora_shrink", baS, s) && dT.download(hT_b.data());
    double max_t_err = 0.0;
    bool base_t_ok = true;
    bool active_t_ok = true;
    for (int64_t m = 0; m < M; ++m) {
        const bool is_base = (hSlot[m] < 0 || hSlot[m] >= S);
        for (int64_t j = 0; j < R; ++j) {
            const int64_t idx = m * R + j;
            if (is_base) {
                uint32_t rb = 0, bb = 0;
                std::memcpy(&rb, &hT_r[idx], 4);
                std::memcpy(&bb, &hT_b[idx], 4);
                if (rb != kTSentinelBits || bb != kTSentinelBits) base_t_ok = false;
            } else {
                if (!std::isfinite(hT_r[idx]) || !std::isfinite(hT_b[idx])) {
                    active_t_ok = false;
                } else {
                    const double d = std::fabs(static_cast<double>(hT_r[idx]) - static_cast<double>(hT_b[idx]));
                    if (d > max_t_err) max_t_err = d;
                }
            }
        }
    }
    report("bw_lora_shrink", "lora_shrink", okS && base_t_ok && active_t_ok && max_t_err <= 2e-3,
           (base_t_ok && active_t_ok) ? max_t_err : 99.0, 2e-3);

    okE = okE && dT.upload(hT_r.data()) && dLb.upload(hLb.data()) && dScale.upload(hScale.data()) && dY.upload(hY0.data());
    RadTensor btE[] = {
        make_2d(dT.ptr, RAD_F32, M, R),
        make_1d(dSlot.ptr, RAD_I32, M),
        make_3d(dLb.ptr, RAD_BF16, S, N, R),
        make_2d(dScale.ptr, RAD_F32, S, N),
        make_2d(dY.ptr, RAD_BF16, M, N),
    };
    RadArgs baE { btE, 5, pE, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
    okE = okE && launch_bw_ok(bw, "bw_lora_expand", baE, s) && dY.download(hY_b.data());
    bool base_y_ok = true;
    for (int64_t n = 0; n < N; ++n) {
        if (hY_b[0 * N + n] != 0x8000u || hY_b[3 * N + n] != 0x8000u) base_y_ok = false;
    }
    const double errE = base_y_ok ? bf16_ulp_check(hY_r, hY_b, 2.0, 5e-3) : 99.0;
    report("bw_lora_expand", "lora_expand", okE && base_y_ok && errE <= 1.0, errE, 1.0);

    okEmm = okEmm && dY.upload(hY0.data());
    okEmm = okEmm && launch_bw_ok(bw, "bw_lora_expand_mm", baE, s) && dY.download(hYmm_b.data());
    bool base_ymm_ok = true;
    for (int64_t n = 0; n < N; ++n) {
        if (hYmm_b[0 * N + n] != 0x8000u || hYmm_b[3 * N + n] != 0x8000u) base_ymm_ok = false;
    }
    const double errEmm = base_ymm_ok ? bf16_ulp_check(hYmm_r, hYmm_b, 2.0, 5e-3) : 99.0;
    report("bw_lora_expand_mm", "lora_expand_mm", okEmm && base_ymm_ok && errEmm <= 1.0, errEmm, 1.0);
}

/* ================================================================== 15. Multi-GPU Collectives */
void test_collectives(const LoadedPlugin& bw, const LoadedPlugin& ref, cudaStream_t /*s*/) {
    /* Validate catalogue metadata, exact opd_shape descriptors, ar_rmsnorm replaces chains,
     * and (in live GPU mode) real multi-rank single-GPU loopback launches + negative-path
     * init/launch/fini guards across every one of the 20 registered collective kernels. */
    auto parse_world = [](const char* name) -> int {
        if (!name) return 0;
        if (std::strstr(name, "2rank")) return 2;
        if (std::strstr(name, "3rank")) return 3;
        if (std::strstr(name, "4rank")) return 4;
        if (std::strstr(name, "8rank")) return 8;
        return 0;
    };
    auto find_fp = [](const RadFuseStep& fs, const char* key) -> const RadParam* {
        for (int i = 0; i < fs.n_p; ++i) {
            if (fs.p[i].key && std::strcmp(fs.p[i].key, key) == 0) return &fs.p[i];
        }
        return nullptr;
    };
    auto check_fp_i = [&](const RadFuseStep& fs, const char* key, int64_t want) -> bool {
        const RadParam* rp = find_fp(fs, key);
        return rp && rp->kind == RAD_P_INT && rp->ival == want;
    };
    auto check_fp_f = [&](const RadFuseStep& fs, const char* key, double want) -> bool {
        const RadParam* rp = find_fp(fs, key);
        return rp && rp->kind == RAD_P_F64 && std::fabs(rp->dval - want) <= 1e-12;
    };
    auto check_fp_s = [&](const RadFuseStep& fs, const char* key, const char* want) -> bool {
        const RadParam* rp = find_fp(fs, key);
        return rp && rp->kind == RAD_P_STR && rp->sval && std::strcmp(rp->sval, want) == 0;
    };

    /* Reference helper: exact ascending-rank FP32 sum narrowed to BF16. */
    auto ref_sum_bf16 = [](const std::vector<std::vector<uint16_t>>& xs, size_t n) {
        std::vector<uint16_t> out(n);
        for (size_t i = 0; i < n; ++i) {
            float acc = 0.0f;
            for (const auto& r : xs) acc += rad_bf16_to_f32(r[i]);
            out[i] = rad_f32_to_bf16(acc);
        }
        return out;
    };

    int n_ar = 0, n_ar_rms = 0, n_ag = 0;
    bool ar_ok = true, ar_rms_ok = true, ag_ok = true;
    int64_t next_group = 90000;
    (void)next_group;

    /* Validate unfused reference oracle (add + rmsnorm) via libref in both dry-run and GPU modes. */
    const int64_t kM = 1, kN = 32;
    std::vector<uint16_t> hres0(static_cast<size_t>(kM * kN));
    std::vector<float>    hw_f32(static_cast<size_t>(kN));
    for (size_t i = 0; i < hres0.size(); ++i) hres0[i] = rad_f32_to_bf16(rand_f32(1.0f));
    for (size_t i = 0; i < hw_f32.size(); ++i) hw_f32[i] = 0.75f + 0.02f * static_cast<float>(i);

    for (int i = 0; i < bw.kernel_count(); ++i) {
        const RadKernelInfo* k = bw.kernel_at(i);
        if (!k || !k->family || std::strcmp(k->family, "ar") != 0) continue;
        const int world = parse_world(k->name);
        if (world == 0 || !k->init || !k->fini || !k->launch || !k->opd_shape) {
            if (std::strcmp(k->op, "all_reduce") == 0) ar_ok = false;
            else if (std::strcmp(k->op, "all_gather") == 0) ag_ok = false;
            else ar_rms_ok = false;
            continue;
        }

        if (std::strcmp(k->op, "all_reduce") == 0) {
            ++n_ar;
            bool row_ok = true;
            RadParam ps[] = { P_I("world_size", world), P_I("numel", 256), P_S("dtype", "bf16"), P_I("exact", 1) };
            for (int opd = 0; opd < 2; ++opd) {
                RadOpdDesc d {};
                if (k->opd_shape(ps, 4, opd, &d) != RAD_OK ||
                    d.dtype != RAD_BF16 || d.rank != 1 || d.shape[0] != 256)
                    row_ok = false;
            }

            if (!g_dry_run) {
#if defined(RAD_HAVE_CUDA) && RAD_HAVE_CUDA
                /* Non-blocking negative-path guards (all fail before rv_barrier). */
                k->fini(nullptr);
                void* bad_inst = reinterpret_cast<void*>(0x1);
                RadParam p_bad_ws[] = { P_I("world_size", world + 1), P_I("numel", 128), P_S("dtype", "bf16"), P_I("exact", 1) };
                if (k->init(p_bad_ws, 4, 0, world, &bad_inst) != RAD_E_SHAPE || bad_inst != nullptr) row_ok = false;
                RadParam p_bad_dt[] = { P_I("world_size", world), P_I("numel", 128), P_S("dtype", "i32"), P_I("exact", 1) };
                if (k->init(p_bad_dt, 4, 0, world, &bad_inst) != RAD_E_DTYPE || bad_inst != nullptr) row_ok = false;
                RadArgs a_null { nullptr, 0, ps, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
                if (k->launch(&a_null, nullptr) != RAD_E_STATE) row_ok = false;

                /* Live multi-rank single-GPU loopback:
                 * numel=128 BF16 => 256B = 16 int4s (>= max world=8 so twoshot runs its real
                 * reduce-scatter+all-gather kernel; work_blocks=1 => 1 CTA/rank, max 8 CTAs). */
                const int64_t numel = 128;
                const int64_t group = ++next_group;
                RadParam pi[] = { P_I("world_size", world), P_I("numel", numel), P_S("dtype", "bf16"),
                                  P_I("exact", 1), P_I("tp_group", group) };
                std::vector<void*> insts(static_cast<size_t>(world), nullptr);
                std::vector<int>   rcs(static_cast<size_t>(world), RAD_E_STATE);
                std::vector<std::thread> ths;
                ths.reserve(static_cast<size_t>(world));
                for (int r = 0; r < world; ++r) {
                    ths.emplace_back([&, r]() {
                        if (cudaSetDevice(0) != cudaSuccess) { rcs[static_cast<size_t>(r)] = RAD_E_DEVICE; return; }
                        rcs[static_cast<size_t>(r)] = k->init(pi, 5, r, world, &insts[static_cast<size_t>(r)]);
                    });
                }
                for (auto& t : ths) t.join();
                bool init_ok = true;
                for (int r = 0; r < world; ++r) {
                    if (rcs[static_cast<size_t>(r)] != RAD_OK || !insts[static_cast<size_t>(r)]) init_ok = false;
                }
                row_ok = row_ok && init_ok;

                if (init_ok) {
                    std::vector<cudaStream_t> sts(static_cast<size_t>(world), nullptr);
                    bool st_ok = true;
                    for (int r = 0; r < world; ++r) {
                        if (cudaStreamCreateWithFlags(&sts[static_cast<size_t>(r)], cudaStreamNonBlocking) != cudaSuccess)
                            st_ok = false;
                    }
                    std::vector<std::vector<uint16_t>> hx(static_cast<size_t>(world), std::vector<uint16_t>(static_cast<size_t>(numel)));
                    std::deque<DevBuf> dx, dy;
                    for (int r = 0; r < world; ++r) {
                        for (int64_t j = 0; j < numel; ++j)
                            hx[static_cast<size_t>(r)][static_cast<size_t>(j)] = rad_f32_to_bf16(rand_f32(1.5f));
                        dx.emplace_back(static_cast<size_t>(numel) * 2);
                        dy.emplace_back(static_cast<size_t>(numel) * 2);
                        st_ok = st_ok && dx.back().upload(hx[static_cast<size_t>(r)].data());
                    }
                    const std::vector<uint16_t> expected = ref_sum_bf16(hx, static_cast<size_t>(numel));
                    bool launch_ok = st_ok;
                    if (st_ok) {
                        for (int r = 0; r < world; ++r) {
                            RadTensor bt[] = {
                                make_1d(dx[static_cast<size_t>(r)].ptr, RAD_BF16, numel),
                                make_1d(dy[static_cast<size_t>(r)].ptr, RAD_BF16, numel),
                            };
                            RadArgs ba { bt, 2, pi, 5, nullptr, 0, insts[static_cast<size_t>(r)], 0, 1, -1, 0 };
                            if (k->launch(&ba, sts[static_cast<size_t>(r)]) != RAD_OK) launch_ok = false;
                        }
                        for (int r = 0; r < world; ++r) {
                            if (cudaStreamSynchronize(sts[static_cast<size_t>(r)]) != cudaSuccess) launch_ok = false;
                        }
                    }
                    if (launch_ok) {
                        for (int r = 0; r < world; ++r) {
                            std::vector<uint16_t> hy(static_cast<size_t>(numel));
                            if (!dy[static_cast<size_t>(r)].download(hy.data()) || hy != expected) launch_ok = false;
                        }
                    }
                    /* Also exercise scalar fallback path (non-16B-aligned count) on 2-rank oneshot
                     * with fresh per-rank inputs so a silent no-op cannot match the prior output. */
                    if (launch_ok && world == 2 && std::strstr(k->name, "oneshot") != nullptr) {
                        const int64_t n_sc = 13;
                        std::vector<std::vector<uint16_t>> hx_sc(static_cast<size_t>(world),
                                                                 std::vector<uint16_t>(static_cast<size_t>(numel), 0));
                        for (int r = 0; r < world; ++r) {
                            for (int64_t j = 0; j < n_sc; ++j)
                                hx_sc[static_cast<size_t>(r)][static_cast<size_t>(j)] = rad_f32_to_bf16(rand_f32(2.0f));
                            if (!dx[static_cast<size_t>(r)].upload(hx_sc[static_cast<size_t>(r)].data())) launch_ok = false;
                        }
                        const std::vector<uint16_t> exp_sc = ref_sum_bf16(hx_sc, static_cast<size_t>(n_sc));
                        if (launch_ok) {
                            for (int r = 0; r < world; ++r) {
                                RadTensor bt[] = {
                                    make_1d(dx[static_cast<size_t>(r)].ptr, RAD_BF16, n_sc),
                                    make_1d(dy[static_cast<size_t>(r)].ptr, RAD_BF16, n_sc),
                                };
                                RadArgs ba { bt, 2, pi, 5, nullptr, 0, insts[static_cast<size_t>(r)], 0, 1, -1, 0 };
                                if (k->launch(&ba, sts[static_cast<size_t>(r)]) != RAD_OK) launch_ok = false;
                            }
                            for (int r = 0; r < world; ++r) {
                                if (cudaStreamSynchronize(sts[static_cast<size_t>(r)]) != cudaSuccess) launch_ok = false;
                            }
                            for (int r = 0; r < world; ++r) {
                                std::vector<uint16_t> hy(static_cast<size_t>(numel));
                                if (!dy[static_cast<size_t>(r)].download(hy.data())) { launch_ok = false; continue; }
                                for (int64_t j = 0; j < n_sc; ++j) {
                                    if (hy[static_cast<size_t>(j)] != exp_sc[static_cast<size_t>(j)]) launch_ok = false;
                                }
                            }
                        }
                    }
                    row_ok = row_ok && launch_ok;
                    for (int r = 0; r < world; ++r) {
                        if (sts[static_cast<size_t>(r)]) cudaStreamDestroy(sts[static_cast<size_t>(r)]);
                    }
                }
                for (int r = 0; r < world; ++r) {
                    if (insts[static_cast<size_t>(r)]) k->fini(insts[static_cast<size_t>(r)]);
                }
                if (row_ok) g_tested_kernels.insert(k->name);
#endif
            }
            if (!row_ok) ar_ok = false;
        } else if (std::strcmp(k->op, "ar_rmsnorm") == 0) {
            ++n_ar_rms;
            bool row_ok = true;
            RadParam p[] = { P_I("M", 4), P_I("n", 256), P_F("eps", 1e-6),
                             P_I("world_size", world), P_S("dtype", "bf16") };
            for (int opd = 0; opd < 4; ++opd) {
                RadOpdDesc d {};
                if (k->opd_shape(p, 5, opd, &d) != RAD_OK) { row_ok = false; continue; }
                if (opd == 2) {
                    if (d.dtype != RAD_F32 || d.rank != 1 || d.shape[0] != 256) row_ok = false;
                } else {
                    if (d.dtype != RAD_BF16 || d.rank != 2 || d.shape[0] != 4 || d.shape[1] != 256) row_ok = false;
                }
            }
            if (!k->replaces) {
                row_ok = false;
            } else {
                RadFuseStep fs {};
                /* Without residual (present mask 0b1101): 2 steps (all_reduce, rmsnorm). */
                if (k->replaces(p, 5, 0xDu, 0, &fs) != RAD_OK || std::strcmp(fs.op, "all_reduce") != 0 ||
                    fs.n_from != 2 || fs.from[0] != 0 || fs.from[1] != RAD_FUSE_NONE ||
                    !check_fp_i(fs, "world_size", world) || !check_fp_i(fs, "numel", 1024) ||
                    !check_fp_i(fs, "exact", 1) || !check_fp_s(fs, "dtype", "bf16"))
                    row_ok = false;
                if (k->replaces(p, 5, 0xDu, 1, &fs) != RAD_OK || std::strcmp(fs.op, "rmsnorm") != 0 ||
                    fs.n_from != 3 || fs.from[0] != 0 || fs.from[1] != 2 || fs.from[2] != 3 ||
                    !check_fp_i(fs, "M", 4) || !check_fp_i(fs, "n", 256) ||
                    !check_fp_f(fs, "eps", 1e-6) || !check_fp_s(fs, "dtype", "bf16"))
                    row_ok = false;
                if (k->replaces(p, 5, 0xDu, 2, &fs) != RAD_E_NOTFOUND)
                    row_ok = false;
                /* With residual (present mask 0b1111): 3 steps (all_reduce, add, rmsnorm). */
                if (k->replaces(p, 5, 0xFu, 0, &fs) != RAD_OK || std::strcmp(fs.op, "all_reduce") != 0 ||
                    fs.n_from != 2 || fs.from[0] != 0 || fs.from[1] != RAD_FUSE_NONE ||
                    !check_fp_i(fs, "world_size", world) || !check_fp_i(fs, "numel", 1024))
                    row_ok = false;
                if (k->replaces(p, 5, 0xFu, 1, &fs) != RAD_OK || std::strcmp(fs.op, "add") != 0 ||
                    fs.n_from != 3 || fs.from[0] != 0 || fs.from[1] != 1 || fs.from[2] != 1 ||
                    !check_fp_i(fs, "M", 4) || !check_fp_i(fs, "n", 256) || !check_fp_s(fs, "dtype", "bf16"))
                    row_ok = false;
                if (k->replaces(p, 5, 0xFu, 2, &fs) != RAD_OK || std::strcmp(fs.op, "rmsnorm") != 0 ||
                    fs.n_from != 3 || fs.from[0] != 1 || fs.from[1] != 2 || fs.from[2] != 3 ||
                    !check_fp_i(fs, "M", 4) || !check_fp_i(fs, "n", 256) ||
                    !check_fp_f(fs, "eps", 1e-6) || !check_fp_s(fs, "dtype", "bf16"))
                    row_ok = false;
                if (k->replaces(p, 5, 0xFu, 3, &fs) != RAD_E_NOTFOUND)
                    row_ok = false;
            }

            /* Build per-rank inputs and unfused reference (ascending-rank sum + libref add + libref rmsnorm). */
            std::vector<std::vector<uint16_t>> hx(static_cast<size_t>(world), std::vector<uint16_t>(static_cast<size_t>(kM * kN)));
            for (int r = 0; r < world; ++r) {
                for (size_t j = 0; j < hx[static_cast<size_t>(r)].size(); ++j)
                    hx[static_cast<size_t>(r)][j] = rad_f32_to_bf16(rand_f32(1.0f));
            }
            const std::vector<uint16_t> red_ref = ref_sum_bf16(hx, static_cast<size_t>(kM * kN));
            std::vector<uint16_t> res_ref = hres0;
            std::vector<uint16_t> y_ref(static_cast<size_t>(kM * kN), 0);
            {
                RadParam pa[] = { P_I("M", kM), P_I("n", kN), P_S("dtype", "bf16") };
                RadTensor ta[] = {
                    make_2d(const_cast<uint16_t*>(red_ref.data()), RAD_BF16, kM, kN),
                    make_2d(res_ref.data(), RAD_BF16, kM, kN),
                    make_2d(res_ref.data(), RAD_BF16, kM, kN),
                };
                RadArgs ra_add { ta, 3, pa, 3, nullptr, 0, nullptr, 0, 1, -1, 0 };
                RadParam pr[] = { P_I("M", kM), P_I("n", kN), P_F("eps", 1e-6), P_S("dtype", "bf16") };
                RadTensor tr[] = {
                    make_2d(res_ref.data(), RAD_BF16, kM, kN),
                    make_1d(hw_f32.data(), RAD_F32, kN),
                    make_2d(y_ref.data(), RAD_BF16, kM, kN),
                };
                RadArgs ra_rms { tr, 3, pr, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
                if (!launch_ref_ok(ref, "add", ra_add) || !launch_ref_ok(ref, "rmsnorm", ra_rms))
                    row_ok = false;
            }

            if (!g_dry_run) {
#if defined(RAD_HAVE_CUDA) && RAD_HAVE_CUDA
                /* Non-blocking negative-path guards (all fail before rv_barrier). */
                k->fini(nullptr);
                void* bad_inst = reinterpret_cast<void*>(0x1);
                RadParam p_bad_ws[] = { P_I("M", kM), P_I("n", kN), P_F("eps", 1e-6),
                                        P_I("world_size", world + 1), P_S("dtype", "bf16") };
                if (k->init(p_bad_ws, 5, 0, world, &bad_inst) != RAD_E_SHAPE || bad_inst != nullptr) row_ok = false;
                RadArgs a_null { nullptr, 0, p, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
                if (k->launch(&a_null, nullptr) != RAD_E_STATE) row_ok = false;

                /* Live multi-rank single-GPU loopback (M=1, n=32 => 1 CTA/rank, max 8 CTAs). */
                const int64_t group = ++next_group;
                RadParam pi[] = { P_I("M", kM), P_I("n", kN), P_F("eps", 1e-6),
                                  P_I("world_size", world), P_S("dtype", "bf16"),
                                  P_I("tp_group", group) };
                std::vector<void*> insts(static_cast<size_t>(world), nullptr);
                std::vector<int>   rcs(static_cast<size_t>(world), RAD_E_STATE);
                std::vector<std::thread> ths;
                ths.reserve(static_cast<size_t>(world));
                for (int r = 0; r < world; ++r) {
                    ths.emplace_back([&, r]() {
                        if (cudaSetDevice(0) != cudaSuccess) { rcs[static_cast<size_t>(r)] = RAD_E_DEVICE; return; }
                        rcs[static_cast<size_t>(r)] = k->init(pi, static_cast<int>(sizeof(pi) / sizeof(pi[0])), r, world, &insts[static_cast<size_t>(r)]);
                    });
                }
                for (auto& t : ths) t.join();
                bool init_ok = true;
                for (int r = 0; r < world; ++r) {
                    if (rcs[static_cast<size_t>(r)] != RAD_OK || !insts[static_cast<size_t>(r)]) init_ok = false;
                }
                row_ok = row_ok && init_ok;

                if (init_ok) {
                    std::vector<cudaStream_t> sts(static_cast<size_t>(world), nullptr);
                    bool st_ok = true;
                    for (int r = 0; r < world; ++r) {
                        if (cudaStreamCreateWithFlags(&sts[static_cast<size_t>(r)], cudaStreamNonBlocking) != cudaSuccess)
                            st_ok = false;
                    }
                    DevBuf dw(hw_f32.size() * 4);
                    st_ok = st_ok && dw.upload(hw_f32.data());
                    std::deque<DevBuf> dx, dres, dy;
                    for (int r = 0; r < world; ++r) {
                        dx.emplace_back(static_cast<size_t>(kM * kN) * 2);
                        dres.emplace_back(static_cast<size_t>(kM * kN) * 2);
                        dy.emplace_back(static_cast<size_t>(kM * kN) * 2);
                        st_ok = st_ok && dx.back().upload(hx[static_cast<size_t>(r)].data()) &&
                                         dres.back().upload(hres0.data());
                    }
                    bool launch_ok = st_ok;
                    if (st_ok) {
                        for (int r = 0; r < world; ++r) {
                            RadTensor bt[] = {
                                make_2d(dx[static_cast<size_t>(r)].ptr, RAD_BF16, kM, kN),
                                make_2d(dres[static_cast<size_t>(r)].ptr, RAD_BF16, kM, kN),
                                make_1d(dw.ptr, RAD_F32, kN),
                                make_2d(dy[static_cast<size_t>(r)].ptr, RAD_BF16, kM, kN),
                            };
                            RadArgs ba { bt, 4, pi, static_cast<int>(sizeof(pi) / sizeof(pi[0])), nullptr, 0, insts[static_cast<size_t>(r)], 0, 1, -1, 0 };
                            if (k->launch(&ba, sts[static_cast<size_t>(r)]) != RAD_OK) launch_ok = false;
                        }
                        for (int r = 0; r < world; ++r) {
                            if (cudaStreamSynchronize(sts[static_cast<size_t>(r)]) != cudaSuccess) launch_ok = false;
                        }
                    }
                    if (launch_ok) {
                        for (int r = 0; r < world; ++r) {
                            std::vector<uint16_t> hx_out(static_cast<size_t>(kM * kN));
                            std::vector<uint16_t> hres_out(static_cast<size_t>(kM * kN));
                            std::vector<uint16_t> hy_out(static_cast<size_t>(kM * kN));
                            if (!dx[static_cast<size_t>(r)].download(hx_out.data()) ||
                                !dres[static_cast<size_t>(r)].download(hres_out.data()) ||
                                !dy[static_cast<size_t>(r)].download(hy_out.data()) ||
                                hx_out != red_ref || hres_out != res_ref ||
                                bf16_ulp_check(y_ref, hy_out, 1.0, 1e-4) > 1.0)
                                launch_ok = false;
                        }
                    }
                    row_ok = row_ok && launch_ok;
                    for (int r = 0; r < world; ++r) {
                        if (sts[static_cast<size_t>(r)]) cudaStreamDestroy(sts[static_cast<size_t>(r)]);
                    }
                }
                for (int r = 0; r < world; ++r) {
                    if (insts[static_cast<size_t>(r)]) k->fini(insts[static_cast<size_t>(r)]);
                }
                if (row_ok) g_tested_kernels.insert(k->name);
#endif
            }
            if (!row_ok) ar_rms_ok = false;
        } else if (std::strcmp(k->op, "all_gather") == 0) {
            ++n_ag;
            bool row_ok = true;
            for (const auto& dt_pair : std::vector<std::pair<const char*, uint32_t>>{
                     { "bf16", RAD_BF16 }, { "f32", RAD_F32 }, { "i32", RAD_I32 }, { "i8", RAD_I8 } }) {
                RadParam ps[] = { P_I("world_size", world), P_I("numel", 256), P_S("dtype", dt_pair.first) };
                RadOpdDesc d0 {}, d1 {};
                if (k->opd_shape(ps, 3, 0, &d0) != RAD_OK || d0.dtype != dt_pair.second ||
                    d0.rank != 1 || d0.shape[0] != 256)
                    row_ok = false;
                if (k->opd_shape(ps, 3, 1, &d1) != RAD_OK || d1.dtype != dt_pair.second ||
                    d1.rank != 1 || d1.shape[0] != 256 * world)
                    row_ok = false;
            }
            /* Validate libref all_gather oracle (world=1 pass-through sanity in dry-run). */
            if (n_ag == 1) {
                std::vector<int32_t> gx(16), gy(16, 0);
                for (int j = 0; j < 16; ++j) gx[static_cast<size_t>(j)] = 100 + j;
                RadParam rp[] = { P_I("world_size", 1), P_I("numel", 16), P_S("dtype", "i32"), P_I("row", 4) };
                RadTensor rt[] = { make_1d(gx.data(), RAD_I32, 16), make_1d(gy.data(), RAD_I32, 16) };
                RadArgs ra { rt, 2, rp, 4, nullptr, 0, nullptr, 0, 1, 0, 1 };
                row_ok = row_ok && launch_ref_ok(ref, "all_gather", ra) && (gx == gy);
            }

            /* Pre-launch init/launch validation runs even in --cpu-dry-run when real libbw.so is
             * loaded (all rejected calls return before touching CUDA; stubs return RAD_E_UNSUPPORTED). */
            if (k->init && k->fini && k->launch) {
                RadParam p_null[] = { P_I("world_size", world), P_I("numel", 128), P_S("dtype", "f32") };
                RadArgs a_null { nullptr, 0, p_null, 3, nullptr, 0, nullptr, 0, 1, -1, 0 };
                const int lrc = k->launch(&a_null, nullptr);
                if (lrc != RAD_E_UNSUPPORTED) {
                    k->fini(nullptr);
                    if (lrc != RAD_E_STATE) row_ok = false;
                    void* bad_inst = reinterpret_cast<void*>(0x1);
                    RadParam p_bad_ws[] = { P_I("world_size", world + 1), P_I("numel", 128), P_S("dtype", "f32") };
                    if (k->init(p_bad_ws, 3, 0, world, &bad_inst) != RAD_E_SHAPE || bad_inst != nullptr) row_ok = false;
                    bad_inst = reinterpret_cast<void*>(0x1);
                    RadParam p_bad_dt[] = { P_I("world_size", world), P_I("numel", 128), P_S("dtype", "fp8_e4m3") };
                    if (k->init(p_bad_dt, 3, 0, world, &bad_inst) != RAD_E_DTYPE || bad_inst != nullptr) row_ok = false;
                    bad_inst = reinterpret_cast<void*>(0x1);
                    RadParam p_bad_u32[] = { P_I("world_size", world), P_I("numel", 0), P_S("dtype", "u32") };
                    if (k->init(p_bad_u32, 3, 0, world, &bad_inst) != RAD_E_INVAL || bad_inst != nullptr) row_ok = false;
                    bad_inst = reinterpret_cast<void*>(0x1);
                    RadParam p_bad_i8[]  = { P_I("world_size", world), P_I("numel", 0), P_S("dtype", "i8") };
                    if (k->init(p_bad_i8, 3, 0, world, &bad_inst) != RAD_E_INVAL || bad_inst != nullptr) row_ok = false;
                }
            }

            if (!g_dry_run) {
#if defined(RAD_HAVE_CUDA) && RAD_HAVE_CUDA
                k->fini(nullptr);
                void* bad_inst = reinterpret_cast<void*>(0x1);
                RadParam p_bad_ws[] = { P_I("world_size", world + 1), P_I("numel", 128), P_S("dtype", "f32") };
                if (k->init(p_bad_ws, 3, 0, world, &bad_inst) != RAD_E_SHAPE || bad_inst != nullptr) row_ok = false;
                RadParam p_bad_dt[] = { P_I("world_size", world), P_I("numel", 128), P_S("dtype", "fp8_e4m3") };
                if (k->init(p_bad_dt, 3, 0, world, &bad_inst) != RAD_E_DTYPE || bad_inst != nullptr) row_ok = false;
                RadParam ps0[] = { P_I("world_size", world), P_I("numel", 128), P_S("dtype", "f32") };
                RadArgs a_null { nullptr, 0, ps0, 3, nullptr, 0, nullptr, 0, 1, -1, 0 };
                if (k->launch(&a_null, nullptr) != RAD_E_STATE) row_ok = false;

                /* Multi-rank single-GPU loopback: flat + row-interleaved (f32, numel=64, row=16)
                 * + unaligned byte fallback (numel=13, row=0). */
                const int64_t numel = 64, row_w = 16;
                const int64_t group = ++next_group;
                RadParam pi[] = { P_I("world_size", world), P_I("numel", numel), P_S("dtype", "f32"),
                                  P_I("tp_group", group) };
                std::vector<void*> insts(static_cast<size_t>(world), nullptr);
                std::vector<int>   rcs(static_cast<size_t>(world), RAD_E_STATE);
                std::vector<std::thread> ths;
                for (int r = 0; r < world; ++r) {
                    ths.emplace_back([&, r]() {
                        if (cudaSetDevice(0) != cudaSuccess) { rcs[static_cast<size_t>(r)] = RAD_E_DEVICE; return; }
                        rcs[static_cast<size_t>(r)] = k->init(pi, 4, r, world, &insts[static_cast<size_t>(r)]);
                    });
                }
                for (auto& t : ths) t.join();
                bool init_ok = true;
                for (int r = 0; r < world; ++r)
                    if (rcs[static_cast<size_t>(r)] != RAD_OK || !insts[static_cast<size_t>(r)]) init_ok = false;
                row_ok = row_ok && init_ok;

                if (init_ok) {
                    std::vector<cudaStream_t> sts(static_cast<size_t>(world), nullptr);
                    bool st_ok = true;
                    for (int r = 0; r < world; ++r)
                        if (cudaStreamCreateWithFlags(&sts[static_cast<size_t>(r)], cudaStreamNonBlocking) != cudaSuccess)
                            st_ok = false;
                    std::vector<std::vector<float>> hx(static_cast<size_t>(world), std::vector<float>(static_cast<size_t>(numel)));
                    std::deque<DevBuf> dx, dy;
                    for (int r = 0; r < world; ++r) {
                        for (int64_t j = 0; j < numel; ++j)
                            hx[static_cast<size_t>(r)][static_cast<size_t>(j)] = static_cast<float>(r * 1000 + j);
                        dx.emplace_back(static_cast<size_t>(numel) * 4);
                        dy.emplace_back(static_cast<size_t>(numel * world) * 4);
                        st_ok = st_ok && dx.back().upload(hx[static_cast<size_t>(r)].data());
                    }
                    bool launch_ok = st_ok;
                    /* 1. Aliasing guard: x == y must return RAD_E_INVAL. */
                    if (launch_ok) {
                        RadTensor ba_t[] = { make_1d(dx[0].ptr, RAD_F32, numel), make_1d(dx[0].ptr, RAD_F32, numel * world) };
                        RadArgs ba_a { ba_t, 2, pi, 4, nullptr, 0, insts[0], 0, 1, 0, world };
                        if (k->launch(&ba_a, sts[0]) != RAD_E_INVAL) launch_ok = false;
                    }
                    /* 2. Flat concatenation (row=0). */
                    if (launch_ok) {
                        for (int r = 0; r < world; ++r) {
                            RadTensor bt[] = { make_1d(dx[static_cast<size_t>(r)].ptr, RAD_F32, numel),
                                               make_1d(dy[static_cast<size_t>(r)].ptr, RAD_F32, numel * world) };
                            RadArgs ba { bt, 2, pi, 4, nullptr, 0, insts[static_cast<size_t>(r)], 0, 1, r, world };
                            if (k->launch(&ba, sts[static_cast<size_t>(r)]) != RAD_OK) launch_ok = false;
                        }
                        for (int r = 0; r < world; ++r)
                            if (cudaStreamSynchronize(sts[static_cast<size_t>(r)]) != cudaSuccess) launch_ok = false;
                        for (int r = 0; r < world && launch_ok; ++r) {
                            std::vector<float> hy(static_cast<size_t>(numel * world));
                            if (!dy[static_cast<size_t>(r)].download(hy.data())) { launch_ok = false; break; }
                            for (int rr = 0; rr < world; ++rr)
                                for (int64_t j = 0; j < numel; ++j)
                                    if (hy[static_cast<size_t>(rr * numel + j)] != hx[static_cast<size_t>(rr)][static_cast<size_t>(j)])
                                        launch_ok = false;
                        }
                    }
                    /* 3. Row-interleaved (row=16 -> 4 rows of [world][16]). */
                    if (launch_ok) {
                        RadParam pir[] = { P_I("world_size", world), P_I("numel", numel), P_S("dtype", "f32"),
                                           P_I("row", row_w), P_I("tp_group", group) };
                        for (int r = 0; r < world; ++r) {
                            RadTensor bt[] = { make_2d(dx[static_cast<size_t>(r)].ptr, RAD_F32, numel / row_w, row_w),
                                               make_2d(dy[static_cast<size_t>(r)].ptr, RAD_F32, numel / row_w, row_w * world) };
                            RadArgs ba { bt, 2, pir, 5, nullptr, 0, insts[static_cast<size_t>(r)], 0, 1, r, world };
                            if (k->launch(&ba, sts[static_cast<size_t>(r)]) != RAD_OK) launch_ok = false;
                        }
                        for (int r = 0; r < world; ++r)
                            if (cudaStreamSynchronize(sts[static_cast<size_t>(r)]) != cudaSuccess) launch_ok = false;
                        for (int r = 0; r < world && launch_ok; ++r) {
                            std::vector<float> hy(static_cast<size_t>(numel * world));
                            if (!dy[static_cast<size_t>(r)].download(hy.data())) { launch_ok = false; break; }
                            for (int64_t ri = 0; ri < numel / row_w; ++ri)
                                for (int rr = 0; rr < world; ++rr)
                                    for (int64_t ci = 0; ci < row_w; ++ci)
                                        if (hy[static_cast<size_t>((ri * world + rr) * row_w + ci)] !=
                                            hx[static_cast<size_t>(rr)][static_cast<size_t>(ri * row_w + ci)])
                                            launch_ok = false;
                        }
                    }
                    /* 4. Non-16B byte-fallback path (numel=13, 52 bytes) + RAD_U32 on dtype="f32"
                     *    (multi-GPU vocab-parallel Sampler contract) + tail sentinel check. */
                    if (launch_ok) {
                        const int64_t n13 = 13;
                        const std::vector<float> hsent(static_cast<size_t>(numel * world), -12345.0f);
                        for (int r = 0; r < world; ++r)
                            if (!dy[static_cast<size_t>(r)].upload(hsent.data())) launch_ok = false;
                        for (int r = 0; r < world && launch_ok; ++r) {
                            RadTensor bt[] = { make_1d(dx[static_cast<size_t>(r)].ptr, RAD_U32, n13),
                                               make_1d(dy[static_cast<size_t>(r)].ptr, RAD_U32, n13 * world) };
                            RadArgs ba { bt, 2, pi, 4, nullptr, 0, insts[static_cast<size_t>(r)], 0, 1, r, world };
                            if (k->launch(&ba, sts[static_cast<size_t>(r)]) != RAD_OK) launch_ok = false;
                        }
                        for (int r = 0; r < world && launch_ok; ++r)
                            if (cudaStreamSynchronize(sts[static_cast<size_t>(r)]) != cudaSuccess) launch_ok = false;
                        for (int r = 0; r < world && launch_ok; ++r) {
                            /* dy[r] holds numel * world floats; download full buffer to avoid overflow. */
                            std::vector<float> hy(static_cast<size_t>(numel * world));
                            if (!dy[static_cast<size_t>(r)].download(hy.data())) { launch_ok = false; break; }
                            for (int rr = 0; rr < world; ++rr)
                                for (int64_t j = 0; j < n13; ++j)
                                    if (hy[static_cast<size_t>(rr * n13 + j)] != hx[static_cast<size_t>(rr)][static_cast<size_t>(j)])
                                        launch_ok = false;
                            for (int64_t j = n13 * world; j < numel * world; ++j)
                                if (hy[static_cast<size_t>(j)] != -12345.0f) launch_ok = false;
                        }
                    }
                    /* 5. Mixed alignment across ranks (rank 0 +4B unaligned -> bytes_kernel,
                     *    peers 1..world-1 16B aligned -> vec_kernel) verifying identical 16B handshake. */
                    if (launch_ok) {
                        const int64_t n16 = 16; /* 64B, multiple of 16B */
                        for (int r = 0; r < world; ++r) {
                            void* yptr = (r == 0) ? static_cast<void*>(static_cast<float*>(dy[0].ptr) + 1)
                                                  : dy[static_cast<size_t>(r)].ptr;
                            RadTensor bt[] = { make_1d(dx[static_cast<size_t>(r)].ptr, RAD_F32, n16),
                                               make_1d(yptr, RAD_F32, n16 * world) };
                            RadArgs ba { bt, 2, pi, 4, nullptr, 0, insts[static_cast<size_t>(r)], 0, 1, r, world };
                            if (k->launch(&ba, sts[static_cast<size_t>(r)]) != RAD_OK) launch_ok = false;
                        }
                        for (int r = 0; r < world && launch_ok; ++r)
                            if (cudaStreamSynchronize(sts[static_cast<size_t>(r)]) != cudaSuccess) launch_ok = false;
                        for (int r = 0; r < world && launch_ok; ++r) {
                            std::vector<float> hy(static_cast<size_t>(numel * world));
                            if (!dy[static_cast<size_t>(r)].download(hy.data())) { launch_ok = false; break; }
                            const int64_t base = (r == 0) ? 1 : 0;
                            for (int rr = 0; rr < world; ++rr)
                                for (int64_t j = 0; j < n16; ++j)
                                    if (hy[static_cast<size_t>(base + rr * n16 + j)] != hx[static_cast<size_t>(rr)][static_cast<size_t>(j)])
                                        launch_ok = false;
                        }
                    }
                    /* 6. Exercise dtype codes 3 (i32) and 4 (i8, esize==1) on world==2. */
                    if (launch_ok && world == 2) {
                        for (int dt_case = 0; dt_case < 2 && launch_ok; ++dt_case) {
                            const char* dts = dt_case == 0 ? "i32" : "i8";
                            const uint32_t rdt = dt_case == 0 ? RAD_I32 : RAD_I8;
                            const int eb = dt_case == 0 ? 4 : 1;
                            const int64_t nn = 37;
                            const int64_t g_dt = ++next_group;
                            RadParam pd[] = { P_I("world_size", 2), P_I("numel", nn), P_S("dtype", dts), P_I("tp_group", g_dt) };
                            void* ins2[2] = { nullptr, nullptr };
                            int rc2[2] = { RAD_E_STATE, RAD_E_STATE };
                            std::thread t0([&]() { if (cudaSetDevice(0) == cudaSuccess) rc2[0] = k->init(pd, 4, 0, 2, &ins2[0]); });
                            std::thread t1([&]() { if (cudaSetDevice(0) == cudaSuccess) rc2[1] = k->init(pd, 4, 1, 2, &ins2[1]); });
                            t0.join(); t1.join();
                            if (rc2[0] != RAD_OK || rc2[1] != RAD_OK || !ins2[0] || !ins2[1]) {
                                launch_ok = false;
                            } else {
                                std::vector<uint8_t> hx0(static_cast<size_t>(nn * eb)), hx1(static_cast<size_t>(nn * eb));
                                for (size_t i = 0; i < hx0.size(); ++i) {
                                    hx0[i] = static_cast<uint8_t>((i * 7 + 3) & 0x7F);
                                    hx1[i] = static_cast<uint8_t>((i * 11 + 5) & 0x7F);
                                }
                                DevBuf bx0(hx0.size()), bx1(hx1.size()), by0(hx0.size() * 2), by1(hx1.size() * 2);
                                if (!bx0.upload(hx0.data()) || !bx1.upload(hx1.data()) || !by0.ok || !by1.ok) {
                                    launch_ok = false;
                                } else {
                                    RadTensor t_0[] = { make_1d(bx0.ptr, rdt, nn), make_1d(by0.ptr, rdt, nn * 2) };
                                    RadTensor t_1[] = { make_1d(bx1.ptr, rdt, nn), make_1d(by1.ptr, rdt, nn * 2) };
                                    RadArgs a_0 { t_0, 2, pd, 4, nullptr, 0, ins2[0], 0, 1, 0, 2 };
                                    RadArgs a_1 { t_1, 2, pd, 4, nullptr, 0, ins2[1], 0, 1, 1, 2 };
                                    if (k->launch(&a_0, sts[0]) != RAD_OK || k->launch(&a_1, sts[1]) != RAD_OK ||
                                        cudaStreamSynchronize(sts[0]) != cudaSuccess ||
                                        cudaStreamSynchronize(sts[1]) != cudaSuccess) {
                                        launch_ok = false;
                                    } else {
                                        std::vector<uint8_t> hy0(hx0.size() * 2), hy1(hx1.size() * 2);
                                        if (!by0.download(hy0.data()) || !by1.download(hy1.data()) ||
                                            std::memcmp(hy0.data(), hx0.data(), hx0.size()) != 0 ||
                                            std::memcmp(hy0.data() + hx0.size(), hx1.data(), hx1.size()) != 0 ||
                                            hy0 != hy1)
                                            launch_ok = false;
                                    }
                                }
                            }
                            if (ins2[0]) k->fini(ins2[0]);
                            if (ins2[1]) k->fini(ins2[1]);
                        }
                    }
                    row_ok = row_ok && launch_ok;
                    for (int r = 0; r < world; ++r)
                        if (sts[static_cast<size_t>(r)]) cudaStreamDestroy(sts[static_cast<size_t>(r)]);
                }
                for (int r = 0; r < world; ++r)
                    if (insts[static_cast<size_t>(r)]) k->fini(insts[static_cast<size_t>(r)]);
                if (row_ok) g_tested_kernels.insert(k->name);
#endif
            }
            if (!row_ok) ag_ok = false;
        }
    }
    report(g_dry_run ? "bw_all_reduce(12_rows)[dry]" : "bw_all_reduce(12_rows_loopback)",
           "all_reduce", ar_ok && n_ar == 12, (ar_ok && n_ar == 12) ? 0.0 : 1.0, 0.0);
    report(g_dry_run ? "bw_all_gather(8_rows)[dry]" : "bw_all_gather(8_rows_loopback)",
           "all_gather", ag_ok && n_ag == 8, (ag_ok && n_ag == 8) ? 0.0 : 1.0, 0.0);
    report(g_dry_run ? "bw_ar_rmsnorm(8_rows)[dry]" : "bw_ar_rmsnorm(8_rows_loopback)",
           "ar_rmsnorm", ar_rms_ok && n_ar_rms == 8, (ar_rms_ok && n_ar_rms == 8) ? 0.0 : 1.0, 0.0);
}

/* ================================================================== Speculative coupling (bw_spechub) */
void test_spechub_ops(const LoadedPlugin& bw, cudaStream_t s) {
    const uint32_t saved_rng = g_rng;
    g_rng = 0xC001C0DEu;
    const RadTensor empty {};

    /* 1. mtp_couple_propose: mixed mode=1 valid, mode=0 greedy, card mismatch -> status=-1 */
    {
        const int64_t M = 6, vocab = 248320, rounds = 4, round = 3;
        std::vector<int32_t> hidx0(static_cast<size_t>(M * 8));
        std::vector<float>   hval(static_cast<size_t>(M * 8));
        std::vector<int32_t> hcard(static_cast<size_t>(M));
        std::vector<uint32_t> hdraw(static_cast<size_t>(M * RAD_MTP_COUPLE_DRAW_WORDS), 0);
        for (int64_t r = 0; r < M; ++r) {
            hcard[static_cast<size_t>(r)] = static_cast<int32_t>(r);
            for (int k = 0; k < 8; ++k) {
                hidx0[static_cast<size_t>(r * 8 + k)] = static_cast<int32_t>((r * 37 + k * 911 + 17) % vocab);
                hval[static_cast<size_t>(r * 8 + k)]  = 3.0f - 0.35f * static_cast<float>(k) + rand_f32(0.1f);
            }
            RadMtpCoupleDraw d {};
            d.seed = 0x123456789ABCDEF0ull + static_cast<uint64_t>(r * 13);
            d.base = static_cast<uint64_t>(100 + r);
            d.seq  = static_cast<uint32_t>(r + 1);
            d.card = (r == 4) ? static_cast<int32_t>(r + 99) : static_cast<int32_t>(r);
            d.mode = (r == 2) ? 0 : 1;
            std::memcpy(hdraw.data() + static_cast<size_t>(r * RAD_MTP_COUPLE_DRAW_WORDS), &d, sizeof(d));
        }

        /* Host oracle via abi/rad_spechub.h */
        std::vector<int32_t>  hidx_r = hidx0, hidx_b = hidx0;
        std::vector<uint32_t> hst_r(static_cast<size_t>(rounds * M * RAD_MTP_COUPLE_STATE_WORDS), 0);
        std::vector<uint32_t> hst_b(hst_r.size(), 0);
        for (int64_t r = 0; r < M; ++r) {
            RadMtpCoupleState st {};
            std::memcpy(&st.draw, hdraw.data() + static_cast<size_t>(r * RAD_MTP_COUPLE_DRAW_WORDS), sizeof(st.draw));
            int32_t* row_idx = hidx_r.data() + static_cast<size_t>(r * 8);
            st.round = static_cast<int>(round);
            st.x     = row_idx[0];
            for (int i = 0; i < 8; ++i) st.ids[i] = -1;
            if (st.draw.mode == 1) {
                st.status = -1;
                if (st.draw.card == hcard[static_cast<size_t>(r)] &&
                    rad_mtp_couple_build_q(row_idx, hval.data() + static_cast<size_t>(r * 8), vocab, &st)) {
                    const double u = rad_spechub_uniform(st.draw.seed, st.draw.base,
                                                         RAD_MTP_COUPLE_KEY_DRAFT + static_cast<uint64_t>(round));
                    st.x      = st.ids[rad_mtp_couple_pick(st, u)];
                    st.status = 1;
                    row_idx[0] = st.x;
                } else {
                    st.count = 0;
                    for (int i = 0; i < 8; ++i) { st.ids[i] = -1; st.q[i] = 0.0; }
                }
            }
            const size_t off = static_cast<size_t>(((round - 1) * M + r) * RAD_MTP_COUPLE_STATE_WORDS);
            std::memcpy(hst_r.data() + off, &st, sizeof(st));
        }

        if (g_dry_run) {
            report("bw_mtp_couple_propose(M6+mixed)", "mtp_couple_propose",
                   bw.find_kernel("bw_mtp_couple_propose") != nullptr, 0.0, 1e-13);
        } else {
            DevBuf didx(hidx_b.size() * 4), dval(hval.size() * 4), dcard(hcard.size() * 4),
                   ddraw(hdraw.size() * 4), dst(hst_b.size() * 4);
            bool ok = didx.upload(hidx_b.data()) && dval.upload(hval.data()) &&
                      dcard.upload(hcard.data()) && ddraw.upload(hdraw.data()) && dst.upload(hst_b.data());
            RadParam p[] = { P_I("M", M), P_I("n_vocab", vocab), P_I("round", round), P_I("max_rounds", rounds) };
            RadTensor bt[] = {
                make_2d(didx.ptr, RAD_I32, M, 8),
                make_2d(dval.ptr, RAD_F32, M, 8),
                make_1d(dcard.ptr, RAD_I32, M),
                make_2d(ddraw.ptr, RAD_U32, M, RAD_MTP_COUPLE_DRAW_WORDS),
                make_3d(dst.ptr, RAD_U32, rounds, M, RAD_MTP_COUPLE_STATE_WORDS),
            };
            RadArgs ba { bt, 5, p, 4, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_mtp_couple_propose", ba, s) &&
                 didx.download(hidx_b.data()) && dst.download(hst_b.data());
            double max_q_err = 0.0;
            bool exact = ok && (hidx_r == hidx_b);
            for (int64_t r = 0; r < M && exact; ++r) {
                const size_t off = static_cast<size_t>(((round - 1) * M + r) * RAD_MTP_COUPLE_STATE_WORDS);
                RadMtpCoupleState sr {}, sb {};
                std::memcpy(&sr, hst_r.data() + off, sizeof(sr));
                std::memcpy(&sb, hst_b.data() + off, sizeof(sb));
                if (sr.status != sb.status || sr.round != sb.round || sr.count != sb.count || sr.x != sb.x)
                    exact = false;
                for (int i = 0; i < 8; ++i) {
                    if (sr.ids[i] != sb.ids[i]) exact = false;
                    max_q_err = std::max(max_q_err, std::fabs(sr.q[i] - sb.q[i]));
                }
            }
            report("bw_mtp_couple_propose(M6+mixed)", "mtp_couple_propose",
                   exact && max_q_err <= 1e-13, max_q_err, 1e-13);
        }
    }

    /* 1b. mtp_couple_propose with q_temp != 1.0 and optional tokens [M, 1] + prev [M] outputs */
    {
        const int64_t M = 4, vocab = 512, round = 1, rounds = 3;
        const float q_temp = 0.7f;
        std::vector<int32_t>  hidx_r(static_cast<size_t>(M * 8));
        std::vector<float>    hval(static_cast<size_t>(M * 8));
        std::vector<int32_t>  hcard = { 10, 20, 30, 40 };
        std::vector<uint32_t> hdraw(static_cast<size_t>(M * RAD_MTP_COUPLE_DRAW_WORDS), 0u);
        std::vector<uint32_t> hst_r(static_cast<size_t>(rounds * M * RAD_MTP_COUPLE_STATE_WORDS), 0u);
        std::vector<int32_t>  htok_r(static_cast<size_t>(M), -1), hprev_r(static_cast<size_t>(M), -1);
        for (int64_t r = 0; r < M; ++r) {
            for (int i = 0; i < 8; ++i) {
                hidx_r[static_cast<size_t>(r * 8 + i)] = static_cast<int32_t>(100 + r * 11 + i);
                hval[static_cast<size_t>(r * 8 + i)]   = 1.8f - 0.35f * static_cast<float>(i);
            }
            RadMtpCoupleDraw d {};
            d.seed = 0x51A7BEEFull + static_cast<uint64_t>(r);
            d.base = 77ull + static_cast<uint64_t>(r);
            d.card = hcard[static_cast<size_t>(r)];
            d.mode = (r == 0) ? 0 : 1;
            std::memcpy(hdraw.data() + static_cast<size_t>(r * RAD_MTP_COUPLE_DRAW_WORDS), &d, sizeof(d));
        }
        std::vector<int32_t>  hidx_b = hidx_r;
        std::vector<uint32_t> hst_b  = hst_r;
        std::vector<int32_t>  htok_b(static_cast<size_t>(M), -1), hprev_b(static_cast<size_t>(M), -1);
        for (int64_t r = 0; r < M; ++r) {
            RadMtpCoupleState st {};
            std::memcpy(&st.draw, hdraw.data() + static_cast<size_t>(r * RAD_MTP_COUPLE_DRAW_WORDS), sizeof(st.draw));
            int32_t* row_idx = hidx_r.data() + static_cast<size_t>(r * 8);
            st.round = static_cast<int>(round);
            st.x     = row_idx[0];
            for (int i = 0; i < 8; ++i) st.ids[i] = -1;
            if (st.draw.mode == 1) {
                st.status = -1;
                float kv[8];
                for (int i = 0; i < 8; ++i) kv[i] = hval[static_cast<size_t>(r * 8 + i)] / q_temp;
                if (st.draw.card == hcard[static_cast<size_t>(r)] &&
                    rad_mtp_couple_build_q(row_idx, kv, vocab, &st)) {
                    const double u = rad_spechub_uniform(st.draw.seed, st.draw.base,
                                                         RAD_MTP_COUPLE_KEY_DRAFT + static_cast<uint64_t>(round));
                    st.x      = st.ids[rad_mtp_couple_pick(st, u)];
                    st.status = 1;
                    row_idx[0] = st.x;
                } else {
                    st.count = 0;
                    for (int i = 0; i < 8; ++i) { st.ids[i] = -1; st.q[i] = 0.0; }
                }
            }
            const size_t off = static_cast<size_t>(((round - 1) * M + r) * RAD_MTP_COUPLE_STATE_WORDS);
            std::memcpy(hst_r.data() + off, &st, sizeof(st));
            htok_r[static_cast<size_t>(r)]  = st.x;
            hprev_r[static_cast<size_t>(r)] = st.x;
        }
        RadParam p[] = { P_I("M", M), P_I("n_vocab", vocab), P_I("round", round),
                         P_I("max_rounds", rounds), P_F("q_temp", q_temp) };
        const RadKernelInfo* ki = bw.find_kernel("bw_mtp_couple_propose");
        RadOpdDesc d5 {}, d6 {};
        const bool shapes_ok = ki && ki->opd_shape &&
                               ki->opd_shape(p, 5, 5, &d5) == RAD_OK && d5.rank == 2 && d5.shape[0] == M && d5.shape[1] == 1 &&
                               ki->opd_shape(p, 5, 6, &d6) == RAD_OK && d6.rank == 1 && d6.shape[0] == M && d6.shape[1] == 0 &&
                               ki->opd_shape(p, 5, 7, &d6) == RAD_E_INVAL;
        if (g_dry_run) {
            report("bw_mtp_couple_propose(q_temp+tokens+prev)[dry]", "mtp_couple_propose",
                   shapes_ok, 0.0, 1e-13);
        } else {
            DevBuf didx(hidx_b.size() * 4), dval(hval.size() * 4), dcard(hcard.size() * 4),
                   ddraw(hdraw.size() * 4), dst(hst_b.size() * 4),
                   dtok(htok_b.size() * 4), dprev(hprev_b.size() * 4);
            bool ok = shapes_ok && didx.upload(hidx_b.data()) && dval.upload(hval.data()) &&
                      dcard.upload(hcard.data()) && ddraw.upload(hdraw.data()) && dst.upload(hst_b.data()) &&
                      dtok.upload(htok_b.data()) && dprev.upload(hprev_b.data());
            RadTensor bt[] = {
                make_2d(didx.ptr, RAD_I32, M, 8),
                make_2d(dval.ptr, RAD_F32, M, 8),
                make_1d(dcard.ptr, RAD_I32, M),
                make_2d(ddraw.ptr, RAD_U32, M, RAD_MTP_COUPLE_DRAW_WORDS),
                make_3d(dst.ptr, RAD_U32, rounds, M, RAD_MTP_COUPLE_STATE_WORDS),
                make_2d(dtok.ptr, RAD_I32, M, 1),
                make_1d(dprev.ptr, RAD_I32, M),
            };
            RadArgs ba { bt, 7, p, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_mtp_couple_propose", ba, s) &&
                 didx.download(hidx_b.data()) && dst.download(hst_b.data()) &&
                 dtok.download(htok_b.data()) && dprev.download(hprev_b.data());
            double max_q_err = 0.0;
            bool exact = ok && (hidx_r == hidx_b) && (htok_r == htok_b) && (hprev_r == hprev_b);
            for (int64_t r = 0; r < M && exact; ++r) {
                const size_t off = static_cast<size_t>(((round - 1) * M + r) * RAD_MTP_COUPLE_STATE_WORDS);
                RadMtpCoupleState sr {}, sb {};
                std::memcpy(&sr, hst_r.data() + off, sizeof(sr));
                std::memcpy(&sb, hst_b.data() + off, sizeof(sb));
                if (sr.status != sb.status || sr.round != sb.round || sr.count != sb.count || sr.x != sb.x)
                    exact = false;
                for (int i = 0; i < 8; ++i) {
                    if (sr.ids[i] != sb.ids[i]) exact = false;
                    max_q_err = std::max(max_q_err, std::fabs(sr.q[i] - sb.q[i]));
                }
            }
            report("bw_mtp_couple_propose(q_temp+tokens+prev)", "mtp_couple_propose",
                   exact && max_q_err <= 1e-13, max_q_err, 1e-13);
        }
    }

    /* 2. mtp_couple_verify: row-wise, RRS (nkids=3), Rheo (scheme=2), Block Verify (blk=4),
     *    tested at n_cand in {64, 1024 (production 8-pass CTA!), 1100 (wide serial + rank2 token)} */
    {
        const int64_t nc_list[3] = { 64, 1024, 1100 };
        const char*   lbl_list[3] = {
            "bw_mtp_couple_verify(nc64+rrs+rheo+blk4)",
            "bw_mtp_couple_verify(nc1024_prod+blk4)",
            "bw_mtp_couple_verify(wide_nc1100+rank2)",
        };
        for (int pass = 0; pass < 3; ++pass) {
            const int64_t M = 8;
            const int64_t nc = nc_list[pass];
            const int64_t vocab = 248320;
            const char* lbl = lbl_list[pass];
            std::vector<int32_t>  hidx(static_cast<size_t>(M * nc), -1);
            std::vector<float>    hval(static_cast<size_t>(M * nc), -std::numeric_limits<float>::infinity());
            std::vector<uint32_t> hpar(static_cast<size_t>(M * 24), 0);
            std::vector<uint32_t> hst(static_cast<size_t>(M * RAD_MTP_COUPLE_STATE_WORDS), 0);
            std::vector<int32_t>  htok_r(static_cast<size_t>(M), 777), htok_b(static_cast<size_t>(M), 777);

            for (int64_t r = 0; r < M; ++r) {
                const int live_n = (pass == 0) ? 24 : 48;
                for (int j = 0; j < live_n; ++j) {
                    /* Spread live slots across ALL 128-wide CTA passes (and into [1024, 1100) on pass 2)! */
                    const int slot = (pass == 0) ? (j * 2 + (j & 1))
                                                 : ((pass == 1) ? (j * 21 + (j & 3)) : (j * 23 + (j & 3)));
                    if (slot < nc) {
                        hidx[static_cast<size_t>(r * nc + slot)] = static_cast<int32_t>(100 + j * 13 + (r * 7));
                        hval[static_cast<size_t>(r * nc + slot)] = 4.0f - 0.12f * static_cast<float>(j) + rand_f32(0.05f);
                    }
                }
                const bool in_blk = (r >= 4 && r < 8);
                RadSampleParams sp {};
                sp.seed  = in_blk ? 0xBEEF42ull : (0xAAAA0000ull + static_cast<uint64_t>(r));
                sp.pos   = in_blk ? static_cast<uint64_t>(50 + (r - 4)) : static_cast<uint64_t>(10 + r);
                sp.flags = (r == 3) ? RAD_SP_GREEDY : 0u;
                std::memcpy(hpar.data() + static_cast<size_t>(r * 24), &sp, sizeof(sp));

                RadMtpCoupleState st {};
                st.draw.seed = sp.seed;
                st.draw.base = 10;
                st.draw.seq  = in_blk ? 99u : static_cast<uint32_t>(r + 1);
                st.draw.card = 0;
                st.draw.mode = 1;
                st.pos    = sp.pos;
                st.round  = in_blk ? static_cast<int>(r - 4 + 1) : 1;
                st.status = 1;
                st.blk    = in_blk ? 4 : 0;
                st.nkids  = (r == 1) ? 3 : ((r == 2) ? 2 : 0);
                st.scheme = (r == 2) ? 2 : 0;
                int32_t qids[8];
                float   qval[8];
                for (int k = 0; k < 8; ++k) {
                    qids[k] = static_cast<int32_t>(100 + k * 13 + (r * 7));
                    qval[k] = 3.5f - 0.3f * static_cast<float>(k);
                }
                rad_mtp_couple_build_q(qids, qval, vocab, &st);
                st.x = st.ids[0];
                std::memcpy(hst.data() + static_cast<size_t>(r * RAD_MTP_COUPLE_STATE_WORDS), &st, sizeof(st));
            }

            /* Host oracle */
            for (int64_t r = 0; r < M; ++r) {
                RadMtpCoupleState st {};
                RadSampleParams   sp {};
                std::memcpy(&st, hst.data() + static_cast<size_t>(r * RAD_MTP_COUPLE_STATE_WORDS), sizeof(st));
                std::memcpy(&sp, hpar.data() + static_cast<size_t>(r * 24), sizeof(sp));
                if (st.status != 1 || (sp.flags & RAD_SP_GREEDY) || st.draw.seed != sp.seed ||
                    st.pos != sp.pos || !rad_mtp_couple_state_valid(st, vocab))
                    continue;
                if (st.blk >= 1) {
                    if (st.round != 1 || r + st.blk > M) continue;
                    RadMtpCoupleState bst[RAD_MTP_BLOCK_MAX];
                    RadBlockRow       brows[RAD_MTP_BLOCK_MAX];
                    for (int i = 0; i < st.blk; ++i) {
                        std::memcpy(&bst[i], hst.data() + static_cast<size_t>((r + i) * RAD_MTP_COUPLE_STATE_WORDS), sizeof(st));
                        brows[i] = RadBlockRow { hidx.data() + static_cast<size_t>((r + i) * nc),
                                                 hval.data() + static_cast<size_t>((r + i) * nc), nc, 0, 0.0f };
                        rad_mtp_block_scan(&brows[i], vocab);
                    }
                    int tau = 0; int32_t y = -1;
                    if (rad_mtp_block_decide(bst, brows, st.blk, sp.seed, sp.pos, &tau, &y)) {
                        for (int i = 0; i < tau; ++i) htok_r[static_cast<size_t>(r + i)] = bst[i].x;
                        if (tau < st.blk) htok_r[static_cast<size_t>(r + tau)] = y;
                    }
                    continue;
                }
                int32_t out = -1;
                if (st.scheme != 0) {
                    if (rad_mtp_rrs_decide_rheo(st, hidx.data() + static_cast<size_t>(r * nc),
                                                hval.data() + static_cast<size_t>(r * nc), nc, vocab,
                                                sp.seed, sp.pos, &out))
                        htok_r[static_cast<size_t>(r)] = out;
                } else if (st.nkids >= 2) {
                    if (rad_mtp_rrs_decide(st, hidx.data() + static_cast<size_t>(r * nc),
                                           hval.data() + static_cast<size_t>(r * nc), nc, vocab,
                                           sp.seed, sp.pos, &out))
                        htok_r[static_cast<size_t>(r)] = out;
                } else {
                    if (rad_mtp_couple_decide(st, hidx.data() + static_cast<size_t>(r * nc),
                                              hval.data() + static_cast<size_t>(r * nc), nc, vocab,
                                              rad_spechub_uniform(sp.seed, sp.pos, RAD_SAMPLE_KEY_ACCEPT),
                                              rad_spechub_uniform(sp.seed, sp.pos, RAD_SAMPLE_KEY_RESID), &out))
                        htok_r[static_cast<size_t>(r)] = out;
                }
            }

            if (g_dry_run) {
                report(lbl, "mtp_couple_verify", bw.find_kernel("bw_mtp_couple_verify") != nullptr, 0.0, 0.0);
                continue;
            }
            DevBuf didx(hidx.size() * 4), dval(hval.size() * 4), dpar(hpar.size() * 4),
                   dst(hst.size() * 4), dtok(htok_b.size() * 4);
            bool ok = didx.upload(hidx.data()) && dval.upload(hval.data()) && dpar.upload(hpar.data()) &&
                      dst.upload(hst.data()) && dtok.upload(htok_b.data());
            RadParam p[] = { P_I("M", M), P_I("n_cand", nc), P_I("n_vocab", vocab) };
            RadTensor bt[] = {
                make_2d(didx.ptr, RAD_I32, M, nc),
                make_2d(dval.ptr, RAD_F32, M, nc),
                make_2d(dpar.ptr, RAD_U32, M, 24),
                make_2d(dst.ptr, RAD_U32, M, RAD_MTP_COUPLE_STATE_WORDS),
                (pass == 2) ? make_2d(dtok.ptr, RAD_I32, M, 1) : make_1d(dtok.ptr, RAD_I32, M),
            };
            RadArgs ba { bt, 5, p, 3, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_mtp_couple_verify", ba, s) && dtok.download(htok_b.data());
            int diffs = 0;
            for (int64_t r = 0; r < M; ++r)
                if (htok_r[static_cast<size_t>(r)] != htok_b[static_cast<size_t>(r)]) ++diffs;
            report(lbl, "mtp_couple_verify", ok && diffs == 0, static_cast<double>(diffs), 0.0);
        }
    }

    /* 3. dflash_couple_propose: DF2 d=3 (K=16, R=256 uint4 hp & nohp) + (K=32, R=128 scalar path) + negative reject */
    {
        struct DfCase { int64_t K, R; bool with_hp; const char* lbl; };
        const DfCase df_cases[] = {
            { 16, 256, true,  "bw_dflash_couple_propose(d3_K16_R256_hp)" },
            { 16, 256, false, "bw_dflash_couple_propose(d3_K16_R256_nohp)" },
            { 32, 128, true,  "bw_dflash_couple_propose(d3_K32_R128_scalar)" },
        };
        const int64_t M = 4, steps = 3, vocab = 512, astr = 4, rounds = 3;
        const double q_temp = 0.6;
        for (const auto& dc : df_cases) {
            const int64_t K = dc.K, R = dc.R;
            std::vector<int32_t>  hcand(static_cast<size_t>(M * steps * K));
            std::vector<float>    hunary(static_cast<size_t>(M * steps * K));
            std::vector<uint16_t> hhp(static_cast<size_t>(M * steps * R));
            std::vector<int32_t>  hanchor(static_cast<size_t>(M * astr), 0);
            std::vector<uint16_t> hpred(static_cast<size_t>(vocab * R));
            std::vector<uint16_t> hsucc(static_cast<size_t>(vocab * R));
            std::vector<int32_t>  hcard(static_cast<size_t>(M));
            std::vector<uint32_t> hdraw(static_cast<size_t>(M * RAD_MTP_COUPLE_DRAW_WORDS), 0);
            for (int64_t row = 0; row < M * steps; ++row) {
                for (int64_t k = 0; k < K; ++k) {
                    hcand[static_cast<size_t>(row * K + k)]  = static_cast<int32_t>((row * 29 + k * 19 + 5) % vocab);
                    hunary[static_cast<size_t>(row * K + k)] = 2.5f - 0.08f * static_cast<float>(k) + rand_f32(0.08f);
                }
                for (int64_t r = 0; r < R; ++r)
                    hhp[static_cast<size_t>(row * R + r)] = rad_f32_to_bf16(0.5f + rand_f32(0.3f));
            }
            for (auto& v : hpred) v = rad_f32_to_bf16(rand_f32(0.15f));
            for (auto& v : hsucc) v = rad_f32_to_bf16(rand_f32(0.15f));
            for (int64_t i = 0; i < M; ++i) {
                hanchor[static_cast<size_t>(i * astr)] = static_cast<int32_t>((i * 73 + 11) % vocab);
                hcard[static_cast<size_t>(i)]          = static_cast<int32_t>(i);
                RadMtpCoupleDraw d {};
                d.seed = 0xCAFE0000ull + static_cast<uint64_t>(i * 101);
                d.base = static_cast<uint64_t>(200 + i);
                d.seq  = static_cast<uint32_t>(i + 1);
                d.card = (i == 3) ? 99 : static_cast<int32_t>(i);
                d.mode = (i == 2) ? 0 : 1;
                std::memcpy(hdraw.data() + static_cast<size_t>(i * RAD_MTP_COUPLE_DRAW_WORDS), &d, sizeof(d));
            }
            std::vector<int32_t>  htok_r(static_cast<size_t>(M * steps), 42), htok_b(static_cast<size_t>(M * steps), 42);
            std::vector<uint32_t> hst_r(static_cast<size_t>(rounds * M * RAD_MTP_COUPLE_STATE_WORDS), 0);
            std::vector<uint32_t> hst_b(hst_r.size(), 0);
            for (int64_t si = 0; si < M; ++si) {
                RadMtpCoupleDraw d {};
                std::memcpy(&d, hdraw.data() + static_cast<size_t>(si * RAD_MTP_COUPLE_DRAW_WORDS), sizeof(d));
                rad_dflash_couple_walk(
                    hcand.data() + static_cast<size_t>(si * steps * K),
                    hunary.data() + static_cast<size_t>(si * steps * K), K, K,
                    dc.with_hp ? (hhp.data() + static_cast<size_t>(si * steps * R)) : nullptr, R,
                    hanchor[static_cast<size_t>(si * astr)], hpred.data(), hsucc.data(),
                    static_cast<int>(K), R, vocab, steps, static_cast<float>(q_temp),
                    d, d.card == hcard[static_cast<size_t>(si)],
                    htok_r.data() + static_cast<size_t>(si * steps),
                    hst_r.data() + static_cast<size_t>(si * RAD_MTP_COUPLE_STATE_WORDS),
                    M * RAD_MTP_COUPLE_STATE_WORDS);
            }
            if (g_dry_run) {
                report(dc.lbl, "dflash_couple_propose",
                       bw.find_kernel("bw_dflash_couple_propose") != nullptr, 0.0, 1e-13);
                continue;
            }
            DevBuf dcand(hcand.size() * 4), dun(hunary.size() * 4), dhp(hhp.size() * 2),
                   danc(hanchor.size() * 4), dpred(hpred.size() * 2), dsucc(hsucc.size() * 2),
                   dcard(hcard.size() * 4), ddraw(hdraw.size() * 4), dtok(htok_b.size() * 4),
                   dst(hst_b.size() * 4);
            bool ok = dcand.upload(hcand.data()) && dun.upload(hunary.data()) && dhp.upload(hhp.data()) &&
                      danc.upload(hanchor.data()) && dpred.upload(hpred.data()) && dsucc.upload(hsucc.data()) &&
                      dcard.upload(hcard.data()) && ddraw.upload(hdraw.data()) && dtok.upload(htok_b.data()) &&
                      dst.upload(hst_b.data());
            RadParam p[] = {
                P_I("M", M), P_I("steps", steps), P_I("top_k", K), P_I("rank", R),
                P_I("n_vocab", vocab), P_I("anchor_stride", astr), P_I("max_rounds", rounds),
                P_F("q_temp", q_temp),
            };
            RadTensor bt[] = {
                make_2d(dcand.ptr, RAD_I32, M * steps, K),
                make_2d(dun.ptr, RAD_F32, M * steps, K),
                dc.with_hp ? make_2d(dhp.ptr, RAD_BF16, M * steps, R) : empty,
                make_1d(danc.ptr, RAD_I32, M * astr),
                make_2d(dpred.ptr, RAD_BF16, vocab, R),
                make_2d(dsucc.ptr, RAD_BF16, vocab, R),
                make_1d(dcard.ptr, RAD_I32, M),
                make_2d(ddraw.ptr, RAD_U32, M, RAD_MTP_COUPLE_DRAW_WORDS),
                make_2d(dtok.ptr, RAD_I32, M, steps),
                make_3d(dst.ptr, RAD_U32, rounds, M, RAD_MTP_COUPLE_STATE_WORDS),
            };
            RadArgs ba { bt, 10, p, 8, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_dflash_couple_propose", ba, s) &&
                 dtok.download(htok_b.data()) && dst.download(hst_b.data());
            bool exact = ok && (htok_r == htok_b);
            double max_q_err = 0.0;
            for (int64_t l = 0; l < steps && exact; ++l) {
                for (int64_t si = 0; si < M && exact; ++si) {
                    const size_t off = static_cast<size_t>((l * M + si) * RAD_MTP_COUPLE_STATE_WORDS);
                    RadMtpCoupleState sr {}, sb {};
                    std::memcpy(&sr, hst_r.data() + off, sizeof(sr));
                    std::memcpy(&sb, hst_b.data() + off, sizeof(sb));
                    if (sr.status != sb.status || sr.round != sb.round || sr.count != sb.count || sr.x != sb.x)
                        exact = false;
                    for (int i = 0; i < 8; ++i) {
                        if (sr.ids[i] != sb.ids[i]) exact = false;
                        max_q_err = std::max(max_q_err, std::fabs(sr.q[i] - sb.q[i]));
                    }
                }
            }
            /* Negative test on first case: aliasing tokens==cand must return RAD_E_INVAL. */
            if (dc.K == 16 && dc.with_hp) {
                const RadKernelInfo* ki = bw.find_kernel("bw_dflash_couple_propose");
                RadTensor bt_alias[10];
                for (int i = 0; i < 10; ++i) bt_alias[i] = bt[i];
                bt_alias[8] = make_2d(dcand.ptr, RAD_I32, M, steps);
                RadArgs ba_alias { bt_alias, 10, p, 8, nullptr, 0, nullptr, 0, 1, -1, 0 };
                if (!ki || ki->launch(&ba_alias, s) != RAD_E_INVAL) exact = false;
            }
            report(dc.lbl, "dflash_couple_propose", exact && max_q_err <= 1e-13, max_q_err, 1e-13);
        }
    }

    /* 4. mtp_trav_verify: 100% BIT-EXACT at n_cand in {128, 1024 (production full-batch!), 2048 (multi-batch)}
     *    covering 4-row chain, 4-row branching tree + Rheo + greedy/ineligible, AND 40-row (>32) request! */
    {
        const int64_t nc_list[3] = { 128, 1024, 2048 };
        const char*   lbl_list[3] = {
            "bw_mtp_trav_verify(nc128+rheo+greedy)",
            "bw_mtp_trav_verify(nc1024_prod+n40)",
            "bw_mtp_trav_verify(nc2048_multibatch)",
        };
        struct HostTravView {
            const int32_t* idx; const float* val; const uint32_t* par; const uint32_t* st;
            const int32_t* topo; int64_t root, n, nc, vocab_;
            const RadMtpCoupleState* state(int v) const {
                const int64_t r = root + v;
                const auto* s = reinterpret_cast<const RadMtpCoupleState*>(st + r * RAD_MTP_COUPLE_STATE_WORDS);
                const auto* p = reinterpret_cast<const RadSampleParams*>(par + r * 24);
                const bool ok = s->status == 1 && !(p->flags & RAD_SP_GREEDY) && s->draw.seed == p->seed &&
                                s->pos == p->pos && rad_mtp_couple_state_valid(*s, vocab_);
                return ok ? s : nullptr;
            }
            bool cand(int v, const int32_t** ids, const float** vals, int64_t* n_c) const {
                *ids  = idx + (root + v) * nc;
                *vals = val + (root + v) * nc;
                *n_c  = nc;
                return true;
            }
            int child(int v, int32_t tok) const {
                for (int64_t u = v + 1; u < n; ++u) {
                    const int32_t* t = topo + (root + u) * 2;
                    if (t[0] == static_cast<int32_t>(root + v) && t[1] == tok) return static_cast<int>(u);
                }
                return -1;
            }
            int64_t vocab() const { return vocab_; }
        };

        for (int pass = 0; pass < 3; ++pass) {
            /* pass 1 tests a 40-row (>32) request in addition to the 8-row chain+tree! */
            const int64_t M = (pass == 1) ? 48 : 8;
            const int64_t nc = nc_list[pass];
            const int64_t vocab = 248320;
            const char* lbl = lbl_list[pass];
            std::vector<int32_t>  hidx(static_cast<size_t>(M * nc), -1);
            std::vector<float>    hval(static_cast<size_t>(M * nc), -std::numeric_limits<float>::infinity());
            std::vector<uint32_t> hpar(static_cast<size_t>(M * 24), 0);
            std::vector<uint32_t> hst(static_cast<size_t>(M * RAD_MTP_COUPLE_STATE_WORDS), 0);
            std::vector<int32_t>  htopo(static_cast<size_t>(M * 2), -1);
            std::vector<int32_t>  htok_r(static_cast<size_t>(M), 555), htok_b(static_cast<size_t>(M), 555);

            for (int64_t r = 0; r < M; ++r) {
                int64_t req_id = (r < 4) ? 0 : ((r < 8) ? 1 : 2);
                int64_t root   = (req_id == 0) ? 0 : ((req_id == 1) ? 4 : 8);
                int64_t local  = r - root;
                int32_t parent = -1;
                if (req_id == 0) {
                    const int32_t p0[4] = { -1, 0, 1, 2 };
                    parent = p0[local];
                } else if (req_id == 1) {
                    const int32_t p1[4] = { -1, 4, 4, 5 };
                    parent = p1[local];
                } else {
                    /* 40-row request (>32 rows): depth-bounded wide tree (root 8, children 9..15, etc.) */
                    parent = (local == 0) ? -1 : static_cast<int32_t>(root + ((local - 1) / 3));
                }

                RadSampleParams sp {};
                sp.seed  = 0x1122334455667788ull + static_cast<uint64_t>(req_id) * 0x1010101ull;
                sp.pos   = static_cast<uint64_t>(1000 + local);
                /* Mark row 7 as greedy/ineligible leaf inside tree 1! */
                sp.flags = (r == 7) ? RAD_SP_GREEDY : 0u;
                std::memcpy(hpar.data() + static_cast<size_t>(r * 24), &sp, sizeof(sp));

                int32_t qids[8];
                float   qval[8];
                for (int k = 0; k < 8; ++k) {
                    qids[k] = static_cast<int32_t>(500 + (r % 16) * 31 + k * 7);
                    qval[k] = 3.2f - 0.35f * static_cast<float>(k);
                }
                RadMtpCoupleState st {};
                st.draw.seed = sp.seed;
                st.draw.base = 77;
                st.draw.seq  = static_cast<uint32_t>(req_id + 1);
                st.draw.card = 0;
                st.draw.mode = 1;
                st.pos    = sp.pos;
                st.round  = static_cast<int>((local % 8) + 1);
                st.status = 1;
                rad_mtp_couple_build_q(qids, qval, vocab, &st);
                st.x = st.ids[0];
                if (r == 4) { st.nkids = 2; st.scheme = 2; } /* RheoSampling node! */
                else if (req_id == 2 && local < 12) st.nkids = 3;
                std::memcpy(hst.data() + static_cast<size_t>(r * RAD_MTP_COUPLE_STATE_WORDS), &st, sizeof(st));

                /* Populate live candidates across multiple 256-slot batches (incl. high-mass off-support!) */
                const int live_n = (nc >= 1024) ? 64 : 40;
                const int stride = (nc >= 2048) ? 29 : ((nc >= 1024) ? 15 : 3);
                for (int j = 0; j < live_n; ++j) {
                    const int slot = j * stride;
                    if (slot < nc) {
                        const int32_t tok_id = (j < 8) ? qids[j] : static_cast<int32_t>(10000 + (r % 16) * 100 + j);
                        hidx[static_cast<size_t>(r * nc + slot)] = tok_id;
                        hval[static_cast<size_t>(r * nc + slot)] = (j == 20) ? 3.85f : (3.0f - 0.08f * static_cast<float>(j));
                    }
                }

                htopo[static_cast<size_t>(r * 2 + 0)] = parent;
                if (parent < 0) {
                    htopo[static_cast<size_t>(r * 2 + 1)] = 0;
                } else {
                    RadMtpCoupleState pst {};
                    std::memcpy(&pst, hst.data() + static_cast<size_t>(parent * RAD_MTP_COUPLE_STATE_WORDS), sizeof(pst));
                    int child_slot = 0;
                    if (r == 6) child_slot = 1;
                    else if (req_id == 2) child_slot = static_cast<int>((local - 1) % 3);
                    htopo[static_cast<size_t>(r * 2 + 1)] = pst.ids[child_slot];
                }
            }

            std::vector<std::pair<int64_t, int64_t>> reqs = { {0, 4}, {4, 4} };
            if (pass == 1) reqs.push_back({8, 40});
            for (auto [root, rlen] : reqs) {
                const HostTravView tv { hidx.data(), hval.data(), hpar.data(), hst.data(),
                                        htopo.data(), root, rlen, nc, vocab };
                const auto* p0 = reinterpret_cast<const RadSampleParams*>(hpar.data() + root * 24);
                RadMtpTravOut o {};
                if (rad_mtp_trav_walk(tv, 0, p0->seed, p0->pos, &o)) {
                    for (int i = 0; i + 1 < o.n; ++i)
                        htok_r[static_cast<size_t>(root + o.node[i])] =
                            htopo[static_cast<size_t>((root + o.node[i + 1]) * 2 + 1)];
                    if (o.has_y) htok_r[static_cast<size_t>(root + o.node[o.n - 1])] = o.y;
                }
            }

            if (g_dry_run) {
                report(lbl, "mtp_trav_verify", bw.find_kernel("bw_mtp_trav_verify") != nullptr, 0.0, 0.0);
                continue;
            }
            DevBuf didx(hidx.size() * 4), dval(hval.size() * 4), dpar(hpar.size() * 4),
                   dst(hst.size() * 4), dtok(htok_b.size() * 4), dtopo(htopo.size() * 4);
            bool ok = didx.upload(hidx.data()) && dval.upload(hval.data()) && dpar.upload(hpar.data()) &&
                      dst.upload(hst.data()) && dtok.upload(htok_b.data()) && dtopo.upload(htopo.data());
            RadParam p[] = { P_I("M", M), P_I("n_cand", nc), P_I("n_vocab", vocab) };
            RadTensor bt[] = {
                make_2d(didx.ptr, RAD_I32, M, nc),
                make_2d(dval.ptr, RAD_F32, M, nc),
                make_2d(dpar.ptr, RAD_U32, M, 24),
                make_2d(dst.ptr, RAD_U32, M, RAD_MTP_COUPLE_STATE_WORDS),
                make_1d(dtok.ptr, RAD_I32, M),
                make_2d(dtopo.ptr, RAD_I32, M, 2),
            };
            RadArgs ba { bt, 6, p, 3, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok = ok && launch_bw_ok(bw, "bw_mtp_trav_verify", ba, s) && dtok.download(htok_b.data());
            /* Negative test on pass 0: aliasing token onto topo (full valid shapes) must return RAD_E_INVAL. */
            if (pass == 0) {
                const RadKernelInfo* ki = bw.find_kernel("bw_mtp_trav_verify");
                RadTensor bt_alias[6] = { bt[0], bt[1], bt[2], bt[3], make_1d(dtopo.ptr, RAD_I32, M), bt[5] };
                RadArgs ba_alias { bt_alias, 6, p, 3, nullptr, 0, nullptr, 0, 1, -1, 0 };
                if (!ki || ki->launch(&ba_alias, s) != RAD_E_INVAL) ok = false;
            }
            int diffs = 0;
            for (int64_t r = 0; r < M; ++r)
                if (htok_r[static_cast<size_t>(r)] != htok_b[static_cast<size_t>(r)]) ++diffs;
            report(lbl, "mtp_trav_verify", ok && diffs == 0, static_cast<double>(diffs), 0.0);
        }
    }

    g_rng = saved_rng;
}

/* ================================================================== EXL3 / KTQ Phase 1 Dense MVP */

void test_ktqi_phase1(const LoadedPlugin& bw, const LoadedPlugin& ref, cudaStream_t s) {
    std::printf("\n--- EXL3 / KTQ Phase 1 Dense MVP (ktqi_dense, ktqi_actq, ktqi_nt_prep, ktqi_rerank) ---\n");

    const RadKernelInfo* k_df16 = bw.find_kernel("bw_ktqi_dense_f16");
    const RadKernelInfo* k_da8  = bw.find_kernel("bw_ktqi_dense_a8");
    const RadKernelInfo* k_aq   = bw.find_kernel("bw_ktqi_actq");
    const RadKernelInfo* k_prep = bw.find_kernel("bw_ktqi_nt_prep");
    const RadKernelInfo* k_rr   = bw.find_kernel("bw_ktqi_rerank");
    if (!k_df16 || !k_da8 || !k_aq || !k_prep || !k_rr) {
        fail_msg("ktqi_phase1_registration", "missing one or more bw_ktqi_* kernel rows");
        return;
    }

    auto make_f16_vec = [](size_t n, float scale) {
        std::vector<uint16_t> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = ktq_half_from_double(static_cast<double>(rand_f32(scale)));
        return v;
    };
    auto make_bf16_vec = [](size_t n, float scale) {
        std::vector<uint16_t> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = rad_f32_to_bf16(rand_f32(scale));
        return v;
    };
    auto make_rec_words = [](int64_t rows, int64_t cols, int m) {
        const size_t n = static_cast<size_t>((rows / 16) * ktqi_row_words(cols, m));
        std::vector<uint32_t> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = rand_u32();
        return v;
    };

    /* 1. Layout / relayout / unrelayout bit-exact round-trip across all 8 required rates + suh1 + r16 + hostile inputs. */
    {
        const int kRates[] = { 8 /*0.5*/, 36 /*2.25*/, 58 /*3.625*/, 64 /*4.0*/,
                               66 /*4.125*/, 90 /*5.625*/, 96 /*6.0*/, 128 /*8.0*/ };
        bool all_ok = true;
        for (int ri = 0; ri < 8; ++ri) {
            const int m = kRates[ri];
            char rstr[16];
            ktqi_rate_str(m, rstr);
            for (int mode = 0; mode < 3; ++mode) {
                const int stacked = (mode == 1) ? 1 : 0;
                const int r16     = (mode == 2) ? 1 : 0;
                const int64_t N = 256, K = 256;
                RadEncoding enc{};
                const int erc = r16 ? ktqi_encoding_make_r16(m, KTQI_CB_MAD, 0, N, K, &enc)
                                    : ktqi_encoding_make(m, KTQI_CB_MAD, stacked, N, K, &enc);
                if (erc != RAD_OK) { all_ok = false; continue; }

                std::vector<uint32_t> rec = make_rec_words(N, K, m);
                RadTensor pl = make_2d(rec.data(), RAD_U32, N / 16, ktqi_row_words(K, m));
                const int sel = KTQI_PLANE_RECORD;
                const RadParam ps[] = {
                    P_I("M", 4), P_I("N", N), P_I("K", K),
                    P_S("rate", rstr), P_S("codebook", "mad"),
                    P_S("act", r16 ? "a8g128" : "f16"),
                };
                RadLayout lay{};
                if (k_df16->layout(ps, 6, KTQI_OPD_RECORD, &enc, &sel, &pl, 1, &lay) != RAD_OK) {
                    all_ok = false; continue;
                }
                if (lay.dtype != static_cast<uint32_t>(r16 ? KTQI_DT_TILES_R16 : KTQI_DT_TILES) ||
                    lay.align != 256 ||
                    std::strcmp(lay.tag, r16 ? "ktqi.tiles.kmajor.r16" : "ktqi.tiles.kmajor") != 0) {
                    all_ok = false; continue;
                }
                std::vector<uint8_t> packed(static_cast<size_t>(lay.bytes), 0);
                std::vector<uint32_t> roundtrip(rec.size(), 0);
                RadTensor pl_rt = make_2d(roundtrip.data(), RAD_U32, N / 16, ktqi_row_words(K, m));
                if (k_df16->relayout(ps, 6, KTQI_OPD_RECORD, &enc, &sel, &pl, 1, packed.data(), lay.bytes) != RAD_OK ||
                    k_df16->unrelayout(ps, 6, KTQI_OPD_RECORD, &enc, &sel, packed.data(), lay.bytes, &pl_rt, 1) != RAD_OK ||
                    rec != roundtrip) {
                    all_ok = false;
                }
            }
        }
        /* Hostile boundary inputs on layout/shape/scratch hooks */
        {
            RadEncoding bad_enc{};
            ktqi_encoding_make(64, KTQI_CB_MAD, 0, 128, 128, &bad_enc);
            RadTensor bad_pl = make_2d(nullptr, RAD_U32, 8, ktqi_row_words(128, 64));
            const int sel = KTQI_PLANE_RECORD;
            RadLayout lay{};
            const RadParam p_odd_k[] = { P_I("M", 1), P_I("N", 128), P_I("K", 100), P_S("rate", "4"), P_S("codebook", "mad") };
            const RadParam p_bad_r[] = { P_I("M", 1), P_I("N", 128), P_I("K", 128), P_S("rate", "0.3"), P_S("codebook", "mad") };
            const RadParam p_bad_cb[] = { P_I("M", 1), P_I("N", 128), P_I("K", 128), P_S("rate", "4"), P_S("codebook", "iqr") };
            const RadParam p_zero_m[] = { P_I("M", 0), P_I("N", 128), P_I("K", 128), P_S("rate", "4"), P_S("codebook", "mad") };
            if (k_df16->layout(p_odd_k, 5, KTQI_OPD_RECORD, &bad_enc, &sel, &bad_pl, 1, &lay) == RAD_OK) all_ok = false;
            if (k_df16->layout(p_bad_r, 5, KTQI_OPD_RECORD, &bad_enc, &sel, &bad_pl, 1, &lay) == RAD_OK) all_ok = false;
            if (k_df16->layout(p_bad_cb, 5, KTQI_OPD_RECORD, &bad_enc, &sel, &bad_pl, 1, &lay) == RAD_OK) all_ok = false;
            RadArgs bad_a{};
            bad_a.p = p_zero_m; bad_a.n_p = 5;
            if (k_df16->scratch(&bad_a) >= 0) all_ok = false;
            /* Overflow guard on scratch (M=1<<60, K=128 overflows int64 bytes) */
            const RadParam p_ovf[] = { P_I("M", (1LL << 60)), P_I("N", 128), P_I("K", 128), P_S("rate", "4"), P_S("codebook", "mad") };
            bad_a.p = p_ovf; bad_a.n_p = 5;
            if (k_df16->scratch(&bad_a) >= 0) all_ok = false;
        }
        report("ktqi_layout_roundtrip_and_guards", KTQI_OP_NT, all_ok, all_ok ? 0.0 : 1.0, 0.0);
    }

    /* Helper: run one ktqi_dense case against libref AND direct ktqi_decode_rows oracle. */
    auto run_dense_case = [&](const char* label, const char* kname,
                              int64_t M, int64_t N, int64_t K, int m, const char* act_str,
                              bool stacked, bool r16, int64_t row0, int64_t rec_rows,
                              int int8_verify, uint32_t y_dt, bool check_oracle_f16) {
        char rstr[16];
        ktqi_rate_str(m, rstr);
        std::vector<uint16_t> h_x   = make_bf16_vec(static_cast<size_t>(M * K), 0.75f);
        std::vector<uint32_t> h_rec = make_rec_words(rec_rows, K, m);
        std::vector<uint16_t> h_suh = make_f16_vec(static_cast<size_t>(K), 1.0f);
        std::vector<uint16_t> h_svh = make_f16_vec(static_cast<size_t>(rec_rows), 1.0f);
        std::vector<uint16_t> h_su1 = stacked ? make_f16_vec(static_cast<size_t>(K), 1.0f) : std::vector<uint16_t>();

        RadEncoding enc{};
        const int erc = r16 ? ktqi_encoding_make_r16(m, KTQI_CB_MAD, 0, rec_rows, K, &enc)
                            : ktqi_encoding_make(m, KTQI_CB_MAD, stacked ? 1 : 0, rec_rows, K, &enc);
        if (erc != RAD_OK) { fail_msg(label, "ktqi_encoding_make failed"); return; }

        std::vector<RadParam> ps = {
            P_I("M", M), P_I("N", N), P_I("K", K),
            P_S("rate", rstr), P_S("codebook", "mad"), P_S("act", act_str),
        };
        if (int8_verify) ps.push_back(P_I("int8_verify", 1));
        if (row0 != 0 || rec_rows != N) {
            ps.push_back(P_I("row0", row0));
            ps.push_back(P_I("rec_rows", rec_rows));
        }

        const RadKernelInfo* kw = bw.find_kernel(kname);
        RadTensor pl_rec = make_2d(h_rec.data(), RAD_U32, rec_rows / 16, ktqi_row_words(K, m));
        const int sel = KTQI_PLANE_RECORD;
        RadLayout lay{};
        if (kw->layout(ps.data(), static_cast<int>(ps.size()), KTQI_OPD_RECORD, &enc, &sel, &pl_rec, 1, &lay) != RAD_OK) {
            fail_msg(label, "layout failed"); return;
        }
        std::vector<uint8_t> h_tiles(static_cast<size_t>(lay.bytes), 0);
        if (kw->relayout(ps.data(), static_cast<int>(ps.size()), KTQI_OPD_RECORD, &enc, &sel, &pl_rec, 1,
                         h_tiles.data(), lay.bytes) != RAD_OK) {
            fail_msg(label, "relayout failed"); return;
        }

        const size_t y_eb = static_cast<size_t>(rad_dtype_bytes(y_dt, 1));
        std::vector<uint8_t> y_ref(static_cast<size_t>(M * N) * y_eb, 0);
        std::vector<uint8_t> y_bw(static_cast<size_t>(M * N) * y_eb, 0);

        RadTensor rt[KTQI_N_OPD] = {};
        rt[KTQI_OPD_A]      = make_2d(h_x.data(), RAD_BF16, M, K);
        rt[KTQI_OPD_RECORD] = make_2d(h_tiles.data(), lay.dtype, rec_rows / 16, ktqi_row_words(K, m));
        rt[KTQI_OPD_SUH]    = make_1d(h_suh.data(), RAD_F16, K);
        rt[KTQI_OPD_SVH]    = make_1d(h_svh.data(), RAD_F16, rec_rows);
        if (stacked) rt[KTQI_OPD_SUH1] = make_1d(h_su1.data(), RAD_F16, K);
        rt[KTQI_OPD_Y]      = make_2d(y_ref.data(), y_dt, M, N);

        RadArgs ra{};
        ra.t = rt; ra.n_t = KTQI_N_OPD; ra.p = ps.data(); ra.n_p = static_cast<int>(ps.size());
        if (!launch_ref_ok(ref, KTQI_OP_NT, ra)) { fail_msg(label, "libref failed"); return; }

        /* Cross-check libref f16 against independent C99 ktqi_decode_rows oracle! */
        double oracle_err = 0.0;
        if (check_oracle_f16 && !r16 && y_dt == RAD_F32) {
            KtqiView v{};
            v.rows = rec_rows; v.cols = K; v.m = m; v.cb = KTQI_CB_MAD;
            v.record = h_rec.data(); v.suh = h_suh.data();
            v.suh1 = stacked ? h_su1.data() : nullptr; v.svh = h_svh.data();
            std::vector<float> W(static_cast<size_t>(N * K));
            if (ktqi_decode_rows(&v, row0, N, W.data()) != 0) {
                fail_msg(label, "ktqi_decode_rows oracle failed"); return;
            }
            const float* yr = reinterpret_cast<const float*>(y_ref.data());
            for (int64_t mi = 0; mi < M; ++mi) {
                for (int64_t ni = 0; ni < N; ++ni) {
                    double dot = 0.0;
                    for (int64_t k = 0; k < K; ++k) {
                        dot += static_cast<double>(rad_bf16_to_f32(h_x[static_cast<size_t>(mi * K + k)])) *
                               static_cast<double>(W[static_cast<size_t>(ni * K + k)]);
                    }
                    const double d = std::fabs(dot - static_cast<double>(yr[mi * N + ni]));
                    if (d > oracle_err) oracle_err = d;
                }
            }
        }

        const int64_t scr_b = kw->scratch(&ra);
        if (scr_b < 0) { fail_msg(label, "scratch hook returned < 0"); return; }

        DevBuf d_x(h_x.size() * 2), d_t(h_tiles.size()), d_su(h_suh.size() * 2), d_sv(h_svh.size() * 2);
        DevBuf d_su1(stacked ? h_su1.size() * 2 : 0), d_y(y_bw.size()), d_scr(static_cast<size_t>(scr_b));
        if (!d_x.upload(h_x.data()) || !d_t.upload(h_tiles.data()) ||
            !d_su.upload(h_suh.data()) || !d_sv.upload(h_svh.data()) ||
            (stacked && !d_su1.upload(h_su1.data()))) {
            fail_msg(label, "device upload failed"); return;
        }
        RadTensor bt[KTQI_N_OPD] = {};
        bt[KTQI_OPD_A]      = make_2d(d_x.ptr, RAD_BF16, M, K);
        bt[KTQI_OPD_RECORD] = make_2d(d_t.ptr, lay.dtype, rec_rows / 16, ktqi_row_words(K, m));
        bt[KTQI_OPD_SUH]    = make_1d(d_su.ptr, RAD_F16, K);
        bt[KTQI_OPD_SVH]    = make_1d(d_sv.ptr, RAD_F16, rec_rows);
        if (stacked) bt[KTQI_OPD_SUH1] = make_1d(d_su1.ptr, RAD_F16, K);
        bt[KTQI_OPD_Y]      = make_2d(d_y.ptr, y_dt, M, N);

        RadArgs ba{};
        ba.t = bt; ba.n_t = KTQI_N_OPD; ba.p = ps.data(); ba.n_p = static_cast<int>(ps.size());
        ba.scratch = d_scr.ptr; ba.scratch_bytes = scr_b;
        if (!launch_bw_ok(bw, kname, ba, s)) { fail_msg(label, "libbw launch failed"); return; }

        if (g_dry_run) {
            const double tol = check_oracle_f16 ? 5e-2 : 0.0;
            report(label, KTQI_OP_NT, oracle_err <= tol, oracle_err, tol);
            return;
        }
        if (!d_y.download(y_bw.data())) { fail_msg(label, "download failed"); return; }

        double err = 0.0;
        const double tol = (y_dt == RAD_F32) ? 2e-2 : 2.0;
        if (y_dt == RAD_F32) {
            std::vector<float> a_v(static_cast<size_t>(M * N)), b_v(static_cast<size_t>(M * N));
            std::memcpy(a_v.data(), y_ref.data(), y_ref.size());
            std::memcpy(b_v.data(), y_bw.data(), y_bw.size());
            err = f32_rel_check(a_v, b_v, 2e-2, 1e-2);
            report(label, KTQI_OP_NT, err <= 1.0, err, 1.0);
        } else {
            std::vector<uint16_t> a_v(static_cast<size_t>(M * N)), b_v(static_cast<size_t>(M * N));
            std::memcpy(a_v.data(), y_ref.data(), y_ref.size());
            std::memcpy(b_v.data(), y_bw.data(), y_bw.size());
            if (y_dt == RAD_BF16) {
                err = bf16_ulp_check(a_v, b_v, 3.0, 2e-2);
                report(label, KTQI_OP_NT, err <= 1.0, err, 1.0);
            } else {
                for (size_t i = 0; i < a_v.size(); ++i) {
                    const double d = std::fabs(static_cast<double>(ktq_half_to_float(a_v[i])) -
                                               static_cast<double>(ktq_half_to_float(b_v[i])));
                    if (d > err) err = d;
                }
                report(label, KTQI_OP_NT, err <= tol, err, tol);
            }
        }
    };

    /* 2. ktqi_dense across all 8 required rates (0.5, 2.25, 3.625, 4.0, 4.125, 5.625, 6.0, 8.0). */
    run_dense_case("ktqi_dense_f16_k0.5",   "bw_ktqi_dense_f16", 2, 128, 256,   8, "f16",    false, false, 0, 128, 0, RAD_F32,  true);
    run_dense_case("ktqi_dense_f16_k2.25",  "bw_ktqi_dense_f16", 2, 128, 256,  36, "f16",    false, false, 0, 128, 0, RAD_F32,  true);
    run_dense_case("ktqi_dense_f16_k3.625", "bw_ktqi_dense_f16", 2, 128, 256,  58, "f16",    false, false, 0, 128, 0, RAD_BF16, false);
    run_dense_case("ktqi_dense_f16_k4.0",   "bw_ktqi_dense_f16", 4, 256, 256,  64, "f16",    true,  false, 0, 256, 0, RAD_F32,  true);
    run_dense_case("ktqi_dense_f16_k4.125", "bw_ktqi_dense_f16", 2, 128, 256,  66, "f16",    false, true,  0, 128, 0, RAD_F16,  false);
    run_dense_case("ktqi_dense_f16_k5.625", "bw_ktqi_dense_f16", 2, 128, 256,  90, "f16",    false, false, 128, 256, 0, RAD_BF16, false);
    run_dense_case("ktqi_dense_f16_k6.0",   "bw_ktqi_dense_f16", 2, 128, 256,  96, "f16",    false, false, 0, 128, 0, RAD_F32,  true);
    run_dense_case("ktqi_dense_f16_k8.0",   "bw_ktqi_dense_f16", 2, 128, 256, 128, "f16",    false, false, 0, 128, 0, RAD_F32,  true);

    /* 3. ktqi_dense a8g128 across M = 1, 2, 7, 8, 16, 17, 64, 128, 129, 256 + suh1 + r16 + span. */
    run_dense_case("ktqi_dense_a8_M1_k4.125",   "bw_ktqi_dense_a8",   1, 128, 256, 66, "a8g128", false, false, 0, 128, 0, RAD_BF16, false);
    run_dense_case("ktqi_dense_a8_M2_suh1",     "bw_ktqi_dense_a8",   2, 256, 256, 64, "a8g128", true,  false, 0, 256, 0, RAD_BF16, false);
    run_dense_case("ktqi_dense_a8_M7_r16",      "bw_ktqi_dense_a8",   7, 128, 256, 90, "a8g128", false, true,  0, 128, 0, RAD_F32,  false);
    run_dense_case("ktqi_dense_a8_M8_span",     "bw_ktqi_dense_a8",   8, 128, 256, 58, "a8g128", false, false, 128, 256, 0, RAD_BF16, false);
    run_dense_case("ktqi_dense_a8_M16_f16fb",   "bw_ktqi_dense_a8",  16, 128, 256, 66, "a8g128", false, false, 0, 128, 0, RAD_BF16, false);
    run_dense_case("ktqi_dense_a8_M17_i8v",     "bw_ktqi_dense_a8",  17, 128, 256, 66, "a8g128", false, false, 0, 128, 1, RAD_BF16, false);
    run_dense_case("ktqi_dense_a8_M64_i8v",     "bw_ktqi_dense_a8",  64, 128, 256, 36, "a8g128", false, false, 0, 128, 1, RAD_BF16, false);
    run_dense_case("ktqi_dense_a8_M128_i8v",    "bw_ktqi_dense_a8", 128, 256, 256, 64, "a8g128", true,  false, 0, 256, 1, RAD_BF16, false);
    run_dense_case("ktqi_dense_a8_M129_pref",   "bw_ktqi_dense_a8", 129, 128, 256, 66, "a8g128", false, false, 0, 128, 0, RAD_BF16, false);
    run_dense_case("ktqi_dense_a8_M256_pref",   "bw_ktqi_dense_a8", 256, 128, 256,  8, "a8g128", false, false, 0, 128, 0, RAD_BF16, false);

    /* 3b. Standalone GEMV<1>/<2> (m<=32 -> SK=1 inline epilogue + suh1) & Split-K (K=2048) + a8t / a8g256. */
    run_dense_case("ktqi_dense_gemv1_sk1_k2.0",  "bw_ktqi_dense_a8",    1, 128,  256, 32, "a8g128", false, false, 0, 128, 0, RAD_BF16, false);
    run_dense_case("ktqi_dense_gemv2_sk1_suh1",  "bw_ktqi_dense_a8",    2, 256,  256, 32, "a8g128", true,  false, 0, 256, 0, RAD_BF16, false);
    run_dense_case("ktqi_dense_f16_splitk_M1",   "bw_ktqi_dense_f16",   1, 128, 2048, 66, "f16",    false, false, 0, 128, 0, RAD_F32,  false);
    run_dense_case("ktqi_dense_a8_splitk_M1",    "bw_ktqi_dense_a8",    1, 128, 2048, 32, "a8g128", false, false, 0, 128, 0, RAD_BF16, false);
    run_dense_case("ktqi_dense_a8_splitk_M8",    "bw_ktqi_dense_a8",    8, 128, 2048, 66, "a8g128", false, false, 0, 128, 0, RAD_BF16, false);
    run_dense_case("ktqi_dense_a8_splitk_M64",   "bw_ktqi_dense_a8",   64, 128, 2048, 66, "a8g128", false, false, 0, 128, 1, RAD_BF16, false);
    run_dense_case("ktqi_dense_a8t_M129",        "bw_ktqi_dense_a8",  129, 128,  256, 66, "a8t",    false, false, 0, 128, 0, RAD_BF16, false);
    run_dense_case("ktqi_dense_a8g256_M129",     "bw_ktqi_dense_a8",  129, 128,  512, 66, "a8g256", false, false, 0, 128, 0, RAD_BF16, false);

    /* 3c. External AQ consumer parity on ktqi_dense (with poisoned stale `a` per ktqi_abi.h:35):
     *     covers GEMV<2>/<4>/<8> (SK=1 inline & SK>1 Split-K, stacked suh1, r16, tail M=7, row span),
     *     IMMA aq_i8 (M=32 i8v), and HMMA aq_f16 (M=4). */
    {
        auto run_ext_aq = [&](const char* label, const char* kname,
                              int64_t M, int64_t N, int64_t K, int mode /*0=xb,1=i8,2=f16*/,
                              bool stacked, bool r16, int64_t row0, int64_t rec_rows) {
            const int m = 66;
            char rstr[16];
            ktqi_rate_str(m, rstr);
            std::vector<uint32_t> h_rec = make_rec_words(rec_rows, K, m);
            std::vector<uint16_t> h_suh = make_f16_vec(static_cast<size_t>(K), 1.0f);
            std::vector<uint16_t> h_su1 = stacked ? make_f16_vec(static_cast<size_t>(K), 1.0f) : std::vector<uint16_t>();
            std::vector<uint16_t> h_svh = make_f16_vec(static_cast<size_t>(rec_rows), 1.0f);
            RadEncoding enc{};
            if (r16) ktqi_encoding_make_r16(m, KTQI_CB_MAD, 0, rec_rows, K, &enc);
            else     ktqi_encoding_make(m, KTQI_CB_MAD, stacked ? 1 : 0, rec_rows, K, &enc);

            std::vector<RadParam> ps_lay = {
                P_I("M", M), P_I("N", N), P_I("K", K),
                P_S("rate", rstr), P_S("codebook", "mad"), P_S("act", mode == 2 ? "f16" : "a8g128")
            };
            if (row0 != 0 || rec_rows != N) {
                ps_lay.push_back(P_I("row0", row0));
                ps_lay.push_back(P_I("rec_rows", rec_rows));
            }
            RadTensor pl_rec = make_2d(h_rec.data(), RAD_U32, rec_rows / 16, ktqi_row_words(K, m));
            const int sel = KTQI_PLANE_RECORD;
            RadLayout lay{};
            const RadKernelInfo* kw = bw.find_kernel(kname);
            if (kw->layout(ps_lay.data(), static_cast<int>(ps_lay.size()), KTQI_OPD_RECORD, &enc, &sel, &pl_rec, 1, &lay) != RAD_OK) {
                fail_msg(label, "layout failed"); return;
            }
            std::vector<uint8_t> h_tiles(static_cast<size_t>(lay.bytes), 0);
            kw->relayout(ps_lay.data(), static_cast<int>(ps_lay.size()), KTQI_OPD_RECORD, &enc, &sel, &pl_rec, 1, h_tiles.data(), lay.bytes);

            std::vector<uint16_t> h_x      = make_bf16_vec(static_cast<size_t>(M * K), 0.75f);
            std::vector<uint16_t> h_x_zero(static_cast<size_t>(M * K), 0); /* stale `a`: proves `aq` is consumed */
            std::vector<uint16_t> h_pad    = make_f16_vec(static_cast<size_t>(K), 1.0f);
            const int mats = stacked ? 2 : 1;
            const int planes = 1 + mats, plane = 1;
            const int64_t aq_ld = (mode == 0) ? ktqi_aq_xb_row_bytes(K, planes)
                                : (mode == 1) ? ((ktqi_aq_row_bytes(K, planes) + 15) & ~15LL)
                                              : ktqi_prep_row_elems(K, planes);
            const size_t aq_bytes = static_cast<size_t>(M * aq_ld * (mode == 2 ? 2 : 1));
            std::vector<uint8_t> h_aq(aq_bytes, 0);

            if (mode == 2) {
                const RadParam pp[] = { P_I("M", M), P_I("K", K), P_I("planes", planes) };
                RadTensor pt[KTQI_PREP_N_OPD] = {};
                pt[KTQI_PREP_X]      = make_2d(h_x.data(), RAD_BF16, M, K);
                pt[KTQI_PREP_S0 + 0] = make_1d(h_pad.data(), RAD_F16, K);
                pt[KTQI_PREP_S0 + 1] = make_1d(h_suh.data(), RAD_F16, K);
                if (stacked) pt[KTQI_PREP_S0 + 2] = make_1d(h_su1.data(), RAD_F16, K);
                pt[KTQI_PREP_OUT]    = make_2d(h_aq.data(), RAD_F16, M, aq_ld);
                RadArgs pa{}; pa.t = pt; pa.n_t = KTQI_PREP_N_OPD; pa.p = pp; pa.n_p = 3;
                if (!launch_ref_ok(ref, KTQI_OP_PREP, pa)) { fail_msg(label, "prep libref failed"); return; }
            } else {
                const RadParam pa_p[] = { P_I("M", M), P_I("K", K), P_I("planes", planes),
                                          P_S("pre", "none"), P_S("form", mode == 0 ? "xb" : "int8") };
                RadTensor at[KTQI_AQ_N_OPD] = {};
                at[KTQI_AQ_X]      = make_2d(h_x.data(), RAD_BF16, M, K);
                at[KTQI_AQ_S0 + 0] = make_1d(h_pad.data(), RAD_F16, K);
                at[KTQI_AQ_S0 + 1] = make_1d(h_suh.data(), RAD_F16, K);
                if (stacked) at[KTQI_AQ_S0 + 2] = make_1d(h_su1.data(), RAD_F16, K);
                at[KTQI_AQ_OUT]    = make_2d(h_aq.data(), RAD_U8, M, aq_ld);
                RadArgs aa{}; aa.t = at; aa.n_t = KTQI_AQ_N_OPD; aa.p = pa_p; aa.n_p = 5;
                if (!launch_ref_ok(ref, KTQI_OP_ACTQ, aa)) { fail_msg(label, "actq libref failed"); return; }
            }

            std::vector<RadParam> dp = ps_lay;
            dp.push_back(P_I("aq_planes", planes));
            dp.push_back(P_I("aq_plane", plane));
            if (mode == 1) dp.push_back(P_I("int8_verify", 1));

            std::vector<uint16_t> y_ref(static_cast<size_t>(M * N), 0), y_bw(static_cast<size_t>(M * N), 0);
            RadTensor rt[KTQI_N_OPD] = {};
            rt[KTQI_OPD_A]      = make_2d(h_x_zero.data(), RAD_BF16, M, K);
            rt[KTQI_OPD_RECORD] = make_2d(h_tiles.data(), lay.dtype, rec_rows / 16, ktqi_row_words(K, m));
            rt[KTQI_OPD_SUH]    = make_1d(h_suh.data(), RAD_F16, K);
            rt[KTQI_OPD_SVH]    = make_1d(h_svh.data(), RAD_F16, rec_rows);
            if (stacked) rt[KTQI_OPD_SUH1] = make_1d(h_su1.data(), RAD_F16, K);
            rt[KTQI_OPD_Y]      = make_2d(y_ref.data(), RAD_BF16, M, N);
            rt[KTQI_OPD_AQ]     = make_2d(h_aq.data(), mode == 2 ? RAD_F16 : RAD_U8, M, aq_ld);
            RadArgs ra{}; ra.t = rt; ra.n_t = KTQI_N_OPD; ra.p = dp.data(); ra.n_p = static_cast<int>(dp.size());
            if (!launch_ref_ok(ref, KTQI_OP_NT, ra)) { fail_msg(label, "dense libref failed"); return; }

            const int64_t scr_b = kw->scratch(&ra);
            DevBuf d_x(h_x_zero.size() * 2), d_t(h_tiles.size()), d_su(h_suh.size() * 2),
                   d_su1(stacked ? h_su1.size() * 2 : 0),
                   d_sv(h_svh.size() * 2), d_y(y_bw.size() * 2), d_aq(aq_bytes),
                   d_scr(static_cast<size_t>(scr_b > 0 ? scr_b : 256));
            d_x.upload(h_x_zero.data()); d_t.upload(h_tiles.data()); d_su.upload(h_suh.data());
            if (stacked) d_su1.upload(h_su1.data());
            d_sv.upload(h_svh.data()); d_aq.upload(h_aq.data());
            RadTensor bt[KTQI_N_OPD] = {};
            bt[KTQI_OPD_A]      = make_2d(d_x.ptr, RAD_BF16, M, K);
            bt[KTQI_OPD_RECORD] = make_2d(d_t.ptr, lay.dtype, rec_rows / 16, ktqi_row_words(K, m));
            bt[KTQI_OPD_SUH]    = make_1d(d_su.ptr, RAD_F16, K);
            bt[KTQI_OPD_SVH]    = make_1d(d_sv.ptr, RAD_F16, rec_rows);
            if (stacked) bt[KTQI_OPD_SUH1] = make_1d(d_su1.ptr, RAD_F16, K);
            bt[KTQI_OPD_Y]      = make_2d(d_y.ptr, RAD_BF16, M, N);
            bt[KTQI_OPD_AQ]     = make_2d(d_aq.ptr, mode == 2 ? RAD_F16 : RAD_U8, M, aq_ld);
            RadArgs ba{}; ba.t = bt; ba.n_t = KTQI_N_OPD; ba.p = dp.data(); ba.n_p = static_cast<int>(dp.size());
            ba.scratch = d_scr.ptr; ba.scratch_bytes = scr_b;
            if (!launch_bw_ok(bw, kname, ba, s)) { fail_msg(label, "libbw failed"); return; }
            if (g_dry_run) {
                bool nz = false;
                for (uint16_t v : y_ref) if (v != 0) { nz = true; break; }
                report(label, KTQI_OP_NT, nz, nz ? 0.0 : 1.0, 0.0);
                return;
            }
            d_y.download(y_bw.data());
            const double err = bf16_ulp_check(y_ref, y_bw, 2.0, 1e-2);
            report(label, KTQI_OP_NT, err <= 1.0, err, 1.0);
        };
        run_ext_aq("ktqi_dense_ext_aq_xb_M2_suh1",  "bw_ktqi_dense_a8",   2, 256,  256, 0, true,  false,   0, 256);
        run_ext_aq("ktqi_dense_ext_aq_xb_M4_span",  "bw_ktqi_dense_a8",   4, 128,  256, 0, false, false, 128, 256);
        run_ext_aq("ktqi_dense_ext_aq_xb_M4_sk",    "bw_ktqi_dense_a8",   4, 128, 2048, 0, false, false,   0, 128);
        run_ext_aq("ktqi_dense_ext_aq_xb_M7_r16",   "bw_ktqi_dense_a8",   7, 128,  256, 0, false, true,    0, 128);
        run_ext_aq("ktqi_dense_ext_aq_xb_M8_sk1",   "bw_ktqi_dense_a8",   8, 128,  256, 0, false, false,   0, 128);
        run_ext_aq("ktqi_dense_ext_aq_xb_M8_sk",    "bw_ktqi_dense_a8",   8, 128, 2048, 0, false, false,   0, 128);
        run_ext_aq("ktqi_dense_ext_aq_i8_M32",      "bw_ktqi_dense_a8",  32, 128, 2048, 1, false, false,   0, 128);
        run_ext_aq("ktqi_dense_ext_aq_f16_M4",      "bw_ktqi_dense_f16",  4, 128, 2048, 2, false, false,   0, 128);
    }

    /* 4. ktqi_actq across all 7 pre stages + res/xo + sandwich post/scale + int8 & xb forms + hostile guards. */
    {
        const struct {
            const char* name;
            const char* pre;
            const char* form;
            int64_t M;
            int planes;
            int res, post, scale;
            bool inplace_xo;
        } kAqCases[] = {
            { "ktqi_actq_none_i8_p3",          "none",           "int8", 4, 3, 0, 0, 0, false },
            { "ktqi_actq_none_xb_p6",          "none",           "xb",   4, 6, 0, 0, 0, false },
            { "ktqi_actq_rmsnorm_i8",          "rmsnorm",        "int8", 4, 3, 0, 0, 0, false },
            { "ktqi_actq_rmsnorm_res_inplace", "rmsnorm",        "xb",   2, 2, 1, 0, 0, true  },
            { "ktqi_actq_sandwich_post_scale", "rmsnorm",        "int8", 4, 3, 1, 1, 1, false },
            { "ktqi_actq_sandwich_xb",         "rmsnorm",        "xb",   2, 3, 1, 1, 1, true  },
            { "ktqi_actq_silu_mul",            "silu_mul",       "int8", 4, 1, 0, 0, 0, false },
            { "ktqi_actq_gelu_mul",            "gelu_mul",       "xb",   2, 1, 0, 0, 0, false },
            { "ktqi_actq_swiglu_clamped",      "swiglu_clamped", "int8", 4, 1, 0, 0, 0, false },
            { "ktqi_actq_mul",                 "mul",            "int8", 4, 2, 0, 0, 0, false },
            { "ktqi_actq_sigmoid_mul",         "sigmoid_mul",    "xb",   2, 2, 0, 0, 0, false },
        };
        const int64_t K = 256;
        for (const auto& tc : kAqCases) {
            const bool is_xb = (std::strcmp(tc.form, "xb") == 0);
            const bool is_stacked = (std::strcmp(tc.pre, "silu_mul") == 0 ||
                                     std::strcmp(tc.pre, "gelu_mul") == 0 ||
                                     std::strcmp(tc.pre, "swiglu_clamped") == 0);
            const bool is_x2 = (std::strcmp(tc.pre, "mul") == 0 ||
                                std::strcmp(tc.pre, "sigmoid_mul") == 0);
            const bool is_rms = (std::strcmp(tc.pre, "rmsnorm") == 0);
            const int64_t xcols = is_stacked ? 2 * K : K;
            const int64_t out_ld = is_xb ? ktqi_aq_xb_row_bytes(K, tc.planes)
                                         : ((ktqi_aq_row_bytes(K, tc.planes) + 15) & ~15LL);

            std::vector<uint16_t> h_x   = make_bf16_vec(static_cast<size_t>(tc.M * xcols), 1.0f);
            std::vector<uint16_t> h_x_c = h_x;
            std::vector<uint16_t> h_x2  = make_bf16_vec(static_cast<size_t>(tc.M * K), 1.0f);
            std::vector<uint16_t> h_res = make_bf16_vec(static_cast<size_t>(tc.M * K), 0.5f);
            std::vector<uint16_t> h_res_c = h_res;
            std::vector<float>    h_g(static_cast<size_t>(K), 1.0f);
            std::vector<uint16_t> h_wp  = make_bf16_vec(static_cast<size_t>(K), 1.0f);
            std::vector<uint16_t> h_sc  = { rad_f32_to_bf16(0.75f) };
            std::vector<uint16_t> h_s[KTQI_AQ_MAX_PLANES];
            for (int p = 0; p < tc.planes; ++p) h_s[p] = make_f16_vec(static_cast<size_t>(K), 1.0f);

            std::vector<uint8_t>  o_ref(static_cast<size_t>(tc.M * out_ld), 0);
            std::vector<uint8_t>  o_bw(static_cast<size_t>(tc.M * out_ld), 0);
            std::vector<uint16_t> h_ref(static_cast<size_t>(tc.M * K), 0);
            std::vector<uint16_t> h_bw(static_cast<size_t>(tc.M * K), 0);
            std::vector<uint16_t> xo_ref(static_cast<size_t>(tc.M * K), 0);
            std::vector<uint16_t> xo_bw(static_cast<size_t>(tc.M * K), 0);

            std::vector<RadParam> ps = {
                P_I("M", tc.M), P_I("K", K), P_I("planes", tc.planes),
                P_S("pre", tc.pre), P_S("form", tc.form),
            };
            if (is_rms) {
                ps.push_back(P_F("eps", 1e-6));
                ps.push_back(P_F("wadd", 0.0));
            }
            if (std::strcmp(tc.pre, "swiglu_clamped") == 0) ps.push_back(P_F("limit", 7.0));
            if (tc.res)   ps.push_back(P_I("res", 1));
            if (tc.post)  { ps.push_back(P_I("post", 1)); ps.push_back(P_F("post_eps", 1e-5)); }
            if (tc.scale) ps.push_back(P_I("scale", 1));

            RadTensor rt[KTQI_AQ_N_OPD] = {};
            rt[KTQI_AQ_X]   = make_2d(h_x.data(), RAD_BF16, tc.M, xcols);
            for (int p = 0; p < tc.planes; ++p) rt[KTQI_AQ_S0 + p] = make_1d(h_s[p].data(), RAD_F16, K);
            rt[KTQI_AQ_OUT] = make_2d(o_ref.data(), RAD_U8, tc.M, out_ld);
            if (is_x2)      rt[KTQI_AQ_X2] = make_2d(h_x2.data(), RAD_BF16, tc.M, K);
            if (is_rms)     rt[KTQI_AQ_G]  = make_1d(h_g.data(), RAD_F32, K);
            if (std::strcmp(tc.pre, "none") != 0)
                rt[KTQI_AQ_H] = make_2d(tc.inplace_xo ? h_res.data() : h_ref.data(), RAD_BF16, tc.M, K);
            if (tc.res) {
                rt[KTQI_AQ_RES] = make_2d(h_res.data(), RAD_BF16, tc.M, K);
                rt[KTQI_AQ_XO]  = make_2d(tc.inplace_xo ? h_x.data() : xo_ref.data(), RAD_BF16, tc.M, K);
            }
            if (tc.post)  rt[KTQI_AQ_WPOST]  = make_1d(h_wp.data(), RAD_BF16, K);
            if (tc.scale) rt[KTQI_AQ_SCALAR] = make_1d(h_sc.data(), RAD_BF16, 1);

            RadArgs ra{};
            ra.t = rt; ra.n_t = KTQI_AQ_N_OPD; ra.p = ps.data(); ra.n_p = static_cast<int>(ps.size());
            if (!launch_ref_ok(ref, KTQI_OP_ACTQ, ra)) { fail_msg(tc.name, "libref failed"); continue; }

            DevBuf d_x(h_x_c.size() * 2), d_o(o_bw.size()), d_x2(is_x2 ? h_x2.size() * 2 : 0);
            DevBuf d_g(is_rms ? h_g.size() * 4 : 0), d_h(h_bw.size() * 2);
            DevBuf d_res(tc.res ? h_res_c.size() * 2 : 0), d_xo(tc.res ? xo_bw.size() * 2 : 0);
            DevBuf d_wp(tc.post ? h_wp.size() * 2 : 0), d_sc(tc.scale ? 2 : 0);
            std::deque<DevBuf> d_s;
            bool up_ok = d_x.upload(h_x_c.data()) && (!is_x2 || d_x2.upload(h_x2.data())) &&
                         (!is_rms || d_g.upload(h_g.data())) && (!tc.res || d_res.upload(h_res_c.data())) &&
                         (!tc.post || d_wp.upload(h_wp.data())) && (!tc.scale || d_sc.upload(h_sc.data()));
            for (int p = 0; p < tc.planes; ++p) {
                d_s.emplace_back(h_s[p].size() * 2);
                up_ok = up_ok && d_s.back().upload(h_s[p].data());
            }
            if (!up_ok) { fail_msg(tc.name, "upload failed"); continue; }

            RadTensor bt[KTQI_AQ_N_OPD] = {};
            bt[KTQI_AQ_X]   = make_2d(d_x.ptr, RAD_BF16, tc.M, xcols);
            for (int p = 0; p < tc.planes; ++p) bt[KTQI_AQ_S0 + p] = make_1d(d_s[static_cast<size_t>(p)].ptr, RAD_F16, K);
            bt[KTQI_AQ_OUT] = make_2d(d_o.ptr, RAD_U8, tc.M, out_ld);
            if (is_x2)      bt[KTQI_AQ_X2] = make_2d(d_x2.ptr, RAD_BF16, tc.M, K);
            if (is_rms)     bt[KTQI_AQ_G]  = make_1d(d_g.ptr, RAD_F32, K);
            if (std::strcmp(tc.pre, "none") != 0)
                bt[KTQI_AQ_H] = make_2d(tc.inplace_xo ? d_res.ptr : d_h.ptr, RAD_BF16, tc.M, K);
            if (tc.res) {
                bt[KTQI_AQ_RES] = make_2d(d_res.ptr, RAD_BF16, tc.M, K);
                bt[KTQI_AQ_XO]  = make_2d(tc.inplace_xo ? d_x.ptr : d_xo.ptr, RAD_BF16, tc.M, K);
            }
            if (tc.post)  bt[KTQI_AQ_WPOST]  = make_1d(d_wp.ptr, RAD_BF16, K);
            if (tc.scale) bt[KTQI_AQ_SCALAR] = make_1d(d_sc.ptr, RAD_BF16, 1);

            RadArgs ba{};
            ba.t = bt; ba.n_t = KTQI_AQ_N_OPD; ba.p = ps.data(); ba.n_p = static_cast<int>(ps.size());
            if (!launch_bw_ok(bw, "bw_ktqi_actq", ba, s)) { fail_msg(tc.name, "libbw launch failed"); continue; }

            if (g_dry_run) {
                /* Verify non-trivial non-zero output and exact bias sum invariant for form="xb". */
                bool inv_ok = false;
                for (uint8_t b : o_ref) if (b != 0) { inv_ok = true; break; }
                if (is_xb) {
                    const int64_t xbp = ktqi_aq_xb_plane_bytes(K);
                    const int64_t nkb = K / 128;
                    for (int64_t r = 0; r < tc.M; ++r) {
                        for (int p = 0; p < tc.planes; ++p) {
                            const uint8_t* pb = o_ref.data() + r * out_ld + p * xbp;
                            const uint32_t* xb = reinterpret_cast<const uint32_t*>(pb);
                            const int32_t*  bp = reinterpret_cast<const int32_t*>(pb + 4 * K + 4 * nkb);
                            for (int64_t kb = 0; kb < nkb; ++kb) {
                                int32_t sh[2] = { 0, 0 };
                                for (int j = 0; j < 128; ++j) {
                                    const int8_t qv = static_cast<int8_t>(xb[kb * 128 + j] & 0xFFu);
                                    sh[(j >> 2) & 1] += static_cast<int32_t>(qv);
                                }
                                if (bp[2 * kb] != 126 * sh[0] || bp[2 * kb + 1] != 126 * sh[1]) inv_ok = false;
                            }
                        }
                    }
                }
                report(tc.name, KTQI_OP_ACTQ, inv_ok, inv_ok ? 0.0 : 1.0, 0.0);
                continue;
            }
            if (!d_o.download(o_bw.data())) { fail_msg(tc.name, "download failed"); continue; }
            int max_q_diff = 0;
            double max_sa_diff = 0.0;
            int bias_errs = 0;
            const int64_t nkb = K / 128;
            if (!is_xb) {
                for (int64_t r = 0; r < tc.M; ++r) {
                    for (int64_t i = 0; i < tc.planes * K; ++i) {
                        const int d = std::abs(static_cast<int>(static_cast<int8_t>(o_ref[static_cast<size_t>(r * out_ld + i)])) -
                                               static_cast<int>(static_cast<int8_t>(o_bw[static_cast<size_t>(r * out_ld + i)])));
                        if (d > max_q_diff) max_q_diff = d;
                    }
                    for (int64_t i = 0; i < tc.planes * nkb; ++i) {
                        float sr = 0.0f, sb = 0.0f;
                        std::memcpy(&sr, o_ref.data() + r * out_ld + tc.planes * K + i * 4, 4);
                        std::memcpy(&sb, o_bw.data()  + r * out_ld + tc.planes * K + i * 4, 4);
                        const double sd = std::fabs(static_cast<double>(sr) - static_cast<double>(sb));
                        if (sd > max_sa_diff) max_sa_diff = sd;
                    }
                }
            } else {
                const int64_t xbp = ktqi_aq_xb_plane_bytes(K);
                for (int64_t r = 0; r < tc.M; ++r) {
                    for (int p = 0; p < tc.planes; ++p) {
                        const uint8_t* pr = o_ref.data() + r * out_ld + p * xbp;
                        const uint8_t* pb = o_bw.data()  + r * out_ld + p * xbp;
                        for (int64_t k = 0; k < K; ++k) {
                            const int d = std::abs(static_cast<int>(static_cast<int8_t>(pr[4 * k])) -
                                                   static_cast<int>(static_cast<int8_t>(pb[4 * k])));
                            if (d > max_q_diff) max_q_diff = d;
                        }
                        for (int64_t kb = 0; kb < nkb; ++kb) {
                            float sr = 0.0f, sb = 0.0f;
                            std::memcpy(&sr, pr + 4 * K + kb * 4, 4);
                            std::memcpy(&sb, pb + 4 * K + kb * 4, 4);
                            const double sd = std::fabs(static_cast<double>(sr) - static_cast<double>(sb));
                            if (sd > max_sa_diff) max_sa_diff = sd;
                            int32_t b0 = 0, b1 = 0, sh[2] = { 0, 0 };
                            std::memcpy(&b0, pb + 4 * K + 4 * nkb + (2 * kb + 0) * 4, 4);
                            std::memcpy(&b1, pb + 4 * K + 4 * nkb + (2 * kb + 1) * 4, 4);
                            for (int j = 0; j < 128; ++j) sh[(j >> 2) & 1] += static_cast<int8_t>(pb[(kb * 128 + j) * 4]);
                            if (b0 != 126 * sh[0] || b1 != 126 * sh[1]) ++bias_errs;
                        }
                    }
                }
            }
            const bool aq_ok = (max_q_diff <= 1 && max_sa_diff <= 1e-4 && bias_errs == 0);
            report(tc.name, KTQI_OP_ACTQ, aq_ok, static_cast<double>(max_q_diff + bias_errs), 1.0);
        }

        /* All-zero block invariant: ktqi_a8.h specifies scale == 0.0f and q == 0. */
        {
            const int64_t M = 1;
            const int64_t out_ld = (ktqi_aq_row_bytes(K, 1) + 15) & ~15LL;
            std::vector<uint16_t> h_x(static_cast<size_t>(K), 0);
            std::vector<uint16_t> h_s = make_f16_vec(static_cast<size_t>(K), 1.0f);
            std::vector<uint8_t>  o_ref(static_cast<size_t>(out_ld), 0xFF);
            std::vector<uint8_t>  o_bw(static_cast<size_t>(out_ld), 0xFF);
            const RadParam ps[] = { P_I("M", M), P_I("K", K), P_I("planes", 1), P_S("pre", "none"), P_S("form", "int8") };
            RadTensor rt[KTQI_AQ_N_OPD] = {};
            rt[KTQI_AQ_X] = make_2d(h_x.data(), RAD_BF16, M, K);
            rt[KTQI_AQ_S0] = make_1d(h_s.data(), RAD_F16, K);
            rt[KTQI_AQ_OUT] = make_2d(o_ref.data(), RAD_U8, M, out_ld);
            RadArgs ra{}; ra.t = rt; ra.n_t = KTQI_AQ_N_OPD; ra.p = ps; ra.n_p = 5;
            bool ok = launch_ref_ok(ref, KTQI_OP_ACTQ, ra);
            for (int64_t i = 0; i < K; ++i) if (o_ref[static_cast<size_t>(i)] != 0) ok = false;
            for (int64_t kb = 0; kb < K / 128; ++kb) {
                float sr = 1.0f;
                std::memcpy(&sr, o_ref.data() + K + kb * 4, 4);
                if (sr != 0.0f) ok = false;
            }
            if (!g_dry_run && ok) {
                DevBuf d_x(K * 2), d_s(K * 2), d_o(static_cast<size_t>(out_ld));
                d_x.upload(h_x.data()); d_s.upload(h_s.data()); d_o.upload(o_bw.data());
                RadTensor bt[KTQI_AQ_N_OPD] = {};
                bt[KTQI_AQ_X] = make_2d(d_x.ptr, RAD_BF16, M, K);
                bt[KTQI_AQ_S0] = make_1d(d_s.ptr, RAD_F16, K);
                bt[KTQI_AQ_OUT] = make_2d(d_o.ptr, RAD_U8, M, out_ld);
                RadArgs ba{}; ba.t = bt; ba.n_t = KTQI_AQ_N_OPD; ba.p = ps; ba.n_p = 5;
                ok = launch_bw_ok(bw, "bw_ktqi_actq", ba, s) && d_o.download(o_bw.data()) &&
                     std::memcmp(o_ref.data(), o_bw.data(), static_cast<size_t>(ktqi_aq_row_bytes(K, 1))) == 0;
            }
            report("ktqi_actq_zero_block_scale0", KTQI_OP_ACTQ, ok, ok ? 0.0 : 1.0, 0.0);
        }
    }

    /* 5. ktqi_nt_prep (bit-exact multi-suh f16 rotation at M=64, K=5120 -> 983k features). */
    {
        const int64_t M = 64, K = 5120;
        const int planes = 3;
        std::vector<uint16_t> h_x = make_bf16_vec(static_cast<size_t>(M * K), 0.75f);
        std::vector<uint16_t> h_s[3] = {
            make_f16_vec(static_cast<size_t>(K), 1.0f),
            make_f16_vec(static_cast<size_t>(K), 1.0f),
            make_f16_vec(static_cast<size_t>(K), 1.0f),
        };
        std::vector<uint16_t> o_ref(static_cast<size_t>(M * planes * K), 0);
        std::vector<uint16_t> o_bw(static_cast<size_t>(M * planes * K), 0);
        const RadParam ps[] = { P_I("M", M), P_I("K", K), P_I("planes", planes) };
        RadTensor rt[KTQI_PREP_N_OPD] = {};
        rt[KTQI_PREP_X]      = make_2d(h_x.data(), RAD_BF16, M, K);
        rt[KTQI_PREP_S0 + 0] = make_1d(h_s[0].data(), RAD_F16, K);
        rt[KTQI_PREP_S0 + 1] = make_1d(h_s[1].data(), RAD_F16, K);
        rt[KTQI_PREP_S0 + 2] = make_1d(h_s[2].data(), RAD_F16, K);
        rt[KTQI_PREP_OUT]    = make_2d(o_ref.data(), RAD_F16, M, planes * K);
        RadArgs ra{};
        ra.t = rt; ra.n_t = KTQI_PREP_N_OPD; ra.p = ps; ra.n_p = 3;
        if (!launch_ref_ok(ref, KTQI_OP_PREP, ra)) {
            fail_msg("ktqi_nt_prep_p3", "libref failed");
        } else {
            DevBuf d_x(h_x.size() * 2), d_s0(K * 2), d_s1(K * 2), d_s2(K * 2), d_o(o_bw.size() * 2);
            d_x.upload(h_x.data()); d_s0.upload(h_s[0].data());
            d_s1.upload(h_s[1].data()); d_s2.upload(h_s[2].data());
            RadTensor bt[KTQI_PREP_N_OPD] = {};
            bt[KTQI_PREP_X]      = make_2d(d_x.ptr, RAD_BF16, M, K);
            bt[KTQI_PREP_S0 + 0] = make_1d(d_s0.ptr, RAD_F16, K);
            bt[KTQI_PREP_S0 + 1] = make_1d(d_s1.ptr, RAD_F16, K);
            bt[KTQI_PREP_S0 + 2] = make_1d(d_s2.ptr, RAD_F16, K);
            bt[KTQI_PREP_OUT]    = make_2d(d_o.ptr, RAD_F16, M, planes * K);
            RadArgs ba{};
            ba.t = bt; ba.n_t = KTQI_PREP_N_OPD; ba.p = ps; ba.n_p = 3;
            if (!launch_bw_ok(bw, "bw_ktqi_nt_prep", ba, s)) {
                fail_msg("ktqi_nt_prep_p3", "libbw failed");
            } else if (g_dry_run) {
                bool nz = false;
                for (uint16_t v : o_ref) if (v != 0) { nz = true; break; }
                report("ktqi_nt_prep_p3", KTQI_OP_PREP, nz, nz ? 0.0 : 1.0, 0.0);
            } else {
                d_o.download(o_bw.data());
                int diffs = 0;
                for (size_t i = 0; i < o_ref.size(); ++i) {
                    if (o_ref[i] != o_bw[i]) ++diffs;
                }
                report("ktqi_nt_prep_p3", KTQI_OP_PREP, diffs == 0, static_cast<double>(diffs), 0.0);
            }
        }
    }

    /* 6. ktqi_rerank (natural + r16 + vocab_off + out-of-range pads + pairs + in-place idx == idx_in). */
    for (int r16 = 0; r16 <= 1; ++r16) {
        const char* label = r16 ? "ktqi_rerank_r16_voff_inplace" : "ktqi_rerank_nat";
        const int64_t M = 3, N = 256, K = 2048, R = 16;
        const int64_t voff = r16 ? 128 : 0;
        const bool inplace_idx = (r16 == 1);
        const int m = 90; /* 5.625 */
        char rstr[16];
        ktqi_rate_str(m, rstr);

        std::vector<uint16_t> h_x   = make_bf16_vec(static_cast<size_t>(M * K), 0.75f);
        std::vector<uint32_t> h_rec = make_rec_words(N, K, m);
        std::vector<uint16_t> h_suh = make_f16_vec(static_cast<size_t>(K), 1.0f);
        std::vector<uint16_t> h_svh = make_f16_vec(static_cast<size_t>(N), 1.0f);
        std::vector<int32_t>  h_in(static_cast<size_t>(M * R));
        for (int64_t mi = 0; mi < M; ++mi) {
            for (int64_t r = 0; r < R; ++r) {
                /* Include 2 out-of-range pad candidates per row. */
                h_in[static_cast<size_t>(mi * R + r)] =
                    (r == R - 2) ? -1 :
                    (r == R - 1) ? static_cast<int32_t>(voff + N + 7) :
                                   static_cast<int32_t>(voff + ((mi * 17 + r * 13) % N));
            }
        }

        RadEncoding enc{};
        if (r16) ktqi_encoding_make_r16(m, KTQI_CB_MAD, 0, N, K, &enc);
        else     ktqi_encoding_make(m, KTQI_CB_MAD, 0, N, K, &enc);

        const RadParam ps_d[] = {
            P_I("M", M), P_I("N", N), P_I("K", K), P_S("rate", rstr), P_S("codebook", "mad"), P_S("act", "f16")
        };
        const RadParam ps_r[] = {
            P_I("M", M), P_I("R", R), P_I("N", N), P_I("K", K),
            P_S("rate", rstr), P_S("codebook", "mad"), P_I("vocab_off", voff)
        };
        RadTensor pl_rec = make_2d(h_rec.data(), RAD_U32, N / 16, ktqi_row_words(K, m));
        const int sel = KTQI_PLANE_RECORD;
        RadLayout lay{};
        k_df16->layout(ps_d, 6, KTQI_OPD_RECORD, &enc, &sel, &pl_rec, 1, &lay);
        std::vector<uint8_t> h_tiles(static_cast<size_t>(lay.bytes), 0);
        k_df16->relayout(ps_d, 6, KTQI_OPD_RECORD, &enc, &sel, &pl_rec, 1, h_tiles.data(), lay.bytes);

        std::vector<int32_t> h_in_ref = h_in;
        std::vector<int32_t> idx_ref(static_cast<size_t>(M * R), 0), idx_bw(static_cast<size_t>(M * R), 0);
        std::vector<float>   val_ref(static_cast<size_t>(M * R), 0.0f), val_bw(static_cast<size_t>(M * R), 0.0f);
        std::vector<float>   prs_ref(static_cast<size_t>(M * R * 2), 0.0f), prs_bw(static_cast<size_t>(M * R * 2), 0.0f);

        RadTensor rt[KTQI_RR_N_OPD] = {};
        rt[KTQI_RR_X]      = make_2d(h_x.data(), RAD_BF16, M, K);
        rt[KTQI_RR_RECORD] = make_2d(h_tiles.data(), lay.dtype, N / 16, ktqi_row_words(K, m));
        rt[KTQI_RR_SUH]    = make_1d(h_suh.data(), RAD_F16, K);
        rt[KTQI_RR_SVH]    = make_1d(h_svh.data(), RAD_F16, N);
        rt[KTQI_RR_IDX_IN] = make_2d(h_in_ref.data(), RAD_I32, M, R);
        rt[KTQI_RR_IDX]    = make_2d(inplace_idx ? h_in_ref.data() : idx_ref.data(), RAD_I32, M, R);
        rt[KTQI_RR_VAL]    = make_2d(val_ref.data(), RAD_F32, M, R);
        rt[KTQI_RR_PAIRS]  = make_3d(prs_ref.data(), RAD_F32, M, R, 2);

        RadArgs ra{};
        ra.t = rt; ra.n_t = KTQI_RR_N_OPD; ra.p = ps_r; ra.n_p = 7;
        if (!launch_ref_ok(ref, KTQI_OP_RERANK, ra)) { fail_msg(label, "libref failed"); continue; }
        if (inplace_idx) idx_ref = h_in_ref;

        const int64_t scr_b = k_rr->scratch(&ra);
        DevBuf d_x(h_x.size() * 2), d_t(h_tiles.size()), d_su(h_suh.size() * 2), d_sv(h_svh.size() * 2);
        DevBuf d_in(h_in.size() * 4), d_ix(idx_bw.size() * 4), d_va(val_bw.size() * 4), d_pr(prs_bw.size() * 4);
        DevBuf d_scr(static_cast<size_t>(scr_b > 0 ? scr_b : 256));
        d_x.upload(h_x.data()); d_t.upload(h_tiles.data());
        d_su.upload(h_suh.data()); d_sv.upload(h_svh.data()); d_in.upload(h_in.data());

        RadTensor bt[KTQI_RR_N_OPD] = {};
        bt[KTQI_RR_X]      = make_2d(d_x.ptr, RAD_BF16, M, K);
        bt[KTQI_RR_RECORD] = make_2d(d_t.ptr, lay.dtype, N / 16, ktqi_row_words(K, m));
        bt[KTQI_RR_SUH]    = make_1d(d_su.ptr, RAD_F16, K);
        bt[KTQI_RR_SVH]    = make_1d(d_sv.ptr, RAD_F16, N);
        bt[KTQI_RR_IDX_IN] = make_2d(d_in.ptr, RAD_I32, M, R);
        bt[KTQI_RR_IDX]    = make_2d(inplace_idx ? d_in.ptr : d_ix.ptr, RAD_I32, M, R);
        bt[KTQI_RR_VAL]    = make_2d(d_va.ptr, RAD_F32, M, R);
        bt[KTQI_RR_PAIRS]  = make_3d(d_pr.ptr, RAD_F32, M, R, 2);

        RadArgs ba{};
        ba.t = bt; ba.n_t = KTQI_RR_N_OPD; ba.p = ps_r; ba.n_p = 7;
        ba.scratch = d_scr.ptr; ba.scratch_bytes = scr_b;
        if (!launch_bw_ok(bw, "bw_ktqi_rerank", ba, s)) { fail_msg(label, "libbw failed"); continue; }

        if (g_dry_run) {
            /* Verify descending sort order + trailing 2 pads (-1, -inf) on every row. */
            bool ok = true;
            for (int64_t mi = 0; mi < M; ++mi) {
                for (int64_t r = 0; r < R - 2; ++r) {
                    if (idx_ref[static_cast<size_t>(mi * R + r)] < voff ||
                        idx_ref[static_cast<size_t>(mi * R + r)] >= voff + N) ok = false;
                    if (r + 1 < R - 2 && val_ref[static_cast<size_t>(mi * R + r)] < val_ref[static_cast<size_t>(mi * R + r + 1)])
                        ok = false;
                }
                if (idx_ref[static_cast<size_t>(mi * R + R - 2)] != -1 ||
                    idx_ref[static_cast<size_t>(mi * R + R - 1)] != -1 ||
                    !std::isinf(val_ref[static_cast<size_t>(mi * R + R - 1)])) ok = false;
            }
            report(label, KTQI_OP_RERANK, ok, ok ? 0.0 : 1.0, 0.0);
        } else {
            if (inplace_idx) d_in.download(idx_bw.data());
            else             d_ix.download(idx_bw.data());
            d_va.download(val_bw.data());
            d_pr.download(prs_bw.data());
            /* Bit-exact contract per ktqi_rerank.h:26-33. */
            const bool exact = (idx_ref == idx_bw) &&
                               (std::memcmp(val_ref.data(), val_bw.data(), val_ref.size() * 4) == 0) &&
                               (std::memcmp(prs_ref.data(), prs_bw.data(), prs_ref.size() * 4) == 0);
            const double err = max_abs_diff_f32(val_ref, val_bw);
            report(label, KTQI_OP_RERANK, exact, exact ? 0.0 : (err > 0.0 ? err : 1.0), 0.0);
        }
    }
}

/* ================================================================== EXL3 / KTQ Phase 2 MoE & Quantized Embeddings */

void test_ktqi_phase2(const LoadedPlugin& bw, const LoadedPlugin& ref, cudaStream_t s) {
    std::printf("\n--- EXL3 / KTQ Phase 2 MoE & Quantized Embeddings (moe_ktq_*, embed_ktqi, embed_tq, embed_lookup_packed) ---\n");

    const RadKernelInfo* k_gu  = bw.find_kernel("bw_ktqi_moe_gate_up");
    const RadKernelInfo* k_dn  = bw.find_kernel("bw_ktqi_moe_down");
    const RadKernelInfo* k_up  = bw.find_kernel("bw_ktqi_moe_up");
    const RadKernelInfo* k_gu4 = bw.find_kernel("bw_ktqi_moe_gate_up_mod4");
    const RadKernelInfo* k_dn4 = bw.find_kernel("bw_ktqi_moe_down_mod4");
    const RadKernelInfo* k_dng = bw.find_kernel("bw_ktqi_moe_down_gather");
    const RadKernelInfo* k_ek  = bw.find_kernel("bw_embed_ktqi");
    const RadKernelInfo* k_et  = bw.find_kernel("bw_embed_tq");
    const RadKernelInfo* k_ep  = bw.find_kernel("bw_host_embed_lookup_packed");
    if (!k_gu || !k_dn || !k_up || !k_gu4 || !k_dn4 || !k_dng || !k_ek || !k_et || !k_ep) {
        fail_msg("ktqi_phase2_registration", "missing one or more Phase 2 KTQ kernel rows");
        return;
    }

    auto make_f16_vec = [](size_t n, float scale) {
        std::vector<uint16_t> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = ktq_half_from_double(static_cast<double>(rand_f32(scale)));
        return v;
    };
    auto make_bf16_vec = [](size_t n, float scale) {
        std::vector<uint16_t> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = rad_f32_to_bf16(rand_f32(scale));
        return v;
    };
    auto make_rec_words = [](int64_t rows, int64_t cols, int m) {
        const size_t n = static_cast<size_t>((rows / 16) * ktqi_row_words(cols, m));
        std::vector<uint32_t> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = rand_u32();
        return v;
    };

    /* 1. Layout / relayout / unrelayout roundtrip & hostile boundary guards across MoE + embed ops. */
    {
        const int kRates[] = { 8 /*0.5*/, 36 /*2.25*/, 58 /*3.625*/, 64 /*4.0*/,
                               74 /*4.625*/, 92 /*5.75*/, 104 /*6.50*/, 128 /*8.0*/ };
        bool all_ok = true;
        for (int m : kRates) {
            char rstr[16];
            ktqi_rate_str(m, rstr);
            const int64_t N = 256, K = 256;
            RadEncoding enc_gu{}, enc_dn{};
            if (ktqi_encoding_make(m, KTQI_CB_MAD, 1, N, K, &enc_gu) != RAD_OK ||
                ktqi_encoding_make(m, KTQI_CB_MAD, 0, K, N / 2, &enc_dn) != RAD_OK) {
                all_ok = false; continue;
            }
            const RadParam ps_gu[] = {
                P_I("M", 4), P_I("N", N), P_I("K", K), P_I("n_expert", 4), P_I("top_k", 2),
                P_S("dtype", rstr), P_S("codebook", "mad"), P_I("h_rot", 0), P_I("a_rot", 0)
            };
            std::vector<uint32_t> rec = make_rec_words(N, K, m);
            RadTensor pl = make_2d(rec.data(), RAD_U32, N / 16, ktqi_row_words(K, m));
            const int sel_rec = KTQI_PLANE_RECORD;
            RadLayout lay{};
            if (k_gu->layout(ps_gu, 9, ktqi_moe_positions(KTQI_MOE_GATE_UP)->plane[0][KTQI_MP_RECORD],
                             &enc_gu, &sel_rec, &pl, 1, &lay) != RAD_OK ||
                lay.dtype != static_cast<uint32_t>(KTQI_DT_TILES) ||
                lay.align != 256 ||
                std::strcmp(lay.tag, "ktqi.tiles.kmajor") != 0) {
                all_ok = false; continue;
            }
            std::vector<uint8_t> packed(static_cast<size_t>(lay.bytes), 0);
            std::vector<uint32_t> rt(rec.size(), 0);
            RadTensor pl_rt = make_2d(rt.data(), RAD_U32, N / 16, ktqi_row_words(K, m));
            const int opd_rec = ktqi_moe_positions(KTQI_MOE_GATE_UP)->plane[0][KTQI_MP_RECORD];
            if (k_gu->relayout(ps_gu, 9, opd_rec, &enc_gu, &sel_rec, &pl, 1, packed.data(), lay.bytes) != RAD_OK ||
                k_gu->unrelayout(ps_gu, 9, opd_rec, &enc_gu, &sel_rec, packed.data(), lay.bytes, &pl_rt, 1) != RAD_OK ||
                rec != rt) {
                all_ok = false;
            }
        }
        /* Hostile boundary guards: bad rate, bad codebook, overflow scratch, non-multiple-128 dims. */
        {
            const RadParam p_ovf[] = {
                P_I("M", (1LL << 55)), P_I("N", 256), P_I("K", 128), P_I("n_expert", 4), P_I("top_k", 2),
                P_S("dtype", "4"), P_S("codebook", "mad"), P_I("a_rot", 0)
            };
            RadArgs ba{}; ba.p = p_ovf; ba.n_p = 8;
            if (k_gu->scratch(&ba) >= 0) all_ok = false;
            if (k_dng->scratch(&ba) >= 0) all_ok = false;
            const RadParam p_badk[] = {
                P_I("M", 2), P_I("N", 256), P_I("K", 100), P_I("n_expert", 4), P_I("top_k", 2),
                P_S("dtype", "4"), P_S("codebook", "mad"), P_I("a_rot", 0)
            };
            ba.p = p_badk; ba.n_p = 8;
            if (k_gu->scratch(&ba) >= 0) all_ok = false;
        }
        report("ktqi_phase2_layout_and_guards", KTQI_OP_MOE_GU, all_ok, all_ok ? 0.0 : 1.0, 0.0);
    }

    /* Helper to build a deterministic routing assignment (with optional empty experts, single active expert,
     * dropped slots, duplicate/unsorted expert slots, or cohort off[0] > 0). */
    auto build_routing = [](int64_t M, int64_t n_expert, int64_t top_k, int pattern,
                            std::vector<int32_t>& sorted_tok, std::vector<int32_t>& offsets) {
        const int64_t T = M * top_k;
        sorted_tok.assign(static_cast<size_t>(T), -1);
        offsets.assign(static_cast<size_t>(n_expert + 1), 0);
        if (pattern == 1) {
            /* Single active expert (expert 1 gets all slots, all others empty -> 0 tokens). */
            const int64_t active = (n_expert > 1) ? 1 : 0;
            for (int64_t i = 0; i < T; ++i) sorted_tok[static_cast<size_t>(i)] = static_cast<int32_t>(i);
            for (int64_t e = 0; e <= n_expert; ++e) offsets[static_cast<size_t>(e)] = (e <= active) ? 0 : static_cast<int32_t>(T);
            return;
        }
        if (pattern == 2) {
            /* Cohort off[0] > 0 + dropped slots (-1) + empty tail experts. */
            const int32_t start = static_cast<int32_t>(std::min<int64_t>(2, T / 4));
            const int32_t end   = static_cast<int32_t>(std::max<int64_t>(start, T - std::min<int64_t>(2, T / 4)));
            offsets[0] = start;
            int32_t cur = start;
            for (int64_t e = 0; e < n_expert; ++e) {
                const int32_t cnt = (e == 0 && cur < end) ? (end - cur) / 2
                                  : (e == 2 && cur < end) ? (end - cur)
                                                          : 0;
                for (int32_t i = 0; i < cnt; ++i) {
                    const int32_t pos = cur + i;
                    sorted_tok[static_cast<size_t>(pos)] = ((i == 1) && (cnt > 2)) ? -1 : pos;
                }
                cur += cnt;
                offsets[static_cast<size_t>(e + 1)] = cur;
            }
            return;
        }
        /* pattern == 0: mixed active & empty experts + unsorted slot indices. */
        std::vector<std::vector<int32_t>> buckets(static_cast<size_t>(n_expert));
        for (int64_t i = 0; i < T; ++i) {
            /* Skip last expert when n_expert >= 4 to guarantee at least one empty expert. */
            const int64_t mod = (n_expert >= 4) ? (n_expert - 1) : n_expert;
            const int64_t e = (i * 3 + (i / std::max<int64_t>(1, top_k))) % mod;
            const int32_t slot = static_cast<int32_t>(T - 1 - i);
            buckets[static_cast<size_t>(e)].push_back(slot);
        }
        int32_t pos = 0;
        offsets[0] = 0;
        for (int64_t e = 0; e < n_expert; ++e) {
            for (int32_t sl : buckets[static_cast<size_t>(e)]) sorted_tok[static_cast<size_t>(pos++)] = sl;
            offsets[static_cast<size_t>(e + 1)] = pos;
        }
    };

    /* 2. Stacked MoE runner for moe_ktq_gate_up, moe_ktq_down, moe_ktq_up, _mod4. */
    auto run_moe_case = [&](const char* label, int op, const char* kname,
                            int64_t M, int64_t n_expert, int64_t top_k,
                            const int64_t N_q[4], const int64_t K_q[4],
                            int m, int h_rot, int glu, float limit, int pattern) {
        const KtqiMoePos* at = ktqi_moe_positions(op);
        const char* op_name = ktqi_moe_schema_at(op)->op;
        const bool is_gu = (op == KTQI_MOE_GATE_UP || op == KTQI_MOE_GATE_UP4);
        const bool is_up = (op == KTQI_MOE_UP);
        const bool is_mod4 = (op == KTQI_MOE_GATE_UP4 || op == KTQI_MOE_DOWN4);
        const int n_class = is_mod4 ? 4 : 1;
        const bool tok_in = is_gu || is_up;
        const int64_t T = M * top_k;
        int64_t Nmax = N_q[0], Kmax = K_q[0];
        for (int c = 1; c < n_class; ++c) {
            if (N_q[c] > Nmax) Nmax = N_q[c];
            if (K_q[c] > Kmax) Kmax = K_q[c];
        }
        const int64_t y_cols = is_gu ? Nmax / 2 : Nmax;

        char rstr[16];
        ktqi_rate_str(m, rstr);

        std::vector<int32_t> h_sorted, h_off;
        build_routing(M, n_expert, top_k, pattern, h_sorted, h_off);

        std::vector<uint16_t> h_x = make_f16_vec(static_cast<size_t>((tok_in ? M : T) * Kmax), 0.75f);
        std::vector<uint16_t> y_ref(static_cast<size_t>(T * y_cols), rad_f32_to_bf16(0.125f));
        std::vector<uint16_t> y_bw = y_ref;

        std::vector<RadParam> ps = {
            P_I("M", M), P_I("N", N_q[0]), P_I("K", K_q[0]),
            P_I("n_expert", n_expert), P_I("top_k", top_k),
            P_S("dtype", rstr), P_S("codebook", "mad"), P_I("h_rot", h_rot),
        };
        if (is_gu) {
            ps.push_back(P_I("a_rot", 0));
            if (glu) ps.push_back(P_S("glu", "gelu_tanh"));
        }
        if (is_up) ps.push_back(P_S("act", "relu2"));
        if (limit > 0.0f) ps.push_back(P_F("limit", static_cast<double>(limit)));
        if (is_mod4) {
            ps.push_back(P_I("N_1", N_q[1])); ps.push_back(P_I("K_1", K_q[1]));
            ps.push_back(P_I("N_2", N_q[2])); ps.push_back(P_I("K_2", K_q[2]));
            ps.push_back(P_I("N_3", N_q[3])); ps.push_back(P_I("K_3", K_q[3]));
        }

        const RadKernelInfo* kw = bw.find_kernel(kname);
        /* Build stacked weight tables per class and relayout records to KTQI_DT_TILES. */
        std::vector<uint32_t> h_rec_tiles[4];
        std::vector<uint16_t> h_suh[4], h_suh1[4], h_svh[4], h_dnsuh[4];
        for (int c = 0; c < n_class; ++c) {
            const int64_t ent = ktqi_moe_class_entries(n_expert, n_class, c);
            if (ent <= 0) continue;
            const int64_t Nc = N_q[c], Kc = K_q[c], yc = is_gu ? Nc / 2 : Nc;
            const int64_t rw = ktqi_row_words(Kc, m);
            const int64_t rec_ent_words = (Nc / 16) * rw;
            h_rec_tiles[c].resize(static_cast<size_t>(ent * rec_ent_words));
            h_suh[c]  = make_f16_vec(static_cast<size_t>(ent * Kc), 1.0f);
            h_svh[c]  = make_f16_vec(static_cast<size_t>(ent * Nc), 1.0f);
            if (is_gu) h_suh1[c] = make_f16_vec(static_cast<size_t>(ent * Kc), 1.0f);
            if (tok_in && h_rot) h_dnsuh[c] = make_f16_vec(static_cast<size_t>(ent * yc), 1.0f);

            RadEncoding enc{};
            ktqi_encoding_make(m, KTQI_CB_MAD, is_gu ? 1 : 0, Nc, Kc, &enc);
            const int sel = KTQI_PLANE_RECORD;
            const int opd_rec = at->plane[c][KTQI_MP_RECORD];
            for (int64_t e = 0; e < ent; ++e) {
                std::vector<uint32_t> raw = make_rec_words(Nc, Kc, m);
                RadTensor pl = make_2d(raw.data(), RAD_U32, Nc / 16, rw);
                if (kw->relayout(ps.data(), static_cast<int>(ps.size()), opd_rec, &enc, &sel, &pl, 1,
                                 h_rec_tiles[c].data() + e * rec_ent_words, rec_ent_words * 4) != RAD_OK) {
                    fail_msg(label, "moe relayout failed"); return;
                }
            }
        }

        std::vector<RadTensor> rt(static_cast<size_t>(at->n_opd));
        std::memset(rt.data(), 0, rt.size() * sizeof(RadTensor));
        rt[static_cast<size_t>(at->x)]      = make_2d(h_x.data(), RAD_F16, tok_in ? M : T, Kmax);
        rt[static_cast<size_t>(at->y)]      = make_2d(y_ref.data(), tok_in ? RAD_F16 : RAD_BF16, T, y_cols);
        rt[static_cast<size_t>(at->sorted)] = make_1d(h_sorted.data(), RAD_I32, T);
        rt[static_cast<size_t>(at->offset)] = make_1d(h_off.data(), RAD_I32, n_expert + 1);
        for (int c = 0; c < n_class; ++c) {
            const int64_t ent = ktqi_moe_class_entries(n_expert, n_class, c);
            if (ent <= 0) continue;
            const int64_t Nc = N_q[c], Kc = K_q[c], yc = is_gu ? Nc / 2 : Nc;
            const int64_t rw = ktqi_row_words(Kc, m);
            rt[static_cast<size_t>(at->plane[c][KTQI_MP_RECORD])] = make_3d(h_rec_tiles[c].data(), KTQI_DT_TILES, ent, Nc / 16, rw);
            rt[static_cast<size_t>(at->plane[c][KTQI_MP_SUH])]    = make_2d(h_suh[c].data(), RAD_F16, ent, Kc);
            rt[static_cast<size_t>(at->plane[c][KTQI_MP_SVH])]    = make_2d(h_svh[c].data(), RAD_F16, ent, Nc);
            if (is_gu && at->plane[c][KTQI_MP_SUH1] >= 0)
                rt[static_cast<size_t>(at->plane[c][KTQI_MP_SUH1])] = make_2d(h_suh1[c].data(), RAD_F16, ent, Kc);
            if (tok_in && h_rot && at->plane[c][KTQI_MP_DN_SUH] >= 0)
                rt[static_cast<size_t>(at->plane[c][KTQI_MP_DN_SUH])] = make_2d(h_dnsuh[c].data(), RAD_F16, ent, yc);
        }

        RadArgs ra{};
        ra.t = rt.data(); ra.n_t = at->n_opd; ra.p = ps.data(); ra.n_p = static_cast<int>(ps.size());
        if (!launch_ref_ok(ref, op_name, ra)) { fail_msg(label, "libref failed"); return; }

        const int64_t scr_b = kw->scratch(&ra);
        if (scr_b <= 0) { fail_msg(label, "scratch <= 0"); return; }

        DevBuf d_x(h_x.size() * 2), d_y(y_bw.size() * 2), d_s(h_sorted.size() * 4),
               d_o(h_off.size() * 4), d_scr(static_cast<size_t>(scr_b));
        std::deque<DevBuf> d_tabs;
        bool up_ok = d_x.upload(h_x.data()) && d_y.upload(y_bw.data()) &&
                     d_s.upload(h_sorted.data()) && d_o.upload(h_off.data());
        std::vector<RadTensor> bt(static_cast<size_t>(at->n_opd));
        std::memset(bt.data(), 0, bt.size() * sizeof(RadTensor));
        bt[static_cast<size_t>(at->x)]      = make_2d(d_x.ptr, RAD_F16, tok_in ? M : T, Kmax);
        bt[static_cast<size_t>(at->y)]      = make_2d(d_y.ptr, tok_in ? RAD_F16 : RAD_BF16, T, y_cols);
        bt[static_cast<size_t>(at->sorted)] = make_1d(d_s.ptr, RAD_I32, T);
        bt[static_cast<size_t>(at->offset)] = make_1d(d_o.ptr, RAD_I32, n_expert + 1);
        for (int c = 0; c < n_class; ++c) {
            const int64_t ent = ktqi_moe_class_entries(n_expert, n_class, c);
            if (ent <= 0) continue;
            const int64_t Nc = N_q[c], Kc = K_q[c], yc = is_gu ? Nc / 2 : Nc;
            const int64_t rw = ktqi_row_words(Kc, m);
            auto add_tab = [&](int opd, uint32_t dt, const void* src, size_t bytes, int rank,
                               int64_t d0, int64_t d1, int64_t d2) {
                d_tabs.emplace_back(bytes);
                up_ok = up_ok && d_tabs.back().upload(src);
                bt[static_cast<size_t>(opd)] = (rank == 3)
                    ? make_3d(d_tabs.back().ptr, dt, d0, d1, d2)
                    : make_2d(d_tabs.back().ptr, dt, d0, d1);
            };
            add_tab(at->plane[c][KTQI_MP_RECORD], KTQI_DT_TILES, h_rec_tiles[c].data(),
                    h_rec_tiles[c].size() * 4, 3, ent, Nc / 16, rw);
            add_tab(at->plane[c][KTQI_MP_SUH], RAD_F16, h_suh[c].data(), h_suh[c].size() * 2, 2, ent, Kc, 0);
            add_tab(at->plane[c][KTQI_MP_SVH], RAD_F16, h_svh[c].data(), h_svh[c].size() * 2, 2, ent, Nc, 0);
            if (is_gu && at->plane[c][KTQI_MP_SUH1] >= 0)
                add_tab(at->plane[c][KTQI_MP_SUH1], RAD_F16, h_suh1[c].data(), h_suh1[c].size() * 2, 2, ent, Kc, 0);
            if (tok_in && h_rot && at->plane[c][KTQI_MP_DN_SUH] >= 0)
                add_tab(at->plane[c][KTQI_MP_DN_SUH], RAD_F16, h_dnsuh[c].data(), h_dnsuh[c].size() * 2, 2, ent, yc, 0);
        }
        if (!up_ok) { fail_msg(label, "upload failed"); return; }

        RadArgs ba{};
        ba.t = bt.data(); ba.n_t = at->n_opd; ba.p = ps.data(); ba.n_p = static_cast<int>(ps.size());
        ba.scratch = d_scr.ptr; ba.scratch_bytes = scr_b;
        if (!launch_bw_ok(bw, kname, ba, s)) { fail_msg(label, "libbw failed"); return; }

        if (g_dry_run) {
            bool ok = true;
            /* Verify cohort prefix [0, off[0]) untouched, dropped slots & tail [off[E], T) zeroed! */
            const uint16_t sentinel = rad_f32_to_bf16(0.125f);
            for (int64_t r = 0; r < h_off[0]; ++r) {
                for (int64_t c = 0; c < y_cols; ++c) {
                    if (y_ref[static_cast<size_t>(r * y_cols + c)] != sentinel) ok = false;
                }
            }
            for (int64_t r = h_off[static_cast<size_t>(n_expert)]; r < T; ++r) {
                for (int64_t c = 0; c < y_cols; ++c) {
                    if (y_ref[static_cast<size_t>(r * y_cols + c)] != 0) ok = false;
                }
            }
            for (int64_t r = h_off[0]; r < h_off[static_cast<size_t>(n_expert)]; ++r) {
                if (h_sorted[static_cast<size_t>(r)] < 0) {
                    for (int64_t c = 0; c < y_cols; ++c) {
                        if (y_ref[static_cast<size_t>(r * y_cols + c)] != 0) ok = false;
                    }
                }
            }
            report(label, op_name, ok, ok ? 0.0 : 1.0, 0.0);
            return;
        }
        d_y.download(y_bw.data());
        double err = 0.0;
        if (tok_in) {
            std::vector<float> fr(y_ref.size()), fb(y_bw.size());
            double sum_sq_diff = 0.0, sum_sq_ref = 0.0;
            bool nonfinite = false;
            for (size_t i = 0; i < y_ref.size(); ++i) {
                fr[i] = ktq_half_to_float(y_ref[i]);
                fb[i] = ktq_half_to_float(y_bw[i]);
                if (!std::isfinite(fr[i]) || !std::isfinite(fb[i])) {
                    nonfinite = true;
                } else {
                    const double d = static_cast<double>(fr[i]) - static_cast<double>(fb[i]);
                    const double r = static_cast<double>(fr[i]);
                    sum_sq_diff += d * d;
                    sum_sq_ref  += r * r;
                }
            }
            /* Pre-scaled FP16 MAD weight decoding matches libref's g_mad_lut bit-for-bit,
             * so tighten abs_floor back to 5e-3 while keeping the strict 5e-3 RMS relative
             * error guard and nonfinite -> infinity() guard. */
            if (nonfinite) {
                err = std::numeric_limits<double>::infinity();
            } else {
                const double elem_err  = f32_rel_check(fr, fb, 2e-2, 5e-3);
                const double rms_rel   = std::sqrt(sum_sq_diff) / std::max(std::sqrt(sum_sq_ref), 1e-12);
                const double rms_ratio = rms_rel / 5e-3;
                err = std::max(elem_err, rms_ratio);
            }
        } else {
            err = bf16_ulp_check(y_ref, y_bw, 2.0, 1e-2);
        }
        report(label, op_name, err <= 1.0, err, 1.0);
    };

    /* 2a. moe_ktq_gate_up across rates (0.5, 2.25, 3.625, 4.0, 4.625, 5.75, 6.50, 8.0), M=1..129, glu, limit, h_rot, patterns. */
    const int64_t kGuN[4] = { 256, 256, 256, 256 };
    const int64_t kGuK[4] = { 256, 256, 256, 256 };
    run_moe_case("moe_ktq_gu_M1_k0.5_silu",     KTQI_MOE_GATE_UP, "bw_ktqi_moe_gate_up",   1, 4, 2, kGuN, kGuK,   8, 0, 0, 0.0f, 0);
    run_moe_case("moe_ktq_gu_M2_k2.25_gelu",    KTQI_MOE_GATE_UP, "bw_ktqi_moe_gate_up",   2, 4, 2, kGuN, kGuK,  36, 1, 1, 0.0f, 0);
    run_moe_case("moe_ktq_gu_M8_k3.625_lim",    KTQI_MOE_GATE_UP, "bw_ktqi_moe_gate_up",   8, 4, 2, kGuN, kGuK,  58, 1, 0, 7.0f, 1);
    run_moe_case("moe_ktq_gu_M17_k4.0_cohort",  KTQI_MOE_GATE_UP, "bw_ktqi_moe_gate_up",  17, 4, 2, kGuN, kGuK,  64, 0, 0, 0.0f, 2);
    run_moe_case("moe_ktq_gu_M64_k4.625",       KTQI_MOE_GATE_UP, "bw_ktqi_moe_gate_up",  64, 4, 2, kGuN, kGuK,  74, 1, 0, 0.0f, 0);
    run_moe_case("moe_ktq_gu_M129_k5.75",       KTQI_MOE_GATE_UP, "bw_ktqi_moe_gate_up", 129, 4, 2, kGuN, kGuK,  92, 0, 0, 0.0f, 0);

    /* 2b. moe_ktq_up (NemoChonk relu2 + optional limit + h_rot). */
    const int64_t kUpN[4] = { 128, 128, 128, 128 };
    const int64_t kUpK[4] = { 256, 256, 256, 256 };
    run_moe_case("moe_ktq_up_M2_k6.50_relu2",   KTQI_MOE_UP, "bw_ktqi_moe_up", 2, 4, 2, kUpN, kUpK, 104, 0, 0, 0.0f, 0);
    run_moe_case("moe_ktq_up_M17_k8.0_lim_hrot",KTQI_MOE_UP, "bw_ktqi_moe_up",17, 4, 2, kUpN, kUpK, 128, 1, 0, 2.5f, 2);

    /* 2c. moe_ktq_down (h_rot=0 & h_rot=1, M=1, 8, 17). */
    const int64_t kDnN[4] = { 256, 256, 256, 256 };
    const int64_t kDnK[4] = { 128, 128, 128, 128 };
    run_moe_case("moe_ktq_dn_M1_k4.0_rot",      KTQI_MOE_DOWN, "bw_ktqi_moe_down",  1, 4, 2, kDnN, kDnK, 64, 0, 0, 0.0f, 0);
    run_moe_case("moe_ktq_dn_M17_k3.625_hrot",  KTQI_MOE_DOWN, "bw_ktqi_moe_down", 17, 4, 2, kDnN, kDnK, 58, 1, 0, 0.0f, 2);

    /* 2d. moe_ktq_gate_up_mod4 & moe_ktq_down_mod4 (4 variable widths). */
    const int64_t kGu4N[4] = { 512, 256, 512, 256 };
    const int64_t kGu4K[4] = { 256, 256, 256, 256 };
    const int64_t kDn4N[4] = { 256, 256, 256, 256 };
    const int64_t kDn4K[4] = { 256, 128, 256, 128 };
    run_moe_case("moe_ktq_gu4_M8_k4.0",         KTQI_MOE_GATE_UP4, "bw_ktqi_moe_gate_up_mod4", 8, 8, 2, kGu4N, kGu4K, 64, 1, 0, 0.0f, 0);
    run_moe_case("moe_ktq_dn4_M8_k4.0",         KTQI_MOE_DOWN4,    "bw_ktqi_moe_down_mod4",    8, 8, 2, kDn4N, kDn4K, 64, 1, 0, 0.0f, 0);

    /* 2e. Targeted regression checks (v3.2.0 Phase 0A):
     *   (1) Exhaustive host/device LUT equivalence across all 253 q in [-126, 126] & all 65,536 states.
     *   (2) Adversarial near-zero-u + large-g (g ~= +12, u ~= 1e-3) moe_ktq_gate_up (HMMA & GEMV).
     *   (3) Explicit nrows = 4 vs nrows = 5 GEMV/HMMA boundary routing test (expert 0: 4 rows, expert 1: 5 rows).
     *   (4) Explicit regression checks for bw_ktqi_dense_f16 (DQ), bw_ktqi_rerank (DQ), and BW_KTQI_MOE_MODE=i8. */
    {
        /* (1) Exhaustive LUT equivalence: all 253 q in [-126, 126] and all 65,536 16-bit states. */
        const float step = ktq_half_to_float(kKtqiMadStepF16);
        const float s4   = 4.0f * ktq_half_to_float(kKtqiMadKInvF16);
        bool lut_ok = (kKtqiMadStepF16 == 0x26EEu) && (step == s4);
        int mismatches = 0;
        for (int q = -126; q <= 126; ++q) {
            const uint16_t h_dev = rad_f32_to_f16(static_cast<float>(q) * step);
            const uint16_t h_ref = ktq_half_from_double(static_cast<double>(static_cast<float>(q) * s4));
            const bool normal_or_zero = ((h_dev & 0x7C00u) != 0u) || ((h_dev & 0x7FFFu) == 0u);
            if (h_dev != h_ref || !normal_or_zero) { lut_ok = false; ++mismatches; }
        }
        for (uint32_t st = 0u; st < 65536u; ++st) {
            const int q = ktqi_codebook_q(st, KTQI_CB_MAD);
            const uint16_t h_dev = rad_f32_to_f16(static_cast<float>(q) * step);
            const uint16_t h_ref = ktqi_codebook_value(st, KTQI_CB_MAD);
            if (h_dev != h_ref) { lut_ok = false; ++mismatches; }
        }
        report("ktqi_mad_lut_equiv_253_65536", KTQI_OP_MOE_GU, lut_ok, static_cast<double>(mismatches), 0.0);
    }

    {
        /* (2) Adversarial near-zero-u + large-g (g ~= +12, u ~= 1e-3) moe_ktq_gate_up (HMMA & GEMV). */
        const int64_t N = 256, K = 256, n_expert = 2, top_k = 1;
        const int m = 92; /* 5.75 bpw */
        const int64_t rw = ktqi_row_words(K, m);
        const int64_t rec_ent_words = (N / 16) * rw;
        char rstr[16];
        ktqi_rate_str(m, rstr);

        std::vector<uint32_t> raw0 = make_rec_words(N, K, m);
        std::vector<uint32_t> raw1 = make_rec_words(N, K, m);
        std::vector<uint16_t> h_suh(static_cast<size_t>(n_expert * K), rad_f32_to_f16(1.0f));
        std::vector<uint16_t> h_suh1(static_cast<size_t>(n_expert * K), rad_f32_to_f16(1.0f));
        std::vector<uint16_t> h_svh(static_cast<size_t>(n_expert * N), rad_f32_to_f16(1.0f));

        /* Decode expert 0 full weight matrix W[256][256] and craft x so g[0] ~= +12, u[0] ~= +1e-3. */
        KtqiView vw{};
        vw.rows = N; vw.cols = K; vw.m = m; vw.cb = KTQI_CB_MAD;
        vw.record = raw0.data(); vw.suh = h_suh.data(); vw.suh1 = h_suh1.data(); vw.svh = h_svh.data();
        std::vector<float> Wfull(static_cast<size_t>(N * K), 0.0f);
        const bool dec_ok = (ktqi_decode_rows(&vw, 0, N, Wfull.data()) == 0);
        double gg = 0.0, gu = 0.0, uu = 0.0;
        const float* wg = Wfull.data();
        const float* wu = Wfull.data() + static_cast<size_t>((N / 2) * K);
        for (int64_t k = 0; k < K; ++k) {
            gg += static_cast<double>(wg[k]) * wg[k];
            gu += static_cast<double>(wg[k]) * wu[k];
            uu += static_cast<double>(wu[k]) * wu[k];
        }
        const double det = gg * uu - gu * gu;
        const double target_g = 12.0, target_u = 1e-3;
        const double alpha = (det > 1e-12) ? (target_g * uu - target_u * gu) / det : 0.0;
        const double beta  = (det > 1e-12) ? (gg * target_u - gu * target_g) / det : 0.0;
        std::vector<uint16_t> x_row(static_cast<size_t>(K));
        double g0_exact = 0.0, u0_exact = 0.0;
        for (int64_t k = 0; k < K; ++k) {
            const uint16_t xh = rad_f32_to_f16(static_cast<float>(alpha * wg[k] + beta * wu[k]));
            x_row[static_cast<size_t>(k)] = xh;
            const double xf = static_cast<double>(ktq_half_to_float(xh));
            g0_exact += static_cast<double>(wg[k]) * xf;
            u0_exact += static_cast<double>(wu[k]) * xf;
        }
        const double expected_y0 = (g0_exact / (1.0 + std::exp(-g0_exact))) * u0_exact;
        const bool adv_regime_ok = dec_ok && det > 1e-12 &&
                                   (g0_exact > 10.0 && g0_exact < 14.0) &&
                                   (std::fabs(u0_exact) > 1e-4 && std::fabs(u0_exact) < 2e-2) &&
                                   (std::fabs(expected_y0) > 1e-3);

        const KtqiMoePos* at = ktqi_moe_positions(KTQI_MOE_GATE_UP);
        for (int64_t M_adv : { (int64_t)2, (int64_t)16 }) {
            const char* label = (M_adv == 2) ? "moe_ktq_gu_adv_nearzero_u_gemv"
                                             : "moe_ktq_gu_adv_nearzero_u_hmma";
            if (!adv_regime_ok) { fail_msg(label, "adversarial g~=12, u~=1e-3 regime construction failed"); continue; }
            std::vector<int32_t> h_sorted(static_cast<size_t>(M_adv));
            for (int64_t i = 0; i < M_adv; ++i) h_sorted[static_cast<size_t>(i)] = static_cast<int32_t>(i);
            std::vector<int32_t> h_off = { 0, static_cast<int32_t>(M_adv), static_cast<int32_t>(M_adv) };
            std::vector<uint16_t> h_x(static_cast<size_t>(M_adv * K));
            for (int64_t r = 0; r < M_adv; ++r)
                std::memcpy(h_x.data() + static_cast<size_t>(r * K), x_row.data(), static_cast<size_t>(K) * 2);
            std::vector<uint16_t> y_ref(static_cast<size_t>(M_adv * (N / 2)), 0), y_bw = y_ref;

            std::vector<RadParam> ps = {
                P_I("M", M_adv), P_I("N", N), P_I("K", K),
                P_I("n_expert", n_expert), P_I("top_k", top_k),
                P_S("dtype", rstr), P_S("codebook", "mad"), P_I("h_rot", 0), P_I("a_rot", 0),
            };
            std::vector<uint32_t> h_rec_tiles(static_cast<size_t>(n_expert * rec_ent_words));
            RadEncoding enc{};
            ktqi_encoding_make(m, KTQI_CB_MAD, 1, N, K, &enc);
            const int sel = KTQI_PLANE_RECORD;
            const int opd_rec = at->plane[0][KTQI_MP_RECORD];
            RadTensor pl0 = make_2d(raw0.data(), RAD_U32, N / 16, rw);
            RadTensor pl1 = make_2d(raw1.data(), RAD_U32, N / 16, rw);
            if (k_gu->relayout(ps.data(), static_cast<int>(ps.size()), opd_rec, &enc, &sel, &pl0, 1,
                               h_rec_tiles.data(), rec_ent_words * 4) != RAD_OK ||
                k_gu->relayout(ps.data(), static_cast<int>(ps.size()), opd_rec, &enc, &sel, &pl1, 1,
                               h_rec_tiles.data() + rec_ent_words, rec_ent_words * 4) != RAD_OK) {
                fail_msg(label, "relayout failed"); continue;
            }
            std::vector<RadTensor> rt(static_cast<size_t>(at->n_opd));
            std::memset(rt.data(), 0, rt.size() * sizeof(RadTensor));
            rt[static_cast<size_t>(at->x)]      = make_2d(h_x.data(), RAD_F16, M_adv, K);
            rt[static_cast<size_t>(at->y)]      = make_2d(y_ref.data(), RAD_F16, M_adv, N / 2);
            rt[static_cast<size_t>(at->sorted)] = make_1d(h_sorted.data(), RAD_I32, M_adv);
            rt[static_cast<size_t>(at->offset)] = make_1d(h_off.data(), RAD_I32, n_expert + 1);
            rt[static_cast<size_t>(at->plane[0][KTQI_MP_RECORD])] = make_3d(h_rec_tiles.data(), KTQI_DT_TILES, n_expert, N / 16, rw);
            rt[static_cast<size_t>(at->plane[0][KTQI_MP_SUH])]    = make_2d(h_suh.data(), RAD_F16, n_expert, K);
            rt[static_cast<size_t>(at->plane[0][KTQI_MP_SVH])]    = make_2d(h_svh.data(), RAD_F16, n_expert, N);
            rt[static_cast<size_t>(at->plane[0][KTQI_MP_SUH1])]   = make_2d(h_suh1.data(), RAD_F16, n_expert, K);
            RadArgs ra{}; ra.t = rt.data(); ra.n_t = at->n_opd; ra.p = ps.data(); ra.n_p = static_cast<int>(ps.size());
            if (!launch_ref_ok(ref, KTQI_OP_MOE_GU, ra)) { fail_msg(label, "libref failed"); continue; }

            const int64_t scr_b = k_gu->scratch(&ra);
            if (scr_b <= 0) { fail_msg(label, "scratch <= 0"); continue; }
            DevBuf d_x(h_x.size() * 2), d_y(y_bw.size() * 2), d_s(h_sorted.size() * 4), d_o(h_off.size() * 4),
                   d_rec(h_rec_tiles.size() * 4), d_su(h_suh.size() * 2), d_sv(h_svh.size() * 2),
                   d_su1(h_suh1.size() * 2), d_scr(static_cast<size_t>(scr_b));
            d_x.upload(h_x.data()); d_y.upload(y_bw.data()); d_s.upload(h_sorted.data()); d_o.upload(h_off.data());
            d_rec.upload(h_rec_tiles.data()); d_su.upload(h_suh.data()); d_sv.upload(h_svh.data()); d_su1.upload(h_suh1.data());
            std::vector<RadTensor> bt(static_cast<size_t>(at->n_opd));
            std::memset(bt.data(), 0, bt.size() * sizeof(RadTensor));
            bt[static_cast<size_t>(at->x)]      = make_2d(d_x.ptr, RAD_F16, M_adv, K);
            bt[static_cast<size_t>(at->y)]      = make_2d(d_y.ptr, RAD_F16, M_adv, N / 2);
            bt[static_cast<size_t>(at->sorted)] = make_1d(d_s.ptr, RAD_I32, M_adv);
            bt[static_cast<size_t>(at->offset)] = make_1d(d_o.ptr, RAD_I32, n_expert + 1);
            bt[static_cast<size_t>(at->plane[0][KTQI_MP_RECORD])] = make_3d(d_rec.ptr, KTQI_DT_TILES, n_expert, N / 16, rw);
            bt[static_cast<size_t>(at->plane[0][KTQI_MP_SUH])]    = make_2d(d_su.ptr, RAD_F16, n_expert, K);
            bt[static_cast<size_t>(at->plane[0][KTQI_MP_SVH])]    = make_2d(d_sv.ptr, RAD_F16, n_expert, N);
            bt[static_cast<size_t>(at->plane[0][KTQI_MP_SUH1])]   = make_2d(d_su1.ptr, RAD_F16, n_expert, K);
            RadArgs ba{}; ba.t = bt.data(); ba.n_t = at->n_opd; ba.p = ps.data(); ba.n_p = static_cast<int>(ps.size());
            ba.scratch = d_scr.ptr; ba.scratch_bytes = scr_b;
            if (!launch_bw_ok(bw, "bw_ktqi_moe_gate_up", ba, s)) { fail_msg(label, "libbw failed"); continue; }

            /* Verify adversarial construction actually achieved large-g (g ~= +12) * near-zero-u
             * (u ~= 1e-3) and that y_ref[0] matches exact silu(g0) * u0 (never trivially zero). */
            const float y0_ref = ktq_half_to_float(y_ref[0]);
            const double y0_diff = std::fabs(static_cast<double>(y0_ref) - expected_y0);
            const double y0_tol  = std::max(5e-3, 5e-2 * std::fabs(expected_y0));
            const bool adv_hit = std::isfinite(y0_ref) && std::fabs(y0_ref) > 1e-3f && y0_diff <= y0_tol;
            if (g_dry_run) {
                report(label, KTQI_OP_MOE_GU, adv_hit, y0_diff, y0_tol);
            } else {
                d_y.download(y_bw.data());
                std::vector<float> fr(y_ref.size()), fb(y_bw.size());
                double sum_sq_diff = 0.0, sum_sq_ref = 0.0;
                bool nonfinite = false;
                for (size_t i = 0; i < y_ref.size(); ++i) {
                    fr[i] = ktq_half_to_float(y_ref[i]);
                    fb[i] = ktq_half_to_float(y_bw[i]);
                    if (!std::isfinite(fr[i]) || !std::isfinite(fb[i])) nonfinite = true;
                    else {
                        const double d = static_cast<double>(fr[i]) - static_cast<double>(fb[i]);
                        sum_sq_diff += d * d;
                        sum_sq_ref  += static_cast<double>(fr[i]) * fr[i];
                    }
                }
                const double err = nonfinite ? std::numeric_limits<double>::infinity()
                    : std::max(f32_rel_check(fr, fb, 2e-2, 5e-3),
                               (std::sqrt(sum_sq_diff) / std::max(std::sqrt(sum_sq_ref), 1e-12)) / 5e-3);
                report(label, KTQI_OP_MOE_GU, adv_hit && err <= 1.0, err, 1.0);
            }
        }
    }

    {
        /* (3) Explicit nrows = 4 vs nrows = 5 GEMV/HMMA boundary routing & continuity tests:
         *     Custom routing places exactly 4 rows on expert 0 (GEMV) and 5 rows on expert 1 (HMMA),
         *     expert 2 empty (offsets = {0, 4, 9, 9}).
         *     - paired == 0 (routing): DISTINCT weights/scales per expert & DISTINCT input rows so
         *       any misrouting between expert 0 and expert 1 immediately fails.
         *     - paired == 1 (continuity): SHARED weights on experts 0 & 1 and mirrored input rows
         *       [0..3] == [4..7] to verify exact GEMV (nrows=4) vs HMMA (nrows=5) continuity. */
        const int64_t M = 9, n_expert = 3, top_k = 1, N = 256, K = 256;
        const int m = 92;
        const int64_t rw = ktqi_row_words(K, m);
        const int64_t rec_ent_words = (N / 16) * rw;
        char rstr[16];
        ktqi_rate_str(m, rstr);
        const std::vector<int32_t> h_sorted = { 0, 1, 2, 3, 4, 5, 6, 7, 8 };
        const std::vector<int32_t> h_off    = { 0, 4, 9, 9 };

        for (int paired = 0; paired <= 1; ++paired)
        for (int is_dn = 0; is_dn <= 1; ++is_dn) {
            const int op = is_dn ? KTQI_MOE_DOWN : KTQI_MOE_GATE_UP;
            const char* kname = is_dn ? "bw_ktqi_moe_down" : "bw_ktqi_moe_gate_up";
            const char* label = paired
                ? (is_dn ? "moe_ktq_dn_boundary_4_vs_5_cont"    : "moe_ktq_gu_boundary_4_vs_5_cont")
                : (is_dn ? "moe_ktq_dn_boundary_4_vs_5_routing" : "moe_ktq_gu_boundary_4_vs_5_routing");
            const KtqiMoePos* at = ktqi_moe_positions(op);
            const char* op_name = ktqi_moe_schema_at(op)->op;
            const RadKernelInfo* kw = bw.find_kernel(kname);
            const int64_t y_cols = is_dn ? N : (N / 2);

            std::vector<uint16_t> h_x = make_f16_vec(static_cast<size_t>(M * K), 0.75f);
            if (paired) {
                std::memcpy(h_x.data() + static_cast<size_t>(4 * K), h_x.data(), static_cast<size_t>(4 * K) * 2);
            }

            std::vector<uint32_t> raw_shared = make_rec_words(N, K, m);
            std::vector<uint16_t> suh_one  = make_f16_vec(static_cast<size_t>(K), 1.0f);
            std::vector<uint16_t> svh_one  = make_f16_vec(static_cast<size_t>(N), 1.0f);
            std::vector<uint16_t> suh1_one = make_f16_vec(static_cast<size_t>(K), 1.0f);

            std::vector<uint16_t> h_suh(static_cast<size_t>(n_expert * K));
            std::vector<uint16_t> h_svh(static_cast<size_t>(n_expert * N));
            std::vector<uint16_t> h_suh1(static_cast<size_t>(n_expert * K));
            std::vector<uint32_t> h_rec_tiles(static_cast<size_t>(n_expert * rec_ent_words));
            std::vector<RadParam> ps = {
                P_I("M", M), P_I("N", N), P_I("K", K),
                P_I("n_expert", n_expert), P_I("top_k", top_k),
                P_S("dtype", rstr), P_S("codebook", "mad"), P_I("h_rot", 0),
            };
            if (!is_dn) ps.push_back(P_I("a_rot", 0));

            RadEncoding enc{};
            ktqi_encoding_make(m, KTQI_CB_MAD, is_dn ? 0 : 1, N, K, &enc);
            const int sel = KTQI_PLANE_RECORD;
            const int opd_rec = at->plane[0][KTQI_MP_RECORD];
            bool rel_ok = true;
            for (int64_t e = 0; e < n_expert; ++e) {
                std::vector<uint32_t> raw_e = paired ? raw_shared : make_rec_words(N, K, m);
                RadTensor pl = make_2d(raw_e.data(), RAD_U32, N / 16, rw);
                if (kw->relayout(ps.data(), static_cast<int>(ps.size()), opd_rec, &enc, &sel, &pl, 1,
                                 h_rec_tiles.data() + e * rec_ent_words, rec_ent_words * 4) != RAD_OK) {
                    rel_ok = false; break;
                }
                std::vector<uint16_t> su_e  = paired ? suh_one  : make_f16_vec(static_cast<size_t>(K), 1.0f);
                std::vector<uint16_t> sv_e  = paired ? svh_one  : make_f16_vec(static_cast<size_t>(N), 1.0f);
                std::vector<uint16_t> su1_e = paired ? suh1_one : make_f16_vec(static_cast<size_t>(K), 1.0f);
                std::memcpy(h_suh.data() + static_cast<size_t>(e * K), su_e.data(), static_cast<size_t>(K) * 2);
                std::memcpy(h_svh.data() + static_cast<size_t>(e * N), sv_e.data(), static_cast<size_t>(N) * 2);
                if (!is_dn) std::memcpy(h_suh1.data() + static_cast<size_t>(e * K), su1_e.data(), static_cast<size_t>(K) * 2);
            }
            if (!rel_ok) { fail_msg(label, "boundary relayout failed"); continue; }

            std::vector<uint16_t> y_ref(static_cast<size_t>(M * y_cols), 0), y_bw = y_ref;
            std::vector<RadTensor> rt(static_cast<size_t>(at->n_opd));
            std::memset(rt.data(), 0, rt.size() * sizeof(RadTensor));
            rt[static_cast<size_t>(at->x)]      = make_2d(h_x.data(), RAD_F16, M, K);
            rt[static_cast<size_t>(at->y)]      = make_2d(y_ref.data(), is_dn ? RAD_BF16 : RAD_F16, M, y_cols);
            rt[static_cast<size_t>(at->sorted)] = make_1d(const_cast<int32_t*>(h_sorted.data()), RAD_I32, M);
            rt[static_cast<size_t>(at->offset)] = make_1d(const_cast<int32_t*>(h_off.data()), RAD_I32, n_expert + 1);
            rt[static_cast<size_t>(at->plane[0][KTQI_MP_RECORD])] = make_3d(h_rec_tiles.data(), KTQI_DT_TILES, n_expert, N / 16, rw);
            rt[static_cast<size_t>(at->plane[0][KTQI_MP_SUH])]    = make_2d(h_suh.data(), RAD_F16, n_expert, K);
            rt[static_cast<size_t>(at->plane[0][KTQI_MP_SVH])]    = make_2d(h_svh.data(), RAD_F16, n_expert, N);
            if (!is_dn) rt[static_cast<size_t>(at->plane[0][KTQI_MP_SUH1])] = make_2d(h_suh1.data(), RAD_F16, n_expert, K);
            RadArgs ra{}; ra.t = rt.data(); ra.n_t = at->n_opd; ra.p = ps.data(); ra.n_p = static_cast<int>(ps.size());
            if (!launch_ref_ok(ref, op_name, ra)) { fail_msg(label, "libref failed"); continue; }

            const int64_t scr_b = kw->scratch(&ra);
            if (scr_b <= 0) { fail_msg(label, "scratch <= 0"); continue; }
            DevBuf d_x(h_x.size() * 2), d_y(y_bw.size() * 2), d_s(h_sorted.size() * 4), d_o(h_off.size() * 4),
                   d_rec(h_rec_tiles.size() * 4), d_su(h_suh.size() * 2), d_sv(h_svh.size() * 2),
                   d_su1(is_dn ? 0 : h_suh1.size() * 2), d_scr(static_cast<size_t>(scr_b));
            d_x.upload(h_x.data()); d_y.upload(y_bw.data()); d_s.upload(h_sorted.data()); d_o.upload(h_off.data());
            d_rec.upload(h_rec_tiles.data()); d_su.upload(h_suh.data()); d_sv.upload(h_svh.data());
            if (!is_dn) d_su1.upload(h_suh1.data());
            std::vector<RadTensor> bt(static_cast<size_t>(at->n_opd));
            std::memset(bt.data(), 0, bt.size() * sizeof(RadTensor));
            bt[static_cast<size_t>(at->x)]      = make_2d(d_x.ptr, RAD_F16, M, K);
            bt[static_cast<size_t>(at->y)]      = make_2d(d_y.ptr, is_dn ? RAD_BF16 : RAD_F16, M, y_cols);
            bt[static_cast<size_t>(at->sorted)] = make_1d(d_s.ptr, RAD_I32, M);
            bt[static_cast<size_t>(at->offset)] = make_1d(d_o.ptr, RAD_I32, n_expert + 1);
            bt[static_cast<size_t>(at->plane[0][KTQI_MP_RECORD])] = make_3d(d_rec.ptr, KTQI_DT_TILES, n_expert, N / 16, rw);
            bt[static_cast<size_t>(at->plane[0][KTQI_MP_SUH])]    = make_2d(d_su.ptr, RAD_F16, n_expert, K);
            bt[static_cast<size_t>(at->plane[0][KTQI_MP_SVH])]    = make_2d(d_sv.ptr, RAD_F16, n_expert, N);
            if (!is_dn) bt[static_cast<size_t>(at->plane[0][KTQI_MP_SUH1])] = make_2d(d_su1.ptr, RAD_F16, n_expert, K);
            RadArgs ba{}; ba.t = bt.data(); ba.n_t = at->n_opd; ba.p = ps.data(); ba.n_p = static_cast<int>(ps.size());
            ba.scratch = d_scr.ptr; ba.scratch_bytes = scr_b;
            if (!launch_bw_ok(bw, kname, ba, s)) { fail_msg(label, "libbw failed"); continue; }

            const bool rows_eq = (std::memcmp(y_ref.data(), y_ref.data() + static_cast<size_t>(4 * y_cols),
                                              static_cast<size_t>(4 * y_cols) * 2) == 0);
            if (g_dry_run) {
                /* Paired continuity must produce bit-identical ref rows [0..3] vs [4..7];
                 * distinct-expert routing must produce genuinely distinct rows [0..3] vs [4..7]! */
                const bool ok = paired ? rows_eq : !rows_eq;
                report(label, op_name, ok, ok ? 0.0 : 1.0, 0.0);
            } else {
                d_y.download(y_bw.data());
                double err = 0.0;
                if (!is_dn) {
                    std::vector<float> fr(y_ref.size()), fb(y_bw.size());
                    double sum_sq_diff = 0.0, sum_sq_ref = 0.0;
                    bool nonfinite = false;
                    for (size_t i = 0; i < y_ref.size(); ++i) {
                        fr[i] = ktq_half_to_float(y_ref[i]);
                        fb[i] = ktq_half_to_float(y_bw[i]);
                        if (!std::isfinite(fr[i]) || !std::isfinite(fb[i])) nonfinite = true;
                        else {
                            const double d = static_cast<double>(fr[i]) - static_cast<double>(fb[i]);
                            sum_sq_diff += d * d;
                            sum_sq_ref  += static_cast<double>(fr[i]) * fr[i];
                        }
                    }
                    err = nonfinite ? std::numeric_limits<double>::infinity()
                        : std::max(f32_rel_check(fr, fb, 2e-2, 5e-3),
                                   (std::sqrt(sum_sq_diff) / std::max(std::sqrt(sum_sq_ref), 1e-12)) / 5e-3);
                    if (paired) {
                        std::vector<float> f_gemv(fb.begin(), fb.begin() + static_cast<ptrdiff_t>(4 * y_cols));
                        std::vector<float> f_hmma(fb.begin() + static_cast<ptrdiff_t>(4 * y_cols),
                                                  fb.begin() + static_cast<ptrdiff_t>(8 * y_cols));
                        err = std::max(err, f32_rel_check(f_gemv, f_hmma, 2e-2, 5e-3));
                    }
                } else {
                    err = bf16_ulp_check(y_ref, y_bw, 2.0, 1e-2);
                    if (paired) {
                        std::vector<uint16_t> b_gemv(y_bw.begin(), y_bw.begin() + static_cast<ptrdiff_t>(4 * y_cols));
                        std::vector<uint16_t> b_hmma(y_bw.begin() + static_cast<ptrdiff_t>(4 * y_cols),
                                                     y_bw.begin() + static_cast<ptrdiff_t>(8 * y_cols));
                        err = std::max(err, bf16_ulp_check(b_gemv, b_hmma, 2.0, 1e-2));
                    }
                }
                const bool routing_distinct_ok = paired ? rows_eq : !rows_eq;
                report(label, op_name, routing_distinct_ok && err <= 1.0, err, 1.0);
            }
        }
    }

    {
        /* (4) Explicit regression checks for bw_ktqi_dense_f16 (DQ), bw_ktqi_rerank (DQ),
         *     and opt-in BW_KTQI_MOE_MODE=i8 (bw_ktqi_moe_i8_imma_kernel). */
        const bool dense_and_rerank_present =
            (bw.find_kernel("bw_ktqi_dense_f16") != nullptr) &&
            (bw.find_kernel("bw_ktqi_rerank") != nullptr) &&
            (g_tested_kernels.count("bw_ktqi_dense_f16") > 0) &&
            (g_tested_kernels.count("bw_ktqi_rerank") > 0);
        report("ktqi_phase1_dense_rerank_dq_reg", KTQI_OP_RERANK,
               dense_and_rerank_present, dense_and_rerank_present ? 0.0 : 1.0, 0.0);

        struct ScopedEnv {
            std::string prev;
            bool had = false;
            explicit ScopedEnv(const char* val) {
                const char* cur = std::getenv("BW_KTQI_MOE_MODE");
                if (cur) { had = true; prev = cur; }
                setenv("BW_KTQI_MOE_MODE", val, 1);
            }
            ~ScopedEnv() {
                if (had) setenv("BW_KTQI_MOE_MODE", prev.c_str(), 1);
                else     unsetenv("BW_KTQI_MOE_MODE");
            }
        } i8_guard("i8");

        /* Run opt-in BW_KTQI_MOE_MODE=i8 on gate_up and down at M=17 (IMMA path). */
        for (int is_dn = 0; is_dn <= 1; ++is_dn) {
            const int op = is_dn ? KTQI_MOE_DOWN : KTQI_MOE_GATE_UP;
            const char* kname = is_dn ? "bw_ktqi_moe_down" : "bw_ktqi_moe_gate_up";
            const char* label = is_dn ? "moe_ktq_i8_imma_dn_M17" : "moe_ktq_i8_imma_gu_M17";
            const KtqiMoePos* at = ktqi_moe_positions(op);
            const char* op_name = ktqi_moe_schema_at(op)->op;
            const RadKernelInfo* kw = bw.find_kernel(kname);
            const int64_t M = 17, n_expert = 4, top_k = 2, T = M * top_k;
            const int64_t N = 256, K = is_dn ? 128 : 256, y_cols = is_dn ? N : (N / 2);
            const int m = 64;
            const int64_t rw = ktqi_row_words(K, m);
            const int64_t rec_ent_words = (N / 16) * rw;
            char rstr[16];
            ktqi_rate_str(m, rstr);

            std::vector<int32_t> h_sorted, h_off;
            build_routing(M, n_expert, top_k, 0, h_sorted, h_off);
            std::vector<uint16_t> h_x = make_f16_vec(static_cast<size_t>((is_dn ? T : M) * K), 0.75f);
            std::vector<uint16_t> y_ref(static_cast<size_t>(T * y_cols), 0), y_bw = y_ref;
            std::vector<uint16_t> h_suh  = make_f16_vec(static_cast<size_t>(n_expert * K), 1.0f);
            std::vector<uint16_t> h_svh  = make_f16_vec(static_cast<size_t>(n_expert * N), 1.0f);
            std::vector<uint16_t> h_suh1 = is_dn ? std::vector<uint16_t>() : make_f16_vec(static_cast<size_t>(n_expert * K), 1.0f);
            std::vector<uint32_t> h_rec_tiles(static_cast<size_t>(n_expert * rec_ent_words));
            std::vector<RadParam> ps = {
                P_I("M", M), P_I("N", N), P_I("K", K),
                P_I("n_expert", n_expert), P_I("top_k", top_k),
                P_S("dtype", rstr), P_S("codebook", "mad"), P_I("h_rot", is_dn ? 1 : 0),
            };
            if (!is_dn) ps.push_back(P_I("a_rot", 0));

            RadEncoding enc{};
            ktqi_encoding_make(m, KTQI_CB_MAD, is_dn ? 0 : 1, N, K, &enc);
            const int sel = KTQI_PLANE_RECORD;
            const int opd_rec = at->plane[0][KTQI_MP_RECORD];
            bool rel_ok = true;
            for (int64_t e = 0; e < n_expert; ++e) {
                std::vector<uint32_t> raw = make_rec_words(N, K, m);
                RadTensor pl = make_2d(raw.data(), RAD_U32, N / 16, rw);
                if (kw->relayout(ps.data(), static_cast<int>(ps.size()), opd_rec, &enc, &sel, &pl, 1,
                                 h_rec_tiles.data() + e * rec_ent_words, rec_ent_words * 4) != RAD_OK) {
                    rel_ok = false; break;
                }
            }
            if (!rel_ok) { fail_msg(label, "i8 imma relayout failed"); continue; }

            std::vector<RadTensor> rt(static_cast<size_t>(at->n_opd));
            std::memset(rt.data(), 0, rt.size() * sizeof(RadTensor));
            rt[static_cast<size_t>(at->x)]      = make_2d(h_x.data(), RAD_F16, is_dn ? T : M, K);
            rt[static_cast<size_t>(at->y)]      = make_2d(y_ref.data(), is_dn ? RAD_BF16 : RAD_F16, T, y_cols);
            rt[static_cast<size_t>(at->sorted)] = make_1d(h_sorted.data(), RAD_I32, T);
            rt[static_cast<size_t>(at->offset)] = make_1d(h_off.data(), RAD_I32, n_expert + 1);
            rt[static_cast<size_t>(at->plane[0][KTQI_MP_RECORD])] = make_3d(h_rec_tiles.data(), KTQI_DT_TILES, n_expert, N / 16, rw);
            rt[static_cast<size_t>(at->plane[0][KTQI_MP_SUH])]    = make_2d(h_suh.data(), RAD_F16, n_expert, K);
            rt[static_cast<size_t>(at->plane[0][KTQI_MP_SVH])]    = make_2d(h_svh.data(), RAD_F16, n_expert, N);
            if (!is_dn) rt[static_cast<size_t>(at->plane[0][KTQI_MP_SUH1])] = make_2d(h_suh1.data(), RAD_F16, n_expert, K);
            RadArgs ra{}; ra.t = rt.data(); ra.n_t = at->n_opd; ra.p = ps.data(); ra.n_p = static_cast<int>(ps.size());
            if (!launch_ref_ok(ref, op_name, ra)) { fail_msg(label, "libref failed"); continue; }

            const int64_t scr_b = kw->scratch(&ra);
            if (scr_b <= 0) { fail_msg(label, "scratch <= 0"); continue; }
            DevBuf d_x(h_x.size() * 2), d_y(y_bw.size() * 2), d_s(h_sorted.size() * 4), d_o(h_off.size() * 4),
                   d_rec(h_rec_tiles.size() * 4), d_su(h_suh.size() * 2), d_sv(h_svh.size() * 2),
                   d_su1(is_dn ? 0 : h_suh1.size() * 2), d_scr(static_cast<size_t>(scr_b));
            d_x.upload(h_x.data()); d_y.upload(y_bw.data()); d_s.upload(h_sorted.data()); d_o.upload(h_off.data());
            d_rec.upload(h_rec_tiles.data()); d_su.upload(h_suh.data()); d_sv.upload(h_svh.data());
            if (!is_dn) d_su1.upload(h_suh1.data());
            std::vector<RadTensor> bt(static_cast<size_t>(at->n_opd));
            std::memset(bt.data(), 0, bt.size() * sizeof(RadTensor));
            bt[static_cast<size_t>(at->x)]      = make_2d(d_x.ptr, RAD_F16, is_dn ? T : M, K);
            bt[static_cast<size_t>(at->y)]      = make_2d(d_y.ptr, is_dn ? RAD_BF16 : RAD_F16, T, y_cols);
            bt[static_cast<size_t>(at->sorted)] = make_1d(d_s.ptr, RAD_I32, T);
            bt[static_cast<size_t>(at->offset)] = make_1d(d_o.ptr, RAD_I32, n_expert + 1);
            bt[static_cast<size_t>(at->plane[0][KTQI_MP_RECORD])] = make_3d(d_rec.ptr, KTQI_DT_TILES, n_expert, N / 16, rw);
            bt[static_cast<size_t>(at->plane[0][KTQI_MP_SUH])]    = make_2d(d_su.ptr, RAD_F16, n_expert, K);
            bt[static_cast<size_t>(at->plane[0][KTQI_MP_SVH])]    = make_2d(d_sv.ptr, RAD_F16, n_expert, N);
            if (!is_dn) bt[static_cast<size_t>(at->plane[0][KTQI_MP_SUH1])] = make_2d(d_su1.ptr, RAD_F16, n_expert, K);
            RadArgs ba{}; ba.t = bt.data(); ba.n_t = at->n_opd; ba.p = ps.data(); ba.n_p = static_cast<int>(ps.size());
            ba.scratch = d_scr.ptr; ba.scratch_bytes = scr_b;

            /* Prove the IMMA dispatch path (use_i8 == true) actually executed:
             * for moe_ktq_down with h_rot=1, FP16 needs only ub bytes (rot==false => reg_b==0),
             * whereas i8 IMMA requires ub + a8_scratch > ub and MUST reject scratch_bytes == ub
             * with RAD_E_SCRATCH on live GPU! */
            const int64_t ub_only = bw_ktqi_moe_unit_bytes(T, n_expert, BW_KTQI_MOE_RW);
            bool imma_dispatch_proved = (scr_b > ub_only);
            if (!g_dry_run && is_dn) {
                RadArgs ba_probe = ba;
                ba_probe.scratch_bytes = ub_only;
                const int rc_probe = kw->launch(&ba_probe, s);
                imma_dispatch_proved = imma_dispatch_proved && (rc_probe == RAD_E_SCRATCH);
            }
            if (!launch_bw_ok(bw, kname, ba, s)) { fail_msg(label, "libbw i8 failed"); continue; }

            if (g_dry_run) {
                /* Verify non-trivial finite reference output and valid IMMA scratch sizing. */
                bool ref_ok = imma_dispatch_proved;
                double ref_norm = 0.0;
                for (uint16_t h : y_ref) {
                    const float v = is_dn ? rad_bf16_to_f32(h) : ktq_half_to_float(h);
                    if (!std::isfinite(v)) ref_ok = false;
                    ref_norm += static_cast<double>(v) * v;
                }
                ref_ok = ref_ok && (ref_norm > 0.0);
                report(label, op_name, ref_ok, ref_ok ? 0.0 : 1.0, 0.0);
            } else {
                d_y.download(y_bw.data());
                std::vector<float> fr(y_ref.size()), fb(y_bw.size());
                double sum_sq_diff = 0.0, sum_sq_ref = 0.0;
                bool nonfinite = false;
                for (size_t i = 0; i < y_ref.size(); ++i) {
                    fr[i] = is_dn ? rad_bf16_to_f32(y_ref[i]) : ktq_half_to_float(y_ref[i]);
                    fb[i] = is_dn ? rad_bf16_to_f32(y_bw[i])  : ktq_half_to_float(y_bw[i]);
                    if (!std::isfinite(fr[i]) || !std::isfinite(fb[i])) nonfinite = true;
                    else {
                        const double d = static_cast<double>(fr[i]) - static_cast<double>(fb[i]);
                        sum_sq_diff += d * d;
                        sum_sq_ref  += static_cast<double>(fr[i]) * fr[i];
                    }
                }
                /* Opt-in a8g128 INT8 activation quantization adds ~1% RMS noise vs lossless FP16 ref. */
                const double rms_rel = nonfinite ? std::numeric_limits<double>::infinity()
                    : (std::sqrt(sum_sq_diff) / std::max(std::sqrt(sum_sq_ref), 1e-12));
                const double err = rms_rel / 3e-2;
                report(label, op_name, imma_dispatch_proved && err <= 1.0, err, 1.0);
            }
        }
    }

    /* 3. moe_ktq_down_gather: y-only (f32 ew), sh+sg(sigmoid) + bf16 ew, and hc=4 + inj + hc_h (y=null). */
    for (int sub = 0; sub < 3; ++sub) {
        const char* label = sub == 0 ? "moe_ktq_dng_M4_y_f32ew"
                          : sub == 1 ? "moe_ktq_dng_M8_sh_sg_bf16ew"
                                     : "moe_ktq_dng_M17_hc4_ynull";
        const int64_t M = sub == 0 ? 4 : (sub == 1 ? 8 : 17);
        const int64_t n_expert = 4, top_k = 2, T = M * top_k;
        const int64_t N = 256, K = 128;
        const int m = sub == 0 ? 64 : (sub == 1 ? 58 : 74);
        const int h_rot = (sub == 2) ? 1 : 0;
        const int hc    = (sub == 2) ? 4 : 0;
        const int sig   = (sub == 1) ? 1 : 0;
        const bool has_sh = (sub >= 1);
        const bool has_y  = (sub < 2);
        char rstr[16];
        ktqi_rate_str(m, rstr);

        std::vector<int32_t> h_sorted, h_off;
        build_routing(M, n_expert, top_k, sub == 1 ? 1 : 0, h_sorted, h_off);
        std::vector<uint16_t> h_x = make_f16_vec(static_cast<size_t>(T * K), 0.75f);
        std::vector<float>    h_ew_f32(static_cast<size_t>(M * top_k));
        std::vector<uint16_t> h_ew_bf16(static_cast<size_t>(M * top_k));
        for (size_t i = 0; i < h_ew_f32.size(); ++i) {
            const float w = 0.25f + 0.5f * std::fabs(rand_f32(1.0f));
            h_ew_f32[i]  = w;
            h_ew_bf16[i] = rad_f32_to_bf16(w);
        }
        std::vector<uint16_t> h_sh  = has_sh ? make_bf16_vec(static_cast<size_t>(M * N), 0.5f) : std::vector<uint16_t>();
        std::vector<uint16_t> h_sg  = has_sh ? make_bf16_vec(static_cast<size_t>(M), 0.5f)     : std::vector<uint16_t>();
        std::vector<uint16_t> h_inj = (hc > 0) ? make_bf16_vec(static_cast<size_t>(M * hc), 0.5f) : std::vector<uint16_t>();
        std::vector<uint16_t> h_hch_ref = (hc > 0) ? make_bf16_vec(static_cast<size_t>(M * hc * N), 0.5f) : std::vector<uint16_t>();
        std::vector<uint16_t> h_hch_bw  = h_hch_ref;
        std::vector<uint16_t> y_ref(static_cast<size_t>(M * N), 0), y_bw(static_cast<size_t>(M * N), 0);

        const int64_t rw = ktqi_row_words(K, m);
        const int64_t rec_ent_words = (N / 16) * rw;
        std::vector<uint32_t> h_rec_tiles(static_cast<size_t>(n_expert * rec_ent_words));
        std::vector<uint16_t> h_suh = make_f16_vec(static_cast<size_t>(n_expert * K), 1.0f);
        std::vector<uint16_t> h_svh = make_f16_vec(static_cast<size_t>(n_expert * N), 1.0f);

        std::vector<RadParam> ps = {
            P_I("M", M), P_I("N", N), P_I("K", K), P_I("n_expert", n_expert), P_I("top_k", top_k),
            P_S("dtype", rstr), P_S("codebook", "mad"), P_I("h_rot", h_rot),
            P_I("hc", hc), P_S("act", sig ? "sigmoid" : "none"),
        };
        RadEncoding enc{};
        ktqi_encoding_make(m, KTQI_CB_MAD, 0, N, K, &enc);
        const int sel = KTQI_PLANE_RECORD;
        const KtqiMoePos* at = ktqi_moe_positions(KTQI_MOE_DOWN_GATHER);
        for (int64_t e = 0; e < n_expert; ++e) {
            std::vector<uint32_t> raw = make_rec_words(N, K, m);
            RadTensor pl = make_2d(raw.data(), RAD_U32, N / 16, rw);
            k_dng->relayout(ps.data(), static_cast<int>(ps.size()), at->plane[0][KTQI_MP_RECORD],
                            &enc, &sel, &pl, 1, h_rec_tiles.data() + e * rec_ent_words, rec_ent_words * 4);
        }

        std::vector<RadTensor> rt(KTQI_DNG_N_OPD);
        std::memset(rt.data(), 0, rt.size() * sizeof(RadTensor));
        rt[KTQI_DNG_H]      = make_2d(h_x.data(), RAD_F16, T, K);
        rt[KTQI_DNG_RECORD] = make_3d(h_rec_tiles.data(), KTQI_DT_TILES, n_expert, N / 16, rw);
        rt[KTQI_DNG_SUH]    = make_2d(h_suh.data(), RAD_F16, n_expert, K);
        rt[KTQI_DNG_SVH]    = make_2d(h_svh.data(), RAD_F16, n_expert, N);
        rt[KTQI_DNG_SORTED] = make_1d(h_sorted.data(), RAD_I32, T);
        rt[KTQI_DNG_OFFSET] = make_1d(h_off.data(), RAD_I32, n_expert + 1);
        rt[KTQI_DNG_EW]     = (sub == 1) ? make_2d(h_ew_bf16.data(), RAD_BF16, M, top_k)
                                         : make_2d(h_ew_f32.data(), RAD_F32, M, top_k);
        if (has_y)  rt[KTQI_DNG_Y]  = make_2d(y_ref.data(), RAD_BF16, M, N);
        if (has_sh) {
            rt[KTQI_DNG_SH] = make_2d(h_sh.data(), RAD_BF16, M, N);
            rt[KTQI_DNG_SG] = make_2d(h_sg.data(), RAD_BF16, M, 1);
        }
        if (hc > 0) {
            rt[KTQI_DNG_INJ]  = make_2d(h_inj.data(), RAD_BF16, M, hc);
            rt[KTQI_DNG_HC_H] = make_2d(h_hch_ref.data(), RAD_BF16, M, hc * N);
        }

        RadArgs ra{}; ra.t = rt.data(); ra.n_t = KTQI_DNG_N_OPD; ra.p = ps.data(); ra.n_p = static_cast<int>(ps.size());
        if (!launch_ref_ok(ref, KTQI_OP_MOE_DNG, ra)) { fail_msg(label, "libref failed"); continue; }

        const int64_t scr_b = k_dng->scratch(&ra);
        DevBuf d_x(h_x.size() * 2), d_rec(h_rec_tiles.size() * 4), d_su(h_suh.size() * 2), d_sv(h_svh.size() * 2),
               d_s(h_sorted.size() * 4), d_o(h_off.size() * 4),
               d_ew(sub == 1 ? h_ew_bf16.size() * 2 : h_ew_f32.size() * 4),
               d_y(has_y ? y_bw.size() * 2 : 0),
               d_sh(has_sh ? h_sh.size() * 2 : 0), d_sg(has_sh ? h_sg.size() * 2 : 0),
               d_inj(hc > 0 ? h_inj.size() * 2 : 0), d_hch(hc > 0 ? h_hch_bw.size() * 2 : 0),
               d_scr(static_cast<size_t>(scr_b > 0 ? scr_b : 256));
        d_x.upload(h_x.data()); d_rec.upload(h_rec_tiles.data()); d_su.upload(h_suh.data()); d_sv.upload(h_svh.data());
        d_s.upload(h_sorted.data()); d_o.upload(h_off.data());
        if (sub == 1) d_ew.upload(h_ew_bf16.data()); else d_ew.upload(h_ew_f32.data());
        if (has_sh) { d_sh.upload(h_sh.data()); d_sg.upload(h_sg.data()); }
        if (hc > 0) { d_inj.upload(h_inj.data()); d_hch.upload(h_hch_bw.data()); }

        std::vector<RadTensor> bt(KTQI_DNG_N_OPD);
        std::memset(bt.data(), 0, bt.size() * sizeof(RadTensor));
        bt[KTQI_DNG_H]      = make_2d(d_x.ptr, RAD_F16, T, K);
        bt[KTQI_DNG_RECORD] = make_3d(d_rec.ptr, KTQI_DT_TILES, n_expert, N / 16, rw);
        bt[KTQI_DNG_SUH]    = make_2d(d_su.ptr, RAD_F16, n_expert, K);
        bt[KTQI_DNG_SVH]    = make_2d(d_sv.ptr, RAD_F16, n_expert, N);
        bt[KTQI_DNG_SORTED] = make_1d(d_s.ptr, RAD_I32, T);
        bt[KTQI_DNG_OFFSET] = make_1d(d_o.ptr, RAD_I32, n_expert + 1);
        bt[KTQI_DNG_EW]     = (sub == 1) ? make_2d(d_ew.ptr, RAD_BF16, M, top_k)
                                         : make_2d(d_ew.ptr, RAD_F32, M, top_k);
        if (has_y)  bt[KTQI_DNG_Y]  = make_2d(d_y.ptr, RAD_BF16, M, N);
        if (has_sh) {
            bt[KTQI_DNG_SH] = make_2d(d_sh.ptr, RAD_BF16, M, N);
            bt[KTQI_DNG_SG] = make_2d(d_sg.ptr, RAD_BF16, M, 1);
        }
        if (hc > 0) {
            bt[KTQI_DNG_INJ]  = make_2d(d_inj.ptr, RAD_BF16, M, hc);
            bt[KTQI_DNG_HC_H] = make_2d(d_hch.ptr, RAD_BF16, M, hc * N);
        }

        RadArgs ba{}; ba.t = bt.data(); ba.n_t = KTQI_DNG_N_OPD; ba.p = ps.data(); ba.n_p = static_cast<int>(ps.size());
        ba.scratch = d_scr.ptr; ba.scratch_bytes = scr_b;
        if (!launch_bw_ok(bw, "bw_ktqi_moe_down_gather", ba, s)) { fail_msg(label, "libbw failed"); continue; }

        if (g_dry_run) {
            bool nz = false;
            const auto& outv = has_y ? y_ref : h_hch_ref;
            for (uint16_t v : outv) if (v != 0) { nz = true; break; }
            report(label, KTQI_OP_MOE_DNG, nz, nz ? 0.0 : 1.0, 0.0);
        } else {
            double err = 0.0;
            if (has_y) {
                d_y.download(y_bw.data());
                err = std::max(err, bf16_ulp_check(y_ref, y_bw, 2.0, 1e-2));
            }
            if (hc > 0) {
                d_hch.download(h_hch_bw.data());
                err = std::max(err, bf16_ulp_check(h_hch_ref, h_hch_bw, 2.0, 1e-2));
            }
            report(label, KTQI_OP_MOE_DNG, err <= 1.0, err, 1.0);
        }
    }

    /* 4. embed_ktqi (natural + r16 + out-of-range id + M=70 dedup path). */
    for (int sub = 0; sub < 3; ++sub) {
        const char* label = sub == 0 ? "embed_ktqi_nat_M4"
                          : sub == 1 ? "embed_ktqi_r16_M4"
                                     : "embed_ktqi_dedup_M70";
        const int64_t M = (sub == 2) ? 70 : 4;
        const int64_t ne = 256, nv = 256;
        const int m = (sub == 1) ? 58 : 64;
        const int r16 = (sub == 1) ? 1 : 0;
        std::vector<int32_t> h_tok(static_cast<size_t>(M));
        for (int64_t i = 0; i < M; ++i) {
            if (i == M - 2)      h_tok[static_cast<size_t>(i)] = -1;
            else if (i == M - 1) h_tok[static_cast<size_t>(i)] = static_cast<int32_t>(nv + 5);
            else                 h_tok[static_cast<size_t>(i)] = static_cast<int32_t>((i * 17) % 12); /* duplicate tokens for dedup */
        }
        std::vector<uint32_t> h_rec = make_rec_words(nv, ne, m);
        std::vector<uint16_t> h_suh = make_f16_vec(static_cast<size_t>(ne), 1.0f);
        std::vector<uint16_t> h_svh = make_f16_vec(static_cast<size_t>(nv), 1.0f);
        std::vector<uint16_t> x_ref(static_cast<size_t>(M * ne), 0xBEEF), x_bw(static_cast<size_t>(M * ne), 0xBEEF);

        const RadParam ps[] = {
            P_I("M", M), P_I("n_embd", ne), P_I("n_vocab", nv),
            P_I("m", m), P_S("codebook", "mad"), P_I("r16", r16)
        };
        const int64_t rw = ktqi_row_words(ne, m);
        RadTensor rt[EMBED_KTQI_N_OPD] = {
            make_1d(h_tok.data(), RAD_I32, M),
            make_2d(h_rec.data(), RAD_U32, nv / 16, rw),
            make_2d(h_suh.data(), RAD_F16, 1, ne),
            make_2d(h_svh.data(), RAD_F16, nv, 1),
            make_2d(x_ref.data(), RAD_BF16, M, ne),
        };
        RadArgs ra{}; ra.t = rt; ra.n_t = EMBED_KTQI_N_OPD; ra.p = ps; ra.n_p = 6;
        if (!launch_ref_ok(ref, EMBED_KTQI_OP, ra)) { fail_msg(label, "libref failed"); continue; }

        DevBuf d_tk(h_tok.size() * 4), d_rec(h_rec.size() * 4), d_su(h_suh.size() * 2),
               d_sv(h_svh.size() * 2), d_x(x_bw.size() * 2);
        d_tk.upload(h_tok.data()); d_rec.upload(h_rec.data());
        d_su.upload(h_suh.data()); d_sv.upload(h_svh.data()); d_x.upload(x_bw.data());
        RadTensor bt[EMBED_KTQI_N_OPD] = {
            make_1d(d_tk.ptr, RAD_I32, M),
            make_2d(d_rec.ptr, RAD_U32, nv / 16, rw),
            make_2d(d_su.ptr, RAD_F16, 1, ne),
            make_2d(d_sv.ptr, RAD_F16, nv, 1),
            make_2d(d_x.ptr, RAD_BF16, M, ne),
        };
        RadArgs ba{}; ba.t = bt; ba.n_t = EMBED_KTQI_N_OPD; ba.p = ps; ba.n_p = 6;
        if (!launch_bw_ok(bw, "bw_embed_ktqi", ba, s)) { fail_msg(label, "libbw failed"); continue; }
        if (g_dry_run) {
            bool ok = true;
            for (int64_t c = 0; c < ne; ++c) {
                if (x_ref[static_cast<size_t>((M - 2) * ne + c)] != 0 ||
                    x_ref[static_cast<size_t>((M - 1) * ne + c)] != 0) ok = false;
            }
            report(label, EMBED_KTQI_OP, ok, ok ? 0.0 : 1.0, 0.0);
        } else {
            d_x.download(x_bw.data());
            const double err = bf16_ulp_check(x_ref, x_bw, 1.0, 1e-4);
            report(label, EMBED_KTQI_OP, err <= 1.0, err, 1.0);
        }
    }

    /* 5. embed_tq across bits = 2, 3, 4, 8 + out-of-range id. */
    static const uint32_t kTqDt[9] = { 0, RAD_U1, RAD_U2, RAD_U3, RAD_U4, RAD_U5, RAD_U6, RAD_U7, RAD_U8 };
    for (int bits : { 2, 3, 4, 8 }) {
        const std::string label = "embed_tq_u" + std::to_string(bits);
        const int64_t M = 4, ne = 256, nv = 32;
        const int64_t row_bytes = (ne * bits + 7) / 8;
        std::vector<int32_t> h_tok = { 0, 13, -1, 99 };
        std::vector<uint8_t> h_codes(static_cast<size_t>(nv * row_bytes));
        for (auto& b : h_codes) b = static_cast<uint8_t>(rand_u32() & 0xFFu);
        std::vector<uint16_t> h_scale = make_bf16_vec(static_cast<size_t>(nv * (ne / 128)), 0.25f);
        std::vector<float> h_tbl(static_cast<size_t>(1 << bits));
        for (size_t i = 0; i < h_tbl.size(); ++i) h_tbl[i] = rand_f32(1.0f);
        std::vector<uint16_t> x_ref(static_cast<size_t>(M * ne), 0xBEEF), x_bw(static_cast<size_t>(M * ne), 0xBEEF);

        const RadParam ps[] = { P_I("M", M), P_I("n_embd", ne), P_I("n_vocab", nv), P_I("bits", bits) };
        RadTensor rt[EMBED_TQ_N_OPD] = {
            make_1d(h_tok.data(), RAD_I32, M),
            make_2d(h_codes.data(), kTqDt[bits], nv, ne),
            make_2d(h_scale.data(), RAD_BF16, nv, ne / 128),
            make_2d(h_tbl.data(), RAD_F32, 1, static_cast<int64_t>(1) << bits),
            make_2d(x_ref.data(), RAD_BF16, M, ne),
        };
        RadArgs ra{}; ra.t = rt; ra.n_t = EMBED_TQ_N_OPD; ra.p = ps; ra.n_p = 4;
        if (!launch_ref_ok(ref, EMBED_TQ_OP, ra)) { fail_msg(label.c_str(), "libref failed"); continue; }

        DevBuf d_tk(h_tok.size() * 4), d_c(h_codes.size()), d_sc(h_scale.size() * 2),
               d_tb(h_tbl.size() * 4), d_x(x_bw.size() * 2);
        d_tk.upload(h_tok.data()); d_c.upload(h_codes.data());
        d_sc.upload(h_scale.data()); d_tb.upload(h_tbl.data()); d_x.upload(x_bw.data());
        RadTensor bt[EMBED_TQ_N_OPD] = {
            make_1d(d_tk.ptr, RAD_I32, M),
            make_2d(d_c.ptr, kTqDt[bits], nv, ne),
            make_2d(d_sc.ptr, RAD_BF16, nv, ne / 128),
            make_2d(d_tb.ptr, RAD_F32, 1, static_cast<int64_t>(1) << bits),
            make_2d(d_x.ptr, RAD_BF16, M, ne),
        };
        RadArgs ba{}; ba.t = bt; ba.n_t = EMBED_TQ_N_OPD; ba.p = ps; ba.n_p = 4;
        if (!launch_bw_ok(bw, "bw_embed_tq", ba, s)) { fail_msg(label.c_str(), "libbw failed"); continue; }
        if (g_dry_run) {
            bool ok = true;
            for (int64_t c = 0; c < ne; ++c) {
                if (x_ref[static_cast<size_t>(2 * ne + c)] != 0 ||
                    x_ref[static_cast<size_t>(3 * ne + c)] != 0) ok = false;
            }
            report(label.c_str(), EMBED_TQ_OP, ok, ok ? 0.0 : 1.0, 0.0);
        } else {
            d_x.download(x_bw.data());
            const bool exact = (x_ref == x_bw);
            report(label.c_str(), EMBED_TQ_OP, exact, exact ? 0.0 : 1.0, 0.0);
        }
    }

    /* 6. embed_lookup_packed (HOST kernel in BOTH libbw and libref: runs real bit-exact comparison even on CPU!). */
    for (int sub = 0; sub < 2; ++sub) {
        const char* label = (sub == 0) ? "embed_lookup_packed_i8" : "embed_lookup_packed_bf16";
        const int64_t nv = 16, ne = 128, M = 4;
        std::vector<float> src(static_cast<size_t>(nv * ne));
        for (auto& v : src) v = rand_f32(1.0f);
        uint8_t hdr[KTQ_HPACK_HEADER_BYTES] = {};
        std::vector<uint64_t> offs(static_cast<size_t>(nv), 0);
        std::vector<uint8_t>  stm(static_cast<size_t>(nv * ne * 2 + 4096), 0);
        std::vector<uint16_t> sc(static_cast<size_t>(nv), 0);
        int64_t used_b = 0;
        const uint32_t payload = (sub == 0) ? KTQ_HPACK_I8 : KTQ_HPACK_BF16;
        if (ktq_hpack_pack_f32(src.data(), nv, ne, payload, RAD_BF16, 0, hdr, offs.data(),
                               stm.data(), static_cast<int64_t>(stm.size()),
                               sub == 0 ? sc.data() : nullptr, &used_b) != RAD_OK) {
            fail_msg(label, "ktq_hpack_pack_f32 failed"); continue;
        }
        std::vector<int32_t> h_tok = { 0, 7, -1, 15 };
        std::vector<uint16_t> x_ref(static_cast<size_t>(M * ne), 0xBEEF);
        std::vector<uint16_t> x_bw(static_cast<size_t>(M * ne), 0xBEEF);
        const RadParam ps[] = { P_I("M", M), P_I("n_embd", ne), P_I("n_vocab", nv), P_S("dtype", "bf16") };
        RadTensor rt[EMBED_PACKED_N_OPD] = {};
        rt[EMBED_PACKED_TOKENS]  = make_1d(h_tok.data(), RAD_I32, M);
        rt[EMBED_PACKED_HEADER]  = make_2d(hdr, RAD_U8, 1, KTQ_HPACK_HEADER_BYTES);
        rt[EMBED_PACKED_OFFSETS] = make_2d(offs.data(), RAD_I64, nv, 1);
        rt[EMBED_PACKED_STREAM]  = make_2d(stm.data(), RAD_U8, 1, static_cast<int64_t>(stm.size()));
        if (sub == 0) rt[EMBED_PACKED_SCALE] = make_2d(sc.data(), RAD_BF16, nv, 1);
        rt[EMBED_PACKED_X]       = make_2d(x_ref.data(), RAD_BF16, M, ne);
        RadArgs ra{}; ra.t = rt; ra.n_t = EMBED_PACKED_N_OPD; ra.p = ps; ra.n_p = 4;

        RadTensor bt[EMBED_PACKED_N_OPD] = {};
        std::memcpy(bt, rt, sizeof(rt));
        bt[EMBED_PACKED_X] = make_2d(x_bw.data(), RAD_BF16, M, ne);
        RadArgs ba{}; ba.t = bt; ba.n_t = EMBED_PACKED_N_OPD; ba.p = ps; ba.n_p = 4;

        bool ok = launch_ref_ok(ref, EMBED_PACKED_OP, ra) &&
                  (k_ep->launch(&ba, nullptr) == RAD_OK);
        g_tested_kernels.insert(k_ep->name);
        ok = ok && (x_ref == x_bw);
        /* Negative token (row 2) must be zeroed. */
        for (int64_t c = 0; c < ne; ++c) {
            if (x_bw[static_cast<size_t>(2 * ne + c)] != 0) ok = false;
        }
        /* Out-of-range id >= n_vocab must return RAD_E_INVAL. */
        h_tok[0] = static_cast<int32_t>(nv);
        if (k_ep->launch(&ba, nullptr) != RAD_E_INVAL) ok = false;
        report(label, EMBED_PACKED_OP, ok, ok ? 0.0 : 1.0, 0.0);
    }
}

/* ================================================================== NemoChonk / ML5 + SDSA + Pixtral Vision */
void test_nemochonk_ml5_sdsa_vision(const LoadedPlugin& bw, const LoadedPlugin& ref, cudaStream_t s) {
    /* 1. add (i32) & sub_i32 */
    {
        const int64_t M = 9;
        std::vector<int32_t> ha = { 10, 20, -5, 100000000, 0, 7, 42, -99, 1234567 };
        std::vector<int32_t> hb = {  3, -4,  5,  50000000, 1, -7, 8,  99,  -34567 };
        std::vector<int32_t> y_ref(static_cast<size_t>(M), 0), y_bw(static_cast<size_t>(M), 0);
        const RadParam ps[] = { P_I("M", M), P_I("n", 1), P_S("dtype", "i32") };
        RadTensor rt[3] = { make_2d(ha.data(), RAD_I32, M, 1), make_2d(hb.data(), RAD_I32, M, 1),
                            make_2d(y_ref.data(), RAD_I32, M, 1) };
        RadArgs ra{}; ra.t = rt; ra.n_t = 3; ra.p = ps; ra.n_p = 3;
        bool ok = launch_ref_ok(ref, "add", ra);
        DevBuf da(ha.size() * 4), db(hb.size() * 4), dy(y_bw.size() * 4);
        da.upload(ha.data()); db.upload(hb.data());
        RadTensor bt[3] = { make_2d(da.ptr, RAD_I32, M, 1), make_2d(db.ptr, RAD_I32, M, 1),
                            make_2d(dy.ptr, RAD_I32, M, 1) };
        RadArgs ba{}; ba.t = bt; ba.n_t = 3; ba.p = ps; ba.n_p = 3;
        ok = ok && launch_bw_ok(bw, "bw_add", ba, s);
        if (!g_dry_run) {
            dy.download(y_bw.data());
            for (int64_t i = 0; i < M; ++i)
                if (y_bw[static_cast<size_t>(i)] != ha[static_cast<size_t>(i)] + hb[static_cast<size_t>(i)])
                    ok = false;
        } else {
            ok = ok && (y_ref[0] == 13 && y_ref[1] == 16);
        }
        report("add_i32", "add", ok, ok ? 0.0 : 1.0, 0.0);
    }
    {
        const int64_t M = 16;
        std::vector<int32_t> hx(static_cast<size_t>(M)), hs = { 17 };
        for (int64_t i = 0; i < M; ++i) hx[static_cast<size_t>(i)] = static_cast<int32_t>(i * 11 - 30);
        std::vector<int32_t> y_ref(static_cast<size_t>(M), 0), y_bw(static_cast<size_t>(M), 0);
        const RadParam ps[] = { P_I("M", M) };
        RadTensor rt[3] = { make_1d(hx.data(), RAD_I32, M), make_1d(hs.data(), RAD_I32, 1),
                            make_1d(y_ref.data(), RAD_I32, M) };
        RadArgs ra{}; ra.t = rt; ra.n_t = 3; ra.p = ps; ra.n_p = 1;
        bool ok = launch_ref_ok(ref, "sub_i32", ra);
        DevBuf dx(hx.size() * 4), ds(4), dy(y_bw.size() * 4);
        dx.upload(hx.data()); ds.upload(hs.data());
        RadTensor bt[3] = { make_1d(dx.ptr, RAD_I32, M), make_1d(ds.ptr, RAD_I32, 1),
                            make_1d(dy.ptr, RAD_I32, M) };
        RadArgs ba{}; ba.t = bt; ba.n_t = 3; ba.p = ps; ba.n_p = 1;
        ok = ok && launch_bw_ok(bw, "bw_sub_i32", ba, s);
        if (!g_dry_run) {
            dy.download(y_bw.data());
            ok = ok && (y_ref == y_bw);
        } else {
            ok = ok && (y_ref[0] == -47 && y_ref[5] == 8);
        }
        report("sub_i32", "sub_i32", ok, ok ? 0.0 : 1.0, 0.0);
    }

    /* 2. add_rmsnorm (compare against unfused libref add + rmsnorm, plus verify fuse callback) */
    {
        const int64_t M = 4, n = 256;
        std::vector<uint16_t> hx(static_cast<size_t>(M * n)), ha(static_cast<size_t>(M * n));
        std::vector<float> hw(static_cast<size_t>(n));
        for (auto& v : hx) v = rad_f32_to_bf16(rand_f32(1.0f));
        for (auto& v : ha) v = rad_f32_to_bf16(rand_f32(1.0f));
        for (auto& v : hw) v = 0.8f + 0.4f * rand_f32(1.0f);
        std::vector<uint16_t> x_ref = hx, y_ref(static_cast<size_t>(M * n), 0);
        std::vector<uint16_t> x_bw = hx, y_bw(static_cast<size_t>(M * n), 0);
        const RadParam p_add[] = { P_I("M", M), P_I("n", n), P_S("dtype", "bf16") };
        RadTensor rt_add[3] = { make_2d(x_ref.data(), RAD_BF16, M, n), make_2d(ha.data(), RAD_BF16, M, n),
                                make_2d(x_ref.data(), RAD_BF16, M, n) };
        RadArgs ra_add{}; ra_add.t = rt_add; ra_add.n_t = 3; ra_add.p = p_add; ra_add.n_p = 3;
        const RadParam p_rms[] = { P_I("M", M), P_I("n", n), P_F("eps", 1e-5), P_S("dtype", "bf16"),
                                   P_F("wadd", 0.0), P_F("mult", 1.0) };
        RadTensor rt_rms[3] = { make_2d(x_ref.data(), RAD_BF16, M, n), make_1d(hw.data(), RAD_F32, n),
                                make_2d(y_ref.data(), RAD_BF16, M, n) };
        RadArgs ra_rms{}; ra_rms.t = rt_rms; ra_rms.n_t = 3; ra_rms.p = p_rms; ra_rms.n_p = 6;
        bool ok = launch_ref_ok(ref, "add", ra_add) && launch_ref_ok(ref, "rmsnorm", ra_rms);

        const RadKernelInfo* k_ar = bw.find_kernel("bw_add_rmsnorm");
        if (!k_ar || !k_ar->replaces) {
            ok = false;
        } else {
            RadFuseStep fs0{}, fs1{}, fs2{};
            ok = ok && (k_ar->replaces(p_rms, 6, 0xFu, 0, &fs0) == RAD_OK && std::strcmp(fs0.op, "add") == 0);
            ok = ok && (k_ar->replaces(p_rms, 6, 0xFu, 1, &fs1) == RAD_OK && std::strcmp(fs1.op, "rmsnorm") == 0);
            ok = ok && (k_ar->replaces(p_rms, 6, 0xFu, 2, &fs2) == RAD_E_NOTFOUND);
        }

        DevBuf dx(hx.size() * 2), da(ha.size() * 2), dw(hw.size() * 4), dy(y_bw.size() * 2);
        dx.upload(hx.data()); da.upload(ha.data()); dw.upload(hw.data());
        RadTensor bt[4] = { make_2d(dx.ptr, RAD_BF16, M, n), make_2d(da.ptr, RAD_BF16, M, n),
                            make_1d(dw.ptr, RAD_F32, n), make_2d(dy.ptr, RAD_BF16, M, n) };
        RadArgs ba{}; ba.t = bt; ba.n_t = 4; ba.p = p_rms; ba.n_p = 6;
        ok = ok && launch_bw_ok(bw, "bw_add_rmsnorm", ba, s);
        double err = 0.0;
        if (!g_dry_run) {
            dx.download(x_bw.data()); dy.download(y_bw.data());
            err = std::max(bf16_ulp_check(x_ref, x_bw, 1.0, 1e-5), bf16_ulp_check(y_ref, y_bw, 2.0, 1e-4));
            ok = ok && (err <= 1.0);
        }
        report("add_rmsnorm_bf16", "add_rmsnorm", ok, err, 1.0);
    }

    /* 3. relu2_clamped, relu2_clamped_quant_fp8 (g=32 ue8m0 + active_rows & g=64), relu2_clamped_had_quant_i8g (g=128 & g=256) */
    for (int rnd = 0; rnd <= 1; ++rnd) {
        const int64_t M = 4, n = 256;
        std::vector<uint16_t> hx(static_cast<size_t>(M * n));
        for (auto& v : hx) v = rad_f32_to_bf16(rand_f32(8.0f));
        std::vector<uint16_t> y_ref(static_cast<size_t>(M * n), 0), y_bw(static_cast<size_t>(M * n), 0);
        const RadParam ps[] = { P_I("M", M), P_I("n", n), P_F("limit", 16.0), P_I("round", rnd), P_S("dtype", "bf16") };
        RadTensor rt[2] = { make_2d(hx.data(), RAD_BF16, M, n), make_2d(y_ref.data(), RAD_BF16, M, n) };
        RadArgs ra{}; ra.t = rt; ra.n_t = 2; ra.p = ps; ra.n_p = 5;
        bool ok = launch_ref_ok(ref, "relu2_clamped", ra);
        DevBuf dx(hx.size() * 2), dy(y_bw.size() * 2);
        dx.upload(hx.data());
        RadTensor bt[2] = { make_2d(dx.ptr, RAD_BF16, M, n), make_2d(dy.ptr, RAD_BF16, M, n) };
        RadArgs ba{}; ba.t = bt; ba.n_t = 2; ba.p = ps; ba.n_p = 5;
        ok = ok && launch_bw_ok(bw, "bw_relu2_clamped", ba, s);
        double err = 0.0;
        if (!g_dry_run) {
            dy.download(y_bw.data());
            err = bf16_ulp_check(y_ref, y_bw, 2.0, 1e-4);
            ok = ok && (err <= 1.0);
        }
        report(rnd ? "relu2_clamped_round1" : "relu2_clamped_round0", "relu2_clamped", ok, err, 1.0);
    }
    for (int sub = 0; sub < 2; ++sub) {
        const int64_t M = 5, n = 256, g = (sub == 0) ? 32 : 64, ngrp = n / g;
        std::vector<uint16_t> hx(static_cast<size_t>(M * n));
        for (auto& v : hx) v = rad_f32_to_bf16(rand_f32(8.0f));
        std::vector<uint8_t>  q_ref(static_cast<size_t>(M * n), 0), q_bw(static_cast<size_t>(M * n), 0);
        std::vector<float>    s_ref(static_cast<size_t>(M * ngrp), 0.0f), s_bw(static_cast<size_t>(M * ngrp), 0.0f);
        std::vector<uint16_t> ob_ref(static_cast<size_t>(M * n), 0), ob_bw(static_cast<size_t>(M * n), 0);
        std::vector<int32_t>  ar = { 3 };
        const RadParam ps[] = { P_I("M", M), P_I("n", n), P_F("limit", 16.0), P_I("round", 1),
                                P_I("group", g), P_I("ue8m0", sub == 0 ? 1 : 0), P_S("dtype", "bf16") };
        RadTensor rt[5] = { make_2d(hx.data(), RAD_BF16, M, n), make_2d(q_ref.data(), RAD_F8E4M3, M, n),
                            make_2d(s_ref.data(), RAD_F32, M, ngrp), make_2d(ob_ref.data(), RAD_BF16, M, n),
                            make_1d(ar.data(), RAD_I32, 1) };
        RadArgs ra{}; ra.t = rt; ra.n_t = (sub == 0) ? 5 : 4; ra.p = ps; ra.n_p = 7;
        bool ok = launch_ref_ok(ref, "relu2_clamped_quant_fp8", ra);
        DevBuf dx(hx.size() * 2), dq(q_bw.size()), ds(s_bw.size() * 4), dob(ob_bw.size() * 2), dar(4);
        dx.upload(hx.data()); dq.upload(q_bw.data()); ds.upload(s_bw.data()); dob.upload(ob_bw.data()); dar.upload(ar.data());
        RadTensor bt[5] = { make_2d(dx.ptr, RAD_BF16, M, n), make_2d(dq.ptr, RAD_F8E4M3, M, n),
                            make_2d(ds.ptr, RAD_F32, M, ngrp), make_2d(dob.ptr, RAD_BF16, M, n),
                            make_1d(dar.ptr, RAD_I32, 1) };
        RadArgs ba{}; ba.t = bt; ba.n_t = ra.n_t; ba.p = ps; ba.n_p = 7;
        ok = ok && launch_bw_ok(bw, "bw_relu2_clamped_quant_fp8", ba, s);
        double err = 0.0;
        if (!g_dry_run) {
            dq.download(q_bw.data()); ds.download(s_bw.data()); dob.download(ob_bw.data());
            int q_bad = 0;
            for (size_t i = 0; i < q_ref.size(); ++i) {
                const float vr = rad_fp8e4m3_to_f32(q_ref[i]);
                const float vb = rad_fp8e4m3_to_f32(q_bw[i]);
                if (std::fabs(vr - vb) > std::max(0.125f, 0.15f * std::fabs(vr))) ++q_bad;
            }
            err = std::max(f32_rel_check(s_ref, s_bw, 1e-4, 1e-6), bf16_ulp_check(ob_ref, ob_bw, 2.0, 1e-4));
            if (q_bad > 0) err = std::max(err, static_cast<double>(q_bad) + 1.0);
            ok = ok && (err <= 1.0);
        }
        report(sub == 0 ? "relu2_clamped_qfp8_g32_ue8m0_ar" : "relu2_clamped_qfp8_g64",
               "relu2_clamped_quant_fp8", ok, err, 1.0);
    }
    for (int gi = 0; gi < 2; ++gi) {
        const int64_t M = 4, n = 512, g = (gi == 0) ? 128 : 256, ngrp = n / g;
        const char* kname = (gi == 0) ? "bw_relu2_clamped_had_quant_i8g" : "bw_relu2_clamped_had_quant_iq8r";
        std::vector<uint16_t> hx(static_cast<size_t>(M * n));
        for (auto& v : hx) v = rad_f32_to_bf16(rand_f32(8.0f));
        std::vector<int8_t>   q_ref(static_cast<size_t>(M * n), 0), q_bw(static_cast<size_t>(M * n), 0);
        std::vector<float>    s_ref(static_cast<size_t>(M * ngrp), 0.0f), s_bw(static_cast<size_t>(M * ngrp), 0.0f);
        std::vector<uint16_t> ob_ref(static_cast<size_t>(M * n), 0), ob_bw(static_cast<size_t>(M * n), 0);
        const RadParam ps[] = { P_I("M", M), P_I("n", n), P_F("limit", 16.0), P_I("round", 1),
                                P_I("group", g), P_S("dtype", "bf16") };
        RadTensor rt[4] = { make_2d(hx.data(), RAD_BF16, M, n), make_2d(q_ref.data(), RAD_I8, M, n),
                            make_2d(s_ref.data(), RAD_F32, M, ngrp), make_2d(ob_ref.data(), RAD_BF16, M, n) };
        RadArgs ra{}; ra.t = rt; ra.n_t = 4; ra.p = ps; ra.n_p = 6;
        bool ok = launch_ref_ok(ref, "relu2_clamped_had_quant_i8g", ra);
        DevBuf dx(hx.size() * 2), dq(q_bw.size()), ds(s_bw.size() * 4), dob(ob_bw.size() * 2);
        dx.upload(hx.data());
        RadTensor bt[4] = { make_2d(dx.ptr, RAD_BF16, M, n), make_2d(dq.ptr, RAD_I8, M, n),
                            make_2d(ds.ptr, RAD_F32, M, ngrp), make_2d(dob.ptr, RAD_BF16, M, n) };
        RadArgs ba{}; ba.t = bt; ba.n_t = 4; ba.p = ps; ba.n_p = 6;
        ok = ok && launch_bw_ok(bw, kname, ba, s);
        double err = 0.0;
        if (!g_dry_run) {
            dq.download(q_bw.data()); ds.download(s_bw.data()); dob.download(ob_bw.data());
            err = f32_rel_check(s_ref, s_bw, 5e-3, 1e-4);
            for (size_t i = 0; i < q_ref.size(); ++i)
                if (std::abs(static_cast<int>(q_ref[i]) - static_cast<int>(q_bw[i])) > 1) ok = false;
            ok = ok && (err <= 1.0);
        }
        report(gi == 0 ? "relu2_clamped_had_i8g_128" : "relu2_clamped_had_i8g_256",
               "relu2_clamped_had_quant_i8g", ok, err, 1.0);
    }

    /* 4. wres_read, wres_write (with & without u2), wres_read_had_quant_i8g (g=128 & g=256) */
    {
        const int64_t M = 4, n = 256, ns = 3;
        std::vector<uint16_t> hs(static_cast<size_t>(M * ns * n));
        std::vector<float>    hr = { -0.5f, 0.25f, 1.1f };
        for (auto& v : hs) v = rad_f32_to_bf16(rand_f32(1.0f));
        std::vector<uint16_t> y_ref(static_cast<size_t>(M * n), 0), y_bw(static_cast<size_t>(M * n), 0);
        const RadParam ps[] = { P_I("M", M), P_I("n", n), P_I("streams", ns), P_S("dtype", "bf16") };
        RadTensor rt[3] = { make_2d(hs.data(), RAD_BF16, M, ns * n), make_1d(hr.data(), RAD_F32, ns),
                            make_2d(y_ref.data(), RAD_BF16, M, n) };
        RadArgs ra{}; ra.t = rt; ra.n_t = 3; ra.p = ps; ra.n_p = 4;
        bool ok = launch_ref_ok(ref, "wres_read", ra);
        DevBuf ds(hs.size() * 2), dr(hr.size() * 4), dy(y_bw.size() * 2);
        ds.upload(hs.data()); dr.upload(hr.data());
        RadTensor bt[3] = { make_2d(ds.ptr, RAD_BF16, M, ns * n), make_1d(dr.ptr, RAD_F32, ns),
                            make_2d(dy.ptr, RAD_BF16, M, n) };
        RadArgs ba{}; ba.t = bt; ba.n_t = 3; ba.p = ps; ba.n_p = 4;
        ok = ok && launch_bw_ok(bw, "bw_wres_read", ba, s);
        double err = 0.0;
        if (!g_dry_run) {
            dy.download(y_bw.data());
            err = bf16_ulp_check(y_ref, y_bw, 1.0, 1e-5);
            ok = ok && (err <= 1.0);
        }
        report("wres_read_s3", "wres_read", ok, err, 1.0);
    }
    for (int with_u2 = 0; with_u2 <= 1; ++with_u2) {
        const int64_t M = 4, n = 256, ns = 3;
        std::vector<uint16_t> hu(static_cast<size_t>(M * n)), hu2(static_cast<size_t>(M * n)),
                              hs_init(static_cast<size_t>(M * ns * n));
        std::vector<float>    hw = { -1.2f, 0.3f, 0.9f }, hret = { 2.0f, -0.5f, 1.0f };
        for (auto& v : hu) v = rad_f32_to_bf16(rand_f32(1.0f));
        for (auto& v : hu2) v = rad_f32_to_bf16(rand_f32(1.0f));
        for (auto& v : hs_init) v = rad_f32_to_bf16(rand_f32(1.0f));
        std::vector<uint16_t> s_ref = hs_init, s_bw = hs_init;
        const RadParam ps[] = { P_I("M", M), P_I("n", n), P_I("streams", ns),
                                P_F("max_forget", 0.1), P_S("dtype", "bf16") };
        RadTensor rt[5] = { make_2d(hu.data(), RAD_BF16, M, n),
                            with_u2 ? make_2d(hu2.data(), RAD_BF16, M, n) : RadTensor{},
                            make_1d(hw.data(), RAD_F32, ns), make_1d(hret.data(), RAD_F32, ns),
                            make_2d(s_ref.data(), RAD_BF16, M, ns * n) };
        RadArgs ra{}; ra.t = rt; ra.n_t = 5; ra.p = ps; ra.n_p = 5;
        bool ok = launch_ref_ok(ref, "wres_write", ra);
        DevBuf du(hu.size() * 2), du2(hu2.size() * 2), dw(hw.size() * 4), dret(hret.size() * 4), ds(s_bw.size() * 2);
        du.upload(hu.data()); du2.upload(hu2.data()); dw.upload(hw.data()); dret.upload(hret.data()); ds.upload(s_bw.data());
        RadTensor bt[5] = { make_2d(du.ptr, RAD_BF16, M, n),
                            with_u2 ? make_2d(du2.ptr, RAD_BF16, M, n) : RadTensor{},
                            make_1d(dw.ptr, RAD_F32, ns), make_1d(dret.ptr, RAD_F32, ns),
                            make_2d(ds.ptr, RAD_BF16, M, ns * n) };
        RadArgs ba{}; ba.t = bt; ba.n_t = 5; ba.p = ps; ba.n_p = 5;
        ok = ok && launch_bw_ok(bw, "bw_wres_write", ba, s);
        double err = 0.0;
        if (!g_dry_run) {
            ds.download(s_bw.data());
            err = bf16_ulp_check(s_ref, s_bw, 1.0, 1e-5);
            ok = ok && (err <= 1.0);
        }
        report(with_u2 ? "wres_write_s3_u2" : "wres_write_s3", "wres_write", ok, err, 1.0);
    }
    for (int gi = 0; gi < 2; ++gi) {
        const int64_t M = 4, n = 512, ns = 3, g = (gi == 0) ? 128 : 256, ngrp = n / g;
        const char* kname = (gi == 0) ? "bw_wres_read_had_quant_i8g" : "bw_wres_read_had_quant_iq8r";
        std::vector<uint16_t> hs(static_cast<size_t>(M * ns * n));
        std::vector<float>    hr = { -0.4f, 0.2f, 0.8f }, hw(static_cast<size_t>(n));
        for (auto& v : hs) v = rad_f32_to_bf16(rand_f32(1.0f));
        for (auto& v : hw) v = 0.8f + 0.3f * rand_f32(1.0f);
        std::vector<int8_t>   q_ref(static_cast<size_t>(M * n), 0), q_bw(static_cast<size_t>(M * n), 0);
        std::vector<float>    s_ref(static_cast<size_t>(M * ngrp), 0.0f), s_bw(static_cast<size_t>(M * ngrp), 0.0f);
        std::vector<uint16_t> ob_ref(static_cast<size_t>(M * n), 0), ob_bw(static_cast<size_t>(M * n), 0);
        const RadParam ps[] = { P_I("M", M), P_I("n", n), P_I("streams", ns), P_F("eps", 1e-5),
                                P_F("wadd", 0.0), P_I("group", g), P_S("dtype", "bf16") };
        RadTensor rt[6] = { make_2d(hs.data(), RAD_BF16, M, ns * n), make_1d(hr.data(), RAD_F32, ns),
                            make_1d(hw.data(), RAD_F32, n), make_2d(q_ref.data(), RAD_I8, M, n),
                            make_2d(s_ref.data(), RAD_F32, M, ngrp), make_2d(ob_ref.data(), RAD_BF16, M, n) };
        RadArgs ra{}; ra.t = rt; ra.n_t = 6; ra.p = ps; ra.n_p = 7;
        bool ok = launch_ref_ok(ref, "wres_read_had_quant_i8g", ra);
        DevBuf dst(hs.size() * 2), dr(hr.size() * 4), dw(hw.size() * 4), dq(q_bw.size()),
               dsc(s_bw.size() * 4), dob(ob_bw.size() * 2);
        dst.upload(hs.data()); dr.upload(hr.data()); dw.upload(hw.data());
        RadTensor bt[6] = { make_2d(dst.ptr, RAD_BF16, M, ns * n), make_1d(dr.ptr, RAD_F32, ns),
                            make_1d(dw.ptr, RAD_F32, n), make_2d(dq.ptr, RAD_I8, M, n),
                            make_2d(dsc.ptr, RAD_F32, M, ngrp), make_2d(dob.ptr, RAD_BF16, M, n) };
        RadArgs ba{}; ba.t = bt; ba.n_t = 6; ba.p = ps; ba.n_p = 7;
        ok = ok && launch_bw_ok(bw, kname, ba, s);
        double err = 0.0;
        if (!g_dry_run) {
            dq.download(q_bw.data()); dsc.download(s_bw.data()); dob.download(ob_bw.data());
            err = std::max(f32_rel_check(s_ref, s_bw, 5e-3, 1e-4), bf16_ulp_check(ob_ref, ob_bw, 2.0, 1e-4));
            for (size_t i = 0; i < q_ref.size(); ++i)
                if (std::abs(static_cast<int>(q_ref[i]) - static_cast<int>(q_bw[i])) > 1) ok = false;
            ok = ok && (err <= 1.0);
        }
        report(gi == 0 ? "wres_read_had_i8g_128" : "wres_read_had_i8g_256",
               "wres_read_had_quant_i8g", ok, err, 1.0);
    }

    /* 5. gdp_gate_norm_had_quant_i8g (g=128 hd=64, g=256 hd=64, general hd=48) */
    for (int sub = 0; sub < 3; ++sub) {
        const int64_t M = 3;
        const int64_t n = (sub == 2) ? 384 : 512;
        const int64_t hd = (sub == 2) ? 48 : 64;
        const int64_t g = (sub == 1) ? 256 : 128;
        const int64_t ngrp = n / g;
        const char* kname = (g == 128) ? "bw_gdp_gate_norm_had_quant_i8g" : "bw_gdp_gate_norm_had_quant_iq8r";
        std::vector<uint16_t> hz(static_cast<size_t>(M * n)), ho(static_cast<size_t>(M * n));
        std::vector<float>    hw(static_cast<size_t>(n));
        for (auto& v : hz) v = rad_f32_to_bf16(rand_f32(1.5f));
        for (auto& v : ho) v = rad_f32_to_bf16(rand_f32(1.0f));
        for (auto& v : hw) v = 0.7f + 0.4f * rand_f32(1.0f);
        std::vector<int8_t>   q_ref(static_cast<size_t>(M * n), 0), q_bw(static_cast<size_t>(M * n), 0);
        std::vector<float>    s_ref(static_cast<size_t>(M * ngrp), 0.0f), s_bw(static_cast<size_t>(M * ngrp), 0.0f);
        std::vector<uint16_t> ob_ref(static_cast<size_t>(M * n), 0), ob_bw(static_cast<size_t>(M * n), 0);
        const RadParam ps[] = { P_I("M", M), P_I("n", n), P_I("head_dim", hd), P_F("eps", 1e-5),
                                P_I("group", g), P_S("dtype", "bf16") };
        RadTensor rt[6] = { make_2d(hz.data(), RAD_BF16, M, n), make_2d(ho.data(), RAD_BF16, M, n),
                            make_1d(hw.data(), RAD_F32, n), make_2d(q_ref.data(), RAD_I8, M, n),
                            make_2d(s_ref.data(), RAD_F32, M, ngrp), make_2d(ob_ref.data(), RAD_BF16, M, n) };
        RadArgs ra{}; ra.t = rt; ra.n_t = 6; ra.p = ps; ra.n_p = 6;
        bool ok = launch_ref_ok(ref, "gdp_gate_norm_had_quant_i8g", ra);
        DevBuf dz(hz.size() * 2), d_o(ho.size() * 2), dw(hw.size() * 4), dq(q_bw.size()),
               dsc(s_bw.size() * 4), dob(ob_bw.size() * 2);
        dz.upload(hz.data()); d_o.upload(ho.data()); dw.upload(hw.data());
        RadTensor bt[6] = { make_2d(dz.ptr, RAD_BF16, M, n), make_2d(d_o.ptr, RAD_BF16, M, n),
                            make_1d(dw.ptr, RAD_F32, n), make_2d(dq.ptr, RAD_I8, M, n),
                            make_2d(dsc.ptr, RAD_F32, M, ngrp), make_2d(dob.ptr, RAD_BF16, M, n) };
        RadArgs ba{}; ba.t = bt; ba.n_t = 6; ba.p = ps; ba.n_p = 6;
        ok = ok && launch_bw_ok(bw, kname, ba, s);
        double err = 0.0;
        if (!g_dry_run) {
            dq.download(q_bw.data()); dsc.download(s_bw.data()); dob.download(ob_bw.data());
            err = std::max(f32_rel_check(s_ref, s_bw, 5e-3, 1e-4), bf16_ulp_check(ob_ref, ob_bw, 2.0, 1e-4));
            for (size_t i = 0; i < q_ref.size(); ++i)
                if (std::abs(static_cast<int>(q_ref[i]) - static_cast<int>(q_bw[i])) > 1) ok = false;
            ok = ok && (err <= 1.0);
        }
        const char* lbl = (sub == 0) ? "gdp_gate_norm_had_128_hd64"
                        : (sub == 1) ? "gdp_gate_norm_had_256_hd64"
                                     : "gdp_gate_norm_had_128_hd48";
        report(lbl, "gdp_gate_norm_had_quant_i8g", ok, err, 1.0);
    }

    /* 6. gdp_update (prefill, verify per_candidate, verify anchor, fused conv+ab+gate+o_q) & gdp_chunk */
    for (int sub = 0; sub < 5; ++sub) {
        /* 0: gdp_chunk, 1: gdp_update prefill, 2: gdp_update verify per_candidate,
         * 3: gdp_update verify anchor, 4: gdp_update fused conv + ab + gate + o_q */
        const bool is_chunk  = (sub == 0);
        const bool is_verify = (sub >= 2);
        const bool is_anchor = (sub == 3);
        const bool is_fused  = (sub == 4);
        const int64_t H = 4, K = 32, V = 32, nh = 3, T = 4, N = 1;
        const int64_t n_slots = 8, idx_w = is_anchor ? 6 : 4;
        std::vector<uint16_t> hq(static_cast<size_t>(T * H * K)),
                              hk(static_cast<size_t>(T * H * nh * K)),
                              hv(static_cast<size_t>(T * H * nh * V)),
                              ha(static_cast<size_t>(T * H)),
                              hb(static_cast<size_t>(T * H * nh));
        for (auto& v : hq) v = rad_f32_to_bf16(rand_f32(0.8f));
        for (auto& v : hk) v = rad_f32_to_bf16(rand_f32(0.8f));
        for (auto& v : hv) v = rad_f32_to_bf16(rand_f32(0.8f));
        for (auto& v : ha) v = rad_f32_to_bf16(rand_f32(0.5f));
        for (auto& v : hb) v = rad_f32_to_bf16(rand_f32(0.5f));
        std::vector<float> halog(static_cast<size_t>(H), -1.0f), hdtb(static_cast<size_t>(H), 0.1f);
        std::vector<float> hst_init(static_cast<size_t>(n_slots * H * V * K), 0.0f);
        for (int64_t i = 0; i < H * V * K; ++i) hst_init[static_cast<size_t>(i)] = rand_f32(0.2f);
        std::vector<int32_t> hidx(static_cast<size_t>(N * idx_w), 0);
        for (int64_t j = 0; j < idx_w; ++j) hidx[static_cast<size_t>(j)] = static_cast<int32_t>(j);
        std::vector<int32_t> hcu = { 0, static_cast<int32_t>(T) };
        std::vector<int32_t> hna = { 1 }, hinit = { 1 };
        if (is_anchor) { hinit[0] = 0; } /* cold start for clean anchor write + verify */

        const int64_t conv_dim = H * K + H * nh * K + H * nh * V;
        const int64_t K_in = 64, cslots = 2, cslen = 8;
        std::vector<uint16_t> hcw(static_cast<size_t>(conv_dim * 4)),
                              hcs_init(static_cast<size_t>(cslots * conv_dim * cslen)),
                              hin_x(static_cast<size_t>(T * K_in)),
                              hab_w(static_cast<size_t>((H + H * nh) * K_in)),
                              hzg(static_cast<size_t>(T * H * V));
        std::vector<float>    honw(static_cast<size_t>(H * V), 1.0f);
        std::vector<int32_t>  hcidx = { 0 };
        for (auto& v : hcw) v = rad_f32_to_bf16(rand_f32(0.3f));
        for (auto& v : hcs_init) v = rad_f32_to_bf16(rand_f32(0.3f));
        for (auto& v : hin_x) v = rad_f32_to_bf16(rand_f32(0.5f));
        for (auto& v : hab_w) v = rad_f32_to_bf16(rand_f32(0.2f));
        for (auto& v : hzg) v = rad_f32_to_bf16(rand_f32(1.0f));

        std::vector<float>    st_ref = hst_init, st_bw = hst_init;
        std::vector<uint16_t> cs_ref = hcs_init, cs_bw = hcs_init;
        std::vector<uint16_t> o_ref(static_cast<size_t>(T * H * V), 0), o_bw(static_cast<size_t>(T * H * V), 0);
        std::vector<int8_t>   oq_ref(static_cast<size_t>(T * H * V), 0), oq_bw(static_cast<size_t>(T * H * V), 0);
        std::vector<float>    os_ref(static_cast<size_t>(T * (H * V / 128)), 0.0f),
                              os_bw(static_cast<size_t>(T * (H * V / 128)), 0.0f);

        std::vector<RadParam> ps = {
            P_I("M", T), P_I("heads", H), P_I("head_k", K), P_I("head_v", V),
            P_I("householder", nh), P_F("scale", 1.0 / std::sqrt(static_cast<double>(K))),
            P_F("l2_eps", 1e-6), P_S("dtype", "bf16")
        };
        if (is_chunk) {
            ps.push_back(P_I("chunk", 64));
        } else {
            ps.push_back(P_S("mode", is_verify ? "verify" : "prefill"));
            ps.push_back(P_S("state_form", is_anchor ? "anchor" : "per_candidate"));
            if (is_fused) ps.push_back(P_F("norm_eps", 1e-5));
        }

        RadTensor rt[22] = {};
        rt[0] = make_2d(hq.data(), RAD_BF16, T, H * K);
        rt[1] = make_2d(hk.data(), RAD_BF16, T, H * nh * K);
        rt[2] = make_2d(hv.data(), RAD_BF16, T, H * nh * V);
        if (!is_fused) {
            rt[3] = make_2d(ha.data(), RAD_BF16, T, H);
            rt[4] = make_2d(hb.data(), RAD_BF16, T, H * nh);
        }
        rt[5] = make_1d(halog.data(), RAD_F32, H);
        rt[6] = make_1d(hdtb.data(), RAD_F32, H);
        rt[7] = make_4d(st_ref.data(), RAD_F32, n_slots, H, V, K);
        rt[8] = make_2d(hidx.data(), RAD_I32, N, idx_w);
        rt[9] = make_1d(hcu.data(), RAD_I32, N + 1);
        int n_opd = 0;
        if (is_chunk) {
            rt[10] = make_1d(hinit.data(), RAD_I32, N);
            rt[11] = make_2d(o_ref.data(), RAD_BF16, T, H * V);
            n_opd = 12;
        } else {
            rt[10] = make_1d(hna.data(), RAD_I32, N);
            rt[11] = make_1d(hinit.data(), RAD_I32, N);
            rt[12] = make_2d(o_ref.data(), RAD_BF16, T, H * V);
            n_opd = 13;
            if (is_fused) {
                rt[13] = make_2d(hcw.data(), RAD_BF16, conv_dim, 4);
                rt[14] = make_3d(cs_ref.data(), RAD_BF16, cslots, conv_dim, cslen);
                rt[15] = make_1d(hcidx.data(), RAD_I32, N);
                rt[16] = make_2d(hin_x.data(), RAD_BF16, T, K_in);
                rt[17] = make_2d(hab_w.data(), RAD_BF16, H + H * nh, K_in);
                rt[18] = make_2d(hzg.data(), RAD_BF16, T, H * V);
                rt[19] = make_1d(honw.data(), RAD_F32, H * V);
                rt[20] = make_2d(oq_ref.data(), RAD_I8, T, H * V);
                rt[21] = make_2d(os_ref.data(), RAD_F32, T, H * V / 128);
                n_opd = 22;
            }
        }
        RadArgs ra{}; ra.t = rt; ra.n_t = n_opd; ra.p = ps.data(); ra.n_p = static_cast<int>(ps.size());
        const char* op_name = is_chunk ? "gdp_chunk" : "gdp_update";
        const char* kn_name = is_chunk ? "bw_gdp_chunk" : "bw_gdp_update";
        bool ok = launch_ref_ok(ref, op_name, ra);

        DevBuf dq(hq.size() * 2), dk(hk.size() * 2), dv(hv.size() * 2), da(ha.size() * 2),
               db(hb.size() * 2), dalog(halog.size() * 4), ddtb(hdtb.size() * 4),
               dst(st_bw.size() * 4), didx(hidx.size() * 4), dcu(hcu.size() * 4),
               dna(hna.size() * 4), dinit(hinit.size() * 4), d_o(o_bw.size() * 2),
               dcw(hcw.size() * 2), dcs(cs_bw.size() * 2), dcidx(hcidx.size() * 4),
               dinx(hin_x.size() * 2), dabw(hab_w.size() * 2), dzg(hzg.size() * 2),
               donw(honw.size() * 4), doq(oq_bw.size()), dos(os_bw.size() * 4);
        dq.upload(hq.data()); dk.upload(hk.data()); dv.upload(hv.data()); da.upload(ha.data());
        db.upload(hb.data()); dalog.upload(halog.data()); ddtb.upload(hdtb.data());
        dst.upload(st_bw.data()); didx.upload(hidx.data()); dcu.upload(hcu.data());
        dna.upload(hna.data()); dinit.upload(hinit.data());
        dcw.upload(hcw.data()); dcs.upload(cs_bw.data()); dcidx.upload(hcidx.data());
        dinx.upload(hin_x.data()); dabw.upload(hab_w.data()); dzg.upload(hzg.data()); donw.upload(honw.data());

        RadTensor bt[22] = {};
        bt[0] = make_2d(dq.ptr, RAD_BF16, T, H * K);
        bt[1] = make_2d(dk.ptr, RAD_BF16, T, H * nh * K);
        bt[2] = make_2d(dv.ptr, RAD_BF16, T, H * nh * V);
        if (!is_fused) {
            bt[3] = make_2d(da.ptr, RAD_BF16, T, H);
            bt[4] = make_2d(db.ptr, RAD_BF16, T, H * nh);
        }
        bt[5] = make_1d(dalog.ptr, RAD_F32, H);
        bt[6] = make_1d(ddtb.ptr, RAD_F32, H);
        bt[7] = make_4d(dst.ptr, RAD_F32, n_slots, H, V, K);
        bt[8] = make_2d(didx.ptr, RAD_I32, N, idx_w);
        bt[9] = make_1d(dcu.ptr, RAD_I32, N + 1);
        if (is_chunk) {
            bt[10] = make_1d(dinit.ptr, RAD_I32, N);
            bt[11] = make_2d(d_o.ptr, RAD_BF16, T, H * V);
        } else {
            bt[10] = make_1d(dna.ptr, RAD_I32, N);
            bt[11] = make_1d(dinit.ptr, RAD_I32, N);
            bt[12] = make_2d(d_o.ptr, RAD_BF16, T, H * V);
            if (is_fused) {
                bt[13] = make_2d(dcw.ptr, RAD_BF16, conv_dim, 4);
                bt[14] = make_3d(dcs.ptr, RAD_BF16, cslots, conv_dim, cslen);
                bt[15] = make_1d(dcidx.ptr, RAD_I32, N);
                bt[16] = make_2d(dinx.ptr, RAD_BF16, T, K_in);
                bt[17] = make_2d(dabw.ptr, RAD_BF16, H + H * nh, K_in);
                bt[18] = make_2d(dzg.ptr, RAD_BF16, T, H * V);
                bt[19] = make_1d(donw.ptr, RAD_F32, H * V);
                bt[20] = make_2d(doq.ptr, RAD_I8, T, H * V);
                bt[21] = make_2d(dos.ptr, RAD_F32, T, H * V / 128);
            }
        }
        RadArgs ba{}; ba.t = bt; ba.n_t = n_opd; ba.p = ps.data(); ba.n_p = static_cast<int>(ps.size());
        ok = ok && launch_bw_ok(bw, kn_name, ba, s);
        double err = 0.0;
        if (!g_dry_run) {
            d_o.download(o_bw.data()); dst.download(st_bw.data());
            err = std::max(bf16_ulp_check(o_ref, o_bw, 2.0, 5e-4), f32_rel_check(st_ref, st_bw, 5e-3, 1e-4));
            if (is_fused) {
                dcs.download(cs_bw.data()); doq.download(oq_bw.data()); dos.download(os_bw.data());
                int max_oq_d = 0;
                for (size_t i = 0; i < oq_ref.size(); ++i) {
                    const int d = std::abs(static_cast<int>(oq_ref[i]) - static_cast<int>(oq_bw[i]));
                    if (d > max_oq_d) max_oq_d = d;
                }
                err = std::max(err, bf16_ulp_check(cs_ref, cs_bw, 1.0, 1e-5));
                err = std::max(err, f32_rel_check(os_ref, os_bw, 5e-3, 1e-4));
                if (max_oq_d > 1) err = std::max(err, static_cast<double>(max_oq_d));
            }
            ok = ok && (err <= 1.0);
        }
        const char* lbl = (sub == 0) ? "gdp_chunk_bf16"
                        : (sub == 1) ? "gdp_update_prefill"
                        : (sub == 2) ? "gdp_update_verify_pc"
                        : (sub == 3) ? "gdp_update_verify_anchor"
                                     : "gdp_update_fused_all";
        report(lbl, op_name, ok, err, 1.0);

        /* Step 2 for anchor mode: warm replay of na=2 accepted factor records from Step 1. */
        if (is_anchor) {
            hna[0] = 2;
            hinit[0] = 1;
            dna.upload(hna.data());
            dinit.upload(hinit.data());
            bool ok2 = ok && launch_ref_ok(ref, op_name, ra) && launch_bw_ok(bw, kn_name, ba, s);
            double err2 = 0.0;
            if (!g_dry_run) {
                d_o.download(o_bw.data()); dst.download(st_bw.data());
                err2 = std::max(bf16_ulp_check(o_ref, o_bw, 2.0, 5e-4), f32_rel_check(st_ref, st_bw, 5e-3, 1e-4));
                ok2 = ok2 && (err2 <= 1.0);
            }
            report("gdp_update_verify_anchor_warm_replay", op_name, ok2, err2, 1.0);
        }
    }

    /* 6b. gdp_update with K=128, V=128, n=3 (> 64 KB dynamic SMEM monotonic opt-in check). */
    {
        const int64_t H = 2, K = 128, V = 128, nh = 3, T = 2, N = 1, n_slots = 4, idx_w = 4;
        std::vector<uint16_t> hq(static_cast<size_t>(T * H * K)),
                              hk(static_cast<size_t>(T * H * nh * K)),
                              hv(static_cast<size_t>(T * H * nh * V)),
                              ha(static_cast<size_t>(T * H)),
                              hb(static_cast<size_t>(T * H * nh));
        for (auto& v : hq) v = rad_f32_to_bf16(rand_f32(0.5f));
        for (auto& v : hk) v = rad_f32_to_bf16(rand_f32(0.5f));
        for (auto& v : hv) v = rad_f32_to_bf16(rand_f32(0.5f));
        for (auto& v : ha) v = rad_f32_to_bf16(rand_f32(0.5f));
        for (auto& v : hb) v = rad_f32_to_bf16(rand_f32(0.5f));
        std::vector<float> halog(static_cast<size_t>(H), -1.0f), hdtb(static_cast<size_t>(H), 0.1f);
        std::vector<float> st_ref(static_cast<size_t>(n_slots * H * V * K), 0.0f),
                           st_bw(static_cast<size_t>(n_slots * H * V * K), 0.0f);
        std::vector<int32_t> hidx = { 0, 1, 2, 3 }, hcu = { 0, 2 }, hna = { 1 }, hinit = { 0 };
        std::vector<uint16_t> o_ref(static_cast<size_t>(T * H * V), 0),
                              o_bw(static_cast<size_t>(T * H * V), 0);
        const RadParam ps[] = {
            P_I("M", T), P_I("heads", H), P_I("head_k", K), P_I("head_v", V),
            P_I("householder", nh), P_F("scale", 1.0 / std::sqrt(static_cast<double>(K))),
            P_F("l2_eps", 1e-6), P_S("dtype", "bf16"), P_S("mode", "verify"),
            P_S("state_form", "anchor")
        };
        RadTensor rt[13] = {
            make_2d(hq.data(), RAD_BF16, T, H * K), make_2d(hk.data(), RAD_BF16, T, H * nh * K),
            make_2d(hv.data(), RAD_BF16, T, H * nh * V), make_2d(ha.data(), RAD_BF16, T, H),
            make_2d(hb.data(), RAD_BF16, T, H * nh), make_1d(halog.data(), RAD_F32, H),
            make_1d(hdtb.data(), RAD_F32, H), make_4d(st_ref.data(), RAD_F32, n_slots, H, V, K),
            make_2d(hidx.data(), RAD_I32, N, idx_w), make_1d(hcu.data(), RAD_I32, N + 1),
            make_1d(hna.data(), RAD_I32, N), make_1d(hinit.data(), RAD_I32, N),
            make_2d(o_ref.data(), RAD_BF16, T, H * V)
        };
        RadArgs ra{}; ra.t = rt; ra.n_t = 13; ra.p = ps; ra.n_p = 10;
        bool ok = launch_ref_ok(ref, "gdp_update", ra);
        DevBuf dq(hq.size() * 2), dk(hk.size() * 2), dv(hv.size() * 2), da(ha.size() * 2),
               db(hb.size() * 2), dalog(halog.size() * 4), ddtb(hdtb.size() * 4),
               dst(st_bw.size() * 4), didx(hidx.size() * 4), dcu(hcu.size() * 4),
               dna(hna.size() * 4), dinit(hinit.size() * 4), d_o(o_bw.size() * 2);
        dq.upload(hq.data()); dk.upload(hk.data()); dv.upload(hv.data()); da.upload(ha.data());
        db.upload(hb.data()); dalog.upload(halog.data()); ddtb.upload(hdtb.data());
        dst.upload(st_bw.data()); didx.upload(hidx.data()); dcu.upload(hcu.data());
        dna.upload(hna.data()); dinit.upload(hinit.data());
        RadTensor bt[13] = {
            make_2d(dq.ptr, RAD_BF16, T, H * K), make_2d(dk.ptr, RAD_BF16, T, H * nh * K),
            make_2d(dv.ptr, RAD_BF16, T, H * nh * V), make_2d(da.ptr, RAD_BF16, T, H),
            make_2d(db.ptr, RAD_BF16, T, H * nh), make_1d(dalog.ptr, RAD_F32, H),
            make_1d(ddtb.ptr, RAD_F32, H), make_4d(dst.ptr, RAD_F32, n_slots, H, V, K),
            make_2d(didx.ptr, RAD_I32, N, idx_w), make_1d(dcu.ptr, RAD_I32, N + 1),
            make_1d(dna.ptr, RAD_I32, N), make_1d(dinit.ptr, RAD_I32, N),
            make_2d(d_o.ptr, RAD_BF16, T, H * V)
        };
        RadArgs ba{}; ba.t = bt; ba.n_t = 13; ba.p = ps; ba.n_p = 10;
        ok = ok && launch_bw_ok(bw, "bw_gdp_update", ba, s);
        double err = 0.0;
        if (!g_dry_run) {
            d_o.download(o_bw.data()); dst.download(st_bw.data());
            err = std::max(bf16_ulp_check(o_ref, o_bw, 2.0, 5e-4), f32_rel_check(st_ref, st_bw, 5e-3, 1e-4));
            ok = ok && (err <= 1.0);
        }
        report("gdp_update_k128_v128_optin_smem", "gdp_update", ok, err, 1.0);
    }

    /* 7. dsa_quant (n=128 warp + n=512 CTA) */
    for (int sub = 0; sub < 2; ++sub) {
        const int64_t M = 8, n = (sub == 0) ? 128 : 512;
        std::vector<uint16_t> hx(static_cast<size_t>(M * n));
        for (auto& v : hx) v = rad_f32_to_bf16(rand_f32(3.0f));
        std::vector<uint8_t> q_ref(static_cast<size_t>(M * n), 0), q_bw(static_cast<size_t>(M * n), 0);
        std::vector<float>   s_ref(static_cast<size_t>(M), 0.0f), s_bw(static_cast<size_t>(M), 0.0f);
        const RadParam ps[] = { P_I("M", M), P_I("n", n), P_S("dtype", "bf16"), P_F("floor", sub == 0 ? 0.0 : 1e-4) };
        RadTensor rt[3] = { make_2d(hx.data(), RAD_BF16, M, n), make_2d(q_ref.data(), RAD_F8E4M3, M, n),
                            make_2d(s_ref.data(), RAD_F32, M, 1) };
        RadArgs ra{}; ra.t = rt; ra.n_t = 3; ra.p = ps; ra.n_p = 4;
        bool ok = launch_ref_ok(ref, "dsa_quant", ra);
        DevBuf dx(hx.size() * 2), dq(q_bw.size()), ds(s_bw.size() * 4);
        dx.upload(hx.data());
        RadTensor bt[3] = { make_2d(dx.ptr, RAD_BF16, M, n), make_2d(dq.ptr, RAD_F8E4M3, M, n),
                            make_2d(ds.ptr, RAD_F32, M, 1) };
        RadArgs ba{}; ba.t = bt; ba.n_t = 3; ba.p = ps; ba.n_p = 4;
        ok = ok && launch_bw_ok(bw, "bw_dsa_quant", ba, s);
        if (!g_dry_run) {
            dq.download(q_bw.data()); ds.download(s_bw.data());
            ok = ok && (q_ref == q_bw) && (s_ref == s_bw);
        }
        report(sub == 0 ? "dsa_quant_n128" : "dsa_quant_n512", "dsa_quant", ok, ok ? 0.0 : 1.0, 0.0);
    }

    /* 8. kv_store_fp8ds, dsa_index_store (unfused & fused), dsa_token_score, dsa_token_select, mqa_attn_sparse */
    {
        const int64_t M = 6, D = 256, bs = 16, pages = 2, row_b = 2 * D + 8 * D / 128;
        std::vector<uint16_t> hk(static_cast<size_t>(M * D)), hv(static_cast<size_t>(M * D));
        for (auto& v : hk) v = rad_f32_to_bf16(rand_f32(2.0f));
        for (auto& v : hv) v = rad_f32_to_bf16(rand_f32(2.0f));
        std::vector<int32_t>  hsm = { 0, 1, -1, 15, 16, 20 };
        std::vector<uint8_t>  kv_ref(static_cast<size_t>(pages * bs * row_b), 0),
                              kv_bw(static_cast<size_t>(pages * bs * row_b), 0);
        const RadParam ps[] = { P_I("M", M), P_I("head_dim", D), P_I("block_size", bs) };
        RadTensor rt[4] = { make_2d(hk.data(), RAD_BF16, M, D), make_2d(hv.data(), RAD_BF16, M, D),
                            make_1d(hsm.data(), RAD_I32, M), make_4d(kv_ref.data(), RAD_U8, pages, 1, bs, row_b) };
        RadArgs ra{}; ra.t = rt; ra.n_t = 4; ra.p = ps; ra.n_p = 3;
        bool ok = launch_ref_ok(ref, "kv_store_fp8ds", ra);
        DevBuf dk(hk.size() * 2), dv(hv.size() * 2), dsm(hsm.size() * 4), dkv(kv_bw.size());
        dk.upload(hk.data()); dv.upload(hv.data()); dsm.upload(hsm.data()); dkv.upload(kv_bw.data());
        RadTensor bt[4] = { make_2d(dk.ptr, RAD_BF16, M, D), make_2d(dv.ptr, RAD_BF16, M, D),
                            make_1d(dsm.ptr, RAD_I32, M), make_4d(dkv.ptr, RAD_U8, pages, 1, bs, row_b) };
        RadArgs ba{}; ba.t = bt; ba.n_t = 4; ba.p = ps; ba.n_p = 3;
        ok = ok && launch_bw_ok(bw, "bw_kv_store_fp8ds", ba, s);
        if (!g_dry_run) {
            dkv.download(kv_bw.data());
            ok = ok && (kv_ref == kv_bw);
        }
        report("kv_store_fp8ds_d256", "kv_store_fp8ds", ok, ok ? 0.0 : 1.0, 0.0);

        /* mqa_attn_sparse over BOTH fp8_ds KV (just populated!) and bf16 KV, with optional o_q/o_scale */
        for (int sub = 0; sub < 2; ++sub) {
            const bool is_fp8 = (sub == 0);
            const int64_t qM = 3, heads = 4, max_sel = 8, qgrp = (sub == 0) ? 128 : 256;
            std::vector<uint16_t> hq(static_cast<size_t>(qM * heads * D));
            for (auto& v : hq) v = rad_f32_to_bf16(rand_f32(1.0f));
            std::vector<int32_t>  hsl = { 0, 1, 15, 16, 20, -1, -1, -1,
                                          0, 16, -1, -1, -1, -1, -1, -1,
                                          -1, -1, -1, -1, -1, -1, -1, -1 };
            std::vector<int32_t>  hlen = { 5, 2, 0 };
            std::vector<uint16_t> kv_bf16(static_cast<size_t>(pages * bs * 2 * D));
            for (auto& v : kv_bf16) v = rad_f32_to_bf16(rand_f32(1.0f));
            std::vector<uint16_t> o_ref(static_cast<size_t>(qM * heads * D), 0),
                                  o_bw(static_cast<size_t>(qM * heads * D), 0);
            std::vector<int8_t>   oq_ref(static_cast<size_t>(qM * heads * D), 0),
                                  oq_bw(static_cast<size_t>(qM * heads * D), 0);
            std::vector<float>    os_ref(static_cast<size_t>(qM * heads * (D / qgrp)), 0.0f),
                                  os_bw(static_cast<size_t>(qM * heads * (D / qgrp)), 0.0f);
            const RadParam pm[] = { P_I("M", qM), P_I("heads", heads), P_I("head_dim", D),
                                    P_I("block_size", bs), P_F("scale", 1.0 / std::sqrt(static_cast<double>(D))),
                                    P_S("dtype", "bf16"), P_S("kv_dtype", is_fp8 ? "fp8_ds" : "bf16") };
            RadTensor rtm[7] = {
                make_3d(hq.data(), RAD_BF16, qM, heads, D),
                is_fp8 ? make_4d(kv_ref.data(), RAD_U8, pages, 1, bs, row_b)
                       : make_4d(kv_bf16.data(), RAD_BF16, pages, 1, bs, 2 * D),
                make_2d(hsl.data(), RAD_I32, qM, max_sel),
                make_1d(hlen.data(), RAD_I32, qM),
                make_3d(o_ref.data(), RAD_BF16, qM, heads, D),
                make_2d(oq_ref.data(), RAD_I8, qM, heads * D),
                make_2d(os_ref.data(), RAD_F32, qM, heads * (D / qgrp))
            };
            RadArgs ram{}; ram.t = rtm; ram.n_t = 7; ram.p = pm; ram.n_p = 7;
            bool okm = launch_ref_ok(ref, "mqa_attn_sparse", ram);
            DevBuf dq2(hq.size() * 2), dkv2(is_fp8 ? kv_ref.size() : kv_bf16.size() * 2),
                   dsl(hsl.size() * 4), dln(hlen.size() * 4), d_o(o_bw.size() * 2),
                   doq(oq_bw.size()), dos(os_bw.size() * 4);
            dq2.upload(hq.data());
            if (is_fp8) dkv2.upload(kv_ref.data()); else dkv2.upload(kv_bf16.data());
            dsl.upload(hsl.data()); dln.upload(hlen.data());
            RadTensor btm[7] = {
                make_3d(dq2.ptr, RAD_BF16, qM, heads, D),
                is_fp8 ? make_4d(dkv2.ptr, RAD_U8, pages, 1, bs, row_b)
                       : make_4d(dkv2.ptr, RAD_BF16, pages, 1, bs, 2 * D),
                make_2d(dsl.ptr, RAD_I32, qM, max_sel),
                make_1d(dln.ptr, RAD_I32, qM),
                make_3d(d_o.ptr, RAD_BF16, qM, heads, D),
                make_2d(doq.ptr, RAD_I8, qM, heads * D),
                make_2d(dos.ptr, RAD_F32, qM, heads * (D / qgrp))
            };
            RadArgs bam{}; bam.t = btm; bam.n_t = 7; bam.p = pm; bam.n_p = 7;
            okm = okm && launch_bw_ok(bw, "bw_mqa_attn_sparse", bam, s);
            double err = 0.0;
            if (!g_dry_run) {
                d_o.download(o_bw.data()); doq.download(oq_bw.data()); dos.download(os_bw.data());
                int max_oq_d = 0;
                for (size_t i = 0; i < oq_ref.size(); ++i) {
                    const int d = std::abs(static_cast<int>(oq_ref[i]) - static_cast<int>(oq_bw[i]));
                    if (d > max_oq_d) max_oq_d = d;
                }
                err = std::max(bf16_ulp_check(o_ref, o_bw, 2.0, 5e-4), f32_rel_check(os_ref, os_bw, 5e-3, 1e-4));
                if (max_oq_d > 1) err = std::max(err, static_cast<double>(max_oq_d));
                okm = okm && (err <= 1.0);
            }
            report(is_fp8 ? "mqa_attn_sparse_fp8ds_oq128" : "mqa_attn_sparse_bf16_oq256",
                   "mqa_attn_sparse", okm, err, 1.0);
        }

        /* mqa_attn_sparse general D > 256 fallback (D=384, BF16 KV). */
        {
            const int64_t qM = 2, heads = 2, Dg = 384, max_sel = 4;
            std::vector<uint16_t> hq(static_cast<size_t>(qM * heads * Dg)),
                                  kv_bf16(static_cast<size_t>(pages * bs * 2 * Dg));
            for (auto& v : hq) v = rad_f32_to_bf16(rand_f32(1.0f));
            for (auto& v : kv_bf16) v = rad_f32_to_bf16(rand_f32(1.0f));
            std::vector<int32_t> hsl = { 0, 1, 15, -1, 0, 16, -1, -1 }, hlen = { 3, 2 };
            std::vector<uint16_t> o_ref(static_cast<size_t>(qM * heads * Dg), 0),
                                  o_bw(static_cast<size_t>(qM * heads * Dg), 0);
            const RadParam pm[] = { P_I("M", qM), P_I("heads", heads), P_I("head_dim", Dg),
                                    P_I("block_size", bs), P_F("scale", 1.0 / std::sqrt(static_cast<double>(Dg))),
                                    P_S("dtype", "bf16"), P_S("kv_dtype", "bf16") };
            RadTensor rtm[5] = {
                make_3d(hq.data(), RAD_BF16, qM, heads, Dg),
                make_4d(kv_bf16.data(), RAD_BF16, pages, 1, bs, 2 * Dg),
                make_2d(hsl.data(), RAD_I32, qM, max_sel), make_1d(hlen.data(), RAD_I32, qM),
                make_3d(o_ref.data(), RAD_BF16, qM, heads, Dg)
            };
            RadArgs ram{}; ram.t = rtm; ram.n_t = 5; ram.p = pm; ram.n_p = 7;
            bool okm = launch_ref_ok(ref, "mqa_attn_sparse", ram);
            DevBuf dq2(hq.size() * 2), dkv2(kv_bf16.size() * 2), dsl(hsl.size() * 4),
                   dln(hlen.size() * 4), d_o(o_bw.size() * 2);
            dq2.upload(hq.data()); dkv2.upload(kv_bf16.data()); dsl.upload(hsl.data()); dln.upload(hlen.data());
            RadTensor btm[5] = {
                make_3d(dq2.ptr, RAD_BF16, qM, heads, Dg),
                make_4d(dkv2.ptr, RAD_BF16, pages, 1, bs, 2 * Dg),
                make_2d(dsl.ptr, RAD_I32, qM, max_sel), make_1d(dln.ptr, RAD_I32, qM),
                make_3d(d_o.ptr, RAD_BF16, qM, heads, Dg)
            };
            RadArgs bam{}; bam.t = btm; bam.n_t = 5; bam.p = pm; bam.n_p = 7;
            okm = okm && launch_bw_ok(bw, "bw_mqa_attn_sparse", bam, s);
            double err = 0.0;
            if (!g_dry_run) {
                d_o.download(o_bw.data());
                err = bf16_ulp_check(o_ref, o_bw, 2.0, 5e-4);
                okm = okm && (err <= 1.0);
            }
            report("mqa_attn_sparse_d384_gen", "mqa_attn_sparse", okm, err, 1.0);
        }
    }

    /* 9. dsa_index_store (unfused & fused) -> dsa_token_score -> dsa_token_select */
    {
        const int64_t M = 20, n = 128, H = 4, bs = 16, pages = 4, seqs = 2, blocks = 2;
        std::vector<uint16_t> hkw(static_cast<size_t>(M * n)), hgin(static_cast<size_t>(M * H));
        std::vector<float>    hnw(static_cast<size_t>(n), 1.0f), hnb(static_cast<size_t>(n), 0.05f);
        for (auto& v : hkw)  v = rad_f32_to_bf16(rand_f32(2.0f));
        for (auto& v : hgin) v = rad_f32_to_bf16(rand_f32(1.0f));
        std::vector<int32_t>  hsm(static_cast<size_t>(M));
        for (int64_t i = 0; i < M; ++i) hsm[static_cast<size_t>(i)] = static_cast<int32_t>(i);
        std::vector<uint8_t>  ic_ref(static_cast<size_t>(pages * bs * (n + 4)), 0),
                              ic_bw(static_cast<size_t>(pages * bs * (n + 4)), 0);
        std::vector<float>    g_ref(static_cast<size_t>(M * H), 0.0f), g_bw(static_cast<size_t>(M * H), 0.0f);
        const RadParam ps_is[] = { P_I("M", M), P_I("n", n), P_I("block_size", bs), P_F("eps", 1e-6) };
        RadTensor rt_is[8] = {
            make_2d(hkw.data(), RAD_BF16, M, n), RadTensor{}, make_1d(hsm.data(), RAD_I32, M),
            make_4d(ic_ref.data(), RAD_U8, pages, 1, bs, n + 4),
            make_1d(hnw.data(), RAD_F32, n), make_1d(hnb.data(), RAD_F32, n),
            make_2d(hgin.data(), RAD_BF16, M, H), make_2d(g_ref.data(), RAD_F32, M, H)
        };
        RadArgs ra_is{}; ra_is.t = rt_is; ra_is.n_t = 8; ra_is.p = ps_is; ra_is.n_p = 4;
        bool ok_is = launch_ref_ok(ref, "dsa_index_store", ra_is);
        DevBuf dkw(hkw.size() * 2), dsm(hsm.size() * 4), dic(ic_bw.size()),
               dnw(hnw.size() * 4), dnb(hnb.size() * 4), dgin(hgin.size() * 2), dgout(g_bw.size() * 4);
        dkw.upload(hkw.data()); dsm.upload(hsm.data()); dic.upload(ic_bw.data());
        dnw.upload(hnw.data()); dnb.upload(hnb.data()); dgin.upload(hgin.data());
        RadTensor bt_is[8] = {
            make_2d(dkw.ptr, RAD_BF16, M, n), RadTensor{}, make_1d(dsm.ptr, RAD_I32, M),
            make_4d(dic.ptr, RAD_U8, pages, 1, bs, n + 4),
            make_1d(dnw.ptr, RAD_F32, n), make_1d(dnb.ptr, RAD_F32, n),
            make_2d(dgin.ptr, RAD_BF16, M, H), make_2d(dgout.ptr, RAD_F32, M, H)
        };
        RadArgs ba_is{}; ba_is.t = bt_is; ba_is.n_t = 8; ba_is.p = ps_is; ba_is.n_p = 4;
        ok_is = ok_is && launch_bw_ok(bw, "bw_dsa_index_store", ba_is, s);
        double err_is = 0.0;
        if (!g_dry_run) {
            dic.download(ic_bw.data()); dgout.download(g_bw.data());
            int bad_codes = 0, bad_scales = 0;
            for (int64_t i = 0; i < M; ++i) {
                const size_t off = static_cast<size_t>(hsm[static_cast<size_t>(i)] * (n + 4));
                float sr = 0.0f, sb = 0.0f;
                std::memcpy(&sr, ic_ref.data() + off + static_cast<size_t>(n), 4);
                std::memcpy(&sb, ic_bw.data()  + off + static_cast<size_t>(n), 4);
                if (std::fabs(sr - sb) > std::max(1e-6f, 1e-4f * std::fabs(sr))) ++bad_scales;
                for (int64_t d = 0; d < n; ++d) {
                    const float vr = rad_fp8e4m3_to_f32(ic_ref[off + static_cast<size_t>(d)]);
                    const float vb = rad_fp8e4m3_to_f32(ic_bw[off + static_cast<size_t>(d)]);
                    if (std::fabs(vr - vb) > std::max(0.125f, 0.15f * std::fabs(vr))) ++bad_codes;
                }
            }
            err_is = static_cast<double>(bad_codes + bad_scales);
            ok_is = ok_is && (bad_codes == 0) && (bad_scales == 0) && (g_ref == g_bw);
        }
        report("dsa_index_store_fused", "dsa_index_store", ok_is, err_is, 0.0);

        /* dsa_index_store unfused FP8 path */
        {
            std::vector<uint8_t> hkf8(static_cast<size_t>(M * n));
            for (auto& b : hkf8) b = static_cast<uint8_t>((rand_u32() & 0x3Fu) | 0x20u);
            std::vector<float> hks(static_cast<size_t>(M), 0.5f);
            std::vector<uint8_t> u_ref(static_cast<size_t>(pages * bs * (n + 4)), 0),
                                 u_bw(static_cast<size_t>(pages * bs * (n + 4)), 0);
            const RadParam ps_u[] = { P_I("M", M), P_I("n", n), P_I("block_size", bs) };
            RadTensor rt_u[4] = {
                make_2d(hkf8.data(), RAD_F8E4M3, M, n), make_1d(hks.data(), RAD_F32, M),
                make_1d(hsm.data(), RAD_I32, M), make_4d(u_ref.data(), RAD_U8, pages, 1, bs, n + 4)
            };
            RadArgs ra_u{}; ra_u.t = rt_u; ra_u.n_t = 4; ra_u.p = ps_u; ra_u.n_p = 3;
            bool ok_u = launch_ref_ok(ref, "dsa_index_store", ra_u);
            DevBuf dkf8(hkf8.size()), dks(hks.size() * 4), duic(u_bw.size());
            dkf8.upload(hkf8.data()); dks.upload(hks.data()); duic.upload(u_bw.data());
            RadTensor bt_u[4] = {
                make_2d(dkf8.ptr, RAD_F8E4M3, M, n), make_1d(dks.ptr, RAD_F32, M),
                make_1d(dsm.ptr, RAD_I32, M), make_4d(duic.ptr, RAD_U8, pages, 1, bs, n + 4)
            };
            RadArgs ba_u{}; ba_u.t = bt_u; ba_u.n_t = 4; ba_u.p = ps_u; ba_u.n_p = 3;
            ok_u = ok_u && launch_bw_ok(bw, "bw_dsa_index_store", ba_u, s);
            if (!g_dry_run) {
                duic.download(u_bw.data());
                ok_u = ok_u && (u_ref == u_bw);
            }
            report("dsa_index_store_unfused", "dsa_index_store", ok_u, ok_u ? 0.0 : 1.0, 0.0);
        }

        /* dsa_token_score (flattened [M*H, n] + cu_part) */
        std::vector<uint8_t> hq8(static_cast<size_t>(M * H * n));
        std::vector<float>   hqs(static_cast<size_t>(M * H), 0.25f);
        for (auto& b : hq8) b = static_cast<uint8_t>((rand_u32() & 0x3Fu) | 0x20u);
        std::vector<int32_t> hbt  = { 0, 1, 0, -1 };
        std::vector<int32_t> hpos(static_cast<size_t>(M));
        for (int64_t i = 0; i < 12; ++i) hpos[static_cast<size_t>(i)] = static_cast<int32_t>(i);
        for (int64_t i = 12; i < M; ++i) hpos[static_cast<size_t>(i)] = static_cast<int32_t>(i - 12);
        std::vector<int32_t> hcu = { 0, 12, static_cast<int32_t>(M) };
        const int64_t cols = blocks * bs;
        std::vector<float> sc_ref(static_cast<size_t>(M * cols), 0.0f), sc_bw(static_cast<size_t>(M * cols), 0.0f);
        std::vector<int32_t> cup_ref(static_cast<size_t>(seqs + 1), 0), cup_bw(static_cast<size_t>(seqs + 1), 0);
        const RadParam ps_sc[] = { P_I("M", M), P_I("n", n), P_I("heads", H), P_I("window", 0),
                                   P_I("block_size", bs), P_I("seqs", seqs), P_S("dtype", "fp8_e4m3"),
                                   P_I("row_part", 0) };
        RadTensor rt_sc[9] = {
            make_2d(hq8.data(), RAD_F8E4M3, M * H, n), make_2d(hqs.data(), RAD_F32, M * H, 1),
            make_2d(g_ref.data(), RAD_F32, M, H), make_4d(ic_ref.data(), RAD_U8, pages, 1, bs, n + 4),
            make_2d(hbt.data(), RAD_I32, seqs, blocks), make_1d(hpos.data(), RAD_I32, M),
            make_1d(hcu.data(), RAD_I32, seqs + 1), make_2d(sc_ref.data(), RAD_F32, M, cols),
            make_1d(cup_ref.data(), RAD_I32, seqs + 1)
        };
        RadArgs ra_sc{}; ra_sc.t = rt_sc; ra_sc.n_t = 9; ra_sc.p = ps_sc; ra_sc.n_p = 8;
        bool ok_sc = launch_ref_ok(ref, "dsa_token_score", ra_sc);
        DevBuf dq8(hq8.size()), dqs(hqs.size() * 4), dbt(hbt.size() * 4), dpos(hpos.size() * 4),
               dcu(hcu.size() * 4), dsc(sc_bw.size() * 4), dcup(cup_bw.size() * 4);
        dq8.upload(hq8.data()); dqs.upload(hqs.data()); dbt.upload(hbt.data());
        dpos.upload(hpos.data()); dcu.upload(hcu.data());
        dic.upload(ic_ref.data()); dgout.upload(g_ref.data());
        RadTensor bt_sc[9] = {
            make_2d(dq8.ptr, RAD_F8E4M3, M * H, n), make_2d(dqs.ptr, RAD_F32, M * H, 1),
            make_2d(dgout.ptr, RAD_F32, M, H), make_4d(dic.ptr, RAD_U8, pages, 1, bs, n + 4),
            make_2d(dbt.ptr, RAD_I32, seqs, blocks), make_1d(dpos.ptr, RAD_I32, M),
            make_1d(dcu.ptr, RAD_I32, seqs + 1), make_2d(dsc.ptr, RAD_F32, M, cols),
            make_1d(dcup.ptr, RAD_I32, seqs + 1)
        };
        RadArgs ba_sc{}; ba_sc.t = bt_sc; ba_sc.n_t = 9; ba_sc.p = ps_sc; ba_sc.n_p = 8;
        ok_sc = ok_sc && launch_bw_ok(bw, "bw_dsa_token_score", ba_sc, s);
        double err_sc = 0.0;
        if (!g_dry_run) {
            dsc.download(sc_bw.data()); dcup.download(cup_bw.data());
            err_sc = max_abs_diff_f32(sc_ref, sc_bw);
            ok_sc = ok_sc && (err_sc <= 1e-4) && (cup_ref == cup_bw);
        }
        report("dsa_token_score_h4_n128", "dsa_token_score", ok_sc, err_sc, 1e-4);

        /* dsa_token_select (ties + window=0 & window=3 + scores=nullptr) */
        for (int sub = 0; sub < 2; ++sub) {
            const int64_t topk = 4, win = (sub == 0) ? 0 : 3;
            std::vector<float> hsc = sc_ref;
            /* Inject exact ties & NaN/Inf edge cases on row 11 (pos=11). */
            if (sub == 0) {
                hsc[static_cast<size_t>(11 * cols + 2)] = 1.5f;
                hsc[static_cast<size_t>(11 * cols + 5)] = 1.5f;
                hsc[static_cast<size_t>(11 * cols + 7)] = std::numeric_limits<float>::quiet_NaN();
            }
            std::vector<int32_t> sl_ref(static_cast<size_t>(M * (topk + win)), 0),
                                 sl_bw(static_cast<size_t>(M * (topk + win)), 0),
                                 ln_ref(static_cast<size_t>(M), 0), ln_bw(static_cast<size_t>(M), 0);
            const RadParam ps_sel[] = { P_I("M", M), P_I("topk", topk), P_I("window", win),
                                        P_I("block_size", bs), P_I("seqs", seqs) };
            RadTensor rt_sel[6] = {
                (sub == 0) ? make_2d(hsc.data(), RAD_F32, M, cols) : RadTensor{},
                make_2d(hbt.data(), RAD_I32, seqs, blocks), make_1d(hpos.data(), RAD_I32, M),
                make_1d(hcu.data(), RAD_I32, seqs + 1),
                make_2d(sl_ref.data(), RAD_I32, M, topk + win), make_1d(ln_ref.data(), RAD_I32, M)
            };
            RadArgs ra_sel{}; ra_sel.t = rt_sel; ra_sel.n_t = 6; ra_sel.p = ps_sel; ra_sel.n_p = 5;
            bool ok_sel = launch_ref_ok(ref, "dsa_token_select", ra_sel);
            DevBuf dsc2(hsc.size() * 4), dsl2(sl_bw.size() * 4), dln2(ln_bw.size() * 4);
            dsc2.upload(hsc.data());
            RadTensor bt_sel[6] = {
                (sub == 0) ? make_2d(dsc2.ptr, RAD_F32, M, cols) : RadTensor{},
                make_2d(dbt.ptr, RAD_I32, seqs, blocks), make_1d(dpos.ptr, RAD_I32, M),
                make_1d(dcu.ptr, RAD_I32, seqs + 1),
                make_2d(dsl2.ptr, RAD_I32, M, topk + win), make_1d(dln2.ptr, RAD_I32, M)
            };
            RadArgs ba_sel{}; ba_sel.t = bt_sel; ba_sel.n_t = 6; ba_sel.p = ps_sel; ba_sel.n_p = 5;
            ok_sel = ok_sel && launch_bw_ok(bw, "bw_dsa_token_select", ba_sel, s);
            if (!g_dry_run) {
                dsl2.download(sl_bw.data()); dln2.download(ln_bw.data());
                ok_sel = ok_sel && (sl_ref == sl_bw) && (ln_ref == ln_bw);
            }
            report(sub == 0 ? "dsa_token_select_topk4_ties" : "dsa_token_select_null_scores_win3",
                   "dsa_token_select", ok_sel, ok_sel ? 0.0 : 1.0, 0.0);
        }
    }

    /* 10. pixtral_rope & embed_attn (Pixtral Vision) */
    {
        const int64_t M = 16, D = 128, H = 4;
        std::vector<uint16_t> hqkv_init(static_cast<size_t>(M * 3 * H * D));
        for (auto& v : hqkv_init) v = rad_f32_to_bf16(rand_f32(1.0f));
        std::vector<int32_t>  hrc(static_cast<size_t>(2 * M));
        for (int64_t p = 0; p < M; ++p) {
            hrc[static_cast<size_t>(p)]     = static_cast<int32_t>(p / 4);
            hrc[static_cast<size_t>(M + p)] = static_cast<int32_t>(p % 4);
        }
        std::vector<uint16_t> x_ref = hqkv_init, x_bw = hqkv_init;
        const RadParam ps[] = { P_I("M", M), P_I("head_dim", D), P_I("n_head", H),
                                P_F("theta", 10000.0), P_S("dtype", "bf16") };
        RadTensor rt[2] = { make_2d(x_ref.data(), RAD_BF16, M, 3 * H * D), make_2d(hrc.data(), RAD_I32, 2, M) };
        RadArgs ra{}; ra.t = rt; ra.n_t = 2; ra.p = ps; ra.n_p = 5;
        bool ok = launch_ref_ok(ref, "pixtral_rope", ra);
        DevBuf dx(x_bw.size() * 2), drc(hrc.size() * 4);
        dx.upload(x_bw.data()); drc.upload(hrc.data());
        RadTensor bt[2] = { make_2d(dx.ptr, RAD_BF16, M, 3 * H * D), make_2d(drc.ptr, RAD_I32, 2, M) };
        RadArgs ba{}; ba.t = bt; ba.n_t = 2; ba.p = ps; ba.n_p = 5;
        ok = ok && launch_bw_ok(bw, "bw_pixtral_rope", ba, s);
        double err = 0.0;
        if (!g_dry_run) {
            dx.download(x_bw.data());
            err = bf16_ulp_check(x_ref, x_bw, 1.0, 1e-5);
            ok = ok && (err <= 1.0);
        }
        report("pixtral_rope_bf16_d128", "pixtral_rope", ok, err, 1.0);
    }
    {
        const int64_t M = 18, D = 128, H = 4, G = 1;
        std::vector<uint16_t> hq(static_cast<size_t>(M * H * D)),
                              hk(static_cast<size_t>(M * (H / G) * D)),
                              hv(static_cast<size_t>(M * (H / G) * D));
        for (auto& v : hq) v = rad_f32_to_bf16(rand_f32(1.0f));
        for (auto& v : hk) v = rad_f32_to_bf16(rand_f32(1.0f));
        for (auto& v : hv) v = rad_f32_to_bf16(rand_f32(1.0f));
        std::vector<int32_t>  hcu = { 0, 7, 18 };
        std::vector<uint16_t> o_ref(static_cast<size_t>(M * H * D), 0), o_bw(static_cast<size_t>(M * H * D), 0);
        const RadParam ps[] = { P_I("M", M), P_I("head_dim", D), P_I("gqa", G), P_I("causal", 0),
                                P_I("max_seqlen", 16), P_S("dtype", "bf16"),
                                P_F("scale", 1.0 / std::sqrt(static_cast<double>(D))) };
        RadTensor rt[5] = { make_2d(hq.data(), RAD_BF16, M, H * D), make_2d(hk.data(), RAD_BF16, M, (H / G) * D),
                            make_2d(hv.data(), RAD_BF16, M, (H / G) * D), make_1d(hcu.data(), RAD_I32, 3),
                            make_2d(o_ref.data(), RAD_BF16, M, H * D) };
        RadArgs ra{}; ra.t = rt; ra.n_t = 5; ra.p = ps; ra.n_p = 7;
        bool ok = launch_ref_ok(ref, "embed_attn", ra);
        DevBuf dq(hq.size() * 2), dk(hk.size() * 2), dv(hv.size() * 2), dcu(hcu.size() * 4), d_o(o_bw.size() * 2);
        dq.upload(hq.data()); dk.upload(hk.data()); dv.upload(hv.data()); dcu.upload(hcu.data());
        RadTensor bt[5] = { make_2d(dq.ptr, RAD_BF16, M, H * D), make_2d(dk.ptr, RAD_BF16, M, (H / G) * D),
                            make_2d(dv.ptr, RAD_BF16, M, (H / G) * D), make_1d(dcu.ptr, RAD_I32, 3),
                            make_2d(d_o.ptr, RAD_BF16, M, H * D) };
        RadArgs ba{}; ba.t = bt; ba.n_t = 5; ba.p = ps; ba.n_p = 7;
        ok = ok && launch_bw_ok(bw, "bw_embed_attn", ba, s);
        double err = 0.0;
        if (!g_dry_run) {
            d_o.download(o_bw.data());
            err = bf16_ulp_check(o_ref, o_bw, 2.0, 5e-4);
            ok = ok && (err <= 1.0);
        }
        report("embed_attn_bf16_d128_2seg", "embed_attn", ok, err, 1.0);
    }
    /* embed_attn general D > 256 + GQA > 1 path (D=320, H=4, G=2). */
    {
        const int64_t M = 10, D = 320, H = 4, G = 2;
        std::vector<uint16_t> hq(static_cast<size_t>(M * H * D)),
                              hk(static_cast<size_t>(M * (H / G) * D)),
                              hv(static_cast<size_t>(M * (H / G) * D));
        for (auto& v : hq) v = rad_f32_to_bf16(rand_f32(1.0f));
        for (auto& v : hk) v = rad_f32_to_bf16(rand_f32(1.0f));
        for (auto& v : hv) v = rad_f32_to_bf16(rand_f32(1.0f));
        std::vector<int32_t>  hcu = { 0, 4, 10 };
        std::vector<uint16_t> o_ref(static_cast<size_t>(M * H * D), 0), o_bw(static_cast<size_t>(M * H * D), 0);
        const RadParam ps[] = { P_I("M", M), P_I("head_dim", D), P_I("gqa", G), P_I("causal", 0),
                                P_I("max_seqlen", 16), P_S("dtype", "bf16"),
                                P_F("scale", 1.0 / std::sqrt(static_cast<double>(D))) };
        RadTensor rt[5] = { make_2d(hq.data(), RAD_BF16, M, H * D), make_2d(hk.data(), RAD_BF16, M, (H / G) * D),
                            make_2d(hv.data(), RAD_BF16, M, (H / G) * D), make_1d(hcu.data(), RAD_I32, 3),
                            make_2d(o_ref.data(), RAD_BF16, M, H * D) };
        RadArgs ra{}; ra.t = rt; ra.n_t = 5; ra.p = ps; ra.n_p = 7;
        bool ok = launch_ref_ok(ref, "embed_attn", ra);
        DevBuf dq(hq.size() * 2), dk(hk.size() * 2), dv(hv.size() * 2), dcu(hcu.size() * 4), d_o(o_bw.size() * 2);
        dq.upload(hq.data()); dk.upload(hk.data()); dv.upload(hv.data()); dcu.upload(hcu.data());
        RadTensor bt[5] = { make_2d(dq.ptr, RAD_BF16, M, H * D), make_2d(dk.ptr, RAD_BF16, M, (H / G) * D),
                            make_2d(dv.ptr, RAD_BF16, M, (H / G) * D), make_1d(dcu.ptr, RAD_I32, 3),
                            make_2d(d_o.ptr, RAD_BF16, M, H * D) };
        RadArgs ba{}; ba.t = bt; ba.n_t = 5; ba.p = ps; ba.n_p = 7;
        ok = ok && launch_bw_ok(bw, "bw_embed_attn", ba, s);
        double err = 0.0;
        if (!g_dry_run) {
            d_o.download(o_bw.data());
            err = bf16_ulp_check(o_ref, o_bw, 2.0, 5e-4);
            ok = ok && (err <= 1.0);
        }
        report("embed_attn_bf16_gqa2_d320_gen", "embed_attn", ok, err, 1.0);
    }
}

}  /* namespace */

int main(int argc, char** argv) {
    /* Allow bw_selftest's BW_KTQI_MOE_MODE=i8 regression check to toggle mode in-process
     * while production runs keep bw_ktqi_moe_want_i8() cached once with zero hot-path getenv. */
    setenv("BW_SELFTEST_DYNAMIC_ENV", "1", 1);
    bool catalogue_only = false;
    bool require_gpu    = false;
    const char* bw_path  = nullptr;
    const char* ref_path = nullptr;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--catalogue-only") == 0) {
            catalogue_only = true;
        } else if (std::strcmp(argv[i], "--cpu-dry-run") == 0) {
            g_dry_run = true;
        } else if (std::strcmp(argv[i], "--require-gpu") == 0) {
            require_gpu = true;
        } else if (!bw_path) {
            bw_path = argv[i];
        } else if (!ref_path) {
            ref_path = argv[i];
        }
    }
    if (!bw_path) {
        std::fprintf(stderr, "usage: %s [--catalogue-only|--cpu-dry-run|--require-gpu] <libbw.so> [libref.so]\n", argv[0]);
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
        std::fprintf(stderr, "libref.so path required for parity or --cpu-dry-run checks\n");
        return 2;
    }
    LoadedPlugin ref;
    if (!ref.load(ref_path)) return 1;

    cudaStream_t s = nullptr;
    if (!g_dry_run) {
#if defined(RAD_HAVE_CUDA) && RAD_HAVE_CUDA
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
        if (cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess) {
            std::fprintf(stderr, "cudaStreamCreateWithFlags failed\n");
            return 1;
        }
#else
        if (require_gpu) {
            std::fprintf(stderr, "FAIL: --require-gpu set on CPU-only build!\n");
            return 1;
        }
        std::printf("Built without CUDA -- use --cpu-dry-run or --catalogue-only (exit 77)\n");
        return 77;
#endif
    } else {
        std::printf("Running in --cpu-dry-run mode (validating all libref oracles, buffer bounds, and non-no-op checks on CPU)\n");
    }

    test_norms(bw, ref, s);
    test_elem(bw, ref, s);
    test_rope_and_kv(bw, ref, s);
    test_attn_paged(bw, ref, s);
    test_gemm_and_logits(bw, ref, s);
    test_dequant_w4(bw, ref, s);
    test_sampling(bw, ref, s);
    test_quant_act(bw, ref, s);
    test_quant_gemms(bw, ref, s);
    test_ktqi_phase1(bw, ref, s);
    test_ktqi_phase2(bw, ref, s);
    test_dflash(bw, ref, s);
    test_hc_ops(bw, ref, s);
    test_wave_b1_elem_norm_rope(bw, ref, s);
    test_wave_b1_hc_mhc(bw, ref, s);
    test_wave_b1_gdn(bw, ref, s);
    test_wave_b1_moe(bw, ref, s);
    test_wave_b2a_gemm_quant(bw, ref, s);
    test_wave_b2a_ple_vision_elem(bw, ref, s);
    test_wave_b2a_attn_splitkv(bw, ref, s);
    test_wave_b2a_mla_qsa(bw, ref, s);
    test_wave_b2b_ops(bw, ref, s);
    test_lora_ops(bw, ref, s);
    test_collectives(bw, ref, s);
    test_spechub_ops(bw, s);
    test_nemochonk_ml5_sdsa_vision(bw, ref, s);
    test_cuda_event_error_hygiene(bw, s);
    test_cuda_vmm_live(s);
    test_cuda_graph_capture_live(bw, s);

    /* Assert 100% op coverage AND (on live GPU) 100% kernel-row coverage! */
    bool full_cov = true;
    for (int i = 0; i < bw.kernel_count(); ++i) {
        const RadKernelInfo* k = bw.kernel_at(i);
        if (k && k->op && g_tested_ops.find(k->op) == g_tested_ops.end()) {
            fail_msg("coverage_check", (std::string("untested registered op: ") + k->op).c_str());
            full_cov = false;
        }
        if (!g_dry_run && k && k->name && g_tested_kernels.find(k->name) == g_tested_kernels.end()) {
            fail_msg("kernel_coverage_check", (std::string("untested registered kernel: ") + k->name).c_str());
            full_cov = false;
        }
    }
    if (full_cov) report("coverage_100pct_registered_ops", nullptr, true, 0.0, 0.0);

#if defined(RAD_HAVE_CUDA) && RAD_HAVE_CUDA
    if (s) cudaStreamDestroy(s);
#endif
    std::printf("bw_selftest%s summary: %d passed, %d failed\n",
                g_dry_run ? " (--cpu-dry-run)" : "", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
