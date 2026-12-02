/* bw_selftest.cpp -- live Blackwell (sm_120) parity harness comparing libbw.so against libref.so.
 *
 * Works cleanly on BOTH:
 *   - NVIDIA RTX PRO 6000 (96 GB, GB202, sm_120)
 *   - NVIDIA RTX 5070 Ti  (16 GB GDDR7, GB203, sm_120)
 *
 * Usage:
 *   bw_selftest <path/to/libbw.so> <path/to/libref.so>
 *   bw_selftest --catalogue-only <path/to/libbw.so>
 */
#include "rad_abi.h"
#include "rad_plugin.h"
#include "rad_sample.h"

#include <cuda_runtime.h>
#include <dlfcn.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

struct LoadedPlugin {
    void* handle = nullptr;
    const RadPluginInfo* info = nullptr;
    int (*schema_count)(void) = nullptr;
    const RadOpSchema* (*schema_at)(int) = nullptr;
    int (*kernel_count)(void) = nullptr;
    const RadKernelInfo* (*kernel_at)(int) = nullptr;
    void (*close_fn)(void) = nullptr;

    bool load(const char* path) {
        handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
        if (!handle) {
            std::fprintf(stderr, "dlopen(%s) failed: %s\n", path, dlerror());
            return false;
        }
        auto abi_fn = reinterpret_cast<uint32_t (*)(void)>(dlsym(handle, "rad_plugin_abi_version"));
        auto info_fn = reinterpret_cast<const RadPluginInfo* (*)(void)>(dlsym(handle, "rad_plugin_info"));
        schema_count = reinterpret_cast<int (*)(void)>(dlsym(handle, "rad_kernel_schema_count"));
        schema_at    = reinterpret_cast<const RadOpSchema* (*)(int)>(dlsym(handle, "rad_kernel_schema_at"));
        kernel_count = reinterpret_cast<int (*)(void)>(dlsym(handle, "rad_kernel_count"));
        kernel_at    = reinterpret_cast<const RadKernelInfo* (*)(int)>(dlsym(handle, "rad_kernel_at"));
        close_fn     = reinterpret_cast<void (*)(void)>(dlsym(handle, "rad_plugin_close"));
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

uint32_t g_rng = 0x12345678u;
float rand_f32(float scale = 1.0f) {
    g_rng = g_rng * 1664525u + 1013904223u;
    const float u = static_cast<float>(g_rng >> 8) * (1.0f / 16777216.0f);
    return (u * 2.0f - 1.0f) * scale;
}

RadTensor make_tensor_2d(void* data, uint32_t dt, int64_t r, int64_t c) {
    RadTensor t {};
    t.data      = data;
    t.dtype     = dt;
    t.rank      = 2;
    t.shape[0]  = r;
    t.shape[1]  = c;
    t.stride[0] = c;
    t.stride[1] = 1;
    return t;
}

RadTensor make_tensor_1d(void* data, uint32_t dt, int64_t n) {
    RadTensor t {};
    t.data      = data;
    t.dtype     = dt;
    t.rank      = 1;
    t.shape[0]  = n;
    t.stride[0] = 1;
    return t;
}

RadTensor make_tensor_3d(void* data, uint32_t dt, int64_t a, int64_t b, int64_t c) {
    RadTensor t {};
    t.data      = data;
    t.dtype     = dt;
    t.rank      = 3;
    t.shape[0]  = a; t.shape[1]  = b; t.shape[2]  = c;
    t.stride[0] = b * c; t.stride[1] = c; t.stride[2] = 1;
    return t;
}

RadTensor make_tensor_4d(void* data, uint32_t dt, int64_t a, int64_t b, int64_t c, int64_t d) {
    RadTensor t {};
    t.data      = data;
    t.dtype     = dt;
    t.rank      = 4;
    t.shape[0]  = a; t.shape[1]  = b; t.shape[2]  = c; t.shape[3]  = d;
    t.stride[0] = b * c * d; t.stride[1] = c * d; t.stride[2] = d; t.stride[3] = 1;
    return t;
}

double max_abs_diff_bf16(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = std::fabs(static_cast<double>(rad_bf16_to_f32(a[i])) -
                                   static_cast<double>(rad_bf16_to_f32(b[i])));
        if (d > m) m = d;
    }
    return m;
}

double max_abs_diff_f32(const std::vector<float>& a, const std::vector<float>& b) {
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::isnan(a[i]) && std::isnan(b[i])) continue;
        const double d = std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
        if (d > m) m = d;
    }
    return m;
}

struct DevBuf {
    void* ptr = nullptr;
    size_t sz = 0;
    explicit DevBuf(size_t bytes) : sz(bytes) {
        if (bytes > 0) cudaMalloc(&ptr, bytes);
    }
    ~DevBuf() { if (ptr) cudaFree(ptr); }
    void upload(const void* src) { cudaMemcpy(ptr, src, sz, cudaMemcpyHostToDevice); }
    void download(void* dst) const { cudaMemcpy(dst, ptr, sz, cudaMemcpyDeviceToHost); }
};

int g_pass = 0;
int g_fail = 0;

void report(const char* name, bool ok, double err, double tol) {
    if (ok) {
        ++g_pass;
        std::printf("  PASS  %-26s max_err=%.3e (tol=%.1e)\n", name, err, tol);
    } else {
        ++g_fail;
        std::printf("  FAIL  %-26s max_err=%.3e (tol=%.1e)\n", name, err, tol);
    }
}

void test_rmsnorm(const LoadedPlugin& bw, const LoadedPlugin& ref, cudaStream_t s) {
    const int64_t M = 8, N = 256;
    std::vector<uint16_t> hx(M * N), hw(N), hy_ref(M * N), hy_bw(M * N);
    for (auto& v : hx) v = rad_f32_to_bf16(rand_f32(2.0f));
    for (auto& v : hw) v = rad_f32_to_bf16(rand_f32(0.5f));

    RadParam params[] = {
        { "M", RAD_P_INT, M, 0, nullptr, 0.0 },
        { "n", RAD_P_INT, N, 0, nullptr, 0.0 },
        { "eps", RAD_P_F64, 0, 0, nullptr, 1e-6 },
        { "dtype", RAD_P_STR, 0, 0, "bf16", 0.0 },
        { "wadd", RAD_P_F64, 0, 0, nullptr, 1.0 },
    };

    RadTensor rt[] = { make_tensor_2d(hx.data(), RAD_BF16, M, N),
                       make_tensor_1d(hw.data(), RAD_BF16, N),
                       make_tensor_2d(hy_ref.data(), RAD_BF16, M, N) };
    RadArgs ra { rt, 3, params, 5, nullptr, 0, nullptr, 0, 1 };
    ref.find_op("rmsnorm")->launch(&ra, nullptr);

    DevBuf dx(M * N * 2), dw(N * 2), dy(M * N * 2);
    dx.upload(hx.data()); dw.upload(hw.data());
    RadTensor dt[] = { make_tensor_2d(dx.ptr, RAD_BF16, M, N),
                       make_tensor_1d(dw.ptr, RAD_BF16, N),
                       make_tensor_2d(dy.ptr, RAD_BF16, M, N) };
    RadArgs ba { dt, 3, params, 5, nullptr, 0, nullptr, 0, 1 };
    int rc = bw.find_kernel("bw_rmsnorm")->launch(&ba, reinterpret_cast<RadStream>(s));
    cudaStreamSynchronize(s);
    dy.download(hy_bw.data());
    const double err = max_abs_diff_bf16(hy_ref, hy_bw);
    report("rmsnorm(bf16,wadd=1)", rc == RAD_OK && err <= 2e-2, err, 2e-2);
}

void test_lerp_sigmoid(const LoadedPlugin& bw, const LoadedPlugin& ref, cudaStream_t s) {
    const int64_t M = 8, N = 512;
    std::vector<uint16_t> ha(M * N), hb(M * N), hw(1), hy_ref(M * N), hy_bw(M * N);
    for (auto& v : ha) v = rad_f32_to_bf16(rand_f32(2.0f));
    for (auto& v : hb) v = rad_f32_to_bf16(rand_f32(2.0f));
    hw[0] = rad_f32_to_bf16(0.35f);

    RadParam params[] = {
        { "M", RAD_P_INT, M, 0, nullptr, 0.0 },
        { "n", RAD_P_INT, N, 0, nullptr, 0.0 },
        { "dtype", RAD_P_STR, 0, 0, "bf16", 0.0 },
    };
    RadTensor rt[] = { make_tensor_2d(ha.data(), RAD_BF16, M, N),
                       make_tensor_2d(hb.data(), RAD_BF16, M, N),
                       make_tensor_1d(hw.data(), RAD_BF16, 1),
                       make_tensor_2d(hy_ref.data(), RAD_BF16, M, N) };
    RadArgs ra { rt, 4, params, 3, nullptr, 0, nullptr, 0, 1 };
    ref.find_op("lerp_sigmoid")->launch(&ra, nullptr);

    DevBuf da(M * N * 2), db(M * N * 2), dw(2), dy(M * N * 2);
    da.upload(ha.data()); db.upload(hb.data()); dw.upload(hw.data());
    RadTensor dt[] = { make_tensor_2d(da.ptr, RAD_BF16, M, N),
                       make_tensor_2d(db.ptr, RAD_BF16, M, N),
                       make_tensor_1d(dw.ptr, RAD_BF16, 1),
                       make_tensor_2d(dy.ptr, RAD_BF16, M, N) };
    RadArgs ba { dt, 4, params, 3, nullptr, 0, nullptr, 0, 1 };
    int rc = bw.find_kernel("bw_lerp_sigmoid")->launch(&ba, reinterpret_cast<RadStream>(s));
    cudaStreamSynchronize(s);
    dy.download(hy_bw.data());
    const double err = max_abs_diff_bf16(hy_ref, hy_bw);
    report("lerp_sigmoid(Ripple)", rc == RAD_OK && err <= 1e-2, err, 1e-2);
}

void test_gemm_nt(const LoadedPlugin& bw, const LoadedPlugin& ref, cudaStream_t s) {
    const int64_t M = 16, N = 64, K = 128;
    std::vector<uint16_t> ha(M * K), hb(N * K), hy_ref(M * N), hy_bw(M * N);
    for (auto& v : ha) v = rad_f32_to_bf16(rand_f32(0.5f));
    for (auto& v : hb) v = rad_f32_to_bf16(rand_f32(0.5f));

    RadParam params[] = {
        { "M", RAD_P_INT, M, 0, nullptr, 0.0 },
        { "N", RAD_P_INT, N, 0, nullptr, 0.0 },
        { "K", RAD_P_INT, K, 0, nullptr, 0.0 },
        { "dtype", RAD_P_STR, 0, 0, "bf16", 0.0 },
    };
    RadTensor rt[] = { make_tensor_2d(ha.data(), RAD_BF16, M, K),
                       make_tensor_2d(hb.data(), RAD_BF16, N, K),
                       make_tensor_2d(hy_ref.data(), RAD_BF16, M, N) };
    RadArgs ra { rt, 3, params, 4, nullptr, 0, nullptr, 0, 1 };
    ref.find_op("gemm_nt")->launch(&ra, nullptr);

    DevBuf da(M * K * 2), db(N * K * 2), dy(M * N * 2);
    da.upload(ha.data()); db.upload(hb.data());
    RadTensor dt[] = { make_tensor_2d(da.ptr, RAD_BF16, M, K),
                       make_tensor_2d(db.ptr, RAD_BF16, N, K),
                       make_tensor_2d(dy.ptr, RAD_BF16, M, N) };
    RadArgs ba { dt, 3, params, 4, nullptr, 0, nullptr, 0, 1 };
    int rc = bw.find_kernel("bw_gemm_nt")->launch(&ba, reinterpret_cast<RadStream>(s));
    cudaStreamSynchronize(s);
    dy.download(hy_bw.data());
    const double err = max_abs_diff_bf16(hy_ref, hy_bw);
    report("gemm_nt(bf16,cuBLASLt)", rc == RAD_OK && err <= 5e-2, err, 5e-2);
}

void test_attn_paged(const LoadedPlugin& bw, const LoadedPlugin& ref, cudaStream_t s) {
    /* Ripple-65B geometry: head_dim=128, gqa=10, block_size=16 */
    const int64_t n_seq = 2, q_len = 2, kv_heads = 2, gqa = 10, q_heads = kv_heads * gqa;
    const int64_t hd = 128, bs = 16, ctx = 24, n_blk_seq = 2, n_blocks = n_seq * n_blk_seq;
    const int64_t rows = n_seq * q_len;

    std::vector<uint16_t> hq(rows * q_heads * hd), hkv(n_blocks * kv_heads * bs * 2 * hd);
    std::vector<uint16_t> ho_ref(rows * q_heads * hd), ho_bw(rows * q_heads * hd);
    for (auto& v : hq)  v = rad_f32_to_bf16(rand_f32(0.4f));
    for (auto& v : hkv) v = rad_f32_to_bf16(rand_f32(0.4f));
    std::vector<int32_t> hbt = { 0, 1, 2, 3 };
    std::vector<int32_t> hsu = { (int32_t)ctx, (int32_t)ctx };

    RadParam params[] = {
        { "q_len", RAD_P_INT, q_len, 0, nullptr, 0.0 },
        { "head_dim", RAD_P_INT, hd, 0, nullptr, 0.0 },
        { "gqa", RAD_P_INT, gqa, 0, nullptr, 0.0 },
        { "block_size", RAD_P_INT, bs, 0, nullptr, 0.0 },
        { "causal", RAD_P_INT, 1, 0, nullptr, 0.0 },
        { "window", RAD_P_INT, 0, 0, nullptr, 0.0 },
        { "q_dtype", RAD_P_STR, 0, 0, "bf16", 0.0 },
        { "kv_dtype", RAD_P_STR, 0, 0, "bf16", 0.0 },
    };
    RadTensor empty {};
    RadTensor rt[] = {
        make_tensor_3d(hq.data(), RAD_BF16, rows, q_heads, hd),
        make_tensor_4d(hkv.data(), RAD_BF16, n_blocks, kv_heads, bs, 2 * hd),
        make_tensor_2d(hbt.data(), RAD_I32, n_seq, n_blk_seq),
        make_tensor_1d(hsu.data(), RAD_I32, n_seq),
        empty, empty, empty,
        make_tensor_3d(ho_ref.data(), RAD_BF16, rows, q_heads, hd),
    };
    RadArgs ra { rt, 8, params, 8, nullptr, 0, nullptr, 0, 1 };
    ref.find_op("attn_paged")->launch(&ra, nullptr);

    DevBuf dq(hq.size() * 2), dkv(hkv.size() * 2), dbt(hbt.size() * 4), dsu(hsu.size() * 4), dout(ho_bw.size() * 2);
    dq.upload(hq.data()); dkv.upload(hkv.data()); dbt.upload(hbt.data()); dsu.upload(hsu.data());
    RadTensor dt[] = {
        make_tensor_3d(dq.ptr, RAD_BF16, rows, q_heads, hd),
        make_tensor_4d(dkv.ptr, RAD_BF16, n_blocks, kv_heads, bs, 2 * hd),
        make_tensor_2d(dbt.ptr, RAD_I32, n_seq, n_blk_seq),
        make_tensor_1d(dsu.ptr, RAD_I32, n_seq),
        empty, empty, empty,
        make_tensor_3d(dout.ptr, RAD_BF16, rows, q_heads, hd),
    };
    RadArgs ba { dt, 8, params, 8, nullptr, 0, nullptr, 0, 1 };
    int rc = bw.find_kernel("bw_attn_paged")->launch(&ba, reinterpret_cast<RadStream>(s));
    cudaStreamSynchronize(s);
    dout.download(ho_bw.data());
    const double err = max_abs_diff_bf16(ho_ref, ho_bw);
    report("attn_paged(h128_gqa10)", rc == RAD_OK && err <= 2e-2, err, 2e-2);
}

void test_cast_v3_ops(const LoadedPlugin& bw, const LoadedPlugin& ref, cudaStream_t s) {
    /* Verify hc_cast_route (full_stream + OOD whiten) + hc_cast_add (mode=4 target_cos) */
    const int64_t M = 4, N = 128, HC = 4, R = 3, E = 3, S = 16;
    const int64_t rw = HC * N;
    std::vector<uint16_t> hh_ref(M * rw), hh_bw(M * rw);
    for (size_t i = 0; i < hh_ref.size(); ++i) hh_ref[i] = rad_f32_to_bf16(rand_f32(1.0f));
    hh_bw = hh_ref;

    const int64_t rtbl_sz = (1 + R) * rw + 2 * R;
    std::vector<float> hrtbl(rtbl_sz);
    for (auto& v : hrtbl) v = rand_f32(0.5f);
    std::vector<int32_t> hon_route = { (0 << 8) | 1, (1 << 8) | 1, (2 << 8) | 1, (3 << 8) | 1 };
    std::vector<int32_t> hseq_ref(S, -1), hseq_bw(S, -1);

    RadParam rparams[] = {
        { "M", RAD_P_INT, M, 0, nullptr, 0.0 },
        { "n", RAD_P_INT, N, 0, nullptr, 0.0 },
        { "hc", RAD_P_INT, HC, 0, nullptr, 0.0 },
        { "n_routes", RAD_P_INT, R, 0, nullptr, 0.0 },
        { "max_slots", RAD_P_INT, S, 0, nullptr, 0.0 },
        { "min_margin", RAD_P_F64, 0, 0, nullptr, 0.0 },
        { "router_full_stream", RAD_P_INT, 1, 0, nullptr, 0.0 },
        { "dtype", RAD_P_STR, 0, 0, "bf16", 0.0 },
    };
    RadTensor empty {};
    RadTensor rrt[] = {
        make_tensor_2d(hh_ref.data(), RAD_BF16, M, rw),
        make_tensor_1d(hrtbl.data(), RAD_F32, rtbl_sz),
        make_tensor_1d(hon_route.data(), RAD_I32, M),
        make_tensor_1d(hseq_ref.data(), RAD_I32, S),
        empty, empty
    };
    RadArgs rra { rrt, 6, rparams, 8, nullptr, 0, nullptr, 0, 1 };
    ref.find_op("hc_cast_route")->launch(&rra, nullptr);

    DevBuf dh(hh_bw.size() * 2), drtbl(hrtbl.size() * 4), don(M * 4), dseq(S * 4);
    dh.upload(hh_bw.data()); drtbl.upload(hrtbl.data()); don.upload(hon_route.data()); dseq.upload(hseq_bw.data());
    RadTensor brt[] = {
        make_tensor_2d(dh.ptr, RAD_BF16, M, rw),
        make_tensor_1d(drtbl.ptr, RAD_F32, rtbl_sz),
        make_tensor_1d(don.ptr, RAD_I32, M),
        make_tensor_1d(dseq.ptr, RAD_I32, S),
        empty, empty
    };
    RadArgs bra { brt, 6, rparams, 8, nullptr, 0, nullptr, 0, 1 };
    int rc = bw.find_kernel("bw_hc_cast_route")->launch(&bra, reinterpret_cast<RadStream>(s));
    cudaStreamSynchronize(s);
    dseq.download(hseq_bw.data());
    bool route_match = (rc == RAD_OK && hseq_ref == hseq_bw);
    report("hc_cast_route(full_str)", route_match, route_match ? 0.0 : 1.0, 0.0);

    /* Now test hc_cast_add with inject_mode=4 (relative cosine clamping) */
    std::vector<float> hdir(E * rw);
    for (auto& v : hdir) v = rand_f32(0.3f);
    std::vector<int32_t> hrmap = { 0, 0, 0, 1, 1, 1, 2, 2, 2 };
    std::vector<int32_t> hon_add = { (0 << 8) | 4, (1 << 8) | 4, (2 << 8) | 4, (3 << 8) | 4 };
    RadParam aparams[] = {
        { "M", RAD_P_INT, M, 0, nullptr, 0.0 },
        { "n", RAD_P_INT, N, 0, nullptr, 0.0 },
        { "hc", RAD_P_INT, HC, 0, nullptr, 0.0 },
        { "n_routes", RAD_P_INT, R, 0, nullptr, 0.0 },
        { "n_experts", RAD_P_INT, E, 0, nullptr, 0.0 },
        { "max_slots", RAD_P_INT, S, 0, nullptr, 0.0 },
        { "post_router", RAD_P_INT, 1, 0, nullptr, 0.0 },
        { "inject_mode", RAD_P_INT, 4, 0, nullptr, 0.0 },
        { "target_proj", RAD_P_F64, 0, 0, nullptr, 0.15 },
        { "dtype", RAD_P_STR, 0, 0, "bf16", 0.0 },
    };
    RadTensor art[] = {
        make_tensor_2d(hh_ref.data(), RAD_BF16, M, rw),
        make_tensor_1d(hdir.data(), RAD_F32, E * rw),
        make_tensor_1d(hrmap.data(), RAD_I32, R * 3),
        make_tensor_1d(hseq_ref.data(), RAD_I32, S),
        make_tensor_1d(hon_add.data(), RAD_I32, M),
        empty, empty, empty
    };
    RadArgs ara { art, 8, aparams, 10, nullptr, 0, nullptr, 0, 1 };
    ref.find_op("hc_cast_add")->launch(&ara, nullptr);

    DevBuf ddir(hdir.size() * 4), drmap(hrmap.size() * 4);
    ddir.upload(hdir.data()); drmap.upload(hrmap.data()); don.upload(hon_add.data());
    RadTensor bat[] = {
        make_tensor_2d(dh.ptr, RAD_BF16, M, rw),
        make_tensor_1d(ddir.ptr, RAD_F32, E * rw),
        make_tensor_1d(drmap.ptr, RAD_I32, R * 3),
        make_tensor_1d(dseq.ptr, RAD_I32, S),
        make_tensor_1d(don.ptr, RAD_I32, M),
        empty, empty, empty
    };
    RadArgs baa { bat, 8, aparams, 10, nullptr, 0, nullptr, 0, 1 };
    rc = bw.find_kernel("bw_hc_cast_add")->launch(&baa, reinterpret_cast<RadStream>(s));
    cudaStreamSynchronize(s);
    dh.download(hh_bw.data());
    const double err = max_abs_diff_bf16(hh_ref, hh_bw);
    report("hc_cast_add(target_cos)", rc == RAD_OK && err <= 2e-2, err, 2e-2);
}

void test_sample_argmax_topk(const LoadedPlugin& bw, const LoadedPlugin& ref, cudaStream_t s) {
    const int64_t M = 4, V = 1024, NC = 16;
    std::vector<float> hlg(M * V);
    for (auto& v : hlg) v = rand_f32(10.0f);
    std::vector<RadSampleParams> hpr(M);
    for (int i = 0; i < M; ++i) {
        std::memset(&hpr[i], 0, sizeof(RadSampleParams));
        hpr[i].top_k = 8;
        hpr[i].temp  = 1.0f;
    }
    std::vector<int32_t> htok_ref(M), htok_bw(M);
    RadParam p1[] = { { "M", RAD_P_INT, M, 0, nullptr, 0.0 },
                      { "n_vocab", RAD_P_INT, V, 0, nullptr, 0.0 } };
    RadTensor rt1[] = { make_tensor_2d(hlg.data(), RAD_F32, M, V),
                        make_tensor_1d(hpr.data(), RAD_U8, M * sizeof(RadSampleParams)),
                        make_tensor_1d(htok_ref.data(), RAD_I32, M) };
    RadArgs ra1 { rt1, 3, p1, 2, nullptr, 0, nullptr, 0, 1 };
    ref.find_op("sample_argmax")->launch(&ra1, nullptr);

    DevBuf dlg(hlg.size() * 4), dpr(M * sizeof(RadSampleParams)), dtok(M * 4);
    dlg.upload(hlg.data()); dpr.upload(hpr.data());
    RadTensor dt1[] = { make_tensor_2d(dlg.ptr, RAD_F32, M, V),
                        make_tensor_1d(dpr.ptr, RAD_U8, M * sizeof(RadSampleParams)),
                        make_tensor_1d(dtok.ptr, RAD_I32, M) };
    RadArgs ba1 { dt1, 3, p1, 2, nullptr, 0, nullptr, 0, 1 };
    int rc = bw.find_kernel("bw_sample_argmax")->launch(&ba1, reinterpret_cast<RadStream>(s));
    cudaStreamSynchronize(s);
    dtok.download(htok_bw.data());
    report("sample_argmax(exact)", rc == RAD_OK && htok_ref == htok_bw,
           htok_ref == htok_bw ? 0.0 : 1.0, 0.0);

    std::vector<int32_t> hci_ref(M * NC), hci_bw(M * NC);
    std::vector<float>   hcv_ref(M * NC), hcv_bw(M * NC);
    RadTensor empty {};
    RadTensor rt2[] = { make_tensor_2d(hlg.data(), RAD_F32, M, V),
                        make_tensor_1d(hpr.data(), RAD_U8, M * sizeof(RadSampleParams)),
                        make_tensor_2d(hci_ref.data(), RAD_I32, M, NC),
                        make_tensor_2d(hcv_ref.data(), RAD_F32, M, NC), empty };
    RadArgs ra2 { rt2, 5, p1, 2, nullptr, 0, nullptr, 0, 1 };
    ref.find_op("sample_topk")->launch(&ra2, nullptr);

    DevBuf dci(M * NC * 4), dcv(M * NC * 4);
    RadTensor dt2[] = { make_tensor_2d(dlg.ptr, RAD_F32, M, V),
                        make_tensor_1d(dpr.ptr, RAD_U8, M * sizeof(RadSampleParams)),
                        make_tensor_2d(dci.ptr, RAD_I32, M, NC),
                        make_tensor_2d(dcv.ptr, RAD_F32, M, NC), empty };
    RadArgs ba2 { dt2, 5, p1, 2, nullptr, 0, nullptr, 0, 1 };
    rc = bw.find_kernel("bw_sample_topk")->launch(&ba2, reinterpret_cast<RadStream>(s));
    cudaStreamSynchronize(s);
    dci.download(hci_bw.data()); dcv.download(hcv_bw.data());
    const double err = max_abs_diff_f32(hcv_ref, hcv_bw);
    report("sample_topk(exact)", rc == RAD_OK && hci_ref == hci_bw && err == 0.0, err, 0.0);
}

}  /* namespace */

int main(int argc, char** argv) {
    bool catalogue_only = false;
    const char* bw_path  = nullptr;
    const char* ref_path = nullptr;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--catalogue-only") == 0) {
            catalogue_only = true;
        } else if (!bw_path) {
            bw_path = argv[i];
        } else if (!ref_path) {
            ref_path = argv[i];
        }
    }
    if (!bw_path) {
        std::fprintf(stderr, "usage: %s [--catalogue-only] <libbw.so> [libref.so]\n", argv[0]);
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
        std::printf("No CUDA GPU visible -- skipping live GPU parity checks (exit 77)\n");
        return 77;
    }
    cudaDeviceProp p {};
    cudaGetDeviceProperties(&p, 0);
    size_t freeb = 0, totalb = 0;
    cudaMemGetInfo(&freeb, &totalb);
    std::printf("GPU 0: %s (sm_%d%d, %d SMs, %.2f / %.2f GiB free)\n",
                p.name, p.major, p.minor, p.multiProcessorCount,
                static_cast<double>(freeb) / (1024.0 * 1024.0 * 1024.0),
                static_cast<double>(totalb) / (1024.0 * 1024.0 * 1024.0));

    cudaStream_t s = nullptr;
    cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
    test_rmsnorm(bw, ref, s);
    test_lerp_sigmoid(bw, ref, s);
    test_gemm_nt(bw, ref, s);
    test_attn_paged(bw, ref, s);
    test_cast_v3_ops(bw, ref, s);
    test_sample_argmax_topk(bw, ref, s);
    cudaStreamDestroy(s);

    std::printf("bw_selftest summary: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
