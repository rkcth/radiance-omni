/* bw_gemm.cu -- cuBLASLt BF16/FP16/F32 dense GEMM (`gemm_nt`, `logits_gemm`) for Blackwell sm_120.
 *
 * Computes Y[M, N] = A[M, K] @ B[N, K]^T in row-major order via column-major mapping:
 *   C_col[N, M] = B_col[K, N]^T @ A_col[K, M]  (TRANSA=OP_T on B, TRANSB=OP_N on A).
 *
 * Fixes all P0 & P1 review findings:
 *   - Eliminates multi-stream workspace data race: uses RadArgs::scratch (per-lane arena scratch)
 *     when provided, or a per-(device, cudaStream_t) workspace map for cold callers.
 *   - Caches cuBLASLt algorithms by (dev, types, M, N, K, lda, ldb, ldy, ws_sz) off the hot path.
 *   - Pre-initializes cuBLASLt handle via RadKernelInfo::init (`bw_rad_gemm_init`) + reports
 *     workspace via `bw_rad_gemm_scratch`.
 *   - Uses exact `bw::is_uniform_2d` / `bw::rowoff` so rank-3 flattened activations ([T, H, D]
 *     into o_proj [T, H*D]) work identically to libref.
 *   - Clears stale CUDA errors before fallback, logs any fallback to stderr, exposes
 *     `bw_gemm_lt_hits()` / `bw_gemm_fallback_hits()` for selftest assertions, and switches
 *     devices cleanly with `cudaSetDevice(i)` inside `bw_gemm_shutdown()`.
 */
#include "bw_common.cuh"

#include <cublasLt.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <unordered_map>

namespace {

constexpr int    kMaxDevices       = 16;
constexpr size_t kLtWorkspaceBytes = 16u * 1024u * 1024u;  /* 16 MiB: safe for 16 GB RTX 5070 Ti */
constexpr size_t kLtMinWsBytes     = 4u  * 1024u * 1024u;
constexpr size_t kMaxStreamWsPerDev = 8;
constexpr size_t kMaxAlgoCache      = 4096;

struct AlgoKey {
    int            dev;
    int            a_type;
    int            b_type;
    int            y_type;
    uint32_t       align_a;
    uint32_t       align_b;
    uint32_t       align_y;
    int64_t        M, N, K;
    int64_t        lda, ldb, ldy;
    size_t         ws_sz;

    bool operator==(const AlgoKey& o) const {
        return dev == o.dev && a_type == o.a_type && b_type == o.b_type && y_type == o.y_type &&
               align_a == o.align_a && align_b == o.align_b && align_y == o.align_y &&
               M == o.M && N == o.N && K == o.K && lda == o.lda && ldb == o.ldb && ldy == o.ldy &&
               ws_sz == o.ws_sz;
    }
};

struct AlgoKeyHash {
    size_t operator()(const AlgoKey& k) const noexcept {
        uint64_t h = 14695981039346656037ull;
        auto mix = [&](uint64_t v) { h ^= v; h *= 1099511628211ull; };
        mix(static_cast<uint64_t>(k.dev));
        mix(static_cast<uint64_t>(k.a_type) | (static_cast<uint64_t>(k.b_type) << 8) |
            (static_cast<uint64_t>(k.y_type) << 16) | (static_cast<uint64_t>(k.align_a) << 24) |
            (static_cast<uint64_t>(k.align_b) << 32) | (static_cast<uint64_t>(k.align_y) << 40));
        mix(static_cast<uint64_t>(k.M));
        mix(static_cast<uint64_t>(k.N));
        mix(static_cast<uint64_t>(k.K));
        mix(static_cast<uint64_t>(k.lda));
        mix(static_cast<uint64_t>(k.ldb));
        mix(static_cast<uint64_t>(k.ldy));
        mix(static_cast<uint64_t>(k.ws_sz));
        return static_cast<size_t>(h);
    }
};

static inline uint32_t ptr_align16(const void* p) {
    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
    if ((a & 15u) == 0) return 16u;
    if ((a & 7u)  == 0) return 8u;
    if ((a & 3u)  == 0) return 4u;
    if ((a & 1u)  == 0) return 2u;
    return 1u;
}

struct CachedAlgo {
    bool                 found = false;
    bool                 logged_fallback = false;
    cublasLtMatmulAlgo_t algo {};
};

struct StreamWs {
    void*  ptr = nullptr;
    size_t sz  = 0;
};

struct LtDevice {
    cublasLtHandle_t handle = nullptr;
    StreamWs         eager_ws {};
    std::unordered_map<uintptr_t, StreamWs> stream_ws;
};

std::mutex g_lt_mu;
LtDevice   g_lt[kMaxDevices];
std::unordered_map<AlgoKey, CachedAlgo, AlgoKeyHash> g_algo_cache;

std::atomic<uint64_t> g_lt_hits{0};
std::atomic<uint64_t> g_fallback_hits{0};

void alloc_lt_ws(StreamWs* out) {
    size_t req = kLtWorkspaceBytes;
    size_t freeb = 0, totalb = 0;
    if (cudaMemGetInfo(&freeb, &totalb) == cudaSuccess) {
        if (freeb < 512u * 1024u * 1024u) req = kLtMinWsBytes;
    } else {
        (void)cudaGetLastError();
    }
    void* p = nullptr;
    if (cudaMalloc(&p, req) == cudaSuccess && p) {
        out->ptr = p;
        out->sz  = req;
    } else {
        (void)cudaGetLastError();
    }
}

cublasLtHandle_t get_lt_handle_locked(int dev, bool allow_create) {
    if (dev < 0 || dev >= kMaxDevices) return nullptr;
    std::lock_guard<std::mutex> lk(g_lt_mu);
    LtDevice& d = g_lt[dev];
    if (!d.handle && allow_create) {
        if (cublasLtCreate(&d.handle) != CUBLAS_STATUS_SUCCESS) {
            d.handle = nullptr;
        }
    }
    if (allow_create && !d.eager_ws.ptr && d.stream_ws.empty()) {
        alloc_lt_ws(&d.eager_ws);
    }
    return d.handle;
}

cublasLtHandle_t ensure_lt_handle(int dev) {
    return get_lt_handle_locked(dev, true);
}

/* Obtain a stream-isolated workspace: prefer RadArgs::scratch (per-lane arena from Ctx),
 * otherwise look up or adopt the eagerly pre-allocated workspace (so capture-time and live
 * calls select identical cuBLASLt algorithms without calling cudaMalloc during capture). */
void get_stream_workspace(int dev, cudaStream_t stream, const RadArgs* a,
                          void** out_ws, size_t* out_sz) {
    if (a && a->scratch && a->scratch_bytes >= static_cast<int64_t>(kLtMinWsBytes)) {
        *out_ws = a->scratch;
        *out_sz = static_cast<size_t>(a->scratch_bytes);
        return;
    }
    *out_ws = nullptr;
    *out_sz = 0;
    if (dev < 0 || dev >= kMaxDevices) return;
    const uintptr_t skey = reinterpret_cast<uintptr_t>(stream);
    std::lock_guard<std::mutex> lk(g_lt_mu);
    LtDevice& d = g_lt[dev];
    auto it = d.stream_ws.find(skey);
    if (it != d.stream_ws.end()) {
        *out_ws = it->second.ptr;
        *out_sz = it->second.sz;
        return;
    }
    if (d.eager_ws.ptr) {
        /* Hand off the pre-allocated workspace to this stream with zero cudaMalloc. */
        d.stream_ws[skey] = d.eager_ws;
        *out_ws = d.eager_ws.ptr;
        *out_sz = d.eager_ws.sz;
        d.eager_ws = StreamWs{};
        return;
    }
    if (d.stream_ws.size() >= kMaxStreamWsPerDev) return;  /* zero-workspace cuBLASLt fallback */
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    const cudaError_t ce = cudaStreamIsCapturing(stream, &cap_st);
    if (ce != cudaSuccess) (void)cudaGetLastError();
    if (ce == cudaSuccess && cap_st != cudaStreamCaptureStatusNone) {
        return;  /* never call cudaMalloc during CUDA Graph stream capture */
    }
    StreamWs ws {};
    alloc_lt_ws(&ws);
    if (ws.ptr) {
        d.stream_ws[skey] = ws;
        *out_ws = ws.ptr;
        *out_sz = ws.sz;
    }
}

bool to_cuda_dt(uint32_t dt, cudaDataType_t* out) {
    switch (dt) {
        case RAD_BF16: *out = CUDA_R_16BF; return true;
        case RAD_F16:  *out = CUDA_R_16F;  return true;
        case RAD_F32:  *out = CUDA_R_32F;  return true;
        default:       return false;
    }
}

/* Deterministic fallback kernel using exact TensorView rowoff/laststride for non-uniform views
 * or unsupported mixed-dtype combinations. */
__global__ void bw_gemm_nt_fallback_kernel(const void* A, bw::TensorView av,
                                           const void* B, bw::TensorView bv,
                                           void* Y, bw::TensorView yv,
                                           int64_t M, int64_t N, int64_t K) {
    const int64_t n = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t m = static_cast<int64_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    if (m >= M || n >= N) return;
    float acc = 0.0f;
    const int64_t ab = bw::rowoff(av, m, K);
    const int64_t bb = bw::rowoff(bv, n, K);
    const int64_t as = bw::laststride(av);
    const int64_t bs = bw::laststride(bv);
    for (int64_t k = 0; k < K; ++k) {
        acc += bw::ld_dt(av.dtype, A, ab + k * as) * bw::ld_dt(bv.dtype, B, bb + k * bs);
    }
    const int64_t yb = bw::rowoff(yv, m, N);
    bw::st_dt(yv.dtype, Y, yb + n * bw::laststride(yv), acc);
}

int bw_run_gemm_nt(const RadArgs* a, const RadTensor* A, const RadTensor* B, const RadTensor* Y,
                   int64_t M, int64_t N, int64_t K, RadStream s, const char* op_label) {
    bw::drain_stale_error(op_label);
    cudaStream_t stream = bw::to_cuda_stream(s);

    int64_t lda = 0, ldb = 0, ldy = 0;
    cudaDataType_t a_type, b_type, y_type;
    const bool lt_eligible =
        to_cuda_dt(A->dtype, &a_type) &&
        to_cuda_dt(B->dtype, &b_type) &&
        to_cuda_dt(Y->dtype, &y_type) &&
        bw::is_uniform_2d(A, K, &lda) &&
        bw::is_uniform_2d(B, K, &ldb) &&
        bw::is_uniform_2d(Y, N, &ldy);

    if (lt_eligible) {
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) {
            (void)cudaGetLastError();
            dev = 0;
        }
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        const bool capturing = (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess &&
                                cap_st != cudaStreamCaptureStatusNone);
        cublasLtHandle_t handle = get_lt_handle_locked(dev, !capturing);
        if (handle) {
            void*  ws    = nullptr;
            size_t ws_sz = 0;
            get_stream_workspace(dev, stream, a, &ws, &ws_sz);

            cublasLtMatmulDesc_t   desc = nullptr;
            cublasLtMatrixLayout_t layB = nullptr, layA = nullptr, layY = nullptr;
            cublasOperation_t opT = CUBLAS_OP_T;
            cublasOperation_t opN = CUBLAS_OP_N;

            cublasStatus_t cs = cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
            if (cs == CUBLAS_STATUS_SUCCESS) {
                cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
                cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
                cs = cublasLtMatrixLayoutCreate(&layB, b_type, static_cast<uint64_t>(K), static_cast<uint64_t>(N), ldb);
            }
            if (cs == CUBLAS_STATUS_SUCCESS)
                cs = cublasLtMatrixLayoutCreate(&layA, a_type, static_cast<uint64_t>(K), static_cast<uint64_t>(M), lda);
            if (cs == CUBLAS_STATUS_SUCCESS)
                cs = cublasLtMatrixLayoutCreate(&layY, y_type, static_cast<uint64_t>(N), static_cast<uint64_t>(M), ldy);

            if (cs == CUBLAS_STATUS_SUCCESS) {
                const uint32_t align_a = ptr_align16(A->data);
                const uint32_t align_b = ptr_align16(B->data);
                const uint32_t align_y = ptr_align16(Y->data);
                const AlgoKey key { dev, static_cast<int>(a_type), static_cast<int>(b_type),
                                    static_cast<int>(y_type), align_a, align_b, align_y,
                                    M, N, K, lda, ldb, ldy, ws_sz };
                CachedAlgo cached {};
                bool have_cache = false;
                {
                    std::lock_guard<std::mutex> lk(g_lt_mu);
                    auto it = g_algo_cache.find(key);
                    if (it != g_algo_cache.end()) {
                        cached = it->second;
                        have_cache = true;
                    }
                }
                if (!have_cache) {
                    cublasLtMatmulPreference_t pref = nullptr;
                    cublasLtMatmulHeuristicResult_t heur {};
                    int returned = 0;
                    if (cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS) {
                        if (ws_sz > 0) {
                            cublasLtMatmulPreferenceSetAttribute(
                                pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_sz, sizeof(ws_sz));
                        }
                        /* Column-major mapping: cuBLASLt A=B->data, B=A->data, C=D=Y->data. */
                        cublasLtMatmulPreferenceSetAttribute(
                            pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES, &align_b, sizeof(align_b));
                        cublasLtMatmulPreferenceSetAttribute(
                            pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES, &align_a, sizeof(align_a));
                        cublasLtMatmulPreferenceSetAttribute(
                            pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES, &align_y, sizeof(align_y));
                        cublasLtMatmulPreferenceSetAttribute(
                            pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES, &align_y, sizeof(align_y));
                        if (cublasLtMatmulAlgoGetHeuristic(
                                handle, desc, layB, layA, layY, layY, pref, 1, &heur, &returned) == CUBLAS_STATUS_SUCCESS &&
                            returned > 0) {
                            cached.found = true;
                            cached.algo  = heur.algo;
                        }
                        cublasLtMatmulPreferenceDestroy(pref);
                    }
                    std::lock_guard<std::mutex> lk(g_lt_mu);
                    if (g_algo_cache.size() >= kMaxAlgoCache) g_algo_cache.clear();
                    g_algo_cache[key] = cached;
                }

                if (cached.found) {
                    const float alpha = 1.0f;
                    const float beta  = 0.0f;
                    cs = cublasLtMatmul(
                        handle, desc, &alpha,
                        B->data, layB, A->data, layA,
                        &beta, Y->data, layY, Y->data, layY,
                        &cached.algo, ws, ws_sz, stream);
                } else {
                    cs = CUBLAS_STATUS_NOT_SUPPORTED;
                }

                if (cs != CUBLAS_STATUS_SUCCESS) {
                    bool should_log = false;
                    {
                        std::lock_guard<std::mutex> lk(g_lt_mu);
                        auto it = g_algo_cache.find(key);
                        if (it != g_algo_cache.end() && !it->second.logged_fallback) {
                            it->second.logged_fallback = true;
                            should_log = true;
                        }
                    }
                    if (should_log) {
                        std::fprintf(stderr, "libbw: %s cuBLASLt status=%d for M=%lld N=%lld K=%lld (align=%u/%u/%u) -- falling back to CUDA kernel\n",
                                     op_label, static_cast<int>(cs), (long long)M, (long long)N, (long long)K,
                                     align_a, align_b, align_y);
                    }
                }
            }

            if (layY) cublasLtMatrixLayoutDestroy(layY);
            if (layA) cublasLtMatrixLayoutDestroy(layA);
            if (layB) cublasLtMatrixLayoutDestroy(layB);
            if (desc) cublasLtMatmulDescDestroy(desc);

            if (cs == CUBLAS_STATUS_SUCCESS) {
                g_lt_hits.fetch_add(1, std::memory_order_relaxed);
                return RAD_OK;
            }
            /* Clear any runtime error left by a refused cuBLASLt call before running fallback. */
            (void)cudaGetLastError();
        } else {
            static std::atomic<bool> logged_no_handle{false};
            if (!logged_no_handle.exchange(true, std::memory_order_relaxed)) {
                std::fprintf(stderr, "libbw: %s cublasLtCreate failed on dev %d -- falling back to CUDA kernel\n",
                             op_label, dev);
            }
        }
    }

    g_fallback_hits.fetch_add(1, std::memory_order_relaxed);
    dim3 block(16, 16);
    dim3 grid(static_cast<unsigned>((N + 15) / 16), static_cast<unsigned>((M + 15) / 16));
    bw_gemm_nt_fallback_kernel<<<grid, block, 0, stream>>>(
        A->data, bw::make_view(A), B->data, bw::make_view(B), Y->data, bw::make_view(Y), M, N, K);
    return bw::check_cuda(cudaGetLastError());
}

}  /* namespace */

extern "C" int bw_rad_gemm_init(const RadParam*, int, int, int, void** state) {
    if (state) *state = nullptr;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return RAD_OK;
    }
    (void)ensure_lt_handle(dev);
    return RAD_OK;
}

extern "C" void bw_rad_gemm_fini(void*) {
    /* Process-global cuBLASLt handles live until process teardown; per-op state is nullptr. */
}

extern "C" int64_t bw_rad_gemm_scratch(const RadArgs*) {
    return static_cast<int64_t>(kLtWorkspaceBytes);
}

extern "C" uint64_t bw_gemm_lt_hits(void)       { return g_lt_hits.load(std::memory_order_relaxed); }
extern "C" uint64_t bw_gemm_fallback_hits(void) { return g_fallback_hits.load(std::memory_order_relaxed); }

extern "C" void* bw_shared_lt_handle(int dev, int allow_create) {
    return static_cast<void*>(get_lt_handle_locked(dev, allow_create != 0));
}

extern "C" void bw_mla_lt_cache_clear(void);

extern "C" void bw_gemm_shutdown(void) {
    bw_mla_lt_cache_clear();
    int prev = -1;
    const bool have_prev = (cudaGetDevice(&prev) == cudaSuccess);
    if (!have_prev) (void)cudaGetLastError();
    std::lock_guard<std::mutex> lk(g_lt_mu);
    for (int i = 0; i < kMaxDevices; ++i) {
        if (!g_lt[i].handle && !g_lt[i].eager_ws.ptr && g_lt[i].stream_ws.empty()) continue;
        if (cudaSetDevice(i) == cudaSuccess) {
            if (g_lt[i].eager_ws.ptr) cudaFree(g_lt[i].eager_ws.ptr);
            for (auto& kv : g_lt[i].stream_ws) {
                if (kv.second.ptr) cudaFree(kv.second.ptr);
            }
            if (g_lt[i].handle) cublasLtDestroy(g_lt[i].handle);
        } else {
            (void)cudaGetLastError();
        }
        g_lt[i].eager_ws = StreamWs{};
        g_lt[i].stream_ws.clear();
        g_lt[i].handle = nullptr;
    }
    g_algo_cache.clear();
    if (have_prev && prev >= 0) (void)cudaSetDevice(prev);
    (void)cudaGetLastError();
}

extern "C" int bw_rad_gemm_nt(const RadArgs* a, RadStream s) {
    const RadTensor* ta = rad_arg_in(a, 0);
    const RadTensor* tb = rad_arg_in(a, 1);
    const RadTensor* ty = rad_arg_in(a, 2);
    if (!ta || !tb || !ty) return RAD_E_INVAL;
    const int64_t K = rad_args_geti_or(a, "K", rad_tensor_lastdim(ta));
    const int64_t N = rad_args_geti_or(a, "N", rad_tensor_lastdim(ty));
    const int64_t M = bw::tensor_rows_for(ty, N);
    if (M <= 0 || N <= 0 || K <= 0 ||
        rad_tensor_numel(ta) < M * K || rad_tensor_numel(tb) < N * K)
        return RAD_E_SHAPE;
    return bw_run_gemm_nt(a, ta, tb, ty, M, N, K, s, "bw_gemm_nt");
}

extern "C" int bw_rad_logits_gemm(const RadArgs* a, RadStream s) {
    const RadTensor* tx  = rad_arg_in(a, 0);
    const RadTensor* tlm = rad_arg_in(a, 1);
    const RadTensor* tlg = rad_arg_in(a, 2);
    if (!tx || !tlm || !tlg) return RAD_E_INVAL;
    const int64_t ne = rad_args_geti_or(a, "n_embd", rad_tensor_lastdim(tx));
    const int64_t nv = rad_args_geti_or(a, "n_vocab", rad_tensor_lastdim(tlg));
    const int64_t M  = bw::tensor_rows_for(tlg, nv);
    if (M <= 0 || nv <= 0 || ne <= 0 ||
        rad_tensor_numel(tx) < M * ne || rad_tensor_numel(tlm) < nv * ne)
        return RAD_E_SHAPE;
    return bw_run_gemm_nt(a, tx, tlm, tlg, M, nv, ne, s, "bw_logits_gemm");
}

namespace {

__device__ __forceinline__ float bw_gelu_exact(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.70710678118654752440f));
}

__device__ __forceinline__ float bw_gelu_tanh(float x) {
    constexpr float kS = 0.79788456080286535588f;
    return 0.5f * x * (1.0f + tanhf(kS * (x + 0.044715f * x * x * x)));
}

__device__ __forceinline__ float bw_round_dt(uint32_t dt, float v) {
    if (dt == RAD_BF16) return bw::bf16_to_f32(bw::f32_to_bf16(v));
    if (dt == RAD_F16)  return bw::f16_to_f32(bw::f32_to_f16(v));
    return v;
}

__global__ void bw_gemm_bias_epilogue_f32_kernel(const float* __restrict__ tmp,
                                                 const float* __restrict__ res_snap,
                                                 void* Y, bw::TensorView yv,
                                                 const void* bias, bw::TensorView bsv,
                                                 const void* res, bw::TensorView rv,
                                                 int act, int64_t m0, int64_t mc, int64_t N) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= mc * N) return;
    const int64_t lm = idx / N;
    const int64_t n  = idx % N;
    const int64_t m  = m0 + lm;
    /* Exact single-rounding parity with ref_gemm.cpp:53-55: FP32 (acc + bias), then narrow once. */
    float v = tmp[idx];
    if (bias) v += bw::ld_dt(bsv.dtype, bias, bw::offlin(bsv, n));
    v = bw_round_dt(yv.dtype, v);
    if (act == 1)      v = bw_round_dt(yv.dtype, bw_gelu_exact(v));
    else if (act == 2) v = bw_round_dt(yv.dtype, bw_gelu_tanh(v));
    if (res_snap) {
        v = v + res_snap[m * N + n];
    } else if (res) {
        const int64_t ro = bw::rowoff(rv, m, N) + n * bw::laststride(rv);
        v = v + bw::ld_dt(rv.dtype, res, ro);
    }
    const int64_t yo = bw::rowoff(yv, m, N) + n * bw::laststride(yv);
    bw::st_dt(yv.dtype, Y, yo, v);
}

__global__ void bw_snapshot_res_f32_kernel(const void* res, bw::TensorView rv,
                                           float* __restrict__ dst, int64_t M, int64_t N) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= M * N) return;
    const int64_t m = idx / N;
    const int64_t n = idx % N;
    dst[idx] = bw::ld_dt(rv.dtype, res, bw::rowoff(rv, m, N) + n * bw::laststride(rv));
}

/* Fallback GEMM+bias+act+res kernel when scratch is unavailable or shifted partial overlap exceeds scratch. */
__global__ void bw_gemm_nt_bias_fallback_kernel(const void* A, bw::TensorView av,
                                                const void* B, bw::TensorView bv,
                                                const void* bias, bw::TensorView bsv,
                                                const void* res, bw::TensorView rv,
                                                void* Y, bw::TensorView yv,
                                                int act, int64_t M, int64_t N, int64_t K) {
    const int64_t widx = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (widx >= M * N) return;
    const int64_t m = widx / N;
    const int64_t n = widx % N;
    const int64_t ab = bw::rowoff(av, m, K), as = bw::laststride(av);
    const int64_t bb = bw::rowoff(bv, n, K), bs = bw::laststride(bv);
    float acc = 0.0f;
    for (int64_t k = lane; k < K; k += 32) {
        acc = fmaf(bw::ld_dt(av.dtype, A, ab + k * as),
                   bw::ld_dt(bv.dtype, B, bb + k * bs), acc);
    }
    acc = bw::warp_sum_f32(acc);
    if (lane == 0) {
        if (bias) acc += bw::ld_dt(bsv.dtype, bias, bw::offlin(bsv, n));
        acc = bw_round_dt(yv.dtype, acc);
        if (act == 1)      acc = bw_round_dt(yv.dtype, bw_gelu_exact(acc));
        else if (act == 2) acc = bw_round_dt(yv.dtype, bw_gelu_tanh(acc));
        if (res) {
            const int64_t ro = bw::rowoff(rv, m, N) + n * bw::laststride(rv);
            acc = acc + bw::ld_dt(rv.dtype, res, ro);
        }
        const int64_t yo = bw::rowoff(yv, m, N) + n * bw::laststride(yv);
        bw::st_dt(yv.dtype, Y, yo, acc);
    }
}

bool bw_exact_same_layout(const RadTensor* a, const RadTensor* b, int64_t N) {
    if (!a || !b || a->data != b->data || a->dtype != b->dtype) return false;
    int64_t ra = 0, rb = 0;
    if (!bw::is_uniform_2d(a, N, &ra) || !bw::is_uniform_2d(b, N, &rb)) return false;
    return ra == rb && bw::laststride(bw::make_view(a)) == bw::laststride(bw::make_view(b));
}

/* Warp-parallel BF16 x F32 -> F32 GEMM for small-N router/index projections. */
__global__ void bw_gemm_nt_f32_warp_kernel(const void* A, bw::TensorView av,
                                           const void* B, bw::TensorView bv,
                                           float* Y, bw::TensorView yv,
                                           int64_t M, int64_t N, int64_t K) {
    const int64_t widx = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (widx >= M * N) return;
    const int64_t m = widx / N;
    const int64_t n = widx % N;
    const int64_t ab = bw::rowoff(av, m, K), as = bw::laststride(av);
    const int64_t bb = bw::rowoff(bv, n, K), bs = bw::laststride(bv);
    float acc = 0.0f;
    for (int64_t k = lane; k < K; k += 32) {
        acc = fmaf(bw::ld_dt(av.dtype, A, ab + k * as),
                   bw::ld_dt(bv.dtype, B, bb + k * bs), acc);
    }
    acc = bw::warp_sum_f32(acc);
    if (lane == 0) {
        Y[bw::rowoff(yv, m, N) + n * bw::laststride(yv)] = acc;
    }
}

bool bw_spans_overlap(const RadTensor* a, const RadTensor* b) {
    auto span = [](const RadTensor* t, uintptr_t* lo, uintptr_t* hi) {
        int64_t last = 0;
        for (uint32_t i = 0; i < t->rank; ++i) {
            if (t->shape[i] > 0) last += (t->shape[i] - 1) * t->stride[i];
        }
        const int64_t eb = (rad_dtype_bits(t->dtype) + 7) / 8;
        *lo = reinterpret_cast<uintptr_t>(t->data);
        *hi = *lo + static_cast<uintptr_t>((last + 1) * eb);
    };
    uintptr_t alo, ahi, blo, bhi;
    span(a, &alo, &ahi);
    span(b, &blo, &bhi);
    return alo < bhi && blo < ahi;
}

}  /* namespace */

extern "C" int bw_rad_gemm_nt_bias(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 5) return RAD_E_INVAL;
    const RadTensor* ta   = rad_arg_in(a, 0);
    const RadTensor* tb   = rad_arg_in(a, 1);
    const RadTensor* bias = rad_arg_in(a, 2);
    const RadTensor* res  = rad_arg_in(a, 3);
    const RadTensor* ty   = rad_arg_in(a, 4);
    if (!ta || !tb || !ty) return RAD_E_INVAL;
    if (!bw::is_float_dt(ta->dtype) || !bw::is_float_dt(tb->dtype) || !bw::is_float_dt(ty->dtype))
        return RAD_E_DTYPE;
    if (bias && !bw::is_float_dt(bias->dtype)) return RAD_E_DTYPE;
    if (res && !bw::is_float_dt(res->dtype)) return RAD_E_DTYPE;

    const char* act_s = rad_args_gets_or(a, "act", "none");
    int act = 0;
    if (std::strcmp(act_s, "none") == 0)           act = 0;
    else if (std::strcmp(act_s, "gelu") == 0)      act = 1;
    else if (std::strcmp(act_s, "gelu_tanh") == 0) act = 2;
    else return RAD_E_INVAL;

    const int64_t K = rad_args_geti_or(a, "K", tb->rank >= 2 ? tb->shape[tb->rank - 1] : 0);
    const int64_t N = rad_args_geti_or(a, "N", tb->rank >= 2 ? tb->shape[tb->rank - 2] : 0);
    const int64_t M = bw::tensor_rows_for(ty, N);
    if (M <= 0 || N <= 0 || K <= 0 ||
        rad_tensor_numel(ta) < M * K || rad_tensor_numel(tb) < N * K)
        return RAD_E_SHAPE;
    if (bias && rad_tensor_numel(bias) < N) return RAD_E_SHAPE;
    if (res && rad_tensor_numel(res) < M * N) return RAD_E_SHAPE;

    const bool overlaps  = res && bw_spans_overlap(res, ty);
    const bool same_lay  = overlaps && bw_exact_same_layout(res, ty, N);
    const bool shifted   = overlaps && !same_lay;

    /* Pure GEMM with no bias/act/res -> direct cuBLASLt. */
    if (!bias && act == 0 && !res) {
        return bw_run_gemm_nt(a, ta, tb, ty, M, N, K, s, "bw_gemm_nt_bias");
    }

    /* Route ALL bias/act/res cases (including ViT in-place res == Y!) through cuBLASLt into an
     * FP32 scratch tile buffer so: (1) acc + bias is rounded ONCE in FP32 matching ref_gemm.cpp,
     * (2) res == Y stays 100% on Blackwell Tensor Cores, and (3) shifted partial overlaps snapshot
     * res cleanly before any write to Y (zero cross-block data race). */
    int64_t a_rs = 0;
    const bool uniform_a = bw::is_uniform_2d(ta, K, &a_rs);
    cudaStream_t cs = bw::to_cuda_stream(s);
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void)cudaGetLastError(); dev = 0; }
    void* ws_ptr = nullptr;
    size_t ws_sz = 0;
    get_stream_workspace(dev, cs, a, &ws_ptr, &ws_sz);
    const int64_t lt_ws  = static_cast<int64_t>(kLtMinWsBytes);
    const int64_t tmp_b  = (ws_ptr && static_cast<int64_t>(ws_sz) > lt_ws)
                         ? ((static_cast<int64_t>(ws_sz) - lt_ws) & ~static_cast<int64_t>(255)) : 0;
    const int64_t tmp_f  = tmp_b / static_cast<int64_t>(sizeof(float));
    const int64_t a_eb   = (rad_dtype_bits(ta->dtype) + 7) / 8;

    if (uniform_a && tmp_f >= N && (!shifted || tmp_f >= M * N + N)) {
        float* base_tmp = reinterpret_cast<float*>(static_cast<uint8_t*>(ws_ptr) + lt_ws);
        float* snap_ptr = nullptr;
        float* tmp_ptr  = base_tmp;
        int64_t avail_tmp_f = tmp_f;
        if (shifted) {
            snap_ptr    = base_tmp;
            tmp_ptr     = base_tmp + M * N;
            avail_tmp_f = tmp_f - M * N;
            bw::drain_stale_error("bw_gemm_nt_bias");
            const unsigned sg = static_cast<unsigned>((M * N + 255) / 256);
            bw_snapshot_res_f32_kernel<<<sg, 256, 0, cs>>>(res->data, bw::make_view(res), snap_ptr, M, N);
            const int rcs = bw::check_cuda(cudaGetLastError());
            if (rcs != RAD_OK) return rcs;
        }
        const int64_t m_chunk = std::min<int64_t>(M, avail_tmp_f / N);
        RadArgs sub_a = *a;
        sub_a.scratch       = ws_ptr;
        sub_a.scratch_bytes = lt_ws;
        for (int64_t m0 = 0; m0 < M; m0 += m_chunk) {
            const int64_t mc = std::min<int64_t>(m_chunk, M - m0);
            RadTensor ta_sub {};
            ta_sub.data      = static_cast<uint8_t*>(ta->data) + m0 * a_rs * a_eb;
            ta_sub.dtype     = ta->dtype;
            ta_sub.rank      = 2;
            ta_sub.shape[0]  = mc;  ta_sub.shape[1]  = K;
            ta_sub.stride[0] = a_rs; ta_sub.stride[1] = 1;

            RadTensor t_tmp {};
            t_tmp.data      = tmp_ptr;
            t_tmp.dtype     = RAD_F32;
            t_tmp.rank      = 2;
            t_tmp.shape[0]  = mc; t_tmp.shape[1]  = N;
            t_tmp.stride[0] = N;  t_tmp.stride[1] = 1;

            const int rc = bw_run_gemm_nt(&sub_a, &ta_sub, tb, &t_tmp, mc, N, K, s, "bw_gemm_nt_bias");
            if (rc != RAD_OK) return rc;
            const unsigned eg = static_cast<unsigned>((mc * N + 255) / 256);
            bw_gemm_bias_epilogue_f32_kernel<<<eg, 256, 0, cs>>>(
                tmp_ptr, snap_ptr, ty->data, bw::make_view(ty),
                bias ? bias->data : nullptr, bw::make_view(bias),
                res ? res->data : nullptr, bw::make_view(res),
                act, m0, mc, N);
            const int rce = bw::check_cuda(cudaGetLastError());
            if (rce != RAD_OK) return rce;
        }
        return RAD_OK;
    }

    if (shifted) return RAD_E_UNSUPPORTED;
    bw::drain_stale_error("bw_gemm_nt_bias");
    constexpr int kThreads = 256;
    const int64_t warps = M * N;
    const unsigned grid = static_cast<unsigned>((warps * 32 + kThreads - 1) / kThreads);
    bw_gemm_nt_bias_fallback_kernel<<<grid, kThreads, 0, bw::to_cuda_stream(s)>>>(
        ta->data, bw::make_view(ta), tb->data, bw::make_view(tb),
        bias ? bias->data : nullptr, bw::make_view(bias),
        res ? res->data : nullptr, bw::make_view(res), ty->data, bw::make_view(ty),
        act, M, N, K);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_gemm_nt_f32(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 3) return RAD_E_INVAL;
    const RadTensor* tx = rad_arg_in(a, 0);
    const RadTensor* tw = rad_arg_in(a, 1);
    const RadTensor* ty = rad_arg_in(a, 2);
    if (!tx || !tw || !ty) return RAD_E_INVAL;
    const int64_t N = rad_args_geti_or(a, "N", 0);
    const int64_t K = rad_args_geti_or(a, "K", 0);
    if (N < 1 || K < 1 || tx->rank != 2 || tw->rank != 2 || ty->rank != 2 ||
        tx->shape[0] < 1 || tx->shape[1] != K || tw->shape[0] != N || tw->shape[1] != K ||
        ty->shape[0] != tx->shape[0] || ty->shape[1] != N)
        return RAD_E_SHAPE;
    const char* wd = rad_args_gets_or(a, "w_dtype", "f32");
    uint32_t wdt = RAD_F32;
    if (std::strcmp(wd, "bf16") == 0)     wdt = RAD_BF16;
    else if (std::strcmp(wd, "f32") != 0) return RAD_E_DTYPE;
    if (tx->dtype != RAD_BF16 || tw->dtype != wdt || ty->dtype != RAD_F32) return RAD_E_DTYPE;

    const int64_t M = tx->shape[0];
    if (wdt == RAD_BF16) {
        return bw_run_gemm_nt(a, tx, tw, ty, M, N, K, s, "bw_gemm_nt_f32");
    }
    bw::drain_stale_error("bw_gemm_nt_f32");
    constexpr int kThreads = 256;
    const int64_t warps = M * N;
    const unsigned grid = static_cast<unsigned>((warps * 32 + kThreads - 1) / kThreads);
    bw_gemm_nt_f32_warp_kernel<<<grid, kThreads, 0, bw::to_cuda_stream(s)>>>(
        tx->data, bw::make_view(tx), tw->data, bw::make_view(tw),
        static_cast<float*>(ty->data), bw::make_view(ty), M, N, K);
    return bw::check_cuda(cudaGetLastError());
}
