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
    std::unordered_map<uintptr_t, StreamWs> stream_ws;
};

std::mutex g_lt_mu;
LtDevice   g_lt[kMaxDevices];
std::unordered_map<AlgoKey, CachedAlgo, AlgoKeyHash> g_algo_cache;

std::atomic<uint64_t> g_lt_hits{0};
std::atomic<uint64_t> g_fallback_hits{0};

cublasLtHandle_t ensure_lt_handle(int dev) {
    if (dev < 0 || dev >= kMaxDevices) return nullptr;
    std::lock_guard<std::mutex> lk(g_lt_mu);
    LtDevice& d = g_lt[dev];
    if (!d.handle) {
        if (cublasLtCreate(&d.handle) != CUBLAS_STATUS_SUCCESS) {
            d.handle = nullptr;
        }
    }
    return d.handle;
}

/* Obtain a stream-isolated workspace: prefer RadArgs::scratch (per-lane arena from Ctx),
 * otherwise look up or allocate a per-(device, stream) workspace for cold callers. */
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
    if (d.stream_ws.size() >= kMaxStreamWsPerDev) return;  /* zero-workspace cuBLASLt fallback */
    size_t req = kLtWorkspaceBytes;
    size_t freeb = 0, totalb = 0;
    if (cudaMemGetInfo(&freeb, &totalb) == cudaSuccess) {
        if (freeb < 512u * 1024u * 1024u) req = kLtMinWsBytes;
    } else {
        (void)cudaGetLastError();
    }
    void* p = nullptr;
    if (cudaMalloc(&p, req) == cudaSuccess && p) {
        d.stream_ws[skey] = StreamWs{ p, req };
        *out_ws = p;
        *out_sz = req;
    } else {
        (void)cudaGetLastError();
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
        cublasLtHandle_t handle = ensure_lt_handle(dev);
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

extern "C" int64_t bw_rad_gemm_scratch(const RadArgs*) {
    return static_cast<int64_t>(kLtWorkspaceBytes);
}

extern "C" uint64_t bw_gemm_lt_hits(void)       { return g_lt_hits.load(std::memory_order_relaxed); }
extern "C" uint64_t bw_gemm_fallback_hits(void) { return g_fallback_hits.load(std::memory_order_relaxed); }

extern "C" void bw_gemm_shutdown(void) {
    int prev = -1;
    const bool have_prev = (cudaGetDevice(&prev) == cudaSuccess);
    if (!have_prev) (void)cudaGetLastError();
    std::lock_guard<std::mutex> lk(g_lt_mu);
    for (int i = 0; i < kMaxDevices; ++i) {
        if (!g_lt[i].handle && g_lt[i].stream_ws.empty()) continue;
        if (cudaSetDevice(i) == cudaSuccess) {
            for (auto& kv : g_lt[i].stream_ws) {
                if (kv.second.ptr) cudaFree(kv.second.ptr);
            }
            if (g_lt[i].handle) cublasLtDestroy(g_lt[i].handle);
        } else {
            (void)cudaGetLastError();
        }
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
