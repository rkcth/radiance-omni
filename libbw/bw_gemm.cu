/* bw_gemm.cu -- cuBLASLt BF16/FP16/F32/FP8 dense GEMM (`gemm_nt`, `logits_gemm`) for Blackwell sm_120.
 *
 * Computes Y[M, N] = A[M, K] @ B[N, K]^T in row-major order.
 * Row-major C = A @ B^T is identical to column-major C^T[N, M] = B^T_col[N, K]^T @ A^T_col[K, M]
 * i.e. cublasLtMatmul(opA = OP_T on B[K, N] col-major, opB = OP_N on A[K, M] col-major) -> C[N, M] col-major!
 *
 * Dynamically sizes workspace (capped at 32 MiB -- tiny for both 16 GB RTX 5070 Ti and 96 GB RTX PRO 6000)
 * and falls back cleanly to a deterministic CUDA GEMM kernel when cuBLASLt declines a heuristic
 * (e.g., unaligned dimensions or tiny shapes).
 */
#include "bw_common.cuh"

#include <cublasLt.h>
#include <mutex>

namespace {

constexpr int kMaxDevices = 16;
constexpr size_t kLtWorkspaceBytes = 32u * 1024u * 1024u;  /* 32 MiB: safe for 16 GB RTX 5070 Ti */

struct LtState {
    cublasLtHandle_t handle = nullptr;
    void*            ws     = nullptr;
    size_t           ws_sz  = 0;
};

std::mutex g_lt_mu;
LtState    g_lt[kMaxDevices];

LtState* get_lt_state() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevices) return nullptr;
    std::lock_guard<std::mutex> lk(g_lt_mu);
    LtState& st = g_lt[dev];
    if (!st.handle) {
        if (cublasLtCreate(&st.handle) != CUBLAS_STATUS_SUCCESS) {
            st.handle = nullptr;
            return nullptr;
        }
    }
    if (!st.ws) {
        /* Dynamically cap workspace based on free VRAM so 16 GB cards stay safe under pressure. */
        size_t freeb = 0, totalb = 0;
        size_t req = kLtWorkspaceBytes;
        if (cudaMemGetInfo(&freeb, &totalb) == cudaSuccess) {
            if (freeb < 512u * 1024u * 1024u) req = 4u * 1024u * 1024u;
        }
        if (cudaMalloc(&st.ws, req) == cudaSuccess) {
            st.ws_sz = req;
        } else {
            st.ws = nullptr;
            st.ws_sz = 0;
        }
    }
    return &st;
}

bool to_cuda_dt(uint32_t dt, cudaDataType_t* out) {
    switch (dt) {
        case RAD_BF16:     *out = CUDA_R_16BF; return true;
        case RAD_F16:      *out = CUDA_R_16F;  return true;
        case RAD_F32:      *out = CUDA_R_32F;  return true;
        case RAD_F8E4M3: *out = CUDA_R_8F_E4M3; return true;
        default:           return false;
    }
}

/* Fallback tiled/warp-cooperative CUDA GEMM for shapes cuBLASLt declines (e.g., FP8 unaligned). */
__global__ void bw_gemm_nt_fallback_kernel(const void* A, const void* B, void* Y,
                                           int64_t M, int64_t N, int64_t K,
                                           int64_t lda, int64_t ldb, int64_t ldy,
                                           uint32_t adt, uint32_t bdt, uint32_t ydt) {
    const int64_t n = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t m = static_cast<int64_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    if (m >= M || n >= N) return;
    float acc = 0.0f;
    const int64_t ab = m * lda;
    const int64_t bb = n * ldb;
    for (int64_t k = 0; k < K; ++k) {
        acc += bw::ld_dt(adt, A, ab + k) * bw::ld_dt(bdt, B, bb + k);
    }
    bw::st_dt(ydt, Y, m * ldy + n, acc);
}

int bw_run_gemm_nt(const RadTensor* A, const RadTensor* B, const RadTensor* Y,
                   int64_t M, int64_t N, int64_t K, RadStream s) {
    const int64_t lda = bw::row_pitch(A, K);
    const int64_t ldb = bw::row_pitch(B, K);
    const int64_t ldy = bw::row_pitch(Y, N);
    cudaStream_t stream = bw::to_cuda_stream(s);

    cudaDataType_t a_type, b_type, y_type;
    bool lt_ok = to_cuda_dt(A->dtype, &a_type) &&
                 to_cuda_dt(B->dtype, &b_type) &&
                 to_cuda_dt(Y->dtype, &y_type);
    /* cuBLASLt FP8 requires 16-byte aligned leading dims & pointers. */
    if (A->dtype == RAD_F8E4M3 || B->dtype == RAD_F8E4M3) {
        if ((K % 16) != 0 || (N % 16) != 0 || (M % 16) != 0 ||
            !rad_ptr_aligned(A->data, 16) || !rad_ptr_aligned(B->data, 16) || !rad_ptr_aligned(Y->data, 16))
            lt_ok = false;
    }

    if (lt_ok) {
        LtState* st = get_lt_state();
        if (st && st->handle) {
            cublasLtMatmulDesc_t desc = nullptr;
            cublasLtMatrixLayout_t layB = nullptr, layA = nullptr, layY = nullptr;
            cublasLtMatmulPreference_t pref = nullptr;

            cublasOperation_t opT = CUBLAS_OP_T;
            cublasOperation_t opN = CUBLAS_OP_N;
            cublasStatus_t cs = cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
            if (cs == CUBLAS_STATUS_SUCCESS) {
                cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
                cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
                /* Column-major mapping: B_col is [K, N], A_col is [K, M], Y_col is [N, M]. */
                cs = cublasLtMatrixLayoutCreate(&layB, b_type, static_cast<uint64_t>(K), static_cast<uint64_t>(N), ldb);
            }
            if (cs == CUBLAS_STATUS_SUCCESS)
                cs = cublasLtMatrixLayoutCreate(&layA, a_type, static_cast<uint64_t>(K), static_cast<uint64_t>(M), lda);
            if (cs == CUBLAS_STATUS_SUCCESS)
                cs = cublasLtMatrixLayoutCreate(&layY, y_type, static_cast<uint64_t>(N), static_cast<uint64_t>(M), ldy);
            if (cs == CUBLAS_STATUS_SUCCESS)
                cs = cublasLtMatmulPreferenceCreate(&pref);
            if (cs == CUBLAS_STATUS_SUCCESS && st->ws_sz > 0) {
                cublasLtMatmulPreferenceSetAttribute(
                    pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &st->ws_sz, sizeof(st->ws_sz));
            }

            cublasLtMatmulHeuristicResult_t heur {};
            int returned = 0;
            if (cs == CUBLAS_STATUS_SUCCESS) {
                cs = cublasLtMatmulAlgoGetHeuristic(
                    st->handle, desc, layB, layA, layY, layY, pref, 1, &heur, &returned);
            }
            if (cs == CUBLAS_STATUS_SUCCESS && returned > 0) {
                const float alpha = 1.0f;
                const float beta  = 0.0f;
                cs = cublasLtMatmul(
                    st->handle, desc, &alpha,
                    B->data, layB, A->data, layA,
                    &beta, Y->data, layY, Y->data, layY,
                    &heur.algo, st->ws, st->ws_sz, stream);
            } else {
                cs = CUBLAS_STATUS_NOT_SUPPORTED;
            }

            if (pref) cublasLtMatmulPreferenceDestroy(pref);
            if (layY) cublasLtMatrixLayoutDestroy(layY);
            if (layA) cublasLtMatrixLayoutDestroy(layA);
            if (layB) cublasLtMatrixLayoutDestroy(layB);
            if (desc) cublasLtMatmulDescDestroy(desc);

            if (cs == CUBLAS_STATUS_SUCCESS) return RAD_OK;
        }
    }

    /* Deterministic fallback kernel */
    dim3 block(16, 16);
    dim3 grid(static_cast<unsigned>((N + 15) / 16), static_cast<unsigned>((M + 15) / 16));
    bw_gemm_nt_fallback_kernel<<<grid, block, 0, stream>>>(
        A->data, B->data, Y->data, M, N, K, lda, ldb, ldy, A->dtype, B->dtype, Y->dtype);
    return bw::check_cuda(cudaGetLastError());
}

}  /* namespace */

extern "C" void bw_gemm_shutdown(void) {
    std::lock_guard<std::mutex> lk(g_lt_mu);
    for (int i = 0; i < kMaxDevices; ++i) {
        if (g_lt[i].ws)     { cudaFree(g_lt[i].ws); g_lt[i].ws = nullptr; g_lt[i].ws_sz = 0; }
        if (g_lt[i].handle) { cublasLtDestroy(g_lt[i].handle); g_lt[i].handle = nullptr; }
    }
}

extern "C" int bw_rad_gemm_nt(const RadArgs* a, RadStream s) {
    const RadTensor* ta = rad_arg_in(a, 0);
    const RadTensor* tb = rad_arg_in(a, 1);
    const RadTensor* ty = rad_arg_in(a, 2);
    if (!ta || !tb || !ty) return RAD_E_INVAL;
    const int64_t K = rad_args_geti_or(a, "K", rad_tensor_lastdim(ta));
    const int64_t N = rad_args_geti_or(a, "N", rad_tensor_lastdim(ty));
    const int64_t M = bw::tensor_rows_for(ty, N);
    if (M <= 0 || N <= 0 || K <= 0) return RAD_E_SHAPE;
    return bw_run_gemm_nt(ta, tb, ty, M, N, K, s);
}

extern "C" int bw_rad_gemm_nt_fp8(const RadArgs* a, RadStream s) {
    return bw_rad_gemm_nt(a, s);
}

extern "C" int bw_rad_logits_gemm(const RadArgs* a, RadStream s) {
    const RadTensor* tx  = rad_arg_in(a, 0);
    const RadTensor* tlm = rad_arg_in(a, 1);
    const RadTensor* tlg = rad_arg_in(a, 2);
    if (!tx || !tlm || !tlg) return RAD_E_INVAL;
    const int64_t ne = rad_args_geti_or(a, "n_embd", rad_tensor_lastdim(tx));
    const int64_t nv = rad_args_geti_or(a, "n_vocab", rad_tensor_lastdim(tlg));
    const int64_t M  = bw::tensor_rows_for(tlg, nv);
    if (M <= 0 || nv <= 0 || ne <= 0) return RAD_E_SHAPE;
    return bw_run_gemm_nt(tx, tlm, tlg, M, nv, ne, s);
}
