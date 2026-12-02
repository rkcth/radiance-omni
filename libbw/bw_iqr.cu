/* bw_iqr.cu -- 4-bit fragment-order dequantization (`dequant_w4`) for NVIDIA Blackwell sm_120.
 *
 * Implements exact fragment-order [t][kb][lh][r][s] W4 -> BF16/F16/F32 dequantization
 * matching libref/ref_quant.cpp bit-for-bit.
 *
 * Note: IQR-trellis quantized GEMM (`gemm_nt_q` + `RadKernelInfo::layout`/`relayout`/`unrelayout`
 * + `quant_act_i8g` / `had_quant_act_i8g`) is planned for Phase 2 once the weight relayout hooks
 * and tiled `__dp4a`/tensor-core kernels are ported and verified against `libref`.
 */
#include "bw_common.cuh"
#include "bw_iqr.h"

namespace {

__device__ __constant__ int kW4Koff[8] = { 0, 8, 1, 9, 2, 10, 3, 11 };

__global__ void bw_dequant_w4_kernel(const uint32_t* Wq, const uint32_t* Ws,
                                     void* Y, bw::TensorView yv,
                                     int64_t N, int64_t K, int64_t group, int twos) {
    const int64_t total_words = (N * K) / 8;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_words) return;

    const int64_t nkb = K / 64;
    const int64_t ng  = K / group;

    const int s  = static_cast<int>(idx & 3);
    const int r  = static_cast<int>((idx >> 2) & 15);
    const int lh = static_cast<int>((idx >> 6) & 1);
    const int kb = static_cast<int>((idx >> 7) % nkb);
    const int t  = static_cast<int>((idx >> 7) / nkb);

    const int64_t row_n = static_cast<int64_t>(t) * 16 + r;
    const uint32_t w = Wq[idx];
    const int64_t kbase = static_cast<int64_t>(kb) * 64 + static_cast<int64_t>(s) * 16 + 4 * lh;
    const uint32_t sz = Ws[(static_cast<int64_t>(t) * ng + kbase / group) * 16 + r];
    const float sc   = bw::f16_to_f32(static_cast<uint16_t>(sz & 0xFFFFu));
    const float nz   = bw::f16_to_f32(static_cast<uint16_t>(sz >> 16));
    const float zero = -nz - 1024.0f;

    const int64_t yb = bw::rowoff(yv, row_n, K);
    const int64_t ys = bw::laststride(yv);
    for (int i = 0; i < 8; ++i) {
        const int nib = static_cast<int>((w >> (4 * i)) & 0xFu);
        const float q = twos ? static_cast<float>((nib ^ 8) - 8) : static_cast<float>(nib);
        const int64_t k = kbase + kW4Koff[i];
        bw::st_dt(yv.dtype, Y, yb + k * ys, (q - (twos ? 0.0f : zero)) * sc);
    }
}

}  /* namespace */

extern "C" int bw_rad_dequant_w4(const RadArgs* a, RadStream s) {
    const RadTensor* wq = rad_arg_in(a, 0);
    const RadTensor* ws = rad_arg_in(a, 1);
    const RadTensor* y  = rad_arg_in(a, 2);
    if (!wq || !ws || !y) return RAD_E_INVAL;
    const int64_t N     = rad_args_geti_or(a, "N", y->rank >= 2 ? y->shape[0] : 0);
    const int64_t K     = rad_args_geti_or(a, "K", y->rank >= 2 ? y->shape[1] : 0);
    const int64_t group = rad_args_geti_or(a, "group", 128);
    const int     twos  = static_cast<int>(rad_args_geti_or(a, "twos", 1));
    if (N <= 0 || K <= 0 || (N % 16) != 0 || (K % 64) != 0 || group < 1 || (K % group) != 0)
        return RAD_E_SHAPE;
    if (rad_tensor_numel(y) < N * K) return RAD_E_SHAPE;

    bw::drain_stale_error("bw_dequant_w4");
    const int64_t total_words = (N * K) / 8;
    const unsigned grid = static_cast<unsigned>((total_words + 255) / 256);
    bw_dequant_w4_kernel<<<grid, 256, 0, bw::to_cuda_stream(s)>>>(
        static_cast<const uint32_t*>(wq->data),
        static_cast<const uint32_t*>(ws->data),
        y->data, bw::make_view(y), N, K, group, twos);
    return bw::check_cuda(cudaGetLastError());
}
