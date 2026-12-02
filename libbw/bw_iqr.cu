/* bw_iqr.cu -- 4-bit fragment-order dequantization (`dequant_w4`) and quantized/IQR-trellis
 * GEMM (`gemm_nt_q`) kernels for NVIDIA Blackwell sm_120.
 *
 * Supports:
 *   1. `dequant_w4`: exact fragment-order [t][kb][lh][r][s] W4 -> BF16/F16/F32 dequantization
 *      matching libref/ref_quant.cpp bit-for-bit.
 *   2. `gemm_nt_q`:
 *      - IQR-trellis stored weights (`bw_iqr::is_weight_dtype(B->dtype)`): decodes `kSigned`,
 *        `kZero`, `kTable`, `kGrid`, `kTrellis`, and `kTrellisMad` (IQ4R / IQ6R / IQ8R) on the fly!
 *      - Plain group-scaled int8 weights (`RAD_I8` + per-group `b_scale` + optional `a_scale`).
 */
#include "bw_common.cuh"
#include "bw_iqr.h"

namespace {

__device__ __constant__ int kW4Koff[8] = { 0, 8, 1, 9, 2, 10, 3, 11 };

__global__ void bw_dequant_w4_kernel(const uint32_t* Wq, const uint32_t* Ws, void* Y,
                                     int64_t N, int64_t K, int64_t group, int64_t y_pitch,
                                     uint32_t ydt, int twos) {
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

    for (int i = 0; i < 8; ++i) {
        const int nib = static_cast<int>((w >> (4 * i)) & 0xFu);
        const float q = twos ? static_cast<float>((nib ^ 8) - 8) : static_cast<float>(nib);
        const int64_t k = kbase + kW4Koff[i];
        bw::st_dt(ydt, Y, row_n * y_pitch + k, (q - (twos ? 0.0f : zero)) * sc);
    }
}

/* Decode one IQR-trellis scale for (row n, 128-K block kb). */
__device__ __forceinline__ float bw_iqr_load_scale(const uint8_t* S, const bw_iqr::Form& f,
                                                   int64_t N, int64_t K, int64_t n, int64_t kb) {
    const int64_t nkb = K / 128;
    if (f.scale == bw_iqr::kRowF32) {
        const float r_sc = reinterpret_cast<const float*>(S)[n];
        const float b_sc = reinterpret_cast<const float*>(S + bw_iqr::cf_off(f, N, K))[kb];
        return r_sc * b_sc;
    }
    const int64_t tm = bw_iqr::tile_major(n, kb, nkb);
    if (f.scale == bw_iqr::kBf16) {
        return bw::bf16_to_f32(reinterpret_cast<const uint16_t*>(S)[tm]);
    }
    const float s1 = bw::fp8e4m3_to_f32(S[tm]);
    const float* s2p = reinterpret_cast<const float*>(S + bw_iqr::s2_off(f, N, K));
    const float s2 = (f.scale == bw_iqr::kE4m3Row) ? s2p[n] : s2p[0];
    return bw::bf16_to_f32(bw::f32_to_bf16(s1 * s2));
}

/* Decode 4 consecutive int8 values (cols 4*lane .. 4*lane + 3) of row `r` inside 16x128 unit (rt, kb). */
__device__ __forceinline__ void bw_iqr_decode4(const uint8_t* W, const bw_iqr::Form& f,
                                               int64_t N, int64_t K,
                                               int64_t rt, int64_t kb, int r, int lane,
                                               int8_t out4[4]) {
    const int64_t nkb = K / 128;
    const int64_t ub  = bw_iqr::unit_bytes(f);
    const uint32_t lb = bw_iqr::lane_bits(f);
    const int64_t u_off = (rt * nkb + kb) * ub;
    const uint64_t seg_bit = static_cast<uint64_t>(u_off) * 8ull + static_cast<uint64_t>(lane) * lb;
    const uint8_t* aux = W + bw_iqr::aux_off(f, N, K);

    if (f.kind == bw_iqr::kSigned) {
        const uint32_t sign_bit = 1u << (f.bits - 1);
        for (int e = 0; e < 4; ++e) {
            const uint32_t c = bw_iqr::read_bits(W, seg_bit + static_cast<uint64_t>(4 * r + e) * f.bits, f.bits);
            const int32_t v = static_cast<int32_t>(c ^ sign_bit) - static_cast<int32_t>(sign_bit);
            out4[e] = static_cast<int8_t>(v);
        }
    } else if (f.kind == bw_iqr::kZero) {
        const int64_t n = rt * 16 + r;
        const int32_t z = static_cast<int32_t>(aux[bw_iqr::tile_major(n, kb, nkb)]);
        for (int e = 0; e < 4; ++e) {
            const int32_t c = static_cast<int32_t>(bw_iqr::read_bits(W, seg_bit + static_cast<uint64_t>(4 * r + e) * f.bits, f.bits));
            out4[e] = static_cast<int8_t>(c - z);
        }
    } else if (f.kind == bw_iqr::kTable) {
        const int8_t* tbl = reinterpret_cast<const int8_t*>(aux);
        for (int e = 0; e < 4; ++e) {
            const uint32_t c = bw_iqr::read_bits(W, seg_bit + static_cast<uint64_t>(4 * r + e) * f.bits, f.bits);
            out4[e] = tbl[c];
        }
    } else if (f.kind == bw_iqr::kGrid) {
        const int8_t* tbl = reinterpret_cast<const int8_t*>(aux);
        const int V = 1 << f.lv;
        const int ncodes = 4 >> f.lv;
        for (int ci = 0; ci < ncodes; ++ci) {
            const uint32_t c = bw_iqr::read_bits(W, seg_bit + static_cast<uint64_t>(ncodes * r + ci) * f.bits, f.bits);
            for (int v = 0; v < V; ++v) out4[ci * V + v] = tbl[c * V + v];
        }
    } else if (bw_iqr::is_trellis(f.kind)) {
        const uint32_t run_tiles = (f.lrun >= 4) ? (1u << (f.lrun - 4)) : 1u;
        const int64_t run_base = (rt / run_tiles) * run_tiles;
        const int64_t prev_rt  = (rt == run_base) ? (run_base + run_tiles - 1) : (rt - 1);
        const uint64_t prev_seg = static_cast<uint64_t>((prev_rt * nkb + kb) * ub) * 8ull
                                + static_cast<uint64_t>(lane) * lb;
        const uint32_t st_mask = (1u << f.L) - 1u;
        const uint32_t* mad_ab = reinterpret_cast<const uint32_t*>(aux);
        const int8_t* tbl = reinterpret_cast<const int8_t*>(aux);

        for (int e = 0; e < 4; ++e) {
            const uint32_t row_pos = static_cast<uint32_t>(15 - r);  /* bottom-up in tile */
            const uint32_t bit_in_col = row_pos * f.bits;
            const uint32_t avail = (16u - row_pos) * f.bits;
            const uint64_t col_bit = seg_bit + static_cast<uint64_t>(16 * e) * f.bits;
            uint32_t st = 0;
            if (avail >= f.L) {
                st = bw_iqr::read_bits(W, col_bit + bit_in_col, f.L);
            } else {
                const uint32_t lo = bw_iqr::read_bits(W, col_bit + bit_in_col, avail);
                const uint32_t hi = bw_iqr::read_bits(W, prev_seg + static_cast<uint64_t>(16 * e) * f.bits, f.L - avail);
                st = lo | (hi << avail);
            }
            st &= st_mask;
            out4[e] = (f.kind == bw_iqr::kTrellisMad)
                ? bw_iqr::trellis_mad_val(st, mad_ab[0], mad_ab[1])
                : tbl[st];
        }
    } else {
        out4[0] = out4[1] = out4[2] = out4[3] = 0;
    }
}

/* Warp-per-output-element IQR-trellis GEMV/GEMM (lane l handles cols 4*l..4*l+3 per 128-K block). */
__global__ void bw_gemm_iqr_kernel(const void* A, const uint8_t* W, const uint8_t* S, void* Y,
                                   int64_t M, int64_t N, int64_t K,
                                   int64_t lda, int64_t ldy,
                                   uint32_t adt, uint32_t ydt, bw_iqr::Form f) {
    const int64_t wid = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (wid >= M * N) return;

    const int64_t n = wid % N;
    const int64_t m = wid / N;
    const int64_t rt = n / 16;
    const int r = static_cast<int>(n % 16);
    const int64_t nkb = K / 128;

    float acc = 0.0f;
    for (int64_t kb = 0; kb < nkb; ++kb) {
        int8_t w4[4];
        bw_iqr_decode4(W, f, N, K, rt, kb, r, lane, w4);
        const float sc = bw_iqr_load_scale(S, f, N, K, n, kb);
        const int64_t k0 = kb * 128 + lane * 4;
        float blk_sum = 0.0f;
        for (int e = 0; e < 4; ++e) {
            blk_sum += bw::ld_dt(adt, A, m * lda + k0 + e) * static_cast<float>(w4[e]);
        }
        acc += blk_sum * sc;
    }
    acc = bw::warp_sum_f32(acc);
    if (lane == 0) bw::st_dt(ydt, Y, m * ldy + n, acc);
}

/* Plain group-scaled int8 weight GEMM fallback (warp per (m, n)). */
__global__ void bw_gemm_i8_group_kernel(const void* A, const void* A_sc,
                                        const int8_t* B, const void* B_sc, void* Y,
                                        int64_t M, int64_t N, int64_t K, int64_t group,
                                        int64_t lda, int64_t ldb, int64_t ldy,
                                        uint32_t adt, uint32_t asdt, uint32_t bsdt, uint32_t ydt) {
    const int64_t wid = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (wid >= M * N) return;
    const int64_t n = wid % N;
    const int64_t m = wid / N;
    const int64_t ng = (K + group - 1) / group;

    float acc = 0.0f;
    for (int64_t k = lane; k < K; k += 32) {
        const int64_t g = k / group;
        const float av = bw::ld_dt(adt, A, m * lda + k);
        const float as = A_sc ? bw::ld_dt(asdt, A_sc, m * ng + g) : 1.0f;
        const float bv = static_cast<float>(B[n * ldb + k]);
        const float bs = bw::ld_dt(bsdt, B_sc, n * ng + g);
        acc += (av * as) * (bv * bs);
    }
    acc = bw::warp_sum_f32(acc);
    if (lane == 0) bw::st_dt(ydt, Y, m * ldy + n, acc);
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

    const int64_t total_words = (N * K) / 8;
    const unsigned grid = static_cast<unsigned>((total_words + 255) / 256);
    bw_dequant_w4_kernel<<<grid, 256, 0, bw::to_cuda_stream(s)>>>(
        static_cast<const uint32_t*>(wq->data),
        static_cast<const uint32_t*>(ws->data),
        y->data, N, K, group, bw::row_pitch(y, K), y->dtype, twos);
    return bw::check_cuda(cudaGetLastError());
}

extern "C" int bw_rad_gemm_nt_q(const RadArgs* a, RadStream s) {
    const RadTensor* ta   = rad_arg_in(a, 0);
    const RadTensor* tasc = rad_arg_in(a, 1);  /* optional */
    const RadTensor* tb   = rad_arg_in(a, 2);
    const RadTensor* tbsc = rad_arg_in(a, 3);
    const RadTensor* ty   = rad_arg_in(a, 4);
    if (!ta || !tb || !tbsc || !ty) return RAD_E_INVAL;
    const int64_t K = rad_args_geti_or(a, "K", rad_tensor_lastdim(ta));
    const int64_t N = rad_args_geti_or(a, "N", rad_tensor_lastdim(ty));
    const int64_t M = bw::tensor_rows_for(ty, N);
    const int64_t group = rad_args_geti_or(a, "group", 128);
    if (M <= 0 || N <= 0 || K <= 0 || group <= 0) return RAD_E_SHAPE;

    const int64_t n_warps = M * N;
    const unsigned grid = static_cast<unsigned>((n_warps * 32 + 255) / 256);
    if (bw_iqr::is_weight_dtype(tb->dtype)) {
        if ((N % 16) != 0 || (K % 128) != 0) return RAD_E_SHAPE;
        const bw_iqr::Form f = bw_iqr::form(tb->dtype & bw_iqr::kWordMask);
        bw_gemm_iqr_kernel<<<grid, 256, 0, bw::to_cuda_stream(s)>>>(
            ta->data,
            static_cast<const uint8_t*>(tb->data),
            static_cast<const uint8_t*>(tbsc->data),
            ty->data, M, N, K,
            bw::row_pitch(ta, K), bw::row_pitch(ty, N),
            ta->dtype, ty->dtype, f);
        return bw::check_cuda(cudaGetLastError());
    }
    if (tb->dtype == RAD_I8) {
        bw_gemm_i8_group_kernel<<<grid, 256, 0, bw::to_cuda_stream(s)>>>(
            ta->data, tasc ? tasc->data : nullptr,
            static_cast<const int8_t*>(tb->data), tbsc->data, ty->data,
            M, N, K, group,
            bw::row_pitch(ta, K), bw::row_pitch(tb, K), bw::row_pitch(ty, N),
            ta->dtype, tasc ? tasc->dtype : RAD_F32, tbsc->dtype, ty->dtype);
        return bw::check_cuda(cudaGetLastError());
    }
    return RAD_E_UNSUPPORTED;
}
