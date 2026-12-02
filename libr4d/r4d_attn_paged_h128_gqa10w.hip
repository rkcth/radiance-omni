// R4D WMMA prefill dispatch for Ripple-65B (arch/ricursive): head_dim 128, 10 queries per KV head
// (80 query heads over 8 KV heads), paged block 16, window >= 0 (both sliding 1024 and global 0),
// causal = 1, q_len >= 17.
//
// Instantiates r4d_attn_prefill_kernel with P_NWARPS = 20 (ROWS = 320, BQ = 320 / 10 = 32 query
// positions per workgroup) and WIN = 1 (which handles both window > 0 and window == 0).
// Decode, DFlash2 verify (q_len <= 16), and non-causal DFlash2 passes stay on
// r4d_attn_paged_window.hip's attn_window_h128_gqa10 rows.
#include "r4d.h"
#include "r4d_attn_args.h"
#include "r4d_common.h"
#include <algorithm>
#include <cmath>
using std::max;

#include "r4d_attn_prefill_h256_gqa6.hip"

#define CHK10() do { hipError_t e_ = hipGetLastError(); if (e_ != hipSuccess) return -100 - (int)e_; } while (0)

#define B_HEAD_DIM   128
#define B_GQA         10
#define B_BLOCK_SIZE  16
#define P_NWARPS      20
#define P_TILE        48
#define P_OPT         3430923

template <int KVP, int XOPT = 0>
static int prefill_launch_h128_gqa10w(const R4DArgs* a, hipStream_t s) {
    if (a->head_dim != B_HEAD_DIM || a->block_size != B_BLOCK_SIZE) return -1;
    if (a->q_heads / a->kv_heads != B_GQA) return -2;
    constexpr int BQ = (P_NWARPS * 16) / B_GQA;
    dim3 grid((a->q_len + BQ - 1) / BQ, a->kv_heads, a->num_seqs);
    hipLaunchKernelGGL((r4d_attn_prefill_kernel<P_NWARPS, P_TILE, B_HEAD_DIM, B_GQA,
                                                B_BLOCK_SIZE, KVP, P_OPT | XOPT, 1>),
                       grid, dim3(P_NWARPS * 32), 0, s, *a);
    CHK10();
    return 0;
}

extern "C" int r4d_attn_prefill_h128_gqa10w_i8kv(const R4DArgs* a, hipStream_t s) {
    return prefill_launch_h128_gqa10w<0, O_KVI8>(a, s);
}
extern "C" int r4d_attn_prefill_h128_gqa10w_bf16kv(const R4DArgs* a, hipStream_t s) {
    return prefill_launch_h128_gqa10w<1>(a, s);
}

extern "C" int r4d_rad_attn_prefill_h128_gqa10w_i8(const RadArgs* a, RadStream s) {
    R4DArgs r;
    int rc = fill_paged_row(a, &r, B_HEAD_DIM, 2 * B_HEAD_DIM + 4);
    if (rc != RAD_OK) return rc;
    return r4d_attn_prefill_h128_gqa10w_i8kv(&r, (hipStream_t)s);
}
extern "C" int r4d_rad_attn_prefill_h128_gqa10w_bf16(const RadArgs* a, RadStream s) {
    R4DArgs r;
    int rc = fill_paged(a, &r, B_HEAD_DIM);
    if (rc != RAD_OK) return rc;
    return r4d_attn_prefill_h128_gqa10w_bf16kv(&r, (hipStream_t)s);
}
