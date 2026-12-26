/* bw_attn_logic.h -- pure host/device routing, static split-KV envelope sizing, and
 * Tensor-Core tile/mask helpers shared between libbw/bw_attn.cu and tests/bw_attn_tc_test.cpp.
 *
 * Pure C++17/20 header (no CUDA headers) so CPU unit tests verify exact routing, split-KV
 * static envelopes, and FA2 tile math without requiring nvcc.
 */
#pragma once

#include "rad_abi.h"

#include <algorithm>
#include <cstdint>

namespace bw_attn {

constexpr int     kMaxHd           = 512;
constexpr int     kTcMaxHd         = 512;
constexpr int     kMaxKvSplits     = 64;
constexpr int     kTcBlockM        = 64;
constexpr int     kTcBlockN        = 32;
constexpr int     kTc256BlockM     = 32;
constexpr int     kTc256BlockN     = 32;
constexpr int     kTc512BlockM     = 16;
constexpr int     kTc512BlockN     = 16;
constexpr int64_t kTcMinQGroup     = 16;
constexpr int64_t kMaxScratchBytes = 32LL * 1024LL * 1024LL;

/* Effective query length per sequence known strictly on host without reading device cu_seqlens.
 *   - Uniform batch (!has_cu): exact rows / n_seq.
 *   - Ragged/mixed batch (has_cu): pigeonhole lower bound ceil(rows / n_seq) on max_s q_len[s];
 *     pure decode (rows == n_seq) evaluates to 1, while mixed prefill+decode evaluates > 1. */
static inline int64_t effective_q_len(int64_t rows, int64_t n_seq, bool has_cu) {
    if (rows <= 0 || n_seq <= 0) return 0;
    if (!has_cu) return rows / n_seq;
    return (rows + n_seq - 1) / n_seq;
}

/* Route prefill/mixed/verify rows (q_len >= 2 and q_len * gqa >= 16) to the SM120 BF16
 * Tensor-Core paged attention path (`tc_kernel` for HD <= 128, 2-warp split-D `tc256_kernel`
 * for HD <= 256, 4-warp quarter-D `tc512_kernel` for HD == 512); keep all single-token decode
 * (q_len == 1, including gqa == 16!), low-batch decode (q_len * gqa < 16), F32/F16 queries,
 * and HD == 32 rotated caches on the warp-per-row / GQA / Split-KV FlashDecoding path. */
static inline bool use_tensor_core_path(int64_t q_len_eff, int64_t gqa, int64_t head_dim,
                                        uint32_t q_dtype, uint32_t kv_dtype) {
    if (q_len_eff < 2 || gqa <= 0) return false;
    if (q_len_eff < (kTcMinQGroup + gqa - 1) / gqa) return false; /* overflow-safe q_len*gqa >= 16 */
    if (head_dim <= 0 || head_dim > kTcMaxHd) return false;
    if (q_dtype != RAD_BF16) return false;
    if (kv_dtype == RAD_I4R || kv_dtype == RAD_I6R
#ifdef RAD_OMNI_ONLY
        /* OMNI-ONLY — DO NOT UPSTREAM: asymmetric 6-bit K / 4-bit V rotated KV (i6-4r). */
        || kv_dtype == RAD_I6_4R
#endif
    ) {
        return head_dim == 64 || head_dim == 128 || head_dim == 256 || head_dim == 512;
    }
    return kv_dtype == RAD_BF16 || kv_dtype == RAD_I8 || kv_dtype == RAD_F8E4M3;
}

/* Static declare-time split-KV envelope (CUDA-Graph safe: sized strictly from geometry/band
 * parameters, never dynamic device seqused). */
struct SplitKvEnvelope {
    int     max_splits;
    int64_t scratch_bytes;
};

static inline SplitKvEnvelope compute_split_kv_envelope(int64_t max_seqs, int64_t q_len,
                                                        int64_t q_heads, int64_t head_dim,
                                                        int64_t max_ctx) {
    SplitKvEnvelope env { 1, 0 };
    if (head_dim <= 0 || head_dim > kMaxHd || q_heads <= 0) return env;
    if (max_ctx > 0 && max_ctx < 512) return env;

    const int64_t ql       = std::max<int64_t>(1, q_len);
    const int64_t rows_cap = (max_seqs > 0)
                           ? ((max_seqs >= 32 || ql >= 32) ? 32 : std::min<int64_t>(32, max_seqs * ql))
                           : 32;
    const int64_t per_split = rows_cap * q_heads * (head_dim + 2) * static_cast<int64_t>(sizeof(float));
    if (per_split <= 0) return env;

    /* Target >= 384 warps and >= 24 splits (bounded by kMaxKvSplits & kMaxScratchBytes) so
     * high-SM Blackwell/Ada cards (188-SM RTX PRO 6000, 142-SM L40S) saturate on both single-token
     * GQA decode and low-batch DFlash2 verify (q_len=8..16, kv_heads=2) at long context. */
    int64_t want_sp = (384 + rows_cap * q_heads - 1) / (rows_cap * q_heads);
    if (want_sp < 24) want_sp = 24;
    if (want_sp > kMaxKvSplits) want_sp = kMaxKvSplits;
    const int64_t cap_sp = std::max<int64_t>(1, kMaxScratchBytes / per_split);
    int64_t splits = std::min(want_sp, cap_sp);
    if (max_ctx > 0) {
        const int64_t max_by_ctx = std::max<int64_t>(1, max_ctx / 64);
        splits = std::min(splits, max_by_ctx);
    }
    if (splits < 2) return env;

    const int64_t need = per_split * splits;
    env.max_splits    = static_cast<int>(splits);
    env.scratch_bytes = (need + 255) & ~static_cast<int64_t>(255);
    return env;
}

/* Deterministic launch-time split count bounded by the static declare-time envelope and
 * available scratch bytes. Always returns 1 when the Tensor-Core path is selected (use
 * choose_tc_splits() below for low-grid long-context TC Split-KV verify/decode). */
static inline int choose_launch_splits(int64_t rows, int64_t q_heads, int64_t max_ctx,
                                       int64_t head_dim, int64_t scratch_bytes, bool tc_active,
                                       int64_t kv_heads = 0) {
    if (tc_active) return 1;
    if (rows <= 0 || q_heads <= 0 || head_dim <= 0 || rows > 32 || max_ctx < 512 || scratch_bytes <= 0)
        return 1;
    const int64_t per_split_bytes = rows * q_heads * (head_dim + 2) * static_cast<int64_t>(sizeof(float));
    if (per_split_bytes <= 0) return 1;
    const int64_t max_by_mem = scratch_bytes / per_split_bytes;
    const int64_t max_by_ctx = max_ctx / 64;
    int64_t want = (384 + rows * q_heads - 1) / (rows * q_heads);
    /* GQA decode launches rows * kv_heads * n_splits CTAs (not rows * q_heads): scale splits to
     * saturate 188-SM Blackwell / 142-SM Ada GPUs on high-GQA models (e.g. Muse gqa=16, kvh=2). */
    if (kv_heads > 0 && kv_heads < q_heads) {
        const int64_t want_gqa = (192 + rows * kv_heads - 1) / (rows * kv_heads);
        if (want_gqa > want) want = want_gqa;
    }
    if (want < 4) want = 4;
    const int64_t sp = std::min({ want, static_cast<int64_t>(kMaxKvSplits), max_by_mem, max_by_ctx });
    return (sp >= 2) ? static_cast<int>(sp) : 1;
}

/* Deterministic Split-KV count for low-grid Tensor-Core FA2 launches (e.g. DFlash2 verify with
 * n_seq=1, q_len=8..16, kv_heads=2 -> only 4..8 base CTAs across 188 SMs!). Splits the KV
 * sequence across BN=32 tiles when base CTAs < 96, rows <= 32, HD <= 256, and max_ctx >= 1024,
 * leaving large prefills (rows > 32 or base CTAs >= 96) and HD=512 at 1 split (0 combine cost). */
static inline int choose_tc_splits(int64_t rows, int64_t n_seq, int64_t kv_heads, int64_t q_heads,
                                   int64_t gqa, int64_t head_dim, int64_t max_ctx,
                                   int64_t scratch_bytes, bool has_cu) {
    if (rows <= 0 || n_seq <= 0 || kv_heads <= 0 || q_heads <= 0 || gqa <= 0 ||
        head_dim <= 0 || head_dim > 256 || rows > 32 || max_ctx < 1024 || scratch_bytes <= 0)
        return 1;
    const int64_t bm = (head_dim <= 128) ? kTcBlockM : kTc256BlockM;
    int64_t n_base_tiles = 0;
    if (!has_cu) {
        const int64_t fixed_q_len   = rows / n_seq;
        const int64_t items_per_seq = fixed_q_len * gqa;
        const int64_t tiles_per_seq = (items_per_seq + bm - 1) / bm;
        n_base_tiles = n_seq * kv_heads * tiles_per_seq;
    } else {
        const int64_t total_items = rows * gqa;
        const int64_t n_tiles     = (total_items + bm - 1) / bm;
        n_base_tiles = n_tiles * kv_heads;
    }
    if (n_base_tiles <= 0 || n_base_tiles >= 96) return 1;
    const int64_t per_split_bytes = rows * q_heads * (head_dim + 2) * static_cast<int64_t>(sizeof(float));
    if (per_split_bytes <= 0) return 1;
    const int64_t max_by_mem = scratch_bytes / per_split_bytes;
    const int64_t max_by_ctx = max_ctx / 128; /* >= 4 BN=32 tiles per split */
    const int64_t want       = (192 + n_base_tiles - 1) / n_base_tiles;
    const int64_t sp = std::min({ want, static_cast<int64_t>(kMaxKvSplits), max_by_mem, max_by_ctx });
    return (sp >= 2) ? static_cast<int>(sp) : 1;
}

#ifdef __CUDACC__
#define BW_ATTN_HD __host__ __device__ __forceinline__
#else
#define BW_ATTN_HD inline
#endif

/* Key-position visibility predicate (matches libref/ref_attn.cpp and bw_attn.cu). */
BW_ATTN_HD bool key_visible(int64_t k_pos, int64_t k_lo, int64_t k_hi,
                            int tree, int64_t base, uint64_t tmask) {
    if (k_pos < k_lo || k_pos >= k_hi) return false;
    if (tree && k_pos >= base) {
        const int64_t rel = k_pos - base;
        if (rel >= 64 || !((tmask >> rel) & 1ull)) return false;
    }
    return true;
}

/* Exact padded head_dim bucket for Tensor-Core SMEM/MMA templates. */
static inline int tc_hd_bucket(int64_t head_dim) {
    if (head_dim <= 64)  return 64;
    if (head_dim <= 128) return 128;
    if (head_dim <= 256) return 256;
    if (head_dim <= 512) return 512;
    return 0;
}

}  /* namespace bw_attn */
