/* bw_ar.cu -- Blackwell (sm_120) multi-GPU P2P and host-mailbox collectives (all_reduce, ar_rmsnorm).
 *
 * Zero external collective library dependencies:
 *   - Direct peer-memory one-shot and two-shot (reduce-scatter + all-gather) exact all-reduce
 *     over CUDA Unified Virtual Addressing (`cudaDeviceEnablePeerAccess`) for multi-GPU Blackwell
 *     workstations/servers (`device.p2p == 1`), plus a pinned host-memory mailbox twin
 *     (`device.p2p == 0`) for consumer multi-GPU topologies without PCIe P2P.
 *   - Fused `ar_rmsnorm` combining exact multi-rank all-reduce + optional residual add + RMSNorm
 *     into one kernel launch, matching `all_reduce` + optional `add` + `rmsnorm` rounding stages.
 *   - 100% CUDA-Graph capture safe: handshake sequence counters and launch parity counters live
 *     entirely in device memory and advance on-device per launch; host launch parameters stay
 *     constant across replays.
 *   - Deterministic cross-rank arithmetic: FP32 accumulation in strict ascending global rank order
 *     `0 .. world_size - 1` with a single RTNE narrow at the store.
 */
#include "bw_common.cuh"
#include "bw_ar_logic.h"

#include <atomic>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <vector>

namespace {

constexpr unsigned long long kArSpinMax = 4000000000ULL;

/* ================================================================== device primitives */

__device__ __forceinline__ void st_sys_rel_u32(unsigned int* p, unsigned int v) {
    asm volatile("st.release.sys.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ unsigned int ld_sys_rlx_u32(const unsigned int* p) {
    unsigned int v;
    asm volatile("ld.relaxed.sys.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ unsigned int ld_sys_acq_u32(const unsigned int* p) {
    unsigned int v;
    asm volatile("ld.acquire.sys.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ bool seq_behind(unsigned int flag, unsigned int want) {
    return static_cast<int>(flag - want) < 0;
}

/* Device-resident sequence + parity allocator (CUDA-Graph replay safe).
 *   ctrs[0 .. nbw-1]       per-block handshake sequence counter
 *   ctrs[nbw .. 2*nbw-1]   per-block launch parity counter (all nbw words advance once per launch
 *                          so launches with varying block counts stay in slot-parity lockstep) */
__device__ __forceinline__ void bw_ar_seq_take(unsigned int* __restrict__ ctrs,
                                               unsigned int nbw,
                                               unsigned int& s_seq,
                                               unsigned int& s_slot) {
    const unsigned int b   = blockIdx.x;
    const unsigned int nb  = gridDim.x;
    const unsigned int tid = threadIdx.x;
    const unsigned int nt  = blockDim.x;
    unsigned int* const par = ctrs + nbw;
    if (tid == 0) {
        s_seq  = atomicAdd(&ctrs[b], 1u) + 1u;
        s_slot = (atomicAdd(&par[b], 1u) + 1u) & 1u;
    }
    for (unsigned int j = b + (tid + 1u) * nb; j < nbw; j += nt * nb) {
        atomicAdd(&par[j], 1u);
    }
    __syncthreads();
}

template <int NPEERS>
struct PeerPack {
    void*         scratch[NPEERS];
    unsigned int* flags[NPEERS];
};
static_assert(sizeof(PeerPack<1>) == 2 * sizeof(void*), "PeerPack must have no padding");

/* System-scope per-block handshake with all WS-1 peers at flag value `want`. */
template <int WS>
__device__ __forceinline__ void bw_ar_handshake(const PeerPack<WS - 1>& peers,
                                                unsigned int* __restrict__ my_flags,
                                                int b, int rank, unsigned int want) {
    constexpr int NPEERS = WS - 1;
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        if constexpr (WS == 2) {
            st_sys_rel_u32(&peers.flags[0][b], want);
            unsigned long long spins = 0;
            while (seq_behind(ld_sys_rlx_u32(&my_flags[b]), want)) {
                if (++spins > kArSpinMax) __trap();
                __nanosleep(32);
            }
            (void)ld_sys_acq_u32(&my_flags[b]);
        } else {
            const int flag_off = b * WS + rank;
#pragma unroll
            for (int p = 0; p < NPEERS; ++p) {
                st_sys_rel_u32(&peers.flags[p][flag_off], want);
            }
            unsigned long long spins = 0;
#pragma unroll
            for (int r = 0; r < WS; ++r) {
                if (r == rank) continue;
                const unsigned int* fp = &my_flags[b * WS + r];
                while (seq_behind(ld_sys_rlx_u32(fp), want)) {
                    if (++spins > kArSpinMax) __trap();
                    __nanosleep(32);
                }
                (void)ld_sys_acq_u32(fp);
            }
        }
    }
    __syncthreads();
    __threadfence_system();
}

/* Vectorized 128-bit RTNE elementwise sum in strict ascending rank order `0 .. WS-1`.
 * Uses __ldcv (volatile / cache-invalidate) on peer scratch slots so pinned host-mailbox SysMem
 * parity reuse never reads stale L2 lines across PCIe writes. */
template <int DT, int WS>
__device__ __forceinline__ int4 vsum16(const int4* const* __restrict__ src, int64_t k, int rank) {
    int4 out {};
    if constexpr (DT == 0) {
        /* RAD_BF16: 8 x uint16_t */
        float acc[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
#pragma unroll
        for (int r = 0; r < WS; ++r) {
            const int4 v = (r == rank) ? src[r][k] : __ldcv(&src[r][k]);
            const auto* p = reinterpret_cast<const uint16_t*>(&v);
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[j] += bw::bf16_to_f32(p[j]);
        }
        auto* o = reinterpret_cast<uint16_t*>(&out);
#pragma unroll
        for (int j = 0; j < 8; ++j) o[j] = bw::f32_to_bf16(acc[j]);
    } else if constexpr (DT == 1) {
        /* RAD_F16: 8 x uint16_t */
        float acc[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
#pragma unroll
        for (int r = 0; r < WS; ++r) {
            const int4 v = (r == rank) ? src[r][k] : __ldcv(&src[r][k]);
            const auto* p = reinterpret_cast<const uint16_t*>(&v);
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[j] += bw::f16_to_f32(p[j]);
        }
        auto* o = reinterpret_cast<uint16_t*>(&out);
#pragma unroll
        for (int j = 0; j < 8; ++j) o[j] = bw::f32_to_f16(acc[j]);
    } else {
        /* RAD_F32: 4 x float */
        float acc[4] = { 0, 0, 0, 0 };
#pragma unroll
        for (int r = 0; r < WS; ++r) {
            const int4 v = (r == rank) ? src[r][k] : __ldcv(&src[r][k]);
            const auto* p = reinterpret_cast<const float*>(&v);
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[j] += p[j];
        }
        auto* o = reinterpret_cast<float*>(&out);
#pragma unroll
        for (int j = 0; j < 4; ++j) o[j] = acc[j];
    }
    return out;
}

template <int DT>
__device__ __forceinline__ float ld_elem_cv(const void* base, int64_t idx, bool is_self) {
    if constexpr (DT == 0) {
        const auto* p = static_cast<const uint16_t*>(base);
        const uint16_t v = is_self ? p[idx] : __ldcv(&p[idx]);
        return bw::bf16_to_f32(v);
    } else if constexpr (DT == 1) {
        const auto* p = static_cast<const uint16_t*>(base);
        const uint16_t v = is_self ? p[idx] : __ldcv(&p[idx]);
        return bw::f16_to_f32(v);
    } else {
        const auto* p = static_cast<const float*>(base);
        return is_self ? p[idx] : __ldcv(&p[idx]);
    }
}

template <int DT>
__device__ __forceinline__ void st_elem(void* base, int64_t idx, float v) {
    if constexpr (DT == 0) {
        static_cast<uint16_t*>(base)[idx] = bw::f32_to_bf16(v);
    } else if constexpr (DT == 1) {
        static_cast<uint16_t*>(base)[idx] = bw::f32_to_f16(v);
    } else {
        static_cast<float*>(base)[idx] = v;
    }
}

template <int WS>
__device__ __forceinline__ size_t peer_slot_offset_words(int parity, int src_rank, size_t slot_stride16) {
    if constexpr (WS == 2) {
        (void)src_rank;
        return static_cast<size_t>(parity) * slot_stride16;
    } else {
        return (static_cast<size_t>(parity) * WS + static_cast<size_t>(src_rank)) * slot_stride16;
    }
}

/* ================================================================== one-shot exact kernels */

/* Vectorized 128-bit one-shot exact all-reduce (WS = 2, 3, 4, 8; DT = 0 bf16, 1 f16, 2 f32). */
template <int DT, int WS>
__global__ void bw_ar_oneshot_vec_kernel(
    const int4* in4, int4* out4,
    PeerPack<WS - 1> peers, const int4* __restrict__ my_scratch,
    unsigned int* __restrict__ my_flags, unsigned int* __restrict__ seq_ctrs,
    int64_t n16, size_t slot_stride16, int rank) {
    constexpr int NPEERS = WS - 1;
    const int b   = blockIdx.x;
    const int nb  = gridDim.x;
    const int tid = threadIdx.x;
    const int nt  = blockDim.x;

    __shared__ unsigned int s_seq, s_slot;
    bw_ar_seq_take(seq_ctrs, static_cast<unsigned int>(bw_ar::kMaxBlocks), s_seq, s_slot);
    const unsigned int want = 2u * s_seq;
    const int parity = static_cast<int>(s_slot);

    const int64_t w     = (n16 + nb - 1) / nb;
    const int64_t start = static_cast<int64_t>(b) * w;
    const int64_t end   = (start + w < n16) ? (start + w) : n16;

    int4* ps[NPEERS];
    const size_t push_off = peer_slot_offset_words<WS>(parity, rank, slot_stride16);
#pragma unroll
    for (int p = 0; p < NPEERS; ++p) {
        ps[p] = static_cast<int4*>(peers.scratch[p]) + push_off;
    }

    int64_t k = start + tid;
    for (; k + 3 * nt < end; k += 4 * nt) {
        const int4 v0 = in4[k], v1 = in4[k + nt], v2 = in4[k + 2 * nt], v3 = in4[k + 3 * nt];
#pragma unroll
        for (int p = 0; p < NPEERS; ++p) {
            ps[p][k]          = v0;
            ps[p][k + nt]     = v1;
            ps[p][k + 2 * nt] = v2;
            ps[p][k + 3 * nt] = v3;
        }
    }
    for (; k < end; k += nt) {
        const int4 v = in4[k];
#pragma unroll
        for (int p = 0; p < NPEERS; ++p) ps[p][k] = v;
    }

    bw_ar_handshake<WS>(peers, my_flags, b, rank, want);

    const int4* src[WS];
#pragma unroll
    for (int r = 0; r < WS; ++r) {
        src[r] = (r == rank) ? in4
                             : (my_scratch + peer_slot_offset_words<WS>(parity, r, slot_stride16));
    }

    for (int64_t j = start + tid; j < end; j += nt) {
        out4[j] = vsum16<DT, WS>(src, j, rank);
    }
}

/* Scalar fallback one-shot exact all-reduce for arbitrary non-multiple-of-16B counts. */
template <int DT, int WS>
__global__ void bw_ar_oneshot_scalar_kernel(
    const void* in_p, void* out_p,
    PeerPack<WS - 1> peers, const void* __restrict__ my_scratch,
    unsigned int* __restrict__ my_flags, unsigned int* __restrict__ seq_ctrs,
    int64_t numel, size_t slot_stride_bytes, int rank) {
    constexpr int NPEERS = WS - 1;
    const int b   = blockIdx.x;
    const int nb  = gridDim.x;
    const int tid = threadIdx.x;
    const int nt  = blockDim.x;

    __shared__ unsigned int s_seq, s_slot;
    bw_ar_seq_take(seq_ctrs, static_cast<unsigned int>(bw_ar::kMaxBlocks), s_seq, s_slot);
    const unsigned int want = 2u * s_seq;
    const int parity = static_cast<int>(s_slot);

    const int64_t w     = (numel + nb - 1) / nb;
    const int64_t start = static_cast<int64_t>(b) * w;
    const int64_t end   = (start + w < numel) ? (start + w) : numel;

    const size_t push_off_b = peer_slot_offset_words<WS>(parity, rank, slot_stride_bytes);
    void* ps[NPEERS];
#pragma unroll
    for (int p = 0; p < NPEERS; ++p) {
        ps[p] = static_cast<char*>(peers.scratch[p]) + push_off_b;
    }

    for (int64_t i = start + tid; i < end; i += nt) {
        if constexpr (DT == 2) {
            const float v = static_cast<const float*>(in_p)[i];
#pragma unroll
            for (int p = 0; p < NPEERS; ++p) static_cast<float*>(ps[p])[i] = v;
        } else {
            const uint16_t v = static_cast<const uint16_t*>(in_p)[i];
#pragma unroll
            for (int p = 0; p < NPEERS; ++p) static_cast<uint16_t*>(ps[p])[i] = v;
        }
    }

    bw_ar_handshake<WS>(peers, my_flags, b, rank, want);

    const void* src[WS];
#pragma unroll
    for (int r = 0; r < WS; ++r) {
        src[r] = (r == rank) ? in_p
                             : (static_cast<const char*>(my_scratch) +
                                peer_slot_offset_words<WS>(parity, r, slot_stride_bytes));
    }

    for (int64_t i = start + tid; i < end; i += nt) {
        float acc = 0.0f;
#pragma unroll
        for (int r = 0; r < WS; ++r) {
            acc += ld_elem_cv<DT>(src[r], i, r == rank);
        }
        st_elem<DT>(out_p, i, acc);
    }
}

/* ================================================================== two-shot exact kernel */

/* Reduce-scatter + all-gather exact all-reduce (WS = 4 or 8; DT = 0 bf16, 1 f16, 2 f32).
 * Uses handshake values (2*s - 1) for stage 1 and (2*s) for stage 2 in the exact same flag/scratch
 * space as one-shot, so mixed one-shot/two-shot calls share one BwArInst cleanly. */
template <int DT, int WS>
__global__ void bw_ar_twoshot_vec_kernel(
    const int4* in4, int4* out4,
    PeerPack<WS - 1> peers, const int4* __restrict__ my_scratch,
    unsigned int* __restrict__ my_flags, unsigned int* __restrict__ seq_ctrs,
    int64_t n16, size_t slot_stride16, int rank) {
    constexpr int NPEERS = WS - 1;
    const int b   = blockIdx.x;
    const int nb  = gridDim.x;
    const int tid = threadIdx.x;
    const int nt  = blockDim.x;

    __shared__ unsigned int s_seq, s_slot;
    bw_ar_seq_take(seq_ctrs, static_cast<unsigned int>(bw_ar::kMaxBlocks), s_seq, s_slot);
    const unsigned int want1 = 2u * s_seq - 1u;
    const unsigned int want2 = 2u * s_seq;
    const int parity = static_cast<int>(s_slot);

    int64_t off[WS + 1];
    bw_ar::shard_bounds(n16, WS, off);

    int4* ps[NPEERS];
    const size_t push_off = peer_slot_offset_words<WS>(parity, rank, slot_stride16);
#pragma unroll
    for (int p = 0; p < NPEERS; ++p) {
        ps[p] = static_cast<int4*>(peers.scratch[p]) + push_off;
    }

    /* Stage 1 (Reduce-Scatter): push this rank's slice of each peer's shard to that peer. */
    {
        int p = 0;
#pragma unroll
        for (int r = 0; r < WS; ++r) {
            if (r == rank) continue;
            const int64_t sh_len = off[r + 1] - off[r];
            const int64_t chunk  = (sh_len + nb - 1) / nb;
            const int64_t lo     = off[r] + static_cast<int64_t>(b) * chunk;
            const int64_t hi     = (lo + chunk < off[r + 1]) ? (lo + chunk) : off[r + 1];
            for (int64_t k = lo + tid; k < hi; k += nt) {
                ps[p][k] = in4[k];
            }
            ++p;
        }
    }

    bw_ar_handshake<WS>(peers, my_flags, b, rank, want1);

    /* Reduce own shard in strict ascending rank order, store locally AND push to all peers. */
    const int4* src[WS];
#pragma unroll
    for (int r = 0; r < WS; ++r) {
        src[r] = (r == rank) ? in4
                             : (my_scratch + peer_slot_offset_words<WS>(parity, r, slot_stride16));
    }
    {
        const int64_t my_len = off[rank + 1] - off[rank];
        const int64_t chunk  = (my_len + nb - 1) / nb;
        const int64_t lo     = off[rank] + static_cast<int64_t>(b) * chunk;
        const int64_t hi     = (lo + chunk < off[rank + 1]) ? (lo + chunk) : off[rank + 1];
        for (int64_t k = lo + tid; k < hi; k += nt) {
            const int4 red = vsum16<DT, WS>(src, k, rank);
            out4[k] = red;
#pragma unroll
            for (int p = 0; p < NPEERS; ++p) ps[p][k] = red;
        }
    }

    bw_ar_handshake<WS>(peers, my_flags, b, rank, want2);

    /* Stage 2 (All-Gather): gather each peer's reduced shard into out4. */
#pragma unroll
    for (int r = 0; r < WS; ++r) {
        if (r == rank) continue;
        const int4* rsrc = my_scratch + peer_slot_offset_words<WS>(parity, r, slot_stride16);
        const int64_t sh_len = off[r + 1] - off[r];
        const int64_t chunk  = (sh_len + nb - 1) / nb;
        const int64_t lo     = off[r] + static_cast<int64_t>(b) * chunk;
        const int64_t hi     = (lo + chunk < off[r + 1]) ? (lo + chunk) : off[r + 1];
        for (int64_t k = lo + tid; k < hi; k += nt) {
            out4[k] = __ldcv(&rsrc[k]);
        }
    }
}

/* ================================================================== fused ar_rmsnorm kernel */

/* Exact multi-rank all_reduce(x) + optional residual add + RMSNorm -> y (BF16 in/out).
 *   - Block `b` owns contiguous rows `[r_begin, r_end)` (`gridDim.x <= M`, every block >= 1 row).
 *   - `x` is contiguous `[M, n]` with `n % 8 == 0` and 16-byte aligned; receives the reduced BF16.
 *   - `residual` (optional) is `[M, n]` BF16 with row pitch `r_ld`; receives `bf16(res + red)`.
 *   - `w` is contiguous `[n]` F32 (`W_F32=true`) or BF16 (`W_F32=false`).
 *   - `y` is `[M, n]` BF16 with row pitch `y_ld`; may alias `x` or `res` (with matching pitch).
 *   - Sum-of-squares reduction order matches `bw_norm.cu` (`n <= 256` warp-32, `n > 256` 256-thread
 *     block reduction) for exact byte-identity with `all_reduce + [add] + rmsnorm`. */
template <int WS, bool HAS_RES, bool W_F32, int kThreads>
__global__ void bw_ar_rmsnorm_bf16_kernel(
    uint16_t* x, uint16_t* res,
    const void* __restrict__ w, uint16_t* y,
    PeerPack<WS - 1> peers, const int4* __restrict__ my_scratch,
    unsigned int* __restrict__ my_flags, unsigned int* __restrict__ seq_ctrs,
    int64_t M, int64_t n, int64_t r_ld, int64_t y_ld,
    float eps, float wadd, size_t slot_stride16, int rank) {
    constexpr int NPEERS = WS - 1;
    const int b   = blockIdx.x;
    const int nb  = gridDim.x;
    const int tid = threadIdx.x;

    __shared__ unsigned int s_seq, s_slot;
    __shared__ float s_inv_rms;
    bw_ar_seq_take(seq_ctrs, static_cast<unsigned int>(bw_ar::kMaxBlocks), s_seq, s_slot);
    const unsigned int want = 2u * s_seq;
    const int parity = static_cast<int>(s_slot);

    int64_t r_begin = 0, r_end = 0;
    bw_ar::block_bounds(M, b, nb, r_begin, r_end);

    const int64_t wpr     = n >> 3; /* 16-byte words per row (8 bf16 each) */
    const int64_t w_begin = r_begin * wpr;
    const int64_t w_end   = r_end * wpr;

    const int4* x4 = reinterpret_cast<const int4*>(x);
    int4* ps[NPEERS];
    const size_t push_off = peer_slot_offset_words<WS>(parity, rank, slot_stride16);
#pragma unroll
    for (int p = 0; p < NPEERS; ++p) {
        ps[p] = static_cast<int4*>(peers.scratch[p]) + push_off;
    }

    for (int64_t k = w_begin + tid; k < w_end; k += kThreads) {
        const int4 v = x4[k];
#pragma unroll
        for (int p = 0; p < NPEERS; ++p) ps[p][k] = v;
    }

    bw_ar_handshake<WS>(peers, my_flags, b, rank, want);

    const int4* src[WS];
#pragma unroll
    for (int r = 0; r < WS; ++r) {
        src[r] = (r == rank) ? x4
                             : (my_scratch + peer_slot_offset_words<WS>(parity, r, slot_stride16));
    }

    int4* x4_mut = reinterpret_cast<int4*>(x);
    for (int64_t row = r_begin; row < r_end; ++row) {
        const int64_t row_w0 = row * wpr;

        /* Pass 1: reduce x[row] and apply optional bf16 residual add. */
        for (int64_t wi = tid; wi < wpr; wi += kThreads) {
            const int4 red4 = vsum16<0, WS>(src, row_w0 + wi, rank);
            x4_mut[row_w0 + wi] = red4;
            if constexpr (HAS_RES) {
                const auto* rp = reinterpret_cast<const uint16_t*>(&red4);
                uint16_t* rrow = res + row * r_ld + (wi << 3);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float sum_f = bw::bf16_to_f32(rrow[j]) + bw::bf16_to_f32(rp[j]);
                    rrow[j] = bw::f32_to_bf16(sum_f);
                }
            }
        }
        __syncthreads();

        /* Pass 2: sum-of-squares in exact bw_norm.cu reduction order. */
        const uint16_t* norm_src = HAS_RES ? (res + row * r_ld) : (x + row * n);
        float inv_rms = 0.0f;
        if (n <= 256) {
            if (tid < 32) {
                float ss = 0.0f;
                for (int64_t i = tid; i < n; i += 32) {
                    const float v = bw::bf16_to_f32(norm_src[i]);
                    ss += v * v;
                }
                const float mean_sq = bw::warp_sum_f32(ss) / static_cast<float>(n);
                if (tid == 0) s_inv_rms = rsqrtf(mean_sq + eps);
            }
            __syncthreads();
            inv_rms = s_inv_rms;
            __syncthreads();
        } else {
            float ss = 0.0f;
            for (int64_t i = tid; i < n; i += kThreads) {
                const float v = bw::bf16_to_f32(norm_src[i]);
                ss += v * v;
            }
            const float mean_sq = bw::block_sum_f32<kThreads>(ss) / static_cast<float>(n);
            inv_rms = rsqrtf(mean_sq + eps);
        }

        /* Pass 3: normalize from stored residual (or reduced x) into y[row]. */
        uint16_t* yrow = y + row * y_ld;
        for (int64_t i = tid; i < n; i += kThreads) {
            const float xv = bw::bf16_to_f32(norm_src[i]);
            const float gv = W_F32 ? static_cast<const float*>(w)[i]
                                   : bw::bf16_to_f32(static_cast<const uint16_t*>(w)[i]);
            yrow[i] = bw::f32_to_bf16(xv * inv_rms * (gv + wadd));
        }
    }
}

/* ================================================================== rendezvous & instance cache */

struct Rendezvous {
    std::mutex              mu;
    std::condition_variable cv;
    int                     arrived = 0;
    int                     epoch   = 0;
    int                     failed  = 0;
    int                     epoch_failed[8] = {};
    void*                   scratch[bw_ar::kMaxRanks] = {};
    unsigned int*           flags  [bw_ar::kMaxRanks] = {};
    int                     dev    [bw_ar::kMaxRanks] = {};
};

std::mutex                                       g_rv_mu;
std::map<long long, std::unique_ptr<Rendezvous>> g_rvs;

Rendezvous& rv_for(long long group) {
    std::lock_guard<std::mutex> lk(g_rv_mu);
    auto& ptr = g_rvs[group];
    if (!ptr) ptr.reset(new Rendezvous());
    return *ptr;
}

/* Sense-reversing barrier with per-epoch failure propagation and 60-second deadlock timeout. */
int rv_barrier(Rendezvous& rv, int world, bool mark_failed = false) {
    std::unique_lock<std::mutex> lk(rv.mu);
    const int e = rv.epoch;
    if (mark_failed) rv.failed = 1;
    if (++rv.arrived == world) {
        const int any_fail = rv.failed;
        rv.epoch_failed[e & 7] = any_fail;
        rv.arrived = 0;
        rv.failed  = 0;
        rv.epoch++;
        rv.cv.notify_all();
        return any_fail ? RAD_E_DEVICE : RAD_OK;
    }
    const bool ok = rv.cv.wait_for(lk, std::chrono::seconds(60),
                                   [&] { return rv.epoch != e; });
    if (!ok) {
        if (--rv.arrived == 0) rv.failed = 0;
        return RAD_E_STATE;
    }
    return rv.epoch_failed[e & 7] ? RAD_E_DEVICE : RAD_OK;
}

struct BwArInst {
    long long     group             = 0;
    int           rank              = 0;
    int           world             = 0;
    int           dev               = 0;
    int           dtype             = 0; /* 0 bf16, 1 f16, 2 f32, 3 i32/u32, 4 i8/u8 */
    int           esize             = 2;
    int           host              = 0; /* 0 = device P2P, 1 = pinned host mailbox */
    int64_t       max_numel         = 0;
    size_t        slot_bytes        = 0;
    size_t        slot_stride16     = 0;
    int           max_blocks        = bw_ar::kMaxBlocks;
    void*         my_scratch        = nullptr;
    unsigned int* my_flags          = nullptr;
    unsigned int* my_seq            = nullptr;
    void*         peer_scratch[bw_ar::kMaxPeers] = {};
    unsigned int* peer_flags  [bw_ar::kMaxPeers] = {};
};

void free_inst_buffers(BwArInst* in) {
    if (!in) return;
    if (in->my_scratch) {
        if (in->host) (void)cudaFreeHost(in->my_scratch);
        else          (void)cudaFree(in->my_scratch);
        in->my_scratch = nullptr;
    }
    if (in->my_flags) {
        if (in->host) (void)cudaFreeHost(in->my_flags);
        else          (void)cudaFree(in->my_flags);
        in->my_flags = nullptr;
    }
    if (in->my_seq) {
        (void)cudaFree(in->my_seq);
        in->my_seq = nullptr;
    }
}

int parse_dtype_code(const char* s) {
    if (!s) return -1;
    if (std::strcmp(s, "bf16") == 0) return 0;
    if (std::strcmp(s, "f16") == 0 || std::strcmp(s, "fp16") == 0) return 1;
    if (std::strcmp(s, "f32") == 0 || std::strcmp(s, "fp32") == 0) return 2;
    return -1;
}

int parse_gather_dtype_code(const char* s) {
    if (!s) return -1;
    const int f = parse_dtype_code(s);
    if (f >= 0) return f;
    if (std::strcmp(s, "i32") == 0 || std::strcmp(s, "u32") == 0) return 3;
    if (std::strcmp(s, "i8") == 0 || std::strcmp(s, "u8") == 0) return 4;
    return -1;
}

int tensor_dtype_code(uint32_t dt) {
    if (dt == RAD_BF16) return 0;
    if (dt == RAD_F16)  return 1;
    if (dt == RAD_F32)  return 2;
    return -1;
}

int gather_tensor_elem_bytes(uint32_t dt) {
    switch (dt) {
        case RAD_BF16:
        case RAD_F16: return 2;
        case RAD_F32:
        case RAD_I32:
        case RAD_U32: return 4;
        case RAD_I8:
        case RAD_U8:  return 1;
        default:      return 0;
    }
}

long long pgeti_hi(const RadParam* p, int n_p, const char* k, long long dflt) {
    if (!p || !k) return dflt;
    for (int i = 0; i < n_p; ++i) {
        if (!p[i].key || std::strcmp(p[i].key, k) != 0) continue;
        if (p[i].kind == RAD_P_INT)   return p[i].ival;
        if (p[i].kind == RAD_P_RANGE) return p[i].ihi;
    }
    return dflt;
}

const char* pgets(const RadParam* p, int n_p, const char* k) {
    if (!p || !k) return nullptr;
    for (int i = 0; i < n_p; ++i) {
        if (p[i].kind == RAD_P_STR && p[i].key && std::strcmp(p[i].key, k) == 0)
            return p[i].sval;
    }
    return nullptr;
}

int build_inst(BwArInst* in, long long group, int rank, int world, int64_t max_numel,
               int dtype_code, int host) {
    if (world != 2 && world != 3 && world != 4 && world != 8) return RAD_E_SHAPE;
    if (rank < 0 || rank >= world) return RAD_E_INVAL;
    if (max_numel <= 0) return RAD_E_INVAL;

    const int64_t sb = bw_ar::slot_bytes_for(max_numel, dtype_code);
    if (sb <= 0) return RAD_E_SHAPE;

    in->group         = group;
    in->rank          = rank;
    in->world         = world;
    in->dtype         = dtype_code;
    in->esize         = bw_ar::dtype_esize(dtype_code);
    in->host          = host;
    in->max_numel     = max_numel;
    in->slot_bytes    = static_cast<size_t>(sb);
    in->slot_stride16 = in->slot_bytes / 16u;
    in->max_blocks    = bw_ar::kMaxBlocks;

    if (const char* env = std::getenv("BW_AR_MAX_BLOCKS")) {
        const int cap = std::atoi(env);
        if (cap > 0 && cap < in->max_blocks) in->max_blocks = cap;
    }

    int dev = 0;
    bool dev_ok = (cudaGetDevice(&dev) == cudaSuccess);
    if (!dev_ok) {
        (void)cudaGetLastError();
        Rendezvous& rv = rv_for(group);
        (void)rv_barrier(rv, world, /*mark_failed=*/true);
        return RAD_E_DEVICE;
    }
    in->dev = dev;

    const size_t nslots = static_cast<size_t>(bw_ar::scratch_slot_count(world));
    if (in->slot_bytes > SIZE_MAX / nslots) return RAD_E_SHAPE;
    const size_t scratch_total = nslots * in->slot_bytes;
    const size_t flags_bytes   = static_cast<size_t>(bw_ar::flag_word_count(world, bw_ar::kMaxBlocks)) * sizeof(unsigned int);
    const size_t seq_bytes     = static_cast<size_t>(bw_ar::seq_word_count(bw_ar::kMaxBlocks)) * sizeof(unsigned int);

    bool alloc_ok = true;
    if (host) {
        if (cudaHostAlloc(&in->my_scratch, scratch_total, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
            cudaHostAlloc(reinterpret_cast<void**>(&in->my_flags), flags_bytes,
                          cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
            alloc_ok = false;
        } else {
            std::memset(in->my_flags, 0, flags_bytes);
        }
    } else {
        if (cudaMalloc(&in->my_scratch, scratch_total) != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void**>(&in->my_flags), flags_bytes) != cudaSuccess ||
            cudaMemset(in->my_flags, 0, flags_bytes) != cudaSuccess) {
            alloc_ok = false;
        }
    }
    if (alloc_ok) {
        if (cudaMalloc(reinterpret_cast<void**>(&in->my_seq), seq_bytes) != cudaSuccess ||
            cudaMemset(in->my_seq, 0, seq_bytes) != cudaSuccess) {
            alloc_ok = false;
        }
    }
    /* Synchronize the default stream before publishing pointers so async cudaMemset of my_flags
     * and my_seq completes before any cudaStreamNonBlocking stream or peer rank touches them. */
    if (alloc_ok && cudaStreamSynchronize(nullptr) != cudaSuccess) {
        alloc_ok = false;
    }
    if (!alloc_ok) {
        (void)cudaGetLastError();
        free_inst_buffers(in);
        Rendezvous& rv = rv_for(group);
        (void)rv_barrier(rv, world, /*mark_failed=*/true);
        return RAD_E_NOMEM;
    }

    Rendezvous& rv = rv_for(group);
    {
        std::lock_guard<std::mutex> lk(rv.mu);
        rv.scratch[rank] = in->my_scratch;
        rv.flags[rank]   = in->my_flags;
        rv.dev[rank]     = dev;
    }
    int rc = rv_barrier(rv, world);
    if (rc != RAD_OK) {
        free_inst_buffers(in);
        return rc;
    }

    bool peer_ok = true;
    int pi = 0;
    for (int r = 0; r < world; ++r) {
        if (r == rank) continue;
        if (!rv.scratch[r] || !rv.flags[r]) {
            peer_ok = false;
            break;
        }
        in->peer_scratch[pi] = rv.scratch[r];
        in->peer_flags[pi]   = rv.flags[r];
        ++pi;
        if (!host && rv.dev[r] != dev) {
            int can = 0;
            if (cudaDeviceCanAccessPeer(&can, dev, rv.dev[r]) != cudaSuccess || !can) {
                (void)cudaGetLastError();
                peer_ok = false;
                break;
            }
            cudaError_t pe = cudaDeviceEnablePeerAccess(rv.dev[r], 0);
            if (pe == cudaErrorPeerAccessAlreadyEnabled) {
                (void)cudaGetLastError();
            } else if (pe != cudaSuccess) {
                (void)cudaGetLastError();
                peer_ok = false;
                break;
            }
        }
    }

    rc = rv_barrier(rv, world, /*mark_failed=*/!peer_ok);
    if (rc != RAD_OK || !peer_ok) {
        free_inst_buffers(in);
        return rc != RAD_OK ? rc : RAD_E_UNSUPPORTED;
    }
    return RAD_OK;
}

struct CacheKey {
    long long group;
    int       rank, world, dtype;
    int64_t   numel;
    int       host;
    int       op; /* 0 = all_reduce / ar_rmsnorm, 1 = all_gather */
    bool operator==(const CacheKey& o) const {
        return group == o.group && rank == o.rank && world == o.world &&
               dtype == o.dtype && numel == o.numel && host == o.host && op == o.op;
    }
};

struct CacheSlot {
    CacheKey  key;
    BwArInst* in   = nullptr;
    int       refs = 0;
};

std::mutex             g_cache_mu;
std::vector<CacheSlot> g_cache;

int acquire_inst(const CacheKey& k, BwArInst** out) {
    {
        std::lock_guard<std::mutex> lk(g_cache_mu);
        for (CacheSlot& s : g_cache) {
            if (s.key == k && s.in) {
                ++s.refs;
                *out = s.in;
                return RAD_OK;
            }
        }
    }
    auto* in = new (std::nothrow) BwArInst();
    if (!in) return RAD_E_NOMEM;
    const int rc = build_inst(in, k.group, k.rank, k.world, k.numel, k.dtype, k.host);
    if (rc != RAD_OK) {
        delete in;
        return rc;
    }
    {
        std::lock_guard<std::mutex> lk(g_cache_mu);
        g_cache.push_back(CacheSlot{ k, in, 1 });
    }
    *out = in;
    return RAD_OK;
}

void sync_and_free_inst(BwArInst* in) {
    if (!in) return;
    int prev = -1;
    const bool have_prev = (cudaGetDevice(&prev) == cudaSuccess);
    if (!have_prev) (void)cudaGetLastError();
    if (in->dev >= 0 && (!have_prev || prev != in->dev)) {
        if (cudaSetDevice(in->dev) == cudaSuccess) {
            (void)cudaDeviceSynchronize();
        } else {
            (void)cudaGetLastError();
            (void)cudaDeviceSynchronize();
        }
    } else {
        (void)cudaDeviceSynchronize();
    }
    free_inst_buffers(in);
    if (have_prev && prev != in->dev) {
        (void)cudaSetDevice(prev);
    }
}

void release_inst(BwArInst* in) {
    if (!in) return;
    bool should_free = false;
    {
        std::lock_guard<std::mutex> lk(g_cache_mu);
        for (size_t i = 0; i < g_cache.size(); ++i) {
            if (g_cache[i].in == in) {
                if (--g_cache[i].refs <= 0) {
                    g_cache.erase(g_cache.begin() + static_cast<std::ptrdiff_t>(i));
                    should_free = true;
                }
                break;
            }
        }
    }
    if (should_free) {
        sync_and_free_inst(in);
        delete in;
    }
}

template <int NPEERS>
PeerPack<NPEERS> make_peer_pack(const BwArInst* in) {
    PeerPack<NPEERS> pp {};
    for (int p = 0; p < NPEERS; ++p) {
        pp.scratch[p] = in->peer_scratch[p];
        pp.flags[p]   = in->peer_flags[p];
    }
    return pp;
}

/* ================================================================== dispatch helpers */

template <int WS>
int launch_oneshot(const BwArInst* in, const void* x_data, void* y_data,
                   int64_t numel, int dt_code, cudaStream_t cs) {
    const int esize = bw_ar::dtype_esize(dt_code);
    const int64_t bytes = numel * static_cast<int64_t>(esize);
    const bool vec_geom = (bytes % 16 == 0);
    if (vec_geom && (!rad_ptr_aligned(x_data, 16) || !rad_ptr_aligned(y_data, 16))) {
        /* Reject rank-local misalignment rather than falling back to a scalar kernel with a
         * different grid block count than aligned peer ranks. */
        return RAD_E_ALIGN;
    }
    const auto peers = make_peer_pack<WS - 1>(in);
    constexpr int kThreads = 256;

    if (vec_geom) {
        const int64_t n16 = bytes / 16;
        const int64_t work_blocks = (n16 + kThreads - 1) / kThreads;
        const int nb = bw_ar::clamp_blocks(work_blocks, bw_ar::kOneShotDefaultBlocks, in->max_blocks);
        const auto* in4  = static_cast<const int4*>(x_data);
        auto*       out4 = static_cast<int4*>(y_data);
        const auto* my4  = static_cast<const int4*>(in->my_scratch);
        switch (dt_code) {
            case 0:
                bw_ar_oneshot_vec_kernel<0, WS><<<nb, kThreads, 0, cs>>>(
                    in4, out4, peers, my4, in->my_flags, in->my_seq, n16, in->slot_stride16, in->rank);
                break;
            case 1:
                bw_ar_oneshot_vec_kernel<1, WS><<<nb, kThreads, 0, cs>>>(
                    in4, out4, peers, my4, in->my_flags, in->my_seq, n16, in->slot_stride16, in->rank);
                break;
            case 2:
                bw_ar_oneshot_vec_kernel<2, WS><<<nb, kThreads, 0, cs>>>(
                    in4, out4, peers, my4, in->my_flags, in->my_seq, n16, in->slot_stride16, in->rank);
                break;
            default:
                return RAD_E_DTYPE;
        }
    } else {
        if (!rad_ptr_aligned(x_data, static_cast<size_t>(esize)) ||
            !rad_ptr_aligned(y_data, static_cast<size_t>(esize))) {
            return RAD_E_ALIGN;
        }
        const int64_t work_blocks = (numel + kThreads - 1) / kThreads;
        const int nb = bw_ar::clamp_blocks(work_blocks, bw_ar::kOneShotDefaultBlocks, in->max_blocks);
        switch (dt_code) {
            case 0:
                bw_ar_oneshot_scalar_kernel<0, WS><<<nb, kThreads, 0, cs>>>(
                    x_data, y_data, peers, in->my_scratch, in->my_flags, in->my_seq,
                    numel, in->slot_bytes, in->rank);
                break;
            case 1:
                bw_ar_oneshot_scalar_kernel<1, WS><<<nb, kThreads, 0, cs>>>(
                    x_data, y_data, peers, in->my_scratch, in->my_flags, in->my_seq,
                    numel, in->slot_bytes, in->rank);
                break;
            case 2:
                bw_ar_oneshot_scalar_kernel<2, WS><<<nb, kThreads, 0, cs>>>(
                    x_data, y_data, peers, in->my_scratch, in->my_flags, in->my_seq,
                    numel, in->slot_bytes, in->rank);
                break;
            default:
                return RAD_E_DTYPE;
        }
    }
    return bw::check_cuda(cudaGetLastError());
}

template <int WS>
int launch_twoshot(const BwArInst* in, const void* x_data, void* y_data,
                   int64_t numel, int dt_code, cudaStream_t cs) {
    const int esize = bw_ar::dtype_esize(dt_code);
    const int64_t bytes = numel * static_cast<int64_t>(esize);
    if ((bytes % 16) != 0 || bytes / 16 < WS) {
        /* Uniform geometry fallback: every rank takes the exact same path. */
        return launch_oneshot<WS>(in, x_data, y_data, numel, dt_code, cs);
    }
    if (!rad_ptr_aligned(x_data, 16) || !rad_ptr_aligned(y_data, 16)) {
        /* Never fall back to one-shot on rank-local misalignment (handshake counts differ). */
        return RAD_E_ALIGN;
    }
    const int64_t n16 = bytes / 16;
    constexpr int kThreads = 256;
    const int64_t work_blocks = (n16 / WS + kThreads - 1) / kThreads;
    const int nb = bw_ar::clamp_blocks(work_blocks, bw_ar::kTwoShotDefaultBlocks, in->max_blocks);
    const auto peers = make_peer_pack<WS - 1>(in);
    const auto* in4  = static_cast<const int4*>(x_data);
    auto*       out4 = static_cast<int4*>(y_data);
    const auto* my4  = static_cast<const int4*>(in->my_scratch);
    switch (dt_code) {
        case 0:
            bw_ar_twoshot_vec_kernel<0, WS><<<nb, kThreads, 0, cs>>>(
                in4, out4, peers, my4, in->my_flags, in->my_seq, n16, in->slot_stride16, in->rank);
            break;
        case 1:
            bw_ar_twoshot_vec_kernel<1, WS><<<nb, kThreads, 0, cs>>>(
                in4, out4, peers, my4, in->my_flags, in->my_seq, n16, in->slot_stride16, in->rank);
            break;
        case 2:
            bw_ar_twoshot_vec_kernel<2, WS><<<nb, kThreads, 0, cs>>>(
                in4, out4, peers, my4, in->my_flags, in->my_seq, n16, in->slot_stride16, in->rank);
            break;
        default:
            return RAD_E_DTYPE;
    }
    return bw::check_cuda(cudaGetLastError());
}

template <int WS>
int launch_ar_rmsnorm(const BwArInst* in, uint16_t* x, uint16_t* res, const void* w, uint16_t* y,
                      int64_t M, int64_t n, int64_t r_ld, int64_t y_ld,
                      float eps, float wadd, bool w_f32, cudaStream_t cs) {
    constexpr int kThreads = 256;
    /* Cap concurrent CTAs to kOneShotDefaultBlocks (24) so all blocks stay simultaneously
     * resident on every Blackwell SKU (e.g. RTX 5070 Ti 70 SMs) with zero grid deadlock. */
    const int nb = bw_ar::clamp_blocks(M, bw_ar::kOneShotDefaultBlocks, in->max_blocks);
    const auto peers = make_peer_pack<WS - 1>(in);
    const auto* my4  = static_cast<const int4*>(in->my_scratch);
    if (res) {
        if (w_f32) {
            bw_ar_rmsnorm_bf16_kernel<WS, true, true, kThreads><<<nb, kThreads, 0, cs>>>(
                x, res, w, y, peers, my4, in->my_flags, in->my_seq,
                M, n, r_ld, y_ld, eps, wadd, in->slot_stride16, in->rank);
        } else {
            bw_ar_rmsnorm_bf16_kernel<WS, true, false, kThreads><<<nb, kThreads, 0, cs>>>(
                x, res, w, y, peers, my4, in->my_flags, in->my_seq,
                M, n, r_ld, y_ld, eps, wadd, in->slot_stride16, in->rank);
        }
    } else {
        if (w_f32) {
            bw_ar_rmsnorm_bf16_kernel<WS, false, true, kThreads><<<nb, kThreads, 0, cs>>>(
                x, nullptr, w, y, peers, my4, in->my_flags, in->my_seq,
                M, n, r_ld, y_ld, eps, wadd, in->slot_stride16, in->rank);
        } else {
            bw_ar_rmsnorm_bf16_kernel<WS, false, false, kThreads><<<nb, kThreads, 0, cs>>>(
                x, nullptr, w, y, peers, my4, in->my_flags, in->my_seq,
                M, n, r_ld, y_ld, eps, wadd, in->slot_stride16, in->rank);
        }
    }
    return bw::check_cuda(cudaGetLastError());
}

int ar_init_impl(const RadParam* p, int n_p, int rank, int world, int host, void** out) {
    if (!out) return RAD_E_INVAL;
    *out = nullptr;
    const long long ws_param = pgeti_hi(p, n_p, "world_size", world);
    if (ws_param != world) return RAD_E_SHAPE;
    const int dt = parse_dtype_code(pgets(p, n_p, "dtype"));
    if (dt < 0) return RAD_E_DTYPE;
    const long long numel = pgeti_hi(p, n_p, "numel", 0);
    if (numel <= 0) return RAD_E_INVAL;
    const long long group = pgeti_hi(p, n_p, "tp_group", 0);
    BwArInst* in = nullptr;
    int rc = acquire_inst(CacheKey{ group, rank, world, dt, static_cast<int64_t>(numel), host, /*op=*/0 }, &in);
    if (rc != RAD_OK) return rc;
    *out = in;
    return RAD_OK;
}

int ar_gather_init_impl(const RadParam* p, int n_p, int rank, int world, int host, void** out) {
    if (!out) return RAD_E_INVAL;
    *out = nullptr;
    const long long ws_param = pgeti_hi(p, n_p, "world_size", world);
    if (ws_param != world) return RAD_E_SHAPE;
    const int dt = parse_gather_dtype_code(pgets(p, n_p, "dtype"));
    if (dt < 0) return RAD_E_DTYPE;
    const long long numel = pgeti_hi(p, n_p, "numel", 0);
    if (numel <= 0) return RAD_E_INVAL;
    const long long group = pgeti_hi(p, n_p, "tp_group", 0);
    BwArInst* in = nullptr;
    const int rc = acquire_inst(CacheKey{ group, rank, world, dt, static_cast<int64_t>(numel), host, /*op=*/1 }, &in);
    if (rc != RAD_OK) return rc;
    *out = in;
    return RAD_OK;
}

/* ================================================================== all-gather kernels */

/* 128-bit vectorized one-shot all-gather (flat concatenation when row16 == 0, or row-interleaved
 * [rows][WS][row16] with optional input spitch16 and output dpitch16). Uses __ldcv on remote peer
 * scratch slots so pinned host-mailbox SysMem parity reuse never reads stale L2 lines. */
template <int WS, bool ROWED>
__global__ __launch_bounds__(256) void bw_ar_gather_vec_kernel(
    const int4* __restrict__ in4, int4* __restrict__ out4,
    PeerPack<WS - 1> peers, const int4* __restrict__ my_scratch,
    unsigned int* __restrict__ my_flags, unsigned int* __restrict__ seq_ctrs,
    int64_t n16, int64_t row16, int64_t spitch16, int64_t dpitch16,
    size_t slot_stride16, int rank) {
    constexpr int NPEERS = WS - 1;
    const int b   = blockIdx.x;
    const int nb  = gridDim.x;
    const int tid = threadIdx.x;
    const int nt  = blockDim.x;

    __shared__ unsigned int s_seq, s_slot;
    bw_ar_seq_take(seq_ctrs, static_cast<unsigned int>(bw_ar::kMaxBlocks), s_seq, s_slot);
    const unsigned int want = 2u * s_seq;
    const int parity = static_cast<int>(s_slot);

    int64_t start = 0, end = 0;
    bw_ar::block_bounds(n16, b, nb, start, end);

    const int64_t eff_sp = (ROWED && spitch16 > 0) ? spitch16 : row16;
    const int64_t eff_dp = (ROWED && dpitch16 > 0) ? dpitch16 : (row16 * WS);

    /* Push local contribution tightly packed into every peer's scratch slot. */
    {
        const size_t push_off = peer_slot_offset_words<WS>(parity, rank, slot_stride16);
        for (int64_t k = start + tid; k < end; k += nt) {
            const int64_t src_k = (ROWED && spitch16 > 0)
                                      ? ((k / row16) * eff_sp + (k % row16))
                                      : k;
            const int4 v = in4[src_k];
#pragma unroll
            for (int p = 0; p < NPEERS; ++p) {
                (static_cast<int4*>(peers.scratch[p]) + push_off)[k] = v;
            }
        }
    }

    bw_ar_handshake<WS>(peers, my_flags, b, rank, want);

    if constexpr (!ROWED) {
        for (int64_t j = start + tid; j < end; j += nt) {
#pragma unroll
            for (int r = 0; r < WS; ++r) {
                const int4* rsrc = my_scratch + peer_slot_offset_words<WS>(parity, r, slot_stride16);
                const int4 v = (r == rank) ? in4[j] : __ldcv(&rsrc[j]);
                out4[static_cast<int64_t>(r) * n16 + j] = v;
            }
        }
    } else {
        for (int64_t j = start + tid; j < end; j += nt) {
            const int64_t ri = j / row16;
            const int64_t ci = j % row16;
            const int64_t dst_row = ri * eff_dp;
            const int64_t self_k  = (spitch16 > 0) ? (ri * eff_sp + ci) : j;
#pragma unroll
            for (int r = 0; r < WS; ++r) {
                const int4* rsrc = my_scratch + peer_slot_offset_words<WS>(parity, r, slot_stride16);
                const int4 v = (r == rank) ? in4[self_k] : __ldcv(&rsrc[j]);
                out4[dst_row + static_cast<int64_t>(r) * row16 + ci] = v;
            }
        }
    }
}

/* Byte-exact fallback one-shot all-gather for arbitrary element counts, row widths, or alignment. */
template <int WS>
__global__ __launch_bounds__(256) void bw_ar_gather_bytes_kernel(
    const uint8_t* __restrict__ in_b, uint8_t* __restrict__ out_b,
    PeerPack<WS - 1> peers, const uint8_t* __restrict__ my_scratch,
    unsigned int* __restrict__ my_flags, unsigned int* __restrict__ seq_ctrs,
    int64_t total_b, int64_t row_b, int64_t spitch_b, int64_t dpitch_b,
    size_t slot_stride_b, int rank) {
    constexpr int NPEERS = WS - 1;
    const int b   = blockIdx.x;
    const int nb  = gridDim.x;
    const int tid = threadIdx.x;
    const int nt  = blockDim.x;

    __shared__ unsigned int s_seq, s_slot;
    bw_ar_seq_take(seq_ctrs, static_cast<unsigned int>(bw_ar::kMaxBlocks), s_seq, s_slot);
    const unsigned int want = 2u * s_seq;
    const int parity = static_cast<int>(s_slot);

    int64_t lo16 = 0, hi16 = 0;
    bw_ar::block_bounds((total_b + 15) / 16, b, nb, lo16, hi16);
    const int64_t start = lo16 * 16;
    const int64_t end   = (hi16 * 16 < total_b) ? (hi16 * 16) : total_b;

    uint8_t* ps[NPEERS];
    const size_t push_off = peer_slot_offset_words<WS>(parity, rank, slot_stride_b);
#pragma unroll
    for (int p = 0; p < NPEERS; ++p) {
        ps[p] = static_cast<uint8_t*>(peers.scratch[p]) + push_off;
    }

    const int64_t eff_sp = (row_b > 0 && spitch_b > 0) ? spitch_b : row_b;
    const int64_t eff_dp = (row_b > 0 && dpitch_b > 0) ? dpitch_b : (row_b * WS);

    for (int64_t k = start + tid; k < end; k += nt) {
        const int64_t src_k = (row_b > 0 && spitch_b > 0)
                                  ? ((k / row_b) * eff_sp + (k % row_b))
                                  : k;
        const uint8_t v = in_b[src_k];
#pragma unroll
        for (int p = 0; p < NPEERS; ++p) ps[p][k] = v;
    }

    bw_ar_handshake<WS>(peers, my_flags, b, rank, want);

    const uint8_t* peer_src[WS];
#pragma unroll
    for (int r = 0; r < WS; ++r) {
        peer_src[r] = (r == rank)
                          ? in_b
                          : (my_scratch + peer_slot_offset_words<WS>(parity, r, slot_stride_b));
    }

    if (row_b <= 0) {
        for (int64_t j = start + tid; j < end; j += nt) {
#pragma unroll
            for (int r = 0; r < WS; ++r) {
                const uint8_t v = (r == rank) ? in_b[j] : __ldcv(&peer_src[r][j]);
                out_b[static_cast<int64_t>(r) * total_b + j] = v;
            }
        }
    } else {
        for (int64_t j = start + tid; j < end; j += nt) {
            const int64_t ri = j / row_b;
            const int64_t ci = j % row_b;
            const int64_t dst_row = ri * eff_dp;
            const int64_t self_k  = (spitch_b > 0) ? (ri * eff_sp + ci) : j;
#pragma unroll
            for (int r = 0; r < WS; ++r) {
                const uint8_t v = (r == rank) ? in_b[self_k] : __ldcv(&peer_src[r][j]);
                out_b[dst_row + static_cast<int64_t>(r) * row_b + ci] = v;
            }
        }
    }
}

template <int WS>
int launch_all_gather(const BwArInst* in, const void* x_data, void* y_data,
                      int64_t numel, int esize, int64_t row, int64_t spitch, int64_t dpitch,
                      cudaStream_t cs) {
    constexpr int kThreads = 256;
    const int64_t total_b  = numel * static_cast<int64_t>(esize);
    const int64_t row_b    = row * static_cast<int64_t>(esize);
    const int64_t spitch_b = spitch * static_cast<int64_t>(esize);
    const int64_t dpitch_b = dpitch * static_cast<int64_t>(esize);

    /* Compute block count purely from rank-invariant total_b so all ranks enter the exact same
     * per-block handshake grid regardless of local pointer alignment. */
    const int64_t work_units = (total_b + 15) / 16;
    const int64_t work_blocks = (work_units + kThreads - 1) / kThreads;
    const int nb = bw_ar::clamp_blocks(work_blocks, bw_ar::kOneShotDefaultBlocks, in->max_blocks);
    const auto peers = make_peer_pack<WS - 1>(in);

    const bool vec_geom = (total_b % 16) == 0 && (row_b % 16) == 0 &&
                          (spitch_b % 16) == 0 && (dpitch_b % 16) == 0;
    if (vec_geom && rad_ptr_aligned(x_data, 16) && rad_ptr_aligned(y_data, 16)) {
        if (row_b <= 0) {
            bw_ar_gather_vec_kernel<WS, false><<<nb, kThreads, 0, cs>>>(
                static_cast<const int4*>(x_data), static_cast<int4*>(y_data),
                peers, static_cast<const int4*>(in->my_scratch),
                in->my_flags, in->my_seq,
                total_b / 16, 0, 0, 0,
                in->slot_stride16, in->rank);
        } else {
            bw_ar_gather_vec_kernel<WS, true><<<nb, kThreads, 0, cs>>>(
                static_cast<const int4*>(x_data), static_cast<int4*>(y_data),
                peers, static_cast<const int4*>(in->my_scratch),
                in->my_flags, in->my_seq,
                total_b / 16, row_b / 16, spitch_b / 16, dpitch_b / 16,
                in->slot_stride16, in->rank);
        }
    } else {
        bw_ar_gather_bytes_kernel<WS><<<nb, kThreads, 0, cs>>>(
            static_cast<const uint8_t*>(x_data), static_cast<uint8_t*>(y_data),
            peers, static_cast<const uint8_t*>(in->my_scratch),
            in->my_flags, in->my_seq,
            total_b, row_b, spitch_b, dpitch_b,
            in->slot_stride16 * 16u, in->rank);
    }
    return bw::check_cuda(cudaGetLastError());
}

int ar_rmsnorm_init_impl(const RadParam* p, int n_p, int rank, int world, int host, void** out) {
    if (!out) return RAD_E_INVAL;
    *out = nullptr;
    const long long ws_param = pgeti_hi(p, n_p, "world_size", world);
    if (ws_param != world) return RAD_E_SHAPE;
    if (world != 2 && world != 3 && world != 4 && world != 8) return RAD_E_SHAPE;
    const long long M = pgeti_hi(p, n_p, "M", 0);
    const long long K = pgeti_hi(p, n_p, "n", 0);
    if (M <= 0 || K <= 0 || (K % 8) != 0 || M > LLONG_MAX / K) return RAD_E_SHAPE;
    const int dt = parse_dtype_code(pgets(p, n_p, "dtype"));
    if (dt != 0) return RAD_E_DTYPE;
    const long long wire = pgeti_hi(p, n_p, "wire", 0);
    if (wire != 0) return RAD_E_UNSUPPORTED;
    const long long group = pgeti_hi(p, n_p, "tp_group", 0);
    BwArInst* in = nullptr;
    const int rc = acquire_inst(CacheKey{ group, rank, world, 0 /* bf16 */, static_cast<int64_t>(M * K), host, /*op=*/0 }, &in);
    if (rc != RAD_OK) return rc;
    *out = in;
    return RAD_OK;
}

int ar_launch_common(const RadArgs* a, RadStream s, bool prefer_twoshot) {
    const auto* in = static_cast<const BwArInst*>(a ? a->instance : nullptr);
    if (!in) return RAD_E_STATE;
    const RadTensor* x = rad_arg_in(a, 0);
    const RadTensor* y = rad_arg_in(a, 1); /* optional: absent means in-place */
    if (!x) return RAD_E_INVAL;
    const int dt_code = tensor_dtype_code(x->dtype);
    if (dt_code < 0 || dt_code != in->dtype) return RAD_E_DTYPE;
    if (y && y->dtype != x->dtype) return RAD_E_DTYPE;
    if (!rad_tensor_is_contiguous(x) || (y && !rad_tensor_is_contiguous(y))) return RAD_E_STRIDE;

    const int64_t numel = rad_tensor_numel(x);
    if (numel <= 0 || numel > in->max_numel) return RAD_E_SHAPE;
    if (y && rad_tensor_numel(y) != numel) return RAD_E_SHAPE;

    void* dst = y ? y->data : x->data;
    bw::drain_stale_error("bw_all_reduce");
    cudaStream_t cs = bw::to_cuda_stream(s);

    if (prefer_twoshot) {
        switch (in->world) {
            case 4:  return launch_twoshot<4>(in, x->data, dst, numel, dt_code, cs);
            case 8:  return launch_twoshot<8>(in, x->data, dst, numel, dt_code, cs);
            default: break;
        }
    }
    switch (in->world) {
        case 2:  return launch_oneshot<2>(in, x->data, dst, numel, dt_code, cs);
        case 3:  return launch_oneshot<3>(in, x->data, dst, numel, dt_code, cs);
        case 4:  return launch_oneshot<4>(in, x->data, dst, numel, dt_code, cs);
        case 8:  return launch_oneshot<8>(in, x->data, dst, numel, dt_code, cs);
        default: return RAD_E_SHAPE;
    }
}

}  /* namespace */

/* ================================================================== C ABI entry points */

extern "C" {

int bw_rad_ar_init(const RadParam* p, int n_p, int rank, int world, void** out) {
    return ar_init_impl(p, n_p, rank, world, /*host=*/0, out);
}

int bw_rad_ar_host_init(const RadParam* p, int n_p, int rank, int world, void** out) {
    return ar_init_impl(p, n_p, rank, world, /*host=*/1, out);
}

int bw_rad_ar_gather_init(const RadParam* p, int n_p, int rank, int world, void** out) {
    return ar_gather_init_impl(p, n_p, rank, world, /*host=*/0, out);
}

int bw_rad_ar_gather_host_init(const RadParam* p, int n_p, int rank, int world, void** out) {
    return ar_gather_init_impl(p, n_p, rank, world, /*host=*/1, out);
}

int bw_rad_ar_rmsnorm_init(const RadParam* p, int n_p, int rank, int world, void** out) {
    return ar_rmsnorm_init_impl(p, n_p, rank, world, /*host=*/0, out);
}

int bw_rad_ar_rmsnorm_host_init(const RadParam* p, int n_p, int rank, int world, void** out) {
    return ar_rmsnorm_init_impl(p, n_p, rank, world, /*host=*/1, out);
}

void bw_rad_ar_fini(void* state) {
    release_inst(static_cast<BwArInst*>(state));
}

void bw_ar_shutdown(void) {
    std::vector<BwArInst*> leftover;
    {
        std::lock_guard<std::mutex> lk(g_cache_mu);
        for (CacheSlot& s : g_cache) {
            if (s.in) leftover.push_back(s.in);
        }
        g_cache.clear();
    }
    for (BwArInst* in : leftover) {
        sync_and_free_inst(in);
        delete in;
    }
}

int bw_rad_all_reduce_oneshot(const RadArgs* a, RadStream s) {
    return ar_launch_common(a, s, /*prefer_twoshot=*/false);
}

int bw_rad_all_reduce_twoshot(const RadArgs* a, RadStream s) {
    return ar_launch_common(a, s, /*prefer_twoshot=*/true);
}

int bw_rad_all_gather(const RadArgs* a, RadStream s) {
    const auto* in = static_cast<const BwArInst*>(a ? a->instance : nullptr);
    if (!in) return RAD_E_STATE;
    if (!a || a->n_t < 2) return RAD_E_INVAL;
    const RadTensor* x = rad_arg_in(a, 0);
    const RadTensor* y = rad_arg_in(a, 1);
    if (!x || !y) return RAD_E_INVAL;
    if (x->data == y->data) return RAD_E_INVAL;

    const int x_eb = gather_tensor_elem_bytes(x->dtype);
    if (x_eb <= 0 || x_eb != in->esize || y->dtype != x->dtype) return RAD_E_DTYPE;

    const int64_t esize = static_cast<int64_t>(in->esize);
    const int64_t numel = rad_tensor_numel(x);
    if (numel <= 0 || numel > in->max_numel) return RAD_E_SHAPE;
    if (numel > (INT64_MAX / esize) / in->world || rad_tensor_numel(y) != numel * in->world)
        return RAD_E_SHAPE;

    const int64_t row = rad_args_geti_or(a, "row", 0);
    if (row < 0 || (row > 0 && (numel % row) != 0)) return RAD_E_SHAPE;

    int64_t spitch = 0;
    if (!rad_tensor_is_contiguous(x)) {
        if (row <= 0 || x->rank != 2 || x->stride[1] != 1 || x->shape[1] != row ||
            x->stride[0] < row || x->stride[0] > INT64_MAX / esize)
            return RAD_E_STRIDE;
        spitch = x->stride[0];
    }
    int64_t dpitch = 0;
    if (!rad_tensor_is_contiguous(y)) {
        if (row <= 0 || y->rank != 2 || y->stride[1] != 1 ||
            y->shape[1] != row * in->world || y->stride[0] < row * in->world ||
            y->stride[0] > INT64_MAX / esize)
            return RAD_E_STRIDE;
        dpitch = y->stride[0];
    }

    /* Wrap-safe and overflow-safe guard against partial byte-range overlap between x and y. */
    const int64_t n_rows = (row > 0) ? (numel / row) : 1;
    int64_t x_span = 0;
    if (spitch > 0) {
        if (n_rows > 1 && (n_rows - 1) > (INT64_MAX / esize - row) / spitch) return RAD_E_SHAPE;
        x_span = ((n_rows - 1) * spitch + row) * esize;
    } else {
        x_span = numel * esize;
    }
    int64_t y_span = 0;
    if (dpitch > 0) {
        const int64_t out_row = row * in->world;
        if (n_rows > 1 && (n_rows - 1) > (INT64_MAX / esize - out_row) / dpitch) return RAD_E_SHAPE;
        y_span = ((n_rows - 1) * dpitch + out_row) * esize;
    } else {
        y_span = (numel * in->world) * esize;
    }
    const auto xb = reinterpret_cast<uintptr_t>(x->data);
    const auto yb = reinterpret_cast<uintptr_t>(y->data);
    const bool overlap = (xb <= yb) ? (yb - xb < static_cast<uintptr_t>(x_span))
                                    : (xb - yb < static_cast<uintptr_t>(y_span));
    if (overlap) return RAD_E_INVAL;

    bw::drain_stale_error("bw_all_gather");
    cudaStream_t cs = bw::to_cuda_stream(s);
    switch (in->world) {
        case 2: return launch_all_gather<2>(in, x->data, y->data, numel, in->esize, row, spitch, dpitch, cs);
        case 3: return launch_all_gather<3>(in, x->data, y->data, numel, in->esize, row, spitch, dpitch, cs);
        case 4: return launch_all_gather<4>(in, x->data, y->data, numel, in->esize, row, spitch, dpitch, cs);
        case 8: return launch_all_gather<8>(in, x->data, y->data, numel, in->esize, row, spitch, dpitch, cs);
        default: return RAD_E_SHAPE;
    }
}

int bw_rad_ar_rmsnorm(const RadArgs* a, RadStream s) {
    const auto* in = static_cast<const BwArInst*>(a ? a->instance : nullptr);
    if (!in) return RAD_E_STATE;
    if (rad_args_geti_or(a, "wire", 0) != 0) return RAD_E_UNSUPPORTED;
    if (in->dtype != 0) return RAD_E_DTYPE;

    const RadTensor* x   = rad_arg_in(a, 0);
    const RadTensor* res = rad_arg_in(a, 1); /* optional */
    const RadTensor* w   = rad_arg_in(a, 2);
    const RadTensor* y   = rad_arg_in(a, 3);
    if (!x || !w || !y) return RAD_E_INVAL;
    if (x->dtype != RAD_BF16 || y->dtype != RAD_BF16 || (res && res->dtype != RAD_BF16))
        return RAD_E_DTYPE;
    if (w->dtype != RAD_F32 && w->dtype != RAD_BF16)
        return RAD_E_DTYPE;
    if (!rad_ptr_aligned(x->data, 16)) return RAD_E_ALIGN;
    if (!rad_tensor_is_contiguous(w)) return RAD_E_STRIDE;
    if (x->rank != 2 || y->rank != 2) return RAD_E_SHAPE;

    const int64_t M = x->shape[0];
    const int64_t K = x->shape[1];
    if (M < 1 || K < 1 || (K % 8) != 0) return RAD_E_SHAPE;
    if (M > in->max_numel / K) return RAD_E_SHAPE;
    if (rad_tensor_numel(w) != K) return RAD_E_SHAPE;
    if (y->shape[0] != M || y->shape[1] != K) return RAD_E_SHAPE;
    if (res && (res->rank != 2 || res->shape[0] != M || res->shape[1] != K)) return RAD_E_SHAPE;

    if (x->stride[1] != 1 || x->stride[0] != K) return RAD_E_STRIDE;
    if (y->stride[1] != 1 || y->stride[0] < K) return RAD_E_STRIDE;
    if (y->data == x->data && y->stride[0] != K) return RAD_E_STRIDE;
    if (res && (res->stride[1] != 1 || res->stride[0] < K)) return RAD_E_STRIDE;
    if (res && res->data == x->data) return RAD_E_INVAL;
    if (res && y->data == res->data && y->stride[0] != res->stride[0]) return RAD_E_STRIDE;

    const float eps  = static_cast<float>(rad_args_getf_or(a, "eps", 1e-6));
    const float wadd = static_cast<float>(rad_args_getf_or(a, "wadd", 0.0));
    if (!std::isfinite(eps) || eps < 0.0f || !std::isfinite(wadd)) return RAD_E_INVAL;

    const int64_t r_ld = res ? res->stride[0] : 0;
    const int64_t y_ld = y->stride[0];

    bw::drain_stale_error("bw_ar_rmsnorm");
    cudaStream_t cs = bw::to_cuda_stream(s);
    auto* xp = static_cast<uint16_t*>(x->data);
    auto* rp = res ? static_cast<uint16_t*>(res->data) : nullptr;
    auto* yp = static_cast<uint16_t*>(y->data);
    const bool w_f32 = (w->dtype == RAD_F32);

    switch (in->world) {
        case 2:  return launch_ar_rmsnorm<2>(in, xp, rp, w->data, yp, M, K, r_ld, y_ld, eps, wadd, w_f32, cs);
        case 3:  return launch_ar_rmsnorm<3>(in, xp, rp, w->data, yp, M, K, r_ld, y_ld, eps, wadd, w_f32, cs);
        case 4:  return launch_ar_rmsnorm<4>(in, xp, rp, w->data, yp, M, K, r_ld, y_ld, eps, wadd, w_f32, cs);
        case 8:  return launch_ar_rmsnorm<8>(in, xp, rp, w->data, yp, M, K, r_ld, y_ld, eps, wadd, w_f32, cs);
        default: return RAD_E_SHAPE;
    }
}

}  /* extern "C" */
