/* lq_tcq_gpu.cu -- GPTQ over a trellis grid on NVIDIA CUDA GPUs (Blackwell sm_120+). See lq_gpu.h.
 *
 * One CTA (thread block) is one run of tcq_rows rows, and takes a 128-column block's columns in
 * order as the host loop does (lq_gptq.cpp, gptq_quantise_tcq): for each column the seam window's
 * free Viterbi, the tail-biting search from and to its state, the codes, the decoded values, the
 * errors and their feedback into the block's later columns. A second kernel applies the block's
 * errors to the columns after it (gptq_tail's arithmetic). The host chooses the next block's dyn=1
 * scales from its columns while the card finishes the rest of the tail.
 *
 * The states are spread so the threads holding a group hold all its predecessors: state
 * st = q + t * Q with Q = 2^(L-k), t < 2^k, the group q's t-th, sits with q's lanes (one, or for
 * the wide codes a few adjacent ones, each with a share of t). A step is then each group's
 * cheapest predecessor (within a thread or across its warp lanes via __shfl_xor_sync), one
 * barrier, and each state's cost from its own group's cheapest, read from shared memory.
 *
 * Compiled with --fmad=false --ftz=false --prec-div=true --prec-sqrt=true to match libquant's
 * host -ffp-contract=off -fno-fast-math numerics bit for bit.
 */
#include "lq_gpu.h"
#include "lq_gptq.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

namespace lq {

namespace {

std::vector<int>& devices() {
    static std::vector<int> d;
    return d;
}

/* tcq_viterbi's cost of a state no path may start in. */
constexpr float kUnreached = 3.0e38f;
constexpr int   kWarpSize = 32;

/* Everything one block launch reads, for the device's rows [0, nl). */
struct TcqArgs {
    float*         w;       /* [nl, K] the weight as the loop has left it */
    int32_t*       codes;   /* [nl, K] */
    float*         err;     /* [nl, 128] this block's errors, or null without a Hessian */
    const float*   u;       /* [K, K] the factor, or null */
    const float*   lut;     /* [2^L] the states' values */
    const float*   s;       /* [nl] the scale each row's values take in this block */
    const float*   rt;      /* [nl] tcq_rb's ratio, or null */
    uint8_t*       back;    /* per run, [rows, Q] each group's cheapest predecessor */
    int64_t        K, nl, b0, b1;
    int            T;
    bool           fused;   /* tcq_rb's rounding of the exact product (a computed code) */
};

/* A thread's E states' table values. With PACK=1 they sit four to a register as int8
 * (the table holds integers in -127..127); with PACK=2 two int16 a register (tcq_code=mad16);
 * with PACK=0 one float a state. */
template <int E, int PACK>
struct Lut {
    static_assert(PACK == 0 || (PACK == 1 && E % 4 == 0) || (PACK == 2 && E % 2 == 0),
                  "Lut packing requires E divisible by 4 (int8) or 2 (int16)");
    static constexpr int NP = PACK == 2 ? E / 2 : PACK ? E / 4 : 1;
    float    f[PACK ? 1 : E];
    uint32_t p[NP];
    __device__ __forceinline__ void set(int e, float v) {
        if constexpr (PACK == 2) {
            const uint32_t b = (uint32_t)(uint16_t)(int16_t)(int)v;
            if (e % 2 == 0) p[e / 2] = b;
            else p[e / 2] |= b << 16;
        } else if constexpr (PACK == 1) {
            const uint32_t b = (uint32_t)(uint8_t)(int8_t)(int)v;
            if (e % 4 == 0) p[e / 4] = b;
            else p[e / 4] |= b << (8 * (e % 4));
        } else {
            f[e] = v;
        }
    }
    __device__ __forceinline__ float at(int e) const {
        if constexpr (PACK == 2) return (float)(int16_t)(p[e / 2] >> (16 * (e % 2)));
        else if constexpr (PACK == 1) return (float)(int8_t)(p[e / 4] >> (8 * (e % 4)));
        else return f[e];
    }
};

/* (cost, state) a is cheaper than b: the lower cost, a NaN above every number, then the lower
 * state. A total order, so any reduction order finds tcq_viterbi's state. */
__device__ __forceinline__ bool cheaper(float ac, int ai, float bc, int bi) {
    const bool an = ac != ac, bn = bc != bc;
    if (an != bn) return bn;
    if (an) return ai < bi;
    return ac < bc || (ac == bc && ai < bi);
}

/* One run's block of columns for 2^L states and KB-bit codes: M groups a thread, SH lanes a group,
 * the table packed or not, HR tcq_rb, NB the groups' cheapest held in one SMEM buffer or two (one:
 * a second barrier a step, for the state counts whose two do not fit). The geometry is
 * compile-time, so a state's SMEM address is an immediate offset from the thread's. */
template <int L, int KB, int M, int SH, int PACK, bool HR, int NB = 2>
__global__ void __launch_bounds__((1 << (L - KB)) * SH / M) tcq_block(TcqArgs a) {
    /* SH lanes share a group's predecessors, BT each; a thread holds M groups' worth. */
    constexpr int B = 1 << KB, Q = 1 << (L - KB), TH = Q * SH / M, BT = B / SH, E = M * BT;
    constexpr int G = TH / SH;                    /* groups a slot of the thread's */
    static_assert(SH >= 1 && SH <= kWarpSize && (SH & (SH - 1)) == 0,
                  "SH must be a power of 2 <= 32 so all sharing lanes stay in one warp");
    static_assert(TH >= kWarpSize && TH <= 1024 && TH % kWarpSize == 0,
                  "TH must be a positive multiple of warpSize (32) up to 1024");
    static_assert(TH / kWarpSize <= 32, "redc/redi hold at most 32 warp partials");
    /* The group of state st is st >> KB; it splits into the thread's part and a constant when
     * G and Q are multiples of B. */
    constexpr bool split = G % B == 0 && Q % B == 0;
    extern __shared__ float smem[];
    const int j = (int)threadIdx.x, gj = j / SH, hj = j % SH;
    const int64_t K = a.K;
    float* bestl = smem;                          /* [NB][Q] */
    float* xs = bestl + NB * Q;                   /* [T] the column */
    float* ss = xs + a.T;                         /* [T] */
    float* rs = ss + a.T;                         /* [T] */
    float* es = rs + a.T;                         /* [T] the rows' errors */
    int* path = (int*)(es + a.T);                 /* [T] */
    float* redc = (float*)(path + a.T);           /* [32] */
    int* redi = (int*)(redc + 32);                /* [32] */

    const int64_t n0 = (int64_t)blockIdx.x * a.T;
    const int n = (int)(a.nl - n0 < a.T ? a.nl - n0 : a.T);
    uint8_t* back = a.back + (size_t)blockIdx.x * (size_t)a.T * (size_t)Q;
    constexpr int c = (L + KB - 1) / KB;
    const int h = 8 * c < n / 2 ? 8 * c : n / 2;
    /* The thread's state e: group gj + (e / BT) * G, predecessor hj * BT + e % BT. */
    auto state = [&](int e) { return gj + (e / BT) * G + (hj * BT + e % BT) * Q; };
    auto group = [&](int e) {
        if constexpr (split)
            return (gj >> KB) + hj * BT * (Q / B) + ((e / BT) * G + (e % BT) * Q) / B;
        else
            return state(e) >> KB;
    };

    Lut<E, PACK> lv;
#pragma unroll
    for (int e = 0; e < E; ++e) lv.set(e, __ldg(&a.lut[state(e)]));
    float cost[E];
    int buf = 0;

    /* A state's value in row r: s * lut, or under tcq_rb s * rint(lut * rt) (a computed code's
     * rounding of the exact product, rb_round). Explicit __fmaf_rn keeps fused semantics under
     * --fmad=false while non-fused products remain unfused IEEE mul + rintf. */
    auto value = [&](int e, float s, float rt) {
        return s * (HR ? (a.fused ? __fmaf_rn(lv.at(e), rt, 12582912.0f) - 12582912.0f
                                  : rintf(lv.at(e) * rt))
                       : lv.at(e));
    };
    /* Row r's first costs: from any state (start < 0), or from predecessor state `start`. */
    auto first = [&](int r, int start) {
        const float x = xs[r], s = ss[r], rt = HR ? rs[r] : 0.0f;
#pragma unroll
        for (int e = 0; e < E; ++e) {
            const float d = x - value(e, s, rt);
            cost[e] = start < 0 || group(e) == (start & (Q - 1)) ? d * d : kUnreached;
        }
    };
    /* One trellis step into row r (tcq_step): each group's cheapest predecessor, the first on a
     * tie, into SMEM and `from`; then each state's squared error plus its group's cheapest.
     * Shared by SH lanes, the first scans from its first predecessor as tcq_step does, the others
     * from +inf, which no cost is below, and the lanes combine in predecessor order taking the
     * later only when strictly cheaper: the first of the lowest, as one scan would find. */
    auto step = [&](int r, uint8_t* from) {
        float* bl = bestl + (NB == 2 ? buf : 0) * Q;
        /* one buffer: every thread has read the last step's before any writes this one's */
        if constexpr (NB == 1) __syncthreads();
        /* A packed table is unpacked where it is used: hoisted out of the row loop it would hold
         * a register a state again. */
        if constexpr (PACK) {
#pragma unroll
            for (int q = 0; q < Lut<E, PACK>::NP; ++q) asm volatile("" : "+r"(lv.p[q]));
        }
#pragma unroll
        for (int m = 0; m < M; ++m) {
            float b = SH == 1 || hj == 0 ? cost[m * BT] : __int_as_float(0x7f800000);
            int bt = SH == 1 || hj == 0 ? 0 : -1;
#pragma unroll
            for (int t = SH == 1 ? 1 : 0; t < BT; ++t) {
                const bool lt = cost[m * BT + t] < b;
                b = lt ? cost[m * BT + t] : b;
                bt = lt ? hj * BT + t : bt;
            }
            if constexpr (SH > 1) {
#pragma unroll
                for (int o = 1; o < SH; o <<= 1) {
                    const float ob = __shfl_xor_sync(0xffffffffu, b, o);
                    const int obt = __shfl_xor_sync(0xffffffffu, bt, o);
                    const bool hi = (j & o) != 0;
                    const float lb = hi ? ob : b, hb = hi ? b : ob;
                    const int lt = hi ? obt : bt, ht = hi ? bt : obt;
                    b = hb < lb ? hb : lb;
                    bt = hb < lb ? ht : lt;
                }
            }
            if (SH == 1 || hj == 0) {
                bl[gj + m * G] = b;
                from[gj + m * G] = (uint8_t)bt;
            }
        }
        __syncthreads();
        const float x = xs[r], s = ss[r], rt = HR ? rs[r] : 0.0f;
#pragma unroll
        for (int e = 0; e < E; ++e) {
            const float d = x - value(e, s, rt);
            cost[e] = d * d + bl[group(e)];
        }
        buf ^= 1;
    };
    auto prev = [&](int st, int r) {
        const int q = st >> KB;
        return q + (int)back[(size_t)r * Q + q] * Q;
    };

    for (int64_t i = a.b0; i < a.b1; ++i) {
        for (int r = j; r < n; r += TH) {
            xs[r] = a.w[(n0 + r) * K + i];
            ss[r] = a.s[n0 + r];
            if constexpr (HR) rs[r] = a.rt[n0 + r];
        }
        __syncthreads();

        /* The seam: the best free path over the run's last h rows then its first h, and its
         * state at the seam (grid_tcq_run). Window row ii is run row ii < h ? n - h + ii : ii - h. */
        first(n - h, -1);
        for (int ii = 1; ii < 2 * h; ++ii)
            step(ii < h ? n - h + ii : ii - h, back + (size_t)ii * Q);
        {
            float bc = cost[0];
            int bi = state(0);
#pragma unroll
            for (int e = 1; e < E; ++e)
                if (cheaper(cost[e], state(e), bc, bi)) { bc = cost[e]; bi = state(e); }
#pragma unroll
            for (int o = kWarpSize / 2; o > 0; o >>= 1) {
                const float oc = __shfl_xor_sync(0xffffffffu, bc, o);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (cheaper(oc, oi, bc, bi)) { bc = oc; bi = oi; }
            }
            if ((j & (kWarpSize - 1)) == 0) {
                redc[j / kWarpSize] = bc;
                redi[j / kWarpSize] = bi;
            }
            /* tcq_viterbi scans from state 0 and moves only to a strictly lower cost, so a NaN at
             * state 0 keeps it; state 0 is thread 0's e = 0. */
            const bool nan0 = j == 0 && cost[0] != cost[0];
            __syncthreads();
            if (j == 0) {
                for (int wv = 1; wv < TH / kWarpSize; ++wv)
                    if (cheaper(redc[wv], redi[wv], bc, bi)) { bc = redc[wv]; bi = redi[wv]; }
                int st = nan0 ? 0 : bi;
                for (int r = 2 * h - 1; r >= h; --r) st = prev(st, r);
                path[0] = st;
            }
            __syncthreads();
        }
        const int seam = path[0];
        __syncthreads();

        /* The run, from and to the seam's state. */
        first(0, seam);
        for (int r = 1; r < n; ++r) step(r, back + (size_t)r * Q);
        __syncthreads();
        if (j == 0) {
            int st = seam;
            path[n - 1] = st;
            for (int r = n - 1; r > 0; --r) {
                st = prev(st, r);
                path[r - 1] = st;
            }
        }
        __syncthreads();

        for (int r = j; r < n; r += TH) {
            const int st = path[r];
            const float v = __ldg(&a.lut[st]);
            const float dq = (HR ? (a.fused ? __fmaf_rn(v, rs[r], 12582912.0f) - 12582912.0f
                                            : rintf(v * rs[r]))
                                 : v) * ss[r];
            a.codes[(n0 + r) * K + i] = st & (B - 1);
            a.w[(n0 + r) * K + i] = dq;
            if (a.u) {
                const float e = __fdiv_rn(xs[r] - dq, a.u[i * K + i]);
                a.err[(n0 + r) * 128 + (i - a.b0)] = e;
                es[r] = e;
            }
        }
        __syncthreads();
        if (a.u && i + 1 < a.b1) {
            const int cols = (int)(a.b1 - i - 1);
            const float* ur = a.u + i * K + i + 1;
            for (int x = j; x < n * cols; x += TH) {
                const int r = x / cols, cc = x % cols;
                float* p = a.w + (n0 + r) * K + i + 1 + cc;
                *p = *p - es[r] * ur[cc];
            }
        }
        __syncthreads();
    }
}

/* gptq_tail on the card: w[r][j] -= e[r][t] * u[b0 + t][j] for t < nb, j over [j0, j1), each
 * element's terms one at a time in ascending t, a product then a subtraction.
 * Rows map to blockIdx.x (up to 2^31-1 blocks for stacked MoE tensors on 96 GB cards) and columns
 * map to blockIdx.y (up to 65535 * 256 = 16.7M columns). */
constexpr int kTailRows = 32, kTailCols = 256;
__global__ void __launch_bounds__(kTailCols) tcq_tail(float* __restrict__ w,
                                                      const float* __restrict__ err,
                                                      const float* __restrict__ u,
                                                      int64_t K, int64_t nl, int64_t j0, int64_t j1,
                                                      int64_t b0, int nb) {
    __shared__ float e[kTailRows][128];
    const int64_t r0 = (int64_t)blockIdx.x * kTailRows;
    const int rows = (int)(nl - r0 < kTailRows ? nl - r0 : kTailRows);
    for (int x = (int)threadIdx.x; x < kTailRows * 128; x += kTailCols) {
        const int r = x / 128, t = x % 128;
        e[r][t] = r < rows && t < nb ? err[(r0 + r) * 128 + t] : 0.0f;
    }
    __syncthreads();
    const int64_t jj = j0 + (int64_t)blockIdx.y * kTailCols + threadIdx.x;
    if (jj >= j1) return;
    float acc[kTailRows];
#pragma unroll
    for (int r = 0; r < kTailRows; ++r) acc[r] = r < rows ? w[(r0 + r) * K + jj] : 0.0f;
    for (int t = 0; t < nb; ++t) {
        const float ut = __ldg(&u[(b0 + t) * K + jj]);
#pragma unroll
        for (int r = 0; r < kTailRows; ++r) acc[r] = acc[r] - e[r][t] * ut;
    }
#pragma unroll
    for (int r = 0; r < kTailRows; ++r)
        if (r < rows) w[(r0 + r) * K + jj] = acc[r];
}

using BlockKernel = void (*)(TcqArgs);

/* The forms built for CUDA (all have TH a multiple of 32 and SH <= 32). `wide`: the forms for a
 * code whose values pass int8 (tcq_code=mad16), the table packed two int16 a register. */
struct Form { int L, k; BlockKernel plain, rb; int threads, nb; bool wide; };
#define LQ_FORM(l, kb, m, sh, pack)                                                              \
    { l, kb, tcq_block<l, kb, m, sh, pack, false>, tcq_block<l, kb, m, sh, pack, true>,          \
      (1 << (l - kb)) * sh / m, 2, (pack) == 2 }
#define LQ_FORM1(l, kb, m, sh, pack)                                                             \
    { l, kb, tcq_block<l, kb, m, sh, pack, false, 1>,                                            \
      tcq_block<l, kb, m, sh, pack, true, 1>, (1 << (l - kb)) * sh / m, 1, (pack) == 2 }
const Form kForms[] = {
    LQ_FORM(10, 2, 1, 1, 0), LQ_FORM(10, 3, 2, 1, 0), LQ_FORM(10, 4, 1, 1, 0),
    LQ_FORM(10, 5, 1, 1, 0),
    LQ_FORM(12, 2, 4, 1, 0), LQ_FORM(12, 3, 2, 1, 0), LQ_FORM(12, 4, 1, 1, 0),
    LQ_FORM(12, 5, 1, 1, 0), LQ_FORM(12, 6, 1, 2, 0), LQ_FORM(12, 7, 1, 8, 0),
    LQ_FORM(14, 2, 8, 1, 0), LQ_FORM(14, 3, 4, 1, 0), LQ_FORM(14, 4, 2, 1, 0),
    LQ_FORM(14, 5, 1, 1, 0), LQ_FORM(14, 6, 1, 2, 0), LQ_FORM(14, 7, 1, 2, 1),
    /* 2^15 and 2^16 states: packed int8 table keeps register pressure low at 1024 threads/CTA. */
    LQ_FORM1(15, 2, 8, 1, 1), LQ_FORM1(16, 3, 8, 1, 1), LQ_FORM(16, 4, 4, 1, 1),
    LQ_FORM(16, 5, 2, 1, 1),  LQ_FORM(16, 6, 1, 1, 1),  LQ_FORM(16, 7, 1, 2, 1),
    /* the wide code's forms (tcq_code=mad16): int16 packed table */
    LQ_FORM1(16, 3, 8, 1, 2), LQ_FORM(16, 4, 4, 1, 2), LQ_FORM(16, 5, 2, 1, 2),
    LQ_FORM(16, 6, 1, 1, 2),  LQ_FORM(16, 7, 1, 2, 2),
};
#undef LQ_FORM
#undef LQ_FORM1

const Form* pick_form(int L, int k, bool wide) {
    for (const Form& f : kForms)
        if (f.L == L && f.k == k && f.wide == wide) return &f;
    return nullptr;
}

std::string cuda_fail(const char* what, cudaError_t e) {
    return std::string(what) + ": " + cudaGetErrorString(e);
}

#define LQ_CUDA(x)                                                                                \
    do {                                                                                          \
        const cudaError_t e_ = (x);                                                               \
        if (e_ != cudaSuccess) { *why = cuda_fail(#x, e_); return RAD_E_DEVICE; }                 \
    } while (0)

/* A device allocation freed with its scope. */
template <typename T>
struct DevBuf {
    T* p = nullptr;
    DevBuf() = default;
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    ~DevBuf() { if (p) (void)cudaFree(p); }
    cudaError_t alloc(size_t n) { return cudaMalloc((void**)&p, n * sizeof(T) + (n ? 0 : 1)); }
};

/* Page-locked host memory freed with its scope. Every copy goes through it so multi-threaded
 * concurrent transfers across cards never race on pageable staging. */
template <typename T>
struct HostBuf {
    T* p = nullptr;
    HostBuf() = default;
    HostBuf(const HostBuf&) = delete;
    HostBuf& operator=(const HostBuf&) = delete;
    ~HostBuf() { if (p) (void)cudaFreeHost(p); }
    cudaError_t alloc(size_t n) {
        return cudaHostAlloc((void**)&p, n * sizeof(T) + (n ? 0 : 1), cudaHostAllocDefault);
    }
};

/* `bytes` from host `src` to device `dst` (or back with `down`) through `bounce`, kBounce bytes of
 * pinned memory, a chunk at a time on stream `s`. */
constexpr size_t kBounce = (size_t)32 << 20;
cudaError_t bounce_copy(void* dst, const void* src, size_t bytes, bool down, uint8_t* bounce,
                        cudaStream_t s) {
    for (size_t off = 0; off < bytes; off += kBounce) {
        const size_t n = std::min(kBounce, bytes - off);
        cudaError_t e;
        if (down) {
            e = cudaMemcpyAsync(bounce, (const uint8_t*)src + off, n, cudaMemcpyDeviceToHost, s);
            if (e == cudaSuccess) e = cudaStreamSynchronize(s);
            if (e != cudaSuccess) return e;
            std::memcpy((uint8_t*)dst + off, bounce, n);
        } else {
            std::memcpy(bounce, (const uint8_t*)src + off, n);
            e = cudaMemcpyAsync((uint8_t*)dst + off, bounce, n, cudaMemcpyHostToDevice, s);
            if (e == cudaSuccess) e = cudaStreamSynchronize(s);
            if (e != cudaSuccess) return e;
        }
    }
    return cudaSuccess;
}

struct Streams {
    cudaStream_t s0 = nullptr, s1 = nullptr;
    cudaEvent_t  next = nullptr, down = nullptr, rest = nullptr;
    ~Streams() {
        if (s0) (void)cudaStreamSynchronize(s0);
        if (s1) (void)cudaStreamSynchronize(s1);
        for (cudaEvent_t e : { next, down, rest })
            if (e) (void)cudaEventDestroy(e);
        for (cudaStream_t s : { s0, s1 })
            if (s) (void)cudaStreamDestroy(s);
    }
};

/* Rows [ra, rb) of the weight on card `dev`: ra and rb are multiples of tcq_rows (rb may be N). */
int run_rows(const Grid& g, const Form& f, float* w, int32_t* codes, Scales& scales, int64_t ra,
             int64_t rb, int64_t K, const float* u, bool dynamic, int dev, std::string* why) {
    LQ_CUDA(cudaSetDevice(dev));
    const int T = (int)g.tcq_rows, L = g.tcq_L, k = g.tcq_k;
    const int Q = 1 << (L - k), TH = f.threads;
    int lanes = 0;
    LQ_CUDA(cudaDeviceGetAttribute(&lanes, cudaDevAttrWarpSize, dev));
    if (lanes != kWarpSize || TH % lanes) {
        *why = "tcq=" + std::to_string(L) + " with " + std::to_string(k) + "-bit codes is " +
               std::to_string(TH) + " threads a run, not whole warps of " + std::to_string(lanes);
        return RAD_E_UNSUPPORTED;
    }
    const int64_t nl = rb - ra, runs = (nl + T - 1) / T, nb = (K + 127) / 128;
    if (nl <= 0 || runs <= 0) return RAD_OK;
    const size_t smem = (size_t)(f.nb * Q + 5 * T + 64) * sizeof(float);

    int max_smem_default = 0, max_smem_optin = 0;
    LQ_CUDA(cudaDeviceGetAttribute(&max_smem_default, cudaDevAttrMaxSharedMemoryPerBlock, dev));
    if (cudaDeviceGetAttribute(&max_smem_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) !=
            cudaSuccess ||
        max_smem_optin < max_smem_default) {
        (void)cudaGetLastError();
        max_smem_optin = max_smem_default;
    }
    if (smem > (size_t)max_smem_optin) {
        *why = "a run's working set (" + std::to_string(smem) +
               " bytes) exceeds the card's shared memory limit (" +
               std::to_string(max_smem_optin) + " bytes, tcq_rows=" + std::to_string(T) + ")";
        return RAD_E_UNSUPPORTED;
    }
    const void* kernel_fn = (const void*)(g.tcq_rb ? f.rb : f.plain);
    if (smem > (size_t)max_smem_default) {
        LQ_CUDA(cudaFuncSetAttribute(kernel_fn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     (int)smem));
    }

    DevBuf<float> dw, derr, du, dlut, ds, drt;
    DevBuf<int32_t> dcodes;
    DevBuf<uint8_t> dback;
    LQ_CUDA(dw.alloc((size_t)(nl * K)));
    LQ_CUDA(dcodes.alloc((size_t)(nl * K)));
    LQ_CUDA(dlut.alloc(g.tcq_lut.size()));
    LQ_CUDA(ds.alloc((size_t)(nl * nb)));
    if (g.tcq_rb) LQ_CUDA(drt.alloc((size_t)(nl * nb)));
    LQ_CUDA(dback.alloc((size_t)runs * (size_t)T * (size_t)Q));
    if (u) {
        LQ_CUDA(derr.alloc((size_t)(2 * nl * 128)));
        LQ_CUDA(du.alloc((size_t)(K * K)));
    }
    Streams st;
    LQ_CUDA(cudaStreamCreateWithFlags(&st.s0, cudaStreamNonBlocking));
    LQ_CUDA(cudaStreamCreateWithFlags(&st.s1, cudaStreamNonBlocking));
    LQ_CUDA(cudaEventCreateWithFlags(&st.next, cudaEventDisableTiming));
    LQ_CUDA(cudaEventCreateWithFlags(&st.down, cudaEventDisableTiming));
    LQ_CUDA(cudaEventCreateWithFlags(&st.rest, cudaEventDisableTiming));

    HostBuf<uint8_t> bounce;
    HostBuf<float> hs, hrt, hblk;
    LQ_CUDA(bounce.alloc(kBounce));
    LQ_CUDA(hs.alloc((size_t)(nl * nb)));
    if (g.tcq_rb) LQ_CUDA(hrt.alloc((size_t)(nl * nb)));
    if (dynamic) LQ_CUDA(hblk.alloc((size_t)nl * 128));
    LQ_CUDA(bounce_copy(dw.p, w + ra * K, (size_t)(nl * K) * sizeof(float), false, bounce.p,
                        st.s0));
    LQ_CUDA(bounce_copy(dlut.p, g.tcq_lut.data(), g.tcq_lut.size() * sizeof(float), false,
                        bounce.p, st.s0));
    if (u)
        LQ_CUDA(bounce_copy(du.p, u, (size_t)(K * K) * sizeof(float), false, bounce.p, st.s0));

    std::vector<float> dummy(g.tcq_rb ? 0 : (size_t)T);
    int64_t down_c0 = 0, down_c1 = 0;   /* the columns the last block's download holds */
    bool rest_pending = false;
    for (int64_t bi = 0; bi < nb; ++bi) {
        const int64_t b0 = bi * 128, b1 = std::min(K, b0 + 128);
        if (dynamic) {
            /* The block's columns as the card left them, then each row's scale from them. */
            if (bi > 0 && u) {
                LQ_CUDA(cudaEventSynchronize(st.down));
                const int64_t wc = down_c1 - down_c0;
                for (int64_t r = 0; r < nl; ++r)
                    std::memcpy(w + (ra + r) * K + down_c0, hblk.p + r * 128,
                                (size_t)wc * sizeof(float));
            }
            gptq_tcq_dyn_scales(g, w, K, scales, ra, rb, b0, b1);
        }
        float* hsb = hs.p + bi * nl;
        float* hrb = g.tcq_rb ? hrt.p + bi * nl : nullptr;
        for (int64_t r = ra; r < rb; r += T) {
            const int64_t n = std::min(rb, r + T) - r;
            gptq_tcq_col_scales(g, scales, r, n, b0, hsb + (r - ra),
                                hrb ? hrb + (r - ra) : dummy.data());
        }
        LQ_CUDA(cudaMemcpyAsync(ds.p + bi * nl, hsb, (size_t)nl * sizeof(float),
                                cudaMemcpyHostToDevice, st.s0));
        if (hrb)
            LQ_CUDA(cudaMemcpyAsync(drt.p + bi * nl, hrb, (size_t)nl * sizeof(float),
                                    cudaMemcpyHostToDevice, st.s0));

        TcqArgs a{};
        a.w = dw.p;
        a.codes = dcodes.p;
        a.err = u ? derr.p + (bi & 1) * nl * 128 : nullptr;
        a.u = u ? du.p : nullptr;
        a.lut = dlut.p;
        a.s = ds.p + bi * nl;
        a.rt = hrb ? drt.p + bi * nl : nullptr;
        a.back = dback.p;
        a.K = K;
        a.nl = nl;
        a.b0 = b0;
        a.b1 = b1;
        a.T = T;
        a.fused = g.tcq_mad;
        void* args[] = { &a };
        LQ_CUDA(cudaLaunchKernel(kernel_fn, dim3((unsigned)runs), dim3((unsigned)TH), args, smem,
                                 st.s0));
        if (!u || b1 >= K) continue;

        /* The tail: the next block's columns first, so the host can take them while the card
         * applies the rest. The rest of block bi and the next block's run touch different
         * columns; the next block's first part waits for it. */
        const int64_t c1 = std::min(K, b1 + 128);
        const dim3 tb((unsigned)((nl + kTailRows - 1) / kTailRows),
                      (unsigned)((c1 - b1 + kTailCols - 1) / kTailCols));
        if (rest_pending) LQ_CUDA(cudaStreamWaitEvent(st.s0, st.rest, 0));
        tcq_tail<<<tb, dim3(kTailCols), 0, st.s0>>>(dw.p, a.err, du.p, K, nl, b1, c1, b0,
                                                    (int)(b1 - b0));
        LQ_CUDA(cudaGetLastError());
        LQ_CUDA(cudaEventRecord(st.next, st.s0));
        LQ_CUDA(cudaStreamWaitEvent(st.s1, st.next, 0));
        if (dynamic) {
            LQ_CUDA(cudaMemcpy2DAsync(hblk.p, 128 * sizeof(float), dw.p + b1,
                                      (size_t)K * sizeof(float), (size_t)(c1 - b1) * sizeof(float),
                                      (size_t)nl, cudaMemcpyDeviceToHost, st.s1));
            LQ_CUDA(cudaEventRecord(st.down, st.s1));
            down_c0 = b1;
            down_c1 = c1;
        }
        if (c1 < K) {
            const dim3 rbk((unsigned)((nl + kTailRows - 1) / kTailRows),
                           (unsigned)((K - c1 + kTailCols - 1) / kTailCols));
            tcq_tail<<<rbk, dim3(kTailCols), 0, st.s1>>>(dw.p, a.err, du.p, K, nl, c1, K, b0,
                                                         (int)(b1 - b0));
            LQ_CUDA(cudaGetLastError());
        }
        LQ_CUDA(cudaEventRecord(st.rest, st.s1));
        rest_pending = true;
    }
    LQ_CUDA(cudaStreamSynchronize(st.s1));
    LQ_CUDA(cudaStreamSynchronize(st.s0));
    LQ_CUDA(bounce_copy(w + ra * K, dw.p, (size_t)(nl * K) * sizeof(float), true, bounce.p, st.s0));
    LQ_CUDA(bounce_copy(codes + ra * K, dcodes.p, (size_t)(nl * K) * sizeof(int32_t), true,
                        bounce.p, st.s0));
    return RAD_OK;
}

}  /* namespace */

int gpu_set_devices(const int* ids, int n) {
    int count = 0;
    if (n > 0 && cudaGetDeviceCount(&count) != cudaSuccess) {
        (void)cudaGetLastError();
        count = 0;
    }
    for (int i = 0; i < n; ++i)
        if (ids[i] < 0 || ids[i] >= count) {
            std::fprintf(stderr, "libquant: card %d is not there (%d visible)\n", ids[i], count);
            return RAD_E_DEVICE;
        }
    devices().assign(ids, ids + (n > 0 ? n : 0));
    return RAD_OK;
}

bool gpu_enabled() { return !devices().empty(); }

int gpu_device_count() { return (int)devices().size(); }

int gpu_device(int index) {
    return index >= 0 && index < (int)devices().size() ? devices()[(size_t)index] : -1;
}

/* A row window of a call's scales, so a card can quantise a chunk of a large tensor with buffers
 * that fit its free VRAM. b's row 0 is the call's row ra; the first level's block rows start at
 * ra / s.br, and s2's at ra / g.br2 (0 when the second level covers the whole call). */
static Scales slice_scales(const Grid& g, const Scales& s, int64_t ra, int64_t nl) {
    Scales o;
    o.br = s.br;
    o.bc = s.bc;
    o.nc = s.nc;
    o.r0 = ra;
    const int64_t b0 = s.br > 0 ? ra / s.br : 0;
    const int64_t b1 = s.br > 0 ? (ra + nl + s.br - 1) / s.br : 1;
    o.nr = b1 - b0;
    o.b.assign(s.b.begin() + (size_t)(b0 * s.nc), s.b.begin() + (size_t)(b1 * s.nc));
    o.colf = s.colf;
    if (!s.s2.empty()) {
        const int64_t r2 = g.br2 > 0 ? ra / g.br2 : 0;
        o.r2_0 = r2;
        o.nc2 = s.nc2;
        if (g.br2 > 0) {
            const int64_t e2 = (ra + nl + g.br2 - 1) / g.br2;
            o.nr2 = e2 - r2;
            o.s2.assign(s.s2.begin() + (size_t)(r2 * s.nc2),
                        s.s2.begin() + (size_t)(e2 * s.nc2));
        } else {
            o.nr2 = s.nr2;
            o.s2 = s.s2;
        }
    }
    return o;
}

/* Copy a chunk's first-level scales back into the call's row window. */
static void merge_scales(Scales& full, const Scales& part, int64_t ra) {
    if (full.b.empty() || part.b.empty() || full.br <= 0) return;
    const int64_t b0 = ra / full.br;
    std::copy(part.b.begin(), part.b.end(), full.b.begin() + (size_t)(b0 * full.nc));
}

int gptq_tcq_gpu(const Grid& g, float* w, int32_t* codes, Scales& scales, int64_t N, int64_t K,
                 const float* u, bool dynamic, std::string* why) {
    if (N <= 0 || K <= 0) return RAD_OK;
    const Form* f = pick_form(g.tcq_L, g.tcq_k, g.tcq_wide);
    const int64_t T = g.tcq_rows;
    if (!f) {
        *why = "the card has no trellis kernel for tcq=" + std::to_string(g.tcq_L) + " with " +
               std::to_string(g.tcq_k) + "-bit codes";
        return RAD_E_UNSUPPORTED;
    }
    if (N % T == 1) {
        *why = "a run of one row (rows " + std::to_string(N) + ", tcq_rows " + std::to_string(T) +
               ") has no seam";
        return RAD_E_UNSUPPORTED;
    }
    /* A 128-column block's scale is one per row (gptq_tcq_col_scales at the block's first
     * column stands for all its columns). */
    if (!(scales.bc % 128 == 0 || scales.bc >= K)) {
        *why = "the card takes scale groups of a multiple of 128 columns, not " +
               std::to_string(scales.bc);
        return RAD_E_UNSUPPORTED;
    }

    /* A weight of many runs is split across the cards; a small one goes whole to the next card
     * in turn, so weights quantised side by side spread over them. */
    const std::vector<int>& dv = devices();
    if (dv.empty()) {
        *why = "no CUDA devices selected";
        return RAD_E_DEVICE;
    }
    const int64_t runs = (N + T - 1) / T;
    std::vector<std::pair<int64_t, int64_t>> part;
    std::vector<int> on;
    if (dv.size() > 1 && runs >= 32) {
        for (size_t d = 0; d < dv.size(); ++d) {
            const int64_t a = runs * (int64_t)d / (int64_t)dv.size() * T;
            const int64_t b = std::min(N, runs * (int64_t)(d + 1) / (int64_t)dv.size() * T);
            if (b > a) { part.emplace_back(a, b); on.push_back(dv[d]); }
        }
    } else {
        static std::atomic<unsigned> turn{0};
        part.emplace_back(0, N);
        on.push_back(dv[turn.fetch_add(1, std::memory_order_relaxed) % dv.size()]);
    }
    std::vector<int> st(part.size(), RAD_OK);
    std::vector<std::string> wy(part.size());
    /* A stacked expert tensor may hold more rows than one card's free VRAM can buffer. Run each
     * card's slice in chunks whose dw/dcodes/derr/du fit, with a row window of the scales; the
     * chunk boundaries are multiples of tcq_rows, so each run's seam is unchanged. */
    const int64_t Qbytes = (int64_t)(1 << (g.tcq_L - g.tcq_k));
    const int64_t nb = (K + 127) / 128;
    const int64_t per_row = K * 8 + nb * 4 + ((int64_t)g.tcq_rb ? nb * 4 : 0) + Qbytes +
                            (u ? 1024 : 0);
    const int64_t du_bytes = u ? K * K * (int64_t)sizeof(float) : 0;
    const int64_t kReserve = (int64_t)512 << 20;   /* the driver and its own work bulks */
    auto chunk_for = [&](int dev, int64_t rows, int64_t T) -> int64_t {
        size_t freev = 0, totalv = 0;
        if (cudaSetDevice(dev) != cudaSuccess || cudaMemGetInfo(&freev, &totalv) != cudaSuccess) {
            (void)cudaGetLastError();
            return std::max<int64_t>(rows, T);
        }
        int64_t avail = (int64_t)freev - kReserve - du_bytes;
        if (avail <= 0) return T;
        int64_t n = avail / std::max<int64_t>(per_row, 1);
        n = std::max<int64_t>(n / T * T, T);
        return std::min<int64_t>(rows, n);
    };
    auto run_part = [&](size_t d) {
        const int64_t chunk = chunk_for(on[d], part[d].second - part[d].first, T);
        if (chunk != T) {
            /* once per (card, K, Hessian) so a log gets the choice, not one line a band */
            static std::mutex m;
            static std::set<std::tuple<int, long long, int>> seen;
            std::lock_guard<std::mutex> lk(m);
            if (seen.emplace(on[d], (long long)K, u ? 1 : 0).second)
                std::fprintf(stderr, "libquant: card %d chunk %lld rows (K=%lld, Hessian=%d)\n",
                             on[d], (long long)chunk, (long long)K, u ? 1 : 0);
        }
        std::fflush(stderr);
        for (int64_t a = part[d].first; a < part[d].second; a += chunk) {
            const int64_t b = std::min(part[d].second, a + chunk);
            Scales sc = slice_scales(g, scales, a, b - a);
            const int rc = run_rows(g, *f, w, codes, sc, a, b, K, u, dynamic, on[d], &wy[d]);
            if (rc != RAD_OK) { st[d] = rc; return; }
            merge_scales(scales, sc, a);
        }
    };
    if (part.size() == 1) {
        run_part(0);
    } else {
        std::vector<std::thread> th;
        for (size_t d = 0; d < part.size(); ++d) th.emplace_back([&, d] { run_part(d); });
        for (std::thread& t : th) t.join();
    }
    for (size_t d = 0; d < part.size(); ++d)
        if (st[d] != RAD_OK) {
            *why = "card " + std::to_string(on[d]) + ": " + wy[d];
            return st[d];
        }
    return RAD_OK;
}

}  /* namespace lq */
