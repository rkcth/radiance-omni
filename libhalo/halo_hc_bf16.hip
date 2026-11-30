/* Derived from libr4d/r4d_hc_bf16.hip by the libhalo rename transform (2026-10-26),
 * then ported to gfx1151; see libhalo/README.md. */
// halo_hc_bf16.hip -- the gated residual (hyper-connections): hc_enter, hc_read,
// hc_write and hc_project.
//
// Qwen4-Exp carries a residual stream `hc` times the model width, with no pre-norm and no residual
// add: every block reads a data-dependent mix of the hc sub-streams and writes its output back into
// all of them with hc data-dependent gains. Schema: docs/OPS.md; composition:
// arch/common/rad_block_hc.h.
//
// ============================== hc_read is two kernels ==============================
//
// The read is
//
//     N   = grouped_rmsnorm(h)                     [HN]   HN = hc * n
//     d   = silu(W_down @ N / hc)                  [LR]   LR = lowrank
//     x   = mean_c( sigmoid(W_up @ d)[c] * N[c] )  [n]
//     inj = 2 * sigmoid(W_inj @ N / hc)            [hc]
//
// `x` depends on all of `d`, so no workgroup can produce a channel of `x` before every column of
// `d` exists. The kernel boundary serves as the grid-wide barrier, without cooperative launch.
//
// Weight traffic, not arithmetic, decides the decomposition. At Qwen3.8-Flash-Next's shape
// (n 2560, hc 4, LR 320) each mixing matrix is 6.55 MB and there are 96 connections: 1.27 GB per
// step, a 2.1 ms floor at ~600 GB/s, against a negligible 6.6M MACs per token. So each weight byte
// must be read once per step:
//
//   kernel A   grid (ceil(LR/64), T). A workgroup owns 64 columns of W_down and reads all of h
//              for the norm, so W_down is read once and h ceil(LR/64) times per row (100 KB
//              against 1.3 MB of W_down per workgroup).
//   kernel B   grid (n/128, T). A workgroup owns 128 channels (hc*128 rows of W_up), so W_up is
//              read once, and `u` is never materialised because the workgroup holds all hc rows of
//              a channel and does the mean itself.
//
// 128 channels are exactly one fp8 scale group, so kernel B also quantises `x` to fp8 with no
// extra pass or launch (a separate quant_act_fp8 at 96 connections would cost ~0.43 ms of launch
// overhead).
//
// Tiled path: above ~8 rows the per-row kernels would re-read both matrices per row, so the
// products run tiled. A tile over the flattened channel index (64 consecutive `j`) covers one
// sub-stream, putting a channel's hc terms in different workgroups; `u` must then go through
// `ubuf` and a third kernel (`hc_mix`), costing a launch and a 1.28 MB round trip per connection.
//
// `hc_up_mix_tiled_kernel` instead tiles over (sub-stream, channel) pairs: the same W_up bytes in
// hc runs of NT/hc rows, with all hc terms of a channel in one workgroup. A workgroup then owns
// NT/hc = 16 channels of a 128-wide scale group, so an arrival counter lets the last of the eight
// workgroups covering a group quantise it (1-2% of the step at multi-sequence decode, same
// output). At the 128-row prefill tile the same pairing is `hc_up_mix_wide_kernel`, which keeps a
// channel's sub-streams in one lane's accumulators instead of LDS.
//
// ============================== matching the reference ==============================
//
// libref/ref_hc.cpp is the oracle. torch's grouped norm returns `.type_as(x)`, so the reference
// model reads a bf16 N in both matrix products and the final multiply. This kernel narrows N, `d`
// and sigmoid(u) in the same places. Sums of squares are f32 here and f64 there, within bf16
// tolerance.
#include <hip/hip_runtime.h>

#include <atomic>
#include <type_traits>
#include <cstdlib>
#include <mutex>
#include "halo.h"
#include "halo_emit.h"
#include "halo_gdn_args.h"
#include "halo_common.h"
#include "halo_chain.h"
#include "halo_gdn_wmma.h"
#include "halo_fwht.h"
#include "halo_hc_fp8.h"
#include "halo_q8.h"

namespace {

constexpr int kWave    = 32;
constexpr int kThreads = 256;
constexpr int kWaves   = kThreads / kWave;
constexpr int kHcMax   = 8;      // streams; the reference refuses hc <= 1 and nothing needs > 8
constexpr int kDownTAMax = 64;   // columns of W_down a workgroup owns, at most
constexpr int kUpRows  = 64;     // rows of W_up a workgroup owns
constexpr int kWantWG  = 64;     // workgroups worth launching, when the CU count cannot be read

/* Returns WGPs, not CUs: `hipDeviceProp_t::multiProcessorCount` reports WGPs on RDNA, two CUs
 * each (the R9700 has 64 CUs in 32 WGPs). Left as is on purpose: it is a floor on workgroups worth
 * launching, and here grids of 40, 80 and 160 perform the same. Halving `ta` only doubles redundant
 * work, since each workgroup re-reads all of `h` and the norm weight (60 KiB here) before its own
 * W_down columns (4.8 MB of re-read at ta=4, 2.4 MB at ta=8). A kernel short of blocks should
 * double the number at its own call site. */
static inline int want_wg() {
    static const int v = [] {
        int dev = 0;
        if (hipGetDevice(&dev) != hipSuccess) return kWantWG;
        hipDeviceProp_t pr{};
        if (hipGetDeviceProperties(&pr, dev) != hipSuccess) return kWantWG;
        return pr.multiProcessorCount > 0 ? pr.multiProcessorCount : kWantWG;
    }();
    return v;
}

constexpr int kUpTB    = 128;    // CHANNELS a workgroup owns -- and one fp8 scale group
constexpr int kFp8Grp  = 128;
constexpr int kDotU    = 4;      // 512-byte loads a wave keeps in flight over a long weight row

__device__ __forceinline__ float sigmoidf_(float v) { return 1.0f / (1.0f + __expf(-v)); }
__device__ __forceinline__ float siluf_(float v)    { return v * sigmoidf_(v); }
__device__ __forceinline__ float nbf(float v)       { return bf2f(f2bf(v)); }

/* bf16 in whole registers. gfx12's compiler holds a 16-bit value in a register half: shorts written
 * through a union cost a half move each before the pack, and a lone d16 load leaves the other half
 * live, waiting on that register's last write. These helpers keep values 32 bits wide (pairs packed
 * with f2bf2, same rounding as f2bf; halves read by shift and mask; lone bf16 loaded zero-extended)
 * and give the same bits. */
__device__ __forceinline__ uint4 f2bf8(const float (&f)[8]) {
    return make_uint4(f2bf2(f[0], f[1]), f2bf2(f[2], f[3]), f2bf2(f[4], f[5]), f2bf2(f[6], f[7]));
}
__device__ __forceinline__ void bf8_f(uint4 v, float (&f)[8]) {
    f[0] = bf16w_lo(v.x); f[1] = bf16w_hi(v.x); f[2] = bf16w_lo(v.y); f[3] = bf16w_hi(v.y);
    f[4] = bf16w_lo(v.z); f[5] = bf16w_hi(v.z); f[6] = bf16w_lo(v.w); f[7] = bf16w_hi(v.w);
}
__device__ __forceinline__ void bf8_f(halo_u32x4 v, float (&f)[8]) {
    f[0] = bf16w_lo(v.x); f[1] = bf16w_hi(v.x); f[2] = bf16w_lo(v.y); f[3] = bf16w_hi(v.y);
    f[4] = bf16w_lo(v.z); f[5] = bf16w_hi(v.z); f[6] = bf16w_lo(v.w); f[7] = bf16w_hi(v.w);
}
/* Read through a global pointer; through a generic one the load is still flat_load_d16_b16. */
typedef __attribute__((address_space(1))) const unsigned short* hc_gu16;
__device__ __forceinline__ uint32_t bfw(const unsigned short* p) { return *(hc_gu16)p; }
__device__ __forceinline__ float    bfw_f(uint32_t w)            { return __uint_as_float(w << 16); }

/* ---- E4M3 mixing matrices (halo_hc_fp8.h) ------------------------------------------------
 *
 * Every kernel reading mix_down or mix_up has an F8 form, selected by the stored dtype: a row is
 * its codes then its f32 group scales, `ld` bytes apart. Per-row kernels multiply codes in f32 and
 * scale each group's partial sum; tiled kernels decode into their bf16 staging tile with the scale
 * applied and keep the bf16 WMMA. The bf16 form compiles from the same text with F8 false. */

/* Eight E4M3 codes, two dwords of them, to f32 in order: v_cvt_pk_f32_fp8, two a time. */
__device__ __forceinline__ void e4m3x8(uint32_t lo, uint32_t hi, float* f) {
    const v2f a = __builtin_amdgcn_cvt_pk_f32_fp8((int)lo, false);
    const v2f b = __builtin_amdgcn_cvt_pk_f32_fp8((int)lo, true);
    const v2f c = __builtin_amdgcn_cvt_pk_f32_fp8((int)hi, false);
    const v2f d = __builtin_amdgcn_cvt_pk_f32_fp8((int)hi, true);
    f[0] = a.x; f[1] = a.y; f[2] = b.x; f[3] = b.y;
    f[4] = c.x; f[5] = c.y; f[6] = d.x; f[7] = d.y;
}

/* Eight bf16 of a uint4 to f32, in order. */
__device__ __forceinline__ void bf16x8(const uint4& v, float* f) {
    const uint32_t w[4] = { v.x, v.y, v.z, v.w };
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        f[2 * i]     = __uint_as_float(w[i] << 16);
        f[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
    }
}

/* Eight codes of an E4M3 row, decoded and scaled into the bf16 a tiled kernel stages. */
__device__ __forceinline__ uint4 e4m3x8_bf16(const unsigned char* __restrict__ codes, float sc) {
    const uint2 c = *(const uint2*)codes;
    float f[8];
    e4m3x8(c.x, c.y, f);
#pragma unroll
    for (int e = 0; e < 8; ++e) f[e] *= sc;
    return f2bf8(f);
}

/* A wave's dot of the natural-order LDS vector with one E4M3 row of mix_down. A lane takes sixteen
 * consecutive codes of every 512-element step (one 16-byte load, so a wave requests 512 bytes like
 * the bf16 dots). The sixteen share one 128-group, whose scale multiplies the lane's partial sum
 * for the step. kU steps are loaded before the first is summed. K is a multiple of 512. */
constexpr long kHc8Step = kWave * 16;

__device__ __forceinline__ float hc8_dot16(const unsigned short* __restrict__ sv, uint4 c) {
    float wf[16], nf[16];
    e4m3x8(c.x, c.y, wf);
    e4m3x8(c.z, c.w, wf + 8);
    bf16x8(*(const uint4*)sv, nf);
    bf16x8(*(const uint4*)(sv + 8), nf + 8);
    float p = 0.0f;
#pragma unroll
    for (int t = 0; t < 16; ++t) p = fmaf(wf[t], nf[t], p);
    return p;
}

template <int kU>
__device__ __forceinline__ float hc8_dot_down(const unsigned short* __restrict__ sv,
                                              const unsigned char* __restrict__ wr, long K,
                                              int lane) {
    const float* __restrict__ sr = (const float*)(wr + K);
    float acc = 0.0f;
    long  j = 0;
    for (; j + kHc8Step * kU <= K; j += kHc8Step * kU) {
        uint4 c[kU];
        float s[kU];
#pragma unroll
        for (int u = 0; u < kU; ++u) {
            const long e = j + (long)u * kHc8Step + lane * 16;
            c[u] = *(const uint4*)(wr + e);
            s[u] = sr[e / halo_hc8::kDownGroup];
        }
#pragma unroll
        for (int u = 0; u < kU; ++u) {
            const long e = j + (long)u * kHc8Step + lane * 16;
            acc = fmaf(hc8_dot16(sv + e, c[u]), s[u], acc);
        }
    }
    for (; j < K; j += kHc8Step) {
        const long e = j + lane * 16;
        acc = fmaf(hc8_dot16(sv + e, *(const uint4*)(wr + e)), sr[e / halo_hc8::kDownGroup], acc);
    }
    return acc;
}

/* One thread's quarter of an E4M3 row of mix_up against RG rows of `d` in LDS. The quarter is the
 * row's scale group (halo_hc8::up_group), so its partial sums are complete before scaling, and four
 * threads' sums make the row. All of a quarter's sixteen-code loads issue before the first is used
 * (five at lowrank 320); kUpMaxQ bounds lowrank at 512. */
constexpr int kUpMaxQ = 8;
template <int RG>
__device__ __forceinline__ void hc8_dot_up(const float* __restrict__ sd, long lr,
                                           const unsigned char* __restrict__ wr, int q4,
                                           float* acc) {
    const long G = lr / 4, k0 = (long)q4 * G;
    const int  nq = (int)(G / 16);
    uint4 c[kUpMaxQ];
#pragma unroll
    for (int i = 0; i < kUpMaxQ; ++i)
        if (i < nq) c[i] = *(const uint4*)(wr + k0 + 16 * i);
#pragma unroll
    for (int r = 0; r < RG; ++r) acc[r] = 0.0f;
#pragma unroll
    for (int i = 0; i < kUpMaxQ; ++i) {
        if (i >= nq) break;
        float wf[16];
        e4m3x8(c[i].x, c[i].y, wf);
        e4m3x8(c[i].z, c[i].w, wf + 8);
#pragma unroll
        for (int r = 0; r < RG; ++r) {
            const float* dr = sd + (long)r * lr + k0 + 16 * i;
#pragma unroll
            for (int t = 0; t < 16; ++t) acc[r] = fmaf(wf[t], dr[t], acc[r]);
        }
    }
    const float sc = ((const float*)(wr + lr))[q4];
#pragma unroll
    for (int r = 0; r < RG; ++r) {
        float a = acc[r] * sc;
        a += __shfl_xor(a, 1);
        a += __shfl_xor(a, 2);
        acc[r] = a;
    }
}

/* On the VALU, not the LDS crossbar (halo_common.h). The norm prologue reduces `hc + 1`
 * accumulators back to back with a runtime `hc`, so the exchanges form one long dependency chain.
 * Bit-identical: same lanes, same order. */
__device__ __forceinline__ float wave_sum(float v) { return halo_wave_sum(v); }

/* ============================================================== hc_enter
 *
 * h[c][i] = x[i] for every stream. One launch per step; its own op because the embedding lookup's
 * weight is [vocab, n] and a wide output would need a different weight shape. */
__global__ __launch_bounds__(kThreads)
void hc_enter_kernel(const unsigned short* __restrict__ x, unsigned short* __restrict__ h,
                     long rows, long n, int hc, long xrow, long hrow) {
    const long r = blockIdx.y;
    if (r >= rows) return;
    const unsigned short* xp = x + r * xrow;
    unsigned short*       hp = h + r * hrow;
    for (long i = (long)blockIdx.x * kThreads + threadIdx.x; i < n; i += (long)gridDim.x * kThreads) {
        const unsigned short v = xp[i];
        for (int c = 0; c < hc; ++c) hp[(long)c * n + i] = v;
    }
}

/* ============================================================== hc_write
 *
 * h[c][i] += inj[c] * y[i], in place on the unnormed stream: the read's normalisation feeds the
 * block input and gates only, never the residual. */
__device__ __forceinline__ void hc_write_kernel_body(const unsigned short* __restrict__ y, const unsigned short* __restrict__ inj,
                     unsigned short* __restrict__ h,
                     long rows, long n, int hc, long yrow, long irow, long hrow) {
    const long r = blockIdx.y;
    if (r >= rows) return;
    /* Gains go through LDS, not a register array: with a runtime `hc`, `g[c]` would be a dynamic
     * private index, which the compiler spills to scratch. */
    __shared__ float s_g[kHcMax];
    if ((int)threadIdx.x < hc) s_g[threadIdx.x] = bf2f(inj[r * irow + threadIdx.x]);
    __syncthreads();
    const unsigned short* yp = y + r * yrow;
    unsigned short*       hp = h + r * hrow;
    for (long i = (long)blockIdx.x * kThreads + threadIdx.x; i < n; i += (long)gridDim.x * kThreads) {
        const float v = bf2f(yp[i]);
        for (int c = 0; c < hc; ++c) {
            unsigned short* p = hp + (long)c * n + i;
            *p = f2bf(bf2f(*p) + s_g[c] * v);
        }
    }
}

/* hc_write_kernel's chained form (halo_chain.h): the body above, bracketed so every block waits once and adds once. */
template <class CH = HaloUnchained>
__global__ __launch_bounds__(kThreads)
void hc_write_kernel(const unsigned short* __restrict__ y, const unsigned short* __restrict__ inj,
                     unsigned short* __restrict__ h,
                     long rows, long n, int hc, long yrow, long irow, long hrow) {
    if (CH::on) halo_chain_wait();
    hc_write_kernel_body(y, inj, h, rows, n, hc, yrow, irow, hrow);
    if (CH::on) halo_chain_done();
}

/* ============================================================== hc_project
 *
 * The control vector (core/cvec.h): h[s] -= scale * (h[s] . v) * v for each of the hc streams of a
 * row whose `on` flag is 1 -- llama.cpp's `--cvec-mode project`, issued after a layer's write into
 * the stream. ONE direction for every stream: the dot is per stream, against the same v. One
 * workgroup per (row, stream), and a zero flag is not read and not written, so an unprojected
 * request's stream is the stock model's.
 *
 * A nonzero flag also names the row's direction and mode: positive `sw` projects along the n
 * floats at `v + (sw - 1)` (1 is `v` itself), negative `sw` adds `scale * d` with `d` at
 * `v + (-sw - 1)` (-1 is `v` itself). With control-vector slots each row of one launch reads its
 * own slot's block of the table, and projection and additive rows may share one launch. */
__global__ __launch_bounds__(kThreads)
void hc_project_kernel(unsigned short* __restrict__ h, const float* __restrict__ v,
                       const int32_t* __restrict__ on, long rows, long n, long hrow,
                       long vstride, float scale) {
    const long r = blockIdx.y;
    if (r >= rows) return;
    const int32_t sw = on[r];
    if (sw == 0) return;                   /* a row's switch: the whole workgroup takes it */
    const long s = (long)blockIdx.x;
    unsigned short* hp = h + r * hrow + s * n;
    if (sw < 0) {
        const float* __restrict__ d = v + (-(long)sw - 1) + s * vstride;
        for (long i = threadIdx.x; i < n; i += kThreads)
            hp[i] = f2bf(bf2f(hp[i]) + scale * d[i]);
        return;
    }
    const float* __restrict__ d = v + ((long)sw - 1) + s * vstride; /* this row's direction */

    float acc = 0.0f;
    for (long i = threadIdx.x; i < n; i += kThreads) acc += bf2f(hp[i]) * d[i];
    /* A wave sums itself and the waves meet in LDS, at kWave 32: the shuttle is the wave's own
     * width here, not the 64 a 64-wide __shfl_down would assume but gfx12 does not run. */
    __shared__ float s_g[kWaves];
    const float w = halo_wave_sum(acc);
    if ((threadIdx.x % kWave) == 0) s_g[threadIdx.x / kWave] = w;
    __syncthreads();
    if (threadIdx.x == 0) {
        float g = 0.0f;
        for (int k = 0; k < kWaves; ++k) g += s_g[k];
        s_g[0] = g * scale;
    }
    __syncthreads();

    const float g = s_g[0];
    for (long i = threadIdx.x; i < n; i += kThreads) hp[i] = f2bf(bf2f(hp[i]) - g * d[i]);
}

/* ============================================================== hc_cast_route
 *
 * Sequence-latched CAST router (mode="cast"): on rows with (on[r] & 0xF) in {1, 5, 6} (last prefill
 * token or optional </think> re-route token), averages h across the hc streams per channel, computes
 * centered-normalized linear scores against rtbl=[mu, W[0..R-1], bias[0..R-1]], and latches argmax
 * (plus optional soft_margin confidence and dynamic top-2 blend) into seq_route[slot] on GPU. */
__global__ __launch_bounds__(kThreads)
void hc_cast_route_kernel(const unsigned short* __restrict__ h,
                          const float* __restrict__ rtbl,
                          const int32_t* __restrict__ on,
                          int32_t* __restrict__ seq_route,
                          int32_t* __restrict__ tok_route,
                          long rows, long n, int hc, long hrow,
                          int n_routes, int max_slots, int tok_cap, float min_margin,
                          float soft_margin, float top2_min_score) {
    const long r = blockIdx.x;
    if (r >= rows) return;
    const int32_t flag = on[r];
    const bool per_tok = (flag & 0x10) != 0;
    const int ph = flag & 0xF;
    if (!per_tok && ph != 1 && ph != 5 && ph != 6) return;
    if (per_tok && ph == 0) return;
    const int slot = (flag >> 8) & 0xFFF;
    const bool write_tok  = per_tok && tok_route != nullptr && (int)r < tok_cap;
    const bool write_slot = (!per_tok || ph == 1 || ph == 5) &&
                            slot >= 0 && slot < max_slots && (!per_tok || slot < 256);
    if (!write_tok && !write_slot) return;

    const unsigned short* hp = h + r * hrow;
    const float* mu = rtbl;
    const float inv_hc = 1.0f / (float)hc;

    float ss = 0.0f;
    for (long j = threadIdx.x; j < n; j += kThreads) {
        float hv = 0.0f;
        for (int s = 0; s < hc; ++s) hv += bf2f(hp[(long)s * n + j]);
        const float d = hv * inv_hc - mu[j];
        ss += d * d;
    }
    __shared__ float s_red[kWaves];
    float w = halo_wave_sum(ss);
    if ((threadIdx.x % kWave) == 0) s_red[threadIdx.x / kWave] = w;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int k = 0; k < kWaves; ++k) tot += s_red[k];
        s_red[0] = rsqrtf(tot + 1e-12f);
    }
    __syncthreads();
    const float inv_norm = s_red[0];

    const float* bias = rtbl + (long)(1 + n_routes) * n;
    __shared__ float s_scores[16];
    for (int c = 0; c < n_routes && c < 16; ++c) {
        const float* wc = rtbl + (long)(1 + c) * n;
        float acc = 0.0f;
        for (long j = threadIdx.x; j < n; j += kThreads) {
            float hv = 0.0f;
            for (int s = 0; s < hc; ++s) hv += bf2f(hp[(long)s * n + j]);
            acc += (hv * inv_hc - mu[j]) * wc[j];
        }
        float wsum = halo_wave_sum(acc);
        if ((threadIdx.x % kWave) == 0) s_red[threadIdx.x / kWave] = wsum;
        __syncthreads();
        if (threadIdx.x == 0) {
            float tot = 0.0f;
            for (int k = 0; k < kWaves; ++k) tot += s_red[k];
            s_scores[c] = bias[c] + tot * inv_norm;
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        int best1_r = -1, best2_r = -1;
        float best1_s = -1e30f, best2_s = -1e30f, best3_s = -1e30f;
        for (int c = 0; c < n_routes && c < 16; ++c) {
            const float sc = s_scores[c];
            if (sc > best1_s) {
                best3_s = best2_s;
                best2_s = best1_s; best2_r = best1_r;
                best1_s = sc;      best1_r = c;
            } else if (sc > best2_s) {
                best3_s = best2_s;
                best2_s = sc;      best2_r = c;
            } else if (sc > best3_s) {
                best3_s = sc;
            }
        }
        bool top2_active = false;
        if (top2_min_score > 0.0f && n_routes >= 2 && best1_r >= 0 && best2_r >= 0 &&
            best2_s >= top2_min_score) {
            const uint32_t cmask = (uint32_t)(int)bias[n_routes + best1_r];
            top2_active = ((cmask >> best2_r) & 1u) != 0;
        }
        const float margin = top2_active
            ? ((n_routes >= 3) ? (best1_s - best3_s) : (best1_s - 0.0f))
            : (best1_s - best2_s);
        int best = best1_r;
        if (n_routes > 1 && margin < min_margin) best = -1;
        int32_t out_val = best;
        if (best >= 0) {
            float w1 = 1.0f;
            int cq = 0;
            if (soft_margin > 0.0f && n_routes > 1) {
                float conf = margin / soft_margin;
                if (conf < 0.25f) conf = 0.25f;
                if (conf > 1.0f)  conf = 1.0f;
                cq = (int)(conf * 128.0f + 0.5f);
                if (cq < 32)  cq = 32;
                if (cq > 128) cq = 128;
                w1 = (float)cq * (1.0f / 128.0f);
            }
            int w2_q6 = 0;
            int r2_pack = 0;
            if (top2_active) {
                float denom = best1_s - top2_min_score;
                if (denom < 0.25f) denom = 0.25f;
                float ratio = (best2_s - top2_min_score) / denom;
                if (ratio < 0.0f) ratio = 0.0f;
                if (ratio > 1.0f) ratio = 1.0f;
                const float w2 = w1 * ratio;
                w2_q6 = (int)(w2 * 64.0f + 0.5f);
                if (w2_q6 < 0)  w2_q6 = 0;
                if (w2_q6 > 64) w2_q6 = 64;
                if (w2_q6 > 0) r2_pack = best2_r & 0xF;
            }
            out_val = (w2_q6 << 17) | (cq << 8) | (r2_pack << 4) | (best & 0xF);
        }
        if (write_tok)  tok_route[r]    = out_val;
        if (write_slot) seq_route[slot] = out_val;
    }
}

/* ============================================================== hc_cast_add
 *
 * Sequence-latched CAST additive steering: broadcasts pre-scaled expert direction(s)
 * across all hc sub-streams on rows with phase in {2, 3, 4} (or {5, 6} when post_router != 0),
 * scaled by optional per-token ramp/boost factor and primary + optional top-2 route weights. */
__global__ __launch_bounds__(kThreads)
void hc_cast_add_kernel(unsigned short* __restrict__ h,
                        const float* __restrict__ dir,
                        const int32_t* __restrict__ rmap,
                        const int32_t* __restrict__ seq_route,
                        const int32_t* __restrict__ tok_route,
                        const int32_t* __restrict__ on,
                        long rows, long n, int hc, long hrow,
                        long dir_e_stride, long dir_s_stride,
                        int n_routes, int n_experts, int max_slots, int tok_cap, int post_router) {
    const long r = blockIdx.y;
    if (r >= rows) return;
    const int32_t flag = on[r];
    const bool per_tok = (flag & 0x10) != 0;
    if (per_tok && !post_router) return;
    int phase = flag & 0xF;
    if (phase == 5 || phase == 6) {
        if (!post_router) return;
        phase = 4;
    } else if (phase < 2 || phase > 4) {
        return;
    }
    int32_t sr_val = -1;
    if (per_tok) {
        if (!tok_route || (int)r >= tok_cap) return;
        sr_val = tok_route[r];
    } else {
        const int slot = (flag >> 8) & 0xFFF;
        if (slot < 0 || slot >= max_slots) return;
        sr_val = seq_route[slot];
    }
    if (sr_val < 0) return;
    const int r1 = sr_val & 0xF;
    const int r2 = (sr_val >> 4) & 0xF;
    if (r1 >= n_routes) return;

    const int sq = (flag >> 20) & 0x3FF;
    const float step_alpha = sq ? (float)sq * (1.0f / 128.0f) : 1.0f;
    const int cq = (sr_val >> 8) & 0x1FF;
    const float w1 = cq ? (float)cq * (1.0f / 128.0f) : 1.0f;
    const int w2_q6 = (sr_val >> 17) & 0x7F;
    const float w2 = (float)w2_q6 * (1.0f / 64.0f);

    const int p_idx = phase - 2;
    const int e1_raw = rmap[r1 * 3 + p_idx];
    const int e1 = (e1_raw >= 0 && e1_raw < n_experts) ? e1_raw : -1;
    int e2 = -1;
    if (w2 > 0.0f && r2 < n_routes) {
        const int e2_raw = rmap[r2 * 3 + p_idx];
        if (e2_raw >= 0 && e2_raw < n_experts && e2_raw != e1) e2 = e2_raw;
    }
    if (e1 < 0 && e2 < 0) return;

    const float eff_s1 = w1 * step_alpha;
    const float eff_s2 = w2 * step_alpha;

    const long s = (long)blockIdx.x;
    unsigned short* __restrict__ hp = h + r * hrow + s * n;
    if (e1 >= 0 && e2 >= 0) {
        const float* __restrict__ d1 = dir + (long)e1 * dir_e_stride + s * dir_s_stride;
        const float* __restrict__ d2 = dir + (long)e2 * dir_e_stride + s * dir_s_stride;
        for (long i = threadIdx.x; i < n; i += kThreads)
            hp[i] = f2bf(bf2f(hp[i]) + eff_s1 * d1[i] + eff_s2 * d2[i]);
    } else if (e1 >= 0) {
        const float* __restrict__ d1 = dir + (long)e1 * dir_e_stride + s * dir_s_stride;
        for (long i = threadIdx.x; i < n; i += kThreads)
            hp[i] = f2bf(bf2f(hp[i]) + eff_s1 * d1[i]);
    } else {
        const float* __restrict__ d2 = dir + (long)e2 * dir_e_stride + s * dir_s_stride;
        for (long i = threadIdx.x; i < n; i += kThreads)
            hp[i] = f2bf(bf2f(hp[i]) + eff_s2 * d2[i]);
    }
}

/* A wave's dot product of the LDS vector with a contiguous bf16 row, using 512-byte loads but

/* hc_read, its scratch sizing and mtp_enter are the rest of libr4d's r4d_hc_bf16.hip:
 * the split-K down product, the tiled up product, the fused mix/quantise finisher and the
 * fp8 trunk (kHcReadAStaticLds' 64 KiB LDS budget is a gfx12 figure). They are not ported
 * yet, so their entries (and mtp_enter's) stay in halo_stubs.cpp. */

}  // namespace

enum { HCE_X = 0, HCE_H };
enum { HCW_Y = 0, HCW_INJ, HCW_H };
enum { HCR_H = 0, HCR_W, HCR_DOWN, HCR_UP, HCR_INJW, HCR_X, HCR_INJ, HCR_Q, HCR_S, HCR_RQ, HCR_RS };


static int hc_common(const RadArgs* a, const RadTensor* h, long long* rows, long long* n,
                     long long* hc, long long* hrow, long long hc_min = 2) {
    *n  = halo_geti_or(a, "n", 0);
    *hc = halo_geti_or(a, "hc", 0);
    if (*n <= 0 || *hc < hc_min || *hc > kHcMax) return HALO_NO(RAD_E_SHAPE);
    const long long HN = *n * *hc;
    *hrow = halo_rows_pitch(h, HN, rows);
    if (*hrow < 0 || *rows <= 0) return HALO_NO(RAD_E_STRIDE);
    return RAD_OK;
}

extern "C" int halo_rad_hc_enter(const RadArgs* a, RadStream s) {
    const RadTensor* x = halo_opt(a, HCE_X);
    const RadTensor* h = halo_opt(a, HCE_H);
    if (!x || !h) return HALO_NO(RAD_E_INVAL);
    HALO_DT(x, RAD_BF16); HALO_DT(h, RAD_BF16);
    long long rows = 0, n = 0, hc = 0, hrow = 0;
    const int rc = hc_common(a, h, &rows, &n, &hc, &hrow);
    if (rc != RAD_OK) return rc;
    long long xrows = 0;
    const long long xrow = halo_rows_pitch(x, n, &xrows);
    if (xrow < 0 || xrows < rows) return HALO_NO(RAD_E_STRIDE);

    const unsigned blocks = (unsigned)((n + kThreads - 1) / kThreads);
    hipLaunchKernelGGL(hc_enter_kernel, dim3(blocks, (unsigned)rows), dim3(kThreads), 0,
                       (hipStream_t)s, (const unsigned short*)x->data, (unsigned short*)h->data,
                       (long)rows, (long)n, (int)hc, (long)xrow, (long)hrow);
    return (int)hipGetLastError();
}

extern "C" int halo_rad_hc_write(const RadArgs* a, RadStream stream) {
    const RadTensor* y   = halo_opt(a, HCW_Y);
    const RadTensor* inj = halo_opt(a, HCW_INJ);
    const RadTensor* h   = halo_opt(a, HCW_H);
    if (!y || !inj || !h) return HALO_NO(RAD_E_INVAL);
    HALO_DT(y, RAD_BF16); HALO_DT(inj, RAD_BF16); HALO_DT(h, RAD_BF16);
    long long rows = 0, n = 0, hc = 0, hrow = 0;
    const int rc = hc_common(a, h, &rows, &n, &hc, &hrow);
    if (rc != RAD_OK) return rc;
    long long yrows = 0, irows = 0;
    const long long yrow = halo_rows_pitch(y, n, &yrows);
    const long long irow = halo_rows_pitch(inj, hc, &irows);
    if (yrow < 0 || irow < 0 || yrows < rows || irows < rows) return HALO_NO(RAD_E_STRIDE);

    const unsigned blocks = (unsigned)((n + kThreads - 1) / kThreads);
    /* The chained form (halo_chain.h) where the row resolved with `chain`. */
#define HALO_HCW(CH)                                                                              \
    HALO_EMIT(stream, hc_write_kernel<CH>, dim3(blocks, (unsigned)rows), dim3(kThreads), 0,       \
              (const unsigned short*)y->data, (const unsigned short*)inj->data,                   \
              (unsigned short*)h->data, (long)rows, (long)n, (int)hc, (long)yrow, (long)irow,      \
              (long)hrow)
    const int erc = halo_geti_or(a, "chain", 0) != 0 && rows <= 64 ? HALO_HCW(r4dchain)
                                                                  : HALO_HCW(HaloUnchained);
#undef HALO_HCW
    return erc;
}

enum { HCP_H = 0, HCP_V, HCP_ON };

/* The control vector's projection. `v` is one layer's unit direction, [n], used for EVERY stream
 * (the dot is per stream against the same direction): a [hc, n] table is refused here rather than
 * read as one direction a stream, which is what a per-stream offset would silently do. */
extern "C" int halo_rad_hc_project(const RadArgs* a, RadStream stream) {
    const RadTensor* h  = halo_opt(a, HCP_H);
    const RadTensor* v  = halo_opt(a, HCP_V);
    const RadTensor* on = halo_opt(a, HCP_ON);
    if (!h || !v || !on) return HALO_NO(RAD_E_INVAL);
    HALO_DT(h, RAD_BF16); HALO_DT(v, RAD_F32); HALO_DT(on, RAD_I32);
    long long rows = 0, n = 0, hc = 0, hrow = 0;
    const int rc = hc_common(a, h, &rows, &n, &hc, &hrow, 1);
    if (rc != RAD_OK) return rc;
    long long vrows = 0, onrows = 0;
    if (halo_rows_pitch(v, n, &vrows) < 0 || (vrows != 1 && !(hc > 1 && vrows == hc)))
        return HALO_NO(RAD_E_STRIDE);
    if (halo_rows_pitch(on, 1, &onrows) < 0 || onrows < rows) return HALO_NO(RAD_E_STRIDE);
    const long vstride = (hc > 1 && vrows == hc) ? (long)n : 0L;

    return HALO_EMIT(stream, hc_project_kernel, dim3((unsigned)hc, (unsigned)rows), dim3(kThreads),
                    0, (unsigned short*)h->data, (const float*)v->data,
                    (const int32_t*)on->data, (long)rows, (long)n, (long)hrow, vstride,
                    (float)halo_getf(a, "scale", 1.0));
}

enum { HCRT_H = 0, HCRT_RTBL, HCRT_ON, HCRT_SEQ, HCRT_TOK };

extern "C" int halo_rad_hc_cast_route(const RadArgs* a, RadStream stream) {
    const RadTensor* h    = halo_opt(a, HCRT_H);
    const RadTensor* rtbl = halo_opt(a, HCRT_RTBL);
    const RadTensor* on   = halo_opt(a, HCRT_ON);
    const RadTensor* seq  = halo_opt(a, HCRT_SEQ);
    const RadTensor* tok  = halo_opt(a, HCRT_TOK);
    if (!h || !rtbl || !on || !seq) return HALO_NO(RAD_E_INVAL);
    HALO_DT(h, RAD_BF16); HALO_DT(rtbl, RAD_F32); HALO_DT(on, RAD_I32); HALO_DT(seq, RAD_I32);
    long long rows = 0, n = 0, hc = 0, hrow = 0;
    const int rc = hc_common(a, h, &rows, &n, &hc, &hrow, 1);
    if (rc != RAD_OK) return rc;
    const long long n_routes  = halo_geti_or(a, "n_routes", 1);
    const long long max_slots = halo_geti_or(a, "max_slots", 256);
    const float min_margin     = (float)halo_getf(a, "min_margin", 0.0);
    const float soft_margin    = (float)halo_getf(a, "soft_margin", 0.0);
    const float top2_min_score = (float)halo_getf(a, "top2_min_score", 0.0);
    int32_t* tok_ptr = nullptr;
    int tok_cap = 0;
    if (tok) {
        HALO_DT(tok, RAD_I32);
        tok_ptr = (int32_t*)tok->data;
        tok_cap = (tok->rank >= 1 && tok->shape[0] > 0) ? (int)tok->shape[0] : 0;
    } else if (max_slots > 256) {
        tok_ptr = (int32_t*)seq->data + 256;
        tok_cap = (int)(max_slots - 256);
    }
    return HALO_EMIT(stream, hc_cast_route_kernel, dim3((unsigned)rows), dim3(kThreads), 0,
                     (const unsigned short*)h->data, (const float*)rtbl->data,
                     (const int32_t*)on->data, (int32_t*)seq->data, tok_ptr,
                     (long)rows, (long)n, (int)hc, (long)hrow,
                     (int)n_routes, (int)max_slots, tok_cap, min_margin, soft_margin, top2_min_score);
}

enum { HCA_H = 0, HCA_DIR, HCA_RMAP, HCA_SEQ, HCA_ON, HCA_TOK };

extern "C" int halo_rad_hc_cast_add(const RadArgs* a, RadStream stream) {
    const RadTensor* h    = halo_opt(a, HCA_H);
    const RadTensor* dir  = halo_opt(a, HCA_DIR);
    const RadTensor* rmap = halo_opt(a, HCA_RMAP);
    const RadTensor* seq  = halo_opt(a, HCA_SEQ);
    const RadTensor* on   = halo_opt(a, HCA_ON);
    const RadTensor* tok  = halo_opt(a, HCA_TOK);
    if (!h || !dir || !rmap || !seq || !on) return HALO_NO(RAD_E_INVAL);
    HALO_DT(h, RAD_BF16); HALO_DT(dir, RAD_F32); HALO_DT(rmap, RAD_I32);
    HALO_DT(seq, RAD_I32); HALO_DT(on, RAD_I32);
    long long rows = 0, n = 0, hc = 0, hrow = 0;
    const int rc = hc_common(a, h, &rows, &n, &hc, &hrow, 1);
    if (rc != RAD_OK) return rc;
    const long long n_routes    = halo_geti_or(a, "n_routes", 1);
    const long long n_experts   = halo_geti_or(a, "n_experts", 1);
    const long long max_slots   = halo_geti_or(a, "max_slots", 256);
    const long long post_router = halo_geti_or(a, "post_router", 0);
    const int32_t* tok_ptr = nullptr;
    int tok_cap = 0;
    if (tok) {
        HALO_DT(tok, RAD_I32);
        tok_ptr = (const int32_t*)tok->data;
        tok_cap = (tok->rank >= 1 && tok->shape[0] > 0) ? (int)tok->shape[0] : 0;
    } else if (max_slots > 256) {
        tok_ptr = (const int32_t*)seq->data + 256;
        tok_cap = (int)(max_slots - 256);
    }
    const long long dir_nel = rad_tensor_numel(dir);
    const bool per_stream = (hc > 1 && dir_nel == n_experts * hc * n);
    if (!per_stream && dir_nel < n_experts * n) return HALO_NO(RAD_E_SHAPE);
    const long dir_e_stride = per_stream ? (long)(hc * n) : (long)n;
    const long dir_s_stride = per_stream ? (long)n : 0L;
    return HALO_EMIT(stream, hc_cast_add_kernel, dim3((unsigned)hc, (unsigned)rows), dim3(kThreads),
                     0, (unsigned short*)h->data, (const float*)dir->data,
                     (const int32_t*)rmap->data, (const int32_t*)seq->data, tok_ptr,
                     (const int32_t*)on->data,
                     (long)rows, (long)n, (int)hc, (long)hrow, dir_e_stride, dir_s_stride,
                     (int)n_routes, (int)n_experts, (int)max_slots, tok_cap, (int)post_router);
}
