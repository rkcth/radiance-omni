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

/* Conditional projection (Lee et al. 2024 CAST-style gating) — Pass 1: probe unmodified h at
 * condition_layer on prefill-last rows (phase == 2) and latch active[card * cond_slots + slot]
 * and score[card * cond_slots + slot]. */
__global__ __launch_bounds__(kThreads)
void hc_cond_probe_kernel(const unsigned short* __restrict__ h,
                          const int32_t* __restrict__ cond_on,
                          const float* __restrict__ cond_tbl,
                          float* __restrict__ cond_state,
                          long rows, long n, int hc, long hrow,
                          int layer_idx, int cond_slots, long cond_stride) {
    const long r = blockIdx.x;
    if (r >= rows) return;
    const int32_t cflag = cond_on[r];
    if ((cflag & 0xF) != 2) return;
    const int slot = (cflag >> 16) & 0xFF;
    const int card = (cflag >> 8) & 0xFF;
    if (slot < 0 || slot >= cond_slots || card < 0 || card >= 256) return;

    const float* rec = cond_tbl + (long)slot * cond_stride;
    const int clayer = __float_as_int(rec[0]);
    if (clayer < 1) return;
    const uint32_t ew  = (uint32_t)__float_as_int(rec[4]);
    const bool  ext_ok = ((ew & 0xFFFFFF00u) == 0x524B3200u);
    long long probe2_off = 0;
    if (ext_ok && ((ew & 0x2u) != 0u)) {
        const uint64_t p2lo = (uint32_t)__float_as_int(rec[10]);
        const uint64_t p2hi = (uint32_t)__float_as_int(rec[11]);
        probe2_off = (long long)((p2hi << 32) | p2lo);
    }
    const long long p2_min = (long long)cond_slots * (long long)cond_stride + 512LL * (long long)cond_slots;
    const bool  has_probe2 = (probe2_off >= p2_min && (probe2_off & 15LL) == 0 &&
                              probe2_off <= INT64_MAX - 2LL * (long long)n);
    int clayer2 = clayer;
    if (has_probe2) {
        const int raw_l2 = __float_as_int(rec[12]);
        if (raw_l2 >= 1) clayer2 = raw_l2;
    }
    const bool hit1 = (clayer == layer_idx);
    const bool hit2 = has_probe2 && (clayer2 == layer_idx);
    if (!hit1 && !hit2) return;
    const float tau    = rec[1];
    const bool  invert = __float_as_int(rec[2]) != 0;
    const bool  has_mu = __float_as_int(rec[3]) != 0;
    const float* chat  = rec + 16;
    const float* mu    = rec + 16 + n;

    const unsigned short* hp = h + r * hrow;
    const float inv_hc = 1.0f / (float)hc;
    __shared__ float s_dot[kWaves], s_ss[kWaves], s_dot2[kWaves], s_ss2[kWaves];
    if (!(hit1 && hit2)) {
        const float* p_chat   = hit1 ? chat : (cond_tbl + probe2_off);
        const float* p_mu     = p_chat + n;
        const bool   p_has_mu = hit1 ? has_mu : ((ew & 0x8u) != 0u);
        const float  p_tau    = hit1 ? tau : rec[5];
        const bool   p_inv    = hit1 ? invert : ((ew & 0x4u) != 0u);
        const bool   is_late  = has_probe2 && (hit1 ? (clayer > clayer2) : (clayer2 > clayer));
        float dot = 0.0f, ss = 0.0f;
        for (long j = threadIdx.x; j < n; j += kThreads) {
            float hv = 0.0f;
            for (int s = 0; s < hc; ++s) hv += bf2f(hp[(long)s * n + j]);
            const float d = hv * inv_hc - (p_has_mu ? p_mu[j] : 0.0f);
            dot += d * p_chat[j];
            ss  += d * d;
        }
        const float wd = halo_wave_sum(dot);
        const float ws = halo_wave_sum(ss);
        if ((threadIdx.x % kWave) == 0) {
            s_dot[threadIdx.x / kWave] = wd;
            s_ss[threadIdx.x / kWave]  = ws;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            float td = 0.0f, ts = 0.0f;
            for (int k = 0; k < kWaves; ++k) { td += s_dot[k]; ts += s_ss[k]; }
            const float score = td * rsqrtf(ts + 1e-12f);
            const bool  act   = p_inv ? (score <= p_tau) : (score >= p_tau);
            const long idx = (long)card * cond_slots + slot;
            int32_t* cact_p = reinterpret_cast<int32_t*>(cond_state);
            float*   csc_p  = cond_state + (long)256 * cond_slots;
            if (!is_late) {
                cact_p[idx] = act ? 1 : 0;
                csc_p[idx]  = score;
            } else {
                const float   early_tau = hit1 ? rec[5] : tau;
                const bool    early_inv = hit1 ? ((ew & 0x4u) != 0u) : invert;
                const int32_t prev_act  = cact_p[idx];
                const float   prev_sc   = csc_p[idx];
                const float   m_early   = early_inv ? (early_tau - prev_sc) : (prev_sc - early_tau);
                const float   m_late    = p_inv     ? (p_tau     - score)   : (score   - p_tau);
                cact_p[idx] = (prev_act != 0 || act) ? 1 : 0;
                csc_p[idx]  = (m_late > m_early || (m_early != m_early)) ? score : prev_sc;
            }
        }
        return;
    }

    const float tau2    = rec[5];
    const bool  invert2 = (ew & 0x4u) != 0u;
    const bool  has_mu2 = (ew & 0x8u) != 0u;
    const float* chat2  = cond_tbl + probe2_off;
    const float* mu2    = chat2 + n;
    const bool share_ss = (!has_mu && !has_mu2);
    float dot1 = 0.0f, ss1 = 0.0f, dot2 = 0.0f, ss2 = 0.0f;
    for (long j = threadIdx.x; j < n; j += kThreads) {
        float hv = 0.0f;
        for (int s = 0; s < hc; ++s) hv += bf2f(hp[(long)s * n + j]);
        const float hbar = hv * inv_hc;
        const float d1 = hbar - (has_mu ? mu[j] : 0.0f);
        dot1 += d1 * chat[j];
        ss1  += d1 * d1;
        const float d2 = has_mu2 ? (hbar - mu2[j]) : hbar;
        dot2 += d2 * chat2[j];
        if (!share_ss) ss2 += d2 * d2;
    }
    const float wd1 = halo_wave_sum(dot1);
    const float ws1 = halo_wave_sum(ss1);
    const float wd2 = halo_wave_sum(dot2);
    const float ws2 = share_ss ? ws1 : halo_wave_sum(ss2);
    if ((threadIdx.x % kWave) == 0) {
        const int wi = threadIdx.x / kWave;
        s_dot[wi]  = wd1;
        s_ss[wi]   = ws1;
        s_dot2[wi] = wd2;
        s_ss2[wi]  = ws2;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float td1 = 0.0f, ts1 = 0.0f, td2 = 0.0f, ts2 = 0.0f;
        for (int k = 0; k < kWaves; ++k) {
            td1 += s_dot[k];  ts1 += s_ss[k];
            td2 += s_dot2[k]; ts2 += s_ss2[k];
        }
        const float score1 = td1 * rsqrtf(ts1 + 1e-12f);
        const float score2 = td2 * rsqrtf(ts2 + 1e-12f);
        const bool  act1   = invert  ? (score1 <= tau)  : (score1 >= tau);
        const bool  act2   = invert2 ? (score2 <= tau2) : (score2 >= tau2);
        const float m1     = invert  ? (tau - score1)   : (score1 - tau);
        const float m2     = invert2 ? (tau2 - score2)  : (score2 - tau2);
        const long idx = (long)card * cond_slots + slot;
        reinterpret_cast<int32_t*>(cond_state)[idx] = (act1 || act2) ? 1 : 0;
        cond_state[(long)256 * cond_slots + idx] = (m2 > m1) ? score2 : score1;
    }
}

/* Conditional projection — Pass 2: identical arithmetic to hc_project_kernel, gated by
 * active[card * cond_slots + slot] whenever cond_on[r] != 0, plus optional rank-2 projection. */
__global__ __launch_bounds__(kThreads)
void hc_project_cond_kernel(unsigned short* __restrict__ h, const float* __restrict__ v,
                            const int32_t* __restrict__ on,
                            const int32_t* __restrict__ cond_on,
                            const float* __restrict__ cond_tbl,
                            const float* __restrict__ cond_state,
                            long rows, long n, long hrow, long vstride, float scale,
                            int layer_idx, int cond_slots, long cond_stride) {
    const long r = blockIdx.y;
    if (r >= rows) return;
    const int32_t sw = on[r];
    if (sw == 0) return;
    int rslot = -1;
    const int32_t cflag = cond_on[r];
    if (cflag != 0) {
        const int ph   = cflag & 0xF;
        const int slot = (cflag >> 16) & 0xFF;
        const int card = (cflag >> 8) & 0xFF;
        if (slot < 0 || slot >= cond_slots || card < 0 || card >= 256 || ph == 1) return;
        if (ph == 2) {
            const float* rec = cond_tbl + (long)slot * cond_stride;
            const int clayer = __float_as_int(rec[0]);
            if (clayer < 1) return;
            int early_layer = clayer;
            const uint32_t ew = (uint32_t)__float_as_int(rec[4]);
            if ((ew & 0xFFFFFF00u) == 0x524B3200u && (ew & 0x2u) != 0u) {
                const uint64_t p2lo = (uint32_t)__float_as_int(rec[10]);
                const uint64_t p2hi = (uint32_t)__float_as_int(rec[11]);
                const long long p2off = (long long)((p2hi << 32) | p2lo);
                const long long p2_min = (long long)cond_slots * (long long)cond_stride + 512LL * (long long)cond_slots;
                if (p2off >= p2_min && (p2off & 15LL) == 0 &&
                    p2off <= INT64_MAX - 2LL * (long long)n) {
                    const int clayer2 = __float_as_int(rec[12]);
                    if (clayer2 >= 1 && clayer2 < early_layer) early_layer = clayer2;
                }
            }
            if (layer_idx < early_layer) return;
        }
        const int32_t act = reinterpret_cast<const int32_t*>(cond_state)[(long)card * cond_slots + slot];
        if (act == 0) return;
        rslot = slot;
    } else if (sw > 0) {
        const uint32_t ew0 = (uint32_t)__float_as_int(cond_tbl[4]);
        if ((ew0 & 0xFFFFFF00u) == 0x524B3200u) {
            if (cond_slots == 1) {
                rslot = 0;
            } else {
                const uint64_t blo = (uint32_t)__float_as_int(cond_tbl[8]);
                const uint64_t bhi = (uint32_t)__float_as_int(cond_tbl[9]);
                const long long belems = (long long)((bhi << 32) | blo);
                if (belems > 0 && (((long long)sw - 1LL) % belems) == 0)
                    rslot = (int)(((long long)sw - 1LL) / belems);
            }
        }
    }
    const long s = (long)blockIdx.x;
    unsigned short* hp = h + r * hrow + s * n;
    if (sw < 0) {
        const float* __restrict__ d = v + (-(long)sw - 1) + s * vstride;
        for (long i = threadIdx.x; i < n; i += kThreads)
            hp[i] = f2bf(bf2f(hp[i]) + scale * d[i]);
        return;
    }
    long long dir2_off = 0;
    if (rslot >= 0 && rslot < cond_slots) {
        const float* rec = cond_tbl + (long)rslot * cond_stride;
        const uint32_t ew = (uint32_t)__float_as_int(rec[4]);
        if ((ew & 0xFFFFFF00u) == 0x524B3200u && (ew & 0x1u) != 0u) {
            const uint64_t lo = (uint32_t)__float_as_int(rec[6]);
            const uint64_t hi = (uint32_t)__float_as_int(rec[7]);
            dir2_off = (long long)((hi << 32) | lo);
        }
    }
    const float* __restrict__ d = v + ((long)sw - 1) + s * vstride;
    __shared__ float s_g[kWaves], s_g2[kWaves];
    if (dir2_off > 0) {
        const float* __restrict__ d2 = d + dir2_off;
        float acc1 = 0.0f, acc2 = 0.0f;
        for (long i = threadIdx.x; i < n; i += kThreads) {
            const float hv = bf2f(hp[i]);
            acc1 += hv * d[i];
            acc2 += hv * d2[i];
        }
        const float w1 = halo_wave_sum(acc1);
        const float w2 = halo_wave_sum(acc2);
        if ((threadIdx.x % kWave) == 0) {
            s_g[threadIdx.x / kWave]  = w1;
            s_g2[threadIdx.x / kWave] = w2;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            float g1 = 0.0f, g2 = 0.0f;
            for (int k = 0; k < kWaves; ++k) { g1 += s_g[k]; g2 += s_g2[k]; }
            s_g[0]  = g1 * scale;
            s_g2[0] = g2 * scale;
        }
        __syncthreads();
        const float g1 = s_g[0], g2 = s_g2[0];
        for (long i = threadIdx.x; i < n; i += kThreads)
            hp[i] = f2bf(bf2f(hp[i]) - g1 * d[i] - g2 * d2[i]);
        return;
    }
    float acc = 0.0f;
    for (long i = threadIdx.x; i < n; i += kThreads) acc += bf2f(hp[i]) * d[i];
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
__device__ __forceinline__ int32_t halo_cast_select_route(
    const float* s_scores, int n_routes, const float* bias, int has_meta,
    uint32_t head_mask, uint32_t ctx_bits,
    float min_margin, float soft_margin, float top2_min_score) {
    int best1_r = -1, best2_r = -1, n_elig = 0;
    float best1_s = -1e30f, best2_s = -1e30f, best3_s = -1e30f;
    for (int c = 0; c < n_routes && c < 16; ++c) {
        if (((head_mask >> c) & 1u) == 0u) continue;
        if (has_meta) {
            const uint32_t meta = (uint32_t)(int)bias[n_routes + c];
            const uint32_t req  = (meta >> 16) & 0xFu;
            const uint32_t forb = (meta >> 20) & 0xFu;
            if (((ctx_bits & req) != req) || ((ctx_bits & forb) != 0u)) continue;
        }
        ++n_elig;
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
    if (n_elig <= 0 || best1_r < 0) return -1;
    bool top2_active = false;
    if (has_meta && top2_min_score > 0.0f && n_elig >= 2 && best2_r >= 0 &&
        best2_s >= top2_min_score) {
        const uint32_t cmask = ((uint32_t)(int)bias[n_routes + best1_r]) & 0xFFFFu;
        top2_active = ((cmask >> best2_r) & 1u) != 0;
    }
    const float margin = (n_elig == 1)
        ? 1e9f
        : (top2_active
            ? ((n_elig >= 3) ? (best1_s - best3_s) : (best1_s - 0.0f))
            : (best1_s - best2_s));
    int best = best1_r;
    if (n_elig > 1 && margin < min_margin) best = -1;
    if (best < 0) return -1;
    float w1 = 1.0f;
    int cq = 0;
    if (soft_margin > 0.0f && n_routes > 1) {
        float conf = (n_elig == 1) ? 1.0f : (margin / soft_margin);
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
    return (w2_q6 << 17) | (cq << 8) | (r2_pack << 4) | (best & 0xF);
}

__device__ __forceinline__ bool halo_row_writes_think(int32_t flag, int seq_slots, int* out_slot) {
    const bool per_tok = (flag & 0x10) != 0;
    const int ph = flag & 0xF;
    if (!per_tok && ph != 1 && ph != 5 && ph != 6) return false;
    if (per_tok && ph == 0) return false;
    const int slot = (flag >> 8) & 0xFF;
    const bool ws = (!per_tok || ph == 1 || ph == 5) &&
                    slot >= 0 && slot < seq_slots && (!per_tok || slot < 256);
    if (out_slot) *out_slot = slot;
    return ws;
}

__device__ __forceinline__ bool halo_row_writes_out(int32_t flag, int out_slots, int* out_slot) {
    if ((flag & 0x40) == 0 || out_slots <= 0) return false;
    const bool per_tok = (flag & 0x10) != 0;
    const bool also_out = (flag & 0x80) != 0;
    const int ph = flag & 0xF;
    const bool is_out_only = (ph == 7) && !per_tok;
    if (!is_out_only && !(also_out && (ph == 1 || ph == 5 || ph == 6))) return false;
    const int slot = (flag >> 8) & 0xFF;
    if (out_slot) *out_slot = slot;
    return slot >= 0 && slot < out_slots;
}

__global__ __launch_bounds__(kThreads)
void hc_cast_route_kernel(const unsigned short* __restrict__ h,
                          const float* __restrict__ rtbl,
                          const int32_t* __restrict__ on,
                          int32_t* __restrict__ seq_route,
                          int32_t* __restrict__ tok_route,
                          float* __restrict__ ood_dist,
                          long rows, long n, int hc, long hrow,
                          int n_routes, int max_slots, int total_seq_elems,
                          int tok_cap, int ood_cap, int has_meta,
                          int ood_rank, int ood_whiten_mode, int router_full_stream,
                          float min_margin, float soft_margin, float top2_min_score) {
    const long r = blockIdx.x;
    if (r >= rows) return;
    const int32_t flag = on[r];
    const bool per_tok = (flag & 0x10) != 0;
    const uint32_t turn_ctx = ((uint32_t)flag >> 16) & 0xFu;
    const int ph = flag & 0xF;
    const int32_t* fmeta = ((flag & 0x40) != 0 && total_seq_elems >= 16)
                               ? (seq_route + (total_seq_elems - 16)) : nullptr;
    const bool fact_hdr_ok = (fmeta != nullptr && fmeta[0] == 0x48415432);
    const int out_slots = fact_hdr_ok ? fmeta[4] : 0;
    int32_t* sr_out = (fact_hdr_ok && out_slots > 0 && out_slots <= total_seq_elems - 16)
                          ? (seq_route + (total_seq_elems - 16 - out_slots)) : nullptr;
    const bool fact_mode = (sr_out != nullptr);
    const bool is_out_only = (ph == 7) && !per_tok && fact_mode;
    if (!per_tok && ph != 1 && ph != 5 && ph != 6 && !is_out_only) return;
    if (per_tok && ph == 0) return;
    const int slot = (flag >> 8) & 0xFF;
    const int eff_seq_slots = sr_out
                                  ? ((max_slots < total_seq_elems - 16 - out_slots)
                                         ? max_slots : (total_seq_elems - 16 - out_slots))
                                  : max_slots;
    const bool write_tok  = per_tok && tok_route != nullptr && (int)r < tok_cap;
    bool       write_slot = !is_out_only && halo_row_writes_think(flag, eff_seq_slots, nullptr);
    bool       write_out  = fact_mode && halo_row_writes_out(flag, out_slots, nullptr);
    /* Enforce libref's deterministic "last row wins" rule independently for THINK and OUTPUT slots. */
    if (write_slot) {
        for (long r2 = r + 1; r2 < rows; ++r2) {
            int s2 = -1;
            if (halo_row_writes_think(on[r2], eff_seq_slots, &s2) && s2 == slot) {
                write_slot = false;
                break;
            }
        }
    }
    if (write_out) {
        for (long r2 = r + 1; r2 < rows; ++r2) {
            int s2 = -1;
            if (halo_row_writes_out(on[r2], out_slots, &s2) && s2 == slot) {
                write_out = false;
                break;
            }
        }
    }
    if (!write_tok && !write_slot && !write_out) return;

    const unsigned short* hp = h + r * hrow;
    const float* mu = rtbl;
    const bool full_stream = (router_full_stream != 0) && (hc > 1);
    const long rw = full_stream ? ((long)hc * n) : n;
    const float inv_hc = 1.0f / (float)hc;

    float ss = 0.0f;
    if (full_stream) {
        for (long j = threadIdx.x; j < rw; j += kThreads) {
            const float d = bf2f(hp[j]) - mu[j];
            ss += d * d;
        }
    } else {
        for (long j = threadIdx.x; j < n; j += kThreads) {
            float hv = 0.0f;
            for (int s = 0; s < hc; ++s) hv += bf2f(hp[(long)s * n + j]);
            const float d = hv * inv_hc - mu[j];
            ss += d * d;
        }
    }
    __shared__ float s_red[kWaves];
    float w = halo_wave_sum(ss);
    if ((threadIdx.x % kWave) == 0) s_red[threadIdx.x / kWave] = w;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int k = 0; k < kWaves; ++k) tot += s_red[k];
        s_red[0] = rsqrtf(tot + 1e-12f);
        s_red[1] = tot;
    }
    __syncthreads();
    const float inv_norm = s_red[0];
    const float ss_tot   = s_red[1];

    /* Optional Rank-R Subspace / Diagonal-Whitened OOD Router Abstention (0% overhead when off). */
    if (ood_rank > 0 || ood_whiten_mode > 0) {
        const float* ood_hdr = rtbl + (long)(1 + n_routes) * rw + 2 * n_routes;
        const float tau_ood  = ood_hdr[0];
        const float* u_ood   = ood_hdr + 1;
        const float* ws      = (ood_whiten_mode > 0) ? (u_ood + (long)ood_rank * rw) : nullptr;
        __shared__ float s_proj_sq;
        __shared__ float s_ood_scale;
        __shared__ float s_ood_zsq;
        __shared__ int   s_abstain;
        if (threadIdx.x == 0) {
            s_proj_sq   = 0.0f;
            s_ood_scale = inv_norm;
            s_ood_zsq   = ss_tot * inv_norm * inv_norm;
            s_abstain   = 0;
        }
        __syncthreads();
        if (ws != nullptr) {
            float ss_w = 0.0f;
            if (full_stream) {
                for (long j = threadIdx.x; j < rw; j += kThreads) {
                    const float wd = (bf2f(hp[j]) - mu[j]) * ws[j];
                    ss_w += wd * wd;
                }
            } else {
                for (long j = threadIdx.x; j < n; j += kThreads) {
                    float hv = 0.0f;
                    for (int s = 0; s < hc; ++s) hv += bf2f(hp[(long)s * n + j]);
                    const float wd = (hv * inv_hc - mu[j]) * ws[j];
                    ss_w += wd * wd;
                }
            }
            float wsum = halo_wave_sum(ss_w);
            if ((threadIdx.x % kWave) == 0) s_red[threadIdx.x / kWave] = wsum;
            __syncthreads();
            if (threadIdx.x == 0) {
                float tot = 0.0f;
                for (int wi = 0; wi < kWaves; ++wi) tot += s_red[wi];
                if (ood_whiten_mode == 2) {
                    s_ood_scale = 1.0f;
                    s_ood_zsq   = tot;
                } else {
                    const float sc = rsqrtf(tot + 1e-12f);
                    s_ood_scale = sc;
                    s_ood_zsq   = tot * sc * sc;
                }
            }
            __syncthreads();
        }
        const float ood_scale = s_ood_scale;
        for (int k = 0; k < ood_rank; ++k) {
            const float* uk = u_ood + (long)k * rw;
            float acc = 0.0f;
            if (full_stream) {
                if (ws != nullptr) {
                    for (long j = threadIdx.x; j < rw; j += kThreads)
                        acc += ((bf2f(hp[j]) - mu[j]) * ws[j]) * uk[j];
                } else {
                    for (long j = threadIdx.x; j < rw; j += kThreads)
                        acc += (bf2f(hp[j]) - mu[j]) * uk[j];
                }
            } else {
                if (ws != nullptr) {
                    for (long j = threadIdx.x; j < n; j += kThreads) {
                        float hv = 0.0f;
                        for (int s = 0; s < hc; ++s) hv += bf2f(hp[(long)s * n + j]);
                        acc += ((hv * inv_hc - mu[j]) * ws[j]) * uk[j];
                    }
                } else {
                    for (long j = threadIdx.x; j < n; j += kThreads) {
                        float hv = 0.0f;
                        for (int s = 0; s < hc; ++s) hv += bf2f(hp[(long)s * n + j]);
                        acc += (hv * inv_hc - mu[j]) * uk[j];
                    }
                }
            }
            float wsum = halo_wave_sum(acc);
            if ((threadIdx.x % kWave) == 0) s_red[threadIdx.x / kWave] = wsum;
            __syncthreads();
            if (threadIdx.x == 0) {
                float tot = 0.0f;
                for (int wi = 0; wi < kWaves; ++wi) tot += s_red[wi];
                const float pk = tot * ood_scale;
                s_proj_sq += pk * pk;
            }
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            const float d_ood = sqrtf(fmaxf(0.0f, s_ood_zsq - s_proj_sq));
            if (write_slot && ood_dist != nullptr && slot < ood_cap) ood_dist[slot] = d_ood;
            if (tau_ood > 0.0f && d_ood > tau_ood) {
                s_abstain = 1;
                if (write_tok)  tok_route[r]    = -1;
                if (write_slot) seq_route[slot] = -1;
                if (write_out)  sr_out[slot]    = -1;
            }
        }
        __syncthreads();
        if (s_abstain) return;
    }

    const float* bias = rtbl + (long)(1 + n_routes) * rw;
    __shared__ float s_scores[16];
    for (int c = 0; c < n_routes && c < 16; ++c) {
        const float* wc = rtbl + (long)(1 + c) * rw;
        float acc = 0.0f;
        if (full_stream) {
            for (long j = threadIdx.x; j < rw; j += kThreads)
                acc += (bf2f(hp[j]) - mu[j]) * wc[j];
        } else {
            for (long j = threadIdx.x; j < n; j += kThreads) {
                float hv = 0.0f;
                for (int s = 0; s < hc; ++s) hv += bf2f(hp[(long)s * n + j]);
                acc += (hv * inv_hc - mu[j]) * wc[j];
            }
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
        if (write_tok || write_slot) {
            const uint32_t tmask = fact_mode ? ((uint32_t)fmeta[1] & 0xFFFFu) : 0xFFFFu;
            const int32_t out_val = halo_cast_select_route(
                s_scores, n_routes, bias, has_meta, tmask, turn_ctx,
                min_margin, soft_margin, top2_min_score);
            if (write_tok)  tok_route[r]    = out_val;
            if (write_slot) seq_route[slot] = out_val;
        }
        if (write_out) {
            const uint32_t omask = (uint32_t)fmeta[2] & 0xFFFFu;
            const float out_mm   = (fmeta[3] >= 0) ? __int_as_float(fmeta[3]) : min_margin;
            sr_out[slot] = halo_cast_select_route(
                s_scores, n_routes, bias, has_meta, omask, 0u,
                out_mm, soft_margin, top2_min_score);
        }
    }
}

/* ============================================================== hc_cast_add
 *
 * Sequence-latched CAST steering (additive, per-stream norm_preserving, per-stream
 * clamped_norm_preserving, plus optional commit-only PID token gates). Zero reduction overhead
 * when mode == 0 (additive). */
__device__ __forceinline__ double halo_wave_sum_f64(double v) {
    v += __builtin_bit_cast(double, halo_xor_lane_u64<16>(__builtin_bit_cast(unsigned long long, v)));
    v += __builtin_bit_cast(double, halo_xor_lane_u64<8>(__builtin_bit_cast(unsigned long long, v)));
    v += __builtin_bit_cast(double, halo_xor_lane_u64<4>(__builtin_bit_cast(unsigned long long, v)));
    v += __builtin_bit_cast(double, halo_xor_lane_u64<2>(__builtin_bit_cast(unsigned long long, v)));
    v += __builtin_bit_cast(double, halo_xor_lane_u64<1>(__builtin_bit_cast(unsigned long long, v)));
    return v;
}

__device__ __forceinline__ void halo_apply_stream_steer_bf16(
    unsigned short* __restrict__ hp, long n,
    const float* __restrict__ d1, float s1,
    const float* __restrict__ d2, float s2,
    int mode, float target_proj, double* s_red) {
    if (mode == 0) {
        if (d1 && d2) {
            for (long i = threadIdx.x; i < n; i += kThreads)
                hp[i] = f2bf(bf2f(hp[i]) + s1 * d1[i] + s2 * d2[i]);
        } else if (d1) {
            for (long i = threadIdx.x; i < n; i += kThreads)
                hp[i] = f2bf(bf2f(hp[i]) + s1 * d1[i]);
        } else if (d2) {
            for (long i = threadIdx.x; i < n; i += kThreads)
                hp[i] = f2bf(bf2f(hp[i]) + s2 * d2[i]);
        }
        __syncthreads();
        return;
    }
    double l_hsq = 0.0, l_vsq = 0.0, l_hv = 0.0;
    for (long i = threadIdx.x; i < n; i += kThreads) {
        const double hj = static_cast<double>(bf2f(hp[i]));
        double vj = 0.0;
        if (d1) vj += static_cast<double>(s1) * static_cast<double>(d1[i]);
        if (d2) vj += static_cast<double>(s2) * static_cast<double>(d2[i]);
        l_hsq += hj * hj;
        l_vsq += vj * vj;
        l_hv  += hj * vj;
    }
    const double w_hsq = halo_wave_sum_f64(l_hsq);
    const double w_vsq = halo_wave_sum_f64(l_vsq);
    const double w_hv  = halo_wave_sum_f64(l_hv);
    if ((threadIdx.x % kWave) == 0) {
        const int wi = threadIdx.x / kWave;
        s_red[wi]              = w_hsq;
        s_red[kWaves + wi]     = w_vsq;
        s_red[2 * kWaves + wi] = w_hv;
    }
    __syncthreads();
    if (mode == 4) {
        if (threadIdx.x == 0) {
            double h_sq = 0.0, v_sq = 0.0, hv = 0.0;
            for (int wi = 0; wi < kWaves; ++wi) {
                h_sq += s_red[wi];
                v_sq += s_red[kWaves + wi];
                hv   += s_red[2 * kWaves + wi];
            }
            int active = 0;
            double h_norm = 0.0, v_norm = 0.0, c0 = 0.0, c_star = 0.0, proj_scale = 0.0;
            if (isfinite(h_sq) && isfinite(v_sq) && isfinite(hv) &&
                h_sq > 1e-24 && v_sq > 1e-24 && isfinite(target_proj)) {
                h_norm = sqrt(h_sq);
                v_norm = sqrt(v_sq);
                const double proj = hv / v_norm;
                c0     = fmin(1.0, fmax(-1.0, proj / h_norm));
                c_star = fmin(1.0, fmax(-1.0, static_cast<double>(target_proj)));
                if (c0 < c_star) {
                    active = 1;
                    proj_scale = hv / v_sq;
                }
            }
            s_red[0] = active ? 1.0 : 0.0;
            s_red[1] = proj_scale;
            s_red[2] = h_sq;
            s_red[3] = h_norm;
            s_red[4] = v_norm;
            s_red[5] = c0;
            s_red[6] = c_star;
        }
        __syncthreads();
        const int active = (s_red[0] != 0.0);
        const double proj_scale = s_red[1];
        const double h_sq   = s_red[2];
        const double h_norm = s_red[3];
        const double v_norm = s_red[4];
        const double c0     = s_red[5];
        const double c_star = s_red[6];
        __syncthreads();
        if (!active) return;
        double l_psq = 0.0;
        for (long i = threadIdx.x; i < n; i += kThreads) {
            const double hj = static_cast<double>(bf2f(hp[i]));
            double vj = 0.0;
            if (d1) vj += static_cast<double>(s1) * static_cast<double>(d1[i]);
            if (d2) vj += static_cast<double>(s2) * static_cast<double>(d2[i]);
            const double pj = hj - proj_scale * vj;
            l_psq += pj * pj;
        }
        const double w_psq = halo_wave_sum_f64(l_psq);
        if ((threadIdx.x % kWave) == 0) s_red[threadIdx.x / kWave] = w_psq;
        __syncthreads();
        if (threadIdx.x == 0) {
            double perp_sq = 0.0;
            for (int wi = 0; wi < kWaves; ++wi) perp_sq += s_red[wi];
            const double alpha = (v_norm < 1.0) ? v_norm : 1.0;
            double c_new = c_star;
            double s_new = sqrt(fmax(0.0, 1.0 - c_star * c_star));
            if (alpha < 1.0) {
                const double th0 = acos(c0);
                const double th1 = acos(c_star);
                const double th  = th0 - alpha * (th0 - th1);
                c_new = cos(th);
                s_new = sin(th);
            }
            int do_write = 0;
            double a_v = 0.0, a_p = 0.0;
            if (!isfinite(perp_sq)) {
                do_write = 0;
            } else if (perp_sq <= 1e-12 * h_sq) {
                if (c_new >= 1.0 - 1e-6) {
                    a_v = h_norm / v_norm;
                    a_p = 0.0;
                    do_write = 1;
                }
            } else {
                const double perp_norm = sqrt(perp_sq);
                a_v = (h_norm * c_new) / v_norm;
                a_p = (h_norm * s_new) / perp_norm;
                do_write = 1;
            }
            s_red[0] = do_write ? 1.0 : 0.0;
            s_red[1] = a_v;
            s_red[2] = a_p;
        }
        __syncthreads();
        const int do_write = (s_red[0] != 0.0);
        const double a_v = s_red[1];
        const double a_p = s_red[2];
        __syncthreads();
        if (!do_write) return;
        for (long i = threadIdx.x; i < n; i += kThreads) {
            const double hj = static_cast<double>(bf2f(hp[i]));
            double vj = 0.0;
            if (d1) vj += static_cast<double>(s1) * static_cast<double>(d1[i]);
            if (d2) vj += static_cast<double>(s2) * static_cast<double>(d2[i]);
            const double pj = hj - proj_scale * vj;
            hp[i] = f2bf(static_cast<float>(a_v * vj + a_p * pj));
        }
        __syncthreads();
        return;
    }
    if (threadIdx.x == 0) {
        double h_sq = 0.0, v_sq = 0.0, hv = 0.0;
        for (int wi = 0; wi < kWaves; ++wi) {
            h_sq += s_red[wi];
            v_sq += s_red[kWaves + wi];
            hv   += s_red[2 * kWaves + wi];
        }
        double step = 0.0, renorm = 1.0;
        if (isfinite(h_sq) && isfinite(v_sq) && isfinite(hv) && h_sq > 1e-24 && v_sq > 1e-24) {
            const double h_norm = sqrt(h_sq);
            const double v_norm = sqrt(v_sq);
            if (mode == 2 || mode == 3) {
                if (isfinite(target_proj)) {
                    const double proj = hv / v_norm;
                    const double t_star = (mode == 3) ? (static_cast<double>(target_proj) * h_norm)
                                                      : static_cast<double>(target_proj);
                    double delta = t_star - proj;
                    if (delta > 0.0) {
                        if (delta > v_norm) delta = v_norm;
                        step = delta / v_norm;
                        const double post_sq = h_sq + 2.0 * delta * proj + delta * delta;
                        renorm = h_norm / sqrt(fmax(post_sq, 1e-24));
                    }
                }
            } else {
                step = 1.0;
                const double post_sq = h_sq + 2.0 * hv + v_sq;
                renorm = h_norm / sqrt(fmax(post_sq, 1e-24));
            }
        }
        s_red[0] = step;
        s_red[1] = renorm;
    }
    __syncthreads();
    const float step = static_cast<float>(s_red[0]);
    const float renorm = static_cast<float>(s_red[1]);
    __syncthreads();
    if (step == 0.0f) return;
    if (d1 && d2) {
        for (long i = threadIdx.x; i < n; i += kThreads)
            hp[i] = f2bf((bf2f(hp[i]) + step * (s1 * d1[i] + s2 * d2[i])) * renorm);
    } else if (d1) {
        for (long i = threadIdx.x; i < n; i += kThreads)
            hp[i] = f2bf((bf2f(hp[i]) + step * s1 * d1[i]) * renorm);
    } else if (d2) {
        for (long i = threadIdx.x; i < n; i += kThreads)
            hp[i] = f2bf((bf2f(hp[i]) + step * s2 * d2[i]) * renorm);
    }
    __syncthreads();
}

__global__ __launch_bounds__(kThreads)
void hc_cast_add_kernel(unsigned short* __restrict__ h,
                        const float* __restrict__ dir,
                        const int32_t* __restrict__ rmap,
                        const int32_t* __restrict__ seq_route,
                        const int32_t* __restrict__ tok_route,
                        const int32_t* __restrict__ on,
                        const float* __restrict__ gate_u,
                        const float* __restrict__ gate_tbl,
                        long rows, long n, int hc, long hrow,
                        long dir_e_stride, long dir_s_stride, long rmap_nel,
                        int n_routes, int n_experts, int max_slots, int total_seq_elems, int tok_cap,
                        int post_router, int inject_mode, float target_proj,
                        int layer_idx, int n_gates) {
    const long r = blockIdx.y;
    if (r >= rows) return;
    const int32_t flag = on[r];
    const bool per_tok = (flag & 0x10) != 0;
    const int phase = flag & 0xF;
    const bool base_phase_ok =
        (!per_tok || post_router) &&
        ((phase >= 2 && phase <= 4) ||
         ((phase == 5 || phase == 6 || phase == 8 || phase == 9) && post_router));
    const long s = (long)blockIdx.x;
    unsigned short* __restrict__ hp = h + r * hrow + s * n;
    __shared__ double s_red[3 * kWaves];

    if (base_phase_ok) {
        const int eff_phase = (phase == 5 || phase == 6 || phase == 8) ? 4 : (phase == 9 ? 2 : phase);
        int32_t sr_val = -1;
        if (per_tok) {
            if (tok_route && (int)r < tok_cap) sr_val = tok_route[r];
        } else {
            const int slot = (flag >> 8) & 0xFF;
            const int32_t* fmeta = ((flag & 0x40) != 0 && total_seq_elems >= 16)
                                       ? (seq_route + (total_seq_elems - 16)) : nullptr;
            const bool fact_hdr_ok = (fmeta != nullptr && fmeta[0] == 0x48415432);
            const int out_slots = fact_hdr_ok ? fmeta[4] : 0;
            const int32_t* sr_out = (fact_hdr_ok && out_slots > 0 && out_slots <= total_seq_elems - 16)
                                        ? (seq_route + (total_seq_elems - 16 - out_slots)) : nullptr;
            if (eff_phase == 4 && sr_out != nullptr) {
                if (slot >= 0 && slot < out_slots) sr_val = sr_out[slot];
            } else {
                const int eff_seq_slots = sr_out
                                              ? ((max_slots < total_seq_elems - 16 - out_slots)
                                                     ? max_slots : (total_seq_elems - 16 - out_slots))
                                              : max_slots;
                if (slot >= 0 && slot < eff_seq_slots) sr_val = seq_route[slot];
            }
        }
        if (sr_val >= 0) {
            const int r1 = sr_val & 0xF;
            const int r2 = (sr_val >> 4) & 0xF;
            if (r1 < n_routes) {
                const int sq = (flag >> 20) & 0x3FF;
                const float step_alpha = sq ? (float)sq * (1.0f / 128.0f) : 1.0f;
                const int cq = (sr_val >> 8) & 0x1FF;
                const float w1 = cq ? (float)cq * (1.0f / 128.0f) : 1.0f;
                const int w2_q6 = (sr_val >> 17) & 0x7F;
                const float w2 = (float)w2_q6 * (1.0f / 64.0f);

                const int p_idx = eff_phase - 2;
                const int e1_raw = rmap[r1 * 3 + p_idx];
                const int e1 = (e1_raw >= 0 && e1_raw < n_experts) ? e1_raw : -1;
                int e2 = -1;
                if (w2 > 0.0f && r2 < n_routes) {
                    const int e2_raw = rmap[r2 * 3 + p_idx];
                    if (e2_raw >= 0 && e2_raw < n_experts && e2_raw != e1) e2 = e2_raw;
                }
                if (e1 >= 0 || e2 >= 0) {
                    const float eff_s1 = w1 * step_alpha;
                    const float eff_s2 = w2 * step_alpha;
                    int row_mode = (inject_mode == 5) ? 4 : ((inject_mode == 4) ? 3 : inject_mode);
                    int mode_e = (e1 >= 0) ? e1 : e2;
                    if (inject_mode == 3) {
                        const long mode_off = (long)n_routes * 3;
                        const int m1 = (e1 >= 0 && mode_off + e1 < rmap_nel) ? rmap[mode_off + e1] : 0;
                        const int m2 = (e2 >= 0 && mode_off + e2 < rmap_nel) ? rmap[mode_off + e2] : 0;
                        row_mode = (m1 >= m2) ? m1 : m2;
                        if ((row_mode >= 2 && row_mode <= 4) && m1 != row_mode && m2 == row_mode) mode_e = e2;
                    }
                    float tp = target_proj;
                    if (inject_mode == 3 && (row_mode >= 2 && row_mode <= 4) && mode_e >= 0 && layer_idx >= 0) {
                        const int s_cnt = (dir_s_stride > 0) ? hc : 1;
                        const long tp_idx = (long)n_routes * 3 + n_experts +
                                            ((long)layer_idx * n_experts + mode_e) * s_cnt +
                                            ((dir_s_stride > 0) ? s : 0L);
                        if (tp_idx >= 0 && tp_idx < rmap_nel) tp = __int_as_float(rmap[tp_idx]);
                    }
                    const float* d1 = (e1 >= 0) ? (dir + (long)e1 * dir_e_stride + s * dir_s_stride) : nullptr;
                    const float* d2 = (e2 >= 0) ? (dir + (long)e2 * dir_e_stride + s * dir_s_stride) : nullptr;
                    halo_apply_stream_steer_bf16(hp, n, d1, eff_s1, d2, eff_s2, row_mode, tp, s_red);
                }
            }
        }
    }

    if (n_gates > 0 && gate_u && gate_tbl && phase != 0) {
        const int active_k = min(n_gates, min((int)gate_tbl[0], 4));
        const bool per_gate_mu = ((int)gate_tbl[2] & 1) != 0;
        const int s_cnt = (dir_s_stride > 0) ? hc : 1;
        const long tp_base = (long)n_routes * 3 + n_experts;
        for (int k = 0; k < active_k; ++k) {
            const float u = gate_u[r * n_gates + k];
            if (!(u > 0.0f)) continue;
            const float* cfg = gate_tbl + 16 + k * 16;
            const int ge = (int)cfg[9];
            if (ge < 0 || ge >= n_experts) continue;
            const int gm = (int)cfg[10];
            float gt = cfg[11];
            if (per_gate_mu && inject_mode == 3 && (gm >= 2 && gm <= 4) && layer_idx >= 0) {
                const long tp_idx = tp_base + ((long)layer_idx * n_experts + ge) * s_cnt +
                                    ((dir_s_stride > 0) ? s : 0L);
                if (tp_idx >= 0 && tp_idx < rmap_nel) gt = __int_as_float(rmap[tp_idx]);
            }
            const float* dg = dir + (long)ge * dir_e_stride + s * dir_s_stride;
            halo_apply_stream_steer_bf16(hp, n, dg, u, nullptr, 0.0f, gm, gt, s_red);
        }
    }
}

/* ============================================================== hc_token_gate_eval */
__global__ __launch_bounds__(kThreads)
void hc_token_gate_score_kernel(const unsigned short* __restrict__ h,
                                const float* __restrict__ gate_tbl,
                                const int32_t* __restrict__ on,
                                float* __restrict__ row_scores,
                                float* __restrict__ row_u,
                                long rows, long n, int hc, long hrow, int n_gates) {
    const long r = blockIdx.x;
    if (r >= rows) return;
    const int active_k = min(n_gates, min((int)gate_tbl[0], 4));
    const int32_t flag = on[r];
    const int ph = flag & 0xF;
    const bool post_tool = (flag & 0x20) != 0;
    bool any_elig = false;
    bool elig[4] = { false, false, false, false };
    for (int k = 0; k < active_k; ++k) {
        const uint32_t pmask = (uint32_t)(int)gate_tbl[16 + k * 16 + 8];
        const bool ok = (ph >= 1 && ph <= 6) && (((pmask >> ph) & 1u) != 0) &&
                        (((pmask & 0x80u) == 0u) || post_tool);
        elig[k] = ok;
        any_elig = any_elig || ok;
    }
    const float qnan = __int_as_float(0x7fc00000);
    if (!any_elig) {
        if (threadIdx.x < (unsigned)n_gates) {
            row_scores[r * n_gates + threadIdx.x] = qnan;
            row_u[r * n_gates + threadIdx.x]      = 0.0f;
        }
        return;
    }

    const unsigned short* hp = h + r * hrow;
    const int tbl_flags = (int)gate_tbl[2];
    const bool per_gate_mu = (tbl_flags & 1) != 0;
    const bool gate_full   = ((tbl_flags & 2) != 0) && (hc > 1);
    const long gw = gate_full ? ((long)hc * n) : n;
    const float* mu_base = gate_tbl + 80;
    const float* W_base  = gate_tbl + 80 + (per_gate_mu ? ((long)n_gates * gw) : gw);
    const float inv_hc = 1.0f / (float)hc;
    __shared__ float s_red[2 * kWaves];

    if (!per_gate_mu) {
        float ss = 0.0f;
        if (gate_full) {
            for (long j = threadIdx.x; j < gw; j += kThreads) {
                const float d = bf2f(hp[j]) - mu_base[j];
                ss += d * d;
            }
        } else {
            for (long j = threadIdx.x; j < n; j += kThreads) {
                float hv = 0.0f;
                for (int s = 0; s < hc; ++s) hv += bf2f(hp[(long)s * n + j]);
                const float d = hv * inv_hc - mu_base[j];
                ss += d * d;
            }
        }
        float w = halo_wave_sum(ss);
        if ((threadIdx.x % kWave) == 0) s_red[threadIdx.x / kWave] = w;
        __syncthreads();
        if (threadIdx.x == 0) {
            float tot = 0.0f;
            for (int wi = 0; wi < kWaves; ++wi) tot += s_red[wi];
            s_red[0] = rsqrtf(tot + 1e-12f);
        }
        __syncthreads();
        const float inv_norm = s_red[0];

        for (int k = 0; k < n_gates; ++k) {
            if (!elig[k]) {
                if (threadIdx.x == 0) {
                    row_scores[r * n_gates + k] = qnan;
                    row_u[r * n_gates + k]      = 0.0f;
                }
                continue;
            }
            const float* cfg = gate_tbl + 16 + k * 16;
            const float* wk  = W_base + (long)k * gw;
            const float bk   = cfg[7];
            const float gsign = (cfg[12] != 0.0f) ? cfg[14] : 1.0f;
            float acc = 0.0f;
            if (gate_full) {
                for (long j = threadIdx.x; j < gw; j += kThreads)
                    acc += (bf2f(hp[j]) - mu_base[j]) * wk[j];
            } else {
                for (long j = threadIdx.x; j < n; j += kThreads) {
                    float hv = 0.0f;
                    for (int s = 0; s < hc; ++s) hv += bf2f(hp[(long)s * n + j]);
                    acc += (hv * inv_hc - mu_base[j]) * wk[j];
                }
            }
            float wsum = halo_wave_sum(acc);
            if ((threadIdx.x % kWave) == 0) s_red[threadIdx.x / kWave] = wsum;
            __syncthreads();
            if (threadIdx.x == 0) {
                float tot = 0.0f;
                for (int wi = 0; wi < kWaves; ++wi) tot += s_red[wi];
                row_scores[r * n_gates + k] = bk + gsign * tot * inv_norm;
            }
            __syncthreads();
        }
    } else {
        for (int k = 0; k < n_gates; ++k) {
            if (!elig[k]) {
                if (threadIdx.x == 0) {
                    row_scores[r * n_gates + k] = qnan;
                    row_u[r * n_gates + k]      = 0.0f;
                }
                continue;
            }
            const float* cfg  = gate_tbl + 16 + k * 16;
            const float* mu_k = mu_base + (long)k * gw;
            const float* wk   = W_base  + (long)k * gw;
            const float bk    = cfg[7];
            const float gsign = (cfg[12] != 0.0f) ? cfg[14] : 1.0f;
            float ss = 0.0f, acc = 0.0f;
            if (gate_full) {
                for (long j = threadIdx.x; j < gw; j += kThreads) {
                    const float d = bf2f(hp[j]) - mu_k[j];
                    ss  += d * d;
                    acc += d * wk[j];
                }
            } else {
                for (long j = threadIdx.x; j < n; j += kThreads) {
                    float hv = 0.0f;
                    for (int s = 0; s < hc; ++s) hv += bf2f(hp[(long)s * n + j]);
                    const float d = hv * inv_hc - mu_k[j];
                    ss  += d * d;
                    acc += d * wk[j];
                }
            }
            const float wss  = halo_wave_sum(ss);
            const float wacc = halo_wave_sum(acc);
            if ((threadIdx.x % kWave) == 0) {
                const int wi = threadIdx.x / kWave;
                s_red[wi]          = wss;
                s_red[kWaves + wi] = wacc;
            }
            __syncthreads();
            if (threadIdx.x == 0) {
                float tot_ss = 0.0f, tot_acc = 0.0f;
                for (int wi = 0; wi < kWaves; ++wi) {
                    tot_ss  += s_red[wi];
                    tot_acc += s_red[kWaves + wi];
                }
                row_scores[r * n_gates + k] = bk + gsign * tot_acc * rsqrtf(tot_ss + 1e-12f);
            }
            __syncthreads();
        }
    }
}

__global__ __launch_bounds__(256)
void hc_token_gate_chain_kernel(const float* __restrict__ gate_tbl,
                                const int32_t* __restrict__ on,
                                const float* __restrict__ gate_state,
                                const float* __restrict__ row_scores,
                                float* __restrict__ row_u,
                                long rows, int n_gates, int max_slots) {
    const int k    = (int)blockIdx.x;
    const int slot = (int)threadIdx.x;
    if (k >= n_gates || slot >= max_slots) return;
    const int active_k = min(n_gates, min((int)gate_tbl[0], 4));
    if (k >= active_k) return;
    const float* cfg = gate_tbl + 16 + k * 16;
    const float kp = cfg[0], ki = cfg[1], kd = cfg[2];
    const float gamma = cfg[3], i_max = cfg[4], u_max = cfg[5], thresh = cfg[6];
    const bool  soft_ramp = (cfg[12] != 0.0f);
    const float tau_hi = cfg[13], gscale = cfg[15];
    const bool  pid_on = (ki != 0.0f || kd != 0.0f || gamma != 0.0f);
    const int st_idx = (slot * n_gates + k) * 2;
    float I_cur  = gate_state[st_idx + 0];  /* STRICTLY READ-ONLY */
    float e_prev = gate_state[st_idx + 1];

    for (long r = 0; r < rows; ++r) {
        const int32_t flag = on[r];
        if (((flag >> 8) & 0xFF) != slot) continue;
        const float sc = row_scores[r * n_gates + k];
        if (!isfinite(sc)) {
            row_u[r * n_gates + k] = 0.0f;
            continue;
        }
        if (soft_ramp) {
            float e_t = 0.0f;
            if (tau_hi > thresh) {
                const float t = (sc - thresh) / (tau_hi - thresh);
                e_t = fminf(fmaxf(t, 0.0f), 1.0f);
            } else {
                e_t = (sc >= thresh) ? 1.0f : 0.0f;
            }
            if (!pid_on) {
                row_u[r * n_gates + k] = e_t * gscale;
                I_cur  = 0.0f;
                e_prev = e_t;
            } else {
                const float u_raw  = kp * e_t + ki * I_cur + kd * (e_t - e_prev);
                const float I_next = fminf(fmaxf(gamma * I_cur + e_t, 0.0f), i_max);
                const float u_c    = fminf(fmaxf(u_raw, 0.0f), u_max);
                row_u[r * n_gates + k] = u_c * gscale;
                I_cur  = I_next;
                e_prev = e_t;
            }
            continue;
        }
        const float e = sc - thresh;
        const float I_next = fminf(fmaxf(gamma * I_cur + e, 0.0f), i_max);
        const float p_term = kp * fmaxf(0.0f, e);
        const float i_term = ki * I_next;
        const float d_term = kd * fmaxf(0.0f, e - e_prev);
        const float u = fminf(fmaxf(p_term + i_term + d_term, 0.0f), u_max);
        row_u[r * n_gates + k] = u;
        I_cur  = I_next;
        e_prev = e;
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

enum { HCP_H = 0, HCP_V, HCP_ON, HCP_COND_ON, HCP_COND_TBL, HCP_COND_STATE };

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
    const float sc = (float)halo_getf(a, "scale", 1.0);

    const RadTensor* cond_on    = halo_opt(a, HCP_COND_ON);
    const RadTensor* cond_tbl   = halo_opt(a, HCP_COND_TBL);
    const RadTensor* cond_state = halo_opt(a, HCP_COND_STATE);
    const long long layer_idx_ll  = halo_geti_or(a, "layer_idx", 0);
    const long long cond_slots_ll = halo_geti_or(a, "cond_slots", 0);
    if (cond_on && cond_on->data && cond_tbl && cond_tbl->data &&
        cond_state && cond_state->data && cond_slots_ll > 0) {
        HALO_DT(cond_on, RAD_I32); HALO_DT(cond_tbl, RAD_F32); HALO_DT(cond_state, RAD_F32);
        if (n > (INT64_MAX / 8) || cond_slots_ll > 65535 ||
            layer_idx_ll < 0 || layer_idx_ll > INT32_MAX)
            return HALO_NO(RAD_E_SHAPE);
        const int layer_idx  = (int)layer_idx_ll;
        const int cond_slots = (int)cond_slots_ll;
        const long long cond_stride_ll = ((16 + 2 * n + 15) & ~15ll);
        long long tbl_need = 0, p2_min = 0;
        if (__builtin_mul_overflow((long long)cond_slots, cond_stride_ll, &tbl_need) ||
            __builtin_add_overflow(tbl_need, 512LL * (long long)cond_slots, &p2_min))
            return HALO_NO(RAD_E_SHAPE);
        (void)p2_min;
        const long cond_stride = (long)cond_stride_ll;
        if (rad_tensor_numel(cond_on) < rows ||
            rad_tensor_numel(cond_tbl) < tbl_need ||
            rad_tensor_numel(cond_state) < 2LL * 256 * cond_slots)
            return HALO_NO(RAD_E_SHAPE);
        const int prc = HALO_EMIT(stream, hc_cond_probe_kernel, dim3((unsigned)rows), dim3(kThreads), 0,
                                  (const unsigned short*)h->data, (const int32_t*)cond_on->data,
                                  (const float*)cond_tbl->data, (float*)cond_state->data,
                                  (long)rows, (long)n, (int)hc, (long)hrow,
                                  layer_idx, cond_slots, cond_stride);
        if (prc != RAD_OK) return prc;
        return HALO_EMIT(stream, hc_project_cond_kernel, dim3((unsigned)hc, (unsigned)rows),
                         dim3(kThreads), 0, (unsigned short*)h->data, (const float*)v->data,
                         (const int32_t*)on->data, (const int32_t*)cond_on->data,
                         (const float*)cond_tbl->data, (const float*)cond_state->data,
                         (long)rows, (long)n, (long)hrow, vstride, sc,
                         layer_idx, cond_slots, cond_stride);
    }

    return HALO_EMIT(stream, hc_project_kernel, dim3((unsigned)hc, (unsigned)rows), dim3(kThreads),
                     0, (unsigned short*)h->data, (const float*)v->data,
                     (const int32_t*)on->data, (long)rows, (long)n, (long)hrow, vstride, sc);
}

enum { HCRT_H = 0, HCRT_RTBL, HCRT_ON, HCRT_SEQ, HCRT_TOK, HCRT_OOD };

extern "C" int halo_rad_hc_cast_route(const RadArgs* a, RadStream stream) {
    const RadTensor* h    = halo_opt(a, HCRT_H);
    const RadTensor* rtbl = halo_opt(a, HCRT_RTBL);
    const RadTensor* on   = halo_opt(a, HCRT_ON);
    const RadTensor* seq  = halo_opt(a, HCRT_SEQ);
    const RadTensor* tok  = halo_opt(a, HCRT_TOK);
    const RadTensor* ood  = halo_opt(a, HCRT_OOD);
    if (!h || !rtbl || !on || !seq) return HALO_NO(RAD_E_INVAL);
    HALO_DT(h, RAD_BF16); HALO_DT(rtbl, RAD_F32); HALO_DT(on, RAD_I32); HALO_DT(seq, RAD_I32);
    long long rows = 0, n = 0, hc = 0, hrow = 0;
    const int rc = hc_common(a, h, &rows, &n, &hc, &hrow, 1);
    if (rc != RAD_OK) return rc;
    const long long n_routes    = halo_geti_or(a, "n_routes", 1);
    const long long max_slots   = halo_geti_or(a, "max_slots", 256);
    const long long ood_rank    = halo_geti_or(a, "ood_rank", 0);
    const long long ood_whiten  = halo_geti_or(a, "ood_whiten_mode", 0);
    const long long router_full = halo_geti_or(a, "router_full_stream", 0);
    if (n_routes < 1 || n_routes > 16 || max_slots <= 0 ||
        ood_rank < 0 || ood_rank > 128 || ood_whiten < 0 || ood_whiten > 2)
        return HALO_NO(RAD_E_SHAPE);
    const float min_margin     = (float)halo_getf(a, "min_margin", 0.0);
    const float soft_margin    = (float)halo_getf(a, "soft_margin", 0.0);
    const float top2_min_score = (float)halo_getf(a, "top2_min_score", 0.0);
    const long long rw = (router_full != 0 && hc > 1) ? (hc * n) : n;
    const long long ood_need = (ood_rank > 0 || ood_whiten > 0)
                                   ? (1 + ood_rank * rw + (ood_whiten > 0 ? rw : 0))
                                   : 0;
    const long long rtbl_need = (ood_rank > 0 || ood_whiten > 0)
        ? ((1 + n_routes) * rw + 2 * n_routes + ood_need)
        : (top2_min_score > 0.0f && n_routes >= 2)
            ? ((1 + n_routes) * rw + 2 * n_routes)
            : ((1 + n_routes) * rw + n_routes);
    if (rad_tensor_numel(on) < rows || rad_tensor_numel(seq) < max_slots ||
        rad_tensor_numel(rtbl) < rtbl_need)
        return HALO_NO(RAD_E_SHAPE);
    const int has_meta = (rad_tensor_numel(rtbl) >= (1 + n_routes) * rw + 2 * n_routes) ? 1 : 0;
    int32_t* tok_ptr = nullptr;
    int tok_cap = 0;
    int seq_slots = (int)max_slots;
    if (tok) {
        HALO_DT(tok, RAD_I32);
        tok_ptr = (int32_t*)tok->data;
        tok_cap = (tok->rank >= 1 && tok->shape[0] > 0) ? (int)tok->shape[0] : 0;
        if (seq_slots > 256) seq_slots = 256;
    } else if (max_slots > 256) {
        tok_ptr = (int32_t*)seq->data + 256;
        tok_cap = (int)((max_slots - 256 < 4096) ? (max_slots - 256) : 4096);
        seq_slots = 256;
    }
    float* ood_ptr = nullptr;
    int ood_cap = 0;
    if (ood) {
        HALO_DT(ood, RAD_F32);
        ood_ptr = (float*)ood->data;
        ood_cap = (int)rad_tensor_numel(ood);
    }
    return HALO_EMIT(stream, hc_cast_route_kernel, dim3((unsigned)rows), dim3(kThreads), 0,
                     (const unsigned short*)h->data, (const float*)rtbl->data,
                     (const int32_t*)on->data, (int32_t*)seq->data, tok_ptr, ood_ptr,
                     (long)rows, (long)n, (int)hc, (long)hrow,
                     (int)n_routes, seq_slots, (int)max_slots, tok_cap, ood_cap, has_meta,
                     (int)ood_rank, (int)ood_whiten, (int)(router_full != 0),
                     min_margin, soft_margin, top2_min_score);
}

enum { HCA_H = 0, HCA_DIR, HCA_RMAP, HCA_SEQ, HCA_ON, HCA_TOK, HCA_GU, HCA_GTBL };

extern "C" int halo_rad_hc_cast_add(const RadArgs* a, RadStream stream) {
    const RadTensor* h    = halo_opt(a, HCA_H);
    const RadTensor* dir  = halo_opt(a, HCA_DIR);
    const RadTensor* rmap = halo_opt(a, HCA_RMAP);
    const RadTensor* seq  = halo_opt(a, HCA_SEQ);
    const RadTensor* on   = halo_opt(a, HCA_ON);
    const RadTensor* tok  = halo_opt(a, HCA_TOK);
    const RadTensor* gu   = halo_opt(a, HCA_GU);
    const RadTensor* gtbl = halo_opt(a, HCA_GTBL);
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
    const long long inject_mode = halo_geti_or(a, "inject_mode", 0);
    const long long layer_idx   = halo_geti_or(a, "layer_idx", 0);
    const long long n_gates     = halo_geti_or(a, "n_gates", 0);
    const float target_proj     = (float)halo_getf(a, "target_proj", 0.0);
    if (n_routes <= 0 || n_experts <= 0 || max_slots <= 0 || n_gates < 0 ||
        rad_tensor_numel(on) < rows || rad_tensor_numel(seq) < max_slots ||
        rad_tensor_numel(rmap) < n_routes * 3)
        return HALO_NO(RAD_E_SHAPE);
    const int32_t* tok_ptr = nullptr;
    int tok_cap = 0;
    int seq_slots = (int)max_slots;
    if (tok) {
        HALO_DT(tok, RAD_I32);
        tok_ptr = (const int32_t*)tok->data;
        tok_cap = (tok->rank >= 1 && tok->shape[0] > 0) ? (int)tok->shape[0] : 0;
        if (seq_slots > 256) seq_slots = 256;
    } else if (max_slots > 256) {
        tok_ptr = (const int32_t*)seq->data + 256;
        tok_cap = (int)((max_slots - 256 < 4096) ? (max_slots - 256) : 4096);
        seq_slots = 256;
    }
    const float* gu_ptr = nullptr;
    const float* gt_ptr = nullptr;
    if (n_gates > 0 && gu && gtbl) {
        HALO_DT(gu, RAD_F32); HALO_DT(gtbl, RAD_F32);
        gu_ptr = (const float*)gu->data;
        gt_ptr = (const float*)gtbl->data;
    }
    const long long dir_nel = rad_tensor_numel(dir);
    const bool per_stream = (hc > 1 && dir_nel == n_experts * hc * n);
    if (!per_stream && dir_nel < n_experts * n) return HALO_NO(RAD_E_SHAPE);
    const long dir_e_stride = per_stream ? (long)(hc * n) : (long)n;
    const long dir_s_stride = per_stream ? (long)n : 0L;
    const long rmap_nel = (long)rad_tensor_numel(rmap);
    return HALO_EMIT(stream, hc_cast_add_kernel, dim3((unsigned)hc, (unsigned)rows), dim3(kThreads),
                     0, (unsigned short*)h->data, (const float*)dir->data,
                     (const int32_t*)rmap->data, (const int32_t*)seq->data, tok_ptr,
                     (const int32_t*)on->data, gu_ptr, gt_ptr,
                     (long)rows, (long)n, (int)hc, (long)hrow, dir_e_stride, dir_s_stride, rmap_nel,
                     (int)n_routes, (int)n_experts, seq_slots, (int)max_slots, tok_cap, (int)post_router,
                     (int)inject_mode, target_proj, (int)layer_idx, (int)n_gates);
}

enum { HCTG_H = 0, HCTG_GTBL, HCTG_ON, HCTG_STATE, HCTG_SCORES, HCTG_U };

extern "C" int halo_rad_hc_token_gate_eval(const RadArgs* a, RadStream stream) {
    const RadTensor* h       = halo_opt(a, HCTG_H);
    const RadTensor* gtbl    = halo_opt(a, HCTG_GTBL);
    const RadTensor* on      = halo_opt(a, HCTG_ON);
    const RadTensor* gstate  = halo_opt(a, HCTG_STATE);
    const RadTensor* rscores = halo_opt(a, HCTG_SCORES);
    const RadTensor* ru      = halo_opt(a, HCTG_U);
    if (!h || !gtbl || !on || !gstate || !rscores || !ru) return HALO_NO(RAD_E_INVAL);
    HALO_DT(h, RAD_BF16); HALO_DT(gtbl, RAD_F32); HALO_DT(on, RAD_I32);
    HALO_DT(gstate, RAD_F32); HALO_DT(rscores, RAD_F32); HALO_DT(ru, RAD_F32);
    long long rows = 0, n = 0, hc = 0, hrow = 0;
    const int rc = hc_common(a, h, &rows, &n, &hc, &hrow, 1);
    if (rc != RAD_OK) return rc;
    const long long n_gates   = halo_geti_or(a, "n_gates", 1);
    const long long max_slots = halo_geti_or(a, "max_slots", 256);
    if (n_gates < 1 || n_gates > 4 || max_slots < 1 || max_slots > 256) return HALO_NO(RAD_E_SHAPE);
    const int rc1 = HALO_EMIT(stream, hc_token_gate_score_kernel, dim3((unsigned)rows), dim3(kThreads), 0,
                              (const unsigned short*)h->data, (const float*)gtbl->data,
                              (const int32_t*)on->data, (float*)rscores->data, (float*)ru->data,
                              (long)rows, (long)n, (int)hc, (long)hrow, (int)n_gates);
    if (rc1 != RAD_OK) return rc1;
    return HALO_EMIT(stream, hc_token_gate_chain_kernel, dim3((unsigned)n_gates), dim3(256), 0,
                     (const float*)gtbl->data, (const int32_t*)on->data,
                     (const float*)gstate->data, (const float*)rscores->data, (float*)ru->data,
                     (long)rows, (int)n_gates, (int)max_slots);
}
