/* SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
 * SPDX-FileCopyrightText: Copyright 2026 Hero422
 * SPDX-FileCopyrightText: Copyright 2026 keptn42
 * SPDX-FileCopyrightText: Copyright 2026 rkcth
 * Derived from StillDeadcode/radiance (mad/iqr) and Hero422/rad-exl3-mix, modified for KTQ. */
// ktqi_mad.hip.h -- the byte-sum GEMV: ktqi_dense on a mad weight with an int8 activation mode
// (a8g128) at 1 .. 8 rows, the decode band of a step. mad's value is q = bytesum(h) - 126 with h = (s A + B) &
// 0x3F3F3F3F the state's masked hash (ktqi_decode.h), so a weight times an int8 activation x is
//     sudot4(h, x * 0x01010101) - 126 x
// -- one instruction a weight a row, no value unpacked, no WMMA (IQR's form: libr4d r4d_gemm_iqr.hip iqr_gemv_kernel,
// its UNS path). The -126 x terms are the rows' own: their sum over a lane's columns of a 128-feature block is one
// integer a (row, block, lane half) the quantiser writes once, so the K loop never sees it.
//
// THE ROWS, quantised as ktqi_a8_actq does at a8g128 (rotate128_math with suh / suh.1, the wave's absmax, ktqi_a8_q:
// the A8 path's int8 bytes and f32 scales, bit for bit) once a step, by the producer (AQ, ktqi_actq form xb,
// ktqi_abi.h version 4) or by this launch's pre-pass (ktqi_mad_rows_kernel) into the op's scratch; per row and matrix
// (KTQI_MAD_ROW_BYTES(K), 256-B aligned):
//     xb   int32 [K]          x_c * 0x01010101 (the byte in every lane of the dword: sudot4's broadcast operand)
//     sa   f32   [K / 128]    the block's scale
//     bias int32 [K / 128][2] 126 x (sum of the block's columns of lane half h: k % 16 in 4h .. 4h + 3, 8 + 4h ..)
// THE WEIGHT. ktqi's stored tiles and nt_pass's lane plan (ktqi_rate.hip.h madh: lane (n = lane % 16, h) decodes the
// eight positions of the decode fragment, column n, k = ktqi_frag16_k(lane, e)), the same buffer loads (fractional K at
// KA 1..3: three a tile, the plan's JOIN, ktqi_rate.hip.h); a wave
// NPW tiles (16 NPW output columns) of the workgroup's 128, the K loop over its slice's 128-feature blocks (KS: the K
// split across workgroups, nt_pass's scheme and counters). Per block and row: an exact int32 sum a lane (its 64
// columns), minus its bias, folded into f32 with the row's scale; the lane pair added, x the grid step (4 K_INV),
// then nt_pass's epilogue (the 128-point output rotation, 1 / sqrt(128), svh; R16 rows) on the WMMA layout the sums
// are moved into. The int sums are the A8 tile's integers; the f32 fold is a lane half at a time, so y is the A8
// path's within f32 rounding, not its bytes.
#pragma once
#include "ktqi_nt.hip.h"
#include "ktqi_a8q.hip.h"

#ifndef KTQI_MAD_PF   // weight load stages in flight (a divisor of 8: a block's eight k steps). 2: at 4 the registers cost
#define KTQI_MAD_PF 2  // more than the depth gains above K2
#endif
#ifndef KTQI_MAD_NPW  // column tiles a wave
#define KTQI_MAD_NPW 2
#endif
#ifndef KTQI_MAD_PF_FRAC  // the same at the two-word fractional rates (RateFrac MODE 0 / 1: below K5), whose lane plan is a table
#define KTQI_MAD_PF_FRAC 4  // read: 4 in flight ran 1 row x0.96-0.99 there (R9700); integer K3 / K5 / K6 and K5.5+ lost at 4
#endif
static_assert(8 % KTQI_MAD_PF == 0, "KTQI_MAD_PF divides a block's 8 k steps");
static_assert(8 % KTQI_MAD_PF_FRAC == 0, "KTQI_MAD_PF_FRAC divides a block's 8 k steps");

template <class R, int NPW, int TT, bool KS>
static __device__ __forceinline__ void ktqi_mad_gemv_body(const KtqiGemm& q, float* lds) {
  static_assert(R::CBV == KTQI_DEV_CB_MAD, "the byte-sum GEMV is mad's");
  constexpr int NW = R::NW, WV = 8 / NPW, PF = (R::FRAC && NW == 2) ? KTQI_MAD_PF_FRAC : KTQI_MAD_PF;
#ifdef KTQI_MAD_PFX
  constexpr int PFX = KTQI_MAD_PFX;
#else
  constexpr int PFX = TT <= 2 ? PF : 1;   // activation stages: with the weights' at 1 / 2 rows, else at use
#endif
  const Ktqr4dDenseGemm& p = q.g;
  const Planes w = planes_of(p, 0);
  const int WORDS = R::words(q.m);
  const int tid = (int)threadIdx.x, lane = tid % WAVE32;
  const int wave = __builtin_amdgcn_readfirstlane(tid / WAVE32);
  const int h = lane >> 4, nl = lane & 15;
  const int cb = (int)blockIdx.x, T = p.T;
  const int N = w.rows, K = w.cols, ntiles = q.cnt > 0 ? q.cnt : N / 16, nkb = K / 128;   // cnt: a row span's stride
  const int mat_a = (w.suh1 != w.suh && cb * 128 >= N / 2) ? 1 : 0;
  int kb0 = 0, kb1 = nkb;
  if constexpr (KS) {
    const int z = (int)blockIdx.z;
    kb0 = nkb * z / q.ksn;
    kb1 = nkb * (z + 1) / q.ksn;
  }
  // The rows' int8 form, row t at xq + t xq_ld, this matrix's plane xq_plane + mat: the producer's (AQ, ktqi_actq form
  // xb) or the launch's pre-pass (ktqi_mad_rows_kernel). Not quantised in the workgroup: compiled in, that prologue held
  // the K loop's registers for work every workgroup repeated.
  const size_t RB = (size_t)KTQI_MAD_ROW_BYTES(K);
  unsigned char* const reg = (unsigned char*)q.xq + (size_t)(q.xq_plane + mat_a) * RB;
  const size_t xld = (size_t)q.xq_ld;

  // ---- the weight's plan and its first load stages (they do not wait for the rows)
  const R plan(lane, q.m);
  const int nt0 = cb * 8 + wave * NPW;
  const size_t tile0 = (size_t)kb0 * 8 * ntiles + nt0;
  const __amdgpu_buffer_rsrc_t wrs =
      __builtin_amdgcn_make_buffer_rsrc((void*)ktqi_uniform_ptr(w.codes), (short)0, 0x7fffffff, 0x31004000);
  const __amdgpu_buffer_rsrc_t xrs =
      __builtin_amdgcn_make_buffer_rsrc((void*)ktqi_uniform_ptr(reg), (short)0, 0x7fffffff, 0x31004000);
  const unsigned bso = (unsigned)(tile0 * WORDS * 4), kbytes = (unsigned)ntiles * WORDS * 4, jbytes = WORDS * 4;
  [[maybe_unused]] const unsigned bwm = 4u * (unsigned)plan.woff[0][0];
  [[maybe_unused]] const unsigned bw0 = 4u * (unsigned)plan.woff[0][1];
  [[maybe_unused]] const unsigned bwp = 4u * (unsigned)plan.woff[1][NW - 1];
  constexpr int kAux = KTQR4D_NT ? 1 : 0;
  const int kps = (kb1 - kb0) * 8;
  auto loadw = [&](int ks, unsigned (&W)[NPW][2][NW]) {
    const unsigned so = bso + (unsigned)ks * kbytes;
#pragma unroll
    for (int j = 0; j < NPW; j++) {
      if constexpr (R::K4) {
        const unsigned m_ = __builtin_amdgcn_raw_buffer_load_b32(wrs, bwm + j * jbytes, so, kAux);
        const unsigned z_ = __builtin_amdgcn_raw_buffer_load_b32(wrs, bw0 + j * jbytes, so, kAux);
        const unsigned q_ = __builtin_amdgcn_raw_buffer_load_b32(wrs, bwp + j * jbytes, so, kAux);
        W[j][0][0] = m_; W[j][0][1] = z_; W[j][1][0] = z_; W[j][1][1] = q_;
      } else {
#pragma unroll
        for (int r = 0; r < 2; r++)
#pragma unroll
          for (int x = 0; x < NW; x++) {
            if constexpr (R::JOIN) {   // run 0's second word is one of run 1's (madh picks it): three loads, not four
              if (r == 0 && x == 1) { W[j][0][1] = 0u; continue; }
            }
            if constexpr (R::JOIN3) {  // run 0's third word is one of run 1's: five loads, not six
              if (r == 0 && x == 2) { W[j][0][2] = 0u; continue; }
            }
            W[j][r][x] = __builtin_amdgcn_raw_buffer_load_b32(wrs, 4u * (unsigned)plan.woff[r][x] + j * jbytes, so, kAux);
          }
      }
    }
  };
  unsigned wb[PF][NPW][2][NW];
#pragma unroll
  for (int u = 0; u < PF - 1; u++) loadw(u < kps ? u : kps - 1, wb[u]);

  // ---- the K loop
  // the rows' offsets (a row past T reads row 0: valid memory, never stored)
  unsigned xo[TT];
#pragma unroll
  for (int t = 0; t < TT; t++) xo[t] = (unsigned)((t < T ? t : 0) * xld + (size_t)(kb0 * 128 + 4 * h) * 4);

  auto loadx = [&](int ks, int (&X)[TT][8]) {
#pragma unroll
    for (int t = 0; t < TT; t++) {
      const v4u a = __builtin_bit_cast(v4u, __builtin_amdgcn_raw_buffer_load_b128(xrs, xo[t], (unsigned)ks * 64u, 0));
      const v4u b = __builtin_bit_cast(v4u, __builtin_amdgcn_raw_buffer_load_b128(xrs, xo[t] + 32u, (unsigned)ks * 64u, 0));
#pragma unroll
      for (int e = 0; e < 4; e++) { X[t][e] = (int)a[e]; X[t][4 + e] = (int)b[e]; }
    }
  };

  int xr[PFX][TT][8];
#pragma unroll
  for (int u = 0; u < PFX - 1; u++) loadx(u < kps ? u : kps - 1, xr[u]);
  float accf[NPW][TT];
#pragma unroll
  for (int j = 0; j < NPW; j++)
#pragma unroll
    for (int t = 0; t < TT; t++) accf[j][t] = 0.f;
  const float* const sa0 = (const float*)(reg + (size_t)4 * K);
  const int* const bs0 = (const int*)(reg + (size_t)4 * K + 4 * nkb);
  for (int g = 0; g < kb1 - kb0; g++) {
    float sa[TT];
    int bs[TT];
#pragma unroll
    for (int t = 0; t < TT; t++) {
      const size_t ro = (size_t)(t < T ? t : 0) * xld / 4;
      sa[t] = sa0[ro + kb0 + g];
      bs[t] = bs0[ro + 2 * (kb0 + g) + h];
    }
    int ai[NPW][TT];
#pragma unroll
    for (int j = 0; j < NPW; j++)
#pragma unroll
      for (int t = 0; t < TT; t++) ai[j][t] = 0;
#pragma unroll
    for (int u = 0; u < 8; u++) {
      const int ks = g * 8 + u;
      loadw(ks + PF - 1 < kps ? ks + PF - 1 : kps - 1, wb[(u + PF - 1) % PF]);
      if constexpr (PFX > 1) loadx(ks + PFX - 1 < kps ? ks + PFX - 1 : kps - 1, xr[(u + PFX - 1) % PFX]);
      else loadx(ks, xr[0]);
      // Fractional K: a fence keeps the k step's loads ahead of its decode. Without it the scheduler sinks the loads toward
      // their use (at 2+ rows the stages then drain every k step: T 4 ran 12-19 % slower than integer K); at 1 row it gains
      // ~1 % at K >= 2.125 and costs ~1 % below K2. Integer K is left as scheduled.
      // Not at sub-1 with 8 rows (only the KTQI_PIN_MAD_GEMV_T pin reaches it: the serving GEMV takes up to 2 rows): with the
      // fence and four stages that instance spilled 15-20 VGPRs (the salts' registers); without it, none.
      if constexpr (R::FRAC && !(R::SUB1 && TT == 8)) __builtin_amdgcn_sched_barrier(0);
#pragma unroll
      for (int j = 0; j < NPW; j++) {
        unsigned hh[8];
        plan.madh(wb[u % PF][j], hh);
#pragma unroll
        for (int t = 0; t < TT; t++)
#pragma unroll
          for (int e = 0; e < 8; e++)
            ai[j][t] = __builtin_amdgcn_sudot4(false, (int)hh[e], true, xr[u % PFX][t][e], ai[j][t], false);
      }
    }
#pragma unroll
    for (int j = 0; j < NPW; j++)
#pragma unroll
      for (int t = 0; t < TT; t++) accf[j][t] = fmaf((float)(ai[j][t] - bs[t]), sa[t], accf[j][t]);
  }

  // ---- the lane pair's halves, x the step, into the WMMA accumulator layout (lane: row l % 16, columns 8 (l / 16) + e)
  const float step = (float)__builtin_bit_cast(_Float16, (unsigned short)KTQI_I8_STEP);
  /* tr [NPW][TT][16] (<= 4 KiB) is completely consumed before __syncthreads() below, so it
   * reuses lds[0..] ahead of epilogue_block (8 KiB), halving shared memory from 16 KiB to 8 KiB. */
  float* const tr = lds + wave * (NPW * TT * 16);
#pragma unroll
  for (int j = 0; j < NPW; j++)
#pragma unroll
    for (int t = 0; t < TT; t++) {
      const float c = (accf[j][t] + x16_f(accf[j][t])) * step;
      if (h == 0) tr[(j * TT + t) * 16 + nl] = c;
    }
  lds_barrier();
  v8f acc[NPW];
#pragma unroll
  for (int j = 0; j < NPW; j++)
#pragma unroll
    for (int e = 0; e < 8; e++) acc[j][e] = nl < TT ? tr[(j * TT + (nl < TT ? nl : 0)) * 16 + 8 * h + e] : 0.f;
  lds_barrier();

  if constexpr (KS) {   // nt_pass's: this slice's sums, the last arriver of the column block sums the slices in order
    const int nrun = T;
    float* const pz = q.part + (size_t)blockIdx.z * nrun * N;
#pragma unroll
    for (int j = 0; j < NPW; j++)
      if (nl < nrun) {
        float* const d = pz + (size_t)nl * N + cb * 128 + 16 * (wave * NPW + j) + 8 * h;
        *(v4f*)d = (v4f){acc[j][0], acc[j][1], acc[j][2], acc[j][3]};
        *(v4f*)(d + 4) = (v4f){acc[j][4], acc[j][5], acc[j][6], acc[j][7]};
      }
    unsigned* const s_arrived = (unsigned*)lds + 2048;  // past 8 KiB epilogue tiles (+16 B dynamic LDS, no static __shared__)
    __threadfence();
    __syncthreads();
    if (tid == 0)
      *s_arrived = __hip_atomic_fetch_add(&q.kctr[cb], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();
    if (*s_arrived != (unsigned)q.ksn - 1u) return;   // workgroup-uniform
    if (tid == 0) __hip_atomic_store(&q.kctr[cb], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    __threadfence();
#pragma unroll
    for (int j = 0; j < NPW; j++) {
      v8f s = (v8f)(0.f);
      if (nl < nrun)
        for (int z = 0; z < q.ksn; z++) {
          const float* const d = q.part + ((size_t)z * nrun + nl) * N + cb * 128 + 16 * (wave * NPW + j) + 8 * h;
          const v4f a = *(const v4f*)d, b = *(const v4f*)(d + 4);
          s += (v8f){a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]};
        }
      acc[j] = s;
    }
  }
  [[maybe_unused]] v8h svp[epi_opw<NPW, 1>()][1];
  epilogue_block<NPW, 1, false, false, KTQR4D_NT_EPIC, false, false>(p, w, acc, wave, 0, lane, cb, nl, nl < T, true, lds, svp, q.r16);
}

template <class R, int NPW, int TT, bool KS, class CH = R4dUnchained>
__global__ void __launch_bounds__(256)
ktqi_mad_gemv_kernel(KtqiGemm q) {
  if constexpr (CH::on) r4d_chain_wait();
  extern __shared__ float lds[];
  ktqi_mad_gemv_body<R, NPW, TT, KS>(q, lds);
  if constexpr (CH::on) r4d_chain_done();
}

// The rows quantised once, before the GEMV when no producer wrote them (AQ form xb): one wave a (matrix,
// row, 128-feature block), ktqi_a8_actq's arithmetic, into the scratch laid out as AQ's form xb rows
// (row t at xr + t mats RB, matrix i's plane at i RB), which the GEMV then reads as q.xq.
#ifdef KTQI_NT_SHARED_IMPL
static __device__ __forceinline__ void ktqi_mad_rows_body(const KtqiGemm& q) {
  const Ktqr4dDenseGemm& p = q.g;
  const Planes w = planes_of(p, 0);
  const int lane = (int)threadIdx.x % WAVE32;
  const int K = w.cols, nkb = K / 128, mats = w.suh1 != w.suh ? 2 : 1;
  const long long task = (long long)blockIdx.x * 8 + (int)threadIdx.x / WAVE32;
  if (task >= (long long)mats * p.T * nkb) return;   // wave-uniform
  const int kb = (int)(task % nkb), t = (int)(task / nkb % p.T), mat = (int)(task / nkb / p.T);
  typedef const __attribute__((address_space(1))) v2u* gv2;
  const v2u xv = *(gv2)((gu8)(const unsigned char*)p.x + ((size_t)t * p.x_pitch + kb * 128 + 4 * lane) * 2);
  const v2u sv = *(gv2)((gu8)(const unsigned char*)(mat ? w.suh1 : w.suh) + (size_t)(kb * 128 + 4 * lane) * 2);
  const v2u v = rotate128_math(xv, sv, p.x_bf16 == 0, lane);
  float m = 0.0f;
  m = fmaxf(m, amax4(v));
  m = wave_max(m);
  const float inv = ktqi_a8_inv(m), sc = ktqi_a8_scale(m);
  const unsigned q4 = quant4(v, inv);
  const size_t RB = (size_t)KTQI_MAD_ROW_BYTES(K);
  unsigned char* const rb = (unsigned char*)p.xr + ((size_t)t * mats + mat) * RB;
  v4u o;
#pragma unroll
  for (int e = 0; e < 4; e++) o[e] = ((q4 >> (8 * e)) & 0xFFu) * 0x01010101u;
  *(v4u*)(rb + (size_t)(kb * 128 + 4 * lane) * 4) = o;
  const int s4 = ktqi_mad_half_sum_i32(
      __builtin_amdgcn_sudot4(true, (int)q4, true, 0x01010101, 0, false));
  if (lane == 0) ((float*)(rb + (size_t)4 * K))[kb] = sc;
  if (lane < 2) ((int*)(rb + (size_t)4 * K + 4 * nkb))[2 * kb + lane] = 126 * s4;
}

template <class CH = R4dUnchained>
__global__ void __launch_bounds__(256) ktqi_mad_rows_kernel(KtqiGemm q) {
  if constexpr (CH::on) r4d_chain_wait();
  ktqi_mad_rows_body(q);
  if constexpr (CH::on) r4d_chain_done();
}

extern "C" int ktqi_mad_rows_go(const KtqiGemm* q, unsigned blocks, void* stream) {
  KtqiGemm arg = *q;
  void* pargs[] = {&arg};
  const void* fn = q->chain ? (const void*)ktqi_mad_rows_kernel<r4dchain>
                            : (const void*)ktqi_mad_rows_kernel<R4dUnchained>;
  return hipLaunchKernel(fn, dim3(blocks), dim3(256), pargs, 0,
                         (hipStream_t)stream) == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}
#else
extern "C" int ktqi_mad_rows_go(const KtqiGemm* q, unsigned blocks, void* stream);
#endif


template <class R, int TT, class CH>
static const void* mad_fn_ch(int npw, bool ks) {
  if (npw != KTQI_MAD_NPW) return nullptr;
  return ks ? (const void*)ktqi_mad_gemv_kernel<R, KTQI_MAD_NPW, TT, true, CH>
            : (const void*)ktqi_mad_gemv_kernel<R, KTQI_MAD_NPW, TT, false, CH>;
}

template <class R, int TT>
static const void* mad_fn(int npw, bool ks, bool chain) {
  return chain ? mad_fn_ch<R, TT, r4dchain>(npw, ks) : mad_fn_ch<R, TT, R4dUnchained>(npw, ks);
}

template <class R>
static int ktqi_mad_launch_t(const KtqiGemm* qa, int npw, void* stream) {
  const Ktqr4dDenseGemm* a = &qa->g;
  const int T = a->T;
  if (T < 1 || T > 8) return RAD_E_SHAPE;
  if (a->cls[0].cols % 128 || a->y_cols % 128 || (!qa->xq && !a->xr)) return RAD_E_SHAPE;
  KtqiGemm q = *qa;
  bool ks = qa->ksn > 1 && qa->part && a->y_cols / 128 <= KTQI_KCTR_N;
  if (ks && !(q.kctr = ktqi_kctr_for(stream, a->y))) ks = false;
  if (!ks) q.ksn = 1;
  const bool use_chain = qa->chain != 0;
  const int TT = T <= 1 ? 1 : T <= 2 ? 2 : T <= 4 ? 4 : 8;
  const void* fn = TT == 1 ? mad_fn<R, 1>(npw, ks, use_chain) : TT == 2 ? mad_fn<R, 2>(npw, ks, use_chain)
                 : TT == 4 ? mad_fn<R, 4>(npw, ks, use_chain) : mad_fn<R, 8>(npw, ks, use_chain);
  if (!fn) return RAD_E_SHAPE;
  if (!q.xq) {   // no producer wrote the rows: the pre-pass quantises them once into the scratch
    const int mats = a->cls[0].suh1 ? 2 : 1, nkb = a->cls[0].cols / 128;
    const long long tasks = (long long)mats * T * nkb;
    if (ktqi_mad_rows_go(&q, ktqi_cliff_rows((unsigned)((tasks + 7) / 8), 1u, 8u), stream) != RAD_OK)
      return RAD_E_DEVICE;
    q.xq = (const unsigned char*)a->xr;
    q.xq_ld = (int64_t)mats * KTQI_MAD_ROW_BYTES(a->cls[0].cols);
    q.xq_plane = 0;
  }
  void* qargs[] = {&q};
  dim3 grid((unsigned)(a->y_cols / 128), 1u, ks ? (unsigned)q.ksn : 1u);
  dim3 block((unsigned)(8 / npw * WAVE32));
  return hipLaunchKernel(fn, grid, block, qargs, (size_t)(ks ? 8192 + 16 : 8192), (hipStream_t)stream) == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

static int ktqi_mad_launch_int(const KtqiGemm* a, int npw, void* stream) {
  constexpr int CB = KTQI_DEV_CB_MAD;
  const int m = a->m;
  if (m < 16 || m > 128 || m % 16) return RAD_E_DTYPE;
  switch (m / 16) {
    case 1: return ktqi_mad_launch_t<RateInt<1, CB>>(a, npw, stream);
    case 2: return ktqi_mad_launch_t<RateInt<2, CB>>(a, npw, stream);
    case 3: return ktqi_mad_launch_t<RateInt<3, CB>>(a, npw, stream);
    case 4: return ktqi_mad_launch_t<RateInt<4, CB>>(a, npw, stream);
    case 5: return ktqi_mad_launch_t<RateInt<5, CB>>(a, npw, stream);
    case 6: return ktqi_mad_launch_t<RateInt<6, CB>>(a, npw, stream);
    case 7: return ktqi_mad_launch_t<RateInt<7, CB>>(a, npw, stream);
    default: return ktqi_mad_launch_t<RateInt<8, CB>>(a, npw, stream);
  }
}

static int ktqi_mad_launch_frac(const KtqiGemm* a, int npw, void* stream) {
  constexpr int CB = KTQI_DEV_CB_MAD;
  const int m = a->m;
  if (m < 2 || m > 128 || m % 2 || m % 16 == 0) return RAD_E_DTYPE;
  if (m < 16) return ktqi_mad_launch_t<RateFrac<CB, 1>>(a, npw, stream);
  if (m < 64) return ktqi_mad_launch_t<RateFrac<CB, 0, true>>(a, npw, stream);   // KA 1..3: the runs share words
  if (m < 86) return ktqi_mad_launch_t<RateFrac<CB, 0>>(a, npw, stream);   // K4.125..K5.25: max_off0 <= 16 (NW=2)
  return ktqi_mad_launch_t<RateFrac<CB, 2, true>>(a, npw, stream);   // K5.375..K7.875: JOIN3 (5 loads/tile)
}
