/* SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
 * SPDX-FileCopyrightText: Copyright 2026 Hero422
 * SPDX-FileCopyrightText: Copyright 2026 keptn42
 * SPDX-FileCopyrightText: Copyright 2026 rkcth
 * Derived from StillDeadcode/radiance (mad/iqr) and Hero422/rad-exl3-mix, modified for KTQ. */
// ktqi_nt.hip.h -- Dense linear (ktqi_dense) kernels on gfx1201 FP16 and INT8 matrix cores.
// Parameterizes trellis decode by rate policy R (ktqi_rate.hip.h) for integer and fractional rates
// under codebook mad. Shares GSCR rotation, prefill staging, T2 two-pass prefill, and epilogue
// helpers from ktqr4d_common.hip.h. Included by ktqi_nt_mad_int.hip and ktqi_nt_mad_frac.hip.
//
// Kernel names carry ktqi_ (two plugins in one process must not export the same kernel symbols).
#pragma once
#include <hip/hip_runtime.h>
#include <stdint.h>
#include <cstdlib>
#include <mutex>
#include <atomic>

#include "ktqr4d_common.hip.h"
#include "ktqi_rate.hip.h"
#include "ktqi_dev.h"
#include "ktqi_pin.h"
#include "ktqi_chain.hip.h"
#include "ktqi_a8q.hip.h"
#ifndef KTQI_A8_ROW_BYTES
#define KTQI_A8_ROW_BYTES(K) (((int64_t)(K) + 4 * ((int64_t)(K) / 128) + 255) / 256 * 256)   /* ktqi_moe_dev.h's */
#endif

static_assert(sizeof(KtqiGemm) <= RAD_CHAIN_KARG_OFF, "KtqiGemm must fit before RAD_CHAIN_KARG_OFF");
static_assert(sizeof(Ktqr4dDenseGemm) <= RAD_CHAIN_KARG_OFF, "Ktqr4dDenseGemm must fit before RAD_CHAIN_KARG_OFF");
static_assert(sizeof(KtqiPrepArgs) <= RAD_CHAIN_KARG_OFF, "KtqiPrepArgs must fit before RAD_CHAIN_KARG_OFF");
static_assert(sizeof(KtqiGemm) <= 512, "KtqiGemm + implicit kernargs must fit in 768 B AQL slot");

#ifndef KTQR4D_NT          // nontemporal weight loads (decode band); some fractional-K launches load plainly: ktqi_plain_loads
#define KTQR4D_NT 1
#endif
#ifndef KTQR4D_BUF         // buffer loads for the weight / activation fragments
#define KTQR4D_BUF 1
#endif
#ifndef KTQR4D_EPIC        // the epilogue's paired tile sums (adopted; T2 uses the same order)
#define KTQR4D_EPIC 1
#endif

// ============================================================================= the dense linear (ktqi_gemm_nt)
//
// One weight [N, K], no routing: token-ordered rows in the GSCR form (each workgroup rotates its rows into the
// rotated-rows region, the K loop reads buffer loads from it), K <= 8, mad, any M (one 16-row tile a workgroup at
// M <= 16, KTQR4D_NT_MT tiles past it -- below), split-K 1 only (the fit logic that would pick a split is not in this form).
//
// THE SEAM: when the weight has plane 3 (suh.1 -- the operand's RadTensor.data is null when it does not),
// the output rows [0, N/2) are scaled by suh and [N/2, N) by suh.1 (the stacked gate_up's rule; the
// reference's launch_nt makes the same two-half split, its 128-point rotation demanding N/2 % 128 -- the
// row enforces N % 256 in that case). Every 128-column workgroup lies wholly on one side, so it rotates
// with one scale vector and reads one half of the region. The region is [T][2K] f16 (one shared copy, not
// P1c's per-column-block copies: same-side workgroups write the SAME bytes, and a workgroup reads only the
// rows it rotated itself, its own barrier ordering them). Without plane 3, planes_of sets suh1 = suh and
// the selection is inactive (both halves rotate identically; the read takes the workgroup's own half).
//
// THE ARITHMETIC, word for word the decode band's: a[m] x suh (or suh.1) rotated by rotate128, the W_hat
// trellis decoded in registers (Plan), f16 WMMAs, the split-K LDS reduction (sk > 1), the 128-point output
// rotation x 1/sqrt(128) x svh, bf16 / f16 / f32 out (the epilogue_block MATS 1 arm, EPIC on, EPIB off). One dispatch, no prep kernel, no counters, no scratch past the region.
#if KTQR4D_NCLS == 2 && !KTQR4D_GD4
// Defaults of the decode form: KTQR4D_NT_PF 2 load stages, buffer loads, EPIC on, EPIB off.
#ifndef KTQR4D_NT_PF
#define KTQR4D_NT_PF 2
#endif
// The decode form's (MT 1) and the KS slab form's mad decode: 1 the grid indices into the WMMAs and the step after the
// sums (DQ in nt_pass), 0 the codebook's fp16 values (the prefill forms' decode).
#ifndef KTQI_DEC_Q
#define KTQI_DEC_Q 1
#endif
// The decode form's (MT 1) load stages: k steps of weight words and activation fragments in flight a wave.
// 3 (the prefill forms use 2): at T 1 on the R9700 the 48 : 16 layer x0.94-0.996 at every K from 2 to 7 and
// the LM head x0.92-0.96 at fractional K from 4.125 (K4.125 531 -> 577 GB/s), x1.05 at K2,
// +-1.5% at K2.5 / K4 / K6: a fractional tile's decode (more VALU, a fourth word) no longer hides behind two stages of
// loads. T 4 / 8 +-1.5% (K6.5 x0.93-0.97). Same bits.
#ifndef KTQI_DEC_PF
#define KTQI_DEC_PF 3
#endif
#ifndef KTQR4D_NT_KX_BUF
#define KTQR4D_NT_KX_BUF 1
#endif
// The three-word runs (integer K7, fractional K5.125-7.875) by buffer loads too: they took the global form,
// a 64-bit address add a word (12 a K step at NPW 2), and 140 VGPRs against 88-94 at the two-word rates.
#ifndef KTQI_NW3_BUF
#define KTQI_NW3_BUF 1
#endif
#ifndef KTQR4D_NT_EPIC
#define KTQR4D_NT_EPIC 1
#endif

#ifndef KTQR4D_NT_WPE
#define KTQR4D_NT_WPE 0
#endif
#if KTQR4D_NT_WPE > 0
#define KTQR4D_NT_WPE_ATTR __attribute__((amdgpu_waves_per_eu(KTQR4D_NT_WPE)))
#else
#define KTQR4D_NT_WPE_ATTR
#endif

// MT (the prefill form): a workgroup owns MT consecutive 16-row tiles, so one decoded weight fragment feeds MT
// WMMAs (one weight, token-ordered rows, no run map). MT 1 is the decode
// band's arithmetic exactly; every tile's sums run in the same order whatever MT is, so the bits do not depend on it
// (measured: the 2k-token KLD record identical at MT 1, 2, 4, 8). Measured on gfx1201, Qwen3.8-27B 4.00 bpw, 2143-token
// prefill, dense op total: MT 2 2805 ms, MT 4 2454 ms, MT 8 4038 ms (spills) -- 4 adopted.
#ifndef KTQR4D_NT_MT
#define KTQR4D_NT_MT 4
#endif
static_assert(16 * KTQR4D_NT_MT == KTQI_KS_SLAB_ROWS, "nt.c's KS slices count the slab form's workgroup rows");
// ALDS (prefill form): the activation slab [16 MT rows][64 features] staged once a workgroup in LDS (coalesced 16-B
// loads, double-buffered, one barrier a slab) instead of each wave loading the same fragments from global -- the 4
// waves of a workgroup read identical A, and a 16-row fragment load uses a quarter of each line. Same values, same
// sums in the same order.
// Launch bound: at most 8 waves a workgroup.
#ifndef KTQR4D_NT_LB
#define KTQR4D_NT_LB 256
#endif
// RG (prefill form, ALDS): row groups a workgroup -- RG sets of 8 / NPW waves over the same 128 columns, each its own
// 16 MT rows: one staged slab and one column block's weight stream serve RG x the rows, each wave's registers as at RG 1.
#ifndef KTQR4D_NT_RG
#define KTQR4D_NT_RG 1
#endif
#ifndef KTQR4D_NT_ALDS
#define KTQR4D_NT_ALDS 1
#endif
#define KTQR4D_NT_KC 4                       // k steps a slab (64 features)
#define KTQR4D_NT_AP (16 * KTQR4D_NT_KC + 8)  // the slab's LDS row pitch, halfs (+16 B against bank conflicts)

// The dense kernel's dynamic LDS at mt tiles and rg row groups: the epilogue's tiles (8 KB, 16 KB a row group past one) and
// the slab form's two staging buffers, which the tiles reuse; KS's arrival word sits in 16 more bytes past them. No static
// __shared__ in these kernels: a static word ahead of the dynamic region ran the slab form's K loop 3x slower on gfx1201
// (w256: the same instructions, down T 64 in two slices 690 vs 201 us).
static __host__ __device__ constexpr int ktqi_nt_lds_bytes(int mt, int rg) {
  const int slab = mt > 1 && KTQR4D_NT_ALDS ? 2 * 16 * mt * rg * KTQR4D_NT_AP * 2 : 0;
  const int tiles = mt > 1 && KTQR4D_NT_ALDS && rg > 1 ? 16384 * rg : mt > 1 && KTQR4D_NT_ALDS ? 16384 : 8 * 256 * 4;
  return slab > tiles ? slab : tiles;
}

// PREP at MT 1: the decode form over rows ktqi_nt_prep_kernel rotated once before the dispatch (the region GSCR would
// write, the same function and bits), so the workgroups skip GSCR's rotation -- every column block repeats it for every
// row of its K slice: 12 / 20 / 30 % of the 48 : 16 layer at T 4 / 8 / 16 (gfx1201, K2). Otherwise the decode form, the
// same K loop (DQ, KS, DOT) and bits.
// KS (decode, MT 1): this workgroup is K slice blockIdx.z of ksn -- it rotates and multiplies only its slice's
// 128-feature blocks [nkb z / ksn, nkb (z + 1) / ksn), writes its raw sums to kpart, and the last of the column
// block's ksn workgroups to arrive (kctr[blockIdx.x]) sums every slice's in slice order (so the bits do not depend on
// who arrives last) into the epilogue. The sums differ from KS off's (one f32 order a slice, then across slices).
// DOT (the decode form at one row, T == 1): each tile's sums by four v_dot2_f32_f16 a lane (its eight k against row 0's)
// instead of a WMMA whose other 15 rows are padding; after the K loop the lane pair (h 0 / 1) adds and row 0's 16 columns
// move into the WMMA accumulator layout for the epilogue. Sums in another order than the WMMA's.
template <class R, int NPW, int MT, bool PREP, int RG, bool KS = false, bool DOT = false, bool PL = false>
static __device__ __forceinline__ void nt_pass(const Ktqr4dDenseGemm& p, const Planes& w, int cb, int rc, int r1, float* lds,
                                               int m, int ksn = 1, float* kpart = nullptr,
                                               unsigned* kctr = nullptr, int r16 = 0, int cnt = 0) {
  constexpr int NW = R::NW;
  const int WORDS = R::words(m);
  constexpr int PF = MT == 1 ? KTQI_DEC_PF : KTQR4D_NT_PF;
  const int SK = p.sk;
  const int tid = (int)threadIdx.x, lane = tid % WAVE32;
  const int wave = __builtin_amdgcn_readfirstlane(tid / WAVE32);
  static_assert(RG == 1 || (PREP && MT > 1 && KTQR4D_NT_ALDS), "row groups are the staged-slab form's");
  static_assert(!KS || (RG == 1 && (MT == 1 || (PREP && KTQR4D_NT_ALDS))),
                "the K split across workgroups: the decode form, or the staged-slab form at one row group");
  static_assert(!DOT || (MT == 1 && RG == 1), "DOT is the decode form's");
  constexpr int WVC = 8 / NPW;           // waves a row group (the 128 columns)
  const int rg = RG > 1 ? wave / WVC : 0, wc = RG > 1 ? wave % WVC : wave;
  const int col_local = wc / SK, ksplit = wc % SK;
  const int h = lane >> 4, nl = lane & 15;
  const int width = w.rows;              // [N, K]: one matrix, no gate/up split
  const int ntiles = cnt > 0 ? cnt : width / 16, ksteps = w.cols / 16;   // cnt: a row span's record stride
  // The seam (above): this workgroup's half of the region, and its scale vector.
  const int mat_a = (w.suh1 != w.suh && cb * 128 >= width / 2) ? 1 : 0;
  const R plan(lane, m);

  // The record: one [N, K] matrix (no mat offset -- the stacked form's `mat * ksteps * ntiles * WORDS`
  // is 0 here).
  gu8 wt[NPW];
  const unsigned* wexp = w.codes;
  // KS: this slice's 128-feature blocks [kb0, kb1)
  [[maybe_unused]] int kb0 = 0, kb1 = w.cols / 128;
  if constexpr (KS) {
    const int nkb = w.cols / 128, z = (int)blockIdx.z;
    kb0 = nkb * z / ksn;
    kb1 = nkb * (z + 1) / ksn;
  }
  const size_t kps = KS ? (size_t)(kb1 - kb0) * 8 : ksteps / SK;
  const size_t ks0 = KS ? (size_t)kb0 * 8 : (size_t)ksplit * kps;
  const int vl = col_local * NPW;
  const int nt0 = cb * 8 + vl % 8;
  const size_t tile0 = ks0 * ntiles + nt0;
#pragma unroll
  for (int j = 0; j < NPW; j++) wt[j] = (gu8)(const unsigned char*)(wexp + (tile0 + j) * WORDS);
  const size_t kbytes = (size_t)ntiles * WORDS * 4;

  // GSCR: rotate this workgroup's rows into the shared region [T][2K], this workgroup's half, a batch of 4 with
  // every load of the batch first (the down's P1c loop, the sorted indirection gone -- dense row m is token m).
  // PREP: ktqi_nt_prep_kernel rotated every row once before this dispatch (the same function, the same bits);
  // in-workgroup, every column block would rotate the same rows again (272 times over at gate_up).
  if constexpr (!PREP) {
    const int nrows = min(KTQ_BLOCK * MT, r1 - rc);
    const int blocks = KS ? kb1 - kb0 : w.cols / 128;   // KS: the slice's blocks only (bk below is relative to kb0)
    const int tasks = nrows * blocks;
    const int nwaves = (int)KTQR4D_BDIM / WAVE32;
    constexpr int NB = 4;
    typedef const __attribute__((address_space(1))) v2u* gv2;
    const gu8 xb = (gu8)(const unsigned char*)p.x;
    const gu8 sx = (gu8)(const unsigned char*)(mat_a ? w.suh1 : w.suh);
    _Float16* xo = (_Float16*)p.xr + (size_t)mat_a * w.cols;
    for (int t0 = wave; t0 < tasks; t0 += NB * nwaves) {
      int bi[NB], bk[NB];
      v2u bx[NB], bs[NB];
#pragma unroll
      for (int b = 0; b < NB; b++) {
        const int t1 = t0 + b * nwaves, tsk = t1 < tasks ? t1 : t0;
        bi[b] = tsk / blocks;
        bk[b] = tsk - bi[b] * blocks + kb0;
      }
#pragma unroll
      for (int b = 0; b < NB; b++) {
        bx[b] = *(gv2)(xb + ((size_t)(rc + bi[b]) * p.x_pitch + bk[b] * 128 + 4 * lane) * 2);
        bs[b] = *(gv2)(sx + (size_t)(bk[b] * 128 + 4 * lane) * 2);
      }
#pragma unroll
      for (int b = 0; b < NB; b++)
        if (t0 + b * nwaves < tasks)
          *(v2u*)(xo + (size_t)(rc + bi[b]) * p.xr_pitch + bk[b] * 128 + 4 * lane) =
              rotate128_math(bx[b], bs[b], p.x_bf16 == 0, lane);
    }
    __syncthreads();   // the workgroup's release/acquire on global: its rows are visible to its reads
  }

  // Tile t's rows: rc + 16 t + nl; a row past the run reads the run's first row (valid memory) and is not stored.
  int row[MT];
  bool in_run[MT];
  unsigned avo[MT];
#pragma unroll
  for (int t = 0; t < MT; t++) {
    row[t] = rc + KTQ_BLOCK * (MT * rg + t) + nl;
    in_run[t] = KTQ_BLOCK * (MT * rg + t) + nl < r1 - rc;
    avo[t] = (unsigned)((size_t)(in_run[t] ? row[t] : rc) * p.xr_pitch + 4 * h) * 2;
  }
  gu8 abase = (gu8)(const unsigned char*)((const _Float16*)p.xr + (size_t)mat_a * w.cols + (size_t)ks0 * 16);

  v8f acc[MT][NPW];
#pragma unroll
  for (int t = 0; t < MT; t++)
#pragma unroll
    for (int j = 0; j < NPW; j++) acc[t][j] = (v8f)(0.f);
  [[maybe_unused]] float dacc[NPW];                     /* DOT: this lane's column (n = lane % 16) over its k half */
#pragma unroll
  for (int j = 0; j < NPW; j++) dacc[j] = 0.f;
  // DQ (mad, KTQI_DEC_Q): the WMMAs take the grid indices q, the sums are scaled by the step once after the K loop
  // (ktqi_fin16q) -- the decode form, and the slab form's KS instances (17..128 rows; the 48 : 16 layer x0.96 at 17..48
  // rows on gfx1201 K2, w256). The prefill forms past 128 rows keep the codebook's fp16 values.
  constexpr bool DQ = KTQI_DEC_Q && (MT == 1 || KS) && R::CBV == KTQI_DEV_CB_MAD;

  // The K loop: the buffer form with KTQR4D_NT_PF stages; K = 4 takes three words a run, every other K four.
  [[maybe_unused]] const __amdgpu_buffer_rsrc_t wrs =
      __builtin_amdgcn_make_buffer_rsrc((void*)ktqi_uniform_ptr(wexp), (short)0, 0x7fffffff, 0x31004000);
  [[maybe_unused]] const __amdgpu_buffer_rsrc_t ars =
      __builtin_amdgcn_make_buffer_rsrc((void*)ktqi_uniform_ptr((const void*)abase), (short)0, 0x7fffffff, 0x31004000);
  [[maybe_unused]] const unsigned bso = (unsigned)(tile0 * WORDS * 4);
  [[maybe_unused]] const unsigned bwm = 4u * (unsigned)plan.woff[0][0];
  [[maybe_unused]] const unsigned bw0 = 4u * (unsigned)plan.woff[0][1];
  [[maybe_unused]] const unsigned bwp = 4u * (unsigned)plan.woff[1][NW - 1];
  constexpr bool kBuf = KTQR4D_BUF && (NW == 2 || KTQI_NW3_BUF) && (R::K4 || KTQR4D_NT_KX_BUF);
  constexpr int kAux = KTQR4D_NT && !PL ? 1 : 0;   // PL: plain weight loads (ktqi_plain_loads)

#define NT_LOAD(ks, W_, A_)                                                        \
  do {                                                                               \
    if constexpr (kBuf) {                                                            \
      const unsigned so_ = bso + (unsigned)(ks) * (unsigned)kbytes;                  \
      _Pragma("unroll") for (int j = 0; j < NPW; j++) {                                \
        if constexpr (R::K4) {                                                       \
          unsigned m_, z_, q_;                                                       \
          m_ = __builtin_amdgcn_raw_buffer_load_b32(wrs, bwm + j * WORDS * 4, so_, kAux); \
          z_ = __builtin_amdgcn_raw_buffer_load_b32(wrs, bw0 + j * WORDS * 4, so_, kAux); \
          q_ = __builtin_amdgcn_raw_buffer_load_b32(wrs, bwp + j * WORDS * 4, so_, kAux); \
          W_[j][0][0] = m_; W_[j][0][1] = z_; W_[j][1][0] = z_; W_[j][1][1] = q_;   \
        } else {                                                                     \
          _Pragma("unroll") for (int r = 0; r < 2; r++)                               \
          _Pragma("unroll") for (int x = 0; x < NW; x++) {                           \
            if constexpr (R::JOIN) {                                                 \
              if (r == 0 && x == 1) { W_[j][0][1] = 0u; continue; }                  \
            }                                                                        \
            if constexpr (R::JOIN3) {                                                \
              if (r == 0 && x == 2) { W_[j][0][2] = 0u; continue; }                  \
            }                                                                        \
            W_[j][r][x] = __builtin_amdgcn_raw_buffer_load_b32(wrs, 4u * (unsigned)plan.woff[r][x] + j * WORDS * 4, so_, kAux); \
          }                                                                          \
        }                                                                            \
      }                                                                              \
      _Pragma("unroll") for (int t = 0; t < MT; t++) {                                 \
        const v2u x0_ = __builtin_amdgcn_raw_buffer_load_b64(ars, avo[t], (unsigned)(ks) * 32u, 0);      \
        const v2u x1_ = __builtin_amdgcn_raw_buffer_load_b64(ars, avo[t] + 16u, (unsigned)(ks) * 32u, 0); \
        const v4u x4_ = {x0_[0], x0_[1], x1_[0], x1_[1]};                            \
        A_[t] = __builtin_bit_cast(v8h, x4_);                                        \
      }                                                                              \
    } else {                                                                         \
      _Pragma("unroll") for (int j = 0; j < NPW; j++) {                                \
        const gu8 tb_ = wt[j] + (size_t)(ks) * kbytes;                                 \
        _Pragma("unroll") for (int r = 0; r < 2; r++)                                \
        _Pragma("unroll") for (int x = 0; x < NW; x++) {                             \
          if constexpr (R::JOIN) {                                                   \
            if (r == 0 && x == 1) { W_[j][0][1] = 0u; continue; }                    \
          }                                                                          \
          if constexpr (R::JOIN3) {                                                  \
            if (r == 0 && x == 2) { W_[j][0][2] = 0u; continue; }                    \
          }                                                                          \
          W_[j][r][x] = kAux ? __builtin_nontemporal_load((gu32)(tb_ + 4u * (unsigned)plan.woff[r][x])) \
                                   : *(gu32)(tb_ + 4u * (unsigned)plan.woff[r][x]);  \
        }                                                                            \
      }                                                                              \
      _Pragma("unroll") for (int t = 0; t < MT; t++) {                                 \
        const unsigned char* ap_ = (const unsigned char*)abase + avo[t] + (unsigned)(ks) * 32u; \
        const v2u x0_ = *(const v2u*)ap_;                                            \
        const v2u x1_ = *(const v2u*)(ap_ + 16u);                                    \
        const v4u x4_ = {x0_[0], x0_[1], x1_[0], x1_[1]};                            \
        A_[t] = __builtin_bit_cast(v8h, x4_);                                        \
      }                                                                              \
    }                                                                                \
  } while (0)

#define NT_COMPUTE(W_, A_)                                                         \
  do {                                                                               \
    _Pragma("unroll") for (int j = 0; j < NPW; j++) {                                \
      const v8h wf = plan.template decode<DQ>(W_[j]);                                \
      if constexpr (DOT) {                                                           \
        const v8h af_ = A_[0];                                                       \
        float d_ = dacc[j];                                                          \
        _Pragma("unroll") for (int e = 0; e < 8; e += 2)                             \
          d_ = __builtin_amdgcn_fdot2((v2h){wf[e], wf[e + 1]}, (v2h){af_[e], af_[e + 1]}, d_, false); \
        dacc[j] = d_;                                                                \
      } else {                                                                       \
        _Pragma("unroll") for (int t = 0; t < MT; t++) acc[t][j] = mma(wf, A_[t], acc[t][j]); \
      }                                                                              \
    }                                                                                \
  } while (0)

  if constexpr (PREP && MT > 1 && KTQR4D_NT_ALDS) {
    constexpr int KC = KTQR4D_NT_KC, AP = KTQR4D_NT_AP, ROWS = 16 * MT * RG, SLAB = ROWS * AP;
    static_assert(KC % PF == 0, "the weight stages index by the slab's step");
    _Float16* const abuf = (_Float16*)lds;          // [2][16 MT][AP] (the epilogue reuses it after the loop)
    constexpr int nth = WVC * RG * WAVE32;
    constexpr int NLD = (ROWS * KC * 2 + nth - 1) / nth;   // 16-B loads a thread
    const _Float16* const xrow = (const _Float16*)p.xr + (size_t)mat_a * w.cols + (size_t)ks0 * 16;   // KS: the slice's
    v4u stg[NLD];
    auto slab_load = [&](int c) {
#pragma unroll
      for (int i = 0; i < NLD; i++) {
        const int idx = tid + nth * i, r = idx / (2 * KC), q = idx % (2 * KC);
        const int rr = rc + r < r1 ? rc + r : rc;   // a row past the run reads the run's first (not stored)
        stg[i] = idx < ROWS * 2 * KC ? *(const v4u*)(xrow + (size_t)rr * p.xr_pitch + c * KC * 16 + q * 8) : (v4u)(0u);
      }
    };
    auto slab_store = [&](int b) {
#pragma unroll
      for (int i = 0; i < NLD; i++) {
        const int idx = tid + nth * i, r = idx / (2 * KC), q = idx % (2 * KC);
        if (idx < ROWS * 2 * KC) *(v4u*)(abuf + b * SLAB + r * AP + q * 8) = stg[i];
      }
    };
#define NT_LOADW(ks, W_)                                                           \
    do {                                                                             \
      const unsigned so_ = bso + (unsigned)(ks) * (unsigned)kbytes;                  \
      _Pragma("unroll") for (int j = 0; j < NPW; j++) {                                \
        if constexpr (kBuf && R::K4) {                                               \
          unsigned m_, z_, q_;                                                       \
          m_ = __builtin_amdgcn_raw_buffer_load_b32(wrs, bwm + j * WORDS * 4, so_, kAux); \
          z_ = __builtin_amdgcn_raw_buffer_load_b32(wrs, bw0 + j * WORDS * 4, so_, kAux); \
          q_ = __builtin_amdgcn_raw_buffer_load_b32(wrs, bwp + j * WORDS * 4, so_, kAux); \
          W_[j][0][0] = m_; W_[j][0][1] = z_; W_[j][1][0] = z_; W_[j][1][1] = q_;   \
        } else if constexpr (kBuf) {                                                 \
          _Pragma("unroll") for (int r = 0; r < 2; r++)                              \
          _Pragma("unroll") for (int x = 0; x < NW; x++) {                           \
            if constexpr (R::JOIN) {                                                 \
              if (r == 0 && x == 1) { W_[j][0][1] = 0u; continue; }                  \
            }                                                                        \
            if constexpr (R::JOIN3) {                                                \
              if (r == 0 && x == 2) { W_[j][0][2] = 0u; continue; }                  \
            }                                                                        \
            W_[j][r][x] = __builtin_amdgcn_raw_buffer_load_b32(wrs, 4u * (unsigned)plan.woff[r][x] + j * WORDS * 4, so_, kAux); \
          }                                                                          \
        } else {                                                                     \
          const gu8 tb_ = wt[j] + (size_t)(ks) * kbytes;                             \
          _Pragma("unroll") for (int r = 0; r < 2; r++)                              \
          _Pragma("unroll") for (int x = 0; x < NW; x++) {                           \
            if constexpr (R::JOIN) {                                                 \
              if (r == 0 && x == 1) { W_[j][0][1] = 0u; continue; }                  \
            }                                                                        \
            if constexpr (R::JOIN3) {                                                \
              if (r == 0 && x == 2) { W_[j][0][2] = 0u; continue; }                  \
            }                                                                        \
            W_[j][r][x] = *(gu32)(tb_ + 4u * (unsigned)plan.woff[r][x]);             \
          }                                                                          \
        }                                                                            \
      }                                                                              \
    } while (0)
    unsigned wb[PF][NPW][2][NW];
#pragma unroll
    for (int u = 0; u < PF - 1; u++) NT_LOADW(u < kps ? u : kps - 1, wb[u]);
    const int nchunks = (int)kps / KC;
    slab_load(0);
    slab_store(0);
    lds_barrier();   // LDS only: the rows came from an earlier dispatch
    for (int c = 0; c < nchunks; c++) {
      if (c + 1 < nchunks) slab_load(c + 1);
      const _Float16* const ab_ = abuf + (c & 1) * SLAB;
#pragma unroll
      for (int u = 0; u < KC; u++) {
        const int ks = c * KC + u;
        const int ls = ks + PF - 1 < (int)kps ? ks + PF - 1 : (int)kps - 1;
        NT_LOADW(ls, wb[(u + PF - 1) % PF]);
        v8h af[MT];
#pragma unroll
        for (int t = 0; t < MT; t++) af[t] = frag_lds(ab_ + (16 * (MT * rg + t) + nl) * AP + u * 16 + 4 * h);
#pragma unroll
        for (int j = 0; j < NPW; j++) {
          const v8h wf = plan.template decode<DQ>(wb[u % PF][j]);
#pragma unroll
          for (int t = 0; t < MT; t++) acc[t][j] = mma(wf, af[t], acc[t][j]);
        }
      }
      if (c + 1 < nchunks) slab_store((c + 1) & 1);
      lds_barrier();   // LDS only: the rows came from an earlier dispatch
    }
#undef NT_LOADW
  } else {
  // The loads are unconditional (the step index clamps to the last one) -- a branch around the prefetch
  // serialised it with the math.
  unsigned wb[PF][NPW][2][NW];
  v8h ab[PF][MT];
#pragma unroll
  for (int u = 0; u < PF - 1; u++)
    NT_LOAD(u < kps ? u : kps - 1, wb[u], ab[u]);
  int ks = 0;
  for (; ks + PF <= kps; ks += PF) {
#pragma unroll
    for (int u = 0; u < PF; u++) {
      const int ls = ks + u + PF - 1 < kps ? ks + u + PF - 1 : kps - 1;
      NT_LOAD(ls, wb[(u + PF - 1) % PF], ab[(u + PF - 1) % PF]);
      NT_COMPUTE(wb[u], ab[u]);
    }
  }
#pragma unroll
  for (int u = 0; u < PF - 1; u++)
    if (ks + u < kps) NT_COMPUTE(wb[u], ab[u]);
  }
#undef NT_LOAD
#undef NT_COMPUTE

  if constexpr (DOT) {
    // column n's sum = lane n's + lane n + 16's; row 0's columns 8 h + e go to lane 16 h's element e (other rows: zero,
    // never stored)
#pragma unroll
    for (int j = 0; j < NPW; j++) {
      const float c = dacc[j] + __shfl_xor(dacc[j], 16, WAVE32);
#pragma unroll
      for (int e = 0; e < 8; e++) acc[0][j][e] = __shfl(c, 8 * h + e, WAVE32);
    }
  }
  if constexpr (DQ) {
    const float step = (float)__builtin_bit_cast(_Float16, (unsigned short)KTQI_I8_STEP);
#pragma unroll
    for (int t = 0; t < MT; t++)
#pragma unroll
      for (int j = 0; j < NPW; j++) acc[t][j] *= step;
  }
  if constexpr (KS) {
    // this slice's raw sums: lane (row rc + 16 t + nl, columns 16 tile + 8 h + e of the block) of [ksn][T][N], the run's
    // rows only; the counter is the (column block, workgroup row)'s
    const int nrun = r1 - rc, N = w.rows, T = p.T;
    unsigned* const kc = kctr + cb + (int)blockIdx.y * (N / 128);
    float* const pz = kpart + ((size_t)blockIdx.z * T + rc) * N;
#pragma unroll
    for (int t = 0; t < MT; t++)
#pragma unroll
      for (int j = 0; j < NPW; j++)
        if (16 * t + nl < nrun) {
          float* const d = pz + (size_t)(16 * t + nl) * N + cb * 128 + 16 * (col_local * NPW + j) + 8 * h;
          *(v4f*)d = (v4f){acc[t][j][0], acc[t][j][1], acc[t][j][2], acc[t][j][3]};
          *(v4f*)(d + 4) = (v4f){acc[t][j][4], acc[t][j][5], acc[t][j][6], acc[t][j][7]};
        }
    unsigned* const s_arrived = (unsigned*)lds + ktqi_nt_lds_bytes(MT, RG) / 4;   // past the tiles (the launch's + 16 B)
    __threadfence();
    __syncthreads();
    if (tid == 0)
      *s_arrived = __hip_atomic_fetch_add(kc, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();
    if (*s_arrived != (unsigned)ksn - 1u) return;   // workgroup-uniform
    if (tid == 0) __hip_atomic_store(kc, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    __threadfence();
#pragma unroll
    for (int t = 0; t < MT; t++)
#pragma unroll
      for (int j = 0; j < NPW; j++) {
        v8f s = (v8f)(0.f);
        if (16 * t + nl < nrun)
          for (int z = 0; z < ksn; z++) {
            const float* const d =
                kpart + ((size_t)z * T + rc + 16 * t + nl) * N + cb * 128 + 16 * (col_local * NPW + j) + 8 * h;
            const v4f a = *(const v4f*)d, b = *(const v4f*)(d + 4);
            s += (v8f){a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]};
          }
        acc[t][j] = s;
      }
  }
#pragma unroll
  for (int t = 0; t < MT; t++) {
    if (SK > 1) splitk_reduce<NPW>(acc[t], lds, col_local, ksplit, SK, lane);
    epilogue_block<NPW, 1, false, false, KTQR4D_NT_EPIC, false, (MT > 1)>(p, w, acc[t], col_local, ksplit, lane, cb, row[t],
                                                        in_run[t], true, lds + rg * 4096, nullptr, r16);   // 16 KB a group
  }
}

// One workgroup = (128-column block blockIdx.x, MT 16-row tiles from blockIdx.y * 16 MT): one pass, its own rows.
// Column blocks fastest: the resident workgroups share one row block's activations. REFUTED, the swap (row blocks
// fastest, to share a column block's weights): 2k prefill 2454 -> 3590 ms, ffn_down (K 17408, a 37 MB
// activation) 4.4 -> 8.1 ms a call.
template <class R, int NPW, int MT, bool PREP, int RG, bool KS = false, bool DOT = false, class CH = R4dUnchained,
          bool PL = false>
__global__ void __launch_bounds__(KTQR4D_NT_LB)
#if KTQR4D_NT_WPE > 0
KTQR4D_NT_WPE_ATTR
#else
__attribute__((amdgpu_waves_per_eu((MT > 1 || R::NW == 3 || NPW == 4) ? 6 : 8, (MT > 1 || R::NW == 3 || NPW == 4) ? 6 : 8)))
#endif
ktqi_gemm_nt_kernel(KtqiGemm q) {
  if constexpr (CH::on) r4d_chain_wait();
  KTQR4D_KARG_PREFETCH();
  /* Materialize architected ttmp workgroup IDs into plain SGPRs after r4d_chain_wait() so LLVM
   * cannot schedule a ttmp read between v_cmp and v_cndmask in nt_pass (radisa ALU_WAIT_TTMP). */
  int cb = (int)blockIdx.x;
  int by = (int)blockIdx.y;
#ifdef __HIP_DEVICE_COMPILE__
  asm volatile("" : "+s"(cb), "+s"(by));
#endif
  extern __shared__ float lds[];
  const Ktqr4dDenseGemm& p = q.g;
  const Planes w = planes_of(p, 0);   // the one weight
  const int rc = by * KTQ_BLOCK * MT * RG;
  if (rc < p.T)
    nt_pass<R, NPW, MT, PREP, RG, KS, DOT, PL>(p, w, cb, rc, min(rc + KTQ_BLOCK * MT * RG, (int)p.T), lds, q.m, q.ksn,
                                      q.part, q.kctr, q.r16, q.cnt);
  if constexpr (CH::on) r4d_chain_done();
}


// INT8 VERIFY (the declaration's int8_verify parameter; nt.c): a8g128 launches of KTQI_AQ_I8V_MIN_ROWS .. KTQI_KS_MAX_ROWS rows
// (17 .. 128: the slab form's grid, MT 2 .. 4) on the A8 path's int8 rows instead of nt_pass's f16 rows. Each row
// quantised once a 128-feature block as ktqi_a8_actq does (rotate128 with suh / suh.1, the block's absmax, int8): a
// producer's AQ planes (the int8 form), else ktqi_nt_prep8_kernel's (rows of KTQI_A8_ROW_BYTES(K) in the region). The
// weight decoded to its int8 grid indices in registers (decode8: the iu8 WMMA's A operand in the decode's own lane order,
// no exchange), one iu8 WMMA a (k step, tile); per 128-feature block the exact int sums (|sum| < 2^21) converted to f32
// exactly and folded with the row's scale (one FMA), x KTQI_A8_WS; then nt_pass's KS / epilogue. The A8 path folds
// radiance's way instead (the sums biased by 1.5 2^23 and read as f32, the bias taken out every 8 blocks: ~5e-4 of a
// block sum); the exact fold ran the layer 3-4 % faster at K2.75 and scored the same on the full jc228 at 3.00 T 128
// without its top documents (w256). The loads run ahead: KTQI_I8V_PF stages of weight words; the rows' int8 fragments
// KTQI_I8V_PFX stages ahead from L2 at 2 tiles up to KTQI_I8V_XL_ROWS rows, else from an LDS slab (XL: a block staged a
// block ahead); the next block's scales one block ahead. A tile's sums do not depend on MT or the load schedule (the int
// sums are exact; the fold runs block by block in k order). Numerics: the A8 path's int8 rows and int sums, not nt_pass's
// f16 rows. At one tile (2 .. 16 rows) nt_pass's decode form stays: this loop ran the 48 : 16 layer x1.14-1.36 slower
// there (gfx1201 K2; x1.03-1.10 with four accumulator chains a tile, and e2e no faster with a producer's rows: w256).
#ifndef KTQI_I8V_PF
#define KTQI_I8V_PF 4   // weight load stages (a divisor of 8: a block's k steps)
#endif
#ifndef KTQI_I8V_PFX
#define KTQI_I8V_PFX 4  // row fragment stages (a divisor of 8)
#endif
#ifndef KTQI_I8V_XL_ROWS
#define KTQI_I8V_XL_ROWS 28   // past this many rows the rows go through LDS (XL: a block staged a block ahead, double-buffered)
#endif
static_assert(8 % KTQI_I8V_PF == 0 && 8 % KTQI_I8V_PFX == 0, "the stages index by a block's k step");
template <class R, int NPW, int MT, bool KS, bool XL>
static __device__ __forceinline__ void nt_pass_i8(const KtqiGemm& q, const Planes& w, int cb, int rc, int r1, float* lds) {
  static_assert(NPW == 2, "the shipped arm");
  const Ktqr4dDenseGemm& p = q.g;
  const int m = q.m, ksn = q.ksn, r16 = q.r16;
  float* const kpart = q.part;
  unsigned* const kctr = q.kctr;
  constexpr int NW = R::NW, PF = KTQI_I8V_PF, PFX = KTQI_I8V_PFX;
  typedef int i2v __attribute__((ext_vector_type(2)));
  typedef int i8v __attribute__((ext_vector_type(8)));
  const int WORDS = R::words(m);
  const int tid = (int)threadIdx.x, lane = tid % WAVE32;
  const int wave = __builtin_amdgcn_readfirstlane(tid / WAVE32);
  const int h = lane >> 4, nl = lane & 15;
  const int N = w.rows, K = w.cols, ntiles = N / 16, nkb = K / 128, nrows = r1 - rc;
  const int mats = w.suh1 != w.suh ? 2 : 1, mat_a = (mats == 2 && cb * 128 >= N / 2) ? 1 : 0;
  int kb0 = 0, kb1 = nkb;
  if constexpr (KS) {
    const int z = (int)blockIdx.z;
    kb0 = nkb * z / ksn;
    kb1 = nkb * (z + 1) / ksn;
  }
  // the rows (ktqi_dev.h i8x): this matrix's int8 row r at xb + r ld, its f32 scales at + soff
  const unsigned char* const xb8 = q.i8x + (size_t)mat_a * q.i8_mx;
  const unsigned xstride = (unsigned)q.i8_ld, soff = (unsigned)(q.i8_so + mat_a * (q.i8_ms - q.i8_mx));

  const R plan(lane, m);
  const int nt0 = cb * 8 + wave * NPW;
  const __amdgpu_buffer_rsrc_t wrs =
      __builtin_amdgcn_make_buffer_rsrc((void*)ktqi_uniform_ptr(w.codes), (short)0, 0x7fffffff, 0x31004000);
  const __amdgpu_buffer_rsrc_t xrs =
      __builtin_amdgcn_make_buffer_rsrc((void*)ktqi_uniform_ptr(xb8), (short)0, 0x7fffffff, 0x31004000);
  const unsigned bso = (unsigned)(((size_t)kb0 * 8 * ntiles + nt0) * WORDS * 4), kbytes = (unsigned)ntiles * WORDS * 4,
                 jbytes = WORDS * 4;
  [[maybe_unused]] const unsigned bwm = 4u * (unsigned)plan.woff[0][0];
  [[maybe_unused]] const unsigned bw0 = 4u * (unsigned)plan.woff[0][1];
  [[maybe_unused]] const unsigned bwp = 4u * (unsigned)plan.woff[1][NW - 1];
  constexpr int kAux = KTQR4D_NT ? 1 : 0;
  const int kps = (kb1 - kb0) * 8, nb = kb1 - kb0;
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
            if constexpr (R::JOIN) {
              if (r == 0 && x == 1) { W[j][0][1] = 0u; continue; }
            }
            if constexpr (R::JOIN3) {
              if (r == 0 && x == 2) { W[j][0][2] = 0u; continue; }
            }
            W[j][r][x] = __builtin_amdgcn_raw_buffer_load_b32(wrs, 4u * (unsigned)plan.woff[r][x] + j * jbytes, so, kAux);
          }
      }
    }
  };
  // tile t's rows: rc + 16 t + nl (a row past the run reads the run's first: valid memory, never stored); the lane's eight
  // bytes of a k step are the dwords at 4 h and 8 + 4 h of its 16 (the decode's element order: loadx below)
  unsigned xo[MT], so[MT];
#pragma unroll
  for (int t = 0; t < MT; t++) {
    const unsigned r = (unsigned)(16 * t + nl < nrows ? rc + 16 * t + nl : rc);
    xo[t] = r * xstride + (unsigned)kb0 * 128u + 4u * (unsigned)h;
    so[t] = r * xstride + soff + 4u * (unsigned)kb0;
  }
  // XL: the rows of a block staged in LDS ([2][16 MT][XP] bytes), the next block's loaded into registers a block ahead
  constexpr int XP = 136, XSLAB = 16 * MT * XP, NXL = XL ? MT : 1;   // 16-B chunks a thread: 16 MT rows x 8 / 128 threads
  uint8_t* const s_x = (uint8_t*)lds;
  [[maybe_unused]] v4u xstg[NXL];
  [[maybe_unused]] unsigned xso[NXL], xsl[NXL];
  if constexpr (XL) {
#pragma unroll
    for (int i = 0; i < NXL; i++) {
      const int idx = tid + 128 * i, r = idx / 8, c = idx % 8;
      xso[i] = (unsigned)(r < nrows ? rc + r : rc) * xstride + (unsigned)kb0 * 128u + 16u * (unsigned)c;
      xsl[i] = (unsigned)(r * XP + 16 * c);
    }
  }
  auto stage_load = [&](int g) {
#pragma unroll
    for (int i = 0; i < NXL; i++) xstg[i] = __builtin_bit_cast(v4u, __builtin_amdgcn_raw_buffer_load_b128(xrs, xso[i], (unsigned)g * 128u, 0));
  };
  auto stage_store = [&](int b) {
#pragma unroll
    for (int i = 0; i < NXL; i++) *(v4u*)(s_x + b * XSLAB + xsl[i]) = xstg[i];
  };
  // The A fragment is the decode's own (no lane exchange): lane (n, h) holds positions 4 h .. 4 h + 3 and 8 + 4 h .. 8 + 4 h + 3
  // of the k step (the f16 fragment's), which the iu8 WMMA reads as k 8 h .. 8 h + 7; the B fragment takes the rows' bytes
  // in the same order (the two dwords at 4 h and 8 + 4 h), so every product pairs the same position and the int sums are
  // the exchanged form's exactly.
  auto loadx = [&](int ks, i2v (&X)[MT]) {
#pragma unroll
    for (int t = 0; t < MT; t++) {
      X[t][0] = (int)__builtin_amdgcn_raw_buffer_load_b32(xrs, xo[t], (unsigned)ks * 16u, 0);
      X[t][1] = (int)__builtin_amdgcn_raw_buffer_load_b32(xrs, xo[t] + 8u, (unsigned)ks * 16u, 0);
    }
  };
  auto ldsx = [&](int b, int u, i2v (&X)[MT]) {
#pragma unroll
    for (int t = 0; t < MT; t++) {
      const uint8_t* const q_ = s_x + b * XSLAB + (16 * t + nl) * XP + 16 * u + 4 * h;
      X[t][0] = *(const int*)q_;
      X[t][1] = *(const int*)(q_ + 8);
    }
  };
  auto loads = [&](int g, float (&S)[MT]) {
#pragma unroll
    for (int t = 0; t < MT; t++) S[t] = __builtin_bit_cast(float, __builtin_amdgcn_raw_buffer_load_b32(xrs, so[t], (unsigned)g * 4u, 0));
  };

  unsigned wb[PF][NPW][2][NW];
#pragma unroll
  for (int u = 0; u < PF - 1; u++) loadw(u < kps ? u : kps - 1, wb[u]);
  i2v xb[PFX][MT];
  if constexpr (XL) {
    stage_load(0);
    stage_store(0);
    stage_load(nb > 1 ? 1 : 0);
    lds_barrier();
  } else {
#pragma unroll
    for (int u = 0; u < PFX - 1; u++) loadx(u < kps ? u : kps - 1, xb[u]);
  }
  float asn[MT];
  loads(0, asn);

  v8f out[MT][NPW];
#pragma unroll
  for (int t = 0; t < MT; t++)
#pragma unroll
    for (int j = 0; j < NPW; j++) out[t][j] = (v8f)(0.0f);
  for (int g = 0; g < nb; g++) {
    float as[MT];
#pragma unroll
    for (int t = 0; t < MT; t++) as[t] = asn[t];
    loads(g + 1 < nb ? g + 1 : g, asn);
    v8f raw[MT][NPW];
#pragma unroll
    for (int t = 0; t < MT; t++)
#pragma unroll
      for (int j = 0; j < NPW; j++) raw[t][j] = __builtin_bit_cast(v8f, (i8v)(0));
#pragma unroll
    for (int u = 0; u < 8; u++) {
      const int ks = g * 8 + u;
      loadw(ks + PF - 1 < kps ? ks + PF - 1 : kps - 1, wb[(u + PF - 1) % PF]);
      if constexpr (XL) ldsx(g & 1, u, xb[u % PFX]);
      else if constexpr (PFX > 1) loadx(ks + PFX - 1 < kps ? ks + PFX - 1 : kps - 1, xb[(u + PFX - 1) % PFX]);
      else loadx(ks, xb[0]);
#pragma unroll
      for (int j = 0; j < NPW; j++) {
        unsigned d[2];
        plan.decode8(wb[u % PF][j], d);
        const i2v wf = {(int)d[0], (int)d[1]};
#pragma unroll
        for (int t = 0; t < MT; t++)
          if (t * 16 < nrows)   // workgroup-uniform
            raw[t][j] = __builtin_bit_cast(v8f, __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                                                    true, wf, true, xb[u % PFX][t], __builtin_bit_cast(i8v, raw[t][j]), false));
      }
    }
    if constexpr (XL) {   // the next block's rows into the other buffer (read two blocks ago), the one after into registers
      stage_store((g + 1) & 1);
      stage_load(g + 2 < nb ? g + 2 : nb - 1);
      lds_barrier();
    }
#pragma unroll
    for (int t = 0; t < MT; t++) {
      if (t * 16 < nrows) {
#pragma unroll
        for (int j = 0; j < NPW; j++)
#pragma unroll
          for (int e = 0; e < 8; e++) out[t][j][e] = fmaf((float)__builtin_bit_cast(i8v, raw[t][j])[e], as[t], out[t][j][e]);
      }
    }
  }
  v8f acc[MT][NPW];
#pragma unroll
  for (int t = 0; t < MT; t++)
#pragma unroll
    for (int j = 0; j < NPW; j++) acc[t][j] = out[t][j] * KTQI_A8_WS;

  if constexpr (KS) {   // nt_pass's (absolute rows, a counter a column block and workgroup row)
    const int T = p.T;
    unsigned* const kc = kctr + cb + (int)blockIdx.y * (N / 128);
    float* const pz = kpart + ((size_t)blockIdx.z * T + rc) * N;
#pragma unroll
    for (int t = 0; t < MT; t++)
#pragma unroll
      for (int j = 0; j < NPW; j++)
        if (16 * t + nl < nrows) {
          float* const d = pz + (size_t)(16 * t + nl) * N + cb * 128 + 16 * (wave * NPW + j) + 8 * h;
          *(v4f*)d = (v4f){acc[t][j][0], acc[t][j][1], acc[t][j][2], acc[t][j][3]};
          *(v4f*)(d + 4) = (v4f){acc[t][j][4], acc[t][j][5], acc[t][j][6], acc[t][j][7]};
        }
    unsigned* const s_arrived = (unsigned*)lds + ktqi_nt_lds_bytes(MT, 1) / 4;
    __threadfence();
    __syncthreads();
    if (tid == 0) *s_arrived = __hip_atomic_fetch_add(kc, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();
    if (*s_arrived != (unsigned)ksn - 1u) return;
    if (tid == 0) __hip_atomic_store(kc, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    __threadfence();
#pragma unroll
    for (int t = 0; t < MT; t++)
#pragma unroll
      for (int j = 0; j < NPW; j++) {
        v8f s = (v8f)(0.f);
        if (16 * t + nl < nrows)
          for (int z = 0; z < ksn; z++) {
            const float* const d = kpart + ((size_t)z * T + rc + 16 * t + nl) * N + cb * 128 + 16 * (wave * NPW + j) + 8 * h;
            const v4f a = *(const v4f*)d, b = *(const v4f*)(d + 4);
            s += (v8f){a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]};
          }
        acc[t][j] = s;
      }
  }
#pragma unroll
  for (int t = 0; t < MT; t++) {
    const int row = rc + 16 * t + nl;
    epilogue_block<NPW, 1, false, false, KTQR4D_NT_EPIC>(p, w, acc[t], wave, 0, lane, cb, row, 16 * t + nl < nrows, true, lds,
                                                        nullptr, r16);
  }
}

// Waves a SIMD: 6, but 5 for the four-tile instance at the three-word rates (K7, K5.125-7.875), which spilled at 6
// (240 VGPRs, 44-96 B of scratch read in the K loop).
template <class R, int NPW, int MT, bool KS, bool XL, class CH = R4dUnchained>
__global__ void __launch_bounds__(KTQR4D_NT_LB)
__attribute__((amdgpu_waves_per_eu(MT == 4 && R::NW == 3 ? 5 : 6, MT == 4 && R::NW == 3 ? 5 : 6)))
ktqi_gemm_nt_i8_kernel(KtqiGemm q) {
  if constexpr (CH::on) r4d_chain_wait();
  extern __shared__ float lds[];
  const Ktqr4dDenseGemm& p = q.g;
  const Planes w = planes_of(p, 0);
  const int rc = (int)blockIdx.y * KTQ_BLOCK * MT;
  if (rc < p.T)
    nt_pass_i8<R, NPW, MT, KS, XL>(q, w, (int)blockIdx.x, rc, min(rc + KTQ_BLOCK * MT, (int)p.T), lds);
  if constexpr (CH::on) r4d_chain_done();
}

#ifdef KTQI_NT_SHARED_IMPL
// INT8 VERIFY's rows: one wave a (row, 128-feature block, matrix) task, ktqi_a8_actq's arithmetic, row t matrix i at
// xr + (t mats + i) KTQI_A8_ROW_BYTES(K): int8 [K], then f32 [K / 128].
static __device__ __forceinline__ void ktqi_nt_prep8_body(const Ktqr4dDenseGemm& p) {
  const Planes w = planes_of(p, 0);
  const int lane = (int)threadIdx.x % WAVE32;
  const long long task = (long long)blockIdx.x * (256 / WAVE32) + (int)threadIdx.x / WAVE32;
  const int K = w.cols, blocks = K / 128, mats = w.suh1 != w.suh ? 2 : 1;
  if (task >= (long long)p.T * blocks * mats) return;
  const int mat = (int)(task % mats), rest = (int)(task / mats), bk = rest % blocks, row = rest / blocks;
  typedef const __attribute__((address_space(1))) v2u* gv2;
  const gu8 xb = (gu8)(const unsigned char*)p.x;
  const gu8 sx = (gu8)(const unsigned char*)(mat ? w.suh1 : w.suh);
  const v2u bx = *(gv2)(xb + ((size_t)row * p.x_pitch + bk * 128 + 4 * lane) * 2);
  const v2u bs = *(gv2)(sx + (size_t)(bk * 128 + 4 * lane) * 2);
  const v2u v = rotate128_math(bx, bs, p.x_bf16 == 0, lane);
  const float mx = wave_max(amax4(v));
  const float inv = ktqi_a8_inv(mx), sc = ktqi_a8_scale(mx);
  unsigned char* const rb = (unsigned char*)p.xr + ((size_t)row * mats + mat) * (size_t)KTQI_A8_ROW_BYTES(K);
  *(unsigned*)(rb + bk * 128 + 4 * lane) = quant4(v, inv);
  if (lane == 0) ((float*)(rb + K))[bk] = sc;
}

template <class CH = R4dUnchained>
__global__ void __launch_bounds__(256) ktqi_nt_prep8_kernel(Ktqr4dDenseGemm p) {
  if constexpr (CH::on) r4d_chain_wait();
  ktqi_nt_prep8_body(p);
  if constexpr (CH::on) r4d_chain_done();
}

extern "C" int ktqi_nt_prep8_go(const Ktqr4dDenseGemm* p, unsigned blocks, int chain, void* stream) {
  Ktqr4dDenseGemm arg = *p;
  void* args[] = {&arg};
  const void* fn = chain ? (const void*)ktqi_nt_prep8_kernel<r4dchain> : (const void*)ktqi_nt_prep8_kernel<R4dUnchained>;
  return hipLaunchKernel(fn, dim3(blocks), dim3(256), args, 0, (hipStream_t)stream) == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}
#else
extern "C" int ktqi_nt_prep8_go(const Ktqr4dDenseGemm* p, unsigned blocks, int chain, void* stream);
#endif

// The prefill form's input rotation, once a row: one wave a (row, 128-feature block, half) task -- whole waves
// (rotate128_math's DPP stages need every lane), the region [T][2K] as the GEMM reads it (half 1 only with suh.1).
// Templated on the codebook only so the codebook's kernels are distinct (the body does not read it).
#ifdef KTQI_NT_SHARED_IMPL
static __device__ __forceinline__ void ktqi_nt_prep_body(const Ktqr4dDenseGemm& p) {
  const Planes w = planes_of(p, 0);
  const int lane = (int)threadIdx.x % WAVE32;
  const long long task = (long long)blockIdx.x * (256 / WAVE32) + (int)threadIdx.x / WAVE32;
  const int blocks = w.cols / 128, mats = w.suh1 != w.suh ? 2 : 1;
  if (task >= (long long)p.T * blocks * mats) return;
  const int mat = (int)(task % mats), rest = (int)(task / mats), bk = rest % blocks, row = rest / blocks;
  typedef const __attribute__((address_space(1))) v2u* gv2;
  const gu8 xb = (gu8)(const unsigned char*)p.x;
  const gu8 sx = (gu8)(const unsigned char*)(mat ? w.suh1 : w.suh);
  const v2u bx = *(gv2)(xb + ((size_t)row * p.x_pitch + bk * 128 + 4 * lane) * 2);
  const v2u bs = *(gv2)(sx + (size_t)(bk * 128 + 4 * lane) * 2);
  *(v2u*)((_Float16*)p.xr + (size_t)row * p.xr_pitch + (size_t)mat * w.cols + bk * 128 + 4 * lane) =
      rotate128_math(bx, bs, p.x_bf16 == 0, lane);
}

template <int CB, class CH = R4dUnchained>
__global__ void __launch_bounds__(256) ktqi_nt_prep_kernel(Ktqr4dDenseGemm p) {
  if constexpr (CH::on) r4d_chain_wait();
  ktqi_nt_prep_body(p);
  if constexpr (CH::on) r4d_chain_done();
}

// Single-read multi-suh f16 input rotation (ktqi_nt_prep): reads x [M, K] once per (row, 128-K block)
// and writes up to 6 rotated f16 planes [M, planes * K] bit-identical to ktqi_nt_prep_kernel.
// Uses a wave-strided grid loop so chained launches can cap blocks to fit v2.11 chain_room().
template <int PLANES>
static __device__ __forceinline__ void ktqi_nt_prep_multi_body(const KtqiPrepArgs& a) {
  const int lane = (int)threadIdx.x % WAVE32;
  const int wave = __builtin_amdgcn_readfirstlane((int)threadIdx.x / WAVE32);
  const unsigned blocks = (unsigned)(a.K / 128);
  const unsigned total = (unsigned)a.M * blocks;
  const unsigned step = gridDim.x * 8u;
  const bool f16 = a.x_bf16 == 0;
  typedef const __attribute__((address_space(1))) v2u* gv2;
  const gu8 xb = (gu8)(const unsigned char*)a.x;
  _Float16* const ob = (_Float16*)a.out;
  for (unsigned task = blockIdx.x * 8u + (unsigned)wave; task < total; task += step) {
    const unsigned row = task / blocks;
    const unsigned bk = task - row * blocks;
    const size_t col_off = (size_t)bk * 128u + (size_t)(4 * lane);
    const v2u bx = *(gv2)(xb + ((size_t)row * (size_t)a.x_pitch + col_off) * 2u);
    _Float16* const orow = ob + (size_t)row * (size_t)a.out_pitch + col_off;
#pragma unroll
    for (int i = 0; i < PLANES; ++i) {
      const gu8 sx = (gu8)(const unsigned char*)a.s[i];
      const v2u bs = *(gv2)(sx + col_off * 2u);
      *(v2u*)(orow + (size_t)i * (size_t)a.K) = rotate128_math(bx, bs, f16, lane);
    }
  }
}

template <int PLANES, class CH = R4dUnchained>
__global__ void __launch_bounds__(256) ktqi_nt_prep_multi_kernel(KtqiPrepArgs a) {
  if constexpr (CH::on) r4d_chain_wait();
  ktqi_nt_prep_multi_body<PLANES>(a);
  if constexpr (CH::on) r4d_chain_done();
}

static unsigned ktqi_prep_chain_blocks() {
  static std::atomic<int> cached{-1};
  int v = cached.load(std::memory_order_relaxed);
  if (v < 0) {
    v = 32;   // 32 blocks * 8 waves = 256 waves (fits 384-wave chain_room behind a 128-wave norm)
    if (const char* s = std::getenv("KTQI_PREP_CHAIN_BLOCKS")) {
      char* end = nullptr;
      const long p = std::strtol(s, &end, 10);
      if (end != s && *end == '\0' && p >= 0 && p <= 1024) v = (int)p;
    }
    cached.store(v, std::memory_order_relaxed);
  }
  return (unsigned)v;
}

template <class CH>
static const void* ktqi_prep_multi_fn(int planes) {
  switch (planes) {
    case 1: return (const void*)ktqi_nt_prep_multi_kernel<1, CH>;
    case 2: return (const void*)ktqi_nt_prep_multi_kernel<2, CH>;
    case 3: return (const void*)ktqi_nt_prep_multi_kernel<3, CH>;
    case 4: return (const void*)ktqi_nt_prep_multi_kernel<4, CH>;
    case 5: return (const void*)ktqi_nt_prep_multi_kernel<5, CH>;
    case 6: return (const void*)ktqi_nt_prep_multi_kernel<6, CH>;
    default: return nullptr;
  }
}

extern "C" int ktqi_launch_nt_prep(const KtqiPrepArgs* a, void* stream) {
  if (!a || a->M < 1 || a->K < 128 || (a->K % 128) != 0 || a->planes < 1 || a->planes > 6) return RAD_E_SHAPE;
  const long long tasks = (long long)a->M * (a->K / 128);
  if (tasks <= 0 || tasks > 0x3FFFFFFFLL) return RAD_E_SHAPE;
  const bool use_chain = a->chain != 0 && a->M <= KTQI_CHAIN_MAX_M;
  const void* fn = use_chain ? ktqi_prep_multi_fn<r4dchain>(a->planes) : ktqi_prep_multi_fn<R4dUnchained>(a->planes);
  if (!fn) return RAD_E_SHAPE;
  unsigned nb = (unsigned)((tasks + 7) / 8);
  if (use_chain) {
    const unsigned cap = ktqi_prep_chain_blocks();
    if (cap > 0 && nb > cap) nb = cap;
  }
  nb = ktqi_cliff_rows(nb, 1u, 8u);
  KtqiPrepArgs arg = *a;
  void* args[] = {&arg};
  return hipLaunchKernel(fn, dim3(nb), dim3(256), args, 0, (hipStream_t)stream) == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}
#endif

// ============================================================================= T2: the two-pass prefill form
// T2_MT = 2, T2_NPW = 4 (BM = 64, BN = 256, 4 epilogue slots = 32 KiB LDS): halves acc (128 -> 64 VGPRs)
// and af (16 -> 8 VGPRs) to keep gfx1201 peak VGPRs well below 240 with 0 spills and 3 WGs/WGP (96 KiB <= 128 KiB).
#ifndef KTQR4D_T2
#define KTQR4D_T2 1
#endif
#define T2_MT 2
#define T2_NPW 4
#define T2_WM 2
#define T2_WN 4
#define T2_KC 2
#define T2_GROUP 8
#define T2_BM (16 * T2_MT * T2_WM)
#define T2_BN (16 * T2_NPW * T2_WN)
#define T2_CHUNK_BYTES KTQR4D_T2_CHUNK_BYTES   // the decoded weight's scratch: a column chunk of at most this
#if KTQR4D_NCLS == 2 && !KTQR4D_GD4
// p.raw: the decoded chunk; p.n_expert (unused by the dense op): the chunk's first column; p.top_k: its columns.
template <class R>
__global__ void __launch_bounds__(256) ktqi_wdec_kernel(KtqiGemm q) {
  const Ktqr4dDenseGemm& p = q.g;
  const Planes w = planes_of(p, 0);
  constexpr int NW = R::NW;
  const int WORDS = R::words(q.m);
  const int lane = (int)threadIdx.x % WAVE32;
  const int n0 = p.n_expert, ntc = p.top_k / 16, ntiles = w.rows / 16;
  const size_t tile = (size_t)blockIdx.x * 8 + threadIdx.x / WAVE32;
  if (tile >= (size_t)ntc * (w.cols / 16)) return;
  const size_t ks = tile / ntc, nt = tile % ntc;
  const R plan(lane, q.m);
  const gu8 tb = (gu8)(const unsigned char*)w.codes + (ks * ntiles + n0 / 16 + nt) * WORDS * 4;
  unsigned wd[2][NW];
#pragma unroll
  for (int r = 0; r < 2; r++)
#pragma unroll
    for (int x = 0; x < NW; x++) {
      if constexpr (R::JOIN) {
        if (r == 0 && x == 1) { wd[0][1] = 0u; continue; }
      }
      if constexpr (R::JOIN3) {
        if (r == 0 && x == 2) { wd[0][2] = 0u; continue; }
      }
      wd[r][x] = *(gu32)(tb + 4u * (unsigned)plan.woff[r][x]);
    }
  ((v8h*)p.raw)[tile * WAVE32 + lane] = plan.decode(wd);
}

#ifdef KTQI_NT_SHARED_IMPL
template <int CB>   // as ktqi_nt_prep_kernel: one instance in the shared TU
__global__ void __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(6, 6)))
ktqi_gemm_t2_kernel(KtqiGemm q) {
  const Ktqr4dDenseGemm& p = q.g;
  extern __shared__ float lds[];
  const Planes w = planes_of(p, 0);
  constexpr int MT = T2_MT, NPW = T2_NPW, WN = T2_WN, KC = T2_KC, BM = T2_BM, BN = T2_BN, NTH = 256;
  constexpr int RT = BM / 16, ASLAB = RT * KC * WAVE32 * 8;   // halfs, [RT][KC][32] v8h
  constexpr int NLA = BM * KC * 2 / NTH;
  static_assert(BM * KC * 2 % NTH == 0, "every thread loads the same number of activation chunks");
  const int tid = (int)threadIdx.x, lane = tid % WAVE32;
  const int wave = __builtin_amdgcn_readfirstlane(tid / WAVE32);
  const int wm = wave / WN, wn = wave % WN;
  const int M = p.T, n0 = p.n_expert, NC = p.top_k, ntc = NC / 16;
  const int nmb = (M + BM - 1) / BM, nnb = NC / BN, lin = (int)blockIdx.x;
  const int per = T2_GROUP * nnb, first = lin / per * T2_GROUP, r0 = lin % per;
  const int gm = min(nmb - first, T2_GROUP);
  const int mb = first + r0 % gm, nb = r0 / gm;
  const int m0 = mb * BM, ntile0 = nb * (BN / 16), ksteps = w.cols / 16;
  const int width = w.rows;
  const int col0 = n0 + nb * BN;                       // this workgroup's first output column
  const int mat_a = (w.suh1 != w.suh && col0 >= width / 2) ? 1 : 0;
  const _Float16* const xrow = (const _Float16*)p.xr + (size_t)mat_a * w.cols;
  const v8h* const wdec = (const v8h*)p.raw;
  _Float16* const abuf = (_Float16*)lds;
  v4u sa[NLA];
  auto load = [&](int c) {
#pragma unroll
    for (int i = 0; i < NLA; i++) {
      const int idx = tid + NTH * i, r = idx / (2 * KC), q = idx % (2 * KC);
      const int gr = m0 + r < M ? m0 + r : M - 1;
      sa[i] = *(const v4u*)(xrow + (size_t)gr * p.xr_pitch + c * KC * 16 + q * 8);
    }
  };
  auto store = [&](int b) {
#pragma unroll
    for (int i = 0; i < NLA; i++) {
      const int idx = tid + NTH * i, r = idx / (2 * KC), q = idx % (2 * KC);
      {
        const int rt = r / 16, n = r % 16, u = q / 2, qh = q % 2;
        _Float16* const t0 = abuf + b * ASLAB + (rt * KC + u) * WAVE32 * 8 + qh * 4;
        *(v2u*)(t0 + n * 8) = (v2u){sa[i][0], sa[i][1]};
        *(v2u*)(t0 + (n + 16) * 8) = (v2u){sa[i][2], sa[i][3]};
      }
    }
  };
  v8h wq[KC][NPW];
  auto wfetch = [&](int ks, v8h (&o)[NPW]) {
#pragma unroll
    for (int j = 0; j < NPW; j++) o[j] = wdec[((size_t)ks * ntc + ntile0 + wn * NPW + j) * WAVE32 + lane];
  };
  v8f acc[MT][NPW];
#pragma unroll
  for (int t = 0; t < MT; t++)
#pragma unroll
    for (int j = 0; j < NPW; j++) acc[t][j] = (v8f)(0.f);
#pragma unroll
  for (int u = 0; u < KC; u++) wfetch(u, wq[u]);
  const int nch = ksteps / KC;
  // chunk c + 2's rows are loaded at the end of iteration c and stored at the end of c + 1: every wait in the loop
  // targets loads a whole iteration old (gfx12's load counter retires in order). tlgemm.hip: 137 vs 125 TFLOPS.
  load(0);
  store(0);
  load(min(1, nch - 1));
  lds_barrier();
  for (int c = 0; c < nch; c++) {
    const v8h* const ab = (const v8h*)(abuf + (c & 1) * ASLAB);
#pragma unroll
    for (int u = 0; u < KC; u++) {
      v8h af[MT];
#pragma unroll
      for (int t = 0; t < MT; t++) af[t] = ab[((wm * MT + t) * KC + u) * WAVE32 + lane];
#pragma unroll
      for (int j = 0; j < NPW; j++)
#pragma unroll
        for (int t = 0; t < MT; t++) acc[t][j] = mma(wq[u][j], af[t], acc[t][j]);
      wfetch(min((c + 1) * KC + u, ksteps - 1), wq[u]);
    }
    __builtin_amdgcn_sched_barrier(0);   // the store stays after the WMMAs (the compiler hoisted it: a full stall)
    store((c + 1) & 1);
    load(min(c + 2, nch - 1));
    lds_barrier();
  }
  // The epilogue: each 128-column block of the workgroup (waves wn 0..1 and 2..3) rotated as nt_pass's, per row group
  const int nl = lane & 15;
#pragma unroll
  for (int t = 0; t < MT; t++) {
    const int row = m0 + 16 * (wm * MT + t) + nl;
    epilogue_block<NPW, 1, false, false, KTQR4D_NT_EPIC>(p, w, acc[t], wn % 2, 0, lane, col0 / 128 + wn / 2, row, row < M, true,
                                                lds + (wm * 2 + wn / 2) * 2048, nullptr, q.r16);
  }
}
#endif
template <class R>
static const void* wdec_fn() { return (const void*)ktqi_wdec_kernel<R>; }
#endif

#include "ktqi_slot_table.h"

#define KTQI_KCTR_SLOTS 256
#define KTQI_KCTR_N 4096
#ifdef KTQI_NT_SHARED_IMPL
static __device__ unsigned ktqi_kctr[KTQI_KCTR_SLOTS * KTQI_KCTR_N];
static KtqiSlotTable<KTQI_KCTR_SLOTS, 2048, 1024> g_kctr_tab;
extern "C" unsigned* ktqi_kctr_for_shared(void* stream, const void* key) {
  int dev = 0;
  if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 64) return nullptr;
  return g_kctr_tab.lookup_or_alloc(dev, stream, key, KTQI_KCTR_N, []() -> unsigned* {
    void* base = nullptr;
    if (hipGetSymbolAddress(&base, HIP_SYMBOL(ktqi_kctr)) != hipSuccess || !base) return nullptr;
    return (unsigned*)base;
  });
}

extern "C" void ktqi_nt_freed(const void* base, int64_t bytes) {
  g_kctr_tab.freed(base, bytes);
}

extern "C" int ktqi_nt_prep_go(const Ktqr4dDenseGemm* p, unsigned blocks, int chain, void* stream) {
  Ktqr4dDenseGemm arg = *p;
  void* args[] = {&arg};
  const void* fn = chain ? (const void*)ktqi_nt_prep_kernel<KTQI_DEV_CB_MAD, r4dchain>
                         : (const void*)ktqi_nt_prep_kernel<KTQI_DEV_CB_MAD, R4dUnchained>;
  return hipLaunchKernel(fn, dim3(blocks), dim3(256), args, 0,
                         (hipStream_t)stream) == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

extern "C" int ktqi_t2_gemm_go(const KtqiGemm* q, unsigned grid, void* stream) {
  KtqiGemm arg = *q;
  void* qargs[] = {&arg};
  return hipLaunchKernel((const void*)ktqi_gemm_t2_kernel<KTQI_DEV_CB_MAD>, dim3(grid), dim3(256), qargs, (size_t)32768,
                         (hipStream_t)stream) == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}
#else
extern "C" unsigned* ktqi_kctr_for_shared(void* stream, const void* key);
extern "C" int ktqi_nt_prep_go(const Ktqr4dDenseGemm* p, unsigned blocks, int chain, void* stream);
extern "C" int ktqi_t2_gemm_go(const KtqiGemm* q, unsigned grid, void* stream);
#endif
static inline unsigned* ktqi_kctr_for(void* stream, const void* key) {
  return ktqi_kctr_for_shared(stream, key);
}

#ifndef KTQI_NT_ALL_NPW
#define KTQI_NT_ALL_NPW 0
#endif

template <class R, class CH, bool PL>
static const void* nt_fn_pl(int npw, int mt, bool ks, bool dot, bool pre) {
  if (mt == KTQR4D_NT_MT && KTQR4D_NT_MT != 1) {
    if (npw != 2 || dot) return nullptr;
    if (ks)   // the staged-slab form split across workgroups (KTQI_KS_MAX_ROWS rows, one row group a workgroup)
      return KTQR4D_NT_RG == 1 ? (const void*)ktqi_gemm_nt_kernel<R, 2, KTQR4D_NT_MT, true, 1, true, false, CH, PL> : nullptr;
    return (const void*)ktqi_gemm_nt_kernel<R, 2, KTQR4D_NT_MT, true, KTQR4D_NT_RG, false, false, CH, PL>;
  }
  if ((mt == 2 || mt == 3) && KTQR4D_NT_MT == 4) {   // the slab form's fewer tiles at <= 48 rows (nt_slab_mt)
    if (npw != 2 || dot) return nullptr;
    if (mt == 2)
      return ks ? (const void*)ktqi_gemm_nt_kernel<R, 2, 2, true, 1, true, false, CH, PL>
                : (const void*)ktqi_gemm_nt_kernel<R, 2, 2, true, 1, false, false, CH, PL>;
    return ks ? (const void*)ktqi_gemm_nt_kernel<R, 2, 3, true, 1, true, false, CH, PL>
              : (const void*)ktqi_gemm_nt_kernel<R, 2, 3, true, 1, false, false, CH, PL>;
  }
  if (mt != 1) return nullptr;
  if (pre) {   // the decode form over the rows rotated once (the shipped arm's NPW only)
    if (npw != 2) return nullptr;
    if (dot)
      return ks ? (const void*)ktqi_gemm_nt_kernel<R, 2, 1, true, 1, true, true, CH, PL>
                : (const void*)ktqi_gemm_nt_kernel<R, 2, 1, true, 1, false, true, CH, PL>;
    return ks ? (const void*)ktqi_gemm_nt_kernel<R, 2, 1, true, 1, true, false, CH, PL>
              : (const void*)ktqi_gemm_nt_kernel<R, 2, 1, true, 1, false, false, CH, PL>;
  }
  if (dot) {   // the shipped arm's NPW only
    if (npw != 2) return nullptr;
    return ks ? (const void*)ktqi_gemm_nt_kernel<R, 2, 1, false, 1, true, true, CH, PL>
              : (const void*)ktqi_gemm_nt_kernel<R, 2, 1, false, 1, false, true, CH, PL>;
  }
  if (ks) {
    if (npw == 2) return (const void*)ktqi_gemm_nt_kernel<R, 2, 1, false, 1, true, false, CH, PL>;
#if KTQI_NT_ALL_NPW
    if (npw == 1) return (const void*)ktqi_gemm_nt_kernel<R, 1, 1, false, 1, true, false, CH, PL>;
    if (npw == 4) return (const void*)ktqi_gemm_nt_kernel<R, 4, 1, false, 1, true, false, CH, PL>;
#endif
    return nullptr;
  }
  if (npw == 2) return (const void*)ktqi_gemm_nt_kernel<R, 2, 1, false, 1, false, false, CH, PL>;
#if KTQI_NT_ALL_NPW
  if (npw == 1) return (const void*)ktqi_gemm_nt_kernel<R, 1, 1, false, 1, false, false, CH, PL>;
  if (npw == 4) return (const void*)ktqi_gemm_nt_kernel<R, 4, 1, false, 1, false, false, CH, PL>;
#endif
  return nullptr;
}

template <class R, class CH>
static const void* nt_fn_ch(int npw, int mt, bool ks, bool dot, bool pre, bool pl) {
  if constexpr (R::FRAC) {
    if (pl) return nt_fn_pl<R, CH, true>(npw, mt, ks, dot, pre);
  }
  return nt_fn_pl<R, CH, false>(npw, mt, ks, dot, pre);
}

template <class R, class CH>
static const void* nt_i8_fn_ch(int mt, bool ks, bool xl) {
  if (mt == 2 && xl) return ks ? (const void*)ktqi_gemm_nt_i8_kernel<R, 2, 2, true, true, CH> : (const void*)ktqi_gemm_nt_i8_kernel<R, 2, 2, false, true, CH>;
  if (mt == 2) return ks ? (const void*)ktqi_gemm_nt_i8_kernel<R, 2, 2, true, false, CH> : (const void*)ktqi_gemm_nt_i8_kernel<R, 2, 2, false, false, CH>;
  if (mt == 3) return ks ? (const void*)ktqi_gemm_nt_i8_kernel<R, 2, 3, true, true, CH> : (const void*)ktqi_gemm_nt_i8_kernel<R, 2, 3, false, true, CH>;
  if (mt == 4) return ks ? (const void*)ktqi_gemm_nt_i8_kernel<R, 2, 4, true, true, CH> : (const void*)ktqi_gemm_nt_i8_kernel<R, 2, 4, false, true, CH>;
  return nullptr;
}
template <class R>
static const void* nt_i8_fn(int mt, bool ks, bool xl, bool chain) {
  return chain ? nt_i8_fn_ch<R, r4dchain>(mt, ks, xl) : nt_i8_fn_ch<R, R4dUnchained>(mt, ks, xl);
}

template <class R>
static const void* nt_fn(int npw, int mt, bool ks = false, bool dot = false, bool chain = false, bool pre = false, bool pl = false) {
  return chain ? nt_fn_ch<R, r4dchain>(npw, mt, ks, dot, pre, pl) : nt_fn_ch<R, R4dUnchained>(npw, mt, ks, dot, pre, pl);
}

// Plain (not nontemporal) weight loads for an nt_pass launch: fractional K below 3.5 at any row count; from K3.5 the decode
// form at 9..16 rows (KA 3..4) and the slab form past 32 rows. gfx1201, bench_twopass --cold, the 48 : 16 layer, every load
// plain against NT: fractional K at 16 rows x0.96-0.976 at K3.25-4.5 (gate_up K3.25 / K4.25 168 / 206 us against K3 146,
// K4 172 with NT: 8-13 % over the integer mix), x0.98-0.99 at 64 / 128 rows, x0.96-0.99 at K <= 2.5 at every row count;
// but x1.005-1.02 at K >= 3.5 at 1..8 rows, x1.01-1.03 at K4.25-5.5 at 32 rows and K5.5 at 16, and integer K4 / K5
// x1.01-1.04, so those keep NT. A fractional tile is 2 m bytes (104 B at K3.25): most 128-B lines hold two waves' tiles.
// INT8 VERIFY's loop and the GEMV keep NT.
template <class R>
static bool ktqi_plain_loads(int m, int64_t T) {
  if (!R::FRAC) return false;
  return m < 56 || T > 32 || (m < 80 && T > 8 && T <= 16);
}

// The slab form's tiles a workgroup row at T > 16 rows: as few padded 16-row tiles as the rows allow (a tile's sums run in
// the same order whatever MT is: the same bits). MT 4 at 17..32 rows left tiles 2 and 3 padding, half its WMMAs (gfx1201,
// K2, the 48 : 16 layer at T 17 / 24 / 32 on two tiles x0.736 / 0.745 / 0.764). Past KTQR4D_NT_MT tiles two workgroup
// rows up to KTQI_KS_MAX_ROWS (KS counts KTQI_KS_SLAB_ROWS-row rows), then KTQR4D_NT_MT.
static inline int nt_slab_mt(int64_t T) {
  const int tiles = (int)((T + 15) / 16);
  if (KTQR4D_NT_MT != 4 || T > KTQI_KS_MAX_ROWS) return KTQR4D_NT_MT;
  return tiles <= 4 ? tiles : (tiles + 1) / 2;
}

// The decode form rotates its rows once, by their own dispatch (PREP at MT 1), when GSCR's in-workgroup rotation -- every
// column block's again, N / 128 x T x K rotated values -- reaches this many values; below it the extra launch costs more
// (gfx1201 bench_twopass, K2: attn_k / v (8 blocks) x1.08-1.20 at every T, attn_o / gdn_z (40 / 48 blocks, 0.98M values at
// T 4) x1.03-1.04, attn_qg at T 4 (1.97M; T 3 is 1.47M, below the 1536*1024 = 1.57M cutoff so GSCR stays at T 3), down
// at T 3 (2.09M) x0.96, gate_up x0.92 / 0.84 / 0.72 at T 4 / 8 / 16, the head x0.98 at T 1). The test pin KTQI_PIN_DEC_PREP forces either form.
#ifndef KTQI_DEC_PREP_MIN_WORK
#define KTQI_DEC_PREP_MIN_WORK (1536LL * 1024)
#endif
#ifndef KTQI_DEC_PREP_MIN_WORK_CHAIN
#define KTQI_DEC_PREP_MIN_WORK_CHAIN (768LL * 1024)
#endif

// The dense linear over one weight at rate policy R (any M, MT tiles past 16 rows, T2 from
// KTQR4D_T2_MIN rows when the scratch holds the decoded chunk). The nt / wdec kernels take the KtqiGemm (the rate),
// the prep and T2 GEMM kernels share its block. The test pin KTQI_PIN_T2_OFF forces nt_pass. RAD_OK or a negative RAD_E_*.
template <class R>
static int ktqi_launch_t(const KtqiGemm* qa, int npw, void* stream) {
  const Ktqr4dDenseGemm* a = &qa->g;
  if (npw != 1 && npw != 2 && npw != 4) return RAD_E_SHAPE;
  const int sk = a->sk > 0 && a->sk <= 8 ? a->sk : 1;
  if (sk != 1) return RAD_E_UNSUPPORTED;   // first pass: the split-K 1 form (the fit logic is the tuning arm)
  const int wv = 8 / npw;
  const int K = a->cls[0].cols;
  int64_t smem = 0;   // ktqi_nt_lds_bytes (below, once mt and rg are known) and KS's arrival word
  // MT: one 16-row tile a workgroup at decode, KTQR4D_NT_MT of them past 16 rows (NPW 2, the shipped arm)
  const int mt = a->T > 16 && npw == 2 ? nt_slab_mt(a->T) : 1;   // the slab form past 16 rows
  const int rg = mt > 1 ? KTQR4D_NT_RG : 1;   // KTQR4D_NT_RG builds 1: both arms agree today; a shape that regroups sets it, and mt > 1 selects it then
  const int rows_wg = 16 * mt * rg;
  if (a->T < 1 || (a->T + rows_wg - 1) / rows_wg > 65535) return RAD_E_UNSUPPORTED;
  if (K % 128 || a->y_cols % 128) return RAD_E_SHAPE;
  if (wv * sk * WAVE32 * rg > (int)KTQR4D_NT_LB) return RAD_E_SHAPE;
  if (!a->xr) return RAD_E_INVAL;   // the GSCR region (the row's scratch hook) or external ktqi_nt_prep plane
  if (qa->xr_ext && npw != 2) return RAD_E_SHAPE;
  KtqiGemm q = *qa;
  q.g.sk = sk;
  Ktqr4dDenseGemm& p = q.g;
  void* args[] = {&p};    // the prep and T2 GEMM kernels: the same block
  void* qargs[] = {&q};   // the nt and wdec kernels: the block and the rate
  // KS: the decode form's K split across workgroups (nt.c chose ksn and placed the partial sums)
  // and the staged-slab form at up to KTQI_KS_MAX_ROWS rows (a counter a column block and workgroup row)
  bool ks = (mt == 1 ? a->T <= 16 : a->T <= KTQI_KS_MAX_ROWS && rg == 1) && qa->ksn > 1 && qa->part &&
            (int64_t)(a->y_cols / 128) * ((a->T + rows_wg - 1) / rows_wg) <= KTQI_KCTR_N;
  if (ks && !(q.kctr = ktqi_kctr_for(stream, qa->kctr_key ? qa->kctr_key : a->y))) ks = false;   // no counter block: the unsplit form
  // DOT: one row (the test pin KTQI_PIN_DEC_DOT_OFF: the WMMA form)
  const bool dot = !ktqi_pins[KTQI_PIN_DEC_DOT_OFF] && mt == 1 && a->T == 1 && npw == 2;
  const bool use_chain = qa->chain != 0 && a->T <= KTQI_CHAIN_MAX_M;
  const int64_t pp = ktqi_pins[KTQI_PIN_DEC_PREP];
  const int64_t prep_min = use_chain ? KTQI_DEC_PREP_MIN_WORK_CHAIN : KTQI_DEC_PREP_MIN_WORK;
  const bool pre1 = mt == 1 && npw == 2 &&
                    (qa->xr_ext || pp == 2 || (pp != 1 && (long long)(a->y_cols / 128) * a->T * K >= prep_min));
  // INT8 VERIFY (nt.c sets q.i8): nt_pass_i8 over the rows quantised once (ktqi_nt_prep8_kernel), the grid as nt_pass's
  const bool i8 = qa->i8 && npw == 2 && rg == 1 && mt >= 2 && mt <= 4;
  if (qa->i8x && !i8) return RAD_E_SHAPE;   // a producer's int8 rows: no bf16 rows to fall back on
  // ... its rows through an LDS slab from 3 tiles, and at 2 tiles past KTQI_I8V_XL_ROWS rows (direct loads cost ~7.5 us a
  // valid row of the second tile there: K2.75 gate_up 186 -> 216 us from 28 to 32 rows); the same bits either way
  const bool xl = mt >= 3 || a->T > KTQI_I8V_XL_ROWS;
  const void* fn = i8 ? nt_i8_fn<R>(mt, ks, xl, use_chain)
                      : nt_fn<R>(npw, mt, ks, dot, use_chain, pre1, ktqi_plain_loads<R>(qa->m, a->T));
  if (!fn) return RAD_E_SHAPE;
#if KTQR4D_T2
  // The two-pass form: needs the decoded chunk's scratch past the GSCR region (ktqi_nt_scratch sizes both).
  // T2 picks a workgroup's activation half once per T2_BN columns, so a stacked weight takes it only with its seam on a
  // block boundary (N/2 % 256; every trunk gate_up has it); otherwise nt_pass, whose seam is per 128 columns (at
  // N 256 stacked T2 read the gate half for the up rows)
  if (a->T >= KTQR4D_T2_MIN && a->raw && !ktqi_pins[KTQI_PIN_T2_OFF] && a->y_cols % T2_BN == 0 && K % (16 * T2_KC) == 0 &&
      (!a->cls[0].suh1 || (a->y_cols / 2) % T2_BN == 0)) {
    if (!qa->xr_ext) {
      const int mats = a->cls[0].suh1 ? 2 : 1;
      const long long tasks = (long long)a->T * (K / 128) * mats;
      const unsigned nb = ktqi_cliff_rows((unsigned)((tasks + 7) / 8), 1u, 8u);
      if (ktqi_nt_prep_go(&p, nb, 0, stream) != RAD_OK)
        return RAD_E_DEVICE;
    }
    const void* df = wdec_fn<R>();
    int nc = (int)(T2_CHUNK_BYTES / ((long long)K * 2)) / T2_BN * T2_BN;
    if (nc < T2_BN) nc = T2_BN;
    p.raw = a->raw;
    for (int c0 = 0; c0 < a->y_cols; c0 += nc) {
      const int ncols = min(nc, a->y_cols - c0);
      p.n_expert = c0;
      p.top_k = ncols;
      const size_t tiles = (size_t)(ncols / 16) * (K / 16);
      if (hipLaunchKernel(df, dim3((unsigned)((tiles + 7) / 8)), dim3(256), qargs, 0, (hipStream_t)stream) != hipSuccess)
        return RAD_E_DEVICE;
      const unsigned grid = (unsigned)(((a->T + T2_BM - 1) / T2_BM) * (ncols / T2_BN));
      if (ktqi_t2_gemm_go(&q, grid, stream) != RAD_OK)
        return RAD_E_DEVICE;
    }
    return RAD_OK;
  }
#endif
  smem = ktqi_nt_lds_bytes(mt, rg) + 16;
  const bool own8 = i8 && !q.i8x;   // INT8 VERIFY without a producer's rows (nt.c sets i8x for those: no prep pass)
  if (own8) {   // its rows quantised once into the region (ktqi_dev.h i8x)
    const int64_t rb = KTQI_A8_ROW_BYTES(K);
    q.i8x = (const unsigned char*)a->xr;
    q.i8_ld = (a->cls[0].suh1 ? 2 : 1) * rb;
    q.i8_mx = rb;
    q.i8_so = K;
    q.i8_ms = rb;
  }
  if (!qa->xr_ext && (((mt > 1 || pre1) && !i8) || own8)) {   // the prefill form / pre1 / i8: the rows rotated once, by their own dispatch (stream-ordered before the GEMM)
    const int mats = a->cls[0].suh1 ? 2 : 1;
    const long long tasks = (long long)a->T * (K / 128) * mats;
    const unsigned nb = ktqi_cliff_rows((unsigned)((tasks + 7) / 8), 1u, 8u);
    if ((i8 ? ktqi_nt_prep8_go(&p, nb, use_chain ? 1 : 0, stream) : ktqi_nt_prep_go(&p, nb, use_chain ? 1 : 0, stream)) != RAD_OK)
      return RAD_E_DEVICE;
  }
  dim3 grid((unsigned)(a->y_cols / 128), (unsigned)((a->T + rows_wg - 1) / rows_wg), ks ? (unsigned)qa->ksn : 1u);
  dim3 block((unsigned)(wv * sk * WAVE32 * rg));
  if (hipLaunchKernel(fn, grid, block, qargs, (size_t)smem, (hipStream_t)stream) != hipSuccess)
    return RAD_E_DEVICE;
  return RAD_OK;
}
#endif  // KTQR4D_NCLS == 2 && !KTQR4D_GD4

template <int CB>
static int ktqi_launch_cb_int(const KtqiGemm* a, int npw, void* stream) {
  const int m = a->m;
  if (m < 16 || m > 128 || m % 16) return RAD_E_DTYPE;
  switch (m / 16) {
    case 1: return ktqi_launch_t<RateInt<1, CB>>(a, npw, stream);
    case 2: return ktqi_launch_t<RateInt<2, CB>>(a, npw, stream);
    case 3: return ktqi_launch_t<RateInt<3, CB>>(a, npw, stream);
    case 4: return ktqi_launch_t<RateInt<4, CB>>(a, npw, stream);
    case 5: return ktqi_launch_t<RateInt<5, CB>>(a, npw, stream);
    case 6: return ktqi_launch_t<RateInt<6, CB>>(a, npw, stream);
    case 7: return ktqi_launch_t<RateInt<7, CB>>(a, npw, stream);
    default: return ktqi_launch_t<RateInt<8, CB>>(a, npw, stream);
  }
}

template <int CB>
static int ktqi_launch_cb_frac(const KtqiGemm* a, int npw, void* stream) {
  const int m = a->m;
  if (m < 2 || m > 128 || m % 2 || m % 16 == 0) return RAD_E_DTYPE;
  if (m < 16) return ktqi_launch_t<RateFrac<CB, 1>>(a, npw, stream);
  if (m < 64) return ktqi_launch_t<RateFrac<CB, 0, true>>(a, npw, stream);   // K1.125..K3.875: JOIN (3 loads/tile)
  if (m < 86) return ktqi_launch_t<RateFrac<CB, 0, false>>(a, npw, stream);  // K4.125..K5.25: 4 loads/tile
  return ktqi_launch_t<RateFrac<CB, 2, true>>(a, npw, stream);               // K5.375..K7.875: JOIN3 (5 loads/tile)
}
