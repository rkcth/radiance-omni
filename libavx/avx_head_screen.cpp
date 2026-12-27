/* avx_head_screen.cpp -- OMNI-ONLY — DO NOT UPSTREAM
 *
 * Hand-written multi-ISA x86 SIMD kernels (scalar / AVX / AVX2 / AVX-512) for Track A1:
 *   - head_screen_pack_3bit_g128
 *   - head_screen_top256_3bit_g128
 *   - logits_gemm_indexed
 */
#include "avx_gemm.h"
#include "avx_planes.h"
#include "rad_planes.h"

#ifdef RAD_OMNI_ONLY
#include "omni_head_screen.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace avx {
inline namespace AVX_SUFFIX {

static inline int64_t hs_i8_lm_row_bytes(int64_t K) {
    const int64_t used = K + 2 * (K / 128);
    return (used + 15) & ~(int64_t)15;
}

static inline bool hs_is_i8_lm(const RadTensor* w, int64_t NV, int64_t K) {
    if (!w || w->dtype != RAD_I8 || (K % 128) != 0) return false;
    return w->rank == 2 && w->shape[0] == NV &&
           (w->shape[1] == K || w->shape[1] == hs_i8_lm_row_bytes(K));
}

static inline int64_t hs_rows_from_x(const RadTensor* x, int64_t K) {
    if (!x || K <= 0) return 0;
    if (x->rank >= 2) {
        if (x->shape[x->rank - 1] != K) return 0;
        int64_t m = 1;
        for (uint32_t i = 0; i + 1 < x->rank; ++i) m *= x->shape[i];
        return m;
    }
    const int64_t n = numel(x);
    return (n % K == 0) ? (n / K) : 0;
}

static inline void hs_decode_i8_lm_row(const uint8_t* rp, int64_t K, float* dst) {
    const int8_t* codes = reinterpret_cast<const int8_t*>(rp);
    const uint8_t* scales = rp + K;
    const int64_t ng = K / 128;
    for (int64_t g = 0; g < ng; ++g) {
        const float sc = rad_bf16_to_f32(rad_hs::load_u16(scales + g * 2));
        const int64_t base = g * 128;
        for (int64_t i = 0; i < 128; ++i) dst[base + i] = (float)codes[base + i] * sc;
    }
}

/* SIMD bit-planar 3-bit Lloyd-Max dot product over one vocab row (unaligned-safe). */
static inline float hs_dot_3bit_g128(const float* x, const uint8_t* row, int64_t K) {
#if AVX_LEVEL >= 3
    const int64_t n_groups = K / rad_hs::kGroupSize;
    const uint8_t* scales = row + rad_hs::code_bytes(K);
    const __m512 c0 = _mm512_set1_ps(rad_hs::kC0);
    const __m512 c1 = _mm512_set1_ps(rad_hs::kC1);
    const __m512 c2 = _mm512_set1_ps(rad_hs::kC2);
    const __m512 c3 = _mm512_set1_ps(rad_hs::kC3);
    const __m512 c4 = _mm512_set1_ps(rad_hs::kC4);
    const __m512 c5 = _mm512_set1_ps(rad_hs::kC5);
    const __m512 c6 = _mm512_set1_ps(rad_hs::kC6);
    const __m512 c7 = _mm512_set1_ps(rad_hs::kC7);
    __m512 total = _mm512_setzero_ps();
    for (int64_t g = 0; g < n_groups; ++g) {
        const float sc = rad_hs::f16_to_f32(rad_hs::load_u16(scales + g * 2));
        if (sc == 0.0f) continue;
        __m512 gacc = _mm512_setzero_ps();
        const float* xg = x + g * 128;
        for (int s = 0; s < 4; ++s) {
            const int64_t boff = (g * 4 + s) * 12;
            const uint32_t b0 = rad_hs::load_u32(row + boff + 0);
            const uint32_t b1 = rad_hs::load_u32(row + boff + 4);
            const uint32_t b2 = rad_hs::load_u32(row + boff + 8);
            for (int h = 0; h < 2; ++h) {
                const __mmask16 m0 = (__mmask16)(b0 >> (h * 16));
                const __mmask16 m1 = (__mmask16)(b1 >> (h * 16));
                const __mmask16 m2 = (__mmask16)(b2 >> (h * 16));
                const __m512 w01 = _mm512_mask_mov_ps(c0, m0, c1);
                const __m512 w23 = _mm512_mask_mov_ps(c2, m0, c3);
                const __m512 w45 = _mm512_mask_mov_ps(c4, m0, c5);
                const __m512 w67 = _mm512_mask_mov_ps(c6, m0, c7);
                const __m512 wlo = _mm512_mask_mov_ps(w01, m1, w23);
                const __m512 whi = _mm512_mask_mov_ps(w45, m1, w67);
                const __m512 wv  = _mm512_mask_mov_ps(wlo, m2, whi);
                const __m512 xv  = _mm512_loadu_ps(xg + s * 32 + h * 16);
                gacc = _mm512_fmadd_ps(xv, wv, gacc);
            }
        }
        total = _mm512_fmadd_ps(gacc, _mm512_set1_ps(sc), total);
    }
    return _mm512_reduce_add_ps(total);
#elif AVX_LEVEL == 2
    const int64_t n_groups = K / rad_hs::kGroupSize;
    const uint8_t* scales = row + rad_hs::code_bytes(K);
    const __m256 c0 = _mm256_set1_ps(rad_hs::kC0);
    const __m256 c1 = _mm256_set1_ps(rad_hs::kC1);
    const __m256 c2 = _mm256_set1_ps(rad_hs::kC2);
    const __m256 c3 = _mm256_set1_ps(rad_hs::kC3);
    const __m256 c4 = _mm256_set1_ps(rad_hs::kC4);
    const __m256 c5 = _mm256_set1_ps(rad_hs::kC5);
    const __m256 c6 = _mm256_set1_ps(rad_hs::kC6);
    const __m256 c7 = _mm256_set1_ps(rad_hs::kC7);
    const __m256i sh = _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24);
    __m256 total = _mm256_setzero_ps();
    for (int64_t g = 0; g < n_groups; ++g) {
        const float sc = rad_hs::f16_to_f32(rad_hs::load_u16(scales + g * 2));
        if (sc == 0.0f) continue;
        __m256 gacc = _mm256_setzero_ps();
        const float* xg = x + g * 128;
        for (int s = 0; s < 4; ++s) {
            const int64_t boff = (g * 4 + s) * 12;
            uint32_t b0 = rad_hs::load_u32(row + boff + 0);
            uint32_t b1 = rad_hs::load_u32(row + boff + 4);
            uint32_t b2 = rad_hs::load_u32(row + boff + 8);
            for (int q = 0; q < 4; ++q) {
                const __m256 m0 = _mm256_castsi256_ps(_mm256_sllv_epi32(_mm256_set1_epi32((int)b0), sh));
                const __m256 m1 = _mm256_castsi256_ps(_mm256_sllv_epi32(_mm256_set1_epi32((int)b1), sh));
                const __m256 m2 = _mm256_castsi256_ps(_mm256_sllv_epi32(_mm256_set1_epi32((int)b2), sh));
                const __m256 w01 = _mm256_blendv_ps(c0, c1, m0);
                const __m256 w23 = _mm256_blendv_ps(c2, c3, m0);
                const __m256 w45 = _mm256_blendv_ps(c4, c5, m0);
                const __m256 w67 = _mm256_blendv_ps(c6, c7, m0);
                const __m256 wlo = _mm256_blendv_ps(w01, w23, m1);
                const __m256 whi = _mm256_blendv_ps(w45, w67, m1);
                const __m256 wv  = _mm256_blendv_ps(wlo, whi, m2);
                const __m256 xv  = _mm256_loadu_ps(xg + s * 32 + q * 8);
                gacc = _mm256_fmadd_ps(xv, wv, gacc);
                b0 >>= 8;
                b1 >>= 8;
                b2 >>= 8;
            }
        }
        total = _mm256_fmadd_ps(gacc, _mm256_set1_ps(sc), total);
    }
    const __m128 lo = _mm256_castps256_ps128(total);
    const __m128 hi = _mm256_extractf128_ps(total, 1);
    __m128 sum = _mm_add_ps(lo, hi);
    sum = _mm_hadd_ps(sum, sum);
    sum = _mm_hadd_ps(sum, sum);
    return _mm_cvtss_f32(sum);
#else
    return rad_hs::dot_row_f32(x, row, K);
#endif
}

}  /* inline namespace AVX_SUFFIX */
}  /* namespace avx */

using namespace avx;

AVX_KERNEL(head_screen_pack_3bit_g128) {
    if (!rad_args_have(a, 2)) return RAD_E_INVAL;
    const RadTensor* w = &a->t[0];
    const RadTensor* packed = &a->t[1];
    const int64_t NV = p_int(a, "n_vocab", 0);
    const int64_t K  = p_int(a, "n_embd", 0);
    if (NV <= 0 || K <= 0 || (K % rad_hs::kGroupSize) != 0) return RAD_E_SHAPE;
    if (packed->dtype != RAD_U8) return RAD_E_DTYPE;
    const int64_t rb = rad_hs::row_bytes(K);
    if (numel(packed) < NV * rb) return RAD_E_SHAPE;

    avxp::ScaledRows sr;
    const bool joined = avxp::is_joined(w);
    const bool i8_lm  = !joined && hs_is_i8_lm(w, NV, K);
    if (joined) {
        if (const int st = avxp::scaled_rows(w, NV, K, &sr); st != RAD_OK) return st;
    } else if (!i8_lm) {
        if (w->dtype != RAD_BF16 && w->dtype != RAD_F16 && w->dtype != RAD_F32)
            return RAD_E_DTYPE;
        if (numel(w) < NV * K) return RAD_E_SHAPE;
        if (laststride(w) != 1) return RAD_E_STRIDE;
    }

    uint8_t* dst = static_cast<uint8_t*>(packed->data);
    const int64_t i8_rb = i8_lm ? hs_i8_lm_row_bytes(K) : 0;
    AVX_PARALLEL_FOR_IF(NV * K >= AVX_PAR_MIN)
    for (int64_t v = 0; v < NV; ++v) {
        float* tmp = scratch_f32((size_t)K);
        if (joined) {
            scaled_row(sr, v, K, tmp);
        } else if (i8_lm) {
            hs_decode_i8_lm_row(static_cast<const uint8_t*>(w->data) + v * i8_rb, K, tmp);
        } else {
            row_to_f32(w->dtype, byte_at(w->data, w->dtype, rowoff(w, v, K)), tmp, K);
        }
        rad_hs::pack_row_f32(tmp, K, dst + v * rb);
    }
    return RAD_OK;
}

AVX_KERNEL(head_screen_top256_3bit_g128) {
    if (!rad_args_have(a, 3)) return RAD_E_INVAL;
    const RadTensor* x = &a->t[0];
    const RadTensor* packed = &a->t[1];
    const RadTensor* cand_idx = &a->t[2];
    const RadTensor* cand_val = (a->n_t > 3 && a->t[3].data) ? &a->t[3] : nullptr;

    const int64_t NV = p_int(a, "n_vocab", 0);
    const int64_t K  = p_int(a, "n_embd", 0);
    const int64_t topk = p_int(a, "k", rad_hs::kDefaultTopK);
    if (NV <= 0 || K <= 0 || (K % rad_hs::kGroupSize) != 0) return RAD_E_SHAPE;
    if (topk <= 0 || topk > rad_hs::kMaxTopK) return RAD_E_SHAPE;
    if (x->dtype != RAD_BF16 && x->dtype != RAD_F16 && x->dtype != RAD_F32) return RAD_E_DTYPE;
    if (packed->dtype != RAD_U8 || cand_idx->dtype != RAD_I32) return RAD_E_DTYPE;
    if (cand_val && cand_val->dtype != RAD_F32) return RAD_E_DTYPE;

    const int64_t M = hs_rows_from_x(x, K);
    const int64_t rb = rad_hs::row_bytes(K);
    if (M <= 0 || numel(packed) < NV * rb) return RAD_E_SHAPE;
    if (numel(cand_idx) < M * topk) return RAD_E_SHAPE;
    if (cand_val && numel(cand_val) < M * topk) return RAD_E_SHAPE;

    const uint8_t* pbase = static_cast<const uint8_t*>(packed->data);
    const int64_t keep = std::min<int64_t>(topk, NV);

    struct Cand { float v; int32_t id; };
    const auto cmp = [](const Cand& a1, const Cand& b1) {
        return rad_hs::better(a1.v, a1.id, b1.v, b1.id);
    };

    for (int64_t m = 0; m < M; ++m) {
        std::vector<float> xv((size_t)K);
        const float* xr = in_row(x, rowoff(x, m, K), K, xv.data());

        std::vector<Cand> all((size_t)NV);
        AVX_PARALLEL_FOR_IF(NV * K >= AVX_PAR_MIN)
        for (int64_t v = 0; v < NV; ++v) {
            all[(size_t)v] = { hs_dot_3bit_g128(xr, pbase + v * rb, K), (int32_t)v };
        }

        if (keep < NV) {
            std::nth_element(all.begin(), all.begin() + (ptrdiff_t)keep, all.end(), cmp);
        }
        std::sort(all.begin(), all.begin() + (ptrdiff_t)keep, cmp);

        const int64_t ib = rowoff(cand_idx, m, topk);
        const int64_t is = laststride(cand_idx);
        const int64_t vb = cand_val ? rowoff(cand_val, m, topk) : 0;
        const int64_t vs = cand_val ? laststride(cand_val) : 1;
        for (int64_t j = 0; j < keep; ++j) {
            st_int_dt(cand_idx->dtype, cand_idx->data, ib + j * is, all[(size_t)j].id);
            if (cand_val) stt(cand_val, vb + j * vs, all[(size_t)j].v);
        }
        for (int64_t j = keep; j < topk; ++j) {
            st_int_dt(cand_idx->dtype, cand_idx->data, ib + j * is, -1);
            if (cand_val) stt(cand_val, vb + j * vs, -INFINITY);
        }
    }
    return RAD_OK;
}

AVX_KERNEL(logits_gemm_indexed) {
    if (!rad_args_have(a, 4)) return RAD_E_INVAL;
    const RadTensor* x = &a->t[0];
    const RadTensor* w = &a->t[1];
    const RadTensor* cand_idx = &a->t[2];
    const RadTensor* logits = &a->t[3];
    const RadTensor* extra_idx = (a->n_t > 4 && a->t[4].data) ? &a->t[4] : nullptr;

    const int64_t NV = p_int(a, "n_vocab", 0);
    const int64_t K  = p_int(a, "n_embd", 0);
    const int64_t topk = p_int(a, "k", rad_hs::kDefaultTopK);
    const int64_t voff = p_int(a, "vocab_off", 0);
    const int64_t n_extra = extra_idx ? p_int(a, "n_extra", 0) : 0;

    if (NV <= 0 || K <= 0 || topk <= 0 || topk > rad_hs::kMaxTopK ||
        n_extra < 0 || n_extra > 1024 || voff < 0)
        return RAD_E_SHAPE;
    if (x->dtype != RAD_BF16 && x->dtype != RAD_F16 && x->dtype != RAD_F32) return RAD_E_DTYPE;
    if (cand_idx->dtype != RAD_I32 || logits->dtype != RAD_F32) return RAD_E_DTYPE;
    if (extra_idx && n_extra > 0 && extra_idx->dtype != RAD_I32) return RAD_E_DTYPE;

    const int64_t M = hs_rows_from_x(x, K);
    if (M <= 0 || numel(cand_idx) < M * topk || numel(logits) < M * NV) return RAD_E_SHAPE;
    if (extra_idx && n_extra > 0 && numel(extra_idx) < M * n_extra) return RAD_E_SHAPE;

    avxp::ScaledRows sr;
    const bool joined = avxp::is_joined(w);
    const bool i8_lm  = !joined && hs_is_i8_lm(w, NV, K);
    if (joined) {
        if (const int st = avxp::scaled_rows(w, NV, K, &sr); st != RAD_OK) return st;
    } else if (!i8_lm) {
        if (w->dtype != RAD_BF16 && w->dtype != RAD_F16 && w->dtype != RAD_F32)
            return RAD_E_DTYPE;
        if (numel(w) < NV * K) return RAD_E_SHAPE;
        if (laststride(w) != 1) return RAD_E_STRIDE;
    }
    const int64_t i8_rb = i8_lm ? hs_i8_lm_row_bytes(K) : 0;

    AVX_PARALLEL_FOR_IF(M * (topk + n_extra) * K >= AVX_PAR_MIN)
    for (int64_t m = 0; m < M; ++m) {
        const int64_t lb = rowoff(logits, m, NV);
        const int64_t ls = laststride(logits);
        for (int64_t v = 0; v < NV; ++v) stt(logits, lb + v * ls, -INFINITY);

        float* xb = scratch_f32((size_t)K);
        float* wb = scratch_f32_b((size_t)K);
        const float* xv = in_row(x, rowoff(x, m, K), K, xb);

        auto rescore_lid = [&](int64_t lid) {
            if (joined) {
                scaled_row(sr, lid, K, wb);
            } else if (i8_lm) {
                hs_decode_i8_lm_row(static_cast<const uint8_t*>(w->data) + lid * i8_rb, K, wb);
            } else {
                row_to_f32(w->dtype, byte_at(w->data, w->dtype, rowoff(w, lid, K)), wb, K);
            }
            stt(logits, lb + lid * ls, dotf(xv, wb, K));
        };

        const int64_t cb = rowoff(cand_idx, m, topk);
        const int64_t cs = laststride(cand_idx);
        for (int64_t j = 0; j < topk; ++j) {
            const int64_t lid = ldi(cand_idx, cb + j * cs);
            if (lid >= 0 && lid < NV) rescore_lid(lid);
        }

        if (extra_idx && n_extra > 0) {
            const int64_t eb = rowoff(extra_idx, m, n_extra);
            const int64_t es = laststride(extra_idx);
            for (int64_t e = 0; e < n_extra; ++e) {
                const int64_t gid = ldi(extra_idx, eb + e * es);
                if (gid < 0) continue;
                const int64_t lid = gid - voff;
                if (lid >= 0 && lid < NV) rescore_lid(lid);
            }
        }
    }
    return RAD_OK;
}
#endif  /* RAD_OMNI_ONLY */
