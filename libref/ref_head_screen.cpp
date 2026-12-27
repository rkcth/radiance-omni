/* ref_head_screen.cpp -- OMNI-ONLY — DO NOT UPSTREAM
 *
 * Reference CPU implementations for Track A1:
 *   - head_screen_pack_3bit_g128   (pack lm_head into 3-bit Lloyd-Max g=128 rows)
 *   - head_screen_top256_3bit_g128 (3-bit screen all vocab rows -> exact Top-K, K <= 256)
 *   - logits_gemm_indexed          (exact full-precision rescore of K candidates + extra_idx)
 */
#include "ref_common.h"
#include "ref_gemm.h"
#include "ref_ops.h"
#include "rad_host_planes.h"

#ifdef RAD_OMNI_ONLY
#include "omni_head_screen.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

using namespace ref;
using namespace rad_host_planes;

namespace {

static inline int64_t i8_lm_row_bytes(int64_t K) {
    const int64_t used = K + 2 * (K / 128);
    return (used + 15) & ~(int64_t)15;
}

static inline bool is_i8_lm_tensor(const RadTensor* w, int64_t NV, int64_t K) {
    if (!w || w->dtype != RAD_I8 || (K % 128) != 0) return false;
    if (w->rank == 2 && w->shape[0] == NV && (w->shape[1] == K || w->shape[1] == i8_lm_row_bytes(K)))
        return true;
    return false;
}

static inline void read_head_row_f32(const RadTensor* w, bool joined, const ScaledRows& sr,
                                     bool i8_lm, int64_t row, int64_t K, float* dst) {
    if (joined) {
        for (int64_t k = 0; k < K; ++k) dst[k] = sr.at(row, k);
        return;
    }
    if (i8_lm) {
        const int64_t rb = i8_lm_row_bytes(K);
        const uint8_t* rp = static_cast<const uint8_t*>(w->data) + row * rb;
        const int8_t* codes = reinterpret_cast<const int8_t*>(rp);
        const uint8_t* scales = rp + K;
        const int64_t ng = K / 128;
        for (int64_t g = 0; g < ng; ++g) {
            const float sc = rad_bf16_to_f32(rad_hs::load_u16(scales + g * 2));
            const int64_t base = g * 128;
            for (int64_t i = 0; i < 128; ++i) dst[base + i] = (float)codes[base + i] * sc;
        }
        return;
    }
    const int64_t wb = rowoff(w, row, K);
    const int64_t ws = laststride(w);
    for (int64_t k = 0; k < K; ++k) dst[k] = ldt(w, wb + k * ws);
}

static inline int64_t rows_from_x(const RadTensor* x, int64_t K) {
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

static inline int64_t packed_total_bytes(const RadTensor* p) {
    if (!p || p->dtype != RAD_U8) return 0;
    return numel(p);
}

}  /* namespace */

/* ------------------------------------------------------------------ head_screen_pack_3bit_g128 */
int ref_head_screen_pack_3bit_g128(const RadArgs* a, RadStream) {
    if (!have(a, 2)) return RAD_E_INVAL;
    const RadTensor* w = &a->t[0];
    const RadTensor* packed = &a->t[1];
    const int64_t NV = p_int(a, "n_vocab", 0);
    const int64_t K  = p_int(a, "n_embd", 0);
    if (NV <= 0 || K <= 0 || (K % rad_hs::kGroupSize) != 0) return RAD_E_SHAPE;
    if (packed->dtype != RAD_U8) return RAD_E_DTYPE;
    const int64_t rb = rad_hs::row_bytes(K);
    if (packed_total_bytes(packed) < NV * rb) return RAD_E_SHAPE;

    ScaledRows sr;
    const bool joined = is_joined(w);
    const bool i8_lm  = !joined && is_i8_lm_tensor(w, NV, K);
    if (joined) {
        RAD_REF_TRY(scaled_rows(w, NV, K, &sr));
    } else if (!i8_lm) {
        if (w->dtype != RAD_BF16 && w->dtype != RAD_F16 && w->dtype != RAD_F32)
            return RAD_E_DTYPE;
        if (numel(w) < NV * K) return RAD_E_SHAPE;
    }

    uint8_t* dst_base = static_cast<uint8_t*>(packed->data);
    REF_PAR_FOR(NV * K)
    for (int64_t v = 0; v < NV; ++v) {
        std::vector<float> tmp((size_t)K);
        read_head_row_f32(w, joined, sr, i8_lm, v, K, tmp.data());
        rad_hs::pack_row_f32(tmp.data(), K, dst_base + v * rb);
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ head_screen_top256_3bit_g128 */
int ref_head_screen_top256_3bit_g128(const RadArgs* a, RadStream) {
    if (!have(a, 3)) return RAD_E_INVAL;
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

    const int64_t M = rows_from_x(x, K);
    const int64_t rb = rad_hs::row_bytes(K);
    if (M <= 0 || packed_total_bytes(packed) < NV * rb) return RAD_E_SHAPE;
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
        const int64_t xb = rowoff(x, m, K);
        const int64_t xs = laststride(x);
        for (int64_t d = 0; d < K; ++d) xv[(size_t)d] = ldt(x, xb + d * xs);

        std::vector<Cand> all((size_t)NV);
        REF_PAR_FOR(NV * K)
        for (int64_t v = 0; v < NV; ++v) {
            all[(size_t)v] = { rad_hs::dot_row_f32(xv.data(), pbase + v * rb, K), (int32_t)v };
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
            st_int(cand_idx->dtype, cand_idx->data, ib + j * is, all[(size_t)j].id);
            if (cand_val) stt(cand_val, vb + j * vs, all[(size_t)j].v);
        }
        for (int64_t j = keep; j < topk; ++j) {
            st_int(cand_idx->dtype, cand_idx->data, ib + j * is, -1);
            if (cand_val) stt(cand_val, vb + j * vs, -INFINITY);
        }
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ logits_gemm_indexed */
int ref_logits_gemm_indexed(const RadArgs* a, RadStream) {
    if (!have(a, 4)) return RAD_E_INVAL;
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

    const int64_t M = rows_from_x(x, K);
    if (M <= 0 || numel(cand_idx) < M * topk || numel(logits) < M * NV) return RAD_E_SHAPE;
    if (extra_idx && n_extra > 0 && numel(extra_idx) < M * n_extra) return RAD_E_SHAPE;

    ScaledRows sr;
    const bool joined = is_joined(w);
    const bool i8_lm  = !joined && is_i8_lm_tensor(w, NV, K);
    if (joined) {
        RAD_REF_TRY(scaled_rows(w, NV, K, &sr));
    } else if (!i8_lm) {
        if (w->dtype != RAD_BF16 && w->dtype != RAD_F16 && w->dtype != RAD_F32)
            return RAD_E_DTYPE;
        if (numel(w) < NV * K) return RAD_E_SHAPE;
    }

    auto dot_exact = [&](const float* xv, int64_t lid) -> float {
        if (joined) {
            double acc = 0.0;
            for (int64_t d = 0; d < K; ++d) acc += (double)xv[d] * (double)sr.at(lid, d);
            return (float)acc;
        }
        if (i8_lm) {
            const int64_t rb = i8_lm_row_bytes(K);
            const uint8_t* rp = static_cast<const uint8_t*>(w->data) + lid * rb;
            const int8_t* codes = reinterpret_cast<const int8_t*>(rp);
            const uint8_t* scales = rp + K;
            double acc = 0.0;
            const int64_t ng = K / 128;
            for (int64_t g = 0; g < ng; ++g) {
                const double sc = (double)rad_bf16_to_f32(rad_hs::load_u16(scales + g * 2));
                const int64_t base = g * 128;
                double gsum = 0.0;
                for (int64_t i = 0; i < 128; ++i)
                    gsum += (double)xv[base + i] * (double)codes[base + i];
                acc += gsum * sc;
            }
            return (float)acc;
        }
        const int64_t wb = rowoff(w, lid, K);
        const int64_t ws = laststride(w);
        double acc = 0.0;
        for (int64_t d = 0; d < K; ++d) acc += (double)xv[d] * (double)ldt(w, wb + d * ws);
        return (float)acc;
    };

    for (int64_t m = 0; m < M; ++m) {
        const int64_t lb = rowoff(logits, m, NV);
        const int64_t ls = laststride(logits);
        for (int64_t v = 0; v < NV; ++v) stt(logits, lb + v * ls, -INFINITY);

        std::vector<float> xv((size_t)K);
        const int64_t xb = rowoff(x, m, K);
        const int64_t xs = laststride(x);
        for (int64_t d = 0; d < K; ++d) xv[(size_t)d] = ldt(x, xb + d * xs);

        const int64_t cb = rowoff(cand_idx, m, topk);
        const int64_t cs = laststride(cand_idx);
        for (int64_t j = 0; j < topk; ++j) {
            const int64_t lid = ld_int(cand_idx->dtype, cand_idx->data, cb + j * cs);
            if (lid < 0 || lid >= NV) continue;
            stt(logits, lb + lid * ls, dot_exact(xv.data(), lid));
        }

        if (extra_idx && n_extra > 0) {
            const int64_t eb = rowoff(extra_idx, m, n_extra);
            const int64_t es = laststride(extra_idx);
            for (int64_t e = 0; e < n_extra; ++e) {
                const int64_t gid = ld_int(extra_idx->dtype, extra_idx->data, eb + e * es);
                if (gid < 0) continue;
                const int64_t lid = gid - voff;
                if (lid < 0 || lid >= NV) continue;
                stt(logits, lb + lid * ls, dot_exact(xv.data(), lid));
            }
        }
    }
    return RAD_OK;
}
#endif  /* RAD_OMNI_ONLY */
