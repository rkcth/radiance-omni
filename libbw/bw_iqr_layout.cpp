/* bw_iqr_layout.cpp -- Host weight layout / relayout / unrelayout hooks for libbw (sm_120).
 *
 * Pure host C++ (no CUDA headers) so both libbw.so and bw_schema_probe.so compile cleanly on
 * CPU-only and CUDA hosts.
 *
 * Implements canonical-plane <-> device-buffer layout hooks for:
 *   1. IQR (V1/V2/V3/V4 TrellisMad u2..u7, Trellis, Table, Zero, Grid, Signed) for `gemm_nt_q`
 *   2. Symmetric INT8 block-scaled (`i8a8`, `i8a8h` group=128, and `IQ8R` group=256) for `gemm_nt_q`
 *   3. Asymmetric 2-bit DFlash2 draft head (`w2a8`, u2 + f16 scale + u8/u4 zero) for `gemm_nt_q`
 *   4. Symmetric 8-bit (`w8a8`, i8 + f16 scale group=128) for `gemm_nt_q`
 *   5. Symmetric INT8 LM head (`lm_row` codes + bf16 tail scales) for `logits_gemm` & `logit_rerank`
 */
#include "bw_plugin.h"
#include "bw_iqr.h"
#include "rad_encoding.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

using namespace bw_iqr;

namespace {

enum { Q_B = 2, Q_BSCALE = 3, LG_W = 1 };

int64_t pgeti_or(const RadParam* p, int n_p, const char* key, int64_t dflt) {
    const RadParam* f = rad_param_find(p, n_p, key);
    if (!f) return dflt;
    if (f->kind == RAD_P_INT) return f->ival;
    if (f->kind == RAD_P_RANGE) return f->ihi;
    return dflt;
}

const char* pgets(const RadParam* p, int n_p, const char* key) {
    const RadParam* f = rad_param_find(p, n_p, key);
    return (f && f->kind == RAD_P_STR) ? f->sval : nullptr;
}

const char* role_of(const RadEncoding* enc, const int* sel, int i) {
    if (!enc || !sel || sel[i] < 0 || sel[i] >= enc->n_planes) return "";
    return enc->plane[sel[i]].role;
}

bool selects1(const RadEncoding* enc, const int* sel, int n, const char* r0) {
    return n == 1 && std::strncmp(role_of(enc, sel, 0), r0, RAD_ENC_STR) == 0;
}

bool selects2(const RadEncoding* enc, const int* sel, int n, const char* r0, const char* r1) {
    return n == 2 &&
           std::strncmp(role_of(enc, sel, 0), r0, RAD_ENC_STR) == 0 &&
           std::strncmp(role_of(enc, sel, 1), r1, RAD_ENC_STR) == 0;
}

bool dims2(const RadTensor& t, int64_t d0, int64_t d1) {
    return t.rank == 2 && t.shape[0] == d0 && t.shape[1] == d1;
}

const uint8_t* row_ptr(const RadTensor& t, int64_t r) {
    const int64_t rb = rad_enc_row_bytes(t.dtype, t.rank >= 2 ? t.shape[1] : 1);
    return static_cast<const uint8_t*>(t.data) + r * rb;
}

int log2_exact(int64_t v) {
    if (v <= 0 || (v & (v - 1))) return -1;
    int l = 0;
    while ((static_cast<int64_t>(1) << l) < v) ++l;
    return l;
}

int unsigned_bits(uint32_t dt) {
    static const uint32_t kU[] = { RAD_U1, RAD_U2, RAD_U3, RAD_U4, RAD_U5, RAD_U6, RAD_U7, RAD_U8 };
    for (int i = 0; i < 8; ++i)
        if (dt == kU[i]) return i + 1;
    return 0;
}

int signed_bits(uint32_t dt) {
    static const uint32_t kS[] = { RAD_I2, RAD_I3, RAD_I4, RAD_I5, RAD_I6, RAD_I7 };
    for (int i = 0; i < 6; ++i)
        if (dt == kS[i]) return i + 2;
    return 0;
}

void lfill(RadLayout* out, const char* tag, uint32_t dt, int64_t d0, int64_t d1,
           int64_t bytes, int64_t align = 256) {
    std::memset(out, 0, sizeof(*out));
    out->tag      = tag;
    out->dtype    = dt;
    out->rank     = 2;
    out->shape[0] = d0;
    out->shape[1] = d1;
    out->align    = align;
    out->bytes    = bytes;
}

template <typename Fn>
void par_for(int64_t total, int64_t chunk, Fn fn) {
    if (total <= 0) return;
    const int64_t hw = static_cast<int64_t>(std::max(1u, std::thread::hardware_concurrency()));
    const int64_t nthr = std::min(hw, std::max<int64_t>(1, (total + chunk - 1) / chunk));
    if (nthr <= 1) {
        fn(0, total);
        return;
    }
    std::vector<std::thread> ts;
    ts.reserve(static_cast<size_t>(nthr));
    for (int64_t t = 0; t < nthr; ++t) {
        const int64_t lo = t * total / nthr;
        const int64_t hi = (t + 1) * total / nthr;
        if (lo < hi) ts.emplace_back(fn, lo, hi);
    }
    for (auto& th : ts) th.join();
}

/* ================================================================== host bit helpers */

inline uint64_t get_bits(const uint8_t* row, int64_t o, int n) {
    const uint8_t* b = row + (o >> 3);
    const int sh = static_cast<int>(o & 7);
    const int bytes = (sh + n + 7) >> 3;
    uint64_t w = 0;
    for (int i = 0; i < bytes; ++i) w |= static_cast<uint64_t>(b[i]) << (8 * i);
    return (w >> sh) & (n == 64 ? ~0ull : ((1ull << n) - 1ull));
}

inline void put_bits(uint8_t* dst, int64_t o, uint64_t v, int n) {
    uint8_t* b = dst + (o >> 3);
    const int sh = static_cast<int>(o & 7);
    const int bytes = (sh + n + 7) >> 3;
    v <<= sh;
    for (int i = 0; i < bytes; ++i) b[i] |= static_cast<uint8_t>(v >> (8 * i));
}

inline uint32_t peek_bits(const uint8_t* row, int64_t o, int n, const uint8_t* end) {
    const uint8_t* b = row + (o >> 3);
    uint64_t w = 0;
    if (end - b >= 8) std::memcpy(&w, b, 8);
    else if (end > b) std::memcpy(&w, b, static_cast<size_t>(end - b));
    return static_cast<uint32_t>((w >> (o & 7)) & ((1ull << n) - 1ull));
}

struct BitOut {
    uint8_t* p;
    uint64_t acc = 0;
    int      n   = 0;
    explicit BitOut(uint8_t* at) : p(at) {}
    void put(uint64_t v, int w) {
        acc |= v << n;
        n += w;
        if (n >= 32) {
            const uint32_t x = static_cast<uint32_t>(acc);
            std::memcpy(p, &x, 4);
            p += 4;
            acc >>= 32;
            n -= 32;
        }
    }
    void done() {
        for (; n > 0; n -= 8, acc >>= 8) *p++ = static_cast<uint8_t>(acc);
    }
};

/* ================================================================== 1. IQR layout hooks */

bool iqr_scale_form(const RadEncoding* enc, int want_planes, uint32_t* out) {
    const RadEncPlane* sc = rad_enc_plane(enc, "scale");
    const RadEncPlane* s2 = rad_enc_plane(enc, "scale.1");
    if (sc && sc->kind == RAD_PLANE_TILED && sc->block[0] == 1 && sc->block[1] == 0 &&
        sc->dtype == RAD_F32 && !s2) {
        const RadEncPlane* cf = rad_enc_plane(enc, "scale.col");
        if (cf && (cf->kind != RAD_PLANE_TILED || cf->dtype != RAD_F32 || cf->block[0] != 0 ||
                   cf->block[1] != 128))
            return false;
        if (enc->n_planes != want_planes + (cf ? 1 : 0)) return false;
        *out = kRowF32;
        return true;
    }
    if (!sc || sc->kind != RAD_PLANE_TILED || sc->block[0] != 1 || sc->block[1] != 128) return false;
    if (!s2) {
        if (sc->dtype != RAD_BF16 || enc->n_planes != want_planes) return false;
        *out = kBf16;
        return true;
    }
    if (sc->dtype != RAD_F8E4M3 || enc->n_planes != want_planes + 1) return false;
    if (s2->kind != RAD_PLANE_TILED || (s2->dtype != RAD_F32 && s2->dtype != RAD_BF16) ||
        s2->block[1] != 0 || (s2->block[0] != 0 && s2->block[0] != 1))
        return false;
    *out = (s2->block[0] == 0) ? kE4m3Tensor : kE4m3Row;
    return true;
}

bool iqr_classify(const RadEncoding* enc, const char* tr, Form* f, int64_t* entries) {
    *f = Form{};
    *entries = 0;
    if (!enc || std::strncmp(enc->transform, tr, RAD_ENC_STR) != 0) return false;
    const RadEncPlane& cp = enc->plane[0];
    if (std::strncmp(cp.role, "codes", RAD_ENC_STR) != 0) return false;
    if (rad_enc_is(enc, "trellis")) {
        const RadEncPlane* tp = rad_enc_plane(enc, "trellis");
        const RadEncPlane* mp = rad_enc_plane(enc, "trellis.mad");
        const int b = unsigned_bits(cp.dtype);
        uint32_t sc = 0;
        if (!tp || !b || cp.block[0] != 1 || cp.block[1] != 1 ||
            !iqr_scale_form(enc, mp ? 4 : 3, &sc))
            return false;
        if (mp && (mp->kind != RAD_PLANE_TABLE || mp->dtype != RAD_U32 || mp->extent[0] != 2 ||
                   mp->extent[1] != 1))
            return false;
        const int L    = log2_exact(tp->extent[0]);
        const int lrun = log2_exact(tp->block[0]);
        const int lrb  = tp->block[1] > 1 ? log2_exact(tp->block[1]) : 0;
        if (tp->kind != RAD_PLANE_TABLE || tp->dtype != RAD_I8 || tp->extent[1] != 1 || L <= b ||
            L > (mp ? 16 : 14) || lrun < 4 || lrun > 15 || lrb < 0 || lrb > 7 || lrb > lrun)
            return false;
        f->kind  = mp ? kTrellisMad : kTrellis;
        f->bits  = static_cast<uint32_t>(b);
        f->L     = static_cast<uint32_t>(L);
        f->lrun  = static_cast<uint32_t>(lrun);
        f->lrb   = static_cast<uint32_t>(lrb);
        f->scale = sc;
        *entries = tp->extent[0];
        return span(*f) <= 16;
    }
    if (!rad_enc_is(enc, "affine")) return false;
    uint32_t sc = 0;
    if (cp.block[0] != 1) return false;
    if (cp.block[1] > 1) {
        const RadEncPlane* gr = rad_enc_plane(enc, "grid");
        const int b = unsigned_bits(cp.dtype) ? unsigned_bits(cp.dtype)
                    : cp.dtype == RAD_U9 ? 9 : cp.dtype == RAD_U10 ? 10 : cp.dtype == RAD_U11 ? 11
                    : cp.dtype == RAD_U12 ? 12 : 0;
        const int lv = log2_exact(cp.block[1]);
        if (!gr || !b || lv < 1 || lv > 2 || !iqr_scale_form(enc, 3, &sc) || sc != kBf16 ||
            gr->kind != RAD_PLANE_TABLE || gr->dtype != RAD_I8 || gr->extent[1] != cp.block[1] ||
            gr->extent[0] < 1 || gr->extent[0] > (static_cast<int64_t>(1) << b) ||
            (static_cast<int64_t>(1) << b) * cp.block[1] > 16384)
            return false;
        f->kind  = kGrid;
        f->bits  = static_cast<uint32_t>(b);
        f->lv    = static_cast<uint32_t>(lv);
        f->scale = kBf16;
        *entries = gr->extent[0];
        return true;
    }
    if (const int b = signed_bits(cp.dtype)) {
        if (!iqr_scale_form(enc, 2, &sc) || sc != kBf16) return false;
        f->kind = kSigned;
        f->bits = static_cast<uint32_t>(b);
        return true;
    }
    const int b = unsigned_bits(cp.dtype);
    if (!b || b > 8 || (b == 8 && !rad_enc_plane(enc, "zero"))) return false;
    if (const RadEncPlane* zp = rad_enc_plane(enc, "zero")) {
        if (!iqr_scale_form(enc, 3, &sc) || sc != kBf16 || !unsigned_bits(zp->dtype) ||
            zp->block[0] != 1 || zp->block[1] != 128)
            return false;
        f->kind = kZero;
        f->bits = static_cast<uint32_t>(b);
        return true;
    }
    if (const RadEncPlane* tp = rad_enc_plane(enc, "table")) {
        if (!iqr_scale_form(enc, 3, &sc) || sc != kBf16 || tp->kind != RAD_PLANE_TABLE ||
            tp->dtype != RAD_I8 || tp->extent[0] != 1 || tp->extent[1] < 2 ||
            tp->extent[1] > (static_cast<int64_t>(1) << b))
            return false;
        f->kind  = kTable;
        f->bits  = static_cast<uint32_t>(b);
        *entries = tp->extent[1];
        return true;
    }
    return false;
}

struct IqrGeom { int64_t N, K, nkb; };

int iqr_geom(const RadParam* p, int n_p, IqrGeom* g) {
    g->N = pgeti_or(p, n_p, "N", 0);
    g->K = pgeti_or(p, n_p, "K", 0);
    if (g->N <= 0 || g->K <= 0) return RAD_E_SHAPE;
    if (pgeti_or(p, n_p, "group", 128) != 128) return RAD_E_SHAPE;
    if ((g->N % 16) != 0 || (g->K % 128) != 0) return RAD_E_SHAPE;
    g->nkb = g->K / 128;
    return RAD_OK;
}

struct IqrPlanes {
    const RadTensor* codes  = nullptr;
    const RadTensor* aux    = nullptr;
    const RadTensor* scale  = nullptr;
    const RadTensor* scale2 = nullptr;
    const RadTensor* mad    = nullptr;
    const RadTensor* colf   = nullptr;
};

bool iqr_planes_of(const RadEncoding* enc, const int* sel, const RadTensor* pl, int n, IqrPlanes* o) {
    if (!sel || !pl) return false;
    for (int i = 0; i < n; ++i) {
        const char* r = role_of(enc, sel, i);
        if (!std::strncmp(r, "codes", RAD_ENC_STR))            o->codes  = &pl[i];
        else if (!std::strncmp(r, "scale", RAD_ENC_STR))       o->scale  = &pl[i];
        else if (!std::strncmp(r, "scale.1", RAD_ENC_STR))     o->scale2 = &pl[i];
        else if (!std::strncmp(r, "trellis.mad", RAD_ENC_STR)) o->mad    = &pl[i];
        else if (!std::strncmp(r, "scale.col", RAD_ENC_STR))   o->colf   = &pl[i];
        else if (!std::strncmp(r, "zero", RAD_ENC_STR) || !std::strncmp(r, "table", RAD_ENC_STR) ||
                 !std::strncmp(r, "grid", RAD_ENC_STR) || !std::strncmp(r, "trellis", RAD_ENC_STR))
            o->aux = &pl[i];
        else return false;
    }
    return true;
}

int iqr_weight_view(const RadParam* p, int n_p, const RadEncoding* enc, const int* sel,
                    const RadTensor* pl, int n, IqrGeom* g, Form* f, int64_t* entries, IqrPlanes* v) {
    const int rc = iqr_geom(p, n_p, g);
    if (rc != RAD_OK) return rc;
    const char* d = pgets(p, n_p, "dtype");
    const bool rot = d && std::strcmp(d, "i8a8h") == 0;
    if (!iqr_classify(enc, rot ? "fwht128" : "", f, entries) || !built(word(*f))) return RAD_E_DTYPE;
    if (!iqr_planes_of(enc, sel, pl, n, v) || !v->codes || v->scale || v->scale2 || v->colf)
        return RAD_E_SHAPE;
    const bool aux = f->kind != kSigned;
    if (aux != (v->aux != nullptr) || (f->kind == kTrellisMad) != (v->mad != nullptr))
        return RAD_E_SHAPE;
    const int64_t kc = (f->kind == kGrid) ? (g->K >> f->lv) : g->K;
    if (!dims2(*v->codes, g->N, kc)) return RAD_E_SHAPE;
    if (is_trellis(f->kind) && (g->N % (static_cast<int64_t>(1) << f->lrun)) != 0) return RAD_E_SHAPE;
    if (f->kind == kZero && !dims2(*v->aux, g->N, g->nkb)) return RAD_E_SHAPE;
    return RAD_OK;
}

int iqr_scale_view(const RadParam* p, int n_p, const RadEncoding* enc, const int* sel,
                   const RadTensor* pl, int n, IqrGeom* g, Form* f, IqrPlanes* v) {
    const int rc = iqr_geom(p, n_p, g);
    if (rc != RAD_OK) return rc;
    const char* d = pgets(p, n_p, "dtype");
    const bool rot = d && std::strcmp(d, "i8a8h") == 0;
    int64_t entries = 0;
    if (!iqr_classify(enc, rot ? "fwht128" : "", f, &entries) || !built(word(*f))) return RAD_E_DTYPE;
    if (!iqr_planes_of(enc, sel, pl, n, v) || !v->scale || v->codes || v->aux || v->mad)
        return RAD_E_SHAPE;
    if (f->scale == kRowF32) {
        if (v->scale2 || !dims2(*v->scale, g->N, 1)) return RAD_E_SHAPE;
        if (v->colf && !dims2(*v->colf, 1, g->nkb)) return RAD_E_SHAPE;
        if ((rad_enc_plane(enc, "scale.col") != nullptr) != (v->colf != nullptr)) return RAD_E_SHAPE;
        return RAD_OK;
    }
    if ((f->scale != kBf16) != (v->scale2 != nullptr)) return RAD_E_SHAPE;
    if (!dims2(*v->scale, g->N, g->nkb)) return RAD_E_SHAPE;
    if (v->scale2 && (v->scale2->rank != 2 || v->scale2->shape[1] != 1 ||
                      v->scale2->shape[0] != (f->scale == kE4m3Row ? g->N : 1)))
        return RAD_E_SHAPE;
    return RAD_OK;
}

template <typename V>
void walk_iqr_tile(const Form& f, int64_t K, int64_t rt, V visit) {
    const int64_t nkb = K / 128;
    const int64_t ub  = unit_bytes(f) * 8;
    const int B       = static_cast<int>(f.bits);
    for (int64_t kb = 0; kb < nkb; ++kb) {
        const int64_t u0 = (rt * nkb + kb) * ub;
        for (int lane = 0; lane < 32; ++lane) {
            const int64_t l0 = u0 + static_cast<int64_t>(lane) * lane_bits(f);
            const int64_t k0 = kb * 128 + 4 * lane;
            if (is_trellis(f.kind)) {
                for (int e = 0; e < 4; ++e)
                    for (int q = 0; q < 16; ++q)
                        visit(rt * 16 + 15 - q, k0 + e, l0 + (e * 16 + q) * B);
                continue;
            }
            const int per = (f.kind == kGrid) ? (4 >> f.lv) : 4;
            for (int r = 0; r < 16; ++r)
                for (int e = 0; e < per; ++e)
                    visit(rt * 16 + r, (f.kind == kGrid) ? ((k0 >> f.lv) + e) : (k0 + e),
                          l0 + (r * per + e) * B);
        }
    }
}

uint16_t iqr_own_scale(const Form& f, const IqrPlanes& v, int64_t r, int64_t kb) {
    if (f.scale == kBf16) return reinterpret_cast<const uint16_t*>(row_ptr(*v.scale, r))[kb];
    const uint8_t e = row_ptr(*v.scale, r)[kb];
    const float s2 = rad_load_f32(v.scale2->data, v.scale2->dtype, f.scale == kE4m3Row ? r : 0);
    const float x  = s2 * rad_fp8e4m3_to_f32(e);
    uint32_t u;
    std::memcpy(&u, &x, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

int iqr_scalar_value(const Form& f, const IqrPlanes& v, int64_t entries, uint32_t code) {
    if (f.kind == kSigned) return static_cast<int>(code << (32 - f.bits)) >> (32 - f.bits);
    if (f.kind == kTable)
        return static_cast<int64_t>(code) < entries ? static_cast<const int8_t*>(v.aux->data)[code] : -1000;
    return 0;
}

int iqr_weight_relayout(const Form& f, const IqrGeom& g, int64_t entries, const IqrPlanes& v,
                        uint8_t* d, int64_t bytes) {
    if (!d) return RAD_E_INVAL;
    if (bytes != weight_bytes(f, g.N, g.K) || !v.codes || !v.codes->data) return RAD_E_SHAPE;
    const int64_t cb = codes_bytes(f, g.N, g.K);
    std::memset(d + cb, 0, static_cast<size_t>(bytes - cb));
    std::atomic<int> bad{ RAD_OK };

    const int B     = static_cast<int>(f.bits);
    const bool tr   = is_trellis(f.kind);
    const int per   = (f.kind == kGrid) ? (4 >> f.lv) : 4;
    const int w     = per * B;
    const uint32_t m = (1u << B) - 1u;
    const int64_t rb = rad_dtype_bytes(v.codes->dtype, v.codes->shape[1]);
    const uint8_t* c0p = static_cast<const uint8_t*>(v.codes->data);
    const uint8_t* end = c0p + rb * g.N;
    const int64_t ub = unit_bytes(f), lb = lane_bits(f) / 8;

    std::vector<uint8_t> refuse;
    if (f.kind == kSigned || f.kind == kTable || f.kind == kGrid) {
        refuse.assign(static_cast<size_t>(1) << B, 0);
        for (uint32_t c = 0; c <= m; ++c) {
            const int val = (f.kind == kGrid) ? 0 : iqr_scalar_value(f, v, entries, c);
            refuse[c] = (f.kind == kGrid) ? (static_cast<int64_t>(c) >= entries) : (val < -127 || val > 127);
        }
    }
    const int zb = (f.kind == kZero) ? unsigned_bits(v.aux->dtype) : 0;
    const int64_t tiles_per_thr = std::max<int64_t>(1, (static_cast<int64_t>(16) << 20) /
                                                       std::max<int64_t>(1, g.nkb * ub));

    par_for(g.N / 16, tiles_per_thr, [&](int64_t lo, int64_t hi) {
        uint32_t ch[16];
        int zero[16];
        for (int64_t rt = lo; rt < hi; ++rt) {
            const uint8_t* rows = c0p + rt * 16 * rb;
            for (int64_t kb = 0; kb < g.nkb; ++kb) {
                uint8_t* u = d + (rt * g.nkb + kb) * ub;
                if (f.kind == kZero) {
                    for (int r = 0; r < 16; ++r)
                        zero[r] = static_cast<int>(rad_load_bits(row_ptr(*v.aux, rt * 16 + r), zb, kb));
                }
                for (int lane = 0; lane < 32; ++lane) {
                    BitOut o(u + lane * lb);
                    if (tr) {
                        const int64_t k0 = kb * 128 + 4 * lane;
                        for (int r = 0; r < 16; ++r)
                            ch[r] = peek_bits(rows + (15 - r) * rb, k0 * B, 4 * B, end);
                        for (int e = 0; e < 4; ++e) {
                            const int sh = e * B;
                            for (int q = 0; q < 16; ++q)
                                o.put((ch[q] >> sh) & m, B);
                        }
                        o.done();
                        continue;
                    }
                    const int64_t c = (f.kind == kGrid) ? ((kb * 128 + 4 * lane) >> f.lv) : (kb * 128 + 4 * lane);
                    for (int r = 0; r < 16; ++r) ch[r] = peek_bits(rows + r * rb, c * B, w, end);
                    if (!refuse.empty()) {
                        uint32_t any = 0;
                        for (int r = 0; r < 16; ++r)
                            for (int e = 0; e < per; ++e) any |= refuse[(ch[r] >> (e * B)) & m];
                        if (any) bad = RAD_E_FORMAT;
                    } else if (f.kind == kZero) {
                        for (int r = 0; r < 16; ++r)
                            for (int e = 0; e < per; ++e) {
                                const int val = static_cast<int>((ch[r] >> (e * B)) & m) - zero[r];
                                if (val < -127 || val > 127) bad = RAD_E_FORMAT;
                            }
                    }
                    for (int r = 0; r < 16; ++r) o.put(ch[r], w);
                    o.done();
                }
            }
        }
    });
    if (bad != RAD_OK) return bad;

    uint8_t* aux = d + aux_off(f, g.N, g.K);
    if (f.kind == kTable || f.kind == kGrid || is_trellis(f.kind)) {
        const int64_t n = (f.kind == kGrid) ? (entries << f.lv) : entries;
        const int8_t* t = static_cast<const int8_t*>(v.aux->data);
        for (int64_t i = 0; i < n; ++i)
            if (t[i] < -127 && f.kind != kTable) return RAD_E_FORMAT;
        if (f.kind == kTrellisMad) {
            if (!v.mad || !v.mad->data) return RAD_E_SHAPE;
            const uint32_t a = static_cast<const uint32_t*>(v.mad->data)[0];
            const uint32_t b = static_cast<const uint32_t*>(v.mad->data)[1];
            for (int64_t st = 0; st < n; ++st)
                if (trellis_mad_val(static_cast<uint32_t>(st), a, b) != t[st]) return RAD_E_FORMAT;
            std::memcpy(aux, v.mad->data, 8);
        } else {
            std::memcpy(aux, t, static_cast<size_t>(n));
        }
    } else if (f.kind == kZero) {
        for (int64_t r = 0; r < g.N; ++r)
            for (int64_t kb = 0; kb < g.nkb; ++kb)
                aux[tile_major(r, kb, g.nkb)] = static_cast<uint8_t>(rad_load_bits(row_ptr(*v.aux, r), zb, kb));
    }
    return RAD_OK;
}

int iqr_weight_unrelayout(const Form& f, const IqrGeom& g, int64_t entries, const IqrPlanes& v,
                          const uint8_t* s, int64_t bytes) {
    if (!s) return RAD_E_INVAL;
    if (bytes != weight_bytes(f, g.N, g.K) || !v.codes || !v.codes->data) return RAD_E_SHAPE;
    const int B = static_cast<int>(f.bits);
    const int64_t rb = rad_dtype_bytes(v.codes->dtype, v.codes->shape[1]);
    std::memset(v.codes->data, 0, static_cast<size_t>(rb * g.N));
    const int64_t tiles_per_thr = std::max<int64_t>(1, (static_cast<int64_t>(16) << 20) /
                                                       std::max<int64_t>(1, g.nkb * unit_bytes(f)));
    par_for(g.N / 16, tiles_per_thr, [&](int64_t lo, int64_t hi) {
        for (int64_t rt = lo; rt < hi; ++rt)
            walk_iqr_tile(f, g.K, rt, [&](int64_t r, int64_t c, int64_t bit) {
                put_bits(static_cast<uint8_t*>(v.codes->data) + r * rb, c * B, get_bits(s, bit, B), B);
            });
    });
    const uint8_t* aux = s + aux_off(f, g.N, g.K);
    if (f.kind == kTable || f.kind == kGrid || is_trellis(f.kind)) {
        const int64_t n = (f.kind == kGrid) ? (entries << f.lv) : entries;
        if (f.kind == kTrellisMad) {
            uint32_t ab[2];
            std::memcpy(ab, aux, 8);
            for (int64_t st = 0; st < n; ++st)
                static_cast<int8_t*>(v.aux->data)[st] = trellis_mad_val(static_cast<uint32_t>(st), ab[0], ab[1]);
            if (v.mad && v.mad->data) std::memcpy(v.mad->data, aux, 8);
        } else {
            std::memcpy(v.aux->data, aux, static_cast<size_t>(n));
        }
    } else if (f.kind == kZero) {
        const int zb = unsigned_bits(v.aux->dtype);
        const int64_t zr = rad_dtype_bytes(v.aux->dtype, v.aux->shape[1]);
        std::memset(v.aux->data, 0, static_cast<size_t>(zr * g.N));
        for (int64_t r = 0; r < g.N; ++r)
            for (int64_t kb = 0; kb < g.nkb; ++kb)
                rad_store_bits(static_cast<uint8_t*>(v.aux->data) + r * zr, zb, kb,
                               aux[tile_major(r, kb, g.nkb)]);
    }
    return RAD_OK;
}

int iqr_scale_relayout(const Form& f, const IqrGeom& g, const IqrPlanes& v, uint8_t* d, int64_t bytes) {
    if (!d) return RAD_E_INVAL;
    if (bytes != scale_bytes(f, g.N, g.K) || !v.scale || !v.scale->data ||
        (v.colf && !v.colf->data) || (v.scale2 && !v.scale2->data))
        return RAD_E_SHAPE;
    std::memset(d, 0, static_cast<size_t>(bytes));
    if (f.scale == kRowF32) {
        float* rs = reinterpret_cast<float*>(d);
        float* cf = reinterpret_cast<float*>(d + cf_off(f, g.N, g.K));
        for (int64_t r = 0; r < g.N; ++r) rs[r] = *reinterpret_cast<const float*>(row_ptr(*v.scale, r));
        for (int64_t kb = 0; kb < g.nkb; ++kb)
            cf[kb] = v.colf ? static_cast<const float*>(v.colf->data)[kb] : 1.0f;
        return RAD_OK;
    }
    for (int64_t r = 0; r < g.N; ++r)
        for (int64_t kb = 0; kb < g.nkb; ++kb) {
            const int64_t i = tile_major(r, kb, g.nkb);
            if (f.scale == kBf16)
                reinterpret_cast<uint16_t*>(d)[i] = reinterpret_cast<const uint16_t*>(row_ptr(*v.scale, r))[kb];
            else
                d[i] = row_ptr(*v.scale, r)[kb];
        }
    if (f.scale != kBf16) {
        float* s2 = reinterpret_cast<float*>(d + s2_off(f, g.N, g.K));
        const int64_t n2 = (f.scale == kE4m3Row) ? g.N : 1;
        for (int64_t r = 0; r < n2; ++r) s2[r] = rad_load_f32(v.scale2->data, v.scale2->dtype, r);
    }
    if (f.lrb) {
        uint16_t* bp = reinterpret_cast<uint16_t*>(d + blk_off(f, g.N, g.K));
        const int64_t rb = static_cast<int64_t>(1) << f.lrb;
        for (int64_t b = 0; b < g.N / rb; ++b)
            for (int64_t kb = 0; kb < g.nkb; ++kb) {
                uint16_t m = 0;
                for (int64_t r = b * rb; r < b * rb + rb; ++r) m = std::max(m, iqr_own_scale(f, v, r, kb));
                bp[b * g.nkb + kb] = m;
            }
    }
    return RAD_OK;
}

int iqr_scale_unrelayout(const Form& f, const IqrGeom& g, const IqrPlanes& v, const uint8_t* s,
                         int64_t bytes) {
    if (!s) return RAD_E_INVAL;
    if (bytes != scale_bytes(f, g.N, g.K) || !v.scale || !v.scale->data ||
        (v.colf && !v.colf->data) || (v.scale2 && !v.scale2->data))
        return RAD_E_SHAPE;
    if (f.scale == kRowF32) {
        const float* rs = reinterpret_cast<const float*>(s);
        const float* cf = reinterpret_cast<const float*>(s + cf_off(f, g.N, g.K));
        for (int64_t r = 0; r < g.N; ++r)
            *reinterpret_cast<float*>(static_cast<uint8_t*>(v.scale->data) + r * 4) = rs[r];
        if (v.colf)
            for (int64_t kb = 0; kb < g.nkb; ++kb) static_cast<float*>(v.colf->data)[kb] = cf[kb];
        return RAD_OK;
    }
    for (int64_t r = 0; r < g.N; ++r)
        for (int64_t kb = 0; kb < g.nkb; ++kb) {
            const int64_t i = tile_major(r, kb, g.nkb);
            uint8_t* row = static_cast<uint8_t*>(v.scale->data) + r * rad_dtype_bytes(v.scale->dtype, g.nkb);
            if (f.scale == kBf16) reinterpret_cast<uint16_t*>(row)[kb] = reinterpret_cast<const uint16_t*>(s)[i];
            else row[kb] = s[i];
        }
    if (f.scale != kBf16) {
        const float* s2 = reinterpret_cast<const float*>(s + s2_off(f, g.N, g.K));
        const int64_t n2 = (f.scale == kE4m3Row) ? g.N : 1;
        for (int64_t r = 0; r < n2; ++r) {
            if (v.scale2->dtype == RAD_F32) {
                static_cast<float*>(v.scale2->data)[r] = s2[r];
            } else {
                uint32_t u;
                std::memcpy(&u, &s2[r], 4);
                static_cast<uint16_t*>(v.scale2->data)[r] = static_cast<uint16_t>(u >> 16);
            }
        }
    }
    return RAD_OK;
}

/* ================================================================== 2. INT8 block + IQ8R */

bool enc_is_i8_128(const RadEncoding* enc, const char* tr) {
    if (!enc || !rad_enc_is(enc, "affine") || enc->n_planes != 2) return false;
    if (std::strncmp(enc->transform, tr, RAD_ENC_STR) != 0) return false;
    const RadEncPlane* sc = rad_enc_plane(enc, "scale");
    return std::strncmp(enc->plane[0].role, "codes", RAD_ENC_STR) == 0 &&
           enc->plane[0].dtype == RAD_I8 && enc->plane[0].block[0] == 1 && enc->plane[0].block[1] == 1 &&
           sc && sc->kind == RAD_PLANE_TILED && sc->dtype == RAD_BF16 &&
           sc->block[0] == 1 && sc->block[1] == 128;
}

bool enc_is_iq8r(const RadEncoding* enc) {
    if (!enc || !rad_enc_is(enc, "affine") || enc->n_planes != 3 ||
        std::strncmp(enc->transform, "fwht128", RAD_ENC_STR) != 0)
        return false;
    if (std::strncmp(enc->plane[0].role, "codes", RAD_ENC_STR) != 0 ||
        enc->plane[0].dtype != RAD_I8 || enc->plane[0].block[0] != 1 || enc->plane[0].block[1] != 1)
        return false;
    const RadEncPlane* sc = rad_enc_plane(enc, "scale");
    const RadEncPlane* s2 = rad_enc_plane(enc, "scale.1");
    return sc && sc->kind == RAD_PLANE_TILED && sc->dtype == RAD_U8 &&
           sc->block[0] == 1 && sc->block[1] == 256 &&
           s2 && s2->kind == RAD_PLANE_TILED && s2->dtype == RAD_BF16 &&
           s2->block[0] == 1 && s2->block[1] == 0;
}

int i8_blk_layout(const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,
                  const RadTensor* pl, int n, RadLayout* out, int64_t* oN, int64_t* oK, int64_t* oG) {
    if (!out || !pl) return RAD_E_INVAL;
    if (operand != Q_B && operand != Q_BSCALE) return RAD_E_UNSUPPORTED;
    const int64_t N = pgeti_or(p, n_p, "N", 0);
    const int64_t K = pgeti_or(p, n_p, "K", 0);
    const int64_t G = pgeti_or(p, n_p, "group", 128);
    if (N <= 0 || K <= 0 || (G != 128 && G != 256) || (N % 16) != 0 || (K % G) != 0)
        return RAD_E_SHAPE;
    const char* d = pgets(p, n_p, "dtype");
    const bool rot  = d && std::strcmp(d, "i8a8h") == 0;
    const bool wide = (G == 256);
    if (wide ? !(rot && enc_is_iq8r(enc)) : !enc_is_i8_128(enc, rot ? "fwht128" : ""))
        return RAD_E_DTYPE;
    const int64_t sk = K / G;
    if (oN) *oN = N;
    if (oK) *oK = K;
    if (oG) *oG = G;
    if (operand == Q_BSCALE) {
        if (wide) {
            if (!selects2(enc, sel, n, "scale", "scale.1") ||
                !dims2(pl[0], N, sk) || !dims2(pl[1], N, 1))
                return RAD_E_SHAPE;
        } else {
            if (!selects1(enc, sel, n, "scale") || !dims2(pl[0], N, sk)) return RAD_E_SHAPE;
        }
        lfill(out, wide ? "bw.iq8r.s.row" : "bw.i8.s.row", RAD_BF16, N, sk, N * sk * 2);
        return RAD_OK;
    }
    if (!selects1(enc, sel, n, "codes") || !dims2(pl[0], N, K)) return RAD_E_SHAPE;
    lfill(out, rot ? "bw.i8h.w.row" : "bw.i8.w.row", RAD_I8, N, K, N * K);
    return RAD_OK;
}

/* ================================================================== 3. DFlash2 w2a8 & w8a8 */

bool enc_is_w2a8(const RadEncoding* enc, int64_t group) {
    if (!enc || !rad_enc_is(enc, "affine") || enc->n_planes != 3 || enc->transform[0]) return false;
    const RadEncPlane* sc = rad_enc_plane(enc, "scale");
    const RadEncPlane* zp = rad_enc_plane(enc, "zero");
    return std::strncmp(enc->plane[0].role, "codes", RAD_ENC_STR) == 0 &&
           enc->plane[0].dtype == RAD_U2 && enc->plane[0].block[0] == 1 && enc->plane[0].block[1] == 1 &&
           sc && sc->kind == RAD_PLANE_TILED && sc->dtype == RAD_F16 &&
           sc->block[0] == 1 && sc->block[1] == group &&
           zp && zp->kind == RAD_PLANE_TILED && (zp->dtype == RAD_U8 || zp->dtype == RAD_U4) &&
           zp->block[0] == 1 && zp->block[1] == group;
}

bool enc_is_w8a8(const RadEncoding* enc, int64_t group) {
    if (!enc || !rad_enc_is(enc, "affine") || enc->n_planes != 2 || enc->transform[0]) return false;
    const RadEncPlane* sc = rad_enc_plane(enc, "scale");
    return std::strncmp(enc->plane[0].role, "codes", RAD_ENC_STR) == 0 &&
           enc->plane[0].dtype == RAD_I8 && enc->plane[0].block[0] == 1 && enc->plane[0].block[1] == 1 &&
           sc && sc->kind == RAD_PLANE_TILED && sc->dtype == RAD_F16 &&
           sc->block[0] == 1 && sc->block[1] == group;
}

int w2a8_layout_impl(const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,
                     const RadTensor* pl, int n, RadLayout* out, int64_t* oN, int64_t* oK, int64_t* oG) {
    if (!out || !pl) return RAD_E_INVAL;
    if (operand != Q_B && operand != Q_BSCALE) return RAD_E_UNSUPPORTED;
    const int64_t N = pgeti_or(p, n_p, "N", 0);
    const int64_t K = pgeti_or(p, n_p, "K", 0);
    const int64_t G = pgeti_or(p, n_p, "group", 128);
    if (N <= 0 || K <= 0 || G != 128 || (N % 16) != 0 || (K % 128) != 0) return RAD_E_SHAPE;
    if (!enc_is_w2a8(enc, G)) return RAD_E_DTYPE;
    const int64_t ng = K / G;
    if (oN) *oN = N;
    if (oK) *oK = K;
    if (oG) *oG = G;
    if (operand == Q_BSCALE) {
        if (!selects2(enc, sel, n, "scale", "zero") || !dims2(pl[0], N, ng) || !dims2(pl[1], N, ng))
            return RAD_E_SHAPE;
        /* Per-(row, group): { uint16_t scale_f16; uint16_t zero_u16; } */
        lfill(out, "bw.w2a8.sz.g128", BW_DT_W2_SZ, N, ng, N * ng * 4);
        return RAD_OK;
    }
    if (!selects1(enc, sel, n, "codes") || !dims2(pl[0], N, K)) return RAD_E_SHAPE;
    lfill(out, "bw.w2a8.pack.g128", BW_DT_W2_PACK, N, K, N * (K / 4));
    return RAD_OK;
}

int w8a8_layout_impl(const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,
                     const RadTensor* pl, int n, RadLayout* out, int64_t* oN, int64_t* oK, int64_t* oG) {
    if (!out || !pl) return RAD_E_INVAL;
    if (operand != Q_B && operand != Q_BSCALE) return RAD_E_UNSUPPORTED;
    const int64_t N = pgeti_or(p, n_p, "N", 0);
    const int64_t K = pgeti_or(p, n_p, "K", 0);
    const int64_t G = pgeti_or(p, n_p, "group", 128);
    if (N <= 0 || K <= 0 || G != 128 || (N % 16) != 0 || (K % 128) != 0) return RAD_E_SHAPE;
    if (!enc_is_w8a8(enc, G)) return RAD_E_DTYPE;
    const int64_t ng = K / G;
    if (oN) *oN = N;
    if (oK) *oK = K;
    if (oG) *oG = G;
    if (operand == Q_BSCALE) {
        if (!selects1(enc, sel, n, "scale") || !dims2(pl[0], N, ng)) return RAD_E_SHAPE;
        lfill(out, "bw.w8a8.s.g128", BW_DT_W8_S, N, ng, N * ng * 2);
        return RAD_OK;
    }
    if (!selects1(enc, sel, n, "codes") || !dims2(pl[0], N, K)) return RAD_E_SHAPE;
    lfill(out, "bw.w8a8.pack.g128", BW_DT_W8_PACK, N, K, N * K);
    return RAD_OK;
}

/* ================================================================== 4. INT8 lm_head */

int i8_lm_layout_impl(const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,
                      const RadTensor* pl, int n, RadLayout* out, int64_t* oN, int64_t* oK) {
    if (!out || !pl) return RAD_E_INVAL;
    if (operand != LG_W) return RAD_E_UNSUPPORTED;
    const int64_t N = pgeti_or(p, n_p, "n_vocab", 0);
    const int64_t K = pgeti_or(p, n_p, "n_embd", 0);
    if (N <= 0 || K <= 0 || (K % 128) != 0) return RAD_E_SHAPE;
    if (!enc_is_i8_128(enc, "")) return RAD_E_DTYPE;
    const int64_t sk = K / 128;
    if (!selects2(enc, sel, n, "codes", "scale") || !dims2(pl[0], N, K) || !dims2(pl[1], N, sk))
        return RAD_E_SHAPE;
    const int64_t stride = lm_row_bytes(K);
    lfill(out, "bw.i8lm.r128", BW_DT_I8_LM, N, stride, N * stride, 16);
    if (oN) *oN = N;
    if (oK) *oK = K;
    return RAD_OK;
}

}  /* namespace */

/* ================================================================== C ABI exports */

extern "C" {

int bw_rad_layout_iqr(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                      const int* sel, const RadTensor* pl, int n, RadLayout* out) {
    if (!out) return RAD_E_INVAL;
    IqrGeom g;
    Form f;
    IqrPlanes v;
    if (operand == Q_B) {
        int64_t entries = 0;
        const int rc = iqr_weight_view(p, n_p, enc, sel, pl, n, &g, &f, &entries, &v);
        if (rc != RAD_OK) return rc;
        lfill(out, "bw.iqr.w", BW_DT_IQR_W | word(f), g.N, g.K, weight_bytes(f, g.N, g.K));
        return RAD_OK;
    }
    if (operand == Q_BSCALE) {
        const int rc = iqr_scale_view(p, n_p, enc, sel, pl, n, &g, &f, &v);
        if (rc != RAD_OK) return rc;
        lfill(out, "bw.iqr.s", BW_DT_IQR_S | word(f), g.N, g.nkb, scale_bytes(f, g.N, g.K));
        return RAD_OK;
    }
    return RAD_E_UNSUPPORTED;
}

int bw_rad_relayout_iqr(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                        const int* sel, const RadTensor* pl, int n, void* dst, int64_t dst_bytes) {
    if (!dst) return RAD_E_INVAL;
    IqrGeom g;
    Form f;
    IqrPlanes v;
    if (operand == Q_B) {
        int64_t entries = 0;
        const int rc = iqr_weight_view(p, n_p, enc, sel, pl, n, &g, &f, &entries, &v);
        if (rc != RAD_OK) return rc;
        if (v.aux && !v.aux->data) return RAD_E_SHAPE;
        return iqr_weight_relayout(f, g, entries, v, static_cast<uint8_t*>(dst), dst_bytes);
    }
    if (operand == Q_BSCALE) {
        const int rc = iqr_scale_view(p, n_p, enc, sel, pl, n, &g, &f, &v);
        if (rc != RAD_OK) return rc;
        if ((v.scale2 && !v.scale2->data) || (v.colf && !v.colf->data)) return RAD_E_SHAPE;
        return iqr_scale_relayout(f, g, v, static_cast<uint8_t*>(dst), dst_bytes);
    }
    return RAD_E_UNSUPPORTED;
}

int bw_rad_unrelayout_iqr(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                          const int* sel, const void* src, int64_t src_bytes,
                          const RadTensor* pl, int n) {
    if (!src) return RAD_E_INVAL;
    IqrGeom g;
    Form f;
    IqrPlanes v;
    if (operand == Q_B) {
        int64_t entries = 0;
        const int rc = iqr_weight_view(p, n_p, enc, sel, pl, n, &g, &f, &entries, &v);
        if (rc != RAD_OK) return rc;
        if (v.aux && !v.aux->data) return RAD_E_SHAPE;
        return iqr_weight_unrelayout(f, g, entries, v, static_cast<const uint8_t*>(src), src_bytes);
    }
    if (operand == Q_BSCALE) {
        const int rc = iqr_scale_view(p, n_p, enc, sel, pl, n, &g, &f, &v);
        if (rc != RAD_OK) return rc;
        if ((v.scale2 && !v.scale2->data) || (v.colf && !v.colf->data)) return RAD_E_SHAPE;
        return iqr_scale_unrelayout(f, g, v, static_cast<const uint8_t*>(src), src_bytes);
    }
    return RAD_E_UNSUPPORTED;
}

int bw_rad_layout_i8_block(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                           const int* sel, const RadTensor* pl, int n, RadLayout* out) {
    return i8_blk_layout(p, n_p, operand, enc, sel, pl, n, out, nullptr, nullptr, nullptr);
}

int bw_rad_relayout_i8_block(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                             const int* sel, const RadTensor* pl, int n, void* dst,
                             int64_t dst_bytes) {
    if (!dst) return RAD_E_INVAL;
    RadLayout L{};
    int64_t N = 0, K = 0, G = 0;
    const int rc = i8_blk_layout(p, n_p, operand, enc, sel, pl, n, &L, &N, &K, &G);
    if (rc != RAD_OK) return rc;
    if (dst_bytes != L.bytes || !pl[0].data) return RAD_E_SHAPE;
    if (operand == Q_BSCALE) {
        const int64_t sk = K / G;
        uint16_t* d = static_cast<uint16_t*>(dst);
        if (n == 2) {
            if (!pl[1].data) return RAD_E_SHAPE;
            for (int64_t r = 0; r < N; ++r) {
                const uint8_t* s1 = row_ptr(pl[0], r);
                const float s2    = rad_load_f32(pl[1].data, RAD_BF16, r);
                for (int64_t kb = 0; kb < sk; ++kb)
                    rad_store_f32(d, RAD_BF16, r * sk + kb, static_cast<float>(s1[kb]) * s2);
            }
            return RAD_OK;
        }
        std::memcpy(d, pl[0].data, static_cast<size_t>(N * sk * 2));
        return RAD_OK;
    }
    std::memcpy(dst, pl[0].data, static_cast<size_t>(N * K));
    return RAD_OK;
}

int bw_rad_unrelayout_i8_block(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                               const int* sel, const void* src, int64_t src_bytes,
                               const RadTensor* pl, int n) {
    if (!src) return RAD_E_INVAL;
    RadLayout L{};
    int64_t N = 0, K = 0, G = 0;
    const int rc = i8_blk_layout(p, n_p, operand, enc, sel, pl, n, &L, &N, &K, &G);
    if (rc != RAD_OK) return rc;
    if (src_bytes != L.bytes || !pl[0].data) return RAD_E_SHAPE;
    if (operand == Q_BSCALE) {
        if (n == 2) return RAD_E_UNSUPPORTED;  /* IQ8R product is lossy to split */
        std::memcpy(pl[0].data, src, static_cast<size_t>(L.bytes));
        return RAD_OK;
    }
    std::memcpy(pl[0].data, src, static_cast<size_t>(N * K));
    return RAD_OK;
}

int bw_rad_layout_w2a8(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                       const int* sel, const RadTensor* pl, int n, RadLayout* out) {
    return w2a8_layout_impl(p, n_p, operand, enc, sel, pl, n, out, nullptr, nullptr, nullptr);
}

int bw_rad_relayout_w2a8(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                         const int* sel, const RadTensor* pl, int n, void* dst, int64_t dst_bytes) {
    if (!dst) return RAD_E_INVAL;
    RadLayout L{};
    int64_t N = 0, K = 0, G = 0;
    const int rc = w2a8_layout_impl(p, n_p, operand, enc, sel, pl, n, &L, &N, &K, &G);
    if (rc != RAD_OK) return rc;
    if (dst_bytes != L.bytes || !pl[0].data) return RAD_E_SHAPE;
    const int64_t ng = K / G;
    if (operand == Q_BSCALE) {
        if (!pl[1].data) return RAD_E_SHAPE;
        uint32_t* d = static_cast<uint32_t*>(dst);
        const uint16_t* sc = static_cast<const uint16_t*>(pl[0].data);
        const int64_t zrb = rad_enc_row_bytes(pl[1].dtype, ng);
        const uint8_t* zp = static_cast<const uint8_t*>(pl[1].data);
        for (int64_t r = 0; r < N; ++r) {
            for (int64_t g = 0; g < ng; ++g) {
                const uint32_t s16 = sc[r * ng + g];
                const uint32_t z16 = static_cast<uint32_t>(rad_load_f32(zp + r * zrb, pl[1].dtype, g));
                d[r * ng + g] = s16 | (z16 << 16);
            }
        }
        return RAD_OK;
    }
    /* Pack u2 codes in i8_step_pos order: swap bytes (4..7) and (8..11) within each 16-col step
     * (equivalently swap byte 1 and byte 2 of every 4-byte 16-col u2 chunk!). */
    const uint8_t* s = static_cast<const uint8_t*>(pl[0].data);
    uint8_t* d = static_cast<uint8_t*>(dst);
    const int64_t rb = K / 4;
    par_for(N, 512, [&](int64_t lo, int64_t hi) {
        for (int64_t r = lo; r < hi; ++r) {
            const uint8_t* sr = s + r * rb;
            uint8_t*       dr = d + r * rb;
            for (int64_t b = 0; b < rb; b += 4) {
                dr[b + 0] = sr[b + 0];
                dr[b + 1] = sr[b + 2];
                dr[b + 2] = sr[b + 1];
                dr[b + 3] = sr[b + 3];
            }
        }
    });
    return RAD_OK;
}

int bw_rad_unrelayout_w2a8(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                           const int* sel, const void* src, int64_t src_bytes,
                           const RadTensor* pl, int n) {
    if (!src) return RAD_E_INVAL;
    RadLayout L{};
    int64_t N = 0, K = 0, G = 0;
    const int rc = w2a8_layout_impl(p, n_p, operand, enc, sel, pl, n, &L, &N, &K, &G);
    if (rc != RAD_OK) return rc;
    if (src_bytes != L.bytes || !pl[0].data) return RAD_E_SHAPE;
    const int64_t ng = K / G;
    if (operand == Q_BSCALE) {
        if (!pl[1].data) return RAD_E_SHAPE;
        const uint32_t* s = static_cast<const uint32_t*>(src);
        uint16_t* sc = static_cast<uint16_t*>(pl[0].data);
        const int64_t zrb = rad_enc_row_bytes(pl[1].dtype, ng);
        uint8_t* zp = static_cast<uint8_t*>(pl[1].data);
        std::memset(zp, 0, static_cast<size_t>(N * zrb));
        for (int64_t r = 0; r < N; ++r) {
            for (int64_t g = 0; g < ng; ++g) {
                const uint32_t w = s[r * ng + g];
                sc[r * ng + g] = static_cast<uint16_t>(w & 0xFFFFu);
                rad_store_code(zp + r * zrb, pl[1].dtype, g, static_cast<int>(w >> 16));
            }
        }
        return RAD_OK;
    }
    const uint8_t* s = static_cast<const uint8_t*>(src);
    uint8_t* d = static_cast<uint8_t*>(pl[0].data);
    const int64_t rb = K / 4;
    for (int64_t r = 0; r < N; ++r) {
        const uint8_t* sr = s + r * rb;
        uint8_t*       dr = d + r * rb;
        for (int64_t b = 0; b < rb; b += 4) {
            dr[b + 0] = sr[b + 0];
            dr[b + 1] = sr[b + 2];
            dr[b + 2] = sr[b + 1];
            dr[b + 3] = sr[b + 3];
        }
    }
    return RAD_OK;
}

int bw_rad_layout_w8a8(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                       const int* sel, const RadTensor* pl, int n, RadLayout* out) {
    return w8a8_layout_impl(p, n_p, operand, enc, sel, pl, n, out, nullptr, nullptr, nullptr);
}

int bw_rad_relayout_w8a8(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                         const int* sel, const RadTensor* pl, int n, void* dst, int64_t dst_bytes) {
    if (!dst) return RAD_E_INVAL;
    RadLayout L{};
    int64_t N = 0, K = 0, G = 0;
    const int rc = w8a8_layout_impl(p, n_p, operand, enc, sel, pl, n, &L, &N, &K, &G);
    if (rc != RAD_OK) return rc;
    if (dst_bytes != L.bytes || !pl[0].data) return RAD_E_SHAPE;
    if (operand == Q_BSCALE) {
        std::memcpy(dst, pl[0].data, static_cast<size_t>(L.bytes));
        return RAD_OK;
    }
    /* Reorder i8 codes to i8_step_pos order (swap dwords 1 and 2 of every 16-byte chunk)
     * via memcpy so unaligned host pointers have zero UB. */
    const uint8_t* s = static_cast<const uint8_t*>(pl[0].data);
    uint8_t* d       = static_cast<uint8_t*>(dst);
    par_for(N, 512, [&](int64_t lo, int64_t hi) {
        for (int64_t r = lo; r < hi; ++r) {
            const uint8_t* sr = s + r * K;
            uint8_t*       dr = d + r * K;
            for (int64_t c = 0; c < K; c += 16) {
                std::memcpy(dr + c + 0,  sr + c + 0,  4);
                std::memcpy(dr + c + 4,  sr + c + 8,  4);
                std::memcpy(dr + c + 8,  sr + c + 4,  4);
                std::memcpy(dr + c + 12, sr + c + 12, 4);
            }
        }
    });
    return RAD_OK;
}

int bw_rad_unrelayout_w8a8(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                           const int* sel, const void* src, int64_t src_bytes,
                           const RadTensor* pl, int n) {
    if (!src) return RAD_E_INVAL;
    RadLayout L{};
    int64_t N = 0, K = 0, G = 0;
    const int rc = w8a8_layout_impl(p, n_p, operand, enc, sel, pl, n, &L, &N, &K, &G);
    if (rc != RAD_OK) return rc;
    if (src_bytes != L.bytes || !pl[0].data) return RAD_E_SHAPE;
    if (operand == Q_BSCALE) {
        std::memcpy(pl[0].data, src, static_cast<size_t>(L.bytes));
        return RAD_OK;
    }
    const uint8_t* s = static_cast<const uint8_t*>(src);
    uint8_t* d       = static_cast<uint8_t*>(pl[0].data);
    for (int64_t r = 0; r < N; ++r) {
        const uint8_t* sr = s + r * K;
        uint8_t*       dr = d + r * K;
        for (int64_t c = 0; c < K; c += 16) {
            std::memcpy(dr + c + 0,  sr + c + 0,  4);
            std::memcpy(dr + c + 4,  sr + c + 8,  4);
            std::memcpy(dr + c + 8,  sr + c + 4,  4);
            std::memcpy(dr + c + 12, sr + c + 12, 4);
        }
    }
    return RAD_OK;
}

int bw_rad_layout_i8_logits(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                            const int* sel, const RadTensor* pl, int n, RadLayout* out) {
    return i8_lm_layout_impl(p, n_p, operand, enc, sel, pl, n, out, nullptr, nullptr);
}

int bw_rad_relayout_i8_logits(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                              const int* sel, const RadTensor* pl, int n, void* dst,
                              int64_t dst_bytes) {
    if (!dst) return RAD_E_INVAL;
    RadLayout L{};
    int64_t N = 0, K = 0;
    const int rc = i8_lm_layout_impl(p, n_p, operand, enc, sel, pl, n, &L, &N, &K);
    if (rc != RAD_OK) return rc;
    if (dst_bytes != L.bytes || !pl[0].data || !pl[1].data) return RAD_E_SHAPE;
    const int64_t sk     = K / 128;
    const int64_t stride = lm_row_bytes(K);
    const int64_t used   = K + 2 * sk;
    const uint8_t*  codes = static_cast<const uint8_t*>(pl[0].data);
    const uint16_t* sc    = static_cast<const uint16_t*>(pl[1].data);
    uint8_t* d            = static_cast<uint8_t*>(dst);
    par_for(N, 512, [&](int64_t lo, int64_t hi) {
        for (int64_t r = lo; r < hi; ++r) {
            uint8_t* row = d + r * stride;
            std::memcpy(row, codes + r * K, static_cast<size_t>(K));
            std::memcpy(row + K, sc + r * sk, static_cast<size_t>(2 * sk));
            if (stride > used) std::memset(row + used, 0, static_cast<size_t>(stride - used));
        }
    });
    return RAD_OK;
}

int bw_rad_unrelayout_i8_logits(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                                const int* sel, const void* src, int64_t src_bytes,
                                const RadTensor* pl, int n) {
    if (!src) return RAD_E_INVAL;
    RadLayout L{};
    int64_t N = 0, K = 0;
    const int rc = i8_lm_layout_impl(p, n_p, operand, enc, sel, pl, n, &L, &N, &K);
    if (rc != RAD_OK) return rc;
    if (src_bytes != L.bytes || !pl[0].data || !pl[1].data) return RAD_E_SHAPE;
    const int64_t sk     = K / 128;
    const int64_t stride = lm_row_bytes(K);
    const uint8_t* s = static_cast<const uint8_t*>(src);
    uint8_t*  codes  = static_cast<uint8_t*>(pl[0].data);
    uint16_t* sc     = static_cast<uint16_t*>(pl[1].data);
    for (int64_t r = 0; r < N; ++r) {
        std::memcpy(codes + r * K, s + r * stride, static_cast<size_t>(K));
        std::memcpy(sc + r * sk, s + r * stride + K, static_cast<size_t>(2 * sk));
    }
    return RAD_OK;
}

#ifdef RAD_OMNI_ONLY
int bw_rad_layout_i8_logits_op0(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                                const int* sel, const RadTensor* pl, int n, RadLayout* out) {
    return bw_rad_layout_i8_logits(p, n_p, operand == 0 ? 1 : -1, enc, sel, pl, n, out);
}

int bw_rad_relayout_i8_logits_op0(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                                  const int* sel, const RadTensor* pl, int n, void* dst,
                                  int64_t dst_bytes) {
    return bw_rad_relayout_i8_logits(p, n_p, operand == 0 ? 1 : -1, enc, sel, pl, n, dst, dst_bytes);
}

int bw_rad_unrelayout_i8_logits_op0(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                                    const int* sel, const void* src, int64_t src_bytes,
                                    const RadTensor* pl, int n) {
    return bw_rad_unrelayout_i8_logits(p, n_p, operand == 0 ? 1 : -1, enc, sel, src, src_bytes, pl, n);
}
#endif

/* ================================================================== 5. MoE per-class layout adapters */

namespace {
struct BwMoeParams {
    RadParam p[32];
    int      n = 0;
    int      operand = 0;
};

int bw_moe_params(const RadParam* p, int n_p, int operand, bool mod4, BwMoeParams* v) {
    if (n_p < 0 || n_p > 32 || (n_p > 0 && !p)) return RAD_E_INVAL;
    const int max_op = mod4 ? 11 : 7;
    if (operand != 2 && operand != 3 && (operand < 6 || operand > max_op))
        return RAD_E_UNSUPPORTED;
    v->n = n_p;
    v->operand = (operand >= 6) ? (2 + (operand & 1)) : operand;
    for (int i = 0; i < n_p; ++i) v->p[i] = p[i];
    if (operand >= 6) {
        static const char* const kN[4] = { "N", "N_1", "N_2", "N_3" };
        static const char* const kK[4] = { "K", "K_1", "K_2", "K_3" };
        const int q = (operand - 4) / 2;  /* 6/7 -> 1, 8/9 -> 2, 10/11 -> 3 */
        const int64_t nq = pgeti_or(p, n_p, mod4 ? kN[q] : "N_odd", -1);
        const int64_t kq = pgeti_or(p, n_p, mod4 ? kK[q] : "K_odd", -1);
        for (int i = 0; i < n_p; ++i) {
            if (!v->p[i].key) continue;
            if (nq > 0 && std::strcmp(v->p[i].key, "N") == 0) v->p[i].ival = nq;
            if (kq > 0 && std::strcmp(v->p[i].key, "K") == 0) v->p[i].ival = kq;
        }
    }
    return RAD_OK;
}

/* Validate MoE IQR-V4 constraints: TrellisMad + kRowF32 + lrb==0 + lrun>=4, and
 * (N_class / parts) % (1 << lrun) == 0 so run boundaries never straddle fused gate/up halves. */
int bw_moe_iqr_check(const RadParam* p, int n_p, const RadEncoding* enc) {
    const char* d = pgets(p, n_p, "dtype");
    if (!d || std::strcmp(d, "i8a8h") != 0) return RAD_E_DTYPE;
    Form f{};
    int64_t entries = 0;
    if (!iqr_classify(enc, "fwht128", &f, &entries) || !built(word(f))) return RAD_E_DTYPE;
    if (f.kind != kTrellisMad || f.scale != kRowF32 || f.lrb != 0 || f.lrun < 4)
        return RAD_E_DTYPE;
    const int64_t N     = pgeti_or(p, n_p, "N", 0);
    const int64_t parts = pgeti_or(p, n_p, "parts", 1);
    if (parts <= 0 || N <= 0 || (N % (16 * parts)) != 0 ||
        ((N / parts) % (static_cast<int64_t>(1) << f.lrun)) != 0)
        return RAD_E_SHAPE;
    return RAD_OK;
}

/* MoE INT8/IQ8R layout:
 *   - For G == 128 (plain i8 / bf16 scales): validate encoding (returning RAD_E_DTYPE on mismatch),
 *     then return RAD_E_UNSUPPORTED so the core keeps `w.identity = true` for zero-copy streaming
 *     on 16 GB Blackwell GPUs!
 *   - For G == 256 (IQ8R 2-plane scale fusion, `scale * scale.1 -> bf16`): fuse scales via RAD_OK;
 *     codes are identity (RAD_E_UNSUPPORTED) unless explicitly requested. Note we allow arbitrary N
 *     (no N % 16 restriction) because `bw_moe_gemm_i8a8_kernel` handles arbitrary N. */
int moe_i8_layout_impl(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                       const int* sel, const RadTensor* pl, int n, RadLayout* out,
                       int64_t* oN, int64_t* oK, int64_t* oG) {
    if (!out || !pl) return RAD_E_INVAL;
    if (operand != Q_B && operand != Q_BSCALE) return RAD_E_UNSUPPORTED;
    const int64_t N = pgeti_or(p, n_p, "N", 0);
    const int64_t K = pgeti_or(p, n_p, "K", 0);
    const int64_t G = pgeti_or(p, n_p, "group", 128);
    if (N <= 0 || K <= 0 || (G != 128 && G != 256) || (K % G) != 0) return RAD_E_SHAPE;
    const char* d = pgets(p, n_p, "dtype");
    const bool rot  = d && std::strcmp(d, "i8a8h") == 0;
    const bool wide = (G == 256);
    if (wide ? !(rot && enc_is_iq8r(enc)) : !enc_is_i8_128(enc, rot ? "fwht128" : ""))
        return RAD_E_DTYPE;
    const int64_t sk = K / G;
    if (oN) *oN = N;
    if (oK) *oK = K;
    if (oG) *oG = G;
    if (!wide) {
        if (operand == Q_BSCALE) {
            if (!selects1(enc, sel, n, "scale") || !dims2(pl[0], N, sk)) return RAD_E_SHAPE;
        } else {
            if (!selects1(enc, sel, n, "codes") || !dims2(pl[0], N, K)) return RAD_E_SHAPE;
        }
        /* Identity layout for G == 128: let the core keep canonical buffers zero-copy! */
        return RAD_E_UNSUPPORTED;
    }
    if (operand == Q_BSCALE) {
        if (!selects2(enc, sel, n, "scale", "scale.1") ||
            !dims2(pl[0], N, sk) || !dims2(pl[1], N, 1))
            return RAD_E_SHAPE;
        lfill(out, "bw.iq8r.s.row", RAD_BF16, N, sk, N * sk * 2);
        return RAD_OK;
    }
    if (!selects1(enc, sel, n, "codes") || !dims2(pl[0], N, K)) return RAD_E_SHAPE;
    /* IQ8R codes are already row-major RAD_I8 — keep identity for zero-copy streaming! */
    return RAD_E_UNSUPPORTED;
}
}  /* namespace */

#define BW_MOE_IQR_LAYOUT_PAIR(stem, mod4)                                                        \
    int bw_rad_layout_##stem(const RadParam* p, int n_p, int operand, const RadEncoding* enc,     \
                             const int* sel, const RadTensor* pl, int n, RadLayout* out) {        \
        BwMoeParams v;                                                                            \
        int rc = bw_moe_params(p, n_p, operand, mod4, &v);                                        \
        if (rc != RAD_OK) return rc;                                                              \
        rc = bw_moe_iqr_check(v.p, v.n, enc);                                                     \
        return rc != RAD_OK ? rc                                                                  \
                            : bw_rad_layout_iqr(v.p, v.n, v.operand, enc, sel, pl, n, out);       \
    }                                                                                             \
    int bw_rad_relayout_##stem(const RadParam* p, int n_p, int operand, const RadEncoding* enc,   \
                               const int* sel, const RadTensor* pl, int n, void* dst,             \
                               int64_t dst_bytes) {                                               \
        if (!dst) return RAD_E_INVAL;                                                             \
        BwMoeParams v;                                                                            \
        int rc = bw_moe_params(p, n_p, operand, mod4, &v);                                        \
        if (rc != RAD_OK) return rc;                                                              \
        rc = bw_moe_iqr_check(v.p, v.n, enc);                                                     \
        return rc != RAD_OK ? rc                                                                  \
                            : bw_rad_relayout_iqr(v.p, v.n, v.operand, enc, sel, pl, n, dst,      \
                                                  dst_bytes);                                     \
    }                                                                                             \
    int bw_rad_unrelayout_##stem(const RadParam* p, int n_p, int operand, const RadEncoding* enc, \
                                 const int* sel, const void* src, int64_t src_bytes,              \
                                 const RadTensor* pl, int n) {                                    \
        BwMoeParams v;                                                                            \
        int rc = bw_moe_params(p, n_p, operand, mod4, &v);                                        \
        if (rc != RAD_OK) return rc;                                                              \
        rc = bw_moe_iqr_check(v.p, v.n, enc);                                                     \
        return rc != RAD_OK ? rc                                                                  \
                            : bw_rad_unrelayout_iqr(v.p, v.n, v.operand, enc, sel, src,           \
                                                    src_bytes, pl, n);                            \
    }

#define BW_MOE_I8_LAYOUT_PAIR(stem, mod4)                                                         \
    int bw_rad_layout_##stem(const RadParam* p, int n_p, int operand, const RadEncoding* enc,     \
                             const int* sel, const RadTensor* pl, int n, RadLayout* out) {        \
        BwMoeParams v;                                                                            \
        const int rc = bw_moe_params(p, n_p, operand, mod4, &v);                                  \
        return rc != RAD_OK                                                                       \
                   ? rc                                                                           \
                   : moe_i8_layout_impl(v.p, v.n, v.operand, enc, sel, pl, n, out,                \
                                        nullptr, nullptr, nullptr);                               \
    }                                                                                             \
    int bw_rad_relayout_##stem(const RadParam* p, int n_p, int operand, const RadEncoding* enc,   \
                               const int* sel, const RadTensor* pl, int n, void* dst,             \
                               int64_t dst_bytes) {                                               \
        if (!dst) return RAD_E_INVAL;                                                             \
        BwMoeParams v;                                                                            \
        int rc = bw_moe_params(p, n_p, operand, mod4, &v);                                        \
        if (rc != RAD_OK) return rc;                                                              \
        RadLayout L{};                                                                            \
        int64_t N = 0, K = 0, G = 0;                                                              \
        rc = moe_i8_layout_impl(v.p, v.n, v.operand, enc, sel, pl, n, &L, &N, &K, &G);            \
        if (rc != RAD_OK) return rc;                                                              \
        if (dst_bytes != L.bytes || !pl[0].data || !pl[1].data) return RAD_E_SHAPE;               \
        const int64_t sk = K / G;                                                                 \
        uint16_t* d = static_cast<uint16_t*>(dst);                                                \
        for (int64_t r = 0; r < N; ++r) {                                                         \
            const uint8_t* s1 = row_ptr(pl[0], r);                                                \
            const float s2    = rad_load_f32(pl[1].data, RAD_BF16, r);                            \
            for (int64_t kb = 0; kb < sk; ++kb)                                                   \
                rad_store_f32(d, RAD_BF16, r * sk + kb, static_cast<float>(s1[kb]) * s2);         \
        }                                                                                         \
        return RAD_OK;                                                                            \
    }                                                                                             \
    int bw_rad_unrelayout_##stem(const RadParam* p, int n_p, int operand, const RadEncoding* enc, \
                                 const int* sel, const void* src, int64_t src_bytes,              \
                                 const RadTensor* pl, int n) {                                    \
        BwMoeParams v;                                                                            \
        int rc = bw_moe_params(p, n_p, operand, mod4, &v);                                        \
        if (rc != RAD_OK) return rc;                                                              \
        RadLayout L{};                                                                            \
        rc = moe_i8_layout_impl(v.p, v.n, v.operand, enc, sel, pl, n, &L,                         \
                                nullptr, nullptr, nullptr);                                       \
        if (rc != RAD_OK) return rc;                                                              \
        (void)src; (void)src_bytes;                                                               \
        return RAD_E_UNSUPPORTED;  /* IQ8R product is lossy to split */                           \
    }

BW_MOE_IQR_LAYOUT_PAIR(moe_iqr, false)
BW_MOE_IQR_LAYOUT_PAIR(moe_iqr_mod4, true)
BW_MOE_I8_LAYOUT_PAIR(moe_i8, false)
BW_MOE_I8_LAYOUT_PAIR(moe_i8_mod4, true)
#undef BW_MOE_IQR_LAYOUT_PAIR
#undef BW_MOE_I8_LAYOUT_PAIR

}  /* extern "C" */
