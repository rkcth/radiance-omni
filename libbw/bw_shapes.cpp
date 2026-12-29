/* bw_shapes.cpp -- RadKernelInfo::opd_shape hooks for libbw.
 *
 * Pure host C++ (no CUDA headers). Emits exact operand extents, dtypes, and fill domains matching
 * libref/ref_shapes.cpp so rad-kbench and bw_selftest can size and verify every op cold.
 */
#include "bw_plugin.h"
#include "rad_builder.h"
#include "rad_kv_fp8.h"
#include "rad_sample.h"
#include "rad_spechub.h"

#include <climits>
#include <cstdlib>
#include <cstring>
#include <initializer_list>

namespace {

int64_t gi(const RadParam* p, int n_p, const char* k, int64_t dflt) {
    return static_cast<int64_t>(rad_param_getdim(p, n_p, k, dflt));
}

double gf(const RadParam* p, int n_p, const char* k, double dflt) {
    for (int i = 0; i < n_p; ++i) {
        if (p[i].key && std::strcmp(p[i].key, k) == 0) {
            if (p[i].kind == RAD_P_F64) return p[i].dval;
            if (p[i].kind == RAD_P_INT) return static_cast<double>(p[i].ival);
        }
    }
    return dflt;
}

const char* gs(const RadParam* p, int n_p, const char* k) {
    for (int i = 0; i < n_p; ++i) {
        if (p[i].kind == RAD_P_STR && p[i].key && std::strcmp(p[i].key, k) == 0)
            return p[i].sval;
    }
    return nullptr;
}

uint32_t act_dt(const RadParam* p, int n_p, const char* key = "dtype") {
    const uint32_t dt = rad_param_getdt(p, n_p, key);
    return dt != RAD_DT_INVALID ? dt : static_cast<uint32_t>(RAD_BF16);
}

/* Defensive KV row width helper: independently rejects non-power-of-2 head_dim for i4r/i6r/i6-4r. */
bool bw_is_rot_kv_dt(uint32_t kdt) {
    if (kdt == static_cast<uint32_t>(RAD_I4R) || kdt == static_cast<uint32_t>(RAD_I6R))
        return true;
#ifdef RAD_OMNI_ONLY
    /* OMNI-ONLY — DO NOT UPSTREAM: asymmetric 6-bit K / 4-bit V rotated KV (i6-4r). */
    if (kdt == static_cast<uint32_t>(RAD_I6_4R)) return true;
#endif
    return false;
}

int64_t bw_kv_row_elems(uint32_t kdt, int64_t hd) {
    if (hd <= 0) return 0;
    if (bw_is_rot_kv_dt(kdt)) {
        if (hd != 32 && hd != 64 && hd != 128 && hd != 256 && hd != 512) return 0;
    }
    return rad_kv_row_elems(kdt, hd);
}

constexpr int64_t BW_SAMPLE_CAND = 64;
constexpr int64_t sample_params_words() {
    return static_cast<int64_t>(sizeof(RadSampleParams) / sizeof(uint32_t));
}

struct OpdList {
    RadOpdDesc d[24];
    int n = 0;

    void t(uint32_t dt, std::initializer_list<int64_t> sh,
           uint32_t fill = RAD_FILL_NORMAL, int64_t idx_max = 0,
           int64_t idx_const = -1, uint32_t flags = 0, int64_t fill_chunk = 0) {
        if (n >= 24) return;
        RadOpdDesc& x = d[n++];
        std::memset(&x, 0, sizeof x);
        x.dtype      = dt;
        x.fill       = fill;
        x.fill_chunk = fill_chunk;
        x.idx_max    = idx_max;
        x.idx_const  = idx_const;
        x.flags      = flags;
        for (int64_t v : sh) {
            if (x.rank < RAD_MAX_RANK) x.shape[x.rank++] = v;
        }
    }

    void t_idx(std::initializer_list<int64_t> sh, int64_t idx_max, int64_t idx_const = -1, uint32_t flags = 0) {
        t(RAD_I32, sh, RAD_FILL_INDEX, idx_max, idx_const, flags, 0);
    }

    void sample_params(int64_t M, int64_t hist = 0, int64_t mask_rows = 0) {
        t(RAD_F32, { M, sample_params_words() }, RAD_FILL_SAMPLE_PARAMS, mask_rows, -1, 0, hist);
    }

    void skip() {
        if (n >= 24) return;
        RadOpdDesc& x = d[n++];
        std::memset(&x, 0, sizeof x);
        x.dtype     = RAD_DT_INVALID;
        x.idx_const = -1;
        x.flags     = RAD_OPD_F_ABSENT;
    }

    int finish(int operand, RadOpdDesc* out) const {
        if (!out || operand < 0 || operand >= n) return RAD_E_SHAPE;
        *out = d[operand];
        return RAD_OK;
    }
};

}  /* namespace */

extern "C" {

int bw_shape_rmsnorm(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    OpdList o;
    o.t(D, { M, n });
    o.t(D, { n });
    o.t(D, { M, n });
    return o.finish(operand, out);
}

int bw_shape_rmsnorm_add(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    OpdList o;
    o.t(D, { M, n });
    o.t(D, { M, n });
    o.t(D, { n });
    o.t(D, { M, n });
    o.t(D, { M, n });
    return o.finish(operand, out);
}

int bw_shape_layernorm(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    OpdList o;
    o.t(D, { M, n });
    o.t(D, { n });
    o.t(D, { n });
    o.t(D, { M, n });
    return o.finish(operand, out);
}

static int bw_shape_binary(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    OpdList o;
    o.t(D, { M, n });
    o.t(D, { M, n });
    o.t(D, { M, n });
    return o.finish(operand, out);
}

int bw_shape_add(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    return bw_shape_binary(p, n_p, operand, out);
}

int bw_shape_mul(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    return bw_shape_binary(p, n_p, operand, out);
}

int bw_shape_act_mul(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    return bw_shape_binary(p, n_p, operand, out);
}

int bw_shape_mul_weight(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    OpdList o;
    o.t(D, { M, n });
    if (gi(p, n_p, "scalar", 0)) o.t(D, { 1 });
    else                         o.t(D, { n });
    o.t(D, { M, n });
    return o.finish(operand, out);
}

int bw_shape_scale_rows(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    OpdList o;
    o.t(D, { M, n });
    o.t(D, { M });
    o.t(D, { M, n });
    o.t(D, { M, n });
    return o.finish(operand, out);
}

static int bw_shape_gate_up(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    OpdList o;
    o.t(D, { M, 2 * n });
    o.t(D, { M, n });
    return o.finish(operand, out);
}

int bw_shape_silu_mul(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    return bw_shape_gate_up(p, n_p, operand, out);
}
int bw_shape_swiglu_clamped(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    return bw_shape_gate_up(p, n_p, operand, out);
}
int bw_shape_gelu_mul(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    return bw_shape_gate_up(p, n_p, operand, out);
}

int bw_shape_lerp_sigmoid(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    OpdList o;
    o.t(D, { M, n });
    o.t(D, { M, n });
    o.t(D, { 1 });
    o.t(D, { M, n });
    return o.finish(operand, out);
}

int bw_shape_embed_lookup(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0);
    const int64_t ne = gi(p, n_p, "n_embd", 0);
    const int64_t nv = gi(p, n_p, "n_vocab", 0);
    OpdList o;
    o.t(RAD_I32, { M }, RAD_FILL_INDEX, nv, -1);
    o.t(D, { nv, ne });
    o.t(D, { M, ne });
    return o.finish(operand, out);
}

int bw_shape_gather_rows(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    OpdList o;
    o.t(D, { 4 * M, n });
    o.t(RAD_I32, { M }, RAD_FILL_INDEX, 4 * M, -1);
    o.t(D, { M, n });
    return o.finish(operand, out);
}

int bw_shape_cast(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t from = act_dt(p, n_p, "from");
    const uint32_t to   = act_dt(p, n_p, "to");
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    OpdList o;
    o.t(from, { M, n });
    o.t(to,   { M, n });
    return o.finish(operand, out);
}

int bw_shape_fill(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    OpdList o;
    o.t(D, { M, n });
    return o.finish(operand, out);
}

int bw_shape_rope(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0);
    const int64_t hd = gi(p, n_p, "head_dim", 0);
    const int64_t nh = gi(p, n_p, "n_head", 0);
    const int64_t nkv = gi(p, n_p, "n_head_kv", nh);
    if (M <= 0 || hd <= 0 || nh <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    OpdList o;
    o.t(D, { M, (nh + 2 * nkv) * hd });
    const char* mode = gs(p, n_p, "mode");
    if (!mode) mode = "neox";
    const char* sec = gs(p, n_p, "sections");
    int64_t nc = 0;
    for (const char* q = sec; q && *q; ) {
        char* e = nullptr;
        (void)std::strtoll(q, &e, 10);
        if (e == q) break;
        ++nc;
        q = e;
    }
    const bool multi = nc > 0 && (std::strcmp(mode, "mrope") == 0 ||
                                  std::strcmp(mode, "imrope") == 0 ||
                                  std::strcmp(mode, "axial") == 0);
    if (multi) o.t(RAD_I32, { std::strcmp(mode, "imrope") == 0 ? 3 : nc, M }, RAD_FILL_INDEX, M, -1);
    else       o.t(RAD_I32, { M }, RAD_FILL_INDEX, 0, -1);
    return o.finish(operand, out);
}

static inline bool bw_shape_mul_ok(int64_t a, int64_t b, int64_t* out) {
    if (a <= 0 || b <= 0 || a > INT64_MAX / b) return false;
    *out = a * b;
    return true;
}

int bw_shape_kv_store(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M  = gi(p, n_p, "M", 0);
    const int64_t hd = gi(p, n_p, "head_dim", 0);
    const int64_t nk = gi(p, n_p, "n_head_kv", 0);
    const int64_t bs = gi(p, n_p, "block_size", 16);
    const int64_t rope_dim = gi(p, n_p, "rope_dim", 0);
    if (M <= 0 || hd <= 0 || hd > (INT64_MAX / 4) || nk <= 0 || bs <= 0 || rope_dim < 0)
        return RAD_E_UNSUPPORTED;
    const uint32_t kdt = act_dt(p, n_p, "kv_dtype");
    int64_t row_el = 0;
    if (rope_dim > 0) {
        if (kdt != RAD_I8 || nk != 1) return RAD_E_UNSUPPORTED;
        if ((rope_dim & 1) || rope_dim >= 2 * hd) return RAD_E_UNSUPPORTED;
        const int64_t L = 2 * hd - rope_dim;
        if (L <= 0 || (L % 128) != 0) return RAD_E_UNSUPPORTED;
        row_el = L + 4 * (L / 128) + 2 * rope_dim;
    } else {
        row_el = bw_kv_row_elems(kdt, hd);
    }
    if (row_el <= 0) return RAD_E_UNSUPPORTED;
    const int64_t nb = (M + bs - 1) / bs + 1;
    OpdList o;
    o.t(RAD_BF16, { M, nk, hd });
    o.t(RAD_BF16, { M, nk, hd });
    o.t(RAD_I32,  { M }, RAD_FILL_INDEX, nb * bs, -1, RAD_OPD_F_IDX_UNIQUE);
    o.t(kdt,      { nb, nk, bs, row_el });
    return o.finish(operand, out);
}

/* Matches libref/ref_shapes.cpp::kv_store_streamed (`M <= bs` keeps the 1-block synthetic probe
 * injective on `res[1]` so two blocks never collide on the same ring slot during rad-check). */
int bw_shape_kv_store_streamed(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M  = gi(p, n_p, "M", 0);
    const int64_t hd = gi(p, n_p, "head_dim", 0);
    const int64_t nk = gi(p, n_p, "n_head_kv", 0);
    const int64_t bs = gi(p, n_p, "block_size", 0);
    const int64_t rope_dim = gi(p, n_p, "rope_dim", 0);
    if (M <= 0 || hd <= 0 || hd > (INT64_MAX / 4) || nk <= 0 || bs <= 0 || M > bs || rope_dim < 0)
        return RAD_E_UNSUPPORTED;
    const uint32_t kdt = act_dt(p, n_p, "kv_dtype");
    if (kdt != RAD_BF16 && kdt != RAD_F8E4M3 && kdt != RAD_I8 && !bw_is_rot_kv_dt(kdt))
        return RAD_E_UNSUPPORTED;
    int64_t row_el = 0;
    if (rope_dim > 0) {
        if (kdt != RAD_I8 || nk != 1) return RAD_E_UNSUPPORTED;
        if ((rope_dim & 1) || rope_dim >= 2 * hd) return RAD_E_UNSUPPORTED;
        const int64_t L = 2 * hd - rope_dim;
        if (L <= 0 || (L % 128) != 0) return RAD_E_UNSUPPORTED;
        row_el = L + 4 * (L / 128) + 2 * rope_dim;
    } else {
        row_el = bw_kv_row_elems(kdt, hd);
    }
    if (row_el <= 0) return RAD_E_UNSUPPORTED;
    int64_t tmp = 0, row_bytes = 0;
    const int64_t elem_b = (kdt == static_cast<uint32_t>(RAD_BF16)) ? 2 : 1;
    if (!bw_shape_mul_ok(nk, bs, &tmp) || !bw_shape_mul_ok(tmp, row_el, &tmp) ||
        !bw_shape_mul_ok(tmp, elem_b, &row_bytes))
        return RAD_E_UNSUPPORTED;
    OpdList o;
    o.t(RAD_BF16, { M, nk, hd });
    o.t(RAD_BF16, { M, nk, hd });
    o.t(RAD_I32,  { M }, RAD_FILL_INDEX, bs, -1, RAD_OPD_F_IDX_UNIQUE);
    o.t(kdt,      { 1, nk, bs, row_el });
    o.t(RAD_I32,  { 1 }, RAD_FILL_INDEX, 1, 0);
    o.t(RAD_U8,   { 1, row_bytes });
    o.skip(); /* optional slot_block (ABI 52) */
    return o.finish(operand, out);
}

int bw_shape_kv_resolve(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M      = gi(p, n_p, "M", 0);
    const int64_t blocks = gi(p, n_p, "blocks", 0);
    const int64_t slots  = gi(p, n_p, "slots", 0);
    const int64_t pitch  = gi(p, n_p, "sel_pitch", 0);
    const int64_t bbytes = gi(p, n_p, "block_bytes", 0);
    if (M <= 0 || blocks <= 0 || slots <= 0 || slots > (1LL << 29) || pitch <= 0 || bbytes <= 0)
        return RAD_E_UNSUPPORTED;
    OpdList o;
    o.t_idx({ M, pitch }, blocks, -1);
    o.t_idx({ M },        pitch + 1, -1);
    o.t_idx({ blocks },   slots, -1);
    o.t_idx({ slots },    blocks, -1);
    o.t_idx({ slots, 2 }, 2, 0);
    o.t_idx({ 16 },       2, 0);
    o.t(RAD_U8, { blocks, bbytes });
    o.t(RAD_U8, { slots, bbytes });
    return o.finish(operand, out);
}

int bw_shape_attn_paged(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t ql  = gi(p, n_p, "q_len", 0);
    const int64_t hd  = gi(p, n_p, "head_dim", 0);
    const int64_t gqa = gi(p, n_p, "gqa", 1);
    const int64_t bs  = gi(p, n_p, "block_size", 16);
    const int64_t nh  = gi(p, n_p, "n_head", gqa);
    if (ql <= 0 || hd <= 0 || bs <= 0 || gqa <= 0 || nh <= 0 || (nh % gqa) != 0)
        return RAD_E_UNSUPPORTED;
    const int64_t nkv = nh / gqa;
    const int64_t ns  = 1;
    int64_t ctx = gi(p, n_p, "ctx", 0);
    if (ctx < ql) ctx = ql;
    const int64_t bts = (ctx + bs - 1) / bs;
    const int64_t nb  = ns * bts;
    const uint32_t qdt = act_dt(p, n_p, "q_dtype");
    const uint32_t kdt_raw = rad_param_getdt(p, n_p, "kv_dtype");
    const uint32_t kdt = (kdt_raw != RAD_DT_INVALID) ? kdt_raw : qdt;
    /* Match ref_shapes.cpp: rotated-int4/6 caches carry packed rotated rows, while int8 caches
     * use RAD_FILL_KV_SCALES for their trailing f16 K/V scales. */
    if (bw_is_rot_kv_dt(kdt))
        return RAD_E_UNSUPPORTED;
    OpdList o;
    o.t(qdt, { ns * ql, nh, hd });
    if (kdt == static_cast<uint32_t>(RAD_I8))
        o.t(kdt, { nb, nkv, bs, 2 * hd + 4 }, RAD_FILL_KV_SCALES);
    else
        o.t(kdt, { nb, nkv, bs, 2 * hd });
    o.t(RAD_I32, { ns, bts }, RAD_FILL_INDEX, nb, -1);
    o.t(RAD_I32, { ns }, RAD_FILL_INDEX, 0, ctx);
    o.skip();  /* k_descale */
    o.skip();  /* v_descale */
    o.skip();  /* cu_seqlens */
    o.t(qdt, { ns * ql, nh, hd });
    return o.finish(operand, out);
}

int bw_shape_gemm_nt(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0);
    const int64_t N = gi(p, n_p, "N", 0);
    const int64_t K = gi(p, n_p, "K", 0);
    OpdList o;
    o.t(D, { M, K });
    o.t(D, { N, K });
    o.t(D, { M, N });
    return o.finish(operand, out);
}

int bw_shape_logits_gemm(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M  = gi(p, n_p, "M", 0);
    const int64_t nv = gi(p, n_p, "n_vocab", 0);
    const int64_t ne = gi(p, n_p, "n_embd", 0);
    OpdList o;
    o.t(D, { M, ne });
    o.t(D, { nv, ne });
    o.t(RAD_F32, { M, nv });
    return o.finish(operand, out);
}

int bw_shape_dequant_w4(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t N = gi(p, n_p, "N", 0);
    const int64_t K = gi(p, n_p, "K", 0);
    const int64_t g = gi(p, n_p, "group", 128);
    if (N < 1 || K < 1 || (N % 16) != 0 || (K % 64) != 0 || g < 1 || (K % g) != 0)
        return RAD_E_UNSUPPORTED;
    OpdList o;
    o.t(RAD_I4,   { N * K });
    o.t(RAD_F32,  { N * (K / g) });
    o.t(RAD_BF16, { N, K });
    return o.finish(operand, out);
}

int bw_shape_had_quant_act_i8g(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0), g = gi(p, n_p, "group", 128);
    if (M <= 0 || n <= 0 || g <= 0 || (n % g) != 0) return RAD_E_UNSUPPORTED;
    OpdList o;
    o.t(D,       { M, n });
    o.t(RAD_I8,  { M, n });
    o.t(RAD_F32, { M, n / g });
    return o.finish(operand, out);
}

int bw_shape_quant_act_i8g(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0), g = gi(p, n_p, "group", 128);
    if (M <= 0 || n <= 0 || g <= 0) return RAD_E_UNSUPPORTED;
    const int64_t ngrp = (n + g - 1) / g;
    OpdList o;
    o.t(D,       { M, n });
    o.t(RAD_I8,  { M, n });
    o.t(RAD_F32, { M, ngrp });
    return o.finish(operand, out);
}

int bw_shape_quant_act_i8(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0), g = gi(p, n_p, "group", 0);
    if (M <= 0 || n <= 0 || (n % 16) != 0) return RAD_E_UNSUPPORTED;
    if (g > 0 && (n % g) != 0) return RAD_E_UNSUPPORTED;
    const int64_t mpad = ((M + 15) / 16) * 16;
    OpdList o;
    o.t(D,       { M, n });
    o.t(RAD_I8,  { M, n });
    o.t(RAD_F32, { M, 1 });
    if (g > 0) o.t(RAD_F32, { n / g, mpad });
    else       o.skip();
    return o.finish(operand, out);
}

int bw_shape_rmsnorm_had_quant_i8g(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0), g = gi(p, n_p, "group", 128);
    if (M <= 0 || n <= 0 || g <= 0 || (n % g) != 0) return RAD_E_UNSUPPORTED;
    OpdList o;
    o.t(D,       { M, n });
    o.t(D,       { M, n });
    o.t(RAD_F32, { n });
    o.t(RAD_I8,  { M, n });
    o.t(RAD_F32, { M, n / g });
    o.t(D,       { M, n });
    return o.finish(operand, out);
}

int bw_shape_gated_had_quant_i8g(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0), g = gi(p, n_p, "group", 128);
    if (M <= 0 || n <= 0 || g <= 0 || (n % g) != 0) return RAD_E_UNSUPPORTED;
    OpdList o;
    o.t(D,       { M, 2 * n });
    o.t(RAD_I8,  { M, n });
    o.t(RAD_F32, { M, n / g });
    o.t(D,       { M, n });
    return o.finish(operand, out);
}

int bw_shape_swiglu_clamped_had_quant_i8g(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    return bw_shape_gated_had_quant_i8g(p, n_p, operand, out);
}

int bw_shape_qkv_norm_rope(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M  = gi(p, n_p, "M", 0), hd = gi(p, n_p, "head_dim", 0);
    const int64_t nh = gi(p, n_p, "n_head", 0), nk = gi(p, n_p, "n_head_kv", 0);
    if (M <= 0 || hd <= 0 || nh < 0 || nk <= 0) return RAD_E_UNSUPPORTED;
    OpdList o;
    o.t(D,       { M, nh > 0 ? nh : nk, hd });
    o.t(D,       { M, nk, hd });
    o.t(D,       { M, nk, hd });
    o.t(RAD_I32, { M }, RAD_FILL_INDEX, 128, -1);
    o.t(D,       { hd });
    o.t(D,       { hd });
    return o.finish(operand, out);
}

int bw_shape_qkv_norm_rope_kv_store(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    if (operand < 6) return bw_shape_qkv_norm_rope(p, n_p, operand, out);
    const uint32_t KVD = act_dt(p, n_p, "kv_dtype");
    const int64_t M  = gi(p, n_p, "M", 0), hd = gi(p, n_p, "head_dim", 0);
    const int64_t nk = gi(p, n_p, "n_head_kv", 0), bs = gi(p, n_p, "block_size", 16);
    if (M <= 0 || hd <= 0 || nk <= 0 || bs <= 0) return RAD_E_UNSUPPORTED;
    const int64_t nblk = (M + bs - 1) / bs + 1;
    const int64_t row_el = bw_kv_row_elems(KVD, hd);
    if (row_el <= 0) return RAD_E_UNSUPPORTED;
    OpdList o;
    for (int i = 0; i < 6; ++i) o.skip();
    o.t(RAD_I32, { M }, RAD_FILL_INDEX, nblk * bs, -1, RAD_OPD_F_IDX_UNIQUE);
    o.t(KVD,     { nblk, nk, bs, row_el });
    return o.finish(operand, out);
}

int bw_shape_qk_norm_rope_gate(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t Q  = act_dt(p, n_p, "q_dtype");
    const uint32_t CS = gi(p, n_p, "cs_f32", 0) ? static_cast<uint32_t>(RAD_F32) : static_cast<uint32_t>(RAD_BF16);
    const uint32_t PT = gi(p, n_p, "pos_i64", 0) ? static_cast<uint32_t>(RAD_I64) : static_cast<uint32_t>(RAD_I32);
    const int64_t M   = gi(p, n_p, "M", 0), hd = gi(p, n_p, "head_dim", 0);
    const int64_t nq  = gi(p, n_p, "n_head", 0), nkv = gi(p, n_p, "n_head_kv", 0);
    const int64_t rot = gi(p, n_p, "rot", 0);
    const bool no_norm = gi(p, n_p, "no_norm", 0) != 0;
    if (M <= 0 || hd <= 0 || nq < 0 || nkv <= 0 || rot < 2 || (rot & 1) || rot > hd)
        return RAD_E_UNSUPPORTED;
    OpdList o;
    if (nq > 0) o.t(Q, { M, nq * 2 * hd }); else o.skip();
    o.t(Q, { M, nkv * hd });
    o.t(CS, { M, rot });
    o.t(PT, { M }, RAD_FILL_INDEX, M, -1);
    if (!no_norm && nq > 0) o.t(RAD_F32, { hd }); else o.skip();
    if (!no_norm) o.t(RAD_F32, { hd }); else o.skip();
    if (nq > 0) o.t(Q, { M, nq * hd }); else o.skip();
    o.t(Q, { M, nkv * hd });
    o.skip(); /* gate_out optional */
    return o.finish(operand, out);
}

int bw_shape_qk_norm_rope_gate_kv_store(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    if (operand < 9) return bw_shape_qk_norm_rope_gate(p, n_p, operand, out);
    const uint32_t KVD = act_dt(p, n_p, "kv_dtype");
    const uint32_t Q   = act_dt(p, n_p, "q_dtype");
    const int64_t M    = gi(p, n_p, "M", 0), hd = gi(p, n_p, "head_dim", 0);
    const int64_t nkv  = gi(p, n_p, "n_head_kv", 0), bs = gi(p, n_p, "block_size", 16);
    if (M <= 0 || hd <= 0 || nkv <= 0 || bs <= 0) return RAD_E_UNSUPPORTED;
    const int64_t nblk   = (M + bs - 1) / bs + 2;
    const int64_t row_el = bw_kv_row_elems(KVD, hd);
    if (row_el <= 0) return RAD_E_UNSUPPORTED;
    OpdList o;
    for (int i = 0; i < 9; ++i) o.skip();
    o.t(Q,       { M, nkv, hd });
    o.t(RAD_I32, { M }, RAD_FILL_INDEX, nblk * bs, -1, RAD_OPD_F_IDX_UNIQUE);
    o.t(KVD,     { nblk, nkv, bs, row_el });
    return o.finish(operand, out);
}

int bw_shape_qk_norm_rope_gate_kv_store_streamed(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    /* Validate ALL streamed + base preconditions up front so operands 0..14 agree all-or-nothing.
     * `M <= bs` matches libref/ref_shapes.cpp::kv_store_streamed (1-block synthetic probe). */
    const uint32_t KVD = act_dt(p, n_p, "kv_dtype");
    const uint32_t Q   = act_dt(p, n_p, "q_dtype");
    const int64_t M    = gi(p, n_p, "M", 0), hd = gi(p, n_p, "head_dim", 0);
    const int64_t nq   = gi(p, n_p, "n_head", 0), nkv = gi(p, n_p, "n_head_kv", 0);
    const int64_t rot  = gi(p, n_p, "rot", 0), bs = gi(p, n_p, "block_size", 0);
    if (M <= 0 || hd < 2 || hd > 512 || (hd & 1) || nq < 0 || nkv <= 0 ||
        rot < 2 || (rot & 1) || rot > hd || bs <= 0 || M > bs)
        return RAD_E_UNSUPPORTED;
    if (KVD != RAD_BF16 && KVD != RAD_F8E4M3 && KVD != RAD_I8 && !bw_is_rot_kv_dt(KVD))
        return RAD_E_UNSUPPORTED;
    const int64_t row_el = bw_kv_row_elems(KVD, hd);
    if (row_el <= 0) return RAD_E_UNSUPPORTED;
    int64_t tmp = 0, row_bytes = 0;
    const int64_t elem_b = (KVD == static_cast<uint32_t>(RAD_BF16)) ? 2 : 1;
    if (!bw_shape_mul_ok(nkv, bs, &tmp) || !bw_shape_mul_ok(tmp, row_el, &tmp) ||
        !bw_shape_mul_ok(tmp, elem_b, &row_bytes))
        return RAD_E_UNSUPPORTED;
    if (operand < 9) return bw_shape_qk_norm_rope_gate(p, n_p, operand, out);
    OpdList o;
    for (int i = 0; i < 9; ++i) o.skip();
    o.t(Q,       { M, nkv, hd });
    o.t(RAD_I32, { M }, RAD_FILL_INDEX, bs, -1, RAD_OPD_F_IDX_UNIQUE);
    o.t(KVD,     { 1, nkv, bs, row_el });
    o.t(RAD_I32, { 1 }, RAD_FILL_INDEX, 1, 0);
    o.t(RAD_U8,  { 1, row_bytes });
    o.skip(); /* optional slot_block (ABI 52) */
    return o.finish(operand, out);
}

int bw_shape_gate_had_quant_i8g(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0), g = gi(p, n_p, "group", 128);
    if (M <= 0 || n <= 0 || g <= 0 || (n % g) != 0) return RAD_E_UNSUPPORTED;
    OpdList o;
    o.t(D,       { M, n });
    o.t(D,       { M, n });
    o.t(RAD_I8,  { M, n });
    o.t(RAD_F32, { M, n / g });
    o.t(D,       { M, n });
    return o.finish(operand, out);
}

int bw_shape_dflash_conv(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t T = gi(p, n_p, "T", 0), H = gi(p, n_p, "hidden_size", 0);
    const int64_t taps = gi(p, n_p, "taps", 0), NG = gi(p, n_p, "NG", 0);
    if (T <= 0 || H <= 0 || taps <= 0 || NG <= 0) return RAD_E_UNSUPPORTED;
    OpdList o;
    o.t(D, { T, H });
    o.t(D, { T, 2 * taps * NG });
    o.t(D, { taps, H });
    o.t(D, { T, H });
    return o.finish(operand, out);
}

int bw_shape_row_topk(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), N = gi(p, n_p, "N", 0), R = gi(p, n_p, "R", 0);
    if (M <= 0 || N <= 0 || R <= 0) return RAD_E_UNSUPPORTED;
    OpdList o;
    o.t(D,       { M, N });
    o.t(RAD_I32, { M, R });
    o.t(RAD_F32, { M, R });
    o.t(RAD_F32, { M, R, 2 });
    o.skip(); /* optional ids shortlist table */
    return o.finish(operand, out);
}

int bw_shape_row_topk_merge(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), R = gi(p, n_p, "R", 0), W = gi(p, n_p, "world_size", 1);
    if (M <= 0 || R <= 0 || W <= 0) return RAD_E_UNSUPPORTED;
    OpdList o;
    o.t(RAD_F32, { M, W * R, 2 });
    o.t(RAD_I32, { M, R });
    o.t(RAD_F32, { M, R });
    return o.finish(operand, out);
}

int bw_shape_dflash_select(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), steps = gi(p, n_p, "steps", 0);
    const int64_t K = gi(p, n_p, "top_k", 0), R = gi(p, n_p, "rank", 0);
    const int64_t nv = gi(p, n_p, "n_vocab", 0), astr = gi(p, n_p, "anchor_stride", 1);
    if (M <= 0 || steps <= 0 || K <= 0 || R <= 0 || nv <= 0 || astr <= 0) return RAD_E_UNSUPPORTED;
    OpdList o;
    o.t(RAD_I32, { M * steps, K }, RAD_FILL_INDEX, nv, -1);
    o.t(RAD_F32, { M * steps, K });
    o.t(D,       { M * steps, R });
    o.t(RAD_I32, { M * astr }, RAD_FILL_INDEX, nv, -1);
    o.t(D,       { nv, R });
    o.t(D,       { nv, R });
    o.t(RAD_I32, { M, steps });
    return o.finish(operand, out);
}

int bw_shape_sample_penalties(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), nv = gi(p, n_p, "n_vocab", 0);
    if (M <= 0 || nv <= 0) return RAD_E_UNSUPPORTED;
    OpdList o;
    o.t(RAD_F32, { M, nv });
    o.sample_params(M, 32);
    o.t(RAD_I32, { M, 32 }, RAD_FILL_INDEX, nv, -1);
    return o.finish(operand, out);
}

int bw_shape_sample_dry(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), nv = gi(p, n_p, "n_vocab", 0);
    if (M <= 0 || nv <= 0) return RAD_E_UNSUPPORTED;
    OpdList o;
    o.t(RAD_F32, { M, nv });
    o.sample_params(M, 32);
    o.t(RAD_I32, { M, 32 }, RAD_FILL_INDEX, nv, -1);
    o.t(RAD_U8,  { M, 32 }, RAD_FILL_INDEX);
    return o.finish(operand, out);
}

int bw_shape_sample_ngram_ban(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), nv = gi(p, n_p, "n_vocab", 0);
    if (M <= 0 || nv <= 0) return RAD_E_UNSUPPORTED;
    OpdList o;
    o.t(RAD_F32, { M, nv });
    o.sample_params(M, 32);
    o.t(RAD_I32, { M, 32 }, RAD_FILL_INDEX, nv, -1);
    o.t(RAD_I32, { M, 2 }, RAD_FILL_INDEX);
    o.skip();
    return o.finish(operand, out);
}

int bw_shape_sample_mask(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), nv = gi(p, n_p, "n_vocab", 0);
    if (M <= 0 || nv <= 0) return RAD_E_UNSUPPORTED;
    OpdList o;
    o.t(RAD_F32, { M, nv });
    o.sample_params(M, 0, M);
    o.t(RAD_U32, { M, (nv + 31) / 32 }, RAD_FILL_INDEX);
    return o.finish(operand, out);
}

int bw_shape_sample_logit_bias(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), nv = gi(p, n_p, "n_vocab", 0);
    if (M <= 0 || nv <= 0) return RAD_E_UNSUPPORTED;
    OpdList o;
    o.t(RAD_F32, { M, nv });
    o.t(RAD_I32, { M, 2 }, RAD_FILL_INDEX, M < nv ? M : nv, -1);
    o.t(RAD_F32, { M });
    return o.finish(operand, out);
}

int bw_shape_sample_narrow(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), nc = gi(p, n_p, "n_cand", 0);
    if (M <= 0 || nc <= 0) return RAD_E_UNSUPPORTED;
    OpdList o;
    o.t(RAD_I32, { M, nc }, RAD_FILL_INDEX, nc, -1);
    o.t(RAD_F32, { M, nc });
    o.sample_params(M);
    return o.finish(operand, out);
}

int bw_shape_sample_logprobs(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), nv = gi(p, n_p, "n_vocab", 0), k = gi(p, n_p, "k", 0);
    if (M <= 0 || nv <= 0 || k <= 0) return RAD_E_UNSUPPORTED;
    OpdList o;
    o.t(RAD_F32, { M, nv });
    o.sample_params(M);
    o.t(RAD_F32, { M, 2 + 2 * k });
    return o.finish(operand, out);
}

int bw_shape_sample_temp(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M  = gi(p, n_p, "M", 0);
    const int64_t nv = gi(p, n_p, "n_vocab", 0);
    if (M <= 0 || nv <= 0) return RAD_E_UNSUPPORTED;
    OpdList o;
    o.t(RAD_F32, { M, nv });
    o.sample_params(M);
    return o.finish(operand, out);
}

int bw_shape_sample_topk(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M  = gi(p, n_p, "M", 0);
    const int64_t nv = gi(p, n_p, "n_vocab", 0);
    if (M <= 0 || nv <= 0) return RAD_E_UNSUPPORTED;
    const int64_t nc = nv < BW_SAMPLE_CAND ? nv : BW_SAMPLE_CAND;
    OpdList o;
    o.t(RAD_F32, { M, nv });
    o.sample_params(M);
    o.t(RAD_I32, { M, nc });
    o.t(RAD_F32, { M, nc });
    o.t(RAD_I32, { M, 2 * nc });
    return o.finish(operand, out);
}

int bw_shape_sample_pick(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M  = gi(p, n_p, "M", 0);
    const int64_t nc = gi(p, n_p, "n_cand", 0);
    if (M <= 0 || nc <= 0) return RAD_E_UNSUPPORTED;
    OpdList o;
    o.t(RAD_I32, { M, nc }, RAD_FILL_INDEX, nc, -1);
    o.t(RAD_F32, { M, nc });
    o.sample_params(M);
    o.t(RAD_I32, { M });
    return o.finish(operand, out);
}

int bw_shape_sample_reject(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M  = gi(p, n_p, "M", 0);
    const int64_t nc = gi(p, n_p, "n_cand", 0);
    if (M <= 0 || nc <= 0) return RAD_E_UNSUPPORTED;
    OpdList o;
    o.t(RAD_I32, { M, nc }, RAD_FILL_INDEX, nc, -1);
    o.t(RAD_F32, { M, nc });
    o.sample_params(M);
    o.t(RAD_I32, { M }, RAD_FILL_INDEX, nc, -1);
    o.t(RAD_F32, { M });
    o.t(RAD_F32, { M, nc });
    o.t(RAD_I32, { M, nc }, RAD_FILL_INDEX, nc, -1);
    o.t(RAD_I32, { M });
    return o.finish(operand, out);
}

int bw_shape_sample_argmax(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M  = gi(p, n_p, "M", 0);
    const int64_t nv = gi(p, n_p, "n_vocab", 0);
    if (M <= 0 || nv <= 0) return RAD_E_UNSUPPORTED;
    OpdList o;
    o.t(RAD_F32, { M, nv });
    o.sample_params(M);
    o.t(RAD_I32, { M });
    return o.finish(operand, out);
}

int bw_shape_hc_project(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M  = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    const int64_t hc = gi(p, n_p, "hc", 1);
    const int64_t cs = gi(p, n_p, "cond_slots", 0);
    const int64_t cstride = ((16 + 2 * n + 15) & ~15ll);
    OpdList o;
    o.t(D, { M, hc * n });
    o.t(RAD_F32, { n });
    o.t(RAD_I32, { M });
    if (cs > 0) {
        o.t(RAD_I32, { M });
        o.t(RAD_F32, { cs * cstride });
        o.t(RAD_F32, { 2 * 256 * cs });
    } else {
        o.skip();
        o.skip();
        o.skip();
    }
    return o.finish(operand, out);
}

int bw_shape_hc_cast_route(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M  = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    const int64_t hc = gi(p, n_p, "hc", 1), R = gi(p, n_p, "n_routes", 1), S = gi(p, n_p, "max_slots", 256);
    const int64_t ood_r = gi(p, n_p, "ood_rank", 0);
    const int64_t ood_w = gi(p, n_p, "ood_whiten_mode", 0);
    const int64_t rfs   = gi(p, n_p, "router_full_stream", 0);
    const int64_t rw    = (rfs != 0 && hc > 1) ? (hc * n) : n;
    const int64_t ood_tail = (ood_r > 0 || ood_w > 0) ? (1 + ood_r * rw + (ood_w > 0 ? rw : 0)) : 0;
    OpdList o;
    o.t(D, { M, hc * n });
    o.t(RAD_F32, { (1 + R) * rw + 2 * R + ood_tail });
    o.t(RAD_I32, { M });
    o.t(RAD_I32, { S });
    o.skip();
    o.skip();
    return o.finish(operand, out);
}

int bw_shape_hc_cast_add(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M  = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    const int64_t hc = gi(p, n_p, "hc", 1), R = gi(p, n_p, "n_routes", 1);
    const int64_t E  = gi(p, n_p, "n_experts", 1), S = gi(p, n_p, "max_slots", 256);
    OpdList o;
    o.t(D, { M, hc * n });
    o.t(RAD_F32, { E * n });
    o.t(RAD_I32, { R * 3 });
    o.t(RAD_I32, { S });
    o.t(RAD_I32, { M });
    o.skip();
    o.skip();
    o.skip();
    return o.finish(operand, out);
}

int bw_shape_hc_token_gate_eval(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M  = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    const int64_t hc = gi(p, n_p, "hc", 1), K = gi(p, n_p, "n_gates", 1), S = gi(p, n_p, "max_slots", 256);
    OpdList o;
    o.t(D, { M, hc * n });
    o.t(RAD_F32, { 80 + (1 + K) * n });
    o.t(RAD_I32, { M });
    o.t(RAD_F32, { S * K * 2 });
    o.t(RAD_F32, { M, K });
    o.t(RAD_F32, { M, K });
    return o.finish(operand, out);
}

/* ================================================================== Wave B1 shape hooks */

int bw_shape_unary(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M  = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    if (M <= 0 || n <= 0) return RAD_E_UNSUPPORTED;
    OpdList o;
    o.t(D, { M, n });
    o.t(D, { M, n });
    return o.finish(operand, out);
}

int bw_shape_scale(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M  = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    if (M <= 0 || n <= 0) return RAD_E_UNSUPPORTED;
    OpdList o;
    o.t(D, { M, n });
    o.t(D, { 1 });
    o.t(D, { M, n });
    return o.finish(operand, out);
}

int bw_shape_clamp(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M  = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    if (M <= 0 || n <= 0) return RAD_E_UNSUPPORTED;
    OpdList o;
    o.t(D, { M, n });
    o.t(D, { 1 });
    o.t(D, { 1 });
    o.t(D, { M, n });
    return o.finish(operand, out);
}

int bw_shape_scatter_rows(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M  = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    if (M <= 0 || n <= 0) return RAD_E_UNSUPPORTED;
    OpdList o;
    o.t(D, { M, n });
    o.t_idx({ M }, 4 * M, -1, RAD_OPD_F_IDX_UNIQUE);
    o.t(D, { 4 * M, n });
    return o.finish(operand, out);
}

int bw_shape_qk_norm_rope(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M   = gi(p, n_p, "M", 0);
    const int64_t hd  = gi(p, n_p, "head_dim", 0);
    const int64_t nh  = gi(p, n_p, "n_head", 0);
    const int64_t nkv = gi(p, n_p, "n_head_kv", nh);
    if (M <= 0 || hd <= 0 || nh <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    OpdList o;
    o.t(D, { M, (nh + 2 * nkv) * hd });
    const char* mode = gs(p, n_p, "mode");
    const bool blocks = mode && std::strcmp(mode, "blocks") == 0;
    const bool axial  = mode && std::strcmp(mode, "axial") == 0;
    if (gi(p, n_p, "rotary_dim", hd) == 0) {
        o.skip();
    } else if (blocks || axial) {
        int64_t nc = 0;
        for (const char* q = gs(p, n_p, "sections"); q && *q; ) {
            char* e = nullptr;
            (void)std::strtoll(q, &e, 10);
            if (e == q) break;
            ++nc;
            q = e;
        }
        if (const char* cs = blocks ? gs(p, n_p, "comps") : nullptr) {
            int64_t mx = -1;
            for (const char* q = cs; *q; ) {
                char* e = nullptr;
                const long long x = std::strtoll(q, &e, 10);
                if (e == q) break;
                if (x > mx) mx = x;
                q = e;
            }
            nc = mx + 1;
        }
        if (nc <= 0) return RAD_E_UNSUPPORTED;
        o.t_idx({ nc, M }, M, -1, 0);
    } else {
        o.t_idx({ M }, 0, -1, 0);
    }
    o.t(D, { hd });
    o.t(D, { hd });
    return o.finish(operand, out);
}

int bw_shape_rope_table(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M   = gi(p, n_p, "M", 0);
    const int64_t rot = gi(p, n_p, "rot", 0);
    if (M <= 0 || rot < 2 || (rot & 1)) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    OpdList o;
    o.t_idx({ M }, M, -1, 0);
    o.t(D, { M, rot });
    return o.finish(operand, out);
}

int bw_shape_hc_enter(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0), hc = gi(p, n_p, "hc", 0);
    if (M <= 0 || n <= 0 || hc <= 0) return RAD_E_UNSUPPORTED;
    OpdList o;
    o.t(D, { M, n });
    o.t(D, { M, hc * n });
    return o.finish(operand, out);
}

int bw_shape_hc_read(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M  = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    const int64_t hc = gi(p, n_p, "hc", 0), lr = gi(p, n_p, "lowrank", 0);
    const int64_t hn = hc * n;
    const int64_t inject = gi(p, n_p, "inject", 1);
    const int64_t group  = gi(p, n_p, "group", 0);
    const int64_t rotate = gi(p, n_p, "rotate", 0);
    /* libbw's hc_read uses fixed-order per-block FP64 accumulation with zero atomics, so det=1 is
     * natively satisfied; reject non-boolean values. */
    const int64_t det    = gi(p, n_p, "det", 0);
    if (det != 0 && det != 1) return RAD_E_INVAL;
    if (M <= 0 || n <= 0 || hc <= 0 || lr <= 0) return RAD_E_UNSUPPORTED;
    OpdList o;
    o.t(D, { M, hn });
    o.t(RAD_F32, { hn });
    o.t(D, { lr, hn });
    o.t(D, { hn, lr });
    if (inject) o.t(D, { hc, hn }); else o.skip();
    o.t(D, { M, n });
    if (inject) o.t(D, { M, hc }); else o.skip();
    if (group > 0) {
        o.t(RAD_F8E4M3, { M, n });
        o.t(RAD_F32, { M, (n + group - 1) / group });
    } else {
        o.skip();
        o.skip();
    }
    if (group > 0 && rotate) {
        o.t(RAD_F8E4M3, { M, n });
        o.t(RAD_F32, { M, (n + group - 1) / group });
    } else {
        o.skip();
        o.skip();
    }
    return o.finish(operand, out);
}

int bw_shape_hc_write(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0), hc = gi(p, n_p, "hc", 0);
    if (M <= 0 || n <= 0 || hc <= 0) return RAD_E_UNSUPPORTED;
    OpdList o;
    o.t(D, { M, n });
    o.t(D, { M, hc });
    o.t(D, { M, hc * n });
    return o.finish(operand, out);
}

int bw_shape_mtp_enter(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0), hc = gi(p, n_p, "hc", 0);
    if (M <= 0 || n <= 0 || hc <= 1) return RAD_E_UNSUPPORTED;
    OpdList o;
    o.t(D, { M, hc * n });
    o.t(D, { M, n });
    o.t(RAD_F32, { hc * n });
    o.t(RAD_F32, { n });
    o.t(D, { n, n });
    o.t(D, { n, n });
    o.t(D, { M, hc * n });
    return o.finish(operand, out);
}

static inline int64_t bw_mhc_part_stride(int64_t hc) { return (hc * (hc + 2) + 1 + 3) / 4 * 4; }

int bw_shape_mhc_pre(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0), hc = gi(p, n_p, "hc", 0);
    if (M <= 0 || n <= 0 || hc < 2 || hc > 8) return RAD_E_UNSUPPORTED;
    OpdList o;
    o.t(D, { M, hc * n });
    o.t(RAD_F32, { hc * (hc + 2), hc * n });
    o.t(RAD_F32, { 3 });
    o.t(RAD_F32, { hc * (hc + 2) });
    o.t(D, { M, n });
    o.t(RAD_F32, { M, hc });
    o.t(RAD_F32, { M, hc * hc });
    return o.finish(operand, out);
}

int bw_shape_mhc_pre_partial(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0), hc = gi(p, n_p, "hc", 0);
    const int64_t chunk = gi(p, n_p, "chunk", 0), chunks = gi(p, n_p, "chunks", 0);
    if (M <= 0 || n <= 0 || hc < 2 || hc > 8 || chunk <= 0 || (hc * n) % chunk || chunks <= 0)
        return RAD_E_UNSUPPORTED;
    OpdList o;
    o.t(D, { M, hc * n });
    o.t(RAD_F32, { hc * (hc + 2), hc * n });
    o.t(RAD_F32, { M, chunks * bw_mhc_part_stride(hc) });
    return o.finish(operand, out);
}

int bw_shape_mhc_pre_finish(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0), hc = gi(p, n_p, "hc", 0);
    const int64_t chunk = gi(p, n_p, "chunk", 0);
    if (M <= 0 || n <= 0 || hc < 2 || hc > 8 || chunk <= 0 || (hc * n) % chunk)
        return RAD_E_UNSUPPORTED;
    OpdList o;
    o.t(RAD_F32, { M, (hc * n / chunk) * bw_mhc_part_stride(hc) });
    o.t(D, { M, hc * n });
    o.t(RAD_F32, { 3 });
    o.t(RAD_F32, { hc * (hc + 2) });
    o.t(D, { M, n });
    o.t(RAD_F32, { M, hc });
    o.t(RAD_F32, { M, hc * hc });
    return o.finish(operand, out);
}

int bw_shape_mhc_post(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0), hc = gi(p, n_p, "hc", 0);
    if (M <= 0 || n <= 0 || hc < 2 || hc > 8) return RAD_E_UNSUPPORTED;
    OpdList o;
    o.t(D, { M, n });
    o.t(D, { M, hc * n });
    o.t(RAD_F32, { M, hc });
    o.t(RAD_F32, { M, hc * hc });
    o.t(D, { M, hc * n });
    return o.finish(operand, out);
}

int bw_shape_mhc_contract(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0), hc = gi(p, n_p, "hc", 0);
    if (M <= 0 || n <= 0 || hc < 2 || hc > 8) return RAD_E_UNSUPPORTED;
    OpdList o;
    o.t(D, { M, hc * n });
    o.t(D, { M, n });
    return o.finish(operand, out);
}

int bw_shape_mhc_mix(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0), hc = gi(p, n_p, "hc", 0);
    if (M <= 0 || n <= 0 || hc < 2 || hc > 8) return RAD_E_UNSUPPORTED;
    OpdList o;
    o.t(D, { M, hc * n });
    o.t(RAD_F32, { hc * (hc + 2), hc * n });
    o.t(RAD_F32, { 3 });
    o.t(RAD_F32, { hc * (hc + 2) });
    o.t(RAD_F32, { M, hc });
    o.t(RAD_F32, { M, hc });
    o.t(RAD_F32, { M, hc * hc });
    return o.finish(operand, out);
}

int bw_shape_mhc_collapse(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0), hc = gi(p, n_p, "hc", 0);
    if (M <= 0 || n <= 0 || hc < 2 || hc > 8) return RAD_E_UNSUPPORTED;
    OpdList o;
    o.t(D, { M, hc * n });
    o.t(RAD_F32, { M, hc });
    o.t(D, { M, n });
    return o.finish(operand, out);
}

int bw_shape_mhc_head(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0), hc = gi(p, n_p, "hc", 0);
    if (M <= 0 || n <= 0 || hc < 2 || hc > 8) return RAD_E_UNSUPPORTED;
    OpdList o;
    o.t(D, { M, hc * n });
    o.t(RAD_F32, { hc, hc * n });
    o.t(RAD_F32, { hc });
    o.t(RAD_F32, { hc });
    o.t(D, { M, n });
    return o.finish(operand, out);
}

int bw_shape_stream_gate_add(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0), hc = gi(p, n_p, "hc", 0);
    if (M <= 0 || n < 1 || hc < 1 || hc > 16) return RAD_E_UNSUPPORTED;
    OpdList o;
    o.t(D, { M, hc * n });
    o.t(D, { M, hc * n });
    o.t(D, { M, n });
    o.t(RAD_F32, { hc * n });
    o.t(D, { M, hc * n });
    o.t(RAD_I32, { M });
    return o.finish(operand, out);
}

int bw_shape_ds41_rope_rows(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M   = gi(p, n_p, "M", 0);
    const int64_t nh  = gi(p, n_p, "n_head", 0);
    const int64_t hd  = gi(p, n_p, "head_dim", 0);
    const int64_t rot = gi(p, n_p, "rot", 0);
    const int64_t off = gi(p, n_p, "off", -1);
    if (M <= 0 || nh < 1 || rot < 2 || (rot & 1) || off < 0 || off + rot > hd)
        return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    OpdList o;
    o.t(D, { M, nh * hd });
    o.t(RAD_F32, { M, rot });
    o.t_idx({ M }, M, -1, 0);
    return o.finish(operand, out);
}

namespace {
struct BwGdnGeom {
    int64_t M, S, hk, hv, Hk, Hv, conv_dim, chunk, width;
    uint32_t D;
};
bool bw_gdn_geom(const RadParam* p, int n_p, const char* mkey, BwGdnGeom* g) {
    g->Hk    = gi(p, n_p, "n_head_k", 0);
    g->Hv    = gi(p, n_p, "n_head_v", 0);
    if (g->Hk <= 0 || g->Hv <= 0) return false;
    g->hk    = gi(p, n_p, "head_k", 0);
    g->hv    = gi(p, n_p, "head_v", g->hk);
    g->chunk = gi(p, n_p, "chunk", 64);
    g->width = gi(p, n_p, "conv_width", 4);
    g->M     = gi(p, n_p, mkey, 0);
    const int64_t ns = gi(p, n_p, "n_seq", 1);
    g->S     = (ns > 0) ? ns : 1;
    g->D     = act_dt(p, n_p);
    if (g->hk <= 0 || g->hv <= 0 || g->chunk <= 0 || g->width <= 1 || g->M <= 0) return false;
    g->conv_dim = 2 * g->Hk * g->hk + g->Hv * g->hv;
    return true;
}
bool bw_gdn_state(const RadParam* p, int n_p, const BwGdnGeom& g, OpdList& o) {
    const uint32_t sdt = gi(p, n_p, "state_fp16", 0) ? static_cast<uint32_t>(RAD_F16)
                                                     : static_cast<uint32_t>(RAD_F32);
    const char* sf = gs(p, n_p, "state_form");
    if (sf && std::strcmp(sf, "anchor") == 0) {
        const int64_t groups = (g.hv + 31) / 32;
        const int64_t fstr   = groups * g.hk + g.hv + 2 * groups;
        const int64_t cap    = (g.hv * g.hk - 1) / fstr;
        const int64_t tmax   = (cap < 16) ? cap : 16;
        if (tmax < 1 || g.M > tmax) return false;
        const int64_t cols  = (g.M > 6) ? g.M : 6;
        const int64_t slots = g.S * cols;
        o.t(sdt, { slots, g.Hv, g.hv, g.hk });
        o.t_idx({ g.S, cols }, slots, -1, RAD_OPD_F_IDX_UNIQUE);
        o.t_idx({ g.S }, 0, 1, 0);
        return true;
    }
    if (sf && std::strcmp(sf, "per_candidate") != 0) return false;
    const int64_t T = g.S * g.M;
    o.t(sdt, { T, g.Hv, g.hv, g.hk });
    o.t_idx({ g.S, g.M }, T, -1, RAD_OPD_F_IDX_UNIQUE);
    o.t_idx({ g.S }, 0, 1, 0);
    return true;
}
}  /* namespace */

int bw_shape_gdn_conv_prep(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    BwGdnGeom g;
    if (!bw_gdn_geom(p, n_p, "M", &g)) return RAD_E_UNSUPPORTED;
    OpdList o;
    o.t(g.D, { g.M, g.conv_dim });
    o.t(g.D, { g.conv_dim, g.width });
    o.skip();
    o.t(RAD_F32, { g.Hv });
    o.t(RAD_F32, { g.Hv });
    o.t(g.D, { g.S, g.conv_dim, g.width - 1 });
    o.t_idx({ g.S + 1 }, 0, -1, RAD_OPD_F_IDX_CU);
    o.t(g.D, { g.M, g.Hv });
    o.t(g.D, { g.M, g.Hv });
    o.t_idx({ g.S }, g.S, -1, RAD_OPD_F_IDX_UNIQUE);
    o.t_idx({ g.S }, 0, 0, 0);
    o.t(g.D, { g.M, g.Hk, g.hk });
    o.t(g.D, { g.M, g.Hk, g.hk }, RAD_FILL_UNIT_ROW, 0);
    o.t(g.D, { g.M, g.Hv, g.hv });
    o.t(RAD_F32, { g.M, g.Hv }, RAD_FILL_GATE_CUMSUM, 0, -1, 0, g.chunk);
    o.t(RAD_F32, { g.M, g.Hv }, RAD_FILL_SIGMOID, 0);
    return o.finish(operand, out);
}

int bw_shape_gdn_conv_update(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    BwGdnGeom g;
    if (!bw_gdn_geom(p, n_p, "q_len", &g)) return RAD_E_UNSUPPORTED;
    const int64_t sl = g.width - 2 + g.M;
    OpdList o;
    o.t(g.D, { g.S * g.M, g.conv_dim });
    o.t(g.D, { g.conv_dim, g.width });
    o.skip();
    o.t(g.D, { g.S, g.conv_dim, sl });
    o.t_idx({ g.S, g.M }, g.S, -1, 0);
    o.t_idx({ g.S }, 0, 1, 0);
    o.t_idx({ g.S + 1 }, 0, -1, RAD_OPD_F_IDX_CU);
    o.t(g.D, { g.S * g.M, g.Hk, g.hk });
    o.t(g.D, { g.S * g.M, g.Hk, g.hk });
    o.t(g.D, { g.S * g.M, g.Hv, g.hv });
    return o.finish(operand, out);
}

int bw_shape_gdn_conv_update_tree(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    if (operand < 10) return bw_shape_gdn_conv_update(p, n_p, operand, out);
    BwGdnGeom g;
    if (!bw_gdn_geom(p, n_p, "q_len", &g) || operand != 10) return RAD_E_UNSUPPORTED;
    OpdList o;
    o.t_idx({ g.S * g.M }, 0, -2, 0);
    return o.finish(0, out);
}

int bw_shape_gdn_kkt_solve(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    BwGdnGeom g;
    if (!bw_gdn_geom(p, n_p, "M", &g)) return RAD_E_UNSUPPORTED;
    OpdList o;
    o.t(g.D, { g.M, g.Hk, g.hk }, RAD_FILL_UNIT_ROW, 0);
    o.t(RAD_F32, { g.M, g.Hv }, RAD_FILL_SIGMOID, 0);
    o.t(RAD_F32, { g.M, g.Hv }, RAD_FILL_GATE_CUMSUM, 0, -1, 0, g.chunk);
    o.t_idx({ g.S + 1 }, 0, -1, RAD_OPD_F_IDX_CU);
    o.t(g.D, { g.M, g.Hv, g.chunk }, RAD_FILL_TRI_LOWER, 0, -1, 0, g.chunk);
    return o.finish(operand, out);
}

int bw_shape_gdn_chunk_scan(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    BwGdnGeom g;
    if (!bw_gdn_geom(p, n_p, "M", &g)) return RAD_E_UNSUPPORTED;
    OpdList o;
    o.t(g.D, { g.M, g.Hk, g.hk });
    o.t(g.D, { g.M, g.Hk, g.hk }, RAD_FILL_UNIT_ROW, 0);
    o.t(g.D, { g.M, g.Hv, g.hv });
    o.t(g.D, { g.M, g.Hv, g.chunk }, RAD_FILL_TRI_LOWER, 0, -1, 0, g.chunk);
    o.t(RAD_F32, { g.M, g.Hv }, RAD_FILL_GATE_CUMSUM, 0, -1, 0, g.chunk);
    o.t(RAD_F32, { g.M, g.Hv }, RAD_FILL_SIGMOID, 0);
    o.t(RAD_F32, { g.S, g.Hv, g.hv, g.hk });
    o.t_idx({ g.S + 1 }, 0, -1, RAD_OPD_F_IDX_CU);
    o.t(g.D, { g.M, g.Hv, g.hv });
    o.t(RAD_F32, { g.S, g.Hv, g.hv, g.hk });
    o.t_idx({ g.S }, g.S, -1, RAD_OPD_F_IDX_UNIQUE);
    return o.finish(operand, out);
}

int bw_shape_gdn_recurrent(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    BwGdnGeom g;
    if (!bw_gdn_geom(p, n_p, "q_len", &g)) return RAD_E_UNSUPPORTED;
    const int64_t T = g.S * g.M;
    OpdList o;
    o.t(g.D, { T, g.Hk, g.hk });
    o.t(g.D, { T, g.Hk, g.hk });
    o.t(g.D, { T, g.Hv, g.hv });
    o.t(g.D, { T, g.Hv });
    o.t(g.D, { T, g.Hv });
    o.t(RAD_F32, { g.Hv });
    o.t(RAD_F32, { g.Hv });
    if (!bw_gdn_state(p, n_p, g, o)) return RAD_E_UNSUPPORTED;
    o.t_idx({ g.S + 1 }, 0, -1, RAD_OPD_F_IDX_CU);
    o.t(g.D, { T, g.Hv, g.hv });
    o.t(RAD_F32, { g.hv });
    o.t(g.D, { T, g.Hv, g.hv });
    o.skip();
    o.skip();
    return o.finish(operand, out);
}

int bw_shape_gdn_recurrent_tree(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    if (operand < 16) return bw_shape_gdn_recurrent(p, n_p, operand, out);
    BwGdnGeom g;
    if (!bw_gdn_geom(p, n_p, "q_len", &g) || operand != 16) return RAD_E_UNSUPPORTED;
    OpdList o;
    if (!bw_gdn_state(p, n_p, g, o)) return RAD_E_UNSUPPORTED;
    OpdList tp;
    tp.t_idx({ g.S * g.M }, 0, -2, 0);
    return tp.finish(0, out);
}

int bw_shape_gdn_conv_rec(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    BwGdnGeom g;
    if (!bw_gdn_geom(p, n_p, "q_len", &g)) return RAD_E_UNSUPPORTED;
    const int64_t T = g.S * g.M, sl = g.width - 2 + g.M;
    OpdList o;
    o.t(g.D, { T, g.conv_dim });
    o.t(g.D, { g.conv_dim, g.width });
    o.skip();
    o.t(g.D, { g.S, g.conv_dim, sl });
    o.t_idx({ g.S }, g.S, -1, RAD_OPD_F_IDX_UNIQUE);
    o.t(g.D, { T, g.Hv });
    o.t(g.D, { T, g.Hv });
    o.t(RAD_F32, { g.Hv });
    o.t(RAD_F32, { g.Hv });
    if (!bw_gdn_state(p, n_p, g, o)) return RAD_E_UNSUPPORTED;
    o.t_idx({ g.S + 1 }, 0, -1, RAD_OPD_F_IDX_CU);
    o.t(g.D, { T, g.Hv, g.hv });
    o.t(RAD_F32, { g.hv });
    o.t(g.D, { T, g.Hv, g.hv });
    o.skip();
    o.skip();
    return o.finish(operand, out);
}

int bw_shape_gdn_conv_rec_tree(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    if (operand < 18) return bw_shape_gdn_conv_rec(p, n_p, operand, out);
    BwGdnGeom g;
    if (!bw_gdn_geom(p, n_p, "q_len", &g) || operand != 18) return RAD_E_UNSUPPORTED;
    OpdList o;
    if (!bw_gdn_state(p, n_p, g, o)) return RAD_E_UNSUPPORTED;
    OpdList tp;
    tp.t_idx({ g.S * g.M }, 0, -2, 0);
    return tp.finish(0, out);
}

int bw_shape_gdn_gated_rmsnorm(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), ch = gi(p, n_p, "channels", 0);
    if (M <= 0 || ch <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    OpdList o;
    o.t(D, { M, ch });
    o.t(D, { M, ch });
    o.t(RAD_F32, { ch });
    o.t(D, { M, ch });
    return o.finish(operand, out);
}

#ifdef RAD_OMNI_ONLY
int bw_shape_recurrent_state_edit(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t L = gi(p, n_p, "n_layers", 0);
    const int64_t H = gi(p, n_p, "n_head", 0);
    const int64_t V = gi(p, n_p, "head_v", 0);
    const int64_t K = gi(p, n_p, "head_k", 0);
    if (L <= 0 || H <= 0 || V <= 0 || K <= 0) return RAD_E_UNSUPPORTED;
    OpdList o;
    o.t(RAD_F32, { L, H, V, K });
    o.t(RAD_F32, { L, H, V, K });
    o.t(RAD_F32, { L, H, K });
    return o.finish(operand, out);
}
#endif

int bw_shape_conv1d_dw(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), C = gi(p, n_p, "n", 0), K = gi(p, n_p, "k", 0);
    const int64_t cdiv = gi(p, n_p, "cu_div", 1);
    if (gi(p, n_p, "dil", 1) != 1 || gi(p, n_p, "causal", 1) != 1)
        return RAD_E_UNSUPPORTED;
    if (M <= 0 || C <= 0 || K <= 0 || cdiv <= 0 || M % cdiv) return RAD_E_UNSUPPORTED;
    OpdList o;
    o.t(D, { M / cdiv, C });
    o.t(D, { C, 1, K });
    o.t_idx({ 2 }, 0, -1, RAD_OPD_F_IDX_CU);
    o.t(D, { M / cdiv, C });
    o.skip();
    return o.finish(operand, out);
}

int bw_shape_router_topk(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), ne = gi(p, n_p, "n_expert", 0), k = gi(p, n_p, "top_k", 0);
    if (M <= 0 || ne <= 0 || k <= 0 || k > ne) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    OpdList o;
    o.t(D, { M, ne });
    o.t(RAD_I32, { M, k });
    o.t(D, { M, k });
    return o.finish(operand, out);
}

int bw_shape_router_sigmoid(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), ne = gi(p, n_p, "n_expert", 0), k = gi(p, n_p, "top_k", 0);
    if (M < 1 || ne < 1 || ne > 512 || k < 1 || k > ne) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    OpdList o;
    o.t(D, { M, ne });
    o.t(RAD_F32, { ne });
    o.t_idx({ M, k }, ne, -1, 0);
    o.t(D, { M, k });
    return o.finish(operand, out);
}

int bw_shape_router_sigmoid_group(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), ne = gi(p, n_p, "n_expert", 0), k = gi(p, n_p, "top_k", 0);
    const int64_t ng = gi(p, n_p, "n_group", 0), kg = gi(p, n_p, "topk_group", 0);
    if (M < 1 || ne < 1 || ne > 512 || k < 1 || ng < 1 || ne % ng || ne / ng < 2 ||
        kg < 1 || kg > ng || k > kg * (ne / ng))
        return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    OpdList o;
    o.t(D, { M, ne });
    o.t(RAD_F32, { ne });
    o.t_idx({ M, k }, ne, -1, 0);
    o.t(D, { M, k });
    return o.finish(operand, out);
}

int bw_shape_moe_scatter(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), ne = gi(p, n_p, "n_expert", 0), k = gi(p, n_p, "top_k", 0);
    if (M <= 0 || ne <= 0 || k <= 0) return RAD_E_UNSUPPORTED;
    OpdList o;
    o.t_idx({ M, k }, ne, -1, 0);
    o.t(RAD_I32, { M * k });
    o.t(RAD_I32, { ne + 1 });
    o.t(RAD_I32, { ne });
    return o.finish(operand, out);
}

int bw_shape_router_topk_scatter(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), ne = gi(p, n_p, "n_expert", 0), k = gi(p, n_p, "top_k", 0);
    const int64_t nl = gi(p, n_p, "n_local", ne);
    if (M <= 0 || ne <= 0 || k <= 0 || k > ne || nl <= 0 || nl > ne) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    OpdList o;
    o.t(D, { M, ne });
    o.t(RAD_I32, { M, k });
    o.t(D, { M, k });
    o.t(RAD_I32, { M * k });
    o.t(RAD_I32, { nl + 1 });
    o.t(RAD_I32, { nl });
    return o.finish(operand, out);
}

int bw_shape_router_gemm_scatter(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), K = gi(p, n_p, "K", 0);
    const int64_t ne = gi(p, n_p, "n_expert", 0), k = gi(p, n_p, "top_k", 0);
    const int64_t nl = gi(p, n_p, "n_local", ne);
    if (M <= 0 || K <= 0 || ne <= 0 || k <= 0 || k > ne || nl <= 0 || nl > ne)
        return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    OpdList o;
    o.t(D, { M, K });
    o.t(D, { ne, K });
    o.t(D, { 1, K });
    o.t(D, { M, ne });
    o.t(RAD_I32, { M, k });
    o.t(D, { M, k });
    o.t(RAD_I32, { M * k });
    o.t(RAD_I32, { nl + 1 });
    o.t(RAD_I32, { nl });
    o.t(D, { M, 1 });
    return o.finish(operand, out);
}

int bw_shape_moe_gather(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0), k = gi(p, n_p, "top_k", 0);
    if (M <= 0 || n <= 0 || k <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    OpdList o;
    o.t(D, { M * k, n });
    o.t(D, { M, k });
    o.t_idx({ M * k }, M * k, -1, RAD_OPD_F_IDX_UNIQUE);
    o.t(D, { M, n });
    o.t(D, { M });
    o.t(D, { M, n });
    return o.finish(operand, out);
}

static inline bool bw_sorted_a(const RadParam* p, int n_p) {
    const char* s = gs(p, n_p, "a_order");
    return s && std::strcmp(s, "sorted") == 0;
}

int bw_shape_moe_gemm(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), N = gi(p, n_p, "N", 0), K = gi(p, n_p, "K", 0);
    const int64_t ne = gi(p, n_p, "n_expert", 0), k = gi(p, n_p, "top_k", 0);
    if (M <= 0 || N <= 0 || K <= 0 || ne <= 0 || k <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    const int64_t AR = bw_sorted_a(p, n_p) ? M * k : M;
    OpdList o;
    o.t(D, { AR, K });
    o.t(D, { ne, N, K });
    o.t_idx({ M * k }, M * k, -1, RAD_OPD_F_IDX_UNIQUE);
    o.t_idx({ ne + 1 }, M * k + 1, -1, RAD_OPD_F_IDX_PREFIX);
    o.t(D, { M * k, N });
    return o.finish(operand, out);
}

int bw_shape_moe_gemm_q(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M  = gi(p, n_p, "M", 0);
    const int64_t N0 = gi(p, n_p, "N", 0), K0 = gi(p, n_p, "K", 0);
    const int64_t N1 = gi(p, n_p, "N_odd", N0), K1 = gi(p, n_p, "K_odd", K0);
    const int64_t ne = gi(p, n_p, "n_expert", 0), k = gi(p, n_p, "top_k", 0);
    int64_t g = gi(p, n_p, "group", 128);
    if (M <= 0 || N0 <= 0 || K0 <= 0 || N1 <= 0 || K1 <= 0 || ne <= 0 || k <= 0 || g <= 0)
        return RAD_E_UNSUPPORTED;
    const int64_t N = (N0 > N1) ? N0 : N1, K = (K0 > K1) ? K0 : K1;
    const int64_t ne0 = (ne + 1) / 2, ne1 = ne / 2;
    const int64_t ag = gi(p, n_p, "a_group", g) > 0 ? gi(p, n_p, "a_group", g) : g;
    const char* dk = gs(p, n_p, "dtype");
    const bool is_i8 = dk && (!std::strcmp(dk, "i8a8") || !std::strcmp(dk, "i8a8h") || !std::strcmp(dk, "iqr"));
    const bool is_w4 = dk && !std::strcmp(dk, "w4a8");
    const bool is_mx = dk && !std::strcmp(dk, "mxfp4a8");
    const uint32_t adt = (is_i8 || is_w4) ? static_cast<uint32_t>(RAD_I8) : static_cast<uint32_t>(RAD_F8E4M3);
    const uint32_t wdt = is_mx ? static_cast<uint32_t>(RAD_FP4E2M1)
                       : (is_w4 ? static_cast<uint32_t>(RAD_I4)
                       : (is_i8 ? static_cast<uint32_t>(RAD_I8) : static_cast<uint32_t>(RAD_F8E4M3)));
    const uint32_t sdt = (dk && !std::strcmp(dk, "fp8a8f32")) ? static_cast<uint32_t>(RAD_F32) : static_cast<uint32_t>(RAD_BF16);
    const int64_t rblk = (is_i8 || is_w4) ? 1 : g;
    const int64_t AR = bw_sorted_a(p, n_p) ? M * k : M;
    OpdList o;
    o.t(adt, { AR, K });
    o.t(RAD_F32, { AR, (K + ag - 1) / ag });
    o.t(wdt, { ne0, N0, K0 });
    if (is_mx) o.t(RAD_U8, { ne0, N0, (K0 + 31) / 32 }, RAD_FILL_INDEX, 0, 127, 0);
    else       o.t(sdt, { ne0, (N0 + rblk - 1) / rblk, (K0 + g - 1) / g });
    o.t_idx({ M * k }, M * k, -1, RAD_OPD_F_IDX_UNIQUE);
    o.t_idx({ ne + 1 }, M * k + 1, -1, RAD_OPD_F_IDX_PREFIX);
    o.t(wdt, { ne1, N1, K1 });
    if (is_mx) o.t(RAD_U8, { ne1, N1, (K1 + 31) / 32 }, RAD_FILL_INDEX, 0, 127, 0);
    else       o.t(sdt, { ne1, (N1 + rblk - 1) / rblk, (K1 + g - 1) / g });
    o.t(RAD_BF16, { M * k, N });
    o.skip();
    return o.finish(operand, out);
}

int bw_shape_moe_gemm_q_mod4(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M  = gi(p, n_p, "M", 0);
    const int64_t N0 = gi(p, n_p, "N", 0), K0 = gi(p, n_p, "K", 0);
    const int64_t Nq[4] = { N0, gi(p, n_p, "N_1", N0), gi(p, n_p, "N_2", N0), gi(p, n_p, "N_3", N0) };
    const int64_t Kq[4] = { K0, gi(p, n_p, "K_1", K0), gi(p, n_p, "K_2", K0), gi(p, n_p, "K_3", K0) };
    const int64_t ne = gi(p, n_p, "n_expert", 0), k = gi(p, n_p, "top_k", 0);
    int64_t g = gi(p, n_p, "group", 128);
    if (M <= 0 || ne <= 0 || k <= 0 || g <= 0) return RAD_E_UNSUPPORTED;
    int64_t N = 0, K = 0;
    for (int q = 0; q < 4; ++q) {
        if (Nq[q] <= 0 || Kq[q] <= 0) return RAD_E_UNSUPPORTED;
        if (Nq[q] > N) N = Nq[q];
        if (Kq[q] > K) K = Kq[q];
    }
    const int64_t ag = gi(p, n_p, "a_group", g) > 0 ? gi(p, n_p, "a_group", g) : g;
    const char* dk = gs(p, n_p, "dtype");
    const bool is_i8 = dk && (!std::strcmp(dk, "i8a8") || !std::strcmp(dk, "i8a8h") || !std::strcmp(dk, "iqr"));
    const bool is_mx = dk && !std::strcmp(dk, "mxfp4a8");
    const uint32_t adt = is_i8 ? static_cast<uint32_t>(RAD_I8) : static_cast<uint32_t>(RAD_F8E4M3);
    const uint32_t wdt = is_mx ? static_cast<uint32_t>(RAD_FP4E2M1)
                       : (is_i8 ? static_cast<uint32_t>(RAD_I8) : static_cast<uint32_t>(RAD_F8E4M3));
    const uint32_t sdt = (dk && !std::strcmp(dk, "fp8a8f32")) ? static_cast<uint32_t>(RAD_F32)
                                                               : static_cast<uint32_t>(RAD_BF16);
    const int64_t rblk = is_i8 ? 1 : g;
    const int64_t AR = bw_sorted_a(p, n_p) ? M * k : M;
    OpdList o;
    auto cls = [&](int q) {
        const int64_t nq = (ne + 3 - q) / 4;
        o.t(wdt, { nq, Nq[q], Kq[q] });
        if (is_mx) o.t(RAD_U8, { nq, Nq[q], (Kq[q] + 31) / 32 }, RAD_FILL_INDEX, 0, 127, 0);
        else       o.t(sdt, { nq, (Nq[q] + rblk - 1) / rblk, (Kq[q] + g - 1) / g });
    };
    o.t(adt, { AR, K });
    o.t(RAD_F32, { AR, (K + ag - 1) / ag });
    cls(0);
    o.t_idx({ M * k }, M * k, -1, RAD_OPD_F_IDX_UNIQUE);
    o.t_idx({ ne + 1 }, M * k + 1, -1, RAD_OPD_F_IDX_PREFIX);
    cls(1);
    cls(2);
    cls(3);
    o.t(RAD_BF16, { M * k, N });
    o.skip();
    return o.finish(operand, out);
}

/* ================================================================== Wave B2A shape hooks */

int bw_shape_gemm_nt_bias(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), N = gi(p, n_p, "N", 0), K = gi(p, n_p, "K", 0);
    if (M <= 0 || N <= 0 || K <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    OpdList o;
    o.t(D, { M, K });
    o.t(D, { N, K });
    o.t(D, { N });
    o.skip();
    o.t(D, { M, N });
    return o.finish(operand, out);
}

int bw_shape_gemm_nt_f32(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), N = gi(p, n_p, "N", 0), K = gi(p, n_p, "K", 0);
    if (M <= 0 || N <= 0 || K <= 0) return RAD_E_UNSUPPORTED;
    const char* wd = gs(p, n_p, "w_dtype");
    const uint32_t wdt = (wd && std::strcmp(wd, "bf16") == 0) ? RAD_BF16 : RAD_F32;
    OpdList o;
    o.t(RAD_BF16, { M, K });
    o.t(wdt, { N, K });
    o.t(RAD_F32, { M, N });
    return o.finish(operand, out);
}

int bw_shape_quant_act_fp8(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0), g0 = gi(p, n_p, "group", 0);
    if (M <= 0 || n <= 0) return RAD_E_UNSUPPORTED;
    const int64_t g = (g0 <= 0 || g0 > n) ? n : g0;
    const uint32_t D = act_dt(p, n_p);
    OpdList o;
    o.t(D, { M, n });
    o.t(RAD_F8E4M3, { M, n });
    o.t(RAD_F32, { M, (n + g - 1) / g });
    return o.finish(operand, out);
}

int bw_shape_rmsnorm_quant_fp8(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0), g0 = gi(p, n_p, "group", 0);
    if (M <= 0 || n <= 0) return RAD_E_UNSUPPORTED;
    const int64_t g = (g0 <= 0 || g0 > n) ? n : g0;
    const uint32_t D = act_dt(p, n_p);
    OpdList o;
    o.t(D, { M, n });
    o.skip();
    o.t(D, { n });
    o.t(RAD_F8E4M3, { M, n });
    o.t(RAD_F32, { M, (n + g - 1) / g });
    o.skip();
    return o.finish(operand, out);
}

int bw_shape_gated_quant_fp8(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0), g0 = gi(p, n_p, "group", 0);
    if (gf(p, n_p, "gate_cap", 0.0) != 0.0 || gf(p, n_p, "up_cap", 0.0) != 0.0 ||
        gi(p, n_p, "ue8m0", 0) != 0)
        return RAD_E_UNSUPPORTED;
    if (M <= 0 || n <= 0) return RAD_E_UNSUPPORTED;
    const int64_t g = (g0 <= 0 || g0 > n) ? n : g0;
    const uint32_t D = act_dt(p, n_p);
    OpdList o;
    o.t(D, { M, 2 * n });
    o.t(RAD_F8E4M3, { M, n });
    o.t(RAD_F32, { M, (n + g - 1) / g });
    o.skip();
    return o.finish(operand, out);
}

int bw_shape_gate_quant_fp8(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0), g0 = gi(p, n_p, "group", 0);
    if (M <= 0 || n <= 0) return RAD_E_UNSUPPORTED;
    const int64_t g = (g0 <= 0 || g0 > n) ? n : g0;
    const uint32_t D = act_dt(p, n_p);
    OpdList o;
    o.t(D, { M, n });
    o.t(D, { M, n });
    o.t(RAD_F8E4M3, { M, n });
    o.t(RAD_F32, { M, (n + g - 1) / g });
    o.t(D, { M, n });
    return o.finish(operand, out);
}

int bw_shape_rmsnorm_quant_i8(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    if (M <= 0 || n <= 0 || (n % 16) != 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    OpdList o;
    o.t(D, { M, n });
    o.skip();
    o.t(D, { n });
    o.t(RAD_I8, { M, n });
    o.t(RAD_F32, { M, 1 });
    o.skip();
    o.skip();
    o.skip();
    return o.finish(operand, out);
}

int bw_shape_rmsnorm_quant_i8g(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    if (M <= 0 || n <= 0 || (n % 128) != 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    OpdList o;
    o.t(D, { M, n });
    o.skip();
    o.t(D, { n });
    o.t(RAD_I8, { M, n });
    o.t(RAD_F32, { M, n / 128 });
    o.skip();
    o.skip();
    o.skip();
    return o.finish(operand, out);
}

int bw_shape_gelu_mul_quant_i8(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    if (M <= 0 || n <= 0 || (n % 16) != 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    OpdList o;
    o.t(D, { M, 2 * n });
    o.t(RAD_I8, { M, n });
    o.t(RAD_F32, { M, 1 });
    o.skip();
    return o.finish(operand, out);
}

int bw_shape_gelu_mul_quant_i8g(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    if (M <= 0 || n <= 0 || (n % 128) != 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    OpdList o;
    o.t(D, { M, 2 * n });
    o.t(RAD_I8, { M, n });
    o.t(RAD_F32, { M, n / 128 });
    o.skip();
    return o.finish(operand, out);
}

int bw_shape_gemm_nt_q_gated(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), N = gi(p, n_p, "N", 0), K = gi(p, n_p, "K", 0);
    const int64_t group = gi(p, n_p, "group", 0);
    const char* q = gs(p, n_p, "dtype");
    const bool a8 = q && std::strcmp(q, "fp8a8") == 0;
    const bool mx = q && std::strcmp(q, "mxfp4a8") == 0;
    if ((!a8 && !mx) || M <= 0 || N <= 0 || K <= 0 || group <= 0 || (N & 1) || (mx && (K % 32) != 0))
        return RAD_E_UNSUPPORTED;
    const int64_t n  = N / 2;
    const int64_t kb = (K + group - 1) / group;
    const int64_t nb = (N + group - 1) / group;
    const int64_t ng = (n + group - 1) / group;
    OpdList o;
    o.t(RAD_F8E4M3, { M, K });
    o.t(RAD_F32, { M, kb });
    if (mx) {
        o.t(RAD_FP4E2M1, { N, K });
        o.t(RAD_U8, { N, (K + 31) / 32 }, RAD_FILL_INDEX, 0, 127);
    } else {
        o.t(RAD_F8E4M3, { N, K });
        o.t(RAD_BF16, { nb, kb });
    }
    o.t(RAD_F8E4M3, { M, n });
    o.t(RAD_F32, { M, ng });
    o.t(RAD_BF16, { M, n });
    return o.finish(operand, out);
}

int bw_shape_embed_lookup_q(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), ne = gi(p, n_p, "n_embd", 0), nv = gi(p, n_p, "n_vocab", 0);
    if (M <= 0 || ne <= 0 || nv <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    OpdList o;
    o.t_idx({ M }, nv);
    o.t(RAD_F8E4M3, { nv, ne });
    o.t(RAD_BF16, { 1 });
    o.t(D, { M, ne });
    o.skip();
    return o.finish(operand, out);
}

int bw_shape_ple_gate(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0), hc = gi(p, n_p, "hc", 0);
    if (M <= 0 || n <= 0 || hc <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    const int64_t hn = hc * n;
    OpdList o;
    o.t(D, { M, hn });
    o.t(D, { M, hn });
    o.t(D, { M, n });
    o.t(D, { hn });
    o.t(D, { hn });
    o.t(D, { hn });
    o.t(D, { M, hn });
    o.t(D, { M, hn });
    return o.finish(operand, out);
}

int bw_shape_ple_conv(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    const int64_t wid = gi(p, n_p, "width", 0), dil = gi(p, n_p, "dilation", 1);
    if (M <= 0 || n <= 0 || wid <= 0 || dil <= 0) return RAD_E_UNSUPPORTED;
    const int64_t hist = (wid - 1) * dil;
    const uint32_t D = act_dt(p, n_p);
    OpdList o;
    o.t(D, { M, n });
    o.t(D, { n, wid });
    o.t(D, { 1, n, hist > 0 ? hist : 1 });
    o.t_idx({ 2 }, 0, -1, RAD_OPD_F_IDX_CU);
    o.skip();
    o.skip();
    o.skip();
    o.skip();
    o.t(D, { M, n });
    return o.finish(operand, out);
}

int bw_shape_ngram_ids(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), h = gi(p, n_p, "heads", 0), ng = gi(p, n_p, "ngram", 0);
    if (M <= 0 || h <= 0 || ng < 2 || ng > 8 || (h % (ng - 1)) != 0) return RAD_E_UNSUPPORTED;
    OpdList o;
    o.t_idx({ M }, 1024);
    o.t_idx({ 1, ng - 1 }, 1024);
    o.t_idx({ 2 }, 0, -1, RAD_OPD_F_IDX_CU);
    o.t(RAD_I64, { ng }, RAD_FILL_INDEX, 1024, 1);
    o.t(RAD_I64, { h },  RAD_FILL_INDEX, 1024, 1024);
    o.t(RAD_I64, { h },  RAD_FILL_INDEX, 1024, 0);
    o.skip();
    o.skip();
    o.skip();
    o.t(RAD_I32, { M, h });
    o.skip();
    return o.finish(operand, out);
}

int bw_shape_grid_embed(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0), side = gi(p, n_p, "side", 0);
    if (M <= 0 || n <= 0 || side <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    OpdList o;
    o.t(D, { M, n });
    o.t(D, { side * side, n });
    o.t_idx({ 4, M }, side);
    return o.finish(operand, out);
}

int bw_shape_grid_embed_hw(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0), side = gi(p, n_p, "side", 0);
    const int64_t npre = gi(p, n_p, "n_prefix", 0);
    if (M <= 0 || n <= 0 || side <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    OpdList o;
    o.t(D, { M, n });
    o.t(D, { side * side, n });
    o.t_idx({ 4, M }, side);
    if (npre > 0) o.t(D, { npre, n });
    else          o.skip();
    return o.finish(operand, out);
}

int bw_shape_pool_rows(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t n = gi(p, n_p, "n", 0), k = gi(p, n_p, "k", 0);
    int64_t M = gi(p, n_p, "M", 0);
    if (k > 0) M -= M % k;
    if (M <= 0 || n <= 0 || k <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    OpdList o;
    o.t(D, { M, n });
    o.t(D, { M / k, n });
    return o.finish(operand, out);
}

int bw_shape_pool_cols(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0), k = gi(p, n_p, "k", 0);
    if (M <= 0 || n <= 0 || k <= 0 || (n % k) != 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    OpdList o;
    o.t(D, { M, n });
    o.t(D, { M, n / k });
    return o.finish(operand, out);
}

int bw_shape_iota(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0);
    if (M <= 0) return RAD_E_UNSUPPORTED;
    OpdList o;
    o.t(RAD_I32, { M });
    return o.finish(operand, out);
}

int bw_shape_attn_paged_tree(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    if (operand < 8) return bw_shape_attn_paged(p, n_p, operand, out);
    if (operand != 8) return RAD_E_UNSUPPORTED;
    const int64_t ql = gi(p, n_p, "q_len", 1);
    if (ql <= 0 || ql > 64) return RAD_E_UNSUPPORTED;
    OpdList o;
    o.t_idx({ ql }, 0, -2, 0);
    return o.finish(0, out);
}

int bw_shape_attn_dense(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), hd = gi(p, n_p, "head_dim", 0), gqa = gi(p, n_p, "gqa", 1);
    if (M <= 0 || hd <= 0 || gqa <= 0 || gi(p, n_p, "cu_div", 1) != 1) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    const int64_t kvh = 2, qh = kvh * gqa;
    OpdList o;
    o.t(D, { M, qh, hd });
    o.t(D, { M, kvh, hd });
    o.t(D, { M, kvh, hd });
    o.t_idx({ 2 }, 0, -1, RAD_OPD_F_IDX_CU);
    o.t(D, { M, qh, hd });
    return o.finish(operand, out);
}

int bw_shape_mla_project(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), h = gi(p, n_p, "heads", 0);
    const int64_t d = gi(p, n_p, "head_dim", 0), l = gi(p, n_p, "latent_dim", 0);
    const char* mode = gs(p, n_p, "mode");
    if (M <= 0 || h <= 0 || d <= 0 || l <= 0 || !mode) return RAD_E_UNSUPPORTED;
    const bool absorb = (std::strcmp(mode, "absorb") == 0);
    const int64_t ws = gi(p, n_p, "w_stride", 2 * d);
    OpdList o;
    o.t(RAD_BF16, { M, h, absorb ? d : l });
    o.t(RAD_BF16, { h * ws, l });
    o.t(RAD_BF16, { M, h, absorb ? l : d });
    return o.finish(operand, out);
}

int bw_shape_mla_attn(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), d = gi(p, n_p, "latent_dim", 0);
    const int64_t h = gi(p, n_p, "heads", 0), blk = gi(p, n_p, "blocks", 0), bs = gi(p, n_p, "block_size", 0);
    if (M <= 0 || d <= 0 || h <= 0 || blk <= 0 || bs <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    const uint32_t kdt_raw = rad_param_getdt(p, n_p, "kv_dtype");
    const uint32_t KDT = (kdt_raw != RAD_DT_INVALID) ? kdt_raw : D;
    if (KDT == static_cast<uint32_t>(RAD_I8) || bw_is_rot_kv_dt(KDT))
        return RAD_E_UNSUPPORTED;  /* inline scales cannot be drawn at random; rotated KV unsupported for MLA */
    OpdList o;
    o.t(D, { M, h, d });
    o.t(KDT, { blk, 1, bs, d });
    o.t_idx({ M, blk }, blk);
    o.t_idx({ M }, blk * bs + 1);
    o.t(D, { M, h, d });
    return o.finish(operand, out);
}

int bw_shape_mla_attn_sparse(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), h = gi(p, n_p, "heads", 0);
    const int64_t L = gi(p, n_p, "latent_dim", 0), R = gi(p, n_p, "rope_dim", 0);
    const int64_t bs = gi(p, n_p, "block_size", 0);
    if (M <= 0 || h <= 0 || L <= 0 || R < 0 || bs <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    const uint32_t kdt_raw = rad_param_getdt(p, n_p, "kv_dtype");
    const uint32_t KDT = (kdt_raw != RAD_DT_INVALID) ? kdt_raw : D;
    if (KDT == static_cast<uint32_t>(RAD_I8) || bw_is_rot_kv_dt(KDT))
        return RAD_E_UNSUPPORTED;
    OpdList o;
    o.t(D, { M, h, L });
    if (R > 0) o.t(D, { M, h, R });
    else       o.skip();
    o.t(KDT, { 4, 1, bs, L + R });
    o.t_idx({ M, 16 }, 4 * bs);
    o.t_idx({ M }, 17);
    o.skip();
    o.t(D, { M, h, L });
    return o.finish(operand, out);
}

int bw_shape_qsa_block_key(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0), ratio = gi(p, n_p, "ratio", 0);
    if (M <= 0 || n <= 0 || ratio <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    OpdList o;
    o.t(D, { M * ratio, n });
    o.t(D, { n });
    o.skip();
    o.t_idx({ M }, M * ratio);
    o.t(D, { M, n });
    return o.finish(operand, out);
}

int bw_shape_qsa_score(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0), h = gi(p, n_p, "heads", 0);
    const int64_t nb = gi(p, n_p, "blocks", 0), seqs = gi(p, n_p, "seqs", 0);
    if (M <= 0 || n <= 0 || h <= 0 || nb <= 0 || seqs <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    OpdList o;
    o.t(D, { M, h * n });
    o.t(D, { nb, n });
    o.t_idx({ seqs, nb }, nb);
    o.t_idx({ seqs + 1 }, 0, -1, RAD_OPD_F_IDX_CU);
    o.t_idx({ seqs }, nb + 1);
    o.t(RAD_F32, { M, nb });
    return o.finish(operand, out);
}

int bw_shape_qsa_select(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), nb = gi(p, n_p, "blocks", 0);
    const int64_t topk = gi(p, n_p, "topk", 0), seqs = gi(p, n_p, "seqs", 0);
    if (M <= 0 || nb <= 0 || topk <= 0 || seqs <= 0) return RAD_E_UNSUPPORTED;
    OpdList o;
    o.t(RAD_F32, { M, nb });
    o.t_idx({ seqs, nb }, nb);
    o.t_idx({ seqs }, nb + 1);
    o.t_idx({ M }, nb * 16);
    o.t_idx({ seqs + 1 }, 0, -1, RAD_OPD_F_IDX_CU);
    o.t(RAD_I32, { M, topk + 1 });
    o.t(RAD_I32, { M });
    o.t(RAD_I32, { M });
    return o.finish(operand, out);
}

int bw_shape_qsa_tail_store(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    const int64_t ring = gi(p, n_p, "ring", 0), seqs = gi(p, n_p, "seqs", 0);
    if (M <= 0 || n <= 0 || ring <= 0 || seqs <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    OpdList o;
    o.t(D, { M, n });
    o.t_idx({ M }, ring * 4);
    o.t_idx({ seqs + 1 }, 0, -1, RAD_OPD_F_IDX_CU);
    o.t(D, { seqs, 1, ring, n });
    o.t_idx({ seqs }, seqs, -1, RAD_OPD_F_IDX_UNIQUE);
    return o.finish(operand, out);
}

int bw_shape_qsa_work(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    const int64_t ratio = gi(p, n_p, "ratio", 0), ring = gi(p, n_p, "ring", 0);
    const int64_t seqs = gi(p, n_p, "seqs", 0), work = gi(p, n_p, "work", 0);
    if (M <= 0 || n <= 0 || ratio <= 0 || ring < ratio || seqs <= 0 || work < seqs)
        return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    OpdList o;
    o.t(D, { M, n });
    o.t_idx({ M }, 0, ratio - 1, 0);
    o.t_idx({ seqs + 1 }, 0, -1, RAD_OPD_F_IDX_CU);
    o.t(D, { seqs, 1, ring, n });
    o.t_idx({ seqs }, seqs, -1, RAD_OPD_F_IDX_UNIQUE);
    o.t_idx({ seqs, work + 1 }, work + 1);
    o.skip();
    o.t(D, { work * ratio, n });
    o.t(RAD_I32, { work });
    o.t(RAD_I32, { work });
    o.t(RAD_I32, { seqs });
    return o.finish(operand, out);
}

/* ================================================================== Wave B2B shape hooks */

int bw_shape_attn_paged_sink(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    if (operand < 7)  return bw_shape_attn_paged(p, n_p, operand, out);
    if (operand == 8) return bw_shape_attn_paged(p, n_p, 7, out);
    if (operand != 7 || !out) return RAD_E_SHAPE;
    const int64_t gqa = gi(p, n_p, "gqa", 1);
    const int64_t nh  = gi(p, n_p, "n_head", gqa);
    if (nh <= 0) return RAD_E_UNSUPPORTED;
    std::memset(out, 0, sizeof *out);
    out->fill      = static_cast<uint32_t>(RAD_FILL_NORMAL);
    out->idx_const = -1;
    out->dtype     = static_cast<uint32_t>(RAD_F32);
    out->rank      = 1;
    out->shape[0]  = nh;
    return RAD_OK;
}

static int bw_shape_markov_common(const RadParam* p, int n_p, int operand, RadOpdDesc* out, uint32_t ldt) {
    const int64_t M = gi(p, n_p, "M", 0), steps = gi(p, n_p, "steps", 0);
    const int64_t R = gi(p, n_p, "rank", 0), nv = gi(p, n_p, "n_vocab", 0);
    const int64_t astr = gi(p, n_p, "anchor_stride", 1);
    if (M <= 0 || steps <= 0 || R <= 0 || nv <= 0 || astr <= 0) return RAD_E_UNSUPPORTED;
    const int64_t tiles = (nv + 63) / 64;
    OpdList o;
    o.t(ldt, { M * steps, nv });
    o.t_idx({ M * astr }, nv);
    o.t(RAD_BF16, { nv, R });
    o.t(RAD_BF16, { nv, R });
    o.t(RAD_F32, { M, tiles });
    o.t_idx({ M, tiles }, nv);
    o.t_idx({ M, steps }, nv);
    return o.finish(operand, out);
}

int bw_shape_dflash_markov_greedy(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    return bw_shape_markov_common(p, n_p, operand, out, RAD_BF16);
}

int bw_shape_dflash_markov_f32(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    return bw_shape_markov_common(p, n_p, operand, out, RAD_F32);
}

int bw_shape_pair_argmax(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    if (M <= 0 || n <= 0) return RAD_E_UNSUPPORTED;
    OpdList o;
    o.t(RAD_F32, { M, n, 2 });
    o.t(RAD_I32, { M });
    o.t(RAD_F32, { M });
    return o.finish(operand, out);
}

int bw_shape_embed_lookup_planes(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), ne = gi(p, n_p, "n_embd", 0);
    const int64_t nv = gi(p, n_p, "n_vocab", 0), G = gi(p, n_p, "group", 0);
    const int64_t vo = gi(p, n_p, "vocab_offset", 0);
    if (M <= 0 || ne <= 0 || nv <= 0 || G <= 0 || (ne % G) != 0 || vo < 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    OpdList o;
    o.t_idx({ M }, vo + nv);
    o.t(RAD_I8, { nv, ne });
    o.t(D, { nv, ne / G });
    o.skip();
    o.t(D, { M, ne });
    return o.finish(operand, out);
}

int bw_shape_quant_roundtrip(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0), block = gi(p, n_p, "block", 0);
    if (M <= 0 || n < 1 || block < 1 || (n % block) != 0) return RAD_E_UNSUPPORTED;
    OpdList o;
    o.t(act_dt(p, n_p), { M, n });
    return o.finish(operand, out);
}

int bw_shape_softmax_pool(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0), ratio = gi(p, n_p, "ratio", 0);
    if (M <= 0 || n < 1 || ratio < 1 || ratio > 64) return RAD_E_UNSUPPORTED;
    OpdList o;
    o.t(RAD_F32, { M * ratio, 2 * n });
    o.t(act_dt(p, n_p), { M, n });
    o.t_idx({ M }, M);
    return o.finish(operand, out);
}

int bw_shape_attn_sparse_sink(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), H = gi(p, n_p, "heads", 0), Dm = gi(p, n_p, "dim", 0);
    const int64_t win = gi(p, n_p, "window", 0), ratio = gi(p, n_p, "ratio", 0), topk = gi(p, n_p, "topk", 0);
    if (M <= 0 || H < 1 || Dm < 2 || win < 1 || ratio < 0 || (ratio > 0 && (topk < 1 || (Dm % ratio) != 0)))
        return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    const int lf = rad_kvf_parse(gs(p, n_p, "latent_format"));
    const int64_t cslots = lf > 0 ? rad_kvf_bytes(lf, Dm) : Dm;
    if (lf < 0 || cslots < 1 || (ratio > 0 && (cslots % ratio) != 0)) return RAD_E_UNSUPPORTED;
    const int64_t bs = 4, nb = (M + bs - 1) / bs + 1, ncb = M + 1;
    OpdList o;
    o.t(D, { M, H * Dm });
    o.t(D, { nb, 1, bs, Dm });
    o.t_idx({ 1, nb }, nb);
    o.t_idx({ 1 }, M + 1);
    if (ratio > 0) {
        o.t(lf > 0 ? static_cast<uint32_t>(RAD_F8E4M3) : D, { ncb, 1, ratio, cslots / ratio });
        o.t_idx({ 1, ncb }, ncb);
        o.t_idx({ M, topk }, ncb);
    } else {
        o.skip(); o.skip(); o.skip();
    }
    o.t_idx({ M }, M);
    o.t_idx({ 2 }, M, -1, RAD_OPD_F_IDX_CU);
    o.t(RAD_F32, { H });
    o.t(D, { M, H * Dm });
    return o.finish(operand, out);
}

int bw_shape_index_score(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), H = gi(p, n_p, "heads", 0), Dm = gi(p, n_p, "dim", 0);
    const int64_t ratio = gi(p, n_p, "ratio", 0), C = gi(p, n_p, "width", 0);
    if (M <= 0 || H < 1 || Dm < 1 || ratio < 1 || (Dm % ratio) != 0 || C < 1) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    const int kf = rad_kvf_parse(gs(p, n_p, "key_format"));
    const int64_t kslots = kf > 0 ? rad_kvf_bytes(kf, Dm) : Dm;
    if (kf < 0 || kslots < 1 || (kslots % ratio) != 0) return RAD_E_UNSUPPORTED;
    const int64_t ncb = C + 1, part = gi(p, n_p, "row_part", 0);
    const int64_t Mq = (part > 0) ? ((part + 1) * M) : M;
    OpdList o;
    o.t(D, { Mq, H * Dm });
    o.t(D, { Mq, H });
    o.t(kf > 0 ? static_cast<uint32_t>(RAD_F8E4M3) : D, { ncb, 1, ratio, kslots / ratio });
    o.t_idx({ 1, ncb }, ncb);
    o.t_idx({ Mq }, Mq);
    o.t_idx({ 2 }, Mq, -1, RAD_OPD_F_IDX_CU);
    o.t(RAD_F32, { M, C });
    return o.finish(operand, out);
}

int bw_shape_index_candidates(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), C = gi(p, n_p, "width", 0), blk = gi(p, n_p, "block", 0);
    if (M <= 0 || C < 1 || blk < 1 || gi(p, n_p, "topk_blocks", 0) < 1 || gi(p, n_p, "ratio", 0) < 1)
        return RAD_E_UNSUPPORTED;
    const int64_t kw = ((C + blk - 1) / blk + 31) / 32;
    OpdList o;
    o.t(RAD_F32, { M, C });
    o.t_idx({ M }, M);
    o.t(RAD_I32, { M, kw });
    return o.finish(operand, out);
}

int bw_shape_index_topk(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), C = gi(p, n_p, "width", 0);
    const int64_t k = gi(p, n_p, "topk", 0), blk = gi(p, n_p, "block", 0);
    if (M <= 0 || C < 1 || k < 1 || gi(p, n_p, "ratio", 0) < 1) return RAD_E_UNSUPPORTED;
    OpdList o;
    o.t(RAD_F32, { M, C });
    if (blk > 0) o.t_idx({ M, ((C + blk - 1) / blk + 31) / 32 }, 0x7fffffff);
    else         o.skip();
    o.t_idx({ M }, M);
    o.t(RAD_I32, { M, k });
    return o.finish(operand, out);
}

int bw_shape_entry_store(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0), bs = gi(p, n_p, "block_size", 0);
    if (M <= 0 || n < 1 || bs < 1 || (n % bs) != 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    const int f = rad_kvf_parse(gs(p, n_p, "format"));
    const int64_t ne = f > 0 ? rad_kvf_bytes(f, n) : n;
    if (f < 0 || ne < 1 || (ne % bs) != 0) return RAD_E_UNSUPPORTED;
    OpdList o;
    o.t(D, { M, n });
    o.t_idx({ M }, M, -1, RAD_OPD_F_IDX_UNIQUE);
    o.t(f > 0 ? static_cast<uint32_t>(RAD_F8E4M3) : D, { M, 1, bs, ne / bs });
    return o.finish(operand, out);
}

int bw_shape_token_map(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), nv = gi(p, n_p, "n_vocab", 0);
    if (M <= 0 || nv < 1) return RAD_E_UNSUPPORTED;
    OpdList o;
    o.t_idx({ M }, nv);
    o.t_idx({ nv }, nv);
    o.t(RAD_I32, { M });
    return o.finish(operand, out);
}

int bw_shape_all_reduce(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t numel = gi(p, n_p, "numel", 0);
    if (numel <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    OpdList o;
    o.t(D, { numel });
    o.t(D, { numel }); /* optional second destination; absent means in place */
    return o.finish(operand, out);
}

int bw_shape_all_gather(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t numel = gi(p, n_p, "numel", 0);
    const int64_t W     = gi(p, n_p, "world_size", 1);
    if (numel <= 0 || W <= 0 || numel > INT64_MAX / W) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    OpdList o;
    o.t(D, { numel });
    o.t(D, { numel * W });
    return o.finish(operand, out);
}

int bw_shape_pixtral_merge(const RadParam*, int, int, RadOpdDesc*) {
    return RAD_E_UNSUPPORTED;
}

int bw_shape_window_order(const RadParam*, int, int, RadOpdDesc*) {
    return RAD_E_UNSUPPORTED;
}

int bw_shape_table_add(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0);
    const int64_t n = gi(p, n_p, "n", 0);
    const int64_t L = gi(p, n_p, "L", 0);
    if (M <= 0 || n <= 0 || L <= 0 || n > INT64_MAX / L) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    OpdList o;
    o.t(D, { M, n });
    o.t(D, { L, n });
    o.t(D, { M, L * n });
    return o.finish(operand, out);
}

int bw_shape_ar_rmsnorm(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0);
    const int64_t n = gi(p, n_p, "n", 0);
    if (M <= 0 || n <= 0) return RAD_E_UNSUPPORTED;
    OpdList o;
    o.t(RAD_BF16, { M, n }); /* x (inout: message & reduced sum) */
    o.t(RAD_BF16, { M, n }); /* residual (optional inout) */
    o.t(RAD_F32,  { n });    /* w (f32 or bf16 gain; shim inspects operand dtype) */
    o.t(RAD_BF16, { M, n }); /* y (norm output) */
    return o.finish(operand, out);
}

/* Unfused equivalence chain for ar_rmsnorm: all_reduce(x) -> [add(x, residual -> residual)] ->
 * rmsnorm(residual_or_x, w -> y). Equivalent to libr4d/r4d_fuse.cpp. */
int bw_fuse_ar_rmsnorm(const RadParam* p, int n_p, uint64_t present, int step,
                       RadFuseStep* out) {
    if (!out) return RAD_E_INVAL;
    const int64_t M     = gi(p, n_p, "M", 0);
    const int64_t n     = gi(p, n_p, "n", 0);
    const int64_t world = gi(p, n_p, "world_size", 0);
    if (M <= 0 || n <= 0 || world <= 0 || M > INT64_MAX / n) return RAD_E_UNSUPPORTED;

    auto find_param = [&](const char* key) -> const RadParam* {
        for (int i = 0; i < n_p; ++i) {
            if (p[i].key && std::strcmp(p[i].key, key) == 0) return &p[i];
        }
        return nullptr;
    };
    auto add_param = [&](const RadParam& rp) {
        if (out->n_p < RAD_MAX_FUSE_PARAMS) out->p[out->n_p++] = rp;
    };
    auto mirror = [&](const char* key, bool required) -> bool {
        const RadParam* rp = find_param(key);
        if (!rp) return !required;
        add_param(*rp);
        return true;
    };
    auto add_int = [&](const char* key, int64_t val) {
        RadParam rp {};
        rp.key  = key;
        rp.kind = RAD_P_INT;
        rp.ival = val;
        add_param(rp);
    };

    const bool has_res = RAD_FUSE_HAS(present, 1) != 0;
    const int  s       = (step >= 1 && !has_res) ? (step + 1) : step;
    std::memset(out, 0, sizeof *out);

    switch (s) {
        case 0:
            out->op = "all_reduce";
            if (!mirror("world_size", true) || !mirror("dtype", true)) return RAD_E_UNSUPPORTED;
            add_int("numel", M * n);
            add_int("exact", 1);
            out->from[0] = 0;
            out->from[1] = RAD_FUSE_NONE;
            out->n_from  = 2;
            return RAD_OK;
        case 1:
            out->op = "add";
            if (!mirror("M", true) || !mirror("n", true) || !mirror("dtype", true))
                return RAD_E_UNSUPPORTED;
            out->from[0] = 0;
            out->from[1] = 1;
            out->from[2] = 1;
            out->n_from  = 3;
            return RAD_OK;
        case 2:
            out->op = "rmsnorm";
            if (!mirror("M", true) || !mirror("n", true) || !mirror("eps", true) ||
                !mirror("dtype", true))
                return RAD_E_UNSUPPORTED;
            (void)mirror("wadd", false);
            out->from[0] = has_res ? static_cast<int16_t>(1) : static_cast<int16_t>(0);
            out->from[1] = 2;
            out->from[2] = 3;
            out->n_from  = 3;
            return RAD_OK;
        default:
            return RAD_E_NOTFOUND;
    }
}

int bw_shape_lora_shrink(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M  = gi(p, n_p, "M", 0), K = gi(p, n_p, "K", 0);
    const int64_t R  = gi(p, n_p, "R", 0), S = gi(p, n_p, "S", 0);
    if (M <= 0 || K <= 0 || R <= 0 || S <= 0) return RAD_E_UNSUPPORTED;
    int64_t group = gi(p, n_p, "group", 0);
    const bool coded = (D == static_cast<uint32_t>(RAD_F8E4M3) ||
                        D == static_cast<uint32_t>(RAD_F8E5M2) ||
                        D == static_cast<uint32_t>(RAD_I8));
    if (coded && group <= 0) group = 128;
    OpdList o;
    o.t(D, { M, K });
    if (coded) o.t(RAD_F32, { M, (K + group - 1) / group });
    else       o.skip();
    o.t_idx({ M }, M > 1 ? (S + 1) : S, -1, 0);
    o.t(RAD_BF16, { S, R, K });
    o.t(RAD_F32,  { M, R });
    o.t(RAD_F32,  { S, R }); /* optional r_scale [S, R] f32 */
    return o.finish(operand, out);
}

int bw_shape_lora_expand(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D = act_dt(p, n_p);
    const int64_t M  = gi(p, n_p, "M", 0), N = gi(p, n_p, "N", 0);
    const int64_t R  = gi(p, n_p, "R", 0), S = gi(p, n_p, "S", 0);
    if (M <= 0 || N <= 0 || R <= 0 || S <= 0) return RAD_E_UNSUPPORTED;
    OpdList o;
    o.t(RAD_F32,  { M, R });
    o.t_idx({ M }, M > 1 ? (S + 1) : S, -1, 0);
    o.t(RAD_BF16, { S, N, R });
    o.t(RAD_F32,  { S, N });
    o.t(D,        { M, N });
    return o.finish(operand, out);
}

int bw_shape_lora_expand_mm(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    return bw_shape_lora_expand(p, n_p, operand, out);
}

int bw_shape_mtp_couple_propose(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    if (!out || operand < 0 || operand >= 7) return RAD_E_INVAL;
    const int64_t M      = gi(p, n_p, "M", 0);
    const int64_t vocab  = rad_param_geti(p, n_p, "n_vocab", 0);
    const int64_t round  = rad_param_geti(p, n_p, "round", 0);
    const int64_t rounds = rad_param_geti(p, n_p, "max_rounds", 0);
    if (M < 1 || M > INT32_MAX || vocab < 1 || vocab > INT32_MAX) return RAD_E_UNSUPPORTED;
    if (rounds < 1 || rounds > RAD_MTP_COUPLE_MAX_ROUNDS || round < 1 || round > rounds)
        return RAD_E_UNSUPPORTED;
    RadOpdDesc d {};
    d.idx_const = -1;
    d.dtype     = RAD_I32;
    d.rank      = 2;
    d.shape[0]  = M;
    d.shape[1]  = 8;
    if (operand == 0) { d.fill = RAD_FILL_INDEX; d.idx_max = static_cast<int32_t>(vocab); }
    if (operand == 1) { d.dtype = RAD_F32; }
    if (operand == 2) { d.rank = 1; d.fill = RAD_FILL_INDEX; d.idx_max = static_cast<int32_t>(M); }
    if (operand == 3) { d.dtype = RAD_U32; d.shape[1] = RAD_MTP_COUPLE_DRAW_WORDS; }
    if (operand == 4) {
        d.dtype    = RAD_U32;
        d.rank     = 3;
        d.shape[0] = rounds;
        d.shape[1] = M;
        d.shape[2] = RAD_MTP_COUPLE_STATE_WORDS;
    }
    if (operand == 5) {
        d.rank    = 2;
        d.shape[1] = 1;
        d.fill    = RAD_FILL_INDEX;
        d.idx_max = static_cast<int32_t>(vocab);
    }
    if (operand == 6) {
        d.rank    = 1;
        d.shape[1] = 0;
        d.fill    = RAD_FILL_INDEX;
        d.idx_max = static_cast<int32_t>(vocab);
    }
    *out = d;
    return RAD_OK;
}

int bw_shape_mtp_couple_verify(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    if (!out || operand < 0 || operand >= 5) return RAD_E_INVAL;
    const int64_t M     = gi(p, n_p, "M", 0);
    const int64_t vocab = rad_param_geti(p, n_p, "n_vocab", 0);
    const int64_t nc    = rad_param_geti(p, n_p, "n_cand", 0);
    if (M < 1 || M > INT32_MAX || vocab < 1 || vocab > INT32_MAX || nc < 1 || nc > INT32_MAX)
        return RAD_E_UNSUPPORTED;
    RadOpdDesc d {};
    d.idx_const = -1;
    d.dtype     = RAD_I32;
    d.rank      = 2;
    d.shape[0]  = M;
    d.shape[1]  = nc;
    if (operand == 1) d.dtype = RAD_F32;
    if (operand == 2 || operand == 3) {
        d.dtype    = RAD_U32;
        d.shape[1] = (operand == 2) ? 24 : RAD_MTP_COUPLE_STATE_WORDS;
    }
    if (operand == 4) d.rank = 1;
    *out = d;
    return RAD_OK;
}

int bw_shape_dflash_couple_propose(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    if (!out || operand < 0 || operand >= 10) return RAD_E_INVAL;
    const int64_t M      = gi(p, n_p, "M", 0);
    const int64_t steps  = rad_param_geti(p, n_p, "steps", 0);
    const int64_t K      = rad_param_geti(p, n_p, "top_k", 0);
    const int64_t R      = rad_param_geti(p, n_p, "rank", 0);
    const int64_t v      = rad_param_geti(p, n_p, "n_vocab", 0);
    const int64_t astr   = rad_param_geti(p, n_p, "anchor_stride", 1);
    const int64_t rounds = rad_param_geti(p, n_p, "max_rounds", 0);
    if (M < 1 || M > INT32_MAX || v < 1 || v > INT32_MAX || astr < 1 || astr > INT32_MAX) return RAD_E_UNSUPPORTED;
    if (rounds < 1 || rounds > RAD_MTP_COUPLE_MAX_ROUNDS || steps < 1 || steps > rounds)
        return RAD_E_UNSUPPORTED;
    if (K < 1 || K > RAD_DFLASH_COUPLE_MAX_K) return RAD_E_UNSUPPORTED;
    if (R < RAD_DFLASH_EDGE_PARTS || R > RAD_DFLASH_COUPLE_MAX_R || (R % RAD_DFLASH_EDGE_PARTS) != 0)
        return RAD_E_UNSUPPORTED;
    if (M > INT32_MAX / steps || M > INT64_MAX / astr) return RAD_E_UNSUPPORTED;
    RadOpdDesc d {};
    d.idx_const = -1;
    d.rank      = 2;
    switch (operand) {
        case 0: d.dtype = RAD_I32; d.shape[0] = M * steps; d.shape[1] = K;
                d.fill = RAD_FILL_INDEX; d.idx_max = v; break;
        case 1: d.dtype = RAD_F32; d.shape[0] = M * steps; d.shape[1] = K; break;
        case 2: d.dtype = RAD_BF16; d.shape[0] = M * steps; d.shape[1] = R; break;
        case 3: d.dtype = RAD_I32; d.rank = 1; d.shape[0] = M * astr;
                d.fill = RAD_FILL_INDEX; d.idx_max = v; break;
        case 4:
        case 5: d.dtype = RAD_BF16; d.shape[0] = v; d.shape[1] = R; break;
        case 6: d.dtype = RAD_I32; d.rank = 1; d.shape[0] = M;
                d.fill = RAD_FILL_INDEX; d.idx_max = M; break;
        case 7: d.dtype = RAD_U32; d.shape[0] = M; d.shape[1] = RAD_MTP_COUPLE_DRAW_WORDS; break;
        case 8: d.dtype = RAD_I32; d.shape[0] = M; d.shape[1] = steps;
                d.fill = RAD_FILL_INDEX; d.idx_max = v; break;
        default:
            d.dtype    = RAD_U32;
            d.rank     = 3;
            d.shape[0] = rounds;
            d.shape[1] = M;
            d.shape[2] = RAD_MTP_COUPLE_STATE_WORDS;
            break;
    }
    *out = d;
    return RAD_OK;
}

int bw_shape_mtp_trav_verify(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    if (!out || operand < 0 || operand >= 6) return RAD_E_INVAL;
    if (operand < 5) return bw_shape_mtp_couple_verify(p, n_p, operand, out);
    const int64_t M     = gi(p, n_p, "M", 0);
    const int64_t vocab = rad_param_geti(p, n_p, "n_vocab", 0);
    const int64_t nc    = rad_param_geti(p, n_p, "n_cand", 0);
    if (M < 1 || M > INT32_MAX || vocab < 1 || vocab > INT32_MAX || nc < 1 || nc > INT32_MAX)
        return RAD_E_UNSUPPORTED;
    RadOpdDesc d {};
    d.idx_const = -1;
    d.dtype     = RAD_I32;
    d.rank      = 2;
    d.shape[0]  = M;
    d.shape[1]  = 2;
    *out = d;
    return RAD_OK;
}

/* ================================================================== NemoChonk / ML5 + SDSA + Pixtral */

int bw_shape_sub_i32(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0);
    if (M <= 0) return RAD_E_UNSUPPORTED;
    OpdList o;
    o.t(RAD_I32, { M });
    o.t(RAD_I32, { 1 });
    o.t(RAD_I32, { M });
    return o.finish(operand, out);
}

int bw_shape_add_rmsnorm(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0);
    const int64_t n = gi(p, n_p, "n", 0);
    if (M <= 0 || n <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t dt = act_dt(p, n_p);
    OpdList o;
    o.t(dt, { M, n });
    o.t(dt, { M, n });
    o.t(RAD_F32, { n });
    o.t(dt, { M, n });
    return o.finish(operand, out);
}

int bw_fuse_add_rmsnorm(const RadParam* p, int n_p, uint64_t /*present*/, int step, RadFuseStep* out) {
    if (!out) return RAD_E_INVAL;
    const int64_t M = gi(p, n_p, "M", 0);
    const int64_t n = gi(p, n_p, "n", 0);
    if (M <= 0 || n <= 0) return RAD_E_UNSUPPORTED;

    auto find_param = [&](const char* key) -> const RadParam* {
        for (int i = 0; i < n_p; ++i) {
            if (p[i].key && std::strcmp(p[i].key, key) == 0) return &p[i];
        }
        return nullptr;
    };
    auto mirror = [&](const char* key, bool required) -> bool {
        const RadParam* rp = find_param(key);
        if (!rp) return !required;
        if (out->n_p < RAD_MAX_FUSE_PARAMS) out->p[out->n_p++] = *rp;
        return true;
    };

    std::memset(out, 0, sizeof *out);
    if (step == 0) {
        out->op = "add";
        if (!mirror("M", true) || !mirror("n", true) || !mirror("dtype", true))
            return RAD_E_UNSUPPORTED;
        out->from[0] = 0;
        out->from[1] = 1;
        out->from[2] = 0;
        out->n_from  = 3;
        return RAD_OK;
    }
    if (step == 1) {
        out->op = "rmsnorm";
        if (!mirror("M", true) || !mirror("n", true) || !mirror("eps", true) || !mirror("dtype", true))
            return RAD_E_UNSUPPORTED;
        (void)mirror("wadd", false);
        (void)mirror("mult", false);
        out->from[0] = 0;
        out->from[1] = 2;
        out->from[2] = 3;
        out->n_from  = 3;
        return RAD_OK;
    }
    return RAD_E_NOTFOUND;
}

int bw_shape_relu2_clamped(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    if (M <= 0 || n <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t dt = act_dt(p, n_p);
    OpdList o;
    o.t(dt, { M, n });
    o.t(dt, { M, n });
    return o.finish(operand, out);
}

int bw_shape_relu2_clamped_quant_fp8(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    int64_t g = gi(p, n_p, "group", 0);
    if (M <= 0 || n <= 0) return RAD_E_UNSUPPORTED;
    if (g <= 0 || g > n) g = n;
    const int64_t ng = (n + g - 1) / g;
    const uint32_t dt = act_dt(p, n_p);
    OpdList o;
    o.t(dt, { M, n });
    o.t(RAD_F8E4M3, { M, n });
    o.t(RAD_F32, { M, ng });
    o.t(RAD_BF16, { M, n });
    o.skip();
    return o.finish(operand, out);
}

int bw_shape_relu2_clamped_had_quant_i8g(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0), g = gi(p, n_p, "group", 128);
    if (M <= 0 || n <= 0 || g <= 0 || (n % g) != 0) return RAD_E_UNSUPPORTED;
    const int64_t ng = n / g;
    const uint32_t dt = act_dt(p, n_p);
    OpdList o;
    o.t(dt, { M, n });
    o.t(RAD_I8, { M, n });
    o.t(RAD_F32, { M, ng });
    o.t(RAD_BF16, { M, n });
    return o.finish(operand, out);
}

int bw_shape_wres_read(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0), s = gi(p, n_p, "streams", 3);
    if (M <= 0 || n <= 0 || s < 1 || s > 8) return RAD_E_UNSUPPORTED;
    const uint32_t dt = act_dt(p, n_p);
    OpdList o;
    o.t(dt, { M, s * n });
    o.t(RAD_F32, { s });
    o.t(dt, { M, n });
    return o.finish(operand, out);
}

int bw_shape_wres_write(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0), s = gi(p, n_p, "streams", 3);
    if (M <= 0 || n <= 0 || s < 1 || s > 8) return RAD_E_UNSUPPORTED;
    const uint32_t dt = act_dt(p, n_p);
    OpdList o;
    o.t(dt, { M, n });
    o.t(dt, { M, n });
    o.t(RAD_F32, { s });
    o.t(RAD_F32, { s });
    o.t(dt, { M, s * n });
    return o.finish(operand, out);
}

int bw_shape_wres_read_had_quant_i8g(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0), ns = gi(p, n_p, "streams", 3);
    const int64_t g = gi(p, n_p, "group", 128);
    if (M <= 0 || n <= 0 || ns < 1 || ns > 8 || g <= 0 || (n % g) != 0) return RAD_E_UNSUPPORTED;
    const int64_t ng = n / g;
    const uint32_t dt = act_dt(p, n_p);
    OpdList o;
    o.t(dt, { M, ns * n });
    o.t(RAD_F32, { ns });
    o.t(RAD_F32, { n });
    o.t(RAD_I8, { M, n });
    o.t(RAD_F32, { M, ng });
    o.t(RAD_BF16, { M, n });
    return o.finish(operand, out);
}

int bw_shape_gdp_gate_norm_had_quant_i8g(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0), g = gi(p, n_p, "group", 128);
    if (M <= 0 || n <= 0 || g <= 0 || (n % g) != 0) return RAD_E_UNSUPPORTED;
    const int64_t ng = n / g;
    const uint32_t dt = act_dt(p, n_p);
    OpdList o;
    o.t(dt, { M, n });
    o.t(dt, { M, n });
    o.t(RAD_F32, { n });
    o.t(RAD_I8, { M, n });
    o.t(RAD_F32, { M, ng });
    o.t(RAD_BF16, { M, n });
    return o.finish(operand, out);
}

static int bw_gdp_shape_common(const RadParam* p, int n_p, int operand, bool update, RadOpdDesc* out) {
    const uint32_t dt = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), H = gi(p, n_p, "heads", 0),
                  K = gi(p, n_p, "head_k", 0), V = gi(p, n_p, "head_v", 0),
                  n = gi(p, n_p, "householder", 0);
    if (M < 1 || H < 1 || K < 1 || K > 128 || V < 1 || V > 128 || n < 1 || n > 4)
        return RAD_E_UNSUPPORTED;
    const char* mode = gs(p, n_p, "mode");
    const char* form = gs(p, n_p, "state_form");
    const bool verify = update && mode && std::strcmp(mode, "verify") == 0;
    const bool anchor = verify && form && std::strcmp(form, "anchor") == 0;
    const int64_t history = verify ? M : 1;
    const int64_t rec_len = 1 + n * (K + V + 1);
    const int64_t rec_max = rec_len > 0 ? (V * K) / rec_len : 0;
    const int64_t width   = anchor ? (rec_max > 0 && M > rec_max ? 9 : 6) : history;
    const int64_t slots   = ((history + 1) > width) ? (history + 1) : width;
    OpdList o;
    o.t(dt, { M, H, K });
    o.t(dt, { M, H, n, K });
    o.t(dt, { M, H, n, V });
    o.t(dt, { M, H });
    o.t(dt, { M, H, n });
    o.t(RAD_F32, { H });
    o.t(RAD_F32, { H });
    o.t(RAD_F32, { slots, H, V, K });
    o.t_idx({ 1, width }, slots, -1, RAD_OPD_F_IDX_UNIQUE);
    o.t_idx({ 2 }, M, -1, RAD_OPD_F_IDX_CU);
    if (update) o.t_idx({ 1 }, 0, 1);
    o.t_idx({ 1 }, 0, 1);
    o.t(dt, { M, H, V });
    if (update) {
        for (int i = 0; i < 9; ++i) o.skip();
    }
    return o.finish(operand, out);
}

int bw_shape_gdp_update(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    return bw_gdp_shape_common(p, n_p, operand, true, out);
}

int bw_shape_gdp_chunk(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    return bw_gdp_shape_common(p, n_p, operand, false, out);
}

int bw_shape_dsa_quant(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    if (M < 1 || n < 1 || n > 4096) return RAD_E_UNSUPPORTED;
    OpdList o;
    o.t(RAD_BF16, { M, n });
    o.t(RAD_F8E4M3, { M, n });
    o.t(RAD_F32, { M, 1 });
    return o.finish(operand, out);
}

int bw_shape_kv_store_fp8ds(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t dt = act_dt(p, n_p);
    const int64_t M = gi(p, n_p, "M", 0), D = gi(p, n_p, "head_dim", 0), bs = gi(p, n_p, "block_size", 0);
    if (M < 1 || D < 128 || (D % 128) != 0 || bs < 1) return RAD_E_UNSUPPORTED;
    const int64_t pages = (M + bs - 1) / bs + 2;
    OpdList o;
    o.t(dt, { M, D });
    o.t(dt, { M, D });
    o.t_idx({ M }, pages * bs, -1, RAD_OPD_F_IDX_UNIQUE);
    o.t(RAD_U8, { pages, 1, bs, 2 * D + 8 * D / 128 });
    return o.finish(operand, out);
}

int bw_shape_dsa_index_store(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0), bs = gi(p, n_p, "block_size", 0);
    if (M < 1 || n < 4 || (n % 4) != 0 || bs < 1) return RAD_E_UNSUPPORTED;
    const int64_t pages = (M + bs - 1) / bs + 2;
    OpdList o;
    o.t(RAD_F8E4M3, { M, n });
    o.t(RAD_F32, { M });
    o.t_idx({ M }, pages * bs, -1, RAD_OPD_F_IDX_UNIQUE);
    o.t(RAD_U8, { pages, 1, bs, n + 4 });
    for (int i = 0; i < 4; ++i) o.skip();
    return o.finish(operand, out);
}

int bw_shape_dsa_token_score(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0), H = gi(p, n_p, "heads", 0);
    const int64_t win = gi(p, n_p, "window", -1), bs = gi(p, n_p, "block_size", 0), S = gi(p, n_p, "seqs", 0);
    if (M < 1 || n < 4 || (n % 4) != 0 || H < 1 || H > 64 || win < 0 || bs < 1 || S < 1)
        return RAD_E_UNSUPPORTED;
    const int64_t ctx    = (M > win + bs + 16) ? M : (win + bs + 16);
    const int64_t blocks = (ctx + bs - 1) / bs;
    const int64_t cols   = blocks * bs;
    const int64_t pages  = (S * blocks > 1) ? (S * blocks) : 1;
    OpdList o;
    o.t(RAD_F8E4M3, { M, H, n });
    o.t(RAD_F32, { M, H }, RAD_FILL_SIGMOID);
    o.t(RAD_F32, { M, H });
    o.t(RAD_U8, { pages, 1, bs, n + 4 });
    o.t_idx({ S, blocks }, pages);
    o.t_idx({ M }, cols);
    o.t_idx({ S + 1 }, M, -1, RAD_OPD_F_IDX_CU);
    o.t(RAD_F32, { M, cols });
    o.skip();
    return o.finish(operand, out);
}

int bw_shape_dsa_token_select(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), topk = gi(p, n_p, "topk", 0);
    const int64_t win = gi(p, n_p, "window", -1), bs = gi(p, n_p, "block_size", 0), S = gi(p, n_p, "seqs", 0);
    if (M < 1 || topk < 1 || win < 0 || bs < 1 || S < 1) return RAD_E_UNSUPPORTED;
    const int64_t ctx    = (M > topk + win + bs) ? M : (topk + win + bs);
    const int64_t blocks = (ctx + bs - 1) / bs;
    const int64_t cols   = blocks * bs;
    const int64_t pages  = (S * blocks > 1) ? (S * blocks) : 1;
    OpdList o;
    o.t(RAD_F32, { M, cols });
    o.t_idx({ S, blocks }, pages);
    o.t_idx({ M }, cols);
    o.t_idx({ S + 1 }, M, -1, RAD_OPD_F_IDX_CU);
    o.t(RAD_I32, { M, topk + win });
    o.t(RAD_I32, { M });
    return o.finish(operand, out);
}

int bw_shape_mqa_attn_sparse(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t dt = act_dt(p, n_p);
    const char* kv_s  = gs(p, n_p, "kv_dtype");
    const bool fp8_ds = (kv_s && std::strcmp(kv_s, "fp8_ds") == 0);
    const uint32_t kv_dt = fp8_ds ? static_cast<uint32_t>(RAD_U8)
                         : ((kv_s && *kv_s) ? rad_param_getdt(p, n_p, "kv_dtype") : dt);
    const int64_t M = gi(p, n_p, "M", 0), h = gi(p, n_p, "heads", 0),
                  D = gi(p, n_p, "head_dim", 0), bs = gi(p, n_p, "block_size", 0);
    if (kv_dt == RAD_DT_INVALID || M < 1 || h < 1 || D < 1 || bs < 1) return RAD_E_UNSUPPORTED;
    if (fp8_ds && (D < 128 || (D % 128) != 0)) return RAD_E_UNSUPPORTED;
    const int64_t kv_row  = fp8_ds ? (2 * D + 8 * (D / 128)) : (2 * D);
    const int64_t max_sel = (bs * 2 > 16) ? (bs * 2) : 16;
    const int64_t pages   = ((max_sel + bs - 1) / bs + 1 > 2) ? ((max_sel + bs - 1) / bs + 1) : 2;
    OpdList o;
    o.t(dt, { M, h, D });
    o.t(kv_dt, { pages, 1, bs, kv_row });
    o.t_idx({ M, max_sel }, pages * bs);
    o.t_idx({ M }, 0, max_sel);
    o.t(dt, { M, h, D });
    o.skip();
    o.skip();
    return o.finish(operand, out);
}

int bw_shape_pixtral_rope(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), D = gi(p, n_p, "head_dim", 0), H = gi(p, n_p, "n_head", 0);
    if (M <= 0 || D <= 0 || (D % 4) != 0 || H <= 0) return RAD_E_UNSUPPORTED;
    OpdList o;
    o.t(act_dt(p, n_p), { M, 3 * H * D });
    o.t_idx({ 2, M }, 80);
    return o.finish(operand, out);
}

int bw_shape_embed_attn(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), D = gi(p, n_p, "head_dim", 0), G = gi(p, n_p, "gqa", 1);
    const int64_t S = gi(p, n_p, "n_seq", 1);
    if (M <= 0 || D <= 0 || G <= 0 || S < 1) return RAD_E_UNSUPPORTED;
    const uint32_t dt = act_dt(p, n_p);
    OpdList o;
    o.t(dt, { M, G * D });
    o.t(dt, { M, D });
    o.t(dt, { M, D });
    o.t_idx({ S + 1 }, M, -1, RAD_OPD_F_IDX_CU);
    o.t(dt, { M, G * D });
    return o.finish(operand, out);
}

int bw_shape_attn_paged_lse(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    if (operand < 8) return bw_shape_attn_paged(p, n_p, operand, out);
    if (operand != 8 || !out) return RAD_E_SHAPE;
    const int64_t ql  = gi(p, n_p, "q_len", 0);
    const int64_t gqa = gi(p, n_p, "gqa", 1);
    const int64_t nh  = gi(p, n_p, "n_head", gqa);
    if (ql <= 0 || nh <= 0) return RAD_E_UNSUPPORTED;
    OpdList o;
    for (int i = 0; i < 8; ++i) o.skip();
    o.t(RAD_F32, { ql, nh });
    return o.finish(operand, out);
}

int bw_shape_dflash_tree(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M     = gi(p, n_p, "M", 0);
    const int64_t steps = gi(p, n_p, "steps", 0);
    const int64_t K     = gi(p, n_p, "top_k", 0);
    const int64_t R     = gi(p, n_p, "rank", 0);
    const int64_t nv    = gi(p, n_p, "n_vocab", 0);
    const int64_t astr  = gi(p, n_p, "anchor_stride", 1);
    const int64_t N     = gi(p, n_p, "nodes", steps);
    if (M <= 0 || steps <= 0 || steps > 255 || K <= 0 || K > 64 || R <= 0 || R > 512 ||
        nv <= 0 || astr <= 0 || N <= 0 || N > 64 || N * K > 4096)
        return RAD_E_UNSUPPORTED;
    const int64_t rows = M * steps;
    OpdList o;
    o.t_idx({ rows, K }, nv);
    o.t(RAD_F32,  { rows, K });
    o.t(RAD_BF16, { rows, R });
    o.t_idx({ M * astr }, nv);
    o.t(RAD_BF16, { nv, R });
    o.t(RAD_BF16, { nv, R });
    o.t_idx({ M, N }, nv);
    o.t_idx({ M, N }, N + 1);
    return o.finish(operand, out);
}

int bw_shape_dfly2_init_block(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0), block = gi(p, n_p, "block", 0), n = gi(p, n_p, "n", 0);
    if (M < 1 || block < 1 || block > 64 || n < 1) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    OpdList o;
    o.t(D, { M, n });
    o.t(D, { M, n });
    o.t(D, { n });
    o.t(D, { n });
    o.t(D, { M * block, n });
    return o.finish(operand, out);
}

int bw_shape_dfly2_intra_merge(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M   = gi(p, n_p, "M", 0);
    const int64_t blk = gi(p, n_p, "block", 0);
    const int64_t nh  = gi(p, n_p, "n_head", 0);
    const int64_t kvh = gi(p, n_p, "n_head_kv", 0);
    const int64_t hd  = gi(p, n_p, "head_dim", 0);
    if (M < 1 || blk < 1 || blk > 64 || (M % blk) != 0 || nh < 1 || kvh < 1 ||
        (nh % kvh) != 0 || hd < 1 || hd > 2048)
        return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    OpdList o;
    o.t(D, { M, nh * hd });
    o.t(D, { M, kvh * hd });
    o.t(D, { M, kvh * hd });
    o.t(D, { M, nh * hd });
    o.t(RAD_F32, { M, nh });
    o.t(D, { M, nh * hd });
    o.t(D, { M, nh * hd });
    return o.finish(operand, out);
}

int bw_shape_dfly2_block_gated_attn(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M    = gi(p, n_p, "M", 0);
    const int64_t slot = gi(p, n_p, "slot", -1);
    const int64_t ms   = gi(p, n_p, "max_slots", 0);
    const int64_t nh   = gi(p, n_p, "n_head", 0);
    const int64_t kvh  = gi(p, n_p, "n_head_kv", 0);
    const int64_t hd   = gi(p, n_p, "head_dim", 0);
    if (M < 1 || ms < 1 || ms > 64 || slot < 0 || slot >= ms || nh < 1 || kvh < 1 ||
        (nh % kvh) != 0 || hd < 1 || hd > 2048)
        return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    OpdList o;
    o.t(D, { M, nh * hd });
    o.t(D, { (slot + 1) * M, kvh * hd });
    o.t(D, { (slot + 1) * M, kvh * hd });
    o.t(D, { M, nh * hd });
    o.t(D, { M, nh });
    o.t(RAD_F32, { nh, ms });
    o.t(RAD_F32, { nh });
    o.t(RAD_F32, { nh, ms });
    o.t(D, { M, nh * hd });
    return o.finish(operand, out);
}

/* GPTQ calibration Gram accumulator & Gemma-4 Audio conformer shapes (match libref/ref_shapes.cpp) */
int bw_shape_gram_accum(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0);
    const int64_t n = gi(p, n_p, "n", 0);
    const char* dt  = gs(p, n_p, "dtype");
    if (M <= 0 || n <= 0) return RAD_E_UNSUPPORTED;
    OpdList o;
    if (dt && std::strcmp(dt, "bf16") == 0) {
        o.t(RAD_BF16, { M, n });
        o.skip();
    } else {
        const int64_t g = gi(p, n_p, "group", 0);
        if (g <= 0) return RAD_E_UNSUPPORTED;
        const int64_t ng = (n + g - 1) / g;
        const uint32_t xdt = (dt && std::strcmp(dt, "i8a8") == 0) ? (uint32_t)RAD_I8 : (uint32_t)RAD_F8E4M3;
        o.t(xdt, { M, n });
        o.t(RAD_F32, { M, ng });
    }
    o.t(RAD_F32, { n, n });
    return o.finish(operand, out);
}

int bw_shape_rel_sinusoid(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0);
    const int64_t n = gi(p, n_p, "n", 0);
    if (M <= 0 || n <= 0 || (n & 1) != 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    OpdList o;
    o.t(D, { M, n });
    return o.finish(operand, out);
}

int bw_shape_conv2d(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M    = gi(p, n_p, "M", 0);
    const int64_t W    = gi(p, n_p, "width", 0);
    const int64_t cin  = gi(p, n_p, "cin", 0);
    const int64_t cout = gi(p, n_p, "cout", 0);
    const int64_t kh   = gi(p, n_p, "kh", 0);
    const int64_t kw   = gi(p, n_p, "kw", 0);
    const int64_t st   = gi(p, n_p, "stride", 1);
    const int64_t pad  = gi(p, n_p, "pad", 0);
    const int64_t cdiv = gi(p, n_p, "cu_div", 1);
    const int64_t vst  = gi(p, n_p, "valid_stride", 1);
    const int64_t sw   = gi(p, n_p, "stride_w", st);
    const int64_t grp  = gi(p, n_p, "groups", 1);
    if (M <= 0 || W <= 0 || cin <= 0 || cout <= 0 || kh <= 0 || kw <= 0 ||
        st <= 0 || sw <= 0 || pad < 0 || cdiv <= 0 || vst <= 0 || grp <= 0 ||
        (cin % grp) != 0 || (cout % grp) != 0 || (M % (cdiv * st)) != 0)
        return RAD_E_UNSUPPORTED;
    const int64_t T  = M / cdiv;
    if (T + 2 * pad < kh || W + 2 * pad < kw) return RAD_E_UNSUPPORTED;
    const int64_t To = (T + 2 * pad - kh) / st + 1;
    const int64_t Wo = (W + 2 * pad - kw) / sw + 1;
    if (To <= 0 || Wo <= 0) return RAD_E_UNSUPPORTED;
    const uint32_t D = act_dt(p, n_p);
    const int64_t cin_g = cin / grp;
    OpdList o;
    o.t(D, { T, W * cin });
    if (gi(p, n_p, "t_last", 0) != 0) o.t(D, { cout, cin_g, kw, kh });
    else                              o.t(D, { cout, cin_g, kh, kw });
    o.t_idx({ 2 }, 0, -1, RAD_OPD_F_IDX_CU);
    o.t_idx({ T * vst }, 2);
    o.t(D, { To, Wo * cout });
    o.t(D, { cout });
    return o.finish(operand, out);
}

int bw_shape_attn_local_rel(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M    = gi(p, n_p, "M", 0);
    const int64_t hd   = gi(p, n_p, "head_dim", 0);
    const int64_t H    = gi(p, n_p, "n_head", 0);
    const int64_t L    = gi(p, n_p, "left", 0);
    const int64_t R    = gi(p, n_p, "right", 0);
    const int64_t cdiv = gi(p, n_p, "cu_div", 1);
    if (M <= 0 || hd <= 0 || H <= 0 || L < 0 || R != 0 || cdiv <= 0 || (M % cdiv) != 0)
        return RAD_E_UNSUPPORTED;
    const int64_t T = M / cdiv;
    const uint32_t D = act_dt(p, n_p);
    OpdList o;
    o.t(D, { T, H * hd });
    o.t(D, { T, H * hd });
    o.t(D, { T, H * hd });
    o.t(D, { L + 1, H * hd });
    o.t(D, { hd });
    o.t_idx({ 2 }, 0, -1, RAD_OPD_F_IDX_CU);
    o.t(D, { T, H * hd });
    return o.finish(operand, out);
}

#ifdef RAD_OMNI_ONLY
/* OMNI-ONLY — DO NOT UPSTREAM (Omni-Only: true (do not upstream))
 * Gemma-4 global-layer lossless <bos> sink + PRO-KV operand shapes (synced with libref/ref_shapes.cpp). */
int bw_shape_attn_paged_prokv(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    if (operand < 8) return bw_shape_attn_paged(p, n_p, operand, out);
    RadOpdDesc probe{};
    const int prc = bw_shape_attn_paged(p, n_p, 0, &probe);
    if (prc != RAD_OK) return prc;
    const int64_t hd  = gi(p, n_p, "head_dim", 0);
    const int64_t gqa = gi(p, n_p, "gqa", 1);
    const int64_t nh  = gi(p, n_p, "n_head", gqa);
    const int64_t kvh = (gqa > 0) ? (nh / gqa) : 0;
    if (hd <= 0 || kvh <= 0) return RAD_E_UNSUPPORTED;
    OpdList o;
    for (int i = 0; i < 8; ++i) o.skip();
    o.t_idx({ 1, 1 }, 0, 0, 0);
    o.t_idx({ 1, kvh, RAD_PROKV_STATE_ROWS, hd }, 0, 0, 0);
    return o.finish(operand, out);
}

int bw_shape_attn_paged_prokv_tree(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    if (operand < 9) return bw_shape_attn_paged_tree(p, n_p, operand, out);
    RadOpdDesc probe{};
    const int prc = bw_shape_attn_paged_tree(p, n_p, 0, &probe);
    if (prc != RAD_OK) return prc;
    const int64_t hd  = gi(p, n_p, "head_dim", 0);
    const int64_t gqa = gi(p, n_p, "gqa", 1);
    const int64_t nh  = gi(p, n_p, "n_head", gqa);
    const int64_t kvh = (gqa > 0) ? (nh / gqa) : 0;
    if (hd <= 0 || kvh <= 0) return RAD_E_UNSUPPORTED;
    OpdList o;
    for (int i = 0; i < 9; ++i) o.skip();
    o.t_idx({ 1, 1 }, 0, 0, 0);
    o.t_idx({ 1, kvh, RAD_PROKV_STATE_ROWS, hd }, 0, 0, 0);
    return o.finish(operand, out);
}

int bw_shape_gemma4_prokv_update(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M   = gi(p, n_p, "M", 0);
    const int64_t hd  = gi(p, n_p, "head_dim", 0);
    const int64_t nkv = gi(p, n_p, "n_head_kv", 0);
    const uint32_t dt = act_dt(p, n_p);
    if (M <= 0 || hd <= 0 || nkv <= 0) return RAD_E_UNSUPPORTED;
    OpdList o;
    o.t(dt, { M, nkv * hd });
    o.t(dt, { hd });
    o.t_idx({ M }, M);
    o.t_idx({ 2 }, M, -1, RAD_OPD_F_IDX_CU);
    o.t_idx({ 1, 1 }, 0, 0, 0);
    o.t_idx({ 1, nkv, RAD_PROKV_STATE_ROWS, hd }, 0, 0, 0);
    return o.finish(operand, out);
}

int bw_shape_gemma4_prokv_qnr_store(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M   = gi(p, n_p, "M", 0);
    const int64_t hd  = gi(p, n_p, "head_dim", 0);
    const int64_t nq  = gi(p, n_p, "n_head", 0);
    const int64_t nkv = gi(p, n_p, "n_head_kv", 0);
    const int64_t bs  = gi(p, n_p, "block_size", 16);
    const uint32_t dt = act_dt(p, n_p);
    const uint32_t kvd = rad_param_getdt(p, n_p, "kv_dtype");
    const uint32_t kvdt = (kvd == static_cast<uint32_t>(RAD_DT_INVALID))
                        ? static_cast<uint32_t>(RAD_BF16) : kvd;
    if (M <= 0 || hd <= 0 || nq < 0 || nkv <= 0 || bs <= 0) return RAD_E_UNSUPPORTED;
    const int64_t row_e = bw_kv_row_elems(kvdt, hd);
    if (row_e <= 0) return RAD_E_UNSUPPORTED;
    const int64_t nblk = (M + bs - 1) / bs + 1;
    const int64_t nq_eff = (nq > 1) ? nq : 1;
    OpdList o;
    o.t(dt, { M, nq_eff * hd });
    o.t(dt, { M, nkv * hd });
    o.t(dt, { M, nkv * hd });
    o.t_idx({ M }, M);
    o.t(dt, { hd });
    o.t(dt, { hd });
    o.t_idx({ M }, nblk * bs, -1, RAD_OPD_F_IDX_UNIQUE);
    o.t(kvdt, { nblk, nkv, bs, row_e });
    o.t_idx({ 2 }, M, -1, RAD_OPD_F_IDX_CU);
    o.t_idx({ 1 }, 0, M, 0);
    o.t_idx({ 1, 1 }, 0, 0, 0);
    o.t_idx({ 1, nkv, RAD_PROKV_STATE_ROWS, hd }, 0, 0, 0);
    return o.finish(operand, out);
}
#endif

}  /* extern "C" */
