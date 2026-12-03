/* bw_shapes.cpp -- RadKernelInfo::opd_shape hooks for libbw.
 *
 * Pure host C++ (no CUDA headers). Emits exact operand extents, dtypes, and fill domains matching
 * libref/ref_shapes.cpp so rad-kbench and bw_selftest can size and verify every op cold.
 */
#include "bw_plugin.h"
#include "rad_builder.h"
#include "rad_sample.h"

#include <cstdlib>
#include <cstring>
#include <initializer_list>

namespace {

int64_t gi(const RadParam* p, int n_p, const char* k, int64_t dflt) {
    return static_cast<int64_t>(rad_param_getdim(p, n_p, k, dflt));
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

constexpr int64_t BW_SAMPLE_CAND = 64;
constexpr int64_t sample_params_words() {
    return static_cast<int64_t>(sizeof(RadSampleParams) / sizeof(uint32_t));
}

struct OpdList {
    RadOpdDesc d[16];
    int n = 0;

    void t(uint32_t dt, std::initializer_list<int64_t> sh,
           uint32_t fill = RAD_FILL_NORMAL, int64_t idx_max = 0,
           int64_t idx_const = -1, uint32_t flags = 0, int64_t fill_chunk = 0) {
        if (n >= 16) return;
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

    void sample_params(int64_t M, int64_t hist = 0, int64_t mask_rows = 0) {
        t(RAD_F32, { M, sample_params_words() }, RAD_FILL_SAMPLE_PARAMS, mask_rows, -1, 0, hist);
    }

    void skip() {
        if (n >= 16) return;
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

int bw_shape_kv_store(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M  = gi(p, n_p, "M", 0);
    const int64_t hd = gi(p, n_p, "head_dim", 0);
    const int64_t nk = gi(p, n_p, "n_head_kv", 0);
    const int64_t bs = gi(p, n_p, "block_size", 16);
    const uint32_t kdt = act_dt(p, n_p, "kv_dtype");
    const int64_t nb = (M + bs - 1) / bs + 1;
    const int64_t row_el = (kdt == RAD_I8) ? (2 * hd + 4) : (2 * hd);
    OpdList o;
    o.t(RAD_BF16, { M, nk, hd });
    o.t(RAD_BF16, { M, nk, hd });
    o.t(RAD_I32,  { M }, RAD_FILL_INDEX, nb * bs, -1, RAD_OPD_F_IDX_UNIQUE);
    o.t(kdt,      { nb, nk, bs, row_el });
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
    /* Match ref_shapes.cpp:1904-1914: int8 / rotated-int4/6 caches carry inline scales that
     * cannot be drawn at random, and descales are skipped in cold shape probes. */
    if (kdt == static_cast<uint32_t>(RAD_I8) || kdt == static_cast<uint32_t>(RAD_I4R) ||
        kdt == static_cast<uint32_t>(RAD_I6R))
        return RAD_E_UNSUPPORTED;
    OpdList o;
    o.t(qdt, { ns * ql, nh, hd });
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

int bw_shape_qkv_norm_rope_kv_store(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t D   = act_dt(p, n_p);
    const uint32_t KVD = act_dt(p, n_p, "kv_dtype");
    const int64_t M = gi(p, n_p, "M", 0), hd = gi(p, n_p, "head_dim", 0);
    const int64_t nh = gi(p, n_p, "n_head", 0), nk = gi(p, n_p, "n_head_kv", 0);
    const int64_t bs = gi(p, n_p, "block_size", 16);
    if (M <= 0 || hd <= 0 || nk <= 0 || bs <= 0) return RAD_E_UNSUPPORTED;
    const int64_t nblk = (M + bs - 1) / bs + 1;
    const int64_t row_el = (KVD == RAD_I8) ? (2 * hd + 4) : (2 * hd);
    OpdList o;
    if (nh > 0) o.t(D, { M, nh, hd }); else o.skip();
    o.t(D,       { M, nk, hd });
    o.t(D,       { M, nk, hd });
    o.t(RAD_I32, { M }, RAD_FILL_INDEX, 128, -1);
    if (nh > 0) o.t(D, { hd }); else o.skip();
    o.t(D,       { hd });
    o.t(RAD_I32, { M }, RAD_FILL_INDEX, nblk * bs, -1, RAD_OPD_F_IDX_UNIQUE);
    o.t(KVD,     { nblk, nk, bs, row_el });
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

}  /* extern "C" */
