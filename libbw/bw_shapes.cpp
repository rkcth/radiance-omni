/* bw_shapes.cpp -- RadKernelInfo::opd_shape hooks for libbw.
 *
 * Pure host C++ (no CUDA headers). Emits exact operand extents, dtypes, and fill domains matching
 * libref/ref_shapes.cpp so rad-kbench and bw_selftest can size and verify every op cold.
 */
#include "bw_plugin.h"
#include "rad_builder.h"
#include "rad_sample.h"

#include <cstring>
#include <initializer_list>

namespace {

int64_t gi(const RadParam* p, int n_p, const char* k, int64_t dflt) {
    return static_cast<int64_t>(rad_param_getdim(p, n_p, k, dflt));
}

uint32_t act_dt(const RadParam* p, int n_p, const char* key = "dtype") {
    const uint32_t dt = rad_param_getdt(p, n_p, key);
    return dt != RAD_DT_INVALID ? dt : static_cast<uint32_t>(RAD_BF16);
}

struct OpdList {
    RadOpdDesc d[16];
    int n = 0;

    void t(uint32_t dt, std::initializer_list<int64_t> sh,
           uint32_t fill = RAD_FILL_NORMAL, int64_t idx_max = 0,
           int64_t idx_const = -1, uint32_t flags = 0) {
        if (n >= 16) return;
        RadOpdDesc& x = d[n++];
        std::memset(&x, 0, sizeof x);
        x.dtype     = dt;
        x.fill      = fill;
        x.idx_max   = idx_max;
        x.idx_const = idx_const;
        x.flags     = flags;
        for (int64_t v : sh) {
            if (x.rank < RAD_MAX_RANK) x.shape[x.rank++] = v;
        }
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

int bw_shape_cast(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const uint32_t from = act_dt(p, n_p, "from");
    const uint32_t to   = act_dt(p, n_p, "to");
    const int64_t M = gi(p, n_p, "M", 0), n = gi(p, n_p, "n", 0);
    OpdList o;
    o.t(from, { M, n });
    o.t(to,   { M, n });
    return o.finish(operand, out);
}

int bw_shape_rope(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0);
    const int64_t hd = gi(p, n_p, "head_dim", 0);
    const int64_t nh = gi(p, n_p, "n_head", 0);
    const int64_t nkv = gi(p, n_p, "n_head_kv", 0);
    OpdList o;
    o.t(RAD_BF16, { M, (nh + 2 * nkv) * hd });
    o.t(RAD_I32,  { M }, RAD_FILL_INDEX, M > 0 ? M : 1, -1);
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
    const int64_t ql  = gi(p, n_p, "q_len", 1);
    const int64_t hd  = gi(p, n_p, "head_dim", 128);
    const int64_t gqa = gi(p, n_p, "gqa", 1);
    const int64_t bs  = gi(p, n_p, "block_size", 16);
    const int64_t nh  = gi(p, n_p, "n_head", gqa);
    const int64_t nkv = nh >= gqa ? (nh / gqa) : 1;
    const int64_t ns  = gi(p, n_p, "max_seqs", 1);
    const int64_t ctx = gi(p, n_p, "max_ctx", ql > 64 ? ql : 64);
    const int64_t bts = (ctx + bs - 1) / bs;
    const int64_t nb  = ns * bts;
    const uint32_t qdt = act_dt(p, n_p, "q_dtype");
    const uint32_t kdt = act_dt(p, n_p, "kv_dtype");
    const int64_t row_el = (kdt == RAD_I8) ? (2 * hd + 4) : (2 * hd);
    OpdList o;
    o.t(qdt, { ns * ql, nkv * gqa, hd });
    o.t(kdt, { nb, nkv, bs, row_el });
    o.t(RAD_I32, { ns, bts }, RAD_FILL_INDEX, nb, -1);
    o.t(RAD_I32, { ns }, RAD_FILL_INDEX, 0, ctx);
    if (kdt == RAD_F8E4M3) {
        o.t(RAD_F32, { 1 }, RAD_FILL_NORMAL);
        o.t(RAD_F32, { 1 }, RAD_FILL_NORMAL);
    } else {
        o.skip();
        o.skip();
    }
    o.skip();  /* cu_seqlens */
    o.t(qdt, { ns * ql, nkv * gqa, hd });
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
    o.t(D == RAD_F8E4M3 ? static_cast<uint32_t>(RAD_BF16) : D, { M, N });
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
    OpdList o;
    o.t(RAD_I32, { N * K / 8 });
    o.t(RAD_F32, { N * (K / g) });
    o.t(RAD_BF16, { N, K });
    return o.finish(operand, out);
}

int bw_shape_gemm_nt_q(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = gi(p, n_p, "M", 0);
    const int64_t N = gi(p, n_p, "N", 0);
    const int64_t K = gi(p, n_p, "K", 0);
    const int64_t g = gi(p, n_p, "group", 128);
    const int64_t ng = g > 0 ? ((K + g - 1) / g) : 1;
    OpdList o;
    o.t(RAD_BF16, { M, K });
    o.skip();
    o.t(RAD_I8,   { N, K });
    o.t(RAD_BF16, { N, ng });
    o.t(RAD_BF16, { M, N });
    o.skip();
    o.skip();
    return o.finish(operand, out);
}

int bw_shape_sample_topk(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M  = gi(p, n_p, "M", 1);
    const int64_t nv = gi(p, n_p, "n_vocab", 0);
    const int64_t nc = nv < 256 ? nv : 256;
    OpdList o;
    o.t(RAD_F32, { M, nv });
    o.t(RAD_U8,  { M * static_cast<int64_t>(sizeof(RadSampleParams)) });
    o.t(RAD_I32, { M, nc });
    o.t(RAD_F32, { M, nc });
    o.t(RAD_I32, { M, 2 * nc });
    return o.finish(operand, out);
}

int bw_shape_sample_argmax(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M  = gi(p, n_p, "M", 1);
    const int64_t nv = gi(p, n_p, "n_vocab", 0);
    OpdList o;
    o.t(RAD_F32, { M, nv });
    o.t(RAD_U8,  { M * static_cast<int64_t>(sizeof(RadSampleParams)) });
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
    const int64_t rfs   = gi(p, n_p, "router_full_stream", 0);
    const int64_t rw    = (rfs != 0 && hc > 1) ? (hc * n) : n;
    OpdList o;
    o.t(D, { M, hc * n });
    o.t(RAD_F32, { (1 + R) * rw + 2 * R + (ood_r > 0 ? (1 + ood_r * rw) : 0) });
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
