/* ricursive -- Ricursive AI Ripple (e.g. Ripple-65B-Preview): dense PeriNorm decoder with
 * hybrid SWA+RoPE / Global+NoPE attention, per-head Q/K RMSNorm, Value Residual (lerp_sigmoid),
 * sigmoid-gated attention (g_proj), and clamped SwiGLU FFN.
 *
 * Each layer:
 *   h       = input_layernorm(x)                          (plain RMSNorm, wadd=0)
 *   v_in    = lerp(valres, h, sigmoid(value_res_lambda))  (when use_valres)
 *   q, k, v = q_proj(h), k_proj(h), v_proj(v_in)
 *   q, k    = q_norm(q), k_norm(k)                        (per-head RMSNorm, wadd=0)
 *   [if sliding] q, k = rope_neox(q, k)                   (full_attention layers are NoPE)
 *   attn    = attn_paged(q, kv_cache, window = sliding ? sliding_window : 0)
 *   [if gated] attn = sigmoid(g_proj(h)) * attn           (act_mul, act="sigmoid")
 *   x      += post_attention_layernorm(all_reduce(o_proj(attn)))
 *
 *   h       = pre_feedforward_layernorm(x)
 *   ff      = down_proj(swiglu_clamped(gate_up(h), limit=ffn_clamp_threshold))
 *   x      += post_feedforward_layernorm(all_reduce(ff))
 *
 * Weights come from a BF16 or recipe-quantized Ripple checkpoint; the plugin probes layer 0's
 * attn_q encoding and automatically serves plain BF16, rotated int8 / IQ8R, computed-trellis
 * IQR-V4 (u4/u5 fwht128), W4A8/W8A8/W4A16, unrotated i8a8, or GGUF from one plugin. Also
 * supports Ripple's hybrid-SWA/NoPE DFlash2 drafter (`draft.`) and control-vector (`HcProject`)
 * hooks. (RDNA4 `libr4d` and CPU backends; Hermes `<tool_call>` wire format is not yet wired in
 * `core/text`.)
 */
#include <arch/rad_arch.h>
#include <arch/rad_block_dflash2.h>
#include <arch/rad_block_hc.h>
#include <arch/rad_linear.h>
#include "rad_abi_layout.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace ricursive {
using namespace rad::arch;

static constexpr int64_t kPfDraftBytes = 8LL << 20;

static int64_t meta_i(const RadModelMeta* meta, const char* a, const char* b, int64_t def) {
    int64_t v = meta_text_geti(meta, a, INT64_MIN);
    if (v == INT64_MIN && b) v = meta_text_geti(meta, b, INT64_MIN);
    return v == INT64_MIN ? def : v;
}

/* Strictly parse a whitespace/comma/bracket-separated list of unique layer indices in [0, n_layer).
 * Returns the parsed count (>= 0), or a negative RAD_E_* error on malformed, out-of-range,
 * duplicate, or overflowing entries. */
static int parse_layer_ids_strict(const char* tag, const char* s, int64_t n_layer,
                                  int* out, int cap) {
    if (!s || !*s) return 0;
    int n = 0;
    const char* p = s;
    while (*p) {
        while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r' ||
               *p == ',' || *p == '[' || *p == ']') ++p;
        if (!*p) break;
        char* end = nullptr;
        const long long v = std::strtoll(p, &end, 10);
        if (end == p) {
            fprintf(stderr, "radiance: %s: invalid layer id in '%s'\n", tag, s);
            return RAD_E_FORMAT;
        }
        if (v < 0 || v >= n_layer) {
            fprintf(stderr, "radiance: %s: layer id %lld out of range [0, %lld)\n",
                    tag, v, (long long)n_layer);
            return RAD_E_FORMAT;
        }
        for (int i = 0; i < n; ++i) {
            if (out[i] == (int)v) {
                fprintf(stderr, "radiance: %s: duplicate layer id %lld in '%s'\n", tag, v, s);
                return RAD_E_FORMAT;
            }
        }
        if (n >= cap) {
            fprintf(stderr, "radiance: %s: too many layer ids (max %d) in '%s'\n", tag, cap, s);
            return RAD_E_FORMAT;
        }
        out[n++] = (int)v;
        p = end;
    }
    return n;
}

/* ================================================================ attention sub-block */
struct RicursiveAttn {
    struct Wire {
        rad_buf x = 0;        /* [max_tok, n_embd] residual stream */
        rad_buf valres = 0;   /* [max_tok, n_embd] layer-0 embedding seed (0 if !use_valres) */
        ActQ h{};             /* [max_tok, n_embd] pre-normed input; h.x reused for o_proj out */
        ActQ vin{};           /* [max_tok, n_embd] valres-blended v_proj input (if use_valres) */
        rad_buf q = 0;        /* [max_tok, q_dim] */
        rad_buf k = 0;        /* [max_tok, kv_dim] */
        rad_buf v = 0;        /* [max_tok, kv_dim] */
        rad_buf gate = 0;     /* [max_tok, q_dim] (0 if !use_gated_attention) */
        ActQ attn{};          /* [max_tok, q_dim] attention output (and gated output in place) */
        rad_buf post = 0;     /* [max_tok, n_embd] post-attention RMSNorm output */
    };

    struct Src {
        const char* in_norm = nullptr;
        const char* post_norm = nullptr;
        const char* q = nullptr;
        const char* k = nullptr;
        const char* v = nullptr;
        const char* gate = nullptr;
        const char* o = nullptr;
        const char* q_norm = nullptr;
        const char* k_norm = nullptr;
        const char* valres_lambda = nullptr;
        bool use_rope = true;
        int64_t window = 0;   /* 0: full attention */
        bool fold_prev_post = false;  /* fold previous MLP's post + x into nq_h */
        bool defer_add = false;       /* leave w.post for RicursiveMlp's nq_h residual fold */
        rad_weight prev_post_norm = 0; /* non-zero: fuse prev MLP AR + post_norm + add + in_norm */
    };

    Geom g{};
    Wire w{};
    int layer = 0;
    rad_kvgroup kv = 0;
    bool skip_ar_post = false;        /* true when next MLP's sandwich op owns AR + post_norm */
    bool sand_need_hx = false;        /* true when valres or any bf16 linear reads w.h.x */

    rad_weight w_in_norm = 0, w_post_norm = 0, w_q_norm = 0, w_k_norm = 0, w_valres = 0;
    rad_weight w_prev_post_norm = 0;
    LinearQ q{}, k{}, v{}, gate{}, o{};
    NormQuant nq_h{};
    QuantAct q_vin{}, q_attn{};
    rad_op op_sand_exact = 0, op_sand_w6 = 0;
    rad_op op_valres = 0, op_valres_hq = 0;
    rad_op op_q_norm = 0, op_k_norm = 0;
    rad_op op_rope_q = 0, op_rope_k = 0;
    rad_op op_kv_store = 0, op_qkr_store = 0;
    int64_t qkr_rows = 0;
    rad_op op_attn = 0, op_gate_mul = 0, op_gate_hq = 0;
    rad_op op_ar = 0, op_post_norm = 0, op_ar_post_norm = 0, op_ar_post_norm_w6 = 0, op_add = 0;

    int declare(RadBuilder* b, Names& nm, const Geom& geom, int l, rad_kvgroup group,
                const Wire& wire, const Src& src);
    void step(RadCtx* c, const RadBatch* batch) const;
};

inline int RicursiveAttn::declare(RadBuilder* b, Names& nm, const Geom& geom, int l,
                                  rad_kvgroup group, const Wire& wire, const Src& src) {
    g = geom;
    w = wire;
    layer = l;
    kv = group;
    const int64_t q_dim = g.q_dim(), kv_dim = g.kv_dim();

    if (g.world > g.n_head_kv_all) {
        fprintf(stderr, "radiance: ricursive cannot serve world_size = %d with n_head_kv = %lld\n",
                g.world, (long long)g.n_head_kv_all);
        return RAD_E_UNSUPPORTED;
    }

    RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_norm.weight", l), src.in_norm));
    RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.post_attention_norm.weight", l), src.post_norm));
    RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_q_norm.weight", l), src.q_norm));
    RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_k_norm.weight", l), src.k_norm));

    w_in_norm = decl_w(b, nm.f("blk.%d.attn_norm.weight", l), RAD_F32, {g.n_embd},
                       RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));
    w_post_norm = decl_w(b, nm.f("blk.%d.post_attention_norm.weight", l), RAD_F32, {g.n_embd},
                         RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));
    w_q_norm = decl_w(b, nm.f("blk.%d.attn_q_norm.weight", l), RAD_F32, {g.head_dim},
                      RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));
    w_k_norm = decl_w(b, nm.f("blk.%d.attn_k_norm.weight", l), RAD_F32, {g.head_dim},
                      RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));
    if (!w_in_norm || !w_post_norm || !w_q_norm || !w_k_norm) return RAD_E_INVAL;

    if (src.valres_lambda && w.valres) {
        RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_valres_lambda", l), src.valres_lambda));
        w_valres = decl_w(b, nm.f("blk.%d.attn_valres_lambda", l), RAD_F32, {1},
                          RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));
        if (!w_valres) return RAD_E_INVAL;
    }

    /* Pre-norm: try PeriNorm sandwich (AR + prev post_norm + add + in_norm + FWHT + int8) when
     * previous MLP deferred its tail and libr4d serves ar_rmsnorm_post_had_quant_i8g for both
     * exact and compressed wires; otherwise fall back to NormQuant. */
    w_prev_post_norm = src.prev_post_norm;
    if (w_prev_post_norm && g.world == 2 && w.h.q8_fed && w.h.q8_rot && w.h.cg() > 0 &&
        (g.n_embd % w.h.cg()) == 0 && (g.wire_exact || (g.n_embd % kArWire6Chunk) == 0) &&
        !std::strcmp(g.dtype, "bf16") && rad_op_declared(b, "ar_rmsnorm_post_had_quant_i8g")) {
        rad_op w6 = 0;
        if (!g.wire_exact) {
            w6 = RAD_OP_OPT(b, "ar_rmsnorm_post_had_quant_i8g",
                            RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                       RAD_F64("eps", g.eps), RAD_INT("group", w.h.cg()),
                                       RAD_INT("world_size", g.world),
                                       RAD_STR("dtype", g.dtype), RAD_F64("wadd", g.wadd),
                                       RAD_INT("wire", 6)),
                            RAD_WEIGHTS(w_in_norm, w_prev_post_norm));
        }
        if (g.wire_exact || (w6 && rad_op_resolved(b, w6))) {
            const rad_op ex = RAD_OP_OPT(b, "ar_rmsnorm_post_had_quant_i8g",
                                         RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok),
                                                    RAD_INT("n", g.n_embd),
                                                    RAD_F64("eps", g.eps),
                                                    RAD_INT("group", w.h.cg()),
                                                    RAD_INT("world_size", g.world),
                                                    RAD_STR("dtype", g.dtype),
                                                    RAD_F64("wadd", g.wadd),
                                                    RAD_INT("wire", 0)),
                                         RAD_WEIGHTS(w_in_norm, w_prev_post_norm));
            if (ex && rad_op_resolved(b, ex)) {
                op_sand_exact = rw(b, ex, {w.h.x, w.x}, {w.h.x, w.x, w.h.q8, w.h.s8});
                if (w6) op_sand_w6 = rw(b, w6, {w.h.x, w.x}, {w.h.x, w.x, w.h.q8, w.h.s8});
            }
        }
    }
    if (!op_sand_exact) {
        if (src.fold_prev_post && w.h.cq() && w.h.cs()) {
            RAD_ARCH_TRY(nq_h.declare(b, g, w_in_norm, w.post, w.h, g.n_embd, w.x, 0, kArNone));
        } else {
            RAD_ARCH_TRY(nq_h.declare(b, g, w_in_norm, w.x, w.h, g.n_embd, 0, 0, kArNone));
        }
    }

    RAD_ARCH_TRY(q.declare(b, nm, g, nm.f("blk.%d.attn_q", l), q_dim, g.n_embd,
                           RAD_SHARD_ROW, grp_layer(l), {src.q}, w.h, w.q));
    RAD_ARCH_TRY(k.declare(b, nm, g, nm.f("blk.%d.attn_k", l), kv_dim, g.n_embd,
                           RAD_SHARD_ROW, grp_layer(l), {src.k}, w.h, w.k));
    if (src.gate && w.gate) {
        RAD_ARCH_TRY(gate.declare(b, nm, g, nm.f("blk.%d.attn_gate", l), q_dim, g.n_embd,
                                  RAD_SHARD_ROW, grp_layer(l), {src.gate}, w.h, w.gate));
    }

    if (w_valres) {
        RAD_ARCH_TRY(v.probe(b, nm, g, nm.f("blk.%d.attn_v", l), {src.v}));
        const int64_t vg = w.vin.cg();
        if (!g.w_bf16 && w.vin.q8_fed && w.vin.q8_rot && v.probed_i8 &&
            vg > 0 && (g.n_embd % vg) == 0 && !std::strcmp(g.dtype, "bf16") &&
            rad_op_declared(b, "lerp_sigmoid_had_quant_i8g")) {
            op_valres_hq = RAD_OP_OPT(b, "lerp_sigmoid_had_quant_i8g",
                                      RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok),
                                                 RAD_INT("n", g.n_embd),
                                                 RAD_INT("group", vg), RAD_STR("dtype", g.dtype)),
                                      RAD_WEIGHTS(w_valres));
            if (!op_valres_hq || !rad_op_resolved(b, op_valres_hq)) op_valres_hq = 0;
            else op_valres_hq = rw(b, op_valres_hq, {w.valres, w.h.x}, {w.vin.q8, w.vin.s8});
        }
        if (!op_valres_hq) {
            op_valres = rw(b, RAD_OP(b, "lerp_sigmoid",
                              RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                         RAD_STR("dtype", g.dtype)),
                              RAD_WEIGHTS(w_valres)),
                           {w.valres, w.h.x}, {w.vin.x});
            if (!op_valres) return RAD_E_INVAL;
            if (w.vin.cq() && w.vin.cs()) RAD_ARCH_TRY(q_vin.declare(b, g, w.vin, g.n_embd));
        }
        RAD_ARCH_TRY(v.declare(b, nm, g, nm.f("blk.%d.attn_v", l), kv_dim, g.n_embd,
                               RAD_SHARD_ROW, grp_layer(l), {src.v}, w.vin, w.v));
    } else {
        RAD_ARCH_TRY(v.declare(b, nm, g, nm.f("blk.%d.attn_v", l), kv_dim, g.n_embd,
                               RAD_SHARD_ROW, grp_layer(l), {src.v}, w.h, w.v));
    }
    /* Check actual post-declare LinearQ fields (reads_x is only populated by probe()). */
    auto needs_bf16 = [](const LinearQ& ln) {
        return ln.bf16 || ln.ggml != nullptr || ln.w4 || ln.row_i8 || (ln.i8 && ln.op_q != 0);
    };
    sand_need_hx = (w_valres != 0) || needs_bf16(q) || needs_bf16(k) ||
                   (!w_valres && needs_bf16(v)) || (src.gate && w.gate && needs_bf16(gate));

    auto head_norm = [&](int64_t heads, rad_weight wt) {
        return RAD_OP(b, "rmsnorm",
                      RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok * heads), RAD_INT("n", g.head_dim),
                                 RAD_F64("eps", g.eps), RAD_F64("wadd", g.wadd_qk),
                                 RAD_STR("dtype", g.dtype)),
                      RAD_WEIGHTS(wt));
    };
    op_q_norm = rw(b, head_norm(g.n_head, w_q_norm), {w.q}, {w.q});
    op_k_norm = rw(b, head_norm(g.n_head_kv, w_k_norm), {w.k}, {w.k});
    if (src.use_rope) {
        op_rope_q = rw(b, decl_rope(b, g, g.max_tok, g.head_dim, g.n_head, 0, g.head_dim, "neox"),
                       {w.q}, {w.q});
        op_rope_k = rw(b, decl_rope(b, g, g.max_tok, g.head_dim, g.n_head_kv, 0, g.head_dim,
                                    "neox"),
                       {w.k}, {w.k});
    }

    /* Declare op_attn BEFORE op_kv_store / op_qkr_store so rad_kv_block_size(b, kv) can read
     * the resolved attention kernel's block_size constraint (spec §7.2). */
    op_attn = rw(b, RAD_OP(b, "attn_paged",
                      RAD_PARAMS(RAD_RANGE("q_len", 1, g.max_tok),
                                 RAD_INT("head_dim", g.head_dim),
                                 RAD_INT("gqa", g.gqa()), RAD_INT("causal", 1),
                                 RAD_INT("window", src.window), RAD_INT("n_head", g.n_head),
                                 RAD_INT("block_size", RAD_KV_BLOCK),
                                 RAD_INT("max_seqs", g.max_seqs), RAD_INT("max_ctx", g.max_ctx),
                                 RAD_STR("q_dtype", g.dtype), RAD_STR("kv_dtype", g.kv_dtype)),
                      RAD_NOWEIGHTS),
                 {w.q}, {w.attn.x});

    op_kv_store = rw(b, RAD_OP(b, "kv_store",
                         RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("head_dim", g.head_dim),
                                    RAD_INT("n_head_kv", g.n_head_kv),
                                    RAD_INT("block_size", rad_kv_block_size(b, kv)),
                                    RAD_STR("kv_dtype", g.kv_dtype)),
                         RAD_NOWEIGHTS),
                     {w.k, w.v}, {});

    if (g.head_dim == 128 && !std::strcmp(g.dtype, "bf16") &&
        (!std::strcmp(g.kv_dtype, "bf16") || !std::strcmp(g.kv_dtype, "i8")) &&
        !g.rope_mc && g.yarn.factor == 0.0f &&
        rad_op_declared(b, "qkv_norm_rope_kv_store")) {
        qkr_rows = qk_fuse_rows(g);
        op_qkr_store = RAD_OP_OPT(b, "qkv_norm_rope_kv_store",
                         RAD_PARAMS(RAD_RANGE("M", 1, qkr_rows), RAD_INT("head_dim", g.head_dim),
                                    RAD_INT("n_head", g.n_head), RAD_INT("n_head_kv", g.n_head_kv),
                                    RAD_F64("theta", g.theta), RAD_F64("eps", g.eps),
                                    RAD_F64("scale", g.rope_scale), RAD_STR("mode", "neox"),
                                    RAD_F64("wadd", g.wadd_qk), RAD_STR("dtype", g.dtype),
                                    RAD_INT("v_norm", 0),
                                    RAD_INT("rotary_dim", src.use_rope ? g.head_dim : 0),
                                    RAD_INT("block_size", rad_kv_block_size(b, kv)),
                                    RAD_STR("kv_dtype", g.kv_dtype)),
                         RAD_WEIGHTS(w_q_norm, w_k_norm));
        if (!op_qkr_store || !rad_op_resolved(b, op_qkr_store)) op_qkr_store = 0;
        if (op_qkr_store)
            op_qkr_store = rw(b, op_qkr_store, {w.q, w.k, w.v}, {w.q, w.k, w.v});
    }

    RAD_ARCH_TRY(o.probe(b, nm, g, nm.f("blk.%d.attn_output", l), {src.o}));
    if (src.gate && w.gate) {
        const int64_t cg = w.attn.cg();
        if (!g.w_bf16 && w.attn.q8_fed && w.attn.q8_rot && o.probed_i8 &&
            cg > 0 && (q_dim % cg) == 0 && !std::strcmp(g.dtype, "bf16") &&
            rad_op_declared(b, "gate_had_quant_i8g")) {
            op_gate_hq = RAD_OP_OPT(b, "gate_had_quant_i8g",
                                    RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", q_dim),
                                               RAD_INT("group", cg), RAD_STR("dtype", g.dtype),
                                               RAD_STR("act", "sigmoid")),
                                    RAD_NOWEIGHTS);
            if (!op_gate_hq || !rad_op_resolved(b, op_gate_hq)) op_gate_hq = 0;
            else op_gate_hq = rw(b, op_gate_hq, {w.gate, w.attn.x}, {w.attn.q8, w.attn.s8});
        }
        if (!op_gate_hq) {
            op_gate_mul = rw(b, RAD_OP(b, "act_mul",
                                 RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", q_dim),
                                            RAD_STR("act", "sigmoid"), RAD_STR("dtype", g.dtype)),
                                 RAD_NOWEIGHTS),
                             {w.gate, w.attn.x}, {w.attn.x});
            if (!op_gate_mul) return RAD_E_INVAL;
        }
    }

    if (!op_gate_hq && w.attn.cq() && w.attn.cs()) RAD_ARCH_TRY(q_attn.declare(b, g, w.attn, q_dim));
    RAD_ARCH_TRY(o.declare(b, nm, g, nm.f("blk.%d.attn_output", l), g.n_embd, q_dim,
                           RAD_SHARD_COL, grp_layer(l), {src.o}, w.attn, w.h.x));

    if (g.world > 1) op_ar = decl_all_reduce(b, g, w.h.x);
    op_post_norm = rw(b, RAD_OP(b, "rmsnorm",
                          RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                     RAD_F64("eps", g.eps), RAD_F64("wadd", g.wadd),
                                     RAD_STR("dtype", g.dtype)),
                          RAD_WEIGHTS(w_post_norm)),
                      {w.h.x}, {w.post});
    if (g.world == 2 && (g.n_embd % 8) == 0 && !std::strcmp(g.dtype, "bf16") &&
        rad_op_declared(b, "ar_rmsnorm")) {
        op_ar_post_norm = RAD_OP_OPT(b, "ar_rmsnorm",
                                     RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok),
                                                RAD_INT("n", g.n_embd),
                                                RAD_F64("eps", g.eps),
                                                RAD_INT("world_size", g.world),
                                                RAD_STR("dtype", g.dtype),
                                                RAD_F64("wadd", g.wadd),
                                                RAD_INT("wire", 0)),
                                     RAD_WEIGHTS(w_post_norm));
        if (!op_ar_post_norm || !rad_op_resolved(b, op_ar_post_norm)) op_ar_post_norm = 0;
        else op_ar_post_norm = rw(b, op_ar_post_norm, {w.h.x}, {w.h.x, w.post});
        if (op_ar_post_norm && !g.wire_exact && (g.n_embd % kArWire6Chunk) == 0) {
            op_ar_post_norm_w6 = RAD_OP_OPT(b, "ar_rmsnorm",
                                            RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok),
                                                       RAD_INT("n", g.n_embd),
                                                       RAD_F64("eps", g.eps),
                                                       RAD_INT("world_size", g.world),
                                                       RAD_STR("dtype", g.dtype),
                                                       RAD_F64("wadd", g.wadd),
                                                       RAD_INT("wire", 6)),
                                            RAD_WEIGHTS(w_post_norm));
            if (!op_ar_post_norm_w6 || !rad_op_resolved(b, op_ar_post_norm_w6))
                op_ar_post_norm_w6 = 0;
            else
                op_ar_post_norm_w6 = rw(b, op_ar_post_norm_w6, {w.h.x}, {w.h.x, w.post});
        }
    }
    if (!src.defer_add) {
        op_add = rw(b, RAD_OP(b, "add",
                        RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                   RAD_STR("dtype", g.dtype)),
                        RAD_NOWEIGHTS),
                    {w.x, w.post}, {w.x});
    }

    const bool rope_ok = !src.use_rope || op_qkr_store || (op_rope_q && op_rope_k);
    return op_attn && op_kv_store && rope_ok && op_post_norm && (src.defer_add || op_add) &&
           (op_qkr_store || (op_q_norm && op_k_norm))
               ? RAD_OK : RAD_E_INVAL;
}

inline void RicursiveAttn::step(RadCtx* c, const RadBatch* batch) const {
    const RadKVGroupBatch* kvb = kv_batch(batch, kv);
    const int32_t* slot = kvb ? kvb->slot_mapping : nullptr;
    const int32_t* table = kvb ? kvb->block_table : nullptr;
    const int32_t* used = kvb ? kvb->seqused : nullptr;
    const int64_t T = batch->n_tok;

    const rad_op sand = (op_sand_w6 && !ar_wire_is_exact(g, T)) ? op_sand_w6 : op_sand_exact;
    if (sand) {
        RAD_ISSUE_N(c, sand, T, brows(w.h.x, T), brows(w.x, T), RAD_W(w_in_norm),
                    brows(w.h.q8, T), brows(w.h.s8, T),
                    sand_need_hx ? brows(w.h.x, T) : RAD_NONE, RAD_W(w_prev_post_norm));
    } else {
        nq_h.step(c, T);
    }
    q.step(c, w.h, w.q, T);
    k.step(c, w.h, w.k, T);
    if (op_gate_mul || op_gate_hq) gate.step(c, w.h, w.gate, T);

    if (op_valres_hq) {
        RAD_ISSUE_N(c, op_valres_hq, T, brows(w.valres, T), brows(w.h.x, T), RAD_W(w_valres),
                    brows(w.vin.q8, T), brows(w.vin.s8, T), RAD_NONE);
        v.step(c, w.vin, w.v, T);
    } else if (op_valres) {
        RAD_ISSUE(c, op_valres, brows(w.valres, T), brows(w.h.x, T), RAD_W(w_valres),
                  brows(w.vin.x, T));
        q_vin.step(c, T);
        v.step(c, w.vin, w.v, T);
    } else {
        v.step(c, w.h, w.v, T);
    }

    if (op_qkr_store && T <= qkr_rows) {
        RAD_ISSUE_N(c, op_qkr_store, T, brows(w.q, T), brows(w.k, T), brows(w.v, T),
                    rope_posmc(g, batch, T), RAD_W(w_q_norm), RAD_W(w_k_norm),
                    praw(slot, RAD_I32, T), kv_cache(kv, layer));
    } else {
        RAD_ISSUE_N(c, op_q_norm, T * g.n_head, brows(w.q, T), RAD_W(w_q_norm), brows(w.q, T));
        RAD_ISSUE_N(c, op_k_norm, T * g.n_head_kv, brows(w.k, T), RAD_W(w_k_norm), brows(w.k, T));
        if (op_rope_q) {
            RAD_ISSUE(c, op_rope_q, brows(w.q, T), rope_posmc(g, batch, T));
            RAD_ISSUE(c, op_rope_k, brows(w.k, T), rope_posmc(g, batch, T));
        }
        RAD_ISSUE(c, op_kv_store, brows(w.k, T), brows(w.v, T), praw(slot, RAD_I32, T),
                  kv_cache(kv, layer));
    }

    RAD_ISSUE_N(c, op_attn, batch->max_q_len, brows(w.q, T), kv_cache(kv, layer),
                praw2(table, RAD_I32, batch->n_seq, kvb ? kvb->block_table_pitch : 0),
                praw(used, RAD_I32, batch->n_seq), RAD_NONE, RAD_NONE,
                praw(batch->cu_seqlens, RAD_I32, batch->n_seq + 1),
                brows(w.attn.x, T));

    if (op_gate_hq) {
        RAD_ISSUE_N(c, op_gate_hq, T, brows(w.gate, T), brows(w.attn.x, T),
                    brows(w.attn.q8, T), brows(w.attn.s8, T), RAD_NONE);
    } else {
        if (op_gate_mul) {
            RAD_ISSUE(c, op_gate_mul, brows(w.gate, T), brows(w.attn.x, T), brows(w.attn.x, T));
        }
        q_attn.step(c, T);
    }
    o.step(c, w.attn, w.h.x, T);
    if (!skip_ar_post) {
        if (op_ar_post_norm && ar_wire_is_exact(g, T)) {
            RAD_ISSUE_N(c, op_ar_post_norm, T, brows(w.h.x, T), RAD_NONE,
                        RAD_W(w_post_norm), brows(w.post, T));
        } else if (op_ar_post_norm_w6) {
            RAD_ISSUE_N(c, op_ar_post_norm_w6, T, brows(w.h.x, T), RAD_NONE,
                        RAD_W(w_post_norm), brows(w.post, T));
        } else {
            if (op_ar) RAD_ISSUE_N(c, op_ar, T * g.n_embd, brows(w.h.x, T), RAD_NONE);
            RAD_ISSUE(c, op_post_norm, brows(w.h.x, T), RAD_W(w_post_norm), brows(w.post, T));
        }
        if (op_add) RAD_ISSUE(c, op_add, brows(w.x, T), brows(w.post, T), brows(w.x, T));
    }
}

/* ================================================================ FFN sub-block (PeriNorm) */
struct RicursiveMlp {
    struct Wire {
        rad_buf x = 0;        /* [max_tok, n_embd] residual stream */
        ActQ h{};             /* [max_tok, n_embd] pre-normed input; h.x reused for down_proj out */
        rad_buf gate_up = 0;  /* [max_tok, 2 * n_ff] */
        ActQ ffn{};           /* [max_tok, n_ff] clamped SwiGLU output */
        rad_buf post = 0;     /* [max_tok, n_embd] post-FFN RMSNorm output */
    };

    struct Src {
        const char* pre_norm = nullptr;
        const char* post_norm = nullptr;
        const char* gate = nullptr;
        const char* up = nullptr;
        const char* down = nullptr;
        double clamp_limit = 0.0;
        bool fold_prev_post = false;
        bool defer_add = false;
        rad_weight prev_post_norm = 0; /* non-zero: fuse prev Attn AR + post_norm + add + pre_norm */
    };

    Geom g{};
    Wire w{};
    bool skip_ar_post = false;
    bool sand_need_hx = false;
    rad_weight w_pre_norm = 0, w_post_norm = 0, w_prev_post_norm = 0;
    NormQuant nq_h{};
    LinearQ gate_up{}, down{};
    GateQuant gq{};
    rad_op op_sand_exact = 0, op_sand_w6 = 0;
    rad_op op_gu_gated = 0;
    int64_t gated_rows = 0;
    bool gated_need_x = false;
    rad_op op_ar = 0, op_post_norm = 0, op_ar_post_norm = 0, op_ar_post_norm_w6 = 0, op_add = 0;

    int declare(RadBuilder* b, Names& nm, const Geom& geom, int l,
                const Wire& wire, const Src& src);
    void step(RadCtx* c, const RadBatch* batch) const;
};

inline int RicursiveMlp::declare(RadBuilder* b, Names& nm, const Geom& geom, int l,
                                 const Wire& wire, const Src& src) {
    g = geom;
    w = wire;
    RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.ffn_norm.weight", l), src.pre_norm));
    RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.post_ffw_norm.weight", l), src.post_norm));
    w_pre_norm = decl_w(b, nm.f("blk.%d.ffn_norm.weight", l), RAD_F32, {g.n_embd},
                        RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));
    w_post_norm = decl_w(b, nm.f("blk.%d.post_ffw_norm.weight", l), RAD_F32, {g.n_embd},
                         RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));
    if (!w_pre_norm || !w_post_norm) return RAD_E_INVAL;

    w_prev_post_norm = src.prev_post_norm;
    if (w_prev_post_norm && g.world == 2 && w.h.q8_fed && w.h.q8_rot && w.h.cg() > 0 &&
        (g.n_embd % w.h.cg()) == 0 && (g.wire_exact || (g.n_embd % kArWire6Chunk) == 0) &&
        !std::strcmp(g.dtype, "bf16") && rad_op_declared(b, "ar_rmsnorm_post_had_quant_i8g")) {
        rad_op w6 = 0;
        if (!g.wire_exact) {
            w6 = RAD_OP_OPT(b, "ar_rmsnorm_post_had_quant_i8g",
                            RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                       RAD_F64("eps", g.eps), RAD_INT("group", w.h.cg()),
                                       RAD_INT("world_size", g.world),
                                       RAD_STR("dtype", g.dtype), RAD_F64("wadd", g.wadd),
                                       RAD_INT("wire", 6)),
                            RAD_WEIGHTS(w_pre_norm, w_prev_post_norm));
        }
        if (g.wire_exact || (w6 && rad_op_resolved(b, w6))) {
            const rad_op ex = RAD_OP_OPT(b, "ar_rmsnorm_post_had_quant_i8g",
                                         RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok),
                                                    RAD_INT("n", g.n_embd),
                                                    RAD_F64("eps", g.eps),
                                                    RAD_INT("group", w.h.cg()),
                                                    RAD_INT("world_size", g.world),
                                                    RAD_STR("dtype", g.dtype),
                                                    RAD_F64("wadd", g.wadd),
                                                    RAD_INT("wire", 0)),
                                         RAD_WEIGHTS(w_pre_norm, w_prev_post_norm));
            if (ex && rad_op_resolved(b, ex)) {
                op_sand_exact = rw(b, ex, {w.h.x, w.x}, {w.h.x, w.x, w.h.q8, w.h.s8});
                if (w6) op_sand_w6 = rw(b, w6, {w.h.x, w.x}, {w.h.x, w.x, w.h.q8, w.h.s8});
            }
        }
    }
    if (!op_sand_exact) {
        if (src.fold_prev_post && w.h.cq() && w.h.cs()) {
            RAD_ARCH_TRY(nq_h.declare(b, g, w_pre_norm, w.post, w.h, g.n_embd, w.x, 0, kArNone));
        } else {
            RAD_ARCH_TRY(nq_h.declare(b, g, w_pre_norm, w.x, w.h, g.n_embd, 0, 0, kArNone));
        }
    }
    RAD_ARCH_TRY(gate_up.declare(b, nm, g, nm.f("blk.%d.ffn_gate_up", l), 2 * g.n_ff, g.n_embd,
                                 RAD_SHARD_ROW, grp_layer(l), {src.gate, src.up}, w.h, w.gate_up,
                                 0, {g.n_ff, g.n_ff}));
    sand_need_hx = gate_up.bf16 || gate_up.ggml != nullptr || gate_up.w4 || gate_up.row_i8 ||
                   (gate_up.i8 && gate_up.op_q != 0);

    RAD_ARCH_TRY(down.probe(b, nm, g, nm.f("blk.%d.ffn_down", l), {src.down}));
    gq.fuse_clamped = true;
    const bool plain_ffn = !w.ffn.cq() && !w.ffn.cs();
    Geom g_gq = g;
    if (plain_ffn) g_gq.w_bf16 = true;
    const bool down_fed = w.ffn.q8_fed && down.probed_i8;
    const bool need_x = g_gq.w_bf16 || (down.reads_x && !down_fed);
    RAD_ARCH_TRY(gq.declare(b, g_gq, w.gate_up, w.ffn, g.n_ff, "silu", 0, need_x, false,
                            src.clamp_limit, false));
    if (gate_up.iqr && !gate_up.f32_scale && w.h.q8_fed && w.h.q8_rot &&
        w.ffn.q8_fed && w.ffn.q8_rot && w.h.cg() == RAD_SCALE_GROUP &&
        w.ffn.cg() == RAD_SCALE_GROUP) {
        gated_need_x = need_x;
        op_gu_gated = decl_gated_fold_iqr(
            b, g.max_tok, gate_up.N, gate_up.K, gate_up.w, gate_up.ws, {w.h.q8, w.h.s8},
            gated_need_x ? std::initializer_list<rad_buf>{w.ffn.q8, w.ffn.s8, w.ffn.x}
                         : std::initializer_list<rad_buf>{w.ffn.q8, w.ffn.s8},
            &gated_rows, src.clamp_limit);
    }
    RAD_ARCH_TRY(down.declare(b, nm, g, nm.f("blk.%d.ffn_down", l), g.n_embd, g.n_ff,
                              RAD_SHARD_COL, grp_layer(l), {src.down}, w.ffn, w.h.x));
    /* Safety net for mixed-format checkpoints where down ended up needing BF16 w.ffn.x (e.g.
     * unrotated w8 down behind rotated w.ffn): fall back to unfused gate_up + gq. */
    if (op_gu_gated && !gated_need_x &&
        (down.bf16 || down.ggml != nullptr || down.w4 || down.row_i8 ||
         (down.i8 && down.op_q != 0))) {
        op_gu_gated = 0;
    }

    if (g.world > 1) op_ar = decl_all_reduce(b, g, w.h.x);
    op_post_norm = rw(b, RAD_OP(b, "rmsnorm",
                          RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                     RAD_F64("eps", g.eps), RAD_F64("wadd", g.wadd),
                                     RAD_STR("dtype", g.dtype)),
                          RAD_WEIGHTS(w_post_norm)),
                      {w.h.x}, {w.post});
    if (g.world == 2 && (g.n_embd % 8) == 0 && !std::strcmp(g.dtype, "bf16") &&
        rad_op_declared(b, "ar_rmsnorm")) {
        op_ar_post_norm = RAD_OP_OPT(b, "ar_rmsnorm",
                                     RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok),
                                                RAD_INT("n", g.n_embd),
                                                RAD_F64("eps", g.eps),
                                                RAD_INT("world_size", g.world),
                                                RAD_STR("dtype", g.dtype),
                                                RAD_F64("wadd", g.wadd),
                                                RAD_INT("wire", 0)),
                                     RAD_WEIGHTS(w_post_norm));
        if (!op_ar_post_norm || !rad_op_resolved(b, op_ar_post_norm)) op_ar_post_norm = 0;
        else op_ar_post_norm = rw(b, op_ar_post_norm, {w.h.x}, {w.h.x, w.post});
        if (op_ar_post_norm && !g.wire_exact && (g.n_embd % kArWire6Chunk) == 0) {
            op_ar_post_norm_w6 = RAD_OP_OPT(b, "ar_rmsnorm",
                                            RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok),
                                                       RAD_INT("n", g.n_embd),
                                                       RAD_F64("eps", g.eps),
                                                       RAD_INT("world_size", g.world),
                                                       RAD_STR("dtype", g.dtype),
                                                       RAD_F64("wadd", g.wadd),
                                                       RAD_INT("wire", 6)),
                                            RAD_WEIGHTS(w_post_norm));
            if (!op_ar_post_norm_w6 || !rad_op_resolved(b, op_ar_post_norm_w6))
                op_ar_post_norm_w6 = 0;
            else
                op_ar_post_norm_w6 = rw(b, op_ar_post_norm_w6, {w.h.x}, {w.h.x, w.post});
        }
    }
    if (!src.defer_add) {
        op_add = rw(b, RAD_OP(b, "add",
                        RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                   RAD_STR("dtype", g.dtype)),
                        RAD_NOWEIGHTS),
                    {w.x, w.post}, {w.x});
    }
    return op_post_norm && (src.defer_add || op_add) ? RAD_OK : RAD_E_INVAL;
}

inline void RicursiveMlp::step(RadCtx* c, const RadBatch* batch) const {
    const int64_t T = batch->n_tok;
    const rad_op sand = (op_sand_w6 && !ar_wire_is_exact(g, T)) ? op_sand_w6 : op_sand_exact;
    if (sand) {
        RAD_ISSUE_N(c, sand, T, brows(w.h.x, T), brows(w.x, T), RAD_W(w_pre_norm),
                    brows(w.h.q8, T), brows(w.h.s8, T),
                    sand_need_hx ? brows(w.h.x, T) : RAD_NONE, RAD_W(w_prev_post_norm));
    } else {
        nq_h.step(c, T);
    }
    if (op_gu_gated && T <= gated_rows) {
        RAD_ISSUE_N(c, op_gu_gated, T, brows(w.h.q8, T), brows(w.h.s8, T),
                    RAD_W(gate_up.w), RAD_W(gate_up.ws),
                    brows(w.ffn.q8, T), brows(w.ffn.s8, T),
                    gated_need_x ? brows(w.ffn.x, T) : RAD_NONE);
    } else {
        gate_up.step(c, w.h, w.gate_up, T);
        gq.step(c, w.gate_up, T);
    }
    down.step(c, w.ffn, w.h.x, T);
    if (!skip_ar_post) {
        if (op_ar_post_norm && ar_wire_is_exact(g, T)) {
            RAD_ISSUE_N(c, op_ar_post_norm, T, brows(w.h.x, T), RAD_NONE,
                        RAD_W(w_post_norm), brows(w.post, T));
        } else if (op_ar_post_norm_w6) {
            RAD_ISSUE_N(c, op_ar_post_norm_w6, T, brows(w.h.x, T), RAD_NONE,
                        RAD_W(w_post_norm), brows(w.post, T));
        } else {
            if (op_ar) RAD_ISSUE_N(c, op_ar, T * g.n_embd, brows(w.h.x, T), RAD_NONE);
            RAD_ISSUE(c, op_post_norm, brows(w.h.x, T), RAD_W(w_post_norm), brows(w.post, T));
        }
        if (op_add) RAD_ISSUE(c, op_add, brows(w.x, T), brows(w.post, T), brows(w.x, T));
    }
}

/* ================================================================ model */
struct Layer {
    bool sliding = false;
    RicursiveAttn attn{};
    RicursiveMlp mlp{};
    HcProject proj{};
    HcCastRoute cast_route{};
    HcCastAdd cast_add{};
};

struct Model {
    Names nm{};
    Geom g{};
    bool trunk_rot = false;
    int64_t trunk_g8 = RAD_SCALE_GROUP;
    bool use_valres = false;
    bool use_gated_attn = true;
    double embed_scale = 1.0;
    double ffn_clamp = 0.0;

    rad_kvgroup kv_full = 0, kv_win = 0;

    rad_buf x = 0, valres = 0, post = 0, h_out = 0, logits = 0;
    ActQ h{}, vin{}, attn{}, ffn{};
    rad_buf q = 0, k = 0, v = 0, gate = 0, gate_up = 0;

    /* Control vectors & CAST v3+ routing/steering */
    rad_buf b_proj_on = 0;
    rad_buf b_cast_on = 0;

    rad_weight token = 0, final_norm = 0, lm_head = 0;
    rad_op embed = 0, embed_ar = 0, valres_copy = 0, final_rms = 0, gather = 0, logits_op = 0;
    std::vector<Layer> layers;

    /* Optional DFlash2 drafter (`draft.`) */
    enum { MAX_TAPS = 16 };
    int tap_layer[MAX_TAPS]{};
    int n_taps = 0;
    rad_buf b_dfsrc = 0;
    rad_op op_tap = 0;
    rad_kvgroup kv_draft = 0, kv_draft_full = 0;
    Dflash2::Wire dfw{};
    Dflash2 df{};
    bool have_df = false;
};

static Model g_model[MAX_SLOTS];

static int declare_dflash2(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx,
                           Model& m, int base_layer) {
    Names& nm = m.nm;
    Geom dg{};
    RAD_ARCH_TRY(drafter_geom(dg, m.g, meta, "DFlash2"));

    Dflash2::Config dc{};
    dc.prefetch    = ctx->weight_prefetch_off ? 0 : kPfDraftBytes;
    dc.n_taps      = m.n_taps;
    dc.block       = ctx->max_spec + 1;
    dc.short_block = 1;   /* rad_drafter_short_block below for c >= 4 throughput */
    dc.taps        = rad_meta_geti(meta, "draft.dflash_config.conv_kernel_size", 2);
    dc.group       = rad_meta_geti(meta, "draft.dflash_config.conv_group_size", 16);
    dc.sel_rank    = rad_meta_geti(meta, "draft.dflash_config.selector_rank", 0);
    dc.sel_topk    = rad_meta_geti(meta, "draft.dflash_config.selector_top_k", 0);
    dc.causal      = meta_text_getb(meta, "is_causal", false, "draft.") ? 1 : 0;
    if (meta_text_getb(meta, "use_sliding_window", false, "draft."))
        dc.window = rad_meta_geti(meta, "draft.dflash_config.swa_window_size",
                                  rad_meta_geti(meta, "draft.sliding_window", 0));

    if (dg.n_layer <= 0 || dg.n_layer > 32) {
        fprintf(stderr, "radiance: ricursive: DFlash2 layer count %lld out of range [1, 32]\n",
                (long long)dg.n_layer);
        return RAD_E_UNSUPPORTED;
    }

    /* Per-layer hybrid full/sliding schedule and NoPE layers (Ripple-65B-Preview-DFlash2:
     * 4 sliding+RoPE layers + layer 4 full+NoPE). */
    int64_t n_df_full = 0, n_df_win = 0;
    if (const char* lt = rad_meta_gets(meta, "draft.layer_types", nullptr)) {
        std::vector<int> dkinds;
        RAD_ARCH_TRY(parse_layer_kinds("ricursive/dflash2", lt, {"full_attention"},
                                       "sliding_attention", &dkinds));
        if ((int64_t)dkinds.size() != dg.n_layer) return RAD_E_FORMAT;
        for (int64_t l = 0; l < dg.n_layer; ++l) {
            if (dkinds[(size_t)l]) { dc.full_attn_mask |= (1u << l); ++n_df_full; }
            else ++n_df_win;
        }
    } else {
        n_df_win = dg.n_layer;
    }
    if (const char* nr = rad_meta_gets(meta, "draft.no_rope_layers", nullptr)) {
        int nr_ids[32];
        const int n_nr = parse_layer_ids_strict("ricursive/dflash2/no_rope_layers", nr,
                                                dg.n_layer, nr_ids, 32);
        if (n_nr < 0) return n_nr;
        for (int i = 0; i < n_nr; ++i) dc.no_rope_mask |= (1u << nr_ids[i]);
    }

    if (dc.sel_rank <= 0 || dc.sel_topk <= 0) {
        fprintf(stderr, "radiance: ricursive: DFlash2 drafter states no selector geometry "
                        "(rank %lld, top_k %lld)\n", (long long)dc.sel_rank, (long long)dc.sel_topk);
        return RAD_E_INVAL;
    }

    const long long trained = rad_meta_geti(meta, "draft.dflash_config.block_size", 0);
    if (dc.block < 2 || (dc.block & (dc.block - 1))) {
        fprintf(stderr, "radiance: ricursive: DFlash2 block size must be a power of two "
                        "(max_spec=%d -> block=%lld, trained=%lld)\n",
                ctx->max_spec, (long long)dc.block, trained);
        return RAD_E_UNSUPPORTED;
    }
    if (trained > 0 && dc.block != trained) {
        rad_note(b, "DFlash2 drafter was trained at block_size=%lld; running at block=%lld "
                    "(--num-speculative-tokens %d) may reduce acceptance",
                 trained, (long long)dc.block, ctx->max_spec);
    }

    const double escale = rad_meta_getf(meta, "draft.dflash_config.input_embedding_scale", 1.0);
    const double omul   = rad_meta_getf(meta, "draft.dflash_config.output_multiplier", 1.0);
    const double scap   = rad_meta_getf(meta, "draft.dflash_config.final_logit_softcapping", 0.0);
    if (escale != 1.0 || omul != 1.0 || scap != 0.0) {
        fprintf(stderr, "radiance: ricursive: unsupported DFlash2 scaling (%g / %g / %g)\n",
                escale, omul, scap);
        return RAD_E_UNSUPPORTED;
    }

    const int32_t mask_id = (int32_t)rad_meta_geti(meta, "draft.dflash_config.mask_token_id", -1);
    if (mask_id < 0 || (int64_t)mask_id >= dg.n_vocab_all) {
        fprintf(stderr, "radiance: ricursive: DFlash2 checkpoint declares invalid mask_token_id %d\n",
                mask_id);
        return RAD_E_FORMAT;
    }
    /* Mask padded vocabulary rows (e.g. Ripple-65B-Preview: 100278..100351) out of the 2-bit
     * draft head's top-k so quantization noise cannot propose non-token IDs. Keep mask_token_id
     * itself valid for embed_lookup. */
    int64_t vocab_real = meta_i(meta, "unpadded_vocab_size", "vocab_real", 0);
    const int64_t pad_id = meta_i(meta, "pad_token_id", "tokenizer.ggml.padding_token_id", 0);
    if (vocab_real <= 0 && mask_id > 0 && (int64_t)mask_id < dg.n_vocab_all &&
        (pad_id <= 0 || (int64_t)mask_id > pad_id))
        vocab_real = (int64_t)mask_id;
    if (vocab_real > 0 && vocab_real < dg.n_vocab_all) dc.vocab_real = vocab_real;

    /* Split drafter KV when layers mix sliding_attention and full_attention (Ripple's DFlash2:
     * 4 layers at window=4096 + layer 4 capped at its 16384-token training horizon). Splitting
     * reclaims ~2 GiB/card of KV VRAM and keeps layer 4 inside its trained NoPE distribution. */
    const int64_t draft_full_win =
        rad_meta_geti(meta, "draft.dflash_config.training_context", 16384);
    int64_t drf_window = dc.window;
    if (n_df_full > 0 && n_df_win > 0 && dc.window > 0) {
        RadKVGroupDecl kw{};
        kw.kind      = RAD_KV_WINDOW;
        kw.dtype     = rad_kv_cache_dtype(ctx, RAD_BF16);
        kw.window    = dc.window;
        kw.n_head_kv = dg.n_head_kv;
        kw.head_dim  = dg.head_dim;
        m.kv_draft = rad_decl_kv_group(b, nm.f("kv_draft_win"), &kw);
        if (!m.kv_draft) return RAD_E_INVAL;

        RadKVGroupDecl kf = kw;
        kf.kind   = draft_full_win > 0 ? RAD_KV_WINDOW : RAD_KV_FULL;
        kf.window = draft_full_win > 0 ? draft_full_win : 0;
        m.kv_draft_full = rad_decl_kv_group(b, nm.f("kv_draft_full"), &kf);
        if (!m.kv_draft_full) return RAD_E_INVAL;

        for (int64_t l = 0; l < dg.n_layer; ++l) {
            const rad_kvgroup grp = (dc.full_attn_mask & (1u << l)) ? m.kv_draft_full : m.kv_draft;
            RAD_ARCH_TRY(rad_bind_layer_kv(b, base_layer + (int)l, grp));
        }
        dg.kv_dtype    = rad_dtype_name(kw.dtype);
        dc.full_window = kf.window;
        m.df.kv_full   = m.kv_draft_full;
        drf_window     = kf.window;
    } else {
        const int64_t kv_win = dc.full_attn_mask ? (draft_full_win > 0 ? draft_full_win : 0)
                                                 : dc.window;
        RAD_ARCH_TRY(drafter_kv_group(b, nm, ctx, dg, kv_win, base_layer, &m.kv_draft));
        dc.full_window = kv_win;
        drf_window     = kv_win;
    }

    const int64_t qd  = dg.n_head * dg.head_dim;
    const int64_t kvd = dg.n_head_kv * dg.head_dim;
    int64_t qr = dg.max_seqs * dc.block;
    if (qr > dg.max_tok) qr = dg.max_tok;
    int64_t sr = dg.max_seqs * dc.steps();
    {
        const int64_t srows_lo = dc.short_rows > 0 ? dc.short_rows : Dflash2::kShortBlock;
        const int64_t blo      = (dc.short_block && srows_lo >= 2 && dc.block > srows_lo) ? srows_lo : 0;
        int64_t sr_cap         = (qr / dc.block) * dc.steps();
        if (blo > 0) {
            const int64_t lo_cap = std::min(dg.max_seqs, qr / blo) * (blo - 1);
            if (lo_cap > sr_cap) sr_cap = lo_cap;
        }
        if (sr_cap > 0 && sr > sr_cap) sr = sr_cap;
    }
    const int64_t spad = ((sr + 15) / 16) * 16;

    Dflash2::Wire& dw = m.dfw;
    dw.src     = m.b_dfsrc;
    dw.c       = decl_b(b, nm.f("df_c"),    dg.act_dtype, {dg.max_tok, dg.n_embd});
    dw.ck      = decl_b(b, nm.f("df_ck"),   dg.act_dtype, {dg.max_tok, kvd});
    dw.cv      = decl_b(b, nm.f("df_cv"),   dg.act_dtype, {dg.max_tok, kvd});
    dw.x       = decl_b(b, nm.f("df_x"),    dg.act_dtype, {qr, dg.n_embd});
    dw.h       = decl_b(b, nm.f("df_h"),    dg.act_dtype, {qr, dg.n_embd});
    dw.h2      = decl_b(b, nm.f("df_h2"),   dg.act_dtype, {qr, dg.n_embd});
    dw.coef    = decl_b(b, nm.f("df_coef"), dg.act_dtype, {qr, dc.coef_dim(dg.n_embd)});
    dw.q       = decl_b(b, nm.f("df_q"),    dg.act_dtype, {qr, qd});
    dw.k       = decl_b(b, nm.f("df_k"),    dg.act_dtype, {qr, kvd});
    dw.v       = decl_b(b, nm.f("df_v"),    dg.act_dtype, {qr, kvd});
    dw.attn    = decl_b(b, nm.f("df_attn"), dg.act_dtype, {qr, qd});
    dw.gate_up = decl_b(b, nm.f("df_gate_up"), dg.act_dtype, {qr, 2 * dg.n_ff});
    dw.ffn     = decl_b(b, nm.f("df_ffn"),  dg.act_dtype, {qr, dg.n_ff});

    RAD_ARCH_TRY(Dflash2::probe_i8(b, nm, "draft", &dc.act_i8, &dc.act_g8));
    dc.fc_mapped = true;
    const uint32_t dqt = dc.act_i8 ? RAD_I8 : RAD_F8E4M3;
    const int64_t  dqg = dc.act_i8 ? dc.act_g8 : (int64_t)RAD_SCALE_GROUP;
    if (dc.act_i8 && ((dc.n_taps * dg.n_embd) % dqg || dg.n_embd % dqg || qd % dqg ||
                      dg.n_ff % dqg)) {
        fprintf(stderr, "radiance: ricursive: rotated int8 drafter requires widths divisible by %lld\n",
                (long long)dqg);
        return RAD_E_INVAL;
    }
    auto dqs = [&](int64_t n) { return (n + dqg - 1) / dqg; };
    dw.srcq    = decl_b(b, nm.f("df_srcq"), dqt,     {dg.max_tok, dc.n_taps * dg.n_embd});
    dw.srcs    = decl_b(b, nm.f("df_srcs"), RAD_F32, {dg.max_tok, dqs(dc.n_taps * dg.n_embd)});
    dw.cq      = decl_b(b, nm.f("df_cq"),   dqt,     {dg.max_tok, dg.n_embd});
    dw.cs      = decl_b(b, nm.f("df_cs"),   RAD_F32, {dg.max_tok, dqs(dg.n_embd)});
    dw.h2q     = decl_b(b, nm.f("df_h2q"),  dqt,     {qr, dg.n_embd});
    dw.h2s     = decl_b(b, nm.f("df_h2s"),  RAD_F32, {qr, dqs(dg.n_embd)});
    dw.atq     = decl_b(b, nm.f("df_atq"),  dqt,     {qr, qd});
    dw.ats     = decl_b(b, nm.f("df_ats"),  RAD_F32, {qr, dqs(qd)});
    dw.ffq     = decl_b(b, nm.f("df_ffq"),  dqt,     {qr, dg.n_ff});
    dw.ffs     = decl_b(b, nm.f("df_ffs"),  RAD_F32, {qr, dqs(dg.n_ff)});
    dw.sel_h   = decl_b(b, nm.f("df_selh"), dg.act_dtype, {sr, dg.n_embd});
    dw.hp      = decl_b(b, nm.f("df_hp"),   dg.act_dtype, {sr, dc.sel_rank});
    dw.dq      = decl_b(b, nm.f("df_dq"),   RAD_I8,  {sr, dg.n_embd});
    dw.ds      = decl_b(b, nm.f("df_ds"),   RAD_F32, {sr, 1});
    dw.dsum    = decl_b(b, nm.f("df_dsum"), RAD_F32, {dg.n_embd / 128, spad});
    dw.dlog    = decl_b(b, nm.f("df_dlog"), dg.act_dtype, {sr, Dflash2::head_rows(dg)});

    {
        const uint32_t hd = weight_codes_dtype(b, nm.f("output.weight"), RAD_BF16);
        if ((hd == RAD_BF16 || hd == RAD_F8E4M3 || hd == RAD_I8) &&
            (Dflash2::head_sharded(dg) || dg.world <= 1)) {
            m.df.w_lm  = m.lm_head;
            m.df.top_w = Dflash2::kRerankR;
        }
    }
    const int64_t tw = m.df.w_lm ? m.df.top_w : dc.sel_topk;
    dw.cand  = decl_b(b, nm.f("df_cand"),  RAD_I32, {sr, tw});
    dw.unary = decl_b(b, nm.f("df_unary"), RAD_F32, {sr, tw});
    if (Dflash2::head_sharded(dg)) {
        dw.dpair = decl_b(b, nm.f("df_dpair"), RAD_F32, {sr, tw, 2});
        dw.dgath = decl_b(b, nm.f("df_dgath"), RAD_F32, {sr, (int64_t)dg.world * tw, 2});
    }
    dw.tokens = decl_b(b, nm.f("dflash_tokens"), RAD_I32, {dg.max_seqs, dc.steps()});

    if (ctx->draft_coupling) {
        if (dc.steps() > RAD_MTP_COUPLE_MAX_ROUNDS || dc.sel_topk > RAD_DFLASH_COUPLE_MAX_K ||
            dc.sel_rank % RAD_DFLASH_EDGE_PARTS || dc.sel_rank > RAD_DFLASH_COUPLE_MAX_R) {
            return RAD_E_UNSUPPORTED;
        }
        dc.q_temp = 0.6;
        dw.couple_draws = decl_b(b, nm.f("mtp_couple_draws"), RAD_U32,
                                 {dg.max_seqs, RAD_MTP_COUPLE_DRAW_WORDS}, RAD_BUF_PERSIST);
        dw.couple_state = decl_b(b, nm.f("mtp_couple_state"), RAD_U32,
                                 {dc.steps(), dg.max_seqs, RAD_MTP_COUPLE_STATE_WORDS},
                                 RAD_BUF_PERSIST);
        if (!dw.couple_draws || !dw.couple_state) return RAD_E_INVAL;
    }

    RAD_ARCH_TRY(m.df.declare(b, nm, dg, dc, base_layer, m.kv_draft, m.token, "draft",
                              nm.ckpt("lm_head.weight"), dw));
    m.have_df = true;

    RadDrafterDecl drf{};
    drf.name           = "dflash2";
    drf.kind           = RAD_DRAFT_BLOCK;
    drf.depth          = ctx->max_spec;
    drf.block          = dc.block;
    drf.proposal       = dw.tokens;
    drf.proposal_pitch = dc.steps();
    drf.window         = drf_window;
    drf.mask_token     = mask_id;
    RAD_ARCH_TRY(rad_declare_drafter(b, &drf));
    if (m.df.block_lo > 0) RAD_ARCH_TRY(rad_drafter_short_block(b, m.df.block_lo));

    rad_note(b, "DFlash2 drafter: %lld layers at absolute %d..%d, %lld/%lld heads x %lld, "
                "ffn %lld, window %lld / full_window %lld (full_mask=0x%x, nope_mask=0x%x), "
                "%d taps, block %lld (short %lld), vocab_real %lld",
             (long long)dg.n_layer, base_layer, base_layer + (int)dg.n_layer - 1,
             (long long)dg.n_head, (long long)dg.n_head_kv, (long long)dg.head_dim,
             (long long)dg.n_ff, (long long)dc.window, (long long)dc.full_window,
             dc.full_attn_mask, dc.no_rope_mask, m.n_taps, (long long)dc.block,
             (long long)m.df.block_lo, (long long)dc.vocab_real);
    return RAD_OK;
}

static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    if (!b || !meta || !ctx || ctx->rank < 0 || ctx->rank >= MAX_RANKS ||
        rad_build_slot(ctx) >= MAX_SLOTS)
        return RAD_E_INVAL;

    static thread_local Model probe_model;
    Model& m = ctx->shape_probe ? probe_model : g_model[rad_build_slot(ctx)];
    m = Model{};
    m.nm = Names(ctx->scope);

    RAD_ARCH_TRY(geom_from(m.g, meta, ctx, "bf16", RAD_BF16));
    Geom& g = m.g;
    Names& nm = m.nm;
    g.wadd = 0.0f;
    g.wadd_qk = 0.0f;

    if (ctx->kv_dtype != RAD_DT_INVALID && ctx->kv_dtype != RAD_BF16 && ctx->kv_dtype != RAD_I8) {
        fprintf(stderr, "radiance: ricursive serves a bf16 or an int8 KV cache, not %s\n",
                rad_dtype_name((uint32_t)ctx->kv_dtype));
        return RAD_E_UNSUPPORTED;
    }
    RAD_ARCH_TRY(yarn_from(g, meta, "", g.head_dim));

    /* ---- Ripple architectural knobs from config.json */
    const int64_t sliding = meta_i(meta, "sliding_window", "ricursive.attention.sliding_window",
                                   1024);
    m.use_valres     = meta_text_getb(meta, "use_valres", false);
    m.use_gated_attn = meta_text_getb(meta, "use_gated_attention", true);
    m.ffn_clamp      = meta_text_getf(meta, "ffn_clamp_threshold", 0.0);
    if (!std::isfinite(m.ffn_clamp) || m.ffn_clamp < 0.0) {
        fprintf(stderr, "radiance: ricursive: invalid ffn_clamp_threshold %g\n", m.ffn_clamp);
        return RAD_E_INVAL;
    }

    /* embed_scale: may be a float (e.g. sqrt(5120) = 71.554...) or null/absent (folded ckpt). */
    m.embed_scale = 1.0;
    if (const char* es = meta_text_gets(meta, "embed_scale", nullptr)) {
        if (std::strcmp(es, "null") != 0 && std::strcmp(es, "None") != 0 && *es) {
            m.embed_scale = meta_text_getf(meta, "embed_scale", 1.0);
            if (!std::isfinite(m.embed_scale) || m.embed_scale <= 0.0) {
                fprintf(stderr, "radiance: ricursive: invalid embed_scale '%s'\n", es);
                return RAD_E_INVAL;
            }
        }
    }

    /* Per-layer schedule: sliding_attention (SWA + RoPE) vs full_attention (Global + NoPE). */
    std::vector<int> layer_full((size_t)g.n_layer, 0);
    if (const char* lt = meta_text_gets(meta, "layer_types", nullptr)) {
        RAD_ARCH_TRY(parse_layer_kinds("ricursive", lt, {"full_attention"}, "sliding_attention",
                                       &layer_full));
        if ((int64_t)layer_full.size() != g.n_layer) {
            fprintf(stderr, "radiance: ricursive: layer_types has %zu entries for %lld layers\n",
                    layer_full.size(), (long long)g.n_layer);
            return RAD_E_FORMAT;
        }
    } else {
        for (int64_t l = 0; l < g.n_layer; ++l) layer_full[(size_t)l] = ((l + 1) % 5 == 0) ? 1 : 0;
    }

    int64_t n_full = 0, n_win = 0;
    for (int64_t l = 0; l < g.n_layer; ++l) {
        if (layer_full[(size_t)l]) ++n_full;
        else ++n_win;
    }
    if (n_win > 0 && sliding <= 0) {
        fprintf(stderr, "radiance: ricursive: %lld sliding layers require sliding_window > 0\n",
                (long long)n_win);
        return RAD_E_INVAL;
    }

    /* ---- KV cache groups */
    RadKVGroupDecl kd{};
    kd.kind = RAD_KV_FULL;
    kd.dtype = rad_kv_cache_dtype(ctx, RAD_BF16);
    kd.n_head_kv = g.n_head_kv;
    kd.head_dim = g.head_dim;
    if (n_full > 0) {
        m.kv_full = rad_decl_kv_group(b, nm.f("kv_full"), &kd);
        if (!m.kv_full) return RAD_E_INVAL;
    }
    if (n_win > 0) {
        RadKVGroupDecl kw = kd;
        kw.kind = RAD_KV_WINDOW;
        kw.window = sliding;
        m.kv_win = rad_decl_kv_group(b, nm.f("kv_win"), &kw);
        if (!m.kv_win) return RAD_E_INVAL;
    }
    g.kv_dtype = rad_dtype_name(kd.dtype);

    const int64_t T = g.max_tok, qd = g.q_dim(), kvd = g.kv_dim();

    /* ---- Probe layer 0's q_proj to classify trunk quantization form */
    m.layers.resize((size_t)g.n_layer);
    RAD_ARCH_TRY(m.layers[0].attn.q.probe(b, nm, g, nm.f("blk.0.attn_q"),
                                          { nm.ckpt("model.layers.0.self_attn.q_proj.weight") }));
    bool plain_bf16 = false;
    bool w8_unrot = false;
    {
        RadEncoding enc{};
        const bool has_enc = weight_enc(b, nm.f("blk.0.attn_q.weight"), &enc);
        plain_bf16 = !has_enc || rad_enc_is(&enc, "plain");
        m.trunk_rot = has_enc && trunk_rotation(enc, &m.trunk_g8);
        w8_unrot = has_enc && !m.trunk_rot && linear_is_w8(enc);
    }
    g.w_bf16 = plain_bf16;

    /* ---- Activation buffers */
    const bool rot = m.trunk_rot;
    const int64_t g8 = m.trunk_g8;
    const bool h_fed = rot && rad_op_declared(b, "rmsnorm_had_quant_i8g");
    const bool q_fed = rot && rad_op_declared(b, "had_quant_act_i8g");
    if (rot && !q_fed) {
        fprintf(stderr, "radiance: ricursive: rotated trunk requires had_quant_act_i8g, which no "
                        "loaded kernel library declares\n");
        return RAD_E_UNSUPPORTED;
    }

    m.x = decl_b(b, nm.f("x"), RAD_BF16, {T, g.n_embd});
    if (m.use_valres) m.valres = decl_b(b, nm.f("valres"), RAD_BF16, {T, g.n_embd});
    m.post = decl_b(b, nm.f("post"), RAD_BF16, {T, g.n_embd});

    /* Only rotated trunks (IQR/IQ8R/i8a8h) and unrotated i8a8 declare ActQ int8 code buffers.
     * Plain BF16, W4A8/W8A8 (row_i8), W4A16, and GGUF read BF16 ActQ::x directly without dead
     * FP8 quantization ops (retired block-FP8/MXFP4 trunks are refused by LinearQ). */
    m.h.x = decl_b(b, nm.f("h"), RAD_BF16, {T, g.n_embd});
    if (rot) {
        RAD_ARCH_TRY(m.h.declare_qs(b, nm, g, "h", g.n_embd, 0, true, false, g8));
        m.h.q8_fed = m.h.q8_rot = h_fed;
    } else if (w8_unrot) {
        RAD_ARCH_TRY(m.h.declare_qs(b, nm, g, "h", g.n_embd, 0, true, false, RAD_SCALE_GROUP));
    }

    if (m.use_valres) {
        m.vin.x = decl_b(b, nm.f("vin"), RAD_BF16, {T, g.n_embd});
        if (rot) {
            RAD_ARCH_TRY(m.vin.declare_qs(b, nm, g, "vin", g.n_embd, 0, true, false, g8));
            m.vin.q8_fed = m.vin.q8_rot = q_fed;
        } else if (w8_unrot) {
            RAD_ARCH_TRY(m.vin.declare_qs(b, nm, g, "vin", g.n_embd, 0, true, false,
                                          RAD_SCALE_GROUP));
        }
    }

    m.q = decl_b(b, nm.f("attn_q"), RAD_BF16, {T, qd});
    m.k = decl_b(b, nm.f("attn_k"), RAD_BF16, {T, kvd});
    m.v = decl_b(b, nm.f("attn_v"), RAD_BF16, {T, kvd});
    if (m.use_gated_attn) m.gate = decl_b(b, nm.f("attn_gate"), RAD_BF16, {T, qd});

    m.attn.x = decl_b(b, nm.f("attn_out"), RAD_BF16, {T, qd});
    if (rot) {
        RAD_ARCH_TRY(m.attn.declare_qs(b, nm, g, "attn_out", qd, 0, true, false, g8));
        m.attn.q8_fed = m.attn.q8_rot = q_fed;
    } else if (w8_unrot) {
        RAD_ARCH_TRY(m.attn.declare_qs(b, nm, g, "attn_out", qd, 0, true, false, RAD_SCALE_GROUP));
    }

    m.gate_up = decl_b(b, nm.f("gate_up"), RAD_BF16, {T, 2 * g.n_ff});
    m.ffn.x = decl_b(b, nm.f("ffn"), RAD_BF16, {T, g.n_ff});
    if (rot) {
        RAD_ARCH_TRY(m.ffn.declare_qs(b, nm, g, "ffn", g.n_ff, 0, true, false, g8));
        m.ffn.q8_fed = m.ffn.q8_rot = q_fed;
    } else if (w8_unrot) {
        RAD_ARCH_TRY(m.ffn.declare_qs(b, nm, g, "ffn", g.n_ff, 0, true, false, RAD_SCALE_GROUP));
    }

    m.h_out = decl_b(b, nm.f("h_out"), RAD_BF16, {g.max_logit_rows, g.n_embd});
    m.logits = decl_b(b, nm.f("logits"), RAD_F32, {g.max_logit_rows, g.n_vocab});
    RAD_ARCH_TRY(rad_declare_logits(b, m.logits));

    /* Optional DFlash2 taps */
    std::vector<uint8_t> is_tap((size_t)g.n_layer, 0);
    if (ctx->max_spec > 0) {
        const char* da = rad_meta_gets(meta, "draft.architectures", "");
        if (da && std::strstr(da, "DFlash2")) {
            const char* tids = rad_meta_gets(meta, "draft.dflash_config.target_layer_ids", nullptr);
            const int nt = parse_layer_ids_strict("ricursive/dflash2/target_layer_ids", tids,
                                                  g.n_layer, m.tap_layer, Model::MAX_TAPS);
            if (nt < 0) return nt;
            if (nt == 0) {
                fprintf(stderr, "radiance: ricursive: DFlash2 declares no target_layer_ids\n");
                return RAD_E_FORMAT;
            }
            m.n_taps = nt;
            for (int i = 0; i < nt; ++i) is_tap[(size_t)m.tap_layer[i]] = 1;
            m.b_dfsrc = decl_b(b, nm.f("dflash_src"), g.act_dtype,
                               {g.max_tok, (int64_t)m.n_taps * g.n_embd});
            m.op_tap = cast_op(b, g.max_tok, g.n_embd, g.dtype, g.dtype, m.x, m.b_dfsrc);
        }
    }

    /* ---- Embeddings, final norm, lm_head */
    RAD_ARCH_TRY(map_copy(b, nm.f("token_embd.weight"), nm.ckpt("model.embed_tokens.weight")));
    RAD_ARCH_TRY(map_copy(b, nm.f("output_norm.weight"), nm.ckpt("model.norm.weight")));
    RAD_ARCH_TRY(map_copy_alt(b, nm.f("output.weight"), nm.ckpt("lm_head.weight"),
                              nm.ckpt("model.embed_tokens.weight")));

    m.token = decl_w(b, nm.f("token_embd.weight"), RAD_BF16, {g.n_vocab, g.n_embd},
                     RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_model());
    m.final_norm = decl_w(b, nm.f("output_norm.weight"), RAD_F32, {g.n_embd},
                          RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_model());
    m.lm_head = decl_w(b, nm.f("output.weight"),
                       weight_codes_dtype(b, nm.f("output.weight"), RAD_BF16),
                       {g.n_vocab, g.n_embd}, RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_model());

    m.embed = rw(b, RAD_OP(b, "embed_lookup",
                    RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n_embd", g.n_embd),
                               RAD_INT("n_vocab", g.n_vocab), RAD_STR("dtype", g.dtype),
                               RAD_INT("vocab_offset", g.vocab_off),
                               RAD_F64("mult", m.embed_scale)),
                    RAD_WEIGHTS(m.token)),
                 {}, {m.x});
    if (g.world > 1) m.embed_ar = decl_all_reduce_exact(b, g, m.x);
    if (m.use_valres) {
        m.valres_copy = cast_op(b, g.max_tok, g.n_embd, g.dtype, g.dtype, m.x, m.valres);
        if (!m.valres_copy) return RAD_E_INVAL;
    }

    /* ---- Control vectors & CAST v3+ */
    m.b_proj_on = HcProject::declare_mask(b, nm.f("projection_on"), g, ctx->cvec);
    m.b_cast_on = HcCastRoute::declare_mask(b, nm.f("cast_on"), g, ctx->cvec);

    /* ---- Layers */
    RicursiveAttn::Wire aw{};
    aw.x = m.x; aw.valres = m.valres; aw.h = m.h; aw.vin = m.vin;
    aw.q = m.q; aw.k = m.k; aw.v = m.v; aw.gate = m.gate; aw.attn = m.attn; aw.post = m.post;

    RicursiveMlp::Wire mw{};
    mw.x = m.x; mw.h = m.h; mw.gate_up = m.gate_up; mw.ffn = m.ffn; mw.post = m.post;

    const bool can_fold_res = (m.h.cq() && m.h.cs());
    bool prev_mlp_deferred = false;
    for (int64_t l = 0; l < g.n_layer; ++l) {
        Layer& lay = m.layers[(size_t)l];
        lay.sliding = (layer_full[(size_t)l] == 0);
        const char* pre = nm.ckpt("model.layers.%lld", (long long)l);
        const rad_kvgroup grp = lay.sliding ? m.kv_win : m.kv_full;
        RAD_ARCH_TRY(rad_bind_layer_kv(b, (int)l, grp));

        RAD_ARCH_TRY(lay.proj.declare(b, nm.f("blk.%lld.proj", (long long)l), g, l, ctx->cvec,
                                      m.b_proj_on, m.x, 1));
        RAD_ARCH_TRY(lay.cast_route.declare(b, nm.f("blk.%lld.cast_route", (long long)l), g, l,
                                            ctx->cvec, m.b_cast_on, m.x, 1));
        RAD_ARCH_TRY(lay.cast_add.declare(b, nm.f("blk.%lld.cast_add", (long long)l), g, l,
                                          ctx->cvec, m.b_cast_on, m.x, 1));
        const bool layer_has_cast = lay.proj.steered() || (lay.cast_route.op != 0) ||
                                    (lay.cast_route.op_gate != 0) || (lay.cast_add.op != 0);
        const bool defer_attn_add = can_fold_res;
        const bool defer_mlp_add  = can_fold_res && (l + 1 < g.n_layer) &&
                                    !is_tap[(size_t)l] && !layer_has_cast;

        RicursiveAttn::Src as{};
        as.in_norm        = nm.ckpt("%s.input_layernorm.weight", pre);
        as.post_norm      = nm.ckpt("%s.post_attention_layernorm.weight", pre);
        as.q              = nm.ckpt("%s.self_attn.q_proj.weight", pre);
        as.k              = nm.ckpt("%s.self_attn.k_proj.weight", pre);
        as.v              = nm.ckpt("%s.self_attn.v_proj.weight", pre);
        as.gate           = m.use_gated_attn ? nm.ckpt("%s.self_attn.g_proj.weight", pre) : nullptr;
        as.o              = nm.ckpt("%s.self_attn.o_proj.weight", pre);
        as.q_norm         = nm.ckpt("%s.self_attn.q_norm.weight", pre);
        as.k_norm         = nm.ckpt("%s.self_attn.k_norm.weight", pre);
        as.valres_lambda  = m.use_valres ? nm.ckpt("%s.self_attn.value_res_lambda", pre) : nullptr;
        as.use_rope       = lay.sliding;
        as.window         = lay.sliding ? sliding : 0;
        as.fold_prev_post = prev_mlp_deferred;
        as.defer_add      = defer_attn_add;
        as.prev_post_norm = (prev_mlp_deferred && l > 0) ? m.layers[(size_t)(l - 1)].mlp.w_post_norm : 0;

        int st = lay.attn.declare(b, nm, g, (int)l, grp, aw, as);
        if (st < 0) {
            fprintf(stderr, "radiance: ricursive: attention layer %lld declaration failed (%d)\n",
                    (long long)l, st);
            return st;
        }
        if (prev_mlp_deferred && l > 0 && lay.attn.op_sand_exact)
            m.layers[(size_t)(l - 1)].mlp.skip_ar_post = true;

        RicursiveMlp::Src ms{};
        ms.pre_norm       = nm.ckpt("%s.pre_feedforward_layernorm.weight", pre);
        ms.post_norm      = nm.ckpt("%s.post_feedforward_layernorm.weight", pre);
        ms.gate           = nm.ckpt("%s.mlp.gate_proj.weight", pre);
        ms.up             = nm.ckpt("%s.mlp.up_proj.weight", pre);
        ms.down           = nm.ckpt("%s.mlp.down_proj.weight", pre);
        ms.clamp_limit    = m.ffn_clamp;
        ms.fold_prev_post = defer_attn_add;
        ms.defer_add      = defer_mlp_add;
        ms.prev_post_norm = defer_attn_add ? lay.attn.w_post_norm : 0;

        st = lay.mlp.declare(b, nm, g, (int)l, mw, ms);
        if (st < 0) {
            fprintf(stderr, "radiance: ricursive: MLP layer %lld declaration failed (%d)\n",
                    (long long)l, st);
            return st;
        }
        if (defer_attn_add && lay.mlp.op_sand_exact)
            lay.attn.skip_ar_post = true;

        prev_mlp_deferred = defer_mlp_add;
    }

    m.final_rms = rw(b, RAD_OP(b, "rmsnorm",
                        RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                   RAD_F64("eps", g.eps), RAD_F64("wadd", 0.0),
                                   RAD_STR("dtype", g.dtype)),
                        RAD_WEIGHTS(m.final_norm)),
                     {m.x}, {m.h.x});
    m.gather = rw(b, RAD_OP(b, "gather_rows",
                     RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows), RAD_INT("n", g.n_embd),
                                RAD_STR("dtype", g.dtype)),
                     RAD_NOWEIGHTS),
                  {m.h.x}, {m.h_out});
    m.logits_op = rw(b, RAD_OP(b, "logits_gemm",
                        RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows),
                                   RAD_INT("n_vocab", g.n_vocab), RAD_INT("n_embd", g.n_embd),
                                   RAD_STR("dtype", g.dtype)),
                        RAD_WEIGHTS(m.lm_head)),
                     {m.h_out}, {m.logits});

    if (m.n_taps > 0) RAD_ARCH_TRY(declare_dflash2(b, meta, ctx, m, (int)g.n_layer));

    rad_note(b, "Ricursive/Ripple: %lld layers (%lld sliding w=%lld + RoPE, %lld full + NoPE), "
                "%lld/%lld heads x %lld, n_ff=%lld, embed_scale=%.4g, valres=%s, gated_attn=%s, "
                "ffn_clamp=%.4g; %s trunk, %s KV cache",
             (long long)g.n_layer, (long long)n_win, (long long)sliding, (long long)n_full,
             (long long)g.n_head_all, (long long)g.n_head_kv_all, (long long)g.head_dim,
             (long long)g.n_ff_all, m.embed_scale, m.use_valres ? "on" : "off",
             m.use_gated_attn ? "on" : "off", m.ffn_clamp,
             plain_bf16 ? "bf16"
                        : (rot ? (g8 == RAD_I8_GROUP_WIDE ? "IQ8R (rotated int8)"
                                                          : "rotated int8/IQR")
                               : "quantized"),
             g.kv_dtype);
    return RAD_OK;
}

static void step(RadCtx* c, const RadBatch* batch) {
    Model& m = g_model[rad_slot(c)];

    if (batch->draft_pass != 0) {
        if (!m.have_df) {
            rad_step_fail(c, "ricursive: draft_pass requested but no DFlash2 drafter is declared");
            return;
        }
        if (batch->draft_pass > 0) m.df.step(c, batch);
        else                       m.df.context(c, batch);
        return;
    }

    const int64_t T = batch->n_tok;
    RAD_ISSUE(c, m.embed,
              praw(batch->token_ids, RAD_I32, T), RAD_W(m.token), brows(m.x, T));
    if (m.embed_ar)
        RAD_ISSUE_N(c, m.embed_ar, T * m.g.n_embd, brows(m.x, T), RAD_NONE);
    if (m.valres_copy)
        RAD_ISSUE(c, m.valres_copy, brows(m.x, T), brows(m.valres, T));

    for (int64_t li = 0; li < (int64_t)m.layers.size(); ++li) {
        const Layer& lay = m.layers[(size_t)li];
        lay.attn.step(c, batch);
        lay.mlp.step(c, batch);
        lay.proj.step(c, batch, 0, T);
        lay.cast_route.step(c, batch, 0, T);
        lay.cast_add.step(c, batch, 0, T);

        for (int t = 0; t < m.n_taps; ++t) {
            if (m.tap_layer[t] != (int)li) continue;
            RAD_ISSUE(c, m.op_tap, brows(m.x, T),
                      bcol(m.b_dfsrc, (int64_t)t * m.g.n_embd, m.g.n_embd, T));
        }
    }

    RAD_ISSUE(c, m.final_rms, brows(m.x, T), RAD_W(m.final_norm), brows(m.h.x, T));
    if (batch->n_out > 0) {
        RAD_ISSUE_N(c, m.gather, batch->n_out,
                    brows(m.h.x, T), praw(batch->out_ids, RAD_I32, batch->n_out),
                    brows(m.h_out, batch->n_out));
        RAD_ISSUE_N(c, m.logits_op, batch->n_out,
                    brows(m.h_out, batch->n_out), RAD_W(m.lm_head),
                    brows(m.logits, batch->n_out));
    }
}

static int probe(const RadModelMeta* meta, RadArchProbe* out) {
    if (!meta || !out) return RAD_E_INVAL;
    out->shape_probe_ok = 1;
    out->chain_pays = RAD_CHAIN_ALWAYS;
    out->control_vector_ok = 1;
    const char* da = rad_meta_gets(meta, "draft.architectures", "");
    if (da && std::strstr(da, "DFlash2")) {
        const long long bs = rad_meta_geti(meta, "draft.dflash_config.block_size", 16);
        out->draft_depth = bs > 1 ? (int)(bs - 1) : 15;
        out->draft_depth_fixed = 1;
    }
    return RAD_OK;
}

static const char* const kRicursiveBreaks[] = { "<tool_call>" };
static const char* const kRicursiveTriggers[] = { "<tool_call>" };
static const RadChatFormat kRicursiveChatFormat = {
    .struct_size        = sizeof(RadChatFormat),
    .name               = "ricursive",
    .reasoning_open     = "<think>\n",
    .reasoning_close    = "</think>\n",
    .reasoning_breaks   = kRicursiveBreaks,
    .n_reasoning_breaks = 1,
    .reasoning_in_prompt = RAD_CHAT_THINK_FROM_PROMPT,
    .name_prefix        = "<tool_call>",
    .name_suffix        = "",
    .call_end           = "</tool_call>",
    .triggers           = kRicursiveTriggers,
    .n_triggers         = 1,
    .args_form          = RAD_CHAT_ARGS_OBJECT,
    .object_args_key    = "arguments",
};

inline const RadChatFormat* ricursive_chat_format() { return &kRicursiveChatFormat; }

}  // namespace ricursive

#ifndef RAD_ARCH_NO_EXPORTS
RAD_ARCH_PROBE(ricursive)
extern "C" const RadChatFormat* rad_arch_chat_format(const RadModelMeta*) {
    return ricursive::ricursive_chat_format();
}
extern "C" const char* rad_arch_id(void) { return "ricursive"; }
RAD_ARCH_MULTI_INSTANCE()
extern "C" const char* rad_arch_quant(void) { return ""; }
extern "C" int rad_arch_declare(RadBuilder* b, const RadModelMeta* m, const RadBuildCtx* c) {
    return ricursive::declare(b, m, c);
}
extern "C" void rad_arch_step(struct RadCtx* c, const struct RadBatch* batch) {
    ricursive::step(c, batch);
}
extern "C" uint32_t rad_plugin_abi_version(void) { return RAD_ABI_VERSION; }
RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" const RadPluginInfo* rad_plugin_info(void) {
    static const RadPluginInfo info = {
        RAD_PLUGIN_ARCH, "ricursive", "0.1.0",
        "Ricursive AI Ripple: PeriNorm dense decoder, hybrid SWA+RoPE / Global+NoPE, "
        "value residual, gated attention, clamped SwiGLU, DFlash2",
        ""
    };
    return &info;
}
#endif
