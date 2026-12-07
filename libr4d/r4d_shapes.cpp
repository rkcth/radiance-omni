/* r4d_shapes.cpp -- libr4d RadShapeFn hooks.
 * Shared host implementation lives in kernelcommon/rad_gpu_shapes.h. */

#include <algorithm>
#include <cstdlib>
#include <cstring>

#include "r4d_plugin.h"
#include "rad_sample.h"
#include "rad_kv_fp8.h"

#define RAD_SHAPES_PFX    r4d
#define RAD_SHAPES_UPFX   R4D
#define RAD_SHAPES_IS_R4D 1

#include "rad_gpu_shapes.h"

/* DeepSeek-V4.1's ops and the GEMMs over llama.cpp's native blocks, using the helpers above. */
#define R4D_PICK RAD_SHAPE_PICK
#include "r4d_ds41_elem_shapes.inc"
#include "r4d_ds41_sparse_shapes.inc"
#include "r4d_ds41_ggml_shapes.inc"
#include "r4d_ds41_walk_shapes.inc"

/* Decompressed MLA prefill ops (Ling-3.0, bailing_hybrid). */
extern "C" int r4d_shape_mla_expand_paged(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), h = pi(p, n_p, "heads"), L = pi(p, n_p, "latent_dim"),
                  R = pi(p, n_p, "rope_dim"), bs = pi(p, n_p, "block_size"),
                  off = pi(p, n_p, "offset", 0), ns = pi(p, n_p, "n_seq", 1);
    if (M <= 0 || h <= 0 || L <= 0 || R <= 0 || bs <= 0 || off < 0 || ns <= 0)
        return RAD_E_UNSUPPORTED;
    const int64_t blocks = (off + M + bs - 1) / bs;
    const int64_t pages = ns * ((M + bs - 1) / bs);
    const RadOpdDesc list[] = { opd((uint32_t)RAD_BF16, blocks, 1, bs, L + R),
                                opd_idx(ns, blocks, blocks),
                                opd_idx(ns, 0, 0, off + M),
                                opd((uint32_t)RAD_BF16, h * 256, L),
                                opd((uint32_t)RAD_BF16, pages, h, bs, 512),
                                opd_idx(2, 0, off + M),
                                opd_idx(ns, 0, 0, M) };
    R4D_PICK(list);
}
extern "C" int r4d_shape_mla_gate_slice(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), h = pi(p, n_p, "heads"), d = pi(p, n_p, "in_dim");
    if (M <= 0 || h <= 0 || d <= 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc list[] = { opd((uint32_t)RAD_BF16, M, h, d), opd_none(),
                                opd((uint32_t)RAD_BF16, M, h, 128) };
    R4D_PICK(list);
}
extern "C" int r4d_shape_mla_q_pack(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), h = pi(p, n_p, "heads");
    if (M <= 0 || h <= 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc list[] = { opd((uint32_t)RAD_BF16, M, h * 128),
                                opd((uint32_t)RAD_BF16, M, h * 64),
                                opd((uint32_t)RAD_BF16, M, h * 256) };
    R4D_PICK(list);
}
extern "C" int r4d_shape_mla_expand_rows(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), h = pi(p, n_p, "heads"), L = pi(p, n_p, "latent_dim"),
                  R = pi(p, n_p, "rope_dim"), bs = pi(p, n_p, "block_size", 16),
                  ns = pi(p, n_p, "n_seq", 1);
    if (M <= 0 || h <= 0 || L <= 0 || R <= 0 || bs <= 0 || ns <= 0) return RAD_E_UNSUPPORTED;
    const int64_t pages = ns * ((M + bs - 1) / bs);
    const RadOpdDesc list[] = { opd((uint32_t)RAD_BF16, M, L + R),
                                opd((uint32_t)RAD_BF16, h * 256, L),
                                opd_idx(ns + 1, 0, M, -1, RAD_OPD_F_IDX_CU),
                                opd((uint32_t)RAD_BF16, pages, h, bs, 512),
                                opd_idx(ns, pages, pages) };
    R4D_PICK(list);
}
extern "C" int r4d_shape_attn_partial(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), h = pi(p, n_p, "heads"), d = pi(p, n_p, "head_dim"),
                  bs = pi(p, n_p, "block_size"), ns = pi(p, n_p, "n_seq", 1);
    if (M <= 0 || h <= 0 || d <= 0 || bs <= 0 || ns <= 0) return RAD_E_UNSUPPORTED;
    int64_t ctx = pi(p, n_p, "ctx", 0);
    if (ctx < M) ctx = M;
    const int64_t nblk = (ctx + bs - 1) / bs;
    const RadOpdDesc list[] = { opd((uint32_t)RAD_BF16, M, h, d),
                                opd((uint32_t)RAD_BF16, nblk, h, bs, 2 * d),
                                opd_idx(ns, nblk, nblk),
                                opd_idx(ns, 0, 0, ctx),
                                opd_idx(ns + 1, 0, M, -1, RAD_OPD_F_IDX_CU),
                                opd((uint32_t)RAD_F32, M * h * (d + 2)) };
    R4D_PICK(list);
}
extern "C" int r4d_shape_attn_partial_merge(const RadParam* p, int n_p, int operand,
                                            RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), h = pi(p, n_p, "heads"), d = pi(p, n_p, "head_dim");
    if (M <= 0 || h <= 0 || d <= 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc list[] = { opd((uint32_t)RAD_F32, M * h * (d + 2)),
                                opd((uint32_t)RAD_F32, M * h * (d + 2)) };
    R4D_PICK(list);
}
extern "C" int r4d_shape_attn_combine(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    const int64_t M = pi(p, n_p, "M"), h = pi(p, n_p, "heads"), d = pi(p, n_p, "head_dim");
    if (M <= 0 || h <= 0 || d <= 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc list[] = { opd((uint32_t)RAD_F32, M * h * (d + 2)),
                                opd((uint32_t)RAD_BF16, M, h, d) };
    R4D_PICK(list);
}
extern "C" int r4d_shape_dflash_conv_had_quant_i8g(const RadParam* p, int n_p, int operand,
                                                   RadOpdDesc* out) {
    const int64_t T = pi(p, n_p, "T"), H = pi(p, n_p, "hidden_size"),
                  taps = pi(p, n_p, "taps"), NG = pi(p, n_p, "NG"),
                  grp = pi(p, n_p, "group", 128);
    if (T <= 0 || H <= 0 || taps <= 0 || NG <= 0 || grp <= 0 || (H % grp) != 0)
        return RAD_E_UNSUPPORTED;
    const RadOpdDesc list[] = {
        opd((uint32_t)RAD_BF16, T, H),
        opd((uint32_t)RAD_BF16, T, taps * NG),
        opd((uint32_t)RAD_BF16, taps, H),
        opd((uint32_t)RAD_I8,   T, H),
        opd((uint32_t)RAD_F32,  T, H / grp),
    };
    R4D_PICK(list);
}
extern "C" int r4d_shape_dflash_conv_add_rmsnorm(const RadParam* p, int n_p, int operand,
                                                 RadOpdDesc* out) {
    const int64_t T = pi(p, n_p, "T"), H = pi(p, n_p, "hidden_size"),
                  taps = pi(p, n_p, "taps"), NG = pi(p, n_p, "NG");
    if (T <= 0 || H <= 0 || taps <= 0 || NG <= 0) return RAD_E_UNSUPPORTED;
    const RadOpdDesc list[] = {
        opd((uint32_t)RAD_BF16, T, H),
        opd((uint32_t)RAD_BF16, T, taps * NG),
        opd((uint32_t)RAD_BF16, taps, H),
        opd((uint32_t)RAD_BF16, T, H),
        opd((uint32_t)RAD_F32,  H),
        opd((uint32_t)RAD_BF16, T, H),
    };
    R4D_PICK(list);
}
extern "C" int r4d_shape_qsa_work_bkey_tail(const RadParam* p, int n_p, int operand,
                                            RadOpdDesc* out) {
    const int64_t M     = pi(p, n_p, "M"),
                  n     = pi(p, n_p, "n"),
                  ratio = pi(p, n_p, "ratio", 4),
                  ring  = pi(p, n_p, "ring"),
                  seqs  = pi(p, n_p, "seqs", 1);
    int64_t       work  = pi(p, n_p, "work", 0);
    if (M <= 0 || n <= 0 || ratio <= 0 || ring < ratio || seqs <= 0) return RAD_E_UNSUPPORTED;
    if (work <= 0) work = (M + ratio - 1) / ratio + seqs;
    const int64_t blocks = work > 0 ? work : 1;
    const char* mode = nullptr;
    for (int i = 0; i < n_p; ++i)
        if (p[i].kind == RAD_P_STR && p[i].key && std::strcmp(p[i].key, "mode") == 0) {
            mode = p[i].sval; break;
        }
    const bool mc = mode && (std::strcmp(mode, "mrope") == 0 || std::strcmp(mode, "imrope") == 0);
    const RadOpdDesc list[] = {
        opd((uint32_t)RAD_BF16, M, n),
        opd_idx(M, 0, M),
        opd_idx(seqs + 1, 0, M + 1, -1, RAD_OPD_F_IDX_CU),
        opd((uint32_t)RAD_BF16, seqs, 1, ring, n),
        opd_idx(seqs, 1, seqs),
        opd_idx(seqs, blocks, blocks),
        opd((uint32_t)RAD_F32, n),
        mc ? opd_idx(3, M, M) : opd_none(),
        opd_idx(work, 0, blocks),
        mc ? opd_idx(work, 3, M) : opd_idx(work, 0, M),
        opd_idx(seqs, 0, blocks + 1),
        opd((uint32_t)RAD_BF16, blocks, n),
    };
    R4D_PICK(list);
}
extern "C" int r4d_shape_attn_paged_lse(const RadParam* p, int n_p, int operand, RadOpdDesc* out) {
    if (operand < 8) return r4d_shape_attn_paged(p, n_p, operand, out);
    if (operand != 8) return RAD_E_INVAL;
    const int64_t q_len = pi(p, n_p, "q_len");
    const int64_t nh    = pi(p, n_p, "n_head");
    if (q_len <= 0 || nh <= 0) return RAD_E_UNSUPPORTED;
    *out = opd((uint32_t)RAD_F32, q_len, nh);
    return RAD_OK;
}
#undef R4D_PICK
