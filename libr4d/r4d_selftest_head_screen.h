/* r4d_selftest_head_screen.h -- OMNI-ONLY — DO NOT UPSTREAM
 *
 * Live GPU-vs-CPU numeric parity & recall tests for Track A1 (head_screen):
 *   - head_screen_pack_bf16 / head_screen_pack_i8
 *   - head_screen_top256_3bit_g128 (2-stage V=8192, M=4, K=256)
 *   - logits_gemm_indexed_bf16 / logits_gemm_indexed_i8 (exact parity + extra_idx + dedup)
 *
 * Included by libr4d/r4d_selftest.cpp inside #ifdef RAD_OMNI_ONLY.
 */
#pragma once

#ifdef RAD_OMNI_ONLY
#include "omni_head_screen.h"
#include "r4d_lm_row.h"

#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

namespace hs_st {

struct HsBuf {
    void* p = nullptr;
    explicit HsBuf(int64_t bytes) {
        if (bytes > 0) (void)hipMalloc(&p, (size_t)bytes);
    }
    ~HsBuf() { if (p) (void)hipFree(p); }
    HsBuf(const HsBuf&) = delete;
    HsBuf& operator=(const HsBuf&) = delete;
    void up(const void* src, size_t bytes) { (void)hipMemcpy(p, src, bytes, hipMemcpyHostToDevice); }
    void down(void* dst, size_t bytes) { (void)hipMemcpy(dst, p, bytes, hipMemcpyDeviceToHost); }
};

static inline RadTensor hs_t2(void* data, uint32_t dt, int64_t d0, int64_t d1) {
    RadTensor t{};
    t.data = data;
    t.dtype = dt;
    t.rank = 2;
    t.shape[0] = d0; t.shape[1] = d1;
    t.stride[0] = d1; t.stride[1] = 1;
    return t;
}

static inline RadParam hs_pi(const char* k, int64_t v) {
    RadParam p{};
    p.key = k;
    p.kind = RAD_P_INT;
    p.ival = (long long)v;
    return p;
}

static inline RadParam hs_ps(const char* k, const char* s) {
    RadParam p{};
    p.key = k;
    p.kind = RAD_P_STR;
    p.sval = s;
    return p;
}

static const RadKernelInfo* hs_find(const Plugin& pl, const char* name) {
    const int n = pl.kernel_count ? pl.kernel_count() : 0;
    for (int i = 0; i < n; ++i) {
        const RadKernelInfo* k = pl.kernel_at(i);
        if (k && k->name && std::strcmp(k->name, name) == 0) return k;
    }
    return nullptr;
}

static void run_all(const Plugin& pl) {
    const bool any_sel =
        sel("head_screen_pack_bf16") || sel("head_screen_pack_i8") ||
        sel("head_screen_top256_3bit_g128") || sel("logits_gemm_indexed_bf16") ||
        sel("logits_gemm_indexed_i8");
    if (!any_sel) return;

    const RadKernelInfo* k_pack_bf16 = hs_find(pl, "head_screen_pack_bf16");
    const RadKernelInfo* k_pack_i8   = hs_find(pl, "head_screen_pack_i8");
    const RadKernelInfo* k_screen    = hs_find(pl, "head_screen_top256_3bit_g128");
    const RadKernelInfo* k_res_bf16  = hs_find(pl, "logits_gemm_indexed_bf16");
    const RadKernelInfo* k_res_i8    = hs_find(pl, "logits_gemm_indexed_i8");
    if (!k_pack_bf16 || !k_pack_i8 || !k_screen || !k_res_bf16 || !k_res_i8) {
        ok("head_screen rows present in libr4d", false, "missing one or more head_screen rows");
        return;
    }

    const int64_t NV = 8192, NE = 512, M = 4, TOPK = 256, NEX = 2;
    const int64_t PRB = rad_hs::row_bytes(NE);
    std::mt19937 rng(42u);
    std::normal_distribution<float> nd(0.0f, 0.35f);

    std::vector<uint16_t> h_w_bf16((size_t)(NV * NE));
    std::vector<float> h_w_f32((size_t)(NV * NE));
    for (int64_t i = 0; i < NV * NE; ++i) {
        const float v = nd(rng);
        h_w_bf16[(size_t)i] = rad_f32_to_bf16(v);
        h_w_f32[(size_t)i] = rad_bf16_to_f32(h_w_bf16[(size_t)i]);
    }
    std::vector<uint16_t> h_x_bf16((size_t)(M * NE));
    std::vector<float> h_x_f32((size_t)(M * NE));
    for (int64_t i = 0; i < M * NE; ++i) {
        const float v = nd(rng);
        h_x_bf16[(size_t)i] = rad_f32_to_bf16(v);
        h_x_f32[(size_t)i] = rad_bf16_to_f32(h_x_bf16[(size_t)i]);
    }

    std::vector<float> ref_logits((size_t)(M * NV));
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t v = 0; v < NV; ++v) {
            double acc = 0.0;
            for (int64_t d = 0; d < NE; ++d)
                acc += (double)h_x_f32[(size_t)(m * NE + d)] * (double)h_w_f32[(size_t)(v * NE + d)];
            ref_logits[(size_t)(m * NV + v)] = (float)acc;
        }
    }

    HsBuf dw(NV * NE * 2), dp(NV * PRB), dx(M * NE * 2);
    HsBuf dcid(M * TOPK * 4), dcv(M * TOPK * 4), dlog(M * NV * 4), dex(M * NEX * 4);
    dw.up(h_w_bf16.data(), h_w_bf16.size() * 2);
    dx.up(h_x_bf16.data(), h_x_bf16.size() * 2);

    std::vector<int32_t> h_ex = { 7, 13, 42, 42, 999, 8191, -1, 100000 };
    dex.up(h_ex.data(), h_ex.size() * 4);

    RadParam p_pack[2] = { hs_pi("n_vocab", NV), hs_pi("n_embd", NE) };
    RadTensor t_pack[2] = { hs_t2(dw.p, RAD_BF16, NV, NE), hs_t2(dp.p, RAD_U8, NV, PRB) };
    RadArgs a_pack{}; a_pack.p = p_pack; a_pack.n_p = 2; a_pack.t = t_pack; a_pack.n_t = 2;
    int rc = k_pack_bf16->launch(&a_pack, nullptr);
    ok("head_screen_pack_bf16 launch", rc == RAD_OK && hipDeviceSynchronize() == hipSuccess);

    std::vector<uint8_t> h_p_gpu((size_t)(NV * PRB));
    std::vector<uint8_t> h_p_ref((size_t)(NV * PRB));
    dp.down(h_p_gpu.data(), h_p_gpu.size());
    for (int64_t v = 0; v < NV; ++v)
        rad_hs::pack_row_f32(&h_w_f32[(size_t)(v * NE)], NE, &h_p_ref[(size_t)(v * PRB)]);
    /* Host packs RMS in double while GPU packs in float; verify >= 99.5% exact byte match and
     * tight packed-dot numerical parity across rows. */
    size_t byte_same = 0;
    for (size_t i = 0; i < h_p_gpu.size(); ++i) byte_same += (h_p_gpu[i] == h_p_ref[i]);
    const double byte_frac = (double)byte_same / (double)h_p_gpu.size();
    float max_pdot_diff = 0.0f;
    for (int64_t v = 0; v < std::min<int64_t>(NV, 512); ++v) {
        const float d_gpu = rad_hs::dot_row_f32(h_x_f32.data(), &h_p_gpu[(size_t)(v * PRB)], NE);
        const float d_ref = rad_hs::dot_row_f32(h_x_f32.data(), &h_p_ref[(size_t)(v * PRB)], NE);
        max_pdot_diff = std::max(max_pdot_diff, std::fabs(d_gpu - d_ref));
    }
    ok("head_screen_pack_bf16 parity vs host", byte_frac >= 0.995 && max_pdot_diff < 5e-2f);

    RadParam p_scr[5] = {
        hs_pi("M", M), hs_pi("n_vocab", NV), hs_pi("n_embd", NE),
        hs_pi("k", TOPK), hs_ps("dtype", "bf16")
    };
    RadArgs a_scr{}; a_scr.p = p_scr; a_scr.n_p = 5;
    const int64_t scr_need = k_screen->scratch ? k_screen->scratch(&a_scr) : 0;
    HsBuf dscr(std::max<int64_t>(scr_need, 256));
    RadTensor t_scr[4] = {
        hs_t2(dx.p, RAD_BF16, M, NE), hs_t2(dp.p, RAD_U8, NV, PRB),
        hs_t2(dcid.p, RAD_I32, M, TOPK), hs_t2(dcv.p, RAD_F32, M, TOPK)
    };
    a_scr.t = t_scr; a_scr.n_t = 4; a_scr.scratch = dscr.p; a_scr.scratch_bytes = scr_need;
    rc = k_screen->launch(&a_scr, nullptr);
    ok("head_screen_top256_3bit_g128 launch", rc == RAD_OK && hipDeviceSynchronize() == hipSuccess);

    RadParam p_res[7] = {
        hs_pi("M", M), hs_pi("n_vocab", NV), hs_pi("n_embd", NE),
        hs_pi("k", TOPK), hs_ps("dtype", "bf16"),
        hs_pi("vocab_off", 0), hs_pi("n_extra", NEX)
    };
    RadTensor t_res[5] = {
        hs_t2(dx.p, RAD_BF16, M, NE), hs_t2(dw.p, RAD_BF16, NV, NE),
        hs_t2(dcid.p, RAD_I32, M, TOPK), hs_t2(dlog.p, RAD_F32, M, NV),
        hs_t2(dex.p, RAD_I32, M, NEX)
    };
    RadArgs a_res{}; a_res.p = p_res; a_res.n_p = 7; a_res.t = t_res; a_res.n_t = 5;
    rc = k_res_bf16->launch(&a_res, nullptr);
    ok("logits_gemm_indexed_bf16 launch", rc == RAD_OK && hipDeviceSynchronize() == hipSuccess);

    std::vector<int32_t> h_cid((size_t)(M * TOPK));
    std::vector<float> h_log((size_t)(M * NV));
    dcid.down(h_cid.data(), h_cid.size() * 4);
    dlog.down(h_log.data(), h_log.size() * 4);

    float max_diff = 0.0f;
    bool top1_ok = true;
    bool extra_ok = true;
    for (int64_t m = 0; m < M; ++m) {
        int64_t ref_best = 0, gpu_best = 0;
        for (int64_t v = 1; v < NV; ++v) {
            if (ref_logits[(size_t)(m * NV + v)] > ref_logits[(size_t)(m * NV + ref_best)]) ref_best = v;
            if (h_log[(size_t)(m * NV + v)] > h_log[(size_t)(m * NV + gpu_best)]) gpu_best = v;
        }
        if (ref_best != gpu_best) top1_ok = false;
        for (int64_t j = 0; j < TOPK; ++j) {
            const int32_t id = h_cid[(size_t)(m * TOPK + j)];
            if (id >= 0 && id < NV) {
                max_diff = std::max(max_diff, std::fabs(h_log[(size_t)(m * NV + id)] -
                                                        ref_logits[(size_t)(m * NV + id)]));
            }
        }
        for (int64_t e = 0; e < NEX; ++e) {
            const int32_t gid = h_ex[(size_t)(m * NEX + e)];
            if (gid >= 0 && gid < NV) {
                const float d = std::fabs(h_log[(size_t)(m * NV + gid)] -
                                          ref_logits[(size_t)(m * NV + gid)]);
                if (!(d < 1e-4f)) extra_ok = false;
            }
        }
    }
    ok("head_screen BF16 100% Top-1 recall & <1e-4 rescore parity",
       top1_ok && extra_ok && max_diff < 1e-4f);

    /* Also test INT8 lm_row pack + indexed rescore parity. */
    const int64_t I8RB = r4d_lm::lm_row_bytes(NE);
    std::vector<uint8_t> h_wi8((size_t)(NV * I8RB), 0u);
    std::vector<float> ref_i8((size_t)(M * NV));
    for (int64_t v = 0; v < NV; ++v) {
        uint8_t* rp = &h_wi8[(size_t)(v * I8RB)];
        int8_t* codes = reinterpret_cast<int8_t*>(rp);
        uint16_t* sc = reinterpret_cast<uint16_t*>(rp + NE);
        for (int64_t g = 0; g < NE / 128; ++g) {
            float amax = 0.0f;
            for (int i = 0; i < 128; ++i)
                amax = std::max(amax, std::fabs(h_w_f32[(size_t)(v * NE + g * 128 + i)]));
            const uint16_t sb = rad_f32_to_bf16(std::max(amax / 127.0f, 1e-6f));
            sc[g] = sb;
            const float sf = rad_bf16_to_f32(sb);
            for (int i = 0; i < 128; ++i) {
                int q = (int)std::lrint(h_w_f32[(size_t)(v * NE + g * 128 + i)] / sf);
                codes[g * 128 + i] = (int8_t)std::clamp(q, -127, 127);
            }
        }
    }
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t v = 0; v < NV; ++v) {
            const uint8_t* rp = &h_wi8[(size_t)(v * I8RB)];
            const int8_t* codes = reinterpret_cast<const int8_t*>(rp);
            const uint16_t* sc = reinterpret_cast<const uint16_t*>(rp + NE);
            double acc = 0.0;
            for (int64_t g = 0; g < NE / 128; ++g) {
                double gs = 0.0;
                for (int i = 0; i < 128; ++i)
                    gs += (double)h_x_f32[(size_t)(m * NE + g * 128 + i)] * (double)codes[g * 128 + i];
                acc += gs * (double)rad_bf16_to_f32(sc[g]);
            }
            ref_i8[(size_t)(m * NV + v)] = (float)acc;
        }
    }

    HsBuf dwi8(NV * I8RB);
    dwi8.up(h_wi8.data(), h_wi8.size());
    RadTensor t_pack_i8[2] = { hs_t2(dwi8.p, RAD_I8, NV, NE), hs_t2(dp.p, RAD_U8, NV, PRB) };
    a_pack.t = t_pack_i8;
    rc = k_pack_i8->launch(&a_pack, nullptr);
    ok("head_screen_pack_i8 launch", rc == RAD_OK && hipDeviceSynchronize() == hipSuccess);

    rc = k_screen->launch(&a_scr, nullptr);
    ok("head_screen_top256 (i8) launch", rc == RAD_OK && hipDeviceSynchronize() == hipSuccess);

    RadTensor t_res_i8[5] = {
        hs_t2(dx.p, RAD_BF16, M, NE), hs_t2(dwi8.p, RAD_I8, NV, NE),
        hs_t2(dcid.p, RAD_I32, M, TOPK), hs_t2(dlog.p, RAD_F32, M, NV),
        hs_t2(dex.p, RAD_I32, M, NEX)
    };
    a_res.t = t_res_i8;
    rc = k_res_i8->launch(&a_res, nullptr);
    ok("logits_gemm_indexed_i8 launch", rc == RAD_OK && hipDeviceSynchronize() == hipSuccess);

    dcid.down(h_cid.data(), h_cid.size() * 4);
    dlog.down(h_log.data(), h_log.size() * 4);
    float max_diff_i8 = 0.0f;
    bool top1_i8_ok = true;
    for (int64_t m = 0; m < M; ++m) {
        int64_t ref_best = 0, gpu_best = 0;
        for (int64_t v = 1; v < NV; ++v) {
            if (ref_i8[(size_t)(m * NV + v)] > ref_i8[(size_t)(m * NV + ref_best)]) ref_best = v;
            if (h_log[(size_t)(m * NV + v)] > h_log[(size_t)(m * NV + gpu_best)]) gpu_best = v;
        }
        if (ref_best != gpu_best) top1_i8_ok = false;
        for (int64_t j = 0; j < TOPK; ++j) {
            const int32_t id = h_cid[(size_t)(m * TOPK + j)];
            if (id >= 0 && id < NV)
                max_diff_i8 = std::max(max_diff_i8,
                                       std::fabs(h_log[(size_t)(m * NV + id)] -
                                                 ref_i8[(size_t)(m * NV + id)]));
        }
    }
    ok("head_screen INT8 lm_row 100% Top-1 recall & <1e-4 rescore parity",
       top1_i8_ok && max_diff_i8 < 1e-4f);
}

}  /* namespace hs_st */
#endif  /* RAD_OMNI_ONLY */
