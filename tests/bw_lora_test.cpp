/* bw_lora_test.cpp -- deterministic host verification of libbw Blackwell GPU LoRA
 * (`lora_shrink`, `lora_expand`, `lora_expand_mm`): multi-adapter slot routing, scale-grid
 * sizing, exact BF16/E4M3/E5M2/I8 code conversion, SM120 MMA/tiled shrink & expand numerical
 * parity across ranks, mixed adapters, zero-scale columns, M-invariance, and base-row
 * immutability (including -0.0 and NaN sentinels) directly against libref.so.
 */
#include "rad_test.h"
#include "rad_abi.h"
#include "rad_plugin.h"
#include "../libbw/bw_lora_logic.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <limits>
#include <string>
#include <vector>

namespace {

using LaunchFn = int (*)(const RadArgs*, RadStream);

struct RefLib {
    void*    h         = nullptr;
    LaunchFn shrink    = nullptr;
    LaunchFn expand    = nullptr;
    LaunchFn expand_mm = nullptr;
};

RefLib open_ref() {
    RefLib R;
    std::vector<std::string> paths;
    if (const char* home = std::getenv("RADIANCE_HOME"))
        paths.push_back(std::string(home) + "/kernels/libref.so");
    paths.push_back("radiance_home/kernels/libref.so");
    paths.push_back("build/radiance_home/kernels/libref.so");
    paths.push_back("../radiance_home/kernels/libref.so");
    for (const auto& p : paths) {
        R.h = dlopen(p.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (R.h) break;
    }
    if (!R.h) return R;
    auto open = reinterpret_cast<int (*)(void)>(dlsym(R.h, "rad_plugin_open"));
    if (open && open() < 0) return R;
    auto cnt = reinterpret_cast<int (*)(void)>(dlsym(R.h, "rad_kernel_count"));
    auto at  = reinterpret_cast<const RadKernelInfo* (*)(int)>(dlsym(R.h, "rad_kernel_at"));
    if (!cnt || !at) return R;
    for (int i = 0; i < cnt(); ++i) {
        const RadKernelInfo* k = at(i);
        if (!k || !k->op) continue;
        if (std::strcmp(k->op, "lora_shrink") == 0)    R.shrink    = k->launch;
        if (std::strcmp(k->op, "lora_expand") == 0)    R.expand    = k->launch;
        if (std::strcmp(k->op, "lora_expand_mm") == 0) R.expand_mm = k->launch;
    }
    return R;
}

uint32_t g_rng = 0x10a4b2c3u;
float rand_f32(float amp = 1.0f) {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 17;
    g_rng ^= g_rng << 5;
    const float u = static_cast<float>(g_rng & 0x00ffffffu) / static_cast<float>(0x01000000u);
    return (2.0f * u - 1.0f) * amp;
}

RadParam P_I(const char* k, int64_t v) {
    RadParam p {}; p.key = k; p.kind = RAD_P_INT; p.ival = v; return p;
}
RadParam P_S(const char* k, const char* v) {
    RadParam p {}; p.key = k; p.kind = RAD_P_STR; p.sval = v; return p;
}
RadTensor make_1d(void* ptr, uint32_t dt, int64_t n) {
    RadTensor t {}; t.data = ptr; t.dtype = dt; t.rank = 1; t.shape[0] = n; t.stride[0] = 1; return t;
}
RadTensor make_2d(void* ptr, uint32_t dt, int64_t r, int64_t c, int64_t rs = 0) {
    RadTensor t {}; t.data = ptr; t.dtype = dt; t.rank = 2;
    t.shape[0] = r; t.shape[1] = c; t.stride[0] = (rs > 0) ? rs : c; t.stride[1] = 1;
    return t;
}
RadTensor make_3d(void* ptr, uint32_t dt, int64_t d0, int64_t d1, int64_t d2) {
    RadTensor t {}; t.data = ptr; t.dtype = dt; t.rank = 3;
    t.shape[0] = d0; t.shape[1] = d1; t.shape[2] = d2;
    t.stride[0] = d1 * d2; t.stride[1] = d2; t.stride[2] = 1;
    return t;
}
RadTensor make_absent() {
    RadTensor t {}; t.dtype = RAD_DT_INVALID; return t;
}

inline uint32_t f32_bits(float f) {
    uint32_t u = 0; std::memcpy(&u, &f, 4); return u;
}
inline float sim_e5m2_to_f32(uint8_t b) {
    return rad_f16_to_f32(static_cast<uint16_t>(static_cast<uint32_t>(b) << 8));
}
inline uint16_t sim_code_to_bf16(int adt, const void* p, int64_t idx) {
    if (adt == bw_lora::kBF16) return static_cast<const uint16_t*>(p)[idx];
    if (adt == bw_lora::kE4M3) {
        const uint8_t b = static_cast<const uint8_t*>(p)[idx];
        const uint32_t s = static_cast<uint32_t>(b & 0x80u) << 8;
        const uint32_t e = (static_cast<uint32_t>(b) >> 3) & 0xfu;
        const uint32_t m = static_cast<uint32_t>(b) & 0x7u;
        if (e == 0u) return static_cast<uint16_t>(s | (f32_bits(static_cast<float>(m) * 0.001953125f) >> 16));
        if (e == 0xfu && m == 0x7u) return static_cast<uint16_t>(s | 0x7fc0u);
        return static_cast<uint16_t>(s | ((e + 120u) << 7) | (m << 4));
    }
    if (adt == bw_lora::kE5M2) {
        const uint8_t b = static_cast<const uint8_t*>(p)[idx];
        const uint32_t s = static_cast<uint32_t>(b & 0x80u) << 8;
        const uint32_t e = (static_cast<uint32_t>(b) >> 2) & 0x1fu;
        const uint32_t m = static_cast<uint32_t>(b) & 0x3u;
        if (e == 0u) return static_cast<uint16_t>(s | (f32_bits(static_cast<float>(m) * 1.52587890625e-05f) >> 16));
        if (e == 0x1fu) return static_cast<uint16_t>(s | 0x7f80u | (m << 5));
        return static_cast<uint16_t>(s | ((e + 112u) << 7) | (m << 5));
    }
    return static_cast<uint16_t>(f32_bits(static_cast<float>(static_cast<const int8_t*>(p)[idx])) >> 16);
}

inline float sim_ld_act_f32(int adt, const void* p, int64_t idx) {
    if (adt == bw_lora::kBF16) return rad_bf16_to_f32(static_cast<const uint16_t*>(p)[idx]);
    if (adt == bw_lora::kF16)  return rad_f16_to_f32(static_cast<const uint16_t*>(p)[idx]);
    if (adt == bw_lora::kF32)  return static_cast<const float*>(p)[idx];
    if (adt == bw_lora::kE4M3) return rad_fp8e4m3_to_f32(static_cast<const uint8_t*>(p)[idx]);
    if (adt == bw_lora::kE5M2) return sim_e5m2_to_f32(static_cast<const uint8_t*>(p)[idx]);
    return static_cast<float>(static_cast<const int8_t*>(p)[idx]);
}

inline void sim_add_y(int ydt, void* y, int64_t off, float d) {
    if (ydt == bw_lora::kBF16) {
        uint16_t* p = static_cast<uint16_t*>(y) + off;
        *p = rad_f32_to_bf16(rad_bf16_to_f32(*p) + d);
    } else if (ydt == bw_lora::kF16) {
        uint16_t* p = static_cast<uint16_t*>(y) + off;
        *p = rad_f32_to_f16(rad_f16_to_f32(*p) + d);
    } else {
        float* p = static_cast<float*>(y) + off;
        *p = *p + d;
    }
}

inline uint32_t ld_u32_pair(const uint16_t* p) {
    uint32_t v = 0;
    std::memcpy(&v, p, sizeof(uint32_t));
    return v;
}

/* Exact warp-level emulator of PTX `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`. */
void sim_mma_m16n8k16_bf16(float d[32][4], const uint32_t a[32][4], const uint32_t b[32][2]) {
    float A[16][16] = {};
    float BT[8][16] = {};
    for (int lane = 0; lane < 32; ++lane) {
        const int grp = lane >> 2, tg = lane & 3;
        auto unp = [](uint32_t w, float& lo, float& hi) {
            lo = rad_bf16_to_f32(static_cast<uint16_t>(w & 0xffffu));
            hi = rad_bf16_to_f32(static_cast<uint16_t>(w >> 16));
        };
        unp(a[lane][0], A[grp][2 * tg],         A[grp][2 * tg + 1]);
        unp(a[lane][1], A[grp + 8][2 * tg],     A[grp + 8][2 * tg + 1]);
        unp(a[lane][2], A[grp][2 * tg + 8],     A[grp][2 * tg + 9]);
        unp(a[lane][3], A[grp + 8][2 * tg + 8], A[grp + 8][2 * tg + 9]);
        unp(b[lane][0], BT[grp][2 * tg],        BT[grp][2 * tg + 1]);
        unp(b[lane][1], BT[grp][2 * tg + 8],    BT[grp][2 * tg + 9]);
    }
    for (int lane = 0; lane < 32; ++lane) {
        const int grp = lane >> 2, tg = lane & 3;
        const int rs[2] = { grp, grp + 8 };
        const int cs[2] = { 2 * tg, 2 * tg + 1 };
        for (int ri = 0; ri < 2; ++ri)
            for (int ci = 0; ci < 2; ++ci) {
                float sum = d[lane][ri * 2 + ci];
                for (int k = 0; k < 16; ++k) sum = sum + A[rs[ri]][k] * BT[cs[ci]][k];
                d[lane][ri * 2 + ci] = sum;
            }
    }
}

/* Exact host simulation of bw_lora_shrink_mma_kernel & bw_lora_shrink_scalar_kernel. */
void sim_bw_lora_shrink(int adt, const void* a, int64_t a_rs, const float* as, int64_t s_rs,
                        const int32_t* slot, const uint16_t* la, float* t,
                        int64_t M, int64_t K, int64_t R, int64_t S, int64_t group) {
    if (!bw_lora::use_shrink_mma(adt, K, group, as != nullptr)) {
        for (int64_t m = 0; m < M; ++m) {
            const int s = slot[m];
            if (s < 0 || s >= S) continue;
            for (int64_t j = 0; j < R; ++j) {
                float lanes[32] = {};
                for (int l = 0; l < 32; ++l) {
                    float acc = 0.0f;
                    for (int64_t k = l; k < K; k += 32) {
                        float x = sim_ld_act_f32(adt, a, m * a_rs + k);
                        if (as) x = x * as[m * s_rs + k / group];
                        acc = acc + x * rad_bf16_to_f32(la[(s * R + j) * K + k]);
                    }
                    lanes[l] = acc;
                }
                for (int off = 16; off > 0; off >>= 1) {
                    float nxt[32];
                    for (int l = 0; l < 32; ++l) nxt[l] = lanes[l] + lanes[l ^ off];
                    std::memcpy(lanes, nxt, sizeof lanes);
                }
                t[m * R + j] = lanes[0];
            }
        }
        return;
    }

    constexpr int BM = bw_lora::kShMT, BJ = bw_lora::kShJT, BK = bw_lora::kShStep, H_STRIDE = 40;
    const int64_t rt_cnt = (M + BM - 1) / BM;
    const int64_t jt_cnt = (R + BJ - 1) / BJ;
    const int Z = bw_lora::z_fan(rt_cnt * jt_cnt, S, M, BM);
    const int64_t nsteps = (K + BK - 1) / BK;

    for (int64_t rt = 0; rt < rt_cnt; ++rt) {
        const int64_t m0 = rt * BM;
        int sh_slot[BM], sh_list[BM];
        bool any = false;
        for (int r = 0; r < BM; ++r) {
            int sv = -1;
            if (m0 + r < M) {
                const int raw = slot[m0 + r];
                if (raw >= 0 && raw < S) { sv = raw; any = true; }
            }
            sh_slot[r] = sv;
        }
        if (!any) continue;
        const int npass = bw_lora::distinct_slots(sh_slot, sh_list, BM);

        for (int64_t jt = 0; jt < jt_cnt; ++jt) {
            const int64_t j0 = jt * BJ;
            for (int z = 0; z < Z; ++z) {
                if (z >= npass) continue;
                for (int p = z; p < npass; p += Z) {
                    const int s = sh_list[p];
                    float sh_red[4][BM][BJ] = {};
                    for (int wid = 0; wid < 4; ++wid) {
                        float acc[2][32][4] = {};
                        for (int64_t st = wid; st < nsteps; st += 4) {
                            const int64_t k0 = st * BK;
                            uint16_t sX[BM][H_STRIDE] = {}, sA[BJ][H_STRIDE] = {};
                            for (int r = 0; r < BM; ++r) {
                                for (int l = 0; l < 32; ++l) {
                                    const int64_t k = k0 + l;
                                    sX[r][l] = (sh_slot[r] == s && k < K)
                                        ? sim_code_to_bf16(adt, a, (m0 + r) * a_rs + k) : 0u;
                                    sA[r][l] = (j0 + r < R && k < K)
                                        ? la[(s * R + j0 + r) * K + k] : 0u;
                                }
                            }
                            float sub[2][32][4] = {};
                            for (int kk = 0; kk < 2; ++kk) {
                                const int koff = kk * 16;
                                uint32_t af[32][4];
                                for (int l = 0; l < 32; ++l) {
                                    const int grp = l >> 2, tg = l & 3;
                                    af[l][0] = ld_u32_pair(&sX[grp][koff + tg * 2]);
                                    af[l][1] = ld_u32_pair(&sX[grp + 8][koff + tg * 2]);
                                    af[l][2] = ld_u32_pair(&sX[grp][koff + tg * 2 + 8]);
                                    af[l][3] = ld_u32_pair(&sX[grp + 8][koff + tg * 2 + 8]);
                                }
                                for (int nh = 0; nh < 2; ++nh) {
                                    uint32_t bf[32][2];
                                    for (int l = 0; l < 32; ++l) {
                                        const int grp = l >> 2, tg = l & 3;
                                        bf[l][0] = ld_u32_pair(&sA[nh * 8 + grp][koff + tg * 2]);
                                        bf[l][1] = ld_u32_pair(&sA[nh * 8 + grp][koff + tg * 2 + 8]);
                                    }
                                    sim_mma_m16n8k16_bf16(adt == bw_lora::kBF16 ? acc[nh] : sub[nh], af, bf);
                                }
                            }
                            if (adt != bw_lora::kBF16) {
                                const int64_t gi = k0 / group;
                                for (int l = 0; l < 32; ++l) {
                                    const int grp = l >> 2;
                                    const float sc0 = (as && sh_slot[grp] == s) ? as[(m0 + grp) * s_rs + gi] : 0.0f;
                                    const float sc1 = (as && sh_slot[grp + 8] == s) ? as[(m0 + grp + 8) * s_rs + gi] : 0.0f;
                                    for (int nh = 0; nh < 2; ++nh) {
                                        acc[nh][l][0] = acc[nh][l][0] + sub[nh][l][0] * sc0;
                                        acc[nh][l][1] = acc[nh][l][1] + sub[nh][l][1] * sc0;
                                        acc[nh][l][2] = acc[nh][l][2] + sub[nh][l][2] * sc1;
                                        acc[nh][l][3] = acc[nh][l][3] + sub[nh][l][3] * sc1;
                                    }
                                }
                            }
                        }
                        for (int l = 0; l < 32; ++l) {
                            const int grp = l >> 2, tg = l & 3;
                            for (int nh = 0; nh < 2; ++nh) {
                                const int c0 = nh * 8 + tg * 2;
                                sh_red[wid][grp][c0]         = acc[nh][l][0];
                                sh_red[wid][grp][c0 + 1]     = acc[nh][l][1];
                                sh_red[wid][grp + 8][c0]     = acc[nh][l][2];
                                sh_red[wid][grp + 8][c0 + 1] = acc[nh][l][3];
                            }
                        }
                    }
                    for (int r = 0; r < BM; ++r) {
                        if (sh_slot[r] != s) continue;
                        for (int c = 0; c < BJ; ++c) {
                            if (j0 + c >= R) continue;
                            float v = sh_red[0][r][c];
                            v = v + sh_red[1][r][c];
                            v = v + sh_red[2][r][c];
                            v = v + sh_red[3][r][c];
                            t[(m0 + r) * R + j0 + c] = v;
                        }
                    }
                }
            }
        }
    }
}

/* Exact host simulation of bw_lora_expand_tiled_kernel. */
void sim_bw_lora_expand(int ydt, const float* t, const int32_t* slot, const uint16_t* lb,
                        const float* sc, void* y, int64_t y_rs,
                        int64_t M, int64_t N, int64_t R, int64_t S) {
    constexpr int BM = bw_lora::kExMT, BN = bw_lora::kExNT, BJ = bw_lora::kExJC;
    const int64_t rt_cnt = (M + BM - 1) / BM;
    const int64_t nt_cnt = (N + BN - 1) / BN;
    const int Z = bw_lora::z_fan(rt_cnt * nt_cnt, S, M, BM);

    for (int64_t rt = 0; rt < rt_cnt; ++rt) {
        const int64_t m0 = rt * BM;
        int ex_slot[BM], ex_list[BM];
        bool any = false;
        for (int r = 0; r < BM; ++r) {
            int sv = -1;
            if (m0 + r < M) {
                const int raw = slot[m0 + r];
                if (raw >= 0 && raw < S) { sv = raw; any = true; }
            }
            ex_slot[r] = sv;
        }
        if (!any) continue;
        const int npass = bw_lora::distinct_slots(ex_slot, ex_list, BM);

        for (int64_t ct = 0; ct < nt_cnt; ++ct) {
            const int64_t n0 = ct * BN;
            for (int z = 0; z < Z; ++z) {
                if (z >= npass) continue;
                for (int p = z; p < npass; p += Z) {
                    const int s = ex_list[p];
                    float acc[BM][BN] = {};
                    for (int64_t j0 = 0; j0 < R; j0 += BJ) {
                        const int64_t jc = std::min<int64_t>(BJ, R - j0);
                        float sB[BJ][BN], sT[BJ][BM];
                        for (int jj = 0; jj < jc; ++jj) {
                            for (int nl = 0; nl < BN; ++nl) {
                                const int64_t n = n0 + nl;
                                sB[jj][nl] = (n < N) ? rad_bf16_to_f32(lb[(s * N + n) * R + j0 + jj]) : 0.0f;
                            }
                            for (int r = 0; r < BM; ++r)
                                sT[jj][r] = (ex_slot[r] == s) ? t[(m0 + r) * R + j0 + jj] : 0.0f;
                        }
                        for (int jj = 0; jj < jc; ++jj)
                            for (int r = 0; r < BM; ++r)
                                if (ex_slot[r] == s)
                                    for (int nl = 0; nl < BN; ++nl)
                                        acc[r][nl] = acc[r][nl] + sT[jj][r] * sB[jj][nl];
                    }
                    for (int r = 0; r < BM; ++r) {
                        if (ex_slot[r] != s) continue;
                        for (int nl = 0; nl < BN; ++nl) {
                            const int64_t n = n0 + nl;
                            if (n >= N) continue;
                            const float d = sc[s * N + n] * acc[r][nl];
                            sim_add_y(ydt, y, (m0 + r) * y_rs + n, d);
                        }
                    }
                }
            }
        }
    }
}

/* Exact host simulation of bw_lora_expand_mm_kernel (SM120 BF16 MMA). */
void sim_bw_lora_expand_mm(int ydt, const float* t, const int32_t* slot, const uint16_t* lb,
                           const float* sc, void* y, int64_t y_rs,
                           int64_t M, int64_t N, int64_t R, int64_t S) {
    constexpr int BM = bw_lora::kMmMT, BN = bw_lora::kMmNT, BJ = bw_lora::kMmJC, H_STRIDE = 40;
    const int64_t rt_cnt = (M + BM - 1) / BM;
    const int64_t nt_cnt = (N + BN - 1) / BN;

    for (int64_t rt = 0; rt < rt_cnt; ++rt) {
        const int64_t m0 = rt * BM;
        int mm_slot[BM], mm_list[BM];
        for (int r = 0; r < BM; ++r) {
            int sv = -1;
            if (m0 + r < M) {
                const int raw = slot[m0 + r];
                if (raw >= 0 && raw < S) sv = raw;
            }
            mm_slot[r] = sv;
        }
        const int npass = bw_lora::distinct_slots(mm_slot, mm_list, BM);
        if (npass == 0) continue;

        for (int64_t ct = 0; ct < nt_cnt; ++ct) {
            const int64_t n0 = ct * BN;
            for (int p = 0; p < npass; ++p) {
                const int s = mm_list[p];
                float acc[4][2][4][32][4] = {};
                for (int64_t j0 = 0; j0 < R; j0 += BJ) {
                    uint16_t sT[BM][H_STRIDE] = {}, sB[BN][H_STRIDE] = {};
                    for (int r = 0; r < BM; ++r)
                        for (int jj = 0; jj < BJ; ++jj)
                            sT[r][jj] = (mm_slot[r] == s && j0 + jj < R)
                                ? rad_f32_to_bf16(t[(m0 + r) * R + j0 + jj]) : 0u;
                    for (int c = 0; c < BN; ++c)
                        for (int jj = 0; jj < BJ; ++jj)
                            sB[c][jj] = (n0 + c < N && j0 + jj < R)
                                ? lb[(s * N + n0 + c) * R + j0 + jj] : 0u;

                    for (int wid = 0; wid < 4; ++wid) {
                        const int wm = (wid >> 1) * 32, wn = (wid & 1) * 32;
                        for (int kk = 0; kk < 2; ++kk) {
                            const int koff = kk * 16;
                            for (int mt = 0; mt < 2; ++mt) {
                                uint32_t af[32][4];
                                const int mr = wm + mt * 16;
                                for (int l = 0; l < 32; ++l) {
                                    const int grp = l >> 2, tg = l & 3;
                                    af[l][0] = ld_u32_pair(&sT[mr + grp][koff + tg * 2]);
                                    af[l][1] = ld_u32_pair(&sT[mr + grp + 8][koff + tg * 2]);
                                    af[l][2] = ld_u32_pair(&sT[mr + grp][koff + tg * 2 + 8]);
                                    af[l][3] = ld_u32_pair(&sT[mr + grp + 8][koff + tg * 2 + 8]);
                                }
                                for (int nt_i = 0; nt_i < 4; ++nt_i) {
                                    uint32_t bf[32][2];
                                    const int nc = wn + nt_i * 8;
                                    for (int l = 0; l < 32; ++l) {
                                        const int grp = l >> 2, tg = l & 3;
                                        bf[l][0] = ld_u32_pair(&sB[nc + grp][koff + tg * 2]);
                                        bf[l][1] = ld_u32_pair(&sB[nc + grp][koff + tg * 2 + 8]);
                                    }
                                    sim_mma_m16n8k16_bf16(acc[wid][mt][nt_i], af, bf);
                                }
                            }
                        }
                    }
                }
                for (int wid = 0; wid < 4; ++wid) {
                    const int wm = (wid >> 1) * 32, wn = (wid & 1) * 32;
                    for (int l = 0; l < 32; ++l) {
                        const int grp = l >> 2, tg = l & 3;
                        for (int mt = 0; mt < 2; ++mt) {
                            const int r0 = wm + mt * 16 + grp, r1 = r0 + 8;
                            for (int nt_i = 0; nt_i < 4; ++nt_i) {
                                const int64_t nc0 = n0 + wn + nt_i * 8 + tg * 2, nc1 = nc0 + 1;
                                if (mm_slot[r0] == s) {
                                    if (nc0 < N) sim_add_y(ydt, y, (m0 + r0) * y_rs + nc0, sc[s * N + nc0] * acc[wid][mt][nt_i][l][0]);
                                    if (nc1 < N) sim_add_y(ydt, y, (m0 + r0) * y_rs + nc1, sc[s * N + nc1] * acc[wid][mt][nt_i][l][1]);
                                }
                                if (mm_slot[r1] == s) {
                                    if (nc0 < N) sim_add_y(ydt, y, (m0 + r1) * y_rs + nc0, sc[s * N + nc0] * acc[wid][mt][nt_i][l][2]);
                                    if (nc1 < N) sim_add_y(ydt, y, (m0 + r1) * y_rs + nc1, sc[s * N + nc1] * acc[wid][mt][nt_i][l][3]);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

}  /* namespace */

TEST(lora_routing_and_code_conversions) {
    /* distinct_slots deduplicates, drops negative base markers, and sorts ascending. */
    const int raw[16] = { -1, 3, -5, 1, 3, 0, -1, 2, 1, 0, -1, -1, 7, 2, 7, -1 };
    int out[16] = {};
    const int n = bw_lora::distinct_slots(raw, out, 16);
    CHECK_EQ(n, 5);
    CHECK_EQ(out[0], 0); CHECK_EQ(out[1], 1); CHECK_EQ(out[2], 2);
    CHECK_EQ(out[3], 3); CHECK_EQ(out[4], 7);

    /* z_fan bounds and shrink MMA routing. */
    CHECK_EQ(bw_lora::z_fan(512, 4, 64, 16), 1);
    CHECK(bw_lora::z_fan(2, 4, 16, 16) == 4);
    CHECK(bw_lora::use_shrink_mma(bw_lora::kBF16, 1024, 1024, false));
    CHECK(!bw_lora::use_shrink_mma(bw_lora::kBF16, 1024, 128, true));
    CHECK(bw_lora::use_shrink_mma(bw_lora::kE4M3, 1024, 128, true));
    CHECK(!bw_lora::use_shrink_mma(bw_lora::kE4M3, 1024, 48, true));
    CHECK(!bw_lora::use_shrink_mma(bw_lora::kF16, 1024, 1024, false));
    CHECK(!bw_lora::use_shrink_mma(bw_lora::kF32, 1024, 1024, false));

    /* All 256 codes of E4M3, E5M2, and I8 convert bit-exact to BF16. */
    for (int b = 0; b < 256; ++b) {
        const uint8_t ub = static_cast<uint8_t>(b);
        const float fe4 = rad_fp8e4m3_to_f32(ub);
        const uint16_t bfe4 = sim_code_to_bf16(bw_lora::kE4M3, &ub, 0);
        if (std::isnan(fe4)) CHECK(std::isnan(rad_bf16_to_f32(bfe4)));
        else                 CHECK_EQ(f32_bits(rad_bf16_to_f32(bfe4)), f32_bits(fe4));

        const float fe5 = sim_e5m2_to_f32(ub);
        const uint16_t bfe5 = sim_code_to_bf16(bw_lora::kE5M2, &ub, 0);
        if (std::isnan(fe5)) CHECK(std::isnan(rad_bf16_to_f32(bfe5)));
        else                 CHECK_EQ(f32_bits(rad_bf16_to_f32(bfe5)), f32_bits(fe5));

        const int8_t si = static_cast<int8_t>(b);
        const uint16_t bfi8 = sim_code_to_bf16(bw_lora::kI8, &si, 0);
        CHECK_EQ(f32_bits(rad_bf16_to_f32(bfi8)), f32_bits(static_cast<float>(si)));
    }
}

TEST(lora_shrink_parity_and_m_invariance_vs_libref) {
    const RefLib ref = open_ref();
    REQUIRE(ref.shrink != nullptr);

    struct Case {
        const char* name;
        int adt;
        uint32_t dt;
        const char* dt_str;
        int64_t M, K, R, S, group, row_pad;
    };
    const Case cases[] = {
        { "bf16_r16_k128_mixed",    bw_lora::kBF16, RAD_BF16,   "bf16",      19, 128, 16, 4,   0,  0 },
        { "bf16_r48_k300_strided",  bw_lora::kBF16, RAD_BF16,   "bf16",      35, 300, 48, 3,   0, 32 },
        { "bf16_r1_k64_decode",     bw_lora::kBF16, RAD_BF16,   "bf16",       1,  64,  1, 2,   0,  0 },
        { "e4m3_g128_r24_mixed",    bw_lora::kE4M3, RAD_F8E4M3, "fp8_e4m3",  20, 256, 24, 4, 128,  0 },
        { "e5m2_g64_r16_mixed",     bw_lora::kE5M2, RAD_F8E5M2, "fp8_e5m2",  17, 192, 16, 3,  64,  0 },
        { "i8_g128_r32_mixed",      bw_lora::kI8,   RAD_I8,     "i8",        25, 256, 32, 4, 128,  0 },
        { "f16_scalar_r20",         bw_lora::kF16,  RAD_F16,    "f16",        9, 140, 20, 3,   0,  0 },
        { "f32_scalar_r12",         bw_lora::kF32,  RAD_F32,    "f32",        7, 130, 12, 3,   0,  0 },
        { "i8_unaligned_g36_scalar",bw_lora::kI8,   RAD_I8,     "i8",         9, 144, 16, 3,  36,  0 },
    };

    const uint32_t kSentinelBits = 0x7fc01234u;
    float kSentinel = 0.0f;
    std::memcpy(&kSentinel, &kSentinelBits, 4);

    for (const auto& tc : cases) {
        const int64_t a_rs = tc.K + tc.row_pad;
        const bool coded = (tc.adt >= bw_lora::kE4M3);
        const int64_t ng = coded ? ((tc.K + tc.group - 1) / tc.group) : 0;

        std::vector<uint8_t> a_buf(static_cast<size_t>(tc.M * a_rs * 4), 0);
        for (int64_t m = 0; m < tc.M; ++m) {
            for (int64_t k = 0; k < tc.K; ++k) {
                const float v = rand_f32(1.5f);
                const int64_t idx = m * a_rs + k;
                if (tc.adt == bw_lora::kBF16) reinterpret_cast<uint16_t*>(a_buf.data())[idx] = rad_f32_to_bf16(v);
                else if (tc.adt == bw_lora::kF16) reinterpret_cast<uint16_t*>(a_buf.data())[idx] = rad_f32_to_f16(v);
                else if (tc.adt == bw_lora::kF32) reinterpret_cast<float*>(a_buf.data())[idx] = v;
                else if (tc.adt == bw_lora::kE4M3) a_buf[static_cast<size_t>(idx)] = rad_f32_to_fp8e4m3(v);
                else if (tc.adt == bw_lora::kE5M2) a_buf[static_cast<size_t>(idx)] = static_cast<uint8_t>(rad_f32_to_f16(v) >> 8);
                else reinterpret_cast<int8_t*>(a_buf.data())[idx] = static_cast<int8_t>(std::lround(v * 60.0f));
            }
        }
        std::vector<float> a_sc(static_cast<size_t>(coded ? (tc.M * ng) : 1), 1.0f);
        if (coded) for (auto& v : a_sc) v = 0.05f + std::fabs(rand_f32(0.25f));

        std::vector<int32_t> slot(static_cast<size_t>(tc.M));
        for (int64_t m = 0; m < tc.M; ++m) {
            if (tc.M == 1) slot[0] = 0;
            else if (m % 5 == 0) slot[static_cast<size_t>(m)] = -1;
            else if (m % 7 == 0) slot[static_cast<size_t>(m)] = static_cast<int32_t>(tc.S);
            else if (m % 11 == 0) slot[static_cast<size_t>(m)] = -5;
            else slot[static_cast<size_t>(m)] = static_cast<int32_t>(m % tc.S);
        }

        std::vector<uint16_t> la(static_cast<size_t>(tc.S * tc.R * tc.K));
        for (auto& v : la) v = rad_f32_to_bf16(rand_f32(0.5f));

        std::vector<float> t_ref(static_cast<size_t>(tc.M * tc.R), kSentinel);
        std::vector<float> t_bw(static_cast<size_t>(tc.M * tc.R), kSentinel);

        RadParam p[] = { P_I("M", tc.M), P_I("K", tc.K), P_I("R", tc.R), P_I("S", tc.S),
                         P_I("group", coded ? tc.group : 0), P_S("dtype", tc.dt_str) };
        RadTensor ts[] = {
            make_2d(a_buf.data(), tc.dt, tc.M, tc.K, a_rs),
            coded ? make_2d(a_sc.data(), RAD_F32, tc.M, ng) : make_absent(),
            make_1d(slot.data(), RAD_I32, tc.M),
            make_3d(la.data(), RAD_BF16, tc.S, tc.R, tc.K),
            make_2d(t_ref.data(), RAD_F32, tc.M, tc.R)
        };
        RadArgs a_arg { ts, 5, p, 6, nullptr, 0, nullptr, 0, 1, -1, 0 };
        CHECK_EQ(ref.shrink(&a_arg, nullptr), RAD_OK);

        const int64_t eff_group = coded ? bw_lora::grid_block(tc.K, ng) : tc.K;
        sim_bw_lora_shrink(tc.adt, a_buf.data(), a_rs, coded ? a_sc.data() : nullptr, ng,
                           slot.data(), la.data(), t_bw.data(), tc.M, tc.K, tc.R, tc.S,
                           eff_group);

        double max_err = 0.0;
        for (int64_t m = 0; m < tc.M; ++m) {
            const bool is_base = (slot[static_cast<size_t>(m)] < 0 || slot[static_cast<size_t>(m)] >= tc.S);
            for (int64_t j = 0; j < tc.R; ++j) {
                const size_t idx = static_cast<size_t>(m * tc.R + j);
                if (is_base) {
                    /* Base rows must keep sentinel NaN bit-for-bit untouched! */
                    CHECK_EQ(f32_bits(t_bw[idx]), kSentinelBits);
                    CHECK_EQ(f32_bits(t_ref[idx]), kSentinelBits);
                } else {
                    CHECK(std::isfinite(t_ref[idx]));
                    CHECK(std::isfinite(t_bw[idx]));
                    const double err = std::fabs(static_cast<double>(t_bw[idx]) - static_cast<double>(t_ref[idx]));
                    max_err = std::max(max_err, err);
                }
            }
        }
        std::fprintf(stderr, "    shrink %-26s max_abs=%.4e\n", tc.name, max_err);
        CHECK(max_err <= 5e-4);

        /* M-invariance check: run one active row alone (M=1) and confirm bit-exact equality! */
        int64_t probe = -1;
        for (int64_t m = 0; m < tc.M; ++m) {
            if (slot[static_cast<size_t>(m)] >= 0 && slot[static_cast<size_t>(m)] < tc.S) { probe = m; break; }
        }
        if (probe >= 0) {
            const size_t elem_sz = (tc.adt == bw_lora::kF32) ? 4 : ((tc.adt <= bw_lora::kF16) ? 2 : 1);
            std::vector<float> t_solo(static_cast<size_t>(tc.R), kSentinel);
            sim_bw_lora_shrink(tc.adt, a_buf.data() + static_cast<size_t>(probe * a_rs) * elem_sz, a_rs,
                               coded ? (a_sc.data() + probe * ng) : nullptr, ng,
                               &slot[static_cast<size_t>(probe)], la.data(), t_solo.data(),
                               1, tc.K, tc.R, tc.S, eff_group);
            for (int64_t j = 0; j < tc.R; ++j) {
                CHECK_EQ(f32_bits(t_solo[static_cast<size_t>(j)]),
                         f32_bits(t_bw[static_cast<size_t>(probe * tc.R + j)]));
            }
        }
    }
}

TEST(lora_expand_and_expand_mm_parity_zero_scale_and_base_neg_zero_vs_libref) {
    const RefLib ref = open_ref();
    REQUIRE(ref.expand != nullptr);
    REQUIRE(ref.expand_mm != nullptr);

    struct Case {
        const char* name;
        int ydt;
        uint32_t dt;
        const char* dt_str;
        int64_t M, N, R, S, row_pad;
    };
    const Case cases[] = {
        { "bf16_m35_n140_r48",  bw_lora::kBF16, RAD_BF16, "bf16", 35, 140, 48, 4,  0 },
        { "bf16_m70_n135_r70",  bw_lora::kBF16, RAD_BF16, "bf16", 70, 135, 70, 3, 16 },
        { "f16_m19_n100_r24",   bw_lora::kF16,  RAD_F16,  "f16",  19, 100, 24, 3,  0 },
        { "f32_m33_n130_r32",   bw_lora::kF32,  RAD_F32,  "f32",  33, 130, 32, 4,  0 },
        { "bf16_m1_n64_r8",     bw_lora::kBF16, RAD_BF16, "bf16",  1,  64,  8, 2,  0 },
    };

    for (const auto& tc : cases) {
        const int64_t y_rs = tc.N + tc.row_pad;
        const size_t y_el_sz = (tc.ydt == bw_lora::kF32) ? 4 : 2;
        std::vector<float> t(static_cast<size_t>(tc.M * tc.R));
        for (auto& v : t) v = rand_f32(1.2f);
        std::vector<int32_t> slot(static_cast<size_t>(tc.M));
        for (int64_t m = 0; m < tc.M; ++m) {
            if (tc.M == 1) slot[0] = 0;
            else if (m % 4 == 0) slot[static_cast<size_t>(m)] = -1;
            else if (m % 9 == 0) slot[static_cast<size_t>(m)] = static_cast<int32_t>(tc.S);
            else slot[static_cast<size_t>(m)] = static_cast<int32_t>(m % tc.S);
        }
        std::vector<uint16_t> lb(static_cast<size_t>(tc.S * tc.N * tc.R));
        for (auto& v : lb) v = rad_f32_to_bf16(rand_f32(0.5f));
        std::vector<float> sc(static_cast<size_t>(tc.S * tc.N));
        for (int64_t s = 0; s < tc.S; ++s) {
            for (int64_t n = 0; n < tc.N; ++n) {
                /* Mix zero-scale adapter/columns alongside positive and negative scales. */
                sc[static_cast<size_t>(s * tc.N + n)] = ((s == tc.S - 1) || (n % 11 == 0))
                    ? 0.0f : rand_f32(1.5f);
            }
        }

        /* Initialize y with -0.0 on base rows to prove expand neither reads nor writes them! */
        std::vector<uint8_t> y_orig(static_cast<size_t>(tc.M * y_rs) * y_el_sz, 0);
        for (int64_t m = 0; m < tc.M; ++m) {
            const bool is_base = (slot[static_cast<size_t>(m)] < 0 || slot[static_cast<size_t>(m)] >= tc.S);
            for (int64_t n = 0; n < tc.N; ++n) {
                const float v = is_base ? -0.0f : rand_f32(1.0f);
                const int64_t idx = m * y_rs + n;
                if (tc.ydt == bw_lora::kBF16) reinterpret_cast<uint16_t*>(y_orig.data())[idx] = rad_f32_to_bf16(v);
                else if (tc.ydt == bw_lora::kF16) reinterpret_cast<uint16_t*>(y_orig.data())[idx] = rad_f32_to_f16(v);
                else reinterpret_cast<float*>(y_orig.data())[idx] = v;
            }
        }

        /* 1. Exact tiled lora_expand (must match libref bit-for-bit!). */
        {
            std::vector<uint8_t> y_ref = y_orig, y_bw = y_orig;
            RadParam p[] = { P_I("M", tc.M), P_I("N", tc.N), P_I("R", tc.R), P_I("S", tc.S), P_S("dtype", tc.dt_str) };
            RadTensor ts[] = {
                make_2d(t.data(), RAD_F32, tc.M, tc.R),
                make_1d(slot.data(), RAD_I32, tc.M),
                make_3d(lb.data(), RAD_BF16, tc.S, tc.N, tc.R),
                make_2d(sc.data(), RAD_F32, tc.S, tc.N),
                make_2d(y_ref.data(), tc.dt, tc.M, tc.N, y_rs)
            };
            RadArgs a_arg { ts, 5, p, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
            CHECK_EQ(ref.expand(&a_arg, nullptr), RAD_OK);

            sim_bw_lora_expand(tc.ydt, t.data(), slot.data(), lb.data(), sc.data(),
                               y_bw.data(), y_rs, tc.M, tc.N, tc.R, tc.S);
            CHECK(y_bw == y_ref);
        }

        /* 2. SM120 Tensor-Core MMA lora_expand_mm (vs libref lora_expand_mm + exact base-row bytes). */
        {
            std::vector<uint8_t> y_ref = y_orig, y_bw = y_orig;
            RadParam p[] = { P_I("M", tc.M), P_I("N", tc.N), P_I("R", tc.R), P_I("S", tc.S), P_S("dtype", tc.dt_str) };
            RadTensor ts[] = {
                make_2d(t.data(), RAD_F32, tc.M, tc.R),
                make_1d(slot.data(), RAD_I32, tc.M),
                make_3d(lb.data(), RAD_BF16, tc.S, tc.N, tc.R),
                make_2d(sc.data(), RAD_F32, tc.S, tc.N),
                make_2d(y_ref.data(), tc.dt, tc.M, tc.N, y_rs)
            };
            RadArgs a_arg { ts, 5, p, 5, nullptr, 0, nullptr, 0, 1, -1, 0 };
            CHECK_EQ(ref.expand_mm(&a_arg, nullptr), RAD_OK);

            sim_bw_lora_expand_mm(tc.ydt, t.data(), slot.data(), lb.data(), sc.data(),
                                  y_bw.data(), y_rs, tc.M, tc.N, tc.R, tc.S);

            double max_err = 0.0;
            for (int64_t m = 0; m < tc.M; ++m) {
                const bool is_base = (slot[static_cast<size_t>(m)] < 0 || slot[static_cast<size_t>(m)] >= tc.S);
                for (int64_t n = 0; n < tc.N; ++n) {
                    const int64_t idx = m * y_rs + n;
                    if (is_base) {
                        CHECK_EQ(std::memcmp(y_bw.data() + idx * y_el_sz, y_orig.data() + idx * y_el_sz, y_el_sz), 0);
                    } else {
                        auto rd = [&](const std::vector<uint8_t>& buf) -> float {
                            if (tc.ydt == bw_lora::kBF16) return rad_bf16_to_f32(reinterpret_cast<const uint16_t*>(buf.data())[idx]);
                            if (tc.ydt == bw_lora::kF16)  return rad_f16_to_f32(reinterpret_cast<const uint16_t*>(buf.data())[idx]);
                            return reinterpret_cast<const float*>(buf.data())[idx];
                        };
                        const float b_v = rd(y_bw);
                        const float r_v = rd(y_ref);
                        CHECK(std::isfinite(b_v));
                        CHECK(std::isfinite(r_v));
                        max_err = std::max(max_err, std::fabs(static_cast<double>(b_v) - static_cast<double>(r_v)));
                    }
                }
            }
            std::fprintf(stderr, "    expand_mm %-23s max_abs=%.4e\n", tc.name, max_err);
            const double tol = (tc.ydt == bw_lora::kBF16) ? 1e-2 : ((tc.ydt == bw_lora::kF16) ? 2e-3 : 1e-4);
            CHECK(max_err <= tol);
        }
    }
}

RAD_TEST_MAIN()
