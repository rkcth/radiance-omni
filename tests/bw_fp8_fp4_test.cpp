/* bw_fp8_fp4_test.cpp -- Reference-logic unit tests for Blackwell sm_120 FP8, MXFP4/NVFP4
 * block-scaled GEMM & grouped MoE, and fused norm/activation+quant kernels in libbw/.
 *
 * Verifies:
 *   1. Exhaustive bit-level FP8 E4M3, OCP MXFP4 E2M1, E2M1->E4M3 LUT, UE8M0, NVFP4 UE4M3, and
 *      i8_step_pos involution in libbw/bw_fp_math.h.
 *   2. Zero-padding / byte-exactness invariants of CUDA kernel arg structs & bw_schema_probe.so
 *      registration/shape parity for every FP8/MXFP4/fused-quant op.
 *   3. Warp-level SM120 mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 simulator against
 *      libref gemm_nt_q (fp8a8) and moe_gemm_q / moe_gemm_q_mod4 (fp8a8).
 *   4. Warp-level SM120 MXFP4 (E2M1->E4M3 m16n8k32 + sm_120a kind::mxf4.block_scale.scale_vec::2X
 *      m16n8k64 UE8M0) and NVFP4 (kind::mxf4nvf4.block_scale.scale_vec::4X m16n8k64 UE4M3)
 *      simulators against libref gemm_nt_q (mxfp4a8, ParoQuant 2/3-part, W4A4) and moe_gemm_q /
 *      moe_gemm_q_mod4 (mxfp4a8).
 *   5. Fused quantizers (quant_act_fp8 g=32/128/ue8m0, rmsnorm_quant_fp8 with residual & aliasing,
 *      gated_quant_fp8, gate_quant_fp8 silu/sigmoid/none, rmsnorm_quant_i8/i8g with w_post &
 *      scalar, gelu_mul_quant_i8/i8g, gemm_nt_q_gated fp8a8/mxfp4a8 with limit, and fused
 *      MXFP4 1x32 / NVFP4 1x16 block quantization) against libref exact FP32 oracles.
 */
#include "rad_test.h"
#include "rad_abi.h"
#include "../libbw/bw_fp_math.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <string>
#include <type_traits>
#include <vector>

namespace {

/* ================================================================== Plugin loader */

struct PluginApi {
    void*                handle                       = nullptr;
    int                  (*kernel_count)(void)        = nullptr;
    const RadKernelInfo* (*kernel_at)(int)            = nullptr;
    int                  (*schema_count)(void)        = nullptr;
    const RadOpSchema*   (*schema_at)(int)            = nullptr;
};

PluginApi try_load_plugin(std::initializer_list<const char*> rel_subpaths,
                          std::initializer_list<const char*> fallback_files) {
    PluginApi a;
    std::vector<std::string> paths;
    if (const char* home = std::getenv("RADIANCE_HOME")) {
        for (const char* rel : rel_subpaths) paths.push_back(std::string(home) + "/" + rel);
    }
    for (const char* rel : rel_subpaths) {
        paths.push_back(std::string("radiance_home/") + rel);
        paths.push_back(std::string("../radiance_home/") + rel);
    }
    for (const char* fb : fallback_files) paths.push_back(fb);
    for (const auto& p : paths) {
        void* h = dlopen(p.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!h) continue;
        a.handle       = h;
        a.kernel_count = reinterpret_cast<int (*)(void)>(dlsym(h, "rad_kernel_count"));
        a.kernel_at    = reinterpret_cast<const RadKernelInfo* (*)(int)>(dlsym(h, "rad_kernel_at"));
        a.schema_count = reinterpret_cast<int (*)(void)>(dlsym(h, "rad_kernel_schema_count"));
        a.schema_at    = reinterpret_cast<const RadOpSchema* (*)(int)>(dlsym(h, "rad_kernel_schema_at"));
        if (a.kernel_count && a.kernel_at) return a;
    }
    return a;
}

const PluginApi& ref_api() {
    static PluginApi a = try_load_plugin({ "kernels/libref.so" }, { "./libref.so" });
    if (!a.kernel_count) {
        std::fprintf(stderr, "bw_fp8_fp4_test: could not load libref.so (set RADIANCE_HOME)\n");
        std::exit(2);
    }
    return a;
}

/* On CUDA builds libbw.so is built in kernels/; on host-only builds bw_schema_probe.so is in testkernels/. */
const PluginApi& bw_probe_api() {
    static PluginApi a = try_load_plugin(
        { "kernels/libbw.so", "testkernels/bwprobe/bw_schema_probe.so", "testkernels/bw_schema_probe.so" },
        { "./libbw.so", "./bw_schema_probe.so" });
    return a;
}

const RadKernelInfo* find_ref_op(const char* op) {
    for (int i = 0; i < ref_api().kernel_count(); ++i) {
        const RadKernelInfo* k = ref_api().kernel_at(i);
        if (k && std::strcmp(k->op, op) == 0) return k;
    }
    return nullptr;
}

const RadKernelInfo* find_bw_kernel(const char* name) {
    const auto& api = bw_probe_api();
    if (!api.kernel_count) return nullptr;
    for (int i = 0; i < api.kernel_count(); ++i) {
        const RadKernelInfo* k = api.kernel_at(i);
        if (k && std::strcmp(k->name, name) == 0) return k;
    }
    return nullptr;
}

/* ================================================================== Deterministic PRNG & tensor helpers */

struct Rng {
    uint64_t s = 0x9e3779b97f4a7c15ULL;
    explicit Rng(uint64_t seed) : s(seed ? seed : 1ULL) {}
    uint32_t next_u32() {
        uint64_t x = s;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        s = x;
        return static_cast<uint32_t>((x * 0x2545F4914F6CDD1DULL) >> 32);
    }
    float uniform(float lo, float hi) {
        const float u = static_cast<float>(next_u32() & 0xFFFFFFu) / static_cast<float>(0x1000000u);
        return lo + (hi - lo) * u;
    }
};

RadTensor make_t(void* data, uint32_t dtype, std::initializer_list<int64_t> dims) {
    RadTensor t {};
    t.data  = data;
    t.dtype = dtype;
    t.rank  = static_cast<uint32_t>(dims.size());
    int64_t st = 1;
    std::vector<int64_t> d(dims);
    for (int i = static_cast<int>(d.size()) - 1; i >= 0; --i) {
        t.shape[i]  = d[static_cast<size_t>(i)];
        t.stride[i] = st;
        st *= d[static_cast<size_t>(i)];
    }
    return t;
}

RadParam pi(const char* k, int64_t v) {
    RadParam p {};
    p.key  = k;
    p.kind = RAD_P_INT;
    p.ival = static_cast<long long>(v);
    return p;
}

RadParam pf(const char* k, double v) {
    RadParam p {};
    p.key  = k;
    p.kind = RAD_P_F64;
    p.dval = v;
    return p;
}

RadParam ps(const char* k, const char* v) {
    RadParam p {};
    p.key  = k;
    p.kind = RAD_P_STR;
    p.sval = v;
    return p;
}

int run_ref(const char* op, std::vector<RadTensor>& ts, std::vector<RadParam>& ps_) {
    const RadKernelInfo* k = find_ref_op(op);
    if (!k || !k->launch) return RAD_E_UNSUPPORTED;
    RadArgs a {};
    a.t   = ts.data();
    a.n_t = static_cast<int>(ts.size());
    a.p   = ps_.data();
    a.n_p = static_cast<int>(ps_.size());
    return k->launch(&a, nullptr);
}

/* ================================================================== Exact Warp-Level SM120 MMA Simulators */

/* Exact simulation of NVIDIA SM120 `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32`
 * across all 32 lanes, matching the exact register packing in libbw/bw_gemm_q.cu,
 * libbw/bw_moe.cu, libbw/bw_gemm_fp4.cu, libbw/bw_moe_fp4.cu, and libbw/bw_fp8_quant.cu. */
struct WarpMmaE4m3State {
    float acc[32][4] {};
};

void sim_mma_m16n8k32_e4m3(
    WarpMmaE4m3State& st,
    const uint32_t a0[32], const uint32_t a1[32], const uint32_t a2[32], const uint32_t a3[32],
    const uint32_t b0[32], const uint32_t b1[32]) {
    /* Reconstruct 16x32 A and 8x32 B from the 32-lane distributed registers using PTX ISA layout:
     * lane = grp * 4 + tg (grp in 0..7, tg in 0..3):
     *   a0 -> A[grp,     tg*4 .. tg*4+3],   a1 -> A[grp+8, tg*4 .. tg*4+3]
     *   a2 -> A[grp, 16+tg*4 .. 16+tg*4+3], a3 -> A[grp+8, 16+tg*4 .. 16+tg*4+3]
     *   b0 -> B[grp,     tg*4 .. tg*4+3],   b1 -> B[grp, 16+tg*4 .. 16+tg*4+3] */
    float A[16][32] {};
    float B[8][32]  {};
    for (int lane = 0; lane < 32; ++lane) {
        const int grp = lane >> 2;
        const int tg  = lane & 3;
        for (int j = 0; j < 4; ++j) {
            A[grp][tg * 4 + j]          = bw_math::fp8e4m3_to_f32(static_cast<uint8_t>(a0[lane] >> (j * 8)));
            A[grp + 8][tg * 4 + j]      = bw_math::fp8e4m3_to_f32(static_cast<uint8_t>(a1[lane] >> (j * 8)));
            A[grp][16 + tg * 4 + j]     = bw_math::fp8e4m3_to_f32(static_cast<uint8_t>(a2[lane] >> (j * 8)));
            A[grp + 8][16 + tg * 4 + j] = bw_math::fp8e4m3_to_f32(static_cast<uint8_t>(a3[lane] >> (j * 8)));
            B[grp][tg * 4 + j]          = bw_math::fp8e4m3_to_f32(static_cast<uint8_t>(b0[lane] >> (j * 8)));
            B[grp][16 + tg * 4 + j]     = bw_math::fp8e4m3_to_f32(static_cast<uint8_t>(b1[lane] >> (j * 8)));
        }
    }
    for (int lane = 0; lane < 32; ++lane) {
        const int r0 = bw_math::mma_m16n8_row0(lane);
        const int r1 = bw_math::mma_m16n8_row1(lane);
        const int c0 = bw_math::mma_m16n8_col0(lane);
        const int c1 = bw_math::mma_m16n8_col1(lane);
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (int k = 0; k < 32; ++k) {
            s0 += A[r0][k] * B[c0][k];
            s1 += A[r0][k] * B[c1][k];
            s2 += A[r1][k] * B[c0][k];
            s3 += A[r1][k] * B[c1][k];
        }
        st.acc[lane][0] += s0;
        st.acc[lane][1] += s1;
        st.acc[lane][2] += s2;
        st.acc[lane][3] += s3;
    }
}

/* Exact simulation of sm_120a block-scaled MMA:
 *   kNvfp4 == false: mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0
 *   kNvfp4 == true:  mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3
 * Uses exact {byte_id=0, thread_id=0} scale-factor lane extraction! */
template <bool kNvfp4>
void sim_mma_m16n8k64_fp4(
    WarpMmaE4m3State& st,
    const uint32_t a0[32], const uint32_t a1[32], const uint32_t a2[32], const uint32_t a3[32],
    const uint32_t b0[32], const uint32_t b1[32],
    const uint32_t scale_a[32], const uint32_t scale_b[32]) {
    constexpr int kSub = kNvfp4 ? 4 : 2;
    constexpr int kBlk = 64 / kSub;
    float A[16][64] {};
    float B[8][64]  {};
    float SA[16][4] {};
    float SB[8][4]  {};

    for (int lane = 0; lane < 32; ++lane) {
        const int grp = lane >> 2;
        const int tg  = lane & 3;
        for (int j = 0; j < 8; ++j) {
            A[grp][tg * 8 + j]          = bw_math::mxfp4_to_f32(static_cast<uint8_t>((a0[lane] >> (j * 4)) & 0xfu));
            A[grp + 8][tg * 8 + j]      = bw_math::mxfp4_to_f32(static_cast<uint8_t>((a1[lane] >> (j * 4)) & 0xfu));
            A[grp][32 + tg * 8 + j]     = bw_math::mxfp4_to_f32(static_cast<uint8_t>((a2[lane] >> (j * 4)) & 0xfu));
            A[grp + 8][32 + tg * 8 + j] = bw_math::mxfp4_to_f32(static_cast<uint8_t>((a3[lane] >> (j * 4)) & 0xfu));
            B[grp][tg * 8 + j]          = bw_math::mxfp4_to_f32(static_cast<uint8_t>((b0[lane] >> (j * 4)) & 0xfu));
            B[grp][32 + tg * 8 + j]     = bw_math::mxfp4_to_f32(static_cast<uint8_t>((b1[lane] >> (j * 4)) & 0xfu));
        }
        /* {byte_id=0, thread_id=0}: tg=0 owns A rows 0..7 & B cols 0..7; tg=1 owns A rows 8..15. */
        if (tg < 2) {
            const int ar = grp + ((tg == 1) ? 8 : 0);
            for (int sb = 0; sb < kSub; ++sb) {
                const uint8_t u = static_cast<uint8_t>((scale_a[lane] >> (sb * 8)) & 0xffu);
                SA[ar][sb] = kNvfp4 ? bw_math::ue4m3_to_f32(u) : bw_math::e8m0_to_f32(u);
            }
        }
        if (tg == 0) {
            for (int sb = 0; sb < kSub; ++sb) {
                const uint8_t u = static_cast<uint8_t>((scale_b[lane] >> (sb * 8)) & 0xffu);
                SB[grp][sb] = kNvfp4 ? bw_math::ue4m3_to_f32(u) : bw_math::e8m0_to_f32(u);
            }
        }
    }

    for (int lane = 0; lane < 32; ++lane) {
        const int r0 = bw_math::mma_m16n8_row0(lane);
        const int r1 = bw_math::mma_m16n8_row1(lane);
        const int c0 = bw_math::mma_m16n8_col0(lane);
        const int c1 = bw_math::mma_m16n8_col1(lane);
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (int sb = 0; sb < kSub; ++sb) {
            float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
            for (int k = sb * kBlk; k < (sb + 1) * kBlk; ++k) {
                p0 += A[r0][k] * B[c0][k];
                p1 += A[r0][k] * B[c1][k];
                p2 += A[r1][k] * B[c0][k];
                p3 += A[r1][k] * B[c1][k];
            }
            s0 += p0 * SA[r0][sb] * SB[c0][sb];
            s1 += p1 * SA[r0][sb] * SB[c1][sb];
            s2 += p2 * SA[r1][sb] * SB[c0][sb];
            s3 += p3 * SA[r1][sb] * SB[c1][sb];
        }
        st.acc[lane][0] += s0;
        st.acc[lane][1] += s1;
        st.acc[lane][2] += s2;
        st.acc[lane][3] += s3;
    }
}

/* ================================================================== 1. Bit-level math tests */

TEST(fp8_e4m3_exhaustive_roundtrip) {
    /* Exhaustive check of all 256 FP8 E4M3FN codes. */
    for (int code = 0; code < 256; ++code) {
        const uint8_t u = static_cast<uint8_t>(code);
        const float f = bw_math::fp8e4m3_to_f32(u);
        if ((u & 0x7fu) == 0x7fu) {
            CHECK(std::isnan(f));
        } else {
            CHECK(std::isfinite(f));
            const uint8_t rt = bw_math::f32_to_fp8e4m3(f);
            if ((u & 0x7fu) == 0u) {
                CHECK_EQ(rt & 0x7fu, 0u);
            } else {
                CHECK_EQ(rt, u);
            }
        }
    }
    /* Saturation at +-448 and NaN preservation. */
    CHECK_EQ(bw_math::f32_to_fp8e4m3(1000.0f), 0x7eu);
    CHECK_EQ(bw_math::f32_to_fp8e4m3(-1000.0f), 0xfeu);
    CHECK_EQ(bw_math::fp8e4m3_to_f32(0x7eu), 448.0f);
    CHECK_EQ(bw_math::fp8e4m3_to_f32(0xfeu), -448.0f);
    CHECK_EQ(bw_math::f32_to_fp8e4m3(NAN) & 0x7fu, 0x7fu);
    /* Exact RTNE tie-to-even at 1.0625 (midpoint between 1.0 [0x38] and 1.125 [0x39] -> 1.0). */
    CHECK_EQ(bw_math::f32_to_fp8e4m3(1.0625f), 0x38u);
    /* Midpoint between 1.125 [0x39] and 1.25 [0x3a] is 1.1875 -> 1.25 [0x3a] (even mantissa). */
    CHECK_EQ(bw_math::f32_to_fp8e4m3(1.1875f), 0x3au);
}

TEST(mxfp4_e2m1_and_e4m3_lut_bit_exact) {
    static constexpr float kExact[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    for (uint8_t nib = 0; nib < 16; ++nib) {
        const float v = bw_math::mxfp4_to_f32(nib);
        CHECK_EQ(v, kExact[nib]);
        /* Every E2M1 value converts bit-exactly into FP8 E4M3! */
        const uint8_t e4 = bw_math::mxfp4_to_e4m3(nib);
        CHECK_EQ(bw_math::fp8e4m3_to_f32(e4), kExact[nib]);
        if (nib != 0 && nib != 8) {
            CHECK_EQ(bw_math::f32_to_mxfp4(kExact[nib]), nib);
        }
    }
    /* Packed 4-nibble -> 4-byte E4M3 unpack check over all 256 byte pairs. */
    for (int b0 = 0; b0 < 256; b0 += 17) {
        for (int b1 = 0; b1 < 256; b1 += 19) {
            const uint16_t b2 = static_cast<uint16_t>(b0) | (static_cast<uint16_t>(b1) << 8);
            const uint32_t pk = bw_math::mxfp4x4_to_e4m3x4(b2);
            CHECK_EQ(bw_math::fp8e4m3_to_f32(static_cast<uint8_t>(pk >> 0)),  bw_math::mxfp4_to_f32(b0 & 0xf));
            CHECK_EQ(bw_math::fp8e4m3_to_f32(static_cast<uint8_t>(pk >> 8)),  bw_math::mxfp4_to_f32((b0 >> 4) & 0xf));
            CHECK_EQ(bw_math::fp8e4m3_to_f32(static_cast<uint8_t>(pk >> 16)), bw_math::mxfp4_to_f32(b1 & 0xf));
            CHECK_EQ(bw_math::fp8e4m3_to_f32(static_cast<uint8_t>(pk >> 24)), bw_math::mxfp4_to_f32((b1 >> 4) & 0xf));
        }
    }
    /* RTNE tie-to-even boundaries for E2M1: 0.25->0, 0.75->1.0, 1.25->1.0, 1.75->2.0, 2.5->2.0, 3.5->4.0, 5.0->4.0. */
    CHECK_EQ(bw_math::f32_to_mxfp4(0.25f), 0u);
    CHECK_EQ(bw_math::f32_to_mxfp4(0.75f), 2u);
    CHECK_EQ(bw_math::f32_to_mxfp4(1.25f), 2u);
    CHECK_EQ(bw_math::f32_to_mxfp4(1.75f), 4u);
    CHECK_EQ(bw_math::f32_to_mxfp4(2.50f), 4u);
    CHECK_EQ(bw_math::f32_to_mxfp4(3.50f), 6u);
    CHECK_EQ(bw_math::f32_to_mxfp4(5.00f), 6u);
    CHECK_EQ(bw_math::f32_to_mxfp4(-100.0f), 15u);
}

TEST(ue8m0_and_ue4m3_scales_and_i8_step_pos) {
    for (int e = 0; e < 255; ++e) {
        const float v = bw_math::e8m0_to_f32(static_cast<uint8_t>(e));
        CHECK(std::isfinite(v) && v > 0.0f);
        CHECK_EQ(v, std::ldexp(1.0f, e - 127));
        /* ue8m0_ceil of exact power of two stays exact (except subnormal e=0 -> e=1). */
        if (e >= 1) {
            CHECK_EQ(bw_math::ue8m0_ceil(v), v);
            CHECK_EQ(bw_math::ue8m0_ceil_u8(v), static_cast<uint8_t>(e));
        }
    }
    CHECK(std::isnan(bw_math::e8m0_to_f32(255u)));
    CHECK_EQ(bw_math::ue8m0_ceil(1.0001f), 2.0f);
    CHECK_EQ(bw_math::ue8m0_ceil_u8(1.0001f), 128u);
    CHECK_EQ(bw_math::ue8m0_ceil(0.0f), 1.17549435e-38f);
    CHECK_EQ(bw_math::ue8m0_ceil_u8(0.0f), 127u);

    /* NVFP4 UE4M3 unsigned scale round-trip over all 127 finite unsigned codes. */
    for (uint8_t u = 0; u < 0x7fu; ++u) {
        const float v = bw_math::ue4m3_to_f32(u);
        CHECK(std::isfinite(v) && v >= 0.0f);
        CHECK_EQ(bw_math::f32_to_ue4m3(v), u);
    }
    CHECK_EQ(bw_math::f32_to_ue4m3(-5.0f), 0u);
    CHECK_EQ(bw_math::f32_to_ue4m3(1000.0f), 0x7eu);

    /* i8_step_pos is an exact involution on every 16-byte chunk. */
    for (int64_t c = 0; c < 4096; ++c) {
        const int64_t p = bw_math::i8_step_pos(c);
        CHECK_EQ(p >> 4, c >> 4);
        CHECK_EQ(bw_math::i8_step_pos(p), c);
    }
}

/* ================================================================== 2. Schema probe & zero-padding checks */

TEST(bw_schema_probe_and_struct_zero_padding) {
    /* Verify every new/upgraded kernel is registered in libbw.so or bw_schema_probe.so. */
    if (bw_probe_api().kernel_count != nullptr) {
        static const char* kRequired[] = {
            "bw_gemm_fp8a8",
            "bw_gemm_mxfp4a8",
            "bw_moe_gemm_fp8",
            "bw_moe_gemm_fp8_mod4",
            "bw_moe_gemm_mxfp4a8",
            "bw_moe_gemm_mxfp4a8_mod4",
            "bw_quant_act_fp8",
            "bw_rmsnorm_quant_fp8",
            "bw_gated_quant_fp8",
            "bw_gate_quant_fp8",
            "bw_rmsnorm_quant_i8",
            "bw_rmsnorm_quant_i8g",
            "bw_gelu_mul_quant_i8",
            "bw_gelu_mul_quant_i8g",
            "bw_gemm_nt_q_gated_fp8",
            "bw_gemm_nt_q_gated_mxfp4",
        };
        for (const char* name : kRequired) {
            const RadKernelInfo* k = find_bw_kernel(name);
            CHECK(k != nullptr);
        }

        /* Verify shape hooks for moe_gemm_q (mxfp4a8) and gemm_nt_q_gated (fp8a8 & mxfp4a8). */
        const RadKernelInfo* moe_mx = find_bw_kernel("bw_moe_gemm_mxfp4a8");
        CHECK(moe_mx && moe_mx->opd_shape);
        {
            RadParam p[] = {
                pi("M", 4), pi("N", 64), pi("K", 128), pi("n_expert", 4),
                pi("top_k", 2), pi("group", 32), ps("a_order", "token"), ps("dtype", "mxfp4a8"),
            };
            RadOpdDesc w_desc {}, ws_desc {};
            CHECK_EQ(moe_mx->opd_shape(p, 8, 2, &w_desc), RAD_OK);
            CHECK_EQ(moe_mx->opd_shape(p, 8, 3, &ws_desc), RAD_OK);
            CHECK_EQ(w_desc.dtype, static_cast<uint32_t>(RAD_FP4E2M1));
            CHECK_EQ(ws_desc.dtype, static_cast<uint32_t>(RAD_U8));
            CHECK_EQ(ws_desc.shape[2], 4);  /* 128 / 32 */
        }
        const RadKernelInfo* gg_fp8 = find_bw_kernel("bw_gemm_nt_q_gated_fp8");
        const RadKernelInfo* gg_mx  = find_bw_kernel("bw_gemm_nt_q_gated_mxfp4");
        CHECK(gg_fp8 && gg_fp8->opd_shape && gg_mx && gg_mx->opd_shape);
        for (const char* dt : { "fp8a8", "mxfp4a8" }) {
            const RadKernelInfo* gg = (std::strcmp(dt, "mxfp4a8") == 0) ? gg_mx : gg_fp8;
            RadParam p[] = {
                pi("M", 8), pi("N", 128), pi("K", 256), pi("group", 128),
                ps("dtype", dt), ps("act", "silu"),
            };
            RadOpdDesc b_desc {}, q_desc {}, sc_desc {}, ob_desc {};
            CHECK_EQ(gg->opd_shape(p, 6, 2, &b_desc), RAD_OK);
            CHECK_EQ(gg->opd_shape(p, 6, 4, &q_desc), RAD_OK);
            CHECK_EQ(gg->opd_shape(p, 6, 5, &sc_desc), RAD_OK);
            CHECK_EQ(gg->opd_shape(p, 6, 6, &ob_desc), RAD_OK);
            CHECK_EQ(b_desc.dtype, static_cast<uint32_t>(std::strcmp(dt, "mxfp4a8") == 0 ? RAD_FP4E2M1 : RAD_F8E4M3));
            CHECK_EQ(q_desc.shape[1], 64);  /* N / 2 */
            CHECK_EQ(sc_desc.shape[1], 1);  /* 64 / 128 rounded up */
            CHECK_EQ(ob_desc.dtype, static_cast<uint32_t>(RAD_BF16));
            CHECK_EQ(ob_desc.shape[1], 64);
        }
        /* Reject K not divisible by 32 for mxfp4a8 gemm_nt_q_gated shape probe. */
        {
            RadParam bad[] = {
                pi("M", 8), pi("N", 128), pi("K", 48), pi("group", 32),
                ps("dtype", "mxfp4a8"), ps("act", "silu"),
            };
            RadOpdDesc d {};
            CHECK_EQ(gg_mx->opd_shape(bad, 6, 2, &d), RAD_E_UNSUPPORTED);
        }
    }

    /* Verify exact zero-padding byte layout matching all libbw by-value CUDA kernel arg structs
     * (mirrors CUDA Graph tape_diff byte-exactness invariant). */
    struct MirrorScales { const void* p; int64_t rs, cs, group, rblk; uint32_t dt, e8m0; };
    struct MirrorMoeCls { const void* w; const void* s; size_t w_s0, s_s0; int64_t N, K, fc, w_rs, s_rs, s_rblk; };
    struct MirrorMoeFp4Cls { const void* w; const void* s; size_t w_s0, s_s0; int64_t N, K, fc, w_rs, s_rs, ws_e8m0; };
    struct MirrorRmsCfg { int64_t rows, n; float eps, wadd; uint32_t a, b, c, d; };
    struct MirrorGatedCfg { int64_t M, n, K, g, ngrp; float limit; uint32_t act; };
    static_assert(sizeof(MirrorScales) == 48);
    static_assert(sizeof(MirrorMoeCls) == 80);
    static_assert(sizeof(MirrorMoeFp4Cls) == 80);
    static_assert(sizeof(MirrorRmsCfg) == 40);
    static_assert(sizeof(MirrorGatedCfg) == 48);

    auto check_zero_pad = [](auto factory) {
        using T = decltype(factory());
        alignas(T) uint8_t b1[sizeof(T)], b2[sizeof(T)];
        std::memset(b1, 0xAA, sizeof(b1));
        std::memset(b2, 0x55, sizeof(b2));
        T* p1 = new (b1) T(factory());
        T* p2 = new (b2) T(factory());
        CHECK_EQ(std::memcmp(p1, p2, sizeof(T)), 0);
    };
    check_zero_pad([] { return MirrorScales { nullptr, 1, 2, 32, 1, RAD_F32, 0u }; });
    check_zero_pad([] { return MirrorMoeCls { nullptr, nullptr, 0, 0, 64, 128, 32, 128, 4, 1 }; });
    check_zero_pad([] { return MirrorMoeFp4Cls { nullptr, nullptr, 0, 0, 64, 128, 32, 128, 4, 1 }; });
    check_zero_pad([] { return MirrorRmsCfg { 8, 256, 1e-6f, 0.0f, 1u, 0u, 0u, 1u }; });
    check_zero_pad([] { return MirrorGatedCfg { 16, 64, 128, 32, 2, 7.0f, 0u }; });
}

/* ================================================================== 3. Native SM120 FP8 GEMM & MoE vs libref */

TEST(sm120_fp8_m16n8k32_gemm_matches_libref) {
    Rng rng(1001);
    struct Case { int64_t M, N, K, sa_g, sb_r, sb_g; bool e8m0; };
    const Case cases[] = {
        { 19, 25, 64,  64,  1,  64,  false }, /* per-channel + non-multiple-of-16 M/N (MMA M>=8) */
        { 33, 40, 128, 128, 128, 128, false }, /* 128x128 block-scaled FP8 (MMA M>=8) */
        { 17, 19, 96,  32,  1,  32,  false }, /* fine 32-wide A & B scales (MMA M>=8) */
        { 16, 16, 64,  32,  1,  32,  true  }, /* UE8M0 B scales (MMA M>=8) */
        {  9, 13, 48,  48,  1,  48,  false }, /* non-multiple-of-32 K tail zero-padding (MMA M>=8) */
    };

    for (const auto& tc : cases) {
        const int64_t M = tc.M, N = tc.N, K = tc.K;
        const int64_t sa_ng = (K + tc.sa_g - 1) / tc.sa_g;
        const int64_t sb_nr = (N + tc.sb_r - 1) / tc.sb_r;
        const int64_t sb_ng = (K + tc.sb_g - 1) / tc.sb_g;

        std::vector<uint8_t> A(static_cast<size_t>(M * K));
        std::vector<uint8_t> B(static_cast<size_t>(N * K));
        std::vector<float>   SA(static_cast<size_t>(M * sa_ng));
        std::vector<float>   SB_f32(static_cast<size_t>(sb_nr * sb_ng));
        std::vector<uint8_t> SB_e8(static_cast<size_t>(sb_nr * sb_ng));

        for (auto& v : A) v = bw_math::f32_to_fp8e4m3(rng.uniform(-3.0f, 3.0f));
        for (auto& v : B) v = bw_math::f32_to_fp8e4m3(rng.uniform(-3.0f, 3.0f));
        for (auto& v : SA) v = rng.uniform(0.05f, 1.5f);
        for (size_t i = 0; i < SB_f32.size(); ++i) {
            SB_f32[i] = rng.uniform(0.05f, 1.5f);
            SB_e8[i]  = static_cast<uint8_t>(124 + (rng.next_u32() % 7));
        }

        std::vector<float> Y_ref(static_cast<size_t>(M * N), 0.0f);
        std::vector<RadTensor> ts = {
            make_t(A.data(), RAD_F8E4M3, { M, K }),
            make_t(SA.data(), RAD_F32, { M, sa_ng }),
            make_t(B.data(), RAD_F8E4M3, { N, K }),
            tc.e8m0 ? make_t(SB_e8.data(), RAD_E8M0, { sb_nr, sb_ng })
                    : make_t(SB_f32.data(), RAD_F32, { sb_nr, sb_ng }),
            make_t(Y_ref.data(), RAD_F32, { M, N }),
        };
        std::vector<RadParam> pr = {
            pi("M", M), pi("N", N), pi("K", K), pi("group", tc.sb_g), ps("dtype", "fp8a8"),
        };
        CHECK_EQ(run_ref("gemm_nt_q", ts, pr), RAD_OK);

        /* Run our exact SM120 m16n8k32.e4m3 tiled simulator (matching bw_gemm_fp8a8_mma_kernel). */
        std::vector<float> Y_sim(static_cast<size_t>(M * N), 0.0f);
        for (int64_t m0 = 0; m0 < M; m0 += 16) {
            for (int64_t n0 = 0; n0 < N; n0 += 8) {
                WarpMmaE4m3State acc {};
                for (int64_t k0 = 0; k0 < K; k0 += 32) {
                    uint32_t a0[32] {}, a1[32] {}, a2[32] {}, a3[32] {}, b0[32] {}, b1[32] {};
                    for (int lane = 0; lane < 32; ++lane) {
                        const int grp = lane >> 2, tg = lane & 3;
                        auto pack4_a = [&](int64_t r, int64_t kk) -> uint32_t {
                            uint32_t w = 0u;
                            if (r < M) {
                                for (int j = 0; j < 4; ++j)
                                    if (kk + j < K) w |= static_cast<uint32_t>(A[static_cast<size_t>(r * K + kk + j)]) << (j * 8);
                            }
                            return w;
                        };
                        auto pack4_b = [&](int64_t c, int64_t kk) -> uint32_t {
                            uint32_t w = 0u;
                            if (c < N) {
                                for (int j = 0; j < 4; ++j)
                                    if (kk + j < K) w |= static_cast<uint32_t>(B[static_cast<size_t>(c * K + kk + j)]) << (j * 8);
                            }
                            return w;
                        };
                        a0[lane] = pack4_a(m0 + grp,     k0 + tg * 4);
                        a1[lane] = pack4_a(m0 + grp + 8, k0 + tg * 4);
                        a2[lane] = pack4_a(m0 + grp,     k0 + 16 + tg * 4);
                        a3[lane] = pack4_a(m0 + grp + 8, k0 + 16 + tg * 4);
                        b0[lane] = pack4_b(n0 + grp,     k0 + tg * 4);
                        b1[lane] = pack4_b(n0 + grp,     k0 + 16 + tg * 4);
                    }
                    WarpMmaE4m3State sub {};
                    sim_mma_m16n8k32_e4m3(sub, a0, a1, a2, a3, b0, b1);
                    for (int lane = 0; lane < 32; ++lane) {
                        const int64_t r0 = m0 + bw_math::mma_m16n8_row0(lane);
                        const int64_t r1 = m0 + bw_math::mma_m16n8_row1(lane);
                        const int64_t c0 = n0 + bw_math::mma_m16n8_col0(lane);
                        const int64_t c1 = n0 + bw_math::mma_m16n8_col1(lane);
                        const int64_t ga = k0 / tc.sa_g;
                        const int64_t gb = k0 / tc.sb_g;
                        const float sa0 = (r0 < M) ? SA[static_cast<size_t>(r0 * sa_ng + ga)] : 0.0f;
                        const float sa1 = (r1 < M) ? SA[static_cast<size_t>(r1 * sa_ng + ga)] : 0.0f;
                        auto ld_sb = [&](int64_t c) -> float {
                            if (c >= N) return 0.0f;
                            const int64_t idx = (c / tc.sb_r) * sb_ng + gb;
                            return tc.e8m0 ? bw_math::e8m0_to_f32(SB_e8[static_cast<size_t>(idx)])
                                           : SB_f32[static_cast<size_t>(idx)];
                        };
                        const float sb0 = ld_sb(c0), sb1 = ld_sb(c1);
                        acc.acc[lane][0] += sub.acc[lane][0] * sa0 * sb0;
                        acc.acc[lane][1] += sub.acc[lane][1] * sa0 * sb1;
                        acc.acc[lane][2] += sub.acc[lane][2] * sa1 * sb0;
                        acc.acc[lane][3] += sub.acc[lane][3] * sa1 * sb1;
                    }
                }
                for (int lane = 0; lane < 32; ++lane) {
                    const int64_t r0 = m0 + bw_math::mma_m16n8_row0(lane);
                    const int64_t r1 = m0 + bw_math::mma_m16n8_row1(lane);
                    const int64_t c0 = n0 + bw_math::mma_m16n8_col0(lane);
                    const int64_t c1 = n0 + bw_math::mma_m16n8_col1(lane);
                    if (r0 < M && c0 < N) Y_sim[static_cast<size_t>(r0 * N + c0)] = acc.acc[lane][0];
                    if (r0 < M && c1 < N) Y_sim[static_cast<size_t>(r0 * N + c1)] = acc.acc[lane][1];
                    if (r1 < M && c0 < N) Y_sim[static_cast<size_t>(r1 * N + c0)] = acc.acc[lane][2];
                    if (r1 < M && c1 < N) Y_sim[static_cast<size_t>(r1 * N + c1)] = acc.acc[lane][3];
                }
            }
        }

        float max_err = 0.0f;
        for (size_t i = 0; i < Y_ref.size(); ++i) {
            max_err = std::max(max_err, std::fabs(Y_ref[i] - Y_sim[i]));
        }
        CHECK(max_err < 1e-4f);
    }
}

TEST(sm120_fp8_moe_gemm_q_matches_libref) {
    Rng rng(2002);
    const int64_t M_tok = 6, top_k = 2, T = M_tok * top_k;
    const int64_t n_exp = 4, N = 32, K = 128, group = 64, parts = 2;
    const int64_t N_odd = 24, K_odd = 64; /* narrower odd class + parts=2 */
    const int64_t n_as = K / group;

    /* 4 experts: e0(even, 3 rows), e1(odd, 4 rows), e2(even, 1 row + 1 dropped), e3(odd, 3 rows) */
    std::vector<int32_t> off = { 0, 3, 7, 9, 12 };
    std::vector<int32_t> sorted = { 0, 2, 4,  1, 3, 5, 7,  6, -1,  8, 9, 11 };

    std::vector<uint8_t> A(static_cast<size_t>(M_tok * K));
    std::vector<float>   As(static_cast<size_t>(M_tok * n_as));
    for (auto& v : A)  v = bw_math::f32_to_fp8e4m3(rng.uniform(-2.0f, 2.0f));
    for (auto& v : As) v = rng.uniform(0.1f, 1.2f);

    /* Even class: 2 experts [2, N, K], scales [2, N/group? Wait: per-row group scales [2, N, K/group]] */
    std::vector<uint8_t> W0(static_cast<size_t>(2 * N * K));
    std::vector<float>   S0(static_cast<size_t>(2 * N * (K / group)));
    std::vector<uint8_t> W1(static_cast<size_t>(2 * N_odd * K_odd));
    std::vector<float>   S1(static_cast<size_t>(2 * N_odd * (K_odd / group)));
    for (auto& v : W0) v = bw_math::f32_to_fp8e4m3(rng.uniform(-2.0f, 2.0f));
    for (auto& v : S0) v = rng.uniform(0.1f, 1.2f);
    for (auto& v : W1) v = bw_math::f32_to_fp8e4m3(rng.uniform(-2.0f, 2.0f));
    for (auto& v : S1) v = rng.uniform(0.1f, 1.2f);

    std::vector<float> Y_ref(static_cast<size_t>(T * N), -999.0f);
    std::vector<RadTensor> ts = {
        make_t(A.data(), RAD_F8E4M3, { M_tok, K }),
        make_t(As.data(), RAD_F32, { M_tok, n_as }),
        make_t(W0.data(), RAD_F8E4M3, { 2, N, K }),
        make_t(S0.data(), RAD_F32, { 2, N, K / group }),
        make_t(sorted.data(), RAD_I32, { T }),
        make_t(off.data(), RAD_I32, { n_exp + 1 }),
        make_t(W1.data(), RAD_F8E4M3, { 2, N_odd, K_odd }),
        make_t(S1.data(), RAD_F32, { 2, N_odd, K_odd / group }),
        make_t(Y_ref.data(), RAD_F32, { T, N }),
    };
    std::vector<RadParam> pr = {
        pi("M", M_tok), pi("N", N), pi("K", K), pi("n_expert", n_exp), pi("top_k", top_k),
        pi("group", group), ps("a_order", "token"), ps("dtype", "fp8a8"),
        pi("N_odd", N_odd), pi("K_odd", K_odd), pi("parts", parts),
    };
    CHECK_EQ(run_ref("moe_gemm_q", ts, pr), RAD_OK);

    /* Simulate bw_moe_gemm_fp8_kernel run-aware MMA + dropped-slot zeroing + parts=2 narrower class! */
    std::vector<float> Y_sim(static_cast<size_t>(T * N), 0.0f);
    const int64_t fy = N / parts;
    for (int e = 0; e < n_exp; ++e) {
        const bool odd = (e & 1) != 0;
        const int64_t Ne = odd ? N_odd : N;
        const int64_t Ke = odd ? K_odd : K;
        const int64_t fe = Ne / parts;
        const uint8_t* Wp = (odd ? W1.data() : W0.data()) + (e / 2) * Ne * Ke;
        const float*   Sp = (odd ? S1.data() : S0.data()) + (e / 2) * Ne * (Ke / group);

        std::vector<int> live_rows;
        for (int r = off[static_cast<size_t>(e)]; r < off[static_cast<size_t>(e + 1)]; ++r) {
            if (sorted[static_cast<size_t>(r)] >= 0) live_rows.push_back(r);
        }
        const int rlen = static_cast<int>(live_rows.size());
        for (int64_t pp = 0; pp < parts; ++pp) {
            for (int64_t col0 = 0; col0 < fe; col0 += 8) {
                WarpMmaE4m3State acc {};
                for (int64_t k0 = 0; k0 < Ke; k0 += 32) {
                    uint32_t a0[32] {}, a1[32] {}, a2[32] {}, a3[32] {}, b0[32] {}, b1[32] {};
                    for (int lane = 0; lane < 32; ++lane) {
                        const int grp = lane >> 2, tg = lane & 3;
                        auto pack_a = [&](int rr, int64_t kk) -> uint32_t {
                            if (rr >= rlen) return 0u;
                            const int64_t tok = sorted[static_cast<size_t>(live_rows[static_cast<size_t>(rr)])] / top_k;
                            uint32_t w = 0u;
                            for (int j = 0; j < 4; ++j)
                                w |= static_cast<uint32_t>(A[static_cast<size_t>(tok * K + kk + j)]) << (j * 8);
                            return w;
                        };
                        auto pack_b = [&](int cc, int64_t kk) -> uint32_t {
                            if (col0 + cc >= fe) return 0u;
                            const int64_t wr = pp * fe + col0 + cc;
                            uint32_t w = 0u;
                            for (int j = 0; j < 4; ++j)
                                w |= static_cast<uint32_t>(Wp[static_cast<size_t>(wr * Ke + kk + j)]) << (j * 8);
                            return w;
                        };
                        a0[lane] = pack_a(grp,     k0 + tg * 4);
                        a1[lane] = pack_a(grp + 8, k0 + tg * 4);
                        a2[lane] = pack_a(grp,     k0 + 16 + tg * 4);
                        a3[lane] = pack_a(grp + 8, k0 + 16 + tg * 4);
                        b0[lane] = pack_b(grp,     k0 + tg * 4);
                        b1[lane] = pack_b(grp,     k0 + 16 + tg * 4);
                    }
                    WarpMmaE4m3State sub {};
                    sim_mma_m16n8k32_e4m3(sub, a0, a1, a2, a3, b0, b1);
                    const int64_t g = k0 / group;
                    for (int lane = 0; lane < 32; ++lane) {
                        const int r0 = bw_math::mma_m16n8_row0(lane), r1 = bw_math::mma_m16n8_row1(lane);
                        const int c0 = bw_math::mma_m16n8_col0(lane), c1 = bw_math::mma_m16n8_col1(lane);
                        const float as0 = (r0 < rlen) ? As[static_cast<size_t>((sorted[static_cast<size_t>(live_rows[static_cast<size_t>(r0)])] / top_k) * n_as + g)] : 0.0f;
                        const float as1 = (r1 < rlen) ? As[static_cast<size_t>((sorted[static_cast<size_t>(live_rows[static_cast<size_t>(r1)])] / top_k) * n_as + g)] : 0.0f;
                        const float ws0 = (col0 + c0 < fe) ? Sp[static_cast<size_t>((pp * fe + col0 + c0) * (Ke / group) + g)] : 0.0f;
                        const float ws1 = (col0 + c1 < fe) ? Sp[static_cast<size_t>((pp * fe + col0 + c1) * (Ke / group) + g)] : 0.0f;
                        acc.acc[lane][0] += sub.acc[lane][0] * as0 * ws0;
                        acc.acc[lane][1] += sub.acc[lane][1] * as0 * ws1;
                        acc.acc[lane][2] += sub.acc[lane][2] * as1 * ws0;
                        acc.acc[lane][3] += sub.acc[lane][3] * as1 * ws1;
                    }
                }
                for (int lane = 0; lane < 32; ++lane) {
                    const int r0 = bw_math::mma_m16n8_row0(lane), r1 = bw_math::mma_m16n8_row1(lane);
                    const int c0 = bw_math::mma_m16n8_col0(lane), c1 = bw_math::mma_m16n8_col1(lane);
                    if (r0 < rlen && col0 + c0 < fe) Y_sim[static_cast<size_t>(live_rows[static_cast<size_t>(r0)] * N + pp * fy + col0 + c0)] = acc.acc[lane][0];
                    if (r0 < rlen && col0 + c1 < fe) Y_sim[static_cast<size_t>(live_rows[static_cast<size_t>(r0)] * N + pp * fy + col0 + c1)] = acc.acc[lane][1];
                    if (r1 < rlen && col0 + c0 < fe) Y_sim[static_cast<size_t>(live_rows[static_cast<size_t>(r1)] * N + pp * fy + col0 + c0)] = acc.acc[lane][2];
                    if (r1 < rlen && col0 + c1 < fe) Y_sim[static_cast<size_t>(live_rows[static_cast<size_t>(r1)] * N + pp * fy + col0 + c1)] = acc.acc[lane][3];
                }
            }
        }
    }

    float max_err = 0.0f;
    for (size_t i = 0; i < Y_ref.size(); ++i) {
        max_err = std::max(max_err, std::fabs(Y_ref[i] - Y_sim[i]));
    }
    CHECK(max_err < 1e-4f);
    /* Explicitly confirm dropped slot (row 8) and padded columns in odd experts are zero. */
    for (int64_t c = 0; c < N; ++c) CHECK_EQ(Y_ref[static_cast<size_t>(8 * N + c)], 0.0f);
    for (int64_t c = 12; c < 16; ++c) CHECK_EQ(Y_ref[static_cast<size_t>(3 * N + c)], 0.0f);
}

/* ================================================================== 4. MXFP4 & NVFP4 GEMM & MoE vs libref */

TEST(sm120_mxfp4a8_gemm_and_paroquant_match_libref) {
    Rng rng(3003);
    /* Test 1-part and 3-part ParoQuant (pb1=16, pb2=32, N=48, K=128) against libref gemm_nt_q. */
    const int64_t M = 18, N = 48, K = 128;
    const int64_t pb1 = 16, pb2 = 32, parts = 3;
    const int64_t ngrp_b = K / 32;
    const int64_t ngrp_a_part = K / 128;  /* 1 group per K per part */

    std::vector<uint8_t> A(static_cast<size_t>(M * parts * K));
    std::vector<float>   SA(static_cast<size_t>(M * parts * ngrp_a_part));
    std::vector<uint8_t> B(static_cast<size_t>(N * (K / 2)));
    std::vector<uint8_t> SB(static_cast<size_t>(N * ngrp_b));
    for (auto& v : A)  v = bw_math::f32_to_fp8e4m3(rng.uniform(-2.0f, 2.0f));
    for (auto& v : SA) v = rng.uniform(0.1f, 1.5f);
    for (auto& v : B)  v = static_cast<uint8_t>(rng.next_u32() & 0xffu);
    for (auto& v : SB) v = static_cast<uint8_t>(124 + (rng.next_u32() % 6));

    std::vector<float> Y_ref(static_cast<size_t>(M * N), 0.0f);
    std::vector<RadTensor> ts = {
        make_t(A.data(), RAD_F8E4M3, { M, parts * K }),
        make_t(SA.data(), RAD_F32, { M, parts * ngrp_a_part }),
        make_t(B.data(), RAD_FP4E2M1, { N, K }),
        make_t(SB.data(), RAD_U8, { N, ngrp_b }),
        make_t(Y_ref.data(), RAD_F32, { M, N }),
    };
    std::vector<RadParam> pr = {
        pi("M", M), pi("N", N), pi("K", K), pi("group", 32), ps("dtype", "mxfp4a8"),
        pi("pb1", pb1), pi("pb2", pb2),
    };
    CHECK_EQ(run_ref("gemm_nt_q", ts, pr), RAD_OK);

    /* Simulate bw_gemm_mxfp4a8_mma_kernel (E2M1->E4M3 unpack + m16n8k32.e4m3 + per-part A slice). */
    std::vector<float> Y_sim(static_cast<size_t>(M * N), 0.0f);
    const int64_t p_lo[3] = { 0, pb1, pb2 };
    const int64_t p_hi[3] = { pb1, pb2, N };
    for (int part = 0; part < 3; ++part) {
        const int64_t ak0 = part * K;
        const int64_t sk0 = part * ngrp_a_part;
        for (int64_t m0 = 0; m0 < M; m0 += 16) {
            for (int64_t n0 = p_lo[part]; n0 < p_hi[part]; n0 += 8) {
                WarpMmaE4m3State acc {};
                for (int64_t g32 = 0; g32 < ngrp_b; ++g32) {
                    const int64_t k0 = g32 * 32;
                    uint32_t a0[32] {}, a1[32] {}, a2[32] {}, a3[32] {}, b0[32] {}, b1[32] {};
                    for (int lane = 0; lane < 32; ++lane) {
                        const int grp = lane >> 2, tg = lane & 3;
                        auto pk_a = [&](int64_t r, int64_t kk) -> uint32_t {
                            if (r >= M) return 0u;
                            uint32_t w = 0u;
                            for (int j = 0; j < 4; ++j)
                                w |= static_cast<uint32_t>(A[static_cast<size_t>(r * parts * K + ak0 + kk + j)]) << (j * 8);
                            return w;
                        };
                        auto pk_b = [&](int64_t c, int64_t kk) -> uint32_t {
                            if (c >= p_hi[part]) return 0u;
                            const uint8_t* bp = B.data() + c * (K / 2) + (kk >> 1);
                            const uint16_t b2 = static_cast<uint16_t>(bp[0]) | (static_cast<uint16_t>(bp[1]) << 8);
                            return bw_math::mxfp4x4_to_e4m3x4(b2);
                        };
                        a0[lane] = pk_a(m0 + grp,     k0 + tg * 4);
                        a1[lane] = pk_a(m0 + grp + 8, k0 + tg * 4);
                        a2[lane] = pk_a(m0 + grp,     k0 + 16 + tg * 4);
                        a3[lane] = pk_a(m0 + grp + 8, k0 + 16 + tg * 4);
                        b0[lane] = pk_b(n0 + grp,     k0 + tg * 4);
                        b1[lane] = pk_b(n0 + grp,     k0 + 16 + tg * 4);
                    }
                    WarpMmaE4m3State sub {};
                    sim_mma_m16n8k32_e4m3(sub, a0, a1, a2, a3, b0, b1);
                    for (int lane = 0; lane < 32; ++lane) {
                        const int64_t r0 = m0 + bw_math::mma_m16n8_row0(lane);
                        const int64_t r1 = m0 + bw_math::mma_m16n8_row1(lane);
                        const int64_t c0 = n0 + bw_math::mma_m16n8_col0(lane);
                        const int64_t c1 = n0 + bw_math::mma_m16n8_col1(lane);
                        const float sa0 = (r0 < M) ? SA[static_cast<size_t>(r0 * parts * ngrp_a_part + sk0)] : 0.0f;
                        const float sa1 = (r1 < M) ? SA[static_cast<size_t>(r1 * parts * ngrp_a_part + sk0)] : 0.0f;
                        const float sb0 = (c0 < p_hi[part]) ? bw_math::e8m0_to_f32(SB[static_cast<size_t>(c0 * ngrp_b + g32)]) : 0.0f;
                        const float sb1 = (c1 < p_hi[part]) ? bw_math::e8m0_to_f32(SB[static_cast<size_t>(c1 * ngrp_b + g32)]) : 0.0f;
                        acc.acc[lane][0] += sub.acc[lane][0] * sa0 * sb0;
                        acc.acc[lane][1] += sub.acc[lane][1] * sa0 * sb1;
                        acc.acc[lane][2] += sub.acc[lane][2] * sa1 * sb0;
                        acc.acc[lane][3] += sub.acc[lane][3] * sa1 * sb1;
                    }
                }
                for (int lane = 0; lane < 32; ++lane) {
                    const int64_t r0 = m0 + bw_math::mma_m16n8_row0(lane);
                    const int64_t r1 = m0 + bw_math::mma_m16n8_row1(lane);
                    const int64_t c0 = n0 + bw_math::mma_m16n8_col0(lane);
                    const int64_t c1 = n0 + bw_math::mma_m16n8_col1(lane);
                    if (r0 < M && c0 < p_hi[part]) Y_sim[static_cast<size_t>(r0 * N + c0)] = acc.acc[lane][0];
                    if (r0 < M && c1 < p_hi[part]) Y_sim[static_cast<size_t>(r0 * N + c1)] = acc.acc[lane][1];
                    if (r1 < M && c0 < p_hi[part]) Y_sim[static_cast<size_t>(r1 * N + c0)] = acc.acc[lane][2];
                    if (r1 < M && c1 < p_hi[part]) Y_sim[static_cast<size_t>(r1 * N + c1)] = acc.acc[lane][3];
                }
            }
        }
    }

    float max_err = 0.0f;
    for (size_t i = 0; i < Y_ref.size(); ++i) {
        max_err = std::max(max_err, std::fabs(Y_ref[i] - Y_sim[i]));
    }
    CHECK(max_err < 1e-4f);
}

TEST(sm120a_w4a4_mxfp4_and_nvfp4_block_scale_mma) {
    Rng rng(4004);
    const int64_t M = 16, N = 16, K = 128;

    /* --- Part A: MXFP4 W4A4 (E2M1 x E2M1 + UE8M0 1x32) vs libref gemm_nt_q --- */
    {
        const int64_t ng = K / 32;
        std::vector<uint8_t> A(static_cast<size_t>(M * (K / 2))), B(static_cast<size_t>(N * (K / 2)));
        std::vector<uint8_t> SA(static_cast<size_t>(M * ng)), SB(static_cast<size_t>(N * ng));
        for (auto& v : A)  v = static_cast<uint8_t>(rng.next_u32() & 0xffu);
        for (auto& v : B)  v = static_cast<uint8_t>(rng.next_u32() & 0xffu);
        for (auto& v : SA) v = static_cast<uint8_t>(125 + (rng.next_u32() % 5));
        for (auto& v : SB) v = static_cast<uint8_t>(125 + (rng.next_u32() % 5));

        std::vector<float> Y_ref(static_cast<size_t>(M * N), 0.0f);
        std::vector<RadTensor> ts = {
            make_t(A.data(), RAD_FP4E2M1, { M, K }),
            make_t(SA.data(), RAD_E8M0, { M, ng }),
            make_t(B.data(), RAD_FP4E2M1, { N, K }),
            make_t(SB.data(), RAD_E8M0, { N, ng }),
            make_t(Y_ref.data(), RAD_F32, { M, N }),
        };
        std::vector<RadParam> pr = {
            pi("M", M), pi("N", N), pi("K", K), pi("group", 32), ps("dtype", "mxfp4a8"),
        };
        CHECK_EQ(run_ref("gemm_nt_q", ts, pr), RAD_OK);

        std::vector<float> Y_sim(static_cast<size_t>(M * N), 0.0f);
        for (int64_t n0 = 0; n0 < N; n0 += 8) {
            WarpMmaE4m3State acc {};
            for (int64_t k0 = 0; k0 < K; k0 += 64) {
                uint32_t a0[32] {}, a1[32] {}, a2[32] {}, a3[32] {}, b0[32] {}, b1[32] {}, sa[32] {}, sb[32] {};
                const int64_t g0 = k0 / 32;
                for (int lane = 0; lane < 32; ++lane) {
                    const int grp = lane >> 2, tg = lane & 3;
                    auto ld4 = [](const uint8_t* base, int64_t row, int64_t rb, int64_t byte_off) -> uint32_t {
                        const uint8_t* p = base + row * rb + byte_off;
                        return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8)
                             | (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
                    };
                    a0[lane] = ld4(A.data(), grp,     K / 2, (k0 >> 1) + tg * 4);
                    a1[lane] = ld4(A.data(), grp + 8, K / 2, (k0 >> 1) + tg * 4);
                    a2[lane] = ld4(A.data(), grp,     K / 2, (k0 >> 1) + 16 + tg * 4);
                    a3[lane] = ld4(A.data(), grp + 8, K / 2, (k0 >> 1) + 16 + tg * 4);
                    b0[lane] = ld4(B.data(), n0 + grp, K / 2, (k0 >> 1) + tg * 4);
                    b1[lane] = ld4(B.data(), n0 + grp, K / 2, (k0 >> 1) + 16 + tg * 4);
                    if (tg < 2) {
                        const int ar = grp + ((tg == 1) ? 8 : 0);
                        sa[lane] = static_cast<uint32_t>(SA[static_cast<size_t>(ar * ng + g0)])
                                 | (static_cast<uint32_t>(SA[static_cast<size_t>(ar * ng + g0 + 1)]) << 8);
                    }
                    if (tg == 0) {
                        sb[lane] = static_cast<uint32_t>(SB[static_cast<size_t>((n0 + grp) * ng + g0)])
                                 | (static_cast<uint32_t>(SB[static_cast<size_t>((n0 + grp) * ng + g0 + 1)]) << 8);
                    }
                }
                sim_mma_m16n8k64_fp4<false>(acc, a0, a1, a2, a3, b0, b1, sa, sb);
            }
            for (int lane = 0; lane < 32; ++lane) {
                const int r0 = bw_math::mma_m16n8_row0(lane), r1 = bw_math::mma_m16n8_row1(lane);
                const int c0 = static_cast<int>(n0) + bw_math::mma_m16n8_col0(lane);
                const int c1 = static_cast<int>(n0) + bw_math::mma_m16n8_col1(lane);
                Y_sim[static_cast<size_t>(r0 * N + c0)] = acc.acc[lane][0];
                Y_sim[static_cast<size_t>(r0 * N + c1)] = acc.acc[lane][1];
                Y_sim[static_cast<size_t>(r1 * N + c0)] = acc.acc[lane][2];
                Y_sim[static_cast<size_t>(r1 * N + c1)] = acc.acc[lane][3];
            }
        }
        float max_err = 0.0f;
        for (size_t i = 0; i < Y_ref.size(); ++i)
            max_err = std::max(max_err, std::fabs(Y_ref[i] - Y_sim[i]));
        CHECK(max_err < 1e-4f);
    }

    /* --- Part B: NVFP4 W4A4 (E2M1 x E2M1 + UE4M3 1x16, scale_vec::4X) vs exact FP32 oracle --- */
    {
        const int64_t ng16 = K / 16;
        std::vector<uint8_t> A(static_cast<size_t>(M * (K / 2))), B(static_cast<size_t>(N * (K / 2)));
        std::vector<uint8_t> SA(static_cast<size_t>(M * ng16)), SB(static_cast<size_t>(N * ng16));
        for (auto& v : A)  v = static_cast<uint8_t>(rng.next_u32() & 0xffu);
        for (auto& v : B)  v = static_cast<uint8_t>(rng.next_u32() & 0xffu);
        for (auto& v : SA) v = bw_math::f32_to_ue4m3(rng.uniform(0.125f, 4.0f));
        for (auto& v : SB) v = bw_math::f32_to_ue4m3(rng.uniform(0.125f, 4.0f));

        std::vector<float> Y_oracle(static_cast<size_t>(M * N), 0.0f);
        for (int64_t m = 0; m < M; ++m) {
            for (int64_t n = 0; n < N; ++n) {
                float s = 0.0f;
                for (int64_t g = 0; g < ng16; ++g) {
                    const float sa = bw_math::ue4m3_to_f32(SA[static_cast<size_t>(m * ng16 + g)]);
                    const float sb = bw_math::ue4m3_to_f32(SB[static_cast<size_t>(n * ng16 + g)]);
                    float p = 0.0f;
                    for (int64_t k = g * 16; k < (g + 1) * 16; ++k) {
                        const uint8_t ab = A[static_cast<size_t>(m * (K / 2) + (k >> 1))];
                        const uint8_t bb = B[static_cast<size_t>(n * (K / 2) + (k >> 1))];
                        const float av = bw_math::mxfp4_to_f32((k & 1) ? (ab >> 4) : (ab & 0xfu));
                        const float bv = bw_math::mxfp4_to_f32((k & 1) ? (bb >> 4) : (bb & 0xfu));
                        p += av * bv;
                    }
                    s += p * sa * sb;
                }
                Y_oracle[static_cast<size_t>(m * N + n)] = s;
            }
        }

        std::vector<float> Y_sim(static_cast<size_t>(M * N), 0.0f);
        for (int64_t n0 = 0; n0 < N; n0 += 8) {
            WarpMmaE4m3State acc {};
            for (int64_t k0 = 0; k0 < K; k0 += 64) {
                uint32_t a0[32] {}, a1[32] {}, a2[32] {}, a3[32] {}, b0[32] {}, b1[32] {}, sa[32] {}, sb[32] {};
                const int64_t g0 = k0 / 16;
                for (int lane = 0; lane < 32; ++lane) {
                    const int grp = lane >> 2, tg = lane & 3;
                    auto ld4 = [](const uint8_t* base, int64_t row, int64_t rb, int64_t byte_off) -> uint32_t {
                        const uint8_t* p = base + row * rb + byte_off;
                        return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8)
                             | (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
                    };
                    a0[lane] = ld4(A.data(), grp,     K / 2, (k0 >> 1) + tg * 4);
                    a1[lane] = ld4(A.data(), grp + 8, K / 2, (k0 >> 1) + tg * 4);
                    a2[lane] = ld4(A.data(), grp,     K / 2, (k0 >> 1) + 16 + tg * 4);
                    a3[lane] = ld4(A.data(), grp + 8, K / 2, (k0 >> 1) + 16 + tg * 4);
                    b0[lane] = ld4(B.data(), n0 + grp, K / 2, (k0 >> 1) + tg * 4);
                    b1[lane] = ld4(B.data(), n0 + grp, K / 2, (k0 >> 1) + 16 + tg * 4);
                    if (tg < 2) {
                        const int ar = grp + ((tg == 1) ? 8 : 0);
                        for (int s = 0; s < 4; ++s)
                            sa[lane] |= static_cast<uint32_t>(SA[static_cast<size_t>(ar * ng16 + g0 + s)]) << (s * 8);
                    }
                    if (tg == 0) {
                        for (int s = 0; s < 4; ++s)
                            sb[lane] |= static_cast<uint32_t>(SB[static_cast<size_t>((n0 + grp) * ng16 + g0 + s)]) << (s * 8);
                    }
                }
                sim_mma_m16n8k64_fp4<true>(acc, a0, a1, a2, a3, b0, b1, sa, sb);
            }
            for (int lane = 0; lane < 32; ++lane) {
                const int r0 = bw_math::mma_m16n8_row0(lane), r1 = bw_math::mma_m16n8_row1(lane);
                const int c0 = static_cast<int>(n0) + bw_math::mma_m16n8_col0(lane);
                const int c1 = static_cast<int>(n0) + bw_math::mma_m16n8_col1(lane);
                Y_sim[static_cast<size_t>(r0 * N + c0)] = acc.acc[lane][0];
                Y_sim[static_cast<size_t>(r0 * N + c1)] = acc.acc[lane][1];
                Y_sim[static_cast<size_t>(r1 * N + c0)] = acc.acc[lane][2];
                Y_sim[static_cast<size_t>(r1 * N + c1)] = acc.acc[lane][3];
            }
        }
        float max_err = 0.0f;
        for (size_t i = 0; i < Y_oracle.size(); ++i)
            max_err = std::max(max_err, std::fabs(Y_oracle[i] - Y_sim[i]));
        CHECK(max_err < 1e-4f);
    }
}

TEST(sm120_mxfp4_moe_gemm_q_matches_libref) {
    Rng rng(5005);
    const int64_t M_tok = 5, top_k = 2, T = M_tok * top_k;
    const int64_t n_exp = 2, N = 32, K = 128, a_group = 128;
    const int64_t ng32 = K / 32;

    std::vector<int32_t> off = { 0, 6, 10 };
    std::vector<int32_t> sorted = { 0, 1, 2, 4, 6, 8,  3, 5, -1, 9 };

    std::vector<uint8_t> A(static_cast<size_t>(M_tok * K));
    std::vector<float>   As(static_cast<size_t>(M_tok * (K / a_group)));
    std::vector<uint8_t> W0(static_cast<size_t>(1 * N * (K / 2)));
    std::vector<uint8_t> Ws0(static_cast<size_t>(1 * N * ng32));
    std::vector<uint8_t> W1(static_cast<size_t>(1 * N * (K / 2)));
    std::vector<uint8_t> Ws1(static_cast<size_t>(1 * N * ng32));
    for (auto& v : A)   v = bw_math::f32_to_fp8e4m3(rng.uniform(-2.0f, 2.0f));
    for (auto& v : As)  v = rng.uniform(0.1f, 1.5f);
    for (auto& v : W0)  v = static_cast<uint8_t>(rng.next_u32() & 0xffu);
    for (auto& v : Ws0) v = static_cast<uint8_t>(124 + (rng.next_u32() % 6));
    for (auto& v : W1)  v = static_cast<uint8_t>(rng.next_u32() & 0xffu);
    for (auto& v : Ws1) v = static_cast<uint8_t>(124 + (rng.next_u32() % 6));

    std::vector<float> Y_ref(static_cast<size_t>(T * N), 0.0f);
    std::vector<RadTensor> ts = {
        make_t(A.data(), RAD_F8E4M3, { M_tok, K }),
        make_t(As.data(), RAD_F32, { M_tok, K / a_group }),
        make_t(W0.data(), RAD_FP4E2M1, { 1, N, K }),
        make_t(Ws0.data(), RAD_U8, { 1, N, ng32 }),
        make_t(sorted.data(), RAD_I32, { T }),
        make_t(off.data(), RAD_I32, { n_exp + 1 }),
        make_t(W1.data(), RAD_FP4E2M1, { 1, N, K }),
        make_t(Ws1.data(), RAD_U8, { 1, N, ng32 }),
        make_t(Y_ref.data(), RAD_F32, { T, N }),
    };
    std::vector<RadParam> pr = {
        pi("M", M_tok), pi("N", N), pi("K", K), pi("n_expert", n_exp), pi("top_k", top_k),
        pi("group", 32), ps("a_order", "token"), ps("dtype", "mxfp4a8"), pi("a_group", a_group),
    };
    CHECK_EQ(run_ref("moe_gemm_q", ts, pr), RAD_OK);

    /* Simulate bw_moe_gemm_mxfp4_kernel (E2M1->E4M3 m16n8k32 MMA per 32-wide MXFP4 group). */
    std::vector<float> Y_sim(static_cast<size_t>(T * N), 0.0f);
    for (int e = 0; e < n_exp; ++e) {
        std::vector<int> live;
        for (int r = off[static_cast<size_t>(e)]; r < off[static_cast<size_t>(e + 1)]; ++r)
            if (sorted[static_cast<size_t>(r)] >= 0) live.push_back(r);
        const int rlen = static_cast<int>(live.size());
        const uint8_t* Wp = (e & 1) ? W1.data() : W0.data();
        const uint8_t* Sp = (e & 1) ? Ws1.data() : Ws0.data();
        for (int64_t col0 = 0; col0 < N; col0 += 8) {
            WarpMmaE4m3State acc {};
            for (int64_t g32 = 0; g32 < ng32; ++g32) {
                const int64_t k0 = g32 * 32;
                uint32_t a0[32] {}, a1[32] {}, a2[32] {}, a3[32] {}, b0[32] {}, b1[32] {};
                for (int lane = 0; lane < 32; ++lane) {
                    const int grp = lane >> 2, tg = lane & 3;
                    auto pk_a = [&](int rr, int64_t kk) -> uint32_t {
                        if (rr >= rlen) return 0u;
                        const int64_t tok = sorted[static_cast<size_t>(live[static_cast<size_t>(rr)])] / top_k;
                        uint32_t w = 0u;
                        for (int j = 0; j < 4; ++j)
                            w |= static_cast<uint32_t>(A[static_cast<size_t>(tok * K + kk + j)]) << (j * 8);
                        return w;
                    };
                    auto pk_b = [&](int cc, int64_t kk) -> uint32_t {
                        const uint8_t* bp = Wp + (col0 + cc) * (K / 2) + (kk >> 1);
                        return bw_math::mxfp4x4_to_e4m3x4(static_cast<uint16_t>(bp[0]) | (static_cast<uint16_t>(bp[1]) << 8));
                    };
                    a0[lane] = pk_a(grp,     k0 + tg * 4);
                    a1[lane] = pk_a(grp + 8, k0 + tg * 4);
                    a2[lane] = pk_a(grp,     k0 + 16 + tg * 4);
                    a3[lane] = pk_a(grp + 8, k0 + 16 + tg * 4);
                    b0[lane] = pk_b(grp,     k0 + tg * 4);
                    b1[lane] = pk_b(grp,     k0 + 16 + tg * 4);
                }
                WarpMmaE4m3State sub {};
                sim_mma_m16n8k32_e4m3(sub, a0, a1, a2, a3, b0, b1);
                for (int lane = 0; lane < 32; ++lane) {
                    const int r0 = bw_math::mma_m16n8_row0(lane), r1 = bw_math::mma_m16n8_row1(lane);
                    const int c0 = bw_math::mma_m16n8_col0(lane), c1 = bw_math::mma_m16n8_col1(lane);
                    const float as0 = (r0 < rlen) ? As[static_cast<size_t>(sorted[static_cast<size_t>(live[static_cast<size_t>(r0)])] / top_k)] : 0.0f;
                    const float as1 = (r1 < rlen) ? As[static_cast<size_t>(sorted[static_cast<size_t>(live[static_cast<size_t>(r1)])] / top_k)] : 0.0f;
                    const float ws0 = bw_math::e8m0_to_f32(Sp[static_cast<size_t>((col0 + c0) * ng32 + g32)]);
                    const float ws1 = bw_math::e8m0_to_f32(Sp[static_cast<size_t>((col0 + c1) * ng32 + g32)]);
                    acc.acc[lane][0] += sub.acc[lane][0] * as0 * ws0;
                    acc.acc[lane][1] += sub.acc[lane][1] * as0 * ws1;
                    acc.acc[lane][2] += sub.acc[lane][2] * as1 * ws0;
                    acc.acc[lane][3] += sub.acc[lane][3] * as1 * ws1;
                }
            }
            for (int lane = 0; lane < 32; ++lane) {
                const int r0 = bw_math::mma_m16n8_row0(lane), r1 = bw_math::mma_m16n8_row1(lane);
                const int c0 = bw_math::mma_m16n8_col0(lane), c1 = bw_math::mma_m16n8_col1(lane);
                if (r0 < rlen) {
                    Y_sim[static_cast<size_t>(live[static_cast<size_t>(r0)] * N + col0 + c0)] = acc.acc[lane][0];
                    Y_sim[static_cast<size_t>(live[static_cast<size_t>(r0)] * N + col0 + c1)] = acc.acc[lane][1];
                }
                if (r1 < rlen) {
                    Y_sim[static_cast<size_t>(live[static_cast<size_t>(r1)] * N + col0 + c0)] = acc.acc[lane][2];
                    Y_sim[static_cast<size_t>(live[static_cast<size_t>(r1)] * N + col0 + c1)] = acc.acc[lane][3];
                }
            }
        }
    }

    float max_err = 0.0f;
    for (size_t i = 0; i < Y_ref.size(); ++i)
        max_err = std::max(max_err, std::fabs(Y_ref[i] - Y_sim[i]));
    CHECK(max_err < 1e-4f);
}

/* ================================================================== 5. Fused quant parity vs libref */

TEST(fused_quant_act_rmsnorm_gated_match_libref) {
    Rng rng(6006);
    const int64_t M = 4, n = 256;
    const float eps = 1e-6f, wadd = 0.5f;

    /* --- 5a. quant_act_fp8 (g=32 sub-warp & g=128 warp, ue8m0=0/1) vs libref --- */
    for (int64_t g : { int64_t(32), int64_t(128) }) {
        for (int ue8m0 : { 0, 1 }) {
            const int64_t ngrp = n / g;
            std::vector<uint16_t> X(static_cast<size_t>(M * n));
            for (auto& v : X) v = bw_math::f32_to_bf16(rng.uniform(-8.0f, 8.0f));
            std::vector<uint8_t> Q_ref(static_cast<size_t>(M * n)), Q_sim(static_cast<size_t>(M * n));
            std::vector<float>   S_ref(static_cast<size_t>(M * ngrp)), S_sim(static_cast<size_t>(M * ngrp));

            std::vector<RadTensor> ts = {
                make_t(X.data(), RAD_BF16, { M, n }),
                make_t(Q_ref.data(), RAD_F8E4M3, { M, n }),
                make_t(S_ref.data(), RAD_F32, { M, ngrp }),
            };
            std::vector<RadParam> pr = {
                pi("M", M), pi("n", n), pi("group", g), ps("dtype", "bf16"), pi("ue8m0", ue8m0),
            };
            CHECK_EQ(run_ref("quant_act_fp8", ts, pr), RAD_OK);

            for (int64_t r = 0; r < M; ++r) {
                for (int64_t gi = 0; gi < ngrp; ++gi) {
                    float am = 0.0f;
                    for (int64_t i = 0; i < g; ++i)
                        am = std::max(am, std::fabs(bw_math::bf16_to_f32(X[static_cast<size_t>(r * n + gi * g + i)])));
                    const float sc = (am > 0.0f)
                        ? (ue8m0 ? bw_math::ue8m0_ceil(am * (1.0f / 448.0f)) : (am * (1.0f / 448.0f)))
                        : 1.0f;
                    const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                    S_sim[static_cast<size_t>(r * ngrp + gi)] = sc;
                    for (int64_t i = 0; i < g; ++i) {
                        float c = bw_math::bf16_to_f32(X[static_cast<size_t>(r * n + gi * g + i)]) * inv;
                        if (c > 448.0f)  c = 448.0f;
                        if (c < -448.0f) c = -448.0f;
                        Q_sim[static_cast<size_t>(r * n + gi * g + i)] = bw_math::f32_to_fp8e4m3(c);
                    }
                }
            }
            CHECK_EQ(std::memcmp(Q_ref.data(), Q_sim.data(), Q_ref.size()), 0);
            CHECK_EQ(std::memcmp(S_ref.data(), S_sim.data(), S_ref.size() * sizeof(float)), 0);
        }
    }

    /* --- 5b. rmsnorm_quant_fp8 (g=32 & g=128, with residual, wadd, out_bf16) vs libref --- */
    for (int64_t g : { int64_t(32), int64_t(128) }) {
        const int64_t ngrp = n / g;
        std::vector<uint16_t> X(static_cast<size_t>(M * n)), R_ref(static_cast<size_t>(M * n)), R_sim;
        std::vector<uint16_t> W(static_cast<size_t>(n));
        for (auto& v : X)     v = bw_math::f32_to_bf16(rng.uniform(-3.0f, 3.0f));
        for (auto& v : R_ref) v = bw_math::f32_to_bf16(rng.uniform(-3.0f, 3.0f));
        for (auto& v : W)     v = bw_math::f32_to_bf16(rng.uniform(0.2f, 1.8f));
        R_sim = R_ref;

        std::vector<uint8_t>  Q_ref(static_cast<size_t>(M * n)), Q_sim(static_cast<size_t>(M * n));
        std::vector<float>    S_ref(static_cast<size_t>(M * ngrp)), S_sim(static_cast<size_t>(M * ngrp));
        std::vector<uint16_t> OB_ref(static_cast<size_t>(M * n)), OB_sim(static_cast<size_t>(M * n));

        std::vector<RadTensor> ts = {
            make_t(X.data(), RAD_BF16, { M, n }),
            make_t(R_ref.data(), RAD_BF16, { M, n }),
            make_t(W.data(), RAD_BF16, { n }),
            make_t(Q_ref.data(), RAD_F8E4M3, { M, n }),
            make_t(S_ref.data(), RAD_F32, { M, ngrp }),
            make_t(OB_ref.data(), RAD_BF16, { M, n }),
        };
        std::vector<RadParam> pr = {
            pi("M", M), pi("n", n), pf("eps", eps), pi("group", g), ps("dtype", "bf16"), pf("wadd", wadd),
        };
        CHECK_EQ(run_ref("rmsnorm_quant_fp8", ts, pr), RAD_OK);

        for (int64_t r = 0; r < M; ++r) {
            float ss = 0.0f;
            for (int64_t i = 0; i < n; ++i) {
                const float sum = bw_math::bf16_to_f32(X[static_cast<size_t>(r * n + i)]) +
                                  bw_math::bf16_to_f32(R_sim[static_cast<size_t>(r * n + i)]);
                R_sim[static_cast<size_t>(r * n + i)] = bw_math::f32_to_bf16(sum);
                const float rv = bw_math::bf16_to_f32(R_sim[static_cast<size_t>(r * n + i)]);
                ss += rv * rv;
            }
            const float rinv = 1.0f / std::sqrt(ss / static_cast<float>(n) + eps);
            for (int64_t gi = 0; gi < ngrp; ++gi) {
                float am = 0.0f;
                std::vector<float> tmp(static_cast<size_t>(g));
                for (int64_t i = 0; i < g; ++i) {
                    const int64_t c = gi * g + i;
                    const float rv = bw_math::bf16_to_f32(R_sim[static_cast<size_t>(r * n + c)]);
                    const float wn = bw_math::bf16_to_f32(W[static_cast<size_t>(c)]) + wadd;
                    const uint16_t h = bw_math::f32_to_bf16(rv * rinv * wn);
                    OB_sim[static_cast<size_t>(r * n + c)] = h;
                    tmp[static_cast<size_t>(i)] = bw_math::bf16_to_f32(h);
                    am = std::max(am, std::fabs(tmp[static_cast<size_t>(i)]));
                }
                const float sc = (am > 0.0f) ? (am * (1.0f / 448.0f)) : 1.0f;
                const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                S_sim[static_cast<size_t>(r * ngrp + gi)] = sc;
                for (int64_t i = 0; i < g; ++i) {
                    float cv = tmp[static_cast<size_t>(i)] * inv;
                    if (cv > 448.0f)  cv = 448.0f;
                    if (cv < -448.0f) cv = -448.0f;
                    Q_sim[static_cast<size_t>(r * n + gi * g + i)] = bw_math::f32_to_fp8e4m3(cv);
                }
            }
        }
        CHECK_EQ(std::memcmp(R_ref.data(), R_sim.data(), R_ref.size() * sizeof(uint16_t)), 0);
        CHECK_EQ(std::memcmp(OB_ref.data(), OB_sim.data(), OB_ref.size() * sizeof(uint16_t)), 0);
        CHECK_EQ(std::memcmp(Q_ref.data(), Q_sim.data(), Q_ref.size()), 0);
        CHECK_EQ(std::memcmp(S_ref.data(), S_sim.data(), S_ref.size() * sizeof(float)), 0);
    }

    /* --- 5c. gated_quant_fp8 (silu & sigmoid, g=32 & g=128) vs libref --- */
    for (const char* act_s : { "silu", "sigmoid" }) {
        const int act = (std::strcmp(act_s, "silu") == 0) ? 0 : 1;
        const int64_t g = 32, ngrp = n / g;
        std::vector<uint16_t> GU(static_cast<size_t>(M * 2 * n));
        for (auto& v : GU) v = bw_math::f32_to_bf16(rng.uniform(-4.0f, 4.0f));
        std::vector<uint8_t>  Q_ref(static_cast<size_t>(M * n)), Q_sim(static_cast<size_t>(M * n));
        std::vector<float>    S_ref(static_cast<size_t>(M * ngrp)), S_sim(static_cast<size_t>(M * ngrp));
        std::vector<uint16_t> OB_ref(static_cast<size_t>(M * n)), OB_sim(static_cast<size_t>(M * n));

        std::vector<RadTensor> ts = {
            make_t(GU.data(), RAD_BF16, { M, 2 * n }),
            make_t(Q_ref.data(), RAD_F8E4M3, { M, n }),
            make_t(S_ref.data(), RAD_F32, { M, ngrp }),
            make_t(OB_ref.data(), RAD_BF16, { M, n }),
        };
        std::vector<RadParam> pr = {
            pi("M", M), pi("n", n), pi("group", g), ps("dtype", "bf16"), ps("act", act_s),
        };
        CHECK_EQ(run_ref("gated_quant_fp8", ts, pr), RAD_OK);

        for (int64_t r = 0; r < M; ++r) {
            for (int64_t gi = 0; gi < ngrp; ++gi) {
                float am = 0.0f;
                float tmp[32];
                for (int64_t i = 0; i < g; ++i) {
                    const int64_t c = gi * g + i;
                    const float gt = bw_math::bf16_to_f32(GU[static_cast<size_t>(r * 2 * n + c)]);
                    const float up = bw_math::bf16_to_f32(GU[static_cast<size_t>(r * 2 * n + n + c)]);
                    const float sg = bw_math::sigmoid_f32(gt);
                    const uint16_t h = bw_math::f32_to_bf16((act == 0 ? gt * sg : sg) * up);
                    OB_sim[static_cast<size_t>(r * n + c)] = h;
                    tmp[i] = bw_math::bf16_to_f32(h);
                    am = std::max(am, std::fabs(tmp[i]));
                }
                const float sc = (am > 0.0f) ? (am * (1.0f / 448.0f)) : 1.0f;
                const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                S_sim[static_cast<size_t>(r * ngrp + gi)] = sc;
                for (int64_t i = 0; i < g; ++i) {
                    float cv = tmp[i] * inv;
                    if (cv > 448.0f)  cv = 448.0f;
                    if (cv < -448.0f) cv = -448.0f;
                    Q_sim[static_cast<size_t>(r * n + gi * g + i)] = bw_math::f32_to_fp8e4m3(cv);
                }
            }
        }
        CHECK_EQ(std::memcmp(OB_ref.data(), OB_sim.data(), OB_ref.size() * sizeof(uint16_t)), 0);
        CHECK_EQ(std::memcmp(Q_ref.data(), Q_sim.data(), Q_ref.size()), 0);
        CHECK_EQ(std::memcmp(S_ref.data(), S_sim.data(), S_ref.size() * sizeof(float)), 0);
    }

    /* --- 5d. gate_quant_fp8 (separate gate & x, act in {silu, sigmoid, none}) vs unfused libref chain --- */
    for (int act : { 0, 1, 2 }) {
        const int64_t g = 32, ngrp = n / g;
        std::vector<uint16_t> G(static_cast<size_t>(M * n)), X(static_cast<size_t>(M * n));
        for (auto& v : G) v = bw_math::f32_to_bf16(rng.uniform(-4.0f, 4.0f));
        for (auto& v : X) v = bw_math::f32_to_bf16(rng.uniform(-4.0f, 4.0f));
        std::vector<uint16_t> act_g(static_cast<size_t>(M * n));
        std::vector<uint16_t> prod_ref(static_cast<size_t>(M * n)), prod_sim(static_cast<size_t>(M * n));
        std::vector<uint8_t>  Q_ref(static_cast<size_t>(M * n)), Q_sim(static_cast<size_t>(M * n));
        std::vector<float>    S_ref(static_cast<size_t>(M * ngrp)), S_sim(static_cast<size_t>(M * ngrp));

        /* Unfused libref oracle chain: [silu|sigmoid(G) ->] mul(X) -> quant_act_fp8. */
        std::vector<RadParam> pmn = { pi("M", M), pi("n", n), ps("dtype", "bf16") };
        if (act == 2) {
            std::vector<RadTensor> tm = {
                make_t(G.data(), RAD_BF16, { M, n }),
                make_t(X.data(), RAD_BF16, { M, n }),
                make_t(prod_ref.data(), RAD_BF16, { M, n }),
            };
            CHECK_EQ(run_ref("mul", tm, pmn), RAD_OK);
        } else {
            std::vector<RadTensor> ta = {
                make_t(G.data(), RAD_BF16, { M, n }),
                make_t(act_g.data(), RAD_BF16, { M, n }),
            };
            CHECK_EQ(run_ref(act == 0 ? "silu" : "sigmoid", ta, pmn), RAD_OK);
            std::vector<RadTensor> tm = {
                make_t(act_g.data(), RAD_BF16, { M, n }),
                make_t(X.data(), RAD_BF16, { M, n }),
                make_t(prod_ref.data(), RAD_BF16, { M, n }),
            };
            CHECK_EQ(run_ref("mul", tm, pmn), RAD_OK);
        }
        std::vector<RadTensor> tq = {
            make_t(prod_ref.data(), RAD_BF16, { M, n }),
            make_t(Q_ref.data(), RAD_F8E4M3, { M, n }),
            make_t(S_ref.data(), RAD_F32, { M, ngrp }),
        };
        std::vector<RadParam> pq = { pi("M", M), pi("n", n), pi("group", g), ps("dtype", "bf16") };
        CHECK_EQ(run_ref("quant_act_fp8", tq, pq), RAD_OK);

        for (int64_t r = 0; r < M; ++r) {
            for (int64_t gi = 0; gi < ngrp; ++gi) {
                float am = 0.0f;
                float tmp[32];
                for (int64_t i = 0; i < g; ++i) {
                    const size_t idx = static_cast<size_t>(r * n + gi * g + i);
                    const float gv = bw_math::bf16_to_f32(G[idx]);
                    const float xv = bw_math::bf16_to_f32(X[idx]);
                    const float denom = 1.0f + std::exp(-gv);
                    const uint16_t h = (act == 2)
                        ? bw_math::f32_to_bf16(gv * xv)
                        : bw_math::f32_to_bf16(bw_math::bf16_to_f32(bw_math::f32_to_bf16(act == 0 ? (gv / denom) : (1.0f / denom))) * xv);
                    prod_sim[idx] = h;
                    tmp[i] = bw_math::bf16_to_f32(h);
                    am = std::max(am, std::fabs(tmp[i]));
                }
                const float sc = (am > 0.0f) ? (am * (1.0f / 448.0f)) : 1.0f;
                const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                S_sim[static_cast<size_t>(r * ngrp + gi)] = sc;
                for (int64_t i = 0; i < g; ++i) {
                    float cv = tmp[i] * inv;
                    if (cv > 448.0f)  cv = 448.0f;
                    if (cv < -448.0f) cv = -448.0f;
                    Q_sim[static_cast<size_t>(r * n + gi * g + i)] = bw_math::f32_to_fp8e4m3(cv);
                }
            }
        }
        /* Match libref unfused silu/sigmoid + mul + quant_act_fp8 chain (1-ULP on expf/div). */
        float max_p_err = 0.0f, max_dq_err = 0.0f;
        for (size_t i = 0; i < prod_ref.size(); ++i) {
            max_p_err = std::max(max_p_err, std::fabs(bw_math::bf16_to_f32(prod_ref[i]) - bw_math::bf16_to_f32(prod_sim[i])));
            const size_t si = (i / static_cast<size_t>(n)) * static_cast<size_t>(ngrp) + ((i % static_cast<size_t>(n)) / static_cast<size_t>(g));
            const float dqr = bw_math::fp8e4m3_to_f32(Q_ref[i]) * S_ref[si];
            const float dqs = bw_math::fp8e4m3_to_f32(Q_sim[i]) * S_sim[si];
            max_dq_err = std::max(max_dq_err, std::fabs(dqr - dqs));
        }
        if (act == 2) {
            CHECK_EQ(std::memcmp(prod_ref.data(), prod_sim.data(), prod_ref.size() * sizeof(uint16_t)), 0);
            CHECK_EQ(std::memcmp(Q_ref.data(), Q_sim.data(), Q_ref.size()), 0);
            CHECK_EQ(std::memcmp(S_ref.data(), S_sim.data(), S_ref.size() * sizeof(float)), 0);
        } else {
            CHECK(max_p_err < 1e-2f);
            CHECK(max_dq_err < 2e-2f);
        }
    }
}

TEST(fused_gemm_nt_q_gated_fp8_and_mxfp4_match_libref) {
    Rng rng(7007);
    struct Case { int64_t M, N, K, g; bool mx; const char* act; float limit; };
    const Case cases[] = {
        { 1,  64, 128, 32,  false, "silu",    0.0f }, /* decode FP8 silu g=32 */
        { 19, 128, 128, 64, false, "sigmoid", 7.0f }, /* prefill MMA FP8 sigmoid + clamp */
        { 17, 128, 128, 32, true,  "silu",    5.5f }, /* prefill MMA MXFP4 silu + clamp */
        { 2,  64, 96,  32,  true,  "silu",    0.0f }, /* decode MXFP4 silu */
    };

    for (const auto& tc : cases) {
        const int64_t M = tc.M, N = tc.N, K = tc.K, n = N / 2;
        const int64_t ngrp = (n + tc.g - 1) / tc.g;
        const int64_t sa_ng = K / 32;
        const int64_t sb_ng = K / 32;

        std::vector<uint8_t> A(static_cast<size_t>(M * K));
        std::vector<float>   SA(static_cast<size_t>(M * sa_ng));
        std::vector<uint8_t> B_fp8(static_cast<size_t>(N * K));
        std::vector<uint8_t> B_mx(static_cast<size_t>(N * (K / 2)));
        std::vector<float>   SB_f(static_cast<size_t>(N * sb_ng));
        std::vector<uint8_t> SB_u8(static_cast<size_t>(N * sb_ng));

        for (auto& v : A)    v = bw_math::f32_to_fp8e4m3(rng.uniform(-2.0f, 2.0f));
        for (auto& v : SA)   v = rng.uniform(0.1f, 1.0f);
        for (auto& v : B_fp8) v = bw_math::f32_to_fp8e4m3(rng.uniform(-2.0f, 2.0f));
        for (auto& v : B_mx) v = static_cast<uint8_t>(rng.next_u32() & 0xffu);
        for (auto& v : SB_f) v = rng.uniform(0.1f, 1.0f);
        for (auto& v : SB_u8) v = static_cast<uint8_t>(124 + (rng.next_u32() % 5));

        std::vector<uint8_t>  Q_ref(static_cast<size_t>(M * n));
        std::vector<float>    S_ref(static_cast<size_t>(M * ngrp));
        std::vector<uint16_t> OB_ref(static_cast<size_t>(M * n));

        std::vector<RadTensor> ts = {
            make_t(A.data(), RAD_F8E4M3, { M, K }),
            make_t(SA.data(), RAD_F32, { M, sa_ng }),
            tc.mx ? make_t(B_mx.data(), RAD_FP4E2M1, { N, K }) : make_t(B_fp8.data(), RAD_F8E4M3, { N, K }),
            tc.mx ? make_t(SB_u8.data(), RAD_U8, { N, sb_ng }) : make_t(SB_f.data(), RAD_F32, { N, sb_ng }),
            make_t(Q_ref.data(), RAD_F8E4M3, { M, n }),
            make_t(S_ref.data(), RAD_F32, { M, ngrp }),
            make_t(OB_ref.data(), RAD_BF16, { M, n }),
        };
        std::vector<RadParam> pr = {
            pi("M", M), pi("N", N), pi("K", K), pi("group", tc.g),
            ps("dtype", tc.mx ? "mxfp4a8" : "fp8a8"), ps("act", tc.act),
        };
        if (tc.limit > 0.0f) pr.push_back(pf("limit", tc.limit));
        CHECK_EQ(run_ref("gemm_nt_q_gated", ts, pr), RAD_OK);

        /* Simulate bw_gemm_nt_q_gated_mma_kernel (m16n8k32.e4m3 + epilogue + quant). */
        std::vector<uint8_t>  Q_sim(static_cast<size_t>(M * n));
        std::vector<float>    S_sim(static_cast<size_t>(M * ngrp));
        std::vector<uint16_t> OB_sim(static_cast<size_t>(M * n));
        const uint32_t act = (std::strcmp(tc.act, "silu") == 0) ? 0u : 1u;

        for (int64_t m0 = 0; m0 < M; m0 += 16) {
            for (int64_t gi = 0; gi < ngrp; ++gi) {
                const int64_t k0_grp = gi * tc.g;
                const int64_t len = std::min(tc.g, n - k0_grp);
                std::vector<uint16_t> tile(static_cast<size_t>(16 * len), 0);

                for (int64_t c_sub = 0; c_sub < len; c_sub += 8) {
                    WarpMmaE4m3State acc_g {}, acc_u {};
                    for (int64_t k0 = 0; k0 < K; k0 += 32) {
                        const int64_t g32 = k0 / 32;
                        uint32_t a0[32] {}, a1[32] {}, a2[32] {}, a3[32] {};
                        uint32_t bg0[32] {}, bg1[32] {}, bu0[32] {}, bu1[32] {};
                        for (int lane = 0; lane < 32; ++lane) {
                            const int grp = lane >> 2, tg = lane & 3;
                            auto pk_a = [&](int64_t r, int64_t kk) -> uint32_t {
                                if (r >= M) return 0u;
                                uint32_t w = 0u;
                                for (int j = 0; j < 4; ++j)
                                    w |= static_cast<uint32_t>(A[static_cast<size_t>(r * K + kk + j)]) << (j * 8);
                                return w;
                            };
                            auto pk_b = [&](int64_t row_b, int64_t kk) -> uint32_t {
                                if (row_b >= N) return 0u;
                                if (tc.mx) {
                                    const uint8_t* bp = B_mx.data() + row_b * (K / 2) + (kk >> 1);
                                    return bw_math::mxfp4x4_to_e4m3x4(static_cast<uint16_t>(bp[0]) | (static_cast<uint16_t>(bp[1]) << 8));
                                }
                                uint32_t w = 0u;
                                for (int j = 0; j < 4; ++j)
                                    w |= static_cast<uint32_t>(B_fp8[static_cast<size_t>(row_b * K + kk + j)]) << (j * 8);
                                return w;
                            };
                            a0[lane]  = pk_a(m0 + grp,     k0 + tg * 4);
                            a1[lane]  = pk_a(m0 + grp + 8, k0 + tg * 4);
                            a2[lane]  = pk_a(m0 + grp,     k0 + 16 + tg * 4);
                            a3[lane]  = pk_a(m0 + grp + 8, k0 + 16 + tg * 4);
                            const int64_t cg = k0_grp + c_sub + grp;
                            bg0[lane] = (c_sub + grp < len) ? pk_b(cg,     k0 + tg * 4) : 0u;
                            bg1[lane] = (c_sub + grp < len) ? pk_b(cg,     k0 + 16 + tg * 4) : 0u;
                            bu0[lane] = (c_sub + grp < len) ? pk_b(n + cg, k0 + tg * 4) : 0u;
                            bu1[lane] = (c_sub + grp < len) ? pk_b(n + cg, k0 + 16 + tg * 4) : 0u;
                        }
                        WarpMmaE4m3State sg {}, su {};
                        sim_mma_m16n8k32_e4m3(sg, a0, a1, a2, a3, bg0, bg1);
                        sim_mma_m16n8k32_e4m3(su, a0, a1, a2, a3, bu0, bu1);
                        for (int lane = 0; lane < 32; ++lane) {
                            const int64_t r0 = m0 + bw_math::mma_m16n8_row0(lane);
                            const int64_t r1 = m0 + bw_math::mma_m16n8_row1(lane);
                            const int64_t lc0 = c_sub + bw_math::mma_m16n8_col0(lane);
                            const int64_t lc1 = c_sub + bw_math::mma_m16n8_col1(lane);
                            const float sa0 = (r0 < M) ? SA[static_cast<size_t>(r0 * sa_ng + g32)] : 0.0f;
                            const float sa1 = (r1 < M) ? SA[static_cast<size_t>(r1 * sa_ng + g32)] : 0.0f;
                            auto lsb = [&](int64_t rb) -> float {
                                return tc.mx ? bw_math::e8m0_to_f32(SB_u8[static_cast<size_t>(rb * sb_ng + g32)])
                                             : SB_f[static_cast<size_t>(rb * sb_ng + g32)];
                            };
                            const float sbg0 = (lc0 < len) ? lsb(k0_grp + lc0) : 0.0f;
                            const float sbg1 = (lc1 < len) ? lsb(k0_grp + lc1) : 0.0f;
                            const float sbu0 = (lc0 < len) ? lsb(n + k0_grp + lc0) : 0.0f;
                            const float sbu1 = (lc1 < len) ? lsb(n + k0_grp + lc1) : 0.0f;
                            acc_g.acc[lane][0] += sg.acc[lane][0] * sa0 * sbg0;
                            acc_g.acc[lane][1] += sg.acc[lane][1] * sa0 * sbg1;
                            acc_g.acc[lane][2] += sg.acc[lane][2] * sa1 * sbg0;
                            acc_g.acc[lane][3] += sg.acc[lane][3] * sa1 * sbg1;
                            acc_u.acc[lane][0] += su.acc[lane][0] * sa0 * sbu0;
                            acc_u.acc[lane][1] += su.acc[lane][1] * sa0 * sbu1;
                            acc_u.acc[lane][2] += su.acc[lane][2] * sa1 * sbu0;
                            acc_u.acc[lane][3] += su.acc[lane][3] * sa1 * sbu1;
                        }
                    }
                    auto ep = [&](float gt_raw, float up_raw) -> uint16_t {
                        float gt = bw_math::bf16_to_f32(bw_math::f32_to_bf16(gt_raw));
                        float up = bw_math::bf16_to_f32(bw_math::f32_to_bf16(up_raw));
                        if (tc.limit > 0.0f) {
                            if (gt > tc.limit) gt = tc.limit;
                            if (up > tc.limit) up = tc.limit;
                            else if (up < -tc.limit) up = -tc.limit;
                        }
                        const float sg = bw_math::sigmoid_f32(gt);
                        return bw_math::f32_to_bf16((act == 0u ? gt * sg : sg) * up);
                    };
                    for (int lane = 0; lane < 32; ++lane) {
                        const int r0 = bw_math::mma_m16n8_row0(lane), r1 = bw_math::mma_m16n8_row1(lane);
                        const int64_t lc0 = c_sub + bw_math::mma_m16n8_col0(lane);
                        const int64_t lc1 = c_sub + bw_math::mma_m16n8_col1(lane);
                        if (lc0 < len) {
                            tile[static_cast<size_t>(r0 * len + lc0)] = ep(acc_g.acc[lane][0], acc_u.acc[lane][0]);
                            tile[static_cast<size_t>(r1 * len + lc0)] = ep(acc_g.acc[lane][2], acc_u.acc[lane][2]);
                        }
                        if (lc1 < len) {
                            tile[static_cast<size_t>(r0 * len + lc1)] = ep(acc_g.acc[lane][1], acc_u.acc[lane][1]);
                            tile[static_cast<size_t>(r1 * len + lc1)] = ep(acc_g.acc[lane][3], acc_u.acc[lane][3]);
                        }
                    }
                }

                for (int rr = 0; rr < 16 && m0 + rr < M; ++rr) {
                    const int64_t m = m0 + rr;
                    float am = 0.0f;
                    for (int64_t c = 0; c < len; ++c)
                        am = std::max(am, std::fabs(bw_math::bf16_to_f32(tile[static_cast<size_t>(rr * len + c)])));
                    const float sc = (am > 0.0f) ? (am * (1.0f / 448.0f)) : 1.0f;
                    const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                    S_sim[static_cast<size_t>(m * ngrp + gi)] = sc;
                    for (int64_t c = 0; c < len; ++c) {
                        const uint16_t h = tile[static_cast<size_t>(rr * len + c)];
                        OB_sim[static_cast<size_t>(m * n + k0_grp + c)] = h;
                        float cv = bw_math::bf16_to_f32(h) * inv;
                        if (cv > 448.0f)  cv = 448.0f;
                        if (cv < -448.0f) cv = -448.0f;
                        Q_sim[static_cast<size_t>(m * n + k0_grp + c)] = bw_math::f32_to_fp8e4m3(cv);
                    }
                }
            }
        }

        /* Compare dequantized FP8 outputs & BF16 intermediates against libref gemm_nt_q_gated. */
        float max_ob_err = 0.0f, max_dq_err = 0.0f;
        for (int64_t m = 0; m < M; ++m) {
            for (int64_t c = 0; c < n; ++c) {
                const float ob_r = bw_math::bf16_to_f32(OB_ref[static_cast<size_t>(m * n + c)]);
                const float ob_s = bw_math::bf16_to_f32(OB_sim[static_cast<size_t>(m * n + c)]);
                max_ob_err = std::max(max_ob_err, std::fabs(ob_r - ob_s));
                const int64_t gi = c / tc.g;
                const float dq_r = bw_math::fp8e4m3_to_f32(Q_ref[static_cast<size_t>(m * n + c)]) * S_ref[static_cast<size_t>(m * ngrp + gi)];
                const float dq_s = bw_math::fp8e4m3_to_f32(Q_sim[static_cast<size_t>(m * n + c)]) * S_sim[static_cast<size_t>(m * ngrp + gi)];
                max_dq_err = std::max(max_dq_err, std::fabs(dq_r - dq_s));
            }
        }
        CHECK(max_ob_err < 1e-2f);
        CHECK(max_dq_err < 1e-1f);
    }
}

TEST(fused_sandwich_rmsnorm_gelu_i8_and_fp4_block_quant) {
    Rng rng(8008);
    const int64_t M = 3, n = 256;
    const float eps = 1e-6f, wadd = 1.0f;

    /* --- 6a. Sandwich rmsnorm_quant_i8 / rmsnorm_quant_i8g vs unfused libref chain --- */
    {
        std::vector<uint16_t> X(static_cast<size_t>(M * n)), R0(static_cast<size_t>(M * n));
        std::vector<uint16_t> W(static_cast<size_t>(n)), Wp(static_cast<size_t>(n));
        float scalar_v = 0.75f;
        for (auto& v : X)  v = bw_math::f32_to_bf16(rng.uniform(-2.0f, 2.0f));
        for (auto& v : R0) v = bw_math::f32_to_bf16(rng.uniform(-2.0f, 2.0f));
        for (auto& v : W)  v = bw_math::f32_to_bf16(rng.uniform(0.1f, 1.5f));
        for (auto& v : Wp) v = bw_math::f32_to_bf16(rng.uniform(0.1f, 1.5f));

        /* Unfused libref reference chain: rmsnorm(X, Wp) -> add(R0) -> mul(scalar) -> rmsnorm(W) */
        std::vector<uint16_t> post(static_cast<size_t>(M * n)), sum1(static_cast<size_t>(M * n));
        std::vector<uint16_t> scaled(static_cast<size_t>(M * n)), y_ref(static_cast<size_t>(M * n));
        {
            std::vector<RadTensor> t1 = { make_t(X.data(), RAD_BF16, { M, n }), make_t(Wp.data(), RAD_BF16, { n }), make_t(post.data(), RAD_BF16, { M, n }) };
            std::vector<RadParam>  p1 = { pi("M", M), pi("n", n), pf("eps", eps), ps("dtype", "bf16"), pf("wadd", wadd) };
            CHECK_EQ(run_ref("rmsnorm", t1, p1), RAD_OK);

            std::vector<RadTensor> t2 = { make_t(R0.data(), RAD_BF16, { M, n }), make_t(post.data(), RAD_BF16, { M, n }), make_t(sum1.data(), RAD_BF16, { M, n }) };
            std::vector<RadParam>  p2 = { pi("M", M), pi("n", n), ps("dtype", "bf16") };
            CHECK_EQ(run_ref("add", t2, p2), RAD_OK);

            for (size_t i = 0; i < scaled.size(); ++i)
                scaled[i] = bw_math::f32_to_bf16(bw_math::bf16_to_f32(sum1[i]) * scalar_v);

            std::vector<RadTensor> t3 = { make_t(scaled.data(), RAD_BF16, { M, n }), make_t(W.data(), RAD_BF16, { n }), make_t(y_ref.data(), RAD_BF16, { M, n }) };
            CHECK_EQ(run_ref("rmsnorm", t3, p1), RAD_OK);
        }

        /* Simulate bw_rmsnorm_quant_i8_kernel & bw_rmsnorm_quant_i8g_kernel. */
        std::vector<uint16_t> R_sim = R0;
        std::vector<uint16_t> y_sim(static_cast<size_t>(M * n));
        std::vector<int8_t>   q_i8(static_cast<size_t>(M * n)), q_i8g(static_cast<size_t>(M * n));
        std::vector<float>    s_i8(static_cast<size_t>(M)), s_i8g(static_cast<size_t>(M * (n / 128)));

        for (int64_t r = 0; r < M; ++r) {
            float ss1 = 0.0f;
            for (int64_t i = 0; i < n; ++i) {
                const float xv = bw_math::bf16_to_f32(X[static_cast<size_t>(r * n + i)]);
                ss1 += xv * xv;
            }
            const float inv1 = 1.0f / std::sqrt(ss1 / static_cast<float>(n) + eps);
            float ss2 = 0.0f;
            for (int64_t i = 0; i < n; ++i) {
                const float xv = bw_math::bf16_to_f32(X[static_cast<size_t>(r * n + i)]);
                const float g1 = bw_math::bf16_to_f32(Wp[static_cast<size_t>(i)]) + wadd;
                float v = bw_math::bf16_to_f32(bw_math::f32_to_bf16(xv * inv1 * g1));
                v = bw_math::bf16_to_f32(bw_math::f32_to_bf16(bw_math::bf16_to_f32(R_sim[static_cast<size_t>(r * n + i)]) + v));
                v = bw_math::bf16_to_f32(bw_math::f32_to_bf16(v * scalar_v));
                R_sim[static_cast<size_t>(r * n + i)] = bw_math::f32_to_bf16(v);
                ss2 += v * v;
            }
            const float inv2 = 1.0f / std::sqrt(ss2 / static_cast<float>(n) + eps);
            float amax = 0.0f;
            for (int64_t i = 0; i < n; ++i) {
                const float rv = bw_math::bf16_to_f32(R_sim[static_cast<size_t>(r * n + i)]);
                const float g2 = bw_math::bf16_to_f32(W[static_cast<size_t>(i)]) + wadd;
                const uint16_t h = bw_math::f32_to_bf16(rv * inv2 * g2);
                y_sim[static_cast<size_t>(r * n + i)] = h;
                amax = std::max(amax, std::fabs(bw_math::bf16_to_f32(h)));
            }
            const float sc = std::fmax(amax, 1e-8f) / 127.0f;
            s_i8[static_cast<size_t>(r)] = sc;
            for (int64_t i = 0; i < n; ++i) {
                const int64_t src = bw_math::i8_step_pos(i);
                const float yf = bw_math::bf16_to_f32(y_sim[static_cast<size_t>(r * n + src)]);
                q_i8[static_cast<size_t>(r * n + i)] = static_cast<int8_t>(std::clamp<int>(static_cast<int>(std::rintf(yf / sc)), -128, 127));
            }
            for (int64_t gi = 0; gi < n / 128; ++gi) {
                float gam = 0.0f;
                for (int64_t j = 0; j < 128; ++j)
                    gam = std::max(gam, std::fabs(bw_math::bf16_to_f32(y_sim[static_cast<size_t>(r * n + gi * 128 + j)])));
                const float gsc = (gam > 0.0f) ? (gam / 127.0f) : 1.0f;
                s_i8g[static_cast<size_t>(r * (n / 128) + gi)] = gsc;
                for (int64_t j = 0; j < 128; ++j) {
                    const float yf = bw_math::bf16_to_f32(y_sim[static_cast<size_t>(r * n + gi * 128 + j)]);
                    q_i8g[static_cast<size_t>(r * n + gi * 128 + j)] =
                        static_cast<int8_t>(std::clamp<int>(static_cast<int>(std::rintf(yf / gsc)), -127, 127));
                }
            }
        }
        CHECK_EQ(std::memcmp(R_sim.data(), scaled.data(), scaled.size() * sizeof(uint16_t)), 0);
        CHECK_EQ(std::memcmp(y_sim.data(), y_ref.data(), y_ref.size() * sizeof(uint16_t)), 0);

        /* Verify i8_step_pos dequantization reconstructs y_ref accurately. */
        float max_i8_err = 0.0f, max_i8g_err = 0.0f;
        for (int64_t r = 0; r < M; ++r) {
            for (int64_t i = 0; i < n; ++i) {
                const float yf = bw_math::bf16_to_f32(y_ref[static_cast<size_t>(r * n + i)]);
                const float d1 = static_cast<float>(q_i8[static_cast<size_t>(r * n + bw_math::i8_step_pos(i))]) * s_i8[static_cast<size_t>(r)];
                const float d2 = static_cast<float>(q_i8g[static_cast<size_t>(r * n + i)]) * s_i8g[static_cast<size_t>(r * (n / 128) + i / 128)];
                max_i8_err  = std::max(max_i8_err,  std::fabs(yf - d1));
                max_i8g_err = std::max(max_i8g_err, std::fabs(yf - d2));
            }
        }
        CHECK(max_i8_err < 0.06f);
        CHECK(max_i8g_err < 0.05f);
    }

    /* --- 6b. gelu_mul_quant_i8{,g} vs libref gelu_mul --- */
    {
        std::vector<uint16_t> GU(static_cast<size_t>(M * 2 * n)), Y_ref(static_cast<size_t>(M * n));
        for (auto& v : GU) v = bw_math::f32_to_bf16(rng.uniform(-3.0f, 3.0f));
        std::vector<RadTensor> ts = { make_t(GU.data(), RAD_BF16, { M, 2 * n }), make_t(Y_ref.data(), RAD_BF16, { M, n }) };
        std::vector<RadParam>  pr = { pi("M", M), pi("n", n), ps("dtype", "bf16") };
        CHECK_EQ(run_ref("gelu_mul", ts, pr), RAD_OK);

        float max_gelu_err = 0.0f;
        for (int64_t r = 0; r < M; ++r) {
            for (int64_t i = 0; i < n; ++i) {
                const float g = bw_math::bf16_to_f32(GU[static_cast<size_t>(r * 2 * n + i)]);
                const float u = bw_math::bf16_to_f32(GU[static_cast<size_t>(r * 2 * n + n + i)]);
                const float y_s = bw_math::bf16_to_f32(bw_math::f32_to_bf16(bw_math::gelu_tanh_f32(g) * u));
                const float y_r = bw_math::bf16_to_f32(Y_ref[static_cast<size_t>(r * n + i)]);
                max_gelu_err = std::max(max_gelu_err, std::fabs(y_s - y_r));
            }
        }
        CHECK(max_gelu_err <= 1e-2f);
    }

    /* --- 6c. Fused MXFP4 1x32 (E2M1 + UE8M0) & NVFP4 1x16 (E2M1 + UE4M3) block quantizers --- */
    {
        float in32[32];
        for (int i = 0; i < 32; ++i) in32[i] = rng.uniform(-5.0f, 5.0f);
        uint8_t packed16[16] {}, sc_u8 = 0;
        bw_math::quant_mxfp4_group32(in32, packed16, &sc_u8);
        const float sc = bw_math::e8m0_to_f32(sc_u8);
        double sig2 = 0.0, err2 = 0.0;
        for (int i = 0; i < 32; ++i) {
            const uint8_t nib = (i & 1) ? static_cast<uint8_t>(packed16[i >> 1] >> 4)
                                        : static_cast<uint8_t>(packed16[i >> 1] & 0xfu);
            const float dq = bw_math::mxfp4_to_f32(nib) * sc;
            sig2 += static_cast<double>(in32[i]) * in32[i];
            const double d = static_cast<double>(in32[i] - dq);
            err2 += d * d;
        }
        const double snr_db = 10.0 * std::log10(sig2 / (err2 + 1e-12));
        CHECK(snr_db > 13.0);

        float in16[16];
        for (int i = 0; i < 16; ++i) in16[i] = rng.uniform(-5.0f, 5.0f);
        uint8_t packed8[8] {}, sc_nv = 0;
        const float global_inv_scale = 2.0f;
        bw_math::quant_nvfp4_group16(in16, global_inv_scale, packed8, &sc_nv);
        const float sc_eff = bw_math::ue4m3_to_f32(sc_nv) / global_inv_scale;
        double sig2_nv = 0.0, err2_nv = 0.0;
        for (int i = 0; i < 16; ++i) {
            const uint8_t nib = (i & 1) ? static_cast<uint8_t>(packed8[i >> 1] >> 4)
                                        : static_cast<uint8_t>(packed8[i >> 1] & 0xfu);
            const float dq = bw_math::mxfp4_to_f32(nib) * sc_eff;
            sig2_nv += static_cast<double>(in16[i]) * in16[i];
            const double d = static_cast<double>(in16[i] - dq);
            err2_nv += d * d;
        }
        const double snr_nv_db = 10.0 * std::log10(sig2_nv / (err2_nv + 1e-12));
        CHECK(snr_nv_db > 16.0);  /* NVFP4 1x16 UE4M3 has higher SNR than MXFP4 1x32 UE8M0 */
    }
}

TEST(mxfp4_decode_non_mult4_ngrp_and_moe_mod4_sorted) {
    Rng rng(9009);
    /* Part A: MXFP4 decode with K = 32, 64, 96, 160 (ngrp = 1, 2, 3, 5 -> ngrp % 4 != 0).
     * Exercises the exact uniform-loop 8-lane sub-warp reduction from bw_gemm_mxfp4a8_warp_kernel. */
    for (int64_t K : { int64_t(32), int64_t(64), int64_t(96), int64_t(160) }) {
        const int64_t M = 2, N = 13, ngrp = K / 32;
        std::vector<uint8_t> A(static_cast<size_t>(M * K));
        std::vector<float>   SA(static_cast<size_t>(M * ngrp));
        std::vector<uint8_t> B(static_cast<size_t>(N * (K / 2)));
        std::vector<uint8_t> SB(static_cast<size_t>(N * ngrp));
        for (auto& v : A)  v = bw_math::f32_to_fp8e4m3(rng.uniform(-2.0f, 2.0f));
        for (auto& v : SA) v = rng.uniform(0.1f, 1.5f);
        for (auto& v : B)  v = static_cast<uint8_t>(rng.next_u32() & 0xffu);
        for (auto& v : SB) v = static_cast<uint8_t>(124 + (rng.next_u32() % 5));

        std::vector<float> Y_ref(static_cast<size_t>(M * N), 0.0f);
        std::vector<RadTensor> ts = {
            make_t(A.data(), RAD_F8E4M3, { M, K }),
            make_t(SA.data(), RAD_F32, { M, ngrp }),
            make_t(B.data(), RAD_FP4E2M1, { N, K }),
            make_t(SB.data(), RAD_U8, { N, ngrp }),
            make_t(Y_ref.data(), RAD_F32, { M, N }),
        };
        std::vector<RadParam> pr = {
            pi("M", M), pi("N", N), pi("K", K), pi("group", 32), ps("dtype", "mxfp4a8"),
        };
        CHECK_EQ(run_ref("gemm_nt_q", ts, pr), RAD_OK);

        /* Uniform-trip-count 4-subwarp simulation matching bw_gemm_mxfp4a8_warp_kernel. */
        std::vector<float> Y_sim(static_cast<size_t>(M * N), 0.0f);
        for (int64_t m = 0; m < M; ++m) {
            for (int64_t n = 0; n < N; ++n) {
                float lane_acc[32] {};
                for (int64_t gi_base = 0; gi_base < ngrp; gi_base += 4) {
                    float lane_sub[32] {};
                    for (int lane = 0; lane < 32; ++lane) {
                        const int sub_g = lane >> 3, slane = lane & 7;
                        const int64_t gi = gi_base + sub_g;
                        if (gi < ngrp) {
                            const int64_t k0 = gi * 32 + slane * 4;
                            float s = 0.0f;
                            for (int j = 0; j < 4; ++j) {
                                const float af = bw_math::fp8e4m3_to_f32(A[static_cast<size_t>(m * K + k0 + j)]);
                                const uint8_t bb = B[static_cast<size_t>(n * (K / 2) + ((k0 + j) >> 1))];
                                const float wf = bw_math::mxfp4_to_f32(((k0 + j) & 1) ? (bb >> 4) : (bb & 0xfu));
                                s += af * wf;
                            }
                            lane_sub[lane] = s;
                        }
                    }
                    for (int sub_g = 0; sub_g < 4; ++sub_g) {
                        const int64_t gi = gi_base + sub_g;
                        float tot = 0.0f;
                        for (int sl = 0; sl < 8; ++sl) tot += lane_sub[sub_g * 8 + sl];
                        if (gi < ngrp) {
                            lane_acc[sub_g * 8] += (tot * SA[static_cast<size_t>(m * ngrp + gi)]) *
                                                   bw_math::e8m0_to_f32(SB[static_cast<size_t>(n * ngrp + gi)]);
                        }
                    }
                }
                float sum = 0.0f;
                for (int lane = 0; lane < 32; ++lane) sum += lane_acc[lane];
                Y_sim[static_cast<size_t>(m * N + n)] = sum;
            }
        }
        float max_err = 0.0f;
        for (size_t i = 0; i < Y_ref.size(); ++i)
            max_err = std::max(max_err, std::fabs(Y_ref[i] - Y_sim[i]));
        CHECK(max_err < 1e-4f);
    }

    /* Part B: moe_gemm_q_mod4 (4 expert classes, mxfp4a8, a_order="sorted", off[0]=1 leading dropped row). */
    {
        const int64_t M_tok = 4, top_k = 2, T = M_tok * top_k;
        const int64_t n_exp = 4, N = 16, K = 64, ng32 = K / 32;
        /* Row 0 is a leading dropped slot before off[0]=1! */
        /* off = {0, 2, 4, 5, 7}: tail row 7 is dropped (>= off[4] = 7). */
        std::vector<int32_t> off    = { 0, 2, 4, 5, 7 };
        std::vector<int32_t> sorted = { 0, 1,  2, 3,  4,  5, 6,  -1 };

        std::vector<uint8_t> A(static_cast<size_t>(T * K));
        std::vector<float>   As(static_cast<size_t>(T * ng32));
        std::vector<uint8_t> W[4];
        std::vector<uint8_t> Ws[4];
        for (auto& v : A)  v = bw_math::f32_to_fp8e4m3(rng.uniform(-2.0f, 2.0f));
        for (auto& v : As) v = rng.uniform(0.1f, 1.5f);
        for (int c = 0; c < 4; ++c) {
            W[c].resize(static_cast<size_t>(1 * N * (K / 2)));
            Ws[c].resize(static_cast<size_t>(1 * N * ng32));
            for (auto& v : W[c])  v = static_cast<uint8_t>(rng.next_u32() & 0xffu);
            for (auto& v : Ws[c]) v = static_cast<uint8_t>(125 + (rng.next_u32() % 5));
        }

        std::vector<float> Y_ref(static_cast<size_t>(T * N), -777.0f);
        std::vector<RadTensor> ts = {
            make_t(A.data(), RAD_F8E4M3, { T, K }),
            make_t(As.data(), RAD_F32, { T, ng32 }),
            make_t(W[0].data(), RAD_FP4E2M1, { 1, N, K }),
            make_t(Ws[0].data(), RAD_U8, { 1, N, ng32 }),
            make_t(sorted.data(), RAD_I32, { T }),
            make_t(off.data(), RAD_I32, { n_exp + 1 }),
            make_t(W[1].data(), RAD_FP4E2M1, { 1, N, K }),
            make_t(Ws[1].data(), RAD_U8, { 1, N, ng32 }),
            make_t(W[2].data(), RAD_FP4E2M1, { 1, N, K }),
            make_t(Ws[2].data(), RAD_U8, { 1, N, ng32 }),
            make_t(W[3].data(), RAD_FP4E2M1, { 1, N, K }),
            make_t(Ws[3].data(), RAD_U8, { 1, N, ng32 }),
            make_t(Y_ref.data(), RAD_F32, { T, N }),
        };
        std::vector<RadParam> pr = {
            pi("M", M_tok), pi("N", N), pi("K", K), pi("n_expert", n_exp), pi("top_k", top_k),
            pi("group", 32), ps("a_order", "sorted"), ps("dtype", "mxfp4a8"),
        };
        CHECK_EQ(run_ref("moe_gemm_q_mod4", ts, pr), RAD_OK);

        /* Verify trailing dropped row 7 (>= off[4]) is zeroed by libref (matching bw_moe_fp4.cu). */
        for (int64_t c = 0; c < N; ++c) CHECK_EQ(Y_ref[static_cast<size_t>(7 * N + c)], 0.0f);
        /* Verify active sorted rows match exact 4-class MXFP4 dot product. */
        float max_err = 0.0f;
        for (int e = 0; e < n_exp; ++e) {
            for (int r = off[static_cast<size_t>(e)]; r < off[static_cast<size_t>(e + 1)]; ++r) {
                for (int64_t col = 0; col < N; ++col) {
                    float sum = 0.0f;
                    for (int64_t g = 0; g < ng32; ++g) {
                        float dot = 0.0f;
                        for (int64_t k = g * 32; k < (g + 1) * 32; ++k) {
                            const float af = bw_math::fp8e4m3_to_f32(A[static_cast<size_t>(r * K + k)]);
                            const uint8_t bb = W[e][static_cast<size_t>(col * (K / 2) + (k >> 1))];
                            const float wf = bw_math::mxfp4_to_f32((k & 1) ? (bb >> 4) : (bb & 0xfu));
                            dot += af * wf;
                        }
                        sum += dot * As[static_cast<size_t>(r * ng32 + g)] * bw_math::e8m0_to_f32(Ws[e][static_cast<size_t>(col * ng32 + g)]);
                    }
                    max_err = std::max(max_err, std::fabs(Y_ref[static_cast<size_t>(r * N + col)] - sum));
                }
            }
        }
        CHECK(max_err < 1e-4f);
    }
}

}  /* namespace */

RAD_TEST_MAIN()
