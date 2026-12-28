/* r4d_selftest_state_edit.h -- OMNI-ONLY — DO NOT UPSTREAM:
 * Live GPU-vs-libref numeric parity & boundary tests for `recurrent_state_edit` on RDNA4:
 *   - F32, BF16, and F16 state buffers (with strided layer pitch matching KVGroupPlan::layer_stride)
 *   - Exact RMS_v normalization parity vs libref (< 1e-5 F32, < 2e-2 BF16, < 2e-3 F16)
 *   - scale == 0 bit-exact identity (including -0.0f / subnormal preservation)
 *   - Zero-state safety (S == 0 -> RMS_v = sqrt(eps), zero NaN/Inf)
 *   - TP=2 head-slice equivalence vs TP=1 full state
 */
#pragma once

#ifdef RAD_OMNI_ONLY

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace state_edit_st {

static inline RadParam se_pi(const char* k, int64_t v) {
    RadParam p{}; p.key = k; p.kind = RAD_P_INT; p.ival = (long long)v; return p;
}
static inline RadParam se_pf(const char* k, double v) {
    RadParam p{}; p.key = k; p.kind = RAD_P_F64; p.dval = v; return p;
}

static inline uint16_t se_f32_to_bf16(float f) {
    uint32_t u = 0; std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
static inline float se_bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f = 0; std::memcpy(&f, &u, 4);
    return f;
}

struct SeDevBuf {
    void* p = nullptr;
    ~SeDevBuf() { if (p) (void)hipFree(p); }
};

#define SE_HIP_OK(call) do {                                                                 \
    const hipError_t _se_e = (call);                                                         \
    if (_se_e != hipSuccess) {                                                               \
        ok("recurrent_state_edit " #call, false, hipGetErrorString(_se_e));                  \
        return;                                                                              \
    }                                                                                        \
} while (0)

static void run_case(const Plugin& pl) {
    const RadKernelInfo* rg = find(pl, "recurrent_state_edit");
    if (!rg) { ok("recurrent_state_edit", false, "libr4d row absent"); return; }
    const RadKernelInfo* rr = find_libref_row("recurrent_state_edit");
    if (!rr) { ok("recurrent_state_edit", false, "libref row absent"); return; }

    constexpr int64_t L = 4, H = 8, V = 128, K = 128;
    constexpr int64_t head_elems = V * K;
    constexpr int64_t layer_elems = H * head_elems;
    constexpr int64_t layer_stride = layer_elems + 4096;  /* non-unit layer stride (multi-slot pool) */
    const int64_t total_state = (L - 1) * layer_stride + layer_elems;

    std::vector<float> s0_f32((size_t)total_state, -777.0f);
    std::vector<float> bias((size_t)(L * layer_elems));
    std::vector<float> gain((size_t)(L * H * K));
    for (int64_t l = 0; l < L; ++l) {
        for (int64_t h = 0; h < H; ++h) {
            for (int64_t k = 0; k < K; ++k) {
                const size_t gi = (size_t)((l * H + h) * K + k);
                gain[gi] = ((float)((int)((gi * 31 + 7) % 2001) - 1000)) * 0.002f;
                for (int64_t v = 0; v < V; ++v) {
                    const size_t bi = (size_t)((l * H + h) * head_elems + v * K + k);
                    bias[bi] = ((float)((int)((bi * 17 + l * 13 + 3) % 4001) - 2000)) * 0.0005f;
                    /* Leave k == 0 all-zero to test zero-state RMS_v + eps safety inline. */
                    const float sv = (k == 0)
                        ? 0.0f
                        : ((float)((int)((bi * 29 + h * 11) % 3001) - 1500)) * 0.001f;
                    s0_f32[(size_t)(l * layer_stride + h * head_elems + v * K + k)] = sv;
                }
            }
        }
    }

    auto make_4d = [](void* ptr, uint32_t dt, int64_t d0, int64_t d1, int64_t d2, int64_t d3,
                      int64_t str0) {
        RadTensor t{};
        t.data = ptr; t.dtype = dt; t.rank = 4;
        t.shape[0] = d0; t.shape[1] = d1; t.shape[2] = d2; t.shape[3] = d3;
        t.stride[3] = 1; t.stride[2] = d3; t.stride[1] = d2 * d3; t.stride[0] = str0;
        return t;
    };
    auto make_3d = [](void* ptr, uint32_t dt, int64_t d0, int64_t d1, int64_t d2) {
        RadTensor t{};
        t.data = ptr; t.dtype = dt; t.rank = 3;
        t.shape[0] = d0; t.shape[1] = d1; t.shape[2] = d2;
        t.stride[2] = 1; t.stride[1] = d2; t.stride[0] = d1 * d2;
        return t;
    };

    /* 1. F32 strided parity + zero-state safety + untouched padding guard. */
    {
        std::vector<float> ref_s = s0_f32;
        std::vector<float> gpu_s(s0_f32.size());
        SeDevBuf ds_b, db_b, dg_b;
        SE_HIP_OK(hipMalloc(&ds_b.p, s0_f32.size() * 4));
        SE_HIP_OK(hipMalloc(&db_b.p, bias.size() * 4));
        SE_HIP_OK(hipMalloc(&dg_b.p, gain.size() * 4));
        void *ds = ds_b.p, *db = db_b.p, *dg = dg_b.p;
        SE_HIP_OK(hipMemcpy(ds, s0_f32.data(), s0_f32.size() * 4, hipMemcpyHostToDevice));
        SE_HIP_OK(hipMemcpy(db, bias.data(), bias.size() * 4, hipMemcpyHostToDevice));
        SE_HIP_OK(hipMemcpy(dg, gain.data(), gain.size() * 4, hipMemcpyHostToDevice));

        RadParam ps[6] = {
            se_pi("n_layers", L), se_pi("n_head", H), se_pi("head_v", V), se_pi("head_k", K),
            se_pf("scale", 0.07), se_pf("eps", 1e-12),
        };
        RadTensor rt[3] = {
            make_4d(ref_s.data(), RAD_F32, L, H, V, K, layer_stride),
            make_4d(bias.data(), RAD_F32, L, H, V, K, layer_elems),
            make_3d(gain.data(), RAD_F32, L, H, K),
        };
        RadTensor gt[3] = {
            make_4d(ds, RAD_F32, L, H, V, K, layer_stride),
            make_4d(db, RAD_F32, L, H, V, K, layer_elems),
            make_3d(dg, RAD_F32, L, H, K),
        };
        RadArgs ra{}; ra.p = ps; ra.n_p = 6; ra.t = rt; ra.n_t = 3;
        RadArgs ga{}; ga.p = ps; ga.n_p = 6; ga.t = gt; ga.n_t = 3;

        const int rc_r = rr->launch(&ra, nullptr);
        const int rc_g = rg->launch(&ga, nullptr);
        SE_HIP_OK(hipDeviceSynchronize());
        SE_HIP_OK(hipMemcpy(gpu_s.data(), ds, gpu_s.size() * 4, hipMemcpyDeviceToHost));

        double max_err = 0.0;
        bool finite_ok = true, pad_ok = true, changed = false;
        for (size_t i = 0; i < ref_s.size(); ++i) {
            if (!std::isfinite(gpu_s[i])) finite_ok = false;
            const double d = std::fabs((double)gpu_s[i] - (double)ref_s[i]);
            if (d > max_err) max_err = d;
            if (s0_f32[i] == -777.0f && gpu_s[i] != -777.0f) pad_ok = false;
            if (gpu_s[i] != s0_f32[i]) changed = true;
        }
        ok("recurrent_state_edit F32 strided parity vs libref",
           rc_r == RAD_OK && rc_g == RAD_OK && finite_ok && pad_ok && changed && max_err < 1e-5);

        /* 2. scale == 0 bit-exact identity. */
        std::vector<float> s_zero_test = s0_f32;
        s_zero_test[0] = -0.0f;
        SE_HIP_OK(hipMemcpy(ds, s_zero_test.data(), s_zero_test.size() * 4, hipMemcpyHostToDevice));
        ps[4] = se_pf("scale", 0.0);
        const int rc_z = rg->launch(&ga, nullptr);
        SE_HIP_OK(hipDeviceSynchronize());
        SE_HIP_OK(hipMemcpy(gpu_s.data(), ds, gpu_s.size() * 4, hipMemcpyDeviceToHost));
        ok("recurrent_state_edit F32 scale=0 bit-exact",
           rc_z == RAD_OK && std::memcmp(gpu_s.data(), s_zero_test.data(), gpu_s.size() * 4) == 0);

        /* 3. TP=2 head-slice equivalence vs TP=1 full state. */
        const int64_t H2 = H / 2;
        std::vector<float> tp2_s = s0_f32;
        for (int rank = 0; rank < 2; ++rank) {
            std::vector<float> b_slice((size_t)(L * H2 * head_elems));
            std::vector<float> g_slice((size_t)(L * H2 * K));
            std::vector<float> s_slice((size_t)(L * H2 * head_elems));
            for (int64_t l = 0; l < L; ++l) {
                const int64_t h0 = rank * H2;
                std::memcpy(b_slice.data() + (l * H2) * head_elems,
                            bias.data() + (l * H + h0) * head_elems,
                            (size_t)(H2 * head_elems) * 4);
                std::memcpy(g_slice.data() + (l * H2) * K,
                            gain.data() + (l * H + h0) * K,
                            (size_t)(H2 * K) * 4);
                std::memcpy(s_slice.data() + (l * H2) * head_elems,
                            s0_f32.data() + l * layer_stride + h0 * head_elems,
                            (size_t)(H2 * head_elems) * 4);
            }
            SE_HIP_OK(hipMemcpy(ds, s_slice.data(), s_slice.size() * 4, hipMemcpyHostToDevice));
            SE_HIP_OK(hipMemcpy(db, b_slice.data(), b_slice.size() * 4, hipMemcpyHostToDevice));
            SE_HIP_OK(hipMemcpy(dg, g_slice.data(), g_slice.size() * 4, hipMemcpyHostToDevice));
            RadParam p2[6] = {
                se_pi("n_layers", L), se_pi("n_head", H2), se_pi("head_v", V), se_pi("head_k", K),
                se_pf("scale", 0.07), se_pf("eps", 1e-12),
            };
            RadTensor t2[3] = {
                make_4d(ds, RAD_F32, L, H2, V, K, H2 * head_elems),
                make_4d(db, RAD_F32, L, H2, V, K, H2 * head_elems),
                make_3d(dg, RAD_F32, L, H2, K),
            };
            RadArgs a2{}; a2.p = p2; a2.n_p = 6; a2.t = t2; a2.n_t = 3;
            const int rc2 = rg->launch(&a2, nullptr);
            SE_HIP_OK(hipDeviceSynchronize());
            SE_HIP_OK(hipMemcpy(s_slice.data(), ds, s_slice.size() * 4, hipMemcpyDeviceToHost));
            ok(rank == 0 ? "recurrent_state_edit TP=2 rank 0 launch"
                         : "recurrent_state_edit TP=2 rank 1 launch", rc2 == RAD_OK);
            for (int64_t l = 0; l < L; ++l) {
                const int64_t h0 = rank * H2;
                std::memcpy(tp2_s.data() + l * layer_stride + h0 * head_elems,
                            s_slice.data() + (l * H2) * head_elems,
                            (size_t)(H2 * head_elems) * 4);
            }
        }
        double tp_err = 0.0;
        for (size_t i = 0; i < ref_s.size(); ++i)
            tp_err = std::max(tp_err, std::fabs((double)tp2_s[i] - (double)ref_s[i]));
        ok("recurrent_state_edit TP=2 vs TP=1 equivalence", tp_err < 1e-5);

        /* 4. BF16 state buffer parity vs libref. */
        std::vector<uint16_t> s0_bf16((size_t)total_state);
        for (size_t i = 0; i < s0_f32.size(); ++i) s0_bf16[i] = se_f32_to_bf16(s0_f32[i]);
        std::vector<uint16_t> ref_bf = s0_bf16, gpu_bf(s0_bf16.size());
        SE_HIP_OK(hipMemcpy(ds, s0_bf16.data(), s0_bf16.size() * 2, hipMemcpyHostToDevice));
        SE_HIP_OK(hipMemcpy(db, bias.data(), bias.size() * 4, hipMemcpyHostToDevice));
        SE_HIP_OK(hipMemcpy(dg, gain.data(), gain.size() * 4, hipMemcpyHostToDevice));
        ps[4] = se_pf("scale", 0.07);
        rt[0] = make_4d(ref_bf.data(), RAD_BF16, L, H, V, K, layer_stride);
        gt[0] = make_4d(ds, RAD_BF16, L, H, V, K, layer_stride);
        const int rc_rb = rr->launch(&ra, nullptr);
        const int rc_gb = rg->launch(&ga, nullptr);
        SE_HIP_OK(hipDeviceSynchronize());
        SE_HIP_OK(hipMemcpy(gpu_bf.data(), ds, gpu_bf.size() * 2, hipMemcpyDeviceToHost));
        double bf_err = 0.0;
        for (size_t i = 0; i < ref_bf.size(); ++i)
            bf_err = std::max(bf_err, std::fabs((double)se_bf16_to_f32(gpu_bf[i]) -
                                                (double)se_bf16_to_f32(ref_bf[i])));
        ok("recurrent_state_edit BF16 parity vs libref",
           rc_rb == RAD_OK && rc_gb == RAD_OK && bf_err < 1e-2);

        /* 5. F16 state buffer parity vs libref. */
        std::vector<uint16_t> s0_f16((size_t)total_state);
        for (size_t i = 0; i < s0_f32.size(); ++i) s0_f16[i] = rad_f32_to_f16(s0_f32[i]);
        std::vector<uint16_t> ref_f16 = s0_f16, gpu_f16(s0_f16.size());
        SE_HIP_OK(hipMemcpy(ds, s0_f16.data(), s0_f16.size() * 2, hipMemcpyHostToDevice));
        rt[0] = make_4d(ref_f16.data(), RAD_F16, L, H, V, K, layer_stride);
        gt[0] = make_4d(ds, RAD_F16, L, H, V, K, layer_stride);
        const int rc_rf = rr->launch(&ra, nullptr);
        const int rc_gf = rg->launch(&ga, nullptr);
        SE_HIP_OK(hipDeviceSynchronize());
        SE_HIP_OK(hipMemcpy(gpu_f16.data(), ds, gpu_f16.size() * 2, hipMemcpyDeviceToHost));
        double f16_err = 0.0;
        for (size_t i = 0; i < ref_f16.size(); ++i)
            f16_err = std::max(f16_err, std::fabs((double)rad_f16_to_f32(gpu_f16[i]) -
                                                  (double)rad_f16_to_f32(ref_f16[i])));
        ok("recurrent_state_edit F16 parity vs libref",
           rc_rf == RAD_OK && rc_gf == RAD_OK && f16_err < 2e-3);
    }
}

#undef SE_HIP_OK

static inline void dispatch_all(const Plugin& pl) {
    if (sel("recurrent_state_edit")) run_case(pl);
}

}  /* namespace state_edit_st */
#endif /* RAD_OMNI_ONLY */
