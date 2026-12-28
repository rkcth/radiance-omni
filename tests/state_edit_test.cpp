/* state_edit_test.cpp -- OMNI-ONLY — DO NOT UPSTREAM:
 * Comprehensive CPU unit, FP64 oracle parity, TP-sharding, safetensors hostile-input,
 * prefix-cache / private-slot / preemption, CAST route-gating, and CLI config tests for
 * Arm C One-Shot Post-Prefill Recurrent-State Editing (`LPTune`-style GDN & GDP State Edit).
 */
#include "rad_test.h"
#include "rad_abi.h"
#include "rad_plugin.h"
#include "rad_core.h"
#include "rad_internal.h"
#ifdef RAD_OMNI_ONLY
#include "state_edit.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <unistd.h>
#include <vector>

using namespace rad;

TEST(state_edit_abi53_frozen_version) {
    CHECK_EQ(RAD_ABI_VERSION, 53u);
}

#ifdef RAD_OMNI_ONLY

namespace {

struct KernelLibApi {
    void* handle = nullptr;
    int (*kernel_count)(void) = nullptr;
    const RadKernelInfo* (*kernel_at)(int) = nullptr;

    ~KernelLibApi() {
        if (handle) dlclose(handle);
    }

    bool load(const char* lib_name) {
        std::vector<std::string> paths;
        if (const char* home = std::getenv("RADIANCE_HOME"))
            paths.push_back(std::string(home) + "/kernels/" + lib_name);
        paths.push_back(std::string("radiance_home/kernels/") + lib_name);
        paths.push_back(std::string("../radiance_home/kernels/") + lib_name);
        paths.push_back(std::string("build/radiance_home/kernels/") + lib_name);
        for (const auto& p : paths) {
            void* h = dlopen(p.c_str(), RTLD_NOW | RTLD_LOCAL);
            if (!h) continue;
            auto kc = (int (*)(void))dlsym(h, "rad_kernel_count");
            auto ka = (const RadKernelInfo* (*)(int))dlsym(h, "rad_kernel_at");
            if (kc && ka) {
                handle       = h;
                kernel_count = kc;
                kernel_at    = ka;
                return true;
            }
            dlclose(h);
        }
        return false;
    }

    const RadKernelInfo* find_op(const char* op) const {
        if (!kernel_count || !kernel_at) return nullptr;
        const int n = kernel_count();
        for (int i = 0; i < n; ++i) {
            const RadKernelInfo* k = kernel_at(i);
            if (k && k->op && std::strcmp(k->op, op) == 0) return k;
        }
        return nullptr;
    }
};

/* Independent FP64 mathematical oracle for latentport.lptune.v1:
 *   S_new[l, h, v, k] = S[l, h, v, k] + scale * (B_vk[l, h, v, k] + G[l, h, k] * (S[l, h, v, k] / rms_v))
 * where rms_v = sqrt(mean_v(S[l, h, :, k]^2) + eps) reduces along the value axis V. */
void oracle_fp64(std::vector<double>* state_strided,
                 const std::vector<float>& bias_vk,
                 const std::vector<float>& gain,
                 int64_t L, int64_t H, int64_t V, int64_t K,
                 int64_t layer_stride,
                 double scale, double eps) {
    if (scale == 0.0) return;
    const double eps_eff = eps > 0.0 ? eps : 1e-30;
    const int64_t head_elems = V * K;
    for (int64_t l = 0; l < L; ++l) {
        for (int64_t h = 0; h < H; ++h) {
            const int64_t sb = l * layer_stride + h * head_elems;
            const int64_t bb = (l * H + h) * head_elems;
            const int64_t gb = (l * H + h) * K;
            for (int64_t k = 0; k < K; ++k) {
                double sum = 0.0;
                for (int64_t v = 0; v < V; ++v) {
                    const double x = (*state_strided)[(size_t)(sb + v * K + k)];
                    sum += x * x;
                }
                const double rms = std::sqrt(sum / (double)V + eps_eff);
                const double gv  = (double)gain[(size_t)(gb + k)];
                for (int64_t v = 0; v < V; ++v) {
                    const size_t idx = (size_t)(sb + v * K + k);
                    const double s0  = (*state_strided)[idx];
                    const double bv  = (double)bias_vk[(size_t)(bb + v * K + k)];
                    (*state_strided)[idx] = s0 + scale * (bv + gv * (s0 / rms));
                }
            }
        }
    }
}

RadTensor make_4d(void* ptr, uint32_t dt, int64_t d0, int64_t d1, int64_t d2, int64_t d3,
                  int64_t str0) {
    RadTensor t{};
    t.data = ptr; t.dtype = dt; t.rank = 4;
    t.shape[0] = d0; t.shape[1] = d1; t.shape[2] = d2; t.shape[3] = d3;
    t.stride[3] = 1; t.stride[2] = d3;
    if (__builtin_mul_overflow(d2, d3, &t.stride[1])) t.stride[1] = 0;
    t.stride[0] = str0;
    return t;
}

RadTensor make_3d(void* ptr, uint32_t dt, int64_t d0, int64_t d1, int64_t d2) {
    RadTensor t{};
    t.data = ptr; t.dtype = dt; t.rank = 3;
    t.shape[0] = d0; t.shape[1] = d1; t.shape[2] = d2;
    t.stride[2] = 1; t.stride[1] = d2; t.stride[0] = d1 * d2;
    return t;
}

uint16_t se_f32_to_bf16(float f) {
    uint32_t u = 0; std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

float se_bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f = 0.0f; std::memcpy(&f, &u, 4);
    return f;
}

uint16_t se_f32_to_f16(float f) {
    return static_cast<uint16_t>(rad_f32_to_f16(f));
}
float se_f16_to_f32(uint16_t h) {
    return rad_f16_to_f32(h);
}

/* Write a minimal valid (or deliberately malformed) safetensors file for loader tests. */
struct TempDir {
    std::filesystem::path dir;
    TempDir(const char* tag) {
        dir = std::filesystem::temp_directory_path() /
              ("rad_state_edit_test_" + std::string(tag) + "_" + std::to_string(::getpid()));
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
        std::filesystem::create_directories(dir, ec);
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
};

void write_safetensors(const std::filesystem::path& path,
                       const std::string& header_json,
                       const std::vector<uint8_t>& payload) {
    std::ofstream ofs(path, std::ios::binary);
    const uint64_t hlen = (uint64_t)header_json.size();
    ofs.write(reinterpret_cast<const char*>(&hlen), 8);
    ofs.write(header_json.data(), (std::streamsize)header_json.size());
    if (!payload.empty())
        ofs.write(reinterpret_cast<const char*>(payload.data()), (std::streamsize)payload.size());
}

void write_lptune_bundle(const std::filesystem::path& dir,
                         int64_t L, int64_t H, int64_t K, int64_t V,
                         const std::vector<float>& b_kv,
                         const std::vector<float>& g_k,
                         const std::string& json_override = "") {
    const uint64_t b_bytes = (uint64_t)(b_kv.size() * sizeof(float));
    const uint64_t g_bytes = (uint64_t)(g_k.size() * sizeof(float));
    const std::string hdr =
        "{\"__metadata__\":{\"operator\":\"latentport.lptune.v1\"},"
        "\"B\":{\"dtype\":\"F32\",\"shape\":[" + std::to_string(L) + "," + std::to_string(H) +
        "," + std::to_string(K) + "," + std::to_string(V) + "],\"data_offsets\":[0," +
        std::to_string(b_bytes) + "]},"
        "\"G\":{\"dtype\":\"F32\",\"shape\":[" + std::to_string(L) + "," + std::to_string(H) +
        "," + std::to_string(K) + ",1],\"data_offsets\":[" + std::to_string(b_bytes) + "," +
        std::to_string(b_bytes + g_bytes) + "]}}";
    std::vector<uint8_t> payload(b_bytes + g_bytes);
    if (b_bytes) std::memcpy(payload.data(), b_kv.data(), b_bytes);
    if (g_bytes) std::memcpy(payload.data() + b_bytes, g_k.data(), g_bytes);
    write_safetensors(dir / "lptune.safetensors", hdr, payload);

    if (!json_override.empty()) {
        std::ofstream jf(dir / "lptune.json", std::ios::binary);
        jf << json_override;
    }
}

}  /* namespace */

/* 1. Exact FP64 oracle parity on libref and libavx (F32, BF16, F16, strided multi-slot, zero-state). */
TEST(state_edit_fp64_oracle_and_backends) {
    KernelLibApi ref, avx;
    CHECK(ref.load("libref.so"));
    CHECK(avx.load("libavx.so"));
    const RadKernelInfo* kref = ref.find_op("recurrent_state_edit");
    const RadKernelInfo* kavx = avx.find_op("recurrent_state_edit");
    CHECK(kref != nullptr);
    CHECK(kavx != nullptr);

    constexpr int64_t L = 3, H = 6, V = 64, K = 40;  /* includes non-power-of-two K tail for SIMD */
    constexpr int64_t head_elems = V * K;
    constexpr int64_t layer_elems = H * head_elems;
    constexpr int64_t layer_stride = layer_elems + 512;  /* simulated multi-slot KV pool stride */
    const int64_t total_state = (L - 1) * layer_stride + layer_elems;

    std::vector<float> s0((size_t)total_state, -999.0f);
    std::vector<float> bias((size_t)(L * layer_elems));
    std::vector<float> gain((size_t)(L * H * K));

    for (int64_t l = 0; l < L; ++l) {
        for (int64_t h = 0; h < H; ++h) {
            for (int64_t k = 0; k < K; ++k) {
                const size_t gi = (size_t)((l * H + h) * K + k);
                gain[gi] = ((float)((int)((gi * 41 + 13) % 2001) - 1000)) * 0.003f;
                for (int64_t v = 0; v < V; ++v) {
                    const size_t bi = (size_t)((l * H + h) * head_elems + v * K + k);
                    bias[bi] = ((float)((int)((bi * 19 + l * 7 + 5) % 4001) - 2000)) * 0.0007f;
                    /* k == 0 is identically 0 to verify RMS_v = sqrt(0 + eps) safety. */
                    const float sv = (k == 0)
                        ? 0.0f
                        : ((float)((int)((bi * 23 + h * 17) % 3001) - 1500)) * 0.0012f;
                    s0[(size_t)(l * layer_stride + h * head_elems + v * K + k)] = sv;
                }
            }
        }
    }

    std::vector<double> s_oracle(s0.begin(), s0.end());
    oracle_fp64(&s_oracle, bias, gain, L, H, V, K, layer_stride, 0.07, 1e-12);

    RadParam ps[6] = {
        RadParam{ "n_layers", RAD_P_INT, (long long)L, 0, nullptr, 0.0 },
        RadParam{ "n_head",   RAD_P_INT, (long long)H, 0, nullptr, 0.0 },
        RadParam{ "head_v",   RAD_P_INT, (long long)V, 0, nullptr, 0.0 },
        RadParam{ "head_k",   RAD_P_INT, (long long)K, 0, nullptr, 0.0 },
        RadParam{ "scale",    RAD_P_F64, 0, 0, nullptr, 0.07 },
        RadParam{ "eps",      RAD_P_F64, 0, 0, nullptr, 1e-12 },
    };

    for (const RadKernelInfo* kn : { kref, kavx }) {
        /* (a) F32 exact parity vs FP64 oracle (< 1e-5) + padding untouched + zero-state finite. */
        std::vector<float> s = s0;
        RadTensor ts[3] = {
            make_4d(s.data(), RAD_F32, L, H, V, K, layer_stride),
            make_4d(bias.data(), RAD_F32, L, H, V, K, layer_elems),
            make_3d(gain.data(), RAD_F32, L, H, K),
        };
        RadArgs a{}; a.t = ts; a.n_t = 3; a.p = ps; a.n_p = 6;
        CHECK_EQ(kn->launch(&a, nullptr), RAD_OK);

        double max_err = 0.0;
        bool changed = false;
        for (size_t i = 0; i < s.size(); ++i) {
            CHECK(std::isfinite(s[i]));
            if (s0[i] == -999.0f) {
                CHECK_EQ(s[i], -999.0f);
            } else {
                max_err = std::max(max_err, std::fabs((double)s[i] - s_oracle[i]));
                if (s[i] != s0[i]) changed = true;
            }
        }
        CHECK(changed);
        CHECK(max_err < 1e-5);

        /* (b) Verify zero-state column k==0 equals exact 0.07 * bias[l, h, v, 0]. */
        for (int64_t l = 0; l < L; ++l) {
            for (int64_t h = 0; h < H; ++h) {
                for (int64_t v = 0; v < V; ++v) {
                    const float got = s[(size_t)(l * layer_stride + h * head_elems + v * K)];
                    const float exp = 0.07f * bias[(size_t)((l * H + h) * head_elems + v * K)];
                    CHECK(std::fabs(got - exp) < 1e-6f);
                }
            }
        }

        /* (c) scale == 0 bit-exact identity (preserving -0.0f sign bit). */
        std::vector<float> sz = s0;
        sz[0] = -0.0f;
        std::vector<float> sz_ref = sz;
        RadParam pz[6];
        std::memcpy(pz, ps, sizeof(ps));
        pz[4].dval = 0.0;
        ts[0] = make_4d(sz.data(), RAD_F32, L, H, V, K, layer_stride);
        a.p = pz;
        CHECK_EQ(kn->launch(&a, nullptr), RAD_OK);
        CHECK_EQ(std::memcmp(sz.data(), sz_ref.data(), sz.size() * 4), 0);

        /* (d) BF16 state buffer parity against FP64 oracle on quantized inputs. */
        std::vector<uint16_t> sbf(s0.size());
        std::vector<double> sbf_oracle(s0.size());
        for (size_t i = 0; i < s0.size(); ++i) {
            sbf[i] = se_f32_to_bf16(s0[i]);
            sbf_oracle[i] = (double)se_bf16_to_f32(sbf[i]);
        }
        oracle_fp64(&sbf_oracle, bias, gain, L, H, V, K, layer_stride, 0.07, 1e-12);
        ts[0] = make_4d(sbf.data(), RAD_BF16, L, H, V, K, layer_stride);
        a.p = ps;
        CHECK_EQ(kn->launch(&a, nullptr), RAD_OK);
        double bf_err = 0.0;
        for (size_t i = 0; i < sbf.size(); ++i) {
            const float got = se_bf16_to_f32(sbf[i]);
            CHECK(std::isfinite(got));
            bf_err = std::max(bf_err, std::fabs((double)got - (double)se_bf16_to_f32(
                                                     se_f32_to_bf16((float)sbf_oracle[i]))));
        }
        CHECK(bf_err < 1e-3);

        /* (e) F16 state buffer parity against FP64 oracle on quantized inputs. */
        std::vector<uint16_t> sf16(s0.size());
        std::vector<double> sf16_oracle(s0.size());
        for (size_t i = 0; i < s0.size(); ++i) {
            sf16[i] = se_f32_to_f16(s0[i]);
            sf16_oracle[i] = (double)se_f16_to_f32(sf16[i]);
        }
        oracle_fp64(&sf16_oracle, bias, gain, L, H, V, K, layer_stride, 0.07, 1e-12);
        ts[0] = make_4d(sf16.data(), RAD_F16, L, H, V, K, layer_stride);
        a.p = ps;
        CHECK_EQ(kn->launch(&a, nullptr), RAD_OK);
        double f16_err = 0.0;
        for (size_t i = 0; i < sf16.size(); ++i) {
            const float got = se_f16_to_f32(sf16[i]);
            CHECK(std::isfinite(got));
            f16_err = std::max(f16_err, std::fabs((double)got - (double)se_f16_to_f32(
                                                      se_f32_to_f16((float)sf16_oracle[i]))));
        }
        CHECK(f16_err < 2e-3);

        /* (f) Subnormal positive eps (1e-42) on zero state stays strictly finite (FTZ safe). */
        std::vector<float> s_sub((size_t)total_state, 0.0f);
        RadParam psub[6];
        std::memcpy(psub, ps, sizeof(ps));
        psub[5].dval = 1e-42;
        ts[0] = make_4d(s_sub.data(), RAD_F32, L, H, V, K, layer_stride);
        a.p = psub;
        CHECK_EQ(kn->launch(&a, nullptr), RAD_OK);
        for (float v : s_sub) CHECK(std::isfinite(v));

        /* (g) Hostile inputs: NaN scale, negative eps, aliased bias==state, int64 shape overflow. */
        RadParam pbad[6];
        std::memcpy(pbad, ps, sizeof(ps));
        pbad[4].dval = std::numeric_limits<double>::quiet_NaN();
        ts[0] = make_4d(s.data(), RAD_F32, L, H, V, K, layer_stride);
        a.p = pbad;
        CHECK_EQ(kn->launch(&a, nullptr), RAD_E_INVAL);

        std::memcpy(pbad, ps, sizeof(ps));
        pbad[5].dval = -1e-6;
        CHECK_EQ(kn->launch(&a, nullptr), RAD_E_INVAL);

        /* Signed 64-bit V*K overflow must return RAD_E_SHAPE without UB. */
        std::memcpy(pbad, ps, sizeof(ps));
        pbad[2].ival = (1LL << 32);
        pbad[3].ival = (1LL << 32);
        RadTensor tovf[3] = {
            make_4d(s.data(), RAD_F32, L, H, (1LL << 32), (1LL << 32), layer_stride),
            make_4d(bias.data(), RAD_F32, L, H, (1LL << 32), (1LL << 32), layer_elems),
            make_3d(gain.data(), RAD_F32, L, H, (1LL << 32)),
        };
        RadArgs aovf{}; aovf.t = tovf; aovf.n_t = 3; aovf.p = pbad; aovf.n_p = 6;
        CHECK_EQ(kn->launch(&aovf, nullptr), RAD_E_SHAPE);

        a.p = ps;
        ts[1] = make_4d(s.data(), RAD_F32, L, H, V, K, layer_elems);
        CHECK_EQ(kn->launch(&a, nullptr), RAD_E_INVAL);
    }
}

/* 2. Safetensors loader round-trip (including HF [L,H,K,V] -> Radiance [L,H,V,K] transpose),
 *    TP=2 + uneven TP=3 equivalence vs TP=1, and non-contiguous layer subset launch. */
TEST(state_edit_loader_and_tp_equivalence) {
    KernelLibApi avx;
    CHECK(avx.load("libavx.so"));
    const RadKernelInfo* kavx = avx.find_op("recurrent_state_edit");
    CHECK(kavx != nullptr);

    constexpr int64_t L = 3, H = 16, K = 32, V = 24;  /* rectangular K != V proves transpose exactness! */
    std::vector<float> b_kv((size_t)(L * H * K * V));
    std::vector<float> g_k((size_t)(L * H * K));
    for (size_t i = 0; i < b_kv.size(); ++i)
        b_kv[i] = ((float)((int)((i * 37 + 11) % 2001) - 1000)) * 0.001f;
    for (size_t i = 0; i < g_k.size(); ++i)
        g_k[i] = ((float)((int)((i * 19 + 5) % 1001) - 500)) * 0.002f;

    TempDir td("tp_equiv");
    const std::string meta_json =
        "{\"adapter\":\"test/LPTune-Rect\",\"operator\":\"latentport.lptune.v1\","
        "\"axes\":[\"layer\",\"v_head_grouped\",\"key\",\"value\"],"
        "\"layers\":[0,2,5],\"scale\":0.07,\"scaled\":false,\"epsilon\":1e-12}";
    write_lptune_bundle(td.dir, L, H, K, V, b_kv, g_k, meta_json);

    StateEditAdapter ad;
    std::string err;
    CHECK_EQ(ad.load(td.dir.string(), &err), RAD_OK);
    CHECK_EQ(ad.n_layers, L);
    CHECK_EQ(ad.n_head_all, H);
    CHECK_EQ(ad.head_k, K);
    CHECK_EQ(ad.head_v, V);
    CHECK(std::fabs(ad.base_scale - 0.07f) < 1e-7f);
    CHECK_EQ(ad.layers.size(), (size_t)3);
    CHECK_EQ(ad.layers[0], 0);
    CHECK_EQ(ad.layers[1], 2);
    CHECK_EQ(ad.layers[2], 5);

    /* Verify exact transpose B_vk[l, h, v, k] == b_kv[l, h, k, v]. */
    for (int64_t l = 0; l < L; ++l)
        for (int64_t h = 0; h < H; ++h)
            for (int64_t k = 0; k < K; ++k)
                for (int64_t v = 0; v < V; ++v)
                    CHECK_EQ(ad.bias_vk[(size_t)(((l * H + h) * V + v) * K + k)],
                             b_kv[(size_t)(((l * H + h) * K + k) * V + v)]);

    /* Build a 6-layer state pool where adapter targets non-contiguous pool layers {0, 2, 5}. */
    constexpr int64_t P_LAYERS = 6;
    constexpr int64_t head_elems = V * K;
    constexpr int64_t layer_elems = H * head_elems;
    std::vector<float> pool_tp1((size_t)(P_LAYERS * layer_elems));
    for (size_t i = 0; i < pool_tp1.size(); ++i)
        pool_tp1[i] = ((float)((int)((i * 29 + 3) % 3001) - 1500)) * 0.001f;
    const std::vector<float> pool_orig = pool_tp1;

    const std::vector<int32_t> pool_slots = { 0, 2, 5 };
    /* TP=1 launch (non-contiguous fallback). */
    StateEditRankDev rk1{};
    rk1.bias_dev     = ad.bias_vk.data();
    rk1.gain_dev     = ad.gain.data();
    rk1.head_off     = 0;
    rk1.n_head_local = H;
    rk1.kernel       = kavx;
    CHECK_EQ(state_edit_launch_rank(rk1, pool_tp1.data(), RAD_F32,
                                    layer_elems * (int64_t)sizeof(float), V, K,
                                    pool_slots, /*contiguous=*/false, 0,
                                    ad.base_scale, ad.epsilon, nullptr),
             RAD_OK);

    /* Untouched layers {1, 3, 4} MUST remain bit-exact! */
    for (int32_t ul : { 1, 3, 4 }) {
        CHECK_EQ(std::memcmp(pool_tp1.data() + ul * layer_elems,
                             pool_orig.data() + ul * layer_elems,
                             (size_t)layer_elems * 4), 0);
    }

    /* TP=2 (8 + 8) and uneven TP=3 (6 + 5 + 5) equivalence against TP=1! */
    const std::vector<std::vector<int64_t>> tp_splits = { { 8, 8 }, { 6, 5, 5 } };
    for (const auto& split : tp_splits) {
        std::vector<float> pool_reconstructed = pool_orig;
        int64_t off = 0;
        for (int64_t h_loc : split) {
            std::vector<float> sb, sg;
            CHECK_EQ(ad.slice_for_rank(off, h_loc, &sb, &sg), RAD_OK);
            std::vector<float> rank_pool((size_t)(P_LAYERS * h_loc * head_elems));
            for (int64_t pl = 0; pl < P_LAYERS; ++pl) {
                std::memcpy(rank_pool.data() + pl * h_loc * head_elems,
                            pool_orig.data() + pl * layer_elems + off * head_elems,
                            (size_t)(h_loc * head_elems) * 4);
            }
            StateEditRankDev rkr{};
            rkr.bias_dev     = sb.data();
            rkr.gain_dev     = sg.data();
            rkr.head_off     = off;
            rkr.n_head_local = h_loc;
            rkr.kernel       = kavx;
            CHECK_EQ(state_edit_launch_rank(rkr, rank_pool.data(), RAD_F32,
                                            h_loc * head_elems * (int64_t)sizeof(float), V, K,
                                            pool_slots, /*contiguous=*/false, 0,
                                            ad.base_scale, ad.epsilon, nullptr),
                     RAD_OK);
            for (int64_t pl = 0; pl < P_LAYERS; ++pl) {
                std::memcpy(pool_reconstructed.data() + pl * layer_elems + off * head_elems,
                            rank_pool.data() + pl * h_loc * head_elems,
                            (size_t)(h_loc * head_elems) * 4);
            }
            off += h_loc;
        }
        CHECK_EQ(off, H);
        CHECK_EQ(std::memcmp(pool_reconstructed.data(), pool_tp1.data(), pool_tp1.size() * 4), 0);
    }
}

/* 3. Malformed / NaN / wrong-shape / wrong-dtype safetensors rejection. */
TEST(state_edit_rejects_hostile_adapters) {
    constexpr int64_t L = 2, H = 4, K = 8, V = 8;
    std::vector<float> b((size_t)(L * H * K * V), 0.1f);
    std::vector<float> g((size_t)(L * H * K), 0.2f);
    StateEditAdapter ad;
    std::string err;

    /* (a) NaN in B */
    {
        TempDir td("nan_b");
        auto bn = b;
        bn[17] = std::numeric_limits<float>::quiet_NaN();
        write_lptune_bundle(td.dir, L, H, K, V, bn, g);
        CHECK(ad.load(td.dir.string(), &err) != RAD_OK);
        CHECK(!ad.loaded());
    }
    /* (b) Inf in G */
    {
        TempDir td("inf_g");
        auto gi = g;
        gi[5] = std::numeric_limits<float>::infinity();
        write_lptune_bundle(td.dir, L, H, K, V, b, gi);
        CHECK(ad.load(td.dir.string(), &err) != RAD_OK);
    }
    /* (c) Wrong G shape */
    {
        TempDir td("bad_g_shape");
        const uint64_t bb = b.size() * 4, gb = g.size() * 4;
        const std::string hdr =
            "{\"B\":{\"dtype\":\"F32\",\"shape\":[2,4,8,8],\"data_offsets\":[0," +
            std::to_string(bb) + "]},"
            "\"G\":{\"dtype\":\"F32\",\"shape\":[2,4,4,2],\"data_offsets\":[" +
            std::to_string(bb) + "," + std::to_string(bb + gb) + "]}}";
        std::vector<uint8_t> pay(bb + gb, 0);
        write_safetensors(td.dir / "lptune.safetensors", hdr, pay);
        CHECK(ad.load(td.dir.string(), &err) != RAD_OK);
    }
    /* (d) Wrong dtype (BF16) */
    {
        TempDir td("bad_dtype");
        const std::string hdr =
            "{\"B\":{\"dtype\":\"BF16\",\"shape\":[2,4,8,8],\"data_offsets\":[0,1024]},"
            "\"G\":{\"dtype\":\"F32\",\"shape\":[2,4,8,1],\"data_offsets\":[1024,1280]}}";
        std::vector<uint8_t> pay(1280, 0);
        write_safetensors(td.dir / "lptune.safetensors", hdr, pay);
        CHECK(ad.load(td.dir.string(), &err) != RAD_OK);
    }
    /* (e) Duplicate layer indices in JSON */
    {
        TempDir td("dup_layers");
        write_lptune_bundle(td.dir, L, H, K, V, b, g,
                            "{\"layers\":[0,0],\"scale\":0.07,\"scaled\":false}");
        CHECK(ad.load(td.dir.string(), &err) != RAD_OK);
    }
    /* (f) Unsupported axes */
    {
        TempDir td("bad_axes");
        write_lptune_bundle(td.dir, L, H, K, V, b, g,
                            "{\"axes\":[\"layer\",\"v_head_tiled\",\"key\",\"value\"]}");
        CHECK(ad.load(td.dir.string(), &err) != RAD_OK);
    }
    /* (g) Missing G tensor */
    {
        TempDir td("missing_g");
        const uint64_t bb = b.size() * 4;
        const std::string hdr =
            "{\"B\":{\"dtype\":\"F32\",\"shape\":[2,4,8,8],\"data_offsets\":[0," +
            std::to_string(bb) + "]}}";
        std::vector<uint8_t> pay(bb, 0);
        write_safetensors(td.dir / "lptune.safetensors", hdr, pay);
        CHECK(ad.load(td.dir.string(), &err) != RAD_OK);
    }
    /* (h) scaled: true => base_scale == 1.0f */
    {
        TempDir td("scaled_true");
        write_lptune_bundle(td.dir, L, H, K, V, b, g,
                            "{\"scale\":0.07,\"scaled\":true,\"epsilon\":1e-10}");
        CHECK_EQ(ad.load(td.dir.string(), &err), RAD_OK);
        CHECK(std::fabs(ad.base_scale - 1.0f) < 1e-7f);
        CHECK(std::fabs(ad.epsilon - 1e-10f) < 1e-15f);
    }
}

/* 4. Private-slot / no-double-edit prefix-cache, speculative rollback, preemption & CAST route-gating. */
TEST(state_edit_tracker_prefix_preempt_and_cast_route_gate) {
    const std::vector<std::string> route_names = {
        "coding_math_reason", "prose_writing", "neutral_qa", "tool_agent", "reason", "agentic"
    };

    /* (A) Route-gated mode (`--state-edit-route-gate on`) with default routes:
     * matches shipped `.omni` CAST names (`reason`, `agentic`) as well as `coding_math_reason`,
     * leaving prose/neutral/tool_agent/abstained/unsteered bit-identical (`0.00 ms`). */
    StateEditSeqTracker tr;
    tr.configure(/*route_gated=*/true, /*skip_nothink=*/true, Config{}.state_edit_routes);

    /* Seq 101: chunked prefill on coding_math_reason -> fires ONCE at final prefill chunk. */
    tr.on_prefill_chunk(101, /*ctx_len=*/0, /*restored_ckpt=*/false);
    CHECK(!tr.should_apply(101, /*is_prefill=*/true, /*produces_token=*/false, true, false, route_names));
    tr.on_prefill_chunk(101, /*ctx_len=*/2048, /*restored_ckpt=*/false);
    tr.on_cast_route(101, 0);  /* coding_math_reason */
    CHECK(tr.should_apply(101, true, true, true, false, route_names));
    tr.mark_applied(101);
    CHECK(tr.has_applied(101));

    /* Decode steps, speculative verify & rollback MUST NEVER re-trigger! */
    CHECK(!tr.should_apply(101, /*is_prefill=*/false, true, true, false, route_names));
    CHECK(!tr.should_apply(101, /*is_prefill=*/true, true, true, false, route_names));

    /* Preemption resets latch -> re-prefill cleanly fires ONCE again! */
    tr.on_preempt(101);
    CHECK(!tr.has_applied(101));
    tr.on_prefill_chunk(101, 0, false);
    tr.on_cast_route(101, 0);
    CHECK(tr.should_apply(101, true, true, true, false, route_names));
    tr.mark_applied(101);
    CHECK(!tr.should_apply(101, true, true, true, false, route_names));

    /* Seq 102: prose_writing -> SKIPPED (bit-identical, 0.00 ms)! */
    tr.on_prefill_chunk(102, 0, false);
    tr.on_cast_route(102, 1);  /* prose_writing */
    CHECK(!tr.should_apply(102, true, true, true, false, route_names));

    /* Seq 103: neutral_qa -> SKIPPED! */
    tr.on_prefill_chunk(103, 0, false);
    tr.on_cast_route(103, 2);  /* neutral_qa */
    CHECK(!tr.should_apply(103, true, true, true, false, route_names));

    /* Seq 104: abstained (-1) -> SKIPPED! */
    tr.on_prefill_chunk(104, 0, false);
    tr.on_cast_route(104, -1);
    CHECK(!tr.should_apply(104, true, true, true, false, route_names));

    /* Seq 105: unsteered (no CAST route latched) -> SKIPPED (fail-closed)! */
    tr.on_prefill_chunk(105, 0, false);
    CHECK(!tr.should_apply(105, true, true, true, false, route_names));

    /* Seq 106: thinking_disabled with skip_nothink=true -> SKIPPED! */
    tr.on_prefill_chunk(106, 0, false);
    tr.on_cast_route(106, 0);
    CHECK(!tr.should_apply(106, true, true, true, /*thinking_disabled=*/true, route_names));

    /* Seq 107: finished on token 0 (EOS / max_tokens=1 -> is_running=false) -> SKIPPED! */
    tr.on_prefill_chunk(107, 0, false);
    tr.on_cast_route(107, 0);
    CHECK(!tr.should_apply(107, true, true, /*is_running=*/false, false, route_names));

    /* Seq 108 & 109: shipped `.omni` CAST route names (`reason` & `agentic`) match default routes! */
    tr.on_prefill_chunk(108, 0, false);
    tr.on_cast_route(108, 4);  /* reason */
    CHECK(tr.should_apply(108, true, true, true, false, route_names));
    tr.mark_applied(108);
    CHECK(!tr.should_apply(108, false, true, true, false, route_names));

    tr.on_prefill_chunk(109, 0, false);
    tr.on_cast_route(109, 5);  /* agentic */
    CHECK(tr.should_apply(109, true, true, true, false, route_names));
    tr.mark_applied(109);
    CHECK(!tr.should_apply(109, false, true, true, false, route_names));

    /* Seq 110: unrelated route `tool_agent` -> SKIPPED! */
    tr.on_prefill_chunk(110, 0, false);
    tr.on_cast_route(110, 3);  /* tool_agent */
    CHECK(!tr.should_apply(110, true, true, true, false, route_names));

    /* (B) LPTune As-Is mode (`--state-edit-route-gate off`): fires on every live sequence once. */
    StateEditSeqTracker tr_asis;
    tr_asis.configure(/*route_gated=*/false, /*skip_nothink=*/false, "");
    tr_asis.on_prefill_chunk(201, 0, false);
    CHECK(tr_asis.should_apply(201, true, true, true, /*thinking_disabled=*/true, route_names));
    tr_asis.mark_applied(201);
    CHECK(!tr_asis.should_apply(201, false, true, true, false, route_names));

    /* Turn 2 resumes from clean unedited prefix checkpoint on a fresh seq id (or restored ckpt):
     * checkpoint buffer stays untouched while private slot gets edited once. */
    tr_asis.on_prefill_chunk(202, 512, /*restored_ckpt=*/true);
    CHECK(tr_asis.should_apply(202, true, true, true, false, route_names));
    tr_asis.mark_applied(202);
    tr_asis.on_finish(201);
    tr_asis.on_finish(202);
    CHECK_EQ(tr_asis.tracked_count(), (size_t)0);
}

/* 5. CLI flag parsing defaults and validation. */
TEST(state_edit_cli_flags_and_defaults) {
    Config c;
    CHECK(c.state_edit_path.empty());
    CHECK(std::fabs(c.state_edit_scale - 1.0f) < 1e-6f);
    CHECK(!c.state_edit_route_gate);
    CHECK_EQ(c.state_edit_routes, std::string("reason,agentic,coding_math_reason"));
    CHECK(!c.state_edit_skip_nothink);

    const char* argv_ok[] = {
        "radiance", "--model", "dummy.rad",
        "--state-edit", "/tmp/my_lptune",
        "--state-edit-scale", "0.5",
        "--state-edit-route-gate", "on",
        "--state-edit-routes", "coding_math_reason,tool_agent",
        "--state-edit-skip-nothink", "on",
    };
    Config c2;
    CHECK_EQ(config_parse((int)(sizeof(argv_ok) / sizeof(argv_ok[0])),
                          const_cast<char**>(argv_ok), &c2), RAD_OK);
    CHECK_EQ(c2.state_edit_path, std::string("/tmp/my_lptune"));
    CHECK(std::fabs(c2.state_edit_scale - 0.5f) < 1e-6f);
    CHECK(c2.state_edit_route_gate);
    CHECK_EQ(c2.state_edit_routes, std::string("coding_math_reason,tool_agent"));
    CHECK(c2.state_edit_skip_nothink);

    /* Reject negative scale, double->float overflow scale, and bogus route-gate mode. */
    const char* argv_neg[] = { "radiance", "--model", "dummy.rad", "--state-edit-scale", "-0.1" };
    Config c3;
    CHECK_EQ(config_parse(5, const_cast<char**>(argv_neg), &c3), RAD_E_INVAL);

    const char* argv_ovf[] = { "radiance", "--model", "dummy.rad", "--state-edit-scale", "1e300" };
    Config c3b;
    CHECK_EQ(config_parse(5, const_cast<char**>(argv_ovf), &c3b), RAD_E_INVAL);

    const char* argv_bad_gate[] = { "radiance", "--model", "dummy.rad", "--state-edit-route-gate", "maybe" };
    Config c4;
    CHECK_EQ(config_parse(5, const_cast<char**>(argv_bad_gate), &c4), RAD_E_INVAL);

    /* Reject empty or comma/whitespace-only --state-edit-routes (fail closed). */
    const char* argv_empty_routes[] = { "radiance", "--model", "dummy.rad", "--state-edit-routes", " , , " };
    Config c5;
    CHECK_EQ(config_parse(5, const_cast<char**>(argv_empty_routes), &c5), RAD_E_INVAL);

    StateEditSeqTracker tr_closed;
    tr_closed.configure(/*route_gated=*/true, /*skip_nothink=*/false, " , ");
    tr_closed.on_prefill_chunk(301, 0, false);
    tr_closed.on_cast_route(301, 0);
    CHECK(!tr_closed.should_apply(301, true, true, true, false, {"coding_math_reason"}));
}

#endif /* RAD_OMNI_ONLY */

RAD_TEST_MAIN()
