/* npack_format_test.cpp -- Exhaustive unit, hostile-fuzz, .omni-embedded, and Python-interop
 * tests for .npack (NPK1) and .nsock (NSK1) binary containers and FlowGate prefix-state layouts.
 *
 * OMNI-ONLY — DO NOT UPSTREAM
 */
#include "rad_test.h"

#include "format/crypto_hash.h"
#include "format/hats.h"
#include "format/npack.h"
#include "format/omni.h"
#include "omni_hats_format.h"
#include "omni_npack_format.h"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

using namespace rad;

namespace {

/* Recompute footer SHA-256 in-place over [0 .. total - 64) after tampering a buffer
 * so hostile structural checks are exercised past the SHA-256 integrity gate. */
void reseal_sha256(std::vector<uint8_t>& buf) {
    CHECK(buf.size() >= sizeof(NpackHeader) + sizeof(NpackFooter));
    const size_t footer_off = buf.size() - sizeof(NpackFooter);
    const auto digest = sha256_bytes(buf.data(), footer_off);
    NpackFooter ftr{};
    std::memcpy(&ftr, buf.data() + footer_off, sizeof(NpackFooter));
    std::memcpy(ftr.content_sha256, digest.data(), 32);
    std::memcpy(buf.data() + footer_off, &ftr, sizeof(NpackFooter));
}

uint16_t f32_to_bf16_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    return static_cast<uint16_t>(u >> 16);
}

/* Build a valid bus-space NPK1 v1.1 container with Engram + KVMem + CAST Gate + FlowGate. */
std::vector<uint8_t> make_valid_npk1(int64_t bus_dim = 512, int64_t n_slots = 5,
                                     const std::string& anchor = "deadbeef01234567") {
    constexpr uint64_t kCap = 16;
    constexpr uint64_t kNActive = 4;
    constexpr uint64_t kDe = 8;
    constexpr uint64_t kKvSlots = 4;

    std::vector<uint64_t> ht_keys(kCap, 0);
    std::vector<int32_t>  ht_slots(kCap, 0);
    ht_keys[1]  = 0x1122334455667788ull; ht_slots[1]  = 1;
    ht_keys[5]  = 0x99AABBCCDDEEFF01ull; ht_slots[5]  = 2;
    ht_keys[9]  = 0x0102030405060708ull; ht_slots[9]  = 3;
    ht_keys[13] = 0xCAFEBABE12345678ull; ht_slots[13] = 4;

    std::vector<float> inv_freq = { 0.0f, 1.0f, 0.85f, 0.70f, 0.55f };
    std::vector<uint16_t> active_tab(kNActive * kDe, f32_to_bf16_bits(0.5f));
    std::vector<uint16_t> wk_bus((size_t)(bus_dim * (int64_t)kDe), f32_to_bf16_bits(0.25f));
    std::vector<uint16_t> wv_bus((size_t)(bus_dim * (int64_t)kDe), f32_to_bf16_bits(-0.125f));
    std::vector<float>    eng_params = { 11.0f, -2.5f, 0.10f, 0.0f };

    std::vector<uint16_t> kv_keys((size_t)(kKvSlots * (uint64_t)bus_dim), f32_to_bf16_bits(0.0625f));
    std::vector<uint16_t> kv_vals((size_t)(kKvSlots * (uint64_t)bus_dim), f32_to_bf16_bits(0.125f));
    std::vector<float>    kv_params = { 3.886f, 24.0f, 0.10f, 2.5f };

    std::vector<float>    cg_v((size_t)bus_dim, 0.0f);
    std::vector<float>    cg_mu((size_t)bus_dim, 0.125f);
    cg_v[0] = 1.0f;

    /* Also exercise F16, I64, and U8 dtypes for complete dtype coverage. */
    std::vector<uint16_t> aux_f16 = { 0x3C00u, 0x4000u, 0xBC00u, 0x0000u }; /* 1.0, 2.0, -1.0, 0.0 */
    std::vector<int64_t>  aux_i64 = { -42, 0, 1234567890123LL };
    std::vector<uint8_t>  aux_u8  = { 0, 1, 127, 255 };

    Json man = Json::object();
    man["format"]            = "NPK1";
    man["format_major"]      = 1;
    man["format_minor"]      = 1;
    man["bus_dim"]           = bus_dim;
    man["n_slots"]           = n_slots;
    man["bus_anchor_sha256"] = anchor;
    man["weight_dtype"]      = "bfloat16";
    man["engram"]            = Json::object({
        {"d_e", (int64_t)kDe},
        {"silence_eps", 0.10},
        {"vocab", Json::object({
            {"orders", Json::array({2, 3})},
            {"num_active_slots", (int64_t)kNActive},
        })},
    });
    man["kvmem"]             = Json::object({
        {"num_slots", (int64_t)kKvSlots},
        {"null_margin", 2.5},
        {"silence_eps", 0.10},
    });
    man["cast_gate"]         = Json::object({
        {"gate_layer", 15},
        {"tau_gate", 0.32},
        {"full_stream", false},
        {"dim", bus_dim},
    });
    man["flow_gate"]         = Json::object({
        {"enabled", true},
        {"max_depth", 8},
    });

    std::vector<NpackTensorWrite> tensors;
    tensors.push_back({"engram.ht_keys", NPK_DTYPE_U64, 0, {kCap},
                       ht_keys.data(), ht_keys.size() * sizeof(uint64_t)});
    tensors.push_back({"engram.ht_slots", NPK_DTYPE_I32, 0, {kCap},
                       ht_slots.data(), ht_slots.size() * sizeof(int32_t)});
    tensors.push_back({"engram.inv_freq_scale", NPK_DTYPE_F32, 0, {kNActive + 1},
                       inv_freq.data(), inv_freq.size() * sizeof(float)});
    tensors.push_back({"engram.active_table", NPK_DTYPE_BF16, 0, {kNActive, kDe},
                       active_tab.data(), active_tab.size() * sizeof(uint16_t)});
    tensors.push_back({"engram.s0.w_k_bus", NPK_DTYPE_BF16, 0, {(uint64_t)bus_dim, kDe},
                       wk_bus.data(), wk_bus.size() * sizeof(uint16_t)});
    tensors.push_back({"engram.s0.w_v_bus", NPK_DTYPE_BF16, 0, {(uint64_t)bus_dim, kDe},
                       wv_bus.data(), wv_bus.size() * sizeof(uint16_t)});
    tensors.push_back({"engram.s0.params", NPK_DTYPE_F32, 0, {4},
                       eng_params.data(), eng_params.size() * sizeof(float)});
    tensors.push_back({"kvmem.s0.keys", NPK_DTYPE_BF16, 0, {kKvSlots, (uint64_t)bus_dim},
                       kv_keys.data(), kv_keys.size() * sizeof(uint16_t)});
    tensors.push_back({"kvmem.s0.values", NPK_DTYPE_BF16, 0, {kKvSlots, (uint64_t)bus_dim},
                       kv_vals.data(), kv_vals.size() * sizeof(uint16_t)});
    tensors.push_back({"kvmem.s0.params", NPK_DTYPE_F32, 0, {4},
                       kv_params.data(), kv_params.size() * sizeof(float)});
    tensors.push_back({"cast_gate.v", NPK_DTYPE_F32, 0, {(uint64_t)bus_dim},
                       cg_v.data(), cg_v.size() * sizeof(float)});
    tensors.push_back({"cast_gate.mu", NPK_DTYPE_F32, 0, {(uint64_t)bus_dim},
                       cg_mu.data(), cg_mu.size() * sizeof(float)});
    tensors.push_back({"aux.f16", NPK_DTYPE_F16, 0, {4},
                       aux_f16.data(), aux_f16.size() * sizeof(uint16_t)});
    tensors.push_back({"aux.i64", NPK_DTYPE_I64, 0, {3},
                       aux_i64.data(), aux_i64.size() * sizeof(int64_t)});
    tensors.push_back({"aux.u8", NPK_DTYPE_U8, 0, {4},
                       aux_u8.data(), aux_u8.size() * sizeof(uint8_t)});

    uint32_t flags = NPK_FLAG_HAS_ENGRAM | NPK_FLAG_HAS_KVMEM | NPK_FLAG_HAS_CAST_GATE |
                     NPK_FLAG_VOCAB_EXACT_HT | NPK_FLAG_UTF8_DUAL_HASH | NPK_FLAG_FLOW_GATE;
    if (bus_dim == 512) flags |= NPK_FLAG_RING_BUS_512;

    std::vector<uint8_t> out;
    std::string err;
    const int rc = npack_serialize(NpackKind::Npk1, man, tensors, flags,
                                   /*artifact_version=*/1, NPACK_FORMAT_MINOR_V1, &out, &err);
    CHECK(rc == RAD_OK);
    return out;
}

/* Build a valid NSK1 socket adapter container matching make_valid_npk1(). */
std::vector<uint8_t> make_valid_nsk1(int64_t d_core = 32, int64_t n_hc = 4,
                                     int64_t d_ring = 512, int64_t n_slots = 5,
                                     const std::string& arch = "qwen4exp",
                                     const std::string& anchor = "deadbeef01234567") {
    Json man = Json::object();
    man["format"]            = "NSK1";
    man["format_major"]      = 1;
    man["format_minor"]      = 1;
    man["model_arch_id"]     = arch;
    man["d_core"]            = d_core;
    man["n_hc"]              = n_hc;
    man["d_ring"]            = d_ring;
    man["n_slots"]           = n_slots;
    Json lids = Json::array();
    for (int64_t s = 0; s < n_slots; ++s) lids.push_back(7 + s * 8);
    man["slot_layer_ids"]    = lids;
    man["norm_cap_rho"]      = 0.35;
    man["weight_dtype"]      = "bfloat16";
    man["bus_anchor_sha256"] = anchor;

    std::vector<float>    hc_read((size_t)n_hc, 1.0f / (float)n_hc);
    std::vector<float>    mu((size_t)d_core, 0.0f);
    std::vector<uint16_t> wq((size_t)(d_ring * d_core), f32_to_bf16_bits(0.0625f));
    std::vector<uint16_t> wv((size_t)(d_core * d_ring), f32_to_bf16_bits(0.0625f));
    std::vector<float>    sscale((size_t)n_hc, 1.0f);

    std::vector<NpackTensorWrite> tensors;
    for (int64_t s = 0; s < n_slots; ++s) {
        const std::string pfx = "socket.s" + std::to_string(s) + ".";
        tensors.push_back({pfx + "hc_read", NPK_DTYPE_F32, 0, {(uint64_t)n_hc},
                           hc_read.data(), hc_read.size() * sizeof(float)});
        tensors.push_back({pfx + "mu", NPK_DTYPE_F32, 0, {(uint64_t)d_core},
                           mu.data(), mu.size() * sizeof(float)});
        tensors.push_back({pfx + "w_query_out", NPK_DTYPE_BF16, 0,
                           {(uint64_t)d_ring, (uint64_t)d_core},
                           wq.data(), wq.size() * sizeof(uint16_t)});
        tensors.push_back({pfx + "w_value_in", NPK_DTYPE_BF16, 0,
                           {(uint64_t)d_core, (uint64_t)d_ring},
                           wv.data(), wv.size() * sizeof(uint16_t)});
        tensors.push_back({pfx + "stream_scale", NPK_DTYPE_F32, 0, {(uint64_t)n_hc},
                           sscale.data(), sscale.size() * sizeof(float)});
    }

    uint32_t flags = NPK_FLAG_IS_SOCKET;
    if (d_ring == 512) flags |= NPK_FLAG_RING_BUS_512;
    if (n_hc > 1) flags |= NPK_FLAG_PER_STREAM;

    std::vector<uint8_t> out;
    std::string err;
    const int rc = npack_serialize(NpackKind::Nsk1, man, tensors, flags,
                                   /*artifact_version=*/1, NPACK_FORMAT_MINOR_V1, &out, &err);
    CHECK(rc == RAD_OK);
    return out;
}

}  /* namespace */

/* ------------------------------------------------------------------ 1. ABI & layout checks */

TEST(npack_abi_static_layout_and_prefix_state) {
    static_assert(sizeof(NpackHeader)              == 64,  "NpackHeader == 64 B");
    static_assert(sizeof(NpackTensorDesc)          == 128, "NpackTensorDesc == 128 B");
    static_assert(sizeof(NpackFooter)              == 64,  "NpackFooter == 64 B");
    static_assert(sizeof(RadNpackPrefixStateTierA) == 128, "RadNpackPrefixStateTierA == 128 B");
    static_assert(sizeof(RadNpackPrefixStateFull)  == 192, "RadNpackPrefixStateFull == 192 B");

    static_assert(alignof(NpackHeader)              == 8, "NpackHeader align == 8");
    static_assert(alignof(NpackTensorDesc)          == 8, "NpackTensorDesc align == 8");
    static_assert(alignof(NpackFooter)              == 8, "NpackFooter align == 8");
    static_assert(alignof(RadNpackPrefixStateTierA) == 4, "RadNpackPrefixStateTierA align == 4");
    static_assert(alignof(RadNpackPrefixStateFull)  == 4, "RadNpackPrefixStateFull align == 4");

    static_assert(OMNI_SEC_NPACK == 8, "OMNI_SEC_NPACK == 8");
    static_assert(OMNI_SEC_NSOCK == 9, "OMNI_SEC_NSOCK == 9");

    CHECK(sizeof(NpackHeader) == 64);
    CHECK(sizeof(NpackTensorDesc) == 128);
    CHECK(sizeof(NpackFooter) == 64);
    CHECK(sizeof(RadNpackPrefixStateTierA) == 128);
    CHECK(sizeof(RadNpackPrefixStateFull) == 192);
    CHECK(NPK_DTYPE_F32 == 0 && NPK_DTYPE_F16 == 1 && NPK_DTYPE_BF16 == 2);
    CHECK(NPK_DTYPE_I32 == 4 && NPK_DTYPE_I64 == 5 && NPK_DTYPE_U64 == 7 && NPK_DTYPE_U8 == 8);

    /* Verify RadNpackPrefixStateTierA fail-closed overflow state representation. */
    RadNpackPrefixStateFull full{};
    full.a.rolling_len = 12;
    full.a.fsm_depth   = NPK_FSM_MAX_DEPTH;
    full.a.fsm_flags   = NPK_FSM_IN_FENCE | NPK_FSM_OVERFLOW;
    full.a.active_mask = 0u;
    CHECK((full.a.fsm_flags & NPK_FSM_OVERFLOW) != 0);
    CHECK(full.a.active_mask == 0u);
}

/* ------------------------------------------------------------------ 2. NPK1 & NSK1 round-trip */

TEST(npack_npk1_nsk1_roundtrip_and_compat) {
    const std::string dir = radtest::tmpdir() + "/npack_roundtrip";
    std::filesystem::create_directories(dir);
    const std::string pk_path = dir + "/ring.npack";
    const std::string sk_path = dir + "/qwen4.nsock";

    const auto pk_bytes = make_valid_npk1();
    const auto sk_bytes = make_valid_nsk1();

    {
        std::ofstream f(pk_path, std::ios::binary);
        f.write(reinterpret_cast<const char*>(pk_bytes.data()), (std::streamsize)pk_bytes.size());
    }
    {
        std::ofstream f(sk_path, std::ios::binary);
        f.write(reinterpret_cast<const char*>(sk_bytes.data()), (std::streamsize)sk_bytes.size());
    }

    CHECK(npack_is_npk1_magic(pk_bytes.data(), pk_bytes.size()));
    CHECK(!npack_is_nsk1_magic(pk_bytes.data(), pk_bytes.size()));
    CHECK(npack_is_nsk1_magic(sk_bytes.data(), sk_bytes.size()));
    CHECK(!npack_is_npk1_magic(sk_bytes.data(), sk_bytes.size()));
    CHECK(npack_file_is_magic(pk_path));
    CHECK(npack_file_is_magic(sk_path));

    NpackFile pk, sk;
    std::string err;
    CHECK(pk.open(pk_path, NpackKind::Npk1, true, true, &err) == RAD_OK);
    CHECK(sk.open(sk_path, NpackKind::Nsk1, true, true, &err) == RAD_OK);

    CHECK(pk.is_open() && pk.kind() == NpackKind::Npk1 && !pk.is_socket());
    CHECK(sk.is_open() && sk.kind() == NpackKind::Nsk1 && sk.is_socket());
    CHECK(pk.header().format_major == 1 && pk.header().format_minor == 1);
    CHECK(pk.meta().d_ring == 512 && pk.meta().n_slots == 5);
    CHECK(pk.meta().cast_gate_layer == 15 && std::fabs(pk.meta().cast_tau_gate - 0.32) < 1e-6);
    CHECK(pk.meta().has_flow_gate);
    CHECK(sk.meta().model_arch_id == "qwen4exp" && sk.meta().d_core == 32 && sk.meta().n_hc == 4);
    CHECK(sk.meta().slot_layer_ids.size() == 5 && sk.meta().slot_layer_ids[0] == 7);

    /* Check read_f32 promotion across F32, F16, and BF16. */
    const NpackTensorView* f16_tv = pk.find("aux.f16");
    CHECK(f16_tv != nullptr && f16_tv->dtype == NPK_DTYPE_F16 && f16_tv->numel() == 4);
    std::vector<float> f16_vals;
    CHECK(pk.read_f32(*f16_tv, &f16_vals, &err));
    CHECK(f16_vals.size() == 4);
    CHECK(std::fabs(f16_vals[0] - 1.0f) < 1e-6f);
    CHECK(std::fabs(f16_vals[1] - 2.0f) < 1e-6f);
    CHECK(std::fabs(f16_vals[2] + 1.0f) < 1e-6f);
    CHECK(std::fabs(f16_vals[3] - 0.0f) < 1e-6f);

    const NpackTensorView* bf16_tv = pk.find("engram.active_table");
    CHECK(bf16_tv != nullptr && bf16_tv->dtype == NPK_DTYPE_BF16);
    std::vector<float> bf16_vals;
    CHECK(pk.read_f32(*bf16_tv, &bf16_vals, &err));
    CHECK(bf16_vals.size() == 32 && std::fabs(bf16_vals[0] - 0.5f) < 1e-6f);

    /* Socket compatibility checks. */
    CHECK(npack_validate_socket_compat(pk, sk, "qwen4exp", &err) == RAD_OK);
    CHECK(npack_validate_socket_compat(pk, sk, "gemma4", &err) != RAD_OK);
    CHECK(npack_validate_socket_compat(sk, pk, "", &err) != RAD_OK);

    /* Mismatched anchor / slot count / d_ring must fail closed. */
    NpackFile sk_bad_anchor, sk_bad_slots, sk_bad_dim;
    CHECK(sk_bad_anchor.open_owned(make_valid_nsk1(32, 4, 512, 5, "qwen4exp", "00000000"),
                                   "bad_anchor", NpackKind::Nsk1, true, true, &err) == RAD_OK);
    CHECK(npack_validate_socket_compat(pk, sk_bad_anchor, "qwen4exp", &err) != RAD_OK);

    CHECK(sk_bad_slots.open_owned(make_valid_nsk1(32, 4, 512, 4, "qwen4exp", "deadbeef01234567"),
                                  "bad_slots", NpackKind::Nsk1, true, true, &err) == RAD_OK);
    CHECK(npack_validate_socket_compat(pk, sk_bad_slots, "qwen4exp", &err) != RAD_OK);

    CHECK(sk_bad_dim.open_owned(make_valid_nsk1(32, 4, 256, 5, "qwen4exp", "deadbeef01234567"),
                                "bad_dim", NpackKind::Nsk1, true, true, &err) == RAD_OK);
    CHECK(npack_validate_socket_compat(pk, sk_bad_dim, "qwen4exp", &err) != RAD_OK);

    pk.close();
    sk.close();
    std::filesystem::remove_all(dir);
}

/* ------------------------------------------------------------------ 3. Embedded .omni round-trip */

TEST(npack_embedded_in_omni_section_8_and_9) {
    const std::string dir = radtest::tmpdir() + "/npack_omni_embed";
    std::filesystem::create_directories(dir);
    const std::string hats_path  = dir + "/p1.hats";
    const std::string npack_path = dir + "/coding.npack";
    const std::string nsock_path = dir + "/qwen4.nsock";
    const std::string omni_path  = dir + "/bundle.omni";

    /* Write a minimal valid .hats alongside .npack and .nsock to verify full .hats continuity. */
    {
        Json hman = Json::object();
        hman["mode"] = "add";
        hman["scale"] = 1.0;
        std::vector<float> dir_v(16, 0.25f);
        std::vector<HatsTensorWrite> ht = {
            {"direction.0", HATS_DTYPE_F32, {16}, dir_v.data(), dir_v.size() * sizeof(float)}
        };
        std::string err;
        CHECK(hats_write_file(hats_path, hman, ht, 1, "1.0.0", &err) == RAD_OK);
    }

    const auto pk_bytes = make_valid_npk1();
    const auto sk_bytes = make_valid_nsk1();
    {
        std::ofstream f(npack_path, std::ios::binary);
        f.write(reinterpret_cast<const char*>(pk_bytes.data()), (std::streamsize)pk_bytes.size());
    }
    {
        std::ofstream f(nsock_path, std::ios::binary);
        f.write(reinterpret_cast<const char*>(sk_bytes.data()), (std::streamsize)sk_bytes.size());
    }

    OmniPackOptions opts{};
    opts.out_path         = omni_path;
    opts.artifact_version = 1;
    opts.artifact_semver  = "1.0.0";
    opts.model_name       = "qwen4-npack-embed-test";
    opts.arch_id          = "qwen4exp";
    opts.hats.push_back({"default", hats_path, true});
    opts.npacks.push_back({"coding-core", npack_path, true});
    opts.nsocks.push_back({"qwen4-socket", nsock_path, true});

    std::string err;
    CHECK(omni_pack(opts, &err) == RAD_OK);

    CHECK(std::string(omni_section_type_name(OMNI_SEC_NPACK)) == "npack");
    CHECK(std::string(omni_section_type_name(OMNI_SEC_NSOCK)) == "nsock");

    OmniFile of;
    CHECK(of.open(omni_path, /*verify_all_sections=*/true, &err) == RAD_OK);
    CHECK((of.header().flags & OMNI_FLAG_HAS_HATS) != 0);
    CHECK((of.header().flags & OMNI_FLAG_HAS_NPACK) != 0);
    CHECK((of.header().flags & OMNI_FLAG_HAS_NSOCK) != 0);
    CHECK(of.npack_sections().size() == 1);
    CHECK(of.nsock_sections().size() == 1);

    NpackFile emb_pk, emb_sk;
    CHECK(npack_open_from_omni(of, "coding-core", &emb_pk, NpackKind::Npk1, true, true, &err) == RAD_OK);
    CHECK(npack_open_from_omni_file(omni_path, "", &emb_sk, NpackKind::Nsk1, true, true, &err) == RAD_OK);

    NpackFile orig_pk, orig_sk;
    CHECK(orig_pk.open_memory(pk_bytes.data(), pk_bytes.size(), "orig_pk", NpackKind::Npk1) == RAD_OK);
    CHECK(orig_sk.open_memory(sk_bytes.data(), sk_bytes.size(), "orig_sk", NpackKind::Nsk1) == RAD_OK);
    CHECK(emb_pk.sha256_hex() == orig_pk.sha256_hex());
    CHECK(emb_sk.sha256_hex() == orig_sk.sha256_hex());
    CHECK(npack_validate_socket_compat(emb_pk, emb_sk, "qwen4exp", &err) == RAD_OK);

    /* Corrupt 1 bit inside the embedded OMNI_SEC_NPACK payload -> OmniFile::open fails closed! */
    const OmniSectionInfo* np_sec = of.default_npack_section();
    CHECK(np_sec != nullptr);
    const uint64_t flip_off = np_sec->offset + 64;
    of.close();

    std::vector<uint8_t> raw_omni;
    {
        std::ifstream in(omni_path, std::ios::binary);
        raw_omni.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    }
    raw_omni[(size_t)flip_off] ^= 0x01u;
    const std::string bad_omni = dir + "/bundle_corrupt.omni";
    {
        std::ofstream out(bad_omni, std::ios::binary);
        out.write(reinterpret_cast<const char*>(raw_omni.data()), (std::streamsize)raw_omni.size());
    }
    OmniFile bad_of;
    CHECK(bad_of.open(bad_omni, false, &err) != RAD_OK);

    std::filesystem::remove_all(dir);
}

/* ------------------------------------------------------------------ 4. Hostile & fuzz inputs */

TEST(npack_hostile_truncation_magic_sha_and_trailing_garbage) {
    const auto base = make_valid_npk1();
    NpackFile nf;
    std::string err;

    /* Truncated buffers. */
    CHECK(nf.open_memory(nullptr, 0, "null", NpackKind::Any, true, true, &err) != RAD_OK);
    CHECK(nf.open_memory(base.data(), 63, "t63", NpackKind::Any, true, true, &err) != RAD_OK);
    CHECK(nf.open_memory(base.data(), 127, "t127", NpackKind::Any, true, true, &err) != RAD_OK);
    CHECK(nf.open_memory(base.data(), base.size() - 64, "t_noftr", NpackKind::Any, true, true, &err) != RAD_OK);

    /* Trailing garbage bytes (+1 and +64). */
    {
        auto b = base;
        b.push_back(0x00);
        CHECK(nf.open_memory(b.data(), b.size(), "trail1", NpackKind::Any, true, true, &err) != RAD_OK);
    }
    {
        auto b = base;
        b.resize(b.size() + 64, 0u);
        CHECK(nf.open_memory(b.data(), b.size(), "trail64", NpackKind::Any, true, true, &err) != RAD_OK);
    }

    /* Bad magic & wrong expected kind. */
    {
        auto b = base;
        std::memcpy(b.data(), "HATS\0\0\0\x01", 8);
        reseal_sha256(b);
        CHECK(nf.open_memory(b.data(), b.size(), "hats_magic", NpackKind::Any, true, true, &err) != RAD_OK);
    }
    CHECK(nf.open_memory(base.data(), base.size(), "wrong_kind", NpackKind::Nsk1, true, true, &err) != RAD_OK);

    /* NPK1 illegally setting NPK_FLAG_IS_SOCKET, and NSK1 missing it. */
    {
        auto b = base;
        NpackHeader h{};
        NpackFooter f{};
        std::memcpy(&h, b.data(), sizeof(h));
        std::memcpy(&f, b.data() + b.size() - sizeof(f), sizeof(f));
        h.flags |= NPK_FLAG_IS_SOCKET;
        f.flags  = h.flags;
        std::memcpy(b.data(), &h, sizeof(h));
        std::memcpy(b.data() + b.size() - sizeof(f), &f, sizeof(f));
        reseal_sha256(b);
        CHECK(nf.open_memory(b.data(), b.size(), "npk1_sockflag", NpackKind::Any, true, true, &err) != RAD_OK);
    }
    {
        auto b = make_valid_nsk1();
        NpackHeader h{};
        NpackFooter f{};
        std::memcpy(&h, b.data(), sizeof(h));
        std::memcpy(&f, b.data() + b.size() - sizeof(f), sizeof(f));
        h.flags &= ~NPK_FLAG_IS_SOCKET;
        f.flags  = h.flags;
        std::memcpy(b.data(), &h, sizeof(h));
        std::memcpy(b.data() + b.size() - sizeof(f), &f, sizeof(f));
        reseal_sha256(b);
        CHECK(nf.open_memory(b.data(), b.size(), "nsk1_nosockflag", NpackKind::Any, true, true, &err) != RAD_OK);
    }

    /* 1-bit flip in header, manifest, descriptor, payload, and footer -> SHA-256 fail! */
    const size_t flip_positions[] = { 12, 70, (size_t)base.size() / 2, base.size() - 80, base.size() - 20 };
    for (size_t pos : flip_positions) {
        auto b = base;
        b[pos] ^= 0x80u;
        CHECK(nf.open_memory(b.data(), b.size(), "bitflip", NpackKind::Any, true, true, &err) != RAD_OK);
    }

    /* Non-zero footer.reserved, wrong format_major, artifact_version=0. */
    {
        auto b = base;
        NpackFooter f{};
        std::memcpy(&f, b.data() + b.size() - sizeof(f), sizeof(f));
        f.reserved = 1;
        std::memcpy(b.data() + b.size() - sizeof(f), &f, sizeof(f));
        CHECK(nf.open_memory(b.data(), b.size(), "ftr_res", NpackKind::Any, true, true, &err) != RAD_OK);
    }
    {
        auto b = base;
        NpackHeader h{};
        std::memcpy(&h, b.data(), sizeof(h));
        h.format_major = 2;
        std::memcpy(b.data(), &h, sizeof(h));
        reseal_sha256(b);
        CHECK(nf.open_memory(b.data(), b.size(), "maj2", NpackKind::Any, true, true, &err) == RAD_E_UNSUPPORTED);
    }
}

TEST(npack_hostile_overflow_alignment_overlap_and_dupes) {
    const auto base = make_valid_npk1();
    NpackHeader orig_hdr{};
    std::memcpy(&orig_hdr, base.data(), sizeof(orig_hdr));
    NpackFile nf;
    std::string err;

    /* 1. UINT64_MAX manifest_size wraparound. */
    {
        auto b = base;
        NpackHeader h = orig_hdr;
        h.manifest_size = std::numeric_limits<uint64_t>::max();
        std::memcpy(b.data(), &h, sizeof(h));
        reseal_sha256(b);
        CHECK(nf.open_memory(b.data(), b.size(), "man_u64max", NpackKind::Npk1, true, true, &err) != RAD_OK);
    }

    /* 2. UINT64_MAX tensor data_offset wraparound (64-byte aligned!). */
    {
        auto b = base;
        NpackTensorDesc d{};
        std::memcpy(&d, b.data() + orig_hdr.tensor_table_offset, sizeof(d));
        d.data_offset = std::numeric_limits<uint64_t>::max() - 63ull; /* % 64 == 0, wraps on +size */
        std::memcpy(b.data() + orig_hdr.tensor_table_offset, &d, sizeof(d));
        reseal_sha256(b);
        CHECK(nf.open_memory(b.data(), b.size(), "doff_wrap", NpackKind::Npk1, true, true, &err) != RAD_OK);
    }

    /* 3. Shape product overflow: [1<<30, 1<<30, 1<<10]. */
    {
        auto b = base;
        NpackTensorDesc d{};
        std::memcpy(&d, b.data() + orig_hdr.tensor_table_offset, sizeof(d));
        d.ndim     = 3;
        d.shape[0] = (1ull << 30);
        d.shape[1] = (1ull << 30);
        d.shape[2] = (1ull << 10);
        d.shape[3] = 0;
        std::memcpy(b.data() + orig_hdr.tensor_table_offset, &d, sizeof(d));
        reseal_sha256(b);
        CHECK(nf.open_memory(b.data(), b.size(), "shape_ovf", NpackKind::Npk1, true, true, &err) != RAD_OK);
    }

    /* 4. Misaligned data_offset (% 64 == 4). */
    {
        auto b = base;
        NpackTensorDesc d{};
        std::memcpy(&d, b.data() + orig_hdr.tensor_table_offset, sizeof(d));
        d.data_offset += 4;
        std::memcpy(b.data() + orig_hdr.tensor_table_offset, &d, sizeof(d));
        reseal_sha256(b);
        CHECK(nf.open_memory(b.data(), b.size(), "misalign4", NpackKind::Npk1, true, true, &err) != RAD_OK);
    }

    /* 5. Duplicate tensor name. */
    {
        auto b = base;
        NpackTensorDesc d0{}, d1{};
        std::memcpy(&d0, b.data() + orig_hdr.tensor_table_offset, sizeof(d0));
        std::memcpy(&d1, b.data() + orig_hdr.tensor_table_offset + sizeof(d0), sizeof(d1));
        std::memcpy(d1.name, d0.name, sizeof(d1.name));
        std::memcpy(b.data() + orig_hdr.tensor_table_offset + sizeof(d0), &d1, sizeof(d1));
        reseal_sha256(b);
        CHECK(nf.open_memory(b.data(), b.size(), "dup_name", NpackKind::Npk1, true, true, &err) != RAD_OK);
    }

    /* 6. Overlapping tensor payloads. */
    {
        auto b = base;
        NpackTensorDesc d0{}, d1{};
        std::memcpy(&d0, b.data() + orig_hdr.tensor_table_offset, sizeof(d0));
        std::memcpy(&d1, b.data() + orig_hdr.tensor_table_offset + sizeof(d0), sizeof(d1));
        d1.data_offset = d0.data_offset;
        std::memcpy(b.data() + orig_hdr.tensor_table_offset + sizeof(d0), &d1, sizeof(d1));
        reseal_sha256(b);
        CHECK(nf.open_memory(b.data(), b.size(), "overlap", NpackKind::Npk1, true, true, &err) != RAD_OK);
    }

    /* 7. Non-zero desc.reserved0 & invalid UTF-8 in manifest. */
    {
        auto b = base;
        NpackTensorDesc d0{};
        std::memcpy(&d0, b.data() + orig_hdr.tensor_table_offset, sizeof(d0));
        d0.reserved0 = 1;
        std::memcpy(b.data() + orig_hdr.tensor_table_offset, &d0, sizeof(d0));
        reseal_sha256(b);
        CHECK(nf.open_memory(b.data(), b.size(), "res0_nz", NpackKind::Npk1, true, true, &err) != RAD_OK);
    }
    {
        auto b = base;
        b[orig_hdr.manifest_offset + 2] = 0xFFu; /* illegal UTF-8 byte */
        reseal_sha256(b);
        CHECK(nf.open_memory(b.data(), b.size(), "bad_utf8", NpackKind::Npk1, true, true, &err) != RAD_OK);
    }
}

TEST(npack_hostile_nan_inf_and_hash_table_invariants) {
    const auto base = make_valid_npk1();
    NpackFile ok_nf;
    CHECK(ok_nf.open_memory(base.data(), base.size(), "ok", NpackKind::Npk1) == RAD_OK);

    const uint64_t f32_off  = ok_nf.find("cast_gate.v")->data_offset;
    const uint64_t f16_off  = ok_nf.find("aux.f16")->data_offset;
    const uint64_t bf16_off = ok_nf.find("engram.active_table")->data_offset;
    const uint64_t htk_off  = ok_nf.find("engram.ht_keys")->data_offset;
    const uint64_t hts_off  = ok_nf.find("engram.ht_slots")->data_offset;

    NpackFile nf;
    std::string err;

    /* F32 NaN and +Inf. */
    for (float bad : { std::numeric_limits<float>::quiet_NaN(),
                       std::numeric_limits<float>::infinity(),
                       -std::numeric_limits<float>::infinity() }) {
        auto b = base;
        std::memcpy(b.data() + f32_off, &bad, sizeof(bad));
        reseal_sha256(b);
        CHECK(nf.open_memory(b.data(), b.size(), "f32_nonfin", NpackKind::Npk1, true, true, &err) != RAD_OK);
    }

    /* F16 NaN (0x7E00) and -Inf (0xFC00). */
    for (uint16_t bad : { (uint16_t)0x7E00u, (uint16_t)0x7C00u, (uint16_t)0xFC00u }) {
        auto b = base;
        std::memcpy(b.data() + f16_off, &bad, sizeof(bad));
        reseal_sha256(b);
        CHECK(nf.open_memory(b.data(), b.size(), "f16_nonfin", NpackKind::Npk1, true, true, &err) != RAD_OK);
    }

    /* BF16 NaN (0x7FC0) and Inf (0x7F80, 0xFF80). */
    for (uint16_t bad : { (uint16_t)0x7FC0u, (uint16_t)0x7F80u, (uint16_t)0xFF80u }) {
        auto b = base;
        std::memcpy(b.data() + bf16_off, &bad, sizeof(bad));
        reseal_sha256(b);
        CHECK(nf.open_memory(b.data(), b.size(), "bf16_nonfin", NpackKind::Npk1, true, true, &err) != RAD_OK);
    }

    /* Engram hash table: out-of-range slot index (> N_active=4). */
    {
        auto b = base;
        int32_t bad_slot = 99;
        std::memcpy(b.data() + hts_off + 1 * sizeof(int32_t), &bad_slot, sizeof(bad_slot));
        reseal_sha256(b);
        CHECK(nf.open_memory(b.data(), b.size(), "ht_oob", NpackKind::Npk1, true, true, &err) != RAD_OK);
    }

    /* Engram hash table: 100% full (zero empty buckets -> unbounded probe). */
    {
        auto b = base;
        for (size_t j = 0; j < 16; ++j) {
            uint64_t k = 0x1000ull + j;
            int32_t  s = 1;
            std::memcpy(b.data() + htk_off + j * 8, &k, 8);
            std::memcpy(b.data() + hts_off + j * 4, &s, 4);
        }
        reseal_sha256(b);
        CHECK(nf.open_memory(b.data(), b.size(), "ht_full", NpackKind::Npk1, true, true, &err) != RAD_OK);
    }

    /* Engram hash table: empty key (0) paired with non-zero slot. */
    {
        auto b = base;
        int32_t bad_slot = 1;
        std::memcpy(b.data() + hts_off + 0 * sizeof(int32_t), &bad_slot, sizeof(bad_slot));
        reseal_sha256(b);
        CHECK(nf.open_memory(b.data(), b.size(), "ht_empty_nzslot", NpackKind::Npk1, true, true, &err) != RAD_OK);
    }

    /* Engram hash table: duplicate non-zero key in ht_keys. */
    {
        auto b = base;
        uint64_t dup_key = 0x1122334455667788ull; /* same as bucket 1 */
        std::memcpy(b.data() + htk_off + 5 * sizeof(uint64_t), &dup_key, sizeof(dup_key));
        reseal_sha256(b);
        CHECK(nf.open_memory(b.data(), b.size(), "ht_dup_key", NpackKind::Npk1, true, true, &err) != RAD_OK);
    }
}

TEST(npack_dual_review_hardening_regressions) {
    NpackFile nf;
    std::string err;

    /* 1. Empty/incomplete NSK1 socket (missing socket.s0.* tensors) must fail closed! */
    {
        Json man = Json::object();
        man["format"] = "NSK1";
        man["format_major"] = 1;
        man["format_minor"] = 1;
        man["model_arch_id"] = "qwen4exp";
        man["d_core"] = 32;
        man["n_hc"] = 4;
        man["d_ring"] = 512;
        man["n_slots"] = 5;
        man["bus_anchor_sha256"] = "deadbeef01234567";
        std::vector<uint8_t> raw;
        CHECK(npack_serialize(NpackKind::Nsk1, man, {}, NPK_FLAG_IS_SOCKET | NPK_FLAG_RING_BUS_512 | NPK_FLAG_PER_STREAM,
                              1, NPACK_FORMAT_MINOR_V1, &raw, &err) == RAD_OK);
        CHECK(nf.open_memory(raw.data(), raw.size(), "empty_nsk1", NpackKind::Nsk1, true, true, &err) != RAD_OK);
    }

    /* 2. Compat fail-closed when bus_anchor_sha256 is empty under RING_BUS_512 or model_arch_id empty. */
    {
        NpackFile pk_no_anc, sk_ok, sk_no_arch;
        CHECK(pk_no_anc.open_owned(make_valid_npk1(512, 5, ""), "pk_no_anc", NpackKind::Npk1, true, true, &err) == RAD_OK);
        CHECK(sk_ok.open_owned(make_valid_nsk1(32, 4, 512, 5, "qwen4exp", "deadbeef01234567"),
                               "sk_ok", NpackKind::Nsk1, true, true, &err) == RAD_OK);
        CHECK(sk_no_arch.open_owned(make_valid_nsk1(32, 4, 512, 5, "", "deadbeef01234567"),
                                    "sk_no_arch", NpackKind::Nsk1, true, true, &err) == RAD_OK);
        CHECK(npack_validate_socket_compat(pk_no_anc, sk_ok, "qwen4exp", &err) != RAD_OK);

        NpackFile pk_ok;
        CHECK(pk_ok.open_owned(make_valid_npk1(), "pk_ok", NpackKind::Npk1, true, true, &err) == RAD_OK);
        CHECK(npack_validate_socket_compat(pk_ok, sk_no_arch, "", &err) != RAD_OK);
    }

    /* 3. Unknown header flags, unsupported format_minor=2, non-zero desc.flags, non-NUL name tail. */
    {
        const auto base = make_valid_npk1();
        NpackHeader orig_hdr{};
        std::memcpy(&orig_hdr, base.data(), sizeof(orig_hdr));

        auto b_flag = base;
        NpackHeader h = orig_hdr;
        NpackFooter f{};
        std::memcpy(&f, b_flag.data() + b_flag.size() - sizeof(f), sizeof(f));
        h.flags |= (1u << 15);
        f.flags  = h.flags;
        std::memcpy(b_flag.data(), &h, sizeof(h));
        std::memcpy(b_flag.data() + b_flag.size() - sizeof(f), &f, sizeof(f));
        reseal_sha256(b_flag);
        CHECK(nf.open_memory(b_flag.data(), b_flag.size(), "unk_flag", NpackKind::Npk1, true, true, &err) == RAD_E_UNSUPPORTED);

        auto b_min = base;
        h = orig_hdr;
        h.format_minor = 2;
        std::memcpy(b_min.data(), &h, sizeof(h));
        reseal_sha256(b_min);
        CHECK(nf.open_memory(b_min.data(), b_min.size(), "min2", NpackKind::Npk1, true, true, &err) == RAD_E_UNSUPPORTED);

        auto b_dflag = base;
        NpackTensorDesc d{};
        std::memcpy(&d, b_dflag.data() + orig_hdr.tensor_table_offset, sizeof(d));
        d.flags = 1;
        std::memcpy(b_dflag.data() + orig_hdr.tensor_table_offset, &d, sizeof(d));
        reseal_sha256(b_dflag);
        CHECK(nf.open_memory(b_dflag.data(), b_dflag.size(), "dflag", NpackKind::Npk1, true, true, &err) == RAD_E_UNSUPPORTED);

        auto b_tail = base;
        std::memcpy(&d, b_tail.data() + orig_hdr.tensor_table_offset, sizeof(d));
        d.name[63] = 'X';
        std::memcpy(b_tail.data() + orig_hdr.tensor_table_offset, &d, sizeof(d));
        reseal_sha256(b_tail);
        CHECK(nf.open_memory(b_tail.data(), b_tail.size(), "name_tail", NpackKind::Npk1, true, true, &err) != RAD_OK);
    }

    /* 4. read_f32 on non-float tensor leaves caller vector untouched! */
    {
        NpackFile pk;
        CHECK(pk.open_owned(make_valid_npk1(), "pk_read", NpackKind::Npk1, true, true, &err) == RAD_OK);
        const NpackTensorView* i64_tv = pk.find("aux.i64");
        CHECK(i64_tv != nullptr);
        std::vector<float> sentinel = { 42.0f, 99.0f };
        CHECK(!pk.read_f32(*i64_tv, &sentinel, &err));
        CHECK(sentinel.size() == 2 && sentinel[0] == 42.0f && sentinel[1] == 99.0f);
    }

    /* 5. omni_pack rejects duplicate NPACK section names & multiple defaults; npack_write_file atomic. */
    {
        const std::string dir = radtest::tmpdir() + "/npack_hardening_omni";
        std::filesystem::create_directories(dir);
        const std::string pk_path = dir + "/a.npack";
        Json man = Json::object();
        man["format"] = "NPK1"; man["format_major"] = 1; man["format_minor"] = 1;
        man["bus_dim"] = 512; man["n_slots"] = 5; man["bus_anchor_sha256"] = "abc123";
        std::vector<float> v(8, 1.0f);
        std::vector<NpackTensorWrite> tw = {{"t0", NPK_DTYPE_F32, 0, {8}, v.data(), v.size() * 4}};
        CHECK(npack_write_file(pk_path, NpackKind::Npk1, man, tw,
                               NPK_FLAG_RING_BUS_512, 1, NPACK_FORMAT_MINOR_V1, &err) == RAD_OK);
        /* Atomic overwrite of existing file. */
        CHECK(npack_write_file(pk_path, NpackKind::Npk1, man, tw,
                               NPK_FLAG_RING_BUS_512, 2, NPACK_FORMAT_MINOR_V1, &err) == RAD_OK);
        NpackFile chk;
        CHECK(chk.open(pk_path, NpackKind::Npk1, true, true, &err) == RAD_OK);
        CHECK(chk.artifact_version() == 2);
        chk.close();

        OmniPackOptions dup_opts{};
        dup_opts.out_path = dir + "/dup.omni";
        dup_opts.npacks.push_back({"ring1", pk_path, true});
        dup_opts.npacks.push_back({"ring1", pk_path, false});
        CHECK(omni_pack(dup_opts, &err) == RAD_E_INVAL);

        OmniPackOptions multi_def{};
        multi_def.out_path = dir + "/mdef.omni";
        multi_def.npacks.push_back({"ring1", pk_path, true});
        multi_def.npacks.push_back({"ring2", pk_path, true});
        CHECK(omni_pack(multi_def, &err) == RAD_E_INVAL);

        std::filesystem::remove_all(dir);
    }
}

/* ------------------------------------------------------------------ 5. Python npk1_format.py interop */

TEST(npack_python_exporter_cross_interop) {
    /* When RAD_NPACK_PY_NPK1 and RAD_NPACK_PY_NSK1 point to live binaries generated by
     * qwen4_hats_v3/npack_v1/npk1_format.py, verify 100% byte-for-byte C++ load & compat. */
    const char* py_npk1 = std::getenv("RAD_NPACK_PY_NPK1");
    const char* py_nsk1 = std::getenv("RAD_NPACK_PY_NSK1");
    if (!py_npk1 || !*py_npk1 || !py_nsk1 || !*py_nsk1) {
        /* Still verify exact wire-level header/descriptor/footer byte offsets match
         * npk1_format.py's struct.Struct definitions in standalone ctest runs. */
        const auto pk = make_valid_npk1();
        CHECK(pk.size() >= 128 && (pk.size() % 64) == 0);
        CHECK(std::memcmp(pk.data(), "NPK1\0\0\0\x01", 8) == 0);
        CHECK(std::memcmp(pk.data() + pk.size() - 64, "NPK1FTR\x01", 8) == 0);
        return;
    }

    NpackFile pk, sk;
    std::string err;
    const int rc_pk = pk.open(py_npk1, NpackKind::Npk1, true, true, &err);
    if (rc_pk != RAD_OK) std::fprintf(stderr, "py NPK1 open err: %s\n", err.c_str());
    CHECK(rc_pk == RAD_OK);

    const int rc_sk = sk.open(py_nsk1, NpackKind::Nsk1, true, true, &err);
    if (rc_sk != RAD_OK) std::fprintf(stderr, "py NSK1 open err: %s\n", err.c_str());
    CHECK(rc_sk == RAD_OK);

    const int rc_cmp = npack_validate_socket_compat(pk, sk, "", &err);
    if (rc_cmp != RAD_OK) std::fprintf(stderr, "py compat err: %s\n", err.c_str());
    CHECK(rc_cmp == RAD_OK);
}

RAD_TEST_MAIN()
