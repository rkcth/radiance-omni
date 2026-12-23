/* hats_omni_test.cpp -- Native C++ .hats v1.0 (with built-in auto_refusal) and .omni v1.0
 * zero-copy container unit tests, including cross-loading real Python-written .hats bundles.
 */
#include "rad_test.h"

#include "cvec.h"
#include "format/crypto_hash.h"
#include "format/hats.h"
#include "format/omni.h"
#include "format/radfile.h"
#include "rad_core.h"
#include "../arch/common/rad_block_hc.h"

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

/* Build a minimal synthetic CAST .hats v1.0 bundle (optionally with embedded auto_refusal). */
void write_synth_cast_hats(const std::string& path, int64_t D, int64_t R, int64_t E,
                           int router_layer, int first_l, int last_l,
                           uint32_t art_ver, bool with_auto_refusal, int ar_cond_l = 3,
                           int ar_first = 4, int ar_last = 6) {
    Json man = Json::object();
    man["mode"]       = "cast";
    man["scale"]      = 1.0;
    man["model_hint"] = "gemma4";
    man["hc_streams"] = 1;
    man["per_stream"] = false;
    man["layer_range"] = Json::array({ first_l, last_l });

    Json cj = Json::object();
    cj["router_layer"] = router_layer;
    cj["n_routes"]     = R;
    cj["n_experts"]    = E;
    Json rnames = Json::array(), enames = Json::array(), rbias = Json::array(), rmap = Json::array();
    for (int64_t r = 0; r < R; ++r) {
        rnames.push_back("route_" + std::to_string(r));
        rbias.push_back(0.01 * (double)r);
        int64_t ex = (r < E) ? r : -1;
        rmap.push_back(Json::array({ ex, ex, ex }));
    }
    for (int64_t e = 0; e < E; ++e) enames.push_back("expert_" + std::to_string(e));
    cj["route_names"]  = rnames;
    cj["expert_names"] = enames;
    cj["router_bias"]  = rbias;
    cj["route_map"]    = rmap;
    cj["think_after"]  = 16;
    cj["min_margin"]   = 0.05;
    cj["ood_max_dist"] = 0.75;
    cj["ood_whiten_mode"] = "diag_inv_std";
    Json trn = Json::array();
    for (int64_t r = 0; r < R; ++r) trn.push_back(r == 1 ? 3 : 1);
    cj["ttc_route_n"] = trn;
    man["cast"] = cj;

    std::vector<float> r_mu((size_t)D, 0.25f);
    std::vector<float> r_w((size_t)(R * D), 0.0f);
    for (int64_t r = 0; r < R; ++r) r_w[(size_t)(r * D + (r % D))] = 1.0f;
    std::vector<float> r_ood_basis((size_t)(4 * D), 0.0f);
    for (int64_t k = 0; k < 4; ++k) r_ood_basis[(size_t)(k * D + k)] = 1.0f;
    std::vector<float> r_ood_whiten((size_t)D, 1.5f);

    std::vector<std::vector<float>> dir_bufs;
    std::vector<HatsTensorWrite> tensors;
    tensors.push_back({ "router.mu", HATS_DTYPE_F32, { (uint64_t)D },
                        r_mu.data(), r_mu.size() * sizeof(float) });
    tensors.push_back({ "router.w", HATS_DTYPE_F32, { (uint64_t)R, (uint64_t)D },
                        r_w.data(), r_w.size() * sizeof(float) });
    tensors.push_back({ "router.ood_basis", HATS_DTYPE_F32, { 4u, (uint64_t)D },
                        r_ood_basis.data(), r_ood_basis.size() * sizeof(float) });
    tensors.push_back({ "router.ood_whiten", HATS_DTYPE_F32, { (uint64_t)D },
                        r_ood_whiten.data(), r_ood_whiten.size() * sizeof(float) });

    dir_bufs.reserve((size_t)(last_l - first_l + 1));
    for (int l = first_l; l <= last_l; ++l) {
        std::vector<float> d((size_t)(E * D), 0.0f);
        for (int64_t e = 0; e < E; ++e) d[(size_t)(e * D + ((l + e) % D))] = 1.0f;
        dir_bufs.push_back(std::move(d));
        tensors.push_back({ "direction." + std::to_string(l), HATS_DTYPE_F32,
                            { (uint64_t)E, (uint64_t)D },
                            dir_bufs.back().data(), dir_bufs.back().size() * sizeof(float) });
    }

    std::vector<float> ref_w, ref_mu;
    std::vector<std::vector<float>> ref_dirs;
    if (with_auto_refusal) {
        Json ar = Json::object();
        ar["enabled"]         = true;
        ar["condition_layer"] = ar_cond_l;
        ar["threshold"]       = 0.22;
        ar["invert"]          = false;
        ar["scale"]           = 1.25;
        ar["first_layer"]     = ar_first;
        ar["last_layer"]      = ar_last;
        ar["has_mu"]          = true;
        man["auto_refusal"]   = ar;

        ref_w.assign((size_t)D, 0.0f);
        ref_w[0] = 3.0f; ref_w[1] = 4.0f; /* norm 5 -> loader normalizes to unit */
        ref_mu.assign((size_t)D, 0.125f);
        tensors.push_back({ "refusal.condition.w", HATS_DTYPE_F32, { (uint64_t)D },
                            ref_w.data(), ref_w.size() * sizeof(float) });
        tensors.push_back({ "refusal.condition.mu", HATS_DTYPE_F32, { (uint64_t)D },
                            ref_mu.data(), ref_mu.size() * sizeof(float) });
        ref_dirs.reserve((size_t)(ar_last - ar_first + 1));
        for (int l = ar_first; l <= ar_last; ++l) {
            std::vector<float> rd((size_t)D, 0.0f);
            rd[(size_t)(l % D)] = 1.0f;
            ref_dirs.push_back(std::move(rd));
            tensors.push_back({ "refusal.dir." + std::to_string(l), HATS_DTYPE_F32,
                                { (uint64_t)D },
                                ref_dirs.back().data(), ref_dirs.back().size() * sizeof(float) });
        }
    }

    std::string err;
    const int rc = hats_write_file(path, man, tensors, art_ver,
                                   std::to_string(art_ver) + ".0.0", &err);
    CHECK(rc == RAD_OK);
}

void write_synth_add_hats(const std::string& path, int64_t D, int first_l, int last_l,
                          uint32_t art_ver, float val) {
    Json man = Json::object();
    man["mode"]        = "add";
    man["scale"]       = 0.75;
    man["model_hint"]  = "gemma4";
    man["layer_range"] = Json::array({ first_l, last_l });
    std::vector<std::vector<float>> bufs;
    std::vector<HatsTensorWrite> tensors;
    for (int l = first_l; l <= last_l; ++l) {
        std::vector<float> d((size_t)D, 0.0f);
        d[(size_t)(l % D)] = val;
        bufs.push_back(std::move(d));
        tensors.push_back({ "direction." + std::to_string(l), HATS_DTYPE_F32,
                            { (uint64_t)D }, bufs.back().data(), bufs.back().size() * sizeof(float) });
    }
    std::string err;
    CHECK(hats_write_file(path, man, tensors, art_ver, std::to_string(art_ver) + ".0.0", &err) == RAD_OK);
}

/* Write a minimal valid RAD2 container using RadWriter for zero-copy .omni WEIGHTS slice testing. */
void write_minimal_rad(const std::string& path, std::vector<float>* expected_weight) {
    RadWriter w;
    CHECK(w.begin(path.c_str()) == RAD_OK);
    w.set_arch("gemma4");
    w.set_model_name("tiny-omni-test");
    w.set_quant("bf16");
    w.set_created_by("hats_omni_test");
    w.meta_i("n_layers", 8);
    w.meta_i("n_embd", 16);
    w.meta_i("n_head", 2);
    w.meta_i("n_head_kv", 2);
    w.meta_i("head_dim", 8);
    w.meta_i("n_ff", 32);
    w.meta_i("n_vocab", 64);
    w.meta_i("n_ctx_train", 1024);

    expected_weight->resize(16 * 16);
    for (size_t i = 0; i < expected_weight->size(); ++i)
        (*expected_weight)[i] = (float)(i + 1) * 0.125f;

    RadWriter::Weight wt{};
    wt.name = "tok_embeddings.weight";
    wt.rank = 2;
    wt.shape[0] = 16;
    wt.shape[1] = 16;
    wt.enc = rad_enc_plain(RAD_F32);
    const void* planes[1] = { expected_weight->data() };
    CHECK(w.add_weight(wt, planes) >= 0);
    CHECK(w.finish() == RAD_OK);
}

std::string find_existing_file(const char* env_key, const std::vector<std::string>& cands) {
    if (env_key) {
        if (const char* v = std::getenv(env_key); v && *v && std::filesystem::is_regular_file(v))
            return std::string(v);
    }
    for (const auto& p : cands) {
        if (std::filesystem::is_regular_file(p)) return p;
    }
    return "";
}

}  /* namespace */

TEST(crypto_sha256_crc32_vectors) {
    const auto h_empty = sha256_bytes("", 0);
    CHECK(sha256_to_hex(h_empty.data()) ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    const auto h_abc = sha256_bytes("abc", 3);
    CHECK(sha256_to_hex(h_abc.data()) ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(crc32_ieee("123456789", 9) == 0xCBF43926u);
}

TEST(hats_roundtrip_cast_with_auto_refusal) {
    const std::string dir = radtest::tmpdir() + "/hats_ar";
    std::filesystem::create_directories(dir);
    const std::string p_ar  = dir + "/tiny-ar-v1.hats";
    const std::string p_no  = dir + "/tiny-noar-v1.hats";

    write_synth_cast_hats(p_ar, /*D=*/16, /*R=*/3, /*E=*/2, /*rl=*/3, /*first=*/4, /*last=*/6,
                          /*ver=*/1, /*with_auto_refusal=*/true, /*ar_cond=*/3, /*ar_f=*/4, /*ar_l=*/6);
    write_synth_cast_hats(p_no, /*D=*/16, /*R=*/3, /*E=*/2, /*rl=*/3, /*first=*/4, /*last=*/6,
                          /*ver=*/1, /*with_auto_refusal=*/false);

    ControlVector cv_ar, cv_no;
    std::string err;
    CHECK(control_vector_load(p_ar, "gemma4", 16, 8, &cv_ar, &err) == RAD_OK);
    CHECK(control_vector_load(p_no, "gemma4", 16, 8, &cv_no, &err) == RAD_OK);

    CHECK(cv_ar.artifact_version == 1u);
    CHECK(cv_ar.artifact_semver == "1.0.0");
    CHECK(cv_ar.mode == CvecMode::Cast);
    CHECK(cv_ar.has_cast());
    CHECK(cv_ar.has_cast_ood());
    CHECK(cv_ar.cast_ood_whiten_mode == 1);
    CHECK(cv_ar.has_cast_ttc_route_n());
    CHECK(cv_ar.cast_ttc_route_n.size() == 3u && cv_ar.cast_ttc_route_n[1] == 3);

    /* Built-in auto_refusal automatically wired into ControlVector! */
    CHECK(cv_ar.has_auto_refusal());
    CHECK(cv_ar.has_condition());
    CHECK(cv_ar.condition_layer == 3);
    CHECK(std::fabs(cv_ar.condition_threshold - 0.22f) < 1e-5f);
    CHECK(!cv_ar.condition_invert);
    CHECK(cv_ar.condition_has_mu);
    CHECK(cv_ar.condition_w.size() == 16u);
    CHECK(std::fabs(cv_ar.condition_w[0] - 0.6f) < 1e-5f);
    CHECK(std::fabs(cv_ar.condition_w[1] - 0.8f) < 1e-5f);
    CHECK(cv_ar.auto_refusal_first == 4 && cv_ar.auto_refusal_last == 6);
    CHECK(std::fabs(cv_ar.scales[4] - 1.25f) < 1e-5f);
    CHECK(cv_ar.scales[2] == 0.0f);

    /* Prefix-cache cast_salt MUST differ when auto_refusal is enabled vs disabled. */
    CHECK(!cv_no.has_auto_refusal());
    CHECK(cv_ar.cast_salt != cv_no.cast_salt);

    /* Extraction for CvecSlots ("auto-refusal" slot) works cleanly. */
    ControlVector ar_slot;
    CHECK(control_vector_extract_auto_refusal(cv_ar, &ar_slot));
    CHECK(ar_slot.mode == CvecMode::Project);
    CHECK(ar_slot.has_condition());
    CHECK(ar_slot.condition_layer == 3);

    /* Also verify upload path & raw memory path auto-detect .hats cleanly. */
    ControlVector cv_up;
    CHECK(control_vector_load_upload(p_ar, "gemma4", 16, 8, &cv_up, &err) == RAD_OK);
    CHECK(cv_up.has_auto_refusal());
    CHECK(cv_up.cast_salt == cv_ar.cast_salt);
}

TEST(hats_fail_closed_corruption) {
    const std::string dir = radtest::tmpdir() + "/hats_bad";
    std::filesystem::create_directories(dir);
    const std::string good = dir + "/good-v1.hats";
    write_synth_cast_hats(good, 16, 3, 2, 3, 4, 6, 1, false);

    std::ifstream ifs(good, std::ios::binary);
    std::vector<uint8_t> raw((std::istreambuf_iterator<char>(ifs)), {});
    CHECK(raw.size() >= 128);

    /* 1. Flip 1 bit inside tensor payload -> SHA-256 mismatch rejected. */
    std::vector<uint8_t> bad_sha = raw;
    bad_sha[raw.size() - 96] ^= 0x01u;
    ControlVector cv;
    std::string err;
    CHECK(control_vector_load_bytes(bad_sha, "bad_sha.hats", "gemma4", 16, 8, &cv, &err) != RAD_OK);
    CHECK(err.find("SHA-256") != std::string::npos);

    /* 2. Bad magic -> rejected. */
    std::vector<uint8_t> bad_magic = raw;
    bad_magic[0] = 'X';
    CHECK(control_vector_load_bytes(bad_magic, "bad_magic.hats", "gemma4", 16, 8, &cv, &err) != RAD_OK);

    /* 3. Wrong architecture hint -> rejected. */
    CHECK(control_vector_load(good, "qwen35", 16, 8, &cv, &err) != RAD_OK);

    /* 4. Non-finite NaN tensor rejected by writer & reader. */
    Json man = Json::object();
    man["mode"] = "add";
    man["layer_range"] = Json::array({ 1, 1 });
    std::vector<float> nan_vec(16, std::numeric_limits<float>::quiet_NaN());
    std::vector<HatsTensorWrite> ts = {
        { "direction.1", HATS_DTYPE_F32, { 16u }, nan_vec.data(), nan_vec.size() * sizeof(float) }
    };
    std::vector<uint8_t> blob;
    CHECK(hats_serialize(man, ts, 1, "1.0.0", &blob, &err) != RAD_OK);
}

TEST(hats_cross_load_real_python_bundles) {
    const bool required = (std::getenv("RAD_HATS_CROSSLOAD_REQUIRED") != nullptr);

    /* 1. Gemma 4 12B-IT CAA CAST v3+ (.hats written by Python hats_forge/hats_format.py) */
    const std::string gemma_path = find_existing_file("RAD_TEST_GEMMA_HATS", {
        "/hats-runs/gemma-4-12b-it-caa/gemma-4-12b-it-v1.hats",
        "/srv/ai/radiance-tests/inkling-official-586-development/hats-forge-runs/gemma-4-12b-it-caa/gemma-4-12b-it-v1.hats",
    });
    if (!gemma_path.empty()) {
        ControlVector cv;
        std::string err;
        const int rc = control_vector_load(gemma_path, "gemma4", 3840, 48, &cv, &err, {}, 1);
        if (rc != RAD_OK) std::fprintf(stderr, "gemma4 cross-load err: %s\n", err.c_str());
        CHECK(rc == RAD_OK);
        CHECK(cv.artifact_version == 1u);
        CHECK(cv.artifact_semver == "1.0.0");
        CHECK(cv.mode == CvecMode::Cast);
        CHECK(cv.cast_n_routes == 9);
        CHECK(cv.cast_n_experts == 8);
        CHECK(cv.cast_router_layer == 17);
        CHECK(cv.cast_first == 20 && cv.cast_last == 29);
        CHECK(cv.has_cast_ood());
        CHECK(cv.has_think_exit());
    } else {
        CHECK(!required);
    }

    /* 1b. Gemma 4 12B-IT v2 with embedded auto_refusal + has_mu=true (25 tensors) */
    const std::string gemma_v2_path = find_existing_file("RAD_TEST_GEMMA_V2_HATS", {
        "/hats-runs/gemma-4-12b-it-caa/gemma-4-12b-it-v2.hats",
        "/srv/ai/radiance-tests/inkling-official-586-development/hats-forge-runs/gemma-4-12b-it-caa/gemma-4-12b-it-v2.hats",
    });
    if (!gemma_v2_path.empty()) {
        ControlVector cv2;
        std::string err;
        const int rc = control_vector_load(gemma_v2_path, "gemma4", 3840, 48, &cv2, &err, {}, 1);
        if (rc != RAD_OK) std::fprintf(stderr, "gemma4 v2 cross-load err: %s\n", err.c_str());
        CHECK(rc == RAD_OK);
        CHECK(cv2.artifact_version == 2u);
        CHECK(cv2.has_cast());
        CHECK(cv2.has_auto_refusal());
        CHECK(cv2.condition_has_mu);
        CHECK(cv2.condition_layer == 17);
        CHECK(cv2.condition_w.size() == 3840u);
        CHECK(cv2.condition_mu.size() == 3840u);
    } else {
        CHECK(!required);
    }

    /* 2. Qwen3.8-27B production bundle WITH embedded auto_refusal */
    const std::string q27_path = find_existing_file("RAD_TEST_QWEN27_HATS", {
        "/hats-bundles/qwen3.8-27b-v1.hats",
        "/srv/ai/radiance-tests/inkling-official-586-development/hats-bundles/qwen3.8-27b-v1.hats",
    });
    if (!q27_path.empty()) {
        ControlVector cv;
        std::string err;
        const int rc = control_vector_load(q27_path, "qwen35", 5120, 64, &cv, &err, {}, 1);
        if (rc != RAD_OK) std::fprintf(stderr, "qwen27 cross-load err: %s\n", err.c_str());
        CHECK(rc == RAD_OK);
        CHECK(cv.artifact_version == 1u);
        CHECK(cv.has_cast());
        CHECK(cv.cast_n_routes == 9 && cv.cast_n_experts == 8);
        CHECK(cv.has_auto_refusal());
        CHECK(cv.condition_layer == 10);
        CHECK(cv.auto_refusal_first == 10 && cv.auto_refusal_last == 58);
    } else {
        CHECK(!required);
    }

    /* 3. Qwen3.8-Flash-Next production bundle (router_layer=20 > layer_range[0]=14, hc=4 per-stream) */
    const std::string qfn_path = find_existing_file("RAD_TEST_FLASHNEXT_HATS", {
        "/hats-bundles/qwen3.8-flash-next-v1.hats",
        "/srv/ai/radiance-tests/inkling-official-586-development/hats-bundles/qwen3.8-flash-next-v1.hats",
    });
    if (!qfn_path.empty()) {
        ControlVector cv;
        std::string err;
        const int rc = control_vector_load(qfn_path, "qwen4exp", 2560, 48, &cv, &err, {}, 4);
        if (rc != RAD_OK) std::fprintf(stderr, "flash-next cross-load err: %s\n", err.c_str());
        CHECK(rc == RAD_OK);
        CHECK(cv.artifact_version == 1u);
        CHECK(cv.has_cast());
        CHECK(cv.cast_router_layer == 20);
        CHECK(cv.cast_first == 14 && cv.cast_last == 44);
        CHECK(cv.cast_dir_streams == 4);
    } else {
        CHECK(!required);
    }
}

TEST(omni_pack_zero_copy_rad_slice_and_append_v2) {
    const std::string dir = radtest::tmpdir() + "/omni_test";
    std::filesystem::create_directories(dir);
    const std::string rad_path   = dir + "/tiny.rad";
    const std::string hats1_path = dir + "/tiny-v1.hats";
    const std::string hats2_path = dir + "/tiny-v2.hats";
    const std::string extra_path = dir + "/creative-v1.hats";
    const std::string omni1_path = dir + "/tiny-v1.omni";
    const std::string omni2_path = dir + "/tiny-v2.omni";
    const std::string extr_path  = dir + "/extracted.hats";

    std::vector<float> expected_w;
    write_minimal_rad(rad_path, &expected_w);
    write_synth_cast_hats(hats1_path, 16, 3, 2, 3, 4, 6, 1, /*with_auto_refusal=*/true);
    write_synth_cast_hats(hats2_path, 16, 3, 2, 3, 4, 6, 2, /*with_auto_refusal=*/true);
    write_synth_add_hats(extra_path, 16, 2, 5, 1, 2.0f);

    OmniPackOptions opts{};
    opts.out_path         = omni1_path;
    opts.weights_path     = rad_path;
    opts.artifact_version = 1;
    opts.artifact_semver  = "1.0.0";
    opts.arch_id          = "gemma4";
    opts.model_name       = "tiny-omni-test";
    opts.quant            = "bf16";
    opts.hats.push_back({ "default",  hats1_path, true });
    opts.hats.push_back({ "creative", extra_path, false });
    opts.hardware = Json::object({
        { "min_vram_gb", 16.0 },
        { "min_system_ram_gb", 32.0 },
        { "profiles", Json::array({
            Json::object({
                { "name", "16gb_vram_tier" },
                { "min_vram_gb", 16.0 },
                { "min_system_ram_gb", 32.0 },
                { "mode", "all_vram" },
                { "recommended_context", 8192 },
            }),
            Json::object({
                { "name", "24gb_vram_tier" },
                { "min_vram_gb", 24.0 },
                { "min_system_ram_gb", 32.0 },
                { "mode", "all_vram" },
                { "recommended_context", 32768 },
            }),
        }) }
    });

    std::string err;
    {
        const int rc = omni_pack(opts, &err);
        if (rc != RAD_OK) std::fprintf(stderr, "omni_pack err: %s\n", err.c_str());
        CHECK(rc == RAD_OK);
    }
    CHECK(omni_file_is_magic(omni1_path));

    /* 1. Open & fully verify .omni v1.0 container (including full WEIGHTS SHA-256). */
    OmniFile of;
    {
        const int rc = of.open(omni1_path, /*verify_all_sections=*/true, &err);
        if (rc != RAD_OK) std::fprintf(stderr, "omni open v1 err: %s\n", err.c_str());
        CHECK(rc == RAD_OK);
    }
    CHECK(of.artifact_version() == 1u);
    CHECK(of.artifact_semver() == "1.0.0");
    CHECK(of.hardware_profiles().size() == 2u);
    CHECK(of.hardware_profiles()[0].name == "16gb_vram_tier");
    CHECK(of.hardware_profiles()[1].recommended_context == 32768);

    const OmniSectionInfo* ws = of.weights_section();
    CHECK(ws != nullptr);
    CHECK(ws->offset == 4096u);
    CHECK(ws->is_rad_container());
    const std::string w_sha_v1 = ws->sha256_hex();

    /* 2. Zero-copy RadFile::open_slice directly at offset 4096! */
    RadFile rf;
    CHECK(rf.open_slice(omni1_path.c_str(), (int64_t)ws->offset, (int64_t)ws->size) == RAD_OK);
    CHECK(rf.file_offset() == 4096);
    CHECK(std::string(rf.str(rf.header().arch_id)) == "gemma4");
    const RadFileEntry* e = rf.find("tok_embeddings.weight");
    CHECK(e != nullptr);
    /* Verify mmap pointer AND pread read_at match expected_w bit-for-bit! */
    CHECK(std::memcmp(rf.data(*e), expected_w.data(), expected_w.size() * sizeof(float)) == 0);
    std::vector<float> pread_buf(expected_w.size(), 0.0f);
    CHECK(rf.read_at(pread_buf.data(), (int64_t)(pread_buf.size() * sizeof(float)), (int64_t)e->offset) == RAD_OK);
    CHECK(std::memcmp(pread_buf.data(), expected_w.data(), expected_w.size() * sizeof(float)) == 0);
    rf.close();

    /* 3. Load embedded default & named HATS sections via zero-copy memory path. */
    const OmniSectionInfo* def_h = of.default_hats_section();
    const OmniSectionInfo* cr_h  = of.find_section(OMNI_SEC_HATS, "creative");
    CHECK(def_h != nullptr && def_h->name == "default");
    CHECK(cr_h != nullptr && cr_h->name == "creative");
    std::vector<uint8_t> def_bytes, cr_bytes;
    CHECK(of.read_section_bytes(*def_h, &def_bytes, true, &err) == RAD_OK);
    CHECK(of.read_section_bytes(*cr_h, &cr_bytes, true, &err) == RAD_OK);
    ControlVector cv_def, cv_cr;
    CHECK(control_vector_load_memory(def_bytes.data(), def_bytes.size(), "omni#default",
                                     "gemma4", 16, 8, &cv_def, &err) == RAD_OK);
    CHECK(cv_def.has_cast() && cv_def.has_auto_refusal() && cv_def.artifact_version == 1u);
    CHECK(control_vector_load_memory(cr_bytes.data(), cr_bytes.size(), "omni#creative",
                                     "gemma4", 16, 8, &cv_cr, &err) == RAD_OK);
    CHECK(cv_cr.mode == CvecMode::Add && cv_cr.artifact_version == 1u);
    of.close();

    /* 4. Append-only v1 -> v2 swap: WEIGHTS offset & SHA-256 MUST stay identical! */
    {
        const int rc = omni_cvec_add(omni1_path, hats2_path, "default", /*set_default=*/true,
                                     omni2_path, /*new_version=*/2, &err);
        if (rc != RAD_OK) std::fprintf(stderr, "omni_cvec_add err: %s\n", err.c_str());
        CHECK(rc == RAD_OK);
    }
    OmniFile of2;
    {
        const int rc = of2.open(omni2_path, /*verify_all_sections=*/true, &err);
        if (rc != RAD_OK) std::fprintf(stderr, "omni open v2 err: %s\n", err.c_str());
        CHECK(rc == RAD_OK);
    }
    CHECK(of2.artifact_version() == 2u);
    CHECK(of2.weights_section() != nullptr);
    CHECK(of2.weights_section()->offset == 4096u);
    CHECK(of2.weights_section()->sha256_hex() == w_sha_v1);
    CHECK(of2.default_hats_section() != nullptr);
    CHECK(of2.default_hats_section()->section_artifact_version == 2u);
    CHECK(of2.default_hats_section()->generation == 2u);
    /* Named "creative" slot is still preserved after swapping "default"! */
    CHECK(of2.find_section(OMNI_SEC_HATS, "creative") != nullptr);
    of2.close();

    /* 5. Extract embedded .hats verbatim & confirm byte-for-byte match with hats2_path. */
    {
        const int rc = omni_cvec_extract(omni2_path, "default", extr_path, &err);
        if (rc != RAD_OK) std::fprintf(stderr, "omni_cvec_extract err: %s\n", err.c_str());
        CHECK(rc == RAD_OK);
    }
    std::ifstream f_orig(hats2_path, std::ios::binary), f_extr(extr_path, std::ios::binary);
    std::vector<uint8_t> b_orig((std::istreambuf_iterator<char>(f_orig)), {});
    std::vector<uint8_t> b_extr((std::istreambuf_iterator<char>(f_extr)), {});
    CHECK(b_orig == b_extr);

    /* 6. Tamper with header CRC32 and footer Merkle root -> both rejected fail-closed! */
    const std::string bad_hdr_path = dir + "/bad-hdr.omni";
    const std::string bad_ftr_path = dir + "/bad-ftr.omni";
    std::filesystem::copy_file(omni2_path, bad_hdr_path, std::filesystem::copy_options::overwrite_existing);
    std::filesystem::copy_file(omni2_path, bad_ftr_path, std::filesystem::copy_options::overwrite_existing);
    {
        std::fstream f(bad_hdr_path, std::ios::in | std::ios::out | std::ios::binary);
        f.seekg(16); char b = 0; f.read(&b, 1); b ^= 1; f.seekp(16); f.write(&b, 1);
    }
    {
        std::fstream f(bad_ftr_path, std::ios::in | std::ios::out | std::ios::binary);
        f.seekg(-10, std::ios::end); char b = 0; f.read(&b, 1); b ^= 1; f.seekp(-10, std::ios::end); f.write(&b, 1);
    }
    OmniFile bad;
    CHECK(bad.open(bad_hdr_path, false, &err) != RAD_OK);
    CHECK(err.find("CRC32") != std::string::npos);
    CHECK(bad.open(bad_ftr_path, false, &err) != RAD_OK);
    CHECK(err.find("Merkle") != std::string::npos);
}

TEST(hats_rank2_autorefusal_and_v2_legacy_bit_exact) {
    const std::string dir = "/tmp/rad_hats_rank2_test";
    std::filesystem::create_directories(dir);
    std::string err;

    /* 1. Synthetic CAST .hats bundle with Rank-2 auto_refusal + dual-mode probe (w2, mu2)
     *    and intentionally non-orthogonal raw u2 to verify load-time Gram-Schmidt! */
    const int64_t n = 32;
    const int64_t hc = 4;
    const int64_t n_layers = 12;
    const std::string hats_r2 = dir + "/cast-rank2.hats";
    {
        Json man;
        man["mode"] = "cast";
        man["arch"] = "qwen4exp";
        man["model_hint"] = "qwen4exp";
        man["scale"] = 0.05;
        man["layer_range"] = Json::array({ 4, 8 });
        man["per_stream"] = true;
        man["hc_streams"] = hc;
        Json c;
        c["router_layer"] = 4;
        c["n_routes"] = 2;
        c["n_experts"] = 2;
        c["route_names"] = Json::array({ "r0", "r1" });
        c["expert_names"] = Json::array({ "e0", "e1" });
        c["router_bias"] = Json::array({ 0.0, 0.0 });
        c["route_map"] = Json::array({ Json::array({ 0, 0, -1 }), Json::array({ -1, 1, 1 }) });
        man["cast"] = c;
        Json ar;
        ar["enabled"] = true;
        ar["rank"] = 2;
        ar["condition_layer"] = 5;
        ar["threshold"] = 0.02;
        ar["threshold2"] = 0.05;
        ar["invert"] = false;
        ar["invert2"] = false;
        ar["scale"] = 1.5;
        ar["first_layer"] = 3;
        ar["last_layer"] = 9;
        ar["has_mu"] = true;
        ar["has_mu2"] = true;
        man["auto_refusal"] = ar;

        std::vector<std::vector<float>> storage;
        storage.reserve(64);
        std::vector<HatsTensorWrite> tensors;
        auto add_t = [&](const std::string& nm, std::vector<float> vals, std::vector<uint64_t> sh) {
            storage.push_back(std::move(vals));
            tensors.push_back({ nm, HATS_DTYPE_F32, std::move(sh),
                                storage.back().data(), storage.back().size() * sizeof(float) });
        };
        add_t("router.mu", std::vector<float>((size_t)n, 0.0f), { (uint64_t)n });
        add_t("router.w",  std::vector<float>((size_t)(2 * n), 0.1f), { 2, (uint64_t)n });
        for (int64_t l = 4; l <= 8; ++l)
            add_t("direction." + std::to_string(l),
                  std::vector<float>((size_t)(2 * hc * n), 0.02f),
                  { 2, (uint64_t)(hc * n) });
        /* Broadcast [n] rank-2 refusal directions with raw u2 = 0.5*u1 + e1 (non-orthogonal!). */
        std::vector<float> u1((size_t)n, 0.0f), u2_raw((size_t)n, 0.0f);
        u1[0] = 1.0f;
        u2_raw[0] = 0.5f;
        u2_raw[1] = 1.0f;
        for (int64_t l = 3; l <= 9; ++l) {
            add_t("refusal.dir."  + std::to_string(l), u1,     { (uint64_t)n });
            add_t("refusal.dir2." + std::to_string(l), u2_raw, { (uint64_t)n });
        }
        std::vector<float> w1((size_t)n, 0.0f), w2((size_t)n, 0.0f);
        std::vector<float> mu1((size_t)n, 0.1f), mu2((size_t)n, -0.1f);
        w1[0] = 1.0f; w2[1] = 1.0f;
        add_t("refusal.condition.w",   w1,  { (uint64_t)n });
        add_t("refusal.condition.mu",  mu1, { (uint64_t)n });
        add_t("refusal.condition.w2",  w2,  { (uint64_t)n });
        add_t("refusal.condition.mu2", mu2, { (uint64_t)n });

        CHECK(hats_write_file(hats_r2, man, tensors, 1u, "1.0.0", &err) == RAD_OK);
    }

    ControlVector cv;
    CHECK(control_vector_load(hats_r2, "qwen4exp", n, n_layers, &cv, &err, {}, hc) == RAD_OK);
    CHECK(cv.has_cast());
    CHECK(cv.has_auto_refusal());
    CHECK(cv.has_rank2());
    CHECK(cv.has_condition_probe2());
    CHECK(cv.needs_cond_ext());
    CHECK(cv.auto_refusal_rank == 2);
    CHECK(cv.auto_refusal_scale == 1.5f);
    CHECK(cv.condition_threshold2 == 0.05f);
    CHECK(cv.condition_has_mu2);

    /* Verify Gram-Schmidt orthogonalized u2 against u1! */
    const float* d1_l5 = cv.dir.data() + (size_t)(5 * n);
    const float* d2_l5 = cv.dir2.data() + (size_t)(5 * n);
    double dot12 = 0.0, norm2 = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        dot12 += (double)d1_l5[i] * (double)d2_l5[i];
        norm2 += (double)d2_l5[i] * (double)d2_l5[i];
    }
    CHECK(std::fabs(dot12) < 1e-6);
    CHECK(std::fabs(std::sqrt(norm2) - 1.0) < 1e-6);

    /* Extract auto_refusal slot, fold dir + dir2 into hc=4 streams, install into extended CvecSlots. */
    ControlVector ar;
    CHECK(control_vector_extract_auto_refusal(cv, &ar));
    CHECK(ar.has_rank2() && ar.has_condition_probe2() && ar.auto_refusal_rank == 2);

    /* Rank-1-only CvecSlots rejects rank-2 upload cleanly with RAD_E_UNSUPPORTED! */
    CvecSlots slots_r1(2, "qwen4exp", n, n_layers, {}, true, hc, /*cond_ext=*/false);
    CHECK(slots_r1.install_cond("auto-refusal", ar,
          [](int, const std::vector<float>&, const std::vector<float>&, std::string*) { return RAD_OK; },
          &err) == RAD_E_UNSUPPORTED);

    /* Extended CvecSlots installs cleanly and hands back Lease::rank2 == true! */
    CvecSlots slots_r2(2, "qwen4exp", n, n_layers, {}, true, hc, /*cond_ext=*/true);
    /* Legacy wrappers refuse on extended tables so stale dir2/probe2 cannot survive. */
    CHECK(slots_r2.install_cond("auto-refusal", ar,
          [](int, const std::vector<float>&, const std::vector<float>&, std::string*) { return RAD_OK; },
          &err) == RAD_E_UNSUPPORTED);
    bool got_rows2 = false;
    bool got_probe2 = false;
    CHECK(slots_r2.install_cond_ext("auto-refusal", ar,
          [&](int, const std::vector<float>& rows, const std::vector<float>& rows2,
              const std::vector<float>& cond_rec, const std::vector<float>& probe2_rec,
              std::string*) {
              CHECK(rows.size() == (size_t)(n_layers * hc * n));
              CHECK(rows2.size() == (size_t)(n_layers * hc * n));
              CHECK(cond_rec.size() == (size_t)cond_proj_slot_stride(n));
              CHECK(probe2_rec.size() == (size_t)cond_proj_probe2_stride(n));
              got_rows2 = true;
              got_probe2 = true;
              return RAD_OK;
          }, &err) == RAD_OK);
    CHECK(got_rows2 && got_probe2);
    CvecSlots::Lease lease;
    CHECK(slots_r2.acquire("auto-refusal", &lease, &err) == RAD_OK);
    CHECK(lease.rank2);
    CHECK(lease.condition_layer == 5);
    const uint64_t salt_before = lease.salt;
    lease.hold.reset();

    /* Retune condition_threshold2 / condition_invert2 works and updates salt; changing
     * condition_layer on a dual-probe slot is rejected to prevent stale w2. */
    CvecTune t_p2;
    t_p2.condition_threshold2 = 0.25f;
    t_p2.condition_invert2 = true;
    CHECK(slots_r2.retune_cond_ext("auto-refusal", t_p2,
          [](int, const std::vector<float>&, const std::vector<float>&,
             const std::vector<float>&, const std::vector<float>&, std::string*) { return RAD_OK; },
          &err) == RAD_OK);
    CHECK(slots_r2.acquire("auto-refusal", &lease, &err) == RAD_OK);
    CHECK(lease.salt != salt_before);
    lease.hold.reset();
    std::string mname;
    int mlayer = -1;
    float mtau = 0.0f, mtau2 = 0.0f;
    bool minv = false, mhp2 = false, minv2 = false;
    CHECK(slots_r2.slot_cond_meta(0, &mname, &mlayer, &mtau, &minv, &mhp2, &mtau2, &minv2));
    CHECK(mhp2 && std::fabs(mtau2 - 0.25f) < 1e-6f && minv2);

    CvecTune t_bad_layer;
    t_bad_layer.condition_layer = 6;
    CHECK(slots_r2.retune_cond_ext("auto-refusal", t_bad_layer,
          [](int, const std::vector<float>&, const std::vector<float>&,
             const std::vector<float>&, const std::vector<float>&, std::string*) { return RAD_OK; },
          &err) == RAD_E_INVAL);
    /* Toggling condition_layer=-1 and back to its calibrated layer 5 succeeds! */
    CvecTune t_off, t_back;
    t_off.condition_layer = -1;
    t_back.condition_layer = 5;
    auto noop_ext = [](int, const std::vector<float>&, const std::vector<float>&,
                       const std::vector<float>&, const std::vector<float>&, std::string*) { return RAD_OK; };
    CHECK(slots_r2.retune_cond_ext("auto-refusal", t_off, noop_ext, &err) == RAD_OK);
    CHECK(slots_r2.retune_cond_ext("auto-refusal", t_back, noop_ext, &err) == RAD_OK);

    /* Bit 47 of cast_max_slots is NEVER set even on extended Rank-2 views (zero ABI-48 drift). */
    ControlVector cv_view_chk = cv;
    cv_view_chk.cond_n_slots = 1;
    cv_view_chk.cond_ext = true;
    const RadControlVector view_r2 = control_vector_view(cv_view_chk, nullptr, nullptr);
    CHECK((((uint64_t)view_r2.cast_max_slots) & (1ull << 47)) == 0ull);
    CHECK((((uint64_t)view_r2.cast_max_slots >> 32) & 0xFFFFull) == 1ull);

    /* 1b. Regression: non-orthogonal unit vectors preserve norms2 == 1.0 (NOT sin(theta)),
     *     subnormal dir2/w2 normalize cleanly without NaN, collinear u2 zeroes cleanly,
     *     and hostile manifests/names are rejected while legacy rank=8 metadata passes! */
    {
        auto mk_solo = [&](const std::string& fname, Json man,
                           const std::vector<std::pair<std::string, std::vector<float>>>& ts_in) {
            std::vector<std::vector<float>> keep;
            keep.reserve(ts_in.size());
            std::vector<HatsTensorWrite> tw;
            for (const auto& [nm, vals] : ts_in) {
                keep.push_back(vals);
                tw.push_back({ nm, HATS_DTYPE_F32, { (uint64_t)vals.size() },
                               keep.back().data(), keep.back().size() * sizeof(float) });
            }
            std::string werr;
            CHECK(hats_write_file(fname, man, tw, 1u, "1.0.0", &werr) == RAD_OK);
        };
        Json base_m;
        base_m["mode"] = "project";
        base_m["arch"] = "qwen4exp";
        base_m["model_hint"] = "qwen4exp";
        base_m["scale"] = 1.0;
        base_m["layer_range"] = Json::array({ 4, 5 });
        base_m["per_stream"] = false;

        /* Non-orthogonal unit vectors at 30 deg: ||u1||=1, ||u2||=1, cos=sqrt(3)/2, sin=0.5.
         * Layer 4: 30 deg -> norms2[4] MUST equal 1.0 (pre-orth norm), NOT 0.5!
         * Layer 5: collinear u2 = 0.3*u1 -> norms2[5] MUST equal 0.0 (zeroed cleanly)! */
        std::vector<float> u1((size_t)n, 0.0f), u2_30((size_t)n, 0.0f), u2_col((size_t)n, 0.0f);
        u1[0] = 1.0f;
        u2_30[0] = 0.8660254f;
        u2_30[1] = 0.5f;
        u2_col[0] = 0.3f;
        const std::string p_nonorth = dir + "/nonorth_collinear.hats";
        Json m_no = base_m;
        m_no["rank"] = 2;
        mk_solo(p_nonorth, m_no, {
            { "direction.4", u1 }, { "direction2.4", u2_30 },
            { "direction.5", u1 }, { "direction2.5", u2_col },
        });
        ControlVector cv_no;
        CHECK(control_vector_load(p_nonorth, "qwen4exp", n, n_layers, &cv_no, &err, {}, hc) == RAD_OK);
        CHECK(std::fabs(cv_no.norms[4] - 1.0f) < 1e-5f);
        CHECK(std::fabs(cv_no.norms2[4] - 1.0f) < 1e-5f); /* pre-orth unit norm, NOT 0.5! */
        CHECK(cv_no.norms2[5] == 0.0f);                   /* collinear zeroes cleanly! */
        for (int64_t i = 0; i < n; ++i) CHECK(cv_no.dir2[(size_t)(5 * n + i)] == 0.0f);

        /* Subnormal dir2 (1e-39f) and subnormal condition.w2 (1e-39f) must NEVER produce NaN! */
        std::vector<float> sub_d2((size_t)n, 0.0f), sub_w2((size_t)n, 0.0f);
        sub_d2[1] = 1e-39f;
        sub_w2[2] = 1e-39f;
        const std::string p_sub = dir + "/subnormal.hats";
        Json m_sub = base_m;
        m_sub["rank"] = 2;
        m_sub["layer_range"] = Json::array({ 4, 4 });
        m_sub["condition_layer"] = 4;
        m_sub["condition_threshold"] = 0.1;
        m_sub["condition_threshold2"] = 0.2;
        mk_solo(p_sub, m_sub, {
            { "direction.4", u1 }, { "direction2.4", sub_d2 },
            { "condition.w", u1 }, { "condition.w2", sub_w2 },
        });
        ControlVector cv_sub;
        CHECK(control_vector_load(p_sub, "qwen4exp", n, n_layers, &cv_sub, &err, {}, hc) == RAD_OK);
        CHECK(cv_sub.has_condition_probe2());
        for (float x : cv_sub.dir2) CHECK(std::isfinite(x));
        for (float x : cv_sub.condition_w2) CHECK(std::isfinite(x));
        CHECK(std::fabs(cv_sub.condition_w2[2] - 1.0f) < 1e-5f);

        /* Hostile manifests rejected: malformed name, rank=1 with dir2, w2 without threshold2,
         * w2 without condition_layer! */
        {
            const std::string p_bad1 = dir + "/bad_name.hats";
            mk_solo(p_bad1, base_m, {
                { "direction.4", u1 }, { "direction.5", u1 }, { "direction2.4abc", u2_30 },
            });
            ControlVector tmp;
            CHECK(control_vector_load(p_bad1, "qwen4exp", n, n_layers, &tmp, &err, {}, hc) == RAD_E_INVAL);
        }
        {
            const std::string p_bad2 = dir + "/bad_rank1_dir2.hats";
            Json m2 = base_m;
            m2["rank"] = 1;
            mk_solo(p_bad2, m2, {
                { "direction.4", u1 }, { "direction.5", u1 },
                { "direction2.4", u2_30 }, { "direction2.5", u2_30 },
            });
            ControlVector tmp;
            CHECK(control_vector_load(p_bad2, "qwen4exp", n, n_layers, &tmp, &err, {}, hc) == RAD_E_INVAL);
        }
        {
            const std::string p_bad3 = dir + "/bad_w2_no_tau2.hats";
            Json m3 = base_m;
            m3["layer_range"] = Json::array({ 4, 4 });
            m3["condition_layer"] = 4;
            m3["condition_threshold"] = 0.1;
            mk_solo(p_bad3, m3, {
                { "direction.4", u1 }, { "condition.w", u1 }, { "condition.w2", u2_30 },
            });
            ControlVector tmp;
            CHECK(control_vector_load(p_bad3, "qwen4exp", n, n_layers, &tmp, &err, {}, hc) == RAD_E_INVAL);
        }
        {
            /* Legacy sidecar metadata `"rank": 8` with no direction2.* MUST still load cleanly! */
            const std::string p_leg8 = dir + "/legacy_rank8.hats";
            Json m8 = base_m;
            m8["rank"] = 8;
            m8["layer_range"] = Json::array({ 4, 4 });
            mk_solo(p_leg8, m8, { { "direction.4", u1 } });
            ControlVector cv8;
            CHECK(control_vector_load(p_leg8, "qwen4exp", n, n_layers, &cv8, &err, {}, hc) == RAD_OK);
            CHECK(!cv8.has_rank2());
            CHECK(!cv8.needs_cond_ext());
        }
    }

    /* 2. Legacy v2 production .hats bundle stays 100% rank-1 bit-exact (cond_ext == false)! */
    const std::string q4_v2 = "/srv/ai/radiance-tests/inkling-official-586-development/qwen4_hats_v3/qwen4-35b-a3b-v2.hats";
    if (std::filesystem::exists(q4_v2)) {
        ControlVector cv_v2;
        CHECK(control_vector_load(q4_v2, "qwen4exp", 2048, 40, &cv_v2, &err, {}, 4) == RAD_OK);
        CHECK(cv_v2.has_cast());
        CHECK(cv_v2.has_auto_refusal());
        CHECK(!cv_v2.has_rank2());
        CHECK(!cv_v2.has_condition_probe2());
        CHECK(!cv_v2.needs_cond_ext());
        CHECK(!cv_v2.cond_ext);
        CHECK(cv_v2.auto_refusal_rank == 1);
        const RadControlVector view_v2 = control_vector_view(cv_v2, nullptr, nullptr);
        CHECK((((uint64_t)view_v2.cast_max_slots) & (1ull << 47)) == 0ull);
    }

    /* 3. Real OpenUncensored Rank-2 .hats candidates (CAST embedded + standalone) load cleanly! */
    const std::string q4_r2_cast = "/srv/ai/radiance-tests/inkling-official-586-development/qwen4_hats_v3/openuncensored_refusal/qwen4-35b-a3b-v2-openuncensored-r2-s15.hats";
    if (std::filesystem::exists(q4_r2_cast)) {
        ControlVector cv_r2;
        CHECK(control_vector_load(q4_r2_cast, "qwen4exp", 2048, 40, &cv_r2, &err, {}, 4) == RAD_OK);
        CHECK(cv_r2.has_cast() && cv_r2.has_auto_refusal() && cv_r2.has_rank2());
        CHECK(cv_r2.auto_refusal_rank == 2 && cv_r2.auto_refusal_first == 8 && cv_r2.auto_refusal_last == 33);
        CHECK(cv_r2.auto_refusal_scale == 1.5f);
        CHECK(cv_r2.condition_layer == 15);
        ControlVector ar_r2;
        CHECK(control_vector_extract_auto_refusal(cv_r2, &ar_r2));
        CHECK(ar_r2.has_rank2() && ar_r2.first == 8 && ar_r2.last == 33 && ar_r2.user_scale == 1.5f);
    }
    const std::string q4_r2_solo = "/srv/ai/radiance-tests/inkling-official-586-development/qwen4_hats_v3/openuncensored_refusal/qwen4-35b-a3b-openuncensored-r2-standalone-s15.hats";
    if (std::filesystem::exists(q4_r2_solo)) {
        ControlVector cv_s;
        CHECK(control_vector_load(q4_r2_solo, "qwen4exp", 2048, 40, &cv_s, &err, {}, 4) == RAD_OK);
        CHECK(cv_s.mode == CvecMode::Project && cv_s.has_condition() && cv_s.has_rank2());
        CHECK(cv_s.first == 8 && cv_s.last == 33 && cv_s.user_scale == 1.5f && cv_s.condition_layer == 15);
    }

    std::filesystem::remove_all(dir);
}

TEST(hats_split_layer_dual_probe_manifest_validation_and_slots) {
    const std::string dir = (std::filesystem::temp_directory_path() / "rad_hats_split_probe_test").string();
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    const int64_t n = 32;
    const int64_t n_layers = 10;
    const int64_t hc = 4;

    auto mk_vec = [&](float a, float b, int idx1, int idx2) {
        std::vector<float> v((size_t)n, 0.0f);
        v[(size_t)idx1] = a;
        v[(size_t)idx2] = b;
        return v;
    };
    const auto d1 = mk_vec(1.0f, 0.0f, 0, 1);
    const auto d2 = mk_vec(0.0f, 1.0f, 0, 1);
    const auto w1 = mk_vec(1.0f, 0.0f, 2, 3);
    const auto w2 = mk_vec(0.0f, 1.0f, 2, 3);
    const std::vector<float> mu1((size_t)n, 0.1f);
    const std::vector<float> mu2((size_t)n, -0.2f);

    auto write_hats_case = [&](const std::string& fname, const Json& man,
                               const std::vector<std::tuple<std::string, std::vector<float>, std::vector<uint64_t>>>& ts_in) {
        std::vector<std::vector<float>> keep;
        keep.reserve(ts_in.size());
        std::vector<HatsTensorWrite> tw;
        for (const auto& [nm, vals, sh] : ts_in) {
            keep.push_back(vals);
            tw.push_back({ nm, HATS_DTYPE_F32, sh,
                           keep.back().data(), keep.back().size() * sizeof(float) });
        }
        std::string werr;
        CHECK(hats_write_file(fname, man, tw, 1u, "2.1.0", &werr) == RAD_OK);
    };

    /* 1. Embedded CAST auto_refusal with split-layer condition_layer=6, condition_layer2=3. */
    auto make_cast_manifest = [&](std::optional<int> cl2, bool with_w2) {
        Json m;
        m["mode"] = "cast";
        m["arch"] = "qwen4exp";
        m["model_hint"] = "qwen4exp";
        m["scale"] = 1.0;
        m["layer_range"] = Json::array({ 4, 7 });
        m["cast"] = {
            { "router_layer", 5 },
            { "n_routes", 1 },
            { "n_experts", 1 },
            { "route_names", Json::array({ "code" }) },
            { "expert_names", Json::array({ "code" }) },
            { "router_bias", Json::array({ 0.0 }) },
            { "route_map", Json::array({ Json::array({ 0, 0, 0 }) }) },
        };
        Json ar;
        ar["enabled"] = true;
        ar["rank"] = 2;
        ar["condition_layer"] = 6;
        ar["threshold"] = 0.15;
        ar["invert"] = false;
        ar["scale"] = 1.5;
        ar["first_layer"] = 4;
        ar["last_layer"] = 7;
        ar["has_mu"] = true;
        if (with_w2) {
            ar["threshold2"] = 0.25;
            ar["invert2"] = false;
            ar["has_mu2"] = true;
        }
        if (cl2.has_value()) ar["condition_layer2"] = *cl2;
        m["auto_refusal"] = ar;
        return m;
    };
    auto make_cast_tensors = [&](bool with_w2) {
        std::vector<std::tuple<std::string, std::vector<float>, std::vector<uint64_t>>> ts = {
            { "router.mu", std::vector<float>((size_t)n, 0.0f), { (uint64_t)n } },
            { "router.w", w1, { 1, (uint64_t)n } },
            { "refusal.condition.w", w1, { (uint64_t)n } },
            { "refusal.condition.mu", mu1, { (uint64_t)n } },
        };
        for (int l = 4; l <= 7; ++l) {
            ts.push_back({ "direction." + std::to_string(l), d1, { 1, (uint64_t)n } });
            ts.push_back({ "refusal.dir." + std::to_string(l), d1, { (uint64_t)n } });
            ts.push_back({ "refusal.dir2." + std::to_string(l), d2, { (uint64_t)n } });
        }
        if (with_w2) {
            ts.push_back({ "refusal.condition.w2", w2, { (uint64_t)n } });
            ts.push_back({ "refusal.condition.mu2", mu2, { (uint64_t)n } });
        }
        return ts;
    };

    const std::string p_cast_split = dir + "/cast_split.hats";
    const std::string p_cast_same  = dir + "/cast_same.hats";
    const std::string p_cast_omit  = dir + "/cast_omit.hats";
    write_hats_case(p_cast_split, make_cast_manifest(3, true), make_cast_tensors(true));
    write_hats_case(p_cast_same,  make_cast_manifest(6, true), make_cast_tensors(true));
    write_hats_case(p_cast_omit,  make_cast_manifest(std::nullopt, true), make_cast_tensors(true));

    std::string err;
    ControlVector cv_split, cv_same, cv_omit;
    CHECK(control_vector_load(p_cast_split, "qwen4exp", n, n_layers, &cv_split, &err, {}, hc) == RAD_OK);
    CHECK(control_vector_load(p_cast_same,  "qwen4exp", n, n_layers, &cv_same,  &err, {}, hc) == RAD_OK);
    CHECK(control_vector_load(p_cast_omit,  "qwen4exp", n, n_layers, &cv_omit,  &err, {}, hc) == RAD_OK);

    CHECK(cv_split.has_auto_refusal() && cv_split.has_condition_probe2());
    CHECK_EQ(cv_split.condition_layer, 6);
    CHECK_EQ(cv_split.condition_probe1_layer, 6);
    CHECK_EQ(cv_split.condition_probe2_layer, 3);
    /* Legacy bit-exact compatibility: explicit condition_layer2 == condition_layer matches omitted! */
    CHECK_EQ(cv_same.condition_probe2_layer, 6);
    CHECK_EQ(cv_omit.condition_probe2_layer, 6);
    CHECK_EQ(cv_same.cast_salt, cv_omit.cast_salt);
    CHECK(cv_split.cast_salt != cv_omit.cast_salt);

    ControlVector ar_split, ar_same, ar_omit;
    CHECK(control_vector_extract_auto_refusal(cv_split, &ar_split));
    CHECK(control_vector_extract_auto_refusal(cv_same,  &ar_same));
    CHECK(control_vector_extract_auto_refusal(cv_omit,  &ar_omit));
    CHECK_EQ(ar_split.condition_layer, 6);
    CHECK_EQ(ar_split.condition_probe1_layer, 6);
    CHECK_EQ(ar_split.condition_probe2_layer, 3);
    CHECK_EQ(control_vector_salt(ar_same), control_vector_salt(ar_omit));
    CHECK(control_vector_salt(ar_split) != control_vector_salt(ar_omit));

    /* Check rec[12] packing: 3 on split-layer, 0 on same-layer / omitted (bit-exact legacy)! */
    const int64_t dw = hc * n;
    const int64_t blk = n_layers * dw;
    const int64_t d2_off = cond_proj_dir2_off(2, n_layers, dw, n);
    const int64_t p2_rel = cond_proj_probe2_rel_off(2, n, 0);
    std::vector<float> rec_split, p2_split, rec_same, p2_same, rec_omit, p2_omit;
    cond_proj_pack_slot_ext(ar_split, n, d2_off, blk, p2_rel, &rec_split, &p2_split);
    cond_proj_pack_slot_ext(ar_same,  n, d2_off, blk, p2_rel, &rec_same,  &p2_same);
    cond_proj_pack_slot_ext(ar_omit,  n, d2_off, blk, p2_rel, &rec_omit,  &p2_omit);
    int32_t r12_split = -1, r12_same = -1, r12_omit = -1;
    std::memcpy(&r12_split, &rec_split[12], 4);
    std::memcpy(&r12_same,  &rec_same[12],  4);
    std::memcpy(&r12_omit,  &rec_omit[12],  4);
    CHECK_EQ(r12_split, 3);
    CHECK_EQ(r12_same,  0);
    CHECK_EQ(r12_omit,  0);
    CHECK(rec_same == rec_omit);
    CHECK(p2_same == p2_omit);

    /* CvecSlots install, slot_cond_meta, json(), and retune lock / toggle-off-and-back! */
    CvecSlots slots(2, "qwen4exp", n, n_layers, {}, true, hc, /*cond_ext=*/true);
    std::vector<float> last_cond_rec;
    auto cap_ext = [&](int, const std::vector<float>&, const std::vector<float>&,
                       const std::vector<float>& crec, const std::vector<float>&, std::string*) {
        last_cond_rec = crec;
        return RAD_OK;
    };
    CHECK_EQ(slots.install_cond_ext("auto-refusal", ar_split, cap_ext, &err), RAD_OK);
    std::string mname;
    int ml1 = -1, ml2 = -1;
    float mt1 = 0.0f, mt2 = 0.0f;
    bool mi1 = false, mhp2 = false, mi2 = false;
    CHECK(slots.slot_cond_meta(0, &mname, &ml1, &mt1, &mi1, &mhp2, &mt2, &mi2, &ml2));
    CHECK_EQ(ml1, 6);
    CHECK_EQ(ml2, 3);
    CHECK(mhp2);
    const Json js = Json::parse(slots.json());
    CHECK_EQ(js["vectors"][0]["condition_layer"].get<int>(), 6);
    CHECK_EQ(js["vectors"][0]["condition_layer2"].get<int>(), 3);

    /* Retune rejects moving condition_layer or condition_layer2 off calibrated layers,
     * allows matching condition_layer2=3, and supports toggling condition_layer=-1 -> 6! */
    CvecTune t_bad1, t_bad1_as_l2, t_bad2, t_ok2, t_off, t_back;
    t_bad1.condition_layer = 7;
    t_bad1_as_l2.condition_layer = 3;
    t_bad2.condition_layer2 = 4;
    t_ok2.condition_layer2 = 3;
    t_off.condition_layer = -1;
    t_back.condition_layer = 6;
    CHECK_EQ(slots.retune_cond_ext("auto-refusal", t_bad1, cap_ext, &err), RAD_E_INVAL);
    CHECK_EQ(slots.retune_cond_ext("auto-refusal", t_bad1_as_l2, cap_ext, &err), RAD_E_INVAL);
    CHECK_EQ(slots.retune_cond_ext("auto-refusal", t_bad2, cap_ext, &err), RAD_E_INVAL);
    CHECK_EQ(slots.retune_cond_ext("auto-refusal", t_ok2, cap_ext, &err), RAD_OK);
    CHECK_EQ(slots.retune_cond_ext("auto-refusal", t_off, cap_ext, &err), RAD_OK);
    int32_t r0_off = 0, r12_off = -1;
    std::memcpy(&r0_off,  &last_cond_rec[0],  4);
    std::memcpy(&r12_off, &last_cond_rec[12], 4);
    CHECK_EQ(r0_off, -1);
    CHECK_EQ(r12_off, 0);
    CHECK_EQ(slots.retune_cond_ext("auto-refusal", t_back, cap_ext, &err), RAD_OK);
    int32_t r0_back = 0, r12_back = -1;
    std::memcpy(&r0_back,  &last_cond_rec[0],  4);
    std::memcpy(&r12_back, &last_cond_rec[12], 4);
    CHECK_EQ(r0_back, 6);
    CHECK_EQ(r12_back, 3);

    /* 2. Standalone mode="project" with condition_layer2 + CvecTune override on load. */
    Json m_solo;
    m_solo["mode"] = "project";
    m_solo["arch"] = "qwen4exp";
    m_solo["model_hint"] = "qwen4exp";
    m_solo["scale"] = 1.0;
    m_solo["rank"] = 2;
    m_solo["layer_range"] = Json::array({ 4, 7 });
    m_solo["condition_layer"] = 6;
    m_solo["condition_layer2"] = 3;
    m_solo["condition_threshold"] = 0.1;
    m_solo["condition_threshold2"] = 0.2;
    std::vector<std::tuple<std::string, std::vector<float>, std::vector<uint64_t>>> ts_solo = {
        { "condition.w", w1, { (uint64_t)n } }, { "condition.w2", w2, { (uint64_t)n } },
    };
    for (int l = 4; l <= 7; ++l) {
        ts_solo.push_back({ "direction." + std::to_string(l), d1, { (uint64_t)n } });
        ts_solo.push_back({ "direction2." + std::to_string(l), d2, { (uint64_t)n } });
    }
    const std::string p_solo = dir + "/solo_split.hats";
    write_hats_case(p_solo, m_solo, ts_solo);
    ControlVector cv_solo, cv_solo_ov;
    CHECK_EQ(control_vector_load(p_solo, "qwen4exp", n, n_layers, &cv_solo, &err, {}, hc), RAD_OK);
    CHECK_EQ(cv_solo.condition_layer, 6);
    CHECK_EQ(cv_solo.condition_probe2_layer, 3);
    CvecTune tune_l2;
    tune_l2.condition_layer2 = 4;
    CHECK_EQ(control_vector_load(p_solo, "qwen4exp", n, n_layers, &cv_solo_ov, &err, tune_l2, hc), RAD_OK);
    CHECK_EQ(cv_solo_ov.condition_probe2_layer, 4);
    CHECK(control_vector_salt(cv_solo) != control_vector_salt(cv_solo_ov));

    /* 3. Hostile manifests MUST be rejected: condition_layer2 without w2, out of range (0, -1, n_layers),
     *    or set on unconditional vector! */
    auto check_reject = [&](const std::string& tag, const Json& man,
                            const std::vector<std::tuple<std::string, std::vector<float>, std::vector<uint64_t>>>& ts) {
        const std::string p = dir + "/" + tag + ".hats";
        write_hats_case(p, man, ts);
        ControlVector tmp;
        CHECK_EQ(control_vector_load(p, "qwen4exp", n, n_layers, &tmp, &err, {}, hc), RAD_E_INVAL);
    };
    check_reject("ar_cl2_no_w2",   make_cast_manifest(3, false), make_cast_tensors(false));
    check_reject("ar_cl2_zero",    make_cast_manifest(0, true),  make_cast_tensors(true));
    check_reject("ar_cl2_neg",     make_cast_manifest(-1, true), make_cast_tensors(true));
    check_reject("ar_cl2_oob",     make_cast_manifest((int)n_layers, true), make_cast_tensors(true));
    {
        Json m_bad = m_solo;
        std::vector<std::tuple<std::string, std::vector<float>, std::vector<uint64_t>>> ts_no_w2 = {
            { "condition.w", w1, { (uint64_t)n } }
        };
        for (int l = 4; l <= 7; ++l) {
            ts_no_w2.push_back({ "direction." + std::to_string(l), d1, { (uint64_t)n } });
            ts_no_w2.push_back({ "direction2." + std::to_string(l), d2, { (uint64_t)n } });
        }
        m_bad.erase("condition_threshold2");
        check_reject("solo_cl2_no_w2", m_bad, ts_no_w2);
    }
    {
        Json m_zero = m_solo; m_zero["condition_layer2"] = 0;
        check_reject("solo_cl2_zero", m_zero, ts_solo);
        Json m_neg = m_solo; m_neg["condition_layer2"] = -1;
        check_reject("solo_cl2_neg", m_neg, ts_solo);
        Json m_oob = m_solo; m_oob["condition_layer2"] = (int)n_layers;
        check_reject("solo_cl2_oob", m_oob, ts_solo);
        Json m_uncond = m_solo; m_uncond.erase("condition_layer");
        check_reject("solo_cl2_uncond", m_uncond, ts_solo);
    }
    /* Top-level condition_* fields or CvecTune overrides MUST be rejected on mode="cast"! */
    {
        Json m_cast_top = make_cast_manifest(std::nullopt, true);
        m_cast_top["condition_layer2"] = 3;
        check_reject("cast_top_cl2", m_cast_top, make_cast_tensors(true));
        Json m_cast_top1 = make_cast_manifest(std::nullopt, true);
        m_cast_top1["condition_layer"] = 5;
        check_reject("cast_top_cl1", m_cast_top1, make_cast_tensors(true));
        ControlVector tmp;
        CvecTune bad_cast_tune;
        bad_cast_tune.condition_layer2 = 3;
        CHECK_EQ(control_vector_load(p_cast_omit, "qwen4exp", n, n_layers, &tmp, &err, bad_cast_tune, hc), RAD_E_INVAL);
    }
    /* Programmatic ControlVector installed in CvecSlots with default probe1/probe2_layer=-1
     * still normalizes and enforces calibrated layer locks across toggle-off and toggle-back! */
    {
        ControlVector prog = ar_same;
        prog.condition_probe1_layer = -1;
        prog.condition_probe2_layer = -1;
        CvecSlots slots_prog(2, "qwen4exp", n, n_layers, {}, true, hc, /*cond_ext=*/true);
        CHECK_EQ(slots_prog.install_cond_ext("prog", prog, cap_ext, &err), RAD_OK);
        CvecTune off_t, bad_on_t, ok_on_t;
        off_t.condition_layer = -1;
        bad_on_t.condition_layer = 7;
        ok_on_t.condition_layer = 6;
        CHECK_EQ(slots_prog.retune_cond_ext("prog", off_t, cap_ext, &err), RAD_OK);
        CHECK_EQ(slots_prog.retune_cond_ext("prog", bad_on_t, cap_ext, &err), RAD_E_INVAL);
        CHECK_EQ(slots_prog.retune_cond_ext("prog", ok_on_t, cap_ext, &err), RAD_OK);
    }

    std::filesystem::remove_all(dir);
}

#ifdef RAD_OMNI_ONLY
TEST(hats_draft_cvec_roundtrip_and_hostile_validation) {
    const std::string dir = radtest::tmpdir() + "/hats_draft_cvec_test";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);

    constexpr int64_t n = 16;
    constexpr int64_t n_layers = 8;
    constexpr int R = 4;
    constexpr int E = 4;
    constexpr int L_D = 5;
    std::string err;

    auto write_hats_case = [&](const std::string& path, const Json& man,
                               const std::vector<std::tuple<std::string, uint16_t, std::vector<uint8_t>, std::vector<uint64_t>>>& ts) {
        std::vector<HatsTensorWrite> wts;
        wts.reserve(ts.size());
        for (const auto& [nm, dt, bytes, shp] : ts) {
            HatsTensorWrite tw{};
            tw.name      = nm;
            tw.dtype     = dt;
            tw.shape     = shp;
            tw.data      = bytes.data();
            tw.byte_size = bytes.size();
            wts.push_back(std::move(tw));
        }
        CHECK_EQ(hats_write_file(path, man, wts, 2, "3.2.0", &err), RAD_OK);
    };
    auto f32_bytes = [](const std::vector<float>& v) {
        std::vector<uint8_t> b(v.size() * sizeof(float));
        std::memcpy(b.data(), v.data(), b.size());
        return b;
    };
    auto bf16_bytes = [](const std::vector<float>& v) {
        std::vector<uint8_t> b(v.size() * 2u);
        for (size_t i = 0; i < v.size(); ++i) {
            uint32_t u = 0;
            std::memcpy(&u, &v[i], 4);
            uint16_t bf = (uint16_t)(u >> 16);
            std::memcpy(b.data() + i * 2u, &bf, 2u);
        }
        return b;
    };

    /* 1. Valid CAST .hats with draft_cvec (sel_h site == L_D, F32 & BF16, pos_scale, pre-scaled). */
    auto make_cast_man = [&]() {
        Json m = Json::object();
        m["mode"] = "cast";
        m["scale"] = 2.0; /* trunk scale must NOT be applied to draft_cvec! */
        m["model_hint"] = "museglimmer";
        m["layer_range"] = Json::array({ 2, 6 });
        Json c = Json::object();
        c["router_layer"] = 2;
        c["n_routes"] = R;
        c["n_experts"] = E;
        c["router_bias"] = Json::array({ 0.0, 0.0, 0.0, 0.0 });
        c["route_map"] = Json::array({
            Json::array({ 0, 0, 0 }), Json::array({ 1, 1, 1 }),
            Json::array({ 2, 2, 2 }), Json::array({ -1, -1, -1 })
        });
        m["cast"] = c;
        Json dc = Json::object();
        dc["drafter_arch"] = "dflash2";
        dc["n_draft_layers"] = L_D;
        dc["n_embd"] = n;
        dc["site_range"] = Json::array({ L_D, L_D });
        dc["scale"] = 0.5;
        dc["pos_scale"] = Json::array({ 1.0, 0.75, 0.5 });
        dc["n_experts"] = 3;
        dc["expert_names"] = Json::array({ "df_code", "df_tools", "df_prose" });
        dc["route_map"] = Json::array({
            Json::array({ 0, 0, 0 }), Json::array({ 1, 1, 1 }),
            Json::array({ 2, 2, 2 }), Json::array({ -1, -1, -1 })
        });
        m["draft_cvec"] = dc;
        return m;
    };
    auto make_cast_ts = [&](uint16_t draft_dt, const std::vector<float>& draft_vals,
                            const std::string& draft_name = "draft.direction.5",
                            std::vector<uint64_t> draft_shape = {}) {
        if (draft_shape.empty()) draft_shape = { 3, (uint64_t) n };
        std::vector<std::tuple<std::string, uint16_t, std::vector<uint8_t>, std::vector<uint64_t>>> ts;
        ts.push_back({ "router.mu", HATS_DTYPE_F32, f32_bytes(std::vector<float>((size_t)n, 0.0f)), { (uint64_t)n } });
        ts.push_back({ "router.w",  HATS_DTYPE_F32, f32_bytes(std::vector<float>((size_t)(R * n), 0.1f)), { (uint64_t)R, (uint64_t)n } });
        for (int l = 2; l <= 6; ++l) {
            ts.push_back({ "direction." + std::to_string(l), HATS_DTYPE_F32,
                           f32_bytes(std::vector<float>((size_t)(E * n), 0.2f)), { (uint64_t)E, (uint64_t)n } });
        }
        if (!draft_name.empty()) {
            std::vector<uint8_t> db = (draft_dt == HATS_DTYPE_BF16) ? bf16_bytes(draft_vals) : f32_bytes(draft_vals);
            ts.push_back({ draft_name, draft_dt, std::move(db), std::move(draft_shape) });
        }
        return ts;
    };

    std::vector<float> df_raw((size_t)(3 * n), 0.0f);
    for (size_t i = 0; i < df_raw.size(); ++i) df_raw[i] = 2.0f + (float)(i % 5);

    const std::string p_cast = dir + "/cast_draft.hats";
    write_hats_case(p_cast, make_cast_man(), make_cast_ts(HATS_DTYPE_BF16, df_raw));
    HatsFile hf_chk;
    CHECK_EQ(hf_chk.open(p_cast, true, true, &err), RAD_OK);
    CHECK((hf_chk.header().flags & HATS_FLAG_HAS_DRAFT_CVEC) != 0u);

    ControlVector cv_cast;
    CHECK_EQ(control_vector_load(p_cast, "museglimmer", n, n_layers, &cv_cast, &err, {}, 1), RAD_OK);
    CHECK(cv_cast.has_draft_cvec_cast());
    CHECK(!cv_cast.has_draft_cvec_manual());
    CHECK(cv_cast.draft_cvec_phase_agnostic());
    CHECK_EQ(cv_cast.draft_cvec_n_layers, L_D);
    CHECK_EQ(cv_cast.draft_cvec_site_first, L_D);
    CHECK_EQ(cv_cast.draft_cvec_site_last, L_D);
    CHECK_EQ(cv_cast.draft_cvec_n_experts, 3);
    CHECK_NEAR(cv_cast.draft_cvec_pos_scale[0], 1.0f, 1e-6);
    CHECK_NEAR(cv_cast.draft_cvec_pos_scale[1], 0.75f, 1e-6);
    CHECK_NEAR(cv_cast.draft_cvec_pos_scale[2], 0.5f, 1e-6);
    CHECK_NEAR(cv_cast.draft_cvec_pos_scale[3], 1.0f, 1e-6);
    REQUIRE_EQ(cv_cast.draft_cvec_cast_dir.size(), (size_t)(3 * n));
    /* Pre-scaled strictly by draft_cvec.scale (0.5), NOT trunk scale (2.0)! */
    CHECK_NEAR(cv_cast.draft_cvec_cast_dir[0], 1.0f, 1e-2);
    CHECK_NEAR(cv_cast.draft_cvec_cast_dir[1], 1.5f, 1e-2);

    /* 2. Manual mode="add" .hats with draft_cvec + Arm Z (scale=0.0 present-but-zero). */
    auto make_man = [&](double dscale, int max_out, bool ov_cast) {
        Json m = Json::object();
        m["mode"] = "add";
        m["scale"] = 1.0;
        m["model_hint"] = "museglimmer";
        m["layer_range"] = Json::array({ 2, 4 });
        Json dc = Json::object();
        dc["drafter_arch"] = "dflash2";
        dc["n_draft_layers"] = L_D;
        dc["n_embd"] = n;
        dc["site_range"] = Json::array({ L_D, L_D });
        dc["scale"] = dscale;
        dc["max_output_tok"] = max_out;
        dc["override_cast"] = ov_cast;
        m["draft_cvec"] = dc;
        return m;
    };
    auto make_man_ts = [&](const std::vector<float>& dv, const std::string& dname = "draft.direction.5") {
        std::vector<std::tuple<std::string, uint16_t, std::vector<uint8_t>, std::vector<uint64_t>>> ts;
        for (int l = 2; l <= 4; ++l) {
            ts.push_back({ "direction." + std::to_string(l), HATS_DTYPE_F32,
                           f32_bytes(std::vector<float>((size_t)n, 0.25f)), { (uint64_t)n } });
        }
        if (!dname.empty()) {
            ts.push_back({ dname, HATS_DTYPE_F32, f32_bytes(dv), { (uint64_t)n } });
        }
        return ts;
    };

    const std::string p_man = dir + "/man_draft.hats";
    write_hats_case(p_man, make_man(0.25, 32, true), make_man_ts(std::vector<float>((size_t)n, 4.0f)));
    ControlVector cv_man;
    CHECK_EQ(control_vector_load(p_man, "museglimmer", n, n_layers, &cv_man, &err, {}, 1), RAD_OK);
    CHECK(cv_man.has_draft_cvec_manual());
    CHECK_EQ(cv_man.draft_cvec_max_output_tok, 32);
    CHECK(cv_man.draft_cvec_override_cast);
    REQUIRE_EQ(cv_man.draft_cvec_dir.size(), (size_t) n);
    CHECK_NEAR(cv_man.draft_cvec_dir[0], 1.0f, 1e-6);

    /* 2b. Manual mode="add" .hats with F16 draft.direction.5 round-trip. */
    {
        auto f32_to_f16 = [](float f) -> uint16_t {
            uint32_t u = 0; std::memcpy(&u, &f, 4);
            uint32_t sign = (u >> 16) & 0x8000u;
            int32_t exp = (int32_t)((u >> 23) & 0xFFu) - 127 + 15;
            uint32_t mant = u & 0x007FFFFFu;
            if (exp <= 0) return (uint16_t) sign;
            if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
            return (uint16_t)(sign | ((uint32_t) exp << 10) | (mant >> 13));
        };
        std::vector<uint8_t> f16_b((size_t) n * 2u);
        for (int64_t i = 0; i < n; ++i) {
            const uint16_t h = f32_to_f16(2.0f + 0.5f * (float)(i & 3));
            std::memcpy(f16_b.data() + (size_t) i * 2u, &h, 2);
        }
        std::vector<std::tuple<std::string, uint16_t, std::vector<uint8_t>, std::vector<uint64_t>>> ts;
        for (int l = 2; l <= 4; ++l)
            ts.push_back({ "direction." + std::to_string(l), HATS_DTYPE_F32,
                           f32_bytes(std::vector<float>((size_t)n, 0.25f)), { (uint64_t)n } });
        ts.push_back({ "draft.direction.5", HATS_DTYPE_F16, f16_b, { (uint64_t)n } });
        const std::string p_f16 = dir + "/man_f16.hats";
        write_hats_case(p_f16, make_man(0.5, 16, false), ts);
        ControlVector cv_f16;
        CHECK_EQ(control_vector_load(p_f16, "museglimmer", n, n_layers, &cv_f16, &err, {}, 1), RAD_OK);
        CHECK(cv_f16.has_draft_cvec_manual());
        REQUIRE_EQ(cv_f16.draft_cvec_dir.size(), (size_t) n);
        CHECK_NEAR(cv_f16.draft_cvec_dir[0], 1.0f, 1e-2);
        CHECK_NEAR(cv_f16.draft_cvec_dir[1], 1.25f, 1e-2);
    }

    /* Arm Z: present-but-zero (scale == 0.0 AND all-zero tensor) loads cleanly with exact zeros! */
    const std::string p_armz = dir + "/armz_draft.hats";
    write_hats_case(p_armz, make_man(0.0, 0, false), make_man_ts(std::vector<float>((size_t)n, 0.0f)));
    ControlVector cv_armz;
    CHECK_EQ(control_vector_load(p_armz, "museglimmer", n, n_layers, &cv_armz, &err, {}, 1), RAD_OK);
    CHECK(cv_armz.has_draft_cvec_manual());
    for (float v : cv_armz.draft_cvec_dir) CHECK_EQ(v, 0.0f);

    /* 3. Hostile / malformed manifests and tensors MUST all fail closed! */
    auto check_bad = [&](const std::string& tag, const Json& m,
                         const std::vector<std::tuple<std::string, uint16_t, std::vector<uint8_t>, std::vector<uint64_t>>>& ts) {
        const std::string p = dir + "/" + tag + ".hats";
        write_hats_case(p, m, ts);
        ControlVector tmp;
        CHECK(control_vector_load(p, "museglimmer", n, n_layers, &tmp, &err, {}, 1) < 0);
    };

    /* Mid-layer site_range rejected in Phase 2A */
    { Json m = make_cast_man(); m["draft_cvec"]["site_range"] = Json::array({ 0, L_D }); check_bad("mid_site", m, make_cast_ts(HATS_DTYPE_F32, df_raw)); }
    /* OOB site tensor */
    check_bad("oob_site_tensor", make_cast_man(), make_cast_ts(HATS_DTYPE_F32, df_raw, "draft.direction.3"));
    /* Missing required draft.direction.5 */
    check_bad("missing_tensor", make_cast_man(), make_cast_ts(HATS_DTYPE_F32, df_raw, ""));
    /* Oversized n_draft_layers = 9 */
    { Json m = make_cast_man(); m["draft_cvec"]["n_draft_layers"] = 9; m["draft_cvec"]["site_range"] = Json::array({ 9, 9 }); check_bad("nl_9", m, make_cast_ts(HATS_DTYPE_F32, df_raw, "draft.direction.9")); }
    /* Oversized n_experts = 17 */
    { Json m = make_cast_man(); m["draft_cvec"]["n_experts"] = 17; check_bad("ne_17", m, make_cast_ts(HATS_DTYPE_F32, df_raw)); }
    /* Out-of-bounds pos_scale (8.5 > 7.99 and >32 entries) */
    { Json m = make_cast_man(); m["draft_cvec"]["pos_scale"] = Json::array({ 8.5 }); check_bad("ps_hi", m, make_cast_ts(HATS_DTYPE_F32, df_raw)); }
    { Json m = make_cast_man(); Json arr = Json::array(); for (int i = 0; i < 33; ++i) arr.push_back(1.0); m["draft_cvec"]["pos_scale"] = arr; check_bad("ps_33", m, make_cast_ts(HATS_DTYPE_F32, df_raw)); }
    /* Non-uniform / non-1.0 pos_scale on manual slot (including 1-element [2.0] whose tail is 1.0!) */
    { Json m = make_man(1.0, 0, false); m["draft_cvec"]["pos_scale"] = Json::array({ 1.0, 0.5 }); check_bad("man_pos_scale", m, make_man_ts(std::vector<float>((size_t)n, 1.0f))); }
    { Json m = make_man(1.0, 0, false); m["draft_cvec"]["pos_scale"] = Json::array({ 2.0 }); check_bad("man_pos_scale_1", m, make_man_ts(std::vector<float>((size_t)n, 1.0f))); }
    /* override_cast on CAST manifest rejected */
    { Json m = make_cast_man(); m["draft_cvec"]["override_cast"] = true; check_bad("cast_ov", m, make_cast_ts(HATS_DTYPE_F32, df_raw)); }
    /* Conditional projection (condition_layer >= 1) + draft_cvec rejected in Phase 2A */
    {
        Json m = make_man(1.0, 0, false);
        m["mode"] = "project";
        m["condition_layer"] = 2;
        m["condition_threshold"] = 0.2;
        std::vector<float> u((size_t)n, 0.0f); u[0] = 1.0f;
        check_bad("man_cond_draft", m, make_man_ts(u));
    }
    /* Post-scaling F32 overflow rejected by loader (`1e38 * 100.0 -> inf`) */
    check_bad("scale_overflow", make_man(100.0, 0, false), make_man_ts(std::vector<float>((size_t)n, 1e38f)));
    /* route_map on manual slot */
    { Json m = make_man(1.0, 0, false); m["draft_cvec"]["route_map"] = Json::array({ Json::array({ 0, 0, 0 }) }); check_bad("man_rmap", m, make_man_ts(std::vector<float>((size_t)n, 1.0f))); }
    /* OOB route_map expert */
    { Json m = make_cast_man(); m["draft_cvec"]["route_map"][0][0] = 3; check_bad("rmap_oob", m, make_cast_ts(HATS_DTYPE_F32, df_raw)); }
    /* n_embd mismatch */
    { Json m = make_cast_man(); m["draft_cvec"]["n_embd"] = n + 4; check_bad("nembd_mis", m, make_cast_ts(HATS_DTYPE_F32, df_raw)); }
    /* Unsupported drafter_arch */
    { Json m = make_cast_man(); m["draft_cvec"]["drafter_arch"] = "mtp"; check_bad("arch_mtp", m, make_cast_ts(HATS_DTYPE_F32, df_raw)); }
    /* Tensor without draft_cvec manifest section */
    { Json m = make_cast_man(); m.erase("draft_cvec"); check_bad("no_sec", m, make_cast_ts(HATS_DTYPE_F32, df_raw)); }
    /* Truncated / wrong shape draft tensor */
    check_bad("bad_shape", make_cast_man(), make_cast_ts(HATS_DTYPE_F32, std::vector<float>((size_t)(2 * n), 1.0f), "draft.direction.5", { 2, (uint64_t) n }));
    /* Non-finite NaN tensor rejected by hats_serialize AND by control_vector_load_memory
     * when raw tensor bytes inside an already-serialized .hats blob are corrupted to NaN! */
    {
        std::vector<float> bad_nan((size_t) n, 1.0f);
        bad_nan[3] = std::numeric_limits<float>::quiet_NaN();
        std::vector<uint8_t> blob;
        std::vector<HatsTensorWrite> wts;
        std::vector<uint8_t> nb = f32_bytes(bad_nan);
        HatsTensorWrite tw{ "draft.direction.5", HATS_DTYPE_F32, { (uint64_t)n }, nb.data(), nb.size() };
        wts.push_back(tw);
        CHECK(hats_serialize(make_man(1.0, 0, false), wts, 2, "3.2.0", &blob, &err) < 0);

        /* Now serialize a valid bundle with a unique sentinel value (7.75f) in draft.direction.5,
         * patch that exact F32 word to quiet NaN inside the binary blob, and prove the loader
         * itself fails closed! */
        std::vector<uint8_t> good_blob;
        std::vector<float> dir_l((size_t) n, 0.25f);
        std::vector<float> dir_d((size_t) n, 7.75f);
        std::vector<uint8_t> bl = f32_bytes(dir_l), bd = f32_bytes(dir_d);
        std::vector<HatsTensorWrite> gw;
        for (int l = 2; l <= 4; ++l)
            gw.push_back({ "direction." + std::to_string(l), HATS_DTYPE_F32, { (uint64_t)n }, bl.data(), bl.size() });
        gw.push_back({ "draft.direction.5", HATS_DTYPE_F32, { (uint64_t)n }, bd.data(), bd.size() });
        REQUIRE_EQ(hats_serialize(make_man(1.0, 0, false), gw, 2, "3.2.0", &good_blob, &err), RAD_OK);
        uint32_t sent_bits = 0, nan_bits = 0x7FC00000u;
        float sent_f = 7.75f;
        std::memcpy(&sent_bits, &sent_f, 4);
        bool patched = false;
        for (size_t off = sizeof(HatsHeader); off + 4 <= good_blob.size(); off += 4) {
            uint32_t w = 0;
            std::memcpy(&w, good_blob.data() + off, 4);
            if (w == sent_bits) {
                std::memcpy(good_blob.data() + off, &nan_bits, 4);
                patched = true;
                break;
            }
        }
        REQUIRE(patched);
        ControlVector corrupt_cv;
        CHECK(control_vector_load_memory(good_blob.data(), good_blob.size(), "corrupt_nan.hats",
                                         "museglimmer", n, n_layers, &corrupt_cv, &err, {}, 1) < 0);
    }

    std::filesystem::remove_all(dir);
}

TEST(draft_cvec_cext_fourcc_and_synthetic_causal_capture_indexing) {
    using namespace rad::arch;
    /* 1. Cross-header ABI parity between core (cvec.h) and arch (rad_block_hc.h). */
    static_assert(sizeof(DraftCvecDesc) == sizeof(HcDraftCvecDesc), "DraftCvecDesc size parity");
    static_assert(sizeof(CvecExtTrailer) == sizeof(HcCvecExtTrailer), "CvecExtTrailer size parity");
    static_assert(offsetof(CvecExtTrailer, magic) == offsetof(HcCvecExtTrailer, magic));
    static_assert(offsetof(CvecExtTrailer, version) == offsetof(HcCvecExtTrailer, version));
    static_assert(offsetof(CvecExtTrailer, flags) == offsetof(HcCvecExtTrailer, flags));
    static_assert(offsetof(CvecExtTrailer, softshield) == offsetof(HcCvecExtTrailer, softshield));
    static_assert(offsetof(CvecExtTrailer, draft_cvec) == offsetof(HcCvecExtTrailer, draft_cvec));
    static_assert(offsetof(DraftCvecDesc, cast_dir) == offsetof(HcDraftCvecDesc, cast_dir));
    static_assert(offsetof(DraftCvecDesc, slot_dir) == offsetof(HcDraftCvecDesc, slot_dir));
    static_assert(offsetof(DraftCvecDesc, pos_scale) == offsetof(HcDraftCvecDesc, pos_scale));
    static_assert(kCvecExtMagic == HC_CVEC_EXT_MAGIC);
    static_assert(kDraftCvecMagic == HC_DRAFT_CVEC_MAGIC);
    static_assert(kSoftShieldTapMagic == HC_SOFTSHIELD_TAP_MAGIC);
    static_assert(kDraftCvecMaxSteps == HC_DRAFT_MAX_STEPS);

    /* Verify exact little-endian FourCC byte encodings: "CEXT", "DFCV", "THSS". */
    {
        char cext[4], dfcv[4], thss[4];
        std::memcpy(cext, &kCvecExtMagic, 4);
        std::memcpy(dfcv, &kDraftCvecMagic, 4);
        std::memcpy(thss, &kSoftShieldTapMagic, 4);
        CHECK_EQ(std::memcmp(cext, "CEXT", 4), 0);
        CHECK_EQ(std::memcmp(dfcv, "DFCV", 4), 0);
        CHECK_EQ(std::memcmp(thss, "THSS", 4), 0);
    }

    /* 2. Pack CvecExtTrailer on BOTH even (52) and odd (53) n_layers via core helper and read
     *    back through BOTH arch readers (`hc_read_draft_cvec` + `hc_cast_read_softshield_tap`). */
    float dummy_dir[4] = {};
    int32_t dummy_rmap[6] = {};
    int32_t dummy_seq[8] = {};
    int64_t dummy_rt[4] = {};
    for (int64_t nl : { int64_t(52), int64_t(53) }) {
        std::vector<float> base((size_t) nl, 1.25f);
        CvecExtTrailer ext{};
        ext.magic   = kCvecExtMagic;
        ext.version = 1u;
        ext.flags   = kCvecExtFlagSoftShield | kCvecExtFlagDraftCvec;
        ext.softshield.magic     = kSoftShieldTapMagic;
        ext.softshield.layer_idx = 15;
        ext.softshield.tap_dev   = dummy_dir;
        ext.softshield.rt        = dummy_rt;
        ext.draft_cvec.magic          = kDraftCvecMagic;
        ext.draft_cvec.flags          = kDraftCvecFlagCast | kDraftCvecFlagManual;
        ext.draft_cvec.n_draft_layers = 5;
        ext.draft_cvec.site_first     = 5;
        ext.draft_cvec.site_last      = 5;
        ext.draft_cvec.n_sites        = 1;
        ext.draft_cvec.n_routes       = 2;
        ext.draft_cvec.n_experts      = 2;
        ext.draft_cvec.n_slots        = kCvecMaxSlots;
        ext.draft_cvec.n_embd         = 6656;
        ext.draft_cvec.cast_dir       = dummy_dir;
        ext.draft_cvec.cast_rmap      = dummy_rmap;
        ext.draft_cvec.slot_dir       = dummy_dir;
        ext.draft_cvec.pos_scale[0]   = 1.0f;
        ext.draft_cvec.pos_scale[1]   = 0.5f;

        std::vector<float> packed;
        cvec_pack_ext_trailer(base, nl, ext, &packed);
        REQUIRE_EQ(packed.size(), (size_t) nl + kCvecExtTrailerFloats);

        RadControlVector view{};
        view.n_layers       = nl;
        view.n_embd         = 6656;
        view.scales         = packed.data();
        view.cast_n_routes  = 2;
        view.cast_seq_route = dummy_seq;
        view.cast_max_slots = (int64_t)((1ull << 63) | 4352ull);

        HcDraftCvecDesc arch_dcv{};
        CHECK(hc_read_draft_cvec(&view, &arch_dcv));
        CHECK_EQ(arch_dcv.magic, HC_DRAFT_CVEC_MAGIC);
        CHECK_EQ(arch_dcv.n_draft_layers, 5);
        CHECK_EQ(arch_dcv.n_embd, 6656);
        CHECK_EQ(arch_dcv.cast_dir, dummy_dir);
        CHECK_EQ(arch_dcv.slot_dir, dummy_dir);
        CHECK_NEAR(arch_dcv.pos_scale[1], 0.5f, 1e-6);

        HcSoftShieldTapDesc arch_ss{};
        CHECK(hc_cast_read_softshield_tap(&view, &arch_ss));
        CHECK_EQ(arch_ss.magic, HC_SOFTSHIELD_TAP_MAGIC);
        CHECK_EQ(arch_ss.layer_idx, 15);
        CHECK_EQ(arch_ss.tap_dev, dummy_dir);
    }

    /* 3. Mandatory synthetic known-token causal indexing test:
     *    In verify step [anchor, d_1, d_2, d_3, d_4, d_5] (d = 5, A_t = 3, bonus = 99):
     *    - b_hout[k - 1] (NOT b_hout[k]) predicts y_k!
     *    - logits[k - 1] has argmax == y_k for every valid on-policy k in 1..min(A_t + 1, d)! */
    {
        constexpr int32_t d = 5;
        constexpr int32_t A_t = 3;
        constexpr int32_t bonus_tok = 99;
        constexpr int64_t D = 8;
        constexpr int64_t V = 128;
        constexpr int32_t top_k = 4;
        const int32_t draft_tokens[d] = { 10, 20, 30, 40, 50 };
        const int32_t expected_y[d]   = { 10, 20, 30, 99, 77 };

        /* 1 + d rows of b_hout and logits; row r predicts token y_{r+1} (row d is bonus). */
        std::vector<float> b_hout((size_t)(d + 1) * (size_t) D, 0.0f);
        std::vector<float> logits((size_t)(d + 1) * (size_t) V, -5.0f);
        for (int32_t r = 0; r <= d; ++r) {
            b_hout[(size_t) r * (size_t) D + 0] = 1000.0f + (float) r;
            b_hout[(size_t) r * (size_t) D + 1] = (float)(r < d ? expected_y[r] : 123);
            if (r < d) {
                logits[(size_t) r * (size_t) V + (size_t) expected_y[r]] = 12.0f + (float) r;
                logits[(size_t) r * (size_t) V + (size_t)((expected_y[r] + 1) % V)] = 4.0f;
            }
        }

        int32_t n_valid = 0;
        std::vector<int32_t> target_toks, top_ids;
        std::vector<uint8_t> hout_valid;
        std::vector<float> z_tgt, top_logits;
        CHECK(dflash_capture_extract_verify_rows(
            b_hout.data(), (size_t) D * sizeof(float), d + 1,
            logits.data(), V, V,
            draft_tokens, d, A_t, bonus_tok, top_k,
            &n_valid, &target_toks, &hout_valid, &z_tgt, &top_ids, &top_logits));
        REQUIRE_EQ(n_valid, 4); /* min(3 + 1, 5) == 4 */
        REQUIRE_EQ(target_toks.size(), 4u);
        REQUIRE_EQ(hout_valid.size(), 4u * (size_t) D * sizeof(float));
        for (int32_t r = 0; r < n_valid; ++r) {
            /* Exact causal check: row r == k - 1 predicts y_k == expected_y[r]. */
            CHECK_EQ(target_toks[(size_t) r], expected_y[r]);
            CHECK_EQ(top_ids[(size_t) r * (size_t) top_k + 0], expected_y[r]);
            CHECK_NEAR(top_logits[(size_t) r * (size_t) top_k + 0], 12.0f + (float) r, 1e-5);
            float h0 = 0.0f, h1 = 0.0f;
            std::memcpy(&h0, hout_valid.data() + (size_t) r * (size_t) D * sizeof(float), 4);
            std::memcpy(&h1, hout_valid.data() + (size_t) r * (size_t) D * sizeof(float) + 4, 4);
            /* Must be b_hout[k - 1] (1000 + r), NEVER b_hout[k] (1000 + r + 1)! */
            CHECK_NEAR(h0, 1000.0f + (float) r, 1e-6);
            CHECK_NEAR(h1, (float) expected_y[r], 1e-6);
            /* Verify exact full-vocab logsumexp Z_tgt. */
            double m = 12.0 + (double) r;
            double se = 1.0 + std::exp(4.0 - m) + (double)(V - 2) * std::exp(-5.0 - m);
            CHECK_NEAR(z_tgt[(size_t) r], (float)(m + std::log(se)), 1e-4);
        }

        /* Boundary case: A_t == 0 -> n_valid == 1 (row 0 predicts bonus_tok). */
        CHECK(dflash_capture_extract_verify_rows(
            b_hout.data(), (size_t) D * sizeof(float), d + 1,
            nullptr, 0, 0, draft_tokens, d, 0, bonus_tok, 0,
            &n_valid, &target_toks, &hout_valid, nullptr, nullptr, nullptr));
        CHECK_EQ(n_valid, 1);
        CHECK_EQ(target_toks[0], bonus_tok);

        /* Boundary case: A_t == d -> n_valid == d (rows 0..d-1, never row d!). */
        CHECK(dflash_capture_extract_verify_rows(
            b_hout.data(), (size_t) D * sizeof(float), d + 1,
            nullptr, 0, 0, draft_tokens, d, d, bonus_tok, 0,
            &n_valid, &target_toks, &hout_valid, nullptr, nullptr, nullptr));
        CHECK_EQ(n_valid, d);
        for (int32_t r = 0; r < d; ++r) CHECK_EQ(target_toks[(size_t) r], draft_tokens[r]);
    }
}
#endif /* RAD_OMNI_ONLY */

RAD_TEST_MAIN()
