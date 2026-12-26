/* omni_patch_test.cpp -- Unit & crash-recovery breaker tests for .omnipatch v1 delta updaters.
 *
 * OMNI-ONLY — DO NOT UPSTREAM (Omni-Only: true (do not upstream))
 *
 * Covers:
 *   1. SemVer -omni.N post-release ordering & validation
 *   2. Exact-source diff -> inspect -> patch roundtrip with RELOCATE_SECTION & byte-exact SHA-256
 *   3. Mode A (in-place journaled) & Mode B (-o out-of-place no-clobber / --force) + idempotency
 *   4. Crash-recovery fault injection at EVERY transaction stage + OmniFile::open() fail-closed
 *   5. Corrupted rollback journal rejection
 *   6. Wrong base_weights_sha256 (metadata AND silent on-disk weight bitflip)
 *   7. Incompatible min_engine_semver / container_abi & downgrade refusal
 *   8. Malformed / oversized (>64 MiB) / overlapping / WEIGHTS-op / bad-CRC32 patch rejection
 *   9. Symlink O_NOFOLLOW rejection (target .omni and .omnipatch)
 *  10. Wildcard patch mode & concurrent LOCK_SH exclusion
 */
#include "rad_test.h"

#include "format/crypto_hash.h"
#include "format/hats.h"
#include "format/omni.h"
#include "format/omni_canonical.h"
#include "format/omni_patch.h"
#include "omni_patch_format.h"

#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

using namespace rad;
namespace fs = std::filesystem;

namespace {

struct TempDir {
    std::string path;
    TempDir() : path(radtest::make_tmp_dir("omnipatch")) {}
};

void write_bytes_file(const std::string& path, const void* data, size_t n) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    REQUIRE(f.is_open());
    if (n > 0) f.write(static_cast<const char*>(data), (std::streamsize)n);
    f.flush();
    REQUIRE(f.good());
}

std::string sha256_file_hex(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    CHECK(f.is_open());
    if (!f.is_open()) return {};
    Sha256 sha;
    std::vector<char> buf(65536);
    while (f) {
        f.read(buf.data(), (std::streamsize)buf.size());
        const std::streamsize got = f.gcount();
        if (got > 0) sha.update(buf.data(), (size_t)got);
    }
    const auto d = sha.finish();
    return sha256_to_hex(d.data());
}

void write_synth_hats(const std::string& path, float seed, uint32_t art_ver,
                      const std::string& semver) {
    Json man = Json::object();
    man["mode"]        = "vector";
    man["scale"]       = 1.0;
    man["model_hint"]  = "qwen4";
    man["layer_range"] = Json::array({ 2, 3 });

    std::vector<float> d2(16, seed);
    std::vector<float> d3(16, seed + 0.5f);
    std::vector<HatsTensorWrite> tensors = {
        { "direction.2", HATS_DTYPE_F32, { 16u }, d2.data(), d2.size() * sizeof(float) },
        { "direction.3", HATS_DTYPE_F32, { 16u }, d3.data(), d3.size() * sizeof(float) },
    };
    std::string err;
    REQUIRE_EQ(hats_write_file(path, man, tensors, art_ver, semver, &err), RAD_OK);
}

void write_synth_weights(const std::string& path, size_t bytes, uint8_t tag) {
    std::vector<uint8_t> data(bytes);
    for (size_t i = 0; i < bytes; ++i)
        data[i] = (uint8_t)((i * 131u + tag) & 0xffu);
    if (bytes >= 4) std::memcpy(data.data(), "RAD1", 4);
    write_bytes_file(path, data.data(), data.size());
}

struct SynthPair {
    TempDir     tmp;
    std::string weights_path;
    std::string v1_path;
    std::string v2_path;
    std::string patch_path;

    SynthPair() {
        weights_path = tmp.path + "/weights.rad";
        write_synth_weights(weights_path, 20000, 0x33);

        const std::string h_auto_v1 = tmp.path + "/auto_v1.hats";
        const std::string h_auto_v2 = tmp.path + "/auto_v2.hats";
        const std::string h_de_same = tmp.path + "/prose_de.hats";
        const std::string h_en_v1   = tmp.path + "/prose_en_v1.hats";
        const std::string h_en_v2   = tmp.path + "/prose_en_v2.hats";
        const std::string h_unc_v2  = tmp.path + "/auto_unc_v2.hats";

        write_synth_hats(h_auto_v1, 1.0f, 1, "3.1.1");
        write_synth_hats(h_auto_v2, 2.0f, 2, "3.2.0");
        write_synth_hats(h_de_same, 3.0f, 1, "3.1.1");
        write_synth_hats(h_en_v1,   4.0f, 1, "3.1.1");
        write_synth_hats(h_en_v2,   5.0f, 2, "3.2.0");
        write_synth_hats(h_unc_v2,  6.0f, 2, "3.2.0");

        v1_path = tmp.path + "/model_v1.omni";
        v2_path = tmp.path + "/model_v2.omni";
        patch_path = tmp.path + "/v1_to_v2.omnipatch";

        std::string err;
        OmniPackOptions p1;
        p1.out_path         = v1_path;
        p1.weights_path     = weights_path;
        p1.artifact_version = 1;
        p1.artifact_semver  = "3.1.1";
        p1.model_name       = "test-model";
        p1.created_epoch    = 1766500000ull;
        p1.hats = {
            { "auto",     h_auto_v1, true  },
            { "prose_de", h_de_same, false },
            { "prose_en", h_en_v1,   false },
        };
        REQUIRE_EQ(omni_pack(p1, &err), RAD_OK);

        OmniPackOptions p2;
        p2.out_path         = v2_path;
        p2.weights_path     = weights_path;
        p2.artifact_version = 2;
        p2.artifact_semver  = "3.2.0";
        p2.model_name       = "test-model";
        p2.created_epoch    = 1766600000ull;
        p2.hats = {
            { "auto",            h_auto_v2, true  },
            { "prose_de",        h_de_same, false }, /* unchanged -> RELOCATE_SECTION */
            { "prose_en",        h_en_v2,   false },
            { "auto_uncensored", h_unc_v2,  false },
        };
        REQUIRE_EQ(omni_pack(p2, &err), RAD_OK);

        OmniPatchDiffOptions dopts;
        dopts.old_omni_path     = v1_path;
        dopts.new_omni_path     = v2_path;
        dopts.out_patch_path    = patch_path;
        dopts.min_engine_semver = "3.2.0";
        REQUIRE_EQ(omni_patch_diff(dopts, &err), RAD_OK);
    }
};

}  /* namespace */

TEST(semver_omni_post_release_ordering) {
    bool ok = false;
    CHECK(omni_is_valid_semver("3.2.0"));
    CHECK(omni_is_valid_semver("v3.2.0-omni.1"));
    CHECK(omni_is_valid_semver("3.2.0-rc.1"));
    CHECK(!omni_is_valid_semver(""));
    CHECK(!omni_is_valid_semver("3.2"));
    CHECK(!omni_is_valid_semver("3.2.0-"));
    CHECK(!omni_is_valid_semver("3.2.0 bad"));

    CHECK(omni_compare_semver("3.2.0-rc.1", "3.2.0", &ok) < 0 && ok);
    CHECK(omni_compare_semver("3.2.0", "3.2.0-omni.1", &ok) < 0 && ok);
    CHECK(omni_compare_semver("3.2.0-omni.1", "3.2.0-omni.2", &ok) < 0 && ok);
    CHECK(omni_compare_semver("3.2.0-omni.2", "3.2.0-omni.10", &ok) < 0 && ok);
    CHECK(omni_compare_semver("3.2.0-omni.10", "3.2.1", &ok) < 0 && ok);
    CHECK(omni_compare_semver("v3.2.0-omni.1", "3.2.0-omni.1+build42", &ok) == 0 && ok);
}

TEST(exact_diff_inspect_patch_roundtrip_byte_exact) {
    SynthPair sp;
    std::string err;

    /* 1. Inspect generated patch: confirm < 1 MB and prose_de uses zero-payload RELOCATE_SECTION. */
    OmniPatchInspectResult insp;
    REQUIRE_EQ(omni_patch_inspect(sp.patch_path, &insp, &err), RAD_OK);
    CHECK(insp.file_size < (1u << 20));
    CHECK_EQ(insp.header.source_artifact_version, 1u);
    CHECK_EQ(insp.header.target_artifact_version, 2u);
    CHECK_EQ(insp.header.container_abi, OMNI_FORMAT_MAJOR_V1);

    bool saw_relocate_de = false;
    bool saw_upsert_auto = false;
    bool saw_upsert_manifest = false;
    for (const auto& op : insp.ops) {
        if (op.section_type == OMNI_SEC_HATS && std::string(op.name) == "prose_de") {
            CHECK_EQ(op.op_kind, (uint32_t)OMNIPATCH_OP_RELOCATE_SECTION);
            CHECK_EQ(op.payload_offset, 0ull);
            saw_relocate_de = true;
        }
        if (op.section_type == OMNI_SEC_HATS && std::string(op.name) == "auto") {
            CHECK_EQ(op.op_kind, (uint32_t)OMNIPATCH_OP_UPSERT_SECTION);
            saw_upsert_auto = true;
        }
        if (op.section_type == OMNI_SEC_MANIFEST) {
            CHECK_EQ(op.op_kind, (uint32_t)OMNIPATCH_OP_UPSERT_SECTION);
            saw_upsert_manifest = true;
        }
    }
    CHECK(saw_relocate_de);
    CHECK(saw_upsert_auto);
    CHECK(saw_upsert_manifest);

    const std::string expected_v2_sha = sha256_file_hex(sp.v2_path);
    OmniFile v2_ref;
    REQUIRE_EQ(v2_ref.open(sp.v2_path, /*verify_all_sections=*/true, &err), RAD_OK);

    /* 2. Mode A (in-place journaled patch) on a copy of v1 -> exact byte-for-byte match with v2! */
    const std::string target_a = sp.tmp.path + "/target_mode_a.omni";
    fs::copy_file(sp.v1_path, target_a);

    /* Dry-run leaves target untouched. */
    const std::string v1_sha = sha256_file_hex(target_a);
    OmniPatchApplyOptions dry_opts;
    dry_opts.target_omni_path = target_a;
    dry_opts.patch_path       = sp.patch_path;
    dry_opts.dry_run          = true;
    OmniPatchApplyResult dry_res;
    REQUIRE_EQ(omni_patch_apply(dry_opts, &dry_res, &err), RAD_OK);
    CHECK(dry_res.dry_run);
    CHECK(!dry_res.already_patched);
    CHECK_EQ(sha256_file_hex(target_a), v1_sha);

    /* Real in-place apply. */
    OmniPatchApplyOptions a_opts;
    a_opts.target_omni_path = target_a;
    a_opts.patch_path       = sp.patch_path;
    OmniPatchApplyResult a_res;
    REQUIRE_EQ(omni_patch_apply(a_opts, &a_res, &err), RAD_OK);
    CHECK(!a_res.already_patched);
    CHECK_EQ(a_res.old_artifact_version, 1u);
    CHECK_EQ(a_res.new_artifact_version, 2u);
    CHECK_EQ(a_res.final_whole_file_sha256, expected_v2_sha);
    CHECK_EQ(a_res.final_directory_sha256, v2_ref.directory_sha256_hex());
    CHECK_EQ(sha256_file_hex(target_a), expected_v2_sha);
    CHECK(!fs::exists(OmniFile::rollback_journal_path(target_a)));

    /* Full container verification passes. */
    OmniFile check_a;
    REQUIRE_EQ(check_a.open(target_a, /*verify_all_sections=*/true, &err), RAD_OK);
    CHECK_EQ(check_a.artifact_version(), 2u);
    CHECK_EQ(check_a.artifact_semver(), std::string("3.2.0"));
    CHECK_EQ(check_a.hats_sections().size(), 4u);
    check_a.close();

    /* Idempotent re-apply returns RAD_OK with already_patched == true. */
    OmniPatchApplyResult idem_res;
    REQUIRE_EQ(omni_patch_apply(a_opts, &idem_res, &err), RAD_OK);
    CHECK(idem_res.already_patched);

    /* 3. Mode B (-o out-of-place copy) with no-clobber & --force. */
    const std::string out_b = sp.tmp.path + "/target_mode_b.omni";
    OmniPatchApplyOptions b_opts;
    b_opts.target_omni_path = sp.v1_path;
    b_opts.patch_path       = sp.patch_path;
    b_opts.out_omni_path    = out_b;
    OmniPatchApplyResult b_res;
    REQUIRE_EQ(omni_patch_apply(b_opts, &b_res, &err), RAD_OK);
    CHECK_EQ(sha256_file_hex(out_b), expected_v2_sha);
    CHECK_EQ(sha256_file_hex(sp.v1_path), v1_sha); /* source untouched */

    /* No-clobber default refuses overwriting existing out_b. */
    CHECK(omni_patch_apply(b_opts, nullptr, &err) != RAD_OK);
    /* --force allows overwrite. */
    b_opts.force = true;
    REQUIRE_EQ(omni_patch_apply(b_opts, &b_res, &err), RAD_OK);
    CHECK_EQ(sha256_file_hex(out_b), expected_v2_sha);
}

TEST(crash_recovery_fault_injection_and_fail_closed_open) {
    SynthPair sp;
    const std::string v1_sha = sha256_file_hex(sp.v1_path);
    const std::string v2_sha = sha256_file_hex(sp.v2_path);
    std::string err;

    /* 1. AfterJournalTmpWrite: uncommitted tmp left; OmniFile::open still works; recover cleans tmp. */
    {
        const std::string tgt = sp.tmp.path + "/fault_tmp.omni";
        fs::copy_file(sp.v1_path, tgt);
        omni_patch_set_fault_injection(OmniPatchFaultPoint::AfterJournalTmpWrite);
        OmniPatchApplyOptions opts{ tgt, sp.patch_path };
        CHECK(omni_patch_apply(opts, nullptr, &err) != RAD_OK);

        OmniFile of;
        REQUIRE_EQ(of.open(tgt, false, &err), RAD_OK);
        of.close();

        OmniPatchRecoverResult rres;
        REQUIRE_EQ(omni_patch_recover(tgt, &rres, &err), RAD_OK);
        CHECK(rres.action == OmniPatchRecoverResult::Action::StaleTempCleaned);
        CHECK_EQ(sha256_file_hex(tgt), v1_sha);
    }

    /* 2. AfterJournalRename: committed journal exists -> OmniFile::open MUST fail closed! */
    {
        const std::string tgt = sp.tmp.path + "/fault_rename.omni";
        fs::copy_file(sp.v1_path, tgt);
        omni_patch_set_fault_injection(OmniPatchFaultPoint::AfterJournalRename);
        OmniPatchApplyOptions opts{ tgt, sp.patch_path };
        CHECK(omni_patch_apply(opts, nullptr, &err) != RAD_OK);

        OmniFile of;
        CHECK_EQ(of.open(tgt, false, &err), RAD_E_STATE);
        CHECK(err.find("omni-cvec recover") != std::string::npos);

        OmniPatchRecoverResult rres;
        REQUIRE_EQ(omni_patch_recover(tgt, &rres, &err), RAD_OK);
        CHECK(rres.action == OmniPatchRecoverResult::Action::UntouchedOriginalCleaned);
        CHECK_EQ(sha256_file_hex(tgt), v1_sha);
        REQUIRE_EQ(of.open(tgt, true, &err), RAD_OK);
    }

    /* 3. AfterTailWrite: partial tail written with old header -> fail closed -> recover rolls back to v1! */
    {
        const std::string tgt = sp.tmp.path + "/fault_tail.omni";
        fs::copy_file(sp.v1_path, tgt);
        omni_patch_set_fault_injection(OmniPatchFaultPoint::AfterTailWrite);
        OmniPatchApplyOptions opts{ tgt, sp.patch_path };
        CHECK(omni_patch_apply(opts, nullptr, &err) != RAD_OK);

        OmniFile of;
        CHECK_EQ(of.open(tgt, false, &err), RAD_E_STATE);

        OmniPatchRecoverResult rres;
        REQUIRE_EQ(omni_patch_recover(tgt, &rres, &err), RAD_OK);
        CHECK(rres.action == OmniPatchRecoverResult::Action::RolledBackToOriginal);
        CHECK_EQ(sha256_file_hex(tgt), v1_sha);
        REQUIRE_EQ(of.open(tgt, true, &err), RAD_OK);
        CHECK_EQ(of.artifact_version(), 1u);
    }

    /* 4. AfterHeaderWrite & BeforeJournalUnlink: target is ALREADY valid v2 -> recover MUST finalize v2 (NEVER clobber!) */
    for (OmniPatchFaultPoint fp : { OmniPatchFaultPoint::AfterHeaderWrite,
                                    OmniPatchFaultPoint::BeforeJournalUnlink }) {
        const std::string tgt = sp.tmp.path + "/fault_commit_" + std::to_string((int)fp) + ".omni";
        fs::copy_file(sp.v1_path, tgt);
        omni_patch_set_fault_injection(fp);
        OmniPatchApplyOptions opts{ tgt, sp.patch_path };
        CHECK(omni_patch_apply(opts, nullptr, &err) != RAD_OK);

        OmniFile of;
        CHECK_EQ(of.open(tgt, false, &err), RAD_E_STATE);

        OmniPatchRecoverResult rres;
        REQUIRE_EQ(omni_patch_recover(tgt, &rres, &err), RAD_OK);
        CHECK(rres.action == OmniPatchRecoverResult::Action::CompletedTargetFinalized);
        CHECK_EQ(sha256_file_hex(tgt), v2_sha);
        REQUIRE_EQ(of.open(tgt, true, &err), RAD_OK);
        CHECK_EQ(of.artifact_version(), 2u);
    }

    /* 5. Corrupted rollback journal: OmniFile::open fails closed AND recover refuses automatic restore! */
    {
        const std::string tgt = sp.tmp.path + "/fault_corrupt_rb.omni";
        fs::copy_file(sp.v1_path, tgt);
        omni_patch_set_fault_injection(OmniPatchFaultPoint::AfterTailWrite);
        OmniPatchApplyOptions opts{ tgt, sp.patch_path };
        CHECK(omni_patch_apply(opts, nullptr, &err) != RAD_OK);

        const std::string rb = OmniFile::rollback_journal_path(tgt);
        const int rfd = ::open(rb.c_str(), O_RDWR | O_CLOEXEC);
        REQUIRE(rfd >= 0);
        uint8_t b = 0;
        REQUIRE_EQ(::pread(rfd, &b, 1, 20), 1);
        b ^= 0xffu;
        REQUIRE_EQ(::pwrite(rfd, &b, 1, 20), 1);
        ::close(rfd);

        OmniFile of;
        CHECK_EQ(of.open(tgt, false, &err), RAD_E_STATE);
        CHECK_EQ(omni_patch_recover(tgt, nullptr, &err), RAD_E_FORMAT);
    }
}

TEST(wrong_weights_semver_abi_symlink_and_lock_rejections) {
    SynthPair sp;
    std::string err;

    /* 1. Silent on-disk WEIGHTS bitflip (even though directory metadata still claims old sha256!) */
    {
        const std::string flipped = sp.tmp.path + "/weights_flipped.omni";
        fs::copy_file(sp.v1_path, flipped);
        const int fd = ::open(flipped.c_str(), O_RDWR | O_CLOEXEC);
        REQUIRE(fd >= 0);
        uint8_t b = 0;
        REQUIRE_EQ(::pread(fd, &b, 1, 4096 + 100), 1);
        b ^= 0x5au;
        REQUIRE_EQ(::pwrite(fd, &b, 1, 4096 + 100), 1);
        ::close(fd);

        OmniPatchApplyOptions opts{ flipped, sp.patch_path };
        CHECK_EQ(omni_patch_apply(opts, nullptr, &err), RAD_E_FORMAT);
        CHECK(err.find("WEIGHTS SHA-256 mismatch") != std::string::npos);
    }

    /* 2. Incompatible min_engine_semver (including -omni.N post-release boundary) */
    {
        const std::string tgt = sp.tmp.path + "/semver_gate.omni";
        fs::copy_file(sp.v1_path, tgt);
        OmniPatchApplyOptions opts{ tgt, sp.patch_path };
        opts.engine_semver_override = "3.1.9";
        CHECK_EQ(omni_patch_apply(opts, nullptr, &err), RAD_E_UNSUPPORTED);
        opts.engine_semver_override = "3.2.0-rc.1";
        CHECK_EQ(omni_patch_apply(opts, nullptr, &err), RAD_E_UNSUPPORTED);
        opts.engine_semver_override = "3.2.0-omni.1";
        opts.dry_run = true;
        CHECK_EQ(omni_patch_apply(opts, nullptr, &err), RAD_OK);
    }

    /* 3. Incompatible container_abi in patch header (with re-signed CRC32 + footer SHA-256) */
    {
        std::ifstream f(sp.patch_path, std::ios::binary);
        std::vector<uint8_t> raw((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        REQUIRE(raw.size() >= 320);
        /* Set container_abi at [0x0C] to 2, recompute header CRC32 and footer SHA-256. */
        raw[0x0C] = 2; raw[0x0D] = 0; raw[0x0E] = 0; raw[0x0F] = 0;
        const uint32_t crc = crc32_ieee(raw.data(), 0xF8);
        std::memcpy(raw.data() + 0xF8, &crc, 4);
        const auto sha = sha256_bytes(raw.data(), raw.size() - 64);
        std::memcpy(raw.data() + raw.size() - 64 + 0x10, sha.data(), 32);

        const std::string bad_abi = sp.tmp.path + "/bad_abi.omnipatch";
        write_bytes_file(bad_abi, raw.data(), raw.size());
        OmniPatchApplyOptions opts{ sp.v1_path, bad_abi };
        CHECK_EQ(omni_patch_apply(opts, nullptr, &err), RAD_E_UNSUPPORTED);
    }

    /* 4. Symlink O_NOFOLLOW rejection for target .omni and .omnipatch */
    {
        const std::string sym_omni  = sp.tmp.path + "/sym.omni";
        const std::string sym_patch = sp.tmp.path + "/sym.omnipatch";
        fs::create_symlink(sp.v1_path, sym_omni);
        fs::create_symlink(sp.patch_path, sym_patch);

        CHECK_EQ(omni_patch_apply({ sym_omni, sp.patch_path }, nullptr, &err), RAD_E_INVAL);
        CHECK_EQ(omni_patch_apply({ sp.v1_path, sym_patch }, nullptr, &err), RAD_E_INVAL);
        CHECK_EQ(omni_patch_inspect(sym_patch, nullptr, &err), RAD_E_INVAL);
    }

    /* 5. Live reader LOCK_SH blocks in-place patch cleanly */
    {
        const std::string tgt = sp.tmp.path + "/locked.omni";
        fs::copy_file(sp.v1_path, tgt);
        OmniFile reader;
        REQUIRE_EQ(reader.open(tgt, false, &err), RAD_OK);
        OmniPatchApplyOptions opts{ tgt, sp.patch_path };
        CHECK_EQ(omni_patch_apply(opts, nullptr, &err), RAD_E_IO);
        reader.close();
        /* Once closed, patch succeeds. */
        REQUIRE_EQ(omni_patch_apply(opts, nullptr, &err), RAD_OK);
    }
}

TEST(malformed_and_oversized_patch_fuzz_guards) {
    SynthPair sp;
    std::string err;
    OmniPatchInspectResult insp;

    /* 1. Oversized (> 64 MiB) sparse file rejected immediately without huge allocation */
    {
        const std::string huge = sp.tmp.path + "/huge.omnipatch";
        const int fd = ::open(huge.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
        REQUIRE(fd >= 0);
        REQUIRE_EQ(::ftruncate(fd, (off_t)(OMNIPATCH_MAX_TOTAL_BYTES + 4096u)), 0);
        ::close(fd);
        CHECK_EQ(omni_patch_inspect(huge, &insp, &err), RAD_E_FORMAT);
        CHECK(err.find("64 MiB") != std::string::npos);
    }

    /* 2. Truncated file (< 320 B) */
    {
        const std::string tiny = sp.tmp.path + "/tiny.omnipatch";
        write_bytes_file(tiny, "OMNIPTC1", 8);
        CHECK_EQ(omni_patch_inspect(tiny, &insp, &err), RAD_E_FORMAT);
    }

    /* 3. Flip single byte in header (CRC32 catch), payload (footer SHA catch), & re-signed illegal WEIGHTS op */
    std::ifstream f(sp.patch_path, std::ios::binary);
    const std::vector<uint8_t> good((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    REQUIRE(good.size() >= 320);

    {
        auto bad = good;
        bad[0x18] ^= 0x01u;
        const std::string p = sp.tmp.path + "/bad_crc.omnipatch";
        write_bytes_file(p, bad.data(), bad.size());
        CHECK_EQ(omni_patch_inspect(p, &insp, &err), RAD_E_FORMAT);
    }
    {
        auto bad = good;
        bad[good.size() - 65] ^= 0x01u;
        const std::string p = sp.tmp.path + "/bad_sha.omnipatch";
        write_bytes_file(p, bad.data(), bad.size());
        CHECK_EQ(omni_patch_inspect(p, &insp, &err), RAD_E_FORMAT);
    }
    {
        /* Re-signed patch targeting OMNI_SEC_WEIGHTS MUST be rejected! */
        auto bad = good;
        uint64_t ops_off = 0;
        std::memcpy(&ops_off, bad.data() + 0xE0, 8);
        uint32_t wtype = OMNI_SEC_WEIGHTS;
        std::memcpy(bad.data() + ops_off + 0x04, &wtype, 4);
        const auto sha = sha256_bytes(bad.data(), bad.size() - 64);
        std::memcpy(bad.data() + bad.size() - 64 + 0x10, sha.data(), 32);
        const std::string p = sp.tmp.path + "/weights_op.omnipatch";
        write_bytes_file(p, bad.data(), bad.size());
        CHECK_EQ(omni_patch_inspect(p, &insp, &err), RAD_E_FORMAT);
        CHECK(err.find("WEIGHTS") != std::string::npos);
    }
}

TEST(wildcard_source_patch_mode) {
    SynthPair sp;
    std::string err;

    /* Create a wildcard patch from v1 -> v2. */
    const std::string wc_patch = sp.tmp.path + "/wildcard.omnipatch";
    OmniPatchDiffOptions dopts;
    dopts.old_omni_path     = sp.v1_path;
    dopts.new_omni_path     = sp.v2_path;
    dopts.out_patch_path    = wc_patch;
    dopts.min_engine_semver = "3.2.0";
    dopts.wildcard_source   = true;
    REQUIRE_EQ(omni_patch_diff(dopts, &err), RAD_OK);

    /* Add an extra user HATS profile onto a copy of v1 (changing its source_dir_sha256!). */
    const std::string custom_v1 = sp.tmp.path + "/custom_v1.omni";
    const std::string extra_hats = sp.tmp.path + "/extra.hats";
    write_synth_hats(extra_hats, 9.0f, 1, "3.1.1");
    REQUIRE_EQ(omni_cvec_add(sp.v1_path, extra_hats, "user_custom", false, custom_v1, 1, &err), RAD_OK);

    /* Exact patch rejects custom_v1; wildcard patch applies cleanly and preserves user_custom! */
    CHECK_EQ(omni_patch_apply({ custom_v1, sp.patch_path }, nullptr, &err), RAD_E_FORMAT);
    OmniPatchApplyResult res;
    REQUIRE_EQ(omni_patch_apply({ custom_v1, wc_patch }, &res, &err), RAD_OK);

    OmniFile after;
    REQUIRE_EQ(after.open(custom_v1, /*verify_all_sections=*/true, &err), RAD_OK);
    CHECK_EQ(after.artifact_version(), 2u);
    CHECK(after.find_section(OMNI_SEC_HATS, "user_custom") != nullptr);
    CHECK(after.find_section(OMNI_SEC_HATS, "auto_uncensored") != nullptr);
}

TEST(round1_hardening_semver_omnibus_symlink_journal_and_padded_size) {
    /* 1. -omnibus must sort as normal prerelease (< bare 3.2.0), NOT as -omni post-release! */
    bool ok = false;
    CHECK_EQ(omni_compare_semver("3.2.0-omnibus", "3.2.0", &ok), -1);
    CHECK(ok);
    CHECK_EQ(omni_compare_semver("3.2.0-omni.1", "3.2.0", &ok), 1);
    CHECK(ok);

    /* 2. Opening via a symlink to a file with a rollback journal on the canonical path fails closed! */
    SynthPair sp;
    std::string err;
    const std::string tgt = sp.tmp.path + "/real_target.omni";
    const std::string link_tgt = sp.tmp.path + "/alias_target.omni";
    fs::copy_file(sp.v1_path, tgt);
    fs::create_symlink(tgt, link_tgt);
    {
        omni_patch_set_fault_injection(OmniPatchFaultPoint::AfterJournalRename);
        OmniPatchApplyOptions opts{ tgt, sp.patch_path };
        CHECK(omni_patch_apply(opts, nullptr, &err) != RAD_OK);
    }
    {
        OmniFile of;
        CHECK_EQ(of.open(link_tgt, false, &err), RAD_E_STATE);
    }
    REQUIRE_EQ(omni_patch_recover(tgt, nullptr, &err), RAD_OK);

    /* 3. Tampered OmniSectionEntry::padded_size is rejected by OmniFile::open() */
    {
        const std::string tampered = sp.tmp.path + "/bad_pad.omni";
        fs::copy_file(sp.v1_path, tampered);
        OmniFile probe;
        REQUIRE_EQ(probe.open(tampered, false, &err), RAD_OK);
        const uint64_t dir_off = probe.footer().directory_offset;
        const uint32_t dir_sz  = probe.footer().directory_size;
        const uint64_t ftr_off = fs::file_size(tampered) - 64;
        probe.close();

        const int fd = ::open(tampered.c_str(), O_RDWR | O_CLOEXEC);
        REQUIRE(fd >= 0);
        std::vector<uint8_t> dir(dir_sz);
        REQUIRE_EQ(::pread(fd, dir.data(), dir_sz, (off_t)dir_off), (ssize_t)dir_sz);
        /* Corrupt padded_size of entry 0 (offset 72 inside OmniSectionEntry) to 0x100000000ULL,
         * and re-sign footer directory_sha256 so only padded_size validation catches it! */
        const uint64_t bad_pad = 0x100000000ULL;
        std::memcpy(dir.data() + 72, &bad_pad, 8);
        REQUIRE_EQ(::pwrite(fd, dir.data(), dir_sz, (off_t)dir_off), (ssize_t)dir_sz);

        uint8_t ftr[64];
        REQUIRE_EQ(::pread(fd, ftr, 64, (off_t)ftr_off), 64);
        Sha256 sha;
        sha.update(ftr, 32);
        sha.update(dir.data(), dir.size());
        const auto d = sha.finish();
        std::memcpy(ftr + 32, d.data(), 32);
        REQUIRE_EQ(::pwrite(fd, ftr, 64, (off_t)ftr_off), 64);
        ::close(fd);

        OmniFile bad;
        CHECK_EQ(bad.open(tampered, false, &err), RAD_E_FORMAT);
    }

    /* 4. Wildcard patch updating an embedded TOKENIZER section replaces it cleanly (zero duplicate!) */
    {
        const std::vector<uint8_t> w(8192, 0x33);
        std::vector<uint8_t> w_buf = w;
        std::memcpy(w_buf.data(), "RAD1", 4);
        const auto w_sha = sha256_bytes(w_buf.data(), w_buf.size());

        const std::string t1_body = "{\"vocab\":1}";
        const std::string t2_body = "{\"vocab\":2,\"updated\":true}";
        const std::string m1_body = "{\"format\":\"omni\",\"artifact_version\":1,\"artifact_semver\":\"3.1.0\",\"sections\":[]}";
        const std::string m2_body = "{\"format\":\"omni\",\"artifact_version\":2,\"artifact_semver\":\"3.2.0\",\"sections\":[]}";

        auto write_tok_omni = [&](const std::string& path, uint32_t ver, const std::string& tok,
                                  const std::string& man) {
            OmniSectionInfo ws{};
            ws.section_type             = OMNI_SEC_WEIGHTS;
            ws.flags                    = OMNI_SEC_FLAG_DEFAULT;
            ws.name                     = "weights";
            ws.section_artifact_version = ver;
            ws.offset                   = OMNI_SECTION_ALIGN;
            ws.size                     = w_buf.size();
            ws.padded_size              = w_buf.size();
            ws.generation               = 1;
            std::memcpy(ws.sha256, w_sha.data(), 32);

            OmniCanonicalTailSectionSpec ts{};
            ts.section_type             = OMNI_SEC_TOKENIZER;
            ts.flags                    = OMNI_SEC_FLAG_DEFAULT;
            ts.name                     = "tokenizer";
            ts.section_artifact_version = ver;
            ts.size                     = tok.size();
            ts.generation               = ver;
            const auto tsha = sha256_bytes(tok.data(), tok.size());
            std::memcpy(ts.sha256, tsha.data(), 32);

            OmniCanonicalTailSectionSpec ms{};
            ms.section_type             = OMNI_SEC_MANIFEST;
            ms.flags                    = OMNI_SEC_FLAG_DEFAULT;
            ms.name                     = "manifest";
            ms.section_artifact_version = ver;
            ms.size                     = man.size();
            ms.generation               = ver;
            const auto msha = sha256_bytes(man.data(), man.size());
            std::memcpy(ms.sha256, msha.data(), 32);

            OmniCanonicalLayout sim{};
            const uint64_t tail_base = ws.offset + ws.padded_size;
            REQUIRE_EQ(omni_simulate_canonical_layout({ ws }, tail_base, OMNI_SECTION_ALIGN,
                                                      ver, 1766500000ull, { ts, ms }, &sim, &err),
                       RAD_OK);
            const auto hdr_page = omni_build_header_page(sim.header);
            std::vector<uint8_t> img(sim.file_size, 0);
            std::memcpy(img.data(), hdr_page.data(), hdr_page.size());
            std::memcpy(img.data() + ws.offset, w_buf.data(), w_buf.size());
            std::memcpy(img.data() + sim.sections[1].offset, tok.data(), tok.size());
            std::memcpy(img.data() + sim.sections[2].offset, man.data(), man.size());
            std::memcpy(img.data() + sim.dir_offset, sim.raw_dir.data(),
                        sim.raw_dir.size() * sizeof(OmniSectionEntry));
            std::memcpy(img.data() + sim.footer_off, &sim.footer, sizeof(OmniFooter));
            write_bytes_file(path, img.data(), img.size());
        };

        const std::string o1 = sp.tmp.path + "/tok_v1.omni";
        const std::string o2 = sp.tmp.path + "/tok_v2.omni";
        write_tok_omni(o1, 1, t1_body, m1_body);
        write_tok_omni(o2, 2, t2_body, m2_body);

        const std::string wc_tok_patch = sp.tmp.path + "/wc_tok.omnipatch";
        OmniPatchDiffOptions dopts;
        dopts.old_omni_path     = o1;
        dopts.new_omni_path     = o2;
        dopts.out_patch_path    = wc_tok_patch;
        dopts.min_engine_semver = "3.2.0";
        dopts.wildcard_source   = true;
        REQUIRE_EQ(omni_patch_diff(dopts, &err), RAD_OK);

        const std::string tgt_tok = sp.tmp.path + "/tok_target.omni";
        fs::copy_file(o1, tgt_tok);
        REQUIRE_EQ(omni_patch_apply({ tgt_tok, wc_tok_patch }, nullptr, &err), RAD_OK);

        OmniFile after;
        REQUIRE_EQ(after.open(tgt_tok, /*verify_all_sections=*/true, &err), RAD_OK);
        int tok_count = 0;
        for (const auto& s : after.sections()) {
            if (!s.is_tombstone() && s.section_type == OMNI_SEC_TOKENIZER) ++tok_count;
        }
        CHECK_EQ(tok_count, 1);
        const OmniSectionInfo* ts = after.find_section(OMNI_SEC_TOKENIZER, "tokenizer");
        REQUIRE(ts != nullptr);
        std::vector<uint8_t> got_tok;
        REQUIRE_EQ(after.read_section_bytes(*ts, &got_tok, true, &err), RAD_OK);
        CHECK_EQ(std::string(got_tok.begin(), got_tok.end()), t2_body);
    }
}

RAD_TEST_MAIN()
