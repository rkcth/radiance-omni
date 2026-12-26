/* omni-cvec -- Inspect, verify, extract, append-only swap, and .omnipatch delta-update .omni files.
 *
 * Includes OMNI-ONLY — DO NOT UPSTREAM `.omnipatch` subcommands (`diff`, `inspect`, `patch`, `recover`).
 */
#include "format/crypto_hash.h"
#include "format/hats.h"
#include "format/omni.h"
#include "format/omni_patch.h"

#include <cstdio>
#include <cstdlib>
#include <string>

using namespace rad;

namespace {

void usage() {
    std::printf(
        "omni-cvec -- manage embedded .hats control vectors & .omnipatch deltas in .omni v1.0 containers\n"
        "\n"
        "usage:\n"
        "  omni-cvec list    <model.omni>\n"
        "  omni-cvec verify  <model.omni> [--full]\n"
        "  omni-cvec extract <model.omni> -o <out.hats> [--name PROFILE]\n"
        "  omni-cvec add     <model.omni> <profile.hats> [--name PROFILE] [--default] [-o OUT.omni] [--version N]\n"
        "  omni-cvec remove  <model.omni> --name PROFILE [-o OUT.omni] [--version N]\n"
        "  omni-cvec diff    <old.omni> <new.omni> -o <delta.omnipatch> --min-engine <SEMVER> [--wildcard-source]\n"
        "  omni-cvec inspect <delta.omnipatch> [--json]\n"
        "  omni-cvec patch   <target.omni> <delta.omnipatch> [-o <out.omni>] [--force] [--dry-run]\n"
        "                    [--fast-weights-check] [--allow-downgrade] [--json]\n"
        "  omni-cvec recover <target.omni>\n"
        "\n"
        "  `add`/`remove`/`patch` without -o update in-place (ZERO weight bytes rewritten at offset 4096).\n");
}

}  /* namespace */

int main(int argc, char** argv) {
    if (argc < 3) { usage(); return 2; }
    const std::string cmd = argv[1];
    const std::string omni_path = argv[2];

    if (cmd == "list") {
        OmniFile of;
        std::string err;
        if (of.open(omni_path, /*verify_all_sections=*/false, &err) != RAD_OK) {
            std::fprintf(stderr, "omni-cvec: %s\n", err.c_str());
            return 1;
        }
        std::printf("%s  v%u (%s)\n", omni_path.c_str(), of.artifact_version(),
                    of.artifact_semver().empty() ? "1.0" : of.artifact_semver().c_str());
        for (const OmniSectionInfo* s : of.hats_sections()) {
            std::printf("  %-24s v%-3u gen=%-3llu %10llu B  sha256=%s%s\n",
                        s->name.c_str(), s->section_artifact_version,
                        (unsigned long long)s->generation, (unsigned long long)s->size,
                        s->sha256_hex().substr(0, 16).c_str(),
                        s->is_default() ? "  [default]" : "");
        }
        return 0;
    }

    if (cmd == "verify") {
        bool full = false;
        for (int i = 3; i < argc; ++i)
            if (std::string(argv[i]) == "--full") full = true;
        OmniFile of;
        std::string err;
        if (of.open(omni_path, full, &err) != RAD_OK) {
            std::fprintf(stderr, "omni-cvec verify FAILED: %s\n", err.c_str());
            return 1;
        }
        std::printf("omni-cvec verify OK: %s (v%u, %zu sections, %s)\n",
                    omni_path.c_str(), of.artifact_version(), of.sections().size(),
                    full ? "full SHA-256" : "Merkle + metadata SHA-256");
        return 0;
    }

    if (cmd == "extract") {
        std::string out_path, name;
        for (int i = 3; i < argc; ++i) {
            std::string a = argv[i];
            if ((a == "-o" || a == "--output") && i + 1 < argc) out_path = argv[++i];
            else if (a == "--name" && i + 1 < argc) name = argv[++i];
            else { std::fprintf(stderr, "omni-cvec extract: unknown arg '%s'\n", a.c_str()); return 2; }
        }
        if (out_path.empty()) { std::fprintf(stderr, "omni-cvec extract: -o is required\n"); return 2; }
        std::string err;
        if (omni_cvec_extract(omni_path, name, out_path, &err) != RAD_OK) {
            std::fprintf(stderr, "omni-cvec extract: %s\n", err.c_str());
            return 1;
        }
        std::printf("omni-cvec extract OK: wrote %s\n", out_path.c_str());
        return 0;
    }

    if (cmd == "add") {
        if (argc < 4) { usage(); return 2; }
        const std::string hats_path = argv[3];
        std::string name = "default", out_path;
        bool set_default = false;
        uint32_t ver = 0;
        for (int i = 4; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--name" && i + 1 < argc) name = argv[++i];
            else if (a == "--default") set_default = true;
            else if ((a == "-o" || a == "--output") && i + 1 < argc) out_path = argv[++i];
            else if (a == "--version" && i + 1 < argc) ver = (uint32_t)std::strtoul(argv[++i], nullptr, 10);
            else { std::fprintf(stderr, "omni-cvec add: unknown arg '%s'\n", a.c_str()); return 2; }
        }
        std::string err;
        if (omni_cvec_add(omni_path, hats_path, name, set_default, out_path, ver, &err) != RAD_OK) {
            std::fprintf(stderr, "omni-cvec add: %s\n", err.c_str());
            return 1;
        }
        const std::string target = out_path.empty() ? omni_path : out_path;
        OmniFile check;
        (void)check.open(target, false, nullptr);
        std::printf("omni-cvec add OK: %s now v%u (profile '%s')\n",
                    target.c_str(), check.artifact_version(), name.c_str());
        return 0;
    }

    if (cmd == "remove") {
        std::string name, out_path;
        uint32_t ver = 0;
        for (int i = 3; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--name" && i + 1 < argc) name = argv[++i];
            else if ((a == "-o" || a == "--output") && i + 1 < argc) out_path = argv[++i];
            else if (a == "--version" && i + 1 < argc) ver = (uint32_t)std::strtoul(argv[++i], nullptr, 10);
            else { std::fprintf(stderr, "omni-cvec remove: unknown arg '%s'\n", a.c_str()); return 2; }
        }
        if (name.empty()) { std::fprintf(stderr, "omni-cvec remove: --name is required\n"); return 2; }
        std::string err;
        if (omni_cvec_remove(omni_path, name, out_path, ver, &err) != RAD_OK) {
            std::fprintf(stderr, "omni-cvec remove: %s\n", err.c_str());
            return 1;
        }
        const std::string target = out_path.empty() ? omni_path : out_path;
        OmniFile check;
        (void)check.open(target, false, nullptr);
        std::printf("omni-cvec remove OK: %s now v%u (removed '%s')\n",
                    target.c_str(), check.artifact_version(), name.c_str());
        return 0;
    }

    if (cmd == "diff") {
        if (argc < 4) { usage(); return 2; }
        OmniPatchDiffOptions opts;
        opts.old_omni_path = argv[2];
        opts.new_omni_path = argv[3];
        for (int i = 4; i < argc; ++i) {
            std::string a = argv[i];
            if ((a == "-o" || a == "--output") && i + 1 < argc) opts.out_patch_path = argv[++i];
            else if (a == "--min-engine" && i + 1 < argc) opts.min_engine_semver = argv[++i];
            else if (a == "--wildcard-source") opts.wildcard_source = true;
            else { std::fprintf(stderr, "omni-cvec diff: unknown arg '%s'\n", a.c_str()); return 2; }
        }
        if (opts.out_patch_path.empty()) {
            std::fprintf(stderr, "omni-cvec diff: -o <delta.omnipatch> is required\n");
            return 2;
        }
        if (opts.min_engine_semver.empty()) {
            std::fprintf(stderr, "omni-cvec diff: --min-engine <SEMVER> is required\n");
            return 2;
        }
        std::string err;
        if (omni_patch_diff(opts, &err) != RAD_OK) {
            std::fprintf(stderr, "omni-cvec diff: %s\n", err.c_str());
            return 1;
        }
        OmniPatchInspectResult info;
        std::string insp_err;
        if (omni_patch_inspect(opts.out_patch_path, &info, &insp_err) != RAD_OK) {
            std::fprintf(stderr, "omni-cvec diff: post-write verification FAILED: %s\n", insp_err.c_str());
            return 1;
        }
        std::printf("omni-cvec diff OK: wrote %s (%llu B, %u ops, v%u -> v%u, sha256=%s)\n",
                    opts.out_patch_path.c_str(),
                    (unsigned long long)info.file_size,
                    info.header.op_count,
                    info.header.source_artifact_version,
                    info.header.target_artifact_version,
                    sha256_to_hex(info.footer.patch_sha256).substr(0, 16).c_str());
        return 0;
    }

    if (cmd == "inspect") {
        bool as_json = false;
        for (int i = 3; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--json") as_json = true;
            else { std::fprintf(stderr, "omni-cvec inspect: unknown arg '%s'\n", a.c_str()); return 2; }
        }
        OmniPatchInspectResult info;
        std::string err;
        if (omni_patch_inspect(omni_path, &info, &err) != RAD_OK) {
            std::fprintf(stderr, "omni-cvec inspect FAILED: %s\n", err.c_str());
            return 1;
        }
        if (as_json) {
            std::printf("%s\n", info.json_view.dump(2).c_str());
            return 0;
        }
        const bool exact = (info.header.flags & OMNIPATCH_FLAG_EXACT_SOURCE_DIR) != 0;
        std::printf("%s  .omnipatch v%u.%u (%s, %llu B)\n",
                    omni_path.c_str(), info.header.format_major, info.header.format_minor,
                    exact ? "exact" : "wildcard", (unsigned long long)info.file_size);
        std::printf("  versions:   v%u -> v%u (%s)  min_engine>=%s  abi=%u\n",
                    info.header.source_artifact_version, info.header.target_artifact_version,
                    info.header.target_artifact_semver, info.header.min_engine_semver,
                    info.header.container_abi);
        std::printf("  weights:    off=%llu size=%llu sha256=%s\n",
                    (unsigned long long)info.header.base_weights_offset,
                    (unsigned long long)info.header.base_weights_size,
                    sha256_to_hex(info.header.base_weights_sha256).substr(0, 16).c_str());
        std::printf("  patch_sha:  %s\n", sha256_to_hex(info.footer.patch_sha256).c_str());
        std::printf("  ops (%u):\n", info.header.op_count);
        for (const auto& op : info.ops) {
            std::printf("    %-8s %-10s %-24s gen=%-3llu %10llu B  sha256=%s\n",
                        omni_patch_op_kind_name(op.op_kind),
                        omni_section_type_name(op.section_type),
                        op.name,
                        (unsigned long long)op.target_generation,
                        (unsigned long long)op.payload_size,
                        sha256_to_hex(op.payload_sha256).substr(0, 16).c_str());
        }
        return 0;
    }

    if (cmd == "patch") {
        if (argc < 4) { usage(); return 2; }
        OmniPatchApplyOptions opts;
        opts.target_omni_path = argv[2];
        opts.patch_path = argv[3];
        bool as_json = false;
        for (int i = 4; i < argc; ++i) {
            std::string a = argv[i];
            if ((a == "-o" || a == "--output") && i + 1 < argc) opts.out_omni_path = argv[++i];
            else if (a == "--force") opts.force = true;
            else if (a == "--dry-run") opts.dry_run = true;
            else if (a == "--fast-weights-check") opts.fast_weights_check = true;
            else if (a == "--allow-downgrade") opts.allow_downgrade = true;
            else if (a == "--json") as_json = true;
            else { std::fprintf(stderr, "omni-cvec patch: unknown arg '%s'\n", a.c_str()); return 2; }
        }
        if (opts.out_omni_path.empty() && !opts.dry_run && !as_json) {
            std::fprintf(stderr,
                         "omni-cvec patch: updating '%s' in-place with journaled rollback "
                         "(note: if a pre-v3.2.0 server may have this file open, stop it first or pass -o <out.omni>).\n",
                         opts.target_omni_path.c_str());
        }
        OmniPatchApplyResult res;
        std::string err;
        if (omni_patch_apply(opts, &res, &err) != RAD_OK) {
            std::fprintf(stderr, "omni-cvec patch FAILED: %s\n", err.c_str());
            return 1;
        }
        if (as_json) {
            Json j = Json::object();
            j["ok"]                      = true;
            j["already_patched"]         = res.already_patched;
            j["dry_run"]                 = res.dry_run;
            j["old_artifact_version"]    = (int64_t)res.old_artifact_version;
            j["new_artifact_version"]    = (int64_t)res.new_artifact_version;
            j["final_path"]              = res.final_path;
            j["final_directory_sha256"]  = res.final_directory_sha256;
            j["final_whole_file_sha256"] = res.final_whole_file_sha256;
            j["final_file_size"]         = res.final_file_size;
            j["patch_bytes"]             = res.patch_bytes;
            std::printf("%s\n", j.dump(2).c_str());
            return 0;
        }
        if (res.already_patched) {
            std::printf("omni-cvec patch OK: %s is already patched (v%u, dir=%s)\n",
                        res.final_path.c_str(), res.new_artifact_version,
                        res.final_directory_sha256.substr(0, 16).c_str());
        } else if (res.dry_run) {
            std::printf("omni-cvec patch DRY-RUN OK: %s would update v%u -> v%u (%llu B, dir=%s)\n",
                        res.final_path.c_str(), res.old_artifact_version, res.new_artifact_version,
                        (unsigned long long)res.final_file_size,
                        res.final_directory_sha256.substr(0, 16).c_str());
        } else {
            std::printf("omni-cvec patch OK: %s updated v%u -> v%u (%llu B, dir=%s%s%s)\n",
                        res.final_path.c_str(), res.old_artifact_version, res.new_artifact_version,
                        (unsigned long long)res.final_file_size,
                        res.final_directory_sha256.substr(0, 16).c_str(),
                        res.final_whole_file_sha256.empty() ? "" : ", sha256=",
                        res.final_whole_file_sha256.empty() ? "" : res.final_whole_file_sha256.substr(0, 16).c_str());
        }
        return 0;
    }

    if (cmd == "recover") {
        if (argc != 3) {
            std::fprintf(stderr, "omni-cvec recover: unexpected extra argument '%s'\n", argv[3]);
            return 2;
        }
        OmniPatchRecoverResult res;
        std::string err;
        if (omni_patch_recover(omni_path, &res, &err) != RAD_OK) {
            std::fprintf(stderr, "omni-cvec recover FAILED: %s\n", err.c_str());
            return 1;
        }
        std::printf("omni-cvec recover OK: %s (%s)\n", omni_path.c_str(), res.detail.c_str());
        return 0;
    }

    usage();
    return 2;
}
