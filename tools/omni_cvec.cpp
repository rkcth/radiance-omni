/* omni-cvec -- Inspect, verify, extract, or O(MB) append-only swap .hats profiles in an .omni file. */
#include "format/hats.h"
#include "format/omni.h"

#include <cstdio>
#include <cstdlib>
#include <string>

using namespace rad;

namespace {

void usage() {
    std::printf(
        "omni-cvec -- manage embedded .hats control vectors inside an .omni v1.0 container\n"
        "\n"
        "usage:\n"
        "  omni-cvec list    <model.omni>\n"
        "  omni-cvec verify  <model.omni> [--full]\n"
        "  omni-cvec extract <model.omni> -o <out.hats> [--name PROFILE]\n"
        "  omni-cvec add     <model.omni> <profile.hats> [--name PROFILE] [--default] [-o OUT.omni] [--version N]\n"
        "  omni-cvec remove  <model.omni> --name PROFILE [-o OUT.omni] [--version N]\n"
        "\n"
        "  `add`/`remove` without -o update in-place (append-only, ZERO weight bytes touched).\n");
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

    usage();
    return 2;
}
