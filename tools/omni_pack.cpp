/* omni-pack -- Pack a .rad container + optional .hats bundles + hardware profiles into one .omni v1.0 file. */
#include "format/omni.h"
#include "format/radfile.h"
#include "util/json.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>

using namespace rad;

namespace {

void usage() {
    std::printf(
        "omni-pack -- pack a .rad container + .hats control vectors into one .omni v1.0 file\n"
        "\n"
        "usage: omni-pack --weights <model.rad> -o <model-v1.omni> [options]\n"
        "\n"
        "  --weights FILE          RAD2 weight container to embed at offset 4096\n"
        "  --hats [NAME=]FILE      Embed a verified .hats v1.0 control-vector bundle (repeatable)\n"
        "  --default-hats NAME     Mark the named embedded .hats profile as default\n"
        "  --hardware-json FILE    JSON object with hardware.profiles[] metadata\n"
        "  --version N             Monotonic integer artifact_version >= 1 (default: 1)\n"
        "  --semver X.Y.Z          Optional artifact_semver string (default: 1.0.0)\n"
        "  -o, --output FILE       Output .omni path (required)\n"
        "  -h, --help\n");
}

}  /* namespace */

int main(int argc, char** argv) {
    OmniPackOptions opts{};
    std::string default_hats_name;
    std::string hw_json_path;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need_val = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "omni-pack: %s requires a value\n", flag);
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "-h" || a == "--help") { usage(); return 0; }
        else if (a == "--weights") opts.weights_path = need_val("--weights");
        else if (a == "-o" || a == "--output") opts.out_path = need_val("--output");
        else if (a == "--default-hats") default_hats_name = need_val("--default-hats");
        else if (a == "--hardware-json") hw_json_path = need_val("--hardware-json");
        else if (a == "--semver") opts.artifact_semver = need_val("--semver");
        else if (a == "--version") {
            const long v = std::strtol(need_val("--version").c_str(), nullptr, 10);
            if (v < 1) {
                std::fprintf(stderr, "omni-pack: --version must be >= 1\n");
                return 2;
            }
            opts.artifact_version = (uint32_t)v;
        } else if (a == "--hats") {
            const std::string spec = need_val("--hats");
            const size_t eq = spec.find('=');
            OmniHatsInput hi{};
            if (eq != std::string::npos && eq > 0) {
                hi.name = spec.substr(0, eq);
                hi.path = spec.substr(eq + 1);
            } else {
                hi.name = opts.hats.empty() ? "default" : ("profile_" + std::to_string(opts.hats.size()));
                hi.path = spec;
            }
            opts.hats.push_back(std::move(hi));
        } else {
            std::fprintf(stderr, "omni-pack: unrecognised argument '%s'\n", a.c_str());
            return 2;
        }
    }

    if (opts.out_path.empty() || opts.weights_path.empty()) {
        usage();
        return 2;
    }

    /* Pull model_name / arch_id / quant automatically from the RAD container header when valid. */
    {
        RadFile rf;
        if (rf.open(opts.weights_path.c_str()) == RAD_OK) {
            opts.arch_id    = rf.str(rf.header().arch_id);
            opts.model_name = rf.str(rf.header().model_name);
            opts.quant      = rf.str(rf.header().quant);
        }
    }

    if (!default_hats_name.empty()) {
        bool matched = false;
        for (auto& h : opts.hats) {
            if (h.name == default_hats_name) { h.is_default = true; matched = true; }
        }
        if (!matched) {
            std::fprintf(stderr, "omni-pack: --default-hats '%s' did not match any --hats entry\n",
                         default_hats_name.c_str());
            return 2;
        }
    }

    if (!hw_json_path.empty()) {
        std::ifstream f(hw_json_path);
        if (!f) {
            std::fprintf(stderr, "omni-pack: cannot open %s\n", hw_json_path.c_str());
            return 1;
        }
        try {
            opts.hardware = Json::parse(f);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "omni-pack: invalid JSON in %s: %s\n", hw_json_path.c_str(), e.what());
            return 1;
        }
    }

    std::string err;
    if (omni_pack(opts, &err) != RAD_OK) {
        std::fprintf(stderr, "omni-pack: %s\n", err.c_str());
        return 1;
    }
    std::printf("omni-pack: wrote %s (v%u, %zu embedded HATS profile(s))\n",
                opts.out_path.c_str(), opts.artifact_version, opts.hats.size());
    return 0;
}
