/* omni_cli_launch_test.cpp -- Zero-YAML direct .omni CLI launch (OMNI-ONLY — DO NOT UPSTREAM).
 *
 * Verifies rad::fleet::parse_cli(), rad::fleet::load_direct_omni(), rad::fleet::has_omni_extension(),
 * rad::fleet::reload_refusal_reason(), and rad::fleet::print_reference() for direct .omni launch
 * while ensuring non-.omni paths (.rad, HF dirs/repos) and unsupported flags strictly fall through
 * to upstream refuse_flags().
 */
#include "rad_test.h"

#include "fleet/config.h"
#include "fleet/fleet.h"

#include <cstdio>
#include <string>
#include <vector>

#ifdef RAD_OMNI_ONLY
#include "omni_hats_format.h"

#include <cstring>
#include <filesystem>
#include <fstream>
#include <sys/stat.h>
#include <unistd.h>
#endif

using namespace rad;

namespace {

std::string capture_reference() {
    FILE* tmp = std::tmpfile();
    CHECK(tmp != nullptr);
    if (!tmp) return {};
    fleet::print_reference(tmp);
    std::fflush(tmp);
    std::rewind(tmp);
    std::string text;
    char buf[1024];
    while (size_t n = std::fread(buf, 1, sizeof(buf), tmp)) text.append(buf, n);
    std::fclose(tmp);
    return text;
}

}  // namespace

#ifdef RAD_OMNI_ONLY

namespace {

/* Hermetic nonexistent prefix so synthetic path tests never depend on files in CWD. */
constexpr const char* kMissingDir = "/nonexistent_rad_omni_cli_test_dir";

fleet::CliRequest parse_vec(const std::vector<std::string>& args) {
    std::vector<const char*> argv;
    argv.reserve(args.size() + 1);
    for (const std::string& a : args) argv.push_back(a.c_str());
    argv.push_back(nullptr);
    return fleet::parse_cli((int)args.size(), argv.data());
}

struct TempDir {
    std::filesystem::path dir;
    TempDir() {
        dir = std::filesystem::temp_directory_path() /
              ("rad_omni_cli_launch_test_" + std::to_string((long long)::getpid()));
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
        REQUIRE(std::filesystem::create_directories(dir));
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
    std::string write_bytes(const std::string& name, const void* data, size_t n) const {
        const auto p = dir / name;
        std::ofstream f(p, std::ios::binary | std::ios::trunc);
        CHECK(f.is_open());
        if (n > 0) f.write(static_cast<const char*>(data), (std::streamsize)n);
        f.flush();
        CHECK(f.good());
        return p.string();
    }
};

}  // namespace

TEST(omni_extension_gate) {
    CHECK(fleet::has_omni_extension("foo.omni"));
    CHECK(fleet::has_omni_extension("/models/Qwen4-35B.OMNI"));
    CHECK(fleet::has_omni_extension("/models/a.b.Omni"));
    CHECK(fleet::has_omni_extension("path with spaces:and'quotes.omni"));

    CHECK(!fleet::has_omni_extension(""));
    CHECK(!fleet::has_omni_extension(".omni"));
    CHECK(!fleet::has_omni_extension("/models/.omni"));
    CHECK(!fleet::has_omni_extension("foo.rad"));
    CHECK(!fleet::has_omni_extension("foo.omni/"));
    CHECK(!fleet::has_omni_extension("foo.omni.bak"));
    CHECK(!fleet::has_omni_extension("Qwen/Qwen3-8B"));
    CHECK(!fleet::has_omni_extension(std::string("foo\0bar.omni", 12)));
}

TEST(direct_positional_omni_defaults) {
    const std::string p = std::string(kMissingDir) + "/foo.omni";
    const auto req = parse_vec({ "radiance", p });
    REQUIRE(req.action == fleet::CliAction::DirectOmni);
    CHECK_EQ(req.model_path, p);
    CHECK(!req.check);
    CHECK(!req.has_port);
    CHECK(!req.has_host);
    CHECK(!req.has_tp);

    fleet::FleetConfig fc;
    REQUIRE_EQ(fleet::load_direct_omni(req, &fc), RAD_OK);
    CHECK(fc.from_cli_omni);
    CHECK_EQ(fc.path, p);
    CHECK(fleet::unsupported(fc).empty());
    CHECK_EQ(fleet::check_plugin_options(fc, false), RAD_OK);
    REQUIRE_EQ(fc.models.size(), 1u);
    const fleet::ModelEntry& m = fc.models[0];
    CHECK_EQ(m.name, "foo");
    REQUIRE_EQ(m.aliases.size(), 1u);
    CHECK_EQ(m.aliases[0], "default");
    CHECK(fc.find("foo") == &m);
    CHECK(fc.find("default") == &m);
    CHECK(m.preloads(fc.models.size()));
    CHECK_EQ(m.cfg.model, p);
    CHECK_EQ(m.cfg.port, 8000);
    CHECK_EQ(m.cfg.tp, 1);
    CHECK_EQ(m.cfg.host, "0.0.0.0");
    CHECK_EQ(m.cfg.served_model_name, "foo");
    CHECK(m.cfg.omni_defaults);
}

TEST(direct_case_insensitive_and_default_stem_handling) {
    {
        const std::string p = std::string(kMissingDir) + "/default.OMNI";
        const auto req = parse_vec({ "radiance", p });
        REQUIRE(req.action == fleet::CliAction::DirectOmni);
        fleet::FleetConfig fc;
        REQUIRE_EQ(fleet::load_direct_omni(req, &fc), RAD_OK);
        REQUIRE_EQ(fc.models.size(), 1u);
        CHECK_EQ(fc.models[0].name, "default");
        CHECK(fc.models[0].aliases.empty());
        CHECK(fc.find("default") == &fc.models[0]);
        CHECK(fc.models[0].cfg.omni_defaults);
    }
    {
        const std::string p = std::string(kMissingDir) + "/Qwen4-35B.Omni";
        const auto req = parse_vec({ "radiance", p });
        REQUIRE(req.action == fleet::CliAction::DirectOmni);
        fleet::FleetConfig fc;
        REQUIRE_EQ(fleet::load_direct_omni(req, &fc), RAD_OK);
        REQUIRE_EQ(fc.models.size(), 1u);
        CHECK_EQ(fc.models[0].name, "Qwen4-35B");
        REQUIRE_EQ(fc.models[0].aliases.size(), 1u);
        CHECK_EQ(fc.models[0].aliases[0], "default");
        CHECK(fc.models[0].cfg.omni_defaults);
    }
    {
        /* Dot stems ("..omni" -> ".", "...omni" -> "..") fall back to "default". */
        for (const char* name : { "..omni", "...omni" }) {
            const std::string p = std::string(kMissingDir) + "/" + name;
            const auto req = parse_vec({ "radiance", p });
            REQUIRE(req.action == fleet::CliAction::DirectOmni);
            fleet::FleetConfig fc;
            REQUIRE_EQ(fleet::load_direct_omni(req, &fc), RAD_OK);
            CHECK_EQ(fc.models[0].name, "default");
            CHECK(fc.models[0].aliases.empty());
        }
    }
}

TEST(direct_flag_forms_and_optional_flags) {
    {
        const std::string p = std::string(kMissingDir) + "/foo.omni";
        const auto req = parse_vec({
            "radiance", "-m", p, "--port", "8080", "--host", "0.0.0.0", "--tp", "2", "--check"
        });
        REQUIRE(req.action == fleet::CliAction::DirectOmni);
        CHECK(req.check);
        CHECK(req.has_port && req.port == 8080);
        CHECK(req.has_host && req.host == "0.0.0.0");
        CHECK(req.has_tp && req.tp == 2);

        fleet::FleetConfig fc;
        REQUIRE_EQ(fleet::load_direct_omni(req, &fc), RAD_OK);
        REQUIRE_EQ(fc.models.size(), 1u);
        const fleet::ModelEntry& m = fc.models[0];
        CHECK_EQ(m.name, "foo");
        CHECK_EQ(m.cfg.model, p);
        CHECK_EQ(m.cfg.port, 8080);
        CHECK_EQ(m.cfg.host, "0.0.0.0");
        CHECK_EQ(m.cfg.tp, 2);
    }
    {
        /* Flags and --check before positional .omni + boundary port/tp + IPv6 host. */
        const std::string p = std::string(kMissingDir) + "/Qwen4.omni";
        const auto req = parse_vec({
            "radiance", "--check", "--port", "65535", "--host", "::", "--tp", "16", p
        });
        REQUIRE(req.action == fleet::CliAction::DirectOmni);
        CHECK(req.check);
        fleet::FleetConfig fc;
        REQUIRE_EQ(fleet::load_direct_omni(req, &fc), RAD_OK);
        REQUIRE_EQ(fc.models.size(), 1u);
        CHECK_EQ(fc.models[0].name, "Qwen4");
        CHECK_EQ(fc.models[0].cfg.port, 65535);
        CHECK_EQ(fc.models[0].cfg.host, "::");
        CHECK_EQ(fc.models[0].cfg.tp, 16);
    }
    {
        /* Lower boundary port=1, tp=1 via --model. */
        const std::string p = std::string(kMissingDir) + "/gemma.omni";
        const auto req = parse_vec({
            "radiance", "--model", p, "--port", "1", "--host", "127.0.0.1", "--tp", "1"
        });
        REQUIRE(req.action == fleet::CliAction::DirectOmni);
        fleet::FleetConfig fc;
        REQUIRE_EQ(fleet::load_direct_omni(req, &fc), RAD_OK);
        CHECK_EQ(fc.models[0].cfg.port, 1);
        CHECK_EQ(fc.models[0].cfg.host, "127.0.0.1");
        CHECK_EQ(fc.models[0].cfg.tp, 1);
    }
}

TEST(special_characters_and_injection_safe_paths) {
    {
        const std::string p = std::string(kMissingDir) + "/path with spaces:and'quotes.omni";
        const auto req = parse_vec({ "radiance", "--model", p, "--port", "8001" });
        REQUIRE(req.action == fleet::CliAction::DirectOmni);
        fleet::FleetConfig fc;
        REQUIRE_EQ(fleet::load_direct_omni(req, &fc), RAD_OK);
        REQUIRE_EQ(fc.models.size(), 1u);
        CHECK_EQ(fc.models[0].cfg.model, p);
        CHECK_EQ(fc.models[0].cfg.port, 8001);
        CHECK_EQ(fc.models[0].name, "default");
        CHECK(fc.models[0].aliases.empty());
        CHECK(fc.find("default") == &fc.models[0]);
    }
    {
        /* Adversarial YAML-injection + ANSI ESC string with newlines, quotes, anchors, comments. */
        const std::string p =
            std::string(kMissingDir) + "/evil\n\x1b[31mserver:\n  port: 9999\n#comment\"'&a*a.omni";
        const auto req = parse_vec({ "radiance", "--model", p, "--port", "8002" });
        REQUIRE(req.action == fleet::CliAction::DirectOmni);
        fleet::FleetConfig fc;
        REQUIRE_EQ(fleet::load_direct_omni(req, &fc), RAD_OK);
        REQUIRE_EQ(fc.models.size(), 1u);
        CHECK_EQ(fc.models[0].cfg.model, p);
        CHECK_EQ(fc.models[0].cfg.port, 8002);
        CHECK_EQ(fc.models[0].name, "default");
        /* reload_refusal_reason must sanitize raw newlines and ESC control bytes. */
        const std::string rr = fleet::reload_refusal_reason(fc);
        CHECK(!rr.empty());
        CHECK(rr.find('\n') == std::string::npos);
        CHECK(rr.find('\x1b') == std::string::npos);
    }
    {
        /* Clean basename inside a directory containing newlines/spaces keeps the clean basename. */
        const std::string p = std::string(kMissingDir) + "/evil\ndir with spaces/good.omni";
        const auto req = parse_vec({ "radiance", "--model", p });
        REQUIRE(req.action == fleet::CliAction::DirectOmni);
        fleet::FleetConfig fc;
        REQUIRE_EQ(fleet::load_direct_omni(req, &fc), RAD_OK);
        CHECK_EQ(fc.models[0].name, "good");
        REQUIRE_EQ(fc.models[0].aliases.size(), 1u);
        CHECK_EQ(fc.models[0].aliases[0], "default");
    }
    {
        /* Leading-dash stem like "-h.omni" via --model must not trigger config_parse() help. */
        const std::string p = std::string(kMissingDir) + "/-h.omni";
        const auto req = parse_vec({ "radiance", "--model", p, "--port", "8003" });
        REQUIRE(req.action == fleet::CliAction::DirectOmni);
        fleet::FleetConfig fc;
        REQUIRE_EQ(fleet::load_direct_omni(req, &fc), RAD_OK);
        REQUIRE_EQ(fc.models.size(), 1u);
        CHECK_EQ(fc.models[0].cfg.model, p);
        CHECK_EQ(fc.models[0].name, "default");
        CHECK_EQ(fc.models[0].cfg.port, 8003);
    }
}

TEST(non_omni_paths_fall_through_to_refuse_flags) {
    CHECK(parse_vec({ "radiance", "foo.rad", "--port", "8000" }).action == fleet::CliAction::RefuseFlags);
    CHECK(parse_vec({ "radiance", "-m", "foo.rad", "--port", "8000" }).action == fleet::CliAction::RefuseFlags);
    CHECK(parse_vec({ "radiance", "--model", "foo.rad" }).action == fleet::CliAction::RefuseFlags);
    CHECK(parse_vec({ "radiance", "Qwen/Qwen3-8B", "--port", "8000" }).action == fleet::CliAction::RefuseFlags);
    CHECK(parse_vec({ "radiance", "/models/hf_dir" }).action == fleet::CliAction::RefuseFlags);
    CHECK(parse_vec({ "radiance", "/models/foo.omni/" }).action == fleet::CliAction::RefuseFlags);
    CHECK(parse_vec({ "radiance", ".omni" }).action == fleet::CliAction::RefuseFlags);
    CHECK(parse_vec({ "radiance", "/tmp/.omni" }).action == fleet::CliAction::RefuseFlags);
    CHECK(parse_vec({ "radiance", "--port", "8000" }).action == fleet::CliAction::RefuseFlags);
    CHECK(parse_vec({ "radiance", "--port=8000", "foo.omni" }).action == fleet::CliAction::RefuseFlags);
    CHECK(parse_vec({ "radiance", "--check" }).action == fleet::CliAction::RefuseFlags);
}

TEST(existing_disk_files_enforce_omni_magic_and_file_type) {
    TempDir tmp;

    /* Valid 8-byte OMNI v1.0 magic accepted (regular file + symlink to valid regular file). */
    uint8_t valid_hdr[64] = {};
    std::memcpy(valid_hdr, OMNI_MAGIC_STR, 8);
    const std::string valid_path = tmp.write_bytes("valid.omni", valid_hdr, sizeof(valid_hdr));
    {
        const auto req = parse_vec({ "radiance", valid_path, "--port", "8010" });
        REQUIRE(req.action == fleet::CliAction::DirectOmni);
        fleet::FleetConfig fc;
        REQUIRE_EQ(fleet::load_direct_omni(req, &fc), RAD_OK);
        CHECK_EQ(fc.models[0].cfg.model, valid_path);
        CHECK_EQ(fc.models[0].cfg.port, 8010);
        CHECK_EQ(fc.models[0].name, "valid");
        CHECK(!fleet::reload_refusal_reason(fc).empty());
    }
    {
        const auto sym_valid = tmp.dir / "link_valid.omni";
        std::filesystem::create_symlink(valid_path, sym_valid);
        const auto req = parse_vec({ "radiance", sym_valid.string() });
        REQUIRE(req.action == fleet::CliAction::DirectOmni);
        fleet::FleetConfig fc;
        REQUIRE_EQ(fleet::load_direct_omni(req, &fc), RAD_OK);
        CHECK_EQ(fc.models[0].name, "link_valid");
    }

    /* Fake .omni containing RAD2 magic (renamed .rad) MUST fail cleanly and leave *out untouched. */
    const uint8_t rad_magic[16] = { 'R', 'A', 'D', '2', 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0 };
    const std::string fake_rad = tmp.write_bytes("fake_rad.omni", rad_magic, sizeof(rad_magic));
    {
        const auto req = parse_vec({ "radiance", fake_rad });
        REQUIRE(req.action == fleet::CliAction::DirectOmni);
        fleet::FleetConfig fc;
        fc.path = "sentinel";
        CHECK(fleet::load_direct_omni(req, &fc) != RAD_OK);
        CHECK_EQ(fc.path, "sentinel");
        CHECK(fc.models.empty());
    }

    /* Symlink named .omni pointing to a renamed .rad file MUST be rejected. */
    const auto sym_rad = tmp.dir / "link_rad.omni";
    std::filesystem::create_symlink(fake_rad, sym_rad);

    /* Dangling symlink MUST be rejected. */
    const auto sym_dangling = tmp.dir / "dangling.omni";
    std::filesystem::create_symlink(tmp.dir / "no_such_target.omni", sym_dangling);

    /* Wrong-version magic ("OMNI\0\0\0\x02"), arbitrary text, empty file, truncated 4-byte magic. */
    const uint8_t wrong_ver[8] = { 'O', 'M', 'N', 'I', 0, 0, 0, 2 };
    const std::string bad_ver  = tmp.write_bytes("v2.omni", wrong_ver, sizeof(wrong_ver));
    const std::string fake_txt = tmp.write_bytes("fake.omni", "hello world\n", 12);
    const std::string empty_f  = tmp.write_bytes("empty.omni", nullptr, 0);
    const std::string short_f  = tmp.write_bytes("short.omni", "OMNI", 4);

    /* Directory named dir.omni and ENOTDIR path (<regular_file>/child.omni). */
    const auto dir_omni = tmp.dir / "dir.omni";
    REQUIRE(std::filesystem::create_directory(dir_omni));
    const std::string enotdir_path = valid_path + "/child.omni";

    /* FIFO named pipe.omni: must fail cleanly WITHOUT blocking open()/read(). */
    const auto fifo_omni = tmp.dir / "pipe.omni";
    REQUIRE_EQ(::mkfifo(fifo_omni.c_str(), 0600), 0);

    for (const std::string& bad : { sym_rad.string(), sym_dangling.string(), bad_ver, fake_txt,
                                    empty_f, short_f, dir_omni.string(), enotdir_path,
                                    fifo_omni.string() }) {
        const auto req = parse_vec({ "radiance", bad });
        REQUIRE(req.action == fleet::CliAction::DirectOmni);
        fleet::FleetConfig fc;
        CHECK(fleet::load_direct_omni(req, &fc) != RAD_OK);
    }

    /* Unreadable regular .omni file (EACCES) MUST fail cleanly when not running as root. */
    if (::geteuid() != 0) {
        const std::string unreadable = tmp.write_bytes("no_read.omni", valid_hdr, sizeof(valid_hdr));
        REQUIRE_EQ(::chmod(unreadable.c_str(), 0000), 0);
        const auto req = parse_vec({ "radiance", unreadable });
        REQUIRE(req.action == fleet::CliAction::DirectOmni);
        fleet::FleetConfig fc;
        CHECK(fleet::load_direct_omni(req, &fc) != RAD_OK);
        (void)::chmod(unreadable.c_str(), 0600);
    }
}

TEST(reload_refusal_guard_distinguishes_direct_omni_from_yaml) {
    fleet::FleetConfig yaml_fc;
    REQUIRE_EQ(fleet::parse("models:\n  qwen:\n    model: /m/q.rad\n", "fleet.yaml", &yaml_fc), RAD_OK);
    CHECK(!yaml_fc.from_cli_omni);
    CHECK(fleet::reload_refusal_reason(yaml_fc).empty());

    const std::string p = std::string(kMissingDir) + "/qwen.omni";
    const auto req = parse_vec({ "radiance", p });
    fleet::FleetConfig cli_fc;
    REQUIRE_EQ(fleet::load_direct_omni(req, &cli_fc), RAD_OK);
    CHECK(cli_fc.from_cli_omni);
    const std::string reason = fleet::reload_refusal_reason(cli_fc);
    CHECK(!reason.empty());
    CHECK(reason.find("--config FILE") != std::string::npos);
}

TEST(direct_loader_defensive_api_guards) {
    fleet::CliRequest req;
    req.action = fleet::CliAction::DirectOmni;
    req.model_path = std::string(kMissingDir) + "/ok.omni";

    /* Null output pointer rejected. */
    CHECK(fleet::load_direct_omni(req, nullptr) != RAD_OK);

    /* Wrong action rejected. */
    fleet::FleetConfig fc;
    req.action = fleet::CliAction::ConfigFile;
    CHECK(fleet::load_direct_omni(req, &fc) != RAD_OK);

    /* Embedded NUL in model_path rejected. */
    req.action = fleet::CliAction::DirectOmni;
    req.model_path = std::string("/tmp/a\0b.omni", 13);
    CHECK(fleet::load_direct_omni(req, &fc) != RAD_OK);

    /* Out-of-range port, tp, and bad host on manually constructed CliRequest rejected. */
    req.model_path = std::string(kMissingDir) + "/ok.omni";
    req.has_port = true; req.port = 0;
    CHECK(fleet::load_direct_omni(req, &fc) != RAD_OK);
    req.port = 65536;
    CHECK(fleet::load_direct_omni(req, &fc) != RAD_OK);
    req.has_port = false; req.port = 8000;

    req.has_tp = true; req.tp = 0;
    CHECK(fleet::load_direct_omni(req, &fc) != RAD_OK);
    req.tp = 17;
    CHECK(fleet::load_direct_omni(req, &fc) != RAD_OK);
    req.has_tp = false; req.tp = 1;

    req.has_host = true; req.host = std::string("127.0.0.1\0x", 11);
    CHECK(fleet::load_direct_omni(req, &fc) != RAD_OK);
    req.host = "-h";
    CHECK(fleet::load_direct_omni(req, &fc) != RAD_OK);
}

TEST(conflicting_config_invalid_bounds_and_unknown_flags_refused) {
    /* Conflicting --config + .omni (both orders, all forms, including trailing --config). */
    CHECK(parse_vec({ "radiance", "--config", "a.yaml", "foo.omni" }).action == fleet::CliAction::InvalidDirect);
    CHECK(parse_vec({ "radiance", "--config", "a.yaml", "-m", "foo.omni" }).action == fleet::CliAction::InvalidDirect);
    CHECK(parse_vec({ "radiance", "--config", "a.yaml", "--model", "foo.omni" }).action == fleet::CliAction::InvalidDirect);
    CHECK(parse_vec({ "radiance", "foo.omni", "--config", "a.yaml" }).action == fleet::CliAction::InvalidDirect);
    CHECK(parse_vec({ "radiance", "foo.omni", "--config" }).action == fleet::CliAction::InvalidDirect);
    CHECK(parse_vec({ "radiance", "--config", "a.yaml", "--port", "8000" }).action == fleet::CliAction::RefuseFlags);

    /* Invalid --port values. */
    for (const char* p : { "0", "-1", "65536", "99999", "abc", "", "8000x", "+8000", " 8000" }) {
        CHECK(parse_vec({ "radiance", "foo.omni", "--port", p }).action == fleet::CliAction::InvalidDirect);
    }
    CHECK(parse_vec({ "radiance", "foo.omni", "--port" }).action == fleet::CliAction::InvalidDirect);
    CHECK(parse_vec({ "radiance", "foo.omni", "--port", "8000", "--port", "8001" }).action == fleet::CliAction::InvalidDirect);

    /* Invalid --tp values. */
    for (const char* t : { "0", "-1", "17", "999", "abc", "", "2x", "+2" }) {
        CHECK(parse_vec({ "radiance", "foo.omni", "--tp", t }).action == fleet::CliAction::InvalidDirect);
    }
    CHECK(parse_vec({ "radiance", "foo.omni", "--tp" }).action == fleet::CliAction::InvalidDirect);
    CHECK(parse_vec({ "radiance", "foo.omni", "--tp", "1", "--tp", "2" }).action == fleet::CliAction::InvalidDirect);

    /* Invalid --host values. */
    for (const char* h : { "", "-h", "--help", "-bad", "127.0.0.1 extra", "127.0.0.1\nbad", "\x1b[31m" }) {
        CHECK(parse_vec({ "radiance", "foo.omni", "--host", h }).action == fleet::CliAction::InvalidDirect);
    }
    CHECK(parse_vec({ "radiance", "foo.omni", "--host" }).action == fleet::CliAction::InvalidDirect);
    CHECK(parse_vec({ "radiance", "foo.omni", "--host", "127.0.0.1", "--host", "0.0.0.0" }).action == fleet::CliAction::InvalidDirect);

    /* Multiple model paths. */
    CHECK(parse_vec({ "radiance", "a.omni", "b.omni" }).action == fleet::CliAction::InvalidDirect);
    CHECK(parse_vec({ "radiance", "-m", "a.omni", "--model", "b.omni" }).action == fleet::CliAction::InvalidDirect);
    CHECK(parse_vec({ "radiance", "-m", "a.omni", "b.omni" }).action == fleet::CliAction::InvalidDirect);

    /* Unknown / unsupported extra flags alongside .omni MUST fall through to RefuseFlags. */
    CHECK(parse_vec({ "radiance", "foo.omni", "--temp", "0.7" }).action == fleet::CliAction::RefuseFlags);
    CHECK(parse_vec({ "radiance", "foo.omni", "--kv-cache-dtype", "i8" }).action == fleet::CliAction::RefuseFlags);
    CHECK(parse_vec({ "radiance", "foo.omni", "-v" }).action == fleet::CliAction::RefuseFlags);
    CHECK(parse_vec({ "radiance", "--unknown", "foo.omni" }).action == fleet::CliAction::RefuseFlags);
    /* Preserve upstream --unknown --help refusal precedence. */
    CHECK(parse_vec({ "radiance", "--unknown", "--help" }).action == fleet::CliAction::RefuseFlags);
}

TEST(upstream_cli_modes_preserved) {
    CHECK(fleet::parse_cli(0, nullptr).action == fleet::CliAction::NoArgs);
    CHECK(parse_vec({ "radiance" }).action == fleet::CliAction::NoArgs);
    CHECK(parse_vec({ "radiance", "--help" }).action == fleet::CliAction::Help);
    CHECK(parse_vec({ "radiance", "-h" }).action == fleet::CliAction::Help);

    const auto cfg = parse_vec({ "radiance", "--config", "radiance.yaml" });
    CHECK(cfg.action == fleet::CliAction::ConfigFile);
    CHECK_EQ(cfg.config_path, "radiance.yaml");
    CHECK(!cfg.check);

    const auto cfg_chk = parse_vec({ "radiance", "--check", "--config", "radiance.yaml" });
    CHECK(cfg_chk.action == fleet::CliAction::ConfigFile);
    CHECK_EQ(cfg_chk.config_path, "radiance.yaml");
    CHECK(cfg_chk.check);

    CHECK(parse_vec({ "radiance", "--config", "a.yaml", "--config", "b.yaml" }).action == fleet::CliAction::RefuseFlags);
    CHECK(parse_vec({ "radiance", "--config", "" }).action == fleet::CliAction::RefuseFlags);
    CHECK(parse_vec({ "radiance", "--config" }).action == fleet::CliAction::RefuseFlags);
}

TEST(print_reference_documents_direct_omni_launch) {
    const std::string text = capture_reference();
    CHECK(text.find("--config FILE") != std::string::npos);
    CHECK(text.find("MODEL.omni") != std::string::npos);
    CHECK(text.find("--port") != std::string::npos);
    CHECK(text.find("--host") != std::string::npos);
    CHECK(text.find("--tp") != std::string::npos);
}

#else

TEST(print_reference_omits_direct_omni_when_disabled) {
    const std::string text = capture_reference();
    CHECK(text.find("--config FILE") != std::string::npos);
    CHECK(text.find("MODEL.omni") == std::string::npos);
}

#endif  // RAD_OMNI_ONLY
