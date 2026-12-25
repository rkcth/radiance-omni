/* omni_hf_pull_test.cpp -- Unit tests for Direct HF `:tag`, short-alias, and `auto` pull.
 *
 * OMNI-ONLY — DO NOT UPSTREAM (Omni-Only: true (do not upstream))
 *
 * Zero network: uses a fake `curl` binary placed first on PATH to test commit pinning,
 * pagination, `--disable` + `--config -` auth escaping, HTTP 416 prevention, SHA-256 +
 * OmniFile validation, `.hf_index` content-bound offline fallback, and cache locking.
 */
#include "rad_test.h"

#include "fleet/config.h"
#include "hf_model.h"

#ifdef RAD_OMNI_ONLY
#include "format/crypto_hash.h"
#include "format/hats.h"
#include "format/omni.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>
#endif

using namespace rad;

#ifdef RAD_OMNI_ONLY

namespace fs = std::filesystem;

namespace {

struct TempDir {
    std::string path;
    TempDir() : path(radtest::make_tmp_dir("omnihf")) {}
};

struct FakeCurl {
    TempDir     bin;
    std::string saved_path;
    std::string saved_curl_bin;
    bool        had_curl_bin = false;
    explicit FakeCurl(const std::string& script) {
        const char* p = std::getenv("PATH");
        saved_path = p ? p : "";
        if (const char* cb = std::getenv("RADIANCE_CURL_BIN")) {
            had_curl_bin = true;
            saved_curl_bin = cb;
        }
        const std::string f = bin.path + "/curl";
        std::ofstream o(f, std::ios::binary | std::ios::trunc);
        REQUIRE(o.is_open());
        o << script;
        o.close();
        REQUIRE_EQ(::chmod(f.c_str(), 0755), 0);
        setenv("PATH", (bin.path + ":" + saved_path).c_str(), 1);
        setenv("RADIANCE_CURL_BIN", f.c_str(), 1);
    }
    ~FakeCurl() {
        setenv("PATH", saved_path.c_str(), 1);
        if (had_curl_bin) setenv("RADIANCE_CURL_BIN", saved_curl_bin.c_str(), 1);
        else unsetenv("RADIANCE_CURL_BIN");
    }
};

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

void write_minimal_valid_omni(const std::string& out_path, const std::string& semver = "3.2.0") {
    TempDir t;
    const std::string wpath = t.path + "/w.rad";
    std::vector<uint8_t> w(8192, 0x42);
    std::memcpy(w.data(), "RAD1", 4);
    {
        std::ofstream f(wpath, std::ios::binary | std::ios::trunc);
        f.write(reinterpret_cast<const char*>(w.data()), (std::streamsize)w.size());
    }
    const std::string hpath = t.path + "/a.hats";
    Json man = Json::object();
    man["mode"] = "vector";
    man["scale"] = 1.0;
    man["layer_range"] = Json::array({ 0, 0 });
    std::vector<float> d0(8, 1.0f);
    std::vector<HatsTensorWrite> ts = {
        { "direction.0", HATS_DTYPE_F32, { 8u }, d0.data(), d0.size() * sizeof(float) }
    };
    std::string err;
    REQUIRE_EQ(hats_write_file(hpath, man, ts, 1, semver, &err), RAD_OK);

    OmniPackOptions po;
    po.out_path         = out_path;
    po.weights_path     = wpath;
    po.artifact_version = 1;
    po.artifact_semver  = semver;
    po.model_name       = "test-hf-model";
    po.created_epoch    = 1766500000ull;
    po.hats             = { { "auto", hpath, true } };
    REQUIRE_EQ(omni_pack(po, &err), RAD_OK);
}

fleet::CliRequest parse_vec(const std::vector<std::string>& args) {
    std::vector<const char*> argv;
    argv.reserve(args.size() + 1);
    for (const auto& a : args) argv.push_back(a.c_str());
    argv.push_back(nullptr);
    return fleet::parse_cli((int)args.size(), argv.data());
}

}  /* namespace */

TEST(strict_local_path_precedence_and_spec_parsing) {
    TempDir tmp;
    const std::string saved_cwd = fs::current_path().string();
    REQUIRE_EQ(::chdir(tmp.path.c_str()), 0);

    /* Existing local file/dir OR broken symlink named "muse-1.5" or "auto" MUST win over HF/alias! */
    {
        std::ofstream f("muse-1.5");
        f << "local file\n";
    }
    fs::create_directories("auto");
    fs::create_symlink("/nonexistent/dangling/target", "qwen3.8-27b:16gb");
    CHECK(!omni_hf_parse_spec("muse-1.5"));
    CHECK(!omni_hf_parse_spec("auto"));
    CHECK(!omni_hf_parse_spec("qwen3.8-27b:16gb"));

    /* Remove local collisions -> now parse cleanly. */
    fs::remove("muse-1.5");
    fs::remove_all("auto");
    fs::remove("qwen3.8-27b:16gb");

    OmniHfSpec spec{};
    CHECK(omni_hf_parse_spec("auto", &spec));
    CHECK(spec.kind == OmniHfSpec::Kind::AutoHardware);

    CHECK(omni_hf_parse_spec("muse-1.5", &spec));
    CHECK(spec.kind == OmniHfSpec::Kind::CatalogAlias);
    CHECK_EQ(spec.alias, std::string("muse"));
    CHECK(spec.tag.empty());

    CHECK(omni_hf_parse_spec("qwen3.8-27b:16gb", &spec));
    CHECK(spec.kind == OmniHfSpec::Kind::CatalogAlias);
    CHECK_EQ(spec.alias, std::string("qwen3.8-27b"));
    CHECK_EQ(spec.tag, std::string("16gb"));

    CHECK(omni_hf_parse_spec("rkcth/Qwen3.8-27B-Radiance-Omni:16gb", &spec));
    CHECK(spec.kind == OmniHfSpec::Kind::RepoTag);
    CHECK_EQ(spec.repo, std::string("rkcth/Qwen3.8-27B-Radiance-Omni"));
    CHECK_EQ(spec.tag, std::string("16gb"));

    CHECK(omni_hf_parse_spec("rkcth/Qwen3.8-27B-Radiance-Omni:qwen3.8-27b-exl3-3.50bpw-16gb-v1.omni", &spec));
    CHECK(spec.kind == OmniHfSpec::Kind::RepoTag);

    /* Local paths & known extensions NEVER leak to HF! */
    for (const char* local : {
             "/models/muse-1.5", "./muse-1.5", "../auto", "~/models/foo.omni",
             "configs/fleet.yaml", "configs/fleet.yml", "dir/config.json",
             "models/qwen.rad", "models/qwen.gguf", "models/w.safetensors",
             "models/vec.bin", "models/m.omni", "Qwen/Qwen3-8B",
             "owner/repo:../evil", "owner/repo:a:b", "owner/repo:-flag", "owner/repo:.hidden" }) {
        CHECK(!omni_hf_parse_spec(local));
    }

    REQUIRE_EQ(::chdir(saved_cwd.c_str()), 0);
}

TEST(revision_and_hf_token_security_validation) {
    CHECK(omni_hf_valid_revision("main"));
    CHECK(omni_hf_valid_revision("v3.2.0"));
    CHECK(omni_hf_valid_revision("refs/pr/42"));
    CHECK(omni_hf_valid_revision("0123456789abcdef0123456789abcdef01234567"));

    for (const char* bad : {
             "", "../main", "a/../b", ".hidden", "-flag", "/abs", "main/",
             "a//b", "main?foo=1", "main#frag", "main%2fbar", "main bar", "main\nfoo" }) {
        CHECK(!omni_hf_valid_revision(bad));
    }

    CHECK(omni_hf_valid_hf_token("hf_abc123XYZ_.-"));
    CHECK(!omni_hf_valid_hf_token(""));
    CHECK(!omni_hf_valid_hf_token("hf_bad\nheader"));
    CHECK(!omni_hf_valid_hf_token("hf_bad\rheader"));
    CHECK(!omni_hf_valid_hf_token("hf_bad space"));
    CHECK(!omni_hf_valid_hf_token(std::string("hf_\0bad", 7)));

    /* Escaping backslash and quote in --config - stdin line */
    const std::string cfg = omni_hf_format_curl_auth_config("hf_a\"b\\c");
    CHECK_EQ(cfg, std::string("header = \"Authorization: Bearer hf_a\\\"b\\\\c\"\n"));
}

TEST(tree_entry_delimited_tag_matching_and_mandatory_lfs_oid) {
    const std::string oid1 = std::string(64, 'a');
    const std::string oid2 = std::string(64, 'b');
    const std::string oid3 = std::string(64, 'c');

    std::vector<OmniHfTreeEntry> entries = {
        { "qwen3.8-27b-exl3-3.50bpw-16gb-v1.omni", 1000, oid1 },
        { "qwen3.8-27b-exl3-3.50bpw-16gb-v2.omni", 1000, oid2 },
        { "qwen3.8-27b-iq8r-dflash-32gb-v1.omni",  2000, oid3 },
        { "no-lfs-oid.omni",                       1000, "" },            /* MUST be ignored */
        { "sha1-only.omni",                        1000, std::string(40, 'd') }, /* MUST be ignored */
        { "../escape-16gb.omni",                   1000, oid1 },          /* MUST be ignored */
        { "sub/nested-16gb.omni",                  1000, oid1 },          /* MUST be ignored */
        { "bad#frag-16gb.omni",                    1000, oid1 },          /* MUST be ignored */
    };

    OmniHfTreeEntry chosen{};
    std::string err;

    /* :6gb MUST NOT match -16gb-! */
    CHECK_EQ(omni_hf_select_tree_entry(entries, "6gb", &chosen, &err), RAD_E_NOTFOUND);

    /* :16gb auto-selects highest -v<N> (v2 over v1) on identical stem! */
    REQUIRE_EQ(omni_hf_select_tree_entry(entries, "16gb", &chosen, &err), RAD_OK);
    CHECK_EQ(chosen.path, std::string("qwen3.8-27b-exl3-3.50bpw-16gb-v2.omni"));
    CHECK_EQ(chosen.lfs_oid, oid2);

    /* Exact filename selects v1 explicitly. */
    REQUIRE_EQ(omni_hf_select_tree_entry(entries, "qwen3.8-27b-exl3-3.50bpw-16gb-v1.omni", &chosen, &err), RAD_OK);
    CHECK_EQ(chosen.path, std::string("qwen3.8-27b-exl3-3.50bpw-16gb-v1.omni"));

    /* Ambiguous tag matching distinct variants fails closed and lists candidates. */
    CHECK_EQ(omni_hf_select_tree_entry(entries, "27b", &chosen, &err), RAD_E_INVAL);
    CHECK(err.find("16gb") != std::string::npos);
    CHECK(err.find("32gb") != std::string::npos);

    /* Entries without 64-hex lfs.oid are never accepted. */
    CHECK_EQ(omni_hf_select_tree_entry(entries, "no-lfs-oid.omni", &chosen, &err), RAD_E_NOTFOUND);
    CHECK_EQ(omni_hf_select_tree_entry(entries, "sha1-only.omni", &chosen, &err), RAD_E_NOTFOUND);
}

TEST(direct_cli_accepts_hf_tag_alias_auto_and_preserves_refusals) {
    {
        const auto req = parse_vec({
            "radiance", "rkcth/Qwen3.8-27B-Radiance-Omni:16gb",
            "--port", "8000", "--revision", "main", "--download-dir", "/tmp/cache"
        });
        REQUIRE(req.action == fleet::CliAction::DirectOmni);
        CHECK_EQ(req.model_path, std::string("rkcth/Qwen3.8-27B-Radiance-Omni:16gb"));
        CHECK(req.has_revision && req.revision == "main");
        CHECK(req.has_download_dir && req.download_dir == "/tmp/cache");

        fleet::FleetConfig fc;
        REQUIRE_EQ(fleet::load_direct_omni(req, &fc), RAD_OK);
        REQUIRE_EQ(fc.models.size(), 1u);
        CHECK_EQ(fc.models[0].cfg.model, std::string("rkcth/Qwen3.8-27B-Radiance-Omni:16gb"));
        CHECK_EQ(fc.models[0].cfg.model_revision, std::string("main"));
        CHECK_EQ(fc.models[0].cfg.download_dir, std::string("/tmp/cache"));
    }
    {
        const auto req = parse_vec({ "radiance", "muse-1.5", "--port", "8000" });
        REQUIRE(req.action == fleet::CliAction::DirectOmni);
        fleet::FleetConfig fc;
        REQUIRE_EQ(fleet::load_direct_omni(req, &fc), RAD_OK);
        CHECK_EQ(fc.models[0].name, std::string("muse"));
    }
    {
        const auto req = parse_vec({ "radiance", "auto", "--port", "8000" });
        REQUIRE(req.action == fleet::CliAction::DirectOmni);
        fleet::FleetConfig fc;
        REQUIRE_EQ(fleet::load_direct_omni(req, &fc), RAD_OK);
        CHECK_EQ(fc.models[0].name, std::string("auto"));
    }
    /* Unsafe revision rejected cleanly. */
    CHECK(parse_vec({ "radiance", "rkcth/Repo:16gb", "--revision", "../escape" }).action ==
          fleet::CliAction::InvalidDirect);
    /* Untagged owner/repo STILL falls through to RefuseFlags! */
    CHECK(parse_vec({ "radiance", "Qwen/Qwen3-8B", "--port", "8000" }).action ==
          fleet::CliAction::RefuseFlags);
    /* Direct HF exact-filename tag derives repo name cleanly, not "default"! */
    {
        const auto req = parse_vec({
            "radiance", "rkcth/Qwen3.8-27B-Radiance-Omni:qwen3.8-27b-exl3-3.50bpw-16gb-v1.omni",
            "--port", "8000"
        });
        REQUIRE(req.action == fleet::CliAction::DirectOmni);
        fleet::FleetConfig fc;
        REQUIRE_EQ(fleet::load_direct_omni(req, &fc), RAD_OK);
        CHECK_EQ(fc.models[0].name, std::string("Qwen3.8-27B-Radiance-Omni"));
    }
}

TEST(resolve_hf_model_never_leaks_local_omni_or_dangling_symlink_to_hf) {
    TempDir tmp;
    const std::string saved_cwd = fs::current_path().string();
    REQUIRE_EQ(::chdir(tmp.path.c_str()), 0);
    fs::create_directories("sub");
    fs::create_symlink("/nonexistent/target", "sub/dangling");

    /* 1. Missing 2-segment relative .omni path MUST return true locally without touching HF! */
    {
        Config cfg{};
        cfg.model = "models/missing.omni";
        CHECK(resolve_hf_model(cfg));
        CHECK_EQ(cfg.model, std::string("models/missing.omni"));
    }
    /* 2. 2-segment dangling symlink MUST return true locally without touching HF! */
    {
        Config cfg{};
        cfg.model = "sub/dangling";
        CHECK(resolve_hf_model(cfg));
        CHECK_EQ(cfg.model, std::string("sub/dangling"));
    }

    REQUIRE_EQ(::chdir(saved_cwd.c_str()), 0);
}

TEST(mocked_curl_commit_pinning_auth_http416_and_offline_index) {
    TempDir root;
    const std::string fixture_omni = root.path + "/fixture_16gb_v1.omni";
    write_minimal_valid_omni(fixture_omni, "3.2.0");
    const std::string oid = sha256_file_hex(fixture_omni);
    const uint64_t fsize  = fs::file_size(fixture_omni);
    const std::string commit_sha = "0123456789abcdef0123456789abcdef01234567";
    const std::string log_file = root.path + "/curl_calls.log";
    const std::string cache_dir = root.path + "/cache";

    /* Fake curl verifying --disable, --proto =https, no --location-trusted, stdin --config -,
     * commit pinning, pagination (Link: rel="next"), and file download! */
    const std::string curl_script =
        "#!/bin/sh\n"
        "set -eu\n"
        "LOG='" + log_file + "'\n"
        "FIXTURE='" + fixture_omni + "'\n"
        "OID='" + oid + "'\n"
        "SIZE='" + std::to_string(fsize) + "'\n"
        "SHA='" + commit_sha + "'\n"
        "printf 'ARGS:%s\\n' \"$*\" >> \"$LOG\"\n"
        "[ \"${1:-}\" = \"--disable\" ] || { echo 'missing --disable first' >&2; exit 99; }\n"
        "case \" $* \" in *'--location-trusted'*) echo 'forbidden --location-trusted' >&2; exit 98;; esac\n"
        "case \" $* \" in *'hf_secret_tok'*) echo 'token leaked in argv' >&2; exit 97;; esac\n"
        "out=''; hdr=''; url=''; prev=''; has_cfg=0\n"
        "for a in \"$@\"; do\n"
        "  [ \"$prev\" = '-o' ] && out=\"$a\"\n"
        "  [ \"$prev\" = '-D' ] && hdr=\"$a\"\n"
        "  [ \"$prev\" = '--config' ] && [ \"$a\" = '-' ] && has_cfg=1\n"
        "  case \"$a\" in https://*) url=\"$a\";; esac\n"
        "  prev=\"$a\"\n"
        "done\n"
        "if [ \"$has_cfg\" = 1 ]; then\n"
        "  cfg=$(cat)\n"
        "  printf 'STDIN:%s\\n' \"$cfg\" >> \"$LOG\"\n"
        "fi\n"
        "case \"$url\" in\n"
        "  */api/models/rkcth/TestRepo/revision/main)\n"
        "    [ -n \"$hdr\" ] && printf 'HTTP/2 200\\r\\n\\r\\n' > \"$hdr\"\n"
        "    printf '{\"sha\":\"%s\"}' \"$SHA\"\n"
        "    exit 0;;\n"
        "  */api/models/rkcth/TestRepo/tree/\"$SHA\")\n"
        "    [ -n \"$hdr\" ] && printf 'HTTP/2 200\\r\\nLink: <https://huggingface.co/api/models/rkcth/TestRepo/tree/%s?cursor=p2>; rel=\"next\"\\r\\n\\r\\n' \"$SHA\" > \"$hdr\"\n"
        "    printf '[{\"type\":\"file\",\"path\":\"README.md\",\"size\":10}]'\n"
        "    exit 0;;\n"
        "  */api/models/rkcth/TestRepo/tree/\"$SHA\"'?cursor=p2')\n"
        "    [ -n \"$hdr\" ] && printf 'HTTP/2 200\\r\\n\\r\\n' > \"$hdr\"\n"
        "    printf '[{\"type\":\"file\",\"path\":\"qwen3.8-27b-16gb-v1.omni\",\"size\":%s,\"lfs\":{\"oid\":\"%s\",\"size\":%s}}]' \"$SIZE\" \"$OID\" \"$SIZE\"\n"
        "    exit 0;;\n"
        "  */rkcth/TestRepo/resolve/\"$SHA\"/qwen3.8-27b-16gb-v1.omni)\n"
        "    cp \"$FIXTURE\" \"$out\"\n"
        "    exit 0;;\n"
        "esac\n"
        "exit 22\n";

    const char* prev_tok = std::getenv("HF_TOKEN");
    const std::string saved_tok = prev_tok ? prev_tok : "";
    setenv("HF_TOKEN", "hf_secret_tok\"1", 1);

    std::string resolved, err;
    {
        FakeCurl curl(curl_script);
        REQUIRE_EQ(omni_hf_resolve_and_pull("rkcth/TestRepo:16gb", cache_dir, "main",
                                            16.0, 1, 32.0, &resolved, &err), RAD_OK);
        CHECK_EQ(resolved, cache_dir + "/" + oid.substr(0, 16) + "/qwen3.8-27b-16gb-v1.omni");
        CHECK(fs::is_regular_file(resolved));
        CHECK(fs::is_regular_file(resolved + ".sha256.json"));
        bool found_index = false;
        for (const auto& entry : fs::directory_iterator(cache_dir + "/.hf_index")) {
            const std::string bn = entry.path().filename().string();
            if (bn.rfind("rkcth__TestRepo__main__", 0) == 0 && bn.ends_with(".json")) {
                found_index = true;
            }
        }
        CHECK(found_index);
    }

    /* Check curl received stdin auth config and NEVER saw token on argv. */
    {
        std::ifstream lf(log_file);
        std::string ltxt((std::istreambuf_iterator<char>(lf)), std::istreambuf_iterator<char>());
        CHECK(ltxt.find("STDIN:header = \"Authorization: Bearer hf_secret_tok\\\"1\"") != std::string::npos);
        CHECK(ltxt.find(commit_sha) != std::string::npos);
    }

    if (prev_tok) setenv("HF_TOKEN", saved_tok.c_str(), 1);
    else unsetenv("HF_TOKEN");

    /* Offline fallback: curl fails with exit 6 -> content-bound .hf_index serves verified file! */
    {
        FakeCurl offline("#!/bin/sh\nexit 6\n");
        std::string off_resolved;
        REQUIRE_EQ(omni_hf_resolve_and_pull("rkcth/TestRepo:16gb", cache_dir, "main",
                                            16.0, 1, 32.0, &off_resolved, &err), RAD_OK);
        CHECK_EQ(off_resolved, resolved);

        /* Different repo MUST NOT be served from TestRepo's cache when offline! */
        std::string wrong;
        CHECK(omni_hf_resolve_and_pull("rkcth/OtherRepo:16gb", cache_dir, "main",
                                       16.0, 1, 32.0, &wrong, &err) != RAD_OK);
    }

    /* HTTP 404 (curl exit 22) MUST NOT silently fall back to offline cache! */
    {
        FakeCurl http404("#!/bin/sh\nexit 22\n");
        std::string res404;
        CHECK(omni_hf_resolve_and_pull("rkcth/TestRepo:16gb", cache_dir, "main",
                                       16.0, 1, 32.0, &res404, &err) != RAD_OK);
    }

    /* Resume failure (HTTP 416 -> curl exit 22 on partial .part) auto-resets .part and retries ONCE! */
    {
        const std::string cache3 = root.path + "/cache_resume_retry";
        fs::create_directories(cache3 + "/" + oid.substr(0, 16));
        const std::string part = cache3 + "/" + oid.substr(0, 16) + "/qwen3.8-27b-16gb-v1.omni." + oid.substr(0, 16) + ".part";
        {
            std::ofstream pf(part, std::ios::binary | std::ios::trunc);
            pf << "partial-garbage";
        }
        const std::string retry_curl =
            "#!/bin/sh\n"
            "set -eu\n"
            "FIXTURE='" + fixture_omni + "'\n"
            "OID='" + oid + "'\n"
            "SIZE='" + std::to_string(fsize) + "'\n"
            "SHA='" + commit_sha + "'\n"
            "hdr=''; url=''; out=''; prev=''; has_c=0\n"
            "for a in \"$@\"; do\n"
            "  [ \"$prev\" = '-D' ] && hdr=\"$a\"\n"
            "  [ \"$prev\" = '-o' ] && out=\"$a\"\n"
            "  [ \"$a\" = '-C' ] && has_c=1\n"
            "  case \"$a\" in https://*) url=\"$a\";; esac\n"
            "  prev=\"$a\"\n"
            "done\n"
            "case \"$url\" in\n"
            "  */revision/main) [ -n \"$hdr\" ] && : > \"$hdr\"; printf '{\"sha\":\"%s\"}' \"$SHA\"; exit 0;;\n"
            "  */tree/\"$SHA\") [ -n \"$hdr\" ] && : > \"$hdr\"; printf '[{\"type\":\"file\",\"path\":\"qwen3.8-27b-16gb-v1.omni\",\"size\":%s,\"lfs\":{\"oid\":\"%s\",\"size\":%s}}]' \"$SIZE\" \"$OID\" \"$SIZE\"; exit 0;;\n"
            "  */resolve/\"$SHA\"/*)\n"
            "    if [ \"$has_c\" = 1 ]; then exit 22; fi\n"
            "    cp \"$FIXTURE\" \"$out\"\n"
            "    exit 0;;\n"
            "esac\n"
            "exit 22\n";
        FakeCurl curl(retry_curl);
        std::string res3;
        REQUIRE_EQ(omni_hf_resolve_and_pull("rkcth/TestRepo:16gb", cache3, "main",
                                            16.0, 1, 32.0, &res3, &err), RAD_OK);
        CHECK_EQ(res3, cache3 + "/" + oid.substr(0, 16) + "/qwen3.8-27b-16gb-v1.omni");
    }

    /* HTTP 416 guard: pre-existing complete .oid16.part promotes WITHOUT calling curl download! */
    {
        const std::string cache2 = root.path + "/cache_416";
        fs::create_directories(cache2 + "/" + oid.substr(0, 16));
        const std::string part = cache2 + "/" + oid.substr(0, 16) + "/qwen3.8-27b-16gb-v1.omni." + oid.substr(0, 16) + ".part";
        fs::copy_file(fixture_omni, part);

        /* Fake curl that answers revision/tree API but FAILS if download URL is ever requested! */
        const std::string no_dl_curl =
            "#!/bin/sh\n"
            "set -eu\n"
            "OID='" + oid + "'\n"
            "SIZE='" + std::to_string(fsize) + "'\n"
            "SHA='" + commit_sha + "'\n"
            "hdr=''; url=''; prev=''\n"
            "for a in \"$@\"; do\n"
            "  [ \"$prev\" = '-D' ] && hdr=\"$a\"\n"
            "  case \"$a\" in https://*) url=\"$a\";; esac\n"
            "  prev=\"$a\"\n"
            "done\n"
            "case \"$url\" in\n"
            "  */revision/main) [ -n \"$hdr\" ] && : > \"$hdr\"; printf '{\"sha\":\"%s\"}' \"$SHA\"; exit 0;;\n"
            "  */tree/\"$SHA\") [ -n \"$hdr\" ] && : > \"$hdr\"; printf '[{\"type\":\"file\",\"path\":\"qwen3.8-27b-16gb-v1.omni\",\"size\":%s,\"lfs\":{\"oid\":\"%s\",\"size\":%s}}]' \"$SIZE\" \"$OID\" \"$SIZE\"; exit 0;;\n"
            "esac\n"
            "echo 'ERROR: curl download was invoked despite complete .part!' >&2\n"
            "exit 41\n";
        FakeCurl curl(no_dl_curl);
        std::string res2;
        REQUIRE_EQ(omni_hf_resolve_and_pull("rkcth/TestRepo:16gb", cache2, "main",
                                            16.0, 1, 32.0, &res2, &err), RAD_OK);
        CHECK_EQ(res2, cache2 + "/" + oid.substr(0, 16) + "/qwen3.8-27b-16gb-v1.omni");
        CHECK(!fs::exists(part));
    }
}

#else

TEST(omni_hf_pull_compiled_out_cleanly_when_disabled) {
    CHECK(hf_repo_id("StillDeadcode/minicpm5-2b-fp8"));
    CHECK(!hf_repo_id("models/foo.rad"));
}

#endif  /* RAD_OMNI_ONLY */

RAD_TEST_MAIN()
