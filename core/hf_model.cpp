/* hf_model.cpp -- resolve a --model that is a Hugging Face repo id (hf_model.h).
 *
 * main.cpp calls resolve_hf_model() once, between config_parse and the Engine; bring-up then sees
 * a plain file or directory. Fetching is scripts/hfget.sh (curl and jq), run as a child process
 * from libexec/radiance/ beside the binary, installed or in the build tree.
 *
 * Downloads go to the XDG cache by default, or --download-dir (vLLM's name), not $RADIANCE_HOME,
 * which is a plugin search path whose default is not user-writable.
 *
 * An unreachable hub does not stop a restart: hfget.sh exits 3 when it changed nothing on disk,
 * and the copy a complete fetch left (marked by its success manifest) is served with a warning.
 * Any other failure may leave a partial file, so nothing is served.
 *
 * Under #ifdef RAD_OMNI_ONLY (OMNI-ONLY — DO NOT UPSTREAM):
 * Adds direct HF `:tag` pulls, catalog short aliases, and `auto` selection using zero new C++
 * library dependencies (in-tree Json, Sha256, OmniFile, and hardened posix_spawn("curl")). */
#include "hf_model.h"

#include "rad_internal.h"

#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

#ifdef RAD_OMNI_ONLY
#include "device/device.h"
#include "format/crypto_hash.h"
#include "format/omni.h"
#include "format/omni_canonical.h"
#include "util/json.h"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cstdio>
#include <ctime>
#include <fcntl.h>
#include <fstream>
#include <limits>
#include <map>
#include <signal.h>
#include <spawn.h>
#include <sys/file.h>
#include <sys/random.h>
#include <sys/socket.h>
#include <sys/stat.h>
#ifdef _WIN32
#include <windows.h>
#undef near
#undef far
#include "sysinfo_win32.h"
#endif

#ifndef _WIN32
extern char** environ;
#endif

#ifndef RAD_OMNI_ENGINE_SEMVER
#define RAD_OMNI_ENGINE_SEMVER "3.4.0"
#endif
#endif

namespace rad {

namespace fs = std::filesystem;

namespace {

bool repo_part(const std::string& p) {
    if (p.empty() || p.front() == '.' || p.front() == '-') return false;
    for (char ch : p) {
        const bool ok = (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
                        (ch >= '0' && ch <= '9') || ch == '.' || ch == '_' || ch == '-';
        if (!ok) return false;
    }
    return true;
}

/* <exe>/../libexec/radiance/hfget.{ps1,sh}, which is where the install puts it and where the build
 * copies it. */
std::string hfget_path() {
#ifdef _WIN32
    std::wstring buf(32768, L'\0');
    const DWORD n = GetModuleFileNameW(nullptr, buf.data(), static_cast<DWORD>(buf.size()));
    if (n == 0 || n >= buf.size()) return std::string();
    buf.resize(n);
    const fs::path base = fs::path(buf).parent_path() / L".." / L"libexec" / L"radiance";
    auto to_utf8 = [](const std::wstring& w) -> std::string {
        const int need = WideCharToMultiByte(CP_UTF8, 0, w.c_str(), static_cast<int>(w.size()),
                                             nullptr, 0, nullptr, nullptr);
        if (need <= 0) return {};
        std::string out(static_cast<size_t>(need), '\0');
        WideCharToMultiByte(CP_UTF8, 0, w.c_str(), static_cast<int>(w.size()),
                            out.data(), need, nullptr, nullptr);
        return out;
    };
    const fs::path ps1 = (base / L"hfget.ps1").lexically_normal();
    const DWORD pa = GetFileAttributesW(ps1.c_str());
    if (pa != INVALID_FILE_ATTRIBUTES && (pa & FILE_ATTRIBUTE_DIRECTORY) == 0) {
        return to_utf8(ps1.wstring());
    }
    const fs::path sh = (base / L"hfget.sh").lexically_normal();
    const DWORD sa = GetFileAttributesW(sh.c_str());
    if (sa != INVALID_FILE_ATTRIBUTES && (sa & FILE_ATTRIBUTE_DIRECTORY) == 0) {
        return to_utf8(sh.wstring());
    }
    return std::string();
#else
    char buf[4096];
    const ssize_t n = readlink("/proc/self/exe", buf, sizeof buf - 1);
    if (n <= 0) return std::string();
    buf[n] = '\0';
    const fs::path base = fs::path(buf).parent_path() / ".." / "libexec" / "radiance";
    std::error_code ec;
    const fs::path sh = base / "hfget.sh";
    return fs::is_regular_file(sh, ec) ? sh.lexically_normal().string() : std::string();
#endif
}

/* The script's exit status, or -1 when it could not be run. `rev` empty leaves the script's own
 * default: the repo's moving default branch. */
int run_hfget(const std::string& script, const std::string& repo, const std::string& dest,
              const std::string& rev) {
#ifdef _WIN32
    std::vector<std::string> args;
    if (script.size() > 4 && _stricmp(script.c_str() + script.size() - 4, ".ps1") == 0) {
        /* Resolve Windows PowerShell from GetWindowsDirectoryW (never bare powershell.exe / CWD). */
        std::string ps_bin = "powershell.exe";
        wchar_t win_dir[MAX_PATH + 1] = {};
        const UINT wn = GetWindowsDirectoryW(win_dir, MAX_PATH);
        if (wn > 0 && wn < MAX_PATH) {
            const fs::path p = fs::path(std::wstring(win_dir, wn)) /
                               L"System32" / L"WindowsPowerShell" / L"v1.0" / L"powershell.exe";
            const DWORD attrs = GetFileAttributesW(p.c_str());
            if (attrs != INVALID_FILE_ATTRIBUTES && (attrs & FILE_ATTRIBUTE_DIRECTORY) == 0) {
                const std::wstring pw = p.wstring();
                const int need = WideCharToMultiByte(CP_UTF8, 0, pw.c_str(), static_cast<int>(pw.size()),
                                                     nullptr, 0, nullptr, nullptr);
                if (need > 0) {
                    ps_bin.assign(static_cast<size_t>(need), '\0');
                    WideCharToMultiByte(CP_UTF8, 0, pw.c_str(), static_cast<int>(pw.size()),
                                        ps_bin.data(), need, nullptr, nullptr);
                }
            }
        }
        args = { ps_bin, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                 script, repo, dest };
        if (!rev.empty()) args.push_back(rev);
    } else {
        args = { "sh", script, repo, dest };
        if (!rev.empty()) args.push_back(rev);
    }
    std::vector<char*> argv;
    argv.reserve(args.size() + 1);
    for (auto& a : args) argv.push_back(a.data());
    argv.push_back(nullptr);
    pid_t pid = -1;
    const int sp = ::posix_spawnp(&pid, argv[0], nullptr, nullptr, argv.data(), _environ);
    if (sp != 0) {
        RAD_ERR("hfget: posix_spawnp(%s): %s", argv[0], std::strerror(sp));
        return -1;
    }
    int status = 0;
    while (::waitpid(pid, &status, 0) < 0)
        if (errno != EINTR) return -1;
    return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
#else
    const pid_t pid = fork();
    if (pid < 0) {
        RAD_ERR("hfget: fork: %s", std::strerror(errno));
        return -1;
    }
    if (pid == 0) {
        const char* argv[] = { "sh", script.c_str(), repo.c_str(), dest.c_str(),
                               rev.empty() ? nullptr : rev.c_str(), nullptr };
        execv("/bin/sh", const_cast<char* const*>(argv));
        std::fprintf(stderr, "hfget: /bin/sh: %s\n", std::strerror(errno));
        _exit(127);
    }
    int status = 0;
    while (waitpid(pid, &status, 0) < 0)
        if (errno != EINTR) return -1;
    return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
#endif
}

#ifdef RAD_OMNI_ONLY
/* ================================================================== OMNI-ONLY HF pull helpers */

constexpr size_t   kMaxJsonBytes        = 16u << 20;             /* 16 MiB API JSON cap */
constexpr int      kMaxTreePages        = 200;                   /* max pagination pages */
constexpr uint64_t kMaxDownloadBytes    = 256ull << 30;          /* 256 GiB single-file cap */

std::string to_lower_ascii(std::string s) {
    for (char& ch : s) ch = (char)std::tolower((unsigned char)ch);
    return s;
}

bool is_hex_n(const std::string& s, size_t n) {
    if (s.size() != n) return false;
    for (char ch : s) {
        if (!((ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f') || (ch >= 'A' && ch <= 'F')))
            return false;
    }
    return true;
}

bool is_safe_tag(const std::string& tag) {
    if (tag.empty() || tag.size() > 128) return false;
    if (tag.front() == '.' || tag.front() == '-') return false;
    if (tag.find("..") != std::string::npos) return false;
    for (char ch : tag) {
        const bool ok = (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
                        (ch >= '0' && ch <= '9') || ch == '.' || ch == '_' || ch == '-';
        if (!ok) return false;
    }
    return true;
}

bool is_safe_tree_filename(const std::string& name) {
    if (name.empty() || name.size() > 255) return false;
    if (name.front() == '.') return false;
    if (name.find('/') != std::string::npos || name.find('\\') != std::string::npos ||
        name.find("..") != std::string::npos)
        return false;
    for (unsigned char ch : name) {
        if (ch < 0x20 || ch == 0x7f || ch == '#' || ch == '?') return false;
    }
    return true;
}

std::string percent_encode_path(const std::string& path) {
    static const char* kHex = "0123456789ABCDEF";
    std::string out;
    out.reserve(path.size());
    for (unsigned char c : path) {
        if (std::isalnum(c) || c == '-' || c == '_' || c == '.' || c == '~' || c == '/') {
            out.push_back((char)c);
        } else {
            out.push_back('%');
            out.push_back(kHex[(c >> 4) & 0xf]);
            out.push_back(kHex[c & 0xf]);
        }
    }
    return out;
}

std::string sanitize_index_key(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        const bool ok = std::isalnum((unsigned char)c) || c == '.' || c == '-' || c == '_';
        out.push_back(ok ? c : '_');
    }
    return out;
}

std::string random_hex16() {
    uint64_t v = 0;
    const ssize_t r = ::getrandom(&v, sizeof(v), 0);
    if (r != (ssize_t)sizeof(v)) {
        const int ufd = ::open("/dev/urandom", O_RDONLY | O_CLOEXEC);
        bool ok = false;
        if (ufd >= 0) {
            ok = (::read(ufd, &v, sizeof(v)) == (ssize_t)sizeof(v));
            ::close(ufd);
        }
        if (!ok) {
            struct timespec ts{};
            ::clock_gettime(CLOCK_MONOTONIC, &ts);
            v = ((uint64_t)(uint32_t)::getpid() << 32) ^
                (uint64_t)ts.tv_sec ^ ((uint64_t)ts.tv_nsec << 13);
        }
    }
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%016llx", (unsigned long long)v);
    return std::string(buf);
}

bool is_hf_origin_url(const std::string& url) {
    if (url.rfind("https://huggingface.co/", 0) != 0) return false;
    for (unsigned char ch : url) {
        if (ch <= 0x20 || ch == 0x7f) return false;
    }
    return true;
}

bool read_file_bounded(const std::string& path, size_t max_bytes, std::string* out) {
    out->clear();
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    if (fd < 0) return false;
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0 ||
        (uint64_t)st.st_size > (uint64_t)max_bytes) {
        ::close(fd);
        return false;
    }
    out->resize((size_t)st.st_size);
    size_t off = 0;
    while (off < out->size()) {
        const ssize_t n = ::read(fd, out->data() + off, out->size() - off);
        if (n < 0) {
            if (errno == EINTR) continue;
            ::close(fd);
            out->clear();
            return false;
        }
        if (n == 0) {
            out->resize(off);
            break;
        }
        off += (size_t)n;
    }
    ::close(fd);
    return true;
}

std::string sha256_string_hex(const std::string& s) {
    Sha256 sha;
    sha.update(s.data(), s.size());
    const auto d = sha.finish();
    return sha256_to_hex(d.data());
}

struct CatalogVariant {
    std::string variant_key;
    std::string filename;
    std::string hf_repo;
    std::string url;
    uint64_t    size_bytes = 0;
    std::string sha256;
    std::string min_engine_semver;
    uint32_t    container_abi = 1;
    bool        available_on_hf = true;
};

struct CatalogModel {
    std::string                 id;
    std::vector<std::string>    aliases;
    std::string                 default_variant;
    std::vector<CatalogVariant> variants;
};

/* Built-in fallback catalog mirroring docs/omni_manifest.json (used when no manifest JSON is on disk). */
std::vector<CatalogModel> builtin_catalog() {
    return {
        {
            "muse",
            {"muse", "muse-glimmer", "muse-1.5", "muse-glimmer-1.5"},
            "32gb",
            {{
                "32gb",
                "muse-glimmer-1.5-30b-ktq-m500-tp1-v1.omni",
                "rkcth/Muse-Glimmer-1.5-30B-Radiance-Omni",
                "https://huggingface.co/rkcth/Muse-Glimmer-1.5-30B-Radiance-Omni/resolve/main/muse-glimmer-1.5-30b-ktq-m500-tp1-v1.omni",
                27054056256ull,
                "fd4ed5363dd0ef1307d08fcd0e4bdb1d3beee1f7370bd291f3c82a44e452f55b",
                "3.1.0", 1, true
            }}
        },
        {
            "nemochonk",
            {"nemochonk", "nemochonk-95b", "mistral-5-nano"},
            "iq8r",
            {{
                "iq8r",
                "nemochonk-nano-95b-a7b-iq8r-v1.omni",
                "rkcth/NemoChonk-Nano-95B-A7B-Radiance-Omni",
                "https://huggingface.co/rkcth/NemoChonk-Nano-95B-A7B-Radiance-Omni/resolve/main/nemochonk-nano-95b-a7b-iq8r-v1.omni",
                59233432384ull,
                "8db5de9263d7ed027f619653dae1c5c813e11641e1e9a346480e054a3497add7",
                "3.1.0", 1, true
            }}
        },
        {
            "qwen3.8-27b",
            {"qwen3.8-27b", "qwen38-27b", "qwen27b"},
            "auto",
            {
                {
                    "16gb",
                    "qwen3.8-27b-exl3-3.50bpw-16gb-v1.omni",
                    "rkcth/Qwen3.8-27B-Radiance-Omni",
                    "https://huggingface.co/rkcth/Qwen3.8-27B-Radiance-Omni/resolve/main/qwen3.8-27b-exl3-3.50bpw-16gb-v1.omni",
                    14357881664ull,
                    "f75a34ade6d1bacd4d696b2b3269b499c728e668a6a2d7ba3d2a6d8832f3e898",
                    "3.1.0", 1, true
                },
                {
                    "32gb",
                    "qwen3.8-27b-iq8r-dflash-v2.omni",
                    "rkcth/Qwen3.8-27B-Radiance-Omni",
                    "https://huggingface.co/rkcth/Qwen3.8-27B-Radiance-Omni/resolve/main/qwen3.8-27b-iq8r-dflash-v2.omni",
                    30894973504ull,
                    "3f9b5409f4d54cfc8efaf08827af48a1909453a885a79902460ac241b9c91012",
                    "3.0.0", 1, true
                }
            }
        },
        {
            "qwen4",
            {"qwen4", "qwen4-35b", "qwen4-35b-a3b"},
            "auto",
            {
                {
                    "bf16ple",
                    "qwen4-35b-a3b-superquant-rco43-bf16ple-df2-v3.omni",
                    "rkcth/Qwen4-35B-A3B-Radiance-Omni",
                    "https://huggingface.co/rkcth/Qwen4-35B-A3B-Radiance-Omni/resolve/main/qwen4-35b-a3b-superquant-rco43-bf16ple-df2-v3.omni",
                    65194029632ull,
                    "a1064e7ca53ca81ce9973c6c3a60909c840f686fdadbd9dbbadcb23a1ca5313b",
                    "3.0.0", 1, true
                },
                {
                    "fp8ple",
                    "qwen4-35b-a3b-superquant-rco43-df2-v3.omni",
                    "rkcth/Qwen4-35B-A3B-Radiance-Omni",
                    "https://huggingface.co/rkcth/Qwen4-35B-A3B-Radiance-Omni/resolve/main/qwen4-35b-a3b-superquant-rco43-df2-v3.omni",
                    44706562624ull,
                    "af9b1d41371758d3847c61f415ed29e55de375e77ed3c1206a2001339453de55",
                    "3.0.0", 1, true
                }
            }
        },
        {
            "qwen3.8-flash-next",
            {"qwen3.8-flash-next", "qfn", "flash-next"},
            "iqr-v4",
            {{
                "iqr-v4",
                "qwen3.8-next-flash-iqr-v4-v2.omni",
                "rkcth/Qwen3.8-Flash-Next-Radiance-Omni",
                "https://huggingface.co/rkcth/Qwen3.8-Flash-Next-Radiance-Omni/resolve/main/qwen3.8-next-flash-iqr-v4-v2.omni",
                121717682752ull,
                "8f33f39fe0f125ca79f6406c05f4d35c1af05e0e83ac2a777f57d1828e0a1181",
                "3.0.0", 1, true
            }}
        },
        {
            "gemma4",
            {"gemma4", "gemma-4", "gemma4-31b", "gemma-4-31b-it"},
            "w4a8",
            {{
                "w4a8",
                "gemma4-31b-it-w4a8-df-v2.omni",
                "rkcth/Gemma-4-31B-it-Radiance-Omni",
                "https://huggingface.co/rkcth/Gemma-4-31B-it-Radiance-Omni/resolve/main/gemma4-31b-it-w4a8-df-v2.omni",
                23511626176ull,
                "ba9ea4661f05d53a779fd393ef1e0bb64ddd9ed1a2f8b92f433e32aab6d982d7",
                "3.0.0", 1, false
            }}
        },
    };
}

bool load_catalog_from_file(const std::string& path, std::vector<CatalogModel>* out) {
    std::string txt;
    if (!read_file_bounded(path, 4u << 20, &txt) || txt.empty()) return false;
    try {
        const Json root = Json::parse(txt);
        if (!root.is_object() || !root.contains("models") || !root["models"].is_array())
            return false;
        std::vector<CatalogModel> models;
        for (const auto& m : root["models"]) {
            if (!m.is_object() || !m.contains("id") || !m["id"].is_string() ||
                !m.contains("variants") || !m["variants"].is_object())
                continue;
            CatalogModel cm{};
            cm.id = m["id"].get<std::string>();
            if (m.contains("default_variant") && m["default_variant"].is_string())
                cm.default_variant = m["default_variant"].get<std::string>();
            if (m.contains("aliases") && m["aliases"].is_array()) {
                for (const auto& a : m["aliases"]) {
                    if (a.is_string()) cm.aliases.push_back(a.get<std::string>());
                }
            }
            for (auto it = m["variants"].begin(); it != m["variants"].end(); ++it) {
                const Json& vd = it.value();
                if (!vd.is_object()) continue;
                CatalogVariant cv{};
                cv.variant_key = it.key();
                if (vd.contains("filename") && vd["filename"].is_string())
                    cv.filename = vd["filename"].get<std::string>();
                if (vd.contains("hf_repo") && vd["hf_repo"].is_string())
                    cv.hf_repo = vd["hf_repo"].get<std::string>();
                if (vd.contains("url") && vd["url"].is_string())
                    cv.url = vd["url"].get<std::string>();
                if (vd.contains("size_bytes") && vd["size_bytes"].is_number_integer()) {
                    const int64_t sz = vd["size_bytes"].get<int64_t>();
                    if (sz <= 0 || (uint64_t)sz > kMaxDownloadBytes) continue;
                    cv.size_bytes = (uint64_t)sz;
                }
                if (vd.contains("sha256") && vd["sha256"].is_string())
                    cv.sha256 = to_lower_ascii(vd["sha256"].get<std::string>());
                if (vd.contains("min_engine_semver") && vd["min_engine_semver"].is_string())
                    cv.min_engine_semver = vd["min_engine_semver"].get<std::string>();
                if (vd.contains("container_abi") && vd["container_abi"].is_number_integer()) {
                    const int64_t abi = vd["container_abi"].get<int64_t>();
                    if (abi <= 0 || abi > (int64_t)std::numeric_limits<uint32_t>::max()) continue;
                    cv.container_abi = (uint32_t)abi;
                }
                if (vd.contains("available_on_hf") && vd["available_on_hf"].is_boolean())
                    cv.available_on_hf = vd["available_on_hf"].get<bool>();
                /* Validate hf_repo format (owner/repo) and origin-bind any supplied URL to huggingface.co. */
                bool repo_ok = false;
                if (!cv.hf_repo.empty()) {
                    const size_t sl = cv.hf_repo.find('/');
                    if (sl != std::string::npos && cv.hf_repo.find('/', sl + 1) == std::string::npos) {
                        repo_ok = repo_part(cv.hf_repo.substr(0, sl)) &&
                                  repo_part(cv.hf_repo.substr(sl + 1));
                    }
                }
                if (!repo_ok) continue;
                if (!cv.url.empty() && !is_hf_origin_url(cv.url)) continue;
                if (!cv.filename.empty() && is_safe_tree_filename(cv.filename) &&
                    is_hex_n(cv.sha256, 64) && cv.size_bytes > 0) {
                    cm.variants.push_back(std::move(cv));
                }
            }
            if (!cm.variants.empty()) models.push_back(std::move(cm));
        }
        if (models.empty()) return false;
        *out = std::move(models);
        return true;
    } catch (...) {
        return false;
    }
}

std::vector<CatalogModel> load_active_catalog() {
    std::vector<CatalogModel> out;
    /* 1. Optional test/operator manifest override */
    if (const char* env = std::getenv("RADIANCE_OMNI_MANIFEST"); env && *env) {
        if (load_catalog_from_file(env, &out)) return out;
    }
    /* 2. Cached user manifest (~/.cache/radiance-omni/omni_manifest.json) */
    std::string cache_base;
    if (const char* x = std::getenv("XDG_CACHE_HOME"); x && *x)
        cache_base = std::string(x) + "/radiance-omni/omni_manifest.json";
    else if (const char* h = std::getenv("HOME"); h && *h)
        cache_base = std::string(h) + "/.cache/radiance-omni/omni_manifest.json";
    if (!cache_base.empty() && load_catalog_from_file(cache_base, &out)) return out;

    /* 3. Bundled manifest beside binary (<radiance_home>/omni_manifest.json) */
    const std::string bundled = default_radiance_home() + "/omni_manifest.json";
    if (load_catalog_from_file(bundled, &out)) return out;

    /* 4. Built-in fallback catalog */
    return builtin_catalog();
}

const CatalogModel* find_catalog_model(const std::vector<CatalogModel>& cat, const std::string& raw_alias) {
    const std::string low = to_lower_ascii(raw_alias);
    for (const auto& m : cat) {
        if (to_lower_ascii(m.id) == low) return &m;
        for (const auto& a : m.aliases) {
            if (to_lower_ascii(a) == low) return &m;
        }
    }
    return nullptr;
}

/* Parse `Link: <https://...>; rel="next"` header from curl -D output. */
std::string parse_next_link_header(const std::string& headers) {
    size_t pos = 0;
    while (pos < headers.size()) {
        size_t nl = headers.find('\n', pos);
        if (nl == std::string::npos) nl = headers.size();
        std::string line = headers.substr(pos, nl - pos);
        pos = nl + 1;
        if (line.size() < 5) continue;
        std::string low = to_lower_ascii(line);
        if (low.rfind("link:", 0) != 0) continue;
        size_t rel_next = low.find("rel=\"next\"");
        if (rel_next == std::string::npos) continue;
        size_t lt = line.rfind('<', rel_next);
        size_t gt = (lt != std::string::npos) ? line.find('>', lt) : std::string::npos;
        if (lt != std::string::npos && gt != std::string::npos && gt > lt + 1) {
            const std::string url = line.substr(lt + 1, gt - lt - 1);
            if (url.rfind("https://huggingface.co/", 0) == 0) return url;
        }
    }
    return {};
}

/* Resolve curl from explicit operator override (RADIANCE_CURL_BIN, must be absolute) or trusted
 * system locations first to avoid PATH / CWD hijacking (critical on Windows where bare "curl"
 * searches CWD before System32). */
std::string find_trusted_curl() {
#ifdef _WIN32
    if (const char* env = std::getenv("RADIANCE_CURL_BIN"); env && env[0]) {
        const bool is_abs =
            (std::isalpha(static_cast<unsigned char>(env[0])) && env[1] == ':' &&
             (env[2] == '\\' || env[2] == '/')) ||
            (env[0] == '\\' && env[1] == '\\');
        if (is_abs && ::access(env, X_OK) == 0) return std::string(env);
    }
    wchar_t sysdir[MAX_PATH + 1] = {};
    const UINT n = GetSystemDirectoryW(sysdir, MAX_PATH);
    if (n > 0 && n < MAX_PATH) {
        const fs::path sys_curl = fs::path(std::wstring(sysdir, n)) / L"curl.exe";
        const std::string s = sys_curl.string();
        if (::access(s.c_str(), X_OK) == 0) return s;
    }
    return {};
#else
    if (const char* env = std::getenv("RADIANCE_CURL_BIN"); env && env[0] == '/') {
        if (::access(env, X_OK) == 0) return std::string(env);
    }
    for (const char* p : { "/usr/bin/curl", "/bin/curl", "/usr/local/bin/curl" }) {
        if (::access(p, X_OK) == 0) return p;
    }
    return {};
#endif
}

/* Spawn curl via posix_spawn with mandatory hardening flags (ZERO shell, ZERO argv secrets,
 * ZERO SIGPIPE crash risk, and optional active byte-cap watchdog on download .part files). */
struct CurlResult {
    int         exit_code = -1;
    std::string body;
    std::string headers;
};

int run_curl_spawn(const std::vector<std::string>& extra_args,
                   const std::string& stdin_config,
                   bool capture_stdout,
                   size_t max_stdout_bytes,
                   const std::string& watched_file_path,
                   uint64_t watched_file_max_bytes,
                   CurlResult* out,
                   std::string* err) {
    const std::string curl_bin = find_trusted_curl();
    std::vector<std::string> args;
    args.push_back(curl_bin.empty() ? "curl" : curl_bin);
    args.push_back("--disable");
    args.push_back("--proto");
    args.push_back("=https");
    args.push_back("--proto-redir");
    args.push_back("=https");
    args.push_back("--tlsv1.2");
    args.push_back("--disallow-username-in-url");
    args.push_back("--connect-timeout");
    args.push_back("15");
    args.push_back("--fail");
    args.push_back("--location");
    if (!stdin_config.empty()) {
        args.push_back("--config");
        args.push_back("-");
    }
    for (const auto& a : extra_args) args.push_back(a);

    std::vector<char*> argv;
    argv.reserve(args.size() + 1);
    for (auto& a : args) argv.push_back(a.data());
    argv.push_back(nullptr);

    /* Use AF_UNIX socketpair + MSG_NOSIGNAL on POSIX so early curl exit never raises SIGPIPE;
     * on Windows use pipe2 (Windows has no SIGPIPE). */
    int in_sock[2]  = {-1, -1};
    int out_pipe[2] = {-1, -1};
#ifdef _WIN32
    if (!stdin_config.empty() && ::pipe2(in_sock, O_CLOEXEC) != 0) {
        if (err) *err = "curl: pipe2(stdin) failed";
        return RAD_E_IO;
    }
#else
    if (!stdin_config.empty() && ::socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, in_sock) != 0) {
        if (err) *err = "curl: socketpair(stdin) failed";
        return RAD_E_IO;
    }
#endif
    if (capture_stdout && ::pipe2(out_pipe, O_CLOEXEC) != 0) {
        if (in_sock[0] >= 0) { ::close(in_sock[0]); ::close(in_sock[1]); }
        if (err) *err = "curl: pipe2(stdout) failed";
        return RAD_E_IO;
    }

    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
    if (!stdin_config.empty()) {
        posix_spawn_file_actions_adddup2(&fa, in_sock[0], STDIN_FILENO);
        posix_spawn_file_actions_addclose(&fa, in_sock[0]);
        posix_spawn_file_actions_addclose(&fa, in_sock[1]);
    }
    if (capture_stdout) {
        posix_spawn_file_actions_adddup2(&fa, out_pipe[1], STDOUT_FILENO);
        posix_spawn_file_actions_addclose(&fa, out_pipe[0]);
        posix_spawn_file_actions_addclose(&fa, out_pipe[1]);
    }

    pid_t pid = -1;
#ifdef _WIN32
    char* const* cur_env = _environ;
#else
    char* const* cur_env = environ;
#endif
    const int sp_rc = curl_bin.empty()
                          ? ::posix_spawnp(&pid, "curl", &fa, nullptr, argv.data(), cur_env)
                          : ::posix_spawn(&pid, curl_bin.c_str(), &fa, nullptr, argv.data(), cur_env);
    posix_spawn_file_actions_destroy(&fa);

    if (in_sock[0] >= 0) ::close(in_sock[0]);
    if (out_pipe[1] >= 0) ::close(out_pipe[1]);

    if (sp_rc != 0) {
        if (in_sock[1] >= 0) ::close(in_sock[1]);
        if (out_pipe[0] >= 0) ::close(out_pipe[0]);
        if (err) *err = std::string("curl: posix_spawn failed (") + std::strerror(sp_rc) + ")";
        return RAD_E_IO;
    }

    if (in_sock[1] >= 0) {
        size_t off = 0;
        while (off < stdin_config.size()) {
#ifdef _WIN32
            const ssize_t w = ::write(in_sock[1], stdin_config.data() + off,
                                      stdin_config.size() - off);
#else
            const ssize_t w = ::send(in_sock[1], stdin_config.data() + off,
                                     stdin_config.size() - off, MSG_NOSIGNAL);
#endif
            if (w < 0) {
                if (errno == EINTR) continue;
                break;
            }
            off += (size_t)w;
        }
#ifndef _WIN32
        (void)::shutdown(in_sock[1], SHUT_WR);
#endif
        ::close(in_sock[1]);
    }

    bool exceeded_cap = false;
    bool exceeded_file_cap = false;
    if (out_pipe[0] >= 0) {
        char buf[16384];
        for (;;) {
            const ssize_t n = ::read(out_pipe[0], buf, sizeof(buf));
            if (n < 0) {
                if (errno == EINTR) continue;
                break;
            }
            if (n == 0) break;
            if (out->body.size() + (size_t)n > max_stdout_bytes) {
                exceeded_cap = true;
                break;
            }
            out->body.append(buf, (size_t)n);
        }
        ::close(out_pipe[0]);
        if (exceeded_cap) {
            (void)::kill(pid, SIGTERM);
        }
    }

    int status = 0;
    if (!watched_file_path.empty() && watched_file_max_bytes > 0) {
        for (;;) {
            const pid_t w = ::waitpid(pid, &status, WNOHANG);
            if (w == pid) break;
            if (w < 0) {
                if (errno == EINTR) continue;
                break;
            }
            struct stat wst{};
            if (::lstat(watched_file_path.c_str(), &wst) == 0 && S_ISREG(wst.st_mode) &&
                (uint64_t)wst.st_size > watched_file_max_bytes) {
                exceeded_file_cap = true;
                (void)::kill(pid, SIGTERM);
                while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
                break;
            }
            struct timespec ts{0, 200 * 1000 * 1000};
            ::nanosleep(&ts, nullptr);
        }
    } else {
        while (::waitpid(pid, &status, 0) < 0) {
            if (errno != EINTR) break;
        }
    }

    if (exceeded_cap) {
        if (err) *err = "HF API response exceeded 16 MiB safety cap";
        return RAD_E_FORMAT;
    }
    if (exceeded_file_cap) {
        if (err) *err = "HF download exceeded expected byte cap (" +
                        std::to_string(watched_file_max_bytes) + " B); aborted";
        return RAD_E_FORMAT;
    }
    out->exit_code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
    return RAD_OK;
}

bool is_curl_transport_error(int curl_rc) {
    /* Only trigger offline fallback on DNS/connect/timeout/TLS/recv network errors, never 401/403/404. */
    switch (curl_rc) {
        case -1:
        case 6:   /* CURLE_COULDNT_RESOLVE_HOST */
        case 7:   /* CURLE_COULDNT_CONNECT */
        case 28:  /* CURLE_OPERATION_TIMEDOUT */
        case 35:  /* CURLE_SSL_CONNECT_ERROR */
        case 52:  /* CURLE_GOT_NOTHING */
        case 56:  /* CURLE_RECV_ERROR */
            return true;
        default:
            return false;
    }
}

int hf_api_get_json(const std::string& url, const std::string& auth_cfg,
                    std::string* body_out, std::string* next_url_out,
                    int* curl_exit_out, std::string* err) {
    if (next_url_out) next_url_out->clear();
    if (curl_exit_out) *curl_exit_out = -1;
    if (!is_hf_origin_url(url)) {
        if (err) *err = "refusing non-HuggingFace API URL: " + url;
        return RAD_E_INVAL;
    }

    std::error_code tec;
    fs::path tmp_dir = fs::temp_directory_path(tec);
    if (tec || tmp_dir.empty()) tmp_dir = "/tmp";
    std::string tmpl = (tmp_dir / "rad_hf_hdr_XXXXXX").string();
    std::vector<char> tmpl_buf(tmpl.begin(), tmpl.end());
    tmpl_buf.push_back('\0');
    const int hfd = ::mkstemp(tmpl_buf.data());
    if (hfd < 0) {
        if (err) *err = "failed to create temp header file (" + std::string(std::strerror(errno)) + ")";
        return RAD_E_IO;
    }
    (void)::fchmod(hfd, 0600);
    ::close(hfd);
    const std::string hdr_file(tmpl_buf.data());

    std::vector<std::string> extra = {
        "-sS", "--max-time", "120", "-D", hdr_file, "--", url
    };
    CurlResult cr{};
    const int rc = run_curl_spawn(extra, is_hf_origin_url(url) ? auth_cfg : std::string(),
                                  /*capture_stdout=*/true, kMaxJsonBytes, "", 0, &cr, err);
    if (next_url_out) {
        std::string htxt;
        if (read_file_bounded(hdr_file, 1u << 20, &htxt)) {
            *next_url_out = parse_next_link_header(htxt);
        }
    }
    ::unlink(hdr_file.c_str());
    if (rc != RAD_OK) return rc;
    if (curl_exit_out) *curl_exit_out = cr.exit_code;
    if (cr.exit_code != 0) {
        if (err) *err = "HF API request failed (curl exit " + std::to_string(cr.exit_code) + "): " + url;
        return RAD_E_IO;
    }
    *body_out = std::move(cr.body);
    return RAD_OK;
}

int write_text_file_atomic(const std::string& path, const std::string& text, mode_t mode,
                           std::string* err) {
    const std::string tmp = path + ".tmp." + random_hex16();
    const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, mode);
    if (fd < 0) {
        if (err) *err = tmp + ": open failed (" + std::strerror(errno) + ")";
        return RAD_E_IO;
    }
    int rc = omni_pwrite_exact(fd, text.data(), text.size(), 0, tmp, err);
    if (rc == RAD_OK) rc = omni_fsync_fd(fd, tmp, err);
    ::close(fd);
    if (rc != RAD_OK) {
        ::unlink(tmp.c_str());
        return rc;
    }
#ifdef _WIN32
    if (rad_win_rename(tmp.c_str(), path.c_str()) != 0) {
#else
    if (::rename(tmp.c_str(), path.c_str()) != 0) {
#endif
        ::unlink(tmp.c_str());
        if (err) *err = path + ": rename failed (" + std::strerror(errno) + ")";
        return RAD_E_IO;
    }
    return omni_fsync_parent_dir(path, err);
}

bool read_verified_sidecar(const std::string& omni_path, std::string* sha_out) {
    struct stat st{};
    if (::stat(omni_path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) return false;
    const std::string sc_path = omni_path + ".sha256.json";
    std::string txt;
    if (!read_file_bounded(sc_path, 64u << 10, &txt)) return false;
    try {
        const Json j = Json::parse(txt);
        if (!j.is_object()) return false;
        const std::string base = fs::path(omni_path).filename().string();
        if (!j.contains("filename") || !j["filename"].is_string() || j["filename"].get<std::string>() != base)
            return false;
        if (!j.contains("size_bytes") || !j["size_bytes"].is_number_integer() ||
            j["size_bytes"].get<int64_t>() != (int64_t)st.st_size)
            return false;
        if (!j.contains("mtime_ns") || !j["mtime_ns"].is_number_integer()) return false;
        const __int128 st_mtime_ns =
            (__int128)st.st_mtim.tv_sec * (__int128)1000000000 + (__int128)st.st_mtim.tv_nsec;
        const __int128 sc_mtime_ns = (__int128)j["mtime_ns"].get<int64_t>();
        if (sc_mtime_ns != st_mtime_ns &&
            !(st.st_mtim.tv_nsec == 0 && (sc_mtime_ns / 1000000000) == (__int128)st.st_mtim.tv_sec))
            return false;
        if (!j.contains("sha256") || !j["sha256"].is_string()) return false;
        const std::string sha = to_lower_ascii(j["sha256"].get<std::string>());
        if (!is_hex_n(sha, 64)) return false;
        *sha_out = sha;
        return true;
    } catch (...) {
        return false;
    }
}

int write_sidecar_sha256(const std::string& omni_path, const std::string& sha_hex, std::string* err) {
    struct stat st{};
    if (::stat(omni_path.c_str(), &st) != 0) {
        if (err) *err = omni_path + ": stat failed for sidecar";
        return RAD_E_IO;
    }
    const int64_t mtime_ns = (int64_t)st.st_mtim.tv_sec * 1000000000LL + (int64_t)st.st_mtim.tv_nsec;
    Json j = Json::object();
    j["filename"]   = fs::path(omni_path).filename().string();
    j["size_bytes"] = (int64_t)st.st_size;
    j["mtime_ns"]   = mtime_ns;
    j["sha256"]     = to_lower_ascii(sha_hex);
    return write_text_file_atomic(omni_path + ".sha256.json", j.dump(2) + "\n", 0644, err);
}

int compute_sha256_file(const std::string& path, std::string* sha_out, std::string* err) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
    if (fd < 0) {
        if (err) *err = path + ": cannot open for SHA-256 (" + std::strerror(errno) + ")";
        return RAD_E_IO;
    }
    Sha256 sha;
    std::vector<uint8_t> buf(4u << 20);
    for (;;) {
        const ssize_t n = ::read(fd, buf.data(), buf.size());
        if (n < 0) {
            if (errno == EINTR) continue;
            ::close(fd);
            if (err) *err = path + ": read failed (" + std::strerror(errno) + ")";
            return RAD_E_IO;
        }
        if (n == 0) break;
        sha.update(buf.data(), (size_t)n);
    }
    ::close(fd);
    const auto d = sha.finish();
    *sha_out = sha256_to_hex(d.data());
    return RAD_OK;
}

int validate_omni_compat(const std::string& path, std::string* err) {
    OmniFile of;
    RAD_TRY(of.open(path, /*verify_all_sections=*/false, err));
    if (of.header().format_major != OMNI_FORMAT_MAJOR_V1) {
        if (err) *err = path + ": incompatible .omni container_abi " + std::to_string(of.header().format_major);
        return RAD_E_UNSUPPORTED;
    }
    const Json& man = of.manifest();
    if (man.is_object()) {
        if (man.contains("container_abi") && man["container_abi"].is_number_integer() &&
            man["container_abi"].get<int64_t>() != (int64_t)OMNI_FORMAT_MAJOR_V1) {
            if (err) *err = path + ": MANIFEST requires incompatible container_abi";
            return RAD_E_UNSUPPORTED;
        }
        if (man.contains("min_engine_semver") && man["min_engine_semver"].is_string()) {
            const std::string req = man["min_engine_semver"].get<std::string>();
            bool ok = false;
            if (omni_compare_semver(RAD_OMNI_ENGINE_SEMVER, req, &ok) < 0 || !ok) {
                if (err) {
                    *err = path + ": requires Radiance Omni >= v" + req +
                           " (this engine is v" + std::string(RAD_OMNI_ENGINE_SEMVER) + ")";
                }
                return RAD_E_UNSUPPORTED;
            }
        }
    }
    return RAD_OK;
}

std::string index_file_path(const std::string& cache_dir, const std::string& repo,
                            const std::string& revision) {
    const size_t sl = repo.find('/');
    const std::string owner = (sl == std::string::npos) ? repo : repo.substr(0, sl);
    const std::string name  = (sl == std::string::npos) ? ""   : repo.substr(sl + 1);
    /* Injective key: append 16-hex SHA256(repo + '\0' + revision) so '/' vs '_' never collides. */
    std::string key_input = repo;
    key_input.push_back('\0');
    key_input += revision;
    const std::string hash16 = sha256_string_hex(key_input).substr(0, 16);
    return cache_dir + "/.hf_index/" + sanitize_index_key(owner) + "__" +
           sanitize_index_key(name) + "__" + sanitize_index_key(revision) + "__" + hash16 + ".json";
}

bool path_is_inside_dir(const std::string& candidate, const std::string& base_dir) {
    std::error_code ec1, ec2;
    const fs::path c_base = fs::weakly_canonical(base_dir, ec1);
    const fs::path c_cand = fs::weakly_canonical(candidate, ec2);
    if (ec1 || ec2) return false;
    std::string b = c_base.string();
    std::string p = c_cand.string();
    if (!b.empty() && b.back() != '/') b.push_back('/');
    return p.size() > b.size() && p.rfind(b, 0) == 0;
}

bool try_offline_index_fallback(const std::string& cache_dir, const std::string& repo,
                                const std::string& revision, const std::string& tag,
                                std::string* resolved_path, std::string* err) {
    const std::string idx_path = index_file_path(cache_dir, repo, revision);
    std::string txt;
    if (!read_file_bounded(idx_path, 4u << 20, &txt)) return false;
    try {
        const Json root = Json::parse(txt);
        if (!root.is_object() || !root.contains("tags") || !root["tags"].is_object()) return false;
        /* Verify index repo/revision match request to prevent any cross-revision confusion. */
        if (!root.contains("repo") || !root["repo"].is_string() ||
            root["repo"].get<std::string>() != repo)
            return false;
        if (!root.contains("revision") || !root["revision"].is_string() ||
            root["revision"].get<std::string>() != revision)
            return false;
        const std::string tag_key = to_lower_ascii(tag);
        if (!root["tags"].contains(tag_key) || !root["tags"][tag_key].is_object()) return false;
        const Json& rec = root["tags"][tag_key];
        if (!rec.contains("lfs_oid") || !rec["lfs_oid"].is_string() ||
            !rec.contains("local_path") || !rec["local_path"].is_string())
            return false;
        const std::string expected_oid = to_lower_ascii(rec["lfs_oid"].get<std::string>());
        const std::string local_path   = rec["local_path"].get<std::string>();
        if (!is_hex_n(expected_oid, 64)) return false;
        if (!path_is_inside_dir(local_path, cache_dir)) return false;

        struct stat lst{};
        if (::lstat(local_path.c_str(), &lst) != 0 || !S_ISREG(lst.st_mode)) return false;

        /* Always re-hash the content on offline fallback — never trust mtime/size sidecar alone. */
        std::string actual_sha;
        if (compute_sha256_file(local_path, &actual_sha, err) != RAD_OK) return false;
        if (actual_sha != expected_oid) return false;
        if (validate_omni_compat(local_path, err) != RAD_OK) return false;

        *resolved_path = local_path;
        return true;
    } catch (...) {
        return false;
    }
}

void update_hf_index(const std::string& cache_dir, const std::string& repo,
                     const std::string& revision, const std::string& tag,
                     const std::string& resolved_commit, const std::string& filename,
                     const std::string& lfs_oid, uint64_t size_bytes,
                     const std::string& local_path) {
    std::error_code ec;
    fs::create_directories(cache_dir + "/.hf_index", ec);
    fs::create_directories(cache_dir + "/.locks", ec);

    const std::string ilock_path = cache_dir + "/.locks/index.lock";
    const int ilock_fd = ::open(ilock_path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (ilock_fd >= 0) {
        while (::flock(ilock_fd, LOCK_EX) != 0 && errno == EINTR) {}
    }

    const std::string idx_path = index_file_path(cache_dir, repo, revision);
    Json root = Json::object();
    {
        std::string txt;
        if (read_file_bounded(idx_path, 4u << 20, &txt)) {
            try {
                Json parsed = Json::parse(txt);
                if (parsed.is_object()) root = std::move(parsed);
            } catch (...) {}
        }
    }
    if (!root.contains("tags") || !root["tags"].is_object()) root["tags"] = Json::object();
    root["repo"]            = repo;
    root["revision"]        = revision;
    root["resolved_commit"] = resolved_commit;

    Json rec = Json::object();
    rec["resolved_commit"] = resolved_commit;
    rec["filename"]        = filename;
    rec["lfs_oid"]         = to_lower_ascii(lfs_oid);
    rec["size_bytes"]      = (int64_t)size_bytes;
    rec["local_path"]      = local_path;
    root["tags"][to_lower_ascii(tag)] = std::move(rec);

    std::string ignored;
    if (write_text_file_atomic(idx_path, root.dump(2) + "\n", 0644, &ignored) != RAD_OK) {
        RAD_WARN("hf: could not update offline index %s: %s", idx_path.c_str(), ignored.c_str());
    }
    if (ilock_fd >= 0) {
        (void)::flock(ilock_fd, LOCK_UN);
        ::close(ilock_fd);
    }
}

void probe_local_hardware(const Config& c, double* per_gpu_vram_gib, int* gpu_count, double* ram_gib) {
    *per_gpu_vram_gib = 0.0;
    *gpu_count = 0;
    *ram_gib = 0.0;

    /* Read system RAM. */
#ifdef _WIN32
    {
        rad::win::WinMemInfo mi{};
        if (rad::win::query_mem_info(&mi) && mi.total_phys > 0)
            *ram_gib = (double)mi.total_phys / (1024.0 * 1024.0 * 1024.0);
    }
#else
    if (std::ifstream mf("/proc/meminfo"); mf.is_open()) {
        std::string line;
        while (std::getline(mf, line)) {
            if (line.rfind("MemTotal:", 0) == 0) {
                unsigned long long kb = 0;
                if (std::sscanf(line.c_str(), "MemTotal: %llu kB", &kb) == 1) {
                    *ram_gib = (double)kb / (1024.0 * 1024.0);
                }
                break;
            }
        }
    }
#endif

    const int n = rad_dev_count();
    std::vector<double> discrete_vram;
    std::vector<double> unified_vram;
    for (int i = 0; i < n; ++i) {
        RadDeviceProps p{};
        if (rad_dev_props(i, &p) != RAD_OK) continue;
        if (p.is_host_backend != 0 || p.vram_bytes == 0) continue;
        const double gib = (double)p.vram_bytes / (1024.0 * 1024.0 * 1024.0);
        if (p.unified == 0) discrete_vram.push_back(gib);
        else unified_vram.push_back(gib);
    }
    /* Prefer discrete GPUs over iGPUs/unified devices when >= 1 discrete GPU exists. */
    std::vector<double>& cands = !discrete_vram.empty() ? discrete_vram : unified_vram;
    if (!cands.empty()) {
        std::sort(cands.begin(), cands.end(), std::greater<double>());
        const int eff_tp = std::max(c.tp, 1);
        const int eff_gpus = std::min<int>((int)cands.size(), eff_tp);
        *gpu_count = eff_gpus;
        *per_gpu_vram_gib = cands[(size_t)(eff_gpus - 1)];
    }

    /* Honor explicit --gpu-memory-mib cap/emulation (e.g. 16 GB emulation on 32 GB card). */
    if (c.gpu_memory_mib > 0) {
        const double cap_gib = (double)c.gpu_memory_mib / 1024.0;
        if (*per_gpu_vram_gib <= 0.0 || cap_gib < *per_gpu_vram_gib) {
            *per_gpu_vram_gib = cap_gib;
        }
    }
}

#endif  /* RAD_OMNI_ONLY */

/* Nearest existing ancestor is writable and traversable by the effective user. Used to detect
 * unwritable $HOME values such as HOME=/ in non-root containers before hfget.sh fails with EACCES. */
bool path_creatable_or_writable(const fs::path& p) {
    std::error_code ec;
    fs::path cur = p;
    while (!cur.empty()) {
        if (fs::exists(cur, ec))
            return ::access(cur.string().c_str(), W_OK | X_OK) == 0;
        const fs::path parent = cur.parent_path();
        if (parent == cur) break;
        cur = parent;
    }
    return false;
}

std::string strip_trailing_slashes(const char* p) {
    std::string b(p);
#ifdef _WIN32
    while (b.size() > 1 && (b.back() == '/' || b.back() == '\\')) {
        if (b.size() == 3 && b[1] == ':') break;
        b.pop_back();
    }
#else
    while (b.size() > 1 && b.back() == '/') b.pop_back();
#endif
    return b;
}

/* Verify a UID-scoped fallback directory under `base` (e.g. /tmp/radiance-<euid>/hf):
 * `base` must be an existing directory owned by geteuid() or a root-owned sticky directory (like
 * /tmp), and any pre-existing directory below `base` must be a non-symlink directory owned by
 * geteuid() with no group/world write bits. */
bool safe_tmp_fallback_dir(const fs::path& base, const fs::path& target) {
    const uid_t me = ::geteuid();
    struct stat bst{};
    if (::stat(base.string().c_str(), &bst) != 0 || !S_ISDIR(bst.st_mode)) return false;
    const bool base_trusted = (bst.st_uid == me) ||
                              (bst.st_uid == 0 && (bst.st_mode & S_ISVTX) != 0);
    if (!base_trusted) return false;
    fs::path cur = target;
    bool checked_writable = false;
    while (!cur.empty() && cur != base) {
        struct stat st{};
        if (::lstat(cur.string().c_str(), &st) == 0) {
            if (!S_ISDIR(st.st_mode) || st.st_uid != me ||
                (st.st_mode & (S_IWGRP | S_IWOTH)) != 0)
                return false;
            if (!checked_writable) {
                if (::access(cur.string().c_str(), W_OK | X_OK) != 0) return false;
                checked_writable = true;
            }
        } else if (errno != ENOENT) {
            return false;
        }
        const fs::path parent = cur.parent_path();
        if (parent == cur) break;
        cur = parent;
    }
    return checked_writable || ::access(base.string().c_str(), W_OK | X_OK) == 0;
}

/* Create a private 0700 directory (if absent) and verify with lstat() that it is a non-symlink
 * directory owned by geteuid() with no group/world write bits. Used before invoking hfget.sh so
 * standard umask 0002 cannot leave 0775 directories that safe_tmp_fallback_dir() would later
 * reject, and so a pre-planted symlink in /tmp is caught before mkdir -p runs. */
bool ensure_private_dir(const std::string& p) {
    if (::mkdir(p.c_str(), 0700) != 0 && errno != EEXIST) return false;
    struct stat st{};
    if (::lstat(p.c_str(), &st) != 0 || !S_ISDIR(st.st_mode) ||
        st.st_uid != ::geteuid() || (st.st_mode & (S_IWGRP | S_IWOTH)) != 0)
        return false;
    return ::access(p.c_str(), W_OK | X_OK) == 0;
}

std::string join_subpath(const char* base, const char* sub) {
    const std::string b = strip_trailing_slashes(base);
    if (b == "/") return std::string(sub);
    return b + sub;
}

/* When `root` is the UID-scoped /tmp fallback, create both /radiance-<euid> and /radiance-<euid>/hf
 * with mode 0700 and lstat-verify them before handing `dest` to hfget.sh. */
bool prepare_download_root(const std::string& root) {
    const char* tmp = std::getenv("TMPDIR");
#ifdef _WIN32
    if (!tmp || !*tmp) tmp = std::getenv("TEMP");
    if (!tmp || !*tmp) tmp = std::getenv("TMP");
#endif
    const std::string norm_base = strip_trailing_slashes((tmp && *tmp) ? tmp : "/tmp");
    const std::string uid_root = join_subpath(
        norm_base.c_str(), ("/radiance-" + std::to_string((unsigned long)::geteuid())).c_str());
    const std::string hf_root = uid_root + "/hf";
    if (root != hf_root) return true;
    return safe_tmp_fallback_dir(fs::path(norm_base).lexically_normal(),
                                 fs::path(hf_root).lexically_normal()) &&
           ensure_private_dir(uid_root) &&
           ensure_private_dir(hf_root);
}

}  /* namespace */

bool hf_repo_id(const std::string& s) {
    std::error_code ec;
    if (s.empty() || fs::exists(s, ec)) return false;
    const size_t slash = s.find('/');
    if (slash == std::string::npos || s.find('/', slash + 1) != std::string::npos) return false;
    const std::string owner = s.substr(0, slash), name = s.substr(slash + 1);
    if (!repo_part(owner) || !repo_part(name)) return false;
    for (const char* suf : { ".rad", ".safetensors", ".gguf", ".json" })
        if (name.ends_with(suf)) return false;
    return true;
}

std::string hf_default_download_dir() {
    if (const char* x = std::getenv("XDG_CACHE_HOME"); x && *x)
        return join_subpath(x, "/radiance/hf");
    if (const char* h = std::getenv("HOME"); h && *h) {
        const std::string dir = join_subpath(h, "/.cache/radiance/hf");
        if (path_creatable_or_writable(dir)) return dir;
        const char* tmp = std::getenv("TMPDIR");
        const std::string norm_base = strip_trailing_slashes((tmp && *tmp) ? tmp : "/tmp");
        const std::string sub = "/radiance-" + std::to_string((unsigned long)::geteuid()) + "/hf";
        const std::string fallback = join_subpath(norm_base.c_str(), sub.c_str());
        if (safe_tmp_fallback_dir(fs::path(norm_base).lexically_normal(),
                                  fs::path(fallback).lexically_normal()))
            return fallback;
        return dir;
    }
    return std::string();
}

std::string hf_served_path(const std::string& dir, std::string* why) {
    std::vector<std::string> rad;
    int64_t other_fmt = 0;
    std::error_code ec;
    for (const fs::directory_entry& e : fs::directory_iterator(dir, ec)) {
        std::error_code fe;
        if (!e.is_regular_file(fe)) continue;
        const std::string name = e.path().filename().string();
        if (name.ends_with(".rad")) rad.push_back(name);
        /* A repo fetched with hfget holds its source weights beside anything the operator or a
         * conversion added later; a container sitting among them is not self-appointing. */
        else if (name.ends_with(".safetensors") || name.ends_with(".gguf")) ++other_fmt;
    }
    if (ec) {
        *why = dir + ": " + ec.message();
        return std::string();
    }
    if (rad.empty()) return dir;
    if (rad.size() == 1) {
        if (other_fmt > 0) {
            *why = dir + " holds the container " + rad[0] + " beside safetensors or gguf weights; " +
                   "pass the one to serve as --model " + dir + "/<file>";
            return std::string();
        }
        return dir + "/" + rad[0];
    }
    std::string names;
    for (size_t i = 0; i < rad.size(); ++i) names += (i ? ", " : "") + rad[i];
    *why = dir + " holds " + std::to_string(rad.size()) + " containers (" + names +
           "); pass the one to serve as --model " + dir + "/<file>";
    return std::string();
}

#ifdef RAD_OMNI_ONLY

bool omni_hf_is_known_local_extension(const std::string& s) {
    const std::string low = to_lower_ascii(s);
    for (const char* ext : { ".yaml", ".yml", ".json", ".rad", ".gguf", ".safetensors", ".bin", ".omni" }) {
        if (low.ends_with(ext)) return true;
    }
    return false;
}

bool omni_hf_valid_revision(const std::string& rev) {
    if (rev.empty() || rev.size() > 128) return false;
    if (rev.front() == '.' || rev.front() == '-' || rev.front() == '/' || rev.back() == '/')
        return false;
    if (rev.find("//") != std::string::npos) return false;
    for (unsigned char ch : rev) {
        const bool ok = std::isalnum(ch) || ch == '.' || ch == '_' || ch == '/' || ch == '-';
        if (!ok) return false;
    }
    /* Reject any `..` or `.` path segment. */
    size_t pos = 0;
    while (pos <= rev.size()) {
        size_t sl = rev.find('/', pos);
        if (sl == std::string::npos) sl = rev.size();
        const std::string seg = rev.substr(pos, sl - pos);
        if (seg.empty() || seg == "." || seg == ".." || seg.front() == '.') return false;
        if (sl == rev.size()) break;
        pos = sl + 1;
    }
    return true;
}

bool omni_hf_valid_hf_token(const std::string& token) {
    if (token.empty() || token.size() > 4096) return false;
    for (unsigned char ch : token) {
        if (ch < 0x21 || ch > 0x7E) return false;
    }
    return true;
}

std::string omni_hf_format_curl_auth_config(const std::string& token) {
    if (!omni_hf_valid_hf_token(token)) return {};
    std::string escaped;
    escaped.reserve(token.size() + 8);
    for (char ch : token) {
        if (ch == '\\' || ch == '"') escaped.push_back('\\');
        escaped.push_back(ch);
    }
    return "header = \"Authorization: Bearer " + escaped + "\"\n";
}

std::string omni_hf_models_cache_dir(const std::string& override_dir) {
    if (!override_dir.empty()) return override_dir;
    if (const char* m = std::getenv("RADIANCE_MODELS_DIR"); m && *m) return std::string(m);
    if (const char* x = std::getenv("XDG_CACHE_HOME"); x && *x)
        return std::string(x) + "/radiance/models";
    if (const char* h = std::getenv("HOME"); h && *h)
        return std::string(h) + "/.cache/radiance/models";
    return std::string();
}

bool omni_hf_parse_spec(const std::string& s, OmniHfSpec* out) {
    if (out) *out = OmniHfSpec{};
    if (s.empty() || s.find('\0') != std::string::npos) return false;

    /* 1. Strict local-path precedence (fail-closed via lstat): ANY existing file/dir/dangling
     *    symlink OR non-ENOENT stat error ALWAYS wins locally and never leaks to HF. */
    struct stat lst{};
    if (::lstat(s.c_str(), &lst) == 0 || errno != ENOENT) return false;

    /* Explicit local path prefixes never go to Hugging Face. */
    if (s.front() == '/' || s.rfind("./", 0) == 0 || s.rfind("../", 0) == 0 || s.rfind("~/", 0) == 0)
        return false;

    /* 2. Hardware-matched "auto". */
    const std::string low = to_lower_ascii(s);
    if (low == "auto") {
        if (out) out->kind = OmniHfSpec::Kind::AutoHardware;
        return true;
    }

    const size_t colon = s.find(':');
    const size_t slash = s.find('/');

    /* 3. Untagged path ending with a known local extension -> never send to HF. */
    if (colon == std::string::npos) {
        if (omni_hf_is_known_local_extension(s)) return false;
        /* Check catalog short alias without :variant (must not contain '/'). */
        if (slash == std::string::npos) {
            const auto cat = load_active_catalog();
            if (const CatalogModel* cm = find_catalog_model(cat, s)) {
                if (out) {
                    out->kind  = OmniHfSpec::Kind::CatalogAlias;
                    out->alias = cm->id;
                }
                return true;
            }
        }
        return false;
    }

    /* Has ':': ensure single colon. */
    if (s.find(':', colon + 1) != std::string::npos) return false;
    const std::string lhs = s.substr(0, colon);
    const std::string rhs = s.substr(colon + 1);
    if (!is_safe_tag(rhs)) return false;

    /* 4. Catalog short alias with :variant (e.g. qwen3.8-27b:16gb). */
    if (lhs.find('/') == std::string::npos) {
        const auto cat = load_active_catalog();
        if (const CatalogModel* cm = find_catalog_model(cat, lhs)) {
            if (out) {
                out->kind  = OmniHfSpec::Kind::CatalogAlias;
                out->alias = cm->id;
                out->tag   = rhs;
            }
            return true;
        }
        return false;
    }

    /* 5. Direct HF owner/repo:tag (e.g. rkcth/Qwen3.8-27B-Radiance-Omni:16gb). */
    const size_t sl = lhs.find('/');
    if (lhs.find('/', sl + 1) != std::string::npos) return false;
    const std::string owner = lhs.substr(0, sl);
    const std::string repo  = lhs.substr(sl + 1);
    if (!repo_part(owner) || !repo_part(repo)) return false;
    if (omni_hf_is_known_local_extension(repo)) return false;

    if (out) {
        out->kind = OmniHfSpec::Kind::RepoTag;
        out->repo = owner + "/" + repo;
        out->tag  = rhs;
    }
    return true;
}

int omni_hf_select_tree_entry(const std::vector<OmniHfTreeEntry>& entries,
                              const std::string& tag,
                              OmniHfTreeEntry* out,
                              std::string* err) {
    if (!out) return RAD_E_INVAL;
    if (!is_safe_tag(tag)) {
        if (err) *err = "invalid HF :tag '" + tag + "'";
        return RAD_E_INVAL;
    }

    const std::string tag_low = to_lower_ascii(tag);
    std::vector<OmniHfTreeEntry> valid_omni;
    for (const auto& e : entries) {
        if (!is_safe_tree_filename(e.path)) continue;
        const std::string low = to_lower_ascii(e.path);
        if (!low.ends_with(".omni")) continue;
        if (!is_hex_n(e.lfs_oid, 64)) continue; /* mandatory 64-hex LFS OID (fail closed) */
        if (e.size == 0 || e.size > kMaxDownloadBytes) continue;
        valid_omni.push_back(e);
    }

    if (valid_omni.empty()) {
        if (err) *err = "no verified LFS .omni files (with 64-hex lfs.oid) found in repository tree";
        return RAD_E_NOTFOUND;
    }

    /* 1. Exact filename match (case-insensitive). */
    for (const auto& e : valid_omni) {
        if (to_lower_ascii(e.path) == tag_low) {
            *out = e;
            return RAD_OK;
        }
    }

    /* Helper: split stem on [-_.] delimiters and test exact token or contiguous token sequence. */
    auto split_tokens = [](const std::string& stem) {
        std::vector<std::string> toks;
        std::string cur;
        for (char c : stem) {
            if (c == '-' || c == '_' || c == '.') {
                if (!cur.empty()) { toks.push_back(cur); cur.clear(); }
            } else {
                cur.push_back((char)std::tolower((unsigned char)c));
            }
        }
        if (!cur.empty()) toks.push_back(cur);
        return toks;
    };

    const std::vector<std::string> tag_toks = split_tokens(tag_low);
    std::vector<OmniHfTreeEntry> token_matches;
    for (const auto& e : valid_omni) {
        const std::string stem = e.path.substr(0, e.path.size() - 5);
        const std::vector<std::string> stoks = split_tokens(stem);
        if (tag_toks.empty() || tag_toks.size() > stoks.size()) continue;
        bool matched = false;
        for (size_t i = 0; i + tag_toks.size() <= stoks.size(); ++i) {
            bool eq = true;
            for (size_t j = 0; j < tag_toks.size(); ++j) {
                if (stoks[i + j] != tag_toks[j]) { eq = false; break; }
            }
            if (eq) { matched = true; break; }
        }
        if (matched) token_matches.push_back(e);
    }

    if (token_matches.empty()) {
        std::string avail;
        for (size_t i = 0; i < valid_omni.size(); ++i)
            avail += (i ? ", " : "") + valid_omni[i].path;
        if (err) *err = "no .omni file matches tag ':" + tag + "' (available: " + avail + ")";
        return RAD_E_NOTFOUND;
    }
    if (token_matches.size() == 1) {
        *out = token_matches[0];
        return RAD_OK;
    }

    /* Multiple matches: check if they all share an identical base stem before `-v<N>.omni`. */
    auto split_ver_stem = [](const std::string& fname, std::string* base_out, uint64_t* ver_out) -> bool {
        const std::string low = to_lower_ascii(fname);
        if (!low.ends_with(".omni")) return false;
        const std::string no_ext = low.substr(0, low.size() - 5);
        const size_t vpos = no_ext.rfind("-v");
        if (vpos == std::string::npos || vpos + 2 >= no_ext.size()) return false;
        const char* first = no_ext.data() + vpos + 2;
        const char* last  = no_ext.data() + no_ext.size();
        uint64_t v = 0;
        const auto res = std::from_chars(first, last, v);
        if (res.ec != std::errc{} || res.ptr != last) return false;
        *base_out = no_ext.substr(0, vpos);
        *ver_out  = v;
        return !base_out->empty();
    };

    std::string common_base;
    bool all_same_base = true;
    size_t best_idx = 0;
    uint64_t best_ver = 0;
    for (size_t i = 0; i < token_matches.size(); ++i) {
        std::string b;
        uint64_t v = 0;
        if (!split_ver_stem(token_matches[i].path, &b, &v)) {
            all_same_base = false;
            break;
        }
        if (i == 0) {
            common_base = b;
            best_ver = v;
            best_idx = 0;
        } else if (b != common_base) {
            all_same_base = false;
            break;
        } else if (v > best_ver) {
            best_ver = v;
            best_idx = i;
        }
    }

    if (all_same_base) {
        *out = token_matches[best_idx];
        return RAD_OK;
    }

    std::string cands;
    for (size_t i = 0; i < token_matches.size(); ++i)
        cands += (i ? ", " : "") + token_matches[i].path;
    if (err) {
        *err = "ambiguous tag ':" + tag + "' matches multiple distinct .omni variants (" +
               cands + "); pass a more specific tag or exact filename";
    }
    return RAD_E_INVAL;
}

void omni_hf_select_auto_model(double per_gpu_vram_gib, int gpu_count, double ram_gib,
                               std::string* model_id_out, std::string* variant_out) {
    if (gpu_count >= 2 && per_gpu_vram_gib >= 28.0) {
        *model_id_out = "nemochonk";
        *variant_out  = "iq8r";
        return;
    }
    if (per_gpu_vram_gib >= 30.0) {
        *model_id_out = "muse";
        *variant_out  = "32gb";
        return;
    }
    if (per_gpu_vram_gib >= 14.0) {
        *model_id_out = "qwen3.8-27b";
        *variant_out  = "16gb";
        return;
    }
    (void)ram_gib;
    *model_id_out = "qwen3.8-27b";
    *variant_out  = "16gb";
}

int omni_hf_resolve_and_pull(const std::string& spec_str,
                             const std::string& download_dir,
                             const std::string& revision,
                             double per_gpu_vram_gib,
                             int gpu_count,
                             double ram_gib,
                             std::string* resolved_local_path,
                             std::string* err) {
    if (!resolved_local_path) return RAD_E_INVAL;
    auto fail = [&](int code, const std::string& why) {
        if (err) *err = why;
        return code;
    };

    OmniHfSpec spec{};
    if (!omni_hf_parse_spec(spec_str, &spec))
        return fail(RAD_E_INVAL, "not a direct Omni HF specifier: " + spec_str);

    const std::string rev = revision.empty() ? "main" : revision;
    if (!omni_hf_valid_revision(rev))
        return fail(RAD_E_INVAL, "unsafe --revision '" + rev + "'");

    const std::string cache_dir = omni_hf_models_cache_dir(download_dir);
    if (cache_dir.empty()) {
        return fail(RAD_E_INVAL, "no cache directory available (set --download-dir, RADIANCE_MODELS_DIR, "
                                 "XDG_CACHE_HOME, or HOME)");
    }

    std::string auth_cfg;
    if (const char* tok = std::getenv("HF_TOKEN"); tok && *tok) {
        auth_cfg = omni_hf_format_curl_auth_config(tok);
        if (auth_cfg.empty()) {
            return fail(RAD_E_INVAL, "HF_TOKEN contains unsafe control or whitespace characters");
        }
    }

    std::string hf_repo;
    std::string tag_key;
    std::string filename;
    std::string expected_sha256;
    uint64_t    expected_size = 0;
    std::string resolved_commit;
    std::string download_url;
    bool        resolve_via_hf_api = (spec.kind == OmniHfSpec::Kind::RepoTag);

    if (spec.kind == OmniHfSpec::Kind::AutoHardware || spec.kind == OmniHfSpec::Kind::CatalogAlias) {
        const auto cat = load_active_catalog();
        std::string model_id = spec.alias;
        std::string var_key  = spec.tag;
        if (spec.kind == OmniHfSpec::Kind::AutoHardware) {
            omni_hf_select_auto_model(per_gpu_vram_gib, gpu_count, ram_gib, &model_id, &var_key);
        }
        const CatalogModel* cm = find_catalog_model(cat, model_id);
        if (!cm) return fail(RAD_E_NOTFOUND, "unknown catalog model alias '" + model_id + "'");

        if (var_key.empty()) {
            if (cm->id == "qwen3.8-27b") {
                var_key = (per_gpu_vram_gib >= 30.0) ? "32gb" : "16gb";
            } else if (cm->id == "qwen4") {
                var_key = (per_gpu_vram_gib >= 30.0) ? "bf16ple" : "fp8ple";
            } else {
                var_key = cm->default_variant;
            }
        }
        const CatalogVariant* cv = nullptr;
        for (const auto& v : cm->variants) {
            if (to_lower_ascii(v.variant_key) == to_lower_ascii(var_key)) { cv = &v; break; }
        }
        if (!cv && !cm->variants.empty() && var_key == "auto") cv = &cm->variants[0];
        if (!cv) {
            std::string valid;
            for (size_t i = 0; i < cm->variants.size(); ++i)
                valid += (i ? ", " : "") + cm->variants[i].variant_key;
            return fail(RAD_E_INVAL, "unknown variant '" + var_key + "' for '" + cm->id +
                                     "' (valid: " + valid + ")");
        }
        if (!cv->available_on_hf) {
            return fail(RAD_E_NOTFOUND, cm->id + " (" + cv->filename +
                                        ") is not yet published on Hugging Face; pass a local .omni file path");
        }
        if (cv->container_abi != OMNI_FORMAT_MAJOR_V1) {
            return fail(RAD_E_UNSUPPORTED, "catalog variant requires unsupported container_abi");
        }
        if (!cv->min_engine_semver.empty()) {
            bool ok = false;
            if (omni_compare_semver(RAD_OMNI_ENGINE_SEMVER, cv->min_engine_semver, &ok) < 0 || !ok) {
                return fail(RAD_E_UNSUPPORTED, cm->id + " requires engine >= v" + cv->min_engine_semver);
            }
        }
        hf_repo = cv->hf_repo;
        if (!revision.empty() && revision != "main") {
            /* Honor explicit --revision on catalog aliases by resolving that commit via HF API. */
            tag_key = cv->filename;
            resolve_via_hf_api = true;
        } else {
            tag_key         = cv->variant_key;
            filename        = cv->filename;
            expected_sha256 = cv->sha256;
            expected_size   = cv->size_bytes;
            resolved_commit = "catalog:" + rev;
            download_url    = !cv->url.empty()
                                  ? cv->url
                                  : ("https://huggingface.co/" + hf_repo + "/resolve/" +
                                     percent_encode_path(rev) + "/" + percent_encode_path(filename));
        }
    } else {
        hf_repo = spec.repo;
        tag_key = spec.tag;
    }

    if (resolve_via_hf_api) {
        /* RepoTag (or catalog alias with explicit --revision): resolve commit SHA + paginated tree. */
        const std::string rev_url =
            "https://huggingface.co/api/models/" + hf_repo + "/revision/" + percent_encode_path(rev);
        std::string rev_body;
        int curl_rc = 0;
        std::string api_err;
        if (hf_api_get_json(rev_url, auth_cfg, &rev_body, nullptr, &curl_rc, &api_err) != RAD_OK) {
            /* Safe offline fallback ONLY on transport errors when content-bound .hf_index verifies! */
            std::string cached_path;
            if (is_curl_transport_error(curl_rc) &&
                try_offline_index_fallback(cache_dir, hf_repo, rev, tag_key, &cached_path, nullptr)) {
                RAD_WARN("hf: offline/unreachable (%s); serving verified cached .omni: %s",
                         api_err.c_str(), cached_path.c_str());
                *resolved_local_path = cached_path;
                return RAD_OK;
            }
            return fail(RAD_E_IO, api_err);
        }

        try {
            const Json rj = Json::parse(rev_body);
            if (!rj.is_object() || !rj.contains("sha") || !rj["sha"].is_string()) {
                return fail(RAD_E_FORMAT, "HF revision API did not return immutable commit 'sha'");
            }
            resolved_commit = rj["sha"].get<std::string>();
            if (!is_hex_n(resolved_commit, 40)) {
                return fail(RAD_E_FORMAT, "HF revision API returned invalid commit sha '" + resolved_commit + "'");
            }
        } catch (const std::exception& e) {
            return fail(RAD_E_FORMAT, std::string("failed to parse HF revision JSON: ") + e.what());
        }

        std::vector<OmniHfTreeEntry> entries;
        std::string tree_url = "https://huggingface.co/api/models/" + hf_repo + "/tree/" + resolved_commit;
        size_t total_json_bytes = 0;
        for (int page = 0; page < kMaxTreePages && !tree_url.empty(); ++page) {
            std::string page_body, next_url;
            if (hf_api_get_json(tree_url, auth_cfg, &page_body, &next_url, &curl_rc, &api_err) != RAD_OK) {
                std::string cached_path;
                if (is_curl_transport_error(curl_rc) &&
                    try_offline_index_fallback(cache_dir, hf_repo, rev, tag_key, &cached_path, nullptr)) {
                    RAD_WARN("hf: tree fetch interrupted (%s); serving verified cached .omni: %s",
                             api_err.c_str(), cached_path.c_str());
                    *resolved_local_path = cached_path;
                    return RAD_OK;
                }
                return fail(RAD_E_IO, api_err);
            }
            total_json_bytes += page_body.size();
            if (total_json_bytes > kMaxJsonBytes)
                return fail(RAD_E_FORMAT, "HF tree listing exceeded 16 MiB total JSON cap");
            try {
                const Json tj = Json::parse(page_body);
                if (!tj.is_array()) return fail(RAD_E_FORMAT, "HF tree API response is not a JSON array");
                for (const auto& item : tj) {
                    if (!item.is_object()) continue;
                    if (item.contains("type") && item["type"].is_string() &&
                        item["type"].get<std::string>() != "file")
                        continue;
                    if (!item.contains("path") || !item["path"].is_string()) continue;
                    OmniHfTreeEntry te{};
                    te.path = item["path"].get<std::string>();
                    if (item.contains("size") && item["size"].is_number_integer() &&
                        item["size"].get<int64_t>() >= 0) {
                        te.size = (uint64_t)item["size"].get<int64_t>();
                    }
                    if (item.contains("lfs") && item["lfs"].is_object()) {
                        const Json& lfs = item["lfs"];
                        if (lfs.contains("oid") && lfs["oid"].is_string())
                            te.lfs_oid = to_lower_ascii(lfs["oid"].get<std::string>());
                        if (lfs.contains("size") && lfs["size"].is_number_integer() &&
                            lfs["size"].get<int64_t>() > 0)
                            te.size = (uint64_t)lfs["size"].get<int64_t>();
                    }
                    entries.push_back(std::move(te));
                }
            } catch (const std::exception& e) {
                return fail(RAD_E_FORMAT, std::string("failed to parse HF tree JSON: ") + e.what());
            }
            tree_url = next_url;
        }
        if (!tree_url.empty()) {
            return fail(RAD_E_FORMAT, "HF tree listing exceeded pagination cap (" +
                                      std::to_string(kMaxTreePages) + " pages)");
        }

        OmniHfTreeEntry chosen{};
        RAD_TRY(omni_hf_select_tree_entry(entries, tag_key, &chosen, err));
        filename        = chosen.path;
        expected_sha256 = to_lower_ascii(chosen.lfs_oid);
        expected_size   = chosen.size;
        download_url    = "https://huggingface.co/" + hf_repo + "/resolve/" +
                          resolved_commit + "/" + percent_encode_path(filename);
    }

    if (!is_safe_tree_filename(filename) || !is_hex_n(expected_sha256, 64) ||
        expected_size == 0 || expected_size > kMaxDownloadBytes ||
        !is_hf_origin_url(download_url)) {
        return fail(RAD_E_FORMAT, "resolved HF artifact metadata failed safety validation");
    }

    /* Create content-addressed cache directory (<cache_dir>/<oid16>/<filename>) so different
     * repos/revisions publishing the same filename NEVER alias or race after lock release. */
    const std::string oid16 = expected_sha256.substr(0, 16);
    const std::string artifact_dir = cache_dir + "/" + oid16;
    std::error_code ec;
    fs::create_directories(artifact_dir, ec);
    fs::create_directories(cache_dir + "/.locks", ec);
    fs::create_directories(cache_dir + "/.hf_index", ec);

    const std::string final_path = artifact_dir + "/" + filename;
    const std::string dest_lock_key = sha256_string_hex(final_path).substr(0, 16);
    const std::string lock_path = cache_dir + "/.locks/" + dest_lock_key + ".lock";
    const int lock_fd = ::open(lock_path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (lock_fd < 0)
        return fail(RAD_E_IO, lock_path + ": cannot open cache lock (" + std::strerror(errno) + ")");
    struct LockGuard {
        int fd = -1;
        ~LockGuard() { if (fd >= 0) { (void)::flock(fd, LOCK_UN); ::close(fd); } }
    } lguard{lock_fd};
    while (::flock(lock_fd, LOCK_EX) != 0) {
        if (errno == EINTR) continue;
        return fail(RAD_E_IO, lock_path + ": flock(LOCK_EX) failed (" + std::strerror(errno) + ")");
    }

    /* Fast path: final file already present and verified (sidecar or rehash). */
    struct stat fst{};
    if (::stat(final_path.c_str(), &fst) == 0 && S_ISREG(fst.st_mode) &&
        (uint64_t)fst.st_size == expected_size) {
        std::string cached_sha;
        if (!read_verified_sidecar(final_path, &cached_sha)) {
            (void)compute_sha256_file(final_path, &cached_sha, nullptr);
            if (cached_sha == expected_sha256) {
                std::string ignored;
                (void)write_sidecar_sha256(final_path, cached_sha, &ignored);
            }
        }
        if (cached_sha == expected_sha256) {
            RAD_TRY(validate_omni_compat(final_path, err));
            update_hf_index(cache_dir, hf_repo, rev, tag_key, resolved_commit,
                            filename, expected_sha256, expected_size, final_path);
            *resolved_local_path = final_path;
            return RAD_OK;
        }
    }

    /* Download into <final_path>.<oid16>.part (O_NOFOLLOW, 0600) with HTTP 416 guard & auto-reset. */
    const std::string part_path = final_path + "." + oid16 + ".part";
    bool skip_curl = false;
    bool had_partial = false;
    struct stat pst{};
    if (::lstat(part_path.c_str(), &pst) == 0) {
        if (!S_ISREG(pst.st_mode)) {
            return fail(RAD_E_INVAL, part_path + ": refusing non-regular/symlink .part file");
        }
        if ((uint64_t)pst.st_size > expected_size) {
            ::unlink(part_path.c_str());
        } else if ((uint64_t)pst.st_size == expected_size) {
            skip_curl = true;
        } else if (pst.st_size > 0) {
            had_partial = true;
        }
    }

    if (!skip_curl) {
        auto do_download = [&](bool allow_resume, int* curl_exit_out) -> int {
            *curl_exit_out = -1;
            const int pfd_create = ::open(part_path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600);
            if (pfd_create < 0)
                return fail(RAD_E_IO, part_path + ": cannot open .part file (" + std::strerror(errno) + ")");
            ::close(pfd_create);

            RAD_INFO("hf: downloading %s (%llu bytes) -> %s", filename.c_str(),
                     (unsigned long long)expected_size, final_path.c_str());
            std::vector<std::string> extra;
            if (allow_resume) { extra.push_back("-C"); extra.push_back("-"); }
            extra.push_back("--retry"); extra.push_back("3");
            extra.push_back("--retry-delay"); extra.push_back("2");
            extra.push_back("--speed-time"); extra.push_back("60");
            extra.push_back("--speed-limit"); extra.push_back("1024");
            extra.push_back("--max-filesize"); extra.push_back(std::to_string(expected_size));
            extra.push_back(::isatty(STDERR_FILENO) ? "--progress-bar" : "-sS");
            extra.push_back("-o"); extra.push_back(part_path);
            extra.push_back("--"); extra.push_back(download_url);

            CurlResult cr{};
            const int spawn_rc = run_curl_spawn(
                extra, is_hf_origin_url(download_url) ? auth_cfg : std::string(),
                /*capture_stdout=*/false, 0, part_path, expected_size, &cr, err);
            if (spawn_rc != RAD_OK) {
                ::unlink(part_path.c_str());
                return spawn_rc;
            }
            *curl_exit_out = cr.exit_code;
            return RAD_OK;
        };

        int dl_exit = -1;
        RAD_TRY(do_download(/*allow_resume=*/had_partial, &dl_exit));
        /* Prevent permanent HTTP 416 / range-unsupported wedge: reset .part and retry ONCE from 0. */
        if (had_partial && (dl_exit == 22 || dl_exit == 33)) {
            RAD_WARN("hf: resume failed (curl exit %d) for %s; resetting .part and retrying from byte 0",
                     dl_exit, filename.c_str());
            ::unlink(part_path.c_str());
            RAD_TRY(do_download(/*allow_resume=*/false, &dl_exit));
        }
        if (dl_exit != 0) {
            return fail(RAD_E_IO, "curl download failed (exit " + std::to_string(dl_exit) +
                                  ") for " + filename + " (partial kept at " + part_path + ")");
        }
    }

    /* Crash-safe durability order:
     * 1. fsync(part_fd) -> verify exact st_size -> verify rad::Sha256 -> verify OmniFile + semver. */
    {
        const int pfd = ::open(part_path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
        if (pfd < 0)
            return fail(RAD_E_IO, part_path + ": cannot reopen .part after download");
        struct stat ast{};
        if (::fstat(pfd, &ast) != 0 || !S_ISREG(ast.st_mode)) {
            ::close(pfd);
            return fail(RAD_E_IO, part_path + ": .part is not a regular file");
        }
        const int frc = omni_fsync_fd(pfd, part_path, err);
        ::close(pfd);
        if (frc != RAD_OK) return frc;

        if ((uint64_t)ast.st_size != expected_size) {
            ::unlink(part_path.c_str());
            return fail(RAD_E_FORMAT, filename + ": size mismatch after download (expected " +
                                      std::to_string(expected_size) + " B, got " +
                                      std::to_string((uint64_t)ast.st_size) + " B)");
        }
    }

    std::string actual_sha;
    RAD_TRY(compute_sha256_file(part_path, &actual_sha, err));
    if (actual_sha != expected_sha256) {
        ::unlink(part_path.c_str());
        return fail(RAD_E_FORMAT, filename + ": SHA-256 verification FAILED (expected " +
                                  expected_sha256 + ", got " + actual_sha + "); corrupt download deleted");
    }

    if (validate_omni_compat(part_path, err) != RAD_OK) {
        ::unlink(part_path.c_str());
        return RAD_E_UNSUPPORTED;
    }

    /* 2. Atomic rename(part, final_path) -> fsync(parent_dir). */
#ifdef _WIN32
    if (rad_win_rename(part_path.c_str(), final_path.c_str()) != 0)
#else
    if (::rename(part_path.c_str(), final_path.c_str()) != 0)
#endif
        return fail(RAD_E_IO, final_path + ": atomic rename failed (" + std::strerror(errno) + ")");
    RAD_TRY(omni_fsync_parent_dir(final_path, err));

    /* 3. Write .sha256.json sidecar atomically (best-effort warning once artifact is durable). */
    {
        std::string sc_err;
        if (write_sidecar_sha256(final_path, expected_sha256, &sc_err) != RAD_OK) {
            RAD_WARN("hf: could not write sidecar %s.sha256.json: %s", final_path.c_str(), sc_err.c_str());
        }
    }

    /* 4. Atomically update content-bound .hf_index record. */
    update_hf_index(cache_dir, hf_repo, rev, tag_key, resolved_commit,
                    filename, expected_sha256, expected_size, final_path);

    *resolved_local_path = final_path;
    return RAD_OK;
}

#endif  /* RAD_OMNI_ONLY */

bool resolve_hf_model(Config& c) {
#ifdef RAD_OMNI_ONLY
    OmniHfSpec spec{};
    if (omni_hf_parse_spec(c.model, &spec)) {
        double vram_gib = 0.0, ram_gib = 0.0;
        int gpu_count = 0;
        probe_local_hardware(c, &vram_gib, &gpu_count, &ram_gib);
        std::string resolved;
        std::string err;
        if (omni_hf_resolve_and_pull(c.model, c.download_dir, c.model_revision,
                                     vram_gib, gpu_count, ram_gib, &resolved, &err) != RAD_OK) {
            RAD_ERR("--model %s: %s", c.model.c_str(), err.c_str());
            return false;
        }
        c.model = resolved;
        RAD_INFO("model: serving %s", c.model.c_str());
        return true;
    }
    /* Never fall through to upstream hfget.sh for local paths (including dangling symlinks or
     * non-ENOENT stat errors) or known local file extensions (.omni, .yaml, .yml, .bin, etc.)! */
    struct stat lst{};
    if (::lstat(c.model.c_str(), &lst) == 0 || errno != ENOENT) return true;
    if (omni_hf_is_known_local_extension(c.model)) return true;
#endif

    if (!hf_repo_id(c.model)) return true;
    const std::string repo = c.model;
    const std::string root = c.download_dir.empty() ? hf_default_download_dir() : c.download_dir;
    if (root.empty()) {
        RAD_ERR("--model %s: no download directory -- neither XDG_CACHE_HOME nor HOME is set; "
                "name one with --download-dir", repo.c_str());
        return false;
    }
    if (!prepare_download_root(root)) {
        RAD_ERR("--model %s: download directory %s failed ownership/permission safety checks",
                repo.c_str(), root.c_str());
        return false;
    }
    const std::string dest = root + "/" + repo;
    std::error_code ec;
    const bool cached = fs::is_regular_file(dest + "/.hfget-manifest", ec);

    const std::string script = hfget_path();
    if (script.empty()) {
        RAD_ERR("--model %s: not a path here, and hfget.sh, which fetches a Hugging Face repo, is "
                "not installed beside this binary (libexec/radiance/)", repo.c_str());
        return false;
    }
    RAD_INFO("model: %s is not a path here; fetching it as a Hugging Face repo into %s",
             repo.c_str(), dest.c_str());
    const int rc = run_hfget(script, repo, dest, c.model_revision);
    if (rc != 0) {
        if (rc == 3 && cached) {
            RAD_WARN("model: %s could not be checked for changes (hfget.sh, above); serving the "
                     "copy fetched before", repo.c_str());
        } else {
            RAD_ERR("--model %s: not a path here, and fetching it as a Hugging Face repo failed "
                    "(hfget.sh exit %d, above)", repo.c_str(), rc);
            return false;
        }
    }
    std::string why;
    const std::string path = hf_served_path(dest, &why);
    if (path.empty()) {
        RAD_ERR("--model %s: %s", repo.c_str(), why.c_str());
        return false;
    }
    c.model = path;
    RAD_INFO("model: serving %s", c.model.c_str());
    return true;
}

std::string hf_vectors_cache_dir(const Config& c) {
    const std::string root = c.download_dir.empty() ? hf_default_download_dir() : c.download_dir;
    if (root.empty()) return std::string();
    return root + "/" + kHfVectorsRepo;
}

bool hf_fetch_vectors(const Config& c, std::string* out_dir) {
    if (out_dir) out_dir->clear();
    const std::string dest = hf_vectors_cache_dir(c);
    if (dest.empty()) {
        RAD_WARN("control vectors: no download cache directory (set --download-dir, XDG_CACHE_HOME, "
                 "or HOME) to fetch %s", kHfVectorsRepo);
        return false;
    }
    const std::string root = c.download_dir.empty() ? hf_default_download_dir() : c.download_dir;
    if (!prepare_download_root(root)) {
        RAD_WARN("control vectors: download directory %s failed ownership/permission safety checks",
                 root.c_str());
        return false;
    }
    std::error_code ec;
    const bool cached = fs::is_regular_file(dest + "/.hfget-manifest", ec);
    const std::string script = hfget_path();
    if (script.empty()) {
        if (cached) {
            if (out_dir) *out_dir = dest;
            return true;
        }
        RAD_WARN("control vectors: hfget.sh is not installed beside this binary (libexec/radiance/), "
                 "so %s could not be fetched", kHfVectorsRepo);
        return false;
    }
    RAD_INFO("control vectors: fetching %s into %s", kHfVectorsRepo, dest.c_str());
    const int rc = run_hfget(script, kHfVectorsRepo, dest, std::string());
    if (rc != 0) {
        if (rc == 3 && cached) {
            RAD_WARN("control vectors: %s could not be checked for updates (hfget.sh, above); "
                     "using cached copy in %s", kHfVectorsRepo, dest.c_str());
        } else {
            RAD_WARN("control vectors: fetching %s failed (hfget.sh exit %d)", kHfVectorsRepo, rc);
            return false;
        }
    }
    if (out_dir) *out_dir = dest;
    return true;
}

}  /* namespace rad */
