/* cos_exec_cli.cpp -- Standalone line-oriented CLI bridge for Radiance Omni offline coprocessors.
 *
 * OMNI-ONLY — DO NOT UPSTREAM (Omni-Only: true (do not upstream))
 * Never include this file or its hooks in upstream StillDeadcode/radiance PRs.
 *
 * Line-oriented protocol on stdin (zero network, zero GPU/VRAM):
 *   RESET
 *   SESSION <csv_skillpacks>\t<escaped_user_prompt>
 *   PRIMER <csv_skillpacks>
 *   EXEC <tag>\t<query_with_escaped_newlines>
 *
 * Outputs one RFC-8259 JSON line on stdout with the exact canonical cos_bus_abi_v1 envelope.
 * Non-UTF-8 / C0 control / NUL / DEL payload bytes are JSON-safely escaped as `\xNN` text
 * sequences (setting `binary_sanitized: true` and `hex_preview` of the first 64 payload bytes)
 * so downstream JSON parsers never crash on binary tool output.
 */
#include <coproc/bus.hpp>
#include <coproc/cos_bus_abi_v1.hpp>
#include <coproc/inline_extract.hpp>
#include <coproc/kb_coproc.hpp>
#include <coproc/lua_coproc.hpp>
#include <coproc/math_coproc.hpp>
#include <coproc/music_coproc.hpp>
#include <coproc/sym_coproc.hpp>
#include <coproc/text_coproc.hpp>
#include <coproc/verify_coproc.hpp>

#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#if defined(__linux__)
#include <dirent.h>
#include <errno.h>
#include <grp.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <sys/time.h>
#include <unistd.h>
#endif

namespace {

std::vector<std::string> split_csv(const std::string& s) {
    std::vector<std::string> out;
    size_t pos = 0;
    while (pos < s.size()) {
        const size_t comma = s.find(',', pos);
        std::string tok = (comma == std::string::npos) ? s.substr(pos) : s.substr(pos, comma - pos);
        if (!tok.empty()) out.push_back(std::move(tok));
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    return out;
}

std::string unescape_tab_nl(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '\\' && i + 1 < s.size()) {
            const char c = s[i + 1];
            if (c == 'n')  { out.push_back('\n'); ++i; continue; }
            if (c == 'r')  { out.push_back('\r'); ++i; continue; }
            if (c == 't')  { out.push_back('\t'); ++i; continue; }
            if (c == '\\') { out.push_back('\\'); ++i; continue; }
        }
        out.push_back(s[i]);
    }
    return out;
}

std::string to_hex_preview(std::string_view s, size_t max_bytes = 64) {
    // Strip outer <tag_out ...>...</tag_out> envelope if present so hex_preview reflects payload bytes.
    std::string_view body = s;
    if (!body.empty() && body.front() == '<') {
        const size_t gt = body.find('>');
        const size_t close = body.rfind("</");
        if (gt != std::string_view::npos && close != std::string_view::npos && close > gt) {
            body = body.substr(gt + 1, close - (gt + 1));
        }
    }
    static constexpr char kHex[] = "0123456789abcdef";
    const size_t n = body.size() < max_bytes ? body.size() : max_bytes;
    std::string out;
    out.reserve(n * 2);
    for (size_t i = 0; i < n; ++i) {
        const unsigned char b = static_cast<unsigned char>(body[i]);
        out.push_back(kHex[(b >> 4) & 0xF]);
        out.push_back(kHex[b & 0xF]);
    }
    return out;
}

size_t valid_utf8_len(std::string_view s, size_t i) {
    const size_t n = s.size();
    const unsigned char c0 = static_cast<unsigned char>(s[i]);
    if (c0 < 0x80) return 1;
    if (c0 >= 0xC2 && c0 <= 0xDF) {
        if (i + 1 < n) {
            const unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
            if ((c1 & 0xC0) == 0x80) return 2;
        }
        return 0;
    }
    if (c0 >= 0xE0 && c0 <= 0xEF) {
        if (i + 2 < n) {
            const unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
            const unsigned char c2 = static_cast<unsigned char>(s[i + 2]);
            if ((c2 & 0xC0) == 0x80) {
                if (c0 == 0xE0 && c1 >= 0xA0 && c1 <= 0xBF) return 3;
                if (((c0 >= 0xE1 && c0 <= 0xEC) || c0 == 0xEE || c0 == 0xEF) && (c1 & 0xC0) == 0x80) return 3;
                if (c0 == 0xED && c1 >= 0x80 && c1 <= 0x9F) return 3;
            }
        }
        return 0;
    }
    if (c0 >= 0xF0 && c0 <= 0xF4) {
        if (i + 3 < n) {
            const unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
            const unsigned char c2 = static_cast<unsigned char>(s[i + 2]);
            const unsigned char c3 = static_cast<unsigned char>(s[i + 3]);
            if ((c2 & 0xC0) == 0x80 && (c3 & 0xC0) == 0x80) {
                if (c0 == 0xF0 && c1 >= 0x90 && c1 <= 0xBF) return 4;
                if (c0 >= 0xF1 && c0 <= 0xF3 && (c1 & 0xC0) == 0x80) return 4;
                if (c0 == 0xF4 && c1 >= 0x80 && c1 <= 0x8F) return 4;
            }
        }
        return 0;
    }
    return 0;
}

std::string json_escape(std::string_view s, bool* had_binary = nullptr) {
    if (had_binary) *had_binary = false;
    std::string out;
    out.reserve(s.size() + 16);
    size_t i = 0;
    while (i < s.size()) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        switch (c) {
            case '"':  out += "\\\""; ++i; break;
            case '\\': out += "\\\\"; ++i; break;
            case '\b': out += "\\b";  ++i; break;
            case '\f': out += "\\f";  ++i; break;
            case '\n': out += "\\n";  ++i; break;
            case '\r': out += "\\r";  ++i; break;
            case '\t': out += "\\t";  ++i; break;
            default:
                if (c >= 0x20 && c < 0x7F) {
                    out.push_back(static_cast<char>(c));
                    ++i;
                } else if (c >= 0x80) {
                    const size_t ulen = valid_utf8_len(s, i);
                    if (ulen > 0) {
                        out.append(s.data() + i, ulen);
                        i += ulen;
                    } else {
                        if (had_binary) *had_binary = true;
                        char buf[8];
                        std::snprintf(buf, sizeof(buf), "\\\\x%02x", c);
                        out += buf;
                        ++i;
                    }
                } else {
                    // NUL (0x00), other C0 control bytes, or DEL (0x7F)
                    if (had_binary) *had_binary = true;
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\\\x%02x", c);
                    out += buf;
                    ++i;
                }
        }
    }
    return out;
}

void print_usage(std::ostream& os) {
    os << "Usage: cos_exec_cli [--kb-path DIR] [--skillpacks-dir DIR] [--no-kb]\n"
       << "                    [--enable-packs CSV] [--disable-packs CSV]\n"
#ifdef RAD_OMNI_ONLY
       << "                    [--sandbox-worker] [--exec-timeout-ms MS] [--expected-ppid PID]\n"
#endif
       << "Offline deterministic coprocessor bridge (<kb>, <math>, <lua>, <verify>, <sym>, <text>, <music>).\n"
       << "Reads line-oriented commands (RESET, SESSION, PRIMER, EXEC) on stdin and writes JSON lines on stdout.\n"
       << "Environment fallbacks: COS_KB_ENABLED / RADIANCE_KB_ENABLED (0 disables KB),\n"
       << "COS_KB_ENABLE_PACKS / RADIANCE_KB_ENABLE_PACKS, COS_KB_DISABLE_PACKS / RADIANCE_KB_DISABLE_PACKS.\n";
}

#ifdef RAD_OMNI_ONLY
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
#define RAD_COS_UNDER_SANITIZER 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer)
#define RAD_COS_UNDER_SANITIZER 1
#endif
#endif

#if defined(__linux__)
void close_inherited_fds() {
    bool closed = false;
#if defined(SYS_close_range)
    if (::syscall(SYS_close_range, 3u, ~0u, 0u) == 0) {
        closed = true;
    }
#endif
    if (!closed) {
        DIR* dir = ::opendir("/proc/self/fd");
        if (dir) {
            const int dfd = ::dirfd(dir);
            while (struct dirent* ent = ::readdir(dir)) {
                if (ent->d_name[0] < '0' || ent->d_name[0] > '9') continue;
                char* endp = nullptr;
                const long fd = std::strtol(ent->d_name, &endp, 10);
                if (!endp || *endp != '\0') continue;
                if (fd >= 3 && fd != dfd && fd <= 1048576) {
                    (void)::close(static_cast<int>(fd));
                }
            }
            ::closedir(dir);
        } else {
            long max_fd = ::sysconf(_SC_OPEN_MAX);
            if (max_fd < 0 || max_fd > 4096) max_fd = 4096;
            for (int fd = 3; fd < max_fd; ++fd) (void)::close(fd);
        }
    }
}

void apply_sandbox_worker_hardening(pid_t expected_ppid) {
    /* 1. Close every inherited FD >= 3 (GPU /dev/kfd, /dev/dri, sockets, log FDs). */
    close_inherited_fds();
    /* 2. Detach from host working directory and drop root privileges if applicable.
     * EINVAL is tolerated inside unmapped rootless user namespaces; any other failure when
     * euid == 0 fails closed (POS36-C). */
    if (::chdir("/") != 0) {
        /* best effort */
    }
    if (::geteuid() == 0) {
        if (::setgroups(0, nullptr) != 0 && errno != EPERM && errno != EINVAL) ::_exit(126);
        if (::setgid(65534) != 0 && errno != EINVAL) ::_exit(126);
        if (::setuid(65534) != 0 && errno != EINVAL) ::_exit(126);
    }
    /* 3. Strict resource ceilings: zero core dumps, zero file writes, tight FD cap. */
    const struct rlimit zero_lim{0, 0};
    (void)::setrlimit(RLIMIT_CORE, &zero_lim);
    (void)::setrlimit(RLIMIT_FSIZE, &zero_lim);
    const struct rlimit fd_lim{32, 32};
    (void)::setrlimit(RLIMIT_NOFILE, &fd_lim);
#ifndef RAD_COS_UNDER_SANITIZER
    /* 4. Bound virtual address space (512 MiB covers glibc/libstdc++ while preventing host OOM;
     * Lua's own sandbox_alloc enforces the strict 4 MiB VM heap ceiling). */
    constexpr rlim_t kSandboxAsBytes = 512ULL * 1024ULL * 1024ULL;
    const struct rlimit as_lim{kSandboxAsBytes, kSandboxAsBytes};
    (void)::setrlimit(RLIMIT_AS, &as_lim);
#endif
    /* 5. Prevent privilege gain and guarantee death when parent exits.
     * Compare against --expected-ppid so PID-1 Docker containers AND subreapers work cleanly.
     * (RLIMIT_CORE=0 already prevents core dumps while preserving /proc/<pid>/fd auditability.) */
    (void)::prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0);
    (void)::prctl(PR_SET_PDEATHSIG, SIGKILL, 0, 0, 0);
    const pid_t cur_ppid = ::getppid();
    if (expected_ppid > 0 ? (cur_ppid != expected_ppid) : (cur_ppid == 1)) {
        ::_exit(127);
    }
    std::signal(SIGALRM, SIG_DFL);
    std::signal(SIGPIPE, SIG_IGN);
}

void arm_exec_timer(int timeout_ms) {
    struct itimerval it{};
    if (timeout_ms > 0) {
        it.it_value.tv_sec  = timeout_ms / 1000;
        it.it_value.tv_usec = (timeout_ms % 1000) * 1000;
    }
    (void)::setitimer(ITIMER_REAL, &it, nullptr);
}
#else
void apply_sandbox_worker_hardening(int) {}
void arm_exec_timer(int) {}
#endif
#endif /* RAD_OMNI_ONLY */

bool env_is_falsy(const char* name) {
    const char* v = std::getenv(name);
    if (!v) return false;
    std::string s(v);
    for (char& c : s) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c + 32);
    }
    return s == "0" || s == "false" || s == "off" || s == "no";
}

std::string first_nonempty_env(const char* a, const char* b) {
    if (const char* va = std::getenv(a); va && *va) return std::string(va);
    if (const char* vb = std::getenv(b); vb && *vb) return std::string(vb);
    return {};
}

}  // namespace

int main(int argc, char** argv) {
    std::string kb_path;
    std::string skillpacks_dir;
    bool no_kb = env_is_falsy("COS_KB_ENABLED") || env_is_falsy("RADIANCE_KB_ENABLED");
#ifdef RAD_OMNI_ONLY
    bool sandbox_worker = false;
    int exec_timeout_ms = 12000;
    long expected_ppid = 0;
#else
    constexpr bool sandbox_worker = false;
#endif
    bool enable_packs_set = false;
    bool disable_packs_set = false;
    std::string enable_packs_csv = first_nonempty_env("COS_KB_ENABLE_PACKS", "RADIANCE_KB_ENABLE_PACKS");
    std::string disable_packs_csv = first_nonempty_env("COS_KB_DISABLE_PACKS", "RADIANCE_KB_DISABLE_PACKS");

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "-h" || a == "--help") {
            print_usage(std::cout);
            return 0;
        } else if (a == "--no-kb") {
            no_kb = true;
#ifdef RAD_OMNI_ONLY
        } else if (a == "--sandbox-worker") {
            sandbox_worker = true;
            no_kb = true;
        } else if (a == "--exec-timeout-ms") {
            if (i + 1 >= argc) {
                std::cerr << "cos_exec_cli: --exec-timeout-ms requires an argument\n";
                return 1;
            }
            char* endp = nullptr;
            const long v = std::strtol(argv[++i], &endp, 10);
            if (!endp || *endp != '\0' || v < 100 || v > 60000) {
                std::cerr << "cos_exec_cli: --exec-timeout-ms must be in [100, 60000]\n";
                return 1;
            }
            exec_timeout_ms = static_cast<int>(v);
        } else if (a == "--expected-ppid") {
            if (i + 1 >= argc) {
                std::cerr << "cos_exec_cli: --expected-ppid requires an argument\n";
                return 1;
            }
            char* endp = nullptr;
            const long v = std::strtol(argv[++i], &endp, 10);
            if (!endp || *endp != '\0' || v < 1) {
                std::cerr << "cos_exec_cli: --expected-ppid must be >= 1\n";
                return 1;
            }
            expected_ppid = v;
#endif
        } else if (a == "--kb-path") {
            if (i + 1 >= argc) {
                std::cerr << "cos_exec_cli: --kb-path requires an argument\n";
                return 1;
            }
            kb_path = argv[++i];
        } else if (a == "--skillpacks-dir") {
            if (i + 1 >= argc) {
                std::cerr << "cos_exec_cli: --skillpacks-dir requires an argument\n";
                return 1;
            }
            skillpacks_dir = argv[++i];
        } else if (a == "--enable-packs") {
            if (i + 1 >= argc) {
                std::cerr << "cos_exec_cli: --enable-packs requires an argument\n";
                return 1;
            }
            enable_packs_csv = argv[++i];
            enable_packs_set = true;
        } else if (a == "--disable-packs") {
            if (i + 1 >= argc) {
                std::cerr << "cos_exec_cli: --disable-packs requires an argument\n";
                return 1;
            }
            disable_packs_csv = argv[++i];
            disable_packs_set = true;
        } else {
            std::cerr << "cos_exec_cli: unknown argument: " << a << "\n";
            print_usage(std::cerr);
            return 1;
        }
    }
    (void)enable_packs_set;
    (void)disable_packs_set;

#ifdef RAD_OMNI_ONLY
    if (sandbox_worker) {
        apply_sandbox_worker_hardening(static_cast<pid_t>(expected_ppid));
    }
#endif

    coproc::SchedulerConfig bus_cfg;
    bus_cfg.max_calls_per_turn = 16;
    bus_cfg.max_injected_bytes_per_turn = 16384;
    coproc::CoprocBus bus(bus_cfg);

    coproc::TagPolicy pol;
    pol.enabled = true;
    pol.max_calls_per_turn = 16;
    pol.max_injected_bytes_per_turn = 16384;

    if (!sandbox_worker) {
        {
            coproc::MathConfig mc;
            mc.tag = "math";
            mc.allow_cas_alias = true;
            bus.register_coprocessor(std::make_shared<coproc::MathCoprocessor>(mc));
            bus.set_tag_policy("math", pol);
        }
        {
            coproc::TextConfig tc;
            tc.tag = "text";
            bus.register_coprocessor(std::make_shared<coproc::TextCoprocessor>(tc));
            bus.set_tag_policy("text", pol);
        }
        {
            coproc::MusicConfig muc;
            muc.tag = "music";
            bus.register_coprocessor(std::make_shared<coproc::MusicCoprocessor>(muc));
            bus.set_tag_policy("music", pol);
        }
        {
            coproc::VerifyConfig vc;
            vc.tag = "verify";
            bus.register_coprocessor(std::make_shared<coproc::VerifyCoprocessor>(vc));
            bus.set_tag_policy("verify", pol);
        }
    }
    {
        coproc::LuaConfig lc;
        lc.tag = "lua";
#ifdef RAD_OMNI_ONLY
        if (sandbox_worker) {
            lc.max_input_bytes = 40960; /* 32 KiB user code + margin */
            lc.max_output_bytes = 65536; /* allow verbose scripts to reach OmniLuaPool's 4096 B head+tail cap */
            lc.timeout = std::chrono::milliseconds(exec_timeout_ms);
            lc.deterministic_budget = 0; /* enforce wall-clock lc.timeout + ITIMER_REAL + 4 MiB RAM */
            lc.omni_sandbox_mode = true;
        }
#endif
        bus.register_coprocessor(std::make_shared<coproc::LuaCoprocessor>(lc));
        bus.set_tag_policy("lua", pol);
    }
    std::shared_ptr<coproc::KbCoprocessor> kb;
    if (!sandbox_worker) {
        {
            auto sym = std::make_shared<coproc::SymCoprocessor>("");
            bus.register_coprocessor(sym);
            bus.set_tag_policy("sym", pol);
        }
        if (!no_kb && !kb_path.empty()) {
            coproc::KbConfig kbc;
            kbc.root_path = kb_path;
            kbc.skillpacks_dir = skillpacks_dir;
            kbc.enable_packs = split_csv(enable_packs_csv);
            kbc.disable_packs = split_csv(disable_packs_csv);
            kbc.tag = "kb";
            kb = std::make_shared<coproc::KbCoprocessor>(std::move(kbc));
            std::string kberr;
            if (!kb->reindex(&kberr)) {
                std::cerr << "KB reindex error: " << kberr << "\n";
                return 2;
            }
            bus.register_coprocessor(kb);
            bus.set_tag_policy("kb", pol);
        }
    }

    auto session = coproc::CoprocSession::create_session(bus, "omni");
    std::string line;
    while (std::getline(std::cin, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        if (sandbox_worker && line.size() > 262144) {
            std::cout << "{\"error\":\"line too large\"}\n" << std::flush;
            return 1;
        }
        if (line == "RESET") {
            session = coproc::CoprocSession::create_session(bus, "omni");
            std::cout << "{\"reset\":true}\n" << std::flush;
            continue;
        }
        if (line.rfind("PRIMER ", 0) == 0) {
            const std::vector<std::string> packs = split_csv(line.substr(7));
            const std::string rendered = kb ? kb->format_mounted_primer(packs) : std::string{};
            std::cout << "{\"primer\":\"" << json_escape(rendered) << "\"}\n" << std::flush;
            continue;
        }
        if (line.rfind("SESSION ", 0) == 0) {
            const std::string rest = line.substr(8);
            const size_t tab = rest.find('\t');
            const std::string packs_csv = (tab == std::string::npos) ? rest : rest.substr(0, tab);
            const std::string prompt = (tab == std::string::npos) ? std::string{} : unescape_tab_nl(rest.substr(tab + 1));
            const std::vector<std::string> packs = split_csv(packs_csv);
            session = coproc::CoprocSession::create_session(bus, "omni", {}, {}, packs);
            coproc::InlineExtractResult extracted;
            if (!prompt.empty()) {
                coproc::extract_fenced_blocks_into(prompt, extracted);
                if (!extracted.files.empty() || extracted.truncated) {
                    session->set_inline_files(std::move(extracted.files), extracted.truncated);
                }
            }
            std::cout << "{\"reset\":true,\"inline_files\":" << session->inline_files().size()
                      << ",\"packs\":" << session->mounted_skillpacks().size() << "}\n" << std::flush;
            continue;
        }
        if (line.rfind("EXEC ", 0) == 0) {
            const std::string rest = line.substr(5);
            const size_t tab = rest.find('\t');
            if (tab == std::string::npos) {
                std::cout << "{\"error\":\"missing tab\"}\n" << std::flush;
                continue;
            }
            const std::string tag = rest.substr(0, tab);
            const std::string query = unescape_tab_nl(rest.substr(tab + 1));
            if (sandbox_worker) {
                /* Fresh stateless session per EXEC so long-lived workers never hit per-turn call caps
                 * and never retain any state across calls. */
                session = coproc::CoprocSession::create_session(bus, "omni");
            }
            coproc::CosExecRequest req;
            req.tag = tag;
            req.query = query;
            req.remaining_ctx_tokens = 8192;
            req.expected_gen_id = session->current_gen();
            coproc::CancelFlag cancel{false};
#ifdef RAD_OMNI_ONLY
            if (sandbox_worker) arm_exec_timer(exec_timeout_ms);
#endif
            const coproc::CosExecResult resp = session->exec(req, &cancel);
#ifdef RAD_OMNI_ONLY
            if (sandbox_worker) arm_exec_timer(0);
#endif
            bool had_binary = false;
            const std::string esc_env = json_escape(resp.envelope, &had_binary);
            std::string bin_hex;
            if (resp.pack.rfind("binhex:", 0) == 0) {
                bin_hex = resp.pack.substr(7);
                had_binary = true;
            } else if (had_binary) {
                bin_hex = to_hex_preview(resp.envelope);
            }
            std::cout << "{\"tag\":\"" << json_escape(tag)
                      << "\",\"call_id\":" << resp.call_id
                      << ",\"status\":\"" << cos_status_str(resp.status)
                      << "\",\"code\":\"" << cos_code_str(resp.code)
                      << "\",\"severity\":\"" << cos_severity_str(resp.severity)
                      << "\",\"hits\":" << resp.hits
                      << ",\"truncated\":" << (resp.truncated ? "true" : "false")
                      << ",\"binary_sanitized\":" << (had_binary ? "true" : "false");
            if (had_binary && !bin_hex.empty()) {
                std::cout << ",\"hex_preview\":\"" << json_escape(bin_hex) << "\"";
            }
            std::cout << ",\"envelope\":\"" << esc_env
                      << "\"}\n" << std::flush;
            continue;
        }
        std::cout << "{\"error\":\"unknown command\"}\n" << std::flush;
    }
    return 0;
}
