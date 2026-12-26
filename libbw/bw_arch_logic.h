/* bw_arch_logic.h -- Pure C++ architecture list formatting & coverage logic for libbw.
 *
 * Header-only (zero CUDA includes) so both libbw/bw_arch_caps.cu (driven by nvcc's built-in
 * __CUDA_ARCH_LIST__) and host CPU unit tests share the exact same canonical matching rules.
 *
 * Rules:
 *   - Compiled real SASS architectures (e.g. 890 -> "sm_89", 1200 -> "sm_120") are deduplicated,
 *     sorted ascending, and formatted as space-separated tokens (zero CMake semicolon traps!).
 *   - Exact compiled SM match always succeeds (e.g. sm_89 or sm_120).
 *   - Forward-compat major >= 12 (e.g. sm_121+) succeeds ONLY when compute_120 PTX was
 *     actually embedded (has_sm120_ptx == true), in which case "compute_120" is appended to the
 *     formatted build_target string so core/plugin/loader.cpp::target_covers() agrees 1:1.
 */
#ifndef RAD_BW_ARCH_LOGIC_H
#define RAD_BW_ARCH_LOGIC_H

#include <cstddef>
#include <cstdio>

namespace bw_arch {

inline bool arch_supported_for_list(int major, int minor,
                                    const int* arches, size_t n_arches,
                                    bool has_sm120_ptx) {
    if (major <= 0 || minor < 0 || minor >= 10) return false;
    const int sm = major * 100 + minor * 10;
    for (size_t i = 0; i < n_arches; ++i) {
        if (arches[i] == sm) return true;
    }
    if (has_sm120_ptx && major >= 12) return true;
    return false;
}

inline size_t format_arch_list(const int* arches, size_t n_arches,
                               bool has_sm120_ptx,
                               char* out, size_t cap) {
    if (!out || cap == 0) return 0;
    out[0] = '\0';

    /* Deduplicate and sort up to 32 distinct SM integers in ascending order (fixed stack buffer,
     * zero heap allocations). */
    int uniq[32];
    size_t n_uniq = 0;
    for (size_t i = 0; i < n_arches; ++i) {
        const int a = arches[i];
        if (a < 100 || (a % 10) != 0) continue;
        bool seen = false;
        for (size_t j = 0; j < n_uniq; ++j) {
            if (uniq[j] == a) {
                seen = true;
                break;
            }
        }
        if (!seen && n_uniq < 32) {
            size_t pos = n_uniq;
            while (pos > 0 && uniq[pos - 1] > a) {
                uniq[pos] = uniq[pos - 1];
                --pos;
            }
            uniq[pos] = a;
            ++n_uniq;
        }
    }

    size_t off = 0;
    auto append_tok = [&](const char* tok) {
        if (!tok || !tok[0]) return;
        const char* sep = (off > 0) ? " " : "";
        const int w = std::snprintf(out + off, cap - off, "%s%s", sep, tok);
        if (w > 0) {
            const size_t avail = (cap > 0) ? (cap - 1 - off) : 0;
            off += (static_cast<size_t>(w) < avail) ? static_cast<size_t>(w) : avail;
        }
    };

    for (size_t i = 0; i < n_uniq; ++i) {
        const int major = uniq[i] / 100;
        const int minor = (uniq[i] % 100) / 10;
        char tok[32];
        std::snprintf(tok, sizeof tok, "sm_%d%d", major, minor);
        append_tok(tok);
    }
    if (has_sm120_ptx) {
        append_tok("compute_120");
    }
    return off;
}

}  /* namespace bw_arch */

#endif /* RAD_BW_ARCH_LOGIC_H */
