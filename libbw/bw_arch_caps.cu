/* bw_arch_caps.cu -- Compile-time CUDA architecture introspection for libbw.
 *
 * Derives libbw's exact supported target string and runtime arch predicate directly from nvcc's
 * built-in __CUDA_ARCH_LIST__ macro (CUDA >= 11.5), avoiding CMake semicolon-macro expansion traps
 * and automatically matching 89-real;120-real;120-virtual, 89;120, native, all, and custom overrides.
 */
#include "bw_arch_logic.h"
#include "bw_plugin.h"

namespace {

#ifdef __CUDA_ARCH_LIST__
constexpr int kCompiledArches[] = { __CUDA_ARCH_LIST__ };
#else
constexpr int kCompiledArches[] = { 890, 1200 };
#endif

constexpr size_t kNumCompiledArches = sizeof(kCompiledArches) / sizeof(kCompiledArches[0]);

#if defined(RAD_BW_HAS_SM120_PTX) && RAD_BW_HAS_SM120_PTX
constexpr bool kHasSm120Ptx = true;
#else
constexpr bool kHasSm120Ptx = false;
#endif

}  /* namespace */

extern "C" const char* bw_build_target(void) {
    static char s_buf[256] = {};
    static bool s_init = []() {
        bw_arch::format_arch_list(kCompiledArches, kNumCompiledArches, kHasSm120Ptx,
                                  s_buf, sizeof s_buf);
        return true;
    }();
    (void)s_init;
    return s_buf;
}

extern "C" int bw_arch_supported(int major, int minor) {
    return bw_arch::arch_supported_for_list(major, minor,
                                            kCompiledArches, kNumCompiledArches,
                                            kHasSm120Ptx)
               ? 1
               : 0;
}
