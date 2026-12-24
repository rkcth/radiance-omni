/* advance.cu -- CUDA step advance & KV compaction kernels for NVIDIA Ada (sm_89) & Blackwell (sm_120).
 *
 * Exact counterpart to core/sched/advance.hip, sharing core/sched/advance_impl.h.
 * Also exports compile-time core CUDA arch introspection derived from nvcc's __CUDA_ARCH_LIST__
 * for startup per-device enforcement in core/device/cuda_device.cpp.
 */
#include <cuda_runtime.h>
#include <cstdio>

#include "advance_impl.h"
#include "device/device.h"
#include "rad_abi.h"

namespace {

constexpr int kThreads = 64;

__global__ void rad_step_advance_cuda(rad::AdvanceArgs a) {
    const int i = static_cast<int>(blockIdx.x * kThreads + threadIdx.x);
    if (i < a.n_seq) rad::adv_row(a, i);
}

__global__ void rad_step_compact_cuda(rad::AdvanceArgs a) {
    int p = 0, l = 0, h = 0;
    if (!rad::adv_compact_item(a, static_cast<int>(blockIdx.x), &p, &l, &h)) return;
    rad::adv_compact(a, static_cast<int>(blockIdx.y), p, l, h, static_cast<int>(threadIdx.x), kThreads);
}

}  /* namespace */

extern "C" int rad_step_advance_launch(const rad::AdvanceArgs* args, void* stream) {
    if (!args || args->n_seq <= 0) return 0;
    (void)cudaGetLastError();  /* drain any stale pre-launch error */
    const unsigned blocks = static_cast<unsigned>((args->n_seq + kThreads - 1) / kThreads);
    rad_step_advance_cuda<<<blocks, kThreads, 0, static_cast<cudaStream_t>(stream)>>>(*args);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        rad::device_set_error("rad_step_advance_cuda: %s (%s)", cudaGetErrorString(e), cudaGetErrorName(e));
        return -1;
    }
    return 0;
}

extern "C" int rad_step_compact_launch(const rad::AdvanceArgs* args, void* stream) {
    if (!args || args->n_seq <= 0) return 0;
    const int items = rad::adv_compact_items(*args);
    if (items <= 0) return 0;
    (void)cudaGetLastError();
    dim3 grid(static_cast<unsigned>(items), static_cast<unsigned>(args->n_seq));
    rad_step_compact_cuda<<<grid, kThreads, 0, static_cast<cudaStream_t>(stream)>>>(*args);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        rad::device_set_error("rad_step_compact_cuda: %s (%s)", cudaGetErrorString(e), cudaGetErrorName(e));
        return -1;
    }
    return 0;
}

namespace {

#ifdef __CUDA_ARCH_LIST__
constexpr int kCoreCompiledArches[] = { __CUDA_ARCH_LIST__ };
#else
constexpr int kCoreCompiledArches[] = { 890, 1200 };
#endif

constexpr size_t kNumCoreCompiledArches =
    sizeof(kCoreCompiledArches) / sizeof(kCoreCompiledArches[0]);

#if defined(RAD_CUDA_HAS_SM120_PTX) && RAD_CUDA_HAS_SM120_PTX
constexpr bool kCoreHasSm120Ptx = true;
#else
constexpr bool kCoreHasSm120Ptx = false;
#endif

}  /* namespace */

extern "C" int rad_cuda_core_arch_supported(int major, int minor) {
    if (major <= 0 || minor < 0 || minor >= 10) return 0;
    const int sm = major * 100 + minor * 10;
    for (size_t i = 0; i < kNumCoreCompiledArches; ++i) {
        if (kCoreCompiledArches[i] == sm) return 1;
    }
    if (kCoreHasSm120Ptx && major >= 12) return 1;
    return 0;
}

extern "C" const char* rad_cuda_core_targets(void) {
    static char s_buf[256] = {};
    static bool s_init = []() {
        int uniq[32];
        size_t n_uniq = 0;
        for (size_t i = 0; i < kNumCoreCompiledArches; ++i) {
            const int a = kCoreCompiledArches[i];
            if (a < 100 || (a % 10) != 0) continue;
            bool seen = false;
            for (size_t j = 0; j < n_uniq; ++j) {
                if (uniq[j] == a) { seen = true; break; }
            }
            if (!seen && n_uniq < 32) {
                size_t pos = n_uniq;
                while (pos > 0 && uniq[pos - 1] > a) { uniq[pos] = uniq[pos - 1]; --pos; }
                uniq[pos] = a;
                ++n_uniq;
            }
        }
        size_t off = 0;
        auto append_tok = [&](const char* tok) {
            if (!tok || !tok[0]) return;
            const int w = std::snprintf(s_buf + off, sizeof(s_buf) - off, "%s%s",
                                        off ? " " : "", tok);
            if (w > 0) {
                const size_t avail = sizeof(s_buf) - 1 - off;
                off += (static_cast<size_t>(w) < avail) ? static_cast<size_t>(w) : avail;
            }
        };
        for (size_t i = 0; i < n_uniq; ++i) {
            char tok[32];
            std::snprintf(tok, sizeof tok, "sm_%d%d", uniq[i] / 100, (uniq[i] % 100) / 10);
            append_tok(tok);
        }
        if (kCoreHasSm120Ptx) append_tok("compute_120");
        return true;
    }();
    (void)s_init;
    return s_buf;
}
