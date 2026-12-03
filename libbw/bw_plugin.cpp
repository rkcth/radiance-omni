/* bw_plugin.cpp -- plugin lifecycle and metadata for libbw (NVIDIA Blackwell sm_120).
 *
 * Targets compute capability >= 12.0 ("sm_120"), serving both RTX PRO 6000 (96 GB, GB202) and
 * consumer RTX 5070 Ti (16 GB GDDR7, GB203). Declines non-Blackwell NVIDIA GPUs (e.g., sm_89 /
 * sm_90) and AMD-only hosts cleanly in rad_plugin_open(), while remaining loadable on GPU-free
 * hosts so offline schema/doc verification tools (`rad-schemas`, `ops_doc_check.sh`) work.
 */
#include "bw_plugin.h"
#include "rad_abi_layout.h"

#if defined(RAD_HAVE_CUDA) && RAD_HAVE_CUDA
#include <cuda_runtime_api.h>
#endif

#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <sys/stat.h>

static const RadPluginInfo kBwInfo = {
    RAD_PLUGIN_KERNEL,
    "libbw",
    "0.1.0",
    "NVIDIA Blackwell (sm_120) CUDA kernel library: cuBLASLt BF16/FP16/F32 GEMMs, "
    "paged attention, RoPE (neox/gptj/mrope/imrope/axial/head-ladder/YaRN), norms, "
    "activations (including Ripple lerp_sigmoid & act_mul), gather_rows, W4 dequant, "
    "sampler, and HATS/CAST v3+ steering kernels (RTX PRO 6000 & RTX 5070 Ti)",
    "sm_120",
};

extern "C" uint32_t rad_plugin_abi_version(void) { return RAD_ABI_VERSION; }
RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" const RadPluginInfo* rad_plugin_info(void) { return &kBwInfo; }

extern "C" int rad_plugin_open(void) {
#if defined(RAD_HAVE_CUDA) && RAD_HAVE_CUDA
    /* Query compute capability via metadata-only cudaGetDeviceCount / cudaDeviceGetAttribute
     * (does not create a primary context). If NVIDIA GPUs are visible and NONE is sm_120+
     * (major >= 12), decline cleanly rather than failing with cudaErrorNoKernelImageForDevice. */
    int n_cuda = 0;
    const cudaError_t ce = cudaGetDeviceCount(&n_cuda);
    if (ce == cudaSuccess && n_cuda > 0) {
        bool has_blackwell = false;
        for (int i = 0; i < n_cuda; ++i) {
            int major = 0;
            if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, i) == cudaSuccess &&
                major >= 12) {
                has_blackwell = true;
                break;
            }
            (void)cudaGetLastError();
        }
        return has_blackwell ? RAD_OK : RAD_E_UNSUPPORTED;
    }
    (void)cudaGetLastError();
#endif

    struct stat st {};
    if (stat("/dev/nvidiactl", &st) == 0) return RAD_OK;

    /* No NVIDIA control device: decline if AMD KFD lists discrete GPUs. */
    DIR* d = opendir("/sys/class/kfd/kfd/topology/nodes");
    if (!d) return RAD_OK;
    bool has_amd_gpu = false;
    while (const dirent* e = readdir(d)) {
        if (e->d_name[0] == '.') continue;
        char path[320];
        std::snprintf(path, sizeof path, "/sys/class/kfd/kfd/topology/nodes/%s/properties", e->d_name);
        FILE* f = std::fopen(path, "r");
        if (!f) continue;
        char key[64];
        unsigned long long v = 0;
        while (std::fscanf(f, "%63s %llu", key, &v) == 2) {
            if (std::strcmp(key, "gfx_target_version") == 0 && v != 0) {
                has_amd_gpu = true;
                break;
            }
        }
        std::fclose(f);
        if (has_amd_gpu) break;
    }
    closedir(d);
    return has_amd_gpu ? RAD_E_UNSUPPORTED : RAD_OK;
}

extern "C" void rad_plugin_close(void) {
    bw_ar_shutdown();
    bw_gemm_shutdown();
}

extern "C" void rad_plugin_freed(const void* base, int64_t bytes) {
    (void)base;
    (void)bytes;
}
