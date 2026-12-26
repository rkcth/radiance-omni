/* bw_plugin.cpp -- plugin lifecycle and metadata for libbw (NVIDIA Ada sm_89 & Blackwell sm_120).
 *
 * Derives its supported target list directly from nvcc's __CUDA_ARCH_LIST__ (bw_arch_caps.cu,
 * space-separated e.g. "sm_89 sm_120 compute_120"). Declines unsupported NVIDIA GPUs (e.g.,
 * sm_75 / sm_80 / sm_86 / sm_90 / sm_100) and discrete AMD KFD hosts cleanly in rad_plugin_open(),
 * while remaining loadable on GPU-free hosts so offline schema/doc verification tools
 * (`rad-schemas`, `ops_doc_check.sh`) work. Per-device arch enforcement also runs in
 * Registry::probe_plugin_device_() and validate_cuda_device_targets().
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

extern "C" uint32_t rad_plugin_abi_version(void) { return RAD_ABI_VERSION; }
RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" const RadPluginInfo* rad_plugin_info(void) {
    static const RadPluginInfo kBwInfo = {
        RAD_PLUGIN_KERNEL,
        "libbw",
        "0.1.0",
        "NVIDIA Ada Lovelace (sm_89) & Blackwell (sm_120) CUDA kernel library: cuBLASLt "
        "BF16/FP16/F32 GEMMs, paged attention (including Hadamard-rotated i6r/i4r KV), RoPE, "
        "norms, activations, EXL3/KTQ, IQR-V4, FP8/MXFP4, MoE, GDN, sampler, and HATS/CAST v3+ "
        "steering kernels",
        bw_build_target(),
    };
    return &kBwInfo;
}

extern "C" int rad_plugin_open(void) {
#if defined(RAD_HAVE_CUDA) && RAD_HAVE_CUDA
    /* Query compute capability via metadata-only cudaGetDeviceCount / cudaDeviceGetAttribute
     * (does not create a primary context). If NVIDIA GPUs are visible and NONE matches our
     * compiled architectures (bw_arch_supported), decline cleanly rather than failing later
     * with cudaErrorNoKernelImageForDevice. Per-selected-device enforcement runs at startup
     * in core/plugin/loader.cpp & core/device/cuda_device.cpp. */
    int n_cuda = 0;
    const cudaError_t ce = cudaGetDeviceCount(&n_cuda);
    if (ce == cudaSuccess && n_cuda > 0) {
        bool has_supported = false;
        for (int i = 0; i < n_cuda; ++i) {
            int major = 0, minor = 0;
            if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, i) == cudaSuccess &&
                cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, i) == cudaSuccess &&
                bw_arch_supported(major, minor) != 0) {
                has_supported = true;
                break;
            }
            (void)cudaGetLastError();
        }
        return has_supported ? RAD_OK : RAD_E_UNSUPPORTED;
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
