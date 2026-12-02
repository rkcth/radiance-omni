/* bw_plugin.cpp -- plugin lifecycle and metadata for libbw (NVIDIA Blackwell sm_120).
 *
 * Pure host C++ (no CUDA headers), so metadata and schema inspection work even without CUDA.
 * Targets compute capability 12.0 ("sm_120"), serving both RTX PRO 6000 (96 GB, GB202) and
 * consumer RTX 5070 Ti (16 GB GDDR7, GB203).
 */
#include "bw_plugin.h"
#include "rad_abi_layout.h"

#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <sys/stat.h>

static const RadPluginInfo kBwInfo = {
    RAD_PLUGIN_KERNEL,
    "libbw",
    "0.1.0",
    "NVIDIA Blackwell (sm_120) CUDA kernel library: cuBLASLt BF16/FP16/F32/FP8 GEMMs, "
    "paged attention, RoPE, norms, activations (including Ripple lerp_sigmoid), IQR-trellis "
    "dequant/GEMM, sampler, and HATS/CAST v3+ steering kernels (RTX PRO 6000 & RTX 5070 Ti)",
    "sm_120",
};

extern "C" uint32_t rad_plugin_abi_version(void) { return RAD_ABI_VERSION; }
RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" const RadPluginInfo* rad_plugin_info(void) { return &kBwInfo; }

/* Decline machines that expose only non-NVIDIA accelerators (e.g., KFD-only hosts), without
 * initialising the CUDA runtime inside open(). Stay loadable when no accelerator is visible so
 * offline tools (`rad-schemas`, `ops_doc_check.sh`) can inspect schemas. */
extern "C" int rad_plugin_open(void) {
    struct stat st {};
    if (stat("/dev/nvidiactl", &st) == 0) return RAD_OK;
    /* No NVIDIA control device: decline if AMD KFD lists discrete GPUs. */
    DIR* d = opendir("/sys/class/kfd/kfd/topology/nodes");
    if (!d) return RAD_OK;
    bool has_amd_gpu = false;
    while (const dirent* e = readdir(d)) {
        if (e->d_name[0] == '.') continue;
        char path[256];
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
    bw_gemm_shutdown();
}

extern "C" void rad_plugin_freed(const void* base, int64_t bytes) {
    (void)base;
    (void)bytes;
}
