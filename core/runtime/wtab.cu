/* wtab.cu -- CUDA weight-table patch kernel (counterpart to core/runtime/wtab.hip). */
#include <cuda_runtime.h>

#include "device/device.h"
#include "wtab.h"

namespace {

__global__ void rad_wtab_patch_cuda(rad::WtabPatch p) {
    const uint32_t i = threadIdx.x;
    if (i < p.n) *p.dst[i] = p.val[i];
}

}  /* namespace */

extern "C" int rad_wtab_patch_launch(const rad::WtabPatch* p, void* stream) {
    if (!p || p->n == 0) return 0;
    (void)cudaGetLastError();
    rad_wtab_patch_cuda<<<1, 64, 0, static_cast<cudaStream_t>(stream)>>>(*p);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        rad::device_set_error("rad_wtab_patch_cuda: %s (%s)", cudaGetErrorString(e), cudaGetErrorName(e));
        return -1;
    }
    return 0;
}
