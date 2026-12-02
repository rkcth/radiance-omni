/* wtab.cu -- CUDA weight-table patch kernel (counterpart to core/runtime/wtab.hip). */
#include <cuda_runtime.h>

#include "wtab.h"

namespace {

__global__ void rad_wtab_patch_cuda(rad::WtabPatch p) {
    const uint32_t i = threadIdx.x;
    if (i < p.n) *p.dst[i] = p.val[i];
}

}  /* namespace */

extern "C" int rad_wtab_patch_launch(const rad::WtabPatch* p, void* stream) {
    if (!p || p->n == 0) return 0;
    rad_wtab_patch_cuda<<<1, 64, 0, static_cast<cudaStream_t>(stream)>>>(*p);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}
