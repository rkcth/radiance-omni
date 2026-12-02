/* advance.cu -- CUDA step advance & KV compaction kernels for NVIDIA Blackwell sm_120.
 *
 * Exact counterpart to core/sched/advance.hip, sharing core/sched/advance_impl.h.
 */
#include <cuda_runtime.h>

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
