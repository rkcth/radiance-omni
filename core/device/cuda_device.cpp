/* cuda_device.cpp -- the NVIDIA CUDA device backend for Radiance.
 *
 * Implements the DeviceBackend vtable (core/device/device.h) over the CUDA Runtime API.
 *
 * Hardware coverage:
 *   - Dynamically queries cudaGetDeviceProperties, cudaDeviceGetAttribute, and cudaMemGetInfo.
 *   - Zero >16 GB VRAM assumptions and zero NVLink-required paths: supports BOTH workstation /
 *     server Blackwell RTX PRO 6000 (96 GB, GB202, sm_120) and consumer Blackwell RTX 5070 Ti
 *     (16 GB GDDR7, GB203, sm_120) cleanly under TP=1 + expert_tiered host-pool / dynamic KV
 *     budgeting as well as multi-GPU P2P topologies where supported by the driver.
 *   - Keeps tape_* = nullptr until Phase-2 per-stretch CUDA Graph sub-graph capture is implemented.
 *   - Clears sticky cudart error state on cudaErrorNotReady and inside cuda_fail so polling
 *     events never poison subsequent kernel launches.
 *
 * Compiles to nothing when RAD_HAVE_CUDA is 0, so core/CMakeLists.txt needs no source split.
 */
#include "device.h"

#if defined(RAD_HAVE_CUDA) && RAD_HAVE_CUDA

#include "../rad_internal.h"

#include <cuda.h>
#include <cuda_runtime.h>
#include <dlfcn.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <new>
#include <numeric>
#include <utility>
#include <vector>

namespace rad {
namespace {

int cuda_fail(cudaError_t e, const char* who) {
    /* Drain sticky cudart error state so a recovered error cannot poison a later launch. */
    (void)cudaGetLastError();
    device_set_error("%s: %s (%s)", who, cudaGetErrorString(e), cudaGetErrorName(e));
    switch (e) {
        case cudaErrorMemoryAllocation:      return RAD_E_NOMEM;
        case cudaErrorInvalidValue:
        case cudaErrorInvalidDevice:
        case cudaErrorInvalidResourceHandle: return RAD_E_INVAL;
        case cudaErrorNotSupported:          return RAD_E_UNSUPPORTED;
        default:                             return RAD_E_DEVICE;
    }
}

#define CUDA_TRY(call)                                                            \
    do { cudaError_t _e = (call);                                                 \
         if (_e != cudaSuccess) return cuda_fail(_e, #call); } while (0)

void cuda_note(cudaError_t e, const char* who) {
    if (e != cudaSuccess) {
        (void)cudaGetLastError();
        RAD_WARN("device(cuda): %s: %s", who, cudaGetErrorString(e));
    }
}
#define CUDA_NOTE(call) cuda_note((call), #call)

/* ------------------------------------------------------------------ devices */

int d_count(void) {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess) {
        (void)cudaGetLastError();
        return 0;
    }
    return n;
}

int d_set(int device) {
    CUDA_TRY(cudaSetDevice(device));
    return RAD_OK;
}

int d_integrated(int device) {
    int v = 0;
    if (cudaDeviceGetAttribute(&v, cudaDevAttrIntegrated, device) != cudaSuccess) {
        (void)cudaGetLastError();
        return 0;
    }
    return v;
}

/* Dashboard / HTTP telemetry must not enter the CUDA runtime or lazily bind a CUDA primary
 * context on HTTP threads (core/device/device.h:328-332). Without a sysfs/NVML out-of-band
 * reader, return RAD_E_UNSUPPORTED cleanly as specified by the vtable contract. */
int d_vram_used(int /*device*/, int64_t* /*out*/) {
    return RAD_E_UNSUPPORTED;
}

int d_props(int device, RadDeviceProps* out) {
    if (!out) return RAD_E_INVAL;
    cudaDeviceProp p {};
    CUDA_TRY(cudaGetDeviceProperties(&p, device));
    std::memset(out, 0, sizeof *out);

    std::snprintf(out->name, sizeof out->name, "%.*s",
                  static_cast<int>(sizeof out->name) - 1, p.name);
    /* Canonical SM architecture string matched against kernel plugin build_target ("sm_120"). */
    std::snprintf(out->arch, sizeof out->arch, "sm_%d%d", p.major, p.minor);

    out->device_id       = device;
    out->n_cu            = p.multiProcessorCount;
    out->warp_size       = p.warpSize;
    out->vram_bytes      = static_cast<int64_t>(p.totalGlobalMem);
    out->lds_bytes       = static_cast<int64_t>(p.sharedMemPerBlock);
    out->is_host_backend = 0;
    out->unified         = d_integrated(device);

    /* Dynamically query live free/total VRAM via cudaMemGetInfo so 16 GB consumer cards
     * (RTX 5070 Ti) and 96 GB workstation cards (RTX PRO 6000) both receive exact budgets.
     * Never silently fall back to querying another device if switching fails. */
    int prev = -1;
    const bool have_prev = (cudaGetDevice(&prev) == cudaSuccess);
    if (!have_prev) (void)cudaGetLastError();
    const bool need_move = (!have_prev || prev != device);
    if (need_move) CUDA_TRY(cudaSetDevice(device));

    size_t freeb = 0, totalb = 0;
    const cudaError_t me = cudaMemGetInfo(&freeb, &totalb);
    if (need_move && have_prev) CUDA_NOTE(cudaSetDevice(prev));
    if (me != cudaSuccess) return cuda_fail(me, "cudaMemGetInfo");

    out->vram_free = static_cast<int64_t>(freeb);
    if (totalb > 0) out->vram_bytes = static_cast<int64_t>(totalb);

    /* P2P discovery: never assumes NVLink; single-GPU TP=1 cleanly reports supports_p2p = 0. */
    const int n = d_count();
    for (int i = 0; i < n && !out->supports_p2p; ++i) {
        if (i == device) continue;
        int can = 0;
        if (cudaDeviceCanAccessPeer(&can, device, i) == cudaSuccess && can) {
            out->supports_p2p = 1;
        } else {
            (void)cudaGetLastError();
        }
    }
    return RAD_OK;
}

int d_peer_access(int self, int peer) {
    if (self == peer) return 1;
    int can = 0;
    CUDA_TRY(cudaDeviceCanAccessPeer(&can, self, peer));
    return can ? 1 : 0;
}

int vmm_on_peer_enabled(int self, int peer);

int d_enable_peer(int self, int peer) {
    if (self == peer) return RAD_OK;
    int can = 0;
    CUDA_TRY(cudaDeviceCanAccessPeer(&can, self, peer));
    if (!can) {
        device_set_error("rad_dev_enable_peer(%d, %d): CUDA driver reports no direct P2P path",
                         self, peer);
        return RAD_E_UNSUPPORTED;
    }
    int prev = 0;
    CUDA_TRY(cudaGetDevice(&prev));
    CUDA_TRY(cudaSetDevice(self));
    cudaError_t e = cudaDeviceEnablePeerAccess(peer, 0);
    if (e == cudaErrorPeerAccessAlreadyEnabled) (void)cudaGetLastError();
    CUDA_NOTE(cudaSetDevice(prev));
    if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled)
        return cuda_fail(e, "cudaDeviceEnablePeerAccess");
    return vmm_on_peer_enabled(self, peer);
}

int d_pci_address(int device, char* out, int cap) {
    if (!out || cap <= 0) return RAD_E_INVAL;
    char bus[64] = { 0 };
    CUDA_TRY(cudaDeviceGetPCIBusId(bus, static_cast<int>(sizeof bus), device));
    unsigned dom = 0, b = 0, d = 0, f = 0;
    if (std::sscanf(bus, "%x:%x:%x.%x", &dom, &b, &d, &f) != 4) {
        device_set_error("cudaDeviceGetPCIBusId(%d): '%s' is not a PCI address", device, bus);
        return RAD_E_IO;
    }
    std::snprintf(out, static_cast<size_t>(cap), "%04x:%02x:%02x.%x", dom, b, d, f);
    return RAD_OK;
}

int d_runtime_version(char* out, int cap) {
    if (!out || cap <= 0) return RAD_E_INVAL;
    int v = 0;
    CUDA_TRY(cudaRuntimeGetVersion(&v));
    std::snprintf(out, static_cast<size_t>(cap), "CUDA %d.%d", v / 1000, (v % 1000) / 10);
    return RAD_OK;
}

int d_dma_lane(int device, char* out, int cap) {
    if (!out || cap <= 0) return RAD_E_INVAL;
    int engines = 0;
    if (cudaDeviceGetAttribute(&engines, cudaDevAttrAsyncEngineCount, device) != cudaSuccess) {
        (void)cudaGetLastError();
        engines = 1;
    }
    std::snprintf(out, static_cast<size_t>(cap), "CUDA async copy engine(s): %d", engines);
    return RAD_OK;
}

/* ------------------------------------------------------------------ memory */

void* d_alloc(int64_t bytes, int kind) {
    if (bytes <= 0) {
        device_set_error("rad_dev_alloc(%lld): size must be positive", (long long)bytes);
        return nullptr;
    }
    void* p = nullptr;
    cudaError_t e = cudaSuccess;
    switch (kind) {
        case RAD_MEM_DEVICE:
            e = cudaMalloc(&p, static_cast<size_t>(bytes));
            break;
        case RAD_MEM_HOST_PINNED:
            e = cudaMallocHost(&p, static_cast<size_t>(bytes));
            break;
        case RAD_MEM_HOST_MAPPED:
            e = cudaHostAlloc(&p, static_cast<size_t>(bytes),
                              cudaHostAllocMapped | cudaHostAllocPortable);
            break;
        case RAD_MEM_HOST: {
            const size_t aligned = static_cast<size_t>((bytes + 4095) / 4096 * 4096);
            if (posix_memalign(&p, 4096, aligned) != 0) p = nullptr;
            if (!p) e = cudaErrorMemoryAllocation;
            break;
        }
        default:
            device_set_error("rad_dev_alloc: unknown memory kind %d", kind);
            return nullptr;
    }
    if (e != cudaSuccess || !p) {
        cuda_fail(e == cudaSuccess ? cudaErrorMemoryAllocation : e, "rad_dev_alloc");
        return nullptr;
    }
    return p;
}

void d_free(void* p, int kind) {
    if (!p) return;
    switch (kind) {
        case RAD_MEM_DEVICE:
            CUDA_NOTE(cudaFree(p));
            break;
        case RAD_MEM_HOST_PINNED:
        case RAD_MEM_HOST_MAPPED:
            CUDA_NOTE(cudaFreeHost(p));
            break;
        case RAD_MEM_HOST:
            std::free(p);
            break;
        default:
            RAD_WARN("device(cuda): rad_dev_free(%p): unknown kind %d", p, kind);
            break;
    }
}

void* d_host_ptr(void* p) {
    if (!p) return nullptr;
    cudaPointerAttributes a {};
    if (cudaPointerGetAttributes(&a, p) != cudaSuccess) {
        (void)cudaGetLastError();
        return nullptr;
    }
    if (a.type == cudaMemoryTypeUnregistered) return p;
    return a.hostPointer;
}

void* d_device_ptr(void* p) {
    if (!p) return nullptr;
    cudaPointerAttributes a {};
    if (cudaPointerGetAttributes(&a, p) == cudaSuccess && a.devicePointer) return a.devicePointer;
    (void)cudaGetLastError();
    void* d = nullptr;
    if (cudaHostGetDevicePointer(&d, p, 0) == cudaSuccess) return d;
    (void)cudaGetLastError();
    return nullptr;
}

/* ------------------------------------------------------------------ streams & events */

struct CudaEvent {
    cudaEvent_t ev    = nullptr;
    unsigned    flags = 0;
};

int d_stream_create(RadStream* out, int high_priority) {
    if (!out) return RAD_E_INVAL;
    cudaStream_t s = nullptr;
    if (high_priority) {
        int least = 0, greatest = 0;
        if (cudaDeviceGetStreamPriorityRange(&least, &greatest) == cudaSuccess && greatest < least) {
            CUDA_TRY(cudaStreamCreateWithPriority(&s, cudaStreamNonBlocking, greatest));
            *out = reinterpret_cast<RadStream>(s);
            return RAD_OK;
        }
        (void)cudaGetLastError();
    }
    CUDA_TRY(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    *out = reinterpret_cast<RadStream>(s);
    return RAD_OK;
}

void d_stream_destroy(RadStream s) {
    if (!s) return;
    CUDA_NOTE(cudaStreamDestroy(reinterpret_cast<cudaStream_t>(s)));
}

int d_stream_sync(RadStream s) {
    if (!s) {
        device_set_error("rad_stream_sync: null stream");
        return RAD_E_INVAL;
    }
    CUDA_TRY(cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(s)));
    return RAD_OK;
}

int d_event_create(RadEvent* out, unsigned flags) {
    if (!out) return RAD_E_INVAL;
    /* Keep timing enabled so rad_event_elapsed_ms works whenever callers measure spans;
     * use blocking sync when RAD_EVENT_HOST_WAIT is requested so host waits do not spin. */
    const unsigned cflags = (flags & RAD_EVENT_HOST_WAIT) ? cudaEventBlockingSync : cudaEventDefault;
    cudaEvent_t ev = nullptr;
    CUDA_TRY(cudaEventCreateWithFlags(&ev, cflags));
    auto* wrap = new (std::nothrow) CudaEvent{ ev, flags };
    if (!wrap) {
        CUDA_NOTE(cudaEventDestroy(ev));
        return RAD_E_NOMEM;
    }
    *out = static_cast<RadEvent>(wrap);
    return RAD_OK;
}

void d_event_destroy(RadEvent e) {
    if (!e) return;
    auto* wrap = static_cast<CudaEvent*>(e);
    if (wrap->ev) CUDA_NOTE(cudaEventDestroy(wrap->ev));
    delete wrap;
}

int d_event_record(RadEvent e, RadStream s) {
    if (!e || !s) return RAD_E_INVAL;
    auto* wrap = static_cast<CudaEvent*>(e);
    CUDA_TRY(cudaEventRecord(wrap->ev, reinterpret_cast<cudaStream_t>(s)));
    return RAD_OK;
}

int d_event_wait(RadStream s, RadEvent e) {
    if (!e || !s) return RAD_E_INVAL;
    auto* wrap = static_cast<CudaEvent*>(e);
    CUDA_TRY(cudaStreamWaitEvent(reinterpret_cast<cudaStream_t>(s), wrap->ev, 0));
    return RAD_OK;
}

int d_event_query(RadEvent e) {
    if (!e) return RAD_E_INVAL;
    auto* wrap = static_cast<CudaEvent*>(e);
    cudaError_t err = cudaEventQuery(wrap->ev);
    if (err == cudaSuccess) return 1;
    if (err == cudaErrorNotReady) {
        /* CRITICAL: cudaEventQuery sets the thread's sticky last-error slot to cudaErrorNotReady;
         * drain it immediately so subsequent kernel launch checks (cudaGetLastError) never see it. */
        (void)cudaGetLastError();
        return 0;
    }
    return cuda_fail(err, "cudaEventQuery");
}

int d_event_sync(RadEvent e) {
    if (!e) return RAD_E_INVAL;
    auto* wrap = static_cast<CudaEvent*>(e);
    /* Contract (core/device/device.h:32-33, host.cpp:562-565): refuse host sync on events
     * created without RAD_EVENT_HOST_WAIT. */
    if (!(wrap->flags & RAD_EVENT_HOST_WAIT)) {
        device_set_error("rad_event_sync: event was created without RAD_EVENT_HOST_WAIT");
        return RAD_E_INVAL;
    }
    CUDA_TRY(cudaEventSynchronize(wrap->ev));
    return RAD_OK;
}

int d_event_elapsed_ms(RadEvent a, RadEvent b, float* out) {
    if (!a || !b || !out) return RAD_E_INVAL;
    auto* wa = static_cast<CudaEvent*>(a);
    auto* wb = static_cast<CudaEvent*>(b);
    CUDA_TRY(cudaEventElapsedTime(out, wa->ev, wb->ev));
    return RAD_OK;
}

void d_host_wrote(void) {
    std::atomic_thread_fence(std::memory_order_seq_cst);
}

/* ------------------------------------------------------------------ copies & fills */

int d_memcpy_async(void* dst, const void* src, int64_t bytes, RadStream s) {
    if (!s) {
        device_set_error("rad_memcpy_async: null stream");
        return RAD_E_INVAL;
    }
    if (bytes == 0) return RAD_OK;
    if (!dst || !src || bytes < 0) {
        device_set_error("rad_memcpy_async: invalid arguments");
        return RAD_E_INVAL;
    }
    if (dst == src) return RAD_OK;
    CUDA_TRY(cudaMemcpyAsync(dst, src, static_cast<size_t>(bytes), cudaMemcpyDefault,
                             reinterpret_cast<cudaStream_t>(s)));
    return RAD_OK;
}

int d_memcpy_2d_async(void* dst, int64_t dpitch, const void* src, int64_t spitch,
                      int64_t width, int64_t height, RadStream s) {
    if (!s) {
        device_set_error("rad_memcpy_2d_async: null stream");
        return RAD_E_INVAL;
    }
    if (width < 0 || height < 0 || dpitch < width || spitch < width) {
        device_set_error("rad_memcpy_2d_async: invalid pitches/dims (dp=%lld sp=%lld w=%lld h=%lld)",
                         (long long)dpitch, (long long)spitch, (long long)width, (long long)height);
        return RAD_E_INVAL;
    }
    if (width == 0 || height == 0) return RAD_OK;
    if (!dst || !src) {
        device_set_error("rad_memcpy_2d_async: null pointer");
        return RAD_E_INVAL;
    }
    CUDA_TRY(cudaMemcpy2DAsync(dst, static_cast<size_t>(dpitch),
                               src, static_cast<size_t>(spitch),
                               static_cast<size_t>(width), static_cast<size_t>(height),
                               cudaMemcpyDefault, reinterpret_cast<cudaStream_t>(s)));
    return RAD_OK;
}

struct CudaHostMemsetArgs {
    void*  dst;
    int    value;
    size_t bytes;
};

static void CUDART_CB cuda_host_memset_cb(void* userdata) {
    auto* req = static_cast<CudaHostMemsetArgs*>(userdata);
    if (req) {
        std::memset(req->dst, req->value & 0xFF, req->bytes);
        delete req;
    }
}

int d_memset_async(void* dst, int value, int64_t bytes, RadStream s) {
    if (!s) {
        device_set_error("rad_memset_async: null stream");
        return RAD_E_INVAL;
    }
    if (bytes == 0) return RAD_OK;
    if (!dst || bytes < 0) {
        device_set_error("rad_memset_async: invalid arguments");
        return RAD_E_INVAL;
    }
    cudaStream_t cs = reinterpret_cast<cudaStream_t>(s);
    cudaPointerAttributes attr {};
    cudaError_t err = cudaPointerGetAttributes(&attr, dst);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        device_set_error("rad_memset_async: destination must be device-accessible memory");
        return RAD_E_UNSUPPORTED;
    }
    if (attr.type == cudaMemoryTypeDevice || attr.type == cudaMemoryTypeManaged) {
        CUDA_TRY(cudaMemsetAsync(dst, value & 0xFF, static_cast<size_t>(bytes), cs));
        return RAD_OK;
    }
    if (attr.type == cudaMemoryTypeHost) {
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(cs, &cap_st) == cudaSuccess && cap_st != cudaStreamCaptureStatusNone) {
            device_set_error("rad_memset_async: host-pinned memset is not supported during CUDA stream capture");
            return RAD_E_UNSUPPORTED;
        }
        /* CUDA cudaMemsetAsync only accepts device/managed pointers; run memset in-stream via
         * cudaLaunchHostFunc for RAD_MEM_HOST_PINNED / RAD_MEM_HOST_MAPPED (device.h Contract 1). */
        auto* req = new (std::nothrow) CudaHostMemsetArgs { dst, value & 0xFF, static_cast<size_t>(bytes) };
        if (!req) return RAD_E_NOMEM;
        cudaError_t ce = cudaLaunchHostFunc(cs, cuda_host_memset_cb, req);
        if (ce != cudaSuccess) {
            delete req;
            return cuda_fail(ce, "cudaLaunchHostFunc(memset)");
        }
        return RAD_OK;
    }
    device_set_error("rad_memset_async: destination must be device-accessible memory");
    return RAD_E_UNSUPPORTED;
}

int d_memcpy_ranges_async(void* dst, const void* src, int64_t prefix,
                          const RadCopyRange* ranges, int n, RadStream s) {
    if (!s || !dst || !src || prefix < 0 || (prefix & 15) != 0 || n < 0 || (n > 0 && !ranges)) {
        device_set_error("rad_memcpy_ranges_async: invalid arguments (prefix=%lld n=%d)",
                         (long long)prefix, n);
        return RAD_E_INVAL;
    }
    if (prefix == 0 && n == 0) return RAD_OK;
    if (((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) & 15u) != 0u) {
        device_set_error("rad_memcpy_ranges_async(%p <- %p): both bases must be 16-byte aligned",
                         dst, src);
        return RAD_E_UNSUPPORTED;
    }
    for (int i = 0; i < n; ++i) {
        if (ranges[i].src < 0 || ranges[i].dst < 0 || ranges[i].bytes < 0 ||
            (ranges[i].src & 3) || (ranges[i].dst & 3) || (ranges[i].bytes & 3)) {
            device_set_error("rad_memcpy_ranges_async: unaligned/negative range %d", i);
            return RAD_E_INVAL;
        }
    }
    cudaStream_t cs = reinterpret_cast<cudaStream_t>(s);
    if (prefix > 0) {
        CUDA_TRY(cudaMemcpyAsync(dst, src, static_cast<size_t>(prefix), cudaMemcpyDefault, cs));
    }
    const auto* sb = static_cast<const uint8_t*>(src);
    auto*       db = static_cast<uint8_t*>(dst);
    for (int i = 0; i < n; ++i) {
        if (ranges[i].bytes == 0) continue;
        CUDA_TRY(cudaMemcpyAsync(db + ranges[i].dst, sb + ranges[i].src,
                                 static_cast<size_t>(ranges[i].bytes), cudaMemcpyDefault, cs));
    }
    return RAD_OK;
}

int d_memcpy_list_async(const RadCopySeg* segs, int n, unsigned /*flags*/, RadStream s) {
    if (!s) {
        device_set_error("rad_memcpy_list_async: null stream");
        return RAD_E_INVAL;
    }
    if (n < 0 || (n > 0 && !segs)) {
        device_set_error("rad_memcpy_list_async: invalid arguments");
        return RAD_E_INVAL;
    }
    if (n == 0) return RAD_OK;
    cudaStream_t cs = reinterpret_cast<cudaStream_t>(s);
    for (int i = 0; i < n; ++i) {
        if (segs[i].bytes < 0) return RAD_E_INVAL;
        if (segs[i].bytes == 0 || segs[i].dst == segs[i].src) continue;
        if (!segs[i].dst || !segs[i].src) return RAD_E_INVAL;
        CUDA_TRY(cudaMemcpyAsync(segs[i].dst, segs[i].src,
                                 static_cast<size_t>(segs[i].bytes), cudaMemcpyDefault, cs));
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ Elastic VMem (CUDA Driver VMM)
 *
 * Loaded dynamically from libcuda.so.1 so build containers without an NVIDIA driver link cleanly
 * while runtime environments (RTX PRO 6000 96 GB & RTX 5070 Ti 16 GB) get full cuMemCreate /
 * cuMemAddressReserve / cuMemMap / cuMemSetAccess slab lending. */

struct CudaVmmApi {
    CUresult (*init)(unsigned int) = nullptr;
    CUresult (*device_get)(CUdevice*, int) = nullptr;
    CUresult (*device_get_attr)(int*, CUdevice_attribute, CUdevice) = nullptr;
    CUresult (*mem_get_granularity)(size_t*, const CUmemAllocationProp*, CUmemAllocationGranularity_flags) = nullptr;
    CUresult (*mem_addr_reserve)(CUdeviceptr*, size_t, size_t, CUdeviceptr, unsigned long long) = nullptr;
    CUresult (*mem_addr_free)(CUdeviceptr, size_t) = nullptr;
    CUresult (*mem_create)(CUmemGenericAllocationHandle*, size_t, const CUmemAllocationProp*, unsigned long long) = nullptr;
    CUresult (*mem_map)(CUdeviceptr, size_t, size_t, CUmemGenericAllocationHandle, unsigned long long) = nullptr;
    CUresult (*mem_unmap)(CUdeviceptr, size_t) = nullptr;
    CUresult (*mem_release)(CUmemGenericAllocationHandle) = nullptr;
    CUresult (*mem_set_access)(CUdeviceptr, size_t, const CUmemAccessDesc*, size_t) = nullptr;
    CUresult (*primary_ctx_retain)(CUcontext*, CUdevice) = nullptr;
    CUresult (*get_error_string)(CUresult, const char**) = nullptr;
    std::atomic<bool> ready { false };
};

CudaVmmApi     g_vmm;
std::once_flag g_vmm_once;

struct CudaVRes {
    uintptr_t base;
    uintptr_t end;
    int       dev;
};

struct CudaVMap {
    CUmemGenericAllocationHandle handle;
    int64_t                      bytes;
    int                          dev;
};

constexpr int kVmmMaxDevs = 64;

/* Leaky heap singleton avoids static-destruction-order hazards at process exit. */
struct VmmState {
    std::mutex                                    mu;
    std::vector<CudaVRes>                         vres;
    std::map<uintptr_t, CudaVMap>                 vmaps;
    std::array<std::atomic<int64_t>, kVmmMaxDevs> gran_cache;
    std::array<std::atomic<bool>, kVmmMaxDevs>    ctx_retained;
    std::array<uint64_t, kVmmMaxDevs>             peer_mask;

    VmmState() {
        for (auto& g : gran_cache) g.store(-1, std::memory_order_relaxed);
        for (auto& c : ctx_retained) c.store(false, std::memory_order_relaxed);
        peer_mask.fill(0);
    }
};

VmmState& vmm_state() {
    static VmmState* s = new VmmState();
    return *s;
}

bool ensure_cuda_vmm() {
    std::call_once(g_vmm_once, [] {
        void* lib = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (!lib) lib = dlopen("libcuda.so", RTLD_LAZY | RTLD_LOCAL);
        if (!lib) return;
        auto load = [&](auto& fn, const char* name) -> bool {
            fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(dlsym(lib, name));
            return fn != nullptr;
        };
        const bool ok =
            load(g_vmm.init,                "cuInit") &&
            load(g_vmm.device_get,          "cuDeviceGet") &&
            load(g_vmm.device_get_attr,     "cuDeviceGetAttribute") &&
            load(g_vmm.mem_get_granularity, "cuMemGetAllocationGranularity") &&
            load(g_vmm.mem_addr_reserve,    "cuMemAddressReserve") &&
            load(g_vmm.mem_addr_free,       "cuMemAddressFree") &&
            load(g_vmm.mem_create,          "cuMemCreate") &&
            load(g_vmm.mem_map,             "cuMemMap") &&
            load(g_vmm.mem_unmap,           "cuMemUnmap") &&
            load(g_vmm.mem_release,         "cuMemRelease") &&
            load(g_vmm.mem_set_access,      "cuMemSetAccess");
        (void)load(g_vmm.primary_ctx_retain, "cuDevicePrimaryCtxRetain");
        (void)load(g_vmm.get_error_string,   "cuGetErrorString");
        if (!ok) return;
        if (g_vmm.init(0) != CUDA_SUCCESS) return;
        g_vmm.ready.store(true, std::memory_order_release);
    });
    return g_vmm.ready.load(std::memory_order_acquire);
}

bool ensure_vmm_primary_ctx(int dev) {
    if (dev < 0 || dev >= kVmmMaxDevs) return false;
    VmmState& st = vmm_state();
    if (st.ctx_retained[static_cast<size_t>(dev)].load(std::memory_order_acquire)) return true;
    if (!ensure_cuda_vmm()) return false;
    CUdevice cu_dev = 0;
    if (g_vmm.device_get(&cu_dev, dev) != CUDA_SUCCESS) return false;
    if (g_vmm.primary_ctx_retain) {
        CUcontext ctx = nullptr;
        if (g_vmm.primary_ctx_retain(&ctx, cu_dev) != CUDA_SUCCESS) return false;
    } else {
        int prev = 0;
        const bool had_prev = (cudaGetDevice(&prev) == cudaSuccess);
        if (!had_prev) (void)cudaGetLastError();
        if (cudaSetDevice(dev) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        if (had_prev && prev != dev) (void)cudaSetDevice(prev);
    }
    st.ctx_retained[static_cast<size_t>(dev)].store(true, std::memory_order_release);
    return true;
}

int cu_fail(CUresult r, const char* who) {
    const char* msg = "CUDA driver error";
    if (g_vmm.get_error_string) (void)g_vmm.get_error_string(r, &msg);
    device_set_error("%s: %s (%d)", who, msg ? msg : "unknown", static_cast<int>(r));
    if (r == CUDA_ERROR_OUT_OF_MEMORY) return RAD_E_NOMEM;
    if (r == CUDA_ERROR_INVALID_VALUE || r == CUDA_ERROR_INVALID_DEVICE) return RAD_E_INVAL;
    if (r == CUDA_ERROR_NOT_SUPPORTED) return RAD_E_UNSUPPORTED;
    return RAD_E_DEVICE;
}

bool vmm_range_ok(const void* addr, int64_t bytes, uintptr_t* lo_out, uintptr_t* hi_out) {
    if (!addr || bytes <= 0) return false;
    const uintptr_t lo = reinterpret_cast<uintptr_t>(addr);
    const uint64_t  u  = static_cast<uint64_t>(bytes);
    if (u > static_cast<uint64_t>(UINTPTR_MAX - lo)) return false;
    *lo_out = lo;
    *hi_out = lo + static_cast<uintptr_t>(u);
    return true;
}

int vmm_find_res_locked(const VmmState& st, uintptr_t lo, uintptr_t hi) {
    for (const auto& r : st.vres) {
        if (lo >= r.base && hi <= r.end) return r.dev;
    }
    return -1;
}

bool vmm_has_overlap_locked(const VmmState& st, uintptr_t lo, uintptr_t hi) {
    auto it = st.vmaps.lower_bound(lo);
    if (it != st.vmaps.end() && it->first < hi) return true;
    if (it != st.vmaps.begin()) {
        auto prev = std::prev(it);
        if (prev->first + static_cast<uintptr_t>(prev->second.bytes) > lo) return true;
    }
    return false;
}

CUresult vmm_set_access_locked(const VmmState& st, uintptr_t lo, size_t bytes, int owner_dev) {
    CUmemAccessDesc acc[kVmmMaxDevs];
    size_t n_acc = 0;
    acc[n_acc].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    acc[n_acc].location.id   = owner_dev;
    acc[n_acc].flags         = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    ++n_acc;
    if (owner_dev >= 0 && owner_dev < kVmmMaxDevs) {
        uint64_t mask = st.peer_mask[static_cast<size_t>(owner_dev)];
        for (int p = 0; p < kVmmMaxDevs && mask; ++p) {
            if ((mask & (1ull << p)) && p != owner_dev) {
                acc[n_acc].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                acc[n_acc].location.id   = p;
                acc[n_acc].flags         = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                ++n_acc;
            }
            mask &= ~(1ull << p);
        }
    }
    return g_vmm.mem_set_access(static_cast<CUdeviceptr>(lo), bytes, acc, n_acc);
}

int64_t vmm_granularity_for(int dev) {
    if (dev < 0 || dev >= kVmmMaxDevs || !ensure_cuda_vmm()) return 0;
    VmmState& st = vmm_state();
    const int64_t cached = st.gran_cache[static_cast<size_t>(dev)].load(std::memory_order_acquire);
    if (cached >= 0) return cached;

    CUdevice cu_dev = 0;
    int vmm_ok = 0;
    if (g_vmm.device_get(&cu_dev, dev) != CUDA_SUCCESS ||
        g_vmm.device_get_attr(&vmm_ok, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, cu_dev) != CUDA_SUCCESS ||
        !vmm_ok) {
        st.gran_cache[static_cast<size_t>(dev)].store(0, std::memory_order_release);
        return 0;
    }
    CUmemAllocationProp prop {};
    prop.type          = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id   = dev;
    size_t gran = 0;
    if (g_vmm.mem_get_granularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS ||
        gran == 0 || gran > static_cast<size_t>(INT64_MAX)) {
        st.gran_cache[static_cast<size_t>(dev)].store(0, std::memory_order_release);
        return 0;
    }
    const int64_t g = static_cast<int64_t>(gran);
    const int64_t pool_align = static_cast<int64_t>(RAD_ALIGN_POOL);
    const int64_t div = std::gcd(g, pool_align);
    const int64_t mult = pool_align / div;
    if (g > INT64_MAX / mult) {
        st.gran_cache[static_cast<size_t>(dev)].store(0, std::memory_order_release);
        return 0;
    }
    const int64_t result = g * mult;
    st.gran_cache[static_cast<size_t>(dev)].store(result, std::memory_order_release);
    return result;
}

int vmm_on_peer_enabled(int self, int peer) {
    if (self < 0 || self >= kVmmMaxDevs || peer < 0 || peer >= kVmmMaxDevs || self == peer) return RAD_OK;
    if (vmm_granularity_for(self) <= 0) {
        VmmState& st = vmm_state();
        std::lock_guard<std::mutex> lk(st.mu);
        for (const auto& kv : st.vmaps) {
            if (kv.second.dev == peer) {
                device_set_error("rad_dev_enable_peer(%d, %d): device %d does not support VMM peer access",
                                 self, peer, self);
                return RAD_E_UNSUPPORTED;
            }
        }
        return RAD_OK;
    }
    if (!ensure_vmm_primary_ctx(self)) {
        device_set_error("rad_dev_enable_peer(%d, %d): failed to retain primary context on device %d",
                         self, peer, self);
        return RAD_E_DEVICE;
    }
    VmmState& st = vmm_state();
    std::lock_guard<std::mutex> lk(st.mu);
    const uint64_t old_mask = st.peer_mask[static_cast<size_t>(peer)];
    if ((old_mask & (1ull << self)) != 0u) return RAD_OK;
    st.peer_mask[static_cast<size_t>(peer)] = old_mask | (1ull << self);
    std::vector<std::pair<uintptr_t, size_t>> updated;
    for (const auto& kv : st.vmaps) {
        if (kv.second.dev == peer) {
            const CUresult r = vmm_set_access_locked(st, kv.first, static_cast<size_t>(kv.second.bytes), peer);
            if (r != CUDA_SUCCESS) {
                st.peer_mask[static_cast<size_t>(peer)] = old_mask;
                CUmemAccessDesc revoke {};
                revoke.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                revoke.location.id   = self;
                revoke.flags         = CU_MEM_ACCESS_FLAGS_PROT_NONE;
                for (const auto& u : updated) {
                    const CUresult rr = g_vmm.mem_set_access(static_cast<CUdeviceptr>(u.first), u.second, &revoke, 1);
                    if (rr != CUDA_SUCCESS) {
                        std::fprintf(stderr, "radiance: cuda vmm peer rollback revoke failed (CUresult=%d)\n",
                                     static_cast<int>(rr));
                    }
                }
                return cu_fail(r, "cuMemSetAccess(peer)");
            }
            updated.push_back({ kv.first, static_cast<size_t>(kv.second.bytes) });
        }
    }
    return RAD_OK;
}

int64_t d_vmem_granularity(void) {
    if (!ensure_cuda_vmm()) return 0;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kVmmMaxDevs) {
        (void)cudaGetLastError();
        return 0;
    }
    return vmm_granularity_for(dev);
}

void* d_vmem_reserve(int64_t bytes, int64_t align) {
    if (bytes <= 0 || align < 0 || !ensure_cuda_vmm()) return nullptr;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kVmmMaxDevs) {
        (void)cudaGetLastError();
        device_set_error("vmem_reserve(%lld): no active CUDA device", (long long)bytes);
        return nullptr;
    }
    const int64_t gran = vmm_granularity_for(dev);
    if (gran <= 0 || (bytes % gran) != 0) {
        device_set_error("vmem_reserve(%lld): bytes must be a multiple of granularity %lld",
                         (long long)bytes, (long long)gran);
        return nullptr;
    }
    if (!ensure_vmm_primary_ctx(dev)) {
        device_set_error("vmem_reserve(%lld): failed to retain CUDA primary context on device %d",
                         (long long)bytes, dev);
        return nullptr;
    }
    /* CUDA cuMemAddressReserve requires alignment to be a power-of-two multiple of gran. */
    size_t al = static_cast<size_t>(gran);
    if (align > 0) {
        uint64_t a = static_cast<uint64_t>(align);
        if ((a & (a - 1u)) != 0u) {
            device_set_error("vmem_reserve(%lld): non-power-of-two align %lld", (long long)bytes, (long long)align);
            return nullptr;
        }
        if (a < static_cast<uint64_t>(gran)) a = static_cast<uint64_t>(gran);
        al = static_cast<size_t>(a);
    }
    VmmState& st = vmm_state();
    std::lock_guard<std::mutex> lk(st.mu);
    CUdeviceptr ptr = 0;
    const CUresult r = g_vmm.mem_addr_reserve(&ptr, static_cast<size_t>(bytes), al, 0, 0);
    if (r != CUDA_SUCCESS || ptr == 0) {
        (void)cu_fail(r, "cuMemAddressReserve");
        return nullptr;
    }
    const uintptr_t base = static_cast<uintptr_t>(ptr);
    try {
        st.vres.push_back(CudaVRes{ base, base + static_cast<uintptr_t>(bytes), dev });
    } catch (const std::bad_alloc&) {
        (void)g_vmm.mem_addr_free(ptr, static_cast<size_t>(bytes));
        device_set_error("vmem_reserve(%lld): host OOM tracking reservation", (long long)bytes);
        return nullptr;
    }
    return reinterpret_cast<void*>(base);
}

void d_vmem_release(void* base, int64_t bytes) {
    uintptr_t lo = 0, hi = 0;
    if (!vmm_range_ok(base, bytes, &lo, &hi) || !ensure_cuda_vmm()) return;
    VmmState& st = vmm_state();
    std::lock_guard<std::mutex> lk(st.mu);
    size_t res_idx = st.vres.size();
    for (size_t i = 0; i < st.vres.size(); ++i) {
        if (st.vres[i].base == lo && st.vres[i].end == hi) {
            res_idx = i;
            break;
        }
    }
    if (res_idx == st.vres.size()) {
        RAD_WARN("device(cuda): vmem_release(%p, %lld) does not match any live reservation",
                 base, (long long)bytes);
        return;
    }
    /* Defensively unmap & release any lingering committed ranges inside [lo, hi). */
    auto it = st.vmaps.lower_bound(lo);
    while (it != st.vmaps.end() && it->first < hi) {
        const CUresult ur = g_vmm.mem_unmap(static_cast<CUdeviceptr>(it->first),
                                            static_cast<size_t>(it->second.bytes));
        if (ur == CUDA_SUCCESS) {
            (void)g_vmm.mem_release(it->second.handle);
            it = st.vmaps.erase(it);
        } else {
            RAD_WARN("device(cuda): vmem_release cleanup cuMemUnmap(%p, %lld) failed (%d)",
                     reinterpret_cast<void*>(it->first), (long long)it->second.bytes, static_cast<int>(ur));
            return;
        }
    }
    const CUresult r = g_vmm.mem_addr_free(static_cast<CUdeviceptr>(lo), static_cast<size_t>(bytes));
    if (r == CUDA_SUCCESS) {
        st.vres.erase(st.vres.begin() + static_cast<ptrdiff_t>(res_idx));
    } else {
        RAD_WARN("device(cuda): cuMemAddressFree(%p, %lld) failed (%d)",
                 base, (long long)bytes, static_cast<int>(r));
    }
}

int d_vmem_commit_units(void* addr, int64_t bytes, int64_t unit) {
    uintptr_t lo = 0, hi = 0;
    if (!vmm_range_ok(addr, bytes, &lo, &hi) || unit <= 0 || (bytes % unit) != 0) return RAD_E_INVAL;
    if (!ensure_cuda_vmm()) return RAD_E_UNSUPPORTED;

    VmmState& st = vmm_state();
    std::lock_guard<std::mutex> lk(st.mu);
    const int dev = vmm_find_res_locked(st, lo, hi);
    if (dev < 0) {
        device_set_error("vmem_commit(%p, %lld): range outside any live reservation", addr, (long long)bytes);
        return RAD_E_INVAL;
    }
    const int64_t gran = vmm_granularity_for(dev);
    if (gran <= 0 || (unit % gran) != 0) {
        device_set_error("vmem_commit(%p, %lld): unit %lld must be a positive multiple of granularity %lld",
                         addr, (long long)bytes, (long long)unit, (long long)gran);
        return RAD_E_INVAL;
    }
    if (!ensure_vmm_primary_ctx(dev)) {
        device_set_error("vmem_commit(%p, %lld): failed to retain CUDA primary context on device %d",
                         addr, (long long)bytes, dev);
        return RAD_E_DEVICE;
    }
    if (vmm_has_overlap_locked(st, lo, hi)) {
        device_set_error("vmem_commit(%p, %lld): range overlaps an already-committed mapping", addr, (long long)bytes);
        return RAD_E_INVAL;
    }

    CUmemAllocationProp prop {};
    prop.type          = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id   = dev;

    const int64_t n_units = bytes / unit;
    std::vector<CUmemGenericAllocationHandle> handles;
    try {
        handles.reserve(static_cast<size_t>(n_units));
    } catch (const std::bad_alloc&) {
        return RAD_E_NOMEM;
    }
    auto rollback = [&] {
        if (!handles.empty()) {
            (void)g_vmm.mem_unmap(static_cast<CUdeviceptr>(lo),
                                  handles.size() * static_cast<size_t>(unit));
            for (const auto h : handles) (void)g_vmm.mem_release(h);
        }
    };

    for (int64_t i = 0; i < n_units; ++i) {
        CUmemGenericAllocationHandle h = 0;
        CUresult r = g_vmm.mem_create(&h, static_cast<size_t>(unit), &prop, 0);
        if (r != CUDA_SUCCESS) {
            rollback();
            return cu_fail(r, "cuMemCreate");
        }
        const CUdeviceptr dptr = static_cast<CUdeviceptr>(lo + static_cast<uintptr_t>(i * unit));
        r = g_vmm.mem_map(dptr, static_cast<size_t>(unit), 0, h, 0);
        if (r != CUDA_SUCCESS) {
            (void)g_vmm.mem_release(h);
            rollback();
            return cu_fail(r, "cuMemMap");
        }
        handles.push_back(h);
    }

    const CUresult ar = vmm_set_access_locked(st, lo, static_cast<size_t>(bytes), dev);
    if (ar != CUDA_SUCCESS) {
        rollback();
        return cu_fail(ar, "cuMemSetAccess");
    }

    int64_t inserted = 0;
    try {
        for (int64_t i = 0; i < n_units; ++i) {
            st.vmaps.emplace(lo + static_cast<uintptr_t>(i * unit),
                             CudaVMap{ handles[static_cast<size_t>(i)], unit, dev });
            ++inserted;
        }
    } catch (const std::bad_alloc&) {
        for (int64_t i = 0; i < inserted; ++i) {
            st.vmaps.erase(lo + static_cast<uintptr_t>(i * unit));
        }
        rollback();
        return RAD_E_NOMEM;
    }
    return 1;  /* conservative: caller must not assume zero-fill */
}

int d_vmem_commit(void* addr, int64_t bytes) {
    return d_vmem_commit_units(addr, bytes, bytes);
}

int d_vmem_decommit(void* addr, int64_t bytes) {
    uintptr_t lo = 0, hi = 0;
    if (!vmm_range_ok(addr, bytes, &lo, &hi)) return RAD_E_INVAL;
    if (!ensure_cuda_vmm()) return RAD_E_UNSUPPORTED;

    VmmState& st = vmm_state();
    std::lock_guard<std::mutex> lk(st.mu);
    auto it = st.vmaps.lower_bound(lo);
    if (it != st.vmaps.begin()) {
        auto prev = std::prev(it);
        if (prev->first + static_cast<uintptr_t>(prev->second.bytes) > lo) {
            device_set_error("vmem_decommit(%p, %lld): partial leading mapping overlap", addr, (long long)bytes);
            return RAD_E_INVAL;
        }
    }
    uintptr_t cursor = lo;
    auto scan = it;
    while (scan != st.vmaps.end() && scan->first < hi) {
        if (scan->first != cursor) {
            device_set_error("vmem_decommit(%p, %lld): unmapped gap inside decommit range", addr, (long long)bytes);
            return RAD_E_INVAL;
        }
        const uintptr_t end = scan->first + static_cast<uintptr_t>(scan->second.bytes);
        if (end > hi) {
            device_set_error("vmem_decommit(%p, %lld): partial trailing mapping overlap", addr, (long long)bytes);
            return RAD_E_INVAL;
        }
        cursor = end;
        ++scan;
    }
    if (cursor != hi || it == scan) {
        device_set_error("vmem_decommit(%p, %lld): range is not fully committed", addr, (long long)bytes);
        return RAD_E_INVAL;
    }

    const CUresult ur = g_vmm.mem_unmap(static_cast<CUdeviceptr>(lo), static_cast<size_t>(bytes));
    if (ur != CUDA_SUCCESS) return cu_fail(ur, "cuMemUnmap");

    int rc = RAD_OK;
    while (it != scan) {
        const CUresult rr = g_vmm.mem_release(it->second.handle);
        if (rr != CUDA_SUCCESS && rc == RAD_OK) rc = cu_fail(rr, "cuMemRelease");
        it = st.vmaps.erase(it);
    }
    return rc;
}

int d_vmem_protect(void* addr, int64_t bytes) {
    /* Access is granted atomically inside d_vmem_commit / d_vmem_commit_units (and updated on
     * d_enable_peer), so vmem_protect is an O(1) idempotent validation check matching aql.cpp. */
    uintptr_t lo = 0, hi = 0;
    if (!vmm_range_ok(addr, bytes, &lo, &hi)) return RAD_E_INVAL;
    if (!ensure_cuda_vmm()) return RAD_E_UNSUPPORTED;
    return RAD_OK;
}

/* ------------------------------------------------------------------ backend table */

const DeviceBackend g_cuda = {
    .name                = "cuda",
    .count               = d_count,
    .set                 = d_set,
    .props               = d_props,
    .enable_peer         = d_enable_peer,
    .alloc               = d_alloc,
    .free                = d_free,
    .host_ptr            = d_host_ptr,
    .device_ptr          = d_device_ptr,
    .stream_create       = d_stream_create,
    .stream_destroy      = d_stream_destroy,
    .stream_sync         = d_stream_sync,
    .event_create        = d_event_create,
    .event_destroy       = d_event_destroy,
    .event_record        = d_event_record,
    .event_wait          = d_event_wait,
    .event_query         = d_event_query,
    .event_sync          = d_event_sync,
    .event_elapsed_ms    = d_event_elapsed_ms,
    .host_wrote          = d_host_wrote,
    .memcpy_async        = d_memcpy_async,
    .memcpy_2d_async     = d_memcpy_2d_async,
    .memset_async        = d_memset_async,
    .memcpy_ranges_async = d_memcpy_ranges_async,
    .memcpy_list_async   = d_memcpy_list_async,
    .vmem_granularity    = d_vmem_granularity,
    .vmem_reserve        = d_vmem_reserve,
    .vmem_release        = d_vmem_release,
    .vmem_commit         = d_vmem_commit,
    .vmem_decommit       = d_vmem_decommit,
    .vmem_protect        = d_vmem_protect,
    .vram_used           = d_vram_used,
    .integrated          = d_integrated,
    .peer_access         = d_peer_access,
    .pci_address         = d_pci_address,
    .runtime_version     = d_runtime_version,
    .dma_lane            = d_dma_lane,
    .vmem_commit_units   = d_vmem_commit_units,
};

}  /* namespace */

const DeviceBackend* cuda_backend_if_present(void) {
    int n = 0;
    cudaError_t e = cudaGetDeviceCount(&n);
    if (e != cudaSuccess || n <= 0) {
        (void)cudaGetLastError();
        RAD_DEBUG("device: cudaGetDeviceCount -> %s, %d device(s)", cudaGetErrorName(e), n);
        return nullptr;
    }
    return &g_cuda;
}

}  /* namespace rad */

#endif /* RAD_HAVE_CUDA */
