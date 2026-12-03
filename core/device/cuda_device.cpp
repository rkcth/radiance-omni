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
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <new>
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
    return RAD_OK;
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
    if (!s) return RAD_E_INVAL;
    if (bytes == 0) return RAD_OK;
    if (!dst || !src || bytes < 0) return RAD_E_INVAL;
    if (dst == src) return RAD_OK;
    CUDA_TRY(cudaMemcpyAsync(dst, src, static_cast<size_t>(bytes), cudaMemcpyDefault,
                             reinterpret_cast<cudaStream_t>(s)));
    return RAD_OK;
}

int d_memcpy_2d_async(void* dst, int64_t dpitch, const void* src, int64_t spitch,
                      int64_t width, int64_t height, RadStream s) {
    if (!s) return RAD_E_INVAL;
    if (width < 0 || height < 0 || dpitch < width || spitch < width) {
        device_set_error("rad_memcpy_2d_async: invalid pitches/dims (dp=%lld sp=%lld w=%lld h=%lld)",
                         (long long)dpitch, (long long)spitch, (long long)width, (long long)height);
        return RAD_E_INVAL;
    }
    if (width == 0 || height == 0) return RAD_OK;
    if (!dst || !src) return RAD_E_INVAL;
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
    if (!s) return RAD_E_INVAL;
    if (bytes == 0) return RAD_OK;
    if (!dst || bytes < 0) return RAD_E_INVAL;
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
    cudaStream_t cs = reinterpret_cast<cudaStream_t>(s);
    if (prefix > 0) {
        CUDA_TRY(cudaMemcpyAsync(dst, src, static_cast<size_t>(prefix), cudaMemcpyDefault, cs));
    }
    const auto* sb = static_cast<const uint8_t*>(src);
    auto*       db = static_cast<uint8_t*>(dst);
    for (int i = 0; i < n; ++i) {
        if (ranges[i].src < 0 || ranges[i].dst < 0 || ranges[i].bytes < 0 ||
            (ranges[i].src & 3) || (ranges[i].dst & 3) || (ranges[i].bytes & 3)) {
            device_set_error("rad_memcpy_ranges_async: unaligned/negative range %d", i);
            return RAD_E_INVAL;
        }
        if (ranges[i].bytes == 0) continue;
        CUDA_TRY(cudaMemcpyAsync(db + ranges[i].dst, sb + ranges[i].src,
                                 static_cast<size_t>(ranges[i].bytes), cudaMemcpyDefault, cs));
    }
    return RAD_OK;
}

int d_memcpy_list_async(const RadCopySeg* segs, int n, unsigned /*flags*/, RadStream s) {
    if (!s) return RAD_E_INVAL;
    if (n < 0 || (n > 0 && !segs)) return RAD_E_INVAL;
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
    CUresult (*get_error_string)(CUresult, const char**) = nullptr;
    bool ready = false;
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

std::mutex                      g_vmm_mu;
std::vector<CudaVRes>           g_vres;
std::map<uintptr_t, CudaVMap>   g_vmaps;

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
        (void)load(g_vmm.get_error_string,  "cuGetErrorString");
        g_vmm.ready = ok;
    });
    return g_vmm.ready;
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

int vres_dev_of(const void* addr) {
    const uintptr_t p = reinterpret_cast<uintptr_t>(addr);
    std::lock_guard<std::mutex> lk(g_vmm_mu);
    for (const auto& r : g_vres) {
        if (p >= r.base && p < r.end) return r.dev;
    }
    return -1;
}

int64_t d_vmem_granularity(void) {
    if (!ensure_cuda_vmm()) return 0;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return 0;
    }
    /* Ensure primary context & driver are initialized before driver VMM queries. */
    (void)cudaFree(0);
    CUdevice cu_dev = 0;
    int vmm_ok = 0;
    if (g_vmm.device_get(&cu_dev, dev) != CUDA_SUCCESS ||
        g_vmm.device_get_attr(&vmm_ok, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, cu_dev) != CUDA_SUCCESS ||
        !vmm_ok) {
        return 0;
    }
    CUmemAllocationProp prop {};
    prop.type          = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id   = dev;
    size_t gran = 0;
    if (g_vmm.mem_get_granularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS || gran == 0) {
        return 0;
    }
    const int64_t g = static_cast<int64_t>(gran);
    const int64_t floor_g = std::max<int64_t>(g, static_cast<int64_t>(RAD_ALIGN_POOL));
    return ((floor_g + g - 1) / g) * g;
}

void* d_vmem_reserve(int64_t bytes, int64_t align) {
    if (bytes <= 0 || !ensure_cuda_vmm()) return nullptr;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void)cudaGetLastError();
        device_set_error("vmem_reserve(%lld): no active CUDA device", (long long)bytes);
        return nullptr;
    }
    (void)cudaFree(0);
    CUdeviceptr ptr = 0;
    const size_t al = (align > 0) ? static_cast<size_t>(align) : 0u;
    const CUresult r = g_vmm.mem_addr_reserve(&ptr, static_cast<size_t>(bytes), al, 0, 0);
    if (r != CUDA_SUCCESS || ptr == 0) {
        (void)cu_fail(r, "cuMemAddressReserve");
        return nullptr;
    }
    {
        std::lock_guard<std::mutex> lk(g_vmm_mu);
        g_vres.push_back(CudaVRes{ static_cast<uintptr_t>(ptr),
                                   static_cast<uintptr_t>(ptr) + static_cast<uintptr_t>(bytes),
                                   dev });
    }
    return reinterpret_cast<void*>(static_cast<uintptr_t>(ptr));
}

void d_vmem_release(void* base, int64_t bytes) {
    if (!base || bytes <= 0 || !ensure_cuda_vmm()) return;
    {
        std::lock_guard<std::mutex> lk(g_vmm_mu);
        const uintptr_t b = reinterpret_cast<uintptr_t>(base);
        for (size_t i = 0; i < g_vres.size(); ++i) {
            if (g_vres[i].base == b) {
                g_vres.erase(g_vres.begin() + static_cast<ptrdiff_t>(i));
                break;
            }
        }
    }
    const CUresult r = g_vmm.mem_addr_free(static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(base)),
                                           static_cast<size_t>(bytes));
    if (r != CUDA_SUCCESS) {
        RAD_WARN("device(cuda): cuMemAddressFree(%p, %lld) failed (%d)", base, (long long)bytes, (int)r);
    }
}

int d_vmem_commit(void* addr, int64_t bytes) {
    if (!addr || bytes <= 0) return RAD_E_INVAL;
    if (!ensure_cuda_vmm()) return RAD_E_UNSUPPORTED;
    int dev = vres_dev_of(addr);
    if (dev < 0) {
        if (cudaGetDevice(&dev) != cudaSuccess) {
            (void)cudaGetLastError();
            return RAD_E_DEVICE;
        }
    }
    CUmemAllocationProp prop {};
    prop.type          = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id   = dev;
    CUmemGenericAllocationHandle handle = 0;
    CUresult r = g_vmm.mem_create(&handle, static_cast<size_t>(bytes), &prop, 0);
    if (r != CUDA_SUCCESS) return cu_fail(r, "cuMemCreate");

    const CUdeviceptr dptr = static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(addr));
    r = g_vmm.mem_map(dptr, static_cast<size_t>(bytes), 0, handle, 0);
    if (r != CUDA_SUCCESS) {
        (void)g_vmm.mem_release(handle);
        return cu_fail(r, "cuMemMap");
    }
    {
        std::lock_guard<std::mutex> lk(g_vmm_mu);
        g_vmaps[reinterpret_cast<uintptr_t>(addr)] = CudaVMap{ handle, bytes, dev };
    }
    return 1;  /* conservative: caller must not assume zero-fill */
}

int d_vmem_decommit(void* addr, int64_t bytes) {
    if (!addr || bytes <= 0) return RAD_E_INVAL;
    if (!ensure_cuda_vmm()) return RAD_E_UNSUPPORTED;
    const uintptr_t lo = reinterpret_cast<uintptr_t>(addr);
    const uintptr_t hi = lo + static_cast<uintptr_t>(bytes);

    std::vector<std::pair<uintptr_t, CudaVMap>> to_unmap;
    {
        std::lock_guard<std::mutex> lk(g_vmm_mu);
        auto it = g_vmaps.lower_bound(lo);
        if (it != g_vmaps.begin()) {
            auto prev = std::prev(it);
            if (prev->first + static_cast<uintptr_t>(prev->second.bytes) > lo) {
                device_set_error("vmem_decommit(%p, %lld): partial leading mapping overlap", addr, (long long)bytes);
                return RAD_E_INVAL;
            }
        }
        auto scan = it;
        while (scan != g_vmaps.end() && scan->first < hi) {
            if (scan->first + static_cast<uintptr_t>(scan->second.bytes) > hi) {
                device_set_error("vmem_decommit(%p, %lld): partial trailing mapping overlap", addr, (long long)bytes);
                return RAD_E_INVAL;
            }
            ++scan;
        }
        while (it != scan) {
            to_unmap.push_back(*it);
            it = g_vmaps.erase(it);
        }
    }
    int rc = RAD_OK;
    for (const auto& entry : to_unmap) {
        const CUresult ur = g_vmm.mem_unmap(static_cast<CUdeviceptr>(entry.first),
                                            static_cast<size_t>(entry.second.bytes));
        const CUresult rr = g_vmm.mem_release(entry.second.handle);
        if (ur != CUDA_SUCCESS && rc == RAD_OK) rc = cu_fail(ur, "cuMemUnmap");
        if (rr != CUDA_SUCCESS && rc == RAD_OK) rc = cu_fail(rr, "cuMemRelease");
    }
    return rc;
}

int d_vmem_protect(void* addr, int64_t bytes) {
    if (!addr || bytes <= 0) return RAD_E_INVAL;
    if (!ensure_cuda_vmm()) return RAD_E_UNSUPPORTED;
    int dev = vres_dev_of(addr);
    if (dev < 0) {
        if (cudaGetDevice(&dev) != cudaSuccess) {
            (void)cudaGetLastError();
            return RAD_E_DEVICE;
        }
    }
    CUmemAccessDesc acc {};
    acc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    acc.location.id   = dev;
    acc.flags         = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    const CUresult r = g_vmm.mem_set_access(static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(addr)),
                                            static_cast<size_t>(bytes), &acc, 1);
    if (r != CUDA_SUCCESS) return cu_fail(r, "cuMemSetAccess");
    return RAD_OK;
}

/* ------------------------------------------------------------------ backend table */

const DeviceBackend g_cuda = {
    "cuda",
    d_count, d_set, d_props, d_enable_peer,
    d_alloc, d_free, d_host_ptr, d_device_ptr,
    d_stream_create, d_stream_destroy, d_stream_sync,
    d_event_create, d_event_destroy, d_event_record, d_event_wait,
    d_event_query, d_event_sync, d_event_elapsed_ms,
    d_host_wrote,
    d_memcpy_async, d_memcpy_2d_async, d_memset_async,
    d_memcpy_ranges_async, d_memcpy_list_async,
    nullptr, nullptr,  /* link_hold, link_gate */
    /* Recorded passes (CUDA Graphs): null until per-stretch sub-graph capture is added. */
    nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
    /* Elastic VMem: CUDA Driver VMM (cuMemCreate/cuMemAddressReserve/cuMemMap/cuMemSetAccess)
     * for 16 GB RTX 5070 Ti & 96 GB RTX PRO 6000 dynamic KV/expert slab lending. */
    d_vmem_granularity, d_vmem_reserve, d_vmem_release,
    d_vmem_commit, d_vmem_decommit, d_vmem_protect,
    d_vram_used,
    nullptr, nullptr,  /* code_mark, code_runs */
    d_integrated,
    d_peer_access,
    d_pci_address,
    d_runtime_version,
    d_dma_lane,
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
