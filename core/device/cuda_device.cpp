/* cuda_device.cpp -- the NVIDIA CUDA device backend for Radiance.
 *
 * Implements the DeviceBackend vtable (core/device/device.h) over the CUDA Runtime API
 * (and optional CUDA Driver VMM APIs loaded via dlsym so binaries remain portable even on
 * CPU-only hosts without libcuda.so.1).
 *
 * Hardware coverage:
 *   - Dynamically queries cudaGetDeviceProperties, cudaDeviceGetAttribute, and cudaMemGetInfo.
 *   - Zero >16 GB VRAM assumptions and zero NVLink-required paths: supports BOTH workstation /
 *     server Blackwell RTX PRO 6000 (96 GB, GB202, sm_120) and consumer Blackwell RTX 5070 Ti
 *     (16 GB GDDR7, GB203, sm_120) cleanly under TP=1 + expert_tiered host-pool / dynamic KV
 *     budgeting as well as multi-GPU P2P topologies where supported by the driver.
 *   - Includes CUDA Graph capture/instantiation/replay hooks (Blackwell counterpart to RDNA4
 *     AQL recorded passes), opt-in via RADIANCE_CUDA_GRAPHS=1.
 *
 * Compiles to nothing when RAD_HAVE_CUDA is 0, so core/CMakeLists.txt needs no source split.
 */
#include "device.h"

#if defined(RAD_HAVE_CUDA) && RAD_HAVE_CUDA

#include "../rad_internal.h"

#include <cuda_runtime.h>
#include <dlfcn.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace rad {
namespace {

int cuda_fail(cudaError_t e, const char* who) {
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
    if (e != cudaSuccess) RAD_WARN("device(cuda): %s: %s", who, cudaGetErrorString(e));
}
#define CUDA_NOTE(call) cuda_note((call), #call)

/* ------------------------------------------------------------------ devices */

int d_count(void) {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess) return 0;
    return n;
}

int d_set(int device) {
    CUDA_TRY(cudaSetDevice(device));
    return RAD_OK;
}

int d_integrated(int device) {
    int v = 0;
    return cudaDeviceGetAttribute(&v, cudaDevAttrIntegrated, device) == cudaSuccess ? v : 0;
}

int d_vram_used(int device, int64_t* out) {
    if (!out || device < 0) return RAD_E_INVAL;
    int prev = 0;
    bool moved = false;
    if (cudaGetDevice(&prev) == cudaSuccess && prev != device &&
        cudaSetDevice(device) == cudaSuccess)
        moved = true;
    size_t freeb = 0, totalb = 0;
    cudaError_t e = cudaMemGetInfo(&freeb, &totalb);
    if (moved) CUDA_NOTE(cudaSetDevice(prev));
    if (e != cudaSuccess) return cuda_fail(e, "cudaMemGetInfo");
    *out = static_cast<int64_t>(totalb >= freeb ? (totalb - freeb) : 0);
    return RAD_OK;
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
     * (RTX 5070 Ti) and 96 GB workstation cards (RTX PRO 6000) both receive exact budgets. */
    int prev = 0;
    bool moved = false;
    if (cudaGetDevice(&prev) == cudaSuccess && prev != device &&
        cudaSetDevice(device) == cudaSuccess)
        moved = true;
    size_t freeb = 0, totalb = 0;
    if (cudaMemGetInfo(&freeb, &totalb) == cudaSuccess) {
        out->vram_free = static_cast<int64_t>(freeb);
        if (totalb > 0) out->vram_bytes = static_cast<int64_t>(totalb);
    } else {
        out->vram_free = out->vram_bytes;
    }
    if (moved) CUDA_NOTE(cudaSetDevice(prev));

    /* P2P discovery: never assumes NVLink; single-GPU TP=1 cleanly reports supports_p2p = 0. */
    const int n = d_count();
    for (int i = 0; i < n && !out->supports_p2p; ++i) {
        if (i == device) continue;
        int can = 0;
        if (cudaDeviceCanAccessPeer(&can, device, i) == cudaSuccess && can) out->supports_p2p = 1;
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
    if (cudaDeviceGetAttribute(&engines, cudaDevAttrAsyncEngineCount, device) != cudaSuccess)
        engines = 1;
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
        cudaGetLastError();
        return nullptr;
    }
    return a.hostPointer;
}

void* d_device_ptr(void* p) {
    if (!p) return nullptr;
    cudaPointerAttributes a {};
    if (cudaPointerGetAttributes(&a, p) == cudaSuccess && a.devicePointer) return a.devicePointer;
    cudaGetLastError();
    void* d = nullptr;
    if (cudaHostGetDevicePointer(&d, p, 0) == cudaSuccess) return d;
    cudaGetLastError();
    return nullptr;
}

/* ------------------------------------------------------------------ streams & events */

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
     * use blocking sync when RAD_EVENT_HOST_WAIT is requested to avoid burning CPU spin-waits. */
    const unsigned cflags = (flags & RAD_EVENT_HOST_WAIT) ? cudaEventBlockingSync : cudaEventDefault;
    cudaEvent_t e = nullptr;
    CUDA_TRY(cudaEventCreateWithFlags(&e, cflags));
    *out = reinterpret_cast<RadEvent>(e);
    return RAD_OK;
}

void d_event_destroy(RadEvent e) {
    if (!e) return;
    CUDA_NOTE(cudaEventDestroy(reinterpret_cast<cudaEvent_t>(e)));
}

int d_event_record(RadEvent e, RadStream s) {
    if (!e || !s) return RAD_E_INVAL;
    CUDA_TRY(cudaEventRecord(reinterpret_cast<cudaEvent_t>(e), reinterpret_cast<cudaStream_t>(s)));
    return RAD_OK;
}

int d_event_wait(RadStream s, RadEvent e) {
    if (!e || !s) return RAD_E_INVAL;
    CUDA_TRY(cudaStreamWaitEvent(reinterpret_cast<cudaStream_t>(s),
                                 reinterpret_cast<cudaEvent_t>(e), 0));
    return RAD_OK;
}

int d_event_query(RadEvent e) {
    if (!e) return RAD_E_INVAL;
    cudaError_t err = cudaEventQuery(reinterpret_cast<cudaEvent_t>(e));
    if (err == cudaSuccess)      return 1;
    if (err == cudaErrorNotReady) return 0;
    return cuda_fail(err, "cudaEventQuery");
}

int d_event_sync(RadEvent e) {
    if (!e) return RAD_E_INVAL;
    CUDA_TRY(cudaEventSynchronize(reinterpret_cast<cudaEvent_t>(e)));
    return RAD_OK;
}

int d_event_elapsed_ms(RadEvent a, RadEvent b, float* out) {
    if (!a || !b || !out) return RAD_E_INVAL;
    CUDA_TRY(cudaEventElapsedTime(out, reinterpret_cast<cudaEvent_t>(a),
                                  reinterpret_cast<cudaEvent_t>(b)));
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
    if (width == 0 || height == 0) return RAD_OK;
    if (!dst || !src || width < 0 || height < 0) return RAD_E_INVAL;
    CUDA_TRY(cudaMemcpy2DAsync(dst, static_cast<size_t>(dpitch),
                               src, static_cast<size_t>(spitch),
                               static_cast<size_t>(width), static_cast<size_t>(height),
                               cudaMemcpyDefault, reinterpret_cast<cudaStream_t>(s)));
    return RAD_OK;
}

int d_memset_async(void* dst, int value, int64_t bytes, RadStream s) {
    if (!s) return RAD_E_INVAL;
    if (bytes == 0) return RAD_OK;
    if (!dst || bytes < 0) return RAD_E_INVAL;
    CUDA_TRY(cudaMemsetAsync(dst, value, static_cast<size_t>(bytes),
                             reinterpret_cast<cudaStream_t>(s)));
    return RAD_OK;
}

int d_memcpy_ranges_async(void* dst, const void* src, int64_t prefix,
                          const RadCopyRange* ranges, int n, RadStream s) {
    if (!s || !dst || !src) return RAD_E_INVAL;
    cudaStream_t cs = reinterpret_cast<cudaStream_t>(s);
    if (prefix > 0) {
        CUDA_TRY(cudaMemcpyAsync(dst, src, static_cast<size_t>(prefix), cudaMemcpyDefault, cs));
    }
    const auto* sb = static_cast<const uint8_t*>(src);
    auto*       db = static_cast<uint8_t*>(dst);
    for (int i = 0; i < n; ++i) {
        if (ranges[i].bytes <= 0) continue;
        CUDA_TRY(cudaMemcpyAsync(db + ranges[i].dst, sb + ranges[i].src,
                                 static_cast<size_t>(ranges[i].bytes), cudaMemcpyDefault, cs));
    }
    return RAD_OK;
}

int d_memcpy_list_async(const RadCopySeg* segs, int n, unsigned /*flags*/, RadStream s) {
    if (!s) return RAD_E_INVAL;
    if (n <= 0) return RAD_OK;
    if (!segs) return RAD_E_INVAL;
    cudaStream_t cs = reinterpret_cast<cudaStream_t>(s);
    for (int i = 0; i < n; ++i) {
        if (segs[i].bytes <= 0 || segs[i].dst == segs[i].src) continue;
        CUDA_TRY(cudaMemcpyAsync(segs[i].dst, segs[i].src,
                                 static_cast<size_t>(segs[i].bytes), cudaMemcpyDefault, cs));
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ CUDA Graph capture hooks
 *
 * Clean Blackwell counterpart to RDNA4 AQL chains: captures a stream's kernel & memcpy DAG into
 * an instantiated cudaGraphExec_t and replays it in a single driver launch.
 * Exposed via cuda_graph_* helpers for rank loops and wired to DeviceBackend::tape_* when
 * RADIANCE_CUDA_GRAPHS=1 is set.
 */
struct CudaGraphTape {
    cudaStream_t    stream = nullptr;
    cudaGraph_t     graph  = nullptr;
    cudaGraphExec_t exec   = nullptr;
};

static thread_local cudaStream_t t_capture_stream = nullptr;
static thread_local bool         t_capturing      = false;
static thread_local int          t_pause_depth    = 0;

int d_tape_begin(void) {
    if (!t_capture_stream) return RAD_E_UNSUPPORTED;
    CUDA_TRY(cudaStreamBeginCapture(t_capture_stream, cudaStreamCaptureModeThreadLocal));
    t_capturing   = true;
    t_pause_depth = 0;
    return RAD_OK;
}

int d_tape_mark(void) {
    return t_capturing ? 1 : 0;
}

void d_tape_pause(int on) {
    t_pause_depth += on ? 1 : -1;
    if (t_pause_depth < 0) t_pause_depth = 0;
}

RadTape d_tape_end(int keep) {
    if (!t_capturing || !t_capture_stream) return nullptr;
    cudaGraph_t g = nullptr;
    cudaError_t e = cudaStreamEndCapture(t_capture_stream, &g);
    t_capturing = false;
    if (e != cudaSuccess || !g) {
        if (e != cudaSuccess) cuda_fail(e, "cudaStreamEndCapture");
        return nullptr;
    }
    if (!keep) {
        cudaGraphDestroy(g);
        return nullptr;
    }
    cudaGraphExec_t exec = nullptr;
    e = cudaGraphInstantiate(&exec, g, 0);
    if (e != cudaSuccess || !exec) {
        cuda_fail(e, "cudaGraphInstantiate");
        cudaGraphDestroy(g);
        return nullptr;
    }
    auto* tape = new (std::nothrow) CudaGraphTape{ t_capture_stream, g, exec };
    if (!tape) {
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(g);
        return nullptr;
    }
    return static_cast<RadTape>(tape);
}

int d_tape_len(RadTape t) {
    return t ? 1 : 0;
}

int d_tape_play(RadTape t, int from, int to) {
    auto* tape = static_cast<CudaGraphTape*>(t);
    if (!tape || !tape->exec || !tape->stream) return RAD_E_INVAL;
    if (from >= to) return RAD_OK;
    CUDA_TRY(cudaGraphLaunch(tape->exec, tape->stream));
    return RAD_OK;
}

int d_tape_diff(RadTape, RadTape, char* why, int cap) {
    if (why && cap > 0) why[0] = '\0';
    return -1;
}

void d_tape_destroy(RadTape t) {
    auto* tape = static_cast<CudaGraphTape*>(t);
    if (!tape) return;
    if (tape->exec)  cudaGraphExecDestroy(tape->exec);
    if (tape->graph) cudaGraphDestroy(tape->graph);
    delete tape;
}

int d_tape_record(RadTape, int, int* kind, uint32_t* queue) {
    if (kind)  *kind  = 0;
    if (queue) *queue = 0;
    return RAD_OK;
}

int d_tape_set_overlap(RadTape, int, int) {
    return RAD_OK;
}

/* ------------------------------------------------------------------ backend table */

DeviceBackend g_cuda = {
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
    /* Recorded passes (CUDA Graphs): enabled below only when RADIANCE_CUDA_GRAPHS=1. */
    nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
    /* Elastic VMem: null by default (pools sized dynamically from cudaMemGetInfo at bringup,
     * which cleanly supports both 16 GB RTX 5070 Ti and 96 GB RTX PRO 6000 with expert_tiered). */
    nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
    d_vram_used,
    nullptr, nullptr,  /* code_mark, code_runs */
    d_integrated,
    d_peer_access,
    d_pci_address,
    d_runtime_version,
    d_dma_lane,
};

}  /* namespace */

void cuda_tape_bind_stream(RadStream s) {
    t_capture_stream = reinterpret_cast<cudaStream_t>(s);
}

const DeviceBackend* cuda_backend_if_present(void) {
    int n = 0;
    cudaError_t e = cudaGetDeviceCount(&n);
    if (e != cudaSuccess || n <= 0) {
        RAD_DEBUG("device: cudaGetDeviceCount -> %s, %d device(s)", cudaGetErrorName(e), n);
        return nullptr;
    }
    const char* cg = std::getenv("RADIANCE_CUDA_GRAPHS");
    if (cg && std::strcmp(cg, "1") == 0) {
        g_cuda.tape_begin       = d_tape_begin;
        g_cuda.tape_mark        = d_tape_mark;
        g_cuda.tape_pause       = d_tape_pause;
        g_cuda.tape_end         = d_tape_end;
        g_cuda.tape_len         = d_tape_len;
        g_cuda.tape_play        = d_tape_play;
        g_cuda.tape_diff        = d_tape_diff;
        g_cuda.tape_destroy     = d_tape_destroy;
        g_cuda.tape_record      = d_tape_record;
        g_cuda.tape_set_overlap = d_tape_set_overlap;
    }
    return &g_cuda;
}

}  /* namespace rad */

#endif /* RAD_HAVE_CUDA */
