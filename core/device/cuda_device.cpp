/* cuda_device.cpp -- the NVIDIA CUDA device backend for Radiance.
 *
 * Implements the DeviceBackend vtable (core/device/device.h) over the CUDA Runtime API.
 *
 * Hardware coverage:
 *   - Dynamically queries cudaGetDeviceProperties, cudaDeviceGetAttribute, and cudaMemGetInfo.
 *   - Zero >16 GB VRAM assumptions and zero NVLink-required paths: supports NVIDIA Ada Lovelace
 *     (RTX 4090/4080/4070 Ti Super/L40S, sm_89) AND Blackwell (RTX 5060 Ti/5070 Ti/5080/5090,
 *     RTX PRO 6000, sm_120) cleanly under TP=1 + expert_tiered host-pool / dynamic KV budgeting
 *     as well as multi-GPU P2P topologies where supported by the driver.
 *   - Startup-time per-device architecture enforcement (d_cards_claim) rejects unsupported GPUs
 *     (e.g. RTX 3090 sm_86 on heterogeneous hosts) before weight allocation with actionable
 *     CUDA_VISIBLE_DEVICES guidance.
 *   - Implements per-stretch CUDA Graph recording, replay, and node-level diffing (`tape_*`)
 *     via `core/device/cuda_tape.h` over `cudaStreamBeginCapture` / `cudaStreamEndCapture` /
 *     `cudaGraphInstantiateWithFlags` / `cudaGraphLaunch` / `cudaGraphGetNodes`.
 *   - Expert-prefetch DMA hooks (`xp_*` / `event_dma`) stay nullptr until CUDA-side
 *     `core/runtime/xprefetch.cu` and Stream Memory Operation (`cuStreamWriteValue32` /
 *     `cuStreamWaitValue32`) support land; keeping `xp_supported` unset prevents `xprefetch.cpp`
 *     from invoking its non-HIP stubs.
 *   - Clears sticky cudart error state on cudaErrorNotReady and inside cuda_fail so polling
 *     events never poison subsequent kernel launches.
 *
 * Compiles to nothing when RAD_HAVE_CUDA is 0, so core/CMakeLists.txt needs no source split.
 */
#include "device.h"

#if defined(RAD_HAVE_CUDA) && RAD_HAVE_CUDA

#include "cuda_tape.h"
#include "cvt.h"
#include "../rad_internal.h"

#include <cuda.h>
#include <cuda_runtime.h>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <malloc.h>
#else
#include <dlfcn.h>
#endif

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
#include <unordered_map>
#include <utility>
#include <vector>

extern "C" int         rad_cuda_core_arch_supported(int major, int minor);
extern "C" const char* rad_cuda_core_targets(void);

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

/* Forward declarations for per-stretch CUDA Graph tape hooks referenced by stream/event/memset. */
static void CUDART_CB cuda_host_memset_replay_cb(void* userdata);
struct RealCudaTapeOps;
cuda_tape::TapeEngine<RealCudaTapeOps>& cuda_tape_engine();
void cuda_tape_forget_stream(cudaStream_t s);
void cuda_tape_forget_event(cudaEvent_t ev);
bool cuda_tape_is_capturing_stream(cudaStream_t s);
void cuda_tape_note_event_record(cudaEvent_t ev, cudaStream_t s);
void cuda_tape_note_event_wait(cudaStream_t s, cudaEvent_t ev);
bool cuda_tape_is_event_captured(cudaEvent_t ev);
int  cuda_tape_note_uncapturable(cudaStream_t s, const char* reason);
cuda_tape::HostMemsetPayload* cuda_tape_alloc_host_memset(cudaStream_t s, void* dst, int value, size_t bytes);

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
    /* Canonical SM architecture string matched against kernel plugin build_target ("sm_89 sm_120"). */
    std::snprintf(out->arch, sizeof out->arch, "sm_%d%d", p.major, p.minor);

    out->device_id       = device;
    out->n_cu            = p.multiProcessorCount;
    out->warp_size       = p.warpSize;
    out->vram_bytes      = static_cast<int64_t>(p.totalGlobalMem);
    out->lds_bytes       = static_cast<int64_t>(p.sharedMemPerBlock);
    out->is_host_backend = 0;
    out->unified         = d_integrated(device);

    /* Rated device memory bandwidth (B/s) for ABI 48 --shard-trunk/--shard-attn heuristics. */
    int mem_clk_khz = 0, bus_bits = 0;
    if (cudaDeviceGetAttribute(&mem_clk_khz, cudaDevAttrMemoryClockRate, device) == cudaSuccess &&
        cudaDeviceGetAttribute(&bus_bits, cudaDevAttrGlobalMemoryBusWidth, device) == cudaSuccess &&
        mem_clk_khz > 0 && bus_bits > 0) {
        out->mem_bw_bytes_per_s = 2LL * static_cast<int64_t>(mem_clk_khz) * 1000LL *
                                  static_cast<int64_t>(bus_bits / 8);
    } else {
        (void)cudaGetLastError();
    }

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

/* Startup-time per-device architecture enforcement: validate every claimed CUDA device against
 * the architectures actually compiled into rad_core (advance.cu / wtab.cu) BEFORE weight
 * allocation or CUDA Graph capture. */
int d_cards_claim(const int* cards, int n, int on) {
    if (!on || !cards || n <= 0) return RAD_OK;
    const int total = d_count();
    for (int i = 0; i < n; ++i) {
        const int dev = cards[i];
        int major = 0, minor = 0;
        CUDA_TRY(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
        CUDA_TRY(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev));
        if (rad_cuda_core_arch_supported(major, minor) != 0) continue;

        cudaDeviceProp bad_p {};
        const char* bad_name = "unknown";
        if (cudaGetDeviceProperties(&bad_p, dev) == cudaSuccess) bad_name = bad_p.name;
        else (void)cudaGetLastError();

        std::string supported_desc;
        std::string supported_csv;
        std::string supported_uuids;
        const char* cvd = std::getenv("CUDA_VISIBLE_DEVICES");
        const bool cvd_remapped = (cvd != nullptr && cvd[0] != '\0');
        for (int j = 0; j < total; ++j) {
            int jm = 0, jn = 0;
            if (cudaDeviceGetAttribute(&jm, cudaDevAttrComputeCapabilityMajor, j) == cudaSuccess &&
                cudaDeviceGetAttribute(&jn, cudaDevAttrComputeCapabilityMinor, j) == cudaSuccess &&
                rad_cuda_core_arch_supported(jm, jn) != 0) {
                cudaDeviceProp sp {};
                const char* sname = "unknown";
                bool have_sp = (cudaGetDeviceProperties(&sp, j) == cudaSuccess);
                if (have_sp) sname = sp.name;
                else (void)cudaGetLastError();
                if (!supported_desc.empty()) supported_desc += ", ";
                supported_desc += fmt("%d (%s, sm_%d%d)", j, sname, jm, jn);
                if (!supported_csv.empty()) supported_csv += ",";
                supported_csv += std::to_string(j);
                if (have_sp) {
                    const unsigned char* u = reinterpret_cast<const unsigned char*>(sp.uuid.bytes);
                    char ubuf[64];
                    std::snprintf(ubuf, sizeof ubuf,
                                  "GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x",
                                  u[0], u[1], u[2], u[3], u[4], u[5], u[6], u[7],
                                  u[8], u[9], u[10], u[11], u[12], u[13], u[14], u[15]);
                    if (!supported_uuids.empty()) supported_uuids += ",";
                    supported_uuids += ubuf;
                }
            } else {
                (void)cudaGetLastError();
            }
        }
        if (!supported_csv.empty() && !cvd_remapped) {
            device_set_error(
                "device %d (%s, sm_%d%d) is unsupported by core CUDA kernels (built for: %s); "
                "supported devices: [%s]. Re-run with CUDA_VISIBLE_DEVICES=%s",
                dev, bad_name, major, minor, rad_cuda_core_targets(),
                supported_desc.c_str(), supported_csv.c_str());
        } else if (!supported_desc.empty()) {
            if (!supported_uuids.empty()) {
                device_set_error(
                    "visible device %d (%s, sm_%d%d) is unsupported by core CUDA kernels (built for: %s); "
                    "supported visible devices: [%s]. Adjust CUDA_VISIBLE_DEVICES (currently '%s'), "
                    "e.g. CUDA_VISIBLE_DEVICES=%s",
                    dev, bad_name, major, minor, rad_cuda_core_targets(),
                    supported_desc.c_str(), cvd, supported_uuids.c_str());
            } else {
                device_set_error(
                    "visible device %d (%s, sm_%d%d) is unsupported by core CUDA kernels (built for: %s); "
                    "supported visible devices: [%s]. Adjust CUDA_VISIBLE_DEVICES (currently '%s') "
                    "to select only supported GPU(s)",
                    dev, bad_name, major, minor, rad_cuda_core_targets(),
                    supported_desc.c_str(), cvd);
            }
        } else if (cvd_remapped) {
            device_set_error(
                "visible device %d (%s, sm_%d%d) is unsupported by core CUDA kernels (built for: %s); "
                "no supported visible CUDA devices found (CUDA_VISIBLE_DEVICES='%s')",
                dev, bad_name, major, minor, rad_cuda_core_targets(), cvd);
        } else {
            device_set_error(
                "device %d (%s, sm_%d%d) is unsupported by core CUDA kernels (built for: %s); "
                "no supported CUDA devices found on this host",
                dev, bad_name, major, minor, rad_cuda_core_targets());
        }
        return RAD_E_UNSUPPORTED;
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ memory */

void* d_alloc(int64_t bytes, int kind) {
    if (bytes <= 0) {
        device_set_error("rad_dev_alloc(%lld): size must be positive", (long long)bytes);
        return nullptr;
    }
    if (kind != RAD_MEM_HOST) {
        /* CUDA allocation APIs are forbidden under cudaStreamCaptureModeThreadLocal; flush any
         * active capture stretch first so already-captured work commits instead of invalidating. */
        if (cuda_tape_note_uncapturable(nullptr, "rad_dev_alloc called during CUDA stream capture") != RAD_OK) {
            return nullptr;
        }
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
            if (bytes > INT64_MAX - 4095) {
                e = cudaErrorMemoryAllocation;
                break;
            }
            const size_t aligned = static_cast<size_t>((bytes + 4095) / 4096 * 4096);
#ifdef _WIN32
            p = _aligned_malloc(aligned, 4096);
#else
            if (posix_memalign(&p, 4096, aligned) != 0) p = nullptr;
#endif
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
    if (kind != RAD_MEM_HOST) {
        /* Flush any active capture before cudaFree/cudaFreeHost to avoid capture invalidation. */
        (void)cuda_tape_note_uncapturable(nullptr, "rad_dev_free called during CUDA stream capture");
    }
    switch (kind) {
        case RAD_MEM_DEVICE:
            CUDA_NOTE(cudaFree(p));
            break;
        case RAD_MEM_HOST_PINNED:
        case RAD_MEM_HOST_MAPPED:
            CUDA_NOTE(cudaFreeHost(p));
            break;
        case RAD_MEM_HOST:
#ifdef _WIN32
            _aligned_free(p);
#else
            std::free(p);
#endif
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
    cudaStream_t cs = reinterpret_cast<cudaStream_t>(s);
    cuda_tape_forget_stream(cs);
    CUDA_NOTE(cudaStreamDestroy(cs));
}

int d_stream_sync(RadStream s) {
    if (!s) {
        device_set_error("rad_stream_sync: null stream");
        return RAD_E_INVAL;
    }
    cudaStream_t cs = reinterpret_cast<cudaStream_t>(s);
    const int unc = cuda_tape_note_uncapturable(cs, "rad_stream_sync called during CUDA stream capture");
    if (unc != RAD_OK) return unc;
    CUDA_TRY(cudaStreamSynchronize(cs));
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
    if (wrap->ev) {
        cuda_tape_forget_event(wrap->ev);
        CUDA_NOTE(cudaEventDestroy(wrap->ev));
    }
    delete wrap;
}

int d_event_record(RadEvent e, RadStream s) {
    if (!e || !s) return RAD_E_INVAL;
    auto* wrap = static_cast<CudaEvent*>(e);
    cudaStream_t cs = reinterpret_cast<cudaStream_t>(s);
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    const cudaError_t ce = cudaStreamIsCapturing(cs, &cap_st);
    const bool capturing = (ce == cudaSuccess && cap_st == cudaStreamCaptureStatusActive);
    if (ce != cudaSuccess) (void)cudaGetLastError();
    if (capturing && (wrap->flags & RAD_EVENT_HOST_WAIT)) {
        /* Host-waited events (e.g. host_touch_ev_, waited on by host rad_event_sync rather than
         * stream-side rad_event_wait) must emit an EventRecord graph node so every replay
         * re-signals the event. */
        CUDA_TRY(cudaEventRecordWithFlags(wrap->ev, cs, cudaEventRecordExternal));
        cuda_tape_forget_event(wrap->ev);
    } else {
        CUDA_TRY(cudaEventRecord(wrap->ev, cs));
        if (capturing) cuda_tape_note_event_record(wrap->ev, cs);
        else           cuda_tape_forget_event(wrap->ev);
    }
    return RAD_OK;
}

int d_event_wait(RadStream s, RadEvent e) {
    if (!e || !s) return RAD_E_INVAL;
    auto* wrap = static_cast<CudaEvent*>(e);
    cudaStream_t cs = reinterpret_cast<cudaStream_t>(s);
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    const cudaError_t ce = cudaStreamIsCapturing(cs, &cap_st);
    const bool capturing = (ce == cudaSuccess && cap_st == cudaStreamCaptureStatusActive);
    if (ce != cudaSuccess) (void)cudaGetLastError();
    const unsigned wait_flags = (capturing && !cuda_tape_is_event_captured(wrap->ev))
                                    ? static_cast<unsigned>(cudaEventWaitExternal)
                                    : static_cast<unsigned>(cudaEventWaitDefault);
    CUDA_TRY(cudaStreamWaitEvent(cs, wrap->ev, wait_flags));
    cuda_tape_note_event_wait(cs, wrap->ev);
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
    const int unc = cuda_tape_note_uncapturable(nullptr, "rad_event_sync called during CUDA stream capture");
    if (unc != RAD_OK) return unc;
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

bool ptr_is_pageable_host(const void* p) {
    cudaPointerAttributes attr {};
    const cudaError_t err = cudaPointerGetAttributes(&attr, p);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        return true;
    }
    return attr.type == cudaMemoryTypeUnregistered;
}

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
    cudaStream_t cs = reinterpret_cast<cudaStream_t>(s);
    if (cuda_tape_is_capturing_stream(cs) &&
        (ptr_is_pageable_host(dst) || ptr_is_pageable_host(src))) {
        const int unc = cuda_tape_note_uncapturable(
            cs, "rad_memcpy_async with pageable host memory during CUDA stream capture");
        if (unc != RAD_OK) return unc;
    }
    CUDA_TRY(cudaMemcpyAsync(dst, src, static_cast<size_t>(bytes), cudaMemcpyDefault, cs));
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
    cudaStream_t cs = reinterpret_cast<cudaStream_t>(s);
    if (cuda_tape_is_capturing_stream(cs) &&
        (ptr_is_pageable_host(dst) || ptr_is_pageable_host(src))) {
        const int unc = cuda_tape_note_uncapturable(
            cs, "rad_memcpy_2d_async with pageable host memory during CUDA stream capture");
        if (unc != RAD_OK) return unc;
    }
    CUDA_TRY(cudaMemcpy2DAsync(dst, static_cast<size_t>(dpitch),
                               src, static_cast<size_t>(spitch),
                               static_cast<size_t>(width), static_cast<size_t>(height),
                               cudaMemcpyDefault, cs));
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

/* Replay-safe host callback for pinned-host memsets captured inside a CUDA Graph stretch:
 * payload lifetime is owned by the CudaTape and reclaimed only after deferred retirement. */
static void CUDART_CB cuda_host_memset_replay_cb(void* userdata) {
    auto* req = static_cast<cuda_tape::HostMemsetPayload*>(userdata);
    if (req && req->dst && req->bytes > 0) {
        std::memset(req->dst, req->value & 0xFF, req->bytes);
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
        const cudaError_t cap_err = cudaStreamIsCapturing(cs, &cap_st);
        if (cap_err != cudaSuccess) (void)cudaGetLastError();
        if (cap_err == cudaSuccess && cap_st != cudaStreamCaptureStatusNone) {
            cuda_tape::HostMemsetPayload* payload =
                cuda_tape_alloc_host_memset(cs, dst, value & 0xFF, static_cast<size_t>(bytes));
            if (!payload) {
                device_set_error("rad_memset_async: host-pinned memset during external CUDA stream capture is unsupported");
                return RAD_E_UNSUPPORTED;
            }
            CUDA_TRY(cudaLaunchHostFunc(cs, cuda_host_memset_replay_cb, payload));
            return RAD_OK;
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
    if (cuda_tape_is_capturing_stream(cs) &&
        (ptr_is_pageable_host(dst) || ptr_is_pageable_host(src))) {
        const int unc = cuda_tape_note_uncapturable(
            cs, "rad_memcpy_ranges_async with pageable host memory during CUDA stream capture");
        if (unc != RAD_OK) return unc;
    }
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
    }
    if (cuda_tape_is_capturing_stream(cs)) {
        for (int i = 0; i < n; ++i) {
            if (segs[i].bytes == 0 || segs[i].dst == segs[i].src) continue;
            if (ptr_is_pageable_host(segs[i].dst) || ptr_is_pageable_host(segs[i].src)) {
                const int unc = cuda_tape_note_uncapturable(
                    cs, "rad_memcpy_list_async with pageable host memory during CUDA stream capture");
                if (unc != RAD_OK) return unc;
                break;
            }
        }
    }
    for (int i = 0; i < n; ++i) {
        if (segs[i].bytes == 0 || segs[i].dst == segs[i].src) continue;
        CUDA_TRY(cudaMemcpyAsync(segs[i].dst, segs[i].src,
                                 static_cast<size_t>(segs[i].bytes), cudaMemcpyDefault, cs));
    }
    return RAD_OK;
}

int d_memcpy_2d_cvt_async(void* dst, int64_t dpitch, int dst_dtype, const void* src,
                          int64_t spitch, int src_dtype, int64_t n, int64_t height, RadStream s) {
    if (!s || n < 0 || height < 0) {
        device_set_error("rad_memcpy_2d_cvt_async: invalid stream or negative extent");
        return RAD_E_INVAL;
    }
    if (!rad_cvt::pair_ok(dst_dtype, src_dtype)) {
        device_set_error("rad_memcpy_2d_cvt_async: unsupported dtype pair %d -> %d",
                         src_dtype, dst_dtype);
        return RAD_E_UNSUPPORTED;
    }
    if (n == 0 || height == 0) return RAD_OK;
    if (!dst || !src) {
        device_set_error("rad_memcpy_2d_cvt_async: null pointer");
        return RAD_E_INVAL;
    }
    const int64_t sb = rad_dtype_bytes((uint32_t)src_dtype, n);
    const int64_t db = rad_dtype_bytes((uint32_t)dst_dtype, n);
    if (sb <= 0 || db <= 0 || spitch < sb || dpitch < db) {
        device_set_error("rad_memcpy_2d_cvt_async: invalid pitch/width");
        return RAD_E_INVAL;
    }
    const size_t sb_u = static_cast<size_t>(sb);
    const size_t db_u = static_cast<size_t>(db);
    const size_t h_u  = static_cast<size_t>(height);
    if (sb_u == 0 || db_u == 0 || h_u > SIZE_MAX / sb_u || h_u > SIZE_MAX / db_u) {
        device_set_error("rad_memcpy_2d_cvt_async: byte size overflow");
        return RAD_E_INVAL;
    }
    const size_t src_total = sb_u * h_u;
    const size_t dst_total = db_u * h_u;
    const cudaStream_t cs = reinterpret_cast<cudaStream_t>(s);
    if (cuda_tape_is_capturing_stream(cs)) {
        const int unc = cuda_tape_note_uncapturable(
            cs, "rad_memcpy_2d_cvt_async during CUDA stream capture");
        if (unc != RAD_OK) return unc;
    }
    /* Staging round-trip via host memory (blocks cs twice; never throws across extern "C"). */
    std::unique_ptr<uint8_t[]> hsrc(new (std::nothrow) uint8_t[src_total]);
    std::unique_ptr<uint8_t[]> hdst(new (std::nothrow) uint8_t[dst_total]);
    if (!hsrc || !hdst) {
        device_set_error("rad_memcpy_2d_cvt_async: staging allocation failed");
        return RAD_E_NOMEM;
    }
    CUDA_TRY(cudaMemcpy2DAsync(hsrc.get(), (size_t)sb, src, (size_t)spitch,
                               (size_t)sb, (size_t)height, cudaMemcpyDefault, cs));
    CUDA_TRY(cudaStreamSynchronize(cs));
    for (int64_t r = 0; r < height; ++r) {
        const uint8_t* sp = hsrc.get() + (size_t)r * (size_t)sb;
        uint8_t*       dp = hdst.get() + (size_t)r * (size_t)db;
        if (src_dtype == RAD_F32 && dst_dtype == RAD_BF16) {
            for (int64_t i = 0; i < n; ++i) {
                float v;
                std::memcpy(&v, sp + (size_t)i * 4, 4);
                const uint16_t u = rad_cvt::f32_to_bf16(v);
                std::memcpy(dp + (size_t)i * 2, &u, 2);
            }
        } else if (src_dtype == RAD_F32 && dst_dtype == RAD_F16) {
            for (int64_t i = 0; i < n; ++i) {
                float v;
                std::memcpy(&v, sp + (size_t)i * 4, 4);
                const uint16_t u = rad_cvt::f32_to_f16_sat(v);
                std::memcpy(dp + (size_t)i * 2, &u, 2);
            }
        } else if (src_dtype == RAD_BF16 && dst_dtype == RAD_F32) {
            for (int64_t i = 0; i < n; ++i) {
                uint16_t u;
                std::memcpy(&u, sp + (size_t)i * 2, 2);
                const float v = rad_cvt::bf16_to_f32(u);
                std::memcpy(dp + (size_t)i * 4, &v, 4);
            }
        } else {
            for (int64_t i = 0; i < n; ++i) {
                uint16_t u;
                std::memcpy(&u, sp + (size_t)i * 2, 2);
                const float v = rad_cvt::f16_to_f32(u);
                std::memcpy(dp + (size_t)i * 4, &v, 4);
            }
        }
    }
    CUDA_TRY(cudaMemcpy2DAsync(dst, (size_t)dpitch, hdst.get(), (size_t)db,
                               (size_t)db, (size_t)height, cudaMemcpyDefault, cs));
    CUDA_TRY(cudaStreamSynchronize(cs));
    return RAD_OK;
}

/* ------------------------------------------------------------------ Elastic VMem (CUDA Driver VMM)
 *
 * Loaded dynamically from libcuda.so.1 (Linux) or nvcuda.dll (Windows) so build environments
 * without an NVIDIA driver link cleanly while runtime environments get full cuMemCreate /
 * cuMemAddressReserve / cuMemMap / cuMemSetAccess slab lending. */

struct CudaVmmApi {
    CUresult (CUDAAPI *init)(unsigned int) = nullptr;
    CUresult (CUDAAPI *device_get)(CUdevice*, int) = nullptr;
    CUresult (CUDAAPI *device_get_attr)(int*, CUdevice_attribute, CUdevice) = nullptr;
    CUresult (CUDAAPI *mem_get_granularity)(size_t*, const CUmemAllocationProp*, CUmemAllocationGranularity_flags) = nullptr;
    CUresult (CUDAAPI *mem_addr_reserve)(CUdeviceptr*, size_t, size_t, CUdeviceptr, unsigned long long) = nullptr;
    CUresult (CUDAAPI *mem_addr_free)(CUdeviceptr, size_t) = nullptr;
    CUresult (CUDAAPI *mem_create)(CUmemGenericAllocationHandle*, size_t, const CUmemAllocationProp*, unsigned long long) = nullptr;
    CUresult (CUDAAPI *mem_map)(CUdeviceptr, size_t, size_t, CUmemGenericAllocationHandle, unsigned long long) = nullptr;
    CUresult (CUDAAPI *mem_unmap)(CUdeviceptr, size_t) = nullptr;
    CUresult (CUDAAPI *mem_release)(CUmemGenericAllocationHandle) = nullptr;
    CUresult (CUDAAPI *mem_set_access)(CUdeviceptr, size_t, const CUmemAccessDesc*, size_t) = nullptr;
    CUresult (CUDAAPI *primary_ctx_retain)(CUcontext*, CUdevice) = nullptr;
    CUresult (CUDAAPI *get_error_string)(CUresult, const char**) = nullptr;
    /* Optional CUDA 12.x driver hooks for exact kernel-argument byte extraction & Driver-API
     * (e.g. cuBLASLt) kernel node inspection in tape_diff. */
    CUresult (CUDAAPI *graph_kernel_node_get_params)(CUgraphNode, CUDA_KERNEL_NODE_PARAMS*) = nullptr;
    CUresult (CUDAAPI *func_get_param_info)(CUfunction, size_t, size_t*, size_t*) = nullptr;
    CUresult (CUDAAPI *kernel_get_function)(CUfunction*, CUkernel) = nullptr;
    CUresult (CUDAAPI *func_get_name)(const char**, CUfunction) = nullptr;
    CUresult (CUDAAPI *kernel_get_name)(const char**, CUkernel) = nullptr;
    std::atomic<bool> ready { false };

    void clear_ptrs() noexcept {
        init = nullptr;
        device_get = nullptr;
        device_get_attr = nullptr;
        mem_get_granularity = nullptr;
        mem_addr_reserve = nullptr;
        mem_addr_free = nullptr;
        mem_create = nullptr;
        mem_map = nullptr;
        mem_unmap = nullptr;
        mem_release = nullptr;
        mem_set_access = nullptr;
        primary_ctx_retain = nullptr;
        get_error_string = nullptr;
        graph_kernel_node_get_params = nullptr;
        func_get_param_info = nullptr;
        kernel_get_function = nullptr;
        func_get_name = nullptr;
        kernel_get_name = nullptr;
    }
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
#ifdef _WIN32
        HMODULE lib = LoadLibraryExA("nvcuda.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (!lib) return;
        auto load = [&](auto& fn, const char* name) -> bool {
            void* raw = reinterpret_cast<void*>(GetProcAddress(lib, name));
            fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(raw);
            return fn != nullptr;
        };
        auto close_lib = [&] { FreeLibrary(lib); };
#else
        void* lib = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (!lib) lib = dlopen("libcuda.so", RTLD_LAZY | RTLD_LOCAL);
        if (!lib) return;
        auto load = [&](auto& fn, const char* name) -> bool {
            fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(dlsym(lib, name));
            return fn != nullptr;
        };
        auto close_lib = [&] { dlclose(lib); };
#endif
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
        (void)load(g_vmm.graph_kernel_node_get_params, "cuGraphKernelNodeGetParams_v2");
        (void)load(g_vmm.func_get_param_info,          "cuFuncGetParamInfo");
        (void)load(g_vmm.kernel_get_function,          "cuKernelGetFunction");
        (void)load(g_vmm.func_get_name,                "cuFuncGetName");
        (void)load(g_vmm.kernel_get_name,              "cuKernelGetName");
        if (!ok || g_vmm.init(0) != CUDA_SUCCESS) {
            g_vmm.clear_ptrs();
            close_lib();
            return;
        }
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

/* ------------------------------------------------------------------ Per-stretch CUDA Graph tapes */

void extract_extra_arg_bytes(void* const* extra, bool* has_bytes, std::vector<uint8_t>* out) {
    if (!extra) return;
    const void* buf = nullptr;
    size_t      len = 0;
    for (size_t i = 0; extra[i] != CU_LAUNCH_PARAM_END; ++i) {
        if (extra[i] == CU_LAUNCH_PARAM_BUFFER_POINTER && extra[i + 1] != CU_LAUNCH_PARAM_END) {
            buf = extra[++i];
        } else if (extra[i] == CU_LAUNCH_PARAM_BUFFER_SIZE && extra[i + 1] != CU_LAUNCH_PARAM_END) {
            if (extra[i + 1]) len = *static_cast<const size_t*>(extra[i + 1]);
            ++i;
        }
    }
    if (buf && len > 0) {
        const auto* p = static_cast<const uint8_t*>(buf);
        out->assign(p, p + len);
        *has_bytes = true;
    }
}

const char* get_driver_kernel_name(const CUDA_KERNEL_NODE_PARAMS& drv) {
    const char* name = nullptr;
    if (drv.func && g_vmm.func_get_name) {
        if (g_vmm.func_get_name(&name, drv.func) == CUDA_SUCCESS && name && *name)
            return name;
    }
    if (drv.kern && g_vmm.kernel_get_name) {
        if (g_vmm.kernel_get_name(&name, drv.kern) == CUDA_SUCCESS && name && *name)
            return name;
    }
    if (!drv.func && drv.kern && g_vmm.kernel_get_function && g_vmm.func_get_name) {
        CUfunction fn = nullptr;
        if (g_vmm.kernel_get_function(&fn, drv.kern) == CUDA_SUCCESS && fn &&
            g_vmm.func_get_name(&name, fn) == CUDA_SUCCESS && name && *name) {
            return name;
        }
    }
    return nullptr;
}

void extract_driver_kernel_arg_bytes(const CUDA_KERNEL_NODE_PARAMS& drv,
                                     bool* has_bytes, std::vector<uint8_t>* out,
                                     std::string* out_name) {
    *has_bytes = false;
    out->clear();
    const char* kname = get_driver_kernel_name(drv);
    if (out_name) {
        if (kname) *out_name = kname;
        else       out_name->clear();
    }
    const bool is_opaque_driver_launch = (drv.extra != nullptr) || (!drv.func && drv.kern != nullptr);
    if (!cuda_tape::should_compare_cuda_kernel_args(kname, is_opaque_driver_launch)) {
        return;
    }
    if (drv.extra) {
        extract_extra_arg_bytes(drv.extra, has_bytes, out);
        if (*has_bytes) return;
    }
    if (!g_vmm.func_get_param_info || !drv.kernelParams) return;
    CUfunction fn = drv.func;
    if (!fn && drv.kern && g_vmm.kernel_get_function) {
        if (g_vmm.kernel_get_function(&fn, drv.kern) != CUDA_SUCCESS) fn = nullptr;
    }
    if (!fn) return;
    constexpr size_t kMaxParams     = 256;
    constexpr size_t kMaxTotalBytes = 65536;
    std::vector<uint8_t> buf;
    for (size_t pi = 0; pi < kMaxParams; ++pi) {
        size_t off = 0, sz = 0;
        const CUresult pr = g_vmm.func_get_param_info(fn, pi, &off, &sz);
        if (pr == CUDA_ERROR_INVALID_VALUE) {
            *has_bytes = true;
            *out = std::move(buf);
            return;
        }
        if (pr != CUDA_SUCCESS) return;
        if (sz == 0) continue;
        if (!drv.kernelParams[pi] || buf.size() + sz > kMaxTotalBytes) return;
        const auto* src = static_cast<const uint8_t*>(drv.kernelParams[pi]);
        buf.insert(buf.end(), src, src + sz);
    }
}

void extract_kernel_arg_bytes(cudaGraphNode_t node, const cudaKernelNodeParams& kp,
                              bool* has_bytes, std::vector<uint8_t>* out,
                              std::string* out_name) {
    *has_bytes = false;
    out->clear();
    if (out_name) out_name->clear();
    if (ensure_cuda_vmm() && g_vmm.graph_kernel_node_get_params) {
        CUDA_KERNEL_NODE_PARAMS drv {};
        if (g_vmm.graph_kernel_node_get_params(reinterpret_cast<CUgraphNode>(node), &drv) == CUDA_SUCCESS) {
            extract_driver_kernel_arg_bytes(drv, has_bytes, out, out_name);
            return;
        }
    }
    /* Never compare raw `kp.extra` bytes when kernel identity cannot be verified as Radiance-owned
     * (Radiance Runtime <<<>>> launches always use kernelParams, never CU_LAUNCH_PARAM_BUFFER_POINTER). */
    (void)kp;
}

struct RealCudaTapeOps {
    using StreamT = cudaStream_t;
    using EventT  = cudaEvent_t;
    using GraphT  = cudaGraph_t;
    using ExecT   = cudaGraphExec_t;

    void set_error(const char* msg) const {
        device_set_error("%s", msg ? msg : "cuda tape error");
    }

    int begin_capture(StreamT s) const {
        CUDA_TRY(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
        return RAD_OK;
    }

    int end_capture(StreamT s, GraphT* out_graph) const {
        CUDA_TRY(cudaStreamEndCapture(s, out_graph));
        return RAD_OK;
    }

    int capture_node_count(StreamT s, int* out_count) const {
        if (!out_count) return RAD_E_INVAL;
        *out_count = 0;
        cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
        cudaGraph_t g = nullptr;
        CUDA_TRY(cudaStreamGetCaptureInfo_v2(s, &st, nullptr, &g, nullptr, nullptr));
        if (st == cudaStreamCaptureStatusInvalidated) {
            device_set_error("cudaStreamGetCaptureInfo_v2: stream capture was invalidated");
            return RAD_E_STATE;
        }
        if (st != cudaStreamCaptureStatusActive || !g) return RAD_OK;
        size_t n = 0;
        CUDA_TRY(cudaGraphGetNodes(g, nullptr, &n));
        if (n > static_cast<size_t>(INT_MAX)) return RAD_E_FULL;
        *out_count = static_cast<int>(n);
        return RAD_OK;
    }

    int instantiate(GraphT g, ExecT* out_exec) const {
        CUDA_TRY(cudaGraphInstantiateWithFlags(out_exec, g, 0));
        return RAD_OK;
    }

    int launch(ExecT exec, StreamT s) const {
        CUDA_TRY(cudaGraphLaunch(exec, s));
        return RAD_OK;
    }

    void destroy_exec(ExecT exec) const {
        if (exec) CUDA_NOTE(cudaGraphExecDestroy(exec));
    }

    void destroy_graph(GraphT g) const {
        if (g) CUDA_NOTE(cudaGraphDestroy(g));
    }

    int create_event(EventT* out) const {
        CUDA_TRY(cudaEventCreateWithFlags(out, cudaEventDisableTiming));
        return RAD_OK;
    }

    void destroy_event(EventT ev) const {
        if (ev) CUDA_NOTE(cudaEventDestroy(ev));
    }

    int record_event_internal(EventT ev, StreamT s) const {
        CUDA_TRY(cudaEventRecord(ev, s));
        return RAD_OK;
    }

    int wait_event_internal(StreamT s, EventT ev) const {
        CUDA_TRY(cudaStreamWaitEvent(s, ev, 0));
        return RAD_OK;
    }

    int record_event_external(EventT ev, StreamT s) const {
        CUDA_TRY(cudaEventRecord(ev, s));
        return RAD_OK;
    }

    int wait_event_external(StreamT s, EventT ev) const {
        CUDA_TRY(cudaStreamWaitEvent(s, ev, 0));
        return RAD_OK;
    }

    int sync_stream(StreamT s) const {
        CUDA_TRY(cudaStreamSynchronize(s));
        return RAD_OK;
    }

    int query_event(EventT ev) const {
        const cudaError_t e = cudaEventQuery(ev);
        if (e == cudaSuccess) return 1;
        if (e == cudaErrorNotReady) {
            (void)cudaGetLastError();
            return 0;
        }
        (void)cudaGetLastError();
        return RAD_E_DEVICE;
    }

    int stream_is_capturing(StreamT s, bool* out_active) const {
        if (!out_active) return RAD_E_INVAL;
        *out_active = false;
        cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
        const cudaError_t e = cudaStreamIsCapturing(s, &st);
        if (e != cudaSuccess) {
            (void)cudaGetLastError();
            return RAD_E_DEVICE;
        }
        *out_active = (st == cudaStreamCaptureStatusActive);
        return RAD_OK;
    }

    int inspect_graph(GraphT g, cuda_tape::GraphSnapshot* out) const {
        if (!out) return RAD_E_INVAL;
        out->nodes.clear();
        out->edges.clear();

        size_t n_nodes = 0;
        CUDA_TRY(cudaGraphGetNodes(g, nullptr, &n_nodes));
        if (n_nodes == 0) return RAD_OK;
        if (n_nodes > static_cast<size_t>(INT_MAX)) return RAD_E_FULL;

        std::vector<cudaGraphNode_t> nodes(n_nodes);
        CUDA_TRY(cudaGraphGetNodes(g, nodes.data(), &n_nodes));
        out->nodes.resize(n_nodes);

        std::unordered_map<cudaGraphNode_t, int> node_idx;
        node_idx.reserve(n_nodes);
        for (size_t i = 0; i < n_nodes; ++i) {
            node_idx.emplace(nodes[i], static_cast<int>(i));
            cudaGraphNodeType ntype = cudaGraphNodeTypeEmpty;
            CUDA_TRY(cudaGraphNodeGetType(nodes[i], &ntype));
            cuda_tape::NodeDesc& nd = out->nodes[i];
            switch (ntype) {
                case cudaGraphNodeTypeKernel: {
                    /* Prefer Driver API cuGraphKernelNodeGetParams_v2 whenever available: it
                     * handles BOTH Runtime kernels and Driver/cuBLASLt CUkernel nodes uniformly
                     * without failing on CUDA 12.x/Blackwell cuLaunchKernelEx nodes. */
                    if (ensure_cuda_vmm() && g_vmm.graph_kernel_node_get_params) {
                        CUDA_KERNEL_NODE_PARAMS drv {};
                        const CUresult dr = g_vmm.graph_kernel_node_get_params(
                            reinterpret_cast<CUgraphNode>(nodes[i]), &drv);
                        if (dr == CUDA_SUCCESS) {
                            nd.kind       = cuda_tape::NodeKind::Kernel;
                            nd.rec_kind   = 0;
                            nd.func       = drv.func ? static_cast<const void*>(drv.func)
                                                     : static_cast<const void*>(drv.kern);
                            nd.grid[0]    = drv.gridDimX;
                            nd.grid[1]    = drv.gridDimY;
                            nd.grid[2]    = drv.gridDimZ;
                            nd.block[0]   = drv.blockDimX;
                            nd.block[1]   = drv.blockDimY;
                            nd.block[2]   = drv.blockDimZ;
                            nd.smem_bytes = drv.sharedMemBytes;
                            extract_driver_kernel_arg_bytes(drv, &nd.has_arg_bytes, &nd.arg_bytes,
                                                            &nd.func_name);
                            break;
                        }
                    }
                    cudaKernelNodeParams kp {};
                    CUDA_TRY(cudaGraphKernelNodeGetParams(nodes[i], &kp));
                    nd.kind       = cuda_tape::NodeKind::Kernel;
                    nd.rec_kind   = 0;
                    nd.func       = kp.func;
                    nd.grid[0]    = kp.gridDim.x;
                    nd.grid[1]    = kp.gridDim.y;
                    nd.grid[2]    = kp.gridDim.z;
                    nd.block[0]   = kp.blockDim.x;
                    nd.block[1]   = kp.blockDim.y;
                    nd.block[2]   = kp.blockDim.z;
                    nd.smem_bytes = kp.sharedMemBytes;
                    extract_kernel_arg_bytes(nodes[i], kp, &nd.has_arg_bytes, &nd.arg_bytes,
                                             &nd.func_name);
                    break;
                }
                case cudaGraphNodeTypeMemcpy: {
                    cudaMemcpy3DParms mp {};
                    CUDA_TRY(cudaGraphMemcpyNodeGetParams(nodes[i], &mp));
                    nd.kind       = cuda_tape::NodeKind::Memcpy;
                    nd.rec_kind   = 0;
                    nd.src_ptr    = mp.srcPtr.ptr;
                    nd.dst_ptr    = mp.dstPtr.ptr;
                    nd.src_array  = mp.srcArray;
                    nd.dst_array  = mp.dstArray;
                    nd.src_pos[0] = mp.srcPos.x;
                    nd.src_pos[1] = mp.srcPos.y;
                    nd.src_pos[2] = mp.srcPos.z;
                    nd.dst_pos[0] = mp.dstPos.x;
                    nd.dst_pos[1] = mp.dstPos.y;
                    nd.dst_pos[2] = mp.dstPos.z;
                    nd.src_pitch  = mp.srcPtr.pitch;
                    nd.dst_pitch  = mp.dstPtr.pitch;
                    nd.width      = mp.extent.width;
                    nd.height     = mp.extent.height;
                    nd.depth      = mp.extent.depth;
                    nd.copy_kind  = static_cast<int>(mp.kind);
                    break;
                }
                case cudaGraphNodeTypeMemset: {
                    cudaMemsetParams ms {};
                    CUDA_TRY(cudaGraphMemsetNodeGetParams(nodes[i], &ms));
                    nd.kind      = cuda_tape::NodeKind::Memset;
                    nd.rec_kind  = 0;
                    nd.dst_ptr   = ms.dst;
                    nd.dst_pitch = ms.pitch;
                    nd.fill_val  = static_cast<int>(ms.value);
                    nd.elem_size = ms.elementSize;
                    nd.width     = ms.width;
                    nd.height    = ms.height;
                    break;
                }
                case cudaGraphNodeTypeHost: {
                    cudaHostNodeParams hp {};
                    CUDA_TRY(cudaGraphHostNodeGetParams(nodes[i], &hp));
                    nd.kind      = cuda_tape::NodeKind::Host;
                    nd.rec_kind  = 0;
                    nd.host_fn   = reinterpret_cast<const void*>(hp.fn);
                    nd.host_data = hp.userData;
                    if (hp.fn == cuda_host_memset_replay_cb && hp.userData) {
                        nd.is_host_memset = true;
                        nd.host_memset =
                            *static_cast<const cuda_tape::HostMemsetPayload*>(hp.userData);
                    }
                    break;
                }
                case cudaGraphNodeTypeEventRecord: {
                    cudaEvent_t ev = nullptr;
                    CUDA_TRY(cudaGraphEventRecordNodeGetEvent(nodes[i], &ev));
                    nd.kind      = cuda_tape::NodeKind::EventRecord;
                    nd.rec_kind  = 1;
                    nd.event_ptr = static_cast<const void*>(ev);
                    break;
                }
                case cudaGraphNodeTypeWaitEvent: {
                    cudaEvent_t ev = nullptr;
                    CUDA_TRY(cudaGraphEventWaitNodeGetEvent(nodes[i], &ev));
                    nd.kind      = cuda_tape::NodeKind::EventWait;
                    nd.rec_kind  = 1;
                    nd.event_ptr = static_cast<const void*>(ev);
                    break;
                }
                case cudaGraphNodeTypeEmpty:
                    nd.kind     = cuda_tape::NodeKind::Empty;
                    nd.rec_kind = 1;
                    break;
                default:
                    nd.kind       = cuda_tape::NodeKind::Other;
                    nd.rec_kind   = 0;
                    nd.other_type = static_cast<int>(ntype);
                    break;
            }
        }

        size_t n_edges = 0;
        CUDA_TRY(cudaGraphGetEdges(g, nullptr, nullptr, &n_edges));
        if (n_edges > 0) {
            std::vector<cudaGraphNode_t> from(n_edges), to(n_edges);
            CUDA_TRY(cudaGraphGetEdges(g, from.data(), to.data(), &n_edges));
            out->edges.reserve(n_edges);
            for (size_t i = 0; i < n_edges; ++i) {
                auto fi = node_idx.find(from[i]);
                auto ti = node_idx.find(to[i]);
                if (fi != node_idx.end() && ti != node_idx.end()) {
                    out->edges.emplace_back(fi->second, ti->second);
                }
            }
        }
        return RAD_OK;
    }
};

/* Leaky heap singleton avoids static-destruction-order hazards against CUDA teardown at exit. */
cuda_tape::TapeEngine<RealCudaTapeOps>& cuda_tape_engine() {
    static auto* eng = new cuda_tape::TapeEngine<RealCudaTapeOps>();
    return *eng;
}

void cuda_tape_forget_stream(cudaStream_t s) {
    cuda_tape_engine().forget_stream(s);
}
void cuda_tape_forget_event(cudaEvent_t ev) {
    cuda_tape_engine().forget_event(ev);
}
bool cuda_tape_is_capturing_stream(cudaStream_t s) {
    return cuda_tape_engine().is_capturing_stream(s);
}
void cuda_tape_note_event_record(cudaEvent_t ev, cudaStream_t s) {
    cuda_tape_engine().note_event_record(ev, s);
}
void cuda_tape_note_event_wait(cudaStream_t s, cudaEvent_t ev) {
    cuda_tape_engine().note_event_wait(s, ev);
}
bool cuda_tape_is_event_captured(cudaEvent_t ev) {
    return cuda_tape_engine().is_event_captured(ev);
}
int cuda_tape_note_uncapturable(cudaStream_t s, const char* reason) {
    return cuda_tape_engine().note_uncapturable(s, reason);
}
cuda_tape::HostMemsetPayload* cuda_tape_alloc_host_memset(cudaStream_t s, void* dst, int value,
                                                           size_t bytes) {
    return cuda_tape_engine().alloc_captured_host_memset(s, dst, value, bytes);
}

void d_tape_set_stream(RadStream primary, RadStream secondary) {
    cuda_tape_engine().set_stream(reinterpret_cast<cudaStream_t>(primary),
                                  reinterpret_cast<cudaStream_t>(secondary));
}
int d_tape_begin(void) {
    return cuda_tape_engine().tape_begin();
}
int d_tape_mark(void) {
    return cuda_tape_engine().tape_mark();
}
int d_tape_cut(void) {
    return cuda_tape_engine().tape_cut();
}
void d_tape_pause(int on) {
    cuda_tape_engine().tape_pause(on);
}
RadTape d_tape_end(int keep) {
    return cuda_tape_engine().tape_end(keep);
}
int d_tape_len(RadTape t) {
    return cuda_tape_engine().tape_len(t);
}
int d_tape_play(RadTape t, int from, int to) {
    return cuda_tape_engine().tape_play(t, from, to);
}
int d_tape_diff(RadTape a, RadTape b, char* why, int cap) {
    return cuda_tape_engine().tape_diff(a, b, why, cap);
}
void d_tape_destroy(RadTape t) {
    cuda_tape_engine().tape_destroy(t);
}
int d_tape_record(RadTape t, int i, int* kind, uint32_t* queue) {
    return cuda_tape_engine().tape_record(t, i, kind, queue);
}
int d_tape_set_overlap(RadTape t, int i, int on) {
    return cuda_tape_engine().tape_set_overlap(t, i, on);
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
    .tape_begin          = d_tape_begin,
    .tape_mark           = d_tape_mark,
    .tape_pause          = d_tape_pause,
    .tape_end            = d_tape_end,
    .tape_len            = d_tape_len,
    .tape_play           = d_tape_play,
    .tape_diff           = d_tape_diff,
    .tape_destroy        = d_tape_destroy,
    .tape_record         = d_tape_record,
    .tape_set_overlap    = d_tape_set_overlap,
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
    .cards_claim         = d_cards_claim,
    .memcpy_2d_cvt_async = d_memcpy_2d_cvt_async,
    .tape_set_stream     = d_tape_set_stream,
    .tape_cut            = d_tape_cut,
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
