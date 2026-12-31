/* sysinfo_win32.cpp -- Centralized Win32 host hardware & memory queries. */
#ifdef _WIN32

#include "sysinfo_win32.h"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <cpuid.h>
#endif

namespace rad {
namespace win {

bool query_mem_info(WinMemInfo* out) {
    if (!out) return false;
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (!GlobalMemoryStatusEx(&ms)) return false;
    out->total_phys     = static_cast<int64_t>(ms.ullTotalPhys);
    out->avail_phys     = static_cast<int64_t>(ms.ullAvailPhys);
    out->total_pagefile = static_cast<int64_t>(ms.ullTotalPageFile);
    out->avail_pagefile = static_cast<int64_t>(ms.ullAvailPageFile);
    return true;
}

namespace {

constexpr uint64_t kMaxInt64U = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());

uint64_t mul_sat_i64(uint64_t a, uint64_t b) {
    if (a == 0 || b == 0) return 0;
    if (a > kMaxInt64U / b) return kMaxInt64U;
    return a * b;
}

uint64_t add_sat_i64(uint64_t a, uint64_t b) {
    return (b > kMaxInt64U - a) ? kMaxInt64U : (a + b);
}

struct PageFileAccum {
    uint64_t page_size   = 4096;
    uint64_t total_bytes = 0;
    uint64_t used_bytes  = 0;
};

BOOL CALLBACK enum_pagefile_cb(LPVOID ctx_ptr,
                               PENUM_PAGE_FILE_INFORMATION info,
                               LPCWSTR /*filename*/) {
    if (!ctx_ptr || !info || info->cb < sizeof(ENUM_PAGE_FILE_INFORMATION)) return TRUE;
    auto* acc = static_cast<PageFileAccum*>(ctx_ptr);
    const uint64_t pf_total_pages = static_cast<uint64_t>(info->TotalSize);
    const uint64_t pf_used_pages =
        std::min<uint64_t>(static_cast<uint64_t>(info->TotalInUse), pf_total_pages);
    const uint64_t pf_total_bytes = mul_sat_i64(pf_total_pages, acc->page_size);
    const uint64_t pf_used_bytes =
        std::min(mul_sat_i64(pf_used_pages, acc->page_size), pf_total_bytes);
    acc->total_bytes = add_sat_i64(acc->total_bytes, pf_total_bytes);
    acc->used_bytes =
        std::min(add_sat_i64(acc->used_bytes, pf_used_bytes), acc->total_bytes);
    return TRUE;
}

}  /* namespace */

bool query_pagefile_usage(int64_t* total_bytes, int64_t* used_bytes) {
    if (total_bytes) *total_bytes = -1;
    if (used_bytes)  *used_bytes  = -1;
    if (!total_bytes || !used_bytes) return false;

    SYSTEM_INFO si{};
    GetSystemInfo(&si);
    PageFileAccum acc{};
    acc.page_size = si.dwPageSize ? static_cast<uint64_t>(si.dwPageSize) : 4096ull;

    if (!EnumPageFilesW(&enum_pagefile_cb, &acc)) return false;

    *total_bytes = static_cast<int64_t>(acc.total_bytes);
    *used_bytes  = static_cast<int64_t>(std::min(acc.used_bytes, acc.total_bytes));
    return true;
}

std::string query_cpu_brand() {
#if defined(__x86_64__) || defined(_M_X64)
    unsigned eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (!__get_cpuid(0x80000000u, &eax, &ebx, &ecx, &edx) || eax < 0x80000004u) {
        return "x86_64 CPU";
    }
    char brand[49];
    std::memset(brand, 0, sizeof(brand));
    for (unsigned i = 0; i < 3; ++i) {
        __get_cpuid(0x80000002u + i, &eax, &ebx, &ecx, &edx);
        std::memcpy(brand + i * 16 + 0,  &eax, 4);
        std::memcpy(brand + i * 16 + 4,  &ebx, 4);
        std::memcpy(brand + i * 16 + 8,  &ecx, 4);
        std::memcpy(brand + i * 16 + 12, &edx, 4);
    }
    const char* s = brand;
    while (*s == ' ' || *s == '\t') ++s;
    std::string out(s);
    while (!out.empty() && (out.back() == ' ' || out.back() == '\t')) out.pop_back();
    return out.empty() ? "x86_64 CPU" : out;
#else
    return "Windows CPU";
#endif
}

int query_logical_cpus() {
    DWORD n = GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
    if (n == 0) {
        SYSTEM_INFO si{};
        GetSystemInfo(&si);
        n = si.dwNumberOfProcessors ? si.dwNumberOfProcessors : 1u;
    }
    return static_cast<int>(n);
}

int query_physical_cores() {
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    if (len == 0) return query_logical_cpus();
    std::vector<uint8_t> buf(len);
    if (!GetLogicalProcessorInformationEx(
            RelationProcessorCore,
            reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()),
            &len)) {
        return query_logical_cpus();
    }
    int cores = 0;
    size_t off = 0;
    while (off + sizeof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX) <= len) {
        const auto* info = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(
            buf.data() + off);
        if (info->Size == 0) break;
        if (info->Relationship == RelationProcessorCore) ++cores;
        off += info->Size;
    }
    return cores > 0 ? cores : query_logical_cpus();
}

std::string query_os_version() {
    using RtlGetVersionFn = LONG(WINAPI*)(OSVERSIONINFOW*);
    HMODULE ntdll = GetModuleHandleW(L"ntdll.dll");
    if (ntdll) {
        auto fn = reinterpret_cast<RtlGetVersionFn>(GetProcAddress(ntdll, "RtlGetVersion"));
        if (fn) {
            OSVERSIONINFOW osv{};
            osv.dwOSVersionInfoSize = sizeof(osv);
            if (fn(&osv) == 0) {
                char buf[96];
                const char* name = (osv.dwMajorVersion == 10 && osv.dwBuildNumber >= 22000)
                                       ? "Windows 11"
                                       : "Windows";
                std::snprintf(buf, sizeof(buf), "%s (%lu.%lu.%lu)",
                              name,
                              (unsigned long)osv.dwMajorVersion,
                              (unsigned long)osv.dwMinorVersion,
                              (unsigned long)osv.dwBuildNumber);
                return std::string(buf);
            }
        }
    }
    return "Windows x64";
}

int64_t query_process_rss_bytes() {
    PROCESS_MEMORY_COUNTERS pmc{};
    pmc.cb = sizeof(pmc);
    if (!GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) return -1;
    return static_cast<int64_t>(pmc.WorkingSetSize);
}

}  /* namespace win */
}  /* namespace rad */

#endif /* _WIN32 */
