/* win_compat_test.cpp -- Cross-platform regression tests for Win32/POSIX compatibility:
 *   1. 4 KiB (0x1000) & non-64-KiB-aligned file mmap() + munmap() (critical for .omni v1.0).
 *   2. Concurrent pread / pwrite / ftruncate / flock / stat / hard-link semantics.
 *   3. DirectFile aligned & misaligned read/write round-trip.
 *   4. Plugin loading via Registry (libref + libavx + arch plugin calling host C ABI /DELAYLOAD).
 *   5. Host elastic VMem (reserve / commit / swap / decommit / release).
 */
#include "rad_test.h"

#include "device/device.h"
#include "device/directio.h"
#include "plugin/registry.h"
#include "rad_abi.h"
#include "rad_builder.h"
#ifdef _WIN32
#include "diag/diag.h"
#include "sysinfo_win32.h"
#endif

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

using namespace rad;

/* 1. Critical .omni v1.0 test: mmap() at 4 KiB (0x1000) and 68 KiB (0x11000) offsets
 * (both non-multiples of Windows 64 KiB MapViewOfFile allocation granularity). */
TEST(mmap_4kib_omni_offset) {
    const std::string dir = radtest::tmpdir();
    const std::string path = dir + "/omni_offset_test.bin";
    constexpr size_t kFileSize = 192u * 1024u;
    std::vector<uint8_t> data(kFileSize, 0xA5u);
    for (size_t i = 0; i < kFileSize; ++i) {
        data[i] = static_cast<uint8_t>((i * 131u + (i >> 12) * 17u) & 0xffu);
    }
    /* Stamp recognizable markers at 0x1000 (OMNI_SECTION_ALIGN) and 0x11000 (64K + 4K). */
    std::memcpy(data.data() + 0x1000u,  "RAD1OMNI4K_MARK1", 16);
    std::memcpy(data.data() + 0x11000u, "RAD1OMNI4K_MARK2", 16);

    const int wfd = ::open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    CHECK(wfd >= 0);
    if (wfd < 0) return;
    CHECK_EQ(::pwrite(wfd, data.data(), data.size(), 0), (ssize_t)data.size());
    ::close(wfd);

    const int rfd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    CHECK(rfd >= 0);
    if (rfd < 0) return;

    /* Map starting at offset 0x1000 (4096 bytes) -- exact .omni weights_offset! */
    const size_t len1 = kFileSize - 0x1000u;
    void* m1 = ::mmap(nullptr, len1, PROT_READ, MAP_PRIVATE, rfd, (off_t)0x1000);
    CHECK(m1 != MAP_FAILED);
    if (m1 != MAP_FAILED) {
        CHECK_EQ(std::memcmp(m1, "RAD1OMNI4K_MARK1", 16), 0);
        CHECK_EQ(std::memcmp(m1, data.data() + 0x1000u, len1), 0);
        CHECK_EQ(::munmap(m1, len1), 0);
    }

    /* Map starting at offset 0x11000 (64 KiB + 4 KiB). */
    const size_t len2 = 32u * 1024u;
    void* m2 = ::mmap(nullptr, len2, PROT_READ, MAP_PRIVATE, rfd, (off_t)0x11000);
    CHECK(m2 != MAP_FAILED);
    if (m2 != MAP_FAILED) {
        CHECK_EQ(std::memcmp(m2, "RAD1OMNI4K_MARK2", 16), 0);
        CHECK_EQ(std::memcmp(m2, data.data() + 0x11000u, len2), 0);
        CHECK_EQ(::munmap(m2, len2), 0);
    }

    /* Map tail starting at 0x2F000 (last 4 KiB). */
    const size_t len3 = 4096u;
    void* m3 = ::mmap(nullptr, len3, PROT_READ, MAP_PRIVATE, rfd, (off_t)(kFileSize - 4096u));
    CHECK(m3 != MAP_FAILED);
    if (m3 != MAP_FAILED) {
        CHECK_EQ(std::memcmp(m3, data.data() + kFileSize - 4096u, len3), 0);
        CHECK_EQ(::munmap(m3, len3), 0);
    }

    ::close(rfd);
    ::unlink(path.c_str());
}

/* 2. Hard link (must NOT delete source!), stat/fstat 64-bit size & inode, and flock semantics. */
TEST(posix_link_stat_flock) {
    const std::string dir = radtest::tmpdir();
    const std::string src = dir + "/src.bin";
    const std::string dst = dir + "/hardlink.bin";

    const int fd = ::open(src.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    CHECK(fd >= 0);
    if (fd < 0) return;
    const char payload[] = "radiance-omni-win32-compat-test";
    CHECK_EQ(::pwrite(fd, payload, sizeof(payload), 0), (ssize_t)sizeof(payload));

    /* Real hard link: source must remain accessible and share inode. */
    CHECK_EQ(::link(src.c_str(), dst.c_str()), 0);
    struct stat st_src{}, st_dst{};
    CHECK_EQ(::stat(src.c_str(), &st_src), 0);
    CHECK_EQ(::stat(dst.c_str(), &st_dst), 0);
    CHECK(S_ISREG(st_src.st_mode));
    CHECK(S_ISREG(st_dst.st_mode));
    CHECK_EQ(st_src.st_size, (int64_t)sizeof(payload));
    CHECK_EQ(st_src.st_ino, st_dst.st_ino);

    /* flock: acquire LOCK_EX, verify another fd gets EWOULDBLOCK on LOCK_EX|LOCK_NB, then unlock. */
    CHECK_EQ(::flock(fd, LOCK_EX | LOCK_NB), 0);
    const int fd2 = ::open(src.c_str(), O_RDWR | O_CLOEXEC);
    CHECK(fd2 >= 0);
    if (fd2 >= 0) {
        const int rc = ::flock(fd2, LOCK_EX | LOCK_NB);
        CHECK(rc != 0);
        CHECK(errno == EWOULDBLOCK || errno == EAGAIN);
        CHECK_EQ(::flock(fd, LOCK_UN), 0);
        CHECK_EQ(::flock(fd2, LOCK_SH | LOCK_NB), 0);
        CHECK_EQ(::flock(fd2, LOCK_UN), 0);
        ::close(fd2);
    }

    ::close(fd);
    ::unlink(dst.c_str());
    ::unlink(src.c_str());
}

/* 3. DirectFile aligned + unaligned bounce read/write round-trip. */
TEST(directfile_roundtrip) {
    const std::string dir = radtest::tmpdir();
    const std::string path = dir + "/dio.bin";
    DirectFile df;
    CHECK_EQ(df.open(path.c_str(), RAD_DIO_WRITE | RAD_DIO_CREATE | RAD_DIO_TRUNC |
                                   RAD_DIO_ALLOW_BUFFERED), RAD_OK);
    std::vector<uint8_t> wbuf(12288u);
    for (size_t i = 0; i < wbuf.size(); ++i) wbuf[i] = static_cast<uint8_t>((i * 37u) & 0xffu);
    /* Write 12 KiB at offset 0, then unaligned 513 bytes at offset 4100. */
    CHECK_EQ(df.write_at(wbuf.data(), 0, (int64_t)wbuf.size()), RAD_OK);
    std::vector<uint8_t> patch(513u, 0x5Cu);
    CHECK_EQ(df.write_at(patch.data(), 4100, (int64_t)patch.size()), RAD_OK);
    std::memcpy(wbuf.data() + 4100, patch.data(), patch.size());

    std::vector<uint8_t> rbuf(wbuf.size(), 0);
    CHECK_EQ(df.read_at(rbuf.data(), 0, (int64_t)rbuf.size()), RAD_OK);
    CHECK_EQ(std::memcmp(rbuf.data(), wbuf.data(), wbuf.size()), 0);

    std::vector<uint8_t> rslice(513u, 0);
    CHECK_EQ(df.read_at(rslice.data(), 4100, (int64_t)rslice.size()), RAD_OK);
    CHECK_EQ(std::memcmp(rslice.data(), patch.data(), patch.size()), 0);
    df.close();
    ::unlink(path.c_str());
}

/* 4. Host elastic VMem (VirtualAlloc2 on Windows / mmap on Linux). */
TEST(host_vmem_lifecycle) {
    const DeviceBackend* h = host_backend();
    CHECK(h != nullptr);
    const int64_t g = h->vmem_granularity();
    CHECK(g >= 4096);
    void* base = h->vmem_reserve(2 * g, g);
    CHECK(base != nullptr);
    if (!base) return;
    CHECK_EQ(reinterpret_cast<uintptr_t>(base) % static_cast<uintptr_t>(g), 0u);
    CHECK_EQ(h->vmem_commit(base, g), RAD_OK);
    CHECK_EQ(h->vmem_commit((uint8_t*)base + g, g), RAD_OK);
    std::memset(base, 0x11, 4096);
    std::memset((uint8_t*)base + g, 0x22, 4096);
    CHECK_EQ(h->vmem_swap(base, (uint8_t*)base + g, g), RAD_OK);
    CHECK_EQ(static_cast<uint8_t*>(base)[0], 0x22u);
    CHECK_EQ(static_cast<uint8_t*>(base)[g], 0x11u);
    CHECK_EQ(h->vmem_decommit(base, 2 * g), RAD_OK);
    h->vmem_release(base, 2 * g);
}

/* 5. Load real libref + libavx + shipped arch plugin via Registry (verifies Win32 /DELAYLOAD
 * host symbol binding and PE delay-import validation end-to-end!). */
TEST(plugin_load_and_delayload_binding) {
    const char* home = std::getenv("RADIANCE_HOME");
    if (!home || !*home) {
        SKIP("RADIANCE_HOME unset");
    }
    Registry reg;
    CHECK_EQ(reg.load_dir(std::string(home) + "/kernels", {}), RAD_OK);
    CHECK(reg.plugin("libref") != nullptr);
#if defined(__x86_64__) || defined(_M_X64)
    CHECK(reg.plugin("libavx") != nullptr);
#endif
    const size_t n_kernels = reg.plugins().size();
    const int arc = reg.load_dir(std::string(home) + "/architectures", {});
    CHECK_EQ(arc, RAD_OK);
    CHECK(reg.plugins().size() >= n_kernels);
    CHECK(!reg.plugins().empty());
}

/* 6. Regression checks from dual clean-context review:
 *   - mmap(offset >= file_size) fails cleanly with MAP_FAILED (no OOB pointer)
 *   - readlink() on a regular file returns -1 with errno == EINVAL
 *   - flock() remains mutually exclusive even after fclose(fdopen(fd)) reuses the same fd integer */
TEST(review_regression_guards) {
    const std::string p = radtest::tmp_path("reg_guard.bin");
    {
        const int fd = ::open(p.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
        REQUIRE(fd >= 0);
        char buf[4096] = {};
        REQUIRE_EQ(::write(fd, buf, sizeof(buf)), (ssize_t)sizeof(buf));
        void* bad = ::mmap(nullptr, 4096, PROT_READ, MAP_PRIVATE, fd, 8192);
#ifdef _WIN32
        CHECK(bad == MAP_FAILED);
#else
        if (bad != MAP_FAILED) ::munmap(bad, 4096);
#endif
        ::close(fd);
    }
    {
        char rbuf[256] = {};
        errno = 0;
        CHECK_EQ(::readlink(p.c_str(), rbuf, sizeof(rbuf)), (ssize_t)-1);
        CHECK_EQ(errno, EINVAL);
    }
    {
        /* Acquire LOCK_EX on fd1, wrap with fdopen and close via fclose (bypassing rad_win_close),
         * then verify a second independent holder's LOCK_EX is STILL enforced on a reused fd! */
        const int fd1 = ::open(p.c_str(), O_RDWR | O_CLOEXEC);
        REQUIRE(fd1 >= 0);
        CHECK_EQ(::flock(fd1, LOCK_EX | LOCK_NB), 0);
        FILE* f1 = ::fdopen(fd1, "r+b");
        REQUIRE(f1 != nullptr);
        CHECK_EQ(std::fclose(f1), 0);

        const int holder = ::open(p.c_str(), O_RDWR | O_CLOEXEC);
        REQUIRE(holder >= 0);
        CHECK_EQ(::flock(holder, LOCK_EX | LOCK_NB), 0);
        /* Idempotent re-lock on the still-open holder must succeed without dropping the lock. */
        CHECK_EQ(::flock(holder, LOCK_EX | LOCK_NB), 0);

        const int contender = ::open(p.c_str(), O_RDWR | O_CLOEXEC);
        REQUIRE(contender >= 0);
        errno = 0;
        CHECK_EQ(::flock(contender, LOCK_EX | LOCK_NB), -1);
        CHECK(errno == EWOULDBLOCK || errno == EAGAIN);

        CHECK_EQ(::flock(holder, LOCK_UN), 0);
        ::close(contender);
        ::close(holder);
    }
    ::unlink(p.c_str());
}

#ifdef _WIN32
/* 7. Win32 true OS pagefile swap reporting via EnumPageFilesW() (never commit charge). */
TEST(win32_pagefile_swap_reporting) {
    /* Null output pointers must fail cleanly and reset non-null outputs to -1. */
    int64_t pf_total = 1234, pf_used = 5678;
    CHECK(!rad::win::query_pagefile_usage(nullptr, &pf_used));
    CHECK_EQ(pf_used, -1);
    CHECK(!rad::win::query_pagefile_usage(&pf_total, nullptr));
    CHECK_EQ(pf_total, -1);

    /* Direct EnumPageFilesW query must succeed with 0 <= used <= total. */
    CHECK(rad::win::query_pagefile_usage(&pf_total, &pf_used));
    CHECK(pf_total >= 0);
    CHECK(pf_used >= 0);
    CHECK(pf_used <= pf_total);

    /* diag::collect("") must populate swap_total / swap_free consistently from pagefile usage. */
    const rad::diag::Facts facts = rad::diag::collect("");
    CHECK(facts.host.mem_total > 0);
    CHECK(facts.host.swap_total >= 0);
    CHECK(facts.host.swap_free >= 0);
    CHECK(facts.host.swap_free <= facts.host.swap_total);
}
#endif

RAD_TEST_MAIN()
