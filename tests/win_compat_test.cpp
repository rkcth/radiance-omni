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
#include "mm/media.h"
#include "plugin/registry.h"
#include "rad_abi.h"
#include "rad_builder.h"
#ifdef RAD_OMNI_ONLY
#include "config/omni_auto_defaults.h"
#include "rad_core.h"
#endif
#ifdef _WIN32
#include "diag/diag.h"
#include "sysinfo_win32.h"
#endif

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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

#ifndef RAD_HAVE_FFMPEG
/* 8. Native Windows WIC (windowscodecs.dll) image decoding: PNG RGB/RGBA, JPEG RGB,
 *    EXIF Orientation=6 rotation, max_source_pixels decompression-bomb guard, corrupt/empty
 *    error handling, and clean RAD_E_UNSUPPORTED for video/audio. */
TEST(win32_wic_image_decode) {
    CHECK(rad::mm::image_decoder_available());
    CHECK(!rad::mm::decoder_available());
    const std::string ver = rad::mm::decoder_version();
    CHECK(ver.find("Windows WIC") != std::string::npos);

    /* Valid 2x2 8-bit RGB PNG: (255,0,0), (0,255,0), (0,0,255), (255,255,0). */
    static const uint8_t kPng2x2Rgb[77] = {
        0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52,
        0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x02, 0x08, 0x02, 0x00, 0x00, 0x00, 0xfd, 0xd4, 0x9a,
        0x73, 0x00, 0x00, 0x00, 0x14, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9c, 0x63, 0xf8, 0xcf, 0xc0, 0xc0,
        0x00, 0xc2, 0x0c, 0xff, 0xff, 0xff, 0x67, 0x00, 0x00, 0x1e, 0xef, 0x04, 0xfc, 0xa3, 0xc8, 0xb4,
        0xf7, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82,
    };

    /* Valid 2x2 8-bit RGBA PNG: (255,0,0,255), (0,255,0,128), (0,0,255,64), (200,100,50,0). */
    static const uint8_t kPng2x2Rgba[80] = {
        0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52,
        0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x02, 0x08, 0x06, 0x00, 0x00, 0x00, 0x72, 0xb6, 0x0d,
        0x24, 0x00, 0x00, 0x00, 0x17, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9c, 0x63, 0xf8, 0xcf, 0xc0, 0xf0,
        0x1f, 0x08, 0x1b, 0x18, 0x80, 0xb4, 0xc3, 0x89, 0x14, 0x23, 0x06, 0x00, 0x3b, 0xd1, 0x06, 0x1b,
        0xbf, 0x97, 0x9a, 0x1e, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82,
    };

    /* Valid 2x2 baseline JPEG (4:4:4, q=98): red, green, blue, yellow. */
    static const uint8_t kJpg2x2Rgb[451] = {
        0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10, 0x4a, 0x46, 0x49, 0x46, 0x00, 0x01, 0x01, 0x00, 0x00, 0x01,
        0x00, 0x01, 0x00, 0x00, 0xff, 0xdb, 0x00, 0x43, 0x00, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
        0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x02, 0x01, 0x01, 0x01, 0x01, 0x01, 0x02, 0x01,
        0x01, 0x01, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x03, 0x03, 0x04, 0x03, 0x03,
        0x03, 0x03, 0x03, 0x02, 0x02, 0x03, 0x04, 0x03, 0x03, 0x04, 0x04, 0x04, 0x04, 0x04, 0x02, 0x03,
        0x05, 0x05, 0x04, 0x04, 0x05, 0x04, 0x04, 0x04, 0x04, 0xff, 0xdb, 0x00, 0x43, 0x01, 0x01, 0x01,
        0x01, 0x01, 0x01, 0x01, 0x02, 0x01, 0x01, 0x02, 0x04, 0x03, 0x02, 0x03, 0x04, 0x04, 0x04, 0x04,
        0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04,
        0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04,
        0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0xff, 0xc0,
        0x00, 0x11, 0x08, 0x00, 0x02, 0x00, 0x02, 0x03, 0x01, 0x11, 0x00, 0x02, 0x11, 0x01, 0x03, 0x11,
        0x01, 0xff, 0xc4, 0x00, 0x14, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0a, 0xff, 0xc4, 0x00, 0x1c, 0x10, 0x00, 0x02, 0x02, 0x03,
        0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x05, 0x02, 0x03,
        0x04, 0x07, 0x08, 0x06, 0x00, 0xff, 0xc4, 0x00, 0x15, 0x01, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x06, 0x0a, 0xff, 0xc4, 0x00, 0x1c,
        0x11, 0x00, 0x03, 0x00, 0x03, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x02, 0x03, 0x04, 0x01, 0x05, 0x06, 0x07, 0x08, 0x09, 0xff, 0xda, 0x00, 0x0c, 0x03, 0x01,
        0x00, 0x02, 0x11, 0x03, 0x11, 0x00, 0x3f, 0x00, 0x41, 0xdc, 0x07, 0xaa, 0xf5, 0x83, 0xee, 0x12,
        0xe2, 0x97, 0x8f, 0x35, 0xc7, 0x82, 0x72, 0xe9, 0xcf, 0x24, 0xeb, 0x86, 0xae, 0x1c, 0x35, 0xf1,
        0xeb, 0xd8, 0xb4, 0x6b, 0x95, 0x91, 0xe3, 0x93, 0x5d, 0x91, 0x93, 0x93, 0x91, 0x65, 0x26, 0xcb,
        0x6d, 0xb6, 0xc9, 0xce, 0x73, 0xb2, 0x64, 0xca, 0x52, 0x99, 0x24, 0x92, 0x49, 0xfa, 0x43, 0xfe,
        0x9e, 0xee, 0x36, 0xfc, 0x5f, 0xd2, 0xaf, 0x61, 0xb8, 0xee, 0x3a, 0xa6, 0x41, 0xa8, 0x83, 0xb9,
        0xeb, 0x66, 0x96, 0x59, 0x8c, 0x91, 0x34, 0xd3, 0x23, 0x7f, 0xb0, 0x52, 0x27, 0x9d, 0x0a, 0xc8,
        0x29, 0x28, 0x4a, 0x80, 0x56, 0xa5, 0x2c, 0x45, 0x6b, 0x58, 0x88, 0x00, 0xe0, 0x71, 0x8c, 0x61,
        0x0c, 0xbe, 0xbe, 0xf8, 0x17, 0xc8, 0x52, 0xaf, 0xbf, 0xef, 0xf8, 0x8d, 0x46, 0xcf, 0x7b, 0xb3,
        0x1c, 0x59, 0x6d, 0xb6, 0x6b, 0x62, 0xa6, 0xbb, 0x2b, 0xa7, 0x18, 0x75, 0x35, 0x55, 0x4b, 0x92,
        0x6e, 0xa2, 0x9a, 0x1c, 0x66, 0xe7, 0xbd, 0xc6, 0x6d, 0x6b, 0x4c, 0x98, 0xc2, 0x23, 0x2c, 0xe7,
        0x3f, 0xff, 0xd9,
    };

    /* Valid 2x1 JPEG (red, blue) with EXIF Orientation=6 (Rotate 90 CW -> 1x2: top=red, bottom=blue). */
    static const uint8_t kJpg2x1ExifRot6[362] = {
        0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10, 0x4a, 0x46, 0x49, 0x46, 0x00, 0x01, 0x01, 0x00, 0x00, 0x01,
        0x00, 0x01, 0x00, 0x00, 0xff, 0xe1, 0x00, 0x22, 0x45, 0x78, 0x69, 0x66, 0x00, 0x00, 0x4d, 0x4d,
        0x00, 0x2a, 0x00, 0x00, 0x00, 0x08, 0x00, 0x01, 0x01, 0x12, 0x00, 0x03, 0x00, 0x00, 0x00, 0x01,
        0x00, 0x06, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff, 0xdb, 0x00, 0x43, 0x00, 0x01, 0x01, 0x01,
        0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x02, 0x01, 0x01, 0x01,
        0x01, 0x01, 0x02, 0x01, 0x01, 0x01, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x03,
        0x03, 0x04, 0x03, 0x03, 0x03, 0x03, 0x03, 0x02, 0x02, 0x03, 0x04, 0x03, 0x03, 0x04, 0x04, 0x04,
        0x04, 0x04, 0x02, 0x03, 0x05, 0x05, 0x04, 0x04, 0x05, 0x04, 0x04, 0x04, 0x04, 0xff, 0xdb, 0x00,
        0x43, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x02, 0x01, 0x01, 0x02, 0x04, 0x03, 0x02, 0x03,
        0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04,
        0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04,
        0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04,
        0x04, 0x04, 0xff, 0xc0, 0x00, 0x11, 0x08, 0x00, 0x01, 0x00, 0x02, 0x03, 0x01, 0x11, 0x00, 0x02,
        0x11, 0x01, 0x03, 0x11, 0x01, 0xff, 0xc4, 0x00, 0x14, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0a, 0xff, 0xc4, 0x00, 0x1b, 0x10,
        0x00, 0x00, 0x07, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x03, 0x05, 0x06, 0x07, 0x36, 0x76, 0xb4, 0xff, 0xc4, 0x00, 0x15, 0x01, 0x01, 0x01, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x05, 0x0a, 0xff,
        0xc4, 0x00, 0x1c, 0x11, 0x00, 0x00, 0x07, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x07, 0x08, 0x38, 0x76, 0xb5, 0x05, 0x06, 0xff, 0xda, 0x00,
        0x0c, 0x03, 0x01, 0x00, 0x02, 0x11, 0x03, 0x11, 0x00, 0x3f, 0x00, 0x22, 0xd2, 0x0d, 0xf9, 0xef,
        0xaf, 0x53, 0xed, 0x3c, 0x5a, 0x73, 0x13, 0x84, 0x28, 0xdd, 0x53, 0xcf, 0x64, 0x13, 0x05, 0xbc,
        0xd9, 0x82, 0xab, 0xd9, 0x7b, 0xba, 0x86, 0x87, 0xff, 0xd9,
    };

    /* 1. Exact 2x2 PNG RGB decode. */
    {
        rad::mm::Frame f;
        std::string why;
        REQUIRE_EQ(rad::mm::decode_image(kPng2x2Rgb, sizeof(kPng2x2Rgb), 1024, &f, &why), RAD_OK);
        CHECK_EQ(f.w, 2);
        CHECK_EQ(f.h, 2);
        REQUIRE_EQ(f.rgb.size(), (size_t)12);
        const uint8_t expected[12] = {
            255, 0, 0,   0, 255, 0,
            0, 0, 255,   255, 255, 0,
        };
        CHECK_EQ(std::memcmp(f.rgb.data(), expected, sizeof(expected)), 0);
    }

    /* 2. Exact 2x2 PNG RGBA decode + RGB drop-alpha parity. */
    {
        rad::mm::FrameRGBA fa;
        std::string why;
        REQUIRE_EQ(rad::mm::decode_image_rgba(kPng2x2Rgba, sizeof(kPng2x2Rgba), 1024, &fa, &why), RAD_OK);
        CHECK_EQ(fa.w, 2);
        CHECK_EQ(fa.h, 2);
        REQUIRE_EQ(fa.rgba.size(), (size_t)16);
        const uint8_t expected_rgba[16] = {
            255, 0, 0, 255,    0, 255, 0, 128,
            0, 0, 255, 64,     200, 100, 50, 0,
        };
        CHECK_EQ(std::memcmp(fa.rgba.data(), expected_rgba, sizeof(expected_rgba)), 0);

        rad::mm::Frame frgb;
        REQUIRE_EQ(rad::mm::decode_image(kPng2x2Rgba, sizeof(kPng2x2Rgba), 1024, &frgb, &why), RAD_OK);
        CHECK_EQ(frgb.w, 2);
        CHECK_EQ(frgb.h, 2);
        REQUIRE_EQ(frgb.rgb.size(), (size_t)12);
        const uint8_t expected_rgb[12] = {
            255, 0, 0,    0, 255, 0,
            0, 0, 255,    200, 100, 50,
        };
        CHECK_EQ(std::memcmp(frgb.rgb.data(), expected_rgb, sizeof(expected_rgb)), 0);
    }

    /* 3. Valid 2x2 JPEG RGB decode. */
    {
        rad::mm::Frame f;
        std::string why;
        REQUIRE_EQ(rad::mm::decode_image(kJpg2x2Rgb, sizeof(kJpg2x2Rgb), 1024, &f, &why), RAD_OK);
        CHECK_EQ(f.w, 2);
        CHECK_EQ(f.h, 2);
        REQUIRE_EQ(f.rgb.size(), (size_t)12);
        const uint8_t expected[12] = {
            255, 0, 0,   0, 255, 0,
            0, 0, 255,   255, 255, 0,
        };
        for (size_t i = 0; i < 12; ++i) {
            const int diff = std::abs((int)f.rgb[i] - (int)expected[i]);
            CHECK(diff <= 16);
        }
    }

    /* 4. EXIF Orientation=6 (Rotate 90 CW): 2x1 (red, blue) -> 1x2 (top=red, bottom=blue). */
    {
        rad::mm::Frame f;
        std::string why;
        REQUIRE_EQ(rad::mm::decode_image(kJpg2x1ExifRot6, sizeof(kJpg2x1ExifRot6), 1024, &f, &why), RAD_OK);
        CHECK_EQ(f.w, 1);
        CHECK_EQ(f.h, 2);
        REQUIRE_EQ(f.rgb.size(), (size_t)6);
        CHECK(f.rgb[0] > 230 && f.rgb[1] < 25 && f.rgb[2] < 25);  /* top pixel: red */
        CHECK(f.rgb[3] < 25  && f.rgb[4] < 25 && f.rgb[5] > 230); /* bottom pixel: blue */
    }

    /* 5. max_source_pixels decompression-bomb guard (2x2 = 4 pixels > limit 2). */
    {
        rad::mm::Frame f;
        std::string why;
        const int rc = rad::mm::decode_image(kPng2x2Rgb, sizeof(kPng2x2Rgb), /*max_pixels=*/2, &f, &why);
        CHECK_EQ(rc, RAD_E_INVAL);
        CHECK(!why.empty());
        CHECK_EQ(f.w, 0);
        CHECK(f.rgb.empty());
    }

    /* 6. Corrupt / empty / null bytes rejected cleanly without crashing or leaking. */
    {
        rad::mm::Frame f;
        std::string why;
        CHECK_EQ(rad::mm::decode_image(nullptr, 0, 1024, &f, &why), RAD_E_INVAL);
        const uint8_t junk[16] = { 0xde, 0xad, 0xbe, 0xef, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
        CHECK_EQ(rad::mm::decode_image(junk, sizeof(junk), 1024, &f, &why), RAD_E_INVAL);
        CHECK(!why.empty());
        CHECK_EQ(rad::mm::decode_image(kPng2x2Rgb, 12, 1024, &f, &why), RAD_E_INVAL);
    }

    /* 7. Video and audio decode return clean RAD_E_UNSUPPORTED mentioning FFmpeg + WIC. */
    {
        rad::mm::Video vid;
        std::vector<float> pcm;
        std::string why_v, why_a;
        const uint8_t dummy[4] = { 0, 1, 2, 3 };
        CHECK_EQ(rad::mm::decode_video(dummy, sizeof(dummy), nullptr, nullptr, 1024, &vid, &why_v),
                 RAD_E_UNSUPPORTED);
        CHECK(why_v.find("FFmpeg") != std::string::npos);
        CHECK(why_v.find("WIC") != std::string::npos);
        CHECK_EQ(rad::mm::decode_audio(dummy, sizeof(dummy), 16000, 1024, &pcm, &why_a),
                 RAD_E_UNSUPPORTED);
        CHECK(why_a.find("FFmpeg") != std::string::npos);
        CHECK(why_a.find("WIC") != std::string::npos);
    }
}
#endif  /* !RAD_HAVE_FFMPEG */
#endif  /* _WIN32 */

#ifdef RAD_OMNI_ONLY
/* 9. 16 GB VRAM / 32 GB RAM Vision policy: disabled by default, while explicit
 *    --mm-max-patches 2048 enables vision and auto-places the tower in RAM on <= 18 GiB VRAM. */
TEST(vision_16gb_32gb_explicit_opt_in) {
    constexpr int64_t kMiB = 1LL << 20;
    constexpr int64_t kGiB = 1LL << 30;
    auto empty_env = [](const char*) -> const char* { return nullptr; };

    rad::omni::AutoPolicyContext ctx;
    ctx.gpu_arch                      = "sm_120";
    ctx.device_backend                = "cuda";
    ctx.tp                            = 1;
    ctx.min_card_vram_bytes           = 16LL * kGiB;
    ctx.min_card_free_vram_bytes      = (int64_t)(15.0 * kGiB);
    ctx.host_mem_total_bytes          = (int64_t)(31.1 * kGiB);
    ctx.host_mem_avail_bytes          = 20LL * kGiB;
    ctx.host_mem_usable_bytes         = 16LL * kGiB;
    ctx.model_arch                    = "qwen4exp";
    ctx.model_name                    = "Qwen4-35B-A3B";
    ctx.model_n_ctx_train             = 262144;
    ctx.model_head_dim                = 256;
    ctx.model_gqa                     = 12;
    ctx.static_weight_bytes_per_card  = (int64_t)(8.0 * kGiB); /* non-tight static headroom */
    ctx.vision_tower_bytes_per_card   = (int64_t)(1.65 * kGiB);
    ctx.vision_tower_present          = 1;
    ctx.static_weights_include_vision = true;
    ctx.embed_bytes_per_card          = (int64_t)(1.60 * kGiB);
    ctx.kv_bytes_per_tok_bf16         = 40960;
    ctx.kv_fixed_bytes_per_seq        = 150LL * kMiB;
    ctx.has_kv_i8_ops                 = true;
    ctx.probe.enc_merge               = 4;
    ctx.container_kind                = "omni";
    ctx.is_omni_container             = true;

    /* Default: 16 GB VRAM + 32 GB RAM auto-disables vision (mm_max_patches == 0). */
    {
        rad::Config c;
        const char* argv[] = { "radiance", "--model", "dummy.omni" };
        REQUIRE_EQ(rad::config_parse(3, (char**)argv, &c), RAD_OK);
        rad::omni::ResolvedDefaults rd;
        rad::omni::resolve_auto_defaults(ctx, &c, &rd, empty_env);
        CHECK_EQ(c.mm_max_patches, 0);
        CHECK_EQ(c.tower_placement, rad::TablePlacement::Vram);
    }

    /* Explicit 1-line opt-in (--mm-max-patches 2048): respected AND auto-places tower in RAM! */
    {
        rad::Config c;
        const char* argv[] = { "radiance", "--model", "dummy.omni", "--mm-max-patches", "2048" };
        REQUIRE_EQ(rad::config_parse(5, (char**)argv, &c), RAD_OK);
        rad::omni::ResolvedDefaults rd;
        rad::omni::resolve_auto_defaults(ctx, &c, &rd, empty_env);
        CHECK_EQ(c.mm_max_patches, 2048);
        CHECK_EQ(c.tower_placement, rad::TablePlacement::Ram);
    }

    /* Tight-RAM 32 GB desktop (5 GiB usable RAM -> passes 1 GiB tight margin): still auto-places in RAM! */
    {
        auto ctx_tight_ram = ctx;
        ctx_tight_ram.host_mem_avail_bytes  = 8LL * kGiB;
        ctx_tight_ram.host_mem_usable_bytes = 5LL * kGiB;
        rad::Config c;
        const char* argv[] = { "radiance", "--model", "dummy.omni", "--mm-max-patches", "2048" };
        REQUIRE_EQ(rad::config_parse(5, (char**)argv, &c), RAD_OK);
        rad::omni::ResolvedDefaults rd;
        rad::omni::resolve_auto_defaults(ctx_tight_ram, &c, &rd, empty_env);
        CHECK_EQ(c.mm_max_patches, 2048);
        CHECK_EQ(c.tower_placement, rad::TablePlacement::Ram);
    }

    /* Explicit --mm-max-patches 2048 --vision-tower-placement vram: user VRAM override wins! */
    {
        rad::Config c;
        const char* argv[] = {
            "radiance", "--model", "dummy.omni",
            "--mm-max-patches", "2048", "--vision-tower-placement", "vram"
        };
        REQUIRE_EQ(rad::config_parse(7, (char**)argv, &c), RAD_OK);
        rad::omni::ResolvedDefaults rd;
        rad::omni::resolve_auto_defaults(ctx, &c, &rd, empty_env);
        CHECK_EQ(c.mm_max_patches, 2048);
        CHECK_EQ(c.tower_placement, rad::TablePlacement::Vram);
    }
}
#endif

RAD_TEST_MAIN()
