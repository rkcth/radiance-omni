/* persist_fs.h -- shared POSIX durability, ownership, and fingerprinting helpers for
 * write-on-close persistence (prefix cache snapshots and hot-expert VRAM residency snapshots).
 *
 * Every persistence writer follows the same crash-safe sequence:
 *   1. Create a unique temp file `<path>.tmp.XXXXXX` via mkostemp(O_CLOEXEC) (mode 0600, O_EXCL).
 *   2. Write full payload + checksum, fflush, fsync(fd), fclose (preserving first errno on error).
 *   3. Atomically rename `<tmp>` -> `<path>`.
 *   4. fsync() the parent directory so the rename survives sudden power loss.
 *
 * Every persistence reader opens with O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK (avoiding
 * FIFO/device-node blocking hangs), verifies S_ISREG + UID + mode via fstat() before clearing
 * O_NONBLOCK or allocating anything, and verifies (st_dev, st_ino) before any post-load unlink. */
#pragma once

#include "rad_core.h"

#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <string>

#include <fcntl.h>
#include <dirent.h>
#include <limits.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

namespace rad {
namespace persist {

/* Parent directory of `path`, or "." when `path` has no slash. */
inline std::string parent_dir_of(const std::string& path) {
    const size_t slash = path.find_last_of('/');
    if (slash == std::string::npos) return ".";
    if (slash == 0) return "/";
    return path.substr(0, slash);
}

/* Durable directory sync after rename() or unlink(). Returns true on success; logs a warning on
 * failure. */
inline bool fsync_parent_dir(const std::string& path, const char* tag) {
    const std::string dir = parent_dir_of(path);
    const int dfd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dfd < 0) {
        RAD_WARN("%s: cannot open parent directory %s for fsync: %s", tag, dir.c_str(),
                 std::strerror(errno));
        return false;
    }
    const int rc = ::fsync(dfd);
    const int saved = errno;
    ::close(dfd);
    if (rc != 0) {
        RAD_WARN("%s: fsync on parent directory %s failed: %s", tag, dir.c_str(),
                 std::strerror(saved));
        return false;
    }
    return true;
}

/* Create a unique, owner-only (0600), O_CLOEXEC temporary file beside `path` using mkostemp so
 * concurrent shutdowns or pre-existing `.tmp` files never race or collide. Acquires a non-blocking
 * exclusive flock on the fd so concurrent sweep_stale_tmp_files() skips active writers. */
inline int open_atomic_tmp(const std::string& path, std::string* tmp_path_out, int* errno_out) {
    if (errno_out) *errno_out = 0;
    if (path.empty() || path.back() == '/') {
        if (errno_out) *errno_out = EINVAL;
        return -1;
    }
    std::string tmpl = path + ".tmp.XXXXXX";
    const int fd = ::mkostemp(tmpl.data(), O_CLOEXEC);
    if (fd < 0) {
        if (errno_out) *errno_out = errno;
        return -1;
    }
    /* Defensive mode clamp (mkostemp uses 0600 on glibc, clamp explicitly regardless of umask). */
    (void)::fchmod(fd, 0600);
    /* Mark this temp file actively in use; automatically released when fd closes or process dies. */
    (void)::flock(fd, LOCK_EX | LOCK_NB);
    if (tmp_path_out) *tmp_path_out = std::move(tmpl);
    return fd;
}

/* Open `path` read-only without following symlinks and without blocking on FIFOs/device nodes,
 * then verify that it is a regular file owned by this process's effective UID and not writable by
 * group or others.
 * Returns:
 *   >= 0 : verified regular-file descriptor (O_NONBLOCK cleared; *st_out filled)
 *   -1   : open failed (`*err_out` is RAD_E_NOTFOUND on ENOENT, else RAD_E_IO)
 *   -2   : file exists (or symlink) but failed regular/ownership/permission verification
 *          (`*err_out` = RAD_E_FORMAT; caller must NOT unlink it). */
inline int open_owned_readonly(const std::string& path, struct stat* st_out, int* err_out) {
    if (err_out) *err_out = RAD_OK;
    const int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK);
    if (fd < 0) {
        if (errno == ELOOP) {
            if (err_out) *err_out = RAD_E_FORMAT;
            return -2;
        }
        if (err_out) *err_out = (errno == ENOENT) ? RAD_E_NOTFOUND : RAD_E_IO;
        return -1;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_uid != ::geteuid() ||
        (st.st_mode & (S_IWGRP | S_IWOTH)) != 0) {
        ::close(fd);
        if (err_out) *err_out = RAD_E_FORMAT;
        return -2;
    }
    const int fl = ::fcntl(fd, F_GETFL);
    if (fl >= 0 && (fl & O_NONBLOCK)) (void)::fcntl(fd, F_SETFL, fl & ~O_NONBLOCK);
    if (st_out) *st_out = st;
    return fd;
}

/* Unlink `path` ONLY if it still names the exact regular-file inode `(st_dev, st_ino)` we opened
 * and verified, preventing TOCTOU deletion of a concurrently replaced snapshot. */
inline void unlink_if_same_inode(const std::string& path, const struct stat& expected,
                                 const char* tag) {
    struct stat cur{};
    if (::lstat(path.c_str(), &cur) != 0) return;
    if (!S_ISREG(cur.st_mode) || cur.st_dev != expected.st_dev || cur.st_ino != expected.st_ino)
        return;
    if (::unlink(path.c_str()) == 0)
        (void)fsync_parent_dir(path, tag);
}

/* Sweep abandoned `<path>.tmp.XXXXXX` temp files left behind by a SIGKILL / OOM / power loss
 * mid-write so repeated interrupted shutdowns cannot fill the disk. Only unlinks regular files
 * owned by geteuid() on which a non-blocking exclusive flock succeeds (skipping any temp file
 * actively being written by another live process). Returns number of stale files removed. */
inline int sweep_stale_tmp_files(const std::string& path, const char* tag) {
    if (path.empty() || path.back() == '/') return 0;
    const std::string dir = parent_dir_of(path);
    const size_t slash = path.find_last_of('/');
    const std::string base = (slash == std::string::npos) ? path : path.substr(slash + 1);
    const std::string prefix = base + ".tmp.";
    const size_t want_len = prefix.size() + 6u;

    DIR* d = ::opendir(dir.c_str());
    if (!d) return 0;
    int removed = 0;
    while (struct dirent* ent = ::readdir(d)) {
        const std::string name(ent->d_name);
        if (name.size() != want_len || name.compare(0, prefix.size(), prefix) != 0) continue;
        const std::string full = (dir == "/" ? "/" : (dir + "/")) + name;
        const int fd = ::open(full.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK);
        if (fd < 0) continue;
        struct stat st{};
        const bool owned_reg = (::fstat(fd, &st) == 0 && S_ISREG(st.st_mode) &&
                                st.st_uid == ::geteuid());
        const bool idle = owned_reg && (::flock(fd, LOCK_EX | LOCK_NB) == 0);
        if (idle) {
            unlink_if_same_inode(full, st, tag);
            ++removed;
        }
        ::close(fd);
    }
    ::closedir(d);
    if (removed > 0)
        RAD_INFO("%s: removed %d stale temporary file(s) for %s", tag, removed, path.c_str());
    return removed;
}

/* Verify that overwriting `path` via atomic rename() cannot clobber a symlink, directory, FIFO,
 * foreign-owned file, group/world-writable file, or an unrelated user file (e.g. a .rad model or
 * config file passed by typo).
 * Returns true iff `path` does not exist yet (ENOENT) OR is an owned regular file (not group/other
 * writable) starting with `expected_magic[0..magic_len)`. */
inline bool verify_overwrite_safe(const std::string& path, const char* expected_magic,
                                  size_t magic_len) {
    if (path.empty() || path.back() == '/') return false;
    char buf[16];
    if (magic_len > sizeof(buf)) return false;
    struct stat st{};
    int err = RAD_OK;
    const int fd = open_owned_readonly(path, &st, &err);
    if (fd == -1) return err == RAD_E_NOTFOUND;
    if (fd < 0) return false;
    if (magic_len == 0) {
        ::close(fd);
        return true;
    }
    const size_t want = magic_len;
    size_t got = 0;
    while (got < want) {
        const size_t rem = want - got;
        char chunk[16];
        const ssize_t n = ::read(fd, chunk, rem <= sizeof(chunk) ? rem : sizeof(chunk));
        if (n < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (n == 0 || (size_t)n > rem) break;
        std::memcpy(buf + got, chunk, (size_t)n);
        got += (size_t)n;
    }
    ::close(fd);
    return got == want && std::memcmp(buf, expected_magic, want) == 0;
}

/* Returns true if `path` refers to a directory component (empty, trailing `/`, `.`, `..`,
 * or ending with `/.` or `/..`). */
inline bool is_directory_like_path(const std::string& path) {
    if (path.empty() || path.back() == '/') return true;
    if (path == "." || path == "..") return true;
    if (path.size() >= 2 && path.compare(path.size() - 2, 2, "/.") == 0) return true;
    if (path.size() >= 3 && path.compare(path.size() - 3, 3, "/..") == 0) return true;
    return false;
}

/* Canonicalize a target file path (even if the file does not exist yet) by resolving its parent
 * directory via realpath() and appending its basename. Used to detect CLI path collisions like
 * `./cache.pcs` vs `cache.pcs`. */
inline std::string canonical_target_path(const std::string& path) {
    if (path.empty()) return std::string();
    char real_full[PATH_MAX];
    if (::realpath(path.c_str(), real_full)) return std::string(real_full);
    const size_t slash = path.find_last_of('/');
    const std::string dir = (slash == std::string::npos) ? "." : (slash == 0 ? "/" : path.substr(0, slash));
    const std::string base = (slash == std::string::npos) ? path : path.substr(slash + 1);
    char real_dir[PATH_MAX];
    if (::realpath(dir.c_str(), real_dir)) {
        std::string r(real_dir);
        if (r.size() > 1 && r.back() == '/') r.pop_back();
        return (r == "/" ? "/" : (r + "/")) + base;
    }
    return path;
}

/* Format a `struct stat` into a canonical inode+size+timestamps string. */
inline std::string format_stat_id(const char* label, const struct stat& st) {
    return fmt("%s|dev=%llu|ino=%llu|sz=%lld|mt=%lld.%09lld|ct=%lld.%09lld",
               label ? label : "", (unsigned long long)st.st_dev, (unsigned long long)st.st_ino,
               (long long)st.st_size, (long long)st.st_mtim.tv_sec, (long long)st.st_mtim.tv_nsec,
               (long long)st.st_ctim.tv_sec, (long long)st.st_ctim.tv_nsec);
}

/* Canonical file identity (`realpath + dev + ino + size + mtime + ctime`) for containers,
 * sidecars, and shared libraries. Empty when `path` cannot be resolved or stat'd. */
inline std::string file_stat_fingerprint(const char* path) {
    if (!path || !path[0]) return std::string();
    char real[PATH_MAX];
    struct stat st{};
    if (!::realpath(path, real) || ::stat(real, &st) != 0) return std::string();
    return format_stat_id(real, st);
}

/* Running binary identity via ::stat("/proc/self/exe") directly — succeeds even if the binary was
 * replaced/unlinked during a rolling upgrade (where realpath() returns "... (deleted)"). */
inline std::string proc_self_exe_fingerprint() {
    struct stat st{};
    if (::stat("/proc/self/exe", &st) != 0) return std::string();
    return format_stat_id("exe", st);
}

/* Canonical path via realpath(), falling back to the raw string when unresolvable. */
inline std::string path_or_canonical(const char* path) {
    if (!path || !path[0]) return std::string();
    char real[PATH_MAX];
    if (::realpath(path, real)) return std::string(real);
    return std::string(path);
}

/* Overflow-safe remaining-bytes check: returns true iff `count <= avail / unit` (with unit > 0)
 * and sets `*total_out = count * unit`. */
inline bool checked_mul_le(uint64_t count, uint64_t unit, uint64_t avail, uint64_t* total_out) {
    if (unit == 0) {
        if (total_out) *total_out = 0;
        return count == 0;
    }
    if (count > avail / unit) return false;
    if (total_out) *total_out = count * unit;
    return true;
}

}  /* namespace persist */
}  /* namespace rad */
