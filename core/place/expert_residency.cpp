/* expert_residency.cpp -- write-on-close hot-expert VRAM residency persistence; see
 * expert_residency.h.
 *
 * Binary layout (v1, native little-endian; identity carries endianness & model/TP/rank topology):
 *   Header (covered by header_crc32c):
 *     char[8]   magic          = "RADEXR01"
 *     u32       version        = 1
 *     u32       flags          = 0
 *     u32       tp_world
 *     u32       rank_count     (1 .. 1024)
 *     u32       fp_len         (1 .. 64 KiB)
 *     u8[32]    fp_sha256
 *     char[]    fp_bytes       (fp_len bytes)
 *   u32         header_crc32c
 *   Payload (covered by payload_crc32c and payload_bytes):
 *     For each rank in 0..rank_count-1:
 *       u32     rank_index     (<= INT32_MAX, unique across ranks)
 *       u32     total_routed   (<= INT32_MAX)
 *       u32     resident_routed (<= total_routed)
 *       u32     entry_count    (<= 1 << 22 and <= remaining / 12)
 *       entry_count * { i32 layer, i32 expert, f32 heat }  (12 bytes each)
 *   Trailer (20 bytes):
 *     u32       payload_crc32c
 *     u64       payload_bytes
 *     char[8]   trailer_magic  = "RADEXEND" */
#include "place/expert_residency.h"

#include "format/crypto_hash.h"
#include "util/persist_fs.h"
#include "util/simd.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <unordered_set>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace rad {

namespace {

constexpr char     kExrMagic[8]        = { 'R', 'A', 'D', 'E', 'X', 'R', '0', '1' };
constexpr char     kExrTrailerMagic[8] = { 'R', 'A', 'D', 'E', 'X', 'E', 'N', 'D' };
constexpr uint32_t kExrVersion         = 1u;
constexpr uint32_t kMaxFpLen           = 1u << 16;  /* 64 KiB */
constexpr uint32_t kMaxRanks           = 1024u;
constexpr uint32_t kMaxEntriesPerRank  = 1u << 22;  /* 4M experts/rank sanity cap */
constexpr uint64_t kMaxFileBytes       = 64ull << 20; /* 64 MiB hard cap (typical file: 20-80 KB) */
constexpr uint64_t kEntryDiskBytes     = sizeof(int32_t) + sizeof(int32_t) + sizeof(float);
constexpr uint64_t kRankHeaderBytes    = 4ull * sizeof(uint32_t);
constexpr uint64_t kTrailerBytes       = sizeof(uint32_t) + sizeof(uint64_t) + sizeof(kExrTrailerMagic);

struct Out {
    FILE*    f = nullptr;
    uint32_t crc = 0u;
    uint64_t hashed_bytes = 0;
    int      err = 0;
    bool     ok = true;

    void reset_crc() { crc = 0u; hashed_bytes = 0; }
    void raw(const void* p, size_t n) {
        if (!ok || n == 0) return;
        if (std::fwrite(p, 1, n, f) != n) {
            err = errno ? errno : EIO;
            ok = false;
        }
    }
    void put(const void* p, size_t n) {
        if (ok && n) {
            crc = simd::crc32c(crc, p, n);
            hashed_bytes += (uint64_t)n;
            raw(p, n);
        }
    }
    template <class T> void raw_val(const T& v) { raw(&v, sizeof v); }
    template <class T> void val(const T& v) { put(&v, sizeof v); }
};

struct In {
    FILE*    f = nullptr;
    uint32_t crc = 0u;
    uint64_t hashed_bytes = 0;
    uint64_t pos = 0;
    uint64_t file_size = 0;
    bool     ok = true;

    void reset_crc() { crc = 0u; hashed_bytes = 0; }
    uint64_t remaining() const {
        return (ok && pos <= file_size) ? (file_size - pos) : 0;
    }
    uint64_t payload_remaining() const {
        const uint64_t rem = remaining();
        return rem >= kTrailerBytes ? (rem - kTrailerBytes) : 0;
    }
    bool raw(void* p, size_t n) {
        if (!ok) return false;
        if (n > remaining()) { ok = false; return false; }
        if (n && std::fread(p, 1, n, f) != n) { ok = false; return false; }
        pos += (uint64_t)n;
        return true;
    }
    bool get(void* p, size_t n) {
        if (!raw(p, n)) return false;
        if (n) {
            crc = simd::crc32c(crc, p, n);
            hashed_bytes += (uint64_t)n;
        }
        return true;
    }
    template <class T> bool raw_val(T* v) { return raw(v, sizeof *v); }
    template <class T> bool val(T* v) { return get(v, sizeof *v); }
};

std::string full_identity(const std::string& identity) {
    const uint32_t endian = 0x01020304u;
    const uint8_t first_byte = *reinterpret_cast<const uint8_t*>(&endian);
    return identity + fmt("; exr_v%u; le %u", (unsigned)kExrVersion, (unsigned)(first_byte == 4));
}

float clean_nonneg_finite(float h) {
    return (std::isfinite(h) && h > 0.0f) ? h : 0.0f;
}

}  /* namespace */

ExpertResidencySnapshot collect_expert_residency(const std::vector<const Plan*>& plans,
                                                 const std::vector<const HeatEngine*>& heats,
                                                 int32_t tp_world,
                                                 bool* all_resident_out) {
    ExpertResidencySnapshot snap;
    snap.tp_world = tp_world > 0 ? tp_world : (int32_t)std::max<size_t>(1, plans.size());
    snap.ranks.reserve(plans.size());

    int64_t sum_total = 0;
    int64_t sum_plan_res = 0;
    int64_t sum_live_res = 0;

    for (size_t ri = 0; ri < plans.size(); ++ri) {
        const Plan* plan = plans[ri];
        const HeatEngine* heat = (ri < heats.size()) ? heats[ri] : nullptr;
        RankResidencyTable rt;
        rt.rank = plan ? plan->rank : (int32_t)ri;
        rt.plan_resident_routed = 0;
        if (!plan) {
            snap.ranks.push_back(std::move(rt));
            continue;
        }

        struct Cand {
            int32_t layer = -1;
            int32_t expert = -1;
            float   heat = 0.0f;
            int32_t warm_rank = -1;
            float   profile_share = 0.0f;
            bool    resident = false;
        };
        std::vector<Cand> residents;
        std::vector<Cand> warm_off;

        const bool use_heat = heat && heat->enabled();
        for (size_t u = 0; u < plan->units.size(); ++u) {
            const MoveUnit& mu = plan->units[u];
            /* Strictly routed trunk experts only (draft_head experts already rank unconditionally
             * first in Planner::rank_units() and can have separate layer numbering). */
            if (mu.access != RAD_ACCESS_CONDITIONAL || mu.layer < 0 || mu.expert < 0 ||
                mu.preplaced() || mu.draft_head)
                continue;
            ++rt.total_routed;
            if (mu.tier == Tier::VRAM) ++rt.plan_resident_routed;
            const Tier t = use_heat ? heat->tier((int32_t)u) : mu.tier;
            const float h = use_heat ? clean_nonneg_finite(heat->heat((int32_t)u)) : 0.0f;
            Cand c;
            c.layer = mu.layer;
            c.expert = mu.expert;
            c.heat = h;
            c.warm_rank = mu.warm_rank;
            c.profile_share = clean_nonneg_finite(mu.profile_share);
            c.resident = (t == Tier::VRAM);
            if (c.resident) {
                ++rt.resident_routed;
                residents.push_back(c);
            } else if (h > 0.0f || mu.warm_rank >= 0) {
                warm_off.push_back(c);
            }
        }

        auto cmp = [](const Cand& a, const Cand& b) {
            if (a.heat != b.heat) return a.heat > b.heat;
            const bool wa = a.warm_rank >= 0, wb = b.warm_rank >= 0;
            if (wa != wb) return wa > wb;
            if (wa && a.warm_rank != b.warm_rank) return a.warm_rank < b.warm_rank;
            if (a.profile_share != b.profile_share) return a.profile_share > b.profile_share;
            if (a.layer != b.layer) return a.layer < b.layer;
            return a.expert < b.expert;
        };
        std::sort(residents.begin(), residents.end(), cmp);
        std::sort(warm_off.begin(), warm_off.end(), cmp);

        /* Keep all VRAM-resident experts in hotness order, plus a bounded tail of warm
         * non-resident experts so restarting with slightly more VRAM fills extra slots with
         * warm experts rather than cold 0..K-1. */
        const size_t max_off = std::min<size_t>(warm_off.size(),
                                                std::max<size_t>(residents.size(), 256u));
        rt.entries.reserve(residents.size() + max_off);
        for (const Cand& c : residents)
            rt.entries.push_back(WarmExpertEntry{ c.layer, c.expert, c.heat });
        for (size_t i = 0; i < max_off; ++i)
            rt.entries.push_back(WarmExpertEntry{ warm_off[i].layer, warm_off[i].expert,
                                                  warm_off[i].heat });

        sum_total    += rt.total_routed;
        sum_plan_res += rt.plan_resident_routed;
        sum_live_res += rt.resident_routed;
        snap.ranks.push_back(std::move(rt));
    }

    /* Auto-skip ONLY when BOTH static Plan residency AND live residency are 100% (or 0 routed).
     * If a temporary KV loan expanded live residency to 100% while the static Plan is < 100%,
     * we STILL save so the next restart (starting before any KV loan) places the hottest experts
     * into the static VRAM slots! */
    if (all_resident_out)
        *all_resident_out = (sum_total == 0 || (sum_plan_res >= sum_total && sum_live_res >= sum_total));
    return snap;
}

int expert_residency_save_file(const std::string& path, const std::string& identity,
                               const ExpertResidencySnapshot& snap,
                               ExpertResidencyStats* out) {
    if (out) *out = ExpertResidencyStats{};
    if (persist::is_directory_like_path(path) || identity.empty() ||
        snap.tp_world <= 0 || snap.tp_world > (int32_t)kMaxRanks ||
        snap.ranks.empty() || snap.ranks.size() > kMaxRanks)
        return RAD_E_INVAL;

    int64_t sum_total = 0, sum_plan_res = 0, sum_live_res = 0, sum_entries = 0;
    std::unordered_set<int32_t> seen_ranks;
    for (const RankResidencyTable& rt : snap.ranks) {
        if (rt.rank < 0 || !seen_ranks.insert(rt.rank).second) return RAD_E_INVAL;
        if (rt.total_routed < 0 || rt.resident_routed < 0 ||
            rt.resident_routed > rt.total_routed || rt.entries.size() > kMaxEntriesPerRank)
            return RAD_E_INVAL;
        const int32_t plan_res = rt.plan_resident_routed >= 0 ? rt.plan_resident_routed
                                                              : rt.resident_routed;
        if (plan_res > rt.total_routed) return RAD_E_INVAL;
        sum_total    += rt.total_routed;
        sum_plan_res += plan_res;
        sum_live_res += rt.resident_routed;
        sum_entries  += (int64_t)rt.entries.size();
    }

    /* Auto-skip when 100% of routed experts already fit statically AND live in VRAM (or no routed
     * experts exist): nothing to persist and zero disk writes! */
    if (sum_total == 0 || (sum_plan_res >= sum_total && sum_live_res >= sum_total)) {
        if (out) {
            out->ranks = (int64_t)snap.ranks.size();
            out->total_routed = sum_total;
            out->plan_resident_routed = sum_plan_res;
            out->resident_routed = sum_live_res;
            out->skipped_all_resident = true;
        }
        return RAD_OK;
    }

    const std::string fp = full_identity(identity);
    if (fp.size() > kMaxFpLen) {
        RAD_WARN("expert residency: fingerprint too large (%zu B > %u B); not saving",
                 fp.size(), (unsigned)kMaxFpLen);
        return RAD_E_INVAL;
    }
    /* Reclaim any stale `.tmp.XXXXXX` files left by earlier interrupted shutdowns. */
    (void)persist::sweep_stale_tmp_files(path, "expert residency");

    /* Fail fast BEFORE writing any temp file: never overwrite a symlink, directory, foreign-owned
     * file, or non-RADEXR01 user file (e.g. a model/config file passed by CLI typo). */
    if (!persist::verify_overwrite_safe(path, kExrMagic, sizeof kExrMagic)) {
        RAD_WARN("expert residency: refusing to overwrite %s (not a missing path or owned RADEXR01 file)",
                 path.c_str());
        return RAD_E_FORMAT;
    }
    const std::array<uint8_t, 32> fp_hash = sha256_bytes(fp.data(), fp.size());

    std::string tmp;
    int open_errno = 0;
    const int fd = persist::open_atomic_tmp(path, &tmp, &open_errno);
    Out o;
    o.f = fd >= 0 ? ::fdopen(fd, "wb") : nullptr;
    if (!o.f) {
        const int e = fd >= 0 ? errno : open_errno;
        if (fd >= 0) {
            ::close(fd);
            (void)::unlink(tmp.c_str());
        }
        RAD_WARN("expert residency: cannot create temp file for %s: %s",
                 path.c_str(), std::strerror(e));
        return RAD_E_IO;
    }

    /* ---- header ---- */
    o.reset_crc();
    o.put(kExrMagic, sizeof kExrMagic);
    o.val(kExrVersion);
    const uint32_t flags = 0u;
    o.val(flags);
    const uint32_t tp_world = (uint32_t)std::max<int32_t>(1, snap.tp_world);
    const uint32_t rank_count = (uint32_t)snap.ranks.size();
    const uint32_t fp_len = (uint32_t)fp.size();
    o.val(tp_world);
    o.val(rank_count);
    o.val(fp_len);
    o.put(fp_hash.data(), fp_hash.size());
    o.put(fp.data(), fp.size());
    const uint32_t hdr_crc = o.crc;
    o.raw_val(hdr_crc);

    /* ---- payload ---- */
    o.reset_crc();
    for (const RankResidencyTable& rt : snap.ranks) {
        const uint32_t rank_idx = (uint32_t)rt.rank;
        const uint32_t tot      = (uint32_t)rt.total_routed;
        const uint32_t res      = (uint32_t)rt.resident_routed;
        const uint32_t n_ent    = (uint32_t)rt.entries.size();
        o.val(rank_idx);
        o.val(tot);
        o.val(res);
        o.val(n_ent);
        for (const WarmExpertEntry& e : rt.entries) {
            const float h = clean_nonneg_finite(e.heat);
            o.val(e.layer);
            o.val(e.expert);
            o.val(h);
        }
    }

    /* ---- trailer ---- */
    const uint32_t payload_crc   = o.crc;
    const uint64_t payload_bytes = o.hashed_bytes;
    o.raw_val(payload_crc);
    o.raw_val(payload_bytes);
    o.raw(kExrTrailerMagic, sizeof kExrTrailerMagic);

    int fail_errno = o.err;
    bool ok = o.ok;
    if (ok && std::fflush(o.f) != 0) {
        fail_errno = errno ? errno : EIO;
        ok = false;
    }
    if (ok && ::fsync(::fileno(o.f)) != 0) {
        fail_errno = errno ? errno : EIO;
        ok = false;
    }
    const off_t written = ok ? ::ftello(o.f) : -1;
    if (ok && written < 0) {
        fail_errno = errno ? errno : EIO;
        ok = false;
    }
    if (std::fclose(o.f) != 0 && ok) {
        fail_errno = errno ? errno : EIO;
        ok = false;
    }
    /* Re-verify destination immediately before rename() to narrow TOCTOU. */
    if (ok && !persist::verify_overwrite_safe(path, kExrMagic, sizeof kExrMagic)) {
        RAD_WARN("expert residency: refusing to overwrite %s (destination changed to non-RADEXR01/unsafe file)",
                 path.c_str());
        (void)::unlink(tmp.c_str());
        return RAD_E_FORMAT;
    }
    if (!ok || ::rename(tmp.c_str(), path.c_str()) != 0) {
        if (ok) fail_errno = errno ? errno : EIO;
        RAD_WARN("expert residency: writing %s failed: %s", path.c_str(),
                 std::strerror(fail_errno ? fail_errno : EIO));
        (void)::unlink(tmp.c_str());
        return RAD_E_IO;
    }
    (void)persist::fsync_parent_dir(path, "expert residency");

    if (out) {
        out->ranks = (int64_t)snap.ranks.size();
        out->total_routed = sum_total;
        out->plan_resident_routed = sum_plan_res;
        out->resident_routed = sum_live_res;
        out->entries = sum_entries;
        out->bytes = (int64_t)written;
        out->skipped_all_resident = false;
    }
    return RAD_OK;
}

int expert_residency_load_file(const std::string& path, const std::string& identity,
                               ExpertResidencySnapshot* out,
                               ExpertResidencyStats* stats_out) {
    if (out) *out = ExpertResidencySnapshot{};
    if (stats_out) *stats_out = ExpertResidencyStats{};
    if (path.empty() || identity.empty() || !out) return RAD_E_INVAL;

    /* Reclaim any abandoned `.tmp.XXXXXX` files left by an earlier SIGKILL/OOM mid-write. */
    (void)persist::sweep_stale_tmp_files(path, "expert residency");

    struct stat st{};
    int open_err = RAD_OK;
    const int fd = persist::open_owned_readonly(path, &st, &open_err);
    if (fd == -1) return open_err;
    if (fd == -2) {
        RAD_WARN("expert residency: %s is not used (not a regular file owned and writable only by "
                 "this server's user); starting cold", path.c_str());
        return RAD_E_FORMAT;
    }

    auto cold = [&](const char* why) {
        RAD_WARN("expert residency: %s is not used (%s); starting cold", path.c_str(), why);
        *out = ExpertResidencySnapshot{};
        if (stats_out) *stats_out = ExpertResidencyStats{};
        return RAD_E_FORMAT;
    };

    if (st.st_size <= 0 || (uint64_t)st.st_size > kMaxFileBytes) {
        ::close(fd);
        return cold("file size out of valid bounds");
    }

    In in;
    in.f = ::fdopen(fd, "rb");
    if (!in.f) {
        ::close(fd);
        return RAD_E_IO;
    }
    in.file_size = (uint64_t)st.st_size;
    struct Closer { FILE* f; ~Closer() { if (f) std::fclose(f); } } closer{ in.f };

    /* ---- 1. Framed header verification ---- */
    in.reset_crc();
    char magic[8] = {};
    uint32_t version = 0, flags = 0, tp_world = 0, rank_count = 0, fp_len = 0;
    std::array<uint8_t, 32> file_fp_hash{};
    if (!in.get(magic, sizeof magic) || std::memcmp(magic, kExrMagic, sizeof magic) != 0)
        return cold("unrecognized header magic");
    if (!in.val(&version) || version != kExrVersion)
        return cold("unsupported format version");
    if (!in.val(&flags) || flags != 0u)
        return cold("unsupported header flags");
    if (!in.val(&tp_world) || tp_world == 0 || tp_world > kMaxRanks)
        return cold("invalid tp_world");
    if (!in.val(&rank_count) || rank_count == 0 || rank_count > kMaxRanks)
        return cold("invalid rank_count");
    if (!in.val(&fp_len) || fp_len == 0 || fp_len > kMaxFpLen || fp_len > in.payload_remaining())
        return cold("invalid fingerprint length");
    if (!in.get(file_fp_hash.data(), file_fp_hash.size()))
        return cold("short file in header digest");

    std::string fp;
    fp.resize(fp_len);
    if (!in.get(fp.data(), fp_len))
        return cold("short file in fingerprint");

    const uint32_t computed_hdr_crc = in.crc;
    uint32_t file_hdr_crc = 0;
    if (!in.raw_val(&file_hdr_crc) || file_hdr_crc != computed_hdr_crc)
        return cold("corrupt header checksum");

    const std::string want_fp = full_identity(identity);
    const std::array<uint8_t, 32> want_hash = sha256_bytes(want_fp.data(), want_fp.size());
    if (file_fp_hash != want_hash || fp != want_fp)
        return cold("model, TP, or rank topology fingerprint mismatch");

    /* ---- 2. Pre-allocation check for rank headers ---- */
    uint64_t min_rank_bytes = 0;
    if (!persist::checked_mul_le(rank_count, kRankHeaderBytes, in.payload_remaining(), &min_rank_bytes))
        return cold("rank count exceeds file size");

    /* ---- 3. Read rank tables while computing payload CRC32C ---- */
    ExpertResidencySnapshot tmp_snap;
    tmp_snap.tp_world = (int32_t)tp_world;
    tmp_snap.ranks.reserve(rank_count);
    ExpertResidencyStats st_out{};
    std::unordered_set<uint32_t> seen_ranks;

    in.reset_crc();
    for (uint32_t ri = 0; ri < rank_count; ++ri) {
        uint32_t rank_idx = 0, tot = 0, res = 0, n_ent = 0;
        if (!in.val(&rank_idx) || !in.val(&tot) || !in.val(&res) || !in.val(&n_ent))
            return cold("truncated rank header");
        if (rank_idx > (uint32_t)INT32_MAX || tot > (uint32_t)INT32_MAX || res > tot ||
            !seen_ranks.insert(rank_idx).second)
            return cold("invalid or duplicate rank header fields");
        uint64_t entries_bytes = 0;
        if (n_ent > kMaxEntriesPerRank ||
            !persist::checked_mul_le(n_ent, kEntryDiskBytes, in.payload_remaining(), &entries_bytes))
            return cold("rank entry count exceeds remaining file size");

        RankResidencyTable rt;
        rt.rank = (int32_t)rank_idx;
        rt.total_routed = (int32_t)tot;
        rt.resident_routed = (int32_t)res;
        rt.plan_resident_routed = -1;
        rt.entries.reserve(n_ent);
        for (uint32_t i = 0; i < n_ent; ++i) {
            WarmExpertEntry e;
            if (!in.val(&e.layer) || !in.val(&e.expert) || !in.val(&e.heat))
                return cold("truncated expert record");
            e.heat = clean_nonneg_finite(e.heat);
            rt.entries.push_back(e);
        }
        st_out.total_routed += rt.total_routed;
        st_out.resident_routed += rt.resident_routed;
        st_out.entries += (int64_t)rt.entries.size();
        tmp_snap.ranks.push_back(std::move(rt));
    }

    /* ---- 4. Verify payload CRC32C, exact length, trailer magic, and true EOF ---- */
    const uint32_t computed_crc   = in.crc;
    const uint64_t computed_bytes = in.hashed_bytes;
    uint32_t file_crc = 0;
    uint64_t file_payload_bytes = 0;
    char trailer_magic[8] = {};
    const bool trailer_ok = in.ok && in.raw_val(&file_crc) && in.raw_val(&file_payload_bytes) &&
                            in.raw(trailer_magic, sizeof trailer_magic) &&
                            std::memcmp(trailer_magic, kExrTrailerMagic, sizeof trailer_magic) == 0 &&
                            file_crc == computed_crc && file_payload_bytes == computed_bytes &&
                            in.remaining() == 0 && std::fgetc(in.f) == EOF && std::feof(in.f);
    if (!trailer_ok)
        return cold("short file, trailing bytes, or bad CRC32C checksum");

    st_out.ranks = (int64_t)tmp_snap.ranks.size();
    st_out.bytes = (int64_t)in.pos;
    *out = std::move(tmp_snap);
    if (stats_out) *stats_out = st_out;
    return RAD_OK;
}

}  /* namespace rad */
