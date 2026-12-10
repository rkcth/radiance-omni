/* ============================================================================
 * OMNI-ONLY — DO NOT UPSTREAM
 * Origin: hardened write-on-close persistence inspired by StillDeadcode/radiance#797
 *         (Tangenius), re-engineered & hardened for radiance-omni.
 * ============================================================================
 *
 * prefix_file.cpp -- hardened write-on-close prefix cache persistence (--prefix-cache-save).
 *
 * Reference / Attribution:
 *   Inspired by StillDeadcode/radiance PR #797 (Tangenius), hardened for radiance-omni with:
 *   - Versioned framed header (magic RADPCS02, version 2, header CRC32C, SHA-256 identity digest)
 *   - Strict pre-allocation file-size & integer-overflow bounds checks (zero OOM crash vectors)
 *   - Hardware-accelerated Castagnoli CRC32C (rad::simd::crc32c) + exact EOF / payload-length check
 *   - Atomic mkostemp write + fsync(fd) + rename + parent-directory fsync (preserving errno)
 *   - Safe startup load: NEVER deletes non-RADPCS02 or other-model files; inode-checked unlink
 *     only after verified load (or same-identity payload corruption) when --prefix-cache-save-keep
 *     is OFF
 *   - Dense unique restored session ID remapping across 2nd+ consecutive warm restarts
 *   - O(1) 64 KiB streaming skip buffer (no peak-RAM spike on large GDN checkpoint slots)
 *   - Zero serving-time disk I/O and zero overhead when OFF. */
#include "mem/kvtier.h"
#include "mem/prefix.h"

#include "format/crypto_hash.h"
#include "rad_internal.h"
#include "util/persist_fs.h"
#include "util/simd.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace rad {

static_assert(std::is_trivially_copyable_v<BlockHash>,
              "BlockHash must remain trivially copyable for binary prefix persistence");
static_assert(sizeof(int32_t) == 4 && sizeof(int64_t) == 8 && sizeof(uint64_t) == 8,
              "Fixed-width integer assumptions for binary prefix persistence");

namespace {

constexpr char     kPcsMagic[8]        = { 'R', 'A', 'D', 'P', 'C', 'S', '0', '2' };
constexpr char     kPcsTrailerMagic[8] = { 'R', 'A', 'D', 'E', 'N', 'D', '0', '2' };
constexpr uint32_t kPcsVersion         = 2u;
constexpr uint32_t kMaxIdLen           = 1u << 20;   /* 1 MiB max canonical identity string */
constexpr uint32_t kMaxLabelLen        = 1u << 20;   /* 1 MiB max session label */
constexpr uint64_t kMaxChainLen        = 1ull << 24; /* 16M blocks (~64M-256M tokens) */
constexpr uint64_t kTrailerBytes       = sizeof(uint32_t) + sizeof(uint64_t) + sizeof(kPcsTrailerMagic);
constexpr size_t   kSkipChunkBytes     = 64u << 10;  /* 64 KiB O(1) skip buffer */

/* Restored sessions get ids no request of this process takes: request ids count up from one, so
 * the top bit keeps them apart. save() remaps all saved session ids to dense unique restored ids
 * (kRestoredId + 1, + 2, ...) so 2nd+ consecutive warm restarts never collide. */
constexpr uint64_t kRestoredId = 1ull << 63;

struct Out {
    FILE*    f = nullptr;
    uint32_t crc = 0u;
    uint64_t hashed_bytes = 0;
    int      err = 0;
    bool     ok = true;

    void reset_crc() {
        crc = 0u;
        hashed_bytes = 0;
    }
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

    void reset_crc() {
        crc = 0u;
        hashed_bytes = 0;
    }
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
    /* Stream `n` skipped bytes through CRC32C in O(1) memory (64 KiB fixed chunk buffer). */
    bool skip_crc(uint64_t n, std::vector<char>& scratch) {
        if (n > payload_remaining()) { ok = false; return false; }
        if (scratch.empty()) scratch.resize(kSkipChunkBytes);
        while (n > 0) {
            const size_t chunk = (size_t)std::min<uint64_t>(n, scratch.size());
            if (!get(scratch.data(), chunk)) return false;
            n -= chunk;
        }
        return true;
    }
    template <class T> bool raw_val(T* v) { return raw(v, sizeof *v); }
    template <class T> bool val(T* v) { return get(v, sizeof *v); }
};

uint64_t age_of(uint64_t now, uint64_t t) { return now > t ? now - t : 0; }
/* After a host reboot the monotonic clock can be younger than an entry: such entries all land on
 * the clock's start, still ordered by depth on the host list. */
uint64_t stamp_of(uint64_t now, uint64_t age) { return now > 1 ? now - std::min(age, now - 1) : 1; }

int64_t slot_bytes_of(const HostArena* a) { return a && a->enabled() ? a->slot_bytes() : 0; }

/* The caller's identity plus what this file's records are cut to. */
std::string file_id(const std::string& identity, int64_t slot, int64_t ck, int64_t block) {
    const uint32_t endian = 0x01020304u;
    const uint8_t first_byte = *reinterpret_cast<const uint8_t*>(&endian);
    return identity + fmt("; pcs_v%u; ptr %zu; le %u; slot %lld, snapshot %lld, block %lld",
                          (unsigned)kPcsVersion, sizeof(void*), (unsigned)(first_byte == 4),
                          (long long)slot, (long long)ck, (long long)block);
}

struct BlockPairHash {
    size_t operator()(const std::pair<BlockHash, BlockHash>& p) const noexcept {
        const size_t h1 = BlockHashHash{}(p.first);
        const size_t h2 = BlockHashHash{}(p.second);
        return h1 ^ (h2 + 0x9e3779b97f4a7c15ull + (h1 << 6) + (h1 >> 2));
    }
};

}  /* namespace */

PrefixCache::StagedSave::~StagedSave() {
    if (file) {
        std::fclose(file);
        file = nullptr;
        if (!tmp_path.empty()) (void)::unlink(tmp_path.c_str());
    }
}

PrefixCache::StagedSave::StagedSave(StagedSave&& o) noexcept
    : path(std::move(o.path)),
      tmp_path(std::move(o.tmp_path)),
      file(o.file),
      stats(o.stats),
      skipped_empty(o.skipped_empty) {
    o.file = nullptr;
    o.tmp_path.clear();
    o.skipped_empty = false;
}

PrefixCache::StagedSave& PrefixCache::StagedSave::operator=(StagedSave&& o) noexcept {
    if (this == &o) return *this;
    if (file) {
        std::fclose(file);
        file = nullptr;
        if (!tmp_path.empty()) (void)::unlink(tmp_path.c_str());
    }
    path          = std::move(o.path);
    tmp_path      = std::move(o.tmp_path);
    file          = o.file;
    stats         = o.stats;
    skipped_empty = o.skipped_empty;
    o.file = nullptr;
    o.tmp_path.clear();
    o.skipped_empty = false;
    return *this;
}

int PrefixCache::collect_save(const std::string& identity, const HostArena* ck_store,
                              SaveSnapshot* out, bool skip_if_empty, int64_t identity_ck_bytes,
                              const std::unordered_set<int32_t>* skip_ck_slots,
                              bool pin_host) const {
    if (!out) return RAD_E_INVAL;
    *out = SaveSnapshot{};
    if (identity.empty()) return RAD_E_INVAL;
    if (!enabled_ || !tiers_ || !tiers_->host_on() || !demotable_) return RAD_E_UNSUPPORTED;

    IdleTiers& T = *tiers_;
    std::lock_guard lk(T.mu_);
    const int64_t slot_bytes = T.arena_.slot_bytes();
    if (slot_bytes <= 0 || block_size_ <= 0) return RAD_E_INVAL;

    const uint64_t now = rad_mono_ns();

    /* Rows, minus adapter ones (an adapter's load uid is in every block's key and changes on next
     * start) and minus any row exceeding format limits. */
    struct Row { uint64_t orig_id; const IdleTiers::Session* s; };
    std::vector<Row> cand_rows;
    std::unordered_set<BlockHash, BlockHashHash> want;
    int64_t skipped_lora_rows = 0;
    for (const auto& [id, s] : T.sessions_) {
        if (s.chain.empty()) continue;
        if (s.last_lora_slot >= 0) { ++skipped_lora_rows; continue; }
        if (s.label.size() > kMaxLabelLen || s.chain.size() > kMaxChainLen) continue;
        cand_rows.push_back({ id, &s });
        want.insert(s.chain.begin(), s.chain.end());
    }

    struct Ent { const BlockHash* key; const Entry* e; const IdleTiers::Rec* r; };
    std::vector<Ent> ents;
    ents.reserve(want.size());
    std::unordered_set<BlockHash, BlockHashHash> saved_blocks;
    saved_blocks.reserve(want.size());
    for (const BlockHash& h : want) {
        auto e = map_.find(h);
        auto r = T.recs_.find(h);
        if (e == map_.end() || r == T.recs_.end()) continue;
        const IdleTiers::Rec& rec = r->second;
        if (rec.host_slot < 0 || rec.pending || rec.doomed) continue;
        if ((int64_t)e->second.tokens.size() != block_size_) continue;
        if (!T.arena_.at(rec.host_slot)) continue;
        ents.push_back({ &e->first, &e->second, &rec });
        saved_blocks.insert(h);
    }
    std::sort(ents.begin(), ents.end(), [](const Ent& a, const Ent& b) {
        return a.e->used_ns != b.e->used_ns ? a.e->used_ns > b.e->used_ns : a.r->depth < b.r->depth;
    });

    /* Keep only session rows whose root block is actually emitted in `saved_blocks`, and assign
     * dense unique restored IDs (kRestoredId | 1, 2, ...) so 2nd+ restarts never collide. */
    std::unordered_map<uint64_t, uint64_t> sid_remap;
    uint64_t next_sid = 1;
    auto remap_sid = [&](uint64_t orig) -> uint64_t {
        auto it = sid_remap.find(orig);
        if (it != sid_remap.end()) return it->second;
        const uint64_t fresh = kRestoredId | next_sid++;
        sid_remap.emplace(orig, fresh);
        return fresh;
    };

    int64_t orphan_host = 0;
    for (const auto& [h, rec] : T.recs_)
        if (rec.host_slot >= 0 && !rec.pending && !rec.doomed && !saved_blocks.count(h))
            ++orphan_host;
    if (orphan_host > 0 || skipped_lora_rows > 0)
        RAD_DEBUG("prefix cache save: skipping %lld orphaned host entries and %lld LoRA session(s)",
                  (long long)orphan_host, (long long)skipped_lora_rows);

    if (skip_if_empty && ents.empty()) {
        out->skipped_empty = true;
        return RAD_OK;
    }

    const int64_t ck_bytes = slot_bytes_of(ck_store);
    const int64_t id_ck_bytes = identity_ck_bytes >= 0 ? identity_ck_bytes : ck_bytes;
    out->id = file_id(identity, slot_bytes, id_ck_bytes, block_size_);
    if (out->id.size() > kMaxIdLen) {
        RAD_WARN("prefix cache: identity string too large (%zu B > %u B); not saving",
                 out->id.size(), (unsigned)kMaxIdLen);
        *out = SaveSnapshot{};
        return RAD_E_INVAL;
    }
    out->block_size = block_size_;
    out->slot_bytes = slot_bytes;
    out->ck_bytes   = ck_bytes;

    /* Metadata copies first (any allocation failure throws before a single pin is taken). */
    out->ents.reserve(ents.size());
    for (const Ent& x : ents) {
        SaveSnapshot::Ent e;
        e.key        = *x.key;
        e.age_ns     = age_of(now, x.e->used_ns);
        e.depth      = x.r->depth;
        e.n_children = x.e->n_children;
        e.tokens     = x.e->tokens;
        e.host_slot  = x.r->host_slot;
        e.data       = T.arena_.at(x.r->host_slot);
        out->ents.push_back(std::move(e));
    }
    out->rows.reserve(cand_rows.size());
    for (const Row& cr : cand_rows) {
        if (!saved_blocks.count(cr.s->chain[0])) continue;
        const IdleTiers::Session& s = *cr.s;
        SaveSnapshot::Row row;
        row.id           = remap_sid(cr.orig_id);
        row.n_tokens     = s.n_tokens;
        row.first_age_ns = age_of(now, s.first_seen_ns);
        row.last_age_ns  = age_of(now, s.last_used_ns);
        row.label        = s.label;
        row.chain        = s.chain;
        out->rows.push_back(std::move(row));
    }
    /* Only checkpoints whose block is actually emitted in `ents`. */
    if (ck_bytes > 0) {
        for (const auto& [h, c] : ck_by_prefix_) {
            if (!c.valid || c.slot < 0 || !saved_blocks.count(h)) continue;
            if (skip_ck_slots && skip_ck_slots->count(c.slot)) continue;
            const void* ptr = ck_store->at(c.slot);
            if (!ptr) continue;
            SaveSnapshot::Ck ck;
            ck.prefix  = c.prefix;
            ck.session = remap_sid(c.session);
            ck.pos     = c.pos;
            ck.age_ns  = age_of(now, c.used_ns);
            ck.ck_slot = c.slot;
            ck.data    = ptr;
            out->cks.push_back(std::move(ck));
        }
    }

    if (pin_host) {
        /* Every selected slot is live and not yet deferred (checked above under this same
         * T.mu_ hold), so a pin can only fail on counter overflow: undo and refuse. */
        for (size_t i = 0; i < out->ents.size(); ++i) {
            if (T.arena_.pin(out->ents[i].host_slot)) continue;
            for (size_t j = 0; j < i; ++j) (void)T.arena_.unpin(out->ents[j].host_slot);
            *out = SaveSnapshot{};
            return RAD_E_STATE;
        }
        out->host_pinned = true;
    }
    return RAD_OK;
}

int PrefixCache::prepare_save(const std::string& identity, HostArena* ck_store,
                              SaveSnapshot* out, bool skip_if_empty, int64_t identity_ck_bytes,
                              const std::unordered_set<int32_t>* skip_ck_slots) const {
    const int rc = collect_save(identity, ck_store, out, skip_if_empty, identity_ck_bytes,
                                skip_ck_slots, /*pin_host=*/true);
    if (rc < 0 || out->skipped_empty) return rc;
    /* The checkpoint arena is governed by the caller's scheduler lock (not T.mu_), as in
     * finish_save(). */
    for (size_t i = 0; i < out->cks.size(); ++i) {
        if (ck_store && ck_store->pin(out->cks[i].ck_slot)) continue;
        for (size_t j = 0; j < i; ++j) (void)ck_store->unpin(out->cks[j].ck_slot);
        out->cks.clear();
        finish_save(out, ck_store);
        return RAD_E_STATE;
    }
    out->ck_pinned = true;
    return RAD_OK;
}

void PrefixCache::finish_save(SaveSnapshot* snap, HostArena* ck_store) const {
    if (!snap) return;
    if (snap->host_pinned && tiers_) {
        IdleTiers& T = *tiers_;
        std::lock_guard lk(T.mu_);
        bool unpinned_any = false;
        for (const SaveSnapshot::Ent& e : snap->ents)
            if (e.host_slot >= 0) {
                (void)T.arena_.unpin(e.host_slot);
                unpinned_any = true;
            }
        /* Unpinning restores host_lru_ eviction eligibility even when no slot had a deferred free,
         * so always clear wb_stuck_ to let deferred writebacks resume. */
        if (unpinned_any) T.wb_stuck_ = false;
    }
    if (snap->ck_pinned && ck_store) {
        for (const SaveSnapshot::Ck& c : snap->cks)
            if (c.ck_slot >= 0) (void)ck_store->unpin(c.ck_slot);
    }
    *snap = SaveSnapshot{};
}

int PrefixCache::save_stage(const std::string& path, const std::string& identity,
                            const HostArena* ck_store, StagedSave* staged,
                            bool skip_if_empty, int64_t identity_ck_bytes) const {
    if (!staged) return RAD_E_INVAL;
    *staged = StagedSave{};
    if (persist::is_directory_like_path(path) || identity.empty()) return RAD_E_INVAL;
    /* Callers hold the scheduler lock for the whole stage, so nothing is pinned. */
    SaveSnapshot snap;
    const int rc = collect_save(identity, ck_store, &snap, skip_if_empty, identity_ck_bytes,
                                nullptr, /*pin_host=*/false);
    if (rc < 0) return rc;
    return write_staged(path, snap, staged);
}

int PrefixCache::write_staged(const std::string& path, const SaveSnapshot& snap,
                              StagedSave* staged) {
    if (!staged) return RAD_E_INVAL;
    *staged = StagedSave{};
    if (persist::is_directory_like_path(path)) return RAD_E_INVAL;
    if (snap.skipped_empty) {
        staged->skipped_empty = true;
        staged->stats.skipped_empty = true;
        return RAD_OK;
    }
    if (snap.id.empty() || snap.id.size() > kMaxIdLen || snap.block_size <= 0 ||
        snap.slot_bytes <= 0 || snap.ck_bytes < 0)
        return RAD_E_INVAL;
    for (const SaveSnapshot::Ent& x : snap.ents)
        if (!x.data || x.tokens.size() != (size_t)snap.block_size) return RAD_E_INVAL;
    for (const SaveSnapshot::Ck& c : snap.cks)
        if (!c.data || snap.ck_bytes <= 0) return RAD_E_INVAL;

    /* Fail fast BEFORE creating any temp file or doing I/O: never overwrite a symlink, directory,
     * foreign-owned file, or non-RADPCS02 user file (e.g. a model file passed by CLI typo). */
    if (!persist::verify_overwrite_safe(path, kPcsMagic, sizeof kPcsMagic)) {
        RAD_WARN("prefix cache: refusing to overwrite %s (not a missing path or owned RADPCS02 file)",
                 path.c_str());
        return RAD_E_FORMAT;
    }

    const std::string& id = snap.id;
    const std::array<uint8_t, 32> id_hash = sha256_bytes(id.data(), id.size());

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
        RAD_WARN("prefix cache: cannot create temp file for %s: %s", path.c_str(), std::strerror(e));
        return RAD_E_IO;
    }
    std::setvbuf(o.f, nullptr, _IOFBF, 1 << 20);

    /* ---- header (covered by header_crc32c) ---- */
    o.reset_crc();
    o.put(kPcsMagic, sizeof kPcsMagic);
    o.val(kPcsVersion);
    const uint32_t flags = 0u;
    o.val(flags);
    const uint32_t id_len = (uint32_t)id.size();
    o.val(id_len);
    o.put(id_hash.data(), id_hash.size());
    o.put(id.data(), id.size());
    o.val((uint64_t)snap.ents.size());
    o.val((uint64_t)snap.cks.size());
    o.val((uint64_t)snap.rows.size());
    const uint32_t header_crc = o.crc;
    o.raw_val(header_crc);

    /* ---- payload (covered by payload_crc32c & payload_bytes) ---- */
    o.reset_crc();
    for (const SaveSnapshot::Ent& x : snap.ents) {
        o.val(x.key);
        o.val(x.age_ns);
        o.val(x.depth);
        o.val(x.n_children);
        o.put(x.tokens.data(), (size_t)snap.block_size * sizeof(int32_t));
        o.put(x.data, (size_t)snap.slot_bytes);
    }
    for (const SaveSnapshot::Ck& c : snap.cks) {
        o.val(c.prefix);
        o.val(c.session);
        o.val(c.pos);
        o.val(c.age_ns);
        o.put(c.data, (size_t)snap.ck_bytes);
    }
    for (const SaveSnapshot::Row& r : snap.rows) {
        o.val(r.id);
        o.val(r.n_tokens);
        o.val(r.first_age_ns);
        o.val(r.last_age_ns);
        o.val((uint32_t)r.label.size());
        o.put(r.label.data(), r.label.size());
        o.val((uint64_t)r.chain.size());
        o.put(r.chain.data(), r.chain.size() * sizeof(BlockHash));
    }

    /* ---- trailer ---- */
    const uint32_t payload_crc   = o.crc;
    const uint64_t payload_bytes = o.hashed_bytes;
    o.raw_val(payload_crc);
    o.raw_val(payload_bytes);
    o.raw(kPcsTrailerMagic, sizeof kPcsTrailerMagic);

    if (!o.ok) {
        const int fail_errno = o.err ? o.err : EIO;
        std::fclose(o.f);
        (void)::unlink(tmp.c_str());
        RAD_WARN("prefix cache: writing %s failed: %s", path.c_str(), std::strerror(fail_errno));
        return RAD_E_IO;
    }

    staged->path            = path;
    staged->tmp_path        = std::move(tmp);
    staged->file            = o.f;
    staged->stats.entries   = (int64_t)snap.ents.size();
    staged->stats.snapshots = (int64_t)snap.cks.size();
    staged->stats.sessions  = (int64_t)snap.rows.size();
    staged->stats.bytes     = 0;
    staged->stats.skipped_empty = false;
    staged->skipped_empty   = false;
    return RAD_OK;
}

int PrefixCache::commit_staged(StagedSave* staged, FileStats* out) {
    if (out) *out = FileStats{};
    if (!staged) return RAD_E_INVAL;
    if (staged->skipped_empty) {
        if (out) *out = staged->stats;
        return RAD_OK;
    }
    if (!staged->file || staged->path.empty() || staged->tmp_path.empty()) return RAD_E_INVAL;

    std::FILE* f = staged->file;
    staged->file = nullptr;
    const std::string path = staged->path;
    const std::string tmp  = staged->tmp_path;
    staged->tmp_path.clear();

    /* Flush + fsync + verify + rename + close outside T.mu_ and sched_.hold(), preserving the
     * very first errno on failure. Renaming BEFORE fclose keeps the exclusive flock acquired by
     * open_atomic_tmp active across the atomic rename so no concurrent stale-tmp sweep can delete
     * the temp file in between. */
    int fail_errno = 0;
    bool ok = true;
    if (std::fflush(f) != 0) {
        fail_errno = errno ? errno : EIO;
        ok = false;
    }
    if (ok && ::fsync(::fileno(f)) != 0) {
        fail_errno = errno ? errno : EIO;
        ok = false;
    }
    const off_t written = ok ? ::ftello(f) : -1;
    if (ok && written < 0) {
        fail_errno = errno ? errno : EIO;
        ok = false;
    }
    /* Re-verify destination immediately before rename() to narrow TOCTOU (while flock is held). */
    if (ok && !persist::verify_overwrite_safe(path, kPcsMagic, sizeof kPcsMagic)) {
        RAD_WARN("prefix cache: refusing to overwrite %s (destination changed to non-RADPCS02/unsafe file)",
                 path.c_str());
        std::fclose(f);
        (void)::unlink(tmp.c_str());
        return RAD_E_FORMAT;
    }
    if (!ok || ::rename(tmp.c_str(), path.c_str()) != 0) {
        if (ok) fail_errno = errno ? errno : EIO;
        RAD_WARN("prefix cache: writing %s failed: %s", path.c_str(),
                 std::strerror(fail_errno ? fail_errno : EIO));
        std::fclose(f);
        (void)::unlink(tmp.c_str());
        return RAD_E_IO;
    }
    if (std::fclose(f) != 0) {
        RAD_WARN("prefix cache: closing committed file %s failed: %s", path.c_str(),
                 std::strerror(errno));
    }
    (void)persist::fsync_parent_dir(path, "prefix cache");
    /* Reclaim any stale `.tmp.XXXXXX` files left by earlier interrupted shutdowns (lock-free). */
    (void)persist::sweep_stale_tmp_files(path, "prefix cache");

    staged->stats.bytes = (int64_t)written;
    if (out) *out = staged->stats;
    return RAD_OK;
}

int PrefixCache::save(const std::string& path, const std::string& identity,
                      const HostArena* ck_store, FileStats* out, bool skip_if_empty,
                      int64_t identity_ck_bytes) const {
    if (out) *out = FileStats{};
    StagedSave staged;
    const int rc = save_stage(path, identity, ck_store, &staged, skip_if_empty, identity_ck_bytes);
    if (rc < 0) return rc;
    return commit_staged(&staged, out);
}

int PrefixCache::load(const std::string& path, const std::string& identity, HostArena* ck_store,
                      FileStats* out, bool keep_file) {
    if (out) *out = FileStats{};
    if (path.empty() || identity.empty()) return RAD_E_INVAL;

    /* Reclaim any abandoned `.tmp.XXXXXX` files left by an earlier SIGKILL/OOM mid-write. */
    (void)persist::sweep_stale_tmp_files(path, "prefix cache");

    struct stat st{};
    int open_err = RAD_OK;
    const int fd = persist::open_owned_readonly(path, &st, &open_err);
    if (fd == -1) return open_err;
    if (fd == -2) {
        RAD_WARN("prefix cache: %s is not used (not a regular file owned and writable only by "
                 "this server's user); starting cold", path.c_str());
        return RAD_E_FORMAT;
    }

    In in;
    in.f = ::fdopen(fd, "rb");
    if (!in.f) {
        ::close(fd);
        return RAD_E_IO;
    }
    in.file_size = st.st_size > 0 ? (uint64_t)st.st_size : 0;
    std::setvbuf(in.f, nullptr, _IOFBF, 1 << 20);
    struct Closer { FILE* f; ~Closer() { if (f) std::fclose(f); } } closer{ in.f };

    /* Safe unlink policy:
     *   - NEVER unlink files with unrecognized magic or mismatched model/build/config identity
     *     (a CLI typo pointing at a model/config/other-model cache must NEVER destroy it!).
     *   - Only unlink (when !keep_file) using inode verification AFTER either:
     *     (a) full verified load succeeds, or
     *     (b) payload/bounds corruption is detected AFTER both magic AND this exact identity's
     *         SHA-256 + string matched. */
    auto finish_unlink = [&]() {
        if (keep_file) return;
        persist::unlink_if_same_inode(path, st, "prefix cache");
    };
    auto cold = [&](const char* why, bool unlink_if_not_keep) {
        RAD_WARN("prefix cache: %s is not used (%s); starting cold", path.c_str(), why);
        if (unlink_if_not_keep) finish_unlink();
        return RAD_E_FORMAT;
    };

    if (!enabled_ || !tiers_ || !tiers_->host_on() || !demotable_)
        return cold("this server has no host tier to load it into", /*unlink=*/false);

    IdleTiers& T = *tiers_;
    const int64_t slot_bytes = T.arena_.slot_bytes();
    const int64_t ck_bytes   = slot_bytes_of(ck_store);
    if (slot_bytes <= 0 || block_size_ <= 0)
        return cold("invalid host-tier geometry", /*unlink=*/false);

    /* ---- 1. Read and verify framed header BEFORE any allocation (NEVER unlinks on mismatch) ---- */
    in.reset_crc();
    char magic[8] = {};
    uint32_t version = 0, flags = 0, id_len = 0;
    std::array<uint8_t, 32> file_id_hash{};
    if (!in.get(magic, sizeof magic) || std::memcmp(magic, kPcsMagic, sizeof magic) != 0)
        return cold("unrecognized header magic (wrong format or non-prefix-cache file)", /*unlink=*/false);
    if (!in.val(&version) || version != kPcsVersion)
        return cold("unsupported format version", /*unlink=*/false);
    if (!in.val(&flags) || flags != 0u)
        return cold("unsupported header flags", /*unlink=*/false);
    if (!in.val(&id_len) || id_len == 0 || id_len > kMaxIdLen || id_len > in.payload_remaining())
        return cold("invalid identity length", /*unlink=*/false);
    if (!in.get(file_id_hash.data(), file_id_hash.size()))
        return cold("short file in header digest", /*unlink=*/false);

    std::string id;
    id.resize(id_len);
    if (!in.get(id.data(), id_len))
        return cold("short file in identity", /*unlink=*/false);

    uint64_t n_ent = 0, n_ck = 0, n_rows = 0;
    if (!in.val(&n_ent) || !in.val(&n_ck) || !in.val(&n_rows))
        return cold("short file in header counts", /*unlink=*/false);

    const uint32_t computed_hdr_crc = in.crc;
    uint32_t file_hdr_crc = 0;
    if (!in.raw_val(&file_hdr_crc) || file_hdr_crc != computed_hdr_crc)
        return cold("corrupt header checksum", /*unlink=*/false);

    const std::string want_id = file_id(identity, slot_bytes, ck_bytes, block_size_);
    const std::array<uint8_t, 32> want_hash = sha256_bytes(want_id.data(), want_id.size());
    if (file_id_hash != want_hash || id != want_id)
        return cold("written by another model, build, config, or KV layout", /*unlink=*/false);

    /* ---- 2. Strict pre-allocation file-size & overflow bounds check (identity now matched) ---- */
    const uint64_t ent_rec_bytes = (uint64_t)sizeof(BlockHash) + sizeof(uint64_t) +
                                   sizeof(int64_t) + sizeof(uint8_t) +
                                   (uint64_t)block_size_ * sizeof(int32_t) + (uint64_t)slot_bytes;
    const uint64_t ck_rec_bytes  = ck_bytes > 0
                                       ? ((uint64_t)sizeof(BlockHash) + sizeof(uint64_t) +
                                          sizeof(int64_t) + sizeof(uint64_t) + (uint64_t)ck_bytes)
                                       : 0ull;
    const uint64_t row_min_bytes = (uint64_t)sizeof(uint64_t) + sizeof(int64_t) +
                                   sizeof(uint64_t) + sizeof(uint64_t) + sizeof(uint32_t) +
                                   sizeof(uint64_t);

    if (in.remaining() < kTrailerBytes)
        return cold("truncated file (missing trailer)", /*unlink=*/true);
    const uint64_t avail_payload = in.payload_remaining();
    uint64_t min_ent = 0, min_ck = 0, min_rows = 0;
    if (!persist::checked_mul_le(n_ent, ent_rec_bytes, avail_payload, &min_ent) ||
        !persist::checked_mul_le(n_ck, ck_rec_bytes, avail_payload - min_ent, &min_ck) ||
        !persist::checked_mul_le(n_rows, row_min_bytes, avail_payload - min_ent - min_ck, &min_rows))
        return cold("header record counts exceed file size", /*unlink=*/true);

    /* ---- 3. Stream payload into cache while computing CRC32C ---- */
    const Stats saved_stats = stats_;
    FileStats loaded{};
    const uint64_t now = rad_mono_ns();
    std::vector<char> skip_scratch;
    std::vector<int32_t> toks((size_t)block_size_);

    in.reset_crc();
    {
        std::lock_guard lk(T.mu_);
        for (uint64_t i = 0; i < n_ent && in.ok; ++i) {
            BlockHash h;
            uint64_t age = 0;
            int64_t depth = 0;
            uint8_t children = 0;
            in.val(&h);
            in.val(&age);
            in.val(&depth);
            in.val(&children);
            in.get(toks.data(), toks.size() * sizeof(int32_t));
            if (depth < 0) { in.ok = false; break; }
            /* Most valuable first: once the arena is full the rest is skipped in O(1) memory. */
            const int32_t slot = (in.ok && !map_.count(h)) ? T.arena_.alloc() : -1;
            if (slot >= 0) {
                if (!in.get(T.arena_.at(slot), (size_t)slot_bytes)) {
                    T.arena_.free(slot);
                    break;
                }
            } else {
                if (!in.skip_crc((uint64_t)slot_bytes, skip_scratch)) break;
                continue;
            }
            const uint64_t used = stamp_of(now, age);
            Entry e;
            e.tokens = toks;
            /* Recomputed from actually-loaded session chains below so skipped/omitted children
             * never leave phantom n_children counts. */
            e.n_children = 0;
            e.used_ns = used;
            map_.emplace(h, std::move(e));
            IdleTiers::Rec& r = T.recs_[h];
            r.tier = KVTier::Host;
            r.host_slot = slot;
            r.used_ns = used;
            r.depth = depth;
            T.relist(h, r);
            ++loaded.entries;
        }
    }

    for (uint64_t i = 0; i < n_ck && in.ok; ++i) {
        Ckpt c{};
        uint64_t age = 0;
        in.val(&c.prefix);
        in.val(&c.session);
        in.val(&c.pos);
        in.val(&age);
        if (!in.ok) break;
        /* Ensure restored session ids stay in the restored namespace and never collide with live
         * request ids. */
        c.session |= kRestoredId;
        int32_t slot = -1;
        /* Only restore checkpoints whose prefix block actually loaded into `map_`. */
        const bool fits = kv_ && ck_store && map_.count(c.prefix) &&
                          !ck_by_prefix_.count(c.prefix) && c.pos > 0 && c.pos % block_size_ == 0;
        if (fits && kv_->alloc_checkpoint(&slot) < 0) slot = -1;
        if (slot >= 0) {
            if (!in.get(ck_store->at(slot), (size_t)ck_bytes)) {
                kv_->free_checkpoint(slot);
                break;
            }
        } else {
            if (!in.skip_crc((uint64_t)ck_bytes, skip_scratch)) break;
            continue;
        }
        c.slot = slot;
        c.valid = true;
        c.used = c.made = ++clock_;
        c.used_ns = stamp_of(now, age);
        ck_by_prefix_.emplace(c.prefix, c);
        ++ck_positions_[c.pos];
        ck_by_session_[c.session].push_back(c.prefix);
        T.note_snapshot(c.prefix, slot, c.pos);
        ++loaded.snapshots;
    }

    {
        std::lock_guard lk(T.mu_);
        std::unordered_set<std::pair<BlockHash, BlockHash>, BlockPairHash> seen_edges;
        for (uint64_t i = 0; i < n_rows && in.ok; ++i) {
            uint64_t sid = 0, first = 0, last = 0, n_chain = 0;
            IdleTiers::Session s;
            s.last_lora_slot = -1;
            uint32_t label_len = 0;
            in.val(&sid);
            in.val(&s.n_tokens);
            in.val(&first);
            in.val(&last);
            in.val(&label_len);
            if (!in.ok || s.n_tokens < 0 || label_len > kMaxLabelLen ||
                label_len > in.payload_remaining()) {
                in.ok = false;
                break;
            }
            s.label.resize(label_len);
            if (!in.get(s.label.data(), label_len)) break;
            if (!in.val(&n_chain)) break;
            uint64_t chain_bytes = 0;
            if (n_chain > kMaxChainLen ||
                !persist::checked_mul_le(n_chain, sizeof(BlockHash), in.payload_remaining(),
                                         &chain_bytes)) {
                in.ok = false;
                break;
            }
            s.chain.resize((size_t)n_chain);
            if (!in.get(s.chain.data(), (size_t)chain_bytes)) break;
            sid |= kRestoredId;
            if (s.chain.empty() || !map_.count(s.chain[0]) || T.sessions_.count(sid)) continue;
            s.first_seen_ns = stamp_of(now, first);
            s.last_used_ns  = stamp_of(now, last);
            /* Recompute exact parent->child branch counts across actually-loaded blocks. */
            for (size_t j = 0; j + 1 < s.chain.size(); ++j) {
                auto pit = map_.find(s.chain[j]);
                if (pit == map_.end() || !map_.count(s.chain[j + 1])) continue;
                if (seen_edges.emplace(s.chain[j], s.chain[j + 1]).second &&
                    pit->second.n_children < 255)
                    ++pit->second.n_children;
            }
            T.roots_[s.chain[0]].push_back(sid);
            T.sessions_.emplace(sid, std::move(s));
            ++loaded.sessions;
        }
    }

    /* ---- 4. Verify payload CRC32C, exact payload length, trailer magic, and true EOF ---- */
    const uint32_t computed_crc   = in.crc;
    const uint64_t computed_bytes = in.hashed_bytes;
    uint32_t file_crc = 0;
    uint64_t file_payload_bytes = 0;
    char trailer_magic[8] = {};
    const bool trailer_ok = in.ok && in.raw_val(&file_crc) && in.raw_val(&file_payload_bytes) &&
                            in.raw(trailer_magic, sizeof trailer_magic) &&
                            std::memcmp(trailer_magic, kPcsTrailerMagic, sizeof trailer_magic) == 0 &&
                            file_crc == computed_crc && file_payload_bytes == computed_bytes &&
                            in.remaining() == 0 && std::fgetc(in.f) == EOF && std::feof(in.f);
    if (!trailer_ok) {
        clear();
        stats_ = saved_stats;
        {
            std::lock_guard lk(T.mu_);
            T.sessions_.clear();
            T.roots_.clear();
        }
        return cold("short file, trailing bytes, or bad CRC32C checksum", /*unlink=*/true);
    }

    loaded.bytes = (int64_t)in.pos;
    if (out) *out = loaded;
    /* Rows whose chain lost a block that was not saved (no host copy) are cut at the next step. */
    dead_pending_ = true;
    /* Unlink only AFTER full verification succeeded (and only when keep_file == false). */
    finish_unlink();
    return RAD_OK;
}

}  /* namespace rad */
