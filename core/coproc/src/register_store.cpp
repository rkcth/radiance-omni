// coproc_proto — scoped opaque immutable register store implementation.
// SPDX-License-Identifier: Apache-2.0
#include <coproc/register_store.hpp>

#include <algorithm>
#include <cstring>
#include <limits>

namespace coproc {
namespace {

constexpr char kMagic[8] = {'C', 'P', 'R', 'E', 'G', '0', '0', '1'};
constexpr uint32_t kVersionV1 = 1;
constexpr uint32_t kVersionV2 = 2; // adds per-tenant next_id table (prevents handle reuse after eviction)
constexpr size_t kMaxString = 4u * 1024u * 1024u;
constexpr size_t kMinSerializedRecord = 8 + 8 + 5 * 4;
constexpr size_t kMinSerializedTenantMeta = 4 + 8;
constexpr size_t kMaxHandlePrefixLimit = 16;
// Store-wide OOM backstops. Configured per-tenant caps are enforced in
// addition to these absolute ceilings; no tenant can evict another tenant.
constexpr size_t kAbsoluteMaxRecords = 100'000;
constexpr size_t kAbsoluteMaxTotalBytes = 64u * 1024u * 1024u;

void put_u32(std::vector<uint8_t>& out, uint32_t v) {
  for (int i = 0; i < 4; ++i) out.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xff));
}
void put_u64(std::vector<uint8_t>& out, uint64_t v) {
  for (int i = 0; i < 8; ++i) out.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xff));
}
bool put_str(std::vector<uint8_t>& out, std::string_view s) {
  if (s.size() > kMaxString || s.size() > std::numeric_limits<uint32_t>::max()) {
    return false;
  }
  put_u32(out, static_cast<uint32_t>(s.size()));
  out.insert(out.end(), s.begin(), s.end());
  return true;
}

struct Reader {
  const std::vector<uint8_t>& in;
  size_t pos = 0;
  bool ok = true;

  size_t remaining() const {
    return pos <= in.size() ? in.size() - pos : 0;
  }
  bool need(size_t n) {
    if (!ok || pos > in.size() || remaining() < n) {
      ok = false;
      return false;
    }
    return true;
  }
  uint32_t u32() {
    if (!need(4)) return 0;
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) v |= static_cast<uint32_t>(in[pos++]) << (8 * i);
    return v;
  }
  uint64_t u64() {
    if (!need(8)) return 0;
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= static_cast<uint64_t>(in[pos++]) << (8 * i);
    return v;
  }
  std::string str() {
    const uint32_t n = u32();
    if (!ok || n > kMaxString) {
      ok = false;
      return {};
    }
    // Never form pos + n: all bounds checks use subtraction from remaining.
    if (remaining() < static_cast<size_t>(n)) {
      ok = false;
      return {};
    }
    std::string s(reinterpret_cast<const char*>(in.data() + pos), n);
    pos += n;
    return s;
  }
};

size_t add_sat(size_t a, size_t b) {
  const size_t max = std::numeric_limits<size_t>::max();
  return b > max - a ? max : a + b;
}

} // namespace

size_t RegisterKeyHash::operator()(const RegisterKey& k) const noexcept {
  // FNV-1a over tenant first. Tenant is part of the key, never a global hash.
  uint64_t h = 1469598103934665603ull;
  auto mix = [&h](std::string_view s) {
    for (unsigned char c : s) {
      h ^= c;
      h *= 1099511628211ull;
    }
    h ^= 0xff;
    h *= 1099511628211ull;
  };
  mix(k.tenant);
  mix(k.engine_version);
  mix(k.tag);
  mix(k.canonical_query);
  h ^= k.snapshot_gen;
  h *= 1099511628211ull;
  return static_cast<size_t>(h);
}

RegisterStore::RegisterStore(RegisterStoreOptions opts) : opts_(std::move(opts)) {
  if (opts_.max_records == 0) opts_.max_records = 1;
  if (opts_.max_total_bytes == 0) opts_.max_total_bytes = 1;
  if (opts_.max_handle_prefix_bytes == 0) opts_.max_handle_prefix_bytes = 1;
  if (opts_.max_handle_prefix_bytes > kMaxHandlePrefixLimit) {
    opts_.max_handle_prefix_bytes = kMaxHandlePrefixLimit;
  }
  valid_ = is_valid_handle_prefix(opts_.handle_prefix,
                                  opts_.max_handle_prefix_bytes);
}

size_t RegisterStore::record_charge(const RegisterRecord& r) {
  size_t n = add_sat(sizeof(RegisterRecord), sizeof(Entry) + 64);
  n = add_sat(n, r.tenant.size());
  n = add_sat(n, r.engine_version.size());
  n = add_sat(n, r.tag.size());
  n = add_sat(n, r.canonical_query.size());
  n = add_sat(n, r.payload.size());
  return n;
}

std::string RegisterStore::handle_for(uint64_t id) const {
  return "#" + opts_.handle_prefix + std::to_string(id);
}

void RegisterStore::touch_locked(TenantState& ts, uint64_t id) const {
  auto it = ts.by_id.find(id);
  if (it == ts.by_id.end()) return;
  ts.lru.erase(it->second.lru_it);
  ts.lru.push_front(id);
  it->second.lru_it = ts.lru.begin();
}

bool RegisterStore::evict_one_locked(TenantState& ts) {
  if (ts.lru.empty()) return false;
  const uint64_t victim = ts.lru.back();
  ts.lru.pop_back();
  auto it = ts.by_id.find(victim);
  if (it == ts.by_id.end()) return false;
  RegisterKey key{it->second.rec.tenant, it->second.rec.engine_version,
                  it->second.rec.tag, it->second.rec.canonical_query,
                  it->second.rec.snapshot_gen};
  ts.dedup.erase(key);
  ts.total_bytes -= std::min(ts.total_bytes, it->second.charged_bytes);
  total_bytes_ -= std::min(total_bytes_, it->second.charged_bytes);
  ts.by_id.erase(it);
  total_records_ -= std::min<size_t>(total_records_, 1);
  return true;
}

std::string RegisterStore::put(const RegisterKey& key, std::string payload) {
  if (!valid_ || payload.size() > opts_.max_payload_bytes) return {};
  RegisterRecord rec;
  rec.tenant = key.tenant;
  rec.engine_version = key.engine_version;
  rec.tag = key.tag;
  rec.canonical_query = key.canonical_query;
  rec.snapshot_gen = key.snapshot_gen;
  rec.payload = std::move(payload);
  const size_t charge = record_charge(rec);
  if (charge > opts_.max_total_bytes || charge > kAbsoluteMaxTotalBytes) {
    return {};
  }

  std::lock_guard<std::mutex> lk(mu_);
  auto tit = tenants_.find(key.tenant);
  if (tit != tenants_.end()) {
    TenantState& ts = tit->second;
    auto dit = ts.dedup.find(key);
    if (dit != ts.dedup.end()) {
      const uint64_t id = dit->second;
      auto bit = ts.by_id.find(id);
      if (bit != ts.by_id.end()) {
        touch_locked(ts, id);
        return handle_for(id);
      }
      ts.dedup.erase(dit);
    }
  } else {
    const size_t meta_charge =
        add_sat(sizeof(TenantState) + 64, key.tenant.size());
    const size_t needed = add_sat(meta_charge, charge);
    // Do not materialize an empty TenantState if global caps already reject.
    if (tenants_.size() >= kAbsoluteMaxRecords ||
        total_records_ >= kAbsoluteMaxRecords ||
        needed > kAbsoluteMaxTotalBytes ||
        total_bytes_ > kAbsoluteMaxTotalBytes - needed) {
      return {};
    }
    tit = tenants_.emplace(key.tenant, TenantState{}).first;
    total_bytes_ += meta_charge;
  }

  TenantState& ts = tit->second;
  if (ts.next_id == 0) return {};
  // Fail before evicting this tenant's own entries if even clearing all of its
  // entries cannot satisfy the global caps.
  const size_t other_records =
      total_records_ >= ts.by_id.size() ? total_records_ - ts.by_id.size() : 0;
  const size_t other_bytes =
      total_bytes_ >= ts.total_bytes ? total_bytes_ - ts.total_bytes : 0;
  if (other_records >= kAbsoluteMaxRecords ||
      other_bytes > kAbsoluteMaxTotalBytes - charge) {
    if (ts.by_id.empty() && ts.next_id == 1) {
      const size_t meta_charge =
          add_sat(sizeof(TenantState) + 64, key.tenant.size());
      total_bytes_ -= std::min(total_bytes_, meta_charge);
      tenants_.erase(tit);
    }
    return {};
  }

  // Make room using only this tenant's LRU entries. A different tenant's
  // records are never eviction candidates.
  while ((ts.by_id.size() >= opts_.max_records ||
          ts.total_bytes > opts_.max_total_bytes - charge ||
          total_records_ >= kAbsoluteMaxRecords ||
          total_bytes_ > kAbsoluteMaxTotalBytes - charge) &&
         !ts.lru.empty()) {
    if (!evict_one_locked(ts)) break;
  }
  if (total_records_ >= kAbsoluteMaxRecords ||
      total_bytes_ > kAbsoluteMaxTotalBytes - charge ||
      ts.by_id.size() >= opts_.max_records ||
      ts.total_bytes > opts_.max_total_bytes - charge) {
    // Only erase brand-new tenants that have never allocated an ID; never erase
    // a tenant with next_id != 1, or its handle counter would reset and reuse IDs.
    if (ts.by_id.empty() && ts.next_id == 1) {
      const size_t meta_charge =
          add_sat(sizeof(TenantState) + 64, key.tenant.size());
      total_bytes_ -= std::min(total_bytes_, meta_charge);
      tenants_.erase(tit);
    }
    return {};
  }

  const uint64_t id = ts.next_id;
  if (ts.next_id == std::numeric_limits<uint64_t>::max()) {
    ts.next_id = 0;
  } else {
    ++ts.next_id;
  }
  rec.handle_id = id;

  Entry e;
  e.rec = std::move(rec);
  e.charged_bytes = charge;
  ts.lru.push_front(id);
  e.lru_it = ts.lru.begin();
  ts.by_id.emplace(id, std::move(e));
  ts.dedup.emplace(key, id);
  ts.total_bytes += charge;
  total_bytes_ += charge;
  ++total_records_;
  return handle_for(id);
}

std::optional<RegisterRecord> RegisterStore::resolve(const std::string& tenant,
                                                     std::string_view handle) const {
  if (!valid_ || !is_valid_handle(handle)) return std::nullopt;
  const std::string prefix = "#" + opts_.handle_prefix;
  if (handle.size() <= prefix.size() ||
      handle.substr(0, prefix.size()) != prefix) {
    return std::nullopt;
  }
  uint64_t id = 0;
  for (size_t p = prefix.size(); p < handle.size(); ++p) {
    const char c = handle[p];
    if (c < '0' || c > '9') return std::nullopt;
    const uint64_t digit = static_cast<uint64_t>(c - '0');
    if (id > (UINT64_MAX - digit) / 10) return std::nullopt;
    id = id * 10 + digit;
  }
  if (id == 0) return std::nullopt;

  std::lock_guard<std::mutex> lk(mu_);
  auto tit = tenants_.find(tenant);
  if (tit == tenants_.end()) return std::nullopt;
  TenantState& ts = tit->second;
  auto it = ts.by_id.find(id);
  if (it == ts.by_id.end()) return std::nullopt;
  touch_locked(ts, id);
  it = ts.by_id.find(id);
  return it->second.rec;
}

std::optional<std::string> RegisterStore::resolve_emit(const std::string& tenant,
                                                       std::string_view handle) const {
  auto rec = resolve(tenant, handle);
  if (!rec) return std::nullopt;
  return rec->payload;
}

size_t RegisterStore::size() const {
  std::lock_guard<std::mutex> lk(mu_);
  return total_records_;
}

size_t RegisterStore::size(const std::string& tenant) const {
  std::lock_guard<std::mutex> lk(mu_);
  auto it = tenants_.find(tenant);
  return it == tenants_.end() ? 0 : it->second.by_id.size();
}

void RegisterStore::clear() {
  std::lock_guard<std::mutex> lk(mu_);
  tenants_.clear();
  total_records_ = 0;
  total_bytes_ = 0;
}

bool RegisterStore::is_valid_handle(std::string_view handle) {
  // '#' + [a-z]{1..16} + [1-9][0-9]{0..19} (fits in uint64_t, <= 37 bytes)
  if (handle.size() < 3 || handle.size() > 37) return false;
  if (handle[0] != '#') return false;
  size_t i = 1;
  while (i < handle.size() && handle[i] >= 'a' && handle[i] <= 'z') ++i;
  if (i == 1 || i - 1 > 16 || i == handle.size()) return false;
  if (handle[i] == '0') return false;
  uint64_t id = 0;
  for (; i < handle.size(); ++i) {
    if (handle[i] < '0' || handle[i] > '9') return false;
    const uint64_t d = static_cast<uint64_t>(handle[i] - '0');
    if (id > (UINT64_MAX - d) / 10) return false;
    id = id * 10 + d;
  }
  return id != 0;
}

bool RegisterStore::is_valid_handle_prefix(std::string_view prefix,
                                           size_t max_bytes) {
  const size_t cap = std::min(max_bytes, kMaxHandlePrefixLimit);
  if (prefix.empty() || prefix.size() > cap) return false;
  for (char c : prefix) {
    if (c < 'a' || c > 'z') return false;
  }
  return true;
}

bool RegisterStore::serialize(std::vector<uint8_t>& out) const {
  std::lock_guard<std::mutex> lk(mu_);
  if (!valid_) return false;

  std::vector<std::string> tenant_names;
  tenant_names.reserve(tenants_.size());
  size_t total_records = 0;
  for (const auto& [tenant, ts] : tenants_) {
    tenant_names.push_back(tenant);
    total_records = add_sat(total_records, ts.by_id.size());
  }
  if (total_records > std::numeric_limits<uint32_t>::max() ||
      tenant_names.size() > std::numeric_limits<uint32_t>::max()) {
    return false;
  }
  std::sort(tenant_names.begin(), tenant_names.end());

  std::vector<uint8_t> encoded;
  encoded.insert(encoded.end(), kMagic, kMagic + 8);
  put_u32(encoded, kVersionV2);
  put_u64(encoded, 1); // fixed compatibility slot; real per-tenant next_id follows
  put_u32(encoded, static_cast<uint32_t>(total_records));
  put_u32(encoded, static_cast<uint32_t>(tenant_names.size()));
  for (const std::string& tenant : tenant_names) {
    const TenantState& ts = tenants_.at(tenant);
    if (!put_str(encoded, tenant)) return false;
    put_u64(encoded, ts.next_id);
  }
  for (const std::string& tenant : tenant_names) {
    const TenantState& ts = tenants_.at(tenant);
    std::vector<uint64_t> ids;
    ids.reserve(ts.by_id.size());
    for (const auto& [id, entry] : ts.by_id) {
      (void)entry;
      ids.push_back(id);
    }
    std::sort(ids.begin(), ids.end());
    for (uint64_t id : ids) {
      const RegisterRecord& r = ts.by_id.at(id).rec;
      put_u64(encoded, r.handle_id);
      put_u64(encoded, r.snapshot_gen);
      if (!put_str(encoded, r.tenant) ||
          !put_str(encoded, r.engine_version) ||
          !put_str(encoded, r.tag) ||
          !put_str(encoded, r.canonical_query) ||
          !put_str(encoded, r.payload)) {
        return false;
      }
    }
  }
  out = std::move(encoded);
  return true;
}

bool RegisterStore::deserialize(const std::vector<uint8_t>& in) {
  if (!valid_) return false;
  Reader rd{in};
  if (!rd.need(8)) return false;
  if (std::memcmp(in.data(), kMagic, 8) != 0) return false;
  rd.pos = 8;
  const uint32_t version = rd.u32();
  if (!rd.ok || (version != kVersionV1 && version != kVersionV2)) return false;
  const uint64_t next_id_hint = rd.u64();
  const uint32_t count = rd.u32();
  if (!rd.ok || next_id_hint == 0) return false;
  if (count > kAbsoluteMaxRecords) return false;

  size_t global_charged = 0;
  std::unordered_map<std::string, uint64_t> persisted_next_ids;
  if (version == kVersionV2) {
    const uint32_t tenant_meta_count = rd.u32();
    if (!rd.ok || tenant_meta_count > kAbsoluteMaxRecords) return false;
    if (static_cast<size_t>(tenant_meta_count) >
        rd.remaining() / kMinSerializedTenantMeta) {
      return false;
    }
    for (uint32_t t = 0; t < tenant_meta_count; ++t) {
      std::string tname = rd.str();
      const uint64_t tnext = rd.u64();
      if (!rd.ok) return false;
      if (persisted_next_ids.count(tname)) return false;
      const size_t meta_charge =
          add_sat(sizeof(TenantState) + 64, tname.size());
      if (meta_charge > kAbsoluteMaxTotalBytes ||
          global_charged > kAbsoluteMaxTotalBytes - meta_charge) {
        return false;
      }
      global_charged += meta_charge;
      persisted_next_ids.emplace(std::move(tname), tnext);
    }
  }

  // A record needs at least two u64s and five u32 lengths. This rejects a
  // declared 10M-record payload before any large allocation/loop.
  if (static_cast<size_t>(count) > rd.remaining() / kMinSerializedRecord) {
    return false;
  }
  const size_t min_charge = add_sat(sizeof(RegisterRecord),
                                    sizeof(RegisterStore::Entry) + 64);
  if (count > kAbsoluteMaxTotalBytes / min_charge) return false;

  std::unordered_map<std::string, TenantState> new_tenants;
  std::unordered_map<std::string, size_t> tenant_counts;
  uint64_t max_id = 0;

  for (uint32_t i = 0; i < count; ++i) {
    RegisterRecord r;
    r.handle_id = rd.u64();
    r.snapshot_gen = rd.u64();
    r.tenant = rd.str();
    r.engine_version = rd.str();
    r.tag = rd.str();
    r.canonical_query = rd.str();
    r.payload = rd.str();
    if (!rd.ok) return false; // fail fast; never iterate a corrupt count
    if (r.handle_id == 0 || r.handle_id == UINT64_MAX) return false;
    if (r.payload.size() > opts_.max_payload_bytes) return false;

    const size_t charge = record_charge(r);
    if (charge > opts_.max_total_bytes) return false;
    if (global_charged > kAbsoluteMaxTotalBytes - charge) return false;
    if (i >= kAbsoluteMaxRecords) return false;

    auto& ts = new_tenants[r.tenant];
    size_t& tenant_count = tenant_counts[r.tenant];
    if (tenant_count >= opts_.max_records || ts.by_id.size() >= opts_.max_records) {
      return false;
    }
    if (ts.total_bytes > opts_.max_total_bytes - charge) return false;
    if (ts.by_id.count(r.handle_id)) return false;

    RegisterKey key{r.tenant, r.engine_version, r.tag, r.canonical_query,
                    r.snapshot_gen};
    if (ts.dedup.count(key)) return false; // ambiguous duplicate mapping
    const uint64_t id = r.handle_id;
    max_id = std::max(max_id, id);

    Entry e;
    e.rec = std::move(r);
    e.charged_bytes = charge;
    ts.by_id.emplace(id, std::move(e));
    ts.dedup.emplace(std::move(key), id);
    ts.total_bytes += charge;
    global_charged += charge;
    ++tenant_count;
  }
  if (!rd.ok || rd.pos != in.size()) return false;
  if (max_id == UINT64_MAX) return false;

  // Preserve empty tenants that had evicted records so their next_id never
  // resets to 1 after round-trip.
  for (const auto& [tname, tnext] : persisted_next_ids) {
    if (!new_tenants.count(tname)) {
      TenantState ts;
      ts.next_id = tnext;
      new_tenants.emplace(tname, std::move(ts));
    }
  }

  // Rebuild each tenant's recency/id sequence independently. Persisted
  // per-tenant next_id (v2) ensures previously evicted handle IDs are never
  // reused for unrelated payloads.
  for (auto& [tenant, ts] : new_tenants) {
    std::vector<uint64_t> ids;
    ids.reserve(ts.by_id.size());
    uint64_t tenant_max = 0;
    for (const auto& [id, entry] : ts.by_id) {
      (void)entry;
      ids.push_back(id);
      tenant_max = std::max(tenant_max, id);
    }
    std::sort(ids.begin(), ids.end(), std::greater<uint64_t>());
    for (uint64_t id : ids) {
      auto it = ts.by_id.find(id);
      ts.lru.push_back(id);
      it->second.lru_it = std::prev(ts.lru.end());
    }
    if (tenant_max == UINT64_MAX) return false;
    const uint64_t min_next = tenant_max + 1;
    auto pit = persisted_next_ids.find(tenant);
    if (pit != persisted_next_ids.end()) {
      // 0 represents an intentionally exhausted uint64_t ID space.
      if (pit->second == 0) {
        ts.next_id = 0;
      } else {
        if (pit->second < min_next) return false;
        ts.next_id = pit->second;
      }
    } else {
      ts.next_id = min_next;
    }
  }

  std::lock_guard<std::mutex> lk(mu_);
  tenants_ = std::move(new_tenants);
  total_records_ = count;
  total_bytes_ = global_charged;
  return true;
}

} // namespace coproc