// coproc_proto — scoped opaque immutable register store.
// SPDX-License-Identifier: Apache-2.0
#ifndef COPROC_REGISTER_STORE_HPP
#define COPROC_REGISTER_STORE_HPP

#include <coproc/types.hpp>

#include <cstddef>
#include <cstdint>
#include <list>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace coproc {

struct RegisterRecord {
  std::string tenant;         // tenant/project isolation boundary
  std::string engine_version;
  std::string tag;
  std::string canonical_query;
  uint64_t snapshot_gen = 0;
  std::string payload;        // immutable canonical payload
  uint64_t handle_id = 0;     // numeric part of "#rN"
};

/// Internal dedup key. NEVER a public/global content hash; lookups are always
/// scoped by tenant namespace first, so Tenant A cannot observe Tenant B.
struct RegisterKey {
  std::string tenant;
  std::string engine_version;
  std::string tag;
  std::string canonical_query;
  uint64_t snapshot_gen = 0;

  bool operator==(const RegisterKey& o) const noexcept {
    return tenant == o.tenant && engine_version == o.engine_version &&
           tag == o.tag && canonical_query == o.canonical_query &&
           snapshot_gen == o.snapshot_gen;
  }
};

struct RegisterKeyHash {
  size_t operator()(const RegisterKey& k) const noexcept;
};

struct RegisterStoreOptions {
  size_t max_records = 4096;       // per-tenant LRU/count cap
  size_t max_total_bytes = 16u * 1024u * 1024u; // per-tenant decoded-byte cap
  size_t max_payload_bytes = 1 << 20;
  size_t max_handle_prefix_bytes = 16;
  std::string handle_prefix = "r"; // "#r1"
};

class RegisterStore {
public:
  explicit RegisterStore(RegisterStoreOptions opts = {});

  /// Returns an existing scoped handle for the exact key, or allocates a new
  /// immutable handle. Dedup is strictly tenant-local.
  std::string put(const RegisterKey& key, std::string payload);

  /// Resolves a handle for `tenant`. Undefined, evicted, or cross-tenant
  /// handles return nullopt (out-of-scope safety).
  std::optional<RegisterRecord> resolve(const std::string& tenant,
                                        std::string_view handle) const;

  /// Terminal `<emit #id/>` resolution. Returns exact payload only for a
  /// defined handle in the current tenant scope; otherwise nullopt.
  std::optional<std::string> resolve_emit(const std::string& tenant,
                                          std::string_view handle) const;

  size_t size() const;
  size_t size(const std::string& tenant) const;
  void clear();

  /// Binary snapshot format: magic "CPREG001", versioned, little-endian,
  /// bounded counts, length-prefixed strings, deterministic order.
  bool serialize(std::vector<uint8_t>& out) const;
  bool deserialize(const std::vector<uint8_t>& in);

  static bool is_valid_handle(std::string_view handle);
  static bool is_valid_handle_prefix(std::string_view prefix,
                                     size_t max_bytes = 16);

private:
  struct Entry {
    RegisterRecord rec;
    std::list<uint64_t>::const_iterator lru_it;
    size_t charged_bytes = 0;
  };

  struct TenantState {
    std::unordered_map<RegisterKey, uint64_t, RegisterKeyHash> dedup;
    std::unordered_map<uint64_t, Entry> by_id;
    std::list<uint64_t> lru; // front = most recently used, tenant-local
    uint64_t next_id = 1;    // tenant-local allocation sequence
    size_t total_bytes = 0;  // key strings + payload, charged per tenant
  };

  mutable std::mutex mu_;
  RegisterStoreOptions opts_;
  mutable std::unordered_map<std::string, TenantState> tenants_;
  size_t total_records_ = 0; // hard global count across all tenants
  size_t total_bytes_ = 0;   // hard global decoded-byte charge
  bool valid_ = true;

  void touch_locked(TenantState& ts, uint64_t id) const;
  bool evict_one_locked(TenantState& ts);
  static size_t record_charge(const RegisterRecord& r);
  std::string handle_for(uint64_t id) const;
};

} // namespace coproc

#endif // COPROC_REGISTER_STORE_HPP
