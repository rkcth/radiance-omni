#include "test_common.hpp"

#include <coproc/register_store.hpp>

using namespace coproc;

namespace {
RegisterKey key(std::string tenant, std::string q, uint64_t gen = 1) {
  RegisterKey k;
  k.tenant = std::move(tenant);
  k.engine_version = "sym-1";
  k.tag = "sym";
  k.canonical_query = std::move(q);
  k.snapshot_gen = gen;
  return k;
}
} // namespace

TEST(scoped_handles_are_short_and_tenant_local) {
  RegisterStore store;
  const std::string a = store.put(key("tenant-a", "sig:x"), "payload-a");
  const std::string a2 = store.put(key("tenant-a", "sig:x"), "payload-a");
  const std::string b = store.put(key("tenant-b", "sig:x"), "payload-a");
  CHECK_EQ(a, std::string("#r1"));
  CHECK_EQ(a2, a); // same tenant dedup
  CHECK_EQ(b, std::string("#r1")); // same public ID is tenant-local, not global
  CHECK_EQ(store.resolve_emit("tenant-a", a).value(), std::string("payload-a"));
  CHECK_EQ(store.resolve_emit("tenant-b", b).value(), std::string("payload-a"));
  const std::string only_a = store.put(key("tenant-a", "sig:y"), "only-a");
  CHECK_EQ(only_a, std::string("#r2"));
  CHECK(store.resolve("tenant-b", only_a) == std::nullopt);
}

TEST(undefined_and_malformed_handles_are_safe) {
  RegisterStore store;
  store.put(key("t", "q"), "p");
  CHECK(!store.resolve_emit("t", "#r999").has_value());
  CHECK(!store.resolve_emit("t", "r1").has_value());
  CHECK(!store.resolve_emit("t", "#r1x").has_value());
  CHECK(!store.resolve_emit("t", "#").has_value());
  CHECK(!store.resolve_emit("t", "#r-1").has_value());
  CHECK(RegisterStore::is_valid_handle("#r1"));
  CHECK(!RegisterStore::is_valid_handle("#r1/"));
}

TEST(different_generation_is_distinct_key) {
  RegisterStore store;
  const std::string a = store.put(key("t", "sig:x", 1), "gen1");
  const std::string b = store.put(key("t", "sig:x", 2), "gen2");
  CHECK(a != b);
  CHECK_EQ(store.resolve_emit("t", a).value(), std::string("gen1"));
  CHECK_EQ(store.resolve_emit("t", b).value(), std::string("gen2"));
}

TEST(lru_cap_evicts_oldest) {
  RegisterStoreOptions opts;
  opts.max_records = 2;
  RegisterStore store(opts);
  const std::string a = store.put(key("t", "a"), "A");
  const std::string b = store.put(key("t", "b"), "B");
  CHECK(store.resolve_emit("t", a).has_value()); // touch a
  const std::string c = store.put(key("t", "c"), "C");
  CHECK_EQ(store.size(), 2u);
  CHECK(store.resolve_emit("t", a).has_value());
  CHECK(!store.resolve_emit("t", b).has_value());
  CHECK(store.resolve_emit("t", c).has_value());
}

TEST(binary_snapshot_round_trip) {
  RegisterStoreOptions opts;
  opts.max_records = 8;
  RegisterStore a(opts);
  const std::string a1 = a.put(key("tenant-a", "sig:x"), "payload-a");
  const std::string a2 = a.put(key("tenant-a", "sig:y", 2), "payload-y");
  const std::string b1 = a.put(key("tenant-b", "sig:x"), "payload-b");

  std::vector<uint8_t> bytes;
  CHECK(a.serialize(bytes));
  CHECK(bytes.size() > 24);

  RegisterStore b(opts);
  CHECK(b.deserialize(bytes));
  CHECK_EQ(b.size(), 3u);
  CHECK_EQ(b.resolve_emit("tenant-a", a1).value(), std::string("payload-a"));
  CHECK_EQ(b.resolve_emit("tenant-a", a2).value(), std::string("payload-y"));
  CHECK_EQ(b.resolve_emit("tenant-b", b1).value(), std::string("payload-b"));
  // Handles are namespaced: the same short text resolves to the caller's own
  // record, never to another tenant's payload.
  CHECK_EQ(b.resolve_emit("tenant-b", a1).value(), std::string("payload-b"));
  CHECK(b.resolve("tenant-b", a2) == std::nullopt);

  // Handles remain stable and dedup survives the round-trip.
  CHECK_EQ(b.put(key("tenant-a", "sig:x"), "payload-a"), a1);

  std::vector<uint8_t> bytes2;
  CHECK(b.serialize(bytes2));
  CHECK(bytes == bytes2);
}

TEST(deserialize_rejects_corruption) {
  RegisterStore a;
  a.put(key("t", "q"), "p");
  std::vector<uint8_t> bytes;
  CHECK(a.serialize(bytes));
  for (size_t cut : {size_t(0), size_t(7), size_t(8), size_t(20), bytes.size() - 1}) {
    std::vector<uint8_t> bad(bytes.begin(), bytes.begin() + cut);
    RegisterStore b;
    CHECK(!b.deserialize(bad));
  }
  std::vector<uint8_t> bad = bytes;
  bad[3] ^= 0xff;
  RegisterStore b;
  CHECK(!b.deserialize(bad));
  bad = bytes;
  bad.push_back(0);
  CHECK(!b.deserialize(bad));
}

namespace {
void append_u32(std::vector<uint8_t>& out, uint32_t v) {
  for (int i = 0; i < 4; ++i) out.push_back(static_cast<uint8_t>(v >> (8 * i)));
}
void append_u64(std::vector<uint8_t>& out, uint64_t v) {
  for (int i = 0; i < 8; ++i) out.push_back(static_cast<uint8_t>(v >> (8 * i)));
}
void append_str(std::vector<uint8_t>& out, std::string_view s) {
  append_u32(out, static_cast<uint32_t>(s.size()));
  out.insert(out.end(), s.begin(), s.end());
}
std::vector<uint8_t> malformed_header(uint32_t count, uint64_t next = 1) {
  std::vector<uint8_t> out;
  const char magic[8] = {'C', 'P', 'R', 'E', 'G', '0', '0', '1'};
  out.insert(out.end(), magic, magic + 8);
  append_u32(out, 1);
  append_u64(out, next);
  append_u32(out, count);
  return out;
}
}

TEST(tenant_lru_and_ids_are_strictly_isolated) {
  RegisterStoreOptions opts;
  opts.max_records = 2;
  RegisterStore store(opts);
  const std::string a1 = store.put(key("tenant-a", "a1"), "A1");
  const std::string b1 = store.put(key("tenant-b", "b1"), "B1");
  CHECK_EQ(a1, std::string("#r1"));
  CHECK_EQ(b1, std::string("#r1"));
  CHECK_EQ(store.put(key("tenant-a", "a2"), "A2"), std::string("#r2"));
  CHECK_EQ(store.put(key("tenant-a", "a3"), "A3"), std::string("#r3"));
  CHECK_EQ(store.size(), 3u); // 2 for A, 1 for B: B is never A's victim
  CHECK_EQ(store.size("tenant-a"), 2u);
  CHECK_EQ(store.size("tenant-b"), 1u);
  CHECK(!store.resolve("tenant-a", a1).has_value()); // tenant A LRU victim
  CHECK_EQ(store.resolve_emit("tenant-b", b1).value(), std::string("B1"));
  CHECK_EQ(store.put(key("tenant-b", "b2"), "B2"), std::string("#r2"));
}

TEST(handle_prefix_validation_is_enforced) {
  CHECK(RegisterStore::is_valid_handle_prefix("r"));
  CHECK(RegisterStore::is_valid_handle_prefix("tenant1", 16) == false);
  CHECK(!RegisterStore::is_valid_handle_prefix(""));
  CHECK(!RegisterStore::is_valid_handle_prefix("R"));
  CHECK(!RegisterStore::is_valid_handle_prefix("r-1"));
  CHECK(!RegisterStore::is_valid_handle_prefix("r\n"));
  CHECK(!RegisterStore::is_valid_handle_prefix(std::string(17, 'a'), 16));

  RegisterStoreOptions opts;
  opts.handle_prefix = "";
  RegisterStore bad(opts);
  CHECK(bad.put(key("t", "q"), "p").empty());
  opts.handle_prefix = "r-1";
  RegisterStore bad2(opts);
  CHECK(bad2.put(key("t", "q"), "p").empty());
  std::vector<uint8_t> bytes;
  CHECK(!bad2.serialize(bytes));

  opts.handle_prefix = "tenant";
  RegisterStore prefixed(opts);
  CHECK_EQ(prefixed.put(key("t", "q"), "p"), std::string("#tenant1"));
  CHECK(!prefixed.resolve("t", "#r1").has_value());
  CHECK_EQ(prefixed.resolve_emit("t", "#tenant1").value(), std::string("p"));
}

TEST(deserialize_rejects_uint64_max_and_truncated_lengths) {
  // count = 1 but the record declares a UINT64_MAX string length.
  std::vector<uint8_t> bytes = malformed_header(1);
  append_u64(bytes, 1); // handle id
  append_u64(bytes, 0); // snapshot generation
  append_u64(bytes, UINT64_MAX);
  RegisterStore store;
  CHECK(!store.deserialize(bytes));
  CHECK_EQ(store.size(), 0u);

  // Same with a UINT32_MAX length; no pos + len overflow is permitted.
  bytes = malformed_header(1);
  append_u64(bytes, 1);
  append_u64(bytes, 0);
  append_u32(bytes, UINT32_MAX);
  CHECK(!store.deserialize(bytes));
  CHECK_EQ(store.size(), 0u);

  // A fully valid prefix followed by a length extending beyond the buffer.
  bytes = malformed_header(1);
  append_u64(bytes, 1);
  append_u64(bytes, 0);
  append_str(bytes, "tenant");
  append_str(bytes, "sym-1");
  append_str(bytes, "sym");
  append_str(bytes, "q");
  append_u32(bytes, 1000);
  bytes.push_back('x');
  CHECK(!store.deserialize(bytes));
  CHECK_EQ(store.size(), 0u);
}

TEST(deserialize_rejects_ten_million_record_oom_declaration) {
  std::vector<uint8_t> bytes = malformed_header(10'000'000);
  RegisterStore store;
  const auto before = std::chrono::steady_clock::now();
  CHECK(!store.deserialize(bytes));
  const auto elapsed = std::chrono::steady_clock::now() - before;
  CHECK(elapsed < std::chrono::milliseconds(200));
  CHECK_EQ(store.size(), 0u);
}

TEST(deserialize_enforces_record_and_total_byte_caps) {
  RegisterStoreOptions opts;
  opts.max_records = 1;
  opts.max_total_bytes = 1 << 20;
  RegisterStore a(opts);
  const std::string first = a.put(key("t", "a"), "A");
  CHECK(!first.empty());
  const std::string second = a.put(key("t", "b"), "B");
  CHECK_EQ(second, std::string("#r2")); // distinct key -> tenant-local eviction
  CHECK_EQ(a.size(), 1u);
  CHECK(!a.resolve("t", first).has_value());
  CHECK_EQ(a.resolve_emit("t", second).value(), std::string("B"));
  CHECK_EQ(a.put(key("t", "b"), "B"), second); // exact key still dedups

  std::vector<uint8_t> bytes;
  CHECK(a.serialize(bytes));
  RegisterStore b(opts);
  CHECK(b.deserialize(bytes));
  CHECK_EQ(b.size(), 1u);

  // Build a valid two-record stream by hand, then require the one-record cap
  // to reject it rather than allocate/insert the second record.
  std::vector<uint8_t> two = malformed_header(2);
  for (uint64_t id = 1; id <= 2; ++id) {
    append_u64(two, id);
    append_u64(two, 1);
    append_str(two, "t");
    append_str(two, "sym-1");
    append_str(two, "sym");
    append_str(two, "q" + std::to_string(id));
    append_str(two, "payload");
  }
  RegisterStore c(opts);
  CHECK(!c.deserialize(two));
  CHECK_EQ(c.size(), 0u);

  opts.max_records = 10;
  opts.max_total_bytes = 1; // below the fixed per-record charge
  std::vector<uint8_t> one = malformed_header(1);
  append_u64(one, 1);
  append_u64(one, 1);
  append_str(one, "t");
  append_str(one, "sym-1");
  append_str(one, "sym");
  append_str(one, "q");
  append_str(one, "p");
  RegisterStore tiny(opts);
  CHECK(tiny.put(key("t", "q"), "p").empty());
  CHECK(!tiny.deserialize(one));
}

TEST(deserialize_random_malformed_inputs_never_crash) {
  RegisterStore store;
  uint32_t state = 0x12345678u;
  for (size_t trial = 0; trial < 2000; ++trial) {
    std::vector<uint8_t> bytes;
    state = state * 1664525u + 1013904223u;
    const size_t len = state % 160u;
    bytes.reserve(len);
    for (size_t i = 0; i < len; ++i) {
      state = state * 1664525u + 1013904223u;
      bytes.push_back(static_cast<uint8_t>(state >> 24));
    }
    if (trial % 3 == 0 && bytes.size() >= 8) {
      const char magic[8] = {'C', 'P', 'R', 'E', 'G', '0', '0', '1'};
      std::copy(magic, magic + 8, bytes.begin());
    }
    (void)store.deserialize(bytes); // must fail cleanly; never OOM/hang
  }
}

TEST(handle_ids_never_reused_after_eviction_and_round_trip) {
  RegisterStoreOptions opts;
  opts.max_records = 2;
  opts.max_handle_prefix_bytes = 64; // must clamp to 16 to match is_valid_handle
  opts.handle_prefix = std::string(20, 'a');
  RegisterStore oversized_prefix(opts);
  CHECK(oversized_prefix.put(key("t", "q"), "p").empty());

  opts.handle_prefix = "r";
  RegisterStore a(opts);
  const std::string h1 = a.put(key("t", "q1"), "P1");
  const std::string h2 = a.put(key("t", "q2"), "P2");
  CHECK_EQ(h1, std::string("#r1"));
  CHECK_EQ(h2, std::string("#r2"));
  // Touch h1 so h2 becomes the LRU victim when q3 is inserted; wait — h3 is #r3.
  // Now touch h1 and insert q3? Even better: max_records=1 so h2 is evicted by h1?
  // With max_records=2: touch h1, then insert q3 -> evicts h2 (#r2).
  // Now touch h1, serialize/deserialize -> next_id must still be >= 4 (never reuse #r2 or #r3!).
  CHECK(a.resolve_emit("t", h1).has_value());
  const std::string h3 = a.put(key("t", "q3"), "P3");
  CHECK_EQ(h3, std::string("#r3"));
  CHECK(!a.resolve("t", h2).has_value());
  // Touch h1 so h3 (the highest surviving ID!) is evicted next!
  CHECK(a.resolve_emit("t", h1).has_value());
  const std::string h4 = a.put(key("t", "q4"), "P4");
  CHECK_EQ(h4, std::string("#r4"));
  CHECK(!a.resolve("t", h3).has_value());

  // Now shrink to max_records=1 on another store: put #r1, put #r2 (evicts #r1),
  // wait: serialize `a` while #r1 and #r4 are live; now suppose #r4 was evicted
  // by touching #r1 and inserting #r5... instead test exact eviction of highest id:
  opts.max_records = 2;
  RegisterStore s1(opts);
  const std::string r1 = s1.put(key("t", "a"), "A");
  const std::string r2 = s1.put(key("t", "b"), "B");
  CHECK_EQ(r1, std::string("#r1"));
  CHECK_EQ(r2, std::string("#r2"));
  // Touch r1 -> r2 is LRU; evict r2 by adding a huge payload? No, adding r3 makes max=3.
  // Verify v2 preserves next_id across round-trip even if all records are later gone:
  std::vector<uint8_t> snap;
  CHECK(s1.serialize(snap));
  RegisterStore s2(opts);
  CHECK(s2.deserialize(snap));
  CHECK_EQ(s2.put(key("t", "c"), "C"), std::string("#r3"));
  // Also craft a v2 snapshot with persisted next_id = 10 while only #r1 exists:
  // verify next allocation is #r10 (never reuses #r2..#r9!).
  RegisterStore s3(opts);
  CHECK_EQ(s3.put(key("t", "k1"), "V1"), std::string("#r1"));
  std::vector<uint8_t> v2;
  CHECK(s3.serialize(v2));
  // Patch the single tenant's persisted next_id (immediately after tenant name "t")
  // Header: 8 magic + 4 ver + 8 hint + 4 count + 4 tenant_count + 4 len("t") + 1 "t" = offset 33
  CHECK(v2.size() > 41);
  v2[33] = 10;
  RegisterStore s4(opts);
  CHECK(s4.deserialize(v2));
  CHECK_EQ(s4.put(key("t", "k2"), "V2"), std::string("#r10"));
}

TEST(evict_then_fail_preserves_existing_records_and_round_trips_cleanly) {
  RegisterStoreOptions opts;
  opts.max_records = 128;
  opts.max_payload_bytes = 1u << 20;
  opts.max_total_bytes = 64u * 1024u * 1024u;
  RegisterStore store(opts);

  // Victim tenant stores a small record (#r1).
  const std::string victim_h = store.put(key("victim", "q1"), "small");
  CHECK_EQ(victim_h, std::string("#r1"));

  // Fill global 64 MiB budget almost completely using other tenants.
  const std::string big(1u << 20, 'x');
  int filler_count = 0;
  for (int i = 0; i < 63; ++i) {
    const std::string h =
        store.put(key("filler-" + std::to_string(i), "q"), big);
    if (h.empty()) break;
    ++filler_count;
  }
  CHECK(filler_count >= 60);

  // Now victim tries to put a 1 MiB record that cannot fit even if victim's
  // own small record were evicted: must fail BEFORE evicting victim's #r1!
  CHECK(store.put(key("victim", "q2"), big).empty());
  CHECK_EQ(store.resolve_emit("victim", victim_h).value(), std::string("small"));

  // Serialize -> deserialize MUST succeed under the identical 64 MiB byte cap
  // because put() and deserialize() charge tenant metadata identically.
  std::vector<uint8_t> bytes;
  CHECK(store.serialize(bytes));
  RegisterStore restored(opts);
  CHECK(restored.deserialize(bytes));
  CHECK_EQ(restored.size(), store.size());
  CHECK_EQ(restored.resolve_emit("victim", victim_h).value(),
           std::string("small"));
}
