/* Include the private Fleet implementation so refusal tests exercise its real callers without
 * opening a listener, loading a model, or adding a production-only control API. */
#include "rad_test.h"
#include "engine_priv.h"
#include "../core/fleet/fleet.cpp"
#include <cstdio>
#include <filesystem>
#include <fstream>

namespace rad {
struct EngineMemoryTestAccess {
    static RadStream init(Engine& e) {
        auto rank = std::make_unique<Engine::Rank>();
        CtxDesc desc; desc.program = &rank->program;
        if (rank->ctx.init(desc) < 0) return nullptr;
        auto stream = rank->ctx.stream();
        e.ranks_.push_back(std::move(rank));
        return stream;
    }
};
}
namespace rad::fleet {
namespace {
struct FleetMemoryTestAccess {
    static void write_text(const std::string& path, const std::string& text) {
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        REQUIRE(f.good());
        f << text;
    }

    static void passive_card_status() {
        if (!device_is_host()) SKIP("needs deterministic host VRAM accounting");
        FleetConfig config;
        REQUIRE_EQ(parse("models:\n  a: {model: /m/a.rad}\n", "idle.yaml", &config), RAD_OK);
        Fleet fleet(config);
        const std::string dev = radtest::make_tmp_dir("idle-card");
        std::filesystem::create_directory(dev + "/power");
        write_text(dev + "/gpu_busy_percent", "75\n");
        RadDeviceProps p{};
        CHECK_OK(rad_dev_set(0));
        CHECK_OK(rad_dev_props(0, &p));
        fleet.cards_ = {0};
        fleet.inventory_[0] = {p.arch, p.name, dev, p.vram_bytes};

        /* Even with no model, a different user of the device changes history's free bytes. */
        const auto before = fleet.status(false)["cards"][0]["free_bytes"].get<int64_t>();
        constexpr int64_t bytes = 1 << 20;
        void* page = rad_dev_alloc(bytes, RAD_MEM_DEVICE);
        REQUIRE(page);
        const json sample = fleet.status(false)["cards"][0];
        const auto after = sample["free_bytes"].get<int64_t>();
        rad_dev_free(page, RAD_MEM_DEVICE);
        CHECK_EQ(before - after, bytes);
        CHECK_EQ(sample["used_bytes"].get<int64_t>(), p.vram_bytes - after);
        CHECK(!sample.contains("process_bytes"));  /* no KFD attribution on the host backend */

        for (const char* state : {"suspending", "suspended"}) {
            write_text(dev + "/power/runtime_status", state);
            const json card = fleet.status()["cards"][0];
            CHECK(card["suspended"].get<bool>());
            CHECK_EQ(card["busy"].get<double>(), 0.0);
            CHECK_EQ(card["free_bytes"].get<int64_t>(), before);
        }
        write_text(dev + "/power/runtime_status", "active");
        CHECK_EQ(fleet.status()["cards"][0]["busy"].get<double>(), 0.75);
    }

    /* A load on another card can temporarily prevent the last unload from trimming. Its
     * eventual placement must not cause a retry to tear down a new resident's card. */
    static void deferred_reclaim() {
        FleetConfig config;
        REQUIRE_EQ(parse("models:\n  a:\n    model: /m/a.rad\n  b:\n    model: /m/b.rad\n",
                         "reclaim.yaml", &config), RAD_OK);
        Fleet fleet(config);
        auto* a = fleet.find("a");
        auto* b = fleet.find("b");
        REQUIRE(a && b);
        b->op.store(Fleet::kLoad);
        a->engine = std::make_shared<Engine>(a->entry.cfg);
        a->cards = {0};
        REQUIRE(fleet.unload(*a, 0, "last engine leaves during another load"));
        fleet.reclaim_tick();
        CHECK(fleet.pending_reclaim_.count(0));
        b->engine = std::make_shared<Engine>(b->entry.cfg);
        b->cards = {0};
        b->op.store(Fleet::kIdle);
        CHECK(!fleet.card_quiet(0, nullptr));
        fleet.reclaim_tick();
        CHECK(fleet.pending_reclaim_.empty());
        b->parked = true;
        CHECK(fleet.card_quiet(0, nullptr));
        CHECK(!fleet.card_empty(0, nullptr));
        a->op.store(Fleet::kUnload);
        REQUIRE(fleet.unload(*b, 0, "concurrent unload"));
        CHECK(fleet.pending_reclaim_.count(0));
        a->op.store(Fleet::kIdle);
        fleet.reclaim_tick();
        CHECK(fleet.pending_reclaim_.empty());
        CHECK(fleet.card_empty(0, nullptr));
    }

    static void exercise() {
        const std::string original = "models:\n  primary:\n    model: /m/primary.rad\n  secondary:\n    model: /m/secondary.rad\n";
        FleetConfig config;
        REQUIRE_EQ(parse(original, "guard.yaml", &config), RAD_OK);
        const std::string path = radtest::tmp_path("fleet-guard.yaml");
        std::ofstream(path).close();   /* the file a reload reads: empty until a step writes it */
        REQUIRE(std::filesystem::exists(path));
        config.path = path;
        Fleet fleet(config);
        for (const auto& entry : config.models)
            fleet.front_.add(entry.name, entry.aliases, 1000, false);
        auto* model = fleet.find("secondary");
        REQUIRE(model != nullptr);
        model->engine = std::make_shared<Engine>(model->entry.cfg);
        model->claim = 8192; model->charge = 4096;
        model->resident = true;
        model->entry.park.ram = ParkSpec::Ram::Never;
        fleet.front_.set_parked("secondary", true);
        Engine* before = model->engine.get();
        RadStream stream = EngineMemoryTestAccess::init(*before);
        REQUIRE(stream != nullptr);
        void* gate = nullptr;
        REQUIRE_EQ(rad_stream_gate(stream, &gate), RAD_OK);
        /* Open the gate even if a later check fails: destructors must not see the injected fault. */
        struct Cleanup {
            void*& gate;
            ~Cleanup() { if (gate) rad_gate_open(gate); }
        } cleanup{gate};
        CHECK_EQ(before->prepare_unload(), RAD_E_STATE);
        CHECK(!fleet.unload(*model, 0, "test refused unload"));
        CHECK(!fleet.take_from(*model, {}, "test refused eviction"));
        auto unchanged = [&] {
            CHECK(fleet.find("secondary") == model);
            CHECK(model->engine.get() == before);
            CHECK_EQ(model->claim, 8192);
            CHECK_EQ(model->charge, 4096);
            CHECK(model->resident);
            CHECK_EQ(model->unloads, 0);
            CHECK(fleet.front_.activity("secondary").state == server::Front::State::Parked);
        };
        unchanged();
        auto write = [&](const std::string& yaml) { std::ofstream file(path); file << yaml; };
        write("models:\n  primary:\n    model: /m/primary.rad\n");
        CHECK(!fleet.reload().empty());
        unchanged();
        write(original + "    max-num-seqs: 2\n");
        const auto old_args = model->entry.args;
        CHECK(!fleet.reload().empty());
        CHECK(model->entry.args == old_args);
        unchanged();
        CHECK_OK(rad_gate_open(gate)); gate = nullptr;
        CHECK(fleet.unload(*model, 0, "test recovered unload"));
        CHECK(!model->engine);
        CHECK(!model->resident);
        CHECK_EQ(model->unloads, 1);
        CHECK(fleet.unload(*model, 0, "idempotent unload"));
        CHECK_EQ(model->unloads, 1);
        write("models:\n  primary:\n    model: /m/primary.rad\n");
        CHECK(fleet.reload().empty());
        CHECK(fleet.find("secondary") == nullptr);
    }
};
} // namespace
} // namespace rad::fleet
TEST(idle_history_tracks_vram_and_skips_sensors_during_suspend) {
    rad::fleet::FleetMemoryTestAccess::passive_card_status();
}
TEST(deferred_card_reclaim_rechecks_ownership_after_concurrent_operations) {
    rad::fleet::FleetMemoryTestAccess::deferred_reclaim();
}
TEST(refused_unload_preserves_fleet_ownership_and_reload_configuration) {
    rad::fleet::FleetMemoryTestAccess::exercise();
}
RAD_TEST_MAIN()
