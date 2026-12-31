#include "rad_test.h"
#include "engine_priv.h"
#include "format/hats.h"
#include "format/omni.h"
#include <future>
#include <chrono>
#include <cstring>
#include <filesystem>
namespace rad {
struct EngineQuietTestAccess {
    static int init(Engine& e) { auto r=std::make_unique<Engine::Rank>(); CtxDesc d;d.program=&r->program;RAD_TRY(r->ctx.init(d));e.ranks_.push_back(std::move(r));return RAD_OK; }
    static bool quiet_pending(Engine& e) { return e.quiet_pending_.load(); }
    static const void* callback(Engine& e) { std::lock_guard<std::mutex> lock(e.quiet_mu_); return e.quiet_fn_; }
    static void service_quiet(Engine& e) { e.quiet_service(); }
    static void stop_quiet(Engine& e) { e.stopping_.store(true);e.quiet_cv_.notify_all(); }
    /* --control-vector-slots over a model of 4 layers, 8 wide. */
    static int slots_bringup(Engine& e, const std::string& file,
                             const ControlVector* preloaded = nullptr,
                             const OmniSectionInfo* primary_sec = nullptr) {
        e.meta_.arch_id = "qwen4exp";
        e.meta_.n_layers = 4;
        e.meta_.n_embd = 8;
        return e.cvec_slots_bringup(file, "nowhere", preloaded, primary_sec);
    }
    static const OmniSectionInfo* lookup_hats_profile(const Engine& e,
                                                      const std::string& name,
                                                      std::string* err) {
        return e.lookup_omni_hats_profile(name, err);
    }
    static int promote_omni_slots(Engine& e, const OmniSectionInfo* def_sec,
                                  const ControlVector& primary) {
        e.meta_.arch_id = "qwen4exp";
        e.meta_.n_layers = 4;
        e.meta_.n_embd = 8;
        return e.promote_omni_cvec_slots(def_sec, primary);
    }
    static int open_omni(Engine& e, const std::string& path, std::string* err) {
        auto of = std::make_unique<OmniFile>();
        RAD_TRY(of->open(path, /*verify_all_sections=*/false, err));
        e.omni_ = std::move(of);
        e.cfg_.model = path;
        return RAD_OK;
    }
    static const OmniFile& omni(Engine& e) { return *e.omni_; }
    static Config& cfg(Engine& e) { return e.cfg_; }
    static CvecSlots& slots(Engine& e) { return *e.cvec_slots_; }
    static const ControlVector& table(Engine& e) { return e.cvec_; }
    /* The rank's copy of the table, as declare uploads it. */
    static const float* upload_table(Engine& e) {
        e.cvec_views_.assign(1, control_vector_view(e.cvec_, nullptr));
        e.cvec_views_[0].dir = control_vector_upload(e.cvec_, 0);
        return e.cvec_views_[0].dir;
    }
    static CvecSlots::CondExtWriter writer(Engine& e) { return e.cvec_cond_ext_writer(); }
    static void serving(Engine& e, bool on) { e.serving_.store(on); }
    static void parked(Engine& e, bool on) { e.parked_.store(on); }
    static void parking(Engine& e, bool on) { e.hold_req_.store(on); }
};
}
using rad::Engine;
using Access=rad::EngineQuietTestAccess;
TEST(concurrent_quiet_callers_keep_their_own_callbacks) {
    Engine e(rad::Config{});
    REQUIRE_EQ(Access::init(e), RAD_OK);
    std::atomic<int> callbacks{0};
    std::promise<void> second_started;
    std::future<int> first, second;
    struct StopBeforeJoining {
        Engine& engine;
        ~StopBeforeJoining() { Access::stop_quiet(engine); }
    } cleanup{e};
    const auto wait_for = [](auto ready) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (!ready() && std::chrono::steady_clock::now() < deadline)
            std::this_thread::yield();
        return ready();
    };
    first = std::async(std::launch::async, [&] {
        return e.run_quiet([&] { callbacks.fetch_add(1); return 11; });
    });
    REQUIRE(wait_for([&] { return Access::quiet_pending(e); }));
    const void* first_callback = Access::callback(e);
    second = std::async(std::launch::async, [&] {
        second_started.set_value();
        return e.run_quiet([&] { callbacks.fetch_add(1); return 22; });
    });
    REQUIRE(second_started.get_future().wait_for(std::chrono::seconds(5)) == std::future_status::ready);
    /* Give the contender a scheduling interval: it must not replace the first callback while
     * that callback's caller waits on the condition variable. */
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    CHECK(Access::callback(e) == first_callback);

    Access::service_quiet(e);
    REQUIRE(wait_for([&] { return first.wait_for(std::chrono::seconds(0)) == std::future_status::ready; }));
    CHECK_EQ(first.get(), 11);
    REQUIRE(wait_for([&] { return Access::quiet_pending(e); }));
    Access::service_quiet(e);
    REQUIRE(wait_for([&] { return second.wait_for(std::chrono::seconds(0)) == std::future_status::ready; }));
    CHECK_EQ(second.get(), 22);
    CHECK_EQ(callbacks.load(), 2);
}
namespace {

rad::Config slot_config(const char* def) {
    rad::Config c;
    c.control_vector_slots = 2;
    c.control_vector = def;
    return c;
}

/* Directions of the basis vector `axis` at every layer above 0. */
rad::ControlVector basis(int axis) {
    rad::ControlVector cv;
    cv.n_embd = 8;
    cv.n_layers = 4;
    cv.first = 1;
    cv.last = 3;
    cv.dir.assign(32, 0.0f);
    for (int l = 1; l < 4; ++l) cv.dir[(size_t) (l * 8 + axis)] = 1.0f;
    cv.norms = { 0.0f, 1.0f, 1.0f, 1.0f };
    cv.scales = cv.norms;
    return cv;
}

}  // namespace

TEST(slots_start_empty_unless_the_default_is_to_start_on) {
    Engine on(slot_config("on"));
    CHECK_EQ(Access::slots_bringup(on, ""), (int) RAD_E_NOTFOUND);
    Engine off(slot_config("off"));
    REQUIRE_EQ(Access::slots_bringup(off, ""), (int) RAD_OK);
    CHECK_EQ(Access::slots(off).size(), 2);
    CHECK(!Access::slots(off).has(rad::kCvecDefaultSlot));
    CHECK(Access::table(off).dir.size() >= (size_t) 64);
    CHECK_EQ(Access::table(off).scales[0], 0.0f);
    CHECK_EQ(Access::table(off).scales[3], 1.0f);
}

TEST(a_slot_write_reaches_the_card_only_from_a_serving_engine) {
    Engine e(slot_config("off"));
    REQUIRE_EQ(Access::init(e), RAD_OK);
    REQUIRE_EQ(Access::slots_bringup(e, ""), (int) RAD_OK);
    const float* card = Access::upload_table(e);
    REQUIRE(card != nullptr);
    rad::CvecSlots& slots = Access::slots(e);
    const std::vector<float> empty(64, 0.0f);
    const auto dir_eq = [&](const std::vector<float>& want) {
        const auto& d = Access::table(e).dir;
        return d.size() >= want.size() && std::equal(want.begin(), want.end(), d.begin());
    };
    const auto untouched = [&] {
        return std::memcmp(card, empty.data(), 64 * sizeof(float)) == 0 &&
               dir_eq(empty) && !slots.has("a");
    };
    std::string why;
    /* Not serving yet, parked, resting for a park, stopping: refused, nothing written, no slot
     * taken. None of these waits for a step boundary. */
    CHECK_EQ(slots.install_cond_ext("a", basis(0), Access::writer(e), &why), (int) RAD_E_STATE);
    CHECK(untouched());
    Access::serving(e, true);
    Access::parked(e, true);
    CHECK_EQ(slots.install_cond_ext("a", basis(0), Access::writer(e), &why), (int) RAD_E_STATE);
    CHECK(why.find("parked") != std::string::npos);
    CHECK(untouched());
    Access::parked(e, false);
    Access::parking(e, true);
    CHECK_EQ(slots.install_cond_ext("a", basis(0), Access::writer(e), &why), (int) RAD_E_STATE);
    CHECK(untouched());
    Access::parking(e, false);

    /* A serving engine: the copy runs at the step loop's quiet point, into the slot's block. */
    const auto install = [&](const char* name, int axis) {
        return std::async(std::launch::async, [&, name, axis] {
            std::string err;
            return slots.install_cond_ext(name, basis(axis), Access::writer(e), &err);
        });
    };
    const auto pending = [&] {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (!Access::quiet_pending(e) && std::chrono::steady_clock::now() < deadline)
            std::this_thread::yield();
        return Access::quiet_pending(e);
    };
    for (const auto& [name, axis] : { std::pair<const char*, int>{ "a", 2 }, { "b", 5 } }) {
        auto done = install(name, axis);
        const bool waiting = pending();
        if (waiting) Access::service_quiet(e);
        else Access::stop_quiet(e);
        REQUIRE(waiting);
        CHECK_EQ(done.get(), (int) RAD_OK);
    }
    std::vector<float> want(64, 0.0f);
    for (int l = 1; l < 4; ++l) {
        want[(size_t) (l * 8 + 2)] = 1.0f;
        want[(size_t) (32 + l * 8 + 5)] = 1.0f;
    }
    CHECK_EQ(std::memcmp(card, want.data(), 64 * sizeof(float)), 0);
    CHECK(dir_eq(want));

    /* A stop while the write waits for its step boundary: nothing is written, and the slot keeps
     * what it held. */
    const std::string before = slots.json();
    auto done = install("a", 7);
    const bool waiting = pending();
    Access::stop_quiet(e);
    REQUIRE(waiting);
    CHECK_EQ(done.get(), (int) RAD_E_STATE);
    CHECK_EQ(std::memcmp(card, want.data(), 64 * sizeof(float)), 0);
    CHECK(dir_eq(want));
    CHECK_EQ(slots.json(), before);
    /* And one already stopping is refused at once. */
    CHECK_EQ(slots.install_cond_ext("b", basis(1), Access::writer(e), &why), (int) RAD_E_STATE);
    CHECK_EQ(slots.json(), before);
}

TEST(the_default_slot_is_not_deleted_while_the_default_is_on) {
    Engine e(slot_config("off"));
    REQUIRE_EQ(Access::slots_bringup(e, ""), (int) RAD_OK);
    std::string why;
    REQUIRE_EQ(Access::slots(e).seed(rad::kCvecDefaultSlot, basis(0), &why), (int) RAD_OK);
    e.set_cvec_default(true);
    CHECK_EQ(e.cvec_remove(rad::kCvecDefaultSlot, &why), (int) RAD_E_STATE);
    CHECK(why.find("runtime default") != std::string::npos);
    CHECK(Access::slots(e).has(rad::kCvecDefaultSlot));
    CHECK(e.cvec_default_on());
    e.set_cvec_default(false);
    CHECK_EQ(e.cvec_remove(rad::kCvecDefaultSlot, &why), (int) RAD_OK);
}

TEST(omni_auto_slot_promotion_registers_secondary_non_cast_and_skips_default_and_cast) {
    namespace fs = std::filesystem;
    const std::string dir =
        (fs::temp_directory_path() / "rad_test_omni_auto_slots").string();
    fs::remove_all(dir);
    fs::create_directories(dir);
    struct CleanDir {
        std::string d;
        ~CleanDir() { std::error_code ec; fs::remove_all(d, ec); }
    } clean{dir};

    constexpr int64_t D = 8;
    constexpr int n_layers = 4;
    auto write_cast = [&](const std::string& path, uint32_t ver) {
        rad::Json m = rad::Json::object();
        m["mode"] = "cast";
        m["scale"] = 1.0;
        m["model_hint"] = "qwen4exp";
        m["hc_streams"] = 1;
        m["per_stream"] = false;
        m["layer_range"] = rad::Json::array({ 1, 3 });
        rad::Json cj = rad::Json::object();
        cj["router_layer"] = 1;
        cj["n_routes"] = 2;
        cj["n_experts"] = 2;
        cj["route_names"] = rad::Json::array({ "r0", "r1" });
        cj["expert_names"] = rad::Json::array({ "e0", "e1" });
        cj["router_bias"] = rad::Json::array({ 0.0, 0.0 });
        cj["route_map"] = rad::Json::array({
            rad::Json::array({ 0, 0, 0 }), rad::Json::array({ 1, 1, 1 }) });
        m["cast"] = cj;
        std::vector<float> rmu((size_t)D, 0.0f);
        std::vector<float> rw((size_t)(2 * D), 0.0f);
        rw[0] = 1.0f; rw[(size_t)D + 1] = 1.0f;
        std::vector<std::vector<float>> dirs;
        std::vector<rad::HatsTensorWrite> ts;
        ts.push_back({ "router.mu", HATS_DTYPE_F32, { (uint64_t)D },
                       rmu.data(), rmu.size() * sizeof(float) });
        ts.push_back({ "router.w", HATS_DTYPE_F32, { 2u, (uint64_t)D },
                       rw.data(), rw.size() * sizeof(float) });
        for (int l = 1; l <= 3; ++l) {
            std::vector<float> d((size_t)(2 * D), 0.0f);
            d[0] = 1.0f; d[(size_t)D + 1] = 1.0f;
            dirs.push_back(std::move(d));
            ts.push_back({ "direction." + std::to_string(l), HATS_DTYPE_F32,
                           { 2u, (uint64_t)D }, dirs.back().data(),
                           dirs.back().size() * sizeof(float) });
        }
        std::string err;
        REQUIRE_EQ(rad::hats_write_file(path, m, ts, ver, "1.0.0", &err), RAD_OK);
    };
    auto write_proj = [&](const std::string& path, int axis, uint32_t ver) {
        rad::Json m = rad::Json::object();
        m["mode"] = "project";
        m["scale"] = 1.0;
        m["model_hint"] = "qwen4exp";
        m["hc_streams"] = 1;
        m["per_stream"] = false;
        m["condition_layer"] = -1;
        m["layer_range"] = rad::Json::array({ 1, 3 });
        std::vector<std::vector<float>> dirs;
        std::vector<rad::HatsTensorWrite> ts;
        for (int l = 1; l <= 3; ++l) {
            std::vector<float> d((size_t)D, 0.0f);
            d[(size_t)axis] = 1.0f;
            dirs.push_back(std::move(d));
            ts.push_back({ "direction." + std::to_string(l), HATS_DTYPE_F32,
                           { (uint64_t)D }, dirs.back().data(),
                           dirs.back().size() * sizeof(float) });
        }
        std::string err;
        REQUIRE_EQ(rad::hats_write_file(path, m, ts, ver, "1.0.0", &err), RAD_OK);
    };

    const std::string p_cast  = dir + "/auto.hats";
    const std::string p_cast2 = dir + "/cast2.hats";
    const std::string p_ref   = dir + "/refusal.hats";
    const std::string p_def   = dir + "/stale_default.hats";
    write_cast(p_cast, 1);
    write_cast(p_cast2, 2);
    write_proj(p_ref, 3, 1);
    write_proj(p_def, 4, 1);

    std::string err;
    rad::ControlVector primary_cv;
    REQUIRE_EQ(rad::control_vector_load(p_cast, "qwen4exp", D, n_layers, &primary_cv, &err), RAD_OK);

    /* 1. Leftover "default" + secondary CAST must NOT trigger auto-slot promotion. */
    const std::string omni_no_promo = dir + "/no_promo.omni";
    {
        rad::OmniPackOptions po;
        po.out_path = omni_no_promo;
        po.artifact_version = 1;
        po.hats.push_back({ "auto", p_cast, true });
        po.hats.push_back({ "default", p_def, false });
        po.hats.push_back({ "alt_cast", p_cast2, false });
        REQUIRE_EQ(rad::omni_pack(po, &err), RAD_OK);

        rad::Config cfg;
        cfg.control_vector = "on";
        cfg.control_vector_slots = 0;
        Engine e(cfg);
        REQUIRE_EQ(Access::open_omni(e, omni_no_promo, &err), RAD_OK);
        const int n_sec = Access::promote_omni_slots(
            e, Access::omni(e).default_hats_section(), primary_cv);
        CHECK_EQ(n_sec, 0);
        CHECK_EQ(Access::cfg(e).control_vector_slots, 0);
    }

    /* 2. Adding a valid non-CAST "auto_uncensored" section promotes slots to >=4, registers
     *    "auto_uncensored", and still ignores leftover "default" and secondary CAST sections. */
    REQUIRE_EQ(rad::omni_cvec_add(omni_no_promo, p_ref, "auto_uncensored", false, "", 0, &err), RAD_OK);
    {
        rad::Config cfg;
        cfg.control_vector = "on";
        cfg.control_vector_slots = 0;
        Engine e(cfg);
        REQUIRE_EQ(Access::open_omni(e, omni_no_promo, &err), RAD_OK);
        const int n_sec = Access::promote_omni_slots(
            e, Access::omni(e).default_hats_section(), primary_cv);
        CHECK_EQ(n_sec, 1);
        CHECK_EQ(Access::cfg(e).control_vector_slots, 4);
        REQUIRE_EQ(Access::slots_bringup(e, "", &primary_cv), RAD_OK);
        CHECK(Access::table(e).has_cast());
        CHECK(!Access::table(e).has_auto_refusal());
        CHECK(Access::slots(e).has("auto_uncensored"));
        CHECK(!Access::slots(e).has("default"));
        CHECK(!Access::slots(e).has("alt_cast"));
    }

    /* 3. omni_cvec_remove cleanly strips stale "default" & "alt_cast", preserving "auto" + "auto_uncensored". */
    REQUIRE_EQ(rad::omni_cvec_remove(omni_no_promo, "default", "", 0, &err), RAD_OK);
    REQUIRE_EQ(rad::omni_cvec_remove(omni_no_promo, "alt_cast", "", 0, &err), RAD_OK);
    {
        rad::OmniFile check;
        REQUIRE_EQ(check.open(omni_no_promo, /*verify_all_sections=*/true, &err), RAD_OK);
        CHECK_EQ(check.hats_sections().size(), (size_t)2);
        REQUIRE(check.default_hats_section() != nullptr);
        CHECK_EQ(check.default_hats_section()->name, std::string("auto"));
        CHECK(check.find_section(OMNI_SEC_HATS, "auto_uncensored") != nullptr);
        CHECK(check.find_section(OMNI_SEC_HATS, "default") == nullptr);
        CHECK(check.find_section(OMNI_SEC_HATS, "alt_cast") == nullptr);
    }

    /* 4. --hats-profile lookup & multi-profile slot promotion (auto, auto_uncensored, prose_en, prose_de). */
    const std::string p_pe = dir + "/prose_en.hats";
    const std::string p_pd = dir + "/prose_de.hats";
    write_proj(p_pe, 5, 1);
    write_proj(p_pd, 6, 1);
    const std::string omni_4p = dir + "/four_profiles.omni";
    {
        rad::OmniPackOptions po;
        po.out_path = omni_4p;
        po.artifact_version = 1;
        po.hats.push_back({ "auto", p_cast, true });
        po.hats.push_back({ "auto_uncensored", p_ref, false });
        po.hats.push_back({ "prose_en", p_pe, false });
        po.hats.push_back({ "prose_de", p_pd, false });
        REQUIRE_EQ(rad::omni_pack(po, &err), RAD_OK);

        /* Non-.omni engine refuses lookup with clear message. */
        {
            rad::Config cfg;
            Engine e_no_omni(cfg);
            std::string lerr;
            CHECK(Access::lookup_hats_profile(e_no_omni, "auto_uncensored", &lerr) == nullptr);
            CHECK(lerr.find(".omni") != std::string::npos);
        }

        rad::Config cfg;
        cfg.control_vector = "on";
        cfg.control_vector_slots = 0;
        cfg.hats_profile = "auto_uncensored";
        Engine e(cfg);
        REQUIRE_EQ(Access::open_omni(e, omni_4p, &err), RAD_OK);

        /* Existing profiles resolve cleanly (exact match). */
        for (const char* nm : { "auto", "auto_uncensored", "prose_en", "prose_de" }) {
            std::string lerr;
            const rad::OmniSectionInfo* sec = Access::lookup_hats_profile(e, nm, &lerr);
            REQUIRE(sec != nullptr);
            CHECK_EQ(sec->name, std::string(nm));
        }

        /* Hyphen/underscore-normalized lowercase fallback (e.g. auto-uncensored -> auto_uncensored). */
        struct NormCase { const char* query; const char* canonical; };
        for (const NormCase& tc : std::initializer_list<NormCase>{
                 { "auto-uncensored", "auto_uncensored" },
                 { "AUTO-UNCENSORED", "auto_uncensored" },
                 { "Auto_Uncensored", "auto_uncensored" },
                 { "prose-en",        "prose_en" },
                 { "PROSE-DE",        "prose_de" },
                 { "AUTO",            "auto" },
             }) {
            std::string lerr;
            const rad::OmniSectionInfo* sec = Access::lookup_hats_profile(e, tc.query, &lerr);
            REQUIRE(sec != nullptr);
            CHECK_EQ(sec->name, std::string(tc.canonical));
        }

        /* Exact match takes priority when sections differ only by hyphen vs underscore. */
        {
            const std::string omni_exact = dir + "/exact_vs_norm.omni";
            rad::OmniPackOptions pe;
            pe.out_path = omni_exact;
            pe.artifact_version = 1;
            pe.hats.push_back({ "auto_uncensored", p_ref, true });
            pe.hats.push_back({ "auto-uncensored", p_pe,  false });
            REQUIRE_EQ(rad::omni_pack(pe, &err), RAD_OK);
            Engine e_ex(cfg);
            REQUIRE_EQ(Access::open_omni(e_ex, omni_exact, &err), RAD_OK);
            std::string lerr;
            const rad::OmniSectionInfo* s_u = Access::lookup_hats_profile(e_ex, "auto_uncensored", &lerr);
            const rad::OmniSectionInfo* s_h = Access::lookup_hats_profile(e_ex, "auto-uncensored", &lerr);
            REQUIRE(s_u != nullptr);
            REQUIRE(s_h != nullptr);
            CHECK_EQ(s_u->name, std::string("auto_uncensored"));
            CHECK_EQ(s_h->name, std::string("auto-uncensored"));
        }

        /* Missing profile fails loudly and lists ALL available embedded profile names! */
        {
            std::string lerr;
            CHECK(Access::lookup_hats_profile(e, "nonexistent", &lerr) == nullptr);
            CHECK(lerr.find("nonexistent") != std::string::npos);
            CHECK(lerr.find("auto") != std::string::npos);
            CHECK(lerr.find("auto_uncensored") != std::string::npos);
            CHECK(lerr.find("prose_en") != std::string::npos);
            CHECK(lerr.find("prose_de") != std::string::npos);
        }

        /* CAST companion primary keeps CAST active + promotes all 3 non-CAST profiles as slots! */
        const int n_sec = Access::promote_omni_slots(
            e, Access::omni(e).default_hats_section(), primary_cv);
        CHECK_EQ(n_sec, 3);
        CHECK(Access::cfg(e).control_vector_slots >= 5);
        REQUIRE_EQ(Access::slots_bringup(e, "", &primary_cv, Access::omni(e).default_hats_section()), RAD_OK);
        CHECK(Access::table(e).has_cast());
        CHECK(Access::slots(e).has("auto_uncensored"));
        CHECK(Access::slots(e).has("prose_en"));
        CHECK(Access::slots(e).has("prose_de"));
    }

    /* 5. Non-CAST-only .omni with --hats-profile prose_de promotes prose_de as default + registers both prose_de & prose_en! */
    const std::string omni_nc = dir + "/non_cast_two.omni";
    {
        rad::OmniPackOptions po;
        po.out_path = omni_nc;
        po.artifact_version = 1;
        po.hats.push_back({ "prose_en", p_pe, true });
        po.hats.push_back({ "prose_de", p_pd, false });
        REQUIRE_EQ(rad::omni_pack(po, &err), RAD_OK);

        rad::ControlVector pd_cv;
        REQUIRE_EQ(rad::control_vector_load(p_pd, "qwen4exp", D, n_layers, &pd_cv, &err), RAD_OK);

        rad::Config cfg;
        cfg.control_vector = "on";
        cfg.control_vector_slots = 0;
        cfg.hats_profile = "prose_de";
        Engine e(cfg);
        REQUIRE_EQ(Access::open_omni(e, omni_nc, &err), RAD_OK);
        std::string lerr;
        const rad::OmniSectionInfo* sel = Access::lookup_hats_profile(e, "prose_de", &lerr);
        REQUIRE(sel != nullptr);
        const int n_sec = Access::promote_omni_slots(e, sel, pd_cv);
        CHECK_EQ(n_sec, 1);
        REQUIRE_EQ(Access::slots_bringup(e, "", &pd_cv, sel), RAD_OK);
        CHECK(Access::slots(e).has("default"));
        CHECK(Access::slots(e).has("prose_de"));
        CHECK(Access::slots(e).has("prose_en"));
    }
}

RAD_TEST_MAIN()
