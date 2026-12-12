/*
 * OMNI-ONLY — DO NOT UPSTREAM
 *
 * core/coproc_runtime.cpp — Radiance Omni Inline Co-Processor Runtime implementation.
 */
#include "coproc_runtime.h"
#include "../abi/rad_abi.h"

#include <algorithm>
#include <cctype>
#include <string>

namespace rad {

namespace {

static std::string trim_ascii(std::string_view s) {
    size_t a = 0;
    size_t b = s.size();
    while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return std::string(s.substr(a, b - a));
}

static bool is_known_tag(std::string_view t) {
    return t == "math" || t == "cas" || t == "text" || t == "sym";
}

}  /* namespace */

CoprocRuntime::~CoprocRuntime() {
    clear();
}

int CoprocRuntime::parse_tag_list(std::string_view csv, std::vector<std::string>* out,
                                  std::string* err) {
    if (!out) return RAD_E_INVAL;
    out->clear();
    if (csv.empty()) return RAD_OK;

    size_t pos = 0;
    while (pos <= csv.size()) {
        size_t comma = csv.find(',', pos);
        std::string_view part = (comma == std::string_view::npos)
            ? csv.substr(pos)
            : csv.substr(pos, comma - pos);
        std::string tok = trim_ascii(part);
        if (tok.empty()) {
            if (err) *err = "empty tag in coproc tag list";
            out->clear();
            return RAD_E_INVAL;
        }
        std::transform(tok.begin(), tok.end(), tok.begin(), [](unsigned char c) {
            return static_cast<char>(std::tolower(c));
        });
        if (!is_known_tag(tok)) {
            if (err) *err = "unknown coproc tag '" + tok + "' (supported: math, cas, text, sym)";
            out->clear();
            return RAD_E_INVAL;
        }
        if (std::find(out->begin(), out->end(), tok) == out->end()) {
            out->push_back(std::move(tok));
        }
        if (comma == std::string_view::npos) break;
        pos = comma + 1;
    }
    return RAD_OK;
}

bool CoprocRuntime::has_tag(std::string_view tag) const noexcept {
    return std::find(enabled_tags_.begin(), enabled_tags_.end(), tag) != enabled_tags_.end();
}

void CoprocRuntime::clear() {
    enabled_ = false;
    enabled_tags_.clear();
    sym_snapshot_gen_ = 0;
#ifdef RAD_OMNI_ONLY
    /* Synchronously stop and join all workers first so no background thread can touch
     * bus_, regs_, sym_coproc_, or the Scheduler wake callback during teardown even if
     * a parser still holds a shared_ptr to workers_. */
    if (workers_) workers_->stop();
    workers_.reset();
    sym_coproc_.reset();
    bus_.reset();
    regs_.reset();
#endif
}

int CoprocRuntime::init(const CoprocRuntimeConfig& cfg, std::function<void()> wake_fn,
                        std::string* err) {
    clear();
    if (!cfg.enabled) return RAD_OK;

#ifndef RAD_OMNI_ONLY
    (void)wake_fn;
    if (err) *err = "coproc requires RAD_OMNI_ONLY=ON";
    return RAD_E_UNSUPPORTED;
#else
    if (cfg.workers < 1 || cfg.workers > 16) {
        if (err) *err = "coproc-workers must be in [1, 16]";
        return RAD_E_INVAL;
    }

    std::vector<std::string> tags = cfg.tags;
    if (tags.empty()) {
        tags = {"math", "cas", "text"};
        if (!cfg.sym_root.empty()) tags.push_back("sym");
    } else {
        std::vector<std::string> dedup;
        for (const auto& raw : tags) {
            std::string t = trim_ascii(raw);
            std::transform(t.begin(), t.end(), t.begin(), [](unsigned char c) {
                return static_cast<char>(std::tolower(c));
            });
            if (!is_known_tag(t)) {
                if (err) *err = "unknown coproc tag '" + t + "'";
                return RAD_E_INVAL;
            }
            if (std::find(dedup.begin(), dedup.end(), t) == dedup.end()) {
                dedup.push_back(std::move(t));
            }
        }
        tags = std::move(dedup);
    }

    const bool want_sym = std::find(tags.begin(), tags.end(), "sym") != tags.end();
    if (want_sym && cfg.sym_root.empty()) {
        if (err) *err = "coproc tag 'sym' requires --coproc-sym-root PATH";
        return RAD_E_INVAL;
    }

    coproc::SchedulerConfig bus_cfg;
    bus_cfg.max_calls_per_turn = cfg.max_calls_per_turn > 0 ? cfg.max_calls_per_turn : 16;
    bus_cfg.max_injected_bytes_per_turn =
        cfg.max_injected_bytes_per_turn > 0 ? cfg.max_injected_bytes_per_turn : 16384;
    bus_ = std::make_unique<coproc::CoprocBus>(bus_cfg);
    regs_ = std::make_unique<coproc::RegisterStore>();

    coproc::TagPolicy default_policy;
    default_policy.enabled = true;
    default_policy.max_calls_per_turn = bus_cfg.max_calls_per_turn;
    default_policy.max_injected_bytes_per_turn = bus_cfg.max_injected_bytes_per_turn;

    for (const auto& t : tags) {
        if (t == "math") {
            coproc::MathConfig mc;
            mc.tag = "math";
            mc.allow_cas_alias = true;
            if (!bus_->register_coprocessor(std::make_shared<coproc::MathCoprocessor>(mc))) {
                clear();
                if (err) *err = "failed to register <math> coprocessor";
                return RAD_E_STATE;
            }
            bus_->set_tag_policy("math", default_policy);
        } else if (t == "cas") {
            coproc::MathConfig cc;
            cc.tag = "cas";
            cc.allow_cas_alias = true;
            if (!bus_->register_coprocessor(std::make_shared<coproc::MathCoprocessor>(cc))) {
                clear();
                if (err) *err = "failed to register <cas> coprocessor";
                return RAD_E_STATE;
            }
            bus_->set_tag_policy("cas", default_policy);
        } else if (t == "text") {
            coproc::TextConfig tc;
            tc.tag = "text";
            if (!bus_->register_coprocessor(std::make_shared<coproc::TextCoprocessor>(tc))) {
                clear();
                if (err) *err = "failed to register <text> coprocessor";
                return RAD_E_STATE;
            }
            bus_->set_tag_policy("text", default_policy);
        } else if (t == "sym") {
            auto sym = std::make_shared<coproc::SymCoprocessor>(cfg.sym_root);
            if (!sym->reindex()) {
                clear();
                if (err) *err = "failed to index --coproc-sym-root: " + cfg.sym_root;
                return RAD_E_INVAL;
            }
            sym_snapshot_gen_ = sym->snapshot_gen();
            sym_coproc_ = sym;
            if (!bus_->register_coprocessor(sym)) {
                clear();
                if (err) *err = "failed to register <sym> coprocessor";
                return RAD_E_STATE;
            }
            bus_->set_tag_policy("sym", default_policy);
        }
    }

    coproc::WorkerPoolOptions wopts;
    wopts.worker_count = static_cast<size_t>(cfg.workers);
    wopts.max_queue = 64;
    wopts.on_complete = std::move(wake_fn);
    workers_ = std::make_shared<coproc::WorkerPool>(std::move(wopts));

    enabled_tags_ = std::move(tags);
    enabled_ = true;
    return RAD_OK;
#endif
}

#ifdef RAD_OMNI_ONLY
std::unique_ptr<coproc::StreamParser> CoprocRuntime::make_parser(
    uint64_t req_id,
    const std::string& tenant,
    bool starts_in_think,
    const std::vector<std::string>& req_tags_override) const {
    if (!enabled_ || !bus_ || !regs_ || !workers_) return nullptr;

    std::vector<std::string> active;
    if (req_tags_override.empty()) {
        active = enabled_tags_;
    } else {
        for (const auto& t : req_tags_override) {
            if (has_tag(t) && std::find(active.begin(), active.end(), t) == active.end()) {
                active.push_back(t);
            }
        }
    }
    if (active.empty()) return nullptr;

    coproc::ParserConfig pcfg;
    pcfg.max_tag_body_bytes = 4096;
    pcfg.max_output_bytes = 8192;
    pcfg.enabled_tags = std::move(active);

    auto parser = std::make_unique<coproc::StreamParser>(*bus_, *regs_, workers_, std::move(pcfg));
    const std::string eff_tenant = tenant.empty() ? std::string("default") : tenant;
    parser->set_stream("req_" + std::to_string(req_id), eff_tenant);
    if (sym_snapshot_gen_ > 0) parser->set_snapshot_gen(sym_snapshot_gen_);
    if (starts_in_think) parser->set_initial_think(true);
    return parser;
}

void CoprocRuntime::close_stream(uint64_t req_id, const std::string& tenant) const {
    if (!enabled_ || !bus_) return;
    const std::string eff_tenant = tenant.empty() ? std::string("default") : tenant;
    (void)bus_->close_stream("req_" + std::to_string(req_id), eff_tenant);
}

std::string CoprocRuntime::format_injection_record(const coproc::CallOutcome& outcome) {
    /* CallOutcome::payload is already the canonical engine record when error == Ok;
     * on typed error, emit a compact canonical error record so the model can recover. */
    if (outcome.error == coproc::ErrorCode::Ok && !outcome.payload.empty()) {
        return "\n" + outcome.payload + "\n";
    }
    return std::string("\n[COPROC_ERR:") + std::string(coproc::to_string(outcome.error)) + "]\n";
}
#endif

}  /* namespace rad */
