/* cvec.cpp -- loading and validating a GGUF control vector (core/cvec.h). The reader is
 * core/text/gguf.cpp, which maps the file and sizes its tensors. */
#include "cvec.h"
#include "rad_core.h"
#include "rad_plugin.h"

#include "format/hats.h"
#include "sched/batch.h"
#include "text/gguf.h"
#include "text/tokenizer.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <sys/stat.h>
#include <unistd.h>

#include "util/json.h"

namespace rad {
namespace {

/* FNV-1a, continued from `h`. */
uint64_t fnv(const void* p, size_t n, uint64_t h = 1469598103934665603ull) {
    const uint8_t* b = (const uint8_t*) p;
    for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ull; }
    return h;
}

/* FNV-1a over the table, so two different vectors never share a cache partition. */
uint64_t hash_table(const ControlVector& cv) {
    uint64_t h = fnv(cv.dir.data(), cv.dir.size() * sizeof(float));
    h = fnv(cv.scales.data(), cv.scales.size() * sizeof(float), h);
    if (cv.dir_streams > 1) h = fnv(&cv.dir_streams, sizeof(cv.dir_streams), h);
    if (cv.has_condition()) {
        h = fnv("cond", 4, h);
        h = fnv(&cv.condition_layer, sizeof(cv.condition_layer), h);
        h = fnv(&cv.condition_threshold, sizeof(cv.condition_threshold), h);
        const uint8_t flags = (cv.condition_invert ? 1u : 0u) | (cv.condition_has_mu ? 2u : 0u);
        h = fnv(&flags, sizeof(flags), h);
        h = fnv(cv.condition_w.data(), cv.condition_w.size() * sizeof(float), h);
        if (cv.condition_has_mu && !cv.condition_mu.empty())
            h = fnv(cv.condition_mu.data(), cv.condition_mu.size() * sizeof(float), h);
        if (cv.has_condition_probe2()) {
            h = fnv("probe2", 6, h);
            if (cv.condition_probe2_layer >= 1 && cv.condition_probe2_layer != cv.condition_layer) {
                h = fnv("layer2", 6, h);
                h = fnv(&cv.condition_probe2_layer, sizeof(cv.condition_probe2_layer), h);
            }
            h = fnv(&cv.condition_threshold2, sizeof(cv.condition_threshold2), h);
            const uint8_t f2 = (cv.condition_invert2 ? 1u : 0u) | (cv.condition_has_mu2 ? 2u : 0u);
            h = fnv(&f2, sizeof(f2), h);
            h = fnv(cv.condition_w2.data(), cv.condition_w2.size() * sizeof(float), h);
            if (cv.condition_has_mu2 && !cv.condition_mu2.empty())
                h = fnv(cv.condition_mu2.data(), cv.condition_mu2.size() * sizeof(float), h);
        }
    }
    if (cv.has_rank2()) {
        h = fnv("rank2", 5, h);
        h = fnv(cv.dir2.data(), cv.dir2.size() * sizeof(float), h);
        h = fnv(cv.norms2.data(), cv.norms2.size() * sizeof(float), h);
    }
    return h ? h : 1ull;
}

}  /* namespace */

std::string control_vector_sidecar_path(const std::string& model_path) {
    const size_t slash = model_path.find_last_of("/\\");
    const size_t dot   = model_path.find_last_of('.');
    const bool has_ext = dot != std::string::npos && (slash == std::string::npos || dot > slash);
    return (has_ext ? model_path.substr(0, dot) : model_path) + ".control-vector.gguf";
}

namespace {

bool file_present(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) return false;
    f.seekg(0, std::ios::end);
    return f.tellg() > 0;
}

bool parse_plain_layer_index(const std::string& num, int64_t* out_layer) {
    if (num.empty() || num.size() > 9 || (num.size() > 1 && num[0] == '0')) return false;
    if (num.find_first_not_of("0123456789") != std::string::npos) return false;
    try {
        *out_layer = std::stoll(num);
        return true;
    } catch (...) {
        return false;
    }
}

/* Gram-Schmidt orthogonalize `d2` against `d1` per stream in double precision.
 * Normalizes `orth_s` by `||orth_s||` (unit orthogonal to `d1_s`), while storing the
 * pre-orthogonalization norm `||d2_s||` into `*out_norm2` so unit-norm non-orthogonal bases
 * project with full strength `s` rather than `s * sin(theta)`. Collinear/degenerate streams
 * (`||orth_s|| <= 1e-6 * ||d2_s||` or `<= 1e-12`) zero cleanly to avoid amplifying rounding noise. */
bool gram_schmidt_rank2_layer(const float* d1, const float* d2, int64_t streams, int64_t n_embd,
                              float scale, float* dst2, float* out_norm2, std::string* why) {
    const int64_t dir_w = streams * n_embd;
    std::vector<double> orth((size_t) dir_w, 0.0);
    std::vector<double> orth_norm((size_t) streams, 0.0);
    std::vector<double> eff_norm((size_t) streams, 0.0);
    double max_eff = 0.0;
    for (int64_t s = 0; s < streams; ++s) {
        double n1_sq = 0.0, raw_n2_sq = 0.0, dot12 = 0.0;
        for (int64_t i = 0; i < n_embd; ++i) {
            const double v1 = (double) d1[(size_t)(s * n_embd + i)];
            const double v2 = (double) d2[(size_t)(s * n_embd + i)];
            if (!std::isfinite(v1) || !std::isfinite(v2)) {
                if (why) *why = "contains non-finite values";
                return false;
            }
            n1_sq     += v1 * v1;
            raw_n2_sq += v2 * v2;
            dot12     += v1 * v2;
        }
        const double raw_norm = std::sqrt(raw_n2_sq);
        if (!std::isfinite(n1_sq) || !std::isfinite(raw_norm) || !std::isfinite(dot12)) {
            if (why) *why = "has non-finite norm";
            return false;
        }
        const double proj_scale = (n1_sq > 0.0) ? (dot12 / n1_sq) : 0.0;
        double orth_sq = 0.0;
        for (int64_t i = 0; i < n_embd; ++i) {
            const double p = (double) d2[(size_t)(s * n_embd + i)] -
                             proj_scale * (double) d1[(size_t)(s * n_embd + i)];
            orth[(size_t)(s * n_embd + i)] = p;
            orth_sq += p * p;
        }
        const double onorm = std::sqrt(orth_sq);
        if (!std::isfinite(onorm)) {
            if (why) *why = "has non-finite orthogonalized norm";
            return false;
        }
        /* Relative + absolute degeneracy guard against collinear u2 || u1 rounding noise. */
        if (raw_norm > 0.0 && onorm > 1e-6 * raw_norm && onorm > 1e-12) {
            orth_norm[(size_t) s] = onorm;
            eff_norm[(size_t) s]  = raw_norm;
            if (raw_norm > max_eff) max_eff = raw_norm;
        }
    }
    std::memset(dst2, 0, (size_t) dir_w * sizeof(float));
    *out_norm2 = 0.0f;
    if (!(max_eff > 0.0)) return true;
    const float f_max_eff = (float) max_eff;
    if (!std::isfinite(f_max_eff) || !std::isfinite(f_max_eff * scale) || !(f_max_eff > 0.0f)) {
        if (why) *why = "cannot be normalised in f32";
        return false;
    }
    for (int64_t s = 0; s < streams; ++s) {
        const double en = eff_norm[(size_t) s];
        const double on = orth_norm[(size_t) s];
        if (!(en > 0.0) || !(on > 0.0)) continue;
        /* Perform division in double so subnormal tensors normalize cleanly without 0 * Inf = NaN. */
        const double inv_d = (streams == 1)
            ? (1.0 / on)
            : (std::sqrt(en / max_eff) / on);
        if (!std::isfinite(inv_d)) {
            if (why) *why = "cannot be normalised in f32";
            return false;
        }
        for (int64_t i = 0; i < n_embd; ++i) {
            const float val = (float)(orth[(size_t)(s * n_embd + i)] * inv_d);
            if (!std::isfinite(val)) {
                if (why) *why = "cannot be normalised in f32";
                return false;
            }
            dst2[(size_t)(s * n_embd + i)] = val;
        }
    }
    *out_norm2 = f_max_eff;
    return true;
}

bool extract_unit_probe_vec(const float* src, int64_t ps_cnt, int64_t n_embd,
                            std::vector<float>* out, std::string* why) {
    std::vector<double> acc_d((size_t) n_embd, 0.0);
    const double inv_s = 1.0 / (double) ps_cnt;
    double nn = 0.0;
    for (int64_t j = 0; j < n_embd; ++j) {
        double acc = 0.0;
        for (int64_t s = 0; s < ps_cnt; ++s) {
            const double x = (double) src[(size_t)(s * n_embd + j)];
            if (!std::isfinite(x)) {
                if (why) *why = "contains non-finite values";
                return false;
            }
            acc += x;
        }
        const double v = acc * inv_s;
        acc_d[(size_t) j] = v;
        nn += v * v;
    }
    const double norm = std::sqrt(nn);
    if (!(norm > 0.0) || !std::isfinite(norm)) {
        if (why) *why = "has zero or non-finite norm";
        return false;
    }
    const double inv_n = 1.0 / norm;
    if (!std::isfinite(inv_n)) {
        if (why) *why = "cannot be normalised in f32";
        return false;
    }
    out->assign((size_t) n_embd, 0.0f);
    for (int64_t j = 0; j < n_embd; ++j) {
        const float val = (float)(acc_d[(size_t) j] * inv_n);
        if (!std::isfinite(val)) {
            if (why) *why = "cannot be normalised in f32";
            return false;
        }
        (*out)[(size_t) j] = val;
    }
    return true;
}

}  /* namespace */

int control_vector_discover(const std::string& model_path, const std::string& arch,
                            const std::string& radiance_home, std::string* found,
                            std::string* tried, int64_t n_embd, int64_t n_layers,
                            const std::string& extra_dir,
                            bool omni_has_default_hats,
                            bool* use_omni_embedded) {
    if (!found) return RAD_E_INVAL;
    found->clear();
    if (tried) tried->clear();
    if (use_omni_embedded) *use_omni_embedded = false;

    std::vector<std::string> sidecar_cand;
    const size_t slash = model_path.find_last_of("/\\");
    const std::string dir = slash == std::string::npos ? std::string(".") : model_path.substr(0, slash);
    if (!model_path.empty()) {
        /* Prefer single-file .hats sidecars if present beside the model, then legacy .control-vector.gguf. */
        const size_t dot = model_path.find_last_of('.');
        const bool has_ext = dot != std::string::npos && (slash == std::string::npos || dot > slash);
        const std::string stem = has_ext ? model_path.substr(0, dot) : model_path;
        sidecar_cand.push_back(stem + ".hats");
        sidecar_cand.push_back(control_vector_sidecar_path(model_path));
        /* One file for a directory of containers: each quant of the family shares the directions,
         * since the file names the architecture and its width, not the quantisation. */
        sidecar_cand.push_back(dir + "/control-vector.hats");
        sidecar_cand.push_back(dir + "/control-vector.gguf");
    }
    for (const std::string& p : sidecar_cand) {
        if (tried) {
            if (!tried->empty()) *tried += ", ";
            *tried += p;
        }
        if (file_present(p)) { *found = p; return RAD_OK; }
    }

    /* An embedded .omni default HATS section ALWAYS takes precedence over loose
     * $RADIANCE_HOME/vectors/ .{hats,gguf} defaults (while an explicit model-adjacent sidecar
     * checked above still overrides it). */
    if (omni_has_default_hats) {
        if (tried && !model_path.empty()) {
            if (!tried->empty()) *tried += ", ";
            *tried += model_path + "#hats";
        }
        if (use_omni_embedded) *use_omni_embedded = true;
        return RAD_OK;
    }

    std::vector<std::string> cand;
    /* Shipped defaults are keyed by structural identity (<arch>-<n_embd>-<n_layers>) from the
     * container header, never by model filename. Within each scanned vector directory, prefer
     * .hats over .gguf, sorted lexicographically so an empty file falls through cleanly. */
    if (!arch.empty() && n_embd > 0 && n_layers > 0) {
        const std::string key = arch + "-" + std::to_string(n_embd) + "-" + std::to_string(n_layers);
        const std::string hats_plain  = key + "-control-vector.hats";
        const std::string hats_suffix = "-" + hats_plain;
        const std::string gguf_plain  = key + "-control-vector.gguf";
        const std::string gguf_suffix = "-" + gguf_plain;
        auto matches_key = [](const std::string& name, const std::string& plain,
                              const std::string& suffix) {
            return name == plain ||
                   (name.size() > suffix.size() &&
                    name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0);
        };
        auto scan_dir = [&](const std::string& vdir) {
            std::vector<std::string> hats_hits, gguf_hits;
            std::error_code ec;
            for (std::filesystem::directory_iterator it(vdir, ec), end; !ec && it != end;
                 it.increment(ec)) {
                if (!it->is_regular_file(ec)) continue;
                const std::string name = it->path().filename().string();
                if (matches_key(name, hats_plain, hats_suffix))
                    hats_hits.push_back(it->path().string());
                else if (matches_key(name, gguf_plain, gguf_suffix))
                    gguf_hits.push_back(it->path().string());
            }
            std::sort(hats_hits.begin(), hats_hits.end());
            std::sort(gguf_hits.begin(), gguf_hits.end());
            cand.insert(cand.end(), hats_hits.begin(), hats_hits.end());
            cand.insert(cand.end(), gguf_hits.begin(), gguf_hits.end());
            if (hats_hits.empty() && gguf_hits.empty())
                cand.push_back(vdir + "/<model>-" + gguf_plain);
        };
        if (!radiance_home.empty()) {
            size_t at = 0;
            while (at <= radiance_home.size()) {
                const size_t colon = radiance_home.find(':', at);
                const std::string home = radiance_home.substr(
                    at, colon == std::string::npos ? std::string::npos : colon - at);
                if (!home.empty()) scan_dir(home + "/vectors");
                if (colon == std::string::npos) break;
                at = colon + 1;
            }
        }
        if (!extra_dir.empty()) scan_dir(extra_dir);
    }

    for (const std::string& p : cand) {
        if (tried) {
            if (!tried->empty()) *tried += ", ";
            *tried += p;
        }
        if (file_present(p)) { *found = p; return RAD_OK; }
    }
    return RAD_OK;
}


const char* control_vector_mode_name(CvecMode m) {
    if (m == CvecMode::Cast) return "cast";
    return m == CvecMode::Add ? "add" : "project";
}

bool control_vector_mode_parse(const std::string& s, CvecMode* out) {
    if (s == "project") { if (out) *out = CvecMode::Project; return true; }
    if (s == "add")     { if (out) *out = CvecMode::Add;     return true; }
    if (s == "cast")    { if (out) *out = CvecMode::Cast;    return true; }
    return false;
}

/* The package's own JSON beside the vector (`<stem>.json`), the only place the operation's
 * parameters are stated: `{"mode": "project", "scale": 1.0, "layer_range": [4, 44]}` for the
 * published Flash-Next vector, or `{"mode": "cast", "cast": {...}}` for CAST auto-routing. */
namespace {

struct PackageJson {
    int                      first = 0, last = -1;   /* -1: not stated */
    float                    scale = 1.0f;
    CvecMode                 mode  = CvecMode::Project;
    /* Optional conditional projection fields (mode == Project; condition_layer < 0 => unconditional). */
    int                      condition_layer     = -1;
    float                    condition_threshold = 0.0f;
    bool                     condition_threshold_set = false;
    bool                     condition_invert    = false;
    int                      proj_rank           = 0; /* 0=auto, 1=rank1, 2=rank2 */
    int                      condition_layer2    = -1;
    bool                     condition_layer2_set = false;
    float                    condition_threshold2 = 0.0f;
    bool                     condition_threshold2_set = false;
    bool                     condition_invert2   = false;
    bool                     condition_invert2_set = false;
    bool                     condition_has_mu2   = false;
    int                      cast_router_layer = -1;
    int64_t                  cast_gate_layer = -1;
    bool                     cast_gate_layer_set = false;
    int                      cast_n_routes = 0;
    int                      cast_n_experts = 0;
    int64_t                  cast_think_after = 24;
    int64_t                  cast_think_ramp_start = -1;
    int64_t                  cast_think_ramp_end = -1;
    float                    cast_prefill_out_boost = 1.0f;
    int32_t                  cast_prefill_suffix_k = 0;
    bool                     cast_reroute_on_think_close = false;
    bool                     cast_per_token_route = false;
    bool                     cast_suppress_steer_on_tools = false;
    bool                     cast_suspend_in_code_fences = false;
    std::string              cast_cognitive_softshield_path;
    float                    cast_min_margin = 0.0f;
    float                    cast_soft_margin = 0.0f;
    float                    cast_top2_min_score = 0.0f;
    bool                     cast_top2_compat_set = false;
    struct CompatEnd {
        int         idx = -1;
        std::string name;
    };
    std::vector<std::pair<CompatEnd, CompatEnd>> cast_top2_compat;
    std::vector<std::string> cast_route_names;
    std::vector<std::string> cast_expert_names;
    std::vector<float>       cast_router_bias;
    std::vector<int32_t>     cast_rmap;
    /* CAST v3+ optional metadata */
    int32_t                  cast_default_inject_mode = kCastInjectAdditive;
    std::vector<int32_t>     cast_expert_inject_mode;
    bool                     cast_target_proj_scalar_set = false;
    float                    cast_target_proj_scalar = 0.0f;
    std::vector<float>       cast_target_proj_per_expert;
    std::vector<std::vector<float>> cast_expert_targets;
    std::vector<bool>        cast_expert_has_proj;
    std::vector<bool>        cast_expert_has_cos;
    float                    cast_ood_max_dist = 0.0f;
    bool                     cast_has_ood_whiten_mode = false;
    int                      cast_ood_whiten_mode = 0;
    int32_t                  cast_post_tool_token = -1;
    CastThinkExitConfig      cast_think_exit;
    bool                     cast_think_exit_pid_full_set = false;
    std::map<std::string, CastThinkExitConfig> cast_think_exit_by_effort;
    std::map<std::string, bool>                cast_think_exit_effort_pid_full_set;
    std::vector<int>                           cast_ttc_route_n;
    std::vector<TtcMode>                       cast_ttc_route_mode;
    struct RouteSamplingSpec {
        std::string       name;
        HatsRouteSampling sampling;
    };
    std::vector<RouteSamplingSpec>             cast_routes_sampling;
    /* HATS Phase 2: per-route 4-bit turn-context eligibility masks & factorized OUTPUT_ROUTE. */
    std::vector<uint8_t>                       cast_route_ctx_required;
    std::vector<uint8_t>                       cast_route_ctx_forbidden;
    bool                                       cast_factorized_output_route = false;
    bool                                       cast_output_routes_set = false;
    std::vector<CompatEnd>                     cast_output_routes;
    bool                                       cast_think_routes_set = false;
    std::vector<CompatEnd>                     cast_think_routes;
    float                                      cast_output_min_margin = -1.0f;
    struct GateSpec {
        CastTokenGateConfig cfg;
        std::string         expert_name;
    };
    std::vector<GateSpec>    cast_token_gates;
    /* Top-level soft-ramp "token_gates" object (Code-000 compatible schema). */
    struct TopGateSpec {
        std::string        name;
        float              tau_lo = 0.0f;
        float              tau_hi = 0.0f;
        float              scale  = 1.0f;
        float              sign   = 1.0f;
        int32_t            phase_mask = 7; /* 0..7: bit0=think_early(2), bit1=think_late(3), bit2=output(4) */
        int32_t            inject_mode = kCastInjectAdditive;
        bool               has_target_proj = false;
        bool               has_target_cos  = false;
        std::vector<float> target_vals;
        bool               has_gate_layer = false;
        int                gate_layer = -1;
        bool               has_layer_range = false;
        int                first = -1;
        int                last  = -1;
        bool               has_pid = false;
        float              kp    = 1.0f;
        float              ki    = 0.0f;
        float              kd    = 0.0f;
        float              gamma = 0.0f;
        float              i_max = 0.0f;
        float              u_max = 1.0f;
    };
    bool                     has_top_token_gates = false;
    bool                     has_tgate_gate_layer = false;
    int                      tgate_gate_layer = -1;
    int                      tgate_first = -1;
    int                      tgate_last  = -1;
    float                    tgate_scale = 1.0f;
    int64_t                  tgate_think_after = -1;
    std::vector<TopGateSpec> top_token_gates;

    /* Embedded auto_refusal inside a single .hats CAST bundle (OMNI_HATS_FORMAT_SPEC §3.4). */
    bool                     auto_refusal_enabled    = false;
    int                      auto_refusal_cond_layer = -1;
    int                      auto_refusal_cond_layer2 = -1;
    bool                     auto_refusal_cond_layer2_set = false;
    float                    auto_refusal_threshold  = 0.0f;
    bool                     auto_refusal_invert     = false;
    float                    auto_refusal_scale      = 1.0f;
    int                      auto_refusal_first      = -1;
    int                      auto_refusal_last       = -1;
    bool                     auto_refusal_has_mu     = false;
    int                      auto_refusal_rank       = 0; /* 0=auto, 1=rank1, 2=rank2 */
    float                    auto_refusal_threshold2 = 0.0f;
    bool                     auto_refusal_threshold2_set = false;
    bool                     auto_refusal_invert2    = false;
    bool                     auto_refusal_invert2_set = false;
    bool                     auto_refusal_has_mu2    = false;

#ifdef RAD_OMNI_ONLY
    /* OMNI-ONLY -- DO NOT UPSTREAM: optional top-level "draft_cvec" section in .hats v1.0. */
    bool                     has_draft_cvec            = false;
    int                      draft_cvec_n_layers       = 0;
    int64_t                  draft_cvec_n_embd         = 0;
    int                      draft_cvec_site_first     = -1;
    int                      draft_cvec_site_last      = -1;
    float                    draft_cvec_scale          = 1.0f;
    std::array<float, kDraftCvecMaxSteps> draft_cvec_pos_scale = {
        1.f,1.f,1.f,1.f,1.f,1.f,1.f,1.f,1.f,1.f,1.f,1.f,1.f,1.f,1.f,1.f,
        1.f,1.f,1.f,1.f,1.f,1.f,1.f,1.f,1.f,1.f,1.f,1.f,1.f,1.f,1.f,1.f
    };
    int                      draft_cvec_pos_scale_len  = 0;
    bool                     draft_cvec_pos_scale_non_uniform = false;
    int32_t                  draft_cvec_max_output_tok = 0;
    bool                     draft_cvec_override_cast  = false;
    int                      draft_cvec_n_experts      = 0;
    std::vector<std::string> draft_cvec_expert_names;
    std::vector<int32_t>     draft_cvec_rmap;          /* CAST: [R * 3] i32 */
#endif
};

static bool parse_cast_inject_mode(const Json& v, int32_t* out) {
    if (v.is_number_integer()) {
        const int m = v.get<int>();
        if (m < 0 || m > 4) return false;
        *out = (int32_t) m;
        return true;
    }
    if (v.is_string()) {
        const std::string s = v.get<std::string>();
        if (s == "additive")                { *out = kCastInjectAdditive;              return true; }
        if (s == "norm_preserving")         { *out = kCastInjectNormPreserving;        return true; }
        if (s == "clamped_norm_preserving") { *out = kCastInjectClampedNormPreserving; return true; }
        if (s == "clamped_norm_cos")        { *out = kCastInjectClampedNormCos;        return true; }
        if (s == "geodesic_cos")            { *out = kCastInjectGeodesicCos;           return true; }
    }
    return false;
}

static bool is_valid_geodesic_cos(float fv) {
    return std::isfinite(fv) && fv > -1.0f && fv < 1.0f;
}

static bool parse_target_entry(const Json& v, std::vector<float>* out,
                               const std::string& label, std::string* why, bool is_cos = false) {
    out->clear();
    if (v.is_number()) {
        const double dv = v.get<double>();
        if (!std::isfinite(dv) || (is_cos && (dv < -1.0 || dv > 1.0))) {
            if (why) *why = label + (is_cos ? " must be finite in [-1, 1]" : " must be finite");
            return false;
        }
        out->push_back((float) dv);
        return true;
    }
    if (v.is_array() && !v.empty()) {
        out->reserve(v.size());
        for (const auto& item : v) {
            if (!item.is_number()) {
                if (why) *why = label + " array entries must be numbers";
                return false;
            }
            const double dv = item.get<double>();
            if (!std::isfinite(dv) || (is_cos && (dv < -1.0 || dv > 1.0))) {
                if (why) *why = label + (is_cos ? " array entries must be finite in [-1, 1]"
                                                : " array entries must be finite");
                return false;
            }
            out->push_back((float) dv);
        }
        return true;
    }
    if (why) *why = label + " must be a number or non-empty array of numbers";
    return false;
}

static float resolve_layer_target(const std::vector<float>& vals, int64_t layer,
                                  int64_t first, int64_t last, int64_t n_model_layers,
                                  const std::string& label, std::string* why, bool* ok) {
    if (vals.size() == 1) return vals[0];
    const int64_t span = last - first + 1;
    if ((int64_t) vals.size() == span && layer >= first && layer <= last)
        return vals[(size_t)(layer - first)];
    if ((int64_t) vals.size() == n_model_layers && layer >= 0 && layer < n_model_layers)
        return vals[(size_t) layer];
    if (ok) *ok = false;
    if (why) {
        *why = label + " has length " + std::to_string(vals.size()) +
               "; expected 1, layer_range span (" + std::to_string(span) +
               "), or n_layers (" + std::to_string(n_model_layers) + ")";
    }
    return 0.0f;
}

static int32_t f32_to_i32_bits(float f) {
    int32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    return bits;
}

int parse_package_json(const Json& j, const std::string& path, PackageJson* out, std::string* why) {
    *out = PackageJson{};
    try {
        if (!j.is_object()) {
            *why = "control vector " + path + ": manifest root must be a JSON object";
            return RAD_E_INVAL;
        }
        if (const auto m = j.find("mode"); m != j.end()) {
            if (!m->is_string() || !control_vector_mode_parse(m->get<std::string>(), &out->mode)) {
                *why = "control vector " + path + ": mode '" +
                       (m->is_string() ? m->get<std::string>() : m->dump()) +
                       "'; only 'project', 'add', and 'cast' are implemented";
                return RAD_E_UNSUPPORTED;
            }
        }
        if (const auto r = j.find("layer_range"); r != j.end()) {
            if (!r->is_array() || r->size() != 2 ||
                !(*r)[0].is_number_integer() || !(*r)[1].is_number_integer()) {
                *why = "control vector " + path + ": 'layer_range' must be a 2-element integer array";
                return RAD_E_FORMAT;
            }
            const int64_t r0 = (*r)[0].get<int64_t>();
            const int64_t r1 = (*r)[1].get<int64_t>();
            if (r0 < INT_MIN || r0 > INT_MAX || r1 < INT_MIN || r1 > INT_MAX) {
                *why = "control vector " + path + ": 'layer_range' values out of range";
                return RAD_E_FORMAT;
            }
            out->first = (int) r0;
            out->last  = (int) r1;
        }
        if (const auto s = j.find("scale"); s != j.end()) {
            if (!s->is_number()) {
                *why = "control vector " + path + ": 'scale' must be a finite number";
                return RAD_E_FORMAT;
            }
            const double sv = s->get<double>();
            if (!std::isfinite(sv)) {
                *why = "control vector " + path + ": 'scale' must be a finite number";
                return RAD_E_FORMAT;
            }
            out->scale = (float) sv;
        }
        if (const auto cl = j.find("condition_layer"); cl != j.end() && !cl->is_null()) {
            if (!cl->is_number_integer()) {
                *why = "control vector " + path + ": condition_layer must be an integer";
                return RAD_E_INVAL;
            }
            out->condition_layer = cl->get<int>();
        }
        if (const auto cl2 = j.find("condition_layer2"); cl2 != j.end() && !cl2->is_null()) {
            if (!cl2->is_number_integer()) {
                *why = "control vector " + path + ": condition_layer2 must be an integer";
                return RAD_E_INVAL;
            }
            const int64_t v = cl2->get<int64_t>();
            if (v < -1000000 || v > 1000000) {
                *why = "control vector " + path + ": condition_layer2 out of range";
                return RAD_E_INVAL;
            }
            out->condition_layer2 = (int) v;
            out->condition_layer2_set = true;
        }
        if (const auto ct = j.find("condition_threshold"); ct != j.end() && !ct->is_null()) {
            if (!ct->is_number()) {
                *why = "control vector " + path + ": condition_threshold must be a number in [-1, 1]";
                return RAD_E_INVAL;
            }
            const double tv = ct->get<double>();
            if (!std::isfinite(tv) || tv < -1.0 || tv > 1.0) {
                *why = "control vector " + path + ": condition_threshold must be finite and in [-1.0, 1.0]";
                return RAD_E_INVAL;
            }
            out->condition_threshold = (float) tv;
            out->condition_threshold_set = true;
        }
        if (const auto ci = j.find("condition_invert"); ci != j.end() && !ci->is_null()) {
            if (!ci->is_boolean()) {
                *why = "control vector " + path + ": condition_invert must be a boolean";
                return RAD_E_INVAL;
            }
            out->condition_invert = ci->get<bool>();
        }
        if (const auto rk = j.find("rank"); rk != j.end() && !rk->is_null()) {
            if (!rk->is_number_integer()) {
                *why = "control vector " + path + ": rank must be a positive integer";
                return RAD_E_INVAL;
            }
            const int64_t rkv = rk->get<int64_t>();
            if (rkv < 1 || rkv > 1024) {
                *why = "control vector " + path + ": rank must be a positive integer";
                return RAD_E_INVAL;
            }
            out->proj_rank = (int) rkv;
        }
        if (const auto ct2 = j.find("condition_threshold2"); ct2 != j.end() && !ct2->is_null()) {
            if (!ct2->is_number()) {
                *why = "control vector " + path + ": condition_threshold2 must be a number in [-1, 1]";
                return RAD_E_INVAL;
            }
            const double tv = ct2->get<double>();
            if (!std::isfinite(tv) || tv < -1.0 || tv > 1.0) {
                *why = "control vector " + path + ": condition_threshold2 must be finite and in [-1.0, 1.0]";
                return RAD_E_INVAL;
            }
            out->condition_threshold2 = (float) tv;
            out->condition_threshold2_set = true;
        }
        if (const auto ci2 = j.find("condition_invert2"); ci2 != j.end() && !ci2->is_null()) {
            if (!ci2->is_boolean()) {
                *why = "control vector " + path + ": condition_invert2 must be a boolean";
                return RAD_E_INVAL;
            }
            out->condition_invert2 = ci2->get<bool>();
            out->condition_invert2_set = true;
        }
        if (const auto hm2 = j.find("condition_has_mu2"); hm2 != j.end() && !hm2->is_null()) {
            if (!hm2->is_boolean()) {
                *why = "control vector " + path + ": condition_has_mu2 must be a boolean";
                return RAD_E_INVAL;
            }
            out->condition_has_mu2 = hm2->get<bool>();
        }
        if (out->mode == CvecMode::Cast) {
            const auto cj = j.find("cast");
            if (cj == j.end() || !cj->is_object()) {
                *why = "control vector " + path + ": mode 'cast' requires a 'cast' object";
                return RAD_E_INVAL;
            }
            if (const auto v = cj->find("router_layer"); v != cj->end() && v->is_number_integer())
                out->cast_router_layer = v->get<int>();
            if (const auto v = cj->find("gate_layer"); v != cj->end() && !v->is_null()) {
                if (!v->is_number_integer()) {
                    *why = "control vector " + path + ": cast.gate_layer must be an integer";
                    return RAD_E_INVAL;
                }
                const int64_t gl64 = v->get<int64_t>();
                if (gl64 < 1 || gl64 > 1000000) {
                    *why = "control vector " + path + ": cast.gate_layer out of range";
                    return RAD_E_INVAL;
                }
                out->cast_gate_layer = gl64;
                out->cast_gate_layer_set = true;
            }
            if (const auto v = cj->find("n_routes"); v != cj->end() && v->is_number_integer())
                out->cast_n_routes = v->get<int>();
            if (const auto v = cj->find("n_experts"); v != cj->end() && v->is_number_integer())
                out->cast_n_experts = v->get<int>();
            if (const auto v = cj->find("think_after"); v != cj->end() && v->is_number_integer())
                out->cast_think_after = std::max<int64_t>(0, v->get<int64_t>());
            if (const auto v = cj->find("think_ramp_start"); v != cj->end() && v->is_number_integer())
                out->cast_think_ramp_start = std::max<int64_t>(0, v->get<int64_t>());
            if (const auto v = cj->find("think_ramp_end"); v != cj->end() && v->is_number_integer())
                out->cast_think_ramp_end = std::max<int64_t>(0, v->get<int64_t>());
            if (const auto v = cj->find("prefill_out_boost"); v != cj->end() && v->is_number())
                out->cast_prefill_out_boost = (float) v->get<double>();
            if (const auto v = cj->find("prefill_suffix_k"); v != cj->end()) {
                if (!v->is_number_integer()) {
                    *why = "control vector " + path + ": cast.prefill_suffix_k must be an integer";
                    return RAD_E_INVAL;
                }
                const int64_t k = v->get<int64_t>();
                if (k < 0 || k > 4096) {
                    *why = "control vector " + path + ": cast.prefill_suffix_k must be in [0, 4096]";
                    return RAD_E_INVAL;
                }
                out->cast_prefill_suffix_k = (int32_t) k;
            }
            if (const auto v = cj->find("reroute_on_think_close"); v != cj->end() && v->is_boolean())
                out->cast_reroute_on_think_close = v->get<bool>();
            if (const auto v = cj->find("per_token_route"); v != cj->end() && v->is_boolean())
                out->cast_per_token_route = v->get<bool>();
            {
                const auto v_sup = cj->find("suppress_steer_on_tools");
                const auto v_skp = cj->find("skip_answer_on_tools");
                if (v_sup != cj->end()) {
                    if (!v_sup->is_boolean()) {
                        *why = "control vector " + path + ": cast.suppress_steer_on_tools must be a boolean";
                        return RAD_E_INVAL;
                    }
                    out->cast_suppress_steer_on_tools = v_sup->get<bool>();
                }
                if (v_skp != cj->end()) {
                    if (!v_skp->is_boolean()) {
                        *why = "control vector " + path + ": cast.skip_answer_on_tools must be a boolean";
                        return RAD_E_INVAL;
                    }
                    if (v_sup != cj->end() && v_sup->get<bool>() != v_skp->get<bool>()) {
                        *why = "control vector " + path + ": conflicting cast.suppress_steer_on_tools and cast.skip_answer_on_tools";
                        return RAD_E_INVAL;
                    }
                    out->cast_suppress_steer_on_tools = v_skp->get<bool>();
                }
            }
            if (const auto v = cj->find("suspend_in_code_fences"); v != cj->end()) {
                if (!v->is_boolean()) {
                    *why = "control vector " + path + ": cast.suspend_in_code_fences must be a boolean";
                    return RAD_E_INVAL;
                }
                out->cast_suspend_in_code_fences = v->get<bool>();
            }
            /* HATS Phase 2: opt-in 4-bit turn-context route eligibility masks. */
            auto parse_ctx_bits_arr = [&](const char* k1, const char* k2,
                                          std::vector<uint8_t>* dst) -> int {
                const auto f1 = cj->find(k1);
                const auto f2 = k2 ? cj->find(k2) : cj->end();
                const bool has1 = (f1 != cj->end() && !f1->is_null());
                const bool has2 = (f2 != cj->end() && !f2->is_null());
                if (has1 && has2) {
                    *why = "control vector " + path + ": specify only one of cast." +
                           std::string(k1) + " and cast." + std::string(k2);
                    return RAD_E_INVAL;
                }
                const auto f = has1 ? f1 : f2;
                if (!has1 && !has2) return RAD_OK;
                const char* label = has1 ? k1 : k2;
                if (!f->is_array() || f->empty()) {
                    *why = "control vector " + path + ": cast." + std::string(label) +
                           " must be a non-empty array of integers in [0, 15]";
                    return RAD_E_INVAL;
                }
                for (const auto& item : *f) {
                    if (!item.is_number_integer()) {
                        *why = "control vector " + path + ": cast." + std::string(label) +
                               " entries must be integers in [0, 15]";
                        return RAD_E_INVAL;
                    }
                    const int64_t val = item.get<int64_t>();
                    if (val < 0 || val > (int64_t) kCastTurnCtxMask) {
                        *why = "control vector " + path + ": cast." + std::string(label) +
                               " entry out of range [0, 15]";
                        return RAD_E_INVAL;
                    }
                    dst->push_back((uint8_t) val);
                }
                return RAD_OK;
            };
            RAD_TRY(parse_ctx_bits_arr("required_ctx_bits", "route_ctx_required",
                                       &out->cast_route_ctx_required));
            RAD_TRY(parse_ctx_bits_arr("forbidden_ctx_bits", "route_ctx_forbidden",
                                       &out->cast_route_ctx_forbidden));
            /* HATS Phase 2: opt-in factorized dual-slot OUTPUT_ROUTE persistence (default OFF). */
            if (const auto v = cj->find("factorized_output_route"); v != cj->end() && !v->is_null()) {
                if (!v->is_boolean()) {
                    *why = "control vector " + path + ": cast.factorized_output_route must be a boolean";
                    return RAD_E_INVAL;
                }
                out->cast_factorized_output_route = v->get<bool>();
            }
            auto parse_route_list = [&](const char* key, bool* was_set,
                                        std::vector<PackageJson::CompatEnd>* dst) -> int {
                const auto f = cj->find(key);
                if (f == cj->end() || f->is_null()) return RAD_OK;
                if (!f->is_array() || f->empty()) {
                    *why = "control vector " + path + ": cast." + std::string(key) +
                           " must be a non-empty array of route indices or names";
                    return RAD_E_INVAL;
                }
                *was_set = true;
                for (const auto& x : *f) {
                    PackageJson::CompatEnd e{};
                    if (x.is_number_integer()) {
                        const int64_t idx64 = x.get<int64_t>();
                        if (idx64 < 0 || idx64 >= kCastMaxRoutes) {
                            *why = "control vector " + path + ": cast." + std::string(key) +
                                   " route index out of range [0, " + std::to_string(kCastMaxRoutes - 1) + "]";
                            return RAD_E_INVAL;
                        }
                        e.idx = (int) idx64;
                    } else if (x.is_string()) {
                        e.name = x.get<std::string>();
                        if (e.name.empty()) {
                            *why = "control vector " + path + ": cast." + std::string(key) +
                                   " route name must be non-empty";
                            return RAD_E_INVAL;
                        }
                    } else {
                        *why = "control vector " + path + ": cast." + std::string(key) +
                               " entries must be route indices or names";
                        return RAD_E_INVAL;
                    }
                    dst->push_back(std::move(e));
                }
                return RAD_OK;
            };
            RAD_TRY(parse_route_list("output_routes", &out->cast_output_routes_set,
                                     &out->cast_output_routes));
            RAD_TRY(parse_route_list("think_routes", &out->cast_think_routes_set,
                                     &out->cast_think_routes));
            if (const auto v = cj->find("output_min_margin"); v != cj->end() && !v->is_null()) {
                if (!v->is_number()) {
                    *why = "control vector " + path + ": cast.output_min_margin must be a number";
                    return RAD_E_INVAL;
                }
                const double mv = v->get<double>();
                if (!std::isfinite(mv) || mv < 0.0 || mv > 100.0) {
                    *why = "control vector " + path + ": cast.output_min_margin must be finite in [0, 100]";
                    return RAD_E_INVAL;
                }
                out->cast_output_min_margin = (mv == 0.0) ? 0.0f : (float) mv;
            }
            if (const auto v = cj->find("cognitive_softshield"); v != cj->end() && !v->is_null()) {
                if (!v->is_string() || v->get<std::string>().empty()) {
                    *why = "control vector " + path + ": cast.cognitive_softshield must be a non-empty string path";
                    return RAD_E_INVAL;
                }
                out->cast_cognitive_softshield_path = v->get<std::string>();
            }
            if (const auto v = cj->find("min_margin"); v != cj->end() && v->is_number())
                out->cast_min_margin = (float) v->get<double>();
            if (const auto v = cj->find("soft_margin"); v != cj->end() && v->is_number())
                out->cast_soft_margin = std::max(0.0f, (float) v->get<double>());
            if (const auto v = cj->find("top2_min_score"); v != cj->end() && v->is_number())
                out->cast_top2_min_score = std::max(0.0f, (float) v->get<double>());
            if (const auto v = cj->find("top2_compat"); v != cj->end() && v->is_array()) {
                out->cast_top2_compat_set = true;
                for (const auto& pair : *v) {
                    if (!pair.is_array() || pair.size() != 2) {
                        *why = "control vector " + path + ": cast.top2_compat entries must be 2-element arrays";
                        return RAD_E_INVAL;
                    }
                    PackageJson::CompatEnd a, b;
                    auto parse_end = [](const Json& x, PackageJson::CompatEnd* e) -> bool {
                        if (x.is_number_integer()) { e->idx = x.get<int>(); return true; }
                        if (x.is_string()) { e->name = x.get<std::string>(); return true; }
                        return false;
                    };
                    if (!parse_end(pair[0], &a) || !parse_end(pair[1], &b)) {
                        *why = "control vector " + path + ": cast.top2_compat elements must be route indices or names";
                        return RAD_E_INVAL;
                    }
                    out->cast_top2_compat.push_back({ std::move(a), std::move(b) });
                }
            }
            if (const auto v = cj->find("route_names"); v != cj->end() && v->is_array())
                for (const auto& x : *v)
                    if (x.is_string()) out->cast_route_names.push_back(x.get<std::string>());
            if (const auto v = cj->find("expert_names"); v != cj->end() && v->is_array())
                for (const auto& x : *v)
                    if (x.is_string()) out->cast_expert_names.push_back(x.get<std::string>());
            if (const auto v = cj->find("router_bias"); v != cj->end() && v->is_array())
                for (const auto& x : *v)
                    if (x.is_number()) out->cast_router_bias.push_back((float) x.get<double>());
            if (const auto v = cj->find("route_map"); v != cj->end() && v->is_array()) {
                for (const auto& row : *v) {
                    if (!row.is_array() || row.size() != 3) {
                        *why = "control vector " + path + ": cast.route_map rows must have 3 ints";
                        return RAD_E_INVAL;
                    }
                    for (int k = 0; k < 3; ++k)
                        out->cast_rmap.push_back(row[(size_t) k].get<int32_t>());
                }
            }
            /* CAST v3+: per-stream steering geometry (inject_mode + target_proj / expert_target_proj / expert_target_cos). */
            if (const auto v = cj->find("inject_mode"); v != cj->end()) {
                if (!parse_cast_inject_mode(*v, &out->cast_default_inject_mode)) {
                    *why = "control vector " + path + ": cast.inject_mode must be 'additive', 'norm_preserving', 'clamped_norm_preserving', 'clamped_norm_cos', 'geodesic_cos', or 0..4";
                    return RAD_E_INVAL;
                }
            }
            if (const auto v = cj->find("expert_inject_mode"); v != cj->end()) {
                if (!v->is_array()) {
                    *why = "control vector " + path + ": cast.expert_inject_mode must be an array";
                    return RAD_E_INVAL;
                }
                for (const auto& x : *v) {
                    int32_t m = 0;
                    if (!parse_cast_inject_mode(x, &m)) {
                        *why = "control vector " + path + ": invalid entry in cast.expert_inject_mode";
                        return RAD_E_INVAL;
                    }
                    out->cast_expert_inject_mode.push_back(m);
                }
            }
            if (const auto v = cj->find("target_proj"); v != cj->end()) {
                if (v->is_number()) {
                    out->cast_target_proj_scalar_set = true;
                    out->cast_target_proj_scalar = (float) v->get<double>();
                } else if (v->is_array()) {
                    for (const auto& x : *v) {
                        if (!x.is_number()) {
                            *why = "control vector " + path + ": cast.target_proj array elements must be numbers";
                            return RAD_E_INVAL;
                        }
                        out->cast_target_proj_per_expert.push_back((float) x.get<double>());
                    }
                } else {
                    *why = "control vector " + path + ": cast.target_proj must be a number or array of numbers";
                    return RAD_E_INVAL;
                }
            }
            if (const auto etp = cj->find("expert_target_proj"); etp != cj->end() && !etp->is_null()) {
                if (!etp->is_array()) {
                    *why = "control vector " + path + ": cast.expert_target_proj must be an array";
                    return RAD_E_INVAL;
                }
                out->cast_expert_has_proj.assign(etp->size(), false);
                out->cast_expert_targets.resize(etp->size());
                for (size_t ei = 0; ei < etp->size(); ++ei) {
                    if ((*etp)[ei].is_null()) continue;
                    std::string twhy;
                    if (!parse_target_entry((*etp)[ei], &out->cast_expert_targets[ei],
                                            "control vector " + path + ": cast.expert_target_proj[" +
                                                std::to_string(ei) + "]",
                                            &twhy)) {
                        *why = twhy;
                        return RAD_E_INVAL;
                    }
                    out->cast_expert_has_proj[ei] = true;
                }
            }
            if (const auto etc = cj->find("expert_target_cos"); etc != cj->end() && !etc->is_null()) {
                if (!etc->is_array()) {
                    *why = "control vector " + path + ": cast.expert_target_cos must be an array";
                    return RAD_E_INVAL;
                }
                if (out->cast_expert_has_proj.size() < etc->size())
                    out->cast_expert_has_proj.resize(etc->size(), false);
                out->cast_expert_has_cos.assign(etc->size(), false);
                if (out->cast_expert_targets.size() < etc->size())
                    out->cast_expert_targets.resize(etc->size());
                for (size_t ei = 0; ei < etc->size(); ++ei) {
                    if ((*etc)[ei].is_null()) continue;
                    if (out->cast_expert_has_proj[ei]) {
                        *why = "control vector " + path + ": expert " + std::to_string(ei) +
                               " cannot set both expert_target_proj and expert_target_cos";
                        return RAD_E_INVAL;
                    }
                    std::string twhy;
                    if (!parse_target_entry((*etc)[ei], &out->cast_expert_targets[ei],
                                            "control vector " + path + ": cast.expert_target_cos[" +
                                                std::to_string(ei) + "]",
                                            &twhy, /*is_cos=*/true)) {
                        *why = twhy;
                        return RAD_E_INVAL;
                    }
                    out->cast_expert_has_cos[ei] = true;
                }
            }
            /* CAST v3+: OOD subspace abstention threshold & whitening mode. */
            if (const auto v = cj->find("ood_max_dist"); v != cj->end() && v->is_number())
                out->cast_ood_max_dist = (float) v->get<double>();
            else if (const auto v2 = cj->find("ood_tau"); v2 != cj->end() && v2->is_number())
                out->cast_ood_max_dist = (float) v2->get<double>();
            if (const auto owm = cj->find("ood_whiten_mode"); owm != cj->end() && !owm->is_null()) {
                if (!owm->is_string()) {
                    *why = "control vector " + path + ": cast.ood_whiten_mode must be a string";
                    return RAD_E_INVAL;
                }
                const std::string ws = owm->get<std::string>();
                out->cast_has_ood_whiten_mode = true;
                if (ws == "none") out->cast_ood_whiten_mode = 0;
                else if (ws == "diag_inv_std") out->cast_ood_whiten_mode = 1;
                else if (ws == "diag_mahalanobis") out->cast_ood_whiten_mode = 2;
                else {
                    *why = "control vector " + path + ": cast.ood_whiten_mode '" + ws +
                           "' must be 'none', 'diag_inv_std', or 'diag_mahalanobis'";
                    return RAD_E_INVAL;
                }
            }
            if (const auto v = cj->find("post_tool_token"); v != cj->end() && v->is_number_integer())
                out->cast_post_tool_token = v->get<int32_t>();
            /* CAST v3+: Commit-only Leaky-PID multi-gate (K <= 4). */
            if (const auto v = cj->find("token_gates"); v != cj->end()) {
                if (!v->is_array() || (int) v->size() > kCastMaxTokenGates) {
                    *why = "control vector " + path + ": cast.token_gates must be an array of at most " +
                           std::to_string(kCastMaxTokenGates) + " gate objects";
                    return RAD_E_INVAL;
                }
                for (const auto& gj : *v) {
                    if (!gj.is_object()) {
                        *why = "control vector " + path + ": cast.token_gates entries must be objects";
                        return RAD_E_INVAL;
                    }
                    PackageJson::GateSpec gs{};
                    if (const auto f = gj.find("kp"); f != gj.end() && f->is_number())
                        gs.cfg.kp = (float) f->get<double>();
                    if (const auto f = gj.find("ki"); f != gj.end() && f->is_number())
                        gs.cfg.ki = (float) f->get<double>();
                    if (const auto f = gj.find("kd"); f != gj.end() && f->is_number())
                        gs.cfg.kd = (float) f->get<double>();
                    if (const auto f = gj.find("gamma"); f != gj.end() && f->is_number())
                        gs.cfg.gamma = (float) f->get<double>();
                    else if (const auto f2 = gj.find("decay"); f2 != gj.end() && f2->is_number())
                        gs.cfg.gamma = (float) f2->get<double>();
                    if (const auto f = gj.find("i_max"); f != gj.end() && f->is_number())
                        gs.cfg.i_max = (float) f->get<double>();
                    if (const auto f = gj.find("u_max"); f != gj.end() && f->is_number())
                        gs.cfg.u_max = (float) f->get<double>();
                    if (const auto f = gj.find("threshold"); f != gj.end() && f->is_number())
                        gs.cfg.threshold = (float) f->get<double>();
                    else if (const auto f2 = gj.find("thresh"); f2 != gj.end() && f2->is_number())
                        gs.cfg.threshold = (float) f2->get<double>();
                    if (const auto f = gj.find("bias"); f != gj.end() && f->is_number())
                        gs.cfg.bias = (float) f->get<double>();
                    if (const auto f = gj.find("phase_mask"); f != gj.end() && f->is_number_integer())
                        gs.cfg.phase_mask = (uint32_t) (f->get<int64_t>() & 0xFF);
                    if (const auto f = gj.find("expert_idx"); f != gj.end()) {
                        if (f->is_number_integer()) gs.cfg.expert_idx = f->get<int32_t>();
                        else if (f->is_string())     gs.expert_name    = f->get<std::string>();
                        else {
                            *why = "control vector " + path + ": cast.token_gates[].expert_idx must be int or string";
                            return RAD_E_INVAL;
                        }
                    }
                    if (const auto f = gj.find("inject_mode"); f != gj.end()) {
                        if (!parse_cast_inject_mode(*f, &gs.cfg.inject_mode)) {
                            *why = "control vector " + path + ": invalid cast.token_gates[].inject_mode";
                            return RAD_E_INVAL;
                        }
                    }
                    if (const auto f = gj.find("target_proj"); f != gj.end() && f->is_number())
                        gs.cfg.target_proj = (float) f->get<double>();
                    bool has_target_cos = false;
                    if (const auto f = gj.find("target_cos"); f != gj.end() && !f->is_null()) {
                        if (gj.find("target_proj") != gj.end() && !(*gj.find("target_proj")).is_null()) {
                            *why = "control vector " + path + ": cast.token_gates[] cannot set both target_proj and target_cos";
                            return RAD_E_INVAL;
                        }
                        if (!f->is_number()) {
                            *why = "control vector " + path + ": cast.token_gates[].target_cos must be a number";
                            return RAD_E_INVAL;
                        }
                        const double dv = f->get<double>();
                        if (!std::isfinite(dv) || dv < -1.0 || dv > 1.0) {
                            *why = "control vector " + path + ": cast.token_gates[].target_cos must be finite in [-1, 1]";
                            return RAD_E_INVAL;
                        }
                        gs.cfg.target_proj = (float) dv;
                        has_target_cos = true;
                        if (gs.cfg.inject_mode == kCastInjectClampedNormPreserving)
                            gs.cfg.inject_mode = kCastInjectClampedNormCos;
                    }
                    if (gs.cfg.inject_mode == kCastInjectClampedNormCos && !has_target_cos) {
                        *why = "control vector " + path + ": cast.token_gates[] clamped_norm_cos requires target_cos";
                        return RAD_E_INVAL;
                    }
                    if (gs.cfg.inject_mode == kCastInjectGeodesicCos) {
                        if (!has_target_cos) {
                            *why = "control vector " + path + ": cast.token_gates[] geodesic_cos requires target_cos";
                            return RAD_E_INVAL;
                        }
                        if (!is_valid_geodesic_cos(gs.cfg.target_proj)) {
                            *why = "control vector " + path + ": cast.token_gates[] geodesic_cos target_cos must be finite in (-1, 1)";
                            return RAD_E_INVAL;
                        }
                    }
                    out->cast_token_gates.push_back(std::move(gs));
                }
            }
            auto parse_think_exit_obj = [&](const Json& te, const std::string& pfx,
                                            CastThinkExitConfig* cfg, bool* pid_full_set) -> int {
                if (!te.is_object()) {
                    *why = "control vector " + path + ": " + pfx + " must be a JSON object";
                    return RAD_E_INVAL;
                }
                if (const auto f = te.find("enabled"); f != te.end()) {
                    if (!f->is_boolean()) {
                        *why = "control vector " + path + ": " + pfx + ".enabled must be boolean";
                        return RAD_E_INVAL;
                    }
                    cfg->enabled = f->get<bool>();
                }
                auto read_int = [&](const char* k1, const char* k2, int32_t* dst,
                                    int64_t lo, int64_t hi, bool* was_set = nullptr) -> int {
                    auto f = te.find(k1);
                    if (f == te.end() && k2) f = te.find(k2);
                    if (f == te.end() || f->is_null()) return RAD_OK;
                    if (!f->is_number_integer()) {
                        *why = "control vector " + path + ": " + pfx + "." + std::string(k1) +
                               " must be an integer";
                        return RAD_E_INVAL;
                    }
                    const int64_t val = f->get<int64_t>();
                    if (val < lo || val > hi) {
                        *why = "control vector " + path + ": " + pfx + "." + std::string(k1) +
                               " out of range";
                        return RAD_E_INVAL;
                    }
                    *dst = (int32_t) val;
                    if (was_set) *was_set = true;
                    return RAD_OK;
                };
                auto read_flt = [&](const char* k1, const char* k2, float* dst,
                                    float lo, float hi, bool* was_set = nullptr) -> int {
                    auto f = te.find(k1);
                    if (f == te.end() && k2) f = te.find(k2);
                    if (f == te.end() || f->is_null()) return RAD_OK;
                    if (!f->is_number()) {
                        *why = "control vector " + path + ": " + pfx + "." + std::string(k1) +
                               " must be a number";
                        return RAD_E_INVAL;
                    }
                    const float val = (float) f->get<double>();
                    if (!std::isfinite(val) || val < lo || val > hi) {
                        *why = "control vector " + path + ": " + pfx + "." + std::string(k1) +
                               " out of range";
                        return RAD_E_INVAL;
                    }
                    *dst = val;
                    if (was_set) *was_set = true;
                    return RAD_OK;
                };
                auto read_tok_seq = [&](const char* k1, const char* k2,
                                        int32_t* tok_dst, int32_t* seq_dst, int32_t* len_dst) -> int {
                    auto f = te.find(k1);
                    if (f == te.end() && k2) f = te.find(k2);
                    if (f == te.end() || f->is_null()) return RAD_OK;
                    if (!f->is_array() || f->empty() || f->size() > (size_t) kCastThinkMaxSeq) {
                        *why = "control vector " + path + ": " + pfx + "." + std::string(k1) +
                               " must be a non-empty array of 1.." +
                               std::to_string(kCastThinkMaxSeq) + " non-negative integers";
                        return RAD_E_INVAL;
                    }
                    int32_t n = 0;
                    for (const auto& item : *f) {
                        if (!item.is_number_integer()) {
                            *why = "control vector " + path + ": " + pfx + "." + std::string(k1) +
                                   " entries must be integers";
                            return RAD_E_INVAL;
                        }
                        const int64_t val = item.get<int64_t>();
                        if (val < 0 || val > 10000000) {
                            *why = "control vector " + path + ": " + pfx + "." + std::string(k1) +
                                   " entry out of range";
                            return RAD_E_INVAL;
                        }
                        seq_dst[n++] = (int32_t) val;
                    }
                    for (int32_t i = n; i < kCastThinkMaxSeq; ++i) seq_dst[i] = 0;
                    *len_dst = n;
                    *tok_dst = (n == 1) ? seq_dst[0] : -1;
                    return RAD_OK;
                };
                bool open_tok_set = false;
                bool close_tok_set = false;
                RAD_TRY(read_int("think_open_token", "think_open_token_id",
                                 &cfg->think_open_token, -1, 10000000, &open_tok_set));
                if (open_tok_set) {
                    for (int32_t i = 0; i < kCastThinkMaxSeq; ++i) cfg->think_open_seq[i] = 0;
                    if (cfg->think_open_token >= 0) {
                        cfg->think_open_seq[0] = cfg->think_open_token;
                        cfg->think_open_len = 1;
                    } else {
                        cfg->think_open_len = 0;
                    }
                }
                RAD_TRY(read_int("think_close_token", "think_close_token_id",
                                 &cfg->think_close_token, -1, 10000000, &close_tok_set));
                if (close_tok_set) {
                    for (int32_t i = 0; i < kCastThinkMaxSeq; ++i) cfg->think_close_seq[i] = 0;
                    if (cfg->think_close_token >= 0) {
                        cfg->think_close_seq[0] = cfg->think_close_token;
                        cfg->think_close_len = 1;
                    } else {
                        cfg->think_close_len = 0;
                    }
                }
                RAD_TRY(read_tok_seq("think_open_tokens", "think_open_seq",
                                     &cfg->think_open_token, cfg->think_open_seq,
                                     &cfg->think_open_len));
                RAD_TRY(read_tok_seq("think_close_tokens", "think_close_seq",
                                     &cfg->think_close_token, cfg->think_close_seq,
                                     &cfg->think_close_len));
                RAD_TRY(read_int("min_think_tokens", nullptr, &cfg->min_think_tokens, 0, 1048576));
                RAD_TRY(read_int("pid_gate_index", nullptr, &cfg->pid_gate_index, -1,
                                 kCastMaxTokenGates - 1));
                RAD_TRY(read_flt("pid_threshold", "pid_u_threshold", &cfg->pid_threshold, 0.0f, 100.0f));
                RAD_TRY(read_flt("pid_full", nullptr, &cfg->pid_full, 0.0f, 100.0f, pid_full_set));
                RAD_TRY(read_int("max_think_tokens", "soft_think_budget", &cfg->max_think_tokens, 0,
                                 1048576));
                RAD_TRY(read_int("reserve_output_tokens", nullptr, &cfg->reserve_output_tokens, 0,
                                 1048576));
                RAD_TRY(read_int("diag_max_think_tokens", "r_diag", &cfg->diag_max_think_tokens,
                                 0, 1048576));
                RAD_TRY(read_int("routine_max_think_tokens", "r_routine",
                                 &cfg->routine_max_think_tokens, 0, 1048576));
                RAD_TRY(read_int("diag_reserve_output_tokens", nullptr,
                                 &cfg->diag_reserve_output_tokens, 0, 1048576));
                RAD_TRY(read_int("routine_reserve_output_tokens", nullptr,
                                 &cfg->routine_reserve_output_tokens, 0, 1048576));
                RAD_TRY(read_int("diag_min_think_tokens", nullptr, &cfg->diag_min_think_tokens,
                                 0, 1048576));
                RAD_TRY(read_int("routine_min_think_tokens", nullptr,
                                 &cfg->routine_min_think_tokens, 0, 1048576));
                RAD_TRY(read_int("ramp_tokens", nullptr, &cfg->ramp_tokens, 1, 1048576));
                RAD_TRY(read_flt("bias_start", "base_boost", &cfg->bias_start, 0.0f, 100.0f));
                RAD_TRY(read_flt("bias_max", "max_boost", &cfg->bias_max, 0.0f, 100.0f));
                if (cfg->bias_max < cfg->bias_start) {
                    *why = "control vector " + path + ": " + pfx + ".bias_max must be >= bias_start";
                    return RAD_E_INVAL;
                }
#ifdef RAD_OMNI_ONLY
                /* OMNI-ONLY — DO NOT UPSTREAM: Thinking-Only Soft Loop Breaker fields. */
                if (const auto f = te.find("loop_detect"); f != te.end() && !f->is_null()) {
                    if (!f->is_boolean()) {
                        *why = "control vector " + path + ": " + pfx + ".loop_detect must be boolean";
                        return RAD_E_INVAL;
                    }
                    cfg->loop_detect = f->get<bool>();
                }
                RAD_TRY(read_int("loop_min_think_tokens", nullptr, &cfg->loop_min_think_tokens,
                                 0, 1048576));
                RAD_TRY(read_int("loop_window", nullptr, &cfg->loop_window, 64, 1024));
                RAD_TRY(read_int("loop_min_span", nullptr, &cfg->loop_min_span, 16, 256));
                RAD_TRY(read_int("loop_min_repeats", nullptr, &cfg->loop_min_repeats, 2, 8));
                if ((int64_t) cfg->loop_min_span * (int64_t) cfg->loop_min_repeats > 1024) {
                    *why = "control vector " + path + ": " + pfx +
                           ".loop_min_span * loop_min_repeats must be <= 1024";
                    return RAD_E_INVAL;
                }
                RAD_TRY(read_flt("loop_novelty_threshold", nullptr, &cfg->loop_novelty_threshold,
                                 0.0f, 1.0f));
                RAD_TRY(read_int("loop_grace_tokens", nullptr, &cfg->loop_grace_tokens, 0, 1048576));
                RAD_TRY(read_int("loop_steer_expert", nullptr, &cfg->loop_steer_expert, -1, 255));
#endif
                return RAD_OK;
            };
            if (const auto te = cj->find("think_exit"); te != cj->end()) {
                RAD_TRY(parse_think_exit_obj(*te, "cast.think_exit", &out->cast_think_exit,
                                             &out->cast_think_exit_pid_full_set));
            }
            if (const auto tebe = cj->find("think_exit_by_effort"); tebe != cj->end()) {
                if (!tebe->is_object()) {
                    *why = "control vector " + path + ": cast.think_exit_by_effort must be a JSON object";
                    return RAD_E_INVAL;
                }
                for (auto it = tebe->begin(); it != tebe->end(); ++it) {
                    std::string ek = it.key();
                    for (char& c : ek) c = (char) std::tolower((unsigned char) c);
                    if (ek != "low" && ek != "medium" && ek != "high" && ek != "xhigh") {
                        *why = "control vector " + path + ": cast.think_exit_by_effort key '" +
                               it.key() + "' must be one of low, medium, high, xhigh";
                        return RAD_E_INVAL;
                    }
                    CastThinkExitConfig eff_cfg = out->cast_think_exit;
                    bool eff_pid_full_set = out->cast_think_exit_pid_full_set;
                    RAD_TRY(parse_think_exit_obj(it.value(),
                                                 "cast.think_exit_by_effort." + ek,
                                                 &eff_cfg, &eff_pid_full_set));
                    out->cast_think_exit_by_effort[ek] = eff_cfg;
                    out->cast_think_exit_effort_pid_full_set[ek] = eff_pid_full_set;
                }
            }
            /* Optional router-coupled TTC branch counts per route (`cast.ttc_route_n`: [n_routes] ints in 1..16). */
            if (const auto trn = cj->find("ttc_route_n"); trn != cj->end() && !trn->is_null()) {
                if (!trn->is_array() || trn->empty()) {
                    *why = "control vector " + path + ": cast.ttc_route_n must be a non-empty array of integers in [1, 16]";
                    return RAD_E_INVAL;
                }
                for (const auto& item : *trn) {
                    if (!item.is_number_integer()) {
                        *why = "control vector " + path + ": cast.ttc_route_n entries must be integers in [1, 16]";
                        return RAD_E_INVAL;
                    }
                    const int64_t nv = item.get<int64_t>();
                    if (nv < 1 || nv > 16) {
                        *why = "control vector " + path + ": cast.ttc_route_n entries must be in [1, 16]";
                        return RAD_E_INVAL;
                    }
                    out->cast_ttc_route_n.push_back((int) nv);
                }
            }
            /* Optional per-route TTC mode overrides (`cast.ttc_route_mode`: [n_routes] strings). */
            if (const auto trm = cj->find("ttc_route_mode"); trm != cj->end() && !trm->is_null()) {
                if (!trm->is_array() || trm->empty()) {
                    *why = "control vector " + path + ": cast.ttc_route_mode must be a non-empty array of mode strings";
                    return RAD_E_INVAL;
                }
                for (const auto& item : *trm) {
                    if (!item.is_string()) {
                        *why = "control vector " + path + ": cast.ttc_route_mode entries must be strings";
                        return RAD_E_INVAL;
                    }
                    std::string lo = item.get<std::string>();
                    for (char& ch : lo) ch = (char) std::tolower((unsigned char) ch);
                    if      (lo == "off" || lo == "none" || lo == "false" || lo == "0") out->cast_ttc_route_mode.push_back(TtcMode::Off);
                    else if (lo == "auto")                                              out->cast_ttc_route_mode.push_back(TtcMode::Auto);
                    else if (lo == "math")                                              out->cast_ttc_route_mode.push_back(TtcMode::Math);
                    else if (lo == "general" || lo == "code")                           out->cast_ttc_route_mode.push_back(TtcMode::General);
                    else if (lo == "patch" || lo == "pick_patch" || lo == "pick-patch") out->cast_ttc_route_mode.push_back(TtcMode::Patch);
                    else if (lo == "refine" || lo == "synthesize" || lo == "synth")     out->cast_ttc_route_mode.push_back(TtcMode::Refine);
                    else {
                        *why = "control vector " + path + ": invalid cast.ttc_route_mode entry '" + lo + "'";
                        return RAD_E_INVAL;
                    }
                }
            }
            /* Optional per-route sampling overrides (`routes[i].sampling` at manifest root OR
             * `cast.routes[i].sampling`). 100% backward compatible with v1 `.hats` bundles that
             * omit `routes` or `sampling`. Strict finite/range/type validation (fail-closed). */
            {
                const auto top_r  = j.find("routes");
                const auto cast_r = cj->find("routes");
                const bool has_top_r  = (top_r != j.end() && !top_r->is_null());
                const bool has_cast_r = (cast_r != cj->end() && !cast_r->is_null());
                if (has_top_r && has_cast_r) {
                    *why = "control vector " + path + ": specify either top-level 'routes' or 'cast.routes', not both";
                    return RAD_E_INVAL;
                }
                if (has_top_r || has_cast_r) {
                    const Json& rarr = has_cast_r ? *cast_r : *top_r;
                    const std::string rpfx = has_cast_r ? "cast.routes" : "routes";
                    if (!rarr.is_array()) {
                        *why = "control vector " + path + ": '" + rpfx + "' must be a JSON array";
                        return RAD_E_INVAL;
                    }
                    if ((int)rarr.size() > kCastMaxRoutes) {
                        *why = "control vector " + path + ": '" + rpfx + "' has more than " +
                               std::to_string(kCastMaxRoutes) + " entries";
                        return RAD_E_INVAL;
                    }
                    for (size_t ri = 0; ri < rarr.size(); ++ri) {
                        const Json& robj = rarr[ri];
                        const std::string epfx = rpfx + "[" + std::to_string(ri) + "]";
                        if (!robj.is_object()) {
                            *why = "control vector " + path + ": " + epfx + " must be a JSON object";
                            return RAD_E_INVAL;
                        }
                        PackageJson::RouteSamplingSpec spec{};
                        if (const auto nm = robj.find("name"); nm != robj.end() && !nm->is_null()) {
                            if (!nm->is_string() || nm->get<std::string>().empty()) {
                                *why = "control vector " + path + ": " + epfx + ".name must be a non-empty string";
                                return RAD_E_INVAL;
                            }
                            spec.name = nm->get<std::string>();
                        }
                        if (const auto sj = robj.find("sampling"); sj != robj.end() && !sj->is_null()) {
                            if (!sj->is_object()) {
                                *why = "control vector " + path + ": " + epfx + ".sampling must be a JSON object";
                                return RAD_E_INVAL;
                            }
                            if (const auto f = sj->find("temperature"); f != sj->end() && !f->is_null()) {
                                if (!f->is_number()) {
                                    *why = "control vector " + path + ": " + epfx + ".sampling.temperature must be a finite number";
                                    return RAD_E_INVAL;
                                }
                                const double tv = f->get<double>();
                                if (!std::isfinite(tv) || tv < 0.0 || tv > 2.0 ||
                                    (tv > 0.0 && tv < 1e-6)) {
                                    *why = "control vector " + path + ": " + epfx +
                                           ".sampling.temperature must be finite and 0 or in [1e-6, 2.0]";
                                    return RAD_E_INVAL;
                                }
                                spec.sampling.temperature = (float)tv;
                            }
                            if (const auto f = sj->find("top_p"); f != sj->end() && !f->is_null()) {
                                if (!f->is_number()) {
                                    *why = "control vector " + path + ": " + epfx + ".sampling.top_p must be a finite number";
                                    return RAD_E_INVAL;
                                }
                                const double pv = f->get<double>();
                                if (!std::isfinite(pv) || !(pv > 0.0 && pv <= 1.0)) {
                                    *why = "control vector " + path + ": " + epfx +
                                           ".sampling.top_p must be finite and in (0, 1]";
                                    return RAD_E_INVAL;
                                }
                                spec.sampling.top_p = (float)pv;
                            }
                            if (const auto f = sj->find("top_k"); f != sj->end() && !f->is_null()) {
                                if (!f->is_number_integer()) {
                                    *why = "control vector " + path + ": " + epfx + ".sampling.top_k must be a non-negative integer";
                                    return RAD_E_INVAL;
                                }
                                const int64_t kv = f->get<int64_t>();
                                if (kv < 0 || kv > 1000000) {
                                    *why = "control vector " + path + ": " + epfx +
                                           ".sampling.top_k must be in [0, 1000000]";
                                    return RAD_E_INVAL;
                                }
                                spec.sampling.top_k = (int)kv;
                            }
                            if (const auto f = sj->find("presence_penalty"); f != sj->end() && !f->is_null()) {
                                if (!f->is_number()) {
                                    *why = "control vector " + path + ": " + epfx + ".sampling.presence_penalty must be a finite number";
                                    return RAD_E_INVAL;
                                }
                                const double pp = f->get<double>();
                                if (!std::isfinite(pp) || pp < -2.0 || pp > 2.0) {
                                    *why = "control vector " + path + ": " + epfx +
                                           ".sampling.presence_penalty must be finite and in [-2.0, 2.0]";
                                    return RAD_E_INVAL;
                                }
                                spec.sampling.presence_penalty = (float)pp;
                            }
                        }
                        out->cast_routes_sampling.push_back(std::move(spec));
                    }
                }
            }
            /* Top-level soft-ramp "token_gates" object (Code-000 compatible schema). */
            if (const auto tgj = j.find("token_gates"); tgj != j.end() && !tgj->is_null()) {
                if (!tgj->is_object()) {
                    *why = "control vector " + path + ": top-level 'token_gates' must be a JSON object";
                    return RAD_E_INVAL;
                }
                if (!out->cast_token_gates.empty()) {
                    *why = "control vector " + path + ": specify either cast.token_gates or top-level token_gates, not both";
                    return RAD_E_INVAL;
                }
                out->has_top_token_gates = true;
                if (const auto glj = tgj->find("gate_layer"); glj != tgj->end() && !glj->is_null()) {
                    if (!glj->is_number_integer()) {
                        *why = "control vector " + path + ": token_gates.gate_layer must be an integer";
                        return RAD_E_INVAL;
                    }
                    const int64_t gl = glj->get<int64_t>();
                    if (gl < 1) {
                        *why = "control vector " + path + ": token_gates.gate_layer must be >= 1";
                        return RAD_E_INVAL;
                    }
                    out->has_tgate_gate_layer = true;
                    out->tgate_gate_layer = (int) gl;
                }
                if (const auto lr = tgj->find("layer_range"); lr != tgj->end() && !lr->is_null()) {
                    if (!lr->is_array() || lr->size() != 2 || !(*lr)[0].is_number_integer() ||
                        !(*lr)[1].is_number_integer()) {
                        *why = "control vector " + path + ": token_gates.layer_range must be [first, last]";
                        return RAD_E_INVAL;
                    }
                    out->tgate_first = (*lr)[0].get<int>();
                    out->tgate_last  = (*lr)[1].get<int>();
                }
                if (const auto sc = tgj->find("scale"); sc != tgj->end() && !sc->is_null()) {
                    if (!sc->is_number()) {
                        *why = "control vector " + path + ": token_gates.scale must be a number";
                        return RAD_E_INVAL;
                    }
                    out->tgate_scale = (float) sc->get<double>();
                }
                if (const auto ta = tgj->find("think_after"); ta != tgj->end() && !ta->is_null()) {
                    if (!ta->is_number_integer()) {
                        *why = "control vector " + path + ": token_gates.think_after must be an integer";
                        return RAD_E_INVAL;
                    }
                    out->tgate_think_after = std::max<int64_t>(0, ta->get<int64_t>());
                }
                const auto gs = tgj->find("gates");
                if (gs == tgj->end() || !gs->is_array() || gs->empty()) {
                    *why = "control vector " + path + ": token_gates.gates must be a non-empty array";
                    return RAD_E_INVAL;
                }
                if ((int) gs->size() > kCastMaxTokenGates) {
                    *why = "control vector " + path + ": token_gates carries " +
                           std::to_string(gs->size()) + " gates; at most " +
                           std::to_string(kCastMaxTokenGates) + " are supported";
                    return RAD_E_INVAL;
                }
                for (size_t gi = 0; gi < gs->size(); ++gi) {
                    const auto& g = (*gs)[gi];
                    if (!g.is_object()) {
                        *why = "control vector " + path + ": each token_gates.gates entry must be an object";
                        return RAD_E_INVAL;
                    }
                    PackageJson::TopGateSpec spec{};
                    spec.name = g.value("name", "gate_" + std::to_string(gi));
                    if (const auto v = g.find("tau_lo"); v != g.end()) {
                        if (!v->is_number()) {
                            *why = "control vector " + path + ": gate '" + spec.name + "' tau_lo must be a number";
                            return RAD_E_INVAL;
                        }
                        spec.tau_lo = (float) v->get<double>();
                    }
                    if (const auto v = g.find("tau_hi"); v != g.end()) {
                        if (!v->is_number()) {
                            *why = "control vector " + path + ": gate '" + spec.name + "' tau_hi must be a number";
                            return RAD_E_INVAL;
                        }
                        spec.tau_hi = (float) v->get<double>();
                    } else {
                        spec.tau_hi = spec.tau_lo;
                    }
                    if (const auto v = g.find("scale"); v != g.end()) {
                        if (!v->is_number()) {
                            *why = "control vector " + path + ": gate '" + spec.name + "' scale must be a number";
                            return RAD_E_INVAL;
                        }
                        spec.scale = (float) v->get<double>();
                    }
                    if (const auto v = g.find("sign"); v != g.end()) {
                        if (!v->is_number()) {
                            *why = "control vector " + path + ": gate '" + spec.name + "' sign must be a number";
                            return RAD_E_INVAL;
                        }
                        spec.sign = (float) v->get<double>();
                    }
                    if (const auto v = g.find("phase_mask"); v != g.end()) {
                        if (!v->is_number_integer()) {
                            *why = "control vector " + path + ": gate '" + spec.name + "' phase_mask must be an integer";
                            return RAD_E_INVAL;
                        }
                        spec.phase_mask = v->get<int32_t>();
                    }
                    if (const auto v = g.find("inject_mode"); v != g.end() && !v->is_null()) {
                        if (!parse_cast_inject_mode(*v, &spec.inject_mode)) {
                            *why = "control vector " + path + ": gate '" + spec.name +
                                   "' inject_mode must be 'additive', 'norm_preserving', 'clamped_norm_preserving', 'clamped_norm_cos', or 'geodesic_cos'";
                            return RAD_E_INVAL;
                        }
                    }
                    if (const auto v = g.find("target_proj"); v != g.end() && !v->is_null()) {
                        std::string twhy;
                        if (!parse_target_entry(*v, &spec.target_vals,
                                                "control vector " + path + ": gate '" + spec.name + "' target_proj",
                                                &twhy)) {
                            *why = twhy;
                            return RAD_E_INVAL;
                        }
                        spec.has_target_proj = true;
                    }
                    if (const auto v = g.find("target_cos"); v != g.end() && !v->is_null()) {
                        if (spec.has_target_proj) {
                            *why = "control vector " + path + ": gate '" + spec.name +
                                   "' cannot set both target_proj and target_cos";
                            return RAD_E_INVAL;
                        }
                        std::string twhy;
                        if (!parse_target_entry(*v, &spec.target_vals,
                                                "control vector " + path + ": gate '" + spec.name + "' target_cos",
                                                &twhy, /*is_cos=*/true)) {
                            *why = twhy;
                            return RAD_E_INVAL;
                        }
                        spec.has_target_cos = true;
                    }
                    if (spec.inject_mode == kCastInjectClampedNormPreserving) {
                        if (spec.has_target_cos) spec.inject_mode = kCastInjectClampedNormCos;
                        else if (!spec.has_target_proj) {
                            *why = "control vector " + path + ": gate '" + spec.name +
                                   "' inject_mode 'clamped_norm_preserving' requires target_proj or target_cos";
                            return RAD_E_INVAL;
                        }
                    } else if ((spec.inject_mode == kCastInjectClampedNormCos ||
                                spec.inject_mode == kCastInjectGeodesicCos) && !spec.has_target_cos) {
                        *why = "control vector " + path + ": gate '" + spec.name +
                               "' inject_mode '" +
                               (spec.inject_mode == kCastInjectGeodesicCos ? "geodesic_cos" : "clamped_norm_cos") +
                               "' requires target_cos";
                        return RAD_E_INVAL;
                    }
                    if (spec.inject_mode == kCastInjectGeodesicCos) {
                        for (float tv : spec.target_vals) {
                            if (!is_valid_geodesic_cos(tv)) {
                                *why = "control vector " + path + ": gate '" + spec.name +
                                       "' geodesic_cos target_cos must be finite in (-1, 1)";
                                return RAD_E_INVAL;
                            }
                        }
                    }
                    if (const auto v = g.find("gate_layer"); v != g.end() && !v->is_null()) {
                        if (!v->is_number_integer()) {
                            *why = "control vector " + path + ": gate '" + spec.name + "' gate_layer must be an integer";
                            return RAD_E_INVAL;
                        }
                        const int64_t gl = v->get<int64_t>();
                        if (gl < 1) {
                            *why = "control vector " + path + ": gate '" + spec.name + "' gate_layer must be >= 1";
                            return RAD_E_INVAL;
                        }
                        spec.has_gate_layer = true;
                        spec.gate_layer = (int) gl;
                    }
                    if (const auto lr = g.find("layer_range"); lr != g.end() && !lr->is_null()) {
                        if (!lr->is_array() || lr->size() != 2 || !(*lr)[0].is_number_integer() ||
                            !(*lr)[1].is_number_integer()) {
                            *why = "control vector " + path + ": gate '" + spec.name + "' layer_range must be [first, last]";
                            return RAD_E_INVAL;
                        }
                        spec.has_layer_range = true;
                        spec.first = (*lr)[0].get<int>();
                        spec.last  = (*lr)[1].get<int>();
                    }
                    if (const auto pj = g.find("pid"); pj != g.end() && !pj->is_null()) {
                        if (!pj->is_object()) {
                            *why = "control vector " + path + ": gate '" + spec.name + "' pid must be an object";
                            return RAD_E_INVAL;
                        }
                        auto read_pidf = [&](const char* k, float dflt, float* dst) -> bool {
                            const auto it = pj->find(k);
                            if (it == pj->end() || it->is_null()) { *dst = dflt; return true; }
                            if (!it->is_number()) {
                                *why = "control vector " + path + ": gate '" + spec.name + "' pid." + k + " must be a number";
                                return false;
                            }
                            const float fv = (float) it->get<double>();
                            if (!std::isfinite(fv)) {
                                *why = "control vector " + path + ": gate '" + spec.name + "' pid." + k + " must be finite";
                                return false;
                            }
                            *dst = fv;
                            return true;
                        };
                        spec.has_pid = true;
                        if (!read_pidf("kp", 1.0f, &spec.kp) ||
                            !read_pidf("ki", 0.0f, &spec.ki) ||
                            !read_pidf("kd", 0.0f, &spec.kd) ||
                            !read_pidf("gamma", 0.0f, &spec.gamma) ||
                            !read_pidf("i_max", 0.0f, &spec.i_max) ||
                            !read_pidf("u_max", 1.0f, &spec.u_max))
                            return RAD_E_INVAL;
                    }
                    out->top_token_gates.push_back(std::move(spec));
                }
            }
            /* Optional built-in auto_refusal inside a single CAST .hats bundle (OMNI_HATS_FORMAT_SPEC §3.4). */
            if (const auto arj = j.find("auto_refusal"); arj != j.end() && !arj->is_null()) {
                if (!arj->is_object()) {
                    *why = "control vector " + path + ": auto_refusal must be a JSON object";
                    return RAD_E_INVAL;
                }
                bool enabled = false;
                if (const auto ev = arj->find("enabled"); ev != arj->end() && !ev->is_null()) {
                    if (!ev->is_boolean()) {
                        *why = "control vector " + path + ": auto_refusal.enabled must be boolean";
                        return RAD_E_INVAL;
                    }
                    enabled = ev->get<bool>();
                }
                if (enabled) {
                    out->auto_refusal_enabled = true;
                    if (const auto cl = arj->find("condition_layer"); cl != arj->end() && !cl->is_null()) {
                        if (!cl->is_number_integer()) {
                            *why = "control vector " + path + ": auto_refusal.condition_layer must be an integer";
                            return RAD_E_INVAL;
                        }
                        out->auto_refusal_cond_layer = cl->get<int>();
                    }
                    if (const auto cl2 = arj->find("condition_layer2"); cl2 != arj->end() && !cl2->is_null()) {
                        if (!cl2->is_number_integer()) {
                            *why = "control vector " + path + ": auto_refusal.condition_layer2 must be an integer";
                            return RAD_E_INVAL;
                        }
                        const int64_t v = cl2->get<int64_t>();
                        if (v < -1000000 || v > 1000000) {
                            *why = "control vector " + path + ": auto_refusal.condition_layer2 out of range";
                            return RAD_E_INVAL;
                        }
                        out->auto_refusal_cond_layer2 = (int) v;
                        out->auto_refusal_cond_layer2_set = true;
                    }
                    auto thr = arj->find("threshold");
                    if (thr == arj->end()) thr = arj->find("condition_threshold");
                    if (thr != arj->end() && !thr->is_null()) {
                        if (!thr->is_number()) {
                            *why = "control vector " + path + ": auto_refusal.threshold must be a number in [-1, 1]";
                            return RAD_E_INVAL;
                        }
                        const double tv = thr->get<double>();
                        if (!std::isfinite(tv) || tv < -1.0 || tv > 1.0) {
                            *why = "control vector " + path + ": auto_refusal.threshold must be finite and in [-1.0, 1.0]";
                            return RAD_E_INVAL;
                        }
                        out->auto_refusal_threshold = (float) tv;
                    }
                    auto inv = arj->find("invert");
                    if (inv == arj->end()) inv = arj->find("condition_invert");
                    if (inv != arj->end() && !inv->is_null()) {
                        if (!inv->is_boolean()) {
                            *why = "control vector " + path + ": auto_refusal.invert must be boolean";
                            return RAD_E_INVAL;
                        }
                        out->auto_refusal_invert = inv->get<bool>();
                    }
                    if (const auto sc = arj->find("scale"); sc != arj->end() && !sc->is_null()) {
                        if (!sc->is_number()) {
                            *why = "control vector " + path + ": auto_refusal.scale must be a number";
                            return RAD_E_INVAL;
                        }
                        const double sv = sc->get<double>();
                        if (!std::isfinite(sv) || !(sv > 0.0)) {
                            *why = "control vector " + path + ": auto_refusal.scale must be finite and > 0";
                            return RAD_E_INVAL;
                        }
                        out->auto_refusal_scale = (float) sv;
                    }
                    if (const auto fl = arj->find("first_layer"); fl != arj->end() && !fl->is_null()) {
                        if (!fl->is_number_integer()) {
                            *why = "control vector " + path + ": auto_refusal.first_layer must be an integer";
                            return RAD_E_INVAL;
                        }
                        out->auto_refusal_first = fl->get<int>();
                    }
                    if (const auto ll = arj->find("last_layer"); ll != arj->end() && !ll->is_null()) {
                        if (!ll->is_number_integer()) {
                            *why = "control vector " + path + ": auto_refusal.last_layer must be an integer";
                            return RAD_E_INVAL;
                        }
                        out->auto_refusal_last = ll->get<int>();
                    }
                    if (out->auto_refusal_first < 0 && out->auto_refusal_last < 0) {
                        if (const auto lr = arj->find("layer_range"); lr != arj->end() && lr->is_array() &&
                                                                      lr->size() == 2 &&
                                                                      (*lr)[0].is_number_integer() &&
                                                                      (*lr)[1].is_number_integer()) {
                            out->auto_refusal_first = (*lr)[0].get<int>();
                            out->auto_refusal_last  = (*lr)[1].get<int>();
                        }
                    }
                    if (const auto hm = arj->find("has_mu"); hm != arj->end() && !hm->is_null()) {
                        if (!hm->is_boolean()) {
                            *why = "control vector " + path + ": auto_refusal.has_mu must be boolean";
                            return RAD_E_INVAL;
                        }
                        out->auto_refusal_has_mu = hm->get<bool>();
                    }
                    if (const auto rk = arj->find("rank"); rk != arj->end() && !rk->is_null()) {
                        if (!rk->is_number_integer()) {
                            *why = "control vector " + path + ": auto_refusal.rank must be an integer (1 or 2)";
                            return RAD_E_INVAL;
                        }
                        const int rkv = rk->get<int>();
                        if (rkv != 1 && rkv != 2) {
                            *why = "control vector " + path + ": auto_refusal.rank must be 1 or 2";
                            return RAD_E_INVAL;
                        }
                        out->auto_refusal_rank = rkv;
                    }
                    auto thr2 = arj->find("threshold2");
                    if (thr2 == arj->end()) thr2 = arj->find("condition_threshold2");
                    if (thr2 != arj->end() && !thr2->is_null()) {
                        if (!thr2->is_number()) {
                            *why = "control vector " + path + ": auto_refusal.threshold2 must be a number in [-1, 1]";
                            return RAD_E_INVAL;
                        }
                        const double tv = thr2->get<double>();
                        if (!std::isfinite(tv) || tv < -1.0 || tv > 1.0) {
                            *why = "control vector " + path + ": auto_refusal.threshold2 must be finite and in [-1.0, 1.0]";
                            return RAD_E_INVAL;
                        }
                        out->auto_refusal_threshold2 = (float) tv;
                        out->auto_refusal_threshold2_set = true;
                    }
                    auto inv2 = arj->find("invert2");
                    if (inv2 == arj->end()) inv2 = arj->find("condition_invert2");
                    if (inv2 != arj->end() && !inv2->is_null()) {
                        if (!inv2->is_boolean()) {
                            *why = "control vector " + path + ": auto_refusal.invert2 must be boolean";
                            return RAD_E_INVAL;
                        }
                        out->auto_refusal_invert2 = inv2->get<bool>();
                        out->auto_refusal_invert2_set = true;
                    }
                    if (const auto hm2 = arj->find("has_mu2"); hm2 != arj->end() && !hm2->is_null()) {
                        if (!hm2->is_boolean()) {
                            *why = "control vector " + path + ": auto_refusal.has_mu2 must be boolean";
                            return RAD_E_INVAL;
                        }
                        out->auto_refusal_has_mu2 = hm2->get<bool>();
                    }
                }
            }
        }
#ifdef RAD_OMNI_ONLY
        /* OMNI-ONLY -- DO NOT UPSTREAM: optional top-level "draft_cvec" section (Phase 2A: sel_h only). */
        if (const auto dcj = j.find("draft_cvec"); dcj != j.end() && !dcj->is_null()) {
            if (!dcj->is_object()) {
                *why = "control vector " + path + ": 'draft_cvec' must be a JSON object";
                return RAD_E_INVAL;
            }
            out->has_draft_cvec = true;
            if (const auto da = dcj->find("drafter_arch"); da != dcj->end() && !da->is_null()) {
                if (!da->is_string() || da->get<std::string>() != "dflash2") {
                    *why = "control vector " + path +
                           ": draft_cvec.drafter_arch must be 'dflash2'";
                    return RAD_E_UNSUPPORTED;
                }
            }
            const auto nl = dcj->find("n_draft_layers");
            if (nl == dcj->end() || !nl->is_number_integer()) {
                *why = "control vector " + path +
                       ": draft_cvec.n_draft_layers is required and must be an integer in [1, " +
                       std::to_string(kDraftCvecMaxLayers) + "]";
                return RAD_E_INVAL;
            }
            const int64_t nlv = nl->get<int64_t>();
            if (nlv < 1 || nlv > kDraftCvecMaxLayers) {
                *why = "control vector " + path +
                       ": draft_cvec.n_draft_layers out of range [1, " +
                       std::to_string(kDraftCvecMaxLayers) + "]";
                return RAD_E_INVAL;
            }
            out->draft_cvec_n_layers   = (int) nlv;
            out->draft_cvec_site_first = (int) nlv;
            out->draft_cvec_site_last  = (int) nlv;

            if (const auto ne = dcj->find("n_embd"); ne != dcj->end() && !ne->is_null()) {
                if (!ne->is_number_integer() || ne->get<int64_t>() <= 0) {
                    *why = "control vector " + path + ": draft_cvec.n_embd must be a positive integer";
                    return RAD_E_INVAL;
                }
                out->draft_cvec_n_embd = ne->get<int64_t>();
            }
            if (const auto sr = dcj->find("site_range"); sr != dcj->end() && !sr->is_null()) {
                if (!sr->is_array() || sr->size() != 2 ||
                    !(*sr)[0].is_number_integer() || !(*sr)[1].is_number_integer()) {
                    *why = "control vector " + path +
                           ": draft_cvec.site_range must be a 2-element integer array [lo, hi]";
                    return RAD_E_INVAL;
                }
                const int64_t s0 = (*sr)[0].get<int64_t>();
                const int64_t s1 = (*sr)[1].get<int64_t>();
                if (s0 < 0 || s1 < s0 || s1 > nlv) {
                    *why = "control vector " + path +
                           ": draft_cvec.site_range out of bounds [0, n_draft_layers]";
                    return RAD_E_INVAL;
                }
                /* Phase 2A is strictly sel_h-only (site_first == site_last == n_draft_layers). */
                if (s0 != nlv || s1 != nlv) {
                    *why = "control vector " + path +
                           ": draft_cvec mid-layer sites (< n_draft_layers) are unsupported in Phase 2A "
                           "(only sel_h site_range=[n_draft_layers, n_draft_layers] is supported)";
                    return RAD_E_UNSUPPORTED;
                }
                out->draft_cvec_site_first = (int) s0;
                out->draft_cvec_site_last  = (int) s1;
            }
            if (const auto sc = dcj->find("scale"); sc != dcj->end() && !sc->is_null()) {
                if (!sc->is_number()) {
                    *why = "control vector " + path + ": draft_cvec.scale must be a finite number";
                    return RAD_E_INVAL;
                }
                const double sv = sc->get<double>();
                if (!std::isfinite(sv) || std::fabs(sv) > (double) kCvecMaxStrength) {
                    *why = "control vector " + path +
                           ": draft_cvec.scale must be finite and within [-" +
                           std::to_string((int) kCvecMaxStrength) + ", " +
                           std::to_string((int) kCvecMaxStrength) + "]";
                    return RAD_E_INVAL;
                }
                out->draft_cvec_scale = (float) sv;
            }
            if (const auto ps = dcj->find("pos_scale"); ps != dcj->end() && !ps->is_null()) {
                if (!ps->is_array() || ps->empty() || ps->size() > (size_t) kDraftCvecMaxSteps) {
                    *why = "control vector " + path +
                           ": draft_cvec.pos_scale must be an array of 1.." +
                           std::to_string(kDraftCvecMaxSteps) + " numbers";
                    return RAD_E_INVAL;
                }
                out->draft_cvec_pos_scale.fill(1.0f);
                out->draft_cvec_pos_scale_len = (int) ps->size();
                for (size_t pi = 0; pi < ps->size(); ++pi) {
                    if (!(*ps)[pi].is_number()) {
                        *why = "control vector " + path +
                               ": draft_cvec.pos_scale[" + std::to_string(pi) + "] must be a number";
                        return RAD_E_INVAL;
                    }
                    const double pv = (*ps)[pi].get<double>();
                    if (!std::isfinite(pv) || pv < 0.0 || pv > (double) kDraftCvecMaxPosScale) {
                        *why = "control vector " + path +
                               ": draft_cvec.pos_scale[" + std::to_string(pi) +
                               "] must be finite and in [0.0, 7.99]";
                        return RAD_E_INVAL;
                    }
                    out->draft_cvec_pos_scale[pi] = (float) pv;
                    if (std::fabs(pv - 1.0) > 1e-6)
                        out->draft_cvec_pos_scale_non_uniform = true;
                }
            }
            if (const auto mo = dcj->find("max_output_tok"); mo != dcj->end() && !mo->is_null()) {
                if (!mo->is_number_integer()) {
                    *why = "control vector " + path + ": draft_cvec.max_output_tok must be an integer >= 0";
                    return RAD_E_INVAL;
                }
                const int64_t mov = mo->get<int64_t>();
                if (mov < 0 || mov > 10000000) {
                    *why = "control vector " + path + ": draft_cvec.max_output_tok out of range [0, 10000000]";
                    return RAD_E_INVAL;
                }
                out->draft_cvec_max_output_tok = (int32_t) mov;
            }
            if (const auto oc = dcj->find("override_cast"); oc != dcj->end() && !oc->is_null()) {
                if (!oc->is_boolean()) {
                    *why = "control vector " + path + ": draft_cvec.override_cast must be a boolean";
                    return RAD_E_INVAL;
                }
                out->draft_cvec_override_cast = oc->get<bool>();
            }
            if (out->mode == CvecMode::Cast) {
                if (out->draft_cvec_override_cast) {
                    *why = "control vector " + path +
                           ": draft_cvec.override_cast is only valid for manual profiles, not mode 'cast'";
                    return RAD_E_INVAL;
                }
                const auto ne_exp = dcj->find("n_experts");
                if (ne_exp == dcj->end() || !ne_exp->is_number_integer()) {
                    *why = "control vector " + path +
                           ": CAST draft_cvec.n_experts is required and must be in [1, " +
                           std::to_string(kDraftCvecMaxExperts) + "]";
                    return RAD_E_INVAL;
                }
                const int64_t ed = ne_exp->get<int64_t>();
                if (ed < 1 || ed > kDraftCvecMaxExperts) {
                    *why = "control vector " + path +
                           ": draft_cvec.n_experts out of range [1, " +
                           std::to_string(kDraftCvecMaxExperts) + "]";
                    return RAD_E_INVAL;
                }
                out->draft_cvec_n_experts = (int) ed;
                if (const auto en = dcj->find("expert_names"); en != dcj->end() && !en->is_null()) {
                    if (!en->is_array() || (int64_t) en->size() != ed) {
                        *why = "control vector " + path +
                               ": draft_cvec.expert_names must be an array of n_experts strings";
                        return RAD_E_INVAL;
                    }
                    for (const auto& s : *en) {
                        if (!s.is_string()) {
                            *why = "control vector " + path +
                                   ": draft_cvec.expert_names entries must be strings";
                            return RAD_E_INVAL;
                        }
                        out->draft_cvec_expert_names.push_back(s.get<std::string>());
                    }
                }
                const auto rm = dcj->find("route_map");
                if (rm == dcj->end() || !rm->is_array() || rm->empty()) {
                    *why = "control vector " + path +
                           ": CAST draft_cvec.route_map is required and must be an array of [e0, e1, e2]";
                    return RAD_E_INVAL;
                }
                out->draft_cvec_rmap.reserve(rm->size() * 3);
                for (size_t ri = 0; ri < rm->size(); ++ri) {
                    const auto& row = (*rm)[ri];
                    if (!row.is_array() || row.size() != 3) {
                        *why = "control vector " + path +
                               ": draft_cvec.route_map[" + std::to_string(ri) + "] must have 3 entries";
                        return RAD_E_INVAL;
                    }
                    for (size_t p = 0; p < 3; ++p) {
                        if (!row[p].is_number_integer()) {
                            *why = "control vector " + path +
                                   ": draft_cvec.route_map[" + std::to_string(ri) + "][" +
                                   std::to_string(p) + "] must be an integer";
                            return RAD_E_INVAL;
                        }
                        const int64_t ev = row[p].get<int64_t>();
                        if (ev < -1 || ev >= ed) {
                            *why = "control vector " + path +
                                   ": draft_cvec.route_map[" + std::to_string(ri) + "][" +
                                   std::to_string(p) + "] out of range [-1, n_experts)";
                            return RAD_E_INVAL;
                        }
                        out->draft_cvec_rmap.push_back((int32_t) ev);
                    }
                }
            } else {
                /* Manual slots support uniform scale + max_output_tok (reject any pos_scale
                 * differing from 1.0 across all 32 effective entries — tail defaults to 1.0 —
                 * and CAST-only route_map to prevent silent manifest ambiguity). */
                bool manual_ps_bad = out->draft_cvec_pos_scale_non_uniform;
                for (int pi = 0; pi < kDraftCvecMaxSteps; ++pi) {
                    if (std::fabs((double) out->draft_cvec_pos_scale[(size_t) pi] - 1.0) > 1e-6) {
                        manual_ps_bad = true;
                        break;
                    }
                }
                if (manual_ps_bad) {
                    *why = "control vector " + path +
                           ": manual draft_cvec does not support non-1.0 pos_scale "
                           "(use draft_cvec.scale for uniform scaling and omit pos_scale or set all entries to 1.0)";
                    return RAD_E_INVAL;
                }
                if (dcj->contains("route_map") && !(*dcj)["route_map"].is_null()) {
                    *why = "control vector " + path +
                           ": draft_cvec.route_map is only valid in mode 'cast'";
                    return RAD_E_INVAL;
                }
                if (const auto ne_exp = dcj->find("n_experts");
                    ne_exp != dcj->end() && !ne_exp->is_null()) {
                    if (!ne_exp->is_number_integer() || ne_exp->get<int64_t>() != 1) {
                        *why = "control vector " + path +
                               ": manual draft_cvec supports only 1 direction (omit n_experts or set 1)";
                        return RAD_E_INVAL;
                    }
                }
            }
        }
#endif
    } catch (const std::exception& e) {
        *why = "control vector " + path + ": not readable JSON (" + e.what() + ")";
        return RAD_E_INVAL;
    }
    return RAD_OK;
}

int read_package_json(const std::string& gguf_path, PackageJson* out, std::string* why) {
    *out = PackageJson{};
    std::string stem = gguf_path;
    const size_t dot = stem.find_last_of('.');
    const size_t slash = stem.find_last_of("/\\");
    if (dot != std::string::npos && (slash == std::string::npos || dot > slash))
        stem = stem.substr(0, dot);
    const std::string path = stem + ".json";
    const int fd = ::open(path.c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0) return errno == ENOENT ? RAD_OK : RAD_E_IO;
    struct stat st{};
    constexpr int64_t kMaxPackageJsonBytes = 256 * 1024;
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0 ||
        st.st_size > kMaxPackageJsonBytes) {
        ::close(fd);
        *why = "control vector " + path + ": companion JSON must be a regular file <= 256 KiB";
        return RAD_E_INVAL;
    }
    std::string raw((size_t) st.st_size, '\0');
    size_t at = 0;
    while (at < raw.size()) {
        const ssize_t n = ::read(fd, raw.data() + at, raw.size() - at);
        if (n < 0) {
            if (errno == EINTR) continue;
            ::close(fd);
            *why = "control vector " + path + ": read failed";
            return RAD_E_IO;
        }
        if (n == 0) break;
        at += (size_t) n;
    }
    ::close(fd);
    raw.resize(at);
    try {
        const Json j = Json::parse_container(raw);
        if (j.is_discarded() || !j.is_object()) {
            *why = "control vector " + path + ": invalid JSON";
            return RAD_E_FORMAT;
        }
        return parse_package_json(j, path, out, why);
    } catch (const std::exception& e) {
        *why = "control vector " + path + ": not readable JSON (" + e.what() + ")";
        return RAD_E_INVAL;
    }
}

}  /* namespace */

namespace {

/* Unified read-only tensor view shared by legacy GGUF+JSON and native .hats v1.0 bundles.
 * `ne[0..n_dims-1]` is normalized to fastest-first (innermost dimension at ne[0]) so both GGUF
 * (native fastest-first) and .hats (row-major C-contiguous, reversed once here) flow through the
 * exact same validation and packing code with zero duplication. */
struct CvecTensor {
    std::string name;
    uint32_t    rad_dtype = RAD_DT_INVALID;
    uint32_t    n_dims    = 0;
    int64_t     ne[4]     = {0, 0, 0, 0};
    const void* data      = nullptr;
};

struct CvecSource {
    std::vector<CvecTensor>                 tensors_vec;
    std::unordered_map<std::string, size_t> by_name;
    std::string                             model_hint;
    bool                                    per_stream_kv    = false;
    bool                                    is_hats          = false;
    uint32_t                                artifact_version = 0;
    std::string                             artifact_semver;

    const std::vector<CvecTensor>& tensors() const { return tensors_vec; }
    const CvecTensor* tensor(const std::string& name) const {
        const auto it = by_name.find(name);
        return it == by_name.end() ? nullptr : &tensors_vec[it->second];
    }
    const void* tensor_data(const CvecTensor& t) const { return t.data; }

    static bool from_gguf(const GgufFile& f, const std::string& path, CvecSource* out,
                          std::string* err) {
        *out = CvecSource{};
        std::string a;
        if (!f.get_str("general.architecture", &a) || a != "controlvector") {
            if (err) *err = "control vector " + path + ": general.architecture is '" + a +
                            "', not 'controlvector' -- this is not a control vector";
            return false;
        }
        (void) f.get_str("controlvector.model_hint", &out->model_hint);
        int64_t ps = 0;
        out->per_stream_kv = f.get_i64("controlvector.per_stream", &ps) && ps != 0;
        out->tensors_vec.reserve(f.tensors().size());
        out->by_name.reserve(f.tensors().size() * 2 + 1);
        for (const GgufTensor& t : f.tensors()) {
            CvecTensor ct{};
            ct.name      = t.name;
            ct.rad_dtype = gguf_to_rad_dtype(t.ggml_type);
            ct.n_dims    = t.n_dims;
            for (uint32_t d = 0; d < t.n_dims && d < 4; ++d) ct.ne[d] = (int64_t) t.ne[d];
            ct.data = f.tensor_data(t);
            out->by_name.emplace(ct.name, out->tensors_vec.size());
            out->tensors_vec.push_back(std::move(ct));
        }
        return true;
    }

    static uint32_t hats_to_rad_dtype(uint16_t dt) {
        switch (dt) {
            case HATS_DTYPE_F32:  return RAD_F32;
            case HATS_DTYPE_F16:  return RAD_F16;
            case HATS_DTYPE_BF16: return RAD_BF16;
            default:              return RAD_DT_INVALID;
        }
    }

    static bool from_hats(const HatsFile& hf, CvecSource* out) {
        *out = CvecSource{};
        out->is_hats          = true;
        out->artifact_version = hf.artifact_version();
        out->artifact_semver  = hf.artifact_semver();
        const Json& m = hf.manifest();
        if (const auto mh = m.find("model_hint"); mh != m.end() && mh->is_string()) {
            out->model_hint = mh->get<std::string>();
        } else if (const auto hfm = m.find("hats_forge"); hfm != m.end() && hfm->is_object()) {
            if (const auto ah = hfm->find("arch_hint"); ah != hfm->end() && ah->is_string())
                out->model_hint = ah->get<std::string>();
        }
        if (const auto ps = m.find("per_stream"); ps != m.end() && ps->is_boolean())
            out->per_stream_kv = ps->get<bool>();
        out->tensors_vec.reserve(hf.tensors().size());
        out->by_name.reserve(hf.tensors().size() * 2 + 1);
        for (const HatsTensorView& t : hf.tensors()) {
            CvecTensor ct{};
            ct.name      = t.name;
            ct.rad_dtype = hats_to_rad_dtype(t.dtype);
            ct.data      = t.data;
            /* .hats stores C-contiguous row-major shape[0..ndim-1]. Convert to fastest-first ne[]:
             *   1D [D]        -> n_dims=1, ne=[D]
             *   2D [R, D]     -> n_dims=2, ne=[D, R]
             *   3D [E, hc, D] -> n_dims=2, ne=[hc*D, E] (exact same memory layout!)
             *   4D            -> reverse dims */
            if (t.ndim == 1) {
                ct.n_dims = 1;
                ct.ne[0]  = (int64_t) t.shape[0];
            } else if (t.ndim == 2) {
                ct.n_dims = 2;
                ct.ne[0]  = (int64_t) t.shape[1];
                ct.ne[1]  = (int64_t) t.shape[0];
            } else if (t.ndim == 3) {
                ct.n_dims = 2;
                ct.ne[0]  = (int64_t) (t.shape[1] * t.shape[2]);
                ct.ne[1]  = (int64_t) t.shape[0];
            } else {
                ct.n_dims = t.ndim;
                for (uint16_t d = 0; d < t.ndim && d < 4; ++d)
                    ct.ne[d] = (int64_t) t.shape[t.ndim - 1 - d];
            }
            out->by_name.emplace(ct.name, out->tensors_vec.size());
            out->tensors_vec.push_back(std::move(ct));
        }
        return true;
    }
};

/* Validate an open container (GGUF or .hats v1.0) and keep its directions. `path` names it in
 * messages; `pj` is the package's JSON/manifest, or its defaults, and `pj_why` why it was refused
 * ("" when it was not). `upload` adds the checks for bytes an admin request brought: plain-decimal
 * tensor names, and lengths that stay finite in f32. */
/* Decode an F32 or F16 direction tensor into `out` (exact via rad_f16_to_f32 for F16). */
bool decode_dir_tensor(const CvecSource& f, const CvecTensor& t, size_t want,
                       std::vector<float>* out) {
    const void* raw = f.tensor_data(t);
    if (!raw) return false;
    if (t.rad_dtype != RAD_F32 && t.rad_dtype != RAD_F16) return false;
    size_t n = 1;
    for (uint32_t d = 0; d < t.n_dims; ++d) {
        if (t.ne[d] <= 0) return false;
        const size_t dim = (size_t) t.ne[d];
        if (n > want / dim) return false;
        n *= dim;
    }
    if (n != want) return false;
    out->resize(n);
    if (t.rad_dtype == RAD_F16) {
        const uint8_t* bytes = static_cast<const uint8_t*>(raw);
        for (size_t i = 0; i < n; ++i) {
            uint16_t bits = 0;
            std::memcpy(&bits, bytes + i * sizeof(bits), sizeof(bits));
            (*out)[i] = rad_f16_to_f32(bits);
        }
    } else {
        std::memcpy(out->data(), raw, n * sizeof(float));
    }
    return true;
}

#ifdef RAD_OMNI_ONLY
/* Decode a `draft.direction.<site>` tensor (F32, F16, or BF16) to finite F32 and pre-scale once
 * by `draft_scale` (trunk scale is NEVER applied to draft_cvec). */
bool decode_draft_dir_f32(const CvecSource& f, const CvecTensor& t, size_t want,
                          float draft_scale, std::vector<float>* out, std::string* why) {
    const void* raw = f.tensor_data(t);
    if (!raw) {
        if (why) *why = t.name + " lies outside the file";
        return false;
    }
    if (t.rad_dtype != RAD_F32 && t.rad_dtype != RAD_F16 && t.rad_dtype != RAD_BF16) {
        if (why) *why = t.name + " must be F32, F16, or BF16";
        return false;
    }
    size_t n = 1;
    for (uint32_t d = 0; d < t.n_dims; ++d) {
        if (t.ne[d] <= 0) {
            if (why) *why = t.name + " has non-positive dimension";
            return false;
        }
        const size_t dim = (size_t) t.ne[d];
        if (n > want / dim) {
            if (why) *why = t.name + " element count overflow";
            return false;
        }
        n *= dim;
    }
    if (n != want) {
        if (why) *why = t.name + " element count mismatch";
        return false;
    }
    out->resize(n);
    const uint8_t* bytes = static_cast<const uint8_t*>(raw);
    for (size_t i = 0; i < n; ++i) {
        float v = 0.0f;
        if (t.rad_dtype == RAD_F32) {
            std::memcpy(&v, bytes + i * sizeof(float), sizeof(float));
        } else if (t.rad_dtype == RAD_F16) {
            uint16_t bits = 0;
            std::memcpy(&bits, bytes + i * sizeof(uint16_t), sizeof(uint16_t));
            v = rad_f16_to_f32(bits);
        } else {
            uint16_t bits = 0;
            std::memcpy(&bits, bytes + i * sizeof(uint16_t), sizeof(uint16_t));
            v = rad_bf16_to_f32(bits);
        }
        if (!std::isfinite(v)) {
            if (why) *why = t.name + " contains non-finite value";
            return false;
        }
        const float sv = v * draft_scale;
        if (!std::isfinite(sv)) {
            if (why) *why = t.name + " overflowed f32 after applying draft_cvec.scale";
            return false;
        }
        (*out)[i] = sv;
    }
    return true;
}
#endif

int read_vector(const CvecSource& f, const std::string& path, const PackageJson& pj,
                const std::string& pj_why, bool upload, const std::string& arch, int64_t n_embd,
                int64_t n_model_layers, const CvecTune& tune, ControlVector* out,
                std::string* err, int64_t n_hc = 1) {
    const auto fail = [err](const std::string& why) {
        if (err) *err = why;
        return RAD_E_INVAL;
    };
    const int64_t hc_max = n_hc > 1 ? n_hc : 1;

    /* The hint is optional, but when a file states one it must be this model's architecture: a
     * direction is a basis vector inferred from that architecture's residual stream.
     * Normalize `qwen4_moe` / `qwen4moe` -> `qwen4exp` to match Checkpoint's arch canonicalization. */
    auto norm_arch = [](const std::string& a) -> std::string {
        if (a == "qwen4_moe" || a == "qwen4moe") return "qwen4exp";
        return a;
    };
    if (!f.model_hint.empty() && !arch.empty() && norm_arch(f.model_hint) != norm_arch(arch))
        return fail("control vector " + path + ": the vector is for architecture '" + f.model_hint +
                    "', this container is '" + arch + "' -- a direction from another model's "
                    "residual basis would move hidden states along a meaningless axis");

    if (!pj_why.empty()) return fail(pj_why);

    /* ---- CAST auto-routing package (mode == "cast") ---- */
    if (pj.mode == CvecMode::Cast) {
        if (pj.condition_layer >= 0 || pj.condition_layer2_set || pj.condition_threshold_set ||
            pj.condition_invert || pj.condition_threshold2_set || pj.condition_invert2_set ||
            pj.condition_has_mu2 ||
            tune.condition_layer || tune.condition_layer2 || tune.condition_threshold ||
            tune.condition_invert || tune.condition_threshold2 || tune.condition_invert2)
            return fail("control vector " + path +
                        ": top-level condition_* fields/overrides are not valid for mode 'cast' "
                        "(configure conditional gating inside auto_refusal)");
        const int R = pj.cast_n_routes;
        const int E = pj.cast_n_experts;
        const int rl = pj.cast_router_layer;
        if (R < 1 || R > kCastMaxRoutes)
            return fail("control vector " + path + ": cast.n_routes must be 1.." +
                        std::to_string(kCastMaxRoutes));
        if (E < 1 || E > kCastMaxExperts)
            return fail("control vector " + path + ": cast.n_experts must be 1.." +
                        std::to_string(kCastMaxExperts));
        if (rl < 1 || rl >= n_model_layers)
            return fail("control vector " + path + ": cast.router_layer outside model layers");
        if ((int) pj.cast_router_bias.size() != R)
            return fail("control vector " + path + ": cast.router_bias length != n_routes");
        if ((int) pj.cast_rmap.size() != R * 3)
            return fail("control vector " + path + ": cast.route_map length != n_routes * 3");
        if (!pj.cast_ttc_route_n.empty() && (int) pj.cast_ttc_route_n.size() != R)
            return fail("control vector " + path + ": cast.ttc_route_n length != n_routes");
        if (!pj.cast_ttc_route_mode.empty() && (int) pj.cast_ttc_route_mode.size() != R)
            return fail("control vector " + path + ": cast.ttc_route_mode length != n_routes");
        if (!pj.cast_route_ctx_required.empty() && (int) pj.cast_route_ctx_required.size() != R)
            return fail("control vector " + path + ": cast.required_ctx_bits length != n_routes");
        if (!pj.cast_route_ctx_forbidden.empty() && (int) pj.cast_route_ctx_forbidden.size() != R)
            return fail("control vector " + path + ": cast.forbidden_ctx_bits length != n_routes");
        for (int r = 0; r < R; ++r) {
            const uint8_t req  = r < (int) pj.cast_route_ctx_required.size()
                                     ? pj.cast_route_ctx_required[(size_t) r] : 0u;
            const uint8_t forb = r < (int) pj.cast_route_ctx_forbidden.size()
                                     ? pj.cast_route_ctx_forbidden[(size_t) r] : 0u;
            if ((req & forb) != 0u)
                return fail("control vector " + path + ": route " + std::to_string(r) +
                            " has overlapping required_ctx_bits and forbidden_ctx_bits");
        }
        for (int32_t e : pj.cast_rmap)
            if (e < -1 || e >= E)
                return fail("control vector " + path + ": cast.route_map expert index out of range");

        const bool kv_per_stream = f.per_stream_kv;

        const CvecTensor* t_mu = f.tensor("router.mu");
        const CvecTensor* t_w  = f.tensor("router.w");
        if (!t_mu || !t_w)
            return fail("control vector " + path + ": CAST package missing router.mu or router.w");
        const bool mu_avg = (t_mu->n_dims == 1 && t_mu->ne[0] == n_embd);
        const bool mu_full = hc_max > 1 && (
            (t_mu->n_dims == 2 && t_mu->ne[0] == n_embd && t_mu->ne[1] == hc_max) ||
            (t_mu->n_dims == 1 && t_mu->ne[0] == hc_max * n_embd));
        if (t_mu->rad_dtype != RAD_F32 || (!mu_avg && !mu_full))
            return fail("control vector " + path + ": router.mu must be F32 [n_embd]" +
                        (hc_max > 1 ? " or F32 [n_embd, hc] / [hc * n_embd]" : ""));
        const bool w_avg = (t_w->n_dims == 2 && t_w->ne[0] == n_embd && t_w->ne[1] == R);
        const bool w_full = hc_max > 1 && (
            (t_w->n_dims == 2 && t_w->ne[0] == n_embd && t_w->ne[1] == hc_max * R) ||
            (t_w->n_dims == 2 && t_w->ne[0] == hc_max * n_embd && t_w->ne[1] == R));
        if (t_w->rad_dtype != RAD_F32 || (!w_avg && !w_full))
            return fail("control vector " + path + ": router.w must be F32 [n_embd, n_routes]" +
                        (hc_max > 1 ? " or F32 [n_embd, hc * n_routes] / [hc * n_embd, n_routes]" : ""));
        if (mu_full != w_full)
            return fail("control vector " + path +
                        ": router.mu and router.w must both be stream-averaged or both full-stream");
        const bool router_full_stream = mu_full;
        const int64_t router_streams  = router_full_stream ? hc_max : 1;
        const int64_t router_w        = router_full_stream ? (hc_max * n_embd) : n_embd;
        const float* d_mu = (const float*) f.tensor_data(*t_mu);
        const float* d_w  = (const float*) f.tensor_data(*t_w);
        if (!d_mu || !d_w)
            return fail("control vector " + path + ": router.mu/router.w outside file");
        for (int64_t i = 0; i < router_w; ++i)
            if (!std::isfinite(d_mu[i]))
                return fail("control vector " + path + ": non-finite value in router.mu");
        for (int64_t i = 0; i < (int64_t) R * router_w; ++i)
            if (!std::isfinite(d_w[i]))
                return fail("control vector " + path + ": non-finite value in router.w");

        const CvecTensor* t_ood        = f.tensor("router.ood_basis");
        const CvecTensor* t_ood_wh     = f.tensor("router.ood_whiten");
        const CvecTensor* t_ood_is     = f.tensor("router.ood_inv_std");
        if (t_ood_wh && t_ood_is)
            return fail("control vector " + path + ": specify only one of router.ood_whiten or router.ood_inv_std");
        const CvecTensor* t_ood_whiten = t_ood_wh ? t_ood_wh : t_ood_is;
        const CvecTensor* t_gate_w     = f.tensor("gate.w");
        const CvecTensor* t_gate_b     = f.tensor("gate.b");
        const CvecTensor* t_gate_mu    = f.tensor("gate.mu");
        const CvecTensor* t_ref_w      = f.tensor("refusal.condition.w");
        const CvecTensor* t_ref_mu     = f.tensor("refusal.condition.mu");
        const CvecTensor* t_ref_w2     = f.tensor("refusal.condition.w2");
        const CvecTensor* t_ref_mu2    = f.tensor("refusal.condition.mu2");
        const int K_gates = (int) pj.cast_token_gates.size();
        const int K_top   = pj.has_top_token_gates ? (int) pj.top_token_gates.size() : 0;
        if (K_gates > 0 && K_top > 0)
            return fail("control vector " + path +
                        ": cannot specify both cast.token_gates and top-level token_gates");
        if (pj.cast_gate_layer_set && K_top > 0)
            return fail("control vector " + path +
                        ": cast.gate_layer cannot be combined with top-level token_gates (use token_gates.gate_layer)");
        if (pj.cast_gate_layer_set && K_gates == 0)
            return fail("control vector " + path +
                        ": cast.gate_layer requires cast.token_gates");
        bool has_gate_dirs = false;
        int64_t tgate_dir_first = -1, tgate_dir_last = -1;
        int64_t ref_dir_first = -1, ref_dir_last = -1, ref_dir_w = 0, ref_n_dir = 0;
        int64_t ref_dir2_w = 0, ref_n_dir2 = 0;

        int64_t n_dir = 0, dir_first = -1, dir_last = -1, cast_w = 0;
        for (const CvecTensor& t : f.tensors()) {
            if (t.name == "router.mu" || t.name == "router.w" || t.name == "router.ood_basis" ||
                t.name == "router.ood_whiten" || t.name == "router.ood_inv_std" ||
                t.name == "gate.w" || t.name == "gate.b")
                continue;
            if (t.name == "gate.mu") {
                if (K_gates <= 0)
                    return fail("control vector " + path + ": gate.mu requires cast.token_gates");
                continue;
            }
            if (t.name == "refusal.condition.w") {
                const bool w_ok = (t.ne[0] == n_embd) || (hc_max > 1 && t.ne[0] == hc_max * n_embd);
                if (t.n_dims != 1 || !w_ok || t.rad_dtype != RAD_F32)
                    return fail("control vector " + path +
                                ": refusal.condition.w must be F32 [n_embd]" +
                                (hc_max > 1 ? " or [hc * n_embd]" : ""));
                continue;
            }
            if (t.name == "refusal.condition.mu" || t.name == "refusal.condition.mu2") {
                if (t.n_dims != 1 || t.ne[0] != n_embd || t.rad_dtype != RAD_F32)
                    return fail("control vector " + path +
                                ": " + t.name + " must be F32 [n_embd]");
                continue;
            }
            if (t.name == "refusal.condition.w2") {
                const bool w_1d_ok = (t.n_dims == 1) &&
                                     ((t.ne[0] == n_embd) || (hc_max > 1 && t.ne[0] == hc_max * n_embd));
                const bool w_2d_ok = (hc_max > 1 && t.n_dims == 2 &&
                                      t.ne[0] == n_embd && t.ne[1] == hc_max);
                if ((!w_1d_ok && !w_2d_ok) || t.rad_dtype != RAD_F32)
                    return fail("control vector " + path +
                                ": refusal.condition.w2 must be F32 [n_embd]" +
                                (hc_max > 1 ? " or [hc * n_embd] / [hc, n_embd]" : ""));
                continue;
            }
            if (t.name.rfind("refusal.dir2.", 0) == 0) {
                const std::string num = t.name.substr(13);
                int64_t layer = -1;
                if (!parse_plain_layer_index(num, &layer))
                    return fail("control vector " + path + ": tensor name '" + t.name +
                                "' does not end in a valid layer number");
                if (layer < 1 || layer >= n_model_layers)
                    return fail("control vector " + path + ": " + t.name + " outside model layers");
                const bool r_1d_bcast = (t.n_dims == 1 && t.ne[0] == n_embd) ||
                                        (t.n_dims == 2 && t.ne[0] == n_embd && t.ne[1] == 1);
                const bool r_1d_ps    = (hc_max > 1 && t.n_dims == 1 && t.ne[0] == hc_max * n_embd);
                const bool r_2d_ps    = (hc_max > 1 && t.n_dims == 2 && t.ne[0] == n_embd && t.ne[1] == hc_max);
                if (t.rad_dtype != RAD_F32 || (!r_1d_bcast && !r_1d_ps && !r_2d_ps))
                    return fail("control vector " + path + ": " + t.name +
                                " must be F32 [n_embd]" +
                                (hc_max > 1 ? " or F32 [hc, n_embd] / [hc * n_embd]" : ""));
                const int64_t eff_w = r_1d_bcast ? n_embd : (hc_max * n_embd);
                if (ref_dir2_w == 0) ref_dir2_w = eff_w;
                else if (eff_w != ref_dir2_w)
                    return fail("control vector " + path + ": " + t.name +
                                " mixes broadcast and per-stream widths");
                ++ref_n_dir2;
                continue;
            }
            if (t.name.rfind("refusal.dir.", 0) == 0) {
                const std::string num = t.name.substr(12);
                int64_t layer = -1;
                if (!parse_plain_layer_index(num, &layer))
                    return fail("control vector " + path + ": tensor name '" + t.name +
                                "' does not end in a valid layer number");
                if (layer < 1 || layer >= n_model_layers)
                    return fail("control vector " + path + ": " + t.name + " outside model layers");
                const bool r_1d_bcast = (t.n_dims == 1 && t.ne[0] == n_embd) ||
                                        (t.n_dims == 2 && t.ne[0] == n_embd && t.ne[1] == 1);
                const bool r_1d_ps    = (hc_max > 1 && t.n_dims == 1 && t.ne[0] == hc_max * n_embd);
                const bool r_2d_ps    = (hc_max > 1 && t.n_dims == 2 && t.ne[0] == n_embd && t.ne[1] == hc_max);
                if (t.rad_dtype != RAD_F32 || (!r_1d_bcast && !r_1d_ps && !r_2d_ps))
                    return fail("control vector " + path + ": " + t.name +
                                " must be F32 [n_embd]" +
                                (hc_max > 1 ? " or F32 [hc, n_embd] / [hc * n_embd]" : ""));
                const int64_t eff_w = r_1d_bcast ? n_embd : (hc_max * n_embd);
                if (ref_dir_w == 0) ref_dir_w = eff_w;
                else if (eff_w != ref_dir_w)
                    return fail("control vector " + path + ": " + t.name +
                                " mixes broadcast and per-stream widths");
                if (ref_dir_first < 0 || layer < ref_dir_first) ref_dir_first = layer;
                if (layer > ref_dir_last) ref_dir_last = layer;
                ++ref_n_dir;
                continue;
            }
            if (t.name == "tgate.mu" || t.name == "tgate.c") {
                if (!pj.has_top_token_gates)
                    return fail("control vector " + path + ": " + t.name + " requires top-level 'token_gates' in JSON");
                continue;
            }
            if (t.name.rfind("tgate.dir.", 0) == 0) {
                if (!pj.has_top_token_gates)
                    return fail("control vector " + path + ": " + t.name + " requires top-level 'token_gates' in JSON");
                const std::string rest = t.name.substr(10);
                int64_t layer = -1;
                if (!rest.empty() && rest[0] == 'g') {
                    const size_t dot = rest.find('.');
                    if (dot != std::string::npos && dot > 1) {
                        int64_t gi = -1;
                        try {
                            gi = std::stoll(rest.substr(1, dot - 1));
                            layer = std::stoll(rest.substr(dot + 1));
                        } catch (...) { gi = -1; layer = -1; }
                        if (gi < 0 || gi >= K_top)
                            return fail("control vector " + path + ": " + t.name + " gate index out of range");
                    }
                } else {
                    try { layer = std::stoll(rest); } catch (...) { layer = -1; }
                }
                if (layer < 1 || layer >= n_model_layers)
                    return fail("control vector " + path + ": " + t.name + " outside model layers");
                if (tgate_dir_first < 0 || layer < tgate_dir_first) tgate_dir_first = layer;
                if (layer > tgate_dir_last) tgate_dir_last = layer;
                continue;
            }
            if (t.name.rfind("target_proj.", 0) == 0) {
                const std::string num = t.name.substr(12);
                int64_t layer = -1;
                try { layer = std::stoll(num); } catch (...) { layer = -1; }
                if (layer < 1 || layer >= n_model_layers)
                    return fail("control vector " + path + ": " + t.name + " outside model layers");
                if (t.rad_dtype != RAD_F32)
                    return fail("control vector " + path + ": " + t.name + " must be F32");
                const bool ok_1d = (t.n_dims == 1 && t.ne[0] == E);
                const bool ok_2d = (t.n_dims == 2 && (t.ne[0] == 1 || (hc_max > 1 && t.ne[0] == hc_max)) && t.ne[1] == E);
                if (!ok_1d && !ok_2d)
                    return fail("control vector " + path + ": " + t.name + " must be F32 [n_experts] or [1|hc, n_experts]");
                continue;
            }
            if (t.name.rfind("gate.dir.", 0) == 0) {
                if (K_gates <= 0)
                    return fail("control vector " + path + ": " + t.name + " requires cast.token_gates");
                const std::string num = t.name.substr(9);
                int64_t layer = -1;
                try { layer = std::stoll(num); } catch (...) { layer = -1; }
                if (layer < 1 || layer >= n_model_layers)
                    return fail("control vector " + path + ": " + t.name + " outside model layers");
                const bool g_bcast  = (t.ne[0] == n_embd) &&
                                      ((t.n_dims == 2 && t.ne[1] == K_gates) || (t.n_dims == 1 && K_gates == 1));
                const bool g_ps_our = (hc_max > 1 && t.ne[0] == hc_max * n_embd) &&
                                      ((t.n_dims == 2 && t.ne[1] == K_gates) || (t.n_dims == 1 && K_gates == 1));
                const bool g_ps_c0  = (hc_max > 1 && t.n_dims == 2 && t.ne[0] == n_embd &&
                                       t.ne[1] == hc_max * K_gates);
                if (t.rad_dtype != RAD_F32 || (!g_bcast && !g_ps_our && !g_ps_c0))
                    return fail("control vector " + path + ": " + t.name + " must be F32 [width, K]");
                has_gate_dirs = true;
                continue;
            }
#ifdef RAD_OMNI_ONLY
            if (t.name.rfind("draft.direction.", 0) == 0) {
                if (!pj.has_draft_cvec)
                    return fail("control vector " + path + ": " + t.name +
                                " requires a 'draft_cvec' manifest section");
                const std::string num = t.name.substr(16);
                int64_t site = -1;
                if (!parse_plain_layer_index(num, &site))
                    return fail("control vector " + path + ": tensor name '" + t.name +
                                "' does not end in a valid site index");
                if (site != pj.draft_cvec_n_layers)
                    return fail("control vector " + path + ": " + t.name +
                                " site " + std::to_string(site) +
                                " outside Phase 2A sel_h site " +
                                std::to_string(pj.draft_cvec_n_layers));
                const int E_d = pj.draft_cvec_n_experts;
                const bool shape_ok =
                    (t.n_dims == 2 && t.ne[0] == n_embd && t.ne[1] == E_d) ||
                    (t.n_dims == 1 && E_d == 1 && t.ne[0] == n_embd);
                if (!shape_ok ||
                    (t.rad_dtype != RAD_F32 && t.rad_dtype != RAD_F16 && t.rad_dtype != RAD_BF16))
                    return fail("control vector " + path + ": " + t.name +
                                " must be F32/F16/BF16 [n_experts, n_embd]");
                continue;
            }
#endif
            if (t.name.rfind("direction.", 0) != 0)
                return fail("control vector " + path + ": unexpected tensor '" + t.name + "'");
            const std::string num = t.name.substr(10);
            int64_t layer = -1;
            try { layer = std::stoll(num); } catch (...) { layer = -1; }
            if (layer < 1 || layer >= n_model_layers)
                return fail("control vector " + path + ": " + t.name + " outside model layers");
            const bool is_bcast  = (t.n_dims == 2 && t.ne[0] == n_embd && t.ne[1] == E);
            const bool is_ps_our = (hc_max > 1 && t.n_dims == 2 && t.ne[0] == hc_max * n_embd && t.ne[1] == E);
            const bool is_ps_c0  = (hc_max > 1 && t.n_dims == 2 && t.ne[0] == n_embd && t.ne[1] == hc_max * E);
            if ((t.rad_dtype != RAD_F32 && t.rad_dtype != RAD_F16) ||
                (!is_bcast && !is_ps_our && !is_ps_c0))
                return fail("control vector " + path + ": " + t.name +
                            " must be F32 or F16 [n_embd, n_experts]" +
                            (hc_max > 1 ? ", [hc * n_embd, n_experts], or [n_embd, hc * n_experts]" : ""));
            const int64_t eff_w = is_bcast ? n_embd : (hc_max * n_embd);
            if (cast_w == 0) cast_w = eff_w;
            else if (eff_w != cast_w)
                return fail("control vector " + path + ": " + t.name +
                            " width mixes broadcast [n_embd] and per-stream [hc * n_embd]");
            if (dir_first < 0 || layer < dir_first) dir_first = layer;
            if (layer > dir_last) dir_last = layer;
            ++n_dir;
        }
        if (n_dir == 0) return fail("control vector " + path + ": no direction.<l> tensors");
        if (kv_per_stream && hc_max > 1 && cast_w == n_embd)
            return fail("control vector " + path +
                        ": controlvector.per_stream=1 requires per-stream direction.<l> tensors");
        const int64_t cast_streams = (cast_w == n_embd) ? 1 : hc_max;
        int first = pj.last < 0 ? (int) dir_first : pj.first;
        int last  = pj.last < 0 ? (int) dir_last  : pj.last;
        if (tune.first) first = *tune.first;
        if (tune.last)  last  = *tune.last;
        const float scale = tune.strength ? *tune.strength : pj.scale;
        if (first < 1 || last < first || last >= n_model_layers)
            return fail("control vector " + path + ": invalid CAST layer_range");
        if (scale == 0.0f || !std::isfinite(scale))
            return fail("control vector " + path + ": invalid CAST scale");

        /* Optional OOD basis and whitening validation. */
        int ood_raw_rank = 0;
        int ood_pad_rank = 0;
        float ood_tau = std::isfinite(pj.cast_ood_max_dist) ? std::max(0.0f, pj.cast_ood_max_dist) : 0.0f;
        std::vector<float> ood_whiten_vec;
        if (t_ood_whiten) {
            const bool wh_1d = (t_ood_whiten->n_dims == 1 && t_ood_whiten->ne[0] == router_w);
            const bool wh_2d = router_full_stream &&
                               (t_ood_whiten->n_dims == 2 && t_ood_whiten->ne[0] == n_embd &&
                                t_ood_whiten->ne[1] == hc_max);
            if (t_ood_whiten->rad_dtype != RAD_F32 || (!wh_1d && !wh_2d))
                return fail("control vector " + path + ": " + t_ood_whiten->name +
                            " must be F32 [" + std::to_string(router_w) + "]" +
                            (router_full_stream ? " or F32 [n_embd, hc]" : ""));
            const float* wp = (const float*) f.tensor_data(*t_ood_whiten);
            if (!wp)
                return fail("control vector " + path + ": " + t_ood_whiten->name + " outside file");
            ood_whiten_vec.resize((size_t) router_w);
            for (int64_t i = 0; i < router_w; ++i) {
                if (!std::isfinite(wp[i]) || wp[i] <= 0.0f)
                    return fail("control vector " + path + ": " + t_ood_whiten->name +
                                " entries must be finite and > 0");
                ood_whiten_vec[(size_t) i] = wp[i];
            }
        }
        const int ood_whiten_mode = pj.cast_has_ood_whiten_mode
                                        ? pj.cast_ood_whiten_mode
                                        : (!ood_whiten_vec.empty() ? 1 : 0);
        if (ood_whiten_mode > 0 && ood_whiten_vec.empty())
            return fail("control vector " + path +
                        ": cast.ood_whiten_mode requires router.ood_whiten / router.ood_inv_std");
        if (t_ood) {
            const auto ood_dt = t_ood->rad_dtype;
            int64_t parsed_ood_rank = 0;
            if (t_ood->n_dims == 2 && t_ood->ne[0] == router_w &&
                t_ood->ne[1] >= 1 && t_ood->ne[1] <= kCastMaxOodRank) {
                parsed_ood_rank = t_ood->ne[1];
            } else if (router_full_stream && t_ood->n_dims == 2 && t_ood->ne[0] == n_embd &&
                       t_ood->ne[1] >= hc_max && (t_ood->ne[1] % hc_max) == 0 &&
                       (t_ood->ne[1] / hc_max) <= kCastMaxOodRank) {
                parsed_ood_rank = t_ood->ne[1] / hc_max;
            }
            if ((ood_dt != RAD_F32 && ood_dt != RAD_F16) || parsed_ood_rank <= 0)
                return fail("control vector " + path + ": router.ood_basis must be F32/F16 [" +
                            std::to_string(router_w) + ", 1.." +
                            std::to_string(kCastMaxOodRank) + "]");
            if (!f.tensor_data(*t_ood))
                return fail("control vector " + path + ": router.ood_basis outside file");
            if (ood_tau > 0.0f || ood_whiten_mode > 0) {
                ood_raw_rank = (int) parsed_ood_rank;
                ood_pad_rank = cast_ood_code_to_rank(cast_ood_rank_to_code(ood_raw_rank));
            }
        }
        const bool ood_active = (ood_pad_rank > 0) || (ood_whiten_mode > 0);

        /* Optional token gates validation (either cast.token_gates or top-level token_gates). */
        int E_total = E;
        int cast_gl = rl;
        if (pj.cast_gate_layer_set) {
            if (pj.cast_gate_layer < 1 || pj.cast_gate_layer >= n_model_layers)
                return fail("control vector " + path + ": cast.gate_layer out of range");
            if (pj.cast_gate_layer != rl && pj.cast_gate_layer > 1023)
                return fail("control vector " + path +
                            ": cast.gate_layer exceeds 10-bit wire packing limit (1023)");
            cast_gl = (int) pj.cast_gate_layer;
        }
        bool gate_mu_full_stream = false;
        if (K_gates > 0) {
            if (!t_gate_w)
                return fail("control vector " + path + ": cast.token_gates requires tensor gate.w");
            const auto gw_dt = t_gate_w->rad_dtype;
            const bool gw_ok = (t_gate_w->n_dims == 2 && t_gate_w->ne[0] == n_embd && t_gate_w->ne[1] == K_gates) ||
                               (t_gate_w->n_dims == 1 && K_gates == 1 && t_gate_w->ne[0] == n_embd);
            if ((gw_dt != RAD_F32 && gw_dt != RAD_F16) || !gw_ok || !f.tensor_data(*t_gate_w))
                return fail("control vector " + path + ": gate.w must be F32/F16 [n_embd, K]");
            if (t_gate_b) {
                if (t_gate_b->rad_dtype != RAD_F32 || t_gate_b->n_dims != 1 ||
                    t_gate_b->ne[0] != K_gates || !f.tensor_data(*t_gate_b))
                    return fail("control vector " + path + ": gate.b must be F32 [K]");
            }
            if (t_gate_mu) {
                const auto gmu_dt = t_gate_mu->rad_dtype;
                const bool gmu_1d = (t_gate_mu->n_dims == 1 && t_gate_mu->ne[0] == n_embd);
                const bool gmu_ps_1d = (hc_max > 1 && t_gate_mu->n_dims == 1 && t_gate_mu->ne[0] == hc_max * n_embd);
                const bool gmu_ps_2d = (hc_max > 1 && t_gate_mu->n_dims == 2 &&
                                        t_gate_mu->ne[0] == n_embd && t_gate_mu->ne[1] == hc_max);
                if ((gmu_dt != RAD_F32 && gmu_dt != RAD_F16) || (!gmu_1d && !gmu_ps_1d && !gmu_ps_2d) ||
                    !f.tensor_data(*t_gate_mu))
                    return fail("control vector " + path + ": gate.mu must be F32/F16 [n_embd]" +
                                (hc_max > 1 ? ", [hc * n_embd], or [n_embd, hc]" : ""));
                gate_mu_full_stream = gmu_ps_1d || gmu_ps_2d;
            } else if (cast_gl != rl) {
                return fail("control vector " + path +
                            ": cast.gate_layer (" + std::to_string(cast_gl) +
                            ") != cast.router_layer (" + std::to_string(rl) +
                            ") requires tensor 'gate.mu' centered at gate_layer");
            }
            if (has_gate_dirs) {
                if (E + K_gates > kCastMaxExperts)
                    return fail("control vector " + path + ": n_experts + n_gates exceeds " +
                                std::to_string(kCastMaxExperts));
                E_total = E + K_gates;
            }
        }

        int tg_gate_layer = rl;
        int tg_first_min = first, tg_last_max = last;
        std::vector<int> tg_g_first, tg_g_last;
        bool tg_full_stream = false;
        int64_t tg_probe_w = n_embd;
        std::vector<float> tg_mu_f32, tg_c_f32;
        if (K_top > 0) {
            if (E + K_top > kCastMaxExperts)
                return fail("control vector " + path + ": n_experts + token_gates exceeds " +
                            std::to_string(kCastMaxExperts));
            if (!std::isfinite(pj.tgate_scale) || pj.tgate_scale == 0.0f)
                return fail("control vector " + path + ": token_gates.scale must be finite and non-zero");
            const int default_gl = pj.has_tgate_gate_layer ? pj.tgate_gate_layer : rl;
            if (default_gl < 1 || default_gl >= n_model_layers)
                return fail("control vector " + path + ": token_gates.gate_layer out of range");
            if (default_gl != rl && default_gl > 1023)
                return fail("control vector " + path +
                            ": token_gates.gate_layer exceeds 10-bit wire packing limit (1023)");
            tg_gate_layer = -1;
            const int def_first = pj.tgate_last >= 0 ? pj.tgate_first : (tgate_dir_first >= 0 ? (int) tgate_dir_first : first);
            const int def_last  = pj.tgate_last >= 0 ? pj.tgate_last  : (tgate_dir_last >= 0  ? (int) tgate_dir_last  : last);
            tg_g_first.resize((size_t) K_top);
            tg_g_last.resize((size_t) K_top);
            for (int g = 0; g < K_top; ++g) {
                const auto& sp = pj.top_token_gates[(size_t) g];
                const int gl = sp.has_gate_layer ? sp.gate_layer : default_gl;
                if (gl < 1 || gl >= n_model_layers)
                    return fail("control vector " + path + ": gate '" + sp.name + "' gate_layer out of range");
                if (gl != rl && gl > 1023)
                    return fail("control vector " + path + ": gate '" + sp.name +
                                "' gate_layer exceeds 10-bit wire packing limit (1023)");
                if (tg_gate_layer < 0) tg_gate_layer = gl;
                else if (gl != tg_gate_layer)
                    return fail("control vector " + path + ": all token_gates must share one gate_layer");
                const int gf = sp.has_layer_range ? sp.first : def_first;
                const int glast = sp.has_layer_range ? sp.last : def_last;
                if (gf < 1 || glast < gf || glast >= n_model_layers)
                    return fail("control vector " + path + ": gate '" + sp.name + "' invalid layer_range");
                if (gl > glast)
                    return fail("control vector " + path + ": gate '" + sp.name + "' gate_layer (" +
                                std::to_string(gl) + ") > layer_range last (" +
                                std::to_string(glast) + "): gate would steer 0 layers");
                tg_g_first[(size_t) g] = gf;
                tg_g_last[(size_t) g]  = glast;
                if (gf < tg_first_min) tg_first_min = gf;
                if (glast > tg_last_max) tg_last_max = glast;
                if (!std::isfinite(sp.tau_lo) || !std::isfinite(sp.tau_hi) ||
                    !std::isfinite(sp.scale) || !std::isfinite(sp.sign))
                    return fail("control vector " + path + ": gate '" + sp.name + "' has non-finite parameter");
                if (sp.tau_hi < sp.tau_lo)
                    return fail("control vector " + path + ": gate '" + sp.name + "' has tau_hi < tau_lo");
                if (sp.phase_mask < 0 || sp.phase_mask > 7)
                    return fail("control vector " + path + ": gate '" + sp.name + "' phase_mask must be in 0..7");
                if (sp.has_pid && (sp.gamma < 0.0f || sp.gamma > 1.0f || sp.i_max < 0.0f || sp.u_max < 0.0f))
                    return fail("control vector " + path + ": gate '" + sp.name + "' invalid PID parameters");
            }
            const CvecTensor* t_tmu = f.tensor("tgate.mu");
            const CvecTensor* t_tc  = f.tensor("tgate.c");
            if (!t_tmu || !t_tc)
                return fail("control vector " + path + ": token_gates requires 'tgate.mu' and 'tgate.c' tensors");
            auto match_tg_probe = [&](const CvecTensor* t, bool* is_full) -> bool {
                if (t->rad_dtype != RAD_F32) return false;
                const bool full_c0  = hc_max > 1 && t->n_dims == 2 && t->ne[0] == n_embd && t->ne[1] == hc_max * K_top;
                const bool full_our = hc_max > 1 && ((t->n_dims == 2 && t->ne[0] == hc_max * n_embd && t->ne[1] == K_top) ||
                                                     (t->n_dims == 1 && K_top == 1 && t->ne[0] == hc_max * n_embd));
                const bool avg_2d   = (t->n_dims == 2 && t->ne[0] == n_embd && t->ne[1] == K_top) ||
                                      (t->n_dims == 1 && K_top == 1 && t->ne[0] == n_embd);
                if (full_c0 || full_our) { *is_full = true; return true; }
                if (avg_2d)              { *is_full = false; return true; }
                return false;
            };
            bool mu_full = false, c_full = false;
            if (!match_tg_probe(t_tmu, &mu_full) || !match_tg_probe(t_tc, &c_full) || mu_full != c_full)
                return fail("control vector " + path + ": tgate.mu and tgate.c must be F32 [n_embd, hc*K], [hc*n_embd, K], or [n_embd, K]");
            tg_full_stream = mu_full;
            tg_probe_w = tg_full_stream ? (hc_max * n_embd) : n_embd;
            const float* mup = (const float*) f.tensor_data(*t_tmu);
            const float* cp  = (const float*) f.tensor_data(*t_tc);
            if (!mup || !cp)
                return fail("control vector " + path + ": tgate.mu / tgate.c lie outside the file");
            tg_mu_f32.resize((size_t)(K_top * tg_probe_w));
            tg_c_f32.resize((size_t)(K_top * tg_probe_w));
            for (int g = 0; g < K_top; ++g) {
                double norm2 = 0.0;
                for (int64_t j = 0; j < tg_probe_w; ++j) {
                    const float mv = mup[(size_t)(g * tg_probe_w + j)];
                    const float cv_ = cp[(size_t)(g * tg_probe_w + j)];
                    if (!std::isfinite(mv))
                        return fail("control vector " + path + ": non-finite tgate.mu");
                    if (!std::isfinite(cv_))
                        return fail("control vector " + path + ": non-finite tgate.c");
                    tg_mu_f32[(size_t)(g * tg_probe_w + j)] = mv;
                    tg_c_f32[(size_t)(g * tg_probe_w + j)]  = cv_;
                    norm2 += (double) cv_ * (double) cv_;
                }
                const double norm = std::sqrt(norm2);
                if (norm <= 1e-12)
                    return fail("control vector " + path + ": tgate.c gate " + std::to_string(g) + " has zero norm");
                if (std::fabs(norm - 1.0) > 1e-3) {
                    const double inv_n = 1.0 / norm;
                    bool finite = std::isfinite(inv_n);
                    for (int64_t j = 0; j < tg_probe_w; ++j) {
                        const float v = (float)((double) tg_c_f32[(size_t)(g * tg_probe_w + j)] * inv_n);
                        tg_c_f32[(size_t)(g * tg_probe_w + j)] = v;
                        finite = finite && std::isfinite(v);
                    }
                    if (!finite)
                        return fail("control vector " + path + ": tgate.c gate " + std::to_string(g) +
                                    " has a length f32 cannot normalise");
                }
            }
            E_total = E + K_top;
        }

        /* Validate per-expert steering geometry metadata. */
        std::vector<int32_t> expert_modes((size_t) E_total, pj.cast_default_inject_mode);
        if (!pj.cast_expert_inject_mode.empty()) {
            if ((int) pj.cast_expert_inject_mode.size() != E)
                return fail("control vector " + path + ": cast.expert_inject_mode length != n_experts");
            for (int e = 0; e < E; ++e) expert_modes[(size_t) e] = pj.cast_expert_inject_mode[(size_t) e];
        }
        if (!pj.cast_target_proj_per_expert.empty() && (int) pj.cast_target_proj_per_expert.size() != E)
            return fail("control vector " + path + ": cast.target_proj array length != n_experts");
        if (!pj.cast_expert_has_proj.empty() && (int) pj.cast_expert_has_proj.size() != E)
            return fail("control vector " + path + ": cast.expert_target_proj length != n_experts");
        if (!pj.cast_expert_has_cos.empty() && (int) pj.cast_expert_has_cos.size() != E)
            return fail("control vector " + path + ": cast.expert_target_cos length != n_experts");
        for (int e = 0; e < E; ++e) {
            const bool has_cos = (size_t) e < pj.cast_expert_has_cos.size() && pj.cast_expert_has_cos[(size_t) e];
            if (expert_modes[(size_t) e] == kCastInjectClampedNormPreserving && has_cos)
                expert_modes[(size_t) e] = kCastInjectClampedNormCos;
            if ((expert_modes[(size_t) e] == kCastInjectClampedNormCos ||
                 expert_modes[(size_t) e] == kCastInjectGeodesicCos) && !has_cos)
                return fail("control vector " + path + ": expert " + std::to_string(e) +
                            (expert_modes[(size_t) e] == kCastInjectGeodesicCos
                                 ? " geodesic_cos requires expert_target_cos"
                                 : " clamped_norm_cos requires expert_target_cos"));
            if (expert_modes[(size_t) e] == kCastInjectGeodesicCos &&
                (size_t) e < pj.cast_expert_targets.size()) {
                for (float tv : pj.cast_expert_targets[(size_t) e]) {
                    if (!is_valid_geodesic_cos(tv))
                        return fail("control vector " + path + ": expert " + std::to_string(e) +
                                    " geodesic_cos target_cos must be finite in (-1, 1)");
                }
            }
        }
        for (int g = 0; g < K_top; ++g)
            expert_modes[(size_t)(E + g)] = pj.top_token_gates[(size_t) g].inject_mode;
        bool has_steer_geom = false;
        for (int e = 0; e < E_total; ++e)
            if (expert_modes[(size_t) e] != kCastInjectAdditive) has_steer_geom = true;

        const int cast_first_eff = (K_top > 0) ? tg_first_min : first;
        const int cast_last_eff  = (K_top > 0) ? tg_last_max  : last;

        out->n_embd = n_embd;
        out->n_layers = n_model_layers;
        out->n_dirs = n_dir;
        out->dir_streams = 1;
        out->first = cast_first_eff;
        out->last = cast_last_eff;
        out->user_scale = scale;
        out->mode = CvecMode::Cast;
        out->path = path;
        out->dir.assign((size_t)(n_model_layers * n_embd), 0.0f);
        out->scales.assign((size_t)n_model_layers, 0.0f);
        out->norms.assign((size_t)n_model_layers, 0.0f);

        out->cast_loaded = true;
        out->cast_router_layer = rl;
        out->cast_n_routes = R;
        out->cast_n_experts = E_total;
        out->cast_dir_streams = cast_streams;
        out->cast_router_streams = router_streams;
        out->cast_router_full_stream = router_full_stream;
        out->cast_first = cast_first_eff;
        out->cast_last = cast_last_eff;
        out->cast_think_after = (pj.tgate_think_after >= 0 && pj.cast_think_after == 24)
                                    ? pj.tgate_think_after
                                    : pj.cast_think_after;
        out->cast_think_ramp_start = pj.cast_think_ramp_start >= 0 ? pj.cast_think_ramp_start : out->cast_think_after;
        out->cast_think_ramp_end   = pj.cast_think_ramp_end >= 0 ? pj.cast_think_ramp_end : out->cast_think_ramp_start;
        if (out->cast_think_ramp_end < out->cast_think_ramp_start)
            out->cast_think_ramp_end = out->cast_think_ramp_start;
        if (!std::isfinite(pj.cast_prefill_out_boost) || pj.cast_prefill_out_boost <= 0.0f ||
            pj.cast_prefill_out_boost > 4.0f)
            return fail("control vector " + path + ": cast.prefill_out_boost must be in (0, 4]");
        out->cast_prefill_out_boost = pj.cast_prefill_out_boost;
        out->cast_prefill_suffix_k = pj.cast_prefill_suffix_k;
        out->cast_reroute_on_think_close = pj.cast_reroute_on_think_close;
        out->cast_per_token_route = pj.cast_per_token_route;
        out->cast_suppress_steer_on_tools = pj.cast_suppress_steer_on_tools;
        out->cast_suspend_in_code_fences = pj.cast_suspend_in_code_fences;
        out->cast_cognitive_softshield_path = pj.cast_cognitive_softshield_path;
        out->cast_min_margin = pj.cast_min_margin;
        out->cast_soft_margin = std::isfinite(pj.cast_soft_margin) ? std::max(0.0f, pj.cast_soft_margin) : 0.0f;
        out->cast_top2_min_score = std::isfinite(pj.cast_top2_min_score) ? std::max(0.0f, pj.cast_top2_min_score) : 0.0f;
        out->cast_route_names = pj.cast_route_names;
        out->cast_expert_names = pj.cast_expert_names;
        if (!pj.cast_routes_sampling.empty()) {
            if ((int)pj.cast_routes_sampling.size() > R) {
                return fail("control vector " + path + ": routes[] length exceeds cast.n_routes");
            }
            std::vector<HatsRouteSampling> rs((size_t)R);
            std::vector<bool> seen((size_t)R, false);
            bool any_rs = false;
            for (size_t ri = 0; ri < pj.cast_routes_sampling.size(); ++ri) {
                const auto& entry = pj.cast_routes_sampling[ri];
                int target = (int)ri;
                if (!entry.name.empty() && !out->cast_route_names.empty()) {
                    target = -1;
                    for (int r = 0; r < R && r < (int)out->cast_route_names.size(); ++r) {
                        if (out->cast_route_names[(size_t)r] == entry.name) {
                            target = r;
                            break;
                        }
                    }
                    if (target < 0) {
                        return fail("control vector " + path + ": routes[" + std::to_string(ri) +
                                    "] references unknown route name '" + entry.name + "'");
                    }
                }
                if (target < 0 || target >= R) {
                    return fail("control vector " + path + ": routes[" + std::to_string(ri) +
                                "] index out of range");
                }
                if (seen[(size_t)target]) {
                    return fail("control vector " + path + ": duplicate routes[] entry for route " +
                                std::to_string(target));
                }
                seen[(size_t)target] = true;
                rs[(size_t)target] = entry.sampling;
                if (entry.sampling.any()) any_rs = true;
            }
            if (any_rs) out->cast_route_sampling = std::move(rs);
        }
        out->cast_rmap = pj.cast_rmap;
        out->cast_has_steer_geom = has_steer_geom;
        out->cast_expert_inject_mode = expert_modes;
        out->cast_ood_rank = ood_pad_rank;
        out->cast_ood_raw_rank = ood_raw_rank;
        out->cast_ood_max_dist = ood_active ? ood_tau : 0.0f;
        out->cast_ood_whiten_mode = ood_whiten_mode;
        out->cast_post_tool_token = pj.cast_post_tool_token;
        out->cast_gate_layer = (K_top > 0) ? tg_gate_layer : (K_gates > 0 ? cast_gl : rl);
        out->cast_gate_full_stream = (K_top > 0) ? tg_full_stream : false;
        out->cast_gate_per_gate_mu = (K_top > 0);

        /* Router table: [mu (router_w), W[0..R-1] (R * router_w), bias[0..R-1] (R), compat_bits[0..R-1] (R)]
         * plus optional [tau_ood (1), U_ood (ood_pad_rank * router_w), inv_std (ood_whiten_mode > 0 ? router_w : 0)]. */
        const size_t base_rtbl = (size_t)((1 + R) * router_w + 2 * R);
        const size_t ood_extra = ood_active
            ? (size_t)(1 + ood_pad_rank * router_w + (ood_whiten_mode > 0 ? router_w : 0))
            : 0u;
        const size_t full_rtbl = base_rtbl + ood_extra;
        out->cast_router_data.assign(full_rtbl, 0.0f);
        std::memcpy(out->cast_router_data.data(), d_mu, (size_t)router_w * sizeof(float));
        std::memcpy(out->cast_router_data.data() + router_w, d_w, (size_t)(R * router_w) * sizeof(float));
        std::memcpy(out->cast_router_data.data() + (1 + R) * router_w,
                    pj.cast_router_bias.data(), (size_t)R * sizeof(float));
        if (ood_active) {
            out->cast_router_data[base_rtbl] = ood_tau;
            if (ood_pad_rank > 0 && t_ood) {
                float* u_dst = out->cast_router_data.data() + base_rtbl + 1;
                const int64_t n_copy = (int64_t) ood_raw_rank * router_w;
                if (t_ood->rad_dtype == RAD_F32) {
                    std::memcpy(u_dst, f.tensor_data(*t_ood), (size_t) n_copy * sizeof(float));
                } else {
                    const uint16_t* src16 = (const uint16_t*) f.tensor_data(*t_ood);
                    for (int64_t i = 0; i < n_copy; ++i) u_dst[i] = rad_f16_to_f32(src16[i]);
                }
            }
            if (ood_whiten_mode > 0 && !ood_whiten_vec.empty()) {
                float* w_dst = out->cast_router_data.data() + base_rtbl + 1 + (size_t) ood_pad_rank * (size_t) router_w;
                std::memcpy(w_dst, ood_whiten_vec.data(), (size_t) router_w * sizeof(float));
            }
        }

        /* Expert table: [n_layers, E_total, cast_w] pre-scaled by `scale`, zero outside [first, last]. */
        out->cast_dir_data.assign((size_t)(n_model_layers * E_total * cast_w), 0.0f);
        int64_t gate_dir_in_range_last = -1;
        for (int64_t l = first; l <= last; ++l) {
            const CvecTensor* t = f.tensor("direction." + std::to_string(l));
            if (!t)
                return fail("control vector " + path + ": missing direction." + std::to_string(l));
            std::vector<float> drow;
            if (!decode_dir_tensor(f, *t, (size_t)(E * cast_w), &drow))
                return fail("control vector " + path + ": direction." + std::to_string(l) + " outside file");
            const float* src = drow.data();
            float* dst = out->cast_dir_data.data() + (size_t)(l * E_total * cast_w);
            for (int64_t i = 0; i < E * cast_w; ++i) {
                if (!std::isfinite(src[i]))
                    return fail("control vector " + path + ": direction." + std::to_string(l) +
                                " has a non-finite element");
                dst[i] = src[i] * scale;
            }
            if (has_gate_dirs) {
                if (const CvecTensor* tg = f.tensor("gate.dir." + std::to_string(l))) {
                    const int64_t tg_eff_w =
                        (hc_max > 1 && tg->n_dims == 2 && tg->ne[0] == n_embd && tg->ne[1] == hc_max * K_gates)
                            ? (hc_max * n_embd)
                            : tg->ne[0];
                    if (tg_eff_w != cast_w)
                        return fail("control vector " + path + ": gate.dir." + std::to_string(l) + " width mismatch");
                    const float* gsrc = (const float*) f.tensor_data(*tg);
                    if (!gsrc) return fail("control vector " + path + ": gate.dir." + std::to_string(l) + " outside file");
                    float* gdst = dst + (size_t)(E * cast_w);
                    for (int64_t i = 0; i < K_gates * cast_w; ++i) gdst[i] = gsrc[i] * scale;
                    if (l > gate_dir_in_range_last) gate_dir_in_range_last = l;
                }
            }
            out->scales[(size_t)l] = 1.0f;
            out->norms[(size_t)l] = 1.0f;
        }
        /* Load top-level token_gates directions (tgate.dir.<l> / tgate.dir.g<g>.<l>) into virtual experts E..E+K_top-1. */
        if (K_top > 0) {
            for (int64_t l = cast_first_eff; l <= cast_last_eff; ++l) {
                const CvecTensor* td = f.tensor("tgate.dir." + std::to_string(l));
                const float* combined_src = nullptr;
                int64_t combined_w = 0;
                if (td) {
                    const bool td_bcast  = (td->ne[0] == n_embd) &&
                                           ((td->n_dims == 2 && td->ne[1] == K_top) || (td->n_dims == 1 && K_top == 1));
                    const bool td_ps_our = (hc_max > 1 && td->ne[0] == hc_max * n_embd) &&
                                           ((td->n_dims == 2 && td->ne[1] == K_top) || (td->n_dims == 1 && K_top == 1));
                    const bool td_ps_c0  = (hc_max > 1 && td->n_dims == 2 && td->ne[0] == n_embd &&
                                            td->ne[1] == hc_max * K_top);
                    if (td->rad_dtype != RAD_F32 || (!td_bcast && !td_ps_our && !td_ps_c0))
                        return fail("control vector " + path + ": " + td->name + " invalid shape/dtype");
                    combined_w = td_bcast ? n_embd : (hc_max * n_embd);
                    combined_src = (const float*) f.tensor_data(*td);
                    if (!combined_src)
                        return fail("control vector " + path + ": " + td->name + " outside file");
                }
                for (int g = 0; g < K_top; ++g) {
                    if (l < tg_g_first[(size_t) g] || l > tg_g_last[(size_t) g]) continue;
                    const CvecTensor* pg = f.tensor("tgate.dir.g" + std::to_string(g) + "." + std::to_string(l));
                    const float* src = nullptr;
                    int64_t src_w = 0;
                    std::string tname;
                    if (pg) {
                        const bool pg_bcast  = (pg->n_dims == 1 && pg->ne[0] == n_embd);
                        const bool pg_ps_our = (hc_max > 1 && pg->n_dims == 1 && pg->ne[0] == hc_max * n_embd);
                        const bool pg_ps_c0  = (hc_max > 1 && pg->n_dims == 2 && pg->ne[0] == n_embd && pg->ne[1] == hc_max);
                        if (pg->rad_dtype != RAD_F32 || (!pg_bcast && !pg_ps_our && !pg_ps_c0))
                            return fail("control vector " + path + ": " + pg->name + " invalid shape/dtype");
                        src_w = pg_bcast ? n_embd : (hc_max * n_embd);
                        src = (const float*) f.tensor_data(*pg);
                        tname = pg->name;
                        if (!src)
                            return fail("control vector " + path + ": " + tname + " outside file");
                    } else if (combined_src) {
                        src = combined_src + (size_t)(g * combined_w);
                        src_w = combined_w;
                        tname = td->name;
                    } else {
                        return fail("control vector " + path + ": token_gates layer_range includes layer " +
                                    std::to_string(l) + ", which has no tgate.dir." + std::to_string(l));
                    }
                    if (src_w != cast_w && !(src_w == n_embd && cast_streams > 1))
                        return fail("control vector " + path + ": " + tname + " width mismatch");
                    const float dir_scale = pj.tgate_scale * (pj.top_token_gates[(size_t) g].scale < 0.0f ? -1.0f : 1.0f);
                    float* dst = out->cast_dir_data.data() + (size_t)((l * E_total + (E + g)) * cast_w);
                    if (src_w == cast_w) {
                        for (int64_t i = 0; i < cast_w; ++i) {
                            if (!std::isfinite(src[i]))
                                return fail("control vector " + path + ": " + tname + " has a non-finite element");
                            dst[i] = src[i] * dir_scale;
                        }
                    } else {
                        for (int64_t s = 0; s < cast_streams; ++s) {
                            for (int64_t i = 0; i < n_embd; ++i) {
                                if (!std::isfinite(src[i]))
                                    return fail("control vector " + path + ": " + tname + " has a non-finite element");
                                dst[s * n_embd + i] = src[i] * dir_scale;
                            }
                        }
                    }
                    out->scales[(size_t) l] = 1.0f;
                    out->norms[(size_t) l]  = 1.0f;
                }
            }
        }

        /* Per-layer x per-stream target_proj/target_cos + extended rmap packing when steering geometry is active. */
        if (has_steer_geom) {
            out->cast_target_proj.assign((size_t)(n_model_layers * E_total * cast_streams), 0.0f);
            for (int64_t l = 0; l < n_model_layers; ++l) {
                for (int e = 0; e < E; ++e) {
                    float tv = pj.cast_target_proj_scalar_set ? pj.cast_target_proj_scalar : 0.0f;
                    if (!pj.cast_target_proj_per_expert.empty())
                        tv = pj.cast_target_proj_per_expert[(size_t) e];
                    const bool has_et = ((size_t) e < pj.cast_expert_has_proj.size() && pj.cast_expert_has_proj[(size_t) e]) ||
                                        ((size_t) e < pj.cast_expert_has_cos.size() && pj.cast_expert_has_cos[(size_t) e]);
                    if (has_et && l >= first && l <= last) {
                        bool ok = true;
                        std::string twhy;
                        tv = resolve_layer_target(pj.cast_expert_targets[(size_t) e], l,
                                                  first, last, n_model_layers,
                                                  "control vector " + path + ": expert " + std::to_string(e) + " target",
                                                  &twhy, &ok);
                        if (!ok) return fail(twhy);
                    }
                    for (int64_t s = 0; s < cast_streams; ++s)
                        out->cast_target_proj[(size_t)((l * E_total + e) * cast_streams + s)] = tv;
                }
                for (int g = 0; g < K_top; ++g) {
                    const auto& sp = pj.top_token_gates[(size_t) g];
                    const int sm = sp.inject_mode;
                    if ((sm == kCastInjectClampedNormPreserving || sm == kCastInjectClampedNormCos ||
                         sm == kCastInjectGeodesicCos) &&
                        l >= tg_g_first[(size_t) g] && l <= tg_g_last[(size_t) g]) {
                        bool ok = true;
                        std::string twhy;
                        const float tv = resolve_layer_target(sp.target_vals, l,
                                                              tg_g_first[(size_t) g], tg_g_last[(size_t) g],
                                                              n_model_layers,
                                                              "control vector " + path + ": gate '" + sp.name + "' target",
                                                              &twhy, &ok);
                        if (!ok) return fail(twhy);
                        for (int64_t s = 0; s < cast_streams; ++s)
                            out->cast_target_proj[(size_t)((l * E_total + (E + g)) * cast_streams + s)] = tv;
                    }
                }
                if (const CvecTensor* tp = f.tensor("target_proj." + std::to_string(l))) {
                    const float* tsrc = (const float*) f.tensor_data(*tp);
                    if (!tsrc)
                        return fail("control vector " + path + ": target_proj." + std::to_string(l) + " outside file");
                    auto check_tp_val = [&](int e, float tv) -> bool {
                        if (!std::isfinite(tv)) return false;
                        if (expert_modes[(size_t) e] == kCastInjectGeodesicCos && !is_valid_geodesic_cos(tv))
                            return false;
                        if (expert_modes[(size_t) e] == kCastInjectClampedNormCos && (tv < -1.0f || tv > 1.0f))
                            return false;
                        return true;
                    };
                    if (tp->n_dims == 1 || tp->ne[0] == 1) {
                        for (int e = 0; e < E; ++e) {
                            if (!check_tp_val(e, tsrc[e]))
                                return fail("control vector " + path + ": target_proj." + std::to_string(l) +
                                            " invalid target value for expert " + std::to_string(e));
                            for (int64_t s = 0; s < cast_streams; ++s)
                                out->cast_target_proj[(size_t)((l * E_total + e) * cast_streams + s)] = tsrc[e];
                        }
                    } else if (tp->ne[0] == cast_streams) {
                        for (int e = 0; e < E; ++e)
                            for (int64_t s = 0; s < cast_streams; ++s) {
                                const float tv = tsrc[(size_t)(e * cast_streams + s)];
                                if (!check_tp_val(e, tv))
                                    return fail("control vector " + path + ": target_proj." + std::to_string(l) +
                                                " invalid target value for expert " + std::to_string(e));
                                out->cast_target_proj[(size_t)((l * E_total + e) * cast_streams + s)] = tv;
                            }
                    } else {
                        return fail("control vector " + path + ": target_proj." + std::to_string(l) +
                                    " stream count mismatch");
                    }
                }
            }
            /* Append [inject_mode[0..E_total-1], float_bits(target_proj[n_layers, E_total, cast_streams])] to cast_rmap. */
            out->cast_rmap.reserve((size_t)(R * 3 + E_total) + out->cast_target_proj.size());
            for (int e = 0; e < E_total; ++e) out->cast_rmap.push_back(expert_modes[(size_t) e]);
            for (float tv : out->cast_target_proj) out->cast_rmap.push_back(f32_to_i32_bits(tv));
        }

        /* Pack commit-only Leaky-PID or top-level soft-ramp token gates if configured. */
        if (K_gates > 0) {
            out->cast_gates.reserve((size_t) K_gates);
            const float* gb = t_gate_b ? (const float*) f.tensor_data(*t_gate_b) : nullptr;
            for (int k = 0; k < K_gates; ++k) {
                CastTokenGateConfig g = pj.cast_token_gates[(size_t) k].cfg;
                const std::string& ename = pj.cast_token_gates[(size_t) k].expert_name;
                if (!ename.empty()) {
                    int found_e = -1;
                    for (int e = 0; e < (int) out->cast_expert_names.size() && e < E; ++e)
                        if (out->cast_expert_names[(size_t) e] == ename) { found_e = e; break; }
                    if (found_e < 0)
                        return fail("control vector " + path + ": token_gates[" + std::to_string(k) +
                                    "] unknown expert '" + ename + "'");
                    g.expert_idx = found_e;
                }
                if (g.expert_idx < 0 && has_gate_dirs) g.expert_idx = E + k;
                if (g.expert_idx < -1 || g.expert_idx >= E_total)
                    return fail("control vector " + path + ": token_gates[" + std::to_string(k) +
                                "] expert_idx out of range");
                if (g.expert_idx >= 0 && cast_gl > cast_last_eff)
                    return fail("control vector " + path + ": cast.token_gates[" + std::to_string(k) +
                                "] gate_layer (" + std::to_string(cast_gl) +
                                ") > layer_range last (" + std::to_string(cast_last_eff) +
                                "): gate would steer 0 layers");
                if (has_gate_dirs && g.expert_idx >= E &&
                    (gate_dir_in_range_last < 0 || cast_gl > gate_dir_in_range_last))
                    return fail("control vector " + path + ": cast.token_gates[" + std::to_string(k) +
                                "] gate_layer (" + std::to_string(cast_gl) +
                                ") > max active-range gate.dir layer (" +
                                std::to_string(gate_dir_in_range_last) + "): gate would steer 0 layers");
                if (gb) g.bias = gb[k];
                if (!std::isfinite(g.gamma) || g.gamma < 0.0f || g.gamma > 1.0f)
                    return fail("control vector " + path + ": token_gates[" + std::to_string(k) +
                                "] gamma must be in [0, 1]");
                if (!std::isfinite(g.i_max) || g.i_max < 0.0f || !std::isfinite(g.u_max) || g.u_max < 0.0f)
                    return fail("control vector " + path + ": token_gates[" + std::to_string(k) +
                                "] i_max and u_max must be >= 0");
                out->cast_gates.push_back(g);
            }
            std::vector<float> gw_f32((size_t)(K_gates * n_embd), 0.0f);
            if (t_gate_w->rad_dtype == RAD_F32) {
                std::memcpy(gw_f32.data(), f.tensor_data(*t_gate_w), gw_f32.size() * sizeof(float));
            } else {
                const uint16_t* src16 = (const uint16_t*) f.tensor_data(*t_gate_w);
                for (size_t i = 0; i < gw_f32.size(); ++i) gw_f32[i] = rad_f16_to_f32(src16[i]);
            }
            std::vector<float> gate_mu((size_t) n_embd, 0.0f);
            const float* gate_mu_ptr = d_mu;
            if (t_gate_mu) {
                const int64_t raw_w = gate_mu_full_stream ? (hc_max * n_embd) : n_embd;
                std::vector<float> raw_gmu((size_t) raw_w, 0.0f);
                if (t_gate_mu->rad_dtype == RAD_F32) {
                    std::memcpy(raw_gmu.data(), f.tensor_data(*t_gate_mu), raw_gmu.size() * sizeof(float));
                } else {
                    const uint16_t* src16 = (const uint16_t*) f.tensor_data(*t_gate_mu);
                    for (size_t i = 0; i < raw_gmu.size(); ++i) raw_gmu[i] = rad_f16_to_f32(src16[i]);
                }
                for (float v : raw_gmu) {
                    if (!std::isfinite(v))
                        return fail("control vector " + path + ": gate.mu has a non-finite element");
                }
                if (gate_mu_full_stream) {
                    const double inv_hc = 1.0 / (double) hc_max;
                    for (int64_t j = 0; j < n_embd; ++j) {
                        double acc = 0.0;
                        for (int64_t s = 0; s < hc_max; ++s) acc += (double) raw_gmu[(size_t)(s * n_embd + j)];
                        gate_mu[(size_t) j] = (float) (acc * inv_hc);
                    }
                } else {
                    gate_mu = std::move(raw_gmu);
                }
                gate_mu_ptr = gate_mu.data();
            } else if (router_full_stream) {
                const double inv_hc = 1.0 / (double) hc_max;
                for (int64_t j = 0; j < n_embd; ++j) {
                    double acc = 0.0;
                    for (int64_t s = 0; s < hc_max; ++s) acc += (double) d_mu[s * n_embd + j];
                    gate_mu[(size_t) j] = (float) (acc * inv_hc);
                }
                gate_mu_ptr = gate_mu.data();
            }
            cast_pack_gate_table(out->cast_gates, cast_gl, n_embd,
                                 gate_mu_ptr, gw_f32.data(),
                                 kCastMaxTokenGates, &out->cast_gate_tbl);
        } else if (K_top > 0) {
            out->cast_gates.reserve((size_t) K_top);
            for (int g = 0; g < K_top; ++g) {
                const auto& sp = pj.top_token_gates[(size_t) g];
                CastTokenGateConfig cfg{};
                cfg.soft_ramp   = true;
                cfg.threshold   = sp.tau_lo;
                cfg.tau_hi      = sp.tau_hi;
                cfg.sign        = sp.sign;
                cfg.scale       = std::fabs(sp.scale);
                cfg.bias        = 0.0f;
                /* Map Code-000 phase_mask (bits 0..2 = think_early/think_late/output) -> internal bits 2..4. */
                cfg.phase_mask  = ((uint32_t)(sp.phase_mask & 0x7)) << 2;
                cfg.expert_idx  = E + g;
                cfg.inject_mode = sp.inject_mode;
                cfg.target_proj = (!sp.target_vals.empty()) ? sp.target_vals[0] : 0.0f;
                if (sp.has_pid) {
                    cfg.kp    = sp.kp;
                    cfg.ki    = sp.ki;
                    cfg.kd    = sp.kd;
                    cfg.gamma = sp.gamma;
                    cfg.i_max = sp.i_max;
                    cfg.u_max = sp.u_max;
                } else {
                    cfg.kp    = 1.0f;
                    cfg.ki    = 0.0f;
                    cfg.kd    = 0.0f;
                    cfg.gamma = 0.0f;
                    cfg.i_max = 0.0f;
                    cfg.u_max = 1.0f;
                }
                out->cast_gates.push_back(cfg);
            }
            cast_pack_gate_table(out->cast_gates, tg_gate_layer, n_embd,
                                 tg_mu_f32.data(), tg_c_f32.data(),
                                 kCastMaxTokenGates, &out->cast_gate_tbl,
                                 tg_full_stream, /*per_gate_mu=*/true, hc_max);
        }

        /* Precompute pairwise top-2 compatibility bitmask (0..65535 exact in fp32) once at load. */
        std::vector<uint32_t> compat_mask((size_t)R, 0u);
        if (pj.cast_top2_compat_set) {
            auto resolve_end = [&](const PackageJson::CompatEnd& e) -> int {
                if (e.idx >= 0) return e.idx < R ? e.idx : -1;
                for (int r = 0; r < R && r < (int)out->cast_route_names.size(); ++r)
                    if (out->cast_route_names[(size_t)r] == e.name) return r;
                return -1;
            };
            for (const auto& pr : pj.cast_top2_compat) {
                const int ra = resolve_end(pr.first);
                const int rb = resolve_end(pr.second);
                if (ra < 0 || rb < 0)
                    return fail("control vector " + path + ": cast.top2_compat references unknown route");
                if (ra != rb) {
                    compat_mask[(size_t)ra] |= (1u << rb);
                    compat_mask[(size_t)rb] |= (1u << ra);
                }
            }
        } else if (out->cast_top2_min_score > 0.0f) {
            std::vector<double> norm2((size_t)E, 0.0);
            for (int64_t l = first; l <= last; ++l) {
                for (int e = 0; e < E; ++e) {
                    const float* p = out->cast_dir_data.data() + (size_t)((l * E_total + e) * cast_w);
                    double s = 0.0;
                    for (int64_t j = 0; j < cast_w; ++j) s += (double)p[j] * (double)p[j];
                    norm2[(size_t)e] += s;
                }
            }
            auto out_expert = [&](int r) -> int {
                const int e0 = out->cast_rmap[(size_t)(r * 3 + 0)];
                const int e1 = out->cast_rmap[(size_t)(r * 3 + 1)];
                const int e2 = out->cast_rmap[(size_t)(r * 3 + 2)];
                if (e0 < 0 && e1 < 0 && e2 < 0) return -1;  /* neutral_strict / Stock route */
                if (e2 >= 0 && e2 < E) return e2;
                if (e1 >= 0 && e1 < E) return e1;
                if (e0 >= 0 && e0 < E) return e0;
                return -1;
            };
            for (int a = 0; a < R; ++a) {
                const int ea = out_expert(a);
                if (ea < 0 || norm2[(size_t)ea] <= 0.0) continue;
                for (int b = a + 1; b < R; ++b) {
                    const int eb = out_expert(b);
                    if (eb < 0 || eb == ea || norm2[(size_t)eb] <= 0.0) continue;
                    double dot = 0.0;
                    for (int64_t l = first; l <= last; ++l) {
                        const float* pa = out->cast_dir_data.data() + (size_t)((l * E_total + ea) * cast_w);
                        const float* pb = out->cast_dir_data.data() + (size_t)((l * E_total + eb) * cast_w);
                        for (int64_t j = 0; j < cast_w; ++j) dot += (double)pa[j] * (double)pb[j];
                    }
                    const double cos_ab = dot / std::sqrt(norm2[(size_t)ea] * norm2[(size_t)eb]);
                    if (std::fabs(cos_ab) < 0.22) {
                        compat_mask[(size_t)a] |= (1u << b);
                        compat_mask[(size_t)b] |= (1u << a);
                    }
                }
            }
        }
        /* Pack optional 4-bit per-route turn-context eligibility masks into bits 16..23 of
         * compat_dst[r] (exact 24-bit integer in f32: [forb(4) | req(4) | compat_mask(16)]).
         * When all masks are 0, compat_dst[r] is 100% bit-exact identical to legacy bundles. */
        bool any_ctx_mask = false;
        std::vector<uint8_t> req_ctx((size_t) R, 0u);
        std::vector<uint8_t> forb_ctx((size_t) R, 0u);
        for (int r = 0; r < R; ++r) {
            if (r < (int) pj.cast_route_ctx_required.size())
                req_ctx[(size_t) r] = pj.cast_route_ctx_required[(size_t) r] & kCastTurnCtxMask;
            if (r < (int) pj.cast_route_ctx_forbidden.size())
                forb_ctx[(size_t) r] = pj.cast_route_ctx_forbidden[(size_t) r] & kCastTurnCtxMask;
            if (req_ctx[(size_t) r] != 0u || forb_ctx[(size_t) r] != 0u) any_ctx_mask = true;
        }
        out->cast_has_route_ctx_masks = any_ctx_mask;
        if (any_ctx_mask) {
            out->cast_route_ctx_required  = req_ctx;
            out->cast_route_ctx_forbidden = forb_ctx;
        }
        /* Factorized dual-slot routing (THINK_ROUTE + OUTPUT_ROUTE), strictly opt-in. */
        if (pj.cast_factorized_output_route && pj.cast_per_token_route) {
            return fail("control vector " + path +
                        ": cast.factorized_output_route cannot be combined with cast.per_token_route");
        }
        out->cast_factorized_output_route = pj.cast_factorized_output_route;
        out->cast_output_min_margin       = pj.cast_output_min_margin;
        out->cast_think_route_mask        = 0u;
        out->cast_output_route_mask       = 0u;
        if (out->cast_factorized_output_route || pj.cast_think_routes_set || pj.cast_output_routes_set) {
            auto resolve_route_end = [&](const PackageJson::CompatEnd& e) -> int {
                if (e.idx >= 0) return e.idx < R ? e.idx : -1;
                if (e.name.empty()) return -1;
                for (int r = 0; r < R && r < (int) out->cast_route_names.size(); ++r)
                    if (out->cast_route_names[(size_t) r] == e.name) return r;
                return -1;
            };
            if (pj.cast_think_routes_set) {
                for (const auto& e : pj.cast_think_routes) {
                    const int ri = resolve_route_end(e);
                    if (ri < 0)
                        return fail("control vector " + path + ": cast.think_routes references unknown route");
                    out->cast_think_route_mask |= (uint16_t)(1u << (unsigned) ri);
                }
            }
            if (pj.cast_output_routes_set) {
                for (const auto& e : pj.cast_output_routes) {
                    const int ri = resolve_route_end(e);
                    if (ri < 0)
                        return fail("control vector " + path + ": cast.output_routes references unknown route");
                    if (req_ctx[(size_t) ri] != 0u)
                        return fail("control vector " + path +
                                    ": cast.output_routes entry requires non-zero turn-context bits "
                                    "(OUTPUT head runs with ctx_bits=0)");
                    out->cast_output_route_mask |= (uint16_t)(1u << (unsigned) ri);
                }
            }
            if (out->cast_factorized_output_route) {
                const uint16_t all_mask = (R >= 16) ? 0xFFFFu : (uint16_t)((1u << (unsigned) R) - 1u);
                if (!pj.cast_think_routes_set) {
                    uint16_t tm = 0u;
                    for (int r = 0; r < R; ++r) {
                        const int e0 = out->cast_rmap[(size_t)(r * 3 + 0)];
                        const int e1 = out->cast_rmap[(size_t)(r * 3 + 1)];
                        const int e2 = out->cast_rmap[(size_t)(r * 3 + 2)];
                        /* Exclude OUTPUT-only routes (e0<0 && e1<0 && e2>=0) so prose_en/prose_de
                         * never displace <think> cognitive routes in the THINK head! */
                        if (e0 >= 0 || e1 >= 0 || e2 < 0)
                            tm |= (uint16_t)(1u << (unsigned) r);
                    }
                    out->cast_think_route_mask = (tm != 0u) ? tm : all_mask;
                }
                if (!pj.cast_output_routes_set) {
                    uint16_t om = 0u;
                    for (int r = 0; r < R; ++r) {
                        /* Default OUTPUT head competes all base routes (required_ctx_bits == 0)
                         * so prose_en/prose_de must still beat reason/neutral/agentic by margin,
                         * while multi-turn-only tool routes never hijack OUTPUT. */
                        if (req_ctx[(size_t) r] == 0u)
                            om |= (uint16_t)(1u << (unsigned) r);
                    }
                    out->cast_output_route_mask = (om != 0u) ? om : all_mask;
                }
            }
        }
        float* compat_dst = out->cast_router_data.data() + (size_t)((1 + R) * router_w + R);
        for (int r = 0; r < R; ++r) {
            const uint32_t packed = (compat_mask[(size_t) r] & 0xFFFFu) |
                                    ((uint32_t) req_ctx[(size_t) r] << 16) |
                                    ((uint32_t) forb_ctx[(size_t) r] << 20);
            compat_dst[r] = (float) packed;
        }
        uint64_t ch = fnv("cast", 4);
        ch = fnv(out->cast_router_data.data(), out->cast_router_data.size() * sizeof(float), ch);
        ch = fnv(out->cast_dir_data.data(), out->cast_dir_data.size() * sizeof(float), ch);
        ch = fnv(out->cast_rmap.data(), out->cast_rmap.size() * sizeof(int32_t), ch);
        if (out->cast_dir_streams > 1)
            ch = fnv(&out->cast_dir_streams, sizeof(out->cast_dir_streams), ch);
        if (out->cast_router_full_stream)
            ch = fnv(&out->cast_router_streams, sizeof(out->cast_router_streams), ch);
        if (out->cast_think_ramp_start != out->cast_think_after ||
            out->cast_think_ramp_end != out->cast_think_after ||
            out->cast_prefill_out_boost != 1.0f || out->cast_reroute_on_think_close ||
            out->cast_per_token_route || out->cast_soft_margin > 0.0f ||
            out->cast_top2_min_score > 0.0f) {
            ch = fnv(&out->cast_think_ramp_start, sizeof(out->cast_think_ramp_start), ch);
            ch = fnv(&out->cast_think_ramp_end, sizeof(out->cast_think_ramp_end), ch);
            ch = fnv(&out->cast_prefill_out_boost, sizeof(out->cast_prefill_out_boost), ch);
            const uint8_t rr = (out->cast_reroute_on_think_close ? 1 : 0) |
                               (out->cast_per_token_route ? 2 : 0);
            ch = fnv(&rr, sizeof(rr), ch);
            ch = fnv(&out->cast_soft_margin, sizeof(out->cast_soft_margin), ch);
            if (out->cast_top2_min_score > 0.0f)
                ch = fnv(&out->cast_top2_min_score, sizeof(out->cast_top2_min_score), ch);
        }
        if (out->cast_has_steer_geom) {
            const uint8_t sg = 1;
            ch = fnv(&sg, sizeof(sg), ch);
        }
        if (out->has_cast_ood()) {
            ch = fnv(&out->cast_ood_rank, sizeof(out->cast_ood_rank), ch);
            if (out->cast_ood_whiten_mode > 0)
                ch = fnv(&out->cast_ood_whiten_mode, sizeof(out->cast_ood_whiten_mode), ch);
        }
        if (out->has_cast_gates()) {
            ch = fnv(out->cast_gate_tbl.data(), out->cast_gate_tbl.size() * sizeof(float), ch);
            if (out->cast_gate_layer >= 1 && out->cast_gate_layer != out->cast_router_layer)
                ch = fnv(&out->cast_gate_layer, sizeof(out->cast_gate_layer), ch);
        }
        if (out->cast_post_tool_token >= 0) {
            ch = fnv(&out->cast_post_tool_token, sizeof(out->cast_post_tool_token), ch);
            if (out->cast_suppress_steer_on_tools) {
                RAD_INFO("control vector %s: cast.post_tool_token (%d) is configured alongside "
                         "cast.suppress_steer_on_tools=true (active under default --hats-tools-neutral off; "
                         "only suppressed if --hats-tools-neutral on is explicitly enabled)",
                         path.c_str(), out->cast_post_tool_token);
            }
        }
        if (out->cast_prefill_suffix_k > 0)
            ch = fnv(&out->cast_prefill_suffix_k, sizeof(out->cast_prefill_suffix_k), ch);
        if (out->cast_suppress_steer_on_tools || out->cast_suspend_in_code_fences) {
            const uint8_t gf = (out->cast_suppress_steer_on_tools ? 1 : 0) |
                               (out->cast_suspend_in_code_fences ? 2 : 0);
            ch = fnv(&gf, sizeof(gf), ch);
        }
        if (out->cast_has_route_ctx_masks || out->cast_factorized_output_route) {
            const uint8_t p2 = (out->cast_has_route_ctx_masks ? 1 : 0) |
                               (out->cast_factorized_output_route ? 2 : 0);
            ch = fnv(&p2, sizeof(p2), ch);
            if (out->cast_factorized_output_route) {
                ch = fnv(&out->cast_think_route_mask, sizeof(out->cast_think_route_mask), ch);
                ch = fnv(&out->cast_output_route_mask, sizeof(out->cast_output_route_mask), ch);
                if (out->cast_output_min_margin >= 0.0f)
                    ch = fnv(&out->cast_output_min_margin, sizeof(out->cast_output_min_margin), ch);
            }
        }
        /* Server-side router-coupled TTC branch counts: touches zero KV/hidden state, so it
         * deliberately leaves cast_salt (prefix-cache identity) unchanged. */
        out->cast_ttc_route_n = pj.cast_ttc_route_n;
        out->cast_ttc_route_mode = pj.cast_ttc_route_mode;
        /* Stage-2 zero-KV </think> sampler exit: pure sampler logit bias, touches zero KV state,
         * so it deliberately leaves cast_salt (prefix-cache identity) unchanged. */
        auto finalize_think_exit = [&](CastThinkExitConfig* te, bool pid_full_set,
                                       const std::string& pfx) -> int {
            if (!pid_full_set &&
                te->pid_gate_index >= 0 &&
                (size_t) te->pid_gate_index < out->cast_gates.size()) {
                const float umax = out->cast_gates[(size_t) te->pid_gate_index].u_max;
                if (std::isfinite(umax) && umax > te->pid_threshold)
                    te->pid_full = umax;
            }
#ifdef RAD_OMNI_ONLY
            if (te->loop_steer_expert >= E_total) {
                return fail("control vector " + path + ": " + pfx + ".loop_steer_expert (" +
                            std::to_string(te->loop_steer_expert) + ") out of range [0, " +
                            std::to_string(E_total) + ")");
            }
#endif
            te->sanitize();
            return RAD_OK;
        };
        out->cast_think_exit = pj.cast_think_exit;
        RAD_TRY(finalize_think_exit(&out->cast_think_exit, pj.cast_think_exit_pid_full_set,
                                    "cast.think_exit"));
        out->cast_think_exit_by_effort.clear();
        for (const auto& kv : pj.cast_think_exit_by_effort) {
            CastThinkExitConfig ec = kv.second;
            const auto fit = pj.cast_think_exit_effort_pid_full_set.find(kv.first);
            const bool pset = (fit != pj.cast_think_exit_effort_pid_full_set.end()) && fit->second;
            RAD_TRY(finalize_think_exit(&ec, pset, "cast.think_exit_by_effort." + kv.first));
            out->cast_think_exit_by_effort[kv.first] = ec;
        }
        /* Built-in auto_refusal inside a single .hats CAST bundle (OMNI_HATS_FORMAT_SPEC §3.4):
         * wires conditional directional projection into out->dir / out->scales / out->condition_*
         * so loading ONE .hats file in `auto` mode runs BOTH conditional refusal mitigation AND
         * routed CAST expert steering with zero external sidecar and zero ABI 46 break. */
        if (pj.auto_refusal_enabled) {
            if (ref_n_dir == 0)
                return fail("control vector " + path +
                            ": auto_refusal.enabled=true requires refusal.dir.<l> tensors");
            const int ar_cond = pj.auto_refusal_cond_layer >= 1 ? pj.auto_refusal_cond_layer : rl;
            if (ar_cond < 1 || ar_cond >= n_model_layers)
                return fail("control vector " + path + ": auto_refusal.condition_layer out of range");
            const int ar_first = pj.auto_refusal_first >= 1 ? pj.auto_refusal_first : (int) ref_dir_first;
            const int ar_last  = pj.auto_refusal_last  >= 1 ? pj.auto_refusal_last  : (int) ref_dir_last;
            if (ar_first < 1 || ar_last < ar_first || ar_last >= n_model_layers)
                return fail("control vector " + path + ": invalid auto_refusal layer range");
            const float ar_scale = pj.auto_refusal_scale;
            if (!(ar_scale > 0.0f) || !std::isfinite(ar_scale))
                return fail("control vector " + path + ": auto_refusal.scale must be finite and > 0");
            const int64_t ref_streams = (ref_dir_w == n_embd) ? 1 : hc_max;
            out->dir_streams = ref_streams;
            out->dir.assign((size_t)(n_model_layers * ref_dir_w), 0.0f);
            out->scales.assign((size_t)n_model_layers, 0.0f);
            out->norms.assign((size_t)n_model_layers, 0.0f);
            for (int64_t l = ar_first; l <= ar_last; ++l) {
                const CvecTensor* rt = f.tensor("refusal.dir." + std::to_string(l));
                if (!rt)
                    return fail("control vector " + path + ": auto_refusal missing refusal.dir." +
                                std::to_string(l));
                const float* d = (const float*) f.tensor_data(*rt);
                if (!d)
                    return fail("control vector " + path + ": " + rt->name + " lies outside the file");
                std::vector<double> snorm((size_t) ref_streams, 0.0);
                double max_norm = 0.0;
                for (int64_t s = 0; s < ref_streams; ++s) {
                    double nn = 0.0;
                    for (int64_t i = 0; i < n_embd; ++i) {
                        const double v = (double) d[(size_t)(s * n_embd + i)];
                        nn += v * v;
                    }
                    snorm[(size_t) s] = std::sqrt(nn);
                    if (!std::isfinite(snorm[(size_t) s]))
                        return fail("control vector " + path + ": " + rt->name + " has non-finite norm");
                    if (snorm[(size_t) s] > max_norm) max_norm = snorm[(size_t) s];
                }
                if (!(max_norm > 0.0) || !std::isfinite(max_norm))
                    return fail("control vector " + path + ": " + rt->name + " has zero norm");
                float* dst = &out->dir[(size_t)(l * ref_dir_w)];
                for (int64_t s = 0; s < ref_streams; ++s) {
                    const double ns = snorm[(size_t) s];
                    if (ns == 0.0) {
                        std::memset(dst + s * n_embd, 0, (size_t) n_embd * sizeof(float));
                        continue;
                    }
                    const float inv = (ref_streams == 1)
                        ? (float)(1.0 / max_norm)
                        : (float)(std::sqrt(ns / max_norm) / ns);
                    bool finite = std::isfinite(inv) && std::isfinite((float) max_norm) &&
                                  std::isfinite((float) max_norm * ar_scale);
                    for (int64_t i = 0; i < n_embd; ++i) {
                        dst[s * n_embd + i] = d[(size_t)(s * n_embd + i)] * inv;
                        finite = finite && std::isfinite(dst[s * n_embd + i]);
                    }
                    if (!finite)
                        return fail("control vector " + path + ": " + rt->name +
                                    " has a length this format's f32 cannot normalise");
                }
                out->norms[(size_t) l]  = (float) max_norm;
                out->scales[(size_t) l] = (float) max_norm * ar_scale;
            }
            /* Extract stream-averaged unit probe direction refusal.condition.w (or refusal.dir.<ar_cond>). */
            const CvecTensor* probe_src = t_ref_w ? t_ref_w : f.tensor("refusal.dir." + std::to_string(ar_cond));
            if (!probe_src)
                return fail("control vector " + path +
                            ": auto_refusal requires refusal.condition.w or refusal.dir." +
                            std::to_string(ar_cond));
            const float* psrc = (const float*) f.tensor_data(*probe_src);
            if (!psrc)
                return fail("control vector " + path + ": " + probe_src->name + " outside file");
            const int64_t ps_cnt =
                (hc_max > 1 && (probe_src->ne[0] == hc_max * n_embd ||
                                (probe_src->n_dims == 2 && probe_src->ne[0] == n_embd &&
                                 probe_src->ne[1] == hc_max)))
                    ? hc_max
                    : 1;
            std::vector<float> cw((size_t) n_embd, 0.0f);
            double nn = 0.0;
            const double inv_s = 1.0 / (double) ps_cnt;
            for (int64_t j = 0; j < n_embd; ++j) {
                double acc = 0.0;
                for (int64_t s = 0; s < ps_cnt; ++s) acc += (double) psrc[s * n_embd + j];
                const double v = acc * inv_s;
                cw[(size_t) j] = (float) v;
                nn += v * v;
            }
            const double pnorm = std::sqrt(nn);
            if (!(pnorm > 0.0) || !std::isfinite(pnorm))
                return fail("control vector " + path + ": refusal.condition.w has zero/non-finite norm");
            const float inv_pn = (float)(1.0 / pnorm);
            if (!std::isfinite(inv_pn))
                return fail("control vector " + path + ": refusal.condition.w cannot be normalised in f32");
            for (int64_t j = 0; j < n_embd; ++j) {
                cw[(size_t) j] *= inv_pn;
                if (!std::isfinite(cw[(size_t) j]))
                    return fail("control vector " + path + ": refusal.condition.w cannot be normalised in f32");
            }

            out->condition_mu.assign((size_t) n_embd, 0.0f);
            out->condition_has_mu = false;
            if (t_ref_mu) {
                const float* mu_src = (const float*) f.tensor_data(*t_ref_mu);
                if (!mu_src)
                    return fail("control vector " + path + ": refusal.condition.mu outside file");
                for (int64_t j = 0; j < n_embd; ++j) {
                    if (!std::isfinite(mu_src[j]))
                        return fail("control vector " + path + ": non-finite refusal.condition.mu");
                    out->condition_mu[(size_t) j] = mu_src[j];
                }
                out->condition_has_mu = true;
            } else if (pj.auto_refusal_has_mu) {
                return fail("control vector " + path +
                            ": auto_refusal.has_mu=true requires tensor refusal.condition.mu");
            }
            const int ar_rank = (pj.auto_refusal_rank > 0)
                                    ? pj.auto_refusal_rank
                                    : (ref_n_dir2 > 0 ? 2 : 1);
            if (ar_rank == 1 && ref_n_dir2 > 0)
                return fail("control vector " + path +
                            ": auto_refusal.rank=1 conflicts with present refusal.dir2.<l> tensors");
            if (ar_rank == 2 && ref_n_dir2 == 0)
                return fail("control vector " + path +
                            ": auto_refusal.rank=2 requires refusal.dir2.<l> tensors");
            if (ar_rank == 2 && ref_dir2_w != ref_dir_w)
                return fail("control vector " + path +
                            ": refusal.dir2.<l> width must match refusal.dir.<l>");
            out->auto_refusal_rank = ar_rank;
            if (ar_rank == 2) {
                for (const CvecTensor& t : f.tensors()) {
                    if (t.name.rfind("refusal.dir2.", 0) != 0) continue;
                    int64_t rl_chk = -1;
                    (void) parse_plain_layer_index(t.name.substr(13), &rl_chk);
                    if (rl_chk < ar_first || rl_chk > ar_last)
                        return fail("control vector " + path + ": " + t.name +
                                    " lies outside auto_refusal layer range [" +
                                    std::to_string(ar_first) + ", " + std::to_string(ar_last) + "]");
                }
                out->dir2.assign((size_t)(n_model_layers * ref_dir_w), 0.0f);
                out->norms2.assign((size_t)n_model_layers, 0.0f);
                for (int64_t l = ar_first; l <= ar_last; ++l) {
                    const CvecTensor* rt1 = f.tensor("refusal.dir." + std::to_string(l));
                    const CvecTensor* rt2 = f.tensor("refusal.dir2." + std::to_string(l));
                    if (!rt2)
                        return fail("control vector " + path + ": auto_refusal rank=2 missing refusal.dir2." +
                                    std::to_string(l));
                    const float* d1 = (const float*) f.tensor_data(*rt1);
                    const float* d2 = (const float*) f.tensor_data(*rt2);
                    if (!d1 || !d2)
                        return fail("control vector " + path + ": " + rt2->name + " lies outside the file");
                    float* dst2 = &out->dir2[(size_t)(l * ref_dir_w)];
                    std::string gs_why;
                    if (!gram_schmidt_rank2_layer(d1, d2, ref_streams, n_embd, ar_scale,
                                                  dst2, &out->norms2[(size_t) l], &gs_why))
                        return fail("control vector " + path + ": " + rt2->name + " " + gs_why);
                }
            }
            out->condition_has_probe2   = false;
            out->condition_probe1_layer = ar_cond;
            out->condition_probe2_layer = -1;
            out->condition_threshold2   = 0.0f;
            out->condition_invert2      = false;
            out->condition_has_mu2      = false;
            if (t_ref_w2) {
                if (!pj.auto_refusal_threshold2_set)
                    return fail("control vector " + path +
                                ": refusal.condition.w2 requires explicit auto_refusal.threshold2");
                const int ar_cond2 = pj.auto_refusal_cond_layer2_set ? pj.auto_refusal_cond_layer2 : ar_cond;
                if (ar_cond2 < 1 || ar_cond2 >= n_model_layers)
                    return fail("control vector " + path + ": auto_refusal.condition_layer2 " +
                                std::to_string(ar_cond2) + " must be in [1, " +
                                std::to_string(n_model_layers - 1) + "]");
                const float* psrc2 = (const float*) f.tensor_data(*t_ref_w2);
                if (!psrc2)
                    return fail("control vector " + path + ": refusal.condition.w2 outside file");
                const int64_t ps_cnt2 =
                    (hc_max > 1 && (t_ref_w2->ne[0] == hc_max * n_embd ||
                                    (t_ref_w2->n_dims == 2 && t_ref_w2->ne[0] == n_embd &&
                                     t_ref_w2->ne[1] == hc_max)))
                        ? hc_max
                        : 1;
                std::vector<float> cw2;
                std::string p2_why;
                if (!extract_unit_probe_vec(psrc2, ps_cnt2, n_embd, &cw2, &p2_why))
                    return fail("control vector " + path + ": refusal.condition.w2 " + p2_why);
                out->condition_w2 = std::move(cw2);
                out->condition_threshold2 = pj.auto_refusal_threshold2;
                out->condition_invert2    = pj.auto_refusal_invert2_set
                                                ? pj.auto_refusal_invert2
                                                : pj.auto_refusal_invert;
                out->condition_has_probe2   = true;
                out->condition_probe2_layer = ar_cond2;
                if (t_ref_mu2) {
                    const float* mu2_src = (const float*) f.tensor_data(*t_ref_mu2);
                    if (!mu2_src)
                        return fail("control vector " + path + ": refusal.condition.mu2 outside file");
                    out->condition_mu2.assign((size_t) n_embd, 0.0f);
                    for (int64_t j = 0; j < n_embd; ++j) {
                        if (!std::isfinite(mu2_src[j]))
                            return fail("control vector " + path + ": non-finite refusal.condition.mu2");
                        out->condition_mu2[(size_t) j] = mu2_src[j];
                    }
                    out->condition_has_mu2 = true;
                } else if (pj.auto_refusal_has_mu2) {
                    return fail("control vector " + path +
                                ": auto_refusal.has_mu2=true requires tensor refusal.condition.mu2");
                }
            } else if (t_ref_mu2 || pj.auto_refusal_has_mu2 ||
                       pj.auto_refusal_threshold2_set || pj.auto_refusal_invert2_set ||
                       pj.auto_refusal_cond_layer2_set) {
                return fail("control vector " + path +
                            ": refusal.condition.mu2 / condition_layer2 / threshold2 / invert2 / has_mu2 require tensor refusal.condition.w2");
            }
            out->condition_layer      = ar_cond;
            out->condition_threshold  = pj.auto_refusal_threshold;
            out->condition_invert     = pj.auto_refusal_invert;
            out->condition_custom_w   = (t_ref_w != nullptr);
            out->condition_w          = std::move(cw);
            out->auto_refusal_enabled = true;
            out->auto_refusal_first   = ar_first;
            out->auto_refusal_last    = ar_last;
            out->auto_refusal_scale   = ar_scale;

            /* Hash embedded auto_refusal into cast_salt so prefix-cache identity stays isolated. */
            ch = fnv("auto_refusal", 12, ch);
            ch = fnv(&out->condition_layer, sizeof(out->condition_layer), ch);
            ch = fnv(&out->condition_threshold, sizeof(out->condition_threshold), ch);
            const uint8_t arf = (out->condition_invert ? 1u : 0u) | (out->condition_has_mu ? 2u : 0u);
            ch = fnv(&arf, sizeof(arf), ch);
            ch = fnv(&out->dir_streams, sizeof(out->dir_streams), ch);
            ch = fnv(out->dir.data(), out->dir.size() * sizeof(float), ch);
            ch = fnv(out->scales.data(), out->scales.size() * sizeof(float), ch);
            ch = fnv(out->condition_w.data(), out->condition_w.size() * sizeof(float), ch);
            if (out->condition_has_mu)
                ch = fnv(out->condition_mu.data(), out->condition_mu.size() * sizeof(float), ch);
            if (out->has_rank2()) {
                ch = fnv("ar_rank2", 8, ch);
                ch = fnv(out->dir2.data(), out->dir2.size() * sizeof(float), ch);
                ch = fnv(out->norms2.data(), out->norms2.size() * sizeof(float), ch);
            }
            if (out->has_condition_probe2()) {
                ch = fnv("ar_probe2", 9, ch);
                if (out->condition_probe2_layer >= 1 && out->condition_probe2_layer != out->condition_layer) {
                    ch = fnv("ar_layer2", 9, ch);
                    ch = fnv(&out->condition_probe2_layer, sizeof(out->condition_probe2_layer), ch);
                }
                ch = fnv(&out->condition_threshold2, sizeof(out->condition_threshold2), ch);
                const uint8_t arf2 = (out->condition_invert2 ? 1u : 0u) | (out->condition_has_mu2 ? 2u : 0u);
                ch = fnv(&arf2, sizeof(arf2), ch);
                ch = fnv(out->condition_w2.data(), out->condition_w2.size() * sizeof(float), ch);
                if (out->condition_has_mu2)
                    ch = fnv(out->condition_mu2.data(), out->condition_mu2.size() * sizeof(float), ch);
            }
        } else if (ref_n_dir2 > 0 || t_ref_w2 || t_ref_mu2) {
            return fail("control vector " + path +
                        ": refusal.dir2 / refusal.condition.w2 / mu2 require auto_refusal.enabled=true");
        }

#ifdef RAD_OMNI_ONLY
        if (pj.has_draft_cvec) {
            if (pj.draft_cvec_n_embd > 0 && pj.draft_cvec_n_embd != n_embd)
                return fail("control vector " + path + ": draft_cvec.n_embd (" +
                            std::to_string(pj.draft_cvec_n_embd) + ") != model n_embd (" +
                            std::to_string(n_embd) + ")");
            if ((int) pj.draft_cvec_rmap.size() != R * 3)
                return fail("control vector " + path +
                            ": draft_cvec.route_map length != cast.n_routes");
            const std::string dname = "draft.direction." + std::to_string(pj.draft_cvec_n_layers);
            const CvecTensor* td = f.tensor(dname);
            if (!td)
                return fail("control vector " + path + ": draft_cvec missing required tensor '" +
                            dname + "'");
            const int E_d = pj.draft_cvec_n_experts;
            const size_t want_elems = (size_t) E_d * (size_t) n_embd;
            std::vector<float> dvec;
            std::string dwhy;
            if (!decode_draft_dir_f32(f, *td, want_elems, pj.draft_cvec_scale, &dvec, &dwhy))
                return fail("control vector " + path + ": " + dwhy);
            out->draft_cvec_loaded         = true;
            out->draft_cvec_is_cast        = true;
            out->draft_cvec_n_layers       = pj.draft_cvec_n_layers;
            out->draft_cvec_site_first     = pj.draft_cvec_site_first;
            out->draft_cvec_site_last      = pj.draft_cvec_site_last;
            out->draft_cvec_n_routes       = R;
            out->draft_cvec_n_experts      = E_d;
            out->draft_cvec_scale          = pj.draft_cvec_scale;
            out->draft_cvec_max_output_tok = pj.draft_cvec_max_output_tok;
            out->draft_cvec_override_cast  = pj.draft_cvec_override_cast;
            out->draft_cvec_pos_scale      = pj.draft_cvec_pos_scale;
            out->draft_cvec_pos_scale_len  = pj.draft_cvec_pos_scale_len;
            out->draft_cvec_expert_names   = pj.draft_cvec_expert_names;
            out->draft_cvec_rmap           = pj.draft_cvec_rmap;
            out->draft_cvec_cast_dir       = std::move(dvec);
        }
#endif

        out->artifact_version = f.artifact_version;
        out->artifact_semver  = f.artifact_semver;
        out->cast_salt = ch | 1ull;
        if (f.is_hats) {
            RAD_INFO("hats: loaded %s (v%u%s, mode=cast, routes=%d, experts=%d, router=L%d, "
                     "layers=%d..%d, auto_refusal=%s)",
                     path.c_str(), f.artifact_version,
                     f.artifact_semver.empty() ? "" : ("/" + f.artifact_semver).c_str(),
                     out->cast_n_routes, out->cast_n_experts, out->cast_router_layer,
                     out->cast_first, out->cast_last,
                     out->auto_refusal_enabled ? "ON" : "off");
        }
        return RAD_OK;
    }

    /* The file's directions: direction.<l>, one dimensional, F32, either n_embd (broadcast) or
     * hc * n_embd (per-stream when hc > 1), plus optional conditional projection tensors
     * `condition.w` ([n_embd] or [hc*n_embd] F32) and `condition.mu` ([n_embd] F32). Anything else
     * is refused rather than skipped, because a quietly missing layer is a differently steered model. */
    int64_t n_dir = 0, dir_first = -1, dir_last = -1, dir_w = 0;
    int64_t n_dir2 = 0, dir2_w = 0;
    const CvecTensor* t_cond_w   = nullptr;
    const CvecTensor* t_cond_mu  = nullptr;
    const CvecTensor* t_cond_w2  = nullptr;
    const CvecTensor* t_cond_mu2 = nullptr;
    for (const CvecTensor& t : f.tensors()) {
        if (t.name == "condition.w" || t.name == "condition.w2") {
            const bool w_1d_ok = (t.n_dims == 1) &&
                                 ((t.ne[0] == n_embd) || (hc_max > 1 && t.ne[0] == hc_max * n_embd));
            const bool w_2d_ok = (hc_max > 1 && t.n_dims == 2 &&
                                  t.ne[0] == n_embd && t.ne[1] == hc_max);
            if ((!w_1d_ok && !w_2d_ok) || t.rad_dtype != RAD_F32)
                return fail("control vector " + path +
                            ": " + t.name + " must be an F32 tensor of width n_embd" +
                            (hc_max > 1 ? " or [hc * n_embd] / [hc, n_embd]" : ""));
            if (t.name == "condition.w") t_cond_w = &t;
            else                         t_cond_w2 = &t;
            continue;
        }
        if (t.name == "condition.mu" || t.name == "condition.mu2") {
            if (t.n_dims != 1 || t.ne[0] != n_embd || t.rad_dtype != RAD_F32)
                return fail("control vector " + path +
                            ": " + t.name + " must be a 1D F32 tensor of width n_embd");
            if (t.name == "condition.mu") t_cond_mu = &t;
            else                          t_cond_mu2 = &t;
            continue;
        }
        if (t.name.rfind("direction2.", 0) == 0) {
            const std::string num = t.name.substr(11);
            int64_t layer = 0;
            if (!parse_plain_layer_index(num, &layer))
                return fail("control vector " + path + ": tensor name '" + t.name +
                            "' does not end in a valid layer number");
            if (layer < 1 || layer >= n_model_layers)
                return fail("control vector " + path + ": " + t.name +
                            " is outside this model's " + std::to_string(n_model_layers) + " layers");
            const bool is_1d_bcast = (t.n_dims == 1 && t.ne[0] == n_embd) ||
                                     (t.n_dims == 2 && t.ne[0] == n_embd && t.ne[1] == 1);
            const bool is_1d_ps    = (hc_max > 1 && t.n_dims == 1 && t.ne[0] == hc_max * n_embd);
            const bool is_2d_ps    = (hc_max > 1 && t.n_dims == 2 && t.ne[0] == n_embd && t.ne[1] == hc_max);
            if (!is_1d_bcast && !is_1d_ps && !is_2d_ps)
                return fail("control vector " + path + ": " + t.name + " has unsupported shape");
            const int64_t eff_w = is_1d_bcast ? n_embd : (hc_max * n_embd);
            if (dir2_w == 0) dir2_w = eff_w;
            else if (eff_w != dir2_w)
                return fail("control vector " + path + ": " + t.name +
                            " width mixes broadcast [n_embd] and per-stream [hc * n_embd]");
            if (t.rad_dtype != RAD_F32 && t.rad_dtype != RAD_F16)
                return fail("control vector " + path + ": " + t.name +
                            " is neither F32 nor F16 -- directions are stored as f32 or f16");
            ++n_dir2;
            continue;
        }
#ifdef RAD_OMNI_ONLY
        if (t.name.rfind("draft.direction.", 0) == 0) {
            if (!pj.has_draft_cvec)
                return fail("control vector " + path + ": " + t.name +
                            " requires a 'draft_cvec' manifest section");
            const std::string num = t.name.substr(16);
            int64_t site = -1;
            if (!parse_plain_layer_index(num, &site))
                return fail("control vector " + path + ": tensor name '" + t.name +
                            "' does not end in a valid site index");
            if (site != pj.draft_cvec_n_layers)
                return fail("control vector " + path + ": " + t.name +
                            " site " + std::to_string(site) +
                            " outside Phase 2A sel_h site " +
                            std::to_string(pj.draft_cvec_n_layers));
            const bool shape_ok =
                (t.n_dims == 1 && t.ne[0] == n_embd) ||
                (t.n_dims == 2 && t.ne[0] == n_embd && t.ne[1] == 1);
            if (!shape_ok ||
                (t.rad_dtype != RAD_F32 && t.rad_dtype != RAD_F16 && t.rad_dtype != RAD_BF16))
                return fail("control vector " + path + ": " + t.name +
                            " must be F32/F16/BF16 [n_embd]");
            continue;
        }
#endif
        if (t.name.rfind("direction.", 0) != 0)
            return fail("control vector " + path + ": tensor '" + t.name +
                        "' is not a direction.<layer> entry");
        /* An upload's names are plain decimal and nothing else: "direction.07" or "direction.7x"
         * would be counted as layer 7 here and never found by that name below. */
        const std::string num = t.name.substr(std::min<size_t>(10, t.name.size()));
        const bool plain = !num.empty() && num.size() <= 9 && !(num.size() > 1 && num[0] == '0') &&
                           num.find_first_not_of("0123456789") == std::string::npos;
        int64_t layer = 0;
        bool numbered = !upload || plain;
        if (numbered) {
            try {
                layer = std::stoll(num);
            } catch (...) {
                numbered = false;
            }
        }
        if (!numbered)
            return fail("control vector " + path + ": tensor name '" + t.name +
                        "' does not end in a layer number");
        /* 1 .. n_layers-1: the table is indexed by layer (row 0 is unused, the format carrying no
         * direction for it), so direction.<n_layers> would write one row past it. */
        if (layer < 1 || layer >= n_model_layers)
            return fail("control vector " + path + ": direction." + std::to_string(layer) +
                        " is outside this model's " + std::to_string(n_model_layers) + " layers");
        const bool is_1d_bcast = (t.n_dims == 1 && t.ne[0] == n_embd) ||
                                 (t.n_dims == 2 && t.ne[0] == n_embd && t.ne[1] == 1);
        const bool is_1d_ps    = (hc_max > 1 && t.n_dims == 1 && t.ne[0] == hc_max * n_embd);
        const bool is_2d_ps    = (hc_max > 1 && t.n_dims == 2 && t.ne[0] == n_embd && t.ne[1] == hc_max);
        if (!is_1d_bcast && !is_1d_ps && !is_2d_ps) {
            if (t.n_dims == 2 && t.ne[0] == n_embd && t.ne[1] > 1)
                return fail("control vector " + path + ": " + t.name + " has multi-rank shape [" +
                            std::to_string(t.ne[0]) + ", " + std::to_string(t.ne[1]) +
                            "]; ABI 46 loads one direction per slot (split multi-rank bases into "
                            "separate slots and stack via control_vector: [...])");
            return fail("control vector " + path + ": " + t.name + " is shape [" +
                        std::to_string(t.ne[0]) + "] with rank " + std::to_string(t.n_dims) +
                        "; this model's residual streams are " + std::to_string(n_embd) +
                        (hc_max > 1 ? (" (or " + std::to_string(hc_max * n_embd) + " / [" +
                                       std::to_string(n_embd) + ", " + std::to_string(hc_max) +
                                       "] per-stream)")
                                    : "") +
                        " wide and a direction is one row of that");
        }
        const int64_t eff_w = is_1d_bcast ? n_embd : (hc_max * n_embd);
        if (dir_w == 0) dir_w = eff_w;
        else if (eff_w != dir_w)
            return fail("control vector " + path + ": " + t.name +
                        " width mixes broadcast [n_embd] and per-stream [hc * n_embd]");
        if (t.rad_dtype != RAD_F32 && t.rad_dtype != RAD_F16)
            return fail("control vector " + path + ": " + t.name +
                        " is neither F32 nor F16 -- directions are stored as f32 or f16");
        if (dir_first < 0 || layer < dir_first) dir_first = layer;
        if (layer > dir_last)                  dir_last  = layer;
        ++n_dir;
    }
    if (n_dir == 0) return fail("control vector " + path + ": the file holds no directions");
    if (f.per_stream_kv && hc_max > 1 && dir_w == n_embd)
        return fail("control vector " + path +
                    ": controlvector.per_stream=1 requires per-stream direction.<l> tensors");
    const int64_t streams = (dir_w == n_embd) ? 1 : hc_max;

    /* The package's parameters: its JSON, else every direction the file carries at scale 1, as
     * llama.cpp applies a control vector given no layer range. The caller's own come first. */
    if (!pj_why.empty()) return fail(pj_why);
    int first = pj.first, last = pj.last;
    float scale = pj.scale;
    CvecMode mode = pj.mode;
    int cond_layer = pj.condition_layer;
    float cond_tau = pj.condition_threshold;
    bool cond_inv = pj.condition_invert;
    if (last < 0) { first = (int) dir_first; last = (int) dir_last; }
    if (tune.first) first = *tune.first;
    if (tune.last) last = *tune.last;
    if (tune.strength) scale = *tune.strength;
    if (tune.mode) mode = *tune.mode;
    if (tune.condition_layer) cond_layer = *tune.condition_layer;
    if (tune.condition_threshold) cond_tau = *tune.condition_threshold;
    if (tune.condition_invert) cond_inv = *tune.condition_invert;
    if (cond_layer >= 0) {
        if (mode != CvecMode::Project)
            return fail("control vector " + path +
                        ": conditional gating (condition_layer >= 0) is only supported for mode 'project'");
        if (cond_layer < 1 || cond_layer >= n_model_layers)
            return fail("control vector " + path + ": condition_layer " + std::to_string(cond_layer) +
                        " must be -1 or in [1, " + std::to_string(n_model_layers - 1) + "]");
        if (!std::isfinite(cond_tau) || cond_tau < -1.0f || cond_tau > 1.0f)
            return fail("control vector " + path +
                        ": condition_threshold must be finite and in [-1.0, 1.0]");
    } else if (cond_layer < -1) {
        return fail("control vector " + path + ": condition_layer must be -1 or a valid layer index");
    }
    if (first < 1 || last < first)
        return fail("control vector " + path + ": the layer range " + std::to_string(first) + ":" +
                    std::to_string(last) + " is empty");
    if (last >= n_model_layers)
        return fail("control vector " + path + ": the layer range " + std::to_string(first) + ":" +
                    std::to_string(last) + " runs past this model's " +
                    std::to_string(n_model_layers) + " layers");
    if (mode == CvecMode::Project) {
        if (!(scale > 0.0f) || !std::isfinite(scale))
            return fail("control vector " + path + ": its scale is not a positive number");
    } else {
        if (scale == 0.0f || !std::isfinite(scale))
            return fail("control vector " + path + ": its scale must be a finite nonzero number");
    }

    out->n_embd = n_embd;
    /* Indexed by layer: rows 0..n_layers-1. Row 0 stays zero, the format carrying no direction
     * for layer 0, and every row a model can name exists. */
    out->n_layers = n_model_layers;
    out->n_dirs = n_dir;
    out->dir_streams = streams;
    out->first = first;
    out->last = last;
    out->user_scale = scale;
    out->mode = mode;
    out->path = path;
    out->dir.assign((size_t) (out->n_layers * dir_w), 0.0f);
    out->scales.assign((size_t) out->n_layers, 0.0f);
    out->norms.assign((size_t) out->n_layers, 0.0f);

    double worst = 0.0;
    for (int64_t l = 1; l <= n_model_layers; ++l) {
        const CvecTensor* t = f.tensor("direction." + std::to_string(l));
        if (!t) continue;
        std::vector<float> row;
        if (!decode_dir_tensor(f, *t, (size_t) dir_w, &row))
            return fail("control vector " + path + ": " + t->name + " lies outside the file");
        std::vector<double> snorm((size_t) streams, 0.0);
        double max_norm = 0.0;
        for (int64_t s = 0; s < streams; ++s) {
            double nn = 0.0;
            for (int64_t i = 0; i < n_embd; ++i) {
                const double v = (double) row[(size_t) (s * n_embd + i)];
                nn += v * v;
            }
            snorm[(size_t) s] = std::sqrt(nn);
            if (!std::isfinite(snorm[(size_t) s]))
                return fail("control vector " + path + ": " + t->name + " has no direction");
            if (snorm[(size_t) s] > max_norm) max_norm = snorm[(size_t) s];
        }
        if (!(max_norm > 0.0) || !std::isfinite(max_norm))
            return fail("control vector " + path + ": " + t->name + " has no direction");

        float* dst = &out->dir[(size_t) (l * dir_w)];
        bool finite = std::isfinite((float) max_norm) && std::isfinite((float) max_norm * scale);
        for (int64_t s = 0; s < streams; ++s) {
            const double ns = snorm[(size_t) s];
            if (ns == 0.0) {
                std::memset(dst + s * n_embd, 0, (size_t) n_embd * sizeof(float));
                continue;
            }
            /* Add: scale_l * dst[s] = (max_norm * scale) * (v_s / max_norm) = scale * v_s.
             * Project: scale_l * (h_s . dst[s]) * dst[s] = scale * ns * (h_s . u_s) * u_s,
             * where u_s = v_s / ns; for streams == 1 both reduce to v / norm. */
            const float inv = (mode == CvecMode::Add || streams == 1)
                ? (float) (1.0 / max_norm)
                : (float) (std::sqrt(ns / max_norm) / ns);
            finite = finite && std::isfinite(inv);
            for (int64_t i = 0; i < n_embd; ++i) {
                dst[s * n_embd + i] = row[(size_t) (s * n_embd + i)] * inv;
                finite = finite && std::isfinite(dst[s * n_embd + i]);
            }
        }
        if (!finite)
            return fail("control vector " + path + ": " + t->name +
                        " has a length this format's f32 cannot normalise");
        out->norms[(size_t) l] = (float) max_norm;
        /* Zero outside the range: a layer is steered exactly when its scale is nonzero
         * (abi/rad_builder.h, RadControlVector), and a file carries directions for layers the
         * package's JSON leaves out. The row is kept so a range change needs no new upload. */
        out->scales[(size_t) l] = (l >= first && l <= last) ? (float) max_norm * scale : 0.0f;

        /* A layer inside the range with no direction would silently be unsteered. */
        if (l >= first && l <= last) worst = std::max(worst, std::fabs(max_norm - 1.0));
    }
    for (int64_t l = first; l <= last; ++l)
        if (out->scales[(size_t) l] == 0.0f)
            return fail("control vector " + path + ": the range " + std::to_string(first) + ":" +
                        std::to_string(last) + " includes layer " + std::to_string(l) +
                        ", which has no direction in the file");

    /* Optional Rank-2 orthogonal projection directions (`direction2.<l>`, mode == Project only).
     * Note: legacy sidecars (e.g. hyv4flash-control-vector.json) may carry metadata `"rank": 8`
     * without `direction2.<l>` tensors; treat `proj_rank > 2` with `n_dir2 == 0` as rank-1 metadata. */
    if (n_dir2 > 0) {
        if (mode != CvecMode::Project)
            return fail("control vector " + path + ": direction2.<l> tensors require mode 'project'");
        if (pj.proj_rank == 1)
            return fail("control vector " + path + ": rank=1 conflicts with present direction2.<l> tensors");
        if (pj.proj_rank > 2)
            return fail("control vector " + path + ": rank > 2 is not supported with direction2.<l> tensors");
    }
    const int eff_rank = (n_dir2 > 0 || pj.proj_rank == 2) ? 2 : 1;
    if (eff_rank == 2) {
        if (mode != CvecMode::Project)
            return fail("control vector " + path + ": rank=2 projection is only supported for mode 'project'");
        if (n_dir2 == 0)
            return fail("control vector " + path + ": rank=2 requires direction2.<l> tensors");
        if (dir2_w != dir_w)
            return fail("control vector " + path + ": direction2.<l> width must match direction.<l>");
        out->dir2.assign((size_t)(out->n_layers * dir_w), 0.0f);
        out->norms2.assign((size_t)out->n_layers, 0.0f);
        for (int64_t l = 1; l < n_model_layers; ++l) {
            const CvecTensor* t1 = f.tensor("direction." + std::to_string(l));
            const CvecTensor* t2 = f.tensor("direction2." + std::to_string(l));
            if (!t2) {
                if (l >= first && l <= last)
                    return fail("control vector " + path + ": rank=2 missing direction2." +
                                std::to_string(l));
                continue;
            }
            if (!t1)
                return fail("control vector " + path + ": orphaned " + t2->name +
                            " has no matching direction." + std::to_string(l));
            std::vector<float> d1_buf, d2_buf;
            if (!decode_dir_tensor(f, *t1, (size_t) dir_w, &d1_buf) ||
                !decode_dir_tensor(f, *t2, (size_t) dir_w, &d2_buf))
                return fail("control vector " + path + ": " + t2->name + " lies outside the file");
            const float* d1 = d1_buf.data();
            const float* d2 = d2_buf.data();
            float* dst2 = &out->dir2[(size_t)(l * dir_w)];
            std::string gs_why;
            if (!gram_schmidt_rank2_layer(d1, d2, streams, n_embd, scale,
                                          dst2, &out->norms2[(size_t) l], &gs_why))
                return fail("control vector " + path + ": " + t2->name + " " + gs_why);
        }
    }

    /* Optional conditional projection probe vector (Lee et al. 2024 CAST-style cos(h - mu, c_hat) >= tau).
     * Defaults to direction.<condition_layer> (averaged across hc streams if per-stream, normalized to
     * unit length) when condition.w is omitted from the GGUF. */
    if (cond_layer >= 1) {
        std::vector<float> cw((size_t) n_embd, 0.0f);
        auto extract_unit = [&](const CvecTensor& src_t, const char* what) -> int {
            const int64_t s_cnt =
                (hc_max > 1 && (src_t.ne[0] == hc_max * n_embd ||
                                (src_t.n_dims == 2 && src_t.ne[0] == n_embd && src_t.ne[1] == hc_max)))
                    ? hc_max
                    : 1;
            std::vector<float> src_buf;
            if (!decode_dir_tensor(f, src_t, (size_t) (s_cnt * n_embd), &src_buf))
                return fail("control vector " + path + ": " + what + " lies outside the file");
            const float* src = src_buf.data();
            const double inv_s = 1.0 / (double) s_cnt;
            double nn = 0.0;
            for (int64_t j = 0; j < n_embd; ++j) {
                double acc = 0.0;
                for (int64_t s = 0; s < s_cnt; ++s) acc += (double) src[s * n_embd + j];
                const double v = acc * inv_s;
                cw[(size_t) j] = (float) v;
                nn += v * v;
            }
            const double norm = std::sqrt(nn);
            if (!(norm > 0.0) || !std::isfinite(norm))
                return fail("control vector " + path + ": " + what + " has zero or non-finite norm");
            const float inv_n = (float) (1.0 / norm);
            if (!std::isfinite(inv_n))
                return fail("control vector " + path + ": " + what + " cannot be normalised");
            for (int64_t j = 0; j < n_embd; ++j) {
                cw[(size_t) j] *= inv_n;
                if (!std::isfinite(cw[(size_t) j]))
                    return fail("control vector " + path + ": " + what + " cannot be normalised");
            }
            return RAD_OK;
        };
        if (t_cond_w) {
            RAD_TRY(extract_unit(*t_cond_w, "condition.w"));
            out->condition_custom_w = true;
        } else {
            const CvecTensor* td = f.tensor("direction." + std::to_string(cond_layer));
            if (!td)
                return fail("control vector " + path + ": condition_layer " +
                            std::to_string(cond_layer) + " requires either condition.w or direction." +
                            std::to_string(cond_layer));
            RAD_TRY(extract_unit(*td, td->name.c_str()));
            out->condition_custom_w = false;
        }
        out->condition_mu.assign((size_t) n_embd, 0.0f);
        out->condition_has_mu = false;
        if (t_cond_mu) {
            const float* mu_src = (const float*) f.tensor_data(*t_cond_mu);
            if (!mu_src) return fail("control vector " + path + ": condition.mu lies outside the file");
            for (int64_t j = 0; j < n_embd; ++j) {
                if (!std::isfinite(mu_src[j]))
                    return fail("control vector " + path + ": condition.mu contains non-finite values");
                out->condition_mu[(size_t) j] = mu_src[j];
            }
            out->condition_has_mu = true;
        }
        out->condition_layer        = cond_layer;
        out->condition_probe1_layer = cond_layer;
        out->condition_probe2_layer = -1;
        out->condition_threshold    = cond_tau;
        out->condition_invert       = cond_inv;
        out->condition_w            = std::move(cw);
        out->condition_has_probe2   = false;
        out->condition_threshold2   = 0.0f;
        out->condition_invert2      = false;
        out->condition_has_mu2      = false;
        if (t_cond_w2) {
            const bool have_tau2 = tune.condition_threshold2.has_value() || pj.condition_threshold2_set;
            if (!have_tau2)
                return fail("control vector " + path +
                            ": condition.w2 requires explicit condition_threshold2");
            const float tau2_val = tune.condition_threshold2 ? *tune.condition_threshold2
                                                             : pj.condition_threshold2;
            if (!std::isfinite(tau2_val) || tau2_val < -1.0f || tau2_val > 1.0f)
                return fail("control vector " + path +
                            ": condition_threshold2 must be finite and in [-1.0, 1.0]");
            int cond_layer2 = cond_layer;
            if (pj.condition_layer2_set) cond_layer2 = pj.condition_layer2;
            if (tune.condition_layer2)   cond_layer2 = *tune.condition_layer2;
            if (cond_layer2 < 1 || cond_layer2 >= n_model_layers)
                return fail("control vector " + path + ": condition_layer2 " +
                            std::to_string(cond_layer2) + " must be in [1, " +
                            std::to_string(n_model_layers - 1) + "]");
            const float* src2 = (const float*) f.tensor_data(*t_cond_w2);
            if (!src2) return fail("control vector " + path + ": condition.w2 lies outside the file");
            const int64_t s_cnt2 =
                (hc_max > 1 && (t_cond_w2->ne[0] == hc_max * n_embd ||
                                (t_cond_w2->n_dims == 2 && t_cond_w2->ne[0] == n_embd &&
                                 t_cond_w2->ne[1] == hc_max)))
                    ? hc_max
                    : 1;
            std::vector<float> cw2;
            std::string p2_why;
            if (!extract_unit_probe_vec(src2, s_cnt2, n_embd, &cw2, &p2_why))
                return fail("control vector " + path + ": condition.w2 " + p2_why);
            out->condition_w2         = std::move(cw2);
            out->condition_threshold2 = tau2_val;
            out->condition_invert2    = tune.condition_invert2
                                            ? *tune.condition_invert2
                                            : (pj.condition_invert2_set ? pj.condition_invert2 : cond_inv);
            out->condition_has_probe2   = true;
            out->condition_probe2_layer = cond_layer2;
            if (t_cond_mu2) {
                const float* mu2_src = (const float*) f.tensor_data(*t_cond_mu2);
                if (!mu2_src) return fail("control vector " + path + ": condition.mu2 lies outside the file");
                out->condition_mu2.assign((size_t) n_embd, 0.0f);
                for (int64_t j = 0; j < n_embd; ++j) {
                    if (!std::isfinite(mu2_src[j]))
                        return fail("control vector " + path + ": condition.mu2 contains non-finite values");
                    out->condition_mu2[(size_t) j] = mu2_src[j];
                }
                out->condition_has_mu2 = true;
            } else if (pj.condition_has_mu2) {
                return fail("control vector " + path +
                            ": condition_has_mu2=true requires tensor condition.mu2");
            }
        } else if (t_cond_mu2 || pj.condition_has_mu2 ||
                   pj.condition_threshold2_set || pj.condition_invert2_set ||
                   pj.condition_layer2_set ||
                   tune.condition_threshold2 || tune.condition_invert2 ||
                   tune.condition_layer2) {
            return fail("control vector " + path +
                        ": condition.mu2 / condition_layer2 / condition_threshold2 / condition_invert2 / condition_has_mu2 require tensor condition.w2");
        }
    } else if (t_cond_w2 || t_cond_mu2 || pj.condition_has_mu2 ||
               pj.condition_threshold2_set || pj.condition_invert2_set ||
               pj.condition_layer2_set ||
               tune.condition_threshold2 || tune.condition_invert2 ||
               tune.condition_layer2) {
        return fail("control vector " + path +
                    ": dual-probe tensors/fields require conditional projection (mode 'project' and condition_layer >= 1)");
    }

    out->artifact_version = f.artifact_version;
    out->artifact_semver  = f.artifact_semver;
#ifdef RAD_OMNI_ONLY
    if (pj.has_draft_cvec) {
        if (cond_layer >= 0)
            return fail("control vector " + path +
                        ": draft_cvec cannot be combined with conditional projection "
                        "(condition_layer >= 1) in Phase 2A");
        if (pj.draft_cvec_n_embd > 0 && pj.draft_cvec_n_embd != n_embd)
            return fail("control vector " + path + ": draft_cvec.n_embd (" +
                        std::to_string(pj.draft_cvec_n_embd) + ") != model n_embd (" +
                        std::to_string(n_embd) + ")");
        const std::string dname = "draft.direction." + std::to_string(pj.draft_cvec_n_layers);
        const CvecTensor* td = f.tensor(dname);
        if (!td)
            return fail("control vector " + path + ": draft_cvec missing required tensor '" +
                        dname + "'");
        std::vector<float> dvec;
        std::string dwhy;
        if (!decode_draft_dir_f32(f, *td, (size_t) n_embd, pj.draft_cvec_scale, &dvec, &dwhy))
            return fail("control vector " + path + ": " + dwhy);
        out->draft_cvec_loaded         = true;
        out->draft_cvec_is_cast        = false;
        out->draft_cvec_n_layers       = pj.draft_cvec_n_layers;
        out->draft_cvec_site_first     = pj.draft_cvec_site_first;
        out->draft_cvec_site_last      = pj.draft_cvec_site_last;
        out->draft_cvec_n_routes       = 0;
        out->draft_cvec_n_experts      = 0;
        out->draft_cvec_scale          = pj.draft_cvec_scale;
        out->draft_cvec_max_output_tok = pj.draft_cvec_max_output_tok;
        out->draft_cvec_override_cast  = pj.draft_cvec_override_cast;
        out->draft_cvec_pos_scale      = pj.draft_cvec_pos_scale;
        out->draft_cvec_pos_scale_len  = pj.draft_cvec_pos_scale_len;
        out->draft_cvec_dir            = std::move(dvec);
    }
#endif
    if (f.is_hats) {
        RAD_INFO("hats: loaded %s (v%u%s, mode=%s, layers=%d..%d, cond_layer=%d)",
                 path.c_str(), f.artifact_version,
                 f.artifact_semver.empty() ? "" : ("/" + f.artifact_semver).c_str(),
                 control_vector_mode_name(out->mode), out->first, out->last, out->condition_layer);
    }
    if (mode == CvecMode::Project && worst > 1e-2)
        RAD_WARN("control vector: %s: the directions are not unit-normalised (worst |norm - 1| "
                 "= %.4f); each is divided by its own norm, so the operation is unchanged",
                 path.c_str(), worst);
    return RAD_OK;
}

}  /* namespace */

int control_vector_load(const std::string& path, const std::string& arch, int64_t n_embd,
                        int64_t n_model_layers, ControlVector* out, std::string* err,
                        const CvecTune& tune, int64_t n_hc) {
    if (!out) return RAD_E_INVAL;
    *out = ControlVector{};
    if (hats_file_is_magic(path)) {
        HatsFile hf;
        std::string herr;
        if (hf.open(path, /*verify_sha256=*/true, /*check_finite=*/true, &herr) != RAD_OK) {
            if (err) *err = "control vector " + herr;
            return RAD_E_INVAL;
        }
        PackageJson pj;
        std::string why;
        if (parse_package_json(hf.manifest(), path, &pj, &why) != RAD_OK) {
            if (err) *err = why;
            return RAD_E_INVAL;
        }
        CvecSource src;
        CvecSource::from_hats(hf, &src);
        return read_vector(src, path, pj, std::string(), false, arch, n_embd, n_model_layers,
                           tune, out, err, n_hc);
    }
    GgufFile f;
    if (f.open(path.c_str()) != RAD_OK) {
        if (err) *err = "control vector " + path + ": cannot read it as a GGUF or .hats container";
        return RAD_E_INVAL;
    }
    CvecSource src;
    if (!CvecSource::from_gguf(f, path, &src, err)) return RAD_E_INVAL;
    PackageJson pj;
    std::string why;
    if (read_package_json(path, &pj, &why) == RAD_OK) why.clear();
    return read_vector(src, path, pj, why, false, arch, n_embd, n_model_layers, tune, out, err, n_hc);
}

namespace {

std::string strength_rule(CvecMode mode = CvecMode::Project) {
    const std::string cap = std::to_string((int) kCvecMaxStrength);
    return mode == CvecMode::Add
        ? "an uploaded additive strength must be nonzero and between -" + cap + " and " + cap
        : "an uploaded strength must be above 0 and at most " + cap;
}

int read_hats_vector(const HatsFile& hf, const std::string& label, bool upload_limits,
                     const std::string& arch, int64_t n_embd, int64_t n_model_layers,
                     const CvecTune& tune, ControlVector* out, std::string* err, int64_t n_hc) {
    PackageJson embedded_pj;
    std::string why;
    if (parse_package_json(hf.manifest(), label, &embedded_pj, &why) != RAD_OK) {
        if (err) *err = why;
        return RAD_E_INVAL;
    }
    CvecSource src;
    CvecSource::from_hats(hf, &src);
    return read_vector(src, label, embedded_pj, std::string(), upload_limits, arch, n_embd,
                       n_model_layers, tune, out, err, n_hc);
}

int check_upload_strength(const ControlVector& cv, const std::string& label, std::string* err) {
    if (!(std::fabs(cv.user_scale) <= kCvecMaxStrength)) {
        if (err) *err = "control vector " + label + ": " + strength_rule(cv.mode);
        return RAD_E_INVAL;
    }
    return RAD_OK;
}

int load_buffer(std::vector<uint8_t> bytes, const std::string& label, const PackageJson& pj,
                const std::string& arch, int64_t n_embd, int64_t n_model_layers,
                const CvecTune& tune, ControlVector* out, std::string* err, int64_t n_hc = 1) {
    if ((int64_t) bytes.size() > kCvecUploadMaxBytes) {
        if (err) *err = "control vector " + label + ": larger than " +
                        std::to_string(kCvecUploadMaxBytes >> 20) + " MiB";
        return RAD_E_INVAL;
    }
    if (hats_is_magic(bytes.data(), bytes.size())) {
        HatsFile hf;
        std::string herr;
        if (hf.open_owned(std::move(bytes), label, /*verify_sha256=*/true, /*check_finite=*/true,
                          &herr) != RAD_OK) {
            if (err) *err = "control vector " + herr;
            return RAD_E_INVAL;
        }
        RAD_TRY(read_hats_vector(hf, label, true, arch, n_embd, n_model_layers, tune, out, err,
                                 n_hc));
        return check_upload_strength(*out, label, err);
    }
    GgufFile f;
    if (f.open_memory(std::move(bytes), label) != RAD_OK) {
        if (err) *err = "control vector " + label + ": cannot read it as a GGUF or .hats container";
        return RAD_E_INVAL;
    }
    CvecSource src;
    if (!CvecSource::from_gguf(f, label, &src, err)) return RAD_E_INVAL;
    RAD_TRY(read_vector(src, label, pj, std::string(), true, arch, n_embd, n_model_layers, tune,
                        out, err, n_hc));
    return check_upload_strength(*out, label, err);
}

}  /* namespace */

int control_vector_load_bytes(std::vector<uint8_t> bytes, const std::string& label,
                              const std::string& arch, int64_t n_embd, int64_t n_model_layers,
                              ControlVector* out, std::string* err, const CvecTune& tune,
                              int64_t n_hc) {
    if (!out) return RAD_E_INVAL;
    *out = ControlVector{};
    return load_buffer(std::move(bytes), label, PackageJson{}, arch, n_embd, n_model_layers, tune,
                       out, err, n_hc);
}

int control_vector_load_memory(const uint8_t* data, size_t size, const std::string& label,
                               const std::string& arch, int64_t n_embd, int64_t n_model_layers,
                               ControlVector* out, std::string* err, const CvecTune& tune,
                               int64_t n_hc) {
    if (!out || !data || size == 0) {
        if (err) *err = "control vector " + label + ": empty memory buffer";
        return RAD_E_INVAL;
    }
    *out = ControlVector{};
    if (hats_is_magic(data, size)) {
        HatsFile hf;
        std::string herr;
        if (hf.open_memory(data, size, label, /*verify_sha256=*/true, /*check_finite=*/true,
                           &herr) != RAD_OK) {
            if (err) *err = "control vector " + herr;
            return RAD_E_INVAL;
        }
        return read_hats_vector(hf, label, false, arch, n_embd, n_model_layers, tune, out, err,
                                n_hc);
    }
    std::vector<uint8_t> copy(data, data + size);
    return load_buffer(std::move(copy), label, PackageJson{}, arch, n_embd, n_model_layers, tune,
                       out, err, n_hc);
}

bool control_vector_extract_auto_refusal(const ControlVector& cast_cv, ControlVector* out) {
    if (!out || !cast_cv.has_auto_refusal()) return false;
    *out = ControlVector{};
    out->dir                 = cast_cv.dir;
    out->scales              = cast_cv.scales;
    out->norms               = cast_cv.norms;
    out->n_embd              = cast_cv.n_embd;
    out->n_layers            = cast_cv.n_layers;
    out->n_dirs              = (int64_t)(cast_cv.auto_refusal_last - cast_cv.auto_refusal_first + 1);
    out->dir_streams         = cast_cv.dir_streams;
    out->first               = cast_cv.auto_refusal_first;
    out->last                = cast_cv.auto_refusal_last;
    out->user_scale          = cast_cv.auto_refusal_scale;
    out->mode                = CvecMode::Project;
    out->path                = cast_cv.path + "#auto_refusal";
    out->artifact_version    = cast_cv.artifact_version;
    out->artifact_semver     = cast_cv.artifact_semver;
    out->condition_layer     = cast_cv.condition_layer;
    out->condition_threshold = cast_cv.condition_threshold;
    out->condition_invert    = cast_cv.condition_invert;
    out->condition_has_mu    = cast_cv.condition_has_mu;
    out->condition_custom_w   = cast_cv.condition_custom_w;
    out->condition_w          = cast_cv.condition_w;
    out->condition_mu         = cast_cv.condition_mu;
    out->dir2                 = cast_cv.dir2;
    out->norms2               = cast_cv.norms2;
    out->auto_refusal_rank    = cast_cv.auto_refusal_rank;
    out->condition_has_probe2   = cast_cv.condition_has_probe2;
    out->condition_probe1_layer = cast_cv.condition_probe1_layer;
    out->condition_probe2_layer = cast_cv.condition_probe2_layer;
    out->condition_threshold2   = cast_cv.condition_threshold2;
    out->condition_invert2    = cast_cv.condition_invert2;
    out->condition_has_mu2    = cast_cv.condition_has_mu2;
    out->condition_w2         = cast_cv.condition_w2;
    out->condition_mu2        = cast_cv.condition_mu2;
    return true;
}

int control_vector_load_upload(const std::string& path, const std::string& arch, int64_t n_embd,
                               int64_t n_model_layers, ControlVector* out, std::string* err,
                               const CvecTune& tune, int64_t n_hc) {
    if (!out) return RAD_E_INVAL;
    *out = ControlVector{};
    const auto fail = [err, &path](const std::string& why) {
        if (err) *err = "control vector " + path + ": " + why;
        return RAD_E_INVAL;
    };
    /* Non-blocking, so a FIFO is refused below rather than waited on. */
    const int fd = ::open(path.c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0) return fail(std::string("cannot open it: ") + std::strerror(errno));
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        ::close(fd);
        return fail("not a regular file");
    }
    if (st.st_size <= 0 || st.st_size > kCvecUploadMaxBytes) {
        ::close(fd);
        return fail("its size is not between 1 byte and " +
                    std::to_string(kCvecUploadMaxBytes >> 20) + " MiB");
    }
    std::vector<uint8_t> bytes((size_t) st.st_size);
    size_t at = 0;
    while (at < bytes.size()) {
        const ssize_t n = ::read(fd, bytes.data() + at, bytes.size() - at);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        at += (size_t) n;
    }
    ::close(fd);
    if (at != bytes.size()) return fail("it could not be read whole");
    /* Single-file .hats v1.0 carries its own embedded manifest, so no sidecar .json is read. */
    if (hats_is_magic(bytes.data(), bytes.size())) {
        return load_buffer(std::move(bytes), path, PackageJson{}, arch, n_embd, n_model_layers,
                           tune, out, err, n_hc);
    }
    /* Companion .json is opened non-blocking with regular-file & <= 256 KiB checks inside
     * read_package_json() (no TOCTOU pre-stat). */
    PackageJson pj;
    std::string why;
    if (read_package_json(path, &pj, &why) != RAD_OK) {
        if (err) *err = why.empty() ? "the JSON beside it could not be read" : why;
        return RAD_E_INVAL;
    }
    return load_buffer(std::move(bytes), path, pj, arch, n_embd, n_model_layers, tune, out, err,
                       n_hc);
}

static float i32_bits_to_f32(int32_t v) {
    float f = 0.0f;
    std::memcpy(&f, &v, sizeof(f));
    return f;
}

void cond_proj_pack_slot(const ControlVector& cv, int64_t n_embd, std::vector<float>* out) {
    if (!out || n_embd <= 0) return;
    const int64_t stride = cond_proj_slot_stride(n_embd);
    out->assign((size_t) stride, 0.0f);
    if (!cv.has_condition()) {
        (*out)[0] = i32_bits_to_f32(-1);
        return;
    }
    (*out)[0] = i32_bits_to_f32((int32_t) cv.condition_layer);
    (*out)[1] = cv.condition_threshold;
    (*out)[2] = i32_bits_to_f32(cv.condition_invert ? 1 : 0);
    (*out)[3] = i32_bits_to_f32(cv.condition_has_mu ? 1 : 0);
    std::memcpy(out->data() + kCondProjHeaderElems, cv.condition_w.data(), (size_t) n_embd * sizeof(float));
    if (cv.condition_has_mu && (int64_t) cv.condition_mu.size() == n_embd) {
        std::memcpy(out->data() + kCondProjHeaderElems + n_embd, cv.condition_mu.data(),
                    (size_t) n_embd * sizeof(float));
    }
}

void cond_proj_pack_slot_ext(const ControlVector& cv, int64_t n_embd, int64_t dir2_off,
                             int64_t block_elems, int64_t probe2_rel_off,
                             std::vector<float>* out_cond, std::vector<float>* out_probe2) {
    if (!out_cond || n_embd <= 0) return;
    const int64_t stride = cond_proj_slot_stride(n_embd);
    out_cond->assign((size_t) stride, 0.0f);
    if (out_probe2) out_probe2->assign((size_t) cond_proj_probe2_stride(n_embd), 0.0f);
    uint32_t ext_flags = 0u;
    if (cv.has_rank2() && dir2_off > 0) ext_flags |= kCondProjFlagRank2;
    if (cv.has_condition_probe2() && probe2_rel_off > 0) {
        ext_flags |= kCondProjFlagProbe2;
        if (cv.condition_invert2) ext_flags |= kCondProjFlagInvert2;
        if (cv.condition_has_mu2 && (int64_t) cv.condition_mu2.size() == n_embd)
            ext_flags |= kCondProjFlagMu2;
    }
    (*out_cond)[4]  = i32_bits_to_f32((int32_t)(kCondProjExtMagic | ext_flags));
    (*out_cond)[5]  = cv.condition_threshold2;
    (*out_cond)[6]  = i32_bits_to_f32((int32_t)((uint64_t) dir2_off & 0xFFFFFFFFull));
    (*out_cond)[7]  = i32_bits_to_f32((int32_t)((uint64_t) dir2_off >> 32));
    (*out_cond)[8]  = i32_bits_to_f32((int32_t)((uint64_t) block_elems & 0xFFFFFFFFull));
    (*out_cond)[9]  = i32_bits_to_f32((int32_t)((uint64_t) block_elems >> 32));
    (*out_cond)[10] = i32_bits_to_f32((int32_t)((uint64_t) probe2_rel_off & 0xFFFFFFFFull));
    (*out_cond)[11] = i32_bits_to_f32((int32_t)((uint64_t) probe2_rel_off >> 32));
    /* rec[12]: optional independent probe-2 layer (0 when omitted or == condition_layer for bit-exact legacy). */
    if (cv.has_condition_probe2() && probe2_rel_off > 0 &&
        cv.condition_probe2_layer >= 1 && cv.condition_probe2_layer != cv.condition_layer) {
        (*out_cond)[12] = i32_bits_to_f32((int32_t) cv.condition_probe2_layer);
    }
    if (!cv.has_condition()) {
        (*out_cond)[0] = i32_bits_to_f32(-1);
        return;
    }
    (*out_cond)[0] = i32_bits_to_f32((int32_t) cv.condition_layer);
    (*out_cond)[1] = cv.condition_threshold;
    (*out_cond)[2] = i32_bits_to_f32(cv.condition_invert ? 1 : 0);
    (*out_cond)[3] = i32_bits_to_f32(cv.condition_has_mu ? 1 : 0);
    std::memcpy(out_cond->data() + kCondProjHeaderElems, cv.condition_w.data(), (size_t) n_embd * sizeof(float));
    if (cv.condition_has_mu && (int64_t) cv.condition_mu.size() == n_embd) {
        std::memcpy(out_cond->data() + kCondProjHeaderElems + n_embd, cv.condition_mu.data(),
                    (size_t) n_embd * sizeof(float));
    }
    if (out_probe2 && cv.has_condition_probe2()) {
        std::memcpy(out_probe2->data(), cv.condition_w2.data(), (size_t) n_embd * sizeof(float));
        if (cv.condition_has_mu2 && (int64_t) cv.condition_mu2.size() == n_embd) {
            std::memcpy(out_probe2->data() + n_embd, cv.condition_mu2.data(),
                        (size_t) n_embd * sizeof(float));
        }
    }
}

RadControlVector control_vector_view(const ControlVector& cv, const float* dir_device,
                                     const CastDevice* cast_dev) {
    RadControlVector v{};
    v.dir = dir_device;
    v.scales = cv.scales.data();
    v.n_embd = cv.n_embd;
    v.n_layers = cv.n_layers;
    if (cv.dir_streams > 1) v.cast_flags |= (1u << 14);
    if (cast_dev && cast_dev->base && cv.has_cast()) {
        v.cast_dir          = cast_dev->dir;
        v.cast_router       = cast_dev->router;
        v.cast_rmap         = cast_dev->rmap;
        v.cast_seq_route    = cast_dev->seq_route;
        v.cast_router_layer = cv.cast_router_layer;
        v.cast_n_routes     = cv.cast_n_routes;
        v.cast_n_experts    = cv.cast_n_experts;
        v.cast_max_slots    = (cast_dev->seq_total_elems > 0)
                                  ? cast_dev->seq_total_elems
                                  : (int64_t)(kCastMaxSeqSlots + kCastPerTokCap);
        v.cast_first        = cv.cast_first;
        v.cast_last         = cv.cast_last;
        v.cast_min_margin   = cv.cast_min_margin;
        const int64_t sm_q  = std::clamp<int64_t>((int64_t) std::llround((double) cv.cast_soft_margin * 1000.0), 0, 4095);
        const int64_t t2_q  = (cv.cast_top2_min_score > 0.0f)
            ? std::clamp<int64_t>((int64_t) std::llround((double) cv.cast_top2_min_score * 1000.0), 1, 4095)
            : 0;
        v.cast_flags       |= 1u | ((uint32_t) t2_q << 1) | ((uint32_t) sm_q << 16);
        if (cv.cast_has_steer_geom)  v.cast_flags |= (1u << 13);
        if (cv.cast_dir_streams > 1) v.cast_flags |= (1u << 15);
        if (cv.has_cast_gates())     v.cast_flags |= (1u << 28);
        if (cv.has_cast_ood())       v.cast_flags |= (cast_ood_rank_to_code(cv.cast_ood_rank) << 29);
    }
    const bool pack_gate_layer =
        cv.has_cast_gates() && cv.cast_gate_layer >= 1 && cv.cast_gate_layer != cv.cast_router_layer;
    if (cv.cond_n_slots > 0 || cv.cast_router_full_stream || cv.cast_ood_whiten_mode > 0 ||
        cv.cast_gate_full_stream || cv.cast_gate_per_gate_mu || pack_gate_layer) {
        const uint64_t lo = (uint64_t) v.cast_max_slots & 0xFFFFFFFFull;
        uint64_t hi = (uint64_t) (uint32_t) (cv.cond_n_slots & 0xFFFF);
        if (cv.cast_router_full_stream) hi |= (1ull << 16);                                     /* bit 48 */
        hi |= ((uint64_t)(cv.cast_ood_whiten_mode & 3) << 17);                                  /* bits 49..50 */
        if (cv.cast_gate_full_stream)   hi |= (1ull << 19);                                     /* bit 51 */
        if (cv.cast_gate_per_gate_mu)   hi |= (1ull << 20);                                     /* bit 52 */
        if (pack_gate_layer)            hi |= ((uint64_t)(cv.cast_gate_layer & 0x3FF) << 21);   /* bits 53..62 */
        v.cast_max_slots = (int64_t) ((hi << 32) | lo);
    }
    return v;
}

bool control_vector_upload_cast(const ControlVector& cv, int rank, CastDevice* out) {
    if (!out || !cv.has_cast()) return false;
    *out = CastDevice{};
    auto align64 = [](int64_t x) { return (x + 63) & ~63ll; };
    const int64_t b_dir    = (int64_t) cv.cast_dir_data.size() * 4;
    const int64_t b_router = (int64_t) cv.cast_router_data.size() * 4;
    const int64_t b_rmap   = (int64_t) cv.cast_rmap.size() * 4;
    const int64_t b_seq    = kCastSeqRouteBytes;
    const bool need_ood    = cv.has_cast_ood();
    const bool need_gates  = cv.has_cast_gates();
    const int64_t off_dir    = 0;
    const int64_t off_router = align64(off_dir + b_dir);
    const int64_t off_rmap   = align64(off_router + b_router);
    const int64_t off_seq    = align64(off_rmap + b_rmap);
    int64_t tail = off_seq + b_seq;
    const int64_t off_ood         = off_seq + kCastOodDistOffBytes;
    const int64_t off_gate_state  = off_seq + kCastGateStateOffBytes;
    const int64_t off_gate_scores = off_seq + kCastGateScoresOffBytes;
    const int64_t off_gate_u      = off_seq + kCastGateUOffBytes;
    const int64_t off_gate_tbl    = off_seq + kCastGateTblOffBytes;
    const int64_t b_gate_tbl      = need_gates ? (int64_t) cv.cast_gate_tbl.size() * 4 : 0;
    if (need_gates) {
        tail = off_gate_tbl + b_gate_tbl;
    } else if (need_ood) {
        tail = off_ood + kCastOodDistBytes;
    }
    const bool need_fact = cv.cast_factorized_output_route;
    int64_t off_out_route = 0;
    int64_t seq_total_elems = kCastMaxSeqSlots + kCastPerTokCap;
    if (need_fact) {
        off_out_route = align64(tail);
        const int64_t b_out_block = (int64_t)(kCastMaxSeqSlots + kCastFactMetaElems) * 4;
        tail = off_out_route + b_out_block;
        seq_total_elems = (off_out_route - off_seq) / 4 + kCastMaxSeqSlots + kCastFactMetaElems;
    }
    const int64_t total = align64(tail);

    std::vector<uint8_t> staging((size_t) total, 0);
    std::memcpy(staging.data() + off_dir,    cv.cast_dir_data.data(),    (size_t) b_dir);
    std::memcpy(staging.data() + off_router, cv.cast_router_data.data(), (size_t) b_router);
    std::memcpy(staging.data() + off_rmap,   cv.cast_rmap.data(),        (size_t) b_rmap);
    int32_t* seq_init = (int32_t*)(staging.data() + off_seq);
    for (int i = 0; i < kCastMaxSeqSlots + kCastPerTokCap; ++i) seq_init[i] = -1;
    if (need_gates) {
        float* sc_init = (float*)(staging.data() + off_gate_scores);
        const int64_t n_sc = (int64_t) kCastPerTokCap * kCastMaxTokenGates;
        for (int64_t i = 0; i < n_sc; ++i) sc_init[i] = std::nanf("");
        std::memcpy(staging.data() + off_gate_tbl, cv.cast_gate_tbl.data(), (size_t) b_gate_tbl);
    }
    if (need_fact) {
        int32_t* out_init = (int32_t*)(staging.data() + off_out_route);
        for (int i = 0; i < kCastMaxSeqSlots; ++i) out_init[i] = -1;
        int32_t* fmeta = out_init + kCastMaxSeqSlots;
        fmeta[0] = kCastFactMetaMagic;
        fmeta[1] = (int32_t) cv.cast_think_route_mask;
        fmeta[2] = (int32_t) cv.cast_output_route_mask;
        fmeta[3] = (cv.cast_output_min_margin >= 0.0f && std::isfinite(cv.cast_output_min_margin))
                       ? f32_to_i32_bits(cv.cast_output_min_margin)
                       : -1;
        fmeta[4] = kCastMaxSeqSlots;
    }

    void* d = rad_dev_alloc(total, RAD_MEM_DEVICE);
    if (!d) {
        RAD_ERR("control vector CAST: rank %d: could not allocate %.2f MiB", rank,
                (double) total / (1024.0 * 1024.0));
        return false;
    }
    RadStream s = nullptr;
    if (rad_stream_create(&s, 0) < 0) {
        rad_dev_free(d, RAD_MEM_DEVICE);
        return false;
    }
    const int rc = rad_memcpy_async(d, staging.data(), total, s);
    rad_stream_sync(s);
    rad_stream_destroy(s);
    if (rc < 0) {
        RAD_ERR("control vector CAST: rank %d: upload failed: %s", rank, rad_dev_last_error());
        rad_dev_free(d, RAD_MEM_DEVICE);
        return false;
    }
    uint8_t* p = (uint8_t*) d;
    out->base        = d;
    out->dir         = (const float*)(p + off_dir);
    out->router      = (const float*)(p + off_router);
    out->rmap        = (const int32_t*)(p + off_rmap);
    out->seq_route       = (int32_t*)(p + off_seq);
    out->seq_out_route   = need_fact ? (int32_t*)(p + off_out_route) : nullptr;
    out->seq_total_elems = seq_total_elems;
    out->ood_dist        = (need_ood || need_gates) ? (float*)(p + off_ood) : nullptr;
    out->gate_state  = need_gates ? (float*)(p + off_gate_state) : nullptr;
    out->gate_scores = need_gates ? (float*)(p + off_gate_scores) : nullptr;
    out->gate_u      = need_gates ? (float*)(p + off_gate_u) : nullptr;
    out->gate_tbl    = need_gates ? (const float*)(p + off_gate_tbl) : nullptr;
    out->bytes       = total;
    return true;
}

void cast_pack_gate_table(const std::vector<CastTokenGateConfig>& gates,
                          int gate_layer, int64_t n_embd,
                          const float* mu, const float* w,
                          int stride, std::vector<float>* out,
                          bool full_stream, bool per_gate_mu, int64_t hc) {
    if (!out || n_embd <= 0 || stride <= 0) return;
    const int K = std::min<int>((int) gates.size(), std::min(stride, kCastMaxTokenGates));
    const bool fs = full_stream && hc > 1;
    const int64_t gw = fs ? (hc * n_embd) : n_embd;
    const int64_t mu_vecs = per_gate_mu ? stride : 1;
    out->assign((size_t)(kCastGateTblHeaderElems + (mu_vecs + stride) * gw), 0.0f);
    (*out)[0] = (float) K;
    (*out)[1] = (float) gate_layer;
    (*out)[2] = (float)((per_gate_mu ? 1 : 0) | (fs ? 2 : 0));
    for (int k = 0; k < kCastMaxTokenGates; ++k) {
        float* cfg = out->data() + 16 + k * 16;
        if (k < K) {
            const CastTokenGateConfig& g = gates[(size_t) k];
            cfg[0]  = g.kp;
            cfg[1]  = g.ki;
            cfg[2]  = g.kd;
            cfg[3]  = g.gamma;
            cfg[4]  = g.i_max;
            cfg[5]  = g.u_max;
            cfg[6]  = g.threshold;
            cfg[7]  = g.bias;
            cfg[8]  = (float) (g.phase_mask & 0xFFu);
            cfg[9]  = (float) g.expert_idx;
            cfg[10] = (float) g.inject_mode;
            cfg[11] = g.target_proj;
            cfg[12] = g.soft_ramp ? 1.0f : 0.0f;
            cfg[13] = g.tau_hi;
            cfg[14] = g.sign;
            cfg[15] = g.scale;
        } else {
            cfg[8]  = 0.0f;   /* phase_mask = 0 => never eligible */
            cfg[9]  = -1.0f;  /* expert_idx = -1 */
        }
    }
    if (mu) {
        const size_t mu_elems = (size_t)((per_gate_mu ? K : 1) * gw);
        std::memcpy(out->data() + kCastGateTblHeaderElems, mu, mu_elems * sizeof(float));
    }
    if (w && K > 0)
        std::memcpy(out->data() + kCastGateTblHeaderElems + mu_vecs * gw, w,
                    (size_t)(K * gw) * sizeof(float));
}

int cast_pid_commit_rows(const std::vector<CastTokenGateConfig>& gates,
                         int stride, int card, int max_slots,
                         const float* row_scores, int n_committed_rows,
                         float* pid_state, float* pid_last_u) {
    if (!row_scores || !pid_state || card < 0 || card >= max_slots ||
        n_committed_rows <= 0 || stride <= 0)
        return 0;
    const int K = std::min<int>((int) gates.size(), stride);
    int updated = 0;
    for (int j = 0; j < n_committed_rows; ++j) {
        for (int k = 0; k < K; ++k) {
            const float sc = row_scores[(size_t)(j * stride + k)];
            if (!std::isfinite(sc)) continue; /* phase-ineligible row => no state advance */
            const CastTokenGateConfig& g = gates[(size_t) k];
            float* st = pid_state + (size_t)((card * stride + k) * 2);
            if (g.soft_ramp) {
                float e_t = 0.0f;
                if (g.tau_hi > g.threshold) {
                    const float t = (sc - g.threshold) / (g.tau_hi - g.threshold);
                    e_t = t < 0.0f ? 0.0f : (t > 1.0f ? 1.0f : t);
                } else {
                    e_t = (sc >= g.threshold) ? 1.0f : 0.0f;
                }
                const bool pid_on = (g.ki != 0.0f || g.kd != 0.0f || g.gamma != 0.0f);
                if (!pid_on) {
                    if (pid_last_u) pid_last_u[(size_t)(card * stride + k)] = e_t * g.scale;
                    st[0] = 0.0f;
                    st[1] = e_t;
                } else {
                    const float u_raw = g.kp * e_t + g.ki * st[0] + g.kd * (e_t - st[1]);
                    float I_next = g.gamma * st[0] + e_t;
                    if (I_next < 0.0f) I_next = 0.0f;
                    if (I_next > g.i_max) I_next = g.i_max;
                    if (pid_last_u) {
                        float u_c = u_raw < 0.0f ? 0.0f : (u_raw > g.u_max ? g.u_max : u_raw);
                        pid_last_u[(size_t)(card * stride + k)] = u_c * g.scale;
                    }
                    st[0] = I_next;
                    st[1] = e_t;
                }
                ++updated;
                continue;
            }
            const float e = sc - g.threshold;
            float I_next = g.gamma * st[0] + e;
            if (I_next < 0.0f) I_next = 0.0f;
            if (I_next > g.i_max) I_next = g.i_max;
            if (pid_last_u) {
                const float p_term = g.kp * (e > 0.0f ? e : 0.0f);
                const float i_term = g.ki * I_next;
                const float d_err  = e - st[1];
                const float d_term = g.kd * (d_err > 0.0f ? d_err : 0.0f);
                float u = p_term + i_term + d_term;
                if (u < 0.0f) u = 0.0f;
                if (u > g.u_max) u = g.u_max;
                pid_last_u[(size_t)(card * stride + k)] = u;
            }
            st[0] = I_next;
            st[1] = e;
            ++updated;
        }
    }
    return updated;
}

void control_vector_free_cast(CastDevice* cd) {
    if (cd && cd->base) {
        rad_dev_free(cd->base, RAD_MEM_DEVICE);
        *cd = CastDevice{};
    }
}

#ifdef RAD_OMNI_ONLY
bool control_vector_upload_draft_cvec(const ControlVector& cv, int n_slots,
                                      const std::vector<float>* init_slot_dir,
                                      int draft_layers_hint, int rank,
                                      DraftCvecDevice* out) {
    if (!out) return false;
    *out = DraftCvecDevice{};
    const bool has_cast   = cv.has_draft_cvec_cast();
    const bool has_manual = (n_slots > 0) || cv.has_draft_cvec_manual();
    if (!has_cast && !has_manual) return false;
    const int64_t n_embd = cv.n_embd;
    if (n_embd <= 0) return false;
    const int eff_layers = cv.draft_cvec_n_layers > 0 ? cv.draft_cvec_n_layers : draft_layers_hint;
    if (eff_layers < 1 || eff_layers > kDraftCvecMaxLayers) return false;
    const int eff_slots = has_manual ? (n_slots > 0 ? std::min(n_slots, kCvecMaxSlots) : 1) : 0;
    const int32_t n_sites = 1; /* Phase 2A: sel_h only (site == L_D) */

    auto align64 = [](int64_t x) { return (x + 63ll) & ~63ll; };
    const int64_t b_cdir  = has_cast ? (int64_t) cv.draft_cvec_cast_dir.size() * 4ll : 0ll;
    const int64_t b_crmap = has_cast ? (int64_t) cv.draft_cvec_rmap.size() * 4ll : 0ll;
    const int64_t b_sdir  = has_manual ? ((int64_t) n_sites * (int64_t) eff_slots * n_embd * 4ll) : 0ll;
    const int64_t off_cdir  = 0;
    const int64_t off_crmap = align64(off_cdir + b_cdir);
    const int64_t off_sdir  = align64(off_crmap + b_crmap);
    const int64_t total     = align64(off_sdir + b_sdir);
    if (total <= 0) return false;

    std::vector<uint8_t> staging((size_t) total, 0u);
    if (has_cast) {
        std::memcpy(staging.data() + off_cdir, cv.draft_cvec_cast_dir.data(), (size_t) b_cdir);
        std::memcpy(staging.data() + off_crmap, cv.draft_cvec_rmap.data(), (size_t) b_crmap);
    }
    if (has_manual) {
        if (init_slot_dir && !init_slot_dir->empty()) {
            const size_t n_cp = std::min<size_t>((size_t) b_sdir,
                                                 init_slot_dir->size() * sizeof(float));
            std::memcpy(staging.data() + off_sdir, init_slot_dir->data(), n_cp);
        } else if (cv.has_draft_cvec_manual() && (int64_t) cv.draft_cvec_dir.size() == n_embd) {
            std::memcpy(staging.data() + off_sdir, cv.draft_cvec_dir.data(),
                        (size_t) n_embd * sizeof(float));
        }
    }

    void* d = rad_dev_alloc(total, RAD_MEM_DEVICE);
    if (!d) {
        RAD_ERR("control vector draft_cvec: rank %d: could not allocate %.2f MiB", rank,
                (double) total / (1024.0 * 1024.0));
        return false;
    }
    RadStream s = nullptr;
    if (rad_stream_create(&s, 0) < 0) {
        rad_dev_free(d, RAD_MEM_DEVICE);
        return false;
    }
    const int rc = rad_memcpy_async(d, staging.data(), total, s);
    const int sy = rad_stream_sync(s);
    rad_stream_destroy(s);
    if (rc < 0 || sy < 0) {
        RAD_ERR("control vector draft_cvec: rank %d: upload failed: %s", rank,
                rad_dev_last_error());
        rad_dev_free(d, RAD_MEM_DEVICE);
        return false;
    }

    uint8_t* p = static_cast<uint8_t*>(d);
    out->base           = d;
    out->cast_dir       = has_cast ? reinterpret_cast<const float*>(p + off_cdir) : nullptr;
    out->cast_rmap      = has_cast ? reinterpret_cast<const int32_t*>(p + off_crmap) : nullptr;
    out->slot_dir       = has_manual ? reinterpret_cast<float*>(p + off_sdir) : nullptr;
    out->n_draft_layers = (int32_t) eff_layers;
    out->site_first     = (int32_t) eff_layers;
    out->site_last      = (int32_t) eff_layers;
    out->n_sites        = n_sites;
    out->n_routes       = has_cast ? (int32_t) cv.draft_cvec_n_routes : 0;
    out->n_experts      = has_cast ? (int32_t) cv.draft_cvec_n_experts : 0;
    out->n_slots        = (int32_t) eff_slots;
    out->n_embd         = n_embd;
    out->bytes          = total;
    return true;
}

void control_vector_free_draft_cvec(DraftCvecDevice* dd) {
    if (dd && dd->base) {
        rad_dev_free(dd->base, RAD_MEM_DEVICE);
        *dd = DraftCvecDevice{};
    }
}

bool dflash_capture_extract_verify_rows(
    const void* b_hout_base, size_t row_bytes, int64_t hout_rows,
    const float* logits_f32, int64_t vocab_size, int64_t logits_pitch,
    const int32_t* draft_tokens, int32_t n_spec, int32_t n_accepted, int32_t bonus_tok,
    int32_t top_k,
    int32_t* out_n_valid,
    std::vector<int32_t>* out_target_toks,
    std::vector<uint8_t>* out_hout,
    std::vector<float>*   out_z_tgt,
    std::vector<int32_t>* out_top_ids,
    std::vector<float>*   out_top_logits) {
    if (!b_hout_base || row_bytes == 0 || !draft_tokens || n_spec <= 0 ||
        n_accepted < 0 || n_accepted > n_spec || top_k < 0)
        return false;
    const int32_t n_valid = std::min<int32_t>(n_accepted + 1, n_spec);
    if (hout_rows < (int64_t) n_valid) return false;
    if (logits_f32 && (vocab_size <= 0 || logits_pitch < vocab_size)) return false;

    if (out_n_valid) *out_n_valid = n_valid;
    if (out_target_toks) {
        out_target_toks->resize((size_t) n_valid);
        /* Causal alignment: verify row r = k - 1 (having consumed [anchor, d_1..d_{k-1}])
         * predicts token y_k: for r < n_accepted, y_k == draft_tokens[r]; for r == n_accepted,
         * y_k == bonus_tok (the target's corrective token). */
        for (int32_t r = 0; r < n_valid; ++r) {
            (*out_target_toks)[(size_t) r] = (r < n_accepted) ? draft_tokens[r] : bonus_tok;
        }
    }
    if (out_hout) {
        out_hout->resize((size_t) n_valid * row_bytes);
        /* Exact b_hout[0..n_valid-1] = b_hout[k - 1] for k = 1..n_valid! */
        std::memcpy(out_hout->data(), b_hout_base, (size_t) n_valid * row_bytes);
    }
    if (logits_f32 && vocab_size > 0) {
        const int32_t eff_k = (int32_t) std::min<int64_t>((int64_t) top_k, vocab_size);
        if (out_z_tgt)      out_z_tgt->assign((size_t) n_valid, 0.0f);
        if (out_top_ids)    out_top_ids->assign((size_t) n_valid * (size_t) eff_k, -1);
        if (out_top_logits) out_top_logits->assign((size_t) n_valid * (size_t) eff_k, -INFINITY);
        std::vector<std::pair<float, int32_t>> top_buf;
        top_buf.reserve((size_t) eff_k + 1u);
        for (int32_t r = 0; r < n_valid; ++r) {
            const float* row = logits_f32 + (int64_t) r * logits_pitch;
            double m = -std::numeric_limits<double>::infinity();
            for (int64_t v = 0; v < vocab_size; ++v) {
                const double x = (double) row[v];
                if (x > m) m = x;
            }
            double sum_exp = 0.0;
            if (std::isfinite(m)) {
                for (int64_t v = 0; v < vocab_size; ++v)
                    sum_exp += std::exp((double) row[v] - m);
            }
            if (out_z_tgt)
                (*out_z_tgt)[(size_t) r] = (sum_exp > 0.0) ? (float)(m + std::log(sum_exp)) : 0.0f;
            if (eff_k > 0 && out_top_ids && out_top_logits) {
                top_buf.clear();
                for (int64_t v = 0; v < vocab_size; ++v) {
                    const float val = row[v];
                    if ((int32_t) top_buf.size() < eff_k) {
                        top_buf.emplace_back(val, (int32_t) v);
                        if ((int32_t) top_buf.size() == eff_k) {
                            std::make_heap(top_buf.begin(), top_buf.end(),
                                           [](const auto& a, const auto& b) {
                                               return a.first > b.first ||
                                                      (a.first == b.first && a.second < b.second);
                                           });
                        }
                    } else if (val > top_buf.front().first) {
                        std::pop_heap(top_buf.begin(), top_buf.end(),
                                      [](const auto& a, const auto& b) {
                                          return a.first > b.first ||
                                                 (a.first == b.first && a.second < b.second);
                                      });
                        top_buf.back() = { val, (int32_t) v };
                        std::push_heap(top_buf.begin(), top_buf.end(),
                                       [](const auto& a, const auto& b) {
                                           return a.first > b.first ||
                                                  (a.first == b.first && a.second < b.second);
                                       });
                    }
                }
                std::sort(top_buf.begin(), top_buf.end(),
                          [](const auto& a, const auto& b) {
                              return a.first > b.first ||
                                     (a.first == b.first && a.second < b.second);
                          });
                for (int32_t j = 0; j < eff_k; ++j) {
                    (*out_top_ids)[(size_t) r * (size_t) eff_k + (size_t) j]    = top_buf[(size_t) j].second;
                    (*out_top_logits)[(size_t) r * (size_t) eff_k + (size_t) j] = top_buf[(size_t) j].first;
                }
            }
        }
    }
    return true;
}
#endif

const float* control_vector_upload(const ControlVector& cv, int rank) {
    if (!cv.loaded()) return nullptr;
    const int64_t bytes = (int64_t) cv.dir.size() * 4;
    void* d = rad_dev_alloc(bytes, RAD_MEM_DEVICE);
    if (!d) {
        RAD_ERR("control vector: rank %d: could not allocate %.2f MiB on the card for the "
                "directions", rank, (double) bytes / (1024.0 * 1024.0));
        return nullptr;
    }
    RadStream s = nullptr;
    if (rad_stream_create(&s, 0) < 0) {
        rad_dev_free(d, RAD_MEM_DEVICE);
        return nullptr;
    }
    const int rc = rad_memcpy_async(d, cv.dir.data(), bytes, s);
    rad_stream_sync(s);
    rad_stream_destroy(s);
    if (rc < 0) {
        RAD_ERR("control vector: rank %d: uploading the directions failed: %s", rank,
                rad_dev_last_error());
        rad_dev_free(d, RAD_MEM_DEVICE);
        return nullptr;
    }
    return (const float*) d;
}

uint64_t control_vector_salt(const ControlVector& cv) {
    if (!cv.loaded()) return 0;
    if (cv.mode == CvecMode::Cast && cv.cast_salt) return cv.cast_salt;
    uint64_t h = hash_table(cv);
    if (cv.mode == CvecMode::Add) h = fnv("add", 3, h);
    return h | 1ull;
}

uint64_t control_vector_combine_salt(uint64_t first, uint64_t second) {
    if (second == 0) return first;
    uint64_t h = fnv(&first, sizeof(first));
    h = fnv(&second, sizeof(second), h);
    h = fnv("stack2", 6, h);
    return h | 1ull;
}

int control_vector_check_kernels(const Program& p, std::string* why, uint64_t required) {
    for (size_t i = 1; i < p.ops.size(); ++i) {
        const OpInfo& oi = p.ops[i];
        if (oi.op != "hc_project") continue;
        for (const Band& b : oi.bands)
            for (const Resolved& r : b.dom) {
                if (!r.row || !r.row->info ||
                    (r.row->info->capabilities & required) == required)
                    continue;
                if (why) {
                    const uint64_t miss = required & ~r.row->info->capabilities;
                    *why = std::string("kernel '") + r.row->info->name + "' of '" + r.row->plugin +
                           (miss & RAD_KERNEL_CAP_CVEC_ROW_OFFSET
                                ? "' does not take a per-row direction offset, so it would project "
                                  "every slot along slot 0; build the kernel libraries with this "
                                  "engine"
                                : "' does not support additive control-vector steering; build the "
                                  "kernel libraries with this engine");
                }
                return RAD_E_UNSUPPORTED;
            }
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ slots */
std::vector<float> control_vector_base_scales(const ControlVector& cv) {
    std::vector<float> base = cv.scales;
    for (float& b : base)
        b = b == 0.0f ? 1.0f : std::fabs(b);
    if (!base.empty()) base[0] = 0.0f;
    return base;
}

int control_vector_fold(const ControlVector& cv, std::vector<float>* rows, std::string* err,
                        const std::vector<float>* base, int64_t target_streams) {
    const auto fail = [err](const std::string& why) {
        if (err) *err = why;
        return RAD_E_INVAL;
    };
    const int64_t src_streams = cv.dir_streams > 1 ? cv.dir_streams : 1;
    const int64_t dst_streams = target_streams > 0 ? target_streams : src_streams;
    const int64_t src_w = cv.n_embd * src_streams;
    const int64_t dst_w = cv.n_embd * dst_streams;
    if (!cv.loaded() || (int64_t) cv.norms.size() != cv.n_layers ||
        (int64_t) cv.dir.size() != cv.n_layers * src_w ||
        (base && (int64_t) base->size() != cv.n_layers))
        return fail("control vector: no directions to fold");
    if (src_streams != dst_streams && src_streams != 1)
        return fail("control vector: stream count mismatch (" + std::to_string(src_streams) +
                    " vs " + std::to_string(dst_streams) + ")");
    const float strength = cv.user_scale;
    if (cv.mode == CvecMode::Project) {
        if (!(strength > 0.0f) || !std::isfinite(strength))
            return fail("control vector: its scale is not a positive number");
    } else {
        if (strength == 0.0f || !std::isfinite(strength))
            return fail("control vector: its scale must be a finite nonzero number");
    }
    if (cv.first < 1 || cv.last < cv.first || cv.last >= cv.n_layers)
        return fail("control vector: the layer range " + std::to_string(cv.first) + ":" +
                    std::to_string(cv.last) + " is empty or outside layers 1.." +
                    std::to_string(cv.n_layers - 1));
    rows->assign((size_t) (cv.n_layers * dst_w), 0.0f);
    for (int64_t l = cv.first; l <= cv.last; ++l) {
        const float norm = cv.norms[(size_t) l];
        if (norm == 0.0f)
            return fail("control vector: the range includes layer " + std::to_string(l) +
                        ", which has no direction in the file");
        const float b = base ? (*base)[(size_t) l] : 1.0f;
        /* Project appears quadratically (sqrt), add appears linearly (signed). */
        const float g = cv.mode == CvecMode::Add ? (norm * strength) / b
                                                 : std::sqrt((norm * strength) / b);
        if (!std::isfinite(g) || (cv.mode == CvecMode::Project ? !(g > 0.0f) : g == 0.0f))
            return fail("control vector: layer " + std::to_string(l) + "'s scale is out of range");
        if (src_streams == dst_streams) {
            for (int64_t i = 0; i < dst_w; ++i)
                (*rows)[(size_t) (l * dst_w + i)] = cv.dir[(size_t) (l * src_w + i)] * g;
        } else {
            /* Broadcast [n_embd] identically across all dst_streams streams. */
            for (int64_t s = 0; s < dst_streams; ++s)
                for (int64_t i = 0; i < cv.n_embd; ++i)
                    (*rows)[(size_t) (l * dst_w + s * cv.n_embd + i)] =
                        cv.dir[(size_t) (l * cv.n_embd + i)] * g;
        }
    }
    return RAD_OK;
}

int control_vector_fold_rank2(const ControlVector& cv, std::vector<float>* rows2, std::string* err,
                              const std::vector<float>* base, int64_t target_streams) {
    const auto fail = [err](const std::string& why) {
        if (err) *err = why;
        return RAD_E_INVAL;
    };
    const int64_t src_streams = cv.dir_streams > 1 ? cv.dir_streams : 1;
    const int64_t dst_streams = target_streams > 0 ? target_streams : src_streams;
    const int64_t src_w = cv.n_embd * src_streams;
    const int64_t dst_w = cv.n_embd * dst_streams;
    if (!cv.loaded() || (base && (int64_t) base->size() != cv.n_layers))
        return fail("control vector: no rank-2 directions to fold");
    if (src_streams != dst_streams && src_streams != 1)
        return fail("control vector: stream count mismatch (" + std::to_string(src_streams) +
                    " vs " + std::to_string(dst_streams) + ")");
    rows2->assign((size_t)(cv.n_layers * dst_w), 0.0f);
    if (!cv.has_rank2()) return RAD_OK;
    if (cv.mode != CvecMode::Project)
        return fail("control vector: rank-2 folding requires mode 'project'");
    const float strength = cv.user_scale;
    if (!(strength > 0.0f) || !std::isfinite(strength))
        return fail("control vector: its scale is not a positive number");
    if (cv.first < 1 || cv.last < cv.first || cv.last >= cv.n_layers)
        return fail("control vector: rank-2 layer range out of bounds");
    for (int64_t l = cv.first; l <= cv.last; ++l) {
        const float norm2 = cv.norms2[(size_t) l];
        if (norm2 == 0.0f) continue;
        const float b = base ? (*base)[(size_t) l] : 1.0f;
        const float g = std::sqrt((norm2 * strength) / b);
        if (!std::isfinite(g) || !(g > 0.0f))
            return fail("control vector: layer " + std::to_string(l) + "'s rank-2 scale is out of range");
        if (src_streams == dst_streams) {
            for (int64_t i = 0; i < dst_w; ++i)
                (*rows2)[(size_t)(l * dst_w + i)] = cv.dir2[(size_t)(l * src_w + i)] * g;
        } else {
            for (int64_t s = 0; s < dst_streams; ++s)
                for (int64_t i = 0; i < cv.n_embd; ++i)
                    (*rows2)[(size_t)(l * dst_w + s * cv.n_embd + i)] =
                        cv.dir2[(size_t)(l * cv.n_embd + i)] * g;
        }
    }
    return RAD_OK;
}

bool control_vector_name_ok(const std::string& name) {
    if (name.empty() || name.size() > 64) return false;
    for (const char c : name)
        if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
              c == '.' || c == '_' || c == '-'))
            return false;
    return name != "true" && name != "false" && name != "on" && name != "off";
}

struct CvecSlots::State {
    struct Slot {
        std::string   name;           /* "": free */
        ControlVector cv;             /* the directions kept for a re-tune */
        uint64_t      salt = 0;
        int           refs = 0;
        bool          busy = false;   /* being written */
        bool          failed = false;
    };
    std::mutex              change;   /* one install, re-tune or removal at a time */
    mutable std::mutex      mu;       /* everything below */
    std::condition_variable cv;       /* a slot stopped being busy, or the table closed */
    std::vector<Slot>       slots;
    std::string             arch;
    int64_t                 n_embd = 0, n_layers = 0, n_hc = 1;
    std::vector<float>      base;             /* the table's scale per layer */
    bool                    allow_add = true; /* kernels advertise RAD_KERNEL_CAP_CVEC_ADD */
    bool                    cond_ext = false; /* device table carries extended cond_tbl + dir2 arena */
    int64_t                 dir2_off = 0;     /* float offset from u1 to u2 when cond_ext */
    bool                    closed = false;
#ifdef RAD_OMNI_ONLY
    DraftWriter             draft_writer;
    int                     draft_layers_hint = 0;
    bool                    draft_slots_ready = false;
#endif

    int find(const std::string& name) const {
        for (size_t i = 0; i < slots.size(); ++i)
            if (!slots[i].name.empty() && slots[i].name == name) return (int) i;
        return -1;
    }

    /* The write of a validated vector into `slot`, which the caller found free to change and holds
     * `change` for. `lk` holds `mu` on entry and exit. */
    int write_slot(std::unique_lock<std::mutex>& lk, int slot, const std::string& name,
                   const ControlVector& next, const std::vector<float>& rows,
                   const std::vector<float>& rows2, const std::vector<float>& cond_rec,
                   const std::vector<float>& probe2_rec,
                   const CondExtWriter& write, std::string* err) {
        Slot& x = slots[(size_t) slot];
        const bool fresh = x.name.empty();
        x.name = name;
        x.busy = true;                /* from here a request naming it waits */
#ifdef RAD_OMNI_ONLY
        const bool run_draft = draft_slots_ready && (bool) draft_writer;
        DraftWriter dw_local = run_draft ? draft_writer : DraftWriter{};
#endif
        lk.unlock();
        int rc = RAD_E_DEVICE;
        bool trunk_written = false;
        try {
            rc = write(slot, rows, rows2, cond_rec, probe2_rec, err);
            trunk_written = (rc == RAD_OK);
#ifdef RAD_OMNI_ONLY
            if (rc == RAD_OK && run_draft) {
                const std::vector<float> empty_draft;
                const std::vector<float>& dvec =
                    next.has_draft_cvec_manual() ? next.draft_cvec_dir : empty_draft;
                rc = dw_local(slot, dvec, err);
            }
#endif
        } catch (const std::exception& e) {
            if (err) *err = std::string("control vector: writing the slot failed: ") + e.what();
            rc = RAD_E_DEVICE;
        }
        ControlVector keep;
        uint64_t salt = 0;
        if (rc == RAD_OK) {
            keep = next;
            salt = fnv(base.data(), base.size() * sizeof(float),
                       fnv(rows.data(), rows.size() * sizeof(float)));
            if (next.mode == CvecMode::Add) salt = fnv("add", 3, salt);
            if (next.has_condition()) {
                salt = fnv("cond", 4, salt);
                salt = fnv(cond_rec.data(), cond_rec.size() * sizeof(float), salt);
                if (next.has_condition_probe2() && !probe2_rec.empty()) {
                    salt = fnv("probe2", 6, salt);
                    salt = fnv(probe2_rec.data(), probe2_rec.size() * sizeof(float), salt);
                }
            }
            if (next.has_rank2() && !rows2.empty()) {
                salt = fnv("rank2", 5, salt);
                salt = fnv(rows2.data(), rows2.size() * sizeof(float), salt);
            }
            salt |= 1ull;
        }
        lk.lock();
        x.busy = false;
        if (rc == RAD_OK) {
            x.cv = std::move(keep);
            x.salt = salt;
            x.failed = false;
        } else if (rc == RAD_E_STATE && !trunk_written) {
            if (fresh) x = Slot{};    /* nothing was written: as it was */
        } else {
            x.failed = true;
            x.salt = 0;
            RAD_ERR("control vector: slot %d ('%s') could not be written and is unusable until it "
                    "is uploaded again or deleted", slot, name.c_str());
        }
        cv.notify_all();
        return rc;
    }

    /* Why slot `i` may not be changed now, as RAD_E_STATE, else RAD_OK. Under `mu`. */
    int changeable(int i, std::string* err) const {
        const Slot& x = slots[(size_t) i];
        if (closed) {
            if (err) *err = "the engine is stopping";
            return RAD_E_STATE;
        }
        if (x.refs > 0) {
            if (err) *err = "control vector '" + x.name + "' is in use by " +
                            std::to_string(x.refs) + " request" + (x.refs == 1 ? "" : "s") +
                            " (running or queued); retry when they have finished";
            return RAD_E_STATE;
        }
        return RAD_OK;
    }
};

bool CvecSlots::fits(int n, int64_t n_layers, int64_t n_embd, int64_t n_hc) {
    if (n < 1 || n > kCvecMaxSlots || n_layers < 1 || n_embd < 1 || n_hc < 1 || n_hc > 8) return false;
    int64_t width = 0, block = 0, all = 0;
    if (__builtin_mul_overflow(n_embd, n_hc, &width) ||
        __builtin_mul_overflow(n_layers, width, &block) ||
        __builtin_mul_overflow(block, (int64_t) n, &all))
        return false;
    return all <= (int64_t) INT32_MAX - 1;
}

CvecSlots::CvecSlots(int n, const std::string& arch, int64_t n_embd, int64_t n_layers,
                     std::vector<float> base_scales, bool allow_add, int64_t n_hc, bool cond_ext)
    : s_(std::make_shared<State>()) {
    const int64_t hc = n_hc > 1 ? n_hc : 1;
    s_->slots.resize(fits(n, n_layers, n_embd, hc) ? (size_t) n : 0);
    s_->arch = arch;
    s_->n_embd = n_embd;
    s_->n_layers = n_layers;
    s_->n_hc = hc;
    s_->allow_add = allow_add;
    s_->cond_ext = cond_ext;
    if (cond_ext && !s_->slots.empty()) {
        s_->dir2_off = cond_proj_dir2_off((int) s_->slots.size(), n_layers, n_embd * hc, n_embd);
    }
    if (base_scales.empty() && !s_->slots.empty()) {
        base_scales.assign((size_t) n_layers, 1.0f);
        base_scales[0] = 0.0f;
    }
    s_->base = std::move(base_scales);
}

int     CvecSlots::size() const { return (int) s_->slots.size(); }
int64_t CvecSlots::block_elems() const { return s_->n_layers * s_->n_embd * s_->n_hc; }
int64_t CvecSlots::n_embd() const { return s_->n_embd; }
int64_t CvecSlots::n_layers() const { return s_->n_layers; }
int64_t CvecSlots::n_hc() const { return s_->n_hc; }
const std::string& CvecSlots::arch() const { return s_->arch; }
void CvecSlots::set_allow_add(bool ok) {
    std::lock_guard<std::mutex> lk(s_->mu);
    s_->allow_add = ok;
}
bool CvecSlots::allow_add() const {
    std::lock_guard<std::mutex> lk(s_->mu);
    return s_->allow_add;
}
bool CvecSlots::cond_ext() const {
    std::lock_guard<std::mutex> lk(s_->mu);
    return s_->cond_ext;
}
#ifdef RAD_OMNI_ONLY
void CvecSlots::set_draft_writer(DraftWriter w) {
    std::lock_guard<std::mutex> one(s_->change);
    std::lock_guard<std::mutex> lk(s_->mu);
    s_->draft_slots_ready = (bool) w;
    s_->draft_writer = std::move(w);
}
void CvecSlots::set_draft_layers_hint(int n_draft_layers) {
    std::lock_guard<std::mutex> lk(s_->mu);
    s_->draft_layers_hint = n_draft_layers;
}
void CvecSlots::set_draft_slots_ready(bool ready) {
    std::lock_guard<std::mutex> one(s_->change);
    std::lock_guard<std::mutex> lk(s_->mu);
    s_->draft_slots_ready = ready;
}
#endif

int CvecSlots::seed(const std::string& name, const ControlVector& cv, std::string* err) {
    return install_cond_ext(name, cv,
                            [](int, const std::vector<float>&, const std::vector<float>&,
                               const std::vector<float>&, const std::vector<float>&, std::string*) {
                                return RAD_OK;
                            },
                            err);
}

int CvecSlots::acquire(const std::string& name, Lease* out, std::string* err,
                       std::chrono::milliseconds wait) {
    *out = Lease{};
    const auto until = std::chrono::steady_clock::now() + wait;
    std::shared_ptr<State> s = s_;
    int slot = -1;
    uint64_t salt = 0;
    CvecMode mode = CvecMode::Project;
    int cond_layer = -1;
    bool rank2 = false;
#ifdef RAD_OMNI_ONLY
    bool has_draft_cvec = false;
    int32_t draft_max_out = 0;
    bool draft_override_cast = false;
#endif
    {
        std::unique_lock<std::mutex> lk(s->mu);
        for (;;) {
            if (s->closed) {
                if (err) *err = "the engine is stopping";
                return RAD_E_STATE;
            }
            slot = s->find(name);
            if (slot < 0) {
                if (err) *err = "no control vector named '" + name + "' is loaded";
                return RAD_E_NOTFOUND;
            }
            const State::Slot& x = s->slots[(size_t) slot];
            if (!x.busy) {
                if (x.failed) {
                    if (err) *err = "control vector '" + name + "' is unusable: its last upload "
                                    "failed; upload it again";
                    return RAD_E_STATE;
                }
                break;
            }
            if (std::chrono::steady_clock::now() >= until) {
                if (err) *err = "control vector '" + name + "' is being changed; retry";
                return RAD_E_STATE;
            }
            s->cv.wait_until(lk, until);
        }
        State::Slot& x = s->slots[(size_t) slot];
        ++x.refs;
        salt = x.salt;
        mode = x.cv.mode;
        cond_layer = x.cv.has_condition() ? x.cv.condition_layer : -1;
        rank2 = x.cv.has_rank2();
#ifdef RAD_OMNI_ONLY
        has_draft_cvec      = x.cv.has_draft_cvec_manual();
        draft_max_out       = x.cv.draft_cvec_max_output_tok;
        draft_override_cast = x.cv.draft_cvec_override_cast;
#endif
    }
    out->slot = slot;
    out->offset = (int32_t) ((int64_t) slot * block_elems());
    out->salt = salt;
    out->mode = mode;
    out->condition_layer = cond_layer;
    out->rank2 = rank2;
#ifdef RAD_OMNI_ONLY
    out->has_draft_cvec            = has_draft_cvec;
    out->draft_cvec_max_output_tok = draft_max_out;
    out->draft_cvec_override_cast  = draft_override_cast;
#endif
    /* Made outside the lock: the deleter takes it, and runs at once if the allocation fails. The
     * pointer is not null, so that a held claim tests true (Scheduler::add_locked asks). */
    out->hold = std::shared_ptr<void>(s.get(), [s, slot](void*) {
        std::lock_guard<std::mutex> lk(s->mu);
        --s->slots[(size_t) slot].refs;
    });
    return RAD_OK;
}

int CvecSlots::install(const std::string& name, const ControlVector& cv, const Writer& write,
                       std::string* err) {
    if (s_->cond_ext) {
        if (err) *err = "extended control-vector slots require install_cond_ext";
        return RAD_E_UNSUPPORTED;
    }
    return install_cond(name, cv,
                        [&write](int slot, const std::vector<float>& rows,
                                 const std::vector<float>&, std::string* e) {
                            return write(slot, rows, e);
                        },
                        err);
}

int CvecSlots::install_cond(const std::string& name, const ControlVector& cv,
                            const CondWriter& write, std::string* err) {
    if (s_->cond_ext) {
        if (err) *err = "extended control-vector slots require install_cond_ext";
        return RAD_E_UNSUPPORTED;
    }
    return install_cond_ext(name, cv,
                            [&write](int slot, const std::vector<float>& rows,
                                     const std::vector<float>&,
                                     const std::vector<float>& cond_rec,
                                     const std::vector<float>&, std::string* e) {
                                return write(slot, rows, cond_rec, e);
                            },
                            err);
}

int CvecSlots::install_cond_ext(const std::string& name, const ControlVector& cv,
                                const CondExtWriter& write, std::string* err) {
    if (!control_vector_name_ok(name)) {
        if (err) *err = kCvecNameRule;
        return RAD_E_INVAL;
    }
    if (cv.n_embd != s_->n_embd || cv.n_layers != s_->n_layers) {
        if (err) *err = "control vector: its shape is not this model's";
        return RAD_E_INVAL;
    }
    if ((cv.mode == CvecMode::Add
#ifdef RAD_OMNI_ONLY
         || cv.has_draft_cvec_manual()
#endif
         ) && !allow_add()) {
        if (err) *err = "additive control-vector steering is not supported by the loaded kernel "
                        "libraries; rebuild the kernel plugins with this engine";
        return RAD_E_UNSUPPORTED;
    }
    if (cv.needs_cond_ext() && !s_->cond_ext) {
        if (err) *err = "rank-2 / dual-probe conditional projection requires extended control-vector "
                        "slots (load a rank-2 or dual-probe bundle at startup, or start slots without a legacy primary)";
        return RAD_E_UNSUPPORTED;
    }
#ifdef RAD_OMNI_ONLY
    if (cv.has_draft_cvec_cast()) {
        if (err) *err = "CAST draft_cvec is only supported on the primary CAST bundle, not runtime manual slots";
        return RAD_E_UNSUPPORTED;
    }
    if (cv.has_draft_cvec_manual() && cv.has_condition()) {
        if (err) *err = "draft_cvec cannot be combined with conditional projection (condition_layer >= 1) in Phase 2A";
        return RAD_E_INVAL;
    }
    {
        std::lock_guard<std::mutex> lk(s_->mu);
        if (cv.has_draft_cvec_manual()) {
            if (!s_->draft_slots_ready || !s_->draft_writer) {
                if (err) *err = "draft_cvec slot table was not allocated at bringup "
                                "(start with --control-vector-slots on a DFlash2 model)";
                return RAD_E_UNSUPPORTED;
            }
            if (s_->draft_layers_hint > 0 && cv.draft_cvec_n_layers != s_->draft_layers_hint) {
                if (err) *err = "control vector draft_cvec.n_draft_layers (" +
                                std::to_string(cv.draft_cvec_n_layers) +
                                ") does not match model drafter layers (" +
                                std::to_string(s_->draft_layers_hint) + ")";
                return RAD_E_INVAL;
            }
        }
    }
#endif
    std::vector<float> rows;
    if (const int rc = control_vector_fold(cv, &rows, err, &s_->base, s_->n_hc); rc != RAD_OK) return rc;
    std::vector<float> rows2;
    if (s_->cond_ext) {
        if (const int rc = control_vector_fold_rank2(cv, &rows2, err, &s_->base, s_->n_hc); rc != RAD_OK)
            return rc;
    }
    std::lock_guard<std::mutex> one(s_->change);
    std::unique_lock<std::mutex> lk(s_->mu);
    int slot = s_->find(name);
    if (slot < 0) {
        for (size_t i = 0; i < s_->slots.size() && slot < 0; ++i)
            if (s_->slots[i].name.empty()) slot = (int) i;
        if (slot < 0) {
            if (err) *err = "all " + std::to_string(s_->slots.size()) + " control-vector slots "
                            "are taken (--control-vector-slots); delete one or replace one by name";
            return RAD_E_FULL;
        }
    }
    if (const int rc = s_->changeable(slot, err); rc != RAD_OK) return rc;
    ControlVector cv_norm = cv;
    if (cv_norm.has_condition() && cv_norm.condition_probe1_layer < 1)
        cv_norm.condition_probe1_layer = cv_norm.condition_layer;
    if (cv_norm.has_condition_probe2() && cv_norm.condition_probe2_layer < 1)
        cv_norm.condition_probe2_layer = cv_norm.condition_layer;
    std::vector<float> cond_rec, probe2_rec;
    if (s_->cond_ext) {
        const int64_t p2_rel = cond_proj_probe2_rel_off((int) s_->slots.size(), s_->n_embd, slot);
        cond_proj_pack_slot_ext(cv_norm, s_->n_embd, s_->dir2_off, block_elems(), p2_rel,
                                &cond_rec, &probe2_rec);
    } else {
        cond_proj_pack_slot(cv_norm, s_->n_embd, &cond_rec);
    }
    return s_->write_slot(lk, slot, name, cv_norm, rows, rows2, cond_rec, probe2_rec, write, err);
}

int CvecSlots::retune(const std::string& name, const CvecTune& tune, const Writer& write,
                      std::string* err) {
    if (s_->cond_ext) {
        if (err) *err = "extended control-vector slots require retune_cond_ext";
        return RAD_E_UNSUPPORTED;
    }
    return retune_cond(name, tune,
                       [&write](int slot, const std::vector<float>& rows,
                                const std::vector<float>&, std::string* e) {
                           return write(slot, rows, e);
                       },
                       err);
}

int CvecSlots::retune_cond(const std::string& name, const CvecTune& tune, const CondWriter& write,
                           std::string* err) {
    if (s_->cond_ext) {
        if (err) *err = "extended control-vector slots require retune_cond_ext";
        return RAD_E_UNSUPPORTED;
    }
    return retune_cond_ext(name, tune,
                           [&write](int slot, const std::vector<float>& rows,
                                    const std::vector<float>&,
                                    const std::vector<float>& cond_rec,
                                    const std::vector<float>&, std::string* e) {
                               return write(slot, rows, cond_rec, e);
                           },
                           err);
}

int CvecSlots::retune_cond_ext(const std::string& name, const CvecTune& tune,
                               const CondExtWriter& write, std::string* err) {
    std::lock_guard<std::mutex> one(s_->change);
    std::unique_lock<std::mutex> lk(s_->mu);
    const int slot = s_->find(name);
    if (slot < 0) {
        if (err) *err = "no control vector named '" + name + "' is loaded";
        return RAD_E_NOTFOUND;
    }
    if (const int rc = s_->changeable(slot, err); rc != RAD_OK) return rc;
    if (s_->slots[(size_t) slot].failed) {
        if (err) *err = "control vector '" + name + "' is unusable: its last upload failed; "
                        "upload it again";
        return RAD_E_STATE;
    }
    ControlVector next = s_->slots[(size_t) slot].cv;
    const int orig_cond_layer = next.condition_layer;
    if (orig_cond_layer >= 1 && next.condition_probe1_layer < 1)
        next.condition_probe1_layer = orig_cond_layer;
    if (orig_cond_layer >= 1 && next.condition_has_probe2 && next.condition_probe2_layer < 1)
        next.condition_probe2_layer = orig_cond_layer;
    if (tune.first) next.first = *tune.first;
    if (tune.last) next.last = *tune.last;
    if (tune.mode) next.mode = *tune.mode;
    if (tune.strength) next.user_scale = *tune.strength;
    if (tune.condition_layer) next.condition_layer = *tune.condition_layer;
    if (tune.condition_threshold) next.condition_threshold = *tune.condition_threshold;
    if (tune.condition_invert) next.condition_invert = *tune.condition_invert;
    if (tune.condition_layer && next.condition_has_probe2 && *tune.condition_layer >= 1) {
        const int p1_layer = next.condition_probe1_layer >= 1 ? next.condition_probe1_layer : orig_cond_layer;
        if (p1_layer >= 1 && *tune.condition_layer != p1_layer) {
            if (err) *err = "control vector '" + name +
                            "': cannot change condition_layer on a dual-probe vector (probe 1 was calibrated for layer " +
                            std::to_string(p1_layer) + "; set condition_layer=-1 to disable gating or re-upload)";
            return RAD_E_INVAL;
        }
    }
    if (tune.condition_layer2) {
        if (!next.has_condition_probe2()) {
            if (err) *err = "control vector '" + name +
                            "': condition_layer2 requires an active dual-probe vector";
            return RAD_E_INVAL;
        }
        const int req_l2 = *tune.condition_layer2;
        if (req_l2 < 1 || req_l2 >= next.n_layers) {
            if (err) *err = "control vector '" + name + "': condition_layer2 out of range";
            return RAD_E_INVAL;
        }
        const int p2_layer = next.condition_probe2_layer >= 1
                                 ? next.condition_probe2_layer
                                 : (orig_cond_layer >= 1 ? orig_cond_layer : next.condition_layer);
        if (p2_layer >= 1 && req_l2 != p2_layer) {
            if (err) *err = "control vector '" + name +
                            "': cannot change condition_layer2 on a dual-probe vector (w2 was calibrated for layer " +
                            std::to_string(p2_layer) + "; re-upload to move probe 2)";
            return RAD_E_INVAL;
        }
    }
    if (tune.condition_threshold2 || tune.condition_invert2) {
        if (!next.has_condition_probe2()) {
            if (err) *err = "control vector '" + name +
                            "': condition_threshold2 / condition_invert2 require an active dual-probe vector";
            return RAD_E_INVAL;
        }
        if (tune.condition_threshold2) {
            const float t2 = *tune.condition_threshold2;
            if (!std::isfinite(t2) || t2 < -1.0f || t2 > 1.0f) {
                if (err) *err = "control vector '" + name +
                                "': condition_threshold2 must be in [-1.0, 1.0]";
                return RAD_E_INVAL;
            }
            next.condition_threshold2 = t2;
        }
        if (tune.condition_invert2) next.condition_invert2 = *tune.condition_invert2;
    }
    if ((next.mode == CvecMode::Add
#ifdef RAD_OMNI_ONLY
         || next.has_draft_cvec_manual()
#endif
         ) && !s_->allow_add) {
        if (err) *err = "additive control-vector steering is not supported by the loaded kernel "
                        "libraries; rebuild the kernel plugins with this engine";
        return RAD_E_UNSUPPORTED;
    }
#ifdef RAD_OMNI_ONLY
    if (next.has_draft_cvec_manual() && next.condition_layer >= 0) {
        if (err) *err = "control vector '" + name +
                        "': draft_cvec cannot be combined with conditional projection (condition_layer >= 1) in Phase 2A";
        return RAD_E_INVAL;
    }
#endif
    if (tune.strength) {
        const float s = *tune.strength;
        const bool ok = next.mode == CvecMode::Add
                            ? (s != 0.0f && std::isfinite(s) && std::fabs(s) <= kCvecMaxStrength)
                            : (s > 0.0f && std::isfinite(s) && s <= kCvecMaxStrength);
        if (!ok) {
            if (err) *err = "control vector '" + name + "': " + strength_rule(next.mode);
            return RAD_E_INVAL;
        }
    }
    if (next.condition_layer >= 0) {
        if (next.mode != CvecMode::Project) {
            if (err) *err = "control vector '" + name + "': conditional gating requires mode 'project'";
            return RAD_E_INVAL;
        }
        if (next.condition_layer < 1 || next.condition_layer >= next.n_layers) {
            if (err) *err = "control vector '" + name + "': condition_layer out of range";
            return RAD_E_INVAL;
        }
        if (!std::isfinite(next.condition_threshold) ||
            next.condition_threshold < -1.0f || next.condition_threshold > 1.0f) {
            if (err) *err = "control vector '" + name + "': condition_threshold must be in [-1.0, 1.0]";
            return RAD_E_INVAL;
        }
        if (!next.condition_custom_w || (int64_t) next.condition_w.size() != next.n_embd) {
            if (next.norms[(size_t) next.condition_layer] == 0.0f) {
                if (err) *err = "control vector '" + name + "': layer " +
                                std::to_string(next.condition_layer) + " has no direction";
                return RAD_E_INVAL;
            }
            const int64_t streams = next.dir_streams > 1 ? next.dir_streams : 1;
            const int64_t dw = next.dir_width();
            const float* row = next.dir.data() + (size_t) (next.condition_layer * dw);
            std::vector<float> cw((size_t) next.n_embd, 0.0f);
            double nn = 0.0;
            const double inv_s = 1.0 / (double) streams;
            for (int64_t j = 0; j < next.n_embd; ++j) {
                double acc = 0.0;
                for (int64_t s = 0; s < streams; ++s) acc += (double) row[s * next.n_embd + j];
                const double v = acc * inv_s;
                cw[(size_t) j] = (float) v;
                nn += v * v;
            }
            const double norm = std::sqrt(nn);
            if (!(norm > 0.0) || !std::isfinite(norm)) {
                if (err) *err = "control vector '" + name + "': condition direction has zero norm";
                return RAD_E_INVAL;
            }
            const float inv_n = (float) (1.0 / norm);
            if (!std::isfinite(inv_n)) {
                if (err) *err = "control vector '" + name + "': condition direction cannot be normalised";
                return RAD_E_INVAL;
            }
            for (int64_t j = 0; j < next.n_embd; ++j) {
                cw[(size_t) j] *= inv_n;
                if (!std::isfinite(cw[(size_t) j])) {
                    if (err) *err = "control vector '" + name + "': condition direction cannot be normalised";
                    return RAD_E_INVAL;
                }
            }
            next.condition_w = std::move(cw);
            if (!next.condition_has_mu) next.condition_mu.assign((size_t) next.n_embd, 0.0f);
        }
    } else if (next.condition_layer < -1) {
        if (err) *err = "control vector '" + name + "': condition_layer must be -1 or a valid layer";
        return RAD_E_INVAL;
    }
    std::vector<float> rows;
    if (const int rc = control_vector_fold(next, &rows, err, &s_->base, s_->n_hc); rc != RAD_OK) return rc;
    std::vector<float> rows2;
    if (s_->cond_ext) {
        if (const int rc = control_vector_fold_rank2(next, &rows2, err, &s_->base, s_->n_hc); rc != RAD_OK)
            return rc;
    }
    for (int64_t l = 0; l < next.n_layers; ++l)
        next.scales[(size_t) l] = (l >= next.first && l <= next.last)
                                      ? next.norms[(size_t) l] * next.user_scale : 0.0f;
    std::vector<float> cond_rec, probe2_rec;
    if (s_->cond_ext) {
        const int64_t p2_rel = cond_proj_probe2_rel_off((int) s_->slots.size(), s_->n_embd, slot);
        cond_proj_pack_slot_ext(next, s_->n_embd, s_->dir2_off, block_elems(), p2_rel,
                                &cond_rec, &probe2_rec);
    } else {
        cond_proj_pack_slot(next, s_->n_embd, &cond_rec);
    }
    return s_->write_slot(lk, slot, name, next, rows, rows2, cond_rec, probe2_rec, write, err);
}

bool CvecSlots::slot_cond_meta(int slot, std::string* name, int* layer, float* tau,
                               bool* invert, bool* has_probe2, float* tau2,
                               bool* invert2, int* layer2) const {
    std::lock_guard<std::mutex> lk(s_->mu);
    if (slot < 0 || (size_t) slot >= s_->slots.size()) return false;
    const State::Slot& x = s_->slots[(size_t) slot];
    if (x.name.empty() || x.failed || !x.cv.has_condition()) return false;
    if (name) *name = x.name;
    if (layer) *layer = x.cv.condition_layer;
    if (tau) *tau = x.cv.condition_threshold;
    if (invert) *invert = x.cv.condition_invert;
    if (has_probe2) *has_probe2 = x.cv.has_condition_probe2();
    if (tau2) *tau2 = x.cv.condition_threshold2;
    if (invert2) *invert2 = x.cv.condition_invert2;
    if (layer2) {
        *layer2 = x.cv.has_condition_probe2()
                      ? (x.cv.condition_probe2_layer >= 1 ? x.cv.condition_probe2_layer
                                                          : x.cv.condition_layer)
                      : -1;
    }
    return true;
}

int CvecSlots::enable_default(std::atomic<bool>* flag, std::string* err) {
    std::lock_guard<std::mutex> lk(s_->mu);
    const int i = s_->find(kCvecDefaultSlot);
    const char* why = s_->closed                      ? "the engine is stopping"
                      : i < 0                         ? "the default control-vector slot is empty; "
                                                        "upload a vector named 'default' first"
                      : s_->slots[(size_t) i].busy    ? "the default control-vector slot is being "
                                                        "changed; retry"
                      : s_->slots[(size_t) i].failed  ? "the last upload of the default "
                                                        "control-vector slot failed; upload it again"
                                                      : nullptr;
    if (why) {
        if (err) *err = why;
        return RAD_E_STATE;
    }
    flag->store(true);
    return RAD_OK;
}

int CvecSlots::remove(const std::string& name, std::string* err,
                      const std::atomic<bool>* default_on) {
    std::lock_guard<std::mutex> one(s_->change);
    std::unique_lock<std::mutex> lk(s_->mu);
    const int slot = s_->find(name);
    if (slot < 0) {
        if (err) *err = "no control vector named '" + name + "' is loaded";
        return RAD_E_NOTFOUND;
    }
    if (const int rc = s_->changeable(slot, err); rc != RAD_OK) return rc;
    /* Under the mutex enable_default holds, so the default is never on with its slot deleted. */
    if (name == kCvecDefaultSlot && default_on && default_on->load()) {
        if (err) *err = "control vector '" + name + "' serves the runtime default, which is on; "
                        "turn it off (POST /admin/control-vector {\"enabled\": false}) before "
                        "deleting it";
        return RAD_E_STATE;
    }
#ifdef RAD_OMNI_ONLY
    const bool had_draft = s_->slots[(size_t) slot].cv.has_draft_cvec_manual();
    DraftWriter dw = (had_draft && s_->draft_slots_ready) ? s_->draft_writer : DraftWriter{};
#endif
    s_->slots[(size_t) slot] = State::Slot{};
    s_->cv.notify_all();
    lk.unlock();
#ifdef RAD_OMNI_ONLY
    if (dw) {
        /* Best-effort zeroing of the evicted slot's draft_cvec row outside `mu` while `change`
         * serializes any subsequent install into this slot. */
        std::string ignored;
        const std::vector<float> empty_draft;
        (void) dw(slot, empty_draft, &ignored);
    }
#endif
    return RAD_OK;
}

bool CvecSlots::has(const std::string& name) const {
    std::lock_guard<std::mutex> lk(s_->mu);
    return s_->find(name) >= 0;
}

int CvecSlots::in_use(const std::string& name) const {
    std::lock_guard<std::mutex> lk(s_->mu);
    const int i = s_->find(name);
    return i < 0 ? 0 : s_->slots[(size_t) i].refs;
}

bool CvecSlots::info(const std::string& name, int* first, int* last, float* strength,
                     std::string* source, CvecMode* mode) const {
    std::lock_guard<std::mutex> lk(s_->mu);
    const int i = s_->find(name);
    if (i < 0 || s_->slots[(size_t) i].failed || !s_->slots[(size_t) i].cv.loaded()) return false;
    const ControlVector& cv = s_->slots[(size_t) i].cv;
    *first = cv.first;
    *last = cv.last;
    *strength = cv.user_scale;
    *source = cv.path;
    if (mode) *mode = cv.mode;
    return true;
}

std::string CvecSlots::json() const {
    std::lock_guard<std::mutex> lk(s_->mu);
    Json o;
    o["slots"] = (int) s_->slots.size();
    o["default_name"] = kCvecDefaultSlot;
    Json list = Json::array();
    for (size_t i = 0; i < s_->slots.size(); ++i) {
        const State::Slot& x = s_->slots[i];
        if (x.name.empty()) continue;
        Json e;
        e["slot"] = (int) i;
        e["name"] = x.name;
        e["state"] = x.busy ? "changing" : x.failed ? "failed" : "ready";
        e["in_use"] = x.refs;
        if (x.cv.loaded() && !x.failed) {
            e["mode"] = control_vector_mode_name(x.cv.mode);
            e["first"] = x.cv.first;
            e["last"] = x.cv.last;
            e["strength"] = x.cv.user_scale;
            e["directions"] = x.cv.n_dirs;
            e["source"] = x.cv.path;
            e["salt"] = fmt("%016llx", (unsigned long long) x.salt);
            if (x.cv.has_condition()) {
                e["condition_layer"] = x.cv.condition_layer;
                e["condition_threshold"] = x.cv.condition_threshold;
                e["condition_invert"] = x.cv.condition_invert;
                if (x.cv.has_condition_probe2()) {
                    const int l2 = x.cv.condition_probe2_layer >= 1
                                       ? x.cv.condition_probe2_layer
                                       : x.cv.condition_layer;
                    e["condition_layer2"] = l2;
                    e["condition_threshold2"] = x.cv.condition_threshold2;
                    e["condition_invert2"] = x.cv.condition_invert2;
                    e["has_probe2"] = true;
                }
            }
            if (x.cv.has_rank2()) e["rank"] = 2;
        }
        list.push_back(std::move(e));
    }
    o["vectors"] = std::move(list);
    return o.dump();
}

void CvecSlots::close() {
    std::lock_guard<std::mutex> lk(s_->mu);
    s_->closed = true;
    s_->cv.notify_all();
}

bool cast_resolve_think_sequences(const std::shared_ptr<const Vocab>& vocab,
                                  const std::string& open_tag, const std::string& close_tag,
                                  ReasoningSpan* out_span) {
    if (!out_span) return false;
    *out_span = ReasoningSpan{};
    if (!vocab || !vocab->ready()) return false;

    auto trim_ws = [](const std::string& s) -> std::string {
        size_t a = 0, b = s.size();
        while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
        while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n'))
            --b;
        return s.substr(a, b - a);
    };

    Tokenizer tok;
    const bool tok_ok = (tok.init(vocab) == RAD_OK);

    auto resolve_one = [&](const std::string& raw_tag, std::vector<int32_t>* seq_out,
                           std::vector<int32_t>* first_alts, std::vector<int32_t>* last_alts) -> bool {
        seq_out->clear();
        first_alts->clear();
        last_alts->clear();
        const std::string tag = trim_ws(raw_tag);
        if (tag.empty()) return false;

        /* Fast path: exact single-token ID in vocab, verified reachable via encode() (or control). */
        const int32_t single = vocab->find(tag);
        bool single_ok = false;
        if (single >= 0) {
            if (!tok_ok || vocab->type(single) == RAD_TT_CONTROL) {
                single_ok = true;
            } else {
                std::vector<int32_t> chk;
                if (tok.encode(tag, chk, false, true) == RAD_OK && chk.size() == 1 && chk[0] == single)
                    single_ok = true;
            }
        }
        if (single_ok) {
            seq_out->push_back(single);
        } else {
            if (!tok_ok) return false;
            /* Multi-token BPE / SPM auto-tokenization: prefer mid-text stripped encodings so SPM /
             * ByteLevel BOS metaspace prefixes are excluded from the canonical sequence. */
            std::vector<int32_t> nl_ids, wrapped_ids, a_ids, anchored_ids, raw_ids;
            if (tok.encode("\n", nl_ids, false, true) == RAD_OK && !nl_ids.empty() &&
                tok.encode("\n" + tag + "\n", wrapped_ids, false, true) == RAD_OK &&
                wrapped_ids.size() > 2 * nl_ids.size()) {
                bool prefix_nl = true, suffix_nl = true;
                for (size_t i = 0; i < nl_ids.size(); ++i) {
                    if (wrapped_ids[i] != nl_ids[i]) prefix_nl = false;
                    if (wrapped_ids[wrapped_ids.size() - nl_ids.size() + i] != nl_ids[i])
                        suffix_nl = false;
                }
                if (prefix_nl && suffix_nl) {
                    std::vector<int32_t> inner(wrapped_ids.begin() + (ptrdiff_t) nl_ids.size(),
                                               wrapped_ids.end() - (ptrdiff_t) nl_ids.size());
                    if (!inner.empty() && inner.size() <= (size_t) kReasoningMaxSeq &&
                        tok.decode(inner, true) == tag) {
                        *seq_out = std::move(inner);
                    }
                }
            }
            if (seq_out->empty() &&
                tok.encode("a", a_ids, false, true) == RAD_OK && !a_ids.empty() &&
                tok.encode("a" + tag, anchored_ids, false, true) == RAD_OK &&
                anchored_ids.size() > a_ids.size()) {
                bool prefix_a = true;
                for (size_t i = 0; i < a_ids.size(); ++i)
                    if (anchored_ids[i] != a_ids[i]) { prefix_a = false; break; }
                if (prefix_a) {
                    std::vector<int32_t> inner(anchored_ids.begin() + (ptrdiff_t) a_ids.size(),
                                               anchored_ids.end());
                    if (!inner.empty() && inner.size() <= (size_t) kReasoningMaxSeq &&
                        tok.decode(inner, true) == tag) {
                        *seq_out = std::move(inner);
                    }
                }
            }
            if (seq_out->empty() &&
                tok.encode(tag, raw_ids, false, true) == RAD_OK &&
                !raw_ids.empty() && raw_ids.size() <= (size_t) kReasoningMaxSeq) {
                *seq_out = std::move(raw_ids);
            }
            if (seq_out->empty()) return false;
        }

        /* Probe boundary-glued whitespace/newline BPE variants (e.g. Ripple-65B's `>\n` = 397,
         * `>\n\n` = 1363 beside `>` = 29, or `\n</` beside `</`) so natural output and prompt-tail
         * tags match without losing single-token/canonical force-close behavior. */
        if (tok_ok) {
            std::vector<int32_t> nl_ids;
            (void) tok.encode("\n", nl_ids, false, true);
            const size_t L = seq_out->size();
            auto probe_variant = [&](const std::string& cand, bool has_pfx, bool has_sfx) {
                std::vector<int32_t> vids;
                if (tok.encode(cand, vids, false, true) != RAD_OK || vids.empty()) return;
                /* Strip unmerged standalone leading/trailing newline tokens before comparing. */
                size_t lo = 0, hi = vids.size();
                if (!nl_ids.empty()) {
                    while (hi - lo > L && hi - lo >= nl_ids.size()) {
                        bool match = true;
                        for (size_t i = 0; i < nl_ids.size(); ++i)
                            if (vids[lo + i] != nl_ids[i]) { match = false; break; }
                        if (!match) break;
                        lo += nl_ids.size();
                    }
                    while (hi - lo > L && hi - lo >= nl_ids.size()) {
                        bool match = true;
                        for (size_t i = 0; i < nl_ids.size(); ++i)
                            if (vids[hi - nl_ids.size() + i] != nl_ids[i]) { match = false; break; }
                        if (!match) break;
                        hi -= nl_ids.size();
                    }
                }
                if (hi - lo != L) return;
                if (L == 1) {
                    const int32_t t = vids[lo];
                    if (t != (*seq_out)[0]) {
                        if (has_sfx) last_alts->push_back(t);
                        else if (has_pfx) first_alts->push_back(t);
                    }
                    return;
                }
                if (L == 2) {
                    if (has_sfx && vids[lo] == (*seq_out)[0] && vids[lo + 1] != (*seq_out)[1])
                        last_alts->push_back(vids[lo + 1]);
                    if (has_pfx && vids[lo + 1] == (*seq_out)[1] && vids[lo] != (*seq_out)[0])
                        first_alts->push_back(vids[lo]);
                    return;
                }
                for (size_t i = 1; i + 1 < L; ++i)
                    if (vids[lo + i] != (*seq_out)[i]) return;
                if (has_pfx && vids[lo] != (*seq_out)[0])
                    first_alts->push_back(vids[lo]);
                if (has_sfx && vids[lo + L - 1] != (*seq_out)[L - 1])
                    last_alts->push_back(vids[lo + L - 1]);
            };
            probe_variant(tag + "\n",           false, true);
            probe_variant(tag + "\n\n",         false, true);
            probe_variant(tag + " ",            false, true);
            probe_variant("\n" + tag,           true,  false);
            probe_variant("\n\n" + tag,         true,  false);
            probe_variant(" " + tag,            true,  false);
            probe_variant("\n" + tag + "\n",    true,  true);
            probe_variant("\n" + tag + "\n\n",  true,  true);
            if (!raw_tag.empty() && raw_tag != tag) probe_variant(raw_tag, true, true);
        }
        return true;
    };

    const std::string ctag = close_tag.empty() ? std::string("</think>") : close_tag;
    const std::string otag = open_tag.empty() ? std::string("<think>") : open_tag;

    std::vector<int32_t> cseq, cf_alt, cl_alt, oseq, of_alt, ol_alt;
    if (!resolve_one(ctag, &cseq, &cf_alt, &cl_alt)) return false;
    out_span->close = (cseq.size() == 1) ? cseq[0] : -1;
    out_span->set_close_seq(cseq.data(), (int) cseq.size());
    for (int32_t t : cf_alt) out_span->add_close_first_alt(t);
    for (int32_t t : cl_alt) out_span->add_close_last_alt(t);

    if (resolve_one(otag, &oseq, &of_alt, &ol_alt)) {
        out_span->open = (oseq.size() == 1) ? oseq[0] : -1;
        out_span->set_open_seq(oseq.data(), (int) oseq.size());
        for (int32_t t : of_alt) out_span->add_open_first_alt(t);
        for (int32_t t : ol_alt) out_span->add_open_last_alt(t);
    }
    return out_span->has_close_seq();
}

bool cast_build_muse_channel_info(const std::shared_ptr<const Vocab>& vocab,
                                  CastMuseChannelInfo* out) {
    if (!out) return false;
    *out = CastMuseChannelInfo{};
    if (!vocab || !vocab->ready() || vocab->n_tokens() <= 0) return false;

    const int32_t eom_tok = vocab->find("<|eom|>");
    const int32_t msg_tok = vocab->find("<|message|>");
    if (eom_tok < 0 || msg_tok < 0) return false;

    out->eom_tok   = eom_tok;
    out->msg_tok   = msg_tok;
    out->start_tok = vocab->find("<|start|>");
    out->eot_tok   = vocab->find("<|eot|>");
    if (out->eot_tok < 0 && vocab->eot() >= 0 && vocab->eot() != eom_tok &&
        vocab->eot() != msg_tok && vocab->eot() != out->start_tok) {
        out->eot_tok = vocab->eot();
    }

    Tokenizer tok;
    const bool tok_ok = (tok.init(vocab) == RAD_OK);

    auto is_hdr_char = [](unsigned char c) -> bool {
        switch (c) {
            case ' ': case '\t': case '\r': case '\n':
            case 'a': case 's': case 'i': case 't': case 'n':
            case 'o': case '=': case 'e': case 'l': case 'f':
                return true;
            default:
                return false;
        }
    };
    auto may_decode_to_hdr = [&](const std::string& raw) -> bool {
        if (raw.empty() || raw.size() > 48) return false;
        for (unsigned char c : raw) {
            if (c >= 0x80u) continue; /* ByteLevel/Metaspace whitespace markers */
            if (is_hdr_char(c)) continue;
            /* Allow SPM <0xNN> byte-fallback tokens (upper- and lowercase hex) through to tok.decode(). */
            if (c == '<' || c == '>' || c == 'x' || c == 'X' ||
                (c >= '0' && c <= '9') || (c >= 'A' && c <= 'F') || (c >= 'a' && c <= 'f'))
                continue;
            return false;
        }
        return true;
    };

    static constexpr std::string_view kCanon = "assistant to=self";
    const int32_t n_tok = vocab->n_tokens();
    std::vector<int32_t> one(1);
    for (int32_t id = 0; id < n_tok; ++id) {
        if (id == out->eom_tok || id == out->msg_tok ||
            id == out->start_tok || id == out->eot_tok)
            continue;
        if (vocab->type(id) == RAD_TT_CONTROL) continue;
        const std::string& raw = vocab->text(id);
        if (!may_decode_to_hdr(raw)) continue;

        one[0] = id;
        std::string piece = tok_ok ? tok.decode(one, false) : raw;
        if (piece.empty() || piece.size() > 24) continue;
        bool ok_chars = true;
        for (unsigned char c : piece) {
            if (!is_hdr_char(c)) { ok_chars = false; break; }
        }
        if (!ok_chars) continue;

        size_t lo = 0, hi = piece.size();
        while (lo < hi && (piece[lo] == ' ' || piece[lo] == '\t' ||
                           piece[lo] == '\r' || piece[lo] == '\n')) ++lo;
        while (hi > lo && (piece[hi - 1] == ' ' || piece[hi - 1] == '\t' ||
                           piece[hi - 1] == '\r' || piece[hi - 1] == '\n')) --hi;
        if (lo < hi) {
            std::string core;
            core.reserve(hi - lo);
            bool valid_core = true;
            for (size_t k = lo; k < hi; ++k) {
                const char ch = piece[k];
                if (ch == '\r' || ch == '\n') { valid_core = false; break; }
                if (ch == ' ' || ch == '\t') {
                    if (core.empty() || core.back() != ' ') core.push_back(' ');
                } else {
                    core.push_back(ch);
                }
            }
            if (!valid_core || kCanon.find(core) == std::string_view::npos) continue;
        }
        out->header_pieces.emplace(id, std::move(piece));
    }
    return out->valid();
}

std::shared_ptr<CastFenceVocab> cast_build_fence_vocab(const std::shared_ptr<const Vocab>& vocab) {
    if (!vocab || !vocab->ready() || vocab->n_tokens() <= 0) return nullptr;
    Tokenizer tok;
    const bool tok_ok = (tok.init(vocab) == RAD_OK);

    /* Resolve single-token special/control `<tool_call>` / `</tool_call>` IDs when present;
     * models without single-token IDs leave the vector empty so CastFenceVocab activates exact
     * decoded byte-stream matching across arbitrary BPE splits and boundary merges (`>\n`, `\n</`). */
    auto resolve_single_tag = [&](const std::string& tag) -> std::vector<int32_t> {
        const int32_t single = vocab->find(tag);
        if (single >= 0) {
            if (!tok_ok || vocab->type(single) == RAD_TT_CONTROL) return { single };
            std::vector<int32_t> chk;
            if (tok.encode(tag, chk, false, true) == RAD_OK && chk.size() == 1 && chk[0] == single)
                return { single };
        }
        return {};
    };

    std::vector<int32_t> open_seq  = resolve_single_tag("<tool_call>");
    std::vector<int32_t> close_seq = resolve_single_tag("</tool_call>");
    return CastFenceVocab::build(
        vocab->n_tokens(),
        [&](int32_t id) -> std::string {
            if (vocab->type(id) == RAD_TT_CONTROL) return {};
            if (tok_ok) return tok.piece(id, false);
            return vocab->text(id);
        },
        std::move(open_seq),
        std::move(close_seq));
}

bool cast_tool_output_has_error(std::string_view text) {
    if (text.empty()) return false;

    auto lower_c = [](char c) -> unsigned char {
        const unsigned char u = static_cast<unsigned char>(c);
        return (u >= 'A' && u <= 'Z') ? static_cast<unsigned char>(u + ('a' - 'A')) : u;
    };
    auto is_ident = [](char c) -> bool {
        const unsigned char u = static_cast<unsigned char>(c);
        return (u >= 'A' && u <= 'Z') || (u >= 'a' && u <= 'z') ||
               (u >= '0' && u <= '9') || u == '_' || u == '.';
    };
    auto is_alnum_c = [](char c) -> bool {
        const unsigned char u = static_cast<unsigned char>(c);
        return (u >= 'A' && u <= 'Z') || (u >= 'a' && u <= 'z') || (u >= '0' && u <= '9') || u == '_';
    };
    auto istarts_with = [&](std::string_view s, std::string_view pfx) -> bool {
        if (s.size() < pfx.size()) return false;
        for (size_t i = 0; i < pfx.size(); ++i)
            if (lower_c(s[i]) != lower_c(pfx[i])) return false;
        return true;
    };
    auto ifind = [&](std::string_view hay, std::string_view needle, size_t from = 0) -> size_t {
        if (needle.empty() || hay.size() < needle.size() || from > hay.size() - needle.size())
            return std::string_view::npos;
        const size_t lim = hay.size() - needle.size();
        for (size_t i = from; i <= lim; ++i) {
            bool ok = true;
            for (size_t j = 0; j < needle.size(); ++j) {
                if (lower_c(hay[i + j]) != lower_c(needle[j])) { ok = false; break; }
            }
            if (ok) return i;
        }
        return std::string_view::npos;
    };
    /* Parse an optional signed integer right after `pos` (skipping whitespace / `:` / `=` / `(`).
     * Returns true iff a finite integer was parsed and its value is non-zero. */
    auto has_nonzero_int_after = [&](std::string_view s, size_t pos) -> bool {
        while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == ':' ||
                                  s[pos] == '=' || s[pos] == '(' || s[pos] == '"'))
            ++pos;
        if (pos >= s.size()) return false;
        bool neg = false;
        if (s[pos] == '-') { neg = true; ++pos; }
        else if (s[pos] == '+') { ++pos; }
        if (pos >= s.size() || s[pos] < '0' || s[pos] > '9') return false;
        bool any_nonzero = false;
        while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') {
            if (s[pos] != '0') any_nonzero = true;
            ++pos;
        }
        (void) neg;
        return any_nonzero;
    };

    auto scan_line = [&](std::string_view line) -> bool {
        /* Trim leading ASCII whitespace. */
        size_t b = 0;
        while (b < line.size() && (line[b] == ' ' || line[b] == '\t')) ++b;
        std::string_view s = line.substr(b);
        if (s.empty()) return false;

        /* Structured JSON flags: `"is_error": true`, `"exit_code": <nonzero>` (scan all occurrences). */
        {
            size_t pos = 0;
            while ((pos = ifind(s, "\"is_error\"", pos)) != std::string_view::npos) {
                size_t q = pos + 10;
                while (q < s.size() && (s[q] == ' ' || s[q] == '\t' || s[q] == ':')) ++q;
                if (istarts_with(s.substr(q), "true") &&
                    (q + 4 == s.size() || !is_alnum_c(s[q + 4])))
                    return true;
                pos += 10;
            }
        }
        for (std::string_view key : { "\"exit_code\"", "\"exitcode\"" }) {
            size_t pos = 0;
            while ((pos = ifind(s, key, pos)) != std::string_view::npos) {
                if (has_nonzero_int_after(s, pos + key.size())) return true;
                pos += key.size();
            }
        }

        /* Non-zero exit codes (explicitly ignores exit code 0). */
        static constexpr std::string_view kExitKeys[] = {
            "exit code", "exit_code", "exit status", "exit_status",
            "exited with code", "exited with status", "exited with",
            "returned non-zero exit status", "process exited with"
        };
        for (std::string_view ek : kExitKeys) {
            size_t pos = 0;
            while ((pos = ifind(s, ek, pos)) != std::string_view::npos) {
                const bool bound_ok = (pos == 0) || !is_alnum_c(s[pos - 1]);
                if (bound_ok && has_nonzero_int_after(s, pos + ek.size())) return true;
                pos += ek.size();
            }
        }

        /* Tracebacks, sanitizers, crashes, and panics. */
        static constexpr std::string_view kFatalSubstr[] = {
            "traceback (most recent call last):",
            "addresssanitizer:",
            "undefinedbehaviorsanitizer:",
            "leaksanitizer:",
            "segmentation fault",
            "panicked at",
            "--- fail:",
            "test result: failed",
            "edit mismatch",
            "search block not found",
            "old_string not found",
            "old_text not found",
            "oldstring not found",
            "target not found in",
            "not found in file",
            "failed to apply",
            "patch failed",
            "no such file or directory",
            "command not found",
            "permission denied",
            "tool execution failed",
            "command failed",
            "exception in thread ",
            "npm err!",
            "terminate called after throwing",
            "make: *** ",
            ": error:",
            ": fatal error:"
        };
        for (std::string_view pat : kFatalSubstr) {
            if (ifind(s, pat) != std::string_view::npos) return true;
        }
        if (ifind(s, "hunk #") != std::string_view::npos &&
            ifind(s, "failed") != std::string_view::npos)
            return true;

        /* Test runner `FAILED` at line start (pytest `FAILED path::test`, etc.). */
        if (s.size() >= 6 && s.substr(0, 6) == "FAILED" &&
            (s.size() == 6 || s[6] == ' ' || s[6] == '\t' || s[6] == ':'))
            return true;

        /* Positive failure counts: `<N> failed` with N >= 1 (explicitly ignores `0 failed`). */
        {
            size_t pos = 0;
            while ((pos = ifind(s, " failed", pos)) != std::string_view::npos) {
                const size_t after = pos + 7;
                const bool end_ok = (after == s.size()) || !is_alnum_c(s[after]);
                if (end_ok && pos > 0 && s[pos - 1] >= '0' && s[pos - 1] <= '9') {
                    size_t d0 = pos;
                    bool nonzero = false;
                    while (d0 > 0 && s[d0 - 1] >= '0' && s[d0 - 1] <= '9') {
                        --d0;
                        if (s[d0] != '0') nonzero = true;
                    }
                    const bool start_ok = (d0 == 0) || !is_alnum_c(s[d0 - 1]);
                    if (start_ok && nonzero) return true;
                }
                pos += 7;
            }
        }

        /* Strip optional pytest `E   ` prefix before line-start Error:/Exception: checks.
         * Require low indentation (`b <= 2`) unless pytest `E   ` prefix was present, avoiding
         * false positives on indented docstrings (e.g. `    ValueError: If x...`) in file reads. */
        std::string_view es = s;
        bool had_pytest_e = false;
        if (es.size() >= 3 && es[0] == 'E' && es[1] == ' ' && es[2] == ' ') {
            size_t k = 1;
            while (k < es.size() && (es[k] == ' ' || es[k] == '\t')) ++k;
            es = es.substr(k);
            had_pytest_e = true;
        }
        if (had_pytest_e || b <= 2) {
            if (istarts_with(es, "error:") || istarts_with(es, "fatal:") ||
                istarts_with(es, "panic:") || istarts_with(es, "error["))
                return true;
            if (istarts_with(es, "assertionerror") &&
                (es.size() == 14 || es[14] == ':' || es[14] == ' ' || es[14] == '\t'))
                return true;

            /* `<Ident>Error:` or `<Ident>Exception:` at line start (avoids matching source code like
             * `42: class ValueError:` or `raise ValueError(...)`). */
            if (!es.empty() && ((es[0] >= 'A' && es[0] <= 'Z') || (es[0] >= 'a' && es[0] <= 'z') || es[0] == '_')) {
                size_t c = 0;
                while (c < es.size() && is_ident(es[c])) ++c;
                if (c < es.size() && es[c] == ':' &&
                    (c + 1 == es.size() || es[c + 1] == ' ' || es[c + 1] == '\t')) {
                    const std::string_view ident = es.substr(0, c);
                    if ((ident.size() >= 5 && ident.substr(ident.size() - 5) == "Error") ||
                        (ident.size() >= 9 && ident.substr(ident.size() - 9) == "Exception"))
                        return true;
                }
            }
        }
        return false;
    };

    auto scan_window = [&](std::string_view win) -> bool {
        size_t pos = 0;
        while (pos < win.size()) {
            size_t nl = win.find_first_of("\r\n", pos);
            if (nl == std::string_view::npos) nl = win.size();
            if (nl > pos && scan_line(win.substr(pos, nl - pos))) return true;
            pos = nl + 1;
        }
        return false;
    };

    static constexpr size_t kMaxScanBytes = 65536;
    static constexpr size_t kHalfScan     = 32768;
    if (text.size() <= kMaxScanBytes) return scan_window(text);
    return scan_window(text.substr(0, kHalfScan)) ||
           scan_window(text.substr(text.size() - kHalfScan));
}

}  /* namespace rad */
