/* state_edit.cpp -- OMNI-ONLY — DO NOT UPSTREAM:
 * Loader, validator, TP head slicer, sequence tracker, and kernel launcher for Arm C
 * One-Shot Post-Prefill Recurrent-State Editing (LPTune-style GDN & GDP State Edit).
 */
#include "state_edit.h"

#ifdef RAD_OMNI_ONLY

#include "format/safetensors.h"
#include "util/json.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <unordered_set>

namespace rad {
namespace {

constexpr uint64_t kMaxStateEditBytes     = 2ULL * 1024ULL * 1024ULL * 1024ULL;  /* 2 GiB cap */
constexpr uint64_t kMaxStateEditJsonBytes = 16ULL * 1024ULL * 1024ULL;           /* 16 MiB cap */

int fail_se(std::string* err, int code, const std::string& msg) {
    if (err) *err = msg;
    return code;
}

std::string trim_copy(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && std::isspace((unsigned char)s[a])) ++a;
    size_t b = s.size();
    while (b > a && std::isspace((unsigned char)s[b - 1])) --b;
    return s.substr(a, b - a);
}

bool mul_i64_checked(int64_t a, int64_t b, int64_t* out) {
    if (a < 0 || b < 0) return false;
    if (a == 0 || b == 0) { *out = 0; return true; }
    if (a > std::numeric_limits<int64_t>::max() / b) return false;
    *out = a * b;
    return true;
}

bool parse_json_file(const std::filesystem::path& p, Json* out, std::string* err) {
    std::error_code ec;
    const uintmax_t sz = std::filesystem::file_size(p, ec);
    if (ec || sz > kMaxStateEditJsonBytes) {
        if (err) *err = p.string() + ": JSON sidecar unreadable or exceeds 16 MiB cap";
        return false;
    }
    std::ifstream ifs(p, std::ios::binary);
    if (!ifs.good()) return false;
    std::string raw(static_cast<size_t>(sz), '\0');
    if (sz > 0 && !ifs.read(raw.data(), static_cast<std::streamsize>(sz))) {
        if (err) *err = p.string() + ": failed to read JSON sidecar";
        return false;
    }
    try {
        *out = Json::parse(raw);
        return out->is_object();
    } catch (const std::exception& e) {
        if (err) *err = p.string() + ": invalid JSON: " + e.what();
        return false;
    }
}

}  /* namespace */

void StateEditAdapter::clear() {
    source_path.clear();
    adapter_name.clear();
    op_name.clear();
    n_layers   = 0;
    n_head_all = 0;
    head_v     = 0;
    head_k     = 0;
    base_scale = 0.07f;
    epsilon    = 1e-12f;
    layers.clear();
    bias_vk.clear();
    gain.clear();
}

int StateEditAdapter::load(const std::string& path, std::string* err) {
    clear();
    if (path.empty()) return fail_se(err, RAD_E_INVAL, "state_edit: empty adapter path");

    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path in_p(path);
    fs::path st_path;
    fs::path dir_path;
    bool input_is_dir = false;
    if (fs::is_directory(in_p, ec)) {
        input_is_dir = true;
        dir_path = in_p;
        st_path  = in_p / "lptune.safetensors";
        if (!fs::is_regular_file(st_path, ec)) {
            return fail_se(err, RAD_E_IO,
                           "state_edit: directory '" + path + "' does not contain lptune.safetensors");
        }
    } else if (fs::is_regular_file(in_p, ec)) {
        st_path  = in_p;
        dir_path = in_p.parent_path();
    } else {
        return fail_se(err, RAD_E_IO, "state_edit: path does not exist: " + path);
    }

    /* Optional JSON metadata sidecar:
     *   - directory input: lptune.json, fallback config.json
     *   - direct file input: <stem>.json, fallback lptune.json (never unrelated model config.json) */
    bool kv_transposed = true;   /* default LPTune v1 axes: [layer, v_head_grouped, key, value] */
    bool has_scale_key = false;
    bool is_scaled     = false;
    float meta_scale   = 0.07f;
    float meta_eps     = 1e-12f;
    std::string meta_op;
    std::string meta_adapter;
    std::vector<int32_t> meta_layers;

    fs::path json_path;
    if (input_is_dir) {
        if (fs::is_regular_file(dir_path / "lptune.json", ec))
            json_path = dir_path / "lptune.json";
        else if (fs::is_regular_file(dir_path / "config.json", ec))
            json_path = dir_path / "config.json";
    } else {
        const fs::path sidecar_dir = dir_path.empty() ? fs::path(".") : dir_path;
        fs::path stem_json = sidecar_dir / (st_path.stem().string() + ".json");
        if (fs::is_regular_file(stem_json, ec))
            json_path = stem_json;
        else if (fs::is_regular_file(sidecar_dir / "lptune.json", ec))
            json_path = sidecar_dir / "lptune.json";
    }
    if (!json_path.empty()) {
        Json j;
        std::string jerr;
        if (!parse_json_file(json_path, &j, &jerr)) {
            return fail_se(err, RAD_E_INVAL,
                           jerr.empty() ? ("state_edit: failed to parse " + json_path.string()) : jerr);
        }
        if (j.contains("adapter") && j["adapter"].is_string())
            meta_adapter = j["adapter"].get<std::string>();
        if (j.contains("operator")) {
            if (!j["operator"].is_string())
                return fail_se(err, RAD_E_INVAL, "state_edit: JSON 'operator' must be a string");
            meta_op = j["operator"].get<std::string>();
            if (!meta_op.empty() && meta_op != "latentport.lptune.v1") {
                return fail_se(err, RAD_E_UNSUPPORTED,
                               "state_edit: unsupported operator '" + meta_op +
                               "' (expected 'latentport.lptune.v1')");
            }
        }
        if (j.contains("scaled")) {
            if (!j["scaled"].is_boolean())
                return fail_se(err, RAD_E_INVAL, "state_edit: JSON 'scaled' must be boolean");
            is_scaled = j["scaled"].get<bool>();
        }
        if (j.contains("scale")) {
            if (!j["scale"].is_number())
                return fail_se(err, RAD_E_INVAL, "state_edit: JSON 'scale' must be numeric");
            const double sv = j["scale"].get<double>();
            const float sf  = static_cast<float>(sv);
            if (!std::isfinite(sv) || sv < 0.0 || !std::isfinite(sf))
                return fail_se(err, RAD_E_INVAL, "state_edit: JSON 'scale' must be finite float >= 0");
            meta_scale    = sf;
            has_scale_key = true;
        }
        if (j.contains("epsilon")) {
            if (!j["epsilon"].is_number())
                return fail_se(err, RAD_E_INVAL, "state_edit: JSON 'epsilon' must be numeric");
            const double ev = j["epsilon"].get<double>();
            const float ef  = static_cast<float>(ev);
            if (!std::isfinite(ev) || ev < 0.0 || !std::isfinite(ef))
                return fail_se(err, RAD_E_INVAL, "state_edit: JSON 'epsilon' must be finite float >= 0");
            meta_eps = ef;
        }
        if (j.contains("axes")) {
            if (!j["axes"].is_array() || j["axes"].size() != 4)
                return fail_se(err, RAD_E_INVAL, "state_edit: JSON 'axes' must be a 4-string array");
            std::string ax[4];
            for (size_t i = 0; i < 4; ++i) {
                if (!j["axes"][i].is_string())
                    return fail_se(err, RAD_E_INVAL, "state_edit: JSON 'axes' entries must be strings");
                ax[i] = j["axes"][i].get<std::string>();
            }
            if (ax[0] != "layer" || ax[1] != "v_head_grouped") {
                return fail_se(err, RAD_E_UNSUPPORTED,
                               "state_edit: unsupported axes[0..1] ('" + ax[0] + "', '" + ax[1] +
                               "'); expected ('layer', 'v_head_grouped')");
            }
            if (ax[2] == "key" && ax[3] == "value") {
                kv_transposed = true;
            } else if (ax[2] == "value" && ax[3] == "key") {
                kv_transposed = false;
            } else {
                return fail_se(err, RAD_E_UNSUPPORTED,
                               "state_edit: unsupported axes[2..3] ('" + ax[2] + "', '" + ax[3] +
                               "'); expected ('key','value') or ('value','key')");
            }
        }
        if (j.contains("layers")) {
            if (!j["layers"].is_array() || j["layers"].empty())
                return fail_se(err, RAD_E_INVAL, "state_edit: JSON 'layers' must be a non-empty array");
            std::unordered_set<int32_t> seen;
            meta_layers.reserve(j["layers"].size());
            for (const auto& lv : j["layers"]) {
                if (!lv.is_number_integer())
                    return fail_se(err, RAD_E_INVAL, "state_edit: JSON 'layers' entries must be integers");
                const int64_t li = lv.get<int64_t>();
                if (li < 0 || li > std::numeric_limits<int32_t>::max())
                    return fail_se(err, RAD_E_INVAL, "state_edit: JSON layer index out of range");
                if (!seen.insert(static_cast<int32_t>(li)).second)
                    return fail_se(err, RAD_E_INVAL, "state_edit: duplicate layer index in JSON 'layers'");
                meta_layers.push_back(static_cast<int32_t>(li));
            }
        }
    }

    SafeTensorsFile st;
    const int rc = st.open_snapshot(st_path.string(), kMaxStateEditBytes);
    if (rc != RAD_OK) {
        return fail_se(err, rc, "state_edit: failed to open safetensors '" + st_path.string() + "'");
    }

    /* Check safetensors __metadata__ for operator string if JSON omitted it. */
    if (!st.metadata().empty()) {
        try {
            const Json mj = Json::parse(st.metadata());
            if (mj.is_object() && mj.contains("operator") && mj["operator"].is_string()) {
                const std::string sop = mj["operator"].get<std::string>();
                if (!sop.empty() && sop != "latentport.lptune.v1") {
                    return fail_se(err, RAD_E_UNSUPPORTED,
                                   "state_edit: unsupported safetensors operator '" + sop + "'");
                }
                if (meta_op.empty()) meta_op = sop;
            }
        } catch (...) {
            /* Non-critical metadata string; tensor shapes/dtypes still strictly validated below. */
        }
    }

    const StTensor* tb = st.find("B");
    const StTensor* tg = st.find("G");
    if (!tb || !tg) {
        return fail_se(err, RAD_E_INVAL,
                       "state_edit: safetensors must contain both 'B' and 'G' tensors");
    }
    if (tb->dtype != RAD_F32 || tg->dtype != RAD_F32) {
        return fail_se(err, RAD_E_DTYPE,
                       "state_edit: 'B' and 'G' tensors must have dtype F32 (got B=" +
                       tb->dtype_str + ", G=" + tg->dtype_str + ")");
    }
    if (tb->shape.size() != 4) {
        return fail_se(err, RAD_E_SHAPE,
                       "state_edit: tensor 'B' must be rank 4 [L, H, K, V]");
    }
    const int64_t L  = tb->shape[0];
    const int64_t H  = tb->shape[1];
    const int64_t D2 = tb->shape[2];
    const int64_t D3 = tb->shape[3];
    if (L <= 0 || H <= 0 || D2 <= 0 || D3 <= 0) {
        return fail_se(err, RAD_E_SHAPE, "state_edit: tensor 'B' has non-positive dimension");
    }
    const int64_t K = kv_transposed ? D2 : D3;
    const int64_t V = kv_transposed ? D3 : D2;

    bool g_shape_ok = false;
    if (tg->shape.size() == 4 && tg->shape[0] == L && tg->shape[1] == H) {
        if (kv_transposed && tg->shape[2] == K && tg->shape[3] == 1) g_shape_ok = true;
        if (!kv_transposed && ((tg->shape[2] == 1 && tg->shape[3] == K) ||
                               (tg->shape[2] == K && tg->shape[3] == 1))) g_shape_ok = true;
    } else if (tg->shape.size() == 3 &&
               tg->shape[0] == L && tg->shape[1] == H && tg->shape[2] == K) {
        g_shape_ok = true;
    }
    if (!g_shape_ok) {
        return fail_se(err, RAD_E_SHAPE,
                       "state_edit: tensor 'G' shape does not match [L, H, K, 1], [L, H, 1, K], or [L, H, K]");
    }

    if (!meta_layers.empty() && static_cast<int64_t>(meta_layers.size()) != L) {
        return fail_se(err, RAD_E_SHAPE,
                       "state_edit: JSON 'layers' length does not match B.shape[0]");
    }

    int64_t b_elems = 0, g_elems = 0, b_bytes = 0, g_bytes = 0;
    int64_t lh = 0, vk = 0;
    if (!mul_i64_checked(L, H, &lh) || !mul_i64_checked(V, K, &vk) ||
        !mul_i64_checked(lh, vk, &b_elems) || !mul_i64_checked(lh, K, &g_elems) ||
        !mul_i64_checked(b_elems, 4, &b_bytes) || !mul_i64_checked(g_elems, 4, &g_bytes)) {
        return fail_se(err, RAD_E_SHAPE, "state_edit: tensor size overflow");
    }
    if (!tb->data || tb->bytes != static_cast<uint64_t>(b_bytes) ||
        !tg->data || tg->bytes != static_cast<uint64_t>(g_bytes)) {
        return fail_se(err, RAD_E_SHAPE, "state_edit: tensor byte length mismatch in safetensors");
    }

    std::vector<float> tmp_b(static_cast<size_t>(b_elems));
    std::vector<float> tmp_g(static_cast<size_t>(g_elems));
    /* SafeTensors data offsets are not guaranteed to be 4-byte aligned when header_len % 4 != 0;
     * read via memcpy to stay strictly UB-free and alignment-safe on all inputs. */
    auto load_f32_unaligned = [](const uint8_t* base, int64_t idx) -> float {
        float v = 0.0f;
        std::memcpy(&v, base + static_cast<size_t>(idx) * sizeof(float), sizeof(float));
        return v;
    };

    /* Validate finiteness of every gain element. */
    for (int64_t i = 0; i < g_elems; ++i) {
        const float v = load_f32_unaligned(tg->data, i);
        if (!std::isfinite(v)) {
            return fail_se(err, RAD_E_INVAL,
                           "state_edit: non-finite value (NaN/Inf) in tensor 'G'");
        }
        tmp_g[static_cast<size_t>(i)] = v;
    }

    /* Validate finiteness of every bias element and transpose [L, H, K, V] -> [L, H, V, K]
     * so device reads align 100% with Radiance's [L, H, head_v, head_k] recurrent state. */
    if (kv_transposed) {
        for (int64_t l = 0; l < L; ++l) {
            for (int64_t h = 0; h < H; ++h) {
                const int64_t base = (l * H + h) * vk;
                for (int64_t k = 0; k < K; ++k) {
                    for (int64_t v = 0; v < V; ++v) {
                        const float val = load_f32_unaligned(tb->data, base + k * V + v);
                        if (!std::isfinite(val)) {
                            return fail_se(err, RAD_E_INVAL,
                                           "state_edit: non-finite value (NaN/Inf) in tensor 'B'");
                        }
                        tmp_b[static_cast<size_t>(base + v * K + k)] = val;
                    }
                }
            }
        }
    } else {
        for (int64_t i = 0; i < b_elems; ++i) {
            const float val = load_f32_unaligned(tb->data, i);
            if (!std::isfinite(val)) {
                return fail_se(err, RAD_E_INVAL,
                               "state_edit: non-finite value (NaN/Inf) in tensor 'B'");
            }
            tmp_b[static_cast<size_t>(i)] = val;
        }
    }

    source_path  = st_path.string();
    adapter_name = meta_adapter.empty() ? st_path.filename().string() : meta_adapter;
    op_name      = meta_op.empty() ? "latentport.lptune.v1" : meta_op;
    n_layers     = L;
    n_head_all   = H;
    head_v       = V;
    head_k       = K;
    if (is_scaled) {
        base_scale = 1.0f;
    } else if (has_scale_key) {
        base_scale = meta_scale;
    } else {
        base_scale = 0.07f;
    }
    epsilon = meta_eps;
    layers  = std::move(meta_layers);
    bias_vk = std::move(tmp_b);
    gain    = std::move(tmp_g);
    return RAD_OK;
}

int StateEditAdapter::slice_for_rank(int64_t head_off, int64_t n_head_local,
                                     std::vector<float>* out_bias,
                                     std::vector<float>* out_gain) const {
    if (!loaded() || !out_bias || !out_gain) return RAD_E_INVAL;
    if (head_off < 0 || n_head_local <= 0 || head_off > n_head_all ||
        n_head_local > n_head_all - head_off)
        return RAD_E_SHAPE;

    const int64_t vk = head_v * head_k;
    out_bias->resize(static_cast<size_t>(n_layers * n_head_local * vk));
    out_gain->resize(static_cast<size_t>(n_layers * n_head_local * head_k));
    for (int64_t l = 0; l < n_layers; ++l) {
        const float* src_b = bias_vk.data() + (l * n_head_all + head_off) * vk;
        float*       dst_b = out_bias->data() + (l * n_head_local) * vk;
        std::memcpy(dst_b, src_b, static_cast<size_t>(n_head_local * vk) * sizeof(float));

        const float* src_g = gain.data() + (l * n_head_all + head_off) * head_k;
        float*       dst_g = out_gain->data() + (l * n_head_local) * head_k;
        std::memcpy(dst_g, src_g, static_cast<size_t>(n_head_local * head_k) * sizeof(float));
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ StateEditSeqTracker */

std::vector<std::string> state_edit_parse_routes(const std::string& csv) {
    std::vector<std::string> out;
    size_t pos = 0;
    while (pos <= csv.size()) {
        const size_t comma = csv.find(',', pos);
        const std::string tok = trim_copy(
            comma == std::string::npos ? csv.substr(pos) : csv.substr(pos, comma - pos));
        if (!tok.empty()) out.push_back(tok);
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    return out;
}

void StateEditSeqTracker::configure(bool route_gated, bool skip_nothink,
                                    const std::string& routes_csv) {
    route_gated_   = route_gated;
    skip_nothink_  = skip_nothink;
    target_routes_ = state_edit_parse_routes(routes_csv);
    /* Fail closed: if route_gated_ is true and target_routes_ is empty, match zero routes. */
}

void StateEditSeqTracker::clear() {
    entries_.clear();
}

void StateEditSeqTracker::on_prefill_chunk(uint64_t seq, int32_t ctx_len, bool restored_ckpt) {
    if (ctx_len == 0 || restored_ckpt) {
        Entry& e = entries_[seq];
        e.applied       = false;
        e.has_route     = false;
        e.cast_route_id = -2;
    }
}

void StateEditSeqTracker::on_preempt(uint64_t seq) {
    auto it = entries_.find(seq);
    if (it != entries_.end()) {
        it->second.applied       = false;
        it->second.has_route     = false;
        it->second.cast_route_id = -2;
    }
}

void StateEditSeqTracker::on_cast_route(uint64_t seq, int32_t route_id) {
    Entry& e = entries_[seq];
    e.has_route     = true;
    e.cast_route_id = route_id;
}

bool StateEditSeqTracker::matches_route(int32_t route_id,
                                        const std::vector<std::string>& route_names) const {
    if (route_id < 0 || static_cast<size_t>(route_id) >= route_names.size()) return false;
    const std::string& name = route_names[static_cast<size_t>(route_id)];
    for (const std::string& target : target_routes_) {
        if (target == name) return true;
    }
    return false;
}

bool StateEditSeqTracker::should_apply(uint64_t seq,
                                       bool is_prefill,
                                       bool produces_token,
                                       bool is_running,
                                       bool thinking_disabled,
                                       const std::vector<std::string>& route_names) const {
    if (!is_prefill || !produces_token || !is_running) return false;
    if (skip_nothink_ && thinking_disabled) return false;

    auto it = entries_.find(seq);
    if (it != entries_.end() && it->second.applied) return false;

    if (!route_gated_) return true;

    /* Route-gated mode: fail-closed unless a latched CAST route explicitly matches target_routes_. */
    if (it == entries_.end() || !it->second.has_route) return false;
    return matches_route(it->second.cast_route_id, route_names);
}

void StateEditSeqTracker::mark_applied(uint64_t seq) {
    entries_[seq].applied = true;
}

bool StateEditSeqTracker::has_applied(uint64_t seq) const {
    auto it = entries_.find(seq);
    return it != entries_.end() && it->second.applied;
}

void StateEditSeqTracker::on_finish(uint64_t seq) {
    entries_.erase(seq);
}

void StateEditSeqTracker::prune_dead(const std::function<bool(uint64_t)>& is_live) {
    for (auto it = entries_.begin(); it != entries_.end(); ) {
        if (!is_live(it->first)) it = entries_.erase(it);
        else ++it;
    }
}

/* ------------------------------------------------------------------ state_edit_launch_rank */

int state_edit_launch_rank(const StateEditRankDev& rk,
                           void* state_slot_base_layer0,
                           uint32_t state_dtype,
                           int64_t layer_stride_bytes,
                           int64_t head_v,
                           int64_t head_k,
                           const std::vector<int32_t>& pool_layer_slots,
                           bool contiguous_layers,
                           int32_t first_pool_layer,
                           float eff_scale,
                           float eps,
                           RadStream stream,
                           bool* out_launched) {
    if (out_launched) *out_launched = false;
    if (!rk.kernel || !rk.kernel->launch || !rk.bias_dev || !rk.gain_dev ||
        !state_slot_base_layer0 || pool_layer_slots.empty()) {
        return RAD_E_INVAL;
    }
    if (eff_scale == 0.0f) return RAD_OK;

    const int64_t elem_bytes = rad_dtype_bytes(state_dtype, 1);
    if (elem_bytes <= 0) return RAD_E_UNSUPPORTED;

    const int64_t L          = static_cast<int64_t>(pool_layer_slots.size());
    const int64_t H          = rk.n_head_local;
    const int64_t head_elems = head_v * head_k;
    const int64_t layer_elems = H * head_elems;

    auto make_params = [&](int64_t n_lay, RadParam out_p[6]) {
        out_p[0] = RadParam{ "n_layers", RAD_P_INT, (long long)n_lay, 0, nullptr, 0.0 };
        out_p[1] = RadParam{ "n_head",   RAD_P_INT, (long long)H,     0, nullptr, 0.0 };
        out_p[2] = RadParam{ "head_v",   RAD_P_INT, (long long)head_v,0, nullptr, 0.0 };
        out_p[3] = RadParam{ "head_k",   RAD_P_INT, (long long)head_k,0, nullptr, 0.0 };
        out_p[4] = RadParam{ "scale",    RAD_P_F64, 0, 0, nullptr, static_cast<double>(eff_scale) };
        out_p[5] = RadParam{ "eps",      RAD_P_F64, 0, 0, nullptr, static_cast<double>(eps) };
    };

    const bool can_batch = contiguous_layers &&
                           (L <= 1 || (layer_stride_bytes > 0 &&
                                       (layer_stride_bytes % elem_bytes) == 0 &&
                                       (layer_stride_bytes / elem_bytes) >= layer_elems));
    if (can_batch) {
        const int64_t s_lstr = (L > 1) ? (layer_stride_bytes / elem_bytes) : layer_elems;
        char* s_ptr = static_cast<char*>(state_slot_base_layer0) +
                      static_cast<int64_t>(first_pool_layer) * layer_stride_bytes;
        RadTensor ts[3]{};
        ts[0].data = s_ptr; ts[0].dtype = state_dtype; ts[0].rank = 4;
        ts[0].shape[0] = L; ts[0].shape[1] = H; ts[0].shape[2] = head_v; ts[0].shape[3] = head_k;
        ts[0].stride[3] = 1; ts[0].stride[2] = head_k; ts[0].stride[1] = head_elems; ts[0].stride[0] = s_lstr;

        ts[1].data = rk.bias_dev; ts[1].dtype = RAD_F32; ts[1].rank = 4;
        ts[1].shape[0] = L; ts[1].shape[1] = H; ts[1].shape[2] = head_v; ts[1].shape[3] = head_k;
        ts[1].stride[3] = 1; ts[1].stride[2] = head_k; ts[1].stride[1] = head_elems; ts[1].stride[0] = layer_elems;

        ts[2].data = rk.gain_dev; ts[2].dtype = RAD_F32; ts[2].rank = 3;
        ts[2].shape[0] = L; ts[2].shape[1] = H; ts[2].shape[2] = head_k;
        ts[2].stride[2] = 1; ts[2].stride[1] = head_k; ts[2].stride[0] = H * head_k;

        RadParam ps[6];
        make_params(L, ps);
        RadArgs a{};
        a.t = ts; a.n_t = 3; a.p = ps; a.n_p = 6;
        const int rc = rk.kernel->launch(&a, stream);
        if (rc == RAD_OK && out_launched) *out_launched = true;
        return rc;
    }

    /* Non-contiguous layer subset fallback: launch L == 1 per matched pool layer. */
    RadParam ps[6];
    make_params(1, ps);
    for (int64_t ai = 0; ai < L; ++ai) {
        const int32_t pl = pool_layer_slots[static_cast<size_t>(ai)];
        char* s_ptr = static_cast<char*>(state_slot_base_layer0) +
                      static_cast<int64_t>(pl) * layer_stride_bytes;
        float* b_ptr = static_cast<float*>(rk.bias_dev) + ai * layer_elems;
        float* g_ptr = static_cast<float*>(rk.gain_dev) + ai * (H * head_k);

        RadTensor ts[3]{};
        ts[0].data = s_ptr; ts[0].dtype = state_dtype; ts[0].rank = 4;
        ts[0].shape[0] = 1; ts[0].shape[1] = H; ts[0].shape[2] = head_v; ts[0].shape[3] = head_k;
        ts[0].stride[3] = 1; ts[0].stride[2] = head_k; ts[0].stride[1] = head_elems; ts[0].stride[0] = layer_elems;

        ts[1].data = b_ptr; ts[1].dtype = RAD_F32; ts[1].rank = 4;
        ts[1].shape[0] = 1; ts[1].shape[1] = H; ts[1].shape[2] = head_v; ts[1].shape[3] = head_k;
        ts[1].stride[3] = 1; ts[1].stride[2] = head_k; ts[1].stride[1] = head_elems; ts[1].stride[0] = layer_elems;

        ts[2].data = g_ptr; ts[2].dtype = RAD_F32; ts[2].rank = 3;
        ts[2].shape[0] = 1; ts[2].shape[1] = H; ts[2].shape[2] = head_k;
        ts[2].stride[2] = 1; ts[2].stride[1] = head_k; ts[2].stride[0] = H * head_k;

        RadArgs a{};
        a.t = ts; a.n_t = 3; a.p = ps; a.n_p = 6;
        const int rc = rk.kernel->launch(&a, stream);
        if (rc != RAD_OK) return rc;
        if (out_launched) *out_launched = true;
    }
    return RAD_OK;
}

}  /* namespace rad */

#endif /* RAD_OMNI_ONLY */
