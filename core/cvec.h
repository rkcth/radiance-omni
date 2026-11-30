/* cvec.h -- control vectors: one GGUF direction per layer, projected out of the residual stream.
 *
 * The format is llama.cpp's `controlvector` GGUF: `direction.<l>` tensors of f32, n_embd wide. The
 * operation is llama.cpp's `--cvec-mode project`
 *
 *     h <- h - s_l (h . v_l) v_l          v_l = d_l / |d_l|,  s_l = |d_l| * package scale
 *
 * applied by an architecture plugin that declares RadArchProbe::control_vector_ok (qwen4exp_fp8
 * issues `hc_project` on every stream of its gated residual). The layer range and scale come from
 * the package's JSON beside the file; without one, every direction the file carries steers at
 * scale 1.
 *
 * The vector shipped in data/vectors/ is a refusal-direction projection for Qwen3.8-Flash-Next:
 * with it on, the model declines far fewer requests. It is loaded only with --control-vector, and
 * each request can name its own choice.
 *
 * With --control-vector-slots N the deployment holds N directions tables on each card instead of
 * one, filled and replaced while it serves (CvecSlots below), and a request names the slot it
 * wants. Without the flag nothing here but the loader runs.
 *
 * A file is refused unless
 *
 *   - `general.architecture` is `controlvector`,
 *   - `controlvector.model_hint`, when present, is this model's architecture id,
 *   - every tensor is `direction.<l>`, F32, one dimension, exactly the model's `n_embd`, and
 *     1 <= l < the model's layer count (an upload's `<l>` written in plain decimal),
 *   - every direction has a finite, nonzero length,
 *   - the layer range lies inside the model and every layer in it has a direction.
 */
#pragma once
#include "rad_internal.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace rad {

/* The largest vector file an admin upload may be, and the largest strength an upload or a re-tune
 * may state (a file the deployment found at startup keeps its own). The published vector is under
 * half a MiB; a strength past a handful destroys the model. */
inline constexpr int64_t kCvecUploadMaxBytes = 32ll << 20;
inline constexpr float   kCvecMaxStrength    = 16.0f;
inline constexpr int     kCvecMaxSlots       = 64;
/* Maximum number of control-vector slots stacked on a single request. */
inline constexpr int     kCvecMaxStack       = 3;
inline constexpr int     kCastMaxSeqSlots    = 256;
inline constexpr int     kCastPerTokCap      = 4096;
inline constexpr int     kCastMaxRoutes      = 16;
inline constexpr int     kCastMaxExperts     = 16;
/* The slot a request that says `true`, the runtime default and --control-vector-variant use. */
inline constexpr const char* kCvecDefaultSlot = "default";
/* Reserved slot alias for sequence-latched CAST auto-routing. */
inline constexpr const char* kCvecAutoSlot    = "auto";
/* How long a request waits for the slot it names to finish being written. */
inline constexpr std::chrono::milliseconds kCvecBusyWait{2000};

/* How a control vector modifies each residual stream:
 *   Project: h <- h - s_l (h . v_l) v_l   (directional ablation; strength > 0)
 *   Add:     h <- h + s_l v_l             (additive steering; strength != 0, sign steers toward/away)
 *   Cast:    L_r ridge probe -> seq-latched route -> phase-gated additive expert */
enum class CvecMode : uint8_t { Project = 0, Add = 1, Cast = 2 };

const char* control_vector_mode_name(CvecMode m);
bool        control_vector_mode_parse(const std::string& s, CvecMode* out);

/* A caller's own layer range, strength and mode, each in place of the package JSON's where given. */
struct CvecTune {
    std::optional<int>      first, last;
    std::optional<float>    strength;
    std::optional<CvecMode> mode;
    bool empty() const { return !first && !last && !strength && !mode; }
};

/* What a loaded vector keeps on the host, before it is uploaded per rank. `dir` is
 * [n_layers * n_embd] f32, unit rows, row 0 unused (the format has no direction for layer 0);
 * `scales[l]` is |d_l| * user scale, or 0 where the layer is outside the loaded range. */
class Program;

struct ControlVector {
    std::vector<float> dir;
    std::vector<float> scales;
    std::vector<float> norms;         /* |d_l| for every direction carried, 0 where none */
    int64_t n_embd = 0;
    int64_t n_layers = 0;
    int64_t n_dirs = 0;               /* directions the file carried (47 for the published one) */
    int64_t dir_streams = 1;          /* 1 = broadcast [n_embd], >1 = per-stream [hc * n_embd] */
    int     first = -1, last = -1;    /* inclusive layer range */
    float   user_scale = 1.0f;
    CvecMode mode = CvecMode::Project;
    std::string path;

    /* CAST auto-routing package (populated when mode == CvecMode::Cast, or attached alongside slots). */
    bool                     cast_loaded = false;
    int                      cast_router_layer = -1;
    int                      cast_n_routes = 0;
    int                      cast_n_experts = 0;
    int64_t                  cast_dir_streams = 1;  /* 1 = broadcast [n_embd], >1 = per-stream [hc * n_embd] */
    int                      cast_first = -1, cast_last = -1;
    int64_t                  cast_think_after = 24;
    int64_t                  cast_think_ramp_start = 24;
    int64_t                  cast_think_ramp_end = 24;
    float                    cast_prefill_out_boost = 1.0f;
    bool                     cast_reroute_on_think_close = false;
    bool                     cast_per_token_route = false;
    float                    cast_min_margin = 0.0f;
    float                    cast_soft_margin = 0.0f;
    float                    cast_top2_min_score = 0.0f;
    std::vector<std::string> cast_route_names;
    std::vector<std::string> cast_expert_names;
    std::vector<float>       cast_router_data;  /* [(1 + n_routes) * n_embd + 2 * n_routes] f32 (mu, W, bias, compat) */
    std::vector<float>       cast_dir_data;     /* [n_layers * n_experts * n_embd] f32 (pre-scaled) */
    std::vector<int32_t>     cast_rmap;         /* [n_routes * 3] i32 ([think_early, think_late, output]) */
    uint64_t                 cast_salt = 0;

    bool loaded() const { return n_layers > 0 && n_embd > 0; }
    bool has_cast() const { return cast_loaded && cast_n_routes > 0 && cast_n_experts > 0; }
    int64_t dir_width() const { return n_embd * (dir_streams > 1 ? dir_streams : 1); }
    int64_t cast_dir_width() const { return n_embd * (cast_dir_streams > 1 ? cast_dir_streams : 1); }
    /* Whether layer `l` is steered, i.e. a kernel has something to project. Mirror of the loader's
     * range check, used by the architecture plugin at declare. */
    bool covers(int64_t l) const {
        return loaded() && l >= first && l <= last && l < (int64_t) scales.size() &&
               scales[(size_t) l] != 0.0f;
    }
};

/* One rank's contiguous GPU allocation for CAST tables: [dir | router | rmap | seq_route]. */
struct CastDevice {
    void*          base = nullptr;
    const float*   dir = nullptr;
    const float*   router = nullptr;
    const int32_t* rmap = nullptr;
    int32_t*       seq_route = nullptr;
    int64_t        bytes = 0;
};

/* Read and validate `path` against a model of `n_embd` and `n_model_layers`. `path`'s own
 * `<stem>.json` supplies `layer_range` and `scale`; one that is not JSON or names a mode other than
 * `project` is refused. Without it, every layer the file carries steers at scale 1. */
int control_vector_load(const std::string& path, const std::string& arch, int64_t n_embd,
                        int64_t n_model_layers, ControlVector* out, std::string* err,
                        const CvecTune& tune = {}, int64_t n_hc = 1);

/* The same checks over a file's bytes, which have no JSON beside them: `tune` states the range and
 * strength, else every direction carried at strength 1. This and the path upload below also refuse
 * a tensor name that is not plain decimal, a length f32 cannot normalise and a strength past
 * kCvecMaxStrength. */
int control_vector_load_bytes(std::vector<uint8_t> bytes, const std::string& label,
                              const std::string& arch, int64_t n_embd, int64_t n_model_layers,
                              ControlVector* out, std::string* err, const CvecTune& tune = {},
                              int64_t n_hc = 1);

/* The admin path upload: `path` must be a regular file no larger than kCvecUploadMaxBytes. It is
 * read into memory once, so what is validated is what is installed; its `<stem>.json` applies,
 * under `tune`. */
int control_vector_load_upload(const std::string& path, const std::string& arch, int64_t n_embd,
                               int64_t n_model_layers, ControlVector* out, std::string* err,
                               const CvecTune& tune = {}, int64_t n_hc = 1);

/* Where a vector for `model_path` is looked for:
 * the container's sidecar, then one generic name in the container's directory, then each
 * $RADIANCE_HOME's `vectors/` directory. Mirrors gen_sidecar_path's naming so an operator who
 * already knows the generation-config convention knows this one. */
std::string control_vector_sidecar_path(const std::string& model_path);

/* Sets *found to the first candidate that exists and is non-empty, or to "" when none does. *tried receives the candidates, for the log line that says why the feature is
 * unavailable on this deployment. Discovery is a filesystem test only; whether the file is
 * compatible is control_vector_load's answer. */
int control_vector_discover(const std::string& model_path, const std::string& arch,
                            const std::string& radiance_home, std::string* found,
                            std::string* tried);

/* Build the ABI view for one rank. `dir_device` is that rank's [n_layers, n_embd] f32 copy;
 * `cast_dev`, when non-null and `cv.has_cast()`, attaches the CAST router & expert device pointers. */
RadControlVector control_vector_view(const ControlVector& cv, const float* dir_device,
                                     const CastDevice* cast_dev = nullptr);

/* Upload the host table to a fresh device buffer on rank `rank`, or null on failure. The caller
 * owns the buffer and frees it with rad_dev_free. */
const float* control_vector_upload(const ControlVector& cv, int rank);

/* Upload CAST tables to a single contiguous 64-byte-aligned device allocation on `rank`. */
bool control_vector_upload_cast(const ControlVector& cv, int rank, CastDevice* out);
void control_vector_free_cast(CastDevice* cd);

/* The layer salt a cache uses so that blocks and linear-state snapshots computed with the mode on
 * are never handed to a request with it off (or to another vector's). 0 for "off", which is also
 * the value the engine uses with no vector loaded, so a deployment without the feature hashes
 * exactly as it did before it existed. */
uint64_t control_vector_salt(const ControlVector& cv);

/* Order-sensitive cache salt for a two-slot stack (`first` applied before `second`). */
uint64_t control_vector_combine_salt(uint64_t first, uint64_t second);

/* RAD_E_UNSUPPORTED (*why names the kernel and its library) unless every kernel resolved for
 * every `hc_project` op of `p`, in every band and domain, advertises every capability bit in
 * `required` (default: RAD_KERNEL_CAP_CVEC_ROW_OFFSET). */
int control_vector_check_kernels(const Program& p, std::string* why,
                                 uint64_t required = RAD_KERNEL_CAP_CVEC_ROW_OFFSET);

/* ------------------------------------------------------------------ slots */
/* The scale a slot table declares for each layer (row 0: 0): that of `cv`, the vector found at
 * startup, where it steers, else 1. */
std::vector<float> control_vector_base_scales(const ControlVector& cv);

/* One slot's block of the table as the card holds it, [n_layers, n_embd]: row l is
 * v_l * sqrt(|d_l| * strength / base_l) for l in the range and zero outside it, so that a kernel
 * applying the table's scale base_l (`base`, else 1) removes |d_l| * strength * (h . v_l) v_l, and
 * nothing at all on a layer outside the range. `strength` is cv.user_scale. Folded against its own
 * base scales, a vector's rows in its range are its unit directions bit for bit, so the default
 * slot computes what the single vector computes. RAD_E_INVAL (*err) for a strength that is not a
 * positive number, an empty range or a layer in it with no direction. */
int control_vector_fold(const ControlVector& cv, std::vector<float>* rows, std::string* err,
                        const std::vector<float>* base = nullptr, int64_t target_streams = 0);

/* A slot name: 1..64 of [A-Za-z0-9._-], and none of true, false, on, off (what a client that
 * meant the boolean would send as a string). */
bool control_vector_name_ok(const std::string& name);
inline constexpr const char* kCvecNameRule =
    "a control vector name is 1..64 of [A-Za-z0-9._-], and not true, false, on or off";

/* Which vector each of a deployment's N slots holds, who is using it, and when it may be written.
 * Host bookkeeping only: the caller's Writer copies the bytes to the cards.
 *
 * A request holds its slot from the moment it is resolved until the scheduler closes it, so a
 * waiting, running or preempted request all count, and a slot with a holder is never written,
 * re-tuned or removed (RAD_E_STATE). A slot being written is busy: a request naming it waits for
 * the write, bounded. Both rules are decided under one mutex, so no request can see two versions
 * of a slot. The salt is a hash of the block's bytes, so a prefix cached under one version is
 * never matched under another, and a version loaded again finds its own.
 *
 * A write that fails part way leaves the slot `failed`: named, unusable, until it is uploaded
 * again or removed. Thread-safe; changes are serialised among themselves. */
class CvecSlots {
public:
    /* Copies `rows` (n_layers * n_embd f32) into slot `slot` on every rank, at a point where no
     * step is on the card. RAD_OK; RAD_E_STATE when it declined and wrote nothing; any other
     * error means the slot's bytes are unknown. */
    using Writer = std::function<int(int slot, const std::vector<float>& rows, std::string* err)>;

    /* A request's claim on a slot. `offset` is the block's first element in the table. */
    struct Lease {
        int                   slot = -1;
        int32_t               offset = 0;
        uint64_t              salt = 0;
        CvecMode              mode = CvecMode::Project;
        std::shared_ptr<void> hold;
    };

    /* Whether an [n, n_layers, n_hc * n_embd] table can be addressed by a row's int32 switch. */
    static bool fits(int n, int64_t n_layers, int64_t n_embd, int64_t n_hc = 1);

    /* `base_scales`: the scale per layer the table is declared with; empty means 1.
     * `allow_add`: whether the resolved `hc_project` kernels advertise RAD_KERNEL_CAP_CVEC_ADD.
     * `n_hc`: residual stream count (>1 allocates [n_layers, n_hc * n_embd] per slot so both
     * legacy [n_embd] broadcast and native [n_hc * n_embd] per-stream GGUFs coexist). */
    CvecSlots(int n, const std::string& arch, int64_t n_embd, int64_t n_layers,
              std::vector<float> base_scales = {}, bool allow_add = true, int64_t n_hc = 1);

    int     size() const;
    int64_t block_elems() const;
    int64_t n_embd() const;
    int64_t n_layers() const;
    int64_t n_hc() const;
    const std::string& arch() const;
    void    set_allow_add(bool ok);
    bool    allow_add() const;

    /* Fill slot 0 before anything is served, the card already holding `rows`. */
    int seed(const std::string& name, const ControlVector& cv, std::string* err);

    /* RAD_OK; RAD_E_NOTFOUND, no vector of that name; RAD_E_STATE, its last upload failed, it is
     * still being written after `wait`, or the table is closed. */
    int acquire(const std::string& name, Lease* out, std::string* err,
                std::chrono::milliseconds wait = kCvecBusyWait);

    /* Upload `cv` as `name`, replacing that name's vector or taking a free slot. RAD_E_INVAL
     * (nothing touched), RAD_E_STATE (in use), RAD_E_FULL (no free slot), else the writer's. */
    int install(const std::string& name, const ControlVector& cv, const Writer& write,
                std::string* err);
    /* Change a loaded vector's range or strength from its kept directions. RAD_E_NOTFOUND, and
     * otherwise as install. */
    int retune(const std::string& name, const CvecTune& tune, const Writer& write,
               std::string* err);
    /* Free the slot. The card is not written: no request can name the block, and the next upload
     * overwrites it. RAD_E_NOTFOUND or RAD_E_STATE, the latter also for the default slot while
     * *default_on, the runtime default, is set. */
    int remove(const std::string& name, std::string* err,
               const std::atomic<bool>* default_on = nullptr);
    /* Set *flag, the runtime default, if the default slot is ready: neither empty, being written
     * nor failed. Otherwise RAD_E_STATE and *flag as it was. */
    int enable_default(std::atomic<bool>* flag, std::string* err);

    /* Whether `name` names a usable or loading vector. */
    bool has(const std::string& name) const;
    int  in_use(const std::string& name) const;
    /* The range, strength, source and optional mode of a ready vector; false for none of that
     * name. */
    bool info(const std::string& name, int* first, int* last, float* strength,
              std::string* source, CvecMode* mode = nullptr) const;
    /* The listing GET /admin/control-vectors returns. */
    std::string json() const;
    /* Wake and refuse every waiter, and refuse what follows: the engine is stopping. */
    void close();

private:
    struct State;
    /* Held by the leases too, so one that outlives the engine releases into live memory. */
    std::shared_ptr<State> s_;
};

}  /* namespace rad */
