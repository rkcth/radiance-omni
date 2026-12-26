/* hf_model.h -- a model source (the `model` key, or a tool's --model) that names a Hugging Face
 * repo instead of a local path.
 *
 * `model: StillDeadcode/minicpm5-2b-fp8` fetches the repo with scripts/hfget.sh into
 * the download directory and serves what it fetched: the one container at the repo's top level,
 * or the directory as a checkpoint when it holds none. Every start re-checks the hub, so a
 * changed file is fetched again before bring-up; a start that cannot reach the hub serves the
 * copy a complete earlier fetch left.
 *
 * Under #ifdef RAD_OMNI_ONLY (OMNI-ONLY — DO NOT UPSTREAM):
 * Also supports direct HuggingFace `:tag` pulls (`rkcth/Qwen3.8-27B-Radiance-Omni:16gb`),
 * catalog short aliases (`muse-1.5`, `qwen3.8-27b:16gb`), and hardware-matched `auto` selection
 * with zero new C++ library dependencies. */
#pragma once

#include "rad_core.h"

#include <cstdint>
#include <string>
#include <vector>

namespace rad {

/* Is `s` a repo id ("owner/name") rather than a path? A path that exists always wins. A repo id is
 * exactly two non-empty parts of [A-Za-z0-9._-], neither starting with '.' or '-', and a name that
 * does not end like a model file (.rad, .safetensors, .gguf, .json): a missing local file should
 * be reported as missing, not looked up on the hub. */
bool hf_repo_id(const std::string& s);

/* $XDG_CACHE_HOME/radiance/hf, else $HOME/.cache/radiance/hf (falling back to
 * ${TMPDIR:-/tmp}/radiance-<euid>/hf when $HOME is not writable, e.g. non-root containers with
 * HOME=/); empty if neither XDG_CACHE_HOME nor HOME is set. */
std::string hf_default_download_dir();

/* What to serve from a fetched repo directory: its one top-level .rad, or the directory itself (a
 * checkpoint) when it holds none. Several containers are ambiguous: empty, and *why names them. */
std::string hf_served_path(const std::string& dir, std::string* why);

/* If c.model is a repo id, fetch it and point c.model at what to serve. False after an error has
 * been logged. */
bool resolve_hf_model(Config& c);

/* Default Hugging Face repository holding published control vectors. */
inline constexpr const char* kHfVectorsRepo = "StillDeadcode/radiance-vectors";

/* Persistent local cache directory for fetched control vectors
 * (`<download_dir>/StillDeadcode/radiance-vectors`), or "" when no cache root is available. */
std::string hf_vectors_cache_dir(const Config& c);

/* Fetch/refresh `kHfVectorsRepo` into `hf_vectors_cache_dir(c)` via scripts/hfget.sh. On success
 * (or offline fallback when a complete `.hfget-manifest` already exists), writes the directory
 * path to `*out_dir` and returns true. */
bool hf_fetch_vectors(const Config& c, std::string* out_dir);

#ifdef RAD_OMNI_ONLY
/* ================================================================== OMNI-ONLY — DO NOT UPSTREAM */
/* Direct HF `:tag`, short-alias, and `auto` .omni resolver & zero-dep curl downloader. */

struct OmniHfSpec {
    enum class Kind {
        None = 0,
        RepoTag,      /* owner/repo:tag (e.g. rkcth/Qwen3.8-27B-Radiance-Omni:16gb) */
        CatalogAlias, /* short alias (e.g. muse-1.5, qwen3.8-27b, qwen3.8-27b:16gb) */
        AutoHardware, /* "auto" -> hardware-matched catalog flagship */
    };
    Kind        kind = Kind::None;
    std::string repo;     /* set for RepoTag */
    std::string tag;      /* tag for RepoTag, or optional explicit variant for CatalogAlias */
    std::string alias;    /* canonical catalog id for CatalogAlias */
};

struct OmniHfTreeEntry {
    std::string path;
    uint64_t    size = 0;
    std::string lfs_oid; /* required 64-hex SHA-256 */
};

/* Returns true if `s` ends with a known local model/config extension (.yaml, .yml, .json, .rad,
 * .gguf, .safetensors, .bin, .omni). */
bool omni_hf_is_known_local_extension(const std::string& s);

/* Parse a direct Omni HF/alias/auto specifier.
 * Strict local-path precedence: if `s` exists on disk, starts with /, ./, ../, ~/, or is an
 * untagged local extension path, ALWAYS returns false (never leaks local paths to HF). */
bool omni_hf_parse_spec(const std::string& s, OmniHfSpec* out = nullptr);

/* Strict validation for `--revision` (`^[A-Za-z0-9._/-]{1,128}$`, no `..`, no leading `.`/`-`/`/`,
 * no `%`/`?`/`#`/control chars). */
bool omni_hf_valid_revision(const std::string& rev);

/* Strict validation for `HF_TOKEN` (printable non-whitespace ASCII [\x21-\x7E]). */
bool omni_hf_valid_hf_token(const std::string& token);

/* Escape `\` and `"` and format stdin `--config -` header line (`header = "Authorization: Bearer ..."`).
 * Returns empty string if token is invalid. */
std::string omni_hf_format_curl_auth_config(const std::string& token);

/* Shared models cache dir: override -> $RADIANCE_MODELS_DIR -> $XDG_CACHE_HOME/radiance/models ->
 * $HOME/.cache/radiance/models. */
std::string omni_hf_models_cache_dir(const std::string& override_dir = "");

/* Select a single `.omni` entry from an HF tree listing by `:tag`, enforcing:
 *   - no `/`, `..`, control chars, `#`, `?`, or leading `.`
 *   - valid 64-hex `lfs_oid` and size in (0, 256 GiB]
 *   - delimited stem token matching (`[-_.]`) before substrings so `:6gb` never matches `-16gb-`
 *   - highest `-v<N>.omni` auto-selection on identical variant stem; error listing candidates on collision */
int omni_hf_select_tree_entry(const std::vector<OmniHfTreeEntry>& entries,
                              const std::string& tag,
                              OmniHfTreeEntry* out,
                              std::string* err = nullptr);

/* Hardware-aware model & variant selection for `radiance auto`. */
void omni_hf_select_auto_model(double per_gpu_vram_gib, int gpu_count, double ram_gib,
                               std::string* model_id_out, std::string* variant_out);

/* Full resolve + hardened download + SHA-256 + OmniFile/semver verification + `.hf_index` caching. */
int omni_hf_resolve_and_pull(const std::string& spec_str,
                             const std::string& download_dir,
                             const std::string& revision,
                             double per_gpu_vram_gib,
                             int gpu_count,
                             double ram_gib,
                             std::string* resolved_local_path,
                             std::string* err = nullptr);
#endif  /* RAD_OMNI_ONLY */

}  /* namespace rad */
