// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 Hero422
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from StillDeadcode/radiance quant/ and Hero422/rad-exl3-mix, modified for KTQ.
/* ktq_src.h -- reading a KTQ (or legacy EXL3) checkpoint directory (turboderp's exllamav3 conversion) one tensor at a time.
 *
 * A directory is config.json (whose quantization_config.quant_method must be "ktq" or legacy "exl3") and safetensors shards,
 * named by model.safetensors.index.json, or one model.safetensors. The index and each shard's header are
 * parsed once and kept (names, dtypes, shapes, offsets: metadata only); a tensor's bytes are read on demand
 * into the caller's buffer and nothing of them is kept. Every call is safe from several threads at once --
 * rad-convert quantises small weights in parallel.
 *
 * Little-endian hosts only: tensor bytes are handed over as stored. Source::open refuses a big-endian host.
 */
#pragma once

#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace ktq {

/* ------------------------------------------------------------------ JSON (just what these files need) */
struct Json {
    enum Kind { Null, Bool, Num, Str, Arr, Obj } kind = Null;
    bool b = false;
    double num = 0;
    std::string str;
    std::vector<Json> arr;
    std::deque<std::pair<std::string, Json>> obj;
    std::unordered_map<std::string, size_t> obj_idx;   /* O(1) lookup into obj */
    const Json* get(const char* key) const;   /* an object's member, or null */
};
/* Parse [p, end). False with `why` on malformed text or nesting deeper than 64. */
bool parse_json(const char* p, const char* end, Json* out, std::string* why);

/* ------------------------------------------------------------------ the checkpoint */
struct Tensor {
    std::string          file;     /* the shard's path */
    std::string          dtype;    /* safetensors' tag: "I16", "F16", "I32", ... */
    std::vector<int64_t> shape;
    uint64_t             begin = 0, end = 0;   /* absolute byte offsets in `file` */
    uint64_t bytes() const { return end - begin; }
};

class Source {
public:
    /* Open and cache the directory's Source once per process. Returns null with `why` when it is
     * not a KTQ checkpoint this reader supports. */
    static Source* open(const std::string& dir, std::string* why);

    const std::string& dir() const { return dir_; }
    int64_t n_layers() const { return n_layers_; }   /* num_hidden_layers or layers_block_type length */
    bool    has_mamba_dims() const { return mamba_wa_ > 0; }
    int64_t mamba_wa() const { return mamba_wa_ > 0 ? mamba_wa_ : 8192; }
    int64_t mamba_xbc() const { return mamba_xbc_ > 0 ? mamba_xbc_ : 10240; }
    int64_t mamba_dt() const { return mamba_dt_ > 0 ? mamba_dt_ : 128; }

    /* Look a tensor up: 1 found, 0 absent, -1 error (`why`). Lock-free across already-loaded shards. */
    int find(const std::string& name, Tensor* out, std::string* why);
    /* Read its bytes into dst (t.bytes() of them) via a bounded thread-safe FD pool. */
    bool read(const Tensor& t, void* dst, std::string* why) const;

    /* Stat-validated cached stamp.json access: 1 found (out_json populated), 0 absent, -1 error (`why`). */
    int read_stamp_cached(std::shared_ptr<const Json>* out_json, std::string* why);

    /* Stat-validated cached .npy int64 vector read (head_perm.npy). */
    bool read_npy_i64_cached(const std::string& path, std::shared_ptr<const std::vector<int64_t>>* out,
                             std::string* why);

private:
    struct ShardState {
        std::once_flag once;
        bool ok = false;
        std::string err;
        std::unordered_map<std::string, Tensor> tensors;
    };

    struct OpenFile {
        std::string path;
        int fd = -1;
        ~OpenFile();
    };

    static bool load_shard_into(const std::string& file, ShardState* st);
    std::shared_ptr<OpenFile> acquire_fd(const std::string& file, std::string* why) const;

    std::string dir_;
    int64_t n_layers_ = -1;
    int64_t mamba_wa_ = 0, mamba_xbc_ = 0, mamba_dt_ = 0;
    std::unordered_map<std::string, std::string> where_;   /* immutable after open(): tensor -> shard */
    std::unordered_map<std::string, std::unique_ptr<ShardState>> shards_;   /* immutable keys after open() */

    mutable std::mutex fd_mu_;
    mutable std::deque<std::shared_ptr<OpenFile>> fd_lru_;

    std::mutex stamp_mu_;
    bool stamp_valid_ = false;
    int stamp_state_ = 0;   /* 0 absent, 1 present */
    uint64_t stamp_dev_ = 0;
    uint64_t stamp_ino_ = 0;
    int64_t stamp_mtime_ns_ = 0;
    int64_t stamp_size_ = -1;
    std::shared_ptr<const Json> stamp_json_;

    std::mutex perm_mu_;
    std::string perm_path_;
    uint64_t perm_dev_ = 0;
    uint64_t perm_ino_ = 0;
    int64_t perm_mtime_ns_ = 0;
    int64_t perm_size_ = -1;
    std::shared_ptr<const std::vector<int64_t>> perm_vec_;
};

/* A whole file's bytes, for config.json and the index. */
bool read_file(const std::string& path, std::string* out, std::string* why);

}  // namespace ktq
