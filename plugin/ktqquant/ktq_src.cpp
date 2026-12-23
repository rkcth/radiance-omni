// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 Hero422
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from StillDeadcode/radiance quant/ and Hero422/rad-exl3-mix, modified for KTQ.
/* ktq_src.cpp -- see ktq_src.h. */
#include "ktq_src.h"

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <map>
#include <sys/stat.h>
#include <unistd.h>

namespace ktq {

/* ================================================================== JSON */

const Json* Json::get(const char* key) const {
    if (kind != Obj || !key) return nullptr;
    auto it = obj_idx.find(key);
    if (it != obj_idx.end() && it->second < obj.size()) return &obj[it->second].second;
    for (const auto& kv : obj)
        if (kv.first == key) return &kv.second;
    return nullptr;
}

namespace {

constexpr size_t kMaxOpenFds = 16;

int64_t stat_mtime_ns(const struct stat& st) {
#if defined(__APPLE__)
    return (int64_t)st.st_mtimespec.tv_sec * 1000000000LL + (int64_t)st.st_mtimespec.tv_nsec;
#else
    return (int64_t)st.st_mtim.tv_sec * 1000000000LL + (int64_t)st.st_mtim.tv_nsec;
#endif
}

struct Parser {
    const char* p;
    const char* end;
    std::string* why;

    bool fail(const char* what) {
        if (why) *why = std::string("malformed JSON: ") + what;
        return false;
    }
    void ws() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
    }
    bool lit(const char* s) {
        const size_t n = std::strlen(s);
        if ((size_t)(end - p) < n || std::memcmp(p, s, n) != 0) return false;
        p += n;
        return true;
    }
    static void utf8(uint32_t c, std::string* s) {
        if (c < 0x80) { s->push_back((char)c); return; }
        if (c < 0x800) { s->push_back((char)(0xC0 | (c >> 6))); }
        else if (c < 0x10000) {
            s->push_back((char)(0xE0 | (c >> 12)));
            s->push_back((char)(0x80 | ((c >> 6) & 0x3F)));
        }
        else {
            s->push_back((char)(0xF0 | (c >> 18)));
            s->push_back((char)(0x80 | ((c >> 12) & 0x3F)));
            s->push_back((char)(0x80 | ((c >> 6) & 0x3F)));
        }
        s->push_back((char)(0x80 | (c & 0x3F)));
    }
    bool hex4(uint32_t* v) {
        if (end - p < 4) return false;
        *v = 0;
        for (int i = 0; i < 4; ++i, ++p) {
            const char c = *p;
            const int d = c >= '0' && c <= '9' ? c - '0'
                        : c >= 'a' && c <= 'f' ? c - 'a' + 10
                        : c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1;
            if (d < 0) return false;
            *v = *v * 16 + (uint32_t)d;
        }
        return true;
    }
    bool string(std::string* s) {
        if (p >= end || *p != '"') return fail("expected a string");
        ++p;
        while (p < end && *p != '"') {
            if (*p != '\\') { s->push_back(*p++); continue; }
            if (++p >= end) break;
            const char e = *p++;
            switch (e) {
            case '"': case '\\': case '/': s->push_back(e); break;
            case 'b': s->push_back('\b'); break;
            case 'f': s->push_back('\f'); break;
            case 'n': s->push_back('\n'); break;
            case 'r': s->push_back('\r'); break;
            case 't': s->push_back('\t'); break;
            case 'u': {
                uint32_t c = 0, lo = 0;
                if (!hex4(&c)) return fail("bad \\u escape");
                if (c >= 0xD800 && c < 0xDC00 && end - p >= 6 && p[0] == '\\' && p[1] == 'u') {
                    p += 2;
                    if (!hex4(&lo) || lo < 0xDC00 || lo > 0xDFFF) return fail("bad surrogate pair");
                    c = 0x10000 + ((c - 0xD800) << 10) + (lo - 0xDC00);
                }
                utf8(c, s);
                break;
            }
            default: return fail("bad escape");
            }
        }
        if (p >= end) return fail("unterminated string");
        ++p;
        return true;
    }
    bool value(Json* v, int depth) {
        if (depth > 64) return fail("nested deeper than 64");
        ws();
        if (p >= end) return fail("unexpected end");
        if (*p == '{') {
            ++p;
            v->kind = Json::Obj;
            ws();
            if (p < end && *p == '}') { ++p; return true; }
            for (;;) {
                std::pair<std::string, Json> kv;
                ws();
                if (!string(&kv.first)) return false;
                ws();
                if (p >= end || *p++ != ':') return fail("expected ':'");
                if (!value(&kv.second, depth + 1)) return false;
                const size_t idx = v->obj.size();
                v->obj.push_back(std::move(kv));
                v->obj_idx.emplace(v->obj.back().first, idx);
                ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == '}') { ++p; return true; }
                return fail("expected ',' or '}'");
            }
        }
        if (*p == '[') {
            ++p;
            v->kind = Json::Arr;
            ws();
            if (p < end && *p == ']') { ++p; return true; }
            for (;;) {
                v->arr.emplace_back();
                if (!value(&v->arr.back(), depth + 1)) return false;
                ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == ']') { ++p; return true; }
                return fail("expected ',' or ']'");
            }
        }
        if (*p == '"') { v->kind = Json::Str; return string(&v->str); }
        if (lit("true")) { v->kind = Json::Bool; v->b = true; return true; }
        if (lit("false")) { v->kind = Json::Bool; v->b = false; return true; }
        if (lit("null")) { v->kind = Json::Null; return true; }
        {
            char* stop = nullptr;
            std::string num;
            while (p < end && std::strchr("+-0123456789.eE", *p) && *p) num.push_back(*p++);
            if (num.empty()) return fail("unexpected character");
            v->kind = Json::Num;
            v->num = std::strtod(num.c_str(), &stop);
            if (!stop || *stop) return fail("bad number");
            return true;
        }
    }
};

/* A JSON number holding an integer that fits int64 (the range test keeps the cast defined). */
bool as_int(const Json* j, int64_t* out) {
    if (!j || j->kind != Json::Num || !(j->num >= -9223372036854775808.0 &&
                                         j->num < 9223372036854775808.0) ||
        j->num != (double)(int64_t)j->num)
        return false;
    *out = (int64_t)j->num;
    return true;
}

bool read_fd_all(int fd, const std::string& path, std::string* out, std::string* why) {
    out->clear();
    struct stat st {};
    if (::fstat(fd, &st) == 0 && st.st_size > 0 && st.st_size <= (off_t)(1ull << 30))
        out->reserve((size_t)st.st_size);
    char buf[1 << 16];
    for (;;) {
        const ssize_t r = ::read(fd, buf, sizeof buf);
        if (r < 0 && errno == EINTR) continue;
        if (r < 0) {
            if (why) *why = path + ": " + std::strerror(errno);
            return false;
        }
        if (r == 0) return true;
        out->append(buf, (size_t)r);
    }
}

bool parse_npy_i64_bytes(const std::string& path, const std::string& t, std::vector<int64_t>* v,
                         std::string* why) {
    if (t.size() < 12 || t.compare(0, 6, "\x93NUMPY") != 0) {
        *why = path + ": not a .npy file";
        return false;
    }
    const auto byte = [&t](size_t i) { return (size_t)(unsigned char)t[i]; };
    const size_t maj = byte(6), min = byte(7);
    if ((maj != 1 && maj != 2) || min != 0) {
        *why = path + ": unsupported .npy version";
        return false;
    }
    const bool v1 = maj == 1;
    const size_t hl = v1 ? byte(8) | byte(9) << 8
                         : byte(8) | byte(9) << 8 | byte(10) << 16 | byte(11) << 24;
    const size_t off = (v1 ? 10 : 12) + hl;
    if (off > t.size()) { *why = path + ": a truncated .npy header"; return false; }
    const std::string h = t.substr(0, off);
    const bool i8 = h.find("'<i8'") != std::string::npos;
    const bool i4 = h.find("'<i4'") != std::string::npos;
    auto find_1d_shape = [](const std::string& hdr, uint64_t* out_len) -> bool {
        size_t pos = hdr.find("'shape'");
        if (pos == std::string::npos) pos = hdr.find("\"shape\"");
        if (pos == std::string::npos) return false;
        pos += 7;
        while (pos < hdr.size() && (hdr[pos] == ' ' || hdr[pos] == '\t')) ++pos;
        if (pos >= hdr.size() || hdr[pos] != ':') return false;
        ++pos;
        while (pos < hdr.size() && (hdr[pos] == ' ' || hdr[pos] == '\t')) ++pos;
        if (pos >= hdr.size() || hdr[pos] != '(') return false;
        ++pos;
        while (pos < hdr.size() && (hdr[pos] == ' ' || hdr[pos] == '\t')) ++pos;
        if (pos >= hdr.size() || hdr[pos] < '0' || hdr[pos] > '9') return false;
        uint64_t len = 0;
        while (pos < hdr.size() && hdr[pos] >= '0' && hdr[pos] <= '9') {
            const uint64_t d = (uint64_t)(hdr[pos] - '0');
            if (len > (std::numeric_limits<uint64_t>::max() - d) / 10ull) return false;
            len = len * 10ull + d;
            ++pos;
        }
        while (pos < hdr.size() && (hdr[pos] == ' ' || hdr[pos] == '\t')) ++pos;
        if (pos >= hdr.size() || hdr[pos] != ',') return false;
        ++pos;
        while (pos < hdr.size() && (hdr[pos] == ' ' || hdr[pos] == '\t')) ++pos;
        if (pos >= hdr.size() || hdr[pos] != ')') return false;
        *out_len = len;
        return true;
    };
    uint64_t shape_len = 0;
    if ((!i8 && !i4) || h.find("'fortran_order': False") == std::string::npos ||
        !find_1d_shape(h, &shape_len)) {
        *why = path + ": not a C-order 1D int64 / int32 vector";
        return false;
    }
    const size_t es = i8 ? 8 : 4;
    if ((t.size() - off) % es != 0 || (uint64_t)((t.size() - off) / es) != shape_len) {
        *why = path + ": truncated or mismatched .npy payload";
        return false;
    }
    const size_t n = (t.size() - off) / es;
    v->resize(n);
    for (size_t i = 0; i < n; ++i) {
        int64_t x = 0;
        if (i8) std::memcpy(&x, t.data() + off + i * 8, 8);
        else { int32_t y; std::memcpy(&y, t.data() + off + i * 4, 4); x = y; }
        (*v)[i] = x;
    }
    return true;
}

}  // namespace

bool parse_json(const char* p, const char* end, Json* out, std::string* why) {
    Parser ps{p, end, why};
    if (!ps.value(out, 0)) return false;
    ps.ws();
    return ps.p == end || ps.fail("trailing characters");
}

/* ================================================================== files */

bool read_file(const std::string& path, std::string* out, std::string* why) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        if (why) *why = path + ": " + std::strerror(errno);
        return false;
    }
    out->clear();
    struct stat st {};
    if (::fstat(::fileno(f), &st) == 0 && st.st_size > 0 && st.st_size <= (off_t)(1ull << 30))
        out->reserve((size_t)st.st_size);
    char buf[1 << 16];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) out->append(buf, n);
    const bool ok = !std::ferror(f);
    std::fclose(f);
    if (!ok && why) *why = path + ": read error";
    return ok;
}

static bool exists(const std::string& path) {
    struct stat st {};
    return ::stat(path.c_str(), &st) == 0;
}

Source::OpenFile::~OpenFile() {
    if (fd >= 0) ::close(fd);
}

/* ================================================================== the checkpoint */

Source* Source::open(const std::string& dir, std::string* why) {
    static std::mutex mu;
    static std::map<std::string, std::unique_ptr<Source>> opened;
    const uint16_t one = 1;
    if (*(const uint8_t*)&one != 1) {
        if (why)
            *why = "this host is big-endian; safetensors are little-endian and are read as stored";
        return nullptr;
    }
    std::lock_guard<std::mutex> lk(mu);
    auto it = opened.find(dir);
    if (it != opened.end()) return it->second.get();

    auto s = std::make_unique<Source>();
    s->dir_ = dir;
    std::string text;
    Json cfg;
    if (!read_file(dir + "/config.json", &text, why) ||
        !parse_json(text.data(), text.data() + text.size(), &cfg, why)) {
        if (why) *why = "src=" + dir + ": config.json: " + *why;
        return nullptr;
    }
    const Json* qc = cfg.get("quantization_config");
    const Json* qm = qc ? qc->get("quant_method") : nullptr;
    if (!qm || qm->kind != Json::Str || (qm->str != "exl3" && qm->str != "ktq")) {
        if (why)
            *why = "src=" + dir + " is not an EXL3/KTQ checkpoint: its config.json has "
                   "quantization_config.quant_method " +
                   (qm && qm->kind == Json::Str ? "'" + qm->str + "'" : "absent") + ", not 'exl3' or 'ktq'";
        return nullptr;
    }
    auto nested = [&](const char* key) -> const Json* {
        for (const char* sec : { "text_config", "llm_config" }) {
            const Json* sub = cfg.get(sec);
            if (sub && sub->kind == Json::Obj)
                if (const Json* v = sub->get(key))
                    if (v->kind != Json::Null) return v;
        }
        const Json* v = cfg.get(key);
        return (v && v->kind != Json::Null) ? v : nullptr;
    };
    if (const Json* nhl = nested("num_hidden_layers")) {
        if (!as_int(nhl, &s->n_layers_) || s->n_layers_ < 1) {
            if (why) *why = "src=" + dir + ": config.json has invalid num_hidden_layers";
            return nullptr;
        }
    } else {
        const Json* lbt = nested("layers_block_type");
        if (!lbt || lbt->kind != Json::Arr || lbt->arr.empty()) {
            if (why) *why = "src=" + dir + ": config.json has no num_hidden_layers or layers_block_type";
            return nullptr;
        }
        for (const Json& elem : lbt->arr) {
            if (elem.kind != Json::Str || elem.str.empty()) {
                if (why) *why = "src=" + dir + ": config.json has malformed layers_block_type";
                return nullptr;
            }
        }
        s->n_layers_ = (int64_t)lbt->arr.size();
    }
    int64_t mh = 0, md = 0, ng = 0, ss = 0;
    constexpr int64_t kMaxI64 = std::numeric_limits<int64_t>::max();
    if (as_int(nested("mamba_num_heads"), &mh) && mh > 0 &&
        as_int(nested("mamba_head_dim"), &md) && md > 0 &&
        as_int(nested("n_groups"), &ng) && ng > 0 &&
        as_int(nested("ssm_state_size"), &ss) && ss > 0 &&
        md <= kMaxI64 / 2 && mh <= kMaxI64 / (2 * md) &&
        ss <= kMaxI64 / 2 && ng <= (kMaxI64 - 2 * mh * md) / (2 * ss) &&
        mh <= kMaxI64 - (2 * mh * md + 2 * ng * ss)) {
        s->mamba_wa_ = mh * md;
        s->mamba_xbc_ = s->mamba_wa_ + 2 * ng * ss;
        s->mamba_dt_ = mh;
    }
    const std::string index = dir + "/model.safetensors.index.json";
    if (exists(index)) {
        Json ix;
        if (!read_file(index, &text, why) ||
            !parse_json(text.data(), text.data() + text.size(), &ix, why)) {
            if (why) *why = index + ": " + *why;
            return nullptr;
        }
        const Json* wm = ix.get("weight_map");
        if (!wm || wm->kind != Json::Obj) {
            if (why) *why = index + " has no weight_map";
            return nullptr;
        }
        s->where_.reserve(wm->obj.size());
        for (const auto& kv : wm->obj) {
            if (kv.second.kind != Json::Str || kv.second.str.empty() ||
                kv.second.str == "." || kv.second.str == ".." ||
                kv.second.str.find('/') != std::string::npos) {
                if (why)
                    *why = index + ": weight_map['" + kv.first +
                           "'] is not a file in the directory";
                return nullptr;
            }
            const std::string shard_path = dir + "/" + kv.second.str;
            s->where_[kv.first] = shard_path;
            if (!s->shards_.count(shard_path))
                s->shards_.emplace(shard_path, std::make_unique<ShardState>());
        }
    } else if (exists(dir + "/model.safetensors")) {
        const std::string single = dir + "/model.safetensors";
        auto st = std::make_unique<ShardState>();
        std::call_once(st->once, [&]() { st->ok = load_shard_into(single, st.get()); });
        if (!st->ok) {
            if (why) *why = st->err;
            return nullptr;
        }
        s->where_.reserve(st->tensors.size());
        for (const auto& kv : st->tensors) s->where_[kv.first] = kv.second.file;
        s->shards_.emplace(single, std::move(st));
    } else {
        if (why)
            *why = "src=" + dir + " has neither model.safetensors.index.json nor model.safetensors";
        return nullptr;
    }
    Source* raw = s.get();
    opened[dir] = std::move(s);
    return raw;
}

bool Source::load_shard_into(const std::string& file, ShardState* dst) {
    dst->ok = false;
    dst->err.clear();
    dst->tensors.clear();
    std::unique_ptr<FILE, int (*)(FILE*)> f(std::fopen(file.c_str(), "rb"), &std::fclose);
    uint8_t len8[8];
    if (!f || std::fread(len8, 1, 8, f.get()) != 8) {
        dst->err = file + ": cannot read a safetensors header";
        return false;
    }
    uint64_t n = 0;
    for (int i = 7; i >= 0; --i) n = n << 8 | len8[i];
    struct stat st {};
    if (::fstat(::fileno(f.get()), &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 8 ||
        n > (uint64_t)st.st_size - 8 || n > (1ull << 30)) {
        dst->err = file + ": a safetensors header length of " + std::to_string(n) +
                   " bytes does not fit";
        return false;
    }
    std::string head((size_t)n, '\0');
    const bool got = std::fread(&head[0], 1, (size_t)n, f.get()) == (size_t)n;
    f.reset();
    Json h;
    std::string jerr;
    if (!got || !parse_json(head.data(), head.data() + head.size(), &h, &jerr) ||
        h.kind != Json::Obj) {
        dst->err = file + ": " + (got ? jerr : std::string("short read"));
        return false;
    }
    dst->tensors.reserve(h.obj.size());
    for (const auto& kv : h.obj) {
        if (kv.first == "__metadata__") continue;
        const Json* dt = kv.second.get("dtype");
        const Json* sh = kv.second.get("shape");
        const Json* off = kv.second.get("data_offsets");
        Tensor t;
        int64_t b = 0, e = 0;
        t.file = file;
        if (!dt || dt->kind != Json::Str || !sh || sh->kind != Json::Arr || !off ||
            off->kind != Json::Arr || off->arr.size() != 2 || !as_int(&off->arr[0], &b) ||
            !as_int(&off->arr[1], &e) || b < 0 || e < b) {
            dst->tensors.clear();
            dst->err = file + ": header entry '" + kv.first + "' is malformed";
            return false;
        }
        for (const Json& d : sh->arr) {
            int64_t v = 0;
            if (!as_int(&d, &v) || v < 0) {
                dst->tensors.clear();
                dst->err = file + ": '" + kv.first + "' has a malformed shape";
                return false;
            }
            t.shape.push_back(v);
        }
        t.dtype = dt->str;
        t.begin = 8 + n + (uint64_t)b;
        t.end = 8 + n + (uint64_t)e;
        if (t.end > (uint64_t)st.st_size) {
            dst->tensors.clear();
            dst->err = file + ": '" + kv.first + "' runs past the end of the file";
            return false;
        }
        dst->tensors[kv.first] = std::move(t);
    }
    return true;
}

int Source::find(const std::string& name, Tensor* out, std::string* why) {
    auto w = where_.find(name);
    if (w == where_.end()) return 0;
    auto sit = shards_.find(w->second);
    if (sit == shards_.end()) return 0;
    ShardState* st = sit->second.get();
    std::call_once(st->once, [&]() { st->ok = load_shard_into(w->second, st); });
    if (!st->ok) {
        if (why) *why = st->err;
        return -1;
    }
    auto t = st->tensors.find(name);
    if (t == st->tensors.end()) {
        if (why)
            *why = "the index puts '" + name + "' in " + w->second +
                   ", whose header does not have it";
        return -1;
    }
    *out = t->second;
    return 1;
}

std::shared_ptr<Source::OpenFile> Source::acquire_fd(const std::string& file, std::string* why) const {
    {
        std::lock_guard<std::mutex> lk(fd_mu_);
        for (auto it = fd_lru_.begin(); it != fd_lru_.end(); ++it) {
            if ((*it)->path == file) {
                auto found = *it;
                fd_lru_.erase(it);
                fd_lru_.push_front(found);
                return found;
            }
        }
    }
    auto of = std::make_shared<OpenFile>();
    of->fd = ::open(file.c_str(), O_RDONLY | O_CLOEXEC);
    if (of->fd < 0) {
        if (why) *why = file + ": " + std::strerror(errno);
        return nullptr;
    }
    of->path = file;
    std::vector<std::shared_ptr<OpenFile>> evicted;
    {
        std::lock_guard<std::mutex> lk(fd_mu_);
        for (auto it = fd_lru_.begin(); it != fd_lru_.end(); ++it) {
            if ((*it)->path == file) {
                auto found = *it;
                fd_lru_.erase(it);
                fd_lru_.push_front(found);
                return found;   /* of closes its duplicate fd on scope exit */
            }
        }
        fd_lru_.push_front(of);
        while (fd_lru_.size() > kMaxOpenFds) {
            evicted.push_back(std::move(fd_lru_.back()));
            fd_lru_.pop_back();
        }
    }
    return of;
}

bool Source::read(const Tensor& t, void* dst, std::string* why) const {
    auto of = acquire_fd(t.file, why);
    if (!of) return false;
    uint64_t done = 0;
    int read_err = 0;
    while (done < t.bytes()) {
        const ssize_t r =
            ::pread(of->fd, (char*)dst + done, (size_t)(t.bytes() - done), (off_t)(t.begin + done));
        if (r < 0 && errno == EINTR) continue;
        if (r < 0) { read_err = errno; break; }
        if (r == 0) break;
        done += (uint64_t)r;
    }
    if (done != t.bytes() && why)
        *why = t.file + ": " + (read_err ? std::string(std::strerror(read_err)) : std::string("short read"));
    return done == t.bytes();
}

int Source::read_stamp_cached(std::shared_ptr<const Json>* out_json, std::string* why) {
    const std::string path = dir_ + "/stamp.json";
    std::lock_guard<std::mutex> lk(stamp_mu_);
    struct stat st {};
    if (::stat(path.c_str(), &st) != 0) {
        if (errno == ENOENT) {
            stamp_valid_ = true;
            stamp_state_ = 0;
            stamp_dev_ = 0;
            stamp_ino_ = 0;
            stamp_mtime_ns_ = 0;
            stamp_size_ = -1;
            stamp_json_.reset();
            out_json->reset();
            return 0;
        }
        if (why) *why = path + ": " + std::strerror(errno);
        return -1;
    }
    const uint64_t dev = (uint64_t)st.st_dev;
    const uint64_t ino = (uint64_t)st.st_ino;
    const int64_t mtime = stat_mtime_ns(st);
    const int64_t sz = (int64_t)st.st_size;
    if (stamp_valid_ && stamp_state_ == 1 && stamp_dev_ == dev && stamp_ino_ == ino &&
        stamp_mtime_ns_ == mtime && stamp_size_ == sz) {
        *out_json = stamp_json_;
        return 1;
    }
    OpenFile of;
    of.fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (of.fd < 0) {
        if (errno == ENOENT) {
            stamp_valid_ = true;
            stamp_state_ = 0;
            stamp_dev_ = 0;
            stamp_ino_ = 0;
            stamp_mtime_ns_ = 0;
            stamp_size_ = -1;
            stamp_json_.reset();
            out_json->reset();
            return 0;
        }
        if (why) *why = path + ": " + std::strerror(errno);
        return -1;
    }
    struct stat fst {};
    if (::fstat(of.fd, &fst) != 0) {
        if (why) *why = path + ": " + std::strerror(errno);
        return -1;
    }
    std::string text;
    auto parsed = std::make_shared<Json>();
    std::string err;
    if (!read_fd_all(of.fd, path, &text, &err) ||
        !parse_json(text.data(), text.data() + text.size(), parsed.get(), &err)) {
        if (why) *why = err.find(path) == 0 ? err : path + ": " + err;
        return -1;
    }
    stamp_valid_ = true;
    stamp_state_ = 1;
    stamp_dev_ = (uint64_t)fst.st_dev;
    stamp_ino_ = (uint64_t)fst.st_ino;
    stamp_mtime_ns_ = stat_mtime_ns(fst);
    stamp_size_ = (int64_t)fst.st_size;
    stamp_json_ = parsed;
    *out_json = parsed;
    return 1;
}

bool Source::read_npy_i64_cached(const std::string& path,
                                 std::shared_ptr<const std::vector<int64_t>>* out,
                                 std::string* why) {
    std::lock_guard<std::mutex> lk(perm_mu_);
    struct stat st {};
    if (::stat(path.c_str(), &st) != 0) {
        if (why) *why = path + ": " + std::strerror(errno);
        return false;
    }
    const uint64_t dev = (uint64_t)st.st_dev;
    const uint64_t ino = (uint64_t)st.st_ino;
    const int64_t mtime = stat_mtime_ns(st);
    const int64_t sz = (int64_t)st.st_size;
    if (perm_vec_ && perm_path_ == path && perm_dev_ == dev && perm_ino_ == ino &&
        perm_mtime_ns_ == mtime && perm_size_ == sz) {
        *out = perm_vec_;
        return true;
    }
    OpenFile of;
    of.fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (of.fd < 0) {
        if (why) *why = path + ": " + std::strerror(errno);
        return false;
    }
    struct stat fst {};
    if (::fstat(of.fd, &fst) != 0) {
        if (why) *why = path + ": " + std::strerror(errno);
        return false;
    }
    std::string bytes;
    if (!read_fd_all(of.fd, path, &bytes, why)) return false;
    auto vec = std::make_shared<std::vector<int64_t>>();
    if (!parse_npy_i64_bytes(path, bytes, vec.get(), why)) return false;
    perm_path_ = path;
    perm_dev_ = (uint64_t)fst.st_dev;
    perm_ino_ = (uint64_t)fst.st_ino;
    perm_mtime_ns_ = stat_mtime_ns(fst);
    perm_size_ = (int64_t)fst.st_size;
    perm_vec_ = vec;
    *out = vec;
    return true;
}

}  // namespace ktq
