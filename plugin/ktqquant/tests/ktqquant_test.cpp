// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Hero422
// SPDX-FileCopyrightText: Copyright 2026 keptn42
/* ktqquant_test.cpp -- the `ktqi` quantiser (KTQ's imports) through its plugin ABI, the way rad-convert drives
 * it: dlopen the built .so, take rad_quant_at(0), call encoding / row_block / quantize / decode. The fixture is built
 * here, in C++ (no python): an ourq-style level (fractional trellises in exllamav3's layout, stamp.json) for the mad
 * codebook, the mad and hash stamp forms, and the rows=r16 head. */
#include "rad_quant.h"
#include "ktq_decode.h"
#include "ktq_hpack.h"
#include "ktqi_encoding.h"

#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

int FAILS = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        ++FAILS;
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
}

std::string DIR;   /* the fixture directory */

std::string make_temp_dir() {
    const char* tmp = std::getenv("TMPDIR");
    std::string tmpl = (tmp && *tmp) ? std::string(tmp) : "/tmp";
    if (!tmpl.empty() && tmpl.back() != '/') tmpl += '/';
    tmpl += "ktqquant_test_XXXXXX";
    std::vector<char> buf(tmpl.begin(), tmpl.end());
    buf.push_back('\0');
    char* p = ::mkdtemp(buf.data());
    if (!p) { std::fprintf(stderr, "mkdtemp\n"); exit(2); }
    return std::string(p);
}


void put(const std::string& rel, const void* p, size_t n) {
    FILE* f = std::fopen((DIR + "/" + rel).c_str(), "wb");
    if (!f) { std::fprintf(stderr, "cannot write %s\n", rel.c_str()); exit(2); }
    std::fwrite(p, 1, n, f);
    std::fclose(f);
}

void put_str(const std::string& rel, const std::string& s) { put(rel, s.data(), s.size()); }

/* One fixture tensor into the safetensors: its header entry (collected) and its bytes. */
struct ST {
    std::string header;   /* the JSON member */
    std::vector<char> data;
};

std::vector<ST> st_all;
uint64_t st_off = 0;   /* the file's data_offsets are relative to the end of the header */

void st_tensor(const std::string& name, const std::string& dtype, const std::vector<int64_t>& shape,
              const std::vector<char>& bytes) {
    ST t;
    std::string sh;
    for (size_t i = 0; i < shape.size(); ++i)
        sh += (i ? "," : "") + std::to_string(shape[i]);
    t.header = "\"" + name + "\": {\"dtype\": \"" + dtype + "\", \"shape\": [" + sh +
              + "], \"data_offsets\": [" + std::to_string(st_off) + ", " +
              std::to_string(st_off + bytes.size()) + "]}";
    t.data = bytes;
    st_all.push_back(t);
    st_off += bytes.size();
}

template <typename T>
void st_num(const std::string& name, const std::string& dtype, const std::vector<int64_t>& shape,
           const std::vector<T>& v) {
    std::vector<char> b(v.size() * sizeof(T));
    std::memcpy(b.data(), v.data(), b.size());
    st_tensor(name, dtype, shape, b);
}

/* The options, with the string pointers fixed up. */
struct Opts {
    std::vector<RadParam> p;
    std::vector<std::string> keep;
    Opts& s(const char* k, const std::string& v) {
        keep.push_back(v);
        RadParam r{}; r.key = k; r.kind = RAD_P_STR; r.sval = nullptr;
        p.push_back(r);
        return *this;
    }
    Opts& i(const char* k, long long v) {
        RadParam r{}; r.key = k; r.kind = RAD_P_INT; r.ival = v;
        p.push_back(r);
        return *this;
    }
    Opts& f(const char* k, double v) {
        RadParam r{}; r.key = k; r.kind = RAD_P_F64; r.dval = v;
        p.push_back(r);
        return *this;
    }
    const RadParam* data() {
        size_t j = 0;
        for (auto& r : p)
            if (r.kind == RAD_P_STR) r.sval = keep[j++].c_str();
        return p.data();
    }
    int n() const { return (int)p.size(); }
};

Opts base(const std::string& src) { return Opts().s("src", src); }

RadQuantWeight weight(const char* name, int64_t rows, int64_t cols) {
    RadQuantWeight w{};
    w.name = (char*)name;
    w.rows = rows;
    w.cols = cols;
    w.rank = 2;
    return w;
}

/* ------------------------------------------------------------------ ktqi (any rate, mad) */

const RadQuantizerInfo* QI = nullptr;
std::string DIRI;   /* an ourq-style level: fractional trellises, stamp.json codebook mad */

/* the level's stamp.json, its last run's codebook set (a level named for another codebook, for the stamp check) */
void stamp_codebook(const std::string& dir, const char* cb) {
    const std::string save = DIR;
    DIR = dir;
    put_str("stamp.json", std::string("[{\"stamp\": \"x\", \"args\": {\"codebook\": \"other\"}}, "
                                    "{\"stamp\": \"y\", \"args\": {\"codebook\": \"") + cb + "\"}}]");
    DIR = save;
}

/* A projection at rate m / 16: pseudo-random record words (any bit ring is a valid trellis) */
std::vector<char> proj_i(const std::string& base, int k, int n, int m, uint32_t seed,
                           uint16_t suh_bias = 0) {
    std::vector<char> tr((size_t)(k / 16) * (n / 16) * m * 2);
    uint32_t x = seed;
    for (size_t i = 0; i + 4 <= tr.size(); i += 4) { x = x * 1664525u + 1013904223u; std::memcpy(tr.data() + i, &x, 4); }
    st_tensor(base + ".trellis", "I16", {k / 16, n / 16, m}, tr);
    std::vector<int16_t> suh(k), svh(n);
    for (int i = 0; i < k; ++i) suh[i] = (int16_t)(0x3C00 + suh_bias + (i % 64));   /* ~1.0 */
    for (int i = 0; i < n; ++i) svh[i] = (int16_t)(0x3C00 - (i % 32));
    st_num(base + ".suh", "F16", {k}, suh);
    st_num(base + ".svh", "F16", {n}, svh);
    return tr;
}

std::vector<char> TR_DOWN, TR_GATE, TR_UP, TR_AB;

void build_fixture_i() {
    st_all.clear(); st_off = 0;
    DIRI = make_temp_dir();
    std::string save = DIR; DIR = DIRI;
    put_str("config.json", "{ \"quantization_config\": { \"quant_method\": \"ktq\" }, \"text_config\": { \"num_hidden_layers\": 2 } }");
    put_str("stamp.json", "[{\"stamp\": \"x\", \"args\": {\"codebook\": \"other\"}}, {\"stamp\": \"y\", \"args\": {\"codebook\": \"mad\"}}]");
    TR_DOWN = proj_i("model.language_model.layers.0.mlp.down_proj", 256, 128, 40, 1);     /* K2.5 */
    TR_GATE = proj_i("model.language_model.layers.0.mlp.gate_proj", 128, 256, 36, 2);     /* K2.25 */
    TR_UP   = proj_i("model.language_model.layers.0.mlp.up_proj",   128, 256, 36, 3);
    proj_i("model.language_model.layers.0.self_attn.q_proj", 128, 128, 2, 4);           /* K0.125 */
    proj_i("model.language_model.layers.0.self_attn.k_proj", 128, 128, 128, 5);           /* K8 */
    proj_i("model.language_model.layers.0.self_attn.v_proj", 128, 128, 37, 6);           /* odd: no rate */
    proj_i("model.language_model.layers.0.linear_attn.in_proj_z", 128, 128, 40, 7);               /* no marker file */
    proj_i("model.language_model.layers.1.mlp.gate_proj", 128, 256, 36, 8);               /* parts disagree */
    proj_i("model.language_model.layers.1.mlp.up_proj",   128, 256, 40, 9);
    TR_AB = proj_i("model.language_model.layers.1.linear_attn.in_proj_ab", 256, 128, 64, 10);   /* a | b, K4 */
    std::string h = "{\"__metadata__\": {\"format\": \"pt\"}";
    for (auto& t : st_all) h += "," + t.header;
    h += "}";
    std::string body(8, (char)0);
    for (int i = 0; i < 8; ++i) body[i] = (char)((uint64_t)h.size() >> (8 * i));
    body += h;
    for (auto& t : st_all) body.append(t.data.data(), t.data.size());
    put("model.safetensors", body.data(), body.size());
    DIR = save;
}

int enc_i(const std::string& name, int64_t rows, int64_t cols, Opts& o, RadEncoding* e) {
    RadQuantWeight w = weight(name.c_str(), rows, cols);
    return QI->encoding(o.data(), o.n(), &w, e);
}

/* quantize into planes sized from the encoding; plane[i] the bytes */
int quant_i(const RadEncoding& e, const std::string& name, int64_t rows, int64_t cols, Opts& o,
            std::vector<std::vector<char>>* plane) {
    plane->assign(e.n_planes, {});
    std::vector<void*> ptr(e.n_planes);
    for (int i = 0; i < e.n_planes; ++i) {
        (*plane)[i].assign((size_t)rad_enc_plane_bytes(&e.plane[i], rows, cols), 0);
        ptr[i] = (*plane)[i].data();
    }
    RadQuantWeight w = weight(name.c_str(), rows, cols);
    return QI->quantize(o.data(), o.n(), &w, nullptr, 0, rows, ptr.data());
}

/* W_hat straight from an exllamav3 trellis [k/16][n/16][m] (tile order as stored), radiance's [n][k] view */
std::vector<float> what_from_source(const std::vector<char>& tr, int k, int n, int m, int cb) {
    std::vector<float> w((size_t)n * k);
    const int kt = k / 16, nt = n / 16;
    uint16_t val[256];
    for (int tk = 0; tk < kt; ++tk)
        for (int tn = 0; tn < nt; ++tn) {
            std::vector<uint32_t> words(m / 2);
            std::memcpy(words.data(), tr.data() + ((size_t)tk * nt + tn) * m * 2, (size_t)m * 2);
            ktqi_decode_tile(words.data(), m, cb, val, nullptr);
            for (int p = 0; p < 256; ++p) {
                int r, c;
                ktq_pos_to_tile(p, &r, &c);
                w[(size_t)(tn * 16 + c) * k + tk * 16 + r] = ktq_half_to_float(val[p]);
            }
        }
    return w;
}

void test_ktqi() {
    build_fixture_i();
    Opts o = base(DIRI);
    o.s("codebook", "mad");
    RadEncoding e;
    int m = 0, cb = 0, stk = 0;
    int64_t r = 0, c = 0;
    char ts[64];

    /* encodings */
    check(enc_i("blk.0.ffn_down.weight", 128, 256, o, &e) == RAD_OK, "ktqi: down encodes");
    check(ktqi_encoding_read(&e, &m, &cb, &stk, &r, &c) == RAD_OK && m == 40 && cb == KTQI_CB_MAD && !stk &&
          r == 128 && c == 256, "ktqi: down is K2.5 mad [128, 256]");
    check(!std::strcmp(e.transform, "mad/h128/k2.5"), "ktqi: transform spelling");
    check(rad_enc_valid(&e) == 1, "ktqi: the encoding is valid for the core");
    std::snprintf(ts, sizeof ts, "%lld", (long long)e.plane[KTQI_PLANE_RECORD].extent[1]);
    check(e.plane[KTQI_PLANE_RECORD].extent[0] == 8 && e.plane[KTQI_PLANE_RECORD].extent[1] == 16 * 20,
          "ktqi: record table [rows/16, (cols/16) m/2]");
    check(enc_i("blk.0.ffn_gate_up.weight", 512, 128, o, &e) == RAD_OK &&
          ktqi_encoding_read(&e, &m, &cb, &stk, &r, &c) == RAD_OK && m == 36 && stk == 1, "ktqi: gate_up stacked K2.25");
    check(enc_i("blk.0.attn_qg.weight", 128, 128, o, &e) == RAD_OK &&
          ktqi_encoding_read(&e, &m, nullptr, nullptr, nullptr, nullptr) == RAD_OK && m == 2 &&
          !std::strcmp(e.transform, "mad/h128/k0.125"), "ktqi: sub-1 K0.125");
    check(enc_i("blk.0.attn_k.weight", 128, 128, o, &e) == RAD_OK &&
          ktqi_encoding_read(&e, &m, nullptr, nullptr, nullptr, nullptr) == RAD_OK && m == 128, "ktqi: integer K8");

    /* refusals */
    check(enc_i("blk.0.attn_v.weight", 128, 128, o, &e) == RAD_E_FORMAT, "ktqi: an odd 16 K (37) is E_FORMAT");
    check(enc_i("blk.0.ssm_z.weight", 128, 128, o, &e) == RAD_OK, "ktqi: a trellis without the old marker file encodes (the marker is not read)");
    check(enc_i("blk.1.ffn_gate_up.weight", 512, 128, o, &e) == RAD_E_DTYPE, "ktqi: stacked parts at two rates");
    Opts nocb = base(DIRI);
    check(enc_i("blk.0.ffn_down.weight", 128, 256, nocb, &e) == RAD_E_INVAL, "ktqi: codebook= is required");
    Opts plain = base(DIRI);
    plain.s("codebook", "mad");
    stamp_codebook(DIRI, "other");   /* a level that named another codebook refuses mad */
    check(enc_i("blk.0.ffn_down.weight", 128, 256, plain, &e) == RAD_E_DTYPE, "ktqi: codebook=mad against a stamp that names another codebook is E_DTYPE");
    stamp_codebook(DIRI, "mad");
    check(enc_i("blk.0.ffn_down.weight", 128, 256, plain, &e) == RAD_OK, "ktqi: codebook=mad against the mad stamp");
    Opts r25 = base(DIRI), r225 = base(DIRI), rbad = base(DIRI);
    r25.s("codebook", "mad").s("rate", "2.5");
    r225.s("codebook", "mad").s("rate", "2.25");
    rbad.s("codebook", "mad").s("rate", "2.50");
    check(enc_i("blk.0.ffn_down.weight", 128, 256, r25, &e) == RAD_OK, "ktqi: rate=2.5 on the K2.5 tensor");
    check(enc_i("blk.0.ffn_down.weight", 128, 256, r225, &e) == RAD_E_DTYPE, "ktqi: rate=2.25 on K2.5 is E_DTYPE");
    check(enc_i("blk.0.ffn_down.weight", 128, 256, rbad, &e) == RAD_E_INVAL, "ktqi: rate=2.50 (not canonical) is E_INVAL");
    Opts xc = base(DIRI);
    xc.s("codebook", "other");
    check(enc_i("blk.0.ffn_down.weight", 128, 256, xc, &e) == RAD_E_INVAL, "ktqi: a codebook other than mad is E_INVAL (the option names no codebook)");
    check(enc_i("blk.0.ffn_down.weight", 100, 256, o, &e) == RAD_E_SHAPE, "ktqi: rows not in 128s");

    /* the import: down, record rows in k order, scales copied; the decode against the source's tiles */
    {
        check(enc_i("blk.0.ffn_down.weight", 128, 256, o, &e) == RAD_OK, "ktqi: down encodes (2)");
        std::vector<std::vector<char>> pl;
        check(quant_i(e, "blk.0.ffn_down.weight", 128, 256, o, &pl) == RAD_OK, "ktqi: down imports");
        /* a weight the source does not hold: the trellis lookup's own class passes through (E_NOTFOUND, not the
         * old catch-all E_FORMAT) */
        std::vector<std::vector<char>> pl_missing;
        check(quant_i(e, "blk.7.ffn_down.weight", 128, 256, o, &pl_missing) == RAD_E_NOTFOUND,
              "ktqi: a weight without a trellis in the source answers E_NOTFOUND, not E_FORMAT");
        bool zero = true;
        for (char b : pl[KTQI_PLANE_CODES]) zero = zero && !b;
        check(zero, "ktqi: the codes plane is zero");
        const auto ref = what_from_source(TR_DOWN, 256, 128, 40, KTQI_CB_MAD);
        KtqiView v{};
        v.rows = 128; v.cols = 256; v.m = 40; v.cb = KTQI_CB_MAD;
        v.record = reinterpret_cast<const uint32_t*>(pl[KTQI_PLANE_RECORD].data());
        std::vector<float> got((size_t)128 * 256);
        check(ktqi_decode_what_rows(&v, 0, 128, got.data()) == 0 && got == ref,
              "ktqi: W_hat from the record = W_hat from the source's tiles");
        uint16_t s0 = 0, v0 = 0;
        std::memcpy(&s0, pl[KTQI_PLANE_SUH].data() + 2 * 5, 2);
        std::memcpy(&v0, pl[KTQI_PLANE_SVH].data() + 2 * 7, 2);
        check(s0 == 0x3C05 && v0 == 0x3C00 - 7, "ktqi: suh / svh are the source's");
        std::vector<const void*> cp;
        for (auto& p : pl) cp.push_back(p.data());
        RadQuantWeight w = weight("blk.0.ffn_down.weight", 128, 256);
        std::vector<float> full((size_t)128 * 256), want((size_t)128 * 256);
        v.suh = reinterpret_cast<const uint16_t*>(pl[KTQI_PLANE_SUH].data());
        v.svh = reinterpret_cast<const uint16_t*>(pl[KTQI_PLANE_SVH].data());
        check(QI->decode(&e, &w, cp.data(), 0, 128, full.data()) == RAD_OK, "ktqi: the decode hook decodes");
        check(ktqi_decode_rows(&v, 0, 128, want.data()) == 0 && full == want, "ktqi: decode hook = the oracle");
        RadEncoding ex;
        rad_enc_clear(&ex);
        rad_enc_copy_str(ex.scheme, "ktq");
        check(QI->decode(&ex, &w, cp.data(), 0, 128, full.data()) == RAD_E_UNSUPPORTED,
              "ktqi: the decode hook declines an ktq encoding");
    }
    /* stacked: gate rows, then up rows; suh / suh.1 */
    {
        check(enc_i("blk.0.ffn_gate_up.weight", 512, 128, o, &e) == RAD_OK, "ktqi: gate_up encodes (2)");
        std::vector<std::vector<char>> pl;
        check(quant_i(e, "blk.0.ffn_gate_up.weight", 512, 128, o, &pl) == RAD_OK, "ktqi: gate_up imports");
        const auto g = what_from_source(TR_GATE, 128, 256, 36, KTQI_CB_MAD);
        const auto u = what_from_source(TR_UP, 128, 256, 36, KTQI_CB_MAD);
        KtqiView v{};
        v.rows = 512; v.cols = 128; v.m = 36; v.cb = KTQI_CB_MAD;
        v.record = reinterpret_cast<const uint32_t*>(pl[KTQI_PLANE_RECORD].data());
        std::vector<float> got((size_t)512 * 128);
        check(ktqi_decode_what_rows(&v, 0, 512, got.data()) == 0, "ktqi: gate_up W_hat decodes");
        check(std::vector<float>(got.begin(), got.begin() + 256 * 128) == g &&
              std::vector<float>(got.begin() + 256 * 128, got.end()) == u, "ktqi: gate rows then up rows");
        check(pl.size() == 5 && pl[KTQI_PLANE_SUH1].size() == 256, "ktqi: suh.1 present");
    }
    /* the GDN's fused a | b : ssm_ab imports the quantizer's in_proj_ab key, one trellis */
    {
        check(enc_i("blk.1.ssm_ab.weight", 128, 256, o, &e) == RAD_OK &&
              ktqi_encoding_read(&e, &m, &cb, &stk, &r, &c) == RAD_OK && m == 64 && cb == KTQI_CB_MAD && !stk &&
              r == 128 && c == 256, "ktqi: ssm_ab is K4 mad [128, 256] from in_proj_ab");
        std::vector<std::vector<char>> pl;
        check(quant_i(e, "blk.1.ssm_ab.weight", 128, 256, o, &pl) == RAD_OK, "ktqi: ssm_ab imports");
        KtqiView v{};
        v.rows = 128; v.cols = 256; v.m = 64; v.cb = KTQI_CB_MAD;
        v.record = reinterpret_cast<const uint32_t*>(pl[KTQI_PLANE_RECORD].data());
        std::vector<float> got((size_t)128 * 256);
        check(ktqi_decode_what_rows(&v, 0, 128, got.data()) == 0 &&
              got == what_from_source(TR_AB, 256, 128, 64, KTQI_CB_MAD), "ktqi: ssm_ab W_hat = the source's tiles");
        check(enc_i("blk.0.ssm_ab.weight", 128, 256, o, &e) != RAD_OK, "ktqi: a layer without in_proj_ab is refused");
    }
}

/* ------------------------------------------------------------------ the level builder (mad's and the i4 stamp's sources) */

std::vector<char> TR4_DOWN, TR4_GATE, TR4_UP, TR4_O;

/* a one-file level in `dir` with the given stamp.json; fills the trellises it is asked for */
void build_level_i4(std::string* dir, const char* stamp, bool full) {
    st_all.clear(); st_off = 0;
    *dir = make_temp_dir();
    std::string save = DIR; DIR = *dir;
    put_str("config.json", "{ \"quantization_config\": { \"quant_method\": \"ktq\" }, \"text_config\": { \"num_hidden_layers\": 1 } }");
    put_str("stamp.json", stamp);
    TR4_DOWN = proj_i("model.language_model.layers.0.mlp.down_proj", 256, 128, 32, 11);    /* K2 */
    if (full) {
        TR4_GATE = proj_i("model.language_model.layers.0.mlp.gate_proj", 128, 256, 48, 12);  /* K3 */
        TR4_UP   = proj_i("model.language_model.layers.0.mlp.up_proj",   128, 256, 48, 13);
        TR4_O    = proj_i("model.language_model.layers.0.self_attn.o_proj", 128, 128, 8, 14);  /* K0.5 */
    }
    std::string h = "{\"__metadata__\": {\"format\": \"pt\"}";
    for (auto& t : st_all) h += "," + t.header;
    h += "}";
    std::string body(8, (char)0);
    for (int i = 0; i < 8; ++i) body[i] = (char)((uint64_t)h.size() >> (8 * i));
    body += h;
    for (auto& t : st_all) body.append(t.data.data(), t.data.size());
    put("model.safetensors", body.data(), body.size());
    DIR = save;
}

/* ------------------------------------------------------------------ ktqi, codebook mad  */

#define KTQI_A8_WS_TEST 0.027069091796875f   /* 4 K_INV (fp16 0x1EEE), exact */
std::string DIRM[6];   /* mad / hash levels, one a stamp form (good and bad constants) */

void test_ktqi_mad() {
    static const char* const stamps[6] = {
        "[{\"stamp\": \"r\", \"args\": {\"codebook\": \"mad\", \"mad\": {\"a\": \"0xd0474b\", \"b\": \"0x2545f491\"}}}]",   /* rxq */
        "[{\"stamp\": \"o\", \"args\": {\"codebook\": \"mad\", \"mad_a\": 13649739, \"mad_b\": 625341585}}]",          /* ourq */
        "[{\"stamp\": \"h\", \"args\": {\"codebook\": \"hash\", \"hash\": \"d0474b-2545f491\"}}]",
        "[{\"stamp\": \"x\", \"args\": {\"codebook\": \"mad\", \"mad\": {\"a\": \"0xb5297b\", \"b\": \"0x2545f491\"}}}]",   /* other a */
        "[{\"stamp\": \"y\", \"args\": {\"codebook\": \"mad\", \"mad_a\": 13649739, \"mad_b\": 1}}]",                  /* other b */
        "[{\"stamp\": \"z\", \"args\": {\"codebook\": \"hash\", \"hash\": \"d0474b-2545f491-m1bdfe861\"}}]",            /* a map */
    };
    for (int i = 0; i < 6; ++i) build_level_i4(&DIRM[i], stamps[i], i == 0);
    RadEncoding e;
    int m = 0, cb = 0;
    for (int i = 0; i < 6; ++i) {
        Opts o = base(DIRM[i]);
        o.s("codebook", "mad");
        const int rc = enc_i("blk.0.ffn_down.weight", 128, 256, o, &e);
        char msg[96];
        std::snprintf(msg, sizeof msg, "ktqi mad: stamp form %d %s", i, i < 3 ? "accepted" : "refused (another code)");
        check(i < 3 ? rc == RAD_OK && ktqi_encoding_read(&e, &m, &cb, nullptr, nullptr, nullptr) == RAD_OK &&
                          cb == KTQI_CB_MAD && m == 32 && !std::strcmp(e.transform, "mad/h128/k2")
                    : rc == RAD_E_DTYPE, msg);
        Opts o8 = base(DIRM[i]);
        o8.s("codebook", "other");
        std::snprintf(msg, sizeof msg, "ktqi mad: stamp form %d refuses a codebook other than mad (E_INVAL)", i);
        check(enc_i("blk.0.ffn_down.weight", 128, 256, o8, &e) == RAD_E_INVAL, msg);
    }
    /* the import: W_hat = the source's tiles read in mad, every value on the int8 grid; decode hook = the oracle */
    Opts o = base(DIRM[0]);
    o.s("codebook", "mad");
    check(enc_i("blk.0.ffn_gate_up.weight", 512, 128, o, &e) == RAD_OK && !std::strcmp(e.transform, "mad/h128/k3"),
          "ktqi mad: gate_up stacked K3 (mad/h128/k3)");
    check(enc_i("blk.0.ffn_down.weight", 128, 256, o, &e) == RAD_OK, "ktqi mad: down encodes (2)");
    std::vector<std::vector<char>> pl;
    check(quant_i(e, "blk.0.ffn_down.weight", 128, 256, o, &pl) == RAD_OK, "ktqi mad: down imports");
    const auto ref = what_from_source(TR4_DOWN, 256, 128, 32, KTQI_CB_MAD);
    KtqiView v{};
    v.rows = 128; v.cols = 256; v.m = 32; v.cb = KTQI_CB_MAD;
    v.record = reinterpret_cast<const uint32_t*>(pl[KTQI_PLANE_RECORD].data());
    std::vector<float> got((size_t)128 * 256);
    bool grid = true;
    check(ktqi_decode_what_rows(&v, 0, 128, got.data()) == 0 && got == ref, "ktqi mad: W_hat from the record = the source's tiles");
    for (float x : got) {   /* x = fp16(q 4 K_INV) for an integer q, |q| <= 126 */
        const float q = std::nearbyint(x / KTQI_A8_WS_TEST);
        grid = grid && std::fabs(q) <= 126.0f && (float)(_Float16)(q * KTQI_A8_WS_TEST) == x;
    }
    check(grid, "ktqi mad: every W_hat value is fp16(q 4 K_INV), |q| <= 126");
    std::vector<const void*> cp;
    for (auto& p : pl) cp.push_back(p.data());
    RadQuantWeight w = weight("blk.0.ffn_down.weight", 128, 256);
    std::vector<float> full((size_t)128 * 256), want((size_t)128 * 256);
    v.suh = reinterpret_cast<const uint16_t*>(pl[KTQI_PLANE_SUH].data());
    v.svh = reinterpret_cast<const uint16_t*>(pl[KTQI_PLANE_SVH].data());
    check(QI->decode(&e, &w, cp.data(), 0, 128, full.data()) == RAD_OK, "ktqi mad: the decode hook decodes");
    check(ktqi_decode_rows(&v, 0, 128, want.data()) == 0 && full == want, "ktqi mad: decode hook = the oracle");
}

/* ------------------------------------------------------------------ ktqi, the MoE level (per expert, exllamav3's output layout) */

std::string DIRMOE, DIRMOE_G4;
std::vector<char> TRM_GU[2][4][2], TRM_DN[2][4];   /* [layer][expert] gate | up / down trellises */
std::vector<char> TRM_MTP_GU[2], TRM_MTP_DN;        /* the MTP twin expert's gate | up / down */
std::vector<char> TRM_MTP_MLP[3];                   /* the head's dense gate | up | down */
std::vector<char> TRM_MTP_FC, TRM_MTP_QG;           /* the head's fused fc, and its attention */

/* A routed level in exllamav3's OUTPUT layout (gate and up separate per expert, never
 * stacked, architecture/qwen3_5.py:402-404 at v1.6.3 a3bfbfd): 2 layers, 4 experts, one integer rate K4
 * (the first Ornith level is one integer rate), D 256, F 128. Beside the routed experts the level carries
 * the classes the rule does not import: the shared expert's projections (dense mlp twins the rule's dense
 * arm could read -- but no recipe weight maps there, so they are skipped), the MTP twin's experts (the
 * refusal must be by name, not by absence) and one visual tower tensor (no mapped name, skipped). */
void build_level_moe(std::string* dir, bool gemma4 = false) {
    st_all.clear(); st_off = 0;
    *dir = make_temp_dir();
    std::string save = DIR; DIR = *dir;
    put_str("config.json", "{ \"quantization_config\": { \"quant_method\": \"ktq\" }, \"text_config\": { \"num_hidden_layers\": 2 } }");
    put_str("stamp.json", "[{\"stamp\": \"x\", \"args\": {\"codebook\": \"mad\"}}]");
    auto key = [gemma4](int l, int e, const char* proj) {   /* Gemma 4 26B-A4B: no mlp. */
        return "model.language_model.layers." + std::to_string(l) + (gemma4 ? ".experts." : ".mlp.experts.") +
               std::to_string(e) + "." + proj;
    };
    uint32_t seed = 100;
    for (int l = 0; l < 2; ++l)
        for (int e = 0; e < 4; ++e) {
            TRM_GU[l][e][0] = proj_i(key(l, e, "gate_proj"), 256, 128, 64, seed++);
            TRM_GU[l][e][1] = proj_i(key(l, e, "up_proj"),   256, 128, 64, seed++);
            TRM_DN[l][e]    = proj_i(key(l, e, "down_proj"),  128, 256, 64, seed++);
        }
    /* the shared expert and the router: plain projections exist in a real level; no recipe weight maps here */
    proj_i("model.language_model.layers.0.mlp.shared_expert.gate_proj", 256, 128, 64, seed++);
    proj_i("model.language_model.layers.0.mlp.shared_expert.up_proj",   256, 128, 64, seed++);
    proj_i("model.language_model.layers.0.mlp.shared_expert.down_proj",  128, 256, 64, seed++);
    /* the MTP twin's experts, present in the level */
    TRM_MTP_GU[0] = proj_i("mtp.layers.0.mlp.experts.0.gate_proj", 256, 128, 64, seed++);
    TRM_MTP_GU[1] = proj_i("mtp.layers.0.mlp.experts.0.up_proj",   256, 128, 64, seed++);
    TRM_MTP_DN    = proj_i("mtp.layers.0.mlp.experts.0.down_proj", 128, 256, 64, seed++);
    /* the MTP head's dense feed-forward, under the head's scope (the mtp.mlp_* names) */
    TRM_MTP_MLP[0] = proj_i("mtp.layers.0.mlp.gate_proj", 256, 128, 64, seed++);
    TRM_MTP_MLP[1] = proj_i("mtp.layers.0.mlp.up_proj",   256, 128, 64, seed++);
    TRM_MTP_MLP[2] = proj_i("mtp.layers.0.mlp.down_proj", 128, 256, 64, seed++);
    /* the head's own attention projection and its fused fc (the virtual layer and the mtp.fc name) */
    TRM_MTP_QG = proj_i("mtp.layers.0.self_attn.q_proj", 128, 128, 64, seed++);
    TRM_MTP_FC = proj_i("mtp.fc",                        128, 128, 64, seed++);
    /* the visual tower's tensor, present in the level */
    proj_i("model.visual.blocks.0.mlp.up_proj", 256, 128, 64, seed);
    std::string h = "{\"__metadata__\": {\"format\": \"pt\"}";
    for (auto& t : st_all) h += "," + t.header;
    h += "}";
    std::string body(8, (char)0);
    for (int i = 0; i < 8; ++i) body[i] = (char)((uint64_t)h.size() >> (8 * i));
    body += h;
    for (auto& t : st_all) body.append(t.data.data(), t.data.size());
    put("model.safetensors", body.data(), body.size());
    DIR = save;
}

void test_ktqi_moe() {
    build_level_moe(&DIRMOE);
    Opts o = base(DIRMOE);
    o.s("codebook", "mad");
    RadEncoding e;
    int m = 0, cb = 0, stk = 0;
    int64_t r = 0, c = 0;

    /* every expert of both layers reaches its own per-expert projections at K4 */
    bool all = true;
    for (int ly = 0; ly < 2; ++ly)
        for (int ex = 0; ex < 4; ++ex)
            all = all &&
                 enc_i(("blk." + std::to_string(ly) + ".ffn_gate_up_exps." + std::to_string(ex) + ".weight").c_str(),
                       256, 256, o, &e) == RAD_OK &&
                 ktqi_encoding_read(&e, &m, &cb, &stk, &r, &c) == RAD_OK &&
                 m == 64 && cb == KTQI_CB_MAD && stk == 1 && r == 256 && c == 256 &&
                 enc_i(("blk." + std::to_string(ly) + ".ffn_down_exps." + std::to_string(ex) + ".weight").c_str(),
                       256, 128, o, &e) == RAD_OK &&
                 ktqi_encoding_read(&e, &m, &cb, &stk, &r, &c) == RAD_OK && m == 64 && !stk && r == 256 && c == 128;
    check(all, "ktqi moe: all 8 experts of both layers encode at K4 (gate_up stacked, down plain)");
    check(!std::strcmp(e.transform, "mad/h128/k4"), "ktqi moe: the transform spells mad/h128/k4");

    /* the gate_up record: the planes the block declares (rad_block_moe_q.h's roles), by name and extent */
    check(enc_i("blk.0.ffn_gate_up_exps.0.weight", 256, 256, o, &e) == RAD_OK, "ktqi moe: expert 0's gate_up encodes");
    check(e.n_planes == 5 && !std::strcmp(e.plane[KTQI_PLANE_CODES].role, "codes") &&
          !std::strcmp(e.plane[KTQI_PLANE_RECORD].role, "record") &&
          e.plane[KTQI_PLANE_RECORD].extent[0] == 16 && e.plane[KTQI_PLANE_RECORD].extent[1] == 16 * 32 &&
          !std::strcmp(e.plane[KTQI_PLANE_SUH].role, "suh") &&
          !std::strcmp(e.plane[KTQI_PLANE_SVH].role, "svh") &&
          !std::strcmp(e.plane[KTQI_PLANE_SUH1].role, "suh.1"),
          "ktqi moe: gate_up's planes are the block's (record [rows/16, (cols/16) K/2], suh, svh, suh.1)");
    std::vector<std::vector<char>> pl;
    check(quant_i(e, "blk.0.ffn_gate_up_exps.0.weight", 256, 256, o, &pl) == RAD_OK, "ktqi moe: gate_up imports");
    check(pl[KTQI_PLANE_SUH].size() == 512 && pl[KTQI_PLANE_SVH].size() == 512 &&
          pl[KTQI_PLANE_SUH1].size() == 512, "ktqi moe: the class planes at D 256");
    {   /* class 0 = gate, class 1 = up (moe_ref.c's silu(acc[n]) * acc[W+n]) */
        const auto g = what_from_source(TRM_GU[0][0][0], 256, 128, 64, KTQI_CB_MAD);
        const auto u = what_from_source(TRM_GU[0][0][1], 256, 128, 64, KTQI_CB_MAD);
        KtqiView v{};
        v.rows = 256; v.cols = 256; v.m = 64; v.cb = KTQI_CB_MAD;
        v.record = reinterpret_cast<const uint32_t*>(pl[KTQI_PLANE_RECORD].data());
        std::vector<float> got((size_t)256 * 256);
        check(ktqi_decode_what_rows(&v, 0, 256, got.data()) == 0 &&
              std::vector<float>(got.begin(), got.begin() + 128 * 256) == g &&
              std::vector<float>(got.begin() + 128 * 256, got.end()) == u,
              "ktqi moe: gate rows then up rows, the source's tiles per projection");
    }
    {   /* suh / suh.1 from the gate / up sources; svh in halves (the fixture's scales are index patterns:
          * proj_i writes suh[i] = 0x3C00 + i % 64, svh[i] = 0x3C00 - i % 32) */
        uint16_t s0 = 0, s1 = 0, v0 = 0, v1 = 0;
        std::memcpy(&s0, pl[KTQI_PLANE_SUH].data() + 2 * 5, 2);
        std::memcpy(&s1, pl[KTQI_PLANE_SUH1].data() + 2 * 130, 2);
        std::memcpy(&v0, pl[KTQI_PLANE_SVH].data() + 2 * 3, 2);
        std::memcpy(&v1, pl[KTQI_PLANE_SVH].data() + 2 * (128 + 17), 2);
        check(s0 == 0x3C00 + 5 && s1 == 0x3C00 + (130 % 64) &&
              v0 == 0x3C00 - 3 && v1 == 0x3C00 - 17,
              "ktqi moe: suh the gate's, suh.1 the up's, svh in halves (up's rows past the gate's)");
    }
    /* the down record of one expert, end to end into the planes */
    {
        check(enc_i("blk.0.ffn_down_exps.3.weight", 256, 128, o, &e) == RAD_OK, "ktqi moe: expert 3's down encodes");
        std::vector<std::vector<char>> pd;
        check(quant_i(e, "blk.0.ffn_down_exps.3.weight", 256, 128, o, &pd) == RAD_OK, "ktqi moe: down imports");
        KtqiView v{};
        v.rows = 256; v.cols = 128; v.m = 64; v.cb = KTQI_CB_MAD;
        v.record = reinterpret_cast<const uint32_t*>(pd[KTQI_PLANE_RECORD].data());
        std::vector<float> got((size_t)256 * 128);
        check(ktqi_decode_what_rows(&v, 0, 256, got.data()) == 0 &&
              got == what_from_source(TRM_DN[0][3], 128, 256, 64, KTQI_CB_MAD),
              "ktqi moe: down W_hat = the source's tiles (K at the expert's width)");
    }
    /* layer 1's expert 2, its own trellises (the layer and expert go to the right projections) */
    {
        check(enc_i("blk.1.ffn_gate_up_exps.2.weight", 256, 256, o, &e) == RAD_OK, "ktqi moe: layer 1 expert 2 encodes");
        std::vector<std::vector<char>> p1;
        check(quant_i(e, "blk.1.ffn_gate_up_exps.2.weight", 256, 256, o, &p1) == RAD_OK, "ktqi moe: layer 1 expert 2 imports");
        const auto g = what_from_source(TRM_GU[1][2][0], 256, 128, 64, KTQI_CB_MAD);
        const auto u = what_from_source(TRM_GU[1][2][1], 256, 128, 64, KTQI_CB_MAD);
        KtqiView v{};
        v.rows = 256; v.cols = 256; v.m = 64; v.cb = KTQI_CB_MAD;
        v.record = reinterpret_cast<const uint32_t*>(p1[KTQI_PLANE_RECORD].data());
        std::vector<float> got((size_t)256 * 256);
        check(ktqi_decode_what_rows(&v, 0, 256, got.data()) == 0 &&
              std::vector<float>(got.begin(), got.begin() + 128 * 256) == g &&
              std::vector<float>(got.begin() + 128 * 256, got.end()) == u,
              "ktqi moe: layer 1 expert 2's own source tiles, not another expert's");
    }
    /* the MTP head imports, both arms. The twin first: layer 2 = the source's layer
     * count, its experts the head's own routed ones -- the same classes as a trunk expert. */
    check(enc_i("blk.2.ffn_gate_up_exps.0.weight", 256, 256, o, &e) == RAD_OK &&
          ktqi_encoding_read(&e, &m, &cb, &stk, &r, &c) == RAD_OK &&
          m == 64 && cb == KTQI_CB_MAD && stk == 1 && r == 256 && c == 256,
          "ktqi moe: the twin at layer = n_layers encodes like a trunk expert (stacked K4)");
    check(enc_i("blk.2.ffn_down_exps.0.weight", 256, 128, o, &e) == RAD_OK &&
          ktqi_encoding_read(&e, &m, &cb, &stk, &r, &c) == RAD_OK &&
          m == 64 && !stk && r == 256 && c == 128,
          "ktqi moe: the twin's down encodes (plain, K4)");
    {   /* the twin's own tiles: the resolve lands on the head's expert, not a trunk expert's */
        std::vector<std::vector<char>> pt;
        check(quant_i(e, "blk.2.ffn_down_exps.0.weight", 256, 128, o, &pt) == RAD_OK,
              "ktqi moe: the twin's down imports");
        KtqiView v{};
        v.rows = 256; v.cols = 128; v.m = 64; v.cb = KTQI_CB_MAD;
        v.record = reinterpret_cast<const uint32_t*>(pt[KTQI_PLANE_RECORD].data());
        std::vector<float> got((size_t)256 * 128);
        check(ktqi_decode_what_rows(&v, 0, 256, got.data()) == 0 &&
              got == what_from_source(TRM_MTP_DN, 128, 256, 64, KTQI_CB_MAD),
              "ktqi moe: the twin's down W_hat = the head's expert 0's tiles (mtp.experts.0)");
    }
    {   /* the head's dense names, under the head's scope: mtp.mlp_gate_up stacked like the trunk's */
        check(enc_i("mtp.mlp_gate_up.weight", 256, 256, o, &e) == RAD_OK &&
              ktqi_encoding_read(&e, &m, &cb, &stk, &r, &c) == RAD_OK &&
              m == 64 && cb == KTQI_CB_MAD && stk == 1 && r == 256 && c == 256,
              "ktqi moe: the head's dense mlp_gate_up encodes (stacked K4)");
        std::vector<std::vector<char>> pm;
        check(quant_i(e, "mtp.mlp_gate_up.weight", 256, 256, o, &pm) == RAD_OK,
              "ktqi moe: the head's dense mlp_gate_up imports");
        const auto g = what_from_source(TRM_MTP_MLP[0], 256, 128, 64, KTQI_CB_MAD);
        const auto u = what_from_source(TRM_MTP_MLP[1], 256, 128, 64, KTQI_CB_MAD);
        KtqiView v{};
        v.rows = 256; v.cols = 256; v.m = 64; v.cb = KTQI_CB_MAD;
        v.record = reinterpret_cast<const uint32_t*>(pm[KTQI_PLANE_RECORD].data());
        std::vector<float> got((size_t)256 * 256);
        check(ktqi_decode_what_rows(&v, 0, 256, got.data()) == 0 &&
              std::vector<float>(got.begin(), got.begin() + 128 * 256) == g &&
              std::vector<float>(got.begin() + 128 * 256, got.end()) == u,
              "ktqi moe: the head's own gate rows then up rows, the head's dense tiles");
        check(enc_i("mtp.mlp_down.weight", 256, 128, o, &e) == RAD_OK &&
              ktqi_encoding_read(&e, &m, &cb, &stk, &r, &c) == RAD_OK &&
              m == 64 && !stk && r == 256 && c == 128,
              "ktqi moe: the head's dense mlp_down encodes (plain, K4)");
        std::vector<std::vector<char>> pn;
        check(quant_i(e, "mtp.mlp_down.weight", 256, 128, o, &pn) == RAD_OK,
              "ktqi moe: the head's dense mlp_down imports");
        KtqiView w{};
        w.rows = 256; w.cols = 128; w.m = 64; w.cb = KTQI_CB_MAD;
        w.record = reinterpret_cast<const uint32_t*>(pn[KTQI_PLANE_RECORD].data());
        std::vector<float> gotn((size_t)256 * 128);
        check(ktqi_decode_what_rows(&w, 0, 256, gotn.data()) == 0 &&
              gotn == what_from_source(TRM_MTP_MLP[2], 128, 256, 64, KTQI_CB_MAD),
              "ktqi moe: the head's dense down W_hat = the head's own tiles");
    }
    {   /* the head's attention rides the ordinary naming at the virtual layer */
        check(enc_i("blk.2.attn_qg.weight", 128, 128, o, &e) == RAD_OK &&
              ktqi_encoding_read(&e, &m, &cb, &stk, &r, &c) == RAD_OK &&
              m == 64 && cb == KTQI_CB_MAD && !stk && r == 128 && c == 128,
              "ktqi moe: the head's attn_qg at layer = n_layers encodes (the virtual layer)");
        std::vector<std::vector<char>> pq;
        check(quant_i(e, "blk.2.attn_qg.weight", 128, 128, o, &pq) == RAD_OK,
              "ktqi moe: the head's attn_qg imports");
        KtqiView v{};
        v.rows = 128; v.cols = 128; v.m = 64; v.cb = KTQI_CB_MAD;
        v.record = reinterpret_cast<const uint32_t*>(pq[KTQI_PLANE_RECORD].data());
        std::vector<float> got((size_t)128 * 128);
        check(ktqi_decode_what_rows(&v, 0, 128, got.data()) == 0 &&
              got == what_from_source(TRM_MTP_QG, 128, 128, 64, KTQI_CB_MAD),
              "ktqi moe: the head's q_proj tiles, under the head's scope");
    }
    {   /* the head's fused fc, at the head's root, on the mtp.fc name */
        check(enc_i("mtp.fc.weight", 128, 128, o, &e) == RAD_OK &&
              ktqi_encoding_read(&e, &m, &cb, &stk, &r, &c) == RAD_OK &&
              m == 64 && cb == KTQI_CB_MAD && !stk && r == 128 && c == 128,
              "ktqi moe: the head's fc encodes (the mtp.fc name, the head's root)");
        std::vector<std::vector<char>> pf;
        check(quant_i(e, "mtp.fc.weight", 128, 128, o, &pf) == RAD_OK,
              "ktqi moe: the head's fc imports");
        KtqiView v{};
        v.rows = 128; v.cols = 128; v.m = 64; v.cb = KTQI_CB_MAD;
        v.record = reinterpret_cast<const uint32_t*>(pf[KTQI_PLANE_RECORD].data());
        std::vector<float> got((size_t)128 * 128);
        check(ktqi_decode_what_rows(&v, 0, 128, got.data()) == 0 &&
              got == what_from_source(TRM_MTP_FC, 128, 128, 64, KTQI_CB_MAD),
              "ktqi moe: the head's fc W_hat = its own tiles (mtp.fc, not the scope of layers.0)");
    }
    check(enc_i("blk.3.ffn_gate_up_exps.0.weight", 256, 256, o, &e) == RAD_E_NOTFOUND,
          "ktqi moe: layer 3 is past the source and its head (E_NOTFOUND, unchanged)");
    check(enc_i("blk.0.visual_proj.weight", 256, 128, o, &e) == RAD_E_UNSUPPORTED,
          "ktqi moe: no name is a vision name -- the tower's tensors are skipped, not mapped (declined here)");
    /* rate= and rows= against the experts: the checks of the dense arms reach the per-expert arm too */
    Opts r2 = base(DIRMOE), rr = base(DIRMOE);
    r2.s("codebook", "mad").s("rate", "2");
    rr.s("codebook", "mad").s("rows", "r16");
    check(enc_i("blk.0.ffn_gate_up_exps.0.weight", 256, 256, r2, &e) == RAD_E_DTYPE,
          "ktqi moe: rate=2 against the K4 experts is E_DTYPE");
    check(enc_i("blk.0.ffn_gate_up_exps.0.weight", 256, 256, rr, &e) == RAD_E_UNSUPPORTED,
          "ktqi moe: rows=r16 on an expert is refused (the experts' rows are natural)");
}

/* ------------------------------------------------------------------ ktqi, rows=r16 (the head in R16 order) */

std::string DIRR, DIRR_BAD;   /* ourq head levels stamped with head_perm: the R16 file / an identity file */

void put_npy_i64(const std::string& path, const std::vector<int64_t>& v) {
    std::string d = "{'descr': '<i8', 'fortran_order': False, 'shape': (" + std::to_string(v.size()) + ",), }";
    while ((10 + d.size() + 1) % 64) d += ' ';
    d += '\n';
    std::string f = std::string("\x93NUMPY\x01\x00", 8);
    f += (char)(d.size() & 0xFF); f += (char)(d.size() >> 8);
    f += d;
    f.append(reinterpret_cast<const char*>(v.data()), v.size() * 8);
    FILE* o = std::fopen(path.c_str(), "wb");
    if (!o) { std::fprintf(stderr, "cannot write %s\n", path.c_str()); exit(2); }
    std::fwrite(f.data(), 1, f.size(), o);
    std::fclose(o);
}

/* a head level: lm_head [256, 128] at K4, stamp.json args.head_perm = dir/R16.npy, written as `perm` */
std::vector<char> TRH;
void build_level_head(std::string* dir, const std::vector<int64_t>& perm, bool npy) {
    st_all.clear(); st_off = 0;
    *dir = make_temp_dir();
    std::string save = DIR; DIR = *dir;
    put_str("config.json", "{ \"quantization_config\": { \"quant_method\": \"ktq\" }, \"text_config\": { \"num_hidden_layers\": 1 } }");
    put_str("stamp.json", "[{\"stamp\": \"h\", \"args\": {\"codebook\": \"mad\", \"head_perm\": \"" + *dir + "/R16.npy\"}}]");
    if (npy) put_npy_i64(*dir + "/R16.npy", perm);
    TRH = proj_i("lm_head", 128, 256, 64, 21);
    std::string h = "{\"__metadata__\": {\"format\": \"pt\"}";
    for (auto& t : st_all) h += "," + t.header;
    h += "}";
    std::string body(8, (char)0);
    for (int i = 0; i < 8; ++i) body[i] = (char)((uint64_t)h.size() >> (8 * i));
    body += h;
    for (auto& t : st_all) body.append(t.data.data(), t.data.size());
    put("model.safetensors", body.data(), body.size());
    DIR = save;
}

void test_ktqi_r16() {
    const int64_t N = 256, K = 128;
    std::vector<int64_t> r16(N), ident(N);
    for (int64_t s = 0; s < N; ++s) { r16[s] = ktqi_r16_row(s, N); ident[s] = s; }
    build_level_head(&DIRR_BAD, ident, true);
    build_level_head(&DIRR, r16, true);   /* last: TRH is this level's trellis */
    Opts o = base(DIRR), nat = base(DIRR), bad = base(DIRR_BAD), plain = base(DIRI), junk = base(DIRR);
    o.s("codebook", "mad").s("rows", "r16");
    nat.s("codebook", "mad");
    bad.s("codebook", "mad").s("rows", "r16");
    plain.s("codebook", "mad").s("rows", "r16");
    junk.s("codebook", "mad").s("rows", "r8");
    RadEncoding e;
    int r = -1, m = 0;
    check(enc_i("output.weight", N, K, o, &e) == RAD_OK && ktqi_encoding_read_r16(&e, &m, 0, 0, 0, 0, &r) == RAD_OK && r == 1 &&
          m == 64 && !std::strcmp(e.transform, "mad/h128/k4/r16"), "ktqi r16: the head encodes as mad/h128/k4/r16");
    check(enc_i("output.weight", N, K, nat, &e) == RAD_E_DTYPE, "ktqi r16: a head_perm level without rows=r16 is refused");
    check(enc_i("output.weight", N, K, bad, &e) == RAD_E_DTYPE, "ktqi r16: a head_perm file that is not R16 is refused");
    check(enc_i("blk.0.ffn_down.weight", 128, 256, plain, &e) == RAD_E_DTYPE, "ktqi r16: rows=r16 without a head_perm is refused");
    check(enc_i("output.weight", N, K, junk, &e) == RAD_E_INVAL, "ktqi r16: rows=r8 is E_INVAL");
    /* the import: the record in stored (R16) order, unchanged; the decode hook answers vocabulary rows */
    check(enc_i("output.weight", N, K, o, &e) == RAD_OK, "ktqi r16: encodes (2)");
    std::vector<std::vector<char>> pl;
    check(quant_i(e, "output.weight", N, K, o, &pl) == RAD_OK, "ktqi r16: imports");
    KtqiView v{};
    v.rows = N; v.cols = K; v.m = 64; v.cb = KTQI_CB_MAD;
    v.record = reinterpret_cast<const uint32_t*>(pl[KTQI_PLANE_RECORD].data());
    v.suh = reinterpret_cast<const uint16_t*>(pl[KTQI_PLANE_SUH].data());
    v.svh = reinterpret_cast<const uint16_t*>(pl[KTQI_PLANE_SVH].data());
    std::vector<float> stored((size_t)N * K), logical((size_t)N * K), part((size_t)40 * K);
    check(ktqi_decode_rows(&v, 0, N, stored.data()) == 0, "ktqi r16: the stored rows decode");
    std::vector<const void*> cp;
    for (auto& p : pl) cp.push_back(p.data());
    RadQuantWeight w = weight("output.weight", N, K);
    check(QI->decode(&e, &w, cp.data(), 0, N, logical.data()) == RAD_OK, "ktqi r16: the decode hook decodes");
    bool ok = true;
    for (int64_t s = 0; s < N; ++s) ok = ok && !std::memcmp(&logical[(size_t)ktqi_r16_row(s, N) * K], &stored[(size_t)s * K], K * 4);
    check(ok, "ktqi r16: decode hook row ktqi_r16_row(s) = stored row s, every s");
    check(QI->decode(&e, &w, cp.data(), 100, 40, part.data()) == RAD_OK &&
          !std::memcmp(part.data(), &logical[(size_t)100 * K], part.size() * 4), "ktqi r16: a row range of the decode hook");
    /* Block-major r16 decode edge cases: empty range, single boundary rows, and unaligned multi-stripe slices. */
    check(QI->decode(&e, &w, cp.data(), 0, 0, nullptr) == RAD_OK, "ktqi r16: zero-row decode succeeds");
    const int64_t e8 = N / 8;
    const struct { int64_t r0; int64_t nr; } slices[] = {
        {0, 1}, {e8 - 1, 1}, {e8, 1}, {N - 1, 1},
        {13, 97}, {e8 - 7, 35}, {N - 25, 25},
    };
    bool slices_ok = true;
    for (const auto& sl : slices) {
        std::vector<float> sub((size_t)sl.nr * K);
        if (QI->decode(&e, &w, cp.data(), sl.r0, sl.nr, sub.data()) != RAD_OK ||
            std::memcmp(sub.data(), &logical[(size_t)sl.r0 * K], sub.size() * 4) != 0)
            slices_ok = false;
    }
    check(slices_ok, "ktqi r16: single-row and multi-stripe partial slices match full decode bit-for-bit");
    check(QI->decode(&e, &w, cp.data(), N, 1, part.data()) == RAD_E_SHAPE, "ktqi r16: out-of-range slice refused");
    /* the stamp's head_perm unwritten: refused, not trusted (the old path warned and read the r16 claim as agreed) */
    std::remove((DIRR + "/R16.npy").c_str());
    check(enc_i("output.weight", N, K, o, &e) == RAD_E_DTYPE, "ktqi r16: an unreadable head_perm is refused, not trusted");
    for (const std::string* d : {&DIRR, &DIRR_BAD}) std::remove((*d + "/R16.npy").c_str());
}

/* Test Gemma 4 26B-A4B layout: per-expert trellises under layers.<L>.experts.<E> (exllamav3 gemma4
 * BlockSparseMLP keys, no mlp.). Verify every expert resolves its projections and layer 1 expert 2
 * decodes its own tiles. */
void test_ktqi_moe_gemma4() {
    build_level_moe(&DIRMOE_G4, true);
    Opts o = base(DIRMOE_G4);
    o.s("codebook", "mad");
    RadEncoding e;
    int m = 0, cb = 0, stk = 0;
    int64_t r = 0, c = 0;
    bool all = true;
    for (int ly = 0; ly < 2; ++ly)
        for (int ex = 0; ex < 4; ++ex)
            all = all &&
                 enc_i(("blk." + std::to_string(ly) + ".ffn_gate_up_exps." + std::to_string(ex) + ".weight").c_str(),
                       256, 256, o, &e) == RAD_OK &&
                 ktqi_encoding_read(&e, &m, &cb, &stk, &r, &c) == RAD_OK && m == 64 && stk == 1 &&
                 enc_i(("blk." + std::to_string(ly) + ".ffn_down_exps." + std::to_string(ex) + ".weight").c_str(),
                       256, 128, o, &e) == RAD_OK &&
                 ktqi_encoding_read(&e, &m, &cb, &stk, &r, &c) == RAD_OK && m == 64 && !stk;
    check(all, "ktqi moe gemma4: all 8 experts encode from layers.<L>.experts.<E>");
    check(enc_i("blk.1.ffn_gate_up_exps.2.weight", 256, 256, o, &e) == RAD_OK, "ktqi moe gemma4: layer 1 expert 2 encodes");
    std::vector<std::vector<char>> p1;
    check(quant_i(e, "blk.1.ffn_gate_up_exps.2.weight", 256, 256, o, &p1) == RAD_OK,
          "ktqi moe gemma4: layer 1 expert 2 imports");
    const auto g = what_from_source(TRM_GU[1][2][0], 256, 128, 64, KTQI_CB_MAD);
    const auto u = what_from_source(TRM_GU[1][2][1], 256, 128, 64, KTQI_CB_MAD);
    KtqiView v{};
    v.rows = 256; v.cols = 256; v.m = 64; v.cb = KTQI_CB_MAD;
    v.record = reinterpret_cast<const uint32_t*>(p1[KTQI_PLANE_RECORD].data());
    std::vector<float> got((size_t)256 * 256);
    check(ktqi_decode_what_rows(&v, 0, 256, got.data()) == 0 &&
          std::vector<float>(got.begin(), got.begin() + 128 * 256) == g &&
          std::vector<float>(got.begin() + 128 * 256, got.end()) == u,
          "ktqi moe gemma4: layer 1 expert 2's own source tiles");
}

std::string DIRL, DIRL_KDA;
std::vector<char> TRL_SH_GATE, TRL_SH_UP, TRL_SH_DOWN;

void write_st_file(const std::string& dir) {
    std::string h = "{\"__metadata__\": {\"format\": \"pt\"}";
    for (auto& t : st_all) h += "," + t.header;
    h += "}";
    std::string body(8, (char)0);
    for (int i = 0; i < 8; ++i) body[i] = (char)((uint64_t)h.size() >> (8 * i));
    body += h;
    for (auto& t : st_all) body.append(t.data.data(), t.data.size());
    std::string save = DIR; DIR = dir;
    put("model.safetensors", body.data(), body.size());
    DIR = save;
}

std::string make_dir_raw(const char* cfg_json, const char* stamp_json) {
    st_all.clear(); st_off = 0;
    std::string dir = make_temp_dir();
    std::string save = DIR; DIR = dir;
    put_str("config.json", cfg_json);
    if (stamp_json) put_str("stamp.json", stamp_json);
    DIR = save;
    return dir;
}

void build_fixture_ling() {
    st_all.clear(); st_off = 0;
    DIRL = make_temp_dir();
    std::string save = DIR; DIR = DIRL;
    put_str("config.json", "{ \"quantization_config\": { \"quant_method\": \"ktq\" }, \"num_hidden_layers\": 2 }");
    put_str("stamp.json", "[{\"stamp\": \"ling\", \"args\": {\"codebook\": \"mad\"}}]");
    proj_i("model.word_embeddings", 128, 256, 64, 31);                        /* K4 */
    /* layer 0: Ling KDA + dense MLP */
    proj_i("model.layers.0.attention.qkv_proj", 128, 384, 64, 31);
    proj_i("model.layers.0.attention.q_proj", 128, 128, 64, 32);
    proj_i("model.layers.0.attention.k_proj", 128, 128, 64, 33);
    proj_i("model.layers.0.attention.v_proj", 128, 128, 64, 34);
    proj_i("model.layers.0.attention.f_proj", 128, 128, 56, 35);               /* K3.5 */
    proj_i("model.layers.0.attention.g_proj", 128, 128, 56, 36);
    proj_i("model.layers.0.attention.o_proj", 128, 128, 64, 37);
    proj_i("model.layers.0.mlp.gate_proj", 128, 256, 48, 38);                  /* K3 */
    proj_i("model.layers.0.mlp.up_proj", 128, 256, 48, 39);
    proj_i("model.layers.0.mlp.down_proj", 256, 128, 48, 40);
    /* layer 1: Ling MLA + MoE + shared_experts (K6) */
    proj_i("model.layers.1.attention.q_a_proj", 128, 128, 64, 41);
    proj_i("model.layers.1.attention.q_b_proj", 128, 128, 64, 42);
    proj_i("model.layers.1.attention.q_proj", 128, 128, 64, 43);
    proj_i("model.layers.1.attention.dense", 128, 128, 64, 44);
    proj_i("model.layers.1.mlp.experts.0.gate_proj", 128, 256, 36, 45);        /* K2.25 */
    proj_i("model.layers.1.mlp.experts.0.up_proj", 128, 256, 36, 46);
    proj_i("model.layers.1.mlp.experts.0.down_proj", 256, 128, 36, 47);
    TRL_SH_GATE = proj_i("model.layers.1.mlp.shared_experts.gate_proj", 128, 256, 96, 54); /* K6 */
    TRL_SH_UP   = proj_i("model.layers.1.mlp.shared_experts.up_proj",   128, 256, 96, 55);
    TRL_SH_DOWN = proj_i("model.layers.1.mlp.shared_experts.down_proj", 256, 128, 96, 56);
    /* layer 2: Ling MTP at num_hidden_layers */
    proj_i("model.layers.2.eh_proj", 256, 128, 64, 48);
    proj_i("model.layers.2.attention.q_proj", 128, 128, 64, 49);
    proj_i("model.layers.2.attention.dense", 128, 128, 64, 50);
    proj_i("model.layers.2.mlp.experts.0.gate_proj", 128, 256, 40, 51);        /* K2.5 */
    proj_i("model.layers.2.mlp.experts.0.up_proj", 128, 256, 40, 52);
    proj_i("model.layers.2.mlp.experts.0.down_proj", 256, 128, 40, 53);
    std::string h = "{\"__metadata__\": {\"format\": \"pt\"}";
    for (auto& t : st_all) h += "," + t.header;
    h += "}";
    std::string body(8, (char)0);
    for (int i = 0; i < 8; ++i) body[i] = (char)((uint64_t)h.size() >> (8 * i));
    body += h;
    for (auto& t : st_all) body.append(t.data.data(), t.data.size());
    put("model.safetensors", body.data(), body.size());
    DIR = save;
}

void test_ktqi_ling() {
    build_fixture_ling();
    Opts o = base(DIRL);
    o.s("codebook", "mad");
    RadEncoding e;
    int m = 0, stk = 0;
    check(enc_i("token_embd.weight", 256, 128, o, &e) == RAD_OK &&
          ktqi_encoding_read(&e, &m, nullptr, &stk, nullptr, nullptr) == RAD_OK && m == 64 && !stk,
          "ktqi ling: model.word_embeddings resolves for token_embd.weight");
    check(enc_i("blk.0.attn_qkv.weight", 384, 128, o, &e) == RAD_OK, "ktqi ling: kda fused attn_qkv");
    check(enc_i("blk.0.attn_q.weight", 128, 128, o, &e) == RAD_OK, "ktqi ling: kda attn_q");
    check(enc_i("blk.0.attn_k.weight", 128, 128, o, &e) == RAD_OK, "ktqi ling: kda attn_k");
    check(enc_i("blk.0.attn_v.weight", 128, 128, o, &e) == RAD_OK, "ktqi ling: kda attn_v");
    check(enc_i("blk.0.attn_forget.weight", 128, 128, o, &e) == RAD_OK &&
          ktqi_encoding_read(&e, &m, nullptr, nullptr, nullptr, nullptr) == RAD_OK && m == 56,
          "ktqi ling: kda attn_forget is K3.5");
    check(enc_i("blk.0.attn_gate.weight", 128, 128, o, &e) == RAD_OK, "ktqi ling: kda attn_gate");
    check(enc_i("blk.0.attn_output.weight", 128, 128, o, &e) == RAD_OK, "ktqi ling: kda attn_output (o_proj)");
    check(enc_i("blk.0.ffn_gate_up.weight", 512, 128, o, &e) == RAD_OK, "ktqi ling: dense ffn_gate_up");
    check(enc_i("blk.0.ffn_down.weight", 128, 256, o, &e) == RAD_OK, "ktqi ling: dense ffn_down");
    check(enc_i("blk.1.attn_q_a.weight", 128, 128, o, &e) == RAD_OK, "ktqi ling: mla attn_q_a");
    check(enc_i("blk.1.attn_q_b.weight", 128, 128, o, &e) == RAD_OK, "ktqi ling: mla attn_q_b");
    check(enc_i("blk.1.attn_q.weight", 128, 128, o, &e) == RAD_OK, "ktqi ling: mla attn_q");
    check(enc_i("blk.1.attn_output.weight", 128, 128, o, &e) == RAD_OK, "ktqi ling: mla attn_output (dense)");
    check(enc_i("blk.1.ffn_gate_up_exps.0.weight", 512, 128, o, &e) == RAD_OK &&
          ktqi_encoding_read(&e, &m, nullptr, &stk, nullptr, nullptr) == RAD_OK && m == 36 && stk == 1,
          "ktqi ling: moe ffn_gate_up_exps.0 K2.25");
    check(enc_i("blk.1.ffn_down_exps.0.weight", 128, 256, o, &e) == RAD_OK, "ktqi ling: moe ffn_down_exps.0");
    check(enc_i("mtp.eh_proj.weight", 128, 256, o, &e) == RAD_OK, "ktqi ling: mtp.eh_proj at n_layers");
    check(enc_i("blk.2.attn_q.weight", 128, 128, o, &e) == RAD_OK, "ktqi ling: mtp attn_q at n_layers");
    check(enc_i("blk.2.attn_output.weight", 128, 128, o, &e) == RAD_OK, "ktqi ling: mtp attn_output (dense)");
    check(enc_i("blk.2.ffn_gate_up_exps.0.weight", 512, 128, o, &e) == RAD_OK &&
          ktqi_encoding_read(&e, &m, nullptr, &stk, nullptr, nullptr) == RAD_OK && m == 40,
          "ktqi ling: mtp expert 0 K2.5");
    check(enc_i("blk.2.ffn_down_exps.0.weight", 128, 256, o, &e) == RAD_OK, "ktqi ling: mtp expert 0 down");
    std::vector<std::vector<char>> pl;
    check(enc_i("blk.1.attn_output.weight", 128, 128, o, &e) == RAD_OK, "ktqi ling: mla attention.dense encoding");
    check(quant_i(e, "blk.1.attn_output.weight", 128, 128, o, &pl) == RAD_OK, "ktqi ling: mla attention.dense imports");
    /* Non-128 and special tensors stay unsupported for KTQ */
    check(enc_i("blk.0.attn_beta.weight", 128, 128, o, &e) == RAD_E_UNSUPPORTED, "ktqi ling: attn_beta never quantized");
    check(enc_i("blk.1.attn_head_gate.weight", 32, 128, o, &e) == RAD_E_UNSUPPORTED, "ktqi ling: mla attn_head_gate never quantized");
    check(enc_i("blk.1.attn_kv_a.weight", 512, 128, o, &e) == RAD_E_UNSUPPORTED, "ktqi ling: mla kv_a stays bf16");
    check(enc_i("blk.1.attn_kv_b.weight", 256, 512, o, &e) == RAD_E_UNSUPPORTED, "ktqi ling: mla kv_b stays bf16");
    check(enc_i("blk.0.ffn_gate_up_shexp.weight", 512, 128, o, &e) == RAD_E_NOTFOUND, "ktqi ling: absent shared_experts returns E_NOTFOUND");
    check(enc_i("blk.1.glm_router.weight", 512, 2560, o, &e) == RAD_E_UNSUPPORTED, "ktqi ling: router stays f32");
    /* Shared experts KTQ (Ling mlp.shared_experts.* at K6) */
    {
        int cb = 0;
        int64_t rr = 0, cc = 0;
        check(enc_i("blk.1.ffn_gate_up_shexp.weight", 512, 128, o, &e) == RAD_OK &&
              ktqi_encoding_read(&e, &m, &cb, &stk, &rr, &cc) == RAD_OK &&
              m == 96 && cb == KTQI_CB_MAD && stk == 1 && rr == 512 && cc == 128,
              "ktqi ling: shared_experts gate_up encodes (stacked K6)");
        std::vector<std::vector<char>> pgu;
        check(quant_i(e, "blk.1.ffn_gate_up_shexp.weight", 512, 128, o, &pgu) == RAD_OK &&
              pgu.size() == 5 && pgu[KTQI_PLANE_SUH1].size() == 256,
              "ktqi ling: shared_experts gate_up imports with suh + suh.1");
        const auto sg = what_from_source(TRL_SH_GATE, 128, 256, 96, KTQI_CB_MAD);
        const auto su = what_from_source(TRL_SH_UP, 128, 256, 96, KTQI_CB_MAD);
        KtqiView vg{};
        vg.rows = 512; vg.cols = 128; vg.m = 96; vg.cb = KTQI_CB_MAD;
        vg.record = reinterpret_cast<const uint32_t*>(pgu[KTQI_PLANE_RECORD].data());
        vg.suh = reinterpret_cast<const uint16_t*>(pgu[KTQI_PLANE_SUH].data());
        vg.svh = reinterpret_cast<const uint16_t*>(pgu[KTQI_PLANE_SVH].data());
        vg.suh1 = reinterpret_cast<const uint16_t*>(pgu[KTQI_PLANE_SUH1].data());
        std::vector<float> got_gu((size_t)512 * 128);
        check(ktqi_decode_what_rows(&vg, 0, 512, got_gu.data()) == 0 &&
              std::vector<float>(got_gu.begin(), got_gu.begin() + 256 * 128) == sg &&
              std::vector<float>(got_gu.begin() + 256 * 128, got_gu.end()) == su,
              "ktqi ling: shared_experts gate_up W_hat = gate then up rows");
        std::vector<const void*> cp_gu;
        for (auto& p : pgu) cp_gu.push_back(p.data());
        RadQuantWeight w_gu = weight("blk.1.ffn_gate_up_shexp.weight", 512, 128);
        std::vector<float> dec_gu((size_t)512 * 128), ref_gu((size_t)512 * 128);
        check(QI->decode(&e, &w_gu, cp_gu.data(), 0, 512, dec_gu.data()) == RAD_OK &&
              ktqi_decode_rows(&vg, 0, 512, ref_gu.data()) == 0 && dec_gu == ref_gu,
              "ktqi ling: shared_experts gate_up decode hook matches oracle bit-for-bit");

        check(enc_i("blk.1.ffn_down_shexp.weight", 128, 256, o, &e) == RAD_OK &&
              ktqi_encoding_read(&e, &m, &cb, &stk, &rr, &cc) == RAD_OK &&
              m == 96 && cb == KTQI_CB_MAD && !stk && rr == 128 && cc == 256,
              "ktqi ling: shared_experts down encodes (plain K6)");
        std::vector<std::vector<char>> pdn;
        check(quant_i(e, "blk.1.ffn_down_shexp.weight", 128, 256, o, &pdn) == RAD_OK,
              "ktqi ling: shared_experts down imports");
        KtqiView vd{};
        vd.rows = 128; vd.cols = 256; vd.m = 96; vd.cb = KTQI_CB_MAD;
        vd.record = reinterpret_cast<const uint32_t*>(pdn[KTQI_PLANE_RECORD].data());
        vd.suh = reinterpret_cast<const uint16_t*>(pdn[KTQI_PLANE_SUH].data());
        vd.svh = reinterpret_cast<const uint16_t*>(pdn[KTQI_PLANE_SVH].data());
        std::vector<float> got_dn((size_t)128 * 256);
        check(ktqi_decode_what_rows(&vd, 0, 128, got_dn.data()) == 0 &&
              got_dn == what_from_source(TRL_SH_DOWN, 256, 128, 96, KTQI_CB_MAD),
              "ktqi ling: shared_experts down W_hat = source tiles");
        std::vector<const void*> cp_dn;
        for (auto& p : pdn) cp_dn.push_back(p.data());
        RadQuantWeight w_dn = weight("blk.1.ffn_down_shexp.weight", 128, 256);
        std::vector<float> dec_dn((size_t)128 * 256), ref_dn((size_t)128 * 256);
        check(QI->decode(&e, &w_dn, cp_dn.data(), 0, 128, dec_dn.data()) == RAD_OK &&
              ktqi_decode_rows(&vd, 0, 128, ref_dn.data()) == 0 && dec_dn == ref_dn,
              "ktqi ling: shared_experts down decode hook matches oracle bit-for-bit");
    }
    /* Singular mlp.shared_expert.* fallback (Qwen3.5 layout in DIRMOE) */
    {
        Opts om = base(DIRMOE);
        om.s("codebook", "mad");
        RadEncoding e_sg{}, e_sd{};
        int ms = 0, stks = 0;
        check(enc_i("blk.0.ffn_gate_up_shexp.weight", 256, 256, om, &e_sg) == RAD_OK &&
              ktqi_encoding_read(&e_sg, &ms, nullptr, &stks, nullptr, nullptr) == RAD_OK &&
              ms == 64 && stks == 1,
              "ktqi moe: singular mlp.shared_expert gate_up fallback encodes");
        check(enc_i("blk.0.ffn_down_shexp.weight", 256, 128, om, &e_sd) == RAD_OK &&
              ktqi_encoding_read(&e_sd, &ms, nullptr, &stks, nullptr, nullptr) == RAD_OK &&
              ms == 64 && !stks,
              "ktqi moe: singular mlp.shared_expert down fallback encodes");
    }
    check(enc_i("v.blk.0.attn_q.weight", 128, 128, o, &e) == RAD_E_UNSUPPORTED, "ktqi ling: ViT stays bf16");
    check(enc_i("blk.0.attn_q.weight", 100, 128, o, &e) == RAD_E_SHAPE, "ktqi ling: <128 shape refused");
    check(enc_i("blk.3.attn_q.weight", 128, 128, o, &e) == RAD_E_NOTFOUND, "ktqi ling: past-mtp layer refused");
    check(enc_i("blk.1.ffn_down_exps.1.weight", 128, 256, o, &e) == RAD_E_NOTFOUND, "ktqi ling: missing tensor E_NOTFOUND");
    /* KDA projection fusion: 2-way attn_fg (distinct suh) + 3-way attn_qkvfg (concat, direct, refusals) */
    check(enc_i("blk.0.attn_qkvfg.weight", 640, 128, o, &e) == RAD_E_DTYPE,
          "ktqi ling kda: 3-way attn_qkvfg with mismatched part rates returns E_DTYPE");
    {
        const char* cfg_kda =
            "{ \"quantization_config\": { \"quant_method\": \"ktq\" }, "
            "\"num_hidden_layers\": 5 }";
        DIRL_KDA = make_dir_raw(cfg_kda, "[{\"stamp\": \"kda\", \"args\": {\"codebook\": \"mad\"}}]");
        /* Layer 0: 2-way f_proj + g_proj at K3.5 (m=56) with distinct suh */
        const auto tr_l0_f = proj_i("model.layers.0.attention.f_proj", 128, 128, 56, 601, 0);
        const auto tr_l0_g = proj_i("model.layers.0.attention.g_proj", 128, 128, 56, 602, 64);
        /* Layer 1: 2-way f_proj (K3.5) + g_proj (K4) rate mismatch */
        proj_i("model.layers.1.attention.f_proj", 128, 128, 56, 603, 0);
        proj_i("model.layers.1.attention.g_proj", 128, 128, 64, 604, 64);
        /* Layer 2: 3-way qkv_proj + f_proj + g_proj at K4 (m=64) with identical suh */
        const auto tr_l2_qkv = proj_i("model.layers.2.attention.qkv_proj", 128, 384, 64, 605, 0);
        const auto tr_l2_f   = proj_i("model.layers.2.attention.f_proj",   128, 128, 64, 606, 0);
        const auto tr_l2_g   = proj_i("model.layers.2.attention.g_proj",   128, 128, 64, 607, 0);
        /* Layer 3: direct single-trellis attention.qkvfg_proj at K4 (m=64) */
        const auto tr_l3_all = proj_i("model.layers.3.attention.qkvfg_proj", 128, 640, 64, 608, 0);
        /* Layer 4: 3-way at K4 (m=64) with divergent suh */
        proj_i("model.layers.4.attention.qkv_proj", 128, 384, 64, 609, 0);
        proj_i("model.layers.4.attention.f_proj",   128, 128, 64, 610, 64);
        proj_i("model.layers.4.attention.g_proj",   128, 128, 64, 611, 0);
        write_st_file(DIRL_KDA);

        Opts ok = base(DIRL_KDA);
        ok.s("codebook", "mad");
        RadEncoding ek{};
        int mk = 0, cbk = 0, stkk = 0;
        int64_t rk = 0, ck = 0;

        /* 1. 2-way attn_fg encode/import/decode parity + suh/suh.1 + rate mismatch */
        check(enc_i("blk.0.attn_fg.weight", 256, 128, ok, &ek) == RAD_OK &&
              ktqi_encoding_read(&ek, &mk, &cbk, &stkk, &rk, &ck) == RAD_OK &&
              mk == 56 && cbk == KTQI_CB_MAD && stkk == 1 && rk == 256 && ck == 128,
              "ktqi ling kda: 2-way attn_fg encodes (stacked K3.5)");
        std::vector<std::vector<char>> pfg;
        check(quant_i(ek, "blk.0.attn_fg.weight", 256, 128, ok, &pfg) == RAD_OK &&
              pfg.size() == 5 && pfg[KTQI_PLANE_SUH1].size() == 256,
              "ktqi ling kda: 2-way attn_fg imports with suh + suh.1");
        uint16_t s0 = 0, s1 = 0;
        std::memcpy(&s0, pfg[KTQI_PLANE_SUH].data() + 2 * 5, 2);
        std::memcpy(&s1, pfg[KTQI_PLANE_SUH1].data() + 2 * 5, 2);
        check(s0 == 0x3C00 + 5 && s1 == 0x3C00 + 64 + 5,
              "ktqi ling kda: attn_fg keeps f_proj.suh and g_proj.suh distinct");
        KtqiView vfg{};
        vfg.rows = 256; vfg.cols = 128; vfg.m = 56; vfg.cb = KTQI_CB_MAD;
        vfg.record = reinterpret_cast<const uint32_t*>(pfg[KTQI_PLANE_RECORD].data());
        vfg.suh = reinterpret_cast<const uint16_t*>(pfg[KTQI_PLANE_SUH].data());
        vfg.svh = reinterpret_cast<const uint16_t*>(pfg[KTQI_PLANE_SVH].data());
        vfg.suh1 = reinterpret_cast<const uint16_t*>(pfg[KTQI_PLANE_SUH1].data());
        std::vector<float> got_fg_what((size_t)256 * 128);
        const auto ref_f = what_from_source(tr_l0_f, 128, 128, 56, KTQI_CB_MAD);
        const auto ref_g = what_from_source(tr_l0_g, 128, 128, 56, KTQI_CB_MAD);
        check(ktqi_decode_what_rows(&vfg, 0, 256, got_fg_what.data()) == 0 &&
              std::vector<float>(got_fg_what.begin(), got_fg_what.begin() + 128 * 128) == ref_f &&
              std::vector<float>(got_fg_what.begin() + 128 * 128, got_fg_what.end()) == ref_g,
              "ktqi ling kda: attn_fg W_hat = f_proj then g_proj rows");
        std::vector<const void*> cp_fg;
        for (auto& p : pfg) cp_fg.push_back(p.data());
        RadQuantWeight w_fg = weight("blk.0.attn_fg.weight", 256, 128);
        std::vector<float> dec_fg((size_t)256 * 128), ref_fg((size_t)256 * 128);
        check(QI->decode(&ek, &w_fg, cp_fg.data(), 0, 256, dec_fg.data()) == RAD_OK &&
              ktqi_decode_rows(&vfg, 0, 256, ref_fg.data()) == 0 && dec_fg == ref_fg,
              "ktqi ling kda: attn_fg decode hook matches oracle bit-for-bit");
        check(enc_i("blk.1.attn_fg.weight", 256, 128, ok, &ek) == RAD_E_DTYPE,
              "ktqi ling kda: attn_fg rate mismatch returns E_DTYPE");

        /* 2. 3-way attn_qkvfg concatenation (matching suh) */
        check(enc_i("blk.2.attn_qkvfg.weight", 640, 128, ok, &ek) == RAD_OK &&
              ktqi_encoding_read(&ek, &mk, &cbk, &stkk, &rk, &ck) == RAD_OK &&
              mk == 64 && cbk == KTQI_CB_MAD && !stkk && rk == 640 && ck == 128 &&
              ek.n_planes == 4,
              "ktqi ling kda: 3-way attn_qkvfg encodes (plain K4, single suh)");
        std::vector<std::vector<char>> pqf;
        check(quant_i(ek, "blk.2.attn_qkvfg.weight", 640, 128, ok, &pqf) == RAD_OK &&
              pqf.size() == 4,
              "ktqi ling kda: 3-way attn_qkvfg imports");
        KtqiView vqf{};
        vqf.rows = 640; vqf.cols = 128; vqf.m = 64; vqf.cb = KTQI_CB_MAD;
        vqf.record = reinterpret_cast<const uint32_t*>(pqf[KTQI_PLANE_RECORD].data());
        vqf.suh = reinterpret_cast<const uint16_t*>(pqf[KTQI_PLANE_SUH].data());
        vqf.svh = reinterpret_cast<const uint16_t*>(pqf[KTQI_PLANE_SVH].data());
        std::vector<float> got_qf_what((size_t)640 * 128);
        const auto ref_2qkv = what_from_source(tr_l2_qkv, 128, 384, 64, KTQI_CB_MAD);
        const auto ref_2f   = what_from_source(tr_l2_f,   128, 128, 64, KTQI_CB_MAD);
        const auto ref_2g   = what_from_source(tr_l2_g,   128, 128, 64, KTQI_CB_MAD);
        check(ktqi_decode_what_rows(&vqf, 0, 640, got_qf_what.data()) == 0 &&
              std::vector<float>(got_qf_what.begin(), got_qf_what.begin() + 384 * 128) == ref_2qkv &&
              std::vector<float>(got_qf_what.begin() + 384 * 128, got_qf_what.begin() + 512 * 128) == ref_2f &&
              std::vector<float>(got_qf_what.begin() + 512 * 128, got_qf_what.end()) == ref_2g,
              "ktqi ling kda: attn_qkvfg W_hat = qkv_proj then f_proj then g_proj");
        std::vector<const void*> cp_qf;
        for (auto& p : pqf) cp_qf.push_back(p.data());
        RadQuantWeight w_qf = weight("blk.2.attn_qkvfg.weight", 640, 128);
        std::vector<float> dec_qf((size_t)640 * 128), ref_qf((size_t)640 * 128);
        check(QI->decode(&ek, &w_qf, cp_qf.data(), 0, 640, dec_qf.data()) == RAD_OK &&
              ktqi_decode_rows(&vqf, 0, 640, ref_qf.data()) == 0 && dec_qf == ref_qf,
              "ktqi ling kda: attn_qkvfg decode hook matches oracle bit-for-bit");
        check(enc_i("blk.2.attn_qkvfg.weight", 256, 128, ok, &ek) == RAD_E_SHAPE,
              "ktqi ling kda: attn_qkvfg non-5*128 rows returns E_SHAPE");

        /* 3. 3-way direct attention.qkvfg_proj */
        check(enc_i("blk.3.attn_qkvfg.weight", 640, 128, ok, &ek) == RAD_OK &&
              ktqi_encoding_read(&ek, &mk, &cbk, &stkk, &rk, &ck) == RAD_OK &&
              mk == 64 && !stkk && rk == 640 && ck == 128,
              "ktqi ling kda: direct attention.qkvfg_proj encodes");
        std::vector<std::vector<char>> pqfd;
        check(quant_i(ek, "blk.3.attn_qkvfg.weight", 640, 128, ok, &pqfd) == RAD_OK,
              "ktqi ling kda: direct attention.qkvfg_proj imports");
        KtqiView vqfd{};
        vqfd.rows = 640; vqfd.cols = 128; vqfd.m = 64; vqfd.cb = KTQI_CB_MAD;
        vqfd.record = reinterpret_cast<const uint32_t*>(pqfd[KTQI_PLANE_RECORD].data());
        std::vector<float> got_qfd((size_t)640 * 128);
        check(ktqi_decode_what_rows(&vqfd, 0, 640, got_qfd.data()) == 0 &&
              got_qfd == what_from_source(tr_l3_all, 128, 640, 64, KTQI_CB_MAD),
              "ktqi ling kda: direct attention.qkvfg_proj W_hat matches source tiles");

        /* 4. 3-way divergent suh refusal */
        check(enc_i("blk.4.attn_qkvfg.weight", 640, 128, ok, &ek) == RAD_OK,
              "ktqi ling kda: divergent suh passes encoding probe");
        std::vector<std::vector<char>> pqf_bad;
        check(quant_i(ek, "blk.4.attn_qkvfg.weight", 640, 128, ok, &pqf_bad) == RAD_E_DTYPE,
              "ktqi ling kda: divergent suh refused in quantize with E_DTYPE");
    }
    /* Test strict_stamp=1 on an unstamped level and 65536-state mad LUT bit-identity. */
    {
        std::remove((DIRI + "/stamp.json").c_str());
        Opts os = base(DIRI);
        os.s("codebook", "mad").s("strict_stamp", "1");
        RadEncoding es;
        check(enc_i("blk.0.ffn_down.weight", 128, 256, os, &es) == RAD_E_DTYPE,
              "ktqi: strict_stamp=1 refuses an unstamped source");
        Opts obad = base(DIRI);
        obad.s("codebook", "mad").s("strict_stamp", "2");
        check(enc_i("blk.0.ffn_down.weight", 128, 256, obad, &es) == RAD_E_INVAL,
              "ktqi: strict_stamp=2 is refused");
        Opts ol = base(DIRL);
        ol.s("codebook", "mad").s("strict_stamp", "1");
        check(enc_i("blk.0.attn_q.weight", 128, 128, ol, &es) == RAD_OK,
              "ktqi: strict_stamp=1 accepts a stamped source");
        const float s4 = 4.0f * ktq_half_to_float(0x1EEE);
        int lut_bad = 0;
        for (uint32_t s = 0; s < 65536u; ++s) {
            const uint16_t want = ktq_half_from_double((double)((float)ktqi_codebook_q(s, KTQI_CB_MAD) * s4));
            if (ktqi_codebook_value(s, KTQI_CB_MAD) != want) ++lut_bad;
        }
        check(lut_bad == 0, "ktqi: uint16_t[65536] mad LUT matches formula bit-for-bit across all 65536 states");
    }
    /* Hardening: null planes, missing suh.1, signed row0+rows overflow, and concurrent quant/decode. */
    {
        Opts ol = base(DIRL);
        ol.s("codebook", "mad");
        RadEncoding e_stacked;
        check(enc_i("blk.2.ffn_gate_up_exps.0.weight", 512, 128, ol, &e_stacked) == RAD_OK,
              "ktqi hardening: stacked encoding");
        std::vector<std::vector<char>> pl;
        check(quant_i(e_stacked, "blk.2.ffn_gate_up_exps.0.weight", 512, 128, ol, &pl) == RAD_OK,
              "ktqi hardening: stacked quantize");
        std::vector<float> out(512 * 128, 0.0f);
        RadQuantWeight qw{};
        qw.name = "blk.2.ffn_gate_up_exps.0.weight";
        qw.rows = 512;
        qw.cols = 128;
        qw.rank = 2;
        check(QI->decode(&e_stacked, &qw, nullptr, 0, 128, out.data()) == RAD_E_INVAL,
              "ktqi hardening: decode rejects null planes");
        const void* bad_suh1[5] = { pl[0].data(), pl[1].data(), pl[2].data(), pl[3].data(), nullptr };
        check(QI->decode(&e_stacked, &qw, bad_suh1, 0, 128, out.data()) == RAD_E_INVAL,
              "ktqi hardening: stacked decode rejects missing suh.1");
        const void* good_pl[5] = { pl[0].data(), pl[1].data(), pl[2].data(), pl[3].data(), pl[4].data() };
        check(QI->decode(&e_stacked, &qw, good_pl, INT64_MAX, 1, out.data()) == RAD_E_SHAPE,
              "ktqi hardening: decode rejects signed row0+rows overflow");
        check(QI->decode(&e_stacked, &qw, good_pl, 0, 512, out.data()) == RAD_OK,
              "ktqi hardening: stacked decode succeeds");

        std::vector<std::thread> threads;
        int bad_mt = 0;
        for (int t = 0; t < 4; ++t) {
            threads.emplace_back([&]() {
                for (int iter = 0; iter < 8; ++iter) {
                    RadEncoding et;
                    std::vector<std::vector<char>> plt;
                    std::vector<float> out_t(512 * 128, 0.0f);
                    if (enc_i("blk.2.ffn_gate_up_exps.0.weight", 512, 128, ol, &et) != RAD_OK ||
                        quant_i(et, "blk.2.ffn_gate_up_exps.0.weight", 512, 128, ol, &plt) != RAD_OK) {
                        __atomic_fetch_add(&bad_mt, 1, __ATOMIC_RELAXED);
                        return;
                    }
                    const void* p5[5] = { plt[0].data(), plt[1].data(), plt[2].data(), plt[3].data(), plt[4].data() };
                    if (QI->decode(&et, &qw, p5, 0, 512, out_t.data()) != RAD_OK || out_t != out) {
                        __atomic_fetch_add(&bad_mt, 1, __ATOMIC_RELAXED);
                        return;
                    }
                }
            });
        }
        for (auto& th : threads) th.join();
        check(bad_mt == 0, "ktqi hardening: 4-thread concurrent quantize + decode matches reference");
    }
}

/* ------------------------------------------------------------------ ktqi, Nemotron-H */

std::string DIRNH_A, DIRNH_B, DIRNH_HR16;
std::vector<std::string> DIRNH_BAD;

/* Full-matrix ktqi decode of [row_lo, row_lo + n) from an exllamav3 trellis [k/16, n_src/16, m]. */
std::vector<float> decode_full_slice_ref(const std::vector<char>& tr, int k, int n_src, int m,
                                         int64_t row_lo, int64_t n) {
    const int kt = k / 16, nt = n_src / 16, tw = m / 2, rw = kt * tw;
    std::vector<uint32_t> rec((size_t)nt * rw);
    for (int tn = 0; tn < nt; ++tn)
        for (int tk = 0; tk < kt; ++tk)
            std::memcpy(rec.data() + (size_t)tn * rw + tk * tw,
                        tr.data() + ((size_t)tk * nt + tn) * (size_t)tw * 4, (size_t)tw * 4);
    std::vector<uint16_t> suh((size_t)k), svh((size_t)n_src);
    for (int i = 0; i < k; ++i) suh[(size_t)i] = (uint16_t)(0x3C00 + (i % 64));
    for (int i = 0; i < n_src; ++i) svh[(size_t)i] = (uint16_t)(0x3C00 - (i % 32));
    KtqiView v{};
    v.rows = n_src; v.cols = k; v.m = m; v.cb = KTQI_CB_MAD;
    v.record = rec.data();
    v.suh = suh.data();
    v.svh = svh.data();
    std::vector<float> out((size_t)n * k);
    check(ktqi_decode_rows(&v, row_lo, n, out.data()) == 0,
          "ktqi nemotronh: reference full in_proj decode succeeds");
    return out;
}

void test_ktqi_nemotronh() {
    /* 1. Config parsing error paths (`llm_config`, `layers_block_type`, null fallback). */
    const char* bad_cfgs[] = {
        "{ \"quantization_config\": { \"quant_method\": \"ktq\" }, \"llm_config\": { \"num_hidden_layers\": 0 } }",
        "{ \"quantization_config\": { \"quant_method\": \"ktq\" }, \"llm_config\": {} }",
        "{ \"quantization_config\": { \"quant_method\": \"ktq\" }, \"llm_config\": { \"layers_block_type\": [] } }",
        "{ \"quantization_config\": { \"quant_method\": \"ktq\" }, \"llm_config\": { \"layers_block_type\": [\"mamba\", \"\"] } }",
        "{ \"quantization_config\": { \"quant_method\": \"ktq\" }, \"llm_config\": { \"layers_block_type\": [\"mamba\", 7] } }",
    };
    for (size_t i = 0; i < sizeof(bad_cfgs) / sizeof(bad_cfgs[0]); ++i) {
        std::string bd = make_dir_raw(bad_cfgs[i], "[{\"stamp\": \"nh\", \"args\": {\"codebook\": \"mad\"}}]");
        st_all.clear(); st_off = 0;
        proj_i("language_model.lm_head", 128, 128, 32, 900 + (uint32_t)i);
        write_st_file(bd);
        DIRNH_BAD.push_back(bd);
        Opts ob = base(bd);
        ob.s("codebook", "mad");
        RadEncoding eb;
        check(enc_i("output.weight", 128, 128, ob, &eb) == RAD_E_FORMAT,
              "ktqi nemotronh: malformed config / layers_block_type refused");
    }

    /* 2. Fixture A: llm_config + null text_config/num_hidden_layers + layers_block_type (4 layers),
     * config-derived mamba_* dims (Wa=128, xbc=256, dt=128 -> in_proj 512x128), split Mamba on
     * layer 3, Attention on layer 1, Latent MoE on layers 0 & 2 (heterogeneous F=128 vs F=256). */
    const char* cfg_a =
        "{ \"quantization_config\": { \"quant_method\": \"ktq\" }, "
        "\"text_config\": null, \"num_hidden_layers\": null, "
        "\"llm_config\": { "
        "  \"num_hidden_layers\": null, "
        "  \"layers_block_type\": [\"moe\", \"attention\", \"moe\", \"mamba\"], "
        "  \"mamba_num_heads\": 128, \"mamba_head_dim\": 1, \"n_groups\": 4, \"ssm_state_size\": 16 "
        "} }";
    DIRNH_A = make_dir_raw(cfg_a, "[{\"stamp\": \"nh\", \"args\": {\"codebook\": \"mad\"}}]");
    proj_i("language_model.backbone.embeddings", 128, 256, 64, 1001);
    proj_i("language_model.lm_head", 128, 256, 64, 1002);
    /* Layer 0: Latent MoE (F=128, K3=48), plus fused in_proj on layer 0 to test slice + bad bias/svh */
    proj_i("language_model.backbone.layers.0.mixer.fc1_latent_proj", 128, 128, 48, 1003);
    proj_i("language_model.backbone.layers.0.mixer.fc2_latent_proj", 128, 128, 48, 1004);
    proj_i("language_model.backbone.layers.0.mixer.shared_experts.up_proj", 128, 256, 48, 1005);
    proj_i("language_model.backbone.layers.0.mixer.shared_experts.down_proj", 256, 128, 48, 1006);
    std::vector<char> tr_nh_up0 = proj_i("language_model.backbone.layers.0.mixer.experts.0.up_proj", 128, 128, 48, 1007);
    proj_i("language_model.backbone.layers.0.mixer.experts.0.down_proj", 128, 128, 48, 1008);
    std::vector<char> tr_nh_inproj = proj_i("language_model.backbone.layers.0.mixer.in_proj", 128, 512, 36, 1009);
    proj_i("language_model.backbone.layers.0.mixer.out_proj", 128, 128, 36, 1010);
    /* Layer 1: Attention (bare q/k/v/o_proj) */
    proj_i("language_model.backbone.layers.1.mixer.q_proj", 128, 128, 64, 1011);
    proj_i("language_model.backbone.layers.1.mixer.k_proj", 128, 128, 64, 1012);
    proj_i("language_model.backbone.layers.1.mixer.v_proj", 128, 128, 64, 1013);
    proj_i("language_model.backbone.layers.1.mixer.o_proj", 128, 128, 64, 1014);
    /* Layer 2: Heterogeneous Latent MoE (F=256, K4=64) */
    proj_i("language_model.backbone.layers.2.mixer.experts.1.up_proj", 128, 256, 64, 1015);
    proj_i("language_model.backbone.layers.2.mixer.experts.1.down_proj", 256, 128, 64, 1016);
    /* Layer 3: Direct split Mamba-2 (in_proj_z, in_proj_xbc, in_proj_dt, out_proj) */
    proj_i("language_model.backbone.layers.3.mixer.in_proj_z", 128, 128, 40, 1017);
    proj_i("language_model.backbone.layers.3.mixer.in_proj_xbc", 128, 256, 40, 1018);
    proj_i("language_model.backbone.layers.3.mixer.in_proj_dt", 128, 128, 40, 1019);
    proj_i("language_model.backbone.layers.3.mixer.out_proj", 128, 128, 40, 1020);
    write_st_file(DIRNH_A);

    Opts o = base(DIRNH_A);
    o.s("codebook", "mad");
    RadEncoding e;
    int m = 0, cb = 0, stk = 0;
    int64_t r = 0, c = 0;

    /* Embeddings & head */
    check(enc_i("token_embd.weight", 256, 128, o, &e) == RAD_OK &&
          ktqi_encoding_read(&e, &m, &cb, &stk, &r, &c) == RAD_OK && m == 64 && !stk,
          "ktqi nemotronh: language_model.backbone.embeddings resolves");
    check(enc_i("output.weight", 256, 128, o, &e) == RAD_OK &&
          ktqi_encoding_read(&e, &m, &cb, &stk, &r, &c) == RAD_OK && m == 64 && !stk,
          "ktqi nemotronh: language_model.lm_head resolves (natural)");

    /* Attention (bare q/k/v/o_proj) */
    check(enc_i("blk.1.attn_q.weight", 128, 128, o, &e) == RAD_OK, "ktqi nemotronh: attn_q");
    check(enc_i("blk.1.attn_k.weight", 128, 128, o, &e) == RAD_OK, "ktqi nemotronh: attn_k");
    check(enc_i("blk.1.attn_v.weight", 128, 128, o, &e) == RAD_OK, "ktqi nemotronh: attn_v");
    check(enc_i("blk.1.attn_output.weight", 128, 128, o, &e) == RAD_OK, "ktqi nemotronh: attn_output");
    check(enc_i("blk.1.attn_o.weight", 128, 128, o, &e) == RAD_OK, "ktqi nemotronh: attn_o");

    /* Direct split Mamba-2 (layer 3) */
    check(enc_i("blk.3.ssm_in_z.weight", 128, 128, o, &e) == RAD_OK, "ktqi nemotronh: split ssm_in_z");
    check(enc_i("blk.3.ssm_in_xbc.weight", 256, 128, o, &e) == RAD_OK, "ktqi nemotronh: split ssm_in_xbc");
    check(enc_i("blk.3.ssm_dt.weight", 128, 128, o, &e) == RAD_OK, "ktqi nemotronh: split ssm_dt");
    check(enc_i("blk.3.ssm_out.weight", 128, 128, o, &e) == RAD_OK, "ktqi nemotronh: ssm_out");

    /* Fused in_proj slicing (layer 0, config-derived Wa=128, xbc=256, dt=128) + bit-exact decode */
    struct { const char* name; int64_t row_lo; int64_t rows; } slices_a[] = {
        { "blk.0.ssm_in_z.weight", 0, 128 },
        { "blk.0.ssm_in_xbc.weight", 128, 256 },
        { "blk.0.ssm_dt.weight", 384, 128 },
    };
    for (const auto& sl : slices_a) {
        check(enc_i(sl.name, sl.rows, 128, o, &e) == RAD_OK &&
              ktqi_encoding_read(&e, &m, &cb, &stk, &r, &c) == RAD_OK && m == 36 && !stk &&
              r == sl.rows && c == 128,
              "ktqi nemotronh: fused in_proj slice encodes");
        std::vector<std::vector<char>> pl;
        check(quant_i(e, sl.name, sl.rows, 128, o, &pl) == RAD_OK,
              "ktqi nemotronh: fused in_proj slice imports");
        std::vector<const void*> cp;
        for (auto& p : pl) cp.push_back(p.data());
        RadQuantWeight qw = weight(sl.name, sl.rows, 128);
        std::vector<float> got((size_t)sl.rows * 128);
        check(QI->decode(&e, &qw, cp.data(), 0, sl.rows, got.data()) == RAD_OK,
              "ktqi nemotronh: fused in_proj slice decodes");
        const auto want = decode_full_slice_ref(tr_nh_inproj, 128, 512, 36, sl.row_lo, sl.rows);
        check(got == want, "ktqi nemotronh: slice decode matches full in_proj decode bit-for-bit");
    }

    /* Slice refusals on Fixture A */
    check(enc_i("blk.0.ssm_in_z.weight", 256, 128, o, &e) == RAD_E_SHAPE,
          "ktqi nemotronh: wrong mamba_wa row count refused (E_SHAPE)");
    check(enc_i("blk.0.ssm_dt.weight", 256, 128, o, &e) == RAD_E_SHAPE,
          "ktqi nemotronh: out-of-bounds in_proj slice refused (E_SHAPE)");
    Opts or16 = base(DIRNH_A);
    or16.s("codebook", "mad").s("rows", "r16");
    check(enc_i("blk.0.ssm_in_z.weight", 128, 128, or16, &e) == RAD_E_UNSUPPORTED,
          "ktqi nemotronh: rows=r16 on sliced in_proj refused (E_UNSUPPORTED)");

    /* Latent MoE & shared expert & heterogeneous block_configs */
    check(enc_i("blk.0.ffn_latent_in.weight", 128, 128, o, &e) == RAD_OK, "ktqi nemotronh: ffn_latent_in");
    check(enc_i("blk.0.ffn_latent_out.weight", 128, 128, o, &e) == RAD_OK, "ktqi nemotronh: ffn_latent_out");
    check(enc_i("blk.0.ffn_up_shexp.weight", 256, 128, o, &e) == RAD_OK, "ktqi nemotronh: ffn_up_shexp");
    check(enc_i("blk.0.ffn_down_shexp.weight", 128, 256, o, &e) == RAD_OK, "ktqi nemotronh: ffn_down_shexp");

    check(enc_i("blk.0.ffn_up_exps.0.weight", 128, 128, o, &e) == RAD_OK &&
          ktqi_encoding_read(&e, &m, &cb, &stk, &r, &c) == RAD_OK &&
          m == 48 && !stk && e.n_planes == 4,
          "ktqi nemotronh: ungated ffn_up_exps.0 has 4 planes (no suh.1)");
    {
        std::vector<std::vector<char>> pu;
        check(quant_i(e, "blk.0.ffn_up_exps.0.weight", 128, 128, o, &pu) == RAD_OK && pu.size() == 4,
              "ktqi nemotronh: ungated ffn_up_exps.0 imports 4 planes");
        KtqiView v{};
        v.rows = 128; v.cols = 128; v.m = 48; v.cb = KTQI_CB_MAD;
        v.record = reinterpret_cast<const uint32_t*>(pu[KTQI_PLANE_RECORD].data());
        std::vector<float> got((size_t)128 * 128);
        check(ktqi_decode_what_rows(&v, 0, 128, got.data()) == 0 &&
              got == what_from_source(tr_nh_up0, 128, 128, 48, KTQI_CB_MAD),
              "ktqi nemotronh: ungated ffn_up_exps.0 W_hat matches up_proj");
    }
    check(enc_i("blk.0.ffn_up_exps.0.weight", 128, 128, or16, &e) == RAD_E_UNSUPPORTED,
          "ktqi nemotronh: rows=r16 on ungated expert refused");
    check(enc_i("blk.0.ffn_down_exps.0.weight", 128, 128, o, &e) == RAD_OK,
          "ktqi nemotronh: ffn_down_exps.0 layer 0 (F=128, K3)");
    check(enc_i("blk.2.ffn_up_exps.1.weight", 256, 128, o, &e) == RAD_OK &&
          ktqi_encoding_read(&e, &m, &cb, &stk, &r, &c) == RAD_OK && m == 64 && !stk,
          "ktqi nemotronh: heterogeneous layer 2 ffn_up_exps.1 (F=256, K4)");
    check(enc_i("blk.2.ffn_down_exps.1.weight", 128, 256, o, &e) == RAD_OK &&
          ktqi_encoding_read(&e, &m, &cb, &stk, &r, &c) == RAD_OK && m == 64 && !stk,
          "ktqi nemotronh: heterogeneous layer 2 ffn_down_exps.1 (F=256, K4)");
    check(enc_i("blk.0.ffn_gate_up_exps.0.weight", 256, 128, o, &e) == RAD_E_NOTFOUND,
          "ktqi nemotronh: ffn_gate_up_exps returns E_NOTFOUND on ungated Nemotron-H");
    check(enc_i("blk.5.attn_q.weight", 128, 128, o, &e) == RAD_E_NOTFOUND,
          "ktqi nemotronh: layer 5 past n_layers returns E_NOTFOUND");

    /* 3. Fixture B: omitted mamba_* dims (default 74B-A9B offsets: 18560 rows -> 8192, 10240, 128) */
    const char* cfg_b =
        "{ \"quantization_config\": { \"quant_method\": \"ktq\" }, "
        "\"llm_config\": { \"layers_block_type\": [\"mamba\"] } }";
    DIRNH_B = make_dir_raw(cfg_b, "[{\"stamp\": \"nhb\", \"args\": {\"codebook\": \"mad\"}}]");
    std::vector<char> tr_74 = proj_i("language_model.backbone.layers.0.mixer.in_proj", 128, 18560, 4, 2001);
    write_st_file(DIRNH_B);
    Opts ob = base(DIRNH_B);
    ob.s("codebook", "mad");
    struct { const char* name; int64_t row_lo; int64_t rows; } slices_b[] = {
        { "blk.0.ssm_in_z.weight", 0, 8192 },
        { "blk.0.ssm_in_xbc.weight", 8192, 10240 },
        { "blk.0.ssm_dt.weight", 18432, 128 },
    };
    for (const auto& sl : slices_b) {
        check(enc_i(sl.name, sl.rows, 128, ob, &e) == RAD_OK,
              "ktqi nemotronh: default 74B-A9B slice encodes");
        std::vector<std::vector<char>> pl;
        check(quant_i(e, sl.name, sl.rows, 128, ob, &pl) == RAD_OK,
              "ktqi nemotronh: default 74B-A9B slice imports");
        std::vector<const void*> cp;
        for (auto& p : pl) cp.push_back(p.data());
        RadQuantWeight qw = weight(sl.name, sl.rows, 128);
        std::vector<float> got((size_t)sl.rows * 128);
        check(QI->decode(&e, &qw, cp.data(), 0, sl.rows, got.data()) == RAD_OK,
              "ktqi nemotronh: default 74B-A9B slice decodes");
        const auto want = decode_full_slice_ref(tr_74, 128, 18560, 4, sl.row_lo, sl.rows);
        check(got == want, "ktqi nemotronh: default 74B-A9B slice matches full in_proj decode");
    }

    /* 4. language_model.lm_head with rows=r16 */
    {
        const int64_t N = 256, K = 128;
        std::vector<int64_t> r16(N);
        for (int64_t s = 0; s < N; ++s) r16[(size_t)s] = ktqi_r16_row(s, N);
        DIRNH_HR16 = make_dir_raw(cfg_b, nullptr);
        {
            std::string save = DIR; DIR = DIRNH_HR16;
            put_str("stamp.json", "[{\"stamp\": \"h\", \"args\": {\"codebook\": \"mad\", \"head_perm\": \"" + DIRNH_HR16 + "/R16.npy\"}}]");
            put_npy_i64(DIRNH_HR16 + "/R16.npy", r16);
            DIR = save;
        }
        proj_i("language_model.lm_head", K, N, 64, 3001);
        write_st_file(DIRNH_HR16);
        Opts oh = base(DIRNH_HR16);
        oh.s("codebook", "mad").s("rows", "r16");
        check(enc_i("output.weight", N, K, oh, &e) == RAD_OK &&
              !std::strcmp(e.transform, "mad/h128/k4/r16"),
              "ktqi nemotronh: language_model.lm_head encodes with rows=r16");
        std::vector<std::vector<char>> ph;
        check(quant_i(e, "output.weight", N, K, oh, &ph) == RAD_OK,
              "ktqi nemotronh: language_model.lm_head imports with rows=r16");
        std::remove((DIRNH_HR16 + "/R16.npy").c_str());
    }

    /* 5. Refusal fixtures: .bias on in_proj, mismatched .svh length, non-128-aligned row_lo */
    {
        std::string dbias = make_dir_raw(cfg_a, "[{\"stamp\": \"nh\", \"args\": {\"codebook\": \"mad\"}}]");
        proj_i("language_model.backbone.layers.0.mixer.in_proj", 128, 512, 36, 4001);
        std::vector<int16_t> bias(512, 0);
        st_num("language_model.backbone.layers.0.mixer.in_proj.bias", "F16", {512}, bias);
        write_st_file(dbias);
        DIRNH_BAD.push_back(dbias);
        Opts ob1 = base(dbias);
        ob1.s("codebook", "mad");
        check(enc_i("blk.0.ssm_in_z.weight", 128, 128, ob1, &e) == RAD_OK,
              "ktqi nemotronh: bias check runs in quantize");
        std::vector<std::vector<char>> plb;
        check(quant_i(e, "blk.0.ssm_in_z.weight", 128, 128, ob1, &plb) == RAD_E_UNSUPPORTED,
              "ktqi nemotronh: .bias on in_proj refused (E_UNSUPPORTED)");
    }
    {
        std::string dsvh = make_dir_raw(cfg_a, "[{\"stamp\": \"nh\", \"args\": {\"codebook\": \"mad\"}}]");
        std::vector<char> tr((size_t)(128 / 16) * (512 / 16) * 36 * 2, 0);
        st_tensor("language_model.backbone.layers.0.mixer.in_proj.trellis", "I16", {8, 32, 36}, tr);
        std::vector<int16_t> suh(128, 0x3C00), svh(256, 0x3C00);   /* wrong svh length 256 != 512 */
        st_num("language_model.backbone.layers.0.mixer.in_proj.suh", "F16", {128}, suh);
        st_num("language_model.backbone.layers.0.mixer.in_proj.svh", "F16", {256}, svh);
        write_st_file(dsvh);
        DIRNH_BAD.push_back(dsvh);
        Opts ob2 = base(dsvh);
        ob2.s("codebook", "mad");
        check(enc_i("blk.0.ssm_in_z.weight", 128, 128, ob2, &e) == RAD_OK,
              "ktqi nemotronh: mismatched svh encodes before quantize");
        std::vector<std::vector<char>> pls;
        check(quant_i(e, "blk.0.ssm_in_z.weight", 128, 128, ob2, &pls) == RAD_E_SHAPE,
              "ktqi nemotronh: mismatched .svh length on in_proj refused (E_SHAPE)");
    }
    {
        const char* cfg_unalign =
            "{ \"quantization_config\": { \"quant_method\": \"ktq\" }, "
            "\"llm_config\": { \"layers_block_type\": [\"mamba\"], "
            "  \"mamba_num_heads\": 128, \"mamba_head_dim\": 1, \"n_groups\": 3, \"ssm_state_size\": 16 } }";
        std::string du = make_dir_raw(cfg_unalign, "[{\"stamp\": \"nh\", \"args\": {\"codebook\": \"mad\"}}]");
        proj_i("language_model.backbone.layers.0.mixer.in_proj", 128, 512, 36, 4002);
        write_st_file(du);
        DIRNH_BAD.push_back(du);
        Opts ob3 = base(du);
        ob3.s("codebook", "mad");
        /* Wa=128, xbc=224 -> dt row_lo=352 (not % 128) */
        check(enc_i("blk.0.ssm_dt.weight", 128, 128, ob3, &e) == RAD_E_SHAPE,
              "ktqi nemotronh: non-128-aligned row_lo refused (E_SHAPE)");
    }
}

/* ------------------------------------------------------------------ ktqi, Ricursive */

std::string DIRRIC;

void write_st_named(const std::string& dir, const std::string& filename,
                    const std::vector<std::string>& tensor_names,
                    std::vector<std::pair<std::string, std::string>>* weight_map) {
    std::string h = "{\"__metadata__\": {\"format\": \"pt\"}";
    for (auto& t : st_all) h += "," + t.header;
    h += "}";
    std::string body(8, (char)0);
    for (int i = 0; i < 8; ++i) body[i] = (char)((uint64_t)h.size() >> (8 * i));
    body += h;
    for (auto& t : st_all) body.append(t.data.data(), t.data.size());
    std::string save = DIR; DIR = dir;
    put(filename, body.data(), body.size());
    DIR = save;
    for (const auto& tn : tensor_names) weight_map->push_back({ tn, filename });
    st_all.clear();
    st_off = 0;
}

std::vector<char> proj_i_ric(const std::string& base, int k, int n, int m, uint32_t seed,
                             std::vector<std::string>* names) {
    std::vector<char> tr = proj_i(base, k, n, m, seed);
    names->push_back(base + ".trellis");
    names->push_back(base + ".suh");
    names->push_back(base + ".svh");
    return tr;
}

void test_ktqi_ricursive() {
    const char* cfg =
        "{ \"architectures\": [\"RicursiveForCausalLM\"], "
        "\"model_type\": \"ricursive\", "
        "\"quantization_config\": { \"quant_method\": \"ktq\" }, "
        "\"num_hidden_layers\": 2 }";
    const char* stamp =
        "[{\"stamp\": \"ric\", \"args\": {\"codebook\": \"mad\", "
        "\"mad_a\": 13649739, \"mad_b\": 625341585}}]";
    DIRRIC = make_dir_raw(cfg, stamp);

    std::vector<std::pair<std::string, std::string>> wmap;
    std::vector<std::string> sh;

    /* Layer 0 in q-L00.safetensors (includes self_attn.g_proj and mixed fractional rates). */
    std::vector<char> tr_q = proj_i_ric("model.layers.0.self_attn.q_proj", 128, 256, 40, 5001, &sh);
    proj_i_ric("model.layers.0.self_attn.k_proj", 128, 128, 40, 5002, &sh);
    proj_i_ric("model.layers.0.self_attn.v_proj", 128, 128, 50, 5003, &sh);
    std::vector<char> tr_g = proj_i_ric("model.layers.0.self_attn.g_proj", 128, 256, 40, 5004, &sh);
    proj_i_ric("model.layers.0.self_attn.o_proj", 256, 128, 50, 5005, &sh);
    std::vector<char> tr_mg = proj_i_ric("model.layers.0.mlp.gate_proj", 128, 256, 48, 5006, &sh);
    std::vector<char> tr_mu = proj_i_ric("model.layers.0.mlp.up_proj", 128, 256, 48, 5007, &sh);
    proj_i_ric("model.layers.0.mlp.down_proj", 256, 128, 64, 5008, &sh);
    write_st_named(DIRRIC, "q-L00.safetensors", sh, &wmap);
    sh.clear();

    /* Layer 1 in q-L01.safetensors. */
    proj_i_ric("model.layers.1.self_attn.q_proj", 128, 256, 40, 5011, &sh);
    proj_i_ric("model.layers.1.self_attn.k_proj", 128, 128, 40, 5012, &sh);
    proj_i_ric("model.layers.1.self_attn.v_proj", 128, 128, 50, 5013, &sh);
    proj_i_ric("model.layers.1.self_attn.g_proj", 128, 256, 40, 5014, &sh);
    proj_i_ric("model.layers.1.self_attn.o_proj", 256, 128, 50, 5015, &sh);
    proj_i_ric("model.layers.1.mlp.gate_proj", 128, 256, 48, 5016, &sh);
    proj_i_ric("model.layers.1.mlp.up_proj", 128, 256, 48, 5017, &sh);
    proj_i_ric("model.layers.1.mlp.down_proj", 256, 128, 64, 5018, &sh);
    write_st_named(DIRRIC, "q-L01.safetensors", sh, &wmap);
    sh.clear();

    /* Head in q-head.safetensors (natural rows, K6 m=96). */
    std::vector<char> tr_hd = proj_i_ric("lm_head", 128, 256, 96, 5020, &sh);
    write_st_named(DIRRIC, "q-head.safetensors", sh, &wmap);
    sh.clear();

    /* Write model.safetensors.index.json. */
    std::string idx = "{\"metadata\": {}, \"weight_map\": {";
    for (size_t i = 0; i < wmap.size(); ++i) {
        if (i) idx += ",";
        idx += "\"" + wmap[i].first + "\": \"" + wmap[i].second + "\"";
    }
    idx += "}}";
    {
        std::string save = DIR; DIR = DIRRIC;
        put_str("model.safetensors.index.json", idx);
        DIR = save;
    }

    Opts o = base(DIRRIC);
    o.s("codebook", "mad");
    RadEncoding e;
    int m = 0, cb = 0, stk = 0;
    int64_t r = 0, c = 0;

    auto check_proj = [&](const char* wname, int64_t rows, int64_t cols, int want_m, int want_stk) {
        check(enc_i(wname, rows, cols, o, &e) == RAD_OK &&
              ktqi_encoding_read(&e, &m, &cb, &stk, &r, &c) == RAD_OK &&
              m == want_m && cb == KTQI_CB_MAD && stk == want_stk && r == rows && c == cols,
              (std::string("ktqi ricursive: encode ") + wname).c_str());
        std::vector<std::vector<char>> pl;
        check(quant_i(e, wname, rows, cols, o, &pl) == RAD_OK,
              (std::string("ktqi ricursive: quantize ") + wname).c_str());
        std::vector<const void*> cp;
        for (auto& p : pl) cp.push_back(p.data());
        RadQuantWeight qw = weight(wname, rows, cols);
        std::vector<float> out((size_t)rows * (size_t)cols, 0.0f);
        check(QI->decode(&e, &qw, cp.data(), 0, rows, out.data()) == RAD_OK,
              (std::string("ktqi ricursive: decode ") + wname).c_str());
        return pl;
    };

    /* Verify attn_gate and attn_g alias map to self_attn.g_proj and decode identically. */
    auto pl_gate = check_proj("blk.0.attn_gate.weight", 256, 128, 40, 0);
    auto pl_g    = check_proj("blk.0.attn_g.weight",    256, 128, 40, 0);
    check(pl_gate == pl_g, "ktqi ricursive: attn_gate and attn_g produce identical planes");
    {
        KtqiView v{};
        v.rows = 256; v.cols = 128; v.m = 40; v.cb = KTQI_CB_MAD;
        v.record = reinterpret_cast<const uint32_t*>(pl_gate[KTQI_PLANE_RECORD].data());
        std::vector<float> got((size_t)256 * 128);
        check(ktqi_decode_what_rows(&v, 0, 256, got.data()) == 0 &&
              got == what_from_source(tr_g, 128, 256, 40, KTQI_CB_MAD),
              "ktqi ricursive: attn_gate W_hat matches self_attn.g_proj");
    }

    check_proj("blk.0.attn_q.weight", 256, 128, 40, 0);
    check_proj("blk.0.attn_k.weight", 128, 128, 40, 0);
    check_proj("blk.0.attn_v.weight", 128, 128, 50, 0);
    check_proj("blk.0.attn_output.weight", 128, 256, 50, 0);
    auto pl_gu = check_proj("blk.0.ffn_gate_up.weight", 512, 128, 48, 1);
    {
        KtqiView v{};
        v.rows = 256; v.cols = 128; v.m = 48; v.cb = KTQI_CB_MAD;
        v.record = reinterpret_cast<const uint32_t*>(pl_gu[KTQI_PLANE_RECORD].data());
        std::vector<float> got((size_t)256 * 128);
        check(ktqi_decode_what_rows(&v, 0, 256, got.data()) == 0 &&
              got == what_from_source(tr_mg, 128, 256, 48, KTQI_CB_MAD),
              "ktqi ricursive: ffn_gate_up first half matches mlp.gate_proj");
    }
    check_proj("blk.0.ffn_down.weight", 128, 256, 64, 0);
    check_proj("blk.1.attn_gate.weight", 256, 128, 40, 0);
    auto pl_hd = check_proj("output.weight", 256, 128, 96, 0);
    {
        KtqiView v{};
        v.rows = 256; v.cols = 128; v.m = 96; v.cb = KTQI_CB_MAD;
        v.record = reinterpret_cast<const uint32_t*>(pl_hd[KTQI_PLANE_RECORD].data());
        std::vector<float> got((size_t)256 * 128);
        check(ktqi_decode_what_rows(&v, 0, 256, got.data()) == 0 &&
              got == what_from_source(tr_hd, 128, 256, 96, KTQI_CB_MAD),
              "ktqi ricursive: output.weight W_hat matches natural lm_head");
    }

    /* Head with rows=r16 under Ricursive layout (replicate-16 row order + head_perm stamp). */
    {
        const int64_t HN = 256, HK = 128;
        std::vector<int64_t> r16_perm(HN);
        for (int64_t s = 0; s < HN; ++s) r16_perm[s] = ktqi_r16_row(s, HN);
        std::string dir_r16 = make_temp_dir();
        DIRNH_BAD.push_back(dir_r16);
        std::string save = DIR;
        DIR = dir_r16;
        put_str("config.json", cfg);
        put_str("stamp.json",
                "[{\"stamp\": \"h\", \"args\": {\"codebook\": \"mad\", \"head_perm\": \"" +
                    dir_r16 + "/R16.npy\"}}]");
        put_npy_i64(dir_r16 + "/R16.npy", r16_perm);
        std::vector<std::pair<std::string, std::string>> wmap_r16;
        std::vector<std::string> sh_r16;
        proj_i_ric("lm_head", HK, HN, 96, 5021, &sh_r16);
        write_st_named(dir_r16, "q-head.safetensors", sh_r16, &wmap_r16);
        std::string idx_r16 = "{\"metadata\": {}, \"weight_map\": {";
        for (size_t i = 0; i < wmap_r16.size(); ++i) {
            if (i) idx_r16 += ",";
            idx_r16 += "\"" + wmap_r16[i].first + "\": \"" + wmap_r16[i].second + "\"";
        }
        idx_r16 += "}}";
        put_str("model.safetensors.index.json", idx_r16);
        DIR = save;

        Opts or16 = base(dir_r16);
        or16.s("codebook", "mad").s("rows", "r16");
        RadEncoding er16{};
        int mr = 0, cbr = 0, stkr = 0, is_r16 = 0;
        int64_t rr = 0, cr = 0;
        check(enc_i("output.weight", HN, HK, or16, &er16) == RAD_OK &&
              ktqi_encoding_read_r16(&er16, &mr, &cbr, &stkr, &rr, &cr, &is_r16) == RAD_OK &&
              mr == 96 && cbr == KTQI_CB_MAD && stkr == 0 && rr == HN && cr == HK && is_r16 == 1,
              "ktqi ricursive: output.weight rows=r16 encoding");
        std::vector<std::vector<char>> pl_r16;
        check(quant_i(er16, "output.weight", HN, HK, or16, &pl_r16) == RAD_OK,
              "ktqi ricursive: output.weight rows=r16 quantize");
        KtqiView vr16{};
        vr16.rows = HN; vr16.cols = HK; vr16.m = 96; vr16.cb = KTQI_CB_MAD;
        vr16.record = reinterpret_cast<const uint32_t*>(pl_r16[KTQI_PLANE_RECORD].data());
        vr16.suh    = reinterpret_cast<const uint16_t*>(pl_r16[KTQI_PLANE_SUH].data());
        vr16.svh    = reinterpret_cast<const uint16_t*>(pl_r16[KTQI_PLANE_SVH].data());
        std::vector<float> stored((size_t)HN * HK), logical((size_t)HN * HK);
        check(ktqi_decode_rows(&vr16, 0, HN, stored.data()) == 0,
              "ktqi ricursive: output.weight rows=r16 stored rows decode");
        std::vector<const void*> cp;
        for (auto& p : pl_r16) cp.push_back(p.data());
        RadQuantWeight qw = weight("output.weight", HN, HK);
        check(QI->decode(&er16, &qw, cp.data(), 0, HN, logical.data()) == RAD_OK,
              "ktqi ricursive: output.weight rows=r16 decode hook");
        bool r16_ok = true;
        for (int64_t s = 0; s < HN; ++s) {
            if (std::memcmp(&logical[(size_t)ktqi_r16_row(s, HN) * HK],
                            &stored[(size_t)s * HK], (size_t)HK * sizeof(float)) != 0) {
                r16_ok = false;
                break;
            }
        }
        check(r16_ok, "ktqi ricursive: output.weight rows=r16 logical matches stored permutation");
    }

    /* Non-KTQ weights are declined with RAD_E_UNSUPPORTED; out-of-range layer is RAD_E_NOTFOUND. */
    check(enc_i("blk.0.attn_valres_lambda", 128, 128, o, &e) == RAD_E_UNSUPPORTED,
          "ktqi ricursive: attn_valres_lambda declined");
    check(enc_i("blk.0.attn_post_norm.weight", 128, 128, o, &e) == RAD_E_UNSUPPORTED,
          "ktqi ricursive: attn_post_norm declined");
    check(enc_i("blk.0.ffn_post_norm.weight", 128, 128, o, &e) == RAD_E_UNSUPPORTED,
          "ktqi ricursive: ffn_post_norm declined");
    check(enc_i("dflash.fc.weight", 128, 256, o, &e) == RAD_E_UNSUPPORTED,
          "ktqi ricursive: dflash.fc declined");
    check(enc_i("blk.2.attn_gate.weight", 256, 128, o, &e) == RAD_E_NOTFOUND,
          "ktqi ricursive: layer 2 past n_layers returns E_NOTFOUND");
    (void)tr_q;
    (void)tr_mu;
}

void test_m1_quant_and_src_hardening() {
    /* 1. token_embd.weight resolves model.embed_tokens (standard HF / Ricursive layout) */
    std::string dir_emb = make_dir_raw(
        "{ \"quantization_config\": { \"quant_method\": \"ktq\" }, \"num_hidden_layers\": 1 }",
        "[{\"stamp\": \"e\", \"args\": {\"codebook\": \"mad\"}}]");
    std::vector<char> tr_emb = proj_i("model.embed_tokens", 128, 256, 64, 6001);
    write_st_file(dir_emb);
    DIRNH_BAD.push_back(dir_emb);
    {
        Opts oe = base(dir_emb);
        oe.s("codebook", "mad");
        RadEncoding e{};
        int m = 0, cb = 0, stk = 0;
        int64_t r = 0, c = 0;
        check(enc_i("token_embd.weight", 256, 128, oe, &e) == RAD_OK &&
              ktqi_encoding_read(&e, &m, &cb, &stk, &r, &c) == RAD_OK &&
              m == 64 && cb == KTQI_CB_MAD && !stk && r == 256 && c == 128,
              "ktqi m1: model.embed_tokens resolves for token_embd.weight");
        std::vector<std::vector<char>> pl;
        check(quant_i(e, "token_embd.weight", 256, 128, oe, &pl) == RAD_OK,
              "ktqi m1: model.embed_tokens quantizes");
        std::vector<const void*> cp;
        for (auto& p : pl) cp.push_back(p.data());
        RadQuantWeight qw = weight("token_embd.weight", 256, 128);
        std::vector<float> out((size_t)256 * 128, 0.0f);
        check(QI->decode(&e, &qw, cp.data(), 0, 256, out.data()) == RAD_OK,
              "ktqi m1: model.embed_tokens decodes");
        KtqiView v{};
        v.rows = 256; v.cols = 128; v.m = 64; v.cb = KTQI_CB_MAD;
        v.record = reinterpret_cast<const uint32_t*>(pl[KTQI_PLANE_RECORD].data());
        std::vector<float> got_what((size_t)256 * 128);
        check(ktqi_decode_what_rows(&v, 0, 256, got_what.data()) == 0 &&
              got_what == what_from_source(tr_emb, 128, 256, 64, KTQI_CB_MAD),
              "ktqi m1: model.embed_tokens W_hat matches source tiles");

        /* decode_i: (rows == 0, out == nullptr) returns RAD_OK consistently for non-R16 and R16 */
        check(QI->decode(&e, &qw, cp.data(), 0, 0, nullptr) == RAD_OK,
              "ktqi m1: non-R16 decode_i(rows=0, out=nullptr) returns RAD_OK");
        check(QI->decode(&e, &qw, cp.data(), 0, 16, nullptr) == RAD_E_INVAL,
              "ktqi m1: non-R16 decode_i(rows>0, out=nullptr) returns RAD_E_INVAL");

        RadEncoding er16{};
        check(ktqi_encoding_make_r16(64, KTQI_CB_MAD, 0, 256, 128, &er16) == RAD_OK,
              "ktqi m1: make r16 encoding");
        check(QI->decode(&er16, &qw, cp.data(), 0, 0, nullptr) == RAD_OK,
              "ktqi m1: R16 decode_i(rows=0, out=nullptr) returns RAD_OK");
        check(QI->decode(&er16, &qw, cp.data(), 0, 16, nullptr) == RAD_E_INVAL,
              "ktqi m1: R16 decode_i(rows>0, out=nullptr) returns RAD_E_INVAL");

        /* encoding_i null safety */
        check(QI->encoding(oe.data(), oe.n(), nullptr, &e) == RAD_E_INVAL,
              "ktqi m1: encoding_i rejects null weight");
        check(QI->encoding(oe.data(), oe.n(), &qw, nullptr) == RAD_E_INVAL,
              "ktqi m1: encoding_i rejects null out");
    }

    /* 2. stamp_num rejects leading whitespace */
    {
        std::string dir_ws = make_dir_raw(
            "{ \"quantization_config\": { \"quant_method\": \"ktq\" }, \"num_hidden_layers\": 1 }",
            "[{\"stamp\": \"ws\", \"args\": {\"codebook\": \"mad\", \"mad_a\": \" 13649739\", \"mad_b\": 625341585}}]");
        proj_i("lm_head", 128, 128, 32, 6002);
        write_st_file(dir_ws);
        DIRNH_BAD.push_back(dir_ws);
        Opts ow = base(dir_ws);
        ow.s("codebook", "mad");
        RadEncoding ew{};
        check(enc_i("output.weight", 128, 128, ow, &ew) == RAD_E_DTYPE,
              "ktqi m1: stamp_num rejects leading whitespace");
    }

    /* 2b. Dual-compat: legacy quant_method "exl3" in config.json is accepted identically to "ktq" */
    {
        std::string dir_leg = make_dir_raw(
            "{ \"quantization_config\": { \"quant_method\": \"exl3\" }, \"num_hidden_layers\": 1 }",
            "[{\"stamp\": \"leg\", \"args\": {\"codebook\": \"mad\"}}]");
        proj_i("lm_head", 128, 128, 32, 6003);
        write_st_file(dir_leg);
        DIRNH_BAD.push_back(dir_leg);
        Opts ol = base(dir_leg);
        ol.s("codebook", "mad");
        RadEncoding el{};
        check(enc_i("output.weight", 128, 128, ol, &el) == RAD_OK,
              "ktqi dual-compat: legacy quant_method='exl3' in config.json accepted");
    }

    /* 3. ktq_src: reject "", ".", ".." in weight_map, and reject 2D/0D .npy shapes */
    for (const char* bad_sh : { "", ".", ".." }) {
        std::string dir_wm = make_dir_raw(
            "{ \"quantization_config\": { \"quant_method\": \"ktq\" }, \"num_hidden_layers\": 1 }",
            "[{\"stamp\": \"wm\", \"args\": {\"codebook\": \"mad\"}}]");
        std::string save = DIR; DIR = dir_wm;
        put_str("model.safetensors.index.json",
                std::string("{\"weight_map\": {\"lm_head.trellis\": \"") + bad_sh + "\"}}");
        DIR = save;
        DIRNH_BAD.push_back(dir_wm);
        Opts owm = base(dir_wm);
        owm.s("codebook", "mad");
        RadEncoding ewm{};
        check(enc_i("output.weight", 128, 128, owm, &ewm) == RAD_E_FORMAT,
              "ktqi m1: weight_map rejects empty/dot/dotdot filenames");
    }
    {
        std::string dir_2d = make_dir_raw(
            "{ \"quantization_config\": { \"quant_method\": \"ktq\" }, \"num_hidden_layers\": 1 }",
            nullptr);
        std::string save = DIR; DIR = dir_2d;
        put_str("stamp.json", "[{\"stamp\": \"h\", \"args\": {\"codebook\": \"mad\", \"head_perm\": \"" + dir_2d + "/R16.npy\"}}]");
        std::string d = "{'descr': '<i8', 'fortran_order': False, 'shape': (16, 16), }";
        while ((10 + d.size() + 1) % 64) d += ' ';
        d += '\n';
        std::string f = std::string("\x93NUMPY\x01\x00", 8);
        f += (char)(d.size() & 0xFF); f += (char)(d.size() >> 8);
        f += d;
        std::vector<int64_t> vals(256, 0);
        for (int64_t i = 0; i < 256; ++i) vals[(size_t)i] = ktqi_r16_row(i, 256);
        f.append(reinterpret_cast<const char*>(vals.data()), vals.size() * 8);
        put("R16.npy", f.data(), f.size());
        DIR = save;
        proj_i("lm_head", 128, 256, 64, 6003);
        write_st_file(dir_2d);
        DIRNH_BAD.push_back(dir_2d);
        Opts o2d = base(dir_2d);
        o2d.s("codebook", "mad").s("rows", "r16");
        RadEncoding e2d{};
        check(enc_i("output.weight", 256, 128, o2d, &e2d) == RAD_E_DTYPE,
              "ktqi m1: parse_npy_i64_bytes rejects 2D shape");
    }
}

void test_m7_ple_token_embd() {
    std::string dir_ple = make_dir_raw(
        "{ \"quantization_config\": { \"quant_method\": \"ktq\" }, \"text_config\": { \"num_hidden_layers\": 1 } }",
        "[{\"stamp\": \"p\", \"args\": {\"codebook\": \"mad\"}}]");
    std::vector<char> tr_ple = proj_i("model.language_model.embed_tokens_per_layer", 256, 128, 64, 7001);
    write_st_file(dir_ple);
    DIRNH_BAD.push_back(dir_ple);

    Opts op = base(dir_ple);
    op.s("codebook", "mad");
    RadEncoding e{};
    int m = 0, cb = 0, stk = 0;
    int64_t r = 0, c = 0;
    check(enc_i("ple_token_embd.weight", 128, 256, op, &e) == RAD_OK &&
          ktqi_encoding_read(&e, &m, &cb, &stk, &r, &c) == RAD_OK &&
          m == 64 && cb == KTQI_CB_MAD && !stk && r == 128 && c == 256,
          "ktqi m7: ple_token_embd.weight resolves model.language_model.embed_tokens_per_layer");

    std::vector<std::vector<char>> pl;
    check(quant_i(e, "ple_token_embd.weight", 128, 256, op, &pl) == RAD_OK,
          "ktqi m7: ple_token_embd.weight quantizes");

    std::vector<const void*> cp;
    for (auto& p : pl) cp.push_back(p.data());
    RadQuantWeight qw = weight("ple_token_embd.weight", 128, 256);
    std::vector<float> out((size_t)128 * 256, 0.0f);
    check(QI->decode(&e, &qw, cp.data(), 0, 128, out.data()) == RAD_OK,
          "ktqi m7: ple_token_embd.weight decodes");

    KtqiView v{};
    v.rows = 128; v.cols = 256; v.m = 64; v.cb = KTQI_CB_MAD;
    v.record = reinterpret_cast<const uint32_t*>(pl[KTQI_PLANE_RECORD].data());
    std::vector<float> got_what((size_t)128 * 256);
    check(ktqi_decode_what_rows(&v, 0, 128, got_what.data()) == 0 &&
          got_what == what_from_source(tr_ple, 256, 128, 64, KTQI_CB_MAD),
          "ktqi m7: ple_token_embd.weight W_hat matches source tiles");

    Opts missing = base(DIRI);
    missing.s("codebook", "mad");
    check(enc_i("ple_token_embd.weight", 128, 256, missing, &e) == RAD_E_NOTFOUND,
          "ktqi m7: missing ple_token_embd.weight returns RAD_E_NOTFOUND");
}

void test_gemma4_ple_and_mtp_stems() {
    std::string dir = make_dir_raw(
        "{ \"quantization_config\": { \"quant_method\": \"ktq\" }, \"text_config\": { \"num_hidden_layers\": 1 } }",
        "[{\"stamp\": \"p\", \"args\": {\"codebook\": \"mad\"}}]");
    std::vector<char> tr_pg = proj_i("model.language_model.layers.0.per_layer_input_gate", 256, 128, 64, 7101);
    std::vector<char> tr_pp = proj_i("model.language_model.layers.0.per_layer_projection", 128, 256, 64, 7102);
    std::vector<char> tr_mp = proj_i("model.language_model.per_layer_model_projection", 256, 128, 48, 7103);
    std::vector<char> tr_mg = proj_i("mtp.layers.0.mlp.gate_proj", 256, 128, 64, 7104);
    std::vector<char> tr_mu = proj_i("mtp.layers.0.mlp.up_proj", 256, 128, 64, 7105);
    write_st_file(dir);
    DIRNH_BAD.push_back(dir);

    Opts op = base(dir);
    op.s("codebook", "mad");

    struct Case {
        const char* wname;
        int64_t rows;
        int64_t cols;
        int want_m;
        const std::vector<char>* src;
        const char* label;
    } cases[] = {
        { "blk.0.ple_gate.weight", 128, 256, 64, &tr_pg, "gemma4 ple_gate" },
        { "blk.0.ple_proj.weight", 256, 128, 64, &tr_pp, "gemma4 ple_proj" },
        { "ple_model_proj.weight", 128, 256, 48, &tr_mp, "gemma4 ple_model_proj" },
        { "mtp.mlp_gate.weight",   128, 256, 64, &tr_mg, "mtp mlp_gate" },
        { "mtp.mlp_up.weight",     128, 256, 64, &tr_mu, "mtp mlp_up" },
    };

    for (const auto& c : cases) {
        RadEncoding e{};
        int m = 0, cb = 0, stk = 0;
        int64_t r = 0, col = 0;
        check(enc_i(c.wname, c.rows, c.cols, op, &e) == RAD_OK &&
              ktqi_encoding_read(&e, &m, &cb, &stk, &r, &col) == RAD_OK &&
              m == c.want_m && cb == KTQI_CB_MAD && !stk && r == c.rows && col == c.cols,
              (std::string("ktqi: ") + c.label + " encodes").c_str());

        std::vector<std::vector<char>> pl;
        check(quant_i(e, c.wname, c.rows, c.cols, op, &pl) == RAD_OK,
              (std::string("ktqi: ") + c.label + " quantizes").c_str());

        KtqiView v{};
        v.rows = c.rows; v.cols = c.cols; v.m = c.want_m; v.cb = KTQI_CB_MAD;
        v.record = reinterpret_cast<const uint32_t*>(pl[KTQI_PLANE_RECORD].data());
        std::vector<float> got((size_t)(c.rows * c.cols));
        check(ktqi_decode_what_rows(&v, 0, c.rows, got.data()) == 0 &&
              got == what_from_source(*c.src, c.cols, c.rows, c.want_m, KTQI_CB_MAD),
              (std::string("ktqi: ") + c.label + " W_hat matches source tiles").c_str());
    }

    Opts missing = base(DIRI);
    missing.s("codebook", "mad");
    RadEncoding e{};
    check(enc_i("ple_model_proj.weight", 128, 256, missing, &e) == RAD_E_NOTFOUND,
          "ktqi: missing ple_model_proj.weight returns RAD_E_NOTFOUND");
    check(enc_i("blk.0.ple_gate.weight", 128, 256, missing, &e) == RAD_E_NOTFOUND,
          "ktqi: missing blk.0.ple_gate.weight returns RAD_E_NOTFOUND");
    check(enc_i("mtp.mlp_gate.weight", 128, 256, missing, &e) == RAD_E_NOTFOUND,
          "ktqi: missing mtp.mlp_gate.weight returns RAD_E_NOTFOUND");
}

void test_language_model_layers_prefix() {
    std::string dir = make_dir_raw(
        "{ \"quantization_config\": { \"quant_method\": \"ktq\" }, \"text_config\": { \"num_hidden_layers\": 1 } }",
        "[{\"stamp\": \"p\", \"args\": {\"codebook\": \"mad\"}}]");
    std::vector<char> tr_q = proj_i("language_model.layers.0.self_attn.q_proj", 128, 128, 96, 7201);
    std::vector<char> tr_g = proj_i("language_model.layers.0.mlp.gate_proj", 128, 128, 96, 7202);
    std::vector<char> tr_u = proj_i("language_model.layers.0.mlp.up_proj", 128, 128, 96, 7203);
    std::vector<char> tr_d = proj_i("language_model.layers.0.mlp.down_proj", 128, 128, 96, 7204);
    write_st_file(dir);
    DIRNH_BAD.push_back(dir);

    Opts op = base(dir);
    op.s("codebook", "mad");

    RadEncoding e{};
    int m = 0, cb = 0, stk = 0;
    int64_t r = 0, col = 0;
    check(enc_i("blk.0.attn_q.weight", 128, 128, op, &e) == RAD_OK &&
          ktqi_encoding_read(&e, &m, &cb, &stk, &r, &col) == RAD_OK &&
          m == 96 && cb == KTQI_CB_MAD && !stk && r == 128 && col == 128,
          "ktqi: language_model.layers.0 attn_q encodes");
    std::vector<std::vector<char>> pl;
    check(quant_i(e, "blk.0.attn_q.weight", 128, 128, op, &pl) == RAD_OK,
          "ktqi: language_model.layers.0 attn_q quantizes");

    check(enc_i("blk.0.ffn_gate_up.weight", 256, 128, op, &e) == RAD_OK &&
          ktqi_encoding_read(&e, &m, &cb, &stk, &r, &col) == RAD_OK &&
          m == 96 && cb == KTQI_CB_MAD && stk && r == 256 && col == 128,
          "ktqi: language_model.layers.0 stacked ffn_gate_up encodes");
    check(quant_i(e, "blk.0.ffn_gate_up.weight", 256, 128, op, &pl) == RAD_OK,
          "ktqi: language_model.layers.0 stacked ffn_gate_up quantizes");

    check(enc_i("blk.0.ffn_down.weight", 128, 128, op, &e) == RAD_OK &&
          ktqi_encoding_read(&e, &m, &cb, &stk, &r, &col) == RAD_OK &&
          m == 96 && cb == KTQI_CB_MAD && !stk && r == 128 && col == 128,
          "ktqi: language_model.layers.0 ffn_down encodes");
    (void)tr_q; (void)tr_g; (void)tr_u; (void)tr_d;
}

void test_ktq_hpack(const RadQuantizerInfo* qhp) {
    check(qhp && !std::strcmp(qhp->name, "ktq_hpack") && qhp->encoding && qhp->quantize &&
              qhp->decode && qhp->row_block,
          "ktq_hpack entry hooks present");
    const int64_t rows = 32, cols = 160;
    RadQuantWeight qw = weight("token_embd.weight", rows, cols);

    std::vector<float> src((size_t)(rows * cols));
    uint64_t rng = 0x9e3779b97f4a7c15ULL;
    auto next_u = [&]() -> float {
        uint64_t x = rng;
        x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
        rng = x;
        return (float)((x * 0x2545F4914F6CDD1DULL) >> 40) * (1.0f / 16777216.0f);
    };
    for (int64_t i = 0; i < rows * cols; ++i) {
        float u1 = next_u();
        if (u1 < 1e-6f) u1 = 1e-6f;
        float u2 = next_u();
        src[(size_t)i] = 0.03f * std::sqrt(-2.0f * std::log(u1)) * std::cos(6.283185307f * u2);
    }

    auto run_case = [&](const char* payload, const char* sc_dt, int64_t grp, double ratio,
                        float max_tol, bool expect_exact_bf16) {
        Opts op;
        op.s("payload", payload).s("scale", sc_dt).i("group", grp).f("ratio", ratio);
        RadEncoding enc{};
        check(qhp->encoding(op.data(), op.n(), &qw, &enc) == RAD_OK, "hpack encoding ok");
        check(rad_enc_valid(&enc) == 1, "hpack encoding passes stock rad_enc_valid");
        check(ktq_hpack_encoding_is(&enc), "hpack encoding scheme is ktq_hpack");
        check(qhp->row_block(op.data(), op.n(), &qw) == 0, "hpack row_block is 0");

        int64_t enc_cols = 0, scap = 0, sbc = 0;
        int has_sc = 0, gsc = 0;
        uint32_t sdt = 0;
        check(ktq_hpack_encoding_read(&enc, &enc_cols, &scap, &has_sc, &sdt, &sbc, &gsc) == RAD_OK,
              "hpack encoding_read ok");
        check(enc_cols == cols && scap > 0, "hpack encoding_read cols/cap ok");

        std::vector<uint8_t> hdr(KTQ_HPACK_HEADER_BYTES, 0);
        std::vector<uint64_t> off((size_t)rows, 0);
        std::vector<uint8_t> stm((size_t)scap, 0);
        std::vector<uint8_t> sc;
        if (has_sc) {
            const int64_t eb = (sdt == RAD_F32) ? 4 : 2;
            const int64_t nsc = gsc ? 1 : rows * (cols / (sbc ? sbc : cols));
            sc.assign((size_t)(nsc * eb), 0);
        }
        void* outs[4] = {};
        outs[KTQ_HPACK_PLANE_OFFSETS] = off.data();
        outs[KTQ_HPACK_PLANE_HEADER]  = hdr.data();
        outs[KTQ_HPACK_PLANE_STREAM]  = stm.data();
        outs[KTQ_HPACK_PLANE_SCALE]   = has_sc ? sc.data() : nullptr;
        const void* ins[4] = {};
        ins[KTQ_HPACK_PLANE_OFFSETS] = off.data();
        ins[KTQ_HPACK_PLANE_HEADER]  = hdr.data();
        ins[KTQ_HPACK_PLANE_STREAM]  = stm.data();
        ins[KTQ_HPACK_PLANE_SCALE]   = has_sc ? sc.data() : nullptr;
        const int qrc = qhp->quantize(op.data(), op.n(), &qw, src.data(), 0, rows, outs);
        check(qrc == RAD_OK, "hpack quantize ok");

        std::vector<float> dec((size_t)(rows * cols), 0.0f);
        const int drc = qhp->decode(&enc, nullptr, ins, 0, rows, dec.data());
        check(drc == RAD_OK, "hpack decode ok");

        /* Partial row range decode check */
        std::vector<float> dec_sub((size_t)(8 * cols), 0.0f);
        check(qhp->decode(&enc, nullptr, ins, 4, 8, dec_sub.data()) == RAD_OK,
              "hpack partial row decode ok");
        for (int64_t i = 0; i < 8 * cols; ++i) {
            check(dec_sub[(size_t)i] == dec[(size_t)(4 * cols + i)], "hpack sub-range matches full");
        }

        for (int64_t i = 0; i < rows * cols; ++i) {
            if (expect_exact_bf16) {
                const uint16_t want = ktq_hpack_f32_to_bf16(src[(size_t)i]);
                const uint16_t got = ktq_hpack_f32_to_bf16(dec[(size_t)i]);
                if (got != want) {
                    check(false, "hpack bf16 decode bit-exact");
                    break;
                }
            } else {
                if (std::fabs(dec[(size_t)i] - src[(size_t)i]) > max_tol) {
                    check(false, "hpack quant decode within tolerance");
                    break;
                }
            }
        }
    };

    run_case("i8", "bf16", 0, 0.0, 0.002f, false);
    run_case("i8", "f32", 32, 0.0, 0.002f, false);
    run_case("fp8_e4m3", "bf16", 0, 0.0, 0.01f, false);
    run_case("fp8_e4m3", "bf16", -1, 0.0, 0.01f, false);
    run_case("bf16", "bf16", 0, 0.0, 0.0f, true);

    /* Undersized ratio must refuse cleanly with RAD_E_NOMEM. */
    {
        Opts op;
        op.s("payload", "i8").s("scale", "bf16").i("group", 0).f("ratio", 0.05);
        RadEncoding enc{};
        check(qhp->encoding(op.data(), op.n(), &qw, &enc) == RAD_OK, "hpack tiny ratio encoding ok");
        int64_t scap = 0;
        check(ktq_hpack_encoding_read(&enc, nullptr, &scap, nullptr, nullptr, nullptr, nullptr) == RAD_OK,
              "hpack tiny ratio read ok");
        std::vector<uint8_t> hdr(KTQ_HPACK_HEADER_BYTES, 0);
        std::vector<uint64_t> off((size_t)rows, 0);
        std::vector<uint8_t> stm((size_t)scap, 0);
        std::vector<uint8_t> sc((size_t)(rows * 2), 0);
        void* outs[4] = {};
        outs[KTQ_HPACK_PLANE_OFFSETS] = off.data();
        outs[KTQ_HPACK_PLANE_HEADER]  = hdr.data();
        outs[KTQ_HPACK_PLANE_STREAM]  = stm.data();
        outs[KTQ_HPACK_PLANE_SCALE]   = sc.data();
        check(qhp->quantize(op.data(), op.n(), &qw, src.data(), 0, rows, outs) == RAD_E_NOMEM,
              "hpack undersized ratio refuses with RAD_E_NOMEM");
    }

    /* Unknown option key must refuse cleanly with RAD_E_INVAL. */
    {
        Opts op;
        op.s("payload", "i8").s("bogus", "1");
        RadEncoding enc{};
        check(qhp->encoding(op.data(), op.n(), &qw, &enc) == RAD_E_INVAL,
              "hpack unknown option refuses with RAD_E_INVAL");
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) { std::fprintf(stderr, "usage: ktqquant_test <ktqquant.so>\n"); return 2; }
    void* h = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!h) { std::fprintf(stderr, "dlopen: %s\n", dlerror()); return 2; }
    auto ver = (uint32_t (*)())dlsym(h, "rad_plugin_abi_version");
    auto lay = dlsym(h, "rad_plugin_abi_layout");
    auto inf = (const RadPluginInfo* (*)())dlsym(h, "rad_plugin_info");
    auto nq = (int (*)())dlsym(h, "rad_quant_count");
    auto at = (const RadQuantizerInfo* (*)(int))dlsym(h, "rad_quant_at");
    check(ver && lay && inf && nq && at, "the plugin's ABI entry points");
    check(ver() == RAD_ABI_VERSION, "the plugin's ABI matches this radiance");
    const RadPluginInfo* pi = inf();
    check(pi && pi->kind == RAD_PLUGIN_QUANT && !std::strcmp(pi->name, "ktqquant"), "it is the quant plugin");
    check(nq() == 3, "three quantiser entries (ktqi + legacy exl3i alias + ktq_hpack)");
    QI = at(0);
    check(QI && !std::strcmp(QI->name, "ktqi") && QI->decode, "rad_quant_at(0) is ktqi, with a decoder");
    const RadQuantizerInfo* q_leg = at(1);
    check(q_leg && !std::strcmp(q_leg->name, "exl3i") && q_leg->decode == QI->decode &&
              q_leg->encoding && q_leg->quantize && q_leg->row_block == QI->row_block,
          "rad_quant_at(1) is legacy exl3i alias forwarding to ktqi");
    const RadQuantizerInfo* q_hp = at(2);
    check(q_hp && !std::strcmp(q_hp->name, "ktq_hpack") && q_hp->decode,
          "rad_quant_at(2) is ktq_hpack, with a decoder");
    check(at(3) == nullptr, "no fourth quantiser");
    {
        /* Dual-read decode check: decode_i accepts legacy "exl3i" scheme identically to "ktqi" */
        RadEncoding e_leg{};
        check(ktqi_encoding_make(48, KTQI_CB_MAD, 0, 128, 128, &e_leg) == RAD_OK, "make dual-read enc");
        rad_enc_copy_str(e_leg.scheme, KTQI_LEGACY_SCHEME);
        std::vector<uint32_t> rec((size_t)(128 / 16 * ktqi_row_words(128, 48)), 0x13572468u);
        std::vector<uint16_t> suh(128, 0x3C00), svh(128, 0x3C00);
        const void* planes[4] = { nullptr, rec.data(), suh.data(), svh.data() };
        std::vector<float> out_k(128 * 128, 0.0f), out_l(128 * 128, 0.0f);
        RadEncoding e_ktq{};
        check(ktqi_encoding_make(48, KTQI_CB_MAD, 0, 128, 128, &e_ktq) == RAD_OK, "make ktqi enc");
        check(QI->decode(&e_ktq, nullptr, planes, 0, 128, out_k.data()) == RAD_OK, "decode ktqi");
        check(QI->decode(&e_leg, nullptr, planes, 0, 128, out_l.data()) == RAD_OK, "decode legacy exl3i");
        check(out_k == out_l, "decode legacy exl3i matches ktqi bit for bit");
    }

    test_ktqi();
    {
        /* Legacy exl3i alias forwards encoding/quantize identically to ktqi (with one-shot notice). */
        Opts op = base(DIRI);
        op.s("codebook", "mad");
        RadQuantWeight qw = weight("blk.0.ffn_down.weight", 128, 256);
        RadEncoding e_ktq{}, e_leg{};
        check(QI->encoding(op.data(), op.n(), &qw, &e_ktq) == RAD_OK &&
              q_leg->encoding(op.data(), op.n(), &qw, &e_leg) == RAD_OK &&
              std::memcmp(&e_ktq, &e_leg, sizeof e_ktq) == 0,
              "legacy exl3i alias encoding matches ktqi");
    }
    test_ktqi_mad();
    test_ktqi_moe();
    test_ktqi_moe_gemma4();
    test_ktqi_r16();
    test_ktqi_ling();
    test_ktqi_nemotronh();
    test_ktqi_ricursive();
    test_m1_quant_and_src_hardening();
    test_m7_ple_token_embd();
    test_gemma4_ple_and_mtp_stems();
    test_language_model_layers_prefix();
    test_ktq_hpack(q_hp);

    std::vector<std::string> cleanup = {
        DIRI, DIRMOE, DIRMOE_G4, DIRR, DIRR_BAD, DIRL, DIRL_KDA,
        DIRM[0], DIRM[1], DIRM[2], DIRM[3], DIRM[4], DIRM[5],
        DIRNH_A, DIRNH_B, DIRNH_HR16, DIRRIC
    };
    cleanup.insert(cleanup.end(), DIRNH_BAD.begin(), DIRNH_BAD.end());
    for (const std::string& d : cleanup) {
        if (d.empty()) continue;
        std::remove((d + "/config.json").c_str());
        std::remove((d + "/stamp.json").c_str());
        std::remove((d + "/model.safetensors").c_str());
        std::remove((d + "/model.safetensors.index.json").c_str());
        std::remove((d + "/q-L00.safetensors").c_str());
        std::remove((d + "/q-L01.safetensors").c_str());
        std::remove((d + "/q-head.safetensors").c_str());
        std::remove((d + "/R16.npy").c_str());
        ::rmdir(d.c_str());
    }
    std::fprintf(stderr, "%s: %d failure(s)\n", FAILS ? "FAIL" : "ok", FAILS);
    return FAILS ? 1 : 0;
}
