/* SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright 2026 keptn42 */
/* embed_packed_test.cpp -- host unit tests and microbenchmark for ktq_hpack and
 * embed_lookup_packed (Issue #326). */

#include "embed_packed.h"
#include "ktq_hpack.h"
#include "rad_encoding.h"
#include "rad_plugin.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define HP_CHECK(cond)                                                                             \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                   \
            std::abort();                                                                          \
        }                                                                                          \
    } while (0)

namespace {

/* Deterministic xorshift64* PRNG for reproducible tests and benchmarks. */
struct Rng {
    uint64_t s = 0x9e3779b97f4a7c15ULL;
    uint64_t next_u64() {
        uint64_t x = s;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        s = x;
        return x * 0x2545F4914F6CDD1DULL;
    }
    float uniform_f32() {
        return (float)(next_u64() >> 40) * (1.0f / 16777216.0f);
    }
    float gauss(float sigma) {
        /* Box-Muller with clamped u1. */
        float u1 = uniform_f32();
        if (u1 < 1e-7f) u1 = 1e-7f;
        float u2 = uniform_f32();
        return sigma * std::sqrt(-2.0f * std::log(u1)) * std::cos(6.283185307f * u2);
    }
};

static RadTensor make_t2(void* data, uint32_t dt, int64_t d0, int64_t d1, int64_t stride0 = -1) {
    RadTensor t{};
    t.data = data;
    t.dtype = dt;
    t.rank = 2;
    t.shape[0] = d0;
    t.shape[1] = d1;
    t.stride[1] = 1;
    t.stride[0] = stride0 > 0 ? stride0 : d1;
    return t;
}

static RadTensor make_t1(void* data, uint32_t dt, int64_t d0) {
    RadTensor t{};
    t.data = data;
    t.dtype = dt;
    t.rank = 1;
    t.shape[0] = d0;
    t.stride[0] = 1;
    return t;
}

static void fill_gaussian(std::vector<float>& w, int64_t rows, int64_t cols, float sigma, Rng& rng) {
    w.resize((size_t)(rows * cols));
    for (int64_t r = 0; r < rows; ++r) {
        const float rscale = 0.5f + 1.5f * rng.uniform_f32();
        for (int64_t c = 0; c < cols; ++c) {
            w[(size_t)(r * cols + c)] = rng.gauss(sigma * rscale);
        }
    }
}

struct PackedTable {
    int64_t rows = 0;
    int64_t cols = 0;
    uint32_t payload = 0;
    uint32_t scale_dtype = 0;
    int64_t group = 0;
    int64_t stream_cap = 0;
    int64_t stream_used = 0;
    std::vector<uint8_t>  header;
    std::vector<uint64_t> offsets;
    std::vector<uint8_t>  stream;
    std::vector<uint8_t>  scale;
    RadEncoding           enc{};
};

static int pack_table(const std::vector<float>& src, int64_t rows, int64_t cols,
                      uint32_t payload, uint32_t scale_dtype, int64_t group,
                      PackedTable* out, int64_t cap_override = 0) {
    out->rows = rows;
    out->cols = cols;
    out->payload = payload;
    out->scale_dtype = scale_dtype;
    out->group = group;
    const int64_t raw_bytes = rows * ktq_hpack_raw_row_bytes(payload, cols);
    out->stream_cap = cap_override > 0 ? cap_override : raw_bytes;
    out->header.assign(KTQ_HPACK_HEADER_BYTES, 0);
    out->offsets.assign((size_t)rows, 0);
    out->stream.assign((size_t)out->stream_cap, 0);

    void* sc_ptr = nullptr;
    if (payload != KTQ_HPACK_BF16) {
        const int64_t eb = (scale_dtype == RAD_F32) ? 4 : 2;
        if (payload == KTQ_HPACK_F8E4M3 && group < 0) {
            out->scale.assign((size_t)eb, 0);
        } else {
            const int64_t grp = (group <= 0) ? cols : group;
            const int64_t ng = cols / grp;
            out->scale.assign((size_t)(rows * ng * eb), 0);
        }
        sc_ptr = out->scale.data();
    } else {
        out->scale.clear();
    }

    const int rc = ktq_hpack_pack_f32(src.data(), rows, cols, payload, scale_dtype, group,
                                      out->header.data(), out->offsets.data(),
                                      out->stream.data(), out->stream_cap, sc_ptr,
                                      &out->stream_used);
    if (rc != RAD_OK) return rc;
    const int erc = ktq_hpack_encoding_make(rows, cols, payload, scale_dtype, group,
                                            out->stream_cap, &out->enc);
    HP_CHECK(erc == RAD_OK);
    HP_CHECK(rad_enc_valid(&out->enc) == 1);
    return RAD_OK;
}

static int run_launch(const PackedTable& pt, const std::vector<int32_t>& ids,
                      uint32_t out_dt, float mult, void* out_buf, int64_t out_stride = -1,
                      int64_t voff = 0, int world_size = 1) {
    const int64_t M = (int64_t)ids.size();
    std::vector<RadParam> ps;
    ps.push_back(RAD_INT("M", M));
    ps.push_back(RAD_INT("n_embd", pt.cols));
    ps.push_back(RAD_INT("n_vocab", pt.rows));
    if (pt.payload != KTQ_HPACK_BF16 && pt.group >= 0) {
        const int64_t grp = (pt.group == 0) ? pt.cols : pt.group;
        ps.push_back(RAD_INT("group", grp));
    }
    if (mult != 1.0f) ps.push_back(RAD_F64("mult", (double)mult));
    ps.push_back(RAD_STR("dtype", out_dt == RAD_F32 ? "f32" : "bf16"));
    if (voff != 0) ps.push_back(RAD_INT("vocab_offset", voff));

    RadTensor ts[EMBED_PACKED_N_OPD]{};
    ts[EMBED_PACKED_TOKENS]  = make_t1(const_cast<int32_t*>(ids.data()), RAD_I32, M);
    ts[EMBED_PACKED_HEADER]  = make_t2(const_cast<uint8_t*>(pt.header.data()), RAD_U8, 1,
                                       KTQ_HPACK_HEADER_BYTES);
    ts[EMBED_PACKED_OFFSETS] = make_t2(const_cast<uint64_t*>(pt.offsets.data()), RAD_I64,
                                       pt.rows, 1);
    ts[EMBED_PACKED_STREAM]  = make_t2(const_cast<uint8_t*>(pt.stream.data()), RAD_U8, 1,
                                       pt.stream_cap);
    if (pt.payload != KTQ_HPACK_BF16) {
        if (pt.payload == KTQ_HPACK_F8E4M3 && pt.group < 0) {
            ts[EMBED_PACKED_SCALE] = make_t2(const_cast<uint8_t*>(pt.scale.data()),
                                             pt.scale_dtype, 1, 1);
        } else {
            const int64_t grp = (pt.group <= 0) ? pt.cols : pt.group;
            ts[EMBED_PACKED_SCALE] = make_t2(const_cast<uint8_t*>(pt.scale.data()),
                                             pt.scale_dtype, pt.rows, pt.cols / grp);
        }
    }
    ts[EMBED_PACKED_X] = make_t2(out_buf, out_dt, M, pt.cols, out_stride);

    RadArgs a{};
    a.p = ps.data();
    a.n_p = (int)ps.size();
    a.t = ts;
    a.n_t = EMBED_PACKED_N_OPD;
    a.world_size = world_size;
    return embed_packed_host_launch(&a, nullptr);
}

static void test_edge_widths_and_payloads() {
    std::printf("[TEST] edge widths & payloads (i8, fp8_e4m3, bf16; bf16/f32 out & scale)...\n");
    Rng rng;
    const int64_t widths[] = { 1, 3, 4, 7, 15, 16, 31, 32, 96, 128, 160, 256, 512, 513, 1024, 4096 };
    for (int64_t cols : widths) {
        const int64_t rows = (cols >= 1024) ? 24 : 48;
        std::vector<float> src;
        fill_gaussian(src, rows, cols, 0.04f, rng);

        /* 1. Bit-exact BF16 lossless round-trip */
        {
            PackedTable pt;
            HP_CHECK(pack_table(src, rows, cols, KTQ_HPACK_BF16, 0, 0, &pt) == RAD_OK);
            std::vector<int32_t> ids((size_t)rows);
            for (int64_t r = 0; r < rows; ++r) ids[(size_t)r] = (int32_t)r;
            std::vector<uint16_t> out((size_t)(rows * cols), 0);
            HP_CHECK(run_launch(pt, ids, RAD_BF16, 1.0f, out.data()) == RAD_OK);
            for (int64_t i = 0; i < rows * cols; ++i) {
                const uint16_t want = ktq_hpack_f32_to_bf16(src[(size_t)i]);
                HP_CHECK(out[(size_t)i] == want);
            }
        }

        /* 2. Symmetric int8 per-row with BF16 and F32 scale */
        for (uint32_t sdt : { (uint32_t)RAD_BF16, (uint32_t)RAD_F32 }) {
            PackedTable pt;
            HP_CHECK(pack_table(src, rows, cols, KTQ_HPACK_I8, sdt, 0, &pt) == RAD_OK);
            std::vector<int32_t> ids = { 0, (int32_t)(rows - 1), (int32_t)(rows / 2) };
            std::vector<float> out_f32((size_t)(ids.size() * (size_t)cols), 0.0f);
            HP_CHECK(run_launch(pt, ids, RAD_F32, 1.0f, out_f32.data()) == RAD_OK);
            for (size_t m = 0; m < ids.size(); ++m) {
                const int64_t r = ids[m];
                float amax = 0.0f;
                for (int64_t c = 0; c < cols; ++c) {
                    amax = std::max(amax, std::fabs(src[(size_t)(r * cols + c)]));
                }
                const float tol = amax / 127.0f * 1.15f + 1e-4f;
                for (int64_t c = 0; c < cols; ++c) {
                    const float err = std::fabs(out_f32[m * (size_t)cols + (size_t)c] -
                                                src[(size_t)(r * cols + c)]);
                    HP_CHECK(err <= tol);
                }
            }
        }

        /* 3. FP8 E4M3 per-row and global scalar scale */
        for (int64_t grp : { (int64_t)0, (int64_t)-1 }) {
            PackedTable pt;
            HP_CHECK(pack_table(src, rows, cols, KTQ_HPACK_F8E4M3, RAD_BF16, grp, &pt) == RAD_OK);
            std::vector<int32_t> ids = { 0, (int32_t)(rows - 1) };
            std::vector<uint16_t> out_bf16((size_t)(ids.size() * (size_t)cols), 0);
            HP_CHECK(run_launch(pt, ids, RAD_BF16, 1.0f, out_bf16.data()) == RAD_OK);
            for (size_t m = 0; m < ids.size(); ++m) {
                const int64_t r = ids[m];
                float amax = 0.0f;
                for (int64_t c = 0; c < cols; ++c)
                    amax = std::max(amax, std::fabs(src[(size_t)(r * cols + c)]));
                const float tol = amax * 0.12f + 1e-3f;
                for (int64_t c = 0; c < cols; ++c) {
                    const float got = ktq_hpack_bf16_to_f32(out_bf16[m * (size_t)cols + (size_t)c]);
                    HP_CHECK(std::fabs(got - src[(size_t)(r * cols + c)]) <= tol);
                }
            }
        }
    }

    /* Grouped int8 (group=32 on cols=160) */
    {
        const int64_t rows = 32, cols = 160, grp = 32;
        std::vector<float> src;
        fill_gaussian(src, rows, cols, 0.05f, rng);
        PackedTable pt;
        HP_CHECK(pack_table(src, rows, cols, KTQ_HPACK_I8, RAD_BF16, grp, &pt) == RAD_OK);
        int64_t c_out = 0, scap_out = 0, sc_bc = 0;
        int has_sc = 0, gsc = 0;
        uint32_t sdt = 0;
        HP_CHECK(ktq_hpack_encoding_read(&pt.enc, &c_out, &scap_out, &has_sc, &sdt, &sc_bc, &gsc) == RAD_OK);
        HP_CHECK(c_out == cols && has_sc == 1 && sdt == RAD_BF16 && sc_bc == grp && gsc == 0);
        std::vector<int32_t> ids = { 3, 17, 31 };
        std::vector<float> out((size_t)(ids.size() * (size_t)cols), 0.0f);
        HP_CHECK(run_launch(pt, ids, RAD_F32, 1.0f, out.data()) == RAD_OK);
        for (size_t m = 0; m < ids.size(); ++m) {
            for (int64_t c = 0; c < cols; ++c) {
                HP_CHECK(std::fabs(out[m * (size_t)cols + (size_t)c] -
                                 src[(size_t)(ids[m] * cols + c)]) < 0.01f);
            }
        }
    }
    std::printf("  -> OK\n");
}

static void test_degenerate_and_error_cases() {
    std::printf("[TEST] degenerate inputs (zeros, constant, incompressible raw, skew, CRC, cap)...\n");
    Rng rng;

    /* All zeros (1 unique symbol) */
    {
        const int64_t rows = 16, cols = 640;
        std::vector<float> src((size_t)(rows * cols), 0.0f);
        PackedTable pt;
        HP_CHECK(pack_table(src, rows, cols, KTQ_HPACK_I8, RAD_BF16, 0, &pt) == RAD_OK);
        HP_CHECK(pt.stream_used < rows * cols / 4); /* 1 bit/elem => ~8x compression */
        std::vector<int32_t> ids = { 0, 7, 15 };
        std::vector<uint16_t> out((size_t)(ids.size() * (size_t)cols), 0x1234);
        HP_CHECK(run_launch(pt, ids, RAD_BF16, 1.0f, out.data()) == RAD_OK);
        for (uint16_t v : out) HP_CHECK(v == 0);
    }

    /* Constant non-zero BF16 */
    {
        const int64_t rows = 8, cols = 512;
        std::vector<float> src((size_t)(rows * cols), 1.25f);
        PackedTable pt;
        HP_CHECK(pack_table(src, rows, cols, KTQ_HPACK_BF16, 0, 0, &pt) == RAD_OK);
        const uint16_t want = ktq_hpack_f32_to_bf16(1.25f);
        std::vector<int32_t> ids = { 0, 3, 7 };
        std::vector<uint16_t> out((size_t)(ids.size() * (size_t)cols), 0);
        HP_CHECK(run_launch(pt, ids, RAD_BF16, 1.0f, out.data()) == RAD_OK);
        for (uint16_t v : out) HP_CHECK(v == want);
    }

    /* Uniform high-entropy incompressible rows -> raw fallback bit 63 must trigger & decode exact */
    {
        const int64_t rows = 16, cols = 512;
        std::vector<float> src((size_t)(rows * cols));
        for (int64_t i = 0; i < rows * cols; ++i) {
            const int8_t q = (int8_t)((int)(rng.next_u64() & 0xffu) - 128);
            src[(size_t)i] = (float)q / 127.0f;
        }
        PackedTable pt;
        HP_CHECK(pack_table(src, rows, cols, KTQ_HPACK_I8, RAD_F32, 0, &pt) == RAD_OK);
        int raw_count = 0;
        for (int64_t r = 0; r < rows; ++r) {
            if (pt.offsets[(size_t)r] & KTQ_HPACK_ROW_RAW_FLAG) ++raw_count;
        }
        HP_CHECK(raw_count > 0);
        std::vector<int32_t> ids((size_t)rows);
        for (int64_t r = 0; r < rows; ++r) ids[(size_t)r] = (int32_t)r;
        std::vector<float> out((size_t)(rows * cols), 0.0f);
        HP_CHECK(run_launch(pt, ids, RAD_F32, 1.0f, out.data()) == RAD_OK);
        for (int64_t i = 0; i < rows * cols; ++i) {
            HP_CHECK(std::fabs(out[(size_t)i] - src[(size_t)i]) < 0.015f);
        }
    }

    /* Heavy geometric skew forcing 12-bit length clamping */
    {
        uint64_t counts[256] = {};
        uint64_t c = 1;
        for (int s = 0; s < 32; ++s) {
            counts[s] = c;
            c *= 2;
        }
        uint8_t lens[256] = {};
        HP_CHECK(ktq_hpack_build_lengths(counts, KTQ_HPACK_MAX_BITS, lens) == RAD_OK);
        uint32_t kraft = 0;
        for (int s = 0; s < 256; ++s) {
            if (counts[s] > 0) {
                HP_CHECK(lens[s] >= 1 && lens[s] <= KTQ_HPACK_MAX_BITS);
                kraft += 1u << (KTQ_HPACK_MAX_BITS - lens[s]);
            } else {
                HP_CHECK(lens[s] == 0);
            }
        }
        HP_CHECK(kraft <= (1u << KTQ_HPACK_MAX_BITS));
    }

    /* Corrupted header CRC -> RAD_E_FORMAT */
    {
        const int64_t rows = 8, cols = 64;
        std::vector<float> src;
        fill_gaussian(src, rows, cols, 0.05f, rng);
        PackedTable pt;
        HP_CHECK(pack_table(src, rows, cols, KTQ_HPACK_I8, RAD_BF16, 0, &pt) == RAD_OK);
        pt.header[100] ^= 0x55;
        KtqHpackHeader hdr{};
        HP_CHECK(ktq_hpack_header_read(pt.header.data(), &hdr) == RAD_E_FORMAT);
        std::vector<int32_t> ids = { 0 };
        std::vector<uint16_t> out((size_t)cols, 0);
        HP_CHECK(run_launch(pt, ids, RAD_BF16, 1.0f, out.data()) == RAD_E_FORMAT);
    }

    /* Undersized stream_cap -> RAD_E_NOMEM and exact stream_used reported */
    {
        const int64_t rows = 16, cols = 128;
        std::vector<float> src;
        fill_gaussian(src, rows, cols, 0.05f, rng);
        PackedTable full;
        HP_CHECK(pack_table(src, rows, cols, KTQ_HPACK_I8, RAD_BF16, 0, &full) == RAD_OK);
        PackedTable tiny;
        const int rc = pack_table(src, rows, cols, KTQ_HPACK_I8, RAD_BF16, 0, &tiny, 16);
        HP_CHECK(rc == RAD_E_NOMEM);
        HP_CHECK(tiny.stream_used == full.stream_used);
    }
    std::printf("  -> OK\n");
}

static void test_launch_semantics_and_multithread() {
    std::printf("[TEST] launch semantics (padding, OOB, mult, pitch, MT M=512 parity, schema)...\n");
    Rng rng;
    const int64_t rows = 256, cols = 512;
    std::vector<float> src;
    fill_gaussian(src, rows, cols, 0.04f, rng);
    PackedTable pt;
    HP_CHECK(pack_table(src, rows, cols, KTQ_HPACK_I8, RAD_BF16, 0, &pt) == RAD_OK);

    /* Schema & shape & layout hooks */
    const RadOpSchema* sch = embed_packed_schema();
    HP_CHECK(sch && std::strcmp(sch->op, EMBED_PACKED_OP) == 0);
    HP_CHECK(sch->n_operands == EMBED_PACKED_N_OPD);
    {
        const RadParam ps[] = {
            RAD_INT("M", 4), RAD_INT("n_embd", cols), RAD_INT("n_vocab", rows),
            RAD_INT("group", cols), RAD_STR("dtype", "bf16"),
        };
        for (int opd = 0; opd < EMBED_PACKED_N_OPD; ++opd) {
            RadOpdDesc d{};
            HP_CHECK(embed_packed_shape(ps, 5, opd, &d) == RAD_OK);
        }
        int sel_off = KTQ_HPACK_PLANE_OFFSETS;
        int sel_hdr = KTQ_HPACK_PLANE_HEADER;
        RadLayout lay{};
        HP_CHECK(embed_packed_layout(ps, 5, EMBED_PACKED_OFFSETS, &pt.enc, &sel_off, nullptr, 0, &lay) ==
               RAD_E_UNSUPPORTED);
        HP_CHECK(embed_packed_layout(ps, 5, EMBED_PACKED_HEADER, &pt.enc, &sel_hdr, nullptr, 0, &lay) ==
               RAD_E_UNSUPPORTED);
    }

    /* Negative padding ID writes exact zero row */
    {
        std::vector<int32_t> ids = { 5, -1, 12, -99 };
        std::vector<uint16_t> out((size_t)(ids.size() * (size_t)cols), 0xBEEF);
        HP_CHECK(run_launch(pt, ids, RAD_BF16, 1.0f, out.data()) == RAD_OK);
        for (int64_t c = 0; c < cols; ++c) {
            HP_CHECK(out[1 * (size_t)cols + (size_t)c] == 0);
            HP_CHECK(out[3 * (size_t)cols + (size_t)c] == 0);
        }
    }

    /* Out-of-range ID fails with RAD_E_INVAL */
    {
        std::vector<int32_t> ids = { 0, (int32_t)rows };
        std::vector<uint16_t> out((size_t)(ids.size() * (size_t)cols), 0);
        HP_CHECK(run_launch(pt, ids, RAD_BF16, 1.0f, out.data()) == RAD_E_INVAL);
    }

    /* mult != 1.0 + pitched output buffer (stride[0] = cols + 32) */
    {
        const int64_t stride = cols + 32;
        const float mult = 16.0f;
        std::vector<int32_t> ids = { 3, 77, 200 };
        std::vector<float> ref_plain((size_t)(ids.size() * (size_t)cols), 0.0f);
        std::vector<float> pitched((size_t)(ids.size() * (size_t)stride), -123.0f);
        HP_CHECK(run_launch(pt, ids, RAD_F32, 1.0f, ref_plain.data()) == RAD_OK);
        HP_CHECK(run_launch(pt, ids, RAD_F32, mult, pitched.data(), stride) == RAD_OK);
        for (size_t m = 0; m < ids.size(); ++m) {
            for (int64_t c = 0; c < cols; ++c) {
                HP_CHECK(std::fabs(pitched[m * (size_t)stride + (size_t)c] -
                                 ref_plain[m * (size_t)cols + (size_t)c] * mult) < 1e-5f);
            }
            for (int64_t c = cols; c < stride; ++c) {
                HP_CHECK(pitched[m * (size_t)stride + (size_t)c] == -123.0f);
            }
        }
    }

    /* Multi-threaded batch M=512 bit-exact match vs single-row reference */
    {
        const int64_t M = 512;
        std::vector<int32_t> ids((size_t)M);
        for (int64_t m = 0; m < M; ++m) {
            ids[(size_t)m] = (m % 37 == 0) ? -1 : (int32_t)(rng.next_u64() % (uint64_t)rows);
        }
        std::vector<uint16_t> batch_out((size_t)(M * cols), 0);
        HP_CHECK(run_launch(pt, ids, RAD_BF16, 1.0f, batch_out.data()) == RAD_OK);
        std::vector<uint16_t> one_out((size_t)cols, 0);
        for (int64_t m = 0; m < M; ++m) {
            std::vector<int32_t> one_id = { ids[(size_t)m] };
            HP_CHECK(run_launch(pt, one_id, RAD_BF16, 1.0f, one_out.data()) == RAD_OK);
            HP_CHECK(std::memcmp(batch_out.data() + m * cols, one_out.data(),
                               (size_t)cols * sizeof(uint16_t)) == 0);
        }
    }
    std::printf("  -> OK\n");
}

static void run_microbenchmark() {
    std::printf("\n[BENCH] ktq_hpack compression ratio & decode latency/throughput (realistic Gaussian weights):\n");
    Rng rng;

    struct Case {
        const char* label;
        int64_t rows;
        int64_t cols;
        uint32_t payload;
        uint32_t scale_dt;
        int64_t group;
        float sigma;
    };
    const Case cases[] = {
        { "PLE-160 i8 per-row      ", 4096,  160, KTQ_HPACK_I8,     RAD_BF16,  0, 0.02f },
        { "PLE-160 fp8 global      ", 4096,  160, KTQ_HPACK_F8E4M3, RAD_BF16, -1, 0.02f },
        { "PLE-160 bf16 lossless   ", 4096,  160, KTQ_HPACK_BF16,   0,         0, 0.02f },
        { "Tok-4096 i8 per-row     ", 2048, 4096, KTQ_HPACK_I8,     RAD_BF16,  0, 0.02f },
        { "Tok-4096 fp8 per-row    ", 2048, 4096, KTQ_HPACK_F8E4M3, RAD_BF16,  0, 0.02f },
        { "Tok-4096 bf16 lossless  ", 2048, 4096, KTQ_HPACK_BF16,   0,         0, 0.02f },
    };

    for (const Case& cs : cases) {
        std::vector<float> src;
        fill_gaussian(src, cs.rows, cs.cols, cs.sigma, rng);
        PackedTable pt;
        HP_CHECK(pack_table(src, cs.rows, cs.cols, cs.payload, cs.scale_dt, cs.group, &pt) == RAD_OK);

        const double bf16_bytes = (double)(cs.rows * cs.cols * 2);
        const double raw_payload_bytes =
            (double)(cs.rows * ktq_hpack_raw_row_bytes(cs.payload, cs.cols)) + (double)pt.scale.size();
        const double packed_total_bytes =
            (double)KTQ_HPACK_HEADER_BYTES + (double)(cs.rows * 8) +
            (double)pt.stream_used + (double)pt.scale.size();
        const double bpe = (packed_total_bytes * 8.0) / (double)(cs.rows * cs.cols);

        /* Warmup + decode M=16 (decode step) */
        std::vector<int32_t> ids16(16);
        for (int i = 0; i < 16; ++i) ids16[(size_t)i] = (int32_t)((i * 131) % cs.rows);
        std::vector<uint16_t> out16((size_t)(16 * cs.cols), 0);
        HP_CHECK(run_launch(pt, ids16, RAD_BF16, 1.0f, out16.data()) == RAD_OK);
        const int iters16 = (cs.cols >= 1024) ? 200 : 1000;
        const auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < iters16; ++it) {
            HP_CHECK(run_launch(pt, ids16, RAD_BF16, 1.0f, out16.data()) == RAD_OK);
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double us_per_row_16 =
            std::chrono::duration<double, std::micro>(t1 - t0).count() / (double)(iters16 * 16);

        /* Prefill batch M=512 (multi-threaded) */
        std::vector<int32_t> ids512(512);
        for (int i = 0; i < 512; ++i) ids512[(size_t)i] = (int32_t)((i * 97) % cs.rows);
        std::vector<uint16_t> out512((size_t)(512 * cs.cols), 0);
        HP_CHECK(run_launch(pt, ids512, RAD_BF16, 1.0f, out512.data()) == RAD_OK);
        const int iters512 = (cs.cols >= 1024) ? 10 : 50;
        const auto p0 = std::chrono::steady_clock::now();
        for (int it = 0; it < iters512; ++it) {
            HP_CHECK(run_launch(pt, ids512, RAD_BF16, 1.0f, out512.data()) == RAD_OK);
        }
        const auto p1 = std::chrono::steady_clock::now();
        const double sec512 = std::chrono::duration<double>(p1 - p0).count();
        const double rows_per_s = (double)(iters512 * 512) / sec512;
        const double out_gbs = (rows_per_s * (double)(cs.cols * 2)) / 1e9;

        std::printf("  %s | %.2f bpe | vs BF16: %.2fx (%.1f%%) | vs raw: %.2fx | "
                    "M=16: %.2f us/row | M=512: %.0f rows/s (%.2f GB/s out)\n",
                    cs.label, bpe, bf16_bytes / packed_total_bytes,
                    100.0 * packed_total_bytes / bf16_bytes,
                    raw_payload_bytes / packed_total_bytes,
                    us_per_row_16, rows_per_s, out_gbs);
    }
}

}  /* namespace */

int main() {
    test_edge_widths_and_payloads();
    test_degenerate_and_error_cases();
    test_launch_semantics_and_multithread();
    run_microbenchmark();
    std::printf("\nembed_packed_test: ALL PASS\n");
    return 0;
}
