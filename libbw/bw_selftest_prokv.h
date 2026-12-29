/* OMNI-ONLY — DO NOT UPSTREAM (Omni-Only: true (do not upstream))
 * bw_selftest_prokv.h -- GPU-vs-libref numeric parity & --cpu-dry-run test suite for all 4
 * Gemma-4 global-layer lossless <bos> sink + PRO-KV (arXiv:2612.19709) ops in libbw, mirroring
 * all 52 configurations of libr4d/r4d_selftest_prokv.h:
 *   - bw_gemma4_prokv_update    (fresh + short + frozen + fail-closed + pitched K slice)
 *   - bw_gemma4_prokv_qnr_store (all 5 KV dtypes: bf16, i8, i4r, i6r, i6-4r; sink + masking + sentinels)
 *   - bw_attn_paged_prokv       (25 configs: GQA in {1,2,4,8,16} x {bf16,i8,i4r,i6r,i6-4r};
 *                                scalar decode, Split-KV merge, TC512 prefill, TC512 Split-KV verify,
 *                                Arm B sink-only, and negative control)
 *   - bw_attn_paged_prokv_tree  (25 configs: GQA in {1,2,4,8,16} x {bf16,i8,i4r,i6r,i6-4r};
 *                                branching DFlash2 tree unsplit + Split-KV + long-ctx d=15 TC512 Split-KV)
 *
 * Included inside libbw/bw_selftest.cpp anonymous namespace.
 */
#pragma once

#ifdef RAD_OMNI_ONLY

namespace bw_prokv_st {

struct SplitMix64 {
    uint64_t s;
    explicit SplitMix64(uint64_t seed) : s(seed) {}
    uint64_t operator()() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
};

static void fill_gemma4_inputs(uint64_t seed, int64_t T, int64_t nq, int64_t nkv, int64_t hd,
                               std::vector<uint16_t>& q_raw, std::vector<uint16_t>& k_raw,
                               std::vector<uint16_t>& wq, std::vector<uint16_t>& wk) {
    SplitMix64 rng(seed);
    auto randn = [&]() -> float {
        const double u1 = (static_cast<double>(rng() >> 11) + 1.0) * (1.0 / 9007199254740993.0);
        const double u2 = static_cast<double>(rng() >> 11) * (1.0 / 9007199254740992.0);
        return static_cast<float>(std::sqrt(-2.0 * std::log(u1)) *
                                  std::cos(6.2831853071795864769 * u2));
    };

    q_raw.resize(static_cast<size_t>(T * nq * hd));
    k_raw.resize(static_cast<size_t>(T * nkv * hd));
    wq.resize(static_cast<size_t>(hd));
    wk.resize(static_cast<size_t>(hd));

    std::vector<float> mu_raw(static_cast<size_t>(nkv * hd));
    for (size_t i = 0; i < mu_raw.size(); ++i) mu_raw[i] = 1.25f * randn();

    for (int64_t d = 0; d < hd; ++d) {
        wq[static_cast<size_t>(d)] = rad_f32_to_bf16(0.16f + 0.06f * randn());
        wk[static_cast<size_t>(d)] = rad_f32_to_bf16(0.85f + 0.35f * randn());
    }
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t h = 0; h < nq; ++h)
            for (int64_t d = 0; d < hd; ++d)
                q_raw[static_cast<size_t>((t * nq + h) * hd + d)] = rad_f32_to_bf16(0.8f * randn());
        for (int64_t h = 0; h < nkv; ++h) {
            for (int64_t d = 0; d < hd; ++d) {
                float val = mu_raw[static_cast<size_t>(h * hd + d)] + 0.7f * randn();
                if (t == 0 && d < 32) val *= 12.0f;
                k_raw[static_cast<size_t>((t * nkv + h) * hd + d)] = rad_f32_to_bf16(val);
            }
        }
    }
}

struct ErrStats {
    double  max_abs   = 0.0;
    double  rmse      = 0.0;
    int64_t nonfinite = 0;
};

static ErrStats diff_bf16(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
    ErrStats e{};
    const size_t n = std::min(a.size(), b.size());
    double sq = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const float fa = rad_bf16_to_f32(a[i]);
        const float fb = rad_bf16_to_f32(b[i]);
        if (!std::isfinite(fa) || !std::isfinite(fb)) { ++e.nonfinite; continue; }
        const double d = std::fabs(static_cast<double>(fa) - static_cast<double>(fb));
        if (d > e.max_abs) e.max_abs = d;
        sq += d * d;
    }
    e.rmse = n ? std::sqrt(sq / static_cast<double>(n)) : 0.0;
    return e;
}

static ErrStats diff_f32(const float* a, const float* b, size_t n) {
    ErrStats e{};
    double sq = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) { ++e.nonfinite; continue; }
        const double d = std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
        if (d > e.max_abs) e.max_abs = d;
        sq += d * d;
    }
    e.rmse = n ? std::sqrt(sq / static_cast<double>(n)) : 0.0;
    return e;
}

static void unpack_kv_slot_f32(const uint8_t* kv_base, uint32_t kv_dt, int64_t nkv, int64_t bs,
                               int64_t hd, int64_t row_bytes, int32_t slot, int64_t kh,
                               int half, float* out) {
    const int64_t blk = slot / bs, off = slot % bs;
    const uint8_t* row = kv_base + ((blk * nkv + kh) * bs + off) * row_bytes;
    if (kv_dt == RAD_BF16) {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(row) + half * hd;
        for (int64_t d = 0; d < hd; ++d) out[d] = rad_bf16_to_f32(p[d]);
    } else if (kv_dt == RAD_I8) {
        const int8_t* p = reinterpret_cast<const int8_t*>(row) + half * hd;
        uint16_t h16 = 0;
        std::memcpy(&h16, row + 2 * hd + 2 * half, 2);
        const float sc = rad_f16_to_f32(h16);
        for (int64_t d = 0; d < hd; ++d) out[d] = static_cast<float>(p[d]) * sc;
    } else {
        rad_kvr_get_dt(row, static_cast<int>(hd), kv_dt, half, out);
    }
}

struct ProkvFixture {
    int64_t ctx = 0, nq = 0, nkv = 1, hd = 512, bs = 16, n_blocks = 0, row_e = 0;
    uint32_t kvdt = RAD_BF16;
    std::vector<uint16_t> q_all;
    std::vector<uint8_t>  kv_buf;
    std::vector<int32_t>  st_buf;
    std::vector<int32_t>  bt;
};

static bool build_fixture(const LoadedPlugin& ref, uint64_t seed, int64_t ctx, int64_t gqa,
                          uint32_t kvdt, int n_sink, int prokv, ProkvFixture* fx,
                          const std::vector<int32_t>* tree_positions = nullptr) {
    constexpr int64_t HD = 512, NKV = 1, ROT = 128, BS = 16;
    fx->ctx = ctx; fx->nq = gqa; fx->nkv = NKV; fx->hd = HD; fx->bs = BS;
    fx->kvdt = kvdt;
    fx->n_blocks = (ctx + BS - 1) / BS;
    fx->row_e = rad_kv_row_elems(kvdt, HD);
    const int64_t elem_sz = rad_dtype_bytes(kvdt, 1);

    std::vector<uint16_t> k_raw, wq, wk;
    fill_gemma4_inputs(seed, ctx, gqa, NKV, HD, fx->q_all, k_raw, wq, wk);
    std::vector<uint16_t> v_work(static_cast<size_t>(ctx * NKV * HD), 0);
    fx->kv_buf.assign(static_cast<size_t>(fx->n_blocks * NKV * BS * fx->row_e * elem_sz), 0);
    fx->st_buf.assign(static_cast<size_t>(1 * NKV * RAD_PROKV_STATE_ROWS * HD), 0);
    fx->bt.resize(static_cast<size_t>(fx->n_blocks));
    for (int64_t b = 0; b < fx->n_blocks; ++b) fx->bt[static_cast<size_t>(b)] = static_cast<int32_t>(b);

    std::vector<int32_t> pos(static_cast<size_t>(ctx));
    if (tree_positions && static_cast<int64_t>(tree_positions->size()) == ctx) pos = *tree_positions;
    else for (int64_t i = 0; i < ctx; ++i) pos[static_cast<size_t>(i)] = static_cast<int32_t>(i);
    std::vector<int32_t> cu = { 0, static_cast<int32_t>(ctx) };
    std::vector<int32_t> su = { static_cast<int32_t>(ctx) };
    std::vector<int32_t> sidx = { 0 };
    std::vector<int32_t> sm(static_cast<size_t>(ctx));
    for (int64_t i = 0; i < ctx; ++i) sm[static_cast<size_t>(i)] = static_cast<int32_t>(i);

    RadParam up[] = {
        P_I("M", ctx), P_I("head_dim", HD), P_I("n_head_kv", NKV),
        P_F("eps", 1e-6), P_F("wadd", 0.0), P_I("n_sink", n_sink),
        P_I("prokv", prokv), P_S("dtype", "bf16"),
    };
    RadTensor ut[] = {
        make_2d(k_raw.data(), RAD_BF16, ctx, NKV * HD),
        make_1d(wk.data(), RAD_BF16, HD),
        make_1d(pos.data(), RAD_I32, ctx),
        make_1d(cu.data(), RAD_I32, 2),
        make_2d(sidx.data(), RAD_I32, 1, 1),
        make_4d(fx->st_buf.data(), RAD_I32, 1, NKV, RAD_PROKV_STATE_ROWS, HD),
    };
    RadArgs ua { ut, 6, up, 8, nullptr, 0, nullptr, 0, 1, -1, 0 };
    if (!launch_ref_ok(ref, "gemma4_prokv_update", ua)) return false;

    RadParam qp[] = {
        P_I("M", ctx), P_I("head_dim", HD), P_I("n_head", gqa), P_I("n_head_kv", NKV),
        P_F("theta", 1000000.0), P_F("eps", 1e-6), P_F("scale", 1.0),
        P_S("mode", "neox"), P_I("rotary_dim", ROT), P_S("ladder", "head"),
        P_F("wadd", 0.0), P_I("v_from_k", 1), P_S("dtype", "bf16"),
        P_I("block_size", BS), P_S("kv_dtype", rad_dtype_name(kvdt)),
        P_I("n_sink", n_sink), P_I("prokv", prokv),
    };
    RadTensor qt[] = {
        make_2d(fx->q_all.data(), RAD_BF16, ctx, gqa * HD),
        make_2d(k_raw.data(), RAD_BF16, ctx, NKV * HD),
        make_2d(v_work.data(), RAD_BF16, ctx, NKV * HD),
        make_1d(pos.data(), RAD_I32, ctx),
        make_1d(wq.data(), RAD_BF16, HD),
        make_1d(wk.data(), RAD_BF16, HD),
        make_1d(sm.data(), RAD_I32, ctx),
        make_4d(fx->kv_buf.data(), kvdt, fx->n_blocks, NKV, BS, fx->row_e),
        make_1d(cu.data(), RAD_I32, 2),
        make_1d(su.data(), RAD_I32, 1),
        make_2d(sidx.data(), RAD_I32, 1, 1),
        make_4d(fx->st_buf.data(), RAD_I32, 1, NKV, RAD_PROKV_STATE_ROWS, HD),
    };
    RadArgs qa { qt, 12, qp, 17, nullptr, 0, nullptr, 0, 1, -1, 0 };
    return launch_ref_ok(ref, "gemma4_prokv_qnr_store", qa);
}

static void test_update(const LoadedPlugin& bw, const LoadedPlugin& ref, cudaStream_t s) {
    constexpr int64_t HD = 512, NKV = 2, N_STATES = 4;
    const int64_t M = 12 + 3 + 8;
    std::vector<uint16_t> q_raw, k_raw, wq, wk;
    fill_gemma4_inputs(0x11223344ULL, M, 2, NKV, HD, q_raw, k_raw, wq, wk);
    std::vector<int32_t> pos = {
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
        0, 1, 2,
        16, 17, 18, 19, 20, 21, 22, 23
    };
    std::vector<int32_t> cu   = { 0, 12, 15, 23 };
    std::vector<int32_t> sidx = { 0, 1, 2 };

    const size_t st_words = static_cast<size_t>(N_STATES * NKV * RAD_PROKV_STATE_ROWS * HD);
    std::vector<int32_t> st_init(st_words, 0x3f800000);
    auto head_off = [&](int64_t slot, int64_t kh) -> size_t {
        return static_cast<size_t>((slot * NKV + kh) * RAD_PROKV_STATE_ROWS * HD);
    };
    for (int64_t kh = 0; kh < NKV; ++kh) {
        st_init[head_off(0, kh) + 6 * HD] = RAD_PROKV_F_FROZEN | RAD_PROKV_F_ACTIVE | (0xF << 4);
        st_init[head_off(1, kh) + 6 * HD] = RAD_PROKV_F_FROZEN | RAD_PROKV_F_ACTIVE | (0xF << 4);
        st_init[head_off(2, kh) + 6 * HD] = RAD_PROKV_F_FROZEN | RAD_PROKV_F_ACTIVE | (0xF << 4);
        for (int64_t d = 0; d < 2 * HD; ++d)
            st_init[head_off(2, kh) + static_cast<size_t>(d)] =
                static_cast<int32_t>(0x40000000 + kh * 1024 + d);
        std::memset(&st_init[head_off(3, kh)], 0,
                    static_cast<size_t>(RAD_PROKV_STATE_ROWS * HD) * sizeof(int32_t));
    }

    RadParam ps[] = {
        P_I("M", M), P_I("head_dim", HD), P_I("n_head_kv", NKV),
        P_F("eps", 1e-6), P_F("wadd", 0.0), P_I("n_sink", 4),
        P_I("prokv", 1), P_S("dtype", "bf16"),
    };

    const RadKernelInfo* kb = bw.find_kernel("bw_gemma4_prokv_update");
    bool shape_ok = (kb != nullptr && kb->opd_shape != nullptr);
    if (shape_ok) {
        RadOpdDesc d5{};
        shape_ok = (kb->opd_shape(ps, 8, 5, &d5) == RAD_OK && d5.dtype == RAD_I32 &&
                    d5.rank == 4 && d5.shape[1] == NKV && d5.shape[2] == RAD_PROKV_STATE_ROWS &&
                    d5.shape[3] == HD);
    }

    std::vector<int32_t> st_ref = st_init;
    RadTensor rt[] = {
        make_2d(k_raw.data(), RAD_BF16, M, NKV * HD),
        make_1d(wk.data(), RAD_BF16, HD),
        make_1d(pos.data(), RAD_I32, M),
        make_1d(cu.data(), RAD_I32, 4),
        make_2d(sidx.data(), RAD_I32, 3, 1),
        make_4d(st_ref.data(), RAD_I32, N_STATES, NKV, RAD_PROKV_STATE_ROWS, HD),
    };
    RadArgs ra { rt, 6, ps, 8, nullptr, 0, nullptr, 0, 1, -1, 0 };
    bool ok = shape_ok && launch_ref_ok(ref, "gemma4_prokv_update", ra);

    /* Pack K inside a wider fused-QKV buffer (pitch = (4 + NKV)*HD) to test pitched column slices! */
    const int64_t qkv_pitch = (4 + NKV) * HD;
    std::vector<uint16_t> qkv_buf(static_cast<size_t>(M * qkv_pitch), 0x3C00);
    for (int64_t r = 0; r < M; ++r) {
        std::memcpy(&qkv_buf[static_cast<size_t>(r * qkv_pitch + 4 * HD)],
                    &k_raw[static_cast<size_t>(r * NKV * HD)],
                    static_cast<size_t>(NKV * HD) * sizeof(uint16_t));
    }

    DevBuf dqkv(qkv_buf.size() * 2), dkw(wk.size() * 2), dpos(pos.size() * 4),
           dcu(cu.size() * 4), dsi(sidx.size() * 4), dst(st_words * 4);
    ok = ok && dqkv.upload(qkv_buf.data()) && dkw.upload(wk.data()) && dpos.upload(pos.data()) &&
         dcu.upload(cu.data()) && dsi.upload(sidx.data()) && dst.upload(st_init.data());
    uint16_t* dk_slice = g_dry_run ? nullptr : (static_cast<uint16_t*>(dqkv.ptr) + 4 * HD);
    RadTensor gt[] = {
        make_2d(dk_slice, RAD_BF16, M, NKV * HD, qkv_pitch),
        make_1d(dkw.ptr, RAD_BF16, HD),
        make_1d(dpos.ptr, RAD_I32, M),
        make_1d(dcu.ptr, RAD_I32, 4),
        make_2d(dsi.ptr, RAD_I32, 3, 1),
        make_4d(dst.ptr, RAD_I32, N_STATES, NKV, RAD_PROKV_STATE_ROWS, HD),
    };
    RadArgs ga { gt, 6, ps, 8, nullptr, 0, nullptr, 0, 1, -1, 0 };
    std::vector<int32_t> st_gpu = st_init;
    ok = ok && launch_bw_ok(bw, "bw_gemma4_prokv_update", ga, s) && dst.download(st_gpu.data());

    ErrStats mu_err{};
    bool flags_ok = ok;
    if (!g_dry_run) {
        for (int64_t kh = 0; kh < NKV; ++kh) {
            const size_t o0 = head_off(0, kh);
            const size_t o1 = head_off(1, kh);
            const size_t o2 = head_off(2, kh);
            if (st_gpu[o0 + 6 * HD] != (RAD_PROKV_F_FROZEN | RAD_PROKV_F_ACTIVE)) flags_ok = false;
            if (st_gpu[o1 + 6 * HD] != RAD_PROKV_F_FROZEN) flags_ok = false;
            if (std::memcmp(&st_gpu[o2], &st_init[o2],
                            static_cast<size_t>(RAD_PROKV_STATE_ROWS * HD) * 4) != 0)
                flags_ok = false;
            ErrStats e0 = diff_f32(reinterpret_cast<const float*>(&st_gpu[o0]),
                                   reinterpret_cast<const float*>(&st_ref[o0]),
                                   static_cast<size_t>(2 * HD));
            ErrStats e1 = diff_f32(reinterpret_cast<const float*>(&st_gpu[o1]),
                                   reinterpret_cast<const float*>(&st_ref[o1]),
                                   static_cast<size_t>(2 * HD));
            mu_err.max_abs = std::max({ mu_err.max_abs, e0.max_abs, e1.max_abs });
            mu_err.nonfinite += e0.nonfinite + e1.nonfinite;
        }
    }
    report("prokv_update_h512_fresh_short_frozen", "gemma4_prokv_update",
           flags_ok && mu_err.nonfinite == 0 && mu_err.max_abs < 1e-4, mu_err.max_abs, 1e-4);

    /* Fail-closed subcase: non-fresh chunk (pos[0]=16) on unfrozen slot 3 MUST stay 0. */
    std::vector<int32_t> pos_nf = { 16, 17, 18, 19 };
    std::vector<int32_t> cu_nf  = { 0, 4 };
    std::vector<int32_t> si_nf  = { 3 };
    RadParam ps_nf[] = {
        P_I("M", 4), P_I("head_dim", HD), P_I("n_head_kv", NKV),
        P_F("eps", 1e-6), P_F("wadd", 0.0), P_I("n_sink", 4),
        P_I("prokv", 1), P_S("dtype", "bf16"),
    };
    DevBuf dpos_nf(16), dcu_nf(8), dsi_nf(4);
    bool fc_ok = dpos_nf.upload(pos_nf.data()) && dcu_nf.upload(cu_nf.data()) && dsi_nf.upload(si_nf.data());
    RadTensor gt_nf[] = {
        make_2d(dk_slice, RAD_BF16, 4, NKV * HD, qkv_pitch),
        make_1d(dkw.ptr, RAD_BF16, HD),
        make_1d(dpos_nf.ptr, RAD_I32, 4),
        make_1d(dcu_nf.ptr, RAD_I32, 2),
        make_2d(dsi_nf.ptr, RAD_I32, 1, 1),
        make_4d(dst.ptr, RAD_I32, N_STATES, NKV, RAD_PROKV_STATE_ROWS, HD),
    };
    RadArgs ga_nf { gt_nf, 6, ps_nf, 8, nullptr, 0, nullptr, 0, 1, -1, 0 };
    fc_ok = fc_ok && launch_bw_ok(bw, "bw_gemma4_prokv_update", ga_nf, s) && dst.download(st_gpu.data());
    if (!g_dry_run) {
        for (int64_t kh = 0; kh < NKV; ++kh) {
            const size_t o3 = head_off(3, kh);
            if (std::memcmp(&st_gpu[o3], &st_init[o3],
                            static_cast<size_t>(RAD_PROKV_STATE_ROWS * HD) * 4) != 0)
                fc_ok = false;
        }
    }
    report("prokv_update_h512_fail_closed", "gemma4_prokv_update", fc_ok, fc_ok ? 0.0 : 1.0, 0.0);
}

static void test_qnr_store(const LoadedPlugin& bw, const LoadedPlugin& ref, cudaStream_t s) {
    constexpr int64_t HD = 512, NQ = 8, NKV = 2, ROT = 128, BS = 16;
    const int64_t M = 16, N_BLOCKS = 3, N_STATES = 2;
    std::vector<uint16_t> q_in, k_in, wq, wk;
    fill_gemma4_inputs(0x55667788ULL, M, NQ, NKV, HD, q_in, k_in, wq, wk);
    std::vector<int32_t> pos  = { 0,1,2,3,4,5,6,7,8,9,10,11,  2,3,3,4 };
    std::vector<int32_t> cu   = { 0, 12, 16 };
    std::vector<int32_t> su   = { 12, 6 };
    std::vector<int32_t> sm   = { 0,1,2,-1,4,-1,6,7,8,9,10,11,  16,17,18,-1 };
    std::vector<int32_t> sidx = { 0, 1 };

    const size_t st_words = static_cast<size_t>(N_STATES * NKV * RAD_PROKV_STATE_ROWS * HD);
    std::vector<int32_t> st_seed(st_words, 0);
    {
        RadParam up[] = {
            P_I("M", M), P_I("head_dim", HD), P_I("n_head_kv", NKV),
            P_F("eps", 1e-6), P_F("wadd", 0.0), P_I("n_sink", 4),
            P_I("prokv", 1), P_S("dtype", "bf16"),
        };
        RadTensor ut[] = {
            make_2d(k_in.data(), RAD_BF16, M, NKV * HD),
            make_1d(wk.data(), RAD_BF16, HD),
            make_1d(pos.data(), RAD_I32, M),
            make_1d(cu.data(), RAD_I32, 3),
            make_2d(sidx.data(), RAD_I32, 2, 1),
            make_4d(st_seed.data(), RAD_I32, N_STATES, NKV, RAD_PROKV_STATE_ROWS, HD),
        };
        RadArgs ua { ut, 6, up, 8, nullptr, 0, nullptr, 0, 1, -1, 0 };
        if (!launch_ref_ok(ref, "gemma4_prokv_update", ua)) {
            fail_msg("prokv_qnr_store_seed", "libref gemma4_prokv_update failed");
            return;
        }
        for (int64_t kh = 0; kh < NKV; ++kh) {
            const size_t o1 = static_cast<size_t>((1 * NKV + kh) * RAD_PROKV_STATE_ROWS * HD);
            st_seed[o1 + 6 * HD] = RAD_PROKV_F_FROZEN | (1 << 4) | (1 << 5);
        }
    }

    const RadKernelInfo* kb = bw.find_kernel("bw_gemma4_prokv_qnr_store");
    const uint32_t dts[] = { RAD_BF16, RAD_I8, RAD_I4R, RAD_I6R, RAD_I6_4R };
    for (uint32_t kvdt : dts) {
        const char* dt_name = rad_dtype_name(kvdt);
        const int64_t row_e = rad_kv_row_elems(kvdt, HD);
        const int64_t elem_sz = rad_dtype_bytes(kvdt, 1);
        const int64_t row_bytes = row_e * elem_sz;
        const size_t kv_bytes = static_cast<size_t>(N_BLOCKS * NKV * BS * row_bytes);

        std::vector<uint16_t> q_ref = q_in, k_ref = k_in, v_ref(static_cast<size_t>(M * NKV * HD), 0);
        std::vector<uint8_t>  kv_ref(kv_bytes, 0xA5);
        std::vector<int32_t>  st_ref = st_seed;

        RadParam qp[] = {
            P_I("M", M), P_I("head_dim", HD), P_I("n_head", NQ), P_I("n_head_kv", NKV),
            P_F("theta", 1000000.0), P_F("eps", 1e-6), P_F("scale", 1.0),
            P_S("mode", "neox"), P_I("rotary_dim", ROT), P_S("ladder", "head"),
            P_F("wadd", 0.0), P_I("v_from_k", 1), P_S("dtype", "bf16"),
            P_I("block_size", BS), P_S("kv_dtype", dt_name),
            P_I("n_sink", 4), P_I("prokv", 1),
        };
        bool shape_ok = (kb != nullptr && kb->opd_shape != nullptr);
        if (shape_ok) {
            RadOpdDesc d7{}, d11{};
            shape_ok = (kb->opd_shape(qp, 17, 7, &d7) == RAD_OK && d7.dtype == kvdt && d7.shape[3] == row_e &&
                        kb->opd_shape(qp, 17, 11, &d11) == RAD_OK && d11.dtype == RAD_I32 &&
                        d11.shape[2] == RAD_PROKV_STATE_ROWS);
        }

        RadTensor rt[] = {
            make_2d(q_ref.data(), RAD_BF16, M, NQ * HD),
            make_2d(k_ref.data(), RAD_BF16, M, NKV * HD),
            make_2d(v_ref.data(), RAD_BF16, M, NKV * HD),
            make_1d(pos.data(), RAD_I32, M),
            make_1d(wq.data(), RAD_BF16, HD),
            make_1d(wk.data(), RAD_BF16, HD),
            make_1d(sm.data(), RAD_I32, M),
            make_4d(kv_ref.data(), kvdt, N_BLOCKS, NKV, BS, row_e),
            make_1d(cu.data(), RAD_I32, 3),
            make_1d(su.data(), RAD_I32, 2),
            make_2d(sidx.data(), RAD_I32, 2, 1),
            make_4d(st_ref.data(), RAD_I32, N_STATES, NKV, RAD_PROKV_STATE_ROWS, HD),
        };
        RadArgs ra { rt, 12, qp, 17, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = shape_ok && launch_ref_ok(ref, "gemma4_prokv_qnr_store", ra);

        std::vector<uint16_t> v_init(static_cast<size_t>(M * NKV * HD), 0);
        std::vector<uint8_t>  kv_init(kv_bytes, 0xA5);
        DevBuf dq(q_in.size() * 2), dk(k_in.size() * 2), dv(v_init.size() * 2),
               dpos(pos.size() * 4), dqw(wq.size() * 2), dkw(wk.size() * 2),
               dsm(sm.size() * 4), dkv(kv_bytes), dcu(cu.size() * 4), dsu(su.size() * 4),
               dsi(sidx.size() * 4), dst(st_words * 4);
        ok = ok && dq.upload(q_in.data()) && dk.upload(k_in.data()) && dv.upload(v_init.data()) &&
             dpos.upload(pos.data()) && dqw.upload(wq.data()) && dkw.upload(wk.data()) &&
             dsm.upload(sm.data()) && dkv.upload(kv_init.data()) && dcu.upload(cu.data()) &&
             dsu.upload(su.data()) && dsi.upload(sidx.data()) && dst.upload(st_seed.data());
        RadTensor gt[] = {
            make_2d(dq.ptr, RAD_BF16, M, NQ * HD),
            make_2d(dk.ptr, RAD_BF16, M, NKV * HD),
            make_2d(dv.ptr, RAD_BF16, M, NKV * HD),
            make_1d(dpos.ptr, RAD_I32, M),
            make_1d(dqw.ptr, RAD_BF16, HD),
            make_1d(dkw.ptr, RAD_BF16, HD),
            make_1d(dsm.ptr, RAD_I32, M),
            make_4d(dkv.ptr, kvdt, N_BLOCKS, NKV, BS, row_e),
            make_1d(dcu.ptr, RAD_I32, 3),
            make_1d(dsu.ptr, RAD_I32, 2),
            make_2d(dsi.ptr, RAD_I32, 2, 1),
            make_4d(dst.ptr, RAD_I32, N_STATES, NKV, RAD_PROKV_STATE_ROWS, HD),
        };
        RadArgs ga { gt, 12, qp, 17, nullptr, 0, nullptr, 0, 1, -1, 0 };
        std::vector<uint16_t> q_gpu(q_in.size(), 0), k_gpu(k_in.size(), 0), v_gpu(v_init.size(), 0);
        std::vector<uint8_t>  kv_gpu(kv_bytes, 0xA5);
        std::vector<int32_t>  st_gpu(st_words, 0);
        ok = ok && launch_bw_ok(bw, "bw_gemma4_prokv_qnr_store", ga, s) &&
             dq.download(q_gpu.data()) && dk.download(k_gpu.data()) && dv.download(v_gpu.data()) &&
             dkv.download(kv_gpu.data()) && dst.download(st_gpu.data());

        double worst = 0.0;
        const double kv_max_tol  = (kvdt == RAD_BF16) ? 0.15 : (kvdt == RAD_I8 ? 0.25 : 2.0);
        const double kv_rmse_tol = (kvdt == RAD_BF16) ? 2e-3 : (kvdt == RAD_I8 ? 6e-3 : 4e-2);
        if (!g_dry_run) {
            ErrStats eq = diff_bf16(q_gpu, q_ref);
            ErrStats ek = diff_bf16(k_gpu, k_ref);
            ErrStats ev = diff_bf16(v_gpu, v_ref);
            bool flags_ok = true;
            ErrStats esink{};
            for (int64_t slot = 0; slot < N_STATES; ++slot) {
                for (int64_t kh = 0; kh < NKV; ++kh) {
                    const size_t ho = static_cast<size_t>((slot * NKV + kh) * RAD_PROKV_STATE_ROWS * HD);
                    if (st_gpu[ho + 6 * HD] != st_ref[ho + 6 * HD]) flags_ok = false;
                    if ((st_gpu[ho + 6 * HD] & (1 << 7)) != 0) flags_ok = false;
                    const int32_t fl = st_ref[ho + 6 * HD];
                    for (int sj = 0; sj < 4; ++sj) {
                        if ((fl & (1 << (4 + sj))) == 0) continue;
                        const uint16_t* gk = reinterpret_cast<const uint16_t*>(
                            reinterpret_cast<const uint8_t*>(&st_gpu[ho]) + (8 + 2 * sj) * HD);
                        const uint16_t* rk = reinterpret_cast<const uint16_t*>(
                            reinterpret_cast<const uint8_t*>(&st_ref[ho]) + (8 + 2 * sj) * HD);
                        const uint16_t* gv = reinterpret_cast<const uint16_t*>(
                            reinterpret_cast<const uint8_t*>(&st_gpu[ho]) + (16 + 2 * sj) * HD);
                        const uint16_t* rv = reinterpret_cast<const uint16_t*>(
                            reinterpret_cast<const uint8_t*>(&st_ref[ho]) + (16 + 2 * sj) * HD);
                        std::vector<uint16_t> vgk(gk, gk + HD), vrk(rk, rk + HD);
                        std::vector<uint16_t> vgv(gv, gv + HD), vrv(rv, rv + HD);
                        ErrStats e1 = diff_bf16(vgk, vrk), e2 = diff_bf16(vgv, vrv);
                        esink.max_abs = std::max({ esink.max_abs, e1.max_abs, e2.max_abs });
                        esink.rmse = std::max({ esink.rmse, e1.rmse, e2.rmse });
                        esink.nonfinite += e1.nonfinite + e2.nonfinite;
                    }
                }
            }
            ErrStats ekv{};
            std::vector<float> hg(HD), hr(HD);
            for (int64_t m = 0; m < M; ++m) {
                if (sm[static_cast<size_t>(m)] < 0) continue;
                for (int64_t kh = 0; kh < NKV; ++kh) {
                    for (int half = 0; half < 2; ++half) {
                        unpack_kv_slot_f32(kv_gpu.data(), kvdt, NKV, BS, HD, row_bytes,
                                           sm[static_cast<size_t>(m)], kh, half, hg.data());
                        unpack_kv_slot_f32(kv_ref.data(), kvdt, NKV, BS, HD, row_bytes,
                                           sm[static_cast<size_t>(m)], kh, half, hr.data());
                        ErrStats e = diff_f32(hg.data(), hr.data(), HD);
                        ekv.max_abs = std::max(ekv.max_abs, e.max_abs);
                        ekv.rmse = std::max(ekv.rmse, e.rmse);
                        ekv.nonfinite += e.nonfinite;
                    }
                }
            }
            std::vector<uint8_t> written(static_cast<size_t>(N_BLOCKS * BS), 0);
            for (int32_t sl : sm)
                if (sl >= 0 && sl < N_BLOCKS * BS) written[static_cast<size_t>(sl)] = 1;
            bool sentinel_ok = true;
            for (int64_t sl = 0; sl < N_BLOCKS * BS && sentinel_ok; ++sl) {
                if (written[static_cast<size_t>(sl)]) continue;
                const int64_t blk = sl / BS, off = sl % BS;
                for (int64_t kh = 0; kh < NKV && sentinel_ok; ++kh) {
                    const size_t base = static_cast<size_t>(((blk * NKV + kh) * BS + off) * row_bytes);
                    for (int64_t b = 0; b < row_bytes; ++b)
                        if (kv_gpu[base + static_cast<size_t>(b)] != 0xA5) { sentinel_ok = false; break; }
                }
            }
            worst = ekv.max_abs;
            ok = ok && flags_ok && sentinel_ok &&
                 eq.nonfinite == 0 && ek.nonfinite == 0 && ev.nonfinite == 0 &&
                 esink.nonfinite == 0 && ekv.nonfinite == 0 &&
                 eq.rmse < 2e-3 && eq.max_abs < 0.15 &&
                 ek.rmse < 2e-3 && ek.max_abs < 0.15 &&
                 ev.rmse < 2e-3 && ev.max_abs < 0.15 &&
                 esink.rmse < 2e-3 && esink.max_abs < 0.15 &&
                 ekv.rmse < kv_rmse_tol && ekv.max_abs < kv_max_tol;
        }
        char lbl[80];
        std::snprintf(lbl, sizeof lbl, "prokv_qnr_store_h512_%s", dt_name);
        report(lbl, "gemma4_prokv_qnr_store", ok, worst, kv_max_tol);
    }
}

static void test_attn_one(const LoadedPlugin& bw, const LoadedPlugin& ref, cudaStream_t s,
                          int64_t gqa, uint32_t kvdt) {
    const RadKernelInfo* kb = bw.find_kernel("bw_attn_paged_prokv");
    const char* dt_name = rad_dtype_name(kvdt);
    const uint64_t base_seed = 0x70726f6bULL ^ (static_cast<uint64_t>(gqa) << 16) ^
                               (static_cast<uint64_t>(kvdt) << 24);

    auto run_one = [&](const char* tag, int64_t ctx, int64_t qlen, int n_sink, int prokv,
                       bool with_scratch, double max_tol, double rmse_tol,
                       std::vector<uint16_t>* gpu_out_save = nullptr) {
        ProkvFixture fx;
        char lbl[96];
        std::snprintf(lbl, sizeof lbl, "prokv_attn_g%lld_%s_%s",
                      static_cast<long long>(gqa), dt_name, tag);
        if (!build_fixture(ref, base_seed + static_cast<uint64_t>(ctx) * 17 + static_cast<uint64_t>(prokv),
                           ctx, gqa, kvdt, n_sink, prokv, &fx)) {
            fail_msg(lbl, "fixture build failed");
            return;
        }
        const int64_t q_off = (ctx - qlen) * gqa * fx.hd;
        std::vector<uint16_t> q_slice(fx.q_all.begin() + q_off, fx.q_all.end());
        std::vector<int32_t> cu = { 0, static_cast<int32_t>(qlen) };
        std::vector<int32_t> su = { static_cast<int32_t>(ctx) };
        std::vector<int32_t> sidx = { 0 };
        std::vector<uint16_t> o_ref(static_cast<size_t>(qlen * gqa * fx.hd), 0);
        std::vector<uint16_t> o_gpu(static_cast<size_t>(qlen * gqa * fx.hd), 0);
        RadTensor t_nil{};

        RadParam ap[] = {
            P_I("q_len", qlen), P_I("head_dim", fx.hd), P_I("gqa", gqa),
            P_I("block_size", fx.bs), P_I("causal", 1), P_I("window", 0),
            P_S("q_dtype", "bf16"), P_S("kv_dtype", dt_name), P_F("scale", 1.0),
            P_I("n_head", gqa), P_I("n_sink", n_sink), P_I("prokv", prokv),
            P_F("theta", 1000000.0), P_F("rope_scale", 1.0), P_I("rotary_dim", 128),
            P_S("ladder", "head"), P_I("max_ctx", ctx),
        };
        RadTensor rt[] = {
            make_2d(q_slice.data(), RAD_BF16, qlen, gqa * fx.hd),
            make_4d(fx.kv_buf.data(), kvdt, fx.n_blocks, fx.nkv, fx.bs, fx.row_e),
            make_2d(fx.bt.data(), RAD_I32, 1, fx.n_blocks),
            make_1d(su.data(), RAD_I32, 1),
            t_nil, t_nil,
            make_1d(cu.data(), RAD_I32, 2),
            make_2d(o_ref.data(), RAD_BF16, qlen, gqa * fx.hd),
            make_2d(sidx.data(), RAD_I32, 1, 1),
            make_4d(fx.st_buf.data(), RAD_I32, 1, fx.nkv, RAD_PROKV_STATE_ROWS, fx.hd),
        };
        RadArgs ra { rt, 10, ap, 17, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = (kb != nullptr) && launch_ref_ok(ref, "attn_paged_prokv", ra);

        DevBuf dq(q_slice.size() * 2), dkv(fx.kv_buf.size()), dbt(fx.bt.size() * 4),
               dsu(4), dcu(8), dout(o_gpu.size() * 2), dsi(4), dst(fx.st_buf.size() * 4);
        ok = ok && dq.upload(q_slice.data()) && dkv.upload(fx.kv_buf.data()) &&
             dbt.upload(fx.bt.data()) && dsu.upload(su.data()) && dcu.upload(cu.data()) &&
             dsi.upload(sidx.data()) && dst.upload(fx.st_buf.data());
        RadTensor gt[] = {
            make_2d(dq.ptr, RAD_BF16, qlen, gqa * fx.hd),
            make_4d(dkv.ptr, kvdt, fx.n_blocks, fx.nkv, fx.bs, fx.row_e),
            make_2d(dbt.ptr, RAD_I32, 1, fx.n_blocks),
            make_1d(dsu.ptr, RAD_I32, 1),
            t_nil, t_nil,
            make_1d(dcu.ptr, RAD_I32, 2),
            make_2d(dout.ptr, RAD_BF16, qlen, gqa * fx.hd),
            make_2d(dsi.ptr, RAD_I32, 1, 1),
            make_4d(dst.ptr, RAD_I32, 1, fx.nkv, RAD_PROKV_STATE_ROWS, fx.hd),
        };
        RadArgs ga { gt, 10, ap, 17, nullptr, 0, nullptr, 0, 1, -1, 0 };
        int64_t sc_bytes = 0;
        if (with_scratch && kb && kb->scratch) sc_bytes = kb->scratch(&ga);
        DevBuf dsc(static_cast<size_t>(sc_bytes > 0 ? sc_bytes : 0));
        if (with_scratch && sc_bytes > 0) {
            ga.scratch       = dsc.ptr;
            ga.scratch_bytes = sc_bytes;
        }
        const bool scratch_ok = !with_scratch || g_dry_run || (sc_bytes > 0 && dsc.ptr != nullptr);
        ok = ok && scratch_ok && launch_bw_ok(bw, "bw_attn_paged_prokv", ga, s) &&
             dout.download(o_gpu.data());
        if (gpu_out_save) *gpu_out_save = g_dry_run ? o_ref : o_gpu;

        ErrStats e{};
        if (!g_dry_run) {
            e = diff_bf16(o_gpu, o_ref);
            ok = ok && e.nonfinite == 0 && e.max_abs < max_tol && e.rmse < rmse_tol;
        }
        report(lbl, "attn_paged_prokv", ok, e.max_abs, max_tol);
    };

    /* (a) Scalar GQA unsplit decode (Arm C: sink=4 + PRO-KV active). */
    std::vector<uint16_t> out_arm_c;
    run_one("decode_armC", 40, 1, 4, 1, false, 0.035, 4e-3, &out_arm_c);
    /* (b) Scalar GQA Split-KV + combine (ctx=256, scratch enabled). */
    run_one("splitkv", 256, 1, 4, 1, true, 0.035, 4e-3);
    /* (c) TC512 prefill (q_len=72, Arm C). */
    run_one("tc512_prefill", 72, 72, 4, 1, false, 0.10, 1e-2);
    /* (c2) Long-context TC512 Split-KV linear verify (DFlash2 d=15 / q_len=16..32, ctx=1040).
     * Covers ALL 5 KV dtypes (bf16, i8, i4r, i6r, i6-4r) and gqa in {2, 4, 8, 16}. */
    if (gqa >= 2) {
        run_one("tc512_verify_splitkv", 1040, (gqa == 2) ? 32 : 16, 4, 1, true, 0.10, 1e-2);
    }
    /* (d) Arm B (sink=4, prokv=0) parity check. */
    run_one("decode_armB", 40, 1, 4, 0, false, 0.035, 4e-3);
    /* (e) Negative control: Arm C centered KV with prokv=0 must differ measurably from restored Arm C! */
    {
        ProkvFixture fx;
        char lbl[96];
        std::snprintf(lbl, sizeof lbl, "prokv_attn_g%lld_%s_neg_ctrl",
                      static_cast<long long>(gqa), dt_name);
        if (build_fixture(ref, base_seed + 40 * 17 + 1, 40, gqa, kvdt, 4, 1, &fx)) {
            const int64_t q_off = 39 * gqa * fx.hd;
            std::vector<uint16_t> q_slice(fx.q_all.begin() + q_off, fx.q_all.end());
            std::vector<int32_t> cu = { 0, 1 }, su = { 40 }, sidx = { 0 };
            std::vector<uint16_t> o_nomu(static_cast<size_t>(gqa * fx.hd), 0);
            RadTensor t_nil{};
            RadParam ap[] = {
                P_I("q_len", 1), P_I("head_dim", fx.hd), P_I("gqa", gqa),
                P_I("block_size", fx.bs), P_I("causal", 1), P_I("window", 0),
                P_S("q_dtype", "bf16"), P_S("kv_dtype", dt_name), P_F("scale", 1.0),
                P_I("n_head", gqa), P_I("n_sink", 4), P_I("prokv", 0),
                P_F("theta", 1000000.0), P_F("rope_scale", 1.0), P_I("rotary_dim", 128),
                P_S("ladder", "head"), P_I("max_ctx", 40),
            };
            bool ok = true;
            if (g_dry_run) {
                RadTensor rt[] = {
                    make_2d(q_slice.data(), RAD_BF16, 1, gqa * fx.hd),
                    make_4d(fx.kv_buf.data(), kvdt, fx.n_blocks, fx.nkv, fx.bs, fx.row_e),
                    make_2d(fx.bt.data(), RAD_I32, 1, fx.n_blocks),
                    make_1d(su.data(), RAD_I32, 1),
                    t_nil, t_nil,
                    make_1d(cu.data(), RAD_I32, 2),
                    make_2d(o_nomu.data(), RAD_BF16, 1, gqa * fx.hd),
                    make_2d(sidx.data(), RAD_I32, 1, 1),
                    make_4d(fx.st_buf.data(), RAD_I32, 1, fx.nkv, RAD_PROKV_STATE_ROWS, fx.hd),
                };
                RadArgs ra { rt, 10, ap, 17, nullptr, 0, nullptr, 0, 1, -1, 0 };
                ok = launch_ref_ok(ref, "attn_paged_prokv", ra);
            } else {
                DevBuf dq(q_slice.size() * 2), dkv(fx.kv_buf.size()), dbt(fx.bt.size() * 4),
                       dsu(4), dcu(8), dout(o_nomu.size() * 2), dsi(4), dst(fx.st_buf.size() * 4);
                ok = dq.upload(q_slice.data()) && dkv.upload(fx.kv_buf.data()) &&
                     dbt.upload(fx.bt.data()) && dsu.upload(su.data()) && dcu.upload(cu.data()) &&
                     dsi.upload(sidx.data()) && dst.upload(fx.st_buf.data());
                RadTensor gt[] = {
                    make_2d(dq.ptr, RAD_BF16, 1, gqa * fx.hd),
                    make_4d(dkv.ptr, kvdt, fx.n_blocks, fx.nkv, fx.bs, fx.row_e),
                    make_2d(dbt.ptr, RAD_I32, 1, fx.n_blocks),
                    make_1d(dsu.ptr, RAD_I32, 1),
                    t_nil, t_nil,
                    make_1d(dcu.ptr, RAD_I32, 2),
                    make_2d(dout.ptr, RAD_BF16, 1, gqa * fx.hd),
                    make_2d(dsi.ptr, RAD_I32, 1, 1),
                    make_4d(dst.ptr, RAD_I32, 1, fx.nkv, RAD_PROKV_STATE_ROWS, fx.hd),
                };
                RadArgs ga { gt, 10, ap, 17, nullptr, 0, nullptr, 0, 1, -1, 0 };
                ok = ok && launch_bw_ok(bw, "bw_attn_paged_prokv", ga, s) && dout.download(o_nomu.data());
            }
            ErrStats neg = diff_bf16(out_arm_c, o_nomu);
            report(lbl, "attn_paged_prokv", ok && neg.nonfinite == 0 && neg.max_abs > 0.05,
                   neg.max_abs, 0.05);
        } else {
            fail_msg(lbl, "neg_ctrl fixture build failed");
        }
    }
}

static void test_tree_one(const LoadedPlugin& bw, const LoadedPlugin& ref, cudaStream_t s,
                          int64_t gqa, uint32_t kvdt) {
    const RadKernelInfo* kb = bw.find_kernel("bw_attn_paged_prokv_tree");
    const char* dt_name = rad_dtype_name(kvdt);
    constexpr int64_t TBASE = 96, NTREE = 6, CTX = TBASE + NTREE;
    std::vector<int32_t> spec_parent = { -1, 0, 1, 0, 3, 4 };
    const int32_t deps[NTREE] = { 0, 1, 2, 1, 2, 3 };
    std::vector<int32_t> positions(static_cast<size_t>(CTX));
    for (int64_t i = 0; i < TBASE; ++i) positions[static_cast<size_t>(i)] = static_cast<int32_t>(i);
    for (int64_t i = 0; i < NTREE; ++i)
        positions[static_cast<size_t>(TBASE + i)] = static_cast<int32_t>(TBASE + deps[i]);

    const uint64_t seed = 0x74726565ULL ^ (static_cast<uint64_t>(gqa) << 16) ^
                          (static_cast<uint64_t>(kvdt) << 24);
    ProkvFixture fx;
    char base_lbl[96];
    std::snprintf(base_lbl, sizeof base_lbl, "prokv_tree_g%lld_%s",
                  static_cast<long long>(gqa), dt_name);
    if (!build_fixture(ref, seed, CTX, gqa, kvdt, 4, 1, &fx, &positions)) {
        fail_msg(base_lbl, "tree fixture build failed");
        return;
    }

    const int64_t q_off = TBASE * gqa * fx.hd;
    std::vector<uint16_t> q_tree(fx.q_all.begin() + q_off, fx.q_all.end());
    std::vector<int32_t> cu = { 0, static_cast<int32_t>(NTREE) };
    std::vector<int32_t> su = { static_cast<int32_t>(CTX) };
    std::vector<int32_t> sidx = { 0 };
    std::vector<uint16_t> o_ref(static_cast<size_t>(NTREE * gqa * fx.hd), 0);
    RadTensor t_nil{};

    RadParam ap[] = {
        P_I("q_len", NTREE), P_I("head_dim", fx.hd), P_I("gqa", gqa),
        P_I("block_size", fx.bs), P_I("causal", 1), P_I("window", 0),
        P_S("q_dtype", "bf16"), P_S("kv_dtype", dt_name), P_F("scale", 1.0),
        P_I("n_head", gqa), P_I("n_sink", 4), P_I("prokv", 1),
        P_F("theta", 1000000.0), P_F("rope_scale", 1.0), P_I("rotary_dim", 128),
        P_S("ladder", "head"), P_I("max_ctx", CTX),
    };
    RadTensor rt[] = {
        make_2d(q_tree.data(), RAD_BF16, NTREE, gqa * fx.hd),
        make_4d(fx.kv_buf.data(), kvdt, fx.n_blocks, fx.nkv, fx.bs, fx.row_e),
        make_2d(fx.bt.data(), RAD_I32, 1, fx.n_blocks),
        make_1d(su.data(), RAD_I32, 1),
        t_nil, t_nil,
        make_1d(cu.data(), RAD_I32, 2),
        make_2d(o_ref.data(), RAD_BF16, NTREE, gqa * fx.hd),
        make_1d(spec_parent.data(), RAD_I32, NTREE),
        make_2d(sidx.data(), RAD_I32, 1, 1),
        make_4d(fx.st_buf.data(), RAD_I32, 1, fx.nkv, RAD_PROKV_STATE_ROWS, fx.hd),
    };
    RadArgs ra { rt, 11, ap, 17, nullptr, 0, nullptr, 0, 1, -1, 0 };
    if (!launch_ref_ok(ref, "attn_paged_prokv_tree", ra)) {
        fail_msg(base_lbl, "libref attn_paged_prokv_tree failed");
        return;
    }

    /* When q_len * gqa >= 16, routes to TC512 (which splits at max_ctx >= 1024); else GQA (splits at >= 64).
     * Avoid false-positive splitkv labels at CTX=102 when routed to TC512; TC512 Split-KV is tested below at CTX2=1040! */
    const bool routes_tc = (NTREE * gqa >= 16);
    const double tree_max_tol  = routes_tc ? 0.10 : 0.035;
    const double tree_rmse_tol = routes_tc ? 1e-2 : 4e-3;

    for (bool with_scratch : { false, true }) {
        if (with_scratch && routes_tc) continue;
        std::vector<uint16_t> o_gpu(static_cast<size_t>(NTREE * gqa * fx.hd), 0);
        DevBuf dq(q_tree.size() * 2), dkv(fx.kv_buf.size()), dbt(fx.bt.size() * 4),
               dsu(4), dcu(8), dout(o_gpu.size() * 2), dtp(spec_parent.size() * 4),
               dsi(4), dst(fx.st_buf.size() * 4);
        bool ok = (kb != nullptr) && dq.upload(q_tree.data()) && dkv.upload(fx.kv_buf.data()) &&
                  dbt.upload(fx.bt.data()) && dsu.upload(su.data()) && dcu.upload(cu.data()) &&
                  dtp.upload(spec_parent.data()) && dsi.upload(sidx.data()) && dst.upload(fx.st_buf.data());
        RadTensor gt[] = {
            make_2d(dq.ptr, RAD_BF16, NTREE, gqa * fx.hd),
            make_4d(dkv.ptr, kvdt, fx.n_blocks, fx.nkv, fx.bs, fx.row_e),
            make_2d(dbt.ptr, RAD_I32, 1, fx.n_blocks),
            make_1d(dsu.ptr, RAD_I32, 1),
            t_nil, t_nil,
            make_1d(dcu.ptr, RAD_I32, 2),
            make_2d(dout.ptr, RAD_BF16, NTREE, gqa * fx.hd),
            make_1d(dtp.ptr, RAD_I32, NTREE),
            make_2d(dsi.ptr, RAD_I32, 1, 1),
            make_4d(dst.ptr, RAD_I32, 1, fx.nkv, RAD_PROKV_STATE_ROWS, fx.hd),
        };
        RadArgs ga { gt, 11, ap, 17, nullptr, 0, nullptr, 0, 1, -1, 0 };
        int64_t sc_bytes = 0;
        if (with_scratch && kb && kb->scratch) sc_bytes = kb->scratch(&ga);
        DevBuf dsc(static_cast<size_t>(sc_bytes > 0 ? sc_bytes : 0));
        if (with_scratch && sc_bytes > 0) {
            ga.scratch       = dsc.ptr;
            ga.scratch_bytes = sc_bytes;
        }
        const bool scratch_ok = !with_scratch || g_dry_run || (sc_bytes > 0 && dsc.ptr != nullptr);
        ok = ok && scratch_ok && launch_bw_ok(bw, "bw_attn_paged_prokv_tree", ga, s) &&
             dout.download(o_gpu.data());
        ErrStats e{};
        if (!g_dry_run) {
            e = diff_bf16(o_gpu, o_ref);
            ok = ok && e.nonfinite == 0 && e.max_abs < tree_max_tol && e.rmse < tree_rmse_tol;
        }
        char lbl[112];
        std::snprintf(lbl, sizeof lbl, "%s_%s", base_lbl, with_scratch ? "splitkv" : "unsplit");
        report(lbl, "attn_paged_prokv_tree", ok, e.max_abs, tree_max_tol);
    }

    /* Long-context DFlash2 d=15 TC512 Split-KV tree verify (ALL 5 KV dtypes, gqa in {2,4,8,16}, ctx>=1024). */
    if (gqa >= 2) {
        const int64_t TB2  = 1024;
        const int64_t NT2  = (gqa == 2) ? 32 : 16;
        const int64_t CTX2 = TB2 + NT2;
        std::vector<int32_t> sp2(static_cast<size_t>(NT2), -1);
        std::vector<int32_t> dep2(static_cast<size_t>(NT2), 0);
        for (int64_t i = 1; i < NT2; ++i) {
            sp2[static_cast<size_t>(i)]  = (i % 4 == 1) ? 0 : static_cast<int32_t>(i - 1);
            dep2[static_cast<size_t>(i)] = dep2[static_cast<size_t>(sp2[static_cast<size_t>(i)])] + 1;
        }
        std::vector<int32_t> pos2(static_cast<size_t>(CTX2));
        for (int64_t i = 0; i < TB2; ++i) pos2[static_cast<size_t>(i)] = static_cast<int32_t>(i);
        for (int64_t i = 0; i < NT2; ++i)
            pos2[static_cast<size_t>(TB2 + i)] = static_cast<int32_t>(TB2 + dep2[static_cast<size_t>(i)]);

        ProkvFixture fx2;
        if (!build_fixture(ref, seed ^ 0x574d4d41ULL, CTX2, gqa, kvdt, 4, 1, &fx2, &pos2)) {
            fail_msg(base_lbl, "tc512 tree fixture build failed");
            return;
        }
        const int64_t q_off2 = TB2 * gqa * fx2.hd;
        std::vector<uint16_t> q_t2(fx2.q_all.begin() + q_off2, fx2.q_all.end());
        std::vector<int32_t> cu2 = { 0, static_cast<int32_t>(NT2) };
        std::vector<int32_t> su2 = { static_cast<int32_t>(CTX2) };
        std::vector<int32_t> sidx2 = { 0 };
        std::vector<uint16_t> o_ref2(static_cast<size_t>(NT2 * gqa * fx2.hd), 0);
        RadParam ap2[] = {
            P_I("q_len", NT2), P_I("head_dim", fx2.hd), P_I("gqa", gqa),
            P_I("block_size", fx2.bs), P_I("causal", 1), P_I("window", 0),
            P_S("q_dtype", "bf16"), P_S("kv_dtype", dt_name), P_F("scale", 1.0),
            P_I("n_head", gqa), P_I("n_sink", 4), P_I("prokv", 1),
            P_F("theta", 1000000.0), P_F("rope_scale", 1.0), P_I("rotary_dim", 128),
            P_S("ladder", "head"), P_I("max_ctx", CTX2),
        };
        RadTensor rt2[] = {
            make_2d(q_t2.data(), RAD_BF16, NT2, gqa * fx2.hd),
            make_4d(fx2.kv_buf.data(), kvdt, fx2.n_blocks, fx2.nkv, fx2.bs, fx2.row_e),
            make_2d(fx2.bt.data(), RAD_I32, 1, fx2.n_blocks),
            make_1d(su2.data(), RAD_I32, 1),
            t_nil, t_nil,
            make_1d(cu2.data(), RAD_I32, 2),
            make_2d(o_ref2.data(), RAD_BF16, NT2, gqa * fx2.hd),
            make_1d(sp2.data(), RAD_I32, NT2),
            make_2d(sidx2.data(), RAD_I32, 1, 1),
            make_4d(fx2.st_buf.data(), RAD_I32, 1, fx2.nkv, RAD_PROKV_STATE_ROWS, fx2.hd),
        };
        RadArgs ra2 { rt2, 11, ap2, 17, nullptr, 0, nullptr, 0, 1, -1, 0 };
        if (!launch_ref_ok(ref, "attn_paged_prokv_tree", ra2)) {
            fail_msg(base_lbl, "libref tc512 tree failed");
            return;
        }
        for (bool with_scratch : { false, true }) {
            std::vector<uint16_t> o_gpu2(static_cast<size_t>(NT2 * gqa * fx2.hd), 0);
            DevBuf dq(q_t2.size() * 2), dkv(fx2.kv_buf.size()), dbt(fx2.bt.size() * 4),
                   dsu(4), dcu(8), dout(o_gpu2.size() * 2), dtp(sp2.size() * 4),
                   dsi(4), dst(fx2.st_buf.size() * 4);
            bool ok = (kb != nullptr) && dq.upload(q_t2.data()) && dkv.upload(fx2.kv_buf.data()) &&
                      dbt.upload(fx2.bt.data()) && dsu.upload(su2.data()) && dcu.upload(cu2.data()) &&
                      dtp.upload(sp2.data()) && dsi.upload(sidx2.data()) && dst.upload(fx2.st_buf.data());
            RadTensor gt2[] = {
                make_2d(dq.ptr, RAD_BF16, NT2, gqa * fx2.hd),
                make_4d(dkv.ptr, kvdt, fx2.n_blocks, fx2.nkv, fx2.bs, fx2.row_e),
                make_2d(dbt.ptr, RAD_I32, 1, fx2.n_blocks),
                make_1d(dsu.ptr, RAD_I32, 1),
                t_nil, t_nil,
                make_1d(dcu.ptr, RAD_I32, 2),
                make_2d(dout.ptr, RAD_BF16, NT2, gqa * fx2.hd),
                make_1d(dtp.ptr, RAD_I32, NT2),
                make_2d(dsi.ptr, RAD_I32, 1, 1),
                make_4d(dst.ptr, RAD_I32, 1, fx2.nkv, RAD_PROKV_STATE_ROWS, fx2.hd),
            };
            RadArgs ga2 { gt2, 11, ap2, 17, nullptr, 0, nullptr, 0, 1, -1, 0 };
            int64_t sc_bytes = 0;
            if (with_scratch && kb && kb->scratch) sc_bytes = kb->scratch(&ga2);
            DevBuf dsc(static_cast<size_t>(sc_bytes > 0 ? sc_bytes : 0));
            if (with_scratch && sc_bytes > 0) {
                ga2.scratch       = dsc.ptr;
                ga2.scratch_bytes = sc_bytes;
            }
            const bool scratch_ok = !with_scratch || g_dry_run || (sc_bytes > 0 && dsc.ptr != nullptr);
            ok = ok && scratch_ok && launch_bw_ok(bw, "bw_attn_paged_prokv_tree", ga2, s) &&
                 dout.download(o_gpu2.data());
            ErrStats e2{};
            if (!g_dry_run) {
                e2 = diff_bf16(o_gpu2, o_ref2);
                ok = ok && e2.nonfinite == 0 && e2.max_abs < 0.10 && e2.rmse < 1e-2;
            }
            char lbl[120];
            std::snprintf(lbl, sizeof lbl, "%s_tc512_%s", base_lbl, with_scratch ? "splitkv" : "unsplit");
            report(lbl, "attn_paged_prokv_tree", ok, e2.max_abs, 0.10);
        }
    }
}

/* Targeted adversarial & production edge-case parity suite:
 *   1. Multi-seq ragged TC512 tile (n_seq=2, nkv=2, gqa=4, pitched Q, pitched sidx, k/v_descale, mixed active/inactive).
 *   2. Rectangular (cu_seqlens == nullptr) GQA + TC512 paths (n_seq=2, fixed_q_len in {1, 4}).
 *   3. Empty context (seqused == 0) with active PRO-KV -> must output exact 0.0f (never mu_v).
 *   4. Sliding window (window=16), non-causal (causal=0), partial rotary_dim=64 on i6r.
 *   5. gemma4_prokv_update(prokv=0) flag-clear + gemma4_prokv_qnr_store(nq=0, pitched K/V). */
static void test_edge_cases(const LoadedPlugin& bw, const LoadedPlugin& ref, cudaStream_t s) {
    constexpr int64_t HD = 512;
    constexpr int64_t BS = 16;

    /* Edge 1: Multi-sequence ragged TC512 tile + nkv=2 + pitched Q + pitched sidx + k_descale/v_descale. */
    {
        constexpr int64_t NSEQ = 2, NKV = 2, GQA = 4, NQ = NKV * GQA;
        constexpr int64_t CTX0 = 24, CTX1 = 20;
        constexpr int64_t M_ALL = CTX0 + CTX1;
        constexpr int64_t NBLK_SEQ = 2, NBLK = NSEQ * NBLK_SEQ;
        constexpr uint32_t KVDT = RAD_I6_4R;
        const int64_t row_e = rad_kv_row_elems(KVDT, HD);
        const int64_t row_b = rad_dtype_bytes(KVDT, row_e);

        SplitMix64 rng(0xE1001ULL);
        auto unif = [&](float lo, float hi) -> float {
            const double u = static_cast<double>(rng() >> 11) * (1.0 / 9007199254740992.0);
            return lo + static_cast<float>(u) * (hi - lo);
        };
        std::vector<uint16_t> q_raw(static_cast<size_t>(M_ALL * NQ * HD));
        std::vector<uint16_t> k_raw(static_cast<size_t>(M_ALL * NKV * HD));
        std::vector<uint16_t> v_raw(static_cast<size_t>(M_ALL * NKV * HD), 0);
        std::vector<uint16_t> qw(HD), kw(HD);
        std::vector<float> mu_bias(static_cast<size_t>(NKV * HD));
        for (auto& x : mu_bias) x = unif(-2.0f, 2.0f);
        for (int64_t m = 0; m < M_ALL; ++m) {
            for (int64_t h = 0; h < NQ; ++h)
                for (int64_t d = 0; d < HD; ++d)
                    q_raw[static_cast<size_t>((m * NQ + h) * HD + d)] = rad_f32_to_bf16(unif(-0.8f, 0.8f));
            const float bmul = (m < CTX0) ? 1.0f : 0.7f;
            for (int64_t kh = 0; kh < NKV; ++kh)
                for (int64_t d = 0; d < HD; ++d)
                    k_raw[static_cast<size_t>((m * NKV + kh) * HD + d)] =
                        rad_f32_to_bf16(bmul * mu_bias[static_cast<size_t>(kh * HD + d)] + unif(-0.35f, 0.35f));
        }
        for (int64_t d = 0; d < HD; ++d) {
            qw[static_cast<size_t>(d)] = rad_f32_to_bf16(unif(0.7f, 1.3f));
            kw[static_cast<size_t>(d)] = rad_f32_to_bf16(unif(0.7f, 1.3f));
        }
        std::vector<int32_t> pos(static_cast<size_t>(M_ALL));
        std::vector<int32_t> sm(static_cast<size_t>(M_ALL));
        for (int64_t i = 0; i < CTX0; ++i) { pos[static_cast<size_t>(i)] = static_cast<int32_t>(i); sm[static_cast<size_t>(i)] = static_cast<int32_t>(i); }
        for (int64_t i = 0; i < CTX1; ++i) { pos[static_cast<size_t>(CTX0 + i)] = static_cast<int32_t>(i); sm[static_cast<size_t>(CTX0 + i)] = static_cast<int32_t>(NBLK_SEQ * BS + i); }
        std::vector<int32_t> cu_all = { 0, static_cast<int32_t>(CTX0), static_cast<int32_t>(M_ALL) };
        std::vector<int32_t> su_all = { static_cast<int32_t>(CTX0), static_cast<int32_t>(CTX1) };
        /* Pitched sidx [2, 2] with stride 2: seq 0 -> slot 0, seq 1 -> slot 1. */
        std::vector<int32_t> sidx_p = { 0, 99, 1, 99 };
        std::vector<int32_t> st_buf(static_cast<size_t>(NSEQ * NKV * RAD_PROKV_STATE_ROWS * HD), 0);
        std::vector<uint8_t> kv_buf(static_cast<size_t>(NBLK * NKV * BS * row_b), 0);

        RadParam up[] = {
            P_I("M", M_ALL), P_I("head_dim", HD), P_I("n_head_kv", NKV),
            P_F("eps", 1e-6), P_F("wadd", 0.0), P_S("dtype", "bf16"),
            P_I("n_sink", 4), P_I("prokv", 1),
        };
        RadTensor ut[] = {
            make_2d(k_raw.data(), RAD_BF16, M_ALL, NKV * HD),
            make_1d(kw.data(), RAD_BF16, HD),
            make_1d(pos.data(), RAD_I32, M_ALL),
            make_1d(cu_all.data(), RAD_I32, NSEQ + 1),
            make_2d(sidx_p.data(), RAD_I32, NSEQ, 2),
            make_4d(st_buf.data(), RAD_I32, NSEQ, NKV, RAD_PROKV_STATE_ROWS, HD),
        };
        RadArgs ua { ut, 6, up, 8, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok = launch_ref_ok(ref, "gemma4_prokv_update", ua);
        /* Deliberately clear RAD_PROKV_F_ACTIVE on seq 1 head 1 to test mixed active/inactive in one tile. */
        if (ok) {
            const size_t fl_off = ((1u * static_cast<size_t>(NKV) + 1u) * RAD_PROKV_STATE_ROWS + 6u) * HD;
            st_buf[fl_off] = RAD_PROKV_F_FROZEN;
        }
        RadParam qp[] = {
            P_I("M", M_ALL), P_I("head_dim", HD), P_I("n_head", NQ), P_I("n_head_kv", NKV),
            P_F("theta", 1000000.0), P_F("eps", 1e-6), P_F("scale", 1.0), P_S("mode", "neox"),
            P_I("rotary_dim", 128), P_S("ladder", "head"), P_F("wadd", 0.0), P_F("q_mult", 1.0),
            P_I("v_from_k", 1), P_S("dtype", "bf16"), P_I("v_norm", 0), P_I("block_size", BS),
            P_S("kv_dtype", "i6-4r"), P_I("n_sink", 4), P_I("prokv", 1),
        };
        RadTensor qt[] = {
            make_2d(q_raw.data(), RAD_BF16, M_ALL, NQ * HD),
            make_2d(k_raw.data(), RAD_BF16, M_ALL, NKV * HD),
            make_2d(v_raw.data(), RAD_BF16, M_ALL, NKV * HD),
            make_1d(pos.data(), RAD_I32, M_ALL),
            make_1d(qw.data(), RAD_BF16, HD),
            make_1d(kw.data(), RAD_BF16, HD),
            make_1d(sm.data(), RAD_I32, M_ALL),
            make_4d(kv_buf.data(), KVDT, NBLK, NKV, BS, row_e),
            make_1d(cu_all.data(), RAD_I32, NSEQ + 1),
            make_1d(su_all.data(), RAD_I32, NSEQ),
            make_2d(sidx_p.data(), RAD_I32, NSEQ, 2),
            make_4d(st_buf.data(), RAD_I32, NSEQ, NKV, RAD_PROKV_STATE_ROWS, HD),
        };
        RadArgs qa { qt, 12, qp, 19, nullptr, 0, nullptr, 0, 1, -1, 0 };
        ok = ok && launch_ref_ok(ref, "gemma4_prokv_qnr_store", qa);

        /* Pack 3 rows from seq 0 + 2 rows from seq 1 = 5 rows -> 5*4 = 20 items > 16 (multi-seq TC512 tile!),
         * with pitched Q (row stride = NQ*HD + 1024, mimicking fused QKV column slice) and non-unit k/v_descale. */
        constexpr int64_t Q0 = 3, Q1 = 2, QTOT = Q0 + Q1;
        constexpr int64_t Q_PITCH = NQ * HD + 1024;
        std::vector<uint16_t> q_pitched(static_cast<size_t>(QTOT * Q_PITCH), 0x3F80u);
        for (int64_t i = 0; i < Q0; ++i) {
            std::memcpy(q_pitched.data() + i * Q_PITCH,
                        q_raw.data() + (CTX0 - Q0 + i) * NQ * HD,
                        static_cast<size_t>(NQ * HD) * 2);
        }
        for (int64_t i = 0; i < Q1; ++i) {
            std::memcpy(q_pitched.data() + (Q0 + i) * Q_PITCH,
                        q_raw.data() + (CTX0 + CTX1 - Q1 + i) * NQ * HD,
                        static_cast<size_t>(NQ * HD) * 2);
        }
        auto make_pitched_q = [&](void* ptr) {
            RadTensor t{};
            t.data = ptr; t.dtype = RAD_BF16; t.rank = 3;
            t.shape[0] = QTOT; t.shape[1] = NQ; t.shape[2] = HD;
            t.stride[0] = Q_PITCH; t.stride[1] = HD; t.stride[2] = 1;
            return t;
        };
        std::vector<int32_t> bt = { 0, 1, 2, 3 };
        std::vector<int32_t> cu_q = { 0, static_cast<int32_t>(Q0), static_cast<int32_t>(QTOT) };
        std::vector<float> kdes = { 1.35f, 0.90f, 1.15f, 0.75f };
        std::vector<float> vdes = { 0.82f, 1.20f, 0.95f, 1.10f };
        std::vector<uint16_t> o_ref(static_cast<size_t>(QTOT * NQ * HD), 0);
        std::vector<uint16_t> o_gpu(static_cast<size_t>(QTOT * NQ * HD), 0);
        RadParam ap[] = {
            P_I("q_len", QTOT), P_I("head_dim", HD), P_I("gqa", GQA),
            P_I("block_size", BS), P_I("causal", 1), P_I("window", 0),
            P_S("q_dtype", "bf16"), P_S("kv_dtype", "i6-4r"), P_F("scale", 1.0),
            P_I("n_head", NQ), P_I("n_sink", 4), P_I("prokv", 1),
            P_F("theta", 1000000.0), P_F("rope_scale", 1.0), P_I("rotary_dim", 128),
            P_S("ladder", "head"), P_I("max_ctx", CTX0), P_I("max_seqs", NSEQ),
        };
        RadTensor rt[] = {
            make_pitched_q(q_pitched.data()),
            make_4d(kv_buf.data(), KVDT, NBLK, NKV, BS, row_e),
            make_2d(bt.data(), RAD_I32, NSEQ, NBLK_SEQ),
            make_1d(su_all.data(), RAD_I32, NSEQ),
            make_2d(kdes.data(), RAD_F32, NSEQ, NKV),
            make_2d(vdes.data(), RAD_F32, NSEQ, NKV),
            make_1d(cu_q.data(), RAD_I32, NSEQ + 1),
            make_2d(o_ref.data(), RAD_BF16, QTOT, NQ * HD),
            make_2d(sidx_p.data(), RAD_I32, NSEQ, 2),
            make_4d(st_buf.data(), RAD_I32, NSEQ, NKV, RAD_PROKV_STATE_ROWS, HD),
        };
        RadArgs ra { rt, 10, ap, 18, nullptr, 0, nullptr, 0, 1, -1, 0 };
        ok = ok && launch_ref_ok(ref, "attn_paged_prokv", ra);

        DevBuf dq(q_pitched.size() * 2), dkv(kv_buf.size()), dbt(bt.size() * 4),
               dsu(su_all.size() * 4), dkd(kdes.size() * 4), dvd(vdes.size() * 4),
               dcu(cu_q.size() * 4), dout(o_gpu.size() * 2), dsi(sidx_p.size() * 4),
               dst(st_buf.size() * 4);
        ok = ok && dq.upload(q_pitched.data()) && dkv.upload(kv_buf.data()) && dbt.upload(bt.data()) &&
             dsu.upload(su_all.data()) && dkd.upload(kdes.data()) && dvd.upload(vdes.data()) &&
             dcu.upload(cu_q.data()) && dsi.upload(sidx_p.data()) && dst.upload(st_buf.data());
        RadTensor gt[] = {
            make_pitched_q(dq.ptr),
            make_4d(dkv.ptr, KVDT, NBLK, NKV, BS, row_e),
            make_2d(dbt.ptr, RAD_I32, NSEQ, NBLK_SEQ),
            make_1d(dsu.ptr, RAD_I32, NSEQ),
            make_2d(dkd.ptr, RAD_F32, NSEQ, NKV),
            make_2d(dvd.ptr, RAD_F32, NSEQ, NKV),
            make_1d(dcu.ptr, RAD_I32, NSEQ + 1),
            make_2d(dout.ptr, RAD_BF16, QTOT, NQ * HD),
            make_2d(dsi.ptr, RAD_I32, NSEQ, 2),
            make_4d(dst.ptr, RAD_I32, NSEQ, NKV, RAD_PROKV_STATE_ROWS, HD),
        };
        RadArgs ga { gt, 10, ap, 18, nullptr, 0, nullptr, 0, 1, -1, 0 };
        ok = ok && launch_bw_ok(bw, "bw_attn_paged_prokv", ga, s) && dout.download(o_gpu.data());
        ErrStats e{};
        if (!g_dry_run) {
            e = diff_bf16(o_gpu, o_ref);
            ok = ok && e.nonfinite == 0 && e.max_abs < 0.12 && e.rmse < 1.2e-2;
        }
        report("prokv_edge_multiseq_tc512_pitched_descale", "attn_paged_prokv", ok, e.max_abs, 0.12);

        /* Edge 2: Rectangular (cu_seqlens == nullptr) GQA (q_len=1) and TC512 (q_len=4) with n_seq=2. */
        for (int64_t fql : { int64_t(1), int64_t(4) }) {
            const int64_t nrows = NSEQ * fql;
            std::vector<uint16_t> qr(static_cast<size_t>(nrows * NQ * HD));
            for (int64_t i = 0; i < fql; ++i) {
                std::memcpy(qr.data() + i * NQ * HD,
                            q_raw.data() + (CTX0 - fql + i) * NQ * HD, static_cast<size_t>(NQ * HD) * 2);
                std::memcpy(qr.data() + (fql + i) * NQ * HD,
                            q_raw.data() + (CTX0 + CTX1 - fql + i) * NQ * HD, static_cast<size_t>(NQ * HD) * 2);
            }
            std::vector<uint16_t> or2(static_cast<size_t>(nrows * NQ * HD), 0);
            std::vector<uint16_t> og2(static_cast<size_t>(nrows * NQ * HD), 0);
            RadTensor t_nil{};
            RadParam ap2[] = {
                P_I("q_len", fql), P_I("head_dim", HD), P_I("gqa", GQA),
                P_I("block_size", BS), P_I("causal", 1), P_I("window", 0),
                P_S("q_dtype", "bf16"), P_S("kv_dtype", "i6-4r"), P_F("scale", 1.0),
                P_I("n_head", NQ), P_I("n_sink", 4), P_I("prokv", 1),
                P_F("theta", 1000000.0), P_F("rope_scale", 1.0), P_I("rotary_dim", 128),
                P_S("ladder", "head"), P_I("max_ctx", CTX0), P_I("max_seqs", NSEQ),
            };
            RadTensor rt2[] = {
                make_2d(qr.data(), RAD_BF16, nrows, NQ * HD),
                make_4d(kv_buf.data(), KVDT, NBLK, NKV, BS, row_e),
                make_2d(bt.data(), RAD_I32, NSEQ, NBLK_SEQ),
                make_1d(su_all.data(), RAD_I32, NSEQ),
                t_nil, t_nil, t_nil,
                make_2d(or2.data(), RAD_BF16, nrows, NQ * HD),
                make_2d(sidx_p.data(), RAD_I32, NSEQ, 2),
                make_4d(st_buf.data(), RAD_I32, NSEQ, NKV, RAD_PROKV_STATE_ROWS, HD),
            };
            RadArgs ra2 { rt2, 10, ap2, 18, nullptr, 0, nullptr, 0, 1, -1, 0 };
            bool ok2 = launch_ref_ok(ref, "attn_paged_prokv", ra2);
            DevBuf dq2(qr.size() * 2), dout2(og2.size() * 2);
            ok2 = ok2 && dq2.upload(qr.data());
            RadTensor gt2[] = {
                make_2d(dq2.ptr, RAD_BF16, nrows, NQ * HD),
                make_4d(dkv.ptr, KVDT, NBLK, NKV, BS, row_e),
                make_2d(dbt.ptr, RAD_I32, NSEQ, NBLK_SEQ),
                make_1d(dsu.ptr, RAD_I32, NSEQ),
                t_nil, t_nil, t_nil,
                make_2d(dout2.ptr, RAD_BF16, nrows, NQ * HD),
                make_2d(dsi.ptr, RAD_I32, NSEQ, 2),
                make_4d(dst.ptr, RAD_I32, NSEQ, NKV, RAD_PROKV_STATE_ROWS, HD),
            };
            RadArgs ga2 { gt2, 10, ap2, 18, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok2 = ok2 && launch_bw_ok(bw, "bw_attn_paged_prokv", ga2, s) && dout2.download(og2.data());
            const double tol = (fql >= 4) ? 0.10 : 0.035;
            const double rtol = (fql >= 4) ? 1e-2 : 4e-3;
            ErrStats e2{};
            if (!g_dry_run) {
                e2 = diff_bf16(og2, or2);
                ok2 = ok2 && e2.nonfinite == 0 && e2.max_abs < tol && e2.rmse < rtol;
            }
            char lbl[96];
            std::snprintf(lbl, sizeof lbl, "prokv_edge_rect_nocu_q%lld", static_cast<long long>(fql));
            report(lbl, "attn_paged_prokv", ok2, e2.max_abs, tol);
        }
    }

    /* Edge 3 & 4: Empty context (seqused == 0 -> exact 0.0f) + window=16 / causal=0 / rotary_dim=64. */
    {
        ProkvFixture fx;
        if (build_fixture(ref, 0xE3003ULL, 40, 8, RAD_I6R, 4, 1, &fx)) {
            std::vector<uint16_t> q1(fx.q_all.begin() + 39 * 8 * HD, fx.q_all.end());
            std::vector<int32_t> su0 = { 0 }, cu1 = { 0, 1 }, sidx1 = { 0 };
            std::vector<uint16_t> o_ref0(static_cast<size_t>(8 * HD), 0x3F80u);
            std::vector<uint16_t> o_gpu0(static_cast<size_t>(8 * HD), 0x3F80u);
            RadTensor t_nil{};
            RadParam ap0[] = {
                P_I("q_len", 1), P_I("head_dim", HD), P_I("gqa", 8),
                P_I("block_size", BS), P_I("causal", 1), P_I("window", 0),
                P_S("q_dtype", "bf16"), P_S("kv_dtype", "i6r"), P_F("scale", 1.0),
                P_I("n_head", 8), P_I("n_sink", 4), P_I("prokv", 1),
                P_F("theta", 1000000.0), P_F("rope_scale", 1.0), P_I("rotary_dim", 128),
                P_S("ladder", "head"), P_I("max_ctx", 40),
            };
            RadTensor rt0[] = {
                make_2d(q1.data(), RAD_BF16, 1, 8 * HD),
                make_4d(fx.kv_buf.data(), RAD_I6R, fx.n_blocks, 1, BS, fx.row_e),
                make_2d(fx.bt.data(), RAD_I32, 1, fx.n_blocks),
                make_1d(su0.data(), RAD_I32, 1),
                t_nil, t_nil,
                make_1d(cu1.data(), RAD_I32, 2),
                make_2d(o_ref0.data(), RAD_BF16, 1, 8 * HD),
                make_2d(sidx1.data(), RAD_I32, 1, 1),
                make_4d(fx.st_buf.data(), RAD_I32, 1, 1, RAD_PROKV_STATE_ROWS, HD),
            };
            RadArgs ra0 { rt0, 10, ap0, 17, nullptr, 0, nullptr, 0, 1, -1, 0 };
            bool ok0 = launch_ref_ok(ref, "attn_paged_prokv", ra0);
            DevBuf dq(q1.size() * 2), dkv(fx.kv_buf.size()), dbt(fx.bt.size() * 4),
                   dsu(4), dcu(8), dout(o_gpu0.size() * 2), dsi(4), dst(fx.st_buf.size() * 4);
            ok0 = ok0 && dq.upload(q1.data()) && dkv.upload(fx.kv_buf.data()) && dbt.upload(fx.bt.data()) &&
                  dsu.upload(su0.data()) && dcu.upload(cu1.data()) && dsi.upload(sidx1.data()) &&
                  dst.upload(fx.st_buf.data());
            RadTensor gt0[] = {
                make_2d(dq.ptr, RAD_BF16, 1, 8 * HD),
                make_4d(dkv.ptr, RAD_I6R, fx.n_blocks, 1, BS, fx.row_e),
                make_2d(dbt.ptr, RAD_I32, 1, fx.n_blocks),
                make_1d(dsu.ptr, RAD_I32, 1),
                t_nil, t_nil,
                make_1d(dcu.ptr, RAD_I32, 2),
                make_2d(dout.ptr, RAD_BF16, 1, 8 * HD),
                make_2d(dsi.ptr, RAD_I32, 1, 1),
                make_4d(dst.ptr, RAD_I32, 1, 1, RAD_PROKV_STATE_ROWS, HD),
            };
            RadArgs ga0 { gt0, 10, ap0, 17, nullptr, 0, nullptr, 0, 1, -1, 0 };
            ok0 = ok0 && launch_bw_ok(bw, "bw_attn_paged_prokv", ga0, s) && dout.download(o_gpu0.data());
            ErrStats e0{};
            if (!g_dry_run) {
                e0 = diff_bf16(o_gpu0, o_ref0);
                ok0 = ok0 && e0.nonfinite == 0 && e0.max_abs == 0.0;
            }
            report("prokv_edge_empty_ctx_zero", "attn_paged_prokv", ok0, e0.max_abs, 0.0);

            /* Sliding window=16, causal=0, rotary_dim=64 on TC512 (q_len=8, gqa=8). */
            std::vector<uint16_t> q8(fx.q_all.begin() + 32 * 8 * HD, fx.q_all.end());
            std::vector<int32_t> su40 = { 40 }, cu8 = { 0, 8 };
            std::vector<uint16_t> o_refw(static_cast<size_t>(8 * 8 * HD), 0);
            std::vector<uint16_t> o_gpuw(static_cast<size_t>(8 * 8 * HD), 0);
            RadParam apw[] = {
                P_I("q_len", 8), P_I("head_dim", HD), P_I("gqa", 8),
                P_I("block_size", BS), P_I("causal", 0), P_I("window", 16),
                P_S("q_dtype", "bf16"), P_S("kv_dtype", "i6r"), P_F("scale", 1.0),
                P_I("n_head", 8), P_I("n_sink", 4), P_I("prokv", 1),
                P_F("theta", 1000000.0), P_F("rope_scale", 1.0), P_I("rotary_dim", 64),
                P_S("ladder", "head"), P_I("max_ctx", 40),
            };
            RadTensor rtw[] = {
                make_2d(q8.data(), RAD_BF16, 8, 8 * HD),
                make_4d(fx.kv_buf.data(), RAD_I6R, fx.n_blocks, 1, BS, fx.row_e),
                make_2d(fx.bt.data(), RAD_I32, 1, fx.n_blocks),
                make_1d(su40.data(), RAD_I32, 1),
                t_nil, t_nil,
                make_1d(cu8.data(), RAD_I32, 2),
                make_2d(o_refw.data(), RAD_BF16, 8, 8 * HD),
                make_2d(sidx1.data(), RAD_I32, 1, 1),
                make_4d(fx.st_buf.data(), RAD_I32, 1, 1, RAD_PROKV_STATE_ROWS, HD),
            };
            RadArgs raw { rtw, 10, apw, 17, nullptr, 0, nullptr, 0, 1, -1, 0 };
            bool okw = launch_ref_ok(ref, "attn_paged_prokv", raw);
            DevBuf dqw(q8.size() * 2), dsuw(4), dcuw(8), doutw(o_gpuw.size() * 2);
            okw = okw && dqw.upload(q8.data()) && dsuw.upload(su40.data()) && dcuw.upload(cu8.data());
            RadTensor gtw[] = {
                make_2d(dqw.ptr, RAD_BF16, 8, 8 * HD),
                make_4d(dkv.ptr, RAD_I6R, fx.n_blocks, 1, BS, fx.row_e),
                make_2d(dbt.ptr, RAD_I32, 1, fx.n_blocks),
                make_1d(dsuw.ptr, RAD_I32, 1),
                t_nil, t_nil,
                make_1d(dcuw.ptr, RAD_I32, 2),
                make_2d(doutw.ptr, RAD_BF16, 8, 8 * HD),
                make_2d(dsi.ptr, RAD_I32, 1, 1),
                make_4d(dst.ptr, RAD_I32, 1, 1, RAD_PROKV_STATE_ROWS, HD),
            };
            RadArgs gaw { gtw, 10, apw, 17, nullptr, 0, nullptr, 0, 1, -1, 0 };
            okw = okw && launch_bw_ok(bw, "bw_attn_paged_prokv", gaw, s) && doutw.download(o_gpuw.data());
            ErrStats ew{};
            if (!g_dry_run) {
                ew = diff_bf16(o_gpuw, o_refw);
                okw = okw && ew.nonfinite == 0 && ew.max_abs < 0.10 && ew.rmse < 1e-2;
            }
            report("prokv_edge_window16_noncausal_rot64", "attn_paged_prokv", okw, ew.max_abs, 0.10);
        } else {
            fail_msg("prokv_edge_empty_ctx_zero", "fixture build failed");
        }
    }

    /* Edge 5: gemma4_prokv_update(prokv=0) flag-clear + gemma4_prokv_qnr_store(nq=0, pitched K/V). */
    {
        constexpr int64_t M = 8, NKV = 1, NBLK = 1;
        SplitMix64 rng(0xE5005ULL);
        auto unif = [&](float lo, float hi) -> float {
            const double u = static_cast<double>(rng() >> 11) * (1.0 / 9007199254740992.0);
            return lo + static_cast<float>(u) * (hi - lo);
        };
        std::vector<uint16_t> k_in(static_cast<size_t>(M * (HD + 64)), 0);
        std::vector<uint16_t> v_in(static_cast<size_t>(M * (HD + 64)), 0);
        std::vector<uint16_t> qw(HD), kw(HD);
        for (int64_t m = 0; m < M; ++m)
            for (int64_t d = 0; d < HD; ++d)
                k_in[static_cast<size_t>(m * (HD + 64) + d)] = rad_f32_to_bf16(unif(-1.0f, 1.0f));
        for (int64_t d = 0; d < HD; ++d) {
            qw[static_cast<size_t>(d)] = rad_f32_to_bf16(1.0f);
            kw[static_cast<size_t>(d)] = rad_f32_to_bf16(1.0f);
        }
        std::vector<int32_t> pos = { 0, 1, 2, 3, 4, 5, 6, 7 };
        std::vector<int32_t> sm  = { 0, 1, 2, 3, 4, 5, 6, 7 };
        std::vector<int32_t> cu  = { 0, 8 }, su = { 8 }, sidx = { 0 };
        /* Seed stale active + sink flags in state; update(prokv=0) must clear them to RAD_PROKV_F_FROZEN. */
        std::vector<int32_t> st_ref(static_cast<size_t>(RAD_PROKV_STATE_ROWS * HD), 0);
        st_ref[6 * HD] = RAD_PROKV_F_FROZEN | RAD_PROKV_F_ACTIVE | 0xF0;
        std::vector<int32_t> st_gpu = st_ref;

        auto make_pk = [&](void* ptr) {
            RadTensor t{};
            t.data = ptr; t.dtype = RAD_BF16; t.rank = 3;
            t.shape[0] = M; t.shape[1] = NKV; t.shape[2] = HD;
            t.stride[0] = HD + 64; t.stride[1] = HD; t.stride[2] = 1;
            return t;
        };
        RadParam up0[] = {
            P_I("M", M), P_I("head_dim", HD), P_I("n_head_kv", NKV),
            P_F("eps", 1e-6), P_F("wadd", 0.0), P_S("dtype", "bf16"),
            P_I("n_sink", 4), P_I("prokv", 0),
        };
        RadTensor urt[] = {
            make_pk(k_in.data()), make_1d(kw.data(), RAD_BF16, HD),
            make_1d(pos.data(), RAD_I32, M), make_1d(cu.data(), RAD_I32, 2),
            make_2d(sidx.data(), RAD_I32, 1, 1),
            make_4d(st_ref.data(), RAD_I32, 1, NKV, RAD_PROKV_STATE_ROWS, HD),
        };
        RadArgs ura { urt, 6, up0, 8, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok_u = launch_ref_ok(ref, "gemma4_prokv_update", ura);
        DevBuf dk(k_in.size() * 2), dkw(HD * 2), dpos(M * 4), dcu(8), dsi(4), dst(st_gpu.size() * 4);
        ok_u = ok_u && dk.upload(k_in.data()) && dkw.upload(kw.data()) && dpos.upload(pos.data()) &&
               dcu.upload(cu.data()) && dsi.upload(sidx.data()) && dst.upload(st_gpu.data());
        RadTensor ugt[] = {
            make_pk(dk.ptr), make_1d(dkw.ptr, RAD_BF16, HD),
            make_1d(dpos.ptr, RAD_I32, M), make_1d(dcu.ptr, RAD_I32, 2),
            make_2d(dsi.ptr, RAD_I32, 1, 1),
            make_4d(dst.ptr, RAD_I32, 1, NKV, RAD_PROKV_STATE_ROWS, HD),
        };
        RadArgs uga { ugt, 6, up0, 8, nullptr, 0, nullptr, 0, 1, -1, 0 };
        ok_u = ok_u && launch_bw_ok(bw, "bw_gemma4_prokv_update", uga, s) && dst.download(st_gpu.data());
        if (!g_dry_run) ok_u = ok_u && (st_gpu[6 * HD] == RAD_PROKV_F_FROZEN) && (st_ref[6 * HD] == RAD_PROKV_F_FROZEN);
        report("prokv_edge_update_prokv0_clear", "gemma4_prokv_update", ok_u, ok_u ? 0.0 : 1.0, 0.0);

        /* QNR store with nq=0 (KV-only store) and pitched K/V. */
        const int64_t row_e = rad_kv_row_elems(RAD_BF16, HD);
        std::vector<uint16_t> q_dummy(HD, 0);
        std::vector<uint16_t> k_ref = k_in, v_ref = v_in, k_gpu = k_in, v_gpu = v_in;
        std::vector<uint16_t> kv_ref(static_cast<size_t>(NBLK * NKV * BS * row_e), 0);
        std::vector<uint16_t> kv_gpu(static_cast<size_t>(NBLK * NKV * BS * row_e), 0);
        RadParam qp0[] = {
            P_I("M", M), P_I("head_dim", HD), P_I("n_head", 0), P_I("n_head_kv", NKV),
            P_F("theta", 1000000.0), P_F("eps", 1e-6), P_F("scale", 1.0), P_S("mode", "neox"),
            P_I("rotary_dim", 128), P_S("ladder", "head"), P_F("wadd", 0.0), P_F("q_mult", 1.0),
            P_I("v_from_k", 1), P_S("dtype", "bf16"), P_I("v_norm", 0), P_I("block_size", BS),
            P_S("kv_dtype", "bf16"), P_I("n_sink", 4), P_I("prokv", 0),
        };
        RadTensor qrt[] = {
            make_2d(q_dummy.data(), RAD_BF16, M, 0),
            make_pk(k_ref.data()), make_pk(v_ref.data()),
            make_1d(pos.data(), RAD_I32, M), make_1d(qw.data(), RAD_BF16, HD),
            make_1d(kw.data(), RAD_BF16, HD), make_1d(sm.data(), RAD_I32, M),
            make_4d(kv_ref.data(), RAD_BF16, NBLK, NKV, BS, row_e),
            make_1d(cu.data(), RAD_I32, 2), make_1d(su.data(), RAD_I32, 1),
            make_2d(sidx.data(), RAD_I32, 1, 1),
            make_4d(st_ref.data(), RAD_I32, 1, NKV, RAD_PROKV_STATE_ROWS, HD),
        };
        RadArgs qra { qrt, 12, qp0, 19, nullptr, 0, nullptr, 0, 1, -1, 0 };
        bool ok_q = launch_ref_ok(ref, "gemma4_prokv_qnr_store", qra);
        DevBuf dq0(2), dv(v_gpu.size() * 2), dqw(HD * 2), dsm(M * 4), dkv0(kv_gpu.size() * 2), dsu(4);
        ok_q = ok_q && dk.upload(k_gpu.data()) && dv.upload(v_gpu.data()) && dqw.upload(qw.data()) &&
               dsm.upload(sm.data()) && dkv0.upload(kv_gpu.data()) && dsu.upload(su.data());
        RadTensor qgt[] = {
            make_2d(dq0.ptr, RAD_BF16, M, 0),
            make_pk(dk.ptr), make_pk(dv.ptr),
            make_1d(dpos.ptr, RAD_I32, M), make_1d(dqw.ptr, RAD_BF16, HD),
            make_1d(dkw.ptr, RAD_BF16, HD), make_1d(dsm.ptr, RAD_I32, M),
            make_4d(dkv0.ptr, RAD_BF16, NBLK, NKV, BS, row_e),
            make_1d(dcu.ptr, RAD_I32, 2), make_1d(dsu.ptr, RAD_I32, 1),
            make_2d(dsi.ptr, RAD_I32, 1, 1),
            make_4d(dst.ptr, RAD_I32, 1, NKV, RAD_PROKV_STATE_ROWS, HD),
        };
        RadArgs qga { qgt, 12, qp0, 19, nullptr, 0, nullptr, 0, 1, -1, 0 };
        ok_q = ok_q && launch_bw_ok(bw, "bw_gemma4_prokv_qnr_store", qga, s) &&
               dkv0.download(kv_gpu.data());
        ErrStats eq{};
        if (!g_dry_run) {
            eq = diff_bf16(kv_gpu, kv_ref);
            ok_q = ok_q && eq.nonfinite == 0 && eq.max_abs < 2e-2;
        }
        report("prokv_edge_qnr_nq0_pitched", "gemma4_prokv_qnr_store", ok_q, eq.max_abs, 2e-2);
    }
}

}  /* namespace bw_prokv_st */

void test_v340_gemma4_prokv(const LoadedPlugin& bw, const LoadedPlugin& ref, cudaStream_t s) {
    /* 1. gemma4_prokv_update (1 config) */
    bw_prokv_st::test_update(bw, ref, s);

    /* 2. gemma4_prokv_qnr_store (all 5 KV dtypes) */
    bw_prokv_st::test_qnr_store(bw, ref, s);

    /* 3 & 4. Expanded shape hook checks for attn_paged_prokv and attn_paged_prokv_tree
     * (operands 8/9 & 9/10 for bf16 + i8, plus RAD_E_UNSUPPORTED on rotated KV dtypes). */
    {
        const RadKernelInfo* ka = bw.find_kernel("bw_attn_paged_prokv");
        const RadKernelInfo* kt = bw.find_kernel("bw_attn_paged_prokv_tree");
        bool ok_sh = (ka && ka->opd_shape && kt && kt->opd_shape);
        for (const char* dt_ok : { "bf16", "i8" }) {
            RadParam sp[] = {
                P_I("q_len", 8), P_I("head_dim", 512), P_I("gqa", 8),
                P_I("block_size", 16), P_I("causal", 1), P_I("window", 0),
                P_S("q_dtype", "bf16"), P_S("kv_dtype", dt_ok), P_I("n_head", 16),
            };
            RadOpdDesc da8{}, da9{}, dt9{}, dt10{};
            ok_sh = ok_sh &&
                    ka->opd_shape(sp, 9, 8, &da8) == RAD_OK && da8.dtype == RAD_I32 && da8.rank == 2 &&
                    ka->opd_shape(sp, 9, 9, &da9) == RAD_OK && da9.dtype == RAD_I32 && da9.rank == 4 &&
                    da9.shape[1] == 2 && da9.shape[2] == RAD_PROKV_STATE_ROWS && da9.shape[3] == 512 &&
                    kt->opd_shape(sp, 9, 9, &dt9) == RAD_OK && dt9.dtype == RAD_I32 && dt9.rank == 2 &&
                    kt->opd_shape(sp, 9, 10, &dt10) == RAD_OK && dt10.dtype == RAD_I32 && dt10.rank == 4 &&
                    dt10.shape[1] == 2 && dt10.shape[2] == RAD_PROKV_STATE_ROWS && dt10.shape[3] == 512;
        }
        for (const char* dt_rot : { "i4r", "i6r", "i6-4r" }) {
            RadParam sp[] = {
                P_I("q_len", 8), P_I("head_dim", 512), P_I("gqa", 8),
                P_I("block_size", 16), P_I("causal", 1), P_I("window", 0),
                P_S("q_dtype", "bf16"), P_S("kv_dtype", dt_rot), P_I("n_head", 16),
            };
            RadOpdDesc dummy{};
            ok_sh = ok_sh &&
                    ka->opd_shape(sp, 9, 9, &dummy) == RAD_E_UNSUPPORTED &&
                    kt->opd_shape(sp, 9, 10, &dummy) == RAD_E_UNSUPPORTED;
        }
        report("prokv_attn_shape_hooks", "attn_paged_prokv", ok_sh, ok_sh ? 0.0 : 1.0, 0.0);
    }

    /* 5. Adversarial & production edge-case parity suite (multi-seq TC512, pitched Q/sidx,
     * descale, rectangular !cu_seqlens, seqused==0, window/non-causal/rot64, prokv=0, nq=0). */
    bw_prokv_st::test_edge_cases(bw, ref, s);

    /* 6. Full 50 attention configurations: GQA in {1,2,4,8,16} x {bf16, i8, i4r, i6r, i6-4r} x {attn, tree}
     * (total 52+ PRO-KV configurations mirroring libr4d/r4d_selftest_prokv.h + expanded TC512 Split-KV). */
    const uint32_t dts[5] = { RAD_BF16, RAD_I8, RAD_I4R, RAD_I6R, RAD_I6_4R };
    const int64_t gqas[5] = { 1, 2, 4, 8, 16 };
    for (int64_t g : gqas) {
        for (uint32_t dt : dts) {
            bw_prokv_st::test_attn_one(bw, ref, s, g, dt);
            bw_prokv_st::test_tree_one(bw, ref, s, g, dt);
        }
    }
}

#endif /* RAD_OMNI_ONLY */
