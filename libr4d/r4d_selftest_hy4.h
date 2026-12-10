/* r4d_selftest_hy4.h -- Live GPU-vs-libref parity tests for Hy4-Flash libr4d kernels.
 * Included inside libr4d/r4d_selftest.cpp right before device_phase(). */
#pragma once

namespace hy4st {

static std::vector<float> bf16_vec_to_f32(const std::vector<uint16_t>& v) {
    std::vector<float> o(v.size());
    for (size_t i = 0; i < v.size(); ++i) o[i] = h_bf16(v[i]);
    return o;
}

static double rel_l2_f32(const std::vector<float>& got, const std::vector<float>& want) {
    double e = 0.0, r = 0.0;
    for (size_t i = 0; i < want.size(); ++i) {
        const double d = (double)got[i] - (double)want[i];
        e += d * d;
        r += (double)want[i] * (double)want[i];
    }
    return r > 0.0 ? std::sqrt(e / r) : std::sqrt(e);
}

static bool launch_both_bf16(const Plugin& pl, const char* row_name, const char* ref_op,
                             const std::vector<RadTensor>& gpu_ts,
                             const std::vector<RadTensor>& ref_ts,
                             const std::vector<RadParam>& ps,
                             const void* gpu_out, const std::vector<uint16_t>& ref_out,
                             double max_rel_l2 = 1e-2, const char* tag = nullptr) {
    const RadKernelInfo* gr = require_row(pl, row_name, tag ? tag : row_name);
    if (!gr) return false;
    const RadKernelInfo* rr = find_libref_row(ref_op);
    if (!rr) {
        skip(tag ? tag : row_name, "libref row unavailable");
        return false;
    }
    const int rc_g = st_r4d_launch(gr, gpu_ts, ps);
    const hipError_t sy = hipDeviceSynchronize();
    if (rc_g != RAD_OK || sy != hipSuccess) {
        ok(tag ? tag : row_name, false, fmt("gpu rc=%d sync=%d", rc_g, (int)sy));
        return false;
    }
    RadArgs ra = make_args(ref_ts, ps);
    const int rc_r = rr->launch(&ra, nullptr);
    if (rc_r != RAD_OK) {
        ok(tag ? tag : row_name, false, fmt("libref rc=%d", rc_r));
        return false;
    }
    const std::vector<float> got = dget_bf16(gpu_out, ref_out.size());
    const std::vector<float> want = bf16_vec_to_f32(ref_out);
    const double rl = st_rel_l2_bf16(got, want);
    ok(fmt("%s vs libref (rel_l2=%.3g)", tag ? tag : row_name, rl).c_str(),
       std::isfinite(rl) && rl <= max_rel_l2, fmt("rel_l2=%.4g > %.3g", rl, max_rel_l2));
    return std::isfinite(rl) && rl <= max_rel_l2;
}

/* 1. gate_mul_bf16: y = round(f32(a) * sigmoid(f32(g))) */
static void gate_mul_case(const Plugin& pl) {
    for (auto [M, n] : std::vector<std::pair<int64_t, int64_t>>{ { 7, 137 }, { 16, 256 } }) {
        auto a = fill_rand_bf16((size_t)(M * n), 0x4101u + (uint64_t)n, 1.5f);
        auto g = fill_rand_bf16((size_t)(M * n), 0x4102u + (uint64_t)n, 2.0f);
        std::vector<uint16_t> y_ref((size_t)(M * n), 0);
        void *da = dput(a), *dg = dput(g), *dy = dalloc(y_ref.size() * 2);
        std::vector<RadParam> ps = { PI("M", M), PI("n", n), PS("dtype", "bf16") };
        launch_both_bf16(pl, "gate_mul_bf16", "gate_mul",
                         { T(da, RAD_BF16, { M, n }), T(dg, RAD_BF16, { M, n }), T(dy, RAD_BF16, { M, n }) },
                         { T(a.data(), RAD_BF16, { M, n }), T(g.data(), RAD_BF16, { M, n }), T(y_ref.data(), RAD_BF16, { M, n }) },
                         ps, dy, y_ref, 5e-3, fmt("gate_mul_bf16 %lldx%lld", (long long)M, (long long)n).c_str());
        dfree_all();
    }
}

/* 2. iota & sub_i32 (r4d_idx_util.hip) */
static void iota_case(const Plugin& pl) {
    FIND_ROW_OR_RETURN(r, pl, "iota");
    for (int period : { 0, 4 }) {
        for (int chain : { 0, 1 }) {
            const int64_t n = 37;
            const int64_t start = 5, step = 3;
            void* dy = dalloc((size_t)n * sizeof(int32_t));
            std::vector<RadParam> ps = { PI("start", start), PI("step", step),
                                         PI("period", period), PI("chain", chain) };
            const int rc = st_r4d_launch(r, { T(dy, RAD_I32, { n }) }, ps);
            const hipError_t sy = hipDeviceSynchronize();
            auto got = dget<int32_t>(dy, (size_t)n);
            int bad = 0;
            for (int64_t i = 0; i < n; ++i) {
                const int32_t want = (int32_t)(start + (period > 0 ? (i % period) : i) * step);
                if (got[(size_t)i] != want) ++bad;
            }
            ok(fmt("iota period=%d chain=%d", period, chain).c_str(),
               rc == RAD_OK && sy == hipSuccess && bad == 0,
               fmt("rc=%d sync=%d bad=%d", rc, (int)sy, bad));
            dfree_all();
        }
    }
}

static void sub_i32_case(const Plugin& pl) {
    FIND_ROW_OR_RETURN(r, pl, "sub_i32");
    const int64_t n = 65;
    std::vector<int32_t> x((size_t)n), sc = { 17 };
    for (int64_t i = 0; i < n; ++i) x[(size_t)i] = (int32_t)(i * 7 - 50);
    void *dx = dput(x), *ds = dput(sc), *dy = dalloc((size_t)n * sizeof(int32_t));
    const int rc = st_r4d_launch(r, { T(dx, RAD_I32, { n }), T(ds, RAD_I32, { 1 }), T(dy, RAD_I32, { n }) }, {});
    const hipError_t sy = hipDeviceSynchronize();
    auto got = dget<int32_t>(dy, (size_t)n);
    int bad = 0;
    for (int64_t i = 0; i < n; ++i)
        if (got[(size_t)i] != x[(size_t)i] - sc[0]) ++bad;
    ok("sub_i32 exact", rc == RAD_OK && sy == hipSuccess && bad == 0,
       fmt("rc=%d sync=%d bad=%d", rc, (int)sy, bad));
    dfree_all();
}

/* 3. ihc_pre_bf16, ihc_post_bf16, rmsnorm_ihc_junction_bf16 (r4d_ihc_bf16.hip) */
static void ihc_pre_case(const Plugin& pl) {
    const int64_t M = 5, n = 256, hc = 4, W = hc * n;
    for (bool with_post : { true, false }) {
        const int64_t rows = with_post ? 2 * hc : hc;
        auto h = fill_rand_bf16((size_t)(M * W), 0x4201u + with_post, 0.5f);
        auto fn = fill_rand_f32((size_t)(rows * W), 0x4202u + with_post, 0.1f);
        auto sc = fill_rand_f32((size_t)(with_post ? 2 : 1), 0x4203u, 0.5f);
        auto bs = fill_rand_f32((size_t)rows, 0x4204u, 0.5f);
        std::vector<uint16_t> x_ref((size_t)(M * n), 0);
        std::vector<float> p_ref((size_t)(M * hc), 0.0f);
        void *dh = dput(h), *dfn = dput(fn), *dsc = dput(sc), *dbs = dput(bs);
        void *dx = dalloc(x_ref.size() * 2);
        void *dp = with_post ? dalloc(p_ref.size() * 4) : nullptr;
        std::vector<RadTensor> gts = {
            T(dh, RAD_BF16, { M, W }), T(dfn, RAD_F32, { rows, W }),
            T(dsc, RAD_F32, { with_post ? 2 : 1 }), T(dbs, RAD_F32, { rows }),
            T(dx, RAD_BF16, { M, n })
        };
        std::vector<RadTensor> rts = {
            T(h.data(), RAD_BF16, { M, W }), T(fn.data(), RAD_F32, { rows, W }),
            T(sc.data(), RAD_F32, { with_post ? 2 : 1 }), T(bs.data(), RAD_F32, { rows }),
            T(x_ref.data(), RAD_BF16, { M, n })
        };
        std::vector<RadParam> ps = { PI("M", M), PI("n", n), PI("hc", hc), PI("rows", rows),
                                     PF("eps", 1e-6), PF("hc_eps", 1e-6), PS("dtype", "bf16") };
        if (with_post) {
            gts.push_back(T(dp, RAD_F32, { M, hc }));
            rts.push_back(T(p_ref.data(), RAD_F32, { M, hc }));
            ps.push_back(PF("post_mag", 2.0));
        }
        launch_both_bf16(pl, "ihc_pre_bf16", "ihc_pre", gts, rts, ps, dx, x_ref, 1e-2,
                         with_post ? "ihc_pre_bf16 (with post)" : "ihc_pre_bf16 (collapse)");
        if (with_post) {
            auto p_got = dget<float>(dp, p_ref.size());
            const double rl = rel_l2_f32(p_got, p_ref);
            ok(fmt("ihc_pre_bf16 post f32 vs libref (rel_l2=%.3g)", rl).c_str(),
               std::isfinite(rl) && rl <= 1e-4, fmt("rel_l2=%.4g", rl));
        }
        dfree_all();
    }
}

static void ihc_post_case(const Plugin& pl) {
    const int64_t M = 5, n = 256, hc = 4, W = hc * n;
    auto y = fill_rand_bf16((size_t)(M * n), 0x4301u, 0.5f);
    auto post = fill_rand_f32((size_t)(M * hc), 0x4302u, 1.0f);
    auto h = fill_rand_bf16((size_t)(M * W), 0x4303u, 0.5f);
    auto h_ref = h;
    void *dy = dput(y), *dp = dput(post), *dh = dput(h);
    std::vector<RadParam> ps = { PI("M", M), PI("n", n), PI("hc", hc), PS("dtype", "bf16") };
    launch_both_bf16(pl, "ihc_post_bf16", "ihc_post",
                     { T(dy, RAD_BF16, { M, n }), T(dp, RAD_F32, { M, hc }), T(dh, RAD_BF16, { M, W }) },
                     { T(y.data(), RAD_BF16, { M, n }), T(post.data(), RAD_F32, { M, hc }), T(h_ref.data(), RAD_BF16, { M, W }) },
                     ps, dh, h_ref, 1e-2);
    dfree_all();
}

static void rmsnorm_ihc_junction_case(const Plugin& pl) {
    const int64_t M = 5, n = 256, hc = 4, rows = 8, W = hc * n;
    auto a = fill_rand_bf16((size_t)(M * n), 0x4401u, 0.5f);
    auto a_ref = a;
    auto b = fill_rand_bf16((size_t)(M * n), 0x4402u, 0.5f);
    auto wp = fill_rand_f32((size_t)n, 0x4403u, 1.0f);
    auto post = fill_rand_f32((size_t)(M * hc), 0x4404u, 1.0f);
    auto post_ref = post;
    auto h = fill_rand_bf16((size_t)(M * W), 0x4405u, 0.5f);
    auto h_ref = h;
    auto fn = fill_rand_f32((size_t)(rows * W), 0x4406u, 0.1f);
    auto sc = fill_rand_f32(2, 0x4407u, 0.5f);
    auto bs = fill_rand_f32((size_t)rows, 0x4408u, 0.5f);
    auto wn = fill_rand_f32((size_t)n, 0x4409u, 1.0f);
    std::vector<uint16_t> xn_ref((size_t)(M * n), 0);

    void *da = dput(a), *db = dput(b), *dwp = dput(wp), *dpost = dput(post), *dh = dput(h);
    void *dfn = dput(fn), *dsc = dput(sc), *dbs = dput(bs), *dwn = dput(wn);
    void *dxn = dalloc(xn_ref.size() * 2);

    std::vector<RadParam> ps = { PI("M", M), PI("n", n), PI("hc", hc), PI("rows", rows),
                                 PF("eps", 1e-6), PF("ihc_eps", 1e-6), PF("hc_eps", 1e-6),
                                 PF("post_mag", 2.0), PI("tail", 1), PS("dtype", "bf16") };
    launch_both_bf16(pl, "rmsnorm_ihc_junction_bf16", "rmsnorm_ihc_junction",
                     { T(da, RAD_BF16, { M, n }), T(db, RAD_BF16, { M, n }), T(dwp, RAD_F32, { n }),
                       T(dpost, RAD_F32, { M, hc }), T(dh, RAD_BF16, { M, W }), T(dfn, RAD_F32, { rows, W }),
                       T(dsc, RAD_F32, { 2 }), T(dbs, RAD_F32, { rows }), T(dwn, RAD_F32, { n }),
                       T(dxn, RAD_BF16, { M, n }) },
                     { T(a_ref.data(), RAD_BF16, { M, n }), T(b.data(), RAD_BF16, { M, n }), T(wp.data(), RAD_F32, { n }),
                       T(post_ref.data(), RAD_F32, { M, hc }), T(h_ref.data(), RAD_BF16, { M, W }), T(fn.data(), RAD_F32, { rows, W }),
                       T(sc.data(), RAD_F32, { 2 }), T(bs.data(), RAD_F32, { rows }), T(wn.data(), RAD_F32, { n }),
                       T(xn_ref.data(), RAD_BF16, { M, n }) },
                     ps, dxn, xn_ref, 1.5e-2);
    dfree_all();
}

/* 4. engram_norm_bf16 & engram_gate_bf16 (r4d_engram_bf16.hip) */
static void engram_norm_case(const Plugin& pl) {
    const int64_t M = 5, H = 4, n = 64, W = H * n;
    auto e = fill_rand_bf16((size_t)(M * W), 0x4501u, 1.0f);
    auto g = fill_rand_f32((size_t)W, 0x4502u, 1.0f);
    std::vector<uint16_t> y_ref((size_t)(M * W), 0);
    void *de = dput(e), *dg = dput(g), *dy = dalloc(y_ref.size() * 2);
    std::vector<RadParam> ps = { PI("M", M), PI("heads", H), PI("n", n), PF("eps", 1e-6), PS("dtype", "bf16") };
    launch_both_bf16(pl, "engram_norm_bf16", "engram_norm",
                     { T(de, RAD_BF16, { M, W }), T(dg, RAD_F32, { W }), T(dy, RAD_BF16, { M, W }) },
                     { T(e.data(), RAD_BF16, { M, W }), T(g.data(), RAD_F32, { W }), T(y_ref.data(), RAD_BF16, { M, W }) },
                     ps, dy, y_ref, 1e-2);
    dfree_all();
}

static void engram_gate_case(const Plugin& pl) {
    const int64_t M = 5, n = 128, hc = 4, W = hc * n;
    auto key = fill_rand_bf16((size_t)(M * W), 0x4601u, 0.5f);
    auto val = fill_rand_bf16((size_t)(M * n), 0x4602u, 0.5f);
    std::vector<int32_t> mask = { 1, 0, 1, 1, 0 };
    auto wk = fill_rand_f32((size_t)W, 0x4603u, 1.0f);
    auto wq = fill_rand_f32((size_t)W, 0x4604u, 1.0f);
    auto wv = fill_rand_f32((size_t)n, 0x4605u, 1.0f);
    auto wb = fill_rand_f32((size_t)W, 0x4606u, 0.5f);
    auto h = fill_rand_bf16((size_t)(M * W), 0x4607u, 0.5f);
    auto h_ref = h;
    void *dk = dput(key), *dv = dput(val), *dm = dput(mask);
    void *dwk = dput(wk), *dwq = dput(wq), *dwv = dput(wv), *dwb = dput(wb), *dh = dput(h);
    std::vector<RadParam> ps = { PI("M", M), PI("n", n), PI("hc", hc), PF("eps", 1e-6), PS("dtype", "bf16") };
    launch_both_bf16(pl, "engram_gate_bf16", "engram_gate",
                     { T(dk, RAD_BF16, { M, W }), T(dv, RAD_BF16, { M, n }), T(dm, RAD_I32, { M }),
                       T(dwk, RAD_F32, { W }), T(dwq, RAD_F32, { W }), T(dwv, RAD_F32, { n }),
                       T(dwb, RAD_F32, { W }), T(dh, RAD_BF16, { M, W }) },
                     { T(key.data(), RAD_BF16, { M, W }), T(val.data(), RAD_BF16, { M, n }), T(mask.data(), RAD_I32, { M }),
                       T(wk.data(), RAD_F32, { W }), T(wq.data(), RAD_F32, { W }), T(wv.data(), RAD_F32, { n }),
                       T(wb.data(), RAD_F32, { W }), T(h_ref.data(), RAD_BF16, { M, W }) },
                     ps, dh, h_ref, 1.5e-2);
    dfree_all();
}

/* 5. dfly_sel_i32 (r4d_dfly.hip) */
static void dfly_sel_case(const Plugin& pl) {
    FIND_ROW_OR_RETURN(gr, pl, "dfly_sel_i32");
    const RadKernelInfo* rr = find_libref_row("dfly_sel");
    if (!rr) { skip("dfly_sel_i32", "libref dfly_sel unavailable"); return; }

    const int64_t M = 4, blocks_in = 4, blocks = 8, ratio = 4, seqs = 2, pitch = 8;
    std::vector<int32_t> sel_v = { 2, 5, -1, -1,  1, 3, 6, -1 };
    std::vector<int32_t> nsel_v = { 2, 3 };
    std::vector<int32_t> src_v = { 0, 1 };
    std::vector<int32_t> bt_v = { 10, 11, 12, 13, 14, 15, 16, 17,
                                  20, 21, 22, 23, 24, 25, 26, 27 };
    std::vector<int32_t> pos_v = { 12, 13, 18, 19 };
    std::vector<int32_t> cu_v = { 0, 2, 4 };
    std::vector<int32_t> out_ref((size_t)(M * blocks), -9), len_ref((size_t)M, -9), cnt_ref((size_t)M, -9);

    void *dsel = dput(sel_v), *dns = dput(nsel_v), *dsrc = dput(src_v), *dbt = dput(bt_v);
    void *dpos = dput(pos_v), *dcu = dput(cu_v);
    void *dout = dalloc(out_ref.size() * 4), *dlen = dalloc(len_ref.size() * 4), *dcnt = dalloc(cnt_ref.size() * 4);
    std::vector<RadParam> ps = { PI("M", M), PI("blocks_in", blocks_in), PI("blocks", blocks),
                                 PI("ratio", ratio), PI("seqs", seqs) };
    const int rc_g = st_r4d_launch(gr,
        { T(dsel, RAD_I32, { 2, blocks_in }), T(dns, RAD_I32, { 2 }), T(dsrc, RAD_I32, { seqs }),
          T(dbt, RAD_I32, { seqs, pitch }), T(dpos, RAD_I32, { M }), T(dcu, RAD_I32, { seqs + 1 }),
          T(dout, RAD_I32, { M, blocks }), T(dlen, RAD_I32, { M }), T(dcnt, RAD_I32, { M }) }, ps);
    const hipError_t sy = hipDeviceSynchronize();
    std::vector<RadTensor> rts = {
        T(sel_v.data(), RAD_I32, { 2, blocks_in }), T(nsel_v.data(), RAD_I32, { 2 }), T(src_v.data(), RAD_I32, { seqs }),
        T(bt_v.data(), RAD_I32, { seqs, pitch }), T(pos_v.data(), RAD_I32, { M }), T(cu_v.data(), RAD_I32, { seqs + 1 }),
        T(out_ref.data(), RAD_I32, { M, blocks }), T(len_ref.data(), RAD_I32, { M }), T(cnt_ref.data(), RAD_I32, { M })
    };
    RadArgs ra = make_args(rts, ps);
    const int rc_r = rr->launch(&ra, nullptr);
    auto out_got = dget<int32_t>(dout, out_ref.size());
    auto len_got = dget<int32_t>(dlen, len_ref.size());
    auto cnt_got = dget<int32_t>(dcnt, cnt_ref.size());
    ok("dfly_sel_i32 vs libref (exact)",
       rc_g == RAD_OK && sy == hipSuccess && rc_r == RAD_OK &&
       out_got == out_ref && len_got == len_ref && cnt_got == cnt_ref,
       fmt("rc_g=%d sync=%d rc_r=%d out_eq=%d len_eq=%d cnt_eq=%d",
           rc_g, (int)sy, rc_r, (int)(out_got == out_ref), (int)(len_got == len_ref), (int)(cnt_got == cnt_ref)));
    dfree_all();
}

/* 6. mla_kv_split_bf16, mla_project_kv_bf16, mla_expand_gate_bf16 (r4d_mla_kv_bf16.hip) */
static void mla_kv_split_case(const Plugin& pl) {
    const int64_t M = 5, H = 8, kd = 192, vd = 256, R = 64;
    auto kvb = fill_rand_bf16((size_t)(M * H * (kd + vd)), 0x4701u, 1.0f);
    auto kr = fill_rand_bf16((size_t)(M * R), 0x4702u, 1.0f);
    std::vector<uint16_t> k_ref((size_t)(M * H * (kd + R)), 0), v_ref((size_t)(M * H * vd), 0);
    void *dkvb = dput(kvb), *dkr = dput(kr), *dk = dalloc(k_ref.size() * 2), *dv = dalloc(v_ref.size() * 2);
    std::vector<RadParam> ps = { PI("M", M), PI("heads", H), PI("k_dim", kd), PI("v_dim", vd),
                                 PI("rope_dim", R), PS("dtype", "bf16") };
    launch_both_bf16(pl, "mla_kv_split_bf16", "mla_kv_split",
                     { T(dkvb, RAD_BF16, { M, H * (kd + vd) }), T(dkr, RAD_BF16, { M, R }),
                       T(dk, RAD_BF16, { M, H, kd + R }), T(dv, RAD_BF16, { M, H, vd }) },
                     { T(kvb.data(), RAD_BF16, { M, H * (kd + vd) }), T(kr.data(), RAD_BF16, { M, R }),
                       T(k_ref.data(), RAD_BF16, { M, H, kd + R }), T(v_ref.data(), RAD_BF16, { M, H, vd }) },
                     ps, dk, k_ref, 1e-4, "mla_kv_split_bf16 K");
    auto v_got = dget_bf16(dv, v_ref.size());
    const double rl = st_rel_l2_bf16(v_got, bf16_vec_to_f32(v_ref));
    ok(fmt("mla_kv_split_bf16 V vs libref (rel_l2=%.3g)", rl).c_str(), rl <= 1e-4, fmt("rel_l2=%.4g", rl));
    dfree_all();
}

static void mla_project_kv_case(const Plugin& pl) {
    const int64_t M = 4, H = 8, kd = 192, vd = 256, L = 512;
    auto w = fill_rand_bf16((size_t)(H * (kd + vd) * L), 0x4801u, 0.05f);
    for (const char* mode : { "absorb", "expand" }) {
        const bool absorb = std::strcmp(mode, "absorb") == 0;
        const int64_t in_w = absorb ? kd : L, out_w = absorb ? L : vd;
        auto x = fill_rand_bf16((size_t)(M * H * in_w), 0x4802u + (uint64_t)absorb, 0.5f);
        std::vector<uint16_t> y_ref((size_t)(M * H * out_w), 0);
        void *dx = dput(x), *dw = dput(w), *dy = dalloc(y_ref.size() * 2);
        std::vector<RadParam> ps = { PI("M", M), PI("heads", H), PI("k_dim", kd), PI("v_dim", vd),
                                     PI("latent_dim", L), PS("mode", mode), PS("dtype", "bf16") };
        launch_both_bf16(pl, "mla_project_kv_bf16", "mla_project_kv",
                         { T(dx, RAD_BF16, { M, H, in_w }), T(dw, RAD_BF16, { H * (kd + vd), L }), T(dy, RAD_BF16, { M, H, out_w }) },
                         { T(x.data(), RAD_BF16, { M, H, in_w }), T(w.data(), RAD_BF16, { H * (kd + vd), L }), T(y_ref.data(), RAD_BF16, { M, H, out_w }) },
                         ps, dy, y_ref, 1.5e-2, fmt("mla_project_kv_bf16 %s", mode).c_str());
        dfree_all();
    }
}

static void mla_expand_gate_case(const Plugin& pl) {
    const int64_t M = 4, H = 8, kd = 192, vd = 256, L = 512;
    auto x = fill_rand_bf16((size_t)(M * H * L), 0x4901u, 0.5f);
    auto w = fill_rand_bf16((size_t)(H * (kd + vd) * L), 0x4902u, 0.05f);
    auto g = fill_rand_bf16((size_t)(M * H * vd), 0x4903u, 1.0f);
    std::vector<uint16_t> y_ref((size_t)(M * H * vd), 0);
    void *dx = dput(x), *dw = dput(w), *dg = dput(g), *dy = dalloc(y_ref.size() * 2);
    std::vector<RadParam> ps = { PI("M", M), PI("heads", H), PI("k_dim", kd), PI("v_dim", vd),
                                 PI("latent_dim", L), PS("dtype", "bf16") };
    launch_both_bf16(pl, "mla_expand_gate_bf16", "mla_expand_gate",
                     { T(dx, RAD_BF16, { M, H, L }), T(dw, RAD_BF16, { H * (kd + vd), L }),
                       T(dg, RAD_BF16, { M, H * vd }), T(dy, RAD_BF16, { M, H, vd }) },
                     { T(x.data(), RAD_BF16, { M, H, L }), T(w.data(), RAD_BF16, { H * (kd + vd), L }),
                       T(g.data(), RAD_BF16, { M, H * vd }), T(y_ref.data(), RAD_BF16, { M, H, vd }) },
                     ps, dy, y_ref, 1.5e-2);
    dfree_all();
}

/* 7. idx_score_bf16 (r4d_idx_score_bf16.hip) */
static void idx_score_case(const Plugin& pl) {
    FIND_ROW_OR_RETURN(gr, pl, "idx_score_bf16");
    const RadKernelInfo* rr = find_libref_row("idx_score");
    if (!rr) { skip("idx_score_bf16", "libref idx_score unavailable"); return; }

    const int64_t M = 4, n = 128, H = 16, blocks = 8, seqs = 2, pages = 12;
    auto q = fill_rand_bf16((size_t)(M * H * n), 0x4A01u, 0.5f);
    auto gate = fill_rand_bf16((size_t)(M * H), 0x4A02u, 0.5f);
    auto k = fill_rand_bf16((size_t)(pages * n), 0x4A03u, 0.5f);
    std::vector<int32_t> bt = { 0, 2, 4, 6, 8, -1, -1, -1,
                                1, 3, 5, 7, 9, 10, -1, -1 };
    std::vector<int32_t> cu = { 0, 2, 4 };
    std::vector<int32_t> nc = { 5, 6 };
    std::vector<float> s_ref((size_t)(M * blocks), 0.0f);

    void *dq = dput(q), *dg = dput(gate), *dk = dput(k), *dbt = dput(bt), *dcu = dput(cu), *dnc = dput(nc);
    void *ds = dalloc(s_ref.size() * 4);
    std::vector<RadParam> ps = { PI("M", M), PI("n", n), PI("heads", H), PI("blocks", blocks),
                                 PI("seqs", seqs), PS("dtype", "bf16") };
    const int rc_g = st_r4d_launch(gr,
        { T(dq, RAD_BF16, { M, H, n }), T(dg, RAD_BF16, { M, H }), T(dk, RAD_BF16, { pages, n }),
          T(dbt, RAD_I32, { seqs, blocks }), T(dcu, RAD_I32, { seqs + 1 }), T(dnc, RAD_I32, { seqs }),
          T(ds, RAD_F32, { M, blocks }) }, ps);
    const hipError_t sy = hipDeviceSynchronize();
    std::vector<RadTensor> rts = {
        T(q.data(), RAD_BF16, { M, H, n }), T(gate.data(), RAD_BF16, { M, H }), T(k.data(), RAD_BF16, { pages, n }),
        T(bt.data(), RAD_I32, { seqs, blocks }), T(cu.data(), RAD_I32, { seqs + 1 }), T(nc.data(), RAD_I32, { seqs }),
        T(s_ref.data(), RAD_F32, { M, blocks })
    };
    RadArgs ra = make_args(rts, ps);
    const int rc_r = rr->launch(&ra, nullptr);
    auto s_got = dget<float>(ds, s_ref.size());
    double num = 0.0, den = 0.0;
    int inf_bad = 0;
    for (size_t i = 0; i < s_ref.size(); ++i) {
        if (std::isinf(s_ref[i])) {
            if (!(std::isinf(s_got[i]) && s_got[i] < 0)) ++inf_bad;
        } else {
            const double d = (double)s_got[i] - (double)s_ref[i];
            num += d * d;
            den += (double)s_ref[i] * (double)s_ref[i];
        }
    }
    const double rl = den > 0 ? std::sqrt(num / den) : std::sqrt(num);
    ok(fmt("idx_score_bf16 vs libref (rel_l2=%.3g, inf_bad=%d)", rl, inf_bad).c_str(),
       rc_g == RAD_OK && sy == hipSuccess && rc_r == RAD_OK && inf_bad == 0 && rl <= 1e-2,
       fmt("rc_g=%d sync=%d rc_r=%d rl=%.4g inf_bad=%d", rc_g, (int)sy, rc_r, rl, inf_bad));
    dfree_all();
}

/* 8. idx_pool_gated_f32 (r4d_idx_pool_gated_f32.hip) */
static void idx_pool_gated_case(const Plugin& pl) {
    const int64_t M = 3, n = 128, ratio = 4, rd = 64;
    auto k = fill_rand_bf16((size_t)(M * ratio * n), 0x4B01u, 0.5f);
    auto wv = fill_rand_f32((size_t)(n * n), 0x4B02u, 0.1f);
    auto wg = fill_rand_f32((size_t)(n * n), 0x4B03u, 0.1f);
    auto ape = fill_rand_f32((size_t)(ratio * n), 0x4B04u, 0.2f);
    auto gain = fill_rand_f32((size_t)n, 0x4B05u, 1.0f);
    std::vector<int32_t> pos = { 0, 4, 8 };
    std::vector<uint16_t> out_ref((size_t)(M * n), 0);

    void *dk = dput(k), *dwv = dput(wv), *dwg = dput(wg), *dape = dput(ape), *dgain = dput(gain), *dpos = dput(pos);
    void *dout = dalloc(out_ref.size() * 2);
    RadTensor none{};
    std::vector<RadParam> ps = { PI("M", M), PI("n", n), PI("ratio", ratio), PI("rotary_dim", rd),
                                 PF("eps", 1e-6), PF("theta", 1e7), PS("mode", "gptj"), PS("dtype", "bf16") };
    launch_both_bf16(pl, "idx_pool_gated_f32", "idx_pool_gated",
                     { T(dk, RAD_BF16, { M * ratio, n }), T(dwv, RAD_F32, { n, n }), T(dwg, RAD_F32, { n, n }),
                       T(dape, RAD_F32, { ratio, n }), T(dgain, RAD_F32, { n }), T(dpos, RAD_I32, { M }),
                       none, none, T(dout, RAD_BF16, { M, n }) },
                     { T(k.data(), RAD_BF16, { M * ratio, n }), T(wv.data(), RAD_F32, { n, n }), T(wg.data(), RAD_F32, { n, n }),
                       T(ape.data(), RAD_F32, { ratio, n }), T(gain.data(), RAD_F32, { n }), T(pos.data(), RAD_I32, { M }),
                       none, none, T(out_ref.data(), RAD_BF16, { M, n }) },
                     ps, dout, out_ref, 1.5e-2);
    dfree_all();
}

/* 9. mla_attn_paged_sink_bf16 & mla_attn_sel_sink_bf16 (r4d_mla_sink.hip) */
static void mla_attn_paged_sink_case(const Plugin& pl) {
    const int64_t M = 3, H = 8, L = 512, R = 64, bs = 4, pages = 6, seqs = 2;
    const float scale = 1.0f / std::sqrt((float)(192 + R));
    auto q = fill_rand_bf16((size_t)(M * H * L), 0x4C01u, 0.2f);
    auto qr = fill_rand_bf16((size_t)(M * H * R), 0x4C02u, 0.2f);
    auto kv = fill_rand_bf16((size_t)(pages * 1 * bs * (L + R)), 0x4C03u, 0.2f);
    std::vector<int32_t> bt = { 0, 2, 4,  1, 3, 5 };
    std::vector<int32_t> su = { 7, 10 };
    std::vector<int32_t> cu = { 0, 1, 3 };
    auto sinks = fill_rand_f32((size_t)H, 0x4C04u, 0.5f);
    std::vector<uint16_t> out_ref((size_t)(M * H * L), 0);

    void *dq = dput(q), *dqr = dput(qr), *dkv = dput(kv), *dbt = dput(bt), *dsu = dput(su), *dcu = dput(cu), *dsink = dput(sinks);
    void *dout = dalloc(out_ref.size() * 2);
    std::vector<RadParam> ps = { PI("M", M), PI("heads", H), PI("latent_dim", L), PI("rope_dim", R),
                                 PI("block_size", bs), PI("window", 0), PF("scale", scale), PS("dtype", "bf16") };
    launch_both_bf16(pl, "mla_attn_paged_sink_bf16", "mla_attn_paged_sink",
                     { T(dq, RAD_BF16, { M, H, L }), T(dqr, RAD_BF16, { M, H, R }),
                       T(dkv, RAD_BF16, { pages, 1, bs, L + R }), T(dbt, RAD_I32, { seqs, 3 }),
                       T(dsu, RAD_I32, { seqs }), T(dcu, RAD_I32, { seqs + 1 }),
                       T(dsink, RAD_F32, { H }), T(dout, RAD_BF16, { M, H, L }) },
                     { T(q.data(), RAD_BF16, { M, H, L }), T(qr.data(), RAD_BF16, { M, H, R }),
                       T(kv.data(), RAD_BF16, { pages, 1, bs, L + R }), T(bt.data(), RAD_I32, { seqs, 3 }),
                       T(su.data(), RAD_I32, { seqs }), T(cu.data(), RAD_I32, { seqs + 1 }),
                       T(sinks.data(), RAD_F32, { H }), T(out_ref.data(), RAD_BF16, { M, H, L }) },
                     ps, dout, out_ref, 1.5e-2);
    dfree_all();
}

static void mla_attn_sel_sink_case(const Plugin& pl) {
    const int64_t M = 3, H = 8, L = 512, R = 64, bs = 4, blocks = 3, pages = 6;
    const float scale = 1.0f / std::sqrt((float)(192 + R));
    auto q = fill_rand_bf16((size_t)(M * H * L), 0x4D01u, 0.2f);
    auto qr = fill_rand_bf16((size_t)(M * H * R), 0x4D02u, 0.2f);
    auto kv = fill_rand_bf16((size_t)(pages * 1 * bs * (L + R)), 0x4D03u, 0.2f);
    std::vector<int32_t> bt = { 0, 2, -1,  1, 3, 5,  4, 0, -1 };
    std::vector<int32_t> len = { 6, 11, 7 };
    auto sinks = fill_rand_f32((size_t)H, 0x4D04u, 0.5f);
    std::vector<uint16_t> out_ref((size_t)(M * H * L), 0);

    void *dq = dput(q), *dqr = dput(qr), *dkv = dput(kv), *dbt = dput(bt), *dlen = dput(len), *dsink = dput(sinks);
    void *dout = dalloc(out_ref.size() * 2);
    std::vector<RadParam> ps = { PI("M", M), PI("heads", H), PI("latent_dim", L), PI("rope_dim", R),
                                 PI("blocks", blocks), PI("block_size", bs), PF("scale", scale), PS("dtype", "bf16") };
    launch_both_bf16(pl, "mla_attn_sel_sink_bf16", "mla_attn_sel_sink",
                     { T(dq, RAD_BF16, { M, H, L }), T(dqr, RAD_BF16, { M, H, R }),
                       T(dkv, RAD_BF16, { pages, 1, bs, L + R }), T(dbt, RAD_I32, { M, blocks }),
                       T(dlen, RAD_I32, { M }), T(dsink, RAD_F32, { H }), T(dout, RAD_BF16, { M, H, L }) },
                     { T(q.data(), RAD_BF16, { M, H, L }), T(qr.data(), RAD_BF16, { M, H, R }),
                       T(kv.data(), RAD_BF16, { pages, 1, bs, L + R }), T(bt.data(), RAD_I32, { M, blocks }),
                       T(len.data(), RAD_I32, { M }), T(sinks.data(), RAD_F32, { H }), T(out_ref.data(), RAD_BF16, { M, H, L }) },
                     ps, dout, out_ref, 1.5e-2);
    dfree_all();
}

/* 10. attn_kv_sink_h256 (r4d_attn_kv_sink_h256.hip) */
static void attn_kv_sink_h256_case(const Plugin& pl) {
    const int64_t M = 6, N = 10, H = 8, D = 256, window = 6;
    const float scale = 1.0f / std::sqrt((float)D);
    auto q = fill_rand_bf16((size_t)(M * H * D), 0x4E01u, 0.2f);
    auto k = fill_rand_bf16((size_t)(N * H * D), 0x4E02u, 0.2f);
    auto v = fill_rand_bf16((size_t)(N * H * D), 0x4E03u, 0.2f);
    std::vector<int32_t> cuq = { 0, 2, 6 };
    std::vector<int32_t> cuk = { 0, 4, 10 };
    auto sinks = fill_rand_f32((size_t)H, 0x4E04u, 0.5f);
    std::vector<uint16_t> out_ref((size_t)(M * H * D), 0);

    void *dq = dput(q), *dk = dput(k), *dv = dput(v), *dcuq = dput(cuq), *dcuk = dput(cuk), *dsink = dput(sinks);
    void *dout = dalloc(out_ref.size() * 2);
    std::vector<RadParam> ps = { PI("M", M), PI("N", N), PI("heads", H), PI("head_dim", D),
                                 PI("window", window), PF("scale", scale), PS("dtype", "bf16") };
    launch_both_bf16(pl, "attn_kv_sink_h256", "attn_kv_sink",
                     { T(dq, RAD_BF16, { M, H, D }), T(dk, RAD_BF16, { N, H, D }), T(dv, RAD_BF16, { N, H, D }),
                       T(dcuq, RAD_I32, { 3 }), T(dcuk, RAD_I32, { 3 }), T(dsink, RAD_F32, { H }),
                       T(dout, RAD_BF16, { M, H, D }) },
                     { T(q.data(), RAD_BF16, { M, H, D }), T(k.data(), RAD_BF16, { N, H, D }), T(v.data(), RAD_BF16, { N, H, D }),
                       T(cuq.data(), RAD_I32, { 3 }), T(cuk.data(), RAD_I32, { 3 }), T(sinks.data(), RAD_F32, { H }),
                       T(out_ref.data(), RAD_BF16, { M, H, D }) },
                     ps, dout, out_ref, 1.5e-2);
    dfree_all();
}

}  // namespace hy4st
