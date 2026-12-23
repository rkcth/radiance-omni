/* projection_test.cpp -- the per-request switch that feeds the control vector.
 *
 * Two halves, both host-side:
 *
 *   1. the derivation (core/sched/derive.cpp, `projection_on_rows`) that turns the step's requests
 *      into the int32 row mask the projection op reads. Getting this wrong is silent in both
 *      directions: a mask that is never set serves the stock model to a client that asked for the
 *      vector, and one that is always set applies it to every request, including those that
 *      explicitly turned it off. Mixed steps are the case that matters (two conversations in one
 *      step, one projected), and that is what these cases build.
 *
 *   2. the reference operation's arithmetic (libref/ref_hc.cpp, `hc_project`), called through the
 *      plugin the way the engine calls it, checked against the operation the vector's package
 *      documents: h -= scale * (h . v) v per hyper-connection stream, and an untouched row where
 *      the mask is 0.
 *
 * The kernel parity check (libavx against libref) is libavx/avx_cases.cpp, fed to rad-avx-check;
 * libr4d's device kernel has no in-tree parity case yet (the rad-kbench fixture is still missing).
 * This file pins the meaning.
 */
#include "rad_test.h"

#include "rad_core.h"
#include "cvec.h"
#include "sched/derive.h"
#include "sched/mem_iface.h"
#include "text/tokenizer.h"

#include "../arch/common/rad_arch.h"
#include "plugin_loader.h"

#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace {

/* A step of `n_seq` sequences of `tokens_each` tokens, each with its own request, and the two
 * arrays a derivation reads. */
struct Step {
    std::vector<rad::Request>  reqs;
    std::vector<rad::StepEntry> entries;
    std::vector<int32_t>       cu;
    rad::StepPlan              plan;

    Step(int n_seq, int tokens_each) {
        reqs.resize((size_t) n_seq);
        entries.resize((size_t) n_seq);
        cu.push_back(0);
        for (int i = 0; i < n_seq; ++i) {
            entries[(size_t) i].req = &reqs[(size_t) i];
            entries[(size_t) i].n_tokens = tokens_each;
            cu.push_back(cu.back() + tokens_each);
        }
        plan.e = entries;
        plan.n_tok = cu.back();
    }
};

int run_derive(const Step& s, int32_t* out, int64_t cap, int64_t* n_out) {
    const int idx = rad::derive_index("projection_on_rows");
    if (idx < 0) return -999;
    rad::DeriveInput in;
    in.plan = &s.plan;
    in.cu_seqlens = s.cu.data();
    in.n_tok = s.plan.n_tok;
    in.n_seq = (int64_t) s.plan.e.size();
    return rad::derive_row(idx)->fn(in, out, cap, n_out);
}

/* libref's kernel table, dlopen'd from the build's radiance home (ctest sets RADIANCE_HOME), the
 * same way ref_test reaches it. */
const RadKernelInfo* libref_kernel(const char* op) {
    static KernelPlugin plug;
    if (!plug.handle) {
        const std::string home = ::home();
        for (const std::string& p : { home + "/kernels/libref.so",
                                      std::string("build/radiance_home/kernels/libref.so"),
                                      std::string("./libref.so") }) {
            if (plug.open(p.c_str(), false)) break;
        }
        if (!plug.handle) return nullptr;
    }
    return plug.find_if([op](const RadKernelInfo* k) {
        return k->op && std::strcmp(k->op, op) == 0;
    });
}

/* A kernel row of a host library, by the library's file name; null when it was not built. */
const RadKernelInfo* host_kernel(const char* lib, const char* op) {
    static std::map<std::string, std::unique_ptr<KernelPlugin>> cache;
    auto& entry = cache[lib];
    if (!entry) {
        auto p = std::make_unique<KernelPlugin>();
        if (p->open((::home() + "/kernels/" + lib).c_str(), false)) entry = std::move(p);
    }
    if (!entry) return nullptr;
    return entry->find_if([op](const RadKernelInfo* k) {
        return k->op && std::strcmp(k->op, op) == 0;
    });
}

/* One hc_project launch as an arch issues it: `v` is one layer's direction in the table, the
 * block's start plus layer * n. */
int launch_project(const RadKernelInfo* k, std::vector<float>& h, const float* v,
                   const std::vector<int32_t>& on, int64_t n, int64_t hc, double scale,
                   int64_t v_stride = 1) {
    const int64_t rows = (int64_t) on.size();
    RadTensor t[3]{};
    t[0].data = h.data(); t[0].dtype = RAD_F32; t[0].rank = 2;
    t[0].shape[0] = rows; t[0].shape[1] = hc * n;
    t[0].stride[0] = hc * n; t[0].stride[1] = 1;
    t[1].data = const_cast<float*>(v); t[1].dtype = RAD_F32; t[1].rank = 1;
    t[1].shape[0] = n; t[1].stride[0] = v_stride;
    t[2].data = const_cast<int32_t*>(on.data()); t[2].dtype = RAD_I32; t[2].rank = 1;
    t[2].shape[0] = rows; t[2].stride[0] = 1;
    const RadParam ps[] = {
        RAD_RANGE("M", 1, rows), RAD_INT("n", n), RAD_INT("hc", hc),
        RAD_F64("scale", scale), RAD_STR("dtype", "f32"),
    };
    RadArgs a{};
    a.t = t; a.n_t = 3;
    a.p = ps; a.n_p = (int)(sizeof(ps) / sizeof(ps[0]));
    return k->launch(&a, nullptr);
}

std::vector<float> some_values(size_t count, double seed) {
    std::vector<float> x(count);
    for (size_t i = 0; i < count; ++i)
        x[i] = (float) (0.3 * std::sin(seed + 0.37 * (double) i) + 0.01);
    return x;
}

void normalise(float* v, int64_t n) {
    double ss = 0.0;
    for (int64_t i = 0; i < n; ++i) ss += (double) v[i] * v[i];
    for (int64_t i = 0; i < n; ++i) v[i] = (float) (v[i] / std::sqrt(ss));
}

/* A batch of unprojected, first-slot and last-slot rows over a table of N blocks, at every layer
 * up to the table's last, against f64. The elements past the table are NaN: an offset applied
 * twice or to the wrong block reaches them or another slot's direction. `rows * hc * n` is over
 * libavx's parallel threshold, where a direction shared between threads would show. */
void check_slots(const RadKernelInfo* k) {
    const int64_t N = 3, L = 3, n = 64, hc = 2, rows = 600, block = L * n;
    std::vector<float> table = some_values((size_t) (N * block), 1.0);
    for (int64_t s = 0; s < N; ++s)
        for (int64_t l = 0; l < L; ++l) normalise(table.data() + s * block + l * n, n);
    table.resize((size_t) (N * block + block), std::numeric_limits<float>::quiet_NaN());

    std::vector<int32_t> on((size_t) rows);
    for (int64_t r = 0; r < rows; ++r) {
        const int slot = (int) ((r * 7) % (N + 1)) - 1;          /* -1: off */
        on[(size_t) r] = slot < 0 ? 0 : (int32_t) (1 + slot * block);
    }
    for (int64_t l = 0; l < L; ++l) {
        const std::vector<float> before = some_values((size_t) (rows * hc * n), 2.0 + (double) l);
        std::vector<float> h = before;
        CHECK_OK(launch_project(k, h, table.data() + l * n, on, n, hc, 1.0));
        int wrong = 0;
        for (int64_t r = 0; r < rows; ++r)
            for (int64_t c = 0; c < hc; ++c) {
                const size_t at = (size_t) ((r * hc + c) * n);
                if (!on[(size_t) r]) {
                    wrong += std::memcmp(&h[at], &before[at], (size_t) n * sizeof(float)) != 0;
                    continue;
                }
                const float* v = table.data() + (on[(size_t) r] - 1) + l * n;
                double dot = 0.0;
                for (int64_t i = 0; i < n; ++i) dot += (double) before[at + (size_t) i] * v[i];
                for (int64_t i = 0; i < n; ++i) {
                    const double want = (double) before[at + (size_t) i] - dot * (double) v[i];
                    wrong += !(std::fabs((double) h[at + (size_t) i] - want) <= 1e-5);
                }
            }
        CHECK_EQ(wrong, 0);

        /* A first-slot row computes, bit for bit, what a single vector's launch computes. */
        std::vector<float> alone = before;
        const std::vector<float> one(table.begin() + (std::ptrdiff_t) (l * n),
                                     table.begin() + (std::ptrdiff_t) ((l + 1) * n));
        CHECK_OK(launch_project(k, alone, one.data(), std::vector<int32_t>((size_t) rows, 1), n,
                                hc, 1.0));
        for (int64_t r = 0; r < rows; ++r)
            if (on[(size_t) r] == 1)
                CHECK_EQ(std::memcmp(&h[(size_t) (r * hc * n)], &alone[(size_t) (r * hc * n)],
                                     (size_t) (hc * n) * sizeof(float)), 0);
    }
}

}  // namespace

TEST(the_mask_names_each_requests_slot) {
    Step s(3, 2);
    for (rad::Request& r : s.reqs) r.sp.use_control_vector = true;
    s.reqs[0].cvec_offset = 0;
    s.reqs[1].cvec_offset = 3 * 48 * 2560;
    s.reqs[2].cvec_offset = 48 * 2560;
    s.reqs[2].sp.use_control_vector = false;       /* an offset alone projects nothing */
    int32_t mask[6] = {};
    int64_t n = 0;
    CHECK_OK(run_derive(s, mask, 6, &n));
    const int32_t want[6] = { 1, 1, 1 + 3 * 48 * 2560, 1 + 3 * 48 * 2560, 0, 0 };
    for (int i = 0; i < 6; ++i) CHECK_EQ(mask[i], want[i]);
}

TEST(libref_projects_each_row_along_its_own_slot) {
    const RadKernelInfo* k = host_kernel("libref.so", "hc_project");
    if (!k || !k->launch) ARTIFACT_MISSING("libref.so with an hc_project kernel");
    CHECK(k->capabilities & RAD_KERNEL_CAP_CVEC_ROW_OFFSET);
    check_slots(k);
}

TEST(libavx_projects_each_row_along_its_own_slot) {
    const RadKernelInfo* k = host_kernel("libavx.so", "hc_project");
    if (!k || !k->launch) ARTIFACT_MISSING("libavx.so with an hc_project kernel");
    CHECK(k->capabilities & RAD_KERNEL_CAP_CVEC_ROW_OFFSET);
    check_slots(k);
}

/* A slot's folded rows at scale 1 against the single vector's unit direction at its scale. */
TEST(a_folded_slot_removes_what_the_single_vector_removes) {
    const RadKernelInfo* k = host_kernel("libref.so", "hc_project");
    if (!k || !k->launch) ARTIFACT_MISSING("libref.so with an hc_project kernel");
    const int64_t n = 32, L = 3, hc = 2, rows = 4;
    for (const float strength : { 0.5f, 1.0f, 3.0f }) {
        rad::ControlVector cv;
        cv.n_embd = n;
        cv.n_layers = L;
        cv.first = 1;
        cv.last = 2;
        cv.user_scale = strength;
        cv.dir = some_values((size_t) (L * n), 5.0);
        for (int64_t l = 0; l < L; ++l) normalise(cv.dir.data() + l * n, n);
        cv.norms = { 0.0f, 0.8f, 1.7f };
        cv.scales = { 0.0f, 0.8f * strength, 1.7f * strength };
        /* Against a table another vector declared, so the rows carry a quotient. */
        const std::vector<float> base = { 0.0f, 0.3f, 2.5f };
        std::vector<float> folded;
        std::string why;
        CHECK_OK(rad::control_vector_fold(cv, &folded, &why, &base));
        for (int64_t l = 1; l < L; ++l) {
            std::vector<float> single = some_values((size_t) (rows * hc * n), 9.0);
            std::vector<float> slot = single;
            const std::vector<int32_t> on((size_t) rows, 1);
            CHECK_OK(launch_project(k, single, cv.dir.data() + l * n, on, n, hc,
                                    (double) cv.scales[(size_t) l]));
            CHECK_OK(launch_project(k, slot, folded.data() + l * n, on, n, hc,
                                    (double) base[(size_t) l]));
            for (size_t i = 0; i < slot.size(); ++i) CHECK_NEAR(slot[i], single[i], 1e-5);
        }
    }
}

/* The default slot against the single vector it was loaded from, bit for bit: the table declares
 * that vector's scales, so its rows are the unit directions themselves, and a layer outside its
 * range, which the single vector issues no projection for, is left exactly as it was. */
static void check_default_slot_is_the_single_vector(const RadKernelInfo* k) {
    const int64_t n = 96, L = 5, hc = 3, rows = 128;
    rad::ControlVector cv;
    cv.n_embd = n;
    cv.n_layers = L;
    cv.first = 2;
    cv.last = 3;
    cv.user_scale = 0.7f;
    cv.dir = some_values((size_t) (L * n), 5.0);
    for (int64_t l = 0; l < L; ++l) normalise(cv.dir.data() + l * n, n);
    cv.norms = { 0.0f, 1.3f, 0.8137f, 1.7093f, 2.1f };
    cv.scales.assign((size_t) L, 0.0f);
    for (int l = cv.first; l <= cv.last; ++l)
        cv.scales[(size_t) l] = cv.norms[(size_t) l] * cv.user_scale;
    const std::vector<float> base = rad::control_vector_base_scales(cv);
    CHECK_EQ(base[0], 0.0f);
    CHECK_EQ(base[1], 1.0f);
    std::vector<float> folded;
    std::string why;
    CHECK_OK(rad::control_vector_fold(cv, &folded, &why, &base));
    const std::vector<int32_t> on((size_t) rows, 1);
    for (int64_t l = 1; l < L; ++l) {
        std::vector<float> single = some_values((size_t) (rows * hc * n), 9.0 + (double) l);
        std::vector<float> slot = single;
        if (cv.covers(l)) {
            CHECK_EQ(std::memcmp(folded.data() + l * n, cv.dir.data() + l * n,
                                 (size_t) n * sizeof(float)), 0);
            CHECK_OK(launch_project(k, single, cv.dir.data() + l * n, on, n, hc,
                                    (double) cv.scales[(size_t) l]));
        }
        CHECK_OK(launch_project(k, slot, folded.data() + l * n, on, n, hc,
                                (double) base[(size_t) l]));
        CHECK_EQ(std::memcmp(slot.data(), single.data(), slot.size() * sizeof(float)), 0);
    }
}

TEST(libref_runs_the_default_slot_as_the_single_vector) {
    const RadKernelInfo* k = host_kernel("libref.so", "hc_project");
    if (!k || !k->launch) ARTIFACT_MISSING("libref.so with an hc_project kernel");
    check_default_slot_is_the_single_vector(k);
}

TEST(libavx_runs_the_default_slot_as_the_single_vector) {
    const RadKernelInfo* k = host_kernel("libavx.so", "hc_project");
    if (!k || !k->launch) ARTIFACT_MISSING("libavx.so with an hc_project kernel");
    check_default_slot_is_the_single_vector(k);
}

/* A direction that is not contiguous is still taken for the switch 1, as before offsets; a row
 * that names another block of it is refused. */
TEST(libavx_takes_a_strided_direction_only_without_an_offset) {
    const RadKernelInfo* k = host_kernel("libavx.so", "hc_project");
    if (!k || !k->launch) ARTIFACT_MISSING("libavx.so with an hc_project kernel");
    const int64_t n = 32, hc = 2, rows = 3;
    std::vector<float> v = some_values((size_t) n, 4.0);
    normalise(v.data(), n);
    std::vector<float> wide((size_t) (2 * n), std::numeric_limits<float>::quiet_NaN());
    for (int64_t i = 0; i < n; ++i) wide[(size_t) (2 * i)] = v[(size_t) i];
    std::vector<float> h = some_values((size_t) (rows * hc * n), 9.0);
    std::vector<float> strided = h;
    CHECK_OK(launch_project(k, h, v.data(), { 1, 0, 1 }, n, hc, 1.0));
    CHECK_OK(launch_project(k, strided, wide.data(), { 1, 0, 1 }, n, hc, 1.0, 2));
    CHECK_EQ(std::memcmp(h.data(), strided.data(), h.size() * sizeof(float)), 0);
    CHECK_EQ(launch_project(k, strided, wide.data(), { 1, 0, 1 + (int32_t) n }, n, hc, 1.0, 2),
             (int) RAD_E_UNSUPPORTED);
}

TEST(the_mask_follows_each_requests_own_choice) {
    Step s(2, 3);
    s.reqs[0].sp.use_control_vector = true;    /* this conversation asked for the vector */
    s.reqs[1].sp.use_control_vector = false;   /* this one did not */

    int32_t mask[8] = { -1, -1, -1, -1, -1, -1, -1, -1 };
    int64_t n = 0;
    CHECK_OK(run_derive(s, mask, 8, &n));
    CHECK_EQ(n, (int64_t) 6);
    CHECK_EQ(mask[0], 1);
    CHECK_EQ(mask[2], 1);
    /* The second sequence's rows: untouched. A mixed step is what a naive "any request in the
     * step asked for it" would get wrong. */
    CHECK_EQ(mask[3], 0);
    CHECK_EQ(mask[5], 0);
}

TEST(the_mask_is_all_zero_when_no_request_asked) {
    Step s(3, 2);
    int32_t mask[8] = { 9, 9, 9, 9, 9, 9, 9, 9 };
    int64_t n = 0;
    CHECK_OK(run_derive(s, mask, 8, &n));
    CHECK_EQ(n, (int64_t) 6);
    for (int i = 0; i < 6; ++i) CHECK_EQ(mask[i], 0);
}

TEST(the_derivation_refuses_a_buffer_too_small) {
    Step s(2, 4);
    int32_t mask[4] = {};
    int64_t n = 0;
    CHECK(run_derive(s, mask, 4, &n) < 0);   /* 8 rows in 4 slots */
}

TEST(the_reference_projection_removes_the_direction_per_stream) {
    /* Directly the operation the package's README states, on a synthetic stream: after one
     * application every stream's component along v is (1 - scale) times what it was, and with a
     * unit direction at the stored scale 1 it is exactly zero, i.e. h -= (h.v) v. Run at two
     * widths: a gated stream (hc 2) and a single plain one (hc 1 -- inkling2's bf16 residual,
     * where the stream loop is one pass). */
    const int64_t n = 8, rows = 2;
    for (const int64_t hc : { (int64_t) 2, (int64_t) 1 }) {
    std::vector<float> h((size_t) (rows * hc * n));
    std::vector<float> v((size_t) n);
    std::vector<int32_t> on{ 1, 0 };
    for (int64_t i = 0; i < n; ++i) v[(size_t) i] = (i % 2) ? 0.6f : 0.8f;
    for (int64_t r = 0; r < rows; ++r)
        for (int64_t c = 0; c < hc; ++c)
            for (int64_t i = 0; i < n; ++i)
                h[(size_t) ((r * hc + c) * n + i)] = (float) (0.1 * (r + 1) + 0.05 * (double) c +
                                                             0.01 * (double) i);

    /* The expected result, computed here independently of the kernel. */
    std::vector<float> want = h;
    for (int64_t c = 0; c < hc; ++c) {
        double dot = 0.0;
        for (int64_t i = 0; i < n; ++i) dot += (double) h[(size_t) ((0 * hc + c) * n + i)] * v[(size_t) i];
        for (int64_t i = 0; i < n; ++i)
            want[(size_t) ((0 * hc + c) * n + i)] =
                (float) ((double) h[(size_t) ((0 * hc + c) * n + i)] - dot * (double) v[(size_t) i]);
    }

    /* Call libref's own launch, the way the engine does: through the plugin's kernel table. */
    const RadKernelInfo* k = libref_kernel("hc_project");
    if (!k || !k->launch) {
        ARTIFACT_MISSING("libref.so with an hc_project kernel");
    }

    RadTensor t[3]{};
    t[0].data = h.data(); t[0].dtype = RAD_F32; t[0].rank = 2;
    t[0].shape[0] = rows; t[0].shape[1] = hc * n;
    t[0].stride[0] = hc * n; t[0].stride[1] = 1;
    t[1].data = v.data(); t[1].dtype = RAD_F32; t[1].rank = 1;
    t[1].shape[0] = n; t[1].stride[0] = 1;
    t[2].data = on.data(); t[2].dtype = RAD_I32; t[2].rank = 1;
    t[2].shape[0] = rows; t[2].stride[0] = 1;

    const RadParam ps[] = {
        RAD_RANGE("M", 1, (int64_t) rows),
        RAD_INT("n", n),
        RAD_INT("hc", hc),
        RAD_F64("scale", 1.0),
        RAD_STR("dtype", "f32"),
    };
    RadArgs a{};
    a.t = t; a.n_t = 3;
    a.p = ps; a.n_p = (int)(sizeof(ps) / sizeof(ps[0]));

    const int rc = k->launch(&a, nullptr);
    CHECK_OK(rc);

    for (size_t i = 0; i < h.size(); ++i) CHECK_NEAR(h[i], want[i], 1e-5);

    /* The row with a zero mask is untouched, bit for bit: that is what makes an unprojected
     * request identical to a deployment with no vector loaded. */
    for (int64_t c = 0; c < hc; ++c)
        for (int64_t i = 0; i < n; ++i) {
            const size_t k = (size_t) ((1 * hc + c) * n + i);
            CHECK_EQ(std::memcmp(&h[k], &want[k], sizeof(float)), 0);
        }
    }
}

static void check_additive_and_single_stream(const RadKernelInfo* k) {
    CHECK((k->capabilities & RAD_KERNEL_CAP_CVEC_ADD) != 0);
    for (int64_t hc : { (int64_t) 1, (int64_t) 4 }) {
        const int64_t n = 64, N = 3, L = 2, block = L * n, l = 1, rows = 5;
        std::vector<float> table((size_t) (N * block + block),
                                 std::numeric_limits<float>::quiet_NaN());
        for (int64_t s = 0; s < N * L; ++s) {
            std::vector<float> row = some_values((size_t) n, 1.0 + (double) s);
            normalise(row.data(), n);
            std::copy(row.begin(), row.end(), table.begin() + s * n);
        }
        /* Mix off (0), project slot 0 (+1), additive slot 1 (-(1+block)), additive slot 2
         * (-(1+2*block)), project slot 2 (+(1+2*block)) in one launch. */
        const std::vector<int32_t> on{
            0, 1, -(int32_t)(1 + block), -(int32_t)(1 + 2 * block), (int32_t)(1 + 2 * block)
        };
        const double sc = 0.75;
        std::vector<float> h = some_values((size_t) (rows * hc * n), 3.0);
        std::vector<float> want = h;
        for (int64_t r = 0; r < rows; ++r) {
            const int32_t sw = on[(size_t) r];
            if (sw == 0) continue;
            const int64_t off = sw < 0 ? -(int64_t) sw - 1 : (int64_t) sw - 1;
            const float* d = table.data() + l * n + off;
            for (int64_t c = 0; c < hc; ++c) {
                float* hr = want.data() + (r * hc + c) * n;
                if (sw < 0) {
                    for (int64_t i = 0; i < n; ++i) hr[i] = (float) ((double) hr[i] + sc * d[i]);
                } else {
                    double dot = 0.0;
                    for (int64_t i = 0; i < n; ++i) dot += (double) hr[i] * d[i];
                    for (int64_t i = 0; i < n; ++i)
                        hr[i] = (float) ((double) hr[i] - dot * sc * d[i]);
                }
            }
        }
        CHECK_OK(launch_project(k, h, table.data() + l * n, on, n, hc, sc));
        for (size_t i = 0; i < h.size(); ++i) CHECK_NEAR(h[i], want[i], 1e-5);
        /* Row 0 is off: untouched bit for bit. */
        CHECK_EQ(std::memcmp(h.data(), want.data(), (size_t) (hc * n) * sizeof(float)), 0);
    }
}

TEST(libref_supports_additive_mixed_batch_and_single_stream) {
    const RadKernelInfo* k = libref_kernel("hc_project");
    if (!k || !k->launch) ARTIFACT_MISSING("libref.so with an hc_project kernel");
    check_additive_and_single_stream(k);
}

TEST(libavx_supports_additive_mixed_batch_and_single_stream) {
    const RadKernelInfo* k = host_kernel("libavx.so", "hc_project");
    if (!k || !k->launch) ARTIFACT_MISSING("libavx.so with an hc_project kernel");
    check_additive_and_single_stream(k);
}

TEST(the_mask_encodes_additive_requests_as_negative_offsets) {
    Step s(3, 2);
    s.reqs[0].sp.use_control_vector = true;
    s.reqs[0].cvec_offset = 64;
    s.reqs[0].cvec_add = false;
    s.reqs[1].sp.use_control_vector = true;
    s.reqs[1].cvec_offset = 128;
    s.reqs[1].cvec_add = true;
    s.reqs[2].sp.use_control_vector = false;

    int32_t mask[8] = {};
    int64_t n = 0;
    CHECK_OK(run_derive(s, mask, 8, &n));
    CHECK_EQ(n, (int64_t) 6);
    CHECK_EQ(mask[0], 65);
    CHECK_EQ(mask[1], 65);
    CHECK_EQ(mask[2], -129);
    CHECK_EQ(mask[3], -129);
    CHECK_EQ(mask[4], 0);
    CHECK_EQ(mask[5], 0);
}

TEST(the_mask_encodes_two_slot_stack_in_two_rows_and_preserves_single_row_fallback) {
    Step s(3, 2);
    /* Seq 0: stock (off). */
    s.reqs[0].sp.use_control_vector = false;
    /* Seq 1: single-slot project at offset 64. */
    s.reqs[1].sp.use_control_vector = true;
    s.reqs[1].cvec_offset = 64;
    s.reqs[1].cvec_add = false;
    /* Seq 2: two-slot stack: pass 1 project at offset 0, pass 2 add at offset 128. */
    s.reqs[2].sp.use_control_vector = true;
    s.reqs[2].cvec_offset = 0;
    s.reqs[2].cvec_add = false;
    s.reqs[2].cvec_on2 = true;
    s.reqs[2].cvec_offset2 = 128;
    s.reqs[2].cvec_add2 = true;

    int32_t mask[24];
    std::fill_n(mask, 24, 777);
    int64_t n = 0;
    CHECK_EQ(run_derive(s, mask, 6, &n), (int) RAD_E_FULL);
    CHECK_EQ(run_derive(s, mask, 23, &n), (int) RAD_E_FULL);
    CHECK_OK(run_derive(s, mask, 24, &n));
    CHECK_EQ(n, (int64_t) (8 + 6));
    /* Pass 1 (row 0, stride 8): stock, proj@64, proj@0. */
    CHECK_EQ(mask[0], 0);
    CHECK_EQ(mask[1], 0);
    CHECK_EQ(mask[2], 65);
    CHECK_EQ(mask[3], 65);
    CHECK_EQ(mask[4], 1);
    CHECK_EQ(mask[5], 1);
    /* Padding in [n_tok, stride) is zeroed so H2D copies no uninitialised words. */
    CHECK_EQ(mask[6], 0);
    CHECK_EQ(mask[7], 0);
    /* Pass 2 (row 1, at offset 8): stock, 0 (1-slot only), add@128. */
    CHECK_EQ(mask[8], 0);
    CHECK_EQ(mask[9], 0);
    CHECK_EQ(mask[10], 0);
    CHECK_EQ(mask[11], 0);
    CHECK_EQ(mask[12], -129);
    CHECK_EQ(mask[13], -129);

    /* Applying pass 1 then pass 2 on libref matches sequential project -> add per row. */
    const RadKernelInfo* k = libref_kernel("hc_project");
    if (!k || !k->launch) ARTIFACT_MISSING("libref.so with an hc_project kernel");
    const int64_t n_embd = 16, n_layers = 4, block = n_layers * n_embd, l = 2, hc = 1;
    const float sc = 0.5f;
    std::vector<float> table(3 * block, 0.0f);
    for (int slot = 0; slot < 3; ++slot)
        for (int64_t i = 0; i < n_embd; ++i)
            table[(size_t) (slot * block + l * n_embd + i)] =
                0.15f * std::sin((float) (slot * 17 + i * 3 + 1));
    std::vector<float> h(6 * n_embd);
    for (size_t i = 0; i < h.size(); ++i) h[i] = 0.4f * std::cos((float) (i * 5 + 2));
    std::vector<float> want = h;
    std::vector<int32_t> on1(mask, mask + 6);
    std::vector<int32_t> on2(mask + 8, mask + 14);
    for (int pass = 0; pass < 2; ++pass) {
        const auto& on = pass == 0 ? on1 : on2;
        for (int64_t r = 0; r < 6; ++r) {
            if (on[(size_t) r] == 0) continue;
            const bool is_add = on[(size_t) r] < 0;
            const int64_t off = (is_add ? -on[(size_t) r] : on[(size_t) r]) - 1;
            const float* d = table.data() + l * n_embd + off;
            float* hr = want.data() + r * n_embd;
            if (is_add) {
                for (int64_t i = 0; i < n_embd; ++i) hr[i] = (float) ((double) hr[i] + sc * d[i]);
            } else {
                double dot = 0.0;
                for (int64_t i = 0; i < n_embd; ++i) dot += (double) hr[i] * d[i];
                for (int64_t i = 0; i < n_embd; ++i)
                    hr[i] = (float) ((double) hr[i] - dot * sc * d[i]);
            }
        }
    }
    CHECK_OK(launch_project(k, h, table.data() + l * n_embd, on1, n_embd, hc, sc));
    CHECK_OK(launch_project(k, h, table.data() + l * n_embd, on2, n_embd, hc, sc));
    for (size_t i = 0; i < h.size(); ++i) CHECK_NEAR(h[i], want[i], 1e-5);
    /* Stock rows 0..1 are untouched bit for bit. */
    CHECK_EQ(std::memcmp(h.data(), want.data(), (size_t) (2 * n_embd) * sizeof(float)), 0);
}

TEST(cast_route_and_add_work_on_single_and_multi_stream_hc) {
    const RadKernelInfo* kr = libref_kernel("hc_cast_route");
    const RadKernelInfo* ka = libref_kernel("hc_cast_add");
    if (!kr || !kr->launch || !ka || !ka->launch)
        ARTIFACT_MISSING("libref.so with hc_cast_route and hc_cast_add kernels");

    for (const int64_t hc : { (int64_t)1, (int64_t)4 }) {
        const int64_t n = 8, R = 2, E = 2, S = 16, M = 5;
        /* Router: mu = 0, W[0] = +e_0, W[1] = +e_1, bias = 0. */
        std::vector<float> rtbl((size_t)((1 + R) * n + R), 0.0f);
        rtbl[(size_t)(1 * n + 0)] = 1.0f;
        rtbl[(size_t)(2 * n + 1)] = 1.0f;
        /* Route 0: [-1, 0, 0]; Route 1: [-1, 0, 1]. */
        std::vector<int32_t> rmap = { -1, 0, 0,  -1, 0, 1 };
        std::vector<float> dir((size_t)(E * n), 0.0f);
        for (int64_t i = 0; i < n; ++i) {
            dir[(size_t)(0 * n + i)] = 0.25f;
            dir[(size_t)(1 * n + i)] = -0.50f;
        }
        std::vector<int32_t> seq_route((size_t)S, -1);

        /* 5 rows:
         * row 0: stock (0)
         * row 1: slot 2, phase 1 (route -> 0, Thinking ON prefill-last)
         * row 2: slot 3, phase 5 (route -> 1, Thinking OFF prefill-last)
         * row 3: slot 2, phase 2 (THINK_EARLY -> expert -1 -> untouched)
         * row 4: slot 3, phase 4 (OUTPUT -> expert 1 -> -0.50 on all hc streams) */
        std::vector<float> h((size_t)(M * hc * n), 0.0f);
        for (int64_t s = 0; s < hc; ++s) {
            h[(size_t)((1 * hc + s) * n + 0)] = 2.0f;  /* strong route 0 */
            h[(size_t)((2 * hc + s) * n + 1)] = 3.0f;  /* strong route 1 */
        }
        std::vector<int32_t> on = { 0, (2 << 8) | 1, (3 << 8) | 5, (2 << 8) | 2, (3 << 8) | 4 };

        auto mk = [](void* p, uint32_t dt, int64_t a, int64_t b = 0) {
            RadTensor t{};
            t.data = p; t.dtype = dt;
            if (b > 0) { t.rank = 2; t.shape[0] = a; t.shape[1] = b; t.stride[0] = b; t.stride[1] = 1; }
            else       { t.rank = 1; t.shape[0] = a; t.stride[0] = 1; }
            return t;
        };

        /* 1. Route */
        {
            const RadParam ps[] = {
                RAD_INT("M", M), RAD_INT("n", n), RAD_INT("hc", hc),
                RAD_INT("n_routes", R), RAD_INT("max_slots", S),
                RAD_F64("min_margin", 0.0), RAD_STR("dtype", "f32"),
            };
            RadTensor ts[4] = {
                mk(h.data(), RAD_F32, M, hc * n),
                mk(rtbl.data(), RAD_F32, (int64_t)rtbl.size()),
                mk(on.data(), RAD_I32, M),
                mk(seq_route.data(), RAD_I32, S),
            };
            RadArgs a{ ts, 4, ps, 7, nullptr, 0 };
            CHECK_OK(kr->launch(&a, nullptr));
            CHECK_EQ(seq_route[2], 0);
            CHECK_EQ(seq_route[3], 1);
        }

        /* 2. Add with post_router = 0: row 2 (phase 5) untouched; row 4 steered by expert 1. */
        std::vector<float> h0 = h;
        {
            const RadParam ps[] = {
                RAD_INT("M", M), RAD_INT("n", n), RAD_INT("hc", hc),
                RAD_INT("n_routes", R), RAD_INT("n_experts", E),
                RAD_INT("max_slots", S), RAD_INT("post_router", 0), RAD_STR("dtype", "f32"),
            };
            RadTensor ts[5] = {
                mk(h0.data(), RAD_F32, M, hc * n),
                mk(dir.data(), RAD_F32, E * n),
                mk(rmap.data(), RAD_I32, R * 3),
                mk(seq_route.data(), RAD_I32, S),
                mk(on.data(), RAD_I32, M),
            };
            RadArgs a{ ts, 5, ps, 8, nullptr, 0 };
            CHECK_OK(ka->launch(&a, nullptr));
            CHECK_NEAR(h0[(size_t)(2 * hc * n + 1)], 3.0f, 1e-6);  /* phase 5 skipped pre-router */
            for (int64_t s = 0; s < hc; ++s)
                CHECK_NEAR(h0[(size_t)((4 * hc + s) * n + 0)], -0.50f, 1e-6);
            CHECK_NEAR(h0[(size_t)(3 * hc * n + 0)], 0.0f, 1e-6);  /* phase 2 expert -1 */
            CHECK_NEAR(h0[0], 0.0f, 1e-6);                         /* stock row 0 */
        }

        /* 3. Add with post_router = 1: row 2 (phase 5) ALSO steered across all hc streams! */
        std::vector<float> h1 = h;
        {
            const RadParam ps[] = {
                RAD_INT("M", M), RAD_INT("n", n), RAD_INT("hc", hc),
                RAD_INT("n_routes", R), RAD_INT("n_experts", E),
                RAD_INT("max_slots", S), RAD_INT("post_router", 1), RAD_STR("dtype", "f32"),
            };
            RadTensor ts[5] = {
                mk(h1.data(), RAD_F32, M, hc * n),
                mk(dir.data(), RAD_F32, E * n),
                mk(rmap.data(), RAD_I32, R * 3),
                mk(seq_route.data(), RAD_I32, S),
                mk(on.data(), RAD_I32, M),
            };
            RadArgs a{ ts, 5, ps, 8, nullptr, 0 };
            CHECK_OK(ka->launch(&a, nullptr));
            for (int64_t s = 0; s < hc; ++s) {
                CHECK_NEAR(h1[(size_t)((2 * hc + s) * n + 1)], 2.50f, 1e-6);
                CHECK_NEAR(h1[(size_t)((2 * hc + s) * n + 0)], -0.50f, 1e-6);
            }
        }
    }
}

TEST(cast_v2_routes16_ramp_boost_reroute_and_soft_margin) {
    const RadKernelInfo* kr = libref_kernel("hc_cast_route");
    const RadKernelInfo* ka = libref_kernel("hc_cast_add");
    if (!kr || !kr->launch || !ka || !ka->launch)
        ARTIFACT_MISSING("libref.so with hc_cast_route and hc_cast_add kernels");

    /* 1. 10 routes (> 8), soft_margin = 2.0, phase 6 re-route, and scale_q8 (0.5x ramp & 1.5x boost). */
    const int64_t n = 16, hc = 4, R = 10, E = 2, S = 16, M = 4;
    std::vector<float> rtbl((size_t)((1 + R) * n + R), 0.0f);
    for (int64_t c = 0; c < R; ++c) rtbl[(size_t)((1 + c) * n + c)] = 1.0f;
    std::vector<int32_t> rmap((size_t)(R * 3), -1);
    /* Route 8: think_late=0, output=0; Route 9: think_late=0, output=1. */
    rmap[8 * 3 + 1] = 0; rmap[8 * 3 + 2] = 0;
    rmap[9 * 3 + 1] = 0; rmap[9 * 3 + 2] = 1;

    std::vector<float> dir((size_t)(E * n), 0.0f);
    for (int64_t i = 0; i < n; ++i) {
        dir[(size_t)(0 * n + i)] = 1.0f;
        dir[(size_t)(1 * n + i)] = -2.0f;
    }
    std::vector<int32_t> seq_route((size_t)S, -1);

    auto mk = [](void* p, uint32_t dt, int64_t a, int64_t b = 0) {
        RadTensor t{};
        t.data = p; t.dtype = dt;
        if (b > 0) { t.rank = 2; t.shape[0] = a; t.shape[1] = b; t.stride[0] = b; t.stride[1] = 1; }
        else       { t.rank = 1; t.shape[0] = a; t.stride[0] = 1; }
        return t;
    };

    /* Row 0: slot 1, phase 1 -> pure route 8 (margin = 1.0; with soft_margin = 2.0 => conf = 0.50 -> cq = 64)
     * Row 1: slot 2, phase 6 (</think> re-route!) -> pure route 9 (margin = 1.0; conf = 0.50)
     * Row 2: slot 1, phase 3 with scale_q8 = 64 (0.5x ramp) -> total alpha = 0.5 * 0.5 = 0.25 -> +0.25
     * Row 3: slot 2, phase 5 with scale_q8 = 192 (1.5x boost) -> post_router=1 total alpha = 1.5 * 0.5 = 0.75 -> -1.50 */
    std::vector<float> h((size_t)(M * hc * n), 0.0f);
    for (int64_t s = 0; s < hc; ++s) {
        h[(size_t)((0 * hc + s) * n + 8)] = 3.0f;
        h[(size_t)((1 * hc + s) * n + 9)] = 4.0f;
        h[(size_t)((3 * hc + s) * n + 9)] = 4.0f;
    }
    std::vector<int32_t> on = {
        (1 << 8) | 1,
        (2 << 8) | 6,
        (64 << 20) | (1 << 8) | 3,
        (192 << 20) | (3 << 8) | 5,
    };
    {
        const RadParam ps[] = {
            RAD_INT("M", M), RAD_INT("n", n), RAD_INT("hc", hc),
            RAD_INT("n_routes", R), RAD_INT("max_slots", S),
            RAD_F64("min_margin", 0.0), RAD_F64("soft_margin", 2.0), RAD_STR("dtype", "f32"),
        };
        RadTensor ts[4] = {
            mk(h.data(), RAD_F32, M, hc * n),
            mk(rtbl.data(), RAD_F32, (int64_t)rtbl.size()),
            mk(on.data(), RAD_I32, M),
            mk(seq_route.data(), RAD_I32, S),
        };
        RadArgs a{ ts, 4, ps, 8, nullptr, 0 };
        CHECK_OK(kr->launch(&a, nullptr));
        CHECK_EQ(seq_route[1] & 0xFF, 8);
        CHECK_EQ((seq_route[1] >> 8) & 0x3FF, 64);
        CHECK_EQ(seq_route[2] & 0xFF, 9);
        CHECK_EQ((seq_route[2] >> 8) & 0x3FF, 64);
        CHECK_EQ(seq_route[3] & 0xFF, 9);
        CHECK_EQ((seq_route[3] >> 8) & 0x3FF, 64);
    }
    {
        const RadParam ps[] = {
            RAD_INT("M", M), RAD_INT("n", n), RAD_INT("hc", hc),
            RAD_INT("n_routes", R), RAD_INT("n_experts", E),
            RAD_INT("max_slots", S), RAD_INT("post_router", 1), RAD_STR("dtype", "f32"),
        };
        RadTensor ts[5] = {
            mk(h.data(), RAD_F32, M, hc * n),
            mk(dir.data(), RAD_F32, E * n),
            mk(rmap.data(), RAD_I32, R * 3),
            mk(seq_route.data(), RAD_I32, S),
            mk(on.data(), RAD_I32, M),
        };
        RadArgs a{ ts, 5, ps, 8, nullptr, 0 };
        CHECK_OK(ka->launch(&a, nullptr));
        for (int64_t s = 0; s < hc; ++s) {
            /* Row 1 (phase 6 post_router=1): route 9 output expert 1 (-2.0) * conf(0.5) = -1.0 */
            CHECK_NEAR(h[(size_t)((1 * hc + s) * n + 0)], -1.0f, 1e-5);
            CHECK_NEAR(h[(size_t)((1 * hc + s) * n + 9)],  3.0f, 1e-5);
            /* Row 2 (phase 3 ramp 0.5x * conf 0.5x): expert 0 (+1.0) * 0.25 = +0.25 */
            CHECK_NEAR(h[(size_t)((2 * hc + s) * n + 0)],  0.25f, 1e-5);
            /* Row 3 (phase 5 boost 1.5x * conf 0.5x): expert 1 (-2.0) * 0.75 = -1.50 */
            CHECK_NEAR(h[(size_t)((3 * hc + s) * n + 0)], -1.50f, 1e-5);
        }
    }

    /* 2. Verify d_cast_on_rows derivation for linear ramp, prefill_out_boost, and </think> re-route. */
    using namespace rad;
    const int idx = derive_index("cast_on_rows");
    CHECK(idx >= 0);
    const DeriveRow* row = derive_row(idx);
    CHECK(row != nullptr);

    CastRuntimeConfig cfg;
    cfg.think_after = 24;
    cfg.think_ramp_start = 10;
    cfg.think_ramp_end = 30;
    cfg.prefill_out_boost = 1.5f;
    cfg.reroute_on_think_close = true;

    Request req{};
    req.use_cast = true;
    req.prompt = { 1, 2, 3, 4 };
    req.sp.reasoning.open = 100;
    req.sp.reasoning.close = 101;
    req.sp.reasoning.starts_open = true;

    /* Case A: inside <think>, body = 20 (halfway between 10 and 30 => phase 3, scale_q8 = 64). */
    req.output.assign(20, 7);
    StepPlan plan{};
    StepEntry se{}; se.req = &req; se.card = 3;
    plan.e.push_back(se);
    int32_t cu[2] = { 0, 1 };
    int32_t pos[1] = { (int32_t)(req.prompt.size() + req.output.size() - 1) };
    DeriveInput di{};
    di.plan = &plan; di.cu_seqlens = cu; di.positions = pos; di.n_tok = 1; di.n_seq = 1;
    di.cast_cfg = &cfg;
    int32_t out[4] = {}; int64_t n_out = 0;
    CHECK_OK(row->fn(di, out, 4, &n_out));
    CHECK_EQ(n_out, 1);
    CHECK_EQ(out[0] & 0xF, 3);
    CHECK_EQ((out[0] >> 8) & 0xFFF, 3);
    CHECK_EQ((out[0] >> 20) & 0x3FF, 64);

    /* Case B: </think> just closed on last token => phase 6! */
    req.output.push_back(101);
    pos[0] = (int32_t)(req.prompt.size() + req.output.size() - 1);
    CHECK_OK(row->fn(di, out, 4, &n_out));
    CHECK_EQ(out[0] & 0xF, 6);
    CHECK_EQ((out[0] >> 8) & 0xFFF, 3);

    /* Case C: next token after </think> => phase 4 (OUTPUT)! */
    req.output.push_back(55);
    pos[0] = (int32_t)(req.prompt.size() + req.output.size() - 1);
    CHECK_OK(row->fn(di, out, 4, &n_out));
    CHECK_EQ(out[0] & 0xF, 4);

    /* Case D: Thinking OFF prefill-last => phase 5 with scale_q8 = 192 (1.5x)! */
    req.sp.reasoning.starts_open = false;
    req.prompt = { 1, 2, 101, 4 };
    req.output.clear();
    pos[0] = 3;
    CHECK_OK(row->fn(di, out, 4, &n_out));
    CHECK_EQ(out[0] & 0xF, 5);
    CHECK_EQ((out[0] >> 20) & 0x3FF, 192);

    /* Case E: per_token_route = true sets bit 0x10 and routes 2 tokens of the SAME slot
     * to 2 DIFFERENT routes cleanly in one speculative verify step (zero race!). */
    cfg.per_token_route = true;
    CHECK_OK(row->fn(di, out, 4, &n_out));
    CHECK_EQ(out[0] & 0x10, 0x10);
    {
        const int64_t S2 = 256 + 16;
        std::vector<int32_t> sr2((size_t)S2, -1);
        std::vector<float> hp((size_t)(2 * hc * n), 0.0f);
        for (int64_t s = 0; s < hc; ++s) {
            hp[(size_t)((0 * hc + s) * n + 8)] = 3.0f;  /* row 0 -> route 8 -> expert 0 (+1.0) */
            hp[(size_t)((1 * hc + s) * n + 9)] = 4.0f;  /* row 1 -> route 9 -> expert 1 (-2.0) */
        }
        /* Both rows belong to slot 3 (same sequence in a speculative verify step!) */
        std::vector<int32_t> onp = { (3 << 8) | 0x10 | 4, (3 << 8) | 0x10 | 4 };
        const RadParam psr[] = {
            RAD_INT("M", 2), RAD_INT("n", n), RAD_INT("hc", hc),
            RAD_INT("n_routes", R), RAD_INT("max_slots", S2),
            RAD_F64("min_margin", 0.0), RAD_F64("soft_margin", 0.0), RAD_STR("dtype", "f32"),
        };
        RadTensor tsr[4] = {
            mk(hp.data(), RAD_F32, 2, hc * n), mk(rtbl.data(), RAD_F32, (int64_t)rtbl.size()),
            mk(onp.data(), RAD_I32, 2), mk(sr2.data(), RAD_I32, S2),
        };
        RadArgs ar{ tsr, 4, psr, 8, nullptr, 0 };
        CHECK_OK(kr->launch(&ar, nullptr));
        CHECK_EQ(sr2[256 + 0], 8);
        CHECK_EQ(sr2[256 + 1], 9);

        const RadParam psa[] = {
            RAD_INT("M", 2), RAD_INT("n", n), RAD_INT("hc", hc),
            RAD_INT("n_routes", R), RAD_INT("n_experts", E),
            RAD_INT("max_slots", S2), RAD_INT("post_router", 1), RAD_STR("dtype", "f32"),
        };
        RadTensor tsa[5] = {
            mk(hp.data(), RAD_F32, 2, hc * n), mk(dir.data(), RAD_F32, E * n),
            mk(rmap.data(), RAD_I32, R * 3), mk(sr2.data(), RAD_I32, S2), mk(onp.data(), RAD_I32, 2),
        };
        RadArgs aa{ tsa, 5, psa, 8, nullptr, 0 };
        CHECK_OK(ka->launch(&aa, nullptr));
        for (int64_t s = 0; s < hc; ++s) {
            CHECK_NEAR(hp[(size_t)((0 * hc + s) * n + 0)],  1.0f, 1e-5);
            CHECK_NEAR(hp[(size_t)((1 * hc + s) * n + 0)], -2.0f, 1e-5);
        }
    }
}

TEST(cast_v2_dynamic_top2_blending) {
    const RadKernelInfo* kr = libref_kernel("hc_cast_route");
    const RadKernelInfo* ka = libref_kernel("hc_cast_add");
    if (!kr || !kr->launch || !ka || !ka->launch)
        ARTIFACT_MISSING("libref.so with hc_cast_route and hc_cast_add kernels");

    /* 4 routes, 3 experts, n=8, hc=2.
     * W[c] = e_c (unit vector on channel c), mu = 0, bias = 0.
     * rtbl layout: [mu(n), W(R*n), bias(R), compat_bits(R)].
     * For normalized h, score[c] = h[c] / ||h||. */
    const int64_t n = 8, hc = 2, R = 4, E = 3, S = 16;
    std::vector<float> rtbl((size_t)((1 + R) * n + 2 * R), 0.0f);
    for (int64_t c = 0; c < R; ++c) rtbl[(size_t)((1 + c) * n + c)] = 1.0f;
    /* Compatible pairs: (0, 1) and (0, 2). Incompatible pairs: (1, 3), etc. */
    const size_t compat_off = (size_t)((1 + R) * n + R);
    rtbl[compat_off + 0] = (float)((1u << 1) | (1u << 2));
    rtbl[compat_off + 1] = (float)(1u << 0);
    rtbl[compat_off + 2] = (float)(1u << 0);
    rtbl[compat_off + 3] = 0.0f;

    /* rmap[route * 3 + p_idx]: (think_early, think_late, output)
     * Route 0: (0, 0, 0)
     * Route 1: (1, 0, -1)  -> think_early=1 (distinct from 0), think_late=0 (same as route 0!), output=-1 (none!)
     * Route 2: (-1, 2, 2)  -> think_early=-1 (none!), think_late=2, output=2
     * Route 3: (2, 2, 2) */
    std::vector<int32_t> rmap = {
         0, 0,  0,
         1, 0, -1,
        -1, 2,  2,
         2, 2,  2,
    };

    std::vector<float> dir((size_t)(E * n), 0.0f);
    for (int64_t i = 0; i < n; ++i) {
        dir[(size_t)(0 * n + i)] = 1.0f;
        dir[(size_t)(1 * n + i)] = 2.0f;
        dir[(size_t)(2 * n + i)] = -4.0f;
    }

    auto mk = [](void* p, uint32_t dt, int64_t a, int64_t b = 0) {
        RadTensor t{};
        t.data = p; t.dtype = dt;
        if (b > 0) { t.rank = 2; t.shape[0] = a; t.shape[1] = b; t.stride[0] = b; t.stride[1] = 1; }
        else       { t.rank = 1; t.shape[0] = a; t.stride[0] = 1; }
        return t;
    };

    /* Test routing 6 slots with min_margin=0.25, soft_margin=0.0, top2_min_score=0.30:
     * Row 0 (slot 1): pure top-1! h=[0.95, 0.20, 0, ...] -> s0=0.9785, s1=0.2060 (<0.30).
     *   Expect pure top-1: r1=0, r2=0, w1_q=0, w2_q6=0 -> raw == 0!
     * Row 1 (slot 2): compatible co-active top-2 (0 & 1)! h=[0.80, 0.60, 0, ...] -> s0=0.80, s1=0.60 (>=0.30), s2=0.0.
     *   s0 - s1 = 0.20 < min_margin (0.25), yet s0 - s2 = 0.80 >= 0.25 -> active!
     *   ratio = (0.60 - 0.30) / max(0.80 - 0.30, 0.25) = 0.60 -> w2_q6 = round(0.60 * 64) = 38.
     * Row 2 (slot 3): compatible co-active top-2 (2 & 0) where e1=-1, e2=0 on phase 2!
     *   Expect r1=2, r2=0, w2_q6=38!
     * Row 3 (slot 4): 3-way tie below min_margin -> latches -1 (Stock)!
     * Row 4 (slot 5): INCOMPATIBLE pair (1 & 3), both >= 0.30 (s1=0.85, s3=0.527, s1-s3=0.323 >= 0.25).
     *   compat bit == 0 -> stays PURE top-1 (r1=1, r2=0, w2_q6=0 -> raw == 1)!
     * Row 5 (slot 6): INCOMPATIBLE pair (1 & 3), both >= 0.30, close margin (s1=0.78, s3=0.626, s1-s3=0.154 < 0.25).
     *   compat bit == 0 -> normal top-1 margin < min_margin -> Stock (-1)! */
    const int64_t M = 6;
    std::vector<float> hr((size_t)(M * hc * n), 0.0f);
    for (int64_t s = 0; s < hc; ++s) {
        hr[(size_t)((0 * hc + s) * n + 0)] = 0.95f;
        hr[(size_t)((0 * hc + s) * n + 1)] = 0.20f;

        hr[(size_t)((1 * hc + s) * n + 0)] = 0.80f;
        hr[(size_t)((1 * hc + s) * n + 1)] = 0.60f;

        hr[(size_t)((2 * hc + s) * n + 0)] = 0.60f;
        hr[(size_t)((2 * hc + s) * n + 2)] = 0.80f;

        hr[(size_t)((3 * hc + s) * n + 0)] = 0.60f;
        hr[(size_t)((3 * hc + s) * n + 1)] = 0.55f;
        hr[(size_t)((3 * hc + s) * n + 2)] = 0.50f;

        hr[(size_t)((4 * hc + s) * n + 1)] = 0.85f;
        hr[(size_t)((4 * hc + s) * n + 3)] = 0.5268f;

        hr[(size_t)((5 * hc + s) * n + 1)] = 0.78f;
        hr[(size_t)((5 * hc + s) * n + 3)] = 0.6258f;
    }
    std::vector<int32_t> on_r = {
        (1 << 8) | 1, (2 << 8) | 1, (3 << 8) | 1, (4 << 8) | 1, (5 << 8) | 1, (6 << 8) | 1,
    };
    std::vector<int32_t> seq_route((size_t)S, -1);
    {
        const RadParam ps[] = {
            RAD_INT("M", M), RAD_INT("n", n), RAD_INT("hc", hc),
            RAD_INT("n_routes", R), RAD_INT("max_slots", S),
            RAD_F64("min_margin", 0.25), RAD_F64("soft_margin", 0.0),
            RAD_F64("top2_min_score", 0.30), RAD_STR("dtype", "f32"),
        };
        RadTensor ts[4] = {
            mk(hr.data(), RAD_F32, M, hc * n),
            mk(rtbl.data(), RAD_F32, (int64_t)rtbl.size()),
            mk(on_r.data(), RAD_I32, M),
            mk(seq_route.data(), RAD_I32, S),
        };
        RadArgs a{ ts, 4, ps, 9, nullptr, 0 };
        CHECK_OK(kr->launch(&a, nullptr));

        /* Slot 1: pure top-1 -> exact bit-identical 0. */
        CHECK_EQ(seq_route[1], 0);
        /* Slot 2: compatible (0, 1) -> r1=0, r2=1, cq=0, w2_q6=38. */
        CHECK(seq_route[2] >= 0);
        CHECK_EQ(seq_route[2] & 0xF, 0);
        CHECK_EQ((seq_route[2] >> 4) & 0xF, 1);
        CHECK_EQ((seq_route[2] >> 8) & 0x1FF, 0);
        CHECK_EQ((seq_route[2] >> 17) & 0x7F, 38);
        /* Slot 3: compatible (2, 0) -> r1=2, r2=0, cq=0, w2_q6=38. */
        CHECK(seq_route[3] >= 0);
        CHECK_EQ(seq_route[3] & 0xF, 2);
        CHECK_EQ((seq_route[3] >> 4) & 0xF, 0);
        CHECK_EQ((seq_route[3] >> 17) & 0x7F, 38);
        /* Slot 4: 3-way tie -> Stock (-1). */
        CHECK_EQ(seq_route[4], -1);
        /* Slot 5: incompatible (1, 3) above min_margin -> pure top-1 (raw == 1, w2_q6 == 0). */
        CHECK_EQ(seq_route[5], 1);
        /* Slot 6: incompatible (1, 3) below min_margin -> Stock (-1). */
        CHECK_EQ(seq_route[6], -1);
    }

    /* Now test hc_cast_add across 7 rows on zero-initialized h:
     * Row 0: slot 1, phase 2 (pure top-1: e1=0, w2=0) -> +1.0
     * Row 1: slot 2, phase 2 (compatible blend: e1=0 (+1.0)*1.0 + e2=1 (+2.0)*(38/64)) -> 2.1875
     * Row 2: slot 2, phase 3 (e1=0, e2=0 SAME expert -> NO double add!) -> +1.0
     * Row 3: slot 2, phase 4 (e1=0, e2=-1 -> only e1!) -> +1.0
     * Row 4: slot 3, phase 2 (e1=-1, e2=0 -> only e2 * (38/64)!) -> +0.59375
     * Row 5: slot 4, phase 2 (Stock -1 -> 0.0)
     * Row 6: slot 5, phase 2 (incompatible pair -> pure top-1 route 1, expert 1 only (+2.0), NOT route 3 (-4.0)!) */
    const int64_t MA = 7;
    std::vector<float> ha((size_t)(MA * hc * n), 0.0f);
    std::vector<int32_t> on_a = {
        (1 << 8) | 2,
        (2 << 8) | 2,
        (2 << 8) | 3,
        (2 << 8) | 4,
        (3 << 8) | 2,
        (4 << 8) | 2,
        (5 << 8) | 2,
    };
    {
        const RadParam ps[] = {
            RAD_INT("M", MA), RAD_INT("n", n), RAD_INT("hc", hc),
            RAD_INT("n_routes", R), RAD_INT("n_experts", E),
            RAD_INT("max_slots", S), RAD_INT("post_router", 1), RAD_STR("dtype", "f32"),
        };
        RadTensor ts[5] = {
            mk(ha.data(), RAD_F32, MA, hc * n),
            mk(dir.data(), RAD_F32, E * n),
            mk(rmap.data(), RAD_I32, R * 3),
            mk(seq_route.data(), RAD_I32, S),
            mk(on_a.data(), RAD_I32, MA),
        };
        RadArgs a{ ts, 5, ps, 8, nullptr, 0 };
        CHECK_OK(ka->launch(&a, nullptr));

        const float w2 = 38.0f / 64.0f;
        for (int64_t s = 0; s < hc; ++s) {
            CHECK_NEAR(ha[(size_t)((0 * hc + s) * n + 0)], 1.0f, 1e-5);
            CHECK_NEAR(ha[(size_t)((1 * hc + s) * n + 0)], 1.0f + 2.0f * w2, 1e-5);
            CHECK_NEAR(ha[(size_t)((2 * hc + s) * n + 0)], 1.0f, 1e-5);
            CHECK_NEAR(ha[(size_t)((3 * hc + s) * n + 0)], 1.0f, 1e-5);
            CHECK_NEAR(ha[(size_t)((4 * hc + s) * n + 0)], 1.0f * w2, 1e-5);
            CHECK_NEAR(ha[(size_t)((5 * hc + s) * n + 0)], 0.0f, 1e-5);
            CHECK_NEAR(ha[(size_t)((6 * hc + s) * n + 0)], 2.0f, 1e-5);
        }
    }

    /* Verify soft_margin interacts cleanly with top2_min_score:
     * With soft_margin=1.60 on slot 2 (s0=0.80, s1=0.60, s2=0.0 -> margin=0.80):
     *   conf = 0.80 / 1.60 = 0.50 -> cq = 64 -> w1 = 0.50.
     *   ratio = 0.60 -> w2 = 0.50 * 0.60 = 0.30 -> w2_q6 = round(0.30 * 64) = 19. */
    {
        std::vector<int32_t> sr_soft((size_t)S, -1);
        const RadParam ps[] = {
            RAD_INT("M", M), RAD_INT("n", n), RAD_INT("hc", hc),
            RAD_INT("n_routes", R), RAD_INT("max_slots", S),
            RAD_F64("min_margin", 0.25), RAD_F64("soft_margin", 1.60),
            RAD_F64("top2_min_score", 0.30), RAD_STR("dtype", "f32"),
        };
        RadTensor ts[4] = {
            mk(hr.data(), RAD_F32, M, hc * n),
            mk(rtbl.data(), RAD_F32, (int64_t)rtbl.size()),
            mk(on_r.data(), RAD_I32, M),
            mk(sr_soft.data(), RAD_I32, S),
        };
        RadArgs a{ ts, 4, ps, 9, nullptr, 0 };
        CHECK_OK(kr->launch(&a, nullptr));
        CHECK_EQ(sr_soft[2] & 0xF, 0);
        CHECK_EQ((sr_soft[2] >> 4) & 0xF, 1);
        CHECK_EQ((sr_soft[2] >> 8) & 0x1FF, 64);
        CHECK_EQ((sr_soft[2] >> 17) & 0x7F, 19);
    }

    /* Verify RadControlVector::cast_flags packs top2_min_score in bits 1..15 and soft_margin in bits 16..31. */
    {
        rad::ControlVector cv{};
        cv.n_embd = n; cv.n_layers = 4;
        cv.scales.assign(4, 1.0f);
        cv.cast_loaded = true; cv.cast_n_routes = 4; cv.cast_n_experts = 3;
        cv.cast_soft_margin = 0.45f;
        cv.cast_top2_min_score = 0.35f;
        rad::CastDevice dev{};
        float dummy = 0.0f;
        dev.base = &dummy;
        const RadControlVector view = rad::control_vector_view(cv, &dummy, &dev);
        CHECK_EQ(view.cast_flags & 1u, 1u);
        CHECK_EQ((view.cast_flags >> 1) & 0x7FFFu, 350u);
        CHECK_EQ(view.cast_flags >> 16, 450u);

        cv.cast_top2_min_score = 0.0f;
        const RadControlVector view_off = rad::control_vector_view(cv, &dummy, &dev);
        CHECK_EQ((view_off.cast_flags >> 1) & 0x7FFFu, 0u);
        CHECK_EQ(view_off.cast_flags >> 16, 450u);
    }
}

TEST(cast_v2_per_engine_isolation) {
    /* Two independent engines (e.g. Engine A Latched + ramp + boost + reroute, vs Engine B
     * Per-Token + delayed think_after + no boost/reroute) must never clobber each other's
     * CastRuntimeConfig or trace slot queues across interleaved derivations. */
    using namespace rad;
    const int idx = derive_index("cast_on_rows");
    CHECK(idx >= 0);
    const DeriveRow* row = derive_row(idx);
    CHECK(row != nullptr);

    CastRuntimeConfig cfg_a;
    cfg_a.think_after            = 24;
    cfg_a.think_ramp_start       = 10;
    cfg_a.think_ramp_end         = 30;
    cfg_a.prefill_out_boost      = 1.5f;
    cfg_a.reroute_on_think_close = true;
    cfg_a.per_token_route        = false;

    CastRuntimeConfig cfg_b;
    cfg_b.think_after            = 64;
    cfg_b.think_ramp_start       = 64;
    cfg_b.think_ramp_end         = 64;
    cfg_b.prefill_out_boost      = 1.0f;
    cfg_b.reroute_on_think_close = false;
    cfg_b.per_token_route        = true;

    std::vector<CastRouteEvent> trace_a, trace_b;

    /* Thinking-open request at body = 20:
     *   Engine A: ramp [10..30] => phase 3, scale_q8 = 64, per_token bit = 0.
     *   Engine B: think_after = 64 => phase 2, scale_q8 = 0, per_token bit = 0x10. */
    Request req_think{};
    req_think.use_cast = true;
    req_think.prompt = { 1, 2, 3, 4 };
    req_think.sp.reasoning.open = 100;
    req_think.sp.reasoning.close = 101;
    req_think.sp.reasoning.starts_open = true;
    req_think.output.assign(20, 7);

    StepPlan plan{};
    StepEntry se{}; se.req = &req_think; se.card = 5;
    plan.e.push_back(se);
    int32_t cu[2] = { 0, 1 };
    int32_t pos[1] = { (int32_t)(req_think.prompt.size() + req_think.output.size() - 1) };

    DeriveInput da{};
    da.plan = &plan; da.cu_seqlens = cu; da.positions = pos; da.n_tok = 1; da.n_seq = 1;
    da.cast_cfg = &cfg_a; da.cast_route_events = &trace_a;

    DeriveInput db = da;
    db.cast_cfg = &cfg_b; db.cast_route_events = &trace_b;

    int32_t out_a[2] = {}, out_b[2] = {}, out_a2[2] = {};
    int64_t n_out = 0;

    CHECK_OK(row->fn(da, out_a, 2, &n_out));
    CHECK_OK(row->fn(db, out_b, 2, &n_out));
    CHECK_OK(row->fn(da, out_a2, 2, &n_out));

    /* Engine A first and second calls must match and be unaffected by Engine B. */
    CHECK_EQ(out_a[0], out_a2[0]);
    CHECK_EQ(out_a[0] & 0xF, 3);
    CHECK_EQ(out_a[0] & 0x10, 0);
    CHECK_EQ((out_a[0] >> 20) & 0x3FF, 64);

    /* Engine B keeps its own per_token_route bit and phase 2. */
    CHECK_EQ(out_b[0] & 0xF, 2);
    CHECK_EQ(out_b[0] & 0x10, 0x10);
    CHECK_EQ((out_b[0] >> 20) & 0x3FF, 0);

    /* Thinking-OFF prefill-last: Engine A gets boost=1.5x (192) & latched; Engine B gets 1.0x (0) & per-token. */
    Request req_off{};
    req_off.use_cast = true;
    req_off.prompt = { 1, 2, 101, 4 };
    req_off.sp.reasoning.open = 100;
    req_off.sp.reasoning.close = 101;
    req_off.sp.reasoning.starts_open = false;
    plan.e[0].req = &req_off;
    pos[0] = 3;

    CHECK_OK(row->fn(db, out_b, 2, &n_out));
    CHECK_OK(row->fn(da, out_a, 2, &n_out));
    CHECK_EQ(out_a[0] & 0xF, 5);
    CHECK_EQ(out_a[0] & 0x10, 0);
    CHECK_EQ((out_a[0] >> 20) & 0x3FF, 192);
    CHECK_EQ(out_b[0] & 0xF, 5);
    CHECK_EQ(out_b[0] & 0x10, 0x10);
    CHECK_EQ((out_b[0] >> 20) & 0x3FF, 0);

    /* </think> just closed: Engine A emits phase 6 (reroute), Engine B emits phase 4 (no reroute). */
    req_think.output.push_back(101);
    plan.e[0].req = &req_think;
    pos[0] = (int32_t)(req_think.prompt.size() + req_think.output.size() - 1);
    CHECK_OK(row->fn(da, out_a, 2, &n_out));
    CHECK_OK(row->fn(db, out_b, 2, &n_out));
    CHECK_EQ(out_a[0] & 0xF, 6);
    CHECK_EQ(out_b[0] & 0xF, 4);
    CHECK_EQ(out_b[0] & 0x10, 0x10);

    /* Null cast_cfg safely uses defaults without crashing. */
    DeriveInput ddef = da;
    ddef.cast_cfg = nullptr;
    ddef.cast_route_events = nullptr;
    CHECK_OK(row->fn(ddef, out_a, 2, &n_out));
    CHECK_EQ(out_a[0] & 0xF, 4);
    CHECK_EQ(out_a[0] & 0x10, 0);

    /* Multi-token BPE `<think>` / `</think>` phase tracking via CastRuntimeConfig::default_reasoning:
     * THINK_EARLY -> THINK_LATE -> REROUTE_THINK_CLOSE -> OUTPUT, with partial false prefix `</foo`
     * staying cleanly in THINK_LATE! */
    CastRuntimeConfig cfg_bpe{};
    cfg_bpe.think_after = 4;
    cfg_bpe.think_ramp_start = 4;
    cfg_bpe.think_ramp_end = 4;
    cfg_bpe.reroute_on_think_close = true;
    const int32_t open3[3]  = { 10, 11, 12 };
    const int32_t close3[3] = { 20, 11, 12 };
    cfg_bpe.default_reasoning.set_open_seq(open3, 3);
    cfg_bpe.default_reasoning.set_close_seq(close3, 3);

    Request req_bpe{};
    req_bpe.use_cast = true;
    req_bpe.prompt = { 1, 10, 11, 12 }; /* ends with multi-token <think> */
    /* 2 body tokens => THINK_EARLY (phase 2). */
    req_bpe.output = { 7, 7 };
    plan.e[0].req = &req_bpe;
    pos[0] = (int32_t)(req_bpe.prompt.size() + req_bpe.output.size() - 1);
    DeriveInput dbpe = da;
    dbpe.cast_cfg = &cfg_bpe;
    dbpe.cast_route_events = nullptr;
    CHECK_OK(row->fn(dbpe, out_a, 2, &n_out));
    CHECK_EQ(out_a[0] & 0xF, 2);

    /* Add false prefix [20, 99] + 2 body tokens => body=6 >= think_after(4) => THINK_LATE (phase 3). */
    req_bpe.output.insert(req_bpe.output.end(), { 20, 99, 7, 7 });
    pos[0] = (int32_t)(req_bpe.prompt.size() + req_bpe.output.size() - 1);
    CHECK_OK(row->fn(dbpe, out_a, 2, &n_out));
    CHECK_EQ(out_a[0] & 0xF, 3);

    /* Emit full 3-token </think> = [20, 11, 12] => just closed -> phase 6 (REROUTE_THINK_CLOSE). */
    req_bpe.output.insert(req_bpe.output.end(), { 20, 11, 12 });
    pos[0] = (int32_t)(req_bpe.prompt.size() + req_bpe.output.size() - 1);
    CHECK_OK(row->fn(dbpe, out_a, 2, &n_out));
    CHECK_EQ(out_a[0] & 0xF, 6);

    /* Next answer token => phase 4 (OUTPUT). */
    req_bpe.output.push_back(7);
    pos[0] = (int32_t)(req_bpe.prompt.size() + req_bpe.output.size() - 1);
    CHECK_OK(row->fn(dbpe, out_a, 2, &n_out));
    CHECK_EQ(out_a[0] & 0xF, 4);
}

TEST(cast_v2_per_token_multipiece_tok_route) {
    /* Simulate step_pipelined with K=2 pieces (r0=0, rows=2 and r0=2, rows=2) under per_token_route:
     * all 4 rows share slot 3 yet map to 4 distinct routes (0, 1, 2, 3). Passing piece-offset
     * tok_route = seq_route + 256 + r0 must keep piece 1 from clobbering piece 0's per-token
     * routes so a subsequent layer's hc_cast_add reads each row's exact route. */
    const RadKernelInfo* kr = libref_kernel("hc_cast_route");
    const RadKernelInfo* ka = libref_kernel("hc_cast_add");
    if (!kr || !kr->launch || !ka || !ka->launch)
        ARTIFACT_MISSING("libref.so with hc_cast_route and hc_cast_add kernels");

    const int64_t n = 8, hc = 2, R = 4, E = 4, S = 256 + 16;
    std::vector<float> rtbl((size_t)((1 + R) * n + 2 * R), 0.0f);
    for (int64_t c = 0; c < R; ++c) rtbl[(size_t)((1 + c) * n + c)] = 1.0f;

    std::vector<float> dir((size_t)(E * n), 0.0f);
    dir[(size_t)(0 * n + 7)] =  1.0f;
    dir[(size_t)(1 * n + 7)] =  2.0f;
    dir[(size_t)(2 * n + 7)] = -3.0f;
    dir[(size_t)(3 * n + 7)] =  4.0f;

    std::vector<int32_t> rmap((size_t)(R * 3), -1);
    for (int64_t c = 0; c < R; ++c) rmap[(size_t)(c * 3 + 2)] = (int32_t)c;  /* OUTPUT -> expert c */

    std::vector<float> h((size_t)(4 * hc * n), 0.0f);
    for (int64_t row_i = 0; row_i < 4; ++row_i)
        for (int64_t s = 0; s < hc; ++s)
            h[(size_t)((row_i * hc + s) * n + row_i)] = 3.0f;  /* row i -> route i */

    std::vector<int32_t> on(4, (3 << 8) | 0x10 | 4);
    std::vector<int32_t> sr((size_t)S, -1);

    auto mk = [](void* p, uint32_t dt, int64_t a, int64_t b = 0) {
        RadTensor t{};
        t.data = p; t.dtype = dt;
        if (b > 0) { t.rank = 2; t.shape[0] = a; t.shape[1] = b; t.stride[0] = b; t.stride[1] = 1; }
        else       { t.rank = 1; t.shape[0] = a; t.stride[0] = 1; }
        return t;
    };

    /* Router layer: piece 0 (r0=0, rows=2) then piece 1 (r0=2, rows=2). */
    for (int64_t p = 0; p < 2; ++p) {
        const int64_t r0 = p * 2, rows = 2;
        const RadParam psr[] = {
            RAD_INT("M", rows), RAD_INT("n", n), RAD_INT("hc", hc),
            RAD_INT("n_routes", R), RAD_INT("max_slots", S),
            RAD_F64("min_margin", 0.0), RAD_F64("soft_margin", 0.0), RAD_STR("dtype", "f32"),
        };
        RadTensor tsr[5] = {
            mk(h.data() + r0 * hc * n, RAD_F32, rows, hc * n),
            mk(rtbl.data(), RAD_F32, (int64_t)rtbl.size()),
            mk(on.data() + r0, RAD_I32, rows),
            mk(sr.data(), RAD_I32, S),
            mk(sr.data() + 256 + r0, RAD_I32, S - 256 - r0),
        };
        RadArgs ar{ tsr, 5, psr, 8, nullptr, 0 };
        CHECK_OK(kr->launch(&ar, nullptr));
    }

    /* All 4 per-token route entries must be preserved without overwrite! */
    CHECK_EQ(sr[256 + 0], 0);
    CHECK_EQ(sr[256 + 1], 1);
    CHECK_EQ(sr[256 + 2], 2);
    CHECK_EQ(sr[256 + 3], 3);

    /* Subsequent steered layer (e.g. L25): piece 0 then piece 1 reads each row's exact route. */
    std::vector<float> h2((size_t)(4 * hc * n), 0.0f);
    for (int64_t p = 0; p < 2; ++p) {
        const int64_t r0 = p * 2, rows = 2;
        const RadParam psa[] = {
            RAD_INT("M", rows), RAD_INT("n", n), RAD_INT("hc", hc),
            RAD_INT("n_routes", R), RAD_INT("n_experts", E),
            RAD_INT("max_slots", S), RAD_INT("post_router", 1), RAD_STR("dtype", "f32"),
        };
        RadTensor tsa[6] = {
            mk(h2.data() + r0 * hc * n, RAD_F32, rows, hc * n),
            mk(dir.data(), RAD_F32, E * n),
            mk(rmap.data(), RAD_I32, R * 3),
            mk(sr.data(), RAD_I32, S),
            mk(on.data() + r0, RAD_I32, rows),
            mk(sr.data() + 256 + r0, RAD_I32, S - 256 - r0),
        };
        RadArgs aa{ tsa, 6, psa, 8, nullptr, 0 };
        CHECK_OK(ka->launch(&aa, nullptr));
    }
    const float expect[4] = { 1.0f, 2.0f, -3.0f, 4.0f };
    for (int64_t row_i = 0; row_i < 4; ++row_i)
        for (int64_t s = 0; s < hc; ++s)
            CHECK_NEAR(h2[(size_t)((row_i * hc + s) * n + 7)], expect[row_i], 1e-5);

    /* Overflow piece guard: 0-length non-null tok_route (simulating 256 + r0 >= max_slots) must
     * NOT fall back to seq_route[256 + r] and clobber piece 0! */
    {
        RadTensor empty_tok{};
        empty_tok.data = sr.data();
        empty_tok.dtype = RAD_I32;
        empty_tok.rank = 0;
        empty_tok.shape[0] = 0;
        const RadParam psr[] = {
            RAD_INT("M", 2), RAD_INT("n", n), RAD_INT("hc", hc),
            RAD_INT("n_routes", R), RAD_INT("max_slots", S),
            RAD_F64("min_margin", 0.0), RAD_F64("soft_margin", 0.0), RAD_STR("dtype", "f32"),
        };
        RadTensor tsr[5] = {
            mk(h.data() + 2 * hc * n, RAD_F32, 2, hc * n),
            mk(rtbl.data(), RAD_F32, (int64_t)rtbl.size()),
            mk(on.data() + 2, RAD_I32, 2),
            mk(sr.data(), RAD_I32, S),
            empty_tok,
        };
        RadArgs ar{ tsr, 5, psr, 8, nullptr, 0 };
        CHECK_OK(kr->launch(&ar, nullptr));
        /* Piece 0 entries remain untouched! */
        CHECK_EQ(sr[256 + 0], 0);
        CHECK_EQ(sr[256 + 1], 1);
    }
}

TEST(per_stream_hc4_and_hc8_project_and_cast_add) {
    /* Verify native per-stream [hc * n] steering AND backward-compatible [n] broadcast steering
     * for BOTH standalone hc_project (add + project + multi-slot offsets) AND CAST hc_cast_add
     * (including top-2 blending) at hc=4 and hc=8! */
    const RadKernelInfo* kp = libref_kernel("hc_project");
    const RadKernelInfo* ka = libref_kernel("hc_cast_add");
    if (!kp || !kp->launch || !ka || !ka->launch)
        ARTIFACT_MISSING("libref.so with hc_project and hc_cast_add kernels");

    auto mk = [](void* p, uint32_t dt, int64_t a, int64_t b = 0) {
        RadTensor t{};
        t.data = p; t.dtype = dt;
        if (b > 0) { t.rank = 2; t.shape[0] = a; t.shape[1] = b; t.stride[0] = b; t.stride[1] = 1; }
        else       { t.rank = 1; t.shape[0] = a; t.stride[0] = 1; }
        return t;
    };

    for (const int64_t hc : { (int64_t) 4, (int64_t) 8 }) {
        const int64_t n = 8, rows = 2;

        /* 1. hc_project per-stream additive (sw < 0) across 2 slots (block = 2 * hc * n):
         *    row 0 uses slot 0; row 1 uses slot 1; stream 2 has zero direction (untouched!). */
        {
            const int64_t L = 2, block = L * hc * n;
            std::vector<float> tbl((size_t) (2 * block), 0.0f);
            for (int64_t s = 0; s < hc; ++s) {
                if (s == 2) continue;  /* stream 2 untouched */
                tbl[(size_t) (0 * block + 1 * hc * n + s * n + 0)] =  (float)(s + 1);
                tbl[(size_t) (1 * block + 1 * hc * n + s * n + 0)] = -(float)(10 + s);
            }
            std::vector<float> h((size_t) (rows * hc * n), 1.0f);
            std::vector<int32_t> on = { -1, -(int32_t)(1 + block) };
            const RadParam ps[] = {
                RAD_RANGE("M", 1, rows), RAD_INT("n", n), RAD_INT("hc", hc),
                RAD_F64("scale", 2.0), RAD_STR("dtype", "f32"),
            };
            RadTensor ts[3] = {
                mk(h.data(), RAD_F32, rows, hc * n),
                mk(tbl.data() + 1 * hc * n, RAD_F32, hc * n),
                mk(on.data(), RAD_I32, rows),
            };
            RadArgs a{ ts, 3, ps, 5, nullptr, 0 };
            CHECK_OK(kp->launch(&a, nullptr));
            for (int64_t s = 0; s < hc; ++s) {
                const float exp0 = (s == 2) ? 1.0f : (1.0f + 2.0f * (float)(s + 1));
                const float exp1 = (s == 2) ? 1.0f : (1.0f - 2.0f * (float)(10 + s));
                CHECK_NEAR(h[(size_t) ((0 * hc + s) * n + 0)], exp0, 1e-5);
                CHECK_NEAR(h[(size_t) ((1 * hc + s) * n + 0)], exp1, 1e-5);
                CHECK_NEAR(h[(size_t) ((0 * hc + s) * n + 1)], 1.0f, 1e-5);
            }
        }

        /* 2. hc_project per-stream projection (sw > 0): stream s projects out axis (s % n),
         *    stream 2 is zero so stream 2 keeps all channels intact! */
        {
            std::vector<float> v((size_t) (hc * n), 0.0f);
            for (int64_t s = 0; s < hc; ++s) {
                if (s == 2) continue;
                v[(size_t) (s * n + (s % n))] = 1.0f;
            }
            std::vector<float> h((size_t) (1 * hc * n), 3.0f);
            std::vector<int32_t> on = { 1 };
            const RadParam ps[] = {
                RAD_RANGE("M", 1, 1), RAD_INT("n", n), RAD_INT("hc", hc),
                RAD_F64("scale", 1.0), RAD_STR("dtype", "f32"),
            };
            RadTensor ts[3] = {
                mk(h.data(), RAD_F32, 1, hc * n),
                mk(v.data(), RAD_F32, hc * n),
                mk(on.data(), RAD_I32, 1),
            };
            RadArgs a{ ts, 3, ps, 5, nullptr, 0 };
            CHECK_OK(kp->launch(&a, nullptr));
            for (int64_t s = 0; s < hc; ++s) {
                for (int64_t j = 0; j < n; ++j) {
                    const float want = (s != 2 && j == (s % n)) ? 0.0f : 3.0f;
                    CHECK_NEAR(h[(size_t) (s * n + j)], want, 1e-5);
                }
            }
        }

        /* 3. hc_project broadcast backward-compat ([n]): every stream gets the identical delta. */
        {
            std::vector<float> v((size_t) n, 0.0f);
            v[0] = 5.0f;
            std::vector<float> h((size_t) (1 * hc * n), 1.0f);
            std::vector<int32_t> on = { -1 };
            const RadParam ps[] = {
                RAD_RANGE("M", 1, 1), RAD_INT("n", n), RAD_INT("hc", hc),
                RAD_F64("scale", 1.0), RAD_STR("dtype", "f32"),
            };
            RadTensor ts[3] = {
                mk(h.data(), RAD_F32, 1, hc * n),
                mk(v.data(), RAD_F32, n),
                mk(on.data(), RAD_I32, 1),
            };
            RadArgs a{ ts, 3, ps, 5, nullptr, 0 };
            CHECK_OK(kp->launch(&a, nullptr));
            for (int64_t s = 0; s < hc; ++s)
                CHECK_NEAR(h[(size_t) (s * n + 0)], 6.0f, 1e-5);
        }

        /* 4. hc_cast_add per-stream [E * hc * n] (with top-2 blend) vs broadcast [E * n]. */
        {
            const int64_t R = 2, E = 2, S = 16;
            std::vector<int32_t> rmap = { 0, 0, 0,  1, 1, 1 };
            /* Route 0 (w1 = 1.0, cq = 0) + Route 1 (w2 = 0.5, w2_q6 = 32) on slot 1. */
            std::vector<int32_t> sr((size_t) S, -1);
            sr[1] = (32 << 17) | (0 << 8) | (1 << 4) | 0;
            std::vector<int32_t> on = { (1 << 8) | 4 };

            /* Per-stream: expert 0 adds +(s+1) on ch 0 (stream 2 zero); expert 1 adds +10 on ch 1 (stream 2 zero). */
            std::vector<float> dir_ps((size_t) (E * hc * n), 0.0f);
            for (int64_t s = 0; s < hc; ++s) {
                if (s == 2) continue;
                dir_ps[(size_t) ((0 * hc + s) * n + 0)] = (float)(s + 1);
                dir_ps[(size_t) ((1 * hc + s) * n + 1)] = 10.0f;
            }
            std::vector<float> h_ps((size_t) (1 * hc * n), 0.0f);
            const RadParam psa[] = {
                RAD_INT("M", 1), RAD_INT("n", n), RAD_INT("hc", hc),
                RAD_INT("n_routes", R), RAD_INT("n_experts", E),
                RAD_INT("max_slots", S), RAD_INT("post_router", 1), RAD_STR("dtype", "f32"),
            };
            RadTensor tsa[5] = {
                mk(h_ps.data(), RAD_F32, 1, hc * n),
                mk(dir_ps.data(), RAD_F32, E * hc * n),
                mk(rmap.data(), RAD_I32, R * 3),
                mk(sr.data(), RAD_I32, S),
                mk(on.data(), RAD_I32, 1),
            };
            RadArgs aa{ tsa, 5, psa, 8, nullptr, 0 };
            CHECK_OK(ka->launch(&aa, nullptr));
            for (int64_t s = 0; s < hc; ++s) {
                CHECK_NEAR(h_ps[(size_t) (s * n + 0)], (s == 2) ? 0.0f : (float)(s + 1), 1e-5);
                CHECK_NEAR(h_ps[(size_t) (s * n + 1)], (s == 2) ? 0.0f : 5.0f, 1e-5);
            }

            /* Broadcast [E * n]: every stream (including stream 2) receives identical delta. */
            std::vector<float> dir_bc((size_t) (E * n), 0.0f);
            dir_bc[(size_t) (0 * n + 0)] = 3.0f;
            dir_bc[(size_t) (1 * n + 1)] = 8.0f;
            std::vector<float> h_bc((size_t) (1 * hc * n), 0.0f);
            RadTensor tsb[5] = {
                mk(h_bc.data(), RAD_F32, 1, hc * n),
                mk(dir_bc.data(), RAD_F32, E * n),
                mk(rmap.data(), RAD_I32, R * 3),
                mk(sr.data(), RAD_I32, S),
                mk(on.data(), RAD_I32, 1),
            };
            RadArgs ab{ tsb, 5, psa, 8, nullptr, 0 };
            CHECK_OK(ka->launch(&ab, nullptr));
            for (int64_t s = 0; s < hc; ++s) {
                CHECK_NEAR(h_bc[(size_t) (s * n + 0)], 3.0f, 1e-5);
                CHECK_NEAR(h_bc[(size_t) (s * n + 1)], 4.0f, 1e-5);
            }
        }
    }
}

TEST(cast_v3_per_stream_norm_preserving_and_clamped_parity) {
    /* Verify CAST v3+ per-stream steering geometry across BOTH libref and libavx (hc=1 and hc=4):
     *   - norm_preserving (mode 1): ||h'_s||_2 == ||h_s||_2 to < 1e-5 on every stream s
     *   - clamped_norm_preserving (mode 2): delta == 0 identically (bit-exact h' == h) when
     *     <h_s, v_hat_s> >= t*, and exact spherical step with norm preserved otherwise
     *   - per-expert heterogeneous table (mode 3) packed in rmap tail! */
    const RadKernelInfo* ka_ref = libref_kernel("hc_cast_add");
    const RadKernelInfo* ka_avx = host_kernel("libavx.so", "hc_cast_add");
    if (!ka_ref || !ka_ref->launch)
        ARTIFACT_MISSING("libref.so with hc_cast_add kernel");

    auto mk = [](void* p, uint32_t dt, int64_t a, int64_t b = 0) {
        RadTensor t{};
        t.data = p; t.dtype = dt;
        if (b > 0) { t.rank = 2; t.shape[0] = a; t.shape[1] = b; t.stride[0] = b; t.stride[1] = 1; }
        else       { t.rank = 1; t.shape[0] = a; t.stride[0] = 1; }
        return t;
    };
    auto vec_norm = [](const float* p, int64_t n) {
        double ss = 0.0;
        for (int64_t j = 0; j < n; ++j) ss += (double)p[j] * (double)p[j];
        return std::sqrt(ss);
    };
    auto f32_bits = [](float f) {
        int32_t b = 0; std::memcpy(&b, &f, sizeof(b)); return b;
    };

    for (const int64_t hc : { (int64_t)1, (int64_t)4 }) {
        const int64_t n = 16, R = 3, E = 3, S = 8;
        std::vector<int32_t> rmap = { 0, 0, 0,  1, 1, 1,  2, 2, 2 };
        std::vector<int32_t> sr((size_t)S, -1);
        sr[0] = 0; sr[1] = 1; sr[2] = 2;
        std::vector<int32_t> on = { (1 << 8) | 4 };

        /* Per-stream directions [E, hc, n] (at hc=1 this is [E, n]). */
        std::vector<float> dir((size_t)(E * hc * n), 0.0f);
        for (int64_t e = 0; e < E; ++e) {
            for (int64_t s = 0; s < hc; ++s) {
                /* Distinct axis & magnitude per stream to test genuine per-stream math. */
                dir[(size_t)((e * hc + s) * n + (s % n))]       = 0.6f * (float)(s + 1);
                dir[(size_t)((e * hc + s) * n + ((s + 1) % n))] = 0.8f * (float)(s + 1);
            }
        }

        /* Distinct stream norms (mirroring QFN's 6.75x per-stream norm spread). */
        std::vector<float> h0((size_t)(hc * n), 0.0f);
        for (int64_t s = 0; s < hc; ++s) {
            const float scale = 0.25f + 0.5f * (float)s;
            for (int64_t j = 0; j < n; ++j)
                h0[(size_t)(s * n + j)] = scale * std::sin((float)(s * 7 + j + 1) * 0.43f);
        }

        /* 1. norm_preserving (inject_mode=1): check exact spherical step + norm preservation + ref/avx parity. */
        {
            std::vector<float> h_ref = h0, h_avx = h0;
            const RadParam ps[] = {
                RAD_INT("M", 1), RAD_INT("n", n), RAD_INT("hc", hc),
                RAD_INT("n_routes", R), RAD_INT("n_experts", E),
                RAD_INT("max_slots", S), RAD_INT("post_router", 1),
                RAD_INT("inject_mode", 1), RAD_STR("dtype", "f32"),
            };
            RadTensor tr[5] = {
                mk(h_ref.data(), RAD_F32, 1, hc * n), mk(dir.data(), RAD_F32, E * hc * n),
                mk(rmap.data(), RAD_I32, R * 3), mk(sr.data(), RAD_I32, S), mk(on.data(), RAD_I32, 1),
            };
            RadArgs ar{ tr, 5, ps, 9, nullptr, 0 };
            CHECK_OK(ka_ref->launch(&ar, nullptr));
            for (int64_t s = 0; s < hc; ++s) {
                const double n_before = vec_norm(h0.data() + s * n, n);
                const double n_after  = vec_norm(h_ref.data() + s * n, n);
                CHECK_NEAR(n_after, n_before, 1e-5);
                /* Exact reference formula: ||h|| * (h + v) / ||h + v|| */
                std::vector<double> sum((size_t)n, 0.0);
                double s_sq = 0.0;
                for (int64_t j = 0; j < n; ++j) {
                    sum[(size_t)j] = (double)h0[(size_t)(s * n + j)] +
                                     (double)dir[(size_t)((1 * hc + s) * n + j)];
                    s_sq += sum[(size_t)j] * sum[(size_t)j];
                }
                const double ren = n_before / std::sqrt(s_sq);
                for (int64_t j = 0; j < n; ++j)
                    CHECK_NEAR(h_ref[(size_t)(s * n + j)], (float)(sum[(size_t)j] * ren), 1e-5);
            }
            if (ka_avx && ka_avx->launch) {
                RadTensor ta[5] = {
                    mk(h_avx.data(), RAD_F32, 1, hc * n), mk(dir.data(), RAD_F32, E * hc * n),
                    mk(rmap.data(), RAD_I32, R * 3), mk(sr.data(), RAD_I32, S), mk(on.data(), RAD_I32, 1),
                };
                RadArgs aa{ ta, 5, ps, 9, nullptr, 0 };
                CHECK_OK(ka_avx->launch(&aa, nullptr));
                for (size_t i = 0; i < h_ref.size(); ++i)
                    CHECK_NEAR(h_avx[i], h_ref[i], 1e-5);
            }
        }

        /* 2. clamped_norm_preserving (inject_mode=2):
         *    - Set t* BELOW <h_s, v_hat_s> on stream 0 => delta == 0 identically (bit-exact h' == h)!
         *    - Set t* ABOVE <h_s, v_hat_s> => exact spherical step with ||h'_s|| == ||h_s||! */
        {
            /* Compute stream 0's current projection onto v_hat. */
            const float* vs0 = dir.data() + (1 * hc + 0) * n;
            const double vn0 = vec_norm(vs0, n);
            double proj0 = 0.0;
            for (int64_t j = 0; j < n; ++j) proj0 += (double)h0[(size_t)j] * (double)vs0[j] / vn0;

            /* Case 2a: t* = proj0 - 0.1 (< proj0) => stream 0 MUST be bit-for-bit untouched! */
            std::vector<float> h_clamped_id = h0;
            const RadParam ps_id[] = {
                RAD_INT("M", 1), RAD_INT("n", n), RAD_INT("hc", hc),
                RAD_INT("n_routes", R), RAD_INT("n_experts", E),
                RAD_INT("max_slots", S), RAD_INT("post_router", 1),
                RAD_INT("inject_mode", 2), RAD_F64("target_proj", proj0 - 0.1),
                RAD_STR("dtype", "f32"),
            };
            RadTensor tid[5] = {
                mk(h_clamped_id.data(), RAD_F32, 1, hc * n), mk(dir.data(), RAD_F32, E * hc * n),
                mk(rmap.data(), RAD_I32, R * 3), mk(sr.data(), RAD_I32, S), mk(on.data(), RAD_I32, 1),
            };
            RadArgs aid{ tid, 5, ps_id, 10, nullptr, 0 };
            CHECK_OK(ka_ref->launch(&aid, nullptr));
            CHECK_EQ(std::memcmp(h_clamped_id.data(), h0.data(), (size_t)n * sizeof(float)), 0);

            /* Case 2b: t* = proj0 + 0.35 (partial clamp: 0 < delta < ||v||) => exact spherical step & ref/avx parity. */
            const double t_star = proj0 + 0.35;
            std::vector<float> h_ref = h0, h_avx = h0;
            const RadParam ps_cl[] = {
                RAD_INT("M", 1), RAD_INT("n", n), RAD_INT("hc", hc),
                RAD_INT("n_routes", R), RAD_INT("n_experts", E),
                RAD_INT("max_slots", S), RAD_INT("post_router", 1),
                RAD_INT("inject_mode", 2), RAD_F64("target_proj", t_star),
                RAD_STR("dtype", "f32"),
            };
            RadTensor tr[5] = {
                mk(h_ref.data(), RAD_F32, 1, hc * n), mk(dir.data(), RAD_F32, E * hc * n),
                mk(rmap.data(), RAD_I32, R * 3), mk(sr.data(), RAD_I32, S), mk(on.data(), RAD_I32, 1),
            };
            RadArgs ar{ tr, 5, ps_cl, 10, nullptr, 0 };
            CHECK_OK(ka_ref->launch(&ar, nullptr));
            for (int64_t s = 0; s < hc; ++s) {
                const double nb = vec_norm(h0.data() + s * n, n);
                const double na = vec_norm(h_ref.data() + s * n, n);
                CHECK_NEAR(na, nb, 1e-5);
                const float* vs = dir.data() + (1 * hc + s) * n;
                const double vn = vec_norm(vs, n);
                double pr = 0.0;
                for (int64_t j = 0; j < n; ++j) pr += (double)h0[(size_t)(s * n + j)] * (double)vs[j] / vn;
                double delta = std::clamp(t_star - pr, 0.0, vn);
                if (delta == 0.0) {
                    CHECK_EQ(std::memcmp(h_ref.data() + s * n, h0.data() + s * n, (size_t)n * sizeof(float)), 0);
                } else {
                    std::vector<double> tmp((size_t)n, 0.0);
                    double sq = 0.0;
                    for (int64_t j = 0; j < n; ++j) {
                        tmp[(size_t)j] = (double)h0[(size_t)(s * n + j)] + (delta / vn) * (double)vs[j];
                        sq += tmp[(size_t)j] * tmp[(size_t)j];
                    }
                    const double ren = nb / std::sqrt(sq);
                    for (int64_t j = 0; j < n; ++j)
                        CHECK_NEAR(h_ref[(size_t)(s * n + j)], (float)(tmp[(size_t)j] * ren), 1e-5);
                }
            }
            if (ka_avx && ka_avx->launch) {
                RadTensor ta[5] = {
                    mk(h_avx.data(), RAD_F32, 1, hc * n), mk(dir.data(), RAD_F32, E * hc * n),
                    mk(rmap.data(), RAD_I32, R * 3), mk(sr.data(), RAD_I32, S), mk(on.data(), RAD_I32, 1),
                };
                RadArgs aa{ ta, 5, ps_cl, 10, nullptr, 0 };
                CHECK_OK(ka_avx->launch(&aa, nullptr));
                for (size_t i = 0; i < h_ref.size(); ++i)
                    CHECK_NEAR(h_avx[i], h_ref[i], 1e-5);
            }
        }

        /* 3. Per-expert heterogeneous inject_mode=3 table in rmap tail:
         *    row 0 -> expert 0 (additive), row 1 -> expert 1 (norm_preserving), row 2 -> expert 2 (clamped with t* = -10 => identity!). */
        {
            std::vector<int32_t> rmap_ext = rmap;
            rmap_ext.push_back(0); /* expert 0: additive */
            rmap_ext.push_back(1); /* expert 1: norm_preserving */
            rmap_ext.push_back(2); /* expert 2: clamped_norm_preserving */
            /* Layer 0 target_proj [E, hc]: set expert 2 to -10.0 on all streams => guaranteed identity! */
            for (int64_t e = 0; e < E; ++e)
                for (int64_t s = 0; s < hc; ++s)
                    rmap_ext.push_back(f32_bits(e == 2 ? -10.0f : 0.0f));

            std::vector<float> h_batch((size_t)(3 * hc * n), 0.0f);
            for (int r = 0; r < 3; ++r)
                std::memcpy(h_batch.data() + (size_t)(r * hc * n), h0.data(), (size_t)(hc * n) * sizeof(float));
            std::vector<int32_t> on3 = { (0 << 8) | 4, (1 << 8) | 4, (2 << 8) | 4 };
            const RadParam ps3[] = {
                RAD_INT("M", 3), RAD_INT("n", n), RAD_INT("hc", hc),
                RAD_INT("n_routes", R), RAD_INT("n_experts", E),
                RAD_INT("max_slots", S), RAD_INT("post_router", 1),
                RAD_INT("inject_mode", 3), RAD_INT("layer_idx", 0), RAD_STR("dtype", "f32"),
            };
            std::vector<float> h_ref = h_batch, h_avx = h_batch;
            RadTensor tr[5] = {
                mk(h_ref.data(), RAD_F32, 3, hc * n), mk(dir.data(), RAD_F32, E * hc * n),
                mk(rmap_ext.data(), RAD_I32, (int64_t)rmap_ext.size()), mk(sr.data(), RAD_I32, S),
                mk(on3.data(), RAD_I32, 3),
            };
            RadArgs ar{ tr, 5, ps3, 10, nullptr, 0 };
            CHECK_OK(ka_ref->launch(&ar, nullptr));
            /* Row 0 (additive): norm increases strictly. */
            CHECK(std::fabs(vec_norm(h_ref.data(), n) - vec_norm(h0.data(), n)) > 0.05);
            /* Row 1 (norm_preserving): norm preserved to < 1e-5 on every stream. */
            for (int64_t s = 0; s < hc; ++s)
                CHECK_NEAR(vec_norm(h_ref.data() + (1 * hc + s) * n, n), vec_norm(h0.data() + s * n, n), 1e-5);
            /* Row 2 (clamped with t* = -10.0): bit-exact identity! */
            CHECK_EQ(std::memcmp(h_ref.data() + (size_t)(2 * hc * n), h0.data(), (size_t)(hc * n) * sizeof(float)), 0);
            if (ka_avx && ka_avx->launch) {
                RadTensor ta[5] = {
                    mk(h_avx.data(), RAD_F32, 3, hc * n), mk(dir.data(), RAD_F32, E * hc * n),
                    mk(rmap_ext.data(), RAD_I32, (int64_t)rmap_ext.size()), mk(sr.data(), RAD_I32, S),
                    mk(on3.data(), RAD_I32, 3),
                };
                RadArgs aa{ ta, 5, ps3, 10, nullptr, 0 };
                CHECK_OK(ka_avx->launch(&aa, nullptr));
                for (size_t i = 0; i < h_ref.size(); ++i)
                    CHECK_NEAR(h_avx[i], h_ref[i], 1e-5);
            }
        }
    }
}

TEST(cast_v3_ood_subspace_router_abstention) {
    /* Verify Rank-R subspace OOD router abstention across libref and libavx:
     *   - Row 0 lies in the 2D subspace spanned by {e_0, e_1} -> d_ood ~= 0 <= tau_ood -> routes to 0.
     *   - Row 1 has small orthogonal noise -> d_ood ~= 0.20 <= 0.35 -> routes to 1.
     *   - Row 2 lies mostly along orthogonal axis e_5 -> d_ood ~= 0.90 > 0.35 -> ABSTAINS (-1)! */
    const RadKernelInfo* kr_ref = libref_kernel("hc_cast_route");
    const RadKernelInfo* kr_avx = host_kernel("libavx.so", "hc_cast_route");
    if (!kr_ref || !kr_ref->launch)
        ARTIFACT_MISSING("libref.so with hc_cast_route kernel");

    auto mk = [](void* p, uint32_t dt, int64_t a, int64_t b = 0) {
        RadTensor t{};
        t.data = p; t.dtype = dt;
        if (b > 0) { t.rank = 2; t.shape[0] = a; t.shape[1] = b; t.stride[0] = b; t.stride[1] = 1; }
        else       { t.rank = 1; t.shape[0] = a; t.stride[0] = 1; }
        return t;
    };

    const int64_t M = 3, n = 8, hc = 4, R = 2, S = 16, ood_rank = 4;
    const float tau_ood = 0.35f;
    /* rtbl: [mu(n), W(R*n), bias(R), compat(R), tau_ood(1), U_ood(ood_rank*n)] */
    std::vector<float> rtbl((size_t)((1 + R) * n + 2 * R + 1 + ood_rank * n), 0.0f);
    rtbl[(size_t)(1 * n + 0)] = 1.0f;  /* route 0 along axis 0 */
    rtbl[(size_t)(2 * n + 1)] = 1.0f;  /* route 1 along axis 1 */
    const size_t ood_off = (size_t)((1 + R) * n + 2 * R);
    rtbl[ood_off] = tau_ood;
    /* Orthonormal basis rows 0..1 = {e_0, e_1}; rows 2..3 zero-padded. */
    rtbl[ood_off + 1 + 0 * n + 0] = 1.0f;
    rtbl[ood_off + 1 + 1 * n + 1] = 1.0f;

    std::vector<float> h((size_t)(M * hc * n), 0.0f);
    for (int64_t s = 0; s < hc; ++s) {
        /* Row 0: pure e_0 -> d_ood = 0.0 */
        h[(size_t)((0 * hc + s) * n + 0)] = 2.0f;
        /* Row 1: cos(theta)*e_1 + sin(theta)*e_4 with sin(theta) = 0.2 -> d_ood = 0.2 <= 0.35 */
        h[(size_t)((1 * hc + s) * n + 1)] = std::sqrt(1.0f - 0.04f);
        h[(size_t)((1 * hc + s) * n + 4)] = 0.2f;
        /* Row 2: 0.436*e_0 + 0.9*e_5 -> strong route-0 projection, BUT d_ood = 0.9 > 0.35 -> ABSTAIN! */
        h[(size_t)((2 * hc + s) * n + 0)] = std::sqrt(1.0f - 0.81f);
        h[(size_t)((2 * hc + s) * n + 5)] = 0.9f;
    }
    std::vector<int32_t> on = { (1 << 8) | 1, (2 << 8) | 1, (3 << 8) | 1 };

    const RadParam ps[] = {
        RAD_INT("M", M), RAD_INT("n", n), RAD_INT("hc", hc),
        RAD_INT("n_routes", R), RAD_INT("max_slots", S),
        RAD_F64("min_margin", 0.05), RAD_F64("soft_margin", 0.0),
        RAD_F64("top2_min_score", 0.0), RAD_INT("ood_rank", ood_rank),
        RAD_STR("dtype", "f32"),
    };

    auto run_and_check = [&](const RadKernelInfo* kr) {
        std::vector<int32_t> sr((size_t)S, -1);
        std::vector<float> ood_d((size_t)S, -1.0f);
        RadTensor ts[6] = {
            mk(h.data(), RAD_F32, M, hc * n),
            mk(rtbl.data(), RAD_F32, (int64_t)rtbl.size()),
            mk(on.data(), RAD_I32, M),
            mk(sr.data(), RAD_I32, S),
            RadTensor{},  /* optional tok_route omitted */
            mk(ood_d.data(), RAD_F32, S),
        };
        RadArgs a{ ts, 6, ps, 10, nullptr, 0 };
        CHECK_OK(kr->launch(&a, nullptr));
        CHECK_EQ(sr[1], 0);
        CHECK_EQ(sr[2], 1);
        CHECK_EQ(sr[3], -1);  /* OOD abstained cleanly! */
        CHECK_NEAR(ood_d[1], 0.0f, 1e-4);
        CHECK_NEAR(ood_d[2], 0.2f, 1e-4);
        CHECK_NEAR(ood_d[3], 0.9f, 1e-4);
    };
    run_and_check(kr_ref);
    if (kr_avx && kr_avx->launch) run_and_check(kr_avx);

    /* Without OOD (ood_rank=0), row 2 routes normally to route 0 (100% backward-compatible v2). */
    {
        std::vector<int32_t> sr((size_t)S, -1);
        const RadParam ps_v2[] = {
            RAD_INT("M", M), RAD_INT("n", n), RAD_INT("hc", hc),
            RAD_INT("n_routes", R), RAD_INT("max_slots", S),
            RAD_F64("min_margin", 0.05), RAD_STR("dtype", "f32"),
        };
        RadTensor ts[4] = {
            mk(h.data(), RAD_F32, M, hc * n),
            mk(rtbl.data(), RAD_F32, (int64_t)((1 + R) * n + 2 * R)),
            mk(on.data(), RAD_I32, M),
            mk(sr.data(), RAD_I32, S),
        };
        RadArgs a{ ts, 4, ps_v2, 7, nullptr, 0 };
        CHECK_OK(kr_ref->launch(&a, nullptr));
        CHECK_EQ(sr[3], 0);
    }
}

TEST(cast_v3_commit_only_leaky_pid_speculative_rollback_exact) {
    /* Verify Commit-Only Speculative-Rollback-Exact Leaky-PID Multi-Gate (K = 4):
     *   1. `hc_token_gate_eval` NEVER mutates committed `gate_state` (read-only invariant!).
     *   2. Exact (I_t, e_t, u_t) recurrence across libref and libavx.
     *   3. Bit-exact speculative rollback equivalence:
     *      - Explicit M=4 verify batch with 2 rejections (rows 0..1 accepted, rows 2..3 rejected)
     *        produces IDENTICAL u_t, committed (I, e_prev), and steered hidden states h' as M=1
     *        step-by-step on the accepted rows only!
     *      - 200-step randomized speculative stress trajectory (n_spec in 1..6, random rejections)
     *        asserts memcmp == 0 on committed state AND 0.0f max diff on every accepted row! */
    const RadKernelInfo* kg_ref = libref_kernel("hc_token_gate_eval");
    const RadKernelInfo* kg_avx = host_kernel("libavx.so", "hc_token_gate_eval");
    const RadKernelInfo* ka_ref = libref_kernel("hc_cast_add");
    if (!kg_ref || !kg_ref->launch || !ka_ref || !ka_ref->launch)
        ARTIFACT_MISSING("libref.so with hc_token_gate_eval and hc_cast_add kernels");

    auto mk = [](void* p, uint32_t dt, int64_t a, int64_t b = 0) {
        RadTensor t{};
        t.data = p; t.dtype = dt;
        if (b > 0) { t.rank = 2; t.shape[0] = a; t.shape[1] = b; t.stride[0] = b; t.stride[1] = 1; }
        else       { t.rank = 1; t.shape[0] = a; t.stride[0] = 1; }
        return t;
    };

    const int64_t n = 8, hc = 4, K = 4, S = 16, R = 1, E = 4;
    std::vector<rad::CastTokenGateConfig> gates((size_t)K);
    /* Gate 0: think phases (2,3) -> additive expert 0 */
    gates[0] = { 0.6f, 0.35f, 0.2f, 0.85f, 2.5f, 1.5f, 0.15f, 0.05f, (1u << 2) | (1u << 3), 0, 0, 0.0f };
    /* Gate 1: output + post_tool (phase 4 + bit 7 require post_tool 0x20) -> norm_preserving expert 1 */
    gates[1] = { 0.4f, 0.5f,  0.1f, 0.70f, 3.0f, 2.0f, 0.10f, 0.0f,  (1u << 4) | 0x80u,     1, 1, 0.0f };
    /* Gate 2: all active phases (2..6) -> clamped_norm_preserving expert 2 */
    gates[2] = { 0.5f, 0.2f,  0.3f, 0.90f, 2.0f, 1.8f, 0.05f, -0.1f, 0x7Cu,                 2, 2, 0.5f };
    /* Gate 3: think_late only (phase 3) -> additive expert 3 */
    gates[3] = { 0.8f, 0.1f,  0.0f, 0.50f, 1.0f, 1.0f, 0.25f, 0.1f,  (1u << 3),             3, 0, 0.0f };

    std::vector<float> mu((size_t)n, 0.0f);
    std::vector<float> gw((size_t)(K * n), 0.0f);
    for (int k = 0; k < K; ++k) {
        gw[(size_t)(k * n + k)]       = 0.8f;
        gw[(size_t)(k * n + (k + 4))] = 0.6f;
    }
    std::vector<float> gtbl;
    rad::cast_pack_gate_table(gates, 1, n, mu.data(), gw.data(), (int)K, &gtbl);

    /* Expert directions for end-to-end hc_cast_add verification. */
    std::vector<float> dir((size_t)(E * hc * n), 0.0f);
    for (int e = 0; e < E; ++e)
        for (int s = 0; s < hc; ++s)
            dir[(size_t)((e * hc + s) * n + e)] = 0.25f * (float)(s + 1);
    std::vector<int32_t> rmap = { -1, -1, -1 }; /* base route = stock, so steering comes purely from PID gates */
    std::vector<int32_t> sr((size_t)S, -1);

    /* Helper: generate deterministic hidden row for token step `t`. */
    auto make_row = [&](int seed) {
        std::vector<float> row((size_t)(hc * n), 0.0f);
        for (int64_t s = 0; s < hc; ++s)
            for (int64_t j = 0; j < n; ++j)
                row[(size_t)(s * n + j)] = std::sin((float)(seed * 13 + s * 5 + j + 1) * 0.37f);
        return row;
    };

    /* 1. Explicit M=4 verify batch with 2 rejections (rows 0..1 accepted, rows 2..3 rejected)
     *    on card=5 across BOTH libref and libavx, compared against M=1 accepted-only greedy! */
    const int card = 5;
    std::vector<float> st_spec((size_t)(S * K * 2), 0.0f);
    std::vector<float> st_step((size_t)(S * K * 2), 0.0f);
    std::vector<float> h4((size_t)(4 * hc * n), 0.0f);
    for (int j = 0; j < 4; ++j) {
        auto r = make_row(100 + j);
        std::memcpy(h4.data() + (size_t)(j * hc * n), r.data(), r.size() * sizeof(float));
    }
    std::vector<int32_t> on4 = {
        (card << 8) | 3,           /* row 0: think_late (accepted) */
        (card << 8) | 0x20 | 4,    /* row 1: output + post_tool (accepted) */
        (card << 8) | 3,           /* row 2: REJECTED draft */
        (card << 8) | 0x20 | 4,    /* row 3: REJECTED draft */
    };
    const std::vector<float> st_before = st_spec;
    std::vector<float> sc_ref((size_t)(4 * K), 0.0f), u_ref((size_t)(4 * K), 0.0f);
    const RadParam pg4[] = {
        RAD_INT("M", 4), RAD_INT("n", n), RAD_INT("hc", hc),
        RAD_INT("n_gates", K), RAD_INT("max_slots", S), RAD_STR("dtype", "f32"),
    };
    RadTensor tg4[6] = {
        mk(h4.data(), RAD_F32, 4, hc * n), mk(gtbl.data(), RAD_F32, (int64_t)gtbl.size()),
        mk(on4.data(), RAD_I32, 4), mk(st_spec.data(), RAD_F32, S * K * 2),
        mk(sc_ref.data(), RAD_F32, 4, K), mk(u_ref.data(), RAD_F32, 4, K),
    };
    RadArgs ag4{ tg4, 6, pg4, 6, nullptr, 0 };
    CHECK_OK(kg_ref->launch(&ag4, nullptr));
    /* Hard read-only invariant: gate_state MUST NOT have been mutated by hc_token_gate_eval! */
    CHECK_EQ(std::memcmp(st_spec.data(), st_before.data(), st_spec.size() * sizeof(float)), 0);

    /* Parity check with libavx! */
    if (kg_avx && kg_avx->launch) {
        std::vector<float> sc_avx((size_t)(4 * K), 0.0f), u_avx((size_t)(4 * K), 0.0f);
        RadTensor tg4_a[6] = {
            mk(h4.data(), RAD_F32, 4, hc * n), mk(gtbl.data(), RAD_F32, (int64_t)gtbl.size()),
            mk(on4.data(), RAD_I32, 4), mk(st_spec.data(), RAD_F32, S * K * 2),
            mk(sc_avx.data(), RAD_F32, 4, K), mk(u_avx.data(), RAD_F32, 4, K),
        };
        RadArgs ag4_a{ tg4_a, 6, pg4, 6, nullptr, 0 };
        CHECK_OK(kg_avx->launch(&ag4_a, nullptr));
        CHECK_EQ(std::memcmp(st_spec.data(), st_before.data(), st_spec.size() * sizeof(float)), 0);
        for (size_t i = 0; i < sc_ref.size(); ++i) {
            if (std::isnan(sc_ref[i])) CHECK(std::isnan(sc_avx[i]));
            else                       CHECK_NEAR(sc_avx[i], sc_ref[i], 1e-6);
            CHECK_NEAR(u_avx[i], u_ref[i], 1e-6);
        }
    }

    /* Commit ONLY the 2 accepted rows (rows 0..1; rows 2..3 rejected). */
    rad::cast_pid_commit_rows(gates, (int)K, card, (int)S, sc_ref.data(), 2, st_spec.data());

    /* Compare against M=1 accepted-only step-by-step execution on rows 0 and 1! */
    std::vector<float> h_spec_steered = h4;
    {
        const RadParam pa4[] = {
            RAD_INT("M", 4), RAD_INT("n", n), RAD_INT("hc", hc),
            RAD_INT("n_routes", R), RAD_INT("n_experts", E),
            RAD_INT("max_slots", S), RAD_INT("post_router", 1),
            RAD_INT("n_gates", K), RAD_STR("dtype", "f32"),
        };
        RadTensor ta4[8] = {
            mk(h_spec_steered.data(), RAD_F32, 4, hc * n), mk(dir.data(), RAD_F32, E * hc * n),
            mk(rmap.data(), RAD_I32, R * 3), mk(sr.data(), RAD_I32, S), mk(on4.data(), RAD_I32, 4),
            RadTensor{}, mk(u_ref.data(), RAD_F32, 4, K), mk(gtbl.data(), RAD_F32, 80),
        };
        RadArgs aa4{ ta4, 8, pa4, 9, nullptr, 0 };
        CHECK_OK(ka_ref->launch(&aa4, nullptr));
    }
    const RadParam pg1[] = {
        RAD_INT("M", 1), RAD_INT("n", n), RAD_INT("hc", hc),
        RAD_INT("n_gates", K), RAD_INT("max_slots", S), RAD_STR("dtype", "f32"),
    };
    const RadParam pa1[] = {
        RAD_INT("M", 1), RAD_INT("n", n), RAD_INT("hc", hc),
        RAD_INT("n_routes", R), RAD_INT("n_experts", E),
        RAD_INT("max_slots", S), RAD_INT("post_router", 1),
        RAD_INT("n_gates", K), RAD_STR("dtype", "f32"),
    };
    for (int j = 0; j < 2; ++j) {
        std::vector<float> h1(h4.begin() + (std::ptrdiff_t)(j * hc * n),
                              h4.begin() + (std::ptrdiff_t)((j + 1) * hc * n));
        int32_t on1 = on4[(size_t)j];
        std::vector<float> sc1((size_t)K, 0.0f), u1((size_t)K, 0.0f);
        RadTensor tg1[6] = {
            mk(h1.data(), RAD_F32, 1, hc * n), mk(gtbl.data(), RAD_F32, (int64_t)gtbl.size()),
            mk(&on1, RAD_I32, 1), mk(st_step.data(), RAD_F32, S * K * 2),
            mk(sc1.data(), RAD_F32, 1, K), mk(u1.data(), RAD_F32, 1, K),
        };
        RadArgs ag1{ tg1, 6, pg1, 6, nullptr, 0 };
        CHECK_OK(kg_ref->launch(&ag1, nullptr));
        /* Bit-exact u_t match on accepted row j! */
        for (int k = 0; k < K; ++k) CHECK_EQ(u1[(size_t)k], u_ref[(size_t)(j * K + k)]);
        /* Bit-exact steered hidden state h' match on accepted row j! */
        RadTensor ta1[8] = {
            mk(h1.data(), RAD_F32, 1, hc * n), mk(dir.data(), RAD_F32, E * hc * n),
            mk(rmap.data(), RAD_I32, R * 3), mk(sr.data(), RAD_I32, S), mk(&on1, RAD_I32, 1),
            RadTensor{}, mk(u1.data(), RAD_F32, 1, K), mk(gtbl.data(), RAD_F32, 80),
        };
        RadArgs aa1{ ta1, 8, pa1, 9, nullptr, 0 };
        CHECK_OK(ka_ref->launch(&aa1, nullptr));
        CHECK_EQ(std::memcmp(h1.data(), h_spec_steered.data() + (size_t)(j * hc * n),
                             h1.size() * sizeof(float)), 0);
        rad::cast_pid_commit_rows(gates, (int)K, card, (int)S, sc1.data(), 1, st_step.data());
    }
    /* Bit-exact committed PID state equivalence! */
    CHECK_EQ(std::memcmp(st_spec.data(), st_step.data(), st_spec.size() * sizeof(float)), 0);

    /* 2. 200-step randomized speculative rollback stress test (n_spec in 1..6, random rejections):
     *    speculative verify trajectory vs M=1 non-speculative on identical accepted stream! */
    uint32_t rng = 0xC0FFEE42u;
    auto next_u32 = [&]() { rng = rng * 1664525u + 1013904223u; return rng; };
    std::fill(st_spec.begin(), st_spec.end(), 0.0f);
    std::fill(st_step.begin(), st_step.end(), 0.0f);
    int tok_id = 0;
    for (int step = 0; step < 200; ++step) {
        const int n_spec = 1 + (int)(next_u32() % 6);
        const int M_step = 1 + n_spec;
        const int acc    = (int)(next_u32() % (uint32_t)M_step); /* 0..n_spec accepted drafts -> 1+acc committed */
        const int n_comm = 1 + acc;
        std::vector<float> hb((size_t)(M_step * hc * n), 0.0f);
        std::vector<int32_t> onb((size_t)M_step, 0);
        for (int j = 0; j < M_step; ++j) {
            auto r = make_row(j < n_comm ? (tok_id + j) : (900000 + step * 16 + j));
            std::memcpy(hb.data() + (size_t)(j * hc * n), r.data(), r.size() * sizeof(float));
            const int ph = 2 + (int)((tok_id + j) % 3); /* phases 2, 3, 4 */
            const int pt = (((tok_id + j) % 5) == 0) ? 0x20 : 0;
            onb[(size_t)j] = (card << 8) | pt | ph;
        }
        std::vector<float> scb((size_t)(M_step * K), 0.0f), ub((size_t)(M_step * K), 0.0f);
        const RadParam pgb[] = {
            RAD_INT("M", M_step), RAD_INT("n", n), RAD_INT("hc", hc),
            RAD_INT("n_gates", K), RAD_INT("max_slots", S), RAD_STR("dtype", "f32"),
        };
        const std::vector<float> snap = st_spec;
        RadTensor tgb[6] = {
            mk(hb.data(), RAD_F32, M_step, hc * n), mk(gtbl.data(), RAD_F32, (int64_t)gtbl.size()),
            mk(onb.data(), RAD_I32, M_step), mk(st_spec.data(), RAD_F32, S * K * 2),
            mk(scb.data(), RAD_F32, M_step, K), mk(ub.data(), RAD_F32, M_step, K),
        };
        RadArgs agb{ tgb, 6, pgb, 6, nullptr, 0 };
        CHECK_OK(kg_ref->launch(&agb, nullptr));
        CHECK_EQ(std::memcmp(st_spec.data(), snap.data(), snap.size() * sizeof(float)), 0);
        rad::cast_pid_commit_rows(gates, (int)K, card, (int)S, scb.data(), n_comm, st_spec.data());

        for (int j = 0; j < n_comm; ++j) {
            std::vector<float> sc1((size_t)K, 0.0f), u1((size_t)K, 0.0f);
            RadTensor tg1[6] = {
                mk(hb.data() + (size_t)(j * hc * n), RAD_F32, 1, hc * n),
                mk(gtbl.data(), RAD_F32, (int64_t)gtbl.size()),
                mk(&onb[(size_t)j], RAD_I32, 1), mk(st_step.data(), RAD_F32, S * K * 2),
                mk(sc1.data(), RAD_F32, 1, K), mk(u1.data(), RAD_F32, 1, K),
            };
            RadArgs ag1{ tg1, 6, pg1, 6, nullptr, 0 };
            CHECK_OK(kg_ref->launch(&ag1, nullptr));
            for (int k = 0; k < K; ++k) CHECK_EQ(u1[(size_t)k], ub[(size_t)(j * K + k)]);
            rad::cast_pid_commit_rows(gates, (int)K, card, (int)S, sc1.data(), 1, st_step.data());
        }
        CHECK_EQ(std::memcmp(st_spec.data(), st_step.data(), st_spec.size() * sizeof(float)), 0);
        tok_id += n_comm;
    }
}

TEST(conditional_projection_parity_and_exact_gating) {
    /* Verify conditional hc_project across BOTH hc=1 and hc=4, BOTH libref.so and libavx.so:
     *   - Early prefill (phase=1) and pre-condition layers stay bit-exact 0.0f diff vs unsteered.
     *   - Below-threshold sequence stays bit-exact 0.0f diff vs unsteered at condition_layer & decode.
     *   - Above-threshold sequence matches unconditional hc_project bit-for-bit at condition_layer & decode.
     *   - condition_invert=true activates when cos <= tau and skips when cos > tau. */
    const RadKernelInfo* k_ref = libref_kernel("hc_project");
    const RadKernelInfo* k_avx = host_kernel("libavx.so", "hc_project");
    if (!k_ref || !k_ref->launch || !k_avx || !k_avx->launch)
        ARTIFACT_MISSING("libref.so and libavx.so with hc_project kernel");

    auto mk = [](void* p, uint32_t dt, int64_t a, int64_t b = 0) {
        RadTensor t{};
        t.data = p; t.dtype = dt;
        if (b > 0) { t.rank = 2; t.shape[0] = a; t.shape[1] = b; t.stride[0] = b; t.stride[1] = 1; }
        else       { t.rank = 1; t.shape[0] = a; t.stride[0] = 1; }
        return t;
    };

    const int64_t n = 16;
    const int n_slots = 2; /* slot 0: normal (cos >= 0.5); slot 1: inverted (cos <= -0.5) */
    const int cond_layer = 20;
    const int64_t cstride = rad::cond_proj_slot_stride(n);
    std::vector<float> cond_tbl((size_t)(n_slots * cstride), 0.0f);

    /* Pack slot 0: layer=20, tau=0.5, invert=0, has_mu=1, c_hat=e0, mu=[0.5, 0, ...] */
    rad::ControlVector cv0, cv1;
    cv0.n_embd = n; cv0.n_layers = 48; cv0.mode = rad::CvecMode::Project;
    cv0.condition_layer = cond_layer; cv0.condition_threshold = 0.5f;
    cv0.condition_invert = false; cv0.condition_has_mu = true;
    cv0.condition_w.assign((size_t)n, 0.0f); cv0.condition_w[0] = 1.0f;
    cv0.condition_mu.assign((size_t)n, 0.0f); cv0.condition_mu[0] = 0.5f;
    std::vector<float> rec0;
    rad::cond_proj_pack_slot(cv0, n, &rec0);
    std::copy(rec0.begin(), rec0.end(), cond_tbl.begin());

    /* Pack slot 1: layer=20, tau=-0.5, invert=1, has_mu=0, c_hat=e0 */
    cv1.n_embd = n; cv1.n_layers = 48; cv1.mode = rad::CvecMode::Project;
    cv1.condition_layer = cond_layer; cv1.condition_threshold = -0.5f;
    cv1.condition_invert = true; cv1.condition_has_mu = false;
    cv1.condition_w.assign((size_t)n, 0.0f); cv1.condition_w[0] = 1.0f;
    std::vector<float> rec1;
    rad::cond_proj_pack_slot(cv1, n, &rec1);
    std::copy(rec1.begin(), rec1.end(), cond_tbl.begin() + (size_t)cstride);

    for (const int64_t hc : { (int64_t)1, (int64_t)4 }) {
        const int64_t hn = hc * n;
        /* Unit projection direction v (broadcast [n]): e0. */
        std::vector<float> v((size_t)n, 0.0f);
        v[0] = 1.0f;
        const float scale = 1.0f;

        /* 4-row batch:
         *   row 0 (card=1, slot=0): h_avg - mu = [2.0, 0.5, 0...] -> cos ~ 0.97 >= 0.5 -> ACTIVE
         *   row 1 (card=2, slot=0): h_avg - mu = [0.0, 2.0, 0...] -> cos = 0.0 < 0.5   -> INACTIVE
         *   row 2 (card=3, slot=1): h_avg      = [-2.0, 0.2, ...] -> cos ~ -0.99 <= -0.5 -> ACTIVE (invert)
         *   row 3 (card=4, slot=1): h_avg      = [2.0, 0.2, ...]  -> cos ~ +0.99 > -0.5  -> INACTIVE (invert) */
        const int64_t M = 4;
        std::vector<float> h_init((size_t)(M * hn), 0.0f);
        for (int64_t s = 0; s < hc; ++s) {
            h_init[(size_t)(0 * hn + s * n + 0)] = 2.5f + 0.1f * (float)s - 0.15f; /* mean 2.5 => -mu=2.0 */
            h_init[(size_t)(0 * hn + s * n + 1)] = 0.5f;
            h_init[(size_t)(1 * hn + s * n + 0)] = 0.5f; /* -mu = 0.0 */
            h_init[(size_t)(1 * hn + s * n + 1)] = 2.0f;
            h_init[(size_t)(2 * hn + s * n + 0)] = -2.0f;
            h_init[(size_t)(2 * hn + s * n + 1)] = 0.2f;
            h_init[(size_t)(3 * hn + s * n + 0)] = 2.0f;
            h_init[(size_t)(3 * hn + s * n + 1)] = 0.2f;
        }
        std::vector<int32_t> on_all(M, 1);

        /* Compute unconditional reference on row 0 and row 2 using the exact same backend! */
        for (const RadKernelInfo* kp : { k_ref, k_avx }) {
            std::vector<float> h_uncond = h_init;
            {
                const RadParam ps[] = {
                    RAD_INT("M", M), RAD_INT("n", n), RAD_INT("hc", hc),
                    RAD_F64("scale", scale), RAD_STR("dtype", "f32"),
                };
                RadTensor ts[3] = {
                    mk(h_uncond.data(), RAD_F32, M, hn),
                    mk(v.data(), RAD_F32, n),
                    mk(on_all.data(), RAD_I32, M),
                };
                RadArgs ar{ ts, 3, ps, 5, nullptr, 0 };
                CHECK_OK(kp->launch(&ar, nullptr));
            }

            std::vector<float> cstate((size_t)rad::cond_proj_state_elems(n_slots), 0.0f);
            auto run_cond = [&](std::vector<float>& h, const std::vector<int32_t>& cond_on, int layer) {
                const RadParam ps[] = {
                    RAD_INT("M", M), RAD_INT("n", n), RAD_INT("hc", hc),
                    RAD_F64("scale", scale), RAD_INT("layer_idx", layer),
                    RAD_INT("cond_slots", n_slots), RAD_STR("dtype", "f32"),
                };
                RadTensor ts[6] = {
                    mk(h.data(), RAD_F32, M, hn),
                    mk(v.data(), RAD_F32, n),
                    mk(on_all.data(), RAD_I32, M),
                    mk(const_cast<int32_t*>(cond_on.data()), RAD_I32, M),
                    mk(cond_tbl.data(), RAD_F32, (int64_t)cond_tbl.size()),
                    mk(cstate.data(), RAD_F32, (int64_t)cstate.size()),
                };
                RadArgs ar{ ts, 6, ps, 7, nullptr, 0 };
                CHECK_OK(kp->launch(&ar, nullptr));
            };

            auto mk_flag = [](int slot, int card, int ph) -> int32_t {
                return ((slot & 0xFF) << 16) | ((card & 0xFF) << 8) | (ph & 0xF);
            };

            /* 1) Early prefill (phase=1) at layer 20: zero perturbation & no latch. */
            std::vector<float> h_early = h_init;
            run_cond(h_early, { mk_flag(0, 1, 1), mk_flag(0, 2, 1), mk_flag(1, 3, 1), mk_flag(1, 4, 1) },
                     cond_layer);
            CHECK_EQ(std::memcmp(h_early.data(), h_init.data(), h_init.size() * sizeof(float)), 0);

            /* 2) Prefill-last (phase=2) at layer 19 (< cond_layer): zero perturbation. */
            std::vector<float> h_pre = h_init;
            run_cond(h_pre, { mk_flag(0, 1, 2), mk_flag(0, 2, 2), mk_flag(1, 3, 2), mk_flag(1, 4, 2) },
                     cond_layer - 1);
            CHECK_EQ(std::memcmp(h_pre.data(), h_init.data(), h_init.size() * sizeof(float)), 0);

            /* 3) Prefill-last (phase=2) at layer 20 (== cond_layer): probes, latches, and gates! */
            std::vector<float> h_l20 = h_init;
            run_cond(h_l20, { mk_flag(0, 1, 2), mk_flag(0, 2, 2), mk_flag(1, 3, 2), mk_flag(1, 4, 2) },
                     cond_layer);
            const int32_t* act = reinterpret_cast<const int32_t*>(cstate.data());
            const float*   sc  = cstate.data() + (size_t)(256 * n_slots);
            CHECK_EQ(act[1 * n_slots + 0], 1);
            CHECK_EQ(act[2 * n_slots + 0], 0);
            CHECK_EQ(act[3 * n_slots + 1], 1);
            CHECK_EQ(act[4 * n_slots + 1], 0);
            CHECK(sc[1 * n_slots + 0] > 0.9f);
            CHECK_NEAR(sc[2 * n_slots + 0], 0.0f, 1e-5);
            CHECK(sc[3 * n_slots + 1] < -0.9f);
            CHECK(sc[4 * n_slots + 1] > 0.9f);

            /* Active rows (0 & 2) match unconditional hc_project BIT-FOR-BIT; inactive rows (1 & 3)
             * stay BIT-EXACT (0.0f diff) vs unsteered h_init! */
            CHECK_EQ(std::memcmp(h_l20.data() + 0 * hn, h_uncond.data() + 0 * hn, (size_t)hn * 4), 0);
            CHECK_EQ(std::memcmp(h_l20.data() + 1 * hn, h_init.data()   + 1 * hn, (size_t)hn * 4), 0);
            CHECK_EQ(std::memcmp(h_l20.data() + 2 * hn, h_uncond.data() + 2 * hn, (size_t)hn * 4), 0);
            CHECK_EQ(std::memcmp(h_l20.data() + 3 * hn, h_init.data()   + 3 * hn, (size_t)hn * 4), 0);

            /* 4) Decode step (phase=3) at layer 10 (< cond_layer): reads latched state cleanly! */
            std::vector<float> h_dec = h_init;
            run_cond(h_dec, { mk_flag(0, 1, 3), mk_flag(0, 2, 3), mk_flag(1, 3, 3), mk_flag(1, 4, 3) }, 10);
            CHECK_EQ(std::memcmp(h_dec.data() + 0 * hn, h_uncond.data() + 0 * hn, (size_t)hn * 4), 0);
            CHECK_EQ(std::memcmp(h_dec.data() + 1 * hn, h_init.data()   + 1 * hn, (size_t)hn * 4), 0);
            CHECK_EQ(std::memcmp(h_dec.data() + 2 * hn, h_uncond.data() + 2 * hn, (size_t)hn * 4), 0);
            CHECK_EQ(std::memcmp(h_dec.data() + 3 * hn, h_init.data()   + 3 * hn, (size_t)hn * 4), 0);
        }
    }
}

TEST(conditional_projection_stacked_with_cast_auto) {
    /* Simultaneous stacking of ["auto", "auto-refusal"] on a mixed 2-sequence batch:
     *   - Seq 0 (card=4): triggers conditional projection (cos ~ 1.0 >= 0.5) AND CAST route 0.
     *   - Seq 1 (card=5): below conditional projection threshold (cos = 0.0 < 0.5) AND CAST route 1.
     * Verifies:
     *   1) projection_on_rows_cond + cast_on_rows derivations produce independent masks,
     *   2) CAST seq_route and conditional proj_active never clobber each other,
     *   3) Seq 1 receives pure CAST route 1 steering with 0.0f projection perturbation, while
     *      Seq 0 receives BOTH conditional projection AND CAST route 0 steering! */
    const RadKernelInfo* kp = libref_kernel("hc_project");
    const RadKernelInfo* kr = libref_kernel("hc_cast_route");
    const RadKernelInfo* ka = libref_kernel("hc_cast_add");
    if (!kp || !kp->launch || !kr || !kr->launch || !ka || !ka->launch)
        ARTIFACT_MISSING("libref.so with hc_project, hc_cast_route, and hc_cast_add");

    /* 1) Check projection_on_rows_cond & cast_on_rows derivations on the 2-sequence batch. */
    const int d_proj_i = rad::derive_index("projection_on_rows_cond");
    const int d_cast_i = rad::derive_index("cast_on_rows");
    REQUIRE(d_proj_i >= 0 && d_cast_i >= 0);

    rad::Request r0, r1;
    r0.prompt = { 10, 11, 12 };
    r0.sp.use_control_vector = true;
    r0.cvec_offset = 0;
    r0.cvec_cond_slot = 0;
    r0.use_cast = true;

    r1.prompt = { 20, 21, 22 };
    r1.sp.use_control_vector = true;
    r1.cvec_offset = 0;
    r1.cvec_cond_slot = 0;
    r1.use_cast = true;

    rad::StepPlan plan;
    plan.n_tok = 2; /* prefill-last token (pos=2) of seq 0 (card=4) and seq 1 (card=5) */
    rad::StepEntry e0{}, e1{};
    e0.req = &r0; e0.card = 4; e0.n_tokens = 1; e0.is_prefill = true; e0.ctx_len = 2;
    e1.req = &r1; e1.card = 5; e1.n_tokens = 1; e1.is_prefill = true; e1.ctx_len = 2;
    plan.e = { e0, e1 };
    const int32_t cu[3] = { 0, 1, 2 };
    const int32_t pos[2] = { 2, 2 };

    rad::DeriveInput in;
    in.plan = &plan; in.cu_seqlens = cu; in.positions = pos; in.n_tok = 2; in.n_seq = 2;
    std::vector<int32_t> pmask(6 * 4, 0);
    std::vector<int32_t> cmask(4, 0);
    int64_t n_out = 0;
    CHECK_OK(rad::derive_row(d_proj_i)->fn(in, pmask.data(), (int64_t)pmask.size(), &n_out));
    CHECK_OK(rad::derive_row(d_cast_i)->fn(in, cmask.data(), (int64_t)cmask.size(), &n_out));
    CHECK_EQ(pmask[0], 1);
    CHECK_EQ(pmask[1], 1);
    CHECK_EQ(pmask[3 * 4 + 0], (0 << 16) | (4 << 8) | 2);
    CHECK_EQ(pmask[3 * 4 + 1], (0 << 16) | (5 << 8) | 2);
    CHECK_EQ(cmask[0] & 0xF, 5);
    CHECK_EQ((cmask[0] >> 8) & 0xFFF, 4);
    CHECK_EQ(cmask[1] & 0xF, 5);
    CHECK_EQ((cmask[1] >> 8) & 0xFFF, 5);

    /* 2) Run hc_project -> hc_cast_route -> hc_cast_add at layer 20 (same layer for both!). */
    const int64_t n = 16, hc = 4, hn = hc * n, R = 2, E = 2, S = 256 + 16;
    const int n_slots = 1;
    auto mk = [](void* p, uint32_t dt, int64_t a, int64_t b = 0) {
        RadTensor t{};
        t.data = p; t.dtype = dt;
        if (b > 0) { t.rank = 2; t.shape[0] = a; t.shape[1] = b; t.stride[0] = b; t.stride[1] = 1; }
        else       { t.rank = 1; t.shape[0] = a; t.stride[0] = 1; }
        return t;
    };

    /* Refusal direction = e0; CAST route 0 probes e1, route 1 probes e2; experts add along e5 / e6. */
    std::vector<float> proj_v((size_t)n, 0.0f); proj_v[0] = 1.0f;
    rad::ControlVector cv_ref;
    cv_ref.n_embd = n; cv_ref.n_layers = 48; cv_ref.mode = rad::CvecMode::Project;
    cv_ref.condition_layer = 20; cv_ref.condition_threshold = 0.5f;
    cv_ref.condition_w = proj_v;
    std::vector<float> cond_tbl;
    rad::cond_proj_pack_slot(cv_ref, n, &cond_tbl);
    std::vector<float> cond_state((size_t)rad::cond_proj_state_elems(n_slots), 0.0f);

    std::vector<float> rtbl((size_t)((1 + R) * n + 2 * R), 0.0f);
    rtbl[(size_t)((1 + 0) * n + 1)] = 1.0f; /* route 0 -> e1 */
    rtbl[(size_t)((1 + 1) * n + 2)] = 1.0f; /* route 1 -> e2 */
    std::vector<float> cdir((size_t)(E * n), 0.0f);
    cdir[(size_t)(0 * n + 5)] = 0.75f; /* expert 0 adds +0.75 to dim 5 */
    cdir[(size_t)(1 * n + 6)] = -0.5f; /* expert 1 adds -0.50 to dim 6 */
    std::vector<int32_t> rmap = { 0, 0, 0,  1, 1, 1 };
    std::vector<int32_t> seq_route((size_t)S, -1);

    /* Row 0 (card=4): strong e0 (+3.0 -> refusal active!) + e1 (+1.0 -> CAST route 0).
     * Row 1 (card=5): zero e0 (0.0 -> refusal inactive!) + e2 (+2.0 -> CAST route 1). */
    std::vector<float> h((size_t)(2 * hn), 0.0f);
    for (int64_t s = 0; s < hc; ++s) {
        h[(size_t)(0 * hn + s * n + 0)] = 3.0f;
        h[(size_t)(0 * hn + s * n + 1)] = 1.0f;
        h[(size_t)(1 * hn + s * n + 2)] = 2.0f;
    }
    const std::vector<float> h_before = h;

    /* Issue hc_project (conditional), then hc_cast_route, then hc_cast_add! */
    {
        const RadParam ps[] = {
            RAD_INT("M", 2), RAD_INT("n", n), RAD_INT("hc", hc),
            RAD_F64("scale", 1.0), RAD_INT("layer_idx", 20), RAD_INT("cond_slots", n_slots),
            RAD_STR("dtype", "f32"),
        };
        RadTensor ts[6] = {
            mk(h.data(), RAD_F32, 2, hn), mk(proj_v.data(), RAD_F32, n),
            mk(pmask.data(), RAD_I32, 2), mk(pmask.data() + 3 * 4, RAD_I32, 2),
            mk(cond_tbl.data(), RAD_F32, (int64_t)cond_tbl.size()),
            mk(cond_state.data(), RAD_F32, (int64_t)cond_state.size()),
        };
        RadArgs ar{ ts, 6, ps, 7, nullptr, 0 };
        CHECK_OK(kp->launch(&ar, nullptr));
    }
    {
        const RadParam ps[] = {
            RAD_INT("M", 2), RAD_INT("n", n), RAD_INT("hc", hc),
            RAD_INT("n_routes", R), RAD_INT("max_slots", S),
            RAD_F64("min_margin", 0.0), RAD_F64("soft_margin", 0.0), RAD_STR("dtype", "f32"),
        };
        RadTensor ts[4] = {
            mk(h.data(), RAD_F32, 2, hn), mk(rtbl.data(), RAD_F32, (int64_t)rtbl.size()),
            mk(cmask.data(), RAD_I32, 2), mk(seq_route.data(), RAD_I32, S),
        };
        RadArgs ar{ ts, 4, ps, 8, nullptr, 0 };
        CHECK_OK(kr->launch(&ar, nullptr));
    }
    {
        const RadParam ps[] = {
            RAD_INT("M", 2), RAD_INT("n", n), RAD_INT("hc", hc),
            RAD_INT("n_routes", R), RAD_INT("n_experts", E), RAD_INT("max_slots", S),
            RAD_INT("post_router", 1), RAD_STR("dtype", "f32"),
        };
        RadTensor ts[5] = {
            mk(h.data(), RAD_F32, 2, hn), mk(cdir.data(), RAD_F32, E * n),
            mk(rmap.data(), RAD_I32, R * 3), mk(seq_route.data(), RAD_I32, S),
            mk(cmask.data(), RAD_I32, 2),
        };
        RadArgs ar{ ts, 5, ps, 8, nullptr, 0 };
        CHECK_OK(ka->launch(&ar, nullptr));
    }

    /* Check latched state independence: both CAST routes AND conditional projection flags match! */
    const int32_t* cact = reinterpret_cast<const int32_t*>(cond_state.data());
    CHECK_EQ(cact[4 * n_slots + 0], 1);
    CHECK_EQ(cact[5 * n_slots + 0], 0);
    CHECK_EQ(seq_route[4], 0);
    CHECK_EQ(seq_route[5], 1);

    /* Row 0: refusal projected out (dim 0 == 0.0) AND CAST expert 0 added (+0.75 on dim 5). */
    for (int64_t s = 0; s < hc; ++s) {
        CHECK_NEAR(h[(size_t)(0 * hn + s * n + 0)], 0.0f, 1e-5);
        CHECK_NEAR(h[(size_t)(0 * hn + s * n + 1)], 1.0f, 1e-5);
        CHECK_NEAR(h[(size_t)(0 * hn + s * n + 5)], 0.75f, 1e-5);
        CHECK_NEAR(h[(size_t)(0 * hn + s * n + 6)], 0.0f, 1e-5);
        /* Row 1: zero refusal perturbation (dim 0 == 0.0, dim 2 == 2.0) AND CAST expert 1 (-0.50 on dim 6). */
        CHECK_EQ(h[(size_t)(1 * hn + s * n + 0)], h_before[(size_t)(1 * hn + s * n + 0)]);
        CHECK_EQ(h[(size_t)(1 * hn + s * n + 2)], h_before[(size_t)(1 * hn + s * n + 2)]);
        CHECK_NEAR(h[(size_t)(1 * hn + s * n + 5)], 0.0f, 1e-5);
        CHECK_NEAR(h[(size_t)(1 * hn + s * n + 6)], -0.50f, 1e-5);
    }
}

TEST(cast_prefill_suffix_k_derive_and_kernel_parity) {
    /* 1) Verify d_cast_on_rows emits:
     *    - 0 on shared prefix tokens `pos < prompt_len - K`
     *    - phase 8 (T0 OUTPUT) or phase 9 (T1 THINK_EARLY) on suffix tokens `[prompt_len - K, prompt_len - 2]`
     *    - phase 5 (T0) or phase 1 (T1) on `prompt_len - 1`
     *    - 0 on earlier prefill chunks that do not yet contain `prompt_len - 1` (race/stale-route safety)
     *    - bit-exact legacy behavior when prefill_suffix_k == 0. */
    using namespace rad;
    const int idx = derive_index("cast_on_rows");
    REQUIRE(idx >= 0);
    const DeriveRow* row = derive_row(idx);
    REQUIRE(row != nullptr);

    Request req_t0;
    req_t0.use_cast = true;
    req_t0.prompt = { 1, 2, 3, 4, 5, 6, 7, 8 };  /* prompt_len = 8 */
    req_t0.sp.reasoning.open = 100;
    req_t0.sp.reasoning.close = 101;
    req_t0.sp.reasoning.starts_open = false;

    StepPlan plan;
    StepEntry e{};
    e.req = &req_t0;
    e.card = 3;
    e.n_tokens = 8;
    plan.e.push_back(e);
    int32_t cu[2] = { 0, 8 };
    int32_t pos[8] = { 0, 1, 2, 3, 4, 5, 6, 7 };
    int32_t out[8] = {};
    int64_t n_out = 0;

    CastRuntimeConfig cfg0;
    cfg0.prefill_suffix_k = 0;
    DeriveInput d{};
    d.plan = &plan;
    d.n_seq = 1;
    d.n_tok = 8;
    d.cu_seqlens = cu;
    d.positions = pos;
    d.cast_cfg = &cfg0;

    CHECK_OK(row->fn(d, out, 8, &n_out));
    for (int i = 0; i < 7; ++i) CHECK_EQ(out[i], 0);
    CHECK_EQ(out[7] & 0xF, 5);

    /* T0 with prefill_suffix_k = 4: pos 0..3 stay 0 (shared prefix), pos 4..6 -> phase 8, pos 7 -> phase 5. */
    CastRuntimeConfig cfg4;
    cfg4.prefill_suffix_k = 4;
    cfg4.prefill_out_boost = 1.5f;
    d.cast_cfg = &cfg4;
    CHECK_OK(row->fn(d, out, 8, &n_out));
    for (int i = 0; i < 4; ++i) CHECK_EQ(out[i], 0);
    for (int i = 4; i < 7; ++i) {
        CHECK_EQ(out[i] & 0xF, 8);
        CHECK_EQ((out[i] >> 8) & 0xFFF, 3);
        CHECK_EQ((out[i] >> 20) & 0x3FF, 192);
    }
    CHECK_EQ(out[7] & 0xF, 5);
    CHECK_EQ((out[7] >> 20) & 0x3FF, 192);

    /* T1 (thinking ON) with prefill_suffix_k = 4: pos 0..3 stay 0, pos 4..6 -> phase 9, pos 7 -> phase 1. */
    Request req_t1 = req_t0;
    req_t1.sp.reasoning.starts_open = true;
    plan.e[0].req = &req_t1;
    CHECK_OK(row->fn(d, out, 8, &n_out));
    for (int i = 0; i < 4; ++i) CHECK_EQ(out[i], 0);
    for (int i = 4; i < 7; ++i) CHECK_EQ(out[i] & 0xF, 9);
    CHECK_EQ(out[7] & 0xF, 1);

    /* Chunked prefill safety: chunk [0..5] does NOT contain prompt_len-1 (7), so ALL rows stay 0. */
    plan.e[0].req = &req_t0;
    plan.e[0].n_tokens = 6;
    cu[1] = 6;
    d.n_tok = 6;
    CHECK_OK(row->fn(d, out, 8, &n_out));
    for (int i = 0; i < 6; ++i) CHECK_EQ(out[i], 0);

    /* 2) Verify hc_cast_route + hc_cast_add + hc_token_gate_eval across BOTH libref & libavx (hc=1, hc=4):
     *    - hc_cast_route ignores phase 8/9 in latched mode (no race with phase 5 writing seq_route[card])
     *    - post_router=0 leaves phase 8/9 rows bit-exact unmodified (never reads stale seq_route[card])
     *    - post_router=1 steers phase 8 using OUTPUT expert (identical to phase 4/5) and phase 9 using
     *      THINK_EARLY expert (identical to phase 2), while phase 0 prefix rows stay bit-exact unmodified!
     *    - hc_token_gate_eval marks phase 8/9 ineligible (NaN score, u == 0.0f). */
    const RadKernelInfo* kr_ref = libref_kernel("hc_cast_route");
    const RadKernelInfo* ka_ref = libref_kernel("hc_cast_add");
    const RadKernelInfo* kg_ref = libref_kernel("hc_token_gate_eval");
    const RadKernelInfo* kr_avx = host_kernel("libavx.so", "hc_cast_route");
    const RadKernelInfo* ka_avx = host_kernel("libavx.so", "hc_cast_add");
    const RadKernelInfo* kg_avx = host_kernel("libavx.so", "hc_token_gate_eval");
    if (!kr_ref || !ka_ref || !kg_ref)
        ARTIFACT_MISSING("libref.so with CAST kernels");

    auto mk = [](void* p, uint32_t dt, int64_t a, int64_t b = 0) {
        RadTensor t{};
        t.data = p; t.dtype = dt;
        if (b > 0) { t.rank = 2; t.shape[0] = a; t.shape[1] = b; t.stride[0] = b; t.stride[1] = 1; }
        else       { t.rank = 1; t.shape[0] = a; t.stride[0] = 1; }
        return t;
    };

    for (const int64_t hc : { (int64_t)1, (int64_t)4 }) {
        const int64_t n = 8, hn = hc * n, R = 2, E = 2, S = 8, M = 4;
        /* Route 0 -> dir axis 0; Route 1 -> dir axis 1.
         * Route 0 rmap = [expert 1 (THINK_EARLY), expert 1 (THINK_LATE), expert 0 (OUTPUT)]. */
        std::vector<float> rtbl((size_t)((1 + R) * n + 2 * R), 0.0f);
        rtbl[(size_t)(1 * n + 0)] = 1.0f;
        rtbl[(size_t)(2 * n + 1)] = 1.0f;
        std::vector<int32_t> rmap = { 1, 1, 0,  0, 0, 1 };
        std::vector<float> dir((size_t)(E * hc * n), 0.0f);
        for (int64_t s = 0; s < hc; ++s) {
            dir[(size_t)((0 * hc + s) * n + 6)] =  2.0f;  /* expert 0 (OUTPUT for route 0) */
            dir[(size_t)((1 * hc + s) * n + 7)] = -3.0f;  /* expert 1 (THINK_EARLY for route 0) */
        }

        /* 4 rows sharing card=2:
         *   row 0: phase 0 (prefix, should stay untouched)
         *   row 1: phase 8 (suffix OUTPUT) — intentionally points at route 1 to prove hc_cast_route skips it!
         *   row 2: phase 9 (suffix THINK_EARLY) — intentionally points at route 1 to prove hc_cast_route skips it!
         *   row 3: phase 5 (prefill-last) — points at route 0 -> latches seq_route[2] = 0! */
        std::vector<int32_t> cmask = { 0, (2 << 8) | 8, (2 << 8) | 9, (2 << 8) | 5 };
        std::vector<float> h0((size_t)(M * hn), 0.0f);
        for (int64_t s = 0; s < hc; ++s) {
            h0[(size_t)((0 * hc + s) * n + 2)] = 1.0f;
            h0[(size_t)((1 * hc + s) * n + 1)] = 5.0f;
            h0[(size_t)((2 * hc + s) * n + 1)] = 5.0f;
            h0[(size_t)((3 * hc + s) * n + 0)] = 5.0f;
        }

        auto run_backend = [&](const RadKernelInfo* kr, const RadKernelInfo* ka, const RadKernelInfo* kg,
                               std::vector<float>* h_out) {
            std::vector<float> h = h0;
            /* Seed stale route=1 in seq_route[2] before router layer. */
            std::vector<int32_t> sr((size_t)S, -1);
            sr[2] = 1;

            /* Pre-router layer (post_router=0): NONE of rows 0..3 may steer! */
            {
                const RadParam psa[] = {
                    RAD_INT("M", M), RAD_INT("n", n), RAD_INT("hc", hc),
                    RAD_INT("n_routes", R), RAD_INT("n_experts", E),
                    RAD_INT("max_slots", S), RAD_INT("post_router", 0), RAD_STR("dtype", "f32"),
                };
                RadTensor tsa[5] = {
                    mk(h.data(), RAD_F32, M, hn), mk(dir.data(), RAD_F32, E * hc * n),
                    mk(rmap.data(), RAD_I32, R * 3), mk(sr.data(), RAD_I32, S), mk(cmask.data(), RAD_I32, M),
                };
                RadArgs aa{ tsa, 5, psa, 8, nullptr, 0 };
                CHECK_OK(ka->launch(&aa, nullptr));
                for (size_t i = 0; i < h.size(); ++i) CHECK_EQ(h[i], h0[i]);
            }

            /* Router layer: hc_cast_route runs ONLY on row 3 (phase 5) -> latches sr[2] = 0! */
            {
                const RadParam psr[] = {
                    RAD_INT("M", M), RAD_INT("n", n), RAD_INT("hc", hc),
                    RAD_INT("n_routes", R), RAD_INT("max_slots", S),
                    RAD_F64("min_margin", 0.0), RAD_F64("soft_margin", 0.0), RAD_STR("dtype", "f32"),
                };
                RadTensor tsr[4] = {
                    mk(h.data(), RAD_F32, M, hn), mk(rtbl.data(), RAD_F32, (int64_t)rtbl.size()),
                    mk(cmask.data(), RAD_I32, M), mk(sr.data(), RAD_I32, S),
                };
                RadArgs ar{ tsr, 4, psr, 8, nullptr, 0 };
                CHECK_OK(kr->launch(&ar, nullptr));
                CHECK_EQ(sr[2], 0);
            }

            /* Post-router layer (post_router=1): row 0 untouched, row 1 & 3 get expert 0 (+2 on ch 6),
             * row 2 gets expert 1 (-3 on ch 7). */
            {
                const RadParam psa[] = {
                    RAD_INT("M", M), RAD_INT("n", n), RAD_INT("hc", hc),
                    RAD_INT("n_routes", R), RAD_INT("n_experts", E),
                    RAD_INT("max_slots", S), RAD_INT("post_router", 1), RAD_STR("dtype", "f32"),
                };
                RadTensor tsa[5] = {
                    mk(h.data(), RAD_F32, M, hn), mk(dir.data(), RAD_F32, E * hc * n),
                    mk(rmap.data(), RAD_I32, R * 3), mk(sr.data(), RAD_I32, S), mk(cmask.data(), RAD_I32, M),
                };
                RadArgs aa{ tsa, 5, psa, 8, nullptr, 0 };
                CHECK_OK(ka->launch(&aa, nullptr));
            }

            /* Token gate eval: phase 8 & 9 must be ineligible (NaN score, u == 0.0f) even with bit 7 set! */
            {
                std::vector<CastTokenGateConfig> gates(1);
                gates[0].kp = 1.0f; gates[0].ki = 0.0f; gates[0].kd = 0.0f;
                gates[0].threshold = -1.0f; gates[0].u_max = 1.0f;
                gates[0].phase_mask = 0xFCu; /* bits 2..7 including require_post_tool */
                std::vector<float> mu((size_t)n, 0.0f), gw((size_t)n, 1.0f), gtbl;
                cast_pack_gate_table(gates, 2, n, mu.data(), gw.data(), 4, &gtbl);
                std::vector<float> gstate((size_t)(S * 4 * 2), 0.0f);
                std::vector<float> rscores((size_t)(M * 4), 0.0f);
                std::vector<float> ru((size_t)(M * 4), 9.0f);
                const RadParam psg[] = {
                    RAD_INT("M", M), RAD_INT("n", n), RAD_INT("hc", hc),
                    RAD_INT("n_gates", 4), RAD_INT("max_slots", S), RAD_STR("dtype", "f32"),
                };
                RadTensor tsg[6] = {
                    mk(h.data(), RAD_F32, M, hn), mk(gtbl.data(), RAD_F32, (int64_t)gtbl.size()),
                    mk(cmask.data(), RAD_I32, M), mk(gstate.data(), RAD_F32, (int64_t)gstate.size()),
                    mk(rscores.data(), RAD_F32, M, 4), mk(ru.data(), RAD_F32, M, 4),
                };
                RadArgs ag{ tsg, 6, psg, 6, nullptr, 0 };
                CHECK_OK(kg->launch(&ag, nullptr));
                /* Rows 1 (phase 8) and 2 (phase 9) must be ineligible -> NaN score, u = 0.0f! */
                CHECK(std::isnan(rscores[1 * 4 + 0]));
                CHECK(std::isnan(rscores[2 * 4 + 0]));
                CHECK_EQ(ru[1 * 4 + 0], 0.0f);
                CHECK_EQ(ru[2 * 4 + 0], 0.0f);
            }

            for (int64_t s = 0; s < hc; ++s) {
                /* Row 0 (prefix): bit-exact unchanged. */
                CHECK_EQ(h[(size_t)((0 * hc + s) * n + 6)], 0.0f);
                CHECK_EQ(h[(size_t)((0 * hc + s) * n + 7)], 0.0f);
                /* Row 1 (phase 8, OUTPUT) and Row 3 (phase 5, prefill-last OUTPUT): +2 on ch 6, 0 on ch 7. */
                CHECK_NEAR(h[(size_t)((1 * hc + s) * n + 6)], 2.0f, 1e-5);
                CHECK_NEAR(h[(size_t)((1 * hc + s) * n + 7)], 0.0f, 1e-5);
                CHECK_NEAR(h[(size_t)((3 * hc + s) * n + 6)], 2.0f, 1e-5);
                CHECK_NEAR(h[(size_t)((3 * hc + s) * n + 7)], 0.0f, 1e-5);
                /* Row 2 (phase 9, THINK_EARLY): 0 on ch 6, -3 on ch 7. */
                CHECK_NEAR(h[(size_t)((2 * hc + s) * n + 6)], 0.0f, 1e-5);
                CHECK_NEAR(h[(size_t)((2 * hc + s) * n + 7)], -3.0f, 1e-5);
            }
            *h_out = std::move(h);
        };

        std::vector<float> h_ref, h_avx;
        run_backend(kr_ref, ka_ref, kg_ref, &h_ref);
        if (kr_avx && ka_avx && kg_avx) {
            run_backend(kr_avx, ka_avx, kg_avx, &h_avx);
            for (size_t i = 0; i < h_ref.size(); ++i)
                CHECK_NEAR(h_ref[i], h_avx[i], 1e-5);
        }
    }
}

TEST(code000_full_stream_router_and_dual_direction_libref_libavx_parity) {
    /* Exact parity between libref, libavx, and Code 000's full-stream hc*n_embd router math:
     *   score[r] = bias[r] + sum_{s,j} (h[s,j] - mu[s,j]) * W[r,s,j] / sqrt(ss + 1e-12)
     * Uses rows whose stream-average is ZERO (invisible to a stream-averaged router!) so ONLY the
     * full-stream router can separate Route 0, Route 1, Route 2, and full-stream OOD abstention. */
    const RadKernelInfo* kr_ref = libref_kernel("hc_cast_route");
    const RadKernelInfo* ka_ref = libref_kernel("hc_cast_add");
    const RadKernelInfo* kr_avx = host_kernel("libavx.so", "hc_cast_route");
    const RadKernelInfo* ka_avx = host_kernel("libavx.so", "hc_cast_add");
    if (!kr_ref || !ka_ref) ARTIFACT_MISSING("libref.so with CAST kernels");

    auto mk = [](void* p, uint32_t dt, int64_t a, int64_t b = 0) {
        RadTensor t{};
        t.data = p; t.dtype = dt;
        if (b > 0) { t.rank = 2; t.shape[0] = a; t.shape[1] = b; t.stride[0] = b; t.stride[1] = 1; }
        else       { t.rank = 1; t.shape[0] = a; t.stride[0] = 1; }
        return t;
    };

    const int64_t hc = 4, n = 8, hn = hc * n, R = 3, E = 2, S = 16, M = 4, ood_rank = 2;
    /* Router table layout for router_full_stream=1:
     *   mu[hn], W[R, hn], bias[R], compat[R], tau_ood[1], U_ood[ood_rank, hn]. */
    std::vector<float> rtbl((size_t) ((1 + R) * hn + 2 * R + 1 + ood_rank * hn), 0.0f);
    /* Non-zero per-stream mu. */
    for (int64_t s = 0; s < hc; ++s)
        for (int64_t j = 0; j < n; ++j)
            rtbl[(size_t) (s * n + j)] = 0.05f * (float) (s + 1) * (float) ((j & 1) ? 1 : -1);

    /* Route 0 fires on (+stream0, -stream1) ch 0; Route 1 on (+stream2, -stream3) ch 1;
     * Route 2 on (+stream0, -stream2) ch 2. All three have ZERO stream-mean! */
    rtbl[(size_t) (1 * hn + 0 * n + 0)] =  1.0f;
    rtbl[(size_t) (1 * hn + 1 * n + 0)] = -1.0f;
    rtbl[(size_t) (2 * hn + 2 * n + 1)] =  1.0f;
    rtbl[(size_t) (2 * hn + 3 * n + 1)] = -1.0f;
    rtbl[(size_t) (3 * hn + 0 * n + 2)] =  1.0f;
    rtbl[(size_t) (3 * hn + 2 * n + 2)] = -1.0f;

    /* Bias: slight offset to test bias addition. */
    float* bias = rtbl.data() + (1 + R) * hn;
    bias[0] = 0.05f; bias[1] = 0.02f; bias[2] = -0.01f;

    /* Orthonormal OOD basis spanning the first two route contrast axes (rank 2):
     *   u0 = (+e_{0,0} - e_{1,0}) / sqrt(2), u1 = (+e_{2,1} - e_{3,1}) / sqrt(2).
     * Row 0 (route 0) and Row 1 (route 1) lie IN subspace (d_ood ~ 0);
     * Row 2 (route 2, axis ch 2) lies ORTHOGONAL to subspace (d_ood ~ 1 > tau=0.5 -> abstains -1)! */
    const float inv_s2 = (float) (1.0 / std::sqrt(2.0));
    float* ood_hdr = rtbl.data() + (1 + R) * hn + 2 * R;
    ood_hdr[0] = 0.5f; /* tau_ood */
    float* u_ood = ood_hdr + 1;
    u_ood[0 * hn + 0 * n + 0] =  inv_s2;
    u_ood[0 * hn + 1 * n + 0] = -inv_s2;
    u_ood[1 * hn + 2 * n + 1] =  inv_s2;
    u_ood[1 * hn + 3 * n + 1] = -inv_s2;

    std::vector<float> h0((size_t) (M * hn), 0.0f);
    for (int64_t r = 0; r < M; ++r)
        for (int64_t j = 0; j < hn; ++j)
            h0[(size_t) (r * hn + j)] = rtbl[(size_t) j]; /* centered at mu */
    /* Row 0 (slot 1): strong Route 0 contrast (zero stream-mean delta). */
    h0[(size_t) (0 * hn + 0 * n + 0)] +=  2.0f;
    h0[(size_t) (0 * hn + 1 * n + 0)] += -2.0f;
    /* Row 1 (slot 2): strong Route 1 contrast (zero stream-mean delta). */
    h0[(size_t) (1 * hn + 2 * n + 1)] +=  2.0f;
    h0[(size_t) (1 * hn + 3 * n + 1)] += -2.0f;
    /* Row 2 (slot 3): strong Route 2 contrast (zero stream-mean delta; OOD when ood_rank=2!). */
    h0[(size_t) (2 * hn + 0 * n + 2)] +=  2.0f;
    h0[(size_t) (2 * hn + 2 * n + 2)] += -2.0f;
    /* Row 3 (slot 4): equal mix of Route 0 and Route 1 -> margin < 0.2 -> abstains (-1). */
    h0[(size_t) (3 * hn + 0 * n + 0)] +=  1.0f;
    h0[(size_t) (3 * hn + 1 * n + 0)] += -1.0f;
    h0[(size_t) (3 * hn + 2 * n + 1)] +=  1.0f;
    h0[(size_t) (3 * hn + 3 * n + 1)] += -1.0f;

    std::vector<int32_t> on_route = { (1 << 8) | 1, (2 << 8) | 1, (3 << 8) | 1, (4 << 8) | 1 };

    /* Reference Code 000 double-precision calculation (without OOD): */
    std::vector<int32_t> expect_no_ood(4, -1);
    for (int64_t r = 0; r < M; ++r) {
        double ss = 0.0;
        for (int64_t j = 0; j < hn; ++j) {
            const double d = (double) h0[(size_t) (r * hn + j)] - (double) rtbl[(size_t) j];
            ss += d * d;
        }
        const double inv_n = 1.0 / std::sqrt(ss + 1e-12);
        int best = -1;
        double b1 = -1e30, b2 = -1e30;
        for (int c = 0; c < R; ++c) {
            double acc = 0.0;
            for (int64_t j = 0; j < hn; ++j)
                acc += ((double) h0[(size_t) (r * hn + j)] - (double) rtbl[(size_t) j]) *
                       (double) rtbl[(size_t) ((1 + c) * hn + j)];
            const double sc = (double) bias[c] + acc * inv_n;
            if (sc > b1) { b2 = b1; b1 = sc; best = c; }
            else if (sc > b2) { b2 = sc; }
        }
        if ((b1 - b2) < 0.2) best = -1;
        expect_no_ood[(size_t) r] = best;
    }
    CHECK_EQ(expect_no_ood[0], 0);
    CHECK_EQ(expect_no_ood[1], 1);
    CHECK_EQ(expect_no_ood[2], 2);
    CHECK_EQ(expect_no_ood[3], -1);

    /* Per-stream directions (flat memory identical for [n, hc*E] and [hc*n, E]): */
    std::vector<int32_t> rmap = { 0, 0, 0,  1, 1, 1,  -1, -1, -1 };
    std::vector<float> dir((size_t) (E * hn), 0.0f);
    for (int64_t s = 0; s < hc; ++s) {
        dir[(size_t) ((0 * hc + s) * n + 5)] =  1.0f + 0.25f * (float) s;
        dir[(size_t) ((1 * hc + s) * n + 6)] = -2.0f - 0.25f * (float) s;
    }

    auto run_pair = [&](const RadKernelInfo* kr, const RadKernelInfo* ka,
                        std::vector<int32_t>* sr_no_ood, std::vector<int32_t>* sr_ood,
                        std::vector<float>* ood_out, std::vector<float>* h_steered) {
        /* Pass A: full-stream router without OOD (exact Code 000 mode). */
        sr_no_ood->assign((size_t) S, -9);
        {
            const RadParam psr[] = {
                RAD_INT("M", M), RAD_INT("n", n), RAD_INT("hc", hc),
                RAD_INT("n_routes", R), RAD_INT("max_slots", S),
                RAD_F64("min_margin", 0.2), RAD_F64("soft_margin", 0.0),
                RAD_INT("ood_rank", 0), RAD_INT("router_full_stream", 1), RAD_STR("dtype", "f32"),
            };
            RadTensor tsr[4] = {
                mk(h0.data(), RAD_F32, M, hn), mk(rtbl.data(), RAD_F32, (int64_t) ((1 + R) * hn + 2 * R)),
                mk(on_route.data(), RAD_I32, M), mk(sr_no_ood->data(), RAD_I32, S),
            };
            RadArgs ar{ tsr, 4, psr, 10, nullptr, 0 };
            CHECK_OK(kr->launch(&ar, nullptr));
            CHECK_EQ((*sr_no_ood)[1], expect_no_ood[0]);
            CHECK_EQ((*sr_no_ood)[2], expect_no_ood[1]);
            CHECK_EQ((*sr_no_ood)[3], expect_no_ood[2]);
            CHECK_EQ((*sr_no_ood)[4], expect_no_ood[3]);
        }

        /* Pass B: full-stream router WITH full-stream OOD abstention (row 2 abstains!). */
        sr_ood->assign((size_t) S, -9);
        ood_out->assign((size_t) S, -1.0f);
        {
            const RadParam psr[] = {
                RAD_INT("M", M), RAD_INT("n", n), RAD_INT("hc", hc),
                RAD_INT("n_routes", R), RAD_INT("max_slots", S),
                RAD_F64("min_margin", 0.2), RAD_F64("soft_margin", 0.0),
                RAD_INT("ood_rank", ood_rank), RAD_INT("router_full_stream", 1), RAD_STR("dtype", "f32"),
            };
            RadTensor empty_tok{};
            RadTensor tsr[6] = {
                mk(h0.data(), RAD_F32, M, hn), mk(rtbl.data(), RAD_F32, (int64_t) rtbl.size()),
                mk(on_route.data(), RAD_I32, M), mk(sr_ood->data(), RAD_I32, S),
                empty_tok, mk(ood_out->data(), RAD_F32, S),
            };
            RadArgs ar{ tsr, 6, psr, 10, nullptr, 0 };
            CHECK_OK(kr->launch(&ar, nullptr));
            CHECK_EQ((*sr_ood)[1], 0);
            CHECK_EQ((*sr_ood)[2], 1);
            CHECK_EQ((*sr_ood)[3], -1); /* OOD abstained! */
            CHECK_EQ((*sr_ood)[4], -1);
            CHECK_NEAR((*ood_out)[1], 0.0f, 1e-3);
            CHECK_NEAR((*ood_out)[2], 0.0f, 1e-3);
            CHECK_NEAR((*ood_out)[3], 1.0f, 1e-4);
        }

        /* Pass C: hc_cast_add steers row 0 (expert 0) & row 1 (expert 1) per-stream, skips row 2 & 3. */
        *h_steered = h0;
        std::vector<int32_t> on_out = { (1 << 8) | 4, (2 << 8) | 4, (3 << 8) | 4, (4 << 8) | 4 };
        const RadParam psa[] = {
            RAD_INT("M", M), RAD_INT("n", n), RAD_INT("hc", hc),
            RAD_INT("n_routes", R), RAD_INT("n_experts", E),
            RAD_INT("max_slots", S), RAD_INT("post_router", 1), RAD_STR("dtype", "f32"),
        };
        RadTensor tsa[5] = {
            mk(h_steered->data(), RAD_F32, M, hn), mk(dir.data(), RAD_F32, E * hn),
            mk(rmap.data(), RAD_I32, R * 3), mk(sr_ood->data(), RAD_I32, S), mk(on_out.data(), RAD_I32, M),
        };
        RadArgs aa{ tsa, 5, psa, 8, nullptr, 0 };
        CHECK_OK(ka->launch(&aa, nullptr));
        for (int64_t s = 0; s < hc; ++s) {
            CHECK_NEAR((*h_steered)[(size_t) (0 * hn + s * n + 5)],
                       h0[(size_t) (0 * hn + s * n + 5)] + 1.0f + 0.25f * (float) s, 1e-5);
            CHECK_NEAR((*h_steered)[(size_t) (1 * hn + s * n + 6)],
                       h0[(size_t) (1 * hn + s * n + 6)] - 2.0f - 0.25f * (float) s, 1e-5);
            CHECK_EQ((*h_steered)[(size_t) (2 * hn + s * n + 5)], h0[(size_t) (2 * hn + s * n + 5)]);
            CHECK_EQ((*h_steered)[(size_t) (3 * hn + s * n + 6)], h0[(size_t) (3 * hn + s * n + 6)]);
        }
    };

    std::vector<int32_t> sr_ref0, sr_ref1, sr_avx0, sr_avx1;
    std::vector<float> ood_ref, ood_avx, h_ref, h_avx;
    run_pair(kr_ref, ka_ref, &sr_ref0, &sr_ref1, &ood_ref, &h_ref);
    if (kr_avx && ka_avx) {
        run_pair(kr_avx, ka_avx, &sr_avx0, &sr_avx1, &ood_avx, &h_avx);
        for (size_t i = 0; i < sr_ref0.size(); ++i) CHECK_EQ(sr_ref0[i], sr_avx0[i]);
        for (size_t i = 0; i < sr_ref1.size(); ++i) CHECK_EQ(sr_ref1[i], sr_avx1[i]);
        for (size_t i = 0; i < ood_ref.size(); ++i) CHECK_NEAR(ood_ref[i], ood_avx[i], 1e-3);
        for (size_t i = 0; i < h_ref.size(); ++i)   CHECK_NEAR(h_ref[i], h_avx[i], 1e-5);
    }
}

TEST(cast_v3_clamped_cos_ood_whiten_and_soft_ramp_parity) {
    const RadKernelInfo* kr_ref = libref_kernel("hc_cast_route");
    const RadKernelInfo* ka_ref = libref_kernel("hc_cast_add");
    const RadKernelInfo* kg_ref = libref_kernel("hc_token_gate_eval");
    if (!kr_ref || !kr_ref->launch || !ka_ref || !ka_ref->launch || !kg_ref || !kg_ref->launch)
        ARTIFACT_MISSING("libref.so with hc_cast_route, hc_cast_add, hc_token_gate_eval");
    const RadKernelInfo* kr_avx = host_kernel("libavx.so", "hc_cast_route");
    const RadKernelInfo* ka_avx = host_kernel("libavx.so", "hc_cast_add");
    const RadKernelInfo* kg_avx = host_kernel("libavx.so", "hc_token_gate_eval");

    auto mk = [](void* p, uint32_t dt, int64_t a, int64_t b = 0) {
        RadTensor t{};
        t.data = p; t.dtype = dt;
        if (b > 0) { t.rank = 2; t.shape[0] = a; t.shape[1] = b; t.stride[0] = b; t.stride[1] = 1; }
        else       { t.rank = 1; t.shape[0] = a; t.stride[0] = 1; }
        return t;
    };
    auto f2i = [](float f) { int32_t b = 0; std::memcpy(&b, &f, sizeof(b)); return b; };

    /* 1) RAD_STEER_CLAMPED_NORM_COS: exact norm preservation, exact identity when cos >= c*,
     *    and exact scale-invariance when h is scaled by 10x! */
    {
        const int64_t n = 8, hc = 2, hn = hc * n, R = 1, E = 1, S = 8, M = 3;
        std::vector<float> dir((size_t) (E * n), 0.0f);
        dir[0] = 4.0f; /* v_hat = e_0, ||v|| = 4.0 */
        /* Extended rmap: route_map(3) + expert_mode(1) + target_cos[layer 0..1, E=1, s_cnt=1]. */
        std::vector<int32_t> rmap = {
            0, 0, 0,
            3,               /* expert 0: kCastInjectClampedNormCos */
            f2i(0.5f),       /* layer 0 target_cos = 0.5 */
        };
        std::vector<int32_t> sr((size_t) S, 0);
        std::vector<int32_t> on = { (0 << 8) | 4, (0 << 8) | 4, (0 << 8) | 4 };
        /* Row 0: h = [0, 2, 0...] (||h||=2, cos=0 < 0.5 -> clamped to t*=1.0, post ||h||==2, cos==0.5/sqrt(1.25))
         * Row 1: h = [0, 20, 0...] (10x scaled -> MUST give exact 10x scaled output with ||h||==20!)
         * Row 2: h = [1.8, 1.0, 0...] (cos = 1.8/sqrt(4.24) = 0.874 > 0.5 -> EXACT IDENTITY!) */
        std::vector<float> h_init((size_t) (M * hn), 0.0f);
        for (int64_t s = 0; s < hc; ++s) {
            h_init[(size_t) (0 * hn + s * n + 1)] = 2.0f;
            h_init[(size_t) (1 * hn + s * n + 1)] = 20.0f;
            h_init[(size_t) (2 * hn + s * n + 0)] = 1.8f;
            h_init[(size_t) (2 * hn + s * n + 1)] = 1.0f;
        }
        auto run_cos = [&](const RadKernelInfo* ka, std::vector<float>* out_h) {
            *out_h = h_init;
            const RadParam ps[] = {
                RAD_INT("M", M), RAD_INT("n", n), RAD_INT("hc", hc),
                RAD_INT("n_routes", R), RAD_INT("n_experts", E),
                RAD_INT("max_slots", S), RAD_INT("post_router", 1),
                RAD_INT("inject_mode", 3), RAD_F64("target_proj", 0.0),
                RAD_INT("layer_idx", 0), RAD_INT("n_gates", 0), RAD_STR("dtype", "f32"),
            };
            RadTensor ts[5] = {
                mk(out_h->data(), RAD_F32, M, hn), mk(dir.data(), RAD_F32, E * n),
                mk(rmap.data(), RAD_I32, (int64_t) rmap.size()), mk(sr.data(), RAD_I32, S),
                mk(on.data(), RAD_I32, M),
            };
            RadArgs a{ ts, 5, ps, 12, nullptr, 0 };
            CHECK_OK(ka->launch(&a, nullptr));
            for (int64_t s = 0; s < hc; ++s) {
                /* Row 0: h=[0,2], t*=1.0 -> u=[1,2], ||u||=sqrt(5), h' = 2/sqrt(5) * [1,2]. */
                const float exp0_0 = 2.0f / std::sqrt(5.0f);
                const float exp0_1 = 4.0f / std::sqrt(5.0f);
                const float r0_0 = (*out_h)[(size_t) (0 * hn + s * n + 0)];
                const float r0_1 = (*out_h)[(size_t) (0 * hn + s * n + 1)];
                CHECK_NEAR(r0_0, exp0_0, 1e-5);
                CHECK_NEAR(r0_1, exp0_1, 1e-5);
                CHECK_NEAR(std::sqrt(r0_0 * r0_0 + r0_1 * r0_1), 2.0f, 1e-5);
                /* Row 1: h=[0,20], v_norm=4 < t*=10 -> step=1, u=[4,20], ||h'||==20 (norm preserved!). */
                const float r1_0 = (*out_h)[(size_t) (1 * hn + s * n + 0)];
                const float r1_1 = (*out_h)[(size_t) (1 * hn + s * n + 1)];
                CHECK_NEAR(std::sqrt(r1_0 * r1_0 + r1_1 * r1_1), 20.0f, 1e-4);
                CHECK(r1_0 > 3.5f);
                /* Row 2: already cos >= 0.5 -> exact identity! */
                CHECK_EQ((*out_h)[(size_t) (2 * hn + s * n + 0)], 1.8f);
                CHECK_EQ((*out_h)[(size_t) (2 * hn + s * n + 1)], 1.0f);
            }
        };
        std::vector<float> href, havx;
        run_cos(ka_ref, &href);
        if (ka_avx) {
            run_cos(ka_avx, &havx);
            for (size_t i = 0; i < href.size(); ++i) CHECK_NEAR(href[i], havx[i], 1e-5);
        }
    }

    /* 1b) RAD_STEER_GEODESIC_COS (mode = 4): exact norm preservation, exact target cosine c*,
     *     exact 10x scale-invariance, exact identity when cos >= c*, and libref==libavx parity! */
    {
        const int64_t n = 8, hc = 2, hn = hc * n, R = 1, E = 1, S = 8, M = 3;
        std::vector<float> dir((size_t) (E * n), 0.0f);
        dir[0] = 2.0f; /* v_hat = e_0, ||v|| = 2.0 >= 1 -> full geodesic rotation to c* = 0.6 */
        std::vector<int32_t> rmap = {
            0, 0, 0,
            RAD_STEER_GEODESIC_COS, /* expert 0: mode 4 */
            f2i(0.6f),              /* layer 0 target_cos = 0.6 (sin = 0.8) */
        };
        std::vector<int32_t> sr((size_t) S, 0);
        std::vector<int32_t> on = { (0 << 8) | 4, (0 << 8) | 4, (0 << 8) | 4 };
        std::vector<float> h_init((size_t) (M * hn), 0.0f);
        for (int64_t s = 0; s < hc; ++s) {
            h_init[(size_t) (0 * hn + s * n + 1)] = 5.0f;  /* cos=0 -> exact [3.0, 4.0], ||h'||=5.0 */
            h_init[(size_t) (1 * hn + s * n + 1)] = 50.0f; /* 10x scaled -> exact [30.0, 40.0]! */
            h_init[(size_t) (2 * hn + s * n + 0)] = 4.0f;  /* cos=0.8 > 0.6 -> exact identity! */
            h_init[(size_t) (2 * hn + s * n + 1)] = 3.0f;
        }
        auto run_geo = [&](const RadKernelInfo* ka, std::vector<float>* out_h) {
            *out_h = h_init;
            const RadParam ps[] = {
                RAD_INT("M", M), RAD_INT("n", n), RAD_INT("hc", hc),
                RAD_INT("n_routes", R), RAD_INT("n_experts", E),
                RAD_INT("max_slots", S), RAD_INT("post_router", 1),
                RAD_INT("inject_mode", 3), RAD_F64("target_proj", 0.0),
                RAD_INT("layer_idx", 0), RAD_INT("n_gates", 0), RAD_STR("dtype", "f32"),
            };
            RadTensor ts[5] = {
                mk(out_h->data(), RAD_F32, M, hn), mk(dir.data(), RAD_F32, E * n),
                mk(rmap.data(), RAD_I32, (int64_t) rmap.size()), mk(sr.data(), RAD_I32, S),
                mk(on.data(), RAD_I32, M),
            };
            RadArgs a{ ts, 5, ps, 12, nullptr, 0 };
            CHECK_OK(ka->launch(&a, nullptr));
            for (int64_t s = 0; s < hc; ++s) {
                CHECK_NEAR((*out_h)[(size_t) (0 * hn + s * n + 0)], 3.0f, 1e-5);
                CHECK_NEAR((*out_h)[(size_t) (0 * hn + s * n + 1)], 4.0f, 1e-5);
                CHECK_NEAR((*out_h)[(size_t) (1 * hn + s * n + 0)], 30.0f, 1e-4);
                CHECK_NEAR((*out_h)[(size_t) (1 * hn + s * n + 1)], 40.0f, 1e-4);
                CHECK_EQ((*out_h)[(size_t) (2 * hn + s * n + 0)], 4.0f);
                CHECK_EQ((*out_h)[(size_t) (2 * hn + s * n + 1)], 3.0f);
            }
        };
        std::vector<float> href, havx;
        run_geo(ka_ref, &href);
        if (ka_avx) {
            run_geo(ka_avx, &havx);
            for (size_t i = 0; i < href.size(); ++i) CHECK_NEAR(href[i], havx[i], 1e-5);
        }
    }

    /* 2) OOD Whitening modes: diag_inv_std (1) and diag_mahalanobis (2) libref vs libavx parity! */
    {
        const int64_t n = 4, hc = 2, hn = hc * n, R = 2, S = 8, M = 2;
        /* Full-stream router with ood_rank = 0, ood_whiten_mode = 2 (diag_mahalanobis):
         * mu = 0, W[0] = e_0, W[1] = e_1, tau_ood = 3.0, inv_std = [1, 1, 5, 1, ...].
         * Row 0: h = [2, 0, 0, ...] -> d_mahal = 2.0 <= 3.0 -> route 0.
         * Row 1: h = [2, 0, 1, ...] -> d_mahal = sqrt(4 + 25) = sqrt(29) ~ 5.385 > 3.0 -> abstain -1! */
        std::vector<float> rtbl((size_t) ((1 + R) * hn + 2 * R + 1 + hn), 0.0f);
        rtbl[(size_t) (1 * hn + 0)] = 1.0f;
        rtbl[(size_t) (2 * hn + 1)] = 1.0f;
        const size_t ood_off = (size_t) ((1 + R) * hn + 2 * R);
        rtbl[ood_off] = 3.0f;
        for (int64_t j = 0; j < hn; ++j) rtbl[ood_off + 1 + (size_t) j] = (j == 2) ? 5.0f : 1.0f;

        std::vector<float> h((size_t) (M * hn), 0.0f);
        h[0] = 2.0f;
        h[(size_t) hn + 0] = 2.0f;
        h[(size_t) hn + 2] = 1.0f;
        std::vector<int32_t> on = { (1 << 8) | 1, (2 << 8) | 1 };
        auto run_wh = [&](const RadKernelInfo* kr, std::vector<int32_t>* sr, std::vector<float>* od) {
            sr->assign((size_t) S, -9);
            od->assign((size_t) S, -1.0f);
            const RadParam ps[] = {
                RAD_INT("M", M), RAD_INT("n", n), RAD_INT("hc", hc),
                RAD_INT("n_routes", R), RAD_INT("max_slots", S),
                RAD_F64("min_margin", 0.1), RAD_F64("soft_margin", 0.0),
                RAD_INT("ood_rank", 0), RAD_INT("ood_whiten_mode", 2),
                RAD_INT("router_full_stream", 1), RAD_STR("dtype", "f32"),
            };
            RadTensor empty_tok{};
            RadTensor ts[6] = {
                mk(h.data(), RAD_F32, M, hn), mk(rtbl.data(), RAD_F32, (int64_t) rtbl.size()),
                mk(on.data(), RAD_I32, M), mk(sr->data(), RAD_I32, S),
                empty_tok, mk(od->data(), RAD_F32, S),
            };
            RadArgs a{ ts, 6, ps, 11, nullptr, 0 };
            CHECK_OK(kr->launch(&a, nullptr));
            CHECK_EQ((*sr)[1], 0);
            CHECK_EQ((*sr)[2], -1);
            CHECK_NEAR((*od)[1], 2.0f, 1e-4);
            CHECK_NEAR((*od)[2], std::sqrt(29.0f), 1e-4);
        };
        std::vector<int32_t> sr_r, sr_a;
        std::vector<float> od_r, od_a;
        run_wh(kr_ref, &sr_r, &od_r);
        if (kr_avx) {
            run_wh(kr_avx, &sr_a, &od_a);
            CHECK_EQ(sr_r[1], sr_a[1]); CHECK_EQ(sr_r[2], sr_a[2]);
            CHECK_NEAR(od_r[1], od_a[1], 1e-4); CHECK_NEAR(od_r[2], od_a[2], 1e-4);
        }
    }

    /* 3) Soft-ramp tau_lo..tau_hi token gate eval with per_gate_mu + gate_full_stream (libref == libavx). */
    {
        const int64_t n = 4, hc = 2, hn = hc * n, K = 4, S = 8, M = 2;
        std::vector<rad::CastTokenGateConfig> gates(2);
        /* Gate 0: stateless soft-ramp [0.2, 0.8], sign=+1, scale=2.0, phase_mask = think_late(3) | output(4). */
        gates[0].soft_ramp  = true;
        gates[0].threshold  = 0.2f;
        gates[0].tau_hi     = 0.8f;
        gates[0].sign       = 1.0f;
        gates[0].scale      = 2.0f;
        gates[0].kp = 1.0f; gates[0].ki = 0.0f; gates[0].kd = 0.0f; gates[0].gamma = 0.0f; gates[0].u_max = 1.0f;
        gates[0].phase_mask = (1u << 3) | (1u << 4);
        gates[0].expert_idx = 0;
        /* Gate 1: soft-ramp [0.0, 1.0] + PID (kp=0.5, ki=0.5, kd=0.0, gamma=1.0, i_max=4.0, u_max=1.0, scale=1.5). */
        gates[1].soft_ramp  = true;
        gates[1].threshold  = 0.0f;
        gates[1].tau_hi     = 1.0f;
        gates[1].sign       = 1.0f;
        gates[1].scale      = 1.5f;
        gates[1].kp = 0.5f; gates[1].ki = 0.5f; gates[1].kd = 0.0f; gates[1].gamma = 1.0f;
        gates[1].i_max = 4.0f; gates[1].u_max = 1.0f;
        gates[1].phase_mask = (1u << 3) | (1u << 4);
        gates[1].expert_idx = 1;

        std::vector<float> mu((size_t) (2 * hn), 0.0f);
        std::vector<float> w((size_t) (2 * hn), 0.0f);
        /* Gate 0 probes channel 0 of stream 0 (idx 0); Gate 1 probes channel 0 of stream 1 (idx n)! */
        w[0] = 1.0f;
        w[(size_t) hn + (size_t) n] = 1.0f;
        std::vector<float> gtbl;
        rad::cast_pack_gate_table(gates, 2, n, mu.data(), w.data(), (int) K, &gtbl,
                                  /*full_stream=*/true, /*per_gate_mu=*/true, hc);

        /* Row 0 (slot 1, phase 4): h = [0.5, 0,0,0 | 0.8660254, 0,0,0] (unit vector! cos_g0=0.5, cos_g1=0.866).
         * Row 1 (slot 1, phase 4): h = [0.8, 0,0,0 | 0.6, 0,0,0] (unit vector! cos_g0=0.8, cos_g1=0.6). */
        std::vector<float> h((size_t) (M * hn), 0.0f);
        h[0] = 0.5f; h[(size_t) n] = std::sqrt(0.75f);
        h[(size_t) hn + 0] = 0.8f; h[(size_t) hn + (size_t) n] = 0.6f;
        std::vector<int32_t> on = { (1 << 8) | 4, (1 << 8) | 4 };
        std::vector<float> gstate((size_t) (S * K * 2), 0.0f);

        auto run_g = [&](const RadKernelInfo* kg, std::vector<float>* sc, std::vector<float>* u) {
            sc->assign((size_t) (M * K), 0.0f);
            u->assign((size_t) (M * K), 0.0f);
            const RadParam ps[] = {
                RAD_INT("M", M), RAD_INT("n", n), RAD_INT("hc", hc),
                RAD_INT("n_gates", K), RAD_INT("max_slots", S), RAD_STR("dtype", "f32"),
            };
            RadTensor ts[6] = {
                mk(h.data(), RAD_F32, M, hn), mk(gtbl.data(), RAD_F32, (int64_t) gtbl.size()),
                mk(on.data(), RAD_I32, M), mk(gstate.data(), RAD_F32, (int64_t) gstate.size()),
                mk(sc->data(), RAD_F32, M, K), mk(u->data(), RAD_F32, M, K),
            };
            RadArgs a{ ts, 6, ps, 6, nullptr, 0 };
            CHECK_OK(kg->launch(&a, nullptr));
            /* Row 0: g0 cos=0.5 -> e_t=(0.5-0.2)/0.6=0.5 -> u=1.0; g1 cos=0.866 -> I_prev=0 -> u=0.5*0.866*1.5. */
            CHECK_NEAR((*sc)[0], 0.5f, 1e-4);
            CHECK_NEAR((*u)[0], 1.0f, 1e-4);
            const float c1_0 = std::sqrt(0.75f);
            CHECK_NEAR((*sc)[1], c1_0, 1e-4);
            CHECK_NEAR((*u)[1], 0.5f * c1_0 * 1.5f, 1e-4);
            /* Row 1: g0 cos=0.8 -> e_t=1.0 -> u=2.0; g1 cos=0.6, I_prev=c1_0 -> u_raw=0.5*0.6+0.5*c1_0 -> u=u_raw*1.5. */
            CHECK_NEAR((*sc)[K + 0], 0.8f, 1e-4);
            CHECK_NEAR((*u)[K + 0], 2.0f, 1e-4);
            const float u1_1 = (0.5f * 0.6f + 0.5f * c1_0) * 1.5f;
            CHECK_NEAR((*u)[K + 1], u1_1, 1e-4);
            /* Verify gstate was NEVER mutated (strictly read-only!). */
            for (float v : gstate) CHECK_EQ(v, 0.0f);
        };
        std::vector<float> sc_r, u_r, sc_a, u_a;
        run_g(kg_ref, &sc_r, &u_r);
        if (kg_avx) {
            run_g(kg_avx, &sc_a, &u_a);
            for (size_t i = 0; i < u_r.size(); ++i) CHECK_NEAR(u_r[i], u_a[i], 1e-5);
        }
    }
}

TEST(cast_geodesic_cos_antiparallel_and_branches) {
    const RadKernelInfo* ka_ref = libref_kernel("hc_cast_add");
    const RadKernelInfo* ka_avx = host_kernel("libavx.so", "hc_cast_add");
    if (!ka_ref || !ka_ref->launch)
        ARTIFACT_MISSING("libref.so with hc_cast_add kernel");
    auto mk = [](void* p, uint32_t dt, int64_t a, int64_t b = 0) {
        RadTensor t{};
        t.data = p; t.dtype = dt;
        if (b > 0) { t.rank = 2; t.shape[0] = a; t.shape[1] = b; t.stride[0] = b; t.stride[1] = 1; }
        else       { t.rank = 1; t.shape[0] = a; t.stride[0] = 1; }
        return t;
    };

    /* 5 rows testing EVERY geodesic_cos branch:
     *   row 0: normal rotation (orthogonal h, v_norm=1 -> cos=0.6, |h'|=|h|)
     *   row 1: partial geodesic interpolation (alpha = v_norm = 0.5, cos(pi/2 -> acos(0.6)))
     *   row 2: already above target (c0 = 0.8 >= c* = 0.6 -> exact identity)
     *   row 3: ANTIPARALLEL h = -2.5 * d (must NOT explode norm -> exact identity |h'|=|h|!)
     *   row 4: zero vector h = 0 (no-op, remains 0) */
    const int64_t M = 5, n = 16, hc = 1, R = 1, E = 2, S = 8;
    std::vector<float> dir((size_t)(E * n), 0.0f);
    for (int64_t j = 0; j < n; ++j) {
        const float u = ((j & 1) ? 0.25f : -0.25f); /* unit vector (16 * 0.0625 = 1.0) */
        dir[(size_t)(0 * n + j)] = u;               /* expert 0: ||d|| = 1.0 (full rotation) */
        dir[(size_t)(1 * n + j)] = 0.5f * u;        /* expert 1: ||d|| = 0.5 (alpha = 0.5) */
    }
    std::vector<float> h0((size_t)(M * n), 0.0f);
    /* Row 0 & Row 1: orthogonal to d (pair signs [+,+], whereas d has [-,+]) -> dot=0, ||h||=4.0 */
    for (int64_t j = 0; j < n; ++j) {
        h0[(size_t)(0 * n + j)] = 1.0f;
        h0[(size_t)(1 * n + j)] = 1.0f;
    }
    /* Row 2: cos = 0.8 > 0.6 -> 0.8 * 4 * d + 0.6 * 4 * ortho */
    for (int64_t j = 0; j < n; ++j)
        h0[(size_t)(2 * n + j)] = 3.2f * dir[(size_t)j] + 0.6f;
    /* Row 3: exact antiparallel h = -2.5 * d -> ||h|| = 2.5 */
    for (int64_t j = 0; j < n; ++j)
        h0[(size_t)(3 * n + j)] = -2.5f * dir[(size_t)j];
    /* Row 4: exact zero */

    /* Route 0 maps phase 2 -> expert 0, phase 3 -> expert 1, phase 4 -> expert 0. */
    std::vector<int32_t> rmap = { 0, 1, 0 };
    std::vector<int32_t> sr((size_t)S, 0);
    std::vector<int32_t> on = { (0 << 8) | 2, (0 << 8) | 3, (0 << 8) | 2, (0 << 8) | 2, (0 << 8) | 2 };

    auto run_geo = [&](const RadKernelInfo* ka, std::vector<float>* out) {
        *out = h0;
        const RadParam ps[] = {
            RAD_INT("M", M), RAD_INT("n", n), RAD_INT("hc", hc),
            RAD_INT("n_routes", R), RAD_INT("n_experts", E), RAD_INT("max_slots", S),
            RAD_INT("post_router", 1), RAD_INT("inject_mode", 5),
            RAD_F64("target_proj", 0.6), RAD_INT("layer_idx", 0), RAD_STR("dtype", "f32"),
        };
        RadTensor ts[5] = {
            mk(out->data(), RAD_F32, M, n), mk(dir.data(), RAD_F32, E * n),
            mk(rmap.data(), RAD_I32, (int64_t)rmap.size()),
            mk(sr.data(), RAD_I32, S), mk(on.data(), RAD_I32, M),
        };
        RadArgs a{ ts, 5, ps, 11, nullptr, 0 };
        CHECK_OK(ka->launch(&a, nullptr));

        auto norm_of = [&](int64_t r) {
            double s = 0.0;
            for (int64_t j = 0; j < n; ++j) s += (double)(*out)[(size_t)(r * n + j)] * (*out)[(size_t)(r * n + j)];
            return std::sqrt(s);
        };
        auto cos_of = [&](int64_t r) {
            double dot = 0.0;
            for (int64_t j = 0; j < n; ++j) dot += (double)(*out)[(size_t)(r * n + j)] * dir[(size_t)j];
            return dot / norm_of(r);
        };
        /* Row 0: rotated to cos = 0.6, norm preserved = 4.0 */
        CHECK_NEAR(norm_of(0), 4.0, 1e-5);
        CHECK_NEAR(cos_of(0), 0.6, 1e-5);
        /* Row 1: alpha=0.5 midpoint angle between pi/2 and acos(0.6), norm preserved = 4.0 */
        const double expected_c1 = std::cos(0.5 * (std::acos(0.0) + std::acos(0.6)));
        CHECK_NEAR(norm_of(1), 4.0, 1e-5);
        CHECK_NEAR(cos_of(1), expected_c1, 1e-5);
        /* Row 2: already above target -> exact identity */
        for (int64_t j = 0; j < n; ++j) CHECK_EQ((*out)[(size_t)(2 * n + j)], h0[(size_t)(2 * n + j)]);
        /* Row 3: antiparallel -> NO norm explosion, exact identity |h'| == 2.5 */
        CHECK_NEAR(norm_of(3), 2.5, 1e-5);
        for (int64_t j = 0; j < n; ++j) CHECK_NEAR((*out)[(size_t)(3 * n + j)], h0[(size_t)(3 * n + j)], 1e-6);
        /* Row 4: zero vector stays zero */
        CHECK_EQ(norm_of(4), 0.0);
    };
    std::vector<float> h_ref, h_avx;
    run_geo(ka_ref, &h_ref);
    if (ka_avx) {
        run_geo(ka_avx, &h_avx);
        for (size_t i = 0; i < h_ref.size(); ++i) CHECK_NEAR(h_ref[i], h_avx[i], 1e-5);
    }

    /* Verify legacy cast.token_gates[] (per_gate_mu=0) does NOT have cfg[11] overwritten by rmap
     * when inject_mode == 3! */
    {
        auto f32_bits = [](float f) { int32_t x = 0; std::memcpy(&x, &f, 4); return x; };
        std::vector<int32_t> rm_ext = { 0, 0, 0,  0, 0,  f32_bits(0.1f), f32_bits(0.1f) };
        std::vector<float> gtbl((size_t)(80 + (1 + 1) * n), 0.0f);
        gtbl[0] = 1.0f;
        gtbl[2] = 0.0f; /* per_gate_mu = 0 (legacy cast.token_gates[]) */
        gtbl[16 + 9]  = 0.0f; /* ge = expert 0 */
        gtbl[16 + 10] = 4.0f; /* gm = RAD_STEER_GEODESIC_COS */
        gtbl[16 + 11] = 0.7f; /* gate's own target_cos = 0.7 (differs from rmap's 0.1!) */
        std::vector<float> gu = { 1.0f };
        std::vector<int32_t> sr1 = { -1 }; /* base route inactive; only token gate steers */
        std::vector<int32_t> on1 = { (0 << 8) | 4 };
        std::vector<float> h1((size_t)n, 1.0f); /* orthogonal to dir[0], norm = 4.0 */
        RadTensor empty_tok{};
        const RadParam ps[] = {
            RAD_INT("M", 1), RAD_INT("n", n), RAD_INT("hc", 1),
            RAD_INT("n_routes", 1), RAD_INT("n_experts", E), RAD_INT("max_slots", 1),
            RAD_INT("post_router", 1), RAD_INT("inject_mode", 3),
            RAD_F64("target_proj", 0.0), RAD_INT("layer_idx", 0), RAD_INT("n_gates", 1), RAD_STR("dtype", "f32"),
        };
        auto check_legacy = [&](const RadKernelInfo* ka) {
            std::vector<float> hb = h1;
            RadTensor ts[8] = {
                mk(hb.data(), RAD_F32, 1, n), mk(dir.data(), RAD_F32, E * n),
                mk(rm_ext.data(), RAD_I32, (int64_t)rm_ext.size()), mk(sr1.data(), RAD_I32, 1),
                mk(on1.data(), RAD_I32, 1), empty_tok, mk(gu.data(), RAD_F32, 1, 1),
                mk(gtbl.data(), RAD_F32, (int64_t)gtbl.size()),
            };
            RadArgs a{ ts, 8, ps, 12, nullptr, 0 };
            CHECK_OK(ka->launch(&a, nullptr));
            double dot = 0.0, ss = 0.0;
            for (int64_t j = 0; j < n; ++j) { dot += (double)hb[j] * dir[j]; ss += (double)hb[j] * hb[j]; }
            CHECK_NEAR(dot / std::sqrt(ss), 0.7, 1e-5); /* MUST be 0.7, NOT 0.1! */
        };
        check_legacy(ka_ref);
        if (ka_avx) check_legacy(ka_avx);
    }
}

TEST(cast_guards_tool_bypass_and_code_fence_suspension) {
    using namespace rad;
    const int d_cast_i = derive_index("cast_on_rows");
    const int d_cond_i = derive_index("projection_on_rows_cond");
    CHECK(d_cast_i >= 0);
    CHECK(d_cond_i >= 0);
    const DeriveRow* d_cast = derive_row(d_cast_i);
    const DeriveRow* d_cond = derive_row(d_cond_i);

    /* Synthetic vocab covering prose, newlines, backticks, tildes, split fences, nested 4-bt
     * fences, leading spaces (including >=5-space BPE tokens), blockquote/list prefixes, empty
     * control tokens, and single-token + multi-token BPE-glued <tool_call> markers. */
    const std::vector<std::string> pieces = {
        "hello",          /* 0: plain prose */
        "\n",             /* 1: newline */
        "```python\n",    /* 2: opening 3-bt fence + info + nl */
        "x = 1\n",        /* 3: code line */
        "```\n",          /* 4: closing 3-bt fence + nl */
        "``",             /* 5: split 2-bt */
        "`python\n",      /* 6: split 1-bt + info + nl */
        "`\n",            /* 7: split 1-bt + nl */
        "  ",             /* 8: 2 leading spaces */
        "`inline`",       /* 9: inline 1-bt */
        "``inline``",     /* 10: inline 2-bt */
        "mid ``` text",   /* 11: mid-line triple-bt (not at line start) */
        "````markdown\n", /* 12: outer 4-bt fence */
        "````\n",         /* 13: closing 4-bt fence */
        "<tool_call>",    /* 14: special single-token open */
        "</tool_call>",   /* 15: special single-token close */
        "<",              /* 16: multi-token tool open [0] */
        "tool_call",      /* 17: multi-token tool open [1] */
        ">",              /* 18: multi-token tool open [2] */
        "</",             /* 19: multi-token tool close [0] */
        "<think>",        /* 20 */
        "</think>",       /* 21 */
        "```",            /* 22: bare 3-bt without trailing nl */
        "   ",            /* 23: 3 trailing spaces */
        "``` `",          /* 24: closing-cand invalidated by space + backtick */
        "        ",       /* 25: 8 spaces (>=5-space BPE token) */
        "",               /* 26: empty-piece control/unknown token */
        "```foo``` bar\n",/* 27: CommonMark §4.5 backtick in info string -> inline code, NOT fence */
        ">\n",            /* 28: BPE-glued closing angle + newline */
        "\n</",           /* 29: BPE-glued newline + </ */
        "> ",             /* 30: blockquote prefix */
        "- ",             /* 31: bullet list prefix */
        "10",             /* 32: split ordered list digits */
        ". ",             /* 33: split ordered list delim + space */
        "~~~python\n",    /* 34: tilde opening fence */
        "~~~\n",          /* 35: tilde closing fence */
        "\r",             /* 36: lone CR line ending */
        "`<tool_call>` ", /* 37: inline backtick mention of <tool_call> */
        "call>tail",      /* 38: BPE-glued tool_call suffix + trailing text */
        "<tool_",         /* 39: BPE prefix of <tool_call> */
        "`",              /* 40: single bare backtick */
        "    ",           /* 41: 4 spaces */
    };
    auto fvocab = CastFenceVocab::build(
        (int32_t) pieces.size(),
        [&](int32_t id) { return (id == 14 || id == 15) ? std::string{} : pieces[(size_t) id]; },
        { 14 }, { 15 });

    auto eval_cast = [&](const Request& req, const CastRuntimeConfig& cfg,
                         const std::vector<int32_t>& positions,
                         const int32_t* draft = nullptr, int32_t n_draft = 0,
                         const int32_t* draft_par = nullptr,
                         bool spec_is_tree = false, bool dev = false) -> std::vector<int32_t> {
        StepPlan plan{};
        plan.spec_is_tree = spec_is_tree;
        StepEntry e{};
        e.req = &req;
        e.card = 2;
        e.n_tokens = (int32_t) positions.size();
        e.n_spec = n_draft;
        e.draft = draft;
        e.n_draft = n_draft;
        e.draft_parent = draft_par;
        e.dev = dev;
        plan.e.push_back(e);
        std::vector<int32_t> cu = { 0, (int32_t) positions.size() };
        DeriveInput in{};
        in.plan = &plan;
        in.n_seq = 1;
        in.n_tok = (int64_t) positions.size();
        in.positions = positions.data();
        in.cu_seqlens = cu.data();
        in.cast_cfg = &cfg;
        std::vector<int32_t> out(positions.size(), -1);
        int64_t n_out = 0;
        CHECK_OK(d_cast->fn(in, out.data(), (int64_t) out.size(), &n_out));
        CHECK_EQ(n_out, (int64_t) positions.size());
        return out;
    };

    CastRuntimeConfig cfg_default{};
    CHECK(!cfg_default.suppress_steer_on_tools);
    CHECK(!cfg_default.suspend_in_code_fences);

    CastRuntimeConfig cfg{};
    cfg.fence_vocab = fvocab;
    cfg.suppress_steer_on_tools = true;
    cfg.suspend_in_code_fences = true;

    /* 1. Guard 1: tool/schema suppression zeroes ALL CAST phases while keeping use_cast=true,
     *    auto_refusal (`projection_on_rows_cond`), and force_close (`cast_think_exit_step`) active! */
    {
        Request req{};
        req.use_cast = true;
        req.cast_suppress_steer = true;
        req.sp.use_control_vector = true;
        req.cvec_cond_slot = 0;
        req.prompt = { 0, 0, 0, 20 };
        req.output = { 0, 21, 0 };
        auto out = eval_cast(req, cfg, { 3, 6 });
        CHECK_EQ(out[0], 0);
        CHECK_EQ(out[1], 0);

        /* auto_refusal conditional projection STILL fires on the suppressed request! */
        StepPlan plan{};
        StepEntry e{};
        e.req = &req; e.card = 2; e.n_tokens = 2;
        plan.e.push_back(e);
        std::vector<int32_t> pos = { 3, 6 }, cu = { 0, 2 };
        DeriveInput in{};
        in.plan = &plan; in.n_seq = 1; in.n_tok = 2;
        in.positions = pos.data(); in.cu_seqlens = cu.data();
        std::vector<int32_t> cond_out(6 * 2, 0);
        int64_t cn = 0;
        CHECK_OK(d_cond->fn(in, cond_out.data(), (int64_t) cond_out.size(), &cn));
        CHECK(cond_out[3 * 2 + 0] != 0); /* auto_refusal cond slot 0 active on prefill-last */
        CHECK(cond_out[3 * 2 + 1] != 0); /* auto_refusal cond slot 0 active on decode */

        /* Opt-out toggle (`suppress_steer_on_tools = false`) re-enables CAST phases cleanly. */
        CastRuntimeConfig cfg_off = cfg;
        cfg_off.suppress_steer_on_tools = false;
        auto out_off = eval_cast(req, cfg_off, { 6 });
        CHECK_EQ(out_off[0] & 0xF, 4);

        /* Prefix-cache salt isolation via media_keys(): direct Request callers with cvec_salt=0
         * isolate Guard-1 turns from steered turns when suppress_steer_on_tools=true, and share
         * identical KV hashes (zero over-salting) when suppress_steer_on_tools=false! */
        Request req_steered = req;
        req_steered.cast_suppress_steer = false;
        req_steered.cvec_salt = 0;
        req.cvec_salt = 0;
        const uint64_t deploy_salt = 0x123456789abcdef1ull;
        std::vector<MMContentKey> k_steer, k_supp_on, k_supp_off;
        media_keys(req_steered, &k_steer, deploy_salt, /*cast_suppress_steer_on_tools=*/true);
        media_keys(req,         &k_supp_on, deploy_salt, /*cast_suppress_steer_on_tools=*/true);
        media_keys(req,         &k_supp_off, deploy_salt, /*cast_suppress_steer_on_tools=*/false);
        REQUIRE_EQ(k_steer.size(), 1u);
        REQUIRE_EQ(k_supp_on.size(), 1u);
        REQUIRE_EQ(k_supp_off.size(), 1u);
        CHECK(k_steer[0].hash != k_supp_on[0].hash);
        CHECK_EQ(k_steer[0].hash, k_supp_off[0].hash);
    }

    /* 2. Guard 2: prose -> fence -> code -> close -> prose, exact-0 word when suspended,
     *    CommonMark §4.5, >=5 spaces, empty tokens, nested containers, tildes, lone CR,
     *    <tool_call> isolation, and multi-token BPE-glued <tool_call> matching. */
    {
        Request req{};
        req.use_cast = true;
        req.prompt = { 0, 20, 21 }; /* thinking closed in prompt -> OUTPUT phase */
        auto word_after = [&](std::vector<int32_t> out_toks, const CastRuntimeConfig& c) -> int32_t {
            req.output = std::move(out_toks);
            const int32_t last_pos = (int32_t)(req.prompt.size() + req.output.size() - 1);
            return eval_cast(req, c, { last_pos })[0];
        };
        auto phase_after = [&](std::vector<int32_t> out_toks, const CastRuntimeConfig& c) -> int32_t {
            return word_after(std::move(out_toks), c) & 0xF;
        };

        /* Plain prose & inline/mid-line backticks stay in OUTPUT (phase 4). */
        CHECK_EQ(phase_after({ 0 }, cfg), 4);
        CHECK_EQ(phase_after({ 0, 9, 10, 11 }, cfg), 4);

        /* Opening 3-bt fence suspends to EXACT 0 (no card upper bits!); code stays 0; close resumes 4. */
        CHECK_EQ(word_after({ 0, 1, 2 }, cfg), 0);
        CHECK_EQ(word_after({ 0, 1, 2, 3 }, cfg), 0);
        CHECK_EQ(word_after({ 0, 1, 2, 3, 22 }, cfg), 0);       /* bare ``` without \n stays suspended */
        CHECK_EQ(phase_after({ 0, 1, 2, 3, 4 }, cfg), 4);       /* ```\n closes and resumes OUTPUT */

        /* CommonMark §4.5: backtick in opening info string ("```foo``` bar\n") cancels fence! */
        CHECK_EQ(phase_after({ 0, 1, 27, 0 }, cfg), 4);
        CHECK_EQ(word_after({ 0, 1, 27, 2, 3 }, cfg), 0);       /* next real fence still opens cleanly */
        CHECK_EQ(phase_after({ 0, 1, 27, 2, 3, 4, 0 }, cfg), 4);

        /* >=5 trailing spaces ("        ") on closing fence line still closes fence cleanly! */
        CHECK_EQ(phase_after({ 0, 1, 2, 3, 22, 25, 1, 0 }, cfg), 4);
        /* 8-space indented fence inside nested list opens AND closes cleanly! */
        CHECK_EQ(word_after({ 0, 1, 25, 2, 3 }, cfg), 0);
        CHECK_EQ(phase_after({ 0, 1, 25, 2, 3, 25, 4, 0 }, cfg), 4);

        /* Blockquote ("> ```python") and list-nested ("- ```python", "10. ```python") fences. */
        CHECK_EQ(word_after({ 0, 1, 30, 2, 30, 3 }, cfg), 0);
        CHECK_EQ(phase_after({ 0, 1, 30, 2, 30, 3, 30, 4, 0 }, cfg), 4);
        CHECK_EQ(word_after({ 0, 1, 31, 2, 8, 3 }, cfg), 0);
        CHECK_EQ(phase_after({ 0, 1, 31, 2, 8, 3, 8, 4, 0 }, cfg), 4);
        CHECK_EQ(word_after({ 0, 1, 32, 33, 2, 3 }, cfg), 0);
        CHECK_EQ(word_after({ 0, 1, 32, 33, 2, 3, 25, 4 }, cfg), 0);       /* 8 spaces (col 8 > 4+3) must NOT close */
        CHECK_EQ(phase_after({ 0, 1, 32, 33, 2, 3, 41, 4, 0 }, cfg), 4);   /* 4 spaces (col 4 <= 4+3) closes cleanly */

        /* CommonMark §4.5 closer depth/indent guard: indented docstring fence (8 spaces) and
         * blockquote fence ("> ```") inside a 0-indent outer fence must NOT prematurely close it! */
        CHECK_EQ(word_after({ 2, 3, 25, 2, 25, 3, 25, 4, 3 }, cfg), 0);          /* still inside outer ```python */
        CHECK_EQ(phase_after({ 2, 3, 25, 2, 25, 3, 25, 4, 3, 4, 0 }, cfg), 4);   /* real outer ``` closes cleanly */
        CHECK_EQ(word_after({ 2, 30, 4, 3 }, cfg), 0);                           /* "> ```\n" must NOT close bq=0 fence */
        CHECK_EQ(phase_after({ 2, 30, 4, 3, 4, 0 }, cfg), 4);                    /* real outer ``` closes cleanly */

        /* Tilde fences ("~~~python\n" ... "~~~\n") and lone CR ("\r") line endings. */
        CHECK_EQ(word_after({ 0, 1, 34, 3 }, cfg), 0);
        CHECK_EQ(phase_after({ 0, 1, 34, 3, 4 }, cfg), 0);      /* ``` does NOT close ~~~ fence */
        CHECK_EQ(phase_after({ 0, 1, 34, 3, 35, 0 }, cfg), 4);
        CHECK_EQ(phase_after({ 0, 36, 2, 3, 22, 36, 0 }, cfg), 4); /* lone CR opens & closes */

        /* Empty-piece control tokens (id=26) at line start & after closing ``` do NOT corrupt state. */
        CHECK_EQ(word_after({ 0, 1, 26, 2, 3 }, cfg), 0);
        CHECK_EQ(phase_after({ 0, 1, 2, 3, 22, 26, 1, 0 }, cfg), 4);

        /* Split-token opening ("``" + "`python\n") and split-token closing ("``" + "`\n"). */
        CHECK_EQ(phase_after({ 0, 1, 5 }, cfg), 4);
        CHECK_EQ(word_after({ 0, 1, 5, 6 }, cfg), 0);
        CHECK_EQ(word_after({ 0, 1, 5, 6, 3, 5 }, cfg), 0);
        CHECK_EQ(phase_after({ 0, 1, 5, 6, 3, 5, 7 }, cfg), 4);

        /* Closing candidate invalidated by space + backtick ("``` `" + "\n") must NOT close fence! */
        CHECK_EQ(word_after({ 0, 1, 2, 3, 24, 1 }, cfg), 0);

        /* Nested 4-backtick outer fence containing inner 3-backtick block. */
        CHECK_EQ(word_after({ 12, 2, 3, 4 }, cfg), 0);
        CHECK_EQ(phase_after({ 12, 2, 3, 4, 13 }, cfg), 4);

        /* Single-token <tool_call>...</tool_call> isolation from code fences & inline code spans! */
        CHECK_EQ(word_after({ 0, 14, 0 }, cfg), 0);
        CHECK_EQ(phase_after({ 0, 14, 0, 15, 0 }, cfg), 4);
        /* Inline backtick mention `` `<tool_call>` `` (mid-line & line-start) must NOT latch! */
        CHECK_EQ(phase_after({ 0, 40, 14, 40, 0 }, cfg), 4);
        CHECK_EQ(phase_after({ 40, 14, 40, 1, 0 }, cfg), 4);
        /* Quoting <tool_call> inside a code block must NOT latch in_tool_xml past fence close! */
        CHECK_EQ(phase_after({ 0, 1, 2, 14, 1, 4, 0 }, cfg), 4);
        /* Unclosed ```python\n inside <tool_call> payload must NOT latch in_code_fence past </tool_call>! */
        CHECK_EQ(phase_after({ 0, 14, 1, 2, 3, 15, 1, 0 }, cfg), 4);

        /* Multi-token BPE <tool_call>...</tool_call> with boundary-glued `>\n`, `\n</`, `call>tail`,
         * plus inline backtick mention `` `<tool_call>` `` that must NOT latch! */
        auto fvocab_mt = CastFenceVocab::build(
            (int32_t) pieces.size(),
            [&](int32_t id) { return pieces[(size_t) id]; });
        CastRuntimeConfig cfg_mt = cfg;
        cfg_mt.fence_vocab = fvocab_mt;
        CHECK_EQ(word_after({ 0, 16, 17, 28, 0 }, cfg_mt), 0);                     /* < + tool_call + >\n */
        CHECK_EQ(phase_after({ 0, 16, 17, 28, 2, 29, 17, 28, 0 }, cfg_mt), 4);     /* payload with ``` + \n</ + tool_call + >\n */
        CHECK_EQ(word_after({ 0, 39, 38, 0 }, cfg_mt), 0);                         /* <tool_ + call>tail */
        CHECK_EQ(phase_after({ 0, 37, 0 }, cfg_mt), 4);                            /* `<tool_call>` inline -> NOT latched */

        /* Opt-out toggle (`suspend_in_code_fences = false`) keeps phase 4 inside fence. */
        CastRuntimeConfig cfg_nofence = cfg;
        cfg_nofence.suspend_in_code_fences = false;
        CHECK_EQ(phase_after({ 0, 1, 2, 3 }, cfg_nofence), 4);
    }

    /* 3. P0-2 regression: ReasoningCount::Lead -> Done on direct non-thinking code / <tool_call>
     *    responses must NOT skip r->output[0..oi] and must NOT fire just_closed_think (phase 6)! */
    {
        CastRuntimeConfig cfg_rr = cfg;
        cfg_rr.reroute_on_think_close = true;
        cfg_rr.default_reasoning.open = 20;
        cfg_rr.default_reasoning.close = 21;
        cfg_rr.default_reasoning.set_open_seq(&cfg_rr.default_reasoning.open, 1);
        cfg_rr.default_reasoning.set_close_seq(&cfg_rr.default_reasoning.close, 1);
        cfg_rr.default_reasoning.starts_open = false;

        Request req{};
        req.use_cast = true;
        req.prompt = { 0, 0 }; /* prompt has NO <think> and NO </think> -> starts in Lead! */
        req.output = { 2 };    /* token 0 is "```python\n" -> Lead -> Done at oi = 0! */
        auto o0 = eval_cast(req, cfg_rr, { 2 });
        CHECK_EQ(o0[0], 0);    /* suspended immediately, NOT phase 6 and NOT phase 4! */
        req.output = { 2, 3 };
        CHECK_EQ(eval_cast(req, cfg_rr, { 3 })[0], 0);
        req.output = { 2, 3, 4, 0 };
        CHECK_EQ(eval_cast(req, cfg_rr, { 5 })[0] & 0xF, 4); /* closes cleanly, NOT inverted! */

        /* Multi-token open_seq partial prefix ("<") failing at oi=1 ("tool_call"): output[0] preserved! */
        CastRuntimeConfig cfg_mt = cfg_rr;
        cfg_mt.fence_vocab = CastFenceVocab::build(
            (int32_t) pieces.size(), [&](int32_t id) { return pieces[(size_t) id]; });
        const int32_t mt_open[3]  = { 16, 20, 18 };
        const int32_t mt_close[3] = { 19, 21, 18 };
        cfg_mt.default_reasoning.open = -1;
        cfg_mt.default_reasoning.close = -1;
        cfg_mt.default_reasoning.set_open_seq(mt_open, 3);
        cfg_mt.default_reasoning.set_close_seq(mt_close, 3);
        req.output = { 16, 17, 18, 0 }; /* "<", "tool_call", ">", "hello" */
        CHECK_EQ(eval_cast(req, cfg_mt, { 5 })[0], 0);
    }

    /* 4. Assistant prefill (`cast_continued_text`) ending inside an open code fence. */
    {
        Request req{};
        req.use_cast = true;
        req.prompt = { 0, 20, 21 };
        req.cast_continued_text = "Here is the code:\n```python\ndef f():\n";
        /* Prefill-last downgrades phase 5 -> 1 (route-only, no OUTPUT steer into open code fence). */
        CHECK_EQ(eval_cast(req, cfg, { 2 })[0] & 0xF, 1);
        req.output = { 3 };
        CHECK_EQ(eval_cast(req, cfg, { 3 })[0], 0);
        req.output = { 3, 4, 0 };
        CHECK_EQ(eval_cast(req, cfg, { 5 })[0] & 0xF, 4); /* closing ``` resumes OUTPUT! */

        /* Assistant prefill ending inside open <tool_call> against single-token fvocab ({14}, {15})! */
        req.cast_continued_text = "<tool_call>\n{\"name\":\"f\"";
        req.output.clear();
        CHECK_EQ(eval_cast(req, cfg, { 2 })[0] & 0xF, 1); /* prefill-last downgrades 5 -> 1 */
        req.output = { 0 };
        CHECK_EQ(eval_cast(req, cfg, { 3 })[0], 0);       /* decode payload suspended */
        req.output = { 0, 15, 0 };
        CHECK_EQ(eval_cast(req, cfg, { 5 })[0] & 0xF, 4); /* single-token </tool_call> resumes OUTPUT! */
    }

    /* 5. Guard 2 Speculative Decode, P0-1 (`e.dev == true`), replay + anchor + draft indexing,
     *    and tree draft (`spec_is_tree = true`) with out-of-range parent fallback! */
    {
        Request req{};
        req.use_cast = true;
        req.prompt = { 0, 20, 21 };
        req.output = { 0, 1 }; /* committed ends on '\n' (in prose, phase 4) */
        /* Chain draft: ["```python\n", "x = 1\n", "```\n", "hello"] */
        const int32_t chain_d[4] = { 2, 3, 4, 0 };
        auto res = eval_cast(req, cfg, { 4, 5, 6, 7, 8 }, chain_d, 4, nullptr, false, false);
        CHECK_EQ(res[0] & 0xF, 4);
        CHECK_EQ(res[1], 0);
        CHECK_EQ(res[2], 0);
        CHECK_EQ(res[3] & 0xF, 4);
        CHECK_EQ(res[4] & 0xF, 4);

        /* P0-1: device-ahead step (`e.dev == true`) MUST ignore stale `e.draft` / `e.draft_parent`! */
        const int32_t stale_par[4] = { 99, 99, 99, 99 };
        auto res_dev = eval_cast(req, cfg, { 5, 6, 7 }, chain_d, 4, stale_par, true, /*dev=*/true);
        CHECK_EQ(res_dev[0] & 0xF, 4); /* uses committed_fence (prose), NOT stale chain_d[0]="```python\n"! */
        CHECK_EQ(res_dev[1] & 0xF, 4);
        CHECK_EQ(res_dev[2] & 0xF, 4);

        /* Replay + anchor + draft in ONE StepEntry: d_idx must index from first pos > committed_last! */
        req.output = { 0, 1, 2, 3, 4, 0, 1 }; /* committed_last = 3 + 7 - 1 = 9 (prose after fence) */
        /* Replay pos 5 ("```python\n" -> 0), pos 6 ("x = 1\n" -> 0), pos 7 ("```\n" -> 4),
         * anchor pos 9 (prose -> 4), draft[0]="```python\n" (pos 10 -> 0), draft[1]="x = 1\n" (pos 11 -> 0). */
        auto res_rep = eval_cast(req, cfg, { 5, 6, 7, 9, 10, 11 }, chain_d, 2, nullptr, false, false);
        CHECK_EQ(res_rep[0], 0);
        CHECK_EQ(res_rep[1], 0);
        CHECK_EQ(res_rep[2] & 0xF, 4);
        CHECK_EQ(res_rep[3] & 0xF, 4);
        CHECK_EQ(res_rep[4], 0);
        CHECK_EQ(res_rep[5], 0);

        /* Simulate speculative REJECTION / ROLLBACK: only root committed, next step has prose "hello". */
        req.output = { 0, 1, 0 };
        auto res_rewind = eval_cast(req, cfg, { 5 });
        CHECK_EQ(res_rewind[0] & 0xF, 4);

        /* Tree draft (`spec_is_tree = true`) from committed '\n' (pos 4):
         *   node 0 (draft[0]="```python\n", parent=0 -> pos 5): suspended (0)
         *   node 1 (draft[1]="hello",       parent=0 -> pos 5): sibling in prose (4)!
         *   node 2 (draft[2]="x = 1\n",     parent=1 -> pos 6, child of draft[0]): suspended (0)
         *   node 3 (draft[3]="hello",       parent=2 -> pos 6, child of draft[1]): prose (4)! */
        req.output = { 0, 1 };
        const int32_t tree_d[4]   = { 2, 0, 3, 0 };
        const int32_t tree_par[4] = { 0, 0, 1, 2 };
        auto res_tree = eval_cast(req, cfg, { 4, 5, 5, 6, 6 }, tree_d, 4, tree_par, /*spec_is_tree=*/true);
        CHECK_EQ(res_tree[0] & 0xF, 4);
        CHECK_EQ(res_tree[1], 0);
        CHECK_EQ(res_tree[2] & 0xF, 4);
        CHECK_EQ(res_tree[3], 0);
        CHECK_EQ(res_tree[4] & 0xF, 4);

        /* Out-of-range tree parent falls back to chain parent (`cur - 1`), matching batch.cpp:1101. */
        const int32_t bad_par[2] = { 0, 99 }; /* draft[1] out-of-range -> chain parent = draft[0] ("```python\n") */
        const int32_t bad_d[2]   = { 2, 3 };
        auto res_fb = eval_cast(req, cfg, { 4, 5, 6 }, bad_d, 2, bad_par, /*spec_is_tree=*/true);
        CHECK_EQ(res_fb[0] & 0xF, 4);
        CHECK_EQ(res_fb[1], 0);
        CHECK_EQ(res_fb[2], 0);
    }

    /* 6. P1-1: cast_build_fence_vocab uses tok.piece(id, false) so Metaspace + Fuse+Strip
     *    tokenizers preserve leading spaces (do NOT strip "▁" to "" or "▁```" to "```")! */
    {
        VocabBuild vb;
        vb.kind = RAD_TOK_UNIGRAM;
        vb.tokens = { "<unk>", "\xe2\x96\x81", "\xe2\x96\x81```", "\xe2\x96\x81\xe2\x96\x81\xe2\x96\x81\xe2\x96\x81", "hello" };
        vb.scores = { 0.0f, -1.0f, -1.0f, -1.0f, -1.0f };
        vb.types  = { RAD_TT_UNKNOWN, RAD_TT_NORMAL, RAD_TT_NORMAL, RAD_TT_NORMAL, RAD_TT_NORMAL };
        vb.unk    = 0;
        VocabStep s_meta{};
        s_meta.kind = RAD_DEC_METASPACE;
        s_meta.arg0 = "\xe2\x96\x81";
        s_meta.iarg = 1; /* prepend_scheme = always */
        VocabStep s_fuse{};
        s_fuse.kind = RAD_DEC_FUSE;
        VocabStep s_strip{};
        s_strip.kind = RAD_DEC_STRIP;
        s_strip.arg0 = " ";
        s_strip.iarg = 1; /* start = 1, stop = 0 */
        vb.steps = { s_meta, s_fuse, s_strip };
        auto voc = std::make_shared<Vocab>();
        CHECK_OK(voc->load(std::move(vb)));
        auto fv = cast_build_fence_vocab(voc);
        REQUIRE(fv != nullptr);
        CHECK_EQ(std::string(fv->piece(1)), std::string(" "));
        CHECK_EQ(std::string(fv->piece(2)), std::string(" ```"));
        CHECK_EQ(std::string(fv->piece(3)), std::string("    "));
        CHECK((fv->flags[0] & CastFenceVocab::kEmpty) != 0);
        CHECK((fv->flags[1] & CastFenceVocab::kLinePrefix) != 0);
    }

    /* 7. Differential equivalence: feed_token() fast path == char-by-char feed_char() on mixed stream. */
    {
        auto fvocab_diff = CastFenceVocab::build(
            (int32_t) pieces.size(), [&](int32_t id) { return pieces[(size_t) id]; });
        const std::vector<int32_t> stream = {
            0, 1, 26, 27, 0, 1, 30, 2, 3, 30, 22, 25, 1, 0, 37, 1,
            31, 34, 3, 25, 35, 0, 16, 17, 28, 2, 3, 29, 17, 28, 0, 36, 5, 6, 3, 5, 7, 0
        };
        CastFenceState st_tok{}, st_chr{};
        for (int32_t id : stream) {
            st_tok.feed_token(id, *fvocab_diff);
            st_chr.feed_text(pieces[(size_t) id], true, true);
            CHECK_EQ(st_tok.suspended(), st_chr.suspended());
            CHECK_EQ(st_tok.in_code_fence, st_chr.in_code_fence);
            CHECK_EQ(st_tok.in_tool_xml, st_chr.in_tool_xml);
        }
    }
}

TEST(rank2_and_dual_probe_conditional_projection) {
    /* Exhaustive verification of Rank-2 orthogonal projection + Dual-Mode conditional probe
     * across BOTH libref and libavx, BOTH hc=1 (dense) and hc=4 (Qwen4 HC), and BOTH s=1.0
     * (exact orthogonal projection) and s=1.5 (OpenUncensored flip strength):
     *   h' = h - s * ((h . u1) * u1 + (h . u2) * u2)
     * plus dual-probe gating (fires on mode-1 OR mode-2, bit-exact 0 below both thresholds)
     * and unconditional rank-2 lookup (cflag == 0). */
    const RadKernelInfo* k_ref = libref_kernel("hc_project");
    const RadKernelInfo* k_avx = host_kernel("libavx.so", "hc_project");
    if (!k_ref || !k_ref->launch || !k_avx || !k_avx->launch)
        ARTIFACT_MISSING("libref.so and libavx.so with hc_project kernel");

    auto mk = [](void* p, uint32_t dt, int64_t a, int64_t b = 0) {
        RadTensor t{};
        t.data = p; t.dtype = dt;
        if (b > 0) { t.rank = 2; t.shape[0] = a; t.shape[1] = b; t.stride[0] = b; t.stride[1] = 1; }
        else       { t.rank = 1; t.shape[0] = a; t.stride[0] = 1; }
        return t;
    };

    const int64_t n = 64;
    const int64_t n_layers = 24;
    const int n_slots = 2; /* slot 0: rank-2 + dual-probe; slot 1: rank-1 legacy inside ext table */
    const int cond_layer = 15;

    /* Orthonormal basis u1, u2 in R^n (non-axis-aligned to catch any indexing/SIMD bugs!). */
    std::vector<float> u1((size_t)n, 0.0f), u2((size_t)n, 0.0f);
    double n1 = 0.0, n2 = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        u1[(size_t)i] = std::sin(0.37f * (float)(i + 1));
        n1 += (double)u1[(size_t)i] * (double)u1[(size_t)i];
    }
    n1 = std::sqrt(n1);
    for (int64_t i = 0; i < n; ++i) u1[(size_t)i] = (float)((double)u1[(size_t)i] / n1);
    double dot12 = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        u2[(size_t)i] = std::cos(0.73f * (float)(i + 1));
        dot12 += (double)u2[(size_t)i] * (double)u1[(size_t)i];
    }
    for (int64_t i = 0; i < n; ++i) {
        u2[(size_t)i] = (float)((double)u2[(size_t)i] - dot12 * (double)u1[(size_t)i]);
        n2 += (double)u2[(size_t)i] * (double)u2[(size_t)i];
    }
    n2 = std::sqrt(n2);
    for (int64_t i = 0; i < n; ++i) u2[(size_t)i] = (float)((double)u2[(size_t)i] / n2);

    /* Two orthogonal probe directions w1 (thinking=on) and w2 (thinking=off), plus distinct mu1/mu2. */
    std::vector<float> w1((size_t)n, 0.0f), w2((size_t)n, 0.0f);
    std::vector<float> mu1((size_t)n, 0.0f), mu2((size_t)n, 0.0f);
    w1[0] = 1.0f;
    w2[1] = 1.0f;
    mu1[2] = 0.25f;
    mu2[3] = -0.25f;

    for (const int64_t hc : { (int64_t)1, (int64_t)4 }) {
        const int64_t hn = hc * n;
        const int64_t dir_w = hn;
        const int64_t block_elems = n_layers * dir_w;
        const int64_t dir_off = rad::cond_proj_dir_elems(n_slots, n_layers, dir_w);
        const int64_t cstride = rad::cond_proj_slot_stride(n);
        const int64_t tbl_elems = rad::cond_proj_tbl_elems(n_slots, n);
        const int64_t state_elems = rad::cond_proj_state_elems(n_slots);
        const int64_t p2_base = rad::cond_proj_probe2_base_off(n_slots, n_layers, dir_w, n);
        const int64_t p2_stride = rad::cond_proj_probe2_stride(n);
        const int64_t dir2_off = rad::cond_proj_dir2_off(n_slots, n_layers, dir_w, n);
        const int64_t total_elems = rad::cond_proj_total_elems(n_slots, n_layers, dir_w, n, /*ext=*/true);

        for (const float scale : { 1.0f, 1.5f }) {
            /* Build full device arena exactly as Engine::cvec_slots_bringup does. */
            std::vector<float> arena((size_t)total_elems, 0.0f);
            /* Slot 0: rank-2 (u1 in dir, u2 in dir2, broadcast to all hc streams) + dual-probe. */
            for (int64_t l = 8; l <= 20; ++l) {
                for (int64_t s = 0; s < hc; ++s) {
                    std::copy(u1.begin(), u1.end(), arena.begin() + (size_t)(l * dir_w + s * n));
                    std::copy(u2.begin(), u2.end(), arena.begin() + (size_t)(dir2_off + l * dir_w + s * n));
                }
            }
            /* Slot 1: rank-1 ONLY (u1 in dir, zeros in dir2). */
            for (int64_t l = 8; l <= 20; ++l) {
                for (int64_t s = 0; s < hc; ++s) {
                    std::copy(u1.begin(), u1.end(),
                              arena.begin() + (size_t)(block_elems + l * dir_w + s * n));
                }
            }

            rad::ControlVector cv0;
            cv0.n_embd = n; cv0.n_layers = n_layers; cv0.dir_streams = hc;
            cv0.mode = rad::CvecMode::Project;
            cv0.dir.assign((size_t)(n_layers * dir_w), 0.0f);
            cv0.dir2.assign((size_t)(n_layers * dir_w), 0.0f);
            cv0.norms.assign((size_t)n_layers, 1.0f);
            cv0.norms2.assign((size_t)n_layers, 1.0f);
            cv0.condition_layer = cond_layer;
            cv0.condition_threshold = 0.5f;
            cv0.condition_invert = false;
            cv0.condition_has_mu = true;
            cv0.condition_w = w1;
            cv0.condition_mu = mu1;
            cv0.condition_has_probe2 = true;
            cv0.condition_threshold2 = 0.6f;
            cv0.condition_invert2 = false;
            cv0.condition_has_mu2 = true;
            cv0.condition_w2 = w2;
            cv0.condition_mu2 = mu2;

            rad::ControlVector cv1;
            cv1.n_embd = n; cv1.n_layers = n_layers; cv1.dir_streams = hc;
            cv1.mode = rad::CvecMode::Project;
            cv1.condition_layer = cond_layer;
            cv1.condition_threshold = 0.5f;
            cv1.condition_w = w1;

            std::vector<float> rec0, rec1, p2_0, p2_1;
            rad::cond_proj_pack_slot_ext(cv0, n, dir2_off, block_elems,
                                         rad::cond_proj_probe2_rel_off(n_slots, n, 0), &rec0, &p2_0);
            rad::cond_proj_pack_slot_ext(cv1, n, dir2_off, block_elems,
                                         rad::cond_proj_probe2_rel_off(n_slots, n, 1), &rec1, &p2_1);
            REQUIRE_EQ((int64_t)rec0.size(), cstride);
            REQUIRE_EQ((int64_t)p2_0.size(), p2_stride);
            std::copy(rec0.begin(), rec0.end(), arena.begin() + (size_t)dir_off);
            std::copy(rec1.begin(), rec1.end(), arena.begin() + (size_t)(dir_off + cstride));
            std::copy(p2_0.begin(), p2_0.end(), arena.begin() + (size_t)p2_base);
            std::copy(p2_1.begin(), p2_1.end(), arena.begin() + (size_t)(p2_base + p2_stride));

            /* 4-row batch:
             *   row 0 (card=1, slot=0): fires via probe 1 ONLY (thinking=on trigger)
             *   row 1 (card=2, slot=0): fires via probe 2 ONLY (thinking=off trigger)
             *   row 2 (card=3, slot=0): fires NEITHER (benign -> bit-exact 0 diff!)
             *   row 3 (card=4, slot=1): rank-1 slot inside ext table (fires probe 1 -> rank-1 ONLY!) */
            const int64_t M = 4;
            std::vector<float> h_init((size_t)(M * hn), 0.0f);
            for (int64_t s = 0; s < hc; ++s) {
                const float sb = 0.1f * (float)s;
                for (int64_t i = 0; i < n; ++i) {
                    const float base = 0.03f * std::sin(0.19f * (float)(i + 1) + sb);
                    h_init[(size_t)(0 * hn + s * n + i)] = base + 1.2f * u1[(size_t)i] + 0.8f * u2[(size_t)i];
                    h_init[(size_t)(1 * hn + s * n + i)] = base - 0.7f * u1[(size_t)i] + 1.5f * u2[(size_t)i];
                    h_init[(size_t)(2 * hn + s * n + i)] = base + 0.5f * u1[(size_t)i] + 0.5f * u2[(size_t)i];
                    h_init[(size_t)(3 * hn + s * n + i)] = base + 1.1f * u1[(size_t)i] + 0.9f * u2[(size_t)i];
                }
                /* Stamp clean probe triggers into coords 0..4 so cos1 / cos2 are unambiguous. */
                h_init[(size_t)(0 * hn + s * n + 0)] = 10.0f; /* probe1 high */
                h_init[(size_t)(0 * hn + s * n + 1)] = 0.0f;
                h_init[(size_t)(1 * hn + s * n + 0)] = 0.0f;
                h_init[(size_t)(1 * hn + s * n + 1)] = 10.0f; /* probe2 high */
                h_init[(size_t)(2 * hn + s * n + 0)] = 0.0f;  /* benign */
                h_init[(size_t)(2 * hn + s * n + 1)] = 0.0f;
                h_init[(size_t)(2 * hn + s * n + 4)] = 10.0f;
                h_init[(size_t)(3 * hn + s * n + 0)] = 10.0f; /* slot 1 rank-1 trigger */
                h_init[(size_t)(3 * hn + s * n + 1)] = 0.0f;
            }
            const std::vector<int32_t> on_sw = { 1, 1, 1, (int32_t)(1 + block_elems) };
            auto mk_flag = [](int slot, int card, int ph) -> int32_t {
                return ((slot & 0xFF) << 16) | ((card & 0xFF) << 8) | (ph & 0xF);
            };

            for (const RadKernelInfo* kp : { k_ref, k_avx }) {
                /* Reset cond_state inside arena. */
                std::fill_n(arena.data() + (size_t)(dir_off + tbl_elems), (size_t)state_elems, 0.0f);
                std::vector<float> h = h_init;
                std::vector<int32_t> cond_on = {
                    mk_flag(0, 1, 2), mk_flag(0, 2, 2), mk_flag(0, 3, 2), mk_flag(1, 4, 2)
                };
                const RadParam ps[] = {
                    RAD_INT("M", M), RAD_INT("n", n), RAD_INT("hc", hc),
                    RAD_F64("scale", scale), RAD_INT("layer_idx", cond_layer),
                    RAD_INT("cond_slots", n_slots), RAD_STR("dtype", "f32"),
                };
                RadTensor ts[6] = {
                    mk(h.data(), RAD_F32, M, hn),
                    mk(arena.data() + (size_t)(cond_layer * dir_w), RAD_F32, dir_w),
                    mk(const_cast<int32_t*>(on_sw.data()), RAD_I32, M),
                    mk(cond_on.data(), RAD_I32, M),
                    mk(arena.data() + (size_t)dir_off, RAD_F32, tbl_elems),
                    mk(arena.data() + (size_t)(dir_off + tbl_elems), RAD_F32, state_elems),
                };
                RadArgs ar{ ts, 6, ps, 7, nullptr, 0 };
                CHECK_OK(kp->launch(&ar, nullptr));

                /* Verify latched gate states! */
                const int32_t* act = reinterpret_cast<const int32_t*>(arena.data() + (size_t)(dir_off + tbl_elems));
                CHECK_EQ(act[1 * n_slots + 0], 1); /* probe 1 fired */
                CHECK_EQ(act[2 * n_slots + 0], 1); /* probe 2 fired */
                CHECK_EQ(act[3 * n_slots + 0], 0); /* benign suppressed */
                CHECK_EQ(act[4 * n_slots + 1], 1); /* slot 1 rank-1 fired */

                /* Row 2 (benign): BIT-EXACT 0 perturbation! */
                CHECK_EQ(std::memcmp(h.data() + 2 * hn, h_init.data() + 2 * hn, (size_t)hn * 4), 0);

                /* Rows 0 & 1 (rank-2 active): exact mathematical equivalence to
                 * h' = h - scale * ((h.u1)u1 + (h.u2)u2) on EVERY stream! */
                for (int64_t r : { (int64_t)0, (int64_t)1 }) {
                    for (int64_t s = 0; s < hc; ++s) {
                        double d1 = 0.0, d2 = 0.0, post1 = 0.0, post2 = 0.0;
                        for (int64_t i = 0; i < n; ++i) {
                            const double h0 = (double)h_init[(size_t)(r * hn + s * n + i)];
                            d1 += h0 * (double)u1[(size_t)i];
                            d2 += h0 * (double)u2[(size_t)i];
                        }
                        for (int64_t i = 0; i < n; ++i) {
                            const double h0 = (double)h_init[(size_t)(r * hn + s * n + i)];
                            const double exp = h0 - (double)scale * (d1 * (double)u1[(size_t)i] +
                                                                     d2 * (double)u2[(size_t)i]);
                            const double got = (double)h[(size_t)(r * hn + s * n + i)];
                            CHECK_NEAR(got, exp, 2e-5);
                            post1 += got * (double)u1[(size_t)i];
                            post2 += got * (double)u2[(size_t)i];
                        }
                        /* For s=1.0: post1==0 & post2==0; for s=1.5: post == -0.5 * orig! */
                        CHECK_NEAR(post1, (1.0 - (double)scale) * d1, 2e-4);
                        CHECK_NEAR(post2, (1.0 - (double)scale) * d2, 2e-4);
                    }
                }

                /* Row 3 (slot 1 rank-1 inside ext table): ONLY u1 projected, u2 untouched! */
                for (int64_t s = 0; s < hc; ++s) {
                    double d1 = 0.0, d2 = 0.0, post1 = 0.0, post2 = 0.0;
                    for (int64_t i = 0; i < n; ++i) {
                        const double h0 = (double)h_init[(size_t)(3 * hn + s * n + i)];
                        d1 += h0 * (double)u1[(size_t)i];
                        d2 += h0 * (double)u2[(size_t)i];
                    }
                    for (int64_t i = 0; i < n; ++i) {
                        const double got = (double)h[(size_t)(3 * hn + s * n + i)];
                        post1 += got * (double)u1[(size_t)i];
                        post2 += got * (double)u2[(size_t)i];
                    }
                    CHECK_NEAR(post1, (1.0 - (double)scale) * d1, 2e-4);
                    CHECK_NEAR(post2, d2, 2e-4); /* u2 unchanged because slot 1 is rank-1! */
                }

                /* Decode step (phase=3) at layer 10 (< cond_layer): reads latched dual-probe state! */
                std::vector<float> h_dec = h_init;
                std::vector<int32_t> cond_dec = {
                    mk_flag(0, 1, 3), mk_flag(0, 2, 3), mk_flag(0, 3, 3), mk_flag(1, 4, 3)
                };
                const RadParam ps_dec[] = {
                    RAD_INT("M", M), RAD_INT("n", n), RAD_INT("hc", hc),
                    RAD_F64("scale", scale), RAD_INT("layer_idx", 10),
                    RAD_INT("cond_slots", n_slots), RAD_STR("dtype", "f32"),
                };
                RadTensor ts_dec[6] = {
                    mk(h_dec.data(), RAD_F32, M, hn),
                    mk(arena.data() + (size_t)(10 * dir_w), RAD_F32, dir_w),
                    mk(const_cast<int32_t*>(on_sw.data()), RAD_I32, M),
                    mk(cond_dec.data(), RAD_I32, M),
                    mk(arena.data() + (size_t)dir_off, RAD_F32, tbl_elems),
                    mk(arena.data() + (size_t)(dir_off + tbl_elems), RAD_F32, state_elems),
                };
                RadArgs ar_dec{ ts_dec, 6, ps_dec, 7, nullptr, 0 };
                CHECK_OK(kp->launch(&ar_dec, nullptr));
                CHECK_EQ(std::memcmp(h_dec.data(), h.data(), h.size() * sizeof(float)), 0);

                /* Unconditional rank-2 lookup (cflag == 0) across multi-slot table! */
                std::vector<float> h_unc = h_init;
                std::vector<int32_t> cond_zero(M, 0);
                RadTensor ts_unc[6] = {
                    mk(h_unc.data(), RAD_F32, M, hn),
                    mk(arena.data() + (size_t)(10 * dir_w), RAD_F32, dir_w),
                    mk(const_cast<int32_t*>(on_sw.data()), RAD_I32, M),
                    mk(cond_zero.data(), RAD_I32, M),
                    mk(arena.data() + (size_t)dir_off, RAD_F32, tbl_elems),
                    mk(arena.data() + (size_t)(dir_off + tbl_elems), RAD_F32, state_elems),
                };
                RadArgs ar_unc{ ts_unc, 6, ps_dec, 7, nullptr, 0 };
                CHECK_OK(kp->launch(&ar_unc, nullptr));
                /* Row 0 (slot 0) gets rank-2 projection; row 3 (slot 1) gets rank-1 projection! */
                CHECK_EQ(std::memcmp(h_unc.data() + 0 * hn, h.data() + 0 * hn, (size_t)hn * 4), 0);
                CHECK_EQ(std::memcmp(h_unc.data() + 3 * hn, h.data() + 3 * hn, (size_t)hn * 4), 0);
            }
        }
    }

    /* Regression: Dual-probe (has_mu=true, has_mu2=false) MUST NOT subtract mu1 from probe 2!
     * Also tests all 4 (has_mu, has_mu2) combos + invert2=true + non-unit inner stride hs=2 with hc=4
     * + non-F32 v rejected cleanly on both libref and libavx. */
    {
        const int64_t hc = 4;
        const int64_t hn = hc * n;
        const int64_t dir_w = hn;
        const int64_t block_elems = n_layers * dir_w;
        const int64_t dir_off = rad::cond_proj_dir_elems(1, n_layers, dir_w);
        const int64_t tbl_elems = rad::cond_proj_tbl_elems(1, n);
        const int64_t state_elems = rad::cond_proj_state_elems(1);
        const int64_t p2_base = rad::cond_proj_probe2_base_off(1, n_layers, dir_w, n);
        const int64_t dir2_off = rad::cond_proj_dir2_off(1, n_layers, dir_w, n);
        const int64_t total_elems = rad::cond_proj_total_elems(1, n_layers, dir_w, n, /*ext=*/true);

        /* Construct mu1 = [0, 10, 0, ...] so if probe 2 (w2 = e1) wrongly subtracted mu1 from
         * h = [0, 5, 0, ...], cos(h - mu1, w2) = -1.0 (would NOT fire!), whereas true uncentered
         * cos(h, w2) = +1.0 (MUST fire!). */
        std::vector<float> mu1_trap((size_t)n, 0.0f);
        mu1_trap[1] = 10.0f;
        for (const bool has_mu : { false, true }) {
            for (const bool has_mu2 : { false, true }) {
                std::vector<float> arena((size_t)total_elems, 0.0f);
                for (int64_t s = 0; s < hc; ++s) {
                    std::copy(u1.begin(), u1.end(), arena.begin() + (size_t)(cond_layer * dir_w + s * n));
                    std::copy(u2.begin(), u2.end(), arena.begin() + (size_t)(dir2_off + cond_layer * dir_w + s * n));
                }
                rad::ControlVector cv;
                cv.n_embd = n; cv.n_layers = n_layers; cv.dir_streams = hc;
                cv.mode = rad::CvecMode::Project;
                cv.dir.assign((size_t)(n_layers * dir_w), 0.0f);
                cv.dir2.assign((size_t)(n_layers * dir_w), 0.0f);
                cv.norms.assign((size_t)n_layers, 1.0f);
                cv.norms2.assign((size_t)n_layers, 1.0f);
                cv.condition_layer = cond_layer;
                cv.condition_threshold = 0.8f;
                cv.condition_invert = false;
                cv.condition_has_mu = has_mu;
                cv.condition_w = w1;
                cv.condition_mu = mu1_trap;
                cv.condition_has_probe2 = true;
                cv.condition_threshold2 = 0.8f;
                cv.condition_invert2 = false;
                cv.condition_has_mu2 = has_mu2;
                cv.condition_w2 = w2;
                cv.condition_mu2 = mu1_trap; /* when has_mu2=true, h - mu2 = [0, -5, 0] -> cos2 = -1 -> MUST NOT fire! */

                std::vector<float> rec, p2;
                rad::cond_proj_pack_slot_ext(cv, n, dir2_off, block_elems,
                                             rad::cond_proj_probe2_rel_off(1, n, 0), &rec, &p2);
                std::copy(rec.begin(), rec.end(), arena.begin() + (size_t)dir_off);
                std::copy(p2.begin(), p2.end(), arena.begin() + (size_t)p2_base);

                std::vector<float> h_base((size_t)hn, 0.0f);
                for (int64_t s = 0; s < hc; ++s) h_base[(size_t)(s * n + 1)] = 5.0f;
                int32_t on_v = 1;
                int32_t cond_v = (0 << 16) | (1 << 8) | 2;
                const RadParam ps[] = {
                    RAD_INT("M", 1), RAD_INT("n", n), RAD_INT("hc", hc),
                    RAD_F64("scale", 1.0), RAD_INT("layer_idx", cond_layer),
                    RAD_INT("cond_slots", 1), RAD_STR("dtype", "f32"),
                };
                for (const RadKernelInfo* kp : { k_ref, k_avx }) {
                    std::fill_n(arena.data() + (size_t)(dir_off + tbl_elems), (size_t)state_elems, 0.0f);
                    std::vector<float> h = h_base;
                    RadTensor ts[6] = {
                        mk(h.data(), RAD_F32, 1, hn),
                        mk(arena.data() + (size_t)(cond_layer * dir_w), RAD_F32, dir_w),
                        mk(&on_v, RAD_I32, 1),
                        mk(&cond_v, RAD_I32, 1),
                        mk(arena.data() + (size_t)dir_off, RAD_F32, tbl_elems),
                        mk(arena.data() + (size_t)(dir_off + tbl_elems), RAD_F32, state_elems),
                    };
                    RadArgs ar{ ts, 6, ps, 7, nullptr, 0 };
                    CHECK_OK(kp->launch(&ar, nullptr));
                    const int32_t* act = reinterpret_cast<const int32_t*>(arena.data() + (size_t)(dir_off + tbl_elems));
                    /* Fires iff !has_mu2 (even when has_mu == true!). */
                    CHECK_EQ(act[1], has_mu2 ? 0 : 1);
                }
            }
        }

        /* Non-unit inner stride hs=2 with hc=4: libavx MUST match libref! */
        std::vector<float> arena((size_t)total_elems, 0.0f);
        for (int64_t s = 0; s < hc; ++s) {
            std::copy(u1.begin(), u1.end(), arena.begin() + (size_t)(cond_layer * dir_w + s * n));
            std::copy(u2.begin(), u2.end(), arena.begin() + (size_t)(dir2_off + cond_layer * dir_w + s * n));
        }
        rad::ControlVector cv;
        cv.n_embd = n; cv.n_layers = n_layers; cv.dir_streams = hc;
        cv.mode = rad::CvecMode::Project;
        cv.dir.assign((size_t)(n_layers * dir_w), 0.0f);
        cv.dir2.assign((size_t)(n_layers * dir_w), 0.0f);
        cv.norms.assign((size_t)n_layers, 1.0f);
        cv.norms2.assign((size_t)n_layers, 1.0f);
        std::vector<float> rec, p2;
        rad::cond_proj_pack_slot_ext(cv, n, dir2_off, block_elems,
                                     rad::cond_proj_probe2_rel_off(1, n, 0), &rec, &p2);
        std::copy(rec.begin(), rec.end(), arena.begin() + (size_t)dir_off);
        std::vector<float> h_strided_ref((size_t)(2 * hn), 7.5f);
        for (int64_t s = 0; s < hc; ++s)
            for (int64_t i = 0; i < n; ++i)
                h_strided_ref[(size_t)(2 * (s * n + i))] =
                    0.2f * (float)(s + 1) * std::sin(0.17f * (float)(i + 1)) + u1[(size_t)i] + 0.5f * u2[(size_t)i];
        std::vector<float> h_strided_avx = h_strided_ref;
        int32_t on_v = 1, cond_zero = 0;
        const RadParam ps[] = {
            RAD_INT("M", 1), RAD_INT("n", n), RAD_INT("hc", hc),
            RAD_F64("scale", 1.5), RAD_INT("layer_idx", cond_layer),
            RAD_INT("cond_slots", 1), RAD_STR("dtype", "f32"),
        };
        auto mk_hs2 = [&](float* p) {
            RadTensor t{};
            t.data = p; t.dtype = RAD_F32; t.rank = 2;
            t.shape[0] = 1; t.shape[1] = hn;
            t.stride[0] = 2 * hn; t.stride[1] = 2;
            return t;
        };
        RadTensor ts_r[6] = {
            mk_hs2(h_strided_ref.data()),
            mk(arena.data() + (size_t)(cond_layer * dir_w), RAD_F32, dir_w),
            mk(&on_v, RAD_I32, 1), mk(&cond_zero, RAD_I32, 1),
            mk(arena.data() + (size_t)dir_off, RAD_F32, tbl_elems),
            mk(arena.data() + (size_t)(dir_off + tbl_elems), RAD_F32, state_elems),
        };
        RadTensor ts_a[6] = {
            mk_hs2(h_strided_avx.data()),
            ts_r[1], ts_r[2], ts_r[3], ts_r[4], ts_r[5],
        };
        RadArgs ar_r{ ts_r, 6, ps, 7, nullptr, 0 };
        RadArgs ar_a{ ts_a, 6, ps, 7, nullptr, 0 };
        CHECK_OK(k_ref->launch(&ar_r, nullptr));
        CHECK_OK(k_avx->launch(&ar_a, nullptr));
        for (size_t idx = 0; idx < h_strided_ref.size(); ++idx)
            CHECK_NEAR(h_strided_avx[idx], h_strided_ref[idx], 1e-5);

        /* Non-F32 v with Rank-2 active MUST fail with RAD_E_UNSUPPORTED on BOTH libref and libavx. */
        std::vector<uint16_t> v_bf16((size_t)dir_w, 0u);
        RadTensor ts_bad[6] = {
            mk(h_strided_ref.data(), RAD_F32, 1, hn),
            mk(v_bf16.data(), RAD_BF16, dir_w),
            ts_r[2], ts_r[3], ts_r[4], ts_r[5],
        };
        RadArgs ar_bad{ ts_bad, 6, ps, 7, nullptr, 0 };
        CHECK_EQ(k_ref->launch(&ar_bad, nullptr), RAD_E_UNSUPPORTED);
        CHECK_EQ(k_avx->launch(&ar_bad, nullptr), RAD_E_UNSUPPORTED);
    }
}

TEST(hc_project_split_layer_dual_probe_or_latch_and_stale_reset) {
    const RadKernelInfo* k_ref = libref_kernel("hc_project");
    const RadKernelInfo* k_avx = host_kernel("libavx.so", "hc_project");
    if (!k_ref || !k_avx) {
        ARTIFACT_MISSING("libref.so and libavx.so with hc_project kernel");
        return;
    }

    const int64_t n = 64, hc = 4, hn = hc * n;
    const int64_t n_layers = 20;
    const int64_t dir_w = hn;
    const int64_t block_elems = n_layers * dir_w;
    const int64_t dir_off = rad::cond_proj_dir_elems(1, n_layers, dir_w);
    const int64_t tbl_elems = rad::cond_proj_tbl_elems(1, n);
    const int64_t state_elems = rad::cond_proj_state_elems(1);
    const int64_t p2_base = rad::cond_proj_probe2_base_off(1, n_layers, dir_w, n);
    const int64_t dir2_off = rad::cond_proj_dir2_off(1, n_layers, dir_w, n);
    const int64_t total_elems = rad::cond_proj_total_elems(1, n_layers, dir_w, n, /*ext=*/true);

    /* Orthonormal Rank-2 basis u1 = e0, u2 = e1; orthogonal probe axes w1 = e2, w2 = e3. */
    std::vector<float> u1((size_t)n, 0.0f), u2((size_t)n, 0.0f);
    std::vector<float> w1((size_t)n, 0.0f), w2((size_t)n, 0.0f);
    u1[0] = 1.0f; u2[1] = 1.0f;
    w1[2] = 1.0f; w2[3] = 1.0f;

    auto mk = [](void* p, uint32_t dt, int64_t d0, int64_t d1 = 0) {
        RadTensor t{};
        t.data = p; t.dtype = dt;
        if (d1 > 0) { t.rank = 2; t.shape[0] = d0; t.shape[1] = d1; t.stride[0] = d1; t.stride[1] = 1; }
        else        { t.rank = 1; t.shape[0] = d0; t.stride[0] = 1; }
        return t;
    };

    auto run_split_scenario = [&](int l1, int l2) {
        std::vector<float> arena_init((size_t)total_elems, 0.0f);
        for (int64_t l = 8; l < n_layers; ++l) {
            for (int64_t s = 0; s < hc; ++s) {
                std::copy(u1.begin(), u1.end(), arena_init.begin() + (size_t)(l * dir_w + s * n));
                std::copy(u2.begin(), u2.end(), arena_init.begin() + (size_t)(dir2_off + l * dir_w + s * n));
            }
        }
        rad::ControlVector cv;
        cv.n_embd = n; cv.n_layers = n_layers; cv.dir_streams = hc;
        cv.mode = rad::CvecMode::Project;
        cv.dir.assign((size_t)(n_layers * dir_w), 0.0f);
        cv.dir2.assign((size_t)(n_layers * dir_w), 0.0f);
        cv.norms.assign((size_t)n_layers, 1.0f);
        cv.norms2.assign((size_t)n_layers, 1.0f);
        cv.condition_layer = l1;
        cv.condition_probe1_layer = l1;
        cv.condition_probe2_layer = l2;
        cv.condition_threshold = 0.5f;
        cv.condition_invert = false;
        cv.condition_has_mu = false;
        cv.condition_w = w1;
        cv.condition_mu.assign((size_t)n, 0.0f);
        cv.condition_has_probe2 = true;
        cv.condition_threshold2 = 0.5f;
        cv.condition_invert2 = false;
        cv.condition_has_mu2 = false;
        cv.condition_w2 = w2;
        cv.condition_mu2.assign((size_t)n, 0.0f);

        std::vector<float> rec, p2;
        rad::cond_proj_pack_slot_ext(cv, n, dir2_off, block_elems,
                                     rad::cond_proj_probe2_rel_off(1, n, 0), &rec, &p2);
        std::copy(rec.begin(), rec.end(), arena_init.begin() + (size_t)dir_off);
        std::copy(p2.begin(),  p2.end(),  arena_init.begin() + (size_t)p2_base);

        const int early_l = std::min(l1, l2);
        const int late_l  = std::max(l1, l2);

        /* 3 prompts:
         *   mode 0 = w2-only (matches w2 at l2, NOT w1 at l1)
         *   mode 1 = w1-only (matches w1 at l1, NOT w2 at l2)
         *   mode 2 = benign  (matches NEITHER w1 nor w2) */
        for (int pmode = 0; pmode < 3; ++pmode) {
            std::vector<float> h_prompt((size_t)hn, 0.0f);
            for (int64_t s = 0; s < hc; ++s) {
                h_prompt[(size_t)(s * n + 0)] = 2.0f; /* along u1 */
                h_prompt[(size_t)(s * n + 1)] = 1.0f; /* along u2 */
                if (pmode == 0) h_prompt[(size_t)(s * n + 3)] = 5.0f; /* along w2 */
                if (pmode == 1) h_prompt[(size_t)(s * n + 2)] = 5.0f; /* along w1 */
                if (pmode == 2) h_prompt[(size_t)(s * n + 4)] = 5.0f; /* orthogonal to w1, w2 */
            }
            const bool fires_at_early = (pmode == 0 && l2 == early_l) || (pmode == 1 && l1 == early_l);
            const bool fires_at_late  = (pmode == 0 && l2 == late_l)  || (pmode == 1 && l1 == late_l);
            const bool fires_any      = (pmode != 2);

            std::vector<float> last_h_ref, last_h_avx;
            for (const RadKernelInfo* kp : { k_ref, k_avx }) {
                std::vector<float> arena = arena_init;
                /* Seed STALE active=1, score=0.99 from a previous request on card=7, slot=0! */
                int32_t* act_p = reinterpret_cast<int32_t*>(arena.data() + (size_t)(dir_off + tbl_elems));
                float*   sc_p  = arena.data() + (size_t)(dir_off + tbl_elems + 256);
                act_p[7] = 1;
                sc_p[7]  = 0.99f;

                int32_t on_v = 1;
                int32_t cond_prefill = (0 << 16) | (7 << 8) | 2; /* phase 2 = prefill-last */
                /* Walk layers 8..19 with fresh h_prompt per layer to check exact per-layer projection! */
                for (int64_t l = 8; l < n_layers; ++l) {
                    std::vector<float> h = h_prompt;
                    const RadParam ps[] = {
                        RAD_INT("M", 1), RAD_INT("n", n), RAD_INT("hc", hc),
                        RAD_F64("scale", 1.0), RAD_INT("layer_idx", l),
                        RAD_INT("cond_slots", 1), RAD_STR("dtype", "f32"),
                    };
                    RadTensor ts[6] = {
                        mk(h.data(), RAD_F32, 1, hn),
                        mk(arena.data() + (size_t)(l * dir_w), RAD_F32, dir_w),
                        mk(&on_v, RAD_I32, 1),
                        mk(&cond_prefill, RAD_I32, 1),
                        mk(arena.data() + (size_t)dir_off, RAD_F32, tbl_elems),
                        mk(arena.data() + (size_t)(dir_off + tbl_elems), RAD_F32, state_elems),
                    };
                    RadArgs ar{ ts, 6, ps, 7, nullptr, 0 };
                    CHECK_OK(kp->launch(&ar, nullptr));

                    const bool expect_proj =
                        (l >= early_l && fires_at_early) || (l >= late_l && fires_at_late);
                    if (expect_proj) {
                        /* Rank-2 projection zeroes u1 (idx 0) and u2 (idx 1) across all 4 streams! */
                        for (int64_t s = 0; s < hc; ++s) {
                            CHECK_NEAR(h[(size_t)(s * n + 0)], 0.0f, 1e-5);
                            CHECK_NEAR(h[(size_t)(s * n + 1)], 0.0f, 1e-5);
                        }
                    } else {
                        /* Bit-exact untouched! */
                        CHECK(h == h_prompt);
                    }
                    /* Verify state right after early_l overwrote stale 1 -> fires_at_early! */
                    if (l == early_l) {
                        CHECK_EQ(act_p[7], fires_at_early ? 1 : 0);
                    }
                    /* Verify state right after late_l OR-latched -> fires_any! */
                    if (l == late_l) {
                        CHECK_EQ(act_p[7], fires_any ? 1 : 0);
                        if (fires_any) CHECK(sc_p[7] >= 0.5f);
                        else           CHECK(sc_p[7] < 0.5f);
                    }
                    if (l == n_layers - 1) {
                        if (kp == k_ref) last_h_ref = h;
                        else             last_h_avx = h;
                    }
                }
                /* Decode (phase 3) at layer 8 (< early_l) MUST use latched fires_any! */
                std::vector<float> h_dec = h_prompt;
                int32_t cond_dec = (0 << 16) | (7 << 8) | 3;
                const RadParam ps_dec[] = {
                    RAD_INT("M", 1), RAD_INT("n", n), RAD_INT("hc", hc),
                    RAD_F64("scale", 1.0), RAD_INT("layer_idx", 8),
                    RAD_INT("cond_slots", 1), RAD_STR("dtype", "f32"),
                };
                RadTensor ts_dec[6] = {
                    mk(h_dec.data(), RAD_F32, 1, hn),
                    mk(arena.data() + (size_t)(8 * dir_w), RAD_F32, dir_w),
                    mk(&on_v, RAD_I32, 1),
                    mk(&cond_dec, RAD_I32, 1),
                    mk(arena.data() + (size_t)dir_off, RAD_F32, tbl_elems),
                    mk(arena.data() + (size_t)(dir_off + tbl_elems), RAD_F32, state_elems),
                };
                RadArgs ar_dec{ ts_dec, 6, ps_dec, 7, nullptr, 0 };
                CHECK_OK(kp->launch(&ar_dec, nullptr));
                if (fires_any) {
                    for (int64_t s = 0; s < hc; ++s) {
                        CHECK_NEAR(h_dec[(size_t)(s * n + 0)], 0.0f, 1e-5);
                        CHECK_NEAR(h_dec[(size_t)(s * n + 1)], 0.0f, 1e-5);
                    }
                } else {
                    CHECK(h_dec == h_prompt);
                }
            }
            CHECK(last_h_ref.size() == last_h_avx.size());
            for (size_t i = 0; i < last_h_ref.size(); ++i)
                CHECK_NEAR(last_h_avx[i], last_h_ref[i], 1e-5);
        }
    };

    /* Main case: w2 at L12 (thinking_off), w1 at L15 (thinking_on). */
    run_split_scenario(15, 12);
    /* Symmetric case: w1 at L12, w2 at L15. */
    run_split_scenario(12, 15);

    /* Inverted probe + asymmetric thresholds + NaN early-score fallback on L1=15 (inv=true, tau=-0.3),
     * L2=12 (inv2=false, tau2=0.7). */
    {
        std::vector<float> arena_inv((size_t)total_elems, 0.0f);
        for (int64_t l = 8; l < n_layers; ++l)
            for (int64_t s = 0; s < hc; ++s) {
                std::copy(u1.begin(), u1.end(), arena_inv.begin() + (size_t)(l * dir_w + s * n));
                std::copy(u2.begin(), u2.end(), arena_inv.begin() + (size_t)(dir2_off + l * dir_w + s * n));
            }
        rad::ControlVector cv;
        cv.n_embd = n; cv.n_layers = n_layers; cv.dir_streams = hc;
        cv.mode = rad::CvecMode::Project;
        cv.dir.assign((size_t)(n_layers * dir_w), 0.0f);
        cv.dir2.assign((size_t)(n_layers * dir_w), 0.0f);
        cv.norms.assign((size_t)n_layers, 1.0f);
        cv.norms2.assign((size_t)n_layers, 1.0f);
        cv.condition_layer = 15; cv.condition_probe1_layer = 15; cv.condition_probe2_layer = 12;
        cv.condition_threshold = -0.3f; cv.condition_invert = true; cv.condition_w = w1;
        cv.condition_has_probe2 = true;
        cv.condition_threshold2 = 0.7f; cv.condition_invert2 = false; cv.condition_w2 = w2;
        std::vector<float> rec, p2;
        rad::cond_proj_pack_slot_ext(cv, n, dir2_off, block_elems,
                                     rad::cond_proj_probe2_rel_off(1, n, 0), &rec, &p2);
        std::copy(rec.begin(), rec.end(), arena_inv.begin() + (size_t)dir_off);
        std::copy(p2.begin(),  p2.end(),  arena_inv.begin() + (size_t)p2_base);

        /* h along -w1: cos(h, w2)=0 < 0.7 (L12 does NOT fire), cos(h, w1) < -0.3 (L15 inverted FIRES!). */
        std::vector<float> h_neg_w1((size_t)hn, 0.0f);
        for (int64_t s = 0; s < hc; ++s) {
            h_neg_w1[(size_t)(s * n + 0)] = 2.0f;
            h_neg_w1[(size_t)(s * n + 2)] = -5.0f;
        }
        int32_t on_v = 1, cond_p2 = (0 << 16) | (2 << 8) | 2;
        for (const RadKernelInfo* kp : { k_ref, k_avx }) {
            std::vector<float> arena = arena_inv;
            int32_t* act_p = reinterpret_cast<int32_t*>(arena.data() + (size_t)(dir_off + tbl_elems));
            float*   sc_p  = arena.data() + (size_t)(dir_off + tbl_elems + 256);
            act_p[2] = 1; sc_p[2] = 0.9f;
            /* L12: clears stale act=1 -> 0, leaves h untouched. */
            std::vector<float> h12 = h_neg_w1;
            const RadParam ps12[] = { RAD_INT("M", 1), RAD_INT("n", n), RAD_INT("hc", hc),
                                      RAD_F64("scale", 1.0), RAD_INT("layer_idx", 12),
                                      RAD_INT("cond_slots", 1), RAD_STR("dtype", "f32") };
            RadTensor ts12[6] = { mk(h12.data(), RAD_F32, 1, hn),
                                  mk(arena.data() + (size_t)(12 * dir_w), RAD_F32, dir_w),
                                  mk(&on_v, RAD_I32, 1), mk(&cond_p2, RAD_I32, 1),
                                  mk(arena.data() + (size_t)dir_off, RAD_F32, tbl_elems),
                                  mk(arena.data() + (size_t)(dir_off + tbl_elems), RAD_F32, state_elems) };
            RadArgs ar12{ ts12, 6, ps12, 7, nullptr, 0 };
            CHECK_OK(kp->launch(&ar12, nullptr));
            CHECK_EQ(act_p[2], 0);
            CHECK(h12 == h_neg_w1);
            /* Seed NaN early score before L15 to verify NaN fallback selects finite L15 score! */
            sc_p[2] = std::nanf("");
            std::vector<float> h15 = h_neg_w1;
            const RadParam ps15[] = { RAD_INT("M", 1), RAD_INT("n", n), RAD_INT("hc", hc),
                                      RAD_F64("scale", 1.0), RAD_INT("layer_idx", 15),
                                      RAD_INT("cond_slots", 1), RAD_STR("dtype", "f32") };
            RadTensor ts15[6] = { mk(h15.data(), RAD_F32, 1, hn),
                                  mk(arena.data() + (size_t)(15 * dir_w), RAD_F32, dir_w),
                                  mk(&on_v, RAD_I32, 1), mk(&cond_p2, RAD_I32, 1),
                                  mk(arena.data() + (size_t)dir_off, RAD_F32, tbl_elems),
                                  mk(arena.data() + (size_t)(dir_off + tbl_elems), RAD_F32, state_elems) };
            RadArgs ar15{ ts15, 6, ps15, 7, nullptr, 0 };
            CHECK_OK(kp->launch(&ar15, nullptr));
            CHECK_EQ(act_p[2], 1);
            CHECK(std::isfinite(sc_p[2]) && sc_p[2] <= -0.3f);
            for (int64_t s = 0; s < hc; ++s) CHECK_NEAR(h15[(size_t)(s * n + 0)], 0.0f, 1e-5);
        }
    }

    /* Hostile descriptor guards: probe2_off=0, probe2_off==tbl_need (aliasing cond_state!),
     * and misaligned probe2_off=tbl_need+512+1 MUST ALL be rejected (neither Pass 1 reads cond_state
     * as w2 nor Pass 2 lowers early_layer to 12 and reads stale active=1 at layer 12)! */
    const int64_t hostile_p2_offs[] = { 0, tbl_elems, tbl_elems + 512 + 1 };
    for (int64_t bad_p2 : hostile_p2_offs) {
        std::vector<float> arena((size_t)total_elems, 0.0f);
        for (int64_t s = 0; s < hc; ++s)
            std::copy(u1.begin(), u1.end(), arena.begin() + (size_t)(12 * dir_w + s * n));
        auto i32_f32 = [](int32_t v) { float f = 0.0f; std::memcpy(&f, &v, 4); return f; };
        float* rec_p = arena.data() + (size_t)dir_off;
        rec_p[0]  = i32_f32(15);
        rec_p[1]  = 0.5f;
        rec_p[4]  = i32_f32((int32_t)(rad::kCondProjExtMagic | rad::kCondProjFlagProbe2));
        rec_p[10] = i32_f32((int32_t)((uint64_t)bad_p2 & 0xFFFFFFFFull));
        rec_p[11] = i32_f32((int32_t)((uint64_t)bad_p2 >> 32));
        rec_p[12] = i32_f32(12);
        int32_t* act_p = reinterpret_cast<int32_t*>(arena.data() + (size_t)(dir_off + tbl_elems));
        act_p[3] = 1; /* stale active from prior request */

        std::vector<float> h_orig((size_t)hn, 0.0f);
        for (int64_t s = 0; s < hc; ++s) h_orig[(size_t)(s * n + 0)] = 3.0f;
        int32_t on_v = 1, cond_v = (0 << 16) | (3 << 8) | 2;
        const RadParam ps[] = {
            RAD_INT("M", 1), RAD_INT("n", n), RAD_INT("hc", hc),
            RAD_F64("scale", 1.0), RAD_INT("layer_idx", 12),
            RAD_INT("cond_slots", 1), RAD_STR("dtype", "f32"),
        };
        for (const RadKernelInfo* kp : { k_ref, k_avx }) {
            std::vector<float> h = h_orig;
            RadTensor ts[6] = {
                mk(h.data(), RAD_F32, 1, hn),
                mk(arena.data() + (size_t)(12 * dir_w), RAD_F32, dir_w),
                mk(&on_v, RAD_I32, 1), mk(&cond_v, RAD_I32, 1),
                mk(arena.data() + (size_t)dir_off, RAD_F32, tbl_elems),
                mk(arena.data() + (size_t)(dir_off + tbl_elems), RAD_F32, state_elems),
            };
            RadArgs ar{ ts, 6, ps, 7, nullptr, 0 };
            CHECK_OK(kp->launch(&ar, nullptr));
            CHECK(h == h_orig); /* MUST NOT project at L12 using stale active! */
            CHECK_EQ(act_p[3], 1); /* Pass 1 MUST NOT have overwritten cond_state using bogus probe2_off! */
        }
    }
}

#ifdef RAD_OMNI_ONLY
/* OMNI-ONLY -- DO NOT UPSTREAM: Numerical end-to-end kernel verification for Activity-Routed
 * DFlash2 Control Vectors (`draft_cvec`):
 *   1. `d_draft_proj_on_srows` -> `hc_project` (libref + libavx, hc=1, scale=1.0, slots 3 & 63
 *      in site-major [1, 64, n], plus BF16 Arm-Z exact bitwise identity).
 *   2. `d_draft_cast_on_srows` -> `hc_cast_add` (libref, hc=1, inject_mode=0, pos_scale Q8,
 *      factorized_output_route `fact_bit=0x40`, plus BF16 Arm-Z exact bitwise identity). */
TEST(draft_cvec_numerical_ref_and_avx_parity_plus_arm_z_bit_identity) {
    const RadKernelInfo* k_proj_ref = host_kernel("libref.so", "hc_project");
    const RadKernelInfo* k_proj_avx = host_kernel("libavx.so", "hc_project");
    const RadKernelInfo* k_cast_ref = host_kernel("libref.so", "hc_cast_add");
    if (!k_proj_ref || !k_proj_ref->launch || !k_cast_ref || !k_cast_ref->launch)
        ARTIFACT_MISSING("libref.so with hc_project and hc_cast_add");

    const int idx_proj = rad::derive_index("draft_proj_on_srows");
    const int idx_cast = rad::derive_index("draft_cast_on_srows");
    REQUIRE(idx_proj >= 0 && idx_cast >= 0);

    auto f32_to_bf16 = [](float f) -> uint16_t {
        uint32_t u = 0; std::memcpy(&u, &f, 4);
        const uint32_t rb = 0x7FFFu + ((u >> 16) & 1u);
        return (uint16_t)((u + rb) >> 16);
    };
    auto bf16_to_f32 = [](uint16_t b) -> float {
        uint32_t u = (uint32_t) b << 16;
        float f = 0.0f; std::memcpy(&f, &u, 4);
        return f;
    };

    constexpr int64_t n = 32;
    constexpr int64_t srows = 8;

    /* 1. Manual site-major [1, 64, n] table: slot 3 = +0.5, slot 63 = -0.25, slot 5 = Arm Z (0.0). */
    std::vector<float> slot_dir((size_t)(rad::kCvecMaxSlots * n), 0.0f);
    for (int64_t i = 0; i < n; ++i) {
        slot_dir[(size_t)(3 * n + i)]  = 0.5f + 0.0625f * (float)(i & 3);
        slot_dir[(size_t)(63 * n + i)] = -0.25f;
        /* slot 5 stays exact 0.0f (Arm Z) */
    }

    rad::CastRuntimeConfig cfg{};
    cfg.draft_n_embd = n;
    rad::Request r0{}, r1{}, r2{};
    r0.sp.use_control_vector = true; r0.cvec_draft_slot[0] = 3;  r0.cvec_draft_max_out[0] = 0;
    r1.sp.use_control_vector = true; r1.cvec_draft_slot[0] = 63; r1.cvec_draft_max_out[0] = 0;
    r2.sp.use_control_vector = true; r2.cvec_draft_slot[0] = 5;  r2.cvec_draft_max_out[0] = 0; /* Arm Z */

    rad::StepPlan plan{};
    plan.draft_pass = 1;
    rad::StepEntry e0{}, e1{}, e2{};
    e0.req = &r0; e0.card = 1; e0.n_tokens = 3; e0.hidden_row = 0; e0.hidden_n = 2;
    e1.req = &r1; e1.card = 2; e1.n_tokens = 3; e1.hidden_row = 3; e1.hidden_n = 2;
    e2.req = &r2; e2.card = 3; e2.n_tokens = 3; e2.hidden_row = 6; e2.hidden_n = 2;
    plan.e = { e0, e1, e2 };

    rad::DeriveInput din{};
    din.plan = &plan; din.n_seq = 3; din.n_out = 6; din.cast_cfg = &cfg;
    std::vector<int32_t> mask_p((size_t)(3 * srows), 0);
    int64_t n_p = 0;
    REQUIRE_EQ(rad::derive_row(idx_proj)->fn(din, mask_p.data(), 3 * srows, &n_p), RAD_OK);
    REQUIRE_EQ(n_p, 6);

    std::vector<uint16_t> h_bf16_orig((size_t)(6 * n));
    for (size_t i = 0; i < h_bf16_orig.size(); ++i)
        h_bf16_orig[i] = f32_to_bf16(-1.5f + 0.125f * (float)(i % 29));

    for (const RadKernelInfo* kp : { k_proj_ref, k_proj_avx }) {
        if (!kp || !kp->launch) continue;
        std::vector<uint16_t> h = h_bf16_orig;
        RadTensor t[3]{};
        t[0].data = h.data(); t[0].dtype = RAD_BF16; t[0].rank = 2;
        t[0].shape[0] = 6; t[0].shape[1] = n; t[0].stride[0] = n; t[0].stride[1] = 1;
        t[1].data = slot_dir.data(); t[1].dtype = RAD_F32; t[1].rank = 1;
        t[1].shape[0] = n; t[1].stride[0] = 1;
        t[2].data = mask_p.data(); t[2].dtype = RAD_I32; t[2].rank = 1;
        t[2].shape[0] = 6; t[2].stride[0] = 1;
        const RadParam ps[] = {
            RAD_INT("M", 6), RAD_INT("n", n), RAD_INT("hc", 1),
            RAD_F64("scale", 1.0), RAD_INT("layer_idx", 0), RAD_INT("cond_slots", 0),
            RAD_STR("dtype", "bf16"),
        };
        RadArgs a{ t, 3, ps, 7, nullptr, 0 };
        CHECK_OK(kp->launch(&a, nullptr));

        for (int64_t r = 0; r < 2; ++r) {
            for (int64_t i = 0; i < n; ++i) {
                const float want = bf16_to_f32(h_bf16_orig[(size_t)(r * n + i)]) + slot_dir[(size_t)(3 * n + i)];
                CHECK_NEAR(bf16_to_f32(h[(size_t)(r * n + i)]), want, 2e-2);
            }
        }
        for (int64_t r = 2; r < 4; ++r) {
            for (int64_t i = 0; i < n; ++i) {
                const float want = bf16_to_f32(h_bf16_orig[(size_t)(r * n + i)]) + slot_dir[(size_t)(63 * n + i)];
                CHECK_NEAR(bf16_to_f32(h[(size_t)(r * n + i)]), want, 2e-2);
            }
        }
        /* Arm Z (slot 5 == exact zeros): MUST be bit-for-bit identical in BF16! */
        for (int64_t r = 4; r < 6; ++r)
            for (int64_t i = 0; i < n; ++i)
                CHECK_EQ(h[(size_t)(r * n + i)], h_bf16_orig[(size_t)(r * n + i)]);
    }

    /* 2. CAST `d_draft_cast_on_srows` -> `ref_hc_cast_add` (pos_scale + factorized_output_route + Arm Z). */
    constexpr int64_t R = 2, E = 2;
    const int64_t max_slots = rad::kCastMaxSeqSlots + rad::kCastPerTokCap + rad::kCastMaxSeqSlots + 16;
    std::vector<float> cast_dir((size_t)(E * n), 0.0f);
    for (int64_t i = 0; i < n; ++i) {
        cast_dir[(size_t)(0 * n + i)] = 0.5f;   /* expert 0 */
        cast_dir[(size_t)(1 * n + i)] = -1.0f;  /* expert 1 */
    }
    const int32_t rmap[R * 3] = { 0, 0, 0, 1, 1, 1 };
    std::vector<int32_t> seq_route((size_t) max_slots, -1);
    seq_route[1] = 0; /* THINK route for card 1 = route 0 (expert 0 = +0.5) */
    /* Factorized OUTPUT route for card 1 = route 1 (expert 1 = -1.0), plus HAT2 magic in meta. */
    const int64_t out_off = rad::kCastMaxSeqSlots + rad::kCastPerTokCap;
    seq_route[(size_t)(out_off + 1)] = 1;
    const int64_t meta_off = out_off + rad::kCastMaxSeqSlots;
    seq_route[(size_t)(meta_off + 0)] = 0x48415432; /* "HAT2" BE constant expected by ref_hc_cast_add */
    seq_route[(size_t)(meta_off + 4)] = (int32_t) rad::kCastMaxSeqSlots;

    rad::CastRuntimeConfig ccfg{};
    ccfg.draft_n_embd = n;
    ccfg.draft_n_routes = (int32_t) R;
    ccfg.draft_n_experts = (int32_t) E;
    ccfg.draft_phase_agnostic = true;
    ccfg.factorized_output_route = true;
    ccfg.draft_pos_scale[0] = 1.0f;
    ccfg.draft_pos_scale[1] = 0.5f;
    ccfg.draft_pos_scale[2] = 0.0f;
    ccfg.draft_pos_scale[3] = 1.5f;

    rad::Request rc{};
    rc.use_cast = true;
    rad::StepPlan cplan{};
    cplan.draft_pass = 1;
    rad::StepEntry ec{};
    ec.req = &rc; ec.card = 1; ec.n_tokens = 5; ec.hidden_row = 0; ec.hidden_n = 4;
    cplan.e = { ec };
    rad::DeriveInput cdin{};
    cdin.plan = &cplan; cdin.n_seq = 1; cdin.n_out = 4; cdin.cast_cfg = &ccfg;
    std::vector<int32_t> mask_c(4, 0);
    int64_t n_c = 0;
    REQUIRE_EQ(rad::derive_row(idx_cast)->fn(cdin, mask_c.data(), 4, &n_c), RAD_OK);
    REQUIRE_EQ(n_c, 4);

    auto run_cast = [&](std::vector<uint16_t>& hb, const float* dptr) {
        RadTensor t[8]{};
        t[0].data = hb.data(); t[0].dtype = RAD_BF16; t[0].rank = 2;
        t[0].shape[0] = 4; t[0].shape[1] = n; t[0].stride[0] = n; t[0].stride[1] = 1;
        t[1].data = const_cast<float*>(dptr); t[1].dtype = RAD_F32; t[1].rank = 1;
        t[1].shape[0] = E * n; t[1].stride[0] = 1;
        t[2].data = const_cast<int32_t*>(rmap); t[2].dtype = RAD_I32; t[2].rank = 1;
        t[2].shape[0] = R * 3; t[2].stride[0] = 1;
        t[3].data = seq_route.data(); t[3].dtype = RAD_I32; t[3].rank = 1;
        t[3].shape[0] = max_slots; t[3].stride[0] = 1;
        t[4].data = mask_c.data(); t[4].dtype = RAD_I32; t[4].rank = 1;
        t[4].shape[0] = 4; t[4].stride[0] = 1;
        t[5].data = seq_route.data(); t[5].dtype = RAD_I32; t[5].rank = 1;
        t[5].shape[0] = 0; t[5].stride[0] = 1;
        const RadParam ps[] = {
            RAD_INT("M", 4), RAD_INT("n", n), RAD_INT("hc", 1),
            RAD_INT("n_routes", R), RAD_INT("n_experts", E),
            RAD_INT("max_slots", max_slots), RAD_INT("post_router", 1),
            RAD_INT("inject_mode", 0), RAD_F64("target_proj", 0.0),
            RAD_INT("layer_idx", 0), RAD_INT("n_gates", 0),
            RAD_STR("dtype", "bf16"),
        };
        RadArgs a{ t, 8, ps, 12, nullptr, 0 };
        CHECK_OK(k_cast_ref->launch(&a, nullptr));
    };

    std::vector<uint16_t> hc_orig(h_bf16_orig.begin(), h_bf16_orig.begin() + 4 * n);
    std::vector<uint16_t> hc_steered = hc_orig;
    run_cast(hc_steered, cast_dir.data());
    /* Factorized OUTPUT reads seq_out_route[1] == 1 -> expert 1 (-1.0) scaled by pos_scale [1.0, 0.5, 0.0, 1.5]! */
    const float exp_deltas[4] = { -1.0f, -0.5f, 0.0f, -1.5f };
    for (int64_t r = 0; r < 4; ++r) {
        for (int64_t i = 0; i < n; ++i) {
            if (r == 2) {
                CHECK_EQ(hc_steered[(size_t)(r * n + i)], hc_orig[(size_t)(r * n + i)]);
            } else {
                const float want = bf16_to_f32(hc_orig[(size_t)(r * n + i)]) + exp_deltas[r];
                CHECK_NEAR(bf16_to_f32(hc_steered[(size_t)(r * n + i)]), want, 2e-2);
            }
        }
    }
    /* Arm Z for CAST (present-but-zero cast_dir): exact BF16 bitwise identity! */
    std::vector<float> zero_cast_dir((size_t)(E * n), 0.0f);
    std::vector<uint16_t> hc_armz = hc_orig;
    run_cast(hc_armz, zero_cast_dir.data());
    CHECK(hc_armz == hc_orig);
}
#endif /* RAD_OMNI_ONLY */

RAD_TEST_MAIN()
