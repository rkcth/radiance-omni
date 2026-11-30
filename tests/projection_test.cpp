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

#include "../arch/common/rad_arch.h"

#include <cmath>
#include <cstring>
#include <dlfcn.h>
#include <limits>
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
    static int (*count)(void) = nullptr;
    static const RadKernelInfo* (*at)(int) = nullptr;
    if (!count) {
        std::vector<std::string> paths;
        const std::string home = ::home();
        paths.push_back(home + "/kernels/libref.so");
        paths.push_back("build/radiance_home/kernels/libref.so");
        paths.push_back("./libref.so");
        for (const std::string& p : paths) {
            void* h = dlopen(p.c_str(), RTLD_NOW | RTLD_LOCAL);
            if (!h) continue;
            count = (int (*)(void)) dlsym(h, "rad_kernel_count");
            at = (const RadKernelInfo* (*)(int)) dlsym(h, "rad_kernel_at");
            if (count && at) break;
            count = nullptr;
            at = nullptr;
        }
        if (!count) return nullptr;
    }
    for (int i = 0; i < count(); ++i) {
        const RadKernelInfo* k = at(i);
        if (k && k->op && std::strcmp(k->op, op) == 0) return k;
    }
    return nullptr;
}

/* A kernel row of a host library, by the library's file name; null when it was not built. */
const RadKernelInfo* host_kernel(const char* lib, const char* op) {
    void* h = dlopen((::home() + "/kernels/" + lib).c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!h) return nullptr;
    auto count = (int (*)(void)) dlsym(h, "rad_kernel_count");
    auto at = (const RadKernelInfo* (*)(int)) dlsym(h, "rad_kernel_at");
    if (!count || !at) return nullptr;
    for (int i = 0; i < count(); ++i) {
        const RadKernelInfo* k = at(i);
        if (k && k->op && std::strcmp(k->op, op) == 0) return k;
    }
    return nullptr;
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

    std::vector<int32_t> trace_a, trace_b;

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
    da.cast_cfg = &cfg_a; da.cast_trace_slots = &trace_a;

    DeriveInput db = da;
    db.cast_cfg = &cfg_b; db.cast_trace_slots = &trace_b;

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
    ddef.cast_trace_slots = nullptr;
    CHECK_OK(row->fn(ddef, out_a, 2, &n_out));
    CHECK_EQ(out_a[0] & 0xF, 4);
    CHECK_EQ(out_a[0] & 0x10, 0);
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

RAD_TEST_MAIN()
