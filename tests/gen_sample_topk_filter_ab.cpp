/* gen_sample_topk_filter_ab -- libgeneric's sample_topk, radix select against filtered select, byte
 * for byte, and both against the word oracle. Needs a card.
 *
 *   gen_sample_topk_filter_ab <libgeneric.so> [<case-name substring>] [--reps N]
 *
 * The select is chosen by RADIANCE_SAMPLE_TOPK_FILTER, which the library reads once (the first
 * gen_sample_topk call). So the test copies the library to a temporary file and opens both: the
 * copy is called first with the variable set to 0 (the radix path, "old"), the original with it set
 * to 2 (the filtered path with its diagnostic counters, "new"). gen_sample_topk_filter_state then
 * proves which select each copy runs (old: mode 0 and no filtered rows; new: mode 2 and exactly
 * one filtered row per row with k >= 2 that is not greedy) and that the filtered path's guards
 * never sent a row back to the radix path -- the rerun would keep the bytes right and hide the bug,
 * so a nonzero fallback count fails the case. Each case fills every output plane with a poison pattern, runs
 * both, and requires cand_idx, cand_val and the pairs plane identical byte for byte -- the holes
 * past k included -- and identical to the oracle: the k largest words fkey(logit) << 32 | ~id,
 * descending, i.e. value descending by the float's bits (positive NaN above +infinity, +0.0 above
 * -0.0) and the lower id first on a tie (sample_topk_filter_cases.h).
 *
 * Shapes: M in {1, 8, 16, 64}; n_vocab 248320 (Inkling) and 124160 (a TP=2 shard); a 1024-wide
 * candidate buffer (the engine's), plus a 4096-wide one at k=4096 (the id buffer's zero-capacity
 * corner); top_k in {1, 2, 5, 20, 64, 1024, 0 (= the width)}, set per row, so one launch mixes
 * them; rows cycle through every pattern, one greedy row a multi-row case. The adversarial rows are
 * the host model's: all-equal, mass ties at the k-th value, ULP-close, -0.0/+0.0, GBNF -infinity
 * masks with fewer and more live logits than k, an all -infinity row, NaN (both signs, signalling
 * payloads), +infinity in more than k columns. A pitched/unaligned/vocab_off case covers the scalar
 * row walk and the pairs offset.
 *
 * Timing: hipEvent over --reps (default 50) back-to-back calls per library per case; a wall-clock
 * comparison of the op, not of a step (rocprof the served step for that).
 *
 * Exit: 0 pass, 1 a mismatch, 77 no card. */
#include "device_test_util.h"
#include "plugin_loader.h"
#include "rad_sample.h"
#include "sample_topk_filter_cases.h"

#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using namespace topk_filter;

namespace {

void hip_check(hipError_t s, const char* what) { rad_devtest::hipcheck(s, what); }

using TopkFn = int (*)(long lg, long params, long ci, long cv, long pairs, int M, int n_vocab,
                       int n_cand, long long lg_ld, long long ci_ld, long long cv_ld,
                       long long pairs_ld, int vocab_off, long stream);

using StateFn = int (*)(int* mode, unsigned* rows, unsigned* fallbacks, int reset);

struct Lib {
    KernelPlugin plug;
    TopkFn topk = nullptr;
    StateFn state = nullptr;
    bool load(const char* path) {
        if (!plug.open_raw(path)) { std::fprintf(stderr, "dlopen %s: %s\n", path, dlerror()); return false; }
        topk = plug.sym<TopkFn>("gen_sample_topk");
        if (!topk) { std::fprintf(stderr, "%s does not export gen_sample_topk\n", path); return false; }
        state = plug.sym<StateFn>("gen_sample_topk_filter_state");
        if (!state) { std::fprintf(stderr, "%s does not export gen_sample_topk_filter_state\n", path); return false; }
        return true;
    }
};

struct Case {
    std::string name;
    int M;
    uint32_t n_vocab;
    uint32_t n_cand;
    std::vector<int32_t> top_k;   /* per row, cycled */
    int pat0;                     /* row r takes pattern (pat0 + r) % P_COUNT */
    bool greedy_row;              /* row 1 greedy (M > 1) */
    long long lg_extra = 0, cand_extra = 0, base_off = 0;
    int vocab_off = 0;
};

long g_pass = 0, g_fail = 0;

/* A library's latched mode and counters (reset after reading) against what the case expects. */
bool check_state(const Lib& l, const std::string& tag, int want_mode, long want_rows) {
    int mode = -1;
    unsigned rows = 0, fb = 0;
    if (l.state(&mode, &rows, &fb, 1) != 0) {
        ++g_fail;
        std::fprintf(stderr, "FAIL %s: gen_sample_topk_filter_state failed\n", tag.c_str());
        return false;
    }
    bool ok = mode == want_mode && fb == 0 && (want_rows < 0 || (long)rows == want_rows);
    if (ok) { ++g_pass; return true; }
    ++g_fail;
    std::fprintf(stderr, "FAIL %s: mode %d (want %d), filtered rows %u (want %ld), guard fallbacks %u (want 0)\n",
                 tag.c_str(), mode, want_mode, rows, want_rows, fb);
    return false;
}
int g_reps = 50;

bool same(const char* what, const std::string& cs, const void* a, const void* b, size_t n) {
    if (std::memcmp(a, b, n) == 0) { ++g_pass; return true; }
    ++g_fail;
    size_t at = 0;
    while (((const uint8_t*)a)[at] == ((const uint8_t*)b)[at]) ++at;
    std::fprintf(stderr, "FAIL %s: %s differs at byte %zu of %zu\n", cs.c_str(), what, at, n);
    return false;
}

void run_case(const Case& cs, const Lib& oldl, const Lib& newl) {
    const int M = cs.M;
    const uint32_t NV = cs.n_vocab, NC = cs.n_cand;
    const long long lg_ld = NV + cs.lg_extra, ci_ld = NC + cs.cand_extra, cv_ld = ci_ld;
    const long long pr_ld = 2LL * NC + cs.cand_extra;

    std::vector<float> lg((size_t)M * lg_ld + cs.base_off, -12345.0f);
    std::vector<RadSampleParams> sp((size_t)M);
    std::memset(sp.data(), 0, sp.size() * sizeof(RadSampleParams));
    std::vector<uint32_t> keff((size_t)M);
    std::vector<int> pats((size_t)M);
    for (int r = 0; r < M; ++r) {
        const int32_t tk = cs.top_k[(size_t)r % cs.top_k.size()];
        uint32_t k = tk > 0 ? (uint32_t)tk : NC;
        if (k > NC) k = NC;
        if (k > NV) k = NV;                       /* the kernel's clamp */
        keff[r] = k;
        sp[r].top_k = tk;
        sp[r].temp = 1.0f;
        if (cs.greedy_row && M > 1 && r == 1) sp[r].flags = RAD_SP_GREEDY;
        pats[r] = (cs.pat0 + r) % P_COUNT;
        std::vector<float> row(NV);
        fill(row, pats[r], 0xC0FFEEull * (uint64_t)(r + 1) ^ (uint64_t)NV ^ ((uint64_t)k << 20), k);
        std::copy(row.begin(), row.end(), lg.begin() + cs.base_off + (size_t)r * lg_ld);
    }

    const size_t ci_n = (size_t)M * ci_ld, pr_n = (size_t)M * pr_ld;
    float* d_lg = nullptr; RadSampleParams* d_sp = nullptr;
    int32_t* d_ci[2]; float* d_cv[2]; int32_t* d_pp[2];
    hip_check(hipMalloc(&d_lg, lg.size() * 4), "malloc lg");
    hip_check(hipMalloc(&d_sp, sp.size() * sizeof(RadSampleParams)), "malloc sp");
    for (int w = 0; w < 2; ++w) {
        hip_check(hipMalloc(&d_ci[w], ci_n * 4), "malloc ci");
        hip_check(hipMalloc(&d_cv[w], ci_n * 4), "malloc cv");
        hip_check(hipMalloc(&d_pp[w], pr_n * 4), "malloc pairs");
        hip_check(hipMemset(d_ci[w], 0x5a, ci_n * 4), "poison ci");
        hip_check(hipMemset(d_cv[w], 0xa5, ci_n * 4), "poison cv");
        hip_check(hipMemset(d_pp[w], 0x5a, pr_n * 4), "poison pairs");
    }
    hip_check(hipMemcpy(d_lg, lg.data(), lg.size() * 4, hipMemcpyHostToDevice), "h2d lg");
    hip_check(hipMemcpy(d_sp, sp.data(), sp.size() * sizeof(RadSampleParams), hipMemcpyHostToDevice),
              "h2d sp");
    const long lg_addr = (long)(uintptr_t)(d_lg + cs.base_off);
    auto call = [&](const Lib& l, int w) {
        return l.topk(lg_addr, (long)(uintptr_t)d_sp, (long)(uintptr_t)d_ci[w], (long)(uintptr_t)d_cv[w],
                      (long)(uintptr_t)d_pp[w], M, (int)NV, (int)NC, lg_ld, ci_ld, cv_ld, pr_ld,
                      cs.vocab_off, 0);
    };
    long filtered_rows = 0;   /* rows the new library must send down the filtered path */
    for (int r = 0; r < M; ++r)
        if (keff[r] >= 2 && !(sp[r].flags & RAD_SP_GREEDY)) ++filtered_rows;
    int rc0 = call(oldl, 0), rc1 = call(newl, 1);
    hip_check(hipDeviceSynchronize(), "sync");
    bool ok = check_state(oldl, cs.name + " [old state]", 0, 0);
    ok &= check_state(newl, cs.name + " [new state]", 2, filtered_rows);
    if (rc0 || rc1) {
        ++g_fail;
        std::fprintf(stderr, "FAIL %s: rc old %d new %d\n", cs.name.c_str(), rc0, rc1);
    }
    std::vector<int32_t> ci[2], pp[2];
    std::vector<float> cv[2];
    for (int w = 0; w < 2; ++w) {
        ci[w].resize(ci_n); cv[w].resize(ci_n); pp[w].resize(pr_n);
        hip_check(hipMemcpy(ci[w].data(), d_ci[w], ci_n * 4, hipMemcpyDeviceToHost), "d2h ci");
        hip_check(hipMemcpy(cv[w].data(), d_cv[w], ci_n * 4, hipMemcpyDeviceToHost), "d2h cv");
        hip_check(hipMemcpy(pp[w].data(), d_pp[w], pr_n * 4, hipMemcpyDeviceToHost), "d2h pairs");
    }
    /* old == new over the whole planes, pitch padding included (neither may write it) */
    ok &= same("cand_idx old/new", cs.name, ci[0].data(), ci[1].data(), ci_n * 4);
    ok &= same("cand_val old/new", cs.name, cv[0].data(), cv[1].data(), ci_n * 4);
    ok &= same("pairs old/new", cs.name, pp[0].data(), pp[1].data(), pr_n * 4);

    /* both == the oracle, row by row over the n_cand extent */
    for (int r = 0; r < M; ++r) {
        const float* row = lg.data() + cs.base_off + (size_t)r * lg_ld;
        std::vector<int32_t> eci(NC, -1), epp(2 * NC, -1);
        std::vector<float> ecv(NC, -INFINITY);
        for (uint32_t c = 0; c < NC; ++c) epp[2 * c + 1] = (int32_t)0xff800000u;
        if (!(sp[r].flags & RAD_SP_GREEDY)) {
            const std::vector<uint64_t> w = oracle_words(row, NV, keff[r]);
            for (size_t c = 0; c < w.size(); ++c) {
                const uint32_t id = ~(uint32_t)(w[c] & 0xffffffffu);
                eci[c] = (int32_t)id;
                ecv[c] = row[id];
                epp[2 * c] = (int32_t)(id + (uint32_t)cs.vocab_off);
                std::memcpy(&epp[2 * c + 1], &row[id], 4);
            }
        }
        for (int w = 0; w < 2; ++w) {
            const std::string tag = cs.name + (w ? " [new]" : " [old]") + " row " + std::to_string(r) +
                                    " " + pattern_name(pats[r]) + " k=" + std::to_string(keff[r]);
            ok &= same("cand_idx/oracle", tag, ci[w].data() + (size_t)r * ci_ld, eci.data(), NC * 4);
            ok &= same("cand_val/oracle", tag, cv[w].data() + (size_t)r * cv_ld, ecv.data(), NC * 4);
            ok &= same("pairs/oracle", tag, pp[w].data() + (size_t)r * pr_ld, epp.data(), 2 * NC * 4);
        }
    }

    auto time_it = [&](const Lib& l, int w) {
        hipEvent_t a, b;
        hip_check(hipEventCreate(&a), "event");
        hip_check(hipEventCreate(&b), "event");
        for (int i = 0; i < 5; ++i) call(l, w);
        hip_check(hipEventRecord(a), "record");
        for (int i = 0; i < g_reps; ++i) call(l, w);
        hip_check(hipEventRecord(b), "record");
        hip_check(hipEventSynchronize(b), "sync");
        float ms = 0;
        hip_check(hipEventElapsedTime(&ms, a, b), "elapsed");
        hip_check(hipEventDestroy(a), "destroy");
        hip_check(hipEventDestroy(b), "destroy");
        return 1000.0 * ms / g_reps;
    };
    const double us_old = time_it(oldl, 0), us_new = time_it(newl, 1);
    /* the timed calls too: no guard may have fired in any of them */
    ok &= check_state(newl, cs.name + " [new state, timed]", 2, -1);
    std::printf("%-44s M=%-2d V=%-6u cand=%-4u | old %8.2f us | new %8.2f us | %5.2fx %s\n",
                cs.name.c_str(), M, NV, NC, us_old, us_new, us_new > 0 ? us_old / us_new : 0.0,
                ok ? "ok" : "MISMATCH");
    std::fflush(stdout);

    hip_check(hipFree(d_lg), "free");
    hip_check(hipFree(d_sp), "free");
    for (int w = 0; w < 2; ++w) {
        hip_check(hipFree(d_ci[w]), "free");
        hip_check(hipFree(d_cv[w]), "free");
        hip_check(hipFree(d_pp[w]), "free");
    }
}

/* Latch a library's knob: its first gen_sample_topk call reads the variable. */
void latch(const Lib& l, const char* val) {
    setenv("RADIANCE_SAMPLE_TOPK_FILTER", val, 1);
    float* lg; RadSampleParams* sp; int32_t* ci; float* cv;
    hip_check(hipMalloc(&lg, 64 * 4), "malloc");
    hip_check(hipMemset(lg, 0, 64 * 4), "memset");
    hip_check(hipMalloc(&sp, sizeof(RadSampleParams)), "malloc");
    hip_check(hipMemset(sp, 0, sizeof(RadSampleParams)), "memset");
    hip_check(hipMalloc(&ci, 16 * 4), "malloc");
    hip_check(hipMalloc(&cv, 16 * 4), "malloc");
    l.topk((long)(uintptr_t)lg, (long)(uintptr_t)sp, (long)(uintptr_t)ci, (long)(uintptr_t)cv, 0, 1,
           64, 16, 0, 0, 0, 0, 0, 0);
    hip_check(hipDeviceSynchronize(), "sync");
    hip_check(hipFree(lg), "free"); hip_check(hipFree(sp), "free");
    hip_check(hipFree(ci), "free"); hip_check(hipFree(cv), "free");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: gen_sample_topk_filter_ab <libgeneric.so> [<case substring>] [--reps N]\n");
        return 2;
    }
    const char* only = nullptr;
    for (int i = 2; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--reps") && i + 1 < argc) g_reps = std::max(1, std::atoi(argv[++i]));
        else only = argv[i];
    }
    if (int rc = rad_devtest::require_hip_device()) return rc;
    hip_check(hipSetDevice(0), "set device");

    /* The radix path from a private copy of the library, the filtered one from the original. */
    char tmpl[] = "/tmp/gen_topk_ab_old_XXXXXX";
    const int fd = mkstemp(tmpl);
    if (fd < 0) { std::perror("mkstemp"); return 2; }
    close(fd);
    const std::string old_path = std::string(tmpl) + ".so";
    {
        std::ifstream src(argv[1], std::ios::binary);
        std::ofstream dst(old_path, std::ios::binary);
        dst << src.rdbuf();
        if (!src || !dst) { std::fprintf(stderr, "copy %s failed\n", argv[1]); return 2; }
    }
    std::remove(tmpl);
    Lib oldl, newl;
    if (!oldl.load(old_path.c_str()) || !newl.load(argv[1])) { std::remove(old_path.c_str()); return 2; }
    latch(oldl, "0");
    latch(newl, "2");
    unsetenv("RADIANCE_SAMPLE_TOPK_FILTER");
    /* the latch calls ran 1 row at k = 16 on each library */
    if (!check_state(oldl, "latch [old]", 0, 0) || !check_state(newl, "latch [new]", 2, 1)) {
        std::fprintf(stderr, "the two copies did not latch the two selects; nothing compared\n");
        std::remove(old_path.c_str());
        return 1;
    }

    const std::vector<int32_t> kAll = { 1, 2, 5, 20, 64, 1024, 0 };
    std::vector<Case> cases;
    for (uint32_t nv : { 248320u, 124160u }) {
        const std::string v = nv == 248320u ? "V248k" : "V124k";
        /* one k a launch, M = 1: the decode shape, the per-row time */
        for (int32_t k : kAll)
            for (int p = 0; p < P_COUNT; ++p)
                cases.push_back({ v + " M1 k=" + std::to_string(k) + " " + pattern_name(p), 1, nv, 1024,
                                  { k }, p, false });
        /* mixed k and patterns a launch, at the engine's verify heights */
        for (int M : { 8, 16, 64 })
            for (int p0 : { 0, 5, 11 })
                cases.push_back({ v + " M" + std::to_string(M) + " mixed p0=" + std::to_string(p0), M, nv,
                                  1024, kAll, p0, true });
        /* the steady state the tok/s runs see: real-shaped rows, one k for all rows */
        for (int M : { 1, 8, 16, 64 })
            for (int32_t k : { 20, 1024 })
                cases.push_back({ v + " M" + std::to_string(M) + " logits k=" + std::to_string(k), M, nv,
                                  1024, { k }, P_LOGITS, false });
    }
    /* wide sets in the 4096-wide buffer: k = 2048 and 3000 (a 2048- and 2192-id buffer) */
    for (int32_t k : { 2048, 3000 })
        for (int p = 0; p < P_COUNT; ++p)
            cases.push_back({ "V248k cand4096 k=" + std::to_string(k) + " " + pattern_name(p), 1, 248320,
                              4096, { k }, p, false });
    /* the id buffer's capacity edge, all patterns rotated so rows 0/1 are cap-eq / cap+1 */
    for (int32_t k : { 1024, 20 })
        cases.push_back({ "V248k cap-edge k=" + std::to_string(k), 2, 248320, 1024, { k }, P_CAP_EQ, false });
    for (int32_t k : { 2048, 3000 })
        cases.push_back({ "V248k cand4096 cap-edge k=" + std::to_string(k), 2, 248320, 4096, { k }, P_CAP_EQ,
                          false });
    /* a vocabulary narrower than the width (k clamps to n_vocab, holes after it), and widths that
     * are not powers of two (the sort pads past them) */
    for (int p0 : { 0, 4, 9 }) {
        cases.push_back({ "V1000 cand1024 mixed p0=" + std::to_string(p0), 4, 1000, 1024, kAll, p0, true });
        cases.push_back({ "V3 cand16 mixed p0=" + std::to_string(p0), 4, 3, 16, kAll, p0, true });
        cases.push_back({ "V248k cand1000 mixed p0=" + std::to_string(p0), 8, 248320, 1000,
                          { 1, 2, 5, 20, 64, 999, 0 }, p0, true });
        cases.push_back({ "V124k cand3000 mixed p0=" + std::to_string(p0), 8, 124160, 3000,
                          { 2, 1024, 2048, 2999, 0 }, p0, true });
    }
    /* the 4096-wide buffer: k = 4096 leaves the id buffer no room */
    for (int p : { (int)P_LOGITS, (int)P_ONE_VALUE, (int)P_MASK_MANY, (int)P_TIES_AT_K })
        cases.push_back({ std::string("V248k cand4096 k=4096 ") + pattern_name(p), 2, 248320, 4096,
                          { 0, 4096 }, p, false });
    /* geometry: pitches, an unaligned base (the scalar walk), vocab_off */
    {
        Case c{ "V248k pitched+unaligned+off mixed", 8, 248320, 1024, kAll, 3, true };
        c.lg_extra = 5; c.cand_extra = 24; c.base_off = 1; c.vocab_off = 248320;
        cases.push_back(c);
        Case d{ "V124k odd-vocab mixed", 4, 124161, 1024, kAll, 7, false };
        cases.push_back(d);
    }

    for (const Case& cs : cases) {
        if (only && cs.name.find(only) == std::string::npos) continue;
        run_case(cs, oldl, newl);
    }
    std::remove(old_path.c_str());
    std::printf("\n%ld PASS, %ld FAIL\n%s\n", g_pass, g_fail, g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
