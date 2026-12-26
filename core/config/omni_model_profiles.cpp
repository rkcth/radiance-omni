/* omni_model_profiles.cpp -- Radiance Omni Wave-2 Per-Model Verified Default Profiles.
 *
 * OMNI-ONLY — DO NOT UPSTREAM (Omni-Only: true (do not upstream))
 * Never include this file or its hooks in upstream StillDeadcode/radiance PRs.
 */
#include "config/omni_model_profiles.h"

#ifdef RAD_OMNI_ONLY

#include <algorithm>
#include <cctype>

namespace rad::omni {

const char* kv_test_status_name(KvTestStatus s) {
    switch (s) {
        case KvTestStatus::UntestedSafeBf16:    return "untested-safe-bf16";
        case KvTestStatus::PinnedBf16Sensitive: return "pinned-bf16-sensitive";
        case KvTestStatus::VerifiedI8:          return "verified-i8";
        case KvTestStatus::VerifiedFp8:         return "verified-fp8";
        case KvTestStatus::VerifiedI6r:         return "verified-i6r";
        case KvTestStatus::VerifiedI4rTight:    return "verified-i4r-tight";
        case KvTestStatus::VerifiedI6_4r:       return "verified-i6-4r";
    }
    return "untested-safe-bf16";
}

uint32_t detect_policy_backend(const std::string& gpu_arch, const std::string& device_backend) {
    if (gpu_arch.rfind("gfx12", 0) == 0) return kBackendR4d;
    if (gpu_arch.rfind("sm_12", 0) == 0) return kBackendBw;
    if (gpu_arch.rfind("sm_89", 0) == 0) return kBackendBwAda;
    (void)device_backend;
    return kBackendNone;
}

std::string verified_backends_name(uint32_t mask) {
    if (mask == kBackendNone) return "none";
    std::string out;
    if (mask & kBackendR4d) out += "r4d";
    if (mask & kBackendBw) {
        if (!out.empty()) out += ",";
        out += "bw";
    }
    if (mask & kBackendBwAda) {
        if (!out.empty()) out += ",";
        out += "bw_ada";
    }
    return out.empty() ? "none" : out;
}

namespace {

std::string to_lower_trimmed(const std::string& raw) {
    size_t lo = 0, hi = raw.size();
    while (lo < hi && std::isspace(static_cast<unsigned char>(raw[lo]))) ++lo;
    while (hi > lo && std::isspace(static_cast<unsigned char>(raw[hi - 1]))) --hi;
    std::string out;
    out.reserve(hi - lo);
    for (size_t i = lo; i < hi; ++i)
        out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(raw[i]))));
    return out;
}

bool ends_with_ci(const std::string& s, const char* suf) {
    const std::string sl = to_lower_trimmed(s);
    const std::string fl = to_lower_trimmed(suf);
    if (sl.size() < fl.size()) return false;
    return sl.compare(sl.size() - fl.size(), fl.size(), fl) == 0;
}

/* Reject strings that look like host filesystem paths or model filenames so matching NEVER
 * depends on brittle local paths. HuggingFace-style "Org/Model-Name" repo IDs have at most
 * one slash, do not start with '/' or '.', and carry no model file extension. */
bool looks_like_filesystem_path(const std::string& raw) {
    const std::string s = to_lower_trimmed(raw);
    if (s.empty()) return true;
    if (s[0] == '/' || s[0] == '\\' || s[0] == '~') return true;
    if (s.rfind("./", 0) == 0 || s.rfind("../", 0) == 0 ||
        s.rfind(".\\", 0) == 0 || s.rfind("..\\", 0) == 0)
        return true;
    if (s.find('\\') != std::string::npos) return true;
    if (s.size() >= 2 && std::isalpha(static_cast<unsigned char>(s[0])) && s[1] == ':')
        return true;
    int slashes = 0;
    for (char ch : s) {
        if (ch == '/') ++slashes;
        if (static_cast<unsigned char>(ch) < 0x20 || static_cast<unsigned char>(ch) >= 0x7f)
            return true;
    }
    if (slashes > 1) return true;
    if (ends_with_ci(s, ".rad") || ends_with_ci(s, ".omni") ||
        ends_with_ci(s, ".gguf") || ends_with_ci(s, ".safetensors") ||
        ends_with_ci(s, ".bin") || ends_with_ci(s, ".json"))
        return true;
    return false;
}

std::vector<std::string> tokenize_model_name(const std::string& raw) {
    std::vector<std::string> base_tokens;
    if (looks_like_filesystem_path(raw)) return base_tokens;

    std::string cur;
    auto flush = [&]() {
        if (!cur.empty()) {
            base_tokens.push_back(cur);
            cur.clear();
        }
    };
    for (unsigned char ch : raw) {
        if (std::isalnum(ch)) {
            cur.push_back(static_cast<char>(std::tolower(ch)));
        } else {
            flush();
        }
    }
    flush();

    /* Include adjacent 2- and 3-part concatenations so canonical HF repo names such as
     * "google/gemma-4-31b-it", "Qwen/Qwen3.5-27B", "IncoAI/Inkling-2-Mini", and
     * "zai-org/GLM-5-Next" match their normalized family tokens ("gemma4", "qwen35",
     * "inkling2", "glm5next"). */
    std::vector<std::string> out = base_tokens;
    for (size_t i = 0; i + 1 < base_tokens.size(); ++i) {
        out.push_back(base_tokens[i] + base_tokens[i + 1]);
        if (i + 2 < base_tokens.size())
            out.push_back(base_tokens[i] + base_tokens[i + 1] + base_tokens[i + 2]);
    }
    return out;
}

}  /* namespace */

const std::vector<ModelDefaultProfile>& model_default_profiles() {
    static const std::vector<ModelDefaultProfile> kProfiles = {
        /* 1a. Qwen3.8-Flash-Next (`qwen4exp` with per-rank gqa in {12, 6, 3}:
         *     TP=1/2 -> 12, TP=4 -> 6, TP=8 -> 3; `kv_i6r_requires_h256_gqa6_12=true` falls TP=8
         *     gqa=3 cleanly back to VerifiedI8 without matching Qwen4-35B-A3B):
         *     - Empirically verified rotated i6r KV cache on AMD RDNA4 (`kBackendR4d` only;
         *       `kBackendBw` stays off until live Blackwell rad-kld + NIAH certification passes):
         *       i6r beat i8 on fidelity (1K KL 0.0129 vs 0.0210), 98.1% Top-1, 12/12 RULER,
         *       19/20 exact Dev20 parity, +2.10 GiB MoE VRAM freed.
         *     - Official Qwen4/Qwen3.8 coding default: T=0.6, top_p=0.95, top_k=20, pres_pen=0.0. */
        ModelDefaultProfile{
            "qwen3.8-flash-next",
            "Qwen3.8-Flash-Next",
            { "qwen4exp" },
            { "qwen38flashnext", "flashnext" },
            std::string("i6r"),
            KvTestStatus::VerifiedI6r,
            "i6r beat i8 on fidelity (1K KL 0.0129 vs 0.0210), 98.1% Top-1, 12/12 RULER, 19/20 exact Dev20 parity, +2.10 GiB MoE VRAM freed",
            ModelSamplingDefaults{ 0.6f, 0.95f, 20, std::nullopt, 0.0f },
            "Qwen3.8-Flash-Next official coding default (T=0.6, top_p=0.95, top_k=20, presence_penalty=0.0)",
            ModelDraftPolicy::Qwen4Auto,
            "DFlash2 -> d=7 adaptive (draft-depth-load=off); Serial MTP -> d=2 + suffix:6",
            { 12, 6, 3 },
            /*allow_tight_vram_i4r=*/false,
            /*kv_i6r_requires_h256_gqa6_12=*/true,
            /*verified_head_dims=*/{ 256 },
            /*verified_i6r_backends=*/kBackendR4d,
            /*verified_i4r_backends=*/kBackendNone,
        },

        /* 1b. Qwen4-35B-A3B (`qwen4exp` with gqa=8/4 or unspecified):
         *     - Live 2x R9700 (r4d) + RTX PRO 6000 (bw) + L40S (bw_ada) 3-Gate Cert PASS:
         *       i6-4r (OMNI-ONLY Option A): asymmetric 6-bit K / 4-bit V rotated KV verified on
         *       r4d, bw, and bw_ada (sm_120: 0.000280 KLD, 98.08% Top-1, 1.0004x PPL, 6/6 128K
         *       NIAH, 67.63 tok/s c1); i6r fallback: 0.000203-0.000246 mean KLD, 6/6 128K NIAH;
         *       tight-VRAM i4r: 0.000269-0.000359 mean KLD, 6/6 NIAH, 19/20 SWE20, 3.65M KV cap.
         *     - Official Qwen4-35B-A3B coding default:
         *       temperature=0.6, top_p=0.95, top_k=20, presence_penalty=0.0.
         *     - DFlash2 -> d=7 adaptive (draft-depth-load=off); Serial MTP -> d=2 + suffix:6. */
        ModelDefaultProfile{
            "qwen4-35b-a3b",
            "Qwen4-35B-A3B",
            { "qwen4exp", "qwen4moe", "qwen4" },
            { "qwen4", "qwen4exp", "qwen4moe" },
            std::string("i6-4r"),
            KvTestStatus::VerifiedI6_4r,
            "Live RDNA4 + Blackwell + Ada 3-Gate Cert: i6-4r (6-bit K / 4-bit V) verified default (sm_120 0.000280 KLD, 6/6 128K NIAH); i6r fallback 0.000203-0.000246 KLD; tight-VRAM i4r 0.000269-0.000359 KLD",
            ModelSamplingDefaults{ 0.6f, 0.95f, 20, std::nullopt, 0.0f },
            "Qwen4-35B-A3B official coding default (T=0.6, top_p=0.95, top_k=20, presence_penalty=0.0)",
            ModelDraftPolicy::Qwen4Auto,
            "DFlash2 -> d=7 adaptive (draft-depth-load=off); Serial MTP -> d=2 + suffix:6",
            {},
            /*allow_tight_vram_i4r=*/true,
            /*kv_i6r_requires_h256_gqa6_12=*/false,
            /*verified_head_dims=*/{ 256 },
            /*verified_i6r_backends=*/kBackendR4d | kBackendBw | kBackendBwAda,
            /*verified_i4r_backends=*/kBackendR4d | kBackendBw | kBackendBwAda,
            /*verified_i64r_backends=*/kBackendR4d | kBackendBw | kBackendBwAda,
            /*omni_tools_default=*/"omni_5",
        },

        /* 2. Inkling 2 (`inkling2`):
         *    - Empirically KV-quant sensitive: explicitly pinned lossless bf16 (never auto-i8).
         *    - Official Inkling-2-Mini generation_config.json: do_sample=true, temperature=1.0. */
        ModelDefaultProfile{
            "inkling2",
            "Inkling-2",
            { "inkling2", "inkling" },
            { "inkling", "inkling2" },
            std::string("bf16"),
            KvTestStatus::PinnedBf16Sensitive,
            "Empirically KV-quant sensitive -- pinned lossless bf16 (never auto-switched to i8)",
            ModelSamplingDefaults{ 1.0f, std::nullopt, std::nullopt, std::nullopt, std::nullopt },
            "Inkling-2-Mini official generation_config.json (T=1.0, do_sample=true)",
            ModelDraftPolicy::None,
            "",
        },

        /* 3. Gemma 4 (`gemma4`):
         *    - Untested on True-BF16 KLD matrix -> safe lossless bf16.
         *    - Official Gemma 4 generation_config.json: temperature=1.0, top_p=0.95, top_k=64. */
        ModelDefaultProfile{
            "gemma4",
            "Gemma 4",
            { "gemma4" },
            { "gemma4" },
            std::nullopt,
            KvTestStatus::UntestedSafeBf16,
            "Untested on True-BF16 KLD matrix -- stays safe lossless bf16",
            ModelSamplingDefaults{ 1.0f, 0.95f, 64, std::nullopt, std::nullopt },
            "Gemma 4 official generation_config.json (T=1.0, top_p=0.95, top_k=64)",
            ModelDraftPolicy::None,
            "",
        },

        /* 4a. Qwen3.8-27B (`qwen35` narrowed to gqa={6}, head_dim={256}):
         *     - Empirically verified asymmetric 6-bit K / 4-bit V rotated i6-4r KV cache across
         *       AMD RDNA4 (`kBackendR4d`), NVIDIA Blackwell (`kBackendBw`), and Ada Lovelace
         *       (`kBackendBwAda`):
         *       RDNA4 i6-4r 0.000048 (EXL3 16G) / 0.000042 (IQ8R 32G) KLD, 1.0001x PPL, 6/6 NIAH,
         *       104/120 vs 103/120 Disjoint Dev, +20% ctx (58.3K -> 70.0K @ 16G, 169K -> 202.7K @ 32G);
         *       sm_120/sm_89 i6-4r 0.000061 KLD, +29.1% speed, 6/6 NIAH;
         *       i6r fallback verified on all 3 backends; tight-VRAM i4r 0.000063 KLD, 0 RULER errors.
         *     - Official Qwen3.5/3.8 coding default: temperature=0.6, top_p=0.95, top_k=20. */
        ModelDefaultProfile{
            "qwen3.8-27b",
            "Qwen3.8-27B",
            { "qwen35" },
            { "qwen3827b", "qwen3527b" },
            std::string("i6-4r"),
            KvTestStatus::VerifiedI6_4r,
            "Qwen3.8-27B verified i6-4r on RDNA4 + Blackwell + Ada: 0.000048/0.000042 KLD (r4d) / 0.000061 KLD (sm_120), 1.0001x PPL, 6/6 NIAH, 104/120 vs 103/120 Dev, +20% ctx (70K@16G, 202.7K@32G), +29.1% sm_120 speed; tight-VRAM i4r 0.000063 KLD",
            ModelSamplingDefaults{ 0.6f, 0.95f, 20, std::nullopt, std::nullopt },
            "Qwen3.5/3.8 official coding default (T=0.6, top_p=0.95, top_k=20)",
            ModelDraftPolicy::None,
            "",
            { 6 },
            /*allow_tight_vram_i4r=*/true,
            /*kv_i6r_requires_h256_gqa6_12=*/true,
            /*verified_head_dims=*/{ 256 },
            /*verified_i6r_backends=*/kBackendR4d | kBackendBw | kBackendBwAda,
            /*verified_i4r_backends=*/kBackendR4d | kBackendBw | kBackendBwAda,
            /*verified_i64r_backends=*/kBackendR4d | kBackendBw | kBackendBwAda,
        },

        /* 4b. Generic Qwen3.5 / Qwen3.8 Dense (`qwen35`, non-27B geometries such as 0.8B/2B/4B/9B):
         *     - Stays strictly on VerifiedI8 (`allow_tight_vram_i4r=false`), never auto-promoting
         *       smaller unverified dense models to rotated i6r/i4r.
         *     - Official Qwen3.5/3.8 coding default: temperature=0.6, top_p=0.95, top_k=20. */
        ModelDefaultProfile{
            "qwen35",
            "Qwen3.5/3.8",
            { "qwen35" },
            { "qwen35", "qwen38" },
            std::string("i8"),
            KvTestStatus::VerifiedI8,
            "Generic Qwen3.5/3.8 dense geometry -- stays on verified i8 KV (i6r/i4r narrowed to qwen3.8-27b gqa=6 hd=256)",
            ModelSamplingDefaults{ 0.6f, 0.95f, 20, std::nullopt, std::nullopt },
            "Qwen3.5/3.8 official coding default (T=0.6, top_p=0.95, top_k=20)",
            ModelDraftPolicy::None,
            "",
            {},
            /*allow_tight_vram_i4r=*/false,
            /*kv_i6r_requires_h256_gqa6_12=*/false,
            /*verified_head_dims=*/{},
            /*verified_i6r_backends=*/kBackendNone,
            /*verified_i4r_backends=*/kBackendNone,
        },

        /* 4c. Qwen3.5 MoE (`qwen35moe`, e.g. Qwen3.5-35B-A3B):
         *     - Untested on True-BF16 KLD matrix -> stays safe lossless bf16 (never auto-promotes
         *       lossy i8/i6r/i4r on unverified MoE weights).
         *     - Official Qwen3.5 coding default: temperature=0.6, top_p=0.95, top_k=20. */
        ModelDefaultProfile{
            "qwen35moe",
            "Qwen3.5 MoE",
            { "qwen35moe" },
            { "qwen35moe" },
            std::nullopt,
            KvTestStatus::UntestedSafeBf16,
            "Untested on True-BF16 KLD matrix -- stays safe lossless bf16",
            ModelSamplingDefaults{ 0.6f, 0.95f, 20, std::nullopt, std::nullopt },
            "Qwen3.5/3.8 official coding default (T=0.6, top_p=0.95, top_k=20)",
            ModelDraftPolicy::None,
            "",
        },

        /* 5. Ripple (`ricursive`):
         *    - Untested on True-BF16 KLD matrix -> safe lossless bf16.
         *    - Official Ripple-65B-Preview generation_config.json: temperature=1.0, top_p=0.95. */
        ModelDefaultProfile{
            "ripple",
            "Ripple (Ricursive)",
            { "ricursive" },
            { "ripple", "ricursive" },
            std::nullopt,
            KvTestStatus::UntestedSafeBf16,
            "Untested on True-BF16 KLD matrix -- stays safe lossless bf16",
            ModelSamplingDefaults{ 1.0f, 0.95f, std::nullopt, std::nullopt, std::nullopt },
            "Ripple-65B-Preview official generation_config.json (T=1.0, top_p=0.95)",
            ModelDraftPolicy::None,
            "",
        },

        /* 6. DeepSeek 4.1 (`deepseek41`):
         *    - Untested on True-BF16 KLD matrix -> safe lossless bf16. */
        ModelDefaultProfile{
            "deepseek41",
            "DeepSeek 4.1",
            { "deepseek41" },
            { "deepseek41" },
            std::nullopt,
            KvTestStatus::UntestedSafeBf16,
            "Untested on True-BF16 KLD matrix -- stays safe lossless bf16",
            ModelSamplingDefaults{},
            "",
            ModelDraftPolicy::None,
            "",
        },

        /* 7. GLM-5-Next (`glm5next`):
         *    - Untested on True-BF16 KLD matrix -> safe lossless bf16. */
        ModelDefaultProfile{
            "glm5next",
            "GLM-5-Next",
            { "glm5next" },
            { "glm5next" },
            std::nullopt,
            KvTestStatus::UntestedSafeBf16,
            "Untested on True-BF16 KLD matrix -- stays safe lossless bf16",
            ModelSamplingDefaults{},
            "",
            ModelDraftPolicy::None,
            "",
        },

        /* 8. Muse Glimmer 1.5 (`museglimmer` / `museglimmer_ktq`):
         *    - Empirically verified asymmetric 6-bit K / 4-bit V rotated i6-4r KV cache on AMD
         *      RDNA4 (`kBackendR4d`; `allow_tight_vram_i4r=false` so 16 GB Muse never drops to
         *      HIF60-degraded i4r!), and verified rotated i6r across RDNA4 + Blackwell + Ada
         *      (`kBackendR4d | kBackendBw | kBackendBwAda`: sm_120 0.0131 KLD, 6/6 32K/64K/128K
         *      NIAH, 270K ctx, +70% 32K decode vs i8; RDNA4 i6r strictly dominates certified
         *      i6-4r V precision and serves as fallback if i6-4r ops are absent); NVIDIA i6-4r
         *      stays held pending post-fix Modal re-check.
         *    - Official sampling default: T=1.0, top_p=1.0, min_p=0.005.
         *    - DFlash2 block drafter -> lossless draft-coupling=on + draft-verify=block
         *      (+15.0% overall / +17.5% code, 4.172 tok/step across N=1,324, 0 leaks). */
        ModelDefaultProfile{
            "museglimmer-1.5",
            "Muse Glimmer 1.5",
            { "museglimmer", "museglimmer_ktq" },
            { "museglimmer", "museglimmer15" },
            std::string("i6-4r"),
            KvTestStatus::VerifiedI6_4r,
            "i6-4r verified on RDNA4 (219K ctx on 16 GB, 290/320 exact tie, allow_tight_vram_i4r=false); i6r verified on RDNA4/Blackwell/Ada (0.0131 KLD, 6/6 NIAH, 270K ctx, +70% 32K dec vs i8)",
            ModelSamplingDefaults{ 1.0f, 1.0f, std::nullopt, 0.005f, std::nullopt },
            "Muse Glimmer 1.5 official sampling default (T=1.0, top_p=1.0, min_p=0.005)",
            ModelDraftPolicy::MuseBlockVerify,
            "DFlash2 -> lossless draft-coupling=on + draft-verify=block (+15.0% overall / +17.5% code, 4.172 tok/step across N=1,324, 0 leaks)",
            {},
            /*allow_tight_vram_i4r=*/false,
            /*kv_i6r_requires_h256_gqa6_12=*/false,
            /*verified_head_dims=*/{ 128 },
            /*verified_i6r_backends=*/kBackendR4d | kBackendBw | kBackendBwAda,
            /*verified_i4r_backends=*/kBackendNone,
            /*verified_i64r_backends=*/kBackendR4d,
        },

        /* 9. NemoChonk (`mistrallarge5` / `nemochonk_ktq`):
         *    - Empirically verified native E4M3 fp8 KV cache: 18/18 (100%) synthetic RULER
         *      (32K/64K/128K) vs 17/18 bf16, 20/20 (100%) Disjoint Dev, 100% Top-1 @ 1K,
         *      matches checkpoint native dsa.fp8_kv_cache=1.
         *    - Official sampling default: T=1.0, top_p=1.0, min_p=0.005.
         *    - Causal DFlash2 (`is_causal=1`, e.g. tlwu): d=3 (block=4) + lossless
         *      draft-coupling=on + draft-verify=block is an undefeated strict win across all
         *      4 hardware tiers (2x32GB c=1 +7.0..+14.6%, c=8 +3.7..+13.0%, 1x32GB +5.8%,
         *      1x16GB +6.9%, -1.01 GiB .omni, -1.12 GiB TP=2 VRAM); --num-speculative-tokens
         *      7|15 remains user-overridable. MTP-3 containers stay 100% unchanged. */
        ModelDefaultProfile{
            "nemochonk",
            "NemoChonk (Mistral Large 5)",
            { "mistrallarge5", "nemochonk_ktq" },
            { "nemochonk", "mistrallarge5" },
            std::string("fp8"),
            KvTestStatus::VerifiedFp8,
            "18/18 (100%) synthetic RULER (32K/64K/128K) vs 17/18 bf16, 20/20 (100%) Disjoint Dev, 100% Top-1 @ 1K, matches checkpoint native dsa.fp8_kv_cache=1",
            ModelSamplingDefaults{ 1.0f, 1.0f, std::nullopt, 0.005f, std::nullopt },
            "NemoChonk official sampling default (T=1.0, top_p=1.0, min_p=0.005)",
            ModelDraftPolicy::MuseBlockVerify,
            "Causal DFlash2 -> d=3 (block=4) + lossless draft-coupling=on + draft-verify=block (--num-speculative-tokens 7|15 overrides; MTP-3 unchanged)",
            {},
            /*allow_tight_vram_i4r=*/false,
            /*kv_i6r_requires_h256_gqa6_12=*/false,
            /*verified_head_dims=*/{},
            /*verified_i6r_backends=*/kBackendNone,
            /*verified_i4r_backends=*/kBackendNone,
            /*verified_i64r_backends=*/kBackendNone,
            /*omni_tools_default=*/"off",
            /*dflash2_causal_default_depth=*/3,
        },
    };
    return kProfiles;
}

const ModelDefaultProfile* match_model_profile(const std::string& model_arch,
                                               const std::string& model_name,
                                               int64_t gqa) {
    const auto& profiles = model_default_profiles();
    const std::string arch_lc = to_lower_trimmed(model_arch);

    /* Pass 1 (authoritative): exact canonical arch_id match.
     * Geometry-specialized profiles (non-empty `match_gqa`, e.g. Qwen3.8-Flash-Next gqa in {6,12}
     * vs Qwen4-35B-A3B gqa in {8,4} under shared `qwen4exp`) are checked first when `gqa > 0`. */
    if (!arch_lc.empty() && arch_lc != "unknown") {
        if (gqa > 0) {
            for (const ModelDefaultProfile& p : profiles) {
                if (p.match_gqa.empty()) continue;
                if (std::find(p.match_gqa.begin(), p.match_gqa.end(), gqa) == p.match_gqa.end())
                    continue;
                for (const std::string& a : p.match_arches) {
                    if (arch_lc == a) return &p;
                }
            }
        }
        for (const ModelDefaultProfile& p : profiles) {
            if (!p.match_gqa.empty()) continue;
            for (const std::string& a : p.match_arches) {
                if (arch_lc == a) return &p;
            }
        }
        /* Known, non-empty, unrelated architecture: NEVER fall back to model_name tokens
         * (prevents e.g. a Llama distill named "...-Qwen4-..." from matching qwen4exp). */
        return nullptr;
    }

    /* Pass 2 (fallback ONLY when arch_id is absent or "unknown"): normalized non-path
     * model_name token match. Strictly refuses VerifiedI8 / VerifiedFp8 / VerifiedI6r /
     * VerifiedI4rTight KV promotion and model-specific draft auto-policies via token fallback --
     * those ALWAYS require exact arch_id! */
    const std::vector<std::string> tokens = tokenize_model_name(model_name);
    if (!tokens.empty()) {
        for (const ModelDefaultProfile& p : profiles) {
            if (p.kv_test_status == KvTestStatus::VerifiedI8 ||
                p.kv_test_status == KvTestStatus::VerifiedFp8 ||
                p.kv_test_status == KvTestStatus::VerifiedI6r ||
                p.kv_test_status == KvTestStatus::VerifiedI4rTight ||
                p.kv_test_status == KvTestStatus::VerifiedI6_4r ||
                p.draft_policy != ModelDraftPolicy::None)
                continue;
            for (const std::string& want : p.match_tokens) {
                if (std::find(tokens.begin(), tokens.end(), want) != tokens.end())
                    return &p;
            }
        }
    }
    return nullptr;
}

SamplingParams resolve_profile_sampling(const ModelDefaultProfile* profile,
                                        bool omni_policy_active,
                                        const GenSampling& file_stated,
                                        const Config& cfg,
                                        bool* used_gen_fields_out,
                                        bool file_is_explicit) {
    SamplingParams sp{};
    bool used_gen_fields = false;
    const bool use_explicit_file = file_is_explicit && file_stated.any();
    const bool use_profile =
        omni_policy_active && profile && profile->sampling.any() && !use_explicit_file;

    /* Tier 3: Omni per-model recommended defaults (applied when omni policy is active and no
     * explicit operator --generation-config or sidecar file overrides sampling). Supersedes
     * passive container/checkpoint generation.* metadata so verified model profiles (e.g.
     * Qwen4/Qwen3.8 official coding T=0.6) take effect on converted .rad/.omni containers,
     * while --no-omni-defaults reverts cleanly to passive container/checkpoint metadata. */
    if (use_profile) {
        if (profile->sampling.temperature && cfg.sample_temp < 0.0f) {
            sp.temp = *profile->sampling.temperature;
            used_gen_fields = true;
        }
        if (profile->sampling.top_p && cfg.sample_top_p < 0.0f) {
            sp.top_p = *profile->sampling.top_p;
            used_gen_fields = true;
        }
        if (profile->sampling.top_k && cfg.sample_top_k < 0) {
            sp.top_k = *profile->sampling.top_k;
            used_gen_fields = true;
        }
        if (profile->sampling.min_p && cfg.sample_min_p < 0.0f) {
            sp.min_p = *profile->sampling.min_p;
            used_gen_fields = true;
        }
        if (profile->sampling.presence_penalty && !cfg.sample_pres_penalty.has_value()) {
            sp.pres_penalty = *profile->sampling.presence_penalty;
        }
    } else {
        /* Tier 2b (explicit --generation-config / sidecar) OR Tier 3b (passive container /
         * checkpoint metadata when omni-defaults is off or no model profile states sampling). */
        sp = file_stated.onto(sp);
    }

    /* Tier 2a: Explicit server CLI / YAML overrides take highest server-level priority. */
    if (cfg.sample_temp  >= 0.0f) sp.temp  = cfg.sample_temp;
    if (cfg.sample_top_p >= 0.0f) sp.top_p = cfg.sample_top_p;
    if (cfg.sample_min_p >= 0.0f) sp.min_p = cfg.sample_min_p;
    if (cfg.sample_top_k >= 0)    sp.top_k = cfg.sample_top_k;

    if (cfg.sample_typical_p)          sp.typical_p          = *cfg.sample_typical_p;
    if (cfg.sample_rep_penalty)        sp.rep_penalty        = *cfg.sample_rep_penalty;
    if (cfg.sample_pres_penalty)       sp.pres_penalty       = *cfg.sample_pres_penalty;
    if (cfg.sample_freq_penalty)       sp.freq_penalty       = *cfg.sample_freq_penalty;
    if (cfg.sample_penalty_last_n)     sp.penalty_last_n     = *cfg.sample_penalty_last_n;
    if (cfg.sample_dry_multiplier)     sp.dry_multiplier     = *cfg.sample_dry_multiplier;
    if (cfg.sample_dry_base)           sp.dry_base           = *cfg.sample_dry_base;
    if (cfg.sample_dry_allowed_length) sp.dry_allowed_length = *cfg.sample_dry_allowed_length;
    if (cfg.sample_dry_penalty_last_n) sp.dry_penalty_last_n = *cfg.sample_dry_penalty_last_n;
    if (cfg.sample_dry_seq_breakers)   sp.dry_seq_breakers   = *cfg.sample_dry_seq_breakers;
    if (cfg.sample_xtc_probability)    sp.xtc_probability    = *cfg.sample_xtc_probability;
    if (cfg.sample_xtc_threshold)      sp.xtc_threshold      = *cfg.sample_xtc_threshold;

    if (used_gen_fields_out) *used_gen_fields_out = used_gen_fields;
    return sp;
}

}  /* namespace rad::omni */

#endif  /* RAD_OMNI_ONLY */
