/* declare_matrix_test.cpp -- real Builder + real kernel .so + real architecture plugin + real
 * libquant recipe declare matrix across GPU backends (libr4d, libr3d, libhalo, libbw).
 *
 * Unlike arch_test (which mocks rad_decl_op without running kernel layout hooks), this test loads
 * each built GPU kernel library beside libgeneric and libref into a real rad::Registry (with no
 * physical GPU required: code_device == -1, Builder::set_instances(false)), applies real recipes
 * via libquant to obtain authentic RadEncodings (trellis IQR-V4, rotated i8 IQ8R, block FP8,
 * OCP MXFP4, plain BF16), drives each architecture plugin's declare(), and fails if any device
 * band resolves to no kernel. On CPU-only hosts where CUDA libbw.so is absent, "libbw" falls back
 * cleanly to testkernels/bwprobe/bw_schema_probe.so so Blackwell declare-matrix regressions are
 * caught on every host CI run.
 *
 * Environment overrides:
 *   RAD_DECLARE_MATRIX_KERNELS_DIR  directory to scan for GPU kernel .so files (defaults to
 *                                   RAD_MATRIX_HOME/kernels)
 *   RAD_DECLARE_MATRIX_ONLY         optional stem filter (e.g. "libr4d", "libr3d", "libhalo", "libbw")
 */
#include "rad_test.h"

#include "build/rad_build.h"
#include "format/encoding.h"
#include "format/recipe.h"
#include "plugin/registry.h"
#include "ktqi_encoding.h"
#include "rad_kv_i4r.h"

#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

using namespace rad;
namespace fs = std::filesystem;

namespace {

struct MetaKV {
    RadModelMeta m{};
    std::vector<std::string> ks, vs;
    std::vector<const char*> kp, vp;

    explicit MetaKV(RadModelMeta base) : m(base) {}
    MetaKV& set(const char* k, const char* v) {
        for (size_t i = 0; i < ks.size(); ++i)
            if (ks[i] == k) { vs[i] = v; return *this; }
        ks.emplace_back(k);
        vs.emplace_back(v);
        return *this;
    }
    const RadModelMeta* meta() {
        kp.resize(ks.size());
        vp.resize(vs.size());
        for (size_t i = 0; i < ks.size(); ++i) {
            kp[i] = ks[i].c_str();
            vp[i] = vs[i].c_str();
        }
        m.n_kv = (int)ks.size();
        m.kv_key = kp.empty() ? nullptr : kp.data();
        m.kv_val = vp.empty() ? nullptr : vp.data();
        return &m;
    }
};

std::string read_file_text(const std::string& path) {
    std::ifstream in(path);
    if (!in) return {};
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

std::string resolve_gpu_lib_path(const std::string& kdir, const std::string& stem) {
    const fs::path direct = fs::path(kdir) / (stem + ".so");
    if (fs::exists(direct)) return direct.string();
    if (stem == "libbw") {
        const char* env_dir = std::getenv("RAD_DECLARE_MATRIX_KERNELS_DIR");
        fs::path base_dir = fs::path(RAD_MATRIX_HOME);
        if (env_dir && *env_dir) {
            fs::path norm = fs::path(kdir).lexically_normal();
            if (!norm.has_filename()) norm = norm.parent_path();
            base_dir = norm.parent_path();
        }
        const fs::path probe = base_dir / "testkernels" / "bwprobe" / "bw_schema_probe.so";
        if (fs::exists(probe)) return probe.string();
    }
    return {};
}

std::vector<std::string> discover_gpu_libs(std::string* kdir_out) {
    const char* env_dir = std::getenv("RAD_DECLARE_MATRIX_KERNELS_DIR");
    const std::string kdir = (env_dir && *env_dir)
        ? std::string(env_dir)
        : (std::string(RAD_MATRIX_HOME) + "/kernels");
    if (kdir_out) *kdir_out = kdir;
    const char* only = std::getenv("RAD_DECLARE_MATRIX_ONLY");

    std::vector<std::string> found;
    for (const char* stem : { "libr4d", "libr3d", "libhalo", "libbw" }) {
        if (only && *only && std::strcmp(only, stem) != 0) continue;
        if (!resolve_gpu_lib_path(kdir, stem).empty()) found.push_back(stem);
    }
    return found;
}

struct BackendEnv {
    std::string lib_stem;
    Registry reg;
    bool ok = false;

    bool init(const std::string& kdir, const std::string& stem) {
        lib_stem = stem;
        const std::string home = RAD_MATRIX_HOME;
        const std::string gpu_so = (stem == "bw_schema_probe")
            ? (home + "/testkernels/bwprobe/bw_schema_probe.so")
            : resolve_gpu_lib_path(kdir, stem);
        if (gpu_so.empty()) return false;
        const std::string gen_so = fs::exists(fs::path(kdir) / "libgeneric.so")
            ? (kdir + "/libgeneric.so")
            : (home + "/kernels/libgeneric.so");
        const std::string ref_so = home + "/kernels/libref.so";
        const std::string qnt_so = home + "/quantizers/libquant.so";

        reg.set_skip_open(true);
        int ord = 0;
        if (reg.load_plugin(gpu_so, ord++) != RAD_OK) return false;
        /* On Strix Halo (gfx1151), libhalo sits ahead of libr3d and falls through to it. */
        if (stem == "libhalo") {
            const std::string r3d_so = kdir + "/libr3d.so";
            if (fs::exists(r3d_so) && reg.load_plugin(r3d_so, ord++) != RAD_OK) return false;
        }
        if (stem == "libr4d") {
            const std::string ktqi_so = kdir + "/ktqi.so";
            if (fs::exists(ktqi_so) && reg.load_plugin(ktqi_so, ord++) != RAD_OK) return false;
        }
        if (fs::exists(gen_so) && reg.load_plugin(gen_so, ord++) != RAD_OK) return false;
        if (reg.load_plugin(ref_so, ord++) != RAD_OK) return false;
        if (fs::exists(qnt_so) && reg.load_plugin(qnt_so, ord++) != RAD_OK) return false;

        const fs::path adir = fs::path(home) / "architectures";
        if (fs::exists(adir)) {
            int aord = 10;
            for (const auto& ent : fs::directory_iterator(adir)) {
                if (ent.path().extension() == ".so")
                    (void)reg.load_plugin(ent.path().string(), aord++);
            }
        }
        if (reg.check_complete() < 0) return false;
        reg.set_device_fact("device.p2p", 1);
        ok = true;
        return true;
    }

    const Plugin* arch_plugin(const std::string& stem) const {
        for (const Plugin& p : reg.plugins())
            if (p.kind == RAD_PLUGIN_ARCH && (p.file == stem || p.name == stem)) return &p;
        return nullptr;
    }
};

struct CompiledRecipe {
    Recipe recipe;
    std::deque<CompiledRule> rules;

    bool load_text(const std::string& text, const std::string& origin, const Registry& reg,
                   std::string* why) {
        setenv("CALIB", "/tmp", 0);
        setenv("EXPCALIB", "/tmp", 0);
        if (recipe.add_text(text, origin, why) < 0) return false;
        for (const RecipeRule& r : recipe.rules()) {
            rules.emplace_back();
            if (rules.back().build(r, reg, why) < 0) return false;
        }
        return true;
    }

    bool load_file(const std::string& rel_name, const Registry& reg, std::string* why) {
        const std::string full = std::string(RAD_MATRIX_RECIPES) + "/" + rel_name;
        const std::string txt = read_file_text(full);
        if (txt.empty()) {
            if (why) *why = "could not read recipe " + full;
            return false;
        }
        return load_text(txt, full, reg, why);
    }

    bool encoding_for(const std::string& name, uint32_t default_dt, uint32_t rank,
                      const int64_t* shape, RadEncoding* out) const {
        const RecipeRule* mr = recipe.match(name);
        if (!mr) {
            *out = rad_enc_plain(default_dt);
            return true;
        }
        for (const CompiledRule& cr : rules) {
            if (cr.rule != mr) continue;
            RadQuantWeight qw{};
            qw.name = name.c_str();
            qw.rank = rank;
            for (uint32_t i = 0; i < RAD_MAX_RANK; ++i) qw.shape[i] = shape[i];
            int64_t rows = 1, cols = 1;
            if (rank >= 2) {
                for (uint32_t i = 0; i + 1 < rank; ++i) rows *= shape[i];
                cols = shape[rank - 1];
            } else if (rank == 1) {
                rows = 1;
                cols = shape[0];
            }
            qw.rows = rows;
            qw.cols = cols;
            const int st = cr.q->encoding(cr.params.data(), (int)cr.params.size(), &qw, out);
            if (st == RAD_OK) return true;
            *out = rad_enc_plain(default_dt);
            return true;
        }
        *out = rad_enc_plain(default_dt);
        return true;
    }
};

struct ShapeInfo {
    uint32_t dtype = RAD_BF16;
    uint32_t rank = 2;
    int64_t shape[RAD_MAX_RANK] = { 2048, 2048, 0, 0 };
};

/* Run real Builder + arch_declare with authentic recipe encodings and check zero device misses. */
void check_declare_case(BackendEnv& env, const std::string& case_name,
                        const std::string& arch_stem, MetaKV mk, const CompiledRecipe& cr,
                        uint32_t kv_dtype, int tp, int max_spec = 0, int64_t max_tok = 2048) {
    const Plugin* ap = env.arch_plugin(arch_stem);
    if (!ap || !ap->arch_declare) {
        ::radtest::fail(__FILE__, __LINE__,
                        env.lib_stem + " / " + case_name + ": arch plugin '" + arch_stem + "' not loaded");
        return;
    }
    const RadModelMeta* meta = mk.meta();

    RadBuildCtx c2{};
    c2.rank = 0;
    c2.world_size = tp;
    c2.max_tok = max_tok;
    c2.max_seqs = 8;
    c2.max_ctx = 32768;
    c2.max_spec = max_spec;
    c2.kv_dtype = kv_dtype;
    c2.max_enc_patches = 4096;

    Builder b2(env.reg, *meta, c2);
    b2.set_instances(false);
    b2.set_allow_unsized_sources(true);
    b2.set_sources([&](const std::string& name, const Program&, WeightSource* out) -> int {
        if (name.rfind("output.k", 0) == 0) return RAD_E_NOTFOUND;
        if (!cr.recipe.match(name)) return RAD_E_NOTFOUND;
        const int64_t dummy_shape[RAD_MAX_RANK] = { 2048, 2048, 0, 0 };
        cr.encoding_for(name, RAD_BF16, 2, dummy_shape, &out->enc);
        out->rank = 0;
        return RAD_OK;
    });

    const int rc = ap->arch_declare(&b2, meta, &c2);
    const int frc = rc == RAD_OK ? b2.finish() : rc;
    const auto misses = b2.program().device_holes(/*host_backend=*/false);

    if (rc != RAD_OK || frc != RAD_OK || !b2.errors().empty() || !misses.empty()) {
        std::ostringstream os;
        os << "[" << env.lib_stem << "] " << case_name << " (arch=" << arch_stem
           << " tp=" << tp << " kv="
           << rad_dtype_name(kv_dtype)
           << "): ";
        if (rc != RAD_OK) os << "declare=" << rad_strerror(rc) << " ";
        if (frc != RAD_OK && frc != rc) os << "finish=" << rad_strerror(frc) << " ";
        if (!b2.errors().empty()) os << "err='" << b2.errors().front() << "' ";
        if (!misses.empty()) {
            os << misses.size() << " device band(s) resolved to no kernel:";
            std::map<std::string, int> unique_ops;
            for (const auto* m : misses) unique_ops[m->op]++;
            os << " [ops:";
            for (const auto& [op, cnt] : unique_ops) os << " " << op << "(" << cnt << ")";
            os << "]";
            const size_t show = std::min<size_t>(misses.size(), 6);
            for (size_t i = 0; i < show; ++i) {
                const auto* m = misses[i];
                os << "\n    " << m->line();
            }
        }
        ::radtest::fail(__FILE__, __LINE__, os.str());
    }
}

/* ================================================================== realistic model metadata */

MetaKV qwen4_35b_a3b_meta(bool with_df2) {
    RadModelMeta m{};
    m.arch_id     = "qwen4exp";
    m.name        = "matrix-qwen4-35b-a3b";
    m.quant       = "";
    m.n_layers    = 4;
    m.n_embd      = 2048;
    m.n_head      = 16;
    m.n_head_kv   = 2;
    m.head_dim    = 256;
    m.n_ff        = 512;
    m.n_vocab     = 248320;
    m.n_ctx_train = 262144;
    m.rms_eps     = 1e-6f;
    m.rope_theta  = 1e7f;
    m.rope_scale  = 1.0f;
    MetaKV kv(m);
    kv.set("full_attention_interval", "4")
      .set("hc_count", "4")
      .set("hc_lowrank", "256")
      .set("heads_per_ngram", "8")
      .set("hidden_act", "silu")
      .set("indexer_budget", "2048")
      .set("indexer_compress_ratio", "4")
      .set("indexer_head_dim", "128")
      .set("indexer_n_heads", "4")
      .set("layer_types", "linear_attention linear_attention linear_attention full_attention")
      .set("linear_conv_kernel_dim", "4")
      .set("linear_key_head_dim", "128")
      .set("linear_num_key_heads", "16")
      .set("linear_num_value_heads", "32")
      .set("linear_value_head_dim", "128")
      .set("make_ngram_vocab_size_divisible_by", "128")
      .set("moe_intermediate_size", "512")
      .set("mtp_num_hidden_layers", with_df2 ? "0" : "1")
      .set("ngram_size", "3")
      .set("ngram_vocab_size_base", "20000000")
      .set("num_experts", "256")
      .set("num_experts_per_tok", "8")
      .set("output_gate_type", "sigmoid")
      .set("partial_rotary_factor", "0.25")
      .set("ple_conv_kernel_size", "4")
      .set("ple_embed_dim", "2048")
      .set("ple_layer_ids", "1")
      .set("shared_expert_intermediate_size", "512")
      .set("split_ngram_parts", "128")
      .set("rope_parameters.partial_rotary_factor", "0.25")
      .set("eos_token_id", "248044");
    if (with_df2) {
        kv.set("draft.architectures", "DFlash2DraftModel")
          .set("draft.num_hidden_layers", "2")
          .set("draft.head_dim", "128")
          .set("draft.num_attention_heads", "16")
          .set("draft.num_key_value_heads", "2")
          .set("draft.intermediate_size", "6144")
          .set("draft.rms_norm_eps", "1e-06")
          .set("draft.rope_theta", "10000000")
          .set("draft.vocab_size", "248320")
          .set("draft.dflash_config.target_layer_ids", "0 1 2")
          .set("draft.dflash_config.block_size", "8")
          .set("draft.dflash_config.mask_token_id", "248070")
          .set("draft.dflash_config.selector_rank", "64")
          .set("draft.dflash_config.selector_top_k", "8")
          .set("draft.dflash_config.conv_kernel_size", "2")
          .set("draft.dflash_config.conv_group_size", "16")
          .set("draft.sliding_window", "2048");
    }
    return kv;
}

MetaKV qwen35_27b_meta(bool with_df2, const char* quant = "fp8_e4m3") {
    RadModelMeta m{};
    m.arch_id     = "qwen35";
    m.name        = "matrix-qwen35-27b";
    m.quant       = quant;
    m.n_layers    = 4;
    m.n_embd      = 5120;
    m.n_head      = 24;
    m.n_head_kv   = 4;
    m.head_dim    = 256;
    m.n_ff        = 17408;
    m.n_vocab     = 248320;
    m.n_ctx_train = 262144;
    m.rms_eps     = 1e-6f;
    m.rope_theta  = 1e7f;
    m.rope_scale  = 1.0f;
    MetaKV kv(m);
    kv.set("qwen35.full_attention_interval", "4")
      .set("qwen35.rope.dimension_count", "64")
      .set("qwen35.ssm.state_size", "128")
      .set("qwen35.ssm.group_count", "16")
      .set("qwen35.ssm.time_step_rank", "48")
      .set("qwen35.ssm.inner_size", "6144")
      .set("qwen35.ssm.conv_kernel", "4");
    if (std::strcmp(quant, "w8a8_fwht128") == 0) {
        kv.set("quantization_config.quant_method", "w8a8")
          .set("quantization_config.fmt", "fwht128");
    }
    if (with_df2) {
        kv.set("draft.architectures", "DFlash2DraftModel")
          .set("draft.num_hidden_layers", "2")
          .set("draft.head_dim", "128")
          .set("draft.num_attention_heads", "32")
          .set("draft.num_key_value_heads", "8")
          .set("draft.intermediate_size", "8192")
          .set("draft.rms_norm_eps", "1e-06")
          .set("draft.rope_theta", "10000000")
          .set("draft.vocab_size", "248320")
          .set("draft.dflash_config.target_layer_ids", "0 1 2 3")
          .set("draft.dflash_config.block_size", "8")
          .set("draft.dflash_config.mask_token_id", "248070")
          .set("draft.dflash_config.selector_rank", "64")
          .set("draft.dflash_config.selector_top_k", "8")
          .set("draft.dflash_config.conv_kernel_size", "2")
          .set("draft.dflash_config.conv_group_size", "16");
    }
    return kv;
}

MetaKV qwen35_35b_moe_meta(const char* quant = "fp8_e4m3") {
    RadModelMeta m{};
    m.arch_id       = "qwen35moe";
    m.name          = "matrix-qwen35-35b-a3b";
    m.quant         = quant;
    m.n_layers      = 4;
    m.n_embd        = 2048;
    m.n_head        = 16;
    m.n_head_kv     = 2;
    m.head_dim      = 256;
    m.n_ff          = 512;
    m.n_expert      = 256;
    m.n_expert_used = 8;
    m.n_vocab       = 248320;
    m.n_ctx_train   = 262144;
    m.rms_eps       = 1e-6f;
    m.rope_theta    = 1e7f;
    m.rope_scale    = 1.0f;
    MetaKV kv(m);
    kv.set("qwen35.full_attention_interval", "4")
      .set("qwen35.rope.dimension_count", "64")
      .set("qwen35.ssm.state_size", "128")
      .set("qwen35.ssm.group_count", "16")
      .set("qwen35.ssm.time_step_rank", "32")
      .set("qwen35.ssm.inner_size", "4096")
      .set("qwen35.ssm.conv_kernel", "4")
      .set("shared_expert_intermediate_size", "512");
    if (std::strcmp(quant, "w8a8_fwht128") == 0) {
        kv.set("quantization_config.quant_method", "w8a8")
          .set("quantization_config.fmt", "fwht128");
    }
    return kv;
}

MetaKV gemma4_26b_moe_meta() {
    RadModelMeta m{};
    m.arch_id     = "gemma4";
    m.name        = "matrix-gemma4-26b-a4b";
    m.quant       = "";
    m.n_layers    = 6;
    m.n_embd      = 2816;
    m.n_head      = 16;
    m.n_head_kv   = 8;
    m.head_dim    = 256;
    m.n_ff        = 2176; /* padded to 128-col blocks for IQ8R trunk */
    m.n_vocab     = 262144;
    m.n_ctx_train = 262144;
    m.rms_eps     = 1e-6f;
    m.rope_theta  = 1e6f;
    m.rope_scale  = 1.0f;
    MetaKV kv(m);
    kv.set("layer_types",
           "sliding_attention sliding_attention sliding_attention "
           "sliding_attention sliding_attention full_attention")
      .set("sliding_window", "1024")
      .set("global_head_dim", "512")
      .set("num_global_key_value_heads", "2")
      .set("rope_parameters.sliding_attention.rope_theta", "10000")
      .set("rope_parameters.sliding_attention.rope_type", "default")
      .set("rope_parameters.full_attention.rope_theta", "1000000")
      .set("rope_parameters.full_attention.rope_type", "proportional")
      .set("rope_parameters.full_attention.partial_rotary_factor", "0.25")
      .set("num_kv_shared_layers", "0")
      .set("final_logit_softcapping", "30")
      .set("full_attention_interval", "6")
      .set("attention_k_eq_v", "1")
      .set("enable_moe_block", "1")
      .set("num_experts", "128")
      .set("top_k_experts", "8")
      .set("moe_intermediate_size", "704")
      .set("hidden_activation", "gelu_pytorch_tanh");
    return kv;
}

MetaKV gemma4_31b_meta(const char* quant = "bf16", bool compressed = false) {
    RadModelMeta m{};
    m.arch_id     = "gemma4";
    m.name        = "matrix-gemma4-31b";
    m.quant       = quant;
    m.n_layers    = 6;
    m.n_embd      = 5376;
    m.n_head      = 32;
    m.n_head_kv   = 16;
    m.head_dim    = 256;
    m.n_ff        = 21504;
    m.n_vocab     = 262144;
    m.n_ctx_train = 262144;
    m.rms_eps     = 1e-6f;
    m.rope_theta  = 1e6f;
    m.rope_scale  = 1.0f;
    MetaKV kv(m);
    kv.set("sliding_window", "1024")
      .set("global_head_dim", "512")
      .set("num_global_key_value_heads", "4")
      .set("rope_parameters.sliding_attention.rope_theta", "10000")
      .set("rope_parameters.full_attention.rope_theta", "1000000")
      .set("rope_parameters.full_attention.partial_rotary_factor", "0.25")
      .set("num_kv_shared_layers", "0")
      .set("final_logit_softcapping", "30")
      .set("full_attention_interval", "6")
      .set("attention_k_eq_v", "1")
      .set("hidden_activation", "gelu_pytorch_tanh");
    if (compressed) kv.set("quantization_config.quant_method", "compressed-tensors");
    return kv;
}

MetaKV ernie55_meta() {
    RadModelMeta m{};
    m.arch_id     = "ernie55";
    m.name        = "matrix-ernie55";
    m.quant       = "";
    m.n_layers    = 43;
    m.n_embd      = 4096;
    m.n_vocab     = 201216;
    m.rms_eps     = 1e-6f;
    MetaKV kv(m);
    kv.set("hc_mult", "4")
      .set("n_routed_experts", "512")
      .set("num_experts_per_tok", "10")
      .set("moe_latent_size", "2048")
      .set("first_k_dense_replace", "1")
      .set("index_topk", "2048")
      .set("sliding_window", "128");
    return kv;
}

MetaKV nemochonk_meta(bool with_vision = false) {
    RadModelMeta m{};
    m.arch_id     = "mistrallarge5";
    m.name        = "matrix-nemochonk-nano";
    m.quant       = "";
    m.n_layers    = 9;
    m.n_embd      = 3072;
    m.n_head      = 16;
    m.n_head_kv   = 1;
    m.head_dim    = 256;
    m.n_ff        = 12288;
    m.n_vocab     = 262144;
    m.n_ctx_train = 1048576;
    m.rms_eps     = 1e-5f;
    m.rope_theta  = 10000.0f;
    m.rope_scale  = 1.0f;
    MetaKV kv(m);
    kv.set("hybrid_layer_pattern", "M-M*EMEM-")
      .set("layer_naming_convention", "megatron")
      .set("tied_embeddings", "0")
      .set("nope", "nope")
      .set("ffn_type", "squared_relu")
      .set("squared_relu_tanh_clamp_scale", "16")
      .set("unemb_logits_in_fp32", "1")
      .set("ssmax_scaling", "0")
      .set("lerope", "0")
      .set("dsa.topk", "2048")
      .set("dsa.n_heads", "4")
      .set("dsa.head_dim", "128")
      .set("dsa.rope_head_dim", "0")
      .set("dsa.match_nope", "1")
      .set("dsa.ssmax_scaling", "0")
      .set("dsa.norm_eps", "1e-6")
      .set("dsa.sharing", "off off off full off off off off off")
      .set("dsa.fp8_indexer", "1")
      .set("dsa.fp8_kv_cache", "1")
      .set("moe.expert_parallel", "1")
      .set("moe.route_every_n", "1")
      .set("moe.first_k_dense_replace", "0")
      .set("moe.num_experts", "512")
      .set("moe.num_experts_per_tok", "10")
      .set("moe.num_expert_groups", "1")
      .set("moe.num_expert_groups_per_tok", "1")
      .set("moe.routed_scale", "3.16")
      .set("moe.expert_hidden_dim", "4096")
      .set("moe.num_shared_experts", "1")
      .set("moe.expert_latent_dim", "768")
      .set("moe.expert_latent_rms_norm", "1")
      .set("moe.shortcut_moe_pos1", "1")
      .set("moe.experts_fake_quant", "mxfp4")
      .set("moe.renorm_strategy", "NORMALIZED_SIGMOID")
      .set("moe.use_load_balancing_bias", "1")
      .set("moe.router_bias_space", "score")
      .set("gdp.n_qk_heads", "24")
      .set("gdp.n_v_heads", "24")
      .set("gdp.qk_head_dim", "128")
      .set("gdp.v_head_dim", "64")
      .set("gdp.conv_kernel_size", "4")
      .set("gdp.output_gate", "mamba2")
      .set("gdp.decay.activation", "softplus")
      .set("gdp.num_householder", "3")
      .set("residual.wide_residual.num_residuals", "3")
      .set("residual.wide_residual.wide_embedding", "0")
      .set("residual.wide_residual.write_init_scale", "0.01")
      .set("residual.wide_residual.retention.init", "0.999")
      .set("residual.wide_residual.retention.max_forget", "0.1")
      .set("mtp.n_layers", "1")
      .set("mtp.depth", "3");
    if (with_vision) {
        kv.set("vision_encoder.image_token_id", "10")
          .set("vision_encoder.image_break_token_id", "12")
          .set("vision_encoder.image_end_token_id", "13")
          .set("vision_encoder.intermediate_size", "6144")
          .set("vision_encoder.num_hidden_layers", "2")
          .set("vision_encoder.num_attention_heads", "16")
          .set("vision_encoder.mm_projector_id", "patch_merge")
          .set("vision_encoder.spatial_merge_size", "2")
          .set("vision_encoder.hidden_size", "2048")
          .set("vision_encoder.num_channels", "3")
          .set("vision_encoder.image_size", "1540")
          .set("vision_encoder.max_image_size", "1540")
          .set("vision_encoder.patch_size", "14")
          .set("vision_encoder.rope_theta", "10000.0")
          .set("vision_encoder.add_pre_mm_projector_layer_norm", "1")
          .set("vision_encoder.adapter_bias", "0")
          .set("vision_encoder.projector_gelu_tanh_approximate", "1")
          .set("mistral.params_json", "1")
          .set("vision_config.patch_size", "14")
          .set("vision_config.image_size", "1540");
    }
    return kv;
}

const char* kQwen35Iq8rRecipe =
    "dflash.draft_head.weight      rtn codes=u2 zero=u8 group=128 scale=f16\n"
    "dflash.fc.weight              rtn codes=i8 group=128 scale=bf16 transform=fwht128 clamp=sym\n"
    "dflash.blk.*.attn_q.weight    rtn codes=i8 group=128 scale=bf16 transform=fwht128 clamp=sym\n"
    "dflash.blk.*.attn_k.weight    rtn codes=i8 group=128 scale=bf16 transform=fwht128 clamp=sym\n"
    "dflash.blk.*.attn_v.weight    rtn codes=i8 group=128 scale=bf16 transform=fwht128 clamp=sym\n"
    "dflash.blk.*.attn_output.weight rtn codes=i8 group=128 scale=bf16 transform=fwht128 clamp=sym\n"
    "dflash.blk.*.ffn_gate_up.weight rtn codes=i8 group=128 scale=bf16 transform=fwht128 clamp=sym\n"
    "dflash.blk.*.ffn_down.weight  rtn codes=i8 group=128 scale=bf16 transform=fwht128 clamp=sym\n"
    "blk.*.attn_qg.weight          rtn codes=i8 group=128 scale=bf16 transform=fwht128 clamp=sym\n"
    "blk.*.attn_k.weight           rtn codes=i8 group=128 scale=bf16 transform=fwht128 clamp=sym\n"
    "blk.*.attn_v.weight           rtn codes=i8 group=128 scale=bf16 transform=fwht128 clamp=sym\n"
    "blk.*.attn_output.weight      rtn codes=i8 group=128 scale=bf16 transform=fwht128 clamp=sym\n"
    "blk.*.ssm_in*.weight          rtn codes=i8 group=128 scale=bf16 transform=fwht128 clamp=sym\n"
    "blk.*.ssm_out.weight          rtn codes=i8 group=128 scale=bf16 transform=fwht128 clamp=sym\n"
    "blk.*.ffn_gate_up.weight      rtn codes=i8 group=128 scale=bf16 transform=fwht128 clamp=sym\n"
    "blk.*.ffn_down.weight         rtn codes=i8 group=128 scale=bf16 transform=fwht128 clamp=sym\n"
    "blk.*.ffn_gate_up_shexp.weight rtn codes=i8 group=128 scale=bf16 transform=fwht128 clamp=sym\n"
    "blk.*.ffn_down_shexp.weight   rtn codes=i8 group=128 scale=bf16 transform=fwht128 clamp=sym\n"
    "blk.*.ffn_gate_up_exps.*.weight rtn codes=i8 group=128 scale=bf16 transform=fwht128 clamp=sym\n"
    "blk.*.ffn_down_exps.*.weight  rtn codes=i8 group=128 scale=bf16 transform=fwht128 clamp=sym\n"
    "output.weight                 rtn codes=i8 group=128 scale=bf16 clamp=sym\n";

const char* kQwen35IqrV4MoeRecipe =
    "blk.*.attn_qg.weight          rtn codes=i8 group=128 scale=bf16 transform=fwht128 clamp=sym\n"
    "blk.*.attn_k.weight           rtn codes=i8 group=128 scale=bf16 transform=fwht128 clamp=sym\n"
    "blk.*.attn_v.weight           rtn codes=i8 group=128 scale=bf16 transform=fwht128 clamp=sym\n"
    "blk.*.attn_output.weight      rtn codes=i8 group=128 scale=bf16 transform=fwht128 clamp=sym\n"
    "blk.*.ssm_in*.weight          rtn codes=i8 group=128 scale=bf16 transform=fwht128 clamp=sym\n"
    "blk.*.ssm_out.weight          rtn codes=i8 group=128 scale=bf16 transform=fwht128 clamp=sym\n"
    "blk.*.ffn_gate_up_shexp.weight rtn codes=i8 group=128 scale=bf16 transform=fwht128 clamp=sym\n"
    "blk.*.ffn_down_shexp.weight   rtn codes=i8 group=128 scale=bf16 transform=fwht128 clamp=sym\n"
    "blk.*.ffn_gate_up_exps.*.weight gptq codes=u4 tcq=16 tcq_code=mad tcq_rows=128 block=1x* scale=f32 transform=fwht128\n"
    "blk.*.ffn_down_exps.*.weight  gptq table=w4nl group=64 scale=fp8_e4m3 scale2=f32 block2=*x* scale2_value=0.0001220703125 transform=fwht128\n"
    "output.weight                 rtn codes=i8 group=128 scale=bf16 clamp=sym\n";

const char* kQwen4PlainAuxRecipe =
    "blk.*.qsa_qk.weight           cast dtype=bf16\n";

const char* kNemochonkNativeRecipe =
    "blk.*.ffn_down.weight           cast dtype=bf16\n"
    "blk.*.ffn_gate_up_exps.*.weight rtn codes=fp4_e2m1 group=32 scale=e8m0\n"
    "blk.*.ffn_down_exps.*.weight    rtn codes=fp4_e2m1 group=32 scale=e8m0\n";

}  /* namespace */

TEST(declare_matrix_qwen4_35b_a3b) {
    std::string kdir;
    const auto libs = discover_gpu_libs(&kdir);
    if (libs.empty()) SKIP("no GPU kernel library found in %s", kdir.c_str());

    for (const std::string& lib : libs) {
        BackendEnv env;
        REQUIRE(env.init(kdir, lib));
        std::string why;
        CompiledRecipe iqr_v4, iq5r, iq8r;
        REQUIRE(iqr_v4.load_file("qwen4-35b-a3b-df2.recipe", env.reg, &why));
        REQUIRE(iqr_v4.load_file("qwen4-35b-a3b-iqr-v4.recipe", env.reg, &why));
        REQUIRE(iqr_v4.load_text(kQwen4PlainAuxRecipe, "inline:qwen4-aux", env.reg, &why));
        REQUIRE(iq5r.load_file("qwen4-35b-a3b-iq5r-df2.recipe", env.reg, &why));
        REQUIRE(iq5r.load_text(kQwen4PlainAuxRecipe, "inline:qwen4-aux", env.reg, &why));
        REQUIRE(iq8r.load_file("qwen4-35b-a3b-df2.recipe", env.reg, &why));
        REQUIRE(iq8r.load_file("qwen4-35b-a3b-iq8r.recipe", env.reg, &why));
        REQUIRE(iq8r.load_text(kQwen4PlainAuxRecipe, "inline:qwen4-aux", env.reg, &why));

        const bool audit_all = std::getenv("RAD_DECLARE_MATRIX_ALL_ARCHS") != nullptr;
        const std::vector<uint32_t> kvs = {
            (uint32_t)RAD_BF16, (uint32_t)RAD_I8, (uint32_t)RAD_I6R, (uint32_t)RAD_I4R
#ifdef RAD_OMNI_ONLY
            , (uint32_t)RAD_I6_4R
#endif
        };
        for (uint32_t kv : kvs) {
            if (rad_kvr_is_rot_kv(kv) && lib != "libr4d" && lib != "libbw") continue;
            for (int tp : { 1, 2 }) {
                /* On libbw (v3.2.0 Phase 0C audit):
                 *   - qwen4-35b-a3b-iq5r-df2 tp=1 (bf16 & i8 KV) passes 100% today!
                 *   - Remaining Phase 2/4 libbw parity gaps:
                 *       * hc_read mix=e4m3 (used by iqr-v4 & iq8r recipes; iq5r uses bf16 mix)
                 *       * moe_gemm_q dtype=w4nl64a8i8h (legacy nl64 LUT recipe)
                 *       * ar_hc_write (TP=2 p2p fused all-reduce + hc_write)
                 *       * mtp_enter (serial MTP path in qwen4-35b-a3b-iqr-v4-mtp)
                 *     Set RAD_DECLARE_MATRIX_ALL_ARCHS=1 to audit these known future gaps. */
                const bool bw_gap_tp2 = (lib == "libbw" && tp > 1 && !audit_all);
                const bool bw_gap_e4m3_nl64 = (lib == "libbw" && !audit_all);
                if (!bw_gap_tp2) {
                    check_declare_case(env, "qwen4-35b-a3b-iq5r-df2", "qwen4exp_fp8",
                                       qwen4_35b_a3b_meta(true), iq5r, kv, tp, /*max_spec=*/7);
                    /* Qwen3.8-Flash-Next (gqa=12 at TP=1/2, head_dim=256) on both libr4d & libbw. */
                    MetaKV fn = qwen4_35b_a3b_meta(true);
                    fn.m.name = "matrix-qwen38-flash-next";
                    fn.m.n_head = 24;
                    fn.m.n_head_kv = 2;
                    check_declare_case(env, "qwen38-flash-next-iq5r-df2", "qwen4exp_fp8",
                                       fn, iq5r, kv, tp, /*max_spec=*/7);
                }
                if (!bw_gap_e4m3_nl64) {
                    check_declare_case(env, "qwen4-35b-a3b-iqr-v4-df2", "qwen4exp_fp8",
                                       qwen4_35b_a3b_meta(true), iqr_v4, kv, tp, /*max_spec=*/7);
                    check_declare_case(env, "qwen4-35b-a3b-iq8r-df2", "qwen4exp_fp8",
                                       qwen4_35b_a3b_meta(true), iq8r, kv, tp, /*max_spec=*/7);
                }
            }
            if (lib != "libbw" || audit_all) {
                check_declare_case(env, "qwen4-35b-a3b-iqr-v4-mtp", "qwen4exp_fp8",
                                   qwen4_35b_a3b_meta(false), iqr_v4, kv, 1, /*max_spec=*/3);
            }
        }
    }
}

TEST(declare_matrix_qwen35_dense_and_moe) {
    std::string kdir;
    const auto libs = discover_gpu_libs(&kdir);
    if (libs.empty()) SKIP("no GPU kernel library found in %s", kdir.c_str());

    for (const std::string& lib : libs) {
        BackendEnv env;
        REQUIRE(env.init(kdir, lib));
        std::string why;
        CompiledRecipe iq8r, iqr_dense, iqr_moe;
        REQUIRE(iq8r.load_text(kQwen35Iq8rRecipe, "inline:q35-iq8r", env.reg, &why));
        REQUIRE(iqr_dense.load_file("q38-27b-iq4r-v4.recipe", env.reg, &why));
        REQUIRE(iqr_dense.load_text(
            "blk.*.ssm_in_ba.weight rtn codes=i8 group=128 scale=bf16 transform=fwht128 clamp=sym\n"
            "output.weight          rtn codes=i8 group=128 scale=bf16 clamp=sym\n",
            "inline:q35-iq4r-aux", env.reg, &why));
        REQUIRE(iqr_moe.load_text(kQwen35IqrV4MoeRecipe, "inline:q35-iqr-v4", env.reg, &why));

        const bool audit_all = std::getenv("RAD_DECLARE_MATRIX_ALL_ARCHS") != nullptr;
        const std::vector<uint32_t> kvs = {
            (uint32_t)RAD_BF16, (uint32_t)RAD_I8, (uint32_t)RAD_I6R, (uint32_t)RAD_I4R
#ifdef RAD_OMNI_ONLY
            , (uint32_t)RAD_I6_4R
#endif
        };
        for (uint32_t kv : kvs) {
            if (rad_kvr_is_rot_kv(kv) && lib != "libr4d" && lib != "libbw") continue;
            for (int tp : { 1, 2 }) {
                /* On libbw (v3.2.0 Phase 0C audit):
                 *   - qwen35-27b-iq8r-df2 tp=1, qwen35-27b-iq4r-v4 tp=1, and qwen35-35b-moe-iq8r tp=1
                 *     all pass 100% today on both bf16 & i8 KV!
                 *   - Remaining Phase 2/4 libbw parity gaps:
                 *       * ar_rmsnorm_quant_fp8 (TP=2 p2p fused AR+rmsnorm+quant_fp8 in qwen35_fp8)
                 *       * moe_gemm_q dtype=w4nl64a8i8h (legacy nl64 LUT recipe in qwen35-35b-moe-iqr-v4)
                 *     Set RAD_DECLARE_MATRIX_ALL_ARCHS=1 to audit these known future gaps. */
                if (lib == "libbw" && tp > 1 && !audit_all) continue;
                check_declare_case(env, "qwen35-27b-iq8r-df2", "qwen35_fp8",
                                   qwen35_27b_meta(true, "w8a8_fwht128"), iq8r, kv, tp, /*max_spec=*/7);
                check_declare_case(env, "qwen35-27b-iq4r-v4", "qwen35_fp8",
                                   qwen35_27b_meta(false, "w8a8_fwht128"), iqr_dense, kv, tp);
            }
            if (lib != "libbw" || audit_all) {
                check_declare_case(env, "qwen35-35b-moe-iqr-v4", "qwen35_fp8",
                                   qwen35_35b_moe_meta("w8a8_fwht128"), iqr_moe, kv, 1);
            }
            check_declare_case(env, "qwen35-35b-moe-iq8r", "qwen35_fp8",
                               qwen35_35b_moe_meta("w8a8_fwht128"), iq8r, kv, 1);
        }
    }
}

TEST(declare_matrix_gemma4) {
    std::string kdir;
    const auto libs = discover_gpu_libs(&kdir);
    if (libs.empty()) SKIP("no GPU kernel library found in %s", kdir.c_str());

    for (const std::string& lib : libs) {
        BackendEnv env;
        REQUIRE(env.init(kdir, lib));
        std::string why;
        CompiledRecipe empty_r, gem4_i8g, gem4_moe_iq8r;
        REQUIRE(gem4_i8g.load_file("gemma4-12b-i8g.recipe", env.reg, &why));
        REQUIRE(gem4_moe_iq8r.load_file("gemma4-26b-a4b-iq8r-v4-i8e.recipe", env.reg, &why));

        const std::vector<uint32_t> kvs = {
            (uint32_t)RAD_BF16, (uint32_t)RAD_I8, (uint32_t)RAD_I6R, (uint32_t)RAD_I4R
#ifdef RAD_OMNI_ONLY
            , (uint32_t)RAD_I6_4R
#endif
        };
        for (uint32_t kv : kvs) {
            if (rad_kvr_is_rot_kv(kv) && lib != "libr4d" && lib != "libbw") continue;
            check_declare_case(env, "gemma4-31b-bf16", "gemma4_bf16",
                               gemma4_31b_meta("bf16"), empty_r, kv, 1);
            check_declare_case(env, "gemma4-31b-i8g", "gemma4_bf16",
                               gemma4_31b_meta("", true), gem4_i8g, kv, 1);
            check_declare_case(env, "gemma4-26b-moe-iq8r", "gemma4",
                               gemma4_26b_moe_meta(), gem4_moe_iq8r, kv, 1);
        }
    }
}

/* Wave 2 (ABI 52): ernie55 IQ8R+MXFP4 + NemoChonk (mistrallarge5) across TP=1,2,4. */
TEST(declare_matrix_ernie55_and_nemochonk) {
    std::string kdir;
    const auto libs = discover_gpu_libs(&kdir);
    if (libs.empty()) SKIP("no GPU kernel library found in %s", kdir.c_str());

    const bool audit_all = std::getenv("RAD_DECLARE_MATRIX_ALL_ARCHS") != nullptr;
    int tested = 0;
    for (const std::string& lib : libs) {
        if (lib != "libr4d" && !audit_all) continue;
        ++tested;
        BackendEnv env;
        REQUIRE(env.init(kdir, lib));
        std::string why;
        CompiledRecipe ernie_iq8r, chonk_native, chonk_iq8r, chonk_iq8r_head;
        REQUIRE(ernie_iq8r.load_file("ernie55-iq8r.recipe", env.reg, &why));
        REQUIRE(ernie_iq8r.load_text(
            "blk.*.ffn_gate_up_exps.*.weight rtn codes=fp4_e2m1 group=32 scale=e8m0\n"
            "blk.*.ffn_down_exps.*.weight    rtn codes=fp4_e2m1 group=32 scale=e8m0\n",
            "inline:ernie55-native-mxfp4", env.reg, &why));
        REQUIRE(chonk_native.load_text(kNemochonkNativeRecipe, "inline:chonk-native", env.reg, &why));
        REQUIRE(chonk_iq8r.load_file("nemochonk-nano-iq8r.recipe", env.reg, &why));
        REQUIRE(chonk_iq8r.load_text(
            "blk.*.ffn_latent_out.weight    cast dtype=bf16\n"
            "blk.*.ffn_down_shexp.weight    cast dtype=bf16\n"
            "blk.*.ffn_gate_up_exps.*.weight rtn codes=fp4_e2m1 group=32 scale=e8m0\n"
            "blk.*.ffn_down_exps.*.weight    rtn codes=fp4_e2m1 group=32 scale=e8m0\n",
            "inline:chonk-mxfp4", env.reg, &why));
        REQUIRE(chonk_iq8r_head.load_file("nemochonk-nano-iq8r-head.recipe", env.reg, &why));
        REQUIRE(chonk_iq8r_head.load_text(
            "blk.*.ffn_gate_up_exps.*.weight     rtn codes=fp4_e2m1 group=32 scale=e8m0\n"
            "blk.*.ffn_down_exps.*.weight        rtn codes=fp4_e2m1 group=32 scale=e8m0\n"
            "mtp.blk.*.ffn_gate_up_exps.*.weight rtn codes=fp4_e2m1 group=32 scale=e8m0\n"
            "mtp.blk.*.ffn_down_exps.*.weight    rtn codes=fp4_e2m1 group=32 scale=e8m0\n",
            "inline:chonk-head-mxfp4", env.reg, &why));

        check_declare_case(env, "ernie55-iq8r-mxfp4", "ernie55",
                           ernie55_meta(), ernie_iq8r, RAD_BF16, 1);
        check_declare_case(env, "nemochonk-nano-native", "mistrallarge5",
                           nemochonk_meta(), chonk_native, RAD_BF16, 1);
        {
            MetaKV cm = nemochonk_meta();
            cm.set("quantization_config.quant_method", "w8a8")
              .set("quantization_config.fmt", "fwht128");
            check_declare_case(env, "nemochonk-nano-iq8r", "mistrallarge5",
                               cm, chonk_iq8r, RAD_BF16, 1);
            for (int tp : { 1, 2, 4 }) {
                check_declare_case(env, "nemochonk-nano-iq8r-head-mtp", "mistrallarge5",
                                   cm, chonk_iq8r_head, RAD_BF16, tp, /*max_spec=*/3);
                check_declare_case(env, "nemochonk-nano-iq8r-head-mtp-fp8kv", "mistrallarge5",
                                   cm, chonk_iq8r_head, RAD_F8E4M3, tp, /*max_spec=*/3);
            }
        }
    }
    if (tested == 0) SKIP("ernie55 device kernels are libr4d-only (mistrallarge5 is covered on libbw in declare_matrix_mistrallarge5_blackwell; set RAD_DECLARE_MATRIX_ALL_ARCHS=1 to audit other backends)");
}

/* Phase 1 EXL3 / KTQ: Gemma-4-31B-it KTQ declaration with control_vector OFF and HATS/CAST active. */
TEST(declare_matrix_gemma4_ktq) {
    std::string kdir;
    const auto libs = discover_gpu_libs(&kdir);
    if (libs.empty()) SKIP("no GPU kernel library found in %s", kdir.c_str());

    int tested = 0;
    for (const std::string& lib : libs) {
        if (lib != "libr4d" && lib != "libbw") continue;
        if (lib == "libr4d" && !fs::exists(fs::path(kdir) / "ktqi.so")) continue;
        ++tested;
        BackendEnv env;
        REQUIRE(env.init(kdir, lib));
        const Plugin* ap = env.arch_plugin("gemma4_ktq");
        REQUIRE(ap != nullptr && ap->arch_declare != nullptr);

        auto run_ktq_case = [&](const char* label, uint32_t kv_dtype, int tp, const RadControlVector* cv) {
            MetaKV mk = gemma4_31b_meta("ktq", /*compressed=*/false);
            mk.set("ktq.act.*", "a8g128");
            const RadModelMeta* meta = mk.meta();
            RadBuildCtx c2{};
            c2.rank = 0;
            c2.world_size = tp;
            c2.max_tok = 2048;
            c2.max_seqs = 8;
            c2.max_ctx = 32768;
            c2.max_spec = 0;
            c2.kv_dtype = kv_dtype;
            c2.cvec = cv;

            Builder b2(env.reg, *meta, c2);
            b2.set_instances(false);
            b2.set_allow_unsized_sources(true);
            b2.set_sources([&](const std::string& name, const Program&, WeightSource* out) -> int {
                if (name.rfind("output.k", 0) == 0) return RAD_E_NOTFOUND;
                const bool is_norm = name.find("norm") != std::string::npos ||
                                     name.find("layer_scalar") != std::string::npos;
                if (is_norm) {
                    out->enc = rad_enc_plain(RAD_BF16);
                    out->rank = 0;
                    return RAD_OK;
                }
                if (name == "token_embd.weight") {
                    out->enc = rad_enc_plain(RAD_BF16);
                    out->rank = 0;
                    return RAD_OK;
                }
                if (name == "output.weight") {
                    if (ktqi_encoding_make_r16(90 /* 5.625 */, KTQI_CB_MAD, 0,
                                               meta->n_vocab, meta->n_embd, &out->enc) != RAD_OK)
                        return RAD_E_INVAL;
                    out->rank = 2;
                    out->shape[0] = meta->n_vocab;
                    out->shape[1] = meta->n_embd;
                    return RAD_OK;
                }
                const bool is_global_l = (name.find("blk.5.") == 0);
                const int64_t hd = is_global_l ? 512 : meta->head_dim;
                const int64_t nk = is_global_l ? 4   : meta->n_head_kv;
                int64_t rows = meta->n_embd, cols = meta->n_embd;
                int stacked = 0;
                if (name.find("ffn_gate_up") != std::string::npos) {
                    rows = 2 * meta->n_ff; cols = meta->n_embd; stacked = 1;
                } else if (name.find("ffn_down") != std::string::npos) {
                    rows = meta->n_embd; cols = meta->n_ff;
                } else if (name.find("attn_q.") != std::string::npos) {
                    rows = meta->n_head * hd; cols = meta->n_embd;
                } else if (name.find("attn_k.") != std::string::npos || name.find("attn_v.") != std::string::npos) {
                    rows = nk * hd; cols = meta->n_embd;
                } else if (name.find("attn_o.") != std::string::npos) {
                    rows = meta->n_embd; cols = meta->n_head * hd;
                } else {
                    return RAD_E_NOTFOUND;
                }
                if (ktqi_encoding_make(66 /* 4.125 */, KTQI_CB_MAD, stacked, rows, cols, &out->enc) != RAD_OK)
                    return RAD_E_INVAL;
                out->rank = 2;
                out->shape[0] = rows;
                out->shape[1] = cols;
                return RAD_OK;
            });

            const int rc = ap->arch_declare(&b2, meta, &c2);
            const int frc = rc == RAD_OK ? b2.finish() : rc;
            const auto misses = b2.program().device_holes(/*host_backend=*/false);
            if (rc != RAD_OK || frc != RAD_OK || !b2.errors().empty() || !misses.empty()) {
                std::ostringstream os;
                os << "[" << env.lib_stem << "] " << label << " tp=" << tp << ": rc=" << rc
                   << " frc=" << frc << " errs=" << b2.errors().size()
                   << " misses=" << misses.size();
                if (!b2.errors().empty()) os << " err='" << b2.errors().front() << "'";
                for (size_t i = 0; i < std::min<size_t>(misses.size(), 6); ++i)
                    os << "\n    " << misses[i]->line();
                ::radtest::fail(__FILE__, __LINE__, os.str());
                return;
            }
            bool saw_ktqi_dense = false, saw_cast_route = false, saw_cast_add = false;
            int gemm_nt_count = 0, junction_count = 0, sandwich_aq_count = 0;
            for (const auto& op : b2.program().ops) {
                if (op.op == "ktqi_dense") saw_ktqi_dense = true;
                if (op.op == "gemm_nt") ++gemm_nt_count;
                if (op.op == "hc_cast_route") saw_cast_route = true;
                if (op.op == "hc_cast_add") saw_cast_add = true;
                if (op.op == "rmsnorm_quant_i8" || op.op == "rmsnorm_quant_i8g" ||
                    op.op == "rmsnorm_had_quant_i8" || op.op == "rmsnorm_had_quant_i8g") {
                    ++junction_count;
                }
                if (op.op == "ktqi_actq") {
                    long long post_v = 0, scale_v = 0;
                    op.base.get_i("post", &post_v);
                    op.base.get_i("scale", &scale_v);
                    if (post_v != 0 || scale_v != 0) ++sandwich_aq_count;
                }
            }
            CHECK(saw_ktqi_dense);
            CHECK_EQ(gemm_nt_count, 0);
            if (cv) {
                CHECK(saw_cast_route);
                CHECK(saw_cast_add);
                CHECK_EQ(junction_count, 0);
                CHECK_EQ(sandwich_aq_count, 0);
            } else {
                /* Non-vacuous check: baseline (no steering) MUST exercise sandwich AQ. */
                CHECK(sandwich_aq_count > 0);
            }
        };

        const std::vector<uint32_t> kvs = {
            (uint32_t)RAD_BF16, (uint32_t)RAD_I8, (uint32_t)RAD_I6R, (uint32_t)RAD_I4R
#ifdef RAD_OMNI_ONLY
            , (uint32_t)RAD_I6_4R
#endif
        };
        for (uint32_t kv : kvs) {
            if (rad_kvr_is_rot_kv(kv) && lib != "libr4d" && lib != "libbw") continue;
            run_ktq_case("gemma4-31b-ktq-base", kv, 1, nullptr);
        }
        /* HATS/CAST v3+ active (dir == nullptr -> b_proj_on == 0, b_cast_on != 0). */
        const int64_t E = 5376, n_layers = 6, n_routes = 2, n_experts = 2, max_slots = 256;
        std::vector<float>   cast_dir((size_t)(n_layers * n_experts * E), 0.1f);
        std::vector<float>   cast_router((size_t)((1 + n_routes) * E + 2 * n_routes), 0.1f);
        std::vector<int32_t> cast_rmap((size_t)(n_routes * 3), 0);
        std::vector<int32_t> cast_seq((size_t)(max_slots + 4096), 0);
        RadControlVector cv{};
        cv.n_layers          = n_layers;
        cv.n_embd            = E;
        cv.cast_dir          = cast_dir.data();
        cv.cast_router       = cast_router.data();
        cv.cast_rmap         = cast_rmap.data();
        cv.cast_seq_route    = cast_seq.data();
        cv.cast_router_layer = 2;
        cv.cast_n_routes     = n_routes;
        cv.cast_n_experts    = n_experts;
        cv.cast_max_slots    = max_slots;
        cv.cast_first        = 2;
        cv.cast_last         = 3;
        cv.cast_min_margin   = 0.05f;
        cv.cast_flags        = 1u;
        run_ktq_case("gemma4-31b-ktq-hats-cast", RAD_I8, 1, &cv);
    }
    if (tested == 0) SKIP("no libr4d+ktqi or libbw kernel library found in %s", kdir.c_str());
}

/* Muse Glimmer 1.5 (30B dense, GQA=16, sliding RoPE + full NoPE, ViT-G/14 vision + DFlash2):
 * verify zero device-band misses on BOTH libr4d(+ktqi) and libbw across TP=1/TP=2, text+vision+
 * DFlash2, standard IQ8R/IQ4R-V4 (`museglimmer`) AND KTQ (`museglimmer_ktq`), with and without
 * Omni HATS/CAST v3+ steering. */
static MetaKV muse15_30b_meta(const char* quant, bool with_vision, bool with_dflash2) {
    RadModelMeta m{};
    m.arch_id     = "museglimmer";
    m.name        = "matrix-muse15-30b";
    m.quant       = quant;
    m.n_layers    = 8;
    m.n_embd      = 6656;
    m.n_head      = 32;
    m.n_head_kv   = 2;
    m.head_dim    = 128;
    m.n_ff        = 19968;
    m.n_vocab     = 202048;
    m.n_ctx_train = 1048576;
    m.rms_eps     = 1e-5f;
    m.rope_theta  = 500000.0f;
    m.rope_scale  = 1.0f;
    MetaKV k(m);
    for (const char* pre : { "", "text_config." }) {
        k.set((std::string(pre) + "sliding_window").c_str(), "2048")
         .set((std::string(pre) + "qk_scale_factor").c_str(), "3.87")
         .set((std::string(pre) + "post_norm_eps").c_str(), "1e-8")
         .set((std::string(pre) + "output_multiplier").c_str(), "0.19611613513818404")
         .set((std::string(pre) + "final_logit_softcapping").c_str(), "20")
         .set((std::string(pre) + "rope_parameters.rope_theta").c_str(), "500000")
         .set((std::string(pre) + "rope_parameters.rope_type").c_str(), "default")
         .set((std::string(pre) + "layer_types").c_str(),
              "sliding_attention sliding_attention sliding_attention full_attention "
              "sliding_attention sliding_attention sliding_attention full_attention")
         .set((std::string(pre) + "layer_rope_theta").c_str(),
              "500000 500000 500000 0 500000 500000 500000 0");
    }
    if (std::strcmp(quant, "compressed-tensors") == 0) {
        k.set("quantization_config.quant_method", "compressed-tensors");
    }
    if (with_vision) {
        k.set("vision_config.model_type", "muse_glimmer_vision")
         .set("vision_config.num_hidden_layers", "4")
         .set("vision_config.hidden_size", "1536")
         .set("vision_config.num_attention_heads", "16")
         .set("vision_config.intermediate_size", "8960")
         .set("vision_config.patch_size", "14")
         .set("vision_config.patch_temporal", "2")
         .set("vision_config.merge_size", "2")
         .set("vision_config.pos_emb_height", "4")
         .set("vision_config.pos_emb_width", "4")
         .set("vision_config.layer_norm_eps", "1e-05")
         .set("vision_config.hidden_act", "gelu")
         .set("vision_config.rope_parameters.rope_type", "axial")
         .set("vision_config.rope_parameters.rope_theta", "10000")
         .set("vision_config.layer_types",
              "window_attention window_attention window_attention full_attention")
         .set("vision_config.use_ij_pos_encoding", "true")
         .set("projector_hidden_size", "6144")
         .set("projector_hidden_act", "gelu")
         .set("out_hidden_size", "6144");
    }
    if (with_dflash2) {
        k.set("draft.architectures", "DFlash2DraftModel")
         .set("draft.num_hidden_layers", "5")
         .set("draft.hidden_size", "6656")
         .set("draft.intermediate_size", "19968")
         .set("draft.num_attention_heads", "32")
         .set("draft.num_key_value_heads", "8")
         .set("draft.head_dim", "128")
         .set("draft.rms_norm_eps", "1e-5")
         .set("draft.rope_theta", "500000")
         .set("draft.is_causal", "0")
         .set("draft.use_sliding_window", "1")
         .set("draft.sliding_window", "2048")
         .set("draft.dflash_config.block_size", "16")
         .set("draft.dflash_config.mask_token_id", "201818")
         .set("draft.dflash_config.conv_kernel_size", "2")
         .set("draft.dflash_config.conv_group_size", "16")
         .set("draft.dflash_config.selector_rank", "256")
         .set("draft.dflash_config.selector_top_k", "16")
         .set("draft.target_layer_ids", "1 3 5 7");
    }
    return k;
}

TEST(declare_matrix_museglimmer) {
    std::string kdir;
    const auto libs = discover_gpu_libs(&kdir);
    if (libs.empty()) SKIP("no GPU kernel library found in %s", kdir.c_str());

    const int64_t E = 6656, n_layers = 8, n_routes = 2, n_experts = 2, max_slots = 256;
    std::vector<float>   cast_dir((size_t)(n_layers * n_experts * E), 0.1f);
    std::vector<float>   cast_router((size_t)((1 + n_routes) * E + 2 * n_routes), 0.1f);
    std::vector<int32_t> cast_rmap((size_t)(n_routes * 3), 0);
    std::vector<int32_t> cast_seq((size_t)(max_slots + 4096), 0);
    RadControlVector cv{};
    cv.n_layers = n_layers; cv.n_embd = E;
    cv.cast_dir = cast_dir.data(); cv.cast_router = cast_router.data();
    cv.cast_rmap = cast_rmap.data(); cv.cast_seq_route = cast_seq.data();
    cv.cast_router_layer = 2; cv.cast_n_routes = n_routes; cv.cast_n_experts = n_experts;
    cv.cast_max_slots = max_slots; cv.cast_first = 2; cv.cast_last = 5;
    cv.cast_min_margin = 0.05f; cv.cast_flags = 1u;

    int tested = 0;
    for (const std::string& lib : libs) {
        if (lib != "libr4d" && lib != "libbw") continue;
        ++tested;
        BackendEnv env;
        REQUIRE(env.init(kdir, lib));
        const Plugin* ap = env.arch_plugin("museglimmer");
        REQUIRE(ap != nullptr && ap->arch_declare != nullptr);

        auto run_case = [&](const char* label, const char* recipe_file, int tp,
                            bool vision, bool df2, const RadControlVector* cvec,
                            uint32_t kv_dt = RAD_I8) {
            std::string why;
            CompiledRecipe cr;
            REQUIRE(cr.load_file(recipe_file, env.reg, &why));
            MetaKV mk = muse15_30b_meta("compressed-tensors", vision, df2);
            const RadModelMeta* meta = mk.meta();
            RadBuildCtx c2{};
            c2.rank = 0; c2.world_size = tp;
            c2.max_tok = 2048; c2.max_seqs = 8; c2.max_ctx = 32768;
            c2.max_spec = df2 ? 15 : 0;
            c2.max_enc_patches = vision ? 4096 : 0;
            c2.kv_dtype = kv_dt;
            c2.cvec = cvec;

            Builder b2(env.reg, *meta, c2);
            b2.set_instances(false);
            b2.set_allow_unsized_sources(true);
            b2.set_sources([&](const std::string& name, const Program&, WeightSource* out) -> int {
                if (name.rfind("output.k", 0) == 0) return RAD_E_NOTFOUND;
                const int64_t dummy_shape[RAD_MAX_RANK] = { 2048, 2048, 0, 0 };
                cr.encoding_for(name, RAD_BF16, 2, dummy_shape, &out->enc);
                out->rank = 0;
                return RAD_OK;
            });

            const int rc = ap->arch_declare(&b2, meta, &c2);
            const int frc = rc == RAD_OK ? b2.finish() : rc;
            const auto misses = b2.program().device_holes(/*host_backend=*/false);
            if (rc != RAD_OK || frc != RAD_OK || !b2.errors().empty() || !misses.empty()) {
                std::ostringstream os;
                os << "[" << env.lib_stem << "] " << label << " tp=" << tp << ": rc=" << rc
                   << " frc=" << frc << " errs=" << b2.errors().size()
                   << " misses=" << misses.size();
                if (!b2.errors().empty()) os << " err='" << b2.errors().front() << "'";
                for (size_t i = 0; i < std::min<size_t>(misses.size(), 8); ++i)
                    os << "\n    " << misses[i]->line();
                ::radtest::fail(__FILE__, __LINE__, os.str());
                return;
            }
            bool saw_pm = false, saw_wo = false, saw_ta = false;
            bool saw_cr = false, saw_ca = false;
            for (const auto& op : b2.program().ops) {
                if (op.op == "pixtral_merge") saw_pm = true;
                if (op.op == "window_order")  saw_wo = true;
                if (op.op == "table_add")     saw_ta = true;
                if (op.op == "hc_cast_route") saw_cr = true;
                if (op.op == "hc_cast_add")   saw_ca = true;
            }
            if (vision) { CHECK(saw_pm); CHECK(saw_wo); }
            if (std::strstr(recipe_file, "i8vision")) CHECK(saw_ta);
            if (cvec)   { CHECK(saw_cr); CHECK(saw_ca); }
        };

        run_case("muse15-iq8r-vis-tp1",           "museglimmer-30b-iq8r.recipe",               1, true, false, nullptr);
        run_case("muse15-iq8r-vis-tp2",           "museglimmer-30b-iq8r.recipe",               2, true, false, nullptr);
        run_case("muse15-iq4r-s-v4-i8vis-cast-1", "museglimmer-30b-iq4r-s-v4-i8vision.recipe", 1, true, true,  &cv);
        run_case("muse15-iq4r-s-v4-i8vis-cast-2", "museglimmer-30b-iq4r-s-v4-i8vision.recipe", 2, true, true,  &cv);
        if (lib == "libr4d" || lib == "libbw") {
            run_case("muse15-iq4r-vis-dflash-tp1-i6r", "museglimmer-30b-iq4r-s-v4-i8vision.recipe", 1, true, true, &cv, RAD_I6R);
            run_case("muse15-iq4r-vis-dflash-tp2-i4r", "museglimmer-30b-iq4r-s-v4-i8vision.recipe", 2, true, true, &cv, RAD_I4R);
#ifdef RAD_OMNI_ONLY
            run_case("muse15-iq4r-vis-dflash-tp1-i64r", "museglimmer-30b-iq4r-s-v4-i8vision.recipe", 1, true, true, &cv, RAD_I6_4R);
            run_case("muse15-iq4r-vis-dflash-tp2-i64r", "museglimmer-30b-iq4r-s-v4-i8vision.recipe", 2, true, true, &cv, RAD_I6_4R);
#endif
        }
    }
    if (tested == 0) SKIP("no libr4d or libbw kernel library found in %s", kdir.c_str());
}

TEST(declare_matrix_museglimmer_ktq) {
    std::string kdir;
    const auto libs = discover_gpu_libs(&kdir);
    if (libs.empty()) SKIP("no GPU kernel library found in %s", kdir.c_str());

    const int64_t E = 6656, n_layers = 8, n_routes = 2, n_experts = 2, max_slots = 256;
    std::vector<float>   cast_dir((size_t)(n_layers * n_experts * E), 0.1f);
    std::vector<float>   cast_router((size_t)((1 + n_routes) * E + 2 * n_routes), 0.1f);
    std::vector<int32_t> cast_rmap((size_t)(n_routes * 3), 0);
    std::vector<int32_t> cast_seq((size_t)(max_slots + 4096), 0);
    RadControlVector cv{};
    cv.n_layers = n_layers; cv.n_embd = E;
    cv.cast_dir = cast_dir.data(); cv.cast_router = cast_router.data();
    cv.cast_rmap = cast_rmap.data(); cv.cast_seq_route = cast_seq.data();
    cv.cast_router_layer = 2; cv.cast_n_routes = n_routes; cv.cast_n_experts = n_experts;
    cv.cast_max_slots = max_slots; cv.cast_first = 2; cv.cast_last = 5;
    cv.cast_min_margin = 0.05f; cv.cast_flags = 1u;

    int tested = 0;
    for (const std::string& lib : libs) {
        if (lib != "libr4d" && lib != "libbw") continue;
        if (lib == "libr4d" && !fs::exists(fs::path(kdir) / "ktqi.so")) continue;
        ++tested;
        BackendEnv env;
        REQUIRE(env.init(kdir, lib));
        const Plugin* ap = env.arch_plugin("museglimmer_ktq");
        REQUIRE(ap != nullptr && ap->arch_declare != nullptr);

        auto run_ktq_case = [&](const char* label, int tp, bool vision, bool df2,
                                const RadControlVector* cvec, uint32_t kv_dt = RAD_I8) {
            std::string why;
            CompiledRecipe aux_cr;
            REQUIRE(aux_cr.load_text(
                "dflash.fc.weight                 rtn codes=i8 group=256 scale=u8 scale2=bf16 block2=1x* transform=fwht128 clamp=sym\n"
                "dflash.blk.*.attn_q.weight       rtn codes=i8 group=256 scale=u8 scale2=bf16 block2=1x* transform=fwht128 clamp=sym\n"
                "dflash.blk.*.attn_k.weight       rtn codes=i8 group=256 scale=u8 scale2=bf16 block2=1x* transform=fwht128 clamp=sym\n"
                "dflash.blk.*.attn_v.weight       rtn codes=i8 group=256 scale=u8 scale2=bf16 block2=1x* transform=fwht128 clamp=sym\n"
                "dflash.blk.*.attn_output.weight  rtn codes=i8 group=256 scale=u8 scale2=bf16 block2=1x* transform=fwht128 clamp=sym\n"
                "dflash.blk.*.ffn_gate_up.weight  rtn codes=i8 group=256 scale=u8 scale2=bf16 block2=1x* transform=fwht128 clamp=sym\n"
                "dflash.blk.*.ffn_down.weight     rtn codes=i8 group=256 scale=u8 scale2=bf16 block2=1x* transform=fwht128 clamp=sym\n"
                "v.blk.*.qkv.weight               rtn codes=i8 group=128 scale=bf16\n"
                "v.blk.*.proj.weight              rtn codes=i8 group=128 scale=bf16\n"
                "v.blk.*.fc1.weight               rtn codes=i8 group=128 scale=bf16\n"
                "v.blk.*.fc2.weight               rtn codes=i8 group=128 scale=bf16\n"
                "v.mlp.fc1.weight                 rtn codes=i8 group=128 scale=bf16\n"
                "v.mlp.fc2.weight                 rtn codes=i8 group=128 scale=bf16\n"
                "v.proj.weight                    rtn codes=i8 group=128 scale=bf16\n",
                "inline:muse15-ktq-aux", env.reg, &why));
            MetaKV mk = muse15_30b_meta("ktq", vision, df2);
            mk.set("ktq.act.*", "a8g128");
            const RadModelMeta* meta = mk.meta();
            RadBuildCtx c2{};
            c2.rank = 0; c2.world_size = tp;
            c2.max_tok = 2048; c2.max_seqs = 8; c2.max_ctx = 32768;
            c2.max_spec = df2 ? 15 : 0;
            c2.max_enc_patches = vision ? 4096 : 0;
            c2.kv_dtype = kv_dt;
            c2.cvec = cvec;

            Builder b2(env.reg, *meta, c2);
            b2.set_instances(false);
            b2.set_allow_unsized_sources(true);
            b2.set_sources([&](const std::string& name, const Program&, WeightSource* out) -> int {
                if (name.rfind("output.k", 0) == 0) return RAD_E_NOTFOUND;
                if (name.rfind("v.", 0) == 0 || name.rfind("dflash.", 0) == 0 ||
                    name.find("vision_tower.") != std::string::npos ||
                    name.find("vision_adapter.") != std::string::npos ||
                    name.find("vision_projection.") != std::string::npos) {
                    const int64_t dummy_shape[RAD_MAX_RANK] = { 2048, 2048, 0, 0 };
                    aux_cr.encoding_for(name, RAD_BF16, 2, dummy_shape, &out->enc);
                    out->rank = 0;
                    return RAD_OK;
                }
                if (name.find("norm") != std::string::npos || name == "token_embd.weight") {
                    out->enc = rad_enc_plain(RAD_BF16);
                    out->rank = 0;
                    return RAD_OK;
                }
                if (name == "output.weight") {
                    if (ktqi_encoding_make_r16(90 /* 5.625 */, KTQI_CB_MAD, 0,
                                               meta->n_vocab, meta->n_embd, &out->enc) != RAD_OK)
                        return RAD_E_INVAL;
                    out->rank = 2; out->shape[0] = meta->n_vocab; out->shape[1] = meta->n_embd;
                    return RAD_OK;
                }
                int64_t rows = meta->n_embd, cols = meta->n_embd;
                int stacked = 0;
                const int64_t qd = meta->n_head * meta->head_dim;
                const int64_t kvd = meta->n_head_kv * meta->head_dim;
                if (name.find("ffn_gate_up") != std::string::npos) {
                    rows = 2 * meta->n_ff; cols = meta->n_embd; stacked = 1;
                } else if (name.find("ffn_down") != std::string::npos) {
                    rows = meta->n_embd; cols = meta->n_ff;
                } else if (name.find("attn_q.") != std::string::npos ||
                           name.find("attn_gate.") != std::string::npos) {
                    rows = qd; cols = meta->n_embd;
                } else if (name.find("attn_k.") != std::string::npos ||
                           name.find("attn_v.") != std::string::npos) {
                    rows = kvd; cols = meta->n_embd;
                } else if (name.find("attn_output.") != std::string::npos) {
                    rows = meta->n_embd; cols = qd;
                } else {
                    return RAD_E_NOTFOUND;
                }
                if (ktqi_encoding_make(80 /* 5.0 */, KTQI_CB_MAD, stacked, rows, cols, &out->enc) != RAD_OK)
                    return RAD_E_INVAL;
                out->rank = 2; out->shape[0] = rows; out->shape[1] = cols;
                return RAD_OK;
            });

            const int rc = ap->arch_declare(&b2, meta, &c2);
            const int frc = rc == RAD_OK ? b2.finish() : rc;
            const auto misses = b2.program().device_holes(/*host_backend=*/false);
            if (rc != RAD_OK || frc != RAD_OK || !b2.errors().empty() || !misses.empty()) {
                std::ostringstream os;
                os << "[" << env.lib_stem << "] " << label << " tp=" << tp << ": rc=" << rc
                   << " frc=" << frc << " errs=" << b2.errors().size()
                   << " misses=" << misses.size();
                if (!b2.errors().empty()) os << " err='" << b2.errors().front() << "'";
                for (size_t i = 0; i < std::min<size_t>(misses.size(), 8); ++i)
                    os << "\n    " << misses[i]->line();
                ::radtest::fail(__FILE__, __LINE__, os.str());
                return;
            }
            bool saw_ktqi = false, saw_pm = false, saw_wo = false, saw_ta = false, saw_ag = false;
            bool saw_cr = false, saw_ca = false;
            int inter_sandwich = 0;
            for (const auto& op : b2.program().ops) {
                if (op.op == "ktqi_dense")    saw_ktqi = true;
                if (op.op == "pixtral_merge") saw_pm = true;
                if (op.op == "window_order")  saw_wo = true;
                if (op.op == "table_add")     saw_ta = true;
                if (op.op == "all_gather")    saw_ag = true;
                if (op.op == "hc_cast_route") saw_cr = true;
                if (op.op == "hc_cast_add")   saw_ca = true;
                if (op.op == "ktqi_actq") {
                    long long post_v = 0, k_v = 0;
                    op.base.get_i("post", &post_v);
                    op.base.get_i("K", &k_v);
                    const char* form_s = op.base.get_s("form");
                    /* Count non-xb sandwich ktqi_actq on hidden width (n_layers intra + (n_layers-1) inter when no cvec). */
                    if (post_v != 0 && k_v == E && (!form_s || std::strcmp(form_s, "xb") != 0))
                        ++inter_sandwich;
                }
            }
            CHECK(saw_ktqi);
            if (vision) { CHECK(saw_pm); CHECK(saw_wo); CHECK(saw_ta); }
            if (df2 && tp > 1) CHECK(saw_ag);
            if (cvec) {
                CHECK(saw_cr);
                CHECK(saw_ca);
                /* Only intra-layer (attn->ffn) sandwich AQ remains; inter-layer (ffn->next attn) is disabled. */
                CHECK_EQ(inter_sandwich, (int)n_layers);
            } else {
                /* Baseline has BOTH intra-layer (n_layers) and inter-layer (n_layers-1) sandwich AQ. */
                CHECK_EQ(inter_sandwich, (int)(2 * n_layers - 1));
            }
        };

        run_ktq_case("muse15-ktq-vis-df2-tp1", 1, true, true, nullptr);
        run_ktq_case("muse15-ktq-vis-df2-tp2", 2, true, true, nullptr);
        run_ktq_case("muse15-ktq-cast-tp1",    1, true, true, &cv);
        run_ktq_case("muse15-ktq-cast-tp2",    2, true, true, &cv);
        if (lib == "libr4d" || lib == "libbw") {
            run_ktq_case("muse15-ktq-vis-df2-tp1-i6r", 1, true, true, nullptr, RAD_I6R);
            run_ktq_case("muse15-ktq-vis-df2-tp2-i4r", 2, true, true, nullptr, RAD_I4R);
#ifdef RAD_OMNI_ONLY
            run_ktq_case("muse15-ktq-vis-df2-tp1-i64r", 1, true, true, nullptr, RAD_I6_4R);
            run_ktq_case("muse15-ktq-vis-df2-tp2-i64r", 2, true, true, nullptr, RAD_I6_4R);
#endif
        }
    }
    if (tested == 0) SKIP("no libr4d+ktqi or libbw kernel library found in %s", kdir.c_str());
}

/* Phase 2 EXL3 / KTQ MoE: Gemma-4-26B-A4B MoE + Qwen4-35B-A3B MoE (libr4d+ktqi AND libbw)
 * and NemoChonk KTQ MoE (libr4d+ktqi; non-KTQ MistralLarge5 ops are libr4d-only). */
TEST(declare_matrix_ktq_phase2_moe) {
    std::string kdir;
    const auto libs = discover_gpu_libs(&kdir);
    if (libs.empty()) SKIP("no GPU kernel library found in %s", kdir.c_str());

    int tested = 0;
    for (const std::string& lib : libs) {
        if (lib != "libr4d" && lib != "libbw") continue;
        if (lib == "libr4d" && !fs::exists(fs::path(kdir) / "ktqi.so")) continue;
        ++tested;
        BackendEnv env;
        REQUIRE(env.init(kdir, lib));

        /* 1. Gemma-4-26B-A4B MoE KTQ on BOTH libr4d+ktqi and libbw. */
        {
            const Plugin* ap = env.arch_plugin("gemma4_ktq");
            REQUIRE(ap != nullptr && ap->arch_declare != nullptr);
            MetaKV mk = gemma4_26b_moe_meta();
            mk.m.quant = "ktq";
            mk.m.n_ff = 2560;
            mk.set("moe_intermediate_size", "768");
            mk.set("ktq.act.*", "a8g128");
            const RadModelMeta* meta = mk.meta();
            RadBuildCtx c2{};
            c2.rank = 0; c2.world_size = 1; c2.max_tok = 2048; c2.max_seqs = 8;
            c2.max_ctx = 32768; c2.max_spec = 0; c2.kv_dtype = RAD_BF16;

            Builder b2(env.reg, *meta, c2);
            b2.set_instances(false);
            b2.set_allow_unsized_sources(true);
            b2.set_sources([&](const std::string& name, const Program&, WeightSource* out) -> int {
                if (name.rfind("output.k", 0) == 0) return RAD_E_NOTFOUND;
                if (name.find("norm") != std::string::npos || name.find("layer_scalar") != std::string::npos ||
                    name == "token_embd.weight" || name.find("ffn_gate_inp") != std::string::npos ||
                    name.find("exp_probs_b") != std::string::npos || name.find("per_expert_scale") != std::string::npos) {
                    out->enc = rad_enc_plain(RAD_BF16);
                    out->rank = 0;
                    return RAD_OK;
                }
                if (name == "output.weight") {
                    if (ktqi_encoding_make_r16(90, KTQI_CB_MAD, 0, meta->n_vocab, meta->n_embd, &out->enc) != RAD_OK)
                        return RAD_E_INVAL;
                    out->rank = 2; out->shape[0] = meta->n_vocab; out->shape[1] = meta->n_embd;
                    return RAD_OK;
                }
                const bool is_global_l = (name.find("blk.5.") == 0);
                const int64_t hd = is_global_l ? 512 : meta->head_dim;
                const int64_t nk = is_global_l ? 2   : meta->n_head_kv;
                int64_t rows = meta->n_embd, cols = meta->n_embd;
                int stacked = 0;
                if (name.find("ffn_gate_up_exps.") != std::string::npos) {
                    rows = 2 * 768; cols = meta->n_embd; stacked = 1;
                } else if (name.find("ffn_down_exps.") != std::string::npos) {
                    rows = meta->n_embd; cols = 768;
                } else if (name.find("ffn_gate_up.") != std::string::npos) {
                    rows = 2 * meta->n_ff; cols = meta->n_embd; stacked = 1;
                } else if (name.find("ffn_down.") != std::string::npos) {
                    rows = meta->n_embd; cols = meta->n_ff;
                } else if (name.find("attn_q.") != std::string::npos) {
                    rows = meta->n_head * hd; cols = meta->n_embd;
                } else if (name.find("attn_k.") != std::string::npos || name.find("attn_v.") != std::string::npos) {
                    rows = nk * hd; cols = meta->n_embd;
                } else if (name.find("attn_o.") != std::string::npos) {
                    rows = meta->n_embd; cols = meta->n_head * hd;
                } else {
                    return RAD_E_NOTFOUND;
                }
                if (ktqi_encoding_make(64, KTQI_CB_MAD, stacked, rows, cols, &out->enc) != RAD_OK)
                    return RAD_E_INVAL;
                out->rank = 2; out->shape[0] = rows; out->shape[1] = cols;
                return RAD_OK;
            });

            const int rc = ap->arch_declare(&b2, meta, &c2);
            const int frc = rc == RAD_OK ? b2.finish() : rc;
            const auto misses = b2.program().device_holes(/*host_backend=*/false);
            if (rc != RAD_OK || frc != RAD_OK || !b2.errors().empty() || !misses.empty()) {
                std::ostringstream os;
                os << "[" << env.lib_stem << "] gemma4-26b-a4b-ktq: rc=" << rc << " frc=" << frc
                   << " errs=" << b2.errors().size() << " misses=" << misses.size();
                if (!b2.errors().empty()) os << " err='" << b2.errors().front() << "'";
                for (size_t i = 0; i < std::min<size_t>(misses.size(), 6); ++i)
                    os << "\n    " << misses[i]->line();
                ::radtest::fail(__FILE__, __LINE__, os.str());
                return;
            }
            bool saw_moe_gu = false, saw_moe_dn = false;
            for (const auto& op : b2.program().ops) {
                if (op.op == "moe_ktq_gate_up") saw_moe_gu = true;
                if (op.op == "moe_ktq_down" || op.op == "moe_ktq_down_gather") saw_moe_dn = true;
            }
            CHECK(saw_moe_gu);
            CHECK(saw_moe_dn);
        }

        /* 2. Qwen4-35B-A3B MoE KTQ (baseline + HATS/CAST v3+ active) on BOTH libr4d+ktqi and libbw. */
        {
            const Plugin* ap = env.arch_plugin("qwen4_ktq");
            REQUIRE(ap != nullptr && ap->arch_declare != nullptr);

            auto run_qwen4_ktq = [&](const char* label, const RadControlVector* cv,
                                     uint32_t kv_dt = RAD_BF16) {
                MetaKV mk = qwen4_35b_a3b_meta(/*with_dflash=*/false);
                mk.m.quant = "ktq";
                mk.set("ktq.act.*", "a8g128");
                const RadModelMeta* meta = mk.meta();
                RadBuildCtx c2{};
                c2.rank = 0; c2.world_size = 1; c2.max_tok = 2048; c2.max_seqs = 8;
                c2.max_ctx = 32768; c2.max_spec = 0; c2.kv_dtype = kv_dt;
                c2.cvec = cv;

                Builder b2(env.reg, *meta, c2);
                b2.set_instances(false);
                b2.set_allow_unsized_sources(true);
                b2.set_sources([&](const std::string& name, const Program&, WeightSource* out) -> int {
                    if (name.rfind("dflash.", 0) == 0 || name.rfind("output.k", 0) == 0 ||
                        name.find("ssm_ab.") != std::string::npos ||
                        name.find("ssm_in.") != std::string::npos)
                        return RAD_E_NOTFOUND;
                    auto ret_plain = [&]() -> int {
                        out->enc = rad_enc_plain(RAD_BF16);
                        out->rank = 0;
                        return RAD_OK;
                    };
                    if (name.find("ple_mult") != std::string::npos ||
                        name.find("ple_vocab_sizes") != std::string::npos ||
                        name.find("ple_offsets") != std::string::npos) {
                        out->enc = rad_enc_plain(RAD_I64);
                        out->rank = 0;
                        return RAD_OK;
                    }
                    if (name == "token_embd.weight" || name == "output.weight" ||
                        name.find("norm") != std::string::npos ||
                        name.find("hc_") != std::string::npos ||
                        name.find("ssm_conv1d") != std::string::npos ||
                        name.find("ssm_a") != std::string::npos ||
                        name.find("ssm_b") != std::string::npos ||
                        name.find("ssm_dt") != std::string::npos ||
                        name.find("ssm_alpha") != std::string::npos ||
                        name.find("ssm_beta") != std::string::npos ||
                        name.find("ffn_gate_inp") != std::string::npos ||
                        name.find("ffn_gate_shexp_gate") != std::string::npos ||
                        name.find("ple_") != std::string::npos ||
                        name.find("qsa_") != std::string::npos ||
                        name.find("mtp.") != std::string::npos ||
                        name.find("blk.4.") == 0) {
                        return ret_plain();
                    }
                    int64_t rows = meta->n_embd, cols = meta->n_embd;
                    int stacked = 0;
                    if (name.find("ffn_gate_up_exps.") != std::string::npos) {
                        rows = 2 * 512; cols = meta->n_embd; stacked = 1;
                    } else if (name.find("ffn_down_exps.") != std::string::npos) {
                        rows = meta->n_embd; cols = 512;
                    } else if (name.find("ffn_gate_up_shexp.") != std::string::npos) {
                        rows = 2 * 512; cols = meta->n_embd; stacked = 1;
                    } else if (name.find("ffn_down_shexp.") != std::string::npos) {
                        rows = meta->n_embd; cols = 512;
                    } else if (name.find("ssm_qkv.") != std::string::npos) {
                        rows = 8192; cols = meta->n_embd;
                    } else if (name.find("ssm_z.") != std::string::npos) {
                        rows = 4096; cols = meta->n_embd;
                    } else if (name.find("ssm_out.") != std::string::npos) {
                        rows = meta->n_embd; cols = 4096;
                    } else if (name.find("attn_qg.") != std::string::npos || name.find("attn_q.") != std::string::npos) {
                        rows = (name.find("attn_qg.") != std::string::npos) ? 8192 : 4096; cols = meta->n_embd;
                    } else if (name.find("attn_k.") != std::string::npos || name.find("attn_v.") != std::string::npos) {
                        rows = 512; cols = meta->n_embd;
                    } else if (name.find("attn_o.") != std::string::npos) {
                        rows = meta->n_embd; cols = 4096;
                    } else {
                        return ret_plain();
                    }
                    if (ktqi_encoding_make(64, KTQI_CB_MAD, stacked, rows, cols, &out->enc) != RAD_OK)
                        return RAD_E_INVAL;
                    out->rank = 2; out->shape[0] = rows; out->shape[1] = cols;
                    return RAD_OK;
                });

                const int rc = ap->arch_declare(&b2, meta, &c2);
                const int frc = rc == RAD_OK ? b2.finish() : rc;
                const auto misses = b2.program().device_holes(/*host_backend=*/false);
                if (rc != RAD_OK || frc != RAD_OK || !b2.errors().empty() || !misses.empty()) {
                    std::ostringstream os;
                    os << "[" << env.lib_stem << "] " << label << ": rc=" << rc << " frc=" << frc
                       << " errs=" << b2.errors().size() << " misses=" << misses.size();
                    if (!b2.errors().empty()) os << " err='" << b2.errors().front() << "'";
                    for (size_t i = 0; i < std::min<size_t>(misses.size(), 6); ++i)
                        os << "\n    " << misses[i]->line();
                    ::radtest::fail(__FILE__, __LINE__, os.str());
                    return;
                }
                bool saw_moe_gu = false, saw_moe_dn = false, saw_cast_route = false, saw_cast_add = false;
                for (const auto& op : b2.program().ops) {
                    if (op.op == "moe_ktq_gate_up") saw_moe_gu = true;
                    if (op.op == "moe_ktq_down" || op.op == "moe_ktq_down_gather") saw_moe_dn = true;
                    if (op.op == "hc_cast_route") saw_cast_route = true;
                    if (op.op == "hc_cast_add") saw_cast_add = true;
                }
                CHECK(saw_moe_gu);
                CHECK(saw_moe_dn);
                if (cv) {
                    CHECK(saw_cast_route);
                    CHECK(saw_cast_add);
                }
            };

            run_qwen4_ktq("qwen4-35b-a3b-ktq-base", nullptr);
#ifdef RAD_OMNI_ONLY
            run_qwen4_ktq("qwen4-35b-a3b-ktq-i6-4r", nullptr, RAD_I6_4R);
#endif
            const int64_t E = 2048, n_layers = 4, n_routes = 2, n_experts = 2, max_slots = 256;
            std::vector<float>   cast_dir((size_t)(n_layers * n_experts * E), 0.1f);
            std::vector<float>   cast_router((size_t)((1 + n_routes) * E + 2 * n_routes), 0.1f);
            std::vector<int32_t> cast_rmap((size_t)(n_routes * 3), 0);
            std::vector<int32_t> cast_seq((size_t)(max_slots + 4096), 0);
            RadControlVector cv{};
            cv.n_layers = n_layers; cv.n_embd = E;
            cv.cast_dir = cast_dir.data(); cv.cast_router = cast_router.data();
            cv.cast_rmap = cast_rmap.data(); cv.cast_seq_route = cast_seq.data();
            cv.cast_router_layer = 1; cv.cast_n_routes = n_routes; cv.cast_n_experts = n_experts;
            cv.cast_max_slots = max_slots; cv.cast_first = 1; cv.cast_last = 2;
            cv.cast_min_margin = 0.05f; cv.cast_flags = 1u;
            run_qwen4_ktq("qwen4-35b-a3b-ktq-hats-cast", &cv);
        }

        /* 3. NemoChonk KTQ on BOTH libr4d+ktqi and libbw (TP1 & TP2, bf16 & fp8 KV, vision, base + HATS/CAST). */
        {
            const Plugin* ap = env.arch_plugin("nemochonk_ktq");
            REQUIRE(ap != nullptr && ap->arch_declare != nullptr);

            auto run_chonk_ktq = [&](const char* label, int tp, uint32_t kv_dtype,
                                     bool with_vision, const RadControlVector* cv) {
                MetaKV mk = nemochonk_meta(with_vision);
                mk.m.quant = "ktq";
                mk.set("ktq.act.*", "a8g128");
                const RadModelMeta* meta = mk.meta();
                RadBuildCtx c2{};
                c2.rank = 0; c2.world_size = tp; c2.max_tok = 2048; c2.max_seqs = 8;
                c2.max_ctx = 32768; c2.max_spec = 0; c2.kv_dtype = kv_dtype;
                c2.max_enc_patches = with_vision ? 4096 : 0;
                c2.cvec = cv;

                Builder b2(env.reg, *meta, c2);
                b2.set_instances(false);
                b2.set_allow_unsized_sources(true);
                b2.set_sources([&](const std::string& name, const Program&, WeightSource* out) -> int {
                    if (name.rfind("output.k", 0) == 0 || name.rfind("mtp.", 0) == 0)
                        return RAD_E_NOTFOUND;
                    auto ret_plain = [&]() -> int {
                        out->enc = rad_enc_plain(RAD_BF16);
                        out->rank = 0;
                        return RAD_OK;
                    };
                    if (name.find("ple_mult") != std::string::npos ||
                        name.find("ple_vocab_sizes") != std::string::npos ||
                        name.find("ple_offsets") != std::string::npos) {
                        out->enc = rad_enc_plain(RAD_I64);
                        out->rank = 0;
                        return RAD_OK;
                    }
                    if (name.find("ffn_up_exps.") != std::string::npos ||
                        name.find("ffn_gate_up_exps.") != std::string::npos) {
                        if (ktqi_encoding_make(64, KTQI_CB_MAD, 0, 4096, 768, &out->enc) != RAD_OK)
                            return RAD_E_INVAL;
                        out->rank = 2; out->shape[0] = 4096; out->shape[1] = 768;
                        return RAD_OK;
                    }
                    if (name.find("ffn_down_exps.") != std::string::npos) {
                        if (ktqi_encoding_make(64, KTQI_CB_MAD, 0, 768, 4096, &out->enc) != RAD_OK)
                            return RAD_E_INVAL;
                        out->rank = 2; out->shape[0] = 768; out->shape[1] = 4096;
                        return RAD_OK;
                    }
                    return ret_plain();
                });

                const int rc = ap->arch_declare(&b2, meta, &c2);
                const int frc = rc == RAD_OK ? b2.finish() : rc;
                const auto misses = b2.program().device_holes(/*host_backend=*/false);
                if (rc != RAD_OK || frc != RAD_OK || !b2.errors().empty() || !misses.empty()) {
                    std::ostringstream os;
                    os << "[" << env.lib_stem << "] " << label << " tp=" << tp
                       << " kv=" << (kv_dtype == RAD_F8E4M3 ? "fp8" : "bf16")
                       << ": rc=" << rc << " frc=" << frc
                       << " errs=" << b2.errors().size() << " misses=" << misses.size();
                    if (!b2.errors().empty()) os << " err='" << b2.errors().front() << "'";
                    if (!misses.empty()) {
                        std::map<std::string, int> unique_ops;
                        for (const auto* m : misses) unique_ops[m->op]++;
                        os << " [ops:";
                        for (const auto& [op, cnt] : unique_ops) os << " " << op << "(" << cnt << ")";
                        os << "]";
                    }
                    for (size_t i = 0; i < std::min<size_t>(misses.size(), 8); ++i)
                        os << "\n    " << misses[i]->line();
                    ::radtest::fail(__FILE__, __LINE__, os.str());
                    return;
                }
                bool saw_moe_up = false, saw_moe_dn = false, saw_pixtral = false, saw_embed_attn = false;
                int n_cast_route = 0, n_cast_add = 0;
                for (const auto& op : b2.program().ops) {
                    if (op.op == "moe_ktq_up") saw_moe_up = true;
                    if (op.op == "moe_ktq_down" || op.op == "moe_ktq_down_gather") saw_moe_dn = true;
                    if (op.op == "pixtral_rope") saw_pixtral = true;
                    if (op.op == "embed_attn") saw_embed_attn = true;
                    if (op.op == "hc_cast_route") ++n_cast_route;
                    if (op.op == "hc_cast_add")   ++n_cast_add;
                }
                CHECK(saw_moe_up);
                CHECK(saw_moe_dn);
                if (with_vision) {
                    CHECK(saw_pixtral);
                    CHECK(saw_embed_attn);
                }
                if (cv) {
                    /* Exact counts prove every sublayer in [cast_first, cast_last] (including
                     * shortcut-MoE 'E' sublayers) is hooked once with zero duplicate declarations. */
                    CHECK_EQ(n_cast_route, 1);
                    CHECK_EQ(n_cast_add, (int)(cv->cast_last - cv->cast_first + 1));
                }
            };

            run_chonk_ktq("nemochonk-ktq-base-tp1-bf16",      1, RAD_BF16,   false, nullptr);
            run_chonk_ktq("nemochonk-ktq-base-tp1-fp8",       1, RAD_F8E4M3, false, nullptr);
            run_chonk_ktq("nemochonk-ktq-base-tp2-bf16",      2, RAD_BF16,   false, nullptr);
            run_chonk_ktq("nemochonk-ktq-base-tp2-fp8",       2, RAD_F8E4M3, false, nullptr);
            run_chonk_ktq("nemochonk-ktq-vision-tp1-fp8",     1, RAD_F8E4M3, true,  nullptr);
            /* nemochonk_meta() has 9 sublayers ("M-M*EMEM-"):
             *   sublayers 4,6 = 'E' (shortcut MoE), 5,7 = 'M', 8 = '-' (dense FFN).
             * Case 1: cast_router_layer=4 ('E'), cast_first=4..cast_last=8 -> 1 route + 5 adds.
             * Case 2: cast_router_layer=4 ('E'), cast_first=4..cast_last=4 -> 1 route + 1 add (isolates 'E'). */
            const int64_t E = 3072, n_layers = 9, n_routes = 2, n_experts = 2, max_slots = 256;
            std::vector<float>   cast_dir((size_t)(n_layers * n_experts * E), 0.1f);
            std::vector<float>   cast_router((size_t)((1 + n_routes) * E + 2 * n_routes), 0.1f);
            std::vector<int32_t> cast_rmap((size_t)(n_routes * 3), 0);
            std::vector<int32_t> cast_seq((size_t)(max_slots + 4096), 0);
            RadControlVector cv{};
            cv.n_layers = n_layers; cv.n_embd = E;
            cv.cast_dir = cast_dir.data(); cv.cast_router = cast_router.data();
            cv.cast_rmap = cast_rmap.data(); cv.cast_seq_route = cast_seq.data();
            cv.cast_router_layer = 4; cv.cast_n_routes = n_routes; cv.cast_n_experts = n_experts;
            cv.cast_max_slots = max_slots; cv.cast_first = 4; cv.cast_last = 8;
            cv.cast_min_margin = 0.05f; cv.cast_flags = 1u;
            run_chonk_ktq("nemochonk-ktq-hats-cast-tp1",      1, RAD_F8E4M3, true,  &cv);
            run_chonk_ktq("nemochonk-ktq-hats-cast-tp2",      2, RAD_BF16,   false, &cv);
            cv.cast_first = 4; cv.cast_last = 4;
            run_chonk_ktq("nemochonk-ktq-hats-cast-moe-sublayer", 1, RAD_BF16, false, &cv);
        }
    }
    if (tested == 0) SKIP("no libr4d+ktqi or libbw kernel library found in %s", kdir.c_str());
}

/* Qwen 3.5 / 3.8 Dense (Qwen3.8-27B 3.50 bpw EXL3/KTQ + DFlash2 + BF16 Vision + HATS/CAST v3+)
 * and Qwen 3.5 MoE (qwen35moe KTQ + HATS/CAST v3+) across BOTH libr4d+ktqi AND real libbw.so. */
TEST(declare_matrix_qwen35_ktq) {
    std::string kdir;
    const auto libs = discover_gpu_libs(&kdir);
    if (libs.empty()) SKIP("no GPU kernel library found in %s", kdir.c_str());

    int tested = 0;
    for (const std::string& lib : libs) {
        if (lib != "libr4d" && lib != "libbw") continue;
        if (lib == "libr4d" && !fs::exists(fs::path(kdir) / "ktqi.so")) continue;
        ++tested;
        BackendEnv env;
        REQUIRE(env.init(kdir, lib));
        const Plugin* ap = env.arch_plugin("qwen35_ktq");
        REQUIRE(ap != nullptr && ap->arch_declare != nullptr);

        /* 1. Qwen3.8-27B Dense EXL3/KTQ:
         *    - legacy "exl3" quant + "exl3i" scheme + "exl3.act.*" @ 3.50 bpw (Hero422 profile)
         *    - canonical "ktq" + HATS/CAST v3+ (dir == nullptr, PID gate, cast_last == last)
         *    - canonical "ktq" + DFlash2 (ktqi_rerank + embed_ktqi)
         *    - canonical "ktq" + BF16 Vision tower */
        auto run_q35_dense = [&](const char* label, uint32_t kv_dtype, int tp, bool legacy_exl3,
                                 bool with_df2, bool with_vision, bool with_embed_ktqi,
                                 const RadControlVector* cv) {
            MetaKV mk = qwen35_27b_meta(with_df2, legacy_exl3 ? "exl3" : "ktq");
            mk.set(legacy_exl3 ? "exl3.act.*" : "ktq.act.*", "a8g128");
            if (with_vision) {
                mk.set("rope_parameters.mrope_section", "11 11 10")
                  .set("rope_parameters.mrope_interleaved", "1")
                  .set("vision_config.depth", "2")
                  .set("vision_config.hidden_size", "1152")
                  .set("vision_config.num_heads", "16")
                  .set("vision_config.intermediate_size", "4304")
                  .set("vision_config.patch_size", "16")
                  .set("vision_config.temporal_patch_size", "2")
                  .set("vision_config.in_channels", "3")
                  .set("vision_config.spatial_merge_size", "2")
                  .set("vision_config.out_hidden_size", "5120")
                  .set("vision_config.num_position_embeddings", "2304")
                  .set("vision_config.deepstack_visual_indexes", "")
                  .set("vision_config.hidden_act", "gelu_pytorch_tanh");
            }
            const RadModelMeta* meta = mk.meta();
            RadBuildCtx c2{};
            c2.rank = 0; c2.world_size = tp; c2.max_tok = 2048; c2.max_seqs = 8;
            c2.max_ctx = 32768; c2.max_spec = with_df2 ? 7 : 0; c2.kv_dtype = kv_dtype;
            c2.max_enc_patches = with_vision ? 1024 : 0;
            c2.cvec = cv;

            Builder b2(env.reg, *meta, c2);
            b2.set_instances(false);
            b2.set_allow_unsized_sources(true);
            b2.set_sources([&](const std::string& name, const Program&, WeightSource* out) -> int {
                if (name.rfind("output.k", 0) == 0 || name.find(".ssm_ab.") != std::string::npos ||
                    name == "dflash.rerank_head.weight")
                    return RAD_E_NOTFOUND;
                if (name.rfind("v.", 0) == 0) {
                    if (!with_vision) return RAD_E_NOTFOUND;
                    out->enc = rad_enc_plain(RAD_BF16);
                    out->rank = 0;
                    return RAD_OK;
                }
                if (name.rfind("dflash.", 0) == 0) {
                    if (!with_df2) return RAD_E_NOTFOUND;
                    if (name == "dflash.draft_head.weight") {
                        out->enc = rad_enc_plain(RAD_BF16);
                    } else if (name.find("norm") != std::string::npos || name.find("conv") != std::string::npos ||
                               name.find("sel_") != std::string::npos || name.find("bias") != std::string::npos) {
                        out->enc = rad_enc_plain(RAD_BF16);
                    } else {
                        out->enc = rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, 32);
                    }
                    out->rank = 0;
                    return RAD_OK;
                }
                if (name == "token_embd.weight") {
                    if (with_embed_ktqi) {
                        if (ktqi_encoding_make(64, KTQI_CB_MAD, 0, meta->n_vocab, meta->n_embd, &out->enc) != RAD_OK)
                            return RAD_E_INVAL;
                        if (legacy_exl3) rad_enc_copy_str(out->enc.scheme, KTQI_LEGACY_SCHEME);
                        out->rank = 2; out->shape[0] = meta->n_vocab; out->shape[1] = meta->n_embd;
                        return RAD_OK;
                    }
                    out->enc = rad_enc_plain(RAD_BF16);
                    out->rank = 0;
                    return RAD_OK;
                }
                if (name == "output.weight") {
                    if (ktqi_encoding_make_r16(96 /* 6.0 bpw */, KTQI_CB_MAD, 0,
                                               meta->n_vocab, meta->n_embd, &out->enc) != RAD_OK)
                        return RAD_E_INVAL;
                    if (legacy_exl3) rad_enc_copy_str(out->enc.scheme, KTQI_LEGACY_SCHEME);
                    out->rank = 2; out->shape[0] = meta->n_vocab; out->shape[1] = meta->n_embd;
                    return RAD_OK;
                }
                if (name.find(".ssm_a.") != std::string::npos || name.find(".ssm_b.") != std::string::npos) {
                    out->enc = rad_enc_plain(RAD_BF16);
                    out->rank = 2; out->shape[0] = 48; out->shape[1] = meta->n_embd;
                    return RAD_OK;
                }
                if (name.find("norm") != std::string::npos || name.find("ssm_conv1d") != std::string::npos ||
                    name.find("ssm_dt") != std::string::npos || name.find("ssm_a") != std::string::npos) {
                    out->enc = rad_enc_plain(RAD_BF16);
                    out->rank = 0;
                    return RAD_OK;
                }
                int64_t rows = meta->n_embd, cols = meta->n_embd;
                int stacked = 0;
                if (name.find("ffn_gate_up.") != std::string::npos) {
                    rows = 2 * meta->n_ff; cols = meta->n_embd; stacked = 1;
                } else if (name.find("ffn_down.") != std::string::npos) {
                    rows = meta->n_embd; cols = meta->n_ff;
                } else if (name.find("attn_qg.") != std::string::npos) {
                    rows = 2 * meta->n_head * meta->head_dim; cols = meta->n_embd;
                } else if (name.find("attn_k.") != std::string::npos || name.find("attn_v.") != std::string::npos) {
                    rows = meta->n_head_kv * meta->head_dim; cols = meta->n_embd;
                } else if (name.find("attn_output.") != std::string::npos) {
                    rows = meta->n_embd; cols = meta->n_head * meta->head_dim;
                } else if (name.find("ssm_qkv.") != std::string::npos) {
                    rows = 2 * 16 * 128 + 48 * 128; cols = meta->n_embd;
                } else if (name.find("ssm_z.") != std::string::npos) {
                    rows = 48 * 128; cols = meta->n_embd;
                } else if (name.find("ssm_out.") != std::string::npos) {
                    rows = meta->n_embd; cols = 48 * 128;
                } else {
                    out->enc = rad_enc_plain(RAD_BF16);
                    out->rank = 0;
                    return RAD_OK;
                }
                const int rate_m = legacy_exl3 ? 56 /* 3.50 bpw */ : 64 /* 4.00 bpw */;
                if (ktqi_encoding_make(rate_m, KTQI_CB_MAD, stacked, rows, cols, &out->enc) != RAD_OK)
                    return RAD_E_INVAL;
                if (legacy_exl3) rad_enc_copy_str(out->enc.scheme, KTQI_LEGACY_SCHEME);
                out->rank = 2; out->shape[0] = rows; out->shape[1] = cols;
                return RAD_OK;
            });

            const int rc = ap->arch_declare(&b2, meta, &c2);
            const int frc = rc == RAD_OK ? b2.finish() : rc;
            const auto misses = b2.program().device_holes(/*host_backend=*/false);
            if (rc != RAD_OK || frc != RAD_OK || !b2.errors().empty() || !misses.empty()) {
                std::ostringstream os;
                os << "[" << env.lib_stem << "] " << label << ": rc=" << rc << " frc=" << frc
                   << " errs=" << b2.errors().size() << " misses=" << misses.size();
                if (!b2.errors().empty()) os << " err='" << b2.errors().front() << "'";
                for (size_t i = 0; i < std::min<size_t>(misses.size(), 6); ++i)
                    os << "\n    " << misses[i]->line();
                ::radtest::fail(__FILE__, __LINE__, os.str());
                return;
            }
            bool saw_ktqi_dense = false, saw_hc_proj = false, saw_cast_route = false, saw_tgate = false, saw_cast_add = false;
            bool saw_rerank = false, saw_embed_ktqi = false, saw_scatter = false;
            for (const auto& op : b2.program().ops) {
                if (op.op == "ktqi_dense") saw_ktqi_dense = true;
                if (op.op == "hc_project") saw_hc_proj = true;
                if (op.op == "hc_cast_route") saw_cast_route = true;
                if (op.op == "hc_token_gate_eval") saw_tgate = true;
                if (op.op == "hc_cast_add") saw_cast_add = true;
                if (op.op == "ktqi_rerank") saw_rerank = true;
                if (op.op == "embed_ktqi") saw_embed_ktqi = true;
                if (op.op == "scatter_rows") saw_scatter = true;
            }
            CHECK(saw_ktqi_dense);
            if (cv) {
                if (cv->dir) CHECK(saw_hc_proj);
                CHECK(saw_cast_route);
                CHECK(saw_tgate);
                CHECK(saw_cast_add);
            }
            if (with_df2) CHECK(saw_rerank);
            if (with_embed_ktqi) CHECK(saw_embed_ktqi);
            if (with_vision) CHECK(saw_scatter);
        };

        run_q35_dense("qwen38-27b-exl3-3.50bpw-bf16kv", RAD_BF16, 1, /*legacy=*/true,  false, false, false, nullptr);
        run_q35_dense("qwen38-27b-exl3-3.50bpw-i8kv",   RAD_I8,   1, /*legacy=*/true,  false, false, false, nullptr);
        run_q35_dense("qwen38-27b-exl3-3.50bpw-tp2",    RAD_I8,   2, /*legacy=*/true,  false, false, false, nullptr);
        run_q35_dense("qwen38-27b-ktq-dflash2-embed",   RAD_I8,   1, /*legacy=*/false, true,  false, true,  nullptr);
        run_q35_dense("qwen38-27b-ktq-vision",          RAD_BF16, 1, /*legacy=*/false, false, true,  false, nullptr);
        {
            const int64_t E = 5120, n_layers = 4, n_routes = 2, n_experts = 2, max_slots = 256;
            std::vector<float>   cast_dir((size_t)(n_layers * n_experts * E), 0.1f);
            std::vector<float>   cast_router((size_t)((1 + n_routes) * E + 2 * n_routes), 0.1f);
            std::vector<int32_t> cast_rmap((size_t)(n_routes * 3), 0);
            std::vector<int32_t> cast_seq((size_t)(max_slots + 4096 + 65536), 0);
            RadControlVector cv{};
            cv.n_layers = n_layers; cv.n_embd = E;
            cv.cast_dir = cast_dir.data(); cv.cast_router = cast_router.data();
            cv.cast_rmap = cast_rmap.data(); cv.cast_seq_route = cast_seq.data();
            cv.cast_router_layer = 1; cv.cast_n_routes = n_routes; cv.cast_n_experts = n_experts;
            cv.cast_max_slots = max_slots | (1ll << 53);
            cv.cast_first = 1; cv.cast_last = 3;
            cv.cast_min_margin = 0.05f; cv.cast_flags = 1u | (1u << 28);
            run_q35_dense("qwen38-27b-ktq-hats-cast-v3", RAD_I8, 1, /*legacy=*/false, false, false, false, &cv);
            std::vector<float> dirs((size_t)(n_layers * E), 0.1f);
            std::vector<float> scales = { 0.0f, 1.0f, 0.0f, -0.5f };
            cv.dir = dirs.data();
            cv.scales = scales.data();
            run_q35_dense("qwen38-27b-ktq-hats-plus-cast-ab", RAD_I8, 1, /*legacy=*/false, false, false, false, &cv);
        }

        /* 2. Qwen3.5-35B-A3B MoE KTQ (canonical + legacy exl3 + TP2 + HATS/CAST v3+) on BOTH libr4d+ktqi and libbw. */
        auto run_q35_moe = [&](const char* label, int tp, bool legacy_exl3, const RadControlVector* cv) {
            MetaKV mk = qwen35_35b_moe_meta(legacy_exl3 ? "exl3" : "ktq");
            mk.set(legacy_exl3 ? "exl3.act.*" : "ktq.act.*", "a8g128");
            const RadModelMeta* meta = mk.meta();
            RadBuildCtx c2{};
            c2.rank = 0; c2.world_size = tp; c2.max_tok = 2048; c2.max_seqs = 8;
            c2.max_ctx = 32768; c2.max_spec = 0; c2.kv_dtype = RAD_BF16;
            c2.cvec = cv;

            Builder b2(env.reg, *meta, c2);
            b2.set_instances(false);
            b2.set_allow_unsized_sources(true);
            b2.set_sources([&](const std::string& name, const Program&, WeightSource* out) -> int {
                if (name.rfind("output.k", 0) == 0 || name.find(".ssm_ab.") != std::string::npos)
                    return RAD_E_NOTFOUND;
                if (name.find(".ssm_a.") != std::string::npos || name.find(".ssm_b.") != std::string::npos) {
                    out->enc = rad_enc_plain(RAD_BF16);
                    out->rank = 2; out->shape[0] = 32; out->shape[1] = meta->n_embd;
                    return RAD_OK;
                }
                if (name == "token_embd.weight" || name == "output.weight" ||
                    name.find("norm") != std::string::npos || name.find("ssm_conv1d") != std::string::npos ||
                    name.find("ssm_dt") != std::string::npos || name.find("ssm_a") != std::string::npos ||
                    name.find("ffn_gate_inp") != std::string::npos ||
                    name.find("shexp") != std::string::npos) {
                    out->enc = rad_enc_plain(RAD_BF16);
                    out->rank = 0;
                    return RAD_OK;
                }
                int64_t rows = meta->n_embd, cols = meta->n_embd;
                int stacked = 0;
                if (name.find("ffn_gate_up_exps.") != std::string::npos) {
                    rows = 2 * meta->n_ff; cols = meta->n_embd; stacked = 1;
                } else if (name.find("ffn_down_exps.") != std::string::npos) {
                    rows = meta->n_embd; cols = meta->n_ff;
                } else if (name.find("attn_qg.") != std::string::npos) {
                    rows = 2 * meta->n_head * meta->head_dim; cols = meta->n_embd;
                } else if (name.find("attn_k.") != std::string::npos || name.find("attn_v.") != std::string::npos) {
                    rows = meta->n_head_kv * meta->head_dim; cols = meta->n_embd;
                } else if (name.find("attn_output.") != std::string::npos) {
                    rows = meta->n_embd; cols = meta->n_head * meta->head_dim;
                } else if (name.find("ssm_qkv.") != std::string::npos) {
                    rows = 2 * 16 * 128 + 32 * 128; cols = meta->n_embd;
                } else if (name.find("ssm_z.") != std::string::npos) {
                    rows = 32 * 128; cols = meta->n_embd;
                } else if (name.find("ssm_out.") != std::string::npos) {
                    rows = meta->n_embd; cols = 32 * 128;
                } else {
                    out->enc = rad_enc_plain(RAD_BF16);
                    out->rank = 0;
                    return RAD_OK;
                }
                if (ktqi_encoding_make(64, KTQI_CB_MAD, stacked, rows, cols, &out->enc) != RAD_OK)
                    return RAD_E_INVAL;
                if (legacy_exl3) rad_enc_copy_str(out->enc.scheme, KTQI_LEGACY_SCHEME);
                out->rank = 2; out->shape[0] = rows; out->shape[1] = cols;
                return RAD_OK;
            });

            const int rc = ap->arch_declare(&b2, meta, &c2);
            const int frc = rc == RAD_OK ? b2.finish() : rc;
            const auto misses = b2.program().device_holes(/*host_backend=*/false);
            if (rc != RAD_OK || frc != RAD_OK || !b2.errors().empty() || !misses.empty()) {
                std::ostringstream os;
                os << "[" << env.lib_stem << "] " << label << ": rc=" << rc << " frc=" << frc
                   << " errs=" << b2.errors().size() << " misses=" << misses.size();
                if (!b2.errors().empty()) os << " err='" << b2.errors().front() << "'";
                for (size_t i = 0; i < std::min<size_t>(misses.size(), 6); ++i)
                    os << "\n    " << misses[i]->line();
                ::radtest::fail(__FILE__, __LINE__, os.str());
                return;
            }
            bool saw_moe_gu = false, saw_moe_dn = false, saw_cast_route = false, saw_cast_add = false;
            for (const auto& op : b2.program().ops) {
                if (op.op == "moe_ktq_gate_up") saw_moe_gu = true;
                if (op.op == "moe_ktq_down" || op.op == "moe_ktq_down_gather") saw_moe_dn = true;
                if (op.op == "hc_cast_route") saw_cast_route = true;
                if (op.op == "hc_cast_add") saw_cast_add = true;
            }
            CHECK(saw_moe_gu);
            CHECK(saw_moe_dn);
            if (cv) {
                CHECK(saw_cast_route);
                CHECK(saw_cast_add);
            }
        };

        run_q35_moe("qwen35-35b-a3b-moe-ktq-base", 1, false, nullptr);
        run_q35_moe("qwen35-35b-a3b-moe-exl3-legacy", 1, true, nullptr);
        run_q35_moe("qwen35-35b-a3b-moe-ktq-tp2", 2, false, nullptr);
        {
            const int64_t E = 2048, n_layers = 4, n_routes = 2, n_experts = 2, max_slots = 256;
            std::vector<float>   cast_dir((size_t)(n_layers * n_experts * E), 0.1f);
            std::vector<float>   cast_router((size_t)((1 + n_routes) * E + 2 * n_routes), 0.1f);
            std::vector<int32_t> cast_rmap((size_t)(n_routes * 3), 0);
            std::vector<int32_t> cast_seq((size_t)(max_slots + 4096), 0);
            RadControlVector cv{};
            cv.n_layers = n_layers; cv.n_embd = E;
            cv.cast_dir = cast_dir.data(); cv.cast_router = cast_router.data();
            cv.cast_rmap = cast_rmap.data(); cv.cast_seq_route = cast_seq.data();
            cv.cast_router_layer = 1; cv.cast_n_routes = n_routes; cv.cast_n_experts = n_experts;
            cv.cast_max_slots = max_slots; cv.cast_first = 1; cv.cast_last = 3;
            cv.cast_min_margin = 0.05f; cv.cast_flags = 1u;
            run_q35_moe("qwen35-35b-a3b-moe-ktq-hats-cast", 1, false, &cv);
        }
    }
    if (tested == 0) SKIP("no libr4d+ktqi or libbw kernel library found in %s", kdir.c_str());
}

/* NemoChonk / MistralLarge5 (GDP + SDSA + Wide-Residual + Latent-MoE + Pixtral Vision + MTP):
 * verify zero device-band misses on BOTH libr4d and libbw across TP=1/TP=2, BF16+MXFP4 & IQ8R+MXFP4,
 * bf16 & fp8 KV cache, Pixtral vision, MTP, and HATS/CAST v3+ steering. */
TEST(declare_matrix_mistrallarge5_blackwell) {
    std::string kdir;
    const auto libs = discover_gpu_libs(&kdir);
    if (libs.empty()) SKIP("no GPU kernel library found in %s", kdir.c_str());

    const int64_t E = 3072, n_layers = 9, n_routes = 2, n_experts = 2, max_slots = 256;
    std::vector<float>   cast_dir((size_t)(n_layers * n_experts * E), 0.1f);
    std::vector<float>   cast_router((size_t)((1 + n_routes) * E + 2 * n_routes), 0.1f);
    std::vector<int32_t> cast_rmap((size_t)(n_routes * 3), 0);
    std::vector<int32_t> cast_seq((size_t)(max_slots + 4096), 0);
    RadControlVector cv{};
    cv.n_layers = n_layers; cv.n_embd = E;
    cv.cast_dir = cast_dir.data(); cv.cast_router = cast_router.data();
    cv.cast_rmap = cast_rmap.data(); cv.cast_seq_route = cast_seq.data();
    cv.cast_router_layer = 4; cv.cast_n_routes = n_routes; cv.cast_n_experts = n_experts;
    cv.cast_max_slots = max_slots; cv.cast_first = 4; cv.cast_last = 8;
    cv.cast_min_margin = 0.05f; cv.cast_flags = 1u;

    int tested = 0;
    for (const std::string& lib : libs) {
        if (lib != "libr4d" && lib != "libbw") continue;
        ++tested;
        BackendEnv env;
        REQUIRE(env.init(kdir, lib));
        const Plugin* ap = env.arch_plugin("mistrallarge5");
        REQUIRE(ap != nullptr && ap->arch_declare != nullptr);

        std::string why;
        CompiledRecipe chonk_native, chonk_iq8r_head, chonk_iq8r_df2_u2, chonk_iq8r_df2_shared;
        REQUIRE(chonk_native.load_text(kNemochonkNativeRecipe, "inline:chonk-native", env.reg, &why));
        REQUIRE(chonk_native.load_text(
            "mtp.blk.*.ffn_gate_up_exps.*.weight rtn codes=fp4_e2m1 group=32 scale=e8m0\n"
            "mtp.blk.*.ffn_down_exps.*.weight    rtn codes=fp4_e2m1 group=32 scale=e8m0\n"
            "mtp.*                               cast dtype=bf16\n",
            "inline:chonk-native-mtp", env.reg, &why));
        REQUIRE(chonk_iq8r_head.load_file("nemochonk-nano-iq8r-head.recipe", env.reg, &why));
        REQUIRE(chonk_iq8r_head.load_text(
            "blk.*.ffn_gate_up_exps.*.weight     rtn codes=fp4_e2m1 group=32 scale=e8m0\n"
            "blk.*.ffn_down_exps.*.weight        rtn codes=fp4_e2m1 group=32 scale=e8m0\n"
            "mtp.blk.*.ffn_gate_up_exps.*.weight rtn codes=fp4_e2m1 group=32 scale=e8m0\n"
            "mtp.blk.*.ffn_down_exps.*.weight    rtn codes=fp4_e2m1 group=32 scale=e8m0\n",
            "inline:chonk-head-mxfp4", env.reg, &why));
        REQUIRE(chonk_iq8r_df2_u2.load_file("nemochonk-nano-iq8r-dflash2.recipe", env.reg, &why));
        REQUIRE(chonk_iq8r_df2_u2.load_text(
            "blk.*.ffn_gate_up_exps.*.weight     rtn codes=fp4_e2m1 group=32 scale=e8m0\n"
            "blk.*.ffn_down_exps.*.weight        rtn codes=fp4_e2m1 group=32 scale=e8m0\n",
            "inline:chonk-df2-mxfp4", env.reg, &why));
        REQUIRE(chonk_iq8r_df2_shared.load_file("nemochonk-nano-iq8r-dflash2.recipe", env.reg, &why));
        REQUIRE(chonk_iq8r_df2_shared.load_text(
            "blk.*.ffn_gate_up_exps.*.weight     rtn codes=fp4_e2m1 group=32 scale=e8m0\n"
            "blk.*.ffn_down_exps.*.weight        rtn codes=fp4_e2m1 group=32 scale=e8m0\n",
            "inline:chonk-df2-shared-mxfp4", env.reg, &why));

        auto run_ml5 = [&](const char* label, const CompiledRecipe& cr, bool iq8r_meta,
                           int tp, uint32_t kv_dtype, bool with_vision, int max_spec,
                           const RadControlVector* cvec, bool with_df2 = false,
                           bool df2_shared_head = false) {
            MetaKV mk = nemochonk_meta(with_vision);
            if (iq8r_meta) {
                mk.set("quantization_config.quant_method", "w8a8")
                  .set("quantization_config.fmt", "fwht128");
            }
            if (with_df2) {
                mk.set("mtp.n_layers", "0")
                  .set("mtp.depth", "0")
                  .set("draft.architectures", "DFlash2DraftModel")
                  .set("draft.num_hidden_layers", "5")
                  .set("draft.hidden_size", "3072")
                  .set("draft.intermediate_size", "6144")
                  .set("draft.num_attention_heads", "16")
                  .set("draft.num_key_value_heads", "2")
                  .set("draft.head_dim", "128")
                  .set("draft.sliding_window", "2048")
                  .set("draft.use_sliding_window", "1")
                  .set("draft.layer_types",
                       "sliding_attention,sliding_attention,sliding_attention,sliding_attention,sliding_attention")
                  .set("draft.is_causal", "1")
                  .set("draft.rms_norm_eps", "1e-6")
                  .set("draft.rope_theta", "10000.0")
                  .set("draft.dflash_config.block_size", "16")
                  .set("draft.dflash_config.mask_token_id", "999")
                  .set("draft.dflash_config.conv_kernel_size", "2")
                  .set("draft.dflash_config.conv_group_size", "16")
                  .set("draft.dflash_config.selector_rank", "256")
                  .set("draft.dflash_config.selector_top_k", "32")
                  .set("draft.dflash_config.tap_mode", "readout")
                  .set("draft.dflash_config.target_layer_ids", "3,5,9");
            }
            const RadModelMeta* meta = mk.meta();
            RadBuildCtx c2{};
            c2.rank = 0; c2.world_size = tp;
            c2.max_tok = 2048; c2.max_seqs = 8; c2.max_ctx = 32768;
            c2.max_spec = max_spec;
            c2.kv_dtype = kv_dtype;
            c2.max_enc_patches = with_vision ? 4096 : 0;
            c2.cvec = cvec;

            Builder b2(env.reg, *meta, c2);
            b2.set_instances(false);
            b2.set_allow_unsized_sources(true);
            b2.set_sources([&](const std::string& name, const Program&, WeightSource* out) -> int {
                if (name.rfind("output.k", 0) == 0) return RAD_E_NOTFOUND;
                if (df2_shared_head && name == "dflash.draft_head.weight") return RAD_E_NOTFOUND;
                if (!cr.recipe.match(name)) return RAD_E_NOTFOUND;
                const int64_t dummy_shape[RAD_MAX_RANK] = { 2048, 2048, 0, 0 };
                cr.encoding_for(name, RAD_BF16, 2, dummy_shape, &out->enc);
                out->rank = 0;
                return RAD_OK;
            });

            const int rc = ap->arch_declare(&b2, meta, &c2);
            const int frc = rc == RAD_OK ? b2.finish() : rc;
            const auto misses = b2.program().device_holes(/*host_backend=*/false);
            if (rc != RAD_OK || frc != RAD_OK || !b2.errors().empty() || !misses.empty()) {
                std::ostringstream os;
                os << "[" << env.lib_stem << "] " << label << " tp=" << tp
                   << " kv=" << (kv_dtype == RAD_F8E4M3 ? "fp8" : "bf16")
                   << ": rc=" << rc << " frc=" << frc
                   << " errs=" << b2.errors().size() << " misses=" << misses.size();
                if (!b2.errors().empty()) os << " err='" << b2.errors().front() << "'";
                if (!misses.empty()) {
                    std::map<std::string, int> unique_ops;
                    for (const auto* m : misses) unique_ops[m->op]++;
                    os << " [ops:";
                    for (const auto& [op, cnt] : unique_ops) os << " " << op << "(" << cnt << ")";
                    os << "]";
                }
                for (size_t i = 0; i < std::min<size_t>(misses.size(), 8); ++i)
                    os << "\n    " << misses[i]->line();
                ::radtest::fail(__FILE__, __LINE__, os.str());
                return;
            }
            bool saw_gdp = false, saw_sdsa = false, saw_wres = false;
            bool saw_pixtral = false, saw_embed_attn = false, saw_cr = false, saw_ca = false;
            bool saw_df_conv = false, saw_df_sel = false;
            for (const auto& op : b2.program().ops) {
                if (op.op == "gdp_chunk") saw_gdp = true;
                if (op.op == "mqa_attn_sparse") saw_sdsa = true;
                if (op.op == "wres_read" || op.op == "wres_read_had_quant_i8g" ||
                    op.op == "wres_read_had_quant_i8g_dual") saw_wres = true;
                if (op.op == "pixtral_rope") saw_pixtral = true;
                if (op.op == "embed_attn") saw_embed_attn = true;
                if (op.op == "hc_cast_route") saw_cr = true;
                if (op.op == "hc_cast_add") saw_ca = true;
                if (op.op == "dflash_conv") saw_df_conv = true;
                if (op.op == "dflash_select") saw_df_sel = true;
            }
            CHECK(saw_gdp);
            CHECK(saw_sdsa);
            CHECK(saw_wres);
            if (with_vision) { CHECK(saw_pixtral); CHECK(saw_embed_attn); }
            if (cvec) { CHECK(saw_cr); CHECK(saw_ca); }
            if (with_df2 && max_spec > 0) {
                CHECK(saw_df_conv);
                CHECK(saw_df_sel);
                /* Verify GDP linear group got per-group anchor_rec_per_slot=14, max_factor=2. */
                bool saw_gdp_group = false;
                for (size_t gi = 1; gi < b2.program().kv_groups.size(); ++gi) {
                    const auto& kgi = b2.program().kv_groups[gi];
                    if (kgi.decl.kind == RAD_KV_LINEAR) {
                        saw_gdp_group = true;
                        CHECK_EQ(kgi.anchor_rec_per_slot, 14ll);
                        CHECK_EQ(kgi.anchor_max_factor_copies, 2ll);
                    }
                }
                CHECK(saw_gdp_group);
            }
        };

        for (int tp : { 1, 2 }) {
            for (uint32_t kv : { (uint32_t)RAD_BF16, (uint32_t)RAD_F8E4M3 }) {
                run_ml5("ml5-bf16-vis-mtp",      chonk_native,    false, tp, kv, true,  3, nullptr);
                run_ml5("ml5-iq8r-vis-mtp",      chonk_iq8r_head, true,  tp, kv, true,  3, nullptr);
            }
            run_ml5("ml5-bf16-hats-cast",        chonk_native,    false, tp, RAD_F8E4M3, true,  3, &cv);
            run_ml5("ml5-iq8r-hats-cast",        chonk_iq8r_head, true,  tp, RAD_F8E4M3, true,  3, &cv);
            run_ml5("ml5-iq8r-df2-u2-d15",       chonk_iq8r_df2_u2,     true, tp, RAD_F8E4M3, true, 15, nullptr, true, false);
            run_ml5("ml5-iq8r-df2-u2-d7",        chonk_iq8r_df2_u2,     true, tp, RAD_F8E4M3, true,  7, nullptr, true, false);
            run_ml5("ml5-iq8r-df2-shared-d15",   chonk_iq8r_df2_shared, true, tp, RAD_F8E4M3, true, 15, nullptr, true, true);
        }
    }
    if (tested == 0) SKIP("no libr4d or libbw kernel library found in %s", kdir.c_str());
}

/* Live Host-RAM Sparse-KV Streaming (--kv-resident): verify kv_store_streamed,
 * qk_norm_rope_gate_kv_store_streamed, and kv_resolve declare & resolve with zero device holes
 * on BOTH libr4d and libbw across bf16, i8, i6r, and i4r KV caches. */
TEST(declare_matrix_kvstream_sparse) {
    std::string kdir;
    const auto libs = discover_gpu_libs(&kdir);
    if (libs.empty()) SKIP("no GPU kernel library found in %s", kdir.c_str());

    int tested = 0;
    for (const std::string& lib : libs) {
        if (lib != "libr4d" && lib != "libbw") continue;
        ++tested;
        BackendEnv env;
        REQUIRE(env.init(kdir, lib));
        const Plugin* ap = env.arch_plugin("qwen4exp_fp8");
        REQUIRE(ap != nullptr && ap->arch_declare != nullptr);

        std::string why;
        CompiledRecipe iq5r;
        REQUIRE(iq5r.load_file("qwen4-35b-a3b-iq5r-df2.recipe", env.reg, &why));
        REQUIRE(iq5r.load_text(kQwen4PlainAuxRecipe, "inline:qwen4-aux", env.reg, &why));

        const uint32_t kKvStreamDts[] = {
            (uint32_t)RAD_BF16, (uint32_t)RAD_I8, (uint32_t)RAD_I6R, (uint32_t)RAD_I4R,
#ifdef RAD_OMNI_ONLY
            (uint32_t)RAD_I6_4R,
#endif
        };
        for (uint32_t kv_dt : kKvStreamDts) {
            MetaKV mk = qwen4_35b_a3b_meta(/*with_df2=*/true);
            const RadModelMeta* meta = mk.meta();
            RadBuildCtx c2{};
            c2.rank = 0;
            c2.world_size = 1;
            c2.max_tok = 2048;
            c2.max_seqs = 4;
            c2.max_ctx = 65536;
            c2.max_spec = 7;
            c2.kv_dtype = kv_dt;
            c2.kv_stream_ok = 1;
            c2.kv_resident_blocks = 16384;

            Builder b2(env.reg, *meta, c2);
            b2.set_instances(false);
            b2.set_allow_unsized_sources(true);
            b2.set_sources([&](const std::string& name, const Program&, WeightSource* out) -> int {
                if (name.rfind("output.k", 0) == 0) return RAD_E_NOTFOUND;
                if (!iq5r.recipe.match(name)) return RAD_E_NOTFOUND;
                const int64_t dummy_shape[RAD_MAX_RANK] = { 2048, 2048, 0, 0 };
                iq5r.encoding_for(name, RAD_BF16, 2, dummy_shape, &out->enc);
                out->rank = 0;
                return RAD_OK;
            });

            const int rc = ap->arch_declare(&b2, meta, &c2);
            const int frc = rc == RAD_OK ? b2.finish() : rc;
            const auto misses = b2.program().device_holes(/*host_backend=*/false);
            if (rc != RAD_OK || frc != RAD_OK || !b2.errors().empty() || !misses.empty()) {
                std::ostringstream os;
                os << "[" << env.lib_stem << "] qwen4-35b-kvstream kv=" << rad_dtype_name(kv_dt)
                   << ": rc=" << rc << " frc=" << frc
                   << " errs=" << b2.errors().size() << " misses=" << misses.size();
                if (!b2.errors().empty()) os << " err='" << b2.errors().front() << "'";
                for (size_t i = 0; i < std::min<size_t>(misses.size(), 8); ++i)
                    os << "\n    " << misses[i]->line();
                ::radtest::fail(__FILE__, __LINE__, os.str());
                continue;
            }
            bool saw_resolve = false, saw_store = false, saw_folded = false;
            for (const auto& op : b2.program().ops) {
                if (op.op == "kv_resolve") saw_resolve = true;
                if (op.op == "kv_store_streamed") saw_store = true;
                if (op.op == "qk_norm_rope_gate_kv_store_streamed") saw_folded = true;
            }
            CHECK(saw_resolve);
            CHECK(saw_store);
            CHECK(saw_folded);
        }

        /* Also verify libbw directly resolves fp8_e4m3 (GLM-5.3 MLA), i8+rope_dim (HyV4-Flash MLA),
         * fused fp8_e4m3 + f16/f32 q_dtype, and kv_resolve for MLA block sizes via Registry::select. */
        if (lib == "libbw") {
            auto check_sel = [&](const char* op, const Geometry& g, const char* expect_row) {
                const KernelRow* k = env.reg.select(op, g, RAD_DOMAIN_DEVICE);
                CHECK(k != nullptr && k->info != nullptr);
                if (k && k->info && expect_row) CHECK(std::string(k->info->name) == expect_row);
            };
            {
                Geometry g;
                g.set_i("M", 64); g.set_i("head_dim", 288); g.set_i("n_head_kv", 1);
                g.set_i("block_size", 16); g.set_s("kv_dtype", "fp8_e4m3");
                check_sel("kv_store_streamed", g, "bw_kv_store_streamed");
            }
            {
                Geometry g;
                g.set_i("M", 64); g.set_i("head_dim", 288); g.set_i("n_head_kv", 1);
                g.set_i("block_size", 16); g.set_s("kv_dtype", "i8"); g.set_i("rope_dim", 64);
                check_sel("kv_store_streamed", g, "bw_kv_store_streamed");
            }
            {
                Geometry g;
                g.set_i("M", 64); g.set_i("head_dim", 256); g.set_i("n_head", 16);
                g.set_i("n_head_kv", 2); g.set_i("rot", 64); g.set_s("q_dtype", "bf16");
                g.set_i("block_size", 16); g.set_s("kv_dtype", "fp8_e4m3");
                check_sel("qk_norm_rope_gate_kv_store_streamed", g, "bw_qk_norm_rope_gate_kv_store_streamed");
            }
            {
                Geometry g;
                g.set_i("M", 64); g.set_i("head_dim", 128); g.set_i("n_head", 16);
                g.set_i("n_head_kv", 2); g.set_i("rot", 64); g.set_s("q_dtype", "f16");
                g.set_i("block_size", 16); g.set_s("kv_dtype", "i8");
                check_sel("qk_norm_rope_gate_kv_store_streamed", g, "bw_qk_norm_rope_gate_kv_store_streamed");
            }
            {
                Geometry g;
                g.set_i("M", 1); g.set_i("blocks", 65536); g.set_i("slots", 8192);
                g.set_i("sel_pitch", 2049); g.set_i("block_bytes", 10496);
                check_sel("kv_resolve", g, "bw_kv_resolve");
            }
        }
    }
    if (tested == 0) SKIP("no libr4d or libbw kernel library found in %s", kdir.c_str());
}

/* Qwen3.8-Flash-Next (`qwen4exp_fp8`) + incoai DFlash2 (`tap_mode=hc_mean`, 5L, 32Q/8KV h128,
 * SWA=2048, selector_rank=256, selector_top_k=16): verifies `pool_rows` (k=4 on `b_h`) and every
 * DFlash2 op resolve with zero device-band misses on BOTH libr4d and libbw / bw_schema_probe. */
TEST(declare_matrix_qwen38_flash_next_dflash2_hc_mean) {
    std::string kdir;
    auto libs = discover_gpu_libs(&kdir);
    const char* only = std::getenv("RAD_DECLARE_MATRIX_ONLY");
    if ((!only || !*only || std::strcmp(only, "libbw") == 0) &&
        fs::exists(fs::path(kdir) / "libbw.so") &&
        std::find(libs.begin(), libs.end(), "libbw") == libs.end()) {
        libs.push_back("libbw");
    } else if ((!only || !*only || std::strcmp(only, "bw_schema_probe") == 0) &&
               fs::exists(fs::path(RAD_MATRIX_HOME) / "testkernels/bwprobe/bw_schema_probe.so") &&
               std::find(libs.begin(), libs.end(), "libbw") == libs.end()) {
        libs.push_back("bw_schema_probe");
    }

    auto qfn_hcmean_meta = []() {
        RadModelMeta m{};
        m.arch_id     = "qwen4exp";
        m.name        = "matrix-qwen38-flash-next-df2-hcmean";
        m.quant       = "";
        m.n_layers    = 4;
        m.n_embd      = 2560;
        m.n_head      = 24;
        m.n_head_kv   = 2;
        m.head_dim    = 256;
        m.n_ff        = 640;
        m.n_vocab     = 248320;
        m.n_ctx_train = 262144;
        m.rms_eps     = 1e-6f;
        m.rope_theta  = 1e7f;
        m.rope_scale  = 1.0f;
        MetaKV kv(m);
        kv.set("full_attention_interval", "4")
          .set("hc_count", "4")
          .set("hc_lowrank", "320")
          .set("heads_per_ngram", "8")
          .set("hidden_act", "silu")
          .set("indexer_budget", "2048")
          .set("indexer_compress_ratio", "4")
          .set("indexer_head_dim", "128")
          .set("indexer_n_heads", "4")
          .set("layer_types", "linear_attention linear_attention linear_attention full_attention")
          .set("linear_conv_kernel_dim", "4")
          .set("linear_key_head_dim", "128")
          .set("linear_num_key_heads", "16")
          .set("linear_num_value_heads", "48")
          .set("linear_value_head_dim", "128")
          .set("make_ngram_vocab_size_divisible_by", "128")
          .set("moe_intermediate_size", "640")
          .set("mtp_num_hidden_layers", "0")
          .set("ngram_size", "3")
          .set("ngram_vocab_size_base", "20000000")
          .set("num_experts", "512")
          .set("num_experts_per_tok", "10")
          .set("output_gate_type", "sigmoid")
          .set("partial_rotary_factor", "0.25")
          .set("ple_conv_kernel_size", "4")
          .set("ple_embed_dim", "2560")
          .set("ple_layer_ids", "2")
          .set("shared_expert_intermediate_size", "640")
          .set("split_ngram_parts", "128")
          .set("rope_parameters.partial_rotary_factor", "0.25")
          .set("eos_token_id", "248044")
          .set("draft.architectures", "DFlash2DraftModel")
          .set("draft.num_hidden_layers", "5")
          .set("draft.hidden_size", "2560")
          .set("draft.head_dim", "128")
          .set("draft.num_attention_heads", "32")
          .set("draft.num_key_value_heads", "8")
          .set("draft.intermediate_size", "7680")
          .set("draft.rms_norm_eps", "1e-06")
          .set("draft.rope_theta", "10000")
          .set("draft.vocab_size", "248320")
          .set("draft.is_causal", "0")
          .set("draft.use_sliding_window", "1")
          .set("draft.sliding_window", "2048")
          .set("draft.dflash_config.tap_mode", "hc_mean")
          .set("draft.dflash_config.target_layer_ids", "0 1 2 3")
          .set("draft.dflash_config.block_size", "8")
          .set("draft.dflash_config.mask_token_id", "248077")
          .set("draft.dflash_config.selector_rank", "256")
          .set("draft.dflash_config.selector_top_k", "16")
          .set("draft.dflash_config.conv_kernel_size", "2")
          .set("draft.dflash_config.conv_group_size", "16");
        return kv;
    };

    int tested = 0;
    for (const std::string& lib : libs) {
        if (lib != "libr4d" && lib != "libbw" && lib != "bw_schema_probe") continue;
        ++tested;
        BackendEnv env;
        REQUIRE(env.init(kdir, lib));
        std::string why;
        CompiledRecipe qfn_df2;
        REQUIRE(qfn_df2.load_file("qwen38-flash-next-dflash2.recipe", env.reg, &why));
        if (lib == "libr4d") {
            REQUIRE(qfn_df2.load_file("qwen4exp-w4nl64-i8-hc8m.recipe", env.reg, &why));
            REQUIRE(qfn_df2.load_text(kQwen4PlainAuxRecipe, "inline:qwen4-aux", env.reg, &why));
            for (uint32_t kv : { (uint32_t)RAD_BF16, (uint32_t)RAD_I8 }) {
                for (int tp : { 1, 2 }) {
                    check_declare_case(env, "qwen38-flash-next-df2-hcmean", "qwen4exp_fp8",
                                       qfn_hcmean_meta(), qfn_df2, kv, tp, /*max_spec=*/7);
                }
            }
        } else {
            /* Blackwell (libbw / bw_schema_probe): IQ8R trunk + BF16 HC mix + hc_mean DFlash2. */
            REQUIRE(qfn_df2.load_text(
                "*_hc_down.weight cast dtype=bf16\n"
                "*_hc_up.weight   cast dtype=bf16\n",
                "inline:bw-hc-bf16", env.reg, &why));
            REQUIRE(qfn_df2.load_file("qwen4-35b-a3b-iq8r.recipe", env.reg, &why));
            REQUIRE(qfn_df2.load_text(kQwen4PlainAuxRecipe, "inline:qwen4-aux", env.reg, &why));
            for (uint32_t kv : { (uint32_t)RAD_BF16, (uint32_t)RAD_I8 }) {
                check_declare_case(env, "qwen38-flash-next-df2-hcmean-bw", "qwen4exp_fp8",
                                   qfn_hcmean_meta(), qfn_df2, kv, /*tp=*/1, /*max_spec=*/7);
            }
        }
    }
    if (tested == 0) SKIP("no libr4d, libbw, or bw_schema_probe kernel library found in %s", kdir.c_str());
}

RAD_TEST_MAIN()
