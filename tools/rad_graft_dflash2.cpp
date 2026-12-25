/* rad-graft-dflash2 -- fast CPU-only DFlash2 drafter grafter onto an existing .rad or .omni
 * container (e.g. NemoChonk-Nano-95B-A7B IQ8R / KTQ).
 *
 * Key invariants:
 *   1. Opens .omni directly via OmniFile + RadFile::open_slice(weights_section) or plain .rad.
 *   2. Copies existing trunk weights verbatim (verifying output.weight is byte-unchanged).
 *   3. --strip-mtp removes mtp.* weight entries AND mtp.* metadata keys cleanly.
 *   4. --head u2 copies existing BF16-derived mtp.draft_head.weight (RAD_U2) raw under
 *      dflash.draft_head.weight (or quantizes from explicit --bf16-head safetensors); NEVER
 *      double-quantizes i8/KTQ output.weight into U2! --head shared omits dflash.draft_head.weight.
 *   5. Quantizes/packs dflash.* weights via the architecture plugin's own declare() + optional
 *      recipe rules (quantise_weight) and validates the sealed container at max_spec=0, 7, and
 *      trained block_size-1 before atomic publish.
 */
#include "iface.h"
#include "format/checkpoint.h"
#include "format/omni.h"
#include "format/quantise.h"
#include "format/recipe.h"
#include "text/tokenizer.h"
#include "format/crypto_hash.h"

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <tuple>
#include <unistd.h>
#include <vector>

namespace rad {
namespace {

enum class HeadMode { Auto, U2, Shared };

struct GraftArgs {
    std::string base_path;
    std::string draft_dir;
    std::string out_path;
    std::string recipe_path;
    std::string bf16_head_dir;
    std::string tap_mode;
    std::string home;
    std::vector<std::string> hierarchy;
    HeadMode head_mode = HeadMode::Auto;
    bool strip_mtp = false;
    bool plan_only = false;
};

void usage() {
    std::fprintf(stderr,
        "usage: rad-graft-dflash2 <base.rad|base.omni> --draft <dflash2_dir> -o <out.rad>\n"
        "                         [--recipe <file.recipe>] [--head auto|u2|shared]\n"
        "                         [--bf16-head <safetensors_dir>] [--tap-mode <mode>]\n"
        "                         [--strip-mtp] [--plan-only] [--home <dir>]\n"
        "                         [--kernels <list>]\n");
}

bool is_mtp_meta(std::string_view k) {
    return k.starts_with("mtp.");
}

bool is_draft_meta(std::string_view k) {
    return k.starts_with("draft.");
}

std::string meta_value_str(const RadFile& f, const RadFileKV& kv) {
    if (kv.type == RAD_P_INT) return std::to_string(kv.v.i);
    if (kv.type == RAD_KV_F64) return fmt("%.17g", kv.v.f);
    return f.str(kv.v.s);
}

struct PendingOutput {
    std::string dir, path;
    ~PendingOutput() {
        if (dir.empty()) return;
        ::unlink(path.c_str());
        ::unlink((path + ".blob.tmp").c_str());
        ::rmdir(dir.c_str());
    }
    int begin(const std::string& out) {
        std::string pattern = out + ".tmp-XXXXXX";
        if (!::mkdtemp(pattern.data())) {
            RAD_ERR("%s: cannot stage output: %s", out.c_str(), std::strerror(errno));
            return RAD_E_IO;
        }
        dir = std::move(pattern);
        path = dir + "/model.rad";
        return RAD_OK;
    }
};

int copy_vocab(RadWriter& writer, const RadFile& base, bool aux) {
    const VocabSection section = aux ? base.aux_vocab() : base.vocab();
    if (!section) return RAD_OK;
    if (section.h->flags & ~uint64_t(RAD_VOCAB_IGNORE_MERGES)) {
        RAD_ERR("rad-graft-dflash2: %svocabulary carries unsupported flags 0x%llx",
                aux ? "auxiliary " : "", (unsigned long long)section.h->flags);
        return RAD_E_UNSUPPORTED;
    }
    VocabBuild vocab;
    RAD_TRY(vocab_deserialize(base.base(), base.size(), section.h, vocab));
    struct Sink : StringSink {
        RadWriter& writer;
        explicit Sink(RadWriter& w) : writer(w) {}
        rad_stroff intern(std::string_view s) override { return writer.intern_string(s); }
    } sink(writer);
    std::vector<uint8_t> blob;
    RAD_TRY(vocab_serialize(vocab, sink, 0, blob));
    return aux ? writer.set_aux_vocab_section(blob.data(), blob.size())
               : writer.set_vocab_section(blob.data(), blob.size());
}

int hash_entry(const RadFile& f, const RadFileEntry& e, std::string* hex_out) {
    Sha256 h;
    constexpr int64_t kChunk = 4 << 20;
    std::vector<uint8_t> buf((size_t)kChunk);
    for (uint32_t k = 0; k < e.n_planes; ++k) {
        const RadFilePlane& p = f.plane(e, (int)k);
        for (int64_t off = 0; off < (int64_t)p.bytes; off += kChunk) {
            const int64_t n = std::min(kChunk, (int64_t)p.bytes - off);
            RAD_TRY(f.read_at(buf.data(), n, p.offset + off));
            h.update(buf.data(), (size_t)n);
        }
    }
    uint8_t dig[32];
    h.finish(dig);
    *hex_out = sha256_to_hex(dig);
    return RAD_OK;
}

struct GraftJob {
    RadWriter::Weight weight;
    const RadFileEntry* base_entry = nullptr;  /* verbatim copy from base container */
    const CkptWeight*   ckpt_w     = nullptr;  /* from draft_ck or bf16_head_ck */
    const CompiledRule* rule       = nullptr;  /* non-null -> quantise_weight */
    bool                widen_f32  = false;    /* plain BF16/F16/F32 norm stored as F32 */
    int64_t             index      = -1;
};

int run_graft(const GraftArgs& a) {
    if (!a.plan_only) {
        struct stat st{};
        if (::lstat(a.out_path.c_str(), &st) == 0 || errno != ENOENT) {
            RAD_ERR("%s: output path already exists (refusing to overwrite)", a.out_path.c_str());
            return RAD_E_INVAL;
        }
    }

    /* 1. Open base container (.omni slice or plain .rad). */
    OmniFile omni;
    RadFile base;
    if (omni_file_is_magic(a.base_path)) {
        std::string err;
        RAD_TRY(omni.open(a.base_path, /*verify_all_sections=*/false, &err));
        const OmniSectionInfo* ws = omni.weights_section();
        if (!ws) {
            RAD_ERR("%s: .omni container has no WEIGHTS section", a.base_path.c_str());
            return RAD_E_FORMAT;
        }
        RAD_INFO("rad-graft-dflash2: opened .omni WEIGHTS slice (offset=%llu, size=%llu)",
                 (unsigned long long)ws->offset, (unsigned long long)ws->size);
        RAD_TRY(base.open_slice(a.base_path.c_str(), (int64_t)ws->offset, (int64_t)ws->size));
    } else {
        RAD_TRY(base.open(a.base_path.c_str()));
    }

    const RadFileHeader& h = base.header();
    const std::string arch = base.str(h.arch_id);
    const std::string quant = base.str(h.quant);
    const std::string mname = base.str(h.model_name);

    /* 2. Open DFlash2 draft safetensors directory under "draft." namespace. */
    Checkpoint draft_ck;
    RAD_TRY(draft_ck.add_draft(a.draft_dir, "draft."));
    const MetaOwn& dmeta = draft_ck.meta();
    const char* da = dmeta.get("draft.architectures");
    if (!da || !std::strstr(da, "DFlash2")) {
        RAD_ERR("%s: draft.architectures '%s' is not a DFlash2 drafter",
                a.draft_dir.c_str(), da ? da : "");
        return RAD_E_UNSUPPORTED;
    }

    /* 3. Load plugins (includes quantizers from $HOME/quantizers) and parse optional recipe. */
    LoadedPlugins plugins;
    RAD_TRY(rad_tools_load_plugins(a.home, a.hierarchy, arch, quant, &plugins));
    Registry& reg = plugins.registry ? *plugins.registry : rad_tools_registry();

    Recipe recipe;
    if (!a.recipe_path.empty()) {
        std::ifstream ifs(a.recipe_path);
        if (!ifs) {
            RAD_ERR("rad-graft-dflash2: cannot open recipe '%s'", a.recipe_path.c_str());
            return RAD_E_IO;
        }
        std::ostringstream oss;
        oss << ifs.rdbuf();
        std::string why;
        RAD_TRY(recipe.add_text(oss.str(), a.recipe_path, &why));
    }

    /* 4. Resolve --head mode (ZERO i8/KTQ -> u2 double quantization, and reject shortlisted/permuted
     *    KTQ MTP draft heads whose rows != n_vocab or carry mtp.draft_vocab.ids!). */
    ContainerMeta base_cm(base);
    const RadFileEntry* base_mtp_u2 = base.find("mtp.draft_head.weight");
    const bool base_has_shortlist = base.find("mtp.draft_vocab.ids") != nullptr;
    const bool base_has_u2 =
        base_mtp_u2 && !base_has_shortlist && base_mtp_u2->n_planes >= 2 &&
        base_mtp_u2->rank == 2 &&
        base_mtp_u2->shape[0] == base_cm.meta.n_vocab &&
        base_mtp_u2->shape[1] == base_cm.meta.n_embd &&
        base.encoding(*base_mtp_u2).plane[0].dtype == RAD_U2;
    Checkpoint bf16_head_ck;
    bool use_raw_u2_copy = false;
    bool use_bf16_u2_quant = false;
    if (a.head_mode == HeadMode::Shared) {
        RAD_INFO("rad-graft-dflash2: head mode = shared (w_thead, 0 MiB extra)");
    } else if (base_has_u2 && a.bf16_head_dir.empty()) {
        use_raw_u2_copy = true;
        RAD_INFO("rad-graft-dflash2: head mode = u2 (raw copy from full-vocab base "
                 "mtp.draft_head.weight; zero double-quantization)");
    } else if (!a.bf16_head_dir.empty()) {
        RAD_TRY(bf16_head_ck.open(a.bf16_head_dir));
        use_bf16_u2_quant = true;
        RAD_INFO("rad-graft-dflash2: head mode = u2 (quantizing BF16 output.weight from %s)",
                 a.bf16_head_dir.c_str());
    } else if (a.head_mode == HeadMode::U2) {
        RAD_ERR("rad-graft-dflash2: --head u2 requested, but base has no full-vocab unpermuted U2 "
                "mtp.draft_head.weight (%s) and --bf16-head was not provided (refusing to "
                "double-quantize i8/KTQ output.weight or copy a shortlisted MTP table)",
                base_has_shortlist ? "shortlisted mtp.draft_vocab.ids present" : "absent/shape mismatch");
        return RAD_E_UNSUPPORTED;
    } else {
        RAD_INFO("rad-graft-dflash2: head mode = auto -> shared (no full-vocab unpermuted U2 "
                 "mtp.draft_head.weight in base)");
    }

    /* 5. Build merged metadata (strip mtp.* when --strip-mtp; replace draft.* with draft_ck). */
    MetaOwn meta;
    meta.arch = arch;
    meta.quant = quant;
    meta.name = mname;
    meta.m = base_cm.meta;
    meta.keys.clear();
    meta.vals.clear();
    for (int64_t i = 0; i < base.meta_count(); ++i) {
        const RadFileKV& kv = base.meta_at(i);
        const char* k = base.str(kv.key);
        if (a.strip_mtp && is_mtp_meta(k)) continue;
        if (is_draft_meta(k)) continue;
        meta.kv(k, meta_value_str(base, kv));
    }
    for (size_t i = 0; i < dmeta.keys.size(); ++i) {
        if (!is_draft_meta(dmeta.keys[i])) continue;
        if (!a.tap_mode.empty() &&
            (dmeta.keys[i] == "draft.dflash_config.tap_mode" ||
             dmeta.keys[i] == "draft.tap_mode"))
            continue;
        meta.kv(dmeta.keys[i], dmeta.vals[i]);
    }
    if (!a.tap_mode.empty())
        meta.kv("draft.dflash_config.tap_mode", a.tap_mode);
    meta.finish();

    RadArchProbe probe{};
    RAD_TRY(rad_tools_probe(plugins, meta.m, &probe));
    if (probe.draft_depth <= 0) {
        RAD_ERR("rad-graft-dflash2: architecture plugin probe reported draft_depth=%d for grafted "
                "DFlash2 metadata", probe.draft_depth);
        return RAD_E_FORMAT;
    }

    /* 6. Declare grafted program at full trained depth to discover canonical dflash.* weights. */
    RadBuildCtx ctx{};
    ctx.world_size = 1;
    ctx.max_tok = 2048;
    ctx.max_seqs = 1;
    ctx.max_ctx = meta.m.n_ctx_train > 0 ? std::min<int64_t>(meta.m.n_ctx_train, 8192) : 8192;
    ctx.max_spec = probe.draft_depth;
    ctx.scope = "";
    if (probe.enc_merge > 0 && *base.get_s("radiance.encoder", ""))
        ctx.max_enc_patches = 1024 - (1024 % probe.enc_merge);

    const auto stored = rad_container_sources(base);
    std::map<std::string, CkptWeight> draft_weights;
    std::map<std::string, std::unique_ptr<CompiledRule>> draft_rules;
    std::map<std::string, RadEncoding> draft_encs;
    CkptWeight bf16_head_cw;
    CompiledRule bf16_head_rule;
    RadEncoding bf16_head_enc{};
    bool bf16_head_resolved = false;

    auto make_qw = [](const std::string& wname, const CkptWeight& cw, int32_t layer,
                      int32_t expert) {
        RadQuantWeight qw{};
        qw.name = wname.c_str();
        qw.rank = cw.rank;
        std::copy_n(cw.shape, RAD_MAX_RANK, qw.shape);
        qw.rows = cw.rows;
        qw.cols = cw.cols;
        qw.layer = layer;
        qw.expert = expert;
        return qw;
    };

    auto provide = [&](const std::string& name, const Program& p, WeightSource* ws) -> int {
        if (a.strip_mtp && name.starts_with("mtp.")) return RAD_E_NOTFOUND;
        if (name == "dflash.draft_head.weight") {
            if (use_raw_u2_copy) {
                ws->enc = base.encoding(*base_mtp_u2);
                ws->rank = base_mtp_u2->rank;
                std::copy_n(base_mtp_u2->shape, RAD_MAX_RANK, ws->shape);
                return RAD_OK;
            }
            if (use_bf16_u2_quant) {
                if (!bf16_head_resolved) {
                    std::string why;
                    /* Resolve target checkpoint's BF16 lm_head via canonical "output.weight"
                     * (which is already name-mapped before DFlash2 declare). */
                    RAD_TRY(ckpt_resolve(bf16_head_ck, p, "output.weight", false, &bf16_head_cw,
                                         &why));
                    const RadEncoding bf16 = rad_enc_plain(RAD_BF16);
                    if (!bf16_head_cw.trivial || !rad_enc_equal(&bf16_head_cw.enc, &bf16)) {
                        RAD_ERR("rad-graft-dflash2: --bf16-head '%s' output.weight is not plain BF16",
                                a.bf16_head_dir.c_str());
                        return RAD_E_DTYPE;
                    }
                    if (bf16_head_cw.rank != 2 ||
                        bf16_head_cw.shape[0] != base_cm.meta.n_vocab ||
                        bf16_head_cw.shape[1] != base_cm.meta.n_embd) {
                        RAD_ERR("rad-graft-dflash2: --bf16-head shape [%lld, %lld] != [%lld, %lld]",
                                (long long)bf16_head_cw.shape[0], (long long)bf16_head_cw.shape[1],
                                (long long)base_cm.meta.n_vocab, (long long)base_cm.meta.n_embd);
                        return RAD_E_SHAPE;
                    }
                    const RecipeRule* rr = recipe.match(name);
                    if (!rr) {
                        RAD_ERR("rad-graft-dflash2: --bf16-head requires a recipe rule for "
                                "dflash.draft_head.weight");
                        return RAD_E_INVAL;
                    }
                    if (bf16_head_rule.build(*rr, reg, &why) != RAD_OK) {
                        RAD_ERR("rad-graft-dflash2: %s", why.c_str());
                        return RAD_E_INVAL;
                    }
                    RadQuantWeight qw = make_qw(name, bf16_head_cw, -1, -1);
                    const int rc = bf16_head_rule.q->encoding(
                        bf16_head_rule.params.data(), (int)bf16_head_rule.params.size(), &qw,
                        &bf16_head_enc);
                    if (rc != RAD_OK) return rc;
                    bf16_head_resolved = true;
                }
                ws->enc = bf16_head_enc;
                ws->rank = bf16_head_cw.rank;
                std::copy_n(bf16_head_cw.shape, RAD_MAX_RANK, ws->shape);
                return RAD_OK;
            }
            return RAD_E_NOTFOUND;
        }
        if (!name.starts_with("dflash.")) return stored(name, p, ws);

        auto it = draft_weights.find(name);
        if (it == draft_weights.end()) {
            CkptWeight cw;
            std::string why;
            const int rc = ckpt_resolve(draft_ck, p, name, false, &cw, &why);
            if (rc < 0) {
                RAD_ERR("rad-graft-dflash2: %s: %s", name.c_str(), why.c_str());
                return rc;
            }
            RadEncoding enc = cw.enc;
            if (const RecipeRule* rr = recipe.match(name)) {
                auto cr = std::make_unique<CompiledRule>();
                if (cr->build(*rr, reg, &why) != RAD_OK) {
                    RAD_ERR("rad-graft-dflash2: %s: %s", name.c_str(), why.c_str());
                    return RAD_E_INVAL;
                }
                RadQuantWeight qw = make_qw(name, cw, -1, -1);
                const int qrc = cr->q->encoding(cr->params.data(), (int)cr->params.size(), &qw, &enc);
                if (qrc != RAD_OK) {
                    RAD_ERR("rad-graft-dflash2: quantizer '%s' refused '%s' (%d)",
                            cr->q->name, name.c_str(), qrc);
                    return qrc;
                }
                draft_rules.emplace(name, std::move(cr));
            }
            draft_encs.emplace(name, enc);
            it = draft_weights.emplace(name, std::move(cw)).first;
        }
        ws->enc = draft_encs.at(name);
        ws->rank = it->second.rank;
        std::copy_n(it->second.shape, RAD_MAX_RANK, ws->shape);
        return RAD_OK;
    };

    auto dead_ops = [](const Program& p) {
        size_t n = 0;
        for (size_t i = 1; i < p.ops.size(); ++i) {
            if (p.ops[i].lora_declined || p.ops[i].optional_declined) continue;
            bool any = false;
            for (const Band& bd : p.ops[i].bands)
                for (int d = 0; d < RAD_N_DOMAINS && !any; ++d)
                    if (bd.dom[d]) any = true;
            if (!any) ++n;
        }
        return n;
    };

    Program prog;
    RAD_TRY(rad_tools_declare(plugins, meta.m, ctx, &prog, {}, nullptr, provide, false));
    if (const size_t dead = dead_ops(prog)) {
        RAD_ERR("rad-graft-dflash2: %zu declared op(s) resolved to no kernel in any domain", dead);
        for (const auto& m : prog.misses) RAD_ERR("    %s", m.line().c_str());
        return RAD_E_UNSUPPORTED;
    }
    if (prog.drafter.kind != RAD_DRAFT_BLOCK) {
        RAD_ERR("rad-graft-dflash2: declared program did not register a RAD_DRAFT_BLOCK drafter");
        return RAD_E_FORMAT;
    }
    if (use_raw_u2_copy || use_bf16_u2_quant) {
        bool has_dh = false;
        for (size_t i = 1; i < prog.weights.size(); ++i)
            if (prog.weights[i].source == "dflash.draft_head.weight") { has_dh = true; break; }
        if (!has_dh) {
            RAD_ERR("rad-graft-dflash2: U2 draft head was selected, but plugin did not declare "
                    "dflash.draft_head.weight");
            return RAD_E_FORMAT;
        }
    }

    /* 7. Build weight copy/quantize job list. */
    std::vector<GraftJob> jobs;
    std::map<std::string, bool> seen_names;
    int64_t stripped_mtp_weights = 0;
    for (int64_t i = 0; i < base.entry_count(); ++i) {
        const RadFileEntry& e = base.entry(i);
        const std::string ename = base.str(e.name);
        if (ename.starts_with("dflash.")) {
            RAD_ERR("rad-graft-dflash2: base already contains '%s'", ename.c_str());
            return RAD_E_INVAL;
        }
        if (a.strip_mtp && ename.starts_with("mtp.")) {
            ++stripped_mtp_weights;
            continue;
        }
        RadWriter::Weight w{ ename, base.str(e.quantizer), base.str(e.options),
                             base.encoding(e), e.rank };
        std::copy_n(e.shape, RAD_MAX_RANK, w.shape);
        w.layer = e.layer; w.expert = e.expert; w.slot = e.slot;
        seen_names[ename] = true;
        jobs.push_back(GraftJob{ std::move(w), &e, nullptr, nullptr, false, -1 });
    }

    for (size_t i = 1; i < prog.weights.size(); ++i) {
        const WeightInfo& wi = prog.weights[i];
        const std::string& wname = wi.source;
        if (!wname.starts_with("dflash.")) continue;
        if (seen_names.count(wname)) continue;
        seen_names[wname] = true;

        if (wname == "dflash.draft_head.weight") {
            if (use_raw_u2_copy) {
                RadWriter::Weight w{ wname, base.str(base_mtp_u2->quantizer),
                                     base.str(base_mtp_u2->options),
                                     base.encoding(*base_mtp_u2), base_mtp_u2->rank };
                std::copy_n(base_mtp_u2->shape, RAD_MAX_RANK, w.shape);
                w.layer = wi.decl.group.layer;
                w.expert = wi.decl.group.expert;
                w.slot = wi.decl.group.slot;
                jobs.push_back(GraftJob{ std::move(w), base_mtp_u2, nullptr, nullptr, false, -1 });
            } else if (use_bf16_u2_quant) {
                RadWriter::Weight w{ wname, bf16_head_rule.rule->quantizer,
                                     bf16_head_rule.rule->options_text(),
                                     bf16_head_enc, bf16_head_cw.rank };
                std::copy_n(bf16_head_cw.shape, RAD_MAX_RANK, w.shape);
                w.layer = wi.decl.group.layer;
                w.expert = wi.decl.group.expert;
                w.slot = wi.decl.group.slot;
                jobs.push_back(GraftJob{ std::move(w), nullptr, &bf16_head_cw,
                                         &bf16_head_rule, false, -1 });
            }
            continue;
        }

        const auto wit = draft_weights.find(wname);
        if (wit == draft_weights.end()) {
            RAD_ERR("rad-graft-dflash2: missing resolved draft weight '%s'", wname.c_str());
            return RAD_E_NOTFOUND;
        }
        const CkptWeight& cw = wit->second;
        const auto rit = draft_rules.find(wname);
        if (rit != draft_rules.end()) {
            const CompiledRule* cr = rit->second.get();
            RadWriter::Weight w{ wname, cr->rule->quantizer, cr->rule->options_text(),
                                 draft_encs.at(wname), cw.rank };
            std::copy_n(cw.shape, RAD_MAX_RANK, w.shape);
            w.layer = wi.decl.group.layer;
            w.expert = wi.decl.group.expert;
            w.slot = wi.decl.group.slot;
            jobs.push_back(GraftJob{ std::move(w), nullptr, &cw, cr, false, -1 });
        } else {
            const bool want_f32 = (wi.decl.dtype == RAD_F32 &&
                                   cw.enc.plane[0].dtype != RAD_F32);
            RadEncoding store_enc = want_f32 ? rad_enc_plain(RAD_F32) : cw.enc;
            RadWriter::Weight w{ wname, "", "", store_enc, cw.rank };
            std::copy_n(cw.shape, RAD_MAX_RANK, w.shape);
            w.layer = wi.decl.group.layer;
            w.expert = wi.decl.group.expert;
            w.slot = wi.decl.group.slot;
            jobs.push_back(GraftJob{ std::move(w), nullptr, &cw, nullptr, want_f32, -1 });
        }
    }

    const int64_t kept_base = base.entry_count() - stripped_mtp_weights;
    const int64_t added_df = (int64_t)jobs.size() - kept_base;
    RAD_INFO("rad-graft-dflash2: base=%lld kept=%lld stripped_mtp=%lld added_dflash=%lld",
             (long long)base.entry_count(), (long long)kept_base,
             (long long)stripped_mtp_weights, (long long)added_df);
    if (a.plan_only) return RAD_OK;

    /* Record base output.weight checksum before writing for mandatory post-seal verification. */
    std::string base_head_sha;
    const RadFileEntry* base_head_e = base.find("output.weight");
    if (base_head_e) RAD_TRY(hash_entry(base, *base_head_e, &base_head_sha));

    std::sort(jobs.begin(), jobs.end(), [](const GraftJob& x, const GraftJob& y) {
        const auto k = [](const RadWriter::Weight& w) {
            return std::tie(w.layer, w.expert, w.slot, w.name);
        };
        return k(x.weight) < k(y.weight);
    });

    PendingOutput pending;
    RAD_TRY(pending.begin(a.out_path));
    RadWriter writer;
    RAD_TRY(writer.begin(pending.path.c_str()));
    writer.set_arch(meta.arch);
    writer.set_model_name(meta.name);
    writer.set_quant(meta.quant);
    writer.set_recipe(a.recipe_path.empty() ? base.str(h.recipe) : recipe.text());
    writer.set_created_by("rad-graft-dflash2");

    for (int64_t i = 0; i < base.meta_count(); ++i) {
        const RadFileKV& kv = base.meta_at(i);
        const char* k = base.str(kv.key);
        if (a.strip_mtp && is_mtp_meta(k)) continue;
        if (is_draft_meta(k)) continue;
        if (kv.type == RAD_P_INT) writer.meta_i(k, kv.v.i);
        else if (kv.type == RAD_KV_F64) writer.meta_f(k, kv.v.f);
        else writer.meta_s(k, base.str(kv.v.s));
    }
    for (size_t i = 0; i < dmeta.keys.size(); ++i) {
        if (!is_draft_meta(dmeta.keys[i])) continue;
        if (!a.tap_mode.empty() &&
            (dmeta.keys[i] == "draft.dflash_config.tap_mode" ||
             dmeta.keys[i] == "draft.tap_mode"))
            continue;
        writer.meta_s(dmeta.keys[i], dmeta.vals[i]);
    }
    if (!a.tap_mode.empty())
        writer.meta_s("draft.dflash_config.tap_mode", a.tap_mode);
    for (int64_t i = 0; i < base.profile_count(); ++i) {
        const RadFileProfile& p = base.profile()[i];
        writer.add_profile(p.layer, p.expert, p.share);
    }
    RAD_TRY(copy_vocab(writer, base, false));
    RAD_TRY(copy_vocab(writer, base, true));

    for (GraftJob& job : jobs) {
        job.index = writer.add_weight(job.weight);
        if (job.index < 0) return (int)job.index;
    }
    RAD_TRY(writer.seal());

    constexpr int64_t kChunk = 4 << 20;
    std::vector<uint8_t> buf((size_t)kChunk);
    std::string why;
    for (const GraftJob& job : jobs) {
        if (job.base_entry) {
            for (uint32_t k = 0; k < job.base_entry->n_planes; ++k) {
                const RadFilePlane& p = base.plane(*job.base_entry, (int)k);
                if (writer.plane_bytes(job.index, (int)k) != (int64_t)p.bytes) {
                    RAD_ERR("rad-graft-dflash2: plane size mismatch copying '%s'",
                            job.weight.name.c_str());
                    return RAD_E_FORMAT;
                }
                for (int64_t off = 0; off < (int64_t)p.bytes; off += kChunk) {
                    const int64_t n = std::min(kChunk, (int64_t)p.bytes - off);
                    RAD_TRY(base.read_at(buf.data(), n, p.offset + off));
                    RAD_TRY(writer.write_plane(job.index, (int)k, off, buf.data(), n));
                }
                base.drop_range(p.offset, p.bytes);
            }
        } else if (job.rule && job.rule->q) {
            const CkptWeight& cw = *job.ckpt_w;
            RadQuantWeight qw = make_qw(job.weight.name, cw, job.weight.layer, job.weight.expert);
            QuantIo io;
            io.read = [&](int64_t r0, int64_t n, float* out, std::string* err) {
                return ckpt_rows_f32(cw, r0, n, out, err);
            };
            io.write = [&](int k, int64_t off, const void* data, int64_t bytes) {
                return writer.write_plane(job.index, k, off, data, bytes);
            };
            const int rc = quantise_weight(*job.rule->q, job.rule->params.data(),
                                           (int)job.rule->params.size(), qw, job.weight.enc,
                                           kQuantBandBytes, io, &why);
            if (rc != RAD_OK) {
                RAD_ERR("rad-graft-dflash2: quantising '%s' failed: %s",
                        job.weight.name.c_str(), why.c_str());
                return rc;
            }
        } else if (job.widen_f32) {
            const CkptWeight& cw = *job.ckpt_w;
            std::vector<float> tmp((size_t)(cw.rows * cw.cols));
            RAD_TRY(ckpt_rows_f32(cw, 0, cw.rows, tmp.data(), &why));
            RAD_TRY(writer.write_plane(job.index, 0, 0, tmp.data(),
                                       (int64_t)(tmp.size() * sizeof(float))));
        } else {
            const CkptWeight& cw = *job.ckpt_w;
            for (int k = 0; k < cw.enc.n_planes; ++k) {
                int64_t pr = 0, pc = 0;
                rad_enc_plane_dims(&cw.enc.plane[k], cw.rows, cw.cols, &pr, &pc);
                const int64_t rb = rad_enc_row_bytes(cw.enc.plane[k].dtype, pc);
                const int64_t step = std::max<int64_t>(1, kChunk / std::max<int64_t>(1, rb));
                for (int64_t r = 0; r < pr; r += step) {
                    const int64_t nr = std::min(step, pr - r);
                    buf.resize((size_t)std::max(kChunk, nr * rb));
                    RAD_TRY(ckpt_plane_rows(cw, k, r, nr, buf.data(), &why));
                    RAD_TRY(writer.write_plane(job.index, k, r * rb, buf.data(), nr * rb));
                }
            }
        }
    }
    RAD_TRY(writer.finish());

    /* 8. Mandatory Post-Seal Lint Gate:
     *    - Verify output.weight is byte-unchanged against base.
     *    - Verify plugin declare() succeeds at max_spec=0 (target-only load of MTP-stripped
     *      container), max_spec=7 (causal half-block), and max_spec=probe.draft_depth (15). */
    RadFile result;
    RAD_TRY(result.open(pending.path.c_str()));
    if (result.entry_count() != (int64_t)jobs.size()) {
        RAD_ERR("rad-graft-dflash2: post-seal entry count mismatch");
        return RAD_E_FORMAT;
    }
    if (base_head_e) {
        const RadFileEntry* out_head_e = result.find("output.weight");
        std::string out_head_sha;
        if (!out_head_e || hash_entry(result, *out_head_e, &out_head_sha) != RAD_OK ||
            out_head_sha != base_head_sha) {
            RAD_ERR("rad-graft-dflash2: post-seal output.weight checksum mismatch!");
            return RAD_E_FORMAT;
        }
    }
    ContainerMeta res_cm(result);
    const auto res_sources = rad_container_sources(result);
    auto meta_is_causal = [](const RadModelMeta& m) -> bool {
        const long long nc = rad_meta_geti(&m, "draft.sliding_window_non_causal", -1);
        if (nc >= 0) return nc == 0;
        const long long top = rad_meta_geti(&m, "draft.is_causal", LLONG_MIN);
        if (top != LLONG_MIN) return top != 0;
        return rad_meta_geti(&m, "draft.dflash_config.is_causal", 0) != 0;
    };
    std::vector<int> lint_specs = { 0 };
    if (meta_is_causal(res_cm.meta)) {
        for (int sub : { 3, 7 }) {
            if (sub < probe.draft_depth) lint_specs.push_back(sub);
        }
    }
    lint_specs.push_back(probe.draft_depth);
    const bool has_couple_ops =
        reg.schema("dflash_couple_propose") != nullptr &&
        reg.schema("mtp_couple_verify") != nullptr;
    for (int ms : lint_specs) {
        RadBuildCtx lctx = ctx;
        lctx.max_spec = ms;
        lctx.draft_coupling = (ms > 0 && has_couple_ops) ? 1 : 0;
        Program lprog;
        const int rc = rad_tools_declare(plugins, res_cm.meta, lctx, &lprog, {}, nullptr,
                                         res_sources, false);
        if (rc != RAD_OK) {
            RAD_ERR("rad-graft-dflash2: post-seal lint declare failed at max_spec=%d (%d)",
                    ms, rc);
            return rc;
        }
        if (const size_t dead = dead_ops(lprog)) {
            RAD_ERR("rad-graft-dflash2: post-seal lint at max_spec=%d has %zu dead op(s)", ms, dead);
            for (const auto& m : lprog.misses) RAD_ERR("    %s", m.line().c_str());
            return RAD_E_UNSUPPORTED;
        }
        const RadDraftKind want_dk = (ms > 0) ? RAD_DRAFT_BLOCK : RAD_DRAFT_NONE;
        if (lprog.drafter.kind != want_dk) {
            RAD_ERR("rad-graft-dflash2: post-seal lint at max_spec=%d expected drafter kind %d, "
                    "got %d", ms, (int)want_dk, (int)lprog.drafter.kind);
            return RAD_E_FORMAT;
        }
    }

    if (::link(pending.path.c_str(), a.out_path.c_str()) != 0) {
        RAD_ERR("%s: cannot publish grafted container: %s", a.out_path.c_str(),
                std::strerror(errno));
        return RAD_E_IO;
    }
    std::string lint_summary;
    for (size_t i = 0; i < lint_specs.size(); ++i) {
        if (i) lint_summary += '/';
        lint_summary += std::to_string(lint_specs[i]);
    }
    RAD_INFO("rad-graft-dflash2: verified (max_spec=%s, output.weight intact) and wrote %s",
             lint_summary.c_str(), a.out_path.c_str());
    return RAD_OK;
}

}  /* namespace */
}  /* namespace rad */

int main(int argc, char** argv) {
    using namespace rad;
    GraftArgs a;
    a.home = rad_home();
    a.hierarchy = rad_hierarchy_from_env();

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            usage();
            return 0;
        } else if (arg == "--draft") {
            a.draft_dir = rad_flag_value("rad-graft-dflash2", argc, argv, &i, "--draft");
        } else if (arg == "-o" || arg == "--output") {
            a.out_path = rad_flag_value("rad-graft-dflash2", argc, argv, &i, arg.c_str());
        } else if (arg == "--recipe") {
            a.recipe_path = rad_flag_value("rad-graft-dflash2", argc, argv, &i, "--recipe");
        } else if (arg == "--bf16-head") {
            a.bf16_head_dir = rad_flag_value("rad-graft-dflash2", argc, argv, &i, "--bf16-head");
        } else if (arg == "--tap-mode") {
            a.tap_mode = rad_flag_value("rad-graft-dflash2", argc, argv, &i, "--tap-mode");
            if (a.tap_mode.empty()) {
                RAD_ERR("rad-graft-dflash2: --tap-mode must not be empty");
                return 2;
            }
        } else if (arg == "--head") {
            const std::string v = rad_flag_value("rad-graft-dflash2", argc, argv, &i, "--head");
            if (v == "auto") a.head_mode = HeadMode::Auto;
            else if (v == "u2") a.head_mode = HeadMode::U2;
            else if (v == "shared") a.head_mode = HeadMode::Shared;
            else {
                RAD_ERR("rad-graft-dflash2: unknown --head '%s' (expected auto|u2|shared)",
                        v.c_str());
                return 2;
            }
        } else if (arg == "--strip-mtp") {
            a.strip_mtp = true;
        } else if (arg == "--plan-only") {
            a.plan_only = true;
        } else if (arg == "--home") {
            a.home = rad_flag_value("rad-graft-dflash2", argc, argv, &i, "--home");
        } else if (arg == "--kernels") {
            a.hierarchy = rad_split_list(
                rad_flag_value("rad-graft-dflash2", argc, argv, &i, "--kernels"));
        } else if (!arg.empty() && arg[0] != '-' && a.base_path.empty()) {
            a.base_path = arg;
        } else {
            RAD_ERR("rad-graft-dflash2: unknown argument '%s'", arg.c_str());
            usage();
            return 2;
        }
    }

    if (a.base_path.empty() || a.draft_dir.empty() || (!a.plan_only && a.out_path.empty())) {
        usage();
        return 2;
    }

    const int rc = run_graft(a);
    return rc == RAD_OK ? 0 : 1;
}
