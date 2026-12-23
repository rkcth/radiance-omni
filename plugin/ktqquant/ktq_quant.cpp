// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright 2026 Deadcode and the radiance contributors
// SPDX-FileCopyrightText: Copyright 2026 Hero422
// SPDX-FileCopyrightText: Copyright 2026 keptn42
// Derived from StillDeadcode/radiance quant/ and Hero422/rad-exl3-mix, modified for KTQ.
/* ktq_quant.cpp -- the `ktqi` quantiser: IMPORTS KTQ trellises (any rate m / 16 in 1/8 steps,
 * codebook mad) from one exllamav3-layout level directory (src=DIR) into the ktqi encoding
 * (ktqimport/include/ktqi_encoding.h) for the qwen35_ktq architecture of this tree. Nothing is
 * quantised here: the trellis is the level's (the KTQ quantizer writes it).
 *
 * A name that is not one of the mapped weights is DECLINED (RAD_E_UNSUPPORTED) and the next recipe
 * rule decides it.
 *
 * WHICH NAMES (the qwen35_ktq architecture of this tree):
 *   blk.<L>.attn_qg.weight    ->  self_attn.q_proj            (query AND gate, one tensor)
 *   blk.<L>.attn_k.weight     ->  self_attn.k_proj
 *   blk.<L>.attn_v.weight     ->  self_attn.v_proj
 *   blk.<L>.attn_output.weight->  self_attn.o_proj
 *   blk.<L>.ffn_gate.weight   ->  mlp.gate_proj
 *   blk.<L>.ffn_up.weight     ->  mlp.up_proj
 *   blk.<L>.ffn_down.weight   ->  mlp.down_proj
 *   blk.<L>.ffn_gate_up_exps.<E>.weight
 *                              ->  mlp.experts.<E>.gate_proj | mlp.experts.<E>.up_proj (one expert,
 *                                   stacked like the dense twin, gate rows first; the qwen4exp
 *                                   architecture's routed experts, the rule of design 3.1 -- whose
 *                                   one-rate-for-all-experts half holds only under rate=, see resolve_i)
 *   blk.<L>.ssm_qkv.weight    ->  linear_attn.in_proj_qkv
 *   blk.<L>.ssm_z.weight      ->  linear_attn.in_proj_z
 *   blk.<L>.ssm_out.weight    ->  linear_attn.out_proj
 *   blk.<L>.ssm_ab.weight     ->  linear_attn.in_proj_ab      (a | b | padding to 128 rows, as one
 *                                                              trellis: the quantizer's fused key;
 *                                                              qwen35_ktq maps it)
 *   output.weight             ->  lm_head                     (top-level; the embed fallback is
 *                                                              plain)
 *   token_embd.weight         ->  model.language_model.embed_tokens   (ktqi only: a trellis token
 *                                 table, served by ktqi's embed_ktqi from the stored record)
 *   gemma4_ktq (Gemma 4 dense) shares the checkpoint's layer prefix and the ffn / k / v names; it
 *   adds
 *   blk.<L>.attn_q.weight     ->  self_attn.q_proj            (q alone: Gemma 4 has no output gate)
 *   blk.<L>.attn_o.weight     ->  self_attn.o_proj
 *   blk.<L>.ple_gate.weight   ->  per_layer_input_gate        (Gemma 4 E-series PLE gate)
 *   blk.<L>.ple_proj.weight   ->  per_layer_projection        (Gemma 4 E-series PLE projection)
 *   ple_model_proj.weight     ->  model.language_model.per_layer_model_projection
 *   blk.<L>.ffn_gate_up.weight stacks mlp.gate_proj | mlp.up_proj as for Qwen's MLP. A Gemma 4
 *   global layer (k == v) has no v_proj, hence no blk.<L>.attn_v.weight. Gemma 4 26B-A4B places
 *   routed experts directly under the layer at model.language_model.layers.<L>.experts.<E>
 *   (no mlp.). exllamav3 keeps each model's names, so prefix_for selects the form from the level
 *   index.
 *   blk.<L>.ssm_in.weight is REFUSED by name: 10416 rows at this model is not in 128s, so the
 *   architecture serves ssm_qkv ktq beside plain a/b (the GDN ops' optional gate/beta operands).
 *   blk.<L>.ffn_down_exps.<E>.weight
 *                            ->  mlp.experts.<E>.down_proj   (one expert, K at the expert's width; the
 *                                 qwen4exp architecture's declared MoE containers, the row rule of design
 *                                 3.1: per expert ktqi planes, imported whole like the dense twin)
 *   Ling-3.0 / LingSante (bailing_ktq, under model.layers.<L> and model.word_embeddings):
 *   blk.<L>.attn_qkvfg.weight->  attention.qkvfg_proj (or qkv_proj|f_proj|g_proj with equal suh)
 *   blk.<L>.attn_qkv.weight   ->  attention.qkv_proj          (fused KDA q|k|v)
 *   blk.<L>.attn_fg.weight    ->  attention.f_proj | attention.g_proj (stacked KDA f|g)
 *   blk.<L>.attn_q.weight     ->  attention.q_proj
 *   blk.<L>.attn_k.weight     ->  attention.k_proj
 *   blk.<L>.attn_v.weight     ->  attention.v_proj
 *   blk.<L>.attn_q_a.weight   ->  attention.q_a_proj
 *   blk.<L>.attn_q_b.weight   ->  attention.q_b_proj
 *   blk.<L>.attn_forget.weight->  attention.f_proj
 *   blk.<L>.attn_gate.weight  ->  attention.g_proj            (KDA 4096-row gate; MLA 32-row g_proj stays bf16)
 *   blk.<L>.attn_output.weight->  attention.o_proj | attention.dense
 *   blk.<L>.ffn_gate_up_shexp.weight -> mlp.shared_experts.{gate,up}_proj (or mlp.shared_expert.{gate,up}_proj)
 *   blk.<L>.ffn_down_shexp.weight    -> shared_experts.down_proj | mlp.shared_experts.down_proj | mlp.shared_expert.down_proj
 *   mtp.eh_proj.weight        ->  model.layers.<n_layers>.eh_proj
 *   Nemotron-H (nemotronh_ktq, under language_model.backbone.layers.<L>.mixer):
 *   blk.<L>.ssm_in_z.weight   ->  in_proj_z   (or in_proj[0..Wa))
 *   blk.<L>.ssm_in_xbc.weight ->  in_proj_xbc (or in_proj[Wa..Wa+xbc))
 *   blk.<L>.ssm_dt.weight     ->  in_proj_dt  (or in_proj[Wa+xbc..Wa+xbc+dt))
 *   blk.<L>.ssm_out.weight    ->  out_proj
 *   blk.<L>.attn_{q,k,v,output}.weight -> {q,k,v,o}_proj
 *   blk.<L>.ffn_latent_{in,out}.weight -> fc{1,2}_latent_proj
 *   blk.<L>.ffn_{up,down}_shexp.weight -> shared_experts.{up,down}_proj
 *   blk.<L>.ffn_up_exps.<E>.weight     -> mixer.experts.<E>.up_proj   (ungated: 4 planes, no suh.1)
 *   blk.<L>.ffn_down_exps.<E>.weight   -> mixer.experts.<E>.down_proj
 *   token_embd.weight                  -> language_model.backbone.embeddings
 *   output.weight                      -> language_model.lm_head
 *   Ricursive (ricursive_ktq, under model.layers.<L>) and Muse Glimmer (museglimmer_ktq, under
 *   model.language_model.layers.<L>):
 *   blk.<L>.attn_{q,k,v,output}.weight -> self_attn.{q,k,v,o}_proj
 *   blk.<L>.attn_gate.weight           -> self_attn.g_proj | self_attn.gate_proj (attn_g alias)
 *   blk.<L>.ffn_gate_up.weight         -> mlp.gate_proj | mlp.up_proj
 *   blk.<L>.ffn_down.weight            -> mlp.down_proj
 *   output.weight                      -> lm_head
 * The MTP layer is imported at both arms that read it: the dense mtp.mlp_gate_up /
 * mtp.mlp_down names under the head's scope, and an expert twin at layer = n_layers (blk.<n>.
 * ffn_gate_up_exps.<E> / ffn_down_exps.<E>, the head's own routed experts, once
 * mtp.layers.0.mlp.experts.<E> or model.layers.<n>.mlp.experts.<E>) -- the routed build's
 * serial drafter. A layer past the head stays E_NOTFOUND.
 * The visual tower is skipped: model.visual.* has no mapped recipe weight, nothing asks for it.
 * A routed expert is never rows=r16: the R16 row order is the output head's.
 */
#include "rad_quant.h"
#include "rad_abi_layout.h"
#include "ktq_decode.h"
#include "ktq_hpack.h"
#include "ktq_src.h"
#include "ktqi_encoding.h"

#include <cctype>
#include <cerrno>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <new>
#include <string>
#include <vector>

namespace {

void say(const char* weight, const std::string& why) {
    std::fprintf(stderr, "radiance: ktq: '%s': %s\n", weight ? weight : "?", why.c_str());
}

/* A parsed weight name. The MoE forms (blk.<L>.ffn_gate_up_exps.<E>.weight and
 * blk.<L>.ffn_down_exps.<E>.weight) stay kMoE: one expert's projections, imported by front_i,
 * never rows=r16. */
struct Name {
    enum Kind { kMoE, kDense, kMtp, kHead, kEmbed, kTop } kind = kMoE;
    int layer = -1;
    long long expert = -1;
    bool stacked = false;
    bool fused = false;    /* ssm_in: recognised, refused by name in front_i() */
    bool slice = false;    /* reading a row slice of a fused source tensor (e.g. in_proj) */
    bool qkvfg_split = false; /* 3-way KDA concat: qkv_proj (3u) + f_proj (u) + g_proj (u) */
    int slice_kind = 0;    /* 0 none, 1 ssm_in_z, 2 ssm_in_xbc, 3 ssm_dt, 4 attn_qkvfg */
    int64_t row_lo = 0;
    int64_t expect_rows = 0;
    const char* part[2] = { nullptr, nullptr };   /* dense: the checkpoint projection(s) */
    const char* alt[4] = { nullptr, nullptr, nullptr, nullptr };   /* alternate part[0] names */
};

struct DenseRule {
    const char* name;
    const char* part[2];
    bool stacked;
    const char* alt[3];
    int slice_kind;
};

const DenseRule kDense[] = {
    { "attn_qg", { "self_attn.q_proj", nullptr }, false, { nullptr, nullptr, nullptr }, 0 },
    { "attn_qkvfg", { "attention.qkvfg_proj", nullptr }, false,
      { "attention.qkv_proj", "attention.f_proj", "attention.g_proj" }, 4 },                           /* ling 3-way fused kda */
    { "attn_qkv", { "attention.qkv_proj", nullptr }, false, { nullptr, nullptr, nullptr }, 0 },          /* ling fused kda qkv */
    { "attn_fg", { "attention.f_proj", "attention.g_proj" }, true, { nullptr, nullptr, nullptr }, 0 },   /* ling 2-way fused kda */
    { "attn_q", { "self_attn.q_proj", nullptr }, false, { "attention.q_proj", "q_proj", nullptr }, 0 },   /* gemma4, ling, nemotronh */
    { "attn_o", { "self_attn.o_proj", nullptr }, false, { "o_proj", nullptr, nullptr }, 0 },              /* gemma4 / nemotronh o_proj */
    { "attn_k", { "self_attn.k_proj", nullptr }, false, { "attention.k_proj", "k_proj", nullptr }, 0 },
    { "attn_v", { "self_attn.v_proj", nullptr }, false, { "attention.v_proj", "v_proj", nullptr }, 0 },
    { "attn_out", { "self_attn.o_proj", nullptr }, false, { "o_proj", nullptr, nullptr }, 0 },
    { "attn_output", { "self_attn.o_proj", nullptr }, false, { "attention.o_proj", "attention.dense", "o_proj" }, 0 },
    { "attn_q_a", { "attention.q_a_proj", nullptr }, false, { nullptr, nullptr, nullptr }, 0 },          /* ling mla (q_lora > 0) */
    { "attn_q_b", { "attention.q_b_proj", nullptr }, false, { nullptr, nullptr, nullptr }, 0 },
    { "attn_forget", { "attention.f_proj", nullptr }, false, { nullptr, nullptr, nullptr }, 0 },         /* ling kda */
    { "attn_gate", { "self_attn.g_proj", nullptr }, false,
      { "self_attn.gate_proj", "attention.g_proj", "g_proj" }, 0 },                                      /* ricursive, museglimmer, ling kda */
    { "attn_g", { "self_attn.g_proj", nullptr }, false, { "g_proj", nullptr, nullptr }, 0 },               /* ricursive alias */
    { "ffn_gate_up", { "mlp.gate_proj", "mlp.up_proj" }, true, { nullptr, nullptr, nullptr }, 0 },
    { "ffn_gate", { "mlp.gate_proj", nullptr }, false, { nullptr, nullptr, nullptr }, 0 },               /* qwen35_ktq's name */
    { "ffn_up", { "mlp.up_proj", nullptr }, false, { nullptr, nullptr, nullptr }, 0 },
    { "ffn_down", { "mlp.down_proj", nullptr }, false, { nullptr, nullptr, nullptr }, 0 },
    { "ffn_latent_in", { "fc1_latent_proj", nullptr }, false, { nullptr, nullptr, nullptr }, 0 },        /* nemotronh latent moe */
    { "ffn_latent_out", { "fc2_latent_proj", nullptr }, false, { nullptr, nullptr, nullptr }, 0 },
    { "ffn_gate_up_shexp", { "mlp.shared_experts.gate_proj", "mlp.shared_experts.up_proj" }, true,
      { "mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj", nullptr }, 0 },
    { "ffn_up_shexp", { "shared_experts.up_proj", nullptr }, false, { nullptr, nullptr, nullptr }, 0 },
    { "ffn_down_shexp", { "shared_experts.down_proj", nullptr }, false,
      { "mlp.shared_experts.down_proj", "mlp.shared_expert.down_proj", nullptr }, 0 },
    { "ssm_qkv", { "linear_attn.in_proj_qkv", nullptr }, false, { nullptr, nullptr, nullptr }, 0 },
    { "ssm_inz", { "linear_attn.in_proj_qkv", nullptr }, false, { nullptr, nullptr, nullptr }, 0 },      /* legacy: qkv only */
    { "ssm_z", { "linear_attn.in_proj_z", nullptr }, false, { nullptr, nullptr, nullptr }, 0 },
    { "ssm_out", { "linear_attn.out_proj", nullptr }, false, { "out_proj", nullptr, nullptr }, 0 },
    { "ssm_ab", { "linear_attn.in_proj_ab", nullptr }, false, { nullptr, nullptr, nullptr }, 0 },        /* a | b | padding, one trellis */
    { "ssm_in_z", { "in_proj_z", nullptr }, false, { nullptr, nullptr, nullptr }, 1 },                   /* nemotronh mamba-2 */
    { "ssm_in_xbc", { "in_proj_xbc", nullptr }, false, { nullptr, nullptr, nullptr }, 2 },
    { "ssm_dt", { "in_proj_dt", nullptr }, false, { nullptr, nullptr, nullptr }, 3 },
    { "ple_gate", { "per_layer_input_gate", nullptr }, false, { nullptr, nullptr, nullptr }, 0 },       /* gemma4 E-series PLE */
    { "ple_proj", { "per_layer_projection", nullptr }, false, { nullptr, nullptr, nullptr }, 0 },
};

const DenseRule kMtpRules[] = {
    { "mlp_gate_up", { "mlp.gate_proj", "mlp.up_proj" }, true, { nullptr, nullptr, nullptr }, 0 },
    { "mlp_gate", { "mlp.gate_proj", nullptr }, false, { nullptr, nullptr, nullptr }, 0 },
    { "mlp_up", { "mlp.up_proj", nullptr }, false, { nullptr, nullptr, nullptr }, 0 },
    { "mlp_down", { "mlp.down_proj", nullptr }, false, { nullptr, nullptr, nullptr }, 0 },
    { "fc", { "fc", nullptr }, false, { nullptr, nullptr, nullptr }, 0 },
    { "eh_proj", { "eh_proj", nullptr }, false, { nullptr, nullptr, nullptr }, 0 },
};

void take(Name* out, Name::Kind kind, const DenseRule& r) {
    out->kind = kind;
    out->stacked = r.stacked;
    out->slice_kind = r.slice_kind;
    out->part[0] = r.part[0];
    out->part[1] = r.part[1];
    out->alt[0] = r.alt[0];
    out->alt[1] = r.alt[1];
    out->alt[2] = r.alt[2];
    out->alt[3] = nullptr;
}

bool parse_name(const char* s, Name* out) {
    int at = -1;
    if (!s || !out) return false;
    *out = Name{};
    if (std::strcmp(s, "output.weight") == 0) {
        out->kind = Name::kHead;
        out->part[0] = "lm_head";
        out->alt[0] = "language_model.lm_head";
        return true;
    }
    if (std::strcmp(s, "token_embd.weight") == 0) {
        out->kind = Name::kEmbed;
        out->part[0] = "model.language_model.embed_tokens";
        out->alt[0] = "model.word_embeddings";
        out->alt[1] = "language_model.backbone.embeddings";
        out->alt[2] = "backbone.embeddings";
        out->alt[3] = "model.embed_tokens";
        return true;
    }
    if (std::strcmp(s, "ple_token_embd.weight") == 0) {
        out->kind = Name::kEmbed;
        out->part[0] = "model.language_model.embed_tokens_per_layer";
        return true;
    }
    if (std::strcmp(s, "ple_model_proj.weight") == 0) {
        out->kind = Name::kTop;
        out->part[0] = "model.language_model.per_layer_model_projection";
        out->alt[0] = "model.per_layer_model_projection";
        return true;
    }
    if (std::sscanf(s, "blk.%d.ffn_gate_up_exps.%lld.weight%n", &out->layer, &out->expert,
                    &at) == 2 &&
        at > 0 && s[at] == 0) {
        out->kind = Name::kMoE;
        out->stacked = true;    /* the routed experts, gate rows first (design notes 3.1) */
        out->part[0] = "gate_proj";
        out->part[1] = "up_proj";
        return out->layer >= 0 && out->expert >= 0;
    }
    if (at = -1, std::sscanf(s, "blk.%d.ffn_up_exps.%lld.weight%n", &out->layer, &out->expert,
                             &at) == 2 &&
        at > 0 && s[at] == 0) {
        out->kind = Name::kMoE;
        out->stacked = false;   /* ungated routed experts (Nemotron-H, NemoChonk): single up_proj */
        out->part[0] = "up_proj";
        out->part[1] = nullptr;
        return out->layer >= 0 && out->expert >= 0;
    }
    if (at = -1, std::sscanf(s, "mtp.blk.%d.ffn_up_exps.%lld.weight%n", &out->layer, &out->expert,
                             &at) == 2 &&
        at > 0 && s[at] == 0) {
        out->kind = Name::kMoE;
        out->stacked = false;   /* MTP ungated routed experts (NemoChonk): mtp.blk.72.ffn_up_exps.E */
        out->part[0] = "up_proj";
        out->part[1] = nullptr;
        return out->layer >= 0 && out->expert >= 0;
    }
    if (at = -1, std::sscanf(s, "blk.%d.ffn_down_exps.%lld.weight%n", &out->layer, &out->expert,
                             &at) == 2 &&
        at > 0 && s[at] == 0) {
        out->kind = Name::kMoE;
        out->part[0] = "down_proj";
        return out->layer >= 0 && out->expert >= 0;
    }
    if (at = -1, std::sscanf(s, "mtp.blk.%d.ffn_down_exps.%lld.weight%n", &out->layer, &out->expert,
                             &at) == 2 &&
        at > 0 && s[at] == 0) {
        out->kind = Name::kMoE;
        out->part[0] = "down_proj";
        return out->layer >= 0 && out->expert >= 0;
    }
    char part[4104];
    if (at = -1, std::sscanf(s, "blk.%d.ssm_in.weight%n", &out->layer, &at) == 1 && at > 0 &&
        s[at] == 0)
        return (out->kind = Name::kDense, out->fused = true, out->layer >= 0);
    if (at = -1, std::sscanf(s, "blk.%d.%4095[^.\n\t]%n", &out->layer, part, &at) == 2 && at > 0 &&
        std::strcmp(s + at, ".weight") == 0)
        for (const auto& r : kDense) {
            if (std::strcmp(part, r.name)) continue;
            take(out, Name::kDense, r);
            return out->layer >= 0;
        }
    if (at = -1, std::sscanf(s, "mtp.%4095[^.\n\t]%n", part, &at) == 1 && at > 0 &&
        std::strcmp(s + at, ".weight") == 0)
        for (const auto& r : kMtpRules) {
            if (std::strcmp(part, r.name)) continue;
            take(out, Name::kMtp, r);   /* the head's dense feed-forward, under the mtp.layers.0 scope */
            return true;
        }
    return false;
}

/* The prefix a dense/mtp weight's projections live under, and its source layer bound. */
int prefix_for(const char* weight, Name* nm, ktq::Source* s, char* prefix, size_t n) {
    int err = 0;
    auto has_trellis = [&](const std::string& base) -> bool {
        ktq::Tensor t;
        std::string why;
        const int f = s->find(base + ".trellis", &t, &why);
        if (f < 0) { say(weight, why); err = RAD_E_IO; return false; }
        return f == 1;
    };
    if (nm->kind == Name::kHead || nm->kind == Name::kEmbed || nm->kind == Name::kTop) {
        prefix[0] = 0;   /* top-level tensors: full head / embed / ple_model_proj name */
        if (!has_trellis(nm->part[0]) && !err) {
            for (const char* al : nm->alt) {
                if (!al) continue;
                if (has_trellis(al)) { nm->part[0] = al; break; }
                if (err) break;
            }
        }
        return err ? err : RAD_OK;
    }
    if (nm->kind == Name::kMtp) {
        if (std::strncmp(nm->part[0], "mlp.", 4) == 0)
            std::snprintf(prefix, n, "mtp.layers.0");
        else if (std::strcmp(nm->part[0], "eh_proj") == 0)
            std::snprintf(prefix, n, "model.layers.%lld", (long long)s->n_layers());
        else
            std::snprintf(prefix, n, "mtp");
        return RAD_OK;
    }
    if (nm->kind == Name::kMoE) {   /* one expert's projections, at the checkpoint's MoE path (design 3.1) */
        char p0[192], p1[192], g4[192] = {}, nh[192] = {}, nh2[192] = {};
        if (nm->layer < s->n_layers()) {
            std::snprintf(p0, sizeof p0, "model.language_model.layers.%d.mlp.experts.%lld",
                          nm->layer, nm->expert);
            std::snprintf(g4, sizeof g4, "model.language_model.layers.%d.experts.%lld",
                          nm->layer, nm->expert);
            std::snprintf(nh, sizeof nh, "language_model.backbone.layers.%d.mixer.experts.%lld",
                          nm->layer, nm->expert);
            std::snprintf(nh2, sizeof nh2, "backbone.layers.%d.mixer.experts.%lld",
                          nm->layer, nm->expert);
        }
        else if (nm->layer == s->n_layers()) {
            /* The MTP twin: the head's own routed experts ride the ordinary layer-parallel naming
             * at the source's layer count. The selection key stays the name, so a
             * container without an mtp.* block in it simply never carries the row. */
            std::snprintf(p0, sizeof p0, "mtp.layers.0.mlp.experts.%lld", nm->expert);
        }
        else {
            say(weight, "layer " + std::to_string(nm->layer) + " is past the source's " +
                        std::to_string(s->n_layers()) + " layers and its MTP head (layer " +
                        std::to_string(s->n_layers()) + ")");
            return RAD_E_NOTFOUND;
        }
        std::snprintf(p1, sizeof p1, "model.layers.%d.mlp.experts.%lld", nm->layer, nm->expert);
        const char* prefs[5] = {
            p0, p1, g4[0] ? g4 : nullptr, nh[0] ? nh : nullptr, nh2[0] ? nh2 : nullptr
        };
        for (const char* pr : prefs) {
            if (!pr) continue;
            if (has_trellis(std::string(pr) + "." + nm->part[0])) {
                std::snprintf(prefix, n, "%s", pr);
                return RAD_OK;
            }
            if (err) return err;
        }
        std::snprintf(prefix, n, "%s", p0);
        return RAD_OK;
    }
    char p0[192], p1[192], p2[192] = {}, p3[192] = {}, p4[192] = {};
    if (nm->layer < s->n_layers()) {
        std::snprintf(p0, sizeof p0, "model.language_model.layers.%d", nm->layer);
        std::snprintf(p2, sizeof p2, "language_model.layers.%d", nm->layer);
        std::snprintf(p3, sizeof p3, "language_model.backbone.layers.%d.mixer", nm->layer);
        std::snprintf(p4, sizeof p4, "backbone.layers.%d.mixer", nm->layer);
    }
    else if (nm->layer == s->n_layers())
        /* The MTP virtual layer: the head's attention and feed-forward names ride the ordinary
         * naming at the source's layer count. */
        std::snprintf(p0, sizeof p0, "mtp.layers.0");
    else {
        say(weight, "layer " + std::to_string(nm->layer) + " is past the source's " +
                    std::to_string(s->n_layers()) + " layers and its MTP head (layer " +
                    std::to_string(s->n_layers()) + ")");
        return RAD_E_NOTFOUND;
    }
    std::snprintf(p1, sizeof p1, "model.layers.%d", nm->layer);
    const char* prefs[5] = {
        p0, p1, p2[0] ? p2 : nullptr, p3[0] ? p3 : nullptr, p4[0] ? p4 : nullptr
    };
    const bool check_alts = !nm->stacked && nm->slice_kind != 4;
    const char* parts[4] = {
        nm->part[0],
        check_alts ? nm->alt[0] : nullptr,
        check_alts ? nm->alt[1] : nullptr,
        check_alts ? nm->alt[2] : nullptr,
    };
    for (const char* pr : prefs) {
        if (!pr) continue;
        for (const char* pt : parts) {
            if (!pt) continue;
            if (has_trellis(std::string(pr) + "." + pt)) {
                std::snprintf(prefix, n, "%s", pr);
                nm->part[0] = pt;
                return RAD_OK;
            }
            if (err) return err;
        }
    }
    if (nm->slice_kind == 4 && nm->alt[0]) {
        for (const char* pr : prefs) {
            if (!pr) continue;
            if (has_trellis(std::string(pr) + "." + nm->alt[0])) {
                std::snprintf(prefix, n, "%s", pr);
                nm->qkvfg_split = true;
                return RAD_OK;
            }
            if (err) return err;
        }
    }
    if (nm->stacked && nm->alt[0] && nm->alt[1]) {
        for (const char* pr : prefs) {
            if (!pr) continue;
            if (has_trellis(std::string(pr) + "." + nm->alt[0])) {
                std::snprintf(prefix, n, "%s", pr);
                nm->part[0] = nm->alt[0];
                nm->part[1] = nm->alt[1];
                return RAD_OK;
            }
            if (err) return err;
        }
    }
    if (nm->slice_kind >= 1 && nm->slice_kind <= 3) {
        for (const char* pr : prefs) {
            if (!pr) continue;
            if (has_trellis(std::string(pr) + ".in_proj")) {
                std::snprintf(prefix, n, "%s", pr);
                nm->part[0] = "in_proj";
                nm->slice = true;
                if (nm->slice_kind == 1) {
                    nm->row_lo = 0;
                    nm->expect_rows = s->has_mamba_dims() ? s->mamba_wa() : 0;
                } else if (nm->slice_kind == 2) {
                    nm->row_lo = s->mamba_wa();
                    nm->expect_rows = s->has_mamba_dims() ? s->mamba_xbc() : 0;
                } else if (nm->slice_kind == 3) {
                    nm->row_lo = s->mamba_wa() + s->mamba_xbc();
                    nm->expect_rows = s->has_mamba_dims() ? s->mamba_dt() : 0;
                }
                return RAD_OK;
            }
            if (err) return err;
        }
    }
    std::snprintf(prefix, n, "%s", p0);
    return RAD_OK;
}

int64_t row_block(const RadParam*, int, const RadQuantWeight*) { return 0; }

/* Byte width of safetensors dtypes consumed by fetch(). */
uint64_t dtype_elem_bytes(const char* dtype) {
    if (!std::strcmp(dtype, "F16") || !std::strcmp(dtype, "BF16") || !std::strcmp(dtype, "I16") ||
        !std::strcmp(dtype, "U16"))
        return 2;
    if (!std::strcmp(dtype, "F32") || !std::strcmp(dtype, "I32") || !std::strcmp(dtype, "U32"))
        return 4;
    if (!std::strcmp(dtype, "I8") || !std::strcmp(dtype, "U8"))
        return 1;
    return 0;
}

/* One tensor, checked for dtype, shape, and exact byte length, read into dst. */
int fetch(ktq::Source* s, const std::string& name, const char* dtype,
          const std::vector<int64_t>& shape, void* dst, std::string* why) {
    ktq::Tensor t;
    const int f = s->find(name, &t, why);
    if (f < 0) return RAD_E_IO;
    if (f == 0) { *why = name + " is not in the source"; return RAD_E_NOTFOUND; }
    if (t.dtype != dtype || t.shape != shape) {
        std::string want, got;
        for (int64_t d : shape) want += (want.empty() ? "" : ", ") + std::to_string(d);
        for (int64_t d : t.shape) got += (got.empty() ? "" : ", ") + std::to_string(d);
        *why = name + " is " + t.dtype + " [" + got + "]; the weight needs " + dtype + " [" +
               want + "]";
        return RAD_E_SHAPE;
    }
    uint64_t need = dtype_elem_bytes(dtype);
    if (need == 0) { *why = name + ": unsupported dtype " + std::string(dtype); return RAD_E_DTYPE; }
    for (int64_t d : shape) {
        if (d < 0 || (d > 0 && need > UINT64_MAX / (uint64_t)d)) {
            *why = name + ": shape overflows byte length";
            return RAD_E_SHAPE;
        }
        need *= (uint64_t)d;
    }
    if (t.bytes() != need) {
        *why = name + ": safetensors byte length " + std::to_string(t.bytes()) +
               " does not match shape (" + std::to_string(need) + " bytes)";
        return RAD_E_FORMAT;
    }
    return s->read(t, dst, why) ? RAD_OK : RAD_E_IO;
}

/* ============================================================ ktqi: KTQ's weights (m / 16)
 *
 *   blk.*.ffn_down.weight    ktqi src=$LEVEL_DIR codebook=mad
 *
 * IMPORTS a trellis written by the KTQ quantizer (rad-exl3-mix quantize/ourq.py: exllamav3's
 * layout, one level a directory, fractional K included) or by exllamav3 into the ktqi encoding
 * (include/ktqi_encoding.h). Nothing is quantised. The rate comes from the trellis' last
 * dimension, 16 K = m (even, 2..128; a stacked weight's parts must agree; rate= checks it when
 * given).
 *
 * The codebook cannot be read off the trellis -- levels of any codebook leave the same trellis --
 * so codebook= is required (mad: the one codebook) and checked against the level's stamp.json
 * when the directory has one (ourq's settings):
 *   mad  = mad (rxq / ourq --codebook mad); the a / b the stamp records (args.mad or
 *          args.mad_a / mad_b) must be ktqi's;
 *   hash = mad (the stage-3 levels: ourq / rxq --codebook hash, the default A and B with no
 *          output map); ourq's args.hash tag, when there, must say so;
 *   any other value has no ktqi codebook here and is refused.
 * A level's `<name>.mul1` file (the exllamav3 layout's marker, written by the exporter) is not
 * read: codebook= and the stamp are authoritative.
 *
 * The weight names are those listed above, plus token_embd.weight (the source's
 * model.language_model.embed_tokens trellis, e.g. ourq's head path run on the token table with an
 * identity input Hessian and its keys renamed): served by ktqi's embed_ktqi, which decodes the
 * token's 128-row block from the stored record (no load-time expansion). */

struct OptsI {
    std::string src;
    int m = -1;            /* rate=: m / 16, or -1 (the source's) */
    int cb = -1;           /* codebook=, required */
    int r16 = 0;           /* rows=r16: rows stored in R16 order (the head; ktqi_encoding.h, /r16) */
    int strict_stamp = 0;  /* strict_stamp=1: refuse levels without stamp.json (off by default) */
};

const char kNameI[] = "ktqi";
/* Legacy EXL3 recipe keyword alias (removed in r0.9.0, issue #71). */
const char kLegacyNameI[] = "exl3i";
const RadQuantOption kOptionsI[] = {
    {"src", RAD_P_STR, nullptr,
     "the level directory the planes are imported from: ourq.py's output (or any exllamav3 "
     "layout): config.json, model.safetensors.index.json and safetensors shards"},
    {"codebook", RAD_P_STR, nullptr,
     "mad (required: the trellis does not say which; checked against src/stamp.json when "
     "present)"},
    {"rate", RAD_P_STR, nullptr,
     "K as text (2.25, 0.5, 4): every imported trellis must be at this rate"},
    {"rows", RAD_P_STR, nullptr,
     "natural (default) | r16: the rows were quantized in R16 order (ourq --head-perm R16.npy, "
     "the head; checked against src/stamp.json and the permutation file when readable) and "
     "stay so; the kernel un-permutes its output"},
    {"strict_stamp", RAD_P_STR, nullptr,
     "0 (default) | 1: refuse a source directory that has no stamp.json"},
};

bool read_opts_i(const RadParam* o, int n, OptsI* out, std::string* why) {
    if (n > 0 && !o) { *why = "null option array"; return false; }
    for (int i = 0; i < n; ++i) {
        const char* k = o[i].key;
        if (!k) { *why = "null option key"; return false; }
        const bool str = o[i].kind == RAD_P_STR && o[i].sval;
        if (!std::strcmp(k, "src") && str) out->src = o[i].sval;
        else if (!std::strcmp(k, "codebook") && str) {
            out->cb = ktqi_codebook_from_name(o[i].sval);
            if (out->cb < 0) {
                *why = std::string("codebook=") + o[i].sval + " is not mad (the one codebook)";
                return false;
            }
        } else if (!std::strcmp(k, "rate") && str) {
            out->m = ktqi_rate_parse(o[i].sval);
            if (out->m < 0) {
                *why = std::string("rate=") + o[i].sval +
                       " is not a rate (1/8 steps, 0.125 .. 8)";
                return false;
            }
        } else if (!std::strcmp(k, "rows") && str) {
            if (!std::strcmp(o[i].sval, "r16")) out->r16 = 1;
            else if (!std::strcmp(o[i].sval, "natural")) out->r16 = 0;
            else {
                *why = std::string("rows=") + o[i].sval + " is not natural or r16";
                return false;
            }
        } else if (!std::strcmp(k, "strict_stamp") && str) {
            if (!std::strcmp(o[i].sval, "1")) out->strict_stamp = 1;
            else if (!std::strcmp(o[i].sval, "0")) out->strict_stamp = 0;
            else {
                *why = std::string("strict_stamp=") + o[i].sval + " is not 0 or 1";
                return false;
            }
        } else {
            *why = std::string("option '") + k +
                   "' is not one this quantiser takes (src, codebook, rate, rows, strict_stamp)";
            return false;
        }
    }
    if (out->src.empty()) { *why = "src=DIR (the level) is required"; return false; }
    if (out->cb < 0) {
        *why = "codebook= is required (mad: the trellis does not say)";
        return false;
    }
    return true;
}

/* The last run's args of the level's stamp.json (ourq.py: a list of runs), read through Source's
 * stat-validated cache. 1 with `hold` keeping the parsed JSON alive and *args that object; 0 when
 * the directory has no stamp; -1 with `why` when the file is not a stamp list. */
int read_stamp(ktq::Source* s, std::shared_ptr<const ktq::Json>* hold, const ktq::Json** args,
               std::string* why) {
    std::string err;
    const int st = s->read_stamp_cached(hold, &err);
    if (st <= 0) {
        if (st < 0) *why = err;
        return st;
    }
    const ktq::Json* j = hold->get();
    if (!j || j->kind != ktq::Json::Arr || j->arr.empty()) {
        *why = s->dir() + "/stamp.json: not ourq's stamp list";
        return -1;
    }
    *args = j->arr.back().get("args");
    return 1;
}

/* A stamp number: a JSON integer in uint64 range, or a non-negative string strtoull reads. */
bool stamp_num(const ktq::Json* j, unsigned long long* v) {
    if (!j) return false;
    if (j->kind == ktq::Json::Num) {
        if (!(j->num >= 0.0 && j->num < 18446744073709551616.0)) return false;
        const unsigned long long u = (unsigned long long)j->num;
        if ((double)u != j->num) return false;
        *v = u;
        return true;
    }
    if (j->kind != ktq::Json::Str || j->str.empty() || j->str[0] == '-' ||
        std::isspace((unsigned char)j->str[0]))
        return false;
    char* e = nullptr;
    errno = 0;
    *v = std::strtoull(j->str.c_str(), &e, 0);
    return errno == 0 && e && !*e;
}

/* The level's own record of its codebook (stamp.json, the last run's args.codebook): true when it
 * agrees with cb or the directory has no stamp (unless strict_stamp is set); false with `why`
 * otherwise. */
bool stamp_agrees(ktq::Source* s, int cb, int strict_stamp, std::string* why) {
    std::shared_ptr<const ktq::Json> hold;
    const ktq::Json* args = nullptr;
    const int st = read_stamp(s, &hold, &args, why);
    if (st < 0) return false;
    if (st == 0) {
        if (strict_stamp) {
            *why = s->dir() + " has no stamp.json (strict_stamp=1 refuses unstamped levels)";
            return false;
        }
        return true;
    }
    const std::string& dir = s->dir();
    const ktq::Json* c = args ? args->get("codebook") : nullptr;
    const std::string have = c && c->kind == ktq::Json::Str ? c->str : std::string();
    if (have.empty()) {
        *why = dir + "/stamp.json: the last run records no codebook (the level's codebook is not "
                     "readable)";
        return false;
    }
    const int hc = have == "mad" || have == "hash" ? KTQI_CB_MAD : -1;   /* else: none here */
    if (hc == KTQI_CB_MAD && args) {
        /* The code's constants where the level records them -- rxq: args.mad {a, b} as hex text;
         * ourq --codebook mad: args.mad_a / mad_b; ourq --codebook hash: args.hash "A-B[-map]" --
         * must be ktqi's (no output map). */
        char want[32];
        std::snprintf(want, sizeof want, "%06x-%08x", (unsigned)KTQI_MAD_A,
                      (unsigned)KTQI_MAD_B);
        const ktq::Json* t = args->get("hash");
        const ktq::Json* m = args->get("mad");
        unsigned long long a = KTQI_MAD_A, b = KTQI_MAD_B;
        bool ok = true;
        if (have == "hash" && !t) ok = false;
        if (ok && t) ok = t->kind == ktq::Json::Str && t->str == want;
        if (ok && m) ok = m->kind == ktq::Json::Obj && stamp_num(m->get("a"), &a) &&
                          stamp_num(m->get("b"), &b);
        if (ok && args->get("mad_a")) ok = stamp_num(args->get("mad_a"), &a);
        if (ok && args->get("mad_b")) ok = stamp_num(args->get("mad_b"), &b);
        if (!ok || a != KTQI_MAD_A || b != KTQI_MAD_B) {
            *why = dir + " was quantized with another mad / hash code (stamp.json's a, b or hash "
                         "tag); codebook=mad is " + want;
            return false;
        }
    }
    if (hc != cb) {
        *why = dir + " was quantized with codebook " + have + " (stamp.json); the recipe says "
               "codebook=" + ktqi_codebook_name(cb);
        return false;
    }
    return true;
}

/* The level's record of a row permutation (ourq.py --head-perm: stamp.json's last run,
 * args.head_perm, the .npy path; stored row j = natural row perm[j]) against rows=: r16 wants one
 * whose file, when readable directly or beside stamp.json (<src_dir>/<basename>), is exactly the
 * R16 closed form (ktqi_r16_row) for `rows` rows; natural wants none. */
bool perm_agrees(ktq::Source* s, int r16, int64_t rows, std::string* why) {
    std::shared_ptr<const ktq::Json> hold;
    const ktq::Json* args = nullptr;
    const int st = read_stamp(s, &hold, &args, why);
    if (st < 0) return false;
    const std::string& dir = s->dir();
    if (st == 0) {
        if (r16) {
            *why = dir + " has no stamp.json: rows=r16 wants ourq's record of the head "
                         "permutation";
            return false;
        }
        return true;
    }
    const ktq::Json* hp = args ? args->get("head_perm") : nullptr;
    const bool has = hp && hp->kind == ktq::Json::Str && !hp->str.empty();
    if (!r16) {
        if (has) {
            *why = dir + " was quantized with head_perm " + hp->str + " (stamp.json): give "
                   "rows=r16";
            return false;
        }
        return true;
    }
    if (!has) { *why = "rows=r16, but " + dir + "/stamp.json records no head_perm"; return false; }
    std::shared_ptr<const std::vector<int64_t>> p;
    std::string e2;
    std::string resolved = hp->str;
    if (!s->read_npy_i64_cached(resolved, &p, &e2)) {
        const size_t slash = hp->str.find_last_of('/');
        const std::string base = slash == std::string::npos ? hp->str : hp->str.substr(slash + 1);
        const std::string rel = dir + "/" + base;
        std::string e3;
        if (base.empty() || rel == resolved || !s->read_npy_i64_cached(rel, &p, &e3)) {
            *why = hp->str + " (the stamp's head_perm) unreadable here (" + e2 +
                   "): rows=r16 cannot be verified";
            return false;
        }
        resolved = rel;
    }
    if ((int64_t)p->size() != rows) {
        *why = resolved + " has " + std::to_string(p->size()) + " rows; the weight " +
               std::to_string(rows);
        return false;
    }
    for (int64_t row = 0; row < rows; ++row)
        if ((*p)[(size_t)row] != ktqi_r16_row(row, rows)) {
            *why = resolved + " is not the R16 order (stored row " + std::to_string(row) +
                   " = natural row " + std::to_string((*p)[(size_t)row]) + ", R16 says " +
                   std::to_string(ktqi_r16_row(row, rows)) + ")";
            return false;
        }
    return true;
}

/* Look up base.trellis and validate rank-3 I16 header and 1/8-step rate m. */
int load_trellis_header(ktq::Source* s, const std::string& base, ktq::Tensor* t,
                        std::string* why) {
    const int f = s->find(base + ".trellis", t, why);
    if (f < 0) return RAD_E_IO;
    if (f == 0) { *why = base + ".trellis is not in the source"; return RAD_E_NOTFOUND; }
    if (t->dtype != "I16" || t->shape.size() != 3) {
        *why = base + ".trellis is " + t->dtype + " of rank " + std::to_string(t->shape.size()) +
               "; want I16 [k/16, n/16, 16 K]";
        return RAD_E_FORMAT;
    }
    const int64_t m = t->shape[2];
    if (m > 1000 || !ktqi_rate_ok((int)m)) {
        *why = base + ".trellis has a last dimension of " + std::to_string(m) +
               ": not 16 K for a rate in 1/8 steps up to 8";
        return RAD_E_FORMAT;
    }
    return (int)m;
}

/* m of one projection's trellis (I16 [k/16, n/16, m]). */
int trellis_m(ktq::Source* s, const std::string& base, int64_t k, int64_t n, ktq::Tensor* t,
              std::string* why) {
    const int m = load_trellis_header(s, base, t, why);
    if (m < 0) return m;
    if (k % 16 != 0 || n % 16 != 0 || t->shape[0] != k / 16 || t->shape[1] != n / 16) {
        *why = base + ".trellis is [" + std::to_string(t->shape[0]) + ", " +
               std::to_string(t->shape[1]) + ", " + std::to_string(m) +
               "]: does not match k=" + std::to_string(k) + " in, n=" + std::to_string(n) + " out";
        return RAD_E_SHAPE;
    }
    return m;
}

/* m of one row-sliced projection's trellis (I16 [k/16, n_src/16, m], covering [row_lo, row_lo + n)). */
int trellis_m_slice(ktq::Source* s, const std::string& base, int64_t k, int64_t row_lo,
                    int64_t n, int64_t expect_rows, ktq::Tensor* t, std::string* why) {
    if (row_lo < 0 || n <= 0 || row_lo > std::numeric_limits<int64_t>::max() - n ||
        row_lo % KTQ_HAD != 0 || n % KTQ_HAD != 0 || k <= 0 || k % 16 != 0) {
        *why = base + ": invalid row slice [" + std::to_string(row_lo) + ", +" +
               std::to_string(n) + ") for k=" + std::to_string(k);
        return RAD_E_SHAPE;
    }
    if (expect_rows > 0 && n != expect_rows) {
        *why = base + ": slice has " + std::to_string(n) + " rows; config expects " +
               std::to_string(expect_rows);
        return RAD_E_SHAPE;
    }
    const int m = load_trellis_header(s, base, t, why);
    if (m < 0) return m;
    if (t->shape[0] != k / 16 || t->shape[1] <= 0 ||
        t->shape[1] > std::numeric_limits<int64_t>::max() / 16 ||
        t->shape[1] * 16 < row_lo + n) {
        *why = base + ".trellis is [" + std::to_string(t->shape[0]) + ", " +
               std::to_string(t->shape[1]) + ", " + std::to_string(m) +
               "]: does not cover k=" + std::to_string(k) + " in, rows [" +
               std::to_string(row_lo) + ", " + std::to_string(row_lo + n) + ")";
        return RAD_E_SHAPE;
    }
    return m;
}

/* Read [k/16, nt_src, m] int16 trellis from safetensors and transpose rows [tn_lo, tn_lo + n_tiles)
 * into destination row tiles starting at dst_tn_off in rec (stride rw words, tw words per tile). */
int read_trellis_tiles(const char* wname, const std::string& base, ktq::Source* s,
                       const ktq::Tensor& t, int64_t k, int64_t nt_src, int64_t tn_lo,
                       int64_t n_tiles, int64_t dst_tn_off, int64_t rw, int64_t tw,
                       uint32_t* rec) {
    const uint64_t kt = (uint64_t)(k / 16), nt = (uint64_t)nt_src, utw = (uint64_t)tw;
    if (nt > 0 && utw > 0 &&
        (nt > std::numeric_limits<uint64_t>::max() / utw ||
         kt > (std::numeric_limits<uint64_t>::max() / 4ull) / (nt * utw))) {
        say(wname, base + ".trellis: byte size overflows");
        return RAD_E_SHAPE;
    }
    const uint64_t need_bytes = kt * nt * utw * 4ull;
    if (t.bytes() != need_bytes) {
        say(wname, base + ".trellis: safetensors byte length " + std::to_string(t.bytes()) +
                       " does not match expected " + std::to_string(need_bytes) + " bytes");
        return RAD_E_FORMAT;
    }
    if (need_bytes / 4 > std::numeric_limits<size_t>::max() / sizeof(uint32_t))
        return RAD_E_NOMEM;
    std::vector<uint32_t> tr((size_t)(need_bytes / 4));
    std::string why;
    if (!s->read(t, tr.data(), &why)) { say(wname, why); return RAD_E_IO; }
    for (int64_t tn = 0; tn < n_tiles; ++tn)
        for (int64_t tk = 0; tk < k / 16; ++tk)
            std::memcpy(rec + (dst_tn_off + tn) * rw + tk * tw,
                        tr.data() + (tk * nt_src + (tn_lo + tn)) * tw, (size_t)tw * 4);
    return RAD_OK;
}

/* The checkpoint name of projection `i` of a weight under `prefix`. */
std::string part_base(const char* prefix, const Name& nm, int i) {
    return prefix[0] ? std::string(prefix) + "." + nm.part[i] : std::string(nm.part[i]);
}

/* The rate agreement this checks is the one a weight can see: the parts of ONE stacked weight
 * (gate vs up of the same expert) must agree. Design 3.1 point 4 asks more -- every expert of the
 * layer at the same rate -- but the importer resolves one weight at a time and never sees a second
 * expert, so the cross-expert half holds exactly when the recipe names rate=: the op.m check below
 * then turns any expert off the recipe's rate into a refusal. Without rate= the source's rates pass
 * expert by expert, mixed across experts as they please. */
int resolve_i(const RadQuantWeight* w, const Name& nm, const OptsI& op, ktq::Source* s,
              const char* prefix, int* m, std::string* why) {
    const int n_part = nm.part[1] ? 2 : 1;
    *m = -1;
    if (nm.qkvfg_split) {
        if (w->rows % (5 * KTQ_HAD) != 0) {
            *why = "attn_qkvfg needs rows divisible by 5 * 128";
            return RAD_E_SHAPE;
        }
        const int64_t u = w->rows / 5;
        const char* const pnames[3] = { nm.alt[0], nm.alt[1], nm.alt[2] };
        const int64_t prows[3] = { 3 * u, u, u };
        for (int i = 0; i < 3; ++i) {
            const std::string base = prefix[0] ? std::string(prefix) + "." + pnames[i]
                                               : std::string(pnames[i]);
            ktq::Tensor t;
            const int mm = trellis_m(s, base, w->cols, prows[i], &t, why);
            if (mm < 0) return mm;
            if (*m >= 0 && *m != mm) {
                char a[16], b[16];
                *why = "attn_qkvfg parts have mismatched rates K=" +
                       std::string(ktqi_rate_str(*m, a)) + " and K=" + ktqi_rate_str(mm, b);
                return RAD_E_DTYPE;
            }
            *m = mm;
        }
    } else if (nm.slice) {
        if (n_part != 1) return RAD_E_INVAL;
        ktq::Tensor t;
        const int mm = trellis_m_slice(s, part_base(prefix, nm, 0), w->cols,
                                       nm.row_lo, w->rows, nm.expect_rows, &t, why);
        if (mm < 0) return mm;
        *m = mm;
    } else {
        for (int i = 0; i < n_part; ++i) {
            ktq::Tensor t;
            const int mm = trellis_m(s, part_base(prefix, nm, i), w->cols,
                                     n_part == 2 ? w->rows / 2 : w->rows, &t, why);
            if (mm < 0) return mm;
            if (*m >= 0 && *m != mm) {
                char a[16], b[16];
                *why = "a stacked weight's parts are K=" + std::string(ktqi_rate_str(*m, a)) +
                       " and K=" + ktqi_rate_str(mm, b);
                return RAD_E_DTYPE;
            }
            *m = mm;
        }
    }
    if (op.m > 0 && op.m != *m) {
        char a[16], b[16];
        *why = std::string("is K=") + ktqi_rate_str(*m, a) + " in the source; the recipe says "
               "rate=" + ktqi_rate_str(op.m, b);
        return RAD_E_DTYPE;
    }
    return RAD_OK;
}

/* The shared front of encoding / quantize: name, options, source, stamp, prefix, rate. */
int front_i(const RadParam* o, int n_o, const RadQuantWeight* w, Name* nm, OptsI* op,
            ktq::Source** s, char* prefix, size_t np, int* m) {
    if (!w || !nm || !op || !s || !prefix || !m) return RAD_E_INVAL;
    std::string why;
    if (!parse_name(w->name, nm)) return RAD_E_UNSUPPORTED;
    if (nm->fused) {
        say(w->name, "ssm_in is served as ssm_qkv beside plain a/b");
        return RAD_E_UNSUPPORTED;
    }
    if (!read_opts_i(o, n_o, op, &why)) { say(w->name, why); return RAD_E_INVAL; }
    if (nm->kind == Name::kMoE && op->r16) {
        say(w->name, "rows=r16: the experts' rows are natural (the R16 order is the output head's)");
        return RAD_E_UNSUPPORTED;
    }
    if (w->rank != 2 || w->rows <= 0 || w->cols <= 0 || w->rows % KTQ_HAD ||
        w->cols % KTQ_HAD || (nm->stacked && w->rows % (2 * KTQ_HAD))) {
        say(w->name, "a [" + std::to_string(w->rows) + ", " + std::to_string(w->cols) +
                     "] weight: KTQ needs rows and columns in 128s (both rotations), a stacked "
                     "gate_up's halves too");
        return RAD_E_SHAPE;
    }
    *s = ktq::Source::open(op->src, &why);
    if (!*s) { say(w->name, why); return RAD_E_FORMAT; }
    if (!stamp_agrees(*s, op->cb, op->strict_stamp, &why)) { say(w->name, why); return RAD_E_DTYPE; }
    if (op->r16 && (nm->stacked || w->rows % 128)) {
        say(w->name, "rows=r16: rows in 128s, not stacked");
        return RAD_E_SHAPE;
    }
    int st = prefix_for(w->name, nm, *s, prefix, np);
    if (st != RAD_OK) return st;
    if ((nm->slice || nm->qkvfg_split) && op->r16) {
        say(w->name, "rows=r16: sliced and fused projections are natural");
        return RAD_E_UNSUPPORTED;
    }
    if (!perm_agrees(*s, op->r16, w->rows, &why)) { say(w->name, why); return RAD_E_DTYPE; }
    if ((st = resolve_i(w, *nm, *op, *s, prefix, m, &why)) != RAD_OK) {
        say(w->name, why);
        return st;
    }
    return RAD_OK;
}

int encoding_i(const RadParam* o, int n_o, const RadQuantWeight* w, RadEncoding* out) {
    if (!w || !out) return RAD_E_INVAL;
    try {
        Name nm;
        OptsI op;
        ktq::Source* s = nullptr;
        char prefix[192];
        int m = -1;
        const int st = front_i(o, n_o, w, &nm, &op, &s, prefix, sizeof prefix, &m);
        if (st != RAD_OK) return st;
        return op.r16 ? ktqi_encoding_make_r16(m, op.cb, nm.stacked, w->rows, w->cols, out)
                      : ktqi_encoding_make(m, op.cb, nm.stacked, w->rows, w->cols, out);
    } catch (const std::bad_alloc&) {
        return RAD_E_NOMEM;
    }
}

int quantize_i(const RadParam* o, int n_o, const RadQuantWeight* w, float*, int64_t row0,
               int64_t rows, void* const* planes) {
    try {
    Name nm;
    OptsI op;
    ktq::Source* s = nullptr;
    char prefix[192];
    int m = -1;
    std::string why;
    if (!w) return RAD_E_INVAL;
    if (row0 != 0 || rows != w->rows) {
        say(w->name, "this quantiser takes a weight whole (row_block 0)");
        return RAD_E_STATE;
    }
    const int st = front_i(o, n_o, w, &nm, &op, &s, prefix, sizeof prefix, &m);
    if (st != RAD_OK) return st;
    const int n_part = nm.part[1] ? 2 : 1;
    if (nm.slice && n_part != 1) return RAD_E_INVAL;
    if (!planes || !planes[KTQI_PLANE_RECORD] || !planes[KTQI_PLANE_SUH] ||
        !planes[KTQI_PLANE_SVH] || (n_part == 2 && !planes[KTQI_PLANE_SUH1]))
        return RAD_E_INVAL;
    if (nm.qkvfg_split) {
        if (w->rows % (5 * KTQ_HAD) != 0) return RAD_E_SHAPE;
        const int64_t u = w->rows / 5;
        const int64_t k = w->cols, rw = ktqi_row_words(k, m), tw = m / 2;
        const char* const pnames[3] = { nm.alt[0], nm.alt[1], nm.alt[2] };
        const int64_t prows[3] = { 3 * u, u, u };
        const int64_t row_offs[3] = { 0, 3 * u, 4 * u };
        uint32_t* rec = static_cast<uint32_t*>(planes[KTQI_PLANE_RECORD]);
        uint16_t* svh = static_cast<uint16_t*>(planes[KTQI_PLANE_SVH]);
        std::vector<uint16_t> suh_tmp((size_t)k);
        for (int i = 0; i < 3; ++i) {
            const std::string base = prefix[0] ? std::string(prefix) + "." + pnames[i]
                                               : std::string(pnames[i]);
            ktq::Tensor t;
            const int tm = trellis_m(s, base, k, prows[i], &t, &why);
            if (tm != m) { say(w->name, why); return tm < 0 ? tm : RAD_E_FORMAT; }
            ktq::Tensor b;
            const int bf = s->find(base + ".bias", &b, &why);
            if (bf != 0) {
                say(w->name, bf < 0 ? why : base + " has a .bias; the KTQ linears have none");
                return bf < 0 ? RAD_E_IO : RAD_E_UNSUPPORTED;
            }
            if (i == 0) {
                const int fs = fetch(s, base + ".suh", "F16", {k}, planes[KTQI_PLANE_SUH], &why);
                if (fs != RAD_OK) { say(w->name, why); return fs; }
            } else {
                const int fs = fetch(s, base + ".suh", "F16", {k}, suh_tmp.data(), &why);
                if (fs != RAD_OK) { say(w->name, why); return fs; }
                if (std::memcmp(suh_tmp.data(), planes[KTQI_PLANE_SUH],
                                (size_t)k * sizeof(uint16_t)) != 0) {
                    say(w->name, "qkv_proj, f_proj, and g_proj have different suh scales; "
                                 "use attn_qkv + attn_fg or re-quantize attention.qkvfg_proj with one suh");
                    return RAD_E_DTYPE;
                }
            }
            const int gs = fetch(s, base + ".svh", "F16", {prows[i]}, svh + row_offs[i], &why);
            if (gs != RAD_OK) { say(w->name, why); return gs; }
            const int ts = read_trellis_tiles(w->name, base, s, t, k, prows[i] / 16, 0,
                                              prows[i] / 16, row_offs[i] / 16, rw, tw, rec);
            if (ts != RAD_OK) return ts;
        }
        return RAD_OK;
    }
    const int64_t k = w->cols, n = w->rows / n_part, rw = ktqi_row_words(k, m), tw = m / 2;
    uint32_t* rec = static_cast<uint32_t*>(planes[KTQI_PLANE_RECORD]);
    uint16_t* svh = static_cast<uint16_t*>(planes[KTQI_PLANE_SVH]);
    for (int i = 0; i < n_part; ++i) {
        const std::string base = part_base(prefix, nm, i);
        ktq::Tensor t;
        const int tm = nm.slice
            ? trellis_m_slice(s, base, k, nm.row_lo, n, nm.expect_rows, &t, &why)
            : trellis_m(s, base, k, n, &t, &why);   /* a failed lookup keeps its own class, so the caller sees it */
        if (tm != m) { say(w->name, why); return tm < 0 ? tm : RAD_E_FORMAT; }
        ktq::Tensor b;
        const int bf = s->find(base + ".bias", &b, &why);
        if (bf != 0) {
            say(w->name, bf < 0 ? why : base + " has a .bias; the KTQ linears have none");
            return bf < 0 ? RAD_E_IO : RAD_E_UNSUPPORTED;
        }
        void* suh = planes[i == 0 ? KTQI_PLANE_SUH : KTQI_PLANE_SUH1];
        const int fs = fetch(s, base + ".suh", "F16", {k}, suh, &why);
        if (fs != RAD_OK) { say(w->name, why); return fs; }
        const int64_t nt_src = t.shape[1];
        if (nm.slice) {
            const int64_t n_src = nt_src * 16;
            if ((uint64_t)n_src > std::numeric_limits<size_t>::max() / sizeof(uint16_t))
                return RAD_E_NOMEM;
            std::vector<uint16_t> full_svh((size_t)n_src);
            const int gs = fetch(s, base + ".svh", "F16", {n_src}, full_svh.data(), &why);
            if (gs != RAD_OK) { say(w->name, why); return gs; }
            std::memcpy(svh + i * n, full_svh.data() + nm.row_lo, (size_t)n * sizeof(uint16_t));
        } else {
            const int gs = fetch(s, base + ".svh", "F16", {n}, svh + i * n, &why);
            if (gs != RAD_OK) { say(w->name, why); return gs; }
        }
        /* exllamav3's [k/16][nt_src][m] int16 = tile (tk, tn) at (tk nt_src + tn) m / 2 words ->
         * table row tn, k order */
        const int64_t tn_lo = nm.slice ? nm.row_lo / 16 : 0;
        const int ts = read_trellis_tiles(w->name, base, s, t, k, nt_src, tn_lo, n / 16,
                                          i * (n / 16), rw, tw, rec);
        if (ts != RAD_OK) return ts;
    }
    return RAD_OK;   /* codes: one zero bit a row, already zeroed */
    } catch (const std::bad_alloc&) {
        return RAD_E_NOMEM;
    }
}

/* ktqi_decode_rows' status (0, -2 shape, -3 memory) as a RadStatus. */
int decode_status(int rc) {
    switch (rc) {
        case 0: return RAD_OK;
        case -2: return RAD_E_SHAPE;
        case -3: return RAD_E_NOMEM;
        default: return RAD_E_INVAL;
    }
}

int decode_i(const RadEncoding* e, const RadQuantWeight* w, const void* const* planes,
             int64_t row0, int64_t rows, float* out) {
    try {
    if (!e) return RAD_E_INVAL;
    int m = 0, cb = 0, stacked = 0, r16 = 0;
    int64_t r = 0, c = 0;
    const int st = ktqi_encoding_read_r16(e, &m, &cb, &stacked, &r, &c, &r16);
    if (st != RAD_OK) return st;
    if (w && (w->rows != r || w->cols != c)) return RAD_E_SHAPE;
    if (!planes || !planes[KTQI_PLANE_RECORD] || !planes[KTQI_PLANE_SUH] ||
        !planes[KTQI_PLANE_SVH] || (stacked && !planes[KTQI_PLANE_SUH1]))
        return RAD_E_INVAL;
    if (r <= 0 || c <= 0 || r % 128 != 0 || c % 128 != 0 || (stacked && r % 256 != 0) ||
        row0 < 0 || rows < 0 || rows > r || row0 > r - rows)
        return RAD_E_SHAPE;
    if (rows == 0) return RAD_OK;
    if (!out) return RAD_E_INVAL;
    KtqiView v;
    std::memset(&v, 0, sizeof v);
    v.rows = r; v.cols = c; v.m = m; v.cb = cb;
    v.record = static_cast<const uint32_t*>(planes[KTQI_PLANE_RECORD]);
    v.suh = static_cast<const uint16_t*>(planes[KTQI_PLANE_SUH]);
    v.svh = static_cast<const uint16_t*>(planes[KTQI_PLANE_SVH]);
    v.suh1 = stacked ? static_cast<const uint16_t*>(planes[KTQI_PLANE_SUH1]) : nullptr;
    if (!r16) return decode_status(ktqi_decode_rows(&v, row0, rows, out));
    /* Logical (vocabulary) row lv is stored row
     * s = (lv % e8) / 16 * 128 + (lv / e8) * 16 + (lv % 16) with e8 = r / 8.
     * Iterate stored 128-row blocks b = 0..r/128-1 so every needed block is decoded once
     * (8x fewer decodes on full matrix, up to 128x fewer on narrow bands) and scatter each
     * overlapping 16-row stripe [stripe * e8 + b * 16, +16) into out. */
    if ((uint64_t)c > (uint64_t)std::numeric_limits<size_t>::max() / ((size_t)128 * sizeof(float)))
        return RAD_E_NOMEM;
    const int64_t e8 = r / 8;
    const int64_t n_blk = r / 128;
    const int64_t row_end = row0 + rows;
    std::vector<float> blk((size_t)128 * (size_t)c);
    for (int64_t b = 0; b < n_blk; ++b) {
        bool need = false;
        for (int64_t stripe = 0; stripe < 8; ++stripe) {
            const int64_t lo = stripe * e8 + b * 16;
            if (lo < row_end && lo + 16 > row0) { need = true; break; }
        }
        if (!need) continue;
        const int rc = decode_status(ktqi_decode_rows(&v, b * 128, 128, blk.data()));
        if (rc != RAD_OK) return rc;
        for (int64_t stripe = 0; stripe < 8; ++stripe) {
            const int64_t lo = stripe * e8 + b * 16;
            const int64_t hi = lo + 16;
            const int64_t c_lo = lo > row0 ? lo : row0;
            const int64_t c_hi = hi < row_end ? hi : row_end;
            if (c_lo >= c_hi) continue;
            const int64_t src_off = stripe * 16 + (c_lo - lo);
            const int64_t dst_off = c_lo - row0;
            const int64_t cnt = c_hi - c_lo;
            std::memcpy(out + dst_off * c, blk.data() + src_off * c,
                        (size_t)(cnt * c) * sizeof(float));
        }
    }
    return RAD_OK;
    } catch (const std::bad_alloc&) {
        return RAD_E_NOMEM;
    }
}

void warn_legacy_exl3i_alias() {
    static int warned = 0;
    if (__atomic_exchange_n(&warned, 1, __ATOMIC_RELAXED) == 0) {
        std::fprintf(stderr,
                     "radiance: ktqquant: deprecation notice: recipe quantizer alias 'exl3i' is "
                     "deprecated and will be removed in r0.9.0; migrate recipes to 'ktqi'\n");
    }
}

int encoding_legacy_i(const RadParam* o, int n_o, const RadQuantWeight* w, RadEncoding* out) {
    warn_legacy_exl3i_alias();
    return encoding_i(o, n_o, w, out);
}

int quantize_legacy_i(const RadParam* o, int n_o, const RadQuantWeight* w, float* src,
                      int64_t row0, int64_t rows, void* const* planes) {
    warn_legacy_exl3i_alias();
    return quantize_i(o, n_o, w, src, row0, rows, planes);
}

/* ------------------------------------------------------------------ ktq_hpack quantiser */
const char kNameHpack[] = KTQ_HPACK_SCHEME;

const RadQuantOption kOptionsHpack[] = {
    { "payload", RAD_P_STR, "i8",
      "packed host table payload: i8 (symmetric per-row/group int8), fp8_e4m3 (E4M3FN), or bf16 (lossless)" },
    { "scale", RAD_P_STR, "bf16",
      "scale plane dtype for i8 and fp8_e4m3 payloads: bf16 or f32 (ignored for bf16)" },
    { "group", RAD_P_INT, "0",
      "scale group along columns: 0 = per-row (cols), divisor of cols = per-group, -1 = global scalar (fp8_e4m3)" },
    { "ratio", RAD_P_F64, "0",
      "packed stream byte cap as fraction of raw payload in (0, 1]; 0 uses payload default (0.95 i8, 0.92 fp8, 0.78 bf16)" },
};

struct HpackOpts {
    uint32_t payload = KTQ_HPACK_I8;
    uint32_t scale_dt = RAD_BF16;
    int64_t  group = 0;
    double   ratio = 0.95;
};

int hpack_parse_opts(const RadParam* o, int n_o, const RadQuantWeight* w, HpackOpts* out) {
    if (!w || w->rows <= 0 || w->cols <= 0) return RAD_E_SHAPE;
    if (n_o > 0 && !o) return RAD_E_INVAL;
    for (int i = 0; i < n_o; ++i) {
        const char* k = o[i].key;
        if (!k || (std::strcmp(k, "payload") != 0 && std::strcmp(k, "scale") != 0 &&
                   std::strcmp(k, "group") != 0 && std::strcmp(k, "ratio") != 0)) {
            say(w->name, std::string("ktq_hpack: unknown option '") + (k ? k : "<null>") +
                         "' (expected payload, scale, group, or ratio)");
            return RAD_E_INVAL;
        }
    }
    HpackOpts hp{};
    const char* pay = rad_param_gets(o, n_o, "payload", "i8");
    if (!pay || std::strcmp(pay, "i8") == 0) {
        hp.payload = KTQ_HPACK_I8;
        hp.ratio = 0.95;
    } else if (std::strcmp(pay, "fp8_e4m3") == 0 || std::strcmp(pay, "fp8") == 0) {
        hp.payload = KTQ_HPACK_F8E4M3;
        hp.ratio = 0.92;
    } else if (std::strcmp(pay, "bf16") == 0) {
        hp.payload = KTQ_HPACK_BF16;
        hp.ratio = 0.78;
    } else {
        say(w->name, std::string("ktq_hpack: unknown payload='") + pay + "' (use i8, fp8_e4m3, or bf16)");
        return RAD_E_INVAL;
    }

    const char* sc = rad_param_gets(o, n_o, "scale", "bf16");
    if (!sc || std::strcmp(sc, "bf16") == 0) hp.scale_dt = RAD_BF16;
    else if (std::strcmp(sc, "f32") == 0) hp.scale_dt = RAD_F32;
    else {
        say(w->name, std::string("ktq_hpack: unknown scale='") + sc + "' (use bf16 or f32)");
        return RAD_E_INVAL;
    }

    hp.group = rad_param_geti(o, n_o, "group", 0);
    if (hp.payload == KTQ_HPACK_BF16) {
        if (hp.group != 0) {
            say(w->name, "ktq_hpack: group= must be 0 for lossless bf16 payload");
            return RAD_E_INVAL;
        }
    } else if (hp.group < 0) {
        if (hp.payload != KTQ_HPACK_F8E4M3 || hp.group != -1) {
            say(w->name, "ktq_hpack: group=-1 (global scale) is supported only for payload=fp8_e4m3");
            return RAD_E_INVAL;
        }
    } else if (hp.group > 0 && (w->cols % hp.group) != 0) {
        say(w->name, "ktq_hpack: group= must divide cols evenly");
        return RAD_E_SHAPE;
    }

    const double r = rad_param_getf(o, n_o, "ratio", 0.0);
    if (r != 0.0) {
        if (!(r > 0.0 && r <= 1.0)) {
            say(w->name, "ktq_hpack: ratio= must lie in (0, 1]");
            return RAD_E_INVAL;
        }
        hp.ratio = r;
    } else if (hp.payload == KTQ_HPACK_I8 && hp.group > 0 && hp.group <= 64) {
        hp.ratio = 1.0;
    }
    *out = hp;
    return RAD_OK;
}

int64_t hpack_stream_cap(const RadQuantWeight* w, const HpackOpts& hp) {
    const int64_t raw_rb = ktq_hpack_raw_row_bytes(hp.payload, w->cols);
    const int64_t raw_tot = w->rows * raw_rb;
    int64_t cap = (int64_t)std::ceil((double)raw_tot * hp.ratio);
    if (cap < 64) cap = 64;
    if (cap > raw_tot) cap = raw_tot;
    return cap;
}

int hpack_encoding(const RadParam* o, int n_o, const RadQuantWeight* w, RadEncoding* out) {
    if (!w || !out) return RAD_E_INVAL;
    if (w->rows <= 1 || w->cols <= 0) return RAD_E_UNSUPPORTED;
    HpackOpts hp;
    const int rc = hpack_parse_opts(o, n_o, w, &hp);
    if (rc != RAD_OK) return rc;
    const int64_t cap = hpack_stream_cap(w, hp);
    return ktq_hpack_encoding_make(w->rows, w->cols, hp.payload, hp.scale_dt, hp.group, cap, out);
}

int64_t hpack_row_block(const RadParam*, int, const RadQuantWeight*) { return 0; }

int hpack_quantize(const RadParam* o, int n_o, const RadQuantWeight* w, float* src,
                   int64_t row0, int64_t rows, void* const* planes) {
    if (!w || !src || !planes) return RAD_E_INVAL;
    if (row0 != 0 || rows != w->rows) return RAD_E_SHAPE;
    HpackOpts hp;
    const int prc = hpack_parse_opts(o, n_o, w, &hp);
    if (prc != RAD_OK) return prc;
    const int64_t cap = hpack_stream_cap(w, hp);
    if (!planes[KTQ_HPACK_PLANE_HEADER] || !planes[KTQ_HPACK_PLANE_OFFSETS] ||
        !planes[KTQ_HPACK_PLANE_STREAM])
        return RAD_E_INVAL;
    void* sc_plane = (hp.payload == KTQ_HPACK_BF16) ? nullptr : planes[KTQ_HPACK_PLANE_SCALE];
    if (hp.payload != KTQ_HPACK_BF16 && !sc_plane) return RAD_E_INVAL;

    int64_t used = 0;
    const int rc = ktq_hpack_pack_f32(
        src, w->rows, w->cols, hp.payload, hp.scale_dt, hp.group,
        static_cast<uint8_t*>(planes[KTQ_HPACK_PLANE_HEADER]),
        static_cast<uint64_t*>(planes[KTQ_HPACK_PLANE_OFFSETS]),
        static_cast<uint8_t*>(planes[KTQ_HPACK_PLANE_STREAM]), cap, sc_plane, &used);
    if (rc == RAD_E_NOMEM && used > cap) {
        const double raw_tot = (double)w->rows * (double)ktq_hpack_raw_row_bytes(hp.payload, w->cols);
        const double need_ratio = raw_tot > 0.0 ? (double)used / raw_tot : 1.0;
        const double suggest = (need_ratio + 0.005 > 1.0) ? 1.0 : (need_ratio + 0.005);
        char msg[256];
        std::snprintf(msg, sizeof msg,
                      "ktq_hpack: packed stream needs %lld bytes (ratio=%.4f) > cap %lld bytes "
                      "(ratio=%.4f); pass ratio=%.4f or 1.0",
                      (long long)used, need_ratio, (long long)cap, hp.ratio, suggest);
        say(w->name, msg);
    }
    return rc;
}

int hpack_decode(const RadEncoding* e, const RadQuantWeight* w, const void* const* planes,
                 int64_t row0, int64_t rows, float* out) {
    if (!e || !planes || !out) return RAD_E_INVAL;
    int64_t enc_cols = 0, scap = 0, sbc = 0;
    int has_sc = 0, gsc = 0;
    uint32_t sdt = 0;
    const int erc = ktq_hpack_encoding_read(e, &enc_cols, &scap, &has_sc, &sdt, &sbc, &gsc);
    if (erc != RAD_OK) return erc;
    if (!planes[KTQ_HPACK_PLANE_HEADER] || !planes[KTQ_HPACK_PLANE_OFFSETS] ||
        !planes[KTQ_HPACK_PLANE_STREAM])
        return RAD_E_INVAL;
    if (has_sc && !planes[KTQ_HPACK_PLANE_SCALE]) return RAD_E_INVAL;

    KtqHpackHeader hdr{};
    const int hrc = ktq_hpack_header_read(
        static_cast<const uint8_t*>(planes[KTQ_HPACK_PLANE_HEADER]), &hdr);
    if (hrc != RAD_OK) return hrc;
    if ((int64_t)hdr.cols != enc_cols) return RAD_E_SHAPE;
    if (w && (w->rows != (int64_t)hdr.rows || w->cols != (int64_t)hdr.cols)) return RAD_E_SHAPE;
    if (row0 < 0 || rows < 0 || rows > (int64_t)hdr.rows || row0 > (int64_t)hdr.rows - rows)
        return RAD_E_SHAPE;
    if (rows == 0) return RAD_OK;

    KtqHpackDecLut dec{};
    const int lrc = ktq_hpack_build_dec_lut(&hdr, &dec);
    if (lrc != RAD_OK) return lrc;

    const uint64_t* offsets = static_cast<const uint64_t*>(planes[KTQ_HPACK_PLANE_OFFSETS]);
    const uint8_t* stream = static_cast<const uint8_t*>(planes[KTQ_HPACK_PLANE_STREAM]);
    const uint8_t* sc_base = has_sc ? static_cast<const uint8_t*>(planes[KTQ_HPACK_PLANE_SCALE]) : nullptr;
    const int64_t cols = (int64_t)hdr.cols;
    const int64_t grp = (hdr.flags & KTQ_HPACK_FLAG_GLOBAL_SCALE)
                            ? cols
                            : (hdr.group > 0 ? (int64_t)hdr.group : cols);
    const int64_t ng = gsc ? 1 : (cols / grp);
    const int64_t sc_elem_bytes = (sdt == RAD_F32) ? 4 : 2;

    for (int64_t i = 0; i < rows; ++i) {
        const int64_t r = row0 + i;
        const uint64_t raw0 = offsets[r];
        const uint64_t o0 = raw0 & KTQ_HPACK_ROW_OFF_MASK;
        const uint64_t o1 = (r + 1 < (int64_t)hdr.rows)
                                ? (offsets[r + 1] & KTQ_HPACK_ROW_OFF_MASK)
                                : hdr.stream_used_bytes;
        const int is_raw = (raw0 & KTQ_HPACK_ROW_RAW_FLAG) != 0;
        if (o1 < o0 || o1 > hdr.stream_used_bytes || o1 > (uint64_t)scap) return RAD_E_FORMAT;
        const void* row_sc = nullptr;
        if (has_sc) {
            row_sc = gsc ? sc_base : (sc_base + r * ng * sc_elem_bytes);
        }
        const int drc = ktq_hpack_decode_row_to_f32(&dec, stream + o0, (size_t)(o1 - o0), is_raw,
                                                    row_sc, sdt, 1.0f, out + i * cols);
        if (drc != RAD_OK) return drc;
    }
    return RAD_OK;
}

const RadQuantizerInfo kQuant[] = {
    {
        kNameI,
        "imports KTQ trellises (any rate in 1/8 steps, mad) from src=DIR (an exllamav3-layout "
        "level directory) into the ktqi encoding; decodes ktqi and legacy exl3i for the oracle",
        kOptionsI, (int)(sizeof kOptionsI / sizeof kOptionsI[0]),
        encoding_i, row_block, quantize_i, decode_i,
    },
    {
        kLegacyNameI,
        "deprecated recipe alias for ktqi (removed in r0.9.0): imports trellises from src=DIR "
        "into the ktqi encoding; decodes ktqi and legacy exl3i for the oracle",
        kOptionsI, (int)(sizeof kOptionsI / sizeof kOptionsI[0]),
        encoding_legacy_i, row_block, quantize_legacy_i, decode_i,
    },
    {
        kNameHpack,
        "quantises and losslessly Huffman-packs host lookup tables per row (i8/fp8_e4m3 + scale or "
        "bit-exact bf16) into the ktq_hpack encoding served by embed_lookup_packed",
        kOptionsHpack, (int)(sizeof kOptionsHpack / sizeof kOptionsHpack[0]),
        hpack_encoding, hpack_row_block, hpack_quantize, hpack_decode,
    },
};

const RadPluginInfo kInfo = {
    RAD_PLUGIN_QUANT, "ktqquant", "0.4.0",
    "the ktqi quantiser: KTQ levels imported from an exllamav3-layout directory (any rate in "
    "1/8 steps, codebook mad)", "host",
};

}  // namespace

extern "C" uint32_t rad_plugin_abi_version(void) { return RAD_ABI_VERSION; }
RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" const RadPluginInfo* rad_plugin_info(void) { return &kInfo; }
extern "C" int rad_quant_count(void) { return (int)(sizeof kQuant / sizeof kQuant[0]); }
extern "C" const RadQuantizerInfo* rad_quant_at(int i) {
    return i >= 0 && i < rad_quant_count() ? &kQuant[i] : nullptr;
}
