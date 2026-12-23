# `ktqquant` Conversion Recipes

This directory holds validated `rad-convert` recipes for converting KTQ / EXL3-V3 (`mad` codebook) quantization levels into Radiance `.rad` containers using `plugins/ktquant` (`ktqquant.so`).

## Standard Conversion Workflow

Run these three steps in order for every recipe:

```bash
# 1. Stamp the quantized level directory once (writes stamp.json with codebook and rate metadata)
python3 -B -I tools/ktq_level_stamp.py <level-dir>

# 2. Validate recipe coverage against the level directory and source checkpoint
python3 -B -I tools/ktq_recipe_check.py \
  --recipe plugins/ktquant/recipes/<recipe-file>.recipe \
  <level-dir> <hf-checkpoint-dir>

# 3. Build the .rad container with stock rad-convert + radiance-ktq overlay
RADIANCE_HOME=<oot-home>:/opt/radiance/share/radiance \
  rad-convert <hf-checkpoint-dir> \
    --recipe plugins/ktquant/recipes/<recipe-file>.recipe \
    -o <output>.rad
```

Pass `--draft-model <drafter-checkpoint>` when converting a recipe that includes an external DFlash, DFlash2, or LiLiCorr drafter.

## Variant Suffix Meanings

| Suffix | Meaning |
|---|---|
| `-ktq` | Standard KTQ container using `ktqi` (`mad`) weights (native MTP included when present in the base checkpoint). |
| `-k4` | Uniform 4.0 bpw baseline recipe (text-only trunk + native MTP). |
| `-k4v` | Same as `-k4` plus BF16 vision/video tower weights. |
| `-v` | Includes full BF16 vision/video tower rows (`v.*`). |
| `-mtp` | Explicitly includes native Multi-Token Prediction (MTP) draft layer rows. |
| `-df` | Replaces native MTP with an external DFlash (v1) drafter. |
| `-df2` | Replaces native MTP with an external DFlash2 drafter. |
| `-hybrid-df2` | Hybrid precision layout: KTQ (`mad`) routed MoE experts + rotated `i8` (`a8g128`) dense trunk + BF16 HyperConn/QSA/Vision + DFlash2. |

## Recipe Index

| Recipe | Architecture Plugin | Target Checkpoint / Family | Speculation | Vision / Media | Tier |
|---|---|---|---|---|---|
| `gemma4-12b-ktq.recipe` | `gemma4_ktq` | Gemma 4 12B Dense (48L) | Optional DFlash | BF16 Vision | Tier 1 |
| `gemma4-26b-a4b-ktq.recipe` | `gemma4_ktq` | Gemma 4 26B-A4B MoE (padded `768` / `2560`) | Optional DFlash | BF16 Vision | Tier 2 |
| `gemma4-31b-ktq.recipe` | `gemma4_ktq` | Gemma 4 31B Dense (60L) | Optional DFlash / MTP | BF16 Vision | Tier 1 |
| `gemma4-e4b-ktq.recipe` | `gemma4_ktq` | Gemma 4 E4B / Nemotron 3.5 Bolt E4B (42L, PLE) | None | BF16 Vision + Audio | Tier 1 |
| `hy4-flash-ktq.recipe` | `hyv4flash_ktq` | Tencent Hy4-flash (42L MoE, Engram) | DFly2 | BF16 Vision/Video (native in Radiance) | Tier 4 (WIP) |
| `ling-30-flash-sante-ktq.recipe` | `bailing_ktq` | Ling 3.0 Flash Sante (`bailinghybrid`) | Native MTP | Text | Tier 2 |
| `ling-31-air-vl-ktq.recipe` | `bailing_ktq` | LingSante 3.1 Air VL (text-only build) | None | Text-only | Tier 2 |
| `ling-31-air-vl-ktq-v.recipe` | `bailing_ktq` | LingSante 3.1 Air VL (full multimodal) | None | BF16 Vision/Video | Tier 2 |
| `ling-32-air-ktq-v-mtp.recipe` | `bailing_ktq` | inclusionAI Ling-3.2-air (42L + MTP `blk.42`) | Native MTP | BF16 Vision/Video | Tier 2 |
| `muse-glimmer-1.5-30b-ktq.recipe` | `museglimmer_ktq` | Meta Muse Glimmer 1.5 / 1.0 30B Dense (52L, all-`f16` activations) | Official DFlash2 | BF16 Vision/Video (50L) | Tier 2 |
| `muse-glimmer-1.5-30b-ktq-selective-a8-s1.recipe` | `museglimmer_ktq` | Meta Muse Glimmer 1.5 30B Dense (selective `a8g128`, 8/364 `f16` guards, 95.8% INT8 FLOPs) | Official DFlash2 | BF16 Vision/Video (50L) | Tier 2 |
| `muse-glimmer-1.5-30b-ktq-selective-a8-s2.recipe` | `museglimmer_ktq` | Meta Muse Glimmer 1.5 30B Dense (selective `a8g128`, 26/364 `f16` text+VLM guards, 87.1% INT8 FLOPs) | Official DFlash2 | BF16 Vision/Video (50L) | Tier 2 |
| `nemotron-3.5-bolt-74b-a9b-ktq.recipe` | `nemotronh_ktq` | NVIDIA Nemotron-3.5-Bolt-74B-A9B (88L Puzzle) | DFlash2 + LiLiCorr | BF16 C-RADIO Vision/Video | Tier 4 (WIP) |
| `nemotron-3.5-decision-8b-ktq.recipe` | `nemotron35_decision_ktq` | NVIDIA Nemotron-3.5-Decision-8B (`ministral3`, 34L) | None (single-pass logits) | Text | Tier 4 (WIP) |
| `nemotron-3.5-embed-8b-ktq.recipe` | `nemotron35_embed_ktq` | NVIDIA Nemotron-3.5-Embed / Rerank 1B & 8B (`mistral3`) | None (retrieval) | BF16 Pixtral Vision | Tier 4 (WIP) |
| `ornith-15-35b-a3b-ktq-k4.recipe` | `qwen35_ktq` (`qwen35moe`) | Ornith 1.5 35B-A3B (text-only) | Native MTP | Text-only | Legacy |
| `ornith-15-35b-a3b-ktq-k4v.recipe` | `qwen35_ktq` (`qwen35moe`) | Ornith 1.5 35B-A3B (multimodal) | Native MTP | BF16 Vision/Video | Legacy |
| `ornith-15-35b-a3b-ktq-k4-df.recipe` | `qwen35_ktq` (`qwen35moe`) | Ornith 1.5 35B-A3B | DFlash v1 | Text-only | Legacy |
| `ornith-15-35b-a3b-ktq-k4-df2.recipe` | `qwen35_ktq` (`qwen35moe`) | Ornith 1.5 35B-A3B | DFlash2 | Text-only | Legacy |
| `ornith-15-122b-ktq-k4-df2.recipe` | `qwen35_ktq` (`qwen35moe`) | Ornith 1.5 122B MoE | DFlash2 | Text-only | Legacy |
| `qwen35-9b-ktq.recipe` | `qwen35_ktq` (`qwen35`) | Qwen 3.5 / 3.8 9B / Ornith 1.5 9B Dense (32L) | Optional MTP / DFlash2 | BF16 Vision/Video | Tier 1 |
| `qwen35-27b-ktq.recipe` | `qwen35_ktq` (`qwen35`) | Qwen 3.5 / 3.8 27B Dense (64L) | Optional MTP / DFlash2 | BF16 Vision/Video | Tier 1 |
| `qwen4-35b-a3b-ktq.recipe` | `qwen4_ktq` (`qwen4moe`) | Qwen4-35B-A3B (40L + MTP `blk.40`, FP8 / 4-bit PLE) | Native MTP | BF16 Vision/Video | Tier 1 |
| `qwen4-35b-a3b-ktq-df2.recipe` | `qwen4_ktq` (`qwen4moe`) | Qwen4-35B-A3B (pure KTQ + DFlash2, FP8 / 4-bit PLE) | DFlash2 (`fp4_e2m1` / `i8`) | BF16 Vision/Video | Tier 1 |
| `qwen4-35b-a3b-ktq-hybrid-df2.recipe` | `qwen4_ktq` (`qwen4moe`) | Qwen4-35B-A3B (hybrid KTQ experts + `i8` trunk, FP8 / 4-bit PLE) | DFlash2 (`i8`) | BF16 Vision/Video | Tier 1 |
| `ripple-65b-preview-ktq.recipe` | `ricursive_ktq` | Ricursive Ripple-65B-Preview | DFlash2 | Text | Tier 4 (WIP) |

## See Also

- [plugins/ktquant/README.md](../README.md): Quantizer plugin options and validation rules.
- [docs/GLOSSARY.md](../../../docs/GLOSSARY.md): Definitions of KTQ, `mad`, `a8g128`, `R16`, and K-notation.
- [examples/README.md](../../../examples/README.md): Serving YAML templates for converted `.rad` containers.
