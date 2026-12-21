# ktqquant

Output plugin: `quantizers/ktqquant.so` (Plugin ABI 52, stock Radiance `v2.11.0`).

Codebook: **mad**.

`ktqquant.so` is the `rad-convert` quantizer importer plugin for all KTQ architectures (`qwen35_ktq`, `qwen4_ktq`, `gemma4_ktq`, `bailing_ktq`, `nemotronh_ktq`, `nemochonk_ktq`, `nemotron35_embed_ktq`, `nemotron35_decision_ktq`, `hyv4flash_ktq`, `ricursive_ktq`, `museglimmer_ktq`, and `deepseek41_ktq`). It does not run quantization itself: it imports pre-quantized fractional-rate trellis level directories (written by `ourq` or `exllamav3`, plus an optional `stamp.json`) bit-for-bit into Radiance `.rad` containers using the `ktqi` encoding (`common/ktqimport/include/ktqi_encoding.h`). It handles checkpoint-to-container name mapping, rate checks, stacked `gate_up` `suh.1` packing, R16 head row order, and the C99 reference decode hook used by `rad-kbench`.

Validated model recipes live in [`plugins/ktquant/recipes/`](recipes/README.md).

## Registered Quantizers

- `rad_quant_at(0)`: `ktqi` (canonical quantizer name).
- `rad_quant_at(1)`: `exl3i` (legacy compatibility alias).
- `rad_quant_at(2)`: `ktq_hpack` (per-row lossless canonical Huffman packer for host lookup tables).

Recipe syntax:

```text
blk.*.ffn_down.weight ktqi src=$LEVEL codebook=mad [rate=2.5] [rows=natural|r16] [strict_stamp=0|1]
```

| Option | Values | Description |
|---|---|---|
| `src` | directory path | Required. Quantized level directory containing `config.json` and `model.safetensors.index.json` (or single-shard `model.safetensors`) plus safetensors shards. |
| `codebook` | `mad` | Required. Must match the trellis codebook (`mad`). Any other name is refused. |
| `rate` | decimal (`0.125..8.0`) | Optional. Enforces a fixed rate `K` (for example `2.25`, `4`). When omitted, uses each tensor's own rate from its trellis width (`16 * K`). |
| `rows` | `natural` (default), `r16` | Row permutation of the source trellis. Use `r16` for heads quantized in R16 order (`ourq --head-perm`). |
| `strict_stamp` | `0` (default), `1` | When `1`, refuses any `src` directory that lacks `stamp.json`. |

When `stamp.json` is present in `src`, `ktqquant` checks its last run's `args.codebook` against `codebook=` (`mad`, or `hash` with the `ktqi` constants). A mismatch fails with `RAD_E_DTYPE`; an unknown codebook name fails with `RAD_E_INVAL`.

### Host Lookup Tables (`ktq_hpack` and per-row `rtn` int8)

Host-resident lookup tables (`token_embd.weight`, Qwen 4 `blk.*.ple_ngram.weight`, Gemma 4 `ple_token_embd.weight`, and Hy4-flash `blk.*.engram_table.weight`) support two compact host formats served with zero VRAM:

1. **Per-row int8 planes (`embed_lookup_planes`):** uses stock `rtn` with `block=1x*` (`block[1] == 0`, one scale per row):

```text
token_embd.weight rtn codes=i8 block=1x* scale=bf16
blk.*.ple_ngram.weight rtn codes=i8 block=1x* scale=bf16
```

2. **Per-row lossless canonical Huffman packing (`ktq_hpack`, served by host-only `embed_lookup_packed` in `ktqi.so`):**

```text
token_embd.weight ktq_hpack payload=i8 scale=bf16 [group=0] [ratio=0.80]
blk.*.ple_ngram.weight ktq_hpack payload=fp8_e4m3 scale=bf16 group=-1 [ratio=0.80]
blk.*.engram_table.weight ktq_hpack payload=bf16 [ratio=0.75]
```

| Option | Values | Description |
|---|---|---|
| `payload` | `i8` (default), `fp8_e4m3`, `bf16` | Row payload representation (`bf16` is bit-exact lossless; `i8` and `fp8_e4m3` quantize before Huffman packing). |
| `scale` | `bf16` (default), `f32` | Scale plane dtype for `i8` and `fp8_e4m3` (ignored for `bf16`). |
| `group` | `0` (default, per-row), positive divisor of `cols`, or `-1` (`fp8_e4m3` global scalar scale) | Scale granularity along row width. |
| `ratio` | `0` (default, conservative auto cap) or `(0, 1]` | Stream buffer size budget as a fraction of raw payload bytes. If the packed stream exceeds the cap, `ktq_hpack` fails cleanly with `RAD_E_NOMEM` and prints the exact needed `ratio=`. |

## Tensor Name Mappings

### Qwen 3.5 / 3.6 / 3.8 and Qwen 4 (`qwen35_ktq`, `qwen4_ktq`)

| Container Tensor | Checkpoint Source |
|---|---|
| `blk.<L>.attn_qg.weight` | `self_attn.q_proj` (query and gate combined) |
| `blk.<L>.attn_k` / `attn_v` / `attn_output` | `self_attn.k_proj` / `v_proj` / `o_proj` |
| `blk.<L>.ffn_gate` / `ffn_up` / `ffn_down` | `mlp.gate_proj` / `up_proj` / `down_proj` |
| `blk.<L>.ffn_gate_up.weight` | `mlp.gate_proj` \| `mlp.up_proj` (stacked, `suh` and `suh.1`) |
| `blk.<L>.ssm_qkv` / `ssm_z` / `ssm_out` | `linear_attn.in_proj_qkv` / `in_proj_z` / `out_proj` |
| `blk.<L>.ssm_ab.weight` | `linear_attn.in_proj_ab` (`a \| b \| padding` to 128 rows as one trellis) |
| `blk.<L>.ffn_gate_up_exps.<E>.weight` / `ffn_down_exps.<E>.weight` | `mlp.experts.<E>.{gate,up}_proj` (stacked) / `mlp.experts.<E>.down_proj` |
| `blk.<L>.ffn_gate_up_shexp` / `ffn_down_shexp` | `mlp.shared_expert.{gate,up}_proj` (stacked) / `mlp.shared_expert.down_proj` |
| `mtp.{fc,mlp_gate_up,mlp_gate,mlp_up,mlp_down}.weight` | MTP dense stem projections (plus routed MTP experts at `layer = n_layers`) |
| `output.weight` | `lm_head` |
| `token_embd.weight` | `model.language_model.embed_tokens` (or `model.embed_tokens`) |

`blk.<L>.ssm_in.weight` is refused by name because its fused `q|k|v|a|b` row count (10,416) is not a multiple of 128; serve `ssm_qkv` as KTQ beside plain BF16 `ssm_a`/`ssm_b` (or use `ssm_ab`).

### Gemma 4 (`gemma4_ktq`)

Uses the shared `model.language_model.layers.<L>` mappings above and adds:

| Container Tensor | Checkpoint Source |
|---|---|
| `blk.<L>.attn_q` / `attn_k` / `attn_v` / `attn_o` | `self_attn.q_proj` / `k_proj` / `v_proj` / `o_proj` |
| `blk.<L>.ffn_gate_up` / `ffn_down` | `mlp.gate_proj` \| `mlp.up_proj` (stacked) / `mlp.down_proj` |
| `blk.<L>.ffn_gate_up_exps.<E>` / `ffn_down_exps.<E>` | `layers.<L>.experts.<E>` (or `mlp.experts.<E>`) for Gemma 4 26B-A4B |
| `blk.<L>.ple_gate` / `ple_proj` | `per_layer_input_gate` / `per_layer_projection` (E-series PLE) |
| `ple_token_embd.weight` / `ple_model_proj.weight` | `model.language_model.embed_tokens_per_layer` / `per_layer_model_projection` |

Global Gemma 4 layers share V with K and have no `attn_v`. Norms, assistant heads, and vision/audio towers stay on stock BF16 or RTN paths.

### Bailing / Ling (`bailing_ktq`)

Maps under `model.layers.<L>` and `model.word_embeddings`:

| Container Tensor | Checkpoint Source |
|---|---|
| `blk.<L>.attn_qkvfg.weight` | `attention.qkvfg_proj`, or 3-way concat `attention.qkv_proj` \| `f_proj` \| `g_proj` (`5 * W` rows, single `suh`) |
| `blk.<L>.attn_qkv.weight` | `attention.qkv_proj` (fused KDA `q\|k\|v`) |
| `blk.<L>.attn_fg.weight` | `attention.f_proj` \| `attention.g_proj` (2-way stacked KDA `f\|g`, `suh` and `suh.1`) |
| `blk.<L>.attn_forget` / `attn_gate` | `attention.f_proj` / `attention.g_proj` (KDA 4096-row gate; MLA 32-row `g_proj` stays BF16) |
| `blk.<L>.attn_q` / `attn_q_a` / `attn_q_b` / `attn_k` / `attn_v` / `attn_output` | `attention.q_proj` / `q_a_proj` / `q_b_proj` / `k_proj` / `v_proj` / (`o_proj` \| `dense`) |
| `blk.<L>.ffn_gate_up` / `ffn_down` | `mlp.gate_proj` \| `mlp.up_proj` (stacked) / `mlp.down_proj` |
| `blk.<L>.ffn_gate_up_shexp` / `ffn_down_shexp` | `mlp.shared_experts.{gate,up,down}_proj` (or singular `mlp.shared_expert.*`) |
| `blk.<L>.ffn_gate_up_exps.<E>` / `ffn_down_exps.<E>` | `mlp.experts.<E>.{gate,up}_proj` (stacked) / `mlp.experts.<E>.down_proj` |
| `mtp.eh_proj.weight` | `model.layers.<n_layers>.eh_proj` |

When `attn_qkvfg` reads split `qkv_proj`, `f_proj`, and `g_proj` tensors, all three parts must share one rate and byte-identical `suh` vectors; otherwise `ktqquant` refuses with `RAD_E_DTYPE`.

### Nemotron-H and NemoChonk (`nemotronh_ktq`, `nemochonk_ktq`)

Maps under `language_model.backbone.layers.<L>.mixer` (or `backbone.layers.<L>.mixer`):

| Container Tensor | Checkpoint Source |
|---|---|
| `blk.<L>.ssm_in_z` / `ssm_in_xbc` / `ssm_dt` | `mixer.in_proj_z` / `in_proj_xbc` / `in_proj_dt`, or 128-row-aligned slices of fused `mixer.in_proj` |
| `blk.<L>.ssm_out.weight` | `mixer.out_proj` |
| `blk.<L>.attn_q` / `attn_k` / `attn_v` / `attn_output` | `mixer.q_proj` / `k_proj` / `v_proj` / `o_proj` |
| `blk.<L>.ffn_latent_in` / `ffn_latent_out` | `mixer.fc1_latent_proj` / `fc2_latent_proj` |
| `blk.<L>.ffn_up_shexp` / `ffn_down_shexp` | `mixer.shared_experts.up_proj` / `down_proj` |
| `blk.<L>.ffn_up_exps.<E>.weight` | `mixer.experts.<E>.up_proj` (ungated: 4 planes, no `suh.1`) |
| `blk.<L>.ffn_down_exps.<E>.weight` | `mixer.experts.<E>.down_proj` |
| `mtp.blk.<L>.ffn_up_exps.<E>` / `ffn_down_exps.<E>` | NemoChonk MTP ungated routed experts |
| `token_embd.weight` / `output.weight` | `language_model.backbone.embeddings` / `language_model.lm_head` |

Keep `blk.*.ssm_dt.weight` in BF16 for TP2/TP4 (see `recipes/nemotron-3.5-bolt-74b-a9b-ktq.recipe`).

### Other Supported Architectures

- **`ricursive_ktq` (`model.layers.<L>`) and `museglimmer_ktq` (`model.language_model.layers.<L>`):** Map `attn_{q,k,v,output}` (`self_attn.{q,k,v,o}_proj`), `attn_gate` / `attn_g` (`self_attn.g_proj` or `self_attn.gate_proj`), `ffn_gate_up` (`mlp.gate_proj | up_proj`), `ffn_down` (`mlp.down_proj`), `token_embd.weight` (`model.embed_tokens`), and `output.weight` (`lm_head`). PeriNorms, Q/K norms, `attn_valres_lambda`, and `token_embd.weight` stay F32/BF16 in `recipes/ripple-65b-preview-ktq.recipe`.
- **`hyv4flash_ktq` and `deepseek41_ktq`:** Import routed KTQ experts (`blk.<L>.ffn_gate_up_exps.<E>.weight` and `blk.<L>.ffn_down_exps.<E>.weight` from `mlp.experts.<E>`). Trunk linears, Engram tables, drafters, and vision weights stay on their stock `rad-convert` rules.
- **`nemotron35_embed_ktq` and `nemotron35_decision_ktq` (`model.language_model.layers.<L>`):** Map `attn_{q,k,v,o,output}`, `ffn_gate_up` (`mlp.gate_proj | up_proj`), `ffn_down`, and `token_embd.weight` (`recipes/nemotron-3.5-embed-8b-ktq.recipe`, `recipes/nemotron-3.5-decision-8b-ktq.recipe`).

Any tensor name that does not map to a KTQ rule declines with `RAD_E_UNSUPPORTED` so the next recipe rule handles it.

## Validation Rules

`ktqquant` validates every imported tensor strictly and refuses:

- Invalid rates (`RAD_E_FORMAT`: `m` must be even in `2..128`).
- Unknown or mismatched codebooks in options or `stamp.json`.
- Unknown option keys in `ktqi` or `ktq_hpack` rules (`RAD_E_INVAL`).
- Tile counts that do not match the tensor dimensions.
- A `rate=` option that disagrees with the source trellis width.
- Stacked `gate_up` halves with different rates.
- Any `.bias` tensor.

Oracle decoding uses `ktqi_decode_rows` (`common/ktqimport/common/ktq_decode.c` and `ktqi_decode.c`), compiled with `-ffp-contract=off` so FMA contraction never shifts Hadamard sums off the reference oracle.

## Build and Test

```bash
cmake -S . -B build-ktqquant -G Ninja \
  -DCMAKE_PREFIX_PATH=<radiance-v2.11.0-sdk> \
  -DKTQ_BUILD_HIP=OFF
cmake --build build-ktqquant --target ktqquant ktqquant_test -j
ctest --test-dir build-ktqquant -R '^ktqquant' -L host --output-on-failure
```

`ktqquant_test` builds synthetic level directories (fractional rates, `stamp.json`, R16 head, multi-architecture prefixes, and `ktq_hpack`), drives `encoding`, `row_block`, `quantize`, and `decode` through the ABI, verifies exact oracle parity, and checks every refusal status.

## See Also

- [Recipes (`recipes/README.md`)](recipes/README.md) | [Glossary (`docs/GLOSSARY.md`)](../../docs/GLOSSARY.md) | [Environment (`docs/ENVIRONMENT.md`)](../../docs/ENVIRONMENT.md) | [Build Guide (`docs/BUILD.md`)](../../docs/BUILD.md)
