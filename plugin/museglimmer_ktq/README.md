<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- SPDX-FileCopyrightText: Copyright 2026 keptn42 -->
# museglimmer_ktq

Output plugin: `architectures/museglimmer_ktq.so` (Plugin ABI 52, Radiance `v2.11.0`).

This plugin provides KTQ (`mad` codebook) support for the Meta Muse Glimmer 1.0 and 1.5 30B dense family. It registers `("museglimmer", "ktq")` and legacy `("museglimmer", "exl3")` with `RAD_ARCH_CLAIM_NO_IMPORTS`, so it never shadows stock `museglimmer.so`.

- **Tier 2:** Meta Muse Glimmer 1.5 30B and Muse Glimmer 1.0 30B (`52` layers, `hidden_size=6656`, `intermediate_size=19968`, `vocab_size=202048`, `32` Q heads / `2` KV heads x `128`, repeating `[sliding(2048, RoPE 500k), sliding, sliding, full(NoPE)]`, gated attention, Gemma-2 double centered norms, BF16 vision tower, and official DFlash-2 drafter).

## Capabilities

- **KTQ trunk linears:** Serves all eight dense linears per layer (`q_proj`, `gate_proj`, `k_proj`, `v_proj`, `o_proj`, stacked `mlp.gate_proj|up_proj`, and `mlp.down_proj`) through `ktqi_dense` (`common/ktq_arch/ktq_dense_op.h`) at any 1/8-bit rate on codebook `mad`. Uses producer-fused `KtqAq` activation quantization and automatic `int8_verify` up to `5.1` bpw (`ktq_kernel_opts.h`). Supports per-linear fallback to stock rotated int8 (`i8a8h` via `KtqI8In`) or BF16 in mixed containers.
- **Exact Muse Glimmer 1.5 text math:** Preserves the weightless embedding RMSNorm (`1e-5`), four Gemma-2 centered RMSNorms per layer (`1e-5` pre / `1e-8` post), weightless Q/K RMSNorms with `qk_scale_factor=3.87`, sigmoid output gate (`self_attn.gate_proj`), alternating `[sliding(2048, RoPE 500k), sliding, sliding, full(NoPE)]`, plain final RMSNorm carrying `output_multiplier`, `final_logit_softcapping=20.0`, `bf16` and `i8` KV cache, and `chain_pays = RAD_CHAIN_ALWAYS`.
- **RDNA 4 fusions and prefill optimizations:** Wires optional `libr4d_museglimmer` ops (`muse_rope_table`, wave-packed `muse_qk_norm_rope_kv`, chained `muse_attn_paged_gate`, `--draft-tree` `muse_attn_paged_gate_tree` / `attn_paged_qrow_tree`, vectorized `muse_sandwich_norm`, and TP2 P2P / `_host` `muse_ar_sandwich_norm`), FV-A3 last-layer non-output prefill elision (`RADIANCE_MUSE_FVA3`), and 2-lane TP prefill AR/GEMM overlap (`RADIANCE_MUSE_PREFILL_PIPE`).
- **Tensor parallelism (TP1 / TP2 / TP4):** Row-shards `q`, `gate`, `k`, `v`, and stacked `ffn_gate_up`; column-shards `attn_output` and `ffn_down`. When `world > n_head_kv_all` (for example TP4 over `2` KV heads), the plugin replicates each KV head across rank pairs via `decl_ktq_weight_span` and `rad_kv_group_head_span`.
- **Hybrid vocabulary edges:** Supports plain BF16 (`embed_lookup`), host-table (`KtqHostTable` `i8` or `ktq_hpack`), `embed_ktqi`, and `embed_tq` token embeddings (with exact TP > 1 media scatter semantics). Supports BF16, stock `i8`, or `ktqi` `lm_head` (including R16 span `all_gather` and `ktqi_rerank`).
- **Complete BF16 vision tower:** Keeps the full 50-layer BF16 InternViT-shaped vision tower (`rad_block_museglimmer_vision_ktq.h`). Supports Muse Glimmer 1.5 `use_ij_pos_encoding=true` and `video_compression_ratio=4` using stock `pixtral_merge` and `pool_cols` ops (2x2 spatial average pooling in f32, zero extra kernel ops). Handles both per-pass `RAD_MM_IMAGE` / `RAD_MM_VIDEO` masks and legacy combined-mask image passes.
- **Speculation and chat format:** Supports Muse Glimmer 1.5's official DFlash-2 drafter (`DFlash2DraftModel` via `rad_block_dflash2_ktq.h`, `target_layer_ids=[1, 13, 25, 37, 49]`, `--draft-tree` 16-node tree verify, row-sharded rotated int8 `dflash.fc.weight`, raw embed input, unscaled draft logits) and DFlash-1 fallback for 1.0 compatibility. Shares `arch/museglimmer/rad_museglimmer_chat.h` (`RAD_CHAT_ARGS_MUSE` strict multi-channel ATEM parser, resolving upstream `#1433`/`#1473` leaks).
- **Omni HATS/CAST v3+:** Supports `HcProject`, `HcCastRoute`, and `HcCastAdd` (`control_vector_ok = 1`), disabling inter-layer sandwich fusions, FV-A3 elision, and 2-lane TP prefill overlap whenever steering is active.

## Upstream Reference

`museglimmer_ktq.cpp` and `rad_block_museglimmer_vision_ktq.h` derive from upstream `keptn42/radiance-ktq` (`ktq-2.11.0-r0.7.2`, commit `c4ce448`) and upstream Radiance `arch/museglimmer`. Chat formatting is shared directly with `arch/museglimmer/rad_museglimmer_chat.h`.

## Build and Test

```bash
cmake -S . -B build-museglimmer-ktq -G Ninja \
  -DCMAKE_PREFIX_PATH=<radiance-v2.11.0-sdk> \
  -DKTQ_BUILD_HIP=OFF
cmake --build build-museglimmer-ktq --target museglimmer_ktq museglimmer_ktq_test museglimmer_ktq_claim_test -j
ctest --test-dir build-museglimmer-ktq -R '^museglimmer_ktq' -L host --output-on-failure
```

## See Also

- [Serving Examples](../../examples/README.md) | [Glossary](../../docs/GLOSSARY.md) | [Environment](../../docs/ENVIRONMENT.md) | [Build Guide](../../docs/BUILD.md)
