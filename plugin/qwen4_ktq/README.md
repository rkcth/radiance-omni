# qwen4_ktq

Output plugin: `architectures/qwen4_ktq.so` (Plugin ABI 52, stock Radiance `v2.11.0`).

Multi-claim KTQ architecture plugin for the Qwen 4 family. Registers canonical `ktq` claims and legacy `exl3` compatibility claims:

- `("qwen4moe", "ktq")` / `("qwen4moe", "exl3")`: `model_type: "qwen4_moe"` (`Qwen/Qwen4-35B-A3B`, Tier 1 First Citizen).
- `("qwen4exp", "ktq")` / `("qwen4exp", "exl3")`: `model_type: "qwen4_exp"` (Qwen3.8-Flash-Next and Qwen4-35B-A3B-1118, Tier 4 WIP).
- `("qwen4", "ktq")` / `("qwen4", "exl3")`: `model_type: "qwen4"` (Qwen4 dense, Tier 4 WIP).

## Architecture Coverage

- **Hybrid decoder:** Gated DeltaNet (`linear_attention`, `output_gate_type` in `{"sigmoid", "silu"}`) interleaved with gated GQA and optional QSA sparse block selection (`full_attention`, `qwen_sparse_attention`, or `indexed_attention`). Supports `bf16`, `i8`, `i4r`, and `i6r` KV cache quantization, `--prefill-span`, `state_f16_ok = 1` (`--state-cache-dtype f16`), `kv_stream_ok = 1` (`--kv-resident`), `ckpt_snap_ok = 1` (`--prefill-tail-snapshot`), `control_vector_ok = 1`, `shape_probe_ok = 1`, `chain_pays = RAD_CHAIN_ALWAYS`, and `RAD_ARCH_MULTI_INSTANCE`.
- **Wide GatedResidual (HyperConn):** `hc_count` parallel residual streams, low-rank read mixer (`hc_lowrank`), per-stream inject write with fused TP all-reduce, and final `hyper_connection_mixer`. HyperConn emits BF16 directly (`quant = 0`) for KTQ projections.
- **Per-Layer Embedding (PLE, MoE builds only):** Supports zero, one, or multiple 1-indexed `ple_layer_ids` on `linear_attention` layers, in BF16 (`38.15 GiB`), lossless FP8 E4M3 (`19.07 GiB`), or 4-bit per-group affine (`embed_lookup_planes`, `~10.7 GiB` host RAM and `.rad` size). Dense `qwen4` rejects PLE tables.
- **QSA indexer:** Supports `indexer_head_dim` 128 and 256, `indexer_n_heads` up to 16 (covered by both stock `v2.11.0` `libr4d.so` and Wave32 WMMA `qsa_score_bf16_h16` in `libr4d_qwen4moe.so`), `indexer_kv_heads = 1`, `indexer_compress_ratio = 4`, and exactness switching at `indexer_budget + indexer_compress_ratio - 1`.
- **Feed-forward:**
  - Routed MoE (`MoeQKTQ`) for `qwen4moe` and `qwen4exp`: width-sharded TP when `moe_intermediate_size % (128 * world) == 0` (unless `RADIANCE_EXPERTS_WHOLE=1`), whole-expert EP when `num_experts % world == 0`.
  - Dense SwiGLU MLP (`MlpHcKTQ`) for `qwen4`: stacked KTQ or BF16 `gate_proj | up_proj` and `down_proj` with optional fused `silu_mul` activation quantization (`KtqAq`) and fused TP all-reduce in `HyperConn::write`.
- **Multimodal and speculation:** Preserves the 27-block BF16 vision/video tower (`VisionTower`, M-RoPE) and supports both the 1-layer QSA MTP draft head (`MtpHcKTQ` / `MtpHcDenseKTQ`) and DFlash2 block-diffusion drafters (`Dflash2` tapping `layers[id + 1].hc_mix.read_pieces` with `ktqi_rerank` at TP1/TP2/TP4, for example `RadixArk/Qwen4-35B-A3B-Dflash2`).

## Conversion Notes (`Qwen/Qwen4-35B-A3B`)

`Qwen/Qwen4-35B-A3B` ships `tiktoken.model` at the repository root and places the Hugging Face compatible tokenizer and Jinja template under `tokenizer-compat/`. Pass both paths explicitly to `rad-convert`:

```bash
rad-convert <checkpoint> \
  --recipe plugins/ktquant/recipes/qwen4-35b-a3b-ktq.recipe \
  --tokenizer <checkpoint>/tokenizer-compat/tokenizer.json \
  --chat-template <checkpoint>/tokenizer-compat/chat_template.jinja \
  --set quantization_config.quant_method=ktq \
  -o qwen4-35b-a3b-ktq.rad
```

- **DFlash2 recipe:** Pass `--draft-model <dflash2-checkpoint>` with `plugins/ktquant/recipes/qwen4-35b-a3b-ktq-df2.recipe` (and optionally `--reuse <existing.rad>` to copy trunk, PLE, and vision weights without re-quantizing).
- **Hybrid recipe:** Use `plugins/ktquant/recipes/qwen4-35b-a3b-ktq-hybrid-df2.recipe` for KTQ (`mad`) routed experts paired with rotated `i8` (`fwht128`) dense trunk and DFlash2 layers, unrotated `i8` `output.weight` for direct stock `logit_rerank`, 100% BF16 HyperConn, FP8 E4M3 PLE, and BF16 vision.

## Serving Notes (`Qwen/Qwen4-35B-A3B`)

See [`examples/qwen4-35b-a3b-tp2.yaml`](../../examples/qwen4-35b-a3b-tp2.yaml) for a ready-to-use serving config:

- **Kernel order:** Prepend `libr4d_qwen4_prefill,libr4d_qwen4moe` ahead of stock `libr4d` (`"libr4d_qwen4_prefill,libr4d_qwen4moe,libr4d,libgeneric,libavx,ktqi,spechub"`). `libr4d_qwen4_prefill.so` accelerates long-context sparse QSA prefill (`BQ=2`/`BQ=4`), `libr4d_qwen4moe.so` adds Wave32 WMMA 16-head QSA score, chained TP1/TP2 BF16-HC MoE-gather/AR junctions, f32-logit router ops, and opt-in `f32-residual` HyperConn/PLE/gather kernels, and stock `v2.11.0` `libr4d.so` and `libgeneric.so` serve base QSA, `qsa_work_bkey_tail`, DFlash2 fused convs, and `hc_write`/`hc_read`/`hc_write_read`.
- **Opt-in `f32` residual stream (`f32-residual`):** Off by default. Enable per model via ABI 52 YAML `plugin-options: { qwen4_ktq: { f32-residual: on } }` (or `RADIANCE_Q4_F32_RESID=1` when `auto`; requires `libr4d_qwen4moe.so` and BF16 HyperConn mixing weights). Keeps the wide HyperConn residual stream `h` and write gains `inj` in `f32` across `qwen4moe`, `qwen4exp`, and dense `qwen4` (TP1/TP2/TP4, PLE, DFlash2, and native MTP via one-time `f32 -> bf16` narrowing at MTP entry) with deterministic `M`-independent prefill and zero chunk-size drift. Refuses cleanly with FP8 HyperConn mix weights or control vectors.
- **PLE table placement:** FP8 E4M3 (`19.07 GiB`) and 4-bit per-group affine (`~10.7 GiB`) PLE tables stay resident in pinned host RAM (`ngram-placement: ram`) with zero disk page faults. For BF16 PLE containers (`38.15 GiB`) on hosts with limited pinned RAM, switch to `ngram-placement: disk`.
- **DFlash2 layer replication (`RADIANCE_DF2_REPL`) and short-block drafting (`draft-short-from`):** On multi-GPU runs (`world > 1`) with `n_embd <= 2048`, DFlash2 drafter layers replicate across ranks by default to eliminate per-layer all-reduces. Set `RADIANCE_DF2_REPL=0` to shard drafter layers instead. Use `draft-short-from: 4` to shorten the draft block under `c >= 4` concurrency.
- **Memory options:** Pass `state-cache-dtype: f16` to halve GDN state VRAM vs `f32`, and `kv-resident` / `kv-host-tokens` to stream cold KV blocks to host RAM up to 1M context.
- **TP wire:** Use `tp-wire: exact` (fuses P2P all-reduce into HyperConn write; faster than `wht6` at `n_embd = 2048`).
- **Opt-in f32 router (`f32-router`):** Off by default. Enable per model via ABI 52 `plugin-options:` (`qwen4_ktq: { f32-router: on }`) or process-wide via `RADIANCE_Q4_F32_ROUTER=1` (when `f32-router` is `auto`). Keeps MoE router logits in `f32` through softmax and top-k selection (avoiding `bf16` logit truncation ties) using stock `gemm_nt_f32` and `libr4d_qwen4moe`'s chained `router_*_f32` kernels while keeping `bf16` routing weights and downstream kernels unchanged.
- **2-bit MTP draft head (`mtp-draft-head-q2`):** Defaults to `on`. Set via ABI 52 `plugin-options: { qwen4_ktq: { mtp-draft-head-q2: auto|on|off } }`. `on` uses the 2-bit MTP draft head when present, `auto` skips it on unreranked multi-GPU layouts (`world > 1` without vocab sharding), and `off` always uses `lm_head`. Native MTP uses flat `ngroup = 1` GemmaRMSNorm matching stock `v2.11.0`.
- **Docker flags:** Pass `--ulimit memlock=-1 --security-opt seccomp=unconfined` so pinned host pools lock cleanly and `libavx` uses `io_uring`.

## Maturity Tier

- **Tier 1 (First Citizen):** `Qwen/Qwen4-35B-A3B` (`qwen4moe`). Verified live on R9700 (`gfx1201`) across TP1, TP2, and TP4 on unmodified stock `stilldeadcode/radiance:2.11.0` with DFlash2, native MTP, FP8 and 4-bit affine PLE, QSA long-context needle, BF16 vision/video, and OpenAI tool calls.
- **Tier 4 (WIP):** `qwen4exp` and `qwen4` (see [Plugin and Model Maturity Policy](../../CONTRIBUTING.md#plugin-and-model-maturity-policy)).

## Build and Test

```bash
cmake -S . -B build-qwen4 -G Ninja \
  -DCMAKE_PREFIX_PATH=<radiance-v2.11.0-sdk> \
  -DKTQ_BUILD_HIP=OFF
cmake --build build-qwen4 --target qwen4_ktq qwen4_ktq_test qwen4_ktq_claim_test libr4d_qwen4moe_host_test -j
ctest --test-dir build-qwen4 -R '^(qwen4_ktq|libr4d_qwen4moe)' -L host --output-on-failure
```

The host suite runs `qwen4_ktq_test`, `qwen4_ktq_claim_test`, and `libr4d_qwen4moe_host_test`.

## See Also

- [`libr4d_qwen4moe`](../libr4d_qwen4moe/README.md) | [`libr4d_qwen4_prefill`](../libr4d_qwen4_prefill/README.md) | [Serving Example](../../examples/qwen4-35b-a3b-tp2.yaml) | [Glossary](../../docs/GLOSSARY.md) | [Environment](../../docs/ENVIRONMENT.md) | [Build Guide](../../docs/BUILD.md)
