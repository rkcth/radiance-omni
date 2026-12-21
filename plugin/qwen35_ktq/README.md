# qwen35_ktq

Output plugin: `architectures/qwen35_ktq.so` (Plugin ABI 52, stock Radiance `v2.11.0`).

Multi-claim KTQ architecture plugin (`mad` codebook) for Qwen 3.5 / 3.6 / 3.8 dense models and legacy Qwen 3.5 / Ornith 1.5 routed MoE models:

- `("qwen35", "ktq")` / `("qwen35", "exl3")`: Qwen 3.5 / 3.6 / 3.8 dense (`27B`, `9B`) and Ornith 1.5 `9B` (Tier 1 First Citizen).
- `("qwen35moe", "ktq")` / `("qwen35moe", "exl3")`: Qwen 3.5 MoE and Ornith 1.5 `35B-A3B` / `122B` (Maintenance / Legacy).

This plugin declares the model graph, weight map, and step ops. It runs linear projections via `ktqi_dense`, routed experts via `moe_ktq_*`, and trellis token tables via `embed_ktqi` in `kernels/ktqi.so`.

## Dense Claim (`qwen35`)

- **Trunk:** Gated attention layers (`bf16`, `i8`, `i4r`, and `i6r` KV cache), Gated DeltaNet (GDN) linear-attention layers (`state_f16_ok = 1`, `ckpt_snap_ok = 1`), gated MLP, RMSNorm, and RoPE (`rad_block_attn_gated_ktq.h`, `rad_block_gdn_ktq.h`, `rad_block_mlp_ktq.h`).
- **KTQ linears:** Serves every KTQ weight at any 1/8-bit rate with codebook `mad` and the activation mode recorded in `ktq.act.<weight>` (`f16`, `a8t`, `a8g<N>`). Unknown modes fail load by name (`ktq_dense_op.h`). V1/V2 containers are not served.
- **Stock int8 records:** Trunk weights stored as Radiance rotated int8 (`i8*bf16[1x128]/fwht128`, or IQ8R) run per tensor through stock `gemm_nt_q` (`i8a8h`). A shared-input group (attention `qg / k / v`; GDN `qkv / z`, plus fused `ab`) must be all int8 or all non-int8 so `had_quant_act_i8g` (`KtqI8In` in `ktq_dense_op.h`) quantizes the shared input once; mixed groups fail load by name. `attn_output`, `ssm_out`, `ffn_gate_up`, and `ffn_down` select int8 independently. `output.weight` refuses int8. Stock `rad-convert` writes these records with recipe rules such as `blk.*.ffn_down.weight rtn codes=i8 group=128 scale=bf16 transform=fwht128 clamp=sym rule=search` (or `gptq` with `dyn=1 calib=<dir>`); keep `attn_qg / attn_k / attn_v` together, keep `ssm_qkv / ssm_z` together, and keep `ssm_a / ssm_b` as plain `cast bf16`.
- **Token embedding and head:** Serves `token_embd.weight` as a KTQ trellis table (`embed_ktqi`, natural or R16 rows), a table-quantized `fwht128` table (`embed_tq`), or plain BF16. Serves `output.weight` in R16 row order (replicated across ranks) or natural order (row-sharded), and rescores DFlash2 candidates via `ktqi_rerank` across TP1, TP2, and TP4.
- **Speculation and media:** Supports native MTP, DFlash (`rad_block_dflash1_ktq.h`), and DFlash2 (with `tree_pays = 1` on dense models), plus the BF16 vision/video tower.
- **Fusions and engine contracts:** Fuses small decode ops (`ktq_fuse.h`: `addnorm`, `gdn`, `qk`, `gate`), drives `ktqi_actq` down into the decode band for MAD GEMV, and sets `chain_pays = RAD_CHAIN_ALWAYS`, `shape_probe_ok = 1`, `control_vector_ok = 1`, and `RAD_ARCH_MULTI_INSTANCE`.
- **Tensor parallelism (TP2 / TP4):** Row-shards `q|k|v`, `z`, `gate|up`, and `qg`, and column-shards `o`, `ssm_out`, and `down` (with one `all_reduce` per column-parallel output). Keeps fused `ssm_ab` and R16 `output.weight` replicated on every rank. When media is active at TP2/TP4, ranks `> 0` zero non-media rows before all-reducing scattered media embeddings.

## Routed Claim (`qwen35moe`, Maintenance / Legacy)

Compiled from the same `qwen35_ktq.cpp` source (`QWEN35_KTQ_MOE`) inside `qwen35_ktq.so`:

- **Routed and shared experts:** Runs KTQ routed experts through `MoeQKTQ` (`moe_ktq_gate_up` / `moe_ktq_down`) and serves the shared expert in plain BF16 or KTQ.
- **Tensor parallelism:** Width-shards every expert when `moe_intermediate_size % (128 * world) == 0` (unless `RADIANCE_EXPERTS_WHOLE=1`), or assigns contiguous whole experts per rank (`n_expert / world` even) otherwise. Replicates KV projections via `rad_weight_shard_span` when `world > num_key_value_heads`.
- **Speculation and media:** Supports native MTP (with its own routed leg), DFlash/DFlash2 (`tree_pays = 0` by default on MoE; explicit `--draft-tree` still enables tree verification), and the BF16 vision tower.
- **Refusals:** Refuses dense containers on the MoE claim, plain BF16 routed experts, uneven expert splits, and non-128-aligned shared widths by name.

## Files

- `qwen35_ktq_plugin.cpp`: Multi-claim ABI 52 entry points for `qwen35` and `qwen35moe` (`ktq` + legacy `exl3`).
- `qwen35_ktq.cpp`: Weight map, graph declaration, and step execution (compiled twice for dense and routed claims).
- `rad_block_attn_gated_ktq.h`, `rad_block_gdn_ktq.h`, `rad_block_mtp_ktq.h`, `rad_block_dflash1_ktq.h`: Architecture-specific blocks.
- Shared helpers in `common/ktq_arch/`: `ktq_dense_op.h`, `ktq_fuse.h`, `rad_block_mlp_ktq.h`, `ktqi_moe_bank.h`, and `rad_block_moe_q_ktq.h`.

## Build and Test

```bash
cmake -S . -B build-qwen35 -G Ninja \
  -DCMAKE_PREFIX_PATH=<radiance-v2.11.0-sdk> \
  -DKTQ_BUILD_HIP=OFF
cmake --build build-qwen35 --target qwen35_ktq qwen35_ktq_test qwen35_ktq_claim_test -j
ctest --test-dir build-qwen35 -R '^qwen35_ktq' -L host --output-on-failure
```

The host suite runs `qwen35_ktq_test` (dense and routed graph declaration, TP2/TP4 sharding, step lint, and named refusals) and `qwen35_ktq_claim_test` (`dlopen(RTLD_NOW)` ABI verification).

## See Also

- [Serving Examples](../../examples/README.md) | [Glossary](../../docs/GLOSSARY.md) | [Environment](../../docs/ENVIRONMENT.md) | [Build Guide](../../docs/BUILD.md)
