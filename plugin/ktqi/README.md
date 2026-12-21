# ktqi

Output plugin: `kernels/ktqi.so` (Plugin ABI 52, stock Radiance `v2.11.0`, dense interface version `10` in `common/ktqimport/include/ktqi_abi.h`, MoE interface version `7` in `common/ktqimport/include/ktqi_moe_abi.h`).

Codebook: **mad** (computed 16-bit hash codebook on the int8 grid, no lookup table).

`ktqi.so` is the RDNA 4 (`gfx12`) kernel plugin for KTQ (Knapsack Trellis Quant) weights, with dual-read compatibility for legacy `exl3i` containers. It decodes trellis-coded weights in 1/8-bit steps (`K = m / 16`, from `0.125` to `8.0` bits per weight) on the GPU inside the GEMM and MoE kernels. Device code targets `gfx12` (`gfx1201`, `gfx1200`, or `gfx12-generic`; the loader prefers an exact-chip object first). Host code and host unit tests build and run without a GPU.

## Exported Ops and Kernel Rows

`ktqi.so` exports **12 op schemas** and **20 kernel rows** (`12` device rows, `1` host serving row, and `7` host reference rows).

### Dense, Activation Quantization, Rerank, and Embeddings

| Kernel Row | Op | Domain | Role |
|---|---|---|---|
| `ktqi_gemm_nt` | `ktqi_dense` | device | FP16 WMMA linear. Runs single-pass below 512 rows and two-pass prefill (`T2`) from 512 rows upward. Uses `JOIN` (3 loads/tile for `K1.125..K3.875`) and `JOIN3` (5 loads/tile for `K5.375..K7.875`). |
| `ktqi_gemm_nt_a8` | `ktqi_dense` | device | A8 path (`a8t`, `a8g128`, `a8g256`, `a8g512`, `a8g1024`) from 129 real rows: quantizes activations to int8 once (`ktqi_actq`), decodes trellis tiles per column chunk into int8 (`wdec8`), and runs Radiance's i8a8 GEMM. Below 129 rows, falls back to `ktqi_gemm_nt` or `nt_pass_i8` (`int8_verify`). For `mad` + `a8g128` at 1 to 8 rows, runs the 8 KiB LDS byte-sum GEMV (`ktqi_mad.hip.h`) with `JOIN3` and KS slab split. |
| `ktqi_actq` | `ktqi_actq` | device | Shared A8 activation quantizer (interface version 10) for up to 6 consumers of one input `x`. Supports optional pre-stages (`rmsnorm`, `silu_mul`, `gelu_mul`, `mul`, `sigmoid_mul`, `swiglu_clamped`, Gemma 4 sandwich norm), residual add, and `psplit` TP2+ head split. |
| `ktqi_rerank` | `ktqi_rerank` | device | Rescores drafter candidate logits (up to 256 per row) against a KTQ `lm_head` (`output.weight`) across TP1, TP2, and TP4 (`vocab_off`). |
| `embed_ktqi_gather` / `ref_embed_ktqi` | `embed_ktqi` | device / host | Gathers token embeddings from a KTQ trellis table (natural or R16 row order). |
| `embed_tq_gather` / `ref_embed_tq` | `embed_tq` | device / host | Gathers token embeddings from a table-quantized `fwht128` table. |
| `host_embed_lookup_packed` | `embed_lookup_packed` | host | Serves per-row lossless Huffman packed host lookup tables (`ktq_hpack`: `i8`/`fp8_e4m3` + scale or bit-exact `bf16`) with zero VRAM. |

- **INT8 VERIFY (`int8_verify`):** Selected per model by the architecture plugin (`common/ktq_arch/ktq_kernel_opts.h`). When enabled on `mad` + `a8g128` launches of 17 to 128 rows (speculative verify and short prefill), `ktqi_dense` runs `nt_pass_i8` (int8 WMMA over `ktqi_actq` planes from 17 rows upward) instead of the FP16 row (`qwen4_ktq` and `bailing_ktq` default to `on`; `qwen35_ktq`, `gemma4_ktq`, `ricursive_ktq`, and `nemotron35_embed_ktq` enable it automatically up to `5.10 bpw`; other plugins default to `off`).
- **Codebook and activation validation:** Only codebook `mad` is accepted; any other codebook fails load by name (`RAD_E_DTYPE` / `RAD_E_FORMAT`). Per-weight activation modes come from `ktq.act.<weight>` (`common/ktqimport/include/ktq_act.h`: `f16`, `a8t`, `a8g<N>` with `N` a multiple of 128); unknown values are refused. `rows.c` enforces `K >= 128`, `N >= 128` (`N >= 256` on `gate_up`), 16-byte AQ width padding, and 2 GiB `buffer_rsrc` bounds.
- **Not in this plugin:** The int4-activation (A4) path and V1/V2 FP16 kernels.

### Routed MoE (`moe_ktq_*`)

The routed MoE ops read the same KTQ weight records (`suh`, `suh.1`, `svh`) and fractional rates as trunk linears. The contract lives in `common/ktqimport/include/ktqi_moe_abi.h` (interface version 7): `sorted_tok` and `expert_offset` routing, parity-class weight tables (2-class and 4-class `_mod4`), `h_rot`, `dtype` rate strings (`ktqi_rate_parse`), `codebook = mad`, `a_rot = 0`, and `bi = xring = 0`.

| Kernel Row | Op | Domain | Role |
|---|---|---|---|
| `ktqi_moe_gate_up` | `moe_ktq_gate_up` | device | Units pass plus workgroups per `(unit, 128 output columns)`: gathers rows, rotates by `suh`/`suh.1`, decodes gate and up in registers, runs `silu` or `gelu_tanh` (`glu`, optional `limit`), and optionally rotates by down's `suh` (`h_rot = 1`). |
| `ktqi_moe_up` | `moe_ktq_up` | device | Ungated routed projection (`relu2`, used by `nemotronh_ktq` and `nemochonk_ktq`): single weight plane without `suh.1`, optional `h_rot = 1`. |
| `ktqi_moe_down` | `moe_ktq_down` | device | Down projection over sorted `h` rows (read directly when `h_rot = 1`), writing BF16 `y`. |
| `ktqi_moe_gate_up_mod4` / `ktqi_moe_down_mod4` | `moe_ktq_gate_up4` / `moe_ktq_down4` | device | 4-class parity-table variants for 4-way ETP expert layouts. |
| `ktqi_moe_down_gather` | `moe_ktq_down_gather` | device | Fused prefill down projection plus deterministic int32 scatter-gather (scales accumulator limit to `65535.0f / top_k` for `top_k > 8`). Prefill-only (`rad_kernel_chain == 0`). |
| `ref_moe_ktqi_gate_up`, `ref_moe_ktqi_down`, `ref_moe_ktqi_up`, `ref_moe_ktqi_gate_up_mod4`, `ref_moe_ktqi_down_mod4` | matching ops | host | Bit-exact host references (`moe_ref.c`) against the C99 oracle decoder. |

Key MoE behaviors:

- **Automatic dispatch (`moe_auto_pick`):** Selects `f16` (FP16 WMMA), `dot` (`sudot4` byte-sum `dot_run`), or `i8` (`wmma_i32_16x16x16_iu8`, `DBUF = true` including `MT = 1`) from `(W_moe, hidden, T, n_expert, is_prefill)` independent of `gate_up` and rate `m`. This keeps `gate_up`/`up` and `down` matched on mixed-rate layers.
  - Narrow experts with large hidden (`W_moe <= 512 && hidden >= 2560`): `F16` below `T = 96`, `I8` from `T >= 96`.
  - Other shapes: on decode (`rw == 16`) with `T <= KTQI_MOE_DOT_ROWS * n_expert`, uses `F16` (`W_moe <= 512`) or `AUTO` (`W_moe > 512`). On prefill (`rw > 16`) or higher density, uses `I8` from `T >= 128` (`W_moe < 1024`) or `T >= 512` (`W_moe >= 1024`), and `F16` below.
- **Density-aware prefill and wide I8 tiles:** `ktqi_moe_rw_for_exp()` keeps `rw = 16` for `n_expert >= 128` when average rows per expert is at most 2 (`T <= 2 * n_expert`, capped at 256 tokens). Prefill `I8` uses wide `rw = 64` tiles when `T >= moe-i8-wide-mult * n_expert` (default `16`), and switches `down` / `down_gather` to `BM = 128` (`rw = 128`, `NPW = 1`, `MT = 8`, unchained) when `K >= 1024` and `T >= KTQI_MOE_BM128_MULT * n_expert` (default `64`).
- **Shared-`suh` prefill fast path (`moe-shared-suh`):** Detects bitwise-equal `suh`/`suh1` across routed experts on I8 prefill (with a host seqlock mirror to skip the unused kernel launch), rotating and quantizing input rows once per token.
- **Smooth decode K-split:** Keeps `ksn = 8` for `base_wgs <= 48` (`K >= 2560`), smooths `49..96 -> ksn = 4` and `97..128 -> ksn = 2`, and enables narrow-`N` (`N <= 1024`, `K >= 1024`) and sparse EP (`n_expert <= 32`, `K >= 768`) `moe_ktq_down` decode K-split.
- **Units and numerics:** `ktqi_moe_units_kernel` clamps `expert_offset` to `[0, T]`, turns active expert runs into `(expert, row range)` units, and zeros unowned rows. Against the host reference, `ktqi_moe` bounds `h` within `max |ref| / 256` and `y` within one BF16 ulp (`max |ref| / 128`).
- **Tensor parallelism and shared wiring:** `common/ktq_arch/ktqi_moe_bank.h` and `common/ktq_arch/rad_block_moe_q_ktq.h` (`MoeQKTQ`) drive the routed KTQ MoE plugins (`qwen35_ktq`, `qwen4_ktq`, `gemma4_ktq`, `bailing_ktq`, `nemotronh_ktq`, `nemochonk_ktq`, `hyv4flash_ktq`, `deepseek41_ktq`). They default to width-sharded TP when `moe_intermediate_size % (128 * world) == 0` and fall back to whole-expert EP otherwise (or when `RADIANCE_EXPERTS_WHOLE=1`), with `SideOps` overlap and optional protected BF16 outlier experts.
- **Not in this plugin:** `a_rot = 1`, fused `moe_ktq_gate_up_down`, persistent counter launches, and nonzero `bi`/`xring` (refused at parse/launch).

## Plugin Options (ABI 52)

`ktqi.so` exports `rad_plugin_option_count` and `rad_plugin_option_at` (`rows.c`) so MoE tuning options can be configured per model in YAML under `plugin-options:` instead of process-global environment variables. Every option defaults to `auto` (or `16` for `moe-i8-wide-mult`) and falls back to the corresponding environment variable when unset.

| Option | Type | Default | Values | Env Fallback | Description |
|---|---|---|---|---|---|
| `moe-mode` | enum | `auto` | `auto`, `f16`, `dot`, `i8` | `KTQI_MOE_MODE` | Override MoE matmul backend (`auto` uses `moe_auto_pick`). |
| `moe-h-a8` | enum | `auto` | `auto`, `on`, `off` | `KTQI_MOE_H_A8` | Experimental opt-in: fuse compact `a8g128` quantization into `gate_up`/`up` `h_rot = 1` epilogue so `down` / `down_gather` skips `moe_prep` when producer resolves to `AUTO` or `I8`. Off-contract for `f16` consumers of `h`. |
| `moe-i8-wide-mult` | int | `16` | `0..1024` | `KTQI_MOE_I8_WIDE` | Enable wide `rw = 64` prefill `I8` tiles at `T >= mult * n_expert` (`0` disables). |
| `moe-ksn` | enum | `auto` | `auto`, `1`, `2`, `4`, `8` | `KTQI_MOE_KSN` | Force MoE decode K-split slice count (`1` disables K-split). |
| `moe-shared-suh` | enum | `auto` | `auto`, `on`, `off` | `KTQI_MOE_SHARED_SUH` | Auto-detect layer-shared `suh == suh1` on MoE I8 prefill. |

Additional process-level tuning env vars: `KTQI_MOE_FORM=decode|prefill` (legacy alias `EXL3I_MOE_FORM`) forces decode or prefill unit form for tests and benchmarks; `KTQI_MOE_BM128_MULT=N` (default `64`, `0` disables) controls the `BM = 128` I8 down prefill threshold. See [docs/ENVIRONMENT.md](../../docs/ENVIRONMENT.md) for the complete table.

## Kernel Chaining and Load Guard (ABI 52)

- **Kernel chaining (`rad_kernel_chain`):** Returns `2` for 11 of the 12 device rows (`0` for prefill-only `ktqi_moe_down_gather`, the host serving row `host_embed_lookup_packed`, and all 7 host reference rows). Decode and verify paths (`M <= 64`) use `r4dchain` wrappers, wave-uniform buffer descriptors (`ktqi_uniform_ptr`), and `TH_LOAD_NT` non-temporal loads for streaming MoE weights. Prefill paths (`M > 64`, T2, A8) run unchained.
- **Load guard (`rad_plugin_open`):** Checks `/sys/class/kfd/kfd/topology/nodes/*/properties` at load time. Loads normally (`RAD_OK`) when no KFD GPU node exists (CPU-only tools) or when at least one `gfx12` node (`gfx_target_version` in `120000..129999`) is present. Refuses load with `RAD_E_UNSUPPORTED` when KFD lists only non-`gfx12` GPUs.

## Adding a New Codebook

Both host and device paths isolate codebook decoding to one point:

1. **`common/ktqimport/common/ktqi_decode.{h,c}`:** Add `KTQI_CB_<NAME>`, register its name in `ktqi_codebook_name` and `ktqi_codebook_from_name`, and implement `ktqi_codebook_value(state, cb)` returning the FP16 bits for a 16-bit trellis state.
2. **`plugins/ktqi/ktqi_rate.hip.h`:** Add the codebook arm to `ktqi_fin16<CB>` / `ktqi_hash4<CB>` (state extraction, lane plans, and fractional rates are codebook-free).
3. **Dispatch and registration:** Add `ktqi_moe_<name>_{int,frac}.hip` exporting `ktqi_launch_moe_<name>`, wire the switch case in `moe.c`, and allow `<name>` in `RAD_CIN("codebook", ...)` in `rows.c`.

`tests/ktqi_gpu_test.hip` section A checks the device decode policy bit-for-bit against the C99 oracle across all 64 rates.

## Files

- `rows.c`: Op schemas, kernel rows, ABI 52 `plugin-options:`, `rad_plugin_open()`, and shape/constraint checks.
- `nt.c`: Host dispatch, scratch sizing, and weight layout hooks for `ktqi_gemm_nt` and `ktqi_gemm_nt_a8`.
- `ktqi_nt.hip.h`, `ktqi_nt_mad_int.hip`, `ktqi_nt_mad_frac.hip`, `ktqi_rate.hip.h`, `ktqi_plan*.h`: Dense WMMA kernels and rate decode policies.
- `ktqi_a8*.hip`, `ktqi_8a8.hip.h`, `ktqi_a8.h`, `ktqi_a8_dev.h`, `ktqi_mad.hip.h`: A8 activation quantization, wdec8, and 8 KiB LDS byte-sum MAD GEMV.
- `ktqi_rerank.hip`, `rerank.c`, `rerank_ref.c`: Candidate logit reranking and host reference.
- `embed_ktqi.*`, `embed_tq.*`, `embed_packed.*`: Trellis, table-quantized, and Huffman-packed host token embedding gathers.
- `moe.c`, `moe_ref.c`, `ktqi_moe.hip.h`, `ktqi_moe_mad_int.hip`, `ktqi_moe_mad_frac.hip`, `ktqi_moe_dev.h`, `ktqi_moe.h`: Routed MoE host dispatch, host references, and device kernels.
- `common/ktqimport/common/ktqi_decode.c` and `common/ktqimport/include/ktqi_encoding.h`: C99 bit-exact reference oracle and encoding tags (`<codebook>/h128/k<rate>`, optional `/r16`).

## Build and Test

```bash
cmake -S . -B build-ktqi -G Ninja -DCMAKE_PREFIX_PATH=<radiance-v2.11.0-sdk>
cmake --build build-ktqi -j --target ktqi
```

When HIP and a `gfx12` target (`gfx1201`, `gfx1200`, or `gfx12-generic`) are available, `ktqi.so` and the GPU tests build. Without HIP, the host tests still build and run. Pass `-DKTQI_BUILD_ID=<id>` to override the reported build ID. `cmake --install build-ktqi` installs `${RAD_PLUGIN_INSTALL_HOME}/kernels/ktqi.so`.

- **Host CTests (no GPU):** `ctest --test-dir build-ktqi -L host --output-on-failure` runs `ktqi_plan_test`, `ktqi_plan_tab_test`, `ktqi_slot_test`, `ktqi_twopass_host_test`, `ktqi_rerank_host_test`, `embed_ktqi_test`, `embed_packed_test`, `ktqi_moe_host_test`, `ktqi_moe_schema_test`, and `ktqi_moe_cohort_arch_test`.
- **GPU CTests (`gfx12` GPU):** `ctest --test-dir build-ktqi -L gpu --output-on-failure` runs `ktqi_gpu_test`, `ktqi_twopass`, `ktqi_twopass_nofuse`, `ktqi_ks`, `ktqi_r16`, `ktqi_aq`, `ktqi_rerank`, `embed_ktqi_gpu_test`, and `ktqi_moe`.
- **Audits:** Run `python3 tools/spill_audit_oot.py --check --check-scratch --check-waterfall <build>/radiance_home/kernels/ktqi.so` and `python3 tools/chain_scalar_audit_oot.py <build> <out-dir> --check`.
- **Microbench drivers:** `bench_twopass <path/to/ktqi.so> --rate 4 --codebook mad --modes f16,a8,a8x,phases` and `test_moe <path/to/ktqi.so> --bench`.

Device tests and benchmarks can force internal dispatch paths through `ktqi_pin.h` (`ktqi_test_pin` via `dlsym`). A served engine never sets test pins.

## See Also

- [Glossary (`docs/GLOSSARY.md`)](../../docs/GLOSSARY.md) | [Environment (`docs/ENVIRONMENT.md`)](../../docs/ENVIRONMENT.md) | [Build Guide (`docs/BUILD.md`)](../../docs/BUILD.md)
