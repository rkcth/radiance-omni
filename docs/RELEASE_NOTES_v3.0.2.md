# `radiance-omni` `v3.0.2` Release Notes — EXL3 / KTQ Phase 2 MoE & Quantized Embeddings (AMD RDNA4 + NVIDIA Blackwell `sm_120`)

- **Target Repository:** `github.com/rkcth/radiance-omni`
- **Branch:** `feat/v302-exl3-moe-blackwell` (branched off `origin/feat/v301-exl3-amd-and-blackwell` @ `cd34f0d1`)
- **Upstream Reference:** `keptn42/radiance-ktq` tag `ktq-2.11.0-r0.7.2` (`c4ce448`) on unmodified Radiance Plugin ABI `52u` (`RAD_ABI_VERSION == 52u`)
- **License & Attribution:** Apache-2.0 / MIT SPDX headers preserved across all imported and clean-room files; credits `keptn42`, `Deadcode`, `Hero422`, `Dylan Johnston` (`radiance-exl3`), `Turboderp` (`exllamav3`), `Nunze`, `hazyumps`, `eddie168`, `Sergey7210`, `C_Tamas`, `Code000`, and `rkcth`.

---

## 1. Imported Upstream Contributions & Inline Omni Fixes / Hardening

### Architecture Plugins (Wired with Omni HATS/CAST v3+ & ABI-52 Hardening)

- **`plugin/qwen4_ktq/`** — Imported from `keptn42/radiance-ktq` (`ktq-2.11.0-r0.7.2`, authored by `@keptn42`, `@Hero422`, `@Deadcode`, `@eddie168` (`f32-router` / `f32-residual`), `@Dylan Johnston`):
  - Adds KTQ / EXL3-V3 MoE + QSA + HyperConn serving for `qwen4`, `qwen4exp`, and `qwen4moe` (`Qwen4-35B-A3B` Tier-1 flagship).
  - *Omni fixes & additions:*
    - Wired full **Omni HATS/CAST v3+** hooks (`HcProject`, `HcCastRoute`, `HcCastAdd`, `m.b_proj_on`, `m.b_cast_on`, PID/SoftShield serial tracking aligned to `batch->control_vector != 0`) across every layer, gating fused HyperConn junctions on `!m.b_proj_on && !m.b_cast_on`.
    - Refused opt-in `f32-residual` whenever **any** `ctx->cvec != nullptr` is loaded (preventing silent steering bypass on FP32 residual streams).
    - Removed unknown `ratio` parameter in `plugin/qwen4_ktq/rad_qsa.h` (`qsa_score`) for strict ABI-52 schema compliance.
    - Converted optional HyperConn junction probes (`decl_hc_write_read`, `decl_gather_hc_write`, `decl_gather_hc_write_read`) from `RAD_OP` to `RAD_OP_OPT` with `rad_op_resolved()` checks so Blackwell `libbw` resolves cleanly with **0 device holes**.
- **`plugin/nemochonk_ktq/`** — Imported from `keptn42/radiance-ktq` (`ktq-2.11.0-r0.7.2`, authored by `@keptn42`, `@hazyumps` (`mistrallarge5` GDP/SDSA foundation), `@Hero422`, `@Deadcode`, `@Dylan Johnston`):
  - Adds hybrid KTQ-v1 serving for `NemoChonk` (`M`/`*`/`-`/`E` wide-residual + GDP + SDSA + shortcut-MoE architecture).
  - *Omni fixes & additions:*
    - **Upstream ASan P0 stack-buffer-overflow fix (`plugin/nemochonk_ktq/rad_block_ml5_mtp.h:118,410,418`):** Expanded `dh_shape[4]` / `id_shape[4]` to `[RAD_MAX_RANK]` (`8`), eliminating a real stack overflow caught by GCC ASan+UBSan+LSan in `nemochonk_ktq_test`.
    - **Sublayer-indexed Omni HATS/CAST v3+ wiring (`plugin/nemochonk_ktq/nemochonk_ktq.cpp` & `core/cvec.h`):** Added `residual.wide_residual.num_residuals` to `model_hc_streams()` in `core/cvec.h`; wired `mix_{proj,cast_route,cast_add}` at mixer sublayer `i` and `ffn_{proj,cast_route,cast_add}` at FFN sublayer `ffn_sub = i + 1` (covering both `'-'` dense FFN and `'E'` shortcut-MoE sublayers exactly once with zero duplicates while keeping `j = bl.ffn_at` solely for checkpoint weight stems).
    - Gated `mix_nr_p` (`mix_write -> ffn_read` / next-block / readout fusion), `PackAr3840Desc`, and `ffn_nr_p` on `allow_boundary_fuse = (!m.b_proj_on && !m.b_cast_on)`, and gated dual-lane prefill overlap on `!mix_steered`, ensuring HATS/CAST steering on wide residual `S` is never bypassed.
- **Intentionally skipped upstream delta plugins:** Omitted RDNA4-specific out-of-tree delta kernel plugins (`libr4d_qwen4moe`, `libr4d_qwen4_prefill`, `libr4d_nemochonk`) so `qwen4_ktq` and `nemochonk_ktq` run directly against our stock Wave 2 ABI-52 `libr4d` + `ktqi` and clean-room Blackwell `libbw`.

---

## 2. Standalone Omni Additions — Phase 2 CPU Oracle (`libref`) & Clean-Room NVIDIA Blackwell (`libbw`, `sm_120`)

### CPU Reference Oracle (`libref/ref_ktqi_moe.cpp`, `libref/ref_registry.cpp`)
- Exact, ASan/UBSan/LSan-clean CPU oracle implementations of all 9 Phase 2 ops:
  - **Routed-expert MoE (6 ops):** `moe_ktq_gate_up`, `moe_ktq_down`, `moe_ktq_up`, `moe_ktq_gate_up_mod4`, `moe_ktq_down_mod4`, `moe_ktq_down_gather` (supporting stacked `suh1`, `h_rot` / `dn_suh`, `silu` & `gelu_tanh`, clamping `limit`, 2-class even/odd & 4-class `_mod4` with empty-class `n_expert < 4` support, `f32`/`bf16` expert weights, optional shared expert with sigmoid/linear gate, and fused HyperConn `hc = 1..8` injection).
  - **Quantized embeddings (3 ops):** `embed_ktqi` (with `r16` reorder), `embed_tq` (`bits = 1..8`, exact unnormalized 128-point FWHT matching `plugin/ktqi/embed_tq.hip`), and `embed_lookup_packed` (`ktq_hpack` canonical Huffman LUT cache keyed by pointer + CRC + full 576 B header snapshot under mutex protection).
- Hardened descriptor validation (`check_contig_numel`, `check_row2d_tensor`, `check_moe_table`) enforcing `rank <= RAD_MAX_RANK` prior to `rad_tensor_is_contiguous`, non-negative shape axes, checked `mul_ok` products/byte spans, dense outer strides on `rank >= 3`, `INT64_MIN - voff` underflow safety, and exception-safe `std::bad_alloc -> RAD_E_NOMEM`.

### Clean-Room NVIDIA Blackwell (`libbw`, `sm_120`) Kernels (`libbw/bw_ktqi_moe.{h,cu}`, `libbw/bw_ktqi_layout.cpp`, `libbw/bw_rows.cpp`, `libbw/bw_stubs.cpp`)
- **100% CUDA-Graph safe** (zero dynamic allocations, zero host syncs, deterministic execution, `0 B` stack / `0 B` spills across all 20 entry kernels):
  - **MoE pipeline (`moe_ktq_gate_up`, `moe_ktq_down`, `moe_ktq_up`, `moe_ktq_gate_up_mod4`, `moe_ktq_down_mod4`, `moe_ktq_down_gather`):**
    - `bw_ktqi_moe_units_kernel`: tile-work-unit planner preserving cohort prefix rows `[0, off[0])` and zeroing dropped slots / tail rows `[off[E], T)`.
    - `bw_ktqi_moe_prep_f16_kernel` & `bw_ktqi_moe_prep_a8_kernel`: warp-parallel FWHT-128 + `suh`/`suh1` rotation (with `x_bf16` support and exact `tok_in ? M_tok : T` source-row bounds).
    - **Lossless default (`BW_KTQI_MOE_MODE` unset):** `bw_ktqi_moe_f16_gemv_kernel<0..3>` (small-batch decode) + `bw_ktqi_moe_f16_hmma_kernel<0..3>` (`m16n8k16` FP16 Tensor Core HMMA, static SMEM `<= 48,256 B`).
    - **Opt-in INT8 path (`BW_KTQI_MOE_MODE=i8`, strictly non-default per No-Lossy-Defaults policy):** `bw_ktqi_moe_i8_imma_kernel<0..3>` (`m16n8k32` INT8 IMMA).
    - `bw_ktqi_moe_dng_finalize_kernel`: deterministic fixed-point Q15 gather + direct FP64 overflow replay + optional shared expert & HyperConn (`hc = 1..8`) update.
  - **Quantized embeddings:**
    - `bw_embed_ktqi_cols_kernel` (low-`M` fast path), `bw_embed_ktqi_rows_kernel` + `bw_embed_ktqi_copy_kernel` (large-`M` token deduplication), `bw_embed_tq_kernel` (128-thread exact FWHT-128), and multi-threaded `bw_rad_host_embed_lookup_packed` (`ktq_hpack` host table with full 576 B header snapshot LUT cache & `Threads::Threads` linkage).

---

## 3. Verification Summary (100% CPU-Only, `$0.00` Cloud Spend)

| Verification Gate | Environment | Result |
|---|---|---|
| **Real `nvcc -arch=sm_120` build** | `nvidia/cuda:12.8.1-devel-ubuntu24.04` (`nvcc 12.8.93`) | **PASS** — `0` errors, `0` warnings in new/modified files |
| **`ptxas -v` stack & spill audit** | `libbw/bw_ktqi_moe.cu` (`sm_120`) | **20/20 entry kernels = `0 B` stack, `0 B` spill stores, `0 B` spill loads** |
| **`bw_selftest --catalogue-only`** | Real `nvcc` `libbw.so` | **PASS** — `target=sm_120, schemas=176, kernels=217` |
| **`bw_selftest --cpu-dry-run`** | Real `nvcc` `libbw.so` + `libref.so` | **374 passed, 0 failed** (100% op coverage, all Phase 2 MoE & embed ops) |
| **`rad-schemas` (CUDA + bridge)** | `libref + libavx + spechub + bw_schema_probe + real nvcc libbw.so` | **408 op(s), 0 disagree** |
| **`rad-schemas` (ROCm + bridge)** | `libref + libavx + spechub + libr4d + ktqi + bw_schema_probe` | **405 op(s), 0 disagree** |
| **`declare_matrix_test` (`libbw`)** | Real `nvcc` `libbw.so` | **25/25 checks PASS** (`gemma4-31b-ktq`, `gemma4-26b-a4b-ktq`, `qwen4-35b-a3b-ktq` base + HATS/CAST, `0` device holes) |
| **`declare_matrix_test` (`libr4d`)** | `libr4d.so` + `ktqi.so` | **61/61 checks PASS** across 6 suites (incl. `nemochonk-ktq` base + HATS/CAST exact-count sublayer `4..8` and isolated `'E'` sublayer `4`) |
| **Release HIP `gfx1201` `ctest`** | `radiance-pr-abc-toolchain:20261117` | **7/7 PASS** (`gemma4_ktq*`, `qwen4_ktq*`, `nemochonk_ktq*`); staged `qwen4_ktq.so` (3.4M) + `nemochonk_ktq.so` (846K) |
| **GCC ASan+UBSan+LSan (`detect_leaks=1`)** | `RelWithDebInfo` + `-fsanitize=address,undefined` | **`bw_selftest --cpu-dry-run` 374/374 PASS (0 leaks); `ctest` 8/8 PASS (7 KTQ + `abi_layout_test`, 0 errors, 0 leaks)** |
| **Dual Clean-Context Review** | **Neon XHigh** (`gemini-4-neon-xhigh`) + **Amazon Ergo 1.0** (`global.amazon.ergo-1.0`) — **0 Claude calls** | **APPROVE (`0 P0, 0 P1`)** from both reviewers across Part A & Part B |

### `ptxas -v` Report (`nvcc 12.8.93`, `-arch=sm_120`, `libbw/bw_ktqi_moe.cu`)

| Entry Kernel | Regs | SMEM (B) | Stack (B) | Spill Stores / Loads (B) |
|---|---:|---:|---:|---:|
| `bw_ktqi_moe_f16_hmma_kernel<0>` (`gate_up`) | 133 | 48,256 | 0 | 0 / 0 |
| `bw_ktqi_moe_f16_hmma_kernel<1>` (`down`) | 88 | 40,064 | 0 | 0 / 0 |
| `bw_ktqi_moe_f16_hmma_kernel<2>` (`up`) | 90 | 40,064 | 0 | 0 / 0 |
| `bw_ktqi_moe_f16_hmma_kernel<3>` (`down_gather`) | 88 | 40,064 | 0 | 0 / 0 |
| `bw_ktqi_moe_f16_gemv_kernel<0>` (`gate_up`) | 120 | 6,144 | 0 | 0 / 0 |
| `bw_ktqi_moe_f16_gemv_kernel<1>` (`down`) | 125 | 3,072 | 0 | 0 / 0 |
| `bw_ktqi_moe_f16_gemv_kernel<2>` (`up`) | 125 | 3,072 | 0 | 0 / 0 |
| `bw_ktqi_moe_f16_gemv_kernel<3>` (`down_gather`) | 125 | 3,072 | 0 | 0 / 0 |
| `bw_ktqi_moe_i8_imma_kernel<0>` (`gate_up`, opt-in) | 122 | 29,824 | 0 | 0 / 0 |
| `bw_ktqi_moe_i8_imma_kernel<1>` (`down`, opt-in) | 104 | 21,632 | 0 | 0 / 0 |
| `bw_ktqi_moe_i8_imma_kernel<2>` (`up`, opt-in) | 106 | 21,632 | 0 | 0 / 0 |
| `bw_ktqi_moe_i8_imma_kernel<3>` (`down_gather`, opt-in) | 104 | 21,632 | 0 | 0 / 0 |
| `bw_ktqi_moe_units_kernel` | 24 | 0 | 0 | 0 / 0 |
| `bw_ktqi_moe_prep_f16_kernel` | 48 | 0 | 0 | 0 / 0 |
| `bw_ktqi_moe_prep_a8_kernel` | 48 | 0 | 0 | 0 / 0 |
| `bw_ktqi_moe_dng_finalize_kernel` | 36 | 32 | 0 | 0 / 0 |
| `bw_embed_ktqi_cols_kernel` | 128 | 34,180 | 0 | 0 / 0 |
| `bw_embed_ktqi_rows_kernel` | 127 | 34,180 | 0 | 0 / 0 |
| `bw_embed_ktqi_copy_kernel` | 26 | 4 | 0 | 0 / 0 |
| `bw_embed_tq_kernel` | 35 | 512 | 0 | 0 / 0 |

### Pre-Merge Hardware Gate
- Before merging `feat/v302-exl3-moe-blackwell` into `main`, run `bw_selftest --require-gpu libbw.so libref.so` on NVIDIA Blackwell (`sm_120`) hardware and GPU end-to-end smoke tests (`Qwen4-35B-A3B` KTQ, `Gemma-4-26B-A4B` KTQ, `NemoChonk` KTQ) on AMD RDNA4 (`gfx1201`).
