# `radiance-omni` `v3.1.0` Release Notes

- **Target Repository:** `github.com/rkcth/radiance-omni`
- **Release Type:** SemVer Minor Feature Release (`v3.0.0` → **`v3.1.0`**)
- **Integration Branch:** `feat/v3.1.0-integration` (unifying `feat/v301-upstream-wave1-fixes`, `feat/v301-upstream-wave2-abi52-nemochonk`, `feat/v301-exl3-amd-and-blackwell`, `feat/v301-muse15-tier1-amd-and-blackwell`, `feat/v301-think-exit-effort-cap-muse`, `feat/v302-exl3-moe-blackwell`, `feat/v301-qwen35-ktq-loader`, and `feat/hats-per-route-sampling`)
- **Upstream Audited Sources:**
  - `StillDeadcode/radiance` `v2.9.0` (`acd90986`) → `v2.11.0` (`127f1647`) + mandatory post-`v2.11.0` `#1501` hotfix
  - `keptn42/radiance-ktq` tag `ktq-2.11.0-r0.7.2` (`c4ce448`) — Apache-2.0 (`NOTICE` & `LICENSES/NOTICE-radiance-ktq`) + MIT (`LICENSES/MIT-exllamav3.txt`, `LICENSES/MIT-ggml.txt`)
- **Plugin ABI:** **Bumped `50u → 52u` (`RAD_ABI_VERSION == 52u`)**, strictly append-only across `RadArchProbe` (`200 B`), `RadBatch` (`560 B`), and `RadGeneratorDecl` (`536 B`), preserving 100% of Omni ABI extensions (`sample_logit_bias`, `npack`, `mguard`, `softshield`, `RadControlVector`, `RadFilterBatch`, `RadCpuTail`, `RAD_STATE_DTYPE_SR_BIT`, `rad_batch_out_ids_identity`, `rad_ngram_layer_resolved`) with full NVIDIA Blackwell `libbw` (`sm_120`) and AMD RDNA4 `libr4d`/`ktqi` (`gfx1201`) schema parity.
- **Preserved Omni Protections:** Omni `0bb2b086` (`hc_role_wait` / `nd_chain <= 64u` in `libr4d/r4d_hc_bf16.hip`) untouched (**0 diff lines**); `--checkpoint-dir`, shipped `data/vectors/`, sparse signed `sample_logit_bias`, `omni-defaults`, `HATS`/`CAST v3`, `npack v1`, `mguard v2`, `coproc`, Omni `depth_greedy_` speculative gating, cross-request multimodal `EncoderCache` + bidirectional vision prefix-rewind, and full real-world harness coexistence (`omni_*` tools + offline KBs active alongside caller tools) all preserved intact.

---

## 1. Imported Upstream Contributions — Wave 1 (Per-Contribution Attribution & Inline Omni Fixes)

### GPU / Quantization Correctness Strict Wins

- **`StillDeadcode/radiance#1260`** (reported by `@agrisci`, fixed by `Deadcode`) — Split-KV BF16 prefill barrier fix in `libr4d/r4d_attn_prefill_h256_gqa6.hip`:
  - Disables `O_LDSB` when `KVP && (OPT & O_PSPLIT)`, restoring a full block barrier around `load_tr_b128` writes to eliminate non-deterministic wrong outputs on `gfx1200`/`gfx1201` (direct Tier-1 `Gemma-4-31B-it` / `h256` correctness win).
  - *Omni verification:* Surgical 1-line port isolated from speculative `v2.10.0` tuning tweaks; HIP compile verified cleanly for `gfx1201`.
- **`StillDeadcode/radiance#1124`** (reported by `@ErikBAndersen`, fixed by `Deadcode`) — Clang 22 lane-divergent WMMA/shuffle sinking hardening in `libr4d/r4d_ggml_wmma.hip` + `libr4d/r4d_rmsnorm_quant_i8.hip` audit:
  - Enables `fetch-inactive` on `__builtin_amdgcn_permlanex16` (`swap16`) and expands `s_dd`/`s_db` to `[32]` with unconditional all-lane stores in `iq2w_moe_dx_kernel` so Clang 22 cannot sink the WMMA into a half-wave branch.
  - *Omni verification:* Confirmed `libr4d/r4d_rmsnorm_quant_i8.hip` (`r4dchain_ar_rmsnorm_quant_i8_sp`) in Omni `v3.0.0` already called `r4d_chain_wait()` (never regressed to `r4d_chain_wait_vec()`); HIP compile verified cleanly for `gfx1201`.
- **`StillDeadcode/radiance#1359`** (fixes `#1277`, `@naghs`) — Exact `-0.0f` sign preservation in IQ2/IQ3 sign grids (`libquant/lq_ggml_port.cpp`, `libquant/lq_ggml_gpu.hip`, `tests/quant_ggml_test.cpp`):
  - Replaces `>= 0` with `!std::signbit(...)` / `!__builtin_signbit(...)` across IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S (CPU + HIP), eliminating `+0.045` rms DC bias on FP4-origin experts with negative zeros.
  - *Omni verification:* Verified `-ffp-contract=off -fno-fast-math` is enforced on both CXX and HIP targets in `libquant/CMakeLists.txt`; `quant_ggml_test` (`an_exact_negative_zero_keeps_its_sign`) passes in Release + ASan/UBSan/LSan; `lq_ggml_gpu.hip` HIP compile verified.
- **`StillDeadcode/radiance#1357`** (fixes `#1339`, `@LazySaintDaniel`) — 2-rank 1-row `all_gather` destination offset and pitch validation in `libhalo/halo_ar_gather_2rank.hip`:
  - Separates `row16 <= 0` (`who * (dp16 > 0 ? dp16 : n16) + k`) from `row16 >= n16` (`who * n16 + k`), supports `dtype == 3` (`esize = 1`), and validates `dpitch` for single-row gathers.
  - *Omni verification:* HIP compile verified cleanly for `gfx1151`.

### Tier-1 Qwen4 / QFN & Scheduler / Tiering Fixes

- **`StillDeadcode/radiance#1388`** (`@ErikBAndersen`) — Flat wide-row normalization for Qwen4 MTP entry (`arch/qwen4exp_fp8/rad_block_mtp_hc.h`, `tests/arch_test.cpp`):
  - Changes `MtpHcBlock::ngroup` from `hc` (4 per-stream norms) to `1` (single flat `GemmaRMSNorm(hc * hidden_size)`), matching vLLM/SGLang Qwen4 MTP semantics.
  - *Omni additions:* Added explicit `pint(mtp_enter, "ngroup") == 1` assertion and updated pinned `qwen4exp_fp8` graph/step hashes in `tests/arch_test.cpp`.
- **`StillDeadcode/radiance#1319`** (`@ErikBAndersen`) — Clamp chain draft verify length to GDN anchor replay record capacity (`core/sched/scheduler.{h,cpp}`, `tests/sched_test.cpp`):
  - Computes `verify_rows_` from `rad_gdn_anchor_tmax(head_k, head_v)` for `gdn_*` ops using `state_form == "anchor"`, clamping chain draft verify windows (`suffix_propose` and `resolve_decode_draft_locked`) so recurrent updates never leave state/output unwritten.
  - *Omni hardening:* Mirrored the `verify_rows_ - 1` chain clamp into Omni's `Scheduler::peek_decode_draft_want_locked` using the exact same pure-tree predicate (`(!ngram && !suffix && !gjump) && s.draft_tree`), and skipped `optional_declined || lora_declined` ops when computing `verify_rows_`.
- **`StillDeadcode/radiance#1324`** (`@opticblu`) — `mtp-draft-head-q2={on,auto,off}` plugin option in `arch/qwen4exp_fp8/qwen4exp_fp8.cpp`:
  - Default `on` preserves existing behavior; `auto` skips the 2-bit MTP draft head on unreranked multi-rank vocabularies (`world > 1 && !vocab_head_sharded(g)`); `off` falls back to full `lm_head` and cleanly refuses `--draft-coupling on` with `RAD_E_UNSUPPORTED`.
  - *Omni verification:* Added `qwen4exp_mtp_draft_head_q2_option` in `tests/arch_test.cpp`.
- **`StillDeadcode/radiance#1346`** (reported by `@alreadyghost`, fixed by `Deadcode`) — `core/place/mover.cpp` `file_stage_reserve` double-subtraction check:
  - *Omni audit note:* Verified Omni `v3.0.0` was already immune (`mover.cpp` computes `file_host_need` directly and subtracts it once from `spare_host`).
- **`StillDeadcode/radiance#1347`, `#1348`, `#1349`** (reported by `@alreadyghost`, fixed by `Deadcode`) — `prefill-span` arena ladder cap, off-interval follow-up spanning, and pure-prefill heat/deposit isolation (`core/engine_bringup.cpp`, `core/sched/scheduler.cpp`, `core/runtime/ctx.{h,cpp}`, `core/place/heat.{h,cpp}`, `core/place/mover.{h,cpp}`, `core/place/stager.{h,cpp}`, `core/engine.cpp`):
  - `#1347`: Caps probed activation arena levels at `min(span_rows, cfg_.max_tok)` so levels above the span never lend away the prefill stager's ring.
  - `#1348`: Allows off-interval follow-up prefills (`--prefix-resume nearest`, `!geo_.exact`) to span to an interval-aligned end instead of splitting into an extra short chunk.
  - `#1349`: Tracks pure-prefill routing histograms (`Ctx::last_histogram_prefill`), skips heat decay/credit during pure prefill while preserving routing telemetry (`HeatEngine::observe(..., prefill=true)`), and suppresses SSD→pool deposits during pure prefill (`FileStager::deposit_` → `Mover::stage_file_units(..., allow_deposit)`).
  - *Omni additions:* Added `heat_pure_prefill_updates_telemetry_without_decaying_decode_heat` in `tests/place_test.cpp` and updated `prefill_chunks_span_intervals_on_the_same_pieces` in `tests/sched_test.cpp`.

### Security, Reliability, Multimodal & Grammar Hardening

- **`StillDeadcode/radiance#1366`** (reported by `@demilenos`, fixed by `Deadcode`) — Residency-map clear error checking in `core/kvstream/stage.cpp`: checks all three `rad_memset_async` return codes (`ks->res`, `ks->slot_block`, `ks->slot_state`) and fails the step cleanly via `rad_step_fail()`.
- **`StillDeadcode/radiance#1367`** (reported by `@nobiscuit-dev`, fixed by `Deadcode`) — Per-request oversized/malformed media isolation (`core/engine_mm.cpp`, `arch/deepseek41/ds41_vision.h`, `core/sched/scheduler.{h,cpp}`):
  - *Omni hardening:* Validated per-segment bounds before host `embd`/`aux_embd` allocations, promoted live `same_batch_dups` duplicates if their canonical item cancels, extended `fail_item()` to fail duplicates of a failed canonical item, validated encoder declaration invariants before the item loop, deleted copy/move on `Engine::PinnedBytes`, added integer-overflow guards and typed-span bounds checks, and added `fail_media_item_isolates_bad_request` in `tests/sched_test.cpp`.
- **`StillDeadcode/radiance#1322`** (`@a935027590`) — Prefix-cache media skip toggle (`--prefix-cache-media-skip BOOL`, default `true`) and pinned encoder readback (`Engine::PinnedBytes enc_readback_`), cleanly wired into Omni's bidirectional-rewind-aware `EncoderCache` path.
- **`StillDeadcode/radiance#1317`** (`@amyskippy`) — Non-null MCP tool argument GBNF support (`{"not":{"type":"null"}}`) in `vendor/llama/common/json-schema-to-grammar.cpp`, verified with `sha256sum -c vendor/SHA256SUMS`, `gbnf_test`, and `chatparse_test`.
- **`StillDeadcode/radiance#1305`** (`@keptn42`) — Skip declined optional/LoRA ops in `Ctx::bind_ops()` host domain check (`core/runtime/ctx.cpp`).

### Format, Converter, Architecture & Offline QA Wins

- **`StillDeadcode/radiance#1355`** (`@ErikBAndersen`) — Multi-file split GGUF reader (`core/format/checkpoint.{h,cpp}`, `tests/checkpoint_test.cpp`), hardened with `split.count <= 65535`, `0 <= split.no < split.count`, `total >= 0`, required sibling `split.tensors.count`, and full rollback on partial failure.
- **`StillDeadcode/radiance#1391`** (`@ErikBAndersen`) — Llama 3 rotary frequency scaling (`rope_type: llama3`) in `llama_fp8`, propagated across both `decl_rotary()` and `decl_rotary_opt()`.
- **`StillDeadcode/radiance#1400`** (`@ErikBAndersen`) — Serve `model_type: mistral` in `llama_fp8` with `sliding_window` safety check.
- **`StillDeadcode/radiance#1403`** (`@ErikBAndersen`) — Tied output head / embedding table deduplication (`RadWriter::add_same_as()`).
- **`declare_matrix_test`** (`Deadcode`) — Offline cross-backend real-recipe declaration matrix test (`Registry::set_skip_open()`, `Builder::set_allow_unsized_sources()`), expanded in `v3.1.0` to cover all standard + KTQ architectures across both `libr4d+ktqi` and `libbw`.

---

## 2. Imported Upstream Contributions — Wave 2 (ABI 52, `libbw` Sync, NemoChonk + `#1501`, Hardened Core/Block)

### ABI `50u → 52u` & Blackwell `libbw` Schema/Param Sync

- **`StillDeadcode/radiance` `v2.10.0` → `v2.11.0` ABI `50u → 52u`** (`Deadcode`) — Append-only `RadKVStream::covered`, `RadBatch::mm_cu`, `RadArchProbe::n_draft`, `RadGeneratorDecl` audio fields, and all 483 op schemas.
  - *Omni fixes/additions:* Added link-complete ABI-52 builder definitions (`rad_audio_kind`, `rad_gen_recommend`), disabled pass recording when `b->mm_cu != nullptr`, regenerated the 1,099-row C11/C++ ABI parity table (`abi_layout_test`), and synced `libbw/`, `libgeneric/gen_encoder_bf16.hip`, and `libr4d/r4d_model_bf16.hip` with fail-closed validation on ABI-52 optional params (`rope_dim`, `dil`/`causal`, `gate_cap`/`up_cap`/`ue8m0`, `det`).

### Mistral NemoChonk (`arch/mistrallarge5`) + Mandatory `#1501` TP2/TP4 Hotfix

- **`StillDeadcode/radiance#1394` & `#1387`** (`@hazyumps`, `Deadcode`) — Full Mistral NemoChonk-Nano-95B-A7B-Preview (`arch/mistrallarge5`) across CPU (`libref`, `libavx`) and RDNA4 (`libr4d`), including Gated DeltaProduct (`gdp`), SDSA sparse MQA (`sdsa`, `attn_mqa_sparse_h256`), 3-stream wide residual (`wres`), MXFP4 shortcut MoE (`moe_mxfp4`), `quant_pow2_e4m3`, `kv_store_fp8ds`, Tekken v15 tokenizer (`digit_run_only`), Pixtral vision, native `params.json` checkpoint reader, MTP drafter, recipes, chat template, and 5 test suites.
  - *Omni hardening & parity:* Isolated NemoChonk 2-rank AR kernels into standalone `libr4d/r4d_ar_wres_write.hip` and `libr4d/r4d_ar_gather_i8g.hip`; hardened `r4d_ar_entry.hip` across all 3 NemoChonk AR entry points (bounds/stride/alignment/aliasing/optional-null normalization); unified `i8_kpar_check_w_and_align` in `r4d_gemm_i8a8.hip` (A4-4); ported LDS-only `s_wait_dscnt 0` under `__GFX12__`; hardened `meta_from_params_json` and `resize_area_cv`; preserved Omni's `depth_greedy_` speculative gating; wired full Omni HATS/CAST v3+ (`HcProject`, `HcCastRoute`, `HcCastAdd`, `control_vector_ok = 1`) + `hc_capture_residual` across all sublayers (`i` and shortcut-MoE `i + 1`) with `allow_boundary_fuse` / `immediate_writes` / `lane1_win` fusion guards matching `plugin/nemochonk_ktq` (plus `hc_capture_residual` parity in `nemochonk_ktq`, `museglimmer`, and `museglimmer_ktq`).
- **`StillDeadcode/radiance#1501`** (`@vick2djax`) — **MANDATORY P0 TP2/TP4 WMMA `EXEC` barrier** in `libr4d/r4d_attn_mqa_sparse_h256.hip` (`asm volatile("" : "+v"(sacc0), "+v"(sacc1))` & `asm volatile("" : "+v"(sacc))` before `if (n < 8)`), verified via `llvm-objdump` (`128` `v_wmma_f32_16x16x16_bf16` instructions, `0` under masked `EXEC`).

### Hardened Core & RDNA4 Block Improvements

- **`StillDeadcode/radiance#1364`** (`@demilenos`, `Deadcode`) — Covered-ring prefill, hardened in Omni with main-thread-only `cov_gate_`/`cov_ident_` ownership via `PendingCov`, worker-authoritative `KVPoolBinding::ring_ident_ok`, zero worker-thread reads of `KVManager::held_blocks()`, `close_all_cov_gates()` fail-closed error handling, over-ring `n_blocks > slots` rejection, and persistent pinned `StageState` readback buffers.
- **Hardened `core/place/stager.{h,cpp}` (R3 Fix)** (`Deadcode` + Omni R3 hardening): uses `span_of_` in both `before_op` and `after_op` with `active_li_`/`cur_entry_` tracking and a 3-pass R3 regression test.
- **Hardened `arch/common/rad_block_moe_q.h` (A3-1 Fix) & `arch/common/rad_glm_tp.h`** (`Deadcode` + Omni A3-1 hardening): enforces `!act_bf16()`, `all_classes_fmt`, `rad_decl_op_optional`, and `inv == -1` EP tail safety.

---

## 3. EXL3 / KTQ Full Stack (Phase 1 Dense + Phase 2 MoE & Embeddings) — AMD RDNA4 & NVIDIA Blackwell (`sm_120`)

### Upstream Source & Attribution

- **Imported from `keptn42/radiance-ktq` (`ktq-2.11.0-r0.7.2`, commit `c4ce448`)** — Apache-2.0 (`NOTICE` & `LICENSES/NOTICE-radiance-ktq`) + MIT (`LICENSES/MIT-exllamav3.txt`, `LICENSES/MIT-ggml.txt`):
  - **Original Authors / Attributions:** `@keptn42` (`radiance-ktq` plugins, `ktqi` RDNA4 kernels, `ktqquant`, `ktqimport`, `ktq_arch`, `gemma4_ktq`, `museglimmer_ktq`, `qwen35_ktq`, `qwen4_ktq`, `nemochonk_ktq`), `Deadcode` (`radiance` core/ABI/architectures), `@Hero422` (bit-ring decode / EXL3 quantization), `Dylan Johnston` (`radiance-exl3`), `Turboderp` (`ExLlamaV3` quantization & trellis codebook), `Nunze`, `@hazyumps` (`mistrallarge5` GDP/SDSA foundation), `@eddie168` (`f32-router` / `f32-residual`), `Sergey7210`, `C_Tamas`, `Code000`, and `rkcth`.
  - Supersedes legacy `plugin/gemma4_exl3`, `plugin/qwen35_exl3`, and `plugin/exl3quant` (with configure-time and install-time stale `.so` cleanup in `CMakeLists.txt`; `plugin/exl3i` retained for legacy schema tests).

### 3.1 Architecture Plugins (All 5 KTQ Loaders Wired with Omni HATS/CAST v3+)

- **`plugin/gemma4_ktq/` (`gemma4_ktq.so`)** — Claims `("gemma4", "ktq")` & `("gemma4", "exl3")` (Dense + MoE, `Gemma-4-31B-it` & `Gemma-4-26B-A4B`):
  - *Omni fixes/additions:* Wired `HcCastRoute`, `HcCastAdd`, `m.b_cast_on`, extended all 6 fused-junction / sandwich-AQ guards to `!m.b_proj_on && !m.b_cast_on`, FV-A3 elision guard, and `declare_matrix_gemma4_ktq`.
- **`plugin/museglimmer_ktq/` (`museglimmer_ktq.so`)** — Claims `("museglimmer", "ktq")` & `("museglimmer", "exl3")` (`Muse-Glimmer-1.5-30B`):
  - *Omni fixes/additions:* Shares `arch/museglimmer/rad_museglimmer_chat.h` (inheriting the `#1433`/`#1473` multi-channel ATEM parser fix), wired full Omni HATS/CAST v3+ (`HcProject`, `HcCastRoute`, `HcCastAdd`, `control_vector_ok = 1`), and guarded sandwich fusions, FV-A3 elision, and 2-lane TP prefill overlap on `!m.b_proj_on && !m.b_cast_on`.
- **`plugin/qwen35_ktq/` (`qwen35_ktq.so`)** — Claims `("qwen35", "ktq")`, `("qwen35moe", "ktq")`, `("qwen35", "exl3")`, and `("qwen35moe", "exl3")` (`Qwen3.8-27B` `3.50 bpw` EXL3 + `Qwen3.5-35B-A3B` MoE, DFlash2/DFlash1/MTP, BF16 Vision):
  - *Omni fixes/additions:*
    - Wired full Omni HATS/CAST v3+ (`HcCastRoute`, `HcCastAdd`, PID token-gate flag `1u << 28`, SoftShield tap guard, TP2 `!has_cvec_ctrl` `pipe_on` disable, steered-layer residual/collective flush, FV-A3 elision guard).
    - **Fixed upstream P0 (`step_pipelined` TP2 VLM unsharded embedding doubling):** Gated `m.embed.op_ar` on `!unsharded_embed`, preventing text-only TP2 prefills (`T >= 1024`) from summing `x + x = 2 * x`.
    - **Fixed upstream P0/P1 (`shape_probe` slot safety + TP2 decode arena parity):** Replaced unchecked `g_model[slot]` access with a validated `live_slot` check while preserving `pipe_cu` parity for `max_tok < kPipeMinRows`.
    - **Blackwell TP2 zero-device-hole fix:** Switched optional R16 replicated-head span `all_gather(..., row=Vr/8)` to `RAD_OP_OPT` + `rad_op_resolved` in `qwen35_ktq.cpp` & `rad_block_mtp_ktq.h`.
    - Added `enc_merge` overflow guard in `probe()`, recognized `embed_ktqi` in `core/place/planner.h::is_embedding_table()` (+ `planner.cpp`, `engine_bringup.cpp`, `place_test.cpp`).
- **`plugin/qwen4_ktq/` (`qwen4_ktq.so`)** — Claims `qwen4`, `qwen4exp`, and `qwen4moe` (`ktq` + `exl3`, `Qwen4-35B-A3B` Tier-1 flagship):
  - *Omni fixes/additions:* Wired full Omni HATS/CAST v3+ (`HcProject`, `HcCastRoute`, `HcCastAdd`, PID/SoftShield serial tracking), gated HyperConn junctions on `!m.b_proj_on && !m.b_cast_on`, refused opt-in `f32-residual` when `ctx->cvec != nullptr`, removed unknown `ratio` param in `rad_qsa.h` (`qsa_score`), and converted optional HyperConn junction probes to `RAD_OP_OPT` + `rad_op_resolved` for zero device holes on Blackwell `libbw`.
- **`plugin/nemochonk_ktq/` (`nemochonk_ktq.so`)** — Claims `("mistrallarge5", "ktq")` & `("mistrallarge5", "exl3")` (NemoChonk wide-residual + GDP + SDSA + shortcut-MoE):
  - *Omni fixes/additions:*
    - **Fixed upstream ASan P0 stack-buffer-overflow (`rad_block_ml5_mtp.h:118,410,418`):** Expanded `dh_shape[4]` / `id_shape[4]` to `[RAD_MAX_RANK]` (`8`).
    - Wired sublayer-indexed Omni HATS/CAST v3+ across mixer (`i`) and FFN/MoE (`i + 1`) sublayers, added `residual.wide_residual.num_residuals` to `core/cvec.h::model_hc_streams()`, and gated boundary fusions (`mix_nr_p`, `PackAr3840Desc`, `ffn_nr_p`) and dual-lane prefill overlap on `!b_proj_on && !b_cast_on`.

### 3.2 AMD RDNA4 (`ktqi.so`, `ktqquant.so`), CPU Oracle (`libref`), & Clean-Room NVIDIA Blackwell (`libbw`, `sm_120`)

- **AMD RDNA4 (`plugin/ktqi`, `plugin/ktqquant`, `gfx1201`):** Complete `KTQI_IFACE_VERSION 10` dense, MoE, and quantized-embedding HIP library (`ktqi.so`, 571 kernels, 8,592 `v_wmma_` instructions, `0` spills) + `ktqquant.so` quantizer.
- **CPU Reference Oracle (`libref/ref_ktqi.cpp`, `libref/ref_ktqi_moe.cpp`):** Exact ASan/UBSan/LSan-clean reference implementations of all 13 KTQ ops (`ktqi_dense`, `ktqi_actq`, `ktqi_nt_prep`, `ktqi_rerank`, `moe_ktq_gate_up`, `moe_ktq_down`, `moe_ktq_up`, `moe_ktq_gate_up_mod4`, `moe_ktq_down_mod4`, `moe_ktq_down_gather`, `embed_ktqi`, `embed_tq`, `embed_lookup_packed`) with strict descriptor/overflow/alignment guards and `std::bad_alloc -> RAD_E_NOMEM`.
- **Clean-Room NVIDIA Blackwell (`libbw`, `sm_120`) — Phase 1 Dense + Phase 2 MoE & Quantized Embeddings (`libbw/bw_ktqi.{h,cu}`, `libbw/bw_ktqi_moe.{h,cu}`, `libbw/bw_ktqi_layout.cpp`):**
  - **Dense (`ktqi_dense`, `ktqi_actq`, `ktqi_nt_prep`, `ktqi_rerank`):** `a8g128` `dp4a` GEMV `<1|2|4|8>`, `m16n8k32` IMMA (`T >= 129`), `m16n8k16` FP16 HMMA, deterministic Split-K + FWHT-128 epilogue, fused `ktqi_actq` (all 7 `pre` modes), exact single-rounding `ktqi_nt_prep`, and deterministic `ktqi_rerank` — **28/28 `sm_120` kernels with `0 B` stack / `0 B` spills**.
  - **MoE & Quantized Embeddings (`moe_ktq_*`, `embed_ktqi`, `embed_tq`, `embed_lookup_packed`):** 100% CUDA-Graph safe, lossless FP16 HMMA/GEMV default (`BW_KTQI_MOE_MODE=i8` strictly opt-in per No-Lossy-Defaults policy), deterministic Q15 + FP64-replay `moe_ktq_down_gather` with shared expert + HyperConn `hc = 1..8`, `embed_ktqi` (`cols`/`rows`+dedup), exact FWHT-128 `embed_tq`, and multi-threaded `embed_lookup_packed` (`ktq_hpack` 576 B header-snapshot LUT cache) — **20/20 `sm_120` entry kernels with `0 B` stack / `0 B` spills**.

---

## 4. Muse Glimmer 1.5 Cross-Vendor Tier-1 Flagship — AMD RDNA4 & NVIDIA Blackwell (`sm_120`)

- **Strict Multi-Channel ATEM Chat Parser (`StillDeadcode/radiance#1433` & `#1473` Fix):**
  - Appends `RAD_CHAT_ARGS_MUSE = 3` (ABI remains `52u`, legacy truncated `RadChatFormat` compatible) and introduces shared `museglimmer::make_muse_chat_format()` (`arch/museglimmer/rad_museglimmer_chat.h`, `core/text/chatparse.cpp`, `core/server/bridges.h`).
  - Streaming multi-channel state machine (`to=self`, `to=user`, `to=commentary`, `to=<tool_name>`, `<|eom|>`, `<|start|>assistant`, `<|message|>`): quoted `<atem:function_calls>` inside reasoning/content never corrupt tool parsing (`#1473`); `to=commentary` and inter-tool framing headers never leak into `message.content` (`#1433`); `response_format` (`json_schema`) emits raw JSON cleanly; verified by 7 chunk-invariance / BFCL replay suites in `tests/chatparse_muse_test.cpp`.
- **Omni HATS/CAST v3+ in `arch/museglimmer` + `plugin/museglimmer_ktq`:** Full `HcProject`, `HcCastRoute`, `HcCastAdd`, `control_vector_ok = 1`, verified by `museglimmer_test`, `museglimmer_ktq_test`, and `declare_matrix_museglimmer*`.
- **AMD RDNA4 (`libr4d`) Long-Context Muse 1.5 `h128_gqa16` Attention Speedup (`StillDeadcode/radiance#1433`, authored by `@Kezi`):**
  - Cherry-picked upstream `StillDeadcode/radiance#1433` commits `31926ae892` (`libr4d: enable prefill KV-split (O_PSPLIT) for h128_gqa16`) and `c91609e298` (`libr4d: extend attn_decode_h128_gqa16 to q_len <= 16 (NW=16)`), enabling dynamic prefill KV-splitting (`RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT`) and extending split-KV decode/verify from `q_len <= 8` (`NW=8`) to `q_len <= 16` (`NW=16`, 256 rows) so Muse 1.5's depth-15 DFlash2 block drafter stays on the split-KV decode kernel instead of falling through to the 24-warp prefill kernel (bit-identical to 16 single-row decodes through 2048 keys / 128 tiles per `r4d_decode_splits` & `r4d_selftest.cpp` design, matching `q_len <= 8` verify's `128 / units` single-head split target; upstream `@Kezi` R9700 TP=2 benchmarks reported 63K-context DFlash2 step time `83.8 ms → 46.0 ms` and 87.2K BF16-KV 5-stream verify `-25%`).
  - *Omni defensive audit, hardening & verification:* Kept Omni's superior streaming multi-channel ATEM chat parser (`e3f827d5`) intact (did NOT import `#1433`'s `8777111253` `chatparse.cpp`); verified Wave 1's `#1260` `LDSB` barrier fix (`!(KVP && (OPT & O_PSPLIT))`) automatically protects `h128_gqa16` BF16-KV `O_PSPLIT`; verified `r4d_decode_splits` only adds the `q_len * gqa > 128` branch (zero behavior change on Gemma 4 `<= 96` or Qwen4 `<= 128`) and that `g8_decode_scratch()` (`libr4d/r4d_attn_paged_gqa8.hip:546-588`) already sweeps the full `(q = 1..q_hi) × (n = 1..max_seqs)` envelope so `q_len = 8 vs 16` non-monotonicity never undersizes partials scratch; expanded `libr4d/r4d_selftest.cpp` (`attn_decode_scratch_band_case` widened to `band = 1..16` for `h128_gqa16` across `max_ctx = 200000`, plus partial-wave `NW=16` `q_len = 9, 15` cases in `kNum`, `attn_verify_bits_case`, and `attn_verify_sweep`); verified `r4d_attn_paged_h128_gqa16.hip.o` (`gfx1201` fatbin via `llvm-readelf --notes` & `llvm-objdump -d`) has **`0` VGPR/SGPR/scratch spills across all 66 kernels** (`NW=16` decode `143` VGPRs, chained `148` VGPRs, `O_PSPLIT` prefill `155` VGPRs) and **`448` `v_wmma_` instructions with `0` under `s_and_saveexec`** (live GPU `r4d_selftest` verify-bits, scratch-band, and long-context runs are part of the pre-merge hardware gate).
- **Blackwell `sm_120` Full Muse Glimmer 1.5 Parity (`libbw/bw_ple_vision.cu`, `libbw/bw_ar.cu`):** Implemented `pixtral_merge`, `window_order`, `table_add` (ranks 1..6 + safe `L == 1` in-place kernel), and `all_gather` (8 rows: `WS ∈ {2,3,4,8}` × P2P/host-mailbox `__ldcv`, 16 B rank-invariant block handshake) — **`0 B` stack / `0 B` spills** across all new kernels and **0 device holes** across TP1/TP2 text + vision + DFlash2 + HATS/CAST.

---

## 5. Standalone Omni `v3.1.0` Features (`OMNI-ONLY — DO NOT UPSTREAM`)

### 5.1 Default `reasoning_effort` Half-Context Thinking Cap & Muse Glimmer 1.5 `<|eom|>` Channel-Aware `think_exit`

- **Default Effort-Mapped Thinking Cap (`--hats-effort-think-cap on|off`, default `on` under `--omni-defaults`):**
  - Maps `reasoning_effort` (`minimal` → `1024`, `low` → `2048`, `medium` → `8192`, `high` / omitted `max_tokens` → `16384`, `xhigh`/`max` → `32768`, `none`/`off` → `0`) to a smooth Stage-2 `think_exit` ceiling strictly clamped to `max_model_len / 2`, working both **with** `.hats` (respecting tighter `.hats` ceilings) and **without** `.hats` (standalone smooth `think_exit` with dynamic near-exit pipelining pause).
  - Preserves 100% bit-exact stock parity when `"control_vector": false` (`Request::cvec_explicit_off`) or when an explicit `max_tokens` has a tighter `reserve_output_tokens` ceiling.
- **Muse Glimmer 1.5 `<|eom|>` Channel-Aware `think_exit` (`core/cvec.{h,cpp}`, `core/engine.{h,cpp}`):**
  - `CastMuseChannelState` / `cast_think_exit_plan_rows_muse()` tracks `to=self<|message|>` 1:1 with `chatparse.cpp::muse_parse_header` across arbitrary BPE splits, smoothly biasing and force-closing `<|eom|>` (`200007`) **strictly inside `to=self`** so `to=user`, `to=commentary`, and `to=<tool>` ATEM channels are never truncated.
  - Verified by `tests/think_exit_effort_muse_test.cpp` (GCC Release + ASan+UBSan+LSan).
- **Mistral Tekken v15 (`NemoChonk`) `[THINK]`/`[/THINK]` `think_exit`, Multi-Turn Alignment & Literal-`[/THINK]` Parser Fallback (`core/cvec.h`, `core/sched/derive.cpp`, `core/engine.cpp`, `core/text/chatparse.cpp`):**
  - Auto-resolves exact Tekken v15 control token IDs `[THINK]` (`34`) and `[/THINK]` (`35`) for Stage-2 `think_exit` and effort half-context thinking caps, and aligns all 5 reasoning trackers (`cast_think_exit_plan_rows`, `d_cast_on_rows`, Cognitive Soft-Shield, `mguard`, `LoopBreaker`) so a prior turn's `[/THINK]` inside the 6-token prompt lookback window never suppresses reasoning tracking when a new `[THINK]` opens (also populates `out_base_rc` before returning `Done`).
  - Adds a Tekken-scoped (`open_core == "[THINK]" && close_core == "[/THINK]"`) literal ASCII `[/THINK]` parser fallback in `ReplyStream` (`core/text/chatparse.cpp`), recovering valid answers when NemoChonk emits literal BPE sub-tokens spelling `[/THINK]` instead of control token `35` while retaining full Layer 2 backtick/quote/fence guards, preserving post-reasoning `[/THINK]` in `content` and `[TOOL_CALLS]` arguments, and keeping strict Layer 1 token-ID gating for all non-Tekken models (`</think>`).
  - Verified by `tests/mistrallarge5_test.cpp`, `tests/think_exit_effort_muse_test.cpp`, and `tests/think_close_parser_test.cpp` (GCC Release + ASan+UBSan+LSan, real `nvcc -arch=sm_120`, and Release HIP `gfx1201`; unanimous dual clean-context approval from Gemini Neon XHigh + Amazon Ergo 1.0).

### 5.2 HATS Per-Route Sampling & Client-Tools Neutral Pass-Through

- **HATS Per-Route Sampling (`--hats-route-sampling auto|on|off`, default `auto`):**
  - Enforces strict 5-tier sampling precedence: **API request JSON > Server CLI / `--generation-config` / sidecar > HATS per-route sampling > Omni model profile > Engine base default** (tracking explicit override bitmasks `kSamplingExplicit*` while never locking Tier 2 on passive container `generation.*` metadata).
  - Parses and fail-closed validates optional `.hats` manifest `routes[i].sampling` (100% backward compatible with v1 `.hats` bundles) and falls back on Qwen profiles to exact Qwen4/Qwen3.8 route-name mapping (`reason`/`agentic`/`eval_verify`/`math_general`/`structured_extraction`/`critical_review`/`source_grounded` → `T=0.6, top_p=0.95, top_k=20`; `prose_de`/`prose_en`/`explain`/`neutral`/`professional_writing` → `T=1.0, top_p=0.95, top_k=20`), preserving non-Qwen maker defaults unless declared in the manifest.
  - Zero-stall async `d2h_stream_` route readback and idempotent base sampling snapshots across chunked prefill, prefix-cache resume, mixed batches, `reroute_on_think_close`, and TP > 1.
- **Client-Tools Neutral Pass-Through (`--hats-tools-neutral auto|on|off`, default `auto`):**
  - Tracks `OaiRequest::client_tools_present` (true only when at least one declared tool name does not start with `omni_`), distinguishing real caller/harness tools (IDE tools, BFCL) from built-in `omni_*` proxy tools so plain requests behind `radiance-omni-proxy` keep HATS CAST & per-route sampling active while real client tool-calling stays neutral at `T=0.6` (with isolated KV prefix-cache salt) unless an explicit named `control_vector` is given.
  - Strictly preserves `auto_refusal` safety gating, `auto_uncensored` manual projection, `"control_vector": false` stock-parity opt-out (`r.control_vector != 0`), and Stage-2 `force_close` / effort think cap (`core/engine.cpp` unified `cast_steer_suppressed()` across both Muse `<|eom|>` and `<think>` paths; `core/server/server.cpp` unified `(!r.sp.grammar.empty() && !r.tools_present)` guard across both `submit_all()` and TTC route suppression).
  - Verified by `tests/hats_route_sampling_test.cpp` and `tests/omni_defaults_test.cpp`.

### 5.3 Hardened `radiance-omni-proxy` & `tools/radiance_coproc_mcp`

- **Full Real-World Harness Coexistence (NO Benchmaxxing):** `omni_*` tools (`omni_kb_search`, `omni_kb_get`, `omni_lua`, `omni_math`, `omni_sym`) and all 86 offline KBs remain available alongside caller/harness tools (Pi, Cline, Cursor, Claude Code, OpenCode, etc.) by default (`--client-tools-exclusive` is absent everywhere).
- **Streaming & HTTP/1.1 Reliability Hardening:**
  - Spec-compliant SSE streaming (`stream: true`): live relay on passthrough and buffered multi-round `chat.completion.chunk` synthesis with dense 0-based `tool_calls[].index` in `omni_*` tool-loop mode.
  - Real upstream 4xx + `Retry-After` forwarding via `UpstreamHttpError` (5xx → 502) with CR/LF & latin-1 header sanitization.
  - Lone-surrogate-safe UTF-8 JSON encoding + non-standard `NaN`/`Infinity` rejection.
  - Strict RFC 9112 HTTP/1.1 `Transfer-Encoding: chunked` / `Content-Length` / trailer framing, chunk-count & bytearray memory bounds, and element-type validation.
  - Full top-level reasoning control forwarding (`reasoning_effort`, `reasoning`, `enable_thinking`, `thinking`, `reasoning_format`, and thinking budget fields) in `omni_tool_proxy.py` + per-round deep-copied `extra_body` in `openai_tool_loop.py`, preserving client reasoning effort across single-turn and multi-round `omni_*` tool calls (streaming and non-streaming).
  - Verified by `tests/test_omni_tool_proxy.py` (`15/15` PASS) and `tools/radiance_coproc_mcp/test_radiance_coproc_mcp.py` (`32/32` PASS) under `python3 -W error::ResourceWarning`.

### 5.4 Pre-Release Coding-KB Refresh (17 Coding Packs + 2 Provenance Fixes)

- **100% CPU-Only Refresh (0 Static Packs Touched, Zero GPL/AGPL/BUSL/SSPL/RSAL):** Refreshed all **17** fast-moving coding/AI/GPU/web/cloud/DevOps packs while keeping all 36 static reference packs untouched (`38,031` → **`38,406`** indexed docs; `58,185` → **`84,814`** deduplicated typed edges across the 5 domain bundles; `omni_kb_bundle.tar.gz` `10.19 MiB` → `10.50 MiB`):
  - **Automated Forge Packs (7):** `web-frameworks` (`Next 16.5`, `Zod 4.6`, `Vite 8.4`, `Vitest 5.1`, `Angular 22.3`, `Prisma 7.10`, `Hono 5.0`, `Drizzle 0.45`), `ts-react` (`TypeScript 7.1` native compiler / `TS 6`, `React 19.3`), `web-platform` (`@webref/css 8.8`, `@webref/idl 3.88`, MDN BCD `8.1.14`), `python-backend` (`Django 6.1`, `Polars 2.2`, `pytest 9.2`, `Starlette 1.11`, `redis-py 8.2`, `FastAPI 0.168`), `python-data` (`Pandas 3.1`, `NumPy 2.5`, `SciPy 1.18`, `PyArrow 27.0`, `OpenCV 5.1`, `Pillow 13.0`, `sklearn 1.10`, `cryptography 51.0`), `node-core` (live **Node `v26.15.1` LTS** incl. `node:sqlite`), and `python-stdlib` (live **Python `3.15.3`** incl. `compression.zstd`, `annotationlib`, `tomllib`, `zoneinfo`).
  - **Curated HUB Packs (10):** `gpu-rocm-cuda` (`ROCm 7.14`, `PyTorch 2.16`, `Triton 3.9`, `CUTLASS 4.9`), `devops-infra` (`Kubernetes 1.38`, `Valkey 9.2` BSD, `DuckDB 2.0` MIT, `OpenTofu 1.13` MPL-2.0), `sql` & `sqlite` (`PostgreSQL 19`, `SQLite 3.55.0`), `rust` (`Rust 1.100.1` / Edition 2024), `go-systems` (`Go 1.27.5`), `java-dotnet` (`Java 25 LTS / 27`, `.NET 10 LTS / 11`), `mobile-ios-android` (`Swift 6.4`, `Kotlin 2.5`, `RN 0.89`, `Flutter 3.50`), `gamedev-embedded` (`Godot 4.8`, `SDL 3.5`, `Bevy 0.20`, `Zig 0.15`), and `lua` (`Lua 5.4` sandbox primary + `Lua 5.5` deltas).
  - **Provenance-Pinning Hygiene (2 Primary Packs):** Upgraded `file-formats-rfcs-primary` TOML spec `1.0.0` → **`1.1.0`** (`bcbbd1c1f0`) with concrete `repo_commit` SHAs across all 760 docs, and fixed `web-backend-frameworks-primary` to resolve concrete 40-char commit SHAs across all 6 repos instead of literal `"HEAD"`.
  - **Legacy Optional Snapshot Archived:** Pre-refresh v3.0.0 coding major versions (Node 22, Next 15, Zod 3, Vite 6, Prisma 6, Django 5, Polars 1, Python 3.14, etc.) archived as `legacy_v300_coding_snapshot.tar.gz` (`14,343` docs) for users maintaining older stacks.
  - **CPU Verification:** Verified `25/25` `EXACT` hits across updated versions via `cos_exec_cli` with `0` JSON parse errors and `0` stderr warnings; regenerated [`docs/KNOWLEDGE_BASE_CATALOG.md`](KNOWLEDGE_BASE_CATALOG.md).

### 5.5 Zero-YAML `.omni` Direct CLI Launch (`OMNI-ONLY — DO NOT UPSTREAM`)

- **1-Command Plug-and-Play `.omni` Launch (`core/fleet/config.{h,cpp}`, `core/fleet/fleet.cpp`, `core/main.cpp`):**
  - Starting in `v3.1.0`, self-contained `.omni` bundles can launch directly without a `radiance.yaml` file via `radiance /models/YOUR_MODEL.omni [--port N] [--host ADDR] [--tp N] [--check]` (or `-m` / `--model`), with `radiance.yaml` (`--config FILE`) remaining optional for multi-model fleets and custom tuning.
  - **Strict `.omni`-only gate:** Triggers solely on case-insensitive `.omni` paths (rejecting bare `.omni` dotfiles, directories, dangling symlinks, FIFOs, and other non-regular files) and verifies the 8-byte `OMNI\0\0\0\x01` container magic header when the file exists on disk (rejecting renamed `.rad` or invalid files with a clear error). Non-`.omni` paths (`.rad` files, Hugging Face directories/repo IDs) and unsupported flags strictly fall through to upstream `refuse_flags()` requiring `--config FILE`.
  - **Injection-safe structured synthesis & safe reload guard:** Synthesizes `rad::fleet::FleetConfig` directly via `config_parse()` (zero YAML string interpolation — immune to spaces, colons, quotes, newlines, or YAML syntax in paths), derives a clean served model ID from the container basename with a `"default"` alias (so both `"model": "default"` and the container's model ID work), and refuses `SIGHUP` / `POST /admin/reload` cleanly instead of reading a multi-GB binary `.omni` container.
  - Verified by `tests/omni_cli_launch_test.cpp` + `tests/fleet_config_test.cpp` (GCC Release + ASan+UBSan+LSan `detect_leaks=1`).

### 5.6 Zero-Score-Loss Thinking-Only Soft Loop Breaker (`OMNI-ONLY — DO NOT UPSTREAM`)

- **Surgical Thinking-Scoped Dual Detector (`core/think_loop_breaker.h`, `core/cvec.{h,cpp}`, `core/engine.{h,cpp}`, `core/sched/derive.cpp`, `core/server/metrics.{h,cpp}`):**
  - Runs **strictly inside the thinking phase** (`<think>` for Qwen/Gemma, `[THINK]` for NemoChonk Tekken v15, and `to=self<|message|>` for Muse Glimmer 1.5 ATEM) — **never** inspects or intervenes on visible answer, code, JSON, or tool-call tokens and **never** hard-aborts generation.
  - Zero decode hot-path heap allocations, 0 B GPU VRAM, O(1) per-token Rabin-Karp span ring (`1024` tokens) + stack-only open-addressed 64-bit 4-gram novelty set, gated by `loop_min_think_tokens` (default `1024`):
    - **Detector 1 (Verbatim Long-Span Cycle):** Fires when a trailing block of length `L ∈ [loop_min_span (32), 256]` repeats `>= loop_min_repeats (3)` non-overlapping times inside the 1024-token thinking ring (with exact token-by-token verification on hash matches).
    - **Detector 2 (Sustained Low-Novelty Window):** Fires when distinct 4-grams over the most recent `loop_window` (`512`) thinking tokens drop below `loop_novelty_threshold * loop_window` (`0.28 * 512`, i.e. `>72%` recycled 4-grams).
  - **Soft Two-Stage Escalation & Exact Stock Parity:**
    - When `loop_steer_expert >= 0` (two-stage mode), Stage 1 activates the configured brevity steering expert for `loop_grace_tokens` (`512`) while clearing the loop window (recovering cleanly without forcing exit if novelty returns); if the loop persists (or immediately when `loop_steer_expert < 0`), Stage 2 lowers the sequence's dynamic `think_exit` ceiling to `current_think_tokens` so existing smooth `think_exit` ramping and deterministic close (`</think>` / `[/THINK]` / `<|eom|>`) gracefully transition into a clean final answer.
    - Configurable via `.hats` `cast.think_exit` JSON (`loop_detect`, `loop_min_think_tokens`, `loop_window`, `loop_min_span`, `loop_min_repeats`, `loop_novelty_threshold`, `loop_grace_tokens`, `loop_steer_expert`) and the CLI/YAML escape hatch `--hats-think-loop-exit on|off` (default `off` globally unless enabled in `.hats` or explicitly turned `on`, keeping existing `v3.0.0` runs 100% bit-identical); `"control_vector": false` (`cvec_explicit_off`) bypasses 100% for exact stock A/B parity.
    - Pauses `Engine::issue_ahead()` cleanly whenever a loop intervention arms, resets state on slot free / turn boundary / thinking exit, logs concise `RAD_INFO` soft-exit events, and exports Prometheus counters `radiance:think_loop_triggers_total` and `radiance:think_loop_exits_total`.
  - Verified by `tests/think_loop_breaker_test.cpp` + `think_exit_effort_muse_test` + `hats_omni_test` + `config_test` + `omni_defaults_test` + `cvec_test` under GCC ASan+UBSan+LSan (`detect_leaks=1`, 0 leaks, 0 warnings).

### 5.7 Empirically-Verified `v3.1.0` Per-Model Profiles (`Muse Glimmer 1.5` & `NemoChonk`) (`OMNI-ONLY — DO NOT UPSTREAM`)

- **`museglimmer-1.5` (`arch: museglimmer` / `museglimmer_ktq` — `core/config/omni_model_profiles.{h,cpp}`, `core/config/omni_auto_defaults.cpp`):**
  - Promoted to `KvTestStatus::VerifiedI8` (`kv_cache_dtype = "i8"`) — backed by empirical proof: `27/27 (100%)` synthetic RULER (`32K/64K/128K`), `0.0006–0.0016` Top-20 KL (`99.55%` Top-1 @ 32K), `26/30` vs `25/30` Disjoint Dev, `2.2×` capacity (`6.6 KiB/tok`), `+38.8%` @ 64K decode.
  - Official sampling defaults: `T=1.0`, `top_p=1.0`, `min_p=0.005` (with exact 4-tier per-request precedence).
  - Auto-enables lossless `--draft-coupling on` + `--draft-verify block` (`ModelDraftPolicy::MuseBlockVerify`) when a DFlash2 drafter is present with `1 <= effective_n_spec <= RAD_MTP_COUPLE_MAX_ROUNDS (15)` and device coupled ops (`dflash_couple_propose` + `mtp_couple_verify`) — backed by `+15.0%` lossless speedup (`+17.5%` code, `4.172` tok/step across `N=1,324`, `0` leaks). Strictly respects explicit `--draft-coupling` / `--draft-verify` / `--draft-depth adaptive` / `--grammar-jump-forward on` / `--draft-suffix on` / `tree_pays` / `--no-omni-defaults` / `--deterministic` / KLD / calib / capture.
- **`nemochonk` (`arch: mistrallarge5` / `nemochonk_ktq` — `KvTestStatus::VerifiedFp8`):**
  - Added `KvTestStatus::VerifiedFp8` (`"verified-fp8"`) in `omni_model_profiles.{h,cpp}` and `resolve_kv_cache_policy()`, gated on `ctx.probe.kv_fp8_ok != 0` (safe lossless `bf16` fallback when a plugin does not advertise `kv_fp8_ok`, without advertising unsupported `fp8` or firing `i8` VRAM advisories).
  - Promoted `nemochonk` to `kv_cache_dtype = "fp8"` — backed by empirical proof: `18/18 (100%)` synthetic RULER (`32K/64K/128K`) vs `17/18` `bf16`, `20/20 (100%)` Disjoint Dev, `100%` Top-1 @ 1K, matching checkpoint native `dsa.fp8_kv_cache = 1`.
  - Official sampling defaults: `T=1.0`, `top_p=1.0`, `min_p=0.005`; strictly reverts to `bf16` under `--no-omni-defaults`, `--deterministic`, KLD/calib/capture, or explicit `--kv-cache-dtype bf16`; never matched via loose `model_name` token fallback.
  - Verified by `tests/omni_defaults_test.cpp` (13 suites / 1,221+ checks) + `config_test` + `think_loop_breaker_test` + `think_exit_effort_muse_test` + `omni_cli_launch_test` + `hats_omni_test` + `hats_route_sampling_test` under GCC ASan+UBSan+LSan (`detect_leaks=1`, 0 fails, 0 leaks) with unanimous R2 dual clean-context approval (Gemini Neon XHigh + Amazon Ergo 1.0, `0 P0, 0 P1`).

### 5.8 Final `v3.1.0` Engine Polish Fixes (`OMNI-ONLY — DO NOT UPSTREAM`)

- **Fix 1 (`P0`) — Short-Budget / Multi-Round `think_exit` Scaling (`core/cvec.h`, `core/engine.cpp`, `tests/think_exit_effort_muse_test.cpp`, `tests/cvec_test.cpp`):**
  - Introduces shared `cast_think_exit_resolve_budget()` used by both `cast_think_exit_boost()` and `Engine::stage_think_exit_rows()` / `issue_ahead()` (across `<think>`, Tekken `[THINK]`/`[/THINK]`, and Muse `<|eom|>`).
  - When `256 <= req_max_tokens <= cfg.reserve_output_tokens`, smoothly scales `eff_reserve = req_max_tokens / 2`, `eff_min_think = min(cfg.min_think_tokens, req_max_tokens / 4)`, and `eff_ramp = min(cfg.ramp_tokens, max(1, (req_max_tokens - eff_reserve - eff_min_think) / 2))`, evaluating scaled reserve directly on `gen >= bud.rstart` so even late-opening reasoning with preambles deterministically closes before `req_max_tokens` hits `0` (eliminating `37/37` multi-round `vis=0` deaths) while keeping `req_max_tokens > reserve` 100% bit-identical, `req_max_tokens < 256` inactive, and PID/`max_think_tokens` floors untouched.
- **Fix 2 (`P1`) — Turn 1 → Turn 2 Prefix-Cache Miss Fix Behind `radiance-omni-proxy` (`core/server/oai.cpp`, `tests/hats_route_sampling_test.cpp`):**
  - Replaces `has_tool_history` with fail-closed `has_client_tool_history` using the exact same `omni_*` predicate as `client_tools_present`: `omni_*` assistant `tool_calls` and their matching `role: "tool"` / normalized legacy `role: "function"` results keep `cast_suppress_steer == false` across turns (preserving identical KV prefix-cache salt from Turn 1 → Turn 2), while any non-`omni_*` client tool call, orphan/mismatched `tool_call_id`, or malformed `tool_calls`/`function_call` fails closed to `cast_suppress_steer == true` (with stale `call_id` cleared after legacy `role: "function"` normalization).
- **Fix 3 — VRAM-Tiered `VerifiedI6r` / `VerifiedI4rTight` Auto-KV Ladder (`core/config/omni_model_profiles.{h,cpp}`, `core/config/omni_auto_defaults.{h,cpp}`, `core/engine_bringup.cpp`, `core/engine.cpp`, `core/engine_server.cpp`, `arch/common/rad_block_attn_gated_q.h`, `arch/qwen35_fp8/qwen35_fp8.cpp`):**
  - Adds `KvTestStatus::VerifiedI6r` and `KvTestStatus::VerifiedI4rTight` (`allow_tight_vram_i4r`) with automatic fallback ladder `i4r` (on `<= 18 GiB` cards or `32 GB tp=1` cards leaving `< 6 GiB` post-weight KV headroom) → `i6r` → `i8` (e.g. Blackwell `libbw`, DFlash2 tree-verify `attn_paged_tree`, or non-`h256/gqa{6,12}` geometries) → lossless `bf16`.
  - Wires **`qwen35`** (`Qwen3.8-27B`, `head_dim=256, gqa=6`: `VerifiedI6r` + `allow_tight_vram_i4r = true`; `qwen35_bf16` fixed to pass `kv_block = 4` for `i6r`/`i4r`; untested `qwen35moe` split cleanly onto `UntestedSafeBf16`) and **`qwen3.8-flash-next`** (`qwen4exp`, `gqa ∈ {3, 6, 12}` via shared `effective_model_gqa()` across all 5 profile lookup sites + `hats_is_qwen_profile()`: `VerifiedI6r`, keeping `qwen4-35b-a3b` `gqa ∈ {4, 8}` on `VerifiedI8`).
  - Mirrors `--gpu-memory-mib` into `Engine::declare()` claimable VRAM, probes `attn_paged_tree` & QSA `block_size = 4` via `Registry::select(..., record=false)`, excludes off-card weights (`ngram`, RAM `token_embd`, disabled vision/drafters) with alias-deduplicated resident sizing, and reverts strictly to `bf16` under `--no-omni-defaults`, `--deterministic`, KLD/calib/capture, or explicit `--kv-cache-dtype`.
- **Fix 4 — `16 GB` Auto-Defaults Activation-Arena Guard (`core/config/omni_auto_defaults.cpp`, `core/engine_bringup.cpp`, `tests/omni_defaults_test.cpp`):**
  - Automatically caps `max_num_batched_tokens = 512` (shrinking the activation arena ~7.5× from ~4.35 GiB to ~536 MiB to prevent OOM and unlock 47K–168K context) when `omni_defaults` is active, `--max-num-batched-tokens` is unset, and effective per-card VRAM `<= 18 GiB` (including `--gpu-memory-mib 15360`), logged with opt-out hint `--max-num-batched-tokens 2048`. Strictly excludes media generators (`probe.gen_rows > 0`), embedding/reranker/classifier models (`is_embedding_model`), `--no-omni-defaults`, `--deterministic`, KLD/calib/capture, and explicit user overrides, with idempotent re-resolution.
- **Verification:** `8/8` GCC 15.2 ASan+UBSan+LSan (`detect_leaks=1`) suites PASS (`config_test`, `cvec_test`, `server_test`, `think_exit_effort_muse_test`, `think_loop_breaker_test`, `hats_omni_test`, `hats_route_sampling_test`, `omni_defaults_test`, 0 fails, 0 leaks) + `qwen35_bf16`/`qwen35_fp8` build PASS; unanimous R3 dual clean-context approval from **Gemini Neon XHigh** and **Amazon Ergo 1.0** (`0 P0, 0 P1`, 0 Claude calls).

---

## 6. Upstream Items Intentionally Skipped or Rejected (`DANGER` / Regressions)

- **Skipped / Rejected from `StillDeadcode/radiance` `v2.9.0..v2.11.0`:**
  - Upstream `libr4d/r4d_hc_bf16.hip` (`hc_role_wait` / `lds_barrier` — strictly inferior to Omni `0bb2b086`, kept at **0 diff lines**), `R2` (`vram_budget.cpp` / `kv.cpp` 32-token context collapse), `A1`–`A6` (`lds_barrier()` WGP L0 cache bugs, `@Code000` `block_context`/`kv_only_last_chunk`), `#1469` (unfixed QFN mid-depth draft regression), `#1506` (idle prefix reset), and deletions of `--checkpoint-dir` / `data/vectors/`.
- **Skipped from `keptn42/radiance-ktq`:**
  - RDNA4-specific out-of-tree delta kernel plugins (`libr4d_qwen4moe`, `libr4d_qwen4_prefill`, `libr4d_nemochonk`) — `qwen4_ktq`, `qwen35_ktq`, `museglimmer_ktq`, `gemma4_ktq`, and `nemochonk_ktq` run cleanly against stock ABI-52 `libr4d` + `ktqi` and clean-room Blackwell `libbw`.
- **Skipped from `feat/hats-per-route-sampling` (`74eaf9da` reverted in `aeeb603a`):**
  - `--client-tools-exclusive` (banned per real-world harness coexistence policy) and remaining-budget `tools=[]` stripping rewrite (KV-cache busting regression).

---

## 7. Unified `v3.1.0` Verification Summary (100% CPU-Only, `$0.00` Cloud Spend, ZERO Claude Calls)

| Verification Gate | Toolchain / Environment | Result |
|---|---|---|
| **GCC 15.2 Release CTests** | Host Linux (`RAD_WITH_HIP=OFF`, `RAD_WITH_CUDA=OFF`) | **25/25 PASS** (`abi_layout_test` ABI `52u`, `chatparse_muse_test`, `think_close_parser_test`, `think_exit_effort_muse_test`, `hats_omni_test`, `hats_route_sampling_test`, `cvec_test`, `omni_defaults_test`, `config_test`, `server_test`, `sched_test`, `place_test`, `shipped_plugins_test`, `museglimmer_test`, `mistrallarge5_test`, and all 5 KTQ arch+claim suites) |
| **GCC 15.2 Release `bw_selftest --cpu-dry-run`** | `bw_schema_probe.so` + `libref.so` | **384/384 PASS** (`0` failed, 100% op coverage) |
| **GCC 15.2 ASan+UBSan+LSan (`detect_leaks=1`)** | `RelWithDebInfo` + `-fsanitize=address,undefined` | **25/25 CTests PASS (0 errors, 0 leaks)** + **`bw_selftest --cpu-dry-run` 384/384 PASS (0 leaks)** |
| **Python Proxy & MCP Tests (`-W error::ResourceWarning`)** | `tests/test_omni_tool_proxy.py` + `tools/radiance_coproc_mcp/test_radiance_coproc_mcp.py` | **15/15 + 32/32 PASS** (`0` failures, `0` warnings; verified `--client-tools-exclusive` absent, `omni_*` tools coexist alongside caller tools, and top-level `reasoning_effort` / `reasoning` forwarded across single-turn & multi-round tool calls) |
| **Real NVIDIA Blackwell `nvcc -arch=sm_120`** | `nvidia/cuda:12.8.1-devel-ubuntu24.04` (`nvcc 12.8.93`) | **PASS** — `libbw.so` (`target=sm_120, schemas=180, kernels=228`); non-vacuous `ptxas -v`: **`0` spill stores / `0` spill loads across all 122 entry kernels** in `bw_ktqi.cu`, `bw_ktqi_moe.cu`, `bw_ple_vision.cu`, `bw_ar.cu` |
| **Blackwell `bw_selftest` + 5-way `rad-schemas` + `declare_matrix_test`** | Real `nvcc` `libbw.so` | `bw_selftest --cpu-dry-run` **384/384 PASS**; 5-way `rad-schemas` (`libref + libavx + spechub + bw_schema_probe + real libbw.so`): **408 shared ops, `0` disagree**; `RAD_DECLARE_MATRIX_ONLY=libbw declare_matrix_test`: **106/106 checks PASS, `0` device holes** |
| **Unified Release HIP `gfx1201` Runtime** | `radiance-pr-abc-toolchain:20261117` (Clang 24 / ROCm 7.16, CPU-only) | Full stripped runtime installed cleanly (**`744M`** `< 900 MB`: all CLI binaries, 5 KTQ plugins, `libr4d.so`, `ktqi.so`, `ktqquant.so`, `radiance-omni-proxy`, `radiance-coproc-mcp`, 86 domain offline KBs / 87 skillpack manifests) |
| **Kezi `#1433` `h128_gqa16` `gfx1201` Fatbin Audit** | `llvm-readelf --notes` & `llvm-objdump -d` on `r4d_attn_paged_h128_gqa16.hip.o` | **66/66 kernels = `0` VGPR/SGPR/scratch spills** (`NW=16` decode `143` VGPRs, `O_PSPLIT` prefill `155` VGPRs); **`448` `v_wmma_` instructions, `0` under `s_and_saveexec`** |
| **Staged HIP 6-way `rad-schemas` + `declare_matrix_test`** | Staged `libr4d.so` + `ktqi.so` + all plugins | 6-way `rad-schemas`: **405 shared ops, `0` disagree**; `RAD_DECLARE_MATRIX_ONLY=libr4d declare_matrix_test`: **142/142 checks over 9/9 suites PASS, `0` skipped, `0` device holes** |
| **Dual Clean-Context Integration Review** | **Gemini Neon XHigh** (`gemini-4-neon-xhigh`) + **Amazon Ergo 1.0** (`global.amazon.ergo-1.0`) — **0 Claude calls** | **APPROVE (`0 P0, 0 P1`)** from both reviewers (R3 sign-off after widening `r4d_selftest` `NW=16`/scratch-band coverage & respecting `"control_vector": false` in `tools_neutral`) |

### Pre-Merge Hardware Gate
- Before merging `feat/v3.1.0-integration` into `main`, run `bw_selftest --require-gpu libbw.so libref.so` on NVIDIA Blackwell (`sm_120`) hardware and GPU end-to-end smoke checks (`Qwen4-35B-A3B`, `Qwen3.8-27B`, `Gemma-4-31B-it`, `Muse-Glimmer-1.5-30B` incl. `r4d_selftest` `h128_gqa16` `NW=16` & `O_PSPLIT`, and `NemoChonk` KTQ) on AMD RDNA4 (`gfx1201`).
