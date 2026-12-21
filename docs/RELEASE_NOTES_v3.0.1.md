# `radiance-omni` `v3.0.1` Defensive Upstream Sync Release Notes (Wave 1 + Wave 2)

- **Target Repository:** `github.com/rkcth/radiance-omni`
- **Branches:**
  - Wave 1: `feat/v301-upstream-wave1-fixes` (branched off `origin/main` @ `2f5d957f`, `v3.0.0`, ABI `50u`)
  - Wave 2: `feat/v301-upstream-wave2-abi52-nemochonk` (branched off Wave 1 @ `c6a58430`, **ABI `52u`**)
  - EXL3 / KTQ (AMD RDNA4 + NVIDIA Blackwell `sm_120`): `feat/v301-exl3-amd-and-blackwell` (branched off Wave 2 @ `c265c266`, **ABI `52u`**)
  - Muse Glimmer 1.5 Tier-1 Flagship (AMD RDNA4 + NVIDIA Blackwell `sm_120`): `feat/v301-muse15-tier1-amd-and-blackwell` (branched off `feat/v301-exl3-amd-and-blackwell` @ `cd34f0d1`, **ABI `52u`**)
  - Default `reasoning_effort` Half-Context Thinking Cap & Muse Glimmer 1.5 `<|eom|>` `think_exit`: `feat/v301-think-exit-effort-cap-muse` (branched off `feat/v301-muse15-tier1-amd-and-blackwell` @ `e3f827d5`, **ABI `52u`**)
- **Upstream Audited Source:** `StillDeadcode/radiance` `v2.9.0` (`acd90986`) → `v2.11.0` (`127f1647`) + mandatory post-`v2.11.0` `#1501` hotfix
- **Plugin ABI:** **Bumped `50u → 52u` (`RAD_ABI_VERSION == 52u`)** in Wave 2, strictly append-only across `RadArchProbe` (`200 B`), `RadBatch` (`560 B`), and `RadGeneratorDecl` (`536 B`), preserving 100% of Omni ABI extensions (`sample_logit_bias`, `npack`, `mguard`, `softshield`, `RadControlVector`, `RadFilterBatch`, `RadCpuTail`, `RAD_STATE_DTYPE_SR_BIT`, `rad_batch_out_ids_identity`, `rad_ngram_layer_resolved`) with full Blackwell `libbw` ABI-52 schema/param parity (`rad-schemas`: **392 shared ops, 0 disagree** across `libref`, `libavx`, `spechub`, `libr4d`, `bw_schema_probe`; `bw_selftest --cpu-dry-run`: **299/299 PASS** under Release & ASan+UBSan+LSan).
- **Preserved Omni Protections:** Omni `0bb2b086` (`hc_role_wait` / `nd_chain <= 64u` in `libr4d/r4d_hc_bf16.hip`) untouched (**0 diff lines**); `--checkpoint-dir`, shipped `data/vectors/`, sparse signed `sample_logit_bias`, `omni-defaults`, `HATS`/`CAST v3`, `npack v1`, `mguard v2`, `coproc`, Omni `depth_greedy_` speculative gating, and cross-request multimodal `EncoderCache` + bidirectional vision prefix-rewind all preserved intact.

---

## 1. Imported Upstream Contributions — Wave 1 (Per-Contribution Attribution & Inline Omni Fixes)

### GPU / Quantization Correctness Strict Wins

- **`StillDeadcode/radiance#1260`** (reported by `@agrisci`, fixed by `Deadcode`) — Split-KV BF16 prefill barrier fix in `libr4d/r4d_attn_prefill_h256_gqa6.hip`:
  - Disables `O_LDSB` when `KVP && (OPT & O_PSPLIT)`, restoring a full block barrier around `load_tr_b128` writes to eliminate non-deterministic wrong outputs on `gfx1200`/`gfx1201` (direct Tier-1 `Gemma-4-31B-it` / `h256` correctness win).
  - *Omni verification:* Surgical 1-line port isolated from speculative `v2.10.0` tuning tweaks; HIP compile verified cleanly for `gfx1201` in `radiance-omni:v2.9.0`.
- **`StillDeadcode/radiance#1124`** (reported by `@ErikBAndersen`, fixed by `Deadcode`) — Clang 22 lane-divergent WMMA/shuffle sinking hardening in `libr4d/r4d_ggml_wmma.hip` + `libr4d/r4d_rmsnorm_quant_i8.hip` audit:
  - Enables `fetch-inactive` on `__builtin_amdgcn_permlanex16` (`swap16`) and expands `s_dd`/`s_db` to `[32]` with unconditional all-lane stores in `iq2w_moe_dx_kernel` so Clang 22 cannot sink the WMMA into a half-wave branch.
  - *Omni verification:* Confirmed `libr4d/r4d_rmsnorm_quant_i8.hip` (`r4dchain_ar_rmsnorm_quant_i8_sp`) in Omni `v3.0.0` already called `r4d_chain_wait()` (never regressed to `r4d_chain_wait_vec()`); HIP compile verified cleanly for `gfx1201`.
- **`StillDeadcode/radiance#1359`** (fixes `#1277`, `@naghs`) — Exact `-0.0f` sign preservation in IQ2/IQ3 sign grids (`libquant/lq_ggml_port.cpp`, `libquant/lq_ggml_gpu.hip`, `tests/quant_ggml_test.cpp`):
  - Replaces `>= 0` with `!std::signbit(...)` / `!__builtin_signbit(...)` across IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S (CPU + HIP), eliminating `+0.045` rms DC bias on FP4-origin experts with negative zeros.
  - *Omni verification:* Verified `-ffp-contract=off -fno-fast-math` is enforced on both CXX and HIP targets in `libquant/CMakeLists.txt`; `quant_ggml_test` (`an_exact_negative_zero_keeps_its_sign`) passes in Release + ASan/UBSan/LSan; `lq_ggml_gpu.hip` HIP compile verified.
- **`StillDeadcode/radiance#1357`** (fixes `#1339`, `@LazySaintDaniel`) — 2-rank 1-row `all_gather` destination offset and pitch validation in `libhalo/halo_ar_gather_2rank.hip`:
  - Separates `row16 <= 0` (`who * (dp16 > 0 ? dp16 : n16) + k`) from `row16 >= n16` (`who * n16 + k`), supports `dtype == 3` (`esize = 1`), and validates `dpitch` for single-row gathers.
  - *Omni verification:* HIP compile verified cleanly for `gfx1151` in `radiance-omni:v2.9.0`.

### Tier-1 Qwen4 / QFN & Scheduler / Tiering Fixes

- **`StillDeadcode/radiance#1388`** (`@ErikBAndersen`) — Flat wide-row normalization for Qwen4 MTP entry (`arch/qwen4exp_fp8/rad_block_mtp_hc.h`, `tests/arch_test.cpp`):
  - Changes `MtpHcBlock::ngroup` from `hc` (4 per-stream norms) to `1` (single flat `GemmaRMSNorm(hc * hidden_size)`), matching vLLM/SGLang Qwen4 MTP semantics.
  - *Omni additions:* Added explicit `pint(mtp_enter, "ngroup") == 1` assertion and updated pinned `qwen4exp_fp8` graph/step hashes in `tests/arch_test.cpp`.
- **`StillDeadcode/radiance#1319`** (`@ErikBAndersen`) — Clamp chain draft verify length to GDN anchor replay record capacity (`core/sched/scheduler.{h,cpp}`, `tests/sched_test.cpp`):
  - Computes `verify_rows_` from `rad_gdn_anchor_tmax(head_k, head_v)` for `gdn_*` ops using `state_form == "anchor"`, clamping chain draft verify windows (`suffix_propose` and `resolve_decode_draft_locked`) so recurrent updates never leave state/output unwritten.
  - *Omni hardening:* Also mirrored the `verify_rows_ - 1` chain clamp into Omni's `Scheduler::peek_decode_draft_want_locked` using the exact same pure-tree predicate (`(!ngram && !suffix && !gjump) && s.draft_tree`) in both `resolve_decode_draft_locked` and `peek_decode_draft_want_locked`, and skipped `optional_declined || lora_declined` ops when computing `verify_rows_`.
- **`StillDeadcode/radiance#1324`** (`@opticblu`) — `mtp-draft-head-q2={on,auto,off}` plugin option in `arch/qwen4exp_fp8/qwen4exp_fp8.cpp`:
  - Default `on` preserves existing behavior; `auto` skips the 2-bit MTP draft head on unreranked multi-rank vocabularies (`world > 1 && !vocab_head_sharded(g)`); `off` always falls back to full `lm_head` and cleanly refuses `--draft-coupling on` with `RAD_E_UNSUPPORTED`.
  - *Omni verification:* Added `qwen4exp_mtp_draft_head_q2_option` in `tests/arch_test.cpp`.
- **`StillDeadcode/radiance#1346`** (reported by `@alreadyghost`, fixed by `Deadcode`) — `core/place/mover.cpp` `file_stage_reserve` double-subtraction check:
  - *Omni audit note:* Verified Omni `v3.0.0` was already immune (`mover.cpp` computes `file_host_need` directly and subtracts it once from `spare_host`); no regression present.
- **`StillDeadcode/radiance#1347`, `#1348`, `#1349`** (reported by `@alreadyghost`, fixed by `Deadcode`) — `prefill-span` arena ladder cap, off-interval follow-up spanning, and pure-prefill heat/deposit isolation (`core/engine_bringup.cpp`, `core/sched/scheduler.cpp`, `core/runtime/ctx.{h,cpp}`, `core/place/heat.{h,cpp}`, `core/place/mover.{h,cpp}`, `core/place/stager.{h,cpp}`, `core/engine.cpp`):
  - `#1347`: Caps probed activation arena levels at `min(span_rows, cfg_.max_tok)` so levels above the span never lend away the prefill stager's ring.
  - `#1348`: Allows off-interval follow-up prefills (`--prefix-resume nearest`, `!geo_.exact`) to span to an interval-aligned end instead of splitting into an extra short chunk.
  - `#1349`: Tracks pure-prefill routing histograms (`Ctx::last_histogram_prefill`), skips heat decay/credit during pure prefill while preserving routing telemetry (`HeatEngine::observe(..., prefill=true)`), and suppresses SSD→pool deposits during pure prefill (`FileStager::deposit_` → `Mover::stage_file_units(..., allow_deposit)`).
  - *Omni additions:* Added `heat_pure_prefill_updates_telemetry_without_decaying_decode_heat` in `tests/place_test.cpp` and updated `prefill_chunks_span_intervals_on_the_same_pieces` in `tests/sched_test.cpp` for both `nearest` and `exact` resume modes.

### Security, Reliability, Multimodal & Grammar Hardening

- **`StillDeadcode/radiance#1366`** (reported by `@demilenos`, fixed by `Deadcode`) — Residency-map clear error checking in `core/kvstream/stage.cpp`:
  - Checks all three `rad_memset_async` return codes when clearing `ks->res`, `ks->slot_block`, and `ks->slot_state`, logging `RAD_ERR` and calling `rad_step_fail()` on failure instead of silently swallowing errors.
- **`StillDeadcode/radiance#1367`** (reported by `@nobiscuit-dev`, fixed by `Deadcode`) — Per-request oversized/malformed media isolation (`core/engine_mm.cpp`, `arch/deepseek41/ds41_vision.h`, `core/sched/scheduler.{h,cpp}`):
  - Splits DeepSeek-V4.1 vision merged-row overflow into its own error message, enforces `max_r` and `max_segs` pass caps in `Engine::run_encodes()`, validates per-segment patch/row bounds before building a pass, and isolates bad items via `Scheduler::fail_media_item()` instead of crashing the entire engine.
  - *Omni hardening:* Validated per-segment bounds BEFORE allocating host `embd`/`aux_embd` buffers (preventing OOM on oversized single-segment items), promoted live `same_batch_dups` duplicates to canonical if their original canonical item is cancelled by a sibling failure, extended `fail_item()` to fail duplicates of a failed canonical item, validated encoder declaration invariants before the item loop, deleted copy/move on `Engine::PinnedBytes`, added integer-overflow guards on `plane_bytes`/`host_bytes` and bounds checks (`k < t.rows`) on typed-span assembly, and added `fail_media_item_isolates_bad_request` in `tests/sched_test.cpp`.
- **`StillDeadcode/radiance#1322`** (`@a935027590`) — Prefix-cache media skip toggle and pinned encoder readback (`core/config.cpp`, `core/rad_core.h`, `core/engine.h`, `core/engine_mm.cpp`, `core/sched/scheduler.cpp`, `docs/GUIDE.md`):
  - Adds `--prefix-cache-media-skip BOOL` (default `true`) and `Engine::PinnedBytes enc_readback_` reusable pinned D2H landing buffer for encoder outputs (avoiding synchronous pageable staging bounces).
  - *Omni integration:* Wired `cfg_.prefix_cache_media_skip` cleanly into Omni's existing bidirectional-rewind-aware `media_ready` / `media_ready_for_hit` / `EncoderCache` path (omitting redundant dead `probe_cached` / `include_host` plumbing since Omni's `admit_one` already resolves & restores host-tier hits before gating media).
- **`StillDeadcode/radiance#1317`** (`@amyskippy`) — Non-null MCP tool argument GBNF support (`vendor/llama/common/json-schema-to-grammar.cpp`, `vendor/UPSTREAM`, `vendor/SHA256SUMS`, `tests/gbnf_test.cpp`, `tests/chatparse_test.cpp`):
  - Supports `{"not":{"type":"null"}}` (with optional sibling `type` / annotations) in both JSON-schema-to-GBNF conversion and `common_schema_info::allowed_types()`, while continuing to refuse general `not` complements.
  - *Omni verification:* `sha256sum -c vendor/SHA256SUMS` 100% OK; `gbnf_test_shard0..3` and `chatparse_test` (`qwen4_mcp_tool_accepts_non_null_argument_schema`) pass in Release + ASan/UBSan/LSan.
- **`StillDeadcode/radiance#1305`** (`@keptn42`) — Skip declined optional/LoRA ops in `Ctx::bind_ops()` host domain check (`core/runtime/ctx.cpp`).

### Format, Converter, Architecture & Offline QA Wins

- **`StillDeadcode/radiance#1355`** (`@ErikBAndersen`) — Multi-file split GGUF reader (`core/format/checkpoint.{h,cpp}`, `docs/TOOLS.md`, `tests/checkpoint_test.cpp`, `tests/gguf_writer.h`):
  - Opens `<prefix>-00001-of-0000M.gguf` and loads all sibling parts into a unified tensor namespace while validating `split.no`, `split.count`, `split.tensors.count`, and duplicate tensor names.
  - *Omni security hardening:* Added `split.count <= 65535`, `0 <= split.no < split.count` (preventing signed-overflow UB on `no + 1`), `total >= 0`, required `split.tensors.count` presence on sibling parts, and full rollback of `tensors_`/`index_`/`gguf_parts_` on partial split load failure, with unit test coverage in `tests/checkpoint_test.cpp`.
- **`StillDeadcode/radiance#1391`** (`@ErikBAndersen`) — Llama 3 rotary frequency scaling (`rope_type: llama3`) in `llama_fp8` (`arch/common/rad_arch.h`, `arch/common/rad_block_attn_q.h`, `arch/common/rad_block_dflash2.h`, `arch/llama_fp8/llama_fp8.cpp`, `tests/arch_test.cpp`, `tests/yarn_test.cpp`):
  - *Omni hardening:* Propagated `llama3_*` rotary parameters in both `decl_rotary()` and `decl_rotary_opt()` in `arch/common/rad_arch.h` (ABI-50 `abi/rad_yarn.h` and `abi/rad_op_schemas.h` already carry `RadLlama3` / `llama3_*`).
- **`StillDeadcode/radiance#1400`** (`@ErikBAndersen`) — Serve `model_type: mistral` in `llama_fp8` with `sliding_window` safety check (`arch/llama_fp8/llama_fp8.cpp`, `docs/ARCHITECTURES.md`, `tests/arch_test.cpp`).
- **`StillDeadcode/radiance#1403`** (`@ErikBAndersen`) — Tied output head / embedding table deduplication (`core/format/radfile.{h,cpp}`, `tools/rad_convert.cpp`, `tests/convert_test.cpp`, `tests/engine_e2e_test.cpp`, `tests/format_test.cpp`):
  - Adds `RadWriter::add_same_as()` so tied `output.weight` and `token_embd.weight` share a single data section copy inside `.rad` containers.
- **`declare_matrix_test` (ABI-50 Wave 1 subset)** (`Deadcode`) — Offline cross-backend real-recipe declaration matrix test (`tests/declare_matrix_test.cpp`, `tests/CMakeLists.txt`, `core/plugin/{registry.h,loader.cpp}`, `core/build/{rad_build.h,rad_builder.cpp}`):
  - Adds `Registry::set_skip_open()` (also skipping `rad_plugin_close()` on teardown so plugins never observe `close()` without `open()`) and `Builder::set_allow_unsized_sources()` to verify zero device-band misses offline across `qwen4_35b_a3b`, `qwen35_dense_and_moe`, `gemma4`, and `ernie55` (`ernie55-iq8r.recipe`).

---

## 2. Imported Upstream Contributions — Wave 2 (ABI 52, `libbw` Sync, NemoChonk + `#1501`, Hardened RDNA4 Core/Block)

### ABI `50u → 52u` & Blackwell `libbw` Schema/Param Sync

- **`StillDeadcode/radiance` `v2.10.0` → `v2.11.0` ABI `50u → 52u`** (`Deadcode`) — `abi/{rad_abi.h,rad_abi_layout_rows.h,rad_builder.h,rad_encoding.h,rad_planes.h,rad_runtime.h,rad_op_schemas.h}`, `core/build/rad_builder.cpp`, `tests/{abi_layout_test.cpp,abi_layout_table.h}`:
  - Appends ABI-51/52 fields (`RadKVStream::covered`, `RadBatch::mm_cu`, `RadArchProbe::n_draft`, `RadGeneratorDecl` audio fields) and merges all 483 op schemas while keeping every Omni schema and struct extension intact.
  - *Omni fixes/additions:* Added link-complete ABI-52 builder definitions (`rad_audio_kind`, `rad_gen_recommend`) in `core/build/rad_builder.cpp`, updated `Ctx::pass_key` to disable pass recording when `b->mm_cu != nullptr`, regenerated the 1,099-row C11/C++ ABI parity table (`abi_layout_test`: **61/61 PASS**), and synced `libbw/` (`bw_rows.cpp`, `bw_shapes.cpp`, `bw_rope_kv.cu`, `bw_gdn.cu`, `bw_fp8_quant.cu`, `bw_mhc.cu`) with fail-closed validation on new ABI-52 optional parameters (`rope_dim`, `dil`/`causal` with legacy `causal=1` default, `gate_cap`/`up_cap`/`ue8m0`, `det ∈ {0, 1}`). Mirrored matching `dil`/`causal` and `rope_dim` fail-closed guards into `libgeneric/gen_encoder_bf16.hip` (`gen_rad_conv1d_dw`) and `libr4d/r4d_model_bf16.hip` (`kv_store_geom`).

### Mistral NemoChonk (`arch/mistrallarge5`) + Mandatory `#1501` TP2/TP4 Hotfix

- **`StillDeadcode/radiance#1394` & `#1387`** (`@hazyumps`, `Deadcode`) — Full Mistral NemoChonk-Nano-95B-A7B-Preview (`arch/mistrallarge5`) support across CPU (`libref`, `libavx`) and RDNA4 (`libr4d`), including Gated DeltaProduct (`gdp`), SDSA sparse MQA (`sdsa`, `attn_mqa_sparse_h256`), 3-stream wide residual (`wres`), MXFP4 shortcut MoE (`moe_mxfp4`), `quant_pow2_e4m3`, `kv_store_fp8ds`, Tekken v15 tokenizer (`digit_run_only`), Pixtral vision (`mm::VisionConfig::pixtral_mistral_common`), native `params.json` checkpoint reader, MTP drafter, recipes (`data/recipes/nemochonk-nano-*.recipe`), chat template (`deploy/chat-templates/mistrallarge5.jinja`), and all 5 NemoChonk test suites (`mistrallarge5_test`, `mistrallarge5_moe_test`, `mistrallarge5_sdsa_test`, `mistrallarge5_vision_test`, `mistrallarge5_chat_test`):
  - *Omni hardening:*
    - Extracted NemoChonk's new 2-rank all-reduce kernels into standalone `libr4d/r4d_ar_wres_write.hip` and `libr4d/r4d_ar_gather_i8g.hip` so Omni's hardened `r4d_ar_oneshot_2rank_exact.hip` and `r4d_fused_quant.hip` remain cleanly isolated (adding only a 1-line `ue8m0 != 0` guard in `r4d_fused_quant.hip`).
    - Hardened `libr4d/r4d_ar_entry.hip` across all 3 NemoChonk AR entry points: strict `world_size`/`dtype`/`wire != 0`/`M <= INT_MAX`/aliasing/stride checks, `M * (n/8)` overflow-proof scratch check, 4-byte `q`/`sc` alignment (`RAD_E_ALIGN`), null-data optional output (`ob`/`xo`) normalization + 16-byte `ob` alignment check preventing bogus windowed pointers, and post-validation `traffic_uncounted_rank()`.
    - Hardened `libr4d/r4d_gemm_i8a8.hip` (**A4-4**): unified `i8_kpar_check_w_and_align` validating rank-2 contiguous `[N, K]` weights and 16-byte aligned `[N, K/kBlock]` scales across `gated`, `quant_fp8`, and `relu2_had_i8g`.
    - Ported `s_wait_dscnt 0` under `__GFX12__` in `libr4d/r4d_common.h` and `libr4d/r4d_ar_seq.h` (strictly LDS-only, zero global-memory `lds_barrier` misuse).
    - Hardened `core/format/checkpoint.cpp` (`meta_from_params_json`) and `core/mm/processor.{h,cpp}` (`resize_area_cv` / `pixtral_mistral_common` bounds checks).
    - Kept Omni's `depth_greedy_` adaptive speculative gating intact in `core/engine_draft.cpp` / `plugin/spechub/spechub.h` (preventing `#1469` QFN regression).
    - Updated `tests/declare_matrix_test.cpp` (`25/25 PASS` including `mistrallarge5` TP1/TP2/TP4, `qwen4_35b_a3b`, `qwen35_dense_and_moe`, `gemma4`, `ernie55`).
- **`StillDeadcode/radiance#1501`** (`@vick2djax`) — **MANDATORY P0 TP2/TP4 WMMA `EXEC` barrier** in `libr4d/r4d_attn_mqa_sparse_h256.hip`:
  - Adds `asm volatile("" : "+v"(sacc0), "+v"(sacc1));` (Site 1, `L640`) and `asm volatile("" : "+v"(sacc));` (Site 2, `H8` path, `L1082`) immediately before `if (n < 8)` so ROCm 7.2 LLVM cannot sink `v_wmma_f32_16x16x16_bf16` under a masked `EXEC` branch at `TP=2` (`H=8`) or `TP=4` (`H=4`).
  - *Omni verification:* Non-vacuous `llvm-objdump` audit of the compiled `gfx1201` fatbin (`43,667` disassembly lines, `186` `s_and_saveexec`, `52` `v_cmpx`/`s_and_b32 exec`): **`128` `v_wmma_f32_16x16x16_bf16` instructions, `0` under `s_and_saveexec` OR `v_cmpx` OR `s_and_b32 exec`**.

### Hardened Core & RDNA4 Block Improvements

- **`StillDeadcode/radiance#1364`** (`@demilenos`, `Deadcode`) — Covered-ring prefill (`core/kvstream/{stage.cpp,mirror.{h,cpp},bind.cpp}`, `core/sched/batch.{h,cpp}`, `core/runtime/ctx.{h,cpp}`, `core/engine.cpp`, `core/mem/kv.h`):
  - Keeps in-ring prefills in `KVView::Ring` with exact `copy_runs` prefill ranges when the ring covers the group's held blocks.
  - *Omni hardening (caught by dual Opus 5.5 + Neon XHigh review):*
    - Made the main thread (`BatchBuilder::build()`) the sole writer opening `cov_gate_` / resetting `cov_ident_`, deferred via `PendingCov` until all rank uploads and derivations succeed, and strictly guarded by exact deduplicated `step_unique_blocks == kv.held_blocks(gi)` + `bt_max_id < slots` + `held_top_blocks <= slots`.
    - Added worker-authoritative `KVPoolBinding::ring_ident_ok` (set only after a completed `cov == 2` reset; cleared on any `cov == 0` entry, `was_dirty`, or error across any group in the batch via `close_all_cov_gates()`), failing closed (`rad_step_fail`) on any `cov == 1` entry without completed identity reset or any `cov == 2` wipe/prefill/non-identity error; rejected over-ring `n_blocks > slots` in `cov == 2` override mode.
    - Eliminated all worker-thread reads of `KVManager::held_blocks()` and all worker-thread `set_stream_gate(gi, true)` writes (preventing TP>1 rank races and look-ahead Stage-pass clobbers).
    - Closed `cov_gate_` on the main thread on every `covered == 0` step, added `!stream_past_ring` to `in_ring_draft_hist`, monotonically latched `past_ring` for `!in_ring` draft passes, broke `cov_ident_` in `Engine::stream_probe_take` on any non-covered miss (`dm > 0`), and backed `StageState`'s `ramp_host`/`heat_host` with persistent non-copyable pinned buffers (`RAD_MEM_HOST_PINNED`) synced before reallocation.
- **Hardened `core/place/stager.{h,cpp}` (R3 Fix)** (`Deadcode` + Omni R3 hardening):
  - Uses `span_of_` in **both** `before_op` and `after_op` with `active_li_` / `cur_entry_` tracking (removing dead `last_of_`), plus a 3-pass R3 regression test in `tests/place_test.cpp` covering skipped-`first_op` layer entry.
- **Hardened `arch/common/rad_block_moe_q.h` (A3-1 Fix) & `arch/common/rad_glm_tp.h`** (`Deadcode` + Omni A3-1 hardening):
  - Enforces `!act_bf16()`, `all_classes_fmt` across all `k < ncls`, `rad_decl_op_optional`, calibration + `down_eff.cq()/cs()` + `!gq_exp.silu_only` guards on `op_gu_gated` / `active_rows_buf`, and verified `moe_gather` skips dropped (`inv == -1`) EP tail slots under `ep_no_tail`.

---

## 3. EXL3 / KTQ Phase 1 Dense MVP — AMD RDNA4 & NVIDIA Blackwell (`sm_120`)

### Upstream Source & Attribution

- **Imported from `keptn42/radiance-ktq` (`ktq-2.11.0-r0.7.2`, commit `c4ce448`)** — Apache-2.0 (`NOTICE` & `LICENSES/NOTICE-radiance-ktq`) + MIT (`LICENSES/MIT-exllamav3.txt`, `LICENSES/MIT-ggml.txt`):
  - **Original Authors / Attributions:** `keptn42` (`radiance-ktq` plugins, `ktqi` RDNA4 kernels, `gemma4_ktq`, `ktqquant`, `ktqimport`, `ktq_arch`), `Deadcode` (`radiance` core/ABI/architecture), `Hero422` (bit-ring decode / quantization work), `Dylan Johnston` (EXL3/KTQ contributions), `Turboderp` (`ExLlamaV3` quantization & trellis codebook), and `Nunze` (quantization contributions).
  - Full upstream Apache-2.0 §4(b)/(d) compliance preserved: verbatim `LICENSES/NOTICE-radiance-ktq`, `LICENSES/MIT-exllamav3.txt`, root `NOTICE` updates, and per-file `SPDX-FileCopyrightText` + modification notices on every modified upstream file.

### Inline Omni Additions, Fixes & Blackwell (`sm_120`) Port

- **Part A — AMD RDNA4 (`ktqi.so` + `gemma4_ktq.so` + `ktqquant.so`), Wave 2 ABI-52, Omni HATS/CAST v3+ & `libref` CPU Oracle:**
  - Integrated `plugin/ktqimport/`, `plugin/ktq_arch/`, `plugin/ktq_tests/`, `plugin/ktqi/`, `plugin/gemma4_ktq/`, and `plugin/ktqquant/` cleanly on **ABI 52** (`RAD_ABI_VERSION == 52u`), removing the superseded `plugin/gemma4_exl3` and `plugin/exl3quant` plugins (preserving `plugin/exl3i` and `plugin/qwen35_exl3`, with configure-time & install-time stale `.so` cleanup).
  - **Omni HATS/CAST v3+ wiring in `plugin/gemma4_ktq/gemma4_ktq.cpp`:** Mirrored `arch/gemma4/gemma4.cpp` with `HcCastRoute cast_route`, `HcCastAdd cast_add`, `m.b_cast_on`, all 6 fused-junction / sandwich-AQ disable guards extended to `!m.b_proj_on && !m.b_cast_on`, FV-A3 elision guard, and `step()` ordering; verified by non-vacuous tests in `gemma4_ktq_test` and `declare_matrix_gemma4_ktq`.
  - **CPU Reference Oracle (`libref/ref_ktqi.cpp`):** Implemented `ktqi_dense`, `ktqi_actq`, `ktqi_nt_prep`, and `ktqi_rerank` (registered in `libref/ref_registry.cpp` with `ref_ktqi_rerank` family `"select"` and R16 identity layout/relayout/unrelayout hook `ref.ktqi.rows.r16`), 128-row streaming decode (`std::bad_alloc -> RAD_E_NOMEM`), direct k-major rerank indexing, alignment-safe `std::memcpy` on `RAD_U8` buffers, zero-block `scale = 0.0f`, exact AMD `nt.c` non-lossy `use_a8` dispatch parity, standalone out-of-tree CMake SDK build support, and full `docs/OPS.md` documentation.
  - **RDNA4 `gfx1201` HIP verification (CPU-only build):** `ktqi.so` (`72M`), `gemma4_ktq.so` (`971K`), `ktqquant.so` (`309K`) built cleanly (`llvm-readelf` / `llvm-objdump`: **571 kernels, 8,592 `v_wmma_` instructions, 0 VGPR/SGPR spills**); `rad-schemas` reports **396 shared ops, 0 disagree** across `libref`, `libavx`, `spechub`, `libr4d`, `ktqi`, and `bw_schema_probe`.
- **Part B — Clean-Room NVIDIA Blackwell (`libbw`, `sm_120`) Phase 1 Dense MVP (`libbw/bw_ktqi.{h,cu}`, `libbw/bw_ktqi_layout.cpp`):**
  - Exact `KTQI_IFACE_VERSION 10` schema parity (**0 disagreements** with `ktqi.so` and `libref.so`):
    - `ktqi_dense`: `bw_ktqi_mad_gemv_kernel<1|2|4|8>` (`a8g128` `dp4a.u32.s32` + deterministic Split-K + `r16` + `row0`/`rec_rows` + stacked `suh1`), `bw_ktqi_mad_imma_kernel<16|64>` (decode-once SMEM + `m16n8k32` IMMA + Split-K), `bw_ktqi_f16_hmma_kernel` (`m16n8k16` FP16 HMMA + Split-K), and `bw_ktqi_splitk_epilogue_kernel` (deterministic Split-K reduce + `FWHT-128` + `svh` + `r16`).
    - `ktqi_actq`: `bw_ktqi_actq_elem_kernel` & `bw_ktqi_actq_rmsnorm_kernel` (1..6 planes, all 7 fused `pre` modes, sandwich `res`/`xo`/`post`/`scale`/`limit`/`post_eps`, `int8` & `xb`, zero-block `scale = 0.0f`).
    - `ktqi_nt_prep`: `bw_ktqi_nt_prep_f16_kernel` (single-read multi-`suh` `FWHT-128 -> [planes][K] f16` with exact single-rounding `__double2half((double)v * (double)kKtqiRS)`).
    - `ktqi_rerank`: `bw_ktqi_rerank_score_kernel` (256-thread exact `ktqi_rerank.h` `cc->tq->rt` `fmaf` order + race-free two-phase cone reduction) + `bw_ktqi_rerank_sort_kernel` (in-place safe deterministic rank sort).
  - **No-Lossy-Defaults compliance:** Matches AMD `nt.c` dispatch (`mad_gemv_rows` + `T >= 129` IMMA gate; FP16 HMMA below `T = 129` for `a8t`/`a8g256+`).
  - **Real `nvcc -arch=sm_120` compilation (`nvidia/cuda:12.8.1-devel-ubuntu24.04`, CPU-only):** `0` errors, `0` warnings in `bw_ktqi*`; `ptxas -v` confirms **ALL 28/28 `sm_120` kernels have `0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`**.
  - **Verification (`100%` CPU-only, dual-reviewed & approved by Opus 5.5 + Neon XHigh with `0 P0 / 0 P1`):** `bw_selftest --cpu-dry-run` **349/349 PASS** (including 50 new KTQ cases across all 8 bitrates `0.5..8.0`, Split-K, `GEMV<1/2/4/8>`, poisoned external buffers, zero-blocks, bit-exact `nt_prep`, in-place `rerank`), CTest **21/21 PASS**, ASan+UBSan+LSan **100% PASS (0 leaks)**, standalone out-of-tree `libref` SDK build PASS, `declare_matrix_gemma4_ktq` **14/14 PASS** (36/36 weights KTQ, 0 `gemm_nt`).
  - **Pre-merge hardware gate:** Before merging to `main`, run `bw_selftest --require-gpu libbw.so libref.so` on NVIDIA Blackwell (`sm_120`) hardware and GPU smoke tests on AMD RDNA4 (`gfx1201`).
- **Part C — `plugin/qwen35_ktq` (`qwen35_ktq.so`, Qwen 3.5 / 3.6 / 3.8 Dense + MoE EXL3/KTQ Loader with Omni HATS/CAST v3+ Wiring):**
  - **Imported from `keptn42/radiance-ktq` (`ktq-2.11.0-r0.7.2`, commit `c4ce448`)** (`keptn42`, `Deadcode`, `Hero422`, `Dylan Johnston`, `Turboderp`):
    - Multi-claim ABI-52 plugin (`qwen35_ktq.so`) claiming `("qwen35", "ktq")`, `("qwen35moe", "ktq")`, `("qwen35", "exl3")`, and `("qwen35moe", "exl3")` with `RAD_ARCH_CLAIM_NO_IMPORTS`, supporting `Qwen3.8-27B` `3.50 bpw` EXL3 (`Hero422/qwen3.8-27b-exl3-v3-rad` via legacy `"exl3"`/`"exl3i"`/`"exl3.act.*"` dual-read compatibility), DFlash2 (`ktqi_rerank` + `embed_ktqi`), DFlash1, native MTP, and BF16 Vision.
    - Cleanly supersedes legacy `plugin/qwen35_exl3` (`qwen35_exl3.so` / `qwen35moe_exl3.so`), with configure-time and install-time stale `.so` cleanup in `CMakeLists.txt` and updated `tests/shipped_plugins_test.cpp` selection keys.
  - *Omni fixes, HATS/CAST v3+ wiring & hardening (dual-reviewed & approved by **Gemini Neon XHigh** + **Amazon Ergo 1.0**, `0 P0 / 0 P1`, ZERO Claude calls):*
    - **Omni HATS/CAST v3+ wiring (`plugin/qwen35_ktq/qwen35_ktq.cpp`):** Added `HcCastRoute cast_route`, `HcCastAdd cast_add`, `m.b_cast_on`, `Layer::steered()`, PID token-gate flag (`cast_flags & (1u << 28)`), SoftShield tap guard (`hc_cast_softshield_layer`), `!has_cvec_ctrl` TP2 `pipe_on` disable, last-layer `!steered()` FV-A3 elision guard, and steered-layer residual/collective flush (`defer_here` on dense, `add_out` on MoE) before `proj -> cast_route -> cast_add -> drafter tap`.
    - **Upstream P0 bugfix (`step_pipelined` TP2 VLM unsharded embedding doubling):** Gated `m.embed.op_ar` on `!unsharded_embed` (`!(tok_bits || tok_m || host_table.active())`) in `step_pipelined()`, preventing text-only TP2 prefills (`T >= 1024`) on VLM containers with `embed_ktqi`/`embed_tq`/host tables from summing `x + x = 2 * x`.
    - **Upstream P0/P1 bugfix (`shape_probe` slot safety + TP2 decode arena parity):** Replaced unchecked `g_model[slot]` access during `shape_probe` with a validated `live_slot` check (`slot >= 0 && slot < MAX_SLOTS && g_model[slot].g.max_tok > 0 && g_model[slot].g.world == g.world`), preventing OOB reads on sentinel slots while preserving `pipe_cu` buffer parity in `Engine::probe_arena_levels()` for `max_tok < kPipeMinRows`.
    - **Blackwell TP2 zero-device-hole fix (`qwen35_ktq.cpp` & `rad_block_mtp_ktq.h`):** Switched optional R16 replicated-head span `all_gather(..., row=Vr/8)` from `RAD_OP` to `RAD_OP_OPT` + `rad_op_resolved`, keeping full span-gather on `libr4d+ktqi` while cleanly falling back to replicated `op_logits` with `0` device holes on `libbw` TP2.
    - **Additional hardening:** Added `k <= INT64_MAX / k` overflow guard in `probe()` (`enc_merge`), recognized `embed_ktqi` in `core/place/planner.h::is_embedding_table()` (plus `planner.cpp`, `engine_bringup.cpp`, and `tests/place_test.cpp`), and expanded `qwen35_ktq_test`, `qwen35_ktq_claim_test`, and `declare_matrix_qwen35_ktq`.
  - **Verification (`100%` CPU-only):**
    - GCC Release: `qwen35_ktq_test`, `qwen35_ktq_claim_test`, `abi_layout_test`, `place_test`, `shipped_plugins_test` — **5/5 PASS**.
    - GCC ASan+UBSan+LSan (`detect_leaks=1`): **100% PASS, 0 failures, 0 leaks** (`shipped_plugins_test` 1527/1527 checks).
    - Real `nvcc -arch=sm_120`: `rad-schemas` (**159 shared ops, 0 disagree**); `RAD_DECLARE_MATRIX_ONLY=libbw declare_matrix_test` — **54/54 checks PASS, 0 device holes** (including `Qwen3.8-27B` `3.50 bpw` legacy `exl3`/`exl3i` TP1+TP2, DFlash2+`embed_ktqi`, BF16 Vision, HATS/CAST v3+ `A+B`, and `Qwen3.5-35B-A3B` MoE TP1+TP2).
    - Release HIP `gfx1201`: `qwen35_ktq.so` built cleanly (`1.2M`); `rad-schemas` (**156 shared ops, 0 disagree**); `RAD_DECLARE_MATRIX_ONLY=libr4d declare_matrix_test` — **90/90 checks PASS, 0 device holes**.

---

## 4. Muse Glimmer 1.5 Cross-Vendor Tier-1 Flagship — AMD RDNA4 & NVIDIA Blackwell (`sm_120`)

### 4.1 Strict Multi-Channel ATEM Chat Parser (`#1433` / `#1473` Fix)

- **Root Cause & Fix (`abi/rad_builder.h`, `arch/museglimmer/rad_museglimmer_chat.h`, `core/text/chatfmt.{h,cpp}`, `core/server/bridges.h`, `core/text/chatparse.cpp`):**
  - Appends `RAD_CHAT_ARGS_MUSE = 3` (zero struct layout / `RAD_ABI_VERSION` change; ABI remains `52u`, with legacy truncated `RadChatFormat` backward-compatibility preserved) and introduces `museglimmer::make_muse_chat_format(const char* plugin_name)` shared by both `arch/museglimmer` and `plugin/museglimmer_ktq`.
  - Replaces brittle `reasoning_breaks = {"<atem:function_calls>"}` with a strict streaming multi-channel state machine (`to=self`, `to=user`, `to=commentary`, `to=<tool_name>`, `<|eom|>`, `<|start|>assistant`, `<|message|>`, configured terminators):
    1. Quoted `<atem:function_calls>` / `<atem:invoke>` / `<atem:parameter>` inside `to=self` reasoning or `to=user` content **never** breaks out of reasoning or gets misparsed as a tool call (resolving `StillDeadcode/radiance#1473`, observed on BFCL `simple_4`, `simple_10`, `simple_52`, etc.).
    2. `to=commentary` and inter-tool framing headers (`<|eom|><|start|>assistant to=...<|message|>`, repeated `<|start|>assistant`, `<|eom|><|eom|>`, `<|start|>assistant<|eot|>`) **never** leak into `message.content` (resolving `StillDeadcode/radiance#1433`, observed on 42/400 Stock BFCL transcripts including multi-tool `simple_184`/`simple_234`/`simple_244`).
    3. `response_format` (`json_schema`) emits raw JSON after `to=user<|message|>` without markdown fences; `chat_format_markers()` preserves `<|start|>`, `<|message|>`, `<|eom|>` while keeping `<|eot|>` as EOG stop token; `bridges.h` disables `<think>`-deferral (`!f.muse()`) and enables wrapping (`f.muse()`).
  - **Verification (`tests/chatparse_muse_test.cpp`):** 7 comprehensive test suites replaying real BFCL transcripts (`simple_10`, `simple_4`, `simple_184`, `simple_234`), `to=commentary`, leading-whitespace chunk-invariance, mid-call `<|eom|>` flush/reset, `held().delimiter <= hold_bound()`, continuation prompts, and `response_format` across one-shot, 1B/3B/7B streaming, and every 2-piece split — **100% PASS under GCC 15.2 ASan+UBSan+LSan (`detect_leaks=1`)** alongside `chatparse_test`, `chatparse_harmony_test`, `chatparse_gemma4_test`, `chatparse_inkling2_test`, `think_close_parser_test`, and `abi_layout_test`.

### 4.2 Omni HATS/CAST v3+ in `arch/museglimmer` + `plugin/museglimmer_ktq` Port

- **`arch/museglimmer/museglimmer.cpp`:** Wired `HcProject`, `HcCastRoute`, `HcCastAdd`, and `out->control_vector_ok = 1` (post-`op_fadd`, pre-`taps.step`, mirroring `arch/gemma4/gemma4.cpp`), verified by non-vacuous HATS/CAST tests in `tests/museglimmer_test.cpp`.
- **`plugin/museglimmer_ktq/` (Imported from `keptn42/radiance-ktq` `ktq-2.11.0-r0.7.2` @ `c4ce448` — Apache-2.0; original authors `keptn42`, `Deadcode`, `Hero422`, `Turboderp`):**
  - Integrated `museglimmer_ktq` (`("museglimmer", "ktq")` & `("museglimmer", "exl3")` with `RAD_ARCH_CLAIM_NO_IMPORTS`) cleanly onto the `v3.0.1` ABI-52 tree, sharing `arch/museglimmer/rad_museglimmer_chat.h` (so KTQ inherits the `#1433`/`#1473` ATEM fix).
  - *Inline Omni additions:* Wired Omni HATS/CAST v3+ (`HcProject`, `HcCastRoute`, `HcCastAdd`, `out->control_vector_ok = 1`) and guarded inter-layer sandwich fusions (`aq_attn.declare_sandwich`, `op_sw_ffn_next`, `op_ar_sw_ffn_next`), FV-A3 last-layer prefill elision (`fv_on`/`fv_kv_only`), and 2-lane TP prefill overlap (`m.overlap`) with `!m.b_proj_on && !m.b_cast_on` to eliminate cross-slice `seq_route[slot]` / `cond_state` races.
  - Verified with `museglimmer_ktq_test`, `museglimmer_ktq_claim_test` (GCC ASan+UBSan+LSan), `declare_matrix_museglimmer` & `declare_matrix_museglimmer_ktq` (TP1/TP2, IQ8R/IQ4R-S-V4/KTQ `a8g128`, i8 vision, DFlash2, CAST v3+ on BOTH real `libr4d+ktqi` and real `libbw.so` — **0 device misses**), and Release HIP `gfx1201` builds (`museglimmer.so` `640K`, `museglimmer_ktq.so` `674K`).

### 4.3 NVIDIA Blackwell (`libbw`, `sm_120`) Muse Glimmer 1.5 Full Parity

- Implemented the 4 remaining ops for full Muse Glimmer 1.5 text + vision + DFlash2 + TP2 parity on Blackwell `sm_120`:
  1. **`pixtral_merge`** (`libbw/bw_ple_vision.cu`): General `K >= 1`, BF16/F32, overflow-safe on-device bounds & host byte-range overlap checks (`0` spills, 64 regs).
  2. **`window_order`** (`libbw/bw_ple_vision.cu`): Optional `cu`, `P >= M` identity tail, `window <= 0` & `> 0`, 64-bit arithmetic, strict stride/overlap rejection, TDR-safe `cuw_len = min(raw_cuw_len, M + 1)` matching `libref` (`0` spills, 50 regs).
  3. **`table_add`** (`libbw/bw_ple_vision.cu`): Register-only `BwRowMap` outer-dim folding across ranks `1..RAD_MAX_RANK` (`6`), `require_disjoint` output-stride enforcement, independent BF16/F16/F32 dtypes, and dedicated `bw_table_add_inplace_kernel` for `L == 1` (`y == x`, zero `__restrict__` UB; `0` spills, 30–36 regs).
  4. **`all_gather`** (`libbw/bw_ar.cu`, `libbw/bw_ar_logic.h`, `libbw/bw_rows.cpp`): 8 rows (`WS ∈ {2,3,4,8}` × P2P/host-mailbox with `__ldcv`), `bf16/f16/f32/i32/u32/i8/u8` byte-size contract (supporting `Sampler`'s `RAD_U32` on `dtype="f32"`), `CacheKey::op` isolation, structural `slot_stride16 * 16` scratch spacing, rank-invariant 16B per-block handshake across mixed-alignment `vec`/`bytes` kernels, and wrap/overflow-safe overlap guards (`0` spills across all 12 kernel instantiations).
- **Verification (100% CPU-only):** Real `nvcc -arch=sm_120 -Xptxas=-v` (`0` errors, `0` warnings in modified files, **`0 bytes stack frame / 0 bytes spill`** on every new kernel); `bw_selftest --cpu-dry-run` **359/359 PASS** (Release against real `libbw.so` executing host pre-launch validation + GCC ASan+UBSan+LSan `detect_leaks=1`); `rad-schemas` **154 shared ops (`libref`+`libbw`), 0 disagree** and **243 shared ops (`libref`+`libr4d`+`ktqi`+`bw_schema_probe`), 0 disagree**; `declare_matrix_test` **66/66 checks PASS on real `libbw.so`** and **91/91 checks PASS across all 7 cases on real `libr4d+ktqi`**.
- **Dual Clean-Context Review Sign-Off:** **Neon XHigh** (`APPROVE`, 0 P0 / 0 P1 across full diff after 4 rounds) + **Opus 5.5** (`APPROVE`, 0 P0 / 0 P1 on `libbw` `sm_120` CUDA Shard B after 3 rounds; Claude 5-hour quota reset at 6:10am ET) + **Amazon Ergo 1.0** (0 valid P0 / 0 valid P1 on HATS/CAST Shard A2).
- **Pre-merge hardware gate:** Before merging to `main`, run `bw_selftest --require-gpu libbw.so libref.so` on NVIDIA Blackwell (`sm_120`) hardware and live Muse Glimmer 1.5 BFCL / smoke checks on AMD RDNA4 (`gfx1201`).

---

## 5. Standalone Omni `v3.0.1` Engine Features (`OMNI-ONLY — DO NOT UPSTREAM`)

### 5.1 Default `reasoning_effort`-Mapped Thinking Cap (Clamped at Half Context `max_model_len / 2`)

- **Implementation (`core/rad_core.h`, `core/cvec.h`, `core/config.cpp`, `core/server/oai.{h,cpp}`, `core/server/server.cpp`, `core/engine.{h,cpp}`, `core/engine_bringup.cpp`):**
  - Maps `reasoning_effort` (case-insensitive) to a smooth Stage-2 `think_exit` ceiling strictly clamped to `max_model_len / 2`:
    - `"minimal"` → `1024`, `"low"` → `2048`, `"medium"` → `8192`, `"high"` (or omitted `max_tokens`) → `16384`, `"xhigh"` / `"max"` → `32768`, `"none"` / `"off"` → `0` (unchanged; respects template / `no_think`).
    - Strictly guards tiny contexts (`max_model_len < 2` → `0`; `ramp_tokens` scaled via `std::clamp(eff_cap / 4, 1, 256)` so force-close completes cleanly inside small test contexts).
  - Tracks explicit `max_tokens` (`max_tokens_explicit`) and explicit `reasoning_effort` (`reasoning_effort_explicit`) across `/v1/chat/completions`, `/v1/responses`, and `/v1/messages` (including `reasoning.effort`, `chat_template_kwargs.reasoning_effort`, and `reasoning_effort_map` off-word targets).
  - Applies `eff_cap = min(effort_think_cap, max_model_len / 2)` as an upper bound when `reasoning_effort` is explicitly sent OR when `max_tokens` is omitted (or `-1`), working cleanly both **with** `.hats` (tightening `min_think_tokens` if `eff_cap < min_think_tokens` while keeping tighter `.hats` ceilings intact) and **without** `.hats` (standalone smooth `think_exit` path with dynamic pipelining pause `pipe_lead = 3 * RAD_SCHED_MAX_SPEC + 16` only near exit, keeping normal decode and post-exit answer generation 100% pipelined).
  - **Zero benchmark & stock parity drift:** `max_tokens=16384, max_model_len=32768, reserve_output_tokens=2048` with omitted/`high`/`xhigh` effort stays **100% bit-identical** (`existing_ceiling = 14336 < 16384`); explicit `"control_vector": false` (`Request::cvec_explicit_off`) preserves 100% stock A/B parity.
  - **CLI/YAML Escape Hatch:** `--hats-effort-think-cap on|off|true|false|1|0` (and YAML `hats-effort-think-cap: false`; also disabled by `--no-omni-defaults` unless explicitly re-enabled).

### 5.2 Muse Glimmer 1.5 `<|eom|>` Channel-Aware `think_exit` Support

- **Implementation (`core/cvec.{h,cpp}`, `core/engine.{h,cpp}`, `core/engine_bringup.cpp`):**
  - Adds `CastMuseChannelInfo` / `cast_build_muse_channel_info()` / `CastMuseChannelState` / `cast_think_exit_plan_rows_muse()` targeting Muse Glimmer 1.5's exact `<|eom|>` control token (`200007`, verified directly from `Muse-Glimmer-1.5-30B-IQ8R.rad` alongside `<|eot|>=200008`, `<|start|>=200022`, `<|message|>=200023`).
  - Activates `think_exit` **strictly inside `to=self<|message|>`** (matching `chatparse.cpp::muse_parse_header` 1:1 across arbitrary BPE splits such as `Ġto`+`=self`, `to`+`=`+`self`, chunked chars, repeated `<|start|>assistant`, and partial prompt-boundary headers), smoothly biases and force-closes `<|eom|>`, and flips `in_self = false` immediately upon `<|eom|>` / `<|eot|>` so `to=user`, `to=commentary`, and `to=<tool>` ATEM calls are **never** prematurely truncated.
  - Multi-turn & same-turn re-entry safe: resets cleanly to `self_body = 0` on every new turn, stays loop-proof across same-turn `to=self` re-entries, keeps `InOther` (`to=user`) pipelined, never falls back to channel-blind `cast_think_exit_plan_rows()` on Muse models, and preserves Qwen (`</think>`), Gemma 4 (`<|channel>`/`<channel|>`), and NemoChonk (`[THINK]`/`[/THINK]`) `think_exit` behavior **100% bit-exact**.

### 5.3 Verification & Dual Clean-Context Sign-Off (100% CPU-Only, `$0.00` Cloud Spend, ZERO Claude Calls)

- **Unit Tests (`tests/think_exit_effort_muse_test.cpp` + existing suites):** 12/12 suites **100% PASS** under **BOTH GCC 15.2 Release AND GCC 15.2 ASan+UBSan+LSan (`detect_leaks=1`, 0 leaks)**: `think_exit_effort_muse_test`, `cvec_test`, `hats_omni_test`, `hats_turn_context_test`, `think_close_parser_test`, `chatparse_muse_test`, `server_test`, `config_test`, `fleet_config_test`, `omni_defaults_test`, `sched_test`, and `abi_layout_test` (`RAD_ABI_VERSION == 52u`, `abi/` untouched).
- **Dual Clean-Context Software Review:** **Neon XHigh** (`VERDICT: APPROVE`, 0 P0 / 0 P1 / 0 P2 after 3 rounds) + **Amazon Ergo 1.0** (`VERDICT: APPROVE`, 0 P0 / 0 P1 across all 3 production shards).

---

## 6. Upstream Items Intentionally Skipped or Rejected (`DANGER` / Regressions)

- **Rejected / Skipped:**
  - Upstream `libr4d/r4d_hc_bf16.hip` (`hc_role_wait` / `lds_barrier` — strictly inferior to Omni `0bb2b086`, kept at **0 diff lines**), `R2` (`vram_budget.cpp` / `kv.cpp` 32-token context collapse), `A1`–`A6` (`lds_barrier()` WGP L0 cache bugs, `@Code000` `block_context`/`kv_only_last_chunk`), `#1469` (unfixed QFN mid-depth draft regression), `#1506` (idle prefix reset), and deletions of `--checkpoint-dir` / `data/vectors/`.
  - Blackwell `libbw` NemoChonk GPU kernel implementations (`gdp`, `sdsa`, `wres`, `moe_mxfp4`) are scoped for Phase 2 (Wave 2 delivers full `libbw` ABI-52 schema/param parity with `0` regressions on existing Blackwell models).
