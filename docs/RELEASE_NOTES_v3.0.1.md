# `radiance-omni` `v3.0.1` Defensive Upstream Sync Release Notes (Wave 1 — Draft)

- **Target Repository:** `github.com/rkcth/radiance-omni`
- **Branch:** `feat/v301-upstream-wave1-fixes` (branched off `origin/main` @ `2f5d957f`, `v3.0.0`)
- **Upstream Audited Source:** `StillDeadcode/radiance` `v2.9.0` (`acd90986`) → `v2.11.0` (`127f1647`)
- **Plugin ABI:** **Stays on ABI `50u` (`RAD_ABI_VERSION == 50u`)** — 100% backward-compatible with `v3.0.0` OOT plugins and Blackwell `libbw` (`bw_selftest --cpu-dry-run` 299/299, `kernel_schema_sync` 0 disagree). ABI-52 + `mistrallarge5` (NemoChonk) + `#1501` are cleanly staged for Wave 2.
- **Preserved Omni Protections:** Omni `0bb2b086` (`hc_role_wait` / `nd_chain` in `libr4d/r4d_hc_bf16.hip`) untouched (`0` diff lines); `--checkpoint-dir`, shipped `data/vectors/`, sparse signed `sample_logit_bias`, `omni-defaults`, `HATS`/`CAST v3`, `npack v1`, `mguard v2`, `coproc`, and cross-request multimodal `EncoderCache` + bidirectional vision prefix-rewind all preserved intact.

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

## 2. Upstream Items Intentionally Deferred to Wave 2 (ABI 52) or Skipped

- **Deferred to Wave 2 (`ABI 50 → 52` + Live GPU A/B):**
  - `#1364` (covered-ring exact-range prefill — requires ABI-51 `RadKVStream::covered` struct field).
  - `mistrallarge5` / NemoChonk (`#1394`, `#1387`, mandatory `#1501`) and `ernie55-iqr-v4.recipe` cases in `declare_matrix_test.cpp`.
  - Clean-room hardened `v2.10.1`/`v2.11.0` RDNA4 kernels (`moe_gemm_q_gated`, `gemm_nt_q_gated`, `r4d_hc_bf16` `#1362`, `stager.cpp` `span_of_`).
- **Rejected / Skipped (`DANGER` / Regressions):**
  - Upstream `libr4d/r4d_hc_bf16.hip` (`hc_role_wait` / `lds_barrier` — strictly inferior to Omni `0bb2b086`), `R2` (`vram_budget.cpp` / `kv.cpp` 32-token context collapse), `A1`–`A6` (`lds_barrier()` WGP L0 cache bugs, `@Code000` `block_context`/`kv_only_last_chunk`), `#1469` (unfixed QFN mid-depth draft regression), `#1506` (idle prefix reset), and deletions of `--checkpoint-dir` / `data/vectors/`.
