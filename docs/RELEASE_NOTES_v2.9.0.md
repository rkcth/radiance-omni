# Release Notes — Radiance Omni `v2.9.0`

> **Radiance Omni `v2.9.0` (incorporating upstream `StillDeadcode/radiance v2.7.0` & `v2.8.0`)**
>
> Starting with **`v2.9.0`**, `radiance-omni` decouples its release version numbering from upstream mainline (reserving `v3.0.0` for our upcoming major HATS / Omni / Sidecar Memory milestone) while continuing to track upstream releases cleanly and credit every original upstream author in full.

- **Repository:** [`github.com/rkcth/radiance-omni`](https://github.com/rkcth/radiance-omni)
- **Upstream Baseline:** `StillDeadcode/radiance` **`v2.7.0`** (`d6be929d09`, 2026-12-08) + **`v2.8.0`** (`ac71a0538b`, 2026-12-09), **`RAD_ABI_VERSION=49u`** parity
- **Integration Summary:**
  - `v2.7.0`: **100% complete** (**48 PRs merged**, 10 closed/superseded, 0 open; unified live `GPU 1` & `2× R9700` P2P verified)
  - `v2.8.0`: **100% complete** (**21/21 units merged across `#59`–`#79`** — 8 CPU-only `#59`–`#66`, 8 Wave-1 live `GPU 1` / cross-compile `#67`–`#74`, 5 Wave-2 `#75`–`#79`)
  - **`OMNI-ONLY` `multilingual_guard v2`:** Landed in **`#80`** (`3871f669`) with zero-sync GPU ops across `libr4d`/`libgeneric`/`libavx`/`libref`, post-`</think>` EMA reset, and live `GPU 1` verification (`25/25` cases, `2,076/2,076` checks PASS; `0/272` unseen EU-Latin leaks with `qwen4_multilingual_guard_v2b_real.bin`)
- **Ingestion Policy:** Every upstream commit was audited line-by-line against the 5 Mandatory Acceptance Criteria (`Quality`, `Speed`, `Valuable Feature`, `Security`, `Cleaner at Zero Cost`), hardened before merge, and incorporated strictly via non-draft GitHub PRs (`#1`–`#80`). Every upstream PR# and original author below was verified directly against upstream `NOTICE` (`d6be929d09`, `ac71a0538b`) and commit logs.

---

## 1. Imported Upstream Contributions — With Inline Omni Fixes, Hardening & Tests

### 1.1 Imported from `StillDeadcode/radiance` `v2.8.0` (`ac71a0538b` — 21/21 Units Merged)

#### Security, Core Runtime, Engine Lifecycle, Memory, Scheduler & Placement
- **`(upstream mainline)`** (`@Deadcode`) — **`U01`** Core security, parser, tokenizer, format, MM, server & vendor (`cpp-httplib`, `llama.cpp` Jinja/chat/JSON-schema) hardening (`rkcth/radiance-omni#59`, `0ef2fcaa`):
  - *Omni integration & fixes:* Preserved Omni `think_code_ctx` tracking and reset `think_handoff = false` in `tlook_done(true)` (`core/text/chatparse.cpp`); verified `vendor/SHA256SUMS` (`sha256sum -c` ALL OK); kept `U04`/`U05` cleanly isolated; verified **24/24 CPU CTest suites PASS** (incl. `adversarial_input_test`, `gbnf_test_*`, `tokenizer*`, `chatparse*`).
- **`(upstream mainline)`** (`@Deadcode`) + **`StillDeadcode/radiance#975`** (`@maxexcloo`, live-before-freed GPU fault attribution) + **`StillDeadcode/radiance#1006`** (`@steki`, `aql::chains` non-AQL build fix) — **`U02`** Device/AQL `unbarred` cap, `sync_profiler` AB-BA deadlock fix, shared `rad_link_hold`, SDMA rollback & paging fixes (`rkcth/radiance-omni#67`, `03efa1fa`):
  - *Omni protections & verification:* Paired `rad_link_hold` shared-card fix with `core/runtime/issue.cpp` `hs == RAD_OK` guard; preserved Omni `host_writes_out()`, `kChainUnbarredMax >= kTapeOverlapRun`, and `dma_queue_open()`; verified live on `GPU 1` (`device_test_card` **76,694/76,694 checks over 78 cases**, `async_dma_guard_test` **33/33**, `hostmem_test` **19/19**).
- **`(upstream mainline)`** (`@Deadcode`) — **`U03`** Surgical engine concurrency & lifecycle hardening: `CardGate`/`TpGateActive`/`TpStepLock`/`TpCardPause`, `SrvPin` teardown UAF fix, `ranks_stopping_` stepper-owned barrier abort, disagg fence fixes (`ExportEvents::incomplete`, `fence_p2p_snap_locked`, `copy_owned=false`, `drain_tier_streams`), per-`Ctx*` `kvstream/stage`, `WtabBatch` commit/rollback, `xprefetch`/`ctx`/`oracle`/`tierexec`, `save_prefix_cache` via `run_quiet()`, and `async_dma_guard_test` #4 (`rkcth/radiance-omni#75`, `c070197d`):
  - *Omni protections, fixes & verification:* Preserved 100% of Omni HATS/CAST/mguard/think-exit/loop-breaker/profiles/`RADPCS02`. Fixed pre-existing Clang 24 `-Wc++11-narrowing` in `tests/think_close_parser_test.cpp:145`, added `bw_rad_gemm_fini` for all 5 Blackwell cuBLASLt rows in `libbw/{bw_plugin.h,bw_gemm.cu,bw_rows.cpp}` (clearing the final `kernel_table_selftest` finding), and added local `ceil_div` in `core/kvstream/mirror.cpp`. Verified **10/10 CTest PASS** + **8/8 live `GPU 1` `engine_e2e_test`** lifecycle/disagg/TP/fleet/prefix/pipelining/preemption cases PASS.
- **`(upstream mainline)`** (`@Deadcode`, building on `#855`) — **`U04`** Incremental `PrefixCache::sweep_dead()`, 2-pass `trim_sparing()`, `abort_checkpoint()`, `adopt()` & P2P zeroing (`rkcth/radiance-omni#68`, `f5dc383a`):
  - *Omni live-GPU bug caught & fixed (`15622c84`):* Live `GPU 1` execution of `mem_test_card` exposed a pre-existing (`v2.4.1`) host `std::memset` segfault on VRAM map pointers in `tests/mem_test.cpp` (`kvstream_fill_clears_garbage_maps_and_ctl_after_elastic_reback`); ported upstream's `if (!device_is_host()) SKIP(...)` guard.
  - *Omni protections & verification:* Preserved 100% of Omni `RADPCS02` / `flock` / `prefix_file_identity()` (YaRN/CAST/sidecar/GDN-SR), `commit_checkpoint(..., msg_boundary)`, `preserve_tail_attn_`, and `++gen_`; **7/7 CTest PASS** incl. live `GPU 1` `mem_test_card` (**85,244+ checks**), `kv_prefix_state_test` (**7,147/7,147**), `kv_window_test` (**52,549/52,549**).
- **`(upstream mainline)`** (`@Deadcode`, complementing `#861`) — **`U05`** Scheduler & multimodal bounded 1-pass encoder interleaving, request cancellation (`CancelFlag`), `finish_export(..., copy_owned)`, `Request::draft_ngram`, `admit_cap` fix (`rkcth/radiance-omni#69`, `cc239345`):
  - *Omni protections & verification:* Kept `mm::Item` copyable via `CancelFlag`; added C++20 `requires`-guarded `PCBinding::abort_checkpoint`; preserved Omni `enc_cache_`, `think-exit`, `mguard`, `defer-think-grammar`, `grammar_jump`, `spec_online_estimator`, `adaptive-greedy-depth`, and HATS/CAST; verified **8/8 CTest suites PASS** on HIP `gfx1201` build (`sched_test` **584,329 checks**, `mm_test` **553,195 checks**).
- **`(upstream mainline)`** (`@Deadcode`) — **`U06`** Placement `HeatEngine` (`cls_layer_busy_res_`, `find_next_cold()`) & `Mover` rollback/sync, `unit_in_flight`, `note_write()` & atomic `xstats` (`rkcth/radiance-omni#70`, `7564777d`):
  - *Omni bug caught & fixed (`f80ff683`):* Root-caused and fixed **7 ext4 `O_DIRECT` `HostStream*` UAF `futex` deadlocks** in `tests/place_test.cpp` under default `RADIANCE_MOVER_SHARE=dma`/`=1` (tests destroyed `RadStream s` before `m.~Mover()` without `(void)m.detach_compute()`). Added `(void)m.detach_compute();` in all 7 tests; preserved Omni `HeatParams` defaults (`0.95/1.25/1.50/0.0`); verified **5/5 CTest PASS** (`place_test` host **53,135 checks**, live `GPU 1` `place_test_card`, `_share_0`, `_share_1` 100% PASS, ext4 matrix `unset`/`dma`/`0`/`1` 0 deadlocks).
- **`(upstream mainline)`** (`@Deadcode`) — **`U10` (security-only cherry-pick)** `core/cvec.cpp` file/JSON/finite hardening (`rkcth/radiance-omni#60`, `e302c629`):
  - *Omni hardening, rejection & test:* Cherry-picked `O_RDONLY|O_NONBLOCK|O_CLOEXEC`, `S_ISREG`, `<= 256 KiB` cap, `Json::parse_container`, dropped TOCTOU pre-stat, `layer_range` bounds, finite `scale`, and unconditional `std::isfinite(inv)`. **Explicitly rejected** upstream's `CvecMode::Cast` rejections and `core/cvec.h` deletions so Omni HATS v2/v3 + CAST v3 (`kCvecMaxStack = 3`) remain 100% intact. Added unit test `u10_companion_json_size_type_bounds_and_subnormal_inv_rejected` (**4/4 CTest suites PASS**).

#### Server, Fleet, Documents & Tools
- **`StillDeadcode/radiance#971`** (`@naghs`) — **`U14`** `--documents` PDF & text chat file ingestion + `rad-pdf` (`rkcth/radiance-omni#61`, `f44ae192`):
  - *Omni security hardening & tests:* Fixed two security gaps found during defensive audit of upstream `#971`: (1) added bounded subprocess concurrency semaphore (`ReaderSlot` + `DocOptions::max_concurrent_readers = clamp(hw_threads/2, 2, 4)`) in `DocReader::run()` to prevent host OOM DoS under concurrent PDF uploads; (2) enforced independent `n <= max_pages` check in `PageStream::take()` against a misbehaving child. Kept `--documents` **default-OFF** in the binary as an explicit PDF attack-surface gate (enabled explicitly in production configs). Added `u14_hardening_doc_reader_concurrency_cap_and_page_stream_max_pages` (**3/3 CTest suites PASS**, `server_test` **540,671 checks**).
- **`StillDeadcode/radiance#976`–`#983`, `#986`** (`@maxexcloo`) + **`(upstream mainline)`** (`@Deadcode`) — **`U11`** Image model attribution (`#976`), validate-only `POST /admin/reload/check` (`#977`), cold card `capabilities:` & `CapsCache` (`#978`), cold `GET /v1/loras` (`#979`), operator `metadata:` (`#980`), image card fields (`#981`), idle-KV image refusal (`#982`), image/video `priority` (`#983`), job-by-id routing (`#986`), YAML 65536-node billion-laughs cap & bounded `ws_pump.h` (`rkcth/radiance-omni#62`, `b5b319b0`):
  - *Omni protections & verification:* Preserved Omni `--dashboard-readonly-remote`, `readonly_operator_ok`, `pc_save`, and cached `check_plugin_options(..., use_cache=true)`; verified **13/13 CPU CTest suites PASS**.
- **`StillDeadcode/radiance#968`** (`@eniga`) + **`(upstream mainline)`** (`@Deadcode`) — **`U12`** `rad-convert` reserving `radiance.rtn-without-calib` before `seal()` (`#968`), FNV-1a offset basis fix, `rad_decision_meta.cpp`, and `kfixture`/`kbench`/`rad_sidecar`/`rad_tune` hardening (`rkcth/radiance-omni#63`, `95fbdac5`):
  - *Omni integration & verification:* Verified **13/13 CPU CTest suites PASS** (later updated cleanly onto `bridges.h` in `U18`).

#### Kernels & Architectures
- **`(upstream mainline)`** (`@Deadcode`) — **`U07`** `libr4d` RDNA4 kernel fixes: cliff-pad `r4d_chain_wait_vec()` chain race (`r4d_mla_kv_bf16.hip`), grid x/y swaps + negative ABI `hipGetLastError()` (`r4d_hc_bf16.hip`), `by <= 65535`, `cu[0]` bounds, 64-bit offsets, EP zeroing, `sidx_width`, batched `r4d_selftest.cpp` (`rkcth/radiance-omni#71`, `e0e7b4f4`):
  - *Omni protections & live GPU verification:* Applied grid/ABI fixes across Omni's `hc_project_cond_kernel`; preserved 100% of Omni HATS/CAST kernels, GDN stochastic rounding (`sr`/`sr_seed`/`sr_hoff`), and `#include "r4d_selftest_hy4.h"`. Verified **full live `GPU 1` `r4d_selftest` PASS** (**584 rows, 12,656 `ok` assertions, 0 failures**), `relayout_parity_test` + `relayout_iqr_test` **2/2 PASS**, and `gpu_kernel_audit.py` on `libr4d/` = **0 findings**.
- **`(upstream mainline)`** (`@Deadcode`, `@DominBear` CDNA grid-Y) — **`U08`** `libquant` ROCm 7 `hip_submit_mu` deadlock fix + `libavx`/`libref`/`libgeneric`/`libcdna`/`libv20` bounds & NaN/Inf safety fixes (`rkcth/radiance-omni#72`, `4ec25c0c`):
  - *Omni test co-location & verification (`02499f2c`):* Co-located `tests/kernel_contract_test.cpp` (**6,562 checks / 5 cases**) directly with `U08` so subtest #4 verifies `libref/ref_sample.cpp`'s NaN fix independently of merge order. Verified live `GPU 1` `quant_ggml_gpu_test_card`, **21 consecutive GPU TCQ shapes bit-identical** with zero deadlock, `posemb_device_test_card`, and **11/11 CTest suites PASS**.
- **`StillDeadcode/radiance#965`** (`@bakon`) + **`(upstream mainline)`** (`@Deadcode`) — **`U09`** `deepseek41` bare-key `gs()` fallback (`#965`), `inkling2` TP>1 vision `b_mm` + `decl_all_reduce_exact`, `hyv4flash` cvec `j_end` `tail=0` fix, `bailing_hybrid`/`gemma4` `RAD_BUF_PERSIST`, `gemma4_bf16` `_ahead` guards, `clef`/`dflash2`/`moe_q`/`rad_linear` fixes (`rkcth/radiance-omni#73`, `3a8a120a`):
  - *Omni live HIP-tree bug caught & fixed (`b613dd25`):* Full HIP `gfx1201` build exposed 12 stale pre-`RAD_BUF_PERSIST` hardcoded hashes in `tests/bailing_hybrid_arch_test.cpp`; ported upstream's `shape_probe=1` invariance check (`ca19a96f`). Preserved all Omni HATS/CAST/mguard/think-exit/profiles hooks; **9/9 CTest suites PASS** (`bailing_hybrid_arch_test` **17,393/17,393 checks**).
- **`StillDeadcode/radiance#987`** (`@LazySaintDaniel`) + **`(upstream mainline)`** (`@Deadcode`) — **`U15`** `libr3d` `moe_gemm_i8a8` `a_group 256` (`#987`), `wa16_m64` split-K scratch, `r3d_had_quant`, GDN `sidx_width` (`rkcth/radiance-omni#74`, `5dbc24e5`):
  - *Omni protections & verification:* Preserved Omni GDN stochastic rounding; verified Clang 24 `-DRAD_GPU_TARGETS="gfx1100"` cross-compile (**44/44, 0 errors**, 0 `libr4d/` files touched, `gpu_kernel_audit.py` **0 new findings**).
- **`(upstream mainline)`** (`@Deadcode`) — **`U17`** Shared `kernelcommon/` extraction & `libr3d`→`libhalo` direct-linking deduplication (`256 files, +4,110 / -20,433 lines`, net `-16.3K`), removing 35 duplicated `r3dh_*.hip` files and flipping `gpu_kernel_audit` CTest label to `fast;unit` (`rkcth/radiance-omni#76`, `228bb9bd`):
  - *Omni protections & verification:* Preserved Omni GDN stochastic rounding across `libhalo`/`libr3d`, Omni HATS/CAST `hc_project_cond`/`hc_cast_*`/`hc_token_gate_eval` in `libhalo/halo_hc_bf16.hip`, and 3-way merged Omni `kernelcommon/{rad_ar_entry,rad_gpu_fp8_layout,rad_gpu_fuse,rad_gpu_shapes}.h`. Multi-target HIP cross-compile (`gfx1100;gfx1151;gfx906;gfx908`) **221/221, 0 errors**, `plugin_symbols.sh` **4/4 PASS**; `gfx1201` `gpu_kernel_audit` **605 files clean (0 findings)** + live `GPU 1` `r4d_selftest` targeted rows PASS.
- **`StillDeadcode/radiance#966`** (`@Kezi`) — **`U16`** `libr2d` opt-in RDNA2 (`gfx103x`, `gfx10-3-generic`) wave32 VALU kernel plugin (`rkcth/radiance-omni#77`, `c054a38a`):
  - *Omni OOT SDK hardening & verification:* Guarded `libr2d/CMakeLists.txt` `kernelcommon` include path for standalone out-of-tree SDK builds (`RAD_KERNEL_COMMON_DIR` → in-tree `../kernelcommon` → installed `${RADIANCE_INCLUDE_DIR}/kernelcommon` → clear `FATAL_ERROR`) and installed `kernelcommon/*.h` into `include/radiance/kernelcommon`. Verified Clang 24 HIP cross-compile (`-DRAD_GPU_TARGETS=gfx1030`, **22/22, 0 errors**, `plugin_symbols.sh` **1/1 PASS**); `gpu_kernel_audit.py` **630 files clean (0 findings)**.

#### QA Infrastructure, Structural Reorganization & Release Metadata
- **`(upstream mainline)`** (`@Deadcode`) — **`U19`** Drop `tests/r4d_emu/` (33 files) & `tests/halo_emu/` (7 files) host SIMT emulators + dead `#ifdef R4D_EMU_HOST` / `__HIP__` host branches (`rkcth/radiance-omni#64`, `7f4a5550`):
  - *Omni verification:* Relocated `tests/r4d_emu/lora_cases.h` → `tests/lora_cases.h`; kept every GPU kernel branch byte-for-byte unchanged; verified **5/5 CTest suites PASS** and `gpu_kernel_audit.py` rules #2/#3 = **0 issues**.
- **`(upstream mainline)`** (`@Deadcode`) — **`U13`** Grouped `rad_suite_*` runners, `plugin_symbols.sh`, `kernel_table_selftest`, `gpu_kernel_audit.py`, and Clang 22 `-fdata-sections` under `RAD_ASAN` (`rkcth/radiance-omni#65`, `b7624c7d`):
  - *Omni protections & verification:* Preserved 100% of Omni test targets (`hats_*`, `cognitive_softshield_test`, `bw_*`, `dfly2_test`, `place_test_card_share_{0,1}`, Omni `FakePC`); verified **39/39 CPU CTest suites PASS**.
- **`(upstream mainline)`** (`@Deadcode`) — **`U20`** Unused sweep-recipe/SVG/`odp_prefiller.py` cleanup + script/chat-template/golden-test organization (`rkcth/radiance-omni#66`, `056d61bf`):
  - *Omni protections & verification:* Verified **0 Omni recipes or scripts touched** (`qwen4-35b-a3b-*`, `ripple-65b-*`, `VRAM_TIERS.md`, `exl3_*` intact); folded Spark IQ8R assertions into `tests/recipe_test.cpp`; **15/15 CTest suites PASS**.
- **`(upstream mainline)`** (`@Deadcode`) — **`U18`** Pure structural file splits (`engine_{disagg,kv,load,server}.cpp`, 17 adapters → `core/server/adapters/`, `adapters.h` → `bridges.h`, `oai_{anthropic,responses}.cpp`, 23 model-specific headers moved out of `arch/common/`, `arch/common/rad_sr_conv.h`, `rad_add_arch_ggml_plugin()`) (`rkcth/radiance-omni#78`, `447d782b`):
  - *Omni protections & verification:* Preserved 100% of Omni HATS/CAST/think-exit/mguard/softshield/loop-breaker/defer-think-grammar/`enc_cache_`/`omni_model_profiles`/`RADPCS02`/`core/server/ttc`/hardened `--documents`/`arch/ricursive`/`rad_block_dfly2.h`/`gemma4_exl3`. Full `gfx1201` build (**325/325 targets, 0 errors**), **28/28 CTest PASS**, and **6/6 live `GPU 1` `engine_e2e_test`** core cases PASS.
- **`(upstream mainline)`** (`@Deadcode` + community credits in `NOTICE`) — **`U21`** `NOTICE` sync, `docs/`/`spec.md` 3-way merge, `build.sh` & `docker/llvm-check.sh` sync (`rkcth/radiance-omni#79`, `a6a2fa46`):
  - *Omni protections & verification:* Preserved all Omni branding, `OMNI-ONLY` markers, and full community attributions; verified incremental `gfx1201` build (**265/265, 0 errors**), **8/8 CTest PASS**, and `bash -n` on build scripts.

---

### 1.2 Imported from `StillDeadcode/radiance` `v2.7.0` (`d6be929d09`, 100% Complete — 48 Merged PRs)

#### Runtime, Engine, Device, Prefix Cache & Fleet
- **`StillDeadcode/radiance#833`** (`@AnimusNull`) — `RADIANCE_MOVER_SHARE` DMA-queue mover copies with teardown drop (`rkcth/radiance-omni#49`, `af0cff42`; extended in `#70`):
  - *Omni verification, default flip & fix:* Live `GPU 1` A/B/C verified `=dma` as a strict win (`+3.4%` median active-mover throughput, `+7.1%` round-1, `-10.8%` TTFT); flipped default from `0` to **`dma`** (`70a9e3f8`, keeping `=0` as diagnostic escape hatch); merged with Omni's SDMA event tracking (`Sig::dma`); verified `place_test_card` (**51,312/51,312**) + `device_test` (**76,673/76,673**); fixed 7 ext4 `O_DIRECT` `HostStream*` UAF deadlocks in `tests/place_test.cpp` in `#70`.
- **`StillDeadcode/radiance#953`** (`@Hero422`) — Plugin-declared options in `radiance.yaml` (**ABI 48→49**) (`rkcth/radiance-omni#14`, `5b3f6341`):
  - *Omni hardening (`3c0bfac5`):* Fixed **P0-1** where `/admin/reload` called `dlopen`/`dlclose` on live GPU plugins during option validation via a schema cache keyed by `(radiance_home, kernel_hierarchy)`; added empty-map YAML rejection (**P1-1**), negative option count & duplicate-name checks (**P2-1**), and bool spelling normalization; rebuilt 27 ABI-49 test plugins (`plugin_options_test`, `fleet_config_test`, `abi_layout_test` **PASS**).
- **`StillDeadcode/radiance#922`** (`@ominiverdi`) — Per-effort reasoning token bounds `--reasoning-effort-budgets` (`rkcth/radiance-omni#50`, `2aec1c42`):
  - *Omni hardening (`bad942e7`):* Fixed `thinking_min_tokens` firing when `enable_thinking==0` or conflicting with `couple_stage_` / EOG suppression by gating on `defer_still_thinking` + EOG/stop suppression, extending `couple_stage_` bypass to `thinking_budget`, tracking `min_explicit`, and clamping operator defaults (`config_test`, `sample_test`, `server_test` **PASS**).
- **`StillDeadcode/radiance#876`** (`@Deadcode` / `@rkcth`) — Off-lock live prefix-cache saves via pinned slots (`rkcth/radiance-omni#57`, `df6d1281`):
  - *Omni hardening (`5502db73`):* Preserved Omni's hardened `RADPCS02` format/identity/CRCs and added RAII `UnpinGuard` releasing pinned slots right after `write_staged()` before slow `commit_staged()` `fsync` so allocator reclaim never stalls (`mem_test`, `sched_test`, `ckpt_store_test` **PASS**).
- **`StillDeadcode/radiance#873`** (`@naghs`) — Plugin sidecar weights & repeated-layer stager resync hooks (`rkcth/radiance-omni#2`, `76f5808b`):
  - *Omni fixes (`f4cd5362`):* Fixed `adds_only` container-size binding check and bounded `strtoll` layer parse (`place_test`, `engine_e2e_test sidecar` **PASS**).
- **`StillDeadcode/radiance#877`** (`@jbox5`) — AQL compatibility with `rocprofv3 --pmc` & `--kernel-trace` (`rkcth/radiance-omni#3`, `a62ef35e`):
  - *Omni fix (`5de0be36`):* Preserved legacy `RADIANCE_AQL_HOST_EPOCH=0` polled `host_wait` epoch bump; live `GPU 1` verified `device_test` (**2,950/2,950**) + `rocprofv3 --kernel-trace` (**23/23**, valid `rocpd`).
- **`StillDeadcode/radiance#896`** (`@squarecylinder`) — CP profiling for event timing (`rkcth/radiance-omni#18`, `3a9042b8`):
  - *Omni live-GPU fix (`8a122477`):* Fixed `device_test` (`events_behind_a_gate_leave_the_hosts_submission_time_out`) failing under default CP-profiling-off via RAII `ProfGuard` and dropped unused `aql.h` include; live `GPU 1` `device_test` **67,371/67,371 PASS**.
- **`StillDeadcode/radiance#728`, `#887`, `#942`** (`@Deadcode`) — `cputail` runtime (`RADIANCE_CPU_TAIL=1`) replacing Omni's v2.6.0 stubs (`rkcth/radiance-omni#53`, `85495532`):
  - *Omni fix & verification (`6f670f4f`):* Forward-declared `CtState` in `ctx.h`; verified live `GPU 1` `cputail_test` (**979/979**) + live `Qwen4-35B-A3B` smoke (`142.8 tok/s` graceful non-VNNI fallback).
- **`(upstream mainline)`** (`@Deadcode`) + **`StillDeadcode/radiance#880`** (`@Gaspa79`, pool `balance`) — Fleet/front 2.7.0 (`preload: auto|true|false`, `balance: false` default, cold solo health) (`rkcth/radiance-omni#56`, `d00b8878`, supersedes `#16`):
  - *Omni protections:* Preserved Omni `--dashboard-readonly-remote` guards (no `keyless_remote_access`) and `#10`'s open-member `lease_quiet(t)` (`fleet_config_test`, `front_test` **PASS**).
- **`StillDeadcode/radiance#954`–`#957`** (`@maxexcloo`) — Cold model card `max_model_len` (`#954` → `#10`, `484ab1af`), video card limits (`#955` → `#11`, `633562d1`), image card limits (`#956` → `#12`, `5fcb3bb5`), `RAD_GEN_COND_INPAINT` masked edits (`#957` → `#13`, `2c88f5ce`):
  - *Omni fixes:* Fixed Cubic P2 in `#10` (`front.cpp:1212` open virtual member live target card query) and `#11` (`videos.cpp:283`); `front_test`, `videos_test`, `images_test`, `gen_test` **PASS**.
- **`StillDeadcode/radiance#929`, `#935`, `#921`** (`@Perire`) — `core/gen` OOM/NaN fixes (`#929` → `#8`, `35edf457`), cancelled checkpoint / prefix probe / disk `host_spare_released` fixes (`#935` → `#42`, `d4cf5fcd`), disaggregated snapshot slicing 2× buffer-overflow fix (`#921` → `#43`, `55247071`):
  - *Omni verification:* Verified `shape_test`, `gen_test`, `video_gen_test`, `engine_memory_guard_test`, `mem_test`, `sched_test` **PASS**.
- **`StillDeadcode/radiance#940`** (`@LazySaintDaniel`) — `measure_mem_bw` best-of-5 copy timing (`rkcth/radiance-omni#19`, `b8b79f48`):
  - *Omni cleanup (`6cc2c308`):* Dropped unused `aql.h` include; `shard_auto_test` **PASS**.
- **`(upstream mainline)`** (`@Deadcode`) — Audio fleet flex-growth admission (`#24`, `5ada669b`), `docs/DISAGG.md` (`#52`, `2d2732f6`, all 6 flags & `export_copy_refs` verified), `oot_plugins.sh` `libv20`/`libgeneric` linking (`#47`, `b6d39bc2`), residual `chatfmt`/`chatparse` 4 safety guards salvaging everything outside skipped `#948` (`#58`, `4bcca3a7`).
- **`StillDeadcode/radiance#876`, `#879`, `#882`** (`@rkcth`) — Reordered-base alias refusal & regression test suite sync (`rkcth/radiance-omni#54`, `ad5bcd75`; `build_test` **1,133 checks**, `mtp_rrs_test` **37.6M checks** PASS).
- **`StillDeadcode/radiance#963`** (`@Aaaandy`) + **`(upstream mainline)`** (`@Deadcode`) — Radiance 2.7.0 docs, `NOTICE` credits & unified-memory 128 GiB Strix Halo compose pair (`rkcth/radiance-omni#41`, `fcf5bff9`):
  - *Omni fixes (`2aa14b51`):* Resolved Cubic P1/P2/P3 catches in unified-128 compose, `NOTICE`, and docs while keeping Omni `README.md`/`spec.md`.

#### Models, Architectures & Recipes
- **`StillDeadcode/radiance#923`** (`@Code000`) — `hyv4flash` (`Hy4-Flash` architecture plugin, ops & 15 `libr4d` kernels) (`rkcth/radiance-omni#51`, `eff9bd9c`):
  - *Omni tests & verification (`4a6e9c0e`):* Because `@Code000` is under Zero-Trust scrutiny, audited from first principles and added **17 live GPU-vs-`libref` kernel parity cases** (`libr4d/r4d_selftest_hy4.h`) + **`tests/hyv4flash_test.cpp`** (5 cases / 160 CTest checks) + `rad_op_dropped` fake; verified live `GPU 1` **17/17 Hy4-Flash GPU parity PASS**, **160/160 `hyv4flash_test` PASS**, `shipped_plugins_test` **1,645/1,645 PASS**.
- **`StillDeadcode/radiance#789`** (`@Hero422`) — Qwen3.5 decision readout models (`GLiDE`, `Meteor`, `Adjudex`, `pplx-decider`) + `attn_dense_h256_gqa6_bf16` (`rkcth/radiance-omni#15`, `35568568`):
  - *Omni hardening & fixes (`7272d039`, `da35a51b`):* Fixed unescaped inner double quotes breaking HIP `rad-convert` build; hardened `core/server/readout.cpp` against special-token prompt injection, softmax overflow, NaN sort, and malformed JSON; live `GPU 1` `r4d_selftest` **6/6** + `readout*` **5/5 PASS**.
- **`StillDeadcode/radiance#909`** (`@DominBear`) — Image filter upscaler API (`ESRGAN`, `RealPLKSR`, `DAT`, `Kandinsky ImageSR 2.0`) + `libcdna` Round 2 (`rkcth/radiance-omni#45`, `057044ec`, supersedes `#46`):
  - *Omni integration & verification:* Maintained **`RAD_ABI_VERSION=49u`** parity (with runtime `rad_abi_layout_hash()` protection); verified live `GPU 1` `abi_layout_test` (**53/53**), `images_test` (**578/578**), `ref_test` (**183,039/183,039**), `arch_test` (**303,852/303,852**), and all 4 upscalers loading cleanly on `0:gfx1201`.
- **`StillDeadcode/radiance#884`** (`@keptn42`) — Qwen vision `enc_merge` probe & overflow guard (`rkcth/radiance-omni#4`, `f59dfea1`):
  - *Omni test (`0726fcc5`):* Added `"3.2e-10"` overflow guard test (`nemotronh_test`, `glm5next_test`, `arch_test` **PASS**).
- **`StillDeadcode/radiance#866`** (`@testeddoughnut`) — Guard optional `hc_write_read` with `rad_op_declared` & `RAD_OP_OPT` (`rkcth/radiance-omni#17`, `056cfe2b`):
  - *Omni fix:* Added RAII `EnvGuard` in `arch_test.cpp`.
- **`StillDeadcode/radiance#919`** (`@Perire`) — Unquantised activation input for block-FP8 MTP `fc` weights (`rkcth/radiance-omni#7`, `0ce34b92`).
- **`StillDeadcode/radiance#911`** (`@davetha`) — LTX-2 pre-2.5 container vocoder alias compatibility (`rkcth/radiance-omni#20`, `8392f989`).
- **`StillDeadcode/radiance#916`** (`@gostar`) — Qwen4 IQ5R/IQ6R recipes & container docs (`rkcth/radiance-omni#21`, `632d35e4`):
  - *Omni fix (`1a6f50ee`):* Replaced `blk.40.*` wildcard with explicit MTP linears and clarified Omni auto-defaults.
- **`StillDeadcode/radiance#904`** (`@gostar`) — `qwen4exp` `--calib-dir` routed expert & `lm_head` Grams (`rkcth/radiance-omni#22`, `ca34ecb5`):
  - *Omni fix (`c0262ea4`):* Fixed `CalibFull::begin(..., g.n_layer + 1)` off-by-one & range check (`arch_test` **PASS**).

#### Kernels (`libr4d`, `libgeneric`, `libavx`, `libr3d`, `libv20`)
- **`StillDeadcode/radiance#899`** (`@naghs`) — DeepSeek-V4.1 wider E4M3 decode attention & chained MoE (`rkcth/radiance-omni#48`, `9f524c09`):
  - *Omni cleanup (`e879ff4e`):* Stripped 3 dead opt-in env vars (`RADIANCE_DS41_ATTN_WIDE`, `RADIANCE_DS41_CHAIN_MOE`, `RADIANCE_MOE_SCATTER_CHAIN`) and made 1024-thread E4M3 wide attention default-ON; live `GPU 1` `r4d_ggml_wmma_device_test` **232,632/232,632 PASS**.
- **`(upstream mainline)`** (`@Deadcode`) — `libr4d` N-rank exact one-shot all-reduce rework (`rkcth/radiance-omni#40`, `27b922b2`):
  - *Omni rebase fix & live `2× R9700` P2P verification (`cb679e25`):* Removed duplicate emulator declarations and verified live **`2× R9700` P2P** (`device_test` `14/14`, `r4d_ar_links_test` `18/18`, live `TP=2` `Qwen4-35B-A3B` + `DFlash2` **`810.1 tok/s`**).
- **`StillDeadcode/radiance#885`, `#886`** (`@keptn42`) — `rad_plugin_freed` null/empty/neg guard (`#885` → `#1`, `921d2ce9`) & chained `s_dcache_inv` acquire waits (`#886` → `#5`, `0a21dafe`): verified live on `GPU 1` (`r4d_selftest` `cross_check` **21/21**, chained ring-lap **100% PASS**).
- **`StillDeadcode/radiance#901`** (`@AnimusNull`) — GLM-5.3-Flash `gemm_nt_multi` slice selection (`rkcth/radiance-omni#34`, `f2f8dd47`): live `GPU 1` `glm5next_test` **41,268 checks PASS**.
- **`StillDeadcode/radiance#939`** (`@Perire`) — `libgeneric` Wave64 `qsa_select`, GDN conv/norm bounds, Raon >65535 rows, FP8 `kv_store` scale (`rkcth/radiance-omni#9`, `cdcca8d6`):
  - *Omni fixes (`960fe513`):* Guarded `z_need` integer overflow, allowed partial final `zblk`, and matched fused FP8 `kv_store` `1.0f / (float)ks`; live `GPU 1` `libgeneric.so` `r4d_selftest` **100% PASS**.
- **`StillDeadcode/radiance#894`** (`@rkcth`) — HIP/host bounds, NaN-to-E4M3 & parser guards (`rkcth/radiance-omni#55`, `9ea51228`):
  - *Omni fixes (`cf50c864`, `ce907abf`):* Removed shadowed duplicate `RAD_E_STRIDE` check in `libgeneric/gen_mhc.hip` (preserving `main`'s `RAD_E_ALIGN`) and aligned NaN BF16 `hcrows_relayout` assertions; live `GPU 1` `shipped_plugins_test` **248/248 PASS**.
- **`StillDeadcode/radiance#926`** (`@LazySaintDaniel`) + **`(upstream mainline)`** (`@Deadcode`) — Host `libavx` `hc_write_read` kernel & `libref` oracle (`rkcth/radiance-omni#25`, `8ef31ee3`):
  - *Omni fixes (`254033aa`):* Deduplicated `hc_write_apply` in `libref/ref_hc.cpp` and added `hc_write_read` test cases in `libavx/avx_cases.cpp` (`rad-avx-check` **PASS**).
- **`(upstream mainline)`** (`@Deadcode`) — `libr3d`/`libavx`/`libref` MoE gather/router fixes & `qsa_score_bf16` (`rkcth/radiance-omni#23`, `a5ad13c1`):
  - *Omni hardening (`a54f4fb1`):* Hardened `moe_gather`/`qsa_score` bounds, wired `qsa_score_bf16`, fixed `iqr_gate` priority (`fixture_test`, `ref_test`, `rad-avx-check` + `gfx1100` cross-compile **PASS**).
- **`StillDeadcode/radiance#888`, `#927`** (`@LazySaintDaniel`) — `libr3d` `i4r`/`i6r` rotated KV cache GQA 4/6/8/12 (`#888` → `#32`, `35d53907`, supersedes `#26`/`#27`/`#29`/`#30`) & `hc_read`/`hc_write_read`/`mtp_enter` (`#927` → `#38`, `e79a09e1`, supersedes `#28`/`#36`):
  - *Omni fixes (`53adffe7`, `b82db18d`):* Required exact GQA head multiple in `prefill_rot`, restricted `kv_store_i4r` to 4/6-bit (`#32`), and removed unchained `mtp_enter_bf16` from `kChained` (`#38`).
- **`StillDeadcode/radiance#902`, `#937`, `#874`, `#895`** (`@squarecylinder`) — `libr3d` per-head `qk_norm_rope` (`#902` → `#35`, `9f039f5e`), kb-major `w4nl` MoE experts (`#937` → `#39`, `03090ec4`), `RAD_LAYOUT_ANY` prefetch (`#874` → `#31`, `e0ec4410`), 32-way MLA paged split (`#895` → `#33`, `7a9806f3`):
  - *Omni fixes (`51768272`, `a14f3efa`, `a61c033e`):* Fixed `r3d_selftest.cpp:4401` compile error & pitched `qkv` handling (`#35`), and guarded `uint32` `kbs` stride overflow in kb-major `w4nl` MoE GEMM (`#39`).
- **`StillDeadcode/radiance#920`** (`@Perire`) — `libv20` (MI60 `gfx906`) GDN anchor-mode factor overflow, negative conv offset & tree-verify LDS alignment (`rkcth/radiance-omni#37`, `cd4522ae`):
  - *Omni hardening (`f14e00e9`):* Rejected anchor `gdn_recurrent_update` lengths exceeding `kRuTmax` on host (`v20_signed_iqr_test` + `gfx906` cross-compile **PASS**).

---

## 2. Standalone `OMNI-ONLY — DO NOT UPSTREAM` Features & Improvements

All capabilities below are maintained strictly in `radiance-omni` (`OMNI-ONLY`) and were verified preserved and tested on `v2.9.0`:

- **Qwen4-35B-A3B Multilingual Vocab Guard `v2` (`OMNI-ONLY`, `rkcth/radiance-omni#80`, `3871f669` — see [`docs/MULTILINGUAL_GUARD_QWEN4.md`](MULTILINGUAL_GUARD_QWEN4.md)):**
  - Zero-KL Gated Rank-2 Margin multilingual vocab guard with zero-sync GPU ops (`sample_mguard_gate`, `sample_mguard_apply`) across `libr4d`/`libgeneric`/`libavx`/`libref` + `kernelcommon/mguard/`, post-`</think>` EMA reset, and `RADIANCE_MGUARD_PROMPT_PRIOR=0` default.
  - **Empirical Live `GPU 1` Verification (`qwen4_multilingual_guard_v2b_real.bin` — Fix 4 real-hidden-state `A_proj[eu_latin]` refit):** **`0/272 (0.00%)`** unseen `dev_loo` leaks (`T=0.0` & `T=0.6`), **`1/544 (0.18%)`** pooled (`-93.8%` vs OFF, `-83.3%` vs `v2a`), **`25/25 (100.0%)`** SHA-256 bit-exact EN/Code/JSON/zh-CN (`0.000000` max logprob diff), `20/20` Axis 3 cross-lingual preservation, `-0.03%..-0.39%` `c=4` EN overhead; `RAD_TEST_STRICT=1` `multilingual_guard_test` **25/25 cases, 2,076/2,076 checks PASS**; `gpu_kernel_audit.py` **634 files clean (0 findings)**.
- **HATS v2/v3 + CAST v3 Geometry-Preserving Control Vectors (`OMNI-ONLY`):**
  - Factorized dual-slot routing (`THINK_ROUTE` + `OUTPUT_ROUTE`), optional Rank-2 orthogonal projection (`auto_refusal` `B3_dualprobe_s10`: `24/24` benign bit-exact, OR-Bench Hard `25%→5%`), split-layer dual-probe (`condition_layer2`) with cross-layer OR-latching, 4-bit `CastTurnContext`, turn-adaptive `force_close`, `kCvecMaxStack = 3` across all 5 backends (`libr4d`, `libgeneric`, `libavx`, `libref`, `libbw`).
  - **6-Arm `QuantBench` (`932 Core + 16 Prose`):** `Omni.3 + HATS v2` **`588/932`** (`50.1m`, Prose `D3 0.986`), `Omni.3 + HATS v3` **`584/932`** (**`#1 BFCL 91.25%`**, tied **`#1 AIME 81.67%`**, **`#1 c=6 591.0 tok/s`**, lowest truncs `13/932`).
- **Cognitive-State On-Policy Soft-Shield (`--cognitive-softshield`, `OMNI-ONLY`):** `L26` soft-shield (`qwen4_cognitive_softshield_v1.bin`) verified `100%` bit-exact on `Reasoning-60` & `collat98`.
- **Stage-2 Zero-KV `</think>` Exit (`--think-exit`, `OMNI-ONLY`):** Learned per-effort reasoning exit integrated cleanly alongside upstream `#922`'s hard token bounds.
- **Hardened `--prefix-cache-save` (`RADPCS02` + `flock` + full `prefix_file_identity()`, `OMNI-ONLY`):** Write-on-close persistence carrying YaRN/CAST/sidecar/GDN-SR identity fields, CRCs, and off-lock pinned-slot staging (`#57`).
- **`Q4DFly2DraftModel` (`DFly2-KV`, `0c9c584c`, `OMNI-ONLY`):** 4-layer zero-KV drafter for `Qwen4-35B-A3B`.
- **Lossless `<think>`-Deferred Tool Grammar (`a19cdb08`) & Token-ID `</think>` Fence (`6d01fd74`, `OMNI-ONLY`):** Preserves native reasoning before enforcing required/named tool-call GBNF, with code-span/quote-safe close gating (`164,469` checks PASS).
- **Filtered 2-Pass Exact Top-K (`4c33f1bf`, `1.79×` faster, default-ON in `libgeneric`) & Adaptive Greedy Verify Depth (`bf4008fa`).**
- **Wave-2 Omni Smart Auto-Defaults (`6fa6d342`, `OMNI-ONLY`):** Per-model verified KV/sampling/draft profiles (`--omni-defaults`), opt-in sibling-aware LPM admission & message-boundary checkpointing (`19ac8033`), and grammar-as-drafter jump-forward.
- **Read-Only Remote Dashboard (`--dashboard-readonly-remote`, `OMNI-ONLY`).**
- **Blackwell (`sm_120`) CUDA Backend (`libbw`) + Slim ROCm & Blackwell Dockerfiles / GHCR CI (`0ea116c6`):** Includes `bw_rad_gemm_fini` for all 5 Blackwell cuBLASLt rows (`#75`), passing `kernel_table_selftest` 100%.

---

## 3. Upstream Changes Intentionally Skipped or Rejected

| Upstream Source | Verified Author | Omni PR / Unit | Disposition | Exact Technical Rationale |
|---|---|---|---|---|
| `StillDeadcode/radiance#948` (`v2.7.0`) | `@fang64` / `@omnicy` | *(not ported)* | **SKIPPED** | Upstream Qwen4 tool-call grammar rewrite is strictly inferior to `radiance-omni`'s existing grammar (embedded `</parameter>`, CDATA `]`/`]]`, trailing newlines). All 4 unrelated `v2.7.0` `chatfmt`/`chatparse` safety guards were cleanly salvaged in **`#58`** (`4bcca3a7`). |
| `StillDeadcode/radiance#908` (`v2.7.0`) | `@squarecylinder` | `#6` (`port/up908`) | **REJECTED / CLOSED** | Dead default-OFF env var (`RADIANCE_QWEN35_MOE_CHAIN=0`), unexplained `first_gdn` empty lane-1 join in shared `arch/common/rad_block_gdn_q.h:714`, and untestable locally on `gfx1201`. |
| `StillDeadcode/radiance#925` (`v2.7.0`) | `@Code000` | `#44` (`port/up925`) | **REJECTED / CLOSED** | Unisolated 42-file mega-bundle ("30 audit bugfixes") that broke `convert_test` & `spark25_convert_test` and mixed unverified speculative changes (violates Zero-Trust policy). |
| `StillDeadcode/radiance#880`, `#862`, `#867`, `#869`, `#871`, `#872`, `#910`, `#907` (`v2.7.0`) | `@Gaspa79`, `@LazySaintDaniel`, `@DominBear` | `#16`, `#26`–`#30`, `#36`, `#46` | **CLOSED (SUPERSEDED)** | 100% superseded by consolidated merged PRs `#56` (`#880`), `#32` (`#862`/`#867`/`#871`/`#872`), `#38` (`#869`/`#910`), and `#45` (`#907`). |
| `v2.8.0` `core/cvec.{h,cpp}` partial (`U10`) | `@Deadcode` | `#60` (`v280/u10-cvec-security`) | **PARTIALLY REJECTED** | Rejected upstream's `CvecMode::Cast` refusal and deletion of `kCvecMaxStack` / `covers_token_gates()`, which would break `OMNI-ONLY` HATS v2/v3 + CAST v3. Only the security/file/JSON/finite guards were cherry-picked in **`#60`**. |
| `StillDeadcode/radiance#727` (Radar) | *(upstream declined)* | *(never ported)* | **REJECTED (AGREE W/ UPSTREAM)** | Continuous serving-time KV disk writeback causes consumer NVMe wear & serving I/O contention; keeping hardened write-on-close persistence (`RADPCS02`) only. |

---

## 4. Original-Author & Third-Party Credits Rollup

`radiance-omni` stands on [**`StillDeadcode/radiance`**](https://codeberg.org/StillDeadcode/radiance) by **Deadcode** and the Radiance community. All attributions below are verified from upstream `NOTICE` (`v2.7.0` `d6be929d09`, `v2.8.0` `ac71a0538b`) and commit logs:

- **Upstream Maintainer:** **`@Deadcode` (`StillDeadcode`)** — Core Radiance `v2.7.0` & `v2.8.0` architecture, security/parser/tokenizer/vendor hardening (`U01`), device/AQL (`U02`), `CardGate`/`SrvPin`/lifecycle concurrency (`U03`), incremental `sweep_dead` & 2-pass `trim_sparing` (`U04`), bounded multimodal encoder interleaving (`U05`), `HeatEngine`/`Mover` rollback (`U06`), `libr4d`/`libgeneric`/`libquant`/`libavx`/`libref` kernel fixes (`U07`, `U08`), architecture fixes (`U09`), `core/cvec.cpp` security hardening (`U10`), YAML 65536-node cap & `ws_pump.h` (`U11`), `rad-convert`/`kfixture`/`kbench` hardening (`U12`), grouped `rad_suite_*` + static QA audits + Clang 22 ASan fix (`U13`), `kernelcommon/` & `libhalo` dedup (`U17`), structural reorg (`U18`), `cputail` (`#53`), N-rank exact one-shot all-reduce (`#40`), `fleet`/`front` 2.7.0 (`#56`), off-lock prefix saves (`#57`), and `DISAGG.md` (`#52`).
- **Verified `v2.7.0` & `v2.8.0` Community Contributors:**
  - **`@Aaaandy`** (`#963` → `#41`)
  - **`@AnimusNull`** (`#833` → `#49`, `#901` → `#34`)
  - **`@bakon`** (`#965` → `#73`)
  - **`@Code000`** (`#923` → `#51`)
  - **`@davetha`** (`#911` → `#20`)
  - **`@DominBear`** (`#909` → `#45`, `libcdna` grid-Y → `#72`)
  - **`@eniga`** (`#968` → `#63`)
  - **`@Gaspa79`** (`#880` → consolidated in `#56`)
  - **`@gostar`** (`#916` → `#21`, `#904` → `#22`)
  - **`@Hero422`** (`#789` → `#15`, `#953` → `#14`)
  - **`@jbox5`** (`#877` → `#3`)
  - **`@keptn42`** (`#884` → `#4`, `#885` → `#1`, `#886` → `#5`)
  - **`@Kezi`** (`#966` → `#77`)
  - **`@LazySaintDaniel`** (`#888` → `#32`, `#926` → `#25`, `#927` → `#38`, `#940` → `#19`, `#987` → `#74`)
  - **`@maxexcloo`** (`#954`–`#957` → `#10`–`#13`, `#976`–`#983`/`#986` → `#62`, `#975` → `#67`)
  - **`@naghs`** (`#873` → `#2`, `#899` → `#48`, `#971` → `#61`)
  - **`@ominiverdi`** (`#922` → `#50`)
  - **`@Perire`** (`#919` → `#7`, `#920` → `#37`, `#921` → `#43`, `#929` → `#8`, `#935` → `#42`, `#939` → `#9`)
  - **`@rkcth`** (`#876`/`#879`/`#882` → `#54`/`#57`, `#894` → `#55`, plus all `radiance-omni` hardening, tests & `OMNI-ONLY` features)
  - **`@squarecylinder`** (`#874` → `#31`, `#895` → `#33`, `#896` → `#18`, `#902` → `#35`, `#937` → `#39`)
  - **`@steki`** (`#1006` → `#67`)
  - **`@testeddoughnut`** (`#866` → `#17`)
- **Upstream & Omni Third-Party Credits (preserved verbatim in `NOTICE`):** `cpp-httplib`, `yyjson`, `llama.cpp` (Jinja/chat/GBNF), React/Base UI/uPlot/Tailwind/Lucide/Geist (`dashboard/THIRD-PARTY-LICENSES.txt`), `Cloudflare clef`, `NandhaKishorM/laya`, `akivet/Mica`, `LiquidAI/d1`, `PDFium`, `Tencent Hy-Memory`, `Cudecnik`, `NVIDIA Nemotron 3.5`, `radiance-exl3` (Dylan Johnston / `exllamav3`), `mikoskinen/r9700-exact-serving`, and `LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA` (Apache 2.0, `multilingual_guard` compact artifact lineage).
