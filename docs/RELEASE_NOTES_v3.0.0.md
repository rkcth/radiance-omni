# Release Notes — Radiance Omni `v3.0.0`

> **Radiance Omni `v3.0.0`** builds directly on our `v2.9.0` upstream **`StillDeadcode/radiance v2.7.0` + `v2.8.0`** parity foundation (`RAD_ABI_VERSION=49u`), with warm gratitude and full attribution to **`@Deadcode`** and the Radiance community (see [`docs/RELEASE_NOTES_v2.9.0.md`](RELEASE_NOTES_v2.9.0.md) and [`NOTICE`](../NOTICE)).

- **Repository:** [`github.com/rkcth/radiance-omni`](https://github.com/rkcth/radiance-omni)
- **Upstream Baseline:** `StillDeadcode/radiance` `v2.7.0` (`d6be929d09`) + `v2.8.0` (`ac71a0538b`), **`RAD_ABI_VERSION=49u`**
- **Hardware Verified:** Local `2× AMD Radeon AI PRO R9700 (gfx1201)` (HIP Release + live `r4d_selftest` + full `N=1,324` QualityBench) and NVIDIA Blackwell `sm_120` CUDA build fixes

---

## 1. Standalone Omni-Only Features & Improvements (`OMNI-ONLY — DO NOT UPSTREAM`)

### 1.1 Two Built-In Modes — Normal (`auto`) & Uncensored (`auto_uncensored`) in One Download *(OMNI-ONLY)*
Every launch Qwen `.omni` bundle (`Qwen4-35B-A3B` BF16-PLE & DF2, `Qwen3.8-27B`, and `Qwen3.8-Flash-Next`) ships with **two built-in modes** inside a single `.omni` file — with **zero extra server CLI flags** required:

- **`auto` (`[default]`):** Runs automatically when `control_vector` is omitted, `null`, `true`, or `"auto"`. Delivers full HATS CAST + `think_exit` reasoning & coding quality with **normal stock safety untouched** and zero extra overhead.
- **`auto_uncensored` (per-chat / per-request opt-in):** Send `"control_vector": "auto_uncensored"` (or `["auto", "auto_uncensored"]`) on any request to keep full HATS CAST + `think_exit` quality while enabling uncensored mode on that stream — ideal for creative writing, thrillers, or fewer false refusals without downloading a second 30–100 GB model, without restarting the server, and without degrading coding or math chats.
- **`false`:** Disables all control vectors on that request (`"control_vector": false`).

**Engine & CLI additions (`OMNI-ONLY — DO NOT UPSTREAM`):**
- **Automatic `.omni` Secondary Slot Promotion (`core/engine_bringup.cpp`):** When an `.omni` container carries a valid non-default, non-CAST secondary `.hats` profile (such as `auto_uncensored`), the engine automatically enables `control_vector_slots` (`max(4, count + 2)`) and registers those profiles for per-request selection with zero CLI flags. Leftover `"default"` aliases and secondary `mode=cast` sections are ignored so they never spuriously enable slots or override `auto`.
- **Single-String `"auto_uncensored"` Composition (`core/server/server.cpp`, `core/cvec.h`):** Passing `"control_vector": "auto_uncensored"` on a CAST-enabled model automatically activates both CAST (`use_cast=true`) and the `"auto_uncensored"` slot — matching `["auto", "auto_uncensored"]` bit-for-bit with identical KV prefix-cache salting and zero double-acquisition.
- **`omni-cvec remove` (`core/format/omni.{h,cpp}`, `tools/omni_cvec.cpp`):** Append-only O(KB) profile removal from an `.omni` container's active directory & manifest without touching a single byte of the `WEIGHTS` section at offset `4096`.

### 1.2 Plug-and-Play Smart Auto-Defaults (`T=0.6` Qwen Coding Defaults & Lossless Disk PLE) *(OMNI-ONLY)*
- **Dynamic Hardware-Aware Auto-Defaults (`8eeeccdf`, `09fefd2a`):** Automatically sizes prefix-cache memory, checkpoint intervals (`checkpoint-interval: 512`, `prefix-resume: nearest`, `msg-boundary-ckpt: on`, `checkpoint-draft-window: true`), and multi-model co-residency budgets from live GPU VRAM & system RAM (`docs/OMNI_DEFAULTS.md`). Globally opt-out via `--no-omni-defaults` / `omni-defaults: false`.
- **Qwen `T=0.6` Coding Sampling Defaults (`28743866`, `1c87a45e`, `7954def0`):** Sets `T=0.6, top_p=0.95, top_k=20` for Qwen4 / Qwen3.5 / Qwen3.8 models, superseding passive container `generation.*` metadata while strictly preserving explicit user CLI/YAML/request sampling overrides.
- **Lossless BF16 PLE `ngram-placement: disk` (`face31f6`):** Defaults `qwen4exp` lossless BF16 PLE tables to direct disk streaming (`0 B` VRAM, `0 B` pinned RAM, instant startup). Always pass `--security-opt seccomp=unconfined` in Docker so Linux `io_uring` runs at full NVMe throughput instead of falling back to synchronous `pread()`, and `--ulimit core=0:0 -e HSA_ENABLE_COREDUMP=0` to prevent multi-GB ROCm core dumps on `/`.
- **Embedded `.omni#hats` SoftShield Fallback (`69c53145`):** Automatically resolves bundled `$RADIANCE_HOME/vectors/<rel>` cognitive SoftShield weights when serving single-file `.omni` containers.

### 1.3 Bundled 5-Bundle Offline Knowledge Base & Coprocessor Tool Suite (`omni_5`) *(OMNI-ONLY)*
- **85-Pack Cross-Linked Offline KB (`8eeeccdf`, `b7b56e45`):** `38,031` verified documents and `58,185` cross-links with zero GPL/NC/ND content (`data/coproc_kb/PROVENANCE_LICENSES.md`), organized into **5 clean bundles** with `--no-kb`, `--enable-packs`, and `--disable-packs` CLI filters, plus 87 bundled `.skillpack`s.
- **Zero-Flag Coprocessor CLI, MCP Server & OpenAI Proxy:** `cmake --install` bundles `cos_exec_cli` (Lua sandbox, exact math/symbolic workbench, tree-sitter syntax/type verifiers, offline KB search), `radiance-coproc-mcp`, and `radiance-omni-proxy` directly under `$RADIANCE_HOME`.

---

## 2. Engine, Kernel & Portability Bugfixes

- **RDNA4 `gfx1201` `hc_role_wait` / `hc_norm_down_tiled_kernel` Sync-Ordering Fix (`0bb2b086`):** Hardens barrier/memory sync ordering in `libr4d` hyper-connection tiled down-projection kernels on RDNA4 (`gfx1201`), verified with live GPU 1 `r4d_selftest`.
- **NVIDIA Blackwell `sm_120` (`libbw`) & Dockerfile Hardening (`c188ff27`):** Aligns `mtp_couple_propose` `q_temp`/`tokens`/`prev` buffers, hardens relayout/sampling paths, and tightens `deploy/blackwell/Dockerfile.blackwell` build checks.

---

## 3. Verified `v3.0.0` QualityBench Results (`N = 1,324`, `T = 0.6`, Local `2× R9700`)

![Radiance Omni v3.0.0 Qwen Family QualityBench](assets/v300_qwen_family_qualitybench.png)

Protocol: 100% apples-to-apples (`Stock` vs `Omni Release`), identical prompts/graders/seeds (`seed=42`, `max_tokens=16384`), `"temperature"` omitted on both arms so both run identical `T=0.6, top_p=0.95, top_k=20` coding defaults, `--security-opt seccomp=unconfined` (`io_uring` active):

| Model / Reference | Topology | AIME (60) | BFCL (400) | IFEval (541) | BCB-Hard (148) | LCB v6 (175) | Macro-5 | Micro-5 (`N=1,324`) | 16K Trunc | Wall Time |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Qwen4-35B-A3B** (Stock) | 2× TP=1, 32K, `T=0.6` | 83.33% | 91.25% | 84.47% | 25.68% | 49.14% | 66.77% | 75.23% | 76 | 1967s |
| **Qwen4-35B-A3B** (**Omni `v3.0.0`**) | 2× TP=1, 32K, `T=0.6` | **85.00%** | 90.00% | 83.18% | **29.05%** | **56.00%** | **68.65%** (`+2.82%` rel) | **75.68%** (`+0.60%` rel) | **12** | **1602s** |
| **Qwen3.8-27B** (Stock) | 2× TP=1, 32K, `T=0.6` | 61.67% | 89.50% | 91.68% | 20.27% | 52.57% | 63.14% | 76.51% | 169 | 15337s |
| **Qwen3.8-27B** (**Omni `v3.0.0`**) | 2× TP=1, 32K, `T=0.6` | **81.67%** | **89.75%** | **92.24%** | **31.08%** | **64.00%** | **71.75%** (`+13.64%` rel) | **80.44%** (`+5.14%` rel) | **42** | **8778s** |
| **Qwen3.8-Flash-Next** (Stock) | TP=2, 64K, `T=0.6` | 70.00% | 90.25% | 92.05% | 10.14% | 51.43% | 62.77% | 75.98% | 213 | 10514s |
| **Qwen3.8-Flash-Next** (**Omni `v3.0.0`**) | TP=2, 64K, `T=0.6` | **95.00%** | **91.75%** | **92.61%** | **31.08%** | **72.00%** | **76.49%** (`+21.86%` rel) | **82.85%** (`+9.04%` rel) | **40** | **9347s** |
| *Claude Sonnet 5.5 (`--effort high`)* | *Frontier API Reference* | *98.33%* | *89.50%* | *91.13%* | *65.54%* | *90.29%* | *86.96%* | *87.99%* | *0* | *API* |
| *Claude Opus 5.5 (`--effort high`)* | *Frontier API Reference* | *100.00%* | *94.50%* | *93.90%* | *78.38%* | *93.14%* | *91.98%* | *92.52%* | *0* | *API* |

---

## 4. 3-Tier Model Support Policy

- **Tier 1 — Flagship:** `Qwen4-35B-A3B`, `Qwen3.8-27B`, `Qwen3.8-Flash-Next` (launching in `v3.0.0`), with **`Gemma-4-31B-it`** joining Tier 1 in **`v3.0.1`**. Full `.omni` bundles (`auto` + `auto_uncensored`), active HATS/CAST updates, full 5-suite QualityBench verification, and priority bugfixes.
- **Tier 2 — Supported / Runnable:** Notable Radiance-supported models with full engine support, `omni_5` tools & offline KBs, and smoke-test verification (no ongoing HATS forging).
- **Tier 3 — Maintenance-Only / Legacy:** Superseded or lower-demand models — including **`Ripple-65B`** post-`v3.0.0` (bugfixes and smoke-testing only; no ongoing HATS or new feature updates).

---

## 5. Upstream Attribution & Scope

- Radiance Omni `v3.0.0` does not ingest a new upstream mainline release beyond `v2.8.0` (`ac71a0538b`); full per-PR upstream attribution and inline Omni hardening notes for `StillDeadcode/radiance v2.7.0` and `v2.8.0` remain documented in [`docs/RELEASE_NOTES_v2.9.0.md`](RELEASE_NOTES_v2.9.0.md) and [`NOTICE`](../NOTICE).
- All `OMNI-ONLY` features in Section 1 (`omni_auto_defaults`, `.omni`/`.hats` auto-slot promotion, `"auto_uncensored"` composition, `omni_5` offline KB/coprocessor stack) are permanently scoped to `radiance-omni` and marked `Omni-Only: true (do not upstream)`.
