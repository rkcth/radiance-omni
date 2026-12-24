# Radiance Omni

**Radiance Omni** ([`github.com/rkcth/radiance-omni`](https://github.com/rkcth/radiance-omni) · [`codeberg.org/rkcth/radiance-omni`](https://codeberg.org/rkcth/radiance-omni)) is a multi-vendor community fork of [`StillDeadcode/radiance`](https://codeberg.org/StillDeadcode/radiance) written in C++20, HIP, and CUDA. It serves language and vision-language models, embeddings, rerankers, speech recognition, text-to-speech, music, image, video, and 3D generation behind one process and one port — across **AMD RDNA4 / RDNA3 / Strix Halo / RDNA2**, **NVIDIA Blackwell (`sm_120`)**, and **x86-64 CPU**.

> **Release `v3.1.1`:** **Radiance Omni `v3.1.1`** brings the **2-command Linux installer & `radiance-omni` CLI**, **4 Standard Built-In Profiles (`auto`, `auto_uncensored`, `prose_en`, `prose_de`)** across the 3 repacked `v3.1.1` `.omni` bundles (**Muse-Glimmer-1.5-30B `80.16%` + per-route `T=0.6`**, **NemoChonk-Nano-95B-A7B `77.79%`**, and **Qwen3.8-27B 16 GB EXL3**; **Qwen4-35B-A3B**, **Qwen3.8-27B 32 GB IQ8R**, and **Qwen3.8-Flash-Next** retain `auto` & `auto_uncensored`), **Zero-YAML 1-Command Launch**, verified **AMD RDNA4 + real 16 GB NVIDIA Blackwell (`sm_120`) desktop silicon** support, and the bundled 5-bundle offline knowledge & coprocessor tool suite (`omni_5`, `38,406` docs) — all built directly on top of upstream **`StillDeadcode/radiance`** (`v2.11.0` parity) and **`keptn42/radiance-ktq`** with warm gratitude and full attribution. See **[`docs/RELEASE_NOTES_v3.1.1.md`](docs/RELEASE_NOTES_v3.1.1.md)** and [`NOTICE`](NOTICE).

> **Quick Install (Prebuilt Docker Containers — No Compiling Required):**
> - **2-Command Linux CLI (AMD & NVIDIA Blackwell):** See **[Quick Install (2 Commands)](#quick-install-2-commands)** below (`install.sh` + `radiance-omni`)
> - **AMD GPUs (RX 9000 / RX 7000 / Strix Halo) & CPU:** **[`docs/INSTALL_AMD_DOCKER.md`](docs/INSTALL_AMD_DOCKER.md)**
> - **NVIDIA Blackwell GPUs (RTX 5060 Ti / 5070 Ti / 5080 / 5090 / RTX PRO 6000):** **[`docs/INSTALL_NVIDIA_DOCKER.md`](docs/INSTALL_NVIDIA_DOCKER.md)**
> - **Offline Knowledge Base Catalog (`87` packs / `38,406` docs):** **[`docs/KNOWLEDGE_BASE_CATALOG.md`](docs/KNOWLEDGE_BASE_CATALOG.md)**

Its HTTP and WebSocket API serves OpenAI-compatible (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/embeddings`, `/v1/images/*`, `/v1/audio/*`, `/v1/videos`, `/v1/realtime`), Anthropic-compatible (`/v1/messages`), reranking/metrics (`/v1/rerank`, `/metrics`, `/tokenize`), and legacy completion (`/completion`, `/infill`, `/props`) endpoints. Architectures, kernel libraries, and quantisers are `.so` plugins using a stable C ABI (ABI 52, [`docs/PLUGIN.md`](docs/PLUGIN.md)).

---

## Quick Install (2 Commands)

Install the self-contained `radiance-omni` Linux CLI (`~/.local/bin/radiance-omni`, pure Python 3 stdlib, zero `sudo`, zero `pip` deps) and launch any `.omni` model without memorizing Docker flags:

```bash
# 1. Install the CLI and check GPU / driver / Docker readiness (Linux Mint, Ubuntu, Fedora, Arch)
curl -fsSL https://raw.githubusercontent.com/rkcth/radiance-omni/main/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

# 2. Browse curated .omni bundles & VRAM tiers, then run your chosen model
radiance-omni list
radiance-omni run qwen3.8-27b                 # auto-picks 16gb vs 32gb variant, verifies SHA-256!
# Optional: add `--with-tools` on `:blackwell-v3.1.1` to also start the bundled omni_5 KB/tool proxy
#           (slim FROM-scratch AMD `:v3.1.1` omits python3; for host omni_5 tools, run
#            `python3 tools/radiance-omni-proxy --upstream http://127.0.0.1:8000` from a built source checkout
#            with `cos_exec_cli` and unpacked `coproc_kb`)
```

Helpful CLI commands:
- `radiance-omni doctor` — checks OS/distro (including Linux Mint `UBUNTU_CODENAME`), kernel `>= 6.12` (AMD RDNA4), NVIDIA driver `>= 570` / Blackwell `sm_120`, Docker & `render`/`video` groups, and free disk space with copy-paste fixes.
- `radiance-omni run <model> --dry-run` — previews the resolved variant, pinned GHCR image (`:v3.1.1` / `:blackwell-v3.1.1`), and exact `docker run` command before downloading.
- `radiance-omni update --check` — zero-telemetry, compatibility-gated check against [`docs/omni_manifest.json`](docs/omni_manifest.json) for both engine upgrades and compatible `.omni` updates.

---

## Which `.omni` Should I Use? (`v3.1.1`)

All Radiance Omni `.omni` bundles are **single-file, self-verifying containers** (weights + drafter + embedded HATS profiles + hardware metadata in one download) that run on both **AMD ROCm (`ghcr.io/rkcth/radiance-omni:v3.1.1`)** and **NVIDIA Blackwell (`ghcr.io/rkcth/radiance-omni:blackwell-v3.1.1`)**, and launch in **one command with zero YAML** (`radiance /models/<file>.omni --port 8000`).

| Your Hardware & Priority | Best `.omni` Pick | Download File (Size) | QualityBench 5-Benchmark Avg (`N=1,324`) | Verified Speed & Fit |
|---|---|---|---:|---|
| **16 GB GPU — Best Overall** *(RTX 5070 Ti / 5060 Ti 16 GB, RX 9070 / 9070 XT)* | **[Qwen3.8-27B `3.50 bpw` EXL3-v3.1 QAD](https://huggingface.co/rkcth/Qwen3.8-27B-Radiance-Omni)** | `qwen3.8-27b-exl3-3.50bpw-16gb-v1.omni` (`13.37 GiB`) | `71.75%` *(IQ8R ref; `90.0%` Dev-30 parity on EXL3)* | `12.07 GiB` VRAM w/ DFlash2 + Vision in RAM · **`102 tok/s` (`c=1`) / `259 tok/s` (`c=4`)** · `37K–63.6K` ctx (`i8`/`i6r`/`i4r`) |
| **16 GB GPU + 64 GB RAM — Max Intelligence** *(RTX 5070 Ti / 5060 Ti / RX 9070)* | **[NemoChonk-Nano-95B-A7B `IQ8R`](https://huggingface.co/rkcth/NemoChonk-Nano-95B-A7B-Radiance-Omni)** | `nemochonk-nano-95b-a7b-iq8r-v1.omni` (`55.17 GiB`) | **`77.79%`** (`96.67%` AIME, `93.72%` IFEval, `79.43%` LCB6) | `expert_tiered` (`fp8` KV, `host_pool_mib: 57344`, `mbt: 512`) · **`47.3 tok/s`** verified engine decode! |
| **32 GB GPU — Highest Benchmark Quality** *(AMD R9700 / RTX 5090)* | **[Muse-Glimmer-1.5-30B `KTQ m500`](https://huggingface.co/rkcth/Muse-Glimmer-1.5-30B-Radiance-Omni)** 🏆 | `muse-glimmer-1.5-30b-ktq-m500-tp1-v1.omni` (`25.20 GiB`) | **`80.16%`** 🏆 *(all-time local record, `+3.17 pp` vs `76.99%` same-quant stock; `v3.1.1` adds `+2.22 pp` SWE-60 per-route `T=0.6`)* | `22.88 GiB` VRAM (`tp=1`, `i8` KV, DFlash2 `block` verify, up to `128K` ctx) · **`80–128 tok/s`** (`106 tok/s` @ 63K ctx!) |
| **32 GB GPU — Fastest Coding + Tools + Vision** *(AMD R9700 / RTX 5090; also fits 16 GB tiered)* | **[Qwen4-35B-A3B `SuperQuant RCO4.3 BF16-PLE`](https://huggingface.co/rkcth/Qwen4-35B-A3B-Radiance-Omni)** ⚡ | `qwen4-35b-a3b-superquant-rco43-bf16ple-df2-v3.omni` (`60.72 GiB`, `0 B` VRAM/RAM disk PLE) | **`70.46%`** *(v3.1.0 record: `88.33%` AIME, `33.11%` BCB-Hard, `90.75%` BFCL)* | **`757 tok/s`** batch (`1.60×` faster than OpenCAST) · full `omni_5` co-processor tools & `38,406`-doc offline KB |
| **32 GB GPU — Dense All-Rounder (`W8A8` Full-Precision Quant)** *(AMD R9700 / RTX 5090)* | **[Qwen3.8-27B `IQ8R + DFlash2`](https://huggingface.co/rkcth/Qwen3.8-27B-Radiance-Omni)** | `qwen3.8-27b-iq8r-dflash-v2.omni` (`28.77 GiB`) | **`71.75%`** (`81.67%` AIME, `92.24%` IFEval, `64.00%` LCB6) | `26.5 GiB` VRAM (`tp=1`) + BF16 Vision + DFlash2 (`tp=2` for `64K+` ctx) |
| **2× 32 GB / 96 GB — Ultra-Fast Reasoning MoE** *(2× R9700 / 2× RTX 5090 / RTX PRO 6000)* | **[NemoChonk-Nano-95B-A7B `IQ8R`](https://huggingface.co/rkcth/NemoChonk-Nano-95B-A7B-Radiance-Omni)** 🚀 | `nemochonk-nano-95b-a7b-iq8r-v1.omni` (`55.17 GiB`) | **`77.79%`** (`96.67%` AIME, `93.72%` IFEval, `79.43%` LCB6) | `28.3 GiB/card` (`tp=2`) or `1× 96 GB` (`tp=1`), native `fp8` KV · **`677 tok/s`** batch (`1.78×` faster vs stock; **`2.6×` faster** than Qwen3.8-Flash-Next!) |
| **2× 32 GB / 96 GB — Massive Vision + Long-Context MoE** *(2× R9700 / RTX PRO 6000; or 32 GB + 128 GB RAM)* | **[Qwen3.8-Flash-Next `IQR-v4`](https://huggingface.co/rkcth/Qwen3.8-Flash-Next-Radiance-Omni)** | `qwen3.8-next-flash-iqr-v4-v2.omni` (`113.36 GiB`) | **`76.49%`** (`95.00%` AIME, `91.75%` BFCL, `92.61%` IFEval) | `TP=2` + `128 GB` RAM or `96 GB` workstation · Vision + native MTP + auto `i6r` KV (`171 tok/s` in `v3.1.0`) |

### Platform & Mode Notes

- **AMD RDNA4 / RDNA3 / Strix Halo:** Use `ghcr.io/rkcth/radiance-omni:v3.1.1` (or `:latest`). Automatically selects verified `i6r` / `i4r` (on tight `16 GB` VRAM) / `i8` / `fp8` KV cache per model.
- **NVIDIA Ada (`sm_89` — single-GPU RTX 4090 / 4080 / 4070 Ti Super, driver `>= 570`; multi-GPU `2× 4090` Experimental) & Blackwell (`sm_120` — RTX 5060 Ti / 5070 Ti / 5080 / 5090 / RTX PRO 6000):** Unified `sm_89` + `sm_120` CUDA container (`:cuda-*` / `:blackwell-*` tags share one OCI digest; GeForce `cuda-compat` purged). Verified on real 16 GB Blackwell desktop silicon; Ada `sm_89` shares the same kernels (including Hadamard-rotated `i6r`/`i4r` KV) and live free-VRAM headroom defaults.
- **Built-In Per-Request Profiles (`auto`, `auto_uncensored`, `prose_en`, `prose_de`):** The 3 `v3.1.1` repacked `.omni` bundles (`Muse-Glimmer-1.5-30B`, `NemoChonk-Nano-95B-A7B`, `Qwen3.8-27B 16 GB EXL3`) embed all **4 profiles** (`auto` default, `auto_uncensored`, `prose_en`, `prose_de`); `Qwen4-35B-A3B`, `Qwen3.8-27B 32 GB IQ8R`, and `Qwen3.8-Flash-Next` ship with `auto` + `auto_uncensored`. Switch per request via `"control_vector": "<name>"` (or `"control_vector": false` for unsteered) with zero server restart.

---

## Radiance Omni `v3.0.0` QualityBench (`N = 1,324`, `T = 0.6`, Apples-to-Apples)

![Radiance Omni v3.0.0 Qwen Family QualityBench](docs/assets/v300_qwen_family_qualitybench.png)

All 3 launch Qwen `.omni` bundles were evaluated head-to-head (`Stock` vs `Omni Release`, identical prompts/graders/seeds, `"temperature"` omitted so both arms use the exact same `T=0.6, top_p=0.95, top_k=20` coding defaults, `max_tokens=16384`) on local `2× AMD Radeon AI PRO R9700 (gfx1201)` against Claude Sonnet 5.5 and Claude Opus 5.5 evaluated on the exact same 5-suite harness (`AIME 2024+2025` 60, `BFCL` 400, `IFEval Strict` 541, `BigCodeBench-Hard` 148, `LiveCodeBench v6` 175):

| Model / Reference | Topology | AIME (60) | BFCL (400) | IFEval (541) | BCB-Hard (148) | LCB v6 (175) | 5-Benchmark Avg | Total Pass Rate (`N=1,324`) | 16K Trunc | Wall Time |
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

## Four Built-In Profiles — `auto`, `auto_uncensored`, `prose_en` & `prose_de` in One Download

Starting in **`v3.1.1`**, the 3 updated `.omni` bundles (`Muse-Glimmer-1.5-30B`, `NemoChonk-Nano-95B-A7B`, `Qwen3.8-27B 16 GB EXL3`) ship with **four standard built-in profiles** embedded directly inside the single `.omni` file — with **zero extra server CLI flags** needed (`Qwen4-35B-A3B`, `Qwen3.8-27B 32 GB IQ8R`, and `Qwen3.8-Flash-Next` retain `auto` + `auto_uncensored`):

- **`auto` (default):** Runs automatically whenever `control_vector` is omitted, `null`, `true`, or `"auto"`. Delivers full HATS CAST + `think_exit` reasoning & coding quality (plus per-route `T=0.6` coding/tools on Muse 1.5) with **normal stock safety untouched** and zero extra overhead.
- **`auto_uncensored` (per-request opt-in):** Pass `"control_vector": "auto_uncensored"` on any request to enable surgical refusal projection on that stream without restarting the server or degrading coding/math chats.
- **`prose_en` (per-request opt-in):** Dedicated English anti-slop / natural literary prose control vector — crisp, cliché-free creative writing kept cleanly separate from `auto` so IFEval and coding stay untouched.
- **`prose_de` (per-request opt-in):** Dedicated German natural literary prose control vector for idiomatic literary German writing.
- **`false`:** Disables all control vectors on that request (`"control_vector": false`).

```sh
# Normal mode (default — HATS CAST + think_exit, stock safety untouched):
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.8-27b","messages":[{"role":"user","content":"Solve ..."}]}'

# Uncensored mode on a single chat/stream (HATS CAST + think_exit + uncensored):
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.8-27b","control_vector":"auto_uncensored","messages":[{"role":"user","content":"Write a noir thriller scene..."}]}'
```

---

## 3-Tier Model Support Policy

To keep engineering and verification effort focused on the strongest models at each hardware tier:

| Tier | Models | Support Scope |
|---|---|---|
| **Tier 1 — Flagship** | `Qwen4-35B-A3B`, `Qwen3.8-27B`, `Qwen3.8-Flash-Next` (`v3.0.0`); **`Gemma-4-31B-it`** joining in **`v3.0.1`** | Full `.omni` bundles (`auto` + `auto_uncensored`), actively updated HATS/CAST & new Omni features, full 5-suite QualityBench verification, priority bugfixes. |
| **Tier 2 — Supported / Runnable** | Notable upstream Radiance-supported models | Full engine support, automatic `omni_5` tools & offline KBs, optional profile defaults; smoke-tested without ongoing HATS forging. |
| **Tier 3 — Maintenance-Only / Legacy** | Superseded or lower-demand models (including **`Ripple-65B`** post-`v3.0.0`) | Bugfixes and smoke-test maintenance only; no ongoing HATS or new feature updates post-`v3.0.0`. |

---

## Docker Recommended Flags (`io_uring` Disk PLE & Zero Core Dumps)

When running Radiance Omni inside Docker (especially on AMD ROCm or with Qwen4 lossless BF16 disk PLE), always include:

```sh
docker run --rm \
  --device /dev/kfd --device /dev/dri --group-add video \
  --security-opt seccomp=unconfined \
  --ulimit core=0:0 -e HSA_ENABLE_COREDUMP=0 \
  ...
```

- **`--security-opt seccomp=unconfined`**: Allows Linux `io_uring` so Qwen4's lossless BF16 PLE `ngram-placement: disk` reads at full NVMe speed instead of falling back to synchronous `pread()`.
- **`--ulimit core=0:0 -e HSA_ENABLE_COREDUMP=0`**: Prevents ROCm/Ubuntu `apport` from dumping multi-GB GPU core files to `/` if a container ever aborts.

---

## Clean Multilingual Output for Qwen4-35B-A3B (`multilingual_guard v2`)

**The problem:** Qwen4-35B-A3B is a remarkably strong small MoE model, but it has a well-known quirk: when replying in German, French, Spanish, Italian, Portuguese, Dutch, Polish, Korean, Russian, and other non-English languages, it occasionally slips random Chinese characters (or stray foreign-script tokens) right into the middle of a sentence.

**Our fix:** Radiance Omni includes a built-in, opt-in **Multilingual Guard (`multilingual_guard v2`)** designed specifically for Qwen4-35B-A3B:

- **Stops random Chinese character leaks in non-English replies:** Catches and blocks stray Chinese/foreign-script slips across European and non-Latin languages (`0/272` leaks on unseen European-language tests, and `-93.8%` fewer leaks overall compared to running unguarded).
- **Leaves English, code, JSON, and Chinese 100% untouched:** When you prompt in English, write code, call tools/JSON, or intentionally ask for Chinese or a translation, the guard steps completely out of the way — producing **100% bit-for-bit identical outputs** (`25/25` English/code/JSON/Chinese checks with zero logprob difference, and `20/20` cross-lingual translation prompts preserved).
- **Virtually zero speed cost:** Runs directly on the GPU without stalling the decoding pipeline, adding essentially zero overhead on English (`<0.4%`) and only ~1–3% when actively protecting non-English replies.
- **Tiny & opt-in:** Enabled with a single `multilingual-guard:` line in `radiance.yaml` using a compact `361 KiB` guard file — off by default when not configured.

For the full technical breakdown — algorithm architecture, zero-sync GPU kernels, Fix-4 real-hidden-state calibration, live `R9700` A/B benchmarks, and configuration knobs — see the deep dive in **[`docs/MULTILINGUAL_GUARD_QWEN4.md`](docs/MULTILINGUAL_GUARD_QWEN4.md)**.

---

## Highlights in `v3.0.0` (Building on `v2.9.0`)

- **Plug-and-Play `.omni` v1.0 Bundles with Two Built-In Modes (`auto` & `auto_uncensored`) *(OMNI-ONLY)*:** Single-file Merkle-rooted containers with automatic secondary slot registration (`core/engine_bringup.cpp`) and single-string `"control_vector": "auto_uncensored"` CAST+uncensored per-stream opt-in (`core/server/server.cpp`), plus `omni-cvec remove` for append-only profile cleanup without touching weight bytes.
- **T=0.6 Qwen Coding Auto-Defaults & Lossless Disk PLE *(OMNI-ONLY)*:** Automatic model profiles set `T=0.6, top_p=0.95, top_k=20` for Qwen4 / Qwen3.5 / Qwen3.8 (superseding passive container `generation.*` metadata while respecting explicit user/request overrides), lossless BF16 PLE `ngram-placement: disk` for Qwen4, dynamic VRAM/RAM-aware KV prefix caching, and bundled SoftShield auto-discovery (`docs/OMNI_DEFAULTS.md`).
- **5-Bundle Offline Knowledge & Coprocessor Suite (`omni_5`) *(OMNI-ONLY)*:** Bundled 85-pack cross-linked offline KB (`38,406` docs, `84,814` edges, zero GPL/NC/ND) organized into 5 clean bundles with `--no-kb`, `--enable-packs`, and `--disable-packs` filtering, `cos_exec_cli`, `radiance-coproc-mcp`, and `radiance-omni-proxy`.
- **RDNA4 `gfx1201` `hc_role_wait` / `hc_norm_down_tiled_kernel` Sync-Ordering Hardening (`0bb2b086`):** Hardens barrier ordering on RDNA4 hyper-connection tiled down-projection kernels (`libr4d`).
- **Full Upstream `StillDeadcode/radiance v2.7.0` + `v2.8.0` Parity:** Audited and merged PR-by-PR across 70+ PRs with inline Omni hardening, bugfixes, and live GPU verification — see **[`docs/RELEASE_NOTES_v3.0.0.md`](docs/RELEASE_NOTES_v3.0.0.md)** and **[`docs/RELEASE_NOTES_v2.9.0.md`](docs/RELEASE_NOTES_v2.9.0.md)**.

---

## What Makes Radiance Omni Special

1. **Multi-Vendor GPU Support (AMD + Native NVIDIA Blackwell `sm_120` + CPU)**
   - **AMD RDNA4** (`gfx1200`, `gfx1201`, `gfx12-generic`): `libr4d`, plus `plugin/exl3i` (EXL3-V3 trellis linears) and `plugin/glm`.
   - **AMD RDNA3 / 3.5** (`gfx11xx`, `gfx11-generic`, Strix Halo `gfx1151`): `libhalo` (WMMA) and `libr3d`.
   - **AMD RDNA2 / Vega 20 / CDNA1** (`gfx103x`, `gfx906`, `gfx908`): `libr2d`, `libv20`, and `libcdna` (opt-in via `RAD_GPU_TARGETS`), backed by `libgeneric` shared GPU fallback kernels.
   - **NVIDIA Blackwell (`sm_120` / `sm_120-virtual`)**: Native CUDA device backend (`core/device/cuda_device.cpp`) and Phase-1 `libbw` kernel plugin (`cuBLASLt`, paged FlashAttention-style kernels, full HATS/CAST v3+ steering ops, Ripple `lerp_sigmoid`) compiled with `CMAKE_CUDA_ARCHITECTURES="120;120-virtual"` and dynamic `cudaMemGetInfo` budgeting — verified **40/40 PASS** on live **NVIDIA RTX PRO 6000 (96 GB, GB202)** and engineered with zero >16 GB assumptions for consumer **NVIDIA RTX 5070 Ti (16 GB GDDR7, GB203)**.
   - **CPU (x86-64)**: `libavx` (AVX-512 / AVX2+FMA / AVX / scalar) and `libref` serve models without a GPU.

2. **Single-File `.omni` v1.0 & `.hats` v1.0 Versioned Containers (Zero-Copy `mmap` + Two Built-In Modes)**
   - **`.hats` v1.0** (`<model>-v<N>.hats`): Self-verifying single-file control-vector bundle combining the UTF-8 JSON manifest and 64-byte aligned row-major tensors with whole-file SHA-256 verification and monotonic `artifact_version >= 1`.
   - **`.omni` v1.0** (`<model>-v<N>.omni`): Single-file, 4 KiB-aligned, Merkle-rooted container wrapping a verbatim RAD2 `WEIGHTS` section at offset `4096` (zero-copy `RadFile::open_slice` `mmap` — zero weight copying, full `O_DIRECT` alignment preserved!), embedded `.hats` profiles (`auto` default + `auto_uncensored` per-stream opt-in, auto-registered with zero extra CLI flags), and `hardware.profiles[]` memory metadata.
   - Ships with native `rad-info` (`.rad` / `.omni` / `.hats`), `omni-pack`, and `omni-cvec` (`list`, `verify`, `extract`, `remove`, and O(MB) append-only `add` without touching weight bytes).

3. **HATS / CAST v3+ GPU-Native Control Vectors (Bundled in [`control-vectors/`](control-vectors/))**
   - Full GPU-native steering (`RAD_STEER_CLAMPED_NORM_COS`, `hc=1` and `hc=4` full-stream routers, Rank-32 OOD abstention with whitening modes 0/1/2, commit-only Leaky-PID and soft-ramp `token_gates`, per-request `"control_vector": "auto_uncensored"` opt-in, and `X-Control-Vector` header).
   - 100% backward-compatible with legacy `.control-vector.gguf` + `.json` sidecars alongside native `.hats` v1.0 bundles.
   - Clean production control-vector bundles included directly in [`control-vectors/`](control-vectors/) and published at [`rkcth/Radiance-Control-Vectors`](https://huggingface.co/rkcth/Radiance-Control-Vectors).

4. **Stage-2 Zero-KV `</think>` / `<channel|>` Exit (`think_exit_by_effort`)**
   - Opt-in sampler logit-bias reasoning budget enforcement with zero extra KV memory and per-effort profiles (`low` / `medium` / `high`).
   - **Sealed Vault Verified Benchmarks:**
     - **Qwen3.8-Flash-Next:** AIME **`65% -> 90%`**, BigCodeBench-Hard **`10.1% -> 29.7%`**.
     - **Qwen3.8-27B:** AIME **`61.7% -> 78.3%`** (`80.0%` with TTC), BigCodeBench-Hard **`16.9% -> 30.4%`** at **`-54.3%` output tokens**.

5. **Router-Coupled Native C++ KV-Shared Parallel TTC (`ttc_route_n`)**
   - Native in-process test-time compute (`core/server/ttc.{h,cpp}`) with shared prompt KV cache, CAST router-coupled branching (`ttc_route_n`), Elastic `N`, Early Sibling Cancellation, and `--max-ttc-seqs` slot sizing.

6. **Ricursive AI Ripple-65B (`arch/ricursive`) + Hybrid DFlash2 Speculative Decoding**
   - Full PeriNorm dense decoder with 4:1 SWA+RoPE / Full+NoPE attention, value residual (`lerp_sigmoid`), gated attention, clamped SwiGLU, split `kv_draft` (`4096` / `16384`), and `taps=4` DFlash2 (`140–174 tok/s`, `761K` `i8` KV context on `2× R9700`).

7. **RDNA4 `r4dchain` Hang Guard**
   - Fixes the HDP-vs-`write_index` race, enforces slot reuse margin, and uses relaxed polling on all-reduce barriers for rock-solid long-running RDNA4 chained execution.

8. **Plug-and-Play Smart Auto-Defaults & Bundled Offline Coprocessors ([`docs/PLUG_AND_PLAY_LAUNCH_GUIDE.md`](docs/PLUG_AND_PLAY_LAUNCH_GUIDE.md), [`docs/OMNI_DEFAULTS.md`](docs/OMNI_DEFAULTS.md))** *(OMNI-ONLY)*
   - **Zero-Config Launch Across `16 GB`, `32 GB`, and `Dual 32 GB`:** Automatically configures multi-turn KV prefix caching (`checkpoint-interval: 512`, `prefix-resume: nearest`, `msg-boundary-ckpt: on`, `checkpoint-draft-window: true`, hardware-aware `prefix-cache-mib`), official per-model sampling defaults (`T=0.6, top_p=0.95, top_k=20` coding defaults for Qwen4 / Qwen3.5 / Qwen3.8; official maker defaults for Gemma 4, Ripple, and Inkling 2), lossless BF16 PLE `ngram-placement: disk` for Qwen4 (`0 B` VRAM, `0 B` pinned RAM, instant boot; pass `--security-opt seccomp=unconfined` in Docker so `io_uring` runs at full speed instead of falling back to synchronous `pread()`; use `ngram-placement: ram` only on slow HDDs), verified `i8` KV on `qwen4exp` (keeping unverified models safely on lossless `bf16`), `.omni` embedded `.hats` + bundled SoftShield auto-discovery, and opt-in `--multilingual-guard auto`. Globally reversible via `omni-defaults: false` / `--no-omni-defaults`.
   - **Bundled 85-Pack Cross-Linked Offline KB (`38,406` docs, `84,814` edges, 0 GPL/NC/ND) & Zero-Flag MCP/OpenAI Tools:** `cmake --install` and GHCR images automatically bundle `cos_exec_cli`, `radiance-coproc-mcp`, `radiance-omni-proxy`, and all verified offline KB packs + 87 `.skillpack`s (`data/coproc_kb/PROVENANCE_LICENSES.md`). Run `radiance-coproc-mcp` with zero path flags! Browse **[`docs/KNOWLEDGE_BASE_CATALOG.md`](docs/KNOWLEDGE_BASE_CATALOG.md)** to check all included libraries, pinned versions, and document counts — missing an API or newer version? Open a [GitHub Issue](https://github.com/rkcth/radiance-omni/issues) to request additions (refreshed monthly).

---

## Models & Control Vectors (`rkcth` Collection)

Browse the full **Radiance Omni** model & control-vector collection on Hugging Face: **[https://huggingface.co/rkcth](https://huggingface.co/rkcth)**

| Category | Model / Bundle | Hugging Face Repository |
|---|---|---|
| **Control Vectors** | Qwen3.8-Flash-Next & Qwen3.8-27B CAST v3+ (also bundled in [`control-vectors/`](control-vectors/)) | [`rkcth/Radiance-Control-Vectors`](https://huggingface.co/rkcth/Radiance-Control-Vectors) |
| **Multimodal MoE (Qwen4)** | Qwen4-35B-A3B (QSA sparse attention, PLE n-gram table, vision, MTP) — `IQ8R` / `IQ4R-v4` / `IQ3R-v4` | [`IQ8R`](https://huggingface.co/rkcth/Qwen4-35B-A3B-Radiance-IQ8R) · [`IQ4R-v4`](https://huggingface.co/rkcth/Qwen4-35B-A3B-Radiance-IQ4R-v4) · [`IQ3R-v4`](https://huggingface.co/rkcth/Qwen4-35B-A3B-Radiance-IQ3R-v4) |
| **Text / MoE LLM** | Swift-1.5 Qwen3.8-Flash-Next (AutoRound) | [`rkcth/Swift-1.5-Qwen3.8-Flash-Next-AutoRound-Radiance`](https://huggingface.co/rkcth/Swift-1.5-Qwen3.8-Flash-Next-AutoRound-Radiance) |
| **Multimodal MoE** | Huihui Gemma-4 26B-A4B-it Abliterated (INT8) | [`rkcth/Huihui-Gemma-4-26B-A4B-it-Abliterated-Radiance-INT8`](https://huggingface.co/rkcth/Huihui-Gemma-4-26B-A4B-it-Abliterated-Radiance-INT8) |
| **Multimodal Dense** | Huihui Gemma-4 31B-it Abliterated (W4A8) | [`rkcth/Huihui-Gemma-4-31B-it-Abliterated-Radiance-W4A8`](https://huggingface.co/rkcth/Huihui-Gemma-4-31B-it-Abliterated-Radiance-W4A8) |
| **Video (FL2VA)** | MiniMax-H3 FL2VA (W4A8) | [`rkcth/MiniMax-H3-FL2VA-Radiance-W4A8`](https://huggingface.co/rkcth/MiniMax-H3-FL2VA-Radiance-W4A8) |
| **Video (Ref2VA)** | MiniMax-H3 Ref2VA (W4A8) | [`rkcth/MiniMax-H3-Ref2VA-Radiance-W4A8`](https://huggingface.co/rkcth/MiniMax-H3-Ref2VA-Radiance-W4A8) |
| **Video (TI2V)** | Wan 2.2 TI2V-5B (BF16) | [`rkcth/Wan-2.2-TI2V-5B-Radiance-BF16`](https://huggingface.co/rkcth/Wan-2.2-TI2V-5B-Radiance-BF16) |
| **Image Edit** | Krea 2 Raw Edit (IQ8R) | [`rkcth/Krea-2-Raw-Radiance-Edit-IQ8R`](https://huggingface.co/rkcth/Krea-2-Raw-Radiance-Edit-IQ8R) |
| **Image Generation** | Qwen-Image 2.1 Uncensored (IQ8R) | [`rkcth/Radiance-IQ8R-from-Qwen-Image-2.1-Uncensored`](https://huggingface.co/rkcth/Radiance-IQ8R-from-Qwen-Image-2.1-Uncensored) |

Full architecture support details (Qwen4-35B-A3B, Qwen3.5/3.6/3.8, Gemma 3 & 4, Ricursive Ripple-65B, GLM-5.3, DeepSeek-V4.1, ERNIE-5.5, Nemotron, Inkling 2, Muse Glimmer, MiniCPM5, Spark X2.6, LFM2/3, embeddings, rerankers, ASR, TTS, image, video, and 3D) live in [`docs/ARCHITECTURES.md`](docs/ARCHITECTURES.md).

---

## Hardware Requirements (All Valid VRAM + System RAM Configurations)

Every tier below leaves explicit headroom for KV cache, scratch arenas, and multi-turn context (`--kv-cache-dtype i8` or `bf16`). See [`data/recipes/VRAM_TIERS.md`](data/recipes/VRAM_TIERS.md) for full recipe details.

| Model / Quant | Recipe / Package | Est. Weights | All Valid `(VRAM + System RAM)` Configurations |
|---|---|---:|---|
| **Qwen4-35B-A3B** (`IQ8R` / `IQ4R-v4` / `IQ3R-v4`) | [`qwen4-35b-a3b-i8.recipe`](data/recipes/qwen4-35b-a3b-i8.recipe) · [`iq4r-v4`](data/recipes/qwen4-35b-a3b-iq4r-v4.recipe) · [`iq3r-v4`](data/recipes/qwen4-35b-a3b-iq3r-v4.recipe) | ~17.5–37 GiB (+19.1 GiB PLE) | • **24–32 GB VRAM + 48 GB System RAM** (`IQ3R-v4` / `IQ4R-v4`, TP=1, host-RAM PLE)<br>• **2× 32 GB VRAM (64 GB) + 48 GB System RAM** (`IQ8R`, TP=2 — verified `232.7 tok/s` prose / `306.9 tok/s` JSON / `781.6 tok/s` c=8 on `2× R9700`)<br>• **96 GB VRAM (RTX PRO 6000) + 48 GB System RAM** (full VRAM, TP=1)<br>• **64 GB+ Unified Memory** (Strix Halo) |
| **Qwen3.8-27B** (`IQ3R-S-V4`) | [`q38-27b-iq3r-s-v4.recipe`](data/recipes/q38-27b-iq3r-s-v4.recipe) | ~11.5 GiB | • **16 GB VRAM + 24 GB System RAM** (full VRAM, TP=1 — RTX 5070 Ti / RX 9070 XT)<br>• **24 GB+ Unified Memory** |
| **Qwen3.8-27B** (`IQ4R-V4`) | [`q38-27b-iq4r-v4.recipe`](data/recipes/q38-27b-iq4r-v4.recipe) | ~14.5 GiB | • **24 GB VRAM + 32 GB System RAM** (full VRAM, TP=1)<br>• **32 GB VRAM + 32 GB System RAM** (full VRAM, extended KV)<br>• **32 GB+ Unified Memory** |
| **Qwen3.8-27B** (`IQ6R-V4`) | [`q38-27b-iq6r-v4.recipe`](data/recipes/q38-27b-iq6r-v4.recipe) | ~21.0 GiB | • **32 GB VRAM + 32 GB System RAM** (full VRAM, TP=1 — R9700 / RTX 5090)<br>• **32 GB+ Unified Memory** |
| **Qwen3.8-Flash-Next MoE** (`AutoRound` / `IQ4R`) | [`rkcth/Swift-1.5-Qwen3.8-Flash-Next-AutoRound-Radiance`](https://huggingface.co/rkcth/Swift-1.5-Qwen3.8-Flash-Next-AutoRound-Radiance) | ~42–48 GiB | • **16 GB VRAM + 64 GB System RAM** (`expert_tiered` host-RAM paging, TP=1)<br>• **24 GB VRAM + 64 GB System RAM** (`expert_tiered` hot cache, TP=1)<br>• **32 GB VRAM + 48 GB System RAM** (`expert_tiered`, TP=1)<br>• **64 GB VRAM (2× 32 GB) + 32 GB System RAM** (full VRAM, TP=2)<br>• **96 GB VRAM (RTX PRO 6000) + 32 GB System RAM** (full VRAM, TP=1)<br>• **64 GB+ Unified Memory** (Strix Halo) |
| **Gemma-4 26B-A4B MoE** (`INT8`) | [`rkcth/Huihui-Gemma-4-26B-A4B-it-Abliterated-Radiance-INT8`](https://huggingface.co/rkcth/Huihui-Gemma-4-26B-A4B-it-Abliterated-Radiance-INT8) | ~26.0 GiB | • **16 GB VRAM + 48 GB System RAM** (`expert_tiered`, TP=1)<br>• **32 GB VRAM + 32 GB System RAM** (full VRAM, TP=1)<br>• **48 GB+ Unified Memory** |
| **Gemma-4 31B Dense** (`W4A8`) | [`rkcth/Huihui-Gemma-4-31B-it-Abliterated-Radiance-W4A8`](https://huggingface.co/rkcth/Huihui-Gemma-4-31B-it-Abliterated-Radiance-W4A8) | ~20.0 GiB | • **24 GB VRAM + 32 GB System RAM** (full VRAM, TP=1, `i8` KV)<br>• **32 GB VRAM + 32 GB System RAM** (full VRAM, TP=1, long KV)<br>• **32 GB+ Unified Memory** |
| **Ripple-65B** (`24 GB IQ2R`) | [`ripple-65b-24gb-iq2r.recipe`](data/recipes/ripple-65b-24gb-iq2r.recipe) | ~18.5 GiB | • **24 GB VRAM + 32 GB System RAM** (full VRAM, TP=1, `i8` KV)<br>• **2× 16 GB VRAM (32 GB) + 32 GB System RAM** (TP=2)<br>• **32 GB+ Unified Memory** *(16 GB single-card omitted for 65B dense)* |
| **Ripple-65B** (`32 GB IQ3R`) | [`ripple-65b-32gb-iq3r.recipe`](data/recipes/ripple-65b-32gb-iq3r.recipe) | ~25.4 GiB | • **32 GB VRAM + 48 GB System RAM** (full VRAM, TP=1 — R9700 / RTX 5090)<br>• **2× 16 GB VRAM (32 GB) + 48 GB System RAM** (TP=2)<br>• **48 GB+ Unified Memory** |
| **Ripple-65B + DFlash2** (`48 GB IQ4R-DF2`) | [`ripple-65b-48gb-iq4r-df2.recipe`](data/recipes/ripple-65b-48gb-iq4r-df2.recipe) | ~33.1 GiB | • **48 GB VRAM + 64 GB System RAM** (full VRAM, TP=1)<br>• **2× 24 GB VRAM (48 GB) + 64 GB System RAM** (TP=2)<br>• **2× 32 GB VRAM (64 GB) + 64 GB System RAM** (TP=2, `761K` `i8` KV)<br>• **64 GB+ Unified Memory** |
| **Ripple-65B + DFlash2** (`64 GB IQ6R-DF2`) | [`ripple-65b-64gb-iq6r-df2.recipe`](data/recipes/ripple-65b-64gb-iq6r-df2.recipe) | ~49.5 GiB | • **2× 32 GB VRAM (64 GB) + 64 GB System RAM** (full VRAM, TP=2)<br>• **96 GB VRAM (RTX PRO 6000) + 64 GB System RAM** (full VRAM, TP=1)<br>• **96 GB+ Unified Memory** (Strix Halo 128 GB) |
| **Video / Image** (MiniMax-H3, Wan 2.2, Krea 2, Qwen-Image 2.1) | `rkcth/*` containers above | ~10–26 GiB | • **16 GB VRAM + 32 GB System RAM** (Wan 2.2 5B BF16, Krea 2 / Qwen-Image 2.1 IQ8R)<br>• **24–32 GB VRAM + 48 GB System RAM** (MiniMax-H3 FL2VA / Ref2VA W4A8)<br>• **32–48 GB+ Unified Memory** |

---

## Build from Source

Requires Linux, git, CMake 3.21+, Ninja, and C++20 (`clang` / `clang++`).

### AMD ROCm (RDNA4 / RDNA3 / Strix Halo) or CPU-Only

```sh
./build.sh                                                 # build for attached AMD GPUs + fast tests
./build.sh --no-hip                                        # host CPU backend only (libavx / libref)
cmake -S . -B build -G Ninja -DRAD_GPU_TARGETS='gfx1201'   # cross-compile for specific AMD targets
```

### NVIDIA Blackwell (`sm_120`: RTX PRO 6000 & RTX 5070 Ti)

Requires CUDA Toolkit 12.8+ (`nvcc` + `libcublasLt`) and Clang for host C++20:

```sh
cmake -S . -B build-cuda -G Ninja \
  -DCMAKE_C_COMPILER=clang \
  -DCMAKE_CXX_COMPILER=clang++ \
  -DCMAKE_CUDA_HOST_COMPILER=g++ \
  -DCMAKE_BUILD_TYPE=Release \
  -DRADIANCE_CUDA=ON \
  -DRAD_WITH_HIP=OFF \
  -DCMAKE_CUDA_ARCHITECTURES="120;120-virtual"

cmake --build build-cuda --target radiance libbw libref libavx bw_selftest -j"$(nproc)"

# Run live Blackwell parity selftest (all 29 Phase-1 ops vs libref):
build-cuda/bin/bw_selftest --require-gpu \
  build-cuda/radiance_home/kernels/libbw.so \
  build-cuda/radiance_home/kernels/libref.so
```

Or build the Blackwell container directly using [`deploy/blackwell/Dockerfile.blackwell`](deploy/blackwell/Dockerfile.blackwell):

```sh
docker build -f deploy/blackwell/Dockerfile.blackwell -t radiance-omni-blackwell:sm120 .
docker run --rm --gpus all --security-opt seccomp=unconfined --ulimit core=0:0 -e HSA_ENABLE_COREDUMP=0 radiance-omni-blackwell:sm120
```

---

## Quick Start (Zero-YAML `.omni` Launch or `radiance.yaml`)

Starting in **`v3.1.0`**, self-contained `.omni` bundles launch directly in one command with automatic VRAM-aware defaults (context length, concurrency, host-RAM expert tiering, and vision placement) — no `radiance.yaml` needed:

```sh
export RADIANCE_HOME=$PWD/build/radiance_home
build/bin/radiance /models/muse-glimmer-1.5-30b-ktq-m500-tp1-v1.omni --port 8000
# Optional overrides: --tp N  --max-model-len N  --max-num-seqs N  --gpu-memory-mib N  --check
```

For multi-model fleets, `.rad` files, or custom tuning, create a `radiance.yaml` (see [`docs/GUIDE.md`](docs/GUIDE.md) and [`docs/MULTIMODEL.md`](docs/MULTIMODEL.md) for all keys):

```yaml
server:
  port: 8000

models:
  qwen38-flash-next:
    model: rkcth/Swift-1.5-Qwen3.8-Flash-Next-AutoRound-Radiance
    tp: 2
    control-vector: control-vectors/qwen3.8-flash-next/qwen3.8-next-flash-fp8-iq4r-moe.control-vector.gguf
    ttc-default-mode: auto
    max-ttc-seqs: 16
```

```sh
export RADIANCE_HOME=$PWD/build/radiance_home
build/bin/radiance --config radiance.yaml --check
build/bin/radiance --config radiance.yaml
```

Send a chat completion request or open the web dashboard at `http://localhost:8000/`:

```sh
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen38-flash-next","messages":[{"role":"user","content":"Hello!"}],"max_tokens":64}'
```

---

## Convert a Checkpoint

`rad-convert` packs a Hugging Face or GGUF checkpoint into a self-contained `.rad` container using recipes from `data/recipes/`:

```sh
# Pack as-is (BF16)
build/bin/rad-convert /path/to/checkpoint -o model-bf16.rad --max-ctx 4096

# Convert Ripple-65B + DFlash2 drafter with IQR-V4 recipe
build/bin/rad-convert /path/to/Ripple-65B-Preview \
  --draft-model /path/to/Ripple-65B-Preview-DFlash2 \
  --recipe data/recipes/ripple-65b-iq4r-df2.recipe \
  -o ripple-65b-iq4r-df2.rad
# Pack a .rad + .hats profile into one versioned .omni v1.0 container (zero-copy WEIGHTS at @4096)
build/bin/omni-pack --weights model-bf16.rad --hats default=model-v1.hats --version 1 -o model-v1.omni

# Inspect any .rad, .omni, or .hats container (shows artifact_version & hardware.profiles[])
build/bin/rad-info model-v1.omni

# O(MB) append-only .hats v1 -> v2 swap without rewriting weight bytes
build/bin/omni-cvec add model-v1.omni model-v2.hats --name default --default -o model-v2.omni
```

See [`docs/TOOLS.md`](docs/TOOLS.md) for all `rad-convert`, `rad-sidecar`, `rad-info`, `omni-pack`, `omni-cvec`, `rad-kbench`, and `rad-tune` options.

---

## Test

```sh
ctest --preset fast   # inner loop (<15 s); build.sh runs this
ctest --preset host   # all CPU/host tests
ctest --preset gpu    # GPU tests (require exclusive access to cards)
ctest --preset full   # host + gpu + out-of-tree plugin rebuild (oot)
```

---

## Documentation

| Document | Contents |
|---|---|
| [`control-vectors/README.md`](control-vectors/README.md) | Bundled CAST v3+ control vectors, quickstart, and `fleet.yaml` examples |
| [`docs/GUIDE.md`](docs/GUIDE.md) | Configuration keys, memory/TP/context/speculation/TTC tuning, HTTP & WS API reference |
| [`docs/OMNI_DEFAULTS.md`](docs/OMNI_DEFAULTS.md) | Radiance Omni lossless Smart Auto-Defaults, opt-out switches, and `/server_info` schema *(OMNI-ONLY)* |
| [`docs/KNOWLEDGE_BASE_CATALOG.md`](docs/KNOWLEDGE_BASE_CATALOG.md) | Complete catalog of all 87 bundled offline knowledge packs, included libraries/versions, and monthly refresh / issue-request process *(OMNI-ONLY)* |
| [`docs/omni_manifest.json`](docs/omni_manifest.json) | Versioned `.omni` bundle catalog (verified SHA-256s, byte sizes, VRAM tiers, `min_engine_semver`, and `container_abi`) used by `radiance-omni` *(OMNI-ONLY)* |
| [`docs/MULTILINGUAL_GUARD_QWEN4.md`](docs/MULTILINGUAL_GUARD_QWEN4.md) | Qwen4-35B-A3B Multilingual Vocab Guard `v2` architecture, zero-sync GPU kernels, and live A/B benchmarks *(OMNI-ONLY)* |
| [`docs/RELEASE_NOTES_v3.1.1.md`](docs/RELEASE_NOTES_v3.1.1.md) | `v3.1.1` release notes: 2-command Linux CLI, 4 standard `.omni` profiles (`auto`, `auto_uncensored`, `prose_en`, `prose_de`), Muse 1.5 per-route `T=0.6`, ROCm + Blackwell CI fixes, verified real 16 GB Blackwell silicon |
| [`docs/RELEASE_NOTES_v3.1.0.md`](docs/RELEASE_NOTES_v3.1.0.md) | `v3.1.0` release notes: Which `.omni` picker, EXL3/KTQ & NemoChonk on AMD + Blackwell, Muse 1.5 Tier-1, Zero-YAML `.omni` CLI + VRAM-aware auto-defaults, hardened `radiance-omni-proxy` |
| [`docs/RELEASE_NOTES_v3.0.0.md`](docs/RELEASE_NOTES_v3.0.0.md) | `v3.0.0` release notes: QualityBench `N=1,324`, two built-in `.omni` modes (`auto` & `auto_uncensored`), 5-bundle offline KB, RDNA4 fixes, and attribution |
| [`docs/RELEASE_NOTES_v2.9.0.md`](docs/RELEASE_NOTES_v2.9.0.md) | `v2.9.0` release notes with upstream `v2.7.0`/`v2.8.0` attribution, inline Omni fixes, and skipped changes |
| [`docs/MULTIMODEL.md`](docs/MULTIMODEL.md) | Multi-model fleet serving, parking/eviction, pools, hot reload |
| [`docs/INSTALL_AMD_DOCKER.md`](docs/INSTALL_AMD_DOCKER.md) | Step-by-step beginner Docker install guide for AMD GPUs (RX 9000 / RX 7000 / Strix Halo) & CPU on Linux |
| [`docs/INSTALL_NVIDIA_DOCKER.md`](docs/INSTALL_NVIDIA_DOCKER.md) | Step-by-step beginner Docker install guide for NVIDIA Blackwell GPUs (RTX 50-series / RTX PRO 6000) on Linux |
| [`docs/DOCKER.md`](docs/DOCKER.md) | Docker image, compose files, `docker run` flags, custom builds |
| [`docs/PREPARING_YOUR_RIG.md`](docs/PREPARING_YOUR_RIG.md) | Bare-metal setup guide for a multi-GPU AMD Linux host |
| [`docs/TOOLS.md`](docs/TOOLS.md) | CLI tools (`rad-convert`, `rad-info`, `rad-kbench`, `rad-tune`, `rad-sidecar`, `rad-yaml`, etc.) and recipe syntax |
| [`docs/ARCHITECTURES.md`](docs/ARCHITECTURES.md) | Supported model plugins, geometry and per-family notes |
| [`docs/PLUGIN.md`](docs/PLUGIN.md) | Writing kernel, architecture and quantiser `.so` plugins (ABI 49) |
| [`docs/IMPLEMENTATION.md`](docs/IMPLEMENTATION.md) | Contributor guide, layout and build conventions |
| [`docs/OPS.md`](docs/OPS.md) | Machine-checked op schema contract between arch plugins and kernel libraries |
| [`docs/KERNELS.md`](docs/KERNELS.md) | Kernel libraries (`libr4d`, `libhalo`, `libr3d`, `libbw`, `libavx`, `libref`) and `rad-kbench` |
| [`docs/DIAGNOSE.md`](docs/DIAGNOSE.md) | Built-in `diagnose` self-measurement mode |
| [`docs/IQR.md`](docs/IQR.md), [`docs/MOE-W4.md`](docs/MOE-W4.md) | Low-bit quantisation formats (IQR-V1..V4, W4/W5/W6 MoE experts) |
| [`docs/KV-STREAMING.md`](docs/KV-STREAMING.md), [`docs/QSA.md`](docs/QSA.md), [`docs/YARN.md`](docs/YARN.md) | Long-context subsystems (host-streamed KV, QSA, YaRN) |
| [`docs/TP3.md`](docs/TP3.md), [`docs/LORA-ROTATED.md`](docs/LORA-ROTATED.md) | Arbitrary-world-size tensor parallelism (TP3/TP4) and rotated-trunk LoRA |
| [`spec.md`](spec.md) | Engine architecture specification |

---

## Attribution & License

**Radiance Omni** is a community fork of [`StillDeadcode/radiance`](https://codeberg.org/StillDeadcode/radiance). Support upstream Radiance development on [Patreon](https://patreon.com/StillDeadCode).

Licensed under [Apache-2.0](LICENSE), copyright Deadcode and the radiance contributors. Keep [`NOTICE`](NOTICE) with any copy or derivative. Model weights and control vectors retain their respective licenses.
