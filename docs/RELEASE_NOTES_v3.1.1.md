# `radiance-omni` `v3.1.1` Release Notes

- **Target Repository:** [`github.com/rkcth/radiance-omni`](https://github.com/rkcth/radiance-omni)
- **Release Type:** SemVer Patch Release (`v3.1.0` → **`v3.1.1`**)
- **Container Images (GHCR):**
  - **AMD ROCm (RDNA4 / RDNA3 / Strix Halo) & CPU:** `ghcr.io/rkcth/radiance-omni:v3.1.1` (and `:latest`)
  - **NVIDIA Blackwell (`sm_120`):** `ghcr.io/rkcth/radiance-omni:blackwell-v3.1.1` (and `:blackwell-latest`)
- **Plugin ABI:** `RAD_ABI_VERSION == 52u` (100% compatible with `v3.1.0`)

---

## Highlights

### 1. Zero-Friction 2-Command Linux Installer & `radiance-omni` CLI (`#115`, `#117`)
Install once (`curl -fsSL https://raw.githubusercontent.com/rkcth/radiance-omni/main/install.sh | sh`, pure Python 3 stdlib, zero `sudo`, zero `pip` deps) and run any curated `.omni` bundle without memorizing Docker flags:
- **`radiance-omni doctor`:** Checks distro/OS (including **Linux Mint** `UBUNTU_CODENAME` apt-source handling & `newgrp docker` hint), AMD RDNA4 kernel `>= 6.12`, NVIDIA driver `>= 570` + Blackwell `sm_120`, Docker + `render`/`video` groups, GHCR tag reachability, and free disk space with copy-paste fixes.
- **`radiance-omni list` & `radiance-omni run <model>`:** Auto-selects the right VRAM variant (e.g., 16 GB EXL3 vs 32 GB IQ8R), performs resumable HTTPS downloads with SHA-256 verification, and launches with pinned `:v3.1.1` / `:blackwell-v3.1.1` images.
- **`radiance-omni update --check`:** Zero-telemetry, compatibility-gated check against [`docs/omni_manifest.json`](omni_manifest.json) for both engine upgrades and compatible `.omni` updates.

### 2. Standard 4-Profile `.omni` Bundles (`auto`, `auto_uncensored`, `prose_en`, `prose_de`)
The 3 `v3.1.0`-launched `.omni` bundles on HuggingFace (**Muse-Glimmer-1.5-30B**, **NemoChonk-Nano-95B-A7B**, and **Qwen3.8-27B 16 GB EXL3**) have been cleanly repacked (`artifact_version: 2`, `artifact_semver: "3.1.1"`, weights byte-identical at offset `4096`) to embed all **4 standard named per-request HATS profiles** — selectable per request via `"control_vector": "<name>"` with zero server restarts (`Qwen4-35B-A3B`, `Qwen3.8-27B 32 GB IQ8R`, and `Qwen3.8-Flash-Next` remain unchanged at `auto` + `auto_uncensored`):
1. **`auto` *(default)*:** Verified benchmark-safe HATS/CAST + `think_exit` profile (zero IFEval/coding regressions, `tools_neutral: off` by default so real-world coding harnesses keep full HATS steering alongside caller tools).
2. **`auto_uncensored`:** Surgical Rank-1 refusal projection.
3. **`prose_en`:** Dedicated English anti-slop / natural literary prose control vector (kept cleanly separate from `auto`).
4. **`prose_de`:** Dedicated German natural literary prose control vector for idiomatic literary German writing.

| Model | `.omni` File (`v3.1.1`) | Exact Size | SHA-256 |
|---|---|---:|---|
| **Muse-Glimmer-1.5-30B** | [`muse-glimmer-1.5-30b-ktq-m500-tp1-v1.omni`](https://huggingface.co/rkcth/Muse-Glimmer-1.5-30B-Radiance-Omni) | `27,054,056,256 B` (`25.20 GiB`) | `fd4ed5363dd0ef1307d08fcd0e4bdb1d3beee1f7370bd291f3c82a44e452f55b` |
| **NemoChonk-Nano-95B-A7B** | [`nemochonk-nano-95b-a7b-iq8r-v1.omni`](https://huggingface.co/rkcth/NemoChonk-Nano-95B-A7B-Radiance-Omni) | `59,233,432,384 B` (`55.17 GiB`) | `8db5de9263d7ed027f619653dae1c5c813e11641e1e9a346480e054a3497add7` |
| **Qwen3.8-27B (16 GB EXL3)** | [`qwen3.8-27b-exl3-3.50bpw-16gb-v1.omni`](https://huggingface.co/rkcth/Qwen3.8-27B-Radiance-Omni) | `14,357,881,664 B` (`13.37 GiB`) | `f75a34ade6d1bacd4d696b2b3269b499c728e668a6a2d7ba3d2a6d8832f3e898` |

> **Upgrading from `v3.1.0`:** Because `v3.1.0` already supports multi-slot `.omni` HATS profiles and per-route sampling (`min_engine_semver: "3.1.0"`), existing `radiance-omni` users can inspect and atomically refresh local bundles via `radiance-omni update --check` and `radiance-omni run <model> --refresh` (re-run `install.sh` first if your local CLI has an offline `v3.1.0` embedded manifest).

### 3. Muse Glimmer 1.5 Per-Route `T = 0.6` on Coding/Math & Tools
- Embedded into `muse-glimmer-1.5-30b-ktq-m500-tp1-v1.omni` (`auto` profile, `route_sampling: true`): automatically latches **`T = 0.60`** on `coding_math_reason` and `agentic_tools` while keeping **`T = 1.00`** on `prose_writing` and `neutral_qa` (explicit API `temperature` always wins).
- **Verified A/B Results (SWE-60 disjoint suite):** **`+2.22 pp`** pass rate, **`-11.9%`** wall time, and **`+10%`** DFlash2 speculative speed.
- **NemoChonk-Nano-95B-A7B** intentionally stays at **`T = 1.0`** in `auto` after empirical A/B verification showed no net win from lowering temperature on NemoChonk.

### 4. ROCm 7.2.4 & NVIDIA Blackwell CI / Test Suite Fixes (`#116`, `#117`)
- Restored `ref_test` (all 395 ops) and `avx_check_general` (ABI 52 `slot_block` contract) in CI (`#116`).
- Fixed ROCm 7.2.4 CFG `chain_scalar_audit` and RDNA3 `libr3d` Qwen4 DFlash2 `declare_matrix_test` (`#117`).

### 5. Verified Real 16 GB NVIDIA Blackwell Desktop Silicon Support
- End-to-end verified on real **16 GB NVIDIA Blackwell (`sm_120`) desktop hardware** (RTX 50-series) with automatic `i8` KV fallback and Zero-YAML `.omni` launch (`ghcr.io/rkcth/radiance-omni:blackwell-v3.1.1`).

---

## Attribution

Built directly on upstream **[StillDeadcode/radiance](https://codeberg.org/StillDeadcode/radiance)** and **[keptn42/radiance-ktq](https://github.com/keptn42/radiance-ktq)** with warm gratitude to **StillDeadcode**, **keptn42**, **Hero422**, and all upstream contributors. See [`NOTICE`](../NOTICE) and [`RELEASE_NOTES_v3.1.0.md`](RELEASE_NOTES_v3.1.0.md) for full upstream per-PR attribution.
