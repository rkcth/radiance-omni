# Radiance Omni `v3.2.0` Release Notes

![Radiance Omni v3.2.0 BetterBench 26.12.2.2 Speed Shootout](assets/v320_betterbench_speed_shootout.jpg)

- **Target Repository:** [`github.com/rkcth/radiance-omni`](https://github.com/rkcth/radiance-omni)
- **Release Type:** SemVer Minor Release (`v3.1.1` → **`v3.2.0`**)
- **Unified Integration PR:** [`#130`](https://github.com/rkcth/radiance-omni/pull/130) (integrates `#119`–`#129` + RC1/RC2 silicon fixes)
- **Container Images (GHCR):**
  - **AMD ROCm (RDNA4 / RDNA3 / Strix Halo) & CPU:** `ghcr.io/rkcth/radiance-omni:v3.2.0` (and `:latest`)
  - **NVIDIA Unified Ada (`sm_89`, RTX 40-series / L40S) + Blackwell (`sm_120`, RTX 50-series / RTX PRO 6000):** `ghcr.io/rkcth/radiance-omni:cuda-v3.2.0` and `ghcr.io/rkcth/radiance-omni:blackwell-v3.2.0` (single unified `89-real;120-real;120-virtual` CUDA 12.8 build, `:blackwell-latest` / `:cuda-latest`)
- **Zero-Docker Native Linux Packages (GitHub Release Assets):**
  - Relocatable `.tar.zst` bundles + `.deb` packages for **NVIDIA CUDA 12 (`sm_89` + `sm_120`)** and **AMD ROCm**, installable with zero `sudo` via `install.sh --native --version v3.2.0`
- **Plugin ABI:** `RAD_ABI_VERSION == 52u` (append-only `RAD_I6_4R = 40` guarded by `#ifdef RAD_OMNI_ONLY`, 100% clean stock `-DRAD_OMNI_ONLY=OFF` build)

---

## Executive Highlights

1. **Asymmetric Hadamard-Rotated `i6-4r` KV Cache (`6-bit K / 4-bit V`, AMD RDNA4 + NVIDIA `sm_89`/`sm_120`) *(OMNI-ONLY)*:** Full store, fused RoPE/norm/gate, paged decode, WMMA prefill, split-KV, ahead, and tree-verify parity across `libr4d` (`1,623/1,623` live GPU `r4d_selftest` PASS) and `libbw` (`599/599` live GPU `bw_selftest` PASS on both RTX PRO 6000 `sm_120` and L40S `sm_89`). Cuts KV VRAM by **`-37%` vs `i8`** / **`-64%`–`-68%` vs `bf16`** while improving decode throughput by up to **`+29.6%`**.
2. **Unified NVIDIA Ada (`sm_89`) + Blackwell (`sm_120`) CUDA Engine & Live Host-RAM Sparse-KV Streaming *(OMNI-ONLY)*:** Single `89-real;120-real;120-virtual` binary verified on real **NVIDIA RTX PRO 6000 (`sm_120`)** and **NVIDIA L40S (`sm_89`)** silicon (`599/599` `bw_selftest` PASS, `0` illegal instructions, `0` PTX JIT errors, full live host-RAM sparse-KV streaming `kv_store_streamed` + `kv_resolve`, Blackwell `M129` MoE fix, and 16 GB `rad_dev_resident_scratch_bytes()` OOM fix).
3. **16 GB Flagship Breakthrough — Hessian-Calibrated `Muse-Glimmer-1.5-30B` SuperQuant (`17.24 GiB`) *(OMNI-ONLY)*:** Locally quantized with full 52-layer `RADGRAM2` Hessians (`395,533` disjoint tokens, `209` sites, `0` misses), fitting natively in **`13.06 GiB`** static VRAM with **`219,184` tokens (`13.0×` vs Stock!)** of `i6-4r` context on a 16 GB card, **`174.20 tok/s`** `c=1` decode (`+29.55%` vs Stock), and **`292/320 (91.25%)`** Disjoint-Dev accuracy — beating uncalibrated `IQ4R-S-V4` by **`+4.38 pp` (`p = 0.0066`)** and matching/outscoring the 32 GB `m500` (`288/320 = 90.00%`).
4. **Native C++ In-Runtime `omni_5` Tool Loop & Sandboxed Lua Pool (`--omni-tools auto` Default) *(OMNI-ONLY)*:** Eliminates the Python proxy sidecar completely (`0` Python proxy processes, single server port, `38,416`-doc offline KB + `omni_math` + `omni_sym` + 4-worker sandboxed `omni_lua` with strict 3-FD hygiene). Certified on `Qwen4-35B-A3B` `N = 1,324` Sealed-Vault QualityBench with **`0 / 1,324` client truncations** (down from `76` Stock / `27` `v3.1.0`), **`0 / 1,324` `vis=0` empty answers**, and **`1,030.2 tok/s`** sustained throughput.
5. **Next-Gen DFlash2 Drafters for `NemoChonk-Nano-95B` (`tlwu` `d=3`) & `Qwen3.8-Flash-Next` (`incoai` `hc_mean`):**
   - **NemoChonk-Nano-95B-A7B:** Replaces serial MTP-3 with `tlwu` causal DFlash2 (`d=3`, `u2` head, GDP 3-copy anchor) — **`-1.01 GiB`** smaller file, **`+29.18%` KV capacity**, and faster across every hardware tier (`+6.99%` `c=1` `TP=2`, `+5.8%` `1× 32 GB`, `+6.9%` `1× 16 GB`).
   - **Qwen3.8-Flash-Next:** Adds opt-in `tap_mode=hc_mean` for `incoai` DFlash2 (`d=7 adaptive`) — **`+18.70%` `c=1`**, **`+54.83%` `c=4`**, **`+41.24%` `c=8`**, and **`+36.95%` `64K` prefill** vs Stock MTP.
6. **`Gemma-4-31B-it` Public `.omni` Debut (Locked 2-Profile Bundle):** First public HuggingFace `.omni` release (`gemma4-31b-it-w4a8-df-v3.omni`) with lossless `bf16` KV and locked **2-profile** HATS (`auto` + `auto_uncensored` only — **`+5.00 pp` SWE-60 to `70.00%`**, `96.67%` Hard-IF, `0` `vis_empty`; `auto_uncensored` `9/10` refusal lift with `0` garble).
7. **Tiny `< 8 MiB` `.omnipatch` Delta Updaters & Zero-Docker Linux `.tar.zst` / `.deb` Packaging *(OMNI-ONLY)*:** Existing `v3.1.x` owners upgrade `13–61 GiB` `.omni` containers in seconds via `radiance-omni update --apply` using verified `3.8 KiB`–`7.37 MiB` binary patches (`5/5` bit-exact roundtrip verified).

---

## 1. BetterBench `26.12.2.2` Head-to-Head Shootout (Stock vs Radiance Omni `v3.2.0`)

Hardware: `2× AMD Radeon AI PRO R9700 (gfx1201, 32 GiB each, ROCm 7.2.4, P2P ON, 192 GiB RAM)`. Identical BetterBench `26.12.2.2` config across all 12 arms (`T=0.7`, `top_p=0.95`, `top_k=20`, `seed=42`, `80` single-stream + `128` concurrency + `25` prefill sweeps; `0` failures). *Note: `--omni-tools off` was passed strictly during BetterBench so prompt token counts remained 100% identical to Stock; every other `v3.2.0` default (`i6-4r`/`i4r`/`i6r`/`fp8` KV, RAM-aware PLE placement, `checkpoint-interval=2048`, DFlash2, HATS `auto`, AQL chaining) ran automatically with zero overrides.*

| Model & Hardware | Arm (KV Dtype) | `c=1` Decode (tok/s) | `c=4` Agg (tok/s) | `c=8` Agg (tok/s) | `pp@8K` (tok/s) | `pp@64K` (tok/s) | KV Cap (tokens) | Boot (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Qwen4-35B-A3B (RCO-4.3)**<br>2× R9700 (`TP=2`) | Stock (`bf16`) | 347.21 | 669.80 | 891.96 | 12,058.8 | 11,782.9 | 1,048,592 | 39.99 |
| | **Omni `v3.2.0` (`i6-4r`)** | **358.30** | **775.37** | **984.36** | **12,240.0** | **12,114.1** | **1,048,744** | **30.17** |
| | *Delta* | **+3.19%** | **+15.76%** | **+10.36%** | **+1.50%** | **+2.81%** | +0.01% | -9.82 s |
| **Muse 1.5 32 GB (keptn m500)**<br>1× R9700 32 GB (`TP=1`) | Stock (`i8`) | 103.25 | 188.68 | 217.03 | 1,643.3 | 1,541.9 | 1,691,088\* | 6.27 |
| | **Omni `v3.2.0` (`i6-4r`)** | **128.87** | **224.75** | **261.74** | **1,672.7** | **1,567.7** | **1,048,736\*** | **5.13** |
| | *Delta* | **+24.81%** | **+19.12%** | **+20.60%** | **+1.79%** | **+1.67%** | *8×131K backed (6.61 GiB free)\** | -1.14 s |
| **NemoChonk-Nano-95B (IQ8R)**<br>2× R9700 (`TP=2`) | Stock (`MTP-3`, `fp8`) | 216.78 | 499.84 | 654.43 | 8,863.7 | 5,767.5 | 747,680 | 10.24 |
| | **Omni `v3.2.0` (`DFlash2 d=3`, `fp8`)** | **231.93** | **520.99** | **674.68** | 8,644.2 | 5,750.5 | **965,872** | 12.28 |
| | *Delta* | **+6.99%** | **+4.23%** | **+3.09%** | -2.48% | -0.29% | **+29.18%** | +2.04 s |
| **Qwen3.8-Flash-Next (IQR-v4)**<br>2× R9700 (`TP=2`, tiered) | Stock (`MTP`, `bf16`) | 219.76 | 302.96 | 330.93 | 7,200.0 | 5,281.3 | 1,044,412 | 86.34 |
| | **Omni `v3.2.0` (`DFlash2 hc_mean d=7`, `i6r`)** | **260.86** | **469.08** | **467.40** | 7,143.3 | **7,232.8** | **1,048,608** | **66.86** |
| | *Delta* | **+18.70%** | **+54.83%** | **+41.24%** | -0.79% | **+36.95%** | +0.40% | -19.48 s |
| **Qwen3.8-27B 16 GB (EXL3 3.50 bpw)**<br>1× R9700 @ `15360 MiB` (`TP=1`) | Stock (`i8`) | 125.16 | 290.87 | 304.23 | 1,825.2 | *SKIP (24.6K cap)* | 24,656 | 4.13 |
| | **Omni `v3.2.0` (`auto i4r` tight-VRAM†)** | **130.10** | **310.16** | **311.71** | 1,802.0 | *SKIP (47.1K cap; 32K=1,664.9)* | **47,064** | 5.12 |
| | *Delta* | **+3.95%** | **+6.63%** | **+2.46%** | -1.27% | **Unlocked `pp@32K`** | **+90.88%** | +0.99 s |
| **Muse 1.5 16 GB SuperQuant** *(16 GB Spotlight)*<br>1× R9700 @ `15360 MiB` (`TP=1`, vision=ram) | Stock (`i8`) | 134.47 | 240.94 | 212.11 | 2,696.7 | *SKIP (16.9K cap)* | 16,880 | 6.32 |
| | **Omni `v3.2.0` (`i6-4r`, `seqs=2`, `mb=256`‡)** | **174.20** | 217.07‡ | **221.85** | 1,728.4‡ | **1,578.3** *(32K=1,666.5)* | **219,184** | **5.16** |
| | *Delta* | **+29.55%** | -9.91%‡ | **+4.59%** | -35.91%‡ | **Unlocked `32K` & `64K`** | **+1,198.5% (13.0×)** | -1.16 s |

- **\*Muse 1.5 32 GB KV Cap:** `v3.2.0`'s 32 GB tier caps `max-model-len=131,072 × 8` (`1,048,736` tokens = 100% worst-case backing in just `4.57 GiB`, leaving `6.61 GiB` VRAM free; with `--max-model-len 1048576`, `i6-4r` fits `~2.68M` tokens, `+59%` over Stock `1.69M`).
- **†Qwen3.8-27B 16 GB Tight-VRAM Auto-Promotion:** Under `<= 18 GiB/card` with `< 6 GiB` post-weight KV headroom, `v3.2.0` automatically promotes `qwen3.8-27b` (`0.000063` KLD `i4r`) to `i4r`, nearly doubling usable context (`24.6K → 47.1K`, `+90.88%`) and unlocking `pp@32K` while accelerating every concurrency level (`c=1..c=8`).
- **‡Muse 1.5 16 GB Auto-HW Protection:** On 16 GB cards, `max-num-seqs=2` + `max-num-batched-tokens=256` + `i6-4r` reclaims `~1.5 GiB` of arena VRAM to unlock **`219,184` tokens (`13.0×`)** and both `32K`/`64K` prefill, delivering `+29.55%` `c=1` and `+25.69%` `c=2` (`229.92` vs `182.93 t/s`) while deliberately bounding single-step prefill batch size to `256` tokens.

### Zero-Flag RC2 Verification (`radiance qwen4-...-v4.omni --tp 2`)
Confirmed live on `2× R9700` with **zero** tuning flags:
- `kv-cache-dtype: "i6-4r"` (`auto-model`, `4.30 GiB/card`, `1,048,744` tokens)
- `omni_tools.mode: "omni_5"` (`auto-model`, `kb_docs: 38,416`, `lua_workers: 4`, **`0` Python proxy processes**)
- `ngram-placement: "auto"` (`auto-hw` -> pinned host RAM when `host_usable >= PLE + 24 GiB`, disk otherwise; `19.07 GiB` loaded in `6.6 s`)
- `checkpoint-interval: 2048` (`prefill chunks of at most 2048`, eliminating RC1's `-20%..-32%` prefill drop while keeping `--msg-boundary-ckpt on` active!)
- `control-vector: "on"` (`auto` default + 4 embedded profiles loaded), `hats-tools-neutral: "off"`

---

## 2. Locked Sealed-Vault QualityBench Certification (`Qwen4-35B-A3B`, `N = 1,324`)

Single one-shot locked release-candidate gate (`0` re-runs, `0` tuning, `--hats-tools-neutral off`, native C++ `omni_5` active on all `1,324` prompts including BFCL `400` caller-tool turns, `T=0.6` auto default, `seed=42`, `max_tokens=16384`):

| Metric | Stock `Qwen4` (`bf16` KV) | OpenCAST `v6.2` | Shipped `v3.1.0` Pre-Fix (`i8`, Py proxy) | Shipped `v3.1.0` Post-Fix (`i8`, Py proxy) | **`v3.2.0` (`i6-4r` KV, Native C++ `omni_5`, `TP=2`)** | Exact McNemar `p` vs `v3.1.0` (`70.46%`) |
|---|---:|---:|---:|---:|---:|---:|
| **Macro-5 Accuracy** | `66.78%` | `68.67%` | **`70.46%`** | `68.89%` | **`68.80%`** (`+2.02 pp` vs Stock) | — |
| **Micro-5 Accuracy (`1,324`)** | `75.23%` (`996`) | `76.28%` (`1,010`) | `76.89%` (`1,018`) | `75.00%` (`993`) | **`75.60%` (`1,001`)** (`+8` vs Post-Fix) | `p = 0.1957` (NS) |
| **AIME 2024+2025 (`60`)** | `83.33%` (`50`) | `83.33%` (`50`) | **`88.33%` (`53`)** | **`88.33%` (`53`)** | **`88.33%` (`53`: `28/30` + `25/30`)** | **`p = 1.0000`** |
| **BFCL (`400`, `omni_*` active)** | `91.25%` (`365`) | `89.75%` (`359`) | `90.75%` (`363`) | `89.25%` (`357`) | **`89.00%` (`356`)** | `p = 0.1435` (NS) |
| **IFEval Strict (`541`)** | `84.47%` (`457`) | `84.84%` (`459`) | `84.10%` (`455`) | `81.70%` (`442`) | **`84.10%` (`455`, Loose `88.17%`)** | **`p = 1.0000`** |
| **BigCodeBench-Hard (`148`)** | `25.68%` (`38`) | `27.70%` (`41`) | `33.11%` (`49`) | `29.73%` (`44`) | **`27.70%` (`41`, `0` RecErr)** | `p = 0.0963` (NS) |
| **LiveCodeBench v6 (`175`)** | `49.14%` (`86`) | `57.71%` (`101`) | `56.00%` (`98`) | `55.43%` (`97`) | **`54.86%` (`96`: `39E / 35M / 22H`)** | `p = 0.8555` (NS) |
| **`16K` Client Truncations** | `76` | `2` | `27` | `5` | **`0`** (`79` internal hits 100% rescued!) | **-100%** |
| **`vis=0` Empty Answers** | `78` | `0` | `1` | `0` | **`0`** | **-100%** |
| **Python Proxy Processes** | `0` | `0` | `2` | `2` | **`0` (Native C++)** | **-2 procs** |
| **Effective Throughput** | `801.8 tok/s` | `625.7 tok/s` | `757.4 tok/s` | `728.7 tok/s` | **`1,030.2 tok/s`** (`68.19%` DF2 acc, `75.36%` KV hit) | **+36.0%** |

---

## 3. Dual-Vendor Live Silicon Certification (AMD RDNA4 + NVIDIA `sm_120` & `sm_89`)

### AMD RDNA4 (`2× Radeon AI PRO R9700`, `gfx1201`, ROCm 7.2.4)
- **`r4d_selftest`:** **`29/29` `cross_check` PASS + `1,623/1,623` rotated KV assertions PASS (`0` FAIL)** across `117/117` active rows (`542/542` `i6-4r` assertions PASS, including `h128/gqa16`, `h256/gqa2`, `h512/gqa8`, `h256/gqa4/6/8/12`, `v_from_k`, ahead, and tree verify).
- **5-Arm True-BF16 KLD & Disjoint-Dev `i6-4r` Certification:**
  - **Qwen4-35B-A3B (`TP=2`):** Mean KLD **`0.000254`**, `PPL× 1.0002`, `3.79 KiB/tok/card` (`-33.0%` vs `i8`, `-64.3%` vs `bf16`), `6/6` `32K/64K/128K` NIAH, Disjoint-Dev `83/120 (69.17%)` vs `i6r` `74/120 (61.67%)` (**Tier 1 promoted**).
  - **Muse 1.5 16 GB SuperQuant & 32 GB `m500` (`TP=1`):** Mean KLD `0.017591` / `0.014273`, `PPL× 0.9982` / `1.0019`, `4.16 KiB/tok` (`-37.0%` vs `i8`), `6/6` NIAH through `128K`, Grand Combined Disjoint-Dev `N=320` exact tie **`290/320 (90.62%)` vs `290/320` (`p = 1.0000`)** (**Tier 1 promoted on `libr4d`**).
  - **Qwen3.8-27B (`16 GB EXL3` & `32 GB IQ8R`):** Mean KLD **`0.000048`** / **`0.000042`**, `PPL× 1.0001`, `+20%` usable context (`58K → 70K` on 16 GB, `169K → 202.7K` on 32 GB), `6/6` NIAH, Disjoint-Dev `104/120` vs `i6r` `103/120` (**Tier 1 promoted across AMD + NVIDIA**).

### NVIDIA Unified `89-real;120-real;120-virtual` Build (Blackwell `sm_120` + Ada `sm_89`)
- **Live Silicon `bw_selftest --require-gpu` (RC2 Final Binary):**
  - **NVIDIA RTX PRO 6000 Blackwell (`cc 12.0`, `97,887 MiB`):** **`599 / 599 PASS, 0 FAIL`** (`20.68 s`)
  - **NVIDIA L40S Ada Lovelace (`cc 8.9`, `46,068 MiB`):** **`599 / 599 PASS, 0 FAIL`** (`5.77 s`, `0` illegal instructions, `0` PTX JIT errors, `0` skipped MXFP4 tests)
- **Live Silicon Model Certification (`sm_120` & `sm_89`):**
  - **Qwen3.8-27B EXL3:** `i6-4r` KLD `0.000061` (`1.0001×` PPL), `+29.1%` `c=1` (`82.25` vs `63.73 t/s` on `sm_120`; `69.34 t/s` on `sm_89`), `6/6` `32K/64K` NIAH (**Tier 1 promoted**).
  - **Qwen4-35B-A3B:** `i6-4r` KLD `0.000280` (`1.0004×` PPL), `6/6` `32K/64K/128K` NIAH, native C++ `omni_5` verified (`omni_math`, `omni_lua`, `omni_kb_search` `3/3` PASS, `0` Python proxy procs, `/proc/<pid>/fd = [0,1,2]` zero leaked FDs) (**Tier 1 promoted**).
  - **Muse 1.5 16 GB SuperQuant:** `i6r` KLD `0.013074` (`1.0004×` PPL), `6/6` `32K/64K/128K` NIAH, `+11.4%` `c=1`, **`+70.0%` `32K` decode** (`24.46` vs `14.39 t/s`), **`+65.3%` `64K` decode** (**`i6r` promoted on `kBackendBw`**; `i6-4r` held on `kBackendBw` pending `h128/gqa16` kernel tuning).
- **All 5 RC1 NVIDIA Bugs Resolved in RC2 (`0f540ebf`):** Fixed `qk_norm_rope_gate_kv_store_streamed_{f16,f32}_i8_hd128` tolerance (`590/592 → 599/599`), fixed CUDA teardown `SIGSEGV` after `--kld-record`/`--kld-ref`, clamped `rad_dev_resident_scratch_bytes()` against effective `--gpu-memory-mib` (`768 MiB` at 16 GB instead of `2.94 GiB` on 188-SM cards), routed Muse `kBackendBw` to `i6r`, and hardened non-FFmpeg `vision-tower-placement: ram` guard.

---

## 4. Per-Contribution Attribution & Inline Omni Hardening

Built with warm gratitude on top of upstream **[StillDeadcode/radiance](https://codeberg.org/StillDeadcode/radiance)** and community contributors:

- **Upstream Foundation (`StillDeadcode` / `radiance` core, ABI 52, architectures, `libr4d`, `libbw`, `rad-convert`):**
  - *Omni `v3.2.0` additions/hardening (`#119`–`#130`):* Append-only ABI-52 `RAD_I6_4R` (`#ifdef RAD_OMNI_ONLY`), unified `sm_89` + `sm_120` CUDA build & live host-RAM sparse-KV streaming (`#123`, `#125`, `#127`, `#129`), Blackwell `M129` MoE & 16 GB scratch-clamp OOM fixes (`#119`, `0f540ebf`), GDP per-group 3-copy anchor (`state_copies=3`) (`#121`), native C++ `omni_5` in-runtime tool loop (`#120`), `.omnipatch` delta updaters & relocatable `.tar.zst`/`.deb` packaging (`#126`), RAM-aware PLE placement & stock `checkpoint-interval=2048` prefill restoration (`c31d559b`, `7176c3e5`).
- **`@keptn42` (`keptn42/radiance-ktq` — KTQ plugins, `museglimmer_ktq`, `nemochonk_ktq`, `m500` 32 GB Muse 1.5 quant):**
  - *Omni `v3.2.0` fixes/hardening (`#124` + `v3.2.0` bundles):* Fixed double-prefix MTP stem bug (`mtp.mtp.blk.*` → `mtp.blk.*`) and shortlisted `draft_vocab.ids` fallback in `nemochonk_ktq` (`#124`), certified `i6-4r` KV on `muse-glimmer-1.5-30b-ktq-m500` (`+24.81%` `c=1`, `+20.60%` `c=8`), and shipped a `3.9 KiB` `.omnipatch` upgrading `v1 → v2` without re-downloading `25.2 GiB`.
- **`@Hero422` (EXL3-V3 `mad` quantization stack & `Qwen3.8-27B` `3.50 bpw` EXL3 foundation):**
  - *Omni `v3.2.0` fixes/hardening:* Certified `i6-4r` (32 GB) and tight-VRAM `i4r` (16 GB) across both AMD `libr4d` and NVIDIA `libbw` (`+90.88%` usable context on 16 GB, `+3.95%`–`+6.63%` BetterBench throughput), shipped `3.8 KiB` (`16 GB`) and `1.15 MiB` (`32 GB`) `.omnipatch` updaters.
- **`@tlwu` (`tlwu/NemoChonk-Nano-95B-A7B-DFlash2` causal DFlash2 drafter):**
  - *Omni `v3.2.0` fixes/hardening (`#121` + `v3.2.0` bundle):* Wired `mistrallarge5` / `nemochonk_ktq` causal DFlash2 support, built `rad-graft-dflash2` (with raw `u2` head copy & zero double-quantization), added GDP 3-copy anchor (`state_copies=3`), fixed `copy_vocab` flags & duplicate quantizer registration, and empirically discovered causal `d=3` (`block=4`) beats both `d=7`/`d=15` and MTP-3 across all 3 hardware tiers (`-1.01 GiB`, `+29.18%` KV cap, `+6.99%` `c=1` `TP=2`, `+6.9%` `1× 16 GB`).
- **`@incoai` (`incoai/Qwen3.8-Flash-Next-DFlash2` drafter, Apache-2.0):**
  - *Omni `v3.2.0` fixes/hardening (`#128` + `v3.2.0` bundle):* Discovered and fixed the `a_x.x` vs `hc_mean` tap mismatch via opt-in `draft.dflash_config.tap_mode=hc_mean` (`pool_rows k=4` on completed wide stream `b_h`), turning `-21%..-41%` regression into **`+18.70%` `c=1` / `+54.83%` `c=4` / `+36.95%` `64K` prefill** while keeping RadixArk `Qwen4-35B-A3B-Dflash2` default `a_x.x` 100% untouched.
- **`@dannybastos` (`dannybastos/Muse-Glimmer-1.5-30B-IQ4R-S-V4-DFlash2-Radiance` architectural blueprint for 16 GB Muse 1.5):**
  - *Omni `v3.2.0` evolution:* Validated the `16 GB` `mad`-TCQ + vision-in-RAM + `i8` `lm_head` blueprint, measured `-3.12 pp` (`p = 0.0414`) quality loss from uncalibrated `CALIB=/empty/dir` U3 MLPs, and built our **100% locally Hessian-calibrated (`RADGRAM2`, `395,533` tokens, `209` sites) 16 GB Muse 1.5 SuperQuant** — recovering **`+4.38 pp` (`p = 0.0066`)** to **`292/320 (91.25%)`** and pairing it with `i6-4r` (`219,184` tokens context on 16 GB).
- **`@nuvoid` (`arch/modernbert` embeddings/sequence classification & `/v1/rerank`):**
  - *Omni `v3.2.0` parity:* Preserved full `modernbert` + `/v1/rerank` support across both AMD ROCm and unified NVIDIA Ada/Blackwell CUDA images and native Linux packages.

---

## 5. Intentionally Skipped, Held, or Rejected Items (Empirical Reasons)

- **Gemma-4-31B-it `i6-4r` / `i6r` / `i4r` Auto-Default — REJECTED (Tier 3):** Live `2× R9700` 5-arm certification showed Gemma-4's V-cache is outlier-heavy (`i6-4r` KLD `0.174729`, `PPL× 1.0802`, `-26.8%` to `-32.0%` decode regression at `32K/64K`, `vis0=1`). Gemma-4 stays strictly on **lossless `bf16` KV** by default (rotated KV remains opt-in only).
- **Gemma-4-31B-it `prose_en` / `prose_de` Embedded Profiles — OMITTED BY POLICY:** Per the `v3.2.0` 2-profile Gemma-4 policy exception, `gemma4-31b-it-w4a8-df-v3.omni` ships with **`auto` + `auto_uncensored` ONLY** (zero prose HATS).
- **Qwen3.8-Flash-Next `i6-4r` Auto-Default on `TP=2` — HELD:** Tied accuracy (`50/60` SWE60) and improved `c=1` `32K/64K` (`+3.1%..+3.8%`), but regressed `c=8` batched SWE60 throughput by `-9.0%` (`509.3` vs `559.7 t/s`). Kept **`i6r`** default on `TP=2`; `i6-4r` remains available via `--kv-cache-dtype i6-4r`.
- **Muse 1.5 `i6-4r` Auto-Default on NVIDIA `kBackendBw` (`sm_120`) — HELD:** Passed accuracy & `6/6` NIAH on `sm_120`, but hit an unoptimized `h128/gqa16` `i6-4r` `3×` `32K` decode slowdown (`8.06` vs `24.46 t/s`). Enabled **`i6r`** on `kBackendBw` (`+70.0%` at `32K` vs `i8`) while keeping **`i6-4r`** default on AMD `libr4d`.
- **Uncalibrated `IQ4R-S-V4` Muse 1.5 16 GB As-Is — REJECTED:** Statistically significant `-3.12 pp` (`p = 0.0414`) accuracy drop vs 32 GB `m500` due to `CALIB=/empty/dir`; superseded by our Hessian-calibrated `RADGRAM2` 16 GB SuperQuant (`+4.38 pp`, `p = 0.0066`).
- **`incoai` DFlash2 with Stock `a_x.x` Tap — REJECTED:** `-21.0%` to `-40.6%` slower than Native MTP before our `tap_mode=hc_mean` fix.
- **`keptn42` `KTQ h406` NemoChonk as Primary `.omni` — DEFERRED:** Exact quality tie on `N=540` (`486/540` vs `485/540`, `p=1.0`) and `-2.15 GiB` smaller, but `-6.0%` to `-22.4%` slower on `2× 32 GB` due to shortlisted MTP head forcing `shared` `i8` LM-head. Kept `IQ8R + tlwu u2 d=3` as the primary `.omni` while fixing `nemochonk_ktq` (`#124`) for users who prefer `KTQ h406`.
- **RC1 `checkpoint-interval: 512` Auto-Default — REVERTED TO STOCK `2048` (`7176c3e5`):** Clamped prefill chunks `4×` smaller (`-20.5%..-31.9%` prefill drop across all 4 large models); `--msg-boundary-ckpt on` already provides exact chat-turn snapshots at zero prefill cost.
- **Defaulting `--hats-tools-neutral on` / Stripping `omni_*` Tools When Caller Tools Are Present — STRICTLY REJECTED:** Violates our anti-benchmaxxing policy; real-world coding/agent harnesses always receive full HATS steering + native `omni_5` tools by default (Guard 2 fence suspension stays active inside `<tool_call>` and code fences).

---

## 6. Verified `v3.2.0` HuggingFace `.omni` & `.omnipatch` Checksums (All 14 Files)

All 14 files uploaded to HuggingFace and byte-for-byte SHA-256 verified (`all_verified_match: true`, `404,790,931,348` bytes total):

### 6.1 Full `.omni` Bundles (9 Files across 6 Tier-1 Models)

| Model | Variant | Filename (`artifact_version`) | Profiles | Exact Size (Bytes / GiB) | Whole-File SHA-256 |
|---|---|---|---|---:|---|
| **Muse-Glimmer-1.5-30B** | `16gb` *(New!)* | [`muse-glimmer-1.5-30b-superquant-16gb-v1.omni`](https://huggingface.co/rkcth/Muse-Glimmer-1.5-30B-Radiance-Omni/resolve/main/muse-glimmer-1.5-30b-superquant-16gb-v1.omni) (`v1`) | `auto`, `auto_uncensored`, `prose_en`, `prose_de` | `18,506,101,568` (`17.24 GiB`) | `a10dc87457effc05a652fad759dd3786fd0141e6cdedf6da67de2ff2a4d9d5ba` |
| **Muse-Glimmer-1.5-30B** | `32gb` | [`muse-glimmer-1.5-30b-ktq-m500-tp1-v2.omni`](https://huggingface.co/rkcth/Muse-Glimmer-1.5-30B-Radiance-Omni/resolve/main/muse-glimmer-1.5-30b-ktq-m500-tp1-v2.omni) (`v3`) | `auto`, `auto_uncensored`, `prose_en`, `prose_de` | `27,054,056,256` (`25.20 GiB`) | `671e7cc49cf30f578b9a12c779ab66ef27876903d6ab420b8419b19719bae325` |
| **Gemma-4-31B-it** | `w4a8` *(New!)* | [`gemma4-31b-it-w4a8-df-v3.omni`](https://huggingface.co/rkcth/Gemma-4-31B-it-Radiance-Omni/resolve/main/gemma4-31b-it-w4a8-df-v3.omni) (`v3`) | **`auto`, `auto_uncensored` (2-profile policy)** | `23,511,585,344` (`21.90 GiB`) | `c719e12cc02e8fa422486b85664bd532640869345e1d2bbd196ef9940c094b66` |
| **NemoChonk-Nano-95B-A7B** | `iq8r` | [`nemochonk-nano-95b-a7b-iq8r-df2-v2.omni`](https://huggingface.co/rkcth/NemoChonk-Nano-95B-A7B-Radiance-Omni/resolve/main/nemochonk-nano-95b-a7b-iq8r-df2-v2.omni) (`v2`) | `auto`, `auto_uncensored`, `prose_en`, `prose_de` | `58,147,722,048` (`54.15 GiB`) | `1d1930fa5e44e1202587da8638f1f7538aeb4658c3b641f67261eeb49d23c0ea` |
| **Qwen3.8-27B** | `16gb` | [`qwen3.8-27b-exl3-3.50bpw-16gb-v2.omni`](https://huggingface.co/rkcth/Qwen3.8-27B-Radiance-Omni/resolve/main/qwen3.8-27b-exl3-3.50bpw-16gb-v2.omni) (`v3`) | `auto`, `auto_uncensored`, `prose_en`, `prose_de` | `14,357,881,664` (`13.37 GiB`) | `e8f9c2cfbe490d0a79d10571394352faf619d4701a4a853c1b4f6c11d38f4e42` |
| **Qwen3.8-27B** | `32gb` | [`qwen3.8-27b-iq8r-dflash-v3.omni`](https://huggingface.co/rkcth/Qwen3.8-27B-Radiance-Omni/resolve/main/qwen3.8-27b-iq8r-dflash-v3.omni) (`v7`) | `auto`, `auto_uncensored`, `prose_en`, `prose_de` | `30,885,827,392` (`28.76 GiB`) | `7bc0fa5f2aba0014f90df30f3f0acf547d9ceaf28cfd6d4c531aa9f48fff9210` |
| **Qwen4-35B-A3B** | `bf16ple` | [`qwen4-35b-a3b-superquant-rco43-bf16ple-df2-v4.omni`](https://huggingface.co/rkcth/Qwen4-35B-A3B-Radiance-Omni/resolve/main/qwen4-35b-a3b-superquant-rco43-bf16ple-df2-v4.omni) (`v11`) | `auto`, `auto_uncensored`, `prose_en`, `prose_de` | `65,190,347,584` (`60.71 GiB`) | `a58e5fa4b67ed7830922868cb06bb5cc633925f246a918caf1f4b2a453c50330` |
| **Qwen4-35B-A3B** | `fp8ple` | [`qwen4-35b-a3b-superquant-rco43-df2-v4.omni`](https://huggingface.co/rkcth/Qwen4-35B-A3B-Radiance-Omni/resolve/main/qwen4-35b-a3b-superquant-rco43-df2-v4.omni) (`v8`) | `auto`, `auto_uncensored`, `prose_en`, `prose_de` | `44,709,892,928` (`41.64 GiB`) | `730cea995556350606b923c8f50fbb7e0352c86f184b0230a55061ebf050f3b7` |
| **Qwen3.8-Flash-Next** | `iqr-v4` | [`qwen3.8-next-flash-iqr-v4-df2-v3.omni`](https://huggingface.co/rkcth/Qwen3.8-Flash-Next-Radiance-Omni/resolve/main/qwen3.8-next-flash-iqr-v4-df2-v3.omni) (`v3`) | `auto`, `auto_uncensored`, `prose_en`, `prose_de` | `122,410,849,088` (`114.00 GiB`) | `3e6e1670bb64371692a5774799f4aecb26ec4505b450788c90847a18da198259` |

### 6.2 `.omnipatch` Binary Delta Updaters (5 Files — Upgrade Existing `.omni` Without Re-Downloading Weights!)

| Model / Variant | Patch Filename (`from_v → to_v`) | Exact Size | Patch SHA-256 |
|---|---|---:|---|
| **Muse 1.5 `32gb`** | [`muse-glimmer-1.5-30b-ktq-m500-tp1-v1_to_v2.omnipatch`](https://huggingface.co/rkcth/Muse-Glimmer-1.5-30B-Radiance-Omni/resolve/main/patches/muse-glimmer-1.5-30b-ktq-m500-tp1-v1_to_v2.omnipatch) (`v2 → v3`) | `3,968 B` (`3.9 KiB`) | `db006c5a6c759947709995b56138d50e9f8c96dc83005999eb1b496499a013b8` |
| **Qwen3.8-27B `16gb`** | [`qwen3.8-27b-exl3-3.50bpw-16gb-v1_to_v2.omnipatch`](https://huggingface.co/rkcth/Qwen3.8-27B-Radiance-Omni/resolve/main/patches/qwen3.8-27b-exl3-3.50bpw-16gb-v1_to_v2.omnipatch) (`v2 → v3`) | `3,918 B` (`3.8 KiB`) | `cbadbb38118fca4562b97d8251755283a5b7d633a1c951079838f5f413271bd6` |
| **Qwen3.8-27B `32gb`** | [`qwen3.8-27b-iq8r-dflash-v2_to_v3.omnipatch`](https://huggingface.co/rkcth/Qwen3.8-27B-Radiance-Omni/resolve/main/patches/qwen3.8-27b-iq8r-dflash-v2_to_v3.omnipatch) (`v6 → v7`) | `1,201,342 B` (`1.15 MiB`) | `7984e7ca1968ad9fdad5a9ae012dcad49cbea3db5657355b2293befaaa6eb029` |
| **Qwen4 `fp8ple`** | [`qwen4-35b-a3b-superquant-rco43-df2-v3_to_v4.omnipatch`](https://huggingface.co/rkcth/Qwen4-35B-A3B-Radiance-Omni/resolve/main/patches/qwen4-35b-a3b-superquant-rco43-df2-v3_to_v4.omnipatch) (`v7 → v8`) | `7,729,123 B` (`7.37 MiB`) | `dd9bc0f12ebe848349ed4f07b732d20c54bc73de135fa1fa7ac377eb86bbec1d` |
| **Qwen4 `bf16ple`** | [`qwen4-35b-a3b-superquant-rco43-bf16ple-df2-v3_to_v4.omnipatch`](https://huggingface.co/rkcth/Qwen4-35B-A3B-Radiance-Omni/resolve/main/patches/qwen4-35b-a3b-superquant-rco43-bf16ple-df2-v3_to_v4.omnipatch) (`v10 → v11`) | `7,729,125 B` (`7.37 MiB`) | `3718398c06d24ec0459859fdc1d576f491cc55dd1e3f1fb59d5e80d77932e763` |

---

## 7. Quick Upgrade & Install

```bash
# Option 1: Zero-Docker Native Linux Bundle (.tar.zst, zero sudo, atomic rollback)
curl -fsSL https://raw.githubusercontent.com/rkcth/radiance-omni/main/install.sh | sh -s -- --native --version v3.2.0

# Option 2: Docker CLI Mode (AMD ROCm :v3.2.0 or NVIDIA RTX 40/50-series :cuda-v3.2.0)
curl -fsSL https://raw.githubusercontent.com/rkcth/radiance-omni/main/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

# Upgrade existing v3.1.x .omni files in-place via < 8 MiB .omnipatch deltas:
radiance-omni update --apply

# Or launch any Tier-1 model directly (auto-picks 16gb vs 32gb variant):
radiance-omni run muse            # 16 GB SuperQuant OR 32 GB m500!
radiance-omni run gemma4          # Brand-new Gemma-4-31B-it 2-profile bundle!
radiance-omni run qwen4           # Native C++ omni_5 tools + i6-4r KV active by default!
```
