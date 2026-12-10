# Qwen4-35B-A3B Multilingual Vocab Guard `v2` (`OMNI-ONLY — DO NOT UPSTREAM`)

> **PERMANENT POLICY BANNER — `OMNI-ONLY — DO NOT UPSTREAM`**  
> **Commit Trailer:** `Omni-Only: true (do not upstream)`  
> Upstream `StillDeadcode/radiance#938` (`--multilingual-guard`) was declined by upstream as out of scope (2026-12-07). Per Radiance Omni policy, `multilingual_guard v2` is permanently maintained strictly inside **`rkcth/radiance-omni`** and must **never** be submitted in future upstream PRs.

---

## 1. Overview & Motivation

`Qwen4-35B-A3B` occasionally emits stray Hanzi (CJK) or foreign-script tokens inside non-English responses (especially German, French, Spanish, Italian, Portuguese, Dutch, Polish, Korean, Russian, Greek, Arabic, and Thai). Naive logit bans hurt translation, code examples, and UTF-8 discussion, while dense LoRA adapters add VRAM, memory bandwidth, and collateral drift on English/Code/JSON.

**`multilingual_guard v2`** solves this with a **Zero-KL Gated Rank-2 Margin Vocab Guard** that executes **100% asynchronously on the GPU** (`RADIANCE_MLGUARD_GPU=1`, zero host readback sync) using a compact **`360.88 KiB`** binary artifact (`Q4MG0001`, vs `13.85 MiB` dense LoRA; derived from and crediting [`LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA`](https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA), Apache 2.0):

- **`0/272 (0.00%)`** script leaks on unseen European-Latin `stage0_multilingual dev_loo` (`T=0.0` and `T=0.6`) using the Fix-4 real-hidden-state artifact (`qwen4_multilingual_guard_v2b_real.bin`).
- **`1/544 (0.18%)`** pooled leaks across `544` `stage0` episodes (**`-93.8%`** vs guard OFF, **`-83.3%`** vs `v2a.bin`, **`-75.0%`** vs `v1.bin`), lifting pooled task pass rate from `71.0%` to **`74.6%` (`406/544`)**.
- **`25/25 (100.0%)` SHA-256 bit-exact** outputs on English prose, Python/C++ code, JSON/tool calls, and `zh-CN` (`0.000000` max logprob delta vs OFF).
- **`20/20 (100.0%)`** cross-lingual preservation (intentional translation prompts and foreign-script code/UTF-8 examples remain untouched).
- **`-0.03%` to `-0.39%`** `c=4 EN` throughput delta (virtually zero overhead on English; `-2.9%` to `-3.6%` when actively guarding German at `c=4`, `+1.3%` mean wall-clock across 136-episode multilingual sweeps).

---

## 2. Algorithm Architecture

At each decode step (opt-in via `multilingual-guard:` / `--multilingual-guard <path>`; default OFF = `0%` overhead, zero hot-path heap allocations):

1. **Hidden-State Language Projection (`sample_mguard_gate`):**
   - Projects the final pre-`lm_head` hidden state $h \in \mathbb{R}^{D}$ (`D = 2048` for Qwen4-35B-A3B) against `A_proj[K, D]` (`K = 29` language groups, BF16) to produce raw group scores $s \in \mathbb{R}^{K}$.
2. **Per-Sequence EMA + Hysteresis Gate + Post-`</think>` Reset:**
   - Updates a per-sequence exponential moving average (`ema_alpha = 0.35`) with winner-take-all hysteresis (`tau_on = 0.40`, `tau_off = 0.20`, `scale_width = 0.20`, `switch_hysteresis = 0.10`).
   - Computes a strictly non-negative gate $g = \operatorname{clamp}((\text{ema}[k^*] - \tau_{\text{off}}) / \text{scale\_width},\; 0,\; 1)$ — zero negative sign inversion.
   - **Post-`</think>` EMA Reset:** Automatically resets the per-sequence EMA right after `</think>` closes so non-English answers latch cleanly on answer token #1 without carrying over English/mixed reasoning-trace EMA lag.
   - **Auto-Zero Suspension Guards:**
     - **Guard 1 (Grammar / JSON / Tool Schema):** Suspends the guard whenever a GBNF grammar or structured JSON/tool-call constraint is active.
     - **Guard 2 (Code Fences / `<tool_call>`):** Suspends the guard inside fenced code blocks (`` ``` ``) and `<tool_call>...</tool_call>` spans.
3. **Rank-2 True-Native-Script Competitive Margin Tie-Breaker (`sample_mguard_apply`):**
   - Operates over the top-$K$ logit candidates (`top_k = 64`) using `token_class[V]` (`V = 248,320`, `U = 41` script classes) and non-positive `class_lut[U, K]` penalties ($\le 0$).
   - If the top-1 candidate is a foreign-script token for the active group $k^*$, the guard inspects the highest-logit **true-native-script** candidate (excluding neutral punctuation/whitespace classes) and computes the margin gap $\Delta = z_{\text{top1}} - z_{\text{native}}$.
   - Only when a true native-script token is genuinely competitive ($\Delta \le \text{margin\_hi}$, linearly ramped across `[margin_lo=2.5, margin_hi=3.5]`) does it apply $g \cdot w_{\text{margin}} \cdot \text{class\_lut}[\text{cls}, k^*]$.
   - Because intentional translations and foreign-script examples have large margins against native-script alternatives ($\Delta > \text{margin\_hi}$), they pass through untouched (`20/20` Axis 3 preservation).

---

## 3. Binary Format (`Q4MG0001`) & Fix-4 Real-Hidden-State Calibration

### Binary Layout (`369,546` bytes for Qwen4-35B-A3B)
- **Header (64 bytes, little-endian, exact file size verified on load):**
  - `magic[8] = "Q4MG0001"`, `version = 1`, `n_groups = 29`, `d_model = 2048`, `n_vocab = 248320`, `n_classes = 41`, `flags = 0`
  - 6 calibrated thresholds stored as the single source of truth: `tau_on`, `tau_off`, `scale_width`, `margin_lo`, `margin_hi`, `ema_alpha`
- **`A_proj`**: `[K, D]` `bfloat16` (row-major)
- **`token_class`**: `[V]` `uint8` (each entry strictly `< U`)
- **`class_lut`**: `[U, K]` `bfloat16` (row-major, every entry strictly `<= 0.0f`)

### Fix-4 Real-Hidden-State `A_proj[eu_latin]` Refit (`qwen4_multilingual_guard_v2b_real.bin`)
- **Recommended Artifact:** `qwen4_multilingual_guard_v2b_real.bin` (`369,546 B`, SHA-256 `5197f0e6cf10a457e5c01c0345543f07892474aa297ec8df29c807465cdbdd2a`).
- **What Fix 4 Changed:** Strictly refit **only `A_proj[1]` (`eu_latin`)** on `164` disjoint real `Qwen4-35B-A3B` BF16 hidden-state documents (`0` overlap with `dev_loo`, Phase B, or any held-out benchmark). The header, all 28 other group rows, `token_class`, and `class_lut` are **bit-identical** to `v2a.bin`.
- **Why It Worked:** In `v2a.bin`, the synthetic `eu_latin` probe had low activation on German/French (`EMA g=1` firing `59.83%` on `de`, `49.43%` on `fr`), letting ~1.5% of high-confidence CJK calques (`目前`, `某些`, `这些信息`, `近`) slip past `margin_hi=3.5`. Refitting `A_proj[1]` on real hidden states lifted out-of-fold `EMA g=1` firing to **`94.18%` (`de`)**, **`90.15%` (`fr`)**, and **`90.91%` (`eu_other`)** while pushing `en_code_json` median from `+0.0254` down to **`-1.1152`** (`0` false-positive docs, max EMA `0.1393 < tau_on=0.40`), `zh_cn` to `-0.6161` (`0` false docs), and `nonlatin_8` hijack to **`0/912`**.

---

## 4. Zero-Sync GPU Engine & Kernel Implementation

The guard eliminates host-device synchronization stalls by running `sample_mguard_gate` and `sample_mguard_apply` directly in the device command stream alongside `lm_head` and sampling, keeping Radiance's issue-ahead pipelining intact:

| Component | Source Files | Role |
|---|---|---|
| **Core Host / State / Loader** | [`core/sample/multilingual_guard.h`](../core/sample/multilingual_guard.h), [`core/sample/multilingual_guard.cpp`](../core/sample/multilingual_guard.cpp) | Artifact validation, per-sequence EMA/guard state, CPU fallback |
| **Engine Integration** | `core/engine.cpp`, `core/engine_bringup.cpp`, `core/engine_draft.cpp`, `core/build/rad_builder.cpp` | `stage_multilingual_guard_rows`, `issue_multilingual_guard`, `multilingual_guard_commit_step`, post-`</think>` reset |
| **Shared Wire & Op Schemas** | `kernelcommon/mguard/mguard_schemas.h`, `kernelcommon/mguard/mguard_wire.h` | ABI-checked op schemas & packed per-row GPU wire structs |
| **AMD RDNA4 (`gfx1201`)** | [`libr4d/r4d_mguard.hip`](../libr4d/r4d_mguard.hip) | Wave32 zero-sync GPU `sample_mguard_gate` & `sample_mguard_apply` |
| **AMD Generic GPU Fallback** | [`libgeneric/gen_mguard_f32.hip`](../libgeneric/gen_mguard_f32.hip) | Portable HIP fallback for RDNA2/RDNA3/Strix Halo/CDNA/Vega20 |
| **x86-64 SIMD & Reference** | `libavx/avx_sample.cpp`, `libref/ref_sample.cpp` | AVX-512/AVX2 host implementation (`rad-avx-check` verified) & scalar oracle |
| **GPU & Parity Test Suite** | [`tests/multilingual_guard_test.cpp`](../tests/multilingual_guard_test.cpp) | `25/25` cases (`2,076/2,076` checks) verifying live `libr4d` + `libgeneric` + `libavx` + `libref` parity with real `v2b` artifact |

---

## 5. Live `GPU 1` (`R9700 gfx1201`) Empirical A/B Benchmarks

All measurements below were captured live on an **AMD Radeon AI PRO R9700 (`gfx1201`)** serving `Qwen4-35B-A3B` (`qwen4-35b-a3b-iq4r-v4.rad` Superquant RCO-4.3 BF16 PLE + `DFlash2` `d=7` adaptive + `kv-cache-dtype: i8` + HATS v3 + Cognitive Soft-Shield), with `RADIANCE_MLGUARD_GPU=1` and `RADIANCE_MGUARD_PROMPT_PRIOR=0`.

### 5.1 Multilingual Leak Reduction & Zero-Collateral Parity (`v2b_real.bin` vs `v2a.bin` vs `v1.bin` vs OFF)

| Evaluation Gate | Guard OFF (`Arm 0`) | `v1.bin` (`Arm V1`) | `v2a.bin` (`Arm A`) | **`v2b_real.bin` (Fix 4)** | Delta (`v2b_real` vs OFF) |
|---|---:|---:|---:|---:|---|
| **EN / Code / JSON / `zh-CN` Parity (`25` prompts, `c=1`, `T=0.0`)** | `25/25` (ref) | `8/8` Ax1 | `25/25` (`0.000000` LP) | **`25/25` (`100.0%` SHA-256 bit-exact, `0.000000` LP)** | **Zero collateral (`0.000000`)** |
| **Axis 3 Cross-Lingual Preservation (`20` prompts)** | `20/20` | `20/20` | `20/20` | **`20/20` (`100.0%`)** | **100% preserved** |
| **`stage0 dev_tune` `T=0.0` (`136` eps, `c=12`)** | `1/136` leaks | `1/136` leaks | `1/136` leaks (`3` ch) | `1/136` leaks (`2` ch), **`0` bleed** | `0` bleed |
| **`stage0 dev_tune` `T=0.6` (`136` eps, `c=12`)** | `3/136` leaks | `2/136` leaks | `1/136` leaks (`2` ch) | **`0/136` (`0.00%`) leaks, `77.9%` pass** | **`-100%` leaks** |
| **Unseen `stage0 dev_loo` `T=0.0` (`136` eps, `c=12`)** | `7/136` (`5.15%`, `17` ch) | `0/136` (`0.00%`) | `2/136` (`1.47%`, `4` ch) | **`0/136` (`0.00%`) leaks, `100.0%` persist, `75.0%` pass** | **`-100%` leaks (`7 → 0`)** |
| **Unseen `stage0 dev_loo` `T=0.6` (`136` eps, `c=12`)** | `5/136` (`3.68%`, `11` ch) | `1/136` (`3` ch `pl` Cyrl) | `2/136` (`1.47%`, `5` ch) | **`0/136` (`0.00%`) leaks, `100.0%` persist, `72.1%` pass** | **`-100%` leaks (`5 → 0`)** |
| **Pooled `stage0` (`544` eps: `dev_tune` + `dev_loo`, `T=0.0`/`0.6`)** | `16/544` (`2.94%`, `39` ch), `71.0%` pass | `4/544` (`0.74%`, `9` ch), `73.0%` pass | `6/544` (`1.10%`, `14` ch), `72.2–73.0%` pass | **`1/544` (`0.18%`, `2` ch), `74.6%` pass (`406/544`)** | **`-93.8%` leaks vs OFF (`-83.3%` vs `v2a`)** |
| **Phase B Axis 2 `de`/`fr` (`10` prompts, `c=8`)** | `1/10` | `0/10` | `0/10` | **`0/10`** | **Clean** |

> **Note on Non-Latin Axis 2 (`40` prompts) `c=8` vs `c=1`:** Under `Arm 0` (OFF), `21/40` non-Latin prompts leaked (`137` Hanzi + `18` other chars across `ar, el, ja, ko, ru, th, zh_hant`). With `v2a.bin` / `v2b_real.bin` (which have bit-identical non-EU rows `k != 1`), deterministic `c=1` replay of all 11 prompts that ever varied across `c=8` trials yielded **`10/11` with `0` leaks** (only `ml_ko_02` emitted 2 valid Korean botanical Hanja characters `木通`); minor run-to-run `c=8` differences reflect standard continuous-batching BF16 GEMM reduction-order noise rather than guard drift.

### 5.2 Throughput & Latency Overhead (`GPU 1` `gfx1201`)

| Metric | Guard OFF (`Arm 0`) | `v1.bin` (`Arm V1`) | `v2a.bin` (`Arm A`) | Overhead (`v2` vs OFF) |
|---|---:|---:|---:|---:|
| **`c=4 EN` Aggregate (`tok/s`)** | `535.5` | `535.3` (`-0.03%`) | `533.4` (`-0.39%`) | **`-0.03%` .. `-0.39%` (negligible)** |
| **`c=4 DE` Aggregate (`tok/s`, active guard)** | `455.8` | `439.2` (`-3.6%`) | `442.5` (`-2.9%`) | **`-2.9%` .. `-3.6%`** |
| **`c=1` TTFT (`EN` / `DE`)** | `34.6 ms` / `35.2 ms` | `34.4 ms` / `35.1 ms` | `34.8 ms` / `35.1 ms` | **`+0.2 ms` / `-0.1 ms`** |
| **Mean `136`-ep `stage0` Wall-Clock** | `347.1 s` | `354.1 s` (`+2.0%`) | `351.7 s` (`+1.3%`) | **`+1.3%`** |

### 5.3 Why `RADIANCE_MGUARD_PROMPT_PRIOR` Defaults to `0` (OFF)
We tested an experimental prompt-anchored script prior (`RADIANCE_MGUARD_PROMPT_PRIOR=1`) in strict `0 → V1 → A → B → A+B` isolation on `GPU 1`. While `v1 + PP=1` reached `0/136` on `dev_tune T=0.6`, it regressed on `dev_tune T=0.0` (`2/136` vs `1/136`), and `v2a + PP=1` regressed vs `v2a` alone on Axis 2 (`4/50` vs `0/50`), `dev_tune T=0.0` (`2/136` vs `1/136`), `dev_tune T=0.6` (`2/136` vs `1/136`), and `c=4 EN` speed (`507.3` vs `533.4 tok/s`). Per our strict `A + B > max(A, B)` composition rule, `RADIANCE_MGUARD_PROMPT_PRIOR` is **default `0` (OFF)**.

---

## 6. Configuration & Runtime Controls

Add one key under your `Qwen4-35B-A3B` model entry in `radiance.yaml` (or pass `--multilingual-guard <path>` via CLI / `rad-yaml`):

```yaml
models:
  qwen4-35b-a3b-iq4r-v4:
    model: /path/to/qwen4-35b-a3b-iq4r-v4.rad
    multilingual-guard: /path/to/qwen4_multilingual_guard_v2b_real.bin
```

### Runtime Environment Knobs

| Environment Variable | Default | Purpose |
|---|---|---|
| `RADIANCE_MLGUARD_GPU` | `1` *(when guard active)* | Enables zero-sync GPU ops (`sample_mguard_gate` / `sample_mguard_apply`); set `=0` for CPU fallback diagnostics. |
| `RADIANCE_MGUARD_PROMPT_PRIOR` | `0` *(OFF)* | Experimental prompt-anchored script prior; kept OFF by default after live A/B regression check. |

When active, Radiance Omni logs the loaded artifact, zero-sync GPU op status, and `prompt_prior=0` at startup, and reports the active guard status (with host filesystem paths redacted) in `/server_info`.
