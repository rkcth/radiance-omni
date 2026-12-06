# Radiance Omni Smart Auto-Defaults (`OMNI-ONLY — DO NOT UPSTREAM`)

> **PERMANENT POLICY BANNER — `OMNI-ONLY — DO NOT UPSTREAM`**  
> **Commit Trailer:** `Omni-Only: true (do not upstream)`  
> Smart Auto-Defaults is a permanent **`rkcth/radiance-omni`** feature designed so you get **safe, fast, lossless, high-quality serving out of the box** without memorizing 200+ flags. Every auto-default is **100% lossless**, **deterministic** (zero profiling pauses), **transparently logged**, and **individually or globally reversible**. Building with `-DRAD_OMNI_ONLY=OFF` compiles 100% stock upstream behavior without modifying `abi/`.

---

## 30-Second Summary

1. **Zero Lossy Defaults — Ever:** Radiance Omni **never** silently turns on lossy KV quantization (`i8`/`i6r`/`i4r`), lossy wire compression (`wht6`), lossy FP8 HyperConn (`RADIANCE_HC_QUANT_E4M3=1`), lossy unrounded `f16` recurrent state, or high-overhead guards (`--multilingual-guard`). Quality comes first.
2. **Every Proven Lossless Win Is ON Automatically:** Bit-exact kernel fusions, chained AQL execution, `<think>`-deferred grammar masking, Qwen4 serial MTP suffix drafting, and hardware/TP-aware scheduling fire automatically when your hardware, loaded kernel libraries, and model support them.
3. **Zero Breaking Changes:**
   - **Your explicit settings ALWAYS win** (YAML `radiance.yaml`, `rad-yaml` / tool CLI flags, or environment variables).
   - **Explicit opt-ins matching an active default still work** — passing a value that Omni already enables (for example `defer-think-grammar: true`, `RADIANCE_DF2_ACT_Q=1`, or the exact Qwen4 serial MTP bundle `num-speculative-tokens: 2` + `draft-suffix: on` + `draft-suffix-max: 6`) is accepted cleanly with zero errors (`legacy-optin-ignored`).
   - **One-key global policy kill-switch:** Set `omni-defaults: false` in `radiance.yaml` (or export `RADIANCE_OMNI_DEFAULTS=0`, or pass `--no-omni-defaults` / `--omni-defaults false` to `rad-yaml` / tools) to disable all Omni auto-policy mutations (Qwen4 serial MTP auto-drafting, `.omni` embedded HATS auto-activation, and read-only KV VRAM advisories). Base defaults and kernel-level environment toggles remain individually controllable via their own opt-out switches (listed below).

> **Note on YAML vs CLI invocation:** In Radiance v2.x, the server binary starts from a YAML file (`radiance --config radiance.yaml`). YAML uses canonical boolean keys (`omni-defaults: false`, `defer-think-grammar: false`) so `defaults:` and `models.<id>:` merge cleanly without alias conflicts. The `--no-omni-defaults`, `--no-defer-think-grammar`, and bare `--defer-think-grammar` switches are supported by `config_parse()` (tools and `rad-yaml`, which emits canonical YAML keys).

### Resolution Precedence (Highest → Lowest)
1. **Explicit User Opt-Out or Override** (`omni-defaults: false`, `defer-think-grammar: false`, `--no-*`, explicit YAML/CLI value, or explicit env `=0`/`=1`) → `opt-out` / `user-override`
2. **Explicit Opt-In Matching Active Default** → accepted cleanly with zero errors → `legacy-optin-ignored`
3. **Omni Auto-Policy** (deterministic Wave-1 rules from GPU arch + backend + VRAM + TP + Model + `RadArchProbe`) → `default-on` / `auto-model` / `auto-hw`
4. **Base Default** (stock struct/runtime default) → `base-default`

---

## 1. Tracked Lossless Defaults (`default-on` / `auto-hw` in `/server_info`)

Every setting below appears in `/server_info["resolved_defaults"]["settings"]` when applicable to the active backend, loaded kernel library, and model, has **0.000000 True-BF16 KL drift**, and has verified bit-exact (or mathematically exact) output parity.

| `/server_info` Key | Source | What It Does | Proven Gain | How to Opt Out |
|---|---|---|---|---|
| **`defer-think-grammar`** | `default-on` | Skips GBNF mask walks while a reasoning model is inside `<think>...</think>`, activating immediately on the first answer token *(base default ON; matches `-DRAD_OMNI_ONLY=OFF`)* | **`-87.0%` GBNF mask fills**, `0` walks in `<think>`, `100%` valid JSON, `6/6` bit-exact | YAML: `defer-think-grammar: false`<br>`rad-yaml`/CLI: `--no-defer-think-grammar` or `--defer-think-grammar false` |
| **`aql-chain`** | `auto-hw` | Removes packet-processor barriers on AQL queues where the architecture plugin measured a gain (`pb.chain_pays`) | **`-10%` to `-31%`** decode step time (`0` scalar-cache violations) | Env: `RADIANCE_AQL_CHAIN=0` *(exact `"0"`)* |
| **`aql-host-epoch`** | `default-on` | Skips redundant host epoch bumps on AQL queues *(emitted on AQL backend)* | **`-10 to -16 µs/step`** `c=1`, `6/6` bit-exact | Env: `RADIANCE_AQL_HOST_EPOCH=0` *(exact `"0"`)* |
| **`ctx-coalesce`** | `default-on` | Coalesces adjacent `Ctx::play_pass` replay ranges | **`-7 µs/step`** `c=1`, `6/6` bit-exact | Env: `RADIANCE_CTX_COALESCE=0` *(exact `"0"`)* |
| **`tier-throttle`** | `default-on` | Rate-limits steady-decode heat balance to every 2 steps | **`-13 to -15 µs/step`** `c=1`, `6/6` bit-exact | Env: `RADIANCE_TIER_THROTTLE=0` *(`atoi == 0` disables)* |
| **`spechub-chain`** | `default-on` | Eliminates AQL barrier breaks around device `spechub` coupling/verify ops *(emitted when AQL chaining + device `spechub` + `--draft-coupling on` + active speculation are enabled)* | `6/6` bit-exact; composes with `DF2_ACT_Q` to sweep `c=1..8` (`+2.4%..+6.8%` `c=4`) | Env: `RADIANCE_SPECHUB_CHAIN=0` *(exact `"0"`)* |
| **`moe-iqr-rtb2`** | `default-on` | Uses 2-tile `moe_iqr` decode on RDNA4 (`gfx12*`) + AQL for models with IQR-trellis MoE weights and loaded `moe_gemm_iqr` kernel | **`-15 µs/step`** `c=1`, `6/6` bit-exact | Env: `RADIANCE_MOE_IQR_RTB2=0` *(exact `"0"`)* |
| **`df2-act-q`** | `default-on` | Fuses SiLU + Hadamard + `i8` quant (`gated_had_quant_i8g`) in active rotated-int8 / IQR-trellis (`W8h`) DFlash2 drafters when supported by a loaded device library | **`-32 to -40 µs/step`** (`+0.4%` `c=1`), `6/6` bit-exact, `0 B` VRAM | Env: `RADIANCE_DF2_ACT_Q=0` *(exact `"0"`)* |
| **`hc-wread`** | `default-on` | Fuses `hc_write + hc_read` on RDNA4 E4M3 HC layers along non-AR paths (`TP=1`, `TP=3`, `TP=8`, or `TP=4` non-exact; preempted by fused `ar_hc_write` at `TP=2` and exact `TP=4`; BF16 HC is tracked separately under `bf16-hc-wread` below, and inactive in calibration) with CAST/HATS `wflush()` safety | **`-258 µs/step` (`c=4`) / `-266 µs/step` (`c=8`)** vs scalar unchained, `6/6` bit-exact | Env: `RADIANCE_HC_WREAD=0` or `RADIANCE_HC_WRITE_READ=0` *(exact `"0"`)* |
| **`bf16-hc-mode`** | `default-on` (`wmma`) | Runs chained 100% lossless BF16 HyperConn WMMA Form G / Form S / Kernel B3 on RDNA4 + AQL BF16-HC models (`0` VGPR spills) | **`+14.6%..+21.4%` `c=1`** (`364.8 tok/s`), **`0.000000` True-BF16 KL drift** | Env: `RADIANCE_BF16_HC_MODE=off` *(or `scalar`)* |
| **`bf16-hc-wread`** | `default-on` (`rows>8`) | Fuses BF16 `hc_write + hc_read` via WMMA Form S-WR for `rows > 8` along non-AR paths (`TP=1`, etc.), while `rows <= 8` uses hot-L2 chained `hc_write_kernel` + Form G WMMA (`wflush()` CAST/HATS safe; reflects `RADIANCE_HC_WREAD_FORMG=0\|1` and scalar mode) | **`+4.7%..+14.0%` `TP=1 c=4`** (`523.4 tok/s`) with **`244.7 tok/s` `TP=1 c=1`** (zero trade-off) | Env: `RADIANCE_BF16_HC_WREAD=0` *(or `RADIANCE_HC_WREAD=0`)* |
| **`gemm-multi`** | `default-on` | Uses chained `gemm_nt_q_multi` (`M <= 16`) for attention Q/K/V and DFlash2 projections on AQL | Saves **35 launches/step** (`-601 µs/step` `d=7 c=8`), bit-exact | Env: `RADIANCE_GEMM_MULTI=0` *(exact `"0"`)* |
| **`dflash-conv-fused`** | `default-on` | Fuses DFlash2 `dflash_conv_had_quant_i8g` + vectorized `dflash_conv_add_rmsnorm` on AQL | **`-50..-250 µs/step`** composed on DFlash2, `0` VGPR spills, bit-exact | Env: `RADIANCE_DFLASH_CONV_FUSED=0` *(exact `"0"`)* |
| **`tail-identity`** | `default-on` | Bypasses tail `gather_rows` via exact `rad_batch_out_ids_identity()` + sparse `output_hc` / `skip_mixer` on `qwen4exp` (`sizeof(RadBatch) == 544` ABI 48 preserved) | **`-4.0%` 8K prefill TTFT** (`+4.2%` prefill tok/s), bit-exact | Env: `RADIANCE_TAIL_IDENTITY=0` *(exact `"0"`)* |
| **`qsa-fused-tail`** | `default-on` | Guarded chained `qsa_work_bkey_tail` on `qwen4exp` AQL with automatic `ckpt_cut` / tree-verify fallback | **`+2.3%` `c=1` / `+13.7%` `c=4` 4K QSA**, `4/4` bit-exact | Env: `RADIANCE_QSA_FUSED_TAIL=0` *(exact `"0"`)* |

### General Engine Lossless Defaults (Standard Config, Not Repeated in `resolved_defaults.settings`)
These stock engine features are also ON by default and reported in `/server_info["engine"]` and `/diagnostics`:
- **Prefix Caching** (`no-prefix-cache: true` opts out) and **Weight Prefetch** (`weight-prefetch: off` opts out).
- **Multimodal Encoder LRU & Interleaving** (`mm-encoder-cache-mib: 256`, `mm-max-encoder-items-per-step: 4`, `mm-max-encoder-tokens-per-step: 4096`; set `0` to disable/unbounded).
- **TTC Safety Guardrails** when TTC is enabled (`ttc-elastic: true`, `ttc-early-cancel: true`; set `false` to opt out).

---

## 2. Hardware / VRAM / TP / Model Auto-Policy Rules (`auto-model` / `auto-hw`)

Radiance Omni inspects your GPUs, backend (`device_backend_name()`), VRAM, TP world size, P2P topology, loaded kernel libraries, and model container metadata once during startup (`Engine::declare()`) and applies these deterministic Wave-1 rules:

| `/server_info` Key | Source | Auto-Policy Rule | Trigger | Opt-Out Switch |
|---|---|---|---|---|
| **`num-speculative-tokens`**, **`draft-suffix`**, **`draft-suffix-max`** | `auto-model` | Automatically selects `num-speculative-tokens: 2`, `draft-suffix: on`, `draft-suffix-max: 6` unless the user explicitly configured any drafting/speculation knob (`--draft-*`, `--spec-*`, `--dspark-walk`, or `RADIANCE_SPEC_ONLINE_EST`; `--draft-expert-placement` and `num-speculative-tokens: auto` do not block auto-selection) | `arch == qwen4exp` with serial MTP head (no DFlash2), non-deterministic/non-KLD/non-calib/non-capture mode. Measured on `2× R9700` (`DRAFTING_FLAGS_ISOLATED_AB_R9700.md`): **`+10.4%..+13.0%` `c=1`**, **`+7.9%..+8.4%` `c=8`**, **`+39.6%` `file_edit`**, **`8/8` bit-exact greedy parity** (`max=6` avoids `M=8` tile tie-break). | YAML: `draft-suffix: off`, explicit `num-speculative-tokens: N`, or `omni-defaults: false` |
| **`hc-ta24`** | `auto-model` | Uses `ta=16` (`off`, 68 blocks / 64 CUs) on **BF16 HC** models; `ta=24` (`on`) only on **E4M3 HC** models *(detected from `blk.0.attn_hc_down.weight` on `.rad`/`.omni` and checkpoint weight names)* | RDNA4 (`gfx12*`) + AQL + multi-stream HC model with known HC weight dtype. Prevents a proven **`-0.78%` `c=1` regression** on BF16 HC. | `RADIANCE_HC_TA24=0` (exact `"0"` forces off) or `=1` (any non-`"0"` non-empty value forces on) |
| **`df2-repl`** | `auto-hw` | Keeps DFlash2 sharded (`off`) on **`TP<=2`** (faster by **`+1.6%` `c=1` / `+4.6%` `c=4`** and **`-110 MiB/card`** VRAM vs replicated) | `arch == qwen4exp` with DFlash2 and `TP >= 2` | `RADIANCE_DF2_REPL=1` *(exact `"1"`)* |
| **`control-vector`** *(on `.omni` v1.0)* | `auto-model` | Automatically activates the container's embedded default `.hats` profile when serving a `.omni` v1.0 file (`.rad` files stay `disabled`; `--control-vector-slots` sets `off` and does not auto-enable) | `.omni` v1.0 container with embedded default HATS section (`omni-defaults: false` suppresses auto-activation) | YAML: `control-vector: disabled` (or `off`) or `omni-defaults: false` |
| **`draft-depth`**, **`spec-verify-budget`** *(Wave-2 staged)* | `base-default` | Kept at `draft-depth: fixed` and `spec-verify-budget: 0` in Wave-1 for DFlash2 containers; staged for Wave-2 auto-promotion once the `T=0.0` + `T=0.6` composition gate (`C1`) completes | Container carries `draft.architectures: DFlash2` | Opt in explicitly via `draft-depth: adaptive` / `spec-verify-budget: 32` |
| **`advisories[]`** (`key: "kv-cache-dtype"`) | `ADVISORY` | After `vram_budget_resolve` / `configure_kv`, if lossless `kv-cache-dtype: bf16` fits **`< 32,768` (`32K`) KV tokens AND `< max-model-len`**, logs a read-only `[omni-defaults] ADVISORY` suggesting `--kv-cache-dtype i8` — **never mutates your lossless default!** | Post-KV-budget capacity shortfall (`< 32K` and `< max-model-len`) under `bf16` KV | Pass `kv-cache-dtype: i8` explicitly if desired; suppressed under `omni-defaults: false` |

*(Standard engine `auto` placement rules — `placement: auto`, `embedding-placement: ram`, `ngram-placement: auto`, `p2p: auto`, `shard-trunk: auto`, `shard-attn: auto`, `prefill-interleave: auto:1`, `mm-max-patches: auto`, `checkpoint-slots: auto`, card-nearest `pinned-numa-node` — remain active and are reported in `/server_info["engine"]` and `/diagnostics`.)*

---

## 3. Strictly Opt-In Settings (Never Auto-Enabled)

These settings are intentionally **OFF by default** because they trade quality, speed, disk space, security posture, or model behavior. All lossy/behavioral guardrails below (`kv-cache-dtype`, `state-cache-dtype`, `hc-quant-e4m3`, `tp-wire`, `multilingual-guard`, `spec-online-estimator`, `draft-depth-load`, `cognitive-softshield`, `loop-breaker`, `grammar-jump-forward`) are reflected in `/server_info["resolved_defaults"]["settings"]` as `base-default` unless explicitly overridden.

### A. Lossy / Numerical-Trade-Off Optimizations (Require Explicit Opt-In)

| Setting | Default | Upside When Enabled | Measured Cost / Trade-Off |
|---|---|---|---|
| `kv-cache-dtype: i8` *(or `i6r`, `i4r`)* | **`bf16`** (lossless) | **~2× KV token capacity** & lower long-context KV bandwidth | Slightly quantizes K/V (`int8` + `f16` scale per token/head); changes logits slightly. |
| `RADIANCE_HC_QUANT_E4M3=1` *(exact `"1"`)* | **`0` (OFF)** | **`+14.0%..+14.9%` `c=1` `tok/s`**, `+8.3%..+13.4%` `c=4`, **`-300 MiB/card` VRAM** on BF16-HC Qwen4 | **LOSSY: `+4.19%` True-BF16 Mean KL** (`0.020928 → 0.021804`, up to `+12.37%` SQL & `+10.24%` prose). |
| `state-cache-dtype: f16sr` *(or `f16`)* | **`f32`** | **Halves GDN recurrent state VRAM** & checkpoint RAM (`qwen35_fp8` / `glm5next` only) | `f16` causes cumulative drift; `f16sr` eliminates bias via Philox SR but still uses FP16 mantissa (pending KLD gate). |
| `tp-wire: wht6` | **`exact`** | `2.4×` less PCIe all-reduce traffic on `TP=2` prefill chunks | Lossy 6-bit WHT / tiered int8 cross-rank sum. |
| `prefix-resume: nearest` / `checkpoint-dtype: bf16\|f16` / `tp-attn-split: rows` | `exact` / `f32` / `heads` | Faster multi-turn resume / `2×` checkpoint slots / faster TP prefill | Not bit-identical to cold `exact` / `f32` / `heads` runs. |

### B. High-Cost, Behavioral, Disk-Writing & Security Opt-Ins

| Setting | Default | Why It Stays Opt-In |
|---|---|---|
| `multilingual-guard: PATH` | **OFF** | Cuts spurious Hanzi leaks **`-81.8%` chars** (`0` flips on EN/Code/JSON/`zh-CN`), **but costs `-32.5%` `c=1` / `-10.9%` `c=4`** on `TP=2` due to synchronous host readback. *(Note: `/server_info["resolved_defaults"]` reports only `"on"` / `"off"`, never `PATH`.)* |
| `cognitive-softshield: PATH` | **OFF** | Opt-in on-policy 4-head cognitive-state soft-shield (`Q4CS0001`) with EMA + hysteresis that dynamically attenuates CAST steering during coding/math/tool episodes. Behavioral steering shield — stays strictly opt-in (`0%` overhead when off; `/server_info` reports only `"on"` / `"off"`, never `PATH`). |
| `loop-breaker: on\|c1` | **OFF** | Opt-in Zero-VRAM pure-CPU `<think>`-scoped C1 cycle + C2 hesitation-spiral loop-breaker (`--loop-breaker-c2-exit` enables Stage-2 soft `</think>` ramp). Modifies logits during detected `<think>` loops — stays strictly opt-in (`0%` overhead when off). |
| `grammar-jump-forward: on` | **OFF** | Opt-in lossless token-level grammar-as-drafter jump-forward (`--grammar-jump-max N`, `RADIANCE_GRAMMAR_JUMP_FORWARD=on`) for structured/JSON generation. Stays strictly opt-in (`0%` overhead when off). |
| `draft-depth: adaptive` + `spec-verify-budget: 32` *(DFlash2 Wave-2 candidate)* | `fixed` / `0` | Beats `d=3` by **`+5.7%..+18.8%`** at `T=0.6`; `budget=32` recovers **`+12.9%` `c=8`**. Held opt-in until Wave-2 `T=0.0 + T=0.6` composition gate (`C1`) finishes. |
| `draft-depth-load: on` / `spec-online-estimator: on` | **OFF** | Proven `T=0.6` regressions (`-9%..-11%` `c=2..8` for `draft-depth-load`; `-8.8%/-15.1%` `c=1..2` for `spec-online-estimator`). |
| `prefix-cache-save: FILE` & `expert-residency-save: FILE` | **OFF** | Delivers **`2.38×` faster warm-restart TTFT** and **`+36.8%` warm tiered decode**, **but writes persistent files to disk on shutdown** — requires an explicit operator file path. |
| `dashboard-readonly-remote: true` | **OFF** | Opens read-only dashboard/metrics (`GET/HEAD`) to private LAN peers without an API key; mutating `/admin/*` stays locked. Security exposure must always be explicit. |
| `ttc-default-mode: auto\|math\|...` | **`off`** | Runs `N` parallel branches (`N×` decode compute) and alters output selection. |
| `control-vector: on` *(for `.rad` files)* | **`disabled`** | Modifies residual stream steering; opt in explicitly for `.rad` files. |

---

## 4. Inspecting Active Auto-Defaults at Runtime

### 1. Startup Log (`[omni-defaults]`)
On every startup, Radiance Omni prints a single scannable summary block showing your detected hardware/model context, every active auto-default with its `[source]` tag and exact opt-out switch, all lossy guardrails, any explicit opt-outs/overrides, and any read-only VRAM advisories:

```text
[omni-defaults] policy=active (opt out globally: --no-omni-defaults | docs/OMNI_DEFAULTS.md)
[omni-defaults]   hardware : gfx1201 x2 (31.86 GiB/card, TP=2, P2P=on, host_avail=112.4 GiB)
[omni-defaults]   model    : qwen4exp (.rad, bf16-hc, drafter=serial-MTP d=2)
[omni-defaults]   active   : defer-think-grammar=on [default-on] (--no-defer-think-grammar)
[omni-defaults]              num-speculative-tokens=2 [auto-model] (--num-speculative-tokens 3)
[omni-defaults]              draft-suffix=on [auto-model] (--draft-suffix off)
[omni-defaults]              draft-suffix-max=6 [auto-model] (--draft-suffix-max 7)
[omni-defaults]              aql-chain=on [auto-hw] (RADIANCE_AQL_CHAIN=0)
[omni-defaults]              aql-host-epoch=on [default-on] (RADIANCE_AQL_HOST_EPOCH=0)
[omni-defaults]              ctx-coalesce=on [default-on] (RADIANCE_CTX_COALESCE=0)
[omni-defaults]              tier-throttle=on [default-on] (RADIANCE_TIER_THROTTLE=0)
[omni-defaults]              moe-iqr-rtb2=on [default-on] (RADIANCE_MOE_IQR_RTB2=0)
[omni-defaults]              hc-ta24=off [auto-model] (RADIANCE_HC_TA24=1)
[omni-defaults]              bf16-hc-mode=wmma [default-on] (RADIANCE_BF16_HC_MODE=off)
[omni-defaults]              gemm-multi=on [default-on] (RADIANCE_GEMM_MULTI=0)
[omni-defaults]              tail-identity=on [default-on] (RADIANCE_TAIL_IDENTITY=0)
[omni-defaults]              qsa-fused-tail=on [default-on] (RADIANCE_QSA_FUSED_TAIL=0)
[omni-defaults]   lossy    : kv-cache-dtype=bf16 [base-default], state-cache-dtype=f32 [base-default], hc-quant-e4m3=off [base-default], tp-wire=exact [base-default], multilingual-guard=off [base-default], spec-online-estimator=off [base-default], draft-depth-load=off [base-default], cognitive-softshield=off [base-default], loop-breaker=off [base-default]
[omni-defaults]   opt-outs : none
```

### 2. Live HTTP Inspection (`GET /server_info`)
Query `GET /server_info` and read the top-level `"resolved_defaults"` object (safe for both local admins and read-only dashboard viewers — strictly zero host filesystem paths or secrets):

```sh
curl -s http://localhost:8000/server_info | jq '.resolved_defaults'
```

Top-level fields under `"resolved_defaults"`:
- `"omni_policy_active"` — `true` unless disabled via YAML `omni-defaults: false`, `RADIANCE_OMNI_DEFAULTS=0`, or CLI `--no-omni-defaults`
- `"master_opt_out"` — `"--no-omni-defaults"`
- `"context"` — `{ "gpu_arch", "device_backend", "tp", "p2p", "min_card_vram_mib", "model_arch", "drafter", "container_kind" }`
- `"settings"` — map of canonical setting key → `{ "value", "base", "source", "opt_out", "reason" }`, where `"source"` is one of:
  - `default-on`
  - `auto-model`
  - `auto-hw`
  - `user-override`
  - `opt-out`
  - `legacy-optin-ignored`
  - `base-default`
- `"advisories"` — array of read-only `{ "key", "message" }` objects (for example, `"key": "kv-cache-dtype"` when `bf16` KV fits `< 32K` tokens and `< max-model-len`)

---

## 5. Quick Opt-Out Recipes (`radiance.yaml`, `rad-yaml` & Environment)

```yaml
# Example 1: Disable ONE specific auto-default while keeping all others
models:
  qwen4:
    model: /srv/ai/models/rad/qwen4-35b-a3b-superquant-rco43-df2.rad
    tp: 2
    defer-think-grammar: false       # opt out of <think>-deferred grammar only

# Example 2: Override Qwen4 serial MTP drafting explicitly
models:
  qwen4-mtp-custom:
    model: /srv/ai/models/rad/qwen4-35b-a3b-iq4r-mtp.rad
    tp: 1
    draft-suffix: off                # opt out of suffix drafting

# Example 3: Disable Omni auto-policy mutations for one model (or under defaults:)
models:
  qwen4-stock-policy:
    model: /srv/ai/models/rad/qwen4-35b-a3b-iq4r-mtp.rad
    tp: 2
    omni-defaults: false             # global Omni auto-policy kill-switch
```

Equivalent `rad-yaml` / tool CLI flags and environment switches:
- Per-feature opt-out: `defer-think-grammar: false` (`--no-defer-think-grammar`), `draft-suffix: off`, `RADIANCE_DF2_ACT_Q=0`, `RADIANCE_SPECHUB_CHAIN=0`, `RADIANCE_AQL_CHAIN=0`, `RADIANCE_HC_WREAD=0`, etc.
- Global auto-policy kill-switch: `omni-defaults: false` in `radiance.yaml`, `RADIANCE_OMNI_DEFAULTS=0` in the environment, or `--no-omni-defaults` / `--omni-defaults false` in `rad-yaml` / tools.
- Compile-time stock upstream build: `-DRAD_OMNI_ONLY=OFF`.
