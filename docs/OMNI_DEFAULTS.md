# Radiance Omni Smart Auto-Defaults (`OMNI-ONLY — DO NOT UPSTREAM`)

> **PERMANENT POLICY BANNER — `OMNI-ONLY — DO NOT UPSTREAM`**  
> **Commit Trailer:** `Omni-Only: true (do not upstream)`  
> Smart Auto-Defaults is a permanent **`rkcth/radiance-omni`** feature designed so you get **safe, fast, lossless, high-quality serving out of the box** without memorizing 200+ flags. Every auto-default is **100% lossless**, **deterministic** (zero profiling pauses), **transparently logged**, and **individually or globally reversible**. Building with `-DRAD_OMNI_ONLY=OFF` compiles 100% stock upstream behavior.

---

## 30-Second Summary

1. **Zero Lossy Defaults — Ever:** Radiance Omni **never** silently turns on lossy KV quantization (`i8`/`i6r`/`i4r`), lossy wire compression (`wht6`), lossy FP8 HyperConn (`RADIANCE_HC_QUANT_E4M3=1`), lossy unrounded `f16` recurrent state, or high-overhead guards (`--multilingual-guard`). Quality comes first.
2. **Every Proven Lossless Win Is ON Automatically:** Bit-exact kernel fusions, chained AQL execution, `<think>`-deferred grammar masking, Qwen4 serial MTP suffix drafting, prefix caching, and hardware/TP-aware scheduling fire automatically when your hardware and model support them.
3. **Zero Breaking Changes:**
   - **Your explicit settings ALWAYS win** (CLI, YAML, or environment variable).
   - **Legacy opt-in flags still work** — if your launch script already passes a flag that Omni now turns on automatically (for example `--defer-think-grammar` or `RADIANCE_DF2_ACT_Q=1`), it is accepted cleanly with zero errors (`legacy-optin-ignored`).
   - **One-flag global opt-out:** Set `omni-defaults: false` in YAML, pass `--no-omni-defaults` (or `--omni-defaults false`), or export `RADIANCE_OMNI_DEFAULTS=0` to revert to stock upstream defaults.

### Resolution Precedence (Highest → Lowest)
1. **Explicit User Opt-Out or Override** (`--no-*`, `=false`/`=off`, explicit CLI/YAML value, or explicit env `=0`/`=1`) → `opt-out` / `user-override`
2. **Legacy Opt-In** (explicitly requested a value already active under Omni policy) → accepted cleanly with zero errors → `legacy-optin-ignored`
3. **Omni Auto-Policy** (deterministic Wave-1 rules from GPU arch + VRAM + TP + Model + `RadArchProbe`) → `default-on` / `auto-model` / `auto-hw`
4. **Base Default** (stock struct/runtime default) → `base-default`

---

## 1. Proven Lossless Wins Enabled Automatically (`default-on`)

Every item below has **0.000000 True-BF16 KL drift** and verified bit-exact (or mathematically exact) output parity.

| Key (`/server_info`) | What It Does | Proven Gain | How to Opt Out (YAML / CLI / Env) |
|---|---|---|---|
| **`defer-think-grammar`** | Skips GBNF mask walks while a reasoning model is inside `<think>...</think>`, activating immediately on the first answer token | **`-87.0%` GBNF mask fills**, `0` walks in `<think>`, `100%` valid JSON, `6/6` bit-exact | YAML: `defer-think-grammar: false`<br>CLI: `--no-defer-think-grammar` or `--defer-think-grammar false`<br>*(Legacy bare `--defer-think-grammar` / `defer-think-grammar: true` accepted cleanly as `legacy-optin-ignored`)* |
| **`df2-act-q`** | Fuses SiLU + Hadamard + `i8` quant (`gated_had_quant_i8g`) in DFlash2 drafters | **`-32 to -40 µs/step`** (`+0.4%` `c=1`), `6/6` bit-exact, `0 B` VRAM | Env: `RADIANCE_DF2_ACT_Q=0` |
| **`spechub-chain`** | Eliminates AQL barrier breaks around speculative coupling/verify ops | `6/6` bit-exact; composes with `DF2_ACT_Q` to sweep `c=1..8` (`+2.4%..+6.8%` `c=4`) | Env: `RADIANCE_SPECHUB_CHAIN=0` |
| **`aql-chain`** | Removes packet-processor barriers where the architecture plugin measured a gain (`pb.chain_pays`) | **`-10%` to `-31%`** decode step time (`0` scalar-cache violations) | Env: `RADIANCE_AQL_CHAIN=0` |
| **`ctx-coalesce`** & **`aql-host-epoch`** | Coalesces adjacent `Ctx::play_pass` ranges & skips redundant host epoch bumps on AQL queues | **`-17 to -23 µs/step`** `c=1`, `6/6` bit-exact | Env: `RADIANCE_CTX_COALESCE=0`<br>Env: `RADIANCE_AQL_HOST_EPOCH=0` |
| **`moe-iqr-rtb2`** & **`tier-throttle`** | Uses 2-tile `moe_iqr` decode on RDNA4 (`gfx12*`) & rate-limits steady-decode heat balance to every 2 steps | **`-28 to -30 µs/step`** `c=1`, `6/6` bit-exact | Env: `RADIANCE_MOE_IQR_RTB2=0`<br>Env: `RADIANCE_TIER_THROTTLE=0` |
| **`hc-wread`** | Fuses `hc_write + hc_read` on supported HC layers with CAST/HATS `wflush()` safety | **`-258 µs/step` (`c=4`) / `-266 µs/step` (`c=8`)** vs scalar unchained, `6/6` bit-exact | Env: `RADIANCE_HC_WREAD=0` (or `RADIANCE_HC_WRITE_READ=0`) |
| **Prefix Caching & Weight Prefetch** | Reuses shared KV prefixes and overlaps weight reads beside TP collectives | Massive multi-turn TTFT & TP decode wins | YAML: `no-prefix-cache: true`, `weight-prefetch: off` |
| **Multimodal Encoder LRU & Interleaving** | Caches `256 MiB` of encoded image/audio embeddings in RAM and interleaves up to `4` items / `4096` tokens per step | Eliminates redundant multi-turn image encoding & keeps concurrent decodes smooth | YAML: `mm-encoder-cache-mib: 0`, `mm-max-encoder-items-per-step: 0` |
| **TTC Safety Guardrails** *(when TTC enabled)* | Elastic branch clamping under load (`ttc-elastic: true`) + exact math majority early cancel (`ttc-early-cancel: true`) | Prevents OOM/overload and stops redundant math branches early | YAML: `ttc-elastic: false`, `ttc-early-cancel: false` |

---

## 2. Hardware / VRAM / TP / Model Auto-Policy Rules (`auto-model` / `auto-hw`)

Radiance Omni inspects your GPUs, VRAM, TP world size, P2P topology, and model container metadata once during startup (`Engine::declare()`) and applies these deterministic Wave-1 rules:

| Key (`/server_info`) | Source | Auto-Policy Rule | Trigger | Opt-Out Switch |
|---|---|---|---|---|
| **`num-speculative-tokens`**, **`draft-suffix`**, **`draft-suffix-max`** | `auto-model` | Automatically selects `num-speculative-tokens: 2`, `draft-suffix: on`, `draft-suffix-max: 6` unless the user explicitly configured drafting | `arch == qwen4exp` with serial MTP head (no DFlash2), non-deterministic/non-KLD/non-calib mode. Proven **`+10–14%` across `c=1..8`** and **`+39.6%` on file edits** with **`8/8` bit-exact greedy parity** (`max=6` avoids `M=8` tile tie-break). | `--draft-suffix off` or explicit `--num-speculative-tokens N` or `--no-omni-defaults` |
| **`hc-ta24`** | `auto-model` | Uses `ta=16` (`off`, 68 blocks / 64 CUs) on **BF16 HC** models; `ta=24` (`on`) only on **E4M3 HC** models | Automatic per-model HC weight dtype check (`!f8` vs `f8`). Prevents a proven **`-0.78%` `c=1` regression** on BF16 HC. | `RADIANCE_HC_TA24=0` or `=1` |
| **`df2-repl`** | `auto-hw` | Keeps DFlash2 sharded (`off`) on **`TP<=2`** (faster by **`+1.6%` `c=1` / `+4.6%` `c=4`** and **`-110 MiB/card`** VRAM vs replicated) | DFlash2 with `TP >= 2` | `RADIANCE_DF2_REPL=1` |
| **`control-vector`** *(on `.omni` v1.0)* | `auto-model` | Automatically activates the container's embedded default `.hats` profile when serving a `.omni` v1.0 file (`.rad` files stay `disabled`) | `.omni` v1.0 container with embedded default HATS section (`--no-omni-defaults` also suppresses auto-activation) | YAML: `control-vector: disabled` (or `off`) |
| **DFlash2 Block Drafter** *(Wave-2 staged)* | `base-default` | Loads bundled DFlash2 at its trained operating point (`draft-depth: fixed`, `spec-verify-budget: 0` in Wave-1). Adaptive depth `d=7` + `spec-verify-budget: 32` is staged cleanly for Wave-2 auto-promotion once the `T=0.0` + `T=0.6` composition gate (`C1`) completes; opt in explicitly today if desired. | Container carries `draft.architectures: DFlash2` | `num-speculative-tokens: 0` (off) or `3` (short block) |
| **Placement, P2P, Sharding & Memory** | `auto-hw` | `placement: auto`, `embedding-placement: ram`, `ngram-placement: auto`, `p2p: auto`, `shard-trunk: auto`, `shard-attn: auto`, `prefill-interleave: auto:1`, `mm-max-patches: auto`, `checkpoint-slots: auto`, card-nearest `pinned-numa-node` | Hardware + VRAM + container probe | Set any key explicitly in `radiance.yaml` |
| **VRAM-Pressure Advisory (Read-Only)** | `ADVISORY` | After `vram_budget_resolve` / `configure_kv`, if lossless `kv-cache-dtype: bf16` fits **`< 32,768` (`32K`) KV tokens**, logs a read-only `[omni-defaults] ADVISORY` suggesting `--kv-cache-dtype i8` — **never mutates your lossless default!** | Post-KV-budget capacity `< 32K` tokens with `bf16` KV | Pass `--kv-cache-dtype i8` explicitly if desired |

---

## 3. Strictly Opt-In Settings (Never Auto-Enabled)

These settings are intentionally **OFF by default** because they trade quality, speed, disk space, security posture, or model behavior. Enable them explicitly only when the trade-off fits your workload:

### A. Lossy / Numerical-Trade-Off Optimizations (Require Explicit Opt-In)

| Setting | Default | Upside When Enabled | Measured Cost / Trade-Off |
|---|---|---|---|
| `kv-cache-dtype: i8` *(or `i6r`, `i4r`)* | **`bf16`** (lossless) | **~2× KV token capacity** & lower long-context KV bandwidth | Slightly quantizes K/V (`int8` + `f16` scale per token/head); changes logits slightly. |
| `RADIANCE_HC_QUANT_E4M3=1` | **`0` (OFF)** | **`+14.0%..+14.9%` `c=1` `tok/s`**, `+8.3%..+13.4%` `c=4`, **`-300 MiB/card` VRAM** on BF16-HC Qwen4 | **LOSSY: `+4.19%` True-BF16 Mean KL** (`0.020928 → 0.021804`, up to `+12.37%` SQL & `+10.24%` prose). |
| `state-cache-dtype: f16sr` *(or `f16`)* | **`f32`** | **Halves GDN recurrent state VRAM** & checkpoint RAM (`qwen35_fp8` / `glm5next` only) | `f16` causes cumulative drift; `f16sr` eliminates bias via Philox SR but still uses FP16 mantissa (pending KLD gate). |
| `tp-wire: wht6` | **`exact`** | `2.4×` less PCIe all-reduce traffic on `TP=2` prefill chunks | Lossy 6-bit WHT / tiered int8 cross-rank sum. |
| `prefix-resume: nearest` / `checkpoint-dtype: bf16\|f16` / `tp-attn-split: rows` | `exact` / `f32` / `heads` | Faster multi-turn resume / `2×` checkpoint slots / faster TP prefill | Not bit-identical to cold `exact` / `f32` / `heads` runs. |

### B. High-Cost, Behavioral, Disk-Writing & Security Opt-Ins

| Setting | Default | Why It Stays Opt-In |
|---|---|---|
| `multilingual-guard: PATH` | **OFF** | Cuts spurious Hanzi leaks **`-81.8%` chars** (`0` flips on EN/Code/JSON/`zh-CN`), **but costs `-32.5%` `c=1` / `-10.9%` `c=4`** on `TP=2` due to synchronous host readback. |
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
[omni-defaults]   model    : qwen4exp (.rad, bf16-hc, drafter=serial-MTP d=3)
[omni-defaults]   active   : defer-think-grammar=on [default-on] (--no-defer-think-grammar)
[omni-defaults]              num-speculative-tokens=2 [auto-model] (--num-speculative-tokens 3)
[omni-defaults]              draft-suffix=on [auto-model] (--draft-suffix off)
[omni-defaults]              draft-suffix-max=6 [auto-model] (--draft-suffix-max 7)
[omni-defaults]              aql-chain=on [auto-hw] (RADIANCE_AQL_CHAIN=0)
[omni-defaults]              aql-host-epoch=on [default-on] (RADIANCE_AQL_HOST_EPOCH=0)
[omni-defaults]              spechub-chain=on [default-on] (RADIANCE_SPECHUB_CHAIN=0)
[omni-defaults]              ctx-coalesce=on [default-on] (RADIANCE_CTX_COALESCE=0)
[omni-defaults]              tier-throttle=on [default-on] (RADIANCE_TIER_THROTTLE=0)
[omni-defaults]              moe-iqr-rtb2=on [default-on] (RADIANCE_MOE_IQR_RTB2=0)
[omni-defaults]              hc-ta24=off [auto-model] (RADIANCE_HC_TA24=1)
[omni-defaults]              hc-wread=on [default-on] (RADIANCE_HC_WREAD=0)
[omni-defaults]   lossy    : kv-cache-dtype=bf16 [base-default], state-cache-dtype=f32 [base-default], hc-quant-e4m3=off [base-default], tp-wire=exact [base-default], multilingual-guard=off [base-default], spec-online-estimator=off [base-default], draft-depth-load=off [base-default]
[omni-defaults]   opt-outs : none
```

### 2. Live HTTP Inspection (`GET /server_info`)
Query `GET /server_info` and read the top-level `"resolved_defaults"` object (safe for both local admins and read-only dashboard viewers — strictly zero host filesystem paths or secrets):

```sh
curl -s http://localhost:8000/server_info | jq '.resolved_defaults'
```

Top-level fields under `"resolved_defaults"`:
- `"omni_policy_active"` — `true` unless disabled via `--no-omni-defaults`, `omni-defaults: false`, or `RADIANCE_OMNI_DEFAULTS=0`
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
- `"advisories"` — array of read-only `{ "key", "message" }` objects (for example, the `< 32K` `bf16` KV VRAM-pressure advisory)

---

## 5. Quick Opt-Out Recipes (`radiance.yaml` & CLI)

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

# Example 3: Revert a model to 100% stock upstream defaults
models:
  qwen4-stock:
    model: /srv/ai/models/rad/qwen4-35b-a3b-superquant-rco43-df2.rad
    tp: 2
    omni-defaults: false             # global Omni auto-defaults kill-switch
```

Equivalent CLI / environment switches:
- Per-feature opt-out: `--no-defer-think-grammar` (or `--defer-think-grammar false`), `--draft-suffix off`, `RADIANCE_DF2_ACT_Q=0`, `RADIANCE_SPECHUB_CHAIN=0`, `RADIANCE_AQL_CHAIN=0`, etc.
- Global kill-switch: `--no-omni-defaults`, `--omni-defaults false`, or `RADIANCE_OMNI_DEFAULTS=0`.
- Compile-time stock mode: `-DRAD_OMNI_ONLY=OFF`.
