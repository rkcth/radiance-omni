# Radiance Omni Smart Auto-Defaults (`OMNI-ONLY — DO NOT UPSTREAM`)

> **PERMANENT POLICY BANNER — `OMNI-ONLY — DO NOT UPSTREAM`**  
> **Commit Trailer:** `Omni-Only: true (do not upstream)`  
> Smart Auto-Defaults is a permanent **`rkcth/radiance-omni`** feature designed so you get **empirically pre-tested, fast, high-quality serving out of the box** without memorizing 200+ flags. Every auto-default is **deterministic** (zero profiling pauses), **transparently logged**, and **individually or globally reversible**. In Wave-2, KV cache quantization (`i8`) is promoted **strictly per verified model profile** (only after passing True-BF16 KLD + long-context NIAH verification); KV-sensitive models (`Inkling-2`) are explicitly pinned to lossless `bf16`, all untested/unknown models stay safely on lossless `bf16`, and all unverified lossy tweaks (`RADIANCE_HC_QUANT_E4M3=1`, `tp-wire: wht6`, `state-cache-dtype: f16sr`) remain strictly opt-in OFF. Building with `-DRAD_OMNI_ONLY=OFF` compiles 100% stock upstream behavior without modifying `abi/`.

---

## 30-Second Summary

1. **Empirically Pre-Tested Per-Model Policy (Never Guess, Never Blindly Enable Lossy Tweaks):**
   - **Verified Per-Model `i8` KV (`verified-i8`):** Only enabled automatically for models whose True-BF16 KLD delta and long-context retrieval (NIAH) have been empirically verified (currently **`qwen4exp` / Qwen4-35B-A3B**: `+0.000056 nats` / `+0.27%` True-BF16 KL, `36/36` `100%` 256K NIAH, `2.09M` KV on `2× R9700`). Automatically suppressed under `--deterministic`, KLD eval, calibration, and residual-capture modes.
   - **KV-Sensitive Pin (`pinned-bf16-sensitive`):** Models known to be sensitive to KV quantization (**`inkling2` / Inkling-2**) are explicitly pinned to lossless `bf16` and never receive `i8` auto-promotion or `i8` VRAM advisories.
   - **Untested / Unknown Models (`untested-safe-bf16`):** Stay safely on lossless `bf16` until empirically cleared on the per-model True-BF16 KLD matrix.
   - **Unverified Lossy & High-Cost Tweaks Stay Strictly Opt-In OFF:** `RADIANCE_HC_QUANT_E4M3=1` (`+4.19%` True-BF16 KL), `tp-wire: wht6`, `state-cache-dtype: f16sr`/`f16`, `--multilingual-guard`, `--draft-depth-load on`, and `--spec-online-estimator on` are **never** auto-enabled.
2. **Official Per-Model Sampling & Verified Drafter Defaults:**
   - Verified model profiles supply official recommended sampling defaults (`temperature`, `top_p`, `top_k`, `presence_penalty`) when neither the request, server CLI/YAML, nor `generation_config.json` specifies them. Passing `"temperature": 0.0` (or any explicit sampler parameter) in an API request **always wins** so greedy benchmarks and deterministic tool calls are 100% unaffected.
   - `qwen4exp` + **DFlash2** automatically selects **`num-speculative-tokens: 7`**, **`draft-depth: adaptive`**, **`draft-depth-load: off`** (never enables `draft-suffix` on block drafters). `qwen4exp` + **serial MTP** keeps Wave-1's proven **`num-speculative-tokens: 2`**, **`draft-suffix: on`**, **`draft-suffix-max: 6`**.
3. **Zero Breaking Changes & One-Key Global Kill-Switch:**
   - **Your explicit settings ALWAYS win** (per-request JSON, YAML `radiance.yaml`, `rad-yaml` / CLI flags, or environment variables).
   - **Legacy opt-ins matching an active default still work cleanly** with zero errors (`legacy-optin-ignored`) — e.g. `kv-cache-dtype: i8` on `qwen4exp`, `draft-depth: adaptive` on `qwen4exp` DFlash2, `defer-think-grammar: true`, or `RADIANCE_DF2_ACT_Q=1`.
   - **Global kill-switch:** Set `omni-defaults: false` in `radiance.yaml` (or `RADIANCE_OMNI_DEFAULTS=0` or `--no-omni-defaults`) to disable ALL Wave-1 + Wave-2 Omni auto-policies (reverting KV cache to `bf16`, sampling to engine base defaults, and drafting to stock base defaults).

> **Note on YAML vs CLI invocation:** In Radiance v2.x, the server binary starts from a YAML file (`radiance --config radiance.yaml`). YAML uses canonical keys (`omni-defaults: false`, `defer-think-grammar: false`, `kv-cache-dtype: bf16`, `draft-depth: fixed`, `temp: 0.6`, `top-p: 0.95`, `top-k: 20`, `presence-penalty: 0.0`). The `--no-omni-defaults`, `--no-defer-think-grammar`, and bare `--defer-think-grammar` switches are supported by `config_parse()` (tools and `rad-yaml`, which emits canonical YAML keys).

---

## Resolution Precedence

### Config & Policy Precedence (Highest → Lowest)
1. **Explicit User Opt-Out or Override** (`omni-defaults: false`, `kv-cache-dtype: bf16`, `draft-depth: fixed`, `num-speculative-tokens: 3`, `--no-*`, explicit env `=0`/`=1`) → `opt-out` / `user-override`
2. **Legacy Opt-In Matching Active Default** → accepted silently with zero errors → `legacy-optin-ignored`
3. **Omni Model / Hardware Auto-Policy** (verified per-model profile + deterministic hardware/kernel rules) → `default-on` / `auto-model` / `auto-hw`
4. **Base Default** (stock struct/runtime default) → `base-default`

### Per-Request Sampling Precedence (Highest → Lowest — 5 Tiers)
1. **API Request Parameter** (JSON `"temperature": 0.0`, `"top_p"`, `"top_k"`, `"presence_penalty"`, etc. on `/v1/chat/completions` and `/v1/completions`) — **ALWAYS wins**, including greedy `"temperature": 0.0`!
2. **Explicit Server Config** (`--temp` / `--top-p` / `--top-k` / `--min-p` / `--presence-penalty` in CLI/YAML, `--generation-config PATH`, or `<model>.generation.json` sidecar)
3. **HATS Per-Route Sampling** (`--hats-route-sampling auto|on|off`, default `on` when `omni-defaults: true` and a HATS CAST profile is loaded; opt out via `--hats-route-sampling off` or `--no-omni-defaults`):
   - First honors optional per-route `routes[i].sampling` (`{temperature, top_p, top_k, presence_penalty}`) in the `.hats` manifest (applies to both Qwen and non-Qwen models; strictly validated and 100% backward compatible with v1 `.hats` bundles).
   - Fallback built-in route-category table on **Qwen profiles** (`qwen4-35b-a3b`, `qwen35`/`qwen38`) when `.hats` omits per-route `sampling`: Coding/Math/Structured/Eval routes (`code_tech`, `math_reason`, `code_review`, `eval_verify`, `struct_extract`, `coding`, `math`, `neutral_strict`) → `T=0.6, top_p=0.95, top_k=20`; Prose/Creative/General Chat routes (`prose_creative`, `prose`, `creative`, `general_chat`, `chat`, `writing`, `humanities`) → `T=1.0, top_p=0.95, top_k=20`. Non-Qwen profiles (`gemma4`, `ripple`, `inkling2`, unknown) retain their maker defaults unless the `.hats` manifest explicitly specifies `routes[i].sampling`.
4. **Omni Per-Model Recommended Default** (official verified model profile sampling defaults, active when `omni-defaults: true` and no explicit CLI/YAML, `--generation-config`, or sidecar overrides sampling — supersedes passive container/checkpoint `generation.*` metadata)
5. **Passive Container/Checkpoint `generation.*` Metadata → Engine Base Default** (`temperature=1.0`, `top_p=1.0`, `top_k=0`, `min_p=0.0`, `presence_penalty=0.0`, used when `omni-defaults: false` or no model profile defines sampling)

---

## 1. Per-Model Verified Profile Matrix (Wave-2)

Profiles are matched deterministically from canonical container/checkpoint metadata (`meta.arch_id`, with non-path `meta.name` token fallback — **never** host filesystem paths).

| Model Family (`profile_id` / `arch_id`) | Default KV Cache | True-BF16 KLD Δ & Evidence | Default Sampling (`T / top_p / top_k`) | Default Drafter | Status |
|---|---|---|---|---|---|
| **Qwen4-35B-A3B**<br>(`qwen4-35b-a3b` / `qwen4exp`) | **`i8`** | **`+0.000056 nats` (`+0.27%`)** True-BF16 KL on Superquant RCO-4.3; **`36/36` (`100%`)** 256K NIAH; **`2.09M` KV** on `2× R9700` | `T=0.6`, `top_p=0.95`, `top_k=20`, `pres_pen=0.0` *(official coding default)* | **DFlash2:** `d=7` `adaptive`, `draft-depth-load=off` *(no `draft-suffix`)*<br>**Serial MTP:** `d=2` + `draft-suffix=on` (`max=6`) | **`verified-i8`** |
| **Inkling-2**<br>(`inkling2` / `inkling2`) | **`bf16`** *(pinned)* | Empirically KV-quant sensitive — explicitly pinned lossless `bf16` (never auto-switched to `i8`; no `i8` VRAM advisory) | `T=1.0` *(official `Inkling-2-Mini` `generation_config.json`)* | Stock drafter operating point (`draft-depth=fixed`) | **`pinned-bf16-sensitive`** |
| **Gemma 4**<br>(`gemma4` / `gemma4`) | **`bf16`** | Untested on True-BF16 KLD matrix — stays safe lossless `bf16` | `T=1.0`, `top_p=0.95`, `top_k=64` *(official `generation_config.json`)* | Stock drafter operating point | **`untested-safe-bf16`** |
| **Qwen3.5 / Qwen3.8**<br>(`qwen35` / `qwen35`, `qwen35moe`) | **`bf16`** | Untested on True-BF16 KLD matrix — stays safe lossless `bf16` | `T=0.6`, `top_p=0.95`, `top_k=20` *(official coding default)* | Stock drafter operating point | **`untested-safe-bf16`** |
| **Ripple (Ricursive)**<br>(`ripple` / `ricursive`) | **`bf16`** | Untested on True-BF16 KLD matrix — stays safe lossless `bf16` | `T=1.0`, `top_p=0.95` *(official `Ripple-65B-Preview` `generation_config.json`)* | Stock drafter operating point | **`untested-safe-bf16`** |
| **DeepSeek 4.1**<br>(`deepseek41` / `deepseek41`) | **`bf16`** | Untested on True-BF16 KLD matrix — stays safe lossless `bf16` | Container / engine base default | Stock drafter operating point | **`untested-safe-bf16`** |
| **GLM-5-Next**<br>(`glm5next` / `glm5next`) | **`bf16`** | Untested on True-BF16 KLD matrix — stays safe lossless `bf16` | Container / engine base default | Stock drafter operating point | **`untested-safe-bf16`** |
| **Any other / unknown model**<br>(`generic`) | **`bf16`** | Untested — stays safe lossless `bf16` | Container / engine base default | Stock drafter operating point | **`untested-safe-bf16`** |

> **Deterministic / KLD / Calibration / Capture Safety Gate:** Even for `verified-i8` profiles (`qwen4exp`), Radiance Omni **NEVER** auto-switches `kv-cache-dtype` to `i8` or auto-enables speculative drafting when `--deterministic`, `--kld-*`, `--calib-*`, or `RADIANCE_CVEC_CAPTURE_FILE` is active.

---

## 2. Tracked Lossless Kernel & Hardware Defaults (`default-on` / `auto-hw` in `/server_info`)

Every setting below appears in `/server_info["resolved_defaults"]["settings"]` when applicable to the active backend, loaded kernel library, and model, has **0.000000 True-BF16 KL drift**, and has verified bit-exact (or mathematically exact) output parity.

| `/server_info` Key | Source | What It Does | Proven Gain | How to Opt Out |
|---|---|---|---|---|
| **`defer-think-grammar`** | `default-on` | Skips GBNF mask walks while a reasoning model is inside `<think>...</think>`, activating immediately on the first answer token *(base default ON; matches `-DRAD_OMNI_ONLY=OFF`)* | **`-87.0%` GBNF mask fills**, `0` walks in `<think>`, `100%` valid JSON, `6/6` bit-exact | YAML: `defer-think-grammar: false`<br>CLI: `--no-defer-think-grammar` |
| **`aql-chain`** | `auto-hw` | Removes packet-processor barriers on AQL queues where the architecture plugin measured a gain (`pb.chain_pays`) | **`-10%` to `-31%`** decode step time (`0` scalar-cache violations) | Env: `RADIANCE_AQL_CHAIN=0` *(exact `"0"`)* |
| **`aql-host-epoch`** | `default-on` | Skips redundant host epoch bumps on AQL queues *(AQL backend)* | **`-10 to -16 µs/step`** `c=1`, `6/6` bit-exact | Env: `RADIANCE_AQL_HOST_EPOCH=0` *(exact `"0"`)* |
| **`ctx-coalesce`** | `default-on` | Coalesces adjacent `Ctx::play_pass` replay ranges | **`-7 µs/step`** `c=1`, `6/6` bit-exact | Env: `RADIANCE_CTX_COALESCE=0` *(exact `"0"`)* |
| **`tier-throttle`** | `default-on` | Rate-limits steady-decode heat balance to every 2 steps | **`-13 to -15 µs/step`** `c=1`, `6/6` bit-exact | Env: `RADIANCE_TIER_THROTTLE=0` *(`atoi == 0` disables)* |
| **`spechub-chain`** | `default-on` | Eliminates AQL barrier breaks around device `spechub` coupling/verify ops *(active when AQL chaining + device `spechub` + coupled drafting + active speculation are enabled)* | `6/6` bit-exact; composes with `DF2_ACT_Q` (`+2.4%..+6.8%` `c=4`) | Env: `RADIANCE_SPECHUB_CHAIN=0` *(exact `"0"`)* |
| **`moe-iqr-rtb2`** | `default-on` | Uses 2-tile `moe_iqr` decode on RDNA4 (`gfx12*`) + AQL for IQR-trellis MoE models | **`-15 µs/step`** `c=1`, `6/6` bit-exact | Env: `RADIANCE_MOE_IQR_RTB2=0` *(exact `"0"`)* |
| **`df2-act-q`** | `default-on` | Fuses SiLU + Hadamard + `i8` quant (`gated_had_quant_i8g`) in active rotated-int8 / IQR-trellis (`W8h`) DFlash2 drafters | **`-32 to -40 µs/step`** (`+0.4%` `c=1`), `6/6` bit-exact, `0 B` VRAM | Env: `RADIANCE_DF2_ACT_Q=0` *(exact `"0"`)* |
| **`hc-wread`** | `default-on` | Fuses `hc_write + hc_read` on RDNA4 E4M3 HC layers along non-AR paths (`TP=1`, etc.; preempted by `ar_hc_write` at `TP=2` and exact `TP=4`; CAST/HATS `wflush()` safe) | **`-258 µs/step` (`c=4`) / `-266 µs/step` (`c=8`)**, `6/6` bit-exact | Env: `RADIANCE_HC_WREAD=0` or `RADIANCE_HC_WRITE_READ=0` |
| **`bf16-hc-mode`** | `default-on` (`wmma`) | Runs chained 100% lossless BF16 HyperConn WMMA Form G / Form S / Kernel B3 on RDNA4 + AQL BF16-HC models (`0` VGPR spills) | **`+14.6%..+21.4%` `c=1`** (`364.8 tok/s`), **`0.000000` True-BF16 KL** | Env: `RADIANCE_BF16_HC_MODE=off` *(or `scalar`)* |
| **`bf16-hc-wread`** | `default-on` (`rows>8`) | Fuses BF16 `hc_write + hc_read` via WMMA Form S-WR for `rows > 8` along non-AR paths (`rows <= 8` uses hot-L2 chained `hc_write_kernel` + Form G WMMA; CAST/HATS safe) | **`+4.7%..+14.0%` `TP=1 c=4`** (`523.4 tok/s`) with **`244.7 tok/s` `TP=1 c=1`** | Env: `RADIANCE_BF16_HC_WREAD=0` *(or `RADIANCE_HC_WREAD=0`)* |
| **`gemm-multi`** | `default-on` | Uses chained `gemm_nt_q_multi` (`M <= 16`) for attention Q/K/V and DFlash2 projections on AQL | Saves **35 launches/step** (`-601 µs/step` `d=7 c=8`), bit-exact | Env: `RADIANCE_GEMM_MULTI=0` *(exact `"0"`)* |
| **`dflash-conv-fused`** | `default-on` | Fuses DFlash2 `dflash_conv_had_quant_i8g` + vectorized `dflash_conv_add_rmsnorm` on AQL | **`-50..-250 µs/step`** composed on DFlash2, `0` VGPR spills, bit-exact | Env: `RADIANCE_DFLASH_CONV_FUSED=0` *(exact `"0"`)* |
| **`tail-identity`** | `default-on` | Bypasses tail `gather_rows` via exact `rad_batch_out_ids_identity()` + sparse `output_hc` on `qwen4exp` | **`-4.0%` 8K prefill TTFT** (`+4.2%` prefill tok/s), bit-exact | Env: `RADIANCE_TAIL_IDENTITY=0` *(exact `"0"`)* |
| **`qsa-fused-tail`** | `default-on` | Guarded chained `qsa_work_bkey_tail` on `qwen4exp` AQL with automatic `ckpt_cut` / tree-verify fallback | **`+2.3%` `c=1` / `+13.7%` `c=4` 4K QSA**, `4/4` bit-exact | Env: `RADIANCE_QSA_FUSED_TAIL=0` *(exact `"0"`)* |
| **`bw-pdl`** *(Wave-2)* | `default-on` | Enables NVIDIA Hopper/Blackwell Programmatic Dependent Launch (`PDL`) on CUDA `sm_90+` when a PDL-capable `libbw` kernel plugin is loaded | Overlaps tail/prologue launches on `sm_90+`, bit-exact | Env: `RADIANCE_BW_PDL=0` *(case-insensitive bool)* |
| **`bw-kv-raw8`** *(Wave-2)* | `base-default` (`off`) | Opt-in raw 8-bit KV SMEM staging (`i8`/`fp8` KV on CUDA `sm_90+` when a raw8-capable `libbw` plugin is loaded, halving `sK + sV_T` SMEM `2.0×`) | Opt-in pending live Blackwell A/B; bit-exact | Opt in: `RADIANCE_BW_KV_RAW8=1` *(case-insensitive bool)* |
| **`mlguard-gpu`** *(Wave-2)* | `default-on` *(when `--multilingual-guard` active)* | Runs zero-sync GPU multilingual guard (`sample_mguard_gate` + `sample_mguard_apply`), eliminating host readback sync when `--multilingual-guard` is enabled | Preserves issue-ahead pipelining when guard is active | Env: `RADIANCE_MLGUARD_GPU=0` *(exact `"0"`, CPU fallback)* |

---

## 3. Model & Hardware Auto-Policy Rules (`auto-model` / `auto-hw`)

| `/server_info` Key | Source | Auto-Policy Rule | Trigger | Opt-Out Switch |
|---|---|---|---|---|
| **`kv-cache-dtype`** | `auto-model` | Promotes `kv-cache-dtype: i8` **only** for `verified-i8` profiles (`qwen4exp`); pins lossless `bf16` for `pinned-bf16-sensitive` (`inkling2`); keeps `bf16` for all untested models | Matched verified profile in non-deterministic, non-KLD, non-calib, non-capture mode | YAML: `kv-cache-dtype: bf16` (or `omni-defaults: false`) |
| **`num-speculative-tokens`**, **`draft-depth`**, **`draft-coupling`** *(Qwen4 DFlash2 — Wave-2)* | `auto-model` | Automatically selects `num-speculative-tokens: 7`, `draft-depth: adaptive`, `draft-coupling: on`, and keeps `draft-depth-load: off` (never sets `draft-suffix` on block drafters) unless user configured drafting explicitly | `arch == qwen4exp` with DFlash2 + coupled DFlash2 ops, non-deterministic/non-KLD/non-calib/non-capture mode | YAML: `draft-depth: fixed`, explicit `num-speculative-tokens: N`, or `omni-defaults: false` |
| **`num-speculative-tokens`**, **`draft-suffix`**, **`draft-suffix-max`** *(Qwen4 Serial MTP — Wave-1)* | `auto-model` | Automatically selects `num-speculative-tokens: 2`, `draft-suffix: on`, `draft-suffix-max: 6` unless user explicitly configured any drafting knob | `arch == qwen4exp` with serial MTP head (no DFlash2), non-deterministic/non-KLD/non-calib/non-capture mode | YAML: `draft-suffix: off`, explicit `num-speculative-tokens: N`, or `omni-defaults: false` |
| **`default-temperature`**, **`default-top-p`**, **`default-top-k`**, **`default-presence-penalty`** *(Wave-2)* | `auto-model` | Supplies official per-model recommended sampling defaults when no per-request JSON, CLI/YAML override, or `generation_config.json` specifies them | Matched model profile with verified official sampling config | Per-request JSON (`"temperature": 0.0`, etc.), CLI/YAML `--temp`/`--top-p`/`--top-k`, or `omni-defaults: false` |
| **`hc-ta24`** | `auto-model` | Uses `ta=16` (`off`) on **BF16 HC** models; `ta=24` (`on`) only on **E4M3 HC** models | RDNA4 (`gfx12*`) + AQL + multi-stream HC model with known HC weight dtype | `RADIANCE_HC_TA24=0\|1` |
| **`df2-repl`** | `auto-hw` | Keeps DFlash2 sharded (`off`) on **`TP<=2`** (`+1.6%` `c=1` / `+4.6%` `c=4`, `-110 MiB/card`) | `arch == qwen4exp` with DFlash2 and `TP >= 2` | `RADIANCE_DF2_REPL=1` *(exact `"1"`)* |
| **`control-vector`** *(on `.omni` v1.0)* | `auto-model` | Automatically activates the container's embedded default `.hats` profile when serving `.omni` v1.0 | `.omni` v1.0 container with embedded default HATS section | YAML: `control-vector: disabled` or `omni-defaults: false` |
| **`hats-route-sampling`** *(OMNI-ONLY)* | `auto-model` | Adapts unset per-request sampling (`temperature`, `top_p`, `top_k`, `presence_penalty`) to the latched prefill HATS route (manifest `routes[i].sampling` first, then built-in Qwen coding `T=0.6` / prose `T=1.0` table; non-Qwen preserves maker defaults unless manifest specifies); user API & CLI/`--generation-config` always win | `omni-defaults: true` and active HATS CAST profile | CLI/YAML: `--hats-route-sampling off` / `hats-route-sampling: off` (or `omni-defaults: false`) |
| **`hats-tools-neutral`** *(OMNI-ONLY)* | `base-default` (`off`, strictly opt-in) | Strictly opt-in (`default: off`, `auto` resolves to `off`) so real-world agent harnesses always keep full HATS CAST steering and per-route sampling alongside caller tools (while Guard 2 fence suspension protects `<tool_call>`/code blocks). Explicit `--hats-tools-neutral on` neutralizes CAST task-steering experts on client `tools` / tool-history turns while preserving `auto_refusal` | Explicit CLI/YAML `--hats-tools-neutral on` / `hats-tools-neutral: on` only | CLI/YAML: `--hats-tools-neutral on` (opt-in) / `--hats-tools-neutral off` (default) |
| **`checkpoint-interval`** *(Wave-3)* | `base-default` (`2048`) | Keeps stock **`2048`** tokens so prefill runs at full `2048`-token chunks (never clamps prefill below default `max-num-batched-tokens` (`2048`); `msg-boundary-ckpt` already snapshots every exact turn boundary) | Always kept at `2048` unless user passes `--checkpoint-interval N` | CLI/YAML: `--checkpoint-interval <N>` |
| **`prefix-resume`** *(Wave-3)* | `default-on` | Sets **`nearest`** resume (deepest cached snapshot instead of cold-chunk grid); stays **`exact`** under `--deterministic`, KLD, calib, and capture | `omni-defaults: true` in non-deterministic, non-KLD, non-calib, non-capture, prefix-cache-enabled mode | YAML: `prefix-resume: exact` (or `omni-defaults: false`) |
| **`msg-boundary-ckpt`** *(Wave-3)* | `default-on` | Snapshots linear state at chat message boundaries (`on`) for exact multi-turn & tool-loop cache hits | `omni-defaults: true` in non-deterministic, non-KLD, non-calib, non-capture, prefix-cache-enabled mode | YAML: `msg-boundary-ckpt: off` (or `omni-defaults: false`) |
| **`checkpoint-draft-window`** *(Wave-3)* | `auto-model` | Preserves block-drafter (DFlash2) sliding-window KV in checkpoint slots (`~5 MiB/slot`) so prefix hits avoid draft refill | Active block drafter + `checkpoint-interval > 0` + `>= 8 GiB` available host RAM | YAML: `checkpoint-draft-window: false` / CLI: `--no-checkpoint-draft-window` |
| **`prefix-cache-mib`** *(Wave-3)* | `auto-hw` | Dynamically sized from **usable System RAM** (after cgroup/OS/fleet `host_margin` & host pools): solo **`4096 MiB`** (`>= 48 GiB`), **`2048 MiB`** (`>= 24 GiB`), **`1024 MiB`** (`>= 16 GiB`), **`512 MiB`** (`>= 10 GiB`), **`0`** (`< 10 GiB`); automatically halved & capped at `2048 MiB` when **co-resident or fleet-managed** so sibling models retain host headroom | Usable host RAM `>= 10 GiB` (solo) / `>= 16 GiB` (co-resident) and `kv-resident: 0` | YAML: `prefix-cache-mib: 0` (or `omni-defaults: false`) |
| **`ngram-placement`** *(Wave-3)* | `auto-model` | Defaults **`disk`** on all `qwen4exp` tiers (`16 GB`, `32 GB`, `2× 32 GB`, co-resident, and `64–96 GB+`): keeps the lossless BF16 PLE n-gram table (`40–47.7 GiB`) on NVMe/disk for **`0 B` VRAM**, **`0 B` pinned host RAM**, and **instant boot** (vs. `~90s` load + `40–48 GiB` System RAM burn for `ram`, which offers near-zero speed benefit on NVMe SSDs), with automatic fallback to `auto` (`vram` → `ram`) if no host n-gram gather plugin is loaded. **Docker note:** pass `--security-opt seccomp=unconfined` so `ngram-placement: disk` uses `io_uring` at full speed instead of falling back to synchronous `pread()` (see [`docs/DOCKER.md`](DOCKER.md)) | `arch == qwen4exp` and `omni-defaults: true` | YAML: `ngram-placement: auto` (or `ram` on slow HDDs/SATA SSDs, or `vram`) |
| **`cognitive-softshield`** *(Wave-3)* | `auto-model` *(when CAST `.hats` active on Qwen4)* | Automatically discovers bundled `$RADIANCE_HOME/vectors/qwen4_cognitive_softshield_v1.bin` on `Qwen4-35B-A3B` when CAST `.hats` is active (or via `--cognitive-softshield auto`). `0%` overhead when CAST is inactive; never leaks path | `Qwen4-35B-A3B` (`qwen4exp`, `n_embd=2048, n_layers=40`) with active CAST `.hats` and `omni-defaults: true` | YAML: `cognitive-softshield: off` (or `omni-defaults: false`) |
| **`advisories[]`** (`key: "kv-cache-dtype"`) | `ADVISORY` | After `configure_kv()`, if an **untested** model running lossless `bf16` KV fits `< 32,768` tokens AND `< max-model-len`, logs a read-only advisory suggesting `--kv-cache-dtype i8` *(never fires when `i8` is already active or on `pinned-bf16-sensitive` models like Inkling-2!)* | Post-KV-budget shortfall on untested `bf16` model | Pass `kv-cache-dtype: i8` explicitly or `omni-defaults: false` |

---

## 4. Strictly Opt-In Settings (Never Auto-Enabled)

### A. Unverified Lossy / Numerical-Trade-Off Optimizations (Require Explicit Opt-In)

| Setting | Default | Upside When Enabled | Measured Cost / Trade-Off |
|---|---|---|---|
| `kv-cache-dtype: i8` *(on untested or KV-sensitive models)* | **`bf16`** (lossless) | **~2× KV token capacity** & lower long-context KV bandwidth | Unverified KLD on untested models; Inkling-2 is empirically KV-sensitive. Only `verified-i8` profiles (`qwen4exp`) promote `i8` automatically. |
| `kv-cache-dtype: i6r\|i4r\|fp8` | **`bf16`** *(or `i8` on `verified-i8`)* | Higher KV compression | Higher numerical distortion — always explicit opt-in. |
| `RADIANCE_HC_QUANT_E4M3=1` *(exact `"1"`)* | **`0` (OFF)** | **`+14.0%..+14.9%` `c=1`**, **`-300 MiB/card` VRAM** on BF16-HC Qwen4 | **LOSSY: `+4.19%` True-BF16 Mean KL** (`0.020928 → 0.021804`). Never default ON. |
| `state-cache-dtype: f16sr` *(or `f16`)* | **`f32`** | **Halves GDN recurrent state VRAM** & checkpoint RAM | Pending True-BF16 KLD verification; stays strictly opt-in. |
| `tp-wire: wht6` | **`exact`** | `2.4×` less PCIe all-reduce traffic on `TP=2` prefill chunks | Lossy 6-bit WHT / tiered int8 cross-rank sum. |
| `prefix-resume: nearest` *(override: `exact`)* / `checkpoint-dtype: bf16\|f16` / `tp-attn-split: rows` | `nearest` *(Wave-3; `exact` in `--deterministic`)* / `f32` / `heads` | Faster multi-turn resume / `2×` checkpoint slots / faster TP prefill | `prefix-resume: nearest` is auto-enabled in interactive serving and automatically reverted to `exact` under `--deterministic`, KLD, calib, and capture modes; `checkpoint-dtype` and `tp-attn-split` remain strictly opt-in. |

### B. High-Cost, Behavioral, Disk-Writing & Security Opt-Ins

| Setting | Default | Why It Stays Opt-In |
|---|---|---|
| `multilingual-guard: auto\|PATH` | **OFF** | Behavioral script-leak guard (opt in with `multilingual-guard: auto` for bundled Qwen4-35B-A3B `v2b` guard, or an explicit `.bin` path); `/server_info` reports only `"on"` / `"off"` (never `PATH`). When enabled on a supported GPU backend, `mlguard-gpu` automatically uses the zero-sync GPU path unless `RADIANCE_MLGUARD_GPU=0`. |
| `cognitive-softshield: auto\|PATH\|off` | **Auto on Qwen4 CAST `.hats`** *(OFF elsewhere)* | On-policy 4-head cognitive-state soft-shield (`Q4CS0001`). Auto-discovered from `$RADIANCE_HOME/vectors/qwen4_cognitive_softshield_v1.bin` for `Qwen4-35B-A3B` when CAST `.hats` is active (`cognitive-softshield: off` opts out; `0%` overhead when off; never leaks `PATH`). |
| `loop-breaker: on\|c1` | **OFF** | Opt-in pure-CPU `<think>`-scoped C1+C2 loop-breaker (`0%` overhead when off). |
| `grammar-jump-forward: on` | **OFF** | Opt-in lossless token-level grammar-as-drafter jump-forward (`0%` overhead when off). |
| `draft-depth-load: on` / `spec-online-estimator: on` | **OFF** | Proven `T=0.6` regressions (`-9%..-11%` `c=2..8` for `draft-depth-load`; `-8.8%/-15.1%` `c=1..2` for `spec-online-estimator`). |
| `spec-verify-budget: N` | **`0` (OFF)** | Opt-in verify token cap; stays `0` unless explicitly configured. |
| `prefix-cache-save: FILE` & `expert-residency-save: FILE` | **OFF** | Writes persistent files to disk on shutdown — requires explicit operator path. |
| `dashboard-readonly-remote: true` | **OFF** | Security exposure must always be explicit. |

---

## 5. Inspecting Active Auto-Defaults at Runtime

### 1. Startup Log (`[omni-defaults]`)
```text
[omni-defaults] policy=active (opt out globally: --no-omni-defaults | docs/OMNI_DEFAULTS.md)
[omni-defaults]   hardware : gfx1201 x2 (31.86 GiB/card, TP=2, P2P=on, host_avail=112.4 GiB)
[omni-defaults]   model    : qwen4exp (.rad, bf16-hc, drafter=DFlash2 d=7)
[omni-defaults]   profile  : qwen4-35b-a3b (kv=i8 [verified-i8], sampling: T=0.6, top_p=0.95, top_k=20, pres_pen=0)
[omni-defaults]   active   : defer-think-grammar=on [default-on] (--no-defer-think-grammar)
[omni-defaults]              kv-cache-dtype=i8 [auto-model] (--kv-cache-dtype bf16)
[omni-defaults]              num-speculative-tokens=7 [auto-model] (--num-speculative-tokens 0)
[omni-defaults]              draft-depth=adaptive [auto-model] (--draft-depth fixed)
[omni-defaults]              draft-coupling=on [auto-model] (--draft-depth fixed)
[omni-defaults]              default-temperature=0.6 [auto-model] (--temp 1)
[omni-defaults]              default-top-p=0.95 [auto-model] (--top-p 1)
[omni-defaults]              default-top-k=20 [auto-model] (--top-k 0)
[omni-defaults]              default-presence-penalty=0 [auto-model] (--presence-penalty 0)
...
[omni-defaults]   lossy    : state-cache-dtype=f32 [base-default], hc-quant-e4m3=off [base-default], tp-wire=exact [base-default], multilingual-guard=off [base-default], spec-online-estimator=off [base-default], draft-depth-load=off [base-default], cognitive-softshield=off [base-default], loop-breaker=off [base-default]
[omni-defaults]   opt-outs : none
```

### 2. Live HTTP Inspection (`GET /server_info`)
```sh
curl -s http://localhost:8000/server_info | jq '.resolved_defaults'
```

Top-level fields under `"resolved_defaults"` (strictly zero host filesystem paths or secrets):
- `"omni_policy_active"` — `true` unless disabled via `omni-defaults: false`, `RADIANCE_OMNI_DEFAULTS=0`, or `--no-omni-defaults`
- `"master_opt_out"` — `"--no-omni-defaults"`
- `"context"` — `{ "gpu_arch", "device_backend", "tp", "p2p", "min_card_vram_mib", "model_arch", "drafter", "container_kind" }`
- `"model_profile"` — `{ "matched", "id", "display_name", "kv_test_status", "kv_cache_dtype", "kv_evidence", "sampling_defaults", "sampling_evidence" }`
- `"settings"` — map of canonical setting key → `{ "value", "base", "source", "opt_out", "reason" }`
- `"advisories"` — array of read-only `{ "key", "message" }` objects

---

## 6. Quick Opt-Out & Override Recipes

```yaml
# Example 1: Opt out of verified i8 KV cache on Qwen4 (keep all other Omni defaults)
models:
  qwen4-bf16:
    model: /srv/ai/models/rad/keptn-qwen4-35b-a3b-ktq-v1-m464-dflash2.rad
    tp: 2
    kv-cache-dtype: bf16             # explicit opt-out -> source: "opt-out"

# Example 2: Pin fixed DFlash2 depth (or custom depth d=3) on Qwen4
models:
  qwen4-fixed:
    model: /srv/ai/models/rad/keptn-qwen4-35b-a3b-ktq-v1-m464-dflash2.rad
    tp: 2
    draft-depth: fixed               # explicit opt-out -> source: "opt-out"
    # num-speculative-tokens: 3      # or pin custom depth -> source: "user-override"

# Example 3: Override server default sampling (per-request JSON still overrides this!)
models:
  qwen4-creative:
    model: /srv/ai/models/rad/keptn-qwen4-35b-a3b-ktq-v1-m464-dflash2.rad
    tp: 2
    temp: 1.0
    top-p: 0.95
    top-k: 20

# Example 4: Disable ALL Wave-1 + Wave-2 Omni auto-policies (stock upstream behavior)
models:
  qwen4-stock:
    model: /srv/ai/models/rad/keptn-qwen4-35b-a3b-ktq-v1-m464-dflash2.rad
    tp: 2
    omni-defaults: false             # reverts KV->bf16, sampling->base, drafting->base
```

Per-request greedy override example (always overrides server & model-profile sampling):
```json
{
  "model": "qwen4",
  "messages": [{"role": "user", "content": "Return exact JSON"}],
  "temperature": 0.0
}
```

Equivalent environment / build switches:
- Global policy kill-switch: `RADIANCE_OMNI_DEFAULTS=0`, YAML `omni-defaults: false`, or CLI `--no-omni-defaults`.
- Kernel/backend toggles: `RADIANCE_BW_PDL=0`, `RADIANCE_BW_KV_RAW8=1`, `RADIANCE_MLGUARD_GPU=0`, `RADIANCE_DF2_ACT_Q=0`, `RADIANCE_AQL_CHAIN=0`, etc.
- Compile-time stock upstream build: `-DRAD_OMNI_ONLY=OFF`.
