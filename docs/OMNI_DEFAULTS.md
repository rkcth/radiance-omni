# Automatic defaults (OMNI-ONLY)

> **OMNI-ONLY: DO NOT UPSTREAM**
> Commit trailer: `Omni-Only: true (do not upstream)`

Radiance has more than 200 flags. Radiance Omni sets many of them for you, from the model and the hardware. The rules are deterministic: the engine does not stop to profile. It logs each value that it sets, and you can turn each one off, or all of them at once.

To turn everything off, use one of these:

- `omni-defaults: false` in `radiance.yaml`
- `--no-omni-defaults`
- `RADIANCE_OMNI_DEFAULTS=0`

The KV cache then returns to `bf16`, and sampling and drafting return to the engine's base defaults. A build with `-DRAD_OMNI_ONLY=OFF` compiles the stock upstream behaviour and does not change `abi/`.

---

## Summary

**Your settings always win.** This applies to request JSON, `radiance.yaml`, CLI flags and environment variables. If you set a value that is already the default, the engine accepts it without an error (`legacy-optin-ignored`). Examples are `draft-depth: adaptive` on `qwen4exp` with DFlash2, `defer-think-grammar: true` and `RADIANCE_DF2_ACT_Q=1`.

**KV cache.** The engine uses a compressed KV type only on models that passed tests against true BF16 (KLD) and long-context retrieval tests (NIAH). `inkling2` is sensitive to KV compression, so it is pinned to lossless `bf16`. Untested and unknown models also stay on `bf16`.

**Sampling.** If the request, the server config and `generation_config.json` set no value, the engine uses the official values for the model. An explicit value in a request always wins, including `"temperature": 0.0`, so greedy benchmarks and deterministic tool calls do not change.

**Drafting on `qwen4exp`:**

| Drafter | Defaults |
|---|---|
| DFlash2 | `num-speculative-tokens: 7`, `draft-depth: adaptive`, `draft-depth-load: off`. Never `draft-suffix`, because DFlash2 is a block drafter |
| Serial MTP | `num-speculative-tokens: 2`, `draft-suffix: on`, `draft-suffix-max: 6` |

**Never on by default.** These settings lose precision, cost speed or change behaviour: `RADIANCE_HC_QUANT_E4M3=1` (+4.19% true-BF16 KL), `tp-wire: wht6`, `state-cache-dtype: f16sr` or `f16`, `--multilingual-guard`, `--draft-depth-load on` and `--spec-online-estimator on`. See [section 4](#4-settings-that-are-never-on-by-default).

**YAML and CLI names.** With `radiance --config radiance.yaml`, use the YAML keys: `omni-defaults: false`, `defer-think-grammar: false`, `kv-cache-dtype: bf16`, `draft-depth: fixed`, `temp: 0.6`, `top-p: 0.95`, `top-k: 20`, `presence-penalty: 0.0`. `config_parse()` accepts the switches `--no-omni-defaults`, `--no-defer-think-grammar` and `--defer-think-grammar`. The tools and `rad-yaml` use it, and `rad-yaml` writes the YAML keys.

---

## Which value wins

### Configuration, highest first

1. Your setting or opt-out: `omni-defaults: false`, `kv-cache-dtype: bf16`, `draft-depth: fixed`, `num-speculative-tokens: 3`, `--no-*`, or an environment variable with `=0` or `=1`. `/server_info` shows `opt-out` or `user-override`.
2. Your setting, when it equals the active default. `/server_info` shows `legacy-optin-ignored`.
3. The Omni rule for the model or hardware. `/server_info` shows `default-on`, `auto-model` or `auto-hw`.
4. The stock default. `/server_info` shows `base-default`.

### Sampling for each request, highest first

1. **The request.** For example `"temperature": 0.0`, `"top_p"`, `"top_k"` or `"presence_penalty"`, on `/v1/chat/completions` and `/v1/completions`.
2. **The server config.** `--temp`, `--top-p`, `--top-k`, `--min-p`, `--presence-penalty`, `--generation-config PATH` or a `<model>.generation.json` file beside the model.
3. **The HATS route** (`--hats-route-sampling auto|on|off`). It is on when `omni-defaults: true` and a HATS CAST profile is loaded. See below.
4. **The Omni value for the model** (section 1). It replaces the `generation.*` metadata in the container or checkpoint.
5. **The `generation.*` metadata**, then the engine's base values (`temperature=1.0`, `top_p=1.0`, `top_k=0`, `min_p=0.0`, `presence_penalty=0.0`). These apply when `omni-defaults: false`, or when the model has no sampling values in section 1.

For the HATS route, the engine first reads `routes[i].sampling` (`{temperature, top_p, top_k, presence_penalty}`) in the `.hats` manifest. This works for every model. The engine validates the values, and v1 `.hats` bundles still work.

If the manifest has no values, Qwen models (`qwen4-35b-a3b`, `qwen35`/`qwen38`) use this table. Other models (`gemma4`, `ripple`, `inkling2`, unknown) keep the maker's values.

| Routes | Values |
|---|---|
| `code_tech`, `math_reason`, `code_review`, `eval_verify`, `struct_extract`, `coding`, `math`, `neutral_strict` | `T=0.6, top_p=0.95, top_k=20` |
| `prose_creative`, `prose`, `creative`, `general_chat`, `chat`, `writing`, `humanities` | `T=1.0, top_p=0.95, top_k=20` |

---

## 1. Defaults for each model

The engine matches a model by the metadata in its container or checkpoint (`meta.arch_id`, then tokens in `meta.name`). It never uses the file path.

| Model (`profile_id` / `arch_id`) | KV cache | Evidence | Sampling | Drafter | Status |
|---|---|---|---|---|---|
| Qwen4-35B-A3B (`qwen4-35b-a3b` / `qwen4exp`) | `i6-4r`, or `i4r` when VRAM is tight | RDNA4, Blackwell and Ada: 0.000280 KLD on `sm_120`, 6/6 128K NIAH | `T=0.6`, `top_p=0.95`, `top_k=20`, `presence_penalty=0.0` | DFlash2: `d=7` `adaptive`, `draft-depth-load=off`<br>Serial MTP: `d=2`, `draft-suffix=on` (`max=6`) | `verified-i6-4r` |
| Qwen3.8-Flash-Next (`qwen3.8-flash-next` / `qwen4exp`) | `i6r` on AMD RDNA4 | 1K KL 0.0129 (`i8`: 0.0210), 98.1% Top-1, 12/12 RULER, 19/20 Dev20 | `T=0.6`, `top_p=0.95`, `top_k=20`, `presence_penalty=0.0` | Same as Qwen4-35B-A3B | `verified-i6r` |
| Qwen3.8-27B (`qwen3.8-27b` / `qwen35`) | `i6-4r`, or `i4r` when VRAM is tight | 0.000048 / 0.000042 KLD on RDNA4, 0.000061 on `sm_120`, 6/6 NIAH, 104/120 vs 103/120 Dev | `T=0.6`, `top_p=0.95`, `top_k=20` | Stock | `verified-i6-4r` |
| Other dense Qwen3.5 / Qwen3.8 (`qwen35` / `qwen35`) | `i8` | Generic Qwen3.5/3.8 dense geometry | `T=0.6`, `top_p=0.95`, `top_k=20` | Stock | `verified-i8` |
| Qwen3.5 MoE (`qwen35moe` / `qwen35moe`) | `bf16` | Not tested | `T=0.6`, `top_p=0.95`, `top_k=20` | Stock | `untested-safe-bf16` |
| Muse Glimmer 1.5 (`museglimmer-1.5` / `museglimmer`, `museglimmer_ktq`) | `i6-4r` on AMD RDNA4, `i6r` on NVIDIA | `i6-4r`: 219K context on 16 GB, 290/320 (tie). `i6r`: 0.0131 KLD, 6/6 NIAH, 270K context | `T=1.0`, `top_p=1.0`, `min_p=0.005` | DFlash2: `draft-coupling=on`, `draft-verify=block` (+15.0% overall, +17.5% code) | `verified-i6-4r` |
| NemoChonk (`nemochonk` / `mistrallarge5`, `nemochonk_ktq`) | `fp8` | 18/18 RULER (`bf16`: 17/18), 20/20 Disjoint Dev, 100% Top-1 at 1K | `T=1.0`, `top_p=1.0`, `min_p=0.005` | Causal DFlash2 with block verify. All-VRAM: adaptive `d ∈ {3,5,7}`. `ExpertTiered`: fixed `d=3` | `verified-fp8` |
| Gemma 4 (`gemma4` / `gemma4`) | `bf16`. From `v3.4.0`, dense models on AMD RDNA4 (`libr4d`) use `i6-4r` with `PRO-KV` | `bf16`: not tested. `PRO-KV`: 120/140 vs 118/140 dev, 20/20 recall at 32K/64K, 2.84× context | `T=1.0`, `top_p=0.95`, `top_k=64` | Stock | `untested-safe-bf16` (`verified-i6-4r` with `PRO-KV`) |
| Inkling-2 (`inkling2` / `inkling2`) | `bf16` (pinned) | Sensitive to KV compression. Never switched, and no `i8` advisory | `T=1.0` | Stock (`draft-depth=fixed`) | `pinned-bf16-sensitive` |
| Ripple (`ripple` / `ricursive`) | `bf16` | Not tested | `T=1.0`, `top_p=0.95` | Stock | `untested-safe-bf16` |
| DeepSeek 4.1 (`deepseek41` / `deepseek41`) | `bf16` | Not tested | Container or engine default | Stock | `untested-safe-bf16` |
| GLM-5-Next (`glm5next` / `glm5next`) | `bf16` | Not tested | Container or engine default | Stock | `untested-safe-bf16` |
| Any other model (`generic`) | `bf16` | Not tested | Container or engine default | Stock | `untested-safe-bf16` |

If the backend is not certified for a type, or does not have its kernels, the engine falls back in this order: `i6-4r`, `i6r`, `i8`, `bf16`.

The sampling values come from the maker: the official coding defaults for Qwen, and `generation_config.json` for `Inkling-2-Mini`, Gemma 4 and `Ripple-65B-Preview`.

**Test and capture runs.** The engine does not change `kv-cache-dtype` or turn on drafting when `--deterministic`, `--kld-*`, `--calib-*` or `RADIANCE_CVEC_CAPTURE_FILE` is active.

---

## 2. Lossless kernel settings

These settings appear in `/server_info["resolved_defaults"]["settings"]` when they apply to the backend, the kernel library and the model. Each has 0.000000 true-BF16 KL drift, and tests confirmed that the output is bit-exact or mathematically exact.

"Exact `0`" means that only the value `0` turns the setting off.

| Key | Source | What it does | Measured result | Turn it off |
|---|---|---|---|---|
| `defer-think-grammar` | `default-on` | Skips GBNF grammar masks inside `<think>...</think>` and starts them at the first answer token. Also on with `-DRAD_OMNI_ONLY=OFF` | -87.0% GBNF mask fills, 0 walks in `<think>`, 100% valid JSON, 6/6 bit-exact | `defer-think-grammar: false` or `--no-defer-think-grammar` |
| `aql-chain` | `auto-hw` | Removes packet-processor barriers on AQL queues, where the architecture plugin measured a gain (`pb.chain_pays`) | -10% to -31% decode step time (0 scalar-cache violations) | `RADIANCE_AQL_CHAIN=0` (exact `0`) |
| `aql-host-epoch` | `default-on` | Skips redundant host epoch bumps on AQL queues (AQL backend) | -10 to -16 µs/step at `c=1`, 6/6 bit-exact | `RADIANCE_AQL_HOST_EPOCH=0` (exact `0`) |
| `ctx-coalesce` | `default-on` | Merges adjacent `Ctx::play_pass` replay ranges | -7 µs/step at `c=1`, 6/6 bit-exact | `RADIANCE_CTX_COALESCE=0` (exact `0`) |
| `tier-throttle` | `default-on` | Limits the heat balance to every 2 steps in steady decode | -13 to -15 µs/step at `c=1`, 6/6 bit-exact | `RADIANCE_TIER_THROTTLE=0` (`atoi == 0`) |
| `spechub-chain` | `default-on` | Removes AQL barrier breaks around the device `spechub` coupling and verify ops. Needs AQL chaining, device `spechub`, coupled drafting and active speculation | 6/6 bit-exact. Works with `DF2_ACT_Q` (+2.4% to +6.8% at `c=4`) | `RADIANCE_SPECHUB_CHAIN=0` (exact `0`) |
| `moe-iqr-rtb2` | `default-on` | Uses 2-tile `moe_iqr` decode for IQR-trellis MoE models on RDNA4 (`gfx12*`) with AQL | -15 µs/step at `c=1`, 6/6 bit-exact | `RADIANCE_MOE_IQR_RTB2=0` (exact `0`) |
| `df2-act-q` | `default-on` | Fuses SiLU, Hadamard and `i8` quantization (`gated_had_quant_i8g`) in rotated-int8 or IQR-trellis (`W8h`) DFlash2 drafters | -32 to -40 µs/step (+0.4% at `c=1`), 6/6 bit-exact, `0 B` VRAM | `RADIANCE_DF2_ACT_Q=0` (exact `0`) |
| `hc-wread` | `default-on` | Fuses `hc_write + hc_read` in E4M3 HC layers on RDNA4, on paths without all-reduce (such as `TP=1`). `ar_hc_write` replaces it at `TP=2` and exact `TP=4`. Safe with the CAST/HATS `wflush()` | -258 µs/step at `c=4`, -266 µs/step at `c=8`, 6/6 bit-exact | `RADIANCE_HC_WREAD=0` or `RADIANCE_HC_WRITE_READ=0` |
| `bf16-hc-mode` | `default-on` (`wmma`) | Runs chained, lossless BF16 HyperConn WMMA (Form G, Form S, Kernel B3) on RDNA4 with AQL for BF16-HC models (0 VGPR spills) | +14.6% to +21.4% at `c=1` (364.8 tok/s), 0.000000 true-BF16 KL | `RADIANCE_BF16_HC_MODE=off` (or `scalar`) |
| `bf16-hc-wread` | `default-on` (`rows>8`) | Fuses BF16 `hc_write + hc_read` with WMMA Form S-WR for `rows > 8`, on paths without all-reduce. For `rows <= 8` it uses the hot-L2 chained `hc_write_kernel` and Form G WMMA. Safe with CAST/HATS | +4.7% to +14.0% at `TP=1 c=4` (523.4 tok/s), 244.7 tok/s at `TP=1 c=1` | `RADIANCE_BF16_HC_WREAD=0` (or `RADIANCE_HC_WREAD=0`) |
| `gemm-multi` | `default-on` | Uses chained `gemm_nt_q_multi` (`M <= 16`) for attention Q/K/V and DFlash2 projections on AQL | Saves 35 launches per step (-601 µs/step at `d=7 c=8`), bit-exact | `RADIANCE_GEMM_MULTI=0` (exact `0`) |
| `dflash-conv-fused` | `default-on` | Fuses DFlash2 `dflash_conv_had_quant_i8g` and the vectorized `dflash_conv_add_rmsnorm` on AQL | -50 to -250 µs/step on DFlash2, 0 VGPR spills, bit-exact | `RADIANCE_DFLASH_CONV_FUSED=0` (exact `0`) |
| `tail-identity` | `default-on` | Skips the last `gather_rows` on `qwen4exp`, with an exact `rad_batch_out_ids_identity()` check and a sparse `output_hc` | -4.0% time to first token at 8K prefill (+4.2% prefill tok/s), bit-exact | `RADIANCE_TAIL_IDENTITY=0` (exact `0`) |
| `qsa-fused-tail` | `default-on` | Uses a guarded, chained `qsa_work_bkey_tail` on `qwen4exp` with AQL. Falls back automatically for `ckpt_cut` and tree verify | +2.3% at `c=1` and +13.7% at `c=4` on 4K QSA, 4/4 bit-exact | `RADIANCE_QSA_FUSED_TAIL=0` (exact `0`) |
| `bw-pdl` | `default-on` | Uses NVIDIA Programmatic Dependent Launch (PDL) on CUDA `sm_90+` (Hopper, Blackwell) when the `libbw` plugin supports it | Overlaps the end of one launch with the start of the next, bit-exact | `RADIANCE_BW_PDL=0` (any-case boolean) |
| `bw-kv-raw8` | `base-default` (`off`) | Stages raw 8-bit KV in SMEM (`i8`/`fp8` KV, CUDA `sm_90+`, a `libbw` plugin with raw8). Halves `sK + sV_T` SMEM (2.0×) | Opt-in until a live Blackwell A/B test. Bit-exact | Turn it on: `RADIANCE_BW_KV_RAW8=1` (any-case boolean) |
| `mlguard-gpu` | `default-on` with `--multilingual-guard` | Runs the multilingual guard on the GPU (`sample_mguard_gate` and `sample_mguard_apply`), with no readback to the host | Keeps issue-ahead pipelining when the guard is active | `RADIANCE_MLGUARD_GPU=0` (exact `0`, uses the CPU) |

---

## 3. Rules for the model and the hardware

In this table, "normal mode" means not `--deterministic`, KLD, calibration or capture.

| Key | Source | Rule | When | Turn it off or change it |
|---|---|---|---|---|
| `kv-cache-dtype` | `auto-model`, `auto-hw` | Uses the verified type from section 1. Keeps `bf16` for `inkling2` and for untested models | A verified model in normal mode | `kv-cache-dtype: bf16` |
| `num-speculative-tokens`, `draft-depth`, `draft-coupling` (Qwen4 DFlash2) | `auto-model` | `num-speculative-tokens: 7`, `draft-depth: adaptive`, `draft-coupling: on`. Keeps `draft-depth-load: off` and never sets `draft-suffix` | `qwen4exp` with DFlash2 and its coupled ops, in normal mode, and you set no drafting option | `draft-depth: fixed` or `num-speculative-tokens: N` |
| `num-speculative-tokens`, `draft-suffix`, `draft-suffix-max` (Qwen4 serial MTP) | `auto-model` | `num-speculative-tokens: 2`, `draft-suffix: on`, `draft-suffix-max: 6` | `qwen4exp` with a serial MTP head and no DFlash2, in normal mode, and you set no drafting option | `draft-suffix: off` or `num-speculative-tokens: N` |
| `default-temperature`, `default-top-p`, `default-top-k`, `default-presence-penalty` | `auto-model` | The official sampling values for the model | A model with verified sampling values, and no value from the request, CLI/YAML or `generation_config.json` | Request JSON, or `--temp`, `--top-p`, `--top-k` |
| `hc-ta24` | `auto-model` | `ta=16` (`off`) on BF16 HC models, `ta=24` (`on`) only on E4M3 HC models | RDNA4 (`gfx12*`), AQL, and a multi-stream HC model with a known HC weight type | `RADIANCE_HC_TA24=0\|1` |
| `df2-repl` | `auto-hw` | Keeps DFlash2 sharded (`off`) on `TP<=2` (+1.6% at `c=1`, +4.6% at `c=4`, -110 MiB per card) | `qwen4exp` with DFlash2 and `TP >= 2` | `RADIANCE_DF2_REPL=1` (exact `1`) |
| `control-vector` (on `.omni` v1.0) | `auto-model` | Turns on the default `.hats` profile in the container | An `.omni` v1.0 file with a default HATS section | `control-vector: disabled`. To run another profile by default: `hats-profile: NAME` |
| `hats-route-sampling` | `auto-model` | Sets sampling values that the request leaves out (`temperature`, `top_p`, `top_k`, `presence_penalty`) from the HATS route. See [Which value wins](#which-value-wins) | `omni-defaults: true` and an active HATS CAST profile | `hats-route-sampling: off` or `--hats-route-sampling off` |
| `hats-tools-neutral` | `base-default` (`off`) | `off`, and `auto` also means `off`. Agent clients that send tools keep full HATS steering and sampling per route. Guard 2 protects `<tool_call>` and code blocks. `on` removes task steering on turns with client `tools` or tool history, and keeps `auto_refusal` | Only if you set it to `on` | `hats-tools-neutral: on` or `--hats-tools-neutral on` |
| `checkpoint-interval` | `base-default` (`2048`) | Keeps the stock 2048 tokens. A lower value would cut prefill chunks below the default `max-num-batched-tokens` (`2048`). `msg-boundary-ckpt` already takes a snapshot at each turn | Always | `--checkpoint-interval <N>` |
| `prefix-resume` | `default-on` | `nearest`: resumes from the deepest cached snapshot. Stays `exact` outside normal mode | Normal mode, with the prefix cache on | `prefix-resume: exact` |
| `msg-boundary-ckpt` | `default-on` | `on`: takes a snapshot of the linear state at each chat message, for exact cache hits in multi-turn chats and tool loops | Normal mode, with the prefix cache on | `msg-boundary-ckpt: off` |
| `think-loop-breaker` | `default-on` | Finds loops in thinking blocks and closes the block. See [below](#loop-breaker-and-safety-net) | Normal mode | `think-loop-breaker: false`, `--think-loop-breaker off` or `RADIANCE_THINK_LOOP_BREAKER=0` |
| `think-safety-net` | `default-on` | Keeps part of the token budget for the answer. See [below](#loop-breaker-and-safety-net) | Normal mode | `think-safety-net: false`, `--think-safety-net off` or `RADIANCE_THINK_SAFETY_NET=0` |
| `think-soft-ceiling` | `base-default` (`0`) | An optional limit on `<think>` tokens (for example `10240`), for agents that need a bounded delay. It is off, so long proofs are not cut short | Only if you set `think-soft-ceiling: N`, `--think-soft-ceiling N` or `RADIANCE_THINK_SOFT_CEILING=N` | `--think-soft-ceiling 0` |
| `checkpoint-draft-window` | `auto-model` | Keeps the sliding-window KV of a block drafter (DFlash2) in the checkpoints (about 5 MiB per slot), so a prefix hit does not refill the draft | An active block drafter, `checkpoint-interval > 0` and at least 8 GiB of free host RAM | `checkpoint-draft-window: false` or `--no-checkpoint-draft-window` |
| `prefix-cache-mib` | `auto-hw` | Sized from usable RAM. See [below](#prefix-cache-size) | `kv-resident: 0`, and at least 10 GiB of usable RAM (16 GiB with other models) | `prefix-cache-mib: 0` |
| `ngram-placement` | `auto-model` | Keeps the PLE n-gram table in RAM or on disk. See [below](#ple-table-placement) | `qwen4exp` | `ngram-placement: auto`, `ram`, `vram` or `disk` |
| `cognitive-softshield` | `auto-model` | Loads the bundled `$RADIANCE_HOME/vectors/qwen4_cognitive_softshield_v1.bin`. 0% overhead when CAST is inactive. Never shows the path | `Qwen4-35B-A3B` (`n_embd=2048, n_layers=40`) with active CAST `.hats`, or `--cognitive-softshield auto` | `cognitive-softshield: off` |
| `vision-tower-placement` | `auto-hw` | Hardware-aware placement (`vram`, `ram`, or suppressed when vision is auto-disabled). See [below](#vision-limits-and-zero-oom-desktop-auto-fit-ladder) | Vision models in normal mode, if unset or `auto` | `--vision-tower-placement vram\|ram` |
| `mm-max-patches` | `auto-hw` | Limits or auto-disables vision (`0`, `2048`, `4096`, `16384`). See [below](#vision-limits-and-zero-oom-desktop-auto-fit-ladder) | Vision models in normal mode, if unset or `auto` | `--mm-max-patches 16384` (or `2048`, `0`) |
| `host-headroom-mib` | `auto-hw` | Clamps auto host RAM headroom down toward a `512 MiB` floor on tight-RAM desktop hosts (`<= 36 GiB` RAM) as part of the Zero-OOM Auto-Fit Ladder. See [below](#vision-limits-and-zero-oom-desktop-auto-fit-ladder) | Tight-RAM desktop hosts in normal mode, if unset | `--host-headroom-mib 4096` |
| `advisories[]` (`key: "kv-cache-dtype"`) | `ADVISORY` | Logs a suggestion to use `--kv-cache-dtype i8`. Changes nothing. Never appears if `i8` is active, or on `inkling2` | An untested `bf16` model whose KV cache holds fewer than 32,768 tokens and fewer than `max-model-len` | Set `kv-cache-dtype: i8` |

`omni-defaults: false` turns off every rule in this table.

### Loop breaker and safety net

Both are part of Arm B2-Net (`v3.3.0`).

**`think-loop-breaker`** works on token IDs, only inside thinking blocks. It never changes visible output, tools, code fences or models that do not think. When it finds a loop, it inserts the close tag. A loop is one of these:

- The same sequence of `L ∈ {48, 32}` tokens appears at least 3 times, without overlap, in the last `W = 4096` tokens. The match is exact (`memcmp`).
- In the last 512 tokens, fewer than 28% of the 4-grams are unique, after at least 2048 thinking tokens. Between 1024 and 2047 tokens, the limit is 25%.

**`think-safety-net`** closes the thinking block when `remaining_tokens ≤ min(2048, int(0.15 × max_tokens))` and `max_tokens ≥ 1024`. This prevents an empty answer (`vis_empty`) on every thinking model, with or without HATS. It works together with HATS `think_exit=1` and never adds a second close tag.

### Prefix cache size

Usable RAM is the system RAM after the cgroup limit, the OS and fleet margin (`host_margin`) and the host pools.

| Usable RAM | One model | With other models on the server |
|---|---:|---:|
| `>= 48 GiB` | 4096 MiB | 2048 MiB |
| `>= 24 GiB` | 2048 MiB | 1024 MiB |
| `>= 16 GiB` | 1024 MiB | 512 MiB |
| `>= 10 GiB` | 512 MiB | 0 |
| `< 10 GiB` | 0 | 0 |

### PLE table placement

The engine compares the usable RAM with the size of the PLE table plus 24 GiB. If it does not know the table size, it uses a default of 40 GiB.

- **Enough RAM:** the placement stays `auto`, and the table goes into RAM. Prefill then runs at full speed. Reads from disk made prefill 24.2% slower (9,138 instead of 12,059 tok/s on 8K to 64K BetterBench prefill).
- **Not enough RAM:** `disk`. The lossless table stays on the NVMe drive, with `0 B` of VRAM and `0 B` of pinned RAM.

In Docker, pass `--security-opt seccomp=unconfined`, or `disk` falls back from `io_uring` to synchronous `pread()` ([`docs/DOCKER.md`](DOCKER.md)). On slow HDDs or SATA SSDs, use `ram`.

### Vision limits and Zero-OOM Desktop Auto-Fit Ladder

**Vision tower hardware policy (`vision-tower-placement` and `mm-max-patches`):**

| Detected hardware | Default policy | Why |
|---|---|---|
| `<= 18 GiB` VRAM and `< 56 GiB` total RAM (e.g. 16 GB GPU + 32 GB RAM desktop) | Vision auto-disabled (`mm-max-patches=0`); implicit `vision-tower-placement=ram` suppressed | Prevents paging/OOM when pinning a multi-GB vision tower alongside model host allocations. Opt in with one line (`mm-max-patches: 2048` in `radiance.yaml` or `--mm-max-patches 2048`) — on `<= 18 GiB` VRAM the engine automatically places the vision tower in `ram` unless you explicitly pass `--vision-tower-placement vram` |
| `<= 18 GiB` VRAM and `>= 56 GiB` total RAM (e.g. 16 GB GPU + 64 GB+ RAM) | `vision-tower-placement=ram` (with `mm-max-patches=2048` when free VRAM `< 4.5 GiB`) | Keeps vision available in ample host RAM without starving 16 GB VRAM or KV cache |
| `>= 22 GiB` VRAM (24 GB / 32 GB / multi-GPU) | `vision-tower-placement=vram` when free VRAM fits the tower, minimum KV cache (`max(32768, max_num_seqs * 8192)` tokens plus fixed/window KV), and `>= 1.5 GiB` safety margin; otherwise `ram` | Cuts image decode stalls 1.6× to 3.3× on 32 GB and `TP=2` without risking OOM |

**Native Windows image decoding (WIC):** Windows builds compiled without FFmpeg (`-DRAD_WITH_FFMPEG=OFF`) decode still images (PNG, JPEG, WebP, BMP, GIF, TIFF, including EXIF orientation) natively via Windows Imaging Component (`windowscodecs.dll`) with zero external DLL dependencies. Video and audio inputs still require a build with FFmpeg (`-DRAD_WITH_FFMPEG=ON`).

**`mm-max-patches`** values when vision is active:

| Value | When | Effect |
|---|---|---|
| `0` | `<= 18 GiB` VRAM and `< 56 GiB` total RAM (unless user overrides) | Auto-disables vision tower on tight desktop RAM/VRAM |
| `2048` | Little free VRAM (`free - static < 4.5 GiB`) | Cuts ViT memory from about 1.40 to 0.18 GiB |
| `4096` (about 1,010 visual tokens) | `max_num_seqs >= 4` | Prevents long decode stalls from one 4K-token image. OCR of IDE screenshots stays fully accurate |
| `16384` (stock) | `max_num_seqs < 4` | |

**Zero-OOM Desktop Auto-Fit Ladder (4 steps):** on tight desktop hosts (`omni-defaults: true`, non-deterministic/non-calib/non-fleet), the engine steps down cleanly before ever hitting OOM:

1. **Auto-disable vision** (`mm-max-patches=0`) on `<= 18 GiB` VRAM + `< 56 GiB` total RAM hosts.
2. **Clamp auto `host-headroom-mib`** smoothly toward a `512 MiB` floor (128 MiB aligned) on `<= 36 GiB` tight-RAM hosts so pinned token embeddings do not force VRAM OOM.
3. **Step concurrency and context** (`max-num-seqs`: `2 -> 1`, then `max-model-len`: `32K -> 16K -> 8K`) if VRAM is still tight.
4. **Last-resort drafter shed:** disable optional speculative drafting (`num-speculative-tokens=0`) only if required to avoid OOM.

---

## 4. Settings that are never on by default

### Settings that can lose precision

| Setting | Default | Benefit | Cost |
|---|---|---|---|
| `kv-cache-dtype: i8` on untested or KV-sensitive models | `bf16` (lossless) | About 2× KV capacity, and less KV bandwidth on long contexts | KLD is not verified on untested models. Inkling-2 is sensitive to KV compression |
| `kv-cache-dtype: i6-4r\|i6r\|i4r\|fp8` on models without a verified profile | `bf16` | More compression | More numerical error |
| `RADIANCE_HC_QUANT_E4M3=1` (exact `1`) | `0` (off) | +14.0% to +14.9% at `c=1` and -300 MiB VRAM per card on BF16-HC Qwen4 | +4.19% true-BF16 mean KL (0.020928 to 0.021804) |
| `state-cache-dtype: f16sr` (or `f16`) | `f32` | Halves the VRAM for the GDN recurrent state, and the checkpoint RAM | True-BF16 KLD is not verified yet |
| `tp-wire: wht6` | `exact` | 2.4× less PCIe all-reduce traffic on `TP=2` prefill chunks | Lossy: 6-bit WHT / tiered int8 sum between ranks |
| `checkpoint-dtype: bf16\|f16` | `f32` | 2× checkpoint slots | |
| `tp-attn-split: rows` | `heads` | Faster TP prefill | |

`prefix-resume: nearest` was in this group before. It is now on in normal serving (section 3).

### Settings that change behaviour, write files or open access

| Setting | Default | Why it is opt-in |
|---|---|---|
| `multilingual-guard: auto\|PATH` | Off | Changes output to block stray scripts. `auto` loads the bundled `v2b` guard for Qwen4-35B-A3B, or give a `.bin` path. `/server_info` shows only `"on"` or `"off"`, never the path. On a supported GPU it uses `mlguard-gpu`, unless `RADIANCE_MLGUARD_GPU=0` |
| `cognitive-softshield: auto\|PATH\|off` | Automatic on Qwen4 with CAST `.hats`, off elsewhere | A soft shield with 4 heads (`Q4CS0001`). See section 3 |
| `loop-breaker: on\|c1` | Off | A CPU loop breaker (C1+C2) for `<think>`. 0% overhead when off |
| `grammar-jump-forward: on` | Off | Lossless: uses the grammar as a drafter. 0% overhead when off |
| `draft-depth-load: on` | Off | Slower at `T=0.6`: -9% to -11% at `c=2` to `c=8` |
| `spec-online-estimator: on` | Off | Slower at `T=0.6`: -8.8% at `c=1`, -15.1% at `c=2` |
| `spec-verify-budget: N` | `0` (off) | A limit on verify tokens |
| `prefix-cache-save: FILE`, `expert-residency-save: FILE` | Off | Writes files to disk at shutdown, so you must give a path |
| `dashboard-readonly-remote: true` | Off | Opens the dashboard to other machines |

---

## 5. See the active defaults

### Startup log

The lines start with `[omni-defaults]`. This example is from an older version, which used `i8` KV on Qwen4-35B-A3B:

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

### `GET /server_info`

```sh
curl -s http://localhost:8000/server_info | jq '.resolved_defaults'
```

`"resolved_defaults"` never contains file paths or secrets. It has these fields:

- `"omni_policy_active"`: `true`, unless you turned the defaults off
- `"master_opt_out"`: `"--no-omni-defaults"`
- `"context"`: `{ "gpu_arch", "device_backend", "tp", "p2p", "min_card_vram_mib", "model_arch", "drafter", "container_kind" }`
- `"model_profile"`: `{ "matched", "id", "display_name", "kv_test_status", "kv_cache_dtype", "kv_evidence", "sampling_defaults", "sampling_evidence" }`
- `"settings"`: for each key, `{ "value", "base", "source", "opt_out", "reason" }`
- `"advisories"`: a list of `{ "key", "message" }`

---

## 6. Examples

Each example is a separate `radiance.yaml`.

```yaml
# Example 1: Keep the KV cache lossless on Qwen4 (keep all other Omni defaults)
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

This request is greedy, whatever the server and model defaults are:
```json
{
  "model": "qwen4",
  "messages": [{"role": "user", "content": "Return exact JSON"}],
  "temperature": 0.0
}
```

Kernel and backend settings are environment variables, for example `RADIANCE_BW_PDL=0`, `RADIANCE_BW_KV_RAW8=1`, `RADIANCE_MLGUARD_GPU=0`, `RADIANCE_DF2_ACT_Q=0` and `RADIANCE_AQL_CHAIN=0`. Section 2 lists them.
