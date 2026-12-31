# User and operator guide

This guide explains how to install, configure, tune, query and operate Radiance. Other topics have their own guides: [several models on one server](MULTIMODEL.md), [CLI tools](TOOLS.md) and [Docker](DOCKER.md).

---

## 1. Install and build

### Docker (recommended)

```sh
docker pull stilldeadcode/radiance
git clone https://codeberg.org/StillDeadcode/radiance.git
cp -r radiance/deploy/compose ~/radiance-compose && cd ~/radiance-compose
cp .env.example .env
docker compose -f tp2.yaml up -d
```

See [`docs/DOCKER.md`](DOCKER.md) for standalone `docker run` flags, seccomp profiles and custom `GPU_TARGETS`.

### From source

Requires Linux, git, CMake 3.21+, Ninja, C++20 (tested with ROCm 10.1's `clang`), and ROCm 10.1 or 7.2 for GPU kernels.

```sh
./build.sh                                                # attached GPUs + fast tests
./build.sh --no-hip                                       # CPU host backend only (libavx)
cmake -S . -B build -G Ninja -DRAD_GPU_TARGETS='gfx1201'  # cross-compile
```

To install into a prefix, which also sets the default plugin search path:

```sh
cmake -S . -B build -G Ninja -DCMAKE_INSTALL_PREFIX=/opt/radiance
cmake --build build && cmake --install build
```

If you run from a build directory, point `RADIANCE_HOME` at the plugins:

```sh
export RADIANCE_HOME=$PWD/build/radiance_home
```

> **ROCm 10.1:** the build turns off LLVM 24's VOPD pairing by default, so that builds are deterministic. The Docker image patches LLVM and sets `-DRAD_HIP_VOPD_REPEATABLE=ON`.

---

## 2. Configuration (`radiance.yaml`)

Radiance takes a single YAML file:

```sh
radiance --config radiance.yaml --check   # validate and print resolved config
radiance --config radiance.yaml           # serve
```

Radiance rejects the CLI flags from before 2.0 and prints the YAML that replaces them. To convert them, run `rad-yaml <flags> > radiance.yaml`.

### Minimal config for one model

```yaml
server:
  host: 0.0.0.0
  port: 8000
  api-key-env: RADIANCE_API_KEY

memory:
  gpu-headroom-mib: 96

models:
  qwen3.8-27b:
    model: /srv/models/rad/qwen3.8-27b-iq8r-dflash.rad   # or HF repo id: StillDeadcode/...
    tp: 2
    max-num-seqs: 32
    max-model-len: 200000
    kv-cache-dtype: i8
```

`model` accepts a local `.rad` container, an unquantised Hugging Face checkpoint directory, or a Hugging Face repo ID. `scripts/hfget.sh` downloads a repo into `server.download-dir` (default `~/.cache/radiance/hf`).

### Key reference

Run `radiance --help` for the complete schema. Most commonly used keys:

#### `server:`
| Key | Default | Purpose |
|---|---|---|
| `host`, `port` | `127.0.0.1`, `8000` | Listen address and port |
| `api-key` / `api-key-env` | none | Require `Authorization: Bearer` or `X-Api-Key` (except `/health`, `/ping`, `/`) |
| `radiance-home` | install prefix | Colon-separated plugin search paths (`kernels/`, `architectures/`, `quantizers/`) |
| `kernels` | all found | Comma/colon-separated kernel library load order (first wins) |
| `download-dir` | `~/.cache/radiance/hf` | Cache directory for Hugging Face repo IDs |
| `log` | `info` | `info`, `debug` or `trace` |
| `max-body-mib` | `512` | Max HTTP request body (base64 images/video) |
| `allow-host`, `trusted-proxy` | — | Loopback Host allowlist and proxy CIDR list for `X-Forwarded-For` |
| `no-cors` | `false` | Disable CORS headers |
| `live` | `false` | Live terminal status view |

#### Top level
| Key | Default | Purpose |
|---|---|---|
| `plugin-options` | none | Settings the plugins declare, `{plugin: {key: value}}`, server-wide; a model's own `plugin-options` override them (see [Plugin options](#plugin-options)) |

#### `memory:` and `cards:`
| Key | Default | Purpose |
|---|---|---|
| `cards` | `all` | `all` or card index list `[0, 1]` |
| `gpu-headroom-mib` | `96` | VRAM left free per card (mutually exclusive with `gpu-memory-mib`) |
| `gpu-memory-mib` | auto | Fixed VRAM budget per card |
| `host-mib` / `host-headroom-mib` | auto / `4096` | Pinned host RAM cap or reserve left for OS |
| `disk-tier` | none | Directory for prefix-cache disk tier and parked models |
| `queue-reserve` | `8` | Hardware queues reserved per card (`1..24`, ~41 MiB each) |
| `pinned-numa-node` | nearest card | NUMA node preference for pinned host pools |

#### `scheduler:` (fleet & concurrency)
| Key | Default | Purpose |
|---|---|---|
| `max-in-flight` | `0` (unlimited) | Live global cap on concurrent in-flight requests (also per-model & `POST /admin/max-in-flight`) |
| `swap-hold` | `0s` | Hold a busy model resident for at least this duration before swapping |
| `load-timeout`, `drain-timeout` | `300s`, `30s` | Worker load and drain timeouts |
| `warm-up` | `true` | Warm models at load |

#### `models.<id>:` (per-model keys)
| Key | Default | Purpose |
|---|---|---|
| `model` | required | Path to `.rad` container, HF checkpoint dir, or HF repo ID |
| `tp` | `1` | Tensor-parallel world size (`1`, `2`, `3`, `4`, `8`) |
| `tp-wire` | `exact` | `exact` or `wht6` (lossy int8/WHT6 all-reduce above `tp-wire-min-kb`) |
| `max-model-len` | model max | Maximum context length in tokens |
| `max-num-seqs` | `32` | Maximum concurrent sequences (reduce to `4`–`8` on large hybrid/MoE models) |
| `max-num-batched-tokens` | `8192` | Prefill chunk budget per step (`2048`–`4096` typical for large models) |
| `kv-cache-dtype` | `bf16` | `bf16`, `i8`, `i6r` (rotated 6-bit), `i4r` (rotated 4-bit), or `fp8` |
| `state-cache-dtype` | `f32` | `f32` or `f16` for linear-attention / delta-net recurrent state |
| `placement` | `auto` | `auto`, `vram`, or `expert_tiered` (heat-driven MoE expert offload) |
| `host-pool-mib` | auto | Total pinned host RAM for tiered weights (split evenly across ranks) |
| `weights-disk-tier` | `false` | Stream cold weights from disk (for models larger than VRAM + RAM) |
| `vision-tower-placement` | `auto` | Set `ram` to keep vision/audio encoders in host RAM and free VRAM for KV |
| `num-speculative-tokens` | `auto` | Draft depth (`0` disables drafter; `auto` uses container's drafter) |
| `draft-window` | `fixed` | `fixed` or `adaptive` speculative window |
| `draft-coupling` | `false` | Enable `plugin/spechub` maximal-coupling verification |
| `spec-ngram` / `spec-ngram-max` | `0` | Prompt-lookup n-gram drafting |
| `prefix-cache-mib` | auto | Host RAM budget for evicted prefix-cache blocks & checkpoints |
| `prefix-cache-save` | off | Write-on-close snapshot of host KV tier & checkpoints on graceful stop, verified and reloaded at next start (zero serving-time SSD writes) |
| `prefix-cache-save-keep` | `false` | Keep verified `prefix-cache-save` file on disk after startup load instead of unlinking it (protects against post-restart crash) |
| `prefix-cache-media-skip` | `true` | Skip the media encoder for rows a prefix-cache hit already covers (false always encodes, for debugging) |
| `checkpoint-interval` | `2048` | Token interval between linear-attention state checkpoints |
| `checkpoint-dir` / `checkpoint-io` | off / `direct` | Back linear-attention checkpoints on a sparse file in `checkpoint-dir` (`direct` or `buffered` I/O) instead of pinned host RAM |
| `checkpoint-staging-slots` | `2` | Pinned staging ring depth (`2..32`) for `checkpoint-dir`; raise to prevent dropped checkpoints under fast prefill or concurrent requests |
| `sched-policy` / `sched-max-wait-ms` | `latency` / `120000` | Request admission order (`latency` FIFO or `throughput` least-remaining-prefill first) and max wait before aging |
| `kv-resident` / `kv-host-tokens` | off | Host-authoritative KV streaming bounds ([`docs/KV-STREAMING.md`](KV-STREAMING.md)) |
| `rope-scaling` | container | Runtime YaRN override: `yarn:FACTOR[:ORIG]` ([`docs/YARN.md`](YARN.md)) |
| `plugin-options` | none | Plugin settings for this model, over the server-wide ones (see [Plugin options](#plugin-options)) |
| `override-chat-template` | container | Path to a custom `.jinja` chat template |
| `voice-dir` | none | A speech model's voice library: `<name>.wav` clips and a `prompt_text` file of `<name>\|<transcript>` lines (audio.cpp's layout); see "Voice library" below |
| `chat-template-kwargs` | `{}` | Default template kwargs (e.g. `{"enable_thinking": false}`) |
| `documents` | `false` | Read PDF and text files sent in a chat message (see "Files" below); needs `rad-pdf`, built with `-DRAD_PDFIUM_DIR` |
| `document-layers` | `both` | What a PDF page becomes: `both` (its picture and its text), `image` or `text`; a model without vision always gets the text |
| `document-text-order` | `layout` | The order of a page's text: `layout` (line by line down the page, each line left to right, far-apart cells split by a tab, columns of prose one after another) or `stream` (as the page draws it). `layout` keeps a table's rows together when the page draws it a column at a time, as pages printed from the web often do; in `stream` order the cells of one row can land lines apart |
| `document-max-pages` / `document-max-mib` | `100` / `50` | Pages a request's files may have together, and the largest decoded file |
| `document-page-tokens` | `1568` | Image tokens a page's picture may cost at `detail: auto` (`low` 512, `high` twice this) |
| `document-timeout` / `document-cache-mib` | `60` / `512` | Seconds to read one PDF; host RAM keeping read files for the next turn (`0` off) |
| `lora` / `max-loras` / `max-lora-rank` | off | Runtime PEFT LoRA adapter slots ([`docs/LORA-ROTATED.md`](LORA-ROTATED.md)) |
| `control-vector` | `disabled` (`on` for `.omni` files with an embedded default) | `disabled` loads no control vector. `off` and `on` load the one found for the model and set whether requests use it by default. This key does not take a file path ([`control-vectors/README.md`](../control-vectors/README.md)) |
| `hats-profile` | none | The profile in the `.omni` file for requests that name none, such as `auto_uncensored`. Not in `v3.3.0` or `v3.4.0-preview.1` |
| `control-vector-slots` | `0` | Number of named control vectors that can be loaded at once (`0` to `64`). `.omni` files with several profiles set this themselves |
| `control-vector-variant` | none | A second model name, `MODEL:NAME`, whose requests always run with the control vector on |
| `weight-sidecar` | none | Sidecar `.rad` overriding selected weights (`rad-sidecar`) |
| `expert-profile` / `expert-pin-top` | none | Pin hottest decode experts resident in VRAM |
| `expert-residency-save` | off | Write-on-close hot-expert VRAM residency snapshot for `expert_tiered` (<100% resident; auto-skipped at 100% resident, zero serving-time disk writes) |
| `expert-split` | even | Uneven per-rank expert counts for asymmetric PCIe links |
| `temp`, `top-p`, `top-k`, `min-p` | model | Default sampler parameters |
| `reasoning-effort-map` | `{}` | Rewrite requested reasoning-effort names before applying defaults |
| `reasoning-effort-budgets` | `{}` | Per-effective-effort thinking ranges, e.g. `{low: {min-tokens: 64, max-tokens: 1024}}` |
| `debug-graph`, `debug-selection`, `debug-placement` | `false` | Print resolved graph/kernels/placement and exit |

### Plugin options

A plugin can declare settings of its own (a kernel library's experimental switch, an architecture's
optional path). You set them only in the YAML file: they have no flags and no environment
variables. Settings live under `plugin-options:`, keyed by plugin name and then option key, at the
top level (server-wide) and inside a `models:` entry (that model only):

```yaml
plugin-options:                 # server-wide: every model
  exl3i:
    int8-verify: auto

models:
  qwen3.8-27b:
    model: /srv/models/rad/qwen3.8-27b-exl3.rad
    plugin-options:
      exl3i: { int8-verify: "on" }   # this model only; other exl3i options keep the server-wide value
```

Each option resolves to the first of: the model's own value, the server-wide value, the plugin's
declared default (a plugin may declare `auto` as a value and decide what it means). `defaults:` takes
no `plugin-options`; the top-level one is the level every model starts from. A model gets its own
values: two models served by one process may set one plugin differently.

`rad-info --plugins` lists every plugin with its options, their type, allowed values, default and a
line of help. `radiance --config radiance.yaml --check` reads the plugins (without opening them)
and refuses an unknown plugin, an unknown key or a value of the wrong type, naming the file and line
and the closest known name. It then prints each model's resolved options and where each value came
from. The same check runs before the server starts, on `POST /admin/reload`, and when a model's
engine starts. A change to a model's options reloads that model, like any other change to its
keys. A plugin that is installed but declines the machine (a library for another card) is accepted by the
check and its options are ignored with a warning when the engine starts. A file that sets no plugin
option reads no plugin.

---

## 3. Tuning

### Memory, context and speed

- **KV cache type.** `kv-cache-dtype: i8` halves the VRAM for the KV cache with negligible quality loss. `i6r` and `i4r` (rotated 6-bit and 4-bit) compress more, for very long contexts. On hybrid models (Qwen3.5/3.8, GLM, Nemotron), a lower `max-num-seqs` (for example `8` instead of `32`) also frees much VRAM, because each sequence holds recurrent state.
- **Large MoE models.** With `placement: expert_tiered`, experts that do not fit in VRAM go to `host-pool-mib` (pinned RAM), and the engine moves the busy ones into VRAM. The `amdgpu` driver limits total pinned memory to roughly `RAM - RAM/64 - 1.5 GiB`. To keep the experts that decode uses most in VRAM, set `expert-profile` and `expert-pin-top`.
- **Prefix cache.** The engine reuses full-attention blocks by a hash of their content. It saves linear-attention state every `checkpoint-interval` tokens.
- **Contexts larger than VRAM.** Set `kv-resident` and `kv-host-tokens` ([`docs/KV-STREAMING.md`](KV-STREAMING.md)).
- **Prefill chunks.** `max-num-batched-tokens` limits the tokens in each step. Larger chunks (`2048` to `4096`) spread the cost of expert transfers from the host over more prefill tokens. Smaller chunks lower the delay between tokens for the other streams.
- **Speculative decoding.** If the container has a DFlash2, MTP, DSpark or LiliCorr drafter, it starts automatically (`num-speculative-tokens: auto`). To turn it off, set `num-speculative-tokens: 0`. If the acceptance rate varies, set `draft-window: adaptive`.
- **Several cards.** `tp` can be `2`, `3`, `4` or `8`. See [`docs/TP3.md`](TP3.md) for other sizes. `tp-wire: wht6` reduces all-reduce traffic on PCIe links.
- **LoRA adapters.** Load them with `lora:` in the YAML file or with `POST /v1/load_lora_adapter`. A request then uses `"model": "<base>:<adapter>"`. For rotated W8A8 trunks, see [`docs/LORA-ROTATED.md`](LORA-ROTATED.md).

### Control vectors

A control vector steers the model during a request. Each loaded vector has a slot with a name. A request can run up to 3 slots in order, for example `"control_vector": ["slot1", "slot2", "slot3"]`. **CAST** (`mode: "cast"`) chooses the vectors automatically on the GPU, from the content of the prompt.

The engine finds shipped vectors by the shape of the model: `$RADIANCE_HOME/vectors/[<model-name>-]<arch>-<n_embd>-<n_layers>-control-vector.gguf`. Omni `.hats` profiles take precedence over them. You can add and change vectors while the server runs, through `/admin/control-vectors`.

**In a request**, when a CAST package is loaded:

| `control_vector` | Effect |
|---|---|
| omitted (with `control-vector: on`), `true`, `"auto"`, `"default"` | CAST |
| `false` | No steering |
| slot names | Only those slots |
| `["auto", "auto-refusal"]` | CAST and one or more manual or conditional `project` slots, in one pass. Each keeps its own state for each sequence |

**In a header.** Clients that cannot change the JSON body (such as Pi, Copilot and IDE proxies) can send `X-Control-Vector`. CORS allows it on `/v1/chat/completions`, `/v1/completions`, `/v1/responses` and `/v1/messages`. If the body has a `"control_vector"` that is not null, the body wins. The header accepts:

- `"true"`, `"1"` or `"on"`
- `"false"`, `"0"` or `"off"`
- one slot name (`"auto"`, `"refusal"`)
- up to 3 slot names with commas (`"auto, auto-refusal"`)

**Server-wide default.** `hats-profile: NAME` selects the profile in the `.omni` file for requests that send neither `control_vector` nor `X-Control-Vector`.

- `auto-uncensored` and `auto_uncensored` mean the same.
- An explicit `true` runs this profile too.
- If the file has no profile with that name, the server does not start.
- `POST /admin/control-vector {"enabled": false}` turns the default off until the next restart.

**Published packages.** Verified CAST packages and specialist vectors (Apache-2.0) are at [rkcth/Radiance-Control-Vectors](https://huggingface.co/rkcth/Radiance-Control-Vectors).

#### Conditional `project` slots

A slot with `mode: "project"` removes a direction from the model's state (directional ablation). You set it in the sidecar `<stem>.json`, or with `POST /admin/control-vectors` or `POST /admin/control-vectors/:name`. By default it always acts (`condition_layer: -1`), with no overhead.

To make it act only on some prompts (CAST-style gating, Lee et al. 2024), set these fields:

| Field | Meaning |
|---|---|
| `"condition_layer"` (`1..n_layers-1`) | The layer that is tested, at the last prompt token |
| `"condition_threshold"` (`tau`, `[-1.0, 1.0]`) | The limit for the score |
| `"condition_invert"` (optional) | `false`: act when `cos >= tau`. `true`: act when `cos <= tau` |

The score is `cos(h_avg - mu, c_hat)`. It uses the optional GGUF tensors `condition.w` (`[n_embd]` or `[hc * n_embd]`) and `condition.mu` (`[n_embd]`). Without `condition.w`, it uses the slot's own `direction.<condition_layer>`.

The engine decides once for each sequence and stores the result in `proj_active[slot]`. Sequences where the slot does not act stay bit-identical (`0.0` perturbation). With `RADIANCE_CAST_TRACE=1`, the log shows `cond_proj slot=... score=... tau=... active=0|1`.

#### CAST package format

A package is `<stem>.gguf` and `<stem>.json`, up to 32 MiB. The GGUF file has these tensors:

- `router.mu [n_embd]` and `router.w [n_embd, n_routes]`
- `direction.<l>` for each layer, already scaled. The shape `[n_embd, n_experts]` applies to all streams. The shape `[hc * n_embd, n_experts]` steers each stream separately on multi-stream models (`hc > 1`), such as Qwen4-Exp with `hc=4`

Standalone `project` and `add` GGUF files also accept `[n_embd]` or `[hc * n_embd]`.

The JSON file has `"mode": "cast"` and a `"cast"` object.

**Routing:**

- `router_layer`, `n_routes` (`1..16`), `n_experts` (`1..16`), `router_bias`, `route_names`, `expert_names`, `min_margin`
- `route_map`: for each route, the expert indices `[think_early, think_late, output]`. `-1` means no steering
- `soft_margin`: scales the steering with the confidence, `clamp((score - min_margin) / soft_margin, 0, 1)`
- `per_token_route`: chooses the route again at each decode step
- `top2_min_score` and `top2_compat` (optional): blend the two best routes. `top2_compat` is a bitmask of compatible pairs, by route index or name

**Timing:**

- `think_after`: where early thinking becomes late thinking
- `think_ramp_start` and `think_ramp_end`: raise the steering slowly over the thinking tokens
- `prefill_out_boost`: a multiplier for the first answer token when thinking is off, on layers after the router
- `prefill_suffix_k` (`0..4096`, default `0`): steers the last `K` uncached prompt tokens (`pos >= prompt_len - K`) on layers after the router, with the new route. Tokens `< prompt_len - K` stay bit-exact, so the prefix cache still shares them
- `reroute_on_think_close`: chooses the route again when `</think>` closes

**CAST v3+.** These fields are optional. The ABI does not change, and v1/v2 GGUF files still work.

- *Steering geometry:* `inject_mode` or `expert_inject_mode` (`"additive"`, `"norm_preserving"` or `"clamped_norm_preserving"`), and `target_proj` (one number, one for each expert, or a `target_proj.<l>` GGUF tensor for each layer).
- *Abstain on unknown prompts:* `router.ood_basis [n_embd, R]` (`F32`/`F16`, `R <= 128`) and `ood_max_dist`. If the residual distance $d_{\text{OOD}}(z) > \tau_{\text{OOD}}$, the engine does not steer. With `RADIANCE_CAST_TRACE=1`, the log shows `ood_dist` and `abstained`.
- *Token gates (Leaky-PID):* `gate.w [n_embd, K]`, `gate.b [K]`, `gate.dir.<l>` (or `expert_idx`) and `token_gates` (`K <= 4`: `kp`, `ki`, `kd`, `gamma`, `i_max`, `u_max`, `threshold`, `phase_mask`, `expert_idx`, `inject_mode`, `target_proj`). The gates stay exact when speculative decoding rolls back. `hc_token_gate_eval` only reads the stored state, and `Engine` writes accepted rows (`0..so.accepted[i]`) after `sched_.commit(res)`.

#### Early exit from thinking (`think_exit`)

`"cast": { "think_exit": { ... } }` adds a sampler bias that closes `</think>`. It uses no KV cache. It is off by default (`enabled: false`), and then it has no overhead and does not change the prefix-cache salt.

| Field | Meaning |
|---|---|
| `think_close_token` | The closing token. If `< 0`, the engine finds the model's `</think>` token |
| `min_think_tokens` | The exit never starts before this number of tokens |
| `pid_gate_index`, `pid_threshold`, `pid_full` | Optional trigger from a Leaky-PID gate. `-1` turns it off |
| `max_think_tokens` | Optional absolute limit |
| `reserve_output_tokens` | Optional: keeps tokens for the answer. The bias starts to rise at `max_tokens - reserve_output_tokens - ramp_tokens` |
| `ramp_tokens`, `bias_start`, `bias_max` | How fast and how far the bias rises |

The bias stops as soon as `</think>` is committed. It never changes the hidden states or the KV cache, and never overrides a grammar mask (`-inf`). It stays exact when speculative decoding rolls back.

Sealed Vault results, with `think_exit_by_effort`:

| Model | AIME | BigCodeBench-Hard | Output tokens |
|---|---|---|---|
| Qwen3.8-Flash-Next | 65% to 90% | 10.1% to 29.7% | |
| Qwen3.8-27B | 61.7% to 78.3% (80.0% with TTC) | 16.9% to 30.4% | -54.3% |

To use different values for each effort level, set `"cast": { "think_exit_by_effort": { "low": {...}, "medium": {...}, "high": {...}, "xhigh": {...} } }`. Fields that you leave out come from `think_exit`. The engine uses the request's `reasoning_effort`. If that is missing or has no entry, it uses `think_exit`. The prefix-cache salt does not change.

### Parallel test-time compute (TTC)

TTC runs several branches of one answer and returns the best. The branches share the KV cache of the prompt. It runs in C++ inside the engine, with no Python proxy and no `exec()`. It is off by default (`N=1`).

Set these model options in the YAML file or on the CLI:

| Option | Default | Meaning |
|---|---|---|
| `ttc-default-mode` | `off` | `off`, `auto`, `math` or `general` |
| `ttc-max-n` | `1` | Maximum number of branches (`1..16`) |
| `ttc-elastic` | `true` | Uses fewer branches when the server is busy or free KV pages are low |
| `ttc-early-cancel` | `true` | Stops branches that are no longer needed |
| `ttc-route-n` | none | Number of branches for each CAST route: `N0,N1,...` or `[1, 3, 1, ...]`. Replaces `cast.ttc_route_n` in `.control-vector.json`. The CAST router then sets the number, not the thinking level |
| `max-ttc-seqs` | `0` | Number of decode slots. `0` means `2 * max-num-seqs` when TTC is on, and `max-num-seqs` when it is off. It adds only slots (`Scheduler`/`BatchBuilder`/`Sampler`), not more prompt KV cache |

A request can change these values with `"ttc": { "n": 3, "mode": "auto", "elastic": true, "early_cancel": true }`, or with the headers `X-TTC-N`, `X-TTC-Mode`, `X-TTC-Elastic` and `X-TTC-Early-Cancel`. CORS allows the headers, and the JSON value wins.

TTC always uses `N=1` for requests with tools, for endpoints other than chat, for `n>1`, and for its own judge calls.

How TTC picks the answer:

- **`math`:** when a strict majority (`>= N/2 + 1`) agrees on the normalized `\boxed{...}` or `FINAL ANSWER:` result, the engine cancels the other branches. If there is a tie, it asks a Verification Judge once.
- **`general` and code:** a Listwise Critic chooses.

The response has the headers `X-TTC-Effective-N`, `X-TTC-Strategy`, `X-TTC-Cancelled`, `X-TTC-Winner` and `X-TTC-Judge-Calls`. With `stream: true`, `: ttc-meta` SSE comments carry the same data.

---

## 4. HTTP and WebSocket API

### Endpoints

| Category | Endpoints |
|---|---|
| **Chat & Completions** | `POST /v1/chat/completions` (+ `/input_tokens`), `POST /v1/completions`, `POST /v1/responses` (+ `/input_tokens`), `GET /v1/models`, `GET /v1/models/*id` |
| **Anthropic Messages** | `POST /v1/messages`, `POST /v1/messages/count_tokens` |
| **llama-server Compat** | `POST /completion`, `POST /completions`, `POST /infill`, `POST /apply-template`, `GET /props` |
| **Embeddings, Rerank & Classify** | `POST /v1/embeddings`, `POST /v1/rerank` (also ModernBERT cross-encoders, declared at convert with `rad-convert --set retrieval.type=rerank`), `POST /v1/classify` (sequence classifiers; vLLM's request and response) |
| **Decision Models** | `POST /v1/systemone`, `POST /v1/decisions` (served only when the container declares one: convert with `rad-convert --set decision.type=d1\|clef\|mica\|readout\|hsdecide`; `rad-convert` sets `laya` for a Laya checkpoint directory, and `hsdecide` reads the release's `decision.json` beside the checkpoint) |
| **Images** | `POST /v1/images/generations`, `POST /v1/images/edits` |
| **Audio (TTS, ASR, Live)** | `POST /v1/audio/speech`, `GET /v1/audio/voices`, `WS /v1/audio/speech/stream`, `POST /v1/audio/transcriptions`, `WS /v1/realtime` |
| **Video** | `POST /v1/videos`, `GET /v1/videos`, `GET /v1/videos/:id`, `DELETE /v1/videos/:id`, `GET /v1/videos/:id/content` |
| **3D Shapes** | `POST /generate`, `POST /send`, `GET /status/:uid` |
| **Tokenizer & LoRA** | `POST /tokenize`, `POST /detokenize`, `GET /get_tokenizer_info`, `GET /v1/loras`, `POST /v1/load_lora_adapter`, `POST /v1/unload_lora_adapter`, `POST /v1/loras/validate` |
| **Health & Metrics** | `GET /health`, `GET\|POST /ping`, `GET /load`, `GET /version`, `GET /server_info`, `GET /metrics` (Prometheus), `GET /` (`/dashboard`), `GET /stats`, `GET /graph`, `GET /sessions`, `GET /history` |
| **Admin & Fleet** | `GET /diagnostics`, `POST /reset_prefix_cache`, `POST /admin/prefix-cache/save`, `POST /admin/max-in-flight`, `GET\|POST /admin/control-vector[s]`, `DELETE /sessions[/:label]`, `GET /admin/fleet`, `POST /admin/reload`, `POST /admin/reload/check`, `POST /admin/models/:name/:action` |

*(Chat, embeddings, images, models, rerank, audio and responses routes are also available without the `/v1` prefix.)*

*Decision models answer by the container's `decision.type` (d1, clef, laya, mica, readout). Convert the readout models (GLiDE, Meteor, Adjudex, pplx-decider, d3) with `--arch readout --set decision.type=readout`. See [ARCHITECTURES.md](ARCHITECTURES.md#decision-readout-templates).*

### Examples

**Chat with thinking toggle and tool calls:**
```sh
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen3.8-27b",
  "messages": [{"role": "user", "content": "Explain ReBAR in two sentences."}],
  "chat_template_kwargs": {"enable_thinking": false},
  "max_tokens": 128
}'
```

**Reasoning effort bounds:**
```yaml
models:
  qwen:
    model: /models/qwen.rad
    reasoning-effort-map: {minimal: low}
    reasoning-effort-budgets:
      low: {min-tokens: 64, max-tokens: 1024}
      high: {min-tokens: 512, max-tokens: 8192}
```

The effort map is applied first, then the matching range becomes the request default. A request may
override either bound with `"reasoning":{"min_tokens":128,"max_tokens":2048}`. The existing
`thinking_token_budget`, `thinking_budget` and `reasoning_budget` request fields remain maximum-only
aliases. `max_tokens: -1` means no thinking maximum. Radiance refuses a positive minimum when the
request's total output allowance cannot also hold the reasoning close and an answer token.

**Multimodal input** (images, video and audio must be `data:` URLs, because Radiance refuses remote URLs to prevent SSRF):
```json
{"role": "user", "content": [
  {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}},
  {"type": "text", "text": "Describe this image."}
]}
```

**Files** (with `documents: true`): a PDF or a text file, inline as base64 or a `data:` URL, in OpenAI's `file` part, the Responses API's `input_file` or Anthropic's `document` block (`base64`, `text` and `content` sources). Radiance refuses `file_id`, URLs and citations:
```json
{"role": "user", "content": [
  {"type": "file", "file": {"filename": "report.pdf", "file_data": "data:application/pdf;base64,..."}},
  {"type": "text", "text": "Summarise the second section."}
]}
```
Each page becomes a header (`--- report.pdf, page 3 of 12 ---`), a picture of the page for a model that takes images, and the page's text. The hosted APIs give a PDF to their models in the same way.

- **Picture size.** `document-page-tokens` sets a token budget for the picture, not a resolution. A part's `detail: "low"|"high"` changes it.
- **Isolation.** `rad-pdf` (pdfium) reads the PDF in its own process, with memory, CPU and time limits. A broken or hostile file fails only its own request.
- **Cache.** Pages render deterministically, and the prefix cache identifies a picture by its pixels. A conversation that sends the same file every turn therefore reuses its prefix. `document-cache-mib` caches the read itself, by content.
- **Text files.** A text file (by its type or name, valid UTF-8) becomes one text part under its name.
- **Scanned pages.** They have no text layer, so only the picture carries their content.
- **Fonts.** If a PDF does not embed its fonts, pdfium uses its built-in ones. A CJK document without embedded fonts may look poor, but its text is still correct.

**Image generation:**
```sh
curl -s localhost:8000/v1/images/generations -H 'Content-Type: application/json' \
  -d '{"model":"qwen-image","prompt":"a lighthouse at sunset","size":"1024x1024"}' \
  | python3 -c 'import sys,json,base64; open("out.png","wb").write(base64.b64decode(json.load(sys.stdin)["data"][0]["b64_json"]))'
```

**Video generation (async job):**
```sh
ID=$(curl -s localhost:8000/v1/videos -H 'Content-Type: application/json' \
  -d '{"model":"minimax-h3","prompt":"waves on a rocky coast","seconds":5,"size":"1344x768"}' | jq -r .id)
curl -s localhost:8000/v1/videos/$ID
curl -s localhost:8000/v1/videos/$ID/content -o out.mp4
```

**Image upscaling:** an image filter (ESRGAN, RealPLKSR, DAT, Kandinsky ImageSR) or a restoration
model answers `/v1/images/edits` with the picture upscaled by `scale`, resized to `outscale` or
`size` (WIDTHxHEIGHT at the picture's aspect) when given. Without `scale`, a target runs the
smallest scale that reaches it. Requests wait for the one before them.
A restoration model that restores clips takes an MP4 or MOV as `input_reference` on `/v1/videos`,
with `scale` or `size`, as a video job.
```sh
curl -s localhost:8000/v1/images/edits -F model=imagesr -F image=@in.png -F scale=2 \
  | python3 -c 'import sys,json,base64; open("out.png","wb").write(base64.b64decode(json.load(sys.stdin)["data"][0]["b64_json"]))'
```

**Speech / Music (`/v1/audio/speech`) & ASR (`/v1/audio/transcriptions`):**
```sh
curl -s localhost:8000/v1/audio/speech -H 'Content-Type: application/json' \
  -d '{"model":"breeze-tts2","input":"Hello from Radiance."}' -o speech.wav

curl -s localhost:8000/v1/audio/transcriptions \
  -F model=qwen3-asr -F file=@speech.wav
```

A model that reads a passage best a few clauses at a time (Ming-3.0-TTS) declares a piece size: a
longer `input` is cut at its clauses into pieces of at most that many words (a CJK character counts
as one). The model generates each piece in turn and returns or streams them as one response. A voice
described by `instructions` stays the same across the pieces. `"split_granularity"` overrides the cut per request:
`"none"` keeps the input whole, `"sentence"` or `"clause"` picks where it may be cut.

**Voice library:** a model that clones a voice can serve one from `voice-dir`. The layout is
audio.cpp's, so one folder serves both:

```
voices/
  narrator.wav            # the clip
  prompt_text             # one line per clip: narrator|What the clip says, word for word.
```

A request's `"voice": "narrator"` then clones `narrator.wav` with its transcript, exactly as
sending them in `references` would. Instructions still direct it on a model that takes both. A
request's own `references` win, and a name the library doesn't hold is the model's own voice
(a library name shadows a built-in voice of the same name). `GET /v1/audio/voices` lists the
library's voices that have both a clip and a transcript, as `{"voices": [...]}`. The model's
built-in voices are not in that list. Their names are in the model's documentation. There is no
default folder.

**Live concurrency tuning:**
```sh
# Global cap (0 = unlimited)
curl -s -X POST localhost:8000/admin/max-in-flight -H 'Content-Type: application/json' -d '{"max_in_flight": 4}'
# Per-model fleet cap
curl -s -X POST localhost:8000/admin/models/qwen3.8-27b/max-in-flight -H 'Content-Type: application/json' -d '{"max_in_flight": 2}'
```

---

## 5. Operations, security and troubleshooting

- **Dashboard and monitoring:** Open `http://localhost:8000/` for live VRAM, throughput, draft acceptance, queue depth and fleet state. Scrape `/metrics` with Prometheus (a Grafana dashboard is in `deploy/grafana/`).
- **Security:** Before you open the server to other machines, set `server.api-key-env`. Admin routes (`/diagnostics`, `/admin/*`, LoRA load/unload, session delete) require loopback or an authenticated API key.
- **Environment variables:**
  - `RADIANCE_HOME`: colon-separated plugin search directories.
  - `RADIANCE_KERNELS`: comma/colon-separated kernel library precedence (overridden by `server.kernels`).
  - `RADIANCE_API_KEY` (or whatever `server.api-key-env` names): server auth token.
  - `RADIANCE_REL_COMPACT_MIN`: minimum sequence length for Inkling 2 relative-attention compaction.
  - `R4D_ATTN_GQ_CHAIN`: `1` enables chained launches for gated decode attention at Flash-Next's four-rank geometry (`attn_decode_gq_`/`ghq_h256_gqa6_bs4_*`) and for its two-rank sparse int8 form (`attn_decode_ghq_h256_gqa12_i8`, at decode heights). The output is byte-identical to plain launches. The engine reads it once per process. Unset uses plain launches.
  - `RADIANCE_DS41_CHAIN`: `1` enables chained launches for DeepSeek V4.1's decode rows (the GGML-coded linears, lm_head, embedding, routed experts up to 4 tokens, small-form `moe_scatter`, `swiglu_clamped`, a layer's elementwise and mHC rows, the scored router, the sparse attention and its indexer, and the three-rank one-shot all-reduce). The output is byte-identical to plain launches. The engine reads it once per process. Unset uses plain launches.
  - `RADIANCE_R4D_CHAIN_SKIP`: comma-separated libr4d row names kept plain for one run, to measure a row's chained form against its plain one without a rebuild.
  - `RADIANCE_DS41_STEP_TRIM`: bit mask of DeepSeek V4.1 step trims, none of which changes an output byte: `1` runs the shared expert's gate_up under the router's projection at decode, `2` has each layer's router write its own row of the routing table (not with the drafter), `4` fills the shared arm's ones plane once a step instead of once a layer. Unset or `0` keeps the stock op program.
  - `RADIANCE_DS41_AR_PCN3`: `1` fuses the all-reduce into `mhc_post_collapse_rmsnorm` at three ranks too, on the exact wire only. Four ranks always fuse. The output is byte-identical to the separate all-reduce.
  - `RADIANCE_R4D_MOE_LIVE`: `n` (>= 1) has the GGML routed-expert kernel walk only experts that have rows when a step has fewer rows than experts (decode), with at least `n` rows of blocks. The tiles and bits are the same. Unset or `0` keeps one block row per expert slot.
  - `RADIANCE_AQL_CHAIN=0`: disable chained launches at the AQL stream layer while keeping kernel arguments in VRAM.
  - `RADIANCE_AQL_CHAIN_FENCE=1`: keep the packet processor's acquire fence on every chained launch (for isolating unfenced launch races).
  - `RADIANCE_AQL_HOST_KARGS=1`: keep kernel arguments in pinned host memory even with a large BAR, to reproduce a small-BAR card.
  - `RADIANCE_AQL_HOST_CHAIN=1`: let chained launches run where kernel arguments are in host memory (they are off by default there, because the chain counter lives in that memory).
  - `RADIANCE_CPU_TAIL=1`: under `expert_tiered`, decode computes the int8 rotated experts that sit in the host pool on the CPU (AVX-512 VNNI) instead of reading them over the link. Off by default; see `docs/CPU-TAIL.md`.
  - `RADIANCE_MOVER_SHARE`: how the engine moves weights. Measured on R9700 only. See [`spec.md` §5.4](../spec.md#mover-on-the-compute-stream).
    - `dma` (default, also when unset or empty): shares the compute stream. The card's DMA engine makes the stage and swap copies out of pinned memory, so copies still overlap compute. Pageable and file-tier stages and the prefill stager stay on the compute stream. Without a DMA queue, `dma` works like `1`.
    - `1`: runs all weight copies on the compute stream.
    - `0`: keeps the mover on its own stream, for diagnosis only.
    - With `--prefix-cache-mib` set, the KV tiers' copies to the host can still cause the slowdown briefly.
  - `HF_TOKEN`: Hugging Face token used by `scripts/hfget.sh` for gated repos.
- **Troubleshooting:**
  - *Unresolved ops at startup:* Check `RADIANCE_HOME`, run `rad-info --plugins`, and make sure that your GPU target matches a built kernel library (`libr4d` for `gfx12`, `libhalo`/`libr3d` for `gfx11`).
  - *Out of memory, or host pin failure:* Check the startup memory ledger. Then lower `max-num-seqs`, `max-model-len`, `host-pool-mib` or `prefix-cache-mib`, or switch `kv-cache-dtype` to `i8`/`i6r`/`i4r`.
  - *Refused legacy container:* Radiance refuses Block-FP8, MXFP4 trunk, M2XFP4 and ParoQuant 1.x containers by name. Use IQ8R, IQR-V4, EXL3-V3, BF16 or GGUF containers.
  - *Self-measurement:* Set `diagnose: /tmp/diag` under a model entry to run the built-in benchmark/parity suite ([`docs/DIAGNOSE.md`](DIAGNOSE.md)).

### API key

Without a key, the server accepts every request and ignores the `Authorization` and `X-Api-Key` headers. With a key, each API call needs `Authorization: Bearer <KEY>` or `X-Api-Key: <KEY>`. Only `/health`, `/v1/health`, `/ping` and the dashboard page (`/` and `/dashboard`) stay open.

There are two options:

- `api-key: <KEY>` puts the key in the config file.
- `api-key-env: RADIANCE_API_KEY` reads it from an environment variable. This keeps the key out of the file and out of process listings. The server does not start if the variable is unset or empty.

```yaml
server:
  host: 0.0.0.0
  port: 8000
  api-key-env: RADIANCE_API_KEY   # or: api-key: your-secret-key
models:
  muse:
    model: /models/muse-glimmer-1.5-30b-superquant-16gb-v1.omni
```

With `radiance-omni run`, pass `--extra-arg '--api-key <KEY>'` or `--extra-arg '--api-key-env RADIANCE_API_KEY'`. The launcher writes the setting to its config file (mode `0600`). `--api-key-env` works only with a native install, because `radiance-omni run --runtime docker` does not pass your environment variables to the container.

To use `api-key-env` in Docker, mount your own `radiance.yaml` and add `-e RADIANCE_API_KEY` to `docker run`. With Compose, use `environment:` ([`docs/DOCKER.md`](DOCKER.md)).
