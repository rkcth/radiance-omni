# Several models on one server (fleet)

Radiance serves multiple models from one process behind one port (`radiance --config radiance.yaml`). It loads a model when a request needs it, and parks or unloads it when another model needs the cards. A fault in one model does not stop the server.

---

## Architecture

- **One front, one engine per resident model:** The HTTP front accepts requests, routes them by `model` (or `aliases` / `pool:` virtual ID), and hands them to the model's `Engine`.
- **Card ledger (fixed vs. flex memory):**
  - *Fixed* memory is a model's weights, activations and minimum KV floor.
  - *Flex* memory is extra KV cache beyond the floor. The fleet shrinks flex pools before it evicts another resident model, so several smaller models can share a card.
- **Parking and eviction:** When a requested model needs VRAM held by an idle model, the fleet either parks the idle model or unloads it. Parking moves the weights to host RAM or `memory.disk-tier`, so the model comes back fast.
- **Fault isolation:** If a worker faults during load or serving, the fleet marks it as failed and unloads it. The other models continue to serve.
- **Hot reload:** Send `SIGHUP` or `POST /admin/reload` to read `radiance.yaml` again. This adds and removes models and updates fleet settings without a restart of the front.

---

## Configuration (`radiance.yaml`)

```yaml
server:
  host: 0.0.0.0
  port: 8000
  api-key-env: RADIANCE_API_KEY

cards: all                # or [0, 1]

memory:
  gpu-headroom-mib: 96
  host-mib: 49152
  disk-tier: /var/lib/radiance/tier
  queue-reserve: 8        # keep >= 8 on fleets that park models

scheduler:
  load-timeout: 300s
  drain-timeout: 30s
  swap-hold: 60s          # keep a busy model resident at least 60s before swapping
  max-in-flight: 0        # global concurrent request cap (0 = unlimited)
  warm-up: true

defaults:
  kv-cache-dtype: i8
  ttl: 15m                # unload/park after 15m idle

models:
  qwen-27b:
    model: /models/qwen3.8-27b-iq8r-dflash.rad
    aliases: ["default", "chat"]
    pool: coding          # virtual pool ID: clients can send "model": "pool:coding"
    tp: 2
    priority: 10
    pin: false            # true = never evict
    park: ram             # ram | disk | unload
    flex: true            # allow KV pool to flex when sharing cards
    max-in-flight: 8      # per-model concurrency override
    max-num-seqs: 16
    max-model-len: 131072
    metadata:             # your own notes, on the model's card as-is
      display_name: Qwen 3.8 27B
      tags: [chat, coding]
    plugin-options:       # settings plugins declare (docs/GUIDE.md); over a top-level plugin-options
      exl3i: { int8-verify: "on" }

  minicpm:
    model: /models/minicpm5-2b-iq8r.rad
    pool: coding
    tp: 1
    cards: [0]            # restrict to specific card(s)
    pin: true

  summarize:                   # not a model: a virtual id that routes to pool
    pool: [qwen-27b, minicpm]  # prefers warm member, else in order
    aliases: [assist]

  klein:                       # one model in two placements, chosen per request
    pool: [klein-fast, klein-1card]
    pool-spill: 2              # a member holding 2 requests sends new ones on (default 0: never)

groups:
  pair:
    together: [qwen-27b, minicpm]     # load and park together
  heavy:
    exclusive: [qwen-27b, video-gen]  # never resident at the same time
```

An optional `capabilities:` mapping on a model supplies static fields to `/v1/models` and `/v1/models/{id}` before the model has opened. Use the same capability names as a loaded card, for example `capabilities: {video_generation: true, video_fps_num: 24, video_fps_den: 1}`. Leave out limits that you cannot verify. Once the model opens, the server's own capabilities take precedence. They stay available after the model is parked or unloaded. A request for a card never loads the model.

With `server.capabilities-cache: FILE`, each model's capabilities from its last open are written to that file and describe its cold card after a restart, below a declared `capabilities:` mapping. An entry is used only while the engine's version and the model's configuration, cards and file size and modification time are unchanged, so a model needs one load after it is added or changed, or after an upgrade. Put the file on storage that outlives the process.

A generator that is not open answers `GET /v1/loras` from its configuration without loading: the `.safetensors` files under its `lora-dir` and the adapters `lora:` names. It counts as a generator once its capabilities are known, declared or from an earlier open; adapters loaded or unloaded at runtime show once it opens.

A `<stem>.metadata.json` beside an adapter's `<stem>.safetensors`, the file ComfyUI-Lora-Manager keeps, appears untouched as that adapter's `metadata` in `GET /v1/loras`, open or not, for example `{"id": "style/ink", "object": "lora", "metadata": {...}}`. Radiance does not read its keys. The file is read on each listing; one that is missing, over 1 MiB or not a JSON object leaves `metadata` out, and the last two are logged.

### Fleet features

- **Virtual pool ids (`pool:`):** Tag multiple models with the same `pool: <name>`. A client requesting `"model": "pool:<name>"` goes to the pool member that is resident, which avoids an unnecessary swap. If none is loaded, the member with the highest priority loads.
- **Swap hold (`scheduler.swap-hold`):** After a model serves a request, it stays resident for at least `swap-hold` before another model can evict it. This prevents constant swaps under mixed traffic.
- **Live concurrency caps (`max-in-flight`):** Set `scheduler.max-in-flight` for all models or `models.<id>.max-in-flight` for one. To change them while the server runs, use `POST /admin/max-in-flight` and `POST /admin/models/:name/max-in-flight`.
- **Two models on one card:** This works if the fixed memory of both fits in VRAM, with `gpu-headroom-mib` left free, and `flex: true` is set. The KV pools then share the rest of the card.
- **Model metadata (`metadata:`):** A mapping of your own keys on a model or virtual id, with any YAML values (scalars, lists, mappings). Its `/v1/models` cards, and its aliases' cards, carry it as a top-level `metadata` object, whether the model is cold, parked or resident. A client can therefore keep display names and hints in the fleet file. Radiance never reads it, a change applies on reload without touching the engine, and it cannot be a default.

### Pool routing

A request naming a virtual id reaches a member by these rules, in order:

1. **Fit:** only members whose card would accept the request are considered: the output size against `image_max_output_pixels`, pictures against `image_edit` and `image_max_ref_images`, adapters against `loras`, and a video's `seconds` against `video_max_frames`. A limit the card does not state, or a member never loaded, accepts. When no member fits and the pool's card refuses the request, the error gives the pool's limit. Otherwise all members stay in, and the chosen one refuses the request as it would by its own name.
2. **Priority:** a request with a negative `priority` rides the first resident member, else one loading, else the first member, and never spills.
3. **Placement:** a resident member answers, the first listed winning among several. When none is resident or loading, the first member that fits beside busy work loads rather than simply the first: its load's own plan, with every busy model, pin, swap-hold, higher priority and busy `exclusive` partner kept in place (idle models may still give way). When none fits that way, the first member loads.
4. **Spill (`pool-spill: N`, default 0: off):** when the resident member holds N or more requests, in flight or queued, new ones go to another member that is resident below N, loading, or fits beside busy work as in rule 3. Requests already on a member stay there, and new ones return to the first member once it is below N.

Once a waiting request's member is chosen it moves only to a member that opens or starts loading first. A request that names a member directly still forces it. The virtual id's card in `GET /v1/models` lists the members as `pool` and names the member a request would reach now as `routes_to`; its capabilities are that member's, but the limits in rule 1 are the widest that any member's known card states. A response names the member that served it in `model`. A pool of one model's `tp: 2` and `tp: 1` entries (`klein` above) serves it across both cards when they are free and on one card when the other is busy.

---

## Fleet admin API

All fleet admin endpoints require loopback access or a valid API key:

| Method & Path | Action |
|---|---|
| `GET /admin/fleet` | Inspect fleet state, resident/parked models, card ledger and queue depths |
| `POST /admin/reload` | Hot-reload `radiance.yaml` (same as `SIGHUP`) |
| `POST /admin/reload/check` | Validate a candidate `radiance.yaml`, sent as the request body, with reload's checks against the running fleet; writes nothing and changes nothing. `200 {"models": [ids], "virtual": [names]}`, or `400` with the reason reload would refuse it. Like `--check`, it does not open model files |
| `POST /admin/max-in-flight` | Set live global concurrency cap (`{"max_in_flight": N}`, `0` clears) |
| `POST /admin/prefix-cache/save` | Dump resident prefix cache and checkpoints to disk on demand |
| `POST /admin/models/:name/load` | Explicitly load a model |
| `POST /admin/models/:name/park` | Park a resident model |
| `POST /admin/models/:name/unload` | Unload a model and free its resources |
| `POST /admin/models/:name/pin` | Pin a model so the scheduler never evicts it |
| `POST /admin/models/:name/unpin` | Remove pin |
| `POST /admin/models/:name/max-in-flight` | Set live concurrency cap (`{"max_in_flight": N}`) |

While a model loads, its `/admin/fleet` row and its card in `GET /v1/models` carry `load_progress`, for example `{"phase": "reading", "read_bytes": 21474836480, "total_bytes": 53687091200}`. `phase` is `preparing` (devices, kernels and the plan, before any weight is read), `reading` (its weights, from the container or a checkpoint) or `starting` (its cache and contexts, until it serves). `read_bytes` and `total_bytes` appear once the read is planned and stand still outside `reading`; from a checkpoint they count what is handed to the workers that read it, up to 4 GiB ahead of them. A model that is not loading has no `load_progress`.

---

## Current limits

- Each YAML entry has a fixed `tp` and `cards`. A `tp: 2` entry does not shrink to `tp: 1` when one card is busy.
- A change to `server.host`, `server.port`, `cards` or `memory.queue-reserve` needs a restart of the process. `POST /admin/reload` updates `models:`, `defaults:`, `groups:` and tunable `scheduler:` keys.
- A model can drop to about half its decode speed after another model on the same cards serves a request, in this process or another one, and stay slow until the process exits. The default, `RADIANCE_MOVER_SHARE=dma`, avoids it. `0` is for diagnosis only. `1` also avoids it, at the cost of the overlap of weight copies with compute. With a host prefix-cache tier, its copies out can still bring the slowdown back while one is pending. Measured on R9700 only.[^mover-share]
- Before the fleet evicts or unloads a model, it waits up to `scheduler.drain-timeout` for active requests to finish.

[^mover-share]: Cause, fix and cost: [`spec.md` §5.4, Mover on the compute stream](../spec.md#mover-on-the-compute-stream). Setting it: [`GUIDE.md`, Environment Variables](GUIDE.md#5-operations-security-and-troubleshooting).
