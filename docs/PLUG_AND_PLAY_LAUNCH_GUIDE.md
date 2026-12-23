# Radiance Omni Plug-and-Play Zero-Config Launch Guide

> **OMNI-ONLY — DO NOT UPSTREAM** (`Omni-Only: true (do not upstream)`)

With **Radiance Omni**'s Wave-3 Plug-and-Play auto-defaults and bundled offline coprocessors, every flagship launch model starts with **1 line and ZERO tuning flags** — and **dynamically adapts from actual live available VRAM and usable System RAM** rather than any hardcoded filename or fixed GPU tier.

---

## One `.omni` File, Any Hardware Layout (Solo OR Multi-Model Co-Resident)

Every hardware auto-default is computed live at load time from **`dp.vram_free`** (actual free VRAM on each assigned card minus `gpu-headroom-mib`/`card-headroom-mib` and `vram_claim`), **usable System RAM** (`MemAvailable` clamped by cgroups minus OS/fleet `host_margin_bytes()` and configured host pools), and **multi-model Fleet broker state**:

- **Solo on `16 GB`, `32 GB`, or `2× 32 GB`:** The exact same `.omni` container scales `prefix-cache-mib` (`4096`/`2048`/`1024`/`512`/`0 MiB`), `checkpoint-draft-window`, `ngram-placement: disk` (lossless BF16 PLE on `qwen4exp`), and KV headroom automatically.
- **Co-resident on a shared GPU (e.g., a `16 GB` `.omni` sharing a `32 GB` GPU with a secondary model):** Radiance Omni detects live free VRAM (`< 75%` of total card VRAM) and remaining usable System RAM, keeps `ngram-placement: disk` (`0 B` VRAM, `0 B` pinned RAM) to protect shared VRAM & System RAM, halves the auto `prefix-cache-mib` claim so the secondary model keeps full host headroom, and lets `vram_budget` fit KV cleanly with zero YAML tweaks.
- **Co-resident across cards on a multi-GPU box (e.g., a `32 GB` `.omni` on GPU 0 of a `2× 32 GB` box alongside a secondary model on GPU 1):** Automatically scopes VRAM probing to GPU 0, respects the Fleet broker's `host_margin()` and `vram_budget` grants, scales `prefix-cache-mib` for fleet siblings, and keeps `ngram-placement: disk` (`0 B` VRAM, `0 B` pinned RAM) across single-GPU and `TP=2` alike — zero manual flags required.

---

## What Turns On Automatically (Zero Manual Flags)

1. **Dynamic Multi-Turn KV Prefix-Cache Acceleration (All Models):**
   - `checkpoint-interval: 512`, `prefix-resume: nearest`, `msg-boundary-ckpt: on`, `checkpoint-draft-window: true` (when a block drafter like DFlash2 is active & usable RAM `>= 8 GiB`), and live-RAM-aware `prefix-cache-mib` (solo: `4096` `>=48 GiB`, `2048` `>=24 GiB`, `1024` `>=16 GiB`, `512` `>=10 GiB`; co-resident/fleet: automatically halved & capped at `2048 MiB` to preserve headroom for sibling models).
   - Automatically suppressed in `--deterministic`, KLD, calibration, and capture runs; globally reversible via `omni-defaults: false` / `--no-omni-defaults`.
2. **Dynamic Available-VRAM Sizing & Verified Per-Model Profiles:**
   - **Lossless BF16 PLE `ngram-placement: disk` (`qwen4exp`, all tiers):** Quantizing the `40–47.7 GiB` PLE n-gram table degrades quality, while pinning it in host RAM (`ram`) burns `40–48 GiB` System RAM and adds `~90s` of cold-start load time with near-zero speed benefit on NVMe SSDs. Defaulting `qwen4exp` to `ngram-placement: disk` uses **`0 B` VRAM**, **`0 B` pinned host RAM**, boots in seconds, preserves **lossless BF16 PLE** across all hardware tiers (`16 GB`, `32 GB`, `2× 32 GB`, co-resident, and `64–96 GB+`), and gracefully falls back to `auto` (`vram` → `ram`) if no host n-gram gather plugin is loaded. Only pass `ngram-placement: ram` explicitly on slow HDDs/SATA SSDs (or `vram` / `auto` if desired). Verified `kv-cache-dtype: i8` (`+0.000056 nats` True-BF16 KL) and official coding sampling defaults (`T=0.6, top_p=0.95, top_k=20`) on Qwen4 / Qwen3.5 / Qwen3.8.
   - **Docker `io_uring` fast path (IMPORTANT):** When running `radiance` inside Docker, always pass **`--security-opt seccomp=unconfined`** so `ngram-placement: disk` uses `io_uring` at full speed instead of falling back to synchronous `pread()` (Docker's default seccomp profile blocks `io_uring_setup` with `Operation not permitted`):
     ```bash
     docker run -d --name radiance --network host --init --ulimit memlock=-1 \
       --device /dev/kfd --device /dev/dri --security-opt seccomp=unconfined \
       --group-add video --group-add render \
       -v /srv/models:/models:ro -v /srv/radiance/radiance.yaml:/etc/radiance/radiance.yaml:ro \
       ghcr.io/rkcth/radiance-omni:latest --config /etc/radiance/radiance.yaml
     ```
   - **All other models (`Qwen3.8-27B`, `Gemma 4`, `Ripple-65B`, `Inkling-2`):** Stay safely on lossless `kv-cache-dtype: bf16` (zero unverified lossy defaults!).
   - **`.omni` Embedded `.hats`, Per-Route Sampling & Opt-In Client-Tools Neutral Pass-Through:** Serving a `.omni` container auto-activates its embedded `.hats` profile, and `Qwen4-35B-A3B` with CAST `.hats` automatically discovers the bundled `$RADIANCE_HOME/vectors/qwen4_cognitive_softshield_v1.bin`. With `omni-defaults: true`, **`hats-route-sampling`** automatically tunes unset sampling per latched prefill route (`.hats` manifest `routes[i].sampling`, or Qwen coding/math `T=0.6` vs. prose/creative `T=1.0`, while API & CLI/`--generation-config` overrides always win), while **`hats-tools-neutral`** defaults strictly **`off`** so real-world coding/agent harnesses always receive full HATS steering alongside caller tools (Guard 2 fence suspension stays active inside `<tool_call>` and code fences; pass `--hats-tools-neutral on` to explicitly opt into neutral pass-through). Opt out of per-route sampling via `--hats-route-sampling off` (or globally via `--no-omni-defaults`).
   - **Opt-In Multilingual Guard:** Add `multilingual-guard: auto` (or `--multilingual-guard auto`) on `Qwen4-35B-A3B` to load the bundled `$RADIANCE_HOME/vectors/qwen4_multilingual_guard_v2b_real.bin` (stays OFF by default).
3. **Bundled 5-Bundle Offline Knowledge Base (85 Source Packs, 38,406 Docs) + Zero-Flag MCP & OpenAI Tool Proxy:**
   - `cmake --install` and official GHCR containers automatically install `cos_exec_cli`, `radiance-coproc-mcp`, `radiance-omni-proxy`, **5 clean domain bundles** (`code`, `cloud_infra`, `db_security`, `science_med`, `world_ref` — `11` compiled bundle/link files unpacking cleanly instead of ~250 loose files, compiling all **85 verified primary-source packs**, **`38,406` docs**, **`84,814` cross-linked edges**, `0` GPL/NC/ND), and `skillpacks/` (`bundle_manifest.json` + **87 lightweight `.skillpack` catalogs & primers**) into `${PREFIX}/share/radiance/{coproc_kb,skillpacks}`.
   - Zero-flag auto-discovery locates everything automatically — just run `radiance-coproc-mcp`! *(Note: slim `FROM scratch` ROCm containers bundle the native `cos_exec_cli` binary + all 5 KB bundles inside `/opt/radiance`, while the pure-stdlib Python `radiance-coproc-mcp` / `radiance-omni-proxy` launchers run on the host or in Python-equipped containers, mirroring `rad-export`.)*

---

## 1-Line Zero-Config Launch Matrix (5 Flagship Models × 3 Hardware Tiers)

Each command generates a clean `radiance.yaml` via `rad-yaml` and starts `radiance` on `:8000` with **zero tuning flags**. (Add `--port 8002` or edit `radiance.yaml` if you prefer another port.)

### 1. `Qwen4-35B-A3B` (Superquant `.omni` / `.rad` + DFlash2 / MTP)

| Hardware Tier | 1-Line Zero-Config Launch Command | What Auto-Configures |
|---|---|---|
| **16 GB GPU** *(RX 9070 / RTX 5070 Ti)* | `rad-yaml -m /models/qwen4-35b-a3b.omni > radiance.yaml && radiance --config radiance.yaml` | `ngram-placement: disk` (lossless BF16 PLE, `0 B` VRAM/`0 B` pinned RAM), `kv-cache-dtype: i8`, official coding sampling (`T=0.6, top_p=0.95, top_k=20`), DFlash2 `d=7 adaptive`, `prefix-cache-mib` from host RAM, `.hats` + SoftShield |
| **32 GB GPU** *(R9700 / RTX 5090)* | `rad-yaml -m /models/qwen4-35b-a3b.omni > radiance.yaml && radiance --config radiance.yaml` | `ngram-placement: disk` (lossless BF16 PLE, instant boot), `kv-cache-dtype: i8`, official coding sampling (`T=0.6, top_p=0.95, top_k=20`), DFlash2 `d=7 adaptive`, `checkpoint-draft-window: true`, `.hats` + SoftShield |
| **Dual 32 GB** *(2× R9700 / 2× 5090)* | `rad-yaml -m /models/qwen4-35b-a3b.omni --tp 2 > radiance.yaml && radiance --config radiance.yaml` | `tp: 2`, `ngram-placement: disk` (lossless BF16 PLE, `0 B` VRAM/`0 B` pinned RAM), `kv-cache-dtype: i8` (`2.09M` KV), official coding sampling (`T=0.6, top_p=0.95, top_k=20`), sharded DFlash2 `d=7 adaptive`, `.hats` + SoftShield |

### 2. `Qwen3.8-27B` (Dense 27B)

| Hardware Tier | 1-Line Zero-Config Launch Command | What Auto-Configures |
|---|---|---|
| **16 GB GPU** | `rad-yaml -m /models/qwen3.8-27b-iq4r.rad > radiance.yaml && radiance --config radiance.yaml` | Safe lossless `bf16` KV, official coding sampling (`T=0.6, top_p=0.95, top_k=20`), Wave-3 multi-turn KV prefix cache |
| **32 GB GPU** | `rad-yaml -m /models/qwen3.8-27b-iq8r.rad > radiance.yaml && radiance --config radiance.yaml` | Safe lossless `bf16` KV, official coding sampling (`T=0.6, top_p=0.95, top_k=20`), `checkpoint-interval: 512`, `prefix-resume: nearest`, `msg-boundary-ckpt: on` |
| **Dual 32 GB** | `rad-yaml -m /models/qwen3.8-27b-iq8r.rad --tp 2 > radiance.yaml && radiance --config radiance.yaml` | `tp: 2`, safe lossless `bf16` KV, hardware-aware host `prefix-cache-mib`, official coding sampling (`T=0.6, top_p=0.95, top_k=20`) |

### 3. `Qwen3.8-Flash-Next` (`qwen35moe` / `qwen4exp` MoE)

| Hardware Tier | 1-Line Zero-Config Launch Command | What Auto-Configures |
|---|---|---|
| **16 GB GPU** | `rad-yaml -m /models/qwen3.8-flash-next.rad > radiance.yaml && radiance --config radiance.yaml` | `ngram-placement: disk` (lossless BF16 PLE, `0 B` VRAM/`0 B` pinned RAM), Wave-3 multi-turn KV prefix cache, official coding sampling (`T=0.6, top_p=0.95, top_k=20`) |
| **32 GB GPU** | `rad-yaml -m /models/qwen3.8-flash-next.rad > radiance.yaml && radiance --config radiance.yaml` | `ngram-placement: disk` (lossless BF16 PLE, instant boot), Wave-3 multi-turn KV prefix cache, official coding sampling (`T=0.6, top_p=0.95, top_k=20`) |
| **Dual 32 GB** | `rad-yaml -m /models/qwen3.8-flash-next.rad --tp 2 > radiance.yaml && radiance --config radiance.yaml` | `tp: 2`, `ngram-placement: disk` (lossless BF16 PLE), sharded DFlash2/MTP, Wave-3 multi-turn KV prefix cache, official coding sampling (`T=0.6, top_p=0.95, top_k=20`) |

### 4. `Gemma-4-31B-it` (Dense) / `Gemma-4-26B-A4B` (MoE)

| Hardware Tier | 1-Line Zero-Config Launch Command | What Auto-Configures |
|---|---|---|
| **16 GB GPU** *(26B-A4B W4 / 31B IQ3)* | `rad-yaml -m /models/gemma-4-26b-a4b.rad > radiance.yaml && radiance --config radiance.yaml` | Safe lossless `bf16` KV, official Gemma 4 sampling (`T=1.0, top_p=0.95, top_k=64`), Wave-3 multi-turn KV prefix cache |
| **32 GB GPU** *(31B W4A8 / 26B-A4B INT8)* | `rad-yaml -m /models/gemma-4-31b-it.rad > radiance.yaml && radiance --config radiance.yaml` | Safe lossless `bf16` KV, official Gemma 4 sampling, hardware-aware host `prefix-cache-mib` |
| **Dual 32 GB** *(31B INT8/BF16)* | `rad-yaml -m /models/gemma-4-31b-it.rad --tp 2 > radiance.yaml && radiance --config radiance.yaml` | `tp: 2`, safe lossless `bf16` KV, official Gemma 4 sampling, Wave-3 multi-turn KV prefix cache |

### 5. `Ripple-65B` (`arch/ricursive` Dense 65B + DFlash2)

| Hardware Tier | 1-Line Zero-Config Launch Command | What Auto-Configures |
|---|---|---|
| **16 GB GPU** *(IQ2/IQ3 + host spill)* | `rad-yaml -m /models/ripple-65b-iq3r.rad > radiance.yaml && radiance --config radiance.yaml` | Safe lossless `bf16` KV, official Ripple sampling (`T=1.0, top_p=0.95`), Wave-3 multi-turn KV prefix cache |
| **32 GB GPU** *(IQ3R / IQ4R)* | `rad-yaml -m /models/ripple-65b-iq4r.rad > radiance.yaml && radiance --config radiance.yaml` | Safe lossless `bf16` KV, DFlash2 `checkpoint-draft-window: true`, official Ripple sampling |
| **Dual 32 GB** *(IQ4R / IQ6R + DFlash2)* | `rad-yaml -m /models/ripple-65b-iq4r.rad --tp 2 > radiance.yaml && radiance --config radiance.yaml` | `tp: 2`, safe lossless `bf16` KV (`--kv-cache-dtype i8` optional for `761K` context), DFlash2 `checkpoint-draft-window: true` |

---

## Attaching the Bundled Offline Coprocessors (`omni_*` Tools + 5 Clean KB Bundles)

All 85 verified primary-source packs (`38,406` docs, `84,814` cross-linked edges) are pre-compiled into **5 clean domain bundles** inside `${PREFIX}/share/radiance/coproc_kb/en/` (`11` files total including `global_crosspack.links.jsonl`):

| Bundle | Files | Scope | Docs |
|---|---|---|---:|
| **`code`** | `code.jsonl` + `code.links.jsonl` | Languages, frameworks, stdlibs, compilers, AI/ML/GPU, web/mobile, gamedev, embedded, shell, git, testing | `19,857` |
| **`cloud_infra`** | `cloud_infra.jsonl` + `cloud_infra.links.jsonl` | Cloud (AWS/GCP), Kubernetes, Docker/OCI, IaC, DevOps, networking/proxies, OS/concurrency, distributed, data eng | `2,595` |
| **`db_security`** | `db_security.jsonl` + `db_security.links.jsonl` | PostgreSQL, SQLite, DuckDB, Valkey, OpenSearch, ORMs, file formats, core RFCs, OWASP, NIST 800-63, CWE | `1,637` |
| **`science_med`** | `science_med.jsonl` + `science_med.links.jsonl` | Physics, chemistry, biology, math, astronomy, earth, materials, medicine, pharmacology, epidemiology, aerospace/safety | `9,128` |
| **`world_ref`** | `world_ref.jsonl` + `world_ref.links.jsonl` | World history, humanities, economics, accounting/GAAP, banking, law, supply chain, ISO codes, music theory, culinary | `4,814` |

### Option A: Zero-Flag MCP Server (Claude Desktop / Cursor / Pi / OpenCode / Any MCP Client)

```bash
radiance-coproc-mcp
```

Add to your MCP client config (zero path flags needed!):
```json
{
  "mcpServers": {
    "radiance-omni": {
      "command": "radiance-coproc-mcp"
    }
  }
}
```

### Option B: Zero-Flag OpenAI Tool Proxy (Works With Any OpenAI Client & Any Model!)

```bash
radiance-omni-proxy --upstream http://127.0.0.1:8000 --port 8003
```

Point any OpenAI-compatible client at `http://127.0.0.1:8003/v1` to get:
- Built-in offline `omni_kb_search`, `omni_kb_get`, `omni_math`, `omni_sym`, `omni_lua` (`0 B` VRAM, 5 bundles / 85 packs / 38,406 docs / 84,814 links)
- **Strict client-tool safety:** caller-supplied `tools` always win on clash and are never intercepted
- **Universal EOS-in-`<think>` recovery:** automatically rescues empty-content `stop` turns with one clean continuation turn
- **Multi-turn context hygiene (`--drop-prior-think auto`):** automatically strips stale `<think>` blocks from completed older tool rounds if approaching context limits (or on HTTP 400 overflow), keeping all `tool_calls` and tool observations intact

### Controlling KB Bundles, Packs, Regions, and Custom Drop-In Packs

Both `radiance-coproc-mcp`, `radiance-omni-proxy`, and `cos_exec_cli` support first-class load-time KB filtering (CLI flags or environment variables):

- **Disable KB completely (`0 ms` KB startup; keeps `omni_math`, `omni_sym`, `omni_lua`, `omni_verify` active):**
  `radiance-coproc-mcp --no-kb` *(or `RADIANCE_KB_ENABLED=0`)*
- **Disable specific bundles, individual subject packs, or jurisdictions (excluded at load time — hidden from search, `omni_kb_get`, `omni_kb_list_packs`, primers, and stripped from `LINKS:`):**
  `radiance-coproc-mcp --disable-packs world_ref` *(or `RADIANCE_KB_DISABLE_PACKS=medicine,law` or `RADIANCE_KB_DISABLE_PACKS=region:US`)*
- **Strict allowlist mode (accepts bundle names, individual packs, or your own custom drop-in packs; if combined with `--disable-packs`, allowlist is applied first then denylist subtracted):**
  `radiance-coproc-mcp --enable-packs code,my_custom_pack` *(or `RADIANCE_KB_ENABLE_PACKS=code,cloud_infra`)*
- **Drop-in custom private or non-English packs (zero compile step):**
  Drop any `.jsonl` file (one `{"id","title","body",...}` JSON object per line, with optional `"lang"`, `"region"`, `"pack"`, `"tags"`) directly into `${PREFIX}/share/radiance/coproc_kb/` alongside the 5 bundles. It is indexed automatically on startup and respects `--enable-packs` / `--disable-packs` by filename stem or `"pack"` field.
- **Language & Jurisdiction Note:** Built-in packs are indexed primarily in English (`36,788` `en`, plus `1,231` `es` and `12` `de` docs) with explicit `"region"` tags (`US`, `EU`, `global`). `omni_kb_search` instructs models to translate non-English queries into English or Latin/scientific terms when searching, note country/jurisdiction on law or finance topics, and answer in the user's language. You can drop in custom non-English or region-specific `.jsonl` packs at any time, or hide US-specific law/tax/civics docs with `--disable-packs region:US`.

---

## Inspecting or Opting Out

- Inspect active auto-defaults live: `curl -s http://127.0.0.1:8000/server_info | jq '.resolved_defaults'`
- Opt into Qwen4 Multilingual Guard: add `multilingual-guard: auto` to `radiance.yaml`
- Opt out of SoftShield only: add `cognitive-softshield: off` to `radiance.yaml`
- Opt out of HATS per-route sampling: add `hats-route-sampling: off` to `radiance.yaml` (or CLI `--hats-route-sampling off`); opt into client-tools neutral pass-through: add `hats-tools-neutral: on` (or CLI `--hats-tools-neutral on`)
- Disable ALL Omni auto-defaults (100% stock upstream behavior): add `omni-defaults: false` (or `RADIANCE_OMNI_DEFAULTS=0`)
- Full reference: [`docs/OMNI_DEFAULTS.md`](OMNI_DEFAULTS.md) · [`data/coproc_kb/PROVENANCE_LICENSES.md`](../data/coproc_kb/PROVENANCE_LICENSES.md)
