# Radiance Omni Plug-and-Play Zero-Config Launch Guide

> **OMNI-ONLY — DO NOT UPSTREAM** (`Omni-Only: true (do not upstream)`)

With **Radiance Omni**'s Wave-3 Plug-and-Play auto-defaults and bundled offline coprocessors, every flagship launch model starts with **1 line and ZERO tuning flags** — and **dynamically adapts from actual live available VRAM and usable System RAM** rather than any hardcoded filename or fixed GPU tier.

---

## One `.omni` File, Any Hardware Layout (Solo OR Multi-Model Co-Resident)

Every hardware auto-default is computed live at load time from **`dp.vram_free`** (actual free VRAM on each assigned card minus `gpu-headroom-mib`/`card-headroom-mib` and `vram_claim`), **usable System RAM** (`MemAvailable` clamped by cgroups minus OS/fleet `host_margin_bytes()` and configured host pools), and **multi-model Fleet broker state**:

- **Solo on `16 GB`, `32 GB`, or `2× 32 GB`:** The exact same `.omni` container scales `prefix-cache-mib` (`4096`/`2048`/`1024`/`512`/`0 MiB`), `checkpoint-draft-window`, `ngram-placement`, and KV headroom automatically.
- **Co-resident on a shared GPU (e.g., a `16 GB` `.omni` sharing a `32 GB` GPU with a secondary model):** Radiance Omni detects live free VRAM (`< 75%` of total card VRAM) and remaining usable System RAM, keeps `ngram-placement: ram` to protect shared VRAM, halves the auto `prefix-cache-mib` claim so the secondary model keeps full host headroom, and lets `vram_budget` fit KV cleanly with zero YAML tweaks.
- **Co-resident across cards on a multi-GPU box (e.g., a `32 GB` `.omni` on GPU 0 of a `2× 32 GB` box alongside a secondary model on GPU 1):** Automatically scopes VRAM probing to GPU 0, respects the Fleet broker's `host_margin()` and `vram_budget` grants, scales `prefix-cache-mib` for fleet siblings, and keeps `ngram-placement: ram` on GPU 0 (or even under `TP=2` if per-card claimable VRAM drops below `20 GiB`) — zero manual flags required.

---

## What Turns On Automatically (Zero Manual Flags)

1. **Dynamic Multi-Turn KV Prefix-Cache Acceleration (All Models):**
   - `checkpoint-interval: 512`, `prefix-resume: nearest`, `msg-boundary-ckpt: on`, `checkpoint-draft-window: true` (when a block drafter like DFlash2 is active & usable RAM `>= 8 GiB`), and live-RAM-aware `prefix-cache-mib` (solo: `4096` `>=48 GiB`, `2048` `>=24 GiB`, `1024` `>=16 GiB`, `512` `>=10 GiB`; co-resident/fleet: automatically halved & capped at `2048 MiB` to preserve headroom for sibling models).
   - Automatically suppressed in `--deterministic`, KLD, calibration, and capture runs; globally reversible via `omni-defaults: false` / `--no-omni-defaults`.
2. **Dynamic Available-VRAM Sizing & Verified Per-Model Profiles:**
   - **Live Claimable-VRAM `ngram-placement: ram` (`qwen4exp`):** Automatically engages whenever actual claimable VRAM is `< 48 GiB` on a single card (`16 GB`, `24 GB`, `32 GB`, shared `32 GB`/`64 GB`, or GPU 0 of a `2× 32 GB` box) OR `< 20 GiB/card` on `TP >= 2` (e.g., `2× 16 GB` or co-resident `2× 32 GB`) and usable System RAM is `>= 12 GiB` (while idle solo `64 GB+` and solo `2× 24 GB` / `2× 32 GB` stay `auto`) — with automatic fallback to `vram` → `disk` if host RAM tightens mid-load. Verified `kv-cache-dtype: i8` (`+0.000056 nats` True-BF16 KL) on `qwen4exp`.
   - **All other models (`Qwen3.8-27B`, `Gemma 4`, `Ripple-65B`, `Inkling-2`):** Stay safely on lossless `kv-cache-dtype: bf16` (zero unverified lossy defaults!).
   - **`.omni` Embedded `.hats` & Bundled SoftShield:** Serving a `.omni` container auto-activates its embedded `.hats` profile, and `Qwen4-35B-A3B` with CAST `.hats` automatically discovers the bundled `$RADIANCE_HOME/vectors/qwen4_cognitive_softshield_v1.bin`.
   - **Opt-In Multilingual Guard:** Add `multilingual-guard: auto` (or `--multilingual-guard auto`) on `Qwen4-35B-A3B` to load the bundled `$RADIANCE_HOME/vectors/qwen4_multilingual_guard_v2b_real.bin` (stays OFF by default).
3. **Bundled 85-Pack Cross-Linked Offline Knowledge Base + Zero-Flag MCP & OpenAI Tool Proxy:**
   - `cmake --install` and official GHCR containers automatically install `cos_exec_cli`, `radiance-coproc-mcp`, `radiance-omni-proxy`, **85 verified primary-source KB packs (`38,031` docs, `58,185` cross-linked edges, 0 GPL/NC/ND)**, and **87 `.skillpack`s** into `${PREFIX}/share/radiance/{coproc_kb,skillpacks}`.
   - Zero-flag auto-discovery locates everything automatically — just run `radiance-coproc-mcp`! *(Note: slim `FROM scratch` ROCm containers bundle the native `cos_exec_cli` binary + all 85 KB packs inside `/opt/radiance`, while the pure-stdlib Python `radiance-coproc-mcp` / `radiance-omni-proxy` launchers run on the host or in Python-equipped containers, mirroring `rad-export`.)*

---

## 1-Line Zero-Config Launch Matrix (5 Flagship Models × 3 Hardware Tiers)

Each command generates a clean `radiance.yaml` via `rad-yaml` and starts `radiance` on `:8000` with **zero tuning flags**. (Add `--port 8002` or edit `radiance.yaml` if you prefer another port.)

### 1. `Qwen4-35B-A3B` (Superquant `.omni` / `.rad` + DFlash2 / MTP)

| Hardware Tier | 1-Line Zero-Config Launch Command | What Auto-Configures |
|---|---|---|
| **16 GB GPU** *(RX 9070 / RTX 5070 Ti)* | `rad-yaml -m /models/qwen4-35b-a3b.omni > radiance.yaml && radiance --config radiance.yaml` | `ngram-placement: ram`, `kv-cache-dtype: i8`, DFlash2 `d=7 adaptive`, `prefix-cache-mib` from host RAM, `.hats` + SoftShield |
| **32 GB GPU** *(R9700 / RTX 5090)* | `rad-yaml -m /models/qwen4-35b-a3b.omni > radiance.yaml && radiance --config radiance.yaml` | `ngram-placement: ram`, `kv-cache-dtype: i8`, DFlash2 `d=7 adaptive`, `checkpoint-draft-window: true`, `.hats` + SoftShield |
| **Dual 32 GB** *(2× R9700 / 2× 5090)* | `rad-yaml -m /models/qwen4-35b-a3b.omni --tp 2 > radiance.yaml && radiance --config radiance.yaml` | `tp: 2`, `kv-cache-dtype: i8` (`2.09M` KV), sharded DFlash2 `d=7 adaptive`, full VRAM n-gram auto, `.hats` + SoftShield |

### 2. `Qwen3.8-27B` (Dense 27B)

| Hardware Tier | 1-Line Zero-Config Launch Command | What Auto-Configures |
|---|---|---|
| **16 GB GPU** | `rad-yaml -m /models/qwen3.8-27b-iq4r.rad > radiance.yaml && radiance --config radiance.yaml` | Safe lossless `bf16` KV, official sampling (`T=1.0, top_p=0.95, top_k=20`), Wave-3 multi-turn KV prefix cache |
| **32 GB GPU** | `rad-yaml -m /models/qwen3.8-27b-iq8r.rad > radiance.yaml && radiance --config radiance.yaml` | Safe lossless `bf16` KV, official sampling, `checkpoint-interval: 512`, `prefix-resume: nearest`, `msg-boundary-ckpt: on` |
| **Dual 32 GB** | `rad-yaml -m /models/qwen3.8-27b-iq8r.rad --tp 2 > radiance.yaml && radiance --config radiance.yaml` | `tp: 2`, safe lossless `bf16` KV, hardware-aware host `prefix-cache-mib`, official sampling |

### 3. `Qwen3.8-Flash-Next` (`qwen4exp` MoE)

| Hardware Tier | 1-Line Zero-Config Launch Command | What Auto-Configures |
|---|---|---|
| **16 GB GPU** | `rad-yaml -m /models/qwen3.8-flash-next.rad > radiance.yaml && radiance --config radiance.yaml` | `ngram-placement: ram`, `kv-cache-dtype: i8`, Wave-3 multi-turn KV prefix cache, official Qwen4 sampling |
| **32 GB GPU** | `rad-yaml -m /models/qwen3.8-flash-next.rad > radiance.yaml && radiance --config radiance.yaml` | `ngram-placement: ram`, `kv-cache-dtype: i8`, Wave-3 multi-turn KV prefix cache, official Qwen4 sampling |
| **Dual 32 GB** | `rad-yaml -m /models/qwen3.8-flash-next.rad --tp 2 > radiance.yaml && radiance --config radiance.yaml` | `tp: 2`, `kv-cache-dtype: i8`, sharded DFlash2/MTP, Wave-3 multi-turn KV prefix cache |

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

## Attaching the Bundled Offline Coprocessors (`omni_*` Tools + 85 KB Packs)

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
- Built-in offline `omni_kb_search`, `omni_kb_get`, `omni_math`, `omni_sym`, `omni_lua` (`0 B` VRAM, 85 packs / 38,031 docs / 58,185 links)
- **Strict client-tool safety:** caller-supplied `tools` always win on clash and are never intercepted
- **Universal EOS-in-`<think>` recovery:** automatically rescues empty-content `stop` turns with one clean continuation turn
- **Multi-turn context hygiene (`--drop-prior-think auto`):** automatically strips stale `<think>` blocks from completed older tool rounds if approaching context limits (or on HTTP 400 overflow), keeping all `tool_calls` and tool observations intact

---

## Inspecting or Opting Out

- Inspect active auto-defaults live: `curl -s http://127.0.0.1:8000/server_info | jq '.resolved_defaults'`
- Opt into Qwen4 Multilingual Guard: add `multilingual-guard: auto` to `radiance.yaml`
- Opt out of SoftShield only: add `cognitive-softshield: off` to `radiance.yaml`
- Disable ALL Omni auto-defaults (100% stock upstream behavior): add `omni-defaults: false` (or `RADIANCE_OMNI_DEFAULTS=0`)
- Full reference: [`docs/OMNI_DEFAULTS.md`](OMNI_DEFAULTS.md) · [`data/coproc_kb/PROVENANCE_LICENSES.md`](../data/coproc_kb/PROVENANCE_LICENSES.md)
