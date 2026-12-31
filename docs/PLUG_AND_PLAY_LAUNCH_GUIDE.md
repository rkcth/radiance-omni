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

## What Turns On Automatically in `v3.3.0` (Zero Manual Flags)

1. **Dynamic Multi-Turn KV Prefix-Cache Acceleration (All Models):**
   - Keeps stock `checkpoint-interval: 2048` (preserving full `2048`-token prefill GEMM chunks) while enabling `prefix-resume: nearest`, `msg-boundary-ckpt: on` (exact chat-turn boundary snapshots), `checkpoint-draft-window: true` (when a block drafter like DFlash2 is active & usable RAM `>= 8 GiB`), and live-RAM-aware `prefix-cache-mib` (solo: `4096` `>=48 GiB`, `2048` `>=24 GiB`, `1024` `>=16 GiB`, `512` `>=10 GiB`; co-resident/fleet: automatically halved & capped at `2048 MiB`).
   - Automatically suppressed in `--deterministic`, KLD, calibration, and capture runs; globally reversible via `omni-defaults: false` / `--no-omni-defaults`.
2. **Certified Per-Backend KV Cache, RAM-Aware PLE Placement & Verified Model Profiles:**
   - **Asymmetric `i6-4r` / `i6r` / `i4r` / `fp8` / `bf16` KV Selection:** Automatically picks certified `i6-4r` on `Qwen4-35B-A3B` (`libr4d` + `libbw`/`libbw_ada`), `Qwen3.8-27B` (`libr4d` + `libbw`/`libbw_ada`, auto-promoting to `i4r` on tight 16 GB VRAM), and `Muse-Glimmer-1.5-30B` (`libr4d`, `i6r` on NVIDIA `libbw`); `i6r` on `Qwen3.8-Flash-Next`; `fp8` on `NemoChonk-Nano-95B`; and lossless `bf16` on `Gemma-4-31B-it` and unverified architectures.
   - **RAM-Aware PLE `ngram-placement` (`qwen4exp`):** Automatically pins the PLE n-gram table in host RAM (`ram`) when `host_usable >= PLE + 24 GiB` headroom (e.g., `19.07 GiB` loaded in `6.6 s` on `192 GB` hosts) and seamlessly falls back to lossless `ngram-placement: disk` (`0 B` VRAM, `0 B` pinned RAM) on memory-constrained hosts. Inside Docker, always pass **`--security-opt seccomp=unconfined`** so disk PLE uses Linux `io_uring` at full NVMe speed, plus **`--ulimit core=0:0 -e HSA_ENABLE_COREDUMP=0`**:
     ```bash
     # AMD ROCm:
     docker run -d --name radiance --network host --init --ulimit memlock=-1 \
       --ulimit core=0:0 -e HSA_ENABLE_COREDUMP=0 \
       --device /dev/kfd --device /dev/dri --security-opt seccomp=unconfined \
       --group-add "$(stat -c %g /dev/kfd)" --group-add "$(stat -c %g /dev/dri/renderD128)" \
       -v /srv/models:/models:ro \
       ghcr.io/rkcth/radiance-omni:v3.3.0 /models/qwen4-35b-a3b-superquant-rco43-df2-v4.omni --port 8000

     # NVIDIA RTX 40-series (Ada sm_89) & RTX 50-series / RTX PRO 6000 (Blackwell sm_120):
     docker run -d --name radiance --network host --init --ulimit memlock=-1 \
       --ulimit core=0:0 -e HSA_ENABLE_COREDUMP=0 \
       --gpus all --security-opt seccomp=unconfined \
       -v /srv/models:/models:ro \
       ghcr.io/rkcth/radiance-omni:cuda-v3.3.0 /models/muse-glimmer-1.5-30b-superquant-16gb-v1.omni --port 8000
     ```
   - **Zero-Docker Native Linux Install (No Docker Required!):**
     ```bash
     # Option A — Zero-sudo relocatable .tar.zst (any x86-64 Linux distro; requires zstd):
     curl -fsSL https://raw.githubusercontent.com/rkcth/radiance-omni/main/install.sh | sh -s -- --native --version v3.3.0
     radiance-omni run muse            # auto-picks 16gb SuperQuant vs 32gb m500!
     radiance-omni run qwen4 --profile multi-agent  # data-driven workload profile!
     radiance-omni update --apply      # upgrades existing .omni files via < 8 MiB .omnipatch deltas!

     # Option B — Native .deb package on Ubuntu 22.04+ / Linux Mint 21+ / Debian (swap cuda -> rocm for AMD):
     curl -fLO https://github.com/rkcth/radiance-omni/releases/download/v3.3.0/radiance-omni-cuda_3.3.0-1_amd64.deb
     sudo apt install ./radiance-omni-cuda_3.3.0-1_amd64.deb
     ```
   - **`.omni` Embedded `.hats`, Per-Route Sampling & Anti-Benchmaxxing Policy:** Serving a `.omni` container auto-activates its embedded `auto` `.hats` profile (`Qwen4-35B-A3B` also auto-discovers bundled SoftShield). With `omni-defaults: true`, **`hats-route-sampling`** tunes unset sampling per latched prefill route (while API & CLI overrides always win), and **`hats-tools-neutral`** defaults strictly **`off`** so real-world coding/agent harnesses always receive full HATS steering alongside caller tools (Guard 2 fence suspension stays active inside `<tool_call>` and code fences; pass `--hats-tools-neutral on` to explicitly opt in).
   - **Opt-In Multilingual Guard:** Add `multilingual-guard: auto` (or `--multilingual-guard auto`) on `Qwen4-35B-A3B` to load the bundled `$RADIANCE_HOME/vectors/qwen4_multilingual_guard_v2b_real.bin` (stays OFF by default).
3. **Native C++ In-Runtime `omni_5` Tool Loop (`--omni-tools auto` Default, `0` Python Proxy Procs) + 5-Bundle Offline KB (`38,416` Docs):**
   - In **`v3.2.0`**, `--omni-tools auto` is enabled by default whenever `--omni-defaults` is active: on `Qwen4-35B-A3B` (and on any model with `--omni-tools omni_5`), `radiance` executes `omni_kb_search`, `omni_kb_get`, `omni_math`, `omni_sym`, and sandboxed `omni_lua` (`4` workers, strict 3-FD hygiene) **natively in C++ directly on port `:8000` with zero Python proxy processes**, rescuing length-limit hits cleanly (`0 / 1,324` client truncations on Sealed-Vault QualityBench!).
   - `cmake --install`, GHCR containers, and native Linux `.tar.zst`/`.deb` packages also bundle `cos_exec_cli`, `radiance-coproc-mcp`, `radiance-omni-proxy` (still available if you prefer an external proxy or MCP server), **5 clean domain bundles** (`code`, `cloud_infra`, `db_security`, `science_med`, `world_ref` — **85 verified primary-source packs**, **`38,416` docs**, **`84,814` cross-linked edges**, `0` GPL/NC/ND), and `skillpacks/` into `${PREFIX}/share/radiance/{coproc_kb,skillpacks}`.

4. **New `v3.3.0` Zero-Flag Engine Safeguards & Speed Upgrades:**
   - **Native C++ `Arm B2-Net` Thinking-Only Loop Breaker & Universal Safety Net (`--think-loop-breaker on`, `--think-safety-net on`):** Default-ON across all 4 model families (`Qwen`, `NemoChonk`, `Muse 1.5`, `Gemma 4`), strictly scoped to `<think>`/`[THINK]`/`<|channel>thought` blocks (`0` KV rewind, `0/180` FPR, `0/1,324` empty visible answers on NemoChonk Sealed-Vault; optional `--think-soft-ceiling N`).
   - **Headroom-Gated Multi-Agent Vision Isolation, Rank-0-Only TP ViT & Gemma-4 Hybrid KV Pool Fix:** Automatically keeps vision towers in VRAM only when post-static headroom protects KV & zero expert eviction (otherwise pins in host RAM), caps unset multi-agent `--mm-max-patches` (`4096`/`2048`), runs replicated TP ViT on rank 0 only (saving `852 MiB` on Qwen4 and `3.24 GiB` on Muse 1.5 rank 1), and fixes hybrid SWA+Global KV pool splitting on Gemma 4 (`6.99×` global `bf16` KV to `327.8K` tokens).
   - **Online EWMA Adaptive Causal DFlash2 Depth (`d ∈ {3, 5, 7}`) with Lossless Block Verification:** Auto-enabled on all-VRAM `NemoChonk TP=2` (`+9.9%` `c=1` / peak `429.5 tok/s` / `698.0 tok/s` `c=8`) and `Qwen4 TP=2` (`+8.2%` `c=4`), while keeping `1× 32 GB / 16 GB` `ExpertTiered` on fixed `d=3` for zero regression.
   - **Opt-In `v3.3.0` Power Features:** Quantization-universal runtime LoRA (`--lora` / `--lora-dir` across `IQ4R/5R/6R/8R`, `EXL3/KTQ`, and `W4A8`) and Gemma-4 `PRO-KV` (AMD `libr4d`/`libref`: `--kv-prokv on --kv-sliding-bf16 on --kv-sink-tokens 4 --kv-cache-dtype i4r`, cutting excess `i4r` PPL `-82%` and unlocking `930K` `TP=2` / `401K` `1× 32 GB` global KV).

---

## 1-Line Zero-YAML Launch Matrix (6 Tier-1 Flagship Models × Hardware Tiers)

Every `.omni` bundle launches directly with **zero YAML** (`radiance /models/<file>.omni --port 8000`) or via `radiance-omni run <alias> [--profile balanced|quality|multi-agent|long-context]`!

### 1. `Muse-Glimmer-1.5-30B` (16 GB Calibrated SuperQuant & 32 GB `KTQ m500`)

| Hardware Tier | 1-Line Zero-YAML Launch Command | What Auto-Configures |
|---|---|---|
| **16 GB GPU** *(RX 9070 / RTX 5070 Ti / 4070 Ti Super)* | `radiance /models/muse-glimmer-1.5-30b-superquant-16gb-v1.omni --port 8000` | `kv-cache-dtype: i6-4r` (AMD, `219,184` tok ctx) / `i6r` (NVIDIA), vision in RAM, `seqs=2`, `mb=256`, DFlash2 `d=15`, 4 embedded profiles (`auto` w/ per-route `T=0.6`) |
| **32 GB GPU** *(R9700 / RTX 5090)* | `radiance /models/muse-glimmer-1.5-30b-ktq-m500-tp1-v2.omni --port 8000` | `kv-cache-dtype: i6-4r` (AMD, `1.05M` tok in `4.57 GiB`) / `i6r` (NVIDIA), DFlash2 `d=15`, `checkpoint-interval: 2048`, 4 embedded profiles |

### 2. `Qwen4-35B-A3B` (SuperQuant RCO-4.3 + DFlash2 + Native `omni_5`)

| Hardware Tier | 1-Line Zero-YAML Launch Command | What Auto-Configures |
|---|---|---|
| **16 GB GPU** *(RX 9070 / RTX 5070 Ti)* | `radiance /models/qwen4-35b-a3b-superquant-rco43-df2-v4.omni --port 8000` | `kv-cache-dtype: i6-4r`, RAM-aware PLE (`ram` if `>= PLE + 24 GiB` else `disk`), **native C++ `omni_5` (`38,416` KB docs)**, DFlash2 `d=7 adaptive`, 4 profiles + SoftShield |
| **32 GB GPU** *(R9700 / RTX 5090)* | `radiance /models/qwen4-35b-a3b-superquant-rco43-bf16ple-df2-v4.omni --port 8000` | `kv-cache-dtype: i6-4r`, RAM-aware PLE (`ram` / lossless `disk`), **native C++ `omni_5`**, `checkpoint-interval: 2048`, DFlash2 `d=7 adaptive`, 4 profiles + SoftShield |
| **Dual 32 GB** *(2× R9700 / 2× RTX 5090)* | `radiance /models/qwen4-35b-a3b-superquant-rco43-bf16ple-df2-v4.omni --tp 2 --port 8000` | `tp: 2`, `kv-cache-dtype: i6-4r` (`1,048,744` tok), RAM-aware PLE, **native C++ `omni_5`**, `checkpoint-interval: 2048`, sharded DFlash2 `d=7 adaptive`, 4 profiles + SoftShield |

### 3. `Qwen3.8-27B` (16 GB EXL3 3.50 bpw & 32 GB IQ8R)

| Hardware Tier | 1-Line Zero-YAML Launch Command | What Auto-Configures |
|---|---|---|
| **16 GB GPU** | `radiance /models/qwen3.8-27b-exl3-3.50bpw-16gb-v2.omni --port 8000` | Auto tight-VRAM `i4r` KV (`+90.9%` ctx, unlocks `32K`), `T=0.6`, DFlash2 + Vision in RAM, 4 embedded profiles |
| **32 GB GPU** | `radiance /models/qwen3.8-27b-iq8r-dflash-v3.omni --port 8000` | `kv-cache-dtype: i6-4r` (`202.7K` ctx on 1× 32 GB!), `T=0.6`, DFlash2 + BF16 Vision, 4 embedded profiles |

### 4. `NemoChonk-Nano-95B-A7B` (`IQ8R` + `tlwu` DFlash2 `d=3`)

| Hardware Tier | 1-Line Zero-YAML Launch Command | What Auto-Configures |
|---|---|---|
| **16 GB / 32 GB + 64 GB RAM** | `radiance /models/nemochonk-nano-95b-a7b-iq8r-df2-v2.omni --port 8000` | `expert_tiered`, `fp8` KV, `tlwu` causal DFlash2 `d=3` (`48.8 tok/s` 16 GB / `112.5 tok/s` 32 GB), 4 embedded profiles |
| **Dual 32 GB / 96 GB** | `radiance /models/nemochonk-nano-95b-a7b-iq8r-df2-v2.omni --tp 2 --port 8000` | `fp8` KV (`958.8K` ctx), **`v3.3.0` EWMA DFlash2 (`d∈{3,5,7}`)** + B2-Net loop guard (`78.51%` Macro-5 / `98.33%` AIME / `720.4 tok/s` sustained), 4 embedded profiles |

### 5. `Qwen3.8-Flash-Next` (`IQR-v4` + `incoai` DFlash2 `hc_mean`)

| Hardware Tier | 1-Line Zero-YAML Launch Command | What Auto-Configures |
|---|---|---|
| **Dual 32 GB / 96 GB** | `radiance /models/qwen3.8-next-flash-iqr-v4-df2-v3.omni --tp 2 --port 8000` | `kv-cache-dtype: i6r`, `incoai` DFlash2 `hc_mean` `d=7 adaptive` (`+54.8%` c=4, `+37.0%` `64K` prefill), `checkpoint-interval: 2048`, 4 embedded profiles |

### 6. `Gemma-4-31B-it` (`W4A8 + DFlash`, 2-Profile Bundle)

| Hardware Tier | 1-Line Zero-YAML Launch Command | What Auto-Configures |
|---|---|---|
| **32 GB / Dual 32 GB / 96 GB** | `radiance /models/gemma4-31b-it-w4a8-df-v3.omni --port 8000` | Safe lossless **`bf16` KV** default (`v3.3.0` `6.99×` global KV to `327.8K` tok; AMD `libr4d` opt-in `PRO-KV` to `930K` `TP=2` / `401K` `1×32 GB`), official Gemma 4 sampling (`T=1.0, top_p=0.95, top_k=64`), DFlash `d=15`, **2 embedded profiles (`auto` + `auto_uncensored`)** |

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

### Option B: Optional Standalone OpenAI Tool Proxy (External Proxy Mode)

> **Note (`v3.2.0+`):** You no longer need `radiance-omni-proxy` to use `omni_5` tools — `radiance` now runs `omni_kb_search`, `omni_kb_get`, `omni_math`, `omni_sym`, and sandboxed `omni_lua` **natively in C++ directly on port `:8000`** (`--omni-tools auto` by default, `--omni-tools omni_5` to force on any model). Keep `radiance-omni-proxy` only if you specifically want an external standalone proxy or cross-server wrapper:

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
- Set a server-wide default embedded `.omni` HATS profile: add `hats-profile: "auto_uncensored"` under `models.<name>:` in `radiance.yaml` (or CLI `--hats-profile auto_uncensored`; hyphenated aliases like `auto-uncensored` normalize automatically)
- Disable ALL Omni auto-defaults (100% stock upstream behavior): add `omni-defaults: false` (or `RADIANCE_OMNI_DEFAULTS=0`)
- Full reference: [`docs/OMNI_DEFAULTS.md`](OMNI_DEFAULTS.md) · [`data/coproc_kb/PROVENANCE_LICENSES.md`](../data/coproc_kb/PROVENANCE_LICENSES.md)
