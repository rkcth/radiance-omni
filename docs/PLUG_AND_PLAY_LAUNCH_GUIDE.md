# Launch guide: `.omni` files without configuration

> **OMNI-ONLY: DO NOT UPSTREAM** (`Omni-Only: true (do not upstream)`)

Each Tier-1 `.omni` model starts with one command and no tuning flags. At load time, the engine measures the free VRAM and the usable system RAM and sets its options from those values. It does not use the file name or a fixed GPU size.

[`docs/OMNI_DEFAULTS.md`](OMNI_DEFAULTS.md) is the full reference for the automatic settings.

---

## Launch commands

Run `radiance /models/<file>.omni --port 8000`, or use the CLI: `radiance-omni run <alias> [--profile balanced|quality|multi-agent|long-context]`.

If `radiance` is not installed yet, see [Install](#install).

### 1. `Muse-Glimmer-1.5-30B`

| Hardware | Command | What the engine sets |
|---|---|---|
| 16 GB GPU (RX 9070 / RTX 5070 Ti / 4070 Ti Super) | `radiance /models/muse-glimmer-1.5-30b-superquant-16gb-v1.omni --port 8000` | `kv-cache-dtype: i6-4r` (AMD, 219,184 tokens of context) or `i6r` (NVIDIA), vision in RAM, `seqs=2`, `mb=256`, DFlash2 `d=15`. 4 profiles (`auto` sets `T=0.6` for some routes) |
| 32 GB GPU (R9700 / RTX 5090) | `radiance /models/muse-glimmer-1.5-30b-ktq-m500-tp1-v2.omni --port 8000` | `kv-cache-dtype: i6-4r` (AMD, 1.05M tokens in 4.57 GiB) or `i6r` (NVIDIA), DFlash2 `d=15`, `checkpoint-interval: 2048`. 4 profiles |

The 16 GB file is the Calibrated SuperQuant. The 32 GB file is `KTQ m500`.

### 2. `Qwen4-35B-A3B` (SuperQuant RCO-4.3)

| Hardware | Command | What the engine sets |
|---|---|---|
| 16 GB GPU (RX 9070 / RTX 5070 Ti) | `radiance /models/qwen4-35b-a3b-superquant-rco43-df2-v4.omni --port 8000` | `kv-cache-dtype: i6-4r`, PLE table in RAM or on disk, native C++ `omni_5` (38,406 docs), DFlash2 `d=7 adaptive`. 4 profiles and SoftShield |
| 32 GB GPU (R9700 / RTX 5090) | `radiance /models/qwen4-35b-a3b-superquant-rco43-bf16ple-df2-v4.omni --port 8000` | `kv-cache-dtype: i6-4r`, PLE table in RAM or on disk (lossless), native C++ `omni_5`, `checkpoint-interval: 2048`, DFlash2 `d=7 adaptive`. 4 profiles and SoftShield |
| Dual 32 GB (2× R9700 / 2× RTX 5090) | `radiance /models/qwen4-35b-a3b-superquant-rco43-bf16ple-df2-v4.omni --tp 2 --port 8000` | `tp: 2`, `kv-cache-dtype: i6-4r` (1,048,744 tokens), PLE table in RAM or on disk, native C++ `omni_5`, `checkpoint-interval: 2048`, sharded DFlash2 `d=7 adaptive`. 4 profiles and SoftShield |

### 3. `Qwen3.8-27B`

| Hardware | Command | What the engine sets |
|---|---|---|
| 16 GB GPU | `radiance /models/qwen3.8-27b-exl3-3.50bpw-16gb-v2.omni --port 8000` | `i4r` KV when VRAM is tight (+90.9% context, makes 32K possible), `T=0.6`, DFlash2, vision in RAM. 4 profiles |
| 32 GB GPU | `radiance /models/qwen3.8-27b-iq8r-dflash-v3.omni --port 8000` | `kv-cache-dtype: i6-4r` (202.7K context on 1× 32 GB), `T=0.6`, DFlash2, BF16 vision. 4 profiles |

The 16 GB file is EXL3 at 3.50 bpw. The 32 GB file is IQ8R.

### 4. `NemoChonk-Nano-95B-A7B` (`IQ8R`, `tlwu` DFlash2)

| Hardware | Command | What the engine sets |
|---|---|---|
| 16 GB or 32 GB GPU and 64 GB RAM | `radiance /models/nemochonk-nano-95b-a7b-iq8r-df2-v3.omni --port 8000` | `expert_tiered`, `fp8` KV, causal DFlash2 `d=3` (48.8 tok/s on 16 GB, 112.5 tok/s on 32 GB). 4 profiles |
| Dual 32 GB or 96 GB | `radiance /models/nemochonk-nano-95b-a7b-iq8r-df2-v3.omni --tp 2 --port 8000` | `fp8` KV (958.8K context), EWMA DFlash2 (`d∈{3,5,7}`), B2-Net loop guard. 4 profiles. Result: 78.51% Macro-5, 98.33% AIME, 720.4 tok/s sustained |

### 5. `Qwen3.8-Flash-Next` (`IQR-v4`, `incoai` DFlash2)

| Hardware | Command | What the engine sets |
|---|---|---|
| Dual 32 GB or 96 GB | `radiance /models/qwen3.8-next-flash-iqr-v4-df2-v3.omni --tp 2 --port 8000` | `kv-cache-dtype: i6r`, DFlash2 `hc_mean` `d=7 adaptive` (+54.8% at c=4, +37.0% on 64K prefill), `checkpoint-interval: 2048`. 4 profiles |

### 6. `Gemma-4-31B-it` (`W4A8 + DFlash`)

| Hardware | Command | What the engine sets |
|---|---|---|
| 32 GB, dual 32 GB or 96 GB | `radiance /models/gemma4-31b-it-w4a8-df-v3.omni --port 8000` | Lossless `bf16` KV (`v3.3.0`: 6.99× global KV, up to 327.8K tokens), official Gemma 4 sampling (`T=1.0, top_p=0.95, top_k=64`), DFlash `d=15`. 2 profiles (`auto`, `auto_uncensored`). On AMD `libr4d`, opt-in `PRO-KV` gives 930K with `TP=2` or 401K on 1× 32 GB |

---

## Install

### Native Linux

```bash
# Option A — Zero-sudo relocatable .tar.zst (any x86-64 Linux distro; requires zstd):
curl -fsSL https://raw.githubusercontent.com/rkcth/radiance-omni/main/install.sh | sh -s -- --native --version v3.4.0
radiance-omni run muse            # auto-picks 16gb SuperQuant vs 32gb m500!
radiance-omni run qwen4 --profile multi-agent  # data-driven workload profile!
radiance-omni update --apply      # upgrades existing .omni files via < 8 MiB .omnipatch deltas!

# Option B — Native .deb package on Ubuntu 22.04+ / Linux Mint 21+ / Debian (swap cuda -> rocm for AMD):
curl -fLO https://github.com/rkcth/radiance-omni/releases/download/v3.4.0/radiance-omni-cuda_3.4.0-1_amd64.deb
sudo apt install ./radiance-omni-cuda_3.4.0-1_amd64.deb
```

### Docker

Always pass `--security-opt seccomp=unconfined`, so that Linux `io_uring` can read the PLE table from disk at full NVMe speed. Also pass `--ulimit core=0:0 -e HSA_ENABLE_COREDUMP=0`.

```bash
# AMD ROCm:
docker run -d --name radiance --network host --init --ulimit memlock=-1 \
  --ulimit core=0:0 -e HSA_ENABLE_COREDUMP=0 \
  --device /dev/kfd --device /dev/dri --security-opt seccomp=unconfined \
  --group-add "$(stat -c %g /dev/kfd)" --group-add "$(stat -c %g /dev/dri/renderD128)" \
  -v /srv/models:/models:ro \
  ghcr.io/rkcth/radiance-omni:v3.4.0 /models/qwen4-35b-a3b-superquant-rco43-df2-v4.omni --port 8000

# NVIDIA RTX 40-series (Ada sm_89) & RTX 50-series / RTX PRO 6000 (Blackwell sm_120):
docker run -d --name radiance --network host --init --ulimit memlock=-1 \
  --ulimit core=0:0 -e HSA_ENABLE_COREDUMP=0 \
  --gpus all --security-opt seccomp=unconfined \
  -v /srv/models:/models:ro \
  ghcr.io/rkcth/radiance-omni:cuda-v3.4.0 /models/muse-glimmer-1.5-30b-superquant-16gb-v1.omni --port 8000
```

---

## How the engine adapts to the hardware

The engine reads three values at load time:

- **Free VRAM** (`dp.vram_free`): the free VRAM on each assigned card, minus `gpu-headroom-mib` or `card-headroom-mib`, and minus `vram_claim`.
- **Usable system RAM:** `MemAvailable`, limited by cgroups, minus the margin for the OS and the fleet (`host_margin_bytes()`), and minus the configured host pools.
- **Fleet state:** the other models that the same server manages.

The same `.omni` file then adapts to each layout:

- **One model on 16 GB, 32 GB or 2× 32 GB.** The engine scales `prefix-cache-mib` (`4096`, `2048`, `1024`, `512` or `0` MiB), `checkpoint-draft-window`, the PLE placement on `qwen4exp` and the KV headroom.
- **Two models on one GPU**, for example a 16 GB `.omni` on a 32 GB GPU with a second model. The engine sees that less than 75% of the card's VRAM is free. It halves its automatic `prefix-cache-mib`, so that the second model keeps enough host RAM. `vram_budget` sets the size of the KV cache.
- **One model on each card**, for example a 32 GB `.omni` on GPU 0 and a second model on GPU 1. The engine measures only GPU 0. It respects the fleet's `host_margin()` and `vram_budget`, and scales `prefix-cache-mib` for the other models.

In every layout, if RAM is short, the PLE table stays on disk (`ngram-placement: disk`), which uses `0 B` of VRAM and `0 B` of pinned RAM.

---

## What is on by default in `v3.4.0`

### Prefix cache for multi-turn chats (all models)

- `checkpoint-interval` stays at the stock `2048`, which keeps full 2048-token prefill chunks.
- `prefix-resume: nearest` and `msg-boundary-ckpt: on` take a snapshot at each chat turn and resume from the nearest one.
- `checkpoint-draft-window: true` applies when a block drafter such as DFlash2 is active and at least 8 GiB of RAM is usable.
- `prefix-cache-mib` depends on the usable RAM. With several models, the engine halves the value and limits it to 2048 MiB.

| Usable RAM | `prefix-cache-mib`, one model |
|---|---:|
| `>= 48 GiB` | 4096 |
| `>= 24 GiB` | 2048 |
| `>= 16 GiB` | 1024 |
| `>= 10 GiB` | 512 |

These settings are off in `--deterministic`, KLD, calibration and capture runs.

### KV cache type

| Model | KV type |
|---|---|
| `Qwen4-35B-A3B` | `i6-4r` (`libr4d`, `libbw`/`libbw_ada`) |
| `Qwen3.8-27B` | `i6-4r` (`libr4d`, `libbw`/`libbw_ada`), or `i4r` when 16 GB of VRAM is tight |
| `Muse-Glimmer-1.5-30B` | `i6-4r` on `libr4d`, `i6r` on NVIDIA `libbw` |
| `Qwen3.8-Flash-Next` | `i6r` |
| `NemoChonk-Nano-95B` | `fp8` |
| `Gemma-4-31B-it` and architectures that are not verified | lossless `bf16` |

### PLE table placement (`qwen4exp`)

If the usable RAM is at least the size of the PLE table plus 24 GiB, the engine keeps the table in host RAM (`ram`). For example, a 19.07 GiB table loads in 6.6 s on a 192 GB host. Otherwise the engine reads the lossless table from disk (`ngram-placement: disk`).

### Profiles and sampling

- The `auto` `.hats` profile in the `.omni` file is active. `Qwen4-35B-A3B` also loads the bundled SoftShield.
- `hats-route-sampling` sets the sampling values for each prefill route if the request and the CLI do not set them.
- `hats-tools-neutral` is off, so coding and agent clients that send tools still get full HATS steering. Guard 2 suspends steering inside `<tool_call>` and code fences. To remove task steering when the client sends tools, pass `--hats-tools-neutral on`.

### Native tools (`omni_5`)

- `--omni-tools auto` is the default when `--omni-defaults` is active. It turns the tools on for `Qwen4-35B-A3B`. For any other model, pass `--omni-tools omni_5`.
- The tools are `omni_kb_search`, `omni_kb_get`, `omni_math`, `omni_sym` and the sandboxed `omni_lua` (4 workers, strict 3-FD hygiene). They run in C++ inside `radiance` on port `8000`, with no Python proxy.
- The tool loop also recovers from length limits: 0 / 1,324 client truncations on Sealed-Vault QualityBench (`v3.2.0`).

### Loop breaker and safety net

`--think-loop-breaker on` and `--think-safety-net on` are the defaults for all 4 model families (`Qwen`, `NemoChonk`, `Muse 1.5`, `Gemma 4`). They act only inside `<think>`, `[THINK]` and `<|channel>thought` blocks. Results: `0` KV rewind, 0/180 false positives, and 0/1,324 empty answers on NemoChonk Sealed-Vault. You can also set a limit with `--think-soft-ceiling N`.

### Vision and KV memory

- The vision tower stays in VRAM only if enough room remains for the KV cache and no expert is evicted. Otherwise the engine pins it in host RAM.
- For multi-agent use, the engine limits `--mm-max-patches` to `4096` or `2048` if you do not set it.
- With `TP`, the replicated ViT runs on rank 0 only. This saves 852 MiB on Qwen4 and 3.24 GiB on Muse 1.5 on rank 1.
- On Gemma 4, a fix to the split of the SWA+Global KV pool gives 6.99× global `bf16` KV, up to 327.8K tokens.

### Adaptive DFlash2 depth

An online EWMA picks the causal draft depth (`d ∈ {3, 5, 7}`) with lossless block verification. It is on for these all-VRAM setups:

- `NemoChonk TP=2`: +9.9% at `c=1`, peak 429.5 tok/s, 698.0 tok/s at `c=8`
- `Qwen4 TP=2`: +8.2% at `c=4`

`ExpertTiered` on 1× 32 GB or 16 GB stays at a fixed `d=3`, so its speed does not regress.

### Optional features

- **Multilingual guard** for `Qwen4-35B-A3B`: `multilingual-guard: auto` or `--multilingual-guard auto`. It loads `$RADIANCE_HOME/vectors/qwen4_multilingual_guard_v2b_real.bin`.
- **Runtime LoRA:** `--lora` or `--lora-dir`, on `IQ4R/5R/6R/8R`, `EXL3/KTQ` and `W4A8`.
- **`PRO-KV` for Gemma-4** (AMD `libr4d`/`libref`): `--kv-prokv on --kv-sliding-bf16 on --kv-sink-tokens 4 --kv-cache-dtype i4r`. It cuts excess `i4r` PPL by 82% and gives 930K global KV with `TP=2`, or 401K on 1× 32 GB.

---

## Offline tools and knowledge base

The packages, the GHCR images and `cmake --install` put these files in `${PREFIX}/share/radiance/{coproc_kb,skillpacks}`:

- the tools `cos_exec_cli`, `radiance-coproc-mcp` and `radiance-omni-proxy`
- `skillpacks/`
- 85 knowledge base packs from primary sources (38,406 docs, 84,814 cross-links, `0` GPL/NC/ND)

The packs are in five bundles in `${PREFIX}/share/radiance/coproc_kb/en/` (11 files, with `global_crosspack.links.jsonl`):

| Bundle | Files | Scope | Docs |
|---|---|---|---:|
| `code` | `code.jsonl` + `code.links.jsonl` | Languages, frameworks, stdlibs, compilers, AI/ML/GPU, web/mobile, gamedev, embedded, shell, git, testing | 20,230 |
| `cloud_infra` | `cloud_infra.jsonl` + `cloud_infra.links.jsonl` | Cloud (AWS/GCP), Kubernetes, Docker/OCI, IaC, DevOps, networking/proxies, OS/concurrency, distributed, data engineering | 2,595 |
| `db_security` | `db_security.jsonl` + `db_security.links.jsonl` | PostgreSQL, SQLite, DuckDB, Valkey, OpenSearch, ORMs, file formats, core RFCs, OWASP, NIST 800-63, CWE | 1,639 |
| `science_med` | `science_med.jsonl` + `science_med.links.jsonl` | Physics, chemistry, biology, math, astronomy, earth, materials, medicine, pharmacology, epidemiology, aerospace/safety | 9,128 |
| `world_ref` | `world_ref.jsonl` + `world_ref.links.jsonl` | World history, humanities, economics, accounting/GAAP, banking, law, supply chain, ISO codes, music theory, culinary | 4,814 |

You do not need a proxy or an MCP server to use the tools with `radiance`. Use option A or B only for another client or server.

### Option A: MCP server

This works with Claude Desktop, Cursor, Pi, OpenCode and any other MCP client. It needs no path flags.

```bash
radiance-coproc-mcp
```

Add it to the config of your MCP client:
```json
{
  "mcpServers": {
    "radiance-omni": {
      "command": "radiance-coproc-mcp"
    }
  }
}
```

### Option B: OpenAI tool proxy

Since `v3.2.0`, the tools run inside `radiance`. Use the proxy only if you want a separate process, or a wrapper for another server.

```bash
radiance-omni-proxy --upstream http://127.0.0.1:8000 --port 8003
```

Point an OpenAI-compatible client at `http://127.0.0.1:8003/v1`. The proxy does this:

- It adds the offline `omni_kb_search`, `omni_kb_get`, `omni_math`, `omni_sym` and `omni_lua` tools (`0 B` VRAM).
- It never intercepts tools that the client sends. If two tools have the same name, the client's tool wins.
- If the model stops inside `<think>` with an empty answer, the proxy asks it to continue once.
- With `--drop-prior-think auto`, it removes old `<think>` blocks from completed tool rounds when the context is almost full, or after an HTTP 400 overflow. It keeps all `tool_calls` and tool results.

### Choose knowledge base packs

`radiance-coproc-mcp`, `radiance-omni-proxy` and `cos_exec_cli` accept these flags and environment variables:

| Goal | Flag | Environment variable |
|---|---|---|
| Turn the knowledge base off. `omni_math`, `omni_sym`, `omni_lua` and `omni_verify` stay on | `radiance-coproc-mcp --no-kb` | `RADIANCE_KB_ENABLED=0` |
| Leave out bundles, packs or regions | `radiance-coproc-mcp --disable-packs world_ref` | `RADIANCE_KB_DISABLE_PACKS=medicine,law` or `RADIANCE_KB_DISABLE_PACKS=region:US` |
| Load only the listed bundles, packs or your own packs | `radiance-coproc-mcp --enable-packs code,my_custom_pack` | `RADIANCE_KB_ENABLE_PACKS=code,cloud_infra` |

- Packs that you leave out do not load. They do not appear in search, `omni_kb_get`, `omni_kb_list_packs`, primers or `LINKS:`.
- If you use both flags, `--enable-packs` applies first, and `--disable-packs` then removes packs from that list.

**Add your own pack.** Put a `.jsonl` file in `${PREFIX}/share/radiance/coproc_kb/`. Write one `{"id","title","body",...}` JSON object on each line. `"lang"`, `"region"`, `"pack"` and `"tags"` are optional. The tools index the file at startup. `--enable-packs` and `--disable-packs` find it by file name (without the extension) or by its `"pack"` field.

**Languages and regions.** Most docs are in English (37,163 `en`, 1,231 `es`, 12 `de`), and each has a `"region"` tag (`US`, `EU`, `global`). `omni_kb_search` tells the model to do three things:

- translate other languages into English or Latin/scientific terms before it searches
- name the country or jurisdiction for law and finance
- answer in the user's language

To hide US law, tax and civics docs, use `--disable-packs region:US`.

---

## Inspect or turn off the defaults

- See the active values: `curl -s http://127.0.0.1:8000/server_info | jq '.resolved_defaults'`
- Turn everything off (stock upstream behaviour): `omni-defaults: false`, `--no-omni-defaults` or `RADIANCE_OMNI_DEFAULTS=0`
- Turn SoftShield off: `cognitive-softshield: off` in `radiance.yaml`
- Turn sampling per route off: `hats-route-sampling: off` or `--hats-route-sampling off`
- Run another profile for every request: `hats-profile: auto_uncensored` under `models.<name>:`, or `--hats-profile auto_uncensored`
- Turn neutral client tools on: `hats-tools-neutral: on` or `--hats-tools-neutral on`

For the licenses of the packs, see [`data/coproc_kb/PROVENANCE_LICENSES.md`](../data/coproc_kb/PROVENANCE_LICENSES.md).
