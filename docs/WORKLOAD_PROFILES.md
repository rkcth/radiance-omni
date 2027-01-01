# Workload profiles and auto-update (OMNI-ONLY)

> **OMNI-ONLY: DO NOT UPSTREAM** (`Omni-Only: true (do not upstream)`)

A workload profile is a set of launch flags for one kind of use. It sets concurrency, KV cache precision, test-time compute (TTC), vision limits and KV streaming from host RAM. The values depend on the model and the VRAM size (16 GB, 32 GB, 64 GB, 96 GB).

`radiance-omni` reads the profiles from a JSON manifest, `docs/omni_manifest.json`. A new `.omni` model needs only a new manifest entry, not a new engine build.

---

## 1. Quick start

```sh
# Balanced default (~2 concurrent agents per 16 GB VRAM)
radiance-omni run muse

# Peak quality (higher-precision KV only where measurable KLD exists)
radiance-omni run muse --profile quality

# High-concurrency multi-agent throughput (aliases: heavy-multi-agent, agents)
radiance-omni run qwen4 --profile multi-agent
radiance-omni run qwen4 --profile agents --dry-run

# Maximum per-session context window + host-RAM kvstream spillover hints
radiance-omni run qwen3.8-27b --profile long-context --dry-run

# Inspect all curated models and resolved flags for your detected GPUs
radiance-omni models --profile multi-agent
radiance-omni models --profile quality --json
```

---

## 2. The four profiles

| Profile | Aliases | Use it for |
|---|---|---|
| `balanced` (default) | `default` | About 2 agents for each 16 GB of VRAM |
| `quality` | `max-quality`, `fidelity` | Fewer requests at once, with higher precision |
| `multi-agent` | `heavy-multi-agent`, `agents` | At least 2 agents for each 16 GB of VRAM |
| `long-context` | `long`, `longctx`, `mega-context` | 1 or 2 sessions with a very long context |

Concurrent requests by VRAM size:

| Profile | 16 GB | 32 GB | 64 GB | 96 GB |
|---|---:|---:|---:|---:|
| `balanced` | 2 | 4 | 8 | 12 |
| `quality` | 1 | 2 | 2 | 4 |
| `multi-agent` (depends on the model) | 2 to 4 | 4 to 8 | 8 to 16 | 12 to 16 |

### `balanced`

Each model keeps its verified KV type (`i6-4r`, `i6r`, `fp8` or `bf16`). The engine's DirectOmni defaults — including the hardware-aware Vision Tower Policy (`<= 18 GiB` VRAM & `< 56 GiB` RAM auto-disables vision `mm-max-patches=0`; `<= 18 GiB` VRAM & `>= 56 GiB` RAM uses `vision-tower-placement=ram`; `>= 22 GiB` VRAM uses `vram`) and the 4-step Zero-OOM Desktop Auto-Fit Ladder — apply automatically, and no extra YAML is needed.

### `quality`

- The profile raises KV precision only where a loss (KLD) can be measured. Muse 1.5 uses `i8` on 16 GB and `bf16` on 32 GB. Flash-Next uses `bf16`.
- Qwen4, Qwen3.8-27B, NemoChonk and Gemma 4 have no measurable KV loss. They keep the same KV as `balanced`, so no VRAM is wasted.
- If VRAM and disk space allow, the profile prefers a model variant with higher precision.
- Full context and verified HATS/CAST steering stay on.

### `multi-agent`

- **KV:** compact verified types. `i4r` on Qwen4 and Qwen3.8-27B with 16 GB, `i6-4r` on Muse and on 32 GB+, `fp8` on NemoChonk, `bf16` on Gemma 4. It also sets `max-num-batched-tokens: 4096`.
- **TTC:** off, because it lowers throughput (`--ttc-default-mode off`, `--ttc-max-n 1`, `--ttc-route-n 1`).
- **Multi-turn cache:** `msg-boundary-ckpt: on`, `prefix-resume: nearest`, `omni-drop-prior-think: auto`.
- **Vision:** only on models with `has_vision: true`, and not if you pass `--mm-max-patches 0`. Hardware-aware policy applies automatically:
  - **`<= 18 GiB` VRAM and `< 56 GiB` RAM:** vision is auto-disabled (`mm-max-patches=0`) and implicit `vision-tower-placement=ram` is suppressed to prevent paging/OOM on 16 GB VRAM / 32 GB RAM PCs (explicit user overrides still win).
  - **`<= 18 GiB` VRAM and `>= 56 GiB` RAM:** `vision-tower-placement: ram` with `mm-max-patches: 2048`.
  - **`>= 22 GiB` VRAM (32 GB+ tiers):** `mm-max-patches: 4096`, with `vision-tower-placement: vram` when VRAM headroom fits the tower and KV cache (otherwise `ram`).

### `long-context`

- **Context:** 128K on 16 GB, 256K on 32 to 64 GB, 512K on 96 GB.
- **KV:** the most compact type that passed the long-context retrieval test (NIAH): `i4r`, `i6-4r`, `fp8` or `bf16`.
- **Host RAM:** if the host has enough RAM for the model, the profile adds `kvstream` hints (`kv-resident`, `kv-host-tokens`). It leaves them out if RAM is low or unknown.

### What a profile never changes

No profile turns off `omni_*` tools, removes offline knowledge bases or sets `--hats-tools-neutral on`. The manifest check has an allowlist of safe tuning flags. It rejects flags that turn off tools, set `--hats-tools-neutral`, cross a network boundary or name an executable path.

By default, the engine keeps `omni_5` on for Qwen4 and HATS/CAST steering on for all models. To turn on the native C++ `omni_5` tools for any model, pass `--with-tools`.

---

## 3. Override a profile

A CLI flag or `--extra-arg` that you pass always replaces the profile's value. You can repeat `--extra-arg`.

```sh
# Override specific knobs on top of a profile
radiance-omni run qwen4 --profile multi-agent \
  --max-num-seqs 6 \
  --mm-max-patches 2048 \
  --vision-tower-placement ram \
  --dry-run

# Or pass arbitrary engine flags via repeatable --extra-arg
radiance-omni run muse --profile quality \
  --extra-arg="--kv-cache-dtype i8" \
  --extra-arg --max-model-len --extra-arg 65536 \
  --dry-run
```

How the launcher starts the engine depends on the flags:

- **Only DirectOmni flags** (such as the default `balanced`): it runs `radiance <model.omni> ...`.
- **Other engine keys** (`--kv-cache-dtype`, `--mm-max-patches`, `--vision-tower-placement`, `--kv-resident`, `--max-num-batched-tokens`, `--ttc-default-mode` and others): it writes a private config file (mode `0600`) and passes it with `--config`.

The file is `$XDG_CACHE_HOME/radiance-omni/configs/<name>.yaml`, and it keeps the `"default"` model alias. In Docker mode, the launcher mounts only that file. The launcher writes the file again at each launch, so do not edit it.

---

## 4. The manifest and its cache

`docs/omni_manifest.json` (`manifest_schema_version: 2`, compatible with `schema_version: 1`) has two layers:

1. **`profiles`** at the top level: shared defaults for each VRAM size (`16gb`, `32gb`, `64gb`, `96gb`), aliases, `vision_tier_defaults` and `kvstream_defaults`.
2. **`profile_overrides`, `has_vision` and `min_engine_version`** for each model or variant: KV, backend (`amd`/`nvidia`), VRAM size and `kvstream` settings.

`radiance-omni` keeps a checked copy at `$XDG_CACHE_HOME/radiance-omni/manifest.json` for 6 hours. The network timeout is 2 seconds.

- `radiance-omni run` uses the local copy at once. If the copy is old, a background worker refreshes it. To refresh it immediately, pass `--refresh`.
- Before it accepts a remote manifest, the launcher checks:
  - the JSON schema (`manifest_schema_version <= 2`)
  - that URLs use HTTPS and do not redirect to HTTP
  - file names and SHA-256 digests
  - that each tuning flag is on the allowlist
- Without a network connection, it uses the last valid copy or the bundled manifest.
- To stop all manifest and update requests, use `--offline` or `RADIANCE_OMNI_OFFLINE=1`.

---

## 5. Auto-update and rollback

A normal launch does not wait for the network.

**Background check.** At most once every 24 hours, a detached process checks for a new engine, with a timeout of 2 seconds. It stores the result in `$XDG_CACHE_HOME/radiance-omni/update_state.json`. To turn the check off, use `--no-auto-update`, `RADIANCE_OMNI_NO_AUTO_UPDATE=1`, `RADIANCE_OMNI_AUTO_UPDATE=0` or `--offline`.

**Update of a native install.** This applies to `.tar.zst` installs in `~/.local/share/radiance-omni` or `~/.local/opt/radiance-omni`. The new version must have the same major version and the same ABI.

1. The updater downloads the release and checks it against `SHA256SUMS.txt` from the GitHub release.
2. It extracts the files, with strict checks on archive members and symlinks.
3. It runs a smoke test in `releases/<ver>` and points `current.next` at that version.
4. At the next launch, it swaps the new version into `current` in one atomic step.
5. It keeps `previous` for rollback and removes older versions.

**Rollback.** `radiance-omni rollback` and `radiance-omni self-update --rollback` clear `current.next` and write `rolled_back_from` to `update_state.json`. The background update then does not install that version again.

**Required upgrades.** If a model needs a newer engine (`min_engine_version` or `container_abi`), `radiance-omni run` stops and prints the upgrade command. With `--auto-update-now`, it upgrades first and then continues. A major upgrade (`v3.x` to `v4.0`) always needs `--allow-major`.

```sh
# Inspect engine update status & staged releases
radiance-omni self-update --check

# Stage a verified native update into current.next (applies on next launch)
radiance-omni self-update --stage

# Apply immediately (native atomic swap, or Docker pinned-tag pull)
radiance-omni self-update --apply

# Instant 1-command atomic rollback (native installs)
radiance-omni self-update --rollback
radiance-omni rollback
```

`install.sh` has the same functions for native installs:
```sh
sh install.sh --native --version v3.4.0 --stage
sh install.sh --activate-staged
sh install.sh --rollback
```
